#!/usr/bin/env python3
"""Launch a focused COLD-on GSM8K campaign on the main checkout.

On ``main``, unset ``HKV_COLD_POOL_BLOCKS`` stays 0. This launcher passes
``--cold-pool-blocks 1024`` so every mixed job turns COLD on. Pass
``--cold-pool-blocks 0`` only when you intend to disable the host pool.

Default matrix:
- Qwen/Qwen3-0.6B and Qwen/Qwen3-1.7B
- mixed INT8 and mixed INT4
- WARM pools 512, 1024, and 1536
- COLD pool 1024
- original thresholds 0.70/0.55

``--max-parallel-jobs`` keeps that many one-GPU ``srun`` jobs in flight.
``--dry-run`` prints the plan and does not allocate a GPU.

Example::

    conda activate vllm024
    cd /home/shani.dayan/kv_cache_project
    PYTHONPATH=$PWD python experiments/scripts/run_cold_campaign.py \\
      --dry-run --account proj-27w --exclude lambda2 --constraint gpu_mem:12GB \\
      --max-parallel-jobs 3 \\
      --results-root /home/shani.dayan/kv_cache_project/experiments/results
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

LOGGER = logging.getLogger("cold_campaign")

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = Path(
    "/home/shani.dayan/kv_cache_project/datasets/gsm8k_multiturn/timed/"
    "gsm8k_multiturn_test.jsonl"
)
DEFAULT_RESULTS_ROOT = Path(
    "/home/shani.dayan/kv_cache_project/experiments/results"
)
DEFAULT_COLD_POOL_BLOCKS = 1024
DEFAULT_WARM_POOLS: tuple[int, ...] = (512, 1024, 1536)
DEFAULT_MODES: tuple[str, ...] = ("mixed-int8", "mixed-int4")
DEFAULT_MODELS: tuple[str, ...] = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
DEFAULT_THRESHOLD_PAIRS: tuple[tuple[float, float], ...] = ((0.70, 0.55),)
DEFAULT_MAX_PARALLEL_JOBS = 3
MODE_DTYPE = {"mixed-int8": "int8", "mixed-int4": "int4"}


def format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def parse_threshold_pair(raw: str) -> tuple[float, float]:
    text = raw.strip().replace(",", "/")
    if "/" not in text:
        raise argparse.ArgumentTypeError(
            f"threshold pair must look like 0.70/0.55; got {raw!r}"
        )
    start_text, stop_text = text.split("/", 1)
    try:
        start = float(start_text)
        stop = float(stop_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"threshold pair must be numeric; got {raw!r}"
        ) from exc
    if not 0.0 <= stop < start <= 1.0:
        raise argparse.ArgumentTypeError(
            f"threshold pair must satisfy 0 <= stop < start <= 1; got {raw!r}"
        )
    return start, stop


def threshold_tag(start: float, stop: float) -> str:
    return f"start{start:.2f}_stop{stop:.2f}".replace(".", "")


def model_safe_name(model: str) -> str:
    return model.replace("/", "_")


def cold_result_dir(
    results_root: Path,
    *,
    model: str,
    warm_pool_blocks: int,
    start: float,
    stop: float,
    cold_pool_blocks: int,
) -> Path:
    name = (
        "gsm8k_multiturn_cold_enabled"
        f"_pool{cold_pool_blocks}"
        f"_warm{warm_pool_blocks}"
        f"_{threshold_tag(start, stop)}"
    )
    if model != "Qwen/Qwen3-0.6B":
        name = f"{name}_{model_safe_name(model)}"
    return results_root / name


def find_repo_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    return _REPO_ROOT


def resolve_dataset(repo: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    local = repo / "datasets/gsm8k_multiturn/timed/gsm8k_multiturn_test.jsonl"
    if local.is_file():
        return local
    return DEFAULT_DATASET


def resolve_results_root(repo: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    if DEFAULT_RESULTS_ROOT.is_dir():
        return DEFAULT_RESULTS_ROOT
    return repo / "experiments" / "results"


def replay_command(
    args: argparse.Namespace,
    repo: Path,
    *,
    model: str,
    mode: str,
    warm_pool_blocks: int,
    start: float,
    stop: float,
    result_json: Path,
) -> list[str]:
    replay_script = repo / "experiments/scripts/run_gsm8k_multiturn_replay.py"
    return [
        str(args.python),
        str(replay_script),
        "--kv-mode",
        "mixed",
        "--warm-dtype",
        MODE_DTYPE[mode],
        "--warm-pool-blocks",
        str(warm_pool_blocks),
        "--cold-pool-blocks",
        str(args.cold_pool_blocks),
        "--demotion-start-utilization",
        f"{start:.2f}",
        "--demotion-stop-utilization",
        f"{stop:.2f}",
        "--model",
        model,
        "--dataset",
        str(args.dataset),
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--max-sessions",
        str(args.max_sessions),
        "--time-scale",
        "1.0",
        "--timeout",
        str(args.timeout),
        "--result-json",
        str(result_json),
        *(["--cold-debug"] if args.cold_debug else []),
    ]


def srun_command(args: argparse.Namespace, replay: Sequence[str], job_name: str) -> list[str]:
    if args.no_srun:
        return list(replay)
    command = [
        "srun",
        f"--partition={args.partition}",
        f"--gres={args.gres}",
        f"--time={args.time}",
        f"--mem={args.mem}",
        f"--cpus-per-task={args.cpus_per_task}",
        f"--job-name={job_name}",
        f"--chdir={args.repo_root_resolved}",
        "--ntasks=1",
        "--export=ALL",
    ]
    if args.account:
        command.append(f"--account={args.account}")
    if args.qos:
        command.append(f"--qos={args.qos}")
    if args.exclude:
        command.append(f"--exclude={args.exclude}")
    if args.constraint:
        command.append(f"--constraint={args.constraint}")
    command.extend(replay)
    return command


def child_environment(repo: Path, cold_pool_blocks: int, cold_debug: bool) -> dict[str, str]:
    env = os.environ.copy()
    python_paths = [str(repo), str(repo / "external" / "vllm")]
    current = env.get("PYTHONPATH", "")
    if current:
        python_paths.append(current)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["PYTHONUNBUFFERED"] = "1"
    env["HKV_COLD_POOL_BLOCKS"] = str(cold_pool_blocks)
    env["HKV_COLD_DEBUG"] = "1" if cold_debug and cold_pool_blocks > 0 else "0"
    env.setdefault(
        "LD_LIBRARY_PATH",
        "/home/shani.dayan/miniforge3/envs/vllm024/lib",
    )
    return env


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a focused COLD-on mixed INT8/INT4 GSM8K campaign on "
            "the main checkout."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        choices=list(DEFAULT_MODES),
    )
    parser.add_argument(
        "--warm-pool-blocks",
        "--warm-pools",
        dest="warm_pool_blocks",
        nargs="+",
        type=int,
        default=list(DEFAULT_WARM_POOLS),
        help="WARM pool sizes. Default: 512 1024 1536.",
    )
    parser.add_argument(
        "--threshold-pairs",
        nargs="+",
        type=parse_threshold_pair,
        default=list(DEFAULT_THRESHOLD_PAIRS),
        help="Demotion start/stop pairs. Default: original 0.70/0.55.",
    )
    parser.add_argument(
        "--cold-pool-blocks",
        type=int,
        default=DEFAULT_COLD_POOL_BLOCKS,
        help="Pinned host COLD slots. Default 1024. Pass 0 to disable COLD.",
    )
    parser.add_argument(
        "--cold-debug",
        action="store_true",
        default=True,
        help="Pass --cold-debug to each mixed replay. Default: on.",
    )
    parser.add_argument(
        "--no-cold-debug",
        action="store_false",
        dest="cold_debug",
    )
    parser.add_argument("--max-sessions", type=int, default=200)
    parser.add_argument("--min-session-start-gap", type=float, default=0.0)
    parser.add_argument("--total-kv-budget-bytes", type=int, default=3758096384)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument(
        "--max-parallel-jobs",
        type=int,
        default=DEFAULT_MAX_PARALLEL_JOBS,
        help="Concurrent one-GPU jobs. Default: %(default)s",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Rerun jobs even when the result JSON is already complete.",
    )
    parser.add_argument("--no-srun", action="store_true")
    parser.add_argument("--partition", default="all")
    parser.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT", "proj-27w"))
    parser.add_argument("--qos", default=os.environ.get("SLURM_QOS", ""))
    parser.add_argument("--gres", default="gpu:1")
    parser.add_argument("--time", default="24:00:00")
    parser.add_argument("--mem", default="32G")
    parser.add_argument("--cpus-per-task", type=int, default=2)
    parser.add_argument("--exclude", default="")
    parser.add_argument("--constraint", default="")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    args = parser.parse_args(argv)
    args.repo_root_resolved = find_repo_root(args.repo_root)
    if args.cold_pool_blocks < 0:
        parser.error("--cold-pool-blocks must be non-negative")
    if args.max_sessions <= 0:
        parser.error("--max-sessions must be positive")
    if args.max_parallel_jobs <= 0:
        parser.error("--max-parallel-jobs must be positive")
    if any(size <= 0 for size in args.warm_pool_blocks):
        parser.error("--warm-pool-blocks values must be positive")
    return args


def result_json_is_complete(
    path: Path, *, model: str, max_sessions: int
) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    termination = payload.get("termination")
    validation = payload.get("validation")
    if not isinstance(termination, dict) or not isinstance(validation, dict):
        return False
    return (
        payload.get("model") == model
        and payload.get("completed_sessions") == max_sessions
        and payload.get("selected_sessions") == max_sessions
        and termination.get("status") == "completed"
        and not termination.get("timed_out")
        and validation.get("passed") is True
    )


def planned_runs(
    args: argparse.Namespace, results_root: Path
) -> list[tuple[str, str, int, float, float, Path]]:
    planned: list[tuple[str, str, int, float, float, Path]] = []
    for model in args.models:
        for warm_pool_blocks in args.warm_pool_blocks:
            for start, stop in args.threshold_pairs:
                result_dir = cold_result_dir(
                    results_root,
                    model=model,
                    warm_pool_blocks=warm_pool_blocks,
                    start=start,
                    stop=stop,
                    cold_pool_blocks=args.cold_pool_blocks,
                )
                for mode in args.modes:
                    planned.append(
                        (
                            model,
                            mode,
                            warm_pool_blocks,
                            start,
                            stop,
                            result_dir / f"{mode.replace('-', '_')}.json",
                        )
                    )
    return planned


def run_campaigns(args: argparse.Namespace, repo: Path) -> int:
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    if not args.dry_run and str(repo).startswith("/tmp/"):
        raise SystemExit(
            f"{repo} is on local /tmp. Compute nodes cannot see that path. "
            "Copy the checkout under /home and relaunch from there."
        )
    results_root = resolve_results_root(repo, args.results_root)
    args.dataset = resolve_dataset(repo, args.dataset)
    planned = planned_runs(args, results_root)
    LOGGER.info("COLD campaign on %s", repo)
    LOGGER.info(
        "cold_pool_blocks=%s debug=%s models=%s modes=%s warm_pools=%s "
        "thresholds=%s parallel=%s",
        args.cold_pool_blocks,
        args.cold_debug,
        ",".join(args.models),
        ",".join(args.modes),
        ",".join(str(size) for size in args.warm_pool_blocks),
        ",".join(f"{start:.2f}/{stop:.2f}" for start, stop in args.threshold_pairs),
        args.max_parallel_jobs,
    )
    LOGGER.info("%s jobs; results root %s", len(planned), results_root)
    LOGGER.info("dataset %s", args.dataset)

    jobs: list[tuple[str, list[str], Path]] = []
    for model, mode, warm_pool_blocks, start, stop, result_json in planned:
        replay = replay_command(
            args,
            repo,
            model=model,
            mode=mode,
            warm_pool_blocks=warm_pool_blocks,
            start=start,
            stop=stop,
            result_json=result_json,
        )
        model_tag = "06b" if model.endswith("0.6B") else "17b"
        job_name = (
            f"cold-en-{model_tag}-{mode}-w{warm_pool_blocks}-"
            f"{threshold_tag(start, stop)}"
        )
        command = srun_command(args, replay, job_name)
        LOGGER.info(
            "COLD-on job model=%s mode=%s warm=%s thresholds=%.2f/%.2f result=%s",
            model,
            mode,
            warm_pool_blocks,
            start,
            stop,
            result_json,
        )
        LOGGER.info("%s", format_command(command))
        if (
            not args.dry_run
            and not args.no_skip_existing
            and result_json_is_complete(
                result_json, model=model, max_sessions=args.max_sessions
            )
        ):
            LOGGER.info("skipping %s; matching result JSON already exists", job_name)
            continue
        jobs.append((job_name, command, result_json))

    if args.dry_run:
        return 0

    env = child_environment(repo, args.cold_pool_blocks, args.cold_debug)
    pending = list(jobs)
    running: list[tuple[str, subprocess.Popen[bytes], Path]] = []
    exit_code = 0
    while pending or running:
        while pending and len(running) < args.max_parallel_jobs:
            job_name, command, result_json = pending.pop(0)
            result_json.parent.mkdir(parents=True, exist_ok=True)
            LOGGER.info("starting %s", job_name)
            process = subprocess.Popen(command, cwd=repo, env=env)
            running.append((job_name, process, result_json))
        still_running: list[tuple[str, subprocess.Popen[bytes], Path]] = []
        for job_name, process, result_json in running:
            code = process.poll()
            if code is None:
                still_running.append((job_name, process, result_json))
                continue
            if code != 0:
                exit_code = code
                LOGGER.error("%s failed with exit code %s: %s", job_name, code, result_json)
            else:
                LOGGER.info("%s finished: %s", job_name, result_json)
        running = still_running
        if pending or running:
            time.sleep(2)
    return exit_code


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    repo = find_repo_root(args.repo_root)
    raise SystemExit(run_campaigns(args, repo))


if __name__ == "__main__":
    main()
