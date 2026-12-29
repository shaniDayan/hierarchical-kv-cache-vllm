#!/usr/bin/env python3
"""Launch the COLD-enabled multi-turn GSM8K campaign on the current checkout.

These runs set a positive ``--cold-pool-blocks`` value, so they exercise the
pinned-host COLD path. Earlier ``feature/cold-cpu-restore`` campaign
directories did not set ``HKV_COLD_POOL_BLOCKS`` and are not COLD
measurements.

The launcher evaluates the current working tree (``--use-current-checkout``)
so uncommitted COLD code on ``main`` is what the replay imports. It does not
start unless you omit ``--dry-run``.

Example::

    conda activate vllm024
    cd /home/shani.dayan/kv_cache_project
    PYTHONPATH=$PWD python experiments/scripts/run_cold_enabled_campaigns.py \\
      --dry-run --account proj-27w --exclude lambda2 --constraint gpu_mem:12GB
"""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.scripts.run_multiturn_branch_sweep import (
    DEFAULT_MODEL,
    SUPPORTED_SWEEP_MODELS,
    default_slurm_account,
    model_safe_name,
)

LOGGER = logging.getLogger("cold_enabled_campaigns")

DEFAULT_COLD_POOL_BLOCKS = 1024
DEFAULT_WARM_POOLS: tuple[int, ...] = (512, 1024)
DEFAULT_MODES: tuple[str, ...] = ("mixed-int8", "mixed-int4")
DEFAULT_MODELS: tuple[str, ...] = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
# Original campaign pair first, then the alternative pairs.
DEFAULT_THRESHOLD_PAIRS: tuple[tuple[float, float], ...] = (
    (0.70, 0.55),
    (0.60, 0.45),
    (0.75, 0.60),
    (0.80, 0.65),
)
DEFAULT_SWEEP_RELATIVE = Path("experiments/scripts/run_multiturn_branch_sweep.py")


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


def cold_result_dir(
    repo: Path,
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
    if model != DEFAULT_MODEL:
        name = f"{name}_{model_safe_name(model)}"
    return repo / "experiments" / "results" / name


def find_repo_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    return _REPO_ROOT


def sweep_command(
    args: argparse.Namespace,
    repo: Path,
    *,
    model: str,
    warm_pool_blocks: int,
    start: float,
    stop: float,
    result_dir: Path,
) -> list[str]:
    sweep_script = Path(args.sweep_script)
    if not sweep_script.is_absolute():
        sweep_script = repo / sweep_script
    command = [
        str(args.python),
        str(sweep_script),
        "--branches",
        "main",
        "--modes",
        *args.modes,
        "--warm-pool-blocks",
        str(warm_pool_blocks),
        "--cold-pool-blocks",
        str(args.cold_pool_blocks),
        "--demotion-start-utilization",
        f"{start:.2f}",
        "--demotion-stop-utilization",
        f"{stop:.2f}",
        "--result-dir",
        str(result_dir),
        "--state-file",
        str(result_dir / "branch_sweep_state.json"),
        "--max-sessions",
        str(args.max_sessions),
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--model",
        model,
        "--max-parallel-jobs",
        "1",
        "--use-current-checkout",
        "--repo-root",
        str(repo),
        "--python",
        str(args.python),
        "--partition",
        args.partition,
        "--gres",
        args.gres,
        "--time",
        args.time,
        "--mem",
        args.mem,
        "--cpus-per-task",
        str(args.cpus_per_task),
        "--job-name",
        f"gsm8k-cold-enabled-warm{warm_pool_blocks}",
    ]
    if args.cold_debug:
        command.append("--cold-debug")
    if args.account:
        command.extend(["--account", args.account])
    if args.qos:
        command.extend(["--qos", args.qos])
    if args.exclude:
        command.extend(["--exclude", args.exclude])
    if args.constraint:
        command.extend(["--constraint", args.constraint])
    if args.dry_run:
        command.append("--dry-run")
    if args.no_srun:
        command.append("--no-srun")
    return command


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run COLD-enabled mixed INT8/INT4 GSM8K campaigns on the current "
            "main checkout. Result directories are named cold_enabled."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--sweep-script", type=Path, default=DEFAULT_SWEEP_RELATIVE)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Models to evaluate. Default: %(default)s",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        choices=list(DEFAULT_MODES),
    )
    parser.add_argument(
        "--warm-pool-blocks",
        nargs="+",
        type=int,
        default=list(DEFAULT_WARM_POOLS),
    )
    parser.add_argument(
        "--threshold-pairs",
        nargs="+",
        type=parse_threshold_pair,
        default=list(DEFAULT_THRESHOLD_PAIRS),
        help=(
            "Demotion start/stop pairs. Default includes the original "
            "0.70/0.55 pair and 0.60/0.45, 0.75/0.60, 0.80/0.65."
        ),
    )
    parser.add_argument(
        "--cold-pool-blocks",
        type=int,
        default=DEFAULT_COLD_POOL_BLOCKS,
        help="Pinned host COLD slots. Must be positive. Default: %(default)s",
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
        help="Disable per-block COLD debug logs. Shutdown counters still print.",
    )
    parser.add_argument("--max-sessions", type=int, default=200)
    parser.add_argument("--min-session-start-gap", type=float, default=0.0)
    parser.add_argument("--total-kv-budget-bytes", type=int, default=3758096384)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-srun", action="store_true")
    parser.add_argument("--partition", default="all")
    parser.add_argument("--account", default=None)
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
    if args.cold_pool_blocks <= 0:
        parser.error("--cold-pool-blocks must be positive for a COLD-enabled campaign")
    if args.max_sessions <= 0:
        parser.error("--max-sessions must be positive")
    if any(size <= 0 for size in args.warm_pool_blocks):
        parser.error("--warm-pool-blocks values must be positive")
    unknown_models = [model for model in args.models if model not in SUPPORTED_SWEEP_MODELS]
    if unknown_models:
        parser.error("--models must be one of: " + ", ".join(SUPPORTED_SWEEP_MODELS))
    if args.account is None:
        args.account = default_slurm_account()
    return args


def planned_runs(
    args: argparse.Namespace, repo: Path
) -> list[tuple[str, int, float, float, Path]]:
    planned: list[tuple[str, int, float, float, Path]] = []
    for model in args.models:
        for warm_pool_blocks in args.warm_pool_blocks:
            for start, stop in args.threshold_pairs:
                planned.append(
                    (
                        model,
                        warm_pool_blocks,
                        start,
                        stop,
                        cold_result_dir(
                            repo,
                            model=model,
                            warm_pool_blocks=warm_pool_blocks,
                            start=start,
                            stop=stop,
                            cold_pool_blocks=args.cold_pool_blocks,
                        ),
                    )
                )
    return planned


def run_campaigns(args: argparse.Namespace, repo: Path) -> int:
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    sweep_script = Path(args.sweep_script)
    if not sweep_script.is_absolute():
        sweep_script = repo / sweep_script
    if not sweep_script.is_file():
        raise SystemExit(f"sweep script is missing: {sweep_script}")

    planned = planned_runs(args, repo)
    LOGGER.info("COLD-enabled campaign on current checkout of %s", repo)
    LOGGER.info(
        "cold_pool_blocks=%s debug=%s models=%s warm_pools=%s thresholds=%s",
        args.cold_pool_blocks,
        args.cold_debug,
        ",".join(args.models),
        ",".join(str(size) for size in args.warm_pool_blocks),
        ",".join(f"{start:.2f}/{stop:.2f}" for start, stop in args.threshold_pairs),
    )
    LOGGER.info("%s result directories", len(planned))

    exit_code = 0
    for model, warm_pool_blocks, start, stop, result_dir in planned:
        command = sweep_command(
            args,
            repo,
            model=model,
            warm_pool_blocks=warm_pool_blocks,
            start=start,
            stop=stop,
            result_dir=result_dir,
        )
        LOGGER.info(
            "COLD-enabled run model=%s warm=%s thresholds=%.2f/%.2f dir=%s",
            model,
            warm_pool_blocks,
            start,
            stop,
            result_dir,
        )
        LOGGER.info("%s", format_command(command))
        completed = subprocess.run(command, cwd=repo, check=False)
        if completed.returncode != 0:
            exit_code = completed.returncode
            LOGGER.error(
                "COLD-enabled run failed with exit code %s: %s",
                completed.returncode,
                result_dir,
            )
    return exit_code


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    repo = find_repo_root(args.repo_root)
    raise SystemExit(run_campaigns(args, repo))


if __name__ == "__main__":
    main()
