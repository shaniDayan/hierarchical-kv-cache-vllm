#!/usr/bin/env python3
"""Run the Qwen3-0.6B prompt-fix matrix, then COLD-on mixed runs for both models.

This wrapper calls the existing launchers in order:

1. ``run_multiturn_campaigns.py`` for Qwen3-0.6B on ``main``, with
   ``--result-suffix promptfix``. That writes
   ``gsm8k_multiturn_promptfix``, ``gsm8k_multiturn_warm512_promptfix``,
   and ``gsm8k_multiturn_warm1536_promptfix``.
2. ``run_cold_campaign.py`` for mixed INT8 and mixed INT4 on Qwen3-0.6B
   and Qwen3-1.7B, writing under ``experiments/results/promptfix_cold``.
3. Optional fixed-prompt branch sweep for the original feature branches
   on both models, writing under new ``*_promptfix_branches`` directories.
   Enable with ``--with-branches``. Default: mixed INT8, mixed INT4, and
   all-hot at WARM pool 1024, COLD off.
4. Optional temperature jobs for both models on all-hot, mixed INT8, and
   mixed INT4, writing under ``experiments/results/promptfix_temp``.
   Mixed jobs use WARM pool 1024 and leave COLD off. Enable with
   ``--with-temperature`` or ``--temperatures 0.0 0.7``.

The finished Qwen3-1.7B prompt-fix directories and the earlier COLD
directories are left untouched. The default campaign stays the 20-job
0.6B plus COLD matrix.

``--push-results`` commits finished JSON, matching ``.log`` files, and
``SUMMARY.md`` after every ``--publish-every`` newly finished jobs, then
pushes that commit to ``origin``. Dry-run prints both inner commands and
does not allocate a GPU, commit, or push.

Example::

    conda activate vllm024
    cd /home/shani.dayan/kv_cache_project
    PYTHONPATH=$PWD python experiments/scripts/run_promptfix_and_cold_campaign.py \\
      --dry-run --account proj-27w --exclude lambda2 --constraint gpu_mem:12GB \\
      --max-parallel-jobs 3 --push-results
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.scripts.run_cold_campaign import (
    planned_runs as planned_cold_runs,
    parse_args as parse_cold_args,
    result_json_is_complete,
    srun_command,
)
from experiments.scripts.run_multiturn_branch_sweep import (
    DEFAULT_MODEL,
    LAMBDA_MAX_PARALLEL_JOBS,
    LAMBDA_PROJECT_ACCOUNT,
    MODE_BY_NAME,
    SUPPORTED_SWEEP_MODELS,
    default_max_parallel_jobs,
    default_slurm_account,
    result_json_path,
)
from experiments.scripts.run_multiturn_campaigns import (
    default_campaigns,
    run_git,
    summary_row,
)


LOGGER = logging.getLogger("promptfix_cold_campaign")

PROMPTFIX_MODEL = DEFAULT_MODEL
PROMPTFIX_SUFFIX = "promptfix"
COLD_RESULTS_RELATIVE = Path("experiments/results/promptfix_cold")
TEMP_RESULTS_RELATIVE = Path("experiments/results/promptfix_temp")
BRANCH_SUFFIX = "promptfix_branches"
BRANCH_FEATURE_BRANCHES: tuple[str, ...] = (
    "feature/cold-cpu-restore",
    "feature/shared-warm-prefix",
    "feature/overlap-demotion",
    "feature/recency-window",
)
BRANCH_MODELS: tuple[str, ...] = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
BRANCH_MODES: tuple[str, ...] = ("mixed-int8", "all-hot", "mixed-int4")
BRANCH_WARM_POOLS: tuple[int, ...] = (1024,)
BRANCH_WARM_CAMPAIGNS = {1024: "finish-1024", 512: "warm-512", 1536: "warm-1536"}
TEMP_MODELS: tuple[str, ...] = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
TEMP_MODES: tuple[tuple[str, str, str | None], ...] = (
    ("all-hot", "all-hot", None),
    ("mixed-int8", "mixed", "int8"),
    ("mixed-int4", "mixed", "int4"),
)
TEMP_WARM_POOL_BLOCKS = 1024
TEMP_DEMOTION_START = 0.70
TEMP_DEMOTION_STOP = 0.55
DEFAULT_TEMPERATURES: tuple[float, ...] = (0.0, 0.7)
DEFAULT_PUBLISH_EVERY = 1
POLL_SECONDS = 20
TEMP_TIMEOUT_SECONDS = 7200
MULTITURN_LAUNCHER = Path("experiments/scripts/run_multiturn_campaigns.py")
COLD_LAUNCHER = Path("experiments/scripts/run_cold_campaign.py")
REPLAY_SCRIPT = Path("experiments/scripts/run_gsm8k_multiturn_replay.py")
DEFAULT_DATASET = Path(
    "datasets/gsm8k_multiturn/timed/gsm8k_multiturn_test.jsonl"
)


def format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def find_repo_root(explicit: Path | None, start: Path) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() and (candidate / "experiments").is_dir():
            return candidate
    raise SystemExit(f"could not find repository root from {start}")


def promptfix_result_dirs(repo: Path) -> list[Path]:
    campaigns = default_campaigns(
        repo, ["main"], PROMPTFIX_MODEL, PROMPTFIX_SUFFIX
    )
    return [campaigns[name].result_dir for name in ("finish-1024", "warm-512", "warm-1536")]


def cold_results_root(repo: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    return (repo / COLD_RESULTS_RELATIVE).resolve()


def temp_results_root(repo: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    return (repo / TEMP_RESULTS_RELATIVE).resolve()


def model_safe_name(model: str) -> str:
    return model.replace("/", "_")


def temperature_tag(temperature: float) -> str:
    return f"temp{temperature:.1f}".replace(".", "p")


def temperature_result_json(
    results_root: Path, model: str, mode_name: str, temperature: float
) -> Path:
    file_stem = mode_name.replace("-", "_")
    return (
        results_root
        / model_safe_name(model)
        / f"{file_stem}_{temperature_tag(temperature)}.json"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Qwen3-0.6B fixed-prompt GSM8K matrix, then the COLD-on "
            "mixed INT8/INT4 campaign for both supported models."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--max-sessions", type=int, default=200)
    parser.add_argument("--min-session-start-gap", type=float, default=0.0)
    parser.add_argument("--total-kv-budget-bytes", type=int, default=3758096384)
    parser.add_argument(
        "--cold-results-root",
        type=Path,
        default=None,
        help=(
            "Directory for the COLD-on prompt-fix results. Default: "
            "experiments/results/promptfix_cold"
        ),
    )
    parser.add_argument(
        "--temp-results-root",
        type=Path,
        default=None,
        help=(
            "Directory for the optional temperature results. Default: "
            "experiments/results/promptfix_temp"
        ),
    )
    parser.add_argument(
        "--with-branches",
        action="store_true",
        help=(
            "After the main 0.6B and COLD stages, sweep the original feature "
            "branches on the fixed prompt. Default: both models, mixed "
            "INT8/INT4 and all-hot, WARM pool 1024, COLD off."
        ),
    )
    parser.add_argument(
        "--branch-models",
        nargs="+",
        default=None,
        help=(
            "Models for the optional branch sweep. Implies --with-branches. "
            "Default: Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B"
        ),
    )
    parser.add_argument(
        "--branch-warm-pools",
        nargs="+",
        type=int,
        default=None,
        help=(
            "WARM-pool sizes for the optional branch sweep. Implies "
            "--with-branches. Default: 1024. Allowed: 512 1024 1536"
        ),
    )
    parser.add_argument(
        "--with-temperature",
        action="store_true",
        help=(
            "After the main campaign, run temperature jobs for both models "
            "on all-hot, mixed INT8, and mixed INT4. Mixed jobs use WARM "
            "pool 1024 and leave COLD off. Default temperatures: 0.0 0.7."
        ),
    )
    parser.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        default=None,
        help=(
            "Temperatures to run for both models on all-hot and mixed "
            "INT8/INT4. Implies --with-temperature. Example: "
            "--temperatures 0.0 0.7"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--push-results",
        action="store_true",
        help=(
            "Commit finished JSON, matching logs, and SUMMARY.md after newly "
            "finished jobs, then push to origin. Dry-run does not commit or push."
        ),
    )
    parser.add_argument(
        "--publish-every",
        type=int,
        default=DEFAULT_PUBLISH_EVERY,
        help=(
            "Publish after this many newly finished jobs. Default: %(default)s."
        ),
    )
    parser.add_argument("--no-srun", action="store_true")
    parser.add_argument("--partition", default="all")
    parser.add_argument(
        "--account",
        default=None,
        help=(
            "Slurm account. Empty omits --account. On Lambda the default is "
            f"{LAMBDA_PROJECT_ACCOUNT}."
        ),
    )
    parser.add_argument("--qos", default=os.environ.get("SLURM_QOS", ""))
    parser.add_argument(
        "--max-parallel-jobs",
        type=int,
        default=None,
        help=(
            "Maximum concurrent one-GPU jobs. "
            f"Default: {LAMBDA_MAX_PARALLEL_JOBS} on Lambda with "
            f"{LAMBDA_PROJECT_ACCOUNT}, otherwise 1."
        ),
    )
    parser.add_argument("--gres", default="gpu:1")
    parser.add_argument("--time", default="24:00:00")
    parser.add_argument("--mem", default="32G")
    parser.add_argument("--cpus-per-task", type=int, default=2)
    parser.add_argument(
        "--exclude",
        default="",
        help="Slurm node list to skip. Use lambda2 for 12 GB GPU jobs.",
    )
    parser.add_argument(
        "--constraint",
        default="",
        help="Slurm node feature constraint. Use gpu_mem:12GB for Qwen3-1.7B.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    args = parser.parse_args(argv)
    if args.max_sessions <= 0:
        parser.error("--max-sessions must be positive")
    if args.cpus_per_task <= 0:
        parser.error("--cpus-per-task must be positive")
    if args.publish_every <= 0:
        parser.error("--publish-every must be positive")
    if args.account is None:
        args.account = default_slurm_account()
    if args.max_parallel_jobs is None:
        args.max_parallel_jobs = default_max_parallel_jobs(args.account)
    if args.max_parallel_jobs <= 0:
        parser.error("--max-parallel-jobs must be positive")
    if args.temperatures is None:
        args.temperatures = (
            list(DEFAULT_TEMPERATURES) if args.with_temperature else []
        )
    else:
        args.with_temperature = True
    for temperature in args.temperatures:
        if temperature < 0.0 or temperature > 2.0:
            parser.error("--temperatures values must be in [0, 2]")
    if args.branch_models is None:
        args.branch_models = list(BRANCH_MODELS) if args.with_branches else []
    else:
        args.with_branches = True
    if args.branch_warm_pools is None:
        args.branch_warm_pools = (
            list(BRANCH_WARM_POOLS) if args.with_branches else []
        )
    else:
        args.with_branches = True
    for model in args.branch_models:
        if model not in SUPPORTED_SWEEP_MODELS:
            parser.error(
                "--branch-models must be one of: "
                + ", ".join(SUPPORTED_SWEEP_MODELS)
            )
    for warm in args.branch_warm_pools:
        if warm not in BRANCH_WARM_CAMPAIGNS:
            parser.error("--branch-warm-pools values must be 512, 1024, or 1536")
    return args


def slurm_flags(args: argparse.Namespace) -> list[str]:
    flags = [
        "--max-parallel-jobs",
        str(args.max_parallel_jobs),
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
        "--max-sessions",
        str(args.max_sessions),
    ]
    if args.account:
        flags.extend(["--account", args.account])
    if args.qos:
        flags.extend(["--qos", args.qos])
    if args.exclude:
        flags.extend(["--exclude", args.exclude])
    if args.constraint:
        flags.extend(["--constraint", args.constraint])
    if args.no_srun:
        flags.append("--no-srun")
    if args.dry_run:
        flags.append("--dry-run")
    return flags


def promptfix_command(args: argparse.Namespace, repo: Path) -> list[str]:
    command = [
        str(args.python),
        str(repo / MULTITURN_LAUNCHER),
        "--branches",
        "main",
        "--model",
        PROMPTFIX_MODEL,
        "--result-suffix",
        PROMPTFIX_SUFFIX,
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--repo-root",
        str(repo),
        "--python",
        str(args.python),
        "--log-level",
        args.log_level,
    ]
    command.extend(slurm_flags(args))
    return command


def branch_campaign_names(args: argparse.Namespace) -> list[str]:
    names: list[str] = []
    for warm in args.branch_warm_pools:
        name = BRANCH_WARM_CAMPAIGNS[int(warm)]
        if name not in names:
            names.append(name)
    return names


def branch_command(
    args: argparse.Namespace, repo: Path, model: str
) -> list[str]:
    command = [
        str(args.python),
        str(repo / MULTITURN_LAUNCHER),
        "--branches",
        *BRANCH_FEATURE_BRANCHES,
        "--modes",
        *BRANCH_MODES,
        "--campaigns",
        *branch_campaign_names(args),
        "--model",
        model,
        "--result-suffix",
        BRANCH_SUFFIX,
        "--overlay-prompt-fix",
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--repo-root",
        str(repo),
        "--python",
        str(args.python),
        "--log-level",
        args.log_level,
    ]
    command.extend(slurm_flags(args))
    return command


def planned_branch_json(
    args: argparse.Namespace, repo: Path
) -> list[tuple[str, str, Path]]:
    if not args.with_branches:
        return []
    planned: list[tuple[str, str, Path]] = []
    campaign_names = branch_campaign_names(args)
    for model in args.branch_models:
        campaigns = default_campaigns(
            repo, list(BRANCH_FEATURE_BRANCHES), model, BRANCH_SUFFIX
        )
        for name in campaign_names:
            campaign = campaigns[name]
            modes = (
                BRANCH_MODES
                if name == "finish-1024"
                else tuple(mode for mode in BRANCH_MODES if mode != "all-hot")
            )
            for branch in BRANCH_FEATURE_BRANCHES:
                for mode_name in modes:
                    planned.append(
                        (
                            model,
                            branch,
                            result_json_path(
                                campaign.result_dir,
                                branch,
                                MODE_BY_NAME[mode_name],
                            ),
                        )
                    )
    return planned


def planned_temperature_jobs(
    args: argparse.Namespace, repo: Path
) -> list[tuple[str, str, str, str | None, float, Path]]:
    if not args.temperatures:
        return []
    results_root = temp_results_root(repo, args.temp_results_root)
    jobs: list[tuple[str, str, str, str | None, float, Path]] = []
    for model in TEMP_MODELS:
        for mode_name, kv_mode, warm_dtype in TEMP_MODES:
            for temperature in args.temperatures:
                jobs.append(
                    (
                        model,
                        mode_name,
                        kv_mode,
                        warm_dtype,
                        float(temperature),
                        temperature_result_json(
                            results_root,
                            model,
                            mode_name,
                            float(temperature),
                        ),
                    )
                )
    return jobs


def temperature_replay_command(
    args: argparse.Namespace,
    repo: Path,
    *,
    model: str,
    kv_mode: str,
    warm_dtype: str | None,
    temperature: float,
    result_json: Path,
) -> list[str]:
    dataset = repo / DEFAULT_DATASET
    command = [
        str(args.python),
        str(repo / REPLAY_SCRIPT),
        "--kv-mode",
        kv_mode,
        "--model",
        model,
        "--dataset",
        str(dataset),
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--max-sessions",
        str(args.max_sessions),
        "--time-scale",
        "1.0",
        "--timeout",
        str(TEMP_TIMEOUT_SECONDS),
        "--temperature",
        f"{temperature:g}",
        "--cold-pool-blocks",
        "0",
        "--result-json",
        str(result_json),
    ]
    if kv_mode == "mixed":
        command[4:4] = [
            "--warm-dtype",
            str(warm_dtype),
            "--warm-pool-blocks",
            str(TEMP_WARM_POOL_BLOCKS),
            "--demotion-start-utilization",
            f"{TEMP_DEMOTION_START:.2f}",
            "--demotion-stop-utilization",
            f"{TEMP_DEMOTION_STOP:.2f}",
        ]
    return command


def temperature_json_is_complete(
    path: Path,
    *,
    model: str,
    kv_mode: str,
    warm_dtype: str | None,
    temperature: float,
    max_sessions: int,
) -> bool:
    if not result_json_is_complete(
        path, model=model, max_sessions=max_sessions
    ):
        return False
    payload = load_json(path)
    if payload is None:
        return False
    recorded = payload.get("temperature")
    if not isinstance(recorded, (int, float)) or isinstance(recorded, bool):
        return False
    return (
        payload.get("kv_mode") == kv_mode
        and payload.get("warm_dtype") == warm_dtype
        and abs(float(recorded) - float(temperature)) < 1e-9
    )


def cold_command(args: argparse.Namespace, repo: Path) -> list[str]:
    command = [
        str(args.python),
        str(repo / COLD_LAUNCHER),
        "--repo-root",
        str(repo),
        "--python",
        str(args.python),
        "--results-root",
        str(cold_results_root(repo, args.cold_results_root)),
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--log-level",
        args.log_level,
    ]
    command.extend(slurm_flags(args))
    return command


def configure_logging(level: str, log_path: Path | None) -> None:
    LOGGER.setLevel(getattr(logging, level))
    LOGGER.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    LOGGER.addHandler(stream)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        LOGGER.addHandler(file_handler)
    LOGGER.propagate = False


def load_json(path: Path) -> dict[str, object] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def promptfix_json_is_complete(path: Path, max_sessions: int) -> bool:
    payload = load_json(path)
    if payload is None:
        return False
    termination = payload.get("termination")
    validation = payload.get("validation")
    if not isinstance(termination, dict) or not isinstance(validation, dict):
        return False
    return (
        payload.get("completed_sessions") == max_sessions
        and payload.get("selected_sessions") == max_sessions
        and termination.get("status") == "completed"
        and not termination.get("timed_out")
        and validation.get("passed") is True
    )


def planned_promptfix_json(repo: Path) -> list[Path]:
    campaigns = default_campaigns(
        repo, ["main"], PROMPTFIX_MODEL, PROMPTFIX_SUFFIX
    )
    paths: list[Path] = []
    for name, files in (
        (
            "finish-1024",
            (
                "main_all_hot.json",
                "main_mixed_int8.json",
                "main_mixed_int4.json",
                "main_uniform_int8.json",
            ),
        ),
        ("warm-512", ("main_mixed_int8.json", "main_mixed_int4.json")),
        ("warm-1536", ("main_mixed_int8.json", "main_mixed_int4.json")),
    ):
        result_dir = campaigns[name].result_dir
        paths.extend(result_dir / filename for filename in files)
    return paths


def finished_result_json(
    args: argparse.Namespace, repo: Path
) -> list[Path]:
    finished: list[Path] = []
    for path in planned_promptfix_json(repo):
        if promptfix_json_is_complete(path, args.max_sessions):
            finished.append(path)
    cold_root = cold_results_root(repo, args.cold_results_root)
    cold_args = parse_cold_args(
        [
            "--results-root",
            str(cold_root),
            "--max-sessions",
            str(args.max_sessions),
        ]
    )
    for model, _mode, _warm, _start, _stop, path in planned_cold_runs(
        cold_args, cold_root
    ):
        if result_json_is_complete(
            path, model=model, max_sessions=args.max_sessions
        ):
            finished.append(path)
    for model, _branch, path in planned_branch_json(args, repo):
        if result_json_is_complete(
            path, model=model, max_sessions=args.max_sessions
        ):
            finished.append(path)
    for model, _mode_name, kv_mode, warm_dtype, temperature, path in (
        planned_temperature_jobs(args, repo)
    ):
        if temperature_json_is_complete(
            path,
            model=model,
            kv_mode=kv_mode,
            warm_dtype=warm_dtype,
            temperature=temperature,
            max_sessions=args.max_sessions,
        ):
            finished.append(path)
    return finished


def write_combined_summary(args: argparse.Namespace, repo: Path) -> Path:
    destination = promptfix_result_dirs(repo)[0] / "SUMMARY.md"
    rows: list[dict[str, object]] = []
    for path in finished_result_json(args, repo):
        row = summary_row(path.parent, path)
        if row is not None:
            rows.append(row)
    lines = [
        "# GSM8K prompt-fix and COLD campaign results",
        "",
        "Exact match is completed sessions whose closing answer equals the GSM8K gold value.",
        "",
        "| Result directory | File | Mode | Exact | Parse failures | Completed | Evicted |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        exact = (
            f"{row['exact']}/{row['scored']}"
            if row["exact"] is not None and row["scored"] is not None
            else ""
        )
        mode = str(row["mode"] or "")
        if row["warm_dtype"]:
            mode = f"{mode} {row['warm_dtype']}"
        lines.append(
            "| {result_dir} | {file} | {mode} | {exact} | {parse_failures} | "
            "{completed} | {evicted} |".format(
                result_dir=row["result_dir"],
                file=row["file"],
                mode=mode,
                exact=exact,
                parse_failures="" if row["parse_failures"] is None else row["parse_failures"],
                completed="" if row["completed"] is None else row["completed"],
                evicted="" if row["evicted"] is None else row["evicted"],
            )
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination


def publishable_paths(
    args: argparse.Namespace, repo: Path, summary_path: Path
) -> list[Path]:
    paths: list[Path] = []
    for json_path in finished_result_json(args, repo):
        paths.append(json_path)
        log_path = json_path.with_suffix(".log")
        if log_path.is_file():
            paths.append(log_path)
    if summary_path.is_file():
        paths.append(summary_path)
    relative: list[Path] = []
    repo_resolved = repo.resolve()
    for path in paths:
        relative.append(path.resolve().relative_to(repo_resolved))
    return relative


def publish_results(
    args: argparse.Namespace,
    repo: Path,
    *,
    finished_count: int,
    stage: str,
) -> bool:
    summary_path = write_combined_summary(args, repo)
    paths = publishable_paths(args, repo, summary_path)
    if not paths:
        LOGGER.info("no finished result files to publish yet")
        return False
    staged = run_git(repo, ["diff", "--cached", "--name-only"]).stdout.splitlines()
    if staged:
        raise RuntimeError(
            "refusing to publish results while other files are staged: "
            + ", ".join(staged)
        )
    add_args = ["add", "-f", "--", *[str(path) for path in paths]]
    run_git(repo, add_args)
    pending = run_git(repo, ["diff", "--cached", "--name-only"]).stdout.strip()
    if not pending:
        LOGGER.info("result files are already committed")
        return False
    run_git(
        repo,
        [
            "commit",
            "-m",
            (
                "Add prompt-fix GSM8K results for "
                f"{stage} ({finished_count} finished jobs)."
            ),
        ],
    )
    LOGGER.info("committed result files")
    push = run_git(repo, ["push", "origin", "HEAD"], check=False)
    if push.returncode != 0:
        detail = (push.stderr or push.stdout).strip()
        raise RuntimeError(f"git push origin HEAD failed: {detail}")
    LOGGER.info("pushed result commit to origin")
    return True


def child_environment(repo: Path) -> dict[str, str]:
    env = os.environ.copy()
    python_paths = [str(repo), str(repo / "external" / "vllm")]
    current = env.get("PYTHONPATH", "")
    if current:
        python_paths.append(current)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault(
        "LD_LIBRARY_PATH",
        "/home/shani.dayan/miniforge3/envs/vllm024/lib",
    )
    return env


def run_stage(
    *,
    name: str,
    command: Sequence[str],
    args: argparse.Namespace,
    repo: Path,
    published_count: int,
) -> tuple[int, int]:
    LOGGER.info("starting stage %s", name)
    LOGGER.info("%s", format_command(command))
    if args.dry_run:
        completed = subprocess.run(
            list(command), cwd=repo, env=child_environment(repo), check=False
        )
        return completed.returncode, published_count

    process = subprocess.Popen(
        list(command), cwd=repo, env=child_environment(repo)
    )
    last_seen = len(finished_result_json(args, repo))
    unpublished = 0
    while True:
        code = process.poll()
        finished = finished_result_json(args, repo)
        newly = len(finished) - last_seen
        if newly > 0:
            unpublished += newly
            last_seen = len(finished)
            LOGGER.info(
                "stage %s now has %s finished jobs (%s new)",
                name,
                last_seen,
                newly,
            )
        if (
            args.push_results
            and unpublished >= args.publish_every
        ):
            try:
                publish_results(
                    args,
                    repo,
                    finished_count=last_seen,
                    stage=name,
                )
            except RuntimeError as exc:
                LOGGER.error("%s", exc)
            unpublished = 0
        if code is not None:
            break
        time.sleep(POLL_SECONDS)

    finished = finished_result_json(args, repo)
    if args.push_results:
        try:
            publish_results(
                args,
                repo,
                finished_count=len(finished),
                stage=name,
            )
        except RuntimeError as exc:
            LOGGER.error("%s", exc)
            return process.returncode or 1, len(finished)
    LOGGER.info("stage %s finished with exit code %s", name, process.returncode)
    return process.returncode or 0, len(finished)


def run_temperature_stage(
    args: argparse.Namespace, repo: Path
) -> int:
    jobs = planned_temperature_jobs(args, repo)
    if not jobs:
        return 0
    LOGGER.info("starting stage temperature-sweep")
    LOGGER.info(
        "temperature jobs: %s models x %s modes x %s temperatures = %s; "
        "WARM pool %s; COLD off",
        len(TEMP_MODELS),
        len(TEMP_MODES),
        len(args.temperatures),
        len(jobs),
        TEMP_WARM_POOL_BLOCKS,
    )
    pending: list[tuple[str, list[str], Path]] = []
    for model, mode_name, kv_mode, warm_dtype, temperature, result_json in jobs:
        replay = temperature_replay_command(
            args,
            repo,
            model=model,
            kv_mode=kv_mode,
            warm_dtype=warm_dtype,
            temperature=temperature,
            result_json=result_json,
        )
        model_tag = "06b" if model.endswith("0.6B") else "17b"
        job_name = (
            f"temp-{model_tag}-{mode_name}-{temperature_tag(temperature)}"
        )
        command = srun_command(args, replay, job_name)
        LOGGER.info(
            "temperature job model=%s mode=%s temperature=%s warm=%s "
            "cold=0 result=%s",
            model,
            mode_name,
            f"{temperature:g}",
            TEMP_WARM_POOL_BLOCKS if kv_mode == "mixed" else 0,
            result_json,
        )
        LOGGER.info("%s", format_command(command))
        if args.dry_run:
            continue
        if temperature_json_is_complete(
            result_json,
            model=model,
            kv_mode=kv_mode,
            warm_dtype=warm_dtype,
            temperature=temperature,
            max_sessions=args.max_sessions,
        ):
            LOGGER.info("skipping %s; matching result JSON already exists", job_name)
            continue
        pending.append((job_name, command, result_json))

    if args.dry_run:
        return 0

    env = child_environment(repo)
    running: list[tuple[str, subprocess.Popen[bytes], Path]] = []
    exit_code = 0
    last_seen = len(finished_result_json(args, repo))
    unpublished = 0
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
                LOGGER.error(
                    "%s failed with exit code %s: %s",
                    job_name,
                    code,
                    result_json,
                )
            else:
                LOGGER.info("%s finished: %s", job_name, result_json)
        running = still_running
        finished = finished_result_json(args, repo)
        newly = len(finished) - last_seen
        if newly > 0:
            unpublished += newly
            last_seen = len(finished)
        if args.push_results and unpublished >= args.publish_every:
            try:
                publish_results(
                    args,
                    repo,
                    finished_count=last_seen,
                    stage="temperature-sweep",
                )
            except RuntimeError as exc:
                LOGGER.error("%s", exc)
            unpublished = 0
        if pending or running:
            time.sleep(POLL_SECONDS)

    if args.push_results:
        try:
            publish_results(
                args,
                repo,
                finished_count=len(finished_result_json(args, repo)),
                stage="temperature-sweep",
            )
        except RuntimeError as exc:
            LOGGER.error("%s", exc)
            exit_code = exit_code or 1
    LOGGER.info("stage temperature-sweep finished with exit code %s", exit_code)
    return exit_code


def run_campaign(args: argparse.Namespace, repo: Path) -> int:
    if not args.dry_run and str(repo).startswith("/tmp/"):
        raise SystemExit(
            f"{repo} is on local /tmp. Compute nodes cannot see that path. "
            "Copy the checkout under /home and relaunch from there."
        )
    args.repo_root_resolved = repo
    for launcher in (MULTITURN_LAUNCHER, COLD_LAUNCHER, REPLAY_SCRIPT):
        if not (repo / launcher).is_file():
            raise SystemExit(f"launcher is missing: {repo / launcher}")

    log_path = None
    if not args.dry_run:
        log_path = promptfix_result_dirs(repo)[0] / "combined_campaign.log"
    configure_logging(args.log_level, log_path)

    LOGGER.info("repository root %s", repo)
    LOGGER.info("0.6B prompt-fix directories: %s", ", ".join(
        str(path) for path in promptfix_result_dirs(repo)
    ))
    LOGGER.info("COLD results root %s", cold_results_root(repo, args.cold_results_root))
    if args.with_branches:
        jobs = planned_branch_json(args, repo)
        LOGGER.info(
            "branch-sweep stage: %s branches x modes %s x models %s x "
            "WARM pools %s = %s jobs; COLD off; overlay fixed prompt",
            len(BRANCH_FEATURE_BRANCHES),
            ",".join(BRANCH_MODES),
            ",".join(args.branch_models),
            ",".join(str(value) for value in args.branch_warm_pools),
            len(jobs),
        )
        for model, branch, path in jobs:
            LOGGER.info(
                "branch job model=%s branch=%s result=%s",
                model,
                branch,
                path,
            )
    else:
        LOGGER.info("branch-sweep stage disabled")
    if args.temperatures:
        LOGGER.info(
            "temperature results root %s; temperatures %s",
            temp_results_root(repo, args.temp_results_root),
            " ".join(f"{value:g}" for value in args.temperatures),
        )
    else:
        LOGGER.info("temperature stage disabled")
    LOGGER.info(
        "slurm account %s; max parallel jobs %s",
        args.account or "(none)",
        args.max_parallel_jobs,
    )
    if args.push_results:
        LOGGER.info(
            "finished JSON, logs, and SUMMARY.md will be committed and pushed "
            "every %s newly finished jobs",
            args.publish_every,
        )

    exit_code = 0
    published_count = 0
    promptfix_code, published_count = run_stage(
        name="qwen3-0.6b-promptfix",
        command=promptfix_command(args, repo),
        args=args,
        repo=repo,
        published_count=published_count,
    )
    if promptfix_code != 0:
        exit_code = promptfix_code
        LOGGER.error("0.6B prompt-fix stage failed with exit code %s", promptfix_code)

    cold_code, published_count = run_stage(
        name="cold-promptfix",
        command=cold_command(args, repo),
        args=args,
        repo=repo,
        published_count=published_count,
    )
    if cold_code != 0:
        exit_code = exit_code or cold_code
        LOGGER.error("COLD prompt-fix stage failed with exit code %s", cold_code)

    if args.with_branches:
        for model in args.branch_models:
            branch_code, published_count = run_stage(
                name=f"branch-promptfix-{model.split('/')[-1]}",
                command=branch_command(args, repo, model),
                args=args,
                repo=repo,
                published_count=published_count,
            )
            if branch_code != 0:
                exit_code = exit_code or branch_code
                LOGGER.error(
                    "branch-sweep stage for %s failed with exit code %s",
                    model,
                    branch_code,
                )

    temp_code = run_temperature_stage(args, repo)
    if temp_code != 0:
        exit_code = exit_code or temp_code
        LOGGER.error("temperature stage failed with exit code %s", temp_code)

    if exit_code == 0:
        LOGGER.info("combined prompt-fix and COLD campaign finished")
    else:
        LOGGER.error("combined campaign finished with failures")
    return exit_code


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    start = Path(__file__).resolve().parent
    repo = find_repo_root(args.repo_root, start)
    raise SystemExit(run_campaign(args, repo))


if __name__ == "__main__":
    main()
