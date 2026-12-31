#!/usr/bin/env python3
"""Run several multi-turn GSM8K sweep campaigns one after another.

Each campaign calls ``run_multiturn_branch_sweep.py``. That inner script
keeps up to ``--max-parallel-jobs`` one-GPU Slurm jobs in flight, skips runs
whose result JSON is already complete, and asks for another allocation if a
job ends first. Campaigns themselves still run one after another so each
WARM-size sweep can use the available GPUs. When a campaign finishes, this
wrapper starts the next campaign.

Leave the login-node command running, for example inside tmux::

    conda activate vllm024
    cd /home/shani.dayan/kv_cache_project
    PYTHONPATH=$PWD python experiments/scripts/run_multiturn_campaigns.py \\
      --account proj-27w --partition all --max-parallel-jobs 3 \\
      --gres gpu:1 --time 24:00:00 --cpus-per-task 2 --mem 32G

Pass ``--max-parallel-jobs 1`` for sequential one-GPU mode.
``--model Qwen/Qwen3-1.7B`` targets Qwen3-1.7B with the same KV budget,
WARM-pool sizes, and demotion thresholds. Watch 150-session Mixed runs on
1.7B: an earlier Bailian Mixed replay at that size stalled and timed out.
Qwen3-1.7B plus the 3.5 GiB KV budget needs a 12 GB GPU. On Lambda, pass
``--exclude lambda2`` or ``--constraint gpu_mem:12GB`` so Slurm does not
place those jobs on the 8 GB RTX 2080 node.

Default campaign order:

1. ``finish-1024``: remaining 200-session runs at the current 1024-block
   WARM pool, all branches and all four KV modes. Finished JSON is skipped.
2. ``warm-512``: mixed INT8 and mixed INT4 with a 512-block WARM pool.
3. ``warm-1536``: mixed INT8 and mixed INT4 with a 1536-block WARM pool.

WARM-size campaigns write to their own result directories so they cannot
overwrite or skip the 1024-block JSON files.

``--dry-run`` prints every campaign command and does not allocate a GPU.
``--campaigns warm-512 warm-1536`` runs only the selected campaigns.
``--push-results`` commits the finished JSON and a short summary after each
campaign, then pushes that commit to ``origin``. Logs and sweep worktrees
stay untracked.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.scripts.run_multiturn_branch_sweep import (
    DEFAULT_MODEL,
    LAMBDA_MAX_PARALLEL_JOBS,
    LAMBDA_PROJECT_ACCOUNT,
    SUPPORTED_SWEEP_MODELS,
    default_max_parallel_jobs,
    default_slurm_account,
    model_safe_name,
)


LOGGER = logging.getLogger("branch_campaigns")

DEFAULT_BRANCHES: tuple[str, ...] = (
    "main",
    "feature/cold-cpu-restore",
    "feature/shared-warm-prefix",
    "feature/overlap-demotion",
    "feature/recency-window",
)
ALL_MODES: tuple[str, ...] = (
    "mixed-int8",
    "all-hot",
    "uniform-int8",
    "mixed-int4",
)
MIXED_MODES: tuple[str, ...] = ("mixed-int8", "mixed-int4")
DEFAULT_SWEEP_RELATIVE = Path("experiments/scripts/run_multiturn_branch_sweep.py")
DEFAULT_BASE_RESULT_DIR = Path("experiments/results/gsm8k_multiturn")
DEFAULT_CAMPAIGN_STATE = Path(
    "experiments/results/gsm8k_multiturn/campaigns_state.json"
)
DEFAULT_CAMPAIGN_LOG = Path("experiments/results/gsm8k_multiturn/campaigns.log")


@dataclass(frozen=True)
class Campaign:
    """One sequential sweep: branches, modes, WARM size, and output directory."""

    name: str
    branches: tuple[str, ...]
    modes: tuple[str, ...]
    warm_pool_blocks: int
    result_dir: Path
    description: str

    @property
    def state_file(self) -> Path:
        return self.result_dir / "branch_sweep_state.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def find_repo_root(explicit: Path | None, start: Path) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() and (candidate / "experiments").is_dir():
            return candidate
    raise SystemExit(f"could not find repository root from {start}")


def campaign_result_dir(
    repo: Path,
    relative: Path,
    model: str,
    result_suffix: str = "",
) -> Path:
    name = relative.name
    if model != DEFAULT_MODEL:
        name = f"{name}_{model_safe_name(model)}"
    if result_suffix:
        name = f"{name}_{result_suffix}"
    return repo / relative.parent / name


def default_campaigns(
    repo: Path,
    branches: Sequence[str],
    model: str = DEFAULT_MODEL,
    result_suffix: str = "",
) -> dict[str, Campaign]:
    branch_tuple = tuple(branches)
    base = campaign_result_dir(
        repo, DEFAULT_BASE_RESULT_DIR, model, result_suffix
    )
    return {
        "finish-1024": Campaign(
            name="finish-1024",
            branches=branch_tuple,
            modes=ALL_MODES,
            warm_pool_blocks=1024,
            result_dir=base,
            description=(
                "Finish remaining 200-session runs at WARM pool 1024. "
                "Complete JSON files are skipped."
            ),
        ),
        "warm-512": Campaign(
            name="warm-512",
            branches=branch_tuple,
            modes=MIXED_MODES,
            warm_pool_blocks=512,
            result_dir=campaign_result_dir(
                repo,
                Path("experiments/results/gsm8k_multiturn_warm512"),
                model,
                result_suffix,
            ),
            description=(
                "Mixed INT8 and mixed INT4 with a 512-block WARM pool."
            ),
        ),
        "warm-1536": Campaign(
            name="warm-1536",
            branches=branch_tuple,
            modes=MIXED_MODES,
            warm_pool_blocks=1536,
            result_dir=campaign_result_dir(
                repo,
                Path("experiments/results/gsm8k_multiturn_warm1536"),
                model,
                result_suffix,
            ),
            description=(
                "Mixed INT8 and mixed INT4 with a 1536-block WARM pool."
            ),
        ),
    }


def load_campaign_state(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"schema_version": "gsm8k-multiturn-campaigns-1.0", "campaigns": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"campaign state is not an object: {path}")
    payload.setdefault("campaigns", {})
    return payload


def save_campaign_state(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sweep_command(
    args: argparse.Namespace,
    repo: Path,
    campaign: Campaign,
) -> list[str]:
    sweep_script = Path(args.sweep_script)
    if not sweep_script.is_absolute():
        sweep_script = repo / sweep_script
    command = [
        str(args.python),
        str(sweep_script),
        "--branches",
        *campaign.branches,
        "--modes",
        *campaign.modes,
        "--warm-pool-blocks",
        str(campaign.warm_pool_blocks),
        "--result-dir",
        str(campaign.result_dir),
        "--state-file",
        str(campaign.state_file),
        "--max-sessions",
        str(args.max_sessions),
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--model",
        args.model,
        "--max-parallel-jobs",
        str(args.max_parallel_jobs),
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
        f"{args.job_name}-{campaign.name}",
    ]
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
    if getattr(args, "overlay_prompt_fix", False):
        command.append("--overlay-prompt-fix")
    temperature = float(getattr(args, "temperature", 0.0) or 0.0)
    if temperature != 0.0:
        command.extend(["--temperature", f"{temperature:g}"])
    return command


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the remaining 1024-block sweep, then mixed-mode WARM-size "
            "campaigns. Each campaign can keep several one-GPU jobs in flight."
        )
    )
    parser.add_argument(
        "--campaigns",
        nargs="+",
        default=["finish-1024", "warm-512", "warm-1536"],
        choices=["finish-1024", "warm-512", "warm-1536"],
        help="Campaigns to run, in order. Default: %(default)s",
    )
    parser.add_argument(
        "--branches",
        nargs="+",
        default=list(DEFAULT_BRANCHES),
        help="Branches passed to every campaign. Default: %(default)s",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=None,
        choices=list(ALL_MODES),
        help=(
            "Optional mode override. finish-1024 uses these modes. "
            "WARM-size campaigns keep only the mixed modes from this list."
        ),
    )
    parser.add_argument(
        "--overlay-prompt-fix",
        action="store_true",
        help=(
            "Pass --overlay-prompt-fix to the inner branch sweep so feature "
            "branches run the current checkout's fixed GSM8K prompt."
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--sweep-script",
        type=Path,
        default=DEFAULT_SWEEP_RELATIVE,
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--max-sessions", type=int, default=200)
    parser.add_argument("--min-session-start-gap", type=float, default=0.0)
    parser.add_argument("--total-kv-budget-bytes", type=int, default=3758096384)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Model passed to every campaign sweep. Default: %(default)s. "
            "Qwen/Qwen3-1.7B uses the same KV budget and WARM settings."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help=(
            "Sampling temperature passed to every campaign sweep. "
            "0 is greedy decoding and keeps the current campaign default. "
            "Must be in [0, 2]. Default: 0."
        ),
    )
    parser.add_argument(
        "--result-suffix",
        default="",
        help=(
            "Optional suffix appended to every campaign result directory. "
            "Use this when a prompt or harness change must not skip or "
            "overwrite earlier JSON."
        ),
    )
    parser.add_argument("--campaign-state", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--push-results",
        action="store_true",
        help=(
            "After each campaign, commit result JSON and SUMMARY.md, then "
            "push to origin. Dry-run does not commit or push."
        ),
    )
    parser.add_argument(
        "--no-srun",
        action="store_true",
        help="Pass --no-srun through to the inner sweep.",
    )
    parser.add_argument(
        "--stop-on-failure",
        action="store_true",
        help="Stop the wrapper if a campaign exits non-zero.",
    )
    parser.add_argument(
        "--rerun-completed-campaigns",
        action="store_true",
        help="Run a campaign again even if campaign state already marks it done.",
    )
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
            "Maximum concurrent one-GPU jobs passed to each campaign sweep. "
            f"Default: {LAMBDA_MAX_PARALLEL_JOBS} on Lambda with "
            f"{LAMBDA_PROJECT_ACCOUNT}, otherwise 1."
        ),
    )
    parser.add_argument("--gres", default="gpu:1")
    parser.add_argument("--time", default="24:00:00")
    parser.add_argument("--mem", default="32G")
    parser.add_argument("--cpus-per-task", type=int, default=2)
    parser.add_argument("--job-name", default="gsm8k-branch-sweep")
    parser.add_argument(
        "--exclude",
        default="",
        help=(
            "Slurm node list to skip, forwarded to the inner sweep. "
            "Use lambda2 for Qwen3-1.7B so jobs stay off the 8 GB GPUs."
        ),
    )
    parser.add_argument(
        "--constraint",
        default="",
        help=(
            "Slurm node feature constraint, forwarded to the inner sweep. "
            "Use gpu_mem:12GB for Qwen3-1.7B."
        ),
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
    if args.account is None:
        args.account = default_slurm_account()
    if args.max_parallel_jobs is None:
        args.max_parallel_jobs = default_max_parallel_jobs(args.account)
    if args.max_parallel_jobs <= 0:
        parser.error("--max-parallel-jobs must be positive")
    if args.model not in SUPPORTED_SWEEP_MODELS:
        parser.error("--model must be one of: " + ", ".join(SUPPORTED_SWEEP_MODELS))
    if not 0.0 <= args.temperature <= 2.0:
        parser.error("--temperature must be in [0, 2]")
    seen: set[str] = set()
    ordered: list[str] = []
    for name in args.campaigns:
        if name not in seen:
            ordered.append(name)
            seen.add(name)
    args.campaigns = ordered
    return args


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


def run_campaigns(args: argparse.Namespace, repo: Path) -> int:
    campaigns = default_campaigns(
        repo, args.branches, args.model, args.result_suffix
    )
    if args.modes:
        selected = tuple(args.modes)
        mixed_selected = tuple(mode for mode in selected if mode in MIXED_MODES)
        campaigns = {
            name: replace(
                campaign,
                modes=selected if name == "finish-1024" else (mixed_selected or campaign.modes),
            )
            for name, campaign in campaigns.items()
        }
    base_result_dir = campaigns["finish-1024"].result_dir
    state_path = (
        args.campaign_state.expanduser().resolve()
        if args.campaign_state is not None
        else (base_result_dir / "campaigns_state.json")
    )
    log_path = None if args.dry_run else (base_result_dir / "campaigns.log")
    configure_logging(args.log_level, log_path)

    sweep_script = Path(args.sweep_script)
    if not sweep_script.is_absolute():
        sweep_script = repo / sweep_script
    if not sweep_script.is_file():
        raise SystemExit(f"sweep script is missing: {sweep_script}")

    state = load_campaign_state(state_path)
    campaign_records = state.setdefault("campaigns", {})
    if not isinstance(campaign_records, dict):
        raise SystemExit("campaign state field 'campaigns' is not an object")

    LOGGER.info("repository root %s", repo)
    LOGGER.info("campaign state %s", state_path)
    LOGGER.info("model %s", args.model)
    LOGGER.info(
        "slurm account %s; max parallel jobs %s",
        args.account or "(none)",
        args.max_parallel_jobs,
    )
    if args.exclude or args.constraint:
        LOGGER.info(
            "slurm exclude %s; constraint %s",
            args.exclude or "(none)",
            args.constraint or "(none)",
        )
    LOGGER.info("campaigns: %s", ", ".join(args.campaigns))
    if args.push_results:
        LOGGER.info("finished JSON and SUMMARY.md will be committed and pushed")

    exit_code = 0
    for name in args.campaigns:
        campaign = campaigns[name]
        record = campaign_records.get(name)
        already_done = (
            isinstance(record, dict) and record.get("status") == "done"
        )
        if already_done and not args.rerun_completed_campaigns:
            LOGGER.info("skipping campaign %s; already marked done", name)
            continue

        command = sweep_command(args, repo, campaign)
        LOGGER.info("starting campaign %s: %s", name, campaign.description)
        LOGGER.info("result directory %s", campaign.result_dir)
        LOGGER.info("%s", format_command(command))
        start_time = utc_now()
        if not args.dry_run:
            campaign_records[name] = {
                "status": "running",
                "start_time": start_time,
                "end_time": None,
                "exit_code": None,
                "result_dir": str(campaign.result_dir),
                "warm_pool_blocks": campaign.warm_pool_blocks,
            }
            state["updated_at"] = utc_now()
            save_campaign_state(state_path, state)

        completed = subprocess.run(command, cwd=repo, check=False)
        LOGGER.info(
            "campaign %s finished with exit code %s",
            name,
            completed.returncode,
        )
        if args.dry_run:
            continue

        campaign_records[name] = {
            "status": "done" if completed.returncode == 0 else "failed",
            "start_time": start_time,
            "end_time": utc_now(),
            "exit_code": completed.returncode,
            "result_dir": str(campaign.result_dir),
            "warm_pool_blocks": campaign.warm_pool_blocks,
        }
        state["updated_at"] = utc_now()
        save_campaign_state(state_path, state)

        if completed.returncode != 0:
            exit_code = completed.returncode
            if args.stop_on_failure:
                LOGGER.error("stopping after failed campaign %s", name)
                if args.push_results:
                    try:
                        publish_campaign_results(repo, campaigns, args)
                    except RuntimeError as exc:
                        LOGGER.error("%s", exc)
                return exit_code
            LOGGER.error(
                "campaign %s failed; continuing with the next campaign",
                name,
            )

        if args.push_results:
            try:
                publish_campaign_results(repo, campaigns, args)
            except RuntimeError as exc:
                LOGGER.error("%s", exc)
                exit_code = exit_code or 1

    if exit_code == 0:
        LOGGER.info("all selected campaigns finished")
    else:
        LOGGER.error("one or more campaigns failed")
    return exit_code


def git_executable() -> str:
    system_git = Path("/usr/bin/git")
    if system_git.is_file():
        return str(system_git)
    return "git"


def run_git(repo: Path, args: Sequence[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        [git_executable(), *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
    )
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return completed


def summary_row(result_dir: Path, json_path: Path) -> dict[str, object] | None:
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    accuracy = payload.get("accuracy")
    exact = None
    scored = None
    parse_failures = None
    if isinstance(accuracy, dict):
        exact = accuracy.get("n_exact_match")
        scored = accuracy.get("n_completed_scored")
        parse_failures = accuracy.get("n_parse_failures")
    return {
        "result_dir": result_dir.name,
        "file": json_path.name,
        "mode": payload.get("kv_mode"),
        "warm_dtype": payload.get("warm_dtype"),
        "exact": exact,
        "scored": scored,
        "parse_failures": parse_failures,
        "completed": payload.get("completed_sessions"),
        "evicted": payload.get("evicted_sessions"),
        "accuracy_exact_match": payload.get("accuracy_exact_match"),
    }


def write_results_summary(
    campaigns: dict[str, Campaign],
    campaign_names: Sequence[str],
    destination: Path,
) -> Path:
    rows: list[dict[str, object]] = []
    for name in campaign_names:
        result_dir = campaigns[name].result_dir
        if not result_dir.is_dir():
            continue
        for json_path in sorted(result_dir.glob("*.json")):
            if json_path.name.endswith("_state.json"):
                continue
            row = summary_row(result_dir, json_path)
            if row is not None and row["completed"] is not None:
                rows.append(row)
    lines = [
        "# GSM8K multi-turn campaign results",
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


def publishable_result_paths(
    repo: Path,
    campaigns: dict[str, Campaign],
    campaign_names: Sequence[str],
    summary_path: Path,
) -> list[Path]:
    paths: list[Path] = []
    for name in campaign_names:
        result_dir = campaigns[name].result_dir
        if not result_dir.is_dir():
            continue
        for json_path in sorted(result_dir.glob("*.json")):
            paths.append(json_path)
    if summary_path.is_file():
        paths.append(summary_path)
    relative: list[Path] = []
    for path in paths:
        relative.append(path.resolve().relative_to(repo.resolve()))
    return relative


def publish_campaign_results(
    repo: Path,
    campaigns: dict[str, Campaign],
    args: argparse.Namespace,
) -> None:
    summary_path = campaigns["finish-1024"].result_dir / "SUMMARY.md"
    write_results_summary(campaigns, args.campaigns, summary_path)
    paths = publishable_result_paths(repo, campaigns, args.campaigns, summary_path)
    if not paths:
        LOGGER.info("no result JSON to publish yet")
        return
    staged = run_git(repo, ["diff", "--cached", "--name-only"]).stdout.splitlines()
    if staged:
        raise RuntimeError(
            "refusing to publish results while other files are staged: "
            + ", ".join(staged)
        )
    run_git(repo, ["add", "--", *[str(path) for path in paths]])
    pending = run_git(repo, ["diff", "--cached", "--name-only"]).stdout.strip()
    if not pending:
        LOGGER.info("result files are already committed")
    else:
        suffix = args.result_suffix or "campaign"
        run_git(
            repo,
            [
                "commit",
                "-m",
                f"Record {args.model} GSM8K {suffix} campaign results.",
            ],
        )
        LOGGER.info("committed result files")
    push = run_git(repo, ["push", "origin", "HEAD"], check=False)
    if push.returncode != 0:
        detail = (push.stderr or push.stdout).strip()
        raise RuntimeError(f"git push origin HEAD failed: {detail}")
    LOGGER.info("pushed result commit to origin")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    start = Path(__file__).resolve().parent
    repo = find_repo_root(args.repo_root, start)
    raise SystemExit(run_campaigns(args, repo))


if __name__ == "__main__":
    main()
