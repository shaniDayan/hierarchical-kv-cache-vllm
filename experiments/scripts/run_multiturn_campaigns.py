#!/usr/bin/env python3
"""Run several multi-turn GSM8K sweep campaigns one after another.

Each campaign calls ``run_multiturn_branch_sweep.py``. That inner script
requests one Slurm GPU with ``srun``, skips runs whose result JSON is already
complete, and asks for another allocation if the 24-hour job ends first.
When a campaign finishes, the allocation is released. This wrapper then
starts the next campaign, which requests a new GPU.

Leave the login-node command running, for example inside tmux::

    conda activate vllm024
    cd /home/shani.dayan/kv_cache_project
    PYTHONPATH=$PWD python experiments/scripts/run_multiturn_campaigns.py \\
      --account 02360370-win26 --partition all --qos courseqos \\
      --gres gpu:1 --time 24:00:00 --cpus-per-task 2 --mem 32G

Default campaign order:

1. ``finish-1024``: remaining 200-session runs at the current 1024-block
   WARM pool, all branches and all four KV modes. Finished JSON is skipped.
2. ``warm-512``: mixed INT8 and mixed INT4 with a 512-block WARM pool.
3. ``warm-1536``: mixed INT8 and mixed INT4 with a 1536-block WARM pool.

WARM-size campaigns write to their own result directories so they cannot
overwrite or skip the 1024-block JSON files.

``--dry-run`` prints every campaign command and does not allocate a GPU.
``--campaigns warm-512 warm-1536`` runs only the selected campaigns.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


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


def default_campaigns(repo: Path, branches: Sequence[str]) -> dict[str, Campaign]:
    branch_tuple = tuple(branches)
    base = repo / DEFAULT_BASE_RESULT_DIR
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
            result_dir=repo / "experiments/results/gsm8k_multiturn_warm512",
            description=(
                "Mixed INT8 and mixed INT4 with a 512-block WARM pool."
            ),
        ),
        "warm-1536": Campaign(
            name="warm-1536",
            branches=branch_tuple,
            modes=MIXED_MODES,
            warm_pool_blocks=1536,
            result_dir=repo / "experiments/results/gsm8k_multiturn_warm1536",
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
    if args.dry_run:
        command.append("--dry-run")
    if args.no_srun:
        command.append("--no-srun")
    return command


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the remaining 1024-block sweep, then mixed-mode WARM-size "
            "campaigns, requesting a new Slurm GPU for each campaign."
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
    parser.add_argument("--campaign-state", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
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
    parser.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT", ""))
    parser.add_argument("--qos", default=os.environ.get("SLURM_QOS", ""))
    parser.add_argument("--gres", default="gpu:1")
    parser.add_argument("--time", default="24:00:00")
    parser.add_argument("--mem", default="32G")
    parser.add_argument("--cpus-per-task", type=int, default=2)
    parser.add_argument("--job-name", default="gsm8k-branch-sweep")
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
    campaigns = default_campaigns(repo, args.branches)
    state_path = (
        args.campaign_state.expanduser().resolve()
        if args.campaign_state is not None
        else (repo / DEFAULT_CAMPAIGN_STATE)
    )
    log_path = None if args.dry_run else (repo / DEFAULT_CAMPAIGN_LOG)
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
    LOGGER.info("campaigns: %s", ", ".join(args.campaigns))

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
                return exit_code
            LOGGER.error(
                "campaign %s failed; continuing with the next campaign",
                name,
            )

    if exit_code == 0:
        LOGGER.info("all selected campaigns finished")
    else:
        LOGGER.error("one or more campaigns failed")
    return exit_code


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    start = Path(__file__).resolve().parent
    repo = find_repo_root(args.repo_root, start)
    raise SystemExit(run_campaigns(args, repo))


if __name__ == "__main__":
    main()
