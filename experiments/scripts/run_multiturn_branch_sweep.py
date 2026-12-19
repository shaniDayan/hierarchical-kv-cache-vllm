#!/usr/bin/env python3
"""Sweep the timed multi-turn GSM8K replay across git branches.

Launch from a login node after activating the GPU Python environment that
can import this checkout of vLLM (on this cluster that is typically
``vllm024``)::

    conda activate vllm024
    cd /path/to/hierarchical-kv-cache-vllm
    PYTHONPATH=$PWD python experiments/scripts/run_multiturn_branch_sweep.py \\
      --account 02360370 --partition all --gres gpu:1 --time 08:00:00 \\
      --cpus-per-task 2 --mem 32G

If ``$SLURM_JOB_ID`` is empty the process requests one GPU with ``srun`` and
re-executes itself inside that allocation. Each branch is fetched, checked
out, and evaluated with ``run_gsm8k_multiturn_replay.py``. Progress lives in
``experiments/results/gsm8k_multiturn/branch_sweep_state.json``. A branch is
``done`` only after that run writes valid result JSON with the expected keys
and a successful exit. If the allocation hits its time limit, the current
branch stays ``running`` (or ``failed`` after a real error). Re-running the
same command reads the state file, skips finished branches, requests a new
``srun`` allocation, and continues the unfinished work.

``--dry-run`` prints the plan and does not allocate a GPU or switch branches.
``--force-rerun BRANCH`` ignores a previous ``done`` status for one branch.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


LOGGER = logging.getLogger("branch_sweep")

STATE_SCHEMA_VERSION = "gsm8k-multiturn-branch-sweep-1.0"
STASH_MESSAGE = "multiturn-branch-sweep autostash"
SURVIVAL_SCRIPT_NAME = "run_multiturn_branch_sweep.py"
DEFAULT_STATE_NAME = "branch_sweep_state.json"
DEFAULT_SWEEP_LOG_NAME = "branch_sweep.log"

# feature/int4-warm is omitted: that tip does not contain
# experiments/scripts/run_gsm8k_multiturn_replay.py. Pass --branches to add it
# after the harness lands there.
DEFAULT_BRANCHES: tuple[str, ...] = (
    "main",
    "feature/cold-cpu-restore",
    "feature/shared-warm-prefix",
    "feature/overlap-demotion",
    "feature/recency-window",
)

DEFAULT_REPLAY_RELATIVE = Path("experiments/scripts/run_gsm8k_multiturn_replay.py")
DEFAULT_RESULT_DIR_RELATIVE = Path("experiments/results/gsm8k_multiturn")

# Exact mixed INT8 150-session command from the task statement.
DEFAULT_KV_MODE = "mixed"
DEFAULT_WARM_DTYPE = "int8"
DEFAULT_TOTAL_KV_BUDGET_BYTES = 3758096384
DEFAULT_WARM_POOL_BLOCKS = 1024
DEFAULT_DEMOTION_START = 0.70
DEFAULT_DEMOTION_STOP = 0.55
DEFAULT_MIN_SESSION_START_GAP = 15.0
DEFAULT_MAX_SESSIONS = 150
DEFAULT_TIME_SCALE = 1.0
DEFAULT_TIMEOUT = 7200

# This user's course QOS allows one job, one GPU, and two CPUs, with a
# one-day wall. Eight hours is long enough for several 7200s replays and
# still leaves room under that cap. Override the flags on another cluster.
DEFAULT_PARTITION = "all"
DEFAULT_GRES = "gpu:1"
DEFAULT_TIME = "08:00:00"
DEFAULT_MEM = "32G"
DEFAULT_CPUS_PER_TASK = 2
DEFAULT_JOB_NAME = "gsm8k-branch-sweep"

REQUIRED_RESULT_KEYS: tuple[str, ...] = (
    "accuracy_exact_match",
    "completed_sessions",
    "selected_sessions",
    "kv_mode",
    "schema_version",
    "termination",
    "validation",
)

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
VALID_STATUSES = {STATUS_PENDING, STATUS_RUNNING, STATUS_DONE, STATUS_FAILED}

# Set while a replay child is alive so SIGTERM from Slurm can stop it.
_ACTIVE_CHILD: subprocess.Popen[str] | None = None
_SHUTDOWN_REQUESTED = False


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def branch_safe_name(branch: str) -> str:
    """Turn ``feature/foo`` into a single path component."""
    cleaned = branch.strip().replace("\\", "/")
    cleaned = cleaned.replace("/", "_")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = cleaned.strip("._-")
    if not cleaned:
        raise ValueError(f"branch name {branch!r} is empty after sanitizing")
    return cleaned


def format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def find_repo_root(explicit: Path | None, start: Path) -> Path:
    """Locate the git checkout that owns this sweep.

    The survival copy of this script lives under the results directory, so
    ``Path(__file__).parents[2]`` is not always the repository root.
    """
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not (root / ".git").exists():
            raise SystemExit(f"--repo-root {root} is not a git checkout")
        return root
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() and (candidate / "experiments").is_dir():
            return candidate
    cwd = Path.cwd().resolve()
    if (cwd / ".git").exists():
        return cwd
    raise SystemExit(
        "could not find the repository root; pass --repo-root or run from the checkout"
    )


def in_slurm_allocation() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID", "").strip())


@dataclass
class BranchRecord:
    """Persistent status for one branch."""

    status: str = STATUS_PENDING
    start_time: str | None = None
    end_time: str | None = None
    result_json: str | None = None
    exit_code: int | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "result_json": self.result_json,
            "exit_code": self.exit_code,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> BranchRecord:
        data = payload or {}
        status = str(data.get("status") or STATUS_PENDING)
        if status not in VALID_STATUSES:
            status = STATUS_PENDING
        exit_code = data.get("exit_code")
        if exit_code is not None:
            try:
                exit_code = int(exit_code)
            except (TypeError, ValueError):
                exit_code = None
        return cls(
            status=status,
            start_time=data.get("start_time"),
            end_time=data.get("end_time"),
            result_json=data.get("result_json"),
            exit_code=exit_code,
            last_error=data.get("last_error"),
        )


@dataclass
class SweepState:
    """On-disk sweep progress, including git restore metadata."""

    branches: dict[str, BranchRecord] = field(default_factory=dict)
    original_branch: str | None = None
    original_commit: str | None = None
    stash_created: bool = False
    updated_at: str | None = None

    def record_for(self, branch: str, result_json: Path) -> BranchRecord:
        record = self.branches.get(branch)
        if record is None:
            record = BranchRecord(result_json=str(result_json))
            self.branches[branch] = record
        elif not record.result_json:
            record.result_json = str(result_json)
        return record

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "updated_at": self.updated_at,
            "original_branch": self.original_branch,
            "original_commit": self.original_commit,
            "stash_created": self.stash_created,
            "branches": {
                name: record.to_dict() for name, record in self.branches.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SweepState:
        raw_branches = payload.get("branches") or {}
        branches: dict[str, BranchRecord] = {}
        if isinstance(raw_branches, dict):
            for name, record in raw_branches.items():
                if isinstance(record, dict):
                    branches[str(name)] = BranchRecord.from_dict(record)
        return cls(
            branches=branches,
            original_branch=payload.get("original_branch"),
            original_commit=payload.get("original_commit"),
            stash_created=bool(payload.get("stash_created")),
            updated_at=payload.get("updated_at"),
        )


class StateStore:
    """Load and atomically replace the JSON state file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> SweepState:
        if not self.path.is_file():
            LOGGER.info("no state file at %s; starting a new sweep", self.path)
            return SweepState()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"could not read state file {self.path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise SystemExit(f"state file {self.path} is not a JSON object")
        state = SweepState.from_dict(payload)
        LOGGER.info("loaded state from %s", self.path)
        return state

    def save(self, state: SweepState) -> None:
        state.updated_at = utc_now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(state.to_dict(), indent=2, sort_keys=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=self.path.name + ".",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        LOGGER.info("wrote state %s", self.path)


def run_git(
    repo: Path,
    args: Sequence[str],
    *,
    check: bool = True,
    capture: bool = True,
) -> subprocess.CompletedProcess[str]:
    command = ["git", *args]
    LOGGER.info("git %s", format_command(list(args)))
    completed = subprocess.run(
        command,
        cwd=repo,
        check=False,
        capture_output=capture,
        text=True,
    )
    if capture and completed.stdout.strip():
        LOGGER.info("git stdout: %s", completed.stdout.strip())
    if capture and completed.stderr.strip():
        LOGGER.info("git stderr: %s", completed.stderr.strip())
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            f"git {format_command(list(args))} failed with {completed.returncode}: {detail}"
        )
    return completed


def git_output(repo: Path, args: Sequence[str]) -> str:
    return run_git(repo, args, check=True, capture=True).stdout.strip()


def current_branch_name(repo: Path) -> str:
    name = git_output(repo, ["rev-parse", "--abbrev-ref", "HEAD"])
    if name == "HEAD":
        return git_output(repo, ["rev-parse", "HEAD"])
    return name


def tracked_dirty_paths(repo: Path) -> list[str]:
    porcelain = git_output(repo, ["status", "--porcelain"])
    dirty: list[str] = []
    for line in porcelain.splitlines():
        if not line or line.startswith("??"):
            continue
        dirty.append(line)
    return dirty


def find_autostash(repo: Path) -> str | None:
    listing = git_output(repo, ["stash", "list"])
    for line in listing.splitlines():
        if STASH_MESSAGE in line:
            # Example: stash@{0}: On main: multiturn-branch-sweep autostash
            return line.split(":", 1)[0].strip()
    return None


def stash_tracked_changes(repo: Path, state: SweepState, store: StateStore) -> None:
    """Stash tracked modifications so later checkouts cannot fail dirty."""
    existing = find_autostash(repo)
    if existing is not None:
        LOGGER.info("reusing existing autostash %s", existing)
        state.stash_created = True
        store.save(state)
        return
    dirty = tracked_dirty_paths(repo)
    if not dirty:
        LOGGER.info("working tree has no tracked modifications")
        return
    LOGGER.info("stashing tracked changes before branch checkouts: %s", dirty)
    run_git(repo, ["stash", "push", "-m", STASH_MESSAGE])
    state.stash_created = True
    store.save(state)
    leftover = tracked_dirty_paths(repo)
    if leftover:
        raise RuntimeError(
            "tracked files are still dirty after stash: " + ", ".join(leftover)
        )


def restore_original_checkout(
    repo: Path,
    state: SweepState,
    store: StateStore,
) -> None:
    """Return to the starting branch and pop the sweep autostash."""
    target = state.original_branch
    if target:
        LOGGER.info("restoring original checkout %s", target)
        try:
            if re.fullmatch(r"[0-9a-f]{7,40}", target):
                run_git(repo, ["checkout", "--detach", target])
            else:
                run_git(repo, ["checkout", target])
        except RuntimeError as exc:
            LOGGER.error("could not restore original checkout %s: %s", target, exc)
            return
    stash_ref = find_autostash(repo)
    if state.stash_created or stash_ref is not None:
        if stash_ref is None:
            LOGGER.info("autostash was recorded but is no longer present")
            state.stash_created = False
            store.save(state)
            return
        LOGGER.info("restoring autostash %s", stash_ref)
        popped = run_git(repo, ["stash", "pop", stash_ref], check=False)
        if popped.returncode != 0:
            LOGGER.error(
                "git stash pop failed; resolve the working tree before the next checkout"
            )
            return
        state.stash_created = False
        store.save(state)


def remote_branch_exists(repo: Path, branch: str) -> bool:
    completed = run_git(
        repo,
        ["rev-parse", "--verify", f"refs/remotes/origin/{branch}"],
        check=False,
    )
    return completed.returncode == 0


def local_branch_exists(repo: Path, branch: str) -> bool:
    completed = run_git(
        repo,
        ["rev-parse", "--verify", f"refs/heads/{branch}"],
        check=False,
    )
    return completed.returncode == 0


def checkout_branch(repo: Path, branch: str) -> None:
    """Fetch ``branch`` and check it out, creating a local tracking branch if needed."""
    LOGGER.info("fetching origin for branch %s", branch)
    fetch = run_git(repo, ["fetch", "origin", branch], check=False)
    if fetch.returncode != 0:
        # A local-only branch can still be evaluated after a broader fetch.
        LOGGER.info("targeted fetch failed; fetching all of origin")
        run_git(repo, ["fetch", "origin"])

    if local_branch_exists(repo, branch):
        run_git(repo, ["checkout", branch])
    elif remote_branch_exists(repo, branch):
        run_git(repo, ["checkout", "-B", branch, f"origin/{branch}"])
        run_git(repo, ["branch", "--set-upstream-to", f"origin/{branch}", branch])
    else:
        raise RuntimeError(f"branch {branch!r} does not exist locally or on origin")

    upstream = run_git(
        repo,
        ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
        check=False,
    )
    if upstream.returncode == 0 and remote_branch_exists(repo, branch):
        LOGGER.info("fast-forwarding %s to origin/%s if possible", branch, branch)
        merge = run_git(
            repo,
            ["merge", "--ff-only", f"origin/{branch}"],
            check=False,
        )
        if merge.returncode != 0:
            raise RuntimeError(
                f"could not fast-forward {branch} to origin/{branch}; "
                "resolve the local branch before sweeping"
            )

    gitmodules = repo / ".gitmodules"
    vllm_git = repo / "external" / "vllm" / ".git"
    if gitmodules.is_file() or vllm_git.exists():
        LOGGER.info("updating submodules after checkout of %s", branch)
        run_git(repo, ["submodule", "update", "--init", "--recursive"])
    else:
        LOGGER.info("external/vllm is not a submodule; skipping git submodule update")

    leftover = tracked_dirty_paths(repo)
    if leftover:
        raise RuntimeError(
            "checkout left tracked files dirty: " + ", ".join(leftover)
        )


def child_environment(repo: Path) -> dict[str, str]:
    """Environment for the replay process.

    PYTHONPATH includes the checkout and the vendored vLLM tree. CUDA device
    selection is left to Slurm when it already set CUDA_VISIBLE_DEVICES.
    """
    env = os.environ.copy()
    python_paths = [str(repo), str(repo / "external" / "vllm")]
    current = env.get("PYTHONPATH", "")
    if current:
        python_paths.append(current)
    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    if "CUDA_VISIBLE_DEVICES" not in env:
        LOGGER.info("CUDA_VISIBLE_DEVICES is unset; leaving GPU selection to the runtime")
    else:
        LOGGER.info("CUDA_VISIBLE_DEVICES=%s", env["CUDA_VISIBLE_DEVICES"])
    return env


def replay_command(
    args: argparse.Namespace,
    repo: Path,
    result_json: Path,
) -> list[str]:
    replay_script = Path(args.replay_script)
    if not replay_script.is_absolute():
        replay_script = repo / replay_script
    return [
        str(args.python),
        str(replay_script),
        "--kv-mode",
        args.kv_mode,
        "--warm-dtype",
        args.warm_dtype,
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--warm-pool-blocks",
        str(args.warm_pool_blocks),
        "--demotion-start-utilization",
        f"{args.demotion_start_utilization:.2f}",
        "--demotion-stop-utilization",
        f"{args.demotion_stop_utilization:.2f}",
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--max-sessions",
        str(args.max_sessions),
        "--time-scale",
        f"{args.time_scale:.1f}" if float(args.time_scale).is_integer() else f"{args.time_scale:g}",
        "--timeout",
        str(args.timeout),
        "--result-json",
        str(result_json),
    ]


def result_json_path(result_dir: Path, branch: str) -> Path:
    return result_dir / f"{branch_safe_name(branch)}.json"


def load_result_payload(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"result JSON does not exist: {path}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"result JSON is not valid JSON: {exc}"
    if not isinstance(payload, dict):
        return None, "result JSON is not an object"
    return payload, None


def validate_result_payload(
    payload: dict[str, Any],
    *,
    max_sessions: int,
    kv_mode: str,
) -> str | None:
    """Return an error string unless the payload is a finished replay."""
    missing = [key for key in REQUIRED_RESULT_KEYS if key not in payload]
    if missing:
        return "result JSON is missing keys: " + ", ".join(missing)

    completed = payload.get("completed_sessions")
    selected = payload.get("selected_sessions")
    if not isinstance(completed, int) or isinstance(completed, bool):
        return f"completed_sessions is {completed!r}"
    if not isinstance(selected, int) or isinstance(selected, bool):
        return f"selected_sessions is {selected!r}"
    if completed <= 0:
        return f"completed_sessions is {completed}"
    if completed != selected:
        return f"completed_sessions {completed} != selected_sessions {selected}"
    if selected != max_sessions:
        return f"selected_sessions is {selected}, expected {max_sessions}"

    accuracy = payload.get("accuracy_exact_match")
    if not isinstance(accuracy, (int, float)) or isinstance(accuracy, bool):
        return f"accuracy_exact_match is {accuracy!r}"
    if not math.isfinite(float(accuracy)):
        return f"accuracy_exact_match is not finite: {accuracy!r}"

    if payload.get("kv_mode") != kv_mode:
        return f"kv_mode is {payload.get('kv_mode')!r}, expected {kv_mode!r}"

    termination = payload.get("termination")
    if not isinstance(termination, dict):
        return "termination is not an object"
    if termination.get("timed_out") or termination.get("status") != "completed":
        return (
            "termination status is "
            f"{termination.get('status')!r}, timed_out={termination.get('timed_out')!r}"
        )

    validation = payload.get("validation")
    if not isinstance(validation, dict):
        return "validation is not an object"
    if validation.get("passed") is not True:
        return "validation did not pass"
    return None


def inspect_finished_result(
    path: Path,
    *,
    max_sessions: int,
    kv_mode: str,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    payload, error = load_result_payload(path)
    if payload is None:
        return False, error, None
    problem = validate_result_payload(
        payload, max_sessions=max_sessions, kv_mode=kv_mode
    )
    if problem is not None:
        return False, problem, payload
    return True, None, payload


def install_signal_handlers() -> None:
    def _handle(signum: int, _frame: Any) -> None:
        global _SHUTDOWN_REQUESTED
        _SHUTDOWN_REQUESTED = True
        LOGGER.warning("received signal %s; stopping the current replay", signum)
        child = _ACTIVE_CHILD
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)


def stream_child_output(
    child: subprocess.Popen[str],
    log_path: Path,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    assert child.stdout is not None
    with log_path.open("a", encoding="utf-8") as log_handle:
        for line in child.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_handle.write(line)
            log_handle.flush()
    return child.wait()


def run_replay(
    command: Sequence[str],
    *,
    repo: Path,
    env: dict[str, str],
    capture_log: Path,
) -> int:
    global _ACTIVE_CHILD
    LOGGER.info("running %s", format_command(command))
    capture_log.parent.mkdir(parents=True, exist_ok=True)
    with capture_log.open("a", encoding="utf-8") as log_handle:
        log_handle.write(f"\n# {utc_now()} {format_command(command)}\n")
    child = subprocess.Popen(
        list(command),
        cwd=repo,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    _ACTIVE_CHILD = child
    try:
        return stream_child_output(child, capture_log)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        _ACTIVE_CHILD = None


def killed_by_signal(exit_code: int | None) -> bool:
    if exit_code is None:
        return True
    if exit_code < 0:
        return True
    # Shell convention: 128 + signal number. Slurm time limits use SIGTERM/SIGKILL.
    return exit_code in {128 + signal.SIGTERM, 128 + signal.SIGKILL, 128 + signal.SIGINT}


def branch_needs_run(
    record: BranchRecord,
    result_path: Path,
    *,
    force: bool,
    max_sessions: int,
    kv_mode: str,
) -> bool:
    if force:
        return True
    finished, _, _ = inspect_finished_result(
        result_path, max_sessions=max_sessions, kv_mode=kv_mode
    )
    if record.status == STATUS_DONE and finished:
        return False
    if finished and record.status != STATUS_RUNNING:
        # A complete JSON from an earlier run can retire a pending branch.
        return False
    return True


def mark_done_from_existing(
    record: BranchRecord,
    result_path: Path,
    payload: dict[str, Any],
) -> None:
    record.status = STATUS_DONE
    record.result_json = str(result_path)
    record.exit_code = 0 if record.exit_code is None else record.exit_code
    record.last_error = None
    if record.end_time is None:
        record.end_time = utc_now()
    LOGGER.info(
        "branch already has a complete result: accuracy_exact_match=%s completed_sessions=%s",
        payload.get("accuracy_exact_match"),
        payload.get("completed_sessions"),
    )


def copy_survival_script(source: Path, result_dir: Path) -> Path:
    """Keep a copy of this orchestrator where git checkout cannot delete it."""
    result_dir.mkdir(parents=True, exist_ok=True)
    destination = result_dir / SURVIVAL_SCRIPT_NAME
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
        LOGGER.info("copied orchestrator to %s", destination)
    return destination


def srun_command(
    args: argparse.Namespace,
    script_path: Path,
    forwarded: Sequence[str],
) -> list[str]:
    command = [
        "srun",
        f"--partition={args.partition}",
        f"--gres={args.gres}",
        f"--time={args.time}",
        f"--mem={args.mem}",
        f"--cpus-per-task={args.cpus_per_task}",
        f"--job-name={args.job_name}",
        "--ntasks=1",
        "--export=ALL",
    ]
    if args.account:
        command.append(f"--account={args.account}")
    if args.qos:
        command.append(f"--qos={args.qos}")
    if args.nodelist:
        command.append(f"--nodelist={args.nodelist}")
    if args.exclude:
        command.append(f"--exclude={args.exclude}")
    if args.constraint:
        command.append(f"--constraint={args.constraint}")
    for extra in args.srun_extra:
        command.append(extra)
    command.extend([str(args.python), str(script_path), *forwarded])
    return command


def forwarded_cli_args(argv: Sequence[str], repo: Path) -> list[str]:
    """Rebuild argv for the allocation, pinning --repo-root."""
    forwarded = list(argv)
    if "--repo-root" not in forwarded:
        forwarded.extend(["--repo-root", str(repo)])
    return forwarded


def print_summary(
    branches: Sequence[str],
    state: SweepState,
    result_dir: Path,
    *,
    max_sessions: int,
    kv_mode: str,
) -> None:
    headers = (
        "branch",
        "status",
        "accuracy_exact_match",
        "completed_sessions",
        "exit_code",
        "result_json",
    )
    rows: list[tuple[str, ...]] = []
    for branch in branches:
        record = state.branches.get(branch, BranchRecord())
        path = Path(record.result_json) if record.result_json else result_json_path(
            result_dir, branch
        )
        finished, _, payload = inspect_finished_result(
            path, max_sessions=max_sessions, kv_mode=kv_mode
        )
        accuracy = ""
        completed = ""
        if payload is not None:
            if payload.get("accuracy_exact_match") is not None:
                accuracy = str(payload.get("accuracy_exact_match"))
            if payload.get("completed_sessions") is not None:
                selected = payload.get("selected_sessions")
                completed = f"{payload.get('completed_sessions')}/{selected}"
        status = record.status
        if finished and status != STATUS_DONE:
            status = f"{status} (json complete)"
        rows.append(
            (
                branch,
                status,
                accuracy,
                completed,
                "" if record.exit_code is None else str(record.exit_code),
                str(path),
            )
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def _fmt(row: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))

    print()
    print("GSM8K multi-turn branch sweep")
    print(_fmt(headers))
    print(_fmt(tuple("-" * width for width in widths)))
    for row in rows:
        print(_fmt(row))
    print()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the mixed INT8 multi-turn GSM8K replay on each git branch, "
            "requesting a Slurm GPU allocation when started from a login node."
        )
    )
    parser.add_argument(
        "--branches",
        nargs="+",
        default=list(DEFAULT_BRANCHES),
        help="Branches to evaluate, in order. Default: %(default)s",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help=(
            "JSON state path. Default: "
            "<result-dir>/branch_sweep_state.json"
        ),
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=None,
        help="Directory for result JSON, logs, and state. Default: experiments/results/gsm8k_multiturn",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Git checkout to sweep. Default: discovered from this script or the cwd.",
    )
    parser.add_argument(
        "--replay-script",
        type=Path,
        default=DEFAULT_REPLAY_RELATIVE,
        help="Replay script path, relative to the repo root unless absolute.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used for srun and the replay. Default: this process.",
    )
    parser.add_argument("--kv-mode", default=DEFAULT_KV_MODE)
    parser.add_argument("--warm-dtype", default=DEFAULT_WARM_DTYPE)
    parser.add_argument(
        "--total-kv-budget-bytes",
        type=int,
        default=DEFAULT_TOTAL_KV_BUDGET_BYTES,
    )
    parser.add_argument("--warm-pool-blocks", type=int, default=DEFAULT_WARM_POOL_BLOCKS)
    parser.add_argument(
        "--demotion-start-utilization",
        type=float,
        default=DEFAULT_DEMOTION_START,
    )
    parser.add_argument(
        "--demotion-stop-utilization",
        type=float,
        default=DEFAULT_DEMOTION_STOP,
    )
    parser.add_argument(
        "--min-session-start-gap",
        type=float,
        default=DEFAULT_MIN_SESSION_START_GAP,
    )
    parser.add_argument("--max-sessions", type=int, default=DEFAULT_MAX_SESSIONS)
    parser.add_argument("--time-scale", type=float, default=DEFAULT_TIME_SCALE)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--force-rerun",
        action="append",
        default=[],
        metavar="BRANCH",
        help="Ignore a previous done status for BRANCH. Repeatable.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the srun, git, and replay commands without executing them.",
    )
    parser.add_argument(
        "--no-srun",
        action="store_true",
        help="Run the sweep in the current process even if SLURM_JOB_ID is empty.",
    )
    parser.add_argument("--partition", default=DEFAULT_PARTITION)
    parser.add_argument(
        "--account",
        default=os.environ.get("SLURM_ACCOUNT", ""),
        help="Slurm account. Empty omits --account.",
    )
    parser.add_argument("--qos", default=os.environ.get("SLURM_QOS", ""))
    parser.add_argument("--gres", default=DEFAULT_GRES)
    parser.add_argument(
        "--time",
        default=DEFAULT_TIME,
        help="Slurm wall time HH:MM:SS. Default 08:00:00; this cluster allows up to 1 day.",
    )
    parser.add_argument("--mem", default=DEFAULT_MEM)
    parser.add_argument(
        "--cpus-per-task",
        type=int,
        default=DEFAULT_CPUS_PER_TASK,
        help="Default 2 matches the local course QOS CPU cap.",
    )
    parser.add_argument("--job-name", default=DEFAULT_JOB_NAME)
    parser.add_argument("--nodelist", default="")
    parser.add_argument("--exclude", default="")
    parser.add_argument("--constraint", default="")
    parser.add_argument(
        "--srun-extra",
        action="append",
        default=[],
        help="Extra srun argument, for example --exclusive. Repeatable.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    args = parser.parse_args(argv)
    if args.max_sessions <= 0:
        parser.error("--max-sessions must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.cpus_per_task <= 0:
        parser.error("--cpus-per-task must be positive")
    if not 0.0 <= args.demotion_stop_utilization < args.demotion_start_utilization <= 1.0:
        parser.error("pressure thresholds must satisfy 0 <= stop < start <= 1")
    # Preserve branch order while dropping duplicates.
    seen: set[str] = set()
    ordered: list[str] = []
    for branch in args.branches:
        if branch not in seen:
            ordered.append(branch)
            seen.add(branch)
    args.branches = ordered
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


def plan_branch_actions(
    args: argparse.Namespace,
    state: SweepState,
    result_dir: Path,
) -> list[tuple[str, Path, bool]]:
    planned: list[tuple[str, Path, bool]] = []
    force = set(args.force_rerun)
    for branch in args.branches:
        path = result_json_path(result_dir, branch)
        record = state.record_for(branch, path)
        needs = branch_needs_run(
            record,
            path,
            force=branch in force,
            max_sessions=args.max_sessions,
            kv_mode=args.kv_mode,
        )
        planned.append((branch, path, needs))
    return planned


def run_sweep(args: argparse.Namespace, repo: Path, raw_argv: Sequence[str]) -> int:
    result_dir = (
        args.result_dir.expanduser().resolve()
        if args.result_dir is not None
        else (repo / DEFAULT_RESULT_DIR_RELATIVE)
    )
    state_file = (
        args.state_file.expanduser().resolve()
        if args.state_file is not None
        else (result_dir / DEFAULT_STATE_NAME)
    )
    sweep_log = result_dir / DEFAULT_SWEEP_LOG_NAME
    configure_logging(args.log_level, None if args.dry_run else sweep_log)

    store = StateStore(state_file)
    state = store.load()
    planned = plan_branch_actions(args, state, result_dir)
    pending = [(branch, path) for branch, path, needs in planned if needs]

    LOGGER.info("repository root %s", repo)
    LOGGER.info("result directory %s", result_dir)
    LOGGER.info("state file %s", state_file)
    LOGGER.info("branches: %s", ", ".join(args.branches))

    source_script = Path(__file__).resolve()
    survival_script = result_dir / SURVIVAL_SCRIPT_NAME
    launch_script = survival_script if survival_script.is_file() else source_script

    if not pending:
        LOGGER.info("no pending branches")
        print_summary(
            args.branches,
            state,
            result_dir,
            max_sessions=args.max_sessions,
            kv_mode=args.kv_mode,
        )
        return 0

    needs_allocation = (
        not args.dry_run and not args.no_srun and not in_slurm_allocation()
    )
    if needs_allocation or (args.dry_run and not in_slurm_allocation() and not args.no_srun):
        srun_script = survival_script if not args.dry_run else launch_script
        command = srun_command(
            args,
            srun_script,
            forwarded_cli_args(raw_argv, repo),
        )
        LOGGER.info("not inside a Slurm allocation; requesting one with srun")
        LOGGER.info("%s", format_command(command))
        if args.dry_run:
            for branch, path, needs in planned:
                action = "run" if needs else "skip"
                LOGGER.info(
                    "dry-run %s %s -> %s",
                    action,
                    branch,
                    path,
                )
                if needs:
                    LOGGER.info(
                        "dry-run checkout %s then %s",
                        branch,
                        format_command(replay_command(args, repo, path)),
                    )
            print_summary(
                args.branches,
                state,
                result_dir,
                max_sessions=args.max_sessions,
                kv_mode=args.kv_mode,
            )
            return 0
        copy_survival_script(source_script, result_dir)
        command = srun_command(
            args,
            result_dir / SURVIVAL_SCRIPT_NAME,
            forwarded_cli_args(raw_argv, repo),
        )
        LOGGER.info("launching allocation: %s", format_command(command))
        completed = subprocess.run(command, cwd=repo, check=False)
        # Reload state written by the allocation, then print whatever finished.
        state = store.load()
        print_summary(
            args.branches,
            state,
            result_dir,
            max_sessions=args.max_sessions,
            kv_mode=args.kv_mode,
        )
        return completed.returncode

    if args.dry_run:
        for branch, path, needs in planned:
            action = "run" if needs else "skip"
            LOGGER.info("dry-run %s %s -> %s", action, branch, path)
            if needs:
                LOGGER.info("dry-run git fetch origin && git checkout %s", branch)
                LOGGER.info(
                    "dry-run %s",
                    format_command(replay_command(args, repo, path)),
                )
        print_summary(
            args.branches,
            state,
            result_dir,
            max_sessions=args.max_sessions,
            kv_mode=args.kv_mode,
        )
        return 0

    install_signal_handlers()
    copy_survival_script(source_script, result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    if state.original_branch is None:
        state.original_branch = current_branch_name(repo)
        state.original_commit = git_output(repo, ["rev-parse", "HEAD"])
        store.save(state)
        LOGGER.info(
            "recorded original checkout %s (%s)",
            state.original_branch,
            state.original_commit,
        )

    env = child_environment(repo)
    exit_code = 0
    try:
        stash_tracked_changes(repo, state, store)
        for branch, path, needs in planned:
            record = state.record_for(branch, path)
            if not needs:
                finished, _, payload = inspect_finished_result(
                    path, max_sessions=args.max_sessions, kv_mode=args.kv_mode
                )
                if finished and payload is not None:
                    mark_done_from_existing(record, path, payload)
                    store.save(state)
                LOGGER.info("skipping %s (status=%s)", branch, record.status)
                continue

            if _SHUTDOWN_REQUESTED:
                LOGGER.warning("shutdown requested before starting %s", branch)
                record.status = STATUS_RUNNING
                record.last_error = "allocation ended before this branch started"
                store.save(state)
                exit_code = 1
                break

            LOGGER.info("starting branch %s", branch)
            record.status = STATUS_RUNNING
            record.start_time = utc_now()
            record.end_time = None
            record.result_json = str(path)
            record.exit_code = None
            record.last_error = None
            store.save(state)

            try:
                checkout_branch(repo, branch)
                replay_script = Path(args.replay_script)
                if not replay_script.is_absolute():
                    replay_script = repo / replay_script
                if not replay_script.is_file():
                    raise RuntimeError(
                        f"{replay_script} is missing on branch {branch}"
                    )
                command = replay_command(args, repo, path)
                capture_log = path.with_suffix(".sweep.log")
                child_exit = run_replay(
                    command, repo=repo, env=env, capture_log=capture_log
                )
            except Exception as exc:
                LOGGER.exception("branch %s failed before or during launch", branch)
                record.status = STATUS_RUNNING if _SHUTDOWN_REQUESTED else STATUS_FAILED
                record.end_time = utc_now()
                record.exit_code = None
                record.last_error = str(exc)
                store.save(state)
                exit_code = 1
                if _SHUTDOWN_REQUESTED:
                    break
                continue

            record.exit_code = child_exit
            record.end_time = utc_now()
            finished, problem, payload = inspect_finished_result(
                path, max_sessions=args.max_sessions, kv_mode=args.kv_mode
            )

            if _SHUTDOWN_REQUESTED or killed_by_signal(child_exit):
                record.status = STATUS_RUNNING
                record.last_error = (
                    f"process killed before a complete result was written "
                    f"(exit_code={child_exit})"
                )
                LOGGER.warning("%s: %s", branch, record.last_error)
                store.save(state)
                exit_code = 1
                break

            if child_exit == 0 and finished:
                record.status = STATUS_DONE
                record.last_error = None
                LOGGER.info(
                    "branch %s done: accuracy_exact_match=%s completed_sessions=%s",
                    branch,
                    None if payload is None else payload.get("accuracy_exact_match"),
                    None if payload is None else payload.get("completed_sessions"),
                )
            else:
                record.status = STATUS_FAILED
                reasons = []
                if child_exit != 0:
                    reasons.append(f"replay exited {child_exit}")
                if problem:
                    reasons.append(problem)
                record.last_error = "; ".join(reasons) or "replay did not produce a complete result"
                LOGGER.error("branch %s failed: %s", branch, record.last_error)
                exit_code = 1
            store.save(state)
    finally:
        try:
            restore_original_checkout(repo, state, store)
        except Exception:
            LOGGER.exception("failed to restore the original git checkout")
            exit_code = 1

    state = store.load()
    print_summary(
        args.branches,
        state,
        result_dir,
        max_sessions=args.max_sessions,
        kv_mode=args.kv_mode,
    )
    remaining = [
        branch
        for branch, path, needs in plan_branch_actions(args, state, result_dir)
        if needs
    ]
    if remaining:
        LOGGER.info(
            "unfinished branches remain: %s; re-run the same command to resume",
            ", ".join(remaining),
        )
    else:
        LOGGER.info("sweep complete")
    return exit_code


def main(argv: Sequence[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    start = Path(__file__).resolve().parent
    repo = find_repo_root(args.repo_root, start)
    raise SystemExit(run_sweep(args, repo, raw_argv))


if __name__ == "__main__":
    main()
