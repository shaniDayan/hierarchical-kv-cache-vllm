#!/usr/bin/env python3
"""Sweep the timed multi-turn GSM8K replay across git branches and KV modes.

Launch from a login node after activating the GPU Python environment that
can import this checkout of vLLM (on this cluster that is typically
``vllm024``). On Lambda the project account ``proj-27w`` allows three
concurrent one-GPU jobs::

    conda activate vllm024
    cd /path/to/hierarchical-kv-cache-vllm
    PYTHONPATH=$PWD python experiments/scripts/run_multiturn_branch_sweep.py \\
      --account proj-27w --partition all --max-parallel-jobs 3 \\
      --gres gpu:1 --time 24:00:00 --cpus-per-task 2 --mem 32G

Pass ``--max-parallel-jobs 1`` to keep the older sequential allocation.
``--model Qwen/Qwen3-1.7B`` runs the same sweep on Qwen3-1.7B; the default
model remains Qwen3-0.6B. Qwen3-1.7B uses the same 3.5 GiB KV budget,
WARM-pool size, and demotion thresholds. A 150-session Bailian Mixed run on
1.7B stalled and timed out after All-HOT completed, so watch Mixed pressure
runs at that size.

If ``$SLURM_JOB_ID`` is empty and ``--max-parallel-jobs`` is 1, the process
requests one GPU with ``srun`` and re-executes itself inside that allocation.
With a higher parallel limit the login-node process keeps that many one-GPU
``srun`` jobs in flight, each evaluating one branch/mode pair in its own git
worktree. Each branch is fetched and checked out, then evaluated with
``run_gsm8k_multiturn_replay.py`` in four modes: mixed INT8, all-hot,
uniform INT8, and mixed INT4. The default workload is
200 sessions with no extra start gap, so mixed mode can reach WARM. Progress lives in
``experiments/results/gsm8k_multiturn/branch_sweep_state.json``. A run is
``done`` only after that replay writes valid result JSON with the expected
keys and a successful exit. If the allocation hits its time limit, the current
run stays ``running`` (or ``failed`` after a real error). The login-node
process then requests a new ``srun`` allocation automatically, skips finished
work, and continues until every selected run is done. A run that stopped in
the middle is restarted from the beginning: the replay harness cannot resume
a partial session set. Leave that login-node command running, for example
inside tmux.

The earlier 150-session mixed INT8 runs are kept as the small-workload check
in ``*_small_mixed_int8.json``. The 200-session modes write
``main_mixed_int8.json``, ``main_all_hot.json``, ``main_uniform_int8.json``,
and ``main_mixed_int4.json``.

``--dry-run`` prints the plan and does not allocate a GPU or switch branches.
``--force-rerun BRANCH`` ignores a previous ``done`` status for every mode on
one branch. By default a run is skipped when its matching result JSON is
already a complete replay. ``--no-skip-existing`` disables that check.
If one replay fails, the sweep records the failure and continues with the
next mode or branch.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import math
import os
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


LOGGER = logging.getLogger("branch_sweep")

STATE_SCHEMA_VERSION = "gsm8k-multiturn-branch-sweep-1.1"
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
DEFAULT_BAILIAN_RELATIVE = Path("experiments/scripts/run_qwen_bailian_replay.py")
PROMPT_FIX_OVERLAY_FILES: tuple[str, ...] = (
    "experiments/scripts/gsm8k_multiturn.py",
    "experiments/scripts/hkv_gsm8k.py",
)
DEFAULT_TEMPERATURE = 0.0
# vLLM SamplingParams accepts temperatures in [0, 2]. Zero is greedy.
MAX_TEMPERATURE = 2.0
DEFAULT_RESULT_DIR_RELATIVE = Path("experiments/results/gsm8k_multiturn")

DEFAULT_TOTAL_KV_BUDGET_BYTES = 3758096384
DEFAULT_WARM_POOL_BLOCKS = 1024
DEFAULT_DEMOTION_START = 0.70
DEFAULT_DEMOTION_STOP = 0.55
DEFAULT_MIN_SESSION_START_GAP = 0.0
DEFAULT_MAX_SESSIONS = 200
SMALL_WORKLOAD_SESSIONS = 150
DEFAULT_TIME_SCALE = 1.0
DEFAULT_TIMEOUT = 7200
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
SUPPORTED_SWEEP_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
)

# Lambda project account proj-27w / projectqos allows three concurrent
# one-GPU jobs. The older course account allows only one. Sequential
# one-GPU mode remains available with --max-parallel-jobs 1.
DEFAULT_PARTITION = "all"
DEFAULT_GRES = "gpu:1"
DEFAULT_TIME = "24:00:00"
DEFAULT_MEM = "32G"
DEFAULT_CPUS_PER_TASK = 2
DEFAULT_JOB_NAME = "gsm8k-branch-sweep"
LAMBDA_PROJECT_ACCOUNT = "proj-27w"
LAMBDA_MAX_PARALLEL_JOBS = 3
ALLOCATION_RETRY_SLEEP_SECONDS = 15
SHORT_ALLOCATION_SECONDS = 120
ENGINE_DEAD_GRACE_SECONDS = 60
WORKTREE_DIRNAME = ".sweep-worktrees"
PARALLEL_POLL_SECONDS = 5.0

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

MIXED_INT8 = "mixed-int8"
ALL_HOT = "all-hot"
UNIFORM_INT8 = "uniform-int8"
MIXED_INT4 = "mixed-int4"
SMALL_MIXED_INT8 = "small-mixed-int8"

# Set while a replay child is alive so SIGTERM from Slurm can stop it.
_ACTIVE_CHILD: subprocess.Popen[str] | None = None
_ACTIVE_ALLOCATIONS: list[subprocess.Popen[str]] = []
_SHUTDOWN_REQUESTED = False


@dataclass(frozen=True)
class ModeSpec:
    """One KV-mode replay that every selected branch should run."""

    name: str
    kv_mode: str
    warm_dtype: str | None
    result_suffix: str

    @property
    def mixed(self) -> bool:
        return self.kv_mode == "mixed"


# 200-session pressure runs. Mixed INT8 is first so a branch warms up on the
# same mode that the small-workload check already measured at 150 sessions.
DEFAULT_MODES: tuple[ModeSpec, ...] = (
    ModeSpec(MIXED_INT8, "mixed", "int8", "mixed_int8"),
    ModeSpec(ALL_HOT, "all-hot", None, "all_hot"),
    ModeSpec(UNIFORM_INT8, "uniform-int8", None, "uniform_int8"),
    ModeSpec(MIXED_INT4, "mixed", "int4", "mixed_int4"),
)
SMALL_MIXED_MODE = ModeSpec(SMALL_MIXED_INT8, "mixed", "int8", "small_mixed_int8")
MODE_BY_NAME = {mode.name: mode for mode in DEFAULT_MODES}


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def on_lambda_cluster() -> bool:
    host = socket.gethostname().split(".", 1)[0].lower()
    return host == "lambda" or host.startswith("lambda")


def default_slurm_account() -> str:
    env_account = os.environ.get("SLURM_ACCOUNT", "").strip()
    if env_account:
        return env_account
    if on_lambda_cluster():
        return LAMBDA_PROJECT_ACCOUNT
    return ""


def default_max_parallel_jobs(account: str | None = None) -> int:
    if not on_lambda_cluster():
        return 1
    resolved = (account if account is not None else default_slurm_account()).strip()
    if resolved and resolved != LAMBDA_PROJECT_ACCOUNT:
        return 1
    return LAMBDA_MAX_PARALLEL_JOBS


def model_safe_name(model: str) -> str:
    cleaned = model.strip().replace("\\", "/")
    cleaned = cleaned.replace("/", "_")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    cleaned = cleaned.strip("._-")
    if not cleaned:
        raise ValueError(f"model name {model!r} is empty after sanitizing")
    return cleaned


def default_result_dir_for_model(repo: Path, model: str) -> Path:
    if model == DEFAULT_MODEL:
        return repo / DEFAULT_RESULT_DIR_RELATIVE
    return repo / "experiments/results" / f"gsm8k_multiturn_{model_safe_name(model)}"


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


def result_json_path(result_dir: Path, branch: str, mode: ModeSpec) -> Path:
    safe = branch_safe_name(branch)
    if mode.result_suffix:
        return result_dir / f"{safe}_{mode.result_suffix}.json"
    return result_dir / f"{safe}.json"


def run_key(branch: str, mode_name: str) -> str:
    return f"{branch} [{mode_name}]"


@dataclass
class RunRecord:
    """Persistent status for one branch/mode pair."""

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
    def from_dict(cls, payload: dict[str, Any] | None) -> RunRecord:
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


def _looks_like_legacy_branch_record(payload: dict[str, Any]) -> bool:
    return "status" in payload and MIXED_INT8 not in payload and ALL_HOT not in payload


@dataclass
class SweepState:
    """On-disk sweep progress, including git restore metadata."""

    runs: dict[str, dict[str, RunRecord]] = field(default_factory=dict)
    original_branch: str | None = None
    original_commit: str | None = None
    stash_created: bool = False
    updated_at: str | None = None

    def record_for(self, branch: str, mode: ModeSpec, result_json: Path) -> RunRecord:
        branch_runs = self.runs.setdefault(branch, {})
        record = branch_runs.get(mode.name)
        if record is None:
            record = RunRecord(result_json=str(result_json))
            branch_runs[mode.name] = record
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
                branch: {
                    mode_name: record.to_dict()
                    for mode_name, record in modes.items()
                }
                for branch, modes in self.runs.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SweepState:
        raw_branches = payload.get("branches") or {}
        runs: dict[str, dict[str, RunRecord]] = {}
        if isinstance(raw_branches, dict):
            for name, record in raw_branches.items():
                if not isinstance(record, dict):
                    continue
                branch = str(name)
                if _looks_like_legacy_branch_record(record):
                    # Schema 1.0 stored one mixed INT8 record per branch.
                    runs[branch] = {MIXED_INT8: RunRecord.from_dict(record)}
                    continue
                mode_records: dict[str, RunRecord] = {}
                for mode_name, mode_payload in record.items():
                    if isinstance(mode_payload, dict):
                        mode_records[str(mode_name)] = RunRecord.from_dict(mode_payload)
                runs[branch] = mode_records
        return cls(
            runs=runs,
            original_branch=payload.get("original_branch"),
            original_commit=payload.get("original_commit"),
            stash_created=bool(payload.get("stash_created")),
            updated_at=payload.get("updated_at"),
        )


class StateStore:
    """Load and atomically replace the JSON state file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock_path = path.with_name(path.name + ".lock")

    def exclusive(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.lock_path.open("a+", encoding="utf-8")
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return handle

    def _release(self, handle: Any) -> None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def load(self, *, quiet: bool = False) -> SweepState:
        handle = self.exclusive()
        try:
            return self._load_unlocked(quiet=quiet)
        finally:
            self._release(handle)

    def _load_unlocked(self, *, quiet: bool = False) -> SweepState:
        if not self.path.is_file():
            if not quiet:
                LOGGER.info("no state file at %s; starting a new sweep", self.path)
            return SweepState()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"could not read state file {self.path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise SystemExit(f"state file {self.path} is not a JSON object")
        state = SweepState.from_dict(payload)
        if not quiet:
            LOGGER.info("loaded state from %s", self.path)
        return state

    def save(self, state: SweepState) -> None:
        handle = self.exclusive()
        try:
            self._save_unlocked(state)
        finally:
            self._release(handle)

    def _save_unlocked(self, state: SweepState) -> None:
        state.updated_at = utc_now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(state.to_dict(), indent=2, sort_keys=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=self.path.name + ".",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                out.write(encoded)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        LOGGER.info("wrote state %s", self.path)

    def save_merged_run(
        self,
        state: SweepState,
        branch: str,
        mode_name: str,
        record: RunRecord,
    ) -> None:
        """Write one run record without dropping sibling workers' updates."""
        handle = self.exclusive()
        try:
            disk = self._load_unlocked(quiet=True) if self.path.is_file() else SweepState()
            disk.runs.setdefault(branch, {})[mode_name] = record
            if disk.original_branch is None:
                disk.original_branch = state.original_branch
                disk.original_commit = state.original_commit
            disk.stash_created = disk.stash_created or state.stash_created
            self._save_unlocked(disk)
            state.updated_at = disk.updated_at
            for other_branch, modes in disk.runs.items():
                merged = state.runs.setdefault(other_branch, {})
                for other_mode, other_record in modes.items():
                    if other_branch == branch and other_mode == mode_name:
                        continue
                    merged[other_mode] = other_record
        finally:
            self._release(handle)


def persist_sweep_state(
    args: argparse.Namespace,
    store: StateStore,
    state: SweepState,
    *,
    branch: str | None = None,
    mode: ModeSpec | None = None,
    record: RunRecord | None = None,
) -> None:
    if args.parallel_worker and branch is not None and mode is not None and record is not None:
        store.save_merged_run(state, branch, mode.name, record)
        return
    store.save(state)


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


def prompt_fix_overlay_dir(result_dir: Path) -> Path:
    return result_dir / ".promptfix-overlay"


def stash_prompt_fix_overlay(source_repo: Path, result_dir: Path) -> Path:
    """Keep the fixed-prompt harness where a later branch checkout cannot hide it."""
    overlay_root = prompt_fix_overlay_dir(result_dir)
    for relative in PROMPT_FIX_OVERLAY_FILES:
        source = source_repo / relative
        destination = overlay_root / relative
        if not source.is_file():
            raise RuntimeError(f"prompt-fix overlay source is missing: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return overlay_root


def overlay_prompt_fix(source_repo: Path, destination_repo: Path) -> None:
    """Copy the fixed-prompt harness onto a feature-branch checkout."""
    for relative in PROMPT_FIX_OVERLAY_FILES:
        source = source_repo / relative
        destination = destination_repo / relative
        if not source.is_file():
            raise RuntimeError(f"prompt-fix overlay source is missing: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        LOGGER.info("overlaid fixed-prompt harness %s -> %s", source, destination)


def maybe_overlay_prompt_fix(
    args: argparse.Namespace,
    *,
    destination_repo: Path,
    result_dir: Path,
    branch: str,
    source_repo: Path | None = None,
) -> None:
    if not getattr(args, "overlay_prompt_fix", False) or branch == "main":
        return
    overlay_root = prompt_fix_overlay_dir(result_dir)
    if not (overlay_root / PROMPT_FIX_OVERLAY_FILES[0]).is_file():
        if source_repo is None:
            raise RuntimeError(
                f"prompt-fix overlay stash is missing under {overlay_root}"
            )
        overlay_root = stash_prompt_fix_overlay(source_repo, result_dir)
    overlay_prompt_fix(overlay_root, destination_repo)


def requested_temperature(args: argparse.Namespace) -> float:
    return float(getattr(args, "temperature", DEFAULT_TEMPERATURE) or 0.0)


def replay_script_supports_temperature(repo: Path) -> bool:
    replay = repo / DEFAULT_REPLAY_RELATIVE
    if not replay.is_file():
        return False
    return "--temperature" in replay.read_text(encoding="utf-8")


def bailian_supports_temperature(repo: Path) -> bool:
    bailian = repo / DEFAULT_BAILIAN_RELATIVE
    if not bailian.is_file():
        return False
    return "temperature: float = 0.0" in bailian.read_text(encoding="utf-8")


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"cannot enable temperature support in {label}: "
            f"expected 1 match, found {count}"
        )
    return text.replace(old, new, 1)


def enable_feature_temperature_support(repo: Path) -> None:
    """Patch a feature-branch worktree so replay accepts --temperature.

    Feature-branch replay and Bailian helpers still hardcode greedy decoding.
    The patch only adds the same temperature plumbing that main already has.
    """
    replay_path = repo / DEFAULT_REPLAY_RELATIVE
    bailian_path = repo / DEFAULT_BAILIAN_RELATIVE
    if not replay_path.is_file():
        raise RuntimeError(f"replay script is missing: {replay_path}")
    if not bailian_path.is_file():
        raise RuntimeError(f"Bailian replay helper is missing: {bailian_path}")

    replay = replay_path.read_text(encoding="utf-8")
    if "--temperature" not in replay:
        replay = _replace_once(
            replay,
            '    parser.add_argument("--seed", type=int, default=0)\n'
            "    parser.add_argument(\n"
            '        "--max-tokens-per-turn",\n',
            '    parser.add_argument("--seed", type=int, default=0)\n'
            "    parser.add_argument(\n"
            '        "--temperature",\n'
            "        type=float,\n"
            "        default=0.0,\n"
            "        help=(\n"
            '            "Sampling temperature for every scored user turn. "\n'
            '            "0 is greedy decoding. Must be in [0, 2]."\n'
            "        ),\n"
            "    )\n"
            "    parser.add_argument(\n"
            '        "--max-tokens-per-turn",\n',
            str(replay_path),
        )
        replay = _replace_once(
            replay,
            "    if args.max_sessions < 0:\n"
            '        parser.error("--max-sessions must be non-negative")\n',
            "    if args.max_sessions < 0:\n"
            '        parser.error("--max-sessions must be non-negative")\n'
            "    if args.temperature < 0.0 or args.temperature > 2.0:\n"
            '        parser.error("--temperature must be in [0, 2]")\n',
            str(replay_path),
        )
        replay = _replace_once(
            replay,
            "                    continuation_gate=continuation_gate,\n"
            "                )\n",
            "                    continuation_gate=continuation_gate,\n"
            "                    temperature=args.temperature,\n"
            "                )\n",
            str(replay_path),
        )
        replay = _replace_once(
            replay,
            '        "seed": args.seed,\n'
            '        "dataset": trace_metadata,\n',
            '        "seed": args.seed,\n'
            '        "temperature": args.temperature,\n'
            '        "dataset": trace_metadata,\n',
            str(replay_path),
        )
        replay_path.write_text(replay, encoding="utf-8")
        LOGGER.info("enabled --temperature on %s", replay_path)

    bailian = bailian_path.read_text(encoding="utf-8")
    if "temperature: float = 0.0" not in bailian:
        bailian = _replace_once(
            bailian,
            "    continuation_gate: asyncio.Lock | None = None,\n"
            ") -> tuple[SessionResult, list[float]]:\n",
            "    continuation_gate: asyncio.Lock | None = None,\n"
            "    temperature: float = 0.0,\n"
            ") -> tuple[SessionResult, list[float]]:\n",
            str(bailian_path),
        )
        bailian = _replace_once(
            bailian,
            "    common = {\n"
            '        "temperature": 0.0,\n'
            '        "seed": seed,\n',
            "    common = {\n"
            '        "temperature": float(temperature),\n'
            '        "seed": seed,\n',
            str(bailian_path),
        )
        bailian_path.write_text(bailian, encoding="utf-8")
        LOGGER.info("enabled run_session temperature on %s", bailian_path)


def maybe_enable_feature_temperature(
    args: argparse.Namespace,
    repo: Path,
    branch: str,
) -> None:
    if requested_temperature(args) == 0.0:
        return
    if replay_script_supports_temperature(repo) and bailian_supports_temperature(repo):
        return
    if branch == "main" and replay_script_supports_temperature(repo):
        return
    enable_feature_temperature_support(repo)


def replay_script_supports_cold_pool(repo: Path, branch: str | None = None) -> bool:
    replay = repo / DEFAULT_REPLAY_RELATIVE
    text = ""
    if branch:
        shown = subprocess.run(
            ["git", "show", f"{branch}:{DEFAULT_REPLAY_RELATIVE.as_posix()}"],
            cwd=repo,
            check=False,
            capture_output=True,
            text=True,
        )
        if shown.returncode == 0:
            text = shown.stdout
    if not text and replay.is_file():
        text = replay.read_text(encoding="utf-8")
    return "--cold-pool-blocks" in text


def replay_command(
    args: argparse.Namespace,
    repo: Path,
    mode: ModeSpec,
    result_json: Path,
    *,
    branch: str | None = None,
) -> list[str]:
    replay_script = Path(args.replay_script)
    if not replay_script.is_absolute():
        replay_script = repo / replay_script
    command = [
        str(args.python),
        str(replay_script),
        "--kv-mode",
        mode.kv_mode,
        "--model",
        str(args.model),
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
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
    if mode.mixed:
        command[4:4] = [
            "--warm-dtype",
            str(mode.warm_dtype),
            "--warm-pool-blocks",
            str(args.warm_pool_blocks),
            "--demotion-start-utilization",
            f"{args.demotion_start_utilization:.2f}",
            "--demotion-stop-utilization",
            f"{args.demotion_stop_utilization:.2f}",
        ]
        cold_pool_blocks = int(getattr(args, "cold_pool_blocks", 0) or 0)
        if cold_pool_blocks > 0:
            command[4:4] = [
                "--cold-pool-blocks",
                str(cold_pool_blocks),
            ]
            if getattr(args, "cold_debug", False):
                command[4:4] = ["--cold-debug"]
        elif (
            getattr(args, "overlay_prompt_fix", False)
            and replay_script_supports_cold_pool(repo, branch)
        ):
            command[4:4] = ["--cold-pool-blocks", "0"]
    temperature = requested_temperature(args)
    if temperature != 0.0:
        command.extend(["--temperature", f"{temperature:g}"])
    seed = int(getattr(args, "seed", 0) or 0)
    if seed != 0:
        command.extend(["--seed", str(seed)])
    return command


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
    mode: ModeSpec,
    model: str = DEFAULT_MODEL,
    temperature: float | None = None,
) -> str | None:
    """Return an error string unless the payload is a finished replay."""
    missing = [key for key in REQUIRED_RESULT_KEYS if key not in payload]
    if missing:
        return "result JSON is missing keys: " + ", ".join(missing)

    payload_model = payload.get("model")
    if payload_model is None:
        if model != DEFAULT_MODEL:
            return f"result JSON has no model field, expected {model!r}"
    elif payload_model != model:
        return f"model is {payload_model!r}, expected {model!r}"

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

    if payload.get("kv_mode") != mode.kv_mode:
        return f"kv_mode is {payload.get('kv_mode')!r}, expected {mode.kv_mode!r}"
    if payload.get("warm_dtype") != mode.warm_dtype:
        return (
            f"warm_dtype is {payload.get('warm_dtype')!r}, "
            f"expected {mode.warm_dtype!r}"
        )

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
    if temperature is not None:
        recorded = payload.get("temperature")
        if recorded is None:
            recorded_value = 0.0
        else:
            try:
                recorded_value = float(recorded)
            except (TypeError, ValueError):
                return f"temperature is {recorded!r}"
        if abs(recorded_value - float(temperature)) >= 1e-9:
            return (
                f"temperature is {recorded_value:g}, expected {float(temperature):g}"
            )
    return None


def inspect_finished_result(
    path: Path,
    *,
    max_sessions: int,
    mode: ModeSpec,
    model: str = DEFAULT_MODEL,
    temperature: float | None = None,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    payload, error = load_result_payload(path)
    if payload is None:
        return False, error, None
    problem = validate_result_payload(
        payload,
        max_sessions=max_sessions,
        mode=mode,
        model=model,
        temperature=temperature,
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
        for allocation in list(_ACTIVE_ALLOCATIONS):
            if allocation.poll() is None:
                allocation.terminate()

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)


def _engine_dead_line(line: str) -> bool:
    return (
        "EngineDeadError" in line
        or "EngineCore encountered an issue" in line
        or "EngineCore failed" in line
    )


def _kill_child(child: subprocess.Popen[str]) -> int:
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    return 1 if child.returncode in (None, 0) else int(child.returncode)


def stream_child_output(
    child: subprocess.Popen[str],
    log_path: Path,
) -> int:
    """Copy replay output until the child exits.

    A dead engine can leave the replay process hung with stdout still open.
    If that happens, kill the child so the sweep can continue.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    assert child.stdout is not None
    engine_dead_at: float | None = None
    with log_path.open("a", encoding="utf-8") as log_handle:
        while True:
            if child.poll() is not None:
                remainder = child.stdout.read()
                if remainder:
                    sys.stdout.write(remainder)
                    sys.stdout.flush()
                    log_handle.write(remainder)
                    log_handle.flush()
                return int(child.returncode)

            ready, _, _ = select.select([child.stdout], [], [], 1.0)
            if ready:
                line = child.stdout.readline()
                if line == "":
                    try:
                        return child.wait(timeout=ENGINE_DEAD_GRACE_SECONDS)
                    except subprocess.TimeoutExpired:
                        LOGGER.error(
                            "replay stdout closed but the process is still alive; killing it"
                        )
                        return _kill_child(child)
                sys.stdout.write(line)
                sys.stdout.flush()
                log_handle.write(line)
                log_handle.flush()
                if _engine_dead_line(line) and engine_dead_at is None:
                    engine_dead_at = time.monotonic()
                    LOGGER.error(
                        "replay reported a dead engine; waiting up to %ss for it to exit",
                        ENGINE_DEAD_GRACE_SECONDS,
                    )

            if (
                engine_dead_at is not None
                and child.poll() is None
                and (time.monotonic() - engine_dead_at) >= ENGINE_DEAD_GRACE_SECONDS
            ):
                LOGGER.error(
                    "replay stayed alive after EngineDeadError; killing it and continuing"
                )
                return _kill_child(child)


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


def run_needs_work(
    record: RunRecord,
    result_path: Path,
    *,
    force: bool,
    skip_existing: bool,
    max_sessions: int,
    mode: ModeSpec,
    model: str = DEFAULT_MODEL,
    temperature: float | None = None,
) -> bool:
    if force:
        return True
    if skip_existing:
        finished, _, _ = inspect_finished_result(
            result_path,
            max_sessions=max_sessions,
            mode=mode,
            model=model,
            temperature=temperature,
        )
        if finished:
            # A complete matching JSON is enough, even if the state file
            # still says pending, running, or failed.
            return False
    # pending, running, failed, or an incomplete JSON all restart from scratch.
    return True


def archive_previous_outputs(result_path: Path) -> None:
    """Move leftover JSON/logs aside so a restarted run writes a clean result."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    candidates = (
        result_path,
        result_path.with_suffix(".log"),
        result_path.with_suffix(".sweep.log"),
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        destination = candidate.with_name(f"{candidate.name}.interrupted.{stamp}")
        candidate.rename(destination)
        LOGGER.info("moved unfinished output %s -> %s", candidate, destination)


def recover_interrupted_runs(
    args: argparse.Namespace,
    state: SweepState,
    store: StateStore,
    result_dir: Path,
) -> None:
    """Mark unfinished running/failed work so the next attempt starts over."""
    changed = False
    for branch in args.branches:
        for mode in selected_modes(args):
            path = result_json_path(result_dir, branch, mode)
            record = state.record_for(branch, mode, path)
            finished, problem, payload = inspect_finished_result(
                path,
                max_sessions=args.max_sessions,
                mode=mode,
                model=args.model,
                temperature=requested_temperature(args),
            )
            if args.skip_existing and finished and payload is not None:
                if record.status != STATUS_DONE:
                    mark_done_from_existing(record, path, payload)
                    changed = True
                continue
            if record.status == STATUS_RUNNING or path.is_file():
                label = run_key(branch, mode.name)
                reason = problem or record.last_error or "previous attempt did not finish"
                LOGGER.warning(
                    "%s did not finish (%s); it will restart from the beginning",
                    label,
                    reason,
                )
                record.status = STATUS_PENDING
                record.last_error = (
                    "previous attempt did not finish; restarting from the beginning"
                )
                changed = True
    if changed:
        if args.parallel_worker:
            for branch in args.branches:
                for mode in selected_modes(args):
                    record = state.runs.get(branch, {}).get(mode.name)
                    if record is not None:
                        store.save_merged_run(state, branch, mode.name, record)
        else:
            store.save(state)


def mark_done_from_existing(
    record: RunRecord,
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
        "already has a complete result: accuracy_exact_match=%s completed_sessions=%s",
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
    *,
    job_name: str | None = None,
) -> list[str]:
    command = [
        "srun",
        f"--partition={args.partition}",
        f"--gres={args.gres}",
        f"--time={args.time}",
        f"--mem={args.mem}",
        f"--cpus-per-task={args.cpus_per_task}",
        f"--job-name={job_name or args.job_name}",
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


def selected_modes(args: argparse.Namespace) -> list[ModeSpec]:
    return [MODE_BY_NAME[name] for name in args.modes]


def print_summary(
    branches: Sequence[str],
    modes: Sequence[ModeSpec],
    state: SweepState,
    result_dir: Path,
    *,
    max_sessions: int,
    model: str = DEFAULT_MODEL,
) -> None:
    headers = (
        "branch",
        "mode",
        "status",
        "accuracy_exact_match",
        "completed_sessions",
        "exit_code",
        "result_json",
    )
    rows: list[tuple[str, ...]] = []
    for branch in branches:
        for mode in modes:
            path = result_json_path(result_dir, branch, mode)
            record = state.runs.get(branch, {}).get(mode.name, RunRecord())
            finished, _, payload = inspect_finished_result(
                path, max_sessions=max_sessions, mode=mode, model=model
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
            if finished:
                status = STATUS_DONE
            elif status == STATUS_DONE:
                # A previous 150-session mixed INT8 success does not count
                # as a finished 200-session run.
                status = STATUS_PENDING
            rows.append(
                (
                    branch,
                    mode.name,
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
    print_small_workload_summary(branches, result_dir, model=model)


def print_small_workload_summary(
    branches: Sequence[str],
    result_dir: Path,
    *,
    model: str = DEFAULT_MODEL,
) -> None:
    """Show the preserved 150-session mixed INT8 check."""
    print("Small-workload mixed INT8 check (150 sessions, gap 15s, WARM unused)")
    headers = (
        "branch",
        "mode",
        "accuracy_exact_match",
        "completed_sessions",
        "peak_warm_blocks",
        "result_json",
    )
    rows: list[tuple[str, ...]] = []
    for branch in branches:
        path = result_json_path(result_dir, branch, SMALL_MIXED_MODE)
        finished, _, payload = inspect_finished_result(
            path,
            max_sessions=SMALL_WORKLOAD_SESSIONS,
            mode=SMALL_MIXED_MODE,
            model=model,
        )
        accuracy = ""
        completed = ""
        peak_warm = ""
        if payload is not None:
            if payload.get("accuracy_exact_match") is not None:
                accuracy = str(payload.get("accuracy_exact_match"))
            if payload.get("completed_sessions") is not None:
                completed = (
                    f"{payload.get('completed_sessions')}/"
                    f"{payload.get('selected_sessions')}"
                )
            observation = payload.get("hkv_observation") or {}
            if observation.get("peak_warm_blocks") is not None:
                peak_warm = str(observation.get("peak_warm_blocks"))
        if not finished and payload is None:
            continue
        rows.append((branch, SMALL_MIXED_INT8, accuracy, completed, peak_warm, str(path)))
    if not rows:
        print("  no small-workload mixed INT8 files found")
        print()
        return
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def _fmt(row: Sequence[str]) -> str:
        return "  ".join(cell.ljust(widths[index]) for index, cell in enumerate(row))

    print(_fmt(headers))
    print(_fmt(tuple("-" * width for width in widths)))
    for row in rows:
        print(_fmt(row))
    print()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the 200-session multi-turn GSM8K replay on each git branch "
            "for mixed INT8, all-hot, uniform INT8, and mixed INT4, "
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
        "--modes",
        nargs="+",
        default=[mode.name for mode in DEFAULT_MODES],
        choices=[mode.name for mode in DEFAULT_MODES],
        help="KV modes to run on every branch. Default: %(default)s",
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
    parser.add_argument(
        "--total-kv-budget-bytes",
        type=int,
        default=DEFAULT_TOTAL_KV_BUDGET_BYTES,
    )
    parser.add_argument("--warm-pool-blocks", type=int, default=DEFAULT_WARM_POOL_BLOCKS)
    parser.add_argument(
        "--cold-pool-blocks",
        type=int,
        default=0,
        help=(
            "Pinned host COLD slots passed to mixed replays. "
            "Default 0 leaves COLD off."
        ),
    )
    parser.add_argument(
        "--cold-debug",
        action="store_true",
        help="Pass --cold-debug to mixed replays when COLD is enabled.",
    )
    parser.add_argument(
        "--use-current-checkout",
        action="store_true",
        help=(
            "Evaluate the current working tree. Skip stash and branch checkout. "
            "Required when COLD or other uncommitted changes must be measured."
        ),
    )
    parser.add_argument(
        "--overlay-prompt-fix",
        action="store_true",
        help=(
            "After checking out a feature branch, copy the current checkout's "
            "fixed-prompt GSM8K harness onto that worktree. Mixed jobs on a "
            "replay that accepts --cold-pool-blocks also pass 0 so COLD stays off."
        ),
    )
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
        help=(
            "Minimum seconds between conversation starts. "
            "Default 0 keeps the stored start times so the 200-session "
            "workload can create WARM pressure."
        ),
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=DEFAULT_MAX_SESSIONS,
        help="Sessions per replay. Default 200, which is the WARM-pressure workload.",
    )
    parser.add_argument("--time-scale", type=float, default=DEFAULT_TIME_SCALE)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "Model passed to the GSM8K replay. Default: %(default)s. "
            "Qwen/Qwen3-1.7B uses the same KV budget and WARM settings."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=(
            "Sampling temperature passed to the GSM8K replay. "
            "0 is greedy decoding and keeps the current campaign default. "
            f"Must be in [0, {MAX_TEMPERATURE:g}]. "
            f"Default: {DEFAULT_TEMPERATURE:g}."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed passed to the GSM8K replay. Default: 0.",
    )
    parser.add_argument(
        "--force-rerun",
        action="append",
        default=[],
        metavar="BRANCH",
        help="Ignore a previous done status for every mode on BRANCH. Repeatable.",
    )
    parser.add_argument(
        "--skip-existing",
        dest="skip_existing",
        action="store_true",
        default=True,
        help=(
            "Skip a run when its matching result JSON is already a complete "
            "replay. This is the default."
        ),
    )
    parser.add_argument(
        "--no-skip-existing",
        dest="skip_existing",
        action="store_false",
        help="Rerun even when a complete matching result JSON already exists.",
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
            "Maximum concurrent one-GPU jobs from a login node. "
            f"Default: {LAMBDA_MAX_PARALLEL_JOBS} on Lambda with "
            f"{LAMBDA_PROJECT_ACCOUNT}, otherwise 1."
        ),
    )
    parser.add_argument(
        "--parallel-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worktree-root",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--gres", default=DEFAULT_GRES)
    parser.add_argument(
        "--time",
        default=DEFAULT_TIME,
        help="Slurm wall time HH:MM:SS. Default 24:00:00; this cluster allows up to 1 day.",
    )
    parser.add_argument("--mem", default=DEFAULT_MEM)
    parser.add_argument(
        "--cpus-per-task",
        type=int,
        default=DEFAULT_CPUS_PER_TASK,
        help="Default 2 matches the local one-GPU CPU request.",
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
    if args.account is None:
        args.account = default_slurm_account()
    if args.max_parallel_jobs is None:
        args.max_parallel_jobs = default_max_parallel_jobs(args.account)
    if args.max_parallel_jobs <= 0:
        parser.error("--max-parallel-jobs must be positive")
    if args.model not in SUPPORTED_SWEEP_MODELS:
        parser.error(
            "--model must be one of: " + ", ".join(SUPPORTED_SWEEP_MODELS)
        )
    if not 0.0 <= args.demotion_stop_utilization < args.demotion_start_utilization <= 1.0:
        parser.error("pressure thresholds must satisfy 0 <= stop < start <= 1")
    if args.cold_pool_blocks < 0:
        parser.error("--cold-pool-blocks must be non-negative")
    if args.cold_debug and args.cold_pool_blocks <= 0:
        parser.error("--cold-debug requires positive --cold-pool-blocks")
    if (
        not math.isfinite(args.temperature)
        or args.temperature < 0.0
        or args.temperature > MAX_TEMPERATURE
    ):
        parser.error(f"--temperature must be in [0, {MAX_TEMPERATURE:g}]")
    if args.use_current_checkout and args.max_parallel_jobs > 1:
        parser.error("--use-current-checkout requires --max-parallel-jobs 1")
    seen_branches: set[str] = set()
    ordered_branches: list[str] = []
    for branch in args.branches:
        if branch not in seen_branches:
            ordered_branches.append(branch)
            seen_branches.add(branch)
    args.branches = ordered_branches
    seen_modes: set[str] = set()
    ordered_modes: list[str] = []
    for mode_name in args.modes:
        if mode_name not in seen_modes:
            ordered_modes.append(mode_name)
            seen_modes.add(mode_name)
    args.modes = ordered_modes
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


@dataclass(frozen=True)
class PlannedRun:
    branch: str
    mode: ModeSpec
    path: Path
    needs_run: bool


def plan_runs(
    args: argparse.Namespace,
    state: SweepState,
    result_dir: Path,
) -> list[PlannedRun]:
    planned: list[PlannedRun] = []
    force = set(args.force_rerun)
    for branch in args.branches:
        for mode in selected_modes(args):
            path = result_json_path(result_dir, branch, mode)
            record = state.record_for(branch, mode, path)
            needs = run_needs_work(
                record,
                path,
                force=branch in force,
                skip_existing=args.skip_existing,
                max_sessions=args.max_sessions,
                mode=mode,
                model=args.model,
                temperature=requested_temperature(args),
            )
            planned.append(PlannedRun(branch, mode, path, needs))
    return planned


def pending_run_keys(planned: Sequence[PlannedRun]) -> tuple[str, ...]:
    return tuple(
        run_key(item.branch, item.mode.name) for item in planned if item.needs_run
    )


def finished_run_count(planned: Sequence[PlannedRun]) -> int:
    return sum(1 for item in planned if not item.needs_run)


def log_plan(args: argparse.Namespace, repo: Path, planned: Sequence[PlannedRun]) -> None:
    last_branch: str | None = None
    for item in planned:
        action = "run" if item.needs_run else "skip"
        LOGGER.info(
            "dry-run %s %s -> %s",
            action,
            run_key(item.branch, item.mode.name),
            item.path,
        )
        if item.needs_run:
            if item.branch != last_branch:
                if getattr(args, "use_current_checkout", False):
                    LOGGER.info("dry-run using current checkout for %s", item.branch)
                else:
                    LOGGER.info("dry-run git fetch origin && git checkout %s", item.branch)
                last_branch = item.branch
            if getattr(args, "overlay_prompt_fix", False) and item.branch != "main":
                LOGGER.info(
                    "dry-run overlay fixed-prompt harness onto %s",
                    item.branch,
                )
            if requested_temperature(args) != 0.0 and item.branch != "main":
                LOGGER.info(
                    "dry-run enable --temperature %s on %s",
                    f"{requested_temperature(args):g}",
                    item.branch,
                )
            LOGGER.info(
                "dry-run %s",
                format_command(
                    replay_command(
                        args, repo, item.mode, item.path, branch=item.branch
                    )
                ),
            )


def worktree_root_for(args: argparse.Namespace, result_dir: Path) -> Path:
    if args.worktree_root is not None:
        return args.worktree_root.expanduser().resolve()
    return result_dir / WORKTREE_DIRNAME


def link_native_artifacts(source_repo: Path, worktree: Path) -> None:
    """Reuse compiled vLLM extensions that git worktrees do not copy."""
    source_vllm = source_repo / "external" / "vllm"
    dest_vllm = worktree / "external" / "vllm"
    if not source_vllm.is_dir() or not dest_vllm.is_dir():
        return
    for artifact in source_vllm.rglob("*.so"):
        relative = artifact.relative_to(source_vllm)
        destination = dest_vllm / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            continue
        destination.symlink_to(artifact)


def copy_missing_vllm_files(source_repo: Path, worktree: Path) -> None:
    """Copy gitignored vLLM sources that worktree checkouts omit.

    The repository ignore rule ``token*`` hides files such as
    ``vllm/renderers/inputs/tokenize.py``. Sequential runs see those files in
    the main checkout; worktrees do not.
    """
    source_vllm = source_repo / "external" / "vllm"
    dest_vllm = worktree / "external" / "vllm"
    if not source_vllm.is_dir() or not dest_vllm.is_dir():
        return
    copied = 0
    for source in source_vllm.rglob("*"):
        if not source.is_file():
            continue
        if "__pycache__" in source.parts or source.suffix in {".pyc", ".pyo"}:
            continue
        relative = source.relative_to(source_vllm)
        destination = dest_vllm / relative
        if destination.exists() or destination.is_symlink():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied += 1
    if copied:
        LOGGER.info("copied %s missing vLLM files into %s", copied, worktree)


RUNTIME_INPUT_DIRS: tuple[str, ...] = ("datasets",)


def link_runtime_inputs(source_repo: Path, worktree: Path) -> None:
    """Expose gitignored datasets that worktrees do not contain."""
    for name in RUNTIME_INPUT_DIRS:
        source = source_repo / name
        destination = worktree / name
        if not source.exists():
            continue
        if destination.is_symlink() or destination.exists():
            continue
        destination.symlink_to(source)
        LOGGER.info("linked %s -> %s", destination, source)


def infer_source_repo(result_dir: Path) -> Path | None:
    for candidate in (result_dir, *result_dir.parents):
        if (candidate / ".git").exists() and (candidate / "experiments").is_dir():
            return candidate
    return None


def resolve_branch_commit(repo: Path, branch: str) -> str:
    """Fetch ``branch`` and return the commit a worktree should evaluate."""
    LOGGER.info("fetching origin for branch %s", branch)
    fetch = run_git(repo, ["fetch", "origin", branch], check=False)
    if fetch.returncode != 0:
        LOGGER.info("targeted fetch failed; fetching all of origin")
        run_git(repo, ["fetch", "origin"])

    local_exists = local_branch_exists(repo, branch)
    remote_exists = remote_branch_exists(repo, branch)
    if not local_exists and not remote_exists:
        raise RuntimeError(f"branch {branch!r} does not exist locally or on origin")

    if local_exists and remote_exists:
        local_sha = git_output(repo, ["rev-parse", branch])
        remote_sha = git_output(repo, ["rev-parse", f"origin/{branch}"])
        if local_sha != remote_sha:
            base = git_output(repo, ["merge-base", local_sha, remote_sha])
            if base == local_sha:
                current = current_branch_name(repo)
                if current != branch:
                    run_git(repo, ["branch", "-f", branch, remote_sha])
                    return remote_sha
                return remote_sha
            if base != remote_sha:
                raise RuntimeError(
                    f"could not fast-forward {branch} to origin/{branch}; "
                    "resolve the local branch before sweeping"
                )
        return local_sha
    if local_exists:
        return git_output(repo, ["rev-parse", branch])
    return git_output(repo, ["rev-parse", f"origin/{branch}"])


def ensure_slot_worktree(
    repo: Path,
    worktree: Path,
    commit: str,
) -> None:
    git_file = worktree / ".git"
    if worktree.is_dir() and git_file.exists():
        run_git(worktree, ["checkout", "--force", "--detach", commit])
        run_git(worktree, ["reset", "--hard", commit])
    else:
        if worktree.exists():
            raise RuntimeError(f"worktree path exists and is not a git checkout: {worktree}")
        worktree.parent.mkdir(parents=True, exist_ok=True)
        run_git(repo, ["worktree", "add", "--detach", str(worktree), commit])
    leftover = tracked_dirty_paths(worktree)
    if leftover:
        raise RuntimeError(
            "worktree checkout left tracked files dirty: " + ", ".join(leftover)
        )
    link_native_artifacts(repo, worktree)
    copy_missing_vllm_files(repo, worktree)
    link_runtime_inputs(repo, worktree)


def worker_cli_args(
    args: argparse.Namespace,
    *,
    worktree: Path,
    result_dir: Path,
    state_file: Path,
    item: PlannedRun,
) -> list[str]:
    command = [
        "--parallel-worker",
        "--no-srun",
        "--max-parallel-jobs",
        "1",
        "--repo-root",
        str(worktree),
        "--result-dir",
        str(result_dir),
        "--state-file",
        str(state_file),
        "--branches",
        item.branch,
        "--modes",
        item.mode.name,
        "--model",
        args.model,
        "--replay-script",
        str(args.replay_script),
        "--python",
        str(args.python),
        "--total-kv-budget-bytes",
        str(args.total_kv_budget_bytes),
        "--warm-pool-blocks",
        str(args.warm_pool_blocks),
        "--cold-pool-blocks",
        str(getattr(args, "cold_pool_blocks", 0) or 0),
        "--demotion-start-utilization",
        str(args.demotion_start_utilization),
        "--demotion-stop-utilization",
        str(args.demotion_stop_utilization),
        "--min-session-start-gap",
        f"{args.min_session_start_gap:g}",
        "--max-sessions",
        str(args.max_sessions),
        "--time-scale",
        f"{args.time_scale:g}",
        "--timeout",
        str(args.timeout),
        "--log-level",
        args.log_level,
    ]
    if item.branch in set(args.force_rerun):
        command.extend(["--force-rerun", item.branch])
    if not args.skip_existing:
        command.append("--no-skip-existing")
    if getattr(args, "cold_debug", False):
        command.append("--cold-debug")
    if getattr(args, "use_current_checkout", False):
        command.append("--use-current-checkout")
    if getattr(args, "overlay_prompt_fix", False):
        command.append("--overlay-prompt-fix")
    temperature = requested_temperature(args)
    if temperature != 0.0:
        command.extend(["--temperature", f"{temperature:g}"])
    seed = int(getattr(args, "seed", 0) or 0)
    if seed != 0:
        command.extend(["--seed", str(seed)])
    return command


@dataclass
class ParallelSlot:
    index: int
    worktree: Path
    item: PlannedRun | None = None
    process: subprocess.Popen[str] | None = None
    started_at: float | None = None


def run_parallel_coordinator(
    args: argparse.Namespace,
    repo: Path,
    result_dir: Path,
    state_file: Path,
    store: StateStore,
    planned: Sequence[PlannedRun],
) -> int:
    """Keep up to ``max_parallel_jobs`` one-GPU workers in flight."""
    source_script = Path(__file__).resolve()
    survival_script = copy_survival_script(source_script, result_dir)
    if getattr(args, "overlay_prompt_fix", False):
        stash_prompt_fix_overlay(repo, result_dir)
    worktree_root = worktree_root_for(args, result_dir)
    slots = [
        ParallelSlot(index=index, worktree=worktree_root / f"slot{index}")
        for index in range(args.max_parallel_jobs)
    ]
    install_signal_handlers()
    recover_interrupted_runs(args, store.load(), store, result_dir)
    LOGGER.info("prepared parallel worktrees under %s", worktree_root_for(args, result_dir))

    attempted: set[str] = set()
    wave_started = time.monotonic()
    done_at_wave_start = finished_run_count(plan_runs(args, store.load(), result_dir))
    exit_code = 0
    LOGGER.info(
        "parallel coordinator: up to %s jobs, account %s, model %s",
        args.max_parallel_jobs,
        args.account or "(default)",
        args.model,
    )

    try:
        while True:
            if _SHUTDOWN_REQUESTED:
                LOGGER.warning("shutdown requested; stopping parallel coordinator")
                exit_code = 130
                break

            state = store.load(quiet=True)
            planned = plan_runs(args, state, result_dir)
            in_flight = {
                run_key(slot.item.branch, slot.item.mode.name)
                for slot in slots
                if slot.item is not None
            }
            pending = [
                item
                for item in planned
                if item.needs_run and run_key(item.branch, item.mode.name) not in in_flight
            ]
            launchable = [
                item
                for item in pending
                if run_key(item.branch, item.mode.name) not in attempted
            ]

            for slot in slots:
                if slot.process is None or slot.item is None:
                    continue
                returncode = slot.process.poll()
                if returncode is None:
                    continue
                label = run_key(slot.item.branch, slot.item.mode.name)
                elapsed = time.monotonic() - (slot.started_at or time.monotonic())
                LOGGER.info(
                    "worker %s finished %s with exit %s after %.0fs",
                    slot.index,
                    label,
                    returncode,
                    elapsed,
                )
                if slot.process in _ACTIVE_ALLOCATIONS:
                    _ACTIVE_ALLOCATIONS.remove(slot.process)
                finished, problem, _payload = inspect_finished_result(
                    slot.item.path,
                    max_sessions=args.max_sessions,
                    mode=slot.item.mode,
                    model=args.model,
                    temperature=requested_temperature(args),
                )
                if returncode != 0 or not finished:
                    exit_code = 1
                    if problem:
                        LOGGER.error("%s incomplete after worker exit: %s", label, problem)
                slot.process = None
                slot.item = None
                slot.started_at = None

            launched = False
            for slot in slots:
                if slot.process is not None or not launchable:
                    continue
                item = launchable.pop(0)
                label = run_key(item.branch, item.mode.name)
                try:
                    commit = resolve_branch_commit(repo, item.branch)
                    ensure_slot_worktree(repo, slot.worktree, commit)
                    maybe_overlay_prompt_fix(
                        args,
                        destination_repo=slot.worktree,
                        result_dir=result_dir,
                        branch=item.branch,
                        source_repo=repo,
                    )
                except Exception as exc:
                    LOGGER.exception("could not prepare worktree for %s", label)
                    record = state.record_for(item.branch, item.mode, item.path)
                    record.status = STATUS_FAILED
                    record.end_time = utc_now()
                    record.last_error = str(exc)
                    store.save_merged_run(state, item.branch, item.mode.name, record)
                    attempted.add(label)
                    exit_code = 1
                    continue

                command = srun_command(
                    args,
                    survival_script,
                    worker_cli_args(
                        args,
                        worktree=slot.worktree,
                        result_dir=result_dir,
                        state_file=state_file,
                        item=item,
                    ),
                    job_name=f"{args.job_name}-{branch_safe_name(item.branch)}-{item.mode.name}",
                )
                LOGGER.info("launching %s on slot %s: %s", label, slot.index, format_command(command))
                process = subprocess.Popen(command, cwd=repo)
                slot.process = process
                slot.item = item
                slot.started_at = time.monotonic()
                _ACTIVE_ALLOCATIONS.append(process)
                attempted.add(label)
                launched = True

            state = store.load(quiet=True)
            planned = plan_runs(args, state, result_dir)
            still_pending = [item for item in planned if item.needs_run]
            busy = any(slot.process is not None for slot in slots)
            if not still_pending and not busy:
                LOGGER.info("sweep complete")
                exit_code = 0
                break
            if not busy and not launched:
                done_now = finished_run_count(planned)
                elapsed = time.monotonic() - wave_started
                if still_pending and done_now <= done_at_wave_start and elapsed < SHORT_ALLOCATION_SECONDS:
                    LOGGER.error(
                        "parallel wave ended after %.0fs without progress; "
                        "stopping automatic resume",
                        elapsed,
                    )
                    return exit_code or 1
                if not still_pending:
                    break
                LOGGER.info(
                    "%s unfinished runs remain; starting another parallel wave",
                    len(still_pending),
                )
                attempted.clear()
                wave_started = time.monotonic()
                done_at_wave_start = done_now
                time.sleep(ALLOCATION_RETRY_SLEEP_SECONDS)
                continue

            time.sleep(PARALLEL_POLL_SECONDS)
    finally:
        for slot in slots:
            process = slot.process
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process in _ACTIVE_ALLOCATIONS:
                _ACTIVE_ALLOCATIONS.remove(process)

    state = store.load(quiet=True)
    print_summary(
        args.branches,
        selected_modes(args),
        state,
        result_dir,
        max_sessions=args.max_sessions,
        model=args.model,
    )
    remaining = [
        run_key(item.branch, item.mode.name)
        for item in plan_runs(args, state, result_dir)
        if item.needs_run
    ]
    if remaining:
        LOGGER.info("unfinished runs remain: %s", ", ".join(remaining))
        return exit_code or 1
    return 0


def run_sweep(args: argparse.Namespace, repo: Path, raw_argv: Sequence[str]) -> int:
    result_dir = (
        args.result_dir.expanduser().resolve()
        if args.result_dir is not None
        else default_result_dir_for_model(repo, args.model)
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
    modes = selected_modes(args)
    planned = plan_runs(args, state, result_dir)
    pending = [item for item in planned if item.needs_run]

    LOGGER.info("repository root %s", repo)
    LOGGER.info("result directory %s", result_dir)
    LOGGER.info("state file %s", state_file)
    LOGGER.info("model %s", args.model)
    LOGGER.info("branches: %s", ", ".join(args.branches))
    LOGGER.info("modes: %s", ", ".join(mode.name for mode in modes))
    LOGGER.info(
        "COLD pool blocks %s; debug %s; thresholds %.2f/%.2f",
        args.cold_pool_blocks,
        args.cold_debug,
        args.demotion_start_utilization,
        args.demotion_stop_utilization,
    )
    if args.use_current_checkout:
        LOGGER.info("using current checkout; stash and branch checkout are skipped")
    LOGGER.info(
        "slurm account %s; max parallel jobs %s",
        args.account or "(none)",
        args.max_parallel_jobs,
    )

    source_script = Path(__file__).resolve()
    survival_script = result_dir / SURVIVAL_SCRIPT_NAME
    launch_script = survival_script if survival_script.is_file() else source_script

    if not pending:
        LOGGER.info("no pending runs")
        print_summary(
            args.branches,
            modes,
            state,
            result_dir,
            max_sessions=args.max_sessions,
            model=args.model,
        )
        return 0

    use_parallel = (
        args.max_parallel_jobs > 1
        and not args.parallel_worker
        and not args.no_srun
        and not in_slurm_allocation()
    )
    if in_slurm_allocation() and args.max_parallel_jobs > 1 and not args.parallel_worker:
        LOGGER.info(
            "already inside a Slurm allocation; running sequentially on this GPU"
        )
    if use_parallel:
        LOGGER.info(
            "not inside a Slurm allocation; keeping up to %s one-GPU jobs in flight",
            args.max_parallel_jobs,
        )
        if args.dry_run:
            log_plan(args, repo, planned)
            preview = [item for item in planned if item.needs_run][: args.max_parallel_jobs]
            for index, item in enumerate(preview):
                LOGGER.info(
                    "dry-run parallel slot %s would evaluate %s",
                    index,
                    run_key(item.branch, item.mode.name),
                )
            print_summary(
                args.branches,
                modes,
                state,
                result_dir,
                max_sessions=args.max_sessions,
                model=args.model,
            )
            return 0
        return run_parallel_coordinator(
            args, repo, result_dir, state_file, store, planned
        )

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
            log_plan(args, repo, planned)
            print_summary(
                args.branches,
                modes,
                state,
                result_dir,
                max_sessions=args.max_sessions,
                model=args.model,
            )
            return 0
        copy_survival_script(source_script, result_dir)
        allocation_index = 0
        last_returncode = 1
        while True:
            state = store.load()
            planned = plan_runs(args, state, result_dir)
            pending_before = pending_run_keys(planned)
            done_before = finished_run_count(planned)
            if not pending_before:
                LOGGER.info("no pending runs")
                print_summary(
                    args.branches,
                    modes,
                    state,
                    result_dir,
                    max_sessions=args.max_sessions,
                    model=args.model,
                )
                return 0

            allocation_index += 1
            command = srun_command(
                args,
                result_dir / SURVIVAL_SCRIPT_NAME,
                forwarded_cli_args(raw_argv, repo),
            )
            LOGGER.info(
                "requesting allocation %s for %s unfinished runs",
                allocation_index,
                len(pending_before),
            )
            LOGGER.info("launching allocation: %s", format_command(command))
            started = datetime.now(timezone.utc)
            try:
                completed = subprocess.run(command, cwd=repo, check=False)
            except KeyboardInterrupt:
                LOGGER.warning("login-node sweep interrupted; not requesting another allocation")
                return 130
            last_returncode = completed.returncode
            elapsed = (datetime.now(timezone.utc) - started).total_seconds()

            state = store.load()
            planned = plan_runs(args, state, result_dir)
            pending_after = pending_run_keys(planned)
            done_after = finished_run_count(planned)
            print_summary(
                args.branches,
                modes,
                state,
                result_dir,
                max_sessions=args.max_sessions,
                model=args.model,
            )
            if not pending_after:
                LOGGER.info("sweep complete")
                return 0

            made_progress = done_after > done_before or pending_after != pending_before
            if not made_progress and elapsed < SHORT_ALLOCATION_SECONDS:
                LOGGER.error(
                    "allocation %s ended after %.0fs without progress "
                    "(srun exit %s); stopping automatic resume",
                    allocation_index,
                    elapsed,
                    last_returncode,
                )
                return last_returncode or 1

            LOGGER.info(
                "allocation %s ended with %s unfinished runs; "
                "requesting a new srun automatically",
                allocation_index,
                len(pending_after),
            )
            time.sleep(ALLOCATION_RETRY_SLEEP_SECONDS)

    if args.dry_run:
        log_plan(args, repo, planned)
        print_summary(
            args.branches,
            modes,
            state,
            result_dir,
            max_sessions=args.max_sessions,
            model=args.model,
        )
        return 0

    install_signal_handlers()
    copy_survival_script(source_script, result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    if getattr(args, "overlay_prompt_fix", False):
        stash_prompt_fix_overlay(repo, result_dir)
    recover_interrupted_runs(args, state, store, result_dir)
    planned = plan_runs(args, state, result_dir)

    if state.original_branch is None and not args.parallel_worker:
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
    checked_out: str | None = None
    try:
        if not args.parallel_worker and not args.use_current_checkout:
            stash_tracked_changes(repo, state, store)
        for item in planned:
            record = state.record_for(item.branch, item.mode, item.path)
            label = run_key(item.branch, item.mode.name)
            if not item.needs_run:
                finished, _, payload = inspect_finished_result(
                    item.path,
                    max_sessions=args.max_sessions,
                    mode=item.mode,
                    model=args.model,
                    temperature=requested_temperature(args),
                )
                if finished and payload is not None:
                    mark_done_from_existing(record, item.path, payload)
                    persist_sweep_state(
                        args, store, state, branch=item.branch, mode=item.mode, record=record
                    )
                    LOGGER.info(
                        "skipping %s; matching result JSON already exists at %s",
                        label,
                        item.path,
                    )
                else:
                    LOGGER.info("skipping %s (status=%s)", label, record.status)
                continue

            if _SHUTDOWN_REQUESTED:
                LOGGER.warning("shutdown requested before starting %s", label)
                record.status = STATUS_RUNNING
                record.last_error = "allocation ended before this run started"
                persist_sweep_state(
                    args, store, state, branch=item.branch, mode=item.mode, record=record
                )
                exit_code = 1
                break

            LOGGER.info("starting %s from the beginning", label)
            if item.path.is_file() or item.path.with_suffix(".log").is_file():
                archive_previous_outputs(item.path)
            record.status = STATUS_RUNNING
            record.start_time = utc_now()
            record.end_time = None
            record.result_json = str(item.path)
            record.exit_code = None
            record.last_error = None
            persist_sweep_state(
                args, store, state, branch=item.branch, mode=item.mode, record=record
            )

            try:
                if args.use_current_checkout:
                    checked_out = item.branch
                elif checked_out != item.branch:
                    if args.parallel_worker:
                        commit = resolve_branch_commit(repo, item.branch)
                        run_git(repo, ["checkout", "--force", "--detach", commit])
                        source_repo = infer_source_repo(item.path.parent)
                        if source_repo is not None:
                            link_native_artifacts(source_repo, repo)
                            copy_missing_vllm_files(source_repo, repo)
                            link_runtime_inputs(source_repo, repo)
                    else:
                        checkout_branch(repo, item.branch)
                    checked_out = item.branch
                maybe_overlay_prompt_fix(
                    args,
                    destination_repo=repo,
                    result_dir=item.path.parent,
                    branch=item.branch,
                    source_repo=infer_source_repo(item.path.parent),
                )
                maybe_enable_feature_temperature(args, repo, item.branch)
                replay_script = Path(args.replay_script)
                if not replay_script.is_absolute():
                    replay_script = repo / replay_script
                if not replay_script.is_file():
                    raise RuntimeError(
                        f"{replay_script} is missing on branch {item.branch}"
                    )
                command = replay_command(
                    args, repo, item.mode, item.path, branch=item.branch
                )
                capture_log = item.path.with_suffix(".sweep.log")
                child_exit = run_replay(
                    command, repo=repo, env=env, capture_log=capture_log
                )
            except Exception as exc:
                LOGGER.exception("%s failed before or during launch", label)
                record.status = STATUS_RUNNING if _SHUTDOWN_REQUESTED else STATUS_FAILED
                record.end_time = utc_now()
                record.exit_code = None
                record.last_error = str(exc)
                persist_sweep_state(
                    args, store, state, branch=item.branch, mode=item.mode, record=record
                )
                exit_code = 1
                checked_out = None
                if _SHUTDOWN_REQUESTED:
                    break
                continue

            record.exit_code = child_exit
            record.end_time = utc_now()
            finished, problem, payload = inspect_finished_result(
                item.path,
                max_sessions=args.max_sessions,
                mode=item.mode,
                model=args.model,
                temperature=requested_temperature(args),
            )

            if _SHUTDOWN_REQUESTED:
                record.status = STATUS_RUNNING
                record.last_error = (
                    f"process killed before a complete result was written "
                    f"(exit_code={child_exit})"
                )
                LOGGER.warning("%s: %s", label, record.last_error)
                persist_sweep_state(
                    args, store, state, branch=item.branch, mode=item.mode, record=record
                )
                exit_code = 1
                break

            if killed_by_signal(child_exit) and not finished:
                record.status = STATUS_FAILED
                record.last_error = (
                    f"replay was killed before a complete result was written "
                    f"(exit_code={child_exit})"
                )
                LOGGER.error("%s failed: %s", label, record.last_error)
                persist_sweep_state(
                    args, store, state, branch=item.branch, mode=item.mode, record=record
                )
                exit_code = 1
                continue

            if child_exit == 0 and finished:
                record.status = STATUS_DONE
                record.last_error = None
                LOGGER.info(
                    "%s done: accuracy_exact_match=%s completed_sessions=%s",
                    label,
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
                LOGGER.error("%s failed: %s", label, record.last_error)
                LOGGER.info("continuing with the next run after failure of %s", label)
                exit_code = 1
            persist_sweep_state(
                args, store, state, branch=item.branch, mode=item.mode, record=record
            )
    finally:
        if not args.parallel_worker and not args.use_current_checkout:
            try:
                restore_original_checkout(repo, state, store)
            except Exception:
                LOGGER.exception("failed to restore the original git checkout")
                exit_code = 1

    state = store.load()
    print_summary(
        args.branches,
        modes,
        state,
        result_dir,
        max_sessions=args.max_sessions,
        model=args.model,
    )
    remaining = [
        run_key(item.branch, item.mode.name)
        for item in plan_runs(args, state, result_dir)
        if item.needs_run
    ]
    if remaining:
        LOGGER.info(
            "unfinished runs remain: %s; the login-node process will request a new srun",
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
