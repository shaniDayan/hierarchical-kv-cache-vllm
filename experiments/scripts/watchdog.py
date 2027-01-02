#!/usr/bin/env python3
"""Watch Slurm experiment jobs and publish a status snapshot.

The watchdog records queue state, recent result files, and detected
problems in ``experiments/results/watchdog_status.json``. By default it
only reports. ``--auto-restart`` is off unless explicitly enabled.

Examples::

    conda activate vllm024
    cd /home/shani.dayan/kv_cache_project
    PYTHONPATH=$PWD python experiments/scripts/watchdog.py --once --dry-run
    PYTHONPATH=$PWD python experiments/scripts/watchdog.py --once --dry-run-commands
    PYTHONPATH=$PWD python experiments/scripts/watchdog.py --push --pull
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


LOGGER = logging.getLogger("hkv_watchdog")
DEFAULT_INTERVAL_SECONDS = 20 * 60
DEFAULT_HEARTBEAT_SECONDS = 5 * 60
DEFAULT_STALE_LOG_SECONDS = 2 * 60 * 60
DEFAULT_ERROR_REPEAT = 3
MAX_PUSH_ATTEMPTS = 3
MAX_REBASE_CONFLICT_STEPS = 20
MAX_COMMIT_FILE_BYTES = 90 * 1024 * 1024
STATUS_RELATIVE = Path("experiments/results/watchdog_status.json")
QUEUE_RELATIVE = Path("experiments/results/command_queue.json")
HEARTBEAT_RELATIVE = Path("experiments/results/watchdog_heartbeat.json")
CAMPAIGN_LAUNCH_COOLDOWN_SECONDS = 60 * 60
ALLOWED_TEMPLATES = ("run_sweep", "rerun_last", "status_only")
ALLOWED_MODELS = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
ALLOWED_MODES = ("all-hot", "mixed-int8", "mixed-int4", "uniform-int8")
ALLOWED_WARM_POOLS = (512, 1024, 1536)
ALLOWED_BRANCHES = (
    "main",
    "feature/cold-cpu-restore",
    "feature/shared-warm-prefix",
    "feature/overlap-demotion",
    "feature/recency-window",
)
ALLOWED_COLD_POOLS = (0, 1024)
DEFAULT_MAX_SESSIONS = 200
MAX_SWEEP_SESSIONS = 300
MIN_DEMOTION_THRESHOLD = 0.3
MAX_DEMOTION_THRESHOLD = 0.95
MAX_SEED_VALUE = 2**31 - 1
COMPLETION_GRACE_SECONDS = 120
ALLOWED_SWEEP_PARAMS = (
    "model",
    "temperatures",
    "modes",
    "warm_pool_blocks",
    "branches",
    "cold_pool_blocks",
    "max_sessions",
    "allow_parallel",
    "start_threshold",
    "stop_threshold",
    "seed",
)
MODE_REPLAY = {
    "all-hot": ("all-hot", None),
    "mixed-int8": ("mixed", "int8"),
    "mixed-int4": ("mixed", "int4"),
    "uniform-int8": ("uniform-int8", None),
}
MODEL_TAGS = {
    "Qwen/Qwen3-0.6B": "Qwen3-0.6B",
    "Qwen/Qwen3-1.7B": "Qwen3-1.7B",
}
BRANCH_TAGS = {
    "main": "main",
    "feature/cold-cpu-restore": "cold-cpu-restore",
    "feature/shared-warm-prefix": "shared-warm-prefix",
    "feature/overlap-demotion": "overlap-demotion",
    "feature/recency-window": "recency-window",
}
FIXED_TOTAL_KV_BUDGET_BYTES = 3758096384
FIXED_DEMOTION_START = 0.70
FIXED_DEMOTION_STOP = 0.55
FIXED_TIMEOUT_SECONDS = 7200
FIXED_DATASET = "datasets/gsm8k_multiturn/timed/gsm8k_multiturn_test.jsonl"
DEFAULT_SWEEP_PARAMS = {
    "temperatures": [0.0],
    "warm_pool_blocks": [1024],
    "branches": ["main"],
    "cold_pool_blocks": 0,
    "max_sessions": DEFAULT_MAX_SESSIONS,
    "allow_parallel": False,
    "start_threshold": FIXED_DEMOTION_START,
    "stop_threshold": FIXED_DEMOTION_STOP,
    "seed": None,
}
SKIP_DIR_NAMES = {".sweep-worktrees", ".promptfix-overlay", ".git"}
ERROR_PATTERNS = (
    re.compile(r"\bERROR\b"),
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"CUDA error", re.IGNORECASE),
    re.compile(r"CUDA out of memory", re.IGNORECASE),
    re.compile(r"RuntimeError:"),
    re.compile(r"srun: error:", re.IGNORECASE),
)
SRUN_JOB_RE = re.compile(
    r"--job-name=(?P<job>\S+).*--result-json\s+(?P<result>\S+)"
)
STARTING_JOB_RE = re.compile(r"INFO starting (?P<job>\S+)$")
GIT_BIN = "/usr/bin/git" if Path("/usr/bin/git").is_file() else "git"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def isoformat(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def find_repo_root(explicit: Path | None, start: Path) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() and (candidate / "experiments").is_dir():
            return candidate
    raise SystemExit(f"could not find repository root from {start}")


def run_command(
    command: Sequence[str],
    *,
    cwd: Path,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        list(command),
        cwd=str(cwd),
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"{' '.join(command)} failed: {detail}")
    return completed


def safe_relative(path: Path, repo: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo.resolve()))
    except (OSError, ValueError):
        return str(path)


def add_problem(status: dict[str, Any], problem: dict[str, Any]) -> None:
    problems = status.setdefault("problems", [])
    key = json.dumps(problem, sort_keys=True)
    for existing in problems:
        if json.dumps(existing, sort_keys=True) == key:
            return
    problems.append(problem)


def parse_squeue(repo: Path, user: str) -> list[dict[str, str]]:
    completed = run_command(
        [
            "squeue",
            "-u",
            user,
            "-h",
            "-o",
            "%i|%j|%T|%M|%N|%R|%P",
        ],
        cwd=repo,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "squeue failed: " + (completed.stderr or completed.stdout).strip()
        )
    jobs: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        parts = line.split("|")
        if len(parts) != 7:
            continue
        job_id, name, state, elapsed, node, reason, partition = parts
        jobs.append(
            {
                "job_id": job_id.strip(),
                "name": name.strip(),
                "state": state.strip(),
                "elapsed": elapsed.strip(),
                "node": node.strip(),
                "reason": reason.strip(),
                "partition": partition.strip(),
            }
        )
    return jobs


def iter_result_files(results_root: Path) -> list[Path]:
    files: list[Path] = []
    if not results_root.is_dir():
        return files
    for dirpath, dirnames, filenames in os.walk(results_root):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES]
        for filename in filenames:
            path = Path(dirpath) / filename
            if filename.endswith(".log") or filename.endswith(".json"):
                files.append(path)
    return files


def file_record(path: Path, repo: Path) -> dict[str, Any] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    return {
        "path": safe_relative(path, repo),
        "mtime": isoformat(mtime),
        "age_seconds": int((utc_now() - mtime).total_seconds()),
        "size_bytes": stat.st_size,
    }


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def newest_files(results_root: Path, repo: Path, limit: int = 12) -> dict[str, list[dict[str, Any]]]:
    logs: list[Path] = []
    states: list[Path] = []
    for path in iter_result_files(results_root):
        name = path.name
        if name.endswith(".log"):
            logs.append(path)
        elif name.endswith("_state.json") or name == "watchdog_status.json":
            states.append(path)
    logs.sort(key=_safe_mtime, reverse=True)
    states.sort(key=_safe_mtime, reverse=True)
    log_records = [rec for path in logs[:limit] if (rec := file_record(path, repo)) is not None]
    state_records = [rec for path in states[:limit] if (rec := file_record(path, repo)) is not None]
    return {
        "logs": log_records,
        "state_files": state_records,
    }


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def result_is_complete(path: Path) -> bool:
    payload = load_json(path)
    if payload is None:
        return False
    termination = payload.get("termination")
    validation = payload.get("validation")
    if not isinstance(termination, dict) or not isinstance(validation, dict):
        return False
    selected = payload.get("selected_sessions")
    completed = payload.get("completed_sessions")
    return (
        isinstance(selected, int)
        and selected > 0
        and completed == selected
        and termination.get("status") == "completed"
        and not termination.get("timed_out")
        and validation.get("passed") is True
    )


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_blocked_commit_path(path: Path) -> bool:
    name = path.name
    if name.endswith(".log") or ".log." in name:
        return True
    try:
        if path.is_file() and path.stat().st_size >= MAX_COMMIT_FILE_BYTES:
            return True
    except OSError:
        return True
    return False


def is_publishable_result_json(path: Path) -> bool:
    """Return True only for complete, valid result JSON files safe to commit."""
    if not path.is_file() or path.suffix != ".json":
        return False
    if _is_blocked_commit_path(path):
        return False
    name = path.name
    if (
        name.endswith("_state.json")
        or name in {STATUS_RELATIVE.name, QUEUE_RELATIVE.name, HEARTBEAT_RELATIVE.name}
    ):
        return False
    payload = load_json(path)
    if payload is None:
        return False
    termination = payload.get("termination")
    validation = payload.get("validation")
    if not isinstance(termination, dict) or not isinstance(validation, dict):
        return False
    selected = payload.get("selected_sessions")
    completed = payload.get("completed_sessions")
    if not (
        isinstance(selected, int)
        and not isinstance(selected, bool)
        and selected > 0
        and completed == selected
        and termination.get("status") == "completed"
        and not termination.get("timed_out")
        and validation.get("passed") is True
    ):
        return False
    accuracy_exact = payload.get("accuracy_exact_match")
    accuracy_block = payload.get("accuracy")
    if _is_finite_number(accuracy_exact):
        return True
    if isinstance(accuracy_block, dict) and _is_finite_number(
        accuracy_block.get("accuracy_exact_match")
    ):
        return True
    return False


def queue_result_directories(
    repo: Path,
    *,
    queue: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
) -> list[Path]:
    """Return existing result directories written by the command queue."""
    dirs: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        try:
            resolved = candidate.resolve()
        except OSError:
            return
        if resolved not in seen and resolved.is_dir():
            seen.add(resolved)
            dirs.append(resolved)

    results_root = repo / "experiments" / "results"
    if results_root.is_dir():
        try:
            for entry in sorted(results_root.iterdir()):
                if entry.is_dir() and entry.name.startswith("queue_"):
                    _add(entry)
        except OSError:
            pass

    if isinstance(status, dict):
        for decision in status.get("command_decisions") or []:
            if not isinstance(decision, dict):
                continue
            for raw in decision.get("result_dirs") or []:
                if isinstance(raw, str) and raw:
                    path = Path(raw)
                    _add(path if path.is_absolute() else (repo / path))

    if isinstance(queue, dict):
        for command in queue.get("commands") or []:
            if not isinstance(command, dict):
                continue
            params = command.get("params")
            if not isinstance(params, dict):
                continue
            explicit_dir = params.get("result_dir")
            if isinstance(explicit_dir, str) and explicit_dir:
                path = Path(explicit_dir)
                _add(path if path.is_absolute() else (repo / path))
            if command.get("template") != "run_sweep":
                continue
            validated, _err = normalize_sweep_params(params)
            if validated is None:
                continue
            for temperature in validated["temperatures"]:
                for warm in validated["warm_pool_blocks"]:
                    _add(
                        sweep_result_dir(
                            repo,
                            model=validated["model"],
                            temperature=temperature,
                            warm_pool_blocks=warm,
                            cold_pool_blocks=validated["cold_pool_blocks"],
                            max_sessions=validated["max_sessions"],
                            start_threshold=validated["start_threshold"],
                            stop_threshold=validated["stop_threshold"],
                            seed=validated["seed"],
                        )
                    )
                    if validated["max_sessions"] != DEFAULT_MAX_SESSIONS:
                        _add(
                            sweep_result_dir(
                                repo,
                                model=validated["model"],
                                temperature=temperature,
                                warm_pool_blocks=warm,
                                cold_pool_blocks=validated["cold_pool_blocks"],
                                max_sessions=DEFAULT_MAX_SESSIONS,
                                start_threshold=validated["start_threshold"],
                                stop_threshold=validated["stop_threshold"],
                                seed=validated["seed"],
                            )
                        )
    return dirs


def find_uncommitted_finished_results(
    repo: Path,
    *,
    queue: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
) -> list[Path]:
    """Return completed, valid queue result JSON files not yet cleanly committed."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    for directory in queue_result_directories(repo, queue=queue, status=status):
        for dirpath, dirnames, filenames in os.walk(directory):
            dirnames[:] = sorted(name for name in dirnames if name not in SKIP_DIR_NAMES)
            for filename in sorted(filenames):
                if not filename.endswith(".json"):
                    continue
                path = (Path(dirpath) / filename).resolve()
                if path in seen:
                    continue
                if is_publishable_result_json(path):
                    seen.add(path)
                    candidates.append(path)
    if not candidates:
        return []

    repo_resolved = repo.resolve()
    rel_to_path: dict[str, Path] = {}
    for path in candidates:
        try:
            rel = str(path.relative_to(repo_resolved))
        except ValueError:
            continue
        rel_to_path[rel] = path
    if not rel_to_path:
        return []

    res = run_command(
        [
            GIT_BIN,
            "status",
            "--porcelain",
            "-z",
            "--untracked-files=all",
            "--",
            *sorted(rel_to_path),
        ],
        cwd=repo,
        check=False,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise RuntimeError(f"git status for finished results failed: {detail}")

    uncommitted: list[Path] = []
    for entry in res.stdout.split("\0"):
        if len(entry) < 4:
            continue
        rel = entry[3:]
        path = rel_to_path.get(rel)
        if path is not None and not _is_blocked_commit_path(path):
            uncommitted.append(path)
    return sorted(uncommitted)


def parse_campaign_jobs(repo: Path) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}
    log_paths: list[Path] = []
    results_root = repo / "experiments/results"
    if results_root.is_dir():
        for dirpath, dirnames, filenames in os.walk(results_root):
            dirnames[:] = [name for name in dirnames if name not in SKIP_DIR_NAMES]
            for filename in filenames:
                if filename in {
                    "combined_campaign.log",
                    "branch_sweep.log",
                    "campaigns.log",
                } or filename.endswith(".sweep.log"):
                    log_paths.append(Path(dirpath) / filename)
    for log_path in log_paths:
        try:
            if log_path.stat().st_size > 20_000_000:
                continue
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if "--job-name=" not in text and "INFO starting " not in text:
            continue
        for line in text.splitlines():
            match = SRUN_JOB_RE.search(line)
            if match:
                job = match.group("job")
                result = match.group("result").strip("'\"")
                mapping[job] = {
                    "job_name": job,
                    "result_json": result,
                    "source_log": str(log_path),
                    "started": mapping.get(job, {}).get("started", ""),
                }
            start = STARTING_JOB_RE.search(line)
            if start:
                job = start.group("job")
                if job in mapping:
                    mapping[job]["started"] = "true"
    return mapping


def result_path_for_job(job_name: str, mapping: dict[str, dict[str, str]], repo: Path) -> Path | None:
    info = mapping.get(job_name)
    if info and info.get("result_json"):
        path = Path(info["result_json"])
        if not path.is_absolute():
            path = repo / path
        return path
    return None


def log_path_for_result(result_json: Path | None) -> Path | None:
    if result_json is None:
        return None
    log_path = result_json.with_suffix(".log")
    return log_path if log_path.is_file() else None


def count_repeated_errors(log_path: Path, tail_bytes: int = 200_000) -> dict[str, int]:
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - tail_bytes), os.SEEK_SET)
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return {}
    counts: dict[str, int] = {}
    for pattern in ERROR_PATTERNS:
        found = pattern.findall(text)
        if found:
            counts[pattern.pattern] = len(found)
    return counts


def git_snapshot(repo: Path) -> dict[str, Any]:
    try:
        branch = run_command(
            [GIT_BIN, "branch", "--show-current"], cwd=repo
        ).stdout.strip()
        head = run_command([GIT_BIN, "rev-parse", "HEAD"], cwd=repo).stdout.strip()
        origin_ref = f"origin/{branch or 'main'}"
        origin = run_command(
            [GIT_BIN, "rev-parse", origin_ref], cwd=repo, check=False
        )
        origin_sha = origin.stdout.strip() if origin.returncode == 0 else ""
        ahead = 0
        behind = 0
        origin_commit_ts = 0.0
        if origin_sha:
            counts = run_command(
                [GIT_BIN, "rev-list", "--left-right", "--count", f"{origin_ref}...HEAD"],
                cwd=repo,
                check=False,
            )
            if counts.returncode == 0:
                left, right = counts.stdout.split()
                behind = int(left)
                ahead = int(right)
            ts_res = run_command(
                [GIT_BIN, "show", "-s", "--format=%ct", origin_sha],
                cwd=repo,
                check=False,
            )
            if ts_res.returncode == 0:
                try:
                    origin_commit_ts = float(ts_res.stdout.strip())
                except ValueError:
                    origin_commit_ts = 0.0
        push_blocked = ahead > 0
        reason = ""
        campaign_log = repo / "experiments/results/gsm8k_multiturn_promptfix/combined_campaign.log"
        if push_blocked and campaign_log.is_file():
            try:
                log_mtime = campaign_log.stat().st_mtime
                if log_mtime > origin_commit_ts:
                    text = campaign_log.read_text(encoding="utf-8", errors="replace")
                    if "git push origin HEAD failed" in text:
                        last = text.rsplit("git push origin HEAD failed", 1)[-1]
                        reason = " ".join(last.strip().splitlines()[:8])[:500]
            except OSError:
                pass
        return {
            "branch": branch,
            "head": head,
            "origin_main": origin_sha,
            "ahead": ahead,
            "behind": behind,
            "push_blocked": push_blocked,
            "push_blocked_reason": reason,
        }
    except Exception as exc:
        LOGGER.exception("git_snapshot failed")
        return {
            "branch": "",
            "head": "",
            "origin_main": "",
            "ahead": 0,
            "behind": 0,
            "push_blocked": False,
            "push_blocked_reason": "",
            "error": str(exc),
        }


def load_previous_status(path: Path) -> dict[str, Any] | None:
    return load_json(path)


def detect_problems(
    *,
    jobs: list[dict[str, str]],
    mapping: dict[str, dict[str, str]],
    previous: dict[str, Any] | None,
    newest: dict[str, list[dict[str, Any]]],
    git_info: dict[str, Any],
    repo: Path,
    stale_log_seconds: int,
    error_repeat: int,
    squeue_ok: bool = True,
) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    current_ids = {job["job_id"] for job in jobs}
    current_names = {job["name"] for job in jobs}

    previous_jobs = []
    if previous:
        previous_jobs = previous.get("jobs") or []
    if squeue_ok:
        for old in previous_jobs:
            job_id = str(old.get("job_id", ""))
            name = str(old.get("name", ""))
            if job_id and job_id not in current_ids:
                result = result_path_for_job(name, mapping, repo)
                if result is None or not result_is_complete(result):
                    problems.append(
                        {
                            "kind": "job_disappeared_without_complete_result",
                            "job_id": job_id,
                            "job_name": name,
                            "result_json": str(result) if result else "",
                        }
                    )

        for job_name, info in mapping.items():
            if info.get("started") != "true":
                continue
            if job_name in current_names:
                continue
            result = result_path_for_job(job_name, mapping, repo)
            if result is None:
                continue
            if result_is_complete(result):
                continue
            problems.append(
                {
                    "kind": "started_job_missing_complete_result",
                    "job_name": job_name,
                    "result_json": str(result),
                }
            )

    for job in jobs:
        if job["state"] not in {"RUNNING", "R"}:
            continue
        result = result_path_for_job(job["name"], mapping, repo)
        log_path = log_path_for_result(result)
        if log_path is None:
            continue
        try:
            age = int(time.time() - log_path.stat().st_mtime)
        except OSError:
            continue
        rel_log = safe_relative(log_path, repo)
        if age > stale_log_seconds:
            problems.append(
                {
                    "kind": "running_job_log_stale",
                    "job_id": job["job_id"],
                    "job_name": job["name"],
                    "log": rel_log,
                    "age_seconds": age,
                }
            )
        counts = count_repeated_errors(log_path)
        repeated = {key: value for key, value in counts.items() if value >= error_repeat}
        if repeated:
            problems.append(
                {
                    "kind": "repeated_log_errors",
                    "job_id": job["job_id"],
                    "job_name": job["name"],
                    "log": rel_log,
                    "counts": repeated,
                }
            )

    if git_info.get("error"):
        problems.append(
            {
                "kind": "git_snapshot_error",
                "error": str(git_info["error"]),
            }
        )

    if git_info.get("push_blocked"):
        problems.append(
            {
                "kind": "git_push_blocked",
                "ahead": git_info.get("ahead"),
                "reason": git_info.get("push_blocked_reason") or "local branch is ahead of origin",
            }
        )

    # Deduplicate started-job problems that are already covered by a live queue.
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for problem in problems:
        key = json.dumps(problem, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        unique.append(problem)
    return unique


def status_fingerprint(status: dict[str, Any]) -> str:
    payload = dict(status)
    payload.pop("timestamp", None)
    payload.pop("hostname", None)
    payload.pop("heartbeat", None)
    jobs = []
    for job in payload.get("jobs") or []:
        item = dict(job)
        item.pop("elapsed", None)
        jobs.append(item)
    payload["jobs"] = jobs
    newest = payload.get("newest_files") or {}
    trimmed = {}
    for key, records in newest.items():
        trimmed[key] = [
            {k: v for k, v in record.items() if k != "age_seconds"}
            for record in records
        ]
    payload["newest_files"] = trimmed
    return json.dumps(payload, sort_keys=True)


def collect_status(
    args: argparse.Namespace,
    repo: Path,
    *,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user = args.user or os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    status_path = repo / args.status_path
    if previous is None:
        previous = load_previous_status(status_path)
    extra_problems: list[dict[str, Any]] = []

    squeue_ok = True
    try:
        jobs = parse_squeue(repo, user)
    except Exception as exc:
        LOGGER.exception("squeue failed")
        squeue_ok = False
        jobs = list((previous or {}).get("jobs") or [])
        extra_problems.append({"kind": "squeue_error", "error": str(exc)})

    try:
        mapping = parse_campaign_jobs(repo)
    except Exception as exc:
        LOGGER.exception("parse_campaign_jobs failed")
        mapping = {}
        extra_problems.append({"kind": "file_read_error", "source": "campaign_logs", "error": str(exc)})

    results_root = repo / "experiments" / "results"
    try:
        newest = newest_files(results_root, repo)
    except Exception as exc:
        LOGGER.exception("newest_files scan failed")
        newest = {"logs": [], "state_files": []}
        extra_problems.append({"kind": "file_read_error", "source": "newest_files", "error": str(exc)})

    git_info = git_snapshot(repo)
    try:
        problems = detect_problems(
            jobs=jobs,
            mapping=mapping,
            previous=previous,
            newest=newest,
            git_info=git_info,
            repo=repo,
            stale_log_seconds=args.stale_log_seconds,
            error_repeat=args.error_repeat,
            squeue_ok=squeue_ok,
        )
    except Exception as exc:
        LOGGER.exception("detect_problems failed")
        problems = []
        extra_problems.append({"kind": "detect_problems_error", "error": str(exc)})

    status: dict[str, Any] = {
        "timestamp": isoformat(utc_now()),
        "hostname": socket.gethostname(),
        "user": user,
        "dry_run": bool(args.dry_run),
        "auto_restart_enabled": bool(args.auto_restart),
        "squeue_ok": squeue_ok,
        "jobs": jobs,
        "newest_files": newest,
        "git": git_info,
        "problems": problems,
        "identified_restarts": [],
        "restarts_attempted": [],
    }
    for problem in extra_problems:
        add_problem(status, problem)

    identified_restarts = []
    for problem in status["problems"]:
        if problem.get("kind") not in {
            "job_disappeared_without_complete_result",
            "started_job_missing_complete_result",
        }:
            continue
        name = str(problem.get("job_name", ""))
        info = mapping.get(name) or {}
        identified_restarts.append(
            {
                "job_name": name,
                "result_json": info.get("result_json", ""),
                "campaign_command": identified_campaign_command(),
            }
        )
    status["identified_restarts"] = identified_restarts
    return status


def identified_campaign_command() -> str:
    return (
        "conda activate vllm024 && "
        "cd /home/shani.dayan/kv_cache_project && "
        "PYTHONPATH=$PWD python experiments/scripts/run_promptfix_and_cold_campaign.py "
        "--account proj-27w --exclude lambda2 --constraint gpu_mem:12GB "
        "--max-parallel-jobs 3 --push-results --with-temperature --with-branches"
    )


def campaign_argv(repo: Path) -> list[str]:
    python = sys.executable
    return [
        python,
        str(repo / "experiments/scripts/run_promptfix_and_cold_campaign.py"),
        "--account",
        "proj-27w",
        "--exclude",
        "lambda2",
        "--constraint",
        "gpu_mem:12GB",
        "--max-parallel-jobs",
        "3",
        "--push-results",
        "--with-temperature",
        "--with-branches",
    ]


def temperature_tag(temperature: float) -> str:
    return f"{temperature:.1f}".replace(".", "p")


def _threshold_num_tag(value: float) -> str:
    rounded = round(value, 2)
    if math.isclose(value, rounded, abs_tol=1e-9):
        return f"{rounded:.2f}".replace(".", "")
    return f"{value:g}".replace(".", "p")


def _format_threshold(value: float) -> str:
    rounded = round(value, 2)
    if math.isclose(value, rounded, abs_tol=1e-9):
        return f"{rounded:.2f}"
    return f"{value:g}"


def threshold_tag(start_threshold: float, stop_threshold: float) -> str:
    return (
        f"start{_threshold_num_tag(start_threshold)}"
        f"_stop{_threshold_num_tag(stop_threshold)}"
    )


def _is_default_thresholds(start_threshold: float, stop_threshold: float) -> bool:
    return math.isclose(
        start_threshold, FIXED_DEMOTION_START, abs_tol=1e-9
    ) and math.isclose(stop_threshold, FIXED_DEMOTION_STOP, abs_tol=1e-9)


def sweep_result_dir(
    repo: Path,
    *,
    model: str,
    temperature: float,
    warm_pool_blocks: int,
    cold_pool_blocks: int,
    max_sessions: int = DEFAULT_MAX_SESSIONS,
    start_threshold: float = FIXED_DEMOTION_START,
    stop_threshold: float = FIXED_DEMOTION_STOP,
    seed: int | None = None,
) -> Path:
    name = (
        f"queue_{MODEL_TAGS[model]}_temp{temperature_tag(temperature)}"
        f"_warm{warm_pool_blocks}_cold{cold_pool_blocks}"
    )
    if max_sessions != DEFAULT_MAX_SESSIONS:
        name += f"_s{max_sessions}"
    if not _is_default_thresholds(start_threshold, stop_threshold):
        name += f"_{threshold_tag(start_threshold, stop_threshold)}"
    if seed is not None:
        name += f"_seed{seed}"
    return repo / "experiments" / "results" / name


def sweep_result_json(
    result_dir: Path, *, branch: str, mode: str
) -> Path:
    safe_branch = "main" if branch == "main" else branch.replace("/", "_")
    return result_dir / f"{safe_branch}_{mode.replace('-', '_')}.json"


def srun_prefix(repo: Path, job_name: str) -> list[str]:
    return [
        "srun",
        "--partition=all",
        "--gres=gpu:1",
        "--time=24:00:00",
        "--mem=32G",
        "--cpus-per-task=2",
        f"--job-name={job_name}",
        f"--chdir={repo}",
        "--ntasks=1",
        "--export=ALL",
        "--account=proj-27w",
        "--exclude=lambda2",
        "--constraint=gpu_mem:12GB",
    ]


def replay_argv(
    repo: Path,
    *,
    model: str,
    mode: str,
    temperature: float,
    warm_pool_blocks: int,
    cold_pool_blocks: int,
    max_sessions: int,
    result_json: Path,
    start_threshold: float = FIXED_DEMOTION_START,
    stop_threshold: float = FIXED_DEMOTION_STOP,
    seed: int | None = None,
) -> list[str]:
    kv_mode, warm_dtype = MODE_REPLAY[mode]
    command = [
        sys.executable,
        str(repo / "experiments/scripts/run_gsm8k_multiturn_replay.py"),
        "--kv-mode",
        kv_mode,
        "--model",
        model,
        "--dataset",
        str(repo / FIXED_DATASET),
        "--total-kv-budget-bytes",
        str(FIXED_TOTAL_KV_BUDGET_BYTES),
        "--min-session-start-gap",
        "0",
        "--max-sessions",
        str(max_sessions),
        "--time-scale",
        "1.0",
        "--timeout",
        str(FIXED_TIMEOUT_SECONDS),
        "--temperature",
        f"{temperature:g}",
        "--cold-pool-blocks",
        str(cold_pool_blocks if kv_mode == "mixed" else 0),
        "--result-json",
        str(result_json),
    ]
    if seed is not None:
        command.extend(["--seed", str(seed)])
    if kv_mode == "mixed":
        command[4:4] = [
            "--warm-dtype",
            str(warm_dtype),
            "--warm-pool-blocks",
            str(warm_pool_blocks),
            "--demotion-start-utilization",
            _format_threshold(start_threshold),
            "--demotion-stop-utilization",
            _format_threshold(stop_threshold),
        ]
    return command


def branch_sweep_argv(
    repo: Path,
    *,
    model: str,
    modes: list[str],
    branches: list[str],
    warm_pool_blocks: int,
    cold_pool_blocks: int,
    max_sessions: int,
    result_dir: Path,
    temperature: float = 0.0,
    start_threshold: float = FIXED_DEMOTION_START,
    stop_threshold: float = FIXED_DEMOTION_STOP,
    seed: int | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(repo / "experiments/scripts/run_multiturn_branch_sweep.py"),
        "--branches",
        *branches,
        "--modes",
        *modes,
        "--model",
        model,
        "--warm-pool-blocks",
        str(warm_pool_blocks),
        "--cold-pool-blocks",
        str(cold_pool_blocks),
        "--demotion-start-utilization",
        _format_threshold(start_threshold),
        "--demotion-stop-utilization",
        _format_threshold(stop_threshold),
        "--max-sessions",
        str(max_sessions),
        "--result-dir",
        str(result_dir),
        "--overlay-prompt-fix",
        "--max-parallel-jobs",
        "3",
        "--account",
        "proj-27w",
        "--exclude",
        "lambda2",
        "--constraint",
        "gpu_mem:12GB",
        "--repo-root",
        str(repo),
    ]
    if temperature != 0.0:
        command.extend(["--temperature", f"{temperature:g}"])
    if seed is not None:
        command.extend(["--seed", str(seed)])
    if branches == ["main"]:
        command.append("--use-current-checkout")
    return command


def normalize_sweep_params(params: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    unknown = sorted(set(params) - set(ALLOWED_SWEEP_PARAMS))
    if unknown:
        return None, "unsupported params: " + ", ".join(unknown)
    merged = dict(DEFAULT_SWEEP_PARAMS)
    merged.update(params)
    model = merged.get("model")
    if model not in ALLOWED_MODELS:
        return None, "model must be one of: " + ", ".join(ALLOWED_MODELS)
    temperatures = merged.get("temperatures")
    if not isinstance(temperatures, list) or not temperatures:
        return None, "temperatures must be a non-empty list"
    cleaned_temps: list[float] = []
    for value in temperatures:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None, "temperatures must be numbers"
        number = float(value)
        if not math.isfinite(number) or number < 0.0 or number > 2.0:
            return None, "temperatures must be in [0.0, 2.0]"
        cleaned_temps.append(number)
    modes = merged.get("modes")
    if not isinstance(modes, list) or not modes:
        return None, "modes must be a non-empty list"
    if any(mode not in ALLOWED_MODES for mode in modes):
        return None, "modes must be a subset of: " + ", ".join(ALLOWED_MODES)
    warm_pools = merged.get("warm_pool_blocks")
    if not isinstance(warm_pools, list) or not warm_pools:
        return None, "warm_pool_blocks must be a non-empty list"
    if any(size not in ALLOWED_WARM_POOLS for size in warm_pools):
        return None, "warm_pool_blocks must be a subset of 512, 1024, 1536"
    branches = merged.get("branches")
    if not isinstance(branches, list) or not branches:
        return None, "branches must be a non-empty list"
    if any(branch not in ALLOWED_BRANCHES for branch in branches):
        return None, "branches must be a subset of the existing feature branches plus main"
    cold = merged.get("cold_pool_blocks")
    if cold not in ALLOWED_COLD_POOLS:
        return None, "cold_pool_blocks must be 0 or 1024"
    max_sessions = merged.get("max_sessions")
    if isinstance(max_sessions, bool) or not isinstance(max_sessions, int):
        return None, "max_sessions must be an integer"
    if max_sessions < 1 or max_sessions > MAX_SWEEP_SESSIONS:
        return None, f"max_sessions must be an integer from 1 to {MAX_SWEEP_SESSIONS}"
    allow_parallel = merged.get("allow_parallel")
    if not isinstance(allow_parallel, bool):
        return None, "allow_parallel must be a boolean"
    start_threshold = merged.get("start_threshold")
    stop_threshold = merged.get("stop_threshold")
    if not _is_finite_number(start_threshold):
        return None, "start_threshold must be a finite number"
    if not _is_finite_number(stop_threshold):
        return None, "stop_threshold must be a finite number"
    start_val = float(start_threshold)
    stop_val = float(stop_threshold)
    if start_val < MIN_DEMOTION_THRESHOLD or start_val > MAX_DEMOTION_THRESHOLD:
        return (
            None,
            f"start_threshold must be in [{MIN_DEMOTION_THRESHOLD:g}, {MAX_DEMOTION_THRESHOLD:g}]",
        )
    if stop_val < MIN_DEMOTION_THRESHOLD or stop_val > MAX_DEMOTION_THRESHOLD:
        return (
            None,
            f"stop_threshold must be in [{MIN_DEMOTION_THRESHOLD:g}, {MAX_DEMOTION_THRESHOLD:g}]",
        )
    if start_val <= stop_val:
        return None, "start_threshold must be greater than stop_threshold"
    seed = merged.get("seed")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            return None, "seed must be an integer"
        if seed < 0 or seed > MAX_SEED_VALUE:
            return None, f"seed must be an integer in [0, {MAX_SEED_VALUE}]"
    if cold == 1024 and not any(mode.startswith("mixed-") for mode in modes):
        return None, "cold_pool_blocks 1024 requires a mixed mode"
    return {
        "model": model,
        "temperatures": cleaned_temps,
        "modes": list(modes),
        "warm_pool_blocks": [int(size) for size in warm_pools],
        "branches": list(branches),
        "cold_pool_blocks": int(cold),
        "max_sessions": int(max_sessions),
        "allow_parallel": bool(allow_parallel),
        "start_threshold": start_val,
        "stop_threshold": stop_val,
        "seed": int(seed) if seed is not None else None,
    }, ""


def _sweep_job_suffix(params: dict[str, Any]) -> str:
    parts: list[str] = []
    if params["max_sessions"] != DEFAULT_MAX_SESSIONS:
        parts.append(f"s{params['max_sessions']}")
    if not _is_default_thresholds(params["start_threshold"], params["stop_threshold"]):
        parts.append(threshold_tag(params["start_threshold"], params["stop_threshold"]))
    if params.get("seed") is not None:
        parts.append(f"sd{params['seed']}")
    return ("-" + "-".join(parts)) if parts else ""


def build_sweep_jobs(repo: Path, params: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    feature_branches = [branch for branch in params["branches"] if branch != "main"]
    include_main = "main" in params["branches"]
    suffix = _sweep_job_suffix(params)
    for temperature in params["temperatures"]:
        for warm in params["warm_pool_blocks"]:
            result_dir = sweep_result_dir(
                repo,
                model=params["model"],
                temperature=temperature,
                warm_pool_blocks=warm,
                cold_pool_blocks=params["cold_pool_blocks"],
                max_sessions=params["max_sessions"],
                start_threshold=params["start_threshold"],
                stop_threshold=params["stop_threshold"],
                seed=params.get("seed"),
            )
            if include_main:
                for mode in params["modes"]:
                    result_json = sweep_result_json(
                        result_dir, branch="main", mode=mode
                    )
                    job_name = (
                        f"q-{MODEL_TAGS[params['model']]}-{mode}-"
                        f"t{temperature_tag(temperature)}-w{warm}{suffix}"
                    )
                    argv = srun_prefix(repo, job_name) + replay_argv(
                        repo,
                        model=params["model"],
                        mode=mode,
                        temperature=temperature,
                        warm_pool_blocks=warm,
                        cold_pool_blocks=params["cold_pool_blocks"],
                        max_sessions=params["max_sessions"],
                        result_json=result_json,
                        start_threshold=params["start_threshold"],
                        stop_threshold=params["stop_threshold"],
                        seed=params.get("seed"),
                    )
                    jobs.append(
                        {
                            "job_name": job_name,
                            "result_json": str(result_json),
                            "result_dir": str(result_dir),
                            "argv": argv,
                            "command_line": " ".join(shlex.quote(part) for part in argv),
                            "skip_existing": result_is_complete(result_json),
                        }
                    )
            if feature_branches:
                argv = branch_sweep_argv(
                    repo,
                    model=params["model"],
                    modes=params["modes"],
                    branches=feature_branches,
                    warm_pool_blocks=warm,
                    cold_pool_blocks=params["cold_pool_blocks"],
                    max_sessions=params["max_sessions"],
                    result_dir=result_dir,
                    temperature=temperature,
                    start_threshold=params["start_threshold"],
                    stop_threshold=params["stop_threshold"],
                    seed=params.get("seed"),
                )
                jobs.append(
                    {
                        "job_name": (
                            f"q-sweep-{MODEL_TAGS[params['model']]}-"
                            f"t{temperature_tag(temperature)}-w{warm}{suffix}"
                        ),
                        "result_json": "",
                        "result_dir": str(result_dir),
                        "argv": argv,
                        "command_line": " ".join(shlex.quote(part) for part in argv),
                        "skip_existing": False,
                    }
                )
    return jobs


def template_definitions(repo: Path) -> dict[str, dict[str, Any]]:
    campaign = campaign_argv(repo)
    return {
        "run_sweep": {
            "name": "run_sweep",
            "launches_campaign": True,
            "description": (
                "Launch a parameterized GSM8K sweep from validated allowlisted "
                "params. Main-branch jobs call the replay directly so "
                "temperature can vary. Feature-branch jobs use the branch "
                "sweep, which accepts the same temperature range [0.0, 2.0]."
            ),
            "argv": [],
            "command_line": "run_sweep: constructed from validated params",
            "allowed_params": list(ALLOWED_SWEEP_PARAMS),
        },
        "rerun_last": {
            "name": "rerun_last",
            "launches_campaign": True,
            "description": (
                "Relaunch the most recent campaign command. Finished result "
                "JSON is skipped."
            ),
            "argv": campaign,
            "command_line": identified_campaign_command(),
            "allowed_params": ["allow_parallel"],
        },
        "status_only": {
            "name": "status_only",
            "launches_campaign": False,
            "description": "Refresh watchdog_status.json and do not launch a campaign.",
            "argv": [],
            "command_line": "status_only: refresh watchdog_status.json",
            "allowed_params": [],
        },
    }


def load_queue(path: Path) -> dict[str, Any]:
    queue, _error = load_queue_checked(path)
    return queue


def load_queue_checked(path: Path) -> tuple[dict[str, Any], str | None]:
    if not path.is_file():
        return {"commands": []}, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"commands": []}, f"could not read command queue {path}: {exc}"
    if not isinstance(raw, dict):
        return {"commands": []}, f"command queue {path} is not a JSON object"
    commands = raw.get("commands")
    if not isinstance(commands, list):
        return {"commands": []}, f"command queue {path} has non-list 'commands'"
    return {"commands": commands}, None


def write_queue(path: Path, queue: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(queue, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_executed_ids(
    queue: dict[str, Any], previous_status: dict[str, Any] | None
) -> set[str]:
    ids: set[str] = set()
    if previous_status:
        for item in previous_status.get("executed_command_ids") or []:
            ids.add(str(item))
        for item in previous_status.get("command_history") or []:
            if isinstance(item, dict) and item.get("id"):
                ids.add(str(item["id"]))
    for command in queue.get("commands") or []:
        if not isinstance(command, dict):
            continue
        if command.get("status") in {"running", "done", "failed"} and command.get("id"):
            ids.add(str(command["id"]))
    return ids


def campaign_jobs_running(jobs: list[dict[str, str]]) -> bool:
    return any(job.get("state") in {"RUNNING", "PENDING", "R", "PD"} for job in jobs)


def last_campaign_launch_time(previous_status: dict[str, Any] | None) -> datetime | None:
    if not previous_status:
        return None
    stamp = previous_status.get("last_campaign_launch_at")
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(str(stamp))
    except ValueError:
        return None


def validate_command(
    command: dict[str, Any],
    *,
    templates: dict[str, dict[str, Any]],
    executed_ids: set[str],
    jobs: list[dict[str, str]],
    previous_status: dict[str, Any] | None,
    repo: Path,
    squeue_ok: bool = True,
) -> dict[str, Any]:
    command_id = str(command.get("id") or "")
    template_name = str(command.get("template") or "")
    params = command.get("params") if isinstance(command.get("params"), dict) else {}
    decision = {
        "id": command_id,
        "template": template_name,
        "params": params,
        "requested_at": command.get("requested_at"),
        "status": command.get("status"),
        "allowed": False,
        "deferred": False,
        "reason": "",
        "command_line": "",
        "command_lines": [],
        "result_dirs": [],
        "launches_campaign": False,
        "validated_params": {},
    }
    if not command_id:
        decision["reason"] = "missing command id"
        return decision
    if command_id in executed_ids or command.get("status") in {"running", "done", "failed"}:
        decision["reason"] = "command id already executed or not pending"
        return decision
    if command.get("status") != "pending":
        decision["reason"] = f"status is {command.get('status')!r}, not pending"
        return decision
    if template_name not in templates:
        decision["reason"] = f"template {template_name!r} is not in the allowlist"
        return decision
    template = templates[template_name]
    unknown = sorted(set(params) - set(template["allowed_params"]))
    if unknown:
        decision["reason"] = "unsupported params: " + ", ".join(unknown)
        return decision
    decision["launches_campaign"] = bool(template["launches_campaign"])
    allow_parallel = bool(params.get("allow_parallel"))
    if template_name == "run_sweep":
        validated, error = normalize_sweep_params(params)
        if validated is None:
            decision["reason"] = error
            return decision
        jobs_to_run = build_sweep_jobs(repo, validated)
        decision["validated_params"] = validated
        decision["command_lines"] = [
            job["command_line"] for job in jobs_to_run if not job["skip_existing"]
        ]
        decision["skipped_existing"] = [
            job["result_json"] for job in jobs_to_run if job["skip_existing"]
        ]
        decision["result_dirs"] = sorted({job["result_dir"] for job in jobs_to_run})
        decision["command_line"] = " | ".join(decision["command_lines"])
        allow_parallel = validated["allow_parallel"]
        decision["params"] = validated
    else:
        decision["command_line"] = template["command_line"]
        decision["command_lines"] = [template["command_line"]] if template["command_line"] else []
    if template["launches_campaign"] and not squeue_ok and not allow_parallel:
        decision["deferred"] = True
        decision["reason"] = "cannot verify Slurm queue (squeue failed); delaying launch"
        return decision
    if template["launches_campaign"] and campaign_jobs_running(jobs) and not allow_parallel:
        decision["deferred"] = True
        decision["reason"] = (
            "campaign jobs are still running; set allow_parallel: true to override"
        )
        return decision
    last_launch = last_campaign_launch_time(previous_status)
    if template["launches_campaign"] and last_launch is not None:
        age = (utc_now() - last_launch.astimezone(timezone.utc)).total_seconds()
        if age < CAMPAIGN_LAUNCH_COOLDOWN_SECONDS:
            decision["deferred"] = True
            decision["reason"] = "campaign launch cooldown: at most one launch per hour"
            return decision
    decision["allowed"] = True
    decision["reason"] = "allowlisted and ready"
    return decision


def expected_sweep_results(
    repo: Path, params: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return every planned result JSON and matching Slurm job name(s) for a sweep."""
    suffix = _sweep_job_suffix(params)
    expected: list[dict[str, Any]] = []
    for temperature in params["temperatures"]:
        for warm in params["warm_pool_blocks"]:
            result_dir = sweep_result_dir(
                repo,
                model=params["model"],
                temperature=temperature,
                warm_pool_blocks=warm,
                cold_pool_blocks=params["cold_pool_blocks"],
                max_sessions=params["max_sessions"],
                start_threshold=params["start_threshold"],
                stop_threshold=params["stop_threshold"],
                seed=params.get("seed"),
            )
            legacy_dir: Path | None = None
            if params["max_sessions"] != DEFAULT_MAX_SESSIONS:
                legacy_dir = sweep_result_dir(
                    repo,
                    model=params["model"],
                    temperature=temperature,
                    warm_pool_blocks=warm,
                    cold_pool_blocks=params["cold_pool_blocks"],
                    max_sessions=DEFAULT_MAX_SESSIONS,
                    start_threshold=params["start_threshold"],
                    stop_threshold=params["stop_threshold"],
                    seed=params.get("seed"),
                )
            for branch in params["branches"]:
                for mode in params["modes"]:
                    result_json = sweep_result_json(
                        result_dir, branch=branch, mode=mode
                    )
                    legacy_json = (
                        sweep_result_json(legacy_dir, branch=branch, mode=mode)
                        if legacy_dir is not None
                        else None
                    )
                    if branch == "main":
                        base_job = (
                            f"q-{MODEL_TAGS[params['model']]}-{mode}-"
                            f"t{temperature_tag(temperature)}-w{warm}"
                        )
                        job_names = [f"{base_job}{suffix}"]
                        if suffix:
                            job_names.append(base_job)
                    else:
                        safe = branch.replace("/", "_")
                        job_names = [
                            f"gsm8k-branch-sweep-{safe}-{mode}",
                            f"q-sweep-{MODEL_TAGS[params['model']]}-"
                            f"t{temperature_tag(temperature)}-w{warm}{suffix}",
                        ]
                    expected.append(
                        {
                            "branch": branch,
                            "mode": mode,
                            "temperature": temperature,
                            "warm_pool_blocks": warm,
                            "max_sessions": params["max_sessions"],
                            "result_dir": result_dir,
                            "legacy_dir": legacy_dir,
                            "result_json": result_json,
                            "legacy_json": legacy_json,
                            "job_names": job_names,
                            "label": (
                                f"{branch}/{mode}@t{temperature:g}"
                                f"-w{warm}"
                            ),
                        }
                    )
    return expected


def _resolve_complete_result(entry: dict[str, Any]) -> Path | None:
    """Return the complete, publishable result path for an expected run, if present."""
    canonical: Path = entry["result_json"]
    if is_publishable_result_json(canonical):
        return canonical
    legacy: Path | None = entry.get("legacy_json")
    if legacy is not None and is_publishable_result_json(legacy):
        payload = load_json(legacy)
        if payload and payload.get("selected_sessions") == entry["max_sessions"]:
            return legacy
    return None


def published_result_paths(
    repo: Path,
    paths: Sequence[Path],
    *,
    branch: str | None = None,
) -> set[Path]:
    """Return the subset of paths cleanly published in git (and on origin/<branch> if present)."""
    repo_resolved = repo.resolve()
    rel_to_path: dict[str, Path] = {}
    for path in paths:
        if not path.is_file():
            continue
        try:
            resolved = path.resolve()
            rel = str(resolved.relative_to(repo_resolved))
        except (OSError, ValueError):
            continue
        rel_to_path[rel] = resolved
    if not rel_to_path:
        return set()

    rels = sorted(rel_to_path)
    target_branch = branch or current_branch(repo)
    remote_ref = f"origin/{target_branch}"
    has_remote = (
        run_command(
            [GIT_BIN, "rev-parse", "--verify", remote_ref],
            cwd=repo,
            check=False,
        ).returncode
        == 0
    )

    if has_remote:
        listed = run_command(
            [GIT_BIN, "ls-tree", "-r", "--name-only", remote_ref, "--", *rels],
            cwd=repo,
            check=False,
        )
        if listed.returncode != 0:
            return set()
        remote_rels = {
            line.strip() for line in listed.stdout.splitlines() if line.strip()
        }
        if not remote_rels:
            return set()
        diffed = run_command(
            [GIT_BIN, "diff", "--name-only", remote_ref, "--", *sorted(remote_rels)],
            cwd=repo,
            check=False,
        )
        if diffed.returncode != 0:
            return set()
        dirty_rels = {
            line.strip() for line in diffed.stdout.splitlines() if line.strip()
        }
        return {rel_to_path[rel] for rel in remote_rels if rel not in dirty_rels}

    tracked = run_command(
        [GIT_BIN, "ls-files", "--", *rels],
        cwd=repo,
        check=False,
    )
    if tracked.returncode != 0:
        return set()
    tracked_rels = {
        line.strip() for line in tracked.stdout.splitlines() if line.strip()
    }
    if not tracked_rels:
        return set()
    status_res = run_command(
        [GIT_BIN, "status", "--porcelain", "-z", "--", *sorted(tracked_rels)],
        cwd=repo,
        check=False,
    )
    if status_res.returncode != 0:
        return set()
    dirty_rels = {
        entry[3:] for entry in status_res.stdout.split("\0") if len(entry) >= 4
    }
    return {rel_to_path[rel] for rel in tracked_rels if rel not in dirty_rels}


def active_local_sweep_dirs(result_dirs: Sequence[Path]) -> set[Path]:
    """Return any result_dir currently referenced by an active local srun/sweep process."""
    targets = []
    for directory in result_dirs:
        try:
            targets.append(directory.resolve())
        except OSError:
            continue
    if not targets:
        return set()
    try:
        completed = subprocess.run(
            ["ps", "-eo", "args="],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError:
        return set()
    if completed.returncode != 0:
        return set()
    active: set[Path] = set()
    for line in completed.stdout.splitlines():
        if (
            "run_multiturn_branch_sweep.py" not in line
            and "run_gsm8k_multiturn_replay.py" not in line
            and "srun " not in line
        ):
            continue
        for target in targets:
            if str(target) in line:
                active.add(target)
    return active


def _job_name_matches(live_name: str, expected_name: str) -> bool:
    if not live_name or not expected_name:
        return False
    if live_name == expected_name:
        return True
    # Slurm sometimes truncates long job names in listings.
    if len(live_name) >= 16 and expected_name.startswith(live_name):
        return True
    if len(expected_name) >= 16 and live_name.startswith(expected_name):
        return True
    return False


def _command_has_active_jobs(
    *,
    jobs: Sequence[dict[str, str]],
    expected: Sequence[dict[str, Any]],
    active_local_dirs: set[Path],
) -> bool:
    active_states = {"RUNNING", "PENDING", "R", "PD", "COMPLETING", "CG", "CONFIGURING", "CF"}
    live_names = [
        str(job.get("name") or "")
        for job in jobs
        if str(job.get("state") or "") in active_states
    ]
    for entry in expected:
        for expected_name in entry["job_names"]:
            if any(_job_name_matches(live, expected_name) for live in live_names):
                return True
        for candidate_dir in (entry["result_dir"], entry.get("legacy_dir")):
            if candidate_dir is not None:
                try:
                    if candidate_dir.resolve() in active_local_dirs:
                        return True
                except OSError:
                    continue
    return False


def _within_completion_grace(command: dict[str, Any], now: datetime) -> bool:
    started_raw = command.get("started_at")
    if not started_raw:
        return False
    try:
        started = datetime.fromisoformat(str(started_raw))
    except ValueError:
        return False
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    age = (now.astimezone(timezone.utc) - started.astimezone(timezone.utc)).total_seconds()
    return 0 <= age < COMPLETION_GRACE_SECONDS


def _update_history_entry(
    history: list[dict[str, Any]],
    *,
    command: dict[str, Any],
    finished_at: str,
    outcome_status: str,
    reason: str,
) -> None:
    command_id = str(command.get("id") or "")
    for record in reversed(history):
        if isinstance(record, dict) and str(record.get("id") or "") == command_id:
            record["finished_at"] = finished_at
            record["outcome"] = outcome_status
            record["reason"] = reason
            return
    history.append(
        {
            "id": command_id,
            "template": command.get("template"),
            "command_line": "",
            "started_at": command.get("started_at"),
            "finished_at": finished_at,
            "outcome": outcome_status,
            "reason": reason,
        }
    )


def reconcile_running_commands(
    repo: Path,
    queue: dict[str, Any],
    *,
    jobs: Sequence[dict[str, str]],
    squeue_ok: bool,
    history: list[dict[str, Any]],
    require_published: bool = True,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Transition finished ``running`` commands to ``done`` or ``failed``."""
    transitions: list[dict[str, Any]] = []
    if not squeue_ok:
        return transitions

    moment = now or utc_now()
    now_iso = isoformat(moment)

    running_commands = [
        cmd
        for cmd in (queue.get("commands") or [])
        if isinstance(cmd, dict) and cmd.get("status") == "running"
    ]
    if not running_commands:
        return transitions

    expected_by_id: dict[str, list[dict[str, Any]]] = {}
    all_dirs: list[Path] = []
    all_complete_paths: list[Path] = []
    resolved_by_id: dict[str, list[tuple[dict[str, Any], Path | None]]] = {}

    for cmd in running_commands:
        cid = str(cmd.get("id") or "")
        if cmd.get("template") != "run_sweep":
            continue
        params = cmd.get("params") if isinstance(cmd.get("params"), dict) else {}
        validated, _err = normalize_sweep_params(params)
        if validated is None:
            continue
        expected = expected_sweep_results(repo, validated)
        expected_by_id[cid] = expected
        resolved_entries: list[tuple[dict[str, Any], Path | None]] = []
        for entry in expected:
            all_dirs.append(entry["result_dir"])
            if entry.get("legacy_dir") is not None:
                all_dirs.append(entry["legacy_dir"])
            found = _resolve_complete_result(entry)
            resolved_entries.append((entry, found))
            if found is not None:
                all_complete_paths.append(found)
        resolved_by_id[cid] = resolved_entries

    active_local = active_local_sweep_dirs(all_dirs)
    published_set: set[Path] = (
        published_result_paths(repo, all_complete_paths)
        if require_published and all_complete_paths
        else {p.resolve() for p in all_complete_paths}
    )

    for cmd in running_commands:
        cid = str(cmd.get("id") or "")
        template = cmd.get("template")
        if template == "run_sweep":
            if cid not in expected_by_id:
                if _within_completion_grace(cmd, moment):
                    continue
                reason = "invalid sweep parameters on running command"
                cmd["status"] = "failed"
                cmd["finished_at"] = now_iso
                cmd["outcome"] = reason
                _update_history_entry(
                    history,
                    command=cmd,
                    finished_at=now_iso,
                    outcome_status="failed",
                    reason=reason,
                )
                transitions.append({"id": cid, "status": "failed", "outcome": reason})
                continue

            expected = expected_by_id[cid]
            resolved_entries = resolved_by_id[cid]
            total = len(expected)
            if _command_has_active_jobs(
                jobs=jobs, expected=expected, active_local_dirs=active_local
            ):
                continue

            complete_paths = [found for _e, found in resolved_entries if found is not None]
            published_paths = [
                found for found in complete_paths if found.resolve() in published_set
            ]
            missing_labels = [
                entry["label"] for entry, found in resolved_entries if found is None
            ]

            if total > 0 and len(published_paths) == total:
                reason = (
                    f"completed {total}/{total} runs; all results published"
                    if require_published
                    else f"completed {total}/{total} runs"
                )
                cmd["status"] = "done"
                cmd["finished_at"] = now_iso
                cmd["outcome"] = reason
                _update_history_entry(
                    history,
                    command=cmd,
                    finished_at=now_iso,
                    outcome_status="done",
                    reason=reason,
                )
                transitions.append({"id": cid, "status": "done", "outcome": reason})
            elif total > 0 and len(complete_paths) == total:
                cmd["outcome"] = (
                    f"awaiting publish ({len(published_paths)}/{total} published)"
                )
            else:
                if _within_completion_grace(cmd, moment):
                    continue
                preview = ", ".join(missing_labels[:6])
                if len(missing_labels) > 6:
                    preview += ", ..."
                reason = (
                    f"finished with missing results "
                    f"({len(published_paths)}/{total} published, "
                    f"{len(missing_labels)} missing: {preview})"
                )
                cmd["status"] = "failed"
                cmd["finished_at"] = now_iso
                cmd["outcome"] = reason
                _update_history_entry(
                    history,
                    command=cmd,
                    finished_at=now_iso,
                    outcome_status="failed",
                    reason=reason,
                )
                transitions.append({"id": cid, "status": "failed", "outcome": reason})
        else:
            if campaign_jobs_running(list(jobs)) or _within_completion_grace(cmd, moment):
                continue
            reason = "completed (no active campaign jobs remain)"
            cmd["status"] = "done"
            cmd["finished_at"] = now_iso
            cmd["outcome"] = reason
            _update_history_entry(
                history,
                command=cmd,
                finished_at=now_iso,
                outcome_status="done",
                reason=reason,
            )
            transitions.append({"id": cid, "status": "done", "outcome": reason})

    return transitions


def process_command_queue(
    args: argparse.Namespace,
    repo: Path,
    status: dict[str, Any],
    previous_status: dict[str, Any] | None,
) -> dict[str, Any]:
    queue_path = repo / args.queue_path
    templates = template_definitions(repo)
    queue, queue_error = load_queue_checked(queue_path)
    if queue_error is not None:
        LOGGER.error("%s", queue_error)
        add_problem(status, {"kind": "queue_read_error", "error": queue_error})
    jobs = status.get("jobs") or []
    squeue_ok = bool(status.get("squeue_ok", True))
    history = list((previous_status or {}).get("command_history") or [])

    if queue_error is None and not args.dry_run_commands:
        transitions = reconcile_running_commands(
            repo,
            queue,
            jobs=jobs,
            squeue_ok=squeue_ok,
            history=history,
            require_published=bool(args.push),
        )
        for transition in transitions:
            LOGGER.info(
                "command %s transitioned to %s: %s",
                transition["id"],
                transition["status"],
                transition["outcome"],
            )

    executed_ids = load_executed_ids(queue, previous_status)
    decisions: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_command: dict[str, Any] | None = None

    for command in queue["commands"]:
        if not isinstance(command, dict):
            decisions.append(
                {
                    "id": "",
                    "allowed": False,
                    "deferred": False,
                    "reason": "command entry is not an object",
                }
            )
            continue
        decision = validate_command(
            command,
            templates=templates,
            executed_ids=executed_ids,
            jobs=jobs,
            previous_status=previous_status,
            repo=repo,
            squeue_ok=squeue_ok,
        )
        decisions.append(decision)
        if selected is None and command.get("status") == "pending":
            selected = decision
            selected_command = command

    action = {
        "mode": "disabled",
        "would_execute": None,
        "executed": None,
        "rejected": [],
    }
    if selected is not None:
        action["would_execute"] = selected
        if not selected.get("allowed"):
            action["rejected"].append(selected)
            if (
                selected_command is not None
                and not args.dry_run_commands
                and not selected.get("deferred")
            ):
                selected_command["status"] = "failed"
                selected_command["finished_at"] = isoformat(utc_now())
                selected_command["outcome"] = selected.get("reason")
                executed_ids.add(str(selected_command.get("id")))
                history.append(
                    {
                        "id": selected_command.get("id"),
                        "template": selected_command.get("template"),
                        "command_line": selected.get("command_line"),
                        "started_at": isoformat(utc_now()),
                        "finished_at": selected_command["finished_at"],
                        "outcome": "failed",
                        "reason": selected.get("reason"),
                    }
                )

    execute_enabled = bool(args.enable_commands) and not args.dry_run and not args.dry_run_commands
    if args.dry_run_commands:
        action["mode"] = "dry-run-commands"
        pending = [
            decision
            for decision in decisions
            if decision.get("status") == "pending" or decision.get("id")
        ]
        action["would_execute"] = pending
        if not pending:
            LOGGER.info("dry-run-commands: no pending command")
        for decision in pending:
            if decision.get("command_lines"):
                LOGGER.info(
                    "dry-run-commands: %s (%s) constructed %s command(s)",
                    decision.get("id"),
                    decision.get("template"),
                    len(decision.get("command_lines") or []),
                )
                for line in decision.get("command_lines") or []:
                    LOGGER.info("dry-run-commands: %s", line)
            if decision.get("allowed"):
                LOGGER.info(
                    "dry-run-commands: would execute %s",
                    decision.get("id"),
                )
            else:
                LOGGER.info(
                    "dry-run-commands: would reject %s: %s",
                    decision.get("id"),
                    decision.get("reason"),
                )
    elif execute_enabled and selected and selected.get("allowed") and selected_command is not None:
        action["mode"] = "execute"
        started = isoformat(utc_now())
        selected_command["status"] = "running"
        selected_command["started_at"] = started
        reason = "completed"
        failed_exec = False
        already_complete = False
        if selected.get("template") == "status_only":
            reason = "status refreshed"
        else:
            try:
                argv_list = []
                if selected.get("template") == "run_sweep":
                    validated = selected.get("validated_params") or {}
                    argv_list = [
                        job["argv"]
                        for job in build_sweep_jobs(repo, validated)
                        if not job["skip_existing"]
                    ]
                else:
                    argv_list = [templates[str(selected["template"])]["argv"]]
                if not argv_list and selected.get("template") == "run_sweep":
                    already_complete = True
                    reason = "all planned runs already complete"
                else:
                    log_path = repo / "experiments/results/watchdog_campaign.nohup.log"
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as handle:
                        for argv in argv_list:
                            subprocess.Popen(
                                argv,
                                cwd=str(repo),
                                stdout=handle,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                            )
                    reason = "campaign launched"
                    status["last_campaign_launch_at"] = started
            except Exception as exc:
                LOGGER.exception("command execution failed for %s", selected.get("id"))
                failed_exec = True
                reason = f"execution error: {exc}"
                add_problem(
                    status,
                    {
                        "kind": "command_execution_error",
                        "command_id": str(selected.get("id") or ""),
                        "error": str(exc),
                    },
                )
        if failed_exec:
            selected_command["status"] = "failed"
        elif selected.get("template") == "status_only" or already_complete:
            selected_command["status"] = "done"
        else:
            selected_command["status"] = "running"
        selected_command["outcome"] = reason
        if selected_command["status"] in {"done", "failed"}:
            selected_command["finished_at"] = isoformat(utc_now())
        executed_ids.add(str(selected_command.get("id")))
        record = {
            "id": selected_command.get("id"),
            "template": selected_command.get("template"),
            "command_line": selected.get("command_line"),
            "started_at": started,
            "finished_at": selected_command.get("finished_at"),
            "outcome": selected_command["status"],
            "reason": reason,
        }
        history.append(record)
        action["executed"] = record
    elif not args.enable_commands:
        action["mode"] = "disabled"
        if selected:
            LOGGER.info(
                "command execution is disabled; pending %s was not launched",
                selected.get("id"),
            )

    if not args.dry_run_commands and not args.dry_run and queue_error is None:
        try:
            write_queue(queue_path, queue)
        except Exception as exc:
            LOGGER.exception("failed to write command queue %s", queue_path)
            add_problem(status, {"kind": "queue_write_error", "error": str(exc)})

    status["command_templates"] = {
        name: {
            "launches_campaign": spec["launches_campaign"],
            "command_line": spec["command_line"],
            "allowed_params": spec["allowed_params"],
            "description": spec["description"],
        }
        for name, spec in templates.items()
    }
    status["command_queue"] = queue
    status["command_decisions"] = decisions
    status["command_action"] = action
    status["executed_command_ids"] = sorted(executed_ids)
    status["command_history"] = history
    status["command_execution_enabled"] = execute_enabled
    return status


def write_status(path: Path, status: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def build_heartbeat(
    args: argparse.Namespace,
    *,
    last_cycle_timestamp: str | None = None,
    last_cycle_ok: bool = True,
    last_error: str | None = None,
) -> dict[str, Any]:
    now = isoformat(utc_now())
    return {
        "timestamp": now,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "interval_seconds": int(getattr(args, "interval_seconds", DEFAULT_INTERVAL_SECONDS)),
        "heartbeat_seconds": int(getattr(args, "heartbeat_seconds", DEFAULT_HEARTBEAT_SECONDS)),
        "last_cycle_timestamp": last_cycle_timestamp or now,
        "last_cycle_ok": bool(last_cycle_ok),
        "last_error": last_error,
    }


def write_heartbeat(path: Path, heartbeat: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(heartbeat, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _noninteractive_git_env() -> dict[str, str]:
    env = dict(os.environ)
    env["GIT_EDITOR"] = "true"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def current_branch(repo: Path) -> str:
    res = run_command([GIT_BIN, "branch", "--show-current"], cwd=repo, check=False)
    branch = res.stdout.strip() if res.returncode == 0 else ""
    return branch or "main"


def git_dir_path(repo: Path) -> Path:
    res = run_command([GIT_BIN, "rev-parse", "--git-dir"], cwd=repo)
    raw = Path(res.stdout.strip())
    return raw if raw.is_absolute() else (repo / raw)


def rebase_in_progress(repo: Path) -> bool:
    git_dir = git_dir_path(repo)
    return (git_dir / "rebase-merge").exists() or (git_dir / "rebase-apply").exists()


def conflicted_files(repo: Path) -> list[str]:
    res = run_command(
        [GIT_BIN, "diff", "--name-only", "--diff-filter=U"],
        cwd=repo,
        check=False,
    )
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def ahead_behind_counts(repo: Path, remote_ref: str) -> tuple[int, int]:
    res = run_command(
        [GIT_BIN, "rev-list", "--left-right", "--count", f"{remote_ref}...HEAD"],
        cwd=repo,
        check=False,
    )
    if res.returncode != 0:
        return 0, 0
    parts = res.stdout.split()
    if len(parts) != 2:
        return 0, 0
    behind, ahead = int(parts[0]), int(parts[1])
    return ahead, behind


def _to_repo_relative(repo: Path, path: Path | None) -> str | None:
    if path is None:
        return None
    full = path if path.is_absolute() else (repo / path)
    return str(full.resolve().relative_to(repo.resolve()))


def _tracked_dirty_files(repo: Path) -> list[str]:
    res = run_command(
        [GIT_BIN, "status", "--porcelain", "--untracked-files=no"],
        cwd=repo,
        check=False,
    )
    dirty: list[str] = []
    for line in res.stdout.splitlines():
        if len(line) >= 4:
            dirty.append(line[3:].strip())
    return dirty


def fetch_and_rebase_onto_origin(
    repo: Path,
    *,
    branch: str | None = None,
    status_path: Path | None = None,
    queue_path: Path | None = None,
    heartbeat_path: Path | None = None,
    allow_restore_paths: Sequence[Path] = (),
) -> None:
    """Fetch origin and rebase onto origin/<branch>, auto-resolving watchdog files.

    During ``git rebase origin/<branch>``, ``--ours`` is the upstream remote
    (``origin/<branch>``) and ``--theirs`` is the local commit being replayed:
    - ``command_queue.json``: remote wins (``--ours``)
    - ``watchdog_status.json`` and ``watchdog_heartbeat.json``: local wins (``--theirs``)
    Any conflict outside those files aborts the rebase cleanly and raises.
    """
    env = _noninteractive_git_env()
    if rebase_in_progress(repo):
        LOGGER.warning("found leftover git rebase in progress; aborting before sync")
        run_command([GIT_BIN, "rebase", "--abort"], cwd=repo, check=False, env=env)

    target_branch = branch or current_branch(repo)
    remote_ref = f"origin/{target_branch}"
    fetch = run_command([GIT_BIN, "fetch", "origin"], cwd=repo, check=False, env=env)
    if fetch.returncode != 0:
        detail = (fetch.stderr or fetch.stdout).strip()
        raise RuntimeError(f"git fetch origin failed: {detail}")

    ref_check = run_command(
        [GIT_BIN, "rev-parse", "--verify", remote_ref], cwd=repo, check=False
    )
    if ref_check.returncode != 0:
        return

    _ahead, behind = ahead_behind_counts(repo, remote_ref)
    if behind == 0:
        return

    restorable = {
        rel
        for rel in (_to_repo_relative(repo, p) for p in allow_restore_paths)
        if rel is not None
    }
    if restorable:
        dirty = _tracked_dirty_files(repo)
        if dirty and all(path in restorable for path in dirty):
            run_command([GIT_BIN, "checkout", "--", *dirty], cwd=repo, check=False)

    status_rel = _to_repo_relative(repo, status_path or STATUS_RELATIVE)
    queue_rel = _to_repo_relative(repo, queue_path or QUEUE_RELATIVE)
    heartbeat_rel = _to_repo_relative(repo, heartbeat_path or HEARTBEAT_RELATIVE)
    remote_wins = {p for p in (queue_rel,) if p}
    local_wins = {p for p in (status_rel, heartbeat_rel) if p}
    auto_resolvable = remote_wins | local_wins

    rebase = run_command(
        [GIT_BIN, "rebase", remote_ref], cwd=repo, check=False, env=env
    )
    if rebase.returncode == 0 and not rebase_in_progress(repo):
        LOGGER.info("rebased cleanly onto %s", remote_ref)
        return

    if not rebase_in_progress(repo):
        detail = (rebase.stderr or rebase.stdout).strip()
        raise RuntimeError(f"git rebase {remote_ref} failed: {detail}")

    for _step in range(MAX_REBASE_CONFLICT_STEPS):
        conflicted = conflicted_files(repo)
        disallowed = [path for path in conflicted if path not in auto_resolvable]
        if disallowed:
            run_command([GIT_BIN, "rebase", "--abort"], cwd=repo, check=False, env=env)
            raise RuntimeError(
                "rebase conflict in non-watchdog files (aborted): "
                + ", ".join(disallowed)
            )
        for path in conflicted:
            if path in remote_wins:
                LOGGER.info("resolving rebase conflict on %s (remote wins)", path)
                res = run_command(
                    [GIT_BIN, "checkout", "--ours", "--", path],
                    cwd=repo,
                    check=False,
                    env=env,
                )
                if res.returncode != 0:
                    run_command(
                        [GIT_BIN, "rm", "-f", "--", path],
                        cwd=repo,
                        check=False,
                        env=env,
                    )
            else:
                LOGGER.info("resolving rebase conflict on %s (local wins)", path)
                res = run_command(
                    [GIT_BIN, "checkout", "--theirs", "--", path],
                    cwd=repo,
                    check=False,
                    env=env,
                )
                if res.returncode != 0:
                    run_command(
                        [GIT_BIN, "rm", "-f", "--", path],
                        cwd=repo,
                        check=False,
                        env=env,
                    )
        if conflicted:
            run_command(
                [GIT_BIN, "add", "--", *conflicted], cwd=repo, check=False, env=env
            )

        diff_cached = run_command(
            [GIT_BIN, "diff", "--cached", "--quiet"], cwd=repo, check=False, env=env
        )
        if diff_cached.returncode == 0:
            cont = run_command(
                [GIT_BIN, "rebase", "--skip"], cwd=repo, check=False, env=env
            )
        else:
            cont = run_command(
                [GIT_BIN, "rebase", "--continue"], cwd=repo, check=False, env=env
            )
        if cont.returncode == 0 and not rebase_in_progress(repo):
            LOGGER.info("resolved rebase conflicts and rebased onto %s", remote_ref)
            return
        if not rebase_in_progress(repo):
            detail = (cont.stderr or cont.stdout).strip()
            raise RuntimeError(f"git rebase continuation failed: {detail}")

    run_command([GIT_BIN, "rebase", "--abort"], cwd=repo, check=False, env=env)
    raise RuntimeError(
        f"git rebase {remote_ref} exceeded {MAX_REBASE_CONFLICT_STEPS} conflict steps (aborted)"
    )


def git_pull(repo: Path) -> None:
    fetch_and_rebase_onto_origin(repo)


def publish_status(
    repo: Path,
    status_path: Path | None,
    extra_paths: Sequence[Path] | None = None,
    *,
    queue_path: Path | None = None,
    heartbeat_path: Path | None = None,
    commit_message: str = "Update watchdog status snapshot.",
) -> None:
    relatives: list[Path] = []
    for path in (status_path, *(extra_paths or [])):
        if path is None or not path.is_file():
            continue
        if _is_blocked_commit_path(path):
            LOGGER.warning("skipping blocked file (log or >= 90 MiB): %s", path)
            continue
        rel = path.resolve().relative_to(repo.resolve())
        if rel not in relatives:
            relatives.append(rel)
    if not relatives:
        LOGGER.info("no watchdog files exist to publish")
        return

    run_command([GIT_BIN, "add", "--", *[str(path) for path in relatives]], cwd=repo)
    staged = run_command(
        [GIT_BIN, "diff", "--cached", "--name-only"], cwd=repo
    ).stdout.splitlines()
    allowed_set = {str(item) for item in relatives}
    extra = [path for path in staged if path not in allowed_set]
    if extra:
        run_command(
            [GIT_BIN, "reset", "-q", "HEAD", "--", *[str(path) for path in relatives]],
            cwd=repo,
        )
        raise RuntimeError(
            "refusing to publish watchdog status while other files are staged: "
            + ", ".join(extra)
        )
    pending = run_command(
        [GIT_BIN, "diff", "--cached", "--name-only"], cwd=repo
    ).stdout.strip()
    if pending:
        run_command(
            [GIT_BIN, "commit", "-m", commit_message],
            cwd=repo,
        )

    branch = current_branch(repo)
    remote_ref = f"origin/{branch}"
    effective_queue = queue_path
    if effective_queue is None:
        for path in extra_paths or []:
            if path.name == QUEUE_RELATIVE.name:
                effective_queue = path
                break
    effective_heartbeat = heartbeat_path
    if effective_heartbeat is None:
        for path in extra_paths or []:
            if path.name == HEARTBEAT_RELATIVE.name:
                effective_heartbeat = path
                break

    last_detail = ""
    for attempt in range(1, MAX_PUSH_ATTEMPTS + 1):
        fetch_and_rebase_onto_origin(
            repo,
            branch=branch,
            status_path=status_path,
            queue_path=effective_queue,
            heartbeat_path=effective_heartbeat,
        )
        ahead, _behind = ahead_behind_counts(repo, remote_ref)
        if ahead == 0 and not pending:
            LOGGER.info("watchdog status is unchanged in git")
            return
        if ahead == 0:
            LOGGER.info("nothing ahead of %s after rebase; push not needed", remote_ref)
            return
        push = run_command(
            [GIT_BIN, "push", "origin", "HEAD"],
            cwd=repo,
            check=False,
            env=_noninteractive_git_env(),
        )
        if push.returncode == 0:
            LOGGER.info("pushed watchdog status to origin")
            return
        last_detail = (push.stderr or push.stdout).strip()
        LOGGER.warning(
            "git push attempt %s/%s failed: %s",
            attempt,
            MAX_PUSH_ATTEMPTS,
            last_detail,
        )
    raise RuntimeError(f"git push origin HEAD failed: {last_detail}")


def maybe_restart(args: argparse.Namespace, status: dict[str, Any]) -> None:
    if not args.auto_restart or args.dry_run:
        return
    # Restart is intentionally unimplemented until the identified launch
    # command is approved. The flag can be parsed, but this function never
    # relaunches a job.
    LOGGER.warning(
        "--auto-restart is present but disabled until the launch command is approved"
    )
    status["restarts_attempted"] = []


def _latest_cycle_error(status: dict[str, Any]) -> str | None:
    if status.get("last_error"):
        return str(status["last_error"])
    error_kinds = {
        "git_sync_error",
        "git_push_error",
        "git_snapshot_error",
        "squeue_error",
        "file_read_error",
        "queue_read_error",
        "queue_write_error",
        "command_queue_error",
        "command_execution_error",
        "detect_problems_error",
        "restart_error",
        "cycle_error",
    }
    for problem in reversed(status.get("problems") or []):
        if isinstance(problem, dict) and problem.get("kind") in error_kinds:
            return str(problem.get("error") or problem.get("kind"))
    return None


def _record_fallback_error(args: argparse.Namespace, repo: Path, message: str) -> None:
    status_path = repo / args.status_path
    heartbeat_path = repo / args.heartbeat_path
    now = isoformat(utc_now())
    payload = load_previous_status(status_path) or {
        "timestamp": now,
        "hostname": socket.gethostname(),
        "problems": [],
    }
    payload["timestamp"] = now
    payload["last_error"] = message
    add_problem(payload, {"kind": "cycle_error", "error": message})
    heartbeat = build_heartbeat(
        args,
        last_cycle_timestamp=now,
        last_cycle_ok=False,
        last_error=message,
    )
    payload["heartbeat"] = heartbeat
    try:
        write_status(status_path, payload)
    except Exception:
        LOGGER.exception("failed to persist fallback error to %s", status_path)
    try:
        write_heartbeat(heartbeat_path, heartbeat)
    except Exception:
        LOGGER.exception("failed to persist fallback heartbeat to %s", heartbeat_path)


def run_once(
    args: argparse.Namespace,
    repo: Path,
    *,
    force_heartbeat_push: bool = True,
) -> dict[str, Any]:
    status_path = repo / args.status_path
    queue_path = repo / args.queue_path
    heartbeat_path = repo / getattr(args, "heartbeat_path", HEARTBEAT_RELATIVE)
    previous = load_previous_status(status_path)
    cycle_errors: list[dict[str, Any]] = []

    if (args.pull or args.push) and not args.dry_run and not args.dry_run_commands:
        try:
            fetch_and_rebase_onto_origin(
                repo,
                status_path=status_path,
                queue_path=queue_path,
                heartbeat_path=heartbeat_path,
                allow_restore_paths=(status_path, heartbeat_path),
            )
        except Exception as exc:
            LOGGER.exception("git sync before cycle failed")
            cycle_errors.append({"kind": "git_sync_error", "error": str(exc)})

    status = collect_status(args, repo, previous=previous)
    for problem in cycle_errors:
        add_problem(status, problem)

    try:
        maybe_restart(args, status)
    except Exception as exc:
        LOGGER.exception("maybe_restart failed")
        add_problem(status, {"kind": "restart_error", "error": str(exc)})

    pre_scan_failed = False
    if args.push and not args.dry_run and not args.dry_run_commands:
        pre_finished: list[Path] = []
        try:
            pre_finished = find_uncommitted_finished_results(
                repo,
                queue=load_queue(queue_path),
                status=status,
            )
        except Exception as exc:
            pre_scan_failed = True
            LOGGER.exception("failed to scan finished queue results before queue processing")
            add_problem(status, {"kind": "result_scan_error", "error": str(exc)})
            status["last_error"] = str(exc)
        if pre_finished:
            LOGGER.info(
                "publishing %s finished result(s) before queue reconciliation: %s",
                len(pre_finished),
                ", ".join(safe_relative(p, repo) for p in pre_finished),
            )
            try:
                publish_status(
                    repo,
                    None,
                    extra_paths=pre_finished,
                    queue_path=queue_path,
                    heartbeat_path=heartbeat_path,
                    commit_message=(
                        f"Push {len(pre_finished)} finished queue result(s)."
                    ),
                )
            except Exception as exc:
                LOGGER.exception("failed to publish finished queue results")
                add_problem(status, {"kind": "git_push_error", "error": str(exc)})
                status["last_error"] = str(exc)

    try:
        status = process_command_queue(args, repo, status, previous)
    except Exception as exc:
        LOGGER.exception("process_command_queue failed")
        add_problem(status, {"kind": "command_queue_error", "error": str(exc)})

    cycle_ts = str(status.get("timestamp") or isoformat(utc_now()))
    last_error = _latest_cycle_error(status)
    if last_error is not None:
        status["last_error"] = last_error
    heartbeat = build_heartbeat(
        args,
        last_cycle_timestamp=cycle_ts,
        last_cycle_ok=last_error is None,
        last_error=last_error,
    )
    status["heartbeat"] = heartbeat

    try:
        write_status(status_path, status)
        LOGGER.info("wrote %s", status_path)
    except Exception as exc:
        LOGGER.exception("failed to write status %s", status_path)
        last_error = str(exc)
        heartbeat["last_cycle_ok"] = False
        heartbeat["last_error"] = last_error

    try:
        write_heartbeat(heartbeat_path, heartbeat)
    except Exception as exc:
        LOGGER.exception("failed to write heartbeat %s", heartbeat_path)

    if args.dry_run or args.dry_run_commands or not args.push:
        return status

    finished_results: list[Path] = []
    if not pre_scan_failed:
        try:
            finished_results = find_uncommitted_finished_results(
                repo,
                queue=load_queue(queue_path),
                status=status,
            )
        except Exception as exc:
            LOGGER.exception("failed to scan finished queue results")
            add_problem(status, {"kind": "result_scan_error", "error": str(exc)})
            status["last_error"] = str(exc)
            try:
                write_status(status_path, status)
            except Exception:
                LOGGER.exception("failed to record result_scan_error in %s", status_path)

    status_changed = not previous or status_fingerprint(previous) != status_fingerprint(status)
    ahead = int((status.get("git") or {}).get("ahead") or 0)
    if not status_changed and not force_heartbeat_push and ahead <= 0 and not finished_results:
        LOGGER.info("status unchanged; skip commit and push")
        return status

    commit_message = (
        f"Update watchdog status and push {len(finished_results)} finished result(s)."
        if finished_results
        else "Update watchdog status snapshot."
    )
    if finished_results:
        LOGGER.info(
            "found %s uncommitted finished result(s) to push: %s",
            len(finished_results),
            ", ".join(safe_relative(p, repo) for p in finished_results),
        )

    try:
        publish_status(
            repo,
            status_path,
            extra_paths=[queue_path, heartbeat_path, *finished_results],
            queue_path=queue_path,
            heartbeat_path=heartbeat_path,
            commit_message=commit_message,
        )
    except Exception as exc:
        LOGGER.exception("failed to publish watchdog status")
        add_problem(status, {"kind": "git_push_error", "error": str(exc)})
        status["last_error"] = str(exc)
        heartbeat["last_cycle_ok"] = False
        heartbeat["last_error"] = str(exc)
        status["heartbeat"] = heartbeat
        try:
            write_status(status_path, status)
        except Exception:
            LOGGER.exception("failed to record git_push_error in %s", status_path)
        try:
            write_heartbeat(heartbeat_path, heartbeat)
        except Exception:
            LOGGER.exception("failed to record git_push_error in %s", heartbeat_path)
    return status


def run_heartbeat(
    args: argparse.Namespace,
    repo: Path,
    *,
    last_cycle_timestamp: str | None = None,
    last_cycle_ok: bool = True,
    last_error: str | None = None,
) -> dict[str, Any]:
    status_path = repo / args.status_path
    queue_path = repo / args.queue_path
    heartbeat_path = repo / getattr(args, "heartbeat_path", HEARTBEAT_RELATIVE)
    heartbeat = build_heartbeat(
        args,
        last_cycle_timestamp=last_cycle_timestamp,
        last_cycle_ok=last_cycle_ok,
        last_error=last_error,
    )
    try:
        write_heartbeat(heartbeat_path, heartbeat)
        LOGGER.info("wrote heartbeat %s", heartbeat_path)
    except Exception as exc:
        LOGGER.exception("failed to write heartbeat %s", heartbeat_path)
        heartbeat["last_cycle_ok"] = False
        heartbeat["last_error"] = str(exc)
        return heartbeat

    if args.dry_run or args.dry_run_commands or not args.push:
        return heartbeat

    finished_results: list[Path] = []
    try:
        finished_results = find_uncommitted_finished_results(
            repo,
            queue=load_queue(queue_path),
            status=load_previous_status(status_path),
        )
    except Exception:
        LOGGER.exception("failed to scan finished queue results during heartbeat")

    commit_message = (
        f"Update watchdog heartbeat and push {len(finished_results)} finished result(s)."
        if finished_results
        else "Update watchdog heartbeat and status."
    )
    if finished_results:
        LOGGER.info(
            "heartbeat found %s uncommitted finished result(s) to push: %s",
            len(finished_results),
            ", ".join(safe_relative(p, repo) for p in finished_results),
        )

    try:
        publish_status(
            repo,
            status_path,
            extra_paths=[queue_path, heartbeat_path, *finished_results],
            queue_path=queue_path,
            heartbeat_path=heartbeat_path,
            commit_message=commit_message,
        )
    except Exception as exc:
        LOGGER.exception("failed to publish watchdog heartbeat")
        heartbeat["last_cycle_ok"] = False
        heartbeat["last_error"] = str(exc)
        try:
            write_heartbeat(heartbeat_path, heartbeat)
        except Exception:
            LOGGER.exception("failed to update heartbeat after push error")
        previous = load_previous_status(status_path)
        if previous is not None:
            add_problem(previous, {"kind": "git_push_error", "error": str(exc)})
            previous["last_error"] = str(exc)
            previous["heartbeat"] = heartbeat
            try:
                write_status(status_path, previous)
            except Exception:
                LOGGER.exception("failed to update status after heartbeat push error")
    return heartbeat


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--status-path", type=Path, default=STATUS_RELATIVE)
    parser.add_argument("--queue-path", type=Path, default=QUEUE_RELATIVE)
    parser.add_argument("--heartbeat-path", type=Path, default=HEARTBEAT_RELATIVE)
    parser.add_argument("--user", default=None)
    parser.add_argument("--once", action="store_true", help="Collect one snapshot and exit.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the status file and do not commit, push, or restart.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Fetch/rebase and push status, queue, and heartbeat snapshots.",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="Fetch and rebase onto origin before checking the command queue.",
    )
    parser.add_argument(
        "--dry-run-commands",
        action="store_true",
        help="Log the next allowlisted command without launching, committing, or pushing.",
    )
    parser.add_argument(
        "--enable-commands",
        action="store_true",
        help="Execute one allowlisted pending command. Off until templates are approved.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=DEFAULT_INTERVAL_SECONDS,
        help="Seconds between full checks. Default: 20 minutes.",
    )
    parser.add_argument(
        "--heartbeat-seconds",
        type=int,
        default=DEFAULT_HEARTBEAT_SECONDS,
        help="Seconds between heartbeat updates. Default: 5 minutes.",
    )
    parser.add_argument(
        "--stale-log-seconds",
        type=int,
        default=DEFAULT_STALE_LOG_SECONDS,
    )
    parser.add_argument("--error-repeat", type=int, default=DEFAULT_ERROR_REPEAT)
    parser.add_argument(
        "--auto-restart",
        action="store_true",
        help=(
            "Reserved. Restarts stay disabled until the identified launch "
            "command is approved."
        ),
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def run_loop(
    args: argparse.Namespace,
    repo: Path,
    *,
    max_cycles: int | None = None,
    sleep_fn=time.sleep,
    monotonic_fn=time.monotonic,
) -> None:
    cycles = 0
    last_cycle_at: float | None = None
    last_heartbeat_at: float | None = None
    last_cycle_timestamp: str | None = None
    last_cycle_ok = True
    last_error: str | None = None

    while True:
        now = monotonic_fn()
        cycle_due = (
            last_cycle_at is None
            or (now - last_cycle_at) >= args.interval_seconds
        )
        heartbeat_due = (
            args.heartbeat_seconds > 0
            and (
                last_heartbeat_at is None
                or (now - last_heartbeat_at) >= args.heartbeat_seconds
            )
        )
        if cycle_due:
            try:
                status = run_once(args, repo, force_heartbeat_push=True)
                last_cycle_timestamp = str(status.get("timestamp") or isoformat(utc_now()))
                last_error = _latest_cycle_error(status)
                last_cycle_ok = last_error is None
            except Exception as exc:
                LOGGER.exception("unexpected error in watchdog cycle")
                last_cycle_timestamp = isoformat(utc_now())
                last_cycle_ok = False
                last_error = str(exc)
                _record_fallback_error(args, repo, str(exc))
            last_cycle_at = monotonic_fn()
            last_heartbeat_at = last_cycle_at
            cycles += 1
            if args.once or (max_cycles is not None and cycles >= max_cycles):
                return
        elif heartbeat_due:
            try:
                heartbeat = run_heartbeat(
                    args,
                    repo,
                    last_cycle_timestamp=last_cycle_timestamp,
                    last_cycle_ok=last_cycle_ok,
                    last_error=last_error,
                )
                if heartbeat.get("last_error"):
                    last_error = str(heartbeat["last_error"])
                    last_cycle_ok = False
            except Exception as exc:
                LOGGER.exception("unexpected error in watchdog heartbeat")
                last_cycle_ok = False
                last_error = str(exc)
                _record_fallback_error(args, repo, str(exc))
            last_heartbeat_at = monotonic_fn()

        now = monotonic_fn()
        next_cycle_in = max(1.0, args.interval_seconds - (now - last_cycle_at))
        if args.heartbeat_seconds > 0 and last_heartbeat_at is not None:
            next_hb_in = max(1.0, args.heartbeat_seconds - (now - last_heartbeat_at))
            sleep_for = min(next_cycle_in, next_hb_in)
        else:
            sleep_for = next_cycle_in
        sleep_fn(sleep_for)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    repo = find_repo_root(args.repo_root, Path(__file__).resolve().parent)
    if args.interval_seconds <= 0:
        raise SystemExit("--interval-seconds must be positive")
    if args.heartbeat_seconds < 0:
        raise SystemExit("--heartbeat-seconds must be non-negative")
    run_loop(args, repo)


if __name__ == "__main__":
    main()
