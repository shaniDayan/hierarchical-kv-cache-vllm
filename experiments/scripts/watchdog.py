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
DEFAULT_STALE_LOG_SECONDS = 2 * 60 * 60
DEFAULT_ERROR_REPEAT = 3
STATUS_RELATIVE = Path("experiments/results/watchdog_status.json")
QUEUE_RELATIVE = Path("experiments/results/command_queue.json")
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
ALLOWED_SWEEP_PARAMS = (
    "model",
    "temperatures",
    "modes",
    "warm_pool_blocks",
    "branches",
    "cold_pool_blocks",
    "max_sessions",
    "allow_parallel",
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
DEFAULT_SWEEP_PARAMS = {
    "temperatures": [0.0],
    "warm_pool_blocks": [1024],
    "branches": ["main"],
    "cold_pool_blocks": 0,
    "max_sessions": 200,
    "allow_parallel": False,
}
FIXED_TOTAL_KV_BUDGET_BYTES = 3758096384
FIXED_DEMOTION_START = 0.70
FIXED_DEMOTION_STOP = 0.55
FIXED_TIMEOUT_SECONDS = 7200
FIXED_DATASET = "datasets/gsm8k_multiturn/timed/gsm8k_multiturn_test.jsonl"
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
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        list(command),
        cwd=str(cwd),
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f"{' '.join(command)} failed: {detail}")
    return completed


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


def file_record(path: Path, repo: Path) -> dict[str, Any]:
    stat = path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    return {
        "path": str(path.resolve().relative_to(repo.resolve())),
        "mtime": isoformat(mtime),
        "age_seconds": int((utc_now() - mtime).total_seconds()),
        "size_bytes": stat.st_size,
    }


def newest_files(results_root: Path, repo: Path, limit: int = 12) -> dict[str, list[dict[str, Any]]]:
    logs: list[Path] = []
    states: list[Path] = []
    for path in iter_result_files(results_root):
        name = path.name
        if name.endswith(".log"):
            logs.append(path)
        elif name.endswith("_state.json") or name == "watchdog_status.json":
            states.append(path)
    logs.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    states.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    return {
        "logs": [file_record(path, repo) for path in logs[:limit]],
        "state_files": [file_record(path, repo) for path in states[:limit]],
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
    branch = run_command([GIT_BIN, "branch", "--show-current"], cwd=repo).stdout.strip()
    head = run_command([GIT_BIN, "rev-parse", "HEAD"], cwd=repo).stdout.strip()
    origin = run_command(
        [GIT_BIN, "rev-parse", "origin/main"], cwd=repo, check=False
    )
    origin_sha = origin.stdout.strip() if origin.returncode == 0 else ""
    ahead = 0
    behind = 0
    if origin_sha:
        counts = run_command(
            [GIT_BIN, "rev-list", "--left-right", "--count", f"origin/main...HEAD"],
            cwd=repo,
            check=False,
        )
        if counts.returncode == 0:
            left, right = counts.stdout.split()
            behind = int(left)
            ahead = int(right)
    push_blocked = ahead > 0
    reason = ""
    campaign_log = repo / "experiments/results/gsm8k_multiturn_promptfix/combined_campaign.log"
    if push_blocked and campaign_log.is_file():
        text = campaign_log.read_text(encoding="utf-8", errors="replace")
        if "git push origin HEAD failed" in text:
            last = text.rsplit("git push origin HEAD failed", 1)[-1]
            reason = " ".join(last.strip().splitlines()[:8])[:500]
    return {
        "branch": branch,
        "head": head,
        "origin_main": origin_sha,
        "ahead": ahead,
        "behind": behind,
        "push_blocked": push_blocked,
        "push_blocked_reason": reason,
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
) -> list[dict[str, Any]]:
    problems: list[dict[str, Any]] = []
    current_ids = {job["job_id"] for job in jobs}
    current_names = {job["name"] for job in jobs}

    previous_jobs = []
    if previous:
        previous_jobs = previous.get("jobs") or []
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
        age = int(time.time() - log_path.stat().st_mtime)
        if age > stale_log_seconds:
            problems.append(
                {
                    "kind": "running_job_log_stale",
                    "job_id": job["job_id"],
                    "job_name": job["name"],
                    "log": str(log_path.relative_to(repo)),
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
                    "log": str(log_path.relative_to(repo)),
                    "counts": repeated,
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


def collect_status(args: argparse.Namespace, repo: Path) -> dict[str, Any]:
    user = args.user or os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    jobs = parse_squeue(repo, user)
    mapping = parse_campaign_jobs(repo)
    results_root = repo / "experiments" / "results"
    newest = newest_files(results_root, repo)
    git_info = git_snapshot(repo)
    status_path = repo / args.status_path
    previous = load_previous_status(status_path)
    problems = detect_problems(
        jobs=jobs,
        mapping=mapping,
        previous=previous,
        newest=newest,
        git_info=git_info,
        repo=repo,
        stale_log_seconds=args.stale_log_seconds,
        error_repeat=args.error_repeat,
    )
    identified_restarts = []
    for problem in problems:
        if problem["kind"] not in {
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
    return {
        "timestamp": isoformat(utc_now()),
        "hostname": socket.gethostname(),
        "user": user,
        "dry_run": bool(args.dry_run),
        "auto_restart_enabled": bool(args.auto_restart),
        "jobs": jobs,
        "newest_files": newest,
        "git": git_info,
        "problems": problems,
        "identified_restarts": identified_restarts,
        "restarts_attempted": [],
    }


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


def sweep_result_dir(
    repo: Path,
    *,
    model: str,
    temperature: float,
    warm_pool_blocks: int,
    cold_pool_blocks: int,
) -> Path:
    return (
        repo
        / "experiments"
        / "results"
        / (
            f"queue_{MODEL_TAGS[model]}_temp{temperature_tag(temperature)}"
            f"_warm{warm_pool_blocks}_cold{cold_pool_blocks}"
        )
    )


def sweep_result_json(
    result_dir: Path, *, branch: str, mode: str
) -> Path:
    return result_dir / f"{BRANCH_TAGS[branch]}_{mode.replace('-', '_')}.json"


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
    if kv_mode == "mixed":
        command[4:4] = [
            "--warm-dtype",
            str(warm_dtype),
            "--warm-pool-blocks",
            str(warm_pool_blocks),
            "--demotion-start-utilization",
            f"{FIXED_DEMOTION_START:.2f}",
            "--demotion-stop-utilization",
            f"{FIXED_DEMOTION_STOP:.2f}",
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
        if number < 0.0 or number > 2.0:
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
    if max_sessions < 1 or max_sessions > 200:
        return None, "max_sessions must be an integer from 1 to 200"
    allow_parallel = merged.get("allow_parallel")
    if not isinstance(allow_parallel, bool):
        return None, "allow_parallel must be a boolean"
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
    }, ""


def build_sweep_jobs(repo: Path, params: dict[str, Any]) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    feature_branches = [branch for branch in params["branches"] if branch != "main"]
    include_main = "main" in params["branches"]
    for temperature in params["temperatures"]:
        for warm in params["warm_pool_blocks"]:
            result_dir = sweep_result_dir(
                repo,
                model=params["model"],
                temperature=temperature,
                warm_pool_blocks=warm,
                cold_pool_blocks=params["cold_pool_blocks"],
            )
            if include_main:
                for mode in params["modes"]:
                    result_json = sweep_result_json(
                        result_dir, branch="main", mode=mode
                    )
                    job_name = (
                        f"q-{MODEL_TAGS[params['model']]}-{mode}-"
                        f"t{temperature_tag(temperature)}-w{warm}"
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
                )
                jobs.append(
                    {
                        "job_name": (
                            f"q-sweep-{MODEL_TAGS[params['model']]}-"
                            f"t{temperature_tag(temperature)}-w{warm}"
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
    payload = load_json(path)
    if payload is None:
        return {"commands": []}
    commands = payload.get("commands")
    if not isinstance(commands, list):
        return {"commands": []}
    return {"commands": commands}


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
    if template["launches_campaign"] and campaign_jobs_running(jobs) and not allow_parallel:
        decision["reason"] = (
            "campaign jobs are still running; set allow_parallel: true to override"
        )
        return decision
    last_launch = last_campaign_launch_time(previous_status)
    if template["launches_campaign"] and last_launch is not None:
        age = (utc_now() - last_launch.astimezone(timezone.utc)).total_seconds()
        if age < CAMPAIGN_LAUNCH_COOLDOWN_SECONDS:
            decision["reason"] = "campaign launch cooldown: at most one launch per hour"
            return decision
    decision["allowed"] = True
    decision["reason"] = "allowlisted and ready"
    return decision


def process_command_queue(
    args: argparse.Namespace,
    repo: Path,
    status: dict[str, Any],
    previous_status: dict[str, Any] | None,
) -> dict[str, Any]:
    queue_path = repo / args.queue_path
    templates = template_definitions(repo)
    queue = load_queue(queue_path)
    executed_ids = load_executed_ids(queue, previous_status)
    jobs = status.get("jobs") or []
    decisions: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_command: dict[str, Any] | None = None

    for command in queue["commands"]:
        if not isinstance(command, dict):
            decisions.append(
                {
                    "id": "",
                    "allowed": False,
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
        )
        decisions.append(decision)
        if selected is None and command.get("status") == "pending":
            selected = decision
            selected_command = command

    history = list((previous_status or {}).get("command_history") or [])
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
            if selected_command is not None and not args.dry_run_commands:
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
        outcome = "done"
        reason = "completed"
        if selected.get("template") == "status_only":
            reason = "status refreshed"
        else:
            # Real campaign launch stays behind --enable-commands, which is
            # off until the template definitions are approved.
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
            log_path = repo / "experiments/results/watchdog_campaign.nohup.log"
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
        selected_command["status"] = "done" if selected.get("template") == "status_only" else "running"
        selected_command["outcome"] = reason
        if selected_command["status"] == "done":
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

    if not args.dry_run_commands and not args.dry_run:
        write_queue(queue_path, queue)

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


def git_pull(repo: Path) -> None:
    pull = run_command(
        [GIT_BIN, "pull", "--ff-only", "origin", "HEAD"],
        cwd=repo,
        check=False,
    )
    if pull.returncode != 0:
        detail = (pull.stderr or pull.stdout).strip()
        raise RuntimeError(f"git pull --ff-only origin HEAD failed: {detail}")


def publish_status(repo: Path, status_path: Path, extra_paths: Sequence[Path] | None = None) -> None:
    relatives = [status_path.resolve().relative_to(repo.resolve())]
    for path in extra_paths or []:
        if path.is_file():
            relatives.append(path.resolve().relative_to(repo.resolve()))
    run_command([GIT_BIN, "add", "--", *[str(path) for path in relatives]], cwd=repo)
    staged = run_command(
        [GIT_BIN, "diff", "--cached", "--name-only"], cwd=repo
    ).stdout.splitlines()
    extra = [path for path in staged if path not in {str(item) for item in relatives}]
    if extra:
        run_command([GIT_BIN, "reset", "-q", "HEAD", "--", *[str(path) for path in relatives]], cwd=repo)
        raise RuntimeError(
            "refusing to publish watchdog status while other files are staged: "
            + ", ".join(extra)
        )
    pending = run_command(
        [GIT_BIN, "diff", "--cached", "--name-only"], cwd=repo
    ).stdout.strip()
    if not pending:
        LOGGER.info("watchdog status is unchanged in git")
        return
    run_command(
        [
            GIT_BIN,
            "commit",
            "-m",
            "Update watchdog status snapshot.",
        ],
        cwd=repo,
    )
    push = run_command([GIT_BIN, "push", "origin", "HEAD"], cwd=repo, check=False)
    if push.returncode != 0:
        detail = (push.stderr or push.stdout).strip()
        raise RuntimeError(f"git push origin HEAD failed: {detail}")
    LOGGER.info("pushed watchdog status to origin")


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


def run_once(args: argparse.Namespace, repo: Path) -> dict[str, Any]:
    status_path = repo / args.status_path
    previous = load_previous_status(status_path)
    if args.pull and not args.dry_run and not args.dry_run_commands:
        git_pull(repo)
    status = collect_status(args, repo)
    maybe_restart(args, status)
    status = process_command_queue(args, repo, status, previous)
    write_status(status_path, status)
    LOGGER.info("wrote %s", status_path)
    if args.dry_run or args.dry_run_commands or not args.push:
        return status
    if previous and status_fingerprint(previous) == status_fingerprint(status):
        LOGGER.info("status unchanged; skip commit and push")
        return status
    publish_status(
        repo,
        status_path,
        extra_paths=[repo / args.queue_path],
    )
    return status


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--status-path", type=Path, default=STATUS_RELATIVE)
    parser.add_argument("--queue-path", type=Path, default=QUEUE_RELATIVE)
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
        help="Commit and push the status file when the snapshot changed.",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="Run git pull --ff-only before checking the command queue.",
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
        help="Seconds between checks. Default: 20 minutes.",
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


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    repo = find_repo_root(args.repo_root, Path(__file__).resolve().parent)
    if args.interval_seconds <= 0:
        raise SystemExit("--interval-seconds must be positive")
    while True:
        run_once(args, repo)
        if args.once:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
