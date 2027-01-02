import json
import subprocess
from pathlib import Path

import pytest

from experiments.scripts import watchdog as watchdog_mod
from experiments.scripts.watchdog import (
    DEFAULT_HEARTBEAT_SECONDS,
    HEARTBEAT_RELATIVE,
    QUEUE_RELATIVE,
    STATUS_RELATIVE,
    build_sweep_jobs,
    identified_campaign_command,
    normalize_sweep_params,
    parse_args,
    publish_status,
    rebase_in_progress,
    result_is_complete,
    run_heartbeat,
    run_loop,
    run_once,
    status_fingerprint,
    template_definitions,
    validate_command,
)


def test_watchdog_defaults_are_report_only():
    args = parse_args([])
    assert args.auto_restart is False
    assert args.dry_run is False
    assert args.push is False
    assert args.interval_seconds == 20 * 60
    assert parse_args(["--once", "--dry-run"]).dry_run is True
    assert parse_args(["--auto-restart"]).auto_restart is True


def test_complete_result_requires_validation(tmp_path: Path):
    path = tmp_path / "job.json"
    path.write_text(
        """
        {
          "selected_sessions": 200,
          "completed_sessions": 200,
          "termination": {"status": "completed", "timed_out": false},
          "validation": {"passed": true}
        }
        """,
        encoding="utf-8",
    )
    assert result_is_complete(path) is True
    path.write_text(
        """
        {
          "selected_sessions": 200,
          "completed_sessions": 12,
          "termination": {"status": "running", "timed_out": false},
          "validation": {"passed": false}
        }
        """,
        encoding="utf-8",
    )
    assert result_is_complete(path) is False


def test_status_fingerprint_ignores_timestamp_and_elapsed():
    first = {
        "timestamp": "2026-12-31T14:00:00+00:00",
        "jobs": [{"job_id": "1", "name": "temp-06b", "elapsed": "10:00"}],
        "problems": [],
    }
    second = {
        "timestamp": "2026-12-31T14:20:00+00:00",
        "jobs": [{"job_id": "1", "name": "temp-06b", "elapsed": "30:00"}],
        "problems": [],
    }
    assert status_fingerprint(first) == status_fingerprint(second)


def test_identified_campaign_command_matches_live_launch():
    command = identified_campaign_command()
    assert "run_promptfix_and_cold_campaign.py" in command
    assert "--with-temperature" in command
    assert "--with-branches" in command
    assert "--push-results" in command


def test_command_execution_stays_disabled_by_default():
    args = parse_args([])
    assert args.enable_commands is False
    assert args.dry_run_commands is False
    assert parse_args(["--dry-run-commands"]).dry_run_commands is True


def test_unknown_template_is_rejected(tmp_path: Path):
    templates = template_definitions(tmp_path)
    decision = validate_command(
        {
            "id": "bad-1",
            "template": "rm_rf",
            "params": {},
            "requested_at": "2026-12-31T14:45:00+00:00",
            "status": "pending",
        },
        templates=templates,
        executed_ids=set(),
        jobs=[],
        previous_status=None,
        repo=tmp_path,
    )
    assert decision["allowed"] is False
    assert "allowlist" in decision["reason"]


def test_duplicate_command_id_is_rejected(tmp_path: Path):
    templates = template_definitions(tmp_path)
    decision = validate_command(
        {
            "id": "dry-run-status-only-20261231",
            "template": "status_only",
            "params": {},
            "requested_at": "2026-12-31T14:45:00+00:00",
            "status": "pending",
        },
        templates=templates,
        executed_ids={"dry-run-status-only-20261231"},
        jobs=[],
        previous_status=None,
        repo=tmp_path,
    )
    assert decision["allowed"] is False
    assert "already executed" in decision["reason"]


def test_run_sweep_blocked_while_jobs_are_running(tmp_path: Path):
    templates = template_definitions(tmp_path)
    decision = validate_command(
        {
            "id": "launch-1",
            "template": "run_sweep",
            "params": {
                "model": "Qwen/Qwen3-0.6B",
                "modes": ["all-hot"],
            },
            "requested_at": "2026-12-31T14:45:00+00:00",
            "status": "pending",
        },
        templates=templates,
        executed_ids=set(),
        jobs=[{"job_id": "1", "name": "temp-06b", "state": "RUNNING"}],
        previous_status=None,
        repo=tmp_path,
    )
    assert decision["allowed"] is False
    assert "still running" in decision["reason"]
    assert decision["command_lines"]


def test_invalid_sweep_params_are_rejected():
    validated, error = normalize_sweep_params(
        {
            "model": "Qwen/Qwen2.5-3B",
            "temperatures": [3.0],
            "modes": ["mixed-int8"],
            "warm_pool_blocks": [2048],
        }
    )
    assert validated is None
    assert "model must be one of" in error


def test_feature_branch_sweep_accepts_temperature_range(tmp_path: Path):
    validated, error = normalize_sweep_params(
        {
            "model": "Qwen/Qwen3-0.6B",
            "temperatures": [0.0, 0.7, 2.0],
            "modes": ["mixed-int8"],
            "warm_pool_blocks": [1024],
            "branches": ["feature/cold-cpu-restore"],
        }
    )
    assert error == ""
    assert validated is not None
    assert validated["temperatures"] == [0.0, 0.7, 2.0]
    jobs = build_sweep_jobs(tmp_path, validated)
    assert len(jobs) == 3
    assert "--temperature" not in jobs[0]["argv"]
    assert jobs[1]["argv"][jobs[1]["argv"].index("--temperature") + 1] == "0.7"
    assert jobs[2]["argv"][jobs[2]["argv"].index("--temperature") + 1] == "2"


def test_feature_branch_temperature_outside_range_is_rejected():
    validated, error = normalize_sweep_params(
        {
            "model": "Qwen/Qwen3-0.6B",
            "temperatures": [2.1],
            "modes": ["mixed-int8"],
            "branches": ["feature/recency-window"],
        }
    )
    assert validated is None
    assert "temperatures must be in [0.0, 2.0]" in error


def _git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        [watchdog_mod.GIT_BIN, *args],
        cwd=str(repo),
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout.strip()


def _init_watchdog_repos(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a bare origin and two clones (local + remote_actor) on main."""
    origin = tmp_path / "origin.git"
    origin.mkdir()
    _git(origin, "init", "--bare")
    _git(origin, "symbolic-ref", "HEAD", "refs/heads/main")

    local = tmp_path / "local"
    local.mkdir()
    _git(local, "init")
    _git(local, "checkout", "-b", "main")
    _git(local, "config", "user.name", "Test")
    _git(local, "config", "user.email", "test@example.com")
    _git(local, "remote", "add", "origin", str(origin))

    results = local / "experiments" / "results"
    results.mkdir(parents=True)
    (local / "README.md").write_text("base readme\n", encoding="utf-8")
    (local / STATUS_RELATIVE).write_text(
        json.dumps({"timestamp": "2026-12-31T18:00:00+00:00", "jobs": [], "problems": []}, indent=2) + "\n",
        encoding="utf-8",
    )
    (local / QUEUE_RELATIVE).write_text(
        json.dumps({"commands": [{"id": "base-cmd", "status": "done"}]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (local / HEARTBEAT_RELATIVE).write_text(
        json.dumps({"timestamp": "2026-12-31T18:00:00+00:00", "last_cycle_ok": True}, indent=2) + "\n",
        encoding="utf-8",
    )
    _git(local, "add", ".")
    _git(local, "commit", "-m", "Initial watchdog files")
    _git(local, "push", "-u", "origin", "main")

    remote_actor = tmp_path / "remote_actor"
    _git(tmp_path, "clone", str(origin), str(remote_actor))
    _git(remote_actor, "config", "user.name", "Remote")
    _git(remote_actor, "config", "user.email", "remote@example.com")
    return origin, local, remote_actor


def test_publish_status_fetches_and_rebases_when_origin_moves_ahead(tmp_path: Path):
    origin, local, remote_actor = _init_watchdog_repos(tmp_path)

    # Remote pushes a new command to command_queue.json.
    remote_queue = {
        "commands": [
            {"id": "base-cmd", "status": "done"},
            {"id": "overnight-1", "template": "status_only", "status": "pending"},
        ]
    }
    (remote_actor / QUEUE_RELATIVE).write_text(
        json.dumps(remote_queue, indent=2) + "\n", encoding="utf-8"
    )
    _git(remote_actor, "add", str(QUEUE_RELATIVE))
    _git(remote_actor, "commit", "-m", "Queue overnight command")
    _git(remote_actor, "push", "origin", "main")

    # Local writes a new status + heartbeat without having pulled first.
    local_status = {"timestamp": "2026-12-31T20:05:00+00:00", "jobs": [], "problems": []}
    local_hb = {"timestamp": "2026-12-31T20:05:00+00:00", "last_cycle_ok": True}
    (local / STATUS_RELATIVE).write_text(
        json.dumps(local_status, indent=2) + "\n", encoding="utf-8"
    )
    (local / HEARTBEAT_RELATIVE).write_text(
        json.dumps(local_hb, indent=2) + "\n", encoding="utf-8"
    )

    publish_status(
        local,
        local / STATUS_RELATIVE,
        extra_paths=[local / QUEUE_RELATIVE, local / HEARTBEAT_RELATIVE],
    )

    assert _git(local, "rev-parse", "HEAD") == _git(origin, "rev-parse", "main")
    pushed_queue = json.loads(_git(origin, "show", f"main:{QUEUE_RELATIVE}"))
    pushed_status = json.loads(_git(origin, "show", f"main:{STATUS_RELATIVE}"))
    pushed_hb = json.loads(_git(origin, "show", f"main:{HEARTBEAT_RELATIVE}"))
    assert [c["id"] for c in pushed_queue["commands"]] == ["base-cmd", "overnight-1"]
    assert pushed_status["timestamp"] == "2026-12-31T20:05:00+00:00"
    assert pushed_hb["timestamp"] == "2026-12-31T20:05:00+00:00"


def test_publish_status_auto_resolves_queue_remote_and_status_local_conflicts(tmp_path: Path):
    origin, local, remote_actor = _init_watchdog_repos(tmp_path)

    # Both remote and local modify queue, status, and heartbeat to force conflicts on all three.
    (remote_actor / QUEUE_RELATIVE).write_text(
        json.dumps({"commands": [{"id": "remote-queue-wins", "status": "pending"}]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (remote_actor / STATUS_RELATIVE).write_text(
        json.dumps({"timestamp": "2026-12-31T19:00:00+00:00", "source": "remote"}, indent=2) + "\n",
        encoding="utf-8",
    )
    (remote_actor / HEARTBEAT_RELATIVE).write_text(
        json.dumps({"timestamp": "2026-12-31T19:00:00+00:00", "source": "remote"}, indent=2) + "\n",
        encoding="utf-8",
    )
    _git(remote_actor, "add", ".")
    _git(remote_actor, "commit", "-m", "Remote conflicting update")
    _git(remote_actor, "push", "origin", "main")

    (local / QUEUE_RELATIVE).write_text(
        json.dumps({"commands": [{"id": "local-queue-loses", "status": "done"}]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (local / STATUS_RELATIVE).write_text(
        json.dumps({"timestamp": "2026-12-31T20:05:00+00:00", "source": "local"}, indent=2) + "\n",
        encoding="utf-8",
    )
    (local / HEARTBEAT_RELATIVE).write_text(
        json.dumps({"timestamp": "2026-12-31T20:05:00+00:00", "source": "local"}, indent=2) + "\n",
        encoding="utf-8",
    )

    publish_status(
        local,
        local / STATUS_RELATIVE,
        extra_paths=[local / QUEUE_RELATIVE, local / HEARTBEAT_RELATIVE],
    )

    assert not rebase_in_progress(local)
    assert _git(local, "rev-parse", "HEAD") == _git(origin, "rev-parse", "main")
    pushed_queue = json.loads(_git(origin, "show", f"main:{QUEUE_RELATIVE}"))
    pushed_status = json.loads(_git(origin, "show", f"main:{STATUS_RELATIVE}"))
    pushed_hb = json.loads(_git(origin, "show", f"main:{HEARTBEAT_RELATIVE}"))
    assert pushed_queue["commands"][0]["id"] == "remote-queue-wins"
    assert pushed_status["source"] == "local"
    assert pushed_hb["source"] == "local"


def test_publish_status_recovers_from_rejected_push_race(tmp_path: Path, monkeypatch):
    origin, local, remote_actor = _init_watchdog_repos(tmp_path)

    (local / QUEUE_RELATIVE).write_text(
        json.dumps({"commands": [{"id": "local-stale", "status": "done"}]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (local / STATUS_RELATIVE).write_text(
        json.dumps({"timestamp": "2026-12-31T20:05:00+00:00", "source": "local-race"}, indent=2) + "\n",
        encoding="utf-8",
    )

    real_run_command = watchdog_mod.run_command
    push_calls = {"count": 0}

    def racing_run_command(command, *, cwd, check=True, env=None):
        if len(command) >= 2 and command[1] == "push":
            push_calls["count"] += 1
            if push_calls["count"] == 1:
                # Inject a remote commit right before the first git push so git rejects it.
                (remote_actor / QUEUE_RELATIVE).write_text(
                    json.dumps(
                        {"commands": [{"id": "race-remote-cmd", "status": "pending"}]},
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (remote_actor / STATUS_RELATIVE).write_text(
                    json.dumps(
                        {"timestamp": "2026-12-31T20:04:59+00:00", "source": "remote-race"},
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                _git(remote_actor, "add", ".")
                _git(remote_actor, "commit", "-m", "Race commit on origin")
                _git(remote_actor, "push", "origin", "main")
        return real_run_command(command, cwd=cwd, check=check, env=env)

    monkeypatch.setattr(watchdog_mod, "run_command", racing_run_command)

    publish_status(
        local,
        local / STATUS_RELATIVE,
        extra_paths=[local / QUEUE_RELATIVE, local / HEARTBEAT_RELATIVE],
    )

    assert push_calls["count"] == 2
    assert not rebase_in_progress(local)
    assert _git(local, "rev-parse", "HEAD") == _git(origin, "rev-parse", "main")
    pushed_queue = json.loads(_git(origin, "show", f"main:{QUEUE_RELATIVE}"))
    pushed_status = json.loads(_git(origin, "show", f"main:{STATUS_RELATIVE}"))
    assert pushed_queue["commands"][0]["id"] == "race-remote-cmd"
    assert pushed_status["source"] == "local-race"


def test_publish_status_aborts_cleanly_on_non_watchdog_conflict(tmp_path: Path):
    _origin, local, remote_actor = _init_watchdog_repos(tmp_path)

    (remote_actor / "README.md").write_text("remote readme\n", encoding="utf-8")
    _git(remote_actor, "add", "README.md")
    _git(remote_actor, "commit", "-m", "Remote README change")
    _git(remote_actor, "push", "origin", "main")

    (local / "README.md").write_text("local readme\n", encoding="utf-8")
    _git(local, "add", "README.md")
    _git(local, "commit", "-m", "Local README change")

    (local / STATUS_RELATIVE).write_text(
        json.dumps({"timestamp": "2026-12-31T20:05:00+00:00"}, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="README.md"):
        publish_status(local, local / STATUS_RELATIVE)

    assert not rebase_in_progress(local)


def test_run_once_records_squeue_and_push_failures_without_crashing(tmp_path: Path, monkeypatch):
    _origin, local, _remote_actor = _init_watchdog_repos(tmp_path)

    def broken_squeue(repo, user):
        raise RuntimeError("slurmctld unreachable")

    def broken_push(*args, **kwargs):
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(watchdog_mod, "parse_squeue", broken_squeue)
    monkeypatch.setattr(watchdog_mod, "publish_status", broken_push)

    args = parse_args(["--once", "--push", "--enable-commands"])
    status = run_once(args, local)

    kinds = {problem["kind"] for problem in status["problems"]}
    assert "squeue_error" in kinds
    assert "git_push_error" in kinds
    assert status["squeue_ok"] is False

    saved_status = json.loads((local / STATUS_RELATIVE).read_text(encoding="utf-8"))
    saved_hb = json.loads((local / HEARTBEAT_RELATIVE).read_text(encoding="utf-8"))
    assert "git_push_error" in {p["kind"] for p in saved_status["problems"]}
    assert saved_hb["last_cycle_ok"] is False
    assert "network unreachable" in saved_hb["last_error"]


def test_deferred_sweep_stays_pending_when_jobs_running(tmp_path: Path, monkeypatch):
    _origin, local, _remote_actor = _init_watchdog_repos(tmp_path)
    (local / QUEUE_RELATIVE).write_text(
        json.dumps(
            {
                "commands": [
                    {
                        "id": "wait-cmd-1",
                        "template": "run_sweep",
                        "params": {
                            "model": "Qwen/Qwen3-0.6B",
                            "modes": ["all-hot"],
                            "allow_parallel": False,
                        },
                        "requested_at": "2026-12-31T20:00:00+00:00",
                        "status": "pending",
                    }
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        watchdog_mod,
        "parse_squeue",
        lambda repo, user: [{"job_id": "99", "name": "live-job", "state": "RUNNING", "elapsed": "1:00", "node": "lambda1", "reason": "None", "partition": "all"}],
    )
    args = parse_args(["--once", "--enable-commands"])
    run_once(args, local)

    queue_after = json.loads((local / QUEUE_RELATIVE).read_text(encoding="utf-8"))
    assert queue_after["commands"][0]["status"] == "pending"


def test_heartbeat_defaults_and_loop_survives_unexpected_exception(tmp_path: Path, monkeypatch):
    args = parse_args([])
    assert args.heartbeat_seconds == DEFAULT_HEARTBEAT_SECONDS == 5 * 60
    assert args.heartbeat_path == HEARTBEAT_RELATIVE

    _origin, local, _remote_actor = _init_watchdog_repos(tmp_path)
    clock = {"now": 0.0}
    calls = {"cycles": 0, "heartbeats": 0}

    def fake_monotonic():
        return clock["now"]

    def fake_sleep(seconds):
        clock["now"] += seconds

    def flaky_run_once(a, r, *, force_heartbeat_push=True):
        calls["cycles"] += 1
        if calls["cycles"] == 1:
            raise RuntimeError("boom in cycle 1")
        return {"timestamp": "2027-01-01T12:00:00+00:00", "problems": []}

    def tracked_heartbeat(a, r, **kwargs):
        calls["heartbeats"] += 1
        return run_heartbeat(a, r, **kwargs)

    monkeypatch.setattr(watchdog_mod, "run_once", flaky_run_once)
    monkeypatch.setattr(watchdog_mod, "run_heartbeat", tracked_heartbeat)

    loop_args = parse_args(["--interval-seconds", "1200", "--heartbeat-seconds", "300", "--dry-run"])
    run_loop(
        loop_args,
        local,
        max_cycles=2,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    )

    assert calls["cycles"] == 2
    assert calls["heartbeats"] == 3
    hb = json.loads((local / HEARTBEAT_RELATIVE).read_text(encoding="utf-8"))
    assert hb["timestamp"]
    assert hb["heartbeat_seconds"] == 300


def test_run_once_survives_command_execution_and_malformed_queue_errors(tmp_path: Path, monkeypatch):
    _origin, local, _remote_actor = _init_watchdog_repos(tmp_path)
    monkeypatch.setattr(watchdog_mod, "parse_squeue", lambda repo, user: [])

    # 1. Malformed JSON in command_queue.json must not crash or overwrite the file.
    (local / QUEUE_RELATIVE).write_text("{not valid json", encoding="utf-8")
    args = parse_args(["--once", "--enable-commands"])
    status = run_once(args, local)
    assert "queue_read_error" in {p["kind"] for p in status["problems"]}
    assert (local / QUEUE_RELATIVE).read_text(encoding="utf-8") == "{not valid json"

    # 2. Popen failure during command launch must record error and not raise.
    (local / QUEUE_RELATIVE).write_text(
        json.dumps(
            {
                "commands": [
                    {
                        "id": "exec-fail-1",
                        "template": "run_sweep",
                        "params": {
                            "model": "Qwen/Qwen3-0.6B",
                            "modes": ["all-hot"],
                            "allow_parallel": False,
                        },
                        "requested_at": "2027-01-01T12:00:00+00:00",
                        "status": "pending",
                    }
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    def broken_popen(*a, **kw):
        raise OSError("cannot spawn process")

    monkeypatch.setattr(watchdog_mod.subprocess, "Popen", broken_popen)
    status2 = run_once(args, local)
    assert "command_execution_error" in {p["kind"] for p in status2["problems"]}
    queue_after = json.loads((local / QUEUE_RELATIVE).read_text(encoding="utf-8"))
    assert queue_after["commands"][0]["status"] == "failed"


def test_finished_result_json_pushed_between_cycles_and_partial_skipped(tmp_path: Path, monkeypatch):
    _origin, local, remote_actor = _init_watchdog_repos(tmp_path)
    monkeypatch.setattr(watchdog_mod, "parse_squeue", lambda repo, user: [])

    args = parse_args(["--once", "--push", "--pull"])

    # Cycle 1: baseline status push with no result files yet.
    run_once(args, local)

    # Between cycles, a finished result JSON plus partial/incomplete/log files appear.
    result_dir = local / "experiments/results/queue_Qwen3-0.6B_temp0p7_warm1024_cold0"
    result_dir.mkdir(parents=True, exist_ok=True)

    finished_path = result_dir / "main_all_hot.json"
    finished_payload = {
        "selected_sessions": 200,
        "completed_sessions": 200,
        "accuracy_exact_match": 0.45,
        "accuracy": {"accuracy_exact_match": 0.45, "exact_matches": 90, "scored_sessions": 200},
        "termination": {"status": "completed", "timed_out": False},
        "validation": {"passed": True, "errors": []},
    }
    finished_path.write_text(json.dumps(finished_payload, indent=2) + "\n", encoding="utf-8")

    partial_invalid = result_dir / "main_mixed_int8.json"
    partial_invalid.write_text('{"selected_sessions": 200, "completed_sessions": 1', encoding="utf-8")

    missing_accuracy = result_dir / "main_mixed_int4.json"
    missing_accuracy.write_text(
        json.dumps(
            {
                "selected_sessions": 200,
                "completed_sessions": 200,
                "termination": {"status": "completed", "timed_out": False},
                "validation": {"passed": True},
            }
        ),
        encoding="utf-8",
    )

    log_file = result_dir / "main_all_hot.log"
    log_file.write_text("verbose training log\n", encoding="utf-8")

    state_file = result_dir / "sweep_state.json"
    state_file.write_text(json.dumps(finished_payload), encoding="utf-8")

    # Cycle 2: must commit and push only the finished result JSON (even without force_heartbeat_push).
    run_once(args, local, force_heartbeat_push=False)

    _git(remote_actor, "pull", "--rebase", "origin", "main")
    remote_dir = remote_actor / "experiments/results/queue_Qwen3-0.6B_temp0p7_warm1024_cold0"
    assert (remote_dir / "main_all_hot.json").is_file()
    pushed_data = json.loads((remote_dir / "main_all_hot.json").read_text(encoding="utf-8"))
    assert pushed_data["accuracy_exact_match"] == 0.45
    assert not (remote_dir / "main_mixed_int8.json").exists()
    assert not (remote_dir / "main_mixed_int4.json").exists()
    assert not (remote_dir / "main_all_hot.log").exists()
    assert not (remote_dir / "sweep_state.json").exists()


def test_oversized_result_skipped_and_scan_error_survives(tmp_path: Path, monkeypatch):
    _origin, local, remote_actor = _init_watchdog_repos(tmp_path)
    monkeypatch.setattr(watchdog_mod, "parse_squeue", lambda repo, user: [])

    result_dir = local / "experiments/results/queue_Qwen3-1.7B_temp0p7_warm1024_cold0"
    result_dir.mkdir(parents=True, exist_ok=True)
    big_result = result_dir / "main_all_hot.json"
    big_result.write_text(
        json.dumps(
            {
                "selected_sessions": 200,
                "completed_sessions": 200,
                "accuracy_exact_match": 0.775,
                "termination": {"status": "completed", "timed_out": False},
                "validation": {"passed": True},
            }
        )
        + (" " * 512),
        encoding="utf-8",
    )

    monkeypatch.setattr(watchdog_mod, "MAX_COMMIT_FILE_BYTES", 256)
    assert watchdog_mod.is_publishable_result_json(big_result) is False

    # A failure during result scanning must not kill the cycle or block status push.
    def failing_scan(*a, **kw):
        raise RuntimeError("disk hiccup")

    monkeypatch.setattr(watchdog_mod, "find_uncommitted_finished_results", failing_scan)
    args = parse_args(["--once", "--push", "--pull"])
    status = run_once(args, local)
    assert "result_scan_error" in {p["kind"] for p in status["problems"]}
    _git(remote_actor, "pull", "--rebase", "origin", "main")
    assert not (remote_actor / "experiments/results/queue_Qwen3-1.7B_temp0p7_warm1024_cold0/main_all_hot.json").exists()


def _write_complete_result(path: Path, *, selected_sessions: int = 200, accuracy: float = 0.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "selected_sessions": selected_sessions,
                "completed_sessions": selected_sessions,
                "accuracy_exact_match": accuracy,
                "accuracy": {
                    "accuracy_exact_match": accuracy,
                    "exact_matches": int(selected_sessions * accuracy),
                    "scored_sessions": selected_sessions,
                },
                "termination": {"status": "completed", "timed_out": False},
                "validation": {"passed": True, "errors": []},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def test_completion_marking_publishes_and_marks_done_in_one_cycle(tmp_path: Path, monkeypatch):
    _origin, local, remote_actor = _init_watchdog_repos(tmp_path)
    monkeypatch.setattr(watchdog_mod, "parse_squeue", lambda repo, user: [])
    monkeypatch.setattr(watchdog_mod, "active_local_sweep_dirs", lambda dirs: set())

    running_queue = {
        "commands": [
            {
                "id": "sweep-done-test",
                "template": "run_sweep",
                "params": {
                    "model": "Qwen/Qwen3-0.6B",
                    "branches": ["main"],
                    "modes": ["all-hot", "mixed-int8"],
                    "temperatures": [0.5],
                    "warm_pool_blocks": [1024],
                    "cold_pool_blocks": 0,
                    "max_sessions": 200,
                    "allow_parallel": False,
                },
                "requested_at": "2027-01-01T10:00:00+00:00",
                "started_at": "2027-01-01T10:05:00+00:00",
                "status": "running",
                "outcome": "campaign launched",
            }
        ]
    }
    (local / QUEUE_RELATIVE).write_text(json.dumps(running_queue, indent=2) + "\n", encoding="utf-8")
    _git(local, "add", str(QUEUE_RELATIVE))
    _git(local, "commit", "-m", "Add running sweep command")
    _git(local, "push", "origin", "main")

    # Both result JSONs finish on disk (uncommitted).
    rdir = local / "experiments/results/queue_Qwen3-0.6B_temp0p5_warm1024_cold0"
    _write_complete_result(rdir / "main_all_hot.json", selected_sessions=200, accuracy=0.41)
    _write_complete_result(rdir / "main_mixed_int8.json", selected_sessions=200, accuracy=0.42)

    args = parse_args(["--once", "--push", "--pull", "--enable-commands"])
    status = run_once(args, local)

    # Results must be published and command marked done with finished_at and summary.
    cmd_after = json.loads((local / QUEUE_RELATIVE).read_text(encoding="utf-8"))["commands"][0]
    assert cmd_after["status"] == "done"
    assert cmd_after["finished_at"]
    assert "2/2" in cmd_after["outcome"]
    assert "published" in cmd_after["outcome"]

    _git(remote_actor, "pull", "--rebase", "origin", "main")
    remote_queue = json.loads((remote_actor / QUEUE_RELATIVE).read_text(encoding="utf-8"))
    assert remote_queue["commands"][0]["status"] == "done"
    assert (remote_actor / "experiments/results/queue_Qwen3-0.6B_temp0p5_warm1024_cold0/main_all_hot.json").is_file()
    assert (remote_actor / "experiments/results/queue_Qwen3-0.6B_temp0p5_warm1024_cold0/main_mixed_int8.json").is_file()
    assert any(
        entry.get("id") == "sweep-done-test" and entry.get("outcome") == "done" and entry.get("finished_at")
        for entry in status["command_history"]
    )


def test_completion_marking_waits_when_job_running_or_unpublished(tmp_path: Path, monkeypatch):
    _origin, local, _remote_actor = _init_watchdog_repos(tmp_path)
    monkeypatch.setattr(watchdog_mod, "active_local_sweep_dirs", lambda dirs: set())

    running_queue = {
        "commands": [
            {
                "id": "sweep-wait-test",
                "template": "run_sweep",
                "params": {
                    "model": "Qwen/Qwen3-0.6B",
                    "branches": ["main"],
                    "modes": ["all-hot"],
                    "temperatures": [0.5],
                    "warm_pool_blocks": [1024],
                    "cold_pool_blocks": 0,
                    "max_sessions": 200,
                    "allow_parallel": False,
                },
                "requested_at": "2027-01-01T10:00:00+00:00",
                "started_at": "2027-01-01T10:05:00+00:00",
                "status": "running",
                "outcome": "campaign launched",
            }
        ]
    }
    (local / QUEUE_RELATIVE).write_text(json.dumps(running_queue, indent=2) + "\n", encoding="utf-8")

    # 1. Active Slurm job keeps command running even with no result yet.
    monkeypatch.setattr(
        watchdog_mod,
        "parse_squeue",
        lambda repo, user: [
            {
                "job_id": "42",
                "name": "q-Qwen3-0.6B-all-hot-t0p5-w1024",
                "state": "RUNNING",
                "elapsed": "5:00",
                "node": "lambda1",
                "reason": "None",
                "partition": "all",
            }
        ],
    )
    args = parse_args(["--once", "--enable-commands"])
    run_once(args, local)
    cmd = json.loads((local / QUEUE_RELATIVE).read_text(encoding="utf-8"))["commands"][0]
    assert cmd["status"] == "running"

    # 2. Job disappears and result exists on disk, but push fails -> stays running (awaiting publish).
    rdir = local / "experiments/results/queue_Qwen3-0.6B_temp0p5_warm1024_cold0"
    _write_complete_result(rdir / "main_all_hot.json")
    monkeypatch.setattr(watchdog_mod, "parse_squeue", lambda repo, user: [])
    monkeypatch.setattr(
        watchdog_mod,
        "publish_status",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("push rejected")),
    )
    push_args = parse_args(["--once", "--push", "--enable-commands"])
    run_once(push_args, local)
    cmd2 = json.loads((local / QUEUE_RELATIVE).read_text(encoding="utf-8"))["commands"][0]
    assert cmd2["status"] == "running"
    assert "awaiting publish" in cmd2["outcome"]


def test_completion_marking_marks_failed_when_no_jobs_and_missing_results(tmp_path: Path, monkeypatch):
    _origin, local, _remote_actor = _init_watchdog_repos(tmp_path)
    monkeypatch.setattr(watchdog_mod, "parse_squeue", lambda repo, user: [])
    monkeypatch.setattr(watchdog_mod, "active_local_sweep_dirs", lambda dirs: set())

    # Includes: (1) partial feature-branch sweep, (2) legacy load150 completed sweep.
    queue_payload = {
        "commands": [
            {
                "id": "partial-branches",
                "template": "run_sweep",
                "params": {
                    "model": "Qwen/Qwen3-0.6B",
                    "branches": ["feature/cold-cpu-restore", "feature/shared-warm-prefix"],
                    "modes": ["mixed-int8"],
                    "temperatures": [0.7],
                    "warm_pool_blocks": [1024],
                    "cold_pool_blocks": 0,
                    "max_sessions": 200,
                    "allow_parallel": False,
                },
                "started_at": "2027-01-01T10:00:00+00:00",
                "status": "running",
                "outcome": "campaign launched",
            },
            {
                "id": "legacy-load150",
                "template": "run_sweep",
                "params": {
                    "model": "Qwen/Qwen3-0.6B",
                    "branches": ["main"],
                    "modes": ["all-hot"],
                    "temperatures": [0.0],
                    "warm_pool_blocks": [1024],
                    "cold_pool_blocks": 0,
                    "max_sessions": 150,
                    "allow_parallel": False,
                },
                "started_at": "2027-01-01T11:00:00+00:00",
                "status": "running",
                "outcome": "campaign launched",
            },
        ]
    }
    (local / QUEUE_RELATIVE).write_text(json.dumps(queue_payload, indent=2) + "\n", encoding="utf-8")

    # Only 1 of 2 feature branches completed; legacy load150 wrote to non-suffixed dir with selected_sessions=150.
    _write_complete_result(
        local / "experiments/results/queue_Qwen3-0.6B_temp0p7_warm1024_cold0/feature_cold-cpu-restore_mixed_int8.json",
        selected_sessions=200,
    )
    _write_complete_result(
        local / "experiments/results/queue_Qwen3-0.6B_temp0p0_warm1024_cold0/main_all_hot.json",
        selected_sessions=150,
    )

    args = parse_args(["--once", "--enable-commands"])
    run_once(args, local)
    cmds = {
        c["id"]: c
        for c in json.loads((local / QUEUE_RELATIVE).read_text(encoding="utf-8"))["commands"]
    }
    assert cmds["partial-branches"]["status"] == "failed"
    assert cmds["partial-branches"]["finished_at"]
    assert "feature/shared-warm-prefix" in cmds["partial-branches"]["outcome"]
    assert cmds["legacy-load150"]["status"] == "done"
    assert cmds["legacy-load150"]["finished_at"]


def test_threshold_validation_passthrough_and_directory_naming(tmp_path: Path):
    # Defaults remain 0.70/0.55 and omit threshold suffix for backward compatibility.
    default_params, err = normalize_sweep_params(
        {"model": "Qwen/Qwen3-0.6B", "modes": ["mixed-int8"]}
    )
    assert err == "" and default_params is not None
    assert default_params["start_threshold"] == pytest.approx(0.70)
    assert default_params["stop_threshold"] == pytest.approx(0.55)
    default_jobs = build_sweep_jobs(tmp_path, default_params)
    assert Path(default_jobs[0]["result_dir"]).name == "queue_Qwen3-0.6B_temp0p0_warm1024_cold0"
    assert default_jobs[0]["argv"][default_jobs[0]["argv"].index("--demotion-start-utilization") + 1] == "0.70"
    assert default_jobs[0]["argv"][default_jobs[0]["argv"].index("--demotion-stop-utilization") + 1] == "0.55"

    # Write a complete default result and verify custom thresholds do NOT collide or skip.
    _write_complete_result(Path(default_jobs[0]["result_json"]))

    low_params, err = normalize_sweep_params(
        {
            "model": "Qwen/Qwen3-0.6B",
            "modes": ["mixed-int8"],
            "start_threshold": 0.6,
            "stop_threshold": 0.45,
        }
    )
    assert err == "" and low_params is not None
    low_jobs = build_sweep_jobs(tmp_path, low_params)
    assert Path(low_jobs[0]["result_dir"]).name == "queue_Qwen3-0.6B_temp0p0_warm1024_cold0_start060_stop045"
    assert low_jobs[0]["skip_existing"] is False
    assert low_jobs[0]["argv"][low_jobs[0]["argv"].index("--demotion-start-utilization") + 1] == "0.60"
    assert low_jobs[0]["argv"][low_jobs[0]["argv"].index("--demotion-stop-utilization") + 1] == "0.45"

    high_params, err = normalize_sweep_params(
        {
            "model": "Qwen/Qwen3-1.7B",
            "modes": ["mixed-int8"],
            "branches": ["feature/recency-window"],
            "start_threshold": 0.8,
            "stop_threshold": 0.65,
        }
    )
    assert err == "" and high_params is not None
    high_jobs = build_sweep_jobs(tmp_path, high_params)
    assert Path(high_jobs[0]["result_dir"]).name == "queue_Qwen3-1.7B_temp0p0_warm1024_cold0_start080_stop065"
    assert high_jobs[0]["argv"][high_jobs[0]["argv"].index("--demotion-start-utilization") + 1] == "0.80"
    assert high_jobs[0]["argv"][high_jobs[0]["argv"].index("--demotion-stop-utilization") + 1] == "0.65"

    # Boundary values [0.3, 0.95] accepted.
    bound_params, err = normalize_sweep_params(
        {
            "model": "Qwen/Qwen3-0.6B",
            "modes": ["mixed-int8"],
            "start_threshold": 0.95,
            "stop_threshold": 0.3,
        }
    )
    assert err == "" and bound_params is not None

    # Invalid thresholds rejected.
    invalid_cases = [
        {"start_threshold": 0.29, "stop_threshold": 0.2},
        {"start_threshold": 0.96, "stop_threshold": 0.5},
        {"start_threshold": 0.7, "stop_threshold": 0.29},
        {"start_threshold": 0.7, "stop_threshold": 0.96},
        {"start_threshold": 0.6, "stop_threshold": 0.6},
        {"start_threshold": 0.5, "stop_threshold": 0.6},
        {"start_threshold": True, "stop_threshold": 0.5},
        {"start_threshold": float("nan"), "stop_threshold": 0.5},
        {"start_threshold": "0.7", "stop_threshold": 0.5},
    ]
    for bad in invalid_cases:
        res, err_msg = normalize_sweep_params(
            {"model": "Qwen/Qwen3-0.6B", "modes": ["mixed-int8"], **bad}
        )
        assert res is None and err_msg, f"expected rejection for {bad}"


def test_seed_validation_and_directory_naming(tmp_path: Path):
    base_params, err = normalize_sweep_params(
        {"model": "Qwen/Qwen3-0.6B", "modes": ["mixed-int8"], "temperatures": [0.7]}
    )
    assert err == "" and base_params is not None
    assert base_params["seed"] is None
    base_jobs = build_sweep_jobs(tmp_path, base_params)
    assert "--seed" not in base_jobs[0]["argv"]
    _write_complete_result(Path(base_jobs[0]["result_json"]))

    # Intentional repeat with seed=42 gets its own directory and is NOT skipped.
    seed42_params, err = normalize_sweep_params(
        {
            "model": "Qwen/Qwen3-0.6B",
            "modes": ["mixed-int8"],
            "temperatures": [0.7],
            "seed": 42,
        }
    )
    assert err == "" and seed42_params is not None
    assert seed42_params["seed"] == 42
    seed42_jobs = build_sweep_jobs(tmp_path, seed42_params)
    assert Path(seed42_jobs[0]["result_dir"]).name == "queue_Qwen3-0.6B_temp0p7_warm1024_cold0_seed42"
    assert seed42_jobs[0]["skip_existing"] is False
    assert seed42_jobs[0]["argv"][seed42_jobs[0]["argv"].index("--seed") + 1] == "42"

    # Explicit seed=0 also reflected in dir name and forwarded to feature-branch sweep.
    seed0_params, err = normalize_sweep_params(
        {
            "model": "Qwen/Qwen3-0.6B",
            "modes": ["mixed-int8"],
            "branches": ["feature/shared-warm-prefix"],
            "temperatures": [0.7],
            "seed": 0,
        }
    )
    assert err == "" and seed0_params is not None
    seed0_jobs = build_sweep_jobs(tmp_path, seed0_params)
    assert Path(seed0_jobs[0]["result_dir"]).name == "queue_Qwen3-0.6B_temp0p7_warm1024_cold0_seed0"
    assert seed0_jobs[0]["argv"][seed0_jobs[0]["argv"].index("--seed") + 1] == "0"

    # Invalid seeds rejected.
    for bad_seed in (True, False, 1.5, "42", -1):
        res, err_msg = normalize_sweep_params(
            {"model": "Qwen/Qwen3-0.6B", "modes": ["mixed-int8"], "seed": bad_seed}
        )
        assert res is None and err_msg, f"expected rejection for seed={bad_seed!r}"


def test_max_sessions_cap_raised_to_300_and_distinct_dirs(tmp_path: Path):
    for valid_n in (1, 150, 200, 250, 300):
        params, err = normalize_sweep_params(
            {"model": "Qwen/Qwen3-0.6B", "modes": ["all-hot"], "max_sessions": valid_n}
        )
        assert err == "" and params is not None
        assert params["max_sessions"] == valid_n

    for bad_n in (0, -5, 301, 500, True, "250"):
        res, err = normalize_sweep_params(
            {"model": "Qwen/Qwen3-0.6B", "modes": ["all-hot"], "max_sessions": bad_n}
        )
        assert res is None and err

    # Verify load 250 and 300 get distinct dirs and never collide with 200 or each other.
    p200, _ = normalize_sweep_params({"model": "Qwen/Qwen3-0.6B", "modes": ["all-hot"], "max_sessions": 200})
    p250, _ = normalize_sweep_params({"model": "Qwen/Qwen3-0.6B", "modes": ["all-hot"], "max_sessions": 250})
    p300, _ = normalize_sweep_params({"model": "Qwen/Qwen3-0.6B", "modes": ["all-hot"], "max_sessions": 300})
    assert p200 and p250 and p300
    d200 = Path(build_sweep_jobs(tmp_path, p200)[0]["result_dir"]).name
    d250 = Path(build_sweep_jobs(tmp_path, p250)[0]["result_dir"]).name
    d300 = Path(build_sweep_jobs(tmp_path, p300)[0]["result_dir"]).name
    assert d200 == "queue_Qwen3-0.6B_temp0p0_warm1024_cold0"
    assert d250 == "queue_Qwen3-0.6B_temp0p0_warm1024_cold0_s250"
    assert d300 == "queue_Qwen3-0.6B_temp0p0_warm1024_cold0_s300"
    assert len({d200, d250, d300}) == 3


