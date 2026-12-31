from pathlib import Path

from experiments.scripts.watchdog import (
    build_sweep_jobs,
    identified_campaign_command,
    parse_args,
    result_is_complete,
    status_fingerprint,
    template_definitions,
    validate_command,
    normalize_sweep_params,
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
