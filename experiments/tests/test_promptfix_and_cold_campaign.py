from pathlib import Path

from experiments.scripts.run_cold_campaign import parse_args as parse_cold_args
from experiments.scripts.run_cold_campaign import result_json_is_complete
from experiments.scripts.run_promptfix_and_cold_campaign import (
    BRANCH_FEATURE_BRANCHES,
    BRANCH_SUFFIX,
    COLD_RESULTS_RELATIVE,
    PROMPTFIX_SUFFIX,
    TEMP_RESULTS_RELATIVE,
    branch_command,
    cold_command,
    cold_results_root,
    parse_args,
    planned_branch_json,
    planned_temperature_jobs,
    promptfix_command,
    promptfix_result_dirs,
    publishable_paths,
    temperature_json_is_complete,
    temperature_replay_command,
    temp_results_root,
)


def test_combined_defaults_keep_promptfix_and_cold_results_separate(tmp_path):
    args = parse_args(["--dry-run", "--account", "proj-27w"])
    assert args.push_results is False
    assert args.publish_every == 1
    dirs = promptfix_result_dirs(tmp_path)
    assert [path.name for path in dirs] == [
        "gsm8k_multiturn_promptfix",
        "gsm8k_multiturn_warm512_promptfix",
        "gsm8k_multiturn_warm1536_promptfix",
    ]
    assert all("Qwen3-1.7B" not in path.name for path in dirs)
    assert cold_results_root(tmp_path, None) == (tmp_path / COLD_RESULTS_RELATIVE)
    assert parse_args(["--push-results"]).push_results is True
    assert parse_args([]).temperatures == []
    assert parse_args([]).with_temperature is False
    assert parse_args([]).with_branches is False
    assert planned_branch_json(parse_args(["--dry-run"]), tmp_path) == []


def test_inner_commands_reuse_existing_launchers(tmp_path):
    args = parse_args(
        [
            "--dry-run",
            "--account",
            "proj-27w",
            "--exclude",
            "lambda2",
            "--constraint",
            "gpu_mem:12GB",
            "--max-parallel-jobs",
            "3",
            "--push-results",
        ]
    )
    promptfix = promptfix_command(args, tmp_path)
    cold = cold_command(args, tmp_path)
    assert promptfix[1].endswith("run_multiturn_campaigns.py")
    assert promptfix[promptfix.index("--branches") + 1] == "main"
    assert promptfix[promptfix.index("--model") + 1] == "Qwen/Qwen3-0.6B"
    assert promptfix[promptfix.index("--result-suffix") + 1] == PROMPTFIX_SUFFIX
    assert "--push-results" not in promptfix
    assert "--dry-run" in promptfix
    assert cold[1].endswith("run_cold_campaign.py")
    assert cold[cold.index("--results-root") + 1] == str(
        tmp_path / COLD_RESULTS_RELATIVE
    )
    assert "--dry-run" in cold
    assert "lambda2" in promptfix
    assert "gpu_mem:12GB" in cold


def test_publishable_paths_include_finished_json_and_logs(tmp_path):
    args = parse_args(["--max-sessions", "2"])
    result_dir = promptfix_result_dirs(tmp_path)[0]
    result_dir.mkdir(parents=True)
    json_path = result_dir / "main_all_hot.json"
    json_path.write_text(
        """
        {
          "model": "Qwen/Qwen3-0.6B",
          "kv_mode": "all-hot",
          "warm_dtype": null,
          "completed_sessions": 2,
          "selected_sessions": 2,
          "evicted_sessions": 0,
          "accuracy_exact_match": 0.5,
          "accuracy": {
            "n_exact_match": 1,
            "n_completed_scored": 2,
            "n_parse_failures": 0
          },
          "termination": {"status": "completed", "timed_out": false},
          "validation": {"passed": true}
        }
        """,
        encoding="utf-8",
    )
    log_path = json_path.with_suffix(".log")
    log_path.write_text("finished\n", encoding="utf-8")
    summary = result_dir / "SUMMARY.md"
    summary.write_text("# summary\n", encoding="utf-8")
    paths = publishable_paths(args, tmp_path, summary)
    relative = {str(path) for path in paths}
    assert "experiments/results/gsm8k_multiturn_promptfix/main_all_hot.json" in relative
    assert "experiments/results/gsm8k_multiturn_promptfix/main_all_hot.log" in relative
    assert "experiments/results/gsm8k_multiturn_promptfix/SUMMARY.md" in relative


def test_cold_complete_json_can_be_skipped(tmp_path):
    path = tmp_path / "mixed_int8.json"
    path.write_text(
        """
        {
          "model": "Qwen/Qwen3-0.6B",
          "completed_sessions": 200,
          "selected_sessions": 200,
          "termination": {"status": "completed", "timed_out": false},
          "validation": {"passed": true}
        }
        """,
        encoding="utf-8",
    )
    assert result_json_is_complete(
        path, model="Qwen/Qwen3-0.6B", max_sessions=200
    )
    assert parse_cold_args(["--no-skip-existing"]).no_skip_existing is True
    assert parse_cold_args([]).no_skip_existing is False


def test_temperature_stage_is_optional_and_covers_mixed_modes(tmp_path):
    default_args = parse_args(["--dry-run"])
    assert planned_temperature_jobs(default_args, tmp_path) == []

    args = parse_args(["--with-temperature", "--dry-run"])
    jobs = planned_temperature_jobs(args, tmp_path)
    assert args.temperatures == [0.0, 0.7]
    assert len(jobs) == 12
    assert temp_results_root(tmp_path, None) == tmp_path / TEMP_RESULTS_RELATIVE
    models = {model for model, _mode, _kv, _dtype, _temperature, _path in jobs}
    modes = {mode for _model, mode, _kv, _dtype, _temperature, _path in jobs}
    assert models == {"Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"}
    assert modes == {"all-hot", "mixed-int8", "mixed-int4"}
    for model, mode_name, kv_mode, warm_dtype, temperature, path in jobs:
        assert path.parent.parent == tmp_path / TEMP_RESULTS_RELATIVE
        command = temperature_replay_command(
            args,
            tmp_path,
            model=model,
            kv_mode=kv_mode,
            warm_dtype=warm_dtype,
            temperature=temperature,
            result_json=path,
        )
        assert command[command.index("--kv-mode") + 1] == kv_mode
        assert command[command.index("--temperature") + 1] == f"{temperature:g}"
        assert command[command.index("--cold-pool-blocks") + 1] == "0"
        assert "promptfix_temp" in str(path)
        if mode_name == "all-hot":
            assert "--warm-pool-blocks" not in command
        else:
            assert command[command.index("--warm-pool-blocks") + 1] == "1024"
            assert command[command.index("--warm-dtype") + 1] == warm_dtype

    explicit = parse_args(["--temperatures", "0.0", "0.7"])
    assert explicit.with_temperature is True
    assert len(planned_temperature_jobs(explicit, tmp_path)) == 12


def test_push_results_covers_mixed_temperature_json(tmp_path):
    args = parse_args(["--with-temperature", "--max-sessions", "2"])
    jobs = planned_temperature_jobs(args, tmp_path)
    mixed = next(
        job
        for job in jobs
        if job[0] == "Qwen/Qwen3-0.6B" and job[1] == "mixed-int8" and job[4] == 0.7
    )
    _model, _mode, kv_mode, warm_dtype, temperature, path = mixed
    path.parent.mkdir(parents=True)
    path.write_text(
        """
        {
          "model": "Qwen/Qwen3-0.6B",
          "kv_mode": "mixed",
          "warm_dtype": "int8",
          "temperature": 0.7,
          "completed_sessions": 2,
          "selected_sessions": 2,
          "termination": {"status": "completed", "timed_out": false},
          "validation": {"passed": true}
        }
        """,
        encoding="utf-8",
    )
    log_path = path.with_suffix(".log")
    log_path.write_text("finished\n", encoding="utf-8")
    assert temperature_json_is_complete(
        path,
        model="Qwen/Qwen3-0.6B",
        kv_mode=kv_mode,
        warm_dtype=warm_dtype,
        temperature=temperature,
        max_sessions=2,
    )
    summary = tmp_path / "SUMMARY.md"
    summary.write_text("# summary\n", encoding="utf-8")
    relative = {str(item) for item in publishable_paths(args, tmp_path, summary)}
    assert (
        "experiments/results/promptfix_temp/Qwen_Qwen3-0.6B/mixed_int8_temp0p7.json"
        in relative
    )
    assert (
        "experiments/results/promptfix_temp/Qwen_Qwen3-0.6B/mixed_int8_temp0p7.log"
        in relative
    )


def test_branch_stage_is_optional_and_uses_new_promptfix_dirs(tmp_path):
    default_args = parse_args(["--dry-run"])
    assert planned_branch_json(default_args, tmp_path) == []

    args = parse_args(["--with-branches", "--dry-run"])
    jobs = planned_branch_json(args, tmp_path)
    assert args.branch_models == ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]
    assert args.branch_warm_pools == [1024]
    assert len(jobs) == 24
    branches = {branch for _model, branch, _path in jobs}
    models = {model for model, _branch, _path in jobs}
    assert branches == set(BRANCH_FEATURE_BRANCHES)
    assert "main" not in branches
    assert models == {"Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"}
    for model, branch, path in jobs:
        assert BRANCH_SUFFIX in path.parent.name
        assert "promptfix_branches" in str(path)
        assert path.name.startswith(branch.replace("/", "_"))
        if model == "Qwen/Qwen3-1.7B":
            assert "Qwen_Qwen3-1.7B" in path.parent.name

    command = branch_command(args, tmp_path, "Qwen/Qwen3-1.7B")
    assert command[1].endswith("run_multiturn_campaigns.py")
    assert command[command.index("--result-suffix") + 1] == BRANCH_SUFFIX
    assert "--overlay-prompt-fix" in command
    assert command[command.index("--campaigns") + 1] == "finish-1024"
    assert "uniform-int8" not in command
    assert "main" not in command[command.index("--branches") + 1 :]
    for branch in BRANCH_FEATURE_BRANCHES:
        assert branch in command


def test_push_results_covers_branch_json(tmp_path):
    args = parse_args(["--with-branches", "--max-sessions", "2"])
    jobs = planned_branch_json(args, tmp_path)
    model, _branch, path = next(
        job
        for job in jobs
        if job[0] == "Qwen/Qwen3-0.6B"
        and job[1] == "feature/cold-cpu-restore"
        and job[2].name.endswith("mixed_int8.json")
    )
    path.parent.mkdir(parents=True)
    path.write_text(
        """
        {
          "model": "Qwen/Qwen3-0.6B",
          "completed_sessions": 2,
          "selected_sessions": 2,
          "termination": {"status": "completed", "timed_out": false},
          "validation": {"passed": true}
        }
        """,
        encoding="utf-8",
    )
    path.with_suffix(".log").write_text("finished\n", encoding="utf-8")
    summary = tmp_path / "SUMMARY.md"
    summary.write_text("# summary\n", encoding="utf-8")
    relative = {str(item) for item in publishable_paths(args, tmp_path, summary)}
    expected = str(path.relative_to(tmp_path))
    assert expected in relative
    assert expected.replace(".json", ".log") in relative
    assert model == "Qwen/Qwen3-0.6B"
