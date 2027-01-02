from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from experiments.scripts.run_multiturn_branch_sweep import (
    ALL_HOT,
    DEFAULT_MODEL,
    LAMBDA_MAX_PARALLEL_JOBS,
    LAMBDA_PROJECT_ACCOUNT,
    MODE_BY_NAME,
    default_max_parallel_jobs,
    default_result_dir_for_model,
    default_slurm_account,
    copy_missing_vllm_files,
    enable_feature_temperature_support,
    infer_source_repo,
    link_runtime_inputs,
    overlay_prompt_fix,
    parse_args,
    replay_command,
    srun_command,
    validate_result_payload,
)
from experiments.scripts.run_multiturn_campaigns import (
    default_campaigns,
    parse_args as parse_campaign_args,
    sweep_command,
    write_results_summary,
)


def test_lambda_defaults_use_project_account_and_three_jobs(monkeypatch):
    monkeypatch.setattr(
        "experiments.scripts.run_multiturn_branch_sweep.on_lambda_cluster",
        lambda: True,
    )
    monkeypatch.delenv("SLURM_ACCOUNT", raising=False)
    assert default_slurm_account() == LAMBDA_PROJECT_ACCOUNT
    assert default_max_parallel_jobs(LAMBDA_PROJECT_ACCOUNT) == LAMBDA_MAX_PARALLEL_JOBS
    args = parse_args([])
    assert args.account == LAMBDA_PROJECT_ACCOUNT
    assert args.max_parallel_jobs == LAMBDA_MAX_PARALLEL_JOBS
    campaign_args = parse_campaign_args([])
    assert campaign_args.account == LAMBDA_PROJECT_ACCOUNT
    assert campaign_args.max_parallel_jobs == LAMBDA_MAX_PARALLEL_JOBS


def test_sequential_fallback_flags_are_preserved(monkeypatch):
    monkeypatch.setattr(
        "experiments.scripts.run_multiturn_branch_sweep.on_lambda_cluster",
        lambda: True,
    )
    args = parse_args(
        [
            "--account",
            "02360370-win26",
            "--max-parallel-jobs",
            "1",
            "--qos",
            "courseqos",
        ]
    )
    assert args.account == "02360370-win26"
    assert args.max_parallel_jobs == 1
    command = srun_command(args, Path("sweep.py"), ["--dry-run"])
    assert "--account=02360370-win26" in command
    assert "--qos=courseqos" in command
    assert "--gres=gpu:1" in command


def test_replay_command_passes_model_and_keeps_budget(tmp_path):
    args = parse_args(
        [
            "--model",
            "Qwen/Qwen3-1.7B",
            "--max-parallel-jobs",
            "1",
            "--no-srun",
        ]
    )
    command = replay_command(
        args,
        tmp_path,
        MODE_BY_NAME["mixed-int8"],
        tmp_path / "main_mixed_int8.json",
    )
    assert command[command.index("--model") + 1] == "Qwen/Qwen3-1.7B"
    assert command[command.index("--total-kv-budget-bytes") + 1] == "3758096384"
    assert command[command.index("--warm-pool-blocks") + 1] == "1024"
    assert command[command.index("--demotion-start-utilization") + 1] == "0.70"
    assert command[command.index("--demotion-stop-utilization") + 1] == "0.55"
    assert "--cold-pool-blocks" not in command


def test_overlay_prompt_fix_copies_harness_and_can_disable_cold(tmp_path):
    source = tmp_path / "source"
    dest = tmp_path / "dest"
    for relative, text in (
        ("experiments/scripts/gsm8k_multiturn.py", "FIXED_PROMPT = True\n"),
        ("experiments/scripts/hkv_gsm8k.py", "FIXED_PARSER = True\n"),
        (
            "experiments/scripts/run_gsm8k_multiturn_replay.py",
            "parser.add_argument('--cold-pool-blocks')\n",
        ),
    ):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        dest_path = dest / relative
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_text(
            text if relative.endswith("run_gsm8k_multiturn_replay.py") else "OLD = True\n",
            encoding="utf-8",
        )
    overlay_prompt_fix(source, dest)
    assert (dest / "experiments/scripts/gsm8k_multiturn.py").read_text(
        encoding="utf-8"
    ) == "FIXED_PROMPT = True\n"
    args = parse_args(
        [
            "--max-parallel-jobs",
            "1",
            "--no-srun",
            "--overlay-prompt-fix",
        ]
    )
    command = replay_command(
        args,
        dest,
        MODE_BY_NAME["mixed-int8"],
        dest / "feature_cold-cpu-restore_mixed_int8.json",
    )
    assert command[command.index("--cold-pool-blocks") + 1] == "0"


def test_replay_command_passes_cold_pool_and_custom_thresholds(tmp_path):
    args = parse_args(
        [
            "--max-parallel-jobs",
            "1",
            "--no-srun",
            "--cold-pool-blocks",
            "1024",
            "--cold-debug",
            "--demotion-start-utilization",
            "0.60",
            "--demotion-stop-utilization",
            "0.45",
            "--use-current-checkout",
        ]
    )
    command = replay_command(
        args,
        tmp_path,
        MODE_BY_NAME["mixed-int8"],
        tmp_path / "main_mixed_int8.json",
    )
    assert command[command.index("--cold-pool-blocks") + 1] == "1024"
    assert "--cold-debug" in command
    assert command[command.index("--demotion-start-utilization") + 1] == "0.60"
    assert command[command.index("--demotion-stop-utilization") + 1] == "0.45"


def test_finished_json_must_match_requested_model():
    payload = {
        "accuracy_exact_match": 0.5,
        "completed_sessions": 200,
        "selected_sessions": 200,
        "kv_mode": "all-hot",
        "schema_version": "gsm8k-multiturn-replay-1.0",
        "termination": {"timed_out": False, "status": "completed"},
        "validation": {"passed": True},
        "warm_dtype": None,
        "model": "Qwen/Qwen3-0.6B",
    }
    mode = MODE_BY_NAME[ALL_HOT]
    assert (
        validate_result_payload(
            payload, max_sessions=200, mode=mode, model=DEFAULT_MODEL
        )
        is None
    )
    problem = validate_result_payload(
        payload, max_sessions=200, mode=mode, model="Qwen/Qwen3-1.7B"
    )
    assert problem is not None
    assert "expected 'Qwen/Qwen3-1.7B'" in problem


def test_non_default_model_uses_a_separate_result_directory(tmp_path):
    default_dir = default_result_dir_for_model(tmp_path, DEFAULT_MODEL)
    other_dir = default_result_dir_for_model(tmp_path, "Qwen/Qwen3-1.7B")
    assert default_dir == tmp_path / "experiments/results/gsm8k_multiturn"
    assert other_dir != default_dir
    campaigns = default_campaigns(tmp_path, ["main"], "Qwen/Qwen3-1.7B")
    assert campaigns["finish-1024"].result_dir == other_dir
    assert "Qwen_Qwen3-1.7B" in str(campaigns["warm-512"].result_dir)
    tagged = default_campaigns(
        tmp_path, ["main"], "Qwen/Qwen3-1.7B", "promptfix"
    )
    assert tagged["finish-1024"].result_dir.name.endswith(
        "Qwen_Qwen3-1.7B_promptfix"
    )
    assert parse_campaign_args([]).push_results is False
    assert parse_campaign_args(["--push-results"]).push_results is True


def test_results_summary_lists_exact_match_from_json(tmp_path):
    campaigns = default_campaigns(
        tmp_path, ["main"], "Qwen/Qwen3-1.7B", "promptfix"
    )
    result_dir = campaigns["finish-1024"].result_dir
    result_dir.mkdir(parents=True)
    (result_dir / "main_all_hot.json").write_text(
        """
        {
          "kv_mode": "all-hot",
          "warm_dtype": null,
          "completed_sessions": 200,
          "evicted_sessions": 12,
          "accuracy_exact_match": 0.25,
          "accuracy": {
            "n_exact_match": 50,
            "n_completed_scored": 200,
            "n_parse_failures": 4
          }
        }
        """,
        encoding="utf-8",
    )
    summary = write_results_summary(
        campaigns,
        ["finish-1024"],
        result_dir / "SUMMARY.md",
    )
    text = summary.read_text(encoding="utf-8")
    assert "main_all_hot.json" in text
    assert "50/200" in text
    assert "all-hot" in text


def test_campaign_sweep_command_forwards_parallel_and_model_flags(tmp_path):
    args = parse_campaign_args(
        [
            "--model",
            "Qwen/Qwen3-1.7B",
            "--max-parallel-jobs",
            "3",
            "--account",
            "proj-27w",
            "--exclude",
            "lambda2",
            "--constraint",
            "gpu_mem:12GB",
            "--dry-run",
        ]
    )
    campaign = default_campaigns(tmp_path, ["main"], args.model)["finish-1024"]
    command = sweep_command(args, tmp_path, campaign)
    assert command[command.index("--model") + 1] == "Qwen/Qwen3-1.7B"
    assert command[command.index("--max-parallel-jobs") + 1] == "3"
    assert command[command.index("--account") + 1] == "proj-27w"
    assert command[command.index("--exclude") + 1] == "lambda2"
    assert command[command.index("--constraint") + 1] == "gpu_mem:12GB"
    assert "--dry-run" in command


def test_srun_command_includes_project_account():
    args = Namespace(
        partition="all",
        gres="gpu:1",
        time="24:00:00",
        mem="32G",
        cpus_per_task=2,
        job_name="gsm8k-branch-sweep",
        account="proj-27w",
        qos="",
        nodelist="",
        exclude="",
        constraint="",
        srun_extra=[],
        python="python",
    )
    command = srun_command(args, Path("sweep.py"), [])
    assert command[:2] == ["srun", "--partition=all"]
    assert "--account=proj-27w" in command


def test_worktree_gets_gitignored_datasets_symlink(tmp_path):
    source = tmp_path / "repo"
    worktree = tmp_path / "slot0"
    dataset = source / "datasets" / "gsm8k_multiturn" / "timed"
    dataset.mkdir(parents=True)
    timed = dataset / "gsm8k_multiturn_test.jsonl"
    timed.write_text("{}\n", encoding="utf-8")
    (source / ".git").mkdir()
    (source / "experiments").mkdir()
    worktree.mkdir()
    link_runtime_inputs(source, worktree)
    linked = worktree / "datasets" / "gsm8k_multiturn" / "timed" / "gsm8k_multiturn_test.jsonl"
    assert linked.is_file()
    assert linked.read_text(encoding="utf-8") == "{}\n"
    result_dir = source / "experiments" / "results" / "smoke"
    result_dir.mkdir(parents=True)
    assert infer_source_repo(result_dir) == source


def test_worktree_copies_gitignored_tokenize_module(tmp_path):
    source = tmp_path / "repo"
    worktree = tmp_path / "slot0"
    source_file = source / "external" / "vllm" / "vllm" / "renderers" / "inputs" / "tokenize.py"
    source_file.parent.mkdir(parents=True)
    source_file.write_text("TOKENIZE = True\n", encoding="utf-8")
    dest_dir = worktree / "external" / "vllm" / "vllm" / "renderers" / "inputs"
    dest_dir.mkdir(parents=True)
    copy_missing_vllm_files(source, worktree)
    copied = dest_dir / "tokenize.py"
    assert copied.is_file()
    assert copied.read_text(encoding="utf-8") == "TOKENIZE = True\n"


def test_default_replay_command_omits_temperature(tmp_path):
    args = parse_args(["--max-parallel-jobs", "1", "--no-srun"])
    command = replay_command(
        args,
        tmp_path,
        MODE_BY_NAME["all-hot"],
        tmp_path / "main_all_hot.json",
    )
    assert args.temperature == 0.0
    assert "--temperature" not in command


def test_replay_and_campaign_forward_nonzero_temperature(tmp_path):
    args = parse_args(
        [
            "--max-parallel-jobs",
            "1",
            "--no-srun",
            "--temperature",
            "0.7",
        ]
    )
    command = replay_command(
        args,
        tmp_path,
        MODE_BY_NAME["mixed-int8"],
        tmp_path / "main_mixed_int8.json",
    )
    assert command[command.index("--temperature") + 1] == "0.7"

    campaign_args = parse_campaign_args(["--temperature", "0.7", "--dry-run"])
    campaign = default_campaigns(tmp_path, ["main"], campaign_args.model)["finish-1024"]
    sweep = sweep_command(campaign_args, tmp_path, campaign)
    assert sweep[sweep.index("--temperature") + 1] == "0.7"


def test_feature_temperature_patch_enables_replay_plumbing(tmp_path):
    replay = tmp_path / "experiments/scripts/run_gsm8k_multiturn_replay.py"
    bailian = tmp_path / "experiments/scripts/run_qwen_bailian_replay.py"
    replay.parent.mkdir(parents=True)
    replay.write_text(
        "\n".join(
            [
                "def parse_args():",
                '    parser.add_argument("--seed", type=int, default=0)',
                "    parser.add_argument(",
                '        "--max-tokens-per-turn",',
                "        type=int,",
                "    )",
                "    if args.max_sessions < 0:",
                '        parser.error("--max-sessions must be non-negative")',
                "                run_session(",
                "                    continuation_gate=continuation_gate,",
                "                )",
                '        "seed": args.seed,',
                '        "dataset": trace_metadata,',
                "",
            ]
        ),
        encoding="utf-8",
    )
    bailian.write_text(
        "\n".join(
            [
                "async def run_session(",
                "    continuation_gate: asyncio.Lock | None = None,",
                ") -> tuple[SessionResult, list[float]]:",
                "    common = {",
                '        "temperature": 0.0,',
                '        "seed": seed,',
                "    }",
                "",
            ]
        ),
        encoding="utf-8",
    )
    enable_feature_temperature_support(tmp_path)
    replay_text = replay.read_text(encoding="utf-8")
    bailian_text = bailian.read_text(encoding="utf-8")
    assert '"--temperature"' in replay_text
    assert "temperature=args.temperature" in replay_text
    assert '"temperature": args.temperature' in replay_text
    assert "temperature: float = 0.0" in bailian_text
    assert '"temperature": float(temperature)' in bailian_text


def test_seed_passed_to_replay_and_worker_cli(tmp_path):
    from experiments.scripts.run_multiturn_branch_sweep import (
        PlannedRun,
        worker_cli_args,
    )

    args = parse_args(["--seed", "42", "--dry-run"])
    command = replay_command(
        args,
        tmp_path,
        MODE_BY_NAME["mixed-int8"],
        tmp_path / "main_mixed_int8.json",
    )
    assert command[command.index("--seed") + 1] == "42"

    item = PlannedRun(
        branch="feature/shared-warm-prefix",
        mode=MODE_BY_NAME["mixed-int8"],
        path=tmp_path / "feature_shared-warm-prefix_mixed_int8.json",
        needs_run=True,
    )
    wargs = worker_cli_args(
        args,
        worktree=tmp_path / "slot0",
        result_dir=tmp_path,
        state_file=tmp_path / "state.json",
        item=item,
    )
    assert wargs[wargs.index("--seed") + 1] == "42"


def test_ensure_slot_worktree_resets_dirty_tracked_files(tmp_path):
    import subprocess
    from experiments.scripts.run_multiturn_branch_sweep import ensure_slot_worktree

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)

    f = repo / "replay.py"
    f.write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "replay.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "c1"], cwd=repo, check=True)
    c1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    f.write_text("v2\n", encoding="utf-8")
    subprocess.run(["git", "add", "replay.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "c2"], cwd=repo, check=True)
    c2 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    slot = tmp_path / "slot0"
    ensure_slot_worktree(repo, slot, c1)
    # Simulate an in-place patch to a tracked file (like --temperature overlay).
    (slot / "replay.py").write_text("patched\n", encoding="utf-8")

    # Reusing the slot for another commit must succeed and discard the dirty patch.
    ensure_slot_worktree(repo, slot, c2)
    assert (slot / "replay.py").read_text(encoding="utf-8") == "v2\n"

