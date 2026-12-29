from pathlib import Path

from experiments.scripts.run_cold_campaign import (
    cold_result_dir,
    parse_args,
    planned_runs,
    replay_command,
)
from experiments.scripts.run_qwen_bailian_replay import apply_hkv_environment
from experiments.tests.test_run_qwen_bailian_replay import make_replay_args


def test_cold_result_dir_names_mark_cold_on(tmp_path):
    default_dir = cold_result_dir(
        tmp_path,
        model="Qwen/Qwen3-0.6B",
        warm_pool_blocks=512,
        start=0.70,
        stop=0.55,
        cold_pool_blocks=1024,
    )
    other_dir = cold_result_dir(
        tmp_path,
        model="Qwen/Qwen3-1.7B",
        warm_pool_blocks=512,
        start=0.60,
        stop=0.45,
        cold_pool_blocks=1024,
    )
    assert default_dir.name == (
        "gsm8k_multiturn_cold_on_pool1024_warm512_start070_stop055"
    )
    assert other_dir.name == (
        "gsm8k_multiturn_cold_on_pool1024_warm512_start060_stop045"
        "_Qwen_Qwen3-1.7B"
    )


def test_default_campaign_is_focused_and_parallel():
    args = parse_args(["--dry-run", "--account", "proj-27w"])
    planned = planned_runs(args, Path("/tmp/results"))
    assert args.cold_pool_blocks == 1024
    assert args.max_parallel_jobs == 3
    assert args.models == ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]
    assert args.warm_pool_blocks == [512, 1024, 1536]
    assert args.threshold_pairs == [(0.70, 0.55)]
    assert len(planned) == 2 * 3 * 1 * 2
    alias_args = parse_args(["--warm-pools", "512", "1024", "1536"])
    assert alias_args.warm_pool_blocks == [512, 1024, 1536]
    command = replay_command(
        args,
        Path("/tmp/repo"),
        model="Qwen/Qwen3-0.6B",
        mode="mixed-int8",
        warm_pool_blocks=512,
        start=0.70,
        stop=0.55,
        result_json=planned[0][5],
    )
    assert command[command.index("--cold-pool-blocks") + 1] == "1024"
    assert "--cold-debug" in command
    assert "cold_on" in str(planned[0][5])


def test_apply_hkv_environment_defaults_cold_on_for_mixed(monkeypatch):
    monkeypatch.delenv("HKV_COLD_POOL_BLOCKS", raising=False)
    apply_hkv_environment(
        make_replay_args(
            experiment_mode="performance",
            kv_mode="mixed",
            max_tokens_per_turn=16,
            demotion_start_utilization=0.7,
            demotion_stop_utilization=0.55,
            warm_pool_blocks=512,
        )
    )
    assert os_cold_pool() == "1024"

    apply_hkv_environment(
        make_replay_args(
            experiment_mode="performance",
            kv_mode="mixed",
            max_tokens_per_turn=16,
            demotion_start_utilization=0.7,
            demotion_stop_utilization=0.55,
            warm_pool_blocks=512,
            cold_pool_blocks=0,
        )
    )
    assert os_cold_pool() == "0"


def os_cold_pool() -> str:
    import os

    return os.environ["HKV_COLD_POOL_BLOCKS"]
