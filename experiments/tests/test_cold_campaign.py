from pathlib import Path

from experiments.scripts.run_cold_campaign import (
    cold_result_dir,
    parse_args,
    planned_runs,
    replay_command,
)


def test_cold_result_dir_names_mark_cold_enabled(tmp_path):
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
        warm_pool_blocks=1536,
        start=0.70,
        stop=0.55,
        cold_pool_blocks=1024,
    )
    assert default_dir.name == (
        "gsm8k_multiturn_cold_enabled_pool1024_warm512_start070_stop055"
    )
    assert other_dir.name == (
        "gsm8k_multiturn_cold_enabled_pool1024_warm1536_start070_stop055"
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
        Path("/home/shani.dayan/kv_cache_project"),
        model="Qwen/Qwen3-0.6B",
        mode="mixed-int8",
        warm_pool_blocks=512,
        start=0.70,
        stop=0.55,
        result_json=planned[0][5],
    )
    assert command[command.index("--cold-pool-blocks") + 1] == "1024"
    assert "--cold-debug" in command
    assert "cold_enabled" in str(planned[0][5])
    assert "kv_cache_project" in command[1]
