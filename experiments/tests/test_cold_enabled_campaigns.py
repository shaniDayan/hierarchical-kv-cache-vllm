from pathlib import Path

from experiments.scripts.run_cold_enabled_campaigns import (
    cold_result_dir,
    parse_args,
    planned_runs,
    sweep_command,
)


def test_cold_result_dir_names_include_pool_warm_thresholds_and_model(tmp_path):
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
        warm_pool_blocks=1024,
        start=0.60,
        stop=0.45,
        cold_pool_blocks=1024,
    )
    assert default_dir.name == (
        "gsm8k_multiturn_cold_enabled_pool1024_warm512_start070_stop055"
    )
    assert other_dir.name == (
        "gsm8k_multiturn_cold_enabled_pool1024_warm1024_start060_stop045"
        "_Qwen_Qwen3-1.7B"
    )


def test_default_campaign_covers_models_warm_sizes_and_threshold_pairs(tmp_path):
    args = parse_args(["--dry-run", "--account", "proj-27w"])
    planned = planned_runs(args, tmp_path)
    assert args.cold_pool_blocks == 1024
    assert (0.70, 0.55) in args.threshold_pairs
    assert (0.60, 0.45) in args.threshold_pairs
    assert len(planned) == 2 * 2 * 4
    command = sweep_command(
        args,
        tmp_path,
        model="Qwen/Qwen3-0.6B",
        warm_pool_blocks=512,
        start=0.70,
        stop=0.55,
        result_dir=planned[0][4],
    )
    assert command[command.index("--branches") + 1] == "main"
    assert command[command.index("--cold-pool-blocks") + 1] == "1024"
    assert "--cold-debug" in command
    assert "--use-current-checkout" in command
    assert command[command.index("--max-parallel-jobs") + 1] == "1"
    assert "cold_enabled" in command[command.index("--result-dir") + 1]
    assert Path(command[command.index("--result-dir") + 1]).name.startswith(
        "gsm8k_multiturn_cold_enabled_"
    )
