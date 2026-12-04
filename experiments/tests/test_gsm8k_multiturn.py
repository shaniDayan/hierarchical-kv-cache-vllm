from __future__ import annotations

import json

import pytest

from experiments.scripts.gsm8k_multiturn import (
    SCORING_TURN_KIND,
    accuracy_summary,
    assign_relative_schedule,
    build_conversation_record,
    build_replay_turns,
    format_schedule,
    load_timed_conversations,
    scheduled_send_seconds,
    score_completed_text,
    select_conversations,
)
from experiments.scripts.run_gsm8k_multiturn_replay import DRY_RUN_CONVERSATIONS, parse_args


class _Tokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        return [10 + len(text)]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs.get("enable_thinking") is False
        assert messages[0]["role"] == "user"
        return [1, 2, 3]


def _conversation(index: int = 0) -> dict:
    conversation = [
        {"role": "user", "content": "Janet has 16 eggs. How many does she sell?"},
        {"role": "assistant", "content": "She sells <<16-7=9>>9 eggs."},
        {"role": "user", "content": "How much does she make?"},
        {"role": "assistant", "content": "She makes <<9*2=18>>18 dollars."},
    ]
    schedule = assign_relative_schedule([3], [10.0, 30.0], [1.0])[0]
    return build_conversation_record(
        split="test",
        source_index=index,
        conversation=conversation,
        gold_value=18,
        schedule=schedule,
    )


def test_schedule_is_deterministic_and_uses_trace_seconds():
    first = assign_relative_schedule([3, 2], [5.0, 15.0, 40.0], [2.0, 4.0])
    second = assign_relative_schedule([3, 2], [40.0, 5.0, 15.0], [4.0, 2.0])
    assert first == second
    assert first[0]["conversation_start_seconds"] == 0.0
    assert first[0]["send_at_seconds"][0] == 0.0
    assert first[0]["send_at_seconds"] == sorted(first[0]["send_at_seconds"])
    assert first[1]["conversation_start_seconds"] in {2.0, 4.0}
    scaled = scheduled_send_seconds(
        {
            "conversation_start_seconds": first[1]["conversation_start_seconds"],
            "turns": [],
        },
        {"send_at_seconds": first[1]["send_at_seconds"][-1]},
        0.05,
    )
    assert scaled == pytest.approx(
        (
            first[1]["conversation_start_seconds"]
            + first[1]["send_at_seconds"][-1]
        )
        * 0.05
    )


def test_record_ends_with_scored_turn_and_keeps_gold_field():
    record = _conversation()
    assert record["gold_field"] == "answer"
    assert record["gold_value"] == 18
    assert record["turns"][-1]["kind"] == SCORING_TURN_KIND
    assert [turn["parent_chat_id"] for turn in record["turns"]] == [
        -1,
        record["turns"][0]["chat_id"],
        record["turns"][1]["chat_id"],
    ]
    assert "18" not in record["turns"][-1]["content"]


def test_replay_turns_scale_time_and_keep_one_session():
    record = _conversation()
    turns = build_replay_turns(record, _Tokenizer(), time_scale=0.05)
    assert len(turns) == 3
    assert {turn.session_id for turn in turns} == {record["session_id"]}
    assert turns[0].delta_token_ids == (1, 2, 3)
    assert turns[0].send_at_seconds == 0.0
    assert turns[-1].send_at_seconds > turns[0].send_at_seconds
    assert turns[-1].input_length > turns[0].input_length


def test_exact_match_uses_completed_closing_text_only():
    assert score_completed_text("working\n#### 18", 18)["exact_match"] is True
    assert score_completed_text("#### 17", 18)["exact_match"] is False
    summary = accuracy_summary(
        [
            {"completed": True, "exact_match": True, "parse_failure": False},
            {"completed": True, "exact_match": False, "parse_failure": False},
            {"completed": False, "exact_match": False, "parse_failure": True},
        ]
    )
    assert summary["accuracy_exact_match"] == pytest.approx(0.5)
    assert summary["n_completed_scored"] == 2
    assert summary["n_selected"] == 3


def test_timed_jsonl_round_trip_and_dry_run_selection(tmp_path):
    rows = [_conversation(0), _conversation(1)]
    path = tmp_path / "timed.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    loaded = select_conversations(load_timed_conversations(path), 1)
    assert len(loaded) == 1
    assert loaded[0]["source_index"] == 0
    text = format_schedule(loaded, time_scale=0.05)
    assert "gsm8k-test-0000" in text
    assert "kind=scoring" in text


def test_dry_run_parser_defaults_to_real_time():
    args = parse_args(["--dry-run"])
    assert args.dry_run is True
    assert args.time_scale == 1.0
    assert DRY_RUN_CONVERSATIONS == 5


def test_mixed_mode_requires_the_budget_flags():
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--kv-mode",
                "mixed",
                "--result-json",
                "results/mixed.json",
                "--total-kv-budget-bytes",
                "3758096384",
            ]
        )
    args = parse_args(
        [
            "--kv-mode",
            "mixed",
            "--result-json",
            "results/mixed.json",
            "--total-kv-budget-bytes",
            "3758096384",
            "--warm-pool-blocks",
            "1024",
            "--warm-dtype",
            "int8",
            "--demotion-start-utilization",
            "0.70",
            "--demotion-stop-utilization",
            "0.55",
            "--max-sessions",
            "50",
            "--time-scale",
            "0.05",
        ]
    )
    assert args.max_sessions == 50
    assert args.warm_pool_blocks == 1024
