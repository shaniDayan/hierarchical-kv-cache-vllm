from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from experiments.scripts.gsm8k_multiturn import (
    SCORING_TURN_KIND,
    accuracy_summary,
    apply_min_session_start_gap,
    assign_relative_schedule,
    attach_original_questions,
    build_conversation_record,
    build_replay_turns,
    format_schedule,
    load_timed_conversations,
    render_turn_text,
    scheduled_send_seconds,
    score_completed_text,
    select_conversations,
    tokenize_turn,
)
from experiments.scripts.run_gsm8k_multiturn_replay import (
    DRY_RUN_CONVERSATIONS,
    parse_args,
    plan_pressure_ballast,
    pressure_ballast_summary,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _Tokenizer:
    eos_token_id = 99

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert add_special_tokens is False
        return [10 + len(text)]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs.get("enable_thinking") is False
        assert messages[0]["role"] == "user"
        if kwargs.get("tokenize") is False:
            if len(messages) == 1:
                return messages[0]["content"]
            assistant = messages[1]["content"]
            user = messages[2]["content"]
            return (
                f"USER\nASSISTANT\n{assistant}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\nASSISTANT\n"
            )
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


def test_later_turns_use_chat_continuation_and_scoring_restates_original():
    record = _conversation()
    attach_original_questions([record])
    scoring = record["turns"][-1]
    assert scoring["kind"] == SCORING_TURN_KIND
    assert "Janet" in scoring["content"]
    assert "farmers' market" in scoring["content"]
    assert "18" not in scoring["content"]
    later = tokenize_turn(_Tokenizer(), record["turns"][1])
    scoring_ids = tokenize_turn(_Tokenizer(), scoring)
    assert later != (1, 2, 3)
    assert scoring_ids != (1, 2, 3)
    assert "Question:" in render_turn_text(record["turns"][1])
    opening = tokenize_turn(_Tokenizer(), record["turns"][0])
    assert opening == (1, 2, 3)


def test_replay_turns_scale_time_and_keep_one_session():
    record = _conversation()
    turns = build_replay_turns(record, _Tokenizer(), time_scale=0.05)
    assert len(turns) == 3
    assert {turn.session_id for turn in turns} == {record["session_id"]}
    assert turns[0].delta_token_ids == (1, 2, 3)
    assert turns[0].send_at_seconds == 0.0
    assert turns[-1].send_at_seconds > turns[0].send_at_seconds
    assert turns[-1].input_length > turns[0].input_length
    assert "Janet" in record["turns"][-1]["content"]
    assert "original_question" in record


def test_decimal_text_matches_integer_gold_and_records_error():
    # "#### 2.0" is the value 2, the same gold integer the dataset stores.
    judged = score_completed_text("#### 2.0", 2)
    assert judged["extracted_value"] == 2.0
    assert judged["exact_match"] is True
    assert judged["absolute_error"] == 0.0
    assert score_completed_text("#### 2.00", 2)["exact_match"] is True
    assert score_completed_text("#### 2", 2)["exact_match"] is True
    off = score_completed_text("#### 2.5", 2)
    assert off["exact_match"] is False
    assert off["absolute_error"] == pytest.approx(0.5)
    missed = score_completed_text("no number here", 2)
    assert missed["parse_failure"] is True
    assert missed["absolute_error"] is None
    summary = accuracy_summary(
        [
            {
                "completed": True,
                "exact_match": True,
                "parse_failure": False,
                "absolute_error": 0.0,
            },
            {
                "completed": True,
                "exact_match": False,
                "parse_failure": False,
                "absolute_error": 0.5,
            },
            {
                "completed": True,
                "exact_match": False,
                "parse_failure": True,
                "absolute_error": None,
            },
            {
                "completed": False,
                "exact_match": False,
                "parse_failure": True,
                "absolute_error": None,
            },
        ]
    )
    assert summary["accuracy_exact_match"] == pytest.approx(1 / 3)
    assert summary["mean_absolute_error"] == pytest.approx(0.25)
    assert summary["median_absolute_error"] == pytest.approx(0.25)
    assert summary["fraction_within_1"] == pytest.approx(1.0)
    assert summary["fraction_within_0.1"] == pytest.approx(0.5)


def test_score_uses_last_hash_marker_and_rejects_non_numeric(caplog):
    judged = score_completed_text("#### 42", 42)
    assert judged["extracted_value"] == 42.0
    assert judged["exact_match"] is True
    assert judged["parse_failure"] is False
    multi = score_completed_text("draft #### 9\n#### 42", 42)
    assert multi["extracted_value"] == 42.0
    assert multi["exact_match"] is True
    with caplog.at_level(logging.WARNING):
        bad = score_completed_text("#### not a number", 42)
        hex_tail = score_completed_text("#### 0x2a", 0)
    assert bad["parse_failure"] is True
    assert bad["exact_match"] is False
    assert bad["absolute_error"] is None
    assert hex_tail["parse_failure"] is True
    assert hex_tail["exact_match"] is False
    assert "not a usable number" in caplog.text
    wrapped = score_completed_text("#### <number> 42", 42)
    assert wrapped["extracted_value"] == 42.0
    assert wrapped["exact_match"] is True
    assert score_completed_text("#### <42>", 42)["exact_match"] is True
    assert score_completed_text("#### 42.", 42)["exact_match"] is True
    assert score_completed_text("#### : 42", 42)["exact_match"] is True
    assert score_completed_text("#### answer: 42", 42)["exact_match"] is True
    assert score_completed_text("#### The final answer is 42", 42)["exact_match"] is True
    half = score_completed_text("#### .5", 0)
    assert half["extracted_value"] == 0.5
    assert half["parse_failure"] is False
    assert score_completed_text("#### 1 000", 1000)["exact_match"] is True
    assert score_completed_text("#### <number>", 42)["parse_failure"] is True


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


def test_stdio_log_shows_on_the_terminal_and_appends_the_file(tmp_path):
    log_path = tmp_path / "mixed_150.log"
    log_path.write_text("earlier\n", encoding="utf-8")
    code = textwrap.dedent(
        """
        import os
        import sys
        import time
        from pathlib import Path

        from experiments.scripts.run_gsm8k_multiturn_replay import start_stdio_log

        start_stdio_log(Path(sys.argv[1]))
        print("from-stdout", flush=True)
        os.write(2, b"from-stderr\\n")
        pid = os.fork()
        if pid == 0:
            os.write(1, b"from-child\\n")
            os._exit(0)
        os.waitpid(pid, 0)
        time.sleep(0.2)
        """
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_REPO_ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", code, str(log_path)],
        check=True,
        capture_output=True,
        env=env,
    )
    text = log_path.read_text(encoding="utf-8")
    assert text.startswith("earlier\n")
    assert "appending stdout and stderr" in text
    assert "from-stdout" in text
    assert "from-stderr" in text
    assert "from-child" in text
    assert b"from-stdout" in completed.stdout
    assert b"from-stderr" in completed.stdout + completed.stderr
    assert b"from-child" in completed.stdout + completed.stderr


def test_min_session_start_gap_spaces_starts_and_keeps_turn_offsets():
    conversations = [
        {
            "conversation_start_seconds": 0.0,
            "turns": [{"send_at_seconds": 0.0}, {"send_at_seconds": 111.0}],
        },
        {
            "conversation_start_seconds": 0.2,
            "turns": [{"send_at_seconds": 0.0}, {"send_at_seconds": 40.0}],
        },
        {
            "conversation_start_seconds": 30.0,
            "turns": [{"send_at_seconds": 0.0}, {"send_at_seconds": 12.5}],
        },
    ]
    apply_min_session_start_gap(conversations, 15.0)
    assert conversations[0]["conversation_start_seconds"] == 0.0
    assert conversations[1]["conversation_start_seconds"] == 15.0
    assert conversations[2]["conversation_start_seconds"] == 30.0
    assert [turn["send_at_seconds"] for turn in conversations[1]["turns"]] == [
        0.0,
        40.0,
    ]
    assert scheduled_send_seconds(conversations[1], conversations[1]["turns"][1], 1.0) == 55.0
    apply_min_session_start_gap(conversations, 0.0)
    assert conversations[1]["conversation_start_seconds"] == 15.0


def test_dry_run_parser_defaults_to_real_time():
    args = parse_args(["--dry-run"])
    assert args.dry_run is True
    assert args.time_scale == 1.0
    assert args.min_session_start_gap == 0.0
    assert args.pressure_ballast_sessions == 0
    assert args.temperature == 0.0
    assert DRY_RUN_CONVERSATIONS == 5


def test_temperature_flag_defaults_to_greedy_and_can_be_overridden():
    default_args = parse_args(
        [
            "--kv-mode",
            "all-hot",
            "--result-json",
            "results/all-hot.json",
        ]
    )
    assert default_args.temperature == 0.0
    sampled = parse_args(
        [
            "--kv-mode",
            "all-hot",
            "--result-json",
            "results/all-hot.json",
            "--temperature",
            "0.3",
        ]
    )
    assert sampled.temperature == 0.3
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--kv-mode",
                "all-hot",
                "--result-json",
                "results/all-hot.json",
                "--temperature",
                "-0.1",
            ]
        )
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--kv-mode",
                "all-hot",
                "--result-json",
                "results/all-hot.json",
                "--temperature",
                "2.1",
            ]
        )


def test_pressure_ballast_is_mixed_only_and_needs_a_budget():
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--kv-mode",
                "all-hot",
                "--result-json",
                "results/all-hot.json",
                "--pressure-ballast-sessions",
                "2",
            ]
        )
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--kv-mode",
                "mixed",
                "--result-json",
                "results/mixed.json",
                "--warm-pool-blocks",
                "1024",
                "--demotion-start-utilization",
                "0.70",
                "--demotion-stop-utilization",
                "0.55",
                "--pressure-ballast-sessions",
                "2",
            ]
        )


def test_pressure_ballast_crosses_start_for_the_3_5gib_budget():
    # 1517 HOT blocks with one null block. 0.70 of the remaining 1516 is
    # 1062 blocks. Fifteen finished GSM8K sessions at the observed ~81
    # generated tokens per turn occupy 524 blocks, so the fillers have to
    # supply the crossing by themselves.
    plan = plan_pressure_ballast(
        usable_hot_blocks=1516,
        demotion_start_utilization=0.70,
        num_ballast_sessions=2,
        max_model_len=9216,
        max_num_seqs=2048,
        evaluated_sessions=15,
    )
    assert plan["refusal_reasons"] == []
    assert plan["demotion_start_hot_blocks"] == 1062
    assert plan["estimated_peak_hot_blocks"] >= 1062
    assert plan["max_request_tokens"] <= 9216
    summary = pressure_ballast_summary(plan)
    assert summary["num_sessions"] == 2
    assert summary["required_ballast_blocks"] >= 1062
    assert "prompt_token_ids" not in summary["requests"][0]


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
