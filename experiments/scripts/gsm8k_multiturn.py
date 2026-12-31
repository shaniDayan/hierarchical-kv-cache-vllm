"""Timed multi-turn GSM8K conversations for the Bailian replay harness.

The Hugging Face dataset ``euclaise/gsm8k_multiturn`` stores one column,
``conversations``: a list of ``{role, content}`` messages. It has no separate
answer column. Row ``i`` is the socratic rewrite of official GSM8K row ``i``,
and the scored integer is that row's ``answer`` field (the ``####`` number),
parsed with the same ``get_answer_value`` helper as the single-turn harness.

Timing is not in the source data. Each user turn is given a send offset from
the empirical Qwen-Bailian inter-turn gaps, and each conversation is given a
start offset from the empirical gap between Bailian session starts. Those
offsets are in trace seconds. The runner multiplies by ``--time-scale``.
The default scale for this workload is 1, so the stored gaps are used as
real seconds.

A closing user turn is appended after the dataset turns. It restates the
official GSM8K question, asks for that problem's numeric answer, and is the
only turn that is scored. The dataset's assistant messages are labels, not
prompts, so the gold number is not copied into the context.

Turn 1 is tokenized with the model chat template. Every later user turn is
tokenized as a chat continuation: close is assumed after the previous
assistant EOS, then a new user message and a generation prompt. The replay
inserts EOS before that continuation when the previous turn stopped without
emitting it.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Iterable, Sequence

from experiments.scripts.hkv_gsm8k import (
    INVALID_ANSWER,
    get_answer_value,
    load_gsm8k_jsonl,
    normalize_token_ids,
    score_generated_text,
)
from experiments.scripts.qwen_bailian_trace import ReplayTurn

DEFAULT_TRACE = Path(
    "datasets/qwen_bailian/raw/qwen_traceA_blksz_16.jsonl"
)
DEFAULT_GSM8K_DIR = Path("datasets/gsm8k/openai_grade_school_math")
DEFAULT_MULTITURN_DIR = Path("datasets/gsm8k_multiturn")
DEFAULT_TIMED_PATH = (
    DEFAULT_MULTITURN_DIR / "timed" / "gsm8k_multiturn_test.jsonl"
)
GOLD_FIELD = "answer"
GOLD_SOURCE_TEMPLATE = "datasets/gsm8k/openai_grade_school_math/{split}.jsonl"
CONVERSATION_FIELD = "conversations"
FINAL_ASSISTANT_FIELD = "conversations[-1].content"
FIRST_TURN_INSTRUCTION = (
    "Solve each question in this conversation. Show brief reasoning and "
    "put the numeric answer on its own line as #### <number>."
)
SCORING_TURN_TEXT = (
    "Now give the final numeric answer to the original problem. "
    "Show brief reasoning and put the numeric answer on its own line "
    "as #### <number>."
)
CONTINUATION_PREFIX_USER = "continuation-prefix-user"
CONTINUATION_PREFIX_ASSISTANT = "continuation-prefix-assistant"
DATASET_TURN_KIND = "dataset"
SCORING_TURN_KIND = "scoring"


def stable_index(key: str, size: int) -> int:
    """Pick a reproducible slot in a table without using process entropy."""
    if size <= 0:
        raise ValueError("cannot index an empty table")
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % size


def load_parquet_conversations(path: Path) -> list[list[dict[str, str]]]:
    import pyarrow.parquet as pq

    column = pq.read_table(path).column(CONVERSATION_FIELD).to_pylist()
    conversations: list[list[dict[str, str]]] = []
    for row_index, messages in enumerate(column):
        if not messages:
            raise ValueError(f"{path} row {row_index} has no messages")
        normalized: list[dict[str, str]] = []
        for message in messages:
            role = str(message["role"])
            content = str(message["content"])
            if role not in {"user", "assistant"}:
                raise ValueError(
                    f"{path} row {row_index} has unexpected role {role!r}"
                )
            normalized.append({"role": role, "content": content})
        conversations.append(normalized)
    return conversations


def official_gold_values(path: Path) -> list[int]:
    values: list[int] = []
    for record in load_gsm8k_jsonl(path):
        gold = get_answer_value(str(record["answer"]))
        if gold == INVALID_ANSWER:
            raise ValueError(f"{path} has an answer with no #### integer")
        values.append(int(gold))
    return values


def user_messages(conversation: Sequence[dict[str, str]]) -> list[str]:
    if not conversation or conversation[0]["role"] != "user":
        raise ValueError("conversation must start with a user message")
    if conversation[-1]["role"] != "assistant":
        raise ValueError("conversation must end with an assistant message")
    users = [message["content"] for message in conversation if message["role"] == "user"]
    if len(users) * 2 != len(conversation):
        raise ValueError("conversation is not strict user/assistant alternation")
    return users


def assign_relative_schedule(
    turn_counts: Sequence[int],
    inter_turn_gaps: Sequence[float],
    session_start_gaps: Sequence[float],
) -> list[dict[str, Any]]:
    """Conversation-relative send times from the Bailian gap multisets.

    ``turn_counts[i]`` is how many replay turns conversation ``i`` will send.
    Turn 1 is at 0. Each later turn adds one empirical inter-turn gap.
    Conversation 0 starts at 0. Conversation ``i`` starts after the sum of
    ``i`` empirical session-start gaps. Gaps are sorted so the slot depends
    on the multiset, not on trace encounter order. Nothing here is multiplied
    by ``time_scale``.
    """
    if not turn_counts:
        raise ValueError("no conversations to schedule")
    if any(count < 2 for count in turn_counts):
        raise ValueError("each conversation needs at least two replay turns")
    gaps = sorted(float(gap) for gap in inter_turn_gaps)
    start_gaps = sorted(float(gap) for gap in session_start_gaps)
    if not gaps or not start_gaps:
        raise ValueError("Bailian gap tables must be non-empty")
    if any(gap < 0 for gap in gaps) or any(gap < 0 for gap in start_gaps):
        raise ValueError("Bailian gaps must be non-negative")

    cursor = 0.0
    schedules: list[dict[str, Any]] = []
    for conversation_index, turn_count in enumerate(turn_counts):
        if conversation_index == 0:
            start = 0.0
        else:
            cursor += start_gaps[
                stable_index(f"start:{conversation_index}", len(start_gaps))
            ]
            start = cursor
        send_times = [0.0]
        for boundary in range(1, turn_count):
            gap = gaps[stable_index(f"gap:{conversation_index}:{boundary}", len(gaps))]
            send_times.append(send_times[-1] + gap)
        schedules.append(
            {
                "conversation_start_seconds": start,
                "send_at_seconds": send_times,
            }
        )
    return schedules


def build_conversation_record(
    *,
    split: str,
    source_index: int,
    conversation: Sequence[dict[str, str]],
    gold_value: int,
    schedule: dict[str, Any],
) -> dict[str, Any]:
    users = user_messages(conversation)
    send_times: list[float] = list(schedule["send_at_seconds"])
    # One extra gap for the scored closing turn.
    if len(send_times) != len(users) + 1:
        raise ValueError(
            f"{split} conversation {source_index} schedule has "
            f"{len(send_times)} turns for {len(users)} user messages"
        )
    turns: list[dict[str, Any]] = []
    previous_chat_id = -1
    for offset, content in enumerate(users):
        turn_number = offset + 1
        chat_id = source_index * 100 + turn_number
        turns.append(
            {
                "turn": turn_number,
                "chat_id": chat_id,
                "parent_chat_id": previous_chat_id,
                "role": "user",
                "kind": DATASET_TURN_KIND,
                "content": content,
                "send_at_seconds": send_times[offset],
            }
        )
        previous_chat_id = chat_id
    scoring_turn = len(users) + 1
    scoring_chat_id = source_index * 100 + scoring_turn
    turns.append(
        {
            "turn": scoring_turn,
            "chat_id": scoring_chat_id,
            "parent_chat_id": previous_chat_id,
            "role": "user",
            "kind": SCORING_TURN_KIND,
            "content": SCORING_TURN_TEXT,
            "send_at_seconds": send_times[-1],
        }
    )
    return {
        "session_id": f"gsm8k-{split}-{source_index:04d}",
        "split": split,
        "source_index": source_index,
        "gold_value": int(gold_value),
        "gold_field": GOLD_FIELD,
        "gold_source": GOLD_SOURCE_TEMPLATE.format(split=split),
        "conversation_field": CONVERSATION_FIELD,
        "final_assistant_field": FINAL_ASSISTANT_FIELD,
        "final_assistant_content": conversation[-1]["content"],
        "conversation_start_seconds": float(
            schedule["conversation_start_seconds"]
        ),
        "turns": turns,
    }


def load_timed_conversations(path: Path) -> list[dict[str, Any]]:
    conversations: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid timed conversation on line {line_number} of {path}"
                ) from exc
            _validate_timed_conversation(value, path, line_number)
            conversations.append(value)
    if not conversations:
        raise ValueError(f"timed conversation file is empty: {path}")
    return conversations


def _validate_timed_conversation(
    value: dict[str, Any],
    path: Path,
    line_number: int,
) -> None:
    required = (
        "session_id",
        "split",
        "source_index",
        "gold_value",
        "gold_field",
        "conversation_start_seconds",
        "turns",
    )
    missing = [field for field in required if field not in value]
    if missing:
        raise ValueError(
            f"{path} line {line_number} is missing {', '.join(missing)}"
        )
    if value["gold_field"] != GOLD_FIELD:
        raise ValueError(
            f"{path} line {line_number} gold_field is {value['gold_field']!r}, "
            f"expected {GOLD_FIELD!r}"
        )
    turns = value["turns"]
    if not isinstance(turns, list) or len(turns) < 2:
        raise ValueError(f"{path} line {line_number} needs at least two turns")
    if turns[-1].get("kind") != SCORING_TURN_KIND:
        raise ValueError(
            f"{path} line {line_number} must end with the scoring turn"
        )
    previous = -1.0
    for turn in turns:
        send_at = float(turn["send_at_seconds"])
        if send_at < previous:
            raise ValueError(
                f"{path} line {line_number} send times move backwards"
            )
        previous = send_at


def select_conversations(
    conversations: Sequence[dict[str, Any]],
    max_sessions: int | None,
) -> list[dict[str, Any]]:
    ordered = sorted(conversations, key=lambda item: int(item["source_index"]))
    if max_sessions is not None:
        ordered = ordered[:max_sessions]
    if not ordered:
        raise ValueError("no GSM8K conversations match the requested filters")
    return ordered


def apply_min_session_start_gap(
    conversations: list[dict[str, Any]],
    min_gap_seconds: float,
) -> None:
    """Raise later starts so consecutive conversations are at least ``min_gap`` apart.

    Conversation 0 keeps its stored start. Each later start is raised in
    memory when it would otherwise fall inside the floor. Turn
    ``send_at_seconds`` stay relative to the conversation.
    """
    if min_gap_seconds < 0:
        raise ValueError("min session start gap must be non-negative")
    if min_gap_seconds == 0 or len(conversations) < 2:
        return
    previous = float(conversations[0]["conversation_start_seconds"])
    for conversation in conversations[1:]:
        start = float(conversation["conversation_start_seconds"])
        if start < previous + min_gap_seconds:
            start = previous + min_gap_seconds
        conversation["conversation_start_seconds"] = start
        previous = start


def scheduled_send_seconds(
    conversation: dict[str, Any],
    turn: dict[str, Any],
    time_scale: float,
) -> float:
    if time_scale <= 0:
        raise ValueError("time_scale must be positive")
    relative = float(conversation["conversation_start_seconds"]) + float(
        turn["send_at_seconds"]
    )
    return relative * time_scale


def scoring_turn_text(original_question: str | None = None) -> str:
    if original_question:
        question = str(original_question).strip()
        return (
            "Now solve the original problem and give its final numeric answer.\n\n"
            f"Question: {question}\n\n"
            "Show brief reasoning and put the numeric answer on its own line "
            "as #### <number>."
        )
    return SCORING_TURN_TEXT


def render_turn_text(turn: dict[str, Any]) -> str:
    content = str(turn["content"]).strip()
    if turn["kind"] == SCORING_TURN_KIND:
        return content
    if int(turn["turn"]) == 1:
        return f"{FIRST_TURN_INSTRUCTION}\n\nQuestion: {content}"
    return f"Question: {content}"


def tokenize_turn(tokenizer: Any, turn: dict[str, Any]) -> tuple[int, ...]:
    text = render_turn_text(turn)
    if int(turn["turn"]) == 1:
        return _tokenize_opening_user(tokenizer, text)
    return _tokenize_later_user(tokenizer, text)


def _tokenize_opening_user(tokenizer: Any, user_text: str) -> tuple[int, ...]:
    apply = getattr(tokenizer, "apply_chat_template", None)
    messages = [{"role": "user", "content": user_text}]
    if callable(apply):
        try:
            token_ids = apply(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            token_ids = apply(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
        return normalize_token_ids(token_ids)
    return normalize_token_ids(tokenizer.encode(user_text))


def _apply_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    tokenize: bool,
    add_generation_prompt: bool,
) -> Any:
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply):
        raise TypeError("tokenizer has no apply_chat_template")
    try:
        return apply(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return apply(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
        )


def _tokenize_later_user(tokenizer: Any, user_text: str) -> tuple[int, ...]:
    """Chat continuation after a finished assistant turn.

    The returned ids start with the newline that follows ``<|im_end|>``.
    They do not repeat that EOS token. The live replay adds EOS first when
    the previous generation stopped without emitting it.
    """
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply):
        return normalize_token_ids(
            tokenizer.encode(user_text, add_special_tokens=False)
        )
    rendered = _apply_chat_template(
        tokenizer,
        [
            {"role": "user", "content": CONTINUATION_PREFIX_USER},
            {"role": "assistant", "content": CONTINUATION_PREFIX_ASSISTANT},
            {"role": "user", "content": user_text},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    marker = f"{CONTINUATION_PREFIX_ASSISTANT}<|im_end|>"
    rendered_text = str(rendered)
    marker_at = rendered_text.find(marker)
    if marker_at < 0:
        raise ValueError(
            "chat template continuation is missing the assistant close marker"
        )
    suffix = rendered_text[marker_at + len(marker) :]
    if not suffix:
        raise ValueError("chat template continuation suffix is empty")
    return normalize_token_ids(
        tokenizer.encode(suffix, add_special_tokens=False)
    )


def official_questions(split: str, gsm8k_dir: Path = DEFAULT_GSM8K_DIR) -> list[str]:
    path = Path(gsm8k_dir) / f"{split}.jsonl"
    return [str(record["question"]) for record in load_gsm8k_jsonl(path)]


def attach_original_questions(
    conversations: Sequence[dict[str, Any]],
    *,
    gsm8k_dir: Path = DEFAULT_GSM8K_DIR,
) -> None:
    """Restate the official GSM8K question on each scored closing turn."""
    questions_by_split: dict[str, list[str]] = {}
    for conversation in conversations:
        split = str(conversation["split"])
        if split not in questions_by_split:
            questions_by_split[split] = official_questions(split, gsm8k_dir)
        source_index = int(conversation["source_index"])
        questions = questions_by_split[split]
        if source_index < 0 or source_index >= len(questions):
            raise ValueError(
                f"{conversation['session_id']} source_index {source_index} "
                f"is outside the official {split} GSM8K split"
            )
        original_question = questions[source_index]
        conversation["original_question"] = original_question
        scoring_turn = conversation["turns"][-1]
        if scoring_turn.get("kind") != SCORING_TURN_KIND:
            raise ValueError(
                f"{conversation['session_id']} does not end with the scoring turn"
            )
        scoring_turn["content"] = scoring_turn_text(original_question)


def build_replay_turns(
    conversation: dict[str, Any],
    tokenizer: Any,
    *,
    time_scale: float,
) -> list[ReplayTurn]:
    if "original_question" not in conversation:
        attach_original_questions([conversation])
    turns: list[ReplayTurn] = []
    consumed = 0
    for turn in conversation["turns"]:
        delta = tokenize_turn(tokenizer, turn)
        consumed += len(delta)
        turns.append(
            ReplayTurn(
                session_id=str(conversation["session_id"]),
                root_chat_id=int(conversation["source_index"]),
                chat_id=int(turn["chat_id"]),
                parent_chat_id=int(turn["parent_chat_id"]),
                turn=int(turn["turn"]),
                send_at_seconds=scheduled_send_seconds(
                    conversation, turn, time_scale
                ),
                input_length=consumed,
                trace_output_length=0,
                delta_token_ids=delta,
            )
        )
    return turns


def decode_token_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if not token_ids:
        return ""
    return str(tokenizer.decode(list(token_ids), skip_special_tokens=True))


def score_completed_text(text: str, gold_value: int) -> dict[str, Any]:
    """Score one finished closing turn. Equality is numeric (``2.0 == 2``)."""
    extracted, parse_failure, exact_match = score_generated_text(
        text, int(gold_value)
    )
    absolute_error = None
    if not parse_failure:
        absolute_error = abs(float(extracted) - float(gold_value))
    return {
        "extracted_value": extracted,
        "parse_failure": parse_failure,
        "exact_match": exact_match,
        "absolute_error": absolute_error,
    }


def accuracy_summary(session_scores: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Exact-match rate over conversations that finished every turn.

    Evicted sessions that were recomputed and then finished are included.
    Conversations that never finished are omitted from the exact-match
    denominator. Closeness uses only completed sessions that extracted a
    number.
    """
    completed = [row for row in session_scores if row.get("completed")]
    exact = sum(1 for row in completed if row.get("exact_match"))
    parse_failures = sum(1 for row in completed if row.get("parse_failure"))
    errors = [
        float(row["absolute_error"])
        for row in completed
        if row.get("absolute_error") is not None
    ]
    if errors:
        mean_absolute_error = sum(errors) / len(errors)
        median_absolute_error = float(statistics.median(errors))
        fraction_within_1 = (
            sum(error <= 1 for error in errors) / len(errors)
        )
        fraction_within_0_1 = (
            sum(error <= 0.1 for error in errors) / len(errors)
        )
    else:
        mean_absolute_error = None
        median_absolute_error = None
        fraction_within_1 = None
        fraction_within_0_1 = None
    return {
        "n_selected": len(session_scores),
        "n_completed_scored": len(completed),
        "n_exact_match": exact,
        "n_parse_failures": parse_failures,
        "accuracy_exact_match": (
            exact / len(completed) if completed else None
        ),
        "mean_absolute_error": mean_absolute_error,
        "median_absolute_error": median_absolute_error,
        "fraction_within_1": fraction_within_1,
        "fraction_within_0.1": fraction_within_0_1,
        "gold_field": GOLD_FIELD,
    }


def collect_bailian_gaps(
    records: Iterable[Any],
) -> dict[str, Any]:
    from experiments.scripts.analyze_qwen_bailian_workload import (
        inter_turn_gaps_seconds,
        sorted_session_items,
    )
    from experiments.scripts.qwen_bailian_trace import group_linear_sessions

    sessions = group_linear_sessions(records)
    ordered = sorted_session_items(sessions)
    inter_turn = [
        gap
        for _, session in ordered
        for gap in inter_turn_gaps_seconds(session)
    ]
    starts = [session[0].timestamp for _, session in ordered]
    start_gaps = [
        current - previous
        for previous, current in zip(starts, starts[1:])
    ]
    if not inter_turn or not start_gaps:
        raise ValueError("Bailian trace did not yield inter-turn and start gaps")
    return {
        "session_count": len(ordered),
        "inter_turn_gaps": inter_turn,
        "session_start_gaps": start_gaps,
        "inter_turn_gap_summary": _numeric_summary(inter_turn),
        "session_start_gap_summary": _numeric_summary(start_gaps),
    }


def _numeric_summary(values: Sequence[float]) -> dict[str, float | int]:
    ordered = sorted(float(value) for value in values)

    def percentile(fraction: float) -> float:
        index = int((len(ordered) - 1) * fraction)
        return ordered[index]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": percentile(0.50),
        "mean": sum(ordered) / len(ordered),
        "p75": percentile(0.75),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "max": ordered[-1],
    }


def message_count_distribution(
    conversations: Sequence[Sequence[dict[str, str]]],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for conversation in conversations:
        key = str(len(conversation))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: int(item[0])))


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_split_jsonl(
    *,
    raw_parquet: Path,
    official_jsonl: Path,
    destination: Path,
    split: str,
) -> list[dict[str, Any]]:
    conversations = load_parquet_conversations(raw_parquet)
    gold_values = official_gold_values(official_jsonl)
    if len(conversations) != len(gold_values):
        raise ValueError(
            f"{split} length mismatch: {len(conversations)} conversations, "
            f"{len(gold_values)} official answers"
        )
    rows = []
    for index, (conversation, gold_value) in enumerate(
        zip(conversations, gold_values)
    ):
        user_messages(conversation)
        rows.append(
            {
                "split": split,
                "source_index": index,
                "conversations": conversation,
                "gold_value": gold_value,
                "gold_field": GOLD_FIELD,
                "gold_source": GOLD_SOURCE_TEMPLATE.format(split=split),
                "final_assistant_field": FINAL_ASSISTANT_FIELD,
            }
        )
    write_jsonl(destination, rows)
    return rows


def build_timed_split(
    rows: Sequence[dict[str, Any]],
    gaps: dict[str, Any],
) -> list[dict[str, Any]]:
    turn_counts = [len(user_messages(row["conversations"])) + 1 for row in rows]
    schedules = assign_relative_schedule(
        turn_counts,
        gaps["inter_turn_gaps"],
        gaps["session_start_gaps"],
    )
    timed: list[dict[str, Any]] = []
    for row, schedule in zip(rows, schedules):
        timed.append(
            build_conversation_record(
                split=str(row["split"]),
                source_index=int(row["source_index"]),
                conversation=row["conversations"],
                gold_value=int(row["gold_value"]),
                schedule=schedule,
            )
        )
    return timed


def write_timing_readme(path: Path, method: dict[str, Any]) -> None:
    inter = method["inter_turn_gap_seconds"]
    starts = method["session_start_gap_seconds"]
    text = f"""# Timed GSM8K multi-turn workload

Source: `euclaise/gsm8k_multiturn` test split ({method["timed_conversations"]} conversations), one JSON object per line in `gsm8k_multiturn_test.jsonl`.

The Hugging Face rows have a single column, `conversations` (a list of `{{role, content}}`). There is no answer column. `gold_value` is the integer from the aligned official GSM8K `answer` field (`####`), parsed by `get_answer_value`. `gold_field` is `answer` and `gold_source` is `datasets/gsm8k/openai_grade_school_math/test.jsonl`. The final assistant message is kept as `final_assistant_content` for inspection and is not sent to the model.

## Timing

Offsets are copied from `datasets/qwen_bailian/raw/qwen_traceA_blksz_16.jsonl` (sha256 `{method["trace"]["sha256"]}`).

Empirical inter-turn gaps: count {inter["count"]}, min {inter["min"]:.3f}s, median {inter["median"]:.3f}s, mean {inter["mean"]:.3f}s, p95 {inter["p95"]:.3f}s, max {inter["max"]:.3f}s.

Empirical session-start gaps: count {starts["count"]}, min {starts["min"]:.3f}s, median {starts["median"]:.3f}s, mean {starts["mean"]:.3f}s, p95 {starts["p95"]:.3f}s, max {starts["max"]:.3f}s.

Assignment, before `--time-scale`:

- Sort each gap multiset. Conversation `i`, boundary `b` (the gap before replay turn `b + 1`) uses `sha256("gap:{{i}}:{{b}}")` modulo the inter-turn gap count.
- `send_at_seconds` is the sum of those gaps from the start of the conversation. Turn 1 is 0.
- Conversation 0 starts at 0. Conversation `i` adds the session-start gap at `sha256("start:{{i}}")` to the previous conversation's start. That value is `conversation_start_seconds`.
- The runner schedules `(conversation_start_seconds + send_at_seconds) * time_scale`. The default `time_scale` is 1, so these trace seconds are used unchanged. The file itself is not pre-scaled.

The last turn (`kind` = `scoring`) is not in the source dataset. It asks for the original problem's numeric answer and is the only scored generation. Dataset assistant messages stay out of the prompt.

## Replay field mapping

| Timed JSONL | `ReplayTurn` |
| --- | --- |
| `session_id` | `session_id` |
| `source_index` | `root_chat_id` |
| `turns[].chat_id` / `parent_chat_id` / `turn` | same names |
| `(conversation_start_seconds + send_at_seconds) * time_scale` | `send_at_seconds` |
| tokenized user text (`delta`) | `delta_token_ids` |
| cumulative prompt tokens | `input_length` |
| `0` | `trace_output_length` |
"""
    path.write_text(text, encoding="utf-8")


def format_schedule(
    conversations: Sequence[dict[str, Any]],
    *,
    time_scale: float,
    content_limit: int = 160,
) -> str:
    lines: list[str] = []
    for conversation in conversations:
        start = float(conversation["conversation_start_seconds"]) * time_scale
        lines.append(
            f"{conversation['session_id']} gold={conversation['gold_value']} "
            f"conversation_start={start:.3f}s time_scale={time_scale:g} "
            f"turns={len(conversation['turns'])}"
        )
        for turn in conversation["turns"]:
            when = scheduled_send_seconds(conversation, turn, time_scale)
            text = " ".join(str(turn["content"]).split())
            if len(text) > content_limit:
                text = text[: content_limit - 3] + "..."
            lines.append(
                f"  turn {turn['turn']} kind={turn['kind']} "
                f"at {when:.3f}s relative={float(turn['send_at_seconds']):.3f}s "
                f"{text}"
            )
    return "\n".join(lines)


def prepare_dataset(
    *,
    multiturn_dir: Path = DEFAULT_MULTITURN_DIR,
    gsm8k_dir: Path = DEFAULT_GSM8K_DIR,
    trace_path: Path = DEFAULT_TRACE,
) -> dict[str, Any]:
    """Write normalized JSONL, the timed test split, and the timing note."""
    from experiments.scripts.qwen_bailian_trace import load_bailian_records
    from experiments.scripts.run_qwen_bailian_replay import trace_identifier

    raw_dir = multiturn_dir / "raw" / "data"
    train_rows = export_split_jsonl(
        raw_parquet=raw_dir / "train-00000-of-00001.parquet",
        official_jsonl=gsm8k_dir / "train.jsonl",
        destination=multiturn_dir / "train.jsonl",
        split="train",
    )
    test_rows = export_split_jsonl(
        raw_parquet=raw_dir / "test-00000-of-00001.parquet",
        official_jsonl=gsm8k_dir / "test.jsonl",
        destination=multiturn_dir / "test.jsonl",
        split="test",
    )
    gaps = collect_bailian_gaps(load_bailian_records(trace_path))
    timed_rows = build_timed_split(test_rows, gaps)
    timed_path = multiturn_dir / "timed" / "gsm8k_multiturn_test.jsonl"
    write_jsonl(timed_path, timed_rows)
    method = {
        "trace": trace_identifier(trace_path),
        "inter_turn_gap_seconds": gaps["inter_turn_gap_summary"],
        "session_start_gap_seconds": gaps["session_start_gap_summary"],
        "assignment": {
            "inter_turn": (
                "Sorted empirical Bailian inter-turn gaps. Boundary b of "
                "conversation i uses sha256('gap:{i}:{b}') modulo the gap count."
            ),
            "conversation_start": (
                "Conversation 0 starts at 0. Conversation i adds the sorted "
                "empirical session-start gap at sha256('start:{i}')."
            ),
            "send_at_seconds": (
                "Seconds from the start of that conversation, before "
                "--time-scale. The runner schedules "
                "(conversation_start_seconds + send_at_seconds) * time_scale."
            ),
            "default_time_scale": 1.0,
            "scoring_turn": (
                "One extra user turn is appended. It asks for the original "
                "problem's numeric answer and is the scored turn."
            ),
        },
        "timed_conversations": len(timed_rows),
        "timed_path": str(timed_path),
    }
    method_path = multiturn_dir / "timed" / "timing_method.json"
    method_path.write_text(
        json.dumps(method, indent=2),
        encoding="utf-8",
    )
    write_timing_readme(multiturn_dir / "timed" / "README.md", method)
    summary = {
        "train_conversations": len(train_rows),
        "test_conversations": len(test_rows),
        "train_message_counts": message_count_distribution(
            [row["conversations"] for row in train_rows]
        ),
        "test_message_counts": message_count_distribution(
            [row["conversations"] for row in test_rows]
        ),
        "official_gold_parsed": {
            "train": len(train_rows),
            "test": len(test_rows),
        },
        "timing": method,
    }
    return summary


def main() -> None:
    summary = prepare_dataset()
    printable = {
        "train_conversations": summary["train_conversations"],
        "test_conversations": summary["test_conversations"],
        "train_message_counts": summary["train_message_counts"],
        "test_message_counts": summary["test_message_counts"],
        "inter_turn_gap_seconds": summary["timing"]["inter_turn_gap_seconds"],
        "session_start_gap_seconds": summary["timing"][
            "session_start_gap_seconds"
        ],
        "timed_path": summary["timing"]["timed_path"],
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
