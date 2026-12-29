"""GSM8K helpers for the hierarchical KV resume-quality experiment.

This module has no vLLM or GPU dependency so CPU tests can exercise prompt
construction, extraction, pairing, and capacity preflight.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import operator
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

BLOCK_SIZE = 16
INVALID_ANSWER = -9999999
LOGGER = logging.getLogger(__name__)
RESULT_SCHEMA_VERSION = "hkv-gsm8k-resume-quality-1.0"
DEFAULT_BALLAST_SAFETY_MARGIN_BLOCKS = 16
DEFAULT_BALLAST_GENERATION_TOKENS = 1
DEFAULT_BALLAST_FILL_TOKEN_ID = 1
TURN1_INSTRUCTION = (
    "You will later solve the last problem. Read it carefully. "
    "Do not give the final numeric answer yet."
)
TURN2_TEXT = (
    "Now solve the last problem. Show brief reasoning and put the numeric "
    "answer on its own line as #### <number>."
)
EXCLUSION_NO_COMPLETE_BLOCKS = "no_complete_historical_blocks"
EXCLUSION_NOT_WARM_BEFORE_RESUME = (
    "complete_historical_blocks_not_warm_before_resume"
)
EXCLUSION_NO_RESUMED_MIXED_READ = "no_resumed_mixed_read_step"


@dataclass(frozen=True, slots=True)
class Gsm8kExample:
    index: int
    question: str
    answer: str
    gold_value: int


@dataclass(frozen=True, slots=True)
class Gsm8kSubset:
    train_path: Path
    test_path: Path
    train_sha256: str
    test_sha256: str
    shots: tuple[Gsm8kExample, ...]
    questions: tuple[Gsm8kExample, ...]


@dataclass(frozen=True, slots=True)
class PromptPlan:
    session_id: str
    question_index: int
    gold_value: int
    turn1_text: str
    turn2_text: str
    turn1_token_ids: tuple[int, ...]
    turn2_token_ids: tuple[int, ...]

    @property
    def turn1_token_count(self) -> int:
        return len(self.turn1_token_ids)

    @property
    def complete_historical_blocks(self) -> int:
        return self.turn1_token_count // BLOCK_SIZE

    @property
    def hot_blocks_turn1(self) -> int:
        if self.turn1_token_count <= 0:
            return 0
        return math.ceil(self.turn1_token_count / BLOCK_SIZE)


@dataclass(slots=True)
class SessionQuality:
    session_id: str
    question_index: int
    gold_value: int
    final_text: str
    extracted_value: int
    parse_failure: bool
    exact_match: bool
    complete_historical_blocks: int
    pre_resume_warm_confirmed: bool
    attention_had_warm_slots: bool
    mixed_read_steps: int
    warm_logical_blocks_observed: int
    exclusion_reason: str | None = None
    generated_token_ids: list[int] = field(default_factory=list)
    timed_out: bool = False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_gsm8k_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid GSM8K JSON on line {line_number} of {path}"
                ) from exc
            if "question" not in value or "answer" not in value:
                raise ValueError(
                    f"GSM8K record on line {line_number} of {path} "
                    "is missing question or answer"
                )
            records.append(value)
    if not records:
        raise ValueError(f"GSM8K file is empty: {path}")
    return records


# "2", "2.0", and "2.00" all become 2.0 so they compare equal to gold 2.
# Thousands separators (``2,125``) are part of a clean integer; official
# GSM8K writes some answers that way. Leading-dot decimals (``.5``) and
# space-grouped thousands (``1 000``) are accepted when the grouping is
# unambiguous.
_ANSWER_NUMBER = re.compile(r"-?(?:\d+(?:\.\d+)?|\.\d+)")
_INTEGER_WITH_SEPARATORS = (
    r"(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?: \d{3})+|\d+)"
)
_CLEAN_MARKER_ANSWER = re.compile(
    rf"[+-]?(?:{_INTEGER_WITH_SEPARATORS}(?:\.\d+)?|\.\d+)"
)
# After a clean number, leftover units or short remarks may follow.
# A letter glued to the number (``4S``, ``0.9x``, ``0x2a``) is not leftover
# wording; it is still rejected. An operator after the number (``2 + C``)
# is an unfinished expression, not a finished answer.
_LEADING_NUMBER_THEN_WORDS = re.compile(
    rf"([+-]?(?:{_INTEGER_WITH_SEPARATORS}(?:\.\d+)?|\.\d+))"
    r"(?:\s+|[.,;:!?]+(?:\s+|$))"
    r"(?![+\-*/])"
    r".+",
    re.DOTALL,
)
_SIMPLE_ARITHMETIC = re.compile(r"[0-9+\-*/().,\s]+")
_ANSWER_TAG = re.compile(r"</?answer>", re.IGNORECASE)
_ANSWER_PREFIX = re.compile(
    r"^(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:\-]?\s*",
    re.IGNORECASE,
)
_PAREN_CLEAN_NUMBER = re.compile(
    rf"\(\s*({_CLEAN_MARKER_ANSWER.pattern})\s*\)"
)
_ARITHMETIC_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _strip_math_wrappers(text: str) -> str:
    """Remove currency and LaTeX wrappers that still leave one answer."""
    text = text.strip().strip("$").strip()
    text = text.replace("$$", " ").strip()
    boxed = re.fullmatch(r"\\boxed\{(.*)\}", text, flags=re.DOTALL)
    if boxed is not None:
        text = boxed.group(1).strip()
    # Truncated ``\boxed{1000}`` tails often keep a trailing ``}`` or ``}$``.
    text = text.strip().rstrip("}").strip().strip("$").strip()
    return text


def _strip_leading_answer_punct(text: str) -> str:
    """Drop leading punctuation that is not part of a decimal number.

    ``: 42``, ``, 42``, and ``. 42`` become ``42``. ``.5`` stays a decimal.
    """
    text = text.strip()
    while text:
        first = text[0]
        if first in ":;,!?":
            text = text[1:].lstrip()
            continue
        if first == "." and (len(text) == 1 or not text[1].isdigit()):
            text = text[1:].lstrip()
            continue
        break
    return text


def _strip_answer_phrases(text: str) -> str:
    """Remove short answer labels that still leave one numeric value.

    ``answer: 42``, ``The final answer is 42``, and ``18</answer>`` keep the
    number. Prefix stripping runs before math-wrapper cleanup so a tail such
    as ``Final Answer: $$\\boxed{7}$$`` is not damaged by ``strip('$')``.
    """
    previous = None
    while text != previous:
        previous = text
        text = _ANSWER_TAG.sub(" ", text).strip()
        text = _strip_leading_answer_punct(text)
        stripped = _ANSWER_PREFIX.sub("", text, count=1).strip()
        if stripped != text:
            text = _strip_leading_answer_punct(stripped)
    return text


def _canonical_number_token(token: str) -> str:
    """Turn a clean marker number into a ``float()``-ready token."""
    return token.replace(",", "").replace(" ", "")


def _normalize_marker_tail(tail: str) -> str:
    """Strip wrappers that still leave one numeric GSM8K answer.

    Models often copy the prompt form ``#### <number>`` or wrap the value as
    ``#### <18>``. Trailing punctuation, currency marks, and surrounding
    whitespace are ignored.

    Additional patterns accepted after that cleanup:
    - LaTeX leftovers such as ``$ \\boxed{2} $``, ``1000}``, and ``2.18}$``
    - a wrapped number with leftover units, such as ``<80> miles.``
    - a placeholder followed by the value, such as ``<number>\\n40\\n</number>``
    - short answer phrases, such as ``answer: 42`` and ``The final answer is 42``
    - leading punctuation, such as ``: 42`` and ``. 42``
    - XML leftovers such as ``18</answer>``

    Bare placeholders (``#### <number>``) still leave no number. Simple
    arithmetic and leftover words are handled after this cleanup.
    """
    text = _strip_answer_phrases(tail)
    text = text.rstrip(".,;:!?").strip()
    text = _strip_math_wrappers(text)
    if text.startswith("<") and ">" in text:
        inner, _, rest = text[1:].partition(">")
        inner = inner.strip()
        rest = rest.strip().lstrip(".,;:!?").strip()
        rest = rest.replace("</number>", " ").strip()
        rest = _ANSWER_TAG.sub(" ", rest).strip()
        if inner.lower() == "number":
            text = rest
        elif rest == "" or rest.replace(",", "") == inner.replace(",", ""):
            # ``<18>``, ``<3240>.``, and ``<1> 1`` all name one number.
            text = inner
        elif _CLEAN_MARKER_ANSWER.fullmatch(inner) is not None:
            # ``<80> miles.`` still names 80; leftover units are ignored.
            text = inner
        elif rest == "" or _SIMPLE_ARITHMETIC.fullmatch(inner) is not None:
            text = inner
    text = text.rstrip(".,;:!?").strip()
    text = _strip_math_wrappers(text)
    text = text.replace("</number>", " ").strip()
    text = _ANSWER_TAG.sub(" ", text).strip()
    text = _strip_answer_phrases(text)
    text = text.rstrip(".,;:!?").strip()
    text = _strip_math_wrappers(text)
    parenthesized = _PAREN_CLEAN_NUMBER.fullmatch(text)
    if parenthesized is not None:
        text = parenthesized.group(1)
    return text


def _eval_arithmetic_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_arithmetic_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ARITHMETIC_OPS:
        return float(_ARITHMETIC_OPS[type(node.op)](_eval_arithmetic_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC_OPS:
        left = _eval_arithmetic_node(node.left)
        right = _eval_arithmetic_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("division by zero")
        return float(_ARITHMETIC_OPS[type(node.op)](left, right))
    raise ValueError("unsupported arithmetic")


def _eval_simple_arithmetic(text: str) -> float | None:
    """Evaluate a tail that is only numbers and ``+ - * / ( )``.

    ``40*10*1.2`` and ``7.50 + 1.50 + 1.00`` become their numeric value.
    Names, hex, and mixed algebra such as ``2 + C`` stay unparsed.
    """
    candidate = text.replace(",", "").strip()
    if (
        not candidate
        or _SIMPLE_ARITHMETIC.fullmatch(text) is None
        or not any(op in candidate for op in "+-*/")
    ):
        return None
    try:
        parsed = ast.parse(candidate, mode="eval")
        value = _eval_arithmetic_node(parsed)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _leading_number_before_words(text: str) -> str | None:
    """Return a clear leading number when leftover words follow it.

    ``18 eggs`` and ``80 miles.`` count. ``4S``, ``0x2a``, and ``2 + C`` do
    not, because the number is not a finished standalone value.
    """
    match = _LEADING_NUMBER_THEN_WORDS.fullmatch(text.strip())
    if match is None:
        return None
    return match.group(1)


def get_answer_value(answer_str: str) -> float | int:
    """Extract a numeric answer. ``2``, ``2.0``, and ``2.00`` all become 2.0.

    The text after the last ``####`` wins. Harmless wrappers such as
    ``<18>``, ``<number> 18``, ``$18``, and a trailing period are removed.
    After that cleanup the tail may also be a simple arithmetic expression,
    a LaTeX-wrapped number, a short answer phrase, a leading-dot decimal,
    space-grouped thousands, or a clear number followed by leftover words.
    A bare ``#### <number>`` placeholder still fails. Without a marker, the
    last number in the string is used. ``INVALID_ANSWER`` means extraction
    failed.
    """
    if "####" in answer_str:
        raw_tail = answer_str.rsplit("####", maxsplit=1)[-1]
        tail = _normalize_marker_tail(raw_tail)
        if _CLEAN_MARKER_ANSWER.fullmatch(tail) is not None:
            token = _canonical_number_token(tail)
        else:
            evaluated = _eval_simple_arithmetic(tail)
            if evaluated is not None:
                return evaluated
            leading = _leading_number_before_words(tail)
            if leading is None:
                LOGGER.warning(
                    "GSM8K answer after the last #### is not a usable number: %r; "
                    "treating this example as invalid",
                    raw_tail.strip(),
                )
                return INVALID_ANSWER
            token = _canonical_number_token(leading)
    else:
        numbers = _ANSWER_NUMBER.findall(answer_str.replace(",", ""))
        token = numbers[-1] if numbers else None
        if token is None:
            return INVALID_ANSWER
    try:
        return float(token)
    except ValueError:
        return INVALID_ANSWER


def extract_final_response(text: str) -> str:
    text = text.strip()
    if "</think>" in text:
        return text.rsplit("</think>", maxsplit=1)[-1].strip()
    return text


def _examples_from_records(
    records: Sequence[dict[str, Any]],
    *,
    start: int,
    limit: int,
    label: str,
) -> tuple[Gsm8kExample, ...]:
    selected = records[start : start + limit]
    if len(selected) < limit:
        raise ValueError(
            f"{label} needs {limit} examples starting at {start}; "
            f"only {len(records)} records are available"
        )
    examples: list[Gsm8kExample] = []
    for offset, record in enumerate(selected):
        gold = get_answer_value(str(record["answer"]))
        if gold == INVALID_ANSWER:
            raise ValueError(
                f"{label} example {start + offset} has no numeric gold answer"
            )
        examples.append(
            Gsm8kExample(
                index=start + offset,
                question=str(record["question"]),
                answer=str(record["answer"]),
                gold_value=gold,
            )
        )
    return tuple(examples)


def load_gsm8k_subset(
    dataset_dir: Path,
    *,
    num_questions: int,
    num_shots: int,
    start_index: int = 0,
    shot_start_index: int = 0,
) -> Gsm8kSubset:
    if num_questions <= 0:
        raise ValueError("num_questions must be positive")
    if num_shots < 0:
        raise ValueError("num_shots must be non-negative")
    if start_index < 0 or shot_start_index < 0:
        raise ValueError("dataset start indices must be non-negative")

    train_path = dataset_dir / "train.jsonl"
    test_path = dataset_dir / "test.jsonl"
    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            "local GSM8K JSONL was not found; expected "
            f"{train_path} and {test_path}. This harness does not download data."
        )
    train_records = load_gsm8k_jsonl(train_path)
    test_records = load_gsm8k_jsonl(test_path)
    shots = (
        _examples_from_records(
            train_records,
            start=shot_start_index,
            limit=num_shots,
            label="train shots",
        )
        if num_shots
        else ()
    )
    questions = _examples_from_records(
        test_records,
        start=start_index,
        limit=num_questions,
        label="test questions",
    )
    return Gsm8kSubset(
        train_path=train_path,
        test_path=test_path,
        train_sha256=sha256_file(train_path),
        test_sha256=sha256_file(test_path),
        shots=shots,
        questions=questions,
    )


def render_turn1_user_message(
    example: Gsm8kExample,
    shots: Sequence[Gsm8kExample],
) -> str:
    parts: list[str] = []
    for shot in shots:
        parts.append(f"Question: {shot.question}\nAnswer: {shot.answer}\n")
    parts.append(TURN1_INSTRUCTION)
    parts.append(f"Question: {example.question}")
    return "\n".join(parts)


def session_id_for_index(question_index: int) -> str:
    return f"gsm8k-{question_index:04d}"


def _to_nested_list(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    raise ValueError(
        f"unsupported tokenizer tensor type: {type(value).__name__}"
    )


def _is_tensor_like(value: Any) -> bool:
    if isinstance(value, (list, tuple, Mapping, str, bytes, bytearray)):
        return False
    shape = getattr(value, "shape", None)
    return shape is not None and hasattr(value, "tolist")


def _as_token_int(token: Any) -> int:
    if isinstance(token, (bool, str, bytes, bytearray)):
        raise ValueError(
            f"tokenizer produced a non-integral token value: {token!r}"
        )
    try:
        as_int = int(token)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"tokenizer produced a non-integral token value: {token!r}"
        ) from exc
    if as_int != token:
        raise ValueError(
            f"tokenizer produced a non-integral token value: {token!r}"
        )
    return as_int


def _row_to_token_tuple(row: Any) -> tuple[int, ...]:
    if isinstance(row, Mapping):
        raise ValueError(
            "tokenizer output row is a mapping; expected a sequence of token ids"
        )
    if isinstance(row, (str, bytes, bytearray)):
        raise ValueError("tokenizer output must be token ids, not text")
    if _is_tensor_like(row):
        shape = tuple(int(dim) for dim in row.shape)
        if len(shape) != 1:
            raise ValueError(
                "tokenizer output is a nested batch; expected one sequence"
            )
        row = _to_nested_list(row)
    if not isinstance(row, (list, tuple)):
        raise ValueError(
            f"unsupported tokenizer output type: {type(row).__name__}"
        )
    if not row:
        raise ValueError("tokenizer produced an empty token sequence")
    if row and isinstance(row[0], (list, tuple, Mapping)):
        raise ValueError(
            "tokenizer output is a nested batch; expected one sequence"
        )
    if row and _is_tensor_like(row[0]):
        raise ValueError(
            "tokenizer output is a nested batch; expected one sequence"
        )
    return tuple(_as_token_int(token) for token in row)


def normalize_token_ids(value: Any) -> tuple[int, ...]:
    """Normalize tokenizer output to a single sequence of token ids."""
    if isinstance(value, Mapping):
        if "input_ids" not in value:
            raise ValueError("tokenizer output mapping is missing 'input_ids'")
        value = value["input_ids"]
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError("tokenizer output must be token ids, not text")
    if value is None:
        raise ValueError("tokenizer produced an empty token sequence")

    if _is_tensor_like(value):
        shape = tuple(int(dim) for dim in value.shape)
        if len(shape) == 0:
            raise ValueError("tokenizer output is a scalar, not a token sequence")
        if len(shape) > 2:
            raise ValueError(
                f"tokenizer output has rank {len(shape)}; expected a single "
                "sequence or a batch of shape [1, seq]"
            )
        if len(shape) == 2 and shape[0] != 1:
            raise ValueError(
                f"tokenizer output contains {shape[0]} batch rows; "
                "expected one sequence"
            )
        nested = _to_nested_list(value)
        if len(shape) == 1:
            return _row_to_token_tuple(nested)
        return _row_to_token_tuple(nested[0])

    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("tokenizer produced an empty token sequence")
        first = value[0]
        batched = (
            isinstance(first, (list, tuple, Mapping))
            or _is_tensor_like(first)
        )
        if batched:
            if len(value) != 1:
                raise ValueError(
                    f"tokenizer output contains {len(value)} batch rows; "
                    "expected one sequence"
                )
            return _row_to_token_tuple(value[0])
        return _row_to_token_tuple(value)

    raise ValueError(
        f"unsupported tokenizer output type: {type(value).__name__}"
    )


def _tokenize_chat_user(tokenizer: Any, user_text: str) -> tuple[int, ...]:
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


def _tokenize_plain(tokenizer: Any, text: str) -> tuple[int, ...]:
    return normalize_token_ids(tokenizer.encode(text))


def build_prompt_plans(
    subset: Gsm8kSubset,
    tokenizer: Any,
) -> list[PromptPlan]:
    plans: list[PromptPlan] = []
    for example in subset.questions:
        turn1_text = render_turn1_user_message(example, subset.shots)
        plans.append(
            PromptPlan(
                session_id=session_id_for_index(example.index),
                question_index=example.index,
                gold_value=example.gold_value,
                turn1_text=turn1_text,
                turn2_text=TURN2_TEXT,
                turn1_token_ids=_tokenize_chat_user(tokenizer, turn1_text),
                turn2_token_ids=_tokenize_plain(tokenizer, TURN2_TEXT),
            )
        )
    return plans


def complete_historical_indices(complete_historical_blocks: int) -> list[int]:
    return list(range(complete_historical_blocks))


def residency_entry_key(item: Any) -> tuple[str, int, int] | None:
    """Parse inspect_hkv_request residency keys in tuple or JSON-list form.

    Expected key: (request_id, kv_group, logical_block_index).
    """
    key = item.get("key") if isinstance(item, dict) else item
    if not isinstance(key, (list, tuple)) or len(key) < 3:
        return None
    try:
        return str(key[0]), int(key[1]), int(key[2])
    except (TypeError, ValueError):
        return None


def warm_logical_indices(
    residency: Iterable[dict[str, Any]],
    *,
    request_id: str | None = None,
    kv_group: int = 0,
) -> set[int]:
    indices: set[int] = set()
    expected_request = None if request_id is None else str(request_id)
    for item in residency:
        parsed = residency_entry_key(item)
        if parsed is None:
            continue
        item_request, item_group, logical_index = parsed
        if item_group != int(kv_group):
            continue
        if expected_request is not None and item_request != expected_request:
            continue
        indices.add(logical_index)
    return indices


def complete_blocks_are_warm(
    *,
    complete_historical_blocks: int,
    residency: Iterable[dict[str, Any]],
    block_ids: Sequence[int] | None = None,
    request_id: str | None = None,
    kv_group: int = 0,
) -> bool:
    """Confirm every complete historical logical block is in WARM residency.

    Physical HOT ``block_ids``, ``warm_slot_id``, and
    ``temporary_shadow_hot_block_id`` are not logical indices. The incomplete
    tail block may remain HOT.
    """
    if complete_historical_blocks <= 0:
        return False
    expected = set(complete_historical_indices(complete_historical_blocks))
    observed = warm_logical_indices(
        residency,
        request_id=request_id,
        kv_group=kv_group,
    )
    if not expected.issubset(observed):
        return False
    if block_ids is None:
        return True
    return len(block_ids) >= complete_historical_blocks


def mixed_exclusion_reason(
    *,
    complete_historical_blocks: int,
    pre_resume_warm_confirmed: bool,
    attention_had_warm_slots: bool,
) -> str | None:
    if complete_historical_blocks <= 0:
        return EXCLUSION_NO_COMPLETE_BLOCKS
    if not pre_resume_warm_confirmed:
        return EXCLUSION_NOT_WARM_BEFORE_RESUME
    if not attention_had_warm_slots:
        return EXCLUSION_NO_RESUMED_MIXED_READ
    return None


def score_generated_text(
    text: str, gold_value: int | float
) -> tuple[float | int, bool, bool]:
    """Numeric exact match. ``2.0`` equals gold ``2``."""
    extracted = get_answer_value(extract_final_response(text))
    parse_failure = extracted == INVALID_ANSWER
    exact_match = (not parse_failure) and extracted == gold_value
    return extracted, parse_failure, exact_match


def _exact_match_stats(
    sessions: Sequence[SessionQuality],
) -> tuple[int, int, float | None]:
    """Return ``(n, n_exact_match, rate)`` for one completed-session subset."""
    count = len(sessions)
    n_exact = sum(1 for session in sessions if session.exact_match)
    rate = n_exact / count if count else None
    return count, n_exact, rate


def quality_summary(
    sessions: Sequence[SessionQuality],
    *,
    kv_mode: str,
) -> dict[str, Any]:
    """Summarize exact-match accuracy for completed (non-timed-out) sessions.

    Three rates are stored in addition to the historical eligibility counts.
    Timed-out sessions are omitted from all three:

    - ``all_sessions_accuracy``: exact match over every completed session,
      regardless of where its blocks lived.
    - ``warm_at_resume_accuracy``: exact match over sessions with
      ``pre_resume_warm_confirmed``.
    - ``mixed_read_accuracy``: exact match over sessions with
      ``mixed_read_steps > 0``.

    In mixed mode ``accuracy_exact_match`` is ``warm_at_resume_accuracy``,
    so existing readers of that field still receive the pure-WARM score.
    In every other mode it stays the exact-match rate over all completed
    sessions, the same value as ``all_sessions_accuracy``. ``n_eligible``
    and the top-level ``n_exact_match`` still describe the historical
    eligibility filter (mixed mode also requires a resumed mixed-read
    step) and are not the denominators of these three rates.
    """
    timed_out = [session for session in sessions if session.timed_out]
    completed = [session for session in sessions if not session.timed_out]
    if kv_mode == "mixed":
        eligible = [
            session for session in completed if session.exclusion_reason is None
        ]
    else:
        eligible = completed
    parse_failures = sum(1 for session in eligible if session.parse_failure)
    exact = sum(1 for session in eligible if session.exact_match)
    confirmed = sum(
        1
        for session in completed
        if session.pre_resume_warm_confirmed and session.attention_had_warm_slots
    )
    n_eligible = len(eligible)
    n_completed, n_all_exact, all_sessions_accuracy = _exact_match_stats(
        completed
    )
    n_warm, n_warm_exact, warm_at_resume_accuracy = _exact_match_stats(
        [
            session
            for session in completed
            if session.pre_resume_warm_confirmed
        ]
    )
    n_mixed_read, n_mixed_exact, mixed_read_accuracy = _exact_match_stats(
        [session for session in completed if session.mixed_read_steps > 0]
    )
    if kv_mode == "mixed":
        accuracy_exact_match = warm_at_resume_accuracy
    else:
        accuracy_exact_match = all_sessions_accuracy
    return {
        "n_selected": len(sessions),
        "n_completed": len(completed),
        "n_timed_out": len(timed_out),
        "n_eligible": n_eligible,
        "n_excluded": len(completed) - n_eligible,
        "n_confirmed_warm_or_mixed_read": confirmed,
        "fraction_confirmed_warm_or_mixed_read": (
            confirmed / len(completed) if completed else 0.0
        ),
        "n_parse_failures": parse_failures,
        "n_exact_match": exact,
        "accuracy_exact_match": accuracy_exact_match,
        "all_sessions_accuracy": all_sessions_accuracy,
        "warm_at_resume_accuracy": warm_at_resume_accuracy,
        "mixed_read_accuracy": mixed_read_accuracy,
        "accuracy_counts": {
            "all_sessions": {
                "n_completed": n_completed,
                "n_exact_match": n_all_exact,
            },
            "warm_at_resume": {
                "n_warm": n_warm,
                "n_exact_match": n_warm_exact,
            },
            "mixed_read": {
                "n_mixed_read": n_mixed_read,
                "n_exact_match": n_mixed_exact,
            },
        },
        "excluded_sessions": [
            {
                "session_id": session.session_id,
                "question_index": session.question_index,
                "reason": session.exclusion_reason,
            }
            for session in completed
            if session.exclusion_reason is not None
        ],
        "timed_out_sessions": [
            {
                "session_id": session.session_id,
                "question_index": session.question_index,
            }
            for session in timed_out
        ],
    }


def pair_quality(
    all_hot: Sequence[SessionQuality],
    mixed: Sequence[SessionQuality],
) -> dict[str, Any]:
    mixed_by_id = {session.session_id: session for session in mixed}
    paired: list[tuple[SessionQuality, SessionQuality]] = []
    missing: list[str] = []
    for session in all_hot:
        other = mixed_by_id.get(session.session_id)
        if other is None:
            missing.append(session.session_id)
            continue
        if session.timed_out or other.timed_out or other.exclusion_reason is not None:
            continue
        paired.append((session, other))

    identical = 0
    divergent = 0
    only_all_hot = 0
    only_mixed = 0
    both_correct = 0
    both_wrong = 0
    for left, right in paired:
        if left.extracted_value == right.extracted_value:
            identical += 1
        else:
            divergent += 1
        if left.exact_match and right.exact_match:
            both_correct += 1
        elif left.exact_match and not right.exact_match:
            only_all_hot += 1
        elif right.exact_match and not left.exact_match:
            only_mixed += 1
        else:
            both_wrong += 1

    return {
        "n_paired_eligible": len(paired),
        "n_missing_from_mixed": missing,
        "n_identical_extracted_answers": identical,
        "n_divergent_extracted_answers": divergent,
        "n_only_all_hot_correct": only_all_hot,
        "n_only_mixed_correct": only_mixed,
        "n_both_correct": both_correct,
        "n_both_wrong": both_wrong,
    }


def prompt_fingerprint_fields(plans: Sequence[PromptPlan]) -> dict[str, Any]:
    return {
        "session_ids": [plan.session_id for plan in plans],
        "question_indices": [plan.question_index for plan in plans],
        "turn1_token_sha256": sha256_json(
            [list(plan.turn1_token_ids) for plan in plans]
        ),
        "turn2_token_sha256": sha256_json(
            [list(plan.turn2_token_ids) for plan in plans]
        ),
        "turn2_text": TURN2_TEXT,
    }


def exact_length_token_ids(
    length: int,
    *,
    fill_token_id: int = DEFAULT_BALLAST_FILL_TOKEN_ID,
) -> tuple[int, ...]:
    """Build a deterministic token sequence of exactly ``length`` ids."""
    if length < 0:
        raise ValueError("token length must be non-negative")
    return (int(fill_token_id),) * int(length)


def divide_blocks_across_sessions(
    total_blocks: int,
    num_sessions: int,
) -> tuple[int, ...]:
    """Spread ``total_blocks`` across sessions, giving remainder to the first."""
    if num_sessions < 0:
        raise ValueError("num_sessions must be non-negative")
    if total_blocks < 0:
        raise ValueError("total_blocks must be non-negative")
    if num_sessions == 0:
        return ()
    base, remainder = divmod(int(total_blocks), int(num_sessions))
    return tuple(base + (1 if index < remainder else 0) for index in range(num_sessions))


def plan_ballast_allocation(
    *,
    kv_mode: str,
    usable_hot_blocks: int | None,
    demotion_start_utilization: float | None,
    total_hot_blocks_turn1: int,
    num_ballast_sessions: int,
    max_model_len: int,
    safety_margin_blocks: int = DEFAULT_BALLAST_SAFETY_MARGIN_BLOCKS,
    generation_tokens: int = DEFAULT_BALLAST_GENERATION_TOKENS,
    fill_token_id: int = DEFAULT_BALLAST_FILL_TOKEN_ID,
) -> dict[str, Any]:
    """Plan exact Mixed-mode ballast HOT blocks, tokens, and refusal reasons."""
    if safety_margin_blocks < 0:
        raise ValueError("safety_margin_blocks must be non-negative")
    if generation_tokens < 0:
        raise ValueError("generation_tokens must be non-negative")
    if max_model_len <= 0:
        raise ValueError("max_model_len must be positive")

    pressure_target = (
        None
        if usable_hot_blocks is None or demotion_start_utilization is None
        else math.ceil(demotion_start_utilization * usable_hot_blocks)
    )
    target_hot_blocks = (
        None
        if pressure_target is None
        else pressure_target + int(safety_margin_blocks)
    )
    required_blocks = 0
    if (
        kv_mode == "mixed"
        and target_hot_blocks is not None
        and total_hot_blocks_turn1 < target_hot_blocks
    ):
        required_blocks = target_hot_blocks - total_hot_blocks_turn1

    blocks_per_request = divide_blocks_across_sessions(
        required_blocks,
        num_ballast_sessions if kv_mode == "mixed" else 0,
    )
    prompt_tokens_per_request = tuple(
        blocks * BLOCK_SIZE for blocks in blocks_per_request
    )
    generation_tokens_per_request = tuple(
        int(generation_tokens) if blocks > 0 else 0
        for blocks in blocks_per_request
    )
    requests = [
        {
            "request_id": f"gsm8k-ballast-{index:03d}",
            "planned_blocks": blocks,
            "prompt_tokens": prompt_tokens,
            "generation_tokens": gen_tokens,
            "prompt_token_ids": exact_length_token_ids(
                prompt_tokens,
                fill_token_id=fill_token_id,
            ),
            "total_tokens": prompt_tokens + gen_tokens,
        }
        for index, (blocks, prompt_tokens, gen_tokens) in enumerate(
            zip(
                blocks_per_request,
                prompt_tokens_per_request,
                generation_tokens_per_request,
            )
        )
    ]
    launched = [item for item in requests if item["planned_blocks"] > 0]
    max_request_tokens = max(
        (item["total_tokens"] for item in launched),
        default=0,
    )
    reasons: list[str] = []
    if kv_mode == "mixed" and num_ballast_sessions <= 0:
        reasons.append("mixed mode requires a positive --num-ballast-sessions")
    if launched and max_request_tokens > max_model_len:
        reasons.append(
            "required per-request ballast length "
            f"({max_request_tokens} tokens) exceeds --max-model-len "
            f"({max_model_len})"
        )
    remaining_hot = (
        None
        if usable_hot_blocks is None
        else max(usable_hot_blocks - total_hot_blocks_turn1, 0)
    )
    if (
        kv_mode == "mixed"
        and remaining_hot is not None
        and required_blocks > remaining_hot
    ):
        reasons.append(
            "remaining HOT after evaluated turn 1 "
            f"({remaining_hot}) cannot hold planned ballast "
            f"({required_blocks} HOT blocks, including safety margin "
            f"{safety_margin_blocks})"
        )
    total_planned = sum(blocks_per_request)
    estimated_peak = total_hot_blocks_turn1 + total_planned
    return {
        "safety_margin_blocks": int(safety_margin_blocks),
        "demotion_start_hot_blocks": pressure_target,
        "target_hot_blocks": target_hot_blocks,
        "required_ballast_blocks": required_blocks,
        "num_ballast_sessions": num_ballast_sessions,
        "planned_blocks_per_request": list(blocks_per_request),
        "prompt_tokens_per_request": list(prompt_tokens_per_request),
        "generation_tokens_per_request": list(generation_tokens_per_request),
        "generation_tokens": int(generation_tokens),
        "total_planned_ballast_blocks": total_planned,
        "estimated_peak_hot_blocks": estimated_peak,
        "max_request_tokens": max_request_tokens,
        "fill_token_id": int(fill_token_id),
        "requests": requests,
        "launched_request_ids": [item["request_id"] for item in launched],
        "refusal_reasons": reasons,
    }


def accuracy_batches(
    plans: Sequence[PromptPlan],
    batch_size: int,
) -> list[list[PromptPlan]]:
    """Split evaluated plans into launch groups.

    ``batch_size`` of 0 keeps every plan in one group, which is the
    historical all-at-once launch.
    """
    if batch_size < 0:
        raise ValueError("accuracy batch size must be non-negative")
    items = list(plans)
    if not items:
        return []
    if batch_size == 0 or batch_size >= len(items):
        return [items]
    return [
        items[start : start + batch_size]
        for start in range(0, len(items), batch_size)
    ]


def plan_batch_ballast(
    *,
    kv_mode: str,
    usable_hot_blocks: int | None,
    demotion_start_utilization: float | None,
    total_hot_blocks_turn1: int,
    num_ballast_sessions: int,
    max_model_len: int,
    max_num_seqs: int,
    evaluated_sessions: int,
    allow_extra_ballast_sessions: bool,
    safety_margin_blocks: int = DEFAULT_BALLAST_SAFETY_MARGIN_BLOCKS,
    generation_tokens: int = DEFAULT_BALLAST_GENERATION_TOKENS,
    fill_token_id: int = DEFAULT_BALLAST_FILL_TOKEN_ID,
) -> dict[str, Any]:
    """Plan ballast for one evaluated batch.

    A small batch sits far below the demotion threshold, so the configured
    ballast session count can make one filler longer than ``max_model_len``.
    When this run is actually batched, add ballast sessions until each
    filler fits, without exceeding the sequence cap. A single all-at-once
    group keeps the configured count.
    """
    sessions = max(int(num_ballast_sessions), 0)
    plan = plan_ballast_allocation(
        kv_mode=kv_mode,
        usable_hot_blocks=usable_hot_blocks,
        demotion_start_utilization=demotion_start_utilization,
        total_hot_blocks_turn1=total_hot_blocks_turn1,
        num_ballast_sessions=sessions,
        max_model_len=max_model_len,
        safety_margin_blocks=safety_margin_blocks,
        generation_tokens=generation_tokens,
        fill_token_id=fill_token_id,
    )
    if not allow_extra_ballast_sessions or kv_mode != "mixed" or sessions <= 0:
        return plan
    session_cap = max(sessions, int(max_num_seqs) - max(int(evaluated_sessions), 0))
    while sessions < session_cap and any(
        "max-model-len" in reason for reason in plan["refusal_reasons"]
    ):
        sessions += 1
        plan = plan_ballast_allocation(
            kv_mode=kv_mode,
            usable_hot_blocks=usable_hot_blocks,
            demotion_start_utilization=demotion_start_utilization,
            total_hot_blocks_turn1=total_hot_blocks_turn1,
            num_ballast_sessions=sessions,
            max_model_len=max_model_len,
            safety_margin_blocks=safety_margin_blocks,
            generation_tokens=generation_tokens,
            fill_token_id=fill_token_id,
        )
    return plan


def _unique_reasons(reasons: Sequence[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for reason in reasons:
        if reason in seen:
            continue
        seen.add(reason)
        unique.append(reason)
    return unique


def _public_ballast_plan(ballast_plan: dict[str, Any]) -> dict[str, Any]:
    public = {
        key: value
        for key, value in ballast_plan.items()
        if key != "requests"
    }
    public["requests"] = [
        {
            "request_id": item["request_id"],
            "planned_blocks": item["planned_blocks"],
            "prompt_tokens": item["prompt_tokens"],
            "generation_tokens": item["generation_tokens"],
            "total_tokens": item["total_tokens"],
        }
        for item in ballast_plan["requests"]
    ]
    return public


def build_capacity_report(
    plans: Sequence[PromptPlan],
    *,
    kv_mode: str,
    memory_budget: dict[str, Any],
    warm_pool_blocks: int,
    demotion_start_utilization: float | None,
    num_ballast_sessions: int,
    max_num_seqs: int,
    max_model_len: int,
    safety_margin_blocks: int = DEFAULT_BALLAST_SAFETY_MARGIN_BLOCKS,
    ballast_generation_tokens: int = DEFAULT_BALLAST_GENERATION_TOKENS,
    accuracy_batch_size: int = 0,
) -> dict[str, Any]:
    per_question = [
        {
            "session_id": plan.session_id,
            "question_index": plan.question_index,
            "turn1_token_count": plan.turn1_token_count,
            "turn2_token_count": len(plan.turn2_token_ids),
            "complete_historical_blocks": plan.complete_historical_blocks,
            "hot_blocks_turn1": plan.hot_blocks_turn1,
            "exceeds_max_model_len": (
                plan.turn1_token_count + len(plan.turn2_token_ids)
                > max_model_len
            ),
        }
        for plan in plans
    ]
    total_complete = sum(plan.complete_historical_blocks for plan in plans)
    total_hot_turn1 = sum(plan.hot_blocks_turn1 for plan in plans)
    derived_hot = memory_budget.get("derived_num_gpu_blocks")
    usable_hot = (
        None if derived_hot is None else max(derived_hot - 1, 0)
    )
    start = demotion_start_utilization
    batches = accuracy_batches(plans, accuracy_batch_size)
    multiple_batches = len(batches) > 1
    batch_rows: list[dict[str, Any]] = []
    batch_plans: list[dict[str, Any]] = []
    for index, batch in enumerate(batches):
        hot = sum(plan.hot_blocks_turn1 for plan in batch)
        complete = sum(plan.complete_historical_blocks for plan in batch)
        ballast = plan_batch_ballast(
            kv_mode=kv_mode,
            usable_hot_blocks=usable_hot,
            demotion_start_utilization=start,
            total_hot_blocks_turn1=hot,
            num_ballast_sessions=num_ballast_sessions,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            evaluated_sessions=len(batch),
            allow_extra_ballast_sessions=multiple_batches,
            safety_margin_blocks=safety_margin_blocks,
            generation_tokens=ballast_generation_tokens,
        )
        batch_plans.append(ballast)
        batch_rows.append(
            {
                "batch_index": index,
                "num_sessions": len(batch),
                "session_ids": [plan.session_id for plan in batch],
                "hot_blocks_turn1": hot,
                "complete_historical_blocks": complete,
                "num_ballast_sessions": ballast["num_ballast_sessions"],
                "required_ballast_blocks": ballast["required_ballast_blocks"],
                "estimated_peak_hot_blocks": ballast[
                    "estimated_peak_hot_blocks"
                ],
                "max_request_tokens": ballast["max_request_tokens"],
            }
        )
    if batch_plans:
        selected_index = max(
            range(len(batch_plans)),
            key=lambda index: batch_plans[index]["estimated_peak_hot_blocks"],
        )
        ballast_plan = batch_plans[selected_index]
        selected_hot = batch_rows[selected_index]["hot_blocks_turn1"]
        selected_complete = batch_rows[selected_index][
            "complete_historical_blocks"
        ]
    else:
        ballast_plan = plan_batch_ballast(
            kv_mode=kv_mode,
            usable_hot_blocks=usable_hot,
            demotion_start_utilization=start,
            total_hot_blocks_turn1=0,
            num_ballast_sessions=num_ballast_sessions,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            evaluated_sessions=0,
            allow_extra_ballast_sessions=False,
            safety_margin_blocks=safety_margin_blocks,
            generation_tokens=ballast_generation_tokens,
        )
        selected_hot = 0
        selected_complete = 0
    peak_hot = max(
        (row["hot_blocks_turn1"] for row in batch_rows),
        default=0,
    )
    peak_complete = max(
        (row["complete_historical_blocks"] for row in batch_rows),
        default=0,
    )
    pressure_target = ballast_plan["demotion_start_hot_blocks"]
    ballast_hot_needed = 0
    if (
        kv_mode == "mixed"
        and pressure_target is not None
        and selected_hot < pressure_target
    ):
        ballast_hot_needed = pressure_target - selected_hot

    reasons: list[str] = []
    if any(item["exceeds_max_model_len"] for item in per_question):
        reasons.append("at least one prompt exceeds --max-model-len")
    if any(plan.turn1_token_count <= 0 for plan in plans):
        reasons.append("a turn-1 prompt tokenized to zero tokens")
    hot_scope = " in one batch" if multiple_batches else ""
    if kv_mode == "mixed":
        if any(plan.complete_historical_blocks <= 0 for plan in plans):
            reasons.append(
                "a scored session has no complete historical block, so WARM "
                "confirmation of history is impossible"
            )
        if derived_hot is None:
            reasons.append(
                "explicit --total-kv-budget-bytes is required to assess HOT "
                "capacity"
            )
        else:
            assert usable_hot is not None
            if peak_hot > usable_hot:
                reasons.append(
                    "evaluated turn-1 HOT blocks"
                    f"{hot_scope} ({peak_hot}) exceed usable HOT capacity "
                    f"({usable_hot})"
                )
            if peak_complete > warm_pool_blocks:
                warm_label = (
                    "complete historical blocks in one batch"
                    if multiple_batches
                    else "total complete historical blocks"
                )
                reasons.append(
                    f"{warm_label} ({peak_complete}) exceed WARM pool "
                    f"({warm_pool_blocks})"
                )
            too_large = [
                plan.session_id
                for plan in plans
                if plan.complete_historical_blocks > warm_pool_blocks
            ]
            if too_large:
                reasons.append(
                    "a session's complete historical blocks exceed the WARM "
                    f"pool: {too_large}"
                )
        if batch_rows:
            required_seqs = max(
                row["num_sessions"] + max(int(row["num_ballast_sessions"]), 0)
                for row in batch_rows
            )
        else:
            required_seqs = max(num_ballast_sessions, 0)
        if required_seqs > max_num_seqs:
            reasons.append(
                "evaluated plus ballast sessions "
                f"({required_seqs}) exceed --max-num-seqs ({max_num_seqs})"
            )
        for plan in batch_plans:
            reasons.extend(plan["refusal_reasons"])
    elif derived_hot is not None and usable_hot is not None:
        if peak_hot > usable_hot:
            reasons.append(
                "evaluated turn-1 HOT blocks"
                f"{hot_scope} ({peak_hot}) exceed usable HOT capacity "
                f"({usable_hot})"
            )

    reasons = _unique_reasons(reasons)
    peak = {
        "evaluated_hot_blocks_after_turn1": selected_hot,
        "evaluated_complete_historical_blocks": selected_complete,
        "ballast_hot_blocks_to_reach_demotion_start": ballast_hot_needed,
        "ballast_safety_margin_blocks": ballast_plan["safety_margin_blocks"],
        "total_planned_ballast_blocks": ballast_plan[
            "total_planned_ballast_blocks"
        ],
        "planned_blocks_per_ballast_request": ballast_plan[
            "planned_blocks_per_request"
        ],
        "prompt_tokens_per_ballast_request": ballast_plan[
            "prompt_tokens_per_request"
        ],
        "generation_tokens_per_ballast_request": ballast_plan[
            "generation_tokens_per_request"
        ],
        "estimated_peak_hot_blocks": ballast_plan["estimated_peak_hot_blocks"],
        "estimated_peak_warm_blocks": (
            peak_complete if kv_mode == "mixed" else 0
        ),
    }
    public_ballast_plan = _public_ballast_plan(ballast_plan)
    feasible = not reasons
    reported_batch_size = 0 if accuracy_batch_size <= 0 else int(accuracy_batch_size)
    return {
        "block_size": BLOCK_SIZE,
        "kv_mode": kv_mode,
        "questions": per_question,
        "accuracy_batch_size": reported_batch_size,
        "num_accuracy_batches": len(batches),
        "peak_batch_hot_blocks_turn1": peak_hot,
        "peak_batch_complete_historical_blocks": peak_complete,
        "accuracy_batches": batch_rows,
        "total_complete_historical_blocks": total_complete,
        "total_hot_blocks_turn1": total_hot_turn1,
        "derived_hot_block_capacity": derived_hot,
        "usable_hot_blocks": usable_hot,
        "configured_warm_slot_capacity": (
            warm_pool_blocks if kv_mode == "mixed" else 0
        ),
        "demotion_start_utilization": start,
        "num_ballast_sessions": num_ballast_sessions,
        "ballast_plan": public_ballast_plan,
        "estimated_peak_requirement": peak,
        "can_satisfy_per_session_warm_confirmation": (
            feasible if kv_mode == "mixed" else True
        ),
        "feasible": feasible,
        "refusal_reasons": reasons,
    }


def fingerprint_differences(
    current: Any,
    baseline: Any,
    prefix: str = "",
) -> list[str]:
    if isinstance(current, dict) and isinstance(baseline, dict):
        keys = sorted(set(current) | set(baseline))
        differences: list[str] = []
        for key in keys:
            child = f"{prefix}.{key}" if prefix else str(key)
            if key not in current:
                differences.append(f"missing {child}")
                continue
            if key not in baseline:
                differences.append(f"extra {child}")
                continue
            differences.extend(
                fingerprint_differences(current[key], baseline[key], child)
            )
        return differences
    return [] if current == baseline else [prefix or "value"]
