"""Timed multi-turn GSM8K exact-match replay.

Sessions stay open across turns through the same streaming-input path as
``run_qwen_bailian_replay.py``. Idle gaps come from the timed JSONL, scaled
by ``--time-scale``. HOT/WARM demotion and idle-session eviction are the
engine's existing settings; this script only selects the KV mode and budget.

Result JSON adds ``completed_sessions`` and ``accuracy_exact_match`` next to
the Bailian counts ``selected_sessions``, ``evicted_sessions``, and
``recomputed_sessions``. ``hkv_observation``, ``persistent_kv_memory_budget``,
and ``runtime_persistent_kv_memory`` are unchanged in meaning.

``--temperature`` defaults to 0, which is greedy decoding. Pass a value in
``[0, 2]`` to sample instead. ``--seed`` still sets the engine and request
seeds.

``--time-scale`` defaults to 1, so the stored Bailian gaps are real seconds.
Demotion starts only at ``--demotion-start-utilization`` and only for a
session that is idle between turns. On the 3.5 GiB budget that line is 1062
of 1516 usable HOT blocks. The stored session-start gaps land all 150 conversations inside the first
minute. ``--min-session-start-gap 15`` raises later starts in memory so
consecutive conversations are at least 15s apart. Inter-turn gaps stay as
stored, and the last send remains inside the 7200s timeout.

The real-time mixed run is::

    python experiments/scripts/run_gsm8k_multiturn_replay.py \\
      --kv-mode mixed --warm-dtype int8 \\
      --total-kv-budget-bytes 3758096384 \\
      --warm-pool-blocks 1024 \\
      --demotion-start-utilization 0.70 \\
      --demotion-stop-utilization 0.55 \\
      --min-session-start-gap 15 \\
      --max-sessions 150 --time-scale 1.0 --timeout 7200 \\
      --result-json experiments/results/gsm8k_multiturn/mixed_150.json

Stdout and stderr, including the engine process, are also appended to the
result path with a ``.log`` suffix. The terminal still shows the same text.
The command above writes ``experiments/results/gsm8k_multiturn/mixed_150.log``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.scripts.gsm8k_multiturn import (
    DEFAULT_TIMED_PATH,
    accuracy_summary,
    apply_min_session_start_gap,
    attach_original_questions,
    build_replay_turns,
    decode_token_ids,
    format_schedule,
    load_timed_conversations,
    score_completed_text,
    select_conversations,
)
from experiments.scripts.hkv_gsm8k import plan_batch_ballast
from experiments.scripts.run_qwen_bailian_replay import (
    TOTAL_KV_BUDGET_ENV,
    apply_hkv_environment,
    build_engine_args_kwargs,
    build_runtime_memory_accounting,
    build_termination,
    build_timeout_runtime_snapshot,
    cli_exit_status,
    collect_session_progress,
    compute_run_metrics,
    compute_turn_metrics_summary,
    create_engine,
    derive_persistent_kv_budget,
    drain_warm_residency,
    get_git_metadata,
    inspect_worker,
    observe_hkv,
    percentile,
    print_replay_progress,
    read_concurrent_session_observation,
    run_session,
    session_results_from_outcomes,
    trace_identifier,
    update_observation,
    utc_now,
    validate_final_turn_generation_limits,
    validate_runtime_memory_accounting,
    validate_timing_and_turns,
    warm_dtype_name,
)

RESULT_SCHEMA_VERSION = "gsm8k-multiturn-replay-1.0"
DRY_RUN_CONVERSATIONS = 5
DEFAULT_TIME_SCALE = 1.0
DEFAULT_MAX_TOKENS_PER_TURN = 512
SESSION_STALL_LOG_SECONDS = 30.0
# Prefill of the filler sessions, then one demotion step. Fail here instead
# of sitting through the replay timeout with WARM still empty.
PRESSURE_BALLAST_WARM_TIMEOUT_SECONDS = 180.0


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        try:
            written = os.write(fd, view)
        except OSError:
            return
        if written <= 0:
            return
        view = view[written:]


def start_stdio_log(path: Path) -> None:
    """Show stdout and stderr on the terminal and append both to ``path``.

    File descriptors 1 and 2 are redirected, so the engine process is
    included. The terminal still receives every byte.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    log_fd = os.open(os.fspath(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.set_inheritable(log_fd, False)
    read_fd, write_fd = os.pipe()
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    os.set_inheritable(saved_out, False)
    os.set_inheritable(saved_err, False)
    os.dup2(write_fd, 1)
    os.dup2(write_fd, 2)
    os.close(write_fd)
    try:
        same_terminal = os.path.sameopenfile(saved_out, saved_err)
    except OSError:
        same_terminal = False
    mirror = [saved_out] if same_terminal else [saved_out, saved_err]

    def pump() -> None:
        try:
            while True:
                try:
                    chunk = os.read(read_fd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                for fd in mirror:
                    _write_all(fd, chunk)
                _write_all(log_fd, chunk)
        finally:
            for fd in (read_fd, log_fd, saved_out, saved_err):
                try:
                    os.close(fd)
                except OSError:
                    pass

    threading.Thread(target=pump, name="gsm8k-stdio-log", daemon=True).start()
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[log] {started} appending stdout and stderr to {path}", flush=True)


def format_session_stall_lines(
    sessions: list[Any],
    *,
    elapsed_seconds: float,
    warm_observed: bool,
) -> list[str]:
    """One summary plus one line per session, for a 30s stall log.

    Demotion and idle eviction select only sessions that have finished a turn
    and have not yet been given the next one (``idle_until_send``).
    """
    counts: dict[str, int] = {}
    for session in sessions:
        counts[session.phase] = counts.get(session.phase, 0) + 1
    idle = counts.get("idle_until_send", 0)
    generating = counts.get("generating", 0)
    waiting_previous = counts.get("waiting_previous_turn", 0)
    waiting_admission = counts.get("waiting_admission", 0)
    finished = counts.get("finished", 0)
    not_started = counts.get("not_started", 0)
    if idle == 0:
        reason = (
            "demotion and eviction have no candidate: "
            f"idle_between_turns=0 generating={generating} "
            f"waiting_for_previous_turn={waiting_previous} "
            f"waiting_for_admission={waiting_admission}. "
            "Both mechanisms select only a session that is waiting for its "
            "next input."
        )
    else:
        warm = (
            "warm pool already allocated"
            if warm_observed
            else "warm pool not allocated yet"
        )
        reason = (
            f"idle_between_turns={idle} are the demotion and eviction "
            f"candidates; {warm}. Demotion starts at the configured HOT "
            "utilization. Eviction runs when a waiting turn cannot allocate."
        )
    lines = [
        (
            f"[stall] elapsed={elapsed_seconds:.0f}s finished={finished} "
            f"idle={idle} generating={generating} "
            f"waiting_previous={waiting_previous} "
            f"waiting_admission={waiting_admission} "
            f"not_started={not_started}"
        ),
        f"[stall] {reason}",
    ]
    now = time.perf_counter()
    for session in sorted(sessions, key=lambda item: item.session_id):
        age = 0.0
        if session.phase_since > 0:
            age = max(0.0, now - session.phase_since)
        extra = ""
        if (
            session.phase == "idle_until_send"
            and session.next_send_at_seconds is not None
        ):
            extra = f" next_send={session.next_send_at_seconds:.0f}s"
        lines.append(
            f"[session] {session.session_id} "
            f"turn {session.phase_turn}/{session.turns} "
            f"{session.phase} for {age:.0f}s "
            f"tokens={session.generated_tokens}{extra}"
        )
    return lines


def plan_pressure_ballast(
    *,
    usable_hot_blocks: int,
    demotion_start_utilization: float,
    num_ballast_sessions: int,
    max_model_len: int,
    max_num_seqs: int,
    evaluated_sessions: int,
) -> dict[str, Any]:
    """Size idle filler sessions so HOT alone crosses the demotion line.

    GSM8K turns are short. ``total_hot_blocks_turn1`` is 0 so the fillers,
    not the math prompts, are what push utilization over the start threshold.
    Extra fillers are added only when one request would exceed
    ``max_model_len``.
    """
    if num_ballast_sessions <= 0:
        raise ValueError("pressure ballast requires a positive session count")
    if usable_hot_blocks <= 0:
        raise ValueError("usable HOT blocks must be positive")
    return plan_batch_ballast(
        kv_mode="mixed",
        usable_hot_blocks=usable_hot_blocks,
        demotion_start_utilization=demotion_start_utilization,
        total_hot_blocks_turn1=0,
        num_ballast_sessions=num_ballast_sessions,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        evaluated_sessions=evaluated_sessions,
        allow_extra_ballast_sessions=True,
    )


def pressure_ballast_summary(plan: dict[str, Any]) -> dict[str, Any]:
    launched = set(plan["launched_request_ids"])
    return {
        "demotion_start_hot_blocks": plan["demotion_start_hot_blocks"],
        "safety_margin_blocks": plan["safety_margin_blocks"],
        "required_ballast_blocks": plan["required_ballast_blocks"],
        "num_sessions": len(launched),
        "requests": [
            {
                "request_id": item["request_id"],
                "planned_blocks": item["planned_blocks"],
                "prompt_tokens": item["prompt_tokens"],
                "generation_tokens": item["generation_tokens"],
            }
            for item in plan["requests"]
            if item["request_id"] in launched
        ],
    }


async def run_pressure_ballast_session(
    engine: Any,
    request_id: str,
    prompt_token_ids: Any,
    seed: int,
    max_tokens: int,
    hold: asyncio.Event,
) -> None:
    """Prefill one filler, generate one token, then stay idle until ``hold``.

    After that token the engine waits for the next streaming input, which is
    the only state demotion will select. The filler is not a scored session.
    """
    SamplingParams, StreamingInput, RequestOutputKind = (
        load_vllm_sampling_types()
    )
    params = SamplingParams(
        temperature=0.0,
        seed=seed,
        max_tokens=max(int(max_tokens), 1),
        ignore_eos=True,
        output_kind=RequestOutputKind.DELTA,
    )

    async def inputs():
        yield StreamingInput(
            {"prompt_token_ids": list(prompt_token_ids)},
            params,
        )
        await hold.wait()

    async for _ in engine.generate(inputs(), params, request_id):
        pass


async def wait_for_pressure_ballast(
    engine: Any,
    observation: dict[str, Any],
    *,
    minimum_warm_blocks: int,
    timeout_seconds: float,
) -> None:
    """Block until one filler request has been committed into WARM."""
    deadline = time.perf_counter() + timeout_seconds
    last_error: Exception | None = None
    while time.perf_counter() < deadline:
        try:
            update_observation(observation, await inspect_worker(engine))
            last_error = None
        except Exception as exc:
            last_error = exc
        if observation["peak_warm_blocks"] >= minimum_warm_blocks:
            return
        await asyncio.sleep(0.05)
    detail = f" Last inspect error: {last_error}." if last_error else ""
    raise RuntimeError(
        "pressure ballast did not place "
        f"{minimum_warm_blocks} blocks in WARM within "
        f"{timeout_seconds:.0f}s "
        f"(peak_warm_blocks={observation['peak_warm_blocks']})."
        f"{detail}"
    )


DEFAULT_TIMEOUT_SECONDS = 3600.0
DEFAULT_MAX_MODEL_LEN = 9216
DEFAULT_MAX_NUM_SEQS = 2048
DEFAULT_GPU_MEMORY_UTILIZATION = 0.6
DEFAULT_TEMPERATURE = 0.0
# vLLM SamplingParams accepts temperatures in [0, 2]. Zero is greedy.
MAX_TEMPERATURE = 2.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay timed euclaise/gsm8k_multiturn conversations and score "
            "the final numeric answer."
        )
    )
    parser.add_argument(
        "--kv-mode",
        choices=("all-hot", "mixed", "uniform-int8"),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_TIMED_PATH,
        help="Timed JSONL produced under datasets/gsm8k_multiturn/timed/.",
    )
    parser.add_argument("--result-json", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument(
        "--time-scale",
        type=float,
        default=DEFAULT_TIME_SCALE,
        help=(
            "Multiplier for the stored Bailian gap times. "
            "1 keeps those gaps in real seconds. The 150-session mixed "
            "run uses 1. "
            f"Default: {DEFAULT_TIME_SCALE:g}."
        ),
    )
    parser.add_argument("--max-sessions", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEMORY_UTILIZATION,
    )
    parser.add_argument("--total-kv-budget-bytes", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=(
            "Sampling temperature for every scored user turn. "
            "0 is greedy decoding and keeps the current campaign default. "
            f"Must be in [0, {MAX_TEMPERATURE:g}]. "
            f"Default: {DEFAULT_TEMPERATURE:g}."
        ),
    )
    parser.add_argument(
        "--max-tokens-per-turn",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_TURN,
        help=(
            "Generation cap for every user turn, including the scored "
            f"closing turn. EOS can stop sooner. Default: {DEFAULT_MAX_TOKENS_PER_TURN}."
        ),
    )
    parser.add_argument("--demotion-start-utilization", type=float)
    parser.add_argument("--demotion-stop-utilization", type=float)
    parser.add_argument(
        "--pressure-ballast-sessions",
        type=int,
        default=0,
        help=(
            "Mixed mode only. Idle filler sessions that prefill enough HOT "
            "blocks to cross --demotion-start-utilization, then stay idle so "
            "demotion can move them into WARM. They are not scored. "
            "Default: 0."
        ),
    )
    parser.add_argument("--warm-pool-blocks", type=int)
    parser.add_argument(
        "--cold-pool-blocks",
        type=int,
        default=0,
        help=(
            "Pinned host COLD slots. 0 leaves COLD off. Mixed mode only."
        ),
    )
    parser.add_argument(
        "--cold-debug",
        action="store_true",
        help="Log per-block COLD spill/restore details. Requires --cold-pool-blocks.",
    )
    parser.add_argument(
        "--warm-dtype",
        choices=("int8", "int4"),
        default="int8",
    )
    parser.add_argument("--metrics-interval", type=float, default=0.05)
    parser.add_argument("--cleanup-timeout", type=float, default=2.0)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument(
        "--min-session-start-gap",
        type=float,
        default=0.0,
        help=(
            "Minimum seconds between consecutive conversation starts. "
            "0 keeps the stored starts. Turn gaps inside a conversation "
            "are unchanged. Default: 0."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            f"Load {DRY_RUN_CONVERSATIONS} conversations, print scaled "
            "send times, and exit without starting the engine."
        ),
    )
    args = parser.parse_args(argv)
    if args.time_scale <= 0:
        parser.error("--time-scale must be positive")
    if (
        not math.isfinite(args.min_session_start_gap)
        or args.min_session_start_gap < 0
    ):
        parser.error("--min-session-start-gap must be non-negative")
    if args.max_sessions < 0:
        parser.error("--max-sessions must be non-negative")
    if (
        not math.isfinite(args.temperature)
        or args.temperature < 0.0
        or args.temperature > MAX_TEMPERATURE
    ):
        parser.error(
            f"--temperature must be in [0, {MAX_TEMPERATURE:g}]"
        )
    if args.dry_run:
        return args

    if args.kv_mode is None:
        parser.error("--kv-mode is required")
    if args.result_json is None:
        parser.error("--result-json is required")
    if args.max_tokens_per_turn <= 0:
        parser.error("--max-tokens-per-turn must be positive")
    if args.max_model_len <= 0 or args.max_num_seqs <= 0:
        parser.error("--max-model-len and --max-num-seqs must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.pressure_ballast_sessions < 0:
        parser.error("--pressure-ballast-sessions must be non-negative")

    mixed = args.kv_mode == "mixed"
    if args.pressure_ballast_sessions and not mixed:
        parser.error("--pressure-ballast-sessions is valid only in mixed mode")
    if args.pressure_ballast_sessions and args.total_kv_budget_bytes is None:
        parser.error(
            "--pressure-ballast-sessions requires --total-kv-budget-bytes"
        )
    threshold_pair = (
        args.demotion_start_utilization,
        args.demotion_stop_utilization,
    )
    if mixed and any(value is None for value in threshold_pair):
        parser.error(
            "mixed mode requires both --demotion-start-utilization and "
            "--demotion-stop-utilization"
        )
    if not mixed and any(value is not None for value in threshold_pair):
        parser.error("pressure thresholds are valid only in mixed mode")
    if mixed:
        start, stop = threshold_pair
        assert start is not None and stop is not None
        if (
            not math.isfinite(start)
            or not math.isfinite(stop)
            or not 0.0 <= stop < start <= 1.0
        ):
            parser.error(
                "pressure thresholds must satisfy 0 <= stop < start <= 1"
            )
    if mixed and (
        args.warm_pool_blocks is None or args.warm_pool_blocks <= 0
    ):
        parser.error("mixed mode requires positive --warm-pool-blocks")
    if not mixed and args.warm_dtype != "int8":
        parser.error("--warm-dtype is valid only in mixed mode")
    if not mixed and args.warm_pool_blocks is not None:
        parser.error("--warm-pool-blocks is valid only in mixed mode")
    if not mixed and args.warm_pool_blocks is None:
        args.warm_pool_blocks = 0
    if args.cold_pool_blocks < 0:
        parser.error("--cold-pool-blocks must be non-negative")
    if not mixed and args.cold_pool_blocks:
        parser.error("--cold-pool-blocks is valid only in mixed mode")
    if args.cold_debug and args.cold_pool_blocks <= 0:
        parser.error("--cold-debug requires positive --cold-pool-blocks")
    if not mixed:
        args.cold_pool_blocks = 0
        args.cold_debug = False
    if args.total_kv_budget_bytes is not None:
        try:
            derive_persistent_kv_budget(args)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def dry_run(args: argparse.Namespace) -> None:
    selected = select_conversations(
        load_timed_conversations(args.dataset),
        args.max_sessions or None,
    )
    attach_original_questions(selected)
    # The floor reduces peak concurrency on real-time traces.
    apply_min_session_start_gap(selected, args.min_session_start_gap)
    preview = selected[:DRY_RUN_CONVERSATIONS]
    print(
        f"dry-run conversations={len(preview)} "
        f"selected={len(selected)} dataset={args.dataset} "
        f"time_scale={args.time_scale:g}"
    )
    print(format_schedule(preview, time_scale=args.time_scale))


def _score_sessions(
    conversations: list[dict[str, Any]],
    session_results: list[Any],
    tokenizer: Any,
) -> list[dict[str, Any]]:
    by_id = {session.session_id: session for session in session_results}
    scores: list[dict[str, Any]] = []
    for conversation in conversations:
        session = by_id.get(conversation["session_id"])
        completed = (
            session is not None and session.completed_turns == session.turns
        )
        final_text = ""
        if completed and session.turn_results:
            final_text = decode_token_ids(
                tokenizer,
                session.turn_results[-1].generated_token_ids,
            )
        judged = (
            score_completed_text(final_text, int(conversation["gold_value"]))
            if completed
            else {
                "extracted_value": None,
                "parse_failure": True,
                "exact_match": False,
                "absolute_error": None,
            }
        )
        scores.append(
            {
                "session_id": conversation["session_id"],
                "source_index": conversation["source_index"],
                "gold_value": conversation["gold_value"],
                "gold_field": conversation["gold_field"],
                "completed": completed,
                "evicted": bool(session.evicted) if session is not None else False,
                "recomputed": (
                    bool(session.recomputed) if session is not None else False
                ),
                "final_text": final_text,
                **judged,
            }
        )
    return scores


async def run(args: argparse.Namespace) -> dict[str, Any]:
    run_started_at = utc_now()
    conversations = select_conversations(
        load_timed_conversations(args.dataset),
        args.max_sessions or None,
    )
    attach_original_questions(conversations)
    # The floor reduces peak concurrency on real-time traces.
    apply_min_session_start_gap(conversations, args.min_session_start_gap)
    trace_metadata = trace_identifier(args.dataset)
    mixed = args.kv_mode == "mixed"
    memory_budget = derive_persistent_kv_budget(args)
    if memory_budget["total_kv_budget_bytes"] is None:
        os.environ.pop(TOTAL_KV_BUDGET_ENV, None)
    else:
        os.environ[TOTAL_KV_BUDGET_ENV] = str(
            memory_budget["total_kv_budget_bytes"]
        )
    ballast_plan: dict[str, Any] | None = None
    if args.pressure_ballast_sessions:
        usable_blocks = memory_budget.get("derived_num_gpu_blocks")
        if not usable_blocks or int(usable_blocks) <= 1:
            raise RuntimeError(
                "pressure ballast needs a positive derived HOT block count "
                "from --total-kv-budget-bytes"
            )
        assert args.demotion_start_utilization is not None
        ballast_plan = plan_pressure_ballast(
            usable_hot_blocks=int(usable_blocks) - 1,
            demotion_start_utilization=args.demotion_start_utilization,
            num_ballast_sessions=args.pressure_ballast_sessions,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            evaluated_sessions=len(conversations),
        )
        if ballast_plan["refusal_reasons"]:
            raise RuntimeError(
                "pressure ballast plan is infeasible: "
                + "; ".join(ballast_plan["refusal_reasons"])
            )
    engine = create_engine(args)
    tokenizer = engine.get_tokenizer()
    plan: dict[str, list[Any]] = {}
    observation: dict[str, Any] = {
        "samples": 0,
        "warm_observed": False,
        "peak_warm_blocks": 0,
        "peak_warm_requests": 0,
        "peak_owned_warm_slots": 0,
        "allocator_consistent": True,
        "max_gpu_allocated_bytes": 0,
        "max_gpu_reserved_bytes": 0,
        "num_gpu_blocks": 0,
        "hot_kv_storage_bytes": 0,
        "warm_kv_storage_bytes": 0,
        "hot_to_warm_map_storage_bytes": 0,
        "warm_slot_table_storage_bytes": 0,
        "actual_persistent_kv_bytes": 0,
        "configured_total_kv_budget_bytes": None,
        "derived_hot_kv_budget_bytes": None,
        "budget_slack_bytes": None,
        "final_warm_blocks": None,
        "cleanup_complete": None,
    }
    stop_observer = asyncio.Event()
    observer: asyncio.Task | None = None
    tasks: list[asyncio.Task] = []
    live_sessions: list[Any] = []
    run_timing: dict[str, Any] = {
        "replay_plan_ready": utc_now(),
        "workload_start": None,
        "first_request_sent": None,
        "first_request_sent_seconds": None,
        "last_output_received": None,
        "last_output_received_seconds": None,
        "cleanup_start": None,
        "shutdown_complete": None,
    }
    cleanup_started_perf: float | None = None
    shutdown_started_perf: float | None = None
    shutdown_complete_perf: float | None = None
    timed_out = False
    timeout_snapshot: dict[str, Any] | None = None
    concurrent_fetch_error: BaseException | None = None
    session_results: list[Any] = []
    lateness: list[float] = []
    final_state: dict[str, Any] | None = None
    workload_started = 0.0
    scheduled_duration = 0.0
    selected_requests = 0
    last_stall_log = -SESSION_STALL_LOG_SECONDS
    ballast_hold: asyncio.Event | None = None
    ballast_tasks: list[asyncio.Task] = []
    ballast_ids: list[str] = []
    ballast_released = False

    async def release_pressure_ballast(*, wait_until_clear: bool = False) -> None:
        nonlocal ballast_released
        if ballast_released:
            return
        ballast_released = True
        if ballast_hold is not None:
            ballast_hold.set()
        if ballast_ids:
            try:
                await asyncio.wait_for(
                    engine.abort(ballast_ids),
                    timeout=args.cleanup_timeout,
                )
            except Exception:
                pass
        for task in ballast_tasks:
            if not task.done():
                task.cancel()
        if ballast_tasks:
            await asyncio.gather(*ballast_tasks, return_exceptions=True)
        if not wait_until_clear or not ballast_ids:
            return
        # The scored sessions have already finished. Wait until the filler
        # WARM slots are gone so the short cleanup window can succeed.
        deadline = time.perf_counter() + max(args.cleanup_timeout, 30.0)
        while time.perf_counter() < deadline:
            try:
                state = await inspect_worker(engine)
            except Exception:
                return
            if not state.get("warm_blocks"):
                return
            await asyncio.sleep(0.05)

    def progress_tick() -> None:
        nonlocal last_stall_log
        if run_timing["workload_start"] is None:
            return
        elapsed = time.perf_counter() - workload_started
        progress = collect_session_progress(
            live_sessions,
            selected_session_count=len(conversations),
            selected_request_count=selected_requests,
        )
        print_replay_progress(
            elapsed_seconds=elapsed,
            progress=progress,
            hot_utilization=None,
        )
        if elapsed - last_stall_log < SESSION_STALL_LOG_SECONDS:
            return
        last_stall_log = elapsed
        for line in format_session_stall_lines(
            live_sessions,
            elapsed_seconds=elapsed,
            warm_observed=bool(observation["warm_observed"]),
        ):
            print(line, flush=True)

    try:
        if ballast_plan is not None:
            ballast_hold = asyncio.Event()
            launched = [
                item
                for item in ballast_plan["requests"]
                if item["planned_blocks"] > 0
            ]
            ballast_ids = [item["request_id"] for item in launched]
            if not ballast_ids:
                raise RuntimeError("pressure ballast plan launched no sessions")
            print(
                "[pressure] ballast "
                f"sessions={len(launched)} "
                f"blocks={ballast_plan['required_ballast_blocks']} "
                "waiting for WARM",
                flush=True,
            )
            ballast_tasks = [
                asyncio.create_task(
                    run_pressure_ballast_session(
                        engine,
                        item["request_id"],
                        item["prompt_token_ids"],
                        args.seed,
                        int(item["generation_tokens"]),
                        ballast_hold,
                    )
                )
                for item in launched
            ]
            minimum_warm_blocks = max(
                1,
                min(int(item["planned_blocks"]) for item in launched) - 1,
            )
            await wait_for_pressure_ballast(
                engine,
                observation,
                minimum_warm_blocks=minimum_warm_blocks,
                timeout_seconds=PRESSURE_BALLAST_WARM_TIMEOUT_SECONDS,
            )
            print(
                "[pressure] warm "
                f"blocks={observation['peak_warm_blocks']}",
                flush=True,
            )
        plan = {
            conversation["session_id"]: build_replay_turns(
                conversation,
                tokenizer,
                time_scale=args.time_scale,
            )
            for conversation in conversations
        }
        selected_requests = sum(len(turns) for turns in plan.values())
        scheduled_duration = max(
            turn.send_at_seconds for turns in plan.values() for turn in turns
        )
        workload_started = time.perf_counter()
        run_timing["workload_start"] = utc_now()
        observer = asyncio.create_task(
            observe_hkv(
                engine,
                stop_observer,
                args.metrics_interval,
                observation,
                on_tick=progress_tick,
            )
        )
        continuation_gate = asyncio.Lock()
        tasks = [
            asyncio.create_task(
                run_session(
                    engine,
                    turns,
                    workload_started,
                    args.seed,
                    args.max_tokens_per_turn,
                    run_timing,
                    live_sessions,
                    per_turn_max_tokens=[args.max_tokens_per_turn] * len(turns),
                    ignore_eos=False,
                    release_turn_when_finished=True,
                    continuation_gate=continuation_gate,
                    temperature=args.temperature,
                    close_token_id=getattr(tokenizer, "eos_token_id", None),
                )
            )
            for _, turns in sorted(plan.items())
        ]
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=args.timeout)
        except TimeoutError:
            timed_out = True
            cleanup_started_perf = time.perf_counter()
            run_timing["cleanup_start"] = utc_now()
            try:
                timeout_snapshot = await inspect_worker(engine)
                update_observation(observation, timeout_snapshot)
            except Exception:
                timeout_snapshot = None
        else:
            cleanup_started_perf = time.perf_counter()
            run_timing["cleanup_start"] = utc_now()
            await release_pressure_ballast(wait_until_clear=True)
            final_state = await drain_warm_residency(
                engine, observation, args.cleanup_timeout
            )
    finally:
        await release_pressure_ballast()
        for task in tasks:
            if not task.done():
                task.cancel()
        gathered: list[Any] = []
        if tasks:
            gathered = await asyncio.gather(*tasks, return_exceptions=True)
        session_results, lateness = session_results_from_outcomes(gathered)
        task_error = next(
            (
                item
                for item in gathered
                if isinstance(item, Exception)
            ),
            None,
        )
        if timed_out:
            try:
                await release_pressure_ballast()
                final_state = await drain_warm_residency(
                    engine, observation, args.cleanup_timeout
                )
            except Exception:
                observation["cleanup_complete"] = False
        stop_observer.set()
        if observer is not None:
            await observer
        try:
            concurrent_observation = await read_concurrent_session_observation(
                engine
            )
            observation["max_concurrent_sessions"] = concurrent_observation[
                "max_concurrent_sessions"
            ]
            observation["concurrent_session_samples"] = concurrent_observation[
                "concurrent_session_samples"
            ]
        except Exception as exc:
            concurrent_fetch_error = exc
        shutdown_started_perf = time.perf_counter()
        engine.shutdown()
        shutdown_complete_perf = time.perf_counter()
        run_timing["shutdown_complete"] = utc_now()

    if concurrent_fetch_error is not None:
        raise concurrent_fetch_error
    if task_error is not None and not timed_out:
        raise task_error

    scores = _score_sessions(conversations, session_results, tokenizer)
    accuracy = accuracy_summary(scores)
    progress = collect_session_progress(
        session_results,
        selected_session_count=len(conversations),
        selected_request_count=selected_requests,
    )
    generated = progress["total_generated_tokens"]
    last_output_received_seconds = run_timing["last_output_received_seconds"]
    if (
        shutdown_started_perf is None
        or shutdown_complete_perf is None
        or cleanup_started_perf is None
    ):
        raise RuntimeError("cleanup and shutdown timing was not completed")
    if timed_out:
        service_window = cleanup_started_perf - workload_started
        run_metrics = {
            "service_window_duration_seconds": service_window,
            "cleanup_duration_seconds": shutdown_started_perf - cleanup_started_perf,
            "shutdown_duration_seconds": (
                shutdown_complete_perf - shutdown_started_perf
            ),
            "requests_per_second": None,
            "output_tokens_per_second_service_window": None,
        }
    elif last_output_received_seconds is None:
        raise RuntimeError("no model output was received during the workload")
    else:
        last_output_received_perf = workload_started + last_output_received_seconds
        run_metrics = compute_run_metrics(
            requests=progress["selected_request_count"],
            generated_tokens=generated,
            workload_start=workload_started,
            last_output_received=last_output_received_perf,
            cleanup_start=cleanup_started_perf,
            shutdown_start=shutdown_started_perf,
            shutdown_complete=shutdown_complete_perf,
        )
        service_window = run_metrics["service_window_duration_seconds"]
    turn_metrics = compute_turn_metrics_summary(session_results)
    runtime_source = final_state if final_state is not None else observation
    runtime_memory = build_runtime_memory_accounting(
        memory_budget,
        runtime_source,
    )
    termination = build_termination(
        timed_out=timed_out,
        configured_timeout_seconds=args.timeout,
        service_window_duration_seconds=service_window,
        last_output_received_seconds=last_output_received_seconds,
        progress=progress,
        runtime_at_timeout=(
            build_timeout_runtime_snapshot(
                observation,
                timeout_snapshot,
                warm_pool_blocks=args.warm_pool_blocks,
            )
            if timed_out
            else None
        ),
    )
    result: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "kv_mode": args.kv_mode,
        "model": args.model,
        "seed": args.seed,
        "temperature": args.temperature,
        "dataset": trace_metadata,
        "time_scale": args.time_scale,
        "min_session_start_gap": args.min_session_start_gap,
        "max_tokens_per_turn": args.max_tokens_per_turn,
        "selected_sessions": len(conversations),
        "completed_sessions": progress["completed_session_count"],
        "evicted_sessions": sum(
            1 for session in session_results if session.evicted
        ),
        "recomputed_sessions": sum(
            1 for session in session_results if session.recomputed
        ),
        "accuracy_exact_match": accuracy["accuracy_exact_match"],
        "accuracy": accuracy,
        "selected_requests": selected_requests,
        "max_concurrent_sessions": observation.get("max_concurrent_sessions"),
        "concurrent_session_samples": observation.get(
            "concurrent_session_samples"
        ),
        "scheduled_duration_seconds": scheduled_duration,
        "timing": {
            **run_timing,
            "start": run_started_at,
            "end": run_timing["shutdown_complete"],
            "service_window_duration_seconds": run_metrics[
                "service_window_duration_seconds"
            ],
            "cleanup_duration_seconds": run_metrics["cleanup_duration_seconds"],
            "shutdown_duration_seconds": run_metrics[
                "shutdown_duration_seconds"
            ],
        },
        "termination": termination,
        "total_generated_tokens": generated,
        "requests_per_second": run_metrics["requests_per_second"],
        "output_tokens_per_second_service_window": run_metrics[
            "output_tokens_per_second_service_window"
        ],
        "send_lateness_seconds": {
            "p50": percentile(lateness, 0.50),
            "p95": percentile(lateness, 0.95),
            "max": max(lateness, default=None),
        },
        "all_turn_ttft_seconds": turn_metrics["all_turn_ttft_seconds"],
        "resumed_turn_ttft_seconds": turn_metrics["resumed_turn_ttft_seconds"],
        "all_turn_latency_seconds": turn_metrics["all_turn_latency_seconds"],
        "resumed_turn_latency_seconds": turn_metrics[
            "resumed_turn_latency_seconds"
        ],
        "generation_policy": {
            "name": "every_user_turn_then_scored_closing_turn",
            "ignore_eos": False,
            "max_tokens_per_turn": args.max_tokens_per_turn,
            "temperature": args.temperature,
            "description": (
                "Each dataset user turn and the closing scoring turn generate "
                "until EOS or the token cap. The session stays open between "
                "turns. Only the closing turn is scored."
            ),
        },
        "warm_dtype": (
            warm_dtype_name(args.warm_dtype) if mixed else None
        ),
        "warm_pool_blocks": args.warm_pool_blocks if mixed else 0,
        "thresholds": {
            "demotion_start_utilization": (
                args.demotion_start_utilization if mixed else None
            ),
            "demotion_stop_utilization": (
                args.demotion_stop_utilization if mixed else None
            ),
        },
        "pressure_ballast": (
            None
            if ballast_plan is None
            else pressure_ballast_summary(ballast_plan)
        ),
        "persistent_kv_memory_budget": memory_budget,
        "runtime_persistent_kv_memory": runtime_memory,
        "hkv_observation": observation,
        "git": get_git_metadata(),
        "session_scores": scores,
    }
    validation_errors: list[str] = []
    if not timed_out:
        if not observation["allocator_consistent"]:
            validation_errors.append(
                "WARM allocator ownership became inconsistent"
            )
        if mixed and not observation["cleanup_complete"]:
            validation_errors.append(
                "WARM residency was not released after replay"
            )
        validation_errors.extend(
            validate_runtime_memory_accounting(memory_budget, runtime_memory)
        )
        validation_errors.extend(validate_timing_and_turns(session_results))
        validation_errors.extend(
            validate_final_turn_generation_limits(session_results)
        )
    result["validation"] = {
        "passed": not validation_errors and not timed_out,
        "errors": validation_errors
        or (
            ["workload timed out before all sessions completed"]
            if timed_out
            else []
        ),
    }
    args.result_json.parent.mkdir(parents=True, exist_ok=True)
    args.result_json.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    if validation_errors:
        raise AssertionError("; ".join(validation_errors))
    return result


def main() -> None:
    args = parse_args()
    if args.result_json is not None:
        start_stdio_log(args.result_json.with_suffix(".log"))
    if args.dry_run:
        dry_run(args)
        return
    apply_hkv_environment(args)
    result = asyncio.run(run(args))
    printable = {
        key: result[key]
        for key in (
            "kv_mode",
            "selected_sessions",
            "completed_sessions",
            "evicted_sessions",
            "recomputed_sessions",
            "accuracy_exact_match",
            "accuracy",
            "pressure_ballast",
            "persistent_kv_memory_budget",
            "runtime_persistent_kv_memory",
            "hkv_observation",
            "validation",
        )
    }
    # The observation series can be long; keep the summary fields only.
    observation = dict(printable["hkv_observation"])
    observation.pop("concurrent_session_samples", None)
    printable["hkv_observation"] = observation
    print(json.dumps(printable, indent=2))
    raise SystemExit(cli_exit_status(result))


if __name__ == "__main__":
    main()
