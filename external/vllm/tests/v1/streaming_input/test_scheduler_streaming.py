# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import unittest
from unittest.mock import MagicMock

import torch

from vllm.config import DeviceConfig, VllmConfig
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.kv_cache_state import (
    KVBlockState,
    KVCacheBlockTransition,
    KVCacheStateTransition,
    KVCacheTransitionStatus,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.structured_output import StructuredOutputManager

STOP_TOKEN = 128001


class DummyRequest(Request):
    def __init__(
        self,
        request_id,
        resumable=True,
        prompt_token_ids=None,
        mm_features: list[MultiModalFeatureSpec] | None = None,
        max_tokens: int | None = 16,
        arrival_time: float | None = None,
    ):
        super().__init__(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids if prompt_token_ids is not None else [],
            sampling_params=SamplingParams(
                stop_token_ids=[STOP_TOKEN], max_tokens=max_tokens
            ),
            pooling_params=None,
            mm_features=mm_features,
            resumable=resumable,
            arrival_time=arrival_time,
        )


def create_scheduler(
    hot_threshold: float | None = None,
    cold_threshold: float | None = None,
    demotion_start: float | None = None,
    demotion_stop: float | None = None,
    num_blocks: int = 1000,
) -> Scheduler:
    vllm_config = VllmConfig(device_config=DeviceConfig("cpu"))
    vllm_config.scheduler_config.kv_cache_hot_idle_threshold_seconds = hot_threshold
    vllm_config.scheduler_config.kv_cache_cold_idle_threshold_seconds = cold_threshold
    vllm_config.scheduler_config.kv_cache_demotion_start_utilization = demotion_start
    vllm_config.scheduler_config.kv_cache_demotion_stop_utilization = demotion_stop
    vllm_config.model_config = MagicMock()
    vllm_config.model_config.skip_tokenizer_init = True
    vllm_config.model_config.is_multimodal_model = False
    vllm_config.model_config.is_encoder_decoder = False
    vllm_config.model_config.max_model_len = 1024
    vllm_config.model_config.enable_return_routed_experts = False
    vllm_config.cache_config = MagicMock()
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    vllm_config.cache_config.enable_prefix_caching = False
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=16,
        hash_block_size=16,
    )


def _add_waiting_session(
    scheduler: Scheduler,
    request_id: str,
    *,
    last_activity_time: float,
    arrival_time: float,
) -> DummyRequest:
    session = DummyRequest(
        request_id=request_id,
        prompt_token_ids=list(range(16)),
        arrival_time=arrival_time,
    )
    scheduler.add_request(session)
    assert scheduler.kv_cache_manager.allocate_slots(session, 16) is not None
    session.num_computed_tokens = 16
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.last_activity_time = last_activity_time
    return session


def _create_full_pressure_scheduler(
    *,
    demotion_stop: float = 0.6,
) -> tuple[Scheduler, list[DummyRequest]]:
    scheduler = create_scheduler(
        demotion_start=0.8,
        demotion_stop=demotion_stop,
        num_blocks=11,
    )
    sessions = [
        _add_waiting_session(
            scheduler,
            f"session-{index}",
            last_activity_time=float(index),
            arrival_time=float(index),
        )
        for index in range(8)
    ]
    return scheduler, sessions


def _ack_transitions(
    scheduler: Scheduler,
    transitions: list[KVCacheStateTransition],
    status: KVCacheTransitionStatus,
    error_message: str | None = None,
) -> None:
    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.kv_cache_state_transitions = transitions
    model_runner_output = ModelRunnerOutput(
        req_ids=[],
        req_id_to_index={},
        kv_cache_transition_results=[
            transition.to_result(status, error_message=error_message)
            for transition in transitions
        ],
    )
    scheduler._validate_kv_cache_transition_results(
        scheduler_output,
        model_runner_output,
    )


class TestStreamingScheduler(unittest.TestCase):
    def test_idle_kv_classification_and_partial_tail(self):
        disabled_scheduler = create_scheduler()
        assert disabled_scheduler._classify_idle_kv_sessions(
            current_time=100.0
        ) == []

        scheduler = create_scheduler(hot_threshold=10.0, cold_threshold=20.0)
        session = DummyRequest(
            request_id="session",
            prompt_token_ids=list(range(20)),
            arrival_time=100.0,
        )
        scheduler.add_request(session)
        allocated = scheduler.kv_cache_manager.allocate_slots(session, 20)
        assert allocated is not None
        session.num_computed_tokens = 20
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ

        transitions = scheduler._classify_idle_kv_sessions(current_time=110.0)

        block_groups = scheduler.kv_cache_manager.get_blocks(
            session.request_id
        ).blocks
        complete_blocks = tuple(
            [KVCacheBlockTransition(0, group[0].block_id)] for group in block_groups
        )
        assert transitions == [
            KVCacheStateTransition(
                transition_id=0,
                request_id=session.request_id,
                previous_state=KVBlockState.HOT,
                new_state=KVBlockState.WARM,
                changed_blocks=complete_blocks,
            )
        ]
        # Non-mutating planning keeps authoritative state HOT before ACK
        assert session.kv_cache_state is KVBlockState.HOT
        assert all(
            group[0].hierarchy_state is KVBlockState.HOT
            and group[1].hierarchy_state is KVBlockState.HOT
            for group in block_groups
        )
        assert scheduler._pending_kv_transitions[session.request_id] == transitions[0]

        # Duplicate classification pass is suppressed
        assert scheduler._classify_idle_kv_sessions(current_time=110.0) == []

        # Validate SUCCESS acknowledgment commits to WARM
        sched_out = SchedulerOutput.make_empty()
        sched_out.kv_cache_state_transitions = transitions
        mr_out = ModelRunnerOutput(
            req_ids=[],
            req_id_to_index={},
            kv_cache_transition_results=[
                transitions[0].to_result(KVCacheTransitionStatus.SUCCESS)
            ],
        )
        scheduler._validate_kv_cache_transition_results(sched_out, mr_out)

        assert session.kv_cache_state is KVBlockState.WARM
        assert all(
            group[0].is_null
            and group[1].hierarchy_state is KVBlockState.HOT
            for group in block_groups
        )
        assert session.request_id not in scheduler._pending_kv_transitions

    def test_pressure_demotion_does_not_start_below_threshold(self):
        scheduler = create_scheduler(
            hot_threshold=1.0,
            cold_threshold=2.0,
            demotion_start=0.8,
            demotion_stop=0.6,
            num_blocks=11,
        )
        for index in range(7):
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=float(index),
                arrival_time=float(index),
            )

        assert scheduler._classify_idle_kv_sessions(current_time=1000.0) == []

    def test_pressure_demotion_starts_at_threshold(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.7,
            num_blocks=11,
        )
        for index in range(8):
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=float(index),
                arrival_time=float(index),
            )

        transitions = scheduler._classify_idle_kv_sessions()

        assert [transition.request_id for transition in transitions] == ["session-0"]

    def test_pressure_demotion_selects_oldest_eligible_session_first(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.7,
            num_blocks=11,
        )
        activity_times = [30.0, 10.0, 20.0, 40.0, 50.0, 60.0, 70.0, 80.0]
        for index, activity_time in enumerate(activity_times):
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=activity_time,
                arrival_time=float(index),
            )

        transitions = scheduler._classify_idle_kv_sessions()

        assert [transition.request_id for transition in transitions] == ["session-1"]

    def test_pressure_demotion_uses_deterministic_tie_breaking(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.5,
            num_blocks=11,
        )
        session_keys = [
            ("session-c", 10.0, 2.0),
            ("session-b", 10.0, 1.0),
            ("session-a", 10.0, 1.0),
            ("session-d", 20.0, 0.0),
            ("session-e", 30.0, 0.0),
            ("session-f", 40.0, 0.0),
            ("session-g", 50.0, 0.0),
            ("session-h", 60.0, 0.0),
        ]
        for request_id, last_activity_time, arrival_time in session_keys:
            _add_waiting_session(
                scheduler,
                request_id,
                last_activity_time=last_activity_time,
                arrival_time=arrival_time,
            )

        transitions = scheduler._classify_idle_kv_sessions()

        assert [transition.request_id for transition in transitions] == [
            "session-a",
            "session-b",
            "session-c",
        ]

    def test_pressure_demotion_stops_after_projected_target(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.6,
            num_blocks=11,
        )
        for index in range(8):
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=float(index),
                arrival_time=float(index),
            )

        transitions = scheduler._classify_idle_kv_sessions()

        assert [transition.request_id for transition in transitions] == [
            "session-0",
            "session-1",
        ]

    def test_pressure_demotion_counts_pending_releases_before_replanning(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.6,
            num_blocks=11,
        )
        for index in range(8):
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=float(index),
                arrival_time=float(index),
            )

        first = scheduler._classify_idle_kv_sessions()
        second = scheduler._classify_idle_kv_sessions()

        assert [transition.request_id for transition in first] == [
            "session-0",
            "session-1",
        ]
        assert second == []

    def test_pressure_demotion_plans_only_remainder_after_pending_releases(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.5,
            num_blocks=11,
        )
        sessions = [
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=float(index),
                arrival_time=float(index),
            )
            for index in range(8)
        ]
        for session in sessions[1:]:
            session.resumable = False

        first = scheduler._classify_idle_kv_sessions()
        for session in sessions[1:]:
            session.resumable = True
        second = scheduler._classify_idle_kv_sessions()

        assert [transition.request_id for transition in first] == ["session-0"]
        assert [transition.request_id for transition in second] == [
            "session-1",
            "session-2",
        ]

    def test_capacity_failure_clears_pending_and_starts_cooldown(self):
        scheduler, _ = _create_full_pressure_scheduler()
        transitions = scheduler._classify_idle_kv_sessions()

        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
        )

        assert scheduler._pending_kv_transitions == {}
        assert scheduler._kv_demotion_capacity_failure_count == 1
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 1
        assert scheduler._kv_demotion_capacity_probe_required
        assert scheduler._kv_demotion_capacity_probe_transition_id is None

    def _pin_cold_pool_blocks(self, value: str | None) -> None:
        previous = os.environ.get("HKV_COLD_POOL_BLOCKS")

        def restore() -> None:
            if previous is None:
                os.environ.pop("HKV_COLD_POOL_BLOCKS", None)
            else:
                os.environ["HKV_COLD_POOL_BLOCKS"] = previous

        self.addCleanup(restore)
        if value is None:
            os.environ.pop("HKV_COLD_POOL_BLOCKS", None)
        else:
            os.environ["HKV_COLD_POOL_BLOCKS"] = value

    def test_full_warm_pool_aborts_oldest_idle_warm_session(self):
        self._pin_cold_pool_blocks(None)
        scheduler, sessions = _create_full_pressure_scheduler(demotion_stop=0.5)
        scheduler.kv_cache_idle_session_eviction_batch = 1
        oldest_warm = sessions[0]
        newer_warm = sessions[1]
        oldest_warm.kv_cache_state = KVBlockState.WARM
        newer_warm.kv_cache_state = KVBlockState.WARM
        running = DummyRequest(
            request_id="running",
            prompt_token_ids=list(range(16)),
            arrival_time=0.0,
        )
        scheduler.add_request(running)
        assert scheduler.kv_cache_manager.allocate_slots(running, 16) is not None
        running.num_computed_tokens = 16
        running.status = RequestStatus.RUNNING
        running.last_activity_time = -1.0
        scheduler.waiting.remove_requests([running])
        scheduler.running.append(running)

        transitions = scheduler._classify_idle_kv_sessions()
        assert oldest_warm.request_id not in [
            transition.request_id for transition in transitions
        ]
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
            error_message=(
                "cannot reserve 11 new WARM slots with only 0 available"
            ),
        )

        assert oldest_warm.status is RequestStatus.FINISHED_ABORTED
        assert newer_warm.status is RequestStatus.WAITING_FOR_STREAMING_REQ
        assert running.status is RequestStatus.RUNNING
        assert scheduler._kv_demotion_capacity_failure_count == 0
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 0
        assert scheduler._kv_demotion_capacity_probe_required is False
        planned = scheduler._classify_idle_kv_sessions()
        planned_ids = [transition.request_id for transition in planned]
        assert planned_ids
        assert running.request_id not in planned_ids
        assert newer_warm.request_id not in planned_ids

    def test_full_warm_pool_spills_oldest_idle_session_when_cold_enabled(self):
        self._pin_cold_pool_blocks("8")
        scheduler, sessions = _create_full_pressure_scheduler(demotion_stop=0.5)
        scheduler.kv_cache_idle_session_eviction_batch = 1
        oldest_warm = sessions[0]
        newer_warm = sessions[1]
        oldest_warm.kv_cache_state = KVBlockState.WARM
        newer_warm.kv_cache_state = KVBlockState.WARM
        oldest_warm.hkv_demoted_block_keys = [(0, 0)]
        newer_warm.hkv_demoted_block_keys = [(0, 1)]

        transitions = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
            error_message=(
                "cannot reserve 11 new WARM slots with only 0 available"
            ),
        )

        assert oldest_warm.status is RequestStatus.WAITING_FOR_STREAMING_REQ
        assert scheduler._kv_cold_spill_required
        assert scheduler._kv_demotion_capacity_failure_count == 0
        assert scheduler._classify_idle_kv_sessions() == []

        spills = scheduler._plan_cold_spills()
        assert len(spills) == 1
        assert spills[0].request_id == oldest_warm.request_id
        assert spills[0].previous_state is KVBlockState.WARM
        assert spills[0].new_state is KVBlockState.COLD
        assert spills[0].changed_blocks[0][0].logical_block_index == 0
        assert not scheduler._kv_cold_spill_required
        assert scheduler._classify_idle_kv_sessions() == []

        _ack_transitions(
            scheduler,
            spills,
            KVCacheTransitionStatus.SUCCESS,
        )
        assert oldest_warm.kv_cache_state is KVBlockState.COLD
        assert newer_warm.kv_cache_state is KVBlockState.WARM
        assert scheduler._kv_demotion_capacity_failure_count == 0

    def test_cold_host_pool_full_aborts_idle_warm_session(self):
        self._pin_cold_pool_blocks("8")
        scheduler, sessions = _create_full_pressure_scheduler(demotion_stop=0.5)
        scheduler.kv_cache_idle_session_eviction_batch = 1
        oldest_warm = sessions[0]
        oldest_warm.kv_cache_state = KVBlockState.WARM
        oldest_warm.hkv_demoted_block_keys = [(0, 0)]
        scheduler._kv_cold_spill_required = True

        spills = scheduler._plan_cold_spills()
        _ack_transitions(
            scheduler,
            spills,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
            error_message=(
                "cannot reserve 1 new COLD slots with only 0 available"
            ),
        )

        assert oldest_warm.status is RequestStatus.FINISHED_ABORTED

    def test_cold_resume_restores_before_scheduling_tokens(self):
        self._pin_cold_pool_blocks("4")
        scheduler = create_scheduler()
        session = _add_waiting_session(
            scheduler,
            "cold-session",
            last_activity_time=1.0,
            arrival_time=1.0,
        )
        session.kv_cache_state = KVBlockState.COLD
        session.hkv_demoted_block_keys = [(0, 0)]
        session.status = RequestStatus.WAITING

        scheduler_output = scheduler.schedule()

        assert len(scheduler_output.kv_cache_state_transitions) == 1
        transition = scheduler_output.kv_cache_state_transitions[0]
        assert transition.previous_state is KVBlockState.COLD
        assert transition.new_state is KVBlockState.WARM
        assert transition.request_id == session.request_id
        assert session.request_id not in scheduler_output.num_scheduled_tokens
        assert session.kv_cache_state is KVBlockState.COLD

        _ack_transitions(
            scheduler,
            scheduler_output.kv_cache_state_transitions,
            KVCacheTransitionStatus.SUCCESS,
        )
        assert session.kv_cache_state is KVBlockState.HOT

    def test_streaming_update_keeps_cold_until_restore(self):
        scheduler = create_scheduler()
        session = _add_waiting_session(
            scheduler,
            "cold-session",
            last_activity_time=1.0,
            arrival_time=1.0,
        )
        session.kv_cache_state = KVBlockState.COLD
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        scheduler.num_waiting_for_streaming_input = 1
        update = StreamingUpdate(
            mm_features=None,
            prompt_token_ids=[7],
            max_tokens=16,
            arrival_time=5.0,
            sampling_params=session.sampling_params,
        )

        scheduler._update_request_as_session(session, update)

        assert session.kv_cache_state is KVBlockState.COLD
        assert session.status is RequestStatus.WAITING

    def test_partial_warm_capacity_does_not_abort_idle_sessions(self):
        scheduler, sessions = _create_full_pressure_scheduler()
        warm_session = sessions[0]
        warm_session.kv_cache_state = KVBlockState.WARM
        transitions = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
            error_message=(
                "cannot reserve 2 new WARM slots with only 3 available"
            ),
        )

        assert warm_session.status is RequestStatus.WAITING_FOR_STREAMING_REQ
        assert scheduler._kv_demotion_capacity_failure_count == 1
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 1

    def test_capacity_cooldown_suppresses_pressure_transitions(self):
        scheduler, _ = _create_full_pressure_scheduler()
        transitions = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
        )

        assert scheduler._classify_idle_kv_sessions() == []
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 0
        assert scheduler._pending_kv_transitions == {}

    def test_capacity_cooldown_does_not_disable_normal_preemption(self):
        scheduler = create_scheduler(
            demotion_start=0.5,
            demotion_stop=0.25,
            num_blocks=3,
        )
        running = DummyRequest(
            request_id="running",
            prompt_token_ids=list(range(32)),
            arrival_time=0.0,
        )
        scheduler.add_request(running)
        assert scheduler.kv_cache_manager.allocate_slots(running, 16) is not None
        running.num_computed_tokens = 16
        running.status = RequestStatus.RUNNING
        scheduler.waiting.remove_requests([running])
        scheduler.running.append(running)
        _add_waiting_session(
            scheduler,
            "idle",
            last_activity_time=0.0,
            arrival_time=1.0,
        )
        scheduler._kv_demotion_capacity_cooldown_steps_remaining = 1
        scheduler._kv_demotion_capacity_probe_required = True

        scheduler_output = scheduler.schedule()

        assert scheduler_output.kv_cache_state_transitions == []
        assert scheduler_output.preempted_req_ids == {"running"}
        assert running.status is RequestStatus.PREEMPTED

    def test_capacity_cooldown_expiry_emits_one_probe(self):
        scheduler, _ = _create_full_pressure_scheduler(demotion_stop=0.5)
        transitions = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
        )

        assert scheduler._classify_idle_kv_sessions() == []
        probe = scheduler._classify_idle_kv_sessions()

        assert len(probe) == 1
        assert scheduler._kv_demotion_capacity_probe_required is False
        assert (
            scheduler._kv_demotion_capacity_probe_transition_id
            == probe[0].transition_id
        )

    def test_pending_capacity_probe_suppresses_planning_until_success(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.5,
            num_blocks=11,
        )
        for index in range(9):
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=float(index),
                arrival_time=float(index),
            )
        transitions = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
        )
        assert scheduler._classify_idle_kv_sessions() == []
        probe = scheduler._classify_idle_kv_sessions()
        assert len(probe) == 1

        assert scheduler._classify_idle_kv_sessions() == []

        _ack_transitions(
            scheduler,
            probe,
            KVCacheTransitionStatus.SUCCESS,
        )
        resumed = scheduler._classify_idle_kv_sessions()
        assert [transition.request_id for transition in resumed] == [
            "session-1",
            "session-2",
            "session-3",
        ]

    def test_capacity_probe_success_clears_backoff(self):
        scheduler, _ = _create_full_pressure_scheduler(demotion_stop=0.5)
        transitions = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
        )
        assert scheduler._classify_idle_kv_sessions() == []
        probe = scheduler._classify_idle_kv_sessions()

        _ack_transitions(
            scheduler,
            probe,
            KVCacheTransitionStatus.SUCCESS,
        )

        assert scheduler._kv_demotion_capacity_failure_count == 0
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 0
        assert scheduler._kv_demotion_capacity_probe_required is False
        assert scheduler._kv_demotion_capacity_probe_transition_id is None

    def test_repeated_capacity_failures_use_capped_exponential_cooldown(self):
        scheduler, _ = _create_full_pressure_scheduler(demotion_stop=0.5)
        transitions = scheduler._classify_idle_kv_sessions()
        expected_cooldowns = [1, 2, 4, 8, 16, 16]

        for expected_cooldown in expected_cooldowns:
            _ack_transitions(
                scheduler,
                transitions,
                KVCacheTransitionStatus.RETRYABLE_CAPACITY,
            )
            assert (
                scheduler._kv_demotion_capacity_cooldown_steps_remaining
                == expected_cooldown
            )
            for _ in range(expected_cooldown):
                assert scheduler._classify_idle_kv_sessions() == []
            transitions = scheduler._classify_idle_kv_sessions()
            assert len(transitions) == 1

    def test_stale_validation_does_not_start_or_extend_capacity_backoff(self):
        scheduler, _ = _create_full_pressure_scheduler(demotion_stop=0.5)
        transitions = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.STALE_VALIDATION,
        )

        assert scheduler._kv_demotion_capacity_failure_count == 0
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 0
        assert scheduler._kv_demotion_capacity_probe_required is False

        transitions = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.RETRYABLE_CAPACITY,
        )
        assert scheduler._classify_idle_kv_sessions() == []
        probe = scheduler._classify_idle_kv_sessions()
        _ack_transitions(
            scheduler,
            probe,
            KVCacheTransitionStatus.STALE_VALIDATION,
        )

        assert scheduler._kv_demotion_capacity_failure_count == 1
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 0
        assert scheduler._kv_demotion_capacity_probe_required
        assert scheduler._kv_demotion_capacity_probe_transition_id is None

    def test_normal_success_does_not_activate_capacity_backoff(self):
        scheduler, _ = _create_full_pressure_scheduler()
        transitions = scheduler._classify_idle_kv_sessions()

        _ack_transitions(
            scheduler,
            transitions,
            KVCacheTransitionStatus.SUCCESS,
        )

        assert scheduler._kv_demotion_capacity_failure_count == 0
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 0
        assert scheduler._kv_demotion_capacity_probe_required is False
        assert scheduler._kv_demotion_capacity_probe_transition_id is None

    def test_pressure_demotion_skips_pending_transition(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.7,
            num_blocks=11,
        )
        sessions = [
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=float(index),
                arrival_time=float(index),
            )
            for index in range(8)
        ]
        scheduler._pending_kv_transitions[sessions[0].request_id] = MagicMock()

        transitions = scheduler._classify_idle_kv_sessions()

        assert [transition.request_id for transition in transitions] == ["session-1"]

    def test_pressure_demotion_skips_warm_session(self):
        scheduler = create_scheduler(
            demotion_start=0.8,
            demotion_stop=0.7,
            num_blocks=11,
        )
        sessions = [
            _add_waiting_session(
                scheduler,
                f"session-{index}",
                last_activity_time=float(index),
                arrival_time=float(index),
            )
            for index in range(8)
        ]
        sessions[0].kv_cache_state = KVBlockState.WARM

        transitions = scheduler._classify_idle_kv_sessions()

        assert [transition.request_id for transition in transitions] == ["session-1"]

    def test_unset_pressure_thresholds_preserve_time_based_demotion(self):
        scheduler = create_scheduler(
            hot_threshold=10.0,
            cold_threshold=20.0,
            num_blocks=11,
        )
        _add_waiting_session(
            scheduler,
            "session",
            last_activity_time=100.0,
            arrival_time=100.0,
        )

        transitions = scheduler._classify_idle_kv_sessions(current_time=110.0)

        assert [transition.request_id for transition in transitions] == ["session"]
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 0

    def test_disabled_demotion_ignores_capacity_backoff_state(self):
        scheduler = create_scheduler()
        scheduler._kv_demotion_capacity_cooldown_steps_remaining = 1
        scheduler._kv_demotion_capacity_probe_required = True

        assert scheduler._classify_idle_kv_sessions(current_time=100.0) == []
        assert scheduler._kv_demotion_capacity_cooldown_steps_remaining == 1
        assert scheduler._kv_demotion_capacity_probe_required

    def test_add_request(self):
        scheduler = create_scheduler()

        request = DummyRequest(
            request_id="test_request",
            resumable=True,
        )

        scheduler.add_request(request)

        assert "test_request" in scheduler.requests
        assert request.status == RequestStatus.WAITING
        assert len(scheduler.waiting) == 1

        next_request = DummyRequest(
            request_id="test_request",
            resumable=True,
        )
        scheduler.add_request(next_request)

        assert next_request.status == RequestStatus.WAITING
        assert len(scheduler.requests["test_request"].streaming_queue) == 1

    def test_update_request_as_session_max_token(self):
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
        )
        session.num_computed_tokens = len(session.prompt_token_ids)
        session.max_tokens = 10  # Initial max_tokens
        session._output_token_ids = [1] * 10  # reach max_tokens

        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5, 6],
        )
        new_request.sampling_params = SamplingParams(max_tokens=10)
        new_request.max_tokens = 10  # Additional max_tokens from new request

        update = StreamingUpdate.from_request(new_request)
        scheduler._update_request_as_session(session, update)

        assert session.sampling_params.max_tokens == 10
        # _update_request_as_session clears output tokens first, so
        # max_tokens = num_output_tokens (0) + update.max_tokens (10) = 10
        assert session.max_tokens == 10

        session.num_computed_tokens = len(session.prompt_token_ids)

        # Simulate generating 5 more output tokens
        session._output_token_ids = [1] * 5
        new_request2 = DummyRequest(
            request_id="session",
            prompt_token_ids=[7, 8, 9],
        )
        new_request2.sampling_params = SamplingParams(max_tokens=10)
        new_request2.max_tokens = 10
        update2 = StreamingUpdate.from_request(new_request2)
        scheduler._update_request_as_session(session, update2)

        assert session.sampling_params.max_tokens == 10
        # Again, output tokens are cleared first, so max_tokens = 0 + 10 = 10
        assert session.max_tokens == 10

    def test_update_request_as_session(self):
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
        )
        session.num_computed_tokens = len(session.prompt_token_ids)

        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5, 6],
        )
        new_request.sampling_params = SamplingParams(max_tokens=10)

        update = StreamingUpdate.from_request(new_request)
        scheduler._update_request_as_session(session, update)

        assert session.prompt_token_ids == [1, 2, 3, 4, 5, 6]
        assert session._all_token_ids == [1, 2, 3, 4, 5, 6]
        assert session.sampling_params.max_tokens == 10
        assert session.status == RequestStatus.WAITING

    def test_update_request_as_session_with_multimodal(self):
        scheduler = create_scheduler()

        mm_feature = MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="audio",
            identifier="",
            mm_position=PlaceholderRange(offset=1, length=1),
        )
        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
            mm_features=[mm_feature],
        )
        session.num_computed_tokens = len(session.prompt_token_ids)

        mm_feature = MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="audio",
            identifier="",
            mm_position=PlaceholderRange(offset=2, length=1),
        )
        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5, 6, 7],
            mm_features=[mm_feature],
        )
        update = StreamingUpdate.from_request(new_request)
        scheduler._update_request_as_session(session, update)

        assert len(session.mm_features) == 2
        assert session.mm_features[0].mm_position.offset == 1
        # 2 + len([1, 2, 3])
        assert session.mm_features[1].mm_position.offset == 5

    def test_process_streaming_requests_with_finish_session(self):
        """Test that a non-resumable request signals stream completion.

        With the new streaming API, completion is signaled by closing/finishing
        the input generator. When a non-resumable request is added to a session
        in WAITING_FOR_STREAMING_REQ state, the session is finished immediately
        with FINISHED_ABORTED status.
        """
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
            resumable=True,
            arrival_time=100.0,
        )
        scheduler.add_request(session)
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        session.num_computed_tokens = len(session.prompt_token_ids)

        # A non-resumable request signals stream completion
        close_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[0],
            resumable=False,
            max_tokens=1,
        )
        scheduler.add_request(close_request)

        # The session should be immediately finished (stream completed)
        assert session.status == RequestStatus.FINISHED_ABORTED
        # The session should be removed from the scheduler
        assert session.request_id not in scheduler.requests

    def test_streaming_request_session_update(self):
        """Test that a resumable request updates a waiting session directly.

        When a session is in WAITING_FOR_STREAMING_REQ state and a new resumable
        request arrives, the update is applied directly via _update_request_as_session,
        not queued.
        """
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
            resumable=True,
        )
        scheduler.add_request(session)
        session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        session.num_computed_tokens = len(session.prompt_token_ids)

        next_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5],
            resumable=True,
            arrival_time=200.0,
        )

        scheduler.add_request(next_request)

        # With the new behavior, when session is in WAITING_FOR_STREAMING_REQ,
        # the update is applied directly (not queued), and session status
        # becomes WAITING
        assert session.status == RequestStatus.WAITING
        assert session.prompt_token_ids == [1, 2, 3, 4, 5]
        assert session.last_activity_time == 200.0

        _ = scheduler.schedule()

        assert session.status == RequestStatus.RUNNING

    def test_update_request_as_session_with_output_tokens(self):
        scheduler = create_scheduler()

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],  # 3 prompt tokens
        )
        session.append_output_token_ids([10, 11])
        """
        The last output token (11) hasn't been "scheduled" yet, so `num_computed_tokens`
        only includes: 3 prompt + 1 output (the 10) = 4
        """
        session.num_computed_tokens = 4

        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5],
        )

        update = StreamingUpdate.from_request(new_request)
        scheduler._update_request_as_session(session, update)

        # _update_request_as_session keeps computed output tokens (they become
        # part of the prompt) and only discards the final uncomputed sampled
        # token. Computed output token 10 is kept, uncomputed token 11 is
        # discarded.
        assert session._all_token_ids == [1, 2, 3, 10, 4, 5]
        assert session.prompt_token_ids == [1, 2, 3, 10, 4, 5]
        # Output tokens list is cleared
        assert session._output_token_ids == []
        # num_computed_tokens is unchanged (KV cache still valid for computed
        # tokens)
        assert session.num_computed_tokens == 4
        # Verify that the next schedule will only process the new prompt tokens
        # num_new_tokens = num_tokens - num_computed_tokens = 6 - 4 = 2
        num_new_tokens = session.num_tokens - session.num_computed_tokens
        assert num_new_tokens == 2

    def test_streaming_e2e_lifecycle(self):
        """
        Comprehensive integration test covering complete streaming request lifecycle
        including scheduler state management and aliasing bug prevention.

        FULL LIFECYCLE:
        ================
        CYCLE 1 (Initial Decode):
        1. Add streaming request (seq_id=0) with prompt tokens [1,2,3]
        2. Schedule() creates NewRequestData with prompt_token_ids
        3. Model runner caches this prompt_token_ids reference (simulated)
        4. Model executes and generates output token 10
        5. update_from_output() appends token 10 to request._all_token_ids
        6. Request transitions to RUNNING state

        CYCLE 2 (Continue Decode):
        7. Schedule() again - request is now in scheduled_cached_reqs (not new)
        8. Model runner uses CACHED state to calculate num_tokens
        9. Model generates output token (STOP_TOKEN)
        10. update_from_output() appends STOP_TOKEN to request._all_token_ids
        11. Request transitions to WAITING_FOR_STREAMING_REQ

        CYCLE 3 (New Streaming Request):
        12. Add new streaming request (seq_id=1) with prompt tokens [4,5]
        13. Scheduler merges into session, creates NewRequestData again
        14. Model runner caches new prompt_token_ids reference
        15. Verify cached state from Cycle 1 wasn't corrupted by mutations

        CRITICAL BUG PREVENTION:
        ========================
        Without .copy() in _create_new_request_data():
        - Cycle 1 Step 3: cached_state["prompt_token_ids"] aliases
            request._all_token_ids
        - Cycle 1 Step 5: When appending token 10, cached state mutates:
            [1,2,3] -> [1,2,3,10]
        - Cycle 2 Step 8: num_tokens = len([1,2,3,10]) + len([10])
            = 5 (WRONG! Should be 4)
        - Cycle 2: Discard logic would see seq_lens=4 < num_tokens=5
            -> INCORRECTLY DISCARDS

        With .copy() in _create_new_request_data():
        - Cycle 1 Step 3: cached_state["prompt_token_ids"] is independent copy
        - Cycle 1 Step 5: Only request._all_token_ids mutates, cached stays [1,2,3]
        - Cycle 2 Step 8: num_tokens = len([1,2,3]) + len([10]) = 4 (CORRECT)
        - Cycle 2: Discard logic works correctly
        """
        scheduler = create_scheduler()

        # ═══════════════════════════════════════════════════════════════════
        # CYCLE 1: Initial Request Scheduling and First Decode
        # ═══════════════════════════════════════════════════════════════════

        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
        )
        scheduler.add_request(session)

        # Step 2: Schedule creates NewRequestData
        scheduler_output_cycle1 = scheduler.schedule()

        # Verify request is in scheduled_new_reqs (first time scheduling)
        assert len(scheduler_output_cycle1.scheduled_new_reqs) == 1
        new_req_data_cycle1 = scheduler_output_cycle1.scheduled_new_reqs[0]
        assert new_req_data_cycle1.prompt_token_ids == [1, 2, 3]
        assert (
            scheduler_output_cycle1.num_scheduled_tokens[session.request_id] == 3
        )  # [1, 2, 3]
        assert (
            session.request_id
            not in scheduler_output_cycle1.scheduled_cached_reqs.req_ids
        )

        # Step 3: Simulate model runner caching the prompt_token_ids
        # This simulates gpu_model_runner.py:706-720 CachedRequestState creation
        # The model runner makes a copy of prompt_token_ids when creating
        # CachedRequestState
        cached_state_cycle1 = {
            "req_id": session.request_id,
            "prompt_token_ids": list(
                new_req_data_cycle1.prompt_token_ids
            ),  # Explicit copy
            "output_token_ids": [],
            "num_computed_tokens": 0,
        }

        # Store original for verification
        original_cached_prompt_cycle1 = cached_state_cycle1["prompt_token_ids"].copy()

        # Step 4-5: Model execution generates token, scheduler updates request
        output_token_1 = 10
        cached_state_cycle1["output_token_ids"].append(output_token_1)

        mro_cycle1 = ModelRunnerOutput(
            req_ids=[session.request_id],
            req_id_to_index={session.request_id: 0},
            sampled_token_ids=[[output_token_1]],
            logprobs=None,
            prompt_logprobs_dict={session.request_id: None},
            pooler_output=[],
        )
        session.num_computed_tokens = len(session.prompt_token_ids)
        eco_dict_cycle1 = scheduler.update_from_output(
            scheduler_output_cycle1, mro_cycle1
        )

        # Step 6: Verify request state after Cycle 1
        eco_cycle1 = eco_dict_cycle1[session.client_index].outputs[0]
        assert eco_cycle1.finish_reason is None  # Not stopped yet
        assert session.status == RequestStatus.RUNNING
        assert session in scheduler.running
        assert session._all_token_ids == [1, 2, 3, 10]  # Mutation happened here

        # CRITICAL ASSERTION: Cached prompt_token_ids must NOT have changed
        assert (
            cached_state_cycle1["prompt_token_ids"] == original_cached_prompt_cycle1
        ), (
            f"ALIASING BUG DETECTED in Cycle 1! "
            f"cached_state['prompt_token_ids'] was mutated from "
            f"{original_cached_prompt_cycle1} to "
            f"{cached_state_cycle1['prompt_token_ids']}. "
            f"This means _create_new_request_data() didn't call .copy()!"
        )
        assert cached_state_cycle1["prompt_token_ids"] is not session._all_token_ids, (
            "ALIASING BUG! cached_state['prompt_token_ids'] is the same object as "
            "session._all_token_ids. They must be independent copies."
        )

        # ═══════════════════════════════════════════════════════════════════
        # CYCLE 2: Continue Decoding (Using Cached State)
        # ═══════════════════════════════════════════════════════════════════

        # Step 7: Schedule again - now request uses cached state
        scheduler_output_cycle2 = scheduler.schedule()

        # Verify request is NOT in scheduled_new_reqs (already cached)
        assert not scheduler_output_cycle2.scheduled_new_reqs
        assert (
            session.request_id in scheduler_output_cycle2.scheduled_cached_reqs.req_ids
        )
        assert (
            scheduler_output_cycle2.num_scheduled_tokens[session.request_id] == 1
        )  # Only the output token [10]

        # Step 8: Calculate num_tokens like gpu_model_runner.py:1284 does
        # This is where the bug would manifest!
        num_tokens_cycle2 = len(cached_state_cycle1["prompt_token_ids"]) + len(
            cached_state_cycle1["output_token_ids"]
        )

        # CRITICAL ASSERTION: num_tokens must be correct (3 prompt + 1 output = 4)
        # Without .copy(), cached_state["prompt_token_ids"] would be [1,2,3,10]
        # and num_tokens would incorrectly be 5, causing the discard bug
        expected_num_tokens_cycle2 = 4
        assert num_tokens_cycle2 == expected_num_tokens_cycle2, (
            f"DISCARD BUG WOULD TRIGGER! num_tokens calculation is wrong. "
            f"Expected {expected_num_tokens_cycle2}, got {num_tokens_cycle2}. "
            f"cached_state['prompt_token_ids'] = "
            f"{cached_state_cycle1['prompt_token_ids']} (should be [1,2,3], not [1,2,3,"
            f"10]). Without .copy(), this would be 5 = len([1,2,3,10]) + len([10]). "
            f"Discard logic would see: seq_lens={session.num_computed_tokens} "
            f"< num_tokens={num_tokens_cycle2}, triggering incorrect discard!"
        )

        # Step 9-10: Model generates STOP_TOKEN, scheduler updates
        output_token_2 = STOP_TOKEN
        cached_state_cycle1["output_token_ids"].append(output_token_2)

        mro_cycle2 = ModelRunnerOutput(
            req_ids=[session.request_id],
            req_id_to_index={session.request_id: 0},
            sampled_token_ids=[[output_token_2]],
            logprobs=None,
            prompt_logprobs_dict={session.request_id: None},
            pooler_output=[],
        )
        eco_dict_cycle2 = scheduler.update_from_output(
            scheduler_output_cycle2, mro_cycle2
        )

        # Step 11: Verify request transitioned to WAITING_FOR_STREAMING_REQ
        eco_cycle2 = eco_dict_cycle2[session.client_index].outputs[0]
        assert eco_cycle2.finish_reason == FinishReason.STOP
        assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        assert session in scheduler.skipped_waiting
        assert session._all_token_ids == [1, 2, 3, 10, STOP_TOKEN]

        # CRITICAL ASSERTION: Cached prompt_token_ids STILL must not have changed
        assert cached_state_cycle1["prompt_token_ids"] == [1, 2, 3], (
            f"ALIASING BUG DETECTED in Cycle 2! "
            f"cached_state['prompt_token_ids'] = "
            f"{cached_state_cycle1['prompt_token_ids']} (should still be [1,2,3]). "
            f"Mutations from update_from_output() leaked through!"
        )

        # ═══════════════════════════════════════════════════════════════════
        # CYCLE 3: New Streaming Request (Session Continuation)
        # ═══════════════════════════════════════════════════════════════════

        # Step 12: Add new streaming request with seq_id=1
        new_request = DummyRequest(
            request_id="session",
            prompt_token_ids=[4, 5],
        )
        scheduler.add_request(new_request)

        # With the new streaming API, when session is in WAITING_FOR_STREAMING_REQ,
        # the update is applied directly via _update_request_as_session (not queued).
        # The session status becomes WAITING after the update is applied.
        assert session.status == RequestStatus.WAITING

        # Step 13: Scheduler schedules the updated session
        scheduler_output_cycle3 = scheduler.schedule()

        # Verify scheduler created NewRequestData with merged prompt_token_ids
        assert len(scheduler_output_cycle3.scheduled_new_reqs) == 1
        assert (
            scheduler_output_cycle3.scheduled_new_reqs[0].prompt_token_ids
            == session.prompt_token_ids
        )
        assert (
            scheduler_output_cycle3.num_scheduled_tokens[session.request_id] == 2
        )  # Only new tokens [4, 5]
        # Computed output tokens are kept (become part of prompt), only the
        # final uncomputed sampled token (STOP_TOKEN) is discarded
        assert session._all_token_ids == [1, 2, 3, 10, 4, 5]
        assert session.prompt_token_ids == [1, 2, 3, 10, 4, 5]  # Includes kept output
        assert session._output_token_ids == []  # Output tokens are cleared

        # Step 14: Model runner caches NEW prompt_token_ids reference
        # The model runner makes a copy of prompt_token_ids when creating
        # CachedRequestState
        new_req_data_cycle3 = scheduler_output_cycle3.scheduled_new_reqs[0]
        cached_state_cycle3 = {
            "req_id": session.request_id,
            "prompt_token_ids": list(
                new_req_data_cycle3.prompt_token_ids
            ),  # Explicit copy
            "output_token_ids": [],
            "num_computed_tokens": session.num_computed_tokens,
        }

        # Step 15: FINAL CRITICAL VERIFICATION
        # The old cached state from Cycle 1 must still be unchanged
        assert cached_state_cycle1["prompt_token_ids"] == [1, 2, 3], (
            f"PERSISTENT ALIASING BUG! Even after new scheduling cycle, "
            f"old cached_state was mutated to "
            f"{cached_state_cycle1['prompt_token_ids']}. This proves the aliasing bug "
            f"exists!"
        )

        # The new cached state must be independent
        assert cached_state_cycle3["prompt_token_ids"] is not session._all_token_ids, (
            "ALIASING BUG in Cycle 3! Cached state is aliased to _all_token_ids."
        )

        # Both cached states must be independent of each other
        assert (
            cached_state_cycle1["prompt_token_ids"]
            is not cached_state_cycle3["prompt_token_ids"]
        ), "Cached states from different cycles should be independent objects."

    def test_update_request_as_session_partial_prefill_keeps_prompt_suffix(self):
        scheduler = create_scheduler()
        previous_prompt = list(range(540))
        delta = list(range(1000, 1100))
        session = DummyRequest(
            request_id="session",
            prompt_token_ids=list(previous_prompt),
        )
        session.num_computed_tokens = 440

        update = StreamingUpdate.from_request(
            DummyRequest(request_id="session", prompt_token_ids=list(delta))
        )
        scheduler._update_request_as_session(session, update)

        expected = previous_prompt + delta
        assert session.prompt_token_ids == expected
        assert session._all_token_ids == expected
        assert session.num_prompt_tokens == 640
        assert session.num_computed_tokens == 440

    def test_preempted_session_queued_streaming_update_keeps_prompt_tokens(self):
        scheduler = create_scheduler()
        previous_prompt = list(range(540))
        delta = list(range(1000, 1100))
        session = DummyRequest(
            request_id="session",
            prompt_token_ids=list(previous_prompt),
        )
        scheduler.add_request(session)
        assert scheduler.kv_cache_manager.allocate_slots(session, 440) is not None
        session.num_computed_tokens = 440
        session.status = RequestStatus.RUNNING
        scheduler.waiting.remove_requests([session])
        scheduler.running.append(session)

        scheduler.add_request(
            DummyRequest(request_id="session", prompt_token_ids=list(delta))
        )
        assert len(session.streaming_queue) == 1

        scheduler.running.remove(session)
        scheduler._preempt_request(session, timestamp=0.0)
        assert session.status is RequestStatus.PREEMPTED
        assert session.num_computed_tokens == 0

        queued = session.streaming_queue.popleft()
        scheduler._update_request_as_session(session, queued)

        expected = previous_prompt + delta
        assert session.prompt_token_ids == expected
        assert session._all_token_ids == expected
        assert len(session._all_token_ids) >= len(session.prompt_token_ids)

    def test_v2_new_request_data_prefill_covers_prompt_after_streaming_update(self):
        scheduler = create_scheduler()
        previous_prompt = list(range(540))
        delta = list(range(1000, 1100))
        session = DummyRequest(
            request_id="session",
            prompt_token_ids=list(previous_prompt),
        )
        session.num_computed_tokens = 440
        scheduler._update_request_as_session(
            session,
            StreamingUpdate.from_request(
                DummyRequest(request_id="session", prompt_token_ids=list(delta))
            ),
        )

        new_req = NewRequestData.from_request(
            session,
            block_ids=([],),
            prefill_token_ids=session._all_token_ids,
        )
        assert new_req.prompt_token_ids is not None
        assert new_req.prefill_token_ids is not None
        assert len(new_req.prefill_token_ids) >= len(new_req.prompt_token_ids)
        assert new_req.prefill_token_ids == new_req.prompt_token_ids
        assert len(new_req.prefill_token_ids) == 640

    def test_update_request_as_session_keeps_computed_output_once(self):
        scheduler = create_scheduler()
        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
        )
        session.append_output_token_ids([10, 11])
        session.num_computed_tokens = 4

        scheduler._update_request_as_session(
            session,
            StreamingUpdate.from_request(
                DummyRequest(request_id="session", prompt_token_ids=[4, 5])
            ),
        )

        assert session._all_token_ids == [1, 2, 3, 10, 4, 5]
        assert session.prompt_token_ids == [1, 2, 3, 10, 4, 5]
        assert session._all_token_ids.count(10) == 1
        assert 11 not in session._all_token_ids
        assert 11 not in session.prompt_token_ids
        assert session._output_token_ids == []
        assert session.max_tokens == 16

    def test_update_request_as_session_discards_async_placeholder(self):
        """A continuation must not apply an in-flight async decode token.

        EOS can stop a turn while the next decode step is already scheduled.
        If the following user chunk is applied before that output returns,
        the placeholder has to be rewound and the late frame discarded.
        """
        scheduler = create_scheduler()
        session = DummyRequest(
            request_id="session",
            prompt_token_ids=[1, 2, 3],
        )
        session.append_output_token_ids([10, 11])
        # 3 prompt + 2 sampled outputs + 1 scheduled-but-not-sampled token.
        session.num_computed_tokens = 6
        session.num_output_placeholders = 1
        session.spec_token_ids = [99]

        scheduler._update_request_as_session(
            session,
            StreamingUpdate.from_request(
                DummyRequest(request_id="session", prompt_token_ids=[4, 5])
            ),
        )

        assert session._all_token_ids == [1, 2, 3, 10, 11, 4, 5]
        assert session.prompt_token_ids == [1, 2, 3, 10, 11, 4, 5]
        assert session.num_computed_tokens == 5
        assert session.num_output_placeholders == 0
        assert session.async_tokens_to_discard == 1
        assert session.spec_token_ids == []

        from vllm.v1.core.sched.async_scheduler import AsyncScheduler

        async_scheduler = AsyncScheduler.__new__(AsyncScheduler)
        new_token_ids, stopped = async_scheduler._update_request_with_output(
            session, [77]
        )
        assert new_token_ids == []
        assert stopped is False
        assert session.async_tokens_to_discard == 0
        assert 77 not in session._all_token_ids
        assert session.num_output_placeholders == 0
