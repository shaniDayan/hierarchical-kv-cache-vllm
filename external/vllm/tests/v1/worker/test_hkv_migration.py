# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.kv_cache_state import KVCacheBlockTransition
from vllm.v1.worker.gpu import attn_utils
from vllm.v1.worker.gpu.hkv_migration import (
    HKVWarmCapacityError,
    HKVWarmMigrationManager,
    HKVWarmResidency,
    HKVWarmSlotAllocator,
    HKVWarmStaleValidationError,
    hkv_cold_debug_enabled,
    hkv_cold_pool_blocks,
)


class _TritonBackend:
    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN"


class _OtherBackend:
    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"


def _set_physical_hkv_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HKV_ENABLE_PHYSICAL_TIERS", "1")
    monkeypatch.setenv("HKV_DEBUG_MIXED_READ", "1")
    monkeypatch.setenv("HKV_ENABLE_MULTI_BLOCK_WARM_MIGRATION", "1")
    monkeypatch.setenv("HKV_WARM_POOL_BLOCKS", "16")


def _hkv_validation_inputs() -> dict:
    return {
        "kv_cache_config": SimpleNamespace(kv_cache_groups=[object()]),
        "attn_groups": [
            [SimpleNamespace(backend=_TritonBackend, layer_names=["layer"])]
        ],
        "vllm_config": SimpleNamespace(
            use_v2_model_runner=True,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
            ),
        ),
        "hot_kv_dtype": torch.float16,
        "blocks_per_kv_block": [1],
    }


def test_supported_physical_hkv_configuration_passes(monkeypatch):
    _set_physical_hkv_env(monkeypatch)

    warm_pool_blocks = attn_utils.validate_hkv_physical_configuration(
        **_hkv_validation_inputs()
    )

    assert warm_pool_blocks == 16


def test_disabled_physical_hkv_skips_validation(monkeypatch):
    monkeypatch.delenv("HKV_ENABLE_PHYSICAL_TIERS", raising=False)

    assert (
        attn_utils.validate_hkv_physical_configuration(
            kv_cache_config=None,
            attn_groups=None,
            vllm_config=None,
            hot_kv_dtype=None,
            blocks_per_kv_block=None,
        )
        is None
    )


def test_disabled_physical_hkv_initialize_skips_allocation(monkeypatch):
    monkeypatch.delenv("HKV_ENABLE_PHYSICAL_TIERS", raising=False)
    allocation_called = False

    def unexpected_allocation(*args, **kwargs):
        nonlocal allocation_called
        allocation_called = True
        raise AssertionError("WARM allocation must not be called")

    monkeypatch.setattr(torch, "zeros", unexpected_allocation)

    caches = attn_utils.initialize_hkv_warm_kv_caches(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[object(), object()]),
        attn_groups=[
            [SimpleNamespace(backend=_OtherBackend, layer_names=["layer"])]
        ],
        kernel_block_sizes=[16],
        device=torch.device("cpu"),
        vllm_config=SimpleNamespace(
            use_v2_model_runner=False,
            parallel_config=SimpleNamespace(
                tensor_parallel_size=2,
                pipeline_parallel_size=2,
                data_parallel_size=2,
            ),
        ),
        hot_kv_dtype=torch.bfloat16,
        blocks_per_kv_block=[2],
    )

    assert caches == {}
    assert not allocation_called


@pytest.mark.parametrize(
    ("mutate", "expected_field"),
    [
        (
            lambda values: values.update(
                attn_groups=[
                    [SimpleNamespace(backend=_OtherBackend, layer_names=["layer"])]
                ]
            ),
            "attention_backends",
        ),
        (
            lambda values: values.update(hot_kv_dtype=torch.bfloat16),
            "hot_kv_dtype",
        ),
        (
            lambda values: setattr(
                values["vllm_config"].parallel_config,
                "tensor_parallel_size",
                2,
            ),
            "tensor_parallel_size",
        ),
        (
            lambda values: setattr(
                values["vllm_config"].parallel_config,
                "pipeline_parallel_size",
                2,
            ),
            "pipeline_parallel_size",
        ),
        (
            lambda values: setattr(
                values["vllm_config"].parallel_config,
                "data_parallel_size",
                2,
            ),
            "data_parallel_size",
        ),
        (
            lambda values: values.update(
                kv_cache_config=SimpleNamespace(
                    kv_cache_groups=[object(), object()]
                )
            ),
            "num_kv_cache_groups",
        ),
        (
            lambda values: values.update(blocks_per_kv_block=[2]),
            "blocks_per_kv_block",
        ),
        (
            lambda values: setattr(
                values["vllm_config"], "use_v2_model_runner", False
            ),
            "v2_model_runner",
        ),
    ],
)
def test_unsupported_physical_hkv_resolved_fields_fail(
    monkeypatch,
    mutate,
    expected_field,
):
    _set_physical_hkv_env(monkeypatch)
    values = _hkv_validation_inputs()
    mutate(values)

    with pytest.raises(ValueError, match=expected_field):
        attn_utils.validate_hkv_physical_configuration(**values)


@pytest.mark.parametrize(
    ("env_name", "expected_field"),
    [
        ("HKV_DEBUG_MIXED_READ", "mixed_hot_warm_read"),
        (
            "HKV_ENABLE_MULTI_BLOCK_WARM_MIGRATION",
            "multi_block_warm_migration",
        ),
    ],
)
def test_physical_hkv_required_flags_fail(
    monkeypatch,
    env_name,
    expected_field,
):
    _set_physical_hkv_env(monkeypatch)
    monkeypatch.delenv(env_name)

    with pytest.raises(ValueError, match=expected_field):
        attn_utils.validate_hkv_physical_configuration(
            **_hkv_validation_inputs()
        )


@pytest.mark.parametrize("warm_pool_blocks", ["0", "-1", "invalid", ""])
def test_physical_hkv_invalid_warm_pool_fails(monkeypatch, warm_pool_blocks):
    _set_physical_hkv_env(monkeypatch)
    monkeypatch.setenv("HKV_WARM_POOL_BLOCKS", warm_pool_blocks)

    with pytest.raises(ValueError, match="warm_pool_blocks"):
        attn_utils.validate_hkv_physical_configuration(
            **_hkv_validation_inputs()
        )


def test_physical_hkv_reports_multiple_violations(monkeypatch):
    _set_physical_hkv_env(monkeypatch)
    monkeypatch.delenv("HKV_DEBUG_MIXED_READ")
    monkeypatch.delenv("HKV_ENABLE_MULTI_BLOCK_WARM_MIGRATION")
    monkeypatch.setenv("HKV_WARM_POOL_BLOCKS", "invalid")
    values = _hkv_validation_inputs()
    values["hot_kv_dtype"] = torch.bfloat16
    values["vllm_config"].parallel_config.tensor_parallel_size = 2

    with pytest.raises(ValueError) as exc_info:
        attn_utils.validate_hkv_physical_configuration(**values)

    message = str(exc_info.value)
    for field_name in (
        "mixed_hot_warm_read",
        "multi_block_warm_migration",
        "hot_kv_dtype",
        "tensor_parallel_size",
        "warm_pool_blocks",
    ):
        assert field_name in message


def test_physical_hkv_validation_fails_before_warm_allocation(monkeypatch):
    _set_physical_hkv_env(monkeypatch)
    values = _hkv_validation_inputs()
    values["attn_groups"] = [
        [SimpleNamespace(backend=_OtherBackend, layer_names=["layer"])]
    ]
    allocation_called = False

    def unexpected_allocation(*args, **kwargs):
        nonlocal allocation_called
        allocation_called = True
        raise AssertionError("WARM allocation must not be called")

    monkeypatch.setattr(torch, "zeros", unexpected_allocation)

    with pytest.raises(ValueError, match="attention_backends"):
        attn_utils.initialize_hkv_warm_kv_caches(
            kernel_block_sizes=[16],
            device=torch.device("cpu"),
            **values,
        )

    assert not allocation_called


def key(request_id: str, group: int, logical_block: int) -> tuple[str, int, int]:
    return request_id, group, logical_block


def transition(logical_block: int, hot_block: int) -> KVCacheBlockTransition:
    return KVCacheBlockTransition(logical_block, hot_block)


def test_allocator_determinism_identity_and_reuse():
    allocator = HKVWarmSlotAllocator(4)
    first = key("request-a", 0, 9)
    same_index_other_group = key("request-a", 1, 9)
    third = key("request-a", 0, 2)

    initial = allocator.reserve_many((first, same_index_other_group, first, third))
    assert initial.mappings == (
        (first, 0),
        (same_index_other_group, 1),
        (third, 2),
    )
    assert initial.newly_allocated == (first, same_index_other_group, third)
    allocator.commit(initial)

    fourth = key("request-b", 0, 31)
    mixed = allocator.reserve_many((same_index_other_group, fourth))
    assert mixed.mappings == ((same_index_other_group, 1), (fourth, 3))
    assert mixed.existing == (same_index_other_group,)
    allocator.commit(mixed)

    assert allocator.release_key(same_index_other_group) == 1
    replacement = key("request-b", 2, 4)
    reused = allocator.reserve_many((replacement,))
    assert reused.mappings == ((replacement, 1),)
    allocator.commit(reused)
    allocator.validate_invariants()


def test_allocator_failures_are_atomic_and_preserve_existing_mappings():
    allocator = HKVWarmSlotAllocator(2)
    existing = key("request-a", 0, 1)
    initial = allocator.reserve_many((existing,))
    allocator.commit(initial)

    with pytest.raises(HKVWarmCapacityError, match="only 1 available"):
        allocator.reserve_many(
            (existing, key("request-a", 0, 2), key("request-a", 0, 3)),
        )
    assert allocator.lookup(existing) == 0
    assert allocator.lookup(key("request-a", 0, 2)) is None
    assert allocator.num_owned_slots == 1

    candidate = key("request-a", 0, 4)
    reservation = allocator.reserve_many((existing, candidate))
    allocator.rollback(reservation)
    assert allocator.lookup(existing) == 0
    assert allocator.lookup(candidate) is None

    invalid_keys = (
        (("request-a", 0), TypeError),
        ((1, 0, 0), TypeError),
        (("request-a", True, 0), TypeError),
        (("request-a", -1, 0), ValueError),
        (("request-a", 0, True), TypeError),
        (("request-a", 0, -1), ValueError),
    )
    for invalid_key, error in invalid_keys:
        with pytest.raises(error):
            allocator.reserve_many((invalid_key,))  # type: ignore[arg-type]
    assert allocator.lookup(existing) == 0
    allocator.validate_invariants()


def test_logical_residency_is_idempotent_and_released(monkeypatch):
    hot_kv_caches = {"layer": object()}
    manager = HKVWarmMigrationManager(
        warm_capacity=3,
        hot_kv_caches=hot_kv_caches,
        warm_kv_caches={},
        device="cpu",
    )

    quantized = []

    def quantize(**kwargs):
        quantized.append((kwargs["hot_block_ids"], kwargs["warm_slot_ids"]))

    monkeypatch.setattr(attn_utils, "quantize_hkv_blocks_to_warm", quantize)
    changed = ([transition(0, 3), transition(1, 7)],)
    manager.migrate("request-a", changed, ((3, 7),))
    assert manager.warm_residency_revision == 1
    manager.migrate("request-a", changed, ((3, 7),))
    assert manager.warm_residency_revision == 1
    manager.migrate("request-b", ([transition(0, 11)],), ((11,),))
    assert manager.warm_residency_revision == 2

    assert quantized == [((3, 7), (0, 1)), ((11,), (2,))]
    assert manager.warm_residency[("request-a", 0, 0)].warm_slot_id == 0
    assert (
        manager.warm_residency[("request-a", 0, 1)]
        .temporary_shadow_hot_block_id
        == 7
    )
    assert manager.hot_kv_caches is hot_kv_caches

    assert manager.release_request("request-a") == (0, 1)
    assert manager.warm_residency_revision == 3
    assert not any(key[0] == "request-a" for key in manager.warm_residency)
    assert manager.allocator.lookup(key("request-b", 0, 0)) == 2

    assert manager.release_request("request-a") == ()
    assert manager.warm_residency_revision == 3
    manager.migrate(
        "request-c",
        ([transition(0, 3), transition(1, 13)],),
        ((3, 13),),
    )
    assert manager.warm_residency_revision == 4
    assert manager.warm_residency[("request-c", 0, 0)].warm_slot_id == 0
    assert manager.warm_residency[("request-c", 0, 1)].warm_slot_id == 1
    manager.allocator.validate_invariants()


def test_reused_hot_block_id_does_not_alias_or_corrupt_warm_residency(monkeypatch):
    """Regression test: Physical HOT block ID X is reused across requests.

    A: HOT X -> WARM slot 0
    X is reclaimed
    B receives the exact same HOT X
    B -> WARM to a different WARM slot 1
    => succeeds
    => A's WARM residency/data remains unchanged
    => releasing A does not corrupt B
    """
    hot_cache = torch.zeros((32, 2, 16, 4, 64), dtype=torch.float16)
    # Fill HOT 17 with Request A's data
    hot_cache[17, 0].fill_(1.0)
    hot_cache[17, 1].fill_(2.0)

    warm_cache = torch.zeros((4, 2, 16, 4, 68), dtype=torch.int8)

    def mock_quantize(**kwargs):
        for hot_id, warm_slot in zip(
            kwargs["hot_block_ids"], kwargs["warm_slot_ids"], strict=True
        ):
            warm_cache[warm_slot, 0].fill_(int(hot_cache[hot_id, 0][0, 0, 0].item()))
            warm_cache[warm_slot, 1].fill_(int(hot_cache[hot_id, 1][0, 0, 0].item()))

    monkeypatch.setattr(attn_utils, "quantize_hkv_blocks_to_warm", mock_quantize)

    manager = HKVWarmMigrationManager(
        warm_capacity=4,
        hot_kv_caches={"layer": hot_cache},
        warm_kv_caches={"layer": warm_cache},
        device="cpu",
    )

    # 1. Request A migrates HOT 17 -> WARM slot 0
    changed_a = ([transition(0, 17)],)
    assert manager.migrate("request-a", changed_a, ((17,),))
    assert manager.warm_residency[key("request-a", 0, 0)].warm_slot_id == 0

    # Save a copy of Request A's quantized data in WARM slot 0
    slot_a_k = warm_cache[0, 0].clone()
    slot_a_v = warm_cache[0, 1].clone()

    # 2. HOT 17 is reclaimed by scheduler and reused by Request B
    # Request B writes different data into HOT 17
    hot_cache[17, 0].fill_(10.0)
    hot_cache[17, 1].fill_(20.0)

    # 3. Request B migrates HOT 17 -> WARM (allocated to WARM slot 1)
    changed_b = ([transition(0, 17)],)
    assert manager.migrate("request-b", changed_b, ((17,),))
    assert manager.warm_residency[key("request-b", 0, 0)].warm_slot_id == 1

    # Verify Request A's WARM slot 0 data was NOT overwritten
    assert torch.equal(warm_cache[0, 0], slot_a_k)
    assert torch.equal(warm_cache[0, 1], slot_a_v)

    # Verify Request B's WARM slot 1 contains its own quantized data
    assert not torch.equal(warm_cache[1, 0], slot_a_k)
    assert not torch.equal(warm_cache[1, 1], slot_a_v)

    # 4. Releasing Request A does NOT corrupt Request B
    released_a = manager.release_request("request-a")
    assert released_a == (0,)
    assert key("request-a", 0, 0) not in manager.warm_residency
    assert manager.warm_residency[key("request-b", 0, 0)].warm_slot_id == 1
    assert manager.allocator.lookup(key("request-b", 0, 0)) == 1


@pytest.mark.parametrize(
    ("case", "error", "message"),
    [
        ("stale_source", HKVWarmStaleValidationError, "does not match"),
        ("conflicting_duplicate", ValueError, "conflicting HOT sources"),
        ("capacity", HKVWarmCapacityError, "only 1 available"),
        ("quantization", RuntimeError, "quantization failed"),
    ],
)
def test_population_failures_preserve_existing_residency(
    monkeypatch, case, error, message
):
    manager = HKVWarmMigrationManager(
        warm_capacity=2,
        hot_kv_caches={},
        warm_kv_caches={},
        device="cpu",
    )
    fail_quantization = False

    def quantize(**kwargs):
        if fail_quantization:
            raise RuntimeError("quantization failed")

    monkeypatch.setattr(attn_utils, "quantize_hkv_blocks_to_warm", quantize)
    manager.migrate("request-a", ([transition(0, 3)],), ((3,),))
    existing_revision = manager.warm_residency_revision
    existing_residency = manager.warm_residency.copy()

    if case == "stale_source":
        changed, block_table = ([transition(0, 7)],), ((8,),)
    elif case == "conflicting_duplicate":
        changed = ([transition(0, 7), transition(0, 8)],)
        block_table = ((7,),)
    elif case == "capacity":
        changed = ([transition(0, 7), transition(1, 8)],)
        block_table = ((7, 8),)
    else:
        changed, block_table = ([transition(0, 7)],), ((7,),)
        fail_quantization = True

    with pytest.raises(error, match=message):
        manager.migrate("request-b", changed, block_table)

    assert manager.warm_residency == existing_residency
    assert manager.warm_residency_revision == existing_revision
    assert manager.allocator.num_owned_slots == 1
    assert manager.allocator.lookup(key("request-a", 0, 0)) == 0
    assert manager.allocator.lookup(key("request-b", 0, 0)) is None
    manager.allocator.validate_invariants()


def test_quantize_hkv_blocks_to_warm_accepts_reused_hot_block_id(monkeypatch):
    """Direct test for production quantize_hkv_blocks_to_warm without map tensors.

    Verifies that calling quantize_hkv_blocks_to_warm with physical HOT block
    IDs and WARM slot IDs operates purely between hot/warm cache tensors without
    requiring hot_to_warm_maps, and handles reused HOT block IDs cleanly.
    """
    hot_cache = torch.zeros((32, 2, 16, 4, 64), dtype=torch.float16)
    warm_cache = torch.zeros((4, 2, 16, 4, 68), dtype=torch.int8)

    quantized_slots = []

    def mock_triton(
        hot_k, hot_v, warm_k, warm_v, k_sc, v_sc, dest_slots, pack_int4=False
    ):
        quantized_slots.append(dest_slots.clone())

    monkeypatch.setattr(
        attn_utils,
        "triton_reshape_and_cache_flash_per_token_head_quant",
        mock_triton,
    )

    # 1. Turn 1: Physical HOT block 17 is quantized to WARM slot 0 without map tensor
    attn_utils.quantize_hkv_blocks_to_warm(
        hot_kv_caches={"layer": hot_cache},
        warm_kv_caches={"layer": warm_cache},
        hot_block_ids=(17,),
        warm_slot_ids=(0,),
        device=torch.device("cpu"),
    )
    assert len(quantized_slots) == 1
    assert quantized_slots[0][0].item() == 0  # slot 0 * 16 + 0 = 0

    # 2. Turn 2: Exact same physical HOT block 17 is reused and quantized to WARM slot 2
    attn_utils.quantize_hkv_blocks_to_warm(
        hot_kv_caches={"layer": hot_cache},
        warm_kv_caches={"layer": warm_cache},
        hot_block_ids=(17,),
        warm_slot_ids=(2,),
        device=torch.device("cpu"),
    )
    assert len(quantized_slots) == 2
    assert quantized_slots[1][0].item() == 32  # slot 2 * 16 + 0 = 32


def test_cold_pool_blocks_default_and_invalid(monkeypatch):
    monkeypatch.delenv("HKV_COLD_POOL_BLOCKS", raising=False)
    assert hkv_cold_pool_blocks() == 1024
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "")
    assert hkv_cold_pool_blocks() == 1024
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "0")
    assert hkv_cold_pool_blocks() == 0
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "32")
    assert hkv_cold_pool_blocks() == 32
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "nope")
    with pytest.raises(ValueError, match="HKV_COLD_POOL_BLOCKS"):
        hkv_cold_pool_blocks()


def test_cold_debug_flag_default_off(monkeypatch):
    monkeypatch.delenv("HKV_COLD_DEBUG", raising=False)
    assert hkv_cold_debug_enabled() is False
    monkeypatch.setenv("HKV_COLD_DEBUG", "1")
    assert hkv_cold_debug_enabled() is True
    monkeypatch.setenv("HKV_COLD_DEBUG", "0")
    assert hkv_cold_debug_enabled() is False


def test_spill_and_restore_round_trip_copies_int8_slots(monkeypatch):
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "4")
    warm = torch.arange(2 * 2 * 2 * 2 * 4, dtype=torch.int8).reshape(2, 2, 2, 2, 4)
    warm_caches = {"layer": warm, "alias": warm}
    manager = HKVWarmMigrationManager(
        warm_capacity=2,
        hot_kv_caches={},
        warm_kv_caches=warm_caches,
        device=torch.device("cpu"),
    )
    key = ("req", 0, 3)
    reservation = manager.allocator.reserve_many([key])
    manager.allocator.commit(reservation)
    manager.warm_residency[key] = HKVWarmResidency(
        warm_slot_id=0,
        temporary_shadow_hot_block_id=9,
    )
    original = warm[0].clone()
    blocks = ([KVCacheBlockTransition(3, 0)],)

    assert manager.spill_request_to_cold("req", blocks) is True
    assert key not in manager.warm_residency
    assert manager.allocator.num_free_slots == 2
    assert manager.cold_residency[key].cold_slot_id == 0
    assert manager.cold_kv_caches["alias"] is manager.cold_kv_caches["layer"]
    assert torch.equal(manager.cold_kv_caches["layer"][0], original)
    assert manager.spill_request_to_cold("req", blocks) is False

    warm[0].fill_(7)
    assert manager.restore_request_from_cold("req", blocks) is True
    assert torch.equal(warm[0], original)
    assert key in manager.warm_residency
    assert manager.cold_residency == {}
    assert manager.cold_allocator is not None
    assert manager.cold_allocator.num_free_slots == 4
    assert manager.restore_request_from_cold("req", blocks) is False
    assert manager.spill_request_to_cold("req", blocks) is True
    manager.release_request("req")
    assert manager.cold_residency == {}
    assert manager.cold_allocator.num_free_slots == 4


def test_cold_debug_logs_host_copy_memory_and_restore_latency(
    monkeypatch, caplog
):
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "4")
    monkeypatch.setenv("HKV_COLD_DEBUG", "1")
    warm = torch.arange(2 * 2 * 2 * 2 * 4, dtype=torch.int8).reshape(2, 2, 2, 2, 4)
    manager = HKVWarmMigrationManager(
        warm_capacity=2,
        hot_kv_caches={},
        warm_kv_caches={"layer": warm},
        device=torch.device("cpu"),
    )
    key = ("req", 0, 3)
    reservation = manager.allocator.reserve_many([key])
    manager.allocator.commit(reservation)
    manager.warm_residency[key] = HKVWarmResidency(
        warm_slot_id=0,
        temporary_shadow_hot_block_id=9,
    )
    blocks = ([KVCacheBlockTransition(3, 0)],)

    with caplog.at_level("INFO"):
        assert manager.spill_request_to_cold("req", blocks) is True
        allocated, occupied = manager.cold_pool_memory_bytes()
        assert allocated == warm.numel() // 2 * 4
        assert occupied == allocated // 4
        assert manager.restore_request_from_cold("req", blocks) is True

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "moved block to CPU" in messages
    assert "logical_block=3" in messages
    assert "pool_allocated_bytes=" in messages
    assert "COLD->WARM" in messages
    assert "copy_ms=" in messages
    assert "restore_kind=int8_copy recompute=false" in messages
    allocated_after, occupied_after = manager.cold_pool_memory_bytes()
    assert allocated_after == allocated
    assert occupied_after == 0
    snapshot = manager.cold_metrics_snapshot()
    assert snapshot["spilled_blocks"] == 1
    assert snapshot["restored_blocks"] == 1
    assert snapshot["dropped_cold_blocks"] == 0


def test_cold_metrics_count_drop_without_restore(monkeypatch):
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "4")
    warm = torch.zeros((2, 2, 2, 2, 4), dtype=torch.int8)
    manager = HKVWarmMigrationManager(
        warm_capacity=2,
        hot_kv_caches={},
        warm_kv_caches={"layer": warm},
        device=torch.device("cpu"),
    )
    key = ("req", 0, 1)
    reservation = manager.allocator.reserve_many([key])
    manager.allocator.commit(reservation)
    manager.warm_residency[key] = HKVWarmResidency(0, 4)
    blocks = ([KVCacheBlockTransition(1, 0)],)

    assert manager.spill_request_to_cold("req", blocks) is True
    manager.release_request("req")
    snapshot = manager.cold_metrics_snapshot()
    assert snapshot["spilled_blocks"] == 1
    assert snapshot["restored_blocks"] == 0
    assert snapshot["dropped_cold_blocks"] == 1
    assert snapshot["dropped_cold_sessions"] == 1
    assert snapshot["resident_cold_blocks"] == 0


def test_spill_rolls_back_when_cold_pool_is_full(monkeypatch):
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "1")
    warm = torch.zeros((2, 2, 1, 1, 4), dtype=torch.int8)
    manager = HKVWarmMigrationManager(
        warm_capacity=2,
        hot_kv_caches={},
        warm_kv_caches={"layer": warm},
        device=torch.device("cpu"),
    )
    keys = [("req", 0, 0), ("req", 0, 1)]
    reservation = manager.allocator.reserve_many(keys)
    manager.allocator.commit(reservation)
    for slot, key in enumerate(keys):
        manager.warm_residency[key] = HKVWarmResidency(
            warm_slot_id=slot,
            temporary_shadow_hot_block_id=slot,
        )
    blocks = (
        [
            KVCacheBlockTransition(0, 0),
            KVCacheBlockTransition(1, 0),
        ],
    )

    with pytest.raises(HKVWarmCapacityError, match="COLD slots"):
        manager.spill_request_to_cold("req", blocks)

    assert set(manager.warm_residency) == set(keys)
    assert manager.cold_residency == {}
    assert manager.allocator.num_free_slots == 0


def test_spill_rejects_residency_mismatch(monkeypatch):
    monkeypatch.setenv("HKV_COLD_POOL_BLOCKS", "2")
    warm = torch.zeros((1, 2, 1, 1, 4), dtype=torch.int8)
    manager = HKVWarmMigrationManager(
        warm_capacity=1,
        hot_kv_caches={},
        warm_kv_caches={"layer": warm},
        device=torch.device("cpu"),
    )
    key = ("req", 0, 0)
    reservation = manager.allocator.reserve_many([key])
    manager.allocator.commit(reservation)
    manager.warm_residency[key] = HKVWarmResidency(0, 1)

    with pytest.raises(HKVWarmStaleValidationError, match="does not match"):
        manager.spill_request_to_cold(
            "req", ([KVCacheBlockTransition(4, 0)],)
        )
