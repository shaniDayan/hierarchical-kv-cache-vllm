# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import init_logger
from vllm.v1.kv_cache_state import KVCacheBlockTransition

logger = init_logger(__name__)

_HKV_COLD_POOL_BLOCKS_ENV = "HKV_COLD_POOL_BLOCKS"
_HKV_COLD_POOL_BLOCKS_DEFAULT = 1024
_HKV_COLD_DEBUG_ENV = "HKV_COLD_DEBUG"
_HKV_TRUE_VALUES = {"1", "true", "yes", "on"}


class HKVWarmAllocatorError(RuntimeError):
    """Base error for WARM-slot allocation failures."""


class HKVWarmCapacityError(HKVWarmAllocatorError):
    """Raised when a reservation cannot fit in the WARM pool."""


class HKVWarmOwnershipError(HKVWarmAllocatorError):
    """Raised when WARM-slot ownership is inconsistent."""


class HKVWarmReservationError(HKVWarmAllocatorError):
    """Raised for invalid reservation lifecycle operations."""


class HKVWarmStaleValidationError(HKVWarmAllocatorError):
    """Raised when transition source HOT blocks or bounds do not match current state."""


def is_hkv_multi_block_warm_migration_enabled() -> bool:
    return os.getenv("HKV_ENABLE_MULTI_BLOCK_WARM_MIGRATION") == "1"


def hkv_cold_pool_blocks() -> int:
    """Host slots for COLD copy-back.

    Unset or empty uses the branch default of 1024. An explicit ``0``
    disables the tier.
    """
    raw_value = os.getenv(_HKV_COLD_POOL_BLOCKS_ENV)
    if raw_value is None or raw_value.strip() == "":
        return _HKV_COLD_POOL_BLOCKS_DEFAULT
    raw = raw_value.strip()
    if not raw.isdigit():
        raise ValueError(
            f"{_HKV_COLD_POOL_BLOCKS_ENV} must be a non-negative integer; "
            f"got {raw!r}"
        )
    return int(raw)


def hkv_cold_debug_enabled() -> bool:
    """True when COLD spill/restore debug logs are requested. Off by default."""
    return os.getenv(_HKV_COLD_DEBUG_ENV, "").strip().lower() in _HKV_TRUE_VALUES


HKVWarmLogicalKey = tuple[str, int, int]


@dataclass(frozen=True, slots=True)
class HKVWarmReservation:
    """One transactional WARM-slot reservation.

    Ownership is visible through the allocator immediately after reservation.
    Commit validates and closes the transaction. Rollback removes only the
    mappings listed in ``newly_allocated``.
    """

    mappings: tuple[tuple[HKVWarmLogicalKey, int], ...]
    existing: tuple[HKVWarmLogicalKey, ...]
    newly_allocated: tuple[HKVWarmLogicalKey, ...]
    _reservation_id: int = field(repr=False, compare=False)
    _allocator_token: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class HKVWarmResidency:
    warm_slot_id: int
    temporary_shadow_hot_block_id: int


@dataclass(frozen=True, slots=True)
class HKVColdResidency:
    """One logical block stored in the pinned host pool."""

    cold_slot_id: int


class HKVWarmSlotAllocator:
    """Deterministic transactional allocator for WARM KV-cache slots."""

    def __init__(self, capacity: int, *, slot_kind: str = "WARM") -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool):
            raise TypeError("capacity must be an integer")
        if capacity <= 0:
            raise ValueError("capacity must be greater than zero")

        self.capacity = capacity
        self.slot_kind = slot_kind
        self._allocator_token = object()
        self._next_reservation_id = 0
        self._active_reservation: HKVWarmReservation | None = None
        self._key_to_slot: dict[HKVWarmLogicalKey, int] = {}
        self._slot_to_key: dict[int, HKVWarmLogicalKey] = {}
        self._free_slots = list(range(capacity))
        self._free_slot_set = set(self._free_slots)
        heapq.heapify(self._free_slots)

    @property
    def num_owned_slots(self) -> int:
        return len(self._key_to_slot)

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    def lookup(self, key: HKVWarmLogicalKey) -> int | None:
        """Return the WARM slot owned by ``key``, if any."""
        self._validate_logical_key(key)
        return self._key_to_slot.get(key)

    def owner_of(self, slot: int) -> HKVWarmLogicalKey | None:
        """Return the logical key owning ``slot``, if any."""
        self._validate_slot(slot)
        return self._slot_to_key.get(slot)

    def reserve_many(
        self,
        keys: Iterable[HKVWarmLogicalKey],
    ) -> HKVWarmReservation:
        """Reserve slots for all unique logical keys or none of them."""
        if self._active_reservation is not None:
            raise HKVWarmReservationError(
                "the active reservation must be committed or rolled back first"
            )

        keys = tuple(keys)
        for key in keys:
            self._validate_logical_key(key)
        unique_keys = tuple(dict.fromkeys(keys))
        existing: list[HKVWarmLogicalKey] = []
        new_keys: list[HKVWarmLogicalKey] = []
        for key in unique_keys:
            if key in self._key_to_slot:
                existing.append(key)
            else:
                new_keys.append(key)

        if len(new_keys) > self.num_free_slots:
            raise HKVWarmCapacityError(
                f"cannot reserve {len(new_keys)} new {self.slot_kind} slots with "
                f"only {self.num_free_slots} available"
            )

        for key in new_keys:
            slot = heapq.heappop(self._free_slots)
            self._free_slot_set.remove(slot)
            self._key_to_slot[key] = slot
            self._slot_to_key[slot] = key

        mappings = tuple(
            (key, self._key_to_slot[key]) for key in unique_keys
        )
        reservation = HKVWarmReservation(
            mappings=mappings,
            existing=tuple(existing),
            newly_allocated=tuple(new_keys),
            _reservation_id=self._next_reservation_id,
            _allocator_token=self._allocator_token,
        )
        self._next_reservation_id += 1
        self._active_reservation = reservation
        return reservation

    def commit(self, reservation: HKVWarmReservation) -> None:
        """Validate and close a successful reservation."""
        self._validate_active_reservation(reservation)
        self._active_reservation = None

    def rollback(self, reservation: HKVWarmReservation) -> None:
        """Remove only mappings newly created by ``reservation``."""
        self._validate_active_reservation(reservation)
        for key in reservation.newly_allocated:
            self._release_key(key)
        self._active_reservation = None

    def release_key(self, key: HKVWarmLogicalKey) -> int | None:
        """Release ``key`` and return its former slot, if present."""
        self._require_no_active_reservation()
        self._validate_logical_key(key)
        return self._release_key(key)

    def release_keys(
        self, keys: Iterable[HKVWarmLogicalKey]
    ) -> tuple[int, ...]:
        """Release multiple keys, ignoring duplicates and unknown keys."""
        self._require_no_active_reservation()
        keys = tuple(keys)
        for key in keys:
            self._validate_logical_key(key)
        released_slots: list[int] = []
        for key in dict.fromkeys(keys):
            slot = self._release_key(key)
            if slot is not None:
                released_slots.append(slot)
        return tuple(released_slots)

    def clear(self) -> None:
        """Clear ownership and restore every WARM slot to the free heap."""
        self._active_reservation = None
        self._key_to_slot.clear()
        self._slot_to_key.clear()
        self._free_slots = list(range(self.capacity))
        self._free_slot_set = set(self._free_slots)
        heapq.heapify(self._free_slots)

    reset = clear

    def validate_invariants(self) -> None:
        """Assert allocator map, ownership, and free-slot consistency."""
        free_slots = set(self._free_slots)
        owned_slots = set(self._slot_to_key)
        all_slots = set(range(self.capacity))

        assert len(self._free_slots) == len(free_slots)
        assert free_slots == self._free_slot_set
        assert free_slots.isdisjoint(owned_slots)
        assert free_slots | owned_slots == all_slots
        assert len(owned_slots) + len(free_slots) == self.capacity
        assert len(self._key_to_slot) == len(self._slot_to_key)

        for key, slot in self._key_to_slot.items():
            assert 0 <= slot < self.capacity
            assert self._slot_to_key[slot] == key
        for slot, key in self._slot_to_key.items():
            assert 0 <= slot < self.capacity
            assert self._key_to_slot[key] == slot

        if self._active_reservation is not None:
            reservation = self._active_reservation
            for key, slot in reservation.mappings:
                assert self._key_to_slot[key] == slot

    def _release_key(self, key: HKVWarmLogicalKey) -> int | None:
        slot = self._key_to_slot.get(key)
        if slot is None:
            return None
        reverse_key = self._slot_to_key.get(slot)
        if reverse_key != key:
            raise HKVWarmOwnershipError(
                f"inconsistent reverse ownership for logical key {key!r}"
            )
        if slot in self._free_slot_set:
            raise HKVWarmOwnershipError(f"WARM slot {slot} is already free")

        del self._key_to_slot[key]
        del self._slot_to_key[slot]
        heapq.heappush(self._free_slots, slot)
        self._free_slot_set.add(slot)
        return slot

    def _validate_active_reservation(
        self, reservation: HKVWarmReservation
    ) -> None:
        if reservation._allocator_token is not self._allocator_token:
            raise HKVWarmReservationError(
                "reservation belongs to a different allocator"
            )
        if self._active_reservation is not reservation:
            raise HKVWarmReservationError("reservation is not active")
        for key, slot in reservation.mappings:
            if (
                self._key_to_slot.get(key) != slot
                or self._slot_to_key.get(slot) != key
            ):
                raise HKVWarmOwnershipError(
                    f"ownership changed during reservation for logical key {key!r}"
                )

    def _require_no_active_reservation(self) -> None:
        if self._active_reservation is not None:
            raise HKVWarmReservationError(
                "cannot modify ownership while a reservation is active"
            )

    def _validate_slot(self, slot: int) -> None:
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise TypeError("slot must be an integer")
        if slot < 0 or slot >= self.capacity:
            raise ValueError(f"slot must be in [0, {self.capacity})")

    @staticmethod
    def _validate_logical_key(key: HKVWarmLogicalKey) -> None:
        if not isinstance(key, tuple) or len(key) != 3:
            raise TypeError("logical key must be a three-element tuple")
        request_id, cache_group_index, logical_block_index = key
        if not isinstance(request_id, str):
            raise TypeError("logical key request_id must be a string")
        for name, value in (
            ("cache_group_index", cache_group_index),
            ("logical_block_index", logical_block_index),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"logical key {name} must be an integer")
            if value < 0:
                raise ValueError(f"logical key {name} must be non-negative")


class HKVWarmMigrationManager:
    def __init__(
        self,
        *,
        warm_capacity: int,
        hot_kv_caches: dict[str, Any],
        warm_kv_caches: dict[str, Any],
        device: Any,
    ) -> None:
        self.allocator = HKVWarmSlotAllocator(warm_capacity)
        self.hot_kv_caches = hot_kv_caches
        self.warm_kv_caches = warm_kv_caches
        self.device = device
        self.warm_residency: dict[tuple[str, int, int], HKVWarmResidency] = {}
        self.warm_residency_revision = 0
        self.cold_allocator: HKVWarmSlotAllocator | None = None
        self.cold_kv_caches: dict[str, Any] = {}
        self.cold_residency: dict[tuple[str, int, int], HKVColdResidency] = {}
        self.cold_metrics: dict[str, int] = {
            "spilled_blocks": 0,
            "restored_blocks": 0,
            "spilled_sessions": 0,
            "restored_sessions": 0,
            "dropped_cold_blocks": 0,
            "dropped_cold_sessions": 0,
        }

    def migrate(
        self,
        request_id: str,
        changed_blocks: Sequence[Sequence[KVCacheBlockTransition]],
        request_block_table: Sequence[Sequence[int]],
    ) -> bool:
        """Populate logical WARM residency from validated HOT blocks.

        Returns True if new quantization work was enqueued, False if all
        requested blocks were already resident (idempotent repeat).
        """
        if len(changed_blocks) != len(request_block_table):
            raise ValueError("transition and block-table groups must match")

        normalized: dict[HKVWarmLogicalKey, int] = {}
        for cache_group_index, group in enumerate(changed_blocks):
            current_group = request_block_table[cache_group_index]
            for block in group:
                if not isinstance(block, KVCacheBlockTransition):
                    raise TypeError("invalid KV-cache block transition")
                if (
                    not isinstance(block.logical_block_index, int)
                    or isinstance(block.logical_block_index, bool)
                    or block.logical_block_index < 0
                ):
                    raise ValueError(
                        "logical block index must be a non-negative integer"
                    )
                key = (request_id, cache_group_index, block.logical_block_index)
                source_hot_block_id = block.source_hot_block_id
                if (
                    not isinstance(source_hot_block_id, int)
                    or isinstance(source_hot_block_id, bool)
                    or source_hot_block_id < 0
                ):
                    raise ValueError(
                        "source HOT block ID must be a non-negative integer"
                    )
                previous_source = normalized.get(key)
                if (
                    previous_source is not None
                    and previous_source != source_hot_block_id
                ):
                    raise ValueError(
                        f"logical key {key!r} has conflicting HOT sources"
                    )
                normalized[key] = source_hot_block_id

                if block.logical_block_index >= len(current_group):
                    raise HKVWarmStaleValidationError(
                        f"logical block index {block.logical_block_index} is "
                        f"outside current block-table group {cache_group_index}"
                    )
                current_hot_block_id = current_group[block.logical_block_index]
                if current_hot_block_id != block.source_hot_block_id:
                    raise HKVWarmStaleValidationError(
                        f"source HOT block {block.source_hot_block_id} does not "
                        f"match current block-table value {current_hot_block_id} "
                        f"for {key!r}"
                    )
                existing = self.warm_residency.get(key)
                if (
                    existing is not None
                    and existing.temporary_shadow_hot_block_id
                    != block.source_hot_block_id
                ):
                    raise HKVWarmStaleValidationError(
                        f"logical key {key!r} already shadows "
                        f"HOT block {existing.temporary_shadow_hot_block_id}"
                    )

        new_entries = {
            key: hot_block_id
            for key, hot_block_id in normalized.items()
            if key not in self.warm_residency
        }
        if not new_entries:
            return False

        reservation = self.allocator.reserve_many(new_entries)
        mappings = dict(reservation.mappings)
        new_hot_block_ids = tuple(
            new_entries[key] for key in reservation.newly_allocated
        )
        new_warm_slot_ids = tuple(
            mappings[key] for key in reservation.newly_allocated
        )
        try:
            if new_hot_block_ids:
                from vllm.v1.worker.gpu.attn_utils import (
                    quantize_hkv_blocks_to_warm,
                )

                quantize_hkv_blocks_to_warm(
                    hot_kv_caches=self.hot_kv_caches,
                    warm_kv_caches=self.warm_kv_caches,
                    hot_block_ids=new_hot_block_ids,
                    warm_slot_ids=new_warm_slot_ids,
                    device=self.device,
                )
        except Exception:
            self.allocator.rollback(reservation)
            raise
        self.allocator.commit(reservation)
        for key, hot_block_id in new_entries.items():
            self.warm_residency[key] = HKVWarmResidency(
                warm_slot_id=mappings[key],
                temporary_shadow_hot_block_id=hot_block_id,
            )
        self.warm_residency_revision += 1
        return True

    def spill_request_to_cold(
        self,
        request_id: str,
        changed_blocks: Sequence[Sequence[KVCacheBlockTransition]],
    ) -> bool:
        """Copy INT8 WARM slots to pinned host memory and free the GPU slots.

        Does not read HOT. Those block ids may already have been reused.
        Returns True when a new copy ran.
        """
        return self._transfer_residency(request_id, changed_blocks, to_cold=True)

    def restore_request_from_cold(
        self,
        request_id: str,
        changed_blocks: Sequence[Sequence[KVCacheBlockTransition]],
    ) -> bool:
        """Copy pinned slots back into free WARM slots.

        Returns True when a new copy ran. The host copy stays put when the
        WARM pool cannot take the session.
        """
        return self._transfer_residency(request_id, changed_blocks, to_cold=False)

    def _transfer_residency(
        self,
        request_id: str,
        changed_blocks: Sequence[Sequence[KVCacheBlockTransition]],
        *,
        to_cold: bool,
    ) -> bool:
        keys = self._planned_logical_keys(request_id, changed_blocks)
        planned = set(keys)
        source = self.warm_residency if to_cold else self.cold_residency
        dest = self.cold_residency if to_cold else self.warm_residency
        source_keys = self._keys_for_request(source, request_id)
        dest_keys = self._keys_for_request(dest, request_id)
        if planned == dest_keys and not source_keys:
            return False
        if planned != source_keys or dest_keys:
            tier = "WARM" if to_cold else "COLD"
            raise HKVWarmStaleValidationError(
                f"{tier} residency for {request_id} does not match the plan"
            )
        if to_cold:
            self._ensure_cold_pool()
        dest_allocator = self.cold_allocator if to_cold else self.allocator
        source_allocator = self.allocator if to_cold else self.cold_allocator
        if dest_allocator is None or source_allocator is None:
            raise HKVWarmStaleValidationError(
                f"residency for {request_id} does not match the plan"
            )

        reservation = dest_allocator.reserve_many(keys)
        mappings = dict(reservation.mappings)
        src_slot_ids = tuple(self._slot_of(source[key]) for key in keys)
        dst_slot_ids = tuple(mappings[key] for key in keys)
        debug = hkv_cold_debug_enabled()
        started = 0.0
        try:
            from vllm.v1.worker.gpu.attn_utils import copy_hkv_kv_slots

            started = time.perf_counter() if debug else 0.0
            copy_hkv_kv_slots(
                src_kv_caches=(
                    self.warm_kv_caches if to_cold else self.cold_kv_caches
                ),
                dst_kv_caches=(
                    self.cold_kv_caches if to_cold else self.warm_kv_caches
                ),
                src_slot_ids=src_slot_ids,
                dst_slot_ids=dst_slot_ids,
            )
            self._synchronize_device()
        except Exception:
            dest_allocator.rollback(reservation)
            raise
        copy_ms = (time.perf_counter() - started) * 1000.0 if debug else 0.0
        dest_allocator.commit(reservation)
        source_allocator.release_keys(keys)
        for key in keys:
            slot = mappings[key]
            del source[key]
            if to_cold:
                dest[key] = HKVColdResidency(cold_slot_id=slot)
            else:
                dest[key] = HKVWarmResidency(
                    warm_slot_id=slot,
                    temporary_shadow_hot_block_id=0,
                )
        self.warm_residency_revision += 1
        if to_cold:
            self.cold_metrics["spilled_blocks"] += len(keys)
            self.cold_metrics["spilled_sessions"] += 1
        else:
            self.cold_metrics["restored_blocks"] += len(keys)
            self.cold_metrics["restored_sessions"] += 1
        if debug:
            self._log_cold_transfer(
                request_id=request_id,
                keys=keys,
                src_slot_ids=src_slot_ids,
                dst_slot_ids=dst_slot_ids,
                to_cold=to_cold,
                copy_ms=copy_ms,
            )
        return True

    def release_request(self, request_id: str) -> tuple[int, ...]:
        """Invalidate and release WARM and COLD mappings owned by a request."""
        warm_keys = [
            key for key in self.warm_residency if key[0] == request_id
        ]
        cold_keys = [
            key for key in self.cold_residency if key[0] == request_id
        ]
        if not warm_keys and not cold_keys:
            return ()
        released_slots: tuple[int, ...] = ()
        if warm_keys:
            released_slots = self.allocator.release_keys(warm_keys)
            for key in warm_keys:
                del self.warm_residency[key]
            self.warm_residency_revision += 1
        if cold_keys and self.cold_allocator is not None:
            self.cold_allocator.release_keys(cold_keys)
            for key in cold_keys:
                del self.cold_residency[key]
            self.cold_metrics["dropped_cold_blocks"] += len(cold_keys)
            self.cold_metrics["dropped_cold_sessions"] += 1
        return released_slots

    def cold_metrics_snapshot(self) -> dict[str, int]:
        """Return COLD counters plus blocks still resident on the host."""
        snapshot = dict(self.cold_metrics)
        snapshot["resident_cold_blocks"] = len(self.cold_residency)
        allocated_bytes, occupied_bytes = self.cold_pool_memory_bytes()
        snapshot["pool_allocated_bytes"] = allocated_bytes
        snapshot["pool_occupied_bytes"] = occupied_bytes
        return snapshot

    def log_cold_metrics_summary(self) -> dict[str, int]:
        """Log the end-of-run COLD counters. Safe to call when COLD is unused."""
        snapshot = self.cold_metrics_snapshot()
        if hkv_cold_pool_blocks() <= 0 and not any(
            snapshot[key]
            for key in (
                "spilled_blocks",
                "restored_blocks",
                "dropped_cold_blocks",
                "resident_cold_blocks",
            )
        ):
            return snapshot
        logger.info("HKV COLD metrics: %s", snapshot)
        return snapshot

    def _ensure_cold_pool(self) -> None:
        """Allocate the pinned host pool once, on the first spill."""
        if self.cold_allocator is not None:
            return
        capacity = hkv_cold_pool_blocks()
        if capacity <= 0:
            raise HKVWarmCapacityError(
                "cannot reserve COLD slots because HKV_COLD_POOL_BLOCKS is 0"
            )
        import torch

        pin_memory = torch.cuda.is_available()
        cold_caches: dict[str, Any] = {}
        shared: dict[int, Any] = {}
        for layer_name, warm_cache in self.warm_kv_caches.items():
            storage_ptr = warm_cache.untyped_storage().data_ptr()
            existing = shared.get(storage_ptr)
            if existing is not None:
                cold_caches[layer_name] = existing
                continue
            host_cache = torch.empty(
                (capacity, *warm_cache.shape[1:]),
                dtype=warm_cache.dtype,
                device="cpu",
                pin_memory=pin_memory,
            )
            shared[storage_ptr] = host_cache
            cold_caches[layer_name] = host_cache
        if not cold_caches:
            raise HKVWarmCapacityError(
                "cannot reserve COLD slots without a physical WARM pool"
            )
        self.cold_kv_caches = cold_caches
        self.cold_allocator = HKVWarmSlotAllocator(capacity, slot_kind="COLD")
        allocated_bytes, _occupied_bytes = self.cold_pool_memory_bytes()
        logger.info(
            "Allocated pinned HKV COLD pool with %d blocks (%d host bytes)",
            capacity,
            allocated_bytes,
        )
        if hkv_cold_debug_enabled():
            logger.info(
                "HKV COLD debug: host pool allocated_bytes=%d "
                "occupied_bytes≈0 owned_slots=0 capacity=%d",
                allocated_bytes,
                capacity,
            )

    def cold_pool_memory_bytes(self) -> tuple[int, int]:
        """Return allocated and occupied host bytes for unique COLD tensors."""
        if not self.cold_kv_caches or self.cold_allocator is None:
            return 0, 0
        seen: set[int] = set()
        allocated = 0
        for tensor in self.cold_kv_caches.values():
            storage = tensor.untyped_storage()
            ptr = int(storage.data_ptr())
            if ptr in seen:
                continue
            seen.add(ptr)
            allocated += int(storage.nbytes())
        capacity = self.cold_allocator.capacity
        owned = self.cold_allocator.num_owned_slots
        occupied = (allocated * owned) // capacity if capacity else 0
        return allocated, occupied

    def _log_cold_transfer(
        self,
        *,
        request_id: str,
        keys: Sequence[HKVWarmLogicalKey],
        src_slot_ids: Sequence[int],
        dst_slot_ids: Sequence[int],
        to_cold: bool,
        copy_ms: float,
    ) -> None:
        """Log a completed host copy. Restore copies INT8 bytes; it does not recompute."""
        direction = "WARM->COLD" if to_cold else "COLD->WARM"
        allocated_bytes, occupied_bytes = self.cold_pool_memory_bytes()
        owned = (
            self.cold_allocator.num_owned_slots
            if self.cold_allocator is not None
            else 0
        )
        capacity = (
            self.cold_allocator.capacity if self.cold_allocator is not None else 0
        )
        bytes_per_slot = allocated_bytes // capacity if capacity else 0
        moved_bytes = bytes_per_slot * len(keys)
        for key, src_slot, dst_slot in zip(
            keys, src_slot_ids, dst_slot_ids, strict=True
        ):
            _request_id, group_idx, logical_idx = key
            if to_cold:
                logger.info(
                    "HKV COLD debug: moved block to CPU request_id=%s "
                    "group=%d logical_block=%d warm_slot=%d cold_slot=%d",
                    request_id,
                    group_idx,
                    logical_idx,
                    src_slot,
                    dst_slot,
                )
            else:
                logger.info(
                    "HKV COLD debug: restored block from CPU request_id=%s "
                    "group=%d logical_block=%d cold_slot=%d warm_slot=%d",
                    request_id,
                    group_idx,
                    logical_idx,
                    src_slot,
                    dst_slot,
                )
        logger.info(
            "HKV COLD debug: %s request_id=%s blocks=%d copy_ms=%.3f "
            "moved_bytes≈%d restore_kind=int8_copy recompute=false "
            "pool_allocated_bytes=%d pool_occupied_bytes≈%d "
            "owned_slots=%d capacity=%d spilled_blocks=%d restored_blocks=%d",
            direction,
            request_id,
            len(keys),
            copy_ms,
            moved_bytes,
            allocated_bytes,
            occupied_bytes,
            owned,
            capacity,
            self.cold_metrics["spilled_blocks"],
            self.cold_metrics["restored_blocks"],
        )

    def _synchronize_device(self) -> None:
        """Fence the current stream before a freed GPU slot can be reused."""
        import torch

        device = (
            self.device
            if isinstance(self.device, torch.device)
            else torch.device(self.device)
        )
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.current_stream(device).synchronize()

    def _planned_logical_keys(
        self,
        request_id: str,
        changed_blocks: Sequence[Sequence[KVCacheBlockTransition]],
    ) -> tuple[HKVWarmLogicalKey, ...]:
        keys: list[HKVWarmLogicalKey] = []
        for group_idx, group in enumerate(changed_blocks):
            for block in group:
                if not isinstance(block, KVCacheBlockTransition):
                    raise TypeError("invalid KV-cache block transition")
                key = (request_id, group_idx, block.logical_block_index)
                if key in keys:
                    raise ValueError(f"duplicate logical key {key!r}")
                keys.append(key)
        if not keys:
            raise HKVWarmStaleValidationError(
                f"request {request_id} cold transition has no blocks"
            )
        return tuple(keys)

    @staticmethod
    def _slot_of(entry: HKVWarmResidency | HKVColdResidency) -> int:
        if isinstance(entry, HKVColdResidency):
            return entry.cold_slot_id
        return entry.warm_slot_id

    @staticmethod
    def _keys_for_request(
        residency: dict[HKVWarmLogicalKey, Any],
        request_id: str,
    ) -> set[HKVWarmLogicalKey]:
        return {key for key in residency if key[0] == request_id}
