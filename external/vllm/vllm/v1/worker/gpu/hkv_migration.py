# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm.v1.kv_cache_state import KVCacheBlockTransition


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


HKVWarmLogicalKey = tuple[str, int, int]
SHARED_WARM_OWNER_PREFIX = "\x00hkv-shared:"


def shared_warm_owner_key(
    cache_group_index: int, block_hash: bytes
) -> HKVWarmLogicalKey:
    """Allocator key for one shared INT8 prefix block.

    The leading NUL keeps the key from matching a request id, so
    ``release_request`` cannot free the slot by name. The hash, not the HOT
    block id, is the identity: HOT ids are reused after the last reference
    returns the FP16 block to the pool.
    """
    if not isinstance(block_hash, (bytes, bytearray)) or isinstance(block_hash, str):
        raise TypeError("shared WARM block hash must be bytes")
    if len(block_hash) == 0:
        raise ValueError("shared WARM block hash must be non-empty")
    if not isinstance(cache_group_index, int) or isinstance(cache_group_index, bool):
        raise TypeError("cache_group_index must be an integer")
    if cache_group_index < 0:
        raise ValueError("cache_group_index must be non-negative")
    return (
        SHARED_WARM_OWNER_PREFIX + bytes(block_hash).hex(),
        cache_group_index,
        0,
    )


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
    # Set when this request row aliases a shared prefix slot. The allocator
    # owner is that key, not ``(request_id, group, logical)``.
    shared_owner_key: HKVWarmLogicalKey | None = None


@dataclass
class SharedWarmSlot:
    """One INT8 prefix slot and the sessions still reading it."""

    owner_key: HKVWarmLogicalKey
    warm_slot_id: int
    block_hash: bytes
    cache_group_index: int
    users: int


class HKVWarmSlotAllocator:
    """Deterministic transactional allocator for WARM KV-cache slots."""

    def __init__(self, capacity: int) -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool):
            raise TypeError("capacity must be an integer")
        if capacity <= 0:
            raise ValueError("capacity must be greater than zero")

        self.capacity = capacity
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
                f"cannot reserve {len(new_keys)} new WARM slots with "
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
        self.shared_warm: dict[tuple[int, bytes], SharedWarmSlot] = {}
        self._shared_warm_by_owner: dict[HKVWarmLogicalKey, SharedWarmSlot] = {}

    def migrate(
        self,
        request_id: str,
        changed_blocks: Sequence[Sequence[KVCacheBlockTransition]],
        request_block_table: Sequence[Sequence[int]],
    ) -> bool:
        """Populate logical WARM residency from validated HOT blocks.

        Returns True if new quantization work was enqueued, False if every
        requested block was already resident or only attached to an existing
        shared INT8 slot. A hashed prefix block allocates one synthetic owner
        key the first time it is seen. Later sessions record a residency row
        that points at that slot and do not quantize again.
        """
        if len(changed_blocks) != len(request_block_table):
            raise ValueError("transition and block-table groups must match")

        normalized: dict[HKVWarmLogicalKey, int] = {}
        block_hashes: dict[HKVWarmLogicalKey, bytes | None] = {}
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
                block_hash = self._validated_block_hash(block.block_hash)
                previous_source = normalized.get(key)
                if (
                    previous_source is not None
                    and previous_source != source_hot_block_id
                ):
                    raise ValueError(
                        f"logical key {key!r} has conflicting HOT sources"
                    )
                if key in block_hashes and block_hashes[key] != block_hash:
                    raise ValueError(
                        f"logical key {key!r} has conflicting block hashes"
                    )
                normalized[key] = source_hot_block_id
                block_hashes[key] = block_hash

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

        # ``None`` owner means a private block whose allocator key is the
        # request row. A shared row stores the synthetic owner key.
        rows: list[tuple[HKVWarmLogicalKey, int, HKVWarmLogicalKey | None]] = []
        reserve_hot: dict[HKVWarmLogicalKey, int] = {}
        new_shared_owners: set[HKVWarmLogicalKey] = set()
        for key, hot_block_id in normalized.items():
            if key in self.warm_residency:
                continue
            block_hash = block_hashes[key]
            if block_hash is None:
                reserve_hot[key] = hot_block_id
                rows.append((key, hot_block_id, None))
                continue
            owner = shared_warm_owner_key(key[1], block_hash)
            map_key = (key[1], block_hash)
            if map_key not in self.shared_warm and owner not in new_shared_owners:
                reserve_hot[owner] = hot_block_id
                new_shared_owners.add(owner)
            rows.append((key, hot_block_id, owner))
        if not rows:
            return False

        mappings: dict[HKVWarmLogicalKey, int] = {}
        quantized = False
        if reserve_hot:
            reservation = self.allocator.reserve_many(reserve_hot)
            mappings = dict(reservation.mappings)
            new_hot_block_ids = tuple(
                reserve_hot[key] for key in reservation.newly_allocated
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
                    quantized = True
            except Exception:
                self.allocator.rollback(reservation)
                raise
            self.allocator.commit(reservation)

        self._publish_warm_rows(rows, block_hashes, mappings, new_shared_owners)
        self.warm_residency_revision += 1
        return quantized

    def _publish_warm_rows(
        self,
        rows: Sequence[tuple[HKVWarmLogicalKey, int, HKVWarmLogicalKey | None]],
        block_hashes: dict[HKVWarmLogicalKey, bytes | None],
        mappings: dict[HKVWarmLogicalKey, int],
        new_shared_owners: set[HKVWarmLogicalKey],
    ) -> None:
        """Record per-request residency after the reservation has committed."""
        counted_owners: set[HKVWarmLogicalKey] = set()
        for request_key, hot_block_id, owner in rows:
            if owner is None:
                self.warm_residency[request_key] = HKVWarmResidency(
                    warm_slot_id=mappings[request_key],
                    temporary_shadow_hot_block_id=hot_block_id,
                )
                continue
            block_hash = block_hashes[request_key]
            assert block_hash is not None
            map_key = (request_key[1], block_hash)
            shared = self.shared_warm.get(map_key)
            if shared is None:
                shared = SharedWarmSlot(
                    owner_key=owner,
                    warm_slot_id=mappings[owner],
                    block_hash=block_hash,
                    cache_group_index=request_key[1],
                    users=0,
                )
                self.shared_warm[map_key] = shared
                self._shared_warm_by_owner[owner] = shared
            if owner not in counted_owners:
                shared.users += 1
                counted_owners.add(owner)
            self.warm_residency[request_key] = HKVWarmResidency(
                warm_slot_id=shared.warm_slot_id,
                temporary_shadow_hot_block_id=hot_block_id,
                shared_owner_key=owner,
            )
        # ``new_shared_owners`` is accepted so a failed publish cannot leave
        # an allocated owner without a user count. Every new owner is in
        # ``rows`` and is counted above.
        missing = new_shared_owners - counted_owners
        if missing:
            raise HKVWarmOwnershipError(
                f"shared WARM owners were reserved but not published: {missing!r}"
            )

    def release_request(self, request_id: str) -> tuple[int, ...]:
        """Invalidate and release WARM mappings owned by a request.

        Private slots are freed immediately. A shared prefix slot is freed
        only when this request is the last one still reading it.
        """
        request_entries = [
            (key, entry)
            for key, entry in self.warm_residency.items()
            if key[0] == request_id
        ]
        if not request_entries:
            return ()
        released_slots = list(
            self.allocator.release_keys(key for key, _ in request_entries)
        )
        seen_owners: set[HKVWarmLogicalKey] = set()
        for _, entry in request_entries:
            owner = entry.shared_owner_key
            if owner is None or owner in seen_owners:
                continue
            seen_owners.add(owner)
            slot = self._drop_shared_user(owner)
            if slot is not None:
                released_slots.append(slot)
        for key, _ in request_entries:
            del self.warm_residency[key]
        self.warm_residency_revision += 1
        return tuple(released_slots)

    def _drop_shared_user(self, owner_key: HKVWarmLogicalKey) -> int | None:
        entry = self._shared_warm_by_owner.get(owner_key)
        if entry is None:
            raise HKVWarmOwnershipError(
                f"shared WARM owner {owner_key!r} is not registered"
            )
        if entry.users <= 0:
            raise HKVWarmOwnershipError(
                f"shared WARM owner {owner_key!r} has no users"
            )
        entry.users -= 1
        if entry.users > 0:
            return None
        del self._shared_warm_by_owner[owner_key]
        del self.shared_warm[(entry.cache_group_index, entry.block_hash)]
        released = self.allocator.release_key(owner_key)
        return released

    @staticmethod
    def _validated_block_hash(block_hash: bytes | None) -> bytes | None:
        if block_hash is None:
            return None
        if not isinstance(block_hash, (bytes, bytearray)):
            raise TypeError("shared WARM block hash must be bytes")
        if len(block_hash) == 0:
            raise ValueError("shared WARM block hash must be non-empty")
        return bytes(block_hash)
