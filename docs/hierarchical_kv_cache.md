# Hierarchical KV Cache Implementation Guide

This document describes the pressure-aware hierarchical KV cache in this tree.
Active, new, incomplete, and shared blocks stay in the FP16 GPU **HOT** pool.
Complete private blocks of inactive resumable sessions can move to a separate
INT8 GPU **WARM** pool, with one FP32 scale per token per head. Demotion is
driven by HOT utilization. The Bailian replay in
`experiments/scripts/run_qwen_bailian_replay.py` uses that pressure path and
leaves the older idle-time thresholds unset.

A CPU **COLD** tier is on by default on this branch. Unset
`HKV_COLD_POOL_BLOCKS` uses 1024 host slots and copies idle INT8 slots to
pinned host memory when the GPU WARM pool is full, then copies them back into
a free WARM slot before the next turn. Set `HKV_COLD_POOL_BLOCKS=0` to disable
COLD. The idle-time classifier still does not schedule `WARM → COLD`.

## Storage

| Tier | What it holds | Where it lives | Status |
| :--- | :--- | :--- | :--- |
| **HOT** | FP16 blocks for running requests, newly allocated tokens, incomplete tail blocks, shared blocks (`ref_cnt > 1`), and the reserved null block | Standard vLLM GPU block pool | Implemented. Physical HOT/WARM mode requires `hot_kv_dtype == torch.float16`. |
| **WARM** | INT8 copies of complete private blocks from inactive resumable sessions, plus inline per-token per-head FP32 scales | Dedicated GPU pool of `HKV_WARM_POOL_BLOCKS` slots. Allocated on the first demotion and kept for the rest of the run. | Implemented. The replay default is INT8. `--warm-dtype int4` / `HKV_WARM_DTYPE` selects packed INT4 with the same FP32 scale. |
| **COLD** | The same INT8 slot bytes as WARM, including the inline FP32 scales | Pinned host pool of `HKV_COLD_POOL_BLOCKS` slots, allocated on the first spill | On by default on this branch (`1024` when unset). Set `0` to disable. Spill runs only after the GPU WARM pool reports zero free slots. Restore runs before attention on the next turn. |

What stays HOT inside a demoted session:

- The incomplete tail: `plan_request_kv_state()` keeps logical indexes at or past `num_computed_tokens // block_size`.
- Shared prefix-cache blocks (`ref_cnt > 1`) and unreferenced blocks (`ref_cnt == 0`).
- The null block. After a successful commit, a demoted logical slot is replaced by `null_block`. Attention finds the INT8 copy through the WARM slot table, not through that placeholder.

Request-level `request.kv_cache_state` is not the same thing as block residency.
A successful demotion sets the request to `WARM`. On the next streaming turn,
`_update_request_as_session()` sets it back to `HOT` and does not copy history
back to FP16. Historical blocks stay in `HKVWarmMigrationManager.warm_residency`.
A session that was spilled stays `COLD` across that update. `schedule()` emits
`COLD → WARM` and does not run its tokens until the worker has copied the
pinned slots back into `warm_residency`. The request is then marked `HOT`
again so later complete blocks can be demoted. History stays INT8.
New prompt and generated tokens allocate HOT blocks. A later pressure pass can
demote only the new complete private HOT blocks.

## Architecture

```text
schedule()
    |
    v
_classify_idle_kv_sessions()
    |
    |  kv_cache_demotion_start_utilization is set
    v
_demote_kv_sessions_under_pressure()
    usable HOT = num_gpu_blocks - 1
    used / usable >= start
    oldest-activity WAITING_FOR_STREAMING_REQ sessions
    plan until projected used / usable <= stop
    |
    v
_plan_kv_state_transition()
    KVCacheManager.plan_request_kv_state()
    pending KVCacheStateTransition
    |
    v
SchedulerOutput.kv_cache_state_transitions
    |
    v
GPU worker: allocate WARM pool on first HOT->WARM
    HKVWarmMigrationManager.migrate()
    quantize FP16 blocks to INT8 + FP32 scales
    CUDA stream fence, then SUCCESS
    |
    v
Scheduler._validate_kv_cache_transition_results()
    KVCacheManager.commit_request_kv_transition()
    logical slot -> null_block, HOT block returned to BlockPool
    |
    |  next turn
    v
request.kv_cache_state = HOT
history remains WARM
Triton attention reads INT8 history and FP16 new blocks
```

`schedule()` calls `_classify_idle_kv_sessions()` at the start of the step,
before it admits running or waiting work. When
`kv_cache_demotion_start_utilization` is set, that method returns
`_demote_kv_sessions_under_pressure()` and does not read idle time.

### Pressure policy

Utilization uses the usable HOT pool. The null block is excluded:

```text
usable = block_pool.num_gpu_blocks - 1
used   = usable - block_pool.get_num_free_blocks()
u      = used / usable
```

Demotion starts when `u >= kv_cache_demotion_start_utilization`. Below that
bound, `_demote_kv_sessions_under_pressure()` returns no transitions, so idle
sessions stay HOT while capacity is sufficient.

In-flight `HOT → WARM` transitions are counted once, as blocks that will be
freed when their ACK commits:

```text
projected_used = used - blocks already in _pending_kv_transitions
```

Planning stops when `projected_used / usable <= kv_cache_demotion_stop_utilization`.
`SchedulerConfig.__post_init__` requires `0 <= stop < start <= 1`, and requires
the start and stop values to be set together or both omitted. The gap between
them is the hysteresis band: a step that has already crossed `start` does not
keep demoting down to zero.

Eligible sessions, in order:

1. `request.resumable`
2. `request.status` is `RequestStatus.WAITING_FOR_STREAMING_REQ`
3. `request.kv_cache_state` is `KVBlockState.HOT`
4. `request_id` is not already in `_pending_kv_transitions`

Running requests are not candidates. A session already marked `WARM` is not
selected again until a later turn sets its request state back to `HOT`.
Finished requests are released, not demoted.

The sort key is `(last_activity_time, arrival_time, request_id)`, so the
oldest activity is planned first. Each selected session is passed to
`_plan_kv_state_transition(request, KVBlockState.WARM)`. A session with no
eligible blocks produces no transition. After each planned session, its block
count is added to `projected_released_blocks`, and the loop stops at the stop
utilization.

### WARM capacity backoff

A `RETRYABLE_CAPACITY` ACK on a pressure `HOT → WARM` transition does not free
HOT blocks. The scheduler clears that pending transition and backs off new
demotions. The cooldown starts at
`_KV_DEMOTION_CAPACITY_INITIAL_COOLDOWN_STEPS` (1) and doubles up to
`_KV_DEMOTION_CAPACITY_MAX_COOLDOWN_STEPS` (16) schedule steps. While the
cooldown is positive, `_demote_kv_sessions_under_pressure()` decrements it and
returns `[]`. The cooldown does not disable ordinary preemption.

After the cooldown, the next planning step emits one probe session and stores
its `transition_id` in `_kv_demotion_capacity_probe_transition_id`. Further
demotion waits until that probe is acknowledged.

- `SUCCESS` on the probe clears the failure count, the cooldown, and the probe id.
- Another `RETRYABLE_CAPACITY` doubles the cooldown again (capped at 16) and arms the next one-session probe.
- `STALE_VALIDATION` on the probe does not increment the capacity-failure count. The probe flag stays set so the next step can plan one new session.

A failed transition is dropped. A later `schedule()` may emit a new plan with a new `transition_id`.

### End-to-end HOT → WARM lifecycle

1. **Select.** `_demote_kv_sessions_under_pressure()` chooses eligible waiting sessions, oldest activity first, until the projected HOT utilization is at or below the stop bound (or until the single capacity probe is planned).
2. **Plan.** `KVCacheManager.plan_request_kv_state()` is read-only. For each cache group it skips null blocks, `ref_cnt == 0`, `ref_cnt > 1`, incomplete tail blocks, and blocks whose `hierarchy_state` is already the target. Each kept block becomes a `KVCacheBlockTransition(logical_block_index, source_hot_block_id)`.
3. **Record.** `_plan_kv_state_transition()` assigns `_next_kv_transition_id`, stores the `KVCacheStateTransition` in `_pending_kv_transitions`, and returns it. Empty plans are not recorded. The step attaches the list to `SchedulerOutput.kv_cache_state_transitions`. The first such step also calls `_request_on_demand_warm_pool()`, which only logs that the worker should allocate the pool. The scheduler does not allocate GPU memory.
4. **Execute.** `gpu_worker._handle_kv_cache_state_transitions()` checks the command shape, then `GPUModelRunner.handle_kv_cache_state_transitions()` accepts only `HOT → WARM` in a single KV-cache group. The first such command calls `allocate_hkv_warm_pool()`, which allocates the INT8 tensors, the int32 hot-to-warm maps, the slot table (filled with `-1`), and the `HKVWarmMigrationManager`. Later calls are no-ops. The runner checks that the request is still in `req_states` and that each source block id matches the worker block table.
5. **Quantize.** `HKVWarmMigrationManager.migrate()` reserves every new logical key with `HKVWarmSlotAllocator.reserve_many()` or reserves none. Keys are `(request_id, cache_group_index, logical_block_index)`. The allocator pops the lowest free slot from a heap. `quantize_hkv_blocks_to_warm()` then runs `triton_reshape_and_cache_flash_per_token_head_quant`, writing INT8 K/V and FP32 scales into the reserved slots. `commit()` closes the reservation and `warm_residency` records `HKVWarmResidency(warm_slot_id, temporary_shadow_hot_block_id)`. `warm_residency_revision` increments. A quantization error calls `rollback()` and releases only the slots that reservation created. If every requested key is already resident, `migrate()` returns false and does not launch a kernel.
6. **Fence and ACK.** Results are stored in index order. If any transition enqueued new quantization, the runner synchronizes `torch.cuda.current_stream(device)` before it emits `SUCCESS`. An idempotent already-resident transition can ACK `SUCCESS` without that fence. `HKVWarmCapacityError` becomes `RETRYABLE_CAPACITY`. `HKVWarmStaleValidationError`, including a missing request, becomes `STALE_VALIDATION`. Results travel on `ModelRunnerOutput.kv_cache_transition_results`.
7. **Commit.** `Scheduler._validate_kv_cache_transition_results()` requires the same count, order, `transition_id`, and signature as the pending commands. Signature fields are the id, request id, previous state, new state, and the `(group, logical_index, source_hot_block_id)` triples. On `SUCCESS`, `commit_request_kv_transition()` checks the group, logical index, source block id, and `ref_cnt == 1`, replaces the logical entry with `null_block`, and returns the FP16 block to `BlockPool.free_blocks()`. The request's `kv_cache_state` becomes `WARM`. On `RETRYABLE_CAPACITY` or `STALE_VALIDATION` the pending record is dropped and the previous request state stays authoritative, so the HOT copy is kept. Between the worker residency commit and this scheduler commit, the INT8 copy and the FP16 source both exist.
8. **Resume.** A later streaming update is applied by `_update_request_as_session()` only after any pending transition for that request has been acknowledged. The method marks activity, sets `kv_cache_state` back to `HOT`, and leaves WARM residency in place. New tokens allocate HOT blocks.
9. **Read.** `GPUModelRunner.prepare_attn()` rebuilds `hkv_warm_slot_table` when the active request ids, `warm_residency_revision`, or padded batch size change. The padded rows are filled with `-1`, then current residency is written. With `HKV_DEBUG_MIXED_READ` enabled, `triton_attn.py` passes the WARM K/V tensors, scales, and slot table into `unified_attention()`. The kernel treats `warm_slot_table[req, logical_block] >= 0` as a WARM tile and loads INT8 plus scales; other tiles load FP16 through the ordinary block table. K scales are fused into the `Q · K` scores. V scales are fused into the softmax probabilities. `USE_HKV_MIXED_READ` and `USE_TD` cannot be combined.
10. **Release.** Finish and abort free any remaining HOT blocks in the scheduler and, on the worker, `finish_requests()` calls `release_request()`, which is a no-op for an unknown request. `GPUModelRunner.shutdown()` unbinds the layer attributes and clears the HOT caches, WARM caches, maps, slot table, and migration manager.

While a transition is pending:

- `_try_promote_blocked_waiting_request()` returns false, so the session stays in `WAITING_FOR_STREAMING_REQ`. Tokens that arrive in the meantime sit on `streaming_queue` and are applied after the ACK. A `None` queue entry finishes the request as `FINISHED_ABORTED`.
- `finish_requests()` records the finish status in `_pending_finish_requests` and runs it after the ACK.
- `_update_request_as_session()` raises if it is called directly while the transition is pending.
- `_preempt_request()` raises if a running request still has a pending transition. Pressure demotion does not target running requests.

If a waiting request cannot allocate HOT blocks, `_evict_idle_sessions_for_admission()` can abort the oldest `WAITING_FOR_STREAMING_REQ` sessions, up to `kv_cache_idle_session_eviction_batch` (default 8, `0` disables it). It waits while any `HOT → WARM` transition is in flight, and it does not preempt running requests. A session whose HOT blocks were already replaced by null placeholders can still be aborted so the worker releases its WARM slots. This is admission eviction, separate from demotion. The Bailian harness does not override the batch size.

### Historical idle-time path

The idle-time policy is still compiled in and is not the path used by the Bailian experiments.

`_classify_idle_kv_sessions()` uses it only when `kv_cache_demotion_start_utilization` is `None` and both `kv_cache_hot_idle_threshold_seconds` (`T_hot`) and `kv_cache_cold_idle_threshold_seconds` (`T_cold`) are set. It then calls `classify_request_kv_state()`:

- idle time `< T_hot` → `HOT`
- `T_hot <=` idle time `< T_cold` → `WARM`
- idle time `>= T_cold` → `COLD`

`COLD` is clamped on the idle-time path. A direct `HOT → COLD` classification is scheduled as `HOT → WARM`. A session already in `WARM` is not scheduled onward to `COLD` by that classifier. Pressure demotion is different: when `HKV_COLD_POOL_BLOCKS > 0` and a `HOT → WARM` move fails because zero WARM slots remain, the next step spills the oldest idle WARM sessions with `WARM → COLD`. If either the utilization pair or the idle pair is unset, and the other pair is also unset, the method returns `[]`.

`build_engine_args_kwargs()` in the Bailian replay sets both idle thresholds to `None`. In `mixed` mode it passes `--demotion-start-utilization` and `--demotion-stop-utilization` through as `kv_cache_demotion_start_utilization` and `kv_cache_demotion_stop_utilization`. All-HOT and uniform-INT8 modes pass `None` for both utilization bounds, so the scheduler does not demote.

`gpu_worker._handle_kv_cache_state_transitions()` accepts `HOT → WARM`, `WARM → COLD`, `COLD → WARM`, and `HOT → COLD`. The model runner executes the first three when the cold pool is enabled. `HOT → COLD` is still rejected. `WARM → COLD` copies the INT8 slot to pinned memory and then frees the GPU slot. `COLD → WARM` copies it back. Neither path reads HOT or writes FP16.

## Main components

### Scheduler (`external/vllm/vllm/v1/core/sched/scheduler.py`)

`schedule()` asks `_classify_idle_kv_sessions()` for this step's transitions. With utilization bounds set, that call is `_demote_kv_sessions_under_pressure()`. `_plan_kv_state_transition()` is the shared recorder for both the pressure path and the leftover idle-time path. `_validate_kv_cache_transition_results()` commits `SUCCESS` through `KVCacheManager.commit_request_kv_transition()`, applies the capacity backoff, and then runs a deferred finish or a queued streaming update.

### KV cache manager (`external/vllm/vllm/v1/core/kv_cache_manager.py`)

`plan_request_kv_state()` selects complete private blocks and does not mutate the block table. `commit_request_kv_transition()` revalidates those blocks and, for a `WARM` target, swaps in `null_block` and frees the FP16 blocks. If prefix caching is on and the block has a hash, the commit evicts that hash before the swap. The Bailian harness sets `enable_prefix_caching=False`, so replay blocks are private. The planner still refuses `ref_cnt != 1` when caching is left on.

### GPU worker and model runner

`external/vllm/vllm/v1/worker/gpu_worker.py` validates transition objects and, when `HKV_ENABLE_MULTI_BLOCK_WARM_MIGRATION=1` and the V2 runner is in use, forwards them to the model runner.

`external/vllm/vllm/v1/worker/gpu/model_runner.py` owns `hkv_hot_kv_caches`, and, after the first demotion, `hkv_warm_kv_caches`, `hkv_hot_to_warm_maps`, `hkv_warm_slot_table`, and `hkv_warm_migration_manager`. Startup with `HKV_ENABLE_PHYSICAL_TIERS=1` calls `prepare_deferred_hkv_warm_pool()`, which validates the configuration and leaves the pool unallocated. `handle_kv_cache_state_transitions()` allocates that pool, calls `migrate()`, fences new work, and preserves result order. `prepare_attn()` fills the slot table. `finish_requests()` releases WARM slots for finished and preempted request ids.

The hot-to-warm maps are still allocated and bound on attention layers (`layer._hkv_hot_to_warm_map`). `migrate()` does not pass them into `quantize_hkv_blocks_to_warm()`, so the migration path does not update them. Mixed attention reads `hkv_warm_slot_table`. The replay memory budget still counts the maps.

### WARM migration (`external/vllm/vllm/v1/worker/gpu/hkv_migration.py`)

`HKVWarmSlotAllocator` tracks slots `[0, capacity)` in a min-heap and in `_key_to_slot` / `_slot_to_key`. `reserve_many`, `commit`, and `rollback` are the transaction. `HKVWarmMigrationManager` stores logical residency and `temporary_shadow_hot_block_id`, which a repeat migration checks against the planned source id. The manager constructor does not take the hot-to-warm maps.

### Quantization (`external/vllm/vllm/v1/worker/gpu/attn_utils.py`)

`validate_hkv_physical_configuration()` collects every physical-tier violation and raises one `ValueError`. It requires the V2 runner, mixed reads, multi-block migration, the Triton backend, FP16 HOT, `TP = PP = DP = 1`, one KV-cache group, `blocks_per_kv_block == [1]`, and a positive `HKV_WARM_POOL_BLOCKS`. `initialize_hkv_warm_kv_caches()` allocates `torch.int8` tensors whose head dimension is padded by 4 bytes for the inline FP32 scale (`int8_per_token_head`). `_get_hkv_per_token_head_scale_views()` builds the K and V scale views. `quantize_hkv_blocks_to_warm()` gathers the source HOT blocks and launches the Triton per-token-head kernel. `hot_to_warm_maps` is an optional argument and defaults to `None`.

### Mixed attention

`external/vllm/vllm/v1/attention/backends/triton_attn.py` forwards WARM K/V, scales, and the slot table when `HKV_DEBUG_MIXED_READ` is on and both tensors exist. `external/vllm/vllm/v1/attention/ops/triton_unified_attention.py` loads a WARM tile when the slot is `>= 0` and an FP16 tile otherwise, and fuses the FP32 scales in the kernel. INT8 values are cast to the query dtype before the scale is applied.

## File-by-file reference

### `external/vllm/vllm/config/scheduler.py`

`SchedulerConfig` holds both policies.

- `kv_cache_demotion_start_utilization` and `kv_cache_demotion_stop_utilization`: pressure bounds. Both set or both omitted, with `0 <= stop < start <= 1`.
- `kv_cache_hot_idle_threshold_seconds` and `kv_cache_cold_idle_threshold_seconds`: historical idle-time bounds. Both set or both omitted, finite, non-negative, and `T_cold > T_hot`.
- `kv_cache_idle_session_eviction_batch`: admission-eviction cap, default 8.

When either the idle pair or the demotion pair is set, `__post_init__` requires:

- `VLLM_USE_V2_MODEL_RUNNER=1`
- `HKV_ENABLE_PHYSICAL_TIERS=1`
- `HKV_ENABLE_MULTI_BLOCK_WARM_MIGRATION=1`
- `HKV_DEBUG_MIXED_READ=1`
- `HKV_WARM_POOL_BLOCKS` greater than zero

Those environment checks fail on the first missing flag. `HKV_WARM_POOL_BLOCKS` is the on-demand maximum. The worker does not reserve the pool until the first demotion. Physical-tier allocation reports every incompatible setting together in `validate_hkv_physical_configuration()`.

### `external/vllm/vllm/engine/arg_utils.py`

`EngineArgs` and the scheduler CLI group expose:

- `--kv-cache-demotion-start-utilization`
- `--kv-cache-demotion-stop-utilization`
- `--kv-cache-hot-idle-threshold-seconds`
- `--kv-cache-cold-idle-threshold-seconds`
- `--kv-cache-idle-session-eviction-batch`

`create_scheduler_config()` forwards them onto `SchedulerConfig`.

### `external/vllm/vllm/v1/request.py`

Each request starts at `kv_cache_state = HOT` and `last_activity_time = arrival_time`. `mark_activity()` updates the timestamp. `get_idle_time()` is `max(0, now - last_activity_time)`. The pressure sort reads `last_activity_time`. `get_idle_time()` is used by the historical classifier, not by `_demote_kv_sessions_under_pressure()`.

### `external/vllm/vllm/v1/kv_cache_state.py`

Shared transition types:

- `KVBlockState`: `HOT`, `WARM`, `COLD`. `COLD` is the pinned host copy of an INT8 WARM slot when `HKV_COLD_POOL_BLOCKS > 0`.
- `KVCacheTransitionStatus`: `SUCCESS`, `RETRYABLE_CAPACITY`, `STALE_VALIDATION`, `FATAL`.
- `KVCacheBlockTransition`: `logical_block_index`, `source_hot_block_id`.
- `KVCacheStateTransition`: scheduler-to-worker command (`transition_id`, `request_id`, `previous_state`, `new_state`, `changed_blocks`).
- `KVCacheTransitionResult`: worker-to-scheduler ACK. `changed_blocks` on the result are flat `(group, logical_index, source_hot_block_id)` triples from `normalize_transition_blocks()`.
- `classify_request_kv_state()`: the historical `T_hot` / `T_cold` classifier. The pressure path does not call it.

### `external/vllm/vllm/v1/core/sched/scheduler.py`

Pressure and lifecycle state:

- `_next_kv_transition_id`, `_pending_kv_transitions`, `_pending_finish_requests`
- `_kv_demotion_capacity_failure_count`, `_kv_demotion_capacity_cooldown_steps_remaining`, `_kv_demotion_capacity_probe_required`, `_kv_demotion_capacity_probe_transition_id`
- `_hkv_on_demand_warm_pool_requested`

Methods:

- `_classify_idle_kv_sessions()`: dispatches to the pressure method when the start utilization is set; otherwise runs the idle-time classifier or returns `[]`.
- `_demote_kv_sessions_under_pressure()`: utilization gate, pending-release projection, oldest-activity selection, stop bound, and the one-session probe.
- `_request_on_demand_warm_pool()`: one log line the first time a demotion is planned.
- `_plan_kv_state_transition()`: calls `plan_request_kv_state()` and records the pending command.
- `_validate_kv_cache_transition_results()`: signature check, commit or drop, capacity backoff, deferred finish, queued streaming update.
- `_update_request_as_session()`: refuses a resume while a transition is pending; on a real resume, sets `kv_cache_state` back to `HOT` without moving WARM blocks.
- `_try_promote_blocked_waiting_request()`: returns false while the request is in `_pending_kv_transitions`.
- `finish_requests()`: defers a finish or abort that arrives during a pending transition.
- `_preempt_request()`: raises while a transition is pending.
- `_evict_idle_sessions_for_admission()`: aborts oldest idle sessions when a waiting request cannot get HOT blocks.

### `external/vllm/vllm/v1/core/kv_cache_manager.py`

`plan_request_kv_state()` and `commit_request_kv_transition()` implement the block rules above. `apply_request_kv_state()` plans and then writes `hierarchy_state` on the existing HOT blocks. The worker migration path uses plan plus commit, and the commit replaces demoted slots with `null_block` instead of leaving a WARM-tagged HOT block in the pool.

### `external/vllm/vllm/v1/core/single_type_kv_cache_manager.py`

This manager does not read `HKV_HOT_WINDOW_BLOCKS` or `HKV_WARM_WINDOW_BLOCKS`. Window demotion is not part of the current scheduler.

### `external/vllm/vllm/v1/core/block_pool.py`

`free_blocks()` skips `block.is_null`, so the placeholder written by a WARM commit is not decremented or pushed onto the free queue. Reused physical blocks go through `KVCacheBlock.reset_hierarchy_state()`, which sets `hierarchy_state` back to `HOT`.

### `external/vllm/vllm/v1/core/kv_cache_utils.py`

`KVCacheBlock.hierarchy_state` starts at `HOT`. `reset_hierarchy_state()` restores `HOT` when a physical block is reused.

### `external/vllm/vllm/v1/core/sched/output.py` and `external/vllm/vllm/v1/outputs.py`

`SchedulerOutput.kv_cache_state_transitions` carries the planned commands. `ModelRunnerOutput.kv_cache_transition_results` carries the worker ACKs.

### `external/vllm/vllm/v1/worker/gpu_worker.py`

`_handle_kv_cache_state_transitions()` checks non-negative block indexes and source ids. The accepted state pairs at this layer are `HOT → WARM`, `WARM → COLD`, and `HOT → COLD`. With multi-block migration enabled, the method forwards the list to the V2 model runner, which executes only `HOT → WARM`.

### `external/vllm/vllm/v1/worker/gpu/model_runner.py`

See the component section. `handle_kv_cache_state_transitions()` is limited to one rank (`TP = PP = DP = 1`), one KV-cache group, and `blocks_per_kv_block == [1]`.

### `external/vllm/vllm/v1/worker/gpu/hkv_migration.py`

See the component section. `release_request()` drops every residency entry for that request id and returns the slots to the heap.

### `external/vllm/vllm/v1/worker/gpu/attn_utils.py`

See the component section. `allocate_hkv_warm_pool()` is the on-demand allocator used by the model runner. `prepare_deferred_hkv_warm_pool()` is the startup check.

### `external/vllm/vllm/v1/attention/backends/triton_attn.py` and `external/vllm/vllm/v1/attention/ops/triton_unified_attention.py`

See the mixed-attention section. The kernel's `USE_HKV_MIXED_READ` path is gated from `HKV_DEBUG_MIXED_READ` in the Triton backend.

## Bailian replay

`experiments/scripts/run_qwen_bailian_replay.py` is the harness for the pressure policy. `apply_hkv_environment()` runs before the engine starts. For `kv_mode=mixed` it sets:

| Variable | Mixed value |
| :--- | :--- |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` |
| `VLLM_DISABLE_REQUEST_ID_RANDOMIZATION` | `1` |
| `HKV_ENABLE_PHYSICAL_TIERS` | `1` |
| `HKV_ENABLE_MULTI_BLOCK_WARM_MIGRATION` | `1` |
| `HKV_DEBUG_MIXED_READ` | `1` |
| `HKV_WARM_POOL_BLOCKS` | `--warm-pool-blocks` (required, positive) |
| `HKV_WARM_DTYPE` | `--warm-dtype` (`int8` by default, or `int4`) |
| `HKV_DEBUG_DEMOTE_ONE_BLOCK` | `0` |
| `HKV_DEBUG_RESUME_PROGRESS` | `0` |
| `HKV_UNIFORM_INT8_BASELINE` | `0` |
| `HKV_TOTAL_KV_BUDGET_BYTES` | set to `--total-kv-budget-bytes` when that flag is present; otherwise removed |

`build_engine_args_kwargs()` passes `kv_cache_hot_idle_threshold_seconds=None` and `kv_cache_cold_idle_threshold_seconds=None`. In mixed mode the demotion bounds are the CLI values `--demotion-start-utilization` and `--demotion-stop-utilization`, which must satisfy `0 <= stop < start <= 1`. Other engine settings fixed by the harness are `dtype=float16`, `attention_backend=TRITON_ATTN`, `enforce_eager=True`, `block_size=16`, and `enable_prefix_caching=False`.

All-HOT and uniform-INT8 runs set the physical-tier, migration, and mixed-read flags to `0`, set `HKV_WARM_POOL_BLOCKS` to `0`, and pass `None` for both utilization bounds. Uniform INT8 sets `HKV_UNIFORM_INT8_BASELINE=1` and `kv_cache_dtype=int8_per_token_head`. That mode is a single quantized cache, not the HOT/WARM hierarchy.

`experiments/scripts/qwen_bailian_trace.py` parses the trace into `BailianRecord` and `ReplayTurn` and rebuilds token ids from recorded block hashes. It does not configure the cache tiers.

`experiments/results/qwen_bailian_replay/qwen_traceA_v0_all_hot.json` and `qwen_traceA_v0_mixed.json` are an older result schema. They do not record demotion utilizations, so they are not a record of this pressure policy.

Notebooks under `experiments/notebooks/` (`00_original_vllm_performance_baseline.ipynb`, `01_inspect_qwen_kv_cache.ipynb`, `02_longbench_qasper_baseline.ipynb`, `03_math500_fp16_int8_analysis.ipynb`, `bailian_capacity_sessions.ipynb`, `final_evaluation.ipynb`) are analysis aids. The scheduler behavior above is defined by the Python listed in this document.

## Tests

- `external/vllm/tests/v1/streaming_input/test_scheduler_streaming.py` covers the start bound, the stop bound, oldest-activity order, tie-breaking, pending-release projection, skipping sessions that are already `WARM` or in flight, capacity cooldown, and the idle-time branch that remains when the utilization bounds are unset (`test_unset_pressure_thresholds_preserve_time_based_demotion`).
- `external/vllm/tests/v1/worker/test_gpu_worker_kv_state.py` covers worker ACKs, a new `transition_id` after a dropped failure, and a second demotion that migrates only new HOT blocks.
- `external/vllm/tests/v1/core/test_kv_cache_hierarchy.py`, `external/vllm/tests/v1/worker/test_hkv_migration.py`, `external/vllm/tests/v1/test_kv_cache_state.py`, and `external/vllm/tests/test_config.py` cover planning, the slot allocator, transition types, and the utilization and environment checks.
- `experiments/tests/test_run_qwen_bailian_replay.py` checks that mixed engine kwargs carry the demotion bounds and that the idle thresholds stay `None`.

## Limitations

1. COLD runs when `HKV_COLD_POOL_BLOCKS` is greater than zero. On this branch the unset default is 1024; set the variable to `0` to disable the tier. The idle-time classifier still does not emit `WARM → COLD`. Spill happens only after the GPU WARM pool reports that it has no free slots, and a full host pool falls back to aborting idle WARM sessions. There is no prefetch and no FP16 restore.
2. The idle-time scheduler branch remains for callers that set `T_hot` and `T_cold` and leave the utilization bounds unset. The Bailian mixed runs do not take that branch.
3. Shared blocks (`ref_cnt > 1`) and incomplete tail blocks stay HOT.
4. One worker only: `TP = PP = DP = 1`, one KV-cache group, `blocks_per_kv_block == 1`, Triton attention, FP16 HOT, V2 model runner.
5. The WARM pool is a fixed on-demand allocation of `HKV_WARM_POOL_BLOCKS`. It is not resized after the first demotion.
6. New quantization runs on the current CUDA stream and is synchronized before `SUCCESS`. There is no overlap of migration with the next compute step.
7. Mixed reads reject the Triton tensor-descriptor KV load path (`USE_TD`).
8. `hkv_hot_to_warm_maps` are allocated and included in the replay's persistent-byte accounting. The migration manager and the mixed kernel use the logical slot table.
