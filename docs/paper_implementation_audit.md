# Paper vs implementation audit

The LaTeX source is not in the repository. This audit is against the pasted paper, traced through the current vLLM/HKV code and `experiments/scripts/run_qwen_bailian_replay.py`.

**Legend**

1. Confirmed by the implementation
2. Partially correct or missing an important qualification
3. Incorrect
4. Not verifiable from the repository
5. Describes future work rather than the current prototype

---

## Introduction / Motivation

| Paper section | Current claim | Classification | Evidence: file and symbol | Required correction | Suggested replacement wording |
|---|---|---|---|---|---|
| Intro | Active/new tokens use FP16 HOT; complete private blocks of inactive resumable sessions may go to INT8 WARM | 1 | `Scheduler._demote_kv_sessions_under_pressure`; `KVCacheManager.plan_request_kv_state`; `initialize_hkv_warm_kv_caches` | None | — |
| Intro | Demotion starts only when HOT utilization reaches a start threshold; LRU until projected utilization ≤ stop | 1 | `_demote_kv_sessions_under_pressure` (`used/usable < start` → skip; stop when `projected_used/usable <= stop`) | State that start is inclusive (`u ≥ T_start`) and that `N_HOT` excludes the null block | “Demotion starts when usable HOT utilization is at least `T_start` (`num_gpu_blocks − 1`). Sessions are planned in LRU order until projected utilization is ≤ `T_stop`.” |
| Intro / Motivation | Memory pressure is the demotion trigger; recency is the selection policy | 2 | Pressure path: `_demote_kv_sessions_under_pressure`. Idle path still exists: `_classify_idle_kv_sessions` + `classify_request_kv_state` when utilization thresholds are unset (`test_unset_pressure_thresholds_preserve_time_based_demotion`) | Say the evaluated system uses pressure only; idle-time demotion remains in the codebase | “This evaluation uses pressure-driven demotion. An unused idle-time classifier (`T_hot`/`T_cold`) remains in the scheduler and is disabled in the replay harness.” |
| Intro | Original HOT blocks reclaimed only after worker confirms quantization and WARM placement | 1 | `GPUModelRunner.handle_kv_cache_state_transitions` (CUDA stream `synchronize` then `SUCCESS`); `Scheduler._validate_kv_cache_transition_results` → `commit_request_kv_transition` | Note dual-copy window: WARM is committed on the worker before the scheduler frees HOT | “The worker writes WARM, fences the CUDA stream, and ACKs `SUCCESS`. The scheduler then records logical residency and frees HOT. Both copies exist between those two commits.” |
| Intro / Mixed resumption | On resume, history stays WARM; new prompt/generated tokens go to HOT; mixed Triton attention | 1 | `_update_request_as_session` (does not restore WARM); `prepare_attn`; `triton_unified_attention` `USE_HKV_MIXED_READ` | Qualify request-level state: `session.kv_cache_state` is set back to `HOT` even though historical blocks stay WARM | “Physical history remains in WARM. The request’s logical `kv_cache_state` is reset to HOT so later completed HOT blocks can be demoted again.” |
| Motivation | Idle sessions stay HOT while capacity is sufficient | 1 | `_demote_kv_sessions_under_pressure` returns `[]` while `u < T_start` | None | — |

---

## Background (attention / paging / quantization)

| Paper section | Current claim | Classification | Evidence: file and symbol | Required correction | Suggested replacement wording |
|---|---|---|---|---|---|
| KV cache formula | `M_KV = 2 L T H_KV D b` | 1 | Standard; matches `hot_bytes_per_block()` with `T=B=16` | None for background | — |
| Paging | Complete private logical blocks can migrate independently; shared/incomplete stay HOT | 1 | `plan_request_kv_state` skips `is_null`, `ref_cnt==0`, `ref_cnt>1`, incomplete tail | None | — |
| Quantization (first formula) | `s = max(max|x|/127, ε)`, clip `round(x/s)` to **[-128, 127]** | 2 | `_reshape_cache_per_token_head`: `s = max(absmax/127, 1e-6)`; clamp to `QUANT_MIN=-128`, `QUANT_MAX=127`; INT8 uses round-half-away-from-zero (`±0.5`) then clamp | Identify `ε=1e-6`; describe rounding | “Scale is `max(absmax/127, 1e-6)`. Values are rounded half-away-from-zero, then clamped to [-128, 127].” |
| Quantization (WARM section, later) | `s = max|x|/127` (no ε); clip to **[-127, 127]** | 3 | Same kernel as above | Align with the kernel; delete the second formula or make it identical | Use the first formula with `ε=1e-6` and clip [-128, 127]. |

---

## System design — policy and protocol

| Paper section | Current claim | Classification | Evidence: file and symbol | Required correction | Suggested replacement wording |
|---|---|---|---|---|---|
| Pressure policy | `u = (N_HOT − F_HOT)/N_HOT` | 2 | `usable_hot_blocks = block_pool.num_gpu_blocks - 1`; `free_hot_blocks = get_num_free_blocks()` | `N_HOT` is usable blocks after excluding the null block | “Utilization uses `num_gpu_blocks − 1` so the reserved null block is not counted as free capacity.” |
| Thresholds | No demotion while `u < T_start`; plan until projected `u ≤ T_stop`; hysteresis | 1 | `_demote_kv_sessions_under_pressure`; `SchedulerConfig.__post_init__` requires `0 ≤ stop < start ≤ 1` | None | — |
| Eligibility | Only resumable sessions waiting for streaming input; running excluded; finished release rather than WARM | 1 | Filter: `resumable` and `WAITING_FOR_STREAMING_REQ` and `kv_cache_state is HOT` | Add that already-WARM idle sessions are not re-selected until they resume (state HOT again) | “Candidates must also have request-level state HOT. A demoted idle session stays WARM until the next turn.” |
| LRU | Sort by `last_activity_time`, then `arrival_time`, then `request_id` | 1 | sort key in `_demote_kv_sessions_under_pressure`; `test_pressure_demotion_uses_deterministic_tie_breaking` | None | — |
| In-flight projection | Pending HOT→WARM releases counted once; pending sessions excluded | 1 | `projected_released_blocks` over `_pending_kv_transitions`; skip IDs already pending | None | — |
| Tiers: HOT + WARM GPU-resident; COLD is an optional pinned-host copy | 1 / 5 | Physical WARM stays on device. `HKV_COLD_POOL_BLOCKS > 0` spills a full WARM pool to pinned host memory and restores it to WARM before the next turn. Idle-time classification still clamps COLD. `HOT → COLD` is rejected. | Describe COLD as optional and off by default | “With `HKV_COLD_POOL_BLOCKS` unset, the worker executes only HOT→WARM. When the host pool is enabled, a full GPU WARM pool spills idle INT8 slots to pinned memory and copies them back before attention.” |
| Incomplete tails stay HOT | 1 | `num_complete_blocks = num_computed_tokens // block_size` | None | — |
| Shared prefixes stay HOT (`ref_cnt == 1` only) | 1 | `plan_request_kv_state` / `commit_request_kv_transition` | Prefix caching is **not** disabled by HKV init; only experiments set `enable_prefix_caching=False` | “The planner refuses shared blocks. The prototype still allows prefix caching, but the replay harness disables it so every block is private.” |
| Null HOT placeholders + logical WARM map; already-demoted positions skipped | 1 | `commit_request_kv_transition` replaces with `null_block`; `plan_request_kv_state` skips `is_null`; `HKVWarmMigrationManager.warm_residency` | None | — |
| Transition ID, pending until worker result | 1 | `KVCacheStateTransition`; `_pending_kv_transitions` | None | — |
| Worker revalidates request + block mapping, reserves WARM, quantizes | 1 | `handle_kv_cache_state_transitions`; `HKVWarmMigrationManager.migrate` | None | — |
| SUCCESS only after data+scales written | 2 | Quantize kernel then `allocator.commit`; CUDA `synchronize` **if new work was enqueued**; idempotent already-resident path returns SUCCESS without a new fence | Distinguish first-time vs idempotent | “New quantization is fenced with `current_stream.synchronize()` before `SUCCESS`. Repeats of already-resident blocks ACK SUCCESS without a new kernel or fence.” |
| Capacity → `RETRYABLE_CAPACITY`; mismatch → `STALE_VALIDATION`; no HOT release; rollback WARM | 1 | `HKVWarmCapacityError` / `HKVWarmStaleValidationError`; `allocator.rollback`; scheduler leaves `previous_state` authoritative | None | — |
| Figure: dashed worker-side retry of the same migration | 2 | Failed ACK **clears** pending; later `schedule()` **plans a new** transition ID (`test_scheduler_fresh_retry_receives_new_transition_id`) | Do not imply an in-worker retry loop | “Failed transitions are dropped. The scheduler may later emit a new plan with a new `transition_id`.” |

---

## WARM representation, capacity, ownership

| Paper section | Current claim | Classification | Evidence: file and symbol | Required correction | Suggested replacement wording |
|---|---|---|---|---|---|
| WARM is a fixed GPU pool; one slot = one logical block across all layers | 1 | `HKV_WARM_POOL_BLOCKS`; `HKVWarmSlotAllocator`; `quantize_hkv_blocks_to_warm` walks matching layers | None | — |
| Slot allocator independent of HOT `BlockPool` | 1 | `HKVWarmSlotAllocator` vs `block_pool.free_blocks` | None | — |
| Per-token, per-head K and V scales in FP32, inline with INT8 | 1 | `get_kv_cache_shape(..., "int8_per_token_head")` → `head_size + 4`; `_get_hkv_per_token_head_scale_views` | None | — |
| `M_HOT^layer = 2BHD·2`; `M_WARM^layer = 2BH(D+4)` | 1 | Same layout; `hot_bytes_per_block` / `warm_bytes_per_slot` | None | — |
| Qwen3-0.6B: L=28, B=16, H=8, D=128 → 1,835,008 vs 946,176 bytes (~51.6%) | 1 | Hardcoded in `run_qwen_bailian_replay.py`; `test_qwen_persistent_kv_byte_constants` | These are harness constants, not read from the loaded model | “Using the replay harness’s Qwen3-0.6B layout constants …” |
| Reserve-all-or-nothing before migration | 1 | `reserve_many` then quantize; rollback on exception | None | — |
| Capacity cooldown 1→16 steps; then one probe; success restores; capacity failure restarts delay; stale is not a capacity failure | 2 | `_KV_DEMOTION_CAPACITY_INITIAL_COOLDOWN_STEPS=1`, max 16; **exponential doubling**; probe plans **one session**; `test_repeated_capacity_failures_use_capped_exponential_cooldown` | “Gradually” understates exponential backoff; probe is one session, not “one migration attempt” of arbitrary size | “Backoff doubles from 1 to 16 schedule steps. After cooldown, exactly one candidate session is probed. Success clears backoff; `RETRYABLE_CAPACITY` doubles it; `STALE_VALIDATION` replans without counting as a WARM-capacity failure.” |
| Cooldown pauses only new demotions | 1 | Cooldown returns `[]` from demotion planner only; `test_capacity_cooldown_does_not_disable_normal_preemption` | None | — |
| Logical key `(request_id, cache_group, logical_block_index)` | 1 | `HKVWarmLogicalKey` | None | — |
| Projection into persistent `int32` WARM slot table; -1 if HOT | 1 | `prepare_attn`; table `torch.full_like(..., -1)` | Rebuild fills **all padded rows** with -1, not only newly exposed rows | “On rebuild, the padded table is filled with -1, then current residency is written.” |
| Rebuild when active-request set, residency revision, or padded batch size changes | 1 | `prepare_attn` cache keys | None | — |
| Disjoint HOT/WARM loads in one kernel | 1 | `is_warm` / `hot_lane_mask = tile_mask & ~is_warm` | Paper’s explicit `M^WARM`/`M^HOT` matrices are a description of per-tile `R>=0` tests, not host tensors | “The kernel tests `warm_slot_table[r, ℓ] ≥ 0` per KV tile.” |
| Dequant while reading | 2 | K scale fused into `Q·K`; V scale into `P` (`USE_TOKEN_HEAD_SCALES`) | Equivalent to `x̂ = s q` only if INT8→compute dtype conversion matches; loads `.to(Q.dtype)` (FP16) then scale in FP32 | “INT8 values are cast to the query dtype, then per-token-head FP32 scales are fused into scores and into `P`.” |

---

## Lifecycle, prototype scope

| Paper section | Current claim | Classification | Evidence: file and symbol | Required correction | Suggested replacement wording |
|---|---|---|---|---|---|
| Finish/abort/preempt release HOT and WARM; skip null HOT placeholders | 1 | Scheduler `_free_request` / `_preempt_request`; worker `finish_requests` unions `preempted_req_ids` and `release_request` | Preempt of a **running** request **while a transition is pending raises** (`_preempt_request`); it is not deferred | “Finish/abort/resume while a transition is pending are deferred until the ACK. Preempting a running request with a pending transition is rejected as an error (idle demotion targets are not running).” |
| Defer finish/abort/resume until ACK; commit SUCCESS first | 1 | `_pending_finish_requests`; `add_request` queues streaming updates; after ACK, `finish_requests` or `_update_request_as_session` | None | — |
| Idempotent WARM release | 1 | `allocator.release_key` returns `None` if absent | None | — |
| Shutdown unbinds mixed attention and clears HOT/WARM/maps/tables/manager | 1 | `GPUModelRunner.shutdown`; `test_shutdown_releases_hkv_containers_and_layer_bindings` | None | — |
| Prototype: V2 runner, Triton, FP16 HOT, one KV group, TP=PP=DP=1, `blocks_per_kv_block==1`, fixed WARM pool | 1 | `validate_hkv_physical_configuration`; `SchedulerConfig.__post_init__` env checks | None | — |
| Init reports **all** incompatibilities together | 1 | `violations` list then one `ValueError`; `test_physical_hkv_reports_multiple_violations` | Scheduler env checks fail one env at a time; aggregated reporting is the **physical** validator | “Physical-tier allocation aggregates configuration errors. SchedulerConfig still fails on the first missing env flag.” |
| Restrictions are prototype-only | 5 | Same validators | Accurate as future work | — |

---

## Experimental methodology

| Paper section | Current claim | Classification | Evidence: file and symbol | Required correction | Suggested replacement wording |
|---|---|---|---|---|---|
| RTX 2080 Ti 11 GiB, Qwen3-0.6B, modified vLLM | 4 | Hardware not encoded; model default `Qwen/Qwen3-0.6B` | Cite the machine from lab notes, not the repo | Keep, but mark as run-environment, not code |
| Triton, eager, block size 16, no model parallelism, CUDA graphs/compile off | 1 | `ATTENTION_BACKEND`, `enforce_eager=True`, `block_size=16`, topology all 1 | None | — |
| All-HOT FP16 vs Mixed FP16+INT8+FP32 scales; prefix caching off both | 1 | `build_engine_args_kwargs` | None | — |
| Workload table (4 GiB vs 3.5 GiB, lens, 16 vs 32 tokens, min turns 2 vs 1, time scale 0.05) | 2 | Matches pressure JSON (`boundary_125/mixed.json`) plus argparse defaults | Table omits `max_num_seqs=2048` used for those byte counts; omits demotion 0.8/0.65 and WARM pool 1024 | Add `max_num_seqs`, `warm_pool_blocks=1024`, `T_start=0.8`, `T_stop=0.65` |
| Explicit KV budget, not `gpu_memory_utilization`, verified after init; temps not in persistent total | 1 | `kv_cache_memory_bytes = derived_hot_kv_budget_bytes`; `inspect_hkv_replay` unique storage; `validate_runtime_memory_accounting` | Persistent total **does** include leftover `hkv_hot_to_warm_maps` (int32 per HOT block × layers), which mixed attention does not use | “Persistent bytes are HOT tensors + WARM tensors + HOT-to-WARM maps + slot table. Peak CUDA allocation is recorded separately.” |
| All-HOT 2048 blocks = 3,758,096,384 B; Mixed 1517 HOT + 1024 WARM + metadata = 3,757,479,856 B | 1 | `derive_persistent_kv_budget` with 3.5 GiB, 1024 WARM, `max_model_len=9216`, `max_num_seqs=2048`; `boundary_125/*.json` | Those HOT counts include the null-block slot in `num_gpu_blocks` | “Derived `num_gpu_blocks` is 2048 vs 1517, including the allocator’s null block.” |
| Mixed gets slightly less persistent memory | 1 | 3,757,479,856 < 3,758,096,384 | None | — |
| BaiLian Trace A; deterministic synthetic tokens from recorded lengths | 1 | `HashTokenBlockStore` / `_extend_session_tokens` | Tokens come from `hash_ids` + seed, not length alone | “Prompts are reconstructed from trace `hash_ids` with a seeded hash→token map, using recorded lengths.” |
| Pressure filter: text-only, input ≤8176, single- and multi-turn; **16,328 sessions / 30,830 requests** | 4 | Filter logic is `select_sessions`; those counts are not in the repo | Recompute from the JSONL or drop until counted | Either cite a generated stats artifact or remove the exact counts |
| Original ~2 h scaled by 0.05 ≈ 360 s | 4 | `time_scale=0.05` is in code/results; duration of the raw trace is not | Verify from timestamps | “Timestamps are multiplied by 0.05; relative order is preserved.” |
| Cap 32 output tokens | 2 | `max_tokens_per_turn=32` but **non-final turns use `max_tokens=1`** (`generation_policy.final_turn_only_multi_token`) | Critical for latency/throughput | “Only the last turn of a session generates up to 32 tokens (`ignore_eos=True`). Intermediate turns generate one discardable token so history stays aligned with the trace.” |
| Session prefixes 100/125/150; primary 125 sessions / 275 requests | 1 | `boundary_{100,125,150}/*.json`; `select_sessions` sorts by first-request timestamp | None | — |
| Timeout 600 s; if timeout, record completed work and time since last completed turn | 1 | `build_termination`; default argparse timeout is 300, pressure runs use 600 | Timeout **skips full validation** (`full_validation_performed: False`) | “Timed-out runs write partial JSON and do not run the full post-run checks.” |
| Metrics: throughput, TTFT, latency, all vs resumed; capacity metrics; HOT/WARM occupancy; persistent bytes | 2 | Harness records these; paper has **no numbers yet** | Do not treat as results | Keep as planned metrics |
| Every run verifies allocator consistency and cleanup | 2 | Completed path: `allocator_consistent`, `cleanup_complete`, memory match; Mixed vs All-HOT **token match is a hard gate only in `correctness` mode**; performance mode is `diagnostic_only` | Qualify | “Completed runs check allocator/cleanup/memory. Ordered token equality is required only in correctness mode; performance Mixed-vs-All-HOT token diffs are diagnostic, not a quality metric.” |

---

## Implemented mechanisms missing from the paper

1. **Idle-time demotion path** still compiled in (`kv_cache_hot/cold_idle_threshold_seconds`), bypassed only when pressure thresholds are set.
2. **COLD classification clamp** on the idle-time path (`classify_request_kv_state` → COLD, then the scheduler forces WARM or skips). Pressure mode can spill to pinned memory when `HKV_COLD_POOL_BLOCKS > 0`.
3. **GPU `hkv_hot_to_warm_maps`** still allocated and counted in the persistent budget; mixed attention uses the **logical slot table**, not those maps (`HKVWarmMigrationManager.migrate` does not update them).
4. **CUDA stream fence** and **ordered signature validation** of worker ACKs (`transition_id`, states, changed-block triples).
5. **Exponential WARM-capacity backoff + single-session probe**.
6. **Request-level `kv_cache_state = HOT` on resume** vs block-level WARM residency.
7. **Idempotent migrate** if logical keys are already resident.
8. **`HKVWarmResidency.temporary_shadow_hot_block_id`** (stale-check against reused HOT IDs).
9. **Deterministic min-heap WARM slot assignment** (lowest free slot).
10. **Generation policy**: intermediate turns = 1 token; `ignore_eos=True`; temperature 0.
11. **Replay worker extension** `inspect_hkv_replay` for occupancy and unique-storage accounting.
12. **Timeout vs completed validation split**.

---

## Repeated explanations to consolidate later

- HOT vs WARM definition (intro, motivation, HOT and WARM Storage Tiers).
- Mixed resume without WARM→HOT copy (intro + Mixed-Precision Resumption).
- Complete / private / tail / shared eligibility (paging background + Block Eligibility).
- Commit-after-SUCCESS / never drop the last copy (intro, protocol, figure).
- Quantization math (Background vs INT8 WARM Representation — currently **inconsistent**).
- Prototype limits (Prototype Scope vs Experimental Setup).
- Capacity failure handling (protocol + dedicated subsection + figure retry edge).

---

## Claims that should not be finalized until experiments (or dataset stats) land

- Any serving-performance or quality conclusion (Motivation already previews them; Results section is absent).
- Exact BaiLian population **16,328 / 30,830** and “~2 hours → ~360 s”.
- Hardware (2080 Ti) unless logged in the run JSON.
- Throughput / TTFT / latency tables (harness can measure them; paper has none).
- Capacity-exhaustion comparison of All-HOT vs Mixed (result files exist under `experiments/hkv_pressure_study/runs/...` but the paper does not report them).
- “Primary boundary is 125 sessions” as a scientific finding — the **selection** is confirmed; that it is *the* transition point is an experimental claim.

---

## Bottom line

The paper’s architecture story (pressure LRU HOT→WARM, GPU INT8 WARM, mixed Triton attention, two-phase ACK) matches the prototype when `HKV_COLD_POOL_BLOCKS` is unset. An optional pinned-host COLD copy is implemented on top of that path and is off by default.

The main factual fixes are:

- the **second quantization formula**
- **exponential probe backoff**
- **resume sets request state HOT**
- **null-block utilization**
- **non-final turns generate 1 token**
- leftover **idle / COLD / hot_to_warm_map** machinery
- not treating **performance-mode token comparison** as a correctness guarantee
