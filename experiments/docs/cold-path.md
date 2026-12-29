# Cold CPU restore path

This note describes `feature/cold-cpu-restore`. The COLD tier copies quantized WARM slots into pinned host memory and copies them back on resume. Restore is an INT8 copy. Prefix recompute happens only on the abort fallback.

## What the path actually does

On this branch, `HKV_COLD_POOL_BLOCKS` defaults to `1024`. `hkv_cold_pool_blocks()` returns `1024` when the variable is unset or empty. Set `HKV_COLD_POOL_BLOCKS=0` or `--cold-pool-blocks 0` to disable COLD. When the pool is `0`, `Scheduler.schedule()` skips `_plan_cold_spills()` and `_plan_cold_restores()`. A spill that still reached the worker would fail in `_ensure_cold_pool()` with `HKV_COLD_POOL_BLOCKS is 0`. All-hot and uniform-int8 still leave the host pool at `0`.

When `HKV_COLD_POOL_BLOCKS > 0`:

1. Pressure demotion still runs `HOT → WARM` on the GPU. Complete private FP16 blocks are quantized into INT8 or packed INT4 WARM slots.
2. If that demotion fails because the GPU WARM pool reports zero free slots (`_warm_pool_reported_empty()`), `_validate_kv_cache_transition_results()` sets `_kv_cold_spill_required`. The next `schedule()` step calls `_plan_cold_spills()` for the oldest idle WARM sessions.
3. `GPUModelRunner.handle_kv_cache_state_transitions()` runs spill first. `HKVWarmMigrationManager.spill_request_to_cold()` → `_transfer_residency(..., to_cold=True)` → `copy_hkv_kv_slots()` copies the WARM slot bytes, including inline FP32 scales, into the pinned CPU pool, then frees the GPU WARM slots.
4. A resumed COLD session stays queued in `schedule()` until restore finishes. `_plan_cold_restores()` emits `COLD → WARM`. `restore_request_from_cold()` copies the host bytes back into a free WARM slot. `KVCacheManager.commit_request_kv_transition()` treats both COLD transitions as request-level residency changes. Attention still reads WARM. History is not restored to FP16.
5. If a spill fails because the host pool is full (`_cold_pool_reported_empty()`), `_evict_idle_warm_sessions_when_pool_full()` aborts idle WARM sessions. Those sessions recompute history on the next turn.

The idle-time classifier still does not schedule `WARM → COLD`. `HOT → COLD` is rejected. There is no prefetch.

## Campaign runs never enabled COLD

The earlier campaign harness never set `HKV_COLD_POOL_BLOCKS`, and the engine default was `0`, so those mixed runs never spilled. `apply_hkv_environment()` now writes `HKV_COLD_POOL_BLOCKS` from `--cold-pool-blocks`, which defaults to `1024` in mixed mode.

The recorded `feature/cold-cpu-restore` campaign files named `feature_cold-cpu-restore*` under `experiments/results/gsm8k_multiturn*` contain `hot->warm` transitions only. They contain no `warm->cold` transition, no `Allocated pinned HKV COLD pool` line, and no `HKV_COLD_POOL_BLOCKS` string. Those mixed runs did fill the WARM pool (`peak_owned_warm_slots` equals `--warm-pool-blocks`) and then evicted idle sessions. Those files are marked invalid COLD measurements and should be deleted or ignored.

## Successful restore versus abort/recompute

| Outcome | What happens | History on the next turn |
| --- | --- | --- |
| Successful COLD restore | Host INT8/INT4 slot bytes are copied back into a free WARM slot. `copy_ms` is the copy latency. | Attention reads the restored WARM slots. Prefix tokens are not recomputed. |
| Host pool full | Spill returns `RETRYABLE_CAPACITY` with `COLD slots` and `only 0 available`. The scheduler aborts idle WARM sessions. | The aborted session loses its KV state. The next turn recomputes the prefix. |
| COLD session released before restore | `release_request()` drops the host slots without copying them back. | That history is gone. A later turn of the same request id would have to recompute, if the request still exists. |

A restore that fails because WARM is full stays COLD and retries after another spill. That retry is not a recompute.

## How to enable and observe

On this branch COLD is on unless you disable it. Mixed replay defaults to `--cold-pool-blocks 1024`. Disable it with:

```bash
export HKV_COLD_POOL_BLOCKS=0
# or
python experiments/scripts/run_gsm8k_multiturn_replay.py --cold-pool-blocks 0 ...
```

Optional per-block logs:

```bash
export HKV_COLD_DEBUG=1
# or
python experiments/scripts/run_gsm8k_multiturn_replay.py --cold-debug ...
```

`HKV_COLD_DEBUG` accepts `1`, `true`, `yes`, or `on`. It is off by default. The counters below increment whenever a real COLD copy or drop happens, including when debug is off. Debug only adds the per-block and per-copy log lines.

With debug on, the worker logs:

- each logical block after it has actually been copied to CPU (`moved block to CPU`) or back to WARM (`restored block from CPU`)
- approximate host-pool memory: allocated pinned bytes, plus occupied bytes estimated from owned COLD slots
- copy latency in milliseconds (`copy_ms`)
- `restore_kind=int8_copy recompute=false` on a successful restore

If the host pool is full, the scheduler logs `fallback=abort_recompute`.

## Counters

Worker counters live on `HKVWarmMigrationManager.cold_metrics` and are updated only after a successful copy or a COLD drop:

| Counter | Meaning |
| --- | --- |
| `spilled_blocks` / `spilled_sessions` | Blocks and sessions whose WARM slots were copied to CPU in `_transfer_residency(..., to_cold=True)`. |
| `restored_blocks` / `restored_sessions` | Blocks and sessions copied from CPU back to WARM in `_transfer_residency(..., to_cold=False)`. |
| `dropped_cold_blocks` / `dropped_cold_sessions` | COLD blocks and sessions released by `release_request()` without a restore. |
| `resident_cold_blocks` | Blocks still on the host when the snapshot is taken. |
| `pool_allocated_bytes` / `pool_occupied_bytes` | Host bytes allocated for the pinned pool, and the occupied estimate. |

Scheduler counters:

| Counter | Meaning |
| --- | --- |
| `host_full_abort_sessions` / `host_full_abort_blocks` | Idle WARM sessions aborted by `_evict_idle_warm_sessions_when_pool_full()` while `HKV_COLD_POOL_BLOCKS > 0`. The block count is `len(request.hkv_demoted_block_keys)`. Those sessions recompute. |

At engine shutdown, `GPUModelRunner.shutdown()` calls `log_cold_metrics_summary()`, which writes one `HKV COLD metrics: {...}` line if the host pool was enabled or any COLD counter is nonzero. `Scheduler.shutdown()` writes `HKV COLD metrics: host_full_abort_sessions=... host_full_abort_blocks=...` when the host pool is enabled. Both lines appear in the engine log. Runs with `HKV_COLD_POOL_BLOCKS=0` do not emit them.

`cold_metrics_snapshot()` returns the same worker dict for tests.

## Relevant files

| File | Role |
| --- | --- |
| `external/vllm/vllm/v1/core/sched/scheduler.py` | Plans spill after a full WARM pool, holds COLD sessions until restore, aborts idle WARM sessions if the host pool is full, and logs abort counters at shutdown. |
| `external/vllm/vllm/v1/core/kv_cache_manager.py` | `commit_request_kv_transition()` treats `WARM → COLD` and `COLD → WARM` as request-level residency changes. |
| `external/vllm/vllm/v1/request.py` | `hkv_demoted_block_keys` records the logical blocks copied at `HOT → WARM`. |
| `external/vllm/vllm/v1/worker/gpu/model_runner.py` | Executes spill, then `HOT → WARM`, then restore, and logs the worker COLD summary at shutdown. |
| `external/vllm/vllm/v1/worker/gpu/hkv_migration.py` | Allocates the pinned host pool, copies slots to and from CPU, and owns the worker counters. |
| `external/vllm/vllm/v1/worker/gpu/attn_utils.py` | `copy_hkv_kv_slots()` copies whole slots, including scales, between the GPU WARM pool and the host pool. |

## Limitations

- Attention still reads WARM. COLD is a host backing store, not an attention source.
- There is no `HOT → COLD` path. Blocks reach COLD only after `HOT → WARM`.
- Spill runs only after the GPU WARM pool reports zero free slots. Idle-time classification does not emit `WARM → COLD`.
- There is no prefetch. A resumed COLD session waits one or more scheduler steps for the copy back to WARM.
- Admission eviction in `_evict_idle_sessions_for_admission()` currently treats WARM as the warm-backed state. A COLD session with no HOT blocks is not selected by that HOT-admission path.
- The replay harness does not put the new counters into result JSON. Read them from the engine log, or from `cold_metrics_snapshot()` in a unit test.
- Debug `copy_ms` measures the host copy, not a full prefix recompute. Compare it with resumed-turn TTFT and with `recomputed_sessions` from the harness.

## COLD campaign

Do not start this campaign until you intend to allocate GPUs. First print the plan:

Launch from a path under `/home`. `/tmp` is local to the login node, so Slurm jobs on the compute nodes cannot open scripts there.

```bash
conda activate vllm024
cd /home/shani.dayan/hkv-cold-cpu-restore
PYTHONPATH=$PWD python experiments/scripts/run_cold_campaign.py \
  --dry-run --account proj-27w --exclude lambda2 --constraint gpu_mem:12GB \
  --max-parallel-jobs 3 \
  --results-root /home/shani.dayan/kv_cache_project/experiments/results
```

That plan covers:

- models: `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B`
- modes: mixed INT8 and mixed INT4
- WARM pools: 512, 1024, and 1536
- COLD pool: 1024
- thresholds: original `0.70/0.55`

`--warm-pools` is an alias for `--warm-pool-blocks`. `--max-parallel-jobs` is the number of concurrent one-GPU `srun` jobs. Result directories look like:

```text
experiments/results/gsm8k_multiturn_cold_on_pool1024_warm512_start070_stop055
experiments/results/gsm8k_multiturn_cold_on_pool1024_warm1536_start070_stop055_Qwen_Qwen3-1.7B
```

After each run, check the engine log for:

- `HKV COLD metrics: {...}` from the worker (`spilled_blocks`, `restored_blocks`, `dropped_cold_blocks`)
- `HKV COLD metrics: host_full_abort_sessions=...` from the scheduler
- `warm->cold` / `cold->warm` transitions
- harness `evicted_sessions`, `recomputed_sessions`, and `resumed_turn_ttft_seconds`

A real COLD run must show `spilled_blocks > 0` or `host_full_abort_sessions > 0`. If both stay zero, the WARM pool never filled and the run did not exercise COLD.

To launch the campaign after reviewing the dry-run, omit `--dry-run`.

## Suggested measurement run

Do not treat the existing campaign numbers as a COLD comparison. Those runs never enabled the host pool.

The smallest useful check is a short mixed INT8 GSM8K replay on this branch, with a WARM pool that the 200-session campaigns already filled. Run the same command twice: once with COLD off, once with the default COLD pool.

COLD off, baseline abort/recompute:

The timed dataset lives at `datasets/gsm8k_multiturn/timed/gsm8k_multiturn_test.jsonl` in the main checkout. Pass `--dataset` if the branch worktree does not contain that file.

```bash
cd /tmp/hkv-1.7b-branches/cold-cpu-restore
python experiments/scripts/run_gsm8k_multiturn_replay.py \
  --kv-mode mixed --warm-dtype int8 \
  --model Qwen/Qwen3-0.6B \
  --dataset /home/shani.dayan/kv_cache_project/datasets/gsm8k_multiturn/timed/gsm8k_multiturn_test.jsonl \
  --total-kv-budget-bytes 3758096384 \
  --warm-pool-blocks 512 \
  --cold-pool-blocks 0 \
  --demotion-start-utilization 0.70 \
  --demotion-stop-utilization 0.55 \
  --max-sessions 16 --time-scale 1.0 --timeout 1800 \
  --result-json /tmp/cold-off-mixed-int8.json
```

COLD on, using the branch default:

```bash
cd /tmp/hkv-1.7b-branches/cold-cpu-restore
python experiments/scripts/run_gsm8k_multiturn_replay.py \
  --kv-mode mixed --warm-dtype int8 \
  --model Qwen/Qwen3-0.6B \
  --dataset /home/shani.dayan/kv_cache_project/datasets/gsm8k_multiturn/timed/gsm8k_multiturn_test.jsonl \
  --total-kv-budget-bytes 3758096384 \
  --warm-pool-blocks 512 \
  --cold-pool-blocks 1024 --cold-debug \
  --demotion-start-utilization 0.70 \
  --demotion-stop-utilization 0.55 \
  --max-sessions 16 --time-scale 1.0 --timeout 1800 \
  --result-json /tmp/cold-on-mixed-int8.json
```

`--warm-pool-blocks 512` is the smallest campaign pool that already reached full occupancy. Sixteen sessions keep the run short. If the COLD-on log shows `spilled_blocks=0`, raise session count or lower the WARM pool until `peak_owned_warm_slots` hits 512.

Measure:

- COLD-on log: `HKV COLD metrics` for `spilled_blocks`, `restored_blocks`, `dropped_cold_blocks`, and scheduler `host_full_abort_sessions`
- Result JSON: `evicted_sessions`, `recomputed_sessions`, `resumed_turn_ttft_seconds`, `resumed_turn_latency_seconds`
- COLD-on versus COLD-off: restored sessions should show lower recomputed/evicted counts if spill succeeded; restored TTFT should sit near ordinary WARM resume, while aborted sessions should look like the COLD-off recompute path
- Confirm the COLD-off log has no `HKV COLD metrics` summary and no `warm->cold` transition
