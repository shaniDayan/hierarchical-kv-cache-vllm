# Pressure-Aware Hierarchical KV Cache Quantization for Concurrent LLM Inference

Research prototype built on [vLLM](external/vllm) for retaining conversational KV-cache state under GPU memory pressure. Active and newly generated KV blocks stay in an FP16 **HOT** pool. Complete, privately owned blocks of idle resumable sessions can move to a GPU-resident quantized **WARM** pool. A resumed session reads WARM history and newly allocated HOT blocks in the same Triton attention operation.

This README describes the current `main` branch (HEAD `073aca4`, 20 December 2026) and the feature branches that sit on top of that design. Implementation detail lives in [`docs/hierarchical_kv_cache.md`](docs/hierarchical_kv_cache.md). The accompanying paper is *Pressure-Aware Hierarchical KV Cache Quantization for Concurrent LLM Inference*.

## Motivation

In multi-turn serving, a session can sit idle between user messages while its KV cache remains useful for the next turn. Keeping every idle history in FP16 reduces the memory available for new and active requests. The hierarchy compresses eligible idle blocks and keeps that state available for resumption, so the engine can avoid recomputing the full history and can stay inside a fixed persistent KV-memory budget.

## Core design (`main`)

| Tier | Data | Location | Use |
| --- | --- | --- | --- |
| HOT | FP16 KV blocks | GPU | Active requests, new tokens, incomplete tails, shared blocks (`ref_cnt > 1`), and the reserved null block |
| WARM | INT8 by default, or packed INT4, with per-token per-head FP32 scales | GPU | Eligible complete private blocks of inactive resumable sessions |
| COLD | The same INT8 or INT4 slot bytes as WARM, including scales | Pinned host memory | Optional spill target when the GPU WARM pool is full. Off unless `HKV_COLD_POOL_BLOCKS > 0`. |

WARM is a dedicated GPU pool of `HKV_WARM_POOL_BLOCKS` slots. The pool is allocated on the first demotion and kept for the rest of the run. `--warm-dtype int8` / `HKV_WARM_DTYPE=int8` is the default. `--warm-dtype int4` stores two signed INT4 values per byte and keeps the same FP32 scale. For the Qwen3-0.6B layout used by the replay harness (28 layers, block size 16, 8 KV heads, head dimension 128), one WARM slot is 946,176 bytes in INT8 and 487,424 bytes in INT4.

CPU **COLD** storage is optional on `main` and off by default. `HKV_COLD_POOL_BLOCKS=0` keeps the HOT/WARM path. A positive `--cold-pool-blocks` / `HKV_COLD_POOL_BLOCKS` copies idle INT8 or INT4 WARM slots to pinned host memory when the GPU WARM pool is full, then copies them back before the next turn. Attention still reads WARM. The earlier `feature/cold-cpu-restore` campaign directories did not set the host pool, so those JSON files are not COLD measurements. Launch the real COLD campaign with [`experiments/scripts/run_cold_campaign.py`](experiments/scripts/run_cold_campaign.py). Details are in [`experiments/docs/cold-path.md`](experiments/docs/cold-path.md).

### Pressure-aware demotion

Demotion is driven by usable HOT utilization. The reserved null block is excluded:

```text
usable = num_gpu_blocks - 1
used   = usable - free_hot_blocks
u      = used / usable
```

The scheduler starts planning demotions when `u` reaches a configurable start threshold and continues, oldest idle activity first, until projected utilization is at or below a lower stop threshold. The gap between the two thresholds is hysteresis. Blocks already awaiting a worker acknowledgment count toward projected releases and are not scheduled a second time.

Eligible sessions must be resumable, waiting for the next streaming input, and still marked HOT at request level. Running requests are left alone. Finished requests release their blocks.

For each migration the worker validates the request and physical mapping, reserves WARM slots, quantizes and writes the blocks, fences the CUDA stream, then acknowledges completion. The scheduler releases the original HOT blocks only after a successful acknowledgment. Capacity failures and stale plans leave HOT authoritative. Repeated WARM-capacity failures use exponential backoff from 1 to 16 schedule steps, then a single-session probe.

WARM ownership is keyed by `(request_id, cache_group_index, logical_block_index)`, so recycling a physical HOT block cannot change the identity of the saved history. After commit, the demoted logical slot is replaced by the null block. Attention finds the quantized copy through a logical residency table.

On resume, the request is marked HOT again. Historical blocks stay in WARM. Newly processed tokens allocate HOT blocks. A later pressure pass can demote only those new complete private HOT blocks. The Triton kernel loads a WARM tile when the residency table entry is non-negative and an FP16 tile otherwise. INT8 or packed INT4 values are dequantized during attention.

Finish, abort, and preempt release the associated tier resources. In-flight transitions are resolved before conflicting lifecycle operations continue.

### Admission and WARM-pool eviction

If a waiting request cannot allocate HOT blocks, the scheduler can abort the oldest idle resumable sessions, up to `kv_cache_idle_session_eviction_batch` (default 8; `0` disables it). Sessions whose HOT blocks were already replaced by null placeholders remain eligible, so aborting them also releases WARM slots. When a pressure demotion finds that the WARM pool has zero free slots, the scheduler can abort the oldest idle WARM sessions so later demotions can proceed. Both paths wait while a `HOT → WARM` transition is in flight and leave running requests alone.

### Modes

The replay harness exposes three KV modes:

| Mode | Behavior |
| --- | --- |
| `all-hot` | Ordinary FP16 KV cache. No WARM pool and no demotion. |
| `mixed` | FP16 HOT plus a quantized WARM pool. Pressure thresholds and a positive WARM-pool size are required. WARM dtype is INT8 or packed INT4. |
| `uniform-int8` | A single INT8 per-token-head cache for every block. This is a quantized baseline, not the HOT/WARM hierarchy. |

### Prototype scope on `main`

The evaluated configuration uses the vLLM V2 model runner, Triton attention, FP16 HOT storage, one KV-cache group, one physical block per logical block, and tensor/pipeline/data parallel sizes of one. Shared prefix blocks stay HOT. Prefix caching was disabled for the reported baseline experiments. WARM-pool capacity is fixed at engine startup. New quantization runs on the current CUDA stream and is synchronized before `SUCCESS`. Mixed reads reject the Triton tensor-descriptor KV load path.

## Feature branches

The branches below are the experimental lines present in this repository. Three of them add capabilities that are not on `main`. The others are historical tips whose distinctive work has already landed on `main`, or earlier snapshots of the same prototype.

Unmerged branches currently sit two commits behind `main` (`bdb2461` and `073aca4`, the multi-turn GSM8K branch-sweep and campaign wrappers). They already include packed INT4 WARM from `main`. None of these branches has a published, analyzed result table comparable to the baseline section below. Raw sweep JSON under `experiments/results/gsm8k_multiturn*` records later harness runs and is not treated here as a measured comparison.

### Unmerged experimental branches

#### `feature/cold-cpu-restore`

Original COLD spill/restore branch. The same optional CPU **COLD** tier is now on `main`. `HKV_COLD_POOL_BLOCKS=0` (the default) keeps the HOT/WARM path. When the host pool size is greater than zero and a `HOT → WARM` move fails because the GPU WARM pool has no free slots, the next step copies the oldest idle WARM sessions to pinned host memory (`WARM → COLD`) and frees the GPU slots. Before that session’s next turn, the worker copies the INT8 (or INT4) slot bytes, including the inline FP32 scales, back into a free WARM slot (`COLD → WARM`). Attention still reads WARM; history is not restored to FP16. There is no prefetch. A full host pool falls back to aborting idle WARM sessions. The idle-time classifier still does not schedule `WARM → COLD`, and `HOT → COLD` remains rejected. Earlier campaign directories from this branch never set `HKV_COLD_POOL_BLOCKS`, so those JSON files are not COLD measurements.

#### `feature/shared-warm-prefix`

Allows complete hashed prefix blocks with `ref_cnt > 1` to enter WARM. The first holder quantizes the block into one shared WARM slot. Later sessions attach to that same slot. The HOT copy is released only when the last reference is dropped. Unhashed shared blocks stay HOT. This path matters when prefix caching is enabled; the baseline Bailian harness disables prefix caching, so every replay block is private.

#### `feature/overlap-demotion`

Moves `HOT → WARM` quantization onto a side CUDA stream. Block ids are mirrored in a pinned buffer so the main stream does not have to fence before launch. `SUCCESS` is published only after the side-stream event completes, and mixed attention waits for an in-flight demotion before reading newly published WARM slots. Quantization reads HOT blocks directly. Pure HOT tiles in the mixed attention kernel skip WARM loads. A follow-up commit defines mixed-read scale tensors on HOT-only tiles so Triton can compile that path.

#### `feature/recency-window`

Adds `--kv-cache-hot-recency-window-blocks` (`kv_cache_hot_recency_window_blocks`, default `0`). On demotion, the last *K* complete blocks of a session stay in FP16 HOT; only older complete private blocks move to WARM. `K = 0` preserves the `main` policy, which demotes every eligible complete private block.

### Historical branches already represented on `main`

| Branch | Tip relative to `main` | What it contributed |
| --- | --- | --- |
| `feature/int4-warm` | Ancestor of `main` (`e074ffe`) | Packed INT4 as a WARM dtype beside INT8, with the same per-token-head FP32 scale. Selectable on `main` with `--warm-dtype int4`. |
| `feature/evict-warm-backed-sessions` | 3 commits behind `main` (`26414c5`) | WARM-backed idle-session eviction, later harness work, and the pressure-policy documentation refresh. Current `main` also aborts idle WARM sessions when a demotion finds the WARM pool empty. |
| `feature/idle-session-eviction` | Ancestor of `main` (`c6efea2`) | Abort idle resumable sessions through the normal finish path when a waiting request cannot get HOT blocks; lazy WARM allocation. |
| `feature/uniform-int8-baseline` | Ancestor of `main` (`7083b51`) | Uniform INT8 as a non-hierarchical baseline mode. |
| `feature/code-cleanup` | Ancestor of `main` (`0ff7d8c`) | Scheduler cleanups, lazy WARM allocation follow-ups, and mixed-threshold sweep tooling. |
| `feature/time-aware-hot-warm-cold` | Merged ancestor (`1475244`) | Earlier idle-time HOT/WARM/COLD classification and the first pressure/GSM8K analysis artifacts. The evaluated `main` path uses utilization thresholds. |
| `feature/hierarchical-hot-warm-kv-cache` | Early ancestor (`e8d01a5`) | First mixed HOT/WARM attention reads. |

`feature/int4-warm` exists on `origin` and is not checked out as a local branch in every clone.

## Baseline results (`main`)

The numbers in this section are the documented All-HOT versus Mixed INT8 measurements from `main`. They use Qwen3-0.6B. Later INT4, eviction, multi-turn GSM8K, and feature-branch runs are outside this baseline.

### Capacity-pressure Bailian replay

The capacity-pressure replay used one NVIDIA GeForce RTX 2080 Ti (11 GiB), a common **3.5 GiB persistent KV-memory budget**, and Qwen-BaiLian Trace A sessions with deterministic reconstructed token inputs. All-HOT allocated 2,048 FP16 blocks (3,758,096,384 bytes). Mixed allocated 1,517 FP16 HOT blocks, 1,024 INT8 WARM slots, and persistent mapping metadata (3,757,479,856 bytes). Mixed used 616,528 fewer persistent bytes than All-HOT.

| Selected sessions | Requests | All-HOT completed | Mixed completed | Outcome |
| ---: | ---: | ---: | ---: | --- |
| 100 | 225 | 225 | 225 | Both completed; service windows 151.39 s and 151.72 s, respectively |
| 125 | 275 | 158 | 275 | All-HOT timed out; Mixed completed |
| 150 | 330 | 158 | 190 | Both timed out |

The 125-session experiment was repeated three times. Mixed completed **275/275 requests** in each run; All-HOT completed **158, 154, and 147** requests before the 600-second timeout. Mixed peaked at 1,020–1,023 occupied WARM slots across these repetitions. In the full-trace overload test (16,328 sessions, 30,830 requests), both modes timed out: All-HOT completed 60 sessions and 124 requests, while Mixed completed 91 sessions and 177 requests. These timed-out counts show capacity behavior under overload; they are **not complete-workload throughput comparisons**.

### GSM8K resume quality

The separate [GSM8K resume-quality harness](experiments/scripts/run_hkv_gsm8k_resume_quality.py) evaluates natural-language math questions after a two-turn session resumes. The analyzed `final_n100_batches5_cap512_seq_v3` run contains 100 paired questions (indices 0–99), split into 20 batches of five. Both modes use Qwen/Qwen3-0.6B with seed 0, five-shot prompts, and a 512-token response cap. All 100 questions completed in each mode; neither mode recorded a failed or timed-out question.

| Metric | All-HOT | Mixed |
| --- | ---: | ---: |
| GSM8K exact matches | 52/100 (52%) | 54/100 (54%) |
| Successfully extracted answers | 99/100 | 99/100 |
| Generated tokens | 15,669 | 15,728 |
| Process wall-clock time | 904 s | 1,007 s |
| Peak GPU allocated | 4.862 GiB | 4.885 GiB |
| Peak GPU reserved | 5.006 GiB | 5.072 GiB |

Paired outcomes were 49 questions correct in both modes, 42 incorrect in both, three correct only in All-HOT, and five correct only in Mixed. Generated token sequences matched exactly on 49 questions; extracted numerical answers matched on 81 and differed on 18. The remaining question, `gsm8k-0005`, reached the 512-token cap in both modes and had no extractable answer. Thus the two-point exact-match difference is an observation on this sample, **not evidence that quantization improves reasoning accuracy**. The response cap also limits interpretation of the absolute accuracy numbers.

Every evaluated Mixed history was INT8 WARM-resident before resume (peak WARM occupancy: 352–364 blocks), providing direct evidence that the experiment exercises mixed-tier resumption. The recorded INT8 WARM storage is 0.902 GiB; All-HOT has no WARM pool. The reported peak allocated/reserved CUDA memory also includes model and runtime allocations and should not be read as a measurement of persistent KV-cache savings. Mixed took about 11.4% longer in process wall-clock time across these sequential batches; this experiment measures quality and resumption behavior, not a controlled throughput comparison.

The results and per-question comparisons are in [`experiments/hkv_pressure_study/tables/`](experiments/hkv_pressure_study/tables/), with analysis in [`analyze_gsm8k_resume_quality.ipynb`](experiments/hkv_pressure_study/notebooks/analyze_gsm8k_resume_quality.ipynb). The two earlier failed attempts produced no result JSON and are excluded from these 100-question totals.

## Running the experiments

Use the modified vLLM checkout at `external/vllm` and an environment with its GPU dependencies installed. The replay scripts import `experiments.*`; run them from the repository root using the Python environment that loads this checkout. The Qwen-BaiLian trace and full GSM8K dataset are external inputs and are not supplied by the example commands below. Download or prepare the datasets separately.

On Lambda, request GPUs with the project account `proj-27w`. That account allows three concurrent one-GPU jobs:

```bash
srun -A proj-27w -p all -c 2 --gres=gpu:1 --mem=32G --time=HH:MM:SS --pty bash
```

The multi-turn GSM8K sweep and campaign wrappers default to that account and keep up to three branch/mode jobs in flight. Pass `--max-parallel-jobs 1` for sequential one-GPU mode. `--model Qwen/Qwen3-1.7B` selects Qwen3-1.7B; the default remains Qwen3-0.6B. Both models use the same 3.5 GiB KV budget, WARM-pool size, and demotion thresholds because they share the 28-layer, 8-KV-head, head-dim-128 layout. Qwen3-1.7B plus that KV budget needs a 12 GB GPU; on Lambda, pass `--exclude lambda2` or `--constraint gpu_mem:12GB` so jobs stay off the 8 GB RTX 2080 node. A 150-session Bailian Mixed run on Qwen3-1.7B stalled and timed out after All-HOT completed, so watch Mixed pressure runs at that size.

The following paired run illustrates the 125-session capacity experiment. Replace `TRACE` with the path to the prepared Qwen-BaiLian Trace A JSONL. Run All-HOT first; Mixed uses its JSON output to check that the paired workload matches. The script sets the required HKV runtime environment for each mode.

```bash
TRACE=/path/to/qwen_traceA.jsonl
BUDGET=3758096384
mkdir -p results

python experiments/scripts/run_qwen_bailian_replay.py \
  --experiment-mode performance --kv-mode all-hot \
  --model Qwen/Qwen3-0.6B \
  --trace "$TRACE" --result-json results/all_hot_125.json \
  --total-kv-budget-bytes "$BUDGET" \
  --max-sessions 125 --min-turns 1 \
  --max-input-length 8176 --max-model-len 9216 \
  --max-num-seqs 2048 --time-scale 0.05 \
  --max-tokens-per-turn 32 --timeout 600

python experiments/scripts/run_qwen_bailian_replay.py \
  --experiment-mode performance --kv-mode mixed \
  --trace "$TRACE" --result-json results/mixed_125.json \
  --baseline-json results/all_hot_125.json \
  --total-kv-budget-bytes "$BUDGET" \
  --warm-pool-blocks 1024 \
  --warm-dtype int8 \
  --demotion-start-utilization 0.80 \
  --demotion-stop-utilization 0.65 \
  --max-sessions 125 --min-turns 1 \
  --max-input-length 8176 --max-model-len 9216 \
  --max-num-seqs 2048 --time-scale 0.05 \
  --max-tokens-per-turn 32 --timeout 600
```

The runner also provides a `correctness` experiment mode and a `uniform-int8` KV mode. Performance mode requires an explicit positive persistent KV budget and `--max-tokens-per-turn` greater than one. Mixed runs require both pressure thresholds, a positive WARM-pool size, and the paired `--baseline-json`. `--warm-dtype int4` is valid only in mixed mode. `--model Qwen/Qwen3-1.7B` is accepted by the same persistent-budget check. For a natural-text quality evaluation, see the CLI options in `run_hkv_gsm8k_resume_quality.py` and use the same dataset and question indices for the two modes.

Timed multi-turn GSM8K replay (`run_gsm8k_multiturn_replay.py`) uses greedy decoding by default (`--temperature 0`). Pass `--temperature` with a value in `[0, 2]` to sample. `--seed` still sets the engine and request seeds. Campaign wrappers omit `--temperature`, so existing campaigns stay greedy. Turn 1 uses the model chat template. Each later user turn, including the scored closing turn, is sent as a chat continuation. The closing turn restates the official GSM8K question and asks only for that problem's numeric answer. `run_multiturn_campaigns.py --push-results` commits the finished JSON and `SUMMARY.md` after each campaign and pushes that commit to `origin`. The combined launcher `run_promptfix_and_cold_campaign.py` first reruns Qwen3-0.6B on the fixed prompt, then runs COLD-on mixed INT8/INT4 for both models under `experiments/results/promptfix_cold`. `--with-temperature` adds 12 jobs for both models on all-hot, mixed INT8, and mixed INT4 at temperatures 0.0 and 0.7 under `experiments/results/promptfix_temp`. Those mixed jobs use WARM pool 1024 and leave COLD off. `--with-branches` adds a fixed-prompt sweep of `feature/cold-cpu-restore`, `feature/shared-warm-prefix`, `feature/overlap-demotion`, and `feature/recency-window` for both models, using mixed INT8, mixed INT4, and all-hot at WARM pool 1024 with COLD off. Those jobs write new `*_promptfix_branches` directories and overlay the current fixed-prompt harness onto each feature-branch worktree. `--push-results` on that wrapper commits finished JSON, matching logs, and `SUMMARY.md` after newly finished jobs.

Feature-branch engines are selected by checking out that branch before launching the same harnesses. `--kv-cache-hot-recency-window-blocks` still exists only on `feature/recency-window`. COLD is enabled on this checkout with `--cold-pool-blocks` or `HKV_COLD_POOL_BLOCKS`.

The COLD-enabled GSM8K campaign is prepared, not started, with:

```bash
conda activate vllm024
cd /home/shani.dayan/kv_cache_project
PYTHONPATH=$PWD python experiments/scripts/run_cold_campaign.py \
  --dry-run --account proj-27w --exclude lambda2 --constraint gpu_mem:12GB \
  --max-parallel-jobs 3 \
  --results-root /home/shani.dayan/kv_cache_project/experiments/results
```

The launcher uses this `main` checkout, mixed INT8 and mixed INT4, WARM pools 512, 1024, and 1536, COLD pool 1024, and the original thresholds `0.70/0.55` on Qwen3-0.6B and Qwen3-1.7B. Omit `--dry-run` only when you intend to allocate GPUs. Results go to `experiments/results/gsm8k_multiturn_cold_enabled_*`. After each run, check the engine log for `HKV COLD metrics` (`spilled_blocks`, `restored_blocks`, `dropped_cold_blocks`, and scheduler `host_full_abort_sessions`).

## Repository map

| Path | Contents |
| --- | --- |
| [`external/vllm/`](external/vllm) | Modified vLLM scheduler, KV manager, GPU worker, migration code, and Triton attention |
| [`experiments/scripts/run_qwen_bailian_replay.py`](experiments/scripts/run_qwen_bailian_replay.py) | Paired trace replay, persistent budget derivation, metrics and validation |
| [`experiments/scripts/run_hkv_gsm8k_resume_quality.py`](experiments/scripts/run_hkv_gsm8k_resume_quality.py) | Two-turn GSM8K resume-quality experiment and WARM-read evidence |
| [`experiments/scripts/run_gsm8k_multiturn_replay.py`](experiments/scripts/run_gsm8k_multiturn_replay.py) | Timed multi-turn GSM8K replay used by later harness sweeps |
| [`experiments/scripts/run_multiturn_branch_sweep.py`](experiments/scripts/run_multiturn_branch_sweep.py) | Branch and KV-mode sweep orchestrator |
| [`experiments/scripts/run_cold_campaign.py`](experiments/scripts/run_cold_campaign.py) | Parallel COLD-enabled mixed INT8/INT4 campaign launcher |
| [`experiments/scripts/run_promptfix_and_cold_campaign.py`](experiments/scripts/run_promptfix_and_cold_campaign.py) | Qwen3-0.6B prompt-fix matrix, then COLD-on mixed runs for both models; optional branch-sweep and temperature jobs |
| [`experiments/scripts/run_cold_enabled_campaigns.py`](experiments/scripts/run_cold_enabled_campaigns.py) | Older sequential COLD campaign wrapper |
| [`experiments/scripts/qwen_bailian_trace.py`](experiments/scripts/qwen_bailian_trace.py) | Trace parsing and session construction |
| [`experiments/tests/`](experiments/tests) | Experiment and replay tests |
| [`experiments/notebooks/`](experiments/notebooks) | Exploratory analyses and evaluation notebooks |
| [`experiments/hkv_pressure_study/`](experiments/hkv_pressure_study) | Pressure-study notebooks, plots, and 100-question GSM8K tables |
| [`docs/hierarchical_kv_cache.md`](docs/hierarchical_kv_cache.md) | Implementation-level guide for the `main` pressure policy |

## Limitations

The prototype runs on one GPU, with tensor, pipeline, and data parallel sizes of one. Mixed attention is implemented on the Triton backend. The WARM pool has a fixed size after the first demotion. HOT and WARM stay on the GPU. Optional COLD slots live in pinned host memory and are copied back to WARM before attention. Shared prefix blocks stay HOT, and demotion quantizes on the current CUDA stream.

When both All-HOT and Mixed exceed capacity, neither completes the full Bailian trace. The quality experiment and the capacity replay answer different questions: replay inputs are deterministically reconstructed from trace hashes and do not measure natural-language answer quality. The GSM8K sample is limited to 100 questions and a 512-token output cap.

The documented baseline tables measure All-HOT against Mixed INT8. Packed INT4 WARM and optional COLD spill are implemented on `main`. The remaining unmerged branches add shared WARM prefixes, overlapped demotion, and a HOT recency window. Those extensions still share the single-GPU Triton scope, and they do not yet have analyzed result tables in this README. Extending the design to other attention backends, distributed execution, and a resized WARM pool remains future work.
