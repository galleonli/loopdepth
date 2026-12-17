# Reproduction

How to rebuild the tables from the records, which engine builds were measured, and how the measurement clients were run.

## Engine builds

Stages 9 and 10 measure the change proposed in the vLLM RFC: per-loop KV is allocated only for the loops a request runs.

| Branch | Head | Contents |
|---|---|---|
| [`loopdepth-kv`](https://github.com/galleonli/vllm/tree/loopdepth-kv) | `14a183e6789e654d3db15035c7377b74d83fc20a` | vllm-project/vllm#70924 (two commits, unchanged) and the change, on main `ae5ded6f5d6324627bd779c500eb228b8001d22a` |
| [`loopdepth-dory`](https://github.com/galleonli/vllm/tree/loopdepth-dory) | `a43f9628c8a0a89107f646251aaf39935556e703` | `loopdepth-kv`, then vllm-project/vllm#63150's commit cherry-picked with its author and message, then the change for Dory |

Setup: one RTX PRO 6000 Blackwell Max-Q 96 GB. Models: `thinkingmachines/TML-d24-varloop-research` at `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d` and `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` at `ee517dd388a9b348890ae1e00dacc5eb4d0c750d`.

- TML servers run with `--hf-overrides '{"text_config": {"loop_max_passes": 5}}'` and requests set `"vllm_xargs": {"loops": n}`.
- Dory servers run with `--hf-overrides '{"n_recurrent_loops": 2, "max_recurrent_loops": 4, "recurrent_kv_cache_mode": "per_loop"}' --reasoning-parser nemotron_v3` and requests set `"vllm_xargs": {"loops": n}`.
- With #70924's CUDA graph hook, Dory needs `VLLM_USE_BREAKABLE_CUDAGRAPH=1` outside batch-invariant mode.

Records are in `records/stage9/part3a`, `records/stage9/part3b` and `records/stage10/`. Service logs and billing are not included. The scripts in `measurements/stage10/` are the clients used for the runs.

### Commit names

The records name engine commits by the hashes they had on the development branch. The public branch `loopdepth` carries the same file trees under the hashes below; only the commit messages differ.

| In the records | On `loopdepth` | Change |
|---|---|---|
| `8d24c59a59` | `6a71357155d6ca7393a2a4ee24095ce0466e6fd2` | c1: per-request loop count |
| `540451af22` | `50effee742414af7f4805aa05212fb1e09c9221e` | c2: per-pass KV groups |
| `9ca1116fc6` | `c79804644132f3be98b26274eb1347b87d5ac7eb` | c3: CUDA graphs per count, kernel warm-up |
| `8c47589c52` | `45a9b3575561da1813370212ba72da4c71a57692` | c4: prefix reuse across counts |
| `6363843e5b` | `258ca7527bab39b7692cffbceb8e796166293fff` | c5: mixed-count decode |

All measurements were taken at c5. The five commits after it on `loopdepth` add unit tests, one fix to the default count, two start-up checks and lint fixes; they were not part of the measured build.

## Rebuilding tables and figures

To rebuild the tables from the distributed records and redraw Figure 2, run these commands from the repository root with Python 3.12. The table scripts update the corresponding CSVs in place. Service-wide scheduler and worker traces include warm-up and measured steps. Trial extracts may contain the same steps. The historical engine measurements precede the release corrections after `6363843e5b`.

```sh
python -m pip install pyarrow==26.0.1 pandas matplotlib
for stage in stage6 stage6b stage7 stage7b stage8 stage9; do
    python "measurements/$stage/report.py"
done
python figures/fig2-step-time.py
```

Run the other plotting scripts individually, for example `python figures/fig1-throughput.py`. The following commands describe the earlier measurement runs.

Use an isolated Linux GPU environment for inference. The historical serving stack used Python 3.12, the vLLM wheel for `e83c9daa25`, Torch 2.14.0+cu130, Transformers 5.24.1 and PyArrow 26.0.1. The Transformers baseline used Torch 2.8.0+cu128, Transformers 5.24.1 and Accelerate 1.16.0. Use a separate environment for that baseline. The static routing test and all four plotting scripts run on CPU.

From the repository root, set `PYTHONPATH="$PWD/measurements/baseline"` and set `HF_HOME` to the model and dataset cache. Run commands below from the directory named in each section. Run the baseline noise calculation first with `--out "$RUN_DATA"`. Set `WINDOWS_PARQUET="$RUN_DATA/noise.parquet"` in subsequent services. The 200 input windows are regenerated from the pinned WikiText and HumanEval sources by `stage1_common.py`.

For patched services, use the matching source revision in the [engine repository](https://github.com/galleonli/vllm/tree/loopdepth). Export the changed `vllm/` files relative to `e83c9daa25`. Run `overlay.py CHANGED_FILES DESTINATION` using the pinned wheel environment, then set `LOOPDEPTH_OVERLAY` to the resulting import tree. For mixed-decode comparisons set `PREFIX_OVERLAY` and `STAGE5_OVERLAY` to the prefix-reuse and merged-decode trees respectively. Set `WORKER_LOGITS_DIR` to the scratch directory used for fixed-batch tensors. Set `VLLM_CHECKOUT` to the engine source checkout for the CPU routing test.

For quality measurements, set `BENCHMARK_DATA` to a private external data directory and `JUDGE_ROOT` to a dedicated empty directory. The judge uses Linux chroot, seccomp, an unprivileged child, timeouts, system Python 3.12, NumPy and sortedcontainers. Run `bash prepare_judge.sh` as root on the dedicated Linux judge host. Run `fetch_quality.py` and then `quality_data.py prepare` for the pinned LiveCodeBench and MATH inputs. The script `reference_programs.py` collects published judging controls. Set the following external inputs to reproduce the original fixed dialogue examples and supplementary reference checks. Raw benchmark content is not distributed in this artifact.

| Environment variable | Input | SHA-256 of original file |
|---|---|---|
| `CODE_EXAMPLES_JSON` | JSON array of role/content messages used in the shared code prefix | `ce8a916afd9004faa18da07b4daf001aede370cdf6a67808c96ddd6acf0bad0a` |
| `LCB_ABC_CONTROL` | Python control for abc368_g | `f0c1d8ea4640aee5bcfaf173afbeae82a1455320b2669fecd44d1ee9e0b66690` |
| `LCB_EXTRA_CONTROL` | Supplementary Python control used for IDs 3478, 3527 and 3763 | `30806fb791fd93def8ee0a9a7feb898788679fe913237ed3435ce965d216dacf` |

### measurements/baseline

Stage 1. Transformers 5.24.1 for forced replay. The fixed serving benchmark uses `e83c9daa25`.

| Script | Measurement or role | Invocation |
|---|---|---|
| [stage1_agreement.py](../measurements/baseline/stage1_agreement.py) | Teacher-forced next-token scores and pass-count agreement at fixed batch size eight. | `python stage1_agreement.py --out "$RUN_DATA"` |
| [stage1_cache.py](../measurements/baseline/stage1_cache.py) | Switch the pass count between the two 128-token chunks without changing model code. | `python stage1_cache.py --out "$RUN_DATA"`, then repeat with --pairs. |
| [stage1_common.py](../measurements/baseline/stage1_common.py) | Shared inputs, model loading, and per-position metrics for the TML measurements. | Imported by the three forced-replay clients. |
| [stage1_noise.py](../measurements/baseline/stage1_noise.py) | Three-pass repeatability and batch-size noise on fixed prefixes. | `python stage1_noise.py --out "$RUN_DATA"` |
| [stage1_speed.py](../measurements/baseline/stage1_speed.py) | Run the fixed-depth serving measurements on an idle Blackwell GPU. | `python stage1_speed.py --out "$RUN_DATA" --depth 3` |

### measurements/request-depth

Stage 2. Fixed control `e83c9daa25` and per-request depth `8d24c59a59`.

| Script | Measurement or role | Invocation |
|---|---|---|
| [allocation_probe.py](../measurements/request-depth/allocation_probe.py) | Read actual allocated block IDs from the scheduler after the 1000-token prefill. | Loaded by the corresponding allocator or performance client. |
| [compare.py](../measurements/request-depth/compare.py) | Compare only identical prompt positions or the first mismatch on a shared decode prefix. | `python compare.py` |
| [correctness.py](../measurements/request-depth/correctness.py) | Collect paired token rankings from fixed servers and one mixed-depth server. | `python correctness.py` |
| [jitter.py](../measurements/request-depth/jitter.py) | Reproduce the original C32 load and record admission, scheduling and client timings. | `python jitter.py --stacks` |
| [jitter_summary.py](../measurements/request-depth/jitter_summary.py) | Match client TTFT intervals to wall-clock samples of the engine's main thread. | `python jitter_summary.py` |
| [overlay.py](../measurements/request-depth/overlay.py) | Assemble a patched import tree on the GPU host using the pinned wheel's binaries. | `python overlay.py CHANGED_FILES DESTINATION` |
| [performance.py](../measurements/request-depth/performance.py) | Time single/dual services on the same GPU, after the full correctness comparison. | `python performance.py` |
| [serving.py](../measurements/request-depth/serving.py) | Shared service startup and fixed stage-1 token windows. Run on the GPU host. | Imported by the clients in this directory. |
| [stack_probe_worker.py](../measurements/request-depth/stack_probe_worker.py) | Sample the original engine after startup in the dedicated C32 diagnostic. | Loaded by jitter.py --stacks. |
| [timing.py](../measurements/request-depth/timing.py) | Measure client-visible latency using streamed token IDs. | Imported by performance.py and the jitter clients. |

### measurements/graphs-allocation

Stage 2b. Fixed control `e83c9daa25`, prior engine `8d24c59a59`, final engine `9ca1116fc6`. The graph-only and subsequent kernel-warm-up runs measured separate historical builds. The clean history combines both changes in `9ca1116fc6`; this hash identifies their implementation, while the two original measurements retain their separate labels.

| Script | Measurement or role | Invocation |
|---|---|---|
| [allocation_probe.py](../measurements/graphs-allocation/allocation_probe.py) | Read actual allocated block IDs from the scheduler after the 1000-token prefill. | Loaded by the corresponding allocator or performance client. |
| [allocator.py](../measurements/graphs-allocation/allocator.py) | Measure the scheduler's physical block ownership for identical 1000-token prompts. | `python allocator.py --cap 3` |
| [bench.py](../measurements/graphs-allocation/bench.py) | Stage 2b comparisons, reusing the stage 2 clients and the original TML token IDs. | `python bench.py baseline` |
| [jit_ab.py](../measurements/graphs-allocation/jit_ab.py) | Isolate SM120 expert JIT changes with identical graphs and unsplit KV storage. | `python jit_ab.py GRAPH_ONLY_OVERLAY PREWARM_OVERLAY` |
| [probe.py](../measurements/graphs-allocation/probe.py) | Count host-side Triton specializations and trace the first execution of each expert plan. | Loaded by bench.py during service startup. |
| [serving.py](../measurements/graphs-allocation/serving.py) | Shared service startup and fixed stage-1 token windows. Run on the GPU host. | Imported by the clients in this directory. |

### measurements/prefix-cache

Stage 3. Prefix reuse `8c47589c52`, fixed control `e83c9daa25`, previous off baseline `9ca1116fc6`.

| Script | Measurement or role | Invocation |
|---|---|---|
| [coding.py](../measurements/prefix-cache/coding.py) | Generate and score the two fixed test sets on the Linux GPU host. | `python coding.py grade-references`, then run. |
| [common.py](../measurements/prefix-cache/common.py) | Stage 3 service startup, fixed token windows, measurements and tabular output. | Imported by the prefix-cache clients. |
| [compare_off.py](../measurements/prefix-cache/compare_off.py) | Compare the bounded, cached suffix scores with the preceding off implementation. | `python compare_off.py` |
| [judge.py](../measurements/prefix-cache/judge.py) | Run a single benchmark test in a timed, unprivileged child on the GPU host. | Invoked by coding.py in an isolated subprocess. |
| [part1.py](../measurements/prefix-cache/part1.py) | Serial token-ranking checks for a fixed-depth or request-depth service. | `python part1.py original`, then patched and compare. |
| [part3_cache.py](../measurements/prefix-cache/part3_cache.py) | Measure prefix-cache ownership and score the last 128 causal positions. | `python part3_cache.py suffix --mode full` |
| [pool_probe.py](../measurements/prefix-cache/pool_probe.py) | Log allocator occupancy after each scheduling step in the prefix benchmark. | Loaded by workload.py. |
| [prefix_probe.py](../measurements/prefix-cache/prefix_probe.py) | Trace physical prefix hits and allocated pages during isolated requests. | Loaded by part3_cache.py. |
| [prepare_judge.sh](../measurements/prefix-cache/prepare_judge.sh) | Prepare the isolated Python filesystem for benchmark tests. | `bash prepare_judge.sh` |
| [workload.py](../measurements/prefix-cache/workload.py) | Stage 3 mixed-depth and shared-prefix serving workloads on the GPU host. | `python workload.py mixed single dual` |

### measurements/serving-quality

Stage 4. All services use `8c47589c52`. Fixed-depth controls use the model override.

| Script | Measurement or role | Invocation |
|---|---|---|
| [boundary_check.py](../measurements/serving-quality/boundary_check.py) | Compare prefix lookup after generating and prefilling the identical token IDs. | `python boundary_check.py` |
| [diagnose_dual.py](../measurements/serving-quality/diagnose_dual.py) | Recheck a >20% dual-service discrepancy with the preceding phase's client lanes. | `python diagnose_dual.py` |
| [export_logs.py](../measurements/serving-quality/export_logs.py) | Pair native service telemetry with CSV and Parquet after the services exit. | `python export_logs.py` |
| [fetch_quality.py](../measurements/serving-quality/fetch_quality.py) | Fetch pinned public test data and independent published judging controls on Linux. | `python fetch_quality.py` |
| [lcb_judge.py](../measurements/serving-quality/lcb_judge.py) | Run a single benchmark test in a timed, unprivileged child on the GPU host. | Invoked by quality_data.py in an isolated subprocess. |
| [logging_cost.py](../measurements/serving-quality/logging_cost.py) | Compare the native scheduler to the step-logging scheduler in separate services. | Run `python -c "import logging_cost; logging_cost.run()"`. |
| [part1.py](../measurements/serving-quality/part1.py) | Four serving layouts with common open-loop arrivals and closed-loop clients. | `python part1.py` |
| [part2.py](../measurements/serving-quality/part2.py) | Two-turn sessions with identical token histories up to the depth switch. | `python part2.py` |
| [part3.py](../measurements/serving-quality/part3.py) | Run preregistered depth comparisons, preserving full output and scoring each final answer. | `python part3.py formal` |
| [probes.py](../measurements/serving-quality/probes.py) | Read-only scheduler and Triton instrumentation for the stage four services. | Loaded by services.py or stage5_service.py. |
| [quality_data.py](../measurements/serving-quality/quality_data.py) | Freeze eligible problems and validate pinned reference answers independently of TML. | `python quality_data.py math --limit 150` |
| [services.py](../measurements/serving-quality/services.py) | Launch every service from the pinned overlay and apply the common warm-up gate. | Imported by the serving and quality clients. |

### measurements/merged-decode

Stage 5. Dialogue, suffix, code-quality and reference controls use `8c47589c52`. Fixed-batch checks, service checks and throughput use `6363843e5b`, with `8c47589c52` as the prefix regression control.

| Script | Measurement or role | Invocation |
|---|---|---|
| [code_quality.py](../measurements/merged-decode/code_quality.py) | Remote-only LiveCodeBench release_v6 pilot and scored runs. | `python code_quality.py --limit 300` |
| [dialogue.py](../measurements/merged-decode/dialogue.py) | Run Stage 4 two-turn sessions under the Stage 5 throughput warm-up gate. | `python dialogue.py` |
| [export_records.py](../measurements/merged-decode/export_records.py) | Export scheduler traces as matching Parquet and size-bounded CSV shards. | `python export_records.py c` |
| [fixed_batches.py](../measurements/merged-decode/fixed_batches.py) | Read all vocabulary logits for exact worker steps; run on the GPU host. | `python fixed_batches.py fixed --depth 3` |
| [performance.py](../measurements/merged-decode/performance.py) | Closed and open workloads on the common Stage 5 build. | `python performance.py` |
| [reference_programs.py](../measurements/merged-decode/reference_programs.py) | Collect accepted controls from the same pinned submissions release on the GPU host. | `python reference_programs.py` |
| [run_a.sh](../measurements/merged-decode/run_a.sh) | Run dialogue, suffix and the 20-question quality pilot. | `bash run_a.sh` |
| [run_bc.sh](../measurements/merged-decode/run_bc.sh) | Run controlled worker checks, service checks and timing in separate phases. | `bash run_bc.sh worker`, then `service`, then `performance`. |
| [service_checks.py](../measurements/merged-decode/service_checks.py) | Paired prompt/decode rankings, allocator snapshots and prefix regressions. | `python service_checks.py fixed --depth 3` |
| [stage5_probe.py](../measurements/merged-decode/stage5_probe.py) | Record scheduled token counts and physical page IDs on the engine host. | Loaded by performance.py and service_checks.py. |
| [stage5_service.py](../measurements/merged-decode/stage5_service.py) | Launch every service from the pinned overlay and apply the common warm-up gate. | Imported by the service and throughput clients. |
| [suffix.py](../measurements/merged-decode/suffix.py) | Score the same 256 next-token predictions on cold and primed long prompts. | `python suffix.py` |
| [test_segment_plan.py](../measurements/merged-decode/test_segment_plan.py) | Exercise the engine's actual replay loop using CPU graph stubs. | `python test_segment_plan.py` |
| [verify.py](../measurements/merged-decode/verify.py) | Check record pairs and section coverage on the remote host before transfer. | `python verify.py c` |
| [worker_probe.py](../measurements/merged-decode/worker_probe.py) | Exact step fixtures on an idle worker. The service is dedicated to these RPCs. | Loaded by fixed_batches.py. |
