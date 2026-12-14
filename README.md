# Variable-depth loop inference measurements

A looped LLM runs the same block of layers several times per token. This repository holds the measurements for a vLLM fork in which each request picks its own loop count. The engine changes are on the [`loopdepth`](https://github.com/galleonli/vllm/tree/loopdepth) branch of galleonli/vllm, and the per-loop KV allocation is proposed upstream in [vllm-project/vllm#71427](https://github.com/vllm-project/vllm/issues/71427).

On `thinkingmachines/TML-d24-varloop-research` with a mix of loop counts, running requests of different counts in the same decode step raises output throughput from about 435 to about 676 tokens/s, 22% above running every request at the maximum of 5 passes. Allocating per-pass KV only for the passes a request runs halves what a 2-pass request holds. Reusing the prefix cache across loop counts lowers the median time to first token of a second turn from about 850 ms to under 300 ms, and by 3.4 to 10.8 times when turns are sent one at a time with histories of 2,000 and 8,000 tokens. See [Results](#results) and [Comparison with upstream](#comparison-with-upstream).

Measurements for `thinkingmachines/TML-d24-varloop-research` at revision `91a57fe2b779bbd12c0f74d1f518cbd5b84e8d0d`. The records cover variable-depth serving, cache use and output quality, including the Mini, Qwen and Dory controls specified for individual stages. Each scored repeat has its own records.

## Directory guide

- `tables/<stage>/` contains the reported tables as CSV. Numbers follow each original report and skip administrative tables.
- `records/<stage>/` contains per-request, per-step, per-position and per-question records as available, with supporting summaries and configuration values. Subdirectories identify configurations, trials and repeats.
- `measurements/<stage>/` contains measurement clients for the earlier stages, table builders for stages 6 through 9 and the stage 10 measurement clients. `figures/` contains the plotting inputs, scripts and PDFs.

## Figures and table definitions

Each plot reads the CSV with its basename. The three additional figure CSVs summarize scored LiveCodeBench questions, scored MATH questions and the distribution of decode tokens across step types. The two quality tables retain each scored repeat separately. Decode shares pool formal repeats and divide each category’s decode tokens by the total scheduled decode tokens.

| Figure | Input, script and PDF (common basename) | Measurement |
|---|---|---|
| 1 | `fig1-throughput` | End-to-end output throughput, three repeats at concurrency 32. |
| 2 | `fig2-step-time` | [Stage 6 step times](figures/fig2-step-time.pdf). Within each trial, sort by completion time and keep pure decode steps of the target batch size that start before the previous step completes. Lines show median completion intervals in milliseconds and shading shows P10 to P90 across three trials. The CSV gives the sample size at each point. |
| 3 | `fig3-prefix-nll` | Mean next-token negative log likelihood with prefix reuse minus the cold score at the target depth. |
| 4 | `fig4-turn-ttft` | Median and 95th percentile of second-turn time to first token. |

Latency, step traces and question outcomes are stored under `records/<measurement family>/` as Parquet. Relative paths distinguish trials, repeats, warm-ups and pilot runs. A per-service trace may include steps also present in its trial extracts. Use one source for each analysis. Early timing records contain only the fields saved by the client. In the 768-token code pilot, pass/fail retains the historical two-channel grade. Final-answer presence was recovered from the saved channel boundaries, and limit hits use the pilot cap of 768. Candidate text and reference programs are external inputs. In stage 6b, the four SHA-256 fields preserve equality comparisons between paired output sequences and score arrays.

TTFT is time to first token. Output-token intervals use neighboring client arrival times where recorded. P50 and P95 denote the median and 95th percentile. KV refers to attention keys and values. Each row below describes one table.

### Stage 1

| Table | Unit of observation and calculation |
|---|---|
| [table-02](tables/baseline/table-02.csv) | Count reference positions by corpus and the BF16 spacing between the two leading scores. |
| [table-03](tables/baseline/table-03.csv) | Count top-token changes and bit-identical rows over 51,200 positions. KL divergence is summarized over the same comparison. |
| [table-04](tables/baseline/table-04.csv) | Compare split and unsplit three-pass execution against the batch-eight noise control on each set of windows. |
| [table-05](tables/baseline/table-05.csv) | For each prefill and suffix depth, report mean next-token negative log likelihood (NLL) and changed top-token counts by score-gap bin. |
| [table-06](tables/baseline/table-06.csv) | Record the native cache behavior when the suffix needs a pass absent from the prefix. |
| [table-07](tables/baseline/table-07.csv) | Report first-token and per-output-token latency in milliseconds and output throughput at the indicated concurrency. |
| [table-08](tables/baseline/table-08.csv) | Compare throughput before and after restart and between successive waves on the same service. |
| [table-09](tables/baseline/table-09.csv) | Count loaded weights, KV pool capacity and physical block size for each fixed loop depth. |
| [table-10](tables/baseline/table-10.csv) | Report the effective pool and number of blocks at the stated GPU memory fraction. |
| [table-11](tables/baseline/table-11.csv) | Average next-token NLL over the labeled positions of each corpus, separately at one through five passes. |
| [table-12](tables/baseline/table-12.csv) | Divide matching top-token predictions by the number of compared positions, split by corpus and pass count. |

### Stage 2

| Table | Unit of observation and calculation |
|---|---|
| [table-03](tables/request-depth/table-03.csv) | Compare output tokens per second across the initial run and two repeats at each depth. |
| [table-04](tables/request-depth/table-04.csv) | Compare output tokens/s for 128-request runs. The first two use the original client and the last three maintain concurrency 32. |
| [table-05](tables/request-depth/table-05.csv) | Count changed top-token predictions among scored positions and group them by the reference score gap. |
| [table-06](tables/request-depth/table-06.csv) | Count divergent requests and report their first divergence position and score-gap bin. |
| [table-07](tables/request-depth/table-07.csv) | Report TTFT for 2,000-token prompts and per-token latency for 256 input plus 64 output tokens, by service and concurrency. |
| [table-08](tables/request-depth/table-08.csv) | Count loaded weights, KV pool capacity and pool blocks for each service. |
| [table-09](tables/request-depth/table-09.csv) | Multiply the observed physical blocks by bytes per block for a 1,000-token request at each depth. |

### Stage 2b

| Table | Unit of observation and calculation |
|---|---|
| [compile-plans](tables/graphs-allocation/compile-plans.csv) | Group compilation calls and time by tile size, CTA limit and token-count range. |
| [table-02](tables/graphs-allocation/table-02.csv) | Compare service readiness time and captured graph memory before and after the change at each pass limit. |
| [table-03](tables/graphs-allocation/table-03.csv) | Compare three throughput runs with the original reruns and count the distinct full graphs replayed. |
| [table-04](tables/graphs-allocation/table-04.csv) | Compare throughput over the indicated original and modified repeats for each limit, depth and concurrency. |
| [table-05](tables/graphs-allocation/table-05.csv) | Report three throughput and first-token measurements alongside compilation counts, time and relative range. |
| [table-06](tables/graphs-allocation/table-06.csv) | Count compared positions at which any recorded output field differs. |
| [table-07](tables/graphs-allocation/table-07.csv) | Compare three throughput runs with depth-specific graphs alone and with kernel changes and warm-up. |
| [table-08](tables/graphs-allocation/table-08.csv) | Count distinct physical blocks for each pass limit and request depth and convert the count to MiB. |
| [table-09](tables/graphs-allocation/table-09.csv) | Group changed top-token predictions by the control score gap at the same position. |
| [table-10](tables/graphs-allocation/table-10.csv) | Group divergent requests by the score gap and report the median first divergence position. |
| [table-11](tables/graphs-allocation/table-11.csv) | Report TTFT, per-token latency and output throughput separately for each service, concurrency and repeat. |
| [table-12](tables/graphs-allocation/table-12.csv) | Report loaded weights, KV pool size and available physical blocks per service. |
| [wave-trials](tables/graphs-allocation/wave-trials.csv) | Keep one row per measured wave, indexed by service, depth, concurrency and repeat, with the original timing units. |

### Stage 3

| Table | Unit of observation and calculation |
|---|---|
| [table-02](tables/prefix-cache/table-02.csv) | Count positions with a different candidate ID or score bit pattern for each depth and execution path. |
| [table-03](tables/prefix-cache/table-03.csv) | Compare target and realized Poisson arrivals and the maximum submission delay per service. |
| [table-04](tables/prefix-cache/table-04.csv) | Measure output tokens per wall-clock second by scenario and service. |
| [table-05](tables/prefix-cache/table-05.csv) | Compute median and 95th-percentile TTFT and output intervals within each depth and scenario. |
| [table-06](tables/prefix-cache/table-06.csv) | Count hit, new and held blocks per cache group for the recorded source and target depths. |
| [table-07](tables/prefix-cache/table-07.csv) | Separate cache-table references from distinct physical pages to count additional references across groups. |
| [table-08](tables/prefix-cache/table-08.csv) | Count hit windows and candidate or score-bit differences at paired positions for each source and target depth. |
| [table-09](tables/prefix-cache/table-09.csv) | Compare hit counts by window and candidate IDs and score bits by position across configurations. |
| [table-10](tables/prefix-cache/table-10.csv) | Count passed questions, missing final answers, budget exhaustion and cache hits of at least 1,408 tokens within each configuration. |
| [table-11](tables/prefix-cache/table-11.csv) | Report wall-clock output throughput, hit tokens, requests with hits and peak KV use per service. |
| [table-12](tables/prefix-cache/table-12.csv) | Measure latency and cached tokens within each request depth and scenario. |

### Stage 4

| Table | Unit of observation and calculation |
|---|---|
| [table-03](tables/serving-quality/table-03.csv) | Group requests by load, system and execution depth. Latency percentiles describe requests and output gaps. Throughput covers the entire run. |
| [table-04](tables/serving-quality/table-04.csv) | Count warm-up attempts, main-thread compilations and requests taking more than one second to reach the first token. |
| [table-05](tables/serving-quality/table-05.csv) | Compare expected and measured throughput and record power, clocks and compilation during the rerun where available. |
| [table-06](tables/serving-quality/table-06.csv) | For each two-service rerun, record warm-up, long first-token waits, throughput and sampled power limits. |
| [table-07](tables/serving-quality/table-07.csv) | Compare throughput for paired off and on trials, using the off trial as the denominator. |
| [table-08](tables/serving-quality/table-08.csv) | Compare schedulers by warm-up behavior, three trial throughputs and their median. |
| [table-09](tables/serving-quality/table-09.csv) | Count scheduled steps, decode request-steps and prefill tokens for each service port and repeat. |
| [table-10](tables/serving-quality/table-10.csv) | Summarize second-turn TTFT, reusable and hit tokens per session and peak KV use across both turns. |
| [table-11](tables/serving-quality/table-11.csv) | Count warm-up trials, main-thread compilations and first-token waits above one second for dialogue configurations. |
| [table-12](tables/serving-quality/table-12.csv) | Compare actual hit tokens with the full-attention and sliding-window groups’ respective reusable ranges. |
| [table-13](tables/serving-quality/table-13.csv) | Identify dataset revisions and the sampled question sets. |
| [table-14](tables/serving-quality/table-14.csv) | Count reference answers accepted by the judge on the control set. |
| [table-15](tables/serving-quality/table-15.csv) | Count questions passing, reaching the generation cap, missing a final answer or falling below the prefix-hit threshold. |
| [table-16](tables/serving-quality/table-16.csv) | Record warm-up attempts and first-token waits before the quality runs. |
| [table-17](tables/serving-quality/table-17.csv) | Compare pass counts and missing answers at depths one and three using the recorded question totals. |

### Stage 5

| Table | Unit of observation and calculation |
|---|---|
| [table-02](tables/merged-decode/table-02.csv) | Group second-turn TTFT, hits per session and two-turn peak KV use by reuse mode, context length and depth. |
| [table-03](tables/merged-decode/table-03.csv) | Compare cold and primed next-token NLL over matched windows and positions at the target depth. |
| [table-04](tables/merged-decode/table-04.csv) | Count passed problems, absent final programs, generation-cap hits and output tokens per scored configuration. |
| [table-05](tables/merged-decode/table-05.csv) | Record pilot runtime and the linear projection to 300 questions. |
| [table-06](tables/merged-decode/table-06.csv) | Compare full-vocabulary logits at fixed worker steps, recording bit differences, maximum absolute difference and changed top tokens. |
| [table-07](tables/merged-decode/table-07.csv) | Compare mixed-depth logits and top tokens to the original batch-size control at paired positions. |
| [table-08](tables/merged-decode/table-08.csv) | Count input groups exceeding the depth-three control and give their zero-based indices. |
| [table-09](tables/merged-decode/table-09.csv) | Count differences in top tokens, top-two IDs and logprob bits at paired service positions. |
| [table-10](tables/merged-decode/table-10.csv) | Count nonempty block-table entries and actual block IDs for each request depth and minimum group depth. |
| [table-11](tables/merged-decode/table-11.csv) | Record warm-up attempts, final main-thread compilation count and the relative throughput change over the last two attempts. |
| [table-12](tables/merged-decode/table-12.csv) | Calibrate open arrival rates to 50% and 85% of all-max throughput at fixed concurrency. |
| [table-13](tables/merged-decode/table-13.csv) | Report first-token and inter-token latency by depth. Throughput is measured across the entire trial. |
| [table-14](tables/merged-decode/table-14.csv) | Compare the ratio of median throughputs across three repeats with the fixed-concurrency target. |
| [table-15](tables/merged-decode/table-15.csv) | Count pure decode steps and mixed-depth steps across three trials. Average the active tokens separately for each loop pass. |
| [table-16](tables/merged-decode/table-16.csv) | Record readiness seconds, numbers of full and piecewise graphs, and graph capture memory per service. |
| [table-17](tables/merged-decode/table-17.csv) | Subtract each startup control from its merged service for time, number of full graphs and capture memory. |

### Stage 6

| Table | Unit of observation and calculation |
|---|---|
| [table-04](tables/stage6/table-04.csv) | Count passed, failed, skipped and errored unit tests from the final pytest line for each clean commit. |
| [table-05](tables/stage6/table-05.csv) | Report median, minimum and maximum whole-trial output tokens/s for each fixed-concurrency configuration. |
| [table-06](tables/stage6/table-06.csv) | Across repeats, count pure decode steps with deep request labels and those executing the deeper pass count. |
| [table-07](tables/stage6/table-07.csv) | Pool three trials within depth and batch size. Select pure decode steps overlapping the preceding step and compute percentiles of successive completion intervals in milliseconds. |
| [table-08](tables/stage6/table-08.csv) | Compare original and clipped token-length percentiles and the number of clipped rows in the 480-request sample. |
| [table-09](tables/stage6/table-09.csv) | Scale each mix’s all-max request throughput at concurrency 32 by 0.50 and 0.85 to set arrival rates. |
| [table-10](tables/stage6/table-10.csv) | Summarize whole-trial output tokens/s for each system, mix and Azure-length load. |
| [table-11](tables/stage6/table-11.csv) | Record patch conflicts and unit-test counts for the follow-up overlay. |
| [table-12](tables/stage6/table-12.csv) | List planned and observed service runs and paired-request denominators for each version. |
| [table-13](tables/stage6/table-13.csv) | List planned and observed request pairs for each serving configuration. A pair requires both service runs. |
| [table-14](tables/stage6/table-14.csv) | Count differing token IDs, logprob bits and greedy choices at corresponding Mini prompt and decode positions. |
| [table-15](tables/stage6/table-15.csv) | Summarize Mini output tokens/s across repeats at each concurrency. |
| [table-16](tables/stage6/table-16.csv) | Divide the median Mini clean throughput by the median stock throughput at the same concurrency. |
| [table-17](tables/stage6/table-17.csv) | Record model sampling settings and maximum generated tokens per question. |
| [table-18](tables/stage6/table-18.csv) | Identify the question sets, pinned revisions and scoring rules used for each quality workload. |
| [table-19](tables/stage6/table-19.csv) | Count questions passing, lacking a final answer or reaching the cap, and sum output tokens per depth and repeat. |
| [table-20](tables/stage6/table-20.csv) | Summarize Dory whole-trial throughput by mix, system and load. |
| [table-21](tables/stage6/table-21.csv) | Identify the model implementation, precision and attention backend used for cache replay. |
| [table-22](tables/stage6/table-22.csv) | Compare cold and measured mean NLL and differing top tokens on the final 256 prediction positions per window. |

### Stage 6b

| Table | Unit of observation and calculation |
|---|---|
| [table-02](tables/stage6b/table-02.csv) | Pair requests by question and copy across two launches. Compare hashes of the four token and score arrays within the first launch’s hit and miss groups. |
| [table-03](tables/stage6b/table-03.csv) | Count distinct physical blocks for a 1,000-token request and multiply by block size. Throughput uses three 256-request runs at each concurrency. |
| [table-04](tables/stage6b/table-04.csv) | Count question outcomes and generated tokens separately for each dataset and scored repeat at depth three. |
| [table-05](tables/stage6b/table-05.csv) | Average NLL over the 256 prediction positions per window. Compare top tokens against same-depth cold execution with cache sharing disabled. |
| [table-06](tables/stage6b/table-06.csv) | Pair cold per-loop and last-loop reuse at the same depth. Report mean NLL and different top tokens over the matched windows. |

### Stage 7

| Table | Unit of observation and calculation |
|---|---|
| [table-02](tables/stage7/table-02.csv) | Count pytest outcomes for each engine from JUnit test cases, retaining teardown errors. |
| [table-03](tables/stage7/table-03.csv) | List test identifiers whose reported outcomes differ or which occur in only one suite. |
| [table-04](tables/stage7/table-04.csv) | Report completed requests, errors, preemption delta, output throughput and sampled KV usage per system and repeat. |
| [table-05](tables/stage7/table-05.csv) | Calculate first-token and inter-token P50 and P95 within each trial’s request-depth label. |
| [table-06](tables/stage7/table-06.csv) | Count completed two-turn sessions, second-turn hits and hit tokens at each pool size. Time to first token uses second-turn requests. |
| [table-07](tables/stage7/table-07.csv) | Report the median, minimum and maximum output tokens/s over three runs by depth mixture and concurrency. |
| [table-08](tables/stage7/table-08.csv) | Count pure decode steps by the number of distinct active depths and pool the three repeats. |
| [table-09](tables/stage7/table-09.csv) | Compare top-two IDs and logprob bits at matched prompt and decode positions. Count generated-token differences where both outputs exist. |
| [table-10](tables/stage7/table-10.csv) | Compare three stock and three clean throughput runs. Divide the clean median by the stock median at each concurrency. |

### Stage 7b

| Table | Unit of observation and calculation |
|---|---|
| [table-02](tables/stage7b/table-02.csv) | Compare the two ranked logprob bit patterns at 2,048 matched prompt positions per launch pair. A dash denotes an unavailable comparison. |
| [table-03](tables/stage7b/table-03.csv) | Count differing generated token IDs at 512 corresponding decode positions per launch pair. |
| [table-04](tables/stage7b/table-04.csv) | Count compiled bytes and cache-file bytes separately. Report median duration over the eight single-request prefill steps where available. |
| [table-05](tables/stage7b/table-05.csv) | Use the same 480 requests per launch. Report whole-run throughput, overlap-adjusted step times, prefill time share and latency percentiles within each label. |
| [table-06](tables/stage7b/table-06.csv) | Pool pure decode steps within each merged launch and count distinct active depths per step. |
| [table-07](tables/stage7b/table-07.csv) | Report three 512-request Qwen throughput trials per launch and the median step duration for pure decode steps with 32 requests. |
| [table-08](tables/stage7b/table-08.csv) | Pool nine trial throughputs per engine and divide the clean median by the stock median. |

### Stage 8

| Table | Unit of observation and calculation |
|---|---|
| [table-02](tables/stage8/table-02.csv) | Use the same 480 requests per launch. Measure readiness from process creation, TTFT from submission, output gaps from arrivals, and step times after accounting for overlap. |
| [table-03](tables/stage8/table-03.csv) | Split completed requests by assigned depth. Each cell gives TTFT P50 and P95 followed by inter-token P50 and P95 in milliseconds. |
| [table-04](tables/stage8/table-04.csv) | Keep the two interrupted c1 launches separate, reporting readiness time, completed requests and the last completed operation. |
| [table-05](tables/stage8/table-05.csv) | Multiply allocated blocks by block size. Align the first and last token arrival to allocator events and show both bounds when an allocation is in progress. |
| [table-06](tables/stage8/table-06.csv) | Group second turns by matching or differing depth labels. Count requests, hits and cached tokens and summarize TTFT in each group. |
| [table-07](tables/stage8/table-07.csv) | Measure forward latency in five groups of 20 replays. Report individual and group-median ranges, GPU activity span, summed activity, pre-forward time and call count. |
| [table-08](tables/stage8/table-08.csv) | For batch size 1, rank kernel groups by signed duration difference between five and two passes. The final row totals all groups. |
| [table-09](tables/stage8/table-09.csv) | Use the same signed duration difference and all-group total for batch size 3. |
| [table-10](tables/stage8/table-10.csv) | Use the same signed duration difference and all-group total for batch size 8. |
| [table-11](tables/stage8/table-11.csv) | Use the same signed duration difference and all-group total for batch size 32. |

### Stage 9

| Table | Unit of observation and calculation |
|---|---|
| [table-01](tables/stage9/table-01.csv) | One row per launch. Sort all steps by start time and subtract the later of each step’s start and the preceding step’s end from its end. Report the median in milliseconds for steps with zero prefill tokens and exactly 32 decode requests, together with request counts, whole-run output tokens/s and total main-thread compilation seconds during the load. |
| [table-02](tables/stage9/table-02.csv) | Part 3a. #70924 at 464e3b0e0c and `loopdepth-kv` on the stage 8 load (480 requests, 32 concurrent). One row per launch, with the median pure-decode step at 32 requests computed as in table-01. |
| [table-03](tables/stage9/table-03.csv) | Part 3a. One request at a time, maximum 5 passes. Allocator blocks times the physical block stride. `decoding_mib_20ms_before_free` is the usage after the last allocator call that completed 20 ms before the request's blocks were freed. |
| [table-04](tables/stage9/table-04.csv) | Part 3b. 16 GiB KV pool, 64 requests of 4,000 prompt tokens, 32 concurrent clients. Group A: all requests at 2 passes. Group B: passes 1 to 5 in the ratio 1:2:6:2:1. Running, waiting and KV usage sampled once per second from `/metrics`. |

### Stage 10

| Table | Unit of observation and calculation |
|---|---|
| [table-01](tables/stage10/table-01.csv) | TML, #70924 (01-p2, 03-p2) against `loopdepth-kv` (02-k). 40 prompts of 256 tokens, 8 per loop count from 1 to 5, 64 greedy output tokens. `batch`: all 40 in one offline `generate` call. `serial`: one call per prompt. Top-5 logprobs are compared as IEEE 754 binary64 bit patterns. |
| [table-02](tables/stage10/table-02.csv) | Lines added and removed per file: `d1` is #63150's commit cherry-picked onto `loopdepth-kv`, `d2` is `loopdepth-dory`. |
| [table-03](tables/stage10/table-03.csv) | Dory with `VLLM_BATCH_INVARIANT=1`. 40 prompts, 10 per loop count from 1 to 4, 64 greedy output tokens. `fixedN` servers start with `n_recurrent_loops=N` on the unmodified base and receive only their 10 prompts. `serial`: one request at a time. `simultaneous`: all requests at once. Bits compared as in table-01. |
| [table-04](tables/stage10/table-04.csv) | Dory, 128 requests of 1,000 prompt tokens and 128 output tokens, loops 1 to 4 in the ratio 4:1:1:1, 32 concurrent, 32 GiB KV pool. Step time as in stage 9 table-01. |
| [table-05](tables/stage10/table-05.csv) | Dory, one request at a time, maximum 4 loops. Usage computed as in stage 9 table-03. |
| [table-06](tables/stage10/table-06.csv) | Dory, KV pool of 4 times the peak of one 4,000-token request on `d1`, 64 requests of 4,000 prompt tokens, 32 concurrent clients. Group A: all at 1 loop. Group B: loops 1 to 4 in the ratio 4:1:1:1. Sampling as in stage 9 table-04. |
| [table-07](tables/stage10/table-07.csv) | `loopdepth-dory` with `VLLM_GPU_SYNC_CHECK=error`, first 64 requests of the table-04 load. |
| [table-08](tables/stage10/table-08.csv) | For every pair in table-03 that is not identical, the first output position (from 0) where tokens or top-5 bits differ. |

### Service review

| Table | Unit of observation and calculation |
|---|---|
| [table-01](tables/review/table-01.csv) | For each launch, count successes and errors among the initial 256 requests, then completions, deliberate disconnects and errors among 32 streaming requests. KV usage is reported separately for the two segments. |

## KV sized by each request's loop count (stages 9 and 10)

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

## Commit names

The records name engine commits by the hashes they had on the development branch. The public branch `loopdepth` carries the same file trees under the hashes below; only the commit messages differ.

| In the records | On `loopdepth` | Change |
|---|---|---|
| `8d24c59a59` | `6a71357155d6ca7393a2a4ee24095ce0466e6fd2` | c1: per-request loop count |
| `540451af22` | `50effee742414af7f4805aa05212fb1e09c9221e` | c2: per-pass KV groups |
| `9ca1116fc6` | `c79804644132f3be98b26274eb1347b87d5ac7eb` | c3: CUDA graphs per count, kernel warm-up |
| `8c47589c52` | `45a9b3575561da1813370212ba72da4c71a57692` | c4: prefix reuse across counts |
| `6363843e5b` | `258ca7527bab39b7692cffbceb8e796166293fff` | c5: mixed-count decode |

All measurements were taken at c5. The five commits after it on `loopdepth` add unit tests, one fix to the default count, two start-up checks and lint fixes; they were not part of the measured build.

## Reproduction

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
| [stage1_agreement.py](measurements/baseline/stage1_agreement.py) | Teacher-forced next-token scores and pass-count agreement at fixed batch size eight. | `python stage1_agreement.py --out "$RUN_DATA"` |
| [stage1_cache.py](measurements/baseline/stage1_cache.py) | Switch the pass count between the two 128-token chunks without changing model code. | `python stage1_cache.py --out "$RUN_DATA"`, then repeat with --pairs. |
| [stage1_common.py](measurements/baseline/stage1_common.py) | Shared inputs, model loading, and per-position metrics for the TML measurements. | Imported by the three forced-replay clients. |
| [stage1_noise.py](measurements/baseline/stage1_noise.py) | Three-pass repeatability and batch-size noise on fixed prefixes. | `python stage1_noise.py --out "$RUN_DATA"` |
| [stage1_speed.py](measurements/baseline/stage1_speed.py) | Run the fixed-depth serving measurements on an idle Blackwell GPU. | `python stage1_speed.py --out "$RUN_DATA" --depth 3` |

### measurements/request-depth

Stage 2. Fixed control `e83c9daa25` and per-request depth `8d24c59a59`.

| Script | Measurement or role | Invocation |
|---|---|---|
| [allocation_probe.py](measurements/request-depth/allocation_probe.py) | Read actual allocated block IDs from the scheduler after the 1000-token prefill. | Loaded by the corresponding allocator or performance client. |
| [compare.py](measurements/request-depth/compare.py) | Compare only identical prompt positions or the first mismatch on a shared decode prefix. | `python compare.py` |
| [correctness.py](measurements/request-depth/correctness.py) | Collect paired token rankings from fixed servers and one mixed-depth server. | `python correctness.py` |
| [jitter.py](measurements/request-depth/jitter.py) | Reproduce the original C32 load and record admission, scheduling and client timings. | `python jitter.py --stacks` |
| [jitter_summary.py](measurements/request-depth/jitter_summary.py) | Match client TTFT intervals to wall-clock samples of the engine's main thread. | `python jitter_summary.py` |
| [overlay.py](measurements/request-depth/overlay.py) | Assemble a patched import tree on the GPU host using the pinned wheel's binaries. | `python overlay.py CHANGED_FILES DESTINATION` |
| [performance.py](measurements/request-depth/performance.py) | Time single/dual services on the same GPU, after the full correctness comparison. | `python performance.py` |
| [serving.py](measurements/request-depth/serving.py) | Shared service startup and fixed stage-1 token windows. Run on the GPU host. | Imported by the clients in this directory. |
| [stack_probe_worker.py](measurements/request-depth/stack_probe_worker.py) | Sample the original engine after startup in the dedicated C32 diagnostic. | Loaded by jitter.py --stacks. |
| [timing.py](measurements/request-depth/timing.py) | Measure client-visible latency using streamed token IDs. | Imported by performance.py and the jitter clients. |

### measurements/graphs-allocation

Stage 2b. Fixed control `e83c9daa25`, prior engine `8d24c59a59`, final engine `9ca1116fc6`. The graph-only and subsequent kernel-warm-up runs measured separate historical builds. The clean history combines both changes in `9ca1116fc6`; this hash identifies their implementation, while the two original measurements retain their separate labels.

| Script | Measurement or role | Invocation |
|---|---|---|
| [allocation_probe.py](measurements/graphs-allocation/allocation_probe.py) | Read actual allocated block IDs from the scheduler after the 1000-token prefill. | Loaded by the corresponding allocator or performance client. |
| [allocator.py](measurements/graphs-allocation/allocator.py) | Measure the scheduler's physical block ownership for identical 1000-token prompts. | `python allocator.py --cap 3` |
| [bench.py](measurements/graphs-allocation/bench.py) | Stage 2b comparisons, reusing the stage 2 clients and the original TML token IDs. | `python bench.py baseline` |
| [jit_ab.py](measurements/graphs-allocation/jit_ab.py) | Isolate SM120 expert JIT changes with identical graphs and unsplit KV storage. | `python jit_ab.py GRAPH_ONLY_OVERLAY PREWARM_OVERLAY` |
| [probe.py](measurements/graphs-allocation/probe.py) | Count host-side Triton specializations and trace the first execution of each expert plan. | Loaded by bench.py during service startup. |
| [serving.py](measurements/graphs-allocation/serving.py) | Shared service startup and fixed stage-1 token windows. Run on the GPU host. | Imported by the clients in this directory. |

### measurements/prefix-cache

Stage 3. Prefix reuse `8c47589c52`, fixed control `e83c9daa25`, previous off baseline `9ca1116fc6`.

| Script | Measurement or role | Invocation |
|---|---|---|
| [coding.py](measurements/prefix-cache/coding.py) | Generate and score the two fixed test sets on the Linux GPU host. | `python coding.py grade-references`, then run. |
| [common.py](measurements/prefix-cache/common.py) | Stage 3 service startup, fixed token windows, measurements and tabular output. | Imported by the prefix-cache clients. |
| [compare_off.py](measurements/prefix-cache/compare_off.py) | Compare the bounded, cached suffix scores with the preceding off implementation. | `python compare_off.py` |
| [judge.py](measurements/prefix-cache/judge.py) | Run a single benchmark test in a timed, unprivileged child on the GPU host. | Invoked by coding.py in an isolated subprocess. |
| [part1.py](measurements/prefix-cache/part1.py) | Serial token-ranking checks for a fixed-depth or request-depth service. | `python part1.py original`, then patched and compare. |
| [part3_cache.py](measurements/prefix-cache/part3_cache.py) | Measure prefix-cache ownership and score the last 128 causal positions. | `python part3_cache.py suffix --mode full` |
| [pool_probe.py](measurements/prefix-cache/pool_probe.py) | Log allocator occupancy after each scheduling step in the prefix benchmark. | Loaded by workload.py. |
| [prefix_probe.py](measurements/prefix-cache/prefix_probe.py) | Trace physical prefix hits and allocated pages during isolated requests. | Loaded by part3_cache.py. |
| [prepare_judge.sh](measurements/prefix-cache/prepare_judge.sh) | Prepare the isolated Python filesystem for benchmark tests. | `bash prepare_judge.sh` |
| [workload.py](measurements/prefix-cache/workload.py) | Stage 3 mixed-depth and shared-prefix serving workloads on the GPU host. | `python workload.py mixed single dual` |

### measurements/serving-quality

Stage 4. All services use `8c47589c52`. Fixed-depth controls use the model override.

| Script | Measurement or role | Invocation |
|---|---|---|
| [boundary_check.py](measurements/serving-quality/boundary_check.py) | Compare prefix lookup after generating and prefilling the identical token IDs. | `python boundary_check.py` |
| [diagnose_dual.py](measurements/serving-quality/diagnose_dual.py) | Recheck a >20% dual-service discrepancy with the preceding phase's client lanes. | `python diagnose_dual.py` |
| [export_logs.py](measurements/serving-quality/export_logs.py) | Pair native service telemetry with CSV and Parquet after the services exit. | `python export_logs.py` |
| [fetch_quality.py](measurements/serving-quality/fetch_quality.py) | Fetch pinned public test data and independent published judging controls on Linux. | `python fetch_quality.py` |
| [lcb_judge.py](measurements/serving-quality/lcb_judge.py) | Run a single benchmark test in a timed, unprivileged child on the GPU host. | Invoked by quality_data.py in an isolated subprocess. |
| [logging_cost.py](measurements/serving-quality/logging_cost.py) | Compare the native scheduler to the step-logging scheduler in separate services. | Run `python -c "import logging_cost; logging_cost.run()"`. |
| [part1.py](measurements/serving-quality/part1.py) | Four serving layouts with common open-loop arrivals and closed-loop clients. | `python part1.py` |
| [part2.py](measurements/serving-quality/part2.py) | Two-turn sessions with identical token histories up to the depth switch. | `python part2.py` |
| [part3.py](measurements/serving-quality/part3.py) | Run preregistered depth comparisons, preserving full output and scoring each final answer. | `python part3.py formal` |
| [probes.py](measurements/serving-quality/probes.py) | Read-only scheduler and Triton instrumentation for the stage four services. | Loaded by services.py or stage5_service.py. |
| [quality_data.py](measurements/serving-quality/quality_data.py) | Freeze eligible problems and validate pinned reference answers independently of TML. | `python quality_data.py math --limit 150` |
| [services.py](measurements/serving-quality/services.py) | Launch every service from the pinned overlay and apply the common warm-up gate. | Imported by the serving and quality clients. |

### measurements/merged-decode

Stage 5. Dialogue, suffix, code-quality and reference controls use `8c47589c52`. Fixed-batch checks, service checks and throughput use `6363843e5b`, with `8c47589c52` as the prefix regression control.

| Script | Measurement or role | Invocation |
|---|---|---|
| [code_quality.py](measurements/merged-decode/code_quality.py) | Remote-only LiveCodeBench release_v6 pilot and scored runs. | `python code_quality.py --limit 300` |
| [dialogue.py](measurements/merged-decode/dialogue.py) | Run Stage 4 two-turn sessions under the Stage 5 throughput warm-up gate. | `python dialogue.py` |
| [export_records.py](measurements/merged-decode/export_records.py) | Export scheduler traces as matching Parquet and size-bounded CSV shards. | `python export_records.py c` |
| [fixed_batches.py](measurements/merged-decode/fixed_batches.py) | Read all vocabulary logits for exact worker steps; run on the GPU host. | `python fixed_batches.py fixed --depth 3` |
| [performance.py](measurements/merged-decode/performance.py) | Closed and open workloads on the common Stage 5 build. | `python performance.py` |
| [reference_programs.py](measurements/merged-decode/reference_programs.py) | Collect accepted controls from the same pinned submissions release on the GPU host. | `python reference_programs.py` |
| [run_a.sh](measurements/merged-decode/run_a.sh) | Run dialogue, suffix and the 20-question quality pilot. | `bash run_a.sh` |
| [run_bc.sh](measurements/merged-decode/run_bc.sh) | Run controlled worker checks, service checks and timing in separate phases. | `bash run_bc.sh worker`, then `service`, then `performance`. |
| [service_checks.py](measurements/merged-decode/service_checks.py) | Paired prompt/decode rankings, allocator snapshots and prefix regressions. | `python service_checks.py fixed --depth 3` |
| [stage5_probe.py](measurements/merged-decode/stage5_probe.py) | Record scheduled token counts and physical page IDs on the engine host. | Loaded by performance.py and service_checks.py. |
| [stage5_service.py](measurements/merged-decode/stage5_service.py) | Launch every service from the pinned overlay and apply the common warm-up gate. | Imported by the service and throughput clients. |
| [suffix.py](measurements/merged-decode/suffix.py) | Score the same 256 next-token predictions on cold and primed long prompts. | `python suffix.py` |
| [test_segment_plan.py](measurements/merged-decode/test_segment_plan.py) | Exercise the engine's actual replay loop using CPU graph stubs. | `python test_segment_plan.py` |
| [verify.py](measurements/merged-decode/verify.py) | Check record pairs and section coverage on the remote host before transfer. | `python verify.py c` |
| [worker_probe.py](measurements/merged-decode/worker_probe.py) | Exact step fixtures on an idle worker. The service is dedicated to these RPCs. | Loaded by fixed_batches.py. |

## Results

All numbers: `thinkingmachines/TML-d24-varloop-research` at revision 91a57fe, one RTX PRO 6000 Blackwell Max-Q 96 GB. Every system was started twice, in interleaved order; both runs are reported.

**What each commit contributes** (stage 8, part 1a). 480 requests with real prompt lengths, loop counts drawn in the training ratio 1:2:6:2:1, 32 concurrent requests, no prefix caching, 32 GiB KV pool. Output tokens per second:

| system | run 1 | run 2 |
|---|---|---|
| every request at 3 passes | 796.66 | 829.74 |
| every request at 5 passes | 552.62 | 554.28 |
| c1: per-request loop count | 101.08 | 103.68 |
| c2: + per-pass KV groups | 96.55 | 101.2 |
| c3: + CUDA graphs per count | 434.5 | 431.77 |
| c4: + prefix reuse across counts | 434.84 | 435.61 |
| c5: + mixed-count decode | 674.71 | 677.83 |

**KV allocated for one request** (stage 8, part 1b), at admission, maximum 5 passes:

| prompt tokens | 2 passes, before c2 | 2 passes, from c2 on | 5 passes |
|---|---|---|---|
| 1,000 | 1,422 MiB | 711 MiB | 1,422 MiB |
| 4,000 | 5,652 MiB | 2,826 MiB | 5,652 MiB |
| 8,000 | 11,286 MiB | 5,643 MiB | 11,286 MiB |

**Prefix reuse when a conversation changes its loop count** (stage 8, part 2). 64 two-turn conversations of about 2,000 tokens, the second turn at a different count, 16 concurrent. Without reuse across counts (c3) 0 of 64 second turns hit the prefix cache and the median time to first token was 850 and 854 ms. With it (c4) 64 of 64 hit and the median was 269 and 299 ms. A fixed-count server without a count change: 288 and 285 ms.

The same comparison with one conversation at a time (stage 5, [table-02](tables/merged-decode/table-02.csv)). 40 two-turn conversations per cell, one run, median time to first token of the second turn in ms:

| history tokens | first turn → second turn | without reuse | with reuse | ratio |
|---|---|---|---|---|
| 2,000 | 2 → 3 passes | 798.1 | 172.7 | 4.6 |
| 2,000 | 3 → 2 passes | 456.7 | 133.6 | 3.4 |
| 8,000 | 2 → 3 passes | 1,603.9 | 148.4 | 10.8 |
| 8,000 | 3 → 2 passes | 1,216.3 | 113.6 | 10.7 |

A second turn at an unchanged count of 3 took 177.0 ms (2,000 tokens) and 213.1 ms (8,000 tokens).

**Cost of one loop pass** (stage 8, part 3), GPU forward time from `vllm bench forward`, 1,024 tokens of context per request: 1.49 ms at 1 request, 2.04 ms at 3, 2.32 ms at 8, 4.06 ms at 32.

Earlier stages (quality per loop count, two-count mixes, prefix reuse quality) are in the stage folders.

## Comparison with upstream

Three upstream PRs add per-request loop counts: vllm-project/vllm#63150 (Dory 1.0, draft), #69214 (Dory 1.5, open) and #70924 (this checkpoint, closed). All three run a batch to its largest count. Where each pass has its own KV cache (always for #70924, `per_loop` mode for the two Dory PRs), they allocate that KV for the maximum count on every request. #70924 also routes rows past their count to no expert.

This fork differs in three ways: per-pass KV is allocated for each request's own count, prefix KV is reused across counts, and in pure decode steps each pass runs only on the rows that still need it.

**Measured against #70924's code** (stage 9, part 1), same GPU, same 480 requests as above. #70924 was run at its head 464e3b0e0c on its own base (main ae5ded6f5d); this fork on its base (main e83c9daa25). Median duration of pure decode steps with 32 requests, two runs each:

| system | base | step ms, run 1 | step ms, run 2 |
|---|---|---|---|
| every request at 5 passes | e83c9daa25 | 35.69 | 35.97 |
| this fork, mixed-count decode | e83c9daa25 | 27.86 | 27.93 |
| every request at 5 passes | ae5ded6f5d | 35.00 | 35.91 |
| #70924 | ae5ded6f5d | 31.48 | 31.73 |

Step time is used because the newer base compiles kernels during the load on this GPU type, which distorts end-to-end throughput there (one of its runs spent 430 s compiling). On the older base, end-to-end throughput was 723.4 and 724.7 tok/s for mixed-count decode against 577.0 and 583.6 for every request at 5 passes.

## Limitations

- One checkpoint and one GPU type.
- On this checkpoint 3 passes is the best accuracy/cost point, and serving the training mix of counts is 17-20% slower than serving every request at 3 passes.
- Mixed-count decode applies to pure decode steps only. Steps with prefill run per count.
- Outputs of mixed-count batches have not been compared bit for bit with fixed-count servers: vLLM main has no batch-invariant mode for this model.
- The change adds about 590 lines to engine files shared by all models, and the per-pass KV grouping lives in shared planning code. Two upstream unit tests fail because of that.
- The admission order estimate does not count prefix hits across loop counts. It affects ordering only.
- Preemption with per-pass KV groups is covered by unit tests only.

## License

The repository is distributed under the Apache License, Version 2.0. See [LICENSE](LICENSE). External datasets and model weights retain their original terms.
