# Tables and figures

What each CSV under `tables/` and each figure under `figures/` measures. The README gives the main results. This file is the reference for reading a specific table.

The experiments were run in order, and the folders under `tables/`, `records/` and `measurements/` follow that order:

| Folder | Experiment |
|---|---|
| `baseline` | Stage 1. Unmodified vLLM and Transformers at fixed loop counts: accuracy per count, numerical noise, native prefix cache behavior, throughput |
| `request-depth` | Stage 2. Per-request loop count (c1) against fixed-count servers |
| `graphs-allocation` | Stage 2b. Per-pass KV groups (c2), CUDA graphs per count and kernel warm-up (c3) |
| `prefix-cache` | Stage 3. Prefix reuse across loop counts (c4) |
| `serving-quality` | Stage 4. Serving layouts, two-turn conversations and output quality at c4 |
| `merged-decode` | Stage 5. Mixed-count decode (c5), its numerical checks and throughput |
| `stage6`, `stage6b` | Clean commits, Azure-length loads, Mini and Dory controls, cache replay quality |
| `stage7`, `stage7b` | Unit tests against upstream, Qwen controls, compilation and step-time checks |
| `stage8` | The five commits measured one by one on the same load |
| `stage9` | Comparison with vllm-project/vllm#70924 and per-loop KV sized by request |
| `stage10` | The same KV change for Dory 1.0 on top of vllm-project/vllm#63150 |
| `review` | Service behavior under disconnects |

## Figures

Each plot reads the CSV with its basename. The three additional figure CSVs summarize scored LiveCodeBench questions, scored MATH questions and the distribution of decode tokens across step types. The two quality tables retain each scored repeat separately. Decode shares pool formal repeats and divide each category’s decode tokens by the total scheduled decode tokens.

| Figure | Input, script and PDF (common basename) | Measurement |
|---|---|---|
| – | `commit-throughput` | Output throughput after each engine commit, from stage 8 table-02. Bars are the mean of two launches, dots the launches. PNG and PDF. |
| 1 | `fig1-throughput` | End-to-end output throughput, three repeats at concurrency 32. |
| 2 | `fig2-step-time` | [Stage 6 step times](../figures/fig2-step-time.pdf). Within each trial, sort by completion time and keep pure decode steps of the target batch size that start before the previous step completes. Lines show median completion intervals in milliseconds and shading shows P10 to P90 across three trials. The CSV gives the sample size at each point. |
| 3 | `fig3-prefix-nll` | Mean next-token negative log likelihood with prefix reuse minus the cold score at the target depth. |
| 4 | `fig4-turn-ttft` | Median and 95th percentile of second-turn time to first token. |

## Records

Latency, step traces and question outcomes are stored under `records/<measurement family>/` as Parquet. Relative paths distinguish trials, repeats, warm-ups and pilot runs. A per-service trace may include steps also present in its trial extracts. Use one source for each analysis. Early timing records contain only the fields saved by the client. In the 768-token code pilot, pass/fail retains the historical two-channel grade. Final-answer presence was recovered from the saved channel boundaries, and limit hits use the pilot cap of 768. Candidate text and reference programs are external inputs. In stage 6b, the four SHA-256 fields preserve equality comparisons between paired output sequences and score arrays.

## Terms

TTFT is time to first token. Output-token intervals use neighboring client arrival times where recorded. P50 and P95 denote the median and 95th percentile. KV refers to attention keys and values. Each row below describes one table.

## Stage 1 (`baseline`)

| Table | Unit of observation and calculation |
|---|---|
| [table-02](../tables/baseline/table-02.csv) | Count reference positions by corpus and the BF16 spacing between the two leading scores. |
| [table-03](../tables/baseline/table-03.csv) | Count top-token changes and bit-identical rows over 51,200 positions. KL divergence is summarized over the same comparison. |
| [table-04](../tables/baseline/table-04.csv) | Compare split and unsplit three-pass execution against the batch-eight noise control on each set of windows. |
| [table-05](../tables/baseline/table-05.csv) | For each prefill and suffix depth, report mean next-token negative log likelihood (NLL) and changed top-token counts by score-gap bin. |
| [table-06](../tables/baseline/table-06.csv) | Record the native cache behavior when the suffix needs a pass absent from the prefix. |
| [table-07](../tables/baseline/table-07.csv) | Report first-token and per-output-token latency in milliseconds and output throughput at the indicated concurrency. |
| [table-08](../tables/baseline/table-08.csv) | Compare throughput before and after restart and between successive waves on the same service. |
| [table-09](../tables/baseline/table-09.csv) | Count loaded weights, KV pool capacity and physical block size for each fixed loop depth. |
| [table-10](../tables/baseline/table-10.csv) | Report the effective pool and number of blocks at the stated GPU memory fraction. |
| [table-11](../tables/baseline/table-11.csv) | Average next-token NLL over the labeled positions of each corpus, separately at one through five passes. |
| [table-12](../tables/baseline/table-12.csv) | Divide matching top-token predictions by the number of compared positions, split by corpus and pass count. |

## Stage 2 (`request-depth`)

| Table | Unit of observation and calculation |
|---|---|
| [table-03](../tables/request-depth/table-03.csv) | Compare output tokens per second across the initial run and two repeats at each depth. |
| [table-04](../tables/request-depth/table-04.csv) | Compare output tokens/s for 128-request runs. The first two use the original client and the last three maintain concurrency 32. |
| [table-05](../tables/request-depth/table-05.csv) | Count changed top-token predictions among scored positions and group them by the reference score gap. |
| [table-06](../tables/request-depth/table-06.csv) | Count divergent requests and report their first divergence position and score-gap bin. |
| [table-07](../tables/request-depth/table-07.csv) | Report TTFT for 2,000-token prompts and per-token latency for 256 input plus 64 output tokens, by service and concurrency. |
| [table-08](../tables/request-depth/table-08.csv) | Count loaded weights, KV pool capacity and pool blocks for each service. |
| [table-09](../tables/request-depth/table-09.csv) | Multiply the observed physical blocks by bytes per block for a 1,000-token request at each depth. |

## Stage 2b (`graphs-allocation`)

| Table | Unit of observation and calculation |
|---|---|
| [compile-plans](../tables/graphs-allocation/compile-plans.csv) | Group compilation calls and time by tile size, CTA limit and token-count range. |
| [table-02](../tables/graphs-allocation/table-02.csv) | Compare service readiness time and captured graph memory before and after the change at each pass limit. |
| [table-03](../tables/graphs-allocation/table-03.csv) | Compare three throughput runs with the original reruns and count the distinct full graphs replayed. |
| [table-04](../tables/graphs-allocation/table-04.csv) | Compare throughput over the indicated original and modified repeats for each limit, depth and concurrency. |
| [table-05](../tables/graphs-allocation/table-05.csv) | Report three throughput and first-token measurements alongside compilation counts, time and relative range. |
| [table-06](../tables/graphs-allocation/table-06.csv) | Count compared positions at which any recorded output field differs. |
| [table-07](../tables/graphs-allocation/table-07.csv) | Compare three throughput runs with depth-specific graphs alone and with kernel changes and warm-up. |
| [table-08](../tables/graphs-allocation/table-08.csv) | Count distinct physical blocks for each pass limit and request depth and convert the count to MiB. |
| [table-09](../tables/graphs-allocation/table-09.csv) | Group changed top-token predictions by the control score gap at the same position. |
| [table-10](../tables/graphs-allocation/table-10.csv) | Group divergent requests by the score gap and report the median first divergence position. |
| [table-11](../tables/graphs-allocation/table-11.csv) | Report TTFT, per-token latency and output throughput separately for each service, concurrency and repeat. |
| [table-12](../tables/graphs-allocation/table-12.csv) | Report loaded weights, KV pool size and available physical blocks per service. |
| [wave-trials](../tables/graphs-allocation/wave-trials.csv) | Keep one row per measured wave, indexed by service, depth, concurrency and repeat, with the original timing units. |

## Stage 3 (`prefix-cache`)

| Table | Unit of observation and calculation |
|---|---|
| [table-02](../tables/prefix-cache/table-02.csv) | Count positions with a different candidate ID or score bit pattern for each depth and execution path. |
| [table-03](../tables/prefix-cache/table-03.csv) | Compare target and realized Poisson arrivals and the maximum submission delay per service. |
| [table-04](../tables/prefix-cache/table-04.csv) | Measure output tokens per wall-clock second by scenario and service. |
| [table-05](../tables/prefix-cache/table-05.csv) | Compute median and 95th-percentile TTFT and output intervals within each depth and scenario. |
| [table-06](../tables/prefix-cache/table-06.csv) | Count hit, new and held blocks per cache group for the recorded source and target depths. |
| [table-07](../tables/prefix-cache/table-07.csv) | Separate cache-table references from distinct physical pages to count additional references across groups. |
| [table-08](../tables/prefix-cache/table-08.csv) | Count hit windows and candidate or score-bit differences at paired positions for each source and target depth. |
| [table-09](../tables/prefix-cache/table-09.csv) | Compare hit counts by window and candidate IDs and score bits by position across configurations. |
| [table-10](../tables/prefix-cache/table-10.csv) | Count passed questions, missing final answers, budget exhaustion and cache hits of at least 1,408 tokens within each configuration. |
| [table-11](../tables/prefix-cache/table-11.csv) | Report wall-clock output throughput, hit tokens, requests with hits and peak KV use per service. |
| [table-12](../tables/prefix-cache/table-12.csv) | Measure latency and cached tokens within each request depth and scenario. |

## Stage 4 (`serving-quality`)

| Table | Unit of observation and calculation |
|---|---|
| [table-03](../tables/serving-quality/table-03.csv) | Group requests by load, system and execution depth. Latency percentiles describe requests and output gaps. Throughput covers the entire run. |
| [table-04](../tables/serving-quality/table-04.csv) | Count warm-up attempts, main-thread compilations and requests taking more than one second to reach the first token. |
| [table-05](../tables/serving-quality/table-05.csv) | Compare expected and measured throughput and record power, clocks and compilation during the rerun where available. |
| [table-06](../tables/serving-quality/table-06.csv) | For each two-service rerun, record warm-up, long first-token waits, throughput and sampled power limits. |
| [table-07](../tables/serving-quality/table-07.csv) | Compare throughput for paired off and on trials, using the off trial as the denominator. |
| [table-08](../tables/serving-quality/table-08.csv) | Compare schedulers by warm-up behavior, three trial throughputs and their median. |
| [table-09](../tables/serving-quality/table-09.csv) | Count scheduled steps, decode request-steps and prefill tokens for each service port and repeat. |
| [table-10](../tables/serving-quality/table-10.csv) | Summarize second-turn TTFT, reusable and hit tokens per session and peak KV use across both turns. |
| [table-11](../tables/serving-quality/table-11.csv) | Count warm-up trials, main-thread compilations and first-token waits above one second for dialogue configurations. |
| [table-12](../tables/serving-quality/table-12.csv) | Compare actual hit tokens with the full-attention and sliding-window groups’ respective reusable ranges. |
| [table-13](../tables/serving-quality/table-13.csv) | Identify dataset revisions and the sampled question sets. |
| [table-14](../tables/serving-quality/table-14.csv) | Count reference answers accepted by the judge on the control set. |
| [table-15](../tables/serving-quality/table-15.csv) | Count questions passing, reaching the generation cap, missing a final answer or falling below the prefix-hit threshold. |
| [table-16](../tables/serving-quality/table-16.csv) | Record warm-up attempts and first-token waits before the quality runs. |
| [table-17](../tables/serving-quality/table-17.csv) | Compare pass counts and missing answers at depths one and three using the recorded question totals. |

## Stage 5 (`merged-decode`)

| Table | Unit of observation and calculation |
|---|---|
| [table-02](../tables/merged-decode/table-02.csv) | Group second-turn TTFT, hits per session and two-turn peak KV use by reuse mode, context length and depth. |
| [table-03](../tables/merged-decode/table-03.csv) | Compare cold and primed next-token NLL over matched windows and positions at the target depth. |
| [table-04](../tables/merged-decode/table-04.csv) | Count passed problems, absent final programs, generation-cap hits and output tokens per scored configuration. |
| [table-05](../tables/merged-decode/table-05.csv) | Record pilot runtime and the linear projection to 300 questions. |
| [table-06](../tables/merged-decode/table-06.csv) | Compare full-vocabulary logits at fixed worker steps, recording bit differences, maximum absolute difference and changed top tokens. |
| [table-07](../tables/merged-decode/table-07.csv) | Compare mixed-depth logits and top tokens to the original batch-size control at paired positions. |
| [table-08](../tables/merged-decode/table-08.csv) | Count input groups exceeding the depth-three control and give their zero-based indices. |
| [table-09](../tables/merged-decode/table-09.csv) | Count differences in top tokens, top-two IDs and logprob bits at paired service positions. |
| [table-10](../tables/merged-decode/table-10.csv) | Count nonempty block-table entries and actual block IDs for each request depth and minimum group depth. |
| [table-11](../tables/merged-decode/table-11.csv) | Record warm-up attempts, final main-thread compilation count and the relative throughput change over the last two attempts. |
| [table-12](../tables/merged-decode/table-12.csv) | Calibrate open arrival rates to 50% and 85% of all-max throughput at fixed concurrency. |
| [table-13](../tables/merged-decode/table-13.csv) | Report first-token and inter-token latency by depth. Throughput is measured across the entire trial. |
| [table-14](../tables/merged-decode/table-14.csv) | Compare the ratio of median throughputs across three repeats with the fixed-concurrency target. |
| [table-15](../tables/merged-decode/table-15.csv) | Count pure decode steps and mixed-depth steps across three trials. Average the active tokens separately for each loop pass. |
| [table-16](../tables/merged-decode/table-16.csv) | Record readiness seconds, numbers of full and piecewise graphs, and graph capture memory per service. |
| [table-17](../tables/merged-decode/table-17.csv) | Subtract each startup control from its merged service for time, number of full graphs and capture memory. |

## Stage 6

| Table | Unit of observation and calculation |
|---|---|
| [table-04](../tables/stage6/table-04.csv) | Count passed, failed, skipped and errored unit tests from the final pytest line for each clean commit. |
| [table-05](../tables/stage6/table-05.csv) | Report median, minimum and maximum whole-trial output tokens/s for each fixed-concurrency configuration. |
| [table-06](../tables/stage6/table-06.csv) | Across repeats, count pure decode steps with deep request labels and those executing the deeper pass count. |
| [table-07](../tables/stage6/table-07.csv) | Pool three trials within depth and batch size. Select pure decode steps overlapping the preceding step and compute percentiles of successive completion intervals in milliseconds. |
| [table-08](../tables/stage6/table-08.csv) | Compare original and clipped token-length percentiles and the number of clipped rows in the 480-request sample. |
| [table-09](../tables/stage6/table-09.csv) | Scale each mix’s all-max request throughput at concurrency 32 by 0.50 and 0.85 to set arrival rates. |
| [table-10](../tables/stage6/table-10.csv) | Summarize whole-trial output tokens/s for each system, mix and Azure-length load. |
| [table-11](../tables/stage6/table-11.csv) | Record patch conflicts and unit-test counts for the follow-up overlay. |
| [table-12](../tables/stage6/table-12.csv) | List planned and observed service runs and paired-request denominators for each version. |
| [table-13](../tables/stage6/table-13.csv) | List planned and observed request pairs for each serving configuration. A pair requires both service runs. |
| [table-14](../tables/stage6/table-14.csv) | Count differing token IDs, logprob bits and greedy choices at corresponding Mini prompt and decode positions. |
| [table-15](../tables/stage6/table-15.csv) | Summarize Mini output tokens/s across repeats at each concurrency. |
| [table-16](../tables/stage6/table-16.csv) | Divide the median Mini clean throughput by the median stock throughput at the same concurrency. |
| [table-17](../tables/stage6/table-17.csv) | Record model sampling settings and maximum generated tokens per question. |
| [table-18](../tables/stage6/table-18.csv) | Identify the question sets, pinned revisions and scoring rules used for each quality workload. |
| [table-19](../tables/stage6/table-19.csv) | Count questions passing, lacking a final answer or reaching the cap, and sum output tokens per depth and repeat. |
| [table-20](../tables/stage6/table-20.csv) | Summarize Dory whole-trial throughput by mix, system and load. |
| [table-21](../tables/stage6/table-21.csv) | Identify the model implementation, precision and attention backend used for cache replay. |
| [table-22](../tables/stage6/table-22.csv) | Compare cold and measured mean NLL and differing top tokens on the final 256 prediction positions per window. |

## Stage 6b

| Table | Unit of observation and calculation |
|---|---|
| [table-02](../tables/stage6b/table-02.csv) | Pair requests by question and copy across two launches. Compare hashes of the four token and score arrays within the first launch’s hit and miss groups. |
| [table-03](../tables/stage6b/table-03.csv) | Count distinct physical blocks for a 1,000-token request and multiply by block size. Throughput uses three 256-request runs at each concurrency. |
| [table-04](../tables/stage6b/table-04.csv) | Count question outcomes and generated tokens separately for each dataset and scored repeat at depth three. |
| [table-05](../tables/stage6b/table-05.csv) | Average NLL over the 256 prediction positions per window. Compare top tokens against same-depth cold execution with cache sharing disabled. |
| [table-06](../tables/stage6b/table-06.csv) | Pair cold per-loop and last-loop reuse at the same depth. Report mean NLL and different top tokens over the matched windows. |

## Stage 7

| Table | Unit of observation and calculation |
|---|---|
| [table-02](../tables/stage7/table-02.csv) | Count pytest outcomes for each engine from JUnit test cases, retaining teardown errors. |
| [table-03](../tables/stage7/table-03.csv) | List test identifiers whose reported outcomes differ or which occur in only one suite. |
| [table-04](../tables/stage7/table-04.csv) | Report completed requests, errors, preemption delta, output throughput and sampled KV usage per system and repeat. |
| [table-05](../tables/stage7/table-05.csv) | Calculate first-token and inter-token P50 and P95 within each trial’s request-depth label. |
| [table-06](../tables/stage7/table-06.csv) | Count completed two-turn sessions, second-turn hits and hit tokens at each pool size. Time to first token uses second-turn requests. |
| [table-07](../tables/stage7/table-07.csv) | Report the median, minimum and maximum output tokens/s over three runs by depth mixture and concurrency. |
| [table-08](../tables/stage7/table-08.csv) | Count pure decode steps by the number of distinct active depths and pool the three repeats. |
| [table-09](../tables/stage7/table-09.csv) | Compare top-two IDs and logprob bits at matched prompt and decode positions. Count generated-token differences where both outputs exist. |
| [table-10](../tables/stage7/table-10.csv) | Compare three stock and three clean throughput runs. Divide the clean median by the stock median at each concurrency. |

## Stage 7b

| Table | Unit of observation and calculation |
|---|---|
| [table-02](../tables/stage7b/table-02.csv) | Compare the two ranked logprob bit patterns at 2,048 matched prompt positions per launch pair. A dash denotes an unavailable comparison. |
| [table-03](../tables/stage7b/table-03.csv) | Count differing generated token IDs at 512 corresponding decode positions per launch pair. |
| [table-04](../tables/stage7b/table-04.csv) | Count compiled bytes and cache-file bytes separately. Report median duration over the eight single-request prefill steps where available. |
| [table-05](../tables/stage7b/table-05.csv) | Use the same 480 requests per launch. Report whole-run throughput, overlap-adjusted step times, prefill time share and latency percentiles within each label. |
| [table-06](../tables/stage7b/table-06.csv) | Pool pure decode steps within each merged launch and count distinct active depths per step. |
| [table-07](../tables/stage7b/table-07.csv) | Report three 512-request Qwen throughput trials per launch and the median step duration for pure decode steps with 32 requests. |
| [table-08](../tables/stage7b/table-08.csv) | Pool nine trial throughputs per engine and divide the clean median by the stock median. |

## Stage 8

| Table | Unit of observation and calculation |
|---|---|
| [table-02](../tables/stage8/table-02.csv) | Use the same 480 requests per launch. Measure readiness from process creation, TTFT from submission, output gaps from arrivals, and step times after accounting for overlap. |
| [table-03](../tables/stage8/table-03.csv) | Split completed requests by assigned depth. Each cell gives TTFT P50 and P95 followed by inter-token P50 and P95 in milliseconds. |
| [table-04](../tables/stage8/table-04.csv) | Keep the two interrupted c1 launches separate, reporting readiness time, completed requests and the last completed operation. |
| [table-05](../tables/stage8/table-05.csv) | Multiply allocated blocks by block size. Align the first and last token arrival to allocator events and show both bounds when an allocation is in progress. |
| [table-06](../tables/stage8/table-06.csv) | Group second turns by matching or differing depth labels. Count requests, hits and cached tokens and summarize TTFT in each group. |
| [table-07](../tables/stage8/table-07.csv) | Measure forward latency in five groups of 20 replays. Report individual and group-median ranges, GPU activity span, summed activity, pre-forward time and call count. |
| [table-08](../tables/stage8/table-08.csv) | For batch size 1, rank kernel groups by signed duration difference between five and two passes. The final row totals all groups. |
| [table-09](../tables/stage8/table-09.csv) | Use the same signed duration difference and all-group total for batch size 3. |
| [table-10](../tables/stage8/table-10.csv) | Use the same signed duration difference and all-group total for batch size 8. |
| [table-11](../tables/stage8/table-11.csv) | Use the same signed duration difference and all-group total for batch size 32. |

## Stage 9

| Table | Unit of observation and calculation |
|---|---|
| [table-01](../tables/stage9/table-01.csv) | One row per launch. Sort all steps by start time and subtract the later of each step’s start and the preceding step’s end from its end. Report the median in milliseconds for steps with zero prefill tokens and exactly 32 decode requests, together with request counts, whole-run output tokens/s and total main-thread compilation seconds during the load. |
| [table-02](../tables/stage9/table-02.csv) | Part 3a. #70924 at 464e3b0e0c and `loopdepth-kv` on the stage 8 load (480 requests, 32 concurrent). One row per launch, with the median pure-decode step at 32 requests computed as in table-01. |
| [table-03](../tables/stage9/table-03.csv) | Part 3a. One request at a time, maximum 5 passes. Allocator blocks times the physical block stride. `decoding_mib_20ms_before_free` is the usage after the last allocator call that completed 20 ms before the request's blocks were freed. |
| [table-04](../tables/stage9/table-04.csv) | Part 3b. 16 GiB KV pool, 64 requests of 4,000 prompt tokens, 32 concurrent clients. Group A: all requests at 2 passes. Group B: passes 1 to 5 in the ratio 1:2:6:2:1. Running, waiting and KV usage sampled once per second from `/metrics`. |

## Stage 10

| Table | Unit of observation and calculation |
|---|---|
| [table-01](../tables/stage10/table-01.csv) | TML, #70924 (01-p2, 03-p2) against `loopdepth-kv` (02-k). 40 prompts of 256 tokens, 8 per loop count from 1 to 5, 64 greedy output tokens. `batch`: all 40 in one offline `generate` call. `serial`: one call per prompt. Top-5 logprobs are compared as IEEE 754 binary64 bit patterns. |
| [table-02](../tables/stage10/table-02.csv) | Lines added and removed per file: `d1` is #63150's commit cherry-picked onto `loopdepth-kv`, `d2` is `loopdepth-dory`. |
| [table-03](../tables/stage10/table-03.csv) | Dory with `VLLM_BATCH_INVARIANT=1`. 40 prompts, 10 per loop count from 1 to 4, 64 greedy output tokens. `fixedN` servers start with `n_recurrent_loops=N` on the unmodified base and receive only their 10 prompts. `serial`: one request at a time. `simultaneous`: all requests at once. Bits compared as in table-01. |
| [table-04](../tables/stage10/table-04.csv) | Dory, 128 requests of 1,000 prompt tokens and 128 output tokens, loops 1 to 4 in the ratio 4:1:1:1, 32 concurrent, 32 GiB KV pool. Step time as in stage 9 table-01. |
| [table-05](../tables/stage10/table-05.csv) | Dory, one request at a time, maximum 4 loops. Usage computed as in stage 9 table-03. |
| [table-06](../tables/stage10/table-06.csv) | Dory, KV pool of 4 times the peak of one 4,000-token request on `d1`, 64 requests of 4,000 prompt tokens, 32 concurrent clients. Group A: all at 1 loop. Group B: loops 1 to 4 in the ratio 4:1:1:1. Sampling as in stage 9 table-04. |
| [table-07](../tables/stage10/table-07.csv) | `loopdepth-dory` with `VLLM_GPU_SYNC_CHECK=error`, first 64 requests of the table-04 load. |
| [table-08](../tables/stage10/table-08.csv) | For every pair in table-03 that is not identical, the first output position (from 0) where tokens or top-5 bits differ. |

## Service review

| Table | Unit of observation and calculation |
|---|---|
| [table-01](../tables/review/table-01.csv) | For each launch, count successes and errors among the initial 256 requests, then completions, deliberate disconnects and errors among 32 streaming requests. KV usage is reported separately for the two segments. |
