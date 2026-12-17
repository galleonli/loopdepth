# loopdepth

Per-request loop counts for looped LLMs in vLLM, and the measurements behind them.

A looped LLM runs the same block of layers several times for every token. More passes usually give better outputs and cost more compute, so the loop count is a natural per-request setting. Stock vLLM serves these models at one count for the whole server. I changed vLLM so that each request picks its own count, and this repository holds the tables, per-request records, measurement scripts and figures from that work.

The engine changes are on the [`loopdepth`](https://github.com/galleonli/vllm/tree/loopdepth) branch of galleonli/vllm. The part that sizes per-loop KV cache by each request's count is proposed upstream in [vllm-project/vllm#71427](https://github.com/vllm-project/vllm/issues/71427).

## The changes

The `loopdepth` branch has five commits, and each one was measured on its own:

| Commit | Change |
|---|---|
| c1 | A request sets its loop count through `vllm_xargs`. |
| c2 | Each loop pass gets its own KV cache group, and a request allocates blocks only in the groups for the passes it runs. |
| c3 | CUDA graphs are captured per loop count, and the model's expert and attention kernels are warmed up at startup. |
| c4 | A prefix computed at one loop count can be reused by a request at another count. |
| c5 | In a pure decode step, requests with different counts share the batch, and each pass runs only on the rows that still need it. |

## Results

All numbers below are for `thinkingmachines/TML-d24-varloop-research` at revision 91a57fe on one RTX PRO 6000 Blackwell Max-Q 96 GB. Every system was started twice, in interleaved order, and both runs are reported.

**Throughput after each commit** ([table](tables/stage8/table-02.csv)). 480 requests with real prompt lengths, loop counts drawn in the training ratio 1:2:6:2:1, 32 concurrent requests, no prefix caching, 32 GiB KV pool.

![Output throughput after each commit](figures/commit-throughput.png)

Output tokens per second for each launch:

| system | run 1 | run 2 |
|---|---|---|
| every request at 3 passes | 796.66 | 829.74 |
| every request at 5 passes | 552.62 | 554.28 |
| c1: per-request loop count | 101.08 | 103.68 |
| c2: + per-pass KV groups | 96.55 | 101.2 |
| c3: + CUDA graphs per count | 434.5 | 431.77 |
| c4: + prefix reuse across counts | 434.84 | 435.61 |
| c5: + mixed-count decode | 674.71 | 677.83 |

With all five commits, serving the mix is 22% faster than running every request at the maximum of 5 passes. Without CUDA graphs per count (c1, c2) the server is far slower than either fixed-count baseline, and without mixed-count decode (c3, c4) each decode step holds requests of only one count.

**KV allocated for one request** ([table](tables/stage8/table-05.csv)), at admission, maximum 5 passes:

| prompt tokens | 2 passes, before c2 | 2 passes, from c2 on | 5 passes |
|---|---|---|---|
| 1,000 | 1,422 MiB | 711 MiB | 1,422 MiB |
| 4,000 | 5,652 MiB | 2,826 MiB | 5,652 MiB |
| 8,000 | 11,286 MiB | 5,643 MiB | 11,286 MiB |

**Prefix reuse when a conversation changes its loop count** ([table](tables/stage8/table-06.csv)). 64 two-turn conversations of about 2,000 tokens, the second turn at a different count, 16 concurrent. Without reuse across counts (c3), 0 of 64 second turns hit the prefix cache and the median time to first token was 850 and 854 ms. With it (c4), 64 of 64 hit and the median was 269 and 299 ms. A fixed-count server with no count change took 288 and 285 ms.

With one conversation at a time ([table](tables/merged-decode/table-02.csv)), 40 two-turn conversations per cell, one run, median time to first token of the second turn in ms:

| history tokens | first turn → second turn | without reuse | with reuse | ratio |
|---|---|---|---|---|
| 2,000 | 2 → 3 passes | 798.1 | 172.7 | 4.6 |
| 2,000 | 3 → 2 passes | 456.7 | 133.6 | 3.4 |
| 8,000 | 2 → 3 passes | 1,603.9 | 148.4 | 10.8 |
| 8,000 | 3 → 2 passes | 1,216.3 | 113.6 | 10.7 |

A second turn at an unchanged count of 3 took 177.0 ms with 2,000 tokens of history and 213.1 ms with 8,000.

![Second-turn time to first token with and without prefix reuse across loop counts](figures/fig4-turn-ttft.png)

**Cost of one loop pass** ([table](tables/stage8/table-07.csv)). GPU forward time from `vllm bench forward` with 1,024 tokens of context per request: 1.49 ms at 1 request, 2.04 ms at 3, 2.32 ms at 8 and 4.06 ms at 32.

The earlier experiments (output quality per loop count, two-count mixes, quality under prefix reuse) are described in [docs/tables.md](docs/tables.md).

## Comparison with upstream

Three upstream PRs add per-request loop counts: vllm-project/vllm#63150 (Dory 1.0, draft), #69214 (Dory 1.5, open) and #70924 (this checkpoint, closed). All three run a batch to its largest count. Where each pass has its own KV cache (always for #70924, and in `per_loop` mode for the two Dory PRs), they allocate that KV for the maximum count on every request. #70924 also routes rows past their count to no expert.

This fork differs in three ways. It allocates per-pass KV for each request's own count, it reuses prefix KV across counts, and in pure decode steps each pass runs only on the rows that still need it.

Against #70924's code ([table](tables/stage9/table-01.csv)), on the same GPU and the same 480 requests as above. #70924 was run at its head 464e3b0e0c on its own base (main ae5ded6f5d), and this fork on its base (main e83c9daa25). Median duration of pure decode steps with 32 requests, two runs each:

| system | base | step ms, run 1 | step ms, run 2 |
|---|---|---|---|
| every request at 5 passes | e83c9daa25 | 35.69 | 35.97 |
| this fork, mixed-count decode | e83c9daa25 | 27.86 | 27.93 |
| every request at 5 passes | ae5ded6f5d | 35.00 | 35.91 |
| #70924 | ae5ded6f5d | 31.48 | 31.73 |

The comparison uses step time because the newer base compiles kernels during the load on this GPU type, which distorts end-to-end throughput there (one of its runs spent 430 s compiling). On the older base, end-to-end throughput was 723.4 and 724.7 tok/s with mixed-count decode, against 577.0 and 583.6 with every request at 5 passes.

## Per-loop KV sized by request

This is the change proposed in #71427, applied on top of #70924 for TML and on top of #63150 for Dory 1.0 (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`, `per_loop` KV mode). Only the KV allocation differs from the upstream PR in each pair.

A Dory request of 4,000 prompt tokens holds 567 MiB at 1 loop and 882 MiB at 2 loops, against 1,512 MiB for every count on #63150 ([table](tables/stage10/table-05.csv)). TML at 2 passes and 4,000 tokens holds 2,826 MiB against 5,652 MiB on #70924 ([table](tables/stage9/table-03.csv)).

When the KV pool is the limit, more requests run at once. With a Dory pool of four times the peak of one 4,000-token request and 64 such requests from 32 clients ([table](tables/stage10/table-06.csv)), all at 1 loop, at most 7 requests ran on #63150 and 22 with the change, and output throughput rose from 245 to 340 tok/s. With loops 1 to 4 in the ratio 4:1:1:1, the maximum rose from 7 to 14 and throughput from about 98 to about 109 tok/s. On TML with a 16 GiB pool ([table](tables/stage9/table-04.csv)), the maximum rose from 23 to 32 and the two preemptions on #70924 disappeared. Throughput there overlapped between the two runs of each system.

With a pool large enough that KV is not the limit, the median Dory decode step at 32 requests took 48.3 ms with the change and 49.9 ms on #63150 ([table](tables/stage10/table-04.csv)).

## Limitations

- One TML checkpoint and one GPU type for the main results. Dory 1.0 was measured only for the KV change.
- On this checkpoint 3 passes is the best accuracy/cost point, and serving the training mix of counts is 17 to 20% slower than serving every request at 3 passes.
- Mixed-count decode applies to pure decode steps only. Steps with prefill run per count.
- Outputs of mixed-count batches have not been compared bit for bit with fixed-count servers, because vLLM main has no batch-invariant mode for this model.
- The change adds about 590 lines to engine files shared by all models, and the per-pass KV grouping lives in shared planning code. Two upstream unit tests fail because of that.
- The admission order estimate does not count prefix hits across loop counts. It affects ordering only.
- Preemption with per-pass KV groups is covered by unit tests only.

## Repository layout

- `tables/` has every reported table as CSV, one folder per experiment. [docs/tables.md](docs/tables.md) says which experiment each folder holds and what each table measures.
- `records/` has the per-request, per-step and per-question records behind the tables, mostly as Parquet.
- `measurements/` has the clients used for the runs and the scripts that build the tables from the records.
- `figures/` has the plotting inputs, scripts and PDFs.
- [docs/reproduction.md](docs/reproduction.md) lists the measured engine builds and how to rebuild the tables and rerun the clients.

## License

Apache License 2.0, see [LICENSE](LICENSE). External datasets and model weights keep their original terms.
