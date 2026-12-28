# DFlash single-stream wall-clock results v1

Date: 2026-12-28
Branch: `dflash-spike`
Raw evidence: `examples/dflash-hidden-probe/results/singlestream-np1-v1/`

## Bottom line

**DFlash-Q8 beats ngram-cache meaningfully in the paired single-stream consumer-latency measurement.** The predeclared closure condition is therefore **not met**: this result does not close DFlash in every lane.

At np=1, fixed 512-token generations, greedy decoding, on an exclusive RTX 4090:

| arm | total wall, 9 requests | mean wall per 512-token request | end-to-end output tok/s | decode-only tok/s |
| --- | ---: | ---: | ---: | ---: |
| dense | 85.443 s | 9.494 s | 53.93 | 55.74 |
| ngram-cache d3 | 60.681 s | 6.742 s | 75.94 | 79.59 |
| DFlash-Q8 n15 | 36.641 s | 4.071 s | 125.76 | 135.98 |

End-to-end throughput includes prompt evaluation in client wall time. Decode-only throughput uses the server's `predicted_ms` and is the closer analogue to the previously quoted decode rates.

Direct total-wall ratios:

| comparison | wall-speed ratio |
| --- | ---: |
| ngram-cache / dense | 1.408x |
| DFlash-Q8 / dense | 2.332x |
| DFlash-Q8 / ngram-cache | **1.656x** |

The paired geometric-mean ratios, which weight each prompt/cycle pair equally, are consistent: ngram/dense **1.409x**, DFlash/dense **2.366x**, and DFlash/ngram **1.679x**. Equivalently, DFlash required only **60.4%** of ngram-cache's wall time, a **39.6%** wall-time reduction.

All nine paired prompt/cycle rows were faster with DFlash than with ngram-cache. The minimum paired DFlash/ngram wall-speed ratio was **1.405x**. The rotated ordering and per-prompt consistency provide no evidence that the result is an ordering or single-prompt artifact.

## Measurement machine and provenance

The prior np=4 rental had already been destroyed, so this was a new trusted-jurisdiction rental rather than literally the same physical machine. It was an equivalent exclusive RTX 4090 lane:

- NVIDIA RTX 4090, 24564 MiB VRAM;
- 32 CPU threads, AMD EPYC 9684X;
- 108 GiB RAM;
- host-visible jurisdiction: California, US;
- no GPU compute processes before or after the measurement; idle GPU memory was 1 MiB after completion.

Artifacts:

- Vaachas target sha256 `2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6`;
- Q8 DFlash draft sha256 `b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235`;
- measured server binary sha256 `fdb467bbcce065c292ddf0f61999997c5a6bd7d5674f5b59e7d5f35c0a4dd401`;
- bootstrapped runtime source commit `b9635e5059542be7bb6379d2b47e2e92303fbad2` (the binary version string reports short commit `b9635e5`);
- measurement harness commit `85dd0dd127f91bdd90eba72edb2fc5829266826c`.

The difference between those two source commits is only `examples/dflash-hidden-probe/run_singlestream_spec_benchmark.py`; there are no C++, CUDA, CMake, common, server, or ggml changes. The harness sha256 was `26e10c06bf4d84452fe2df4f170cb2e8eb3f02616bb277fb0b8c0704428e43f7`.

The evidence archive downloaded before stopping the instance had sha256 `157b072eebf0f9ac539c16af6d32070fb7b19ef20e68d4aec51d19968f52679f`.

## Protocol

Server shape common to all arms:

- `--parallel 1`;
- `--ctx-size 32768`;
- `--batch-size 2048`, `--ubatch-size 512`;
- `--threads 32`;
- flash attention on;
- greedy target sampling, fixed seed;
- `--cache-ram 0` and `cache_prompt=false` on every request;
- Vaachas target fully GPU-offloaded.

Speculative arms:

- ngram-cache: `--spec-type ngram-cache --spec-draft-n-max 3`, matching the release-validation recommendation;
- DFlash: Q8 draft fully GPU-offloaded, `--spec-type draft-dflash2 --spec-draft-n-max 15 --spec-draft-n-ubatch 512 --spec-draft-p-min 0 --spec-draft-sampling greedy --spec-draft-backend-sampling`.

Workload and interleaving:

- fixed coding, reasoning, and tool-call prompts already committed under `examples/dflash-hidden-probe/prompts/`;
- prompt sha256 values: coding `d0df700dd1905361105e671d78932c3733351bf823e10841cd0a8968632a2e51` (272 tokens), reasoning `63af7f9b6df8eb48af13921cf2c7495d42d2987c99e16af7c797b5abc3f779a2` (283 tokens), tool-call `42fd5b009e31cdf886762ecdb01376b3c86169bb249bcfe657a4c6624c433fd3` (271 tokens);
- 512 generated tokens per request;
- one wave is those three distinct prompts sequentially;
- three cycles, nine waves total;
- arm order by cycle was:
  - cycle 0: dense, ngram, dflash;
  - cycle 1: ngram, dflash, dense;
  - cycle 2: dflash, dense, ngram;
- each wave used a freshly started server;
- one neutral-prose 64-token warmup request ran per server and was excluded;
- 27 measured requests total, 9 per arm, 4608 measured output tokens per arm.

Ngram-cache state was deliberately controlled. No `--lookup-cache-dynamic` file was specified; the measured cache was the implementation's in-memory per-sequence context cache. That cache persisted in memory across the distinct prompts inside one wave, as it would in a real continuous single-user server. Because every wave used a fresh server and no persistent cache file, exact measurement prompts from prior cycles could not be replayed through the ngram cache. This avoids turning the benchmark into the already-known maximally repetitive microprobe while still measuring repetitive agentic/coding structure.

Validation was strict: all 27 measured responses returned HTTP 200, had `cache_n=0`, processed the exact expected full prompt token count, produced exactly 512 tokens with `stop_type=limit`, and passed the degenerate-output sanity checks. No `ignore_eos` override was used.

## Per-prompt paired results

Mean wall per 512-token request across three cycles:

| prompt | dense wall | ngram wall | DFlash wall | paired DFlash/ngram geometric-mean speedup |
| --- | ---: | ---: | ---: | ---: |
| coding | 9.533 s | 6.957 s | 4.861 s | 1.432x |
| reasoning | 9.472 s | 6.889 s | 3.219 s | 2.141x |
| tool-call | 9.475 s | 6.380 s | 4.134 s | 1.545x |

The weakest lane for DFlash was coding, as expected from its lower acceptance, but DFlash still beat ngram-cache there by about 43%. Reasoning was the strongest lane.

Cycle-level paired DFlash/ngram geometric-mean wall-speed ratios were also stable:

| cycle | ngram/dense | DFlash/dense | DFlash/ngram |
| ---: | ---: | ---: | ---: |
| 0 | 1.418x | 2.317x | 1.634x |
| 1 | 1.394x | 2.424x | 1.740x |
| 2 | 1.416x | 2.359x | 1.666x |

## Speculative accounting and memory

| arm | draft tokens | accepted tokens | verification steps | accept rate | accept len |
| --- | ---: | ---: | ---: | ---: | ---: |
| ngram-cache d3 | 3378 | 1727 | 1187 | 0.51125 | 2.455 |
| DFlash-Q8 n15 | 11246 | 3833 | 765 | 0.34083 | 6.010 |

The acceptance rates are not directly comparable across algorithms because their maximum block lengths differ. Ngram drafts at most 3 tokens beyond the last token; DFlash drafts up to 15. The wall-clock result is the decision metric.

Final GPU memory used was stable across all three cycles:

| arm | final GPU memory | server process GPU memory |
| --- | ---: | ---: |
| dense | 13306 MiB | 13296 MiB |
| ngram-cache | 13306 MiB | 13296 MiB |
| DFlash-Q8 | 16746 MiB | 16736 MiB |

Thus DFlash cost approximately **3440 MiB** more GPU memory, about **3.36 GiB** or **25.9%** over the dense/ngram np=1 footprint. It still fit comfortably in 24 GiB.

## Interpretation and boundaries

1. The dense end-to-end rate, **53.93 tok/s**, matches the predeclared approximately 53 tok/s single-stream reference point closely.
2. Ngram-cache was faster in this prompt family than the older A100 realistic-workload reference of about 58-60 tok/s. That is not a contradiction: this is a different GPU, prompt family, cache-state protocol, and wall/decode reporting basis. The decision evidence is the within-machine paired ratio, not the absolute cross-machine number.
3. The DFlash acceptance result independently confirms the earlier acceptance measurement: pooled accept rate **34.08%**, accept_len **6.01**, close to the earlier agentic-subset values of 34.36% and 6.04.
4. This benchmark intentionally does not measure exact-repeat/maximally repetitive workloads. Prior release evidence showed ngram-cache can be much faster on those probes. If the product workload is literally repeated requests or highly templated retries, ngram-cache remains a strong or potentially superior tool.
5. This is strictly an np=1 consumer-latency result. It does not weaken the np=4 leaderboard NO-GO result, where DFlash was 2.24x slower in wall time.
6. Output bit stability was measured by exact output-text sha256. Dense had one distinct hash per prompt across all three cycles. Ngram-cache was stable for reasoning but had two distinct hashes for coding and tool-call. DFlash had three distinct hashes for every prompt. One DFlash reasoning output exactly matched the dense output. This is consistent with the already documented batch-shape/reduction-order caveat rather than proof of a correctness bug, but deterministic reproducibility and output-quality validation remain mandatory before any production enablement.

## Decision effect

- **np=4 leaderboard serving: NO-GO, unchanged.**
- **np=1 consumer latency: evidence-positive.** DFlash-Q8 is meaningfully faster than both dense and ngram-cache on this realistic agentic/coding prompt family.
- **Production integration: still not automatic.** The correct next decision is whether to fund a narrow single-user integration/evaluation lane covering output-quality validation, reproducibility requirements, packaging of the draft artifact, memory cost, and a long-session ngram-cache comparison. The broad "closed in every lane" outcome does not apply because DFlash did beat ngram meaningfully here.
