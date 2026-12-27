# DFlash Phase 1 hidden-state similarity results v2

Date: 2026-12-27
Branch: `dflash-spike`
Runtime probe commit: `14a88f1542f0ead95374946a17560ec21e804495`
Upstream reference commit: `5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`

This document supersedes `DFLASH-PHASE1-RESULTS-v1.md` as the authoritative Phase 1 numerical result. The v1 mixed-backend measurement remains useful corroborating evidence; the authoritative reference arm here is CPU-only BF16.

## Scope

This is a correctness/count-based hidden-state measurement only. It contains no throughput, latency, acceptance-rate, or end-to-end quality evidence. No performance conclusion may be drawn from this artifact.

The measurement compares raw residual-stream layer-input vectors in the primal model basis. No inverse Hadamard or sign correction is applied, because the Vaachas sign/Hadamard transforms are internal to individual matrix multiplications rather than a persistent residual-stream basis change.

## Models and integrity pins

Test arm:

- repository: `VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF`
- revision: `d7752abcee44dea43706db402b269a0e9a2393a0`
- file: `vaachas-ternary-30b.gguf`
- size: 13,121,219,456 bytes
- sha256: `2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6`

Reference arm:

- repository: `ggml-org/Muse-Glimmer-1.5-30B-GGUF`
- revision: `4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa`
- file: `Muse-Glimmer-1.5-30B-BF16.gguf`
- size: 55,725,521,120 bytes
- sha256: `651f3e7ef198452db679b9c8d45f77a04dc74d8a8d60df0a569a4440044deecb`

## Protocol

Measured runtime layer-input ids: `[2, 14, 26, 38, 50]`. These are the correct runtime ids corresponding through the converter's explicit `+1` mapping to HF/config ids `[1, 13, 25, 37, 49]`.

Fixed prompt token counts: coding 272, multilingual 263, prose 263, reasoning 283, tool-call 271; total 1352 positions. The prompt files have exact LF bytes and use the artifact tokenizer with `add_special=true` and `parse_special=true`. Each prompt ran in a fresh context. Positions measured were `0..n_prompt-1`; there was no generation.

Runtime settings: `ctx=1024`, `batch=512`, `ubatch=512`, `threads=32`. The Vaachas arm used `-ngl 999`. The reference arm used `-ngl 0`, so the BF16 reference ran CPU-only. This avoids the CUDA-offloaded BF16 degeneration later isolated in the Phase 2 target-only matrix. The measurement machine was an RTX 4090 with 24,564 MiB VRAM and 32 CPU threads.

The comparator fail-closes unless layer ids, token ids, dimensions, tokenization flags, finite values, and nonzero norms match. It reports per-token cosine, relative L2, norm ratios, aggregate percentiles, and per-layer concatenated metrics.

## Aggregate results

Per-token aggregate across all five prompts:

| runtime layer | cosine mean | cosine p05 | cosine min | relative L2 mean | norm-ratio mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.966131 | 0.927967 | 0.908784 | 0.239037 | 0.987050 |
| 14 | 0.988815 | 0.979787 | 0.965479 | 0.146878 | 0.974643 |
| 26 | 0.987442 | 0.966172 | 0.836299 | 0.146379 | 0.970653 |
| 38 | 0.979826 | 0.948935 | 0.649172 | 0.178828 | 0.981166 |
| 50 | 0.953467 | 0.846082 | 0.493999 | 0.274964 | 0.988133 |

Per-prompt concatenated cosine at layer 50 ranged from 0.951545 (prose) to 0.963768 (coding). Corresponding concatenated relative L2 ranged from 0.267588 (coding) to 0.309535 (prose).

## Fused five-tap feature analysis

DFlash consumes a fused width-33280 vector built from all five taps. Because squared norms, dot products, and squared error norms add across disjoint concatenated blocks, fused metrics were computed exactly from the committed per-token cosine and norm fields.

Across all 1352 positions:

| statistic | fused cosine | fused relative L2 |
| --- | ---: | ---: |
| mean | 0.970840 | 0.220381 |
| p05 / p95 | 0.912741 | 0.412089 |
| min / max | 0.705542 | 0.772593 |

Tail fractions across all positions:

- layer 50 cosine below 0.9: 10.58%
- layer 50 cosine below 0.95: 24.48%
- fused cosine below 0.9: 3.40%
- fused cosine below 0.95: 15.01%

Pooling the final 16 positions of each prompt (80 positions total):

| feature | mean | p05 | p50 | min | fraction < 0.9 | fraction < 0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| layer 38 cosine | 0.954697 | 0.695881 | 0.987391 | 0.649172 | 10.00% | 15.00% |
| layer 50 cosine | 0.931928 | 0.637358 | 0.976631 | 0.583536 | 16.25% | 32.50% |
| fused cosine | 0.955624 | 0.773133 | 0.982116 | 0.724289 | 11.25% | 20.00% |

## Mixed-backend control comparison

The original v1 measurement used the same Vaachas GPU arm but a partially CUDA-offloaded BF16 reference (`-ngl 16`). After CUDA-offloaded BF16 generation was found to degenerate on long prompts, this CPU-reference control was run. The v1 and v2 hidden-state aggregates are nevertheless almost identical:

| runtime layer | cosine mean delta, CPU minus mixed | cosine min delta | relative-L2 mean delta |
| ---: | ---: | ---: | ---: |
| 2 | -0.000000001 | +0.000000153 | +0.000000011 |
| 14 | -0.000000748 | -0.000015647 | +0.000005221 |
| 26 | +0.000000755 | -0.000038264 | +0.000000666 |
| 38 | +0.000008542 | +0.003468116 | -0.000010877 |
| 50 | +0.000006897 | -0.000024716 | -0.000007448 |

The maximum absolute per-token cosine delta between the two reference placements was 0.005348 (multilingual). Thus the Phase 1 interpretation does not change when the numerically valid CPU reference is used. This does not rescue CUDA-offloaded BF16 generation: the generation failure is real and is documented in the Phase 2 evidence, but it did not materially alter the prefill hidden-state comparison measured in v1.

## Interpretation

The catastrophic-stop condition is not triggered if the gate is interpreted as aggregate late-layer cosine: both late extraction layers have mean cosine above 0.9 (layer 38: 0.979826; layer 50: 0.953467).

The result is also not a clean pass. Layer 50 has a material low-similarity tail, and that tail worsens near generation start. The fused five-tap vector reduces but does not eliminate the tail: its minimum is 0.705542 and 11.25% of final-16 fused positions are below 0.9. Since acceptance rate is a nonlinear function of draft logits and target verification, there is no justified fixed mapping from these cosine values to acceptance. These measurements cannot support a numeric acceptance estimate by themselves.

The measured end-to-end acceptance results in `DFLASH-GO-NOGO-v1.md` are the decisive evidence. The hidden-state result explains why some acceptance loss was plausible but did not establish in advance that integration was impossible.

## Artifact integrity and retention

Committed evidence under `examples/dflash-hidden-probe/results/phase1-bf16-cpu-reference/`:

- `manifest.json`
- `hidden-similarity-summary.json`
- per-prompt comparison JSONs containing per-token cosine, relative L2, and vector norms
- prompt-list hashes and tokenization-relevant metadata
- system inventory and measurement-system snapshots

The ephemeral egress IP in the committed copy of `system-inventory.txt` is redacted because it is irrelevant to the measurement and the repository is public.

The full raw capture archive is preserved in the local research results directory outside this repository:

- `phase1-cpu-metrics.tar.gz` sha256 `6a4c1a26eecd93c81184219e5e273de01c5ec2d3c5007ca3068acc951e60aabc`
- `phase1-cpu-full.tar.gz` sha256 `9287cbb4eda89ad4b9c8e5e742c049ec7e0b3a33bef787257e017cbe9321b6a2`

The full archive is approximately 320 MiB compressed and contains the raw hidden-state captures. Raw capture files are not committed to the source repository to avoid permanent repository bloat.
