# DFlash Phase 1 hidden-state similarity results v1

Superseded as the authoritative numerical reference by `DFLASH-PHASE1-RESULTS-v2.md`. The v1 mixed-backend measurements remain corroborating evidence; v2 adds the CPU-only BF16 control and shows that the Phase 1 conclusion is unchanged.

Date: 2026-12-27
Branch: `dflash-spike`
Runtime probe commit: `3aff014f40d2b3ffc0629afa02f073e245b2ec62`
Upstream reference commit: `5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`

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

Both remote model hashes matched these expected values before execution. Probe binary hashes are recorded in `examples/dflash-hidden-probe/results/phase1-bf16/bootstrap-sha256sums.txt` and `manifest.json`.

## Protocol

Measured runtime layer-input ids: `[2, 14, 26, 38, 50]`. These are the correct runtime ids corresponding through the converter's explicit `+1` mapping to HF/config ids `[1, 13, 25, 37, 49]`.

Fixed prompt set:

| prompt | tokens |
| --- | ---: |
| coding | 272 |
| multilingual | 263 |
| prose | 263 |
| reasoning | 283 |
| tool-call | 271 |
| total | 1352 |

The prompt files have exact LF bytes and use the artifact tokenizer with `add_special=true` and `parse_special=true`. Each prompt ran in a fresh context. Positions measured were `0..n_prompt-1`; there was no generation.

Runtime settings: `ctx=1024`, `batch=512`, `ubatch=512`, `threads=32`. The Vaachas arm used `-ngl 999`. The reference arm used `-ngl 16` as an operational memory-placement setting on the RTX 4090; this is recorded in the manifest, and its numerical-backend effect is discussed as a limitation below. The measurement machine was an RTX 4090 with 24,564 MiB VRAM.

The comparator fail-closes unless layer ids, token ids, dimensions, tokenization flags, finite values, and nonzero norms match. It reports per-token cosine, relative L2, norm ratios, aggregate percentiles, and per-layer concatenated metrics.

## Aggregate results

Per-token aggregate across all five prompts:

| runtime layer | cosine mean | cosine p05 | cosine min | relative L2 mean | norm-ratio mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0.966131 | 0.927967 | 0.908783 | 0.239037 | 0.987050 |
| 14 | 0.988815 | 0.979787 | 0.965495 | 0.146873 | 0.974643 |
| 26 | 0.987442 | 0.966151 | 0.836337 | 0.146378 | 0.970656 |
| 38 | 0.979817 | 0.948938 | 0.645704 | 0.178838 | 0.981177 |
| 50 | 0.953460 | 0.845965 | 0.494023 | 0.274972 | 0.988132 |

Per-prompt concatenated cosine at layer 50 ranged from 0.951517 (prose) to 0.963770 (coding). Corresponding concatenated relative L2 ranged from 0.267581 (coding) to 0.309620 (prose).

## Fused five-tap feature analysis

DFlash does not consume each tap independently. For each token position it forms a fused feature vector of width `5*6656 = 33280` before projection. Using the committed per-token cosine and norm fields, the fused-vector cosine and relative L2 can be computed exactly because squared norms, dot products, and squared error norms add across disjoint concatenated layer blocks.

Across all 1352 positions:

| statistic | fused cosine | fused relative L2 |
| --- | ---: | ---: |
| mean | 0.970835 | 0.220388 |
| p05 / p95 | 0.912779 | 0.412164 |
| min / max | 0.705668 | 0.772772 |

Tail fractions across all positions:

- layer 50 cosine below 0.9: 10.58%
- layer 50 cosine below 0.95: 24.48%
- fused cosine below 0.9: 3.40%
- fused cosine below 0.95: 14.94%

The final prompt positions are especially relevant because generation begins immediately after them. Pooling the final 16 positions of each prompt (80 positions total):

| feature | mean | p05 | p50 | min | fraction < 0.9 | fraction < 0.95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| layer 38 cosine | 0.954553 | 0.707192 | 0.987619 | 0.645704 | 10.00% | 15.00% |
| layer 50 cosine | 0.931772 | 0.649464 | 0.976907 | 0.581124 | 16.25% | 32.50% |
| fused cosine | 0.955517 | 0.775996 | 0.982256 | 0.723877 | 11.25% | 20.00% |

The lowest fused-feature outliers were not confined to BOS or fixed scaffold positions. Examples include ordinary late-prompt content tokens such as ` the`, ` in`, and ` hours`, as well as end-of-turn/start-of-turn special tokens. In coding, positions 269-270 (`<|eot|>`, `<|start|>`) had layer-50 cosines 0.613069 and 0.637590 while the final `assistant` token recovered to 0.958005. This is token/context-dependent structure, not a simple monotonic position decay.

## Interpretation

The catastrophic-stop condition is not triggered if the gate is interpreted as aggregate late-layer cosine: both late extraction layers have mean cosine above 0.9 (layer 38: 0.979817; layer 50: 0.953460). Therefore this measurement does not establish that DFlash integration is dead.

The result is also not a clean pass. Layer 50 has a material low-similarity tail, and that tail worsens in the final prompt positions that are closest to generation start. The fused five-tap vector reduces but does not eliminate the tail: its minimum is 0.705668 and 11.25% of final-16 fused positions are below 0.9. Since acceptance rate is a nonlinear function of draft logits and target verification, there is no justified fixed mapping from these cosine values to acceptance. These measurements cannot support a numeric acceptance estimate.

The evidence supports measuring real end-to-end acceptance before integration cost is sunk. It does not support either of the stronger claims "hidden-state shift is negligible" or "integration is impossible". Phase 2 remains necessary. Phase 2 acceptance will also include two effects intentionally excluded here: compressed `VQ4G128_V2` target embeddings used by the draft and compressed `VQ4G128_V2` target LM-head use for draft logits.

Any acceptance loss caused by this shift affects speed only, not correctness, because the target model verifies every accepted token.

## Artifact integrity and retention

Committed evidence under `examples/dflash-hidden-probe/results/phase1-bf16/`:

- `manifest.json`
- `hidden-similarity-summary.json`
- per-prompt comparison JSONs containing per-token cosine, relative L2, and vector norms
- probe logs
- prompt-list hashes and tokenization-relevant metadata
- system inventory and measurement console output

The ephemeral egress IP in the committed copy of `system-inventory.txt` is redacted because it is irrelevant to the measurement and the repository is public. The unmodified retrieved copy remains in the local research results directory.

After retrieval, every raw capture file hash was rechecked against `manifest.json`, and every committed comparison was recomputed from the retrieved captures with zero mismatches.

The ten raw hidden-state capture files total 343.29 MiB uncompressed. They are not committed to the source repository to avoid permanent repository bloat. The full retrieved archive is preserved in the local research results directory outside this repository:

- `phase1-metrics.tar.gz` sha256 `e5b5bfbdf40e5401975e14fd59c73079d96686fa5a936f3799f2640fb2685965`
- `phase1-full.tar.gz` sha256 `8637c919ee54b3fb8939a317e2378d6b0e86484ca89af48454a884596b0a07b5`

The compressed full archive is approximately 320 MiB and contains the raw captures plus the unredacted retrieved metrics tree. The compressed metrics archive contains no raw capture binaries.

## Operational caveats

The first measurement attempt failed before capture because an unrelated, restartable `llama-server` process was occupying about 20 GiB VRAM. Pre-kill evidence was preserved locally, only that exact server process was terminated, and no harness-eval files were deleted. The successful second attempt started with no GPU processes and ended with no GPU processes. Since this is a correctness measurement rather than a timing measurement, transient CPU/GPU contention would not invalidate the numerical comparison, but the successful run had no observed GPU contender at the pre/post checkpoints.

The reference model was partially CPU-resident because of the 24 GiB card and `-ngl 16` operational setting. That placement is not a performance variable here. No separate backend-noise control was run, so mixed-backend numerical noise is an unquantified limitation. For the deployment question measured here, however, the correct comparison is the shipping Vaachas runtime as it actually executes against the BF16 donor reference; any backend contribution is part of the end-to-end hidden-state distribution shift rather than a separate correctness failure.

The GPU instance was stopped after artifact retrieval and hash verification. It was not destroyed because unknown externally created `/root/harness-eval` files remain preserved on the stopped instance for user review.
