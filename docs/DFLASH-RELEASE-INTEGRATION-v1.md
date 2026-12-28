# DFlash release integration requirements

This document is the executor-facing publication contract for shipping DFlash as an experimental opt-in for Vaachas Ternary 1.0 30B. It is not a quality validation claim. The release decision is already made: quality validation is disclosed as pending at point of use rather than treated as a release gate.

Evidence base: `dflash-spike` commit `d1f8d5fca6a6d117c355a0098147ea5ac43f8d1d`, especially `docs/DFLASH-SINGLESTREAM-RESULTS-v1.md` and `docs/DFLASH-GO-NOGO-v2.md` in that branch.

## 1. Release-scope decision

DFlash is a consumer single-user latency feature, not a serving-throughput feature.

Measured on an exclusive RTX 4090, greedy, fixed 512-token generations, `-np 1`, nine paired requests per arm:

| arm | total wall | mean wall/request | end-to-end tok/s | decode-only tok/s |
|---|---:|---:|---:|---:|
| dense | 85.443 s | 9.494 s | 53.93 | 55.74 |
| ngram-cache, draft length 3 | 60.681 s | 6.742 s | 75.94 | 79.59 |
| DFlash-Q8, draft length 15 | 36.641 s | 4.071 s | 125.76 | 135.98 |

Paired geometric-mean speed ratios: ngram/dense 1.409x, DFlash/dense 2.366x, DFlash/ngram 1.679x. Every paired prompt/cycle row favored DFlash over ngram; the minimum paired DFlash/ngram wall ratio was about 1.405x.

The multi-slot result remains negative: at `-np 4`, DFlash was about 2.24x slower than dense. Do not present DFlash as a multi-user serving optimization.

## 2. Server flag contract

User-facing preset:

```text
--spec {none,ngram,dflash}
env: LLAMA_ARG_SPEC
```

Exact semantics:

| value | semantics |
|---|---|
| `none` | speculative types reset to `none`; no speculative initialization is required |
| `ngram` | selects `ngram-cache`; maximum draft length 3; startup is fail-closed if initialization fails |
| `dflash` | selects generic `draft-dflash`; maximum draft length 15; minimum draft probability 0.0; greedy draft sampling; backend draft sampling; startup is fail-closed if initialization fails |

The generic `draft-dflash` type is deliberate. It reads the draft head from the GGUF and selects the matching implementation. The measured Muse Glimmer artifact carries the DFlash2 selector/convolution metadata and therefore runs as `draft-dflash2` without users spelling that implementation name.

`--spec dflash` does not itself supply weights. It requires `--spec-draft-model`/`-md` or an HF repository with a resolvable `dflash` sidecar. If the draft is absent or cannot initialize, server startup must fail rather than silently falling back to dense.

Scalar overrides remain ordered CLI overrides for experiments. Example:

```sh
llama-server ... --spec dflash -md dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf --spec-draft-n-max 7
```

The lower-level `--spec-type` interface remains available for advanced methods and backward compatibility. It is not the consumer preset interface.

Point-of-use disclosure required at startup and in help:

```text
experimental DFlash speculative decoding enabled; output quality validation is pending; greedy outputs are not guaranteed to be bitwise stable
```

The quickstart's external enum remains `--spec none|ngram|dflash`. For transitional compatibility with already published runtime tarballs, the quickstart may use legacy `--spec-type ngram-cache` for `ngram` when the server binary does not yet advertise the new preset. There is no legacy complete preset for `dflash`; it requires a runtime containing the new flag plumbing when launched through the preset path.

## 3. Draft artifact production and distribution decision

Distribute the draft in the model repository, not the runtime repository:

```text
VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
```

Rationale: it is model weight data paired to this target lineage, belongs beside the target GGUF in the user download flow, and is not a runtime binary or build artifact. Keeping the upstream filename is intentional: it makes clear that this is the BF16 Muse Glimmer lineage draft, not a draft retrained against Vaachas ternary hidden states.

Exact artifact identity:

| field | value |
|---|---|
| file | `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` |
| size | 2,959,526,912 bytes = 2.756 GiB = 2.960 GB decimal |
| sha256 | `b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235` |
| tensors | 81 total: 49 `Q8_0` + 32 `F32` |
| architecture metadata | `dflash`, block size 16, target layers `[2, 14, 26, 38, 50]`, sliding window 2048 |
| DFlash2 metadata | selector rank 256, selector top-k 16, convolution group size 16, convolution kernel size 2 |
| embedding/head | absent by design; runtime shares the target model's embedding and output head |

Provenance:

- upstream conversion repo: `ggml-org/Muse-Glimmer-1.5-30B-GGUF`
- conversion repo revision: `4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa`
- pinned BF16 target source revision: `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
- pinned BF16 assistant source revision: `f8417c127ef82fd30337acd210ea2a89c9f9f65c`
- source assistant: `meta-models/Muse-Glimmer-1.5-30B-assistant`
- license: Apache-2.0

Do not requantize or rewrite the artifact for publication. Redistribute the exact verified upstream bytes. The conversion recipe is informational only:

```sh
python convert_hf_to_gguf.py <Muse-Glimmer-1.5-30B-assistant-dir> \
  --target-model-dir <Muse-Glimmer-1.5-30B-target-dir> \
  --outtype q8_0 \
  --outfile dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
```

Publication verification is based on the pinned sha256 and size above, not on byte-reproducing a conversion locally.

`packaging/publish_dflash_draft.py` implements the publish/verify path:

```sh
# preflight against the current live model repo; expected to fail before publication
python packaging/publish_dflash_draft.py --verify-only

# publish using a locally staged artifact, or omit the path to download the pinned upstream artifact
HF_TOKEN=<write-token> python packaging/publish_dflash_draft.py [local-path-to-dflash-gguf]
```

The script verifies local size+sha256, uploads to the model repo if absent, verifies the remote LFS oid, updates `SHA256SUMS.txt`, and fails closed on mismatch. It deliberately does not edit the model-card README; that text requires human review.

Manual user verification after download:

```sh
sha256sum dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
# expected:
# b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235
```

The quickstart downloads this file only when `--spec dflash` is selected and verifies the sha256 before use, matching the model/mmproj/runtime download-verify pattern.

## 4. Memory contract

Correct the unit error before publishing: the measured adder is **3440 MiB = 3.359 GiB** (3.607 GB decimal), not 3.44 GiB.

Exclusive RTX 4090 measurement configuration: `-np 1`, context 32768, batch 2048, ubatch 512, Q8 draft fully on CUDA, greedy. Process memory after three measured requests:

| arm | server process memory | total GPU memory |
|---|---:|---:|
| dense | 13,296 MiB = 12.984 GiB | 13,306 MiB = 12.994 GiB |
| ngram-cache | 13,296 MiB = 12.984 GiB | 13,306 MiB = 12.994 GiB |
| DFlash-Q8 | 16,736 MiB = 16.344 GiB | 16,746 MiB = 16.354 GiB |
| DFlash adder | **+3,440 MiB = +3.359 GiB** | **+3,440 MiB = +3.359 GiB** |

The adder was identical in all three cycles and is 25.9% over the dense process footprint in that configuration.

Only the 32k text-only row above is directly measured. The rows below apply the measured adder to existing dense consumer guidance. Treat them as derived planning numbers, not independent measurements:

| configuration | dense guidance | derived DFlash total | status |
|---|---:|---:|---|
| text-only, 4k, 1 slot | 12.4 GiB | about 15.8 GiB | derived |
| text-only, 16k, 1 slot, quickstart CUDA config | 12.5 GiB | about 15.9 GiB | derived |
| text-only, 32k, 1 slot, benchmark config | 13.0 GiB process | 16.3 GiB process | measured |
| text-only, 64k, 1 slot | 13.2 GiB | about 16.6 GiB | derived |
| multimodal, 8k, 1 slot | 16.3 GiB | about 19.7 GiB | derived, unvalidated with DFlash |
| multimodal, active vision probe | 16.6 GiB | about 20.0 GiB | derived, unvalidated with DFlash |

Practical quickstart gates implemented for the release lane:

- text-only `--spec dflash`: require at least 20,000 MiB NVIDIA VRAM; 16 GB cards are rejected because the derived footprint leaves no practical driver/desktop margin;
- `--spec dflash --mm`: require a 24 GB-class NVIDIA GPU (23,000 MiB or more);
- CPU and macOS quickstart lanes reject `--spec dflash` in this release. Manual use there is unmeasured and unsupported;
- multi-slot serving is unsupported regardless of memory.

These are product-lane gates, not claims that DFlash cannot mechanically run elsewhere.

## 5. Output-stability facts and required disclosure

Existing repeated-cycle evidence, before the bounded root-cause experiment:

- all dense outputs were bitwise identical across the three repeated cycles;
- ngram-cache outputs were stable for most rows, but two prompts had one cycle diverge late in the generation;
- each DFlash prompt produced three distinct 512-token output hashes across the three cycles;
- one DFlash reasoning-cycle output exactly matched the dense output for all 512 tokens;
- divergent outputs preserved long shared prefixes and then branched at a single token position; no degenerate-output sanity check fired;
- the root cause is not yet isolated. Batch-shape/reduction-order numerical sensitivity is a plausible contributing mechanism, but the evidence does not prove it.

The honest disclosure sentence is therefore:

```text
DFlash is experimental: output quality validation is pending, and repeated greedy outputs are not guaranteed to be bitwise stable.
```

Do not write either of these stronger claims until measured:

- that DFlash output is bitwise equivalent to dense;
- that the divergence is definitely only batch-shape/reduction-order numerics.

## 6. Performance and acceptance facts allowed in release material

Single-stream facts may be quoted with their exact protocol:

- dense end-to-end 53.93 tok/s, ngram-cache 75.94 tok/s, DFlash-Q8 125.76 tok/s;
- DFlash/ngram paired geometric-mean wall speedup 1.679x;
- DFlash aggregate draft accounting: 11,246 draft tokens, 3,833 accepted, 765 verification steps, accept rate 0.34083, accept_len 6.010;
- acceptance is not comparable token-for-token with ngram because ngram drafted at most 3 tokens and DFlash up to 15;
- exact-repeat/maximally repetitive workloads remain a separate lane where ngram-cache can be unusually strong.

Multi-slot fact required wherever concurrency is discussed:

- at `-np 4`, DFlash was about 2.24x slower than dense on the measured RTX 4090 benchmark; do not enable it for multi-user serving.

## 7. Publishing checklist

Required order:

1. Merge the runtime `--spec` plumbing, fail-closed server behavior, disclosure text, quickstart wiring, and tests into `main`.
2. Build release runtime artifacts from the merged `main` commit through the normal public CI release-build path. Do not use private-machine binaries.
3. Publish the DFlash draft artifact to `VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF` with `packaging/publish_dflash_draft.py` and verify remote LFS oid plus `SHA256SUMS.txt`.
4. Update the model card in the same publication batch:
   - add the DFlash file, exact size, and sha256 to the files/download verification sections;
   - add the memory table rows or the measured adder with the same measured/derived distinction used above;
   - replace/extend the speculative-decoding section with `--spec none|ngram|dflash` semantics;
   - include the exact experimental quality/stability disclosure;
   - retain attribution that the draft is the unmodified BF16-lineage Muse Glimmer DFlash2 artifact, not a Vaachas-retrained draft.
5. Update the Windows `vaachas-quickstart.ps1` copy served from the runtime repo. It currently has no spec pass-through. Add a validated `-Spec`/`--spec` passthrough for `none|ngram|dflash`; the bash quickstart remains the enforcing layer.
6. Publish runtime tarballs first, then the updated quickstart. Do not sync a quickstart that prefers server `--spec` until the runtime tarballs containing that flag are live. The transitional ngram fallback exists only to avoid breaking older published runtimes.
7. Run the exact published quickstart on a clean 24 GB NVIDIA machine for these lanes: default `--spec none`, `--spec ngram`, and `--spec dflash`. Verify server startup, `/health`, a nonempty completion, the startup disclosure line for DFlash, and checksum behavior.
8. Verify failure behavior on a 16 GB NVIDIA machine or by controlling the visible GPU/memory environment: `--spec dflash` must fail before large downloads with the memory diagnostic.
9. Verify `--spec dflash` without `-md` fails server startup rather than silently running dense.

Artifact files required by end users:

| repo | file | required when |
|---|---|---|
| model repo | `vaachas-ternary-30b.gguf` | always |
| model repo | `mmproj-vaachas-ternary-30b.gguf` | vision only |
| model repo | `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` | `--spec dflash` only |
| runtime repo | platform runtime tarball | always |
| runtime repo | `vaachas-quickstart.sh` | Linux/macOS/WSL quickstart |
| runtime repo | `vaachas-quickstart.ps1` | Windows quickstart launcher |

## 8. Known limitations that must remain visible

- Output-quality validation is pending.
- Greedy bitwise output stability is not guaranteed.
- Single-user `-np 1` lane only; `-np 4` measured regression is about 2.24x.
- Quickstart support is NVIDIA CUDA-only in this release.
- Text-only quickstart lane requires at least 20,000 MiB VRAM; multimodal requires a 24 GB-class GPU.
- CPU, macOS/Metal, Vulkan, and HIP DFlash performance/memory are unmeasured.
- The draft was trained against BF16 target hidden states. Vaachas compressed hidden states, compressed embeddings, and compressed output head can reduce acceptance, though the measured single-stream acceptance remained useful.
- Long-session exact-repeat behavior was deliberately not measured in the paired benchmark; ngram-cache may be stronger for exact-repeat workloads.
- DFlash with multimodal input is mechanically unvalidated and has only derived memory guidance.

## 9. Output-stability experiment: DONE (2026-12-28)

The bounded experiment ran on an exclusive RTX 3090 with the release-candidate binary built from the PR head. Full results, machine/artifact fingerprints, and evidence locations: docs/DFLASH-OUTPUT-STABILITY-v1.md.

Results in one paragraph: dense greedy output is bitwise reproducible in every tested condition. Speculative output is not bitwise reproducible and is generally not bitwise identical to dense output; divergences branch after long shared prefixes at recurring near-tie positions with coherent continuations (floating-point effect, not corruption). ngram is reproducible across identical fresh processes but not across server reuse (speculator cache state). dflash varies even across identical fresh processes with `-fa` on or off; the kernel-level cause is not isolated and is the one residual anomaly that could still indicate a real bug (nondeterministic kernels vs uninitialized state - the evidence cannot distinguish them, and neither produces corruption signatures). The disclosure text in docs/speculative.md was updated accordingly.

Original protocol (kept for the record):

1. Start a fresh server for each repetition, same target/draft/binary hashes, greedy, fixed seed, fixed 512 tokens.
2. Repeat one fixed prompt at least five times with DFlash and compare full token arrays. This tests same-shape fresh-process determinism without prior-slot state.
3. In one long-lived server, repeat the same fixed prompt at least five times after clearing/reusing the slot in a controlled way. Compare with step 2 to isolate slot/cache state.
4. Repeat the same two experiments for ngram-cache and dense as controls.
5. If fresh-process DFlash is stable but long-lived-server output is not, inspect slot rollback/KV/cache state. If fresh-process output is already unstable, inspect CUDA kernel determinism and batch-shape-dependent reduction order.
6. Record first divergent token index, shared-prefix length, draft/accept counts, verification steps, and whether the dense output is a prefix or exact match.

The output of that experiment can sharpen the disclosure. It must not be rewritten into a correctness or root-cause claim before the evidence exists.
