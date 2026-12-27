# DFlash integration-surface inventory v1

- Spike phase: 0, integration-surface inventory only
- Date: 2026-12-27
- Runtime branch/input: `dflash-spike`, based on `main` commit `e128a5b121a8388c53007053ed52d2f02daac994`
- Upstream research tip used for post-base checks: `a7309679fed956cbe27856a5e013835b8c658db5` (`master`, 2026-12-27)

## Executive verdict

The Vaachas runtime does **not** need a DFlash feature port. Its stated upstream base, `5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`, already postdates all three upstream DFlash merge commits. After CRLF normalization, the central upstream DFlash and Muse Glimmer files in the runtime are byte-identical to that upstream base.

The integration problem is therefore:

1. validate that the already-present upstream DFlash2 path survives the Vaachas runtime and artifact combination;
2. measure acceptance degradation from the ternary/compressed-target distribution shift;
3. selectively backport at most one currently known post-base DFlash optimization, `1d113fe07aaf9ab8cd2348b386df10c6df711374`, if the target/draft device topology needs it.

A full upstream merge or a reimplementation is not justified by the evidence.

## Evidence method and constraints

The runtime repository is a squashed/imported fork history, not a normal git fork with upstream ancestry. Its first commit is `8829786f495abe664251d213b4f28036f9ce33d0`, whose message states:

> Derived from ggml-org/llama.cpp (upstream base commit 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098).

Because the runtime working tree uses CRLF in many files while upstream uses LF, raw byte diffs are misleading. File comparisons below compare git blobs at exact commits after replacing CRLF with LF. The comparison input was runtime `main` `e128a5b121a8388c53007053ed52d2f02daac994` versus upstream base `5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`.

Artifact metadata was read locally from the validated shipping artifact identity:

- public repo: `VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF`, revision `d7752abcee44dea43706db402b269a0e9a2393a0`
- public file name: `vaachas-ternary-30b.gguf` (the multimodal companion is `vaachas-ternary-30b-mmproj.gguf`, not used by the text-only first gate)
- sha256: `2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6`

Remote draft GGUF metadata was inspected anonymously with HTTP range reads of the GGUF headers. No tokens or credentials were used.

## 1. Upstream base versus the three DFlash merge commits

Upstream base:

- `5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`
- date: 2026-12-22
- subject: `CUDA: optimize software UE4M3 and F8_E4M3 to fp32 decode on HIP (#33149)`

Ancestry checks with `git merge-base --is-ancestor <commit> 5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`:

| upstream commit | subject | ancestor of runtime base? |
|---|---|---:|
| `d1b34251bc57b696a5c91968069f8a0e6be13ef4` | `spec : add DFlash support (#22105)` | yes |
| `b10f9ca58c89ccfc3653ac01e979dd085d582b76` | `spec : add DFlash2 support (local convolution + candidate selector) (#27342) (#27816)` | yes |
| `32bdc3a89e6528d3e419024c833c5dabf32c7541` | `spec + model: refactor DFlash based speculative decoding methods (#32016)` | yes |
| `1d113fe07aaf9ab8cd2348b386df10c6df711374` | `llama : gather DFlash target features on the target device (#35642)` | no |

Notes:

- The three upstream landings are single-parent squash commits on master. For PR #27342 the effective master landing is `b10f9ca58c89ccfc3653ac01e979dd085d582b76`; its subject contains both `#27342` and `#27816`. That is the exact commit used for the ancestry and cherry-pick surface in this inventory.
- The refactor commit `32bdc3a89e6528d3e419024c833c5dabf32c7541` split the implementation into `draft-dflash`, `draft-dflash2`, `draft-dspark`, and `draft-lilicorr`. The upstream PR discussion records validation on real weights for four heads, including DFlash on Muse Glimmer 30B.
- The base already includes important post-refactor fixes and optimizations through 2026-12-22, including `ffed92e8` optional attention biases, `c0c90515` DFlash input-width sanity checks, `c67eecf6` erf GELU handling, `d316259b` draft/target compute-buffer sharing, `eb5ae105` draft-device feature-buffer checks, `58b4833a` removal of redundant DFlash2 copies/repeats, and `841b0c28` DFlash-aware fit measurement.

### Merge sizes for orientation only

These are upstream diff sizes, not work still to do in Vaachas:

| commit | diffstat summary |
|---|---|
| `d1b34251` | 14 files, 712 insertions, 9 deletions; initial `common/speculative.cpp`, conversion, `src/models/dflash.cpp`, arch/model wiring |
| `b10f9ca5` | 15 files, 538 insertions, 24 deletions; DFlash2 convolution, candidate selector, GGUF metadata/tensors |
| `32bdc3a8` | 15 files, 2267 insertions, 1727 deletions; refactor into per-method graph/classes and drivers |

## 2. True merge/cherry-pick surface in the Vaachas runtime

### 2.1 Core files already identical to upstream base

After CRLF normalization, these files are byte-identical between runtime `main` and upstream base `5c9cd370`:

| file | normalized sha256 prefix |
|---|---:|
| `src/models/muse-glimmer.cpp` | `2aafdd43fbe7e52f` |
| `src/models/dflash.cpp` | `1a43e2a715a339f3` |
| `src/models/dflash2.cpp` | `dc91708c13d061c2` |
| `src/models/models.h` | `1f022dfd375f8aaf` |
| `common/speculative.h` | `88bd3f48df0a6beb` |
| `common/arg.cpp` | `0af14e1b41b22e46` |
| `common/common.cpp` | `794268fc7421cf7a` |
| `common/common.h` | `50df3417b269d938` |
| `docs/speculative.md` | `461e92a6d194a65b` |
| `src/llama-arch.cpp` | `5f9294dcc9a05a69` |
| `src/llama-arch.h` | `ead917b6a322588e` |
| `src/llama-context.cpp` | `391294e0046541bb` |
| `src/llama-context.h` | `83da65ba38218c42` |
| `src/llama-cparams.cpp` | `95ab4b7b72851eb3` |
| `src/llama-cparams.h` | `ad6670e97cde83e1` |
| `src/llama-hparams.cpp` | `566d05fae80e8856` |
| `src/llama-hparams.h` | `6acbe136c83e0a21` |
| `conversion/muse_glimmer.py` | `a111d0f6a4ef5faa` |
| `conversion/qwen.py` | `373e839a6de03337` |
| `gguf-py/gguf/tensor_mapping.py` | `b5294092c28528c9` |
| `gguf-py/gguf/gguf_writer.py` | `ca1e9c1b2e66a9e7` |

The model sources are globbed into the build by `src/CMakeLists.txt` (`file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")`), so `dflash.cpp` and `dflash2.cpp` are compiled when present.

### 2.1.1 Complete union of paths touched by the three upstream landings

Across `d1b34251`, `b10f9ca5`, and `32bdc3a8`, the union contains 29 distinct paths. At runtime `main` versus upstream base `5c9cd370`, the normalized comparison is:

| status | count | paths |
|---|---:|---|
| identical | 22 | `common/common.h`; `conversion/__init__.py`; `conversion/qwen.py`; `docs/speculative.md`; `src/llama-arch.cpp`; `src/llama-arch.h`; `src/llama-context.cpp`; `src/models/dflash.cpp`; `src/models/models.h`; `tests/test-llama-archs.cpp`; `gguf-py/gguf/gguf_writer.py`; `gguf-py/gguf/tensor_mapping.py`; `src/llama-ext.h`; `src/llama-hparams.h`; `common/arg.cpp`; `common/speculative.h`; `examples/speculative-simple/speculative-simple.cpp`; `src/models/dflash2.cpp`; `src/models/dspark.cpp`; `src/models/lilicorr.cpp`; `tools/cli/README.md`; `tools/server/README.md` |
| intentionally divergent | 6 | `common/speculative.cpp`; `gguf-py/gguf/constants.py`; `src/llama-graph.cpp`; `src/llama-model.cpp`; `src/llama-model.h`; `include/llama.h` |
| absent in both trees at the base | 1 | `tests/test-backend-ops.cpp`, because upstream split it before the base in `ef5421c58de4dc8a16d43b920701f5e83589621c` |

No file touched by the three DFlash landings is missing only from the runtime. The six divergent files are the actual cherry-pick/merge-conflict surface and are analyzed individually below.

### 2.2 DFlash-relevant differences that are not integration blockers

`common/speculative.cpp` differs from upstream base in only two small ngram-cache hunks, far below the DFlash driver line range:

- runtime `common/speculative.cpp:2958-2965`: ngram-cache draft length uses `config.params.draft.n_max` instead of upstream's hardcoded `8`.
- runtime `common/speculative.cpp:3103-3110`: the corresponding `n_max` calculation uses the configured draft maximum.

`include/llama.h` differs by one upstream-only line:

- upstream has `LLAMA_FTYPE_MOSTLY_PTQ1_0 = 143`; the runtime removes it while adding Vaachas private tensor types at high enum values.

`gguf-py/gguf/constants.py` has the matching Python-side divergence: upstream `PTQ1_0` enum/type-size entries are replaced by the five Vaachas enum entries and their exact block-width/type-size metadata.

This does not affect the Muse Glimmer DFlash drafts under consideration: their tensors are standard upstream `BF16`, `F32`, `Q4_K`, `Q4_0`, or `Q8_0` types, not upstream `PTQ1_0` and not Vaachas private types. The official INT4 draft file has file type `MOSTLY_Q4_K_M`; its exact tensor allocation is mixed precision, with `Q4_K` used for the quantized matrices.

### 2.3 Vaachas-specific divergence surface

The meaningful fork differences cluster in the weight format and generic Hadamard/model-loading machinery:

- `ggml/include/ggml.h:263-268`: private types `GGML_TYPE_VT3W6656_V2` through `GGML_TYPE_VQ4G128_V2`, enum values 149-153.
- `ggml/src/ggml.c:722-761` and `1067-1101`: CPU dequantization traits for those types.
- `ggml/src/ggml-cuda/vaachas.cu` and `ggml/src/ggml-cuda/vaachas.cuh`: CUDA direct matmul/quantization support.
- `src/llama-model.cpp:2310-2342`: parsing/validation of `vaachas-per-weight` sign metadata.
- `src/llama-model.cpp:2351-2357`: Muse Glimmer is explicitly allowed as a verified Hadamard-aware architecture.
- `src/llama-model.cpp:2411-2413`: inverse lookup tables are rejected in `vaachas-per-weight` mode.
- `src/llama-model.cpp:2547-2621`: per-weight named sign vectors are resolved, width-checked, uploaded, and attached to the transform.
- `src/llama-graph.cpp:1839-1867`: Hadamard-transformed inputs are cached by `(input, rotation, signs)` rather than upstream's `(input, rotation)`.
- `src/llama-model-loader.cpp`, `src/llama-mmap.cpp`: mmap/repack memory handling changes unrelated to DFlash control flow.

Crucially, the shared allocator/backend infrastructure used by upstream's draft compute-buffer sharing is still identical in these files:

- `ggml/include/ggml-alloc.h`
- `ggml/include/ggml-backend.h`
- `ggml/src/ggml-alloc.c`
- `ggml/src/ggml-backend.cpp`
- `ggml/src/ggml-impl.h`
- `tests/test-alloc.cpp`

### 2.4 Missing post-base DFlash work

Within `5c9cd370..a7309679` upstream master, the only commit matching DFlash is:

- `1d113fe07aaf9ab8cd2348b386df10c6df711374`, 2026-12-24, `llama : gather DFlash target features on the target device (#35642)`

It changes only `src/llama-context.cpp` and `src/models/dflash.cpp` (31 insertions, 3 deletions). It lets the row gather run on the target feature buffer's device when the draft is on a different device, avoiding a whole-buffer copy before `GET_ROWS`.

Because the runtime's two files are identical to the pre-change upstream base, this patch should apply almost mechanically. It is optional for the first single-GPU Vaachas proof-of-concept: when target and draft share the same GPU, the existing device-buffer path is already available. It becomes relevant for split/multi-device topologies.

A path audit of `src/models/dflash*.cpp`, `src/models/dspark.cpp`, `src/models/models.h`, `common/speculative.*`, `conversion/qwen.py`, `conversion/muse_glimmer.py`, and `docs/speculative.md` in the same post-base span found only two other touches: `29bf7a1b` adds GLM-5.4 fields in `models.h`, and `cc69a1f7` changes simple/MTP multimodal embedding batching in `common/speculative.cpp`. Neither changes the Muse Glimmer DFlash2 path. Broadening that audit to all 29 landing paths plus the extraction infrastructure in `src/llama-context.cpp`, `src/llama-graph.*`, `src/llama-model.*`, `src/llama-ext.h`, and `include/llama.h` adds only `358311e5` (Granite residual scaling), `6db905fd` (server video input), `aa23e881` (server embedding-pool API), and `38eff130` (MoE mmap prefetch). None is a DFlash behavioral fix.

## 3. How upstream Muse Glimmer hidden-state extraction works

### 3.1 Layer numbering and metadata

The BF16 and INT4 assistant HF configs both contain:

```json
"dflash_config": {
  "target_layer_ids": [1, 13, 25, 37, 49],
  "block_size": 16,
  "mask_token_id": 201818,
  "conv_kernel_size": 2,
  "conv_group_size": 16,
  "selector_rank": 256,
  "selector_top_k": 16
}
```

The converter maps those recorded-output ids to runtime layer-input ids by adding one:

- `conversion/qwen.py:1008-1015`: reads `target_layer_ids` and writes `[i + 1 for i in target_layer_ids]` for non-Inkling targets.
- `conversion/qwen.py:1016-1026`: optional tap metadata selects layer input versus attention input. Muse Glimmer uses the default layer-input tap.

The resulting GGUF metadata in both the official INT4 drafter and the ggml-org BF16-assistant conversions is:

```text
dflash.target_layers = [2, 14, 26, 38, 50]
dflash.block_size = 16
dflash.conv_kernel_size = 2
dflash.conv_group_size = 16
dflash.selector_rank = 256
dflash.selector_top_k = 16
dflash.attention.sliding_window = 2048
dflash.attention.sliding_window_pattern = [true, true, true, true, true]
tokenizer.ggml.mask_token_id = 201818
```

Operational consequence for Phase 1: instrument runtime layer-input ids `[2, 14, 26, 38, 50]`. These correspond to the HF-config recorded-output ids `[1, 13, 25, 37, 49]` through the converter's explicit `+1` mapping. Since the input to zero-based runtime layer `L` is the residual output of layer `L-1`, these taps are post-layer outputs for zero-based layers `[1, 13, 25, 37, 49]`. Do not accidentally measure ids `[1, 13, 25, 37, 49]` in the runtime API.

### 3.2 Target-side capture

`src/models/muse-glimmer.cpp` is identical to upstream and already contains the extraction hook:

- `src/models/muse-glimmer.cpp:69-71`: the normalized token embedding initializes `inpL`.
- `src/models/muse-glimmer.cpp:79-82`: at the start of each layer, `res->t_layer_inp[il] = inpL` records the layer input before attention/FFN computation.
- `src/models/muse-glimmer.cpp:162-163`: the residual output becomes the next layer input.

The public extraction API and buffers already exist:

- `include/llama.h:1215-1227`: `llama_set_embeddings_layer_inp`, `llama_get_embeddings_layer_inp`, device-buffer mode, and `llama_supports_embd_row`.
- `src/llama-context.cpp:1763-1776`: enabling a layer input sets `cparams.embeddings_layer_inp[lid]` and forces scheduler reserve.
- `src/llama-graph.cpp:1693-1698`: in host-copy mode, enabled layer inputs become graph outputs.
- `src/llama-context.cpp:3183-3214`: host extraction copies each enabled layer tensor into `embd_layer_inp` rows.
- `src/llama-context.cpp:1838-1892`: device mode allocates `[n_enabled_layers*n_embd, n_batch]` on the output device.
- `src/llama-graph.cpp:4927-4955`: device mode writes rows into that buffer in ascending layer-id order.

### 3.3 Speculative-driver feature injection

The upstream DFlash driver is in `common/speculative.cpp` and is unchanged in the relevant range:

- `common/speculative.cpp:984-1012`: the DFlash implementation keeps a noise-token batch, an injection batch, and `features_buf` shaped as `[n_chunk, n_target_layers*n_embd]`.
- `common/speculative.cpp:1051-1058`: target layer metadata and target/draft hidden sizes are read; for Muse Glimmer the fused feature width is `5*6656 = 33280`.
- `common/speculative.cpp:1132-1135`: the driver enables extraction for every `target_layer_ids[k]` on the target context.
- `common/speculative.cpp:1151-1165`: device features are used when the layer ids are ascending and `llama_supports_embd_row` succeeds; `LLAMA_DFLASH_DEV=0` forces host copies.
- `common/speculative.cpp:1297-1310`: host mode gathers each target layer row into `features_buf` in draft-metadata layer order.
- `common/speculative.cpp:1312-1318`: injection batches carry embedding rows of width 33280 into the draft context.
- `common/speculative.cpp:1277-1288`: device mode instead uses `add_embd_row` row references into the target's device buffer.

Draft-side feature processing:

- `src/models/dflash.cpp:282-297`: injection input is either host embeddings or `GET_ROWS` from the target device buffer.
- `src/models/dflash.cpp:299-317`: optional per-tap norm, then `fc` projects `[33280, n_tokens]` to hidden width 6656, followed by encoder output norm.
- `src/models/dflash.cpp:411-455`: the fused features are projected into per-draft-layer K/V and written into the draft KV cache.

Draft generation:

- `common/speculative.cpp:1021-1027` and `1687-1708`: DFlash/DFlash2 produce at most `block_size - 1` draft tokens; for block size 16 the correct `--spec-draft-n-max` is 15.
- `common/speculative.cpp:1331-1357`: the noise block is `[id_last, MASK, ...]`.
- `src/models/dflash.cpp:575-580`: block attention is cache-aware and non-causal.
- `src/models/dflash2.cpp:114-208`: DFlash2 packs top-k candidates and pairwise transition scores into `h_nextn`.
- `common/speculative.cpp:1771-1800` and following: the CPU driver walks that selector lattice.

## 4. Interaction with Vaachas Hadamard weights

### 4.1 What the shipping artifact actually contains

The validated artifact metadata says:

```text
general.architecture = muse-glimmer
muse-glimmer.block_count = 52
muse-glimmer.embedding_length = 6656
prism.hadamard.version = 1
prism.hadamard.block_size = 512
prism.hadamard.transform = normalized-sylvester-walsh-hadamard
prism.hadamard.axis = input-last-dimension
prism.hadamard.sign_mode = vaachas-per-weight
prism.hadamard.weight_names = 416 entries
vaachas.hadamard.weight_signs = 416 entries
prism.hadamard.inverse_weight_names = absent
```

The 416 folded weights are the attention/MLP block matrices: 52 layers times 8 matrices per layer (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_gate`, `ffn_gate`, `ffn_up`, `ffn_down`). There are four named sign arrays:

- `attention4096`, length 4096
- `attention6656`, length 6656
- `mlp6656`, length 6656
- `mlp19968`, length 19968

The artifact tensor table contains:

| tensor | type | shape | bytes |
|---|---|---:|---:|
| `token_embd.weight` | `VQ4G128_V2` | `[6656, 202048]` | 695,045,120 |
| `output.weight` | `VQ4G128_V2` | `[6656, 202048]` | 695,045,120 |
| attention/MLP matrices | `VT*` ternary types | per layer | most model payload |

The exact custom-type counts in the artifact are: 208 `VT3W6656_V2` attention tensors (`attn_q`, `attn_k`, `attn_v`, `attn_gate`), 52 `VT3W4096_V2` attention-output tensors, 104 `VT2W6656_V2` MLP gate/up tensors, 52 `VT2W19968_V2` MLP down tensors, and 2 `VQ4G128_V2` embedding/head tensors.

The token embedding and output head are compressed, but they are **not** in `prism.hadamard.weight_names` and there are no inverse lookup tables.

### 4.2 Why the tap is not a rotated hidden state

The mathematical layout is explained in `src/llama-model.cpp:2364-2365`:

- a folded weight is `W_f = W*D*H`;
- because `H*H = I` and `D*D = I`, the graph computes `W*x` as `W_f*(H*(D*x))`.

Runtime implementation:

- `src/llama-graph.cpp:1839-1867`: `build_hadamard_input` multiplies by per-weight signs `D`, applies the Hadamard rotation `H`, and caches the result. The unrelated grouped-head tensor-layout permutation path is not used by this dense Muse Glimmer artifact.
- `src/llama-graph.cpp:1919-1924`: this transformed input is used only inside `build_lora_mm` for the folded matrix multiplication.
- `src/models/muse-glimmer.cpp:79-82`: the DFlash tap records `inpL` before any of that layer's matrix-specific sign/Hadamard transforms.

Therefore the extracted hidden state remains in the model's primal hidden-state basis. The Hadamard/sign transform is an internal matmul input transform, not a persistent change of basis in the residual stream. Distribution shift at the taps should be interpreted as accumulated ternary/compression computation error, including whatever error geometry the folded-weight representation induces. It is not a simple missing inverse rotation at the extraction point.

This distinction matters for instrumentation: Phase 1 should compare the raw tapped hidden states directly against BF16 donor layer inputs. No additional Hadamard inverse or sign correction should be applied to the tapped vectors.

### 4.3 Quantized tensor sharing is structurally upstream-compatible; backend support is the real gate

The draft will use target tensors through `ctx_other`. The Vaachas artifact has no external `*.scale` or `*.input_scale` tensors: the custom blocks carry their own coefficients. Therefore sharing the Vaachas tables does not depend on external scale-tensor lookup. For completeness, upstream already has the generic fallback needed by external-scale formats:

- `src/llama-graph.cpp:1901-1907`: `get_weight_scale` first checks the draft, then `ctx_other`'s target model scales.
- `src/llama-graph.cpp:1910-1916`: same for input scales.

The actual Vaachas-specific requirement is simpler and more direct: the backend executing the draft graph must support `GET_ROWS` and `MUL_MAT` for the target's `VQ4G128_V2` embedding/head tensors, or the scheduler must provide a correct fallback. On CUDA this support is explicit: `ggml/src/ggml-cuda/getrows.cu:326-329` implements dequantizing `GET_ROWS` for `VQ4G128_V2`, `ggml/src/ggml-cuda/ggml-cuda.cu:3766-3795` advertises that support, and `ggml/src/ggml-cuda/vaachas.cu:5208-5223` is part of the direct `VQ4G128_V2` matmul path. CPU dequantization traits also exist for all custom types. The remaining mechanical risk is cross-context backend/buffer placement and memory sizing, so the load path still requires empirical validation rather than a blind success assumption.

## 5. Embedding and LM-head sharing mechanics

### 5.1 Upstream design

The draft model loader deliberately makes target-sized tables optional:

- `src/models/dflash.cpp:112`: `token_embd` is `TENSOR_NOT_REQUIRED`.
- `src/models/dflash.cpp:141-143`: `output` is optional; full-vocab drafts can share the target's head through `ctx_other`.
- `src/models/dflash.cpp:319-329`: `get_tok_embd` returns the draft table if present, otherwise requires the target model's `tok_embd` through `ctx_other`.
- `src/models/dflash.cpp:331-341`: `get_lm_head` does the same for `output`.
- `src/models/dflash.cpp:517-525`: noise tokens are embedded with that shared table.
- `src/models/dflash.cpp:656-676`: draft logits are computed with that shared head and then passed to the DFlash2 selector.

The converter normally does not copy target tables into the draft. It only does so in the special `mask_embedding.pt` path that patches the mask embedding row:

- `conversion/qwen.py:1049-1107`: if `mask_embedding.pt` exists, target embeddings/head are read and emitted; otherwise the draft remains dependent on runtime sharing.

### 5.2 Verified draft GGUF contents

HTTP-range GGUF header inspection confirms that all inspected preconverted drafts have 81 tensors and contain **neither** `token_embd.weight` **nor** `output.weight`. The counts below are GGML tensor types, not GGUF file types:

| file | source repo | size | exact tensor-type counts |
|---|---|---:|---|
| `dflash-Muse-Glimmer-1.5-30B-BF16.gguf` | `ggml-org/Muse-Glimmer-1.5-30B-GGUF` | 5.176 GiB | 49 BF16 + 32 F32 |
| `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` | same | 2.756 GiB | 49 Q8_0 + 32 F32 |
| `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` | same | 1.466 GiB | 49 Q4_0 + 32 F32 |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | 1.755 GiB | 36 Q4_K + 13 BF16 + 32 F32; file type `MOSTLY_Q4_K_M` |

This is intentional upstream design, not a broken conversion. Sharing avoids duplicating the target's two tables. In the Vaachas artifact those tables total 1.295 GiB in their compressed `VQ4G128_V2` representation; BF16 copies would total 5.010 GiB.

### 5.3 Numeric consequence specific to Vaachas

Mechanical sharing is compatible, but numerical sharing is not free:

1. The DFlash hidden-state taps are compressed-target hidden states.
2. The draft's anchor/noise token embeddings are read from the target's compressed `VQ4G128_V2` embedding table.
3. The draft's output logits are produced through the target's compressed `VQ4G128_V2` LM head.

The Phase 1 hidden-state measurement isolates only item 1. End-to-end acceptance in Phase 2 will include all three. This is a broader acceptance-shift surface than the original hidden-state-only framing, but it does not affect correctness because the target verifies every token.

If acceptance is poor despite high hidden-state similarity, a follow-up experiment should test a custom draft conversion carrying higher-precision embeddings/head. That is a memory-versus-acceptance tradeoff, not a frozen-target-format change.

### 5.4 Logit-transform watch item

The target uses:

- `muse-glimmer.logit_scale = 0.1961161345243454`
- `muse-glimmer.final_logit_softcapping = 20.0`

Neither the official INT4 DFlash2 GGUF nor the ggml-org BF16-assistant GGUF carries corresponding `dflash.logit_scale` or `dflash.final_logit_softcapping` metadata. `src/models/dflash.cpp:665-676` applies those transforms only when present in draft metadata. This is upstream behavior with the published artifacts, not a Vaachas regression, and upstream was validated against Muse Glimmer. It is still a watch item because DFlash2 unary logit magnitudes enter the selector (`src/models/dflash2.cpp:137-176`). Do not "fix" this unilaterally before measuring; changing it would diverge from the validated upstream artifact semantics.

## 6. Exact checkpoint pairing and download sources

### 6.1 Vaachas donor and exact lineage-paired draft

Vaachas is a numerical-compression derivative of:

- target donor: `meta-models/Muse-Glimmer-1.5-30B`
- current metadata revision: `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
- initial weight-release commit: `e1a4fc2f5a3efc1f167d4146ce521a2ecf64c48a`

The exact lineage-paired BF16 DFlash2 assistant is:

- draft: `meta-models/Muse-Glimmer-1.5-30B-assistant`
- current metadata revision: `f8417c127ef82fd30337acd210ea2a89c9f9f65c`
- initial weight-release commit: `3fffa01925e89b6f4c327e7e36b26bd056c2a3b7`
- architecture: `DFlash2DraftModel`
- dtype: `bfloat16`

The HF commit history for each of these two repositories has only the initial release commit and the later model-card commit listed above; there is no post-release weight-update commit. Thus the revisions above pin the exact public weight lineage even though the Vaachas GGUF itself does not store the donor HF revision.

Meta's [speculative-decoding documentation](https://dev.meta.ai/docs/muse-glimmer/spec-decode) states that this assistant is the draft for the BF16 checkpoint. It also states that a draft model works only with the version it was trained for, and that each checkpoint has its own draft model.

### 6.2 Practical preconverted BF16-lineage drafts

`ggml-org/Muse-Glimmer-1.5-30B-GGUF` contains automated GGUF conversions of both the BF16 target and the BF16 assistant. Its `.src_sha` pins:

```text
PRIMARY=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
DFLASH=f8417c127ef82fd30337acd210ea2a89c9f9f65c
```

The conversion repository revision is `4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa`.

Useful draft files:

```text
dflash-Muse-Glimmer-1.5-30B-BF16.gguf  5.176 GiB
dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf  2.756 GiB
dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf  1.466 GiB
```

The same revision also contains the BF16 target conversion `Muse-Glimmer-1.5-30B-BF16.gguf` (51.898 GiB), which is the natural upstream-llama.cpp reference for the Phase 1 hidden-state measurement if network/storage cost is acceptable.

Anonymous download example:

```bash
hf download ggml-org/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --revision 4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa \
  --local-dir ./models
```

For the first Vaachas mechanical experiment, `Q8_0` is the best default arm: it is close to the BF16-lineage assistant numerically and much smaller than BF16. It is still a quantized draft, so it is not an exact numerical reference. BF16 is the clean numerics control if VRAM allows, and `Q4_0` is the memory-sensitive arm. Acceptance attribution is strongest when at least the BF16-lineage `Q8_0` and BF16 arms are compared.

### 6.3 Official Meta INT4/Q4_K draft: present but not exact Vaachas pairing

The file named in the exploration brief does exist:

- repo: `meta-models/Muse-Glimmer-1.5-30B-GGUF`
- repo revision: `916bf4e6737f6e99751310a7d4c569f21da516aa`
- file: `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
- size: 1.755 GiB

However, Meta documents it as the GGUF/INT4 checkpoint's paired draft. Its unconverted source is:

- `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`
- current metadata revision `1966a87abdb368b106ae19d1382667ecf6d0b928`
- initial weight-release commit `993b4fba8e7acc065d96c5d13fa0b1cf008f6edc`
- quantization config `fractional_q4`, group size 256

The official INT4 target and assistant are quantization-aware-training artifacts paired with the official INT4 target, not simply the BF16 assistant with post-training quantization applied. Therefore this file is **not** the exact lineage pairing for Vaachas, whose donor is the BF16 checkpoint. It is still a legitimate secondary experimental arm because Vaachas is also a low-bit compressed target, but results must not be described as BF16-reference acceptance.

Anonymous download example:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --revision 916bf4e6737f6e99751310a7d4c569f21da516aa \
  --local-dir ./models
```

### 6.4 Runtime invocation shape

Meta's llama.cpp usage pattern is:

```bash
llama-server \
  -m <target.gguf> \
  -md <dflash-draft.gguf> \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 15 \
  --jinja \
  -c 32768
```

The CLI options already exist in the runtime at `common/arg.cpp:4374-4517`, including `--spec-draft-n-max`, `--spec-draft-n-ubatch`, `--spec-draft-device`, `--spec-draft-ngl`, `--spec-draft-model`, and `--spec-type`.

## 7. Memory and validation surface relevant to integration

Memory components beyond the target:

1. draft weights: 1.466 GiB (`Q4_0`), 1.755 GiB (official INT4/Q4_K-named mixed-quant file), 2.756 GiB (`Q8_0`), or 5.176 GiB (BF16);
2. draft KV cache: all 5 Muse draft layers use the SWA cache. In the default non-unified mode, `src/llama-kv-cache-iswa.cpp:69-105` allocates `PAD256(min(n_ctx_seq, 2048 + draft_n_ubatch))` positions. At fp16 K/V each position costs `8 KV heads * 128 head dim * 2 tensors * 2 bytes = 4096` bytes per layer. Thus the sliding-window payload alone is 40 MiB per sequence, but the default `draft_n_ubatch = 512` allocation is 2560 positions and 50 MiB per sequence; `draft_n_ubatch = 2048` reaches 4096 positions and 80 MiB per sequence;
3. target feature buffer: `5*6656*n_batch*4` bytes in device mode, with equivalent per-layer extraction rows materialized in host memory in host-copy mode. That is 65 MiB at `n_batch=512` and 260 MiB at the default logical `n_batch=2048`;
4. draft compute buffers and CUDA graph/workspace overhead, partly reduced when upstream's parent/child compute-buffer sharing applies (`src/llama-context.cpp:880-913` and the eligibility checks at `src/llama-context.cpp:955-1008`);
5. no additional copy of target token embeddings or LM head.

The current validated Vaachas text-only footprint is about 12.4-13.2 GiB on a 24 GB consumer card depending on context. The draft should fit comfortably on 24 GB in the Q4_0/Q8_0 arms. On 16 GB it may be tight at long context even though embeddings/head are shared.

Upstream already has a real-weight speculative-method harness at `tools/server/tests/unit/test_spec_methods.py`. It reads the exact cumulative `/metrics` keys `llamacpp:spec_decode_num_draft_tokens_total`, `llamacpp:spec_decode_num_accepted_tokens_total`, and `llamacpp:spec_decode_num_drafts_total` (`tools/server/tests/unit/test_spec_methods.py:152-164`), then computes `accept_rate = accepted_tokens / draft_tokens` and `accept_len = 1 + accepted_tokens / drafts` (`tools/server/tests/unit/test_spec_methods.py:197-198`). That harness is model-specific to small upstream test artifacts, but its metric protocol is directly reusable for the Vaachas proof-of-concept.

The release documentation currently warns that speculative decoding is validated only for single-user operation in the Vaachas runtime. DFlash upstream has multi-sequence machinery, but multi-slot Vaachas operation is a separate validation problem. The first integration gate should remain single-slot, matching the strategic single-stream use case.

## 8. Integration options and cost estimate

### Option A: validate existing implementation plus selective backport (recommended)

Work content:

1. build the existing runtime with no DFlash porting changes;
2. run a stock/upstream Muse Glimmer plus DFlash2 sanity pair if practical, to establish runtime behavior independent of Vaachas numerics;
3. run Vaachas target plus BF16-lineage DFlash2 draft;
4. debug mechanical failures in quantized shared embedding/head use, feature extraction, backend ops, memory sizing, and server wiring;
5. measure acceptance through existing `/metrics` counters;
6. optionally apply `1d113fe0` for multi-device feature gather;
7. document single-slot support and memory limits.

Estimated cost: **3-5 ideal engineer-days** to a measured proof-of-concept, assuming no kernel bug beyond wiring/validation. This excludes the Phase 1 hidden-state instrumentation experiment itself, model download time, and cross-arch backend validation. Add **2-4 ideal engineer-days** for production hardening, docs, CI/release validation, and regression tests after a positive go decision.

Advantages:

- uses upstream-reviewed code already present and validated on Muse Glimmer;
- smallest diff against the shipping runtime;
- no format change;
- preserves future upstream cherry-pickability;
- fastest path to the decisive acceptance measurement.

Risks:

- hidden-state or embedding/head quantization shift may make acceptance poor;
- mechanical validation may expose backend-specific custom-type issues;
- memory pressure on 16 GB cards remains unresolved.

### Option B: merge current upstream master

This is not a normal merge because the runtime history is squashed/imported without upstream git ancestry. Even if a merge were constructed externally, the `5c9cd370..a7309679` upstream span contains 90 commits touching 341 files, with 38,462 insertions and 4,434 deletions. Most of that is unrelated to DFlash and some of it intersects ggml quantization/backend files where Vaachas is deliberately divergent.

Estimated cost: **10-20 ideal engineer-days** before meaningful validation, with high regression risk.

Benefit: low. The only currently known missing DFlash-specific commit is `1d113fe0`, a 31-insertion/3-deletion optimization that can be backported directly.

Verdict: reject for this spike and likely reject permanently unless the runtime adopts a broader upstream-tracking strategy.

### Option C: cherry-pick the three original DFlash merges

This is unnecessary because all three commits are already ancestors of the imported upstream base. Reapplying them would duplicate existing code and produce artificial conflicts.

Estimated cost: **2-5 ideal engineer-days** of conflict resolution for no new capability.

Verdict: reject as a primary path. Cherry-pick only individual post-base fixes with a concrete need, currently at most `1d113fe0`.

### Option D: reimplement a small shim

A shim would need to reproduce target feature extraction, device/host injection, draft KV injection, non-causal block attention, DFlash2 convolution, candidate selector lattice, sampling/verification interaction, server accounting, and target embedding/head sharing. That is precisely the upstream implementation already present.

Estimated cost: **10-20 ideal engineer-days**, plus long-term maintenance and high correctness risk.

Verdict: reject unless upstream code is later proven fundamentally incompatible with Vaachas. Current evidence points the other way.

## 9. Recommended integration path

Recommended path: **validation-first use of the already integrated upstream implementation, with selective backports only**.

Concrete sequencing:

1. Do not merge upstream and do not re-port DFlash.
2. Use the BF16-lineage DFlash2 assistant as the primary evidence family. Start mechanical validation with `ggml-org` `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`; use BF16 as the numerics control and Q4_0 as a memory control if needed.
3. Treat `meta-models` `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` as a secondary quantized-target experiment, not as the exact BF16-lineage pairing.
4. Validate single-slot end-to-end loading and generation before any performance measurement.
5. Measure acceptance with exact `/metrics` counters, not throughput impressions.
6. Separately measure hidden-state similarity at runtime layer-input ids `[2, 14, 26, 38, 50]` in Phase 1.
7. Backport `1d113fe0` only if multi-device feature-gather performance/topology matters.
8. Keep correctness expectations correct: bad acceptance costs speed, not output correctness, because the target verifies every token.

## 10. Phase 0 gap list

No source-code port gap was found. Remaining gaps are validation and measurement gaps:

1. **Unmeasured decisive unknown:** cosine/relative error of Vaachas versus BF16 donor hidden states at runtime taps `[2, 14, 26, 38, 50]`.
2. **Unmeasured end-to-end acceptance:** combined effect of hidden-state shift plus compressed embedding and LM head sharing.
3. **Unvalidated mechanical load:** whether the draft context cleanly shares the Vaachas `VQ4G128_V2` tables on the CUDA backend in all intended configurations.
4. **Memory envelope:** exact process VRAM with draft weights, draft KV, feature buffer, CUDA graphs, and compute buffers at realistic `-c`, `-b`, and `-ub` settings.
5. **Logit-transform semantics:** upstream-published draft GGUFs omit the target logit scale/softcap metadata. This is upstream-consistent but should be revisited only if acceptance anomalies point there.
6. **Multi-slot behavior:** upstream has machinery, but Vaachas production validation is currently single-user oriented.

These are exactly the gaps Phases 1 and 2 are designed to close.
