# DFlash hidden-state probe

Phase 1 instrumentation for the Vaachas DFlash spike. This is measurement code only; it does not enable or modify speculative decoding.

## Protocol

The probe loads one model, tokenizes each fixed prompt file, runs one decoder pass over positions `0..n_prompt-1` in a fresh context per prompt, and writes host-extracted layer inputs for runtime layer ids. The runner uses the probe's prompt-list mode, so each arm pays model load/offload once while preserving independent contexts:

```text
2, 14, 26, 38, 50
```

These are the DFlash GGUF metadata layer-input ids. They correspond to recorded post-layer outputs for zero-based layers `1, 13, 25, 37, 49` because of the converter's explicit `+1` mapping.

The five prompt files cover coding, reasoning, prose, multilingual, and tool-call-shaped inputs. They contain a fixed rendering of the model's simple no-tools, single-user-message chat template with `reasoning_effort=xhigh`, fixed `current_date=2026-12-27`, and no extra system instructions. The BOS token is not duplicated in the files because tokenization uses `add_special=true`. They are deterministic measurement inputs; only the normally dynamic date is frozen.

No Hadamard inverse or sign correction is applied to the captured vectors. That is deliberate: the extraction point is the model's primal residual-stream basis. The measurement includes accumulated Vaachas compression error exactly as DFlash would receive it.

## Capture format

Files are binary, little-endian, layer-major:

```text
8 bytes   magic "DFLHIDE1"
u32       format version, currently 1
u32       n_embd
u32       n_tokens
u32       n_layers
u32       tokenization flags: bit 0 add_special, bit 1 parse_special
3 x u32   reserved, zero
i32[]     layer ids, length n_layers
i32[]     token ids, length n_tokens
f32[]     hidden states, ordered [layer][token][embedding]
```

The comparator refuses to compare captures unless layer ids, token ids, widths, and tokenization flags match exactly.

## Metrics

For every layer and token position the comparator records:

- cosine similarity;
- relative L2 error, `||test - reference|| / ||reference||`;
- test/reference hidden-state norm ratio;
- test and reference norms.

The per-token arrays are the raw measurement results used for the Phase 1 gate. The large hidden-state capture binaries remain local evidence artifacts and are represented in committed results by size, sha256, exact commands, and the resulting per-token metric JSON. They are not committed to the public git repository.

## Build

Build the same probe target in both source trees:

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-dflash-hidden-probe -j
```

The Vaachas tree is the `dflash-spike` runtime tree. The reference tree should be a clean export of upstream llama.cpp commit `5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098` with this example directory copied into `examples/dflash-hidden-probe` and the same one-line `examples/CMakeLists.txt` addition.

## Run

Example, with paths adjusted for the measurement machine:

```bash
python examples/dflash-hidden-probe/run_phase1_measurement.py \
  --test-binary /path/to/vaachas/build/bin/llama-dflash-hidden-probe \
  --reference-binary /path/to/upstream/build/bin/llama-dflash-hidden-probe \
  --test-model /path/to/vaachas-ternary-30b.gguf \
  --reference-model /path/to/Muse-Glimmer-1.5-30B-BF16.gguf \
  --output-dir /path/to/phase1-results \
  --test-ngl 999 \
  --reference-ngl 16 \
  --ctx 1024 \
  --batch 512 \
  --ubatch 512 \
  --expect-test-ship-sha256 \
  --expect-reference-bf16-sha256
```

The expected hashes are the validated public Vaachas artifact and the pinned `ggml-org` BF16 target conversion. Use `--expect-reference-q8-sha256` instead when the operational reference is the pinned `ggml-org` Q8_0 target conversion; Q8_0 is the practical high-bit fallback when the 51.898 GiB BF16 file exceeds the machine's memory or disk budget. `--reference-ngl` is an operational memory setting, not a semantic part of the measurement. Correctness/count-based operation may share a GPU if the user approves, but no timing or performance conclusion is valid unless the GPU is exclusive; this harness does not make such a claim.

Output layout:

```text
captures/       binary hidden-state captures, local evidence
logs/           probe stdout/stderr logs, one per arm
prompt-lists/   exact prompt-path lists used by the probe processes
comparisons/    per-prompt raw metric JSON
manifest.json   exact input files, hashes, commands, platform, options
hidden-similarity-summary.json
```

The primary gate statistic is aggregate cosine at the late extraction layers, especially layers 38 and 50, interpreted together with relative L2 error, norm ratio, and per-prompt minima/percentiles. The inspected preconverted DFlash checkpoints do not contain the optional `fc_norm.weight` input normalization tensor, so magnitude shift is part of the input distribution shift and cosine alone is not sufficient evidence.

## Non-GPU validation performed

Before GPU use, CPU-only Release builds of this target completed in both the Vaachas `dflash-spike` tree and the clean upstream export. With `stories15M-q8_0.gguf` (sha256 `2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6`), both probes wrote structurally valid captures for layers 1 and 3; the two capture files were byte-identical, and the comparator reported cosine 1.0 and relative L2 0.0 at every token. The full runner also completed a five-prompt orchestration test with exact aggregate cosine 1.0; its probe log showed one model load and five independently constructed contexts per arm. The five fixed prompt files were checked byte-for-byte against the artifact's embedded chat-template rendering for the stated simple no-tools input, excluding the BOS token that tokenizer `add_special=true` supplies.
