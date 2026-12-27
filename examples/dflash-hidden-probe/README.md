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
  --reference-ngl 0 \
  --ctx 1024 \
  --batch 512 \
  --ubatch 512 \
  --expect-test-ship-sha256 \
  --expect-reference-bf16-sha256
```

The expected hashes are the validated public Vaachas artifact and the pinned `ggml-org` BF16 target conversion. Use `--expect-reference-q8-sha256` instead when the operational reference is the pinned `ggml-org` Q8_0 target conversion; Q8_0 is the practical high-bit fallback when the 51.898 GiB BF16 file exceeds the machine's memory or disk budget. `--reference-ngl` selects backend placement and is recorded exactly because backend numerics are part of the measurement. The default is CPU-only BF16 (`0`) because CUDA-offloaded BF16 reference generation was numerically degenerate on the RTX 4090 measurement machine; using the CPU reference removes that failure mode even when partial offload would fit. Correctness/count-based operation may share a GPU if the user approves, but no timing or performance conclusion is valid unless the GPU is exclusive; this harness does not make such a claim.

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

## Phase 2 acceptance harness

`run_phase2_acceptance.py` is a server-based count measurement. It does not modify speculative decoding and it does not produce performance evidence. Each arm starts one `llama-server` with one slot, greedy target sampling, greedy DFlash2 draft sampling with backend sampling enabled, `--spec-draft-n-max 15`, `--spec-draft-n-ubatch 512`, `--spec-draft-p-min 0`, flash attention enabled, server RAM prompt caching disabled with `--cache-ram 0`, and per-request slot reuse disabled with `cache_prompt=false`. The default context is 32768 tokens and the default logical/physical batch shape is 2048/512, matching the shape of the upstream server example. A warmup request uses the first fixed measurement prompt with a short generation limit; it allocates workload-shaped server compute buffers and is excluded from all reported counters.

The measured prompts are the same five fixed chat-template prompt files used in Phase 1. Requests use `temperature=0`, `top_k=1`, seed 42, `n_predict=512` by default, `cache_prompt=false`, `add_special=true`, and `parse_special=true`. The 512-token default matches the generation length of the upstream DFlash server example. The harness diffs the exact cumulative `/metrics` counters around each completion:

```text
llamacpp:spec_decode_num_draft_tokens_total
llamacpp:spec_decode_num_accepted_tokens_total
llamacpp:spec_decode_num_drafts_total
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="..."}
```

The reported ratios follow upstream server tests: `accept_rate = accepted_tokens / draft_tokens` and `accept_len = 1 + accepted_tokens / verification_steps`. Response-level `timings.draft_n` and `timings.draft_n_accepted` are cross-checked against the metrics diff; a mismatch invalidates the arm. Responses are also screened for degenerate target output (token id zero, U+FFFD replacement characters, or very long identical-token runs); a suspect response invalidates the arm because acceptance counted on a numerically broken target is not meaningful evidence.

Default arms are:

```text
reference-bf16-target-bf16-draft
reference-bf16-target-q8-draft
vaachas-target-bf16-draft
vaachas-target-q8-draft
vaachas-target-only-memory
```

The BF16 target reference uses upstream `llama-server`; Vaachas arms use the fork's `llama-server`. The target-only arm loads no draft but still runs the same prompts. It provides a target-only memory baseline under the same context/batch settings and a greedy-output baseline for offline comparison; no acceptance counters are expected from it. The harness records process and whole-GPU memory before launch, after load, after warmup, and at the end. These are memory facts for the measured process configuration, not performance claims.

Example, with paths adjusted for the measurement machine:

```bash
python examples/dflash-hidden-probe/run_phase2_acceptance.py \
  --test-server-binary /path/to/vaachas/build/bin/llama-server \
  --reference-server-binary /path/to/upstream/build/bin/llama-server \
  --test-model /path/to/vaachas-ternary-30b.gguf \
  --reference-model /path/to/Muse-Glimmer-1.5-30B-BF16.gguf \
  --draft-bf16-model /path/to/dflash-Muse-Glimmer-1.5-30B-BF16.gguf \
  --draft-q8-model /path/to/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --prompt-dir examples/dflash-hidden-probe/prompts \
  --output-dir /path/to/phase2-results \
  --test-ngl 999 \
  --reference-ngl 0 \
  --draft-ngl 999 \
  --ctx 32768 \
  --batch 2048 \
  --ubatch 512 \
  --threads 32
```

Use `--arms` and `--prompts` for smaller mechanical smoke runs. On the RTX 4090 measurement machine, every tested CUDA-offloaded BF16 target configuration (`--reference-ngl 16` and `--reference-ngl 20`, with flash attention on or off) produced token-zero degeneration on the long fixed prompts, while CPU-only BF16 inference (`--reference-ngl 0`) produced coherent target-only outputs for the multilingual, tool-call, and coding probes. The harness therefore defaults to `--reference-ngl 0`. This makes reference acceptance measurement CPU-bound but avoids counting acceptance on a numerically broken CUDA target. Reference-arm memory is operational evidence only and must not be interpreted as deployment memory. Device placement is recorded exactly.

## Phase 2 np=4 wall-clock harness

`run_phase2_np4_benchmark.py` is the separate performance harness used only after the count-based evidence is valid. It compares the Vaachas target with DFlash disabled against the same target with the practical Q8 DFlash draft at `--parallel 4`, using the same server binary, model files, prompt sequence, context/batch settings, greedy sampling, flash attention, and fixed 512-token generation limit. The default workload is four repetitions each of the fixed coding, reasoning, and tool-call prompts (12 concurrent client requests per round). Server RAM caching is disabled and every measured response must report `cache_n=0`, the exact full prompt token count, and the full fixed predicted token count; otherwise the round fails.

Each round first warms all four slots, waits briefly, then submits the full wave concurrently. The primary result is the measured wave makespan and aggregate output tokens per second. A comparative run can use `--rounds dense,spec,spec,dense` to reduce order bias. This harness is for exclusive-GPU measurements only. It must not be run concurrently with any other GPU workload, and its raw results record pre-round GPU process checks, memory snapshots, server logs, response timings, validation checks, and speculative counters.

## Non-GPU validation performed

Before GPU use, CPU-only Release builds of this target completed in both the Vaachas `dflash-spike` tree and the clean upstream export. With `stories15M-q8_0.gguf` (sha256 `2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6`), both probes wrote structurally valid captures for layers 1 and 3; the two capture files were byte-identical, and the comparator reported cosine 1.0 and relative L2 0.0 at every token. The full runner also completed a five-prompt orchestration test with exact aggregate cosine 1.0; its probe log showed one model load and five independently constructed contexts per arm. The five fixed prompt files were checked byte-for-byte against the artifact's embedded chat-template rendering for the stated simple no-tools input, excluding the BOS token that tokenizer `add_special=true` supplies.

The Phase 2 acceptance harness was additionally exercised against a local fake HTTP server implementing `/health`, `/completion`, and monotonically increasing `/metrics` counters. In that non-GPU validation the harness correctly excluded warmup counters, reconstructed per-request and pooled draft/accepted/verification counts, reproduced the expected test ratios, and reported zero response-versus-metrics accounting mismatches.
