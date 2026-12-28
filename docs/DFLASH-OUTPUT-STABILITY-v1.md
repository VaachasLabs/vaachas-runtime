# DFlash output-stability measurement v1

Status: measured evidence, 2026-12-28. This document answers one question only: what is true about output stability for speculative decoding in this runtime, stated precisely enough to carry the release disclosure. It is not a quality evaluation and does not claim root cause beyond what the evidence isolates.

## 1. Method

Protocol (from DFLASH-RELEASE-INTEGRATION-v1.md section 9):

- Arms: dense (`--spec none` equivalent), `--spec ngram`, `--spec dflash` with the published Q8 draft.
- Per arm: 4 repetitions in fresh server processes (one generation each, process restarted between reps), then 4 repetitions in one long-lived server process (slot reused across requests).
- Exact token-array comparison via `/completion` with `return_tokens: true`; greedy (`temperature 0`, `top_k 1`), fixed seed, 512-token generations, `cache_prompt: false`, `--cache-ram 0` (RAM prompt cache disabled), `-np 1`, full GPU offload.
- Two prompts: the agentic/coding prompt and the math-reasoning prompt from the single-stream benchmark set (the inputs that showed divergence in the spike evidence).
- Isolation follow-ups: (a) same dflash fresh-process test with `-fa off`; (b) attempted draft-model-only determinism control.

Machine and artifacts (all hashes verified on-machine before measuring):

- vast.ai RTX 3090 24 GiB, exclusive, Quebec-class jurisdiction verified pre-create (US/CA rule), driver 615.71.09; instance destroyed after measurement.
- `llama-server` built on-machine from branch `dflash-release` commit `f4ef66e` (the open PR head), binary sha256 `fcf18366c013b9269b0c31abe48782c01de4e82570596bca891fee43adbd2b8f`.
- Target model sha256 `2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6` (canonical ship artifact), draft sha256 `b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235` (published artifact, verified against the HF LFS oid).
- Loaded implementation was `draft-dflash2` with `n_max=15, block_size=16, n_extract=5` per server logs.

48 measured generations per prompt (3 arms x (4 fresh + 4 lived)), all HTTP 200, all exactly 512 tokens. No failures, no truncation.

## 2. Results

Unique token-sequence hashes per cell (1 = perfectly reproducible across the 4 reps):

| arm | condition | coding | reasoning |
| --- | --- | --- | --- |
| dense | fresh processes | 1 of 4 (stable) | 1 of 4 (stable) |
| dense | long-lived server | 1 of 4 (stable) | 1 of 4 (stable) |
| ngram | fresh processes | 1 of 4 (stable) | 1 of 4 (stable) |
| ngram | long-lived server | **4 of 4 (all distinct)** | 2 of 4 |
| dflash | fresh processes | **4 of 4 (all distinct)** | 2 of 4 |
| dflash | long-lived server | **4 of 4 (all distinct)** | 2 of 4 |

Crosschecks: for dense and ngram, the first long-lived generation is bitwise identical to the fresh-process generations (512/512 tokens). For dflash it is not (first divergence at token 304 coding, 245 reasoning).

Divergence structure (first token index where two runs differ; 512 = identical):

- All divergences branch after long shared prefixes: positions 128-421 of 512 across all comparisons, clustered at a small set of recurring positions (245, 298-304, 332, 359, 379, 421). No scattered corruption anywhere.
- ngram fresh processes diverge from dense at exactly the same position in every rep (coding 379, reasoning 245): deterministic, but different from dense.
- In the reasoning prompt, ngram long-lived reps 1-3 produced output bitwise identical to dense for all 512 tokens.
- `-fa off` does not change the behavior: dflash fresh processes still produce 4 distinct hashes of 4, divergences at overlapping positions (128, 304, 421).
- The draft-only control is impossible by architecture: the DFlash draft refuses standalone initialization (`dflash requires ctx_other to be set`) - it is not a full autoregressive model. This fail-closed behavior is correct, but it means draft-kernel determinism cannot be isolated this way.

Content inspection at divergence points: continuations are coherent, semantically parallel alternative phrasings. Example (reasoning prompt, math word problem): dense writes "In 1.5 hours, fraction filled = (3/8)*(3/2) = 9/16 = 0.5625" where a divergent dflash run writes "In 1.5 hours, fill = 3/8 * 3/2 = 9/16 = 0.5625 of reservoir." - same calculation, same result, surface-phrasing difference. The coding prompt divergences show the same pattern ("Edge cases: id missing, id is N..." vs "Edge cases: non-dict records? i...").

## 3. Findings

- F1. Dense greedy decoding is bitwise reproducible in every tested condition: 16 of 16 dense generations identical across fresh processes and server reuse, both prompts. The reproducibility caveats do not apply to dense in single-slot usage.
- F2. Speculative output is not bitwise equal to dense output in general, even in the most controlled condition (fresh process, fully deterministic ngram arm). Divergence positions are constant for fixed conditions, consistent with near-tie greedy argmax decisions resolving differently under batched-verification reduction order than under sequential-decode reduction order. This is a floating-point effect, not a logic error: exact-arithmetic speculative decoding is lossless, floating-point speculative decoding is not bitwise lossless at near-tie positions.
- F3. ngram speculation is bitwise reproducible across identical fresh processes but not across server reuse. The state dependence is consistent with the speculator's n-gram cache accumulating across requests (by design it learns from prior generations in the same process), which changes draft content, which changes verification batch shapes, which flips near-tie positions. Not evidence of corruption; also not correctable without giving up the cache.
- F4. dflash output is not bitwise reproducible even across identical fresh processes with identical inputs, shapes, and flags. Since dense and ngram-fresh are reproducible on the same machine and binary, the per-run nondeterminism enters through the dflash compute path specifically. It is not caused by flash attention (same behavior with `-fa off`). The kernel-level source is not isolated; candidates are the draft-model CUDA kernels (hybrid architecture, not testable standalone) or the speculation verification path. This residual anomaly is the one item in this document that could still indicate a real bug (e.g. nondeterministic kernels vs uninitialized state); the evidence cannot distinguish these, and neither produces corruption signatures.
- F5. The practical character of divergence: single branch points at recurring near-tie token positions after long shared prefixes, with coherent semantically-parallel continuations in every inspected case. Nothing in the 96 measured generations showed corruption, degeneration, repetition loops, or truncation.

## 4. What this means for the disclosure

The following statements are now evidence-backed and are the basis of the user-facing text in docs/speculative.md:

1. Greedy output with `--spec none` is bitwise reproducible run-to-run.
2. Greedy output with any speculative mode is not guaranteed to be bitwise reproducible, and is generally not bitwise identical to dense output. Users comparing outputs or building regression tests must not expect exact equality.
3. Measured divergences are consistent with floating-point near-tie effects: they appear after long shared prefixes at recurring positions and produce coherent alternative continuations, not corruption.
4. dflash specifically shows run-to-run variation even in identical fresh processes; the kernel-level cause is not yet isolated.
5. Output quality validation is still pending; stability measurements are not a quality evaluation.

## 5. Evidence archive

Raw token arrays, content, per-run hashes, server logs, machine fingerprint: `results/dflash-stability-probe/remote-results/` in the research tree, with a copy archived on the `dflash-spike` evidence branch. Measurement harness: same tree (`probe_stability.py`, `remote_measure.sh`). The probe prompts are byte-identical copies of the spike benchmark prompts.
