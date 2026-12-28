# DFlash go/no-go analysis v1

> Update 2026-12-28: the single-stream follow-up has now been measured. See `DFLASH-SINGLESTREAM-RESULTS-v1.md` and `DFLASH-GO-NOGO-v2.md`. The statement in this v1 document that single-stream remained unproven was correct when written, but is no longer the current decision state.

Date: 2026-12-27
Branch: `dflash-spike`
Evidence documented through commit: `74f9a7c412c26c3b0b5b9e68efebdc3d21030dc6` and ancestors

## Verdict

**NO-GO for DFlash in the np=4 leaderboard serving lane.** The decisive exclusive-GPU measurement shows the practical Q8 DFlash arm is **2.21-2.27x slower in wall time** than the same Vaachas target with speculation disabled at four concurrent slots.

**NO-GO for production integration today.** The acceptance evidence is good enough that DFlash is not dead on hidden-state grounds, but the measured concurrency regression and additional memory are sufficient reasons not to integrate it now. Implementation complexity and numerical validation requirements are additional risks, not the primary verdict.

**Single-stream remains unproven, not approved.** Acceptance length is promising, but this spike did not run a controlled paired single-stream wall-clock benchmark. If a future product lane explicitly optimizes single-user latency rather than concurrent throughput, that narrower question can be reopened with a small measurement. Do not use the present acceptance data alone to claim a single-stream speedup.

## Decision inputs

The decision uses three independent evidence classes:

1. hidden-state distribution-shift measurement at the DFlash extraction taps;
2. end-to-end acceptance counting against BF16 reference and Vaachas targets;
3. exclusive-GPU np=4 wall-clock measurement, added because leaderboard serving uses four concurrent slots.

No claim in this document is based on timing data shared with another workload. The np=4 wall-clock measurement ran sequentially on an otherwise idle RTX 4090. The rental instance was destroyed after its archives were downloaded and hash-verified.

## 1. Hidden-state shift: real but not catastrophic

Authoritative Phase 1 evidence is in `DFLASH-PHASE1-RESULTS-v2.md` and `examples/dflash-hidden-probe/results/phase1-bf16-cpu-reference/`.

The correct runtime tap ids are `[2, 14, 26, 38, 50]`. Across 1352 fixed prompt positions, the CPU-only BF16 reference comparison gave:

| runtime layer | cosine mean | cosine p05 | cosine min | relative L2 mean |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.966131 | 0.927967 | 0.908784 | 0.239037 |
| 14 | 0.988815 | 0.979787 | 0.965479 | 0.146878 |
| 26 | 0.987442 | 0.966172 | 0.836299 | 0.146379 |
| 38 | 0.979826 | 0.948935 | 0.649172 | 0.178828 |
| 50 | 0.953467 | 0.846082 | 0.493999 | 0.274964 |

The fused five-tap width-33280 feature had mean cosine 0.970840 and mean relative L2 0.220381. In the final 16 positions before generation, fused cosine mean was 0.955624; 11.25% of those positions were below 0.9 and 20.00% below 0.95.

Interpretation: the catastrophic hidden-state failure mode did not occur. There is a material late-layer tail, so some acceptance loss was expected. There is no justified fixed mapping from cosine to acceptance, so this measurement was only a leading indicator, not a performance estimate.

## 2. End-to-end acceptance: modest loss, not the blocker

Raw evidence is committed under `examples/dflash-hidden-probe/results/phase2-acceptance-v1/`.

Protocol essentials:

- one slot;
- greedy target sampling and greedy DFlash2 backend draft sampling;
- `--spec-draft-n-max 15`, `--spec-draft-n-ubatch 512`, `--spec-draft-p-min 0`;
- flash attention on;
- server RAM cache disabled and `cache_prompt=false` per request;
- five fixed prompts, 512 generated tokens each;
- warmup excluded;
- all 20 measured speculative requests returned HTTP 200, all metric accounting checks passed, and no degenerate-output sanity check fired.

The BF16 reference target ran CPU-only because every tested CUDA-offloaded BF16 target configuration degenerated to token zero on the long fixed prompts. This made the reference arm CPU-bound but numerically coherent. CPU-versus-GPU reduction-order differences remain a caveat on the exact reference acceptance magnitude; the CPU arm is still the best valid BF16 control obtained. The CUDA degeneration is not evidence about Vaachas CUDA correctness.

### Pooled acceptance

| target / draft | draft tokens | accepted tokens | verification steps | accept rate | accept len |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 target / BF16 draft | 6527 | 2108 | 445 | 0.322966 | 5.737079 |
| BF16 target / Q8 draft | 6438 | 2114 | 439 | 0.328363 | 5.815490 |
| Vaachas target / BF16 draft | 7069 | 2070 | 484 | 0.292828 | 5.276860 |
| Vaachas target / Q8 draft | 7051 | 2076 | 478 | 0.294426 | 5.343096 |

The like-for-like BF16-to-Vaachas acceptance loss is therefore:

- BF16 draft: 3.01 percentage points acceptance-rate loss, 9.3% relative;
- Q8 draft: 3.39 percentage points acceptance-rate loss, 9.6% relative.

Q8 draft quantization did not materially reduce acceptance in either target family. On the BF16 reference target, BF16-draft and Q8-draft generated token sequences were exactly identical for all five prompts. That validates Q8 as a numerics-control arm, but it does **not** by itself establish bitwise losslessness relative to non-speculative decoding because no BF16 reference target-only arm was measured.

### Per-prompt Q8 comparison

| prompt | BF16 reference accept rate | Vaachas accept rate | absolute delta | relative delta |
| --- | ---: | ---: | ---: | ---: |
| coding | 0.410329 | 0.271941 | -13.84 pp | -33.7% |
| reasoning | 0.477468 | 0.429825 | -4.76 pp | -10.0% |
| multilingual | 0.351396 | 0.338902 | -1.25 pp | -3.6% |
| prose | 0.180360 | 0.179054 | -0.13 pp | -0.7% |
| tool-call | 0.371355 | 0.359899 | -1.15 pp | -3.1% |

For the coding+reasoning+tool-call subset most relevant to agentic serving:

| target / draft | accept rate | accept len |
| --- | ---: | ---: |
| BF16 target / Q8 draft | 0.415745 | 7.059908 |
| Vaachas target / Q8 draft | 0.343632 | 6.035433 |

Per-prompt reference-versus-Vaachas deltas are exact measurements of the end-to-end serving configurations, but they are not pure isolated hidden-state effects: greedy output trajectories can diverge between target families, changing the text distribution being drafted. The pooled comparison is therefore best interpreted as the measured acceptance regime of the real configurations, not as a controlled attribution of every percentage point to hidden-state shift.

Under the exploration brief's rough heuristic, pooled Vaachas acceptance around 29% is in the marginal-to-worthwhile band rather than the poor band, and the agentic subset around 34% is close to the strong band. This is a positive acceptance result. It is overridden by the np=4 wall-clock result below.

## 3. Batch-shape numerical divergence on Vaachas

Speculative verification is lossless in the standard exact-distribution sense. Bitwise equality of greedy text is a stronger property and is not guaranteed whenever batch shape changes, even in dense continuous batching. Finite-precision reduction-order changes can alter greedy trajectories without violating the speculative-decoding correctness model.

On the BF16 reference target, BF16 and Q8 draft arms produced exactly identical 512-token sequences for all five prompts. On Vaachas, speculative output did not usually remain bitwise identical to the target-only arm:

| Vaachas arm / prompt | longest exact prefix | exact 512-token match | text similarity ratio |
| --- | ---: | --- | ---: |
| BF16 draft, coding | 421 | no | 0.8537 |
| BF16 draft, multilingual | 429 | no | 0.9870 |
| BF16 draft, prose | 326 | no | 0.7209 |
| BF16 draft, reasoning | 245 | no | 0.8127 |
| BF16 draft, tool-call | 178 | no | 0.7177 |
| Q8 draft, coding | 304 | no | 0.7725 |
| Q8 draft, multilingual | 281 | no | 0.6186 |
| Q8 draft, prose | 512 | yes | 1.0000 |
| Q8 draft, reasoning | 245 | no | 0.8423 |
| Q8 draft, tool-call | 178 | no | 0.7177 |

The text similarity ratios above are `difflib.SequenceMatcher` ratios over generated strings. They are bitwise/lexical divergence diagnostics, not semantic quality scores.

This divergence does not prove a correctness bug and does not by itself violate the standard losslessness claim. Continuous batching and larger verification batches change reduction order, and dense np=4 repeated prompts also diverge bitwise from each other. However, this spike cannot distinguish benign finite-precision sensitivity from a ternary batch-shape numerical bug. If exact greedy-output continuity is ever a product requirement, a future revival would need output-quality validation on the exact serving shape, not only acceptance counters. This is a secondary validation risk; the np=4 wall-clock result remains the decisive blocker.

## 4. np=4 wall-clock measurement: decisive negative result

Raw evidence is committed under `examples/dflash-hidden-probe/results/phase2-np4-benchmark-v1/`.

### Protocol

Measurement machine:

- RTX 4090, 24564 MiB VRAM;
- 32 CPU threads, AMD EPYC 9654;
- no other GPU compute process before or during the rounds;
- same fork `llama-server` binary for all arms, sha256 `154800ea591433ad1d801db940dfb2c099ea9c8fd32b26bef277fbff45d07f1d`.

Server shape:

- `--parallel 4`;
- `--ctx-size 32768` total, hence 8192 tokens per slot;
- `--batch-size 2048`, `--ubatch-size 512`;
- flash attention on;
- greedy sampling, fixed seed;
- `--cache-ram 0` and per-request `cache_prompt=false`;
- Vaachas target fully GPU-offloaded;
- speculative arm used the practical Q8 DFlash draft fully GPU-offloaded.

Workload:

- fixed coding, reasoning, and tool-call prompts;
- four repetitions of each, 12 concurrent client requests per round;
- 512 generated tokens per request;
- 6144 generated tokens and 3304 prompt tokens per round;
- one warmup request per slot, excluded;
- round order `dense, spec, spec, dense` to reduce order bias.

This is a controlled serving-shape comparison, not a leaderboard score measurement and not a claim about absolute throughput on other machines. The decision evidence is the within-machine, within-workload dense/spec ratio.

Validation was strict: every measured response had HTTP 200, `cache_n=0`, the exact full prompt token count, exactly 512 predicted tokens, no token id 0, no replacement characters, and no repetitive-output sanity flag.

### Results

| pair | dense wall | DFlash Q8 wall | dense wall / spec wall | DFlash slowdown |
| --- | ---: | ---: | ---: | ---: |
| dense-r0 vs dflash-q8-r1 | 33.673 s | 76.407 s | 0.4407x | 2.269x slower |
| dense-r3 vs dflash-q8-r2 | 34.143 s | 75.514 s | 0.4521x | 2.212x slower |

Mean dense wall time was 33.908 s. Mean speculative wall time was 75.960 s, a mean **2.240x slowdown**.

Aggregate output throughput over each full wave:

| arm | output tokens/s |
| --- | ---: |
| dense r0 | 182.463 |
| dense r3 | 179.948 |
| DFlash Q8 r1 | 80.411 |
| DFlash Q8 r2 | 81.363 |

Speculative acceptance remained healthy during the np=4 rounds:

| round | accept rate | accept len |
| --- | ---: | ---: |
| dflash-q8-r1 | 0.352974 | 6.154618 |
| dflash-q8-r2 | 0.345088 | 6.067327 |

This is the key causal observation: the np=4 regression is **not** explained by acceptance collapse. Acceptance at np=4 is consistent with the single-slot coding/reasoning/tool-call subset. The regression comes from verification and draft overhead competing with a dense batch that is already using concurrency efficiently.

### Draft-length tuning probe

A single exploratory spec-only probe reduced `--spec-draft-n-max` from 15 to 7, using the same workload and machine. Raw evidence is under `examples/dflash-hidden-probe/results/phase2-np4-nmax7-probe/`.

Result:

- wall time: 135.706 s;
- output throughput: 45.274 tokens/s;
- accept rate: 0.535691;
- accept len: 4.732046.

As expected, shorter blocks raised acceptance rate per drafted token but lowered accept len. The important result is that wall time became much worse, not better. Approximate verification row exposure fell from about 2.53-2.58 target rows per output token at `n_max=15` to 1.68 at `n_max=7`, yet verification steps per output rose by 29% and wall time rose by 79% relative to the `n_max=15` speculative mean. This shows fixed per-step draft/injection overhead is material. Since `n_max=15` is already the trained block maximum (`block_size - 1`), the probe does not expose an easy tuning rescue.

This probe was not a full ABBA pair and should not be treated as a precise tuning measurement. It is directionally useful because the effect is large.

## 5. Memory cost

Measured server-process GPU memory, including workload-shaped allocations after the fixed measurement rounds:

| configuration | final GPU memory | overhead vs target-only/dense |
| --- | ---: | ---: |
| np=1 Vaachas target only | 13310 MiB (13.00 GiB) | baseline |
| np=1 Vaachas + Q8 draft | 16754 MiB (16.36 GiB) | +3444 MiB (+3.36 GiB, +25.9%) |
| np=1 Vaachas + BF16 draft | 19236 MiB (18.79 GiB) | +5926 MiB (+5.79 GiB, +44.5%) |
| np=4 Vaachas dense | 13608 MiB (13.29 GiB) | baseline |
| np=4 Vaachas + Q8 draft r1 | 17334 MiB (16.93 GiB) | +3726 MiB (+3.64 GiB, +27.4%) |
| np=4 Vaachas + Q8 draft r2 | 17354 MiB (16.95 GiB) | +3746 MiB (+3.66 GiB, +27.5%) |

The Q8 arm fits a 24 GB card at np=4 with roughly 7 GiB unused on the measurement GPU. Memory is therefore not the primary blocker on 24 GB. It is still a significant cost, especially for 16 GB cards, and it buys negative wall-clock performance in the measured np=4 lane.

Reference-arm memory is not deployment evidence because the BF16 reference target ran CPU-only. It is omitted from this table.

## 6. Why the single-stream strategic intuition did not transfer to np=4

The strategic intuition remains sound in exact arithmetic: ternary compression reduces bytes per forward pass, and speculation can reduce forward passes per output token. The measurement shows why that multiplication does not automatically hold at concurrency:

1. Dense continuous batching already amortizes target weight reads across four streams. At np=4 the dense server reached about 180 output tokens/s aggregate on the fixed workload.
2. Speculation replaces some dense decode steps with much larger verification batches. At `n_max=15`, the approximate ratio `(draft_tokens + verification_steps) / output_tokens` was 2.53-2.58 target row evaluations per final output token in the measured np=4 rounds. Some of those rows can be parallelized, but they are no longer free once the dense batch already uses the GPU efficiently.
3. Every verification step also requires draft block generation and target-feature/draft-state maintenance. The `n_max=7` probe shows that increasing the number of steps is costly even when fewer candidate rows are verified.
4. The current upstream implementation has visible optimization gaps. `common/speculative.cpp:1245-1294` loops over sequences and calls the draft context separately for feature injection even in device-feature mode. `tools/server/server-context.cpp:4242` carries the upstream TODO `TAG_SPEC_AVOID_DRAFT_REEVAL` for avoiding draft-context restore/re-evaluation. `tools/server/server-context.cpp:5380-5411` contains checkpoint/rollback handling for partial acceptance. These are not proof of exact cost allocation, but they are concrete concurrency-sensitive machinery that would need optimization and validation.

The result is therefore not a contradiction of speculative decoding theory. It is a measurement that the current implementation and acceptance regime are on the wrong side of the concurrency tradeoff for this serving shape.

## 7. Integration cost reassessment

Phase 0 correctly established that no DFlash feature port is needed: the Vaachas runtime upstream base already includes the DFlash implementation. Mechanical loading and generation are now also proven. That part of the integration cost is mostly sunk in this spike.

The remaining cost depends on the objective:

| objective | estimated cost | assessment |
| --- | ---: | --- |
| simply expose the existing speculative flags | less than 1 ideal engineer-day | rejected: measurably harmful at np=4 |
| production-harden a single-stream optional feature | about 2-4 ideal engineer-days after a positive paired single-stream benchmark | not justified yet because that benchmark was not run and the product need is unconfirmed |
| make DFlash competitive at np=4 | order of one to three ideal engineer-weeks, high uncertainty | rejected now; requires scheduler/batching/injection optimization, correctness validation, and fresh performance proof |
| retrain or distil a draft against Vaachas hidden states | materially higher than runtime integration and outside spike scope | not justified as the next step because acceptance loss is only about 3 percentage points pooled and is not the measured np=4 bottleneck |

The 2-4 day production-hardening estimate from Phase 0 does **not** cover concurrency optimization. Treat np=4 optimization as a small research project, not a hardening task.

## 8. Sequencing relative to cross-architecture work

Recommended sequencing:

1. Keep the leaderboard serving lane dense-only. Do not enable DFlash for the posted or future np=4 leaderboard harness.
2. Do not block or reorder the cross-architecture program for DFlash.
3. Do not merge upstream master or re-port DFlash for this purpose. The implementation is already present; the bottleneck is measured serving economics and concurrency behavior, not missing feature code.
4. Keep the `dflash-spike` branch as an evidence archive. Do not merge it into production runtime branches merely because the harnesses are useful.
5. Revisit only if one of these trigger conditions is met:
   - a product lane explicitly values single-user latency over concurrent throughput;
   - upstream or the fork implements and validates substantially better multi-slot speculative scheduling/injection;
   - a target cross-arch backend shows different batching economics and a same-machine measurement proves net benefit at the actual concurrency;
   - a draft retraining proposal is accompanied by a cost model showing that the possible acceptance gain can overcome the measured per-step and verification overhead.

## 9. What this result does not show

This result does not prove that:

- DFlash is useless for single-stream latency;
- DFlash is useless on every backend or GPU architecture;
- a retrained Vaachas-specific draft could never help;
- the ternary artifact format needs a change;
- upstream DFlash is incorrectly implemented.

It does prove that the currently available upstream implementation, official BF16-lineage draft, and measured Vaachas acceptance regime are a net loss in the np=4 serving lane that matters for the leaderboard decision.

## 10. Reproducibility and artifact index

Primary documents:

- `docs/DFLASH-INVENTORY-v1.md`
- `docs/DFLASH-PHASE1-RESULTS-v2.md`
- this document, `docs/DFLASH-GO-NOGO-v1.md`

Committed raw evidence:

- `examples/dflash-hidden-probe/results/phase1-bf16-cpu-reference/`
- `examples/dflash-hidden-probe/results/phase2-acceptance-v1/`
- `examples/dflash-hidden-probe/results/phase2-np4-benchmark-v1/`
- `examples/dflash-hidden-probe/results/phase2-np4-nmax7-probe/`

Harnesses:

- `examples/dflash-hidden-probe/run_phase1_measurement.py`
- `examples/dflash-hidden-probe/run_phase2_acceptance.py`
- `examples/dflash-hidden-probe/run_phase2_np4_benchmark.py`
- `examples/dflash-hidden-probe/dflash-hidden-probe.cpp`
- `examples/dflash-hidden-probe/compare_hidden.py`

Important hashes:

- Vaachas target sha256 `2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6`
- BF16 reference target sha256 `651f3e7ef198452db679b9c8d45f77a04dc74d8a8d60df0a569a4440044deecb`
- Q8 DFlash draft sha256 `b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235`
- BF16 DFlash draft sha256 `6b908d77470299c0e9861f4ee9bd2baacdfb129e64119546ca78053e753e8817`
- fork server binary sha256 `154800ea591433ad1d801db940dfb2c099ea9c8fd32b26bef277fbff45d07f1d`
- upstream reference server binary sha256 `19e7f273013a82d66d69086264cfd79e0af4fca7475f8ce7c61a3d41dc9cf07a`

Archive hashes recorded in the evidence directories:

- Phase 2 acceptance archive sha256 `86215f6f06da9a9d2c81abae244c14568ba00ef5ebb76fc2b0a5b1700f42d37b`
- np=4 benchmark archive sha256 `aba5e18250de55516c178959fcafad65e727ce35e041f64d1919fcca38271a47`
- np=4 `n_max=7` probe archive sha256 `cbd9378646eca8aa71d6fd59fcf3992f259906febf6e9bdd187fe9399dd67198`

The runtime binary was built before harness-only commits at source commit `14a88f1542f0ead95374946a17560ec21e804495`; no C++/CUDA/CMake source changed between that commit and the np=4 measurement harness commit, so the same binary exactly represents the measured runtime source. The harness commits after it changed Python orchestration and documentation only.

## Final recommendation

Reject DFlash integration for the leaderboard and do not spend cross-architecture program time on it. Treat the spike as a successful negative result: it established that hidden-state shift and acceptance are not the decisive blockers, then measured the real blocker - current np=4 serving economics - before production integration cost was sunk.
