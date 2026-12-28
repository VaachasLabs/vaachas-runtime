# DFlash go/no-go analysis v2

Date: 2026-12-28
Branch: `dflash-spike`
Supersedes: `DFLASH-GO-NOGO-v1.md` only where v1 left single-stream unproven
New evidence: `DFLASH-SINGLESTREAM-RESULTS-v1.md` and `examples/dflash-hidden-probe/results/singlestream-np1-v1/`

## Verdict

1. **np=4 leaderboard serving: NO-GO, unchanged.** The prior exclusive-GPU result remains decisive: DFlash-Q8 was about 2.24x slower than dense at four concurrent slots.
2. **np=1 consumer latency: evidence-positive.** In the new paired single-stream measurement, DFlash-Q8 required 4.071 s mean wall time per fixed 512-token generation versus 6.742 s for ngram-cache and 9.494 s dense. The direct total-wall speed ratio was **1.656x over ngram-cache** and **2.332x over dense**. Every one of the nine paired prompt/cycle rows favored DFlash over ngram-cache.
3. **The matter is not closed in every lane.** The predeclared closure condition was explicitly contingent on DFlash not beating ngram meaningfully. That condition did not occur.
4. **Production enablement is still not automatic.** The correct scope is a narrow single-user integration/evaluation decision, not a serving-wide rollout. The remaining blockers are output-quality/reproducibility validation, packaging and memory cost, and product rules for when DFlash should be preferred over ngram-cache.

## Decision by lane

| lane | decision | evidence |
| --- | --- | --- |
| leaderboard / concurrent serving | NO-GO | np=4 DFlash wall time 2.24x worse than dense |
| single-user consumer latency | conditional GO for further evaluation | np=1 DFlash wall-speed ratio 1.656x over ngram-cache, 2.332x over dense |
| exact-repeat or maximally repetitive ngram workloads | unresolved / workload-specific | this benchmark deliberately prevented exact cross-cycle ngram replay; prior repetitive microprobes strongly favored ngram-cache |
| production default | NO-GO today | positive speed evidence does not remove numerical reproducibility, quality-validation, packaging, or memory-cost requirements |

## Required next evidence for any continuation

The spike does not need more broad speculation research. A continuation should be narrow and product-driven:

1. output-quality and bitwise/reproducibility validation on the exact np=1 serving shape;
2. a packaging decision for the Q8 draft artifact and user-facing invocation;
3. memory-budget validation on 16 GiB and 24 GiB consumer GPUs;
4. a long-session ngram-cache control if the intended workload has extended repetitive editing sessions;
5. an explicit policy for when DFlash is enabled versus ngram-cache, since neither is appropriate for multi-slot continuous batching today.

No upstream merge or DFlash re-port is implied. The implementation is already present in this runtime base; the question is product validation and distribution.

## Final statement

DFlash is dead for the leaderboard serving lane, but it is **not** dead for consumer single-stream latency. The paired np=1 evidence is strong enough that closing the entire question now would contradict the measurements.
