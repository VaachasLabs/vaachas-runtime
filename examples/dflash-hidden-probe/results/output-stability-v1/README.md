# Output-stability probe evidence v1 (2026-12-28)

Bounded fresh-process vs long-lived-server determinism measurement for dense / ngram / dflash speculative decoding, run on an exclusive RTX 3090 with a release-candidate binary built from the `dflash-release` PR head commit f4ef66e.

Findings document: `docs/DFLASH-OUTPUT-STABILITY-v1.md` in the vaachas-runtime release branch (dflash-release PR).

Files:
- coding-result.json / reasoning-result.json: full token arrays, content, per-run hashes, pairwise analysis for 48 generations per prompt (3 arms x 4 fresh + 4 lived).
- coding-faoff-result.json: isolation repeat of dflash-fresh with -fa off (4 reps, divergence unchanged).
- machine-fingerprint.txt: GPU, driver, binary/model/draft sha256, commit.
- probe-*.log: probe driver output.
- probe_stability.py / remote_measure.sh: measurement harness (stdlib-only python + runner).
- coding.txt / reasoning.txt: exact probe prompts (byte-identical to the spike benchmark inputs).

Key results: dense bitwise-stable in all conditions (16/16 identical). ngram stable across fresh processes but diverges across server reuse. dflash diverges even across identical fresh processes (4/4 distinct on coding), unchanged with -fa off. Divergences branch after long shared prefixes at recurring near-tie positions with coherent continuations.
