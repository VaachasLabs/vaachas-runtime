#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/dflash-phase2
cd "$ROOT/runtime"
/opt/dflash-venv/bin/python examples/dflash-hidden-probe/run_phase2_np4_benchmark.py \
  --server-binary "$ROOT/build-runtime/bin/llama-server" \
  --model "$ROOT/models/vaachas/vaachas-ternary-30b.gguf" \
  --draft-model "$ROOT/models/draft-q8/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf" \
  --prompt-dir examples/dflash-hidden-probe/prompts \
  --output-dir "$ROOT/results/np4-nmax7-probe" \
  --rounds spec \
  --requests-per-prompt 4 \
  --n-predict 512 \
  --warmup-predict 64 \
  --parallel 4 \
  --ctx 32768 \
  --batch 2048 \
  --ubatch 512 \
  --threads 32 \
  --spec-draft-n-max 7 \
  --base-port 18920
