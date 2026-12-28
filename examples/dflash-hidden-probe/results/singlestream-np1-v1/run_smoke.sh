#!/usr/bin/env bash
set -euo pipefail
cd /root/dflash-singlestream/runtime/examples/dflash-hidden-probe
python3 run_singlestream_spec_benchmark.py \
  --server-binary /root/dflash-singlestream/build-runtime/bin/llama-server \
  --model /root/dflash-singlestream/models/vaachas/vaachas-ternary-30b.gguf \
  --draft-model /root/dflash-singlestream/models/draft-q8/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --prompt-dir /root/dflash-singlestream/runtime/examples/dflash-hidden-probe/prompts \
  --output-dir /root/dflash-singlestream/results/smoke-np1-v1 \
  --cycles 1 --n-predict 32 --warmup-predict 16 --threads 32 \
  > /root/dflash-singlestream/smoke.log 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then date -u +%FT%TZ > /root/dflash-singlestream/SMOKE_DONE; else date -u +%FT%TZ > /root/dflash-singlestream/SMOKE_FAILED; fi
exit "$rc"
