#!/usr/bin/env bash
set -u
cd /root/dflash-singlestream/runtime/examples/dflash-hidden-probe
rm -f /root/dflash-singlestream/SINGLESTREAM_DONE /root/dflash-singlestream/SINGLESTREAM_FAILED
date -u +%FT%TZ > /root/dflash-singlestream/SINGLESTREAM_STARTED
python3 run_singlestream_spec_benchmark.py \
  --server-binary /root/dflash-singlestream/build-runtime/bin/llama-server \
  --model /root/dflash-singlestream/models/vaachas/vaachas-ternary-30b.gguf \
  --draft-model /root/dflash-singlestream/models/draft-q8/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --prompt-dir /root/dflash-singlestream/runtime/examples/dflash-hidden-probe/prompts \
  --output-dir /root/dflash-singlestream/results/singlestream-np1-v1 \
  --cycles 3 --n-predict 512 --warmup-predict 64 --threads 32 \
  > /root/dflash-singlestream/singlestream-full.log 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then
  date -u +%FT%TZ > /root/dflash-singlestream/SINGLESTREAM_DONE
else
  echo "$rc" > /root/dflash-singlestream/SINGLESTREAM_FAILED
fi
exit "$rc"
