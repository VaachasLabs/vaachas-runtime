#!/bin/bash
# DFlash stability probe measurement runner. Requires: binary built, models downloaded+verified.
cd /root
SERVER=/root/vaachas-runtime/build/bin/llama-server
MODEL=/root/vaachas-ternary-30b.gguf
DRAFT=/root/dflash-draft.gguf
OUT=/root/stability-results
mkdir -p "$OUT"

# machine fingerprint
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  sha256sum "$SERVER" "$MODEL" "$DRAFT"
  cd /root/vaachas-runtime && git log --oneline -1
} > "$OUT/machine-fingerprint.txt" 2>&1

cd /root
python3 probe_stability.py   --server-binary "$SERVER"   --model "$MODEL"   --draft "$DRAFT"   --prompt /root/coding.txt   --out "$OUT/coding"   --reps-fresh 4 --reps-lived 4 --n-predict 512   > "$OUT/probe-coding.log" 2>&1
echo "coding-rc=$?" >> "$OUT/probe-status.txt"

python3 probe_stability.py   --server-binary "$SERVER"   --model "$MODEL"   --draft "$DRAFT"   --prompt /root/reasoning.txt   --out "$OUT/reasoning"   --reps-fresh 4 --reps-lived 4 --n-predict 512   > "$OUT/probe-reasoning.log" 2>&1
echo "reasoning-rc=$?" >> "$OUT/probe-status.txt"

echo done > /root/probe-complete.marker
