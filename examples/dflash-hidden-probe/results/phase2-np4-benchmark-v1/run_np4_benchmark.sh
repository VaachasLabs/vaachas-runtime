#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/dflash-phase2
OUT="$ROOT/results/phase2-np4-benchmark"
rm -f "$ROOT/NP4_OK" "$ROOT/NP4_FAILED"
date -u +%FT%TZ > "$ROOT/NP4_STARTED"
trap 'rc=$?; if [ "$rc" -ne 0 ]; then date -u +%FT%TZ > "$ROOT/NP4_FAILED"; fi' EXIT
if [ -e "$OUT" ]; then
  echo "output exists: $OUT" >&2
  exit 3
fi
preexisting_gpu=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
if [ -n "$preexisting_gpu" ]; then
  echo "refusing to start with pre-existing GPU compute processes:" >&2
  echo "$preexisting_gpu" >&2
  exit 4
fi
{
  echo "=== pre-np4 nvidia-smi ==="
  nvidia-smi || true
  echo "=== pre-np4 memory/disk ==="
  free -h
  df -h
} | tee "$ROOT/logs/pre-np4-system.log"
cd "$ROOT/runtime"
/opt/dflash-venv/bin/python examples/dflash-hidden-probe/run_phase2_np4_benchmark.py \
  --server-binary "$ROOT/build-runtime/bin/llama-server" \
  --model "$ROOT/models/vaachas/vaachas-ternary-30b.gguf" \
  --draft-model "$ROOT/models/draft-q8/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf" \
  --prompt-dir examples/dflash-hidden-probe/prompts \
  --output-dir "$OUT" \
  --rounds dense,spec,spec,dense \
  --requests-per-prompt 4 \
  --n-predict 512 \
  --warmup-predict 64 \
  --parallel 4 \
  --ctx 32768 \
  --batch 2048 \
  --ubatch 512 \
  --threads 32 \
  2>&1 | tee "$ROOT/logs/np4-runner.log"
cp "$ROOT/system-inventory.txt" "$OUT/system-inventory.txt" 2>/dev/null || true
cp "$ROOT/runtime-commit.txt" "$OUT/runtime-commit.txt" 2>/dev/null || true
cp "$ROOT/run_np4_benchmark.sh" "$OUT/run_np4_benchmark.sh"
{
  echo "=== post-np4 nvidia-smi ==="
  nvidia-smi || true
  echo "=== post-np4 memory/disk ==="
  free -h
  df -h
} > "$OUT/post-np4-system.txt" 2>&1
rm -f "$ROOT/results/phase2-np4-benchmark.tar.gz"
tar -C "$ROOT/results" -czf "$ROOT/results/phase2-np4-benchmark.tar.gz" phase2-np4-benchmark
sha256sum "$ROOT/results/phase2-np4-benchmark.tar.gz" > "$ROOT/results/phase2-np4-archive-sha256.txt"
cat "$ROOT/results/phase2-np4-archive-sha256.txt"
date -u +%FT%TZ > "$ROOT/NP4_OK"
echo NP4_OK
