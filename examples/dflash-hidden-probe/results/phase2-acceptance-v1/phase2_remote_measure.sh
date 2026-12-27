#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/dflash-phase2
OUT="$ROOT/results/phase2-acceptance"
VAACHAS_FILE=vaachas-ternary-30b.gguf
REF_FILE=Muse-Glimmer-1.5-30B-BF16.gguf
DRAFT_BF16_FILE=dflash-Muse-Glimmer-1.5-30B-BF16.gguf
DRAFT_Q8_FILE=dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
VAACHAS_SHA256=2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6
REF_SHA256=651f3e7ef198452db679b9c8d45f77a04dc74d8a8d60df0a569a4440044deecb
DRAFT_BF16_SHA256=6b908d77470299c0e9861f4ee9bd2baacdfb129e64119546ca78053e753e8817
DRAFT_Q8_SHA256=b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235
THREADS=${THREADS:-32}

if [ ! -f "$ROOT/BOOTSTRAP_OK" ]; then
  echo 'bootstrap marker missing' >&2
  exit 2
fi
if [ -e "$OUT" ] && [ "${ALLOW_REUSE:-0}" != "1" ]; then
  echo "output directory already exists: $OUT" >&2
  echo 'refusing to mix measurement settings; remove it deliberately or set ALLOW_REUSE=1' >&2
  exit 3
fi

preexisting_gpu=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
if [ -n "$preexisting_gpu" ]; then
  echo 'refusing to start with pre-existing GPU compute processes:' >&2
  echo "$preexisting_gpu" >&2
  exit 4
fi

rm -f "$ROOT/MEASURE_OK" "$ROOT/MEASURE_FAILED"
date -u +%FT%TZ > "$ROOT/MEASURE_STARTED"
trap 'rc=$?; if [ "$rc" -ne 0 ]; then date -u +%FT%TZ > "$ROOT/MEASURE_FAILED"; fi' EXIT

cd "$ROOT/runtime"
{
  echo '=== pre-measure nvidia-smi ==='
  nvidia-smi || true
  echo '=== pre-measure memory/disk ==='
  free -h
  df -h
  echo "THREADS=$THREADS"
} | tee "$ROOT/logs/pre-measure-system.log"

check_sha256() {
  path=$1
  expected=$2
  actual=$(sha256sum "$path" | awk '{print $1}')
  if [ "$actual" != "$expected" ]; then
    echo "sha256 mismatch for $path: $actual != $expected" >&2
    exit 7
  fi
}

check_sha256 "$ROOT/models/vaachas/$VAACHAS_FILE" "$VAACHAS_SHA256"
check_sha256 "$ROOT/models/reference/$REF_FILE" "$REF_SHA256"
check_sha256 "$ROOT/models/draft-bf16/$DRAFT_BF16_FILE" "$DRAFT_BF16_SHA256"
check_sha256 "$ROOT/models/draft-q8/$DRAFT_Q8_FILE" "$DRAFT_Q8_SHA256"

/opt/dflash-venv/bin/python examples/dflash-hidden-probe/run_phase2_acceptance.py \
  --test-server-binary "$ROOT/build-runtime/bin/llama-server" \
  --reference-server-binary "$ROOT/build-upstream/bin/llama-server" \
  --test-model "$ROOT/models/vaachas/$VAACHAS_FILE" \
  --reference-model "$ROOT/models/reference/$REF_FILE" \
  --draft-bf16-model "$ROOT/models/draft-bf16/$DRAFT_BF16_FILE" \
  --draft-q8-model "$ROOT/models/draft-q8/$DRAFT_Q8_FILE" \
  --prompt-dir examples/dflash-hidden-probe/prompts \
  --output-dir "$OUT" \
  --test-ngl 999 \
  --reference-ngl 0 \
  --draft-ngl 999 \
  --threads "$THREADS" \
  --n-predict 512 \
  2>&1 | tee "$ROOT/logs/phase2-runner.log"

python3 - <<'PY'
from pathlib import Path
import re
root = Path('/root/dflash-phase2')
out = root/'results/phase2-acceptance'
text = (root/'system-inventory.txt').read_text(encoding='utf-8', errors='replace')
text = re.sub(r'"ip": "[^"]+"', '"ip": "<redacted>"', text)
(out/'system-inventory.txt').write_text(text, encoding='utf-8', newline='\n')
PY
cp "$ROOT/bootstrap-sha256sums.txt" "$OUT/bootstrap-sha256sums.txt"
cp "$ROOT/runtime-commit.txt" "$OUT/runtime-commit.txt"
cp "$ROOT/upstream-commit.txt" "$OUT/upstream-commit.txt"
cp "$ROOT/phase2_remote_bootstrap.sh" "$OUT/phase2_remote_bootstrap.sh" 2>/dev/null || true

{
  echo '=== post-measure nvidia-smi ==='
  nvidia-smi || true
  echo '=== post-measure memory/disk ==='
  free -h
  df -h
} > "$OUT/post-measure-system.txt" 2>&1

if grep -RInaE 'hf_[A-Za-z0-9]{20,}|instance_api''_key|vast_api''_key' "$OUT" > "$ROOT/secret-scan-hits.txt" 2>/dev/null; then
  echo 'secret-like material found in output; refusing archive' >&2
  cat "$ROOT/secret-scan-hits.txt" >&2
  exit 9
fi

cp /root/phase2_remote_measure.sh "$OUT/phase2_remote_measure.sh" 2>/dev/null || true

rm -f "$ROOT/results/phase2-acceptance.tar.gz"
tar -C "$ROOT/results" -czf "$ROOT/results/phase2-acceptance.tar.gz" phase2-acceptance
sha256sum "$ROOT/results/phase2-acceptance.tar.gz" > "$ROOT/results/phase2-archive-sha256.txt"
cat "$ROOT/results/phase2-archive-sha256.txt"

date -u +%FT%TZ > "$ROOT/MEASURE_OK"
echo MEASURE_OK
