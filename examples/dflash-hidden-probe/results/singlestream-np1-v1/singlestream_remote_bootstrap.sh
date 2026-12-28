#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/dflash-singlestream
RUNTIME_COMMIT=b9635e5059542be7bb6379d2b47e2e92303fbad2
VAACHAS_REPO=VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF
VAACHAS_REV=d7752abcee44dea43706db402b269a0e9a2393a0
VAACHAS_FILE=vaachas-ternary-30b.gguf
VAACHAS_SHA256=2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6
DRAFT_REPO=ggml-org/Muse-Glimmer-1.5-30B-GGUF
DRAFT_REV=4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa
DRAFT_Q8_FILE=dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
DRAFT_Q8_SHA256=b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235

mkdir -p "$ROOT"/{logs,models/vaachas,models/draft-q8,results}
rm -f "$ROOT/BOOTSTRAP_OK" "$ROOT/BOOTSTRAP_FAILED"
date -u +%FT%TZ > "$ROOT/BOOTSTRAP_STARTED"
trap 'rc=$?; if [ "$rc" -ne 0 ]; then date -u +%FT%TZ > "$ROOT/BOOTSTRAP_FAILED"; fi' EXIT

export DEBIAN_FRONTEND=noninteractive
export GIT_TERMINAL_PROMPT=0

apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl git cmake ninja-build build-essential pkg-config \
  python3 python3-pip python3-venv

{
  echo '=== uname ==='; uname -a
  echo '=== date ==='; date -u
  echo '=== nvidia-smi ==='; nvidia-smi || true
  echo '=== memory ==='; free -h
  echo '=== disk ==='; df -h
  echo '=== cpu ==='; lscpu
  echo '=== nvcc ==='; nvcc --version || true
  echo '=== cmake ==='; cmake --version
  echo '=== gcc ==='; gcc --version | head -1
  echo '=== ipinfo ==='; curl -fsSL https://ipinfo.io/json || true
} > "$ROOT/system-inventory.txt" 2>&1

python3 - <<'PY'
import json, subprocess, sys
raw = subprocess.check_output(['curl', '-fsSL', 'https://ipinfo.io/json'], text=True)
data = json.loads(raw)
trusted = {'US','CA','AT','BE','BG','HR','CY','CZ','DK','EE','FI','FR','DE','GR','HU','IE','IT','LV','LT','LU','MT','NL','PL','PT','RO','SK','SI','ES','SE','GB','JP','KR','AU','NZ','CH'}
print('host-visible ipinfo:', data)
if data.get('country') not in trusted:
    print('untrusted or unknown host jurisdiction', file=sys.stderr)
    sys.exit(3)
PY

python3 -m venv /opt/dflash-venv
/opt/dflash-venv/bin/pip install --no-cache-dir --upgrade pip
/opt/dflash-venv/bin/pip install --no-cache-dir huggingface_hub==2.8.0

cd "$ROOT"
if [ ! -d runtime/.git ]; then
  git clone --depth 1 --branch dflash-spike https://github.com/VaachasLabs/vaachas-runtime.git runtime
fi
actual_runtime_commit=$(git -C runtime rev-parse HEAD)
if [ "$actual_runtime_commit" != "$RUNTIME_COMMIT" ]; then
  echo "runtime commit mismatch: $actual_runtime_commit != $RUNTIME_COMMIT" | tee "$ROOT/BOOTSTRAP_FAILED"
  exit 4
fi

rm -rf "$ROOT/build-runtime"

(
  set +e
  cmake -S "$ROOT/runtime" -B "$ROOT/build-runtime" -G Ninja \
    -DGGML_CUDA=ON \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DLLAMA_BUILD_TESTS=OFF
  rc=$?
  if [ "$rc" -eq 0 ]; then
    cmake --build "$ROOT/build-runtime" --target llama-server -j 16
    rc=$?
  fi
  echo "$rc" > "$ROOT/logs/build-runtime.rc"
) > "$ROOT/logs/build-runtime.log" 2>&1 &
build_pid_runtime=$!

download_one() {
  name=$1
  repo=$2
  rev=$3
  file=$4
  dest=$5
  expected=$6
  (
    set +e
    /opt/dflash-venv/bin/hf download "$repo" "$file" --revision "$rev" --local-dir "$dest"
    rc=$?
    if [ "$rc" -eq 0 ]; then
      actual=$(sha256sum "$dest/$file" | awk '{print $1}')
      if [ "$actual" != "$expected" ]; then
        echo "sha256 mismatch for $file: $actual != $expected"
        rc=7
      fi
    fi
    echo "$rc" > "$ROOT/logs/download-$name.rc"
  ) > "$ROOT/logs/download-$name.log" 2>&1 &
}

download_one vaachas "$VAACHAS_REPO" "$VAACHAS_REV" "$VAACHAS_FILE" "$ROOT/models/vaachas" "$VAACHAS_SHA256"
download_pid_vaachas=$!
download_one draft-q8 "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_Q8_FILE" "$ROOT/models/draft-q8" "$DRAFT_Q8_SHA256"
download_pid_draft_q8=$!

set +e
wait "$build_pid_runtime" "$download_pid_vaachas" "$download_pid_draft_q8"
set -e

failed=0
for f in \
  "$ROOT"/logs/build-runtime.rc \
  "$ROOT"/logs/download-vaachas.rc \
  "$ROOT"/logs/download-draft-q8.rc; do
  if [ ! -f "$f" ] || [ "$(cat "$f")" != "0" ]; then
    echo "failed step: $f"
    failed=1
  fi
done
if [ "$failed" -ne 0 ]; then
  echo 'one or more bootstrap steps failed' | tee "$ROOT/BOOTSTRAP_FAILED"
  exit 8
fi

test -x "$ROOT/build-runtime/bin/llama-server"
"$ROOT/build-runtime/bin/llama-server" --version > "$ROOT/logs/runtime-server-version.log" 2>&1 || true

sha256sum \
  "$ROOT/models/vaachas/$VAACHAS_FILE" \
  "$ROOT/models/draft-q8/$DRAFT_Q8_FILE" \
  "$ROOT/build-runtime/bin/llama-server" \
  > "$ROOT/bootstrap-sha256sums.txt"

git -C runtime rev-parse HEAD > "$ROOT/runtime-commit.txt"
cp /root/singlestream_remote_bootstrap.sh "$ROOT/singlestream_remote_bootstrap.sh" 2>/dev/null || true
df -h > "$ROOT/disk-after-bootstrap.txt"
date -u +%FT%TZ > "$ROOT/BOOTSTRAP_OK"
echo BOOTSTRAP_OK
