#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/dflash-phase2
RUNTIME_COMMIT=216e3e14bad6780eba50fbec88292d1990657454
UPSTREAM_COMMIT=5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098
VAACHAS_REPO=VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF
VAACHAS_REV=d7752abcee44dea43706db402b269a0e9a2393a0
VAACHAS_FILE=vaachas-ternary-30b.gguf
VAACHAS_SHA256=2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6
REF_REPO=ggml-org/Muse-Glimmer-1.5-30B-GGUF
REF_REV=4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa
REF_FILE=Muse-Glimmer-1.5-30B-BF16.gguf
REF_SHA256=651f3e7ef198452db679b9c8d45f77a04dc74d8a8d60df0a569a4440044deecb
DRAFT_BF16_FILE=dflash-Muse-Glimmer-1.5-30B-BF16.gguf
DRAFT_BF16_SHA256=6b908d77470299c0e9861f4ee9bd2baacdfb129e64119546ca78053e753e8817
DRAFT_Q8_FILE=dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
DRAFT_Q8_SHA256=b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235

mkdir -p "$ROOT"/{logs,models/vaachas,models/reference,models/draft-bf16,models/draft-q8,results}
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
/opt/dflash-venv/bin/pip install --no-cache-dir numpy==2.2.6 huggingface_hub==2.8.0

cd "$ROOT"
if [ ! -d runtime/.git ]; then
  git clone --depth 1 --branch dflash-spike https://github.com/VaachasLabs/vaachas-runtime.git runtime
fi
actual_runtime_commit=$(git -C runtime rev-parse HEAD)
if [ "$actual_runtime_commit" != "$RUNTIME_COMMIT" ]; then
  echo "runtime commit mismatch: $actual_runtime_commit != $RUNTIME_COMMIT" | tee "$ROOT/BOOTSTRAP_FAILED"
  exit 4
fi

if [ ! -d upstream/.git ]; then
  mkdir -p upstream
  git -C upstream init
  git -C upstream remote add origin https://github.com/ggml-org/llama.cpp.git
fi
git -C upstream fetch --depth 1 origin "$UPSTREAM_COMMIT"
git -C upstream checkout --detach FETCH_HEAD
actual_upstream_commit=$(git -C upstream rev-parse HEAD)
if [ "$actual_upstream_commit" != "$UPSTREAM_COMMIT" ]; then
  echo "upstream commit mismatch: $actual_upstream_commit != $UPSTREAM_COMMIT" | tee "$ROOT/BOOTSTRAP_FAILED"
  exit 5
fi

rm -rf "$ROOT/build-runtime" "$ROOT/build-upstream"

build_one() {
  name=$1
  src=$2
  (
    set +e
    cmake -S "$src" -B "$ROOT/build-$name" -G Ninja \
      -DGGML_CUDA=ON \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DLLAMA_BUILD_TESTS=OFF
    rc=$?
    if [ "$rc" -eq 0 ]; then
      cmake --build "$ROOT/build-$name" --target llama-server -j 8
      rc=$?
    fi
    echo "$rc" > "$ROOT/logs/build-$name.rc"
  ) > "$ROOT/logs/build-$name.log" 2>&1 &
}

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

build_one runtime "$ROOT/runtime"
build_pid_runtime=$!
build_one upstream "$ROOT/upstream"
build_pid_upstream=$!
download_one vaachas "$VAACHAS_REPO" "$VAACHAS_REV" "$VAACHAS_FILE" "$ROOT/models/vaachas" "$VAACHAS_SHA256"
download_pid_vaachas=$!
download_one reference "$REF_REPO" "$REF_REV" "$REF_FILE" "$ROOT/models/reference" "$REF_SHA256"
download_pid_reference=$!
download_one draft-bf16 "$REF_REPO" "$REF_REV" "$DRAFT_BF16_FILE" "$ROOT/models/draft-bf16" "$DRAFT_BF16_SHA256"
download_pid_draft_bf16=$!
download_one draft-q8 "$REF_REPO" "$REF_REV" "$DRAFT_Q8_FILE" "$ROOT/models/draft-q8" "$DRAFT_Q8_SHA256"
download_pid_draft_q8=$!

set +e
wait "$build_pid_runtime" "$build_pid_upstream" "$download_pid_vaachas" "$download_pid_reference" "$download_pid_draft_bf16" "$download_pid_draft_q8"
set -e

failed=0
for f in \
  "$ROOT"/logs/build-runtime.rc \
  "$ROOT"/logs/build-upstream.rc \
  "$ROOT"/logs/download-vaachas.rc \
  "$ROOT"/logs/download-reference.rc \
  "$ROOT"/logs/download-draft-bf16.rc \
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
test -x "$ROOT/build-upstream/bin/llama-server"
"$ROOT/build-runtime/bin/llama-server" --version > "$ROOT/logs/runtime-server-version.log" 2>&1 || true
"$ROOT/build-upstream/bin/llama-server" --version > "$ROOT/logs/upstream-server-version.log" 2>&1 || true

sha256sum \
  "$ROOT/models/vaachas/$VAACHAS_FILE" \
  "$ROOT/models/reference/$REF_FILE" \
  "$ROOT/models/draft-bf16/$DRAFT_BF16_FILE" \
  "$ROOT/models/draft-q8/$DRAFT_Q8_FILE" \
  "$ROOT/build-runtime/bin/llama-server" \
  "$ROOT/build-upstream/bin/llama-server" \
  > "$ROOT/bootstrap-sha256sums.txt"

git -C runtime rev-parse HEAD > "$ROOT/runtime-commit.txt"
git -C upstream rev-parse HEAD > "$ROOT/upstream-commit.txt"
cp /root/phase2_remote_bootstrap.sh "$ROOT/phase2_remote_bootstrap.sh" 2>/dev/null || true
df -h > "$ROOT/disk-after-bootstrap.txt"
date -u +%FT%TZ > "$ROOT/BOOTSTRAP_OK"
echo BOOTSTRAP_OK
