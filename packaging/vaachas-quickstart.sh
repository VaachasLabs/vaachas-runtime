#!/usr/bin/env bash
# Vaachas Ternary 1.0 30B - one-command quickstart for Linux x86-64 (incl. WSL2)
# Usage:  bash vaachas-quickstart.sh [--cpu] [--gpu] [--mm] [--no-launch] [--dir PATH]
#
# Source of truth: packaging/vaachas-quickstart.sh in github.com/VaachasLabs/vaachas-runtime
# The CUDA_PKG_SHA256/CPU_PKG_SHA256 values below are patched by the publish-release
# workflow at publication time; the copy served from huggingface.co/VaachasLabs/vaachas-runtime
# always carries the hashes of the currently published artifacts.
set -euo pipefail

MODEL_REPO="VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF"
RUNTIME_REPO="VaachasLabs/vaachas-runtime"
CUDA_PKG_SHA256="4b4f14759a8d3d0fb69c101a94c2683faeb5f788ba35371ae3c77eca5b14caa9"
CPU_PKG_SHA256="df9bf0981bbb4769eb57956d8dca780f34383647666e59b93ada7d37a3e62da7"
MODEL_SHA256="2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6"
MMPROJ_SHA256="44a077021f6f10132d6b3d1d5d2da60474b7177c74ee21c7a6fcfa5856abd790"

MODE="auto"; WANT_MM=0; LAUNCH=1; DEST="$HOME/vaachas"
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) MODE="cpu";;
    --gpu) MODE="gpu";;
    --mm) WANT_MM=1;;
    --no-launch) LAUNCH=0;;
    --dir) DEST="$2"; shift;;
    -h|--help) grep '^#' "$0" | head -3; exit 0;;
    *) echo "unknown option $1"; exit 1;;
  esac; shift
done

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

uname -m | grep -q x86_64 || fail "only Linux x86-64 is supported in this release"
uname -s | grep -qi linux || fail "Linux (or WSL2 on Windows) required"
if grep -qi microsoft /proc/version 2>/dev/null; then
  echo "WSL2 detected - supported. Models will be stored inside the Linux filesystem (fast)."
fi

step "Checking C library version"
# the runtime binaries require glibc >= 2.34 (Ubuntu 22.04 or newer, Debian 12, Fedora 35+)
GLIBC_VER=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$' || echo "0.0")
GLIBC_MAJOR=${GLIBC_VER%.*}; GLIBC_MINOR=${GLIBC_VER#*.}
if [ "$GLIBC_MAJOR" -lt 2 ] || { [ "$GLIBC_MAJOR" -eq 2 ] && [ "$GLIBC_MINOR" -lt 34 ]; }; then
  fail "glibc $GLIBC_VER is too old - the runtime requires glibc 2.34+ (Ubuntu 22.04 or newer)"
fi

step "Detecting hardware"
if [ "$MODE" = auto ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
    case "$VRAM_MIB" in ''|*[!0-9]*) VRAM_MIB=0;; esac
    if [ "$VRAM_MIB" -ge 15000 ]; then MODE=gpu; else MODE=cpu; echo "GPU has ${VRAM_MIB}MiB (<15GB); falling back to CPU runtime"; fi
  else MODE=cpu; echo "no NVIDIA GPU detected - using CPU runtime"; fi
fi
echo "mode: $MODE"

step "Checking Python"
command -v python3 >/dev/null || fail "python3 not found - install it first (Ubuntu/Debian: sudo apt install python3)"
if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "pip missing - installing (may ask for sudo password)"
  if command -v apt-get >/dev/null; then sudo apt-get update -qq && sudo apt-get install -y -qq python3-pip || fail "could not install python3-pip"
  else fail "pip missing and no apt-get; install python3-pip manually"; fi
fi
python3 -m pip install -q --user -U huggingface_hub 2>/dev/null || python3 -m pip install -q --user --break-system-packages -U huggingface_hub || fail "pip install huggingface_hub failed"

step "Downloading model files into $DEST (13.1 GB, one time only)"
mkdir -p "$DEST"
DLFILES="vaachas-ternary-30b.gguf"
[ $WANT_MM -eq 1 ] && DLFILES="$DLFILES mmproj-vaachas-ternary-30b.gguf"
if [ "$MODE" = gpu ]; then PKG=vaachas-cuda-runtime.tar.gz; PKGSHA=$CUDA_PKG_SHA256; else PKG=vaachas-cpu-runtime.tar.gz; PKGSHA=$CPU_PKG_SHA256; fi
python3 - "$MODEL_REPO" "$RUNTIME_REPO" "$DEST" "$PKG" $DLFILES <<'PYEOF'
import sys
model_repo, rt_repo, dest, pkg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
files = sys.argv[5:]
from huggingface_hub import hf_hub_download
for f in files + ['SHA256SUMS.txt']:
    hf_hub_download(model_repo, f, local_dir=dest)
    print('  got', f, flush=True)
hf_hub_download(rt_repo, pkg, local_dir=dest)
print('  got', pkg, flush=True)
PYEOF

step "Verifying checksums"
cd "$DEST"
echo "$MODEL_SHA256  vaachas-ternary-30b.gguf" | sha256sum -c - || fail "model checksum mismatch - delete and retry"
if [ $WANT_MM -eq 1 ]; then
  echo "$MMPROJ_SHA256  mmproj-vaachas-ternary-30b.gguf" | sha256sum -c - || fail "mmproj checksum mismatch"
fi
echo "$PKGSHA  $PKG" | sha256sum -c - || fail "runtime checksum mismatch"

step "Extracting runtime"
tar xzf "$PKG"
if [ "$MODE" = gpu ]; then RT="$DEST/vaachas-cuda-runtime"; else RT="$DEST/vaachas-cpu-runtime"; fi
[ -d "$RT" ] || fail "runtime directory missing after extract"

step "Verifying the runtime on this machine"
# the package is self-contained: all required userspace libraries are bundled
# beside the binary and resolved through $ORIGIN RUNPATH. no pip CUDA install,
# no LD_LIBRARY_PATH, no system CUDA toolkit needed. --list-devices exercises
# the full dynamic-backend scan (GPU enumeration + CPU-variant selection).
if "$RT/llama-server" --list-devices >"$DEST/probe.log" 2>&1; then
  echo "runtime self-check passed:"
  sed 's/^/  /' "$DEST/probe.log" | head -5
else
  echo "---- probe output ----" >&2
  cat "$DEST/probe.log" >&2
  fail "the runtime failed its startup self-check on this machine - please report this output"
fi

if [ $LAUNCH -eq 0 ]; then step "Done - launch manually when ready"; exit 0; fi
step "Launching server"
if [ "$MODE" = gpu ]; then
  BIN="$RT/llama-server"
  if [ $WANT_MM -eq 1 ]; then
    CMD=("$BIN" -m "$DEST/vaachas-ternary-30b.gguf" --alias vaachas-ternary-30b --mmproj "$DEST/mmproj-vaachas-ternary-30b.gguf" -ngl 99 -c 8192 -np 1 --host 127.0.0.1 --port 8080)
  else
    CMD=("$BIN" -m "$DEST/vaachas-ternary-30b.gguf" --alias vaachas-ternary-30b -ngl 99 -c 16384 -np 1 --host 127.0.0.1 --port 8080)
  fi
else
  THREADS=$(nproc 2>/dev/null || echo 4)
  case "$THREADS" in ''|*[!0-9]*) THREADS=4;; esac
  [ "$THREADS" -lt 4 ] && THREADS=4
  [ "$THREADS" -gt 32 ] && THREADS=32
  if [ $WANT_MM -eq 1 ]; then
    CMD=(env VAACHAS_V2_Q8=1 OMP_PROC_BIND=close "$RT/llama-server" -m "$DEST/vaachas-ternary-30b.gguf" --alias vaachas-ternary-30b --mmproj "$DEST/mmproj-vaachas-ternary-30b.gguf" -ngl 0 -c 4096 -np 1 -t "$THREADS" -tb "$THREADS" --host 127.0.0.1 --port 8080)
  else
    CMD=(env VAACHAS_V2_Q8=1 OMP_PROC_BIND=close "$RT/llama-server" -m "$DEST/vaachas-ternary-30b.gguf" --alias vaachas-ternary-30b -ngl 0 -c 4096 -np 1 -t "$THREADS" -tb "$THREADS" --host 127.0.0.1 --port 8080)
  fi
fi
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ':8080 '; then
  echo "WARNING: port 8080 already in use - the server may fail to start; check the log"
fi
echo "starting: ${CMD[*]}"
setsid nohup "${CMD[@]}" > "$DEST/server.log" 2>&1 < /dev/null &
echo $! > "$DEST/server.pid"
sleep 5
if ! kill -0 "$(cat "$DEST/server.pid")" 2>/dev/null; then
  echo "ERROR: the server process exited immediately. Last log lines:" >&2
  tail -n 15 "$DEST/server.log" >&2 2>/dev/null
  fail "server did not start - see $DEST/server.log"
fi
cat <<DONEEOF

============================================================
Vaachas server is starting (pid $(cat "$DEST/server.pid")).
First load can take 1-5 minutes (CPU: longer). Watch progress:
  tail -f $DEST/server.log
When you see 'listening on http://localhost:8080', open:
  http://127.0.0.1:8080      <- built-in chat web UI
API (OpenAI-compatible):     http://127.0.0.1:8080/v1
Stop the server:             kill \$(cat "$DEST/server.pid")
============================================================
DONEEOF
