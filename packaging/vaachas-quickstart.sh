#!/usr/bin/env bash
# Vaachas Ternary 1.0 30B - one-command quickstart
# Platforms: Linux x86-64 (incl. WSL2), macOS Apple Silicon (M1+)
# Usage:  bash vaachas-quickstart.sh [--cpu] [--gpu] [--mm] [--no-launch] [--dir PATH] [--spec none|ngram|dflash]
#   --spec ngram   opt into ngram-cache speculative decoding for the single-user np=1 server lane
#   --spec dflash  experimental DFlash opt-in; quality validation pending; greedy bitwise stability not guaranteed
#   --allow-untested  consent to running --spec dflash outside the validated CUDA lane (non-interactive use)
#
# Source of truth: packaging/vaachas-quickstart.sh in github.com/VaachasLabs/vaachas-runtime
# The *_PKG_SHA256 values below are patched by the publish-release workflow at
# publication time; the copy served from huggingface.co/VaachasLabs/vaachas-runtime
# always carries the hashes of the currently published artifacts.
set -euo pipefail

MODEL_REPO="VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF"
RUNTIME_REPO="VaachasLabs/vaachas-runtime"
CUDA_PKG_SHA256="4cbf156e4588f2d6f6fee0b002bec17504f0350263ab522809330db7f1095f9a"
CPU_PKG_SHA256="88d1bc711717b139d9990c4f6bae9c50201731957c85dab56a6b4ca69372b414"
MACOS_PKG_SHA256="a196c6b265ffeb53450aff68391065b3d50c571bb338fa490afa75b3338bf92d"
MODEL_SHA256="2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6"
MMPROJ_SHA256="44a077021f6f10132d6b3d1d5d2da60474b7177c74ee21c7a6fcfa5856abd790"
DFLASH_SHA256="b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235"
MODEL_URL_FILE="vaachas-ternary-30b.gguf"
MMPROJ_URL_FILE="mmproj-vaachas-ternary-30b.gguf"
DFLASH_URL_FILE="dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"

MODE="auto"; WANT_MM=0; LAUNCH=1; DEST="$HOME/vaachas"; SPEC=none; ALLOW_UNTESTED=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) MODE="cpu";;
    --gpu) MODE="gpu";;
    --mm) WANT_MM=1;;
    --no-launch) LAUNCH=0;;
    --spec) SPEC="${2:-}"; shift;;
    --allow-untested) ALLOW_UNTESTED=1;;
    --dir) DEST="$2"; shift;;
    -h|--help) grep '^#' "$0" | head -6; exit 0;;
    *) echo "unknown option $1"; exit 1;;
  esac; shift 2>/dev/null || true
done
case "$SPEC" in
  none|ngram|dflash) ;;
  *) echo "--spec must be one of: none ngram dflash"; exit 1;;
esac

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

OS=$(uname -s)
ARCH=$(uname -m)
IS_MAC=0
if [ "$OS" = "Darwin" ]; then
  [ "$ARCH" = "arm64" ] || fail "Intel Macs are not supported - Apple Silicon (M1 or newer) required"
  IS_MAC=1
  # hard floor before any download: the published binary's Mach-O deployment target
  # is macOS 15.0, anything older dies with a cryptic dyld error after 13GB of downloads
  OSVER=$(sw_vers -productVersion 2>/dev/null || echo "0")
  OSMAJOR=${OSVER%%.*}
  case "$OSMAJOR" in ''|*[!0-9]*) OSMAJOR=0;; esac
  if [ "$OSMAJOR" -lt 15 ]; then
    fail "macOS 15.0 or newer is required - this Mac runs macOS $OSVER. The prebuilt runtime cannot start on older macOS; upgrade macOS first (or build from source)."
  fi
elif [ "$OS" = "Linux" ]; then
  [ "$ARCH" = "x86_64" ] || fail "only Linux x86-64 is supported in this release"
else
  fail "unsupported platform: $OS $ARCH - Linux x86-64 or Apple Silicon macOS required"
fi

# validation/testing override: substitute a different model file+hash (used by CI
# with a small synthetic model; never needed for normal use)
MODEL_FILE="${VAACHAS_QS_MODEL_FILE:-$MODEL_URL_FILE}"
MMPROJ_FILE="${VAACHAS_QS_MMPROJ_FILE:-$MMPROJ_URL_FILE}"
DFLASH_FILE="${VAACHAS_QS_DFLASH_FILE:-$DFLASH_URL_FILE}"
if [ -n "${VAACHAS_QS_MODEL_SHA256:-}" ]; then MODEL_SHA256="$VAACHAS_QS_MODEL_SHA256"; fi
if [ -n "${VAACHAS_QS_DFLASH_SHA256:-}" ]; then DFLASH_SHA256="$VAACHAS_QS_DFLASH_SHA256"; fi
if [ "$MODEL_FILE" != "$MODEL_URL_FILE" ]; then WANT_MM=0; fi

if [ $IS_MAC -eq 0 ]; then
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
fi

step "Detecting hardware"
if [ $IS_MAC -eq 1 ]; then
  MODE=mac
  MEM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
  MEM_GB=$((MEM_BYTES / 1073741824))
  echo "apple silicon mac with ${MEM_GB}GB unified memory"
  # hard floor: the 13.1GB model plus runtime overhead does not fit under any
  # configuration below ~15GB. Skipped only under the validation override
  # (small substitute model), never for the real model.
  if [ "$MEM_GB" -lt 15 ] && [ "$MODEL_FILE" = "$MODEL_URL_FILE" ]; then
    fail "${MEM_GB}GB unified memory is below the 15GB minimum - the 13.1GB model plus runtime memory does not fit on this Mac under any configuration."
  fi
  if [ "$MEM_GB" -lt 20 ]; then
    echo "NOTE: ${MEM_GB}GB is tight for a 13.1GB model - close other large apps; using reduced context"
    MAC_CTX=8192
  elif [ "$MEM_GB" -lt 30 ]; then
    MAC_CTX=8192
  else
    MAC_CTX=16384
  fi
elif [ "$MODE" = auto ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
    case "$VRAM_MIB" in ''|*[!0-9]*) VRAM_MIB=0;; esac
    if [ "$VRAM_MIB" -ge 15000 ]; then MODE=gpu; else MODE=cpu; echo "GPU has ${VRAM_MIB}MiB (<15GB); falling back to CPU runtime"; fi
  else MODE=cpu; echo "no NVIDIA GPU detected - using CPU runtime"; fi
fi
echo "mode: $MODE"

if [ "$SPEC" = dflash ]; then
  if [ "$MODE" != gpu ]; then
    # outside the validated CUDA lane, dflash requires explicit informed consent:
    # interactive 'yes' at a terminal, or --allow-untested for scripted use.
    if [ "$MODE" = mac ]; then
      # memory floor is physical, not preferential: 13.1GB model + 3GB draft +
      # runtime/OS does not meaningfully fit below 24GB unified memory.
      MIN_MEM_GB=24
      if [ $WANT_MM -eq 1 ]; then MIN_MEM_GB=32; fi
      if [ "$MEM_GB" -lt "$MIN_MEM_GB" ]; then
        fail "--spec dflash on Apple Silicon needs at least ${MIN_MEM_GB}GB unified memory in this configuration (13.1GB model + ~3GB draft + runtime/OS); detected ${MEM_GB}GB. These floors are derived estimates - the configuration itself is untested."
      fi
      if [ "$MAC_CTX" -gt 8192 ]; then
        MAC_CTX=8192
        echo "NOTE: context reduced to 8192 - the DFlash draft adds ~3GB of memory pressure (derived estimate, not a measurement)"
      fi
      echo "================================================================"
      echo "WARNING: --spec dflash on Apple Silicon is ALPHA-UNTESTED."
      echo "  - it has never run on Metal/Apple Silicon, not even once"
      echo "  - the server may fail to initialize, crash, or be slower than dense"
      echo "  - output quality validation is pending even on validated CUDA, and"
      echo "    greedy outputs are not guaranteed to be bitwise stable"
      echo "  - the draft adds a 3GB download and ~3GB of memory use"
      echo "  Whether it works or fails, please report the result:"
      echo "  github.com/VaachasLabs/vaachas-runtime/issues - measurements decide"
      echo "  whether this becomes a supported configuration."
      echo "================================================================"
    else
      echo "================================================================"
      echo "WARNING: --spec dflash on CPU is measured SLOWER than dense decoding."
      echo "  - measured 1.6 tok/s vs 2.8 tok/s dense on a many-core AVX-512 Xeon:"
      echo "    verification is compute-bound on CPU and the 3GB draft model pays"
      echo "    its own cost on every speculation step"
      echo "  - there is no expected performance benefit; experimentation only"
      echo "  - the draft adds a 3GB download and ~3GB of RAM use"
      echo "================================================================"
    fi
    if [ "$ALLOW_UNTESTED" != 1 ]; then
      if [ -t 0 ]; then
        printf "Type 'yes' to proceed with this untested configuration: "
        read -r CONSENT || CONSENT=""
        case "$CONSENT" in
          [Yy][Ee][Ss]) echo "proceeding with untested --spec dflash configuration";;
          *) fail "aborted - use --spec none or --spec ngram, or pass --allow-untested for scripted use";;
        esac
      else
        fail "--spec dflash outside the validated CUDA lane requires consent: re-run interactively and type 'yes' at the prompt, or pass --allow-untested for scripted use"
      fi
    fi
  fi
  if [ "$MODE" = gpu ]; then
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
    fail "--spec dflash requires a visible NVIDIA GPU"
  fi
  VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  case "$VRAM_MIB" in ''|*[!0-9]*) VRAM_MIB=0;; esac
  MIN_VRAM_MIB=20000
  if [ $WANT_MM -eq 1 ]; then MIN_VRAM_MIB=23000; fi
  if [ "$VRAM_MIB" -lt "$MIN_VRAM_MIB" ]; then
    if [ $WANT_MM -eq 1 ]; then
      fail "--spec dflash with --mm needs a 24GB-class NVIDIA GPU in the quickstart configuration; detected ${VRAM_MIB}MiB. The measured DFlash adder is 3440MiB (3.36GiB) on top of multimodal memory."
    fi
    fail "--spec dflash needs at least 20000MiB NVIDIA VRAM in the quickstart configuration; detected ${VRAM_MIB}MiB. The measured DFlash adder is 3440MiB (3.36GiB)."
  fi
  fi
  echo "NOTE: DFlash is experimental: output quality validation is pending and greedy bitwise stability is not guaranteed"
fi

mkdir -p "$DEST"

step "Checking disk space"
# the real model needs ~15GB (13.1GB model + runtime + workspace); a substitute
# validation model needs almost nothing, so the requirement scales with what is
# actually missing. A verified-complete model file needs no re-download space.
NEED_KB=$((2*1024*1024))
if [ ! -f "$DEST/$MODEL_FILE" ] && [ "$MODEL_FILE" = "$MODEL_URL_FILE" ]; then NEED_KB=$((15*1024*1024)); fi
if [ "$SPEC" = dflash ] && [ ! -f "$DEST/$DFLASH_FILE" ] && [ "$DFLASH_FILE" = "$DFLASH_URL_FILE" ]; then NEED_KB=$((NEED_KB+3*1024*1024)); fi
AVAIL_KB=$(df -Pk "$DEST" 2>/dev/null | awk 'NR==2{print $4}')
case "$AVAIL_KB" in ''|*[!0-9]*) AVAIL_KB=0;; esac
if [ "$AVAIL_KB" -lt "$NEED_KB" ]; then
  fail "insufficient disk space in $DEST - need ~$((NEED_KB/1024/1024))GB free, only $((AVAIL_KB/1024/1024))GB available"
fi

if [ $IS_MAC -eq 1 ]; then
  step "Downloading model files into $DEST (13.1 GB, one time only)"
  # download semantics: every file lands in .part first and is renamed to its
  # final name only after the sha256 passes, so the final name only ever holds
  # verified bytes. Interrupted runs resume the .part automatically - no manual
  # deletion ever needed. caffeinate keeps the Mac awake during the long download.
  curl_dl() {
    local url="$1" final="$2" sha="$3" tries=0
    if [ -f "$final" ]; then
      if echo "$sha  $final" | shasum -a 256 -c - >/dev/null 2>&1; then
        echo "  $final already present, checksum ok"; return 0
      fi
      if [ -z "$url" ]; then
        echo "  ERROR: pre-staged $final fails its checksum" >&2; return 1
      fi
      echo "  existing $final fails checksum - removing and re-downloading"
      rm -f "$final"
    fi
    if [ -z "$url" ]; then
      echo "  ERROR: $final is missing and has no download source" >&2; return 1
    fi
    while [ $tries -lt 4 ]; do
      # final attempt starts fresh: a stale .part can make the server reject the
      # resume range outright (curl error 33 - e.g. the artifact was republished
      # smaller mid-download) and every retry would fail identically otherwise
      if [ $tries -eq 3 ]; then rm -f "$final.part"; fi
      if caffeinate -i curl -fL -C - --retry 3 --retry-all-errors --connect-timeout 20 -o "$final.part" "$url"; then
        if echo "$sha  $final.part" | shasum -a 256 -c - >/dev/null 2>&1; then
          mv "$final.part" "$final"
          echo "  $final downloaded and verified"
          return 0
        fi
        echo "  checksum mismatch after download - discarding"
        rm -f "$final.part"
      fi
      tries=$((tries+1)); echo "  retry $tries for $final"
      sleep 2
    done
    return 1
  }
  cd "$DEST"
  MURL=""
  if [ "$MODEL_FILE" = "$MODEL_URL_FILE" ]; then
    MURL="https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_URL_FILE"
  fi
  curl_dl "$MURL" "$MODEL_FILE" "$MODEL_SHA256" || fail "model file unavailable"
  if [ $WANT_MM -eq 1 ]; then
    curl_dl "https://huggingface.co/$MODEL_REPO/resolve/main/$MMPROJ_URL_FILE" "$MMPROJ_FILE" "$MMPROJ_SHA256" || fail "mmproj download failed"
  fi
  curl_dl "https://huggingface.co/$RUNTIME_REPO/resolve/main/vaachas-macos-runtime.tar.gz" vaachas-macos-runtime.tar.gz "$MACOS_PKG_SHA256" || fail "runtime download failed"
else
  step "Checking Python"
  command -v python3 >/dev/null || fail "python3 not found - install it first (Ubuntu/Debian: sudo apt install python3)"
  if ! python3 -m pip --version >/dev/null 2>&1; then
    echo "pip missing - installing (may ask for sudo password)"
    if command -v apt-get >/dev/null; then sudo apt-get update -qq && sudo apt-get install -y -qq python3-pip || fail "could not install python3-pip"
    else fail "pip missing and no apt-get; install python3-pip manually"; fi
  fi
  python3 -m pip install -q --user -U huggingface_hub 2>/dev/null || python3 -m pip install -q --user --break-system-packages -U huggingface_hub || fail "pip install huggingface_hub failed"

  if [ "$SPEC" = dflash ]; then
    step "Downloading model files into $DEST (16.1 GB with the DFlash draft, one time only)"
  else
    step "Downloading model files into $DEST (13.1 GB, one time only)"
  fi
  DLFILES=""
  [ -f "$DEST/$MODEL_FILE" ] || DLFILES="$MODEL_FILE"
  if [ $WANT_MM -eq 1 ] && [ ! -f "$DEST/$MMPROJ_FILE" ]; then DLFILES="$DLFILES $MMPROJ_FILE"; fi
  if [ "$SPEC" = dflash ] && [ ! -f "$DEST/$DFLASH_FILE" ]; then DLFILES="$DLFILES $DFLASH_FILE"; fi
  if [ "$MODE" = gpu ]; then PKG=vaachas-cuda-runtime.tar.gz; PKGSHA=$CUDA_PKG_SHA256; else PKG=vaachas-cpu-runtime.tar.gz; PKGSHA=$CPU_PKG_SHA256; fi
  python3 - "$MODEL_REPO" "$RUNTIME_REPO" "$DEST" "$PKG" $DLFILES <<'PYEOF'
import sys, os
model_repo, rt_repo, dest, pkg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
files = [f for f in sys.argv[5:] if f]
from huggingface_hub import hf_hub_download
for f in files:
    hf_hub_download(model_repo, f, local_dir=dest)
    print('  got', f, flush=True)
if not os.path.exists(os.path.join(dest, pkg)):
    hf_hub_download(rt_repo, pkg, local_dir=dest)
    print('  got', pkg, flush=True)
PYEOF
fi

if [ $IS_MAC -eq 0 ]; then
  step "Verifying checksums"
  # linux: macOS files were already verified per-file during download. On any
  # mismatch here the corrupt file is removed automatically so a re-run simply
  # resumes/redownloads - no manual deletion needed.
  cd "$DEST"
  echo "$MODEL_SHA256  $MODEL_FILE" | sha256sum -c - || { rm -f "$MODEL_FILE"; fail "model checksum mismatch - the corrupt file was removed; re-run the script"; }
  if [ $WANT_MM -eq 1 ]; then
    echo "$MMPROJ_SHA256  $MMPROJ_FILE" | sha256sum -c - || { rm -f "$MMPROJ_FILE"; fail "mmproj checksum mismatch - the corrupt file was removed; re-run the script"; }
  fi
  if [ "$SPEC" = dflash ]; then
    echo "$DFLASH_SHA256  $DFLASH_FILE" | sha256sum -c - || { rm -f "$DFLASH_FILE"; fail "DFlash draft checksum mismatch - the corrupt file was removed; re-run the script"; }
  fi
  echo "$PKGSHA  $PKG" | sha256sum -c - || { rm -f "$PKG"; fail "runtime checksum mismatch - the corrupt file was removed; re-run the script"; }
fi

step "Extracting runtime"
if [ $IS_MAC -eq 1 ]; then
  [ -d vaachas-macos-runtime ] || tar xzf vaachas-macos-runtime.tar.gz
  RT="$DEST/vaachas-macos-runtime"
else
  tar xzf "$PKG"
  if [ "$MODE" = gpu ]; then RT="$DEST/vaachas-cuda-runtime"; else RT="$DEST/vaachas-cpu-runtime"; fi
fi
[ -d "$RT" ] || fail "runtime directory missing after extract"
chmod +x "$RT/llama-server" 2>/dev/null || true

step "Verifying the runtime on this machine"
# the package is self-contained: all required userspace libraries are bundled
# beside the binary (linux: $ORIGIN RUNPATH; macOS: @loader_path dylibs). no pip
# CUDA install, no LD_LIBRARY_PATH, no homebrew, no system toolkit needed.
# --list-devices exercises the full dynamic-backend scan.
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
MMARGS=()
if [ $WANT_MM -eq 1 ]; then MMARGS=(--mmproj "$DEST/$MMPROJ_FILE"); fi
SPECARGS=()
if [ "$SPEC" != none ]; then
  SERVER_HELP=$("$RT/llama-server" --help 2>/dev/null || true)
  case "$SERVER_HELP" in *'--spec {none,ngram,dflash}'*) HAS_SPEC_PRESET=1;; *) HAS_SPEC_PRESET=0;; esac
  if [ "$HAS_SPEC_PRESET" = 1 ]; then
    SPECARGS=(--spec "$SPEC")
  elif [ "$SPEC" = ngram ]; then
    # transitional compatibility with published runtimes that predate the --spec preset
    SPECARGS=(--spec-type ngram-cache)
  else
    fail "--spec dflash requires a runtime build with --spec support; update the runtime package"
  fi
fi
if [ "$SPEC" = dflash ]; then SPECARGS=("${SPECARGS[@]}" -md "$DEST/$DFLASH_FILE" --spec-draft-ngl all); fi
if [ "$MODE" = mac ]; then
  if [ $WANT_MM -eq 1 ]; then
    echo "NOTE: vision support on Apple Silicon is the least-tested configuration - report issues"
  fi
  CMD=("$RT/llama-server" -m "$DEST/$MODEL_FILE" --alias vaachas-ternary-30b ${MMARGS[@]+"${MMARGS[@]}"} ${SPECARGS[@]+"${SPECARGS[@]}"} -ngl 99 -c "$MAC_CTX" -np 1 --host 127.0.0.1 --port 8080)
elif [ "$MODE" = gpu ]; then
  if [ $WANT_MM -eq 1 ]; then
    CMD=("$RT/llama-server" -m "$DEST/$MODEL_FILE" --alias vaachas-ternary-30b ${MMARGS[@]+"${MMARGS[@]}"} ${SPECARGS[@]+"${SPECARGS[@]}"} -ngl 99 -c 8192 -np 1 --host 127.0.0.1 --port 8080)
  else
    CMD=("$RT/llama-server" -m "$DEST/$MODEL_FILE" --alias vaachas-ternary-30b ${SPECARGS[@]+"${SPECARGS[@]}"} -ngl 99 -c 16384 -np 1 --host 127.0.0.1 --port 8080)
  fi
else
  THREADS=$(nproc 2>/dev/null || echo 4)
  case "$THREADS" in ''|*[!0-9]*) THREADS=4;; esac
  [ "$THREADS" -lt 4 ] && THREADS=4
  [ "$THREADS" -gt 32 ] && THREADS=32
  CMD=(env VAACHAS_V2_Q8=1 OMP_PROC_BIND=close "$RT/llama-server" -m "$DEST/$MODEL_FILE" --alias vaachas-ternary-30b ${MMARGS[@]+"${MMARGS[@]}"} ${SPECARGS[@]+"${SPECARGS[@]}"} -ngl 0 -c 4096 -np 1 -t "$THREADS" -tb "$THREADS" --host 127.0.0.1 --port 8080)
fi
if command -v ss >/dev/null 2>&1 && ss -ltn 2>/dev/null | grep -q ':8080 '; then
  echo "WARNING: port 8080 already in use - the server may fail to start; check the log"
fi
if [ $IS_MAC -eq 1 ] && command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:8080 -sTCP:LISTEN 2>/dev/null | grep -q 8080; then
  echo "WARNING: port 8080 already in use - the server may fail to start; check the log"
fi
echo "starting: ${CMD[*]}"
if [ $IS_MAC -eq 1 ]; then
  nohup "${CMD[@]}" > "$DEST/server.log" 2>&1 < /dev/null &
else
  setsid nohup "${CMD[@]}" > "$DEST/server.log" 2>&1 < /dev/null &
fi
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
