#!/bin/bash
set -u -o pipefail

usage() {
    cat <<'EOF'
Usage: scripts/apple/vaachas-validate-metal.sh --model /path/to/vaachas-ship.gguf [options]

Options:
  --model PATH          production text GGUF (required)
  --mmproj PATH         production mmproj GGUF (enables vision probes)
  --out DIR             evidence output directory
  --device NAME         Metal device name (default: MTL0)
  --skip-text           skip text CPU/Metal oracle
  --skip-vision         skip multimodal oracle
  --skip-bench          skip llama-bench
  --operators-only      build and run operator probes only
  --full-sweep          also run the full serial test-backend-ops sweep (slow)

Environment:
  VAACHAS_ALLOW_UNVERIFIED_MODEL=1  permit non-production model/mmproj hashes
  VAACHAS_NO_MMPROJ_OFFLOAD=1       add --no-mmproj-offload to the vision probe
  VAACHAS_BANDWIDTH_GBPS=N          record theoretical decode ceiling context
EOF
}

MODEL=""
MMPROJ=""
OUTDIR=""
DEVICE="MTL0"
SKIP_TEXT=0
SKIP_VISION=0
SKIP_BENCH=0
OPERATORS_ONLY=0
FULL_SWEEP=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --mmproj) MMPROJ="$2"; shift 2 ;;
        --out) OUTDIR="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --skip-text) SKIP_TEXT=1; shift ;;
        --skip-vision) SKIP_VISION=1; shift ;;
        --skip-bench) SKIP_BENCH=1; shift ;;
        --operators-only) OPERATORS_ONLY=1; shift ;;
        --full-sweep) FULL_SWEEP=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ -z "$MODEL" ]; then
    usage >&2
    exit 2
fi
if [ ! -f "$MODEL" ]; then
    echo "model not found: $MODEL" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
if [ -z "$OUTDIR" ]; then
    OUTDIR="$REPO_ROOT/metal-validation-evidence-$(date -u +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUTDIR"
OUTDIR=$(CDPATH= cd -- "$OUTDIR" && pwd)
BUILD_DIR="$REPO_ROOT/build-metal-validation"
BIN_DIR="$BUILD_DIR/bin"
SERVER="$BIN_DIR/llama-server"
BENCH="$BIN_DIR/llama-bench"
OPS="$BIN_DIR/test-backend-ops"

EXPECTED_MODEL_SHA256="2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6"
EXPECTED_MMPROJ_SHA256="44a077021f6f10132d6b3d1d5d2da60474b7177c74ee21c7a6fcfa5856abd790"

for tool in cmake python3 shasum; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "missing required tool: $tool" >&2
        exit 2
    fi
done

sha256_of() {
    shasum -a 256 "$1" | awk '{print $1}'
}

MODEL_SHA256=$(sha256_of "$MODEL")
if [ "$MODEL_SHA256" != "$EXPECTED_MODEL_SHA256" ] && [ "${VAACHAS_ALLOW_UNVERIFIED_MODEL:-0}" != "1" ]; then
    echo "model hash mismatch: got $MODEL_SHA256, expected production $EXPECTED_MODEL_SHA256" >&2
    echo "set VAACHAS_ALLOW_UNVERIFIED_MODEL=1 only for deliberate non-production experiments" >&2
    exit 2
fi
if [ -n "$MMPROJ" ]; then
    if [ ! -f "$MMPROJ" ]; then
        echo "mmproj not found: $MMPROJ" >&2
        exit 2
    fi
    MMPROJ_SHA256=$(sha256_of "$MMPROJ")
    if [ "$MMPROJ_SHA256" != "$EXPECTED_MMPROJ_SHA256" ] && [ "${VAACHAS_ALLOW_UNVERIFIED_MODEL:-0}" != "1" ]; then
        echo "mmproj hash mismatch: got $MMPROJ_SHA256, expected production $EXPECTED_MMPROJ_SHA256" >&2
        exit 2
    fi
else
    MMPROJ_SHA256=""
    SKIP_VISION=1
fi

mkdir -p "$OUTDIR/logs"
{
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "repo_root=$REPO_ROOT"
    echo "git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_branch=$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
    echo "model=$MODEL"
    echo "model_sha256=$MODEL_SHA256"
    echo "mmproj=$MMPROJ"
    echo "mmproj_sha256=$MMPROJ_SHA256"
    echo "device=$DEVICE"
    echo "bandwidth_gbps=${VAACHAS_BANDWIDTH_GBPS:-unset}"
    echo "== uname =="; uname -a
    echo "== sw_vers =="; sw_vers 2>&1 || true
    echo "== xcodebuild =="; xcodebuild -version 2>&1 || true
    echo "== cmake =="; cmake --version 2>&1 | head -3
    echo "== hardware =="; system_profiler SPHardwareDataType 2>&1 || true
    echo "== displays =="; system_profiler SPDisplaysDataType 2>&1 || true
    echo "== sysctl =="; sysctl -n machdep.cpu.brand_string 2>/dev/null || true; sysctl -n hw.memsize 2>/dev/null || true; sysctl -n hw.ncpu 2>/dev/null || true
    echo "== memory_pressure before =="; memory_pressure 2>&1 || true
    echo "== vm_stat before =="; vm_stat 2>&1 || true
} > "$OUTDIR/environment.txt" 2>&1

echo "building Metal validation binaries; evidence: $OUTDIR"
cmake -S "$REPO_ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=ON \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=OFF \
    -DGGML_METAL_SHADER_DEBUG=ON \
    > "$OUTDIR/logs/configure.log" 2>&1
if [ "$?" -ne 0 ]; then
    echo "cmake configure failed; see $OUTDIR/logs/configure.log" >&2
    exit 1
fi

JOBS=$(sysctl -n hw.ncpu 2>/dev/null || echo 4)
: > "$OUTDIR/logs/build.log"
for target in ggml-metal-lib test-backend-ops llama-server llama-bench; do
    echo "== target $target ==" >> "$OUTDIR/logs/build.log"
    cmake --build "$BUILD_DIR" -j"$JOBS" --target "$target" >> "$OUTDIR/logs/build.log" 2>&1
    rc=$?
    echo "$rc" > "$OUTDIR/logs/build-$target.rc"
    if [ "$rc" -ne 0 ]; then
        echo "build target $target failed; see $OUTDIR/logs/build.log" >&2
        exit 1
    fi
done

{
    shasum -a 256 "$SERVER" "$BENCH" "$OPS" "$BIN_DIR/default.metallib" 2>/dev/null || true
    for f in "$BIN_DIR"/libggml*.dylib; do
        if [ -f "$f" ]; then shasum -a 256 "$f" 2>/dev/null || true; fi
    done
} > "$OUTDIR/binary-hashes.txt"

clang -x objective-c -fobjc-arc -framework Foundation -framework Metal \
    "$SCRIPT_DIR/metal_inventory.m" -o "$OUTDIR/metal-inventory" \
    > "$OUTDIR/logs/metal-inventory-build.log" 2>&1
INVENTORY_BUILD_RC=$?
echo "$INVENTORY_BUILD_RC" > "$OUTDIR/logs/metal-inventory-build.rc"
if [ "$INVENTORY_BUILD_RC" -eq 0 ]; then
    "$OUTDIR/metal-inventory" > "$OUTDIR/metal-device-inventory.txt" 2>&1
    echo "$?" > "$OUTDIR/metal-device-inventory.rc"
else
    echo "metal inventory compile failed" > "$OUTDIR/metal-device-inventory.txt"
    echo "2" > "$OUTDIR/metal-device-inventory.rc"
fi

mkdir -p "$OUTDIR/operators"
run_ops() {
    name="$1"
    shift
    "$OPS" "$@" > "$OUTDIR/operators/$name.log" 2>&1
    rc=$?
    echo "$rc" > "$OUTDIR/operators/$name.rc"
    return 0
}

set +e
if [ "$FULL_SWEEP" -eq 1 ]; then
    run_ops full-serial test -b "$DEVICE" -j 1
fi
for type in vt3w6656v2 vt3w4096v2 vt2w6656v2 vt2w19968v2 vq4g128v2; do
    run_ops "MUL_MAT-$type" test -b "$DEVICE" -o MUL_MAT -p "$type"
    run_ops "GET_ROWS-$type" test -b "$DEVICE" -o GET_ROWS -p "$type"
    run_ops "CPY-$type" test -b "$DEVICE" -o CPY -p "$type"
done
run_ops TIED-vq4g128v2 test -b "$DEVICE" -o 'ADD(type=vq4g128v2,n=6656,m=16,r=4)'
run_ops fwht-prodwidth test -b "$DEVICE" -o MUL_MAT_HADAMARD -p 'k=(512|4096),'
(
    export GGML_METAL_DISABLE_VAACHAS=1
    for type in vt3w6656v2 vt3w4096v2 vt2w6656v2 vt2w19968v2 vq4g128v2; do
        "$OPS" support -b "$DEVICE" -o MUL_MAT -p "$type"
    done
) > "$OUTDIR/operators/kill-switch.log" 2>&1
echo "$?" > "$OUTDIR/operators/kill-switch.rc"

python3 - "$OUTDIR" <<'PY' > "$OUTDIR/operators/summary.txt"
import os
import re
import sys

outdir = sys.argv[1]
opdir = os.path.join(outdir, "operators")
ansi = re.compile(chr(27) + r"\[[0-9;]*m")
types = "vt3w6656v2 vt3w4096v2 vt2w6656v2 vt2w19968v2 vq4g128v2".split()
expected = {"MUL_MAT": 14, "GET_ROWS": 1, "CPY": 2}
hard_fail = False
lines = []
for typ in types:
    for op in ("MUL_MAT", "GET_ROWS", "CPY"):
        want = 2 if op == "GET_ROWS" and typ == "vq4g128v2" else expected[op]
        stem = os.path.join(opdir, op + "-" + typ)
        with open(stem + ".log", encoding="utf-8", errors="replace") as f:
            rows = [ansi.sub("", line.rstrip("\n")) for line in f]
        rows = [line for line in rows if line.startswith("  " + op + "(")]
        unsupported = sum("not supported" in line for line in rows)
        ok = sum(re.search(r"\bOK\b", line) is not None for line in rows)
        failed = sum(re.search(r"\bFAIL\b", line) is not None for line in rows)
        other = len(rows) - unsupported - ok - failed
        missing = want - len(rows)
        with open(stem + ".rc", encoding="ascii") as f:
            rc = int(f.read().strip())
        status = "execute-pass" if ok == want and not (unsupported or failed or other or missing) and rc == 0 else "FAIL"
        hard_fail = hard_fail or status != "execute-pass"
        lines.append(f"{op} {typ}: {status} (execute-ok={ok} unsupported={unsupported} failed={failed} other={other} missing={missing} rc={rc})")
with open(os.path.join(opdir, "TIED-vq4g128v2.log"), encoding="utf-8", errors="replace") as f:
    rows = [ansi.sub("", line.rstrip("\n")) for line in f]
rows = [line for line in rows if line.startswith("  ADD(")]
ok = sum(re.search(r"\bOK\b", line) is not None for line in rows)
failed = sum(re.search(r"\bFAIL\b", line) is not None for line in rows)
with open(os.path.join(opdir, "TIED-vq4g128v2.rc"), encoding="ascii") as f:
    rc = int(f.read().strip())
status = "execute-pass" if len(rows) == 1 and ok == 1 and failed == 0 and rc == 0 else "FAIL"
hard_fail = hard_fail or status != "execute-pass"
lines.append(f"TIED vq4g128v2: {status} (rows={len(rows)} ok={ok} failed={failed} rc={rc} expected=1)")
with open(os.path.join(opdir, "fwht-prodwidth.log"), encoding="utf-8", errors="replace") as f:
    rows = [ansi.sub("", line.rstrip("\n")) for line in f]
rows = [line for line in rows if line.startswith("  MUL_MAT_HADAMARD(")]
ok = sum(re.search(r"\bOK\b", line) is not None for line in rows)
failed = sum(re.search(r"\bFAIL\b", line) is not None for line in rows)
with open(os.path.join(opdir, "fwht-prodwidth.rc"), encoding="ascii") as f:
    rc = int(f.read().strip())
status = "execute-pass" if len(rows) == 5 and ok == 5 and failed == 0 and rc == 0 else "FAIL"
hard_fail = hard_fail or status != "execute-pass"
lines.append(f"FWHT production widths: {status} (rows={len(rows)} ok={ok} failed={failed} rc={rc} expected=5)")
with open(os.path.join(opdir, "kill-switch.log"), encoding="utf-8", errors="replace") as f:
    rows = [ansi.sub("", line.rstrip("\n")) for line in f]
rows = [line for line in rows if line.startswith("  MUL_MAT(")]
unsupported = sum("NOT SUPPORTED" in line for line in rows)
with open(os.path.join(opdir, "kill-switch.rc"), encoding="ascii") as f:
    rc = int(f.read().strip())
status = "execute-pass" if len(rows) == 70 and unsupported == 70 and rc == 0 else "FAIL"
hard_fail = hard_fail or status != "execute-pass"
lines.append(f"Vaachas kill switch: {status} (rows={len(rows)} unsupported={unsupported} rc={rc} expected=70)")
print("\n".join(lines))
sys.exit(1 if hard_fail else 0)
PY
OPS_RC=$?
echo "$OPS_RC" > "$OUTDIR/operators/summary.rc"
cat "$OUTDIR/operators/summary.txt"

if [ "$OPERATORS_ONLY" -eq 1 ]; then
    find "$OUTDIR" -type f ! -name SHA256SUMS.txt -exec shasum -a 256 {} \; | sort > "$OUTDIR/SHA256SUMS.txt"
    echo "operator-only evidence complete: $OUTDIR"
    exit "$OPS_RC"
fi

TEXT_RC=0
if [ "$SKIP_TEXT" -eq 0 ]; then
    mkdir -p "$OUTDIR/text-oracle"
    set +e
    python3 "$SCRIPT_DIR/vaachas_metal_text_oracle.py" \
        --binary "$SERVER" \
        --model "$MODEL" \
        --outdir "$OUTDIR/text-oracle" \
        --metal-device "$DEVICE" \
        --metal-ngl 99 \
        > "$OUTDIR/text-oracle-console.log" 2>&1
    TEXT_RC=$?
    echo "$TEXT_RC" > "$OUTDIR/text-oracle.rc"
    cat "$OUTDIR/text-oracle-console.log"
fi

VISION_RC=0
VISION_FALLBACK_RC=0
if [ "$SKIP_VISION" -eq 0 ]; then
    mkdir -p "$OUTDIR/vision-oracle"
    VISION_EXTRA=""
    if [ "${VAACHAS_NO_MMPROJ_OFFLOAD:-0}" = "1" ]; then
        VISION_EXTRA="--no-mmproj-offload"
    fi
    set +e
    python3 "$SCRIPT_DIR/vaachas_metal_vision_oracle.py" \
        --binary "$SERVER" \
        --model "$MODEL" \
        --mmproj "$MMPROJ" \
        --images "$SCRIPT_DIR/vaachas-metal-probe-images" \
        --outdir "$OUTDIR/vision-oracle" \
        --device "$DEVICE" \
        --ngl 99 \
        $VISION_EXTRA \
        > "$OUTDIR/vision-oracle-console.log" 2>&1
    VISION_RC=$?
    echo "$VISION_RC" > "$OUTDIR/vision-oracle.rc"
    cat "$OUTDIR/vision-oracle-console.log"

    if [ "$VISION_RC" -ne 0 ] && [ "${VAACHAS_NO_MMPROJ_OFFLOAD:-0}" != "1" ]; then
        mkdir -p "$OUTDIR/vision-oracle-cpu-fallback"
        python3 "$SCRIPT_DIR/vaachas_metal_vision_oracle.py" \
            --binary "$SERVER" \
            --model "$MODEL" \
            --mmproj "$MMPROJ" \
            --images "$SCRIPT_DIR/vaachas-metal-probe-images" \
            --outdir "$OUTDIR/vision-oracle-cpu-fallback" \
            --device "$DEVICE" \
            --ngl 99 \
            --no-mmproj-offload \
            > "$OUTDIR/vision-oracle-cpu-fallback-console.log" 2>&1
        VISION_FALLBACK_RC=$?
        echo "$VISION_FALLBACK_RC" > "$OUTDIR/vision-oracle-cpu-fallback.rc"
        cat "$OUTDIR/vision-oracle-cpu-fallback-console.log"
    fi
fi

BENCH_RC=0
if [ "$SKIP_BENCH" -eq 0 ]; then
    {
        echo "== memory_pressure before bench =="; memory_pressure 2>&1 || true
        echo "== vm_stat before bench =="; vm_stat 2>&1 || true
    } > "$OUTDIR/memory-before-bench.txt" 2>&1
    set +e
    /usr/bin/time -l "$BENCH" -m "$MODEL" --device "$DEVICE" -ngl 99 -p 512 -n 128 -r 3 \
        > "$OUTDIR/llama-bench.log" 2>&1
    BENCH_RC=$?
    echo "$BENCH_RC" > "$OUTDIR/llama-bench.rc"
    {
        echo "== memory_pressure after bench =="; memory_pressure 2>&1 || true
        echo "== vm_stat after bench =="; vm_stat 2>&1 || true
    } > "$OUTDIR/memory-after-bench.txt" 2>&1
    tail -80 "$OUTDIR/llama-bench.log"
fi

{
    echo "operator_summary_rc=$OPS_RC"
    echo "text_oracle_rc=$TEXT_RC"
    echo "vision_oracle_rc=$VISION_RC"
    echo "vision_oracle_cpu_fallback_rc=$VISION_FALLBACK_RC"
    echo "llama_bench_rc=$BENCH_RC"
    if [ -n "${VAACHAS_BANDWIDTH_GBPS:-}" ]; then
        python3 - <<PY
bandwidth = float("${VAACHAS_BANDWIDTH_GBPS}")
print("bandwidth_gbps=%s" % bandwidth)
print("approx_weight_traffic_gib_per_token=12.1")
print("bandwidth_gibps=%.3f" % (bandwidth / 1.073741824))
print("theoretical_decode_ceiling_tokens_per_sec=%.3f" % ((bandwidth / 1.073741824) / 12.1))
PY
    fi
    echo "strict_labeling=physical Apple silicon evidence only for the exact machine, OS, driver, commit, and binaries recorded here"
} > "$OUTDIR/validation-exit-summary.txt"

cat > "$OUTDIR/README.txt" <<'EOF'
This directory contains physical-Apple-silicon Metal validation evidence.
Send the complete directory, including SHA256SUMS.txt, back without editing it.
The evidence is valid only for the exact chip, RAM size, macOS version, commit,
and binaries recorded here. It is not a cross-Mac or performance generalization.
EOF

find "$OUTDIR" -type f ! -name SHA256SUMS.txt -exec shasum -a 256 {} \; | sort > "$OUTDIR/SHA256SUMS.txt"

echo "validation evidence complete: $OUTDIR"
echo "summary: operators=$OPS_RC text=$TEXT_RC vision=$VISION_RC vision_fallback=$VISION_FALLBACK_RC bench=$BENCH_RC"
if [ "$OPS_RC" -ne 0 ] || [ "$TEXT_RC" -ne 0 ] || [ "$VISION_RC" -ne 0 ] || [ "$BENCH_RC" -ne 0 ]; then
    exit 1
fi
exit 0
