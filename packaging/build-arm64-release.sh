#!/bin/bash
# Build and package the CPU-only release artifact (Linux arm64, multi-backend).
# Produces dist-out/vaachas-arm64-cpu-runtime.tar.gz
# Mirrors build-cpu-release.sh; uses the exact configuration validated in arm64-cpu CI.
set -euo pipefail
cd "$(dirname "$0")/.."
# container jobs run as root while the checkout is owned by the runner user;
# without this git refuses to read the repo and the binary embeds "commit unknown"
git config --global --add safe.directory "*" 2>/dev/null || true
# container checkouts have no .git - feed the commit to the version embedding explicitly
CMAKE_COMMIT_FLAGS="-DLLAMA_BUILD_COMMIT=${GITHUB_SHA:0:8}"
ROOT=$(pwd)

echo "== configure (multi-backend cpu variants, arm64)"
cmake -B build-arm64 -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DCMAKE_BUILD_TYPE=Release $CMAKE_COMMIT_FLAGS
echo "== build"
cmake --build build-arm64 -j"$(nproc)" --target llama-server

[ -x build-arm64/bin/llama-server ] || { echo "llama-server missing after build"; exit 1; }

SYSLIB=/usr/lib/aarch64-linux-gnu
rm -rf dist-out
mkdir -p dist-out/pkg/vaachas-arm64-cpu-runtime
cp -a build-arm64/bin/*.so* dist-out/pkg/vaachas-arm64-cpu-runtime/ 2>/dev/null || true
# backend variant libs can land outside bin/ depending on cmake version - sweep the tree for any missing
while IFS= read -r f; do
    base=$(basename "$f")
    [ -e "dist-out/pkg/vaachas-arm64-cpu-runtime/$base" ] || cp -a "$f" dist-out/pkg/vaachas-arm64-cpu-runtime/ 2>/dev/null || true
done < <(find build-arm64 -name "*.so*" -type f -o -name "*.so*" -type l 2>/dev/null | grep -v CMakeFiles)
cp build-arm64/bin/llama-server dist-out/pkg/vaachas-arm64-cpu-runtime/
chmod +x dist-out/pkg/vaachas-arm64-cpu-runtime/llama-server
# runtime libs not produced by the build but required at runtime
for lib in libssl.so.3 libcrypto.so.3 libgomp.so.1; do
    [ -f "$SYSLIB/$lib" ] && cp "$SYSLIB/$lib" dist-out/pkg/vaachas-arm64-cpu-runtime/ || echo "warn: $lib not found in system"
done
cp LICENSE dist-out/pkg/vaachas-arm64-cpu-runtime/ 2>/dev/null || echo "warn: LICENSE missing"
cp packaging/README-arm64-cpu-runtime.txt dist-out/pkg/vaachas-arm64-cpu-runtime/README.txt
# make the package relocatable: rewrite all rpaths to $ORIGIN (see build-cpu-release.sh)
command -v patchelf >/dev/null 2>&1 || { echo "error: patchelf not installed - cannot produce relocatable package"; exit 1; }
for f in dist-out/pkg/vaachas-arm64-cpu-runtime/llama-server dist-out/pkg/vaachas-arm64-cpu-runtime/*.so*; do
    if [ -f "$f" ] && [ ! -L "$f" ]; then
        patchelf --set-rpath '$ORIGIN' "$f"
    fi
done
# self-validation: the CI runner is native arm64, so exercise the packaged artifact
# from a foreign cwd with no environment setup before shipping it
echo "== packaged artifact self-validation"
cd /tmp
"$ROOT/dist-out/pkg/vaachas-arm64-cpu-runtime/llama-server" --version 2>&1 | head -3
"$ROOT/dist-out/pkg/vaachas-arm64-cpu-runtime/llama-server" --list-devices > "$ROOT/dist-out/packaged-scan.log" 2>&1 && echo "PACKAGED-SCAN-RC0" || echo "PACKAGED-SCAN-FAILED rc=$?"
head -8 "$ROOT/dist-out/packaged-scan.log"
cd "$ROOT"
# checksum manifest of the package contents
cd dist-out/pkg/vaachas-arm64-cpu-runtime
sha256sum * > SHA256SUMS.txt 2>/dev/null || true
cd ../../..
tar czf dist-out/vaachas-arm64-cpu-runtime.tar.gz -C dist-out/pkg vaachas-arm64-cpu-runtime
echo "== arm64 cpu runtime tarball:"
ls -la dist-out/vaachas-arm64-cpu-runtime.tar.gz
echo "BUILD-ARM64-ARTIFACTS-OK"
