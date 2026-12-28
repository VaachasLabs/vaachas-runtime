#!/bin/bash
# Build and package the CPU-only release artifact (Linux x86-64, multi-backend).
# Produces dist-out/vaachas-cpu-runtime.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
# container jobs run as root while the checkout is owned by the runner user;
# without this git refuses to read the repo and the binary embeds "commit unknown"
git config --global --add safe.directory "*" 2>/dev/null || true
# container checkouts have no .git - feed the commit to the version embedding explicitly
CMAKE_COMMIT_FLAGS="-DLLAMA_BUILD_COMMIT=${GITHUB_SHA:0:8}"

echo "== configure (multi-backend cpu variants)"
cmake -B build-cpu -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DCMAKE_BUILD_TYPE=Release $CMAKE_COMMIT_FLAGS
echo "== build"
cmake --build build-cpu -j"$(nproc)" --target llama-server

[ -x build-cpu/bin/llama-server ] || { echo "llama-server missing after build"; exit 1; }

SYSLIB=/usr/lib/x86_64-linux-gnu
rm -rf dist-out
mkdir -p dist-out/pkg/vaachas-cpu-runtime
cp -a build-cpu/bin/*.so* dist-out/pkg/vaachas-cpu-runtime/ 2>/dev/null || true
# backend variant libs can land outside bin/ depending on cmake version - sweep the tree for any missing
while IFS= read -r f; do
    base=$(basename "$f")
    [ -e "dist-out/pkg/vaachas-cpu-runtime/$base" ] || cp -a "$f" dist-out/pkg/vaachas-cpu-runtime/ 2>/dev/null || true
done < <(find build-cpu -name "*.so*" -type f -o -name "*.so*" -type l 2>/dev/null | grep -v CMakeFiles)
cp build-cpu/bin/llama-server dist-out/pkg/vaachas-cpu-runtime/
chmod +x dist-out/pkg/vaachas-cpu-runtime/llama-server
# runtime libs not produced by the build but required at runtime
for lib in libssl.so.3 libcrypto.so.3 libgomp.so.1; do
    [ -f "$SYSLIB/$lib" ] && cp "$SYSLIB/$lib" dist-out/pkg/vaachas-cpu-runtime/ || echo "warn: $lib not found in system"
done
cp LICENSE dist-out/pkg/vaachas-cpu-runtime/ 2>/dev/null || echo "warn: LICENSE missing"
cp packaging/README-cpu-runtime.txt dist-out/pkg/vaachas-cpu-runtime/README.txt
# make the package relocatable: the CI build bakes the absolute build-host path
# into every binary/library RUNPATH, and its trailing empty element silently
# resolves to the caller's current working directory. Rewrite all rpaths to
# $ORIGIN so the package works when invoked by full path from any directory.
command -v patchelf >/dev/null 2>&1 || { echo "error: patchelf not installed - cannot produce relocatable package"; exit 1; }
for f in dist-out/pkg/vaachas-cpu-runtime/llama-server dist-out/pkg/vaachas-cpu-runtime/*.so*; do
    if [ -f "$f" ] && [ ! -L "$f" ]; then
        patchelf --set-rpath '$ORIGIN' "$f"
    fi
done
# checksum manifest of the package contents
cd dist-out/pkg/vaachas-cpu-runtime
sha256sum * > SHA256SUMS.txt 2>/dev/null || true
cd ../../..
tar czf dist-out/vaachas-cpu-runtime.tar.gz -C dist-out/pkg vaachas-cpu-runtime
echo "== cpu runtime tarball:"
ls -la dist-out/vaachas-cpu-runtime.tar.gz
echo "BUILD-CPU-ARTIFACTS-OK"
