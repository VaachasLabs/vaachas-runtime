#!/bin/bash
# Build and package the CUDA release artifacts.
# Intended environment: nvidia/cuda:12.4.1-devel-ubuntu22.04 (or compatible CUDA 12.4 devel toolchain).
# Produces in dist-out/:
#   vaachas-cuda-runtime.tar.gz  - user-facing server package (quickstart target)
#   vaachas-llama-build.tgz      - self-contained bin/ layout for harness/integration use
set -euo pipefail
cd "$(dirname "$0")/.."

ARCHS="${CUDA_ARCHS:-80;86;89;90}"
echo "== configure (archs: $ARCHS)"
cmake -B build-cuda -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" -DCMAKE_BUILD_TYPE=Release
echo "== build"
cmake --build build-cuda -j"$(nproc)" --target llama-server

BIN=build-cuda/bin/llama-server
[ -x "$BIN" ] || { echo "llama-server missing after build"; exit 1; }

SYSLIB=/usr/lib/x86_64-linux-gnu
for lib in libssl.so.3 libcrypto.so.3 libgomp.so.1; do
    [ -f "$SYSLIB/$lib" ] || { echo "system lib missing: $lib - install libssl3/libgomp1"; exit 1; }
done

rm -rf dist-out
mkdir -p dist-out/pkg/vaachas-cuda-runtime
cp "$BIN" dist-out/pkg/vaachas-cuda-runtime/llama-server
cp "$SYSLIB/libssl.so.3" "$SYSLIB/libcrypto.so.3" "$SYSLIB/libgomp.so.1" dist-out/pkg/vaachas-cuda-runtime/
cp packaging/README-cuda-runtime.txt dist-out/pkg/vaachas-cuda-runtime/README.txt
chmod +x dist-out/pkg/vaachas-cuda-runtime/llama-server
tar czf dist-out/vaachas-cuda-runtime.tar.gz -C dist-out/pkg vaachas-cuda-runtime
echo "== cuda runtime tarball:"
ls -la dist-out/vaachas-cuda-runtime.tar.gz

# self-contained leaderboard/integration build: bin/ layout, all CUDA userspace libs bundled
echo "== packaging self-contained llama-build"
python3 -m pip install --quiet --no-cache-dir --target /tmp/nvlibs \
    nvidia-cuda-runtime-cu12==12.4.127 nvidia-cublas-cu12==12.4.5.8 nvidia-nccl-cu12==2.21.5
mkdir -p dist-out/pkg2/bin
cp "$BIN" dist-out/pkg2/bin/llama-server
cp "$SYSLIB/libssl.so.3" "$SYSLIB/libcrypto.so.3" "$SYSLIB/libgomp.so.1" dist-out/pkg2/bin/
cp /tmp/nvlibs/nvidia/cuda_runtime/lib/libcudart.so.12* dist-out/pkg2/bin/ 2>/dev/null || cp /tmp/nvlibs/nvidia/cuda_runtime/lib64/libcudart.so.12* dist-out/pkg2/bin/
cp /tmp/nvlibs/nvidia/cublas/lib/libcublas.so.12* /tmp/nvlibs/nvidia/cublas/lib/libcublasLt.so.12* /tmp/nvlibs/nvidia/cublas/lib/libnvJitLink.so.12* dist-out/pkg2/bin/ 2>/dev/null
cp /tmp/nvlibs/nvidia/nccl/lib/libnccl.so.2* dist-out/pkg2/bin/
chmod +x dist-out/pkg2/bin/llama-server
tar czf dist-out/vaachas-llama-build.tgz -C dist-out/pkg2 bin
ls -la dist-out/vaachas-llama-build.tgz

echo "== dependency audit (should resolve only system/driver libs as external):"
LD_LIBRARY_PATH=dist-out/pkg2/bin ldd dist-out/pkg2/bin/llama-server 2>&1 | grep "not found" | head -10; echo "audit done (no output above = all deps resolve)"
echo "BUILD-CUDA-ARTIFACTS-OK"
