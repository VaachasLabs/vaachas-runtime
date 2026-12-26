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

# self-contained leaderboard/integration build: bin/ layout, all CUDA userspace libs bundled.
# direct NEEDED deps of the static binary: libcudart.so.12 libcublas.so.12 libcublasLt.so.12
# libnccl.so.2 (+ libcuda.so.1 which is the driver and must NOT be bundled). libnvJitLink.so.12
# is dlopened by cublasLt at runtime on Hopper+; bundled as insurance. libgomp/ssl/crypto as above.
echo "== packaging self-contained llama-build"
python3 -m pip install --quiet --no-cache-dir --target /tmp/nvlibs     nvidia-cuda-runtime-cu12==12.4.127 nvidia-cublas-cu12==12.4.5.8     nvidia-nccl-cu12==2.21.5 nvidia-nvjitlink-cu12==12.4.127

copy_one() {
    # copy exactly one library glob, failing loudly if absent
    local srcglob="$1" dest="$2"
    local match
    match=$(ls $srcglob 2>/dev/null | head -1)
    [ -n "$match" ] || { echo "REQUIRED LIB MISSING: $srcglob"; exit 1; }
    cp "$match" "$dest/"
    echo "  bundled: $(basename "$match")"
}

mkdir -p dist-out/pkg2/bin
cp "$BIN" dist-out/pkg2/bin/llama-server
cp "$SYSLIB/libssl.so.3" "$SYSLIB/libcrypto.so.3" "$SYSLIB/libgomp.so.1" dist-out/pkg2/bin/
copy_one "/tmp/nvlibs/nvidia/cuda_runtime/lib/libcudart.so.12*" dist-out/pkg2/bin
copy_one "/tmp/nvlibs/nvidia/cublas/lib/libcublas.so.12*" dist-out/pkg2/bin
copy_one "/tmp/nvlibs/nvidia/cublas/lib/libcublasLt.so.12*" dist-out/pkg2/bin
copy_one "/tmp/nvlibs/nvidia/nvjitlink/lib/libnvJitLink.so.12*" dist-out/pkg2/bin
copy_one "/tmp/nvlibs/nvidia/nccl/lib/libnccl.so.2*" dist-out/pkg2/bin
chmod +x dist-out/pkg2/bin/llama-server
tar czf dist-out/vaachas-llama-build.tgz -C dist-out/pkg2 bin
ls -la dist-out/vaachas-llama-build.tgz

echo "== dependency audit (unresolved lines below, if any):"
LD_LIBRARY_PATH=dist-out/pkg2/bin ldd dist-out/pkg2/bin/llama-server 2>&1 | grep "not found" | head -10 || true
echo "audit done"
echo "BUILD-CUDA-ARTIFACTS-OK"
