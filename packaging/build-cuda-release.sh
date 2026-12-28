#!/bin/bash
# Build and package the CUDA release artifacts.
# Intended environment: nvidia/cuda:12.4.1-devel-ubuntu22.04 (or compatible CUDA 12.4 devel toolchain).
# Produces in dist-out/:
#   vaachas-cuda-runtime.tar.gz  - user-facing server package (quickstart target)
#   vaachas-llama-build.tgz      - self-contained bin/ layout for harness/integration use
#
# Portability design: GGML_NATIVE=OFF + GGML_BACKEND_DL=ON + GGML_CPU_ALL_VARIANTS=ON
# keeps every host-side instruction at the x86-64 baseline in the main binary and
# dispatches CPU compute to runtime-selected ISA variants. The previous monolithic
# native build SIGILLed in ggml_cpu_init on AVX2-only hosts (Zen1/2/3 + RTX 30xx).
set -euo pipefail
cd "$(dirname "$0")/.."
# container jobs run as root while the checkout is owned by the runner user;
# without this git refuses to read the repo and the binary embeds "commit unknown"
git config --global --add safe.directory "*" 2>/dev/null || true
# container checkouts have no .git - feed the commit to the version embedding explicitly
CMAKE_COMMIT_FLAGS="-DLLAMA_BUILD_COMMIT=${GITHUB_SHA:0:8}"

ARCHS="${CUDA_ARCHS:-80;86;89;90}"
echo "== configure (archs: $ARCHS, dynamic cpu variants + cuda backend)"
cmake -B build-cuda     -DGGML_CUDA=ON     -DGGML_NATIVE=OFF     -DGGML_BACKEND_DL=ON     -DGGML_CPU_ALL_VARIANTS=ON     -DCMAKE_CUDA_ARCHITECTURES="$ARCHS"     -DCMAKE_BUILD_TYPE=Release $CMAKE_COMMIT_FLAGS
echo "== build"
cmake --build build-cuda -j"$(nproc)" --target llama-server

BIN=build-cuda/bin/llama-server
[ -x "$BIN" ] || { echo "llama-server missing after build"; exit 1; }

SYSLIB=/usr/lib/x86_64-linux-gnu
for lib in libssl.so.3 libcrypto.so.3 libgomp.so.1; do
    [ -f "$SYSLIB/$lib" ] || { echo "system lib missing: $lib - install libssl3/libgomp1"; exit 1; }
done

echo "== fetching pinned CUDA userspace libraries"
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

# populate one self-contained directory with the server, every ggml backend
# library (base, cpu variants, cuda), the CUDA userspace libraries, and the
# system runtime libraries. backend variant libs can land outside bin/
# depending on cmake version, so sweep the build tree for strays.
populate() {
    local dest="$1"
    mkdir -p "$dest"
    cp "$BIN" "$dest/llama-server"
    chmod +x "$dest/llama-server"
    cp -a build-cuda/bin/*.so* "$dest/" 2>/dev/null || true
    while IFS= read -r f; do
        base=$(basename "$f")
        [ -e "$dest/$base" ] || cp -a "$f" "$dest/" 2>/dev/null || true
    done < <(find build-cuda -name "*.so*" -type f -o -name "*.so*" -type l 2>/dev/null | grep -v CMakeFiles)
    for lib in libssl.so.3 libcrypto.so.3 libgomp.so.1; do
        cp "$SYSLIB/$lib" "$dest/"
    done
    copy_one "/tmp/nvlibs/nvidia/cuda_runtime/lib/libcudart.so.12*" "$dest"
    copy_one "/tmp/nvlibs/nvidia/cublas/lib/libcublas.so.12*" "$dest"
    copy_one "/tmp/nvlibs/nvidia/cublas/lib/libcublasLt.so.12*" "$dest"
    copy_one "/tmp/nvlibs/nvidia/nvjitlink/lib/libnvJitLink.so.12*" "$dest"
    copy_one "/tmp/nvlibs/nvidia/nccl/lib/libnccl.so.2*" "$dest"
    # relocate: rewrite every baked build-host RUNPATH to $ORIGIN so the
    # package resolves its bundled libraries when invoked from any cwd.
    command -v patchelf >/dev/null 2>&1 || { echo "error: patchelf not installed - cannot produce relocatable package"; exit 1; }
    for f in "$dest"/llama-server "$dest"/*.so*; do
        if [ -f "$f" ] && [ ! -L "$f" ]; then
            patchelf --set-rpath '$ORIGIN' "$f"
        fi
    done
    # sanity: cuda backend module and at least one cpu variant must be present
    ls "$dest"/libggml-cuda.so* >/dev/null 2>&1 || { echo "libggml-cuda.so missing from package"; exit 1; }
    ls "$dest"/libggml-cpu-*.so* >/dev/null 2>&1 || { echo "cpu variant libs missing from package"; exit 1; }
}

rm -rf dist-out
mkdir -p dist-out

echo "== packaging cuda runtime tarball"
populate dist-out/pkgroot/vaachas-cuda-runtime
cp LICENSE dist-out/pkgroot/vaachas-cuda-runtime/ 2>/dev/null || echo "warn: LICENSE missing"
cp packaging/README-cuda-runtime.txt dist-out/pkgroot/vaachas-cuda-runtime/README.txt
(cd dist-out/pkgroot/vaachas-cuda-runtime && sha256sum * > SHA256SUMS.txt 2>/dev/null || true)
tar czf dist-out/vaachas-cuda-runtime.tar.gz -C dist-out/pkgroot vaachas-cuda-runtime
ls -la dist-out/vaachas-cuda-runtime.tar.gz

echo "== packaging self-contained llama-build"
populate dist-out/pkg2/bin
tar czf dist-out/vaachas-llama-build.tgz -C dist-out/pkg2 bin
ls -la dist-out/vaachas-llama-build.tgz

echo "== dependency audit from foreign cwd without LD_LIBRARY_PATH"
# backend modules are dlopen'ed, so each one must resolve its own NEEDED chain
# through the package rpath; audit every ELF individually, not just the binary.
audit_fail=0
for f in dist-out/pkg2/bin/llama-server dist-out/pkg2/bin/libggml*.so*; do
    [ -f "$f" ] && [ ! -L "$f" ] || continue
    # libcuda.so.1/libnvidia-ml.so.1 are the host driver, intentionally not bundled
    missing=$(cd /tmp && ldd "$f" 2>&1 | grep "not found" | grep -vE 'libcuda\.so|libnvidia-ml' || true)
    if [ -n "$missing" ]; then
        echo "UNRESOLVED in $(basename "$f"):"
        echo "$missing"
        audit_fail=1
    fi
done
[ "$audit_fail" = "0" ] || { echo "dependency audit failed"; exit 1; }
echo "audit done: no unresolved dependencies"
echo "== rpath audit (should all be \$ORIGIN):"
patchelf --print-rpath dist-out/pkg2/bin/llama-server
echo "BUILD-CUDA-ARTIFACTS-OK"
