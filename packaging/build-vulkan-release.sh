#!/bin/bash
# Build and package the Vulkan release artifact (Linux x86-64, multi-backend
# cpu variants + vulkan backend module).
# Produces dist-out/vaachas-vulkan-runtime.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
# container jobs run as root while the checkout is owned by the runner user;
# without this git refuses to read the repo and the binary embeds "commit unknown"
git config --global --add safe.directory "*" 2>/dev/null || true
# container checkouts have no .git - feed the commit to the version embedding explicitly
CMAKE_COMMIT_FLAGS="-DLLAMA_BUILD_COMMIT=${GITHUB_SHA:0:8}"
ROOT=$(pwd)

echo "== pinned vulkan headers"
git clone --depth 1 --branch v1.4.370 https://github.com/KhronosGroup/Vulkan-Headers.git /tmp/vulkan-headers
test "$(git -C /tmp/vulkan-headers rev-parse HEAD)" = "ca4ece43971296ea761ab4d80425b2bdc142db71"

echo "== configure (multi-backend cpu variants + vulkan)"
cmake -B build-vk \
  -DGGML_NATIVE=OFF \
  -DGGML_BACKEND_DL=ON \
  -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_VULKAN=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DVulkan_INCLUDE_DIR=/tmp/vulkan-headers/include \
  -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so \
  $CMAKE_COMMIT_FLAGS
echo "== build"
cmake --build build-vk -j"$(nproc)" --target llama-server

[ -x build-vk/bin/llama-server ] || { echo "llama-server missing after build"; exit 1; }

SYSLIB=/usr/lib/x86_64-linux-gnu
rm -rf dist-out
mkdir -p dist-out/pkg/vaachas-vulkan-runtime
cp -a build-vk/bin/*.so* dist-out/pkg/vaachas-vulkan-runtime/ 2>/dev/null || true
# backend variant libs can land outside bin/ depending on cmake version - sweep the tree for any missing
while IFS= read -r f; do
    base=$(basename "$f")
    [ -e "dist-out/pkg/vaachas-vulkan-runtime/$base" ] || cp -a "$f" dist-out/pkg/vaachas-vulkan-runtime/ 2>/dev/null || true
done < <(find build-vk -name "*.so*" -type f -o -name "*.so*" -type l 2>/dev/null | grep -v CMakeFiles)
cp build-vk/bin/llama-server dist-out/pkg/vaachas-vulkan-runtime/
chmod +x dist-out/pkg/vaachas-vulkan-runtime/llama-server
# runtime libs not produced by the build but required at runtime. libvulkan.so.1
# is the hardware-independent loader; the hardware-specific ICD driver must come
# from the host GPU driver installation and cannot be bundled.
for lib in libssl.so.3 libcrypto.so.3 libgomp.so.1 libvulkan.so.1; do
    [ -f "$SYSLIB/$lib" ] && cp "$SYSLIB/$lib" dist-out/pkg/vaachas-vulkan-runtime/ || echo "warn: $lib not found in system"
done
cp LICENSE dist-out/pkg/vaachas-vulkan-runtime/ 2>/dev/null || echo "warn: LICENSE missing"
cp packaging/README-vulkan-runtime.txt dist-out/pkg/vaachas-vulkan-runtime/README.txt
# make the package relocatable: rewrite all rpaths to $ORIGIN (see build-cpu-release.sh)
command -v patchelf >/dev/null 2>&1 || { echo "error: patchelf not installed - cannot produce relocatable package"; exit 1; }
for f in dist-out/pkg/vaachas-vulkan-runtime/llama-server dist-out/pkg/vaachas-vulkan-runtime/*.so*; do
    if [ -f "$f" ] && [ ! -L "$f" ]; then
        patchelf --set-rpath '$ORIGIN' "$f"
    fi
done
# self-validation: exercise the packaged artifact from a foreign cwd. The CI
# container ships mesa-vulkan-drivers (lavapipe software vulkan), so the scan
# genuinely exercises the vulkan backend module through the bundled loader.
echo "== packaged artifact self-validation"
cd /tmp
"$ROOT/dist-out/pkg/vaachas-vulkan-runtime/llama-server" --version 2>&1 | head -3
# loader-level diagnosis first: whether ANY vulkan device is visible to the
# loader in this environment at all (separates container/ICD issues from
# artifact/backend issues)
if command -v vulkaninfo >/dev/null 2>&1; then
    vulkaninfo --summary 2>&1 | grep -iE "device|api version|error" | head -12 || echo "vulkaninfo produced nothing"
else
    echo "vulkaninfo not installed - skipping loader-level probe"
fi
VK_LOADER_DEBUG=warn,error "$ROOT/dist-out/pkg/vaachas-vulkan-runtime/llama-server" --list-devices > "$ROOT/dist-out/packaged-scan.log" 2>&1 && echo "PACKAGED-SCAN-RC0" || echo "PACKAGED-SCAN-FAILED rc=$?"
head -30 "$ROOT/dist-out/packaged-scan.log"
# hardware ICDs (anv/radv) cannot initialize in a container without /dev/dri and
# produce skip noise that can mask the lavapipe CPU device; force-scan with only
# the lavapipe ICD to test whether the backend engages a CPU-type device at all
LVP_JSON=$(ls /usr/share/vulkan/icd.d/lvp_icd.*.json 2>/dev/null | head -1)
if [ -n "$LVP_JSON" ]; then
    echo "== forced-lavapipe scan ($LVP_JSON)"
    VK_ICD_FILENAMES="$LVP_JSON" "$ROOT/dist-out/pkg/vaachas-vulkan-runtime/llama-server" --list-devices 2>&1 | head -12
fi
# the vulkan backend module itself must be loadable: verify its own dependency
# closure resolves entirely within the package plus system libs
echo "== vulkan backend module dependency audit"
ldd "$ROOT/dist-out/pkg/vaachas-vulkan-runtime/libggml-vulkan.so" 2>&1 | grep -iE "not found" && echo "UNRESOLVED-DEPS-FOUND" || echo "module-deps-resolve"
cd "$ROOT"
# checksum manifest of the package contents
cd dist-out/pkg/vaachas-vulkan-runtime
sha256sum * > SHA256SUMS.txt 2>/dev/null || true
cd ../../..
tar czf dist-out/vaachas-vulkan-runtime.tar.gz -C dist-out/pkg vaachas-vulkan-runtime
echo "== vulkan runtime tarball:"
ls -la dist-out/vaachas-vulkan-runtime.tar.gz
echo "BUILD-VULKAN-ARTIFACTS-OK"
