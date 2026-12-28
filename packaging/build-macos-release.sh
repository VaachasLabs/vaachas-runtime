#!/bin/bash
# Build and package the macOS arm64 (Apple silicon, Metal) release artifact.
# Produces dist-out/vaachas-macos-runtime.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

echo "== configure (apple silicon, metal embedded)"
cmake -B build-macos \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_TESTS=OFF
echo "== build"
cmake --build build-macos -j"$(sysctl -n hw.ncpu)" --target llama-server

[ -x build-macos/bin/llama-server ] || { echo "llama-server missing after build"; exit 1; }

rm -rf dist-out
mkdir -p dist-out/pkg/vaachas-macos-runtime
cp -Rp build-macos/bin/*.dylib dist-out/pkg/vaachas-macos-runtime/ 2>/dev/null || true
# backend libs can land outside bin/ depending on cmake version - sweep the tree for any missing
while IFS= read -r f; do
    base=$(basename "$f")
    [ -e "dist-out/pkg/vaachas-macos-runtime/$base" ] || cp -Rp "$f" dist-out/pkg/vaachas-macos-runtime/ 2>/dev/null || true
done < <(find build-macos -name "*.dylib" -type f 2>/dev/null | grep -v CMakeFiles)
cp build-macos/bin/llama-server dist-out/pkg/vaachas-macos-runtime/
chmod +x dist-out/pkg/vaachas-macos-runtime/llama-server
cp LICENSE dist-out/pkg/vaachas-macos-runtime/ 2>/dev/null || echo "warn: LICENSE missing"
cp packaging/README-macos-runtime.txt dist-out/pkg/vaachas-macos-runtime/README.txt

# make the package relocatable: rewrite install names and rpaths so every dylib
# resolves relative to the executable location (@loader_path), letting the
# package run from any directory with no environment setup.
# Non-system dylibs (homebrew openssl etc) must be bundled - the CI runner has
# them installed system-wide, which would otherwise mask a hard dependency that
# breaks the binary on user machines without homebrew.
echo "== install-name inventory before rewrite"
otool -L dist-out/pkg/vaachas-macos-runtime/llama-server | tee dist-out/install-names-before.txt
echo "== bundling non-system dylib dependencies"
for dep in $(otool -L dist-out/pkg/vaachas-macos-runtime/llama-server dist-out/pkg/vaachas-macos-runtime/*.dylib 2>/dev/null | awk '$1 ~ /^\/(opt|usr\/local)\// {print $1}' | sort -u); do
    base=$(basename "$dep")
    if [ -f "$dep" ] && [ ! -e "dist-out/pkg/vaachas-macos-runtime/$base" ]; then
        echo "  bundling $dep"
        cp "$dep" "dist-out/pkg/vaachas-macos-runtime/$base"
    fi
done
# iterate twice: freshly bundled dylibs can themselves reference further non-system deps
for pass in 1 2; do
    for dep in $(otool -L dist-out/pkg/vaachas-macos-runtime/*.dylib 2>/dev/null | awk '$1 ~ /^\/(opt|usr\/local)\// {print $1}' | sort -u); do
        base=$(basename "$dep")
        if [ -f "$dep" ] && [ ! -e "dist-out/pkg/vaachas-macos-runtime/$base" ]; then
            echo "  bundling transitive $dep"
            cp "$dep" "dist-out/pkg/vaachas-macos-runtime/$base"
        fi
    done
done
for f in dist-out/pkg/vaachas-macos-runtime/llama-server dist-out/pkg/vaachas-macos-runtime/*.dylib; do
    [ -f "$f" ] || continue
    # add @loader_path as an rpath if absent
    install_name_tool -add_rpath @loader_path "$f" 2>/dev/null || true
    # rewrite references to sibling dylibs to @rpath form - covers ggml/llama
    # libs, bundled openssl, and any other non-system absolute-path dependency
    for dep in $(otool -L "$f" | awk '$1 ~ /libggml|libllama|libmtmd/ || $1 ~ /^\/(opt|usr\/local)\// {print $1}'); do
        base=$(basename "$dep")
        install_name_tool -change "$dep" "@rpath/$base" "$f" 2>/dev/null || true
    done
    # rewrite the dylib's own install name to @rpath form
    case "$f" in
        *.dylib) install_name_tool -id "@rpath/$(basename "$f")" "$f" 2>/dev/null || true ;;
    esac
done
# post-condition: no absolute non-system dependency may remain anywhere
echo "== residual non-system dependency audit"
residual=$(otool -L dist-out/pkg/vaachas-macos-runtime/llama-server dist-out/pkg/vaachas-macos-runtime/*.dylib 2>/dev/null | awk '$1 ~ /^\/(opt|usr\/local)\// {print $1}' | sort -u)
if [ -n "$residual" ]; then
    echo "error: unbundled non-system dependencies remain:"
    echo "$residual"
    exit 1
fi
echo "  clean - no /opt or /usr/local absolute references"
echo "== install-name inventory after rewrite"
otool -L dist-out/pkg/vaachas-macos-runtime/llama-server | tee dist-out/install-names-after.txt

# self-validation: run the packaged binary from a foreign cwd with no env setup
echo "== packaged artifact self-validation"
cd /tmp
"$ROOT/dist-out/pkg/vaachas-macos-runtime/llama-server" --version 2>&1 | head -3
"$ROOT/dist-out/pkg/vaachas-macos-runtime/llama-server" --list-devices > "$ROOT/dist-out/packaged-scan.log" 2>&1 && echo "PACKAGED-SCAN-RC0" || echo "PACKAGED-SCAN-FAILED rc=$?"
cat "$ROOT/dist-out/packaged-scan.log" | head -8
cd "$ROOT"

# checksum manifest of the package contents
cd dist-out/pkg/vaachas-macos-runtime
shasum -a 256 * > SHA256SUMS.txt 2>/dev/null || true
cd ../../..
tar czf dist-out/vaachas-macos-runtime.tar.gz -C dist-out/pkg vaachas-macos-runtime
echo "== macos runtime tarball:"
ls -la dist-out/vaachas-macos-runtime.tar.gz
echo "BUILD-MACOS-ARTIFACTS-OK"
