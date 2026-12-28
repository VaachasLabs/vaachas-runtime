# vaachas-runtime (llama.cpp fork)

Inference runtime for Vaachas compressed-format GGUF models, derived from
[llama.cpp](https://github.com/ggml-org/llama.cpp). This fork adds the tensor
types and CPU/CUDA kernels required to run Vaachas format weights; everything
else tracks upstream llama.cpp.

Upstream base: ggml-org/llama.cpp commit `5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098`.

## What this is

- A dequantize-and-compute runtime: it loads Vaachas-format GGUF files and runs
  inference. It does not create, convert, calibrate, or quantize Vaachas
  weights, and the Vaachas tensor types are intentionally absent from the
  quantization tooling.
- Format scope: the runtime implements exactly the tensor types used by the
  released Vaachas model artifacts. No other experimental or historical types
  are present.

## Building

CUDA (Linux x86-64, NVIDIA sm_80+):

```sh
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_CUDA_ARCHITECTURES="80;86;89;90" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server
```

CPU (multi-backend, Linux x86-64):

```sh
cmake -B build -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server
```

macOS (Apple Silicon, Metal):

```sh
cmake -B build -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server
```

## Running

```sh
./build/bin/llama-server -m vaachas-ternary-30b.gguf -ngl 99 -c 16384 -np 1 --port 8080
```

Prebuilt binaries for the current release are distributed through the model
repositories; building from source is only needed for porting or development.

## Speculative decoding

The server supports a unified `--spec` preset: `--spec none` (default),
`--spec ngram` (ngram-cache, zero extra memory), and `--spec dflash`
(experimental DFlash draft-model speculation, needs the companion draft
artifact). Validation status is platform-dependent and deliberately uneven:

- `--spec ngram`: measured ~1.4x realistic single-user speedup on CUDA GPUs.
  Near-neutral on CPU (measured): CPU decode is compute-bound, so verification
  batches cost real compute. Untested on Metal.
- `--spec dflash`: validated on NVIDIA CUDA only (measured 2.3x single-stream
  decode vs dense; output quality validation pending; greedy bitwise stability
  not guaranteed). The quickstart offers it outside CUDA as an alpha-untested
  opt-in with explicit interactive confirmation (or `--allow-untested` for
  scripted use): on Apple Silicon it has never run and may not initialize
  (measured reports welcome as issues); on CPU it is measured slower than
  dense (1.6 vs 2.8 tok/s on a many-core AVX-512 Xeon), so the consent path
  there is for experimenters only.

Speculation is single-user only in the current server; do not enable it for
multi-slot continuous batching. See [docs/speculative.md](docs/speculative.md)
and [docs/DFLASH-OUTPUT-STABILITY-v1.md](docs/DFLASH-OUTPUT-STABILITY-v1.md)
for the measured evidence.

## Reproducible builds and provenance

All release binaries are built by public CI on GitHub Actions from this
repository — never on a private machine. The workflow
(`.github/workflows/release-build.yml`) compiles the CUDA package
(sm_80/86/89/90, Ubuntu 22.04 / CUDA 12.4 container) and the multi-backend CPU
package (Ubuntu 22.04 container, so artifacts run on Ubuntu 22.04 and newer),
packages the release tarballs, and publishes them as build artifacts with
[sigstore build-provenance attestations](https://docs.github.com/en/actions/security-for-github-actions/using-artifact-attestations)
— cryptographic proof that a given binary was produced by the public workflow
from this source tree. You can verify an artifact's attestation with the
GitHub CLI:

```sh
gh attestation verify vaachas-cuda-runtime.tar.gz --repo VaachasLabs/vaachas-runtime
```

The packaging scripts live in `packaging/` and run identically locally, so a
self-built binary follows exactly the same path as the distributed one.

## Contributing

Hardware ports and kernel improvements are welcome. By submitting a patch you
certify the Developer Certificate of Origin (sign off your commits with
`git commit -s`). Please open an issue describing the target hardware and
approach before large implementations.

## License

MIT, same as upstream llama.cpp. Copyright notices for upstream are preserved;
see LICENSE. Vaachas model weights are distributed separately under their own
license and are not part of this repository.
