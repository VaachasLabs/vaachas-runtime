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
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80;86;89" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server
```

CPU (multi-backend, Linux x86-64):

```sh
cmake -B build -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server
```

## Running

```sh
./build/bin/llama-server -m vaachas-ternary-30b.gguf -ngl 99 -c 16384 -np 1 --port 8080
```

Prebuilt binaries for the current release are distributed through the model
repositories; building from source is only needed for porting or development.

## Contributing

Hardware ports and kernel improvements are welcome. By submitting a patch you
certify the Developer Certificate of Origin (sign off your commits with
`git commit -s`). Please open an issue describing the target hardware and
approach before large implementations.

## License

MIT, same as upstream llama.cpp. Copyright notices for upstream are preserved;
see LICENSE. Vaachas model weights are distributed separately under their own
license and are not part of this repository.
