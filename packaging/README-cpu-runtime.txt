Vaachas runtime - CPU-only server package (Linux x86-64)
=========================================================

Contents: llama-server binary with Vaachas ternary tensor support,
multi-backend CPU kernels (runtime-dispatched: AVX2/AVX-512/AVX-VNNI
variants for Intel and AMD CPUs), OpenSSL and OpenMP runtime libraries.

No GPU required. Expect roughly 5-8 tok/s decode on a modern many-core
desktop/server CPU for the 30B model; see the model card for measured
numbers.

This package is built by public CI from the open kernel source at
https://github.com/VaachasLabs/vaachas-runtime - see the repository for the
build workflow, attestations, and instructions for building from source.

Model weights and quickstart: https://huggingface.co/VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF
