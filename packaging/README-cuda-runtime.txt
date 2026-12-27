Vaachas runtime - NVIDIA CUDA server package (Linux x86-64)
============================================================

Contents: llama-server binary with Vaachas ternary tensor support,
CUDA kernels for sm_80/86/89/90, dynamic CPU backend variants
(sse42/avx2/avx512 selected at runtime), all CUDA userspace libraries
(libcudart, libcublas, libcublasLt, libnvJitLink, libnccl), OpenSSL and
OpenMP runtime libraries bundled. No system CUDA installation or pip
bootstrap is required; only the NVIDIA driver must be present on the host.

Requirements: NVIDIA GPU (Ampere sm_80 or newer recommended), recent
NVIDIA driver, x86-64 Linux with glibc 2.35+ (Ubuntu 22.04 or newer).
Host CPU needs only baseline x86-64; faster CPU instruction sets are
detected and used automatically at runtime.

The package is relocatable: extract anywhere and run the server by full
path from any working directory. No LD_LIBRARY_PATH setup is needed.

This package is built by public CI from the open kernel source at
https://github.com/VaachasLabs/vaachas-runtime - see the repository for the
build workflow, attestations, and instructions for building from source.

Model weights and quickstart: https://huggingface.co/VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF
