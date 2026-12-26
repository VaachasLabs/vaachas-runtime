Vaachas runtime - NVIDIA CUDA server package (Linux x86-64)
============================================================

Contents: llama-server binary with Vaachas ternary tensor support,
CUDA kernels for sm_80/86/89/90 (plus PTX forward-compatibility),
OpenSSL and OpenMP runtime libraries bundled.

Requirements: NVIDIA GPU (Pascal-era sm_80+/Ampere or newer recommended),
recent NVIDIA driver. CUDA runtime libraries (libcudart, libcublas, libnccl)
are resolved either via the quickstart's automatic pip-based setup or any
system CUDA 12.x installation.

This package is built by public CI from the open kernel source at
https://github.com/VaachasLabs/vaachas-runtime - see the repository for the
build workflow, attestations, and instructions for building from source.

Model weights and quickstart: https://huggingface.co/VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF
