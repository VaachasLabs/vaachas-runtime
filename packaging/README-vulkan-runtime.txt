Vaachas runtime - Linux x86-64 Vulkan server package
====================================================

Contents: llama-server binary with Vaachas ternary tensor support, a Vulkan
GPU backend, runtime-dispatched CPU backend variants, and all required
userspace libraries bundled beside the binary - including the
hardware-independent Vulkan loader (libvulkan.so.1).

Requirements: Linux x86-64, glibc 2.35 or newer (Ubuntu 22.04+, Debian 12+,
Fedora 36+ or equivalent), and a working Vulkan driver (ICD) for your GPU
installed on the host. The driver is hardware-specific and cannot be bundled:
NVIDIA proprietary drivers, AMDGPU-PRO, or Mesa (RADV/ANV) all provide one.
Most systems with a working GPU driver already have Vulkan support; check
with vulkaninfo or this package's --list-devices.

Quick start:

  tar xzf vaachas-vulkan-runtime.tar.gz
  ./vaachas-vulkan-runtime/llama-server \
      -m /path/to/vaachas-ternary-30b.gguf \
      --alias vaachas-ternary-30b -ngl 99 -c 16384 -np 1 \
      --host 127.0.0.1 --port 8080

Then open http://127.0.0.1:8080 in a browser.

Validation scope - read this before relying on the Vulkan backend:
  NVIDIA: validated on RTX 3090/4090-class hardware. Decode performance is
    about 75% of same-machine CUDA. Operator correctness oracle passes
    70/70 against the reference CPU backend in CI.
  AMD/Intel: correctness-validated against the software (lavapipe) Vulkan
    implementation only. Real RADV/ANV hardware execution is untested;
    treat as experimental.
  Known driver-lifecycle risk: some NVIDIA driver versions intermittently
    hang in process teardown after benchmarking (upstream NVIDIA Vulkan
    async-compile issue class, not a Vaachas numerical defect). If the
    server hangs on exit, the work itself was already done correctly.
  The CPU fallback backends in this package are fully validated and will
  serve any machine, Vulkan-capable or not.

This package is built by public CI from the open kernel source at
https://github.com/VaachasLabs/vaachas-runtime - see the repository for the
build workflow, attestations, and instructions for building from source.

Model weights and quickstart: https://huggingface.co/VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF
