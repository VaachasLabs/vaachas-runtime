Vaachas runtime - Linux arm64 CPU server package
================================================

Contents: llama-server binary with Vaachas ternary tensor support and all
required dynamic libraries bundled beside the binary. CPU-only, with
runtime-dispatched backend variants for the ARM feature landscape.

Requirements: Linux on aarch64 with glibc 2.35 or newer (Ubuntu 22.04+,
Debian 12+, Fedora 36+ or equivalent). No environment setup needed - the
package is self-contained and relocatable: all libraries resolve through
$ORIGIN relative RPATHs, so it can be run by full path from any directory.

Quick start:

  tar xzf vaachas-arm64-cpu-runtime.tar.gz
  ./vaachas-arm64-cpu-runtime/llama-server \
      -m /path/to/vaachas-ternary-30b.gguf \
      --alias vaachas-ternary-30b -c 16384 -np 1 \
      --host 127.0.0.1 --port 8080

Then open http://127.0.0.1:8080 in a browser.

Memory note: the 30B model needs about 13.1 GiB of RAM plus KV cache and
runtime overhead. 16 GB machines are tight; use -c 8192 or smaller there.
CPU decode speed depends strongly on core count and memory bandwidth.

This package is built by public CI from the open kernel source at
https://github.com/VaachasLabs/vaachas-runtime - see the repository for the
build workflow, attestations, and instructions for building from source.
The NEON-optimized decode paths in this build are validated on native
Arm Neoverse CI silicon; see the repository evidence archive for details.

Model weights and quickstart: https://huggingface.co/VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF
