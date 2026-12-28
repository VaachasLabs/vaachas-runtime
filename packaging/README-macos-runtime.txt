Vaachas runtime - Apple silicon (macOS arm64, Metal) server package
===================================================================

Contents: llama-server binary with Vaachas ternary tensor support,
Metal GPU acceleration (embedded metallib), and all required dynamic
libraries bundled beside the binary.

Requirements: Apple silicon Mac (M1 or newer) with a current macOS.
No Xcode, no CUDA, no environment setup needed - the package is
self-contained and relocatable: all libraries resolve through
@loader_path relative to the binary, so it can be run by full path
from any directory.

Quick start:

  tar xzf vaachas-macos-runtime.tar.gz
  ./vaachas-macos-runtime/llama-server \
      -m /path/to/vaachas-ternary-30b.gguf \
      --alias vaachas-ternary-30b -ngl 99 -c 16384 -np 1 \
      --host 127.0.0.1 --port 8080

Then open http://127.0.0.1:8080 in a browser.

Memory note: the 30B model needs about 13.1 GiB of unified memory plus
KV cache and runtime overhead. 16 GB Macs are tight but workable with
small contexts; 24 GB or more is comfortable. Use -c 8192 or smaller
on 16 GB machines and close other large applications.

macOS may block the unsigned binary on first run depending on your
security settings: if Gatekeeper refuses, allow it once in
System Settings -> Privacy & Security, or remove the quarantine
attribute after verifying SHA256SUMS.txt:  xattr -dr com.apple.quarantine vaachas-macos-runtime

This package is built by public CI from the open kernel source at
https://github.com/VaachasLabs/vaachas-runtime - see the repository for the
build workflow, attestations, and instructions for building from source.

Model weights and quickstart: https://huggingface.co/VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF
