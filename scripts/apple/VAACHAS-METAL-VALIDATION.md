# Vaachas physical Apple silicon Metal validation

This is the friend-validation bundle for Phase 2. It is intentionally source-based and evidence-first: the friend builds the exact public commit locally, runs the probes, and returns the complete evidence directory.

## Required machine and tools

- Physical Apple silicon Mac. 24 GB or more unified memory is preferred. 16 GB text-only results are still useful evidence, but must be labeled by exact RAM size.
- macOS command line tools: `xcode-select --install`
- CMake 4.x or a recent CMake 3.x: `brew install cmake git`
- Python 3 (the scripts use only the standard library)
- Enough free disk for the repository/build plus the 12.2 GiB text GGUF and 3.6 GiB mmproj

No secrets or tokens are needed. Do not put the model files inside the repository.

## Inputs

Use the exact production artifacts:

- text GGUF sha256 `2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6`
- mmproj sha256 `44a077021f6f10132d6b3d1d5d2da60474b7177c74ee21c7a6fcfa5856abd790`

The script refuses mismatched files by default so accidental wrong-model evidence is not mixed into the support matrix.

## Run

```sh
git clone https://github.com/VaachasLabs/vaachas-runtime.git
cd vaachas-runtime
git checkout cross-arch

scripts/apple/vaachas-validate-metal.sh \
  --model /path/to/vaachas-ternary-30b.gguf \
  --mmproj /path/to/vaachas-ternary-30b-mmproj.gguf \
  --out "$HOME/vaachas-metal-evidence"
```

If the exact device name is not `MTL0`, pass `--device NAME`. The script prints progress and always tries to preserve partial evidence rather than hiding failures.

Useful reduced runs:

```sh
scripts/apple/vaachas-validate-metal.sh --model /path/to/model.gguf --operators-only
scripts/apple/vaachas-validate-metal.sh --model /path/to/model.gguf --skip-vision --skip-bench
```

For bandwidth-ceiling context, set the exact memory bandwidth if known:

```sh
VAACHAS_BANDWIDTH_GBPS=273 scripts/apple/vaachas-validate-metal.sh ...
```

Do not guess this number. Use the manufacturer decimal GB/s figure; the script converts it to GiB/s before calculating the theoretical streaming ceiling. Leaving it unset is acceptable.

## What it measures

1. Host and Metal inventory: chip, RAM, macOS, Xcode/CMake, memory pressure, Metal device family support, git commit.
2. Build evidence and binary hashes.
3. Filtered `test-backend-ops` execution for all five Vaachas v2 formats: `MUL_MAT`, `GET_ROWS`, `CPY`, tied embedding/output, and production-width FWHT.
4. Text oracle: canonical and long deterministic greedy prompts on CPU and Metal, first-token full-logit distributions, CPU/Metal KL and cosine comparison, memory-pressure snapshots.
5. Vision oracle: two deterministic synthetic image probes through the production mmproj, semantic pass/fail plus exact output hashes, memory-pressure snapshots. If the default mmproj-offload probe fails, the script automatically reruns it once with `--no-mmproj-offload` so M1/BF16 fallback behavior is recorded instead of inferred.
6. `llama-bench` decode/prefill numbers at `-ngl 99`, plus maximum resident memory from `/usr/bin/time -l` and memory-pressure snapshots.
7. `SHA256SUMS.txt` over the evidence directory.

## Return the evidence

Compress and return the whole output directory, including partial failures:

```sh
cd "$HOME"
tar -czf vaachas-metal-evidence.tar.gz vaachas-metal-evidence
shasum -a 256 vaachas-metal-evidence.tar.gz
```

Do not edit or trim logs. A failed probe is useful evidence. In particular, vision offload failure on hardware without Metal bfloat support is a required finding, not something to hide.

## Labeling rule

The result is physical Apple silicon evidence only for the exact machine, RAM size, macOS version, driver, commit, and binaries in `environment.txt`/`binary-hashes.txt`. It must not be generalized to all Apple silicon, all Macs, or all memory sizes.
