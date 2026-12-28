#!/usr/bin/env python3
"""Validate a llama-server completion probe against the x86-validated reference.

The synthetic Muse-Glimmer v2 model is power-of-two exact by construction, so the
deterministic probe <t002><t003><t004> n_predict=8 temperature=0 must reproduce
identical content bytes on every correctly-implemented backend. Any divergence is
a real numerics defect signal, not noise.

Usage: python3 scripts/vaachas-probe-check.py probe.json [expected_sha256]
Exit 0 on match, 1 on mismatch/parse failure.
"""
import hashlib
import json
import sys

X86_REFERENCE = "9354fa47c785f0a052d8e937c8c88950a1085c0004f6d4f935765b7948a6e1de"


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "probe.json"
    expected = sys.argv[2] if len(sys.argv) > 2 else X86_REFERENCE
    try:
        d = json.load(open(path))
    except Exception as e:
        print(f"parse error reading {path}: {e}")
        return 1
    content = d.get("content", "")
    h = hashlib.sha256(content.encode()).hexdigest() if content else "EMPTY"
    print("content:", repr(content))
    print("content sha256:", h)
    print("tokens:", d.get("timings", {}).get("predicted_n"))
    if h != expected:
        print(f"MISMATCH vs reference {expected[:16]}... - cross-platform numerics defect signal")
        return 1
    print("PROBE-MATCH: byte-identical to the x86 scalar/SIMD-validated reference")
    return 0


if __name__ == "__main__":
    sys.exit(main())
