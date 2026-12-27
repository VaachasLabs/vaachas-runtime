#!/usr/bin/env python3

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"DFLHIDE1"
VERSION = 1


def read_capture(path):
    data = {}
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path}: bad capture magic")
        header = f.read(32)
        if len(header) != 32:
            raise ValueError(f"{path}: truncated capture header")
        version, n_embd, n_tokens, n_layers, flags, r0, r1, r2 = struct.unpack("<8I", header)
        if version != VERSION:
            raise ValueError(f"{path}: unsupported capture version {version}")
        if r0 or r1 or r2:
            raise ValueError(f"{path}: nonzero reserved header fields")
        if n_embd == 0 or n_tokens == 0 or n_layers == 0:
            raise ValueError(f"{path}: zero-sized capture dimension")
        layers = np.fromfile(f, dtype="<i4", count=n_layers)
        tokens = np.fromfile(f, dtype="<i4", count=n_tokens)
        if len(layers) != n_layers or len(tokens) != n_tokens:
            raise ValueError(f"{path}: truncated layer or token table")
        count = int(n_layers) * int(n_tokens) * int(n_embd)
        values = np.fromfile(f, dtype="<f4", count=count)
        if len(values) != count:
            raise ValueError(f"{path}: truncated hidden-state payload")
        if f.read(1):
            raise ValueError(f"{path}: trailing bytes after hidden-state payload")

    data["path"] = str(path)
    data["n_embd"] = int(n_embd)
    data["n_tokens"] = int(n_tokens)
    data["n_layers"] = int(n_layers)
    data["flags"] = int(flags)
    data["layers"] = layers.astype(np.int32)
    data["tokens"] = tokens.astype(np.int32)
    data["hidden"] = values.reshape((int(n_layers), int(n_tokens), int(n_embd)))
    return data


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "p05": float(np.percentile(values, 5.0)),
        "p50": float(np.percentile(values, 50.0)),
        "p95": float(np.percentile(values, 95.0)),
        "max": float(np.max(values)),
    }


def compare_captures(test, reference):
    if test["n_embd"] != reference["n_embd"]:
        raise ValueError(f"embedding width mismatch: {test['n_embd']} vs {reference['n_embd']}")
    if test["n_tokens"] != reference["n_tokens"]:
        raise ValueError(f"token count mismatch: {test['n_tokens']} vs {reference['n_tokens']}")
    if test["n_layers"] != reference["n_layers"]:
        raise ValueError(f"layer count mismatch: {test['n_layers']} vs {reference['n_layers']}")
    if not np.array_equal(test["layers"], reference["layers"]):
        raise ValueError(f"layer id mismatch: {test['layers'].tolist()} vs {reference['layers'].tolist()}")
    if not np.array_equal(test["tokens"], reference["tokens"]):
        raise ValueError("token ids differ; captures are not positionally comparable")
    if test["flags"] != reference["flags"]:
        raise ValueError(f"tokenization flag mismatch: {test['flags']} vs {reference['flags']}")

    result_layers = []
    for layer_index, layer_id in enumerate(test["layers"].tolist()):
        a = test["hidden"][layer_index].astype(np.float64)
        b = reference["hidden"][layer_index].astype(np.float64)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"layer {layer_id}: non-finite hidden-state value")

        diff = a - b
        dot = np.sum(a*b, axis=1)
        test_norm = np.sqrt(np.sum(a*a, axis=1))
        ref_norm = np.sqrt(np.sum(b*b, axis=1))
        diff_norm = np.sqrt(np.sum(diff*diff, axis=1))
        denom = test_norm*ref_norm
        if np.any(denom == 0.0) or np.any(ref_norm == 0.0):
            raise ValueError(f"layer {layer_id}: zero hidden-state norm")

        cosine = dot/denom
        relative_l2 = diff_norm/ref_norm
        norm_ratio = test_norm/ref_norm

        concat_dot = float(np.sum(a*b))
        concat_test = float(np.sum(a*a))
        concat_ref = float(np.sum(b*b))
        concat_diff = float(np.sum(diff*diff))

        result_layers.append({
            "layer_id": int(layer_id),
            "n_tokens": int(test["n_tokens"]),
            "cosine": stats(cosine),
            "relative_l2": stats(relative_l2),
            "norm_ratio": stats(norm_ratio),
            "concatenated": {
                "cosine": float(concat_dot/np.sqrt(concat_test*concat_ref)),
                "relative_l2": float(np.sqrt(concat_diff/concat_ref)),
            },
            "per_token": {
                "position": list(range(int(test["n_tokens"]))),
                "cosine": [float(x) for x in cosine],
                "relative_l2": [float(x) for x in relative_l2],
                "test_norm": [float(x) for x in test_norm],
                "reference_norm": [float(x) for x in ref_norm],
            },
        })

    return {
        "format_version": 1,
        "n_tokens": int(test["n_tokens"]),
        "n_embd": int(test["n_embd"]),
        "layer_ids": [int(x) for x in test["layers"]],
        "token_ids": [int(x) for x in test["tokens"]],
        "layers": result_layers,
    }


def main():
    parser = argparse.ArgumentParser(description="compare two DFlash hidden-state capture files")
    parser.add_argument("test", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    test = read_capture(args.test)
    reference = read_capture(args.reference)
    result = compare_captures(test, reference)
    result["test_capture"] = str(args.test)
    result["reference_capture"] = str(args.reference)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")

    for layer in result["layers"]:
        print(
            f"layer {layer['layer_id']:2d}: cosine mean {layer['cosine']['mean']:.8f} "
            f"p05 {layer['cosine']['p05']:.8f} min {layer['cosine']['min']:.8f}; "
            f"relative_l2 mean {layer['relative_l2']['mean']:.6f}"
        )


if __name__ == "__main__":
    sys.exit(main())
