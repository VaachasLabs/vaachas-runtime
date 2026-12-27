#!/usr/bin/env python3

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from compare_hidden import compare_captures, read_capture, stats

VAACHAS_SHIP_SHA256 = "2f7e000ce786c7af77b57aa87d467def964ab163f0cafc3ba3f49c4751f679c6"
MUSE_BF16_GGUF_SHA256 = "651f3e7ef198452db679b9c8d45f77a04dc74d8a8d60df0a569a4440044deecb"
MUSE_Q8_GGUF_SHA256 = "96a42f913739867535d7d8ee2037ac74f7d2d8d858f08da9afb511af79459af5"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16*1024*1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path, expected_sha256=None):
    path = Path(path)
    record = {
        "path": str(path),
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if expected_sha256:
        record["expected_sha256"] = expected_sha256
        record["expected_match"] = record["sha256"] == expected_sha256
        if not record["expected_match"]:
            raise ValueError(f"{path}: sha256 mismatch: got {record['sha256']}, expected {expected_sha256}")
    return record


def run_probe_batch(binary, model, prompts, capture_dir, prompt_list_path, log_path, layers, ngl, n_ctx, n_batch, n_ubatch, n_threads, reuse_existing):
    capture_dir = Path(capture_dir)
    prompt_list_path = Path(prompt_list_path)
    log_path = Path(log_path)
    capture_dir.mkdir(parents=True, exist_ok=True)
    prompt_list_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(prompt_list_path, "w", encoding="utf-8", newline="\n") as f:
        for prompt in prompts:
            f.write(str(prompt.resolve()) + "\n")

    outputs = {prompt.stem: capture_dir/f"{prompt.stem}.bin" for prompt in prompts}
    cmd = [
        str(binary),
        "-m", str(model),
        "--prompt-list", str(prompt_list_path),
        "--output-dir", str(capture_dir),
        "--layers", layers,
        "-ngl", str(ngl),
        "-c", str(n_ctx),
        "-b", str(n_batch),
        "-ub", str(n_ubatch),
    ]
    if n_threads > 0:
        cmd += ["-t", str(n_threads)]

    if reuse_existing and all(output.exists() for output in outputs.values()):
        for output in outputs.values():
            read_capture(output)
        return cmd, "reused", outputs

    with open(log_path, "wb") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"probe failed with status {proc.returncode}; log: {log_path}")
    for output in outputs.values():
        read_capture(output)
    return cmd, "executed", outputs


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def gpu_info():
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="run the Phase 1 DFlash hidden-state similarity measurement")
    parser.add_argument("--test-binary", type=Path, required=True)
    parser.add_argument("--reference-binary", type=Path, required=True)
    parser.add_argument("--test-model", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, default=Path(__file__).parent/"prompts")
    parser.add_argument("--test-label", default="vaachas-ternary")
    parser.add_argument("--reference-label", default="muse-bf16-reference")
    parser.add_argument("--test-ngl", type=int, default=999)
    parser.add_argument("--reference-ngl", type=int, default=16)
    parser.add_argument("--layers", default="2,14,26,38,50")
    parser.add_argument("--ctx", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--expect-test-sha256")
    parser.add_argument("--expect-reference-sha256")
    parser.add_argument("--expect-test-ship-sha256", action="store_true")
    parser.add_argument("--expect-reference-bf16-sha256", action="store_true")
    parser.add_argument("--expect-reference-q8-sha256", action="store_true")
    args = parser.parse_args()

    for path in [args.test_binary, args.reference_binary, args.test_model, args.reference_model, args.prompt_dir]:
        if not Path(path).exists():
            raise FileNotFoundError(path)

    prompts = sorted(args.prompt_dir.glob("*.txt"))
    if len(prompts) < 5:
        raise ValueError(f"need at least 5 prompt files, found {len(prompts)} in {args.prompt_dir}")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    expected_test_sha256 = args.expect_test_sha256.lower() if args.expect_test_sha256 else None
    if args.expect_test_ship_sha256:
        if expected_test_sha256 and expected_test_sha256 != VAACHAS_SHIP_SHA256:
            raise ValueError("conflicting test model sha256 expectations")
        expected_test_sha256 = VAACHAS_SHIP_SHA256

    expected_reference_sha256 = args.expect_reference_sha256.lower() if args.expect_reference_sha256 else None
    for enabled, expected in [
        (args.expect_reference_bf16_sha256, MUSE_BF16_GGUF_SHA256),
        (args.expect_reference_q8_sha256, MUSE_Q8_GGUF_SHA256),
    ]:
        if enabled:
            if expected_reference_sha256 and expected_reference_sha256 != expected:
                raise ValueError("conflicting reference model sha256 expectations")
            expected_reference_sha256 = expected

    test_model_record = file_record(args.test_model, expected_test_sha256)
    reference_model_record = file_record(args.reference_model, expected_reference_sha256)
    test_binary_record = file_record(args.test_binary)
    reference_binary_record = file_record(args.reference_binary)

    manifest = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "purpose": "Phase 1 hidden-state similarity measurement; no throughput or latency claim",
            "layer_input_ids": [int(x) for x in args.layers.split(",")],
            "one_fresh_context_per_prompt": True,
            "positions": "0..n_prompt-1",
            "add_special": True,
            "parse_special": True,
            "chat_scaffold": "fixed no-tools single-user Muse-Glimmer template rendering; fixed current_date; BOS added by tokenizer",
        },
        "runtime_options": {
            "test_ngl": args.test_ngl,
            "reference_ngl": args.reference_ngl,
            "ctx": args.ctx,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "threads": args.threads,
        },
        "platform": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "gpus": gpu_info(),
        },
        "models": {
            args.test_label: test_model_record,
            args.reference_label: reference_model_record,
        },
        "binaries": {
            args.test_label: test_binary_record,
            args.reference_label: reference_binary_record,
        },
        "prompts": {},
        "captures": {},
        "commands": {},
    }

    test_cmd, test_state, test_captures = run_probe_batch(
        args.test_binary, args.test_model, prompts, out/"captures"/args.test_label,
        out/"prompt-lists"/f"{args.test_label}.txt", out/"logs"/f"{args.test_label}.log",
        args.layers, args.test_ngl, args.ctx, args.batch, args.ubatch, args.threads, args.reuse_existing,
    )
    reference_cmd, reference_state, reference_captures = run_probe_batch(
        args.reference_binary, args.reference_model, prompts, out/"captures"/args.reference_label,
        out/"prompt-lists"/f"{args.reference_label}.txt", out/"logs"/f"{args.reference_label}.log",
        args.layers, args.reference_ngl, args.ctx, args.batch, args.ubatch, args.threads, args.reuse_existing,
    )

    comparisons = {}
    for prompt in prompts:
        stem = prompt.stem
        prompt_record = file_record(prompt)
        prompt_record["bytes_crlf"] = prompt.read_bytes().count(b"\r\n")
        manifest["prompts"][stem] = prompt_record

        test_capture = test_captures[stem]
        reference_capture = reference_captures[stem]

        test_data = read_capture(test_capture)
        reference_data = read_capture(reference_capture)
        comparison = compare_captures(test_data, reference_data)
        comparison["test_capture"] = str(test_capture)
        comparison["reference_capture"] = str(reference_capture)
        comparison_path = out/"comparisons"/f"{stem}.json"
        write_json(comparison_path, comparison)
        comparisons[stem] = comparison

        manifest["commands"][stem] = {
            args.test_label: test_cmd,
            args.reference_label: reference_cmd,
        }
        manifest["captures"][stem] = {
            args.test_label: {
                "path": str(test_capture),
                "state": test_state,
                "sha256": sha256_file(test_capture),
                "size": test_capture.stat().st_size,
            },
            args.reference_label: {
                "path": str(reference_capture),
                "state": reference_state,
                "sha256": sha256_file(reference_capture),
                "size": reference_capture.stat().st_size,
            },
            "comparison_json": str(comparison_path),
        }
        print(f"{stem}: compared {comparison['n_tokens']} tokens")

    aggregate_layers = []
    layer_ids = [int(x) for x in args.layers.split(",")]
    for layer_pos, layer_id in enumerate(layer_ids):
        cosine = []
        relative_l2 = []
        norm_ratio = []
        prompt_summaries = {}
        for stem, comparison in comparisons.items():
            layer = comparison["layers"][layer_pos]
            cosine.extend(layer["per_token"]["cosine"])
            relative_l2.extend(layer["per_token"]["relative_l2"])
            tr = np.asarray(layer["per_token"]["test_norm"], dtype=np.float64)
            rr = np.asarray(layer["per_token"]["reference_norm"], dtype=np.float64)
            norm_ratio.extend((tr/rr).tolist())
            prompt_summaries[stem] = {
                "cosine_mean": layer["cosine"]["mean"],
                "cosine_p05": layer["cosine"]["p05"],
                "cosine_min": layer["cosine"]["min"],
                "relative_l2_mean": layer["relative_l2"]["mean"],
                "n_tokens": comparison["n_tokens"],
            }
        aggregate_layers.append({
            "layer_id": layer_id,
            "cosine": stats(cosine),
            "relative_l2": stats(relative_l2),
            "norm_ratio": stats(norm_ratio),
            "prompts": prompt_summaries,
        })

    summary = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_label": args.test_label,
        "reference_label": args.reference_label,
        "layer_ids": layer_ids,
        "late_layer_ids": [38, 50],
        "aggregate": aggregate_layers,
        "comparison_dir": str(out/"comparisons"),
        "note": "Correctness/count-based hidden-state measurement only. No throughput or latency conclusion may be drawn from this artifact.",
    }
    write_json(out/"hidden-similarity-summary.json", summary)
    write_json(out/"manifest.json", manifest)

    print(f"wrote {out/'hidden-similarity-summary.json'}")
    for layer in aggregate_layers:
        print(
            f"aggregate layer {layer['layer_id']:2d}: cosine mean {layer['cosine']['mean']:.8f} "
            f"p05 {layer['cosine']['p05']:.8f} min {layer['cosine']['min']:.8f}; "
            f"relative_l2 mean {layer['relative_l2']['mean']:.6f}"
        )


if __name__ == "__main__":
    sys.exit(main())
