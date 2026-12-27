#!/usr/bin/env python3
import argparse
import base64
import hashlib
import json
import os
import subprocess
import time
import urllib.request

from vaachas_metal_text_oracle import command_evidence, memory_snapshot, runtime_artifact_hashes, sha256_file, wait_ready

CUDA_REFERENCE = {
    "ocr": {
        "content_sha256": "4e7318ca072049d0ebad3b5c423dcd056d41d495d217f2bf36bf33d808545865",
        "reasoning_sha256": "e76353c184965a9428a32080aefed155994cac8d12c4a39e450a91c41c586bc4",
        "combined_sha256": "50dac6df07e8cce63db573b7e88a64497920c168c05eef93d2ee9e9b55fef022",
    },
    "count": {
        "content_sha256": "7902699be42c8a8e46fbbb4501726517e86b22c56a189f7625a6da49081b2451",
        "reasoning_sha256": "58db9155719417a404bac80d8388e634fb8816f3204287a16ac713ba56cb2efb",
        "combined_sha256": "9bc295b82d49fc713582de14497ac2154f493f810a35f4cb1ef33391ae2eaefe",
    },
}

PROBES = [
    {
        "name": "ocr",
        "image": "ocr_test.png",
        "question": "Read the text in this image exactly. Reply with just the text.",
        "expected": "The quick brown fox 42",
        "mode": "substring",
    },
    {
        "name": "count",
        "image": "count_test.png",
        "question": "How many red circles are in this image? Reply with just the number.",
        "expected": "7",
        "mode": "exact_trim",
    },
]


def post_chat(port, image_path, spec):
    image_bytes = open(image_path, "rb").read()
    image_b64 = base64.b64encode(image_bytes).decode()
    body = json.dumps({
        "model": "oracle",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_b64}},
            {"type": "text", "text": spec["question"]},
        ]}],
        "temperature": 0,
        "max_tokens": 640,
        "reasoning_effort": "low",
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=480) as r:
        return json.loads(r.read().decode())


def answer_parts(message):
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, sort_keys=True)
    if not isinstance(reasoning, str):
        reasoning = json.dumps(reasoning, sort_keys=True)
    return content, reasoning


def semantic_ok(spec, content, reasoning):
    text = content.strip() if content.strip() else reasoning.strip()
    if spec["mode"] == "exact_trim":
        return text == spec["expected"]
    return spec["expected"] in text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--device", default="MTL0")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--no-mmproj-offload", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    log_path = os.path.join(args.outdir, "metal-vision-server.log")
    cmd = [
        args.binary,
        "-m", args.model,
        "--mmproj", args.mmproj,
        "--device", args.device,
        "-ngl", str(args.ngl),
        "-c", str(args.context),
        "-np", "1",
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--alias", "oracle",
        "--no-cache-prompt",
    ]
    if args.no_mmproj_offload:
        cmd.append("--no-mmproj-offload")

    memory_before = memory_snapshot("vision-before-launch")
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    result = {
        "binary": os.path.abspath(args.binary),
        "binary_sha256": sha256_file(args.binary),
        "runtime_artifact_hashes": runtime_artifact_hashes(args.binary),
        "model_sha256": sha256_file(args.model),
        "mmproj_sha256": sha256_file(args.mmproj),
        "pid": proc.pid,
        "port": args.port,
        "cmd": cmd,
        "no_mmproj_offload": args.no_mmproj_offload,
        "memory_before_launch": memory_before,
        "probes": {},
    }
    all_ok = True
    try:
        result["ready_seconds"] = wait_ready(proc, args.port)
        result["memory_after_ready"] = memory_snapshot("vision-after-ready", proc.pid)
        for spec in PROBES:
            image_path = os.path.join(args.images, spec["image"])
            t0 = time.time()
            response = post_chat(args.port, image_path, spec)
            elapsed = time.time() - t0
            message = response["choices"][0]["message"]
            content, reasoning = answer_parts(message)
            ok = semantic_ok(spec, content, reasoning)
            all_ok = all_ok and ok
            content_hash = hashlib.sha256(content.encode()).hexdigest()
            reasoning_hash = hashlib.sha256(reasoning.encode()).hexdigest()
            combined_hash = hashlib.sha256((content + "\n<reasoning>\n" + reasoning).encode()).hexdigest()
            probe = {
                "image": spec["image"],
                "image_sha256": sha256_file(image_path),
                "question": spec["question"],
                "expected": spec["expected"],
                "content": content,
                "reasoning_content": reasoning,
                "content_sha256": content_hash,
                "reasoning_sha256": reasoning_hash,
                "combined_sha256": combined_hash,
                "cuda_reference": CUDA_REFERENCE[spec["name"]],
                "matches_cuda_content_sha256": content_hash == CUDA_REFERENCE[spec["name"]]["content_sha256"],
                "matches_cuda_reasoning_sha256": reasoning_hash == CUDA_REFERENCE[spec["name"]]["reasoning_sha256"],
                "matches_cuda_combined_sha256": combined_hash == CUDA_REFERENCE[spec["name"]]["combined_sha256"],
                "semantic_ok": ok,
                "elapsed": elapsed,
                "response": response,
            }
            result["probes"][spec["name"]] = probe
            with open(os.path.join(args.outdir, f"vision-{spec['name']}.json"), "w") as f:
                json.dump(probe, f, indent=2)
        result["memory_after_probes"] = memory_snapshot("vision-after-probes", proc.pid)
        result["vision_semantic_gate_pass"] = all_ok
        return result, all_ok
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        result["server_rc"] = proc.returncode
        with open(os.path.join(args.outdir, "metal-vision-summary.json"), "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    summary, ok = main()
    print(json.dumps({
        "vision_semantic_gate_pass": ok,
        "probes": {
            name: {
                "semantic_ok": probe["semantic_ok"],
                "content_sha256": probe["content_sha256"],
                "matches_cuda_content_sha256": probe["matches_cuda_content_sha256"],
            }
            for name, probe in summary["probes"].items()
        },
    }, indent=2))
    raise SystemExit(0 if ok else 1)
