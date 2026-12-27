#!/usr/bin/env python3
import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
import traceback
import urllib.request

CUDA_REFERENCE_SHA256 = {
    "canonical": "c6992cbced0970b95a566dde119f4548a769f133da22c9b173ba2bc287b413ad",
    "longprompt": "e387091efe8a480ad7236d1db3169af1e1d07990d707e4b7e84c554dac1752f9",
}

PROMPTS = [
    {
        "name": "canonical",
        "prompt": "Write one sentence about CUDA GPUs.",
        "n_predict": 128,
        "temperature": 0,
    },
    {
        "name": "longprompt",
        "prompt": "Write one sentence about CUDA GPUs. Then write one sentence about CPU memory bandwidth. Then write one sentence about ternary quantization.",
        "n_predict": 16,
        "temperature": 0,
    },
]

FIRST_TOKEN_PROMPT = "Write one sentence about CUDA GPUs."


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def command_evidence(cmd, timeout=15):
    if shutil.which(cmd[0]) is None:
        return {"cmd": cmd, "available": False}
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        return {
            "cmd": cmd,
            "available": True,
            "rc": p.returncode,
            "stdout": p.stdout,
            "stderr": p.stderr,
        }
    except Exception as e:
        return {"cmd": cmd, "available": True, "error": type(e).__name__ + ": " + str(e)}


def memory_snapshot(name, pid=None):
    out = {"name": name, "time_unix": time.time()}
    for cmd in (["memory_pressure"], ["vm_stat"]):
        key = cmd[0].replace("-", "_")
        out[key] = command_evidence(cmd)
    if pid is not None:
        out["ps"] = command_evidence(["ps", "-o", "pid,rss,vsz,%mem,comm", "-p", str(pid)])
    return out


def raw_post_completion(port, payload, timeout):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def post_completion(port, spec, timeout=240):
    return json.loads(raw_post_completion(port, {
        "prompt": spec["prompt"],
        "n_predict": spec["n_predict"],
        "temperature": spec["temperature"],
    }, timeout).decode())


def wait_ready(proc, port, timeout=600):
    deadline = time.time() + timeout
    started = deadline - timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return time.time() - started
        except Exception:
            time.sleep(1)
    raise TimeoutError("server did not become ready")


def runtime_artifact_hashes(binary):
    out = {}
    bindir = os.path.dirname(os.path.abspath(binary))
    for name in sorted(os.listdir(bindir)):
        path = os.path.join(bindir, name)
        if not os.path.isfile(path):
            continue
        if name in ("llama-server", "default.metallib") or (name.startswith("libggml") and ".dylib" in name):
            out[name] = sha256_file(path)
    return out


def run_one(args, label, port, ngl, device):
    log_path = os.path.join(args.outdir, f"{label}-server.log")
    cmd = [
        args.binary,
        "-m", args.model,
        "-c", str(args.context),
        "-np", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--alias", "oracle",
        "--no-cache-prompt",
        "-ngl", str(ngl),
    ]
    if device:
        cmd.extend(["--device", device])

    env = os.environ.copy()
    env.update(args.extra_env or {})
    memory_before = memory_snapshot(f"{label}-before-launch")
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    result = {
        "label": label,
        "binary": os.path.abspath(args.binary),
        "binary_sha256": sha256_file(args.binary),
        "runtime_artifact_hashes": runtime_artifact_hashes(args.binary),
        "model": os.path.abspath(args.model),
        "model_sha256": sha256_file(args.model),
        "pid": proc.pid,
        "port": port,
        "cmd": cmd,
        "ngl": ngl,
        "device": device,
        "memory_before_launch": memory_before,
        "probes": {},
    }
    started = time.time()
    try:
        result["ready_seconds"] = wait_ready(proc, port)
        result["memory_after_ready"] = memory_snapshot(f"{label}-after-ready", proc.pid)

        for spec in PROMPTS:
            t0 = time.time()
            response = post_completion(port, spec)
            elapsed = time.time() - t0
            content = response.get("content", "")
            digest = hashlib.sha256(content.encode()).hexdigest()
            probe = {
                "prompt": spec["prompt"],
                "n_predict": spec["n_predict"],
                "temperature": spec["temperature"],
                "content": content,
                "sha256": digest,
                "cuda_reference_sha256": CUDA_REFERENCE_SHA256[spec["name"]],
                "matches_cuda_reference_sha256": digest == CUDA_REFERENCE_SHA256[spec["name"]],
                "timings": response.get("timings"),
                "elapsed": elapsed,
                "response": response,
            }
            result["probes"][spec["name"]] = probe
            with open(os.path.join(args.outdir, f"{label}-{spec['name']}.json"), "w") as f:
                json.dump(probe, f, indent=2)

        t0 = time.time()
        raw = raw_post_completion(port, {
            "prompt": FIRST_TOKEN_PROMPT,
            "n_predict": 1,
            "temperature": 0,
            "n_probs": 1000000,
        }, timeout=600)
        first_path = os.path.join(args.outdir, f"{label}-firsttoken.json.gz")
        with gzip.open(first_path, "wb", compresslevel=6) as f:
            f.write(raw)
        first_response = json.loads(raw.decode())
        entries = first_response["completion_probabilities"][0]["top_logprobs"]
        result["first_token"] = {
            "prompt": FIRST_TOKEN_PROMPT,
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "gzip_path": first_path,
            "gzip_sha256": sha256_file(first_path),
            "elapsed": time.time() - t0,
            "distribution_entries": len(entries),
            "selected_token": first_response["completion_probabilities"][0]["id"],
            "selected_token_logprob": first_response["completion_probabilities"][0]["logprob"],
            "top10": entries[:10],
            "timings": first_response.get("timings"),
        }
        result["memory_after_probes"] = memory_snapshot(f"{label}-after-probes", proc.pid)
        result["elapsed"] = time.time() - started
        return result
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        result["server_rc"] = proc.returncode
        with open(os.path.join(args.outdir, f"{label}-result.json"), "w") as f:
            json.dump(result, f, indent=2)


def logprob_distribution(path):
    with gzip.open(path, "rb") as f:
        obj = json.loads(f.read().decode())
    entries = obj["completion_probabilities"][0]["top_logprobs"]
    return {int(e["id"]): float(e["logprob"]) for e in entries}


def compare_distributions(cpu_path, metal_path):
    a = logprob_distribution(cpu_path)
    b = logprob_distribution(metal_path)
    ids = sorted(set(a) & set(b))
    floor = -100.0

    def probs(d):
        return {i: math.exp(max(d[i], floor)) for i in ids}

    pa = probs(a)
    pb = probs(b)
    sa = sum(pa.values())
    sb = sum(pb.values())
    pa = {i: v / sa for i, v in pa.items()}
    pb = {i: v / sb for i, v in pb.items()}

    kl_a_b = 0.0
    kl_b_a = 0.0
    for i in ids:
        x = pa[i]
        y = pb[i]
        if x > 0.0 and y > 0.0:
            kl_a_b += x * math.log(x / y)
        elif x > 0.0:
            kl_a_b = float("inf")
        if y > 0.0 and x > 0.0:
            kl_b_a += y * math.log(y / x)
        elif y > 0.0:
            kl_b_a = float("inf")

    xa = [max(a[i], floor) for i in ids]
    xb = [max(b[i], floor) for i in ids]
    ma = sum(xa) / len(xa)
    mb = sum(xb) / len(xb)
    ca = [x - ma for x in xa]
    cb = [x - mb for x in xb]
    dot = sum(x * y for x, y in zip(ca, cb))
    na = math.sqrt(sum(x * x for x in ca))
    nb = math.sqrt(sum(x * x for x in cb))
    cosine_centered = dot / (na * nb) if na and nb else None

    raw_dot = sum(x * y for x, y in zip(xa, xb))
    raw_na = math.sqrt(sum(x * x for x in xa))
    raw_nb = math.sqrt(sum(x * x for x in xb))
    cosine_raw = raw_dot / (raw_na * raw_nb) if raw_na and raw_nb else None
    centered_delta = [x - y for x, y in zip(ca, cb)]
    top64_ids = sorted(ids, key=lambda i: a[i], reverse=True)[:64]
    top64_pos = [ids.index(i) for i in top64_ids]
    top64_deltas = [abs(centered_delta[pos]) for pos in top64_pos]

    pa_cos = math.sqrt(sum(x * x for x in pa.values()))
    pb_cos = math.sqrt(sum(x * x for x in pb.values()))
    prob_cosine = sum(pa[i] * pb[i] for i in ids) / (pa_cos * pb_cos) if pa_cos and pb_cos else None

    top_a = sorted(ids, key=lambda i: a[i], reverse=True)[:10]
    top_b = sorted(ids, key=lambda i: b[i], reverse=True)[:10]
    return {
        "cpu_entries": len(a),
        "metal_entries": len(b),
        "intersection_entries": len(ids),
        "same_id_set": set(a) == set(b),
        "kl_cpu_to_metal": kl_a_b,
        "kl_metal_to_cpu": kl_b_a,
        "raw_logprob_cosine": cosine_raw,
        "mean_centered_logprob_cosine": cosine_centered,
        "mean_abs_centered_logprob_delta_all": sum(abs(x) for x in centered_delta) / len(centered_delta) if centered_delta else None,
        "max_abs_centered_logprob_delta_top64_cpu": max(top64_deltas) if top64_deltas else None,
        "probability_cosine": prob_cosine,
        "top10_cpu": [{"id": i, "logprob": a[i]} for i in top_a],
        "top10_metal": [{"id": i, "logprob": b[i]} for i in top_b],
        "top1_same": top_a[0] == top_b[0],
        "top1_margin_cpu": a[top_a[0]] - a[top_a[1]] if len(top_a) > 1 else None,
        "top1_margin_metal": b[top_b[0]] - b[top_b[1]] if len(top_b) > 1 else None,
        "method_note": "server returns full softmax logprobs; mean-centered cosine and deltas are invariant to the per-backend log-normalizer, probabilities are floored at exp(-100) for numerical comparison",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--metal-device", default="MTL0")
    ap.add_argument("--metal-ngl", type=int, default=99)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--cpu-port", type=int, default=18091)
    ap.add_argument("--metal-port", type=int, default=18092)
    ap.add_argument("--skip-cpu", action="store_true")
    args = ap.parse_args()
    args.extra_env = None
    os.makedirs(args.outdir, exist_ok=True)

    results = {}
    errors = {}

    def try_run(label, port, ngl, device):
        try:
            return run_one(args, label, port, ngl, device)
        except Exception as e:
            errors[label] = {
                "error": type(e).__name__ + ": " + str(e),
                "traceback": traceback.format_exc(),
            }
            with open(os.path.join(args.outdir, label + "-error.json"), "w") as f:
                json.dump(errors[label], f, indent=2)
            return None

    metal_result = try_run("metal", args.metal_port, args.metal_ngl, args.metal_device)
    if metal_result is not None:
        results["metal"] = metal_result
    if not args.skip_cpu:
        cpu_result = try_run("cpu", args.cpu_port, 0, "none")
        if cpu_result is not None:
            results["cpu"] = cpu_result

    summary = {"errors": errors, "text_hash_comparison": {}}
    if "metal" in results:
        summary["metal"] = results["metal"]
    if "cpu" in results:
        summary["cpu"] = results["cpu"]
    if "cpu" in results and "metal" in results:
        try:
            summary["first_token_distribution_comparison"] = compare_distributions(
                results["cpu"]["first_token"]["gzip_path"],
                results["metal"]["first_token"]["gzip_path"],
            )
        except Exception as e:
            errors["first_token_comparison"] = {
                "error": type(e).__name__ + ": " + str(e),
                "traceback": traceback.format_exc(),
            }

    gates_ok = "metal" in results and (args.skip_cpu or "cpu" in results)
    if "metal" in results:
        for name in ("canonical", "longprompt"):
            metal_hash = results["metal"]["probes"][name]["sha256"]
            row = {
                "metal_sha256": metal_hash,
                "cuda_reference_sha256": CUDA_REFERENCE_SHA256[name],
                "metal_matches_cuda_reference": metal_hash == CUDA_REFERENCE_SHA256[name],
            }
            if "cpu" in results:
                cpu_hash = results["cpu"]["probes"][name]["sha256"]
                row["cpu_sha256"] = cpu_hash
                row["cpu_metal_byte_identical"] = cpu_hash == metal_hash
                row["cpu_matches_cuda_reference"] = cpu_hash == CUDA_REFERENCE_SHA256[name]
                gates_ok = gates_ok and row["cpu_metal_byte_identical"]
            gates_ok = gates_ok and row["metal_matches_cuda_reference"]
            summary["text_hash_comparison"][name] = row

    if "cpu" in results and "metal" in results and "first_token_distribution_comparison" in summary:
        cmp = summary["first_token_distribution_comparison"]
        logit_ok = (
            cmp["same_id_set"] and
            cmp["top1_same"] and
            cmp["kl_cpu_to_metal"] <= 1e-3 and
            cmp["raw_logprob_cosine"] is not None and
            cmp["raw_logprob_cosine"] >= 0.9995
        )
        summary["first_token_gate_pass"] = logit_ok
        gates_ok = gates_ok and logit_ok

    summary["oracle_gate_pass"] = gates_ok
    with open(os.path.join(args.outdir, "metal-oracle-summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({
        "oracle_gate_pass": gates_ok,
        "text_hash_comparison": summary["text_hash_comparison"],
        "first_token_distribution_comparison": summary.get("first_token_distribution_comparison"),
    }, indent=2))
    return 0 if gates_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
