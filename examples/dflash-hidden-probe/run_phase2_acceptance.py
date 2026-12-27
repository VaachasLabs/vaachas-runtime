#!/usr/bin/env python3

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WARMUP_PROMPT = "Write a Python function that returns the n-th Fibonacci number using memoization.\n\n```python\n"

METRIC_RE = {
    "draft_tokens": re.compile(r"^llamacpp:spec_decode_num_draft_tokens_total\s+(\S+)$", re.MULTILINE),
    "accepted_tokens": re.compile(r"^llamacpp:spec_decode_num_accepted_tokens_total\s+(\S+)$", re.MULTILINE),
    "verification_steps": re.compile(r"^llamacpp:spec_decode_num_drafts_total\s+(\S+)$", re.MULTILINE),
}
PER_POS_RE = re.compile(r"^llamacpp:spec_decode_num_accepted_tokens_per_pos_total\{position=\"(\d+)\"\}\s+(\S+)$", re.MULTILINE)


SHA256_CACHE = {}


def sha256_file(path):
    key = str(Path(path).resolve())
    if key not in SHA256_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024*1024), b""):
                h.update(chunk)
        SHA256_CACHE[key] = h.hexdigest()
    return SHA256_CACHE[key]


def http_json(url, payload=None, timeout=30):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as res:
        body = res.read()
        return res.status, json.loads(body.decode("utf-8"))


def http_text(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as res:
        return res.status, res.read().decode("utf-8")


def wait_for_server(proc, base_url, timeout_seconds):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited during startup with code {proc.returncode}")
        try:
            status, _ = http_text(base_url + "/health", timeout=5)
            if status == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server did not become healthy within {timeout_seconds} seconds")


def parse_metrics(text):
    result = {}
    for key, pattern in METRIC_RE.items():
        match = pattern.search(text)
        result[key] = int(float(match.group(1))) if match else 0
    per_pos = {}
    for match in PER_POS_RE.finditer(text):
        per_pos[int(match.group(1))] = int(float(match.group(2)))
    result["accepted_per_pos"] = per_pos
    return result


def get_metrics(base_url):
    status, text = http_text(base_url + "/metrics", timeout=30)
    if status != 200:
        raise RuntimeError(f"/metrics returned HTTP {status}")
    return parse_metrics(text)


def diff_metrics(after, before):
    result = {}
    for key in ("draft_tokens", "accepted_tokens", "verification_steps"):
        result[key] = after[key] - before[key]
    positions = sorted(set(after["accepted_per_pos"]) | set(before["accepted_per_pos"]))
    result["accepted_per_pos"] = {
        str(pos): after["accepted_per_pos"].get(pos, 0) - before["accepted_per_pos"].get(pos, 0)
        for pos in positions
    }
    return result


def metric_rates(metrics):
    drafted = metrics["draft_tokens"]
    accepted = metrics["accepted_tokens"]
    steps = metrics["verification_steps"]
    return {
        "accept_rate": accepted/drafted if drafted else None,
        "accept_len": 1.0 + accepted/steps if steps else None,
    }


def query_memory(pid):
    result = {}
    try:
        gpu = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
        ], text=True).strip()
        used, total = [int(x.strip()) for x in gpu.splitlines()[0].split(",")]
        result["gpu_used_mib"] = used
        result["gpu_total_mib"] = total
    except Exception as exc:
        result["gpu_error"] = str(exc)
    try:
        apps = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
        ], text=True).strip()
        process_mib = 0
        rows = []
        for line in apps.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                rows.append({"pid": int(parts[0]), "used_mib": int(parts[1])})
                if int(parts[0]) == pid:
                    process_mib += int(parts[1])
        result["server_process_used_mib"] = process_mib
        result["compute_apps"] = rows
    except Exception as exc:
        result["process_error"] = str(exc)
    return result


def completion_request(prompt, n_predict):
    return {
        "prompt": prompt,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "n_predict": n_predict,
        "cache_prompt": False,
        "return_tokens": True,
        "add_special": True,
        "parse_special": True,
    }


def post_completion(base_url, prompt, n_predict, timeout_seconds):
    payload = completion_request(prompt, n_predict)
    try:
        status, body = http_json(base_url + "/completion", payload, timeout=timeout_seconds)
        return {"http_status": status, "body": body}
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""
        return {"http_status": exc.code, "error": body}
    except Exception as exc:
        return {"http_status": None, "error": str(exc)}


def output_sanity(body):
    tokens = body.get("tokens") or []
    content = body.get("content") or ""
    zero_count = sum(1 for token in tokens if token == 0)
    replacement_count = content.count("\ufffd")
    max_run = 0
    run = 0
    previous = None
    for token in tokens:
        if token == previous:
            run += 1
        else:
            run = 1
            previous = token
        max_run = max(max_run, run)
    return {
        "token_zero_count": zero_count,
        "replacement_char_count": replacement_count,
        "max_identical_token_run": max_run,
        "suspect": zero_count > 0 or replacement_count > 0 or max_run >= 24,
    }


def load_prompts(prompt_dir, selected):
    prompts = []
    for name in selected:
        path = prompt_dir/(name + ".txt")
        data = path.read_bytes()
        if b"\r" in data:
            raise ValueError(f"{path}: prompt contains CR bytes")
        prompts.append({
            "name": name,
            "path": str(path),
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "text": data.decode("utf-8"),
        })
    return prompts


def build_server_cmd(args, binary, target_model, target_ngl, draft_model, port):
    cmd = [
        str(binary),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--offline",
        "--no-ui",
        "--metrics",
        "--parallel", "1",
        "--ctx-size", str(args.ctx),
        "--batch-size", str(args.batch),
        "--ubatch-size", str(args.ubatch),
        "--threads", str(args.threads),
        "--temp", "0.0",
        "--seed", "42",
        "--cache-ram", "0",
        "-fa", args.flash_attention,
        "--model", str(target_model),
        "--n-gpu-layers", str(target_ngl),
    ]
    if draft_model:
        cmd.extend([
            "--model-draft", str(draft_model),
            "--spec-type", "draft-dflash2",
            "--spec-draft-n-max", str(args.spec_draft_n_max),
            "--spec-draft-n-ubatch", str(args.spec_draft_n_ubatch),
            "--spec-draft-p-min", str(args.spec_draft_p_min),
            "--spec-draft-ngl", str(args.draft_ngl),
            "--spec-draft-sampling", "greedy",
            "--spec-draft-backend-sampling",
        ])
    return cmd


def terminate_server(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def run_arm(args, arm, prompts, output_dir):
    arm_dir = output_dir/"arms"/arm["name"]
    arm_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir/"logs"/(arm["name"] + "-server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    binary = Path(args.test_server_binary) if arm["tree"] == "test" else Path(args.reference_server_binary)
    cmd = build_server_cmd(args, binary, arm["target_model"], arm["target_ngl"], arm.get("draft_model"), args.base_port + arm["port_offset"])

    result = {
        "name": arm["name"],
        "purpose": arm["purpose"],
        "tree": arm["tree"],
        "server_binary": str(binary),
        "server_binary_sha256": sha256_file(binary),
        "target_model": str(arm["target_model"]),
        "target_model_sha256": sha256_file(arm["target_model"]),
        "draft_model": str(arm["draft_model"]) if arm.get("draft_model") else None,
        "draft_model_sha256": sha256_file(arm["draft_model"]) if arm.get("draft_model") else None,
        "command": cmd,
        "status": "running",
    }

    result["memory_pre_launch"] = query_memory(-1)

    with open(log_path, "w", encoding="utf-8", newline="\n") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        result["server_pid"] = proc.pid
        base_url = f"http://127.0.0.1:{args.base_port + arm['port_offset']}"
        try:
            wait_for_server(proc, base_url, args.startup_timeout)
            result["memory_post_load"] = query_memory(proc.pid)

            warmup_prompt = prompts[0]["text"] if prompts else WARMUP_PROMPT
            warmup = post_completion(base_url, warmup_prompt, args.warmup_predict, args.request_timeout)
            warmup.pop("body", None)
            warmup["prompt_name"] = prompts[0]["name"] if prompts else "short-fixed"
            result["warmup"] = warmup
            if warmup.get("http_status") != 200:
                raise RuntimeError(f"warmup completion failed: {warmup}")

            result["memory_post_warmup"] = query_memory(proc.pid)
            baseline = get_metrics(base_url)
            result["metrics_baseline_after_warmup"] = baseline

            if arm["measure_prompts"]:
                prompt_results = []
                totals = {"draft_tokens": 0, "accepted_tokens": 0, "verification_steps": 0}
                totals_per_pos = {}
                for prompt in prompts:
                    before = get_metrics(base_url)
                    response = post_completion(base_url, prompt["text"], args.n_predict, args.request_timeout)
                    after = get_metrics(base_url)
                    diff = diff_metrics(after, before)
                    for key in totals:
                        totals[key] += diff[key]
                    for pos, value in diff["accepted_per_pos"].items():
                        totals_per_pos[pos] = totals_per_pos.get(pos, 0) + value
                    entry = {
                        "prompt_name": prompt["name"],
                        "prompt_sha256": prompt["sha256"],
                        "prompt_bytes": prompt["bytes"],
                        "metrics": diff,
                        "rates": metric_rates(diff),
                        "http_status": response.get("http_status"),
                    }
                    if "error" in response:
                        entry["error"] = response["error"]
                    body = response.get("body")
                    if body is not None:
                        timings = body.get("timings") or {}
                        if arm.get("draft_model"):
                            entry["accounting_check"] = {
                                "response_draft_n": timings.get("draft_n"),
                                "response_draft_n_accepted": timings.get("draft_n_accepted"),
                                "metrics_draft_tokens": diff["draft_tokens"],
                                "metrics_accepted_tokens": diff["accepted_tokens"],
                            }
                            if timings.get("draft_n") != diff["draft_tokens"] or timings.get("draft_n_accepted") != diff["accepted_tokens"]:
                                entry["accounting_mismatch"] = True
                        entry["output_sanity"] = output_sanity(body)
                        entry["response"] = body
                    if response.get("http_status") != 200:
                        entry["failed"] = True
                    prompt_results.append(entry)

                combined = dict(totals)
                combined["accepted_per_pos"] = totals_per_pos
                result["prompts"] = prompt_results
                result["totals"] = combined
                result["rates"] = metric_rates(combined)
                result["failed_requests"] = sum(1 for x in prompt_results if x.get("failed"))
                result["accounting_mismatches"] = sum(1 for x in prompt_results if x.get("accounting_mismatch"))
                result["output_sanity_suspects"] = sum(1 for x in prompt_results if (x.get("output_sanity") or {}).get("suspect"))
                if result["output_sanity_suspects"]:
                    raise RuntimeError(f"{result['output_sanity_suspects']} responses had degenerate-output sanity flags")
                if result["failed_requests"]:
                    raise RuntimeError(f"{result['failed_requests']} measured requests failed")
                if arm.get("draft_model"):
                    if result["accounting_mismatches"]:
                        raise RuntimeError(f"{result['accounting_mismatches']} responses had draft accounting mismatches")
                    if totals["draft_tokens"] <= 0 or totals["verification_steps"] <= 0:
                        raise RuntimeError("no speculative draft tokens or verification steps were counted")

            result["memory_final"] = query_memory(proc.pid)
            result["metrics_final"] = get_metrics(base_url)
            result["status"] = "ok"
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = str(exc)
            try:
                if log_path.exists():
                    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    result["server_log_tail"] = lines[-80:]
            except Exception:
                pass
        finally:
            terminate_server(proc)

    with open(arm_dir/"result.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return result


def arm_definitions(args):
    test_target = Path(args.test_model)
    ref_target = Path(args.reference_model)
    bf16_draft = Path(args.draft_bf16_model)
    q8_draft = Path(args.draft_q8_model)
    return [
        {
            "name": "reference-bf16-target-bf16-draft",
            "purpose": "exact BF16 target and BF16-lineage draft reference",
            "tree": "reference",
            "target_model": ref_target,
            "target_ngl": args.reference_ngl,
            "draft_model": bf16_draft,
            "measure_prompts": True,
            "port_offset": 0,
        },
        {
            "name": "reference-bf16-target-q8-draft",
            "purpose": "BF16 target with Q8 draft quantization control",
            "tree": "reference",
            "target_model": ref_target,
            "target_ngl": args.reference_ngl,
            "draft_model": q8_draft,
            "measure_prompts": True,
            "port_offset": 1,
        },
        {
            "name": "vaachas-target-bf16-draft",
            "purpose": "Vaachas target with BF16-lineage draft numerics control",
            "tree": "test",
            "target_model": test_target,
            "target_ngl": args.test_ngl,
            "draft_model": bf16_draft,
            "measure_prompts": True,
            "port_offset": 2,
        },
        {
            "name": "vaachas-target-q8-draft",
            "purpose": "Vaachas target with practical Q8 draft",
            "tree": "test",
            "target_model": test_target,
            "target_ngl": args.test_ngl,
            "draft_model": q8_draft,
            "measure_prompts": True,
            "port_offset": 3,
        },
        {
            "name": "vaachas-target-only-memory",
            "purpose": "target-only memory and greedy-output baseline",
            "tree": "test",
            "target_model": test_target,
            "target_ngl": args.test_ngl,
            "draft_model": None,
            "measure_prompts": True,
            "port_offset": 4,
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="measure DFlash2 acceptance counters for Vaachas and BF16 reference targets")
    parser.add_argument("--test-server-binary", type=Path, required=True)
    parser.add_argument("--reference-server-binary", type=Path, required=True)
    parser.add_argument("--test-model", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--draft-bf16-model", type=Path, required=True)
    parser.add_argument("--draft-q8-model", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompts", default="coding,reasoning,multilingual,prose,tool-call")
    parser.add_argument("--arms", default="all", help="comma-separated exact arm names, or all")
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--warmup-predict", type=int, default=16)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--test-ngl", type=int, default=999)
    parser.add_argument("--reference-ngl", type=int, default=0)
    parser.add_argument("--draft-ngl", type=int, default=999)
    parser.add_argument("--spec-draft-n-max", type=int, default=15)
    parser.add_argument("--spec-draft-n-ubatch", type=int, default=512)
    parser.add_argument("--spec-draft-p-min", type=float, default=0.0)
    parser.add_argument("--flash-attention", default="on")
    parser.add_argument("--base-port", type=int, default=18440)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--request-timeout", type=int, default=1800)
    args = parser.parse_args()

    selected = [x.strip() for x in args.prompts.split(",") if x.strip()]
    prompts = load_prompts(args.prompt_dir, selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    arms = arm_definitions(args)
    if args.arms != "all":
        wanted = [x.strip() for x in args.arms.split(",") if x.strip()]
        known = {x["name"] for x in arms}
        unknown = [x for x in wanted if x not in known]
        if unknown:
            raise ValueError(f"unknown arms: {unknown}; known arms: {sorted(known)}")
        arms = [x for x in arms if x["name"] in wanted]
    manifest = {
        "format_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {
            "n_predict": args.n_predict,
            "warmup_predict": args.warmup_predict,
            "ctx": args.ctx,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "threads": args.threads,
            "test_ngl": args.test_ngl,
            "reference_ngl": args.reference_ngl,
            "draft_ngl": args.draft_ngl,
            "spec_draft_n_max": args.spec_draft_n_max,
            "spec_draft_n_ubatch": args.spec_draft_n_ubatch,
            "spec_draft_p_min": args.spec_draft_p_min,
            "flash_attention": args.flash_attention,
            "sampling": "greedy target, greedy draft, temperature 0, top_k 1, seed 42",
        },
        "prompts": [{k: v for k, v in x.items() if k != "text"} for x in prompts],
        "note": "Correctness/count-based acceptance measurement only. Server timing fields may exist in raw responses but are not performance evidence.",
    }
    with open(args.output_dir/"manifest.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    results = []
    for arm in arms:
        results.append(run_arm(args, arm, prompts, args.output_dir))

    summary = {
        "format_version": 1,
        "arms": {
            x["name"]: {
                "status": x["status"],
                "purpose": x["purpose"],
                "totals": x.get("totals"),
                "rates": x.get("rates"),
                "failed_requests": x.get("failed_requests"),
                "accounting_mismatches": x.get("accounting_mismatches"),
                "output_sanity_suspects": x.get("output_sanity_suspects"),
                "error": x.get("error"),
                "memory_pre_launch": x.get("memory_pre_launch"),
                "memory_post_load": x.get("memory_post_load"),
                "memory_post_warmup": x.get("memory_post_warmup"),
                "memory_final": x.get("memory_final"),
            }
            for x in results
        },
    }
    with open(args.output_dir/"acceptance-summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")

    for result in results:
        rates = result.get("rates") or {}
        if result["status"] == "ok" and rates.get("accept_rate") is not None:
            print(f"{result['name']}: drafted={result['totals']['draft_tokens']} accepted={result['totals']['accepted_tokens']} steps={result['totals']['verification_steps']} accept_rate={rates['accept_rate']:.6f} accept_len={rates['accept_len']:.6f}")
        elif result["status"] == "ok":
            print(f"{result['name']}: ok; no speculative counters")
        else:
            print(f"{result['name']}: {result['status']} {result.get('error', '')}")

    return 1 if any(x["status"] != "ok" for x in results) else 0


if __name__ == "__main__":
    sys.exit(main())
