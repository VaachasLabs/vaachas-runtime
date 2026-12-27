#!/usr/bin/env python3

import argparse
import concurrent.futures
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from run_phase2_acceptance import (
    diff_metrics,
    get_metrics,
    metric_rates,
    output_sanity,
    post_completion,
    query_memory,
    sha256_file,
    terminate_server,
    wait_for_server,
)

EXPECTED_PROMPT_TOKENS = {
    "coding": 272,
    "reasoning": 283,
    "multilingual": 263,
    "prose": 263,
    "tool-call": 271,
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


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
            "expected_tokens": EXPECTED_PROMPT_TOKENS.get(name),
        })
    return prompts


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


def build_server_cmd(args, spec_enabled, port):
    cmd = [
        str(args.server_binary),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--offline",
        "--no-ui",
        "--metrics",
        "--parallel", str(args.parallel),
        "--ctx-size", str(args.ctx),
        "--batch-size", str(args.batch),
        "--ubatch-size", str(args.ubatch),
        "--threads", str(args.threads),
        "--temp", "0.0",
        "--seed", "42",
        "--cache-ram", "0",
        "-fa", args.flash_attention,
        "--model", str(args.model),
        "--n-gpu-layers", str(args.target_ngl),
    ]
    if spec_enabled:
        cmd.extend([
            "--model-draft", str(args.draft_model),
            "--spec-type", "draft-dflash2",
            "--spec-draft-n-max", str(args.spec_draft_n_max),
            "--spec-draft-n-ubatch", str(args.spec_draft_n_ubatch),
            "--spec-draft-p-min", str(args.spec_draft_p_min),
            "--spec-draft-ngl", str(args.draft_ngl),
            "--spec-draft-sampling", "greedy",
            "--spec-draft-backend-sampling",
        ])
    return cmd


def timed_completion(base_url, prompt, n_predict, timeout_seconds):
    started = time.perf_counter()
    result = post_completion(base_url, prompt, n_predict, timeout_seconds)
    finished = time.perf_counter()
    result["client_latency_s"] = finished - started
    return result


def run_wave(base_url, jobs, n_predict, timeout_seconds):
    wall_start = time.perf_counter()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as executor:
        future_map = {}
        for job in jobs:
            future = executor.submit(timed_completion, base_url, job["prompt"]["text"], n_predict, timeout_seconds)
            future_map[future] = job
        for future in concurrent.futures.as_completed(future_map):
            job = future_map[future]
            try:
                response = future.result()
            except Exception as exc:
                response = {"http_status": None, "error": str(exc), "client_latency_s": None}
            rows.append({
                "job_index": job["job_index"],
                "prompt_name": job["prompt"]["name"],
                "prompt_sha256": job["prompt"]["sha256"],
                "response": response,
            })
    wall_end = time.perf_counter()
    rows.sort(key=lambda x: x["job_index"])
    return rows, wall_end - wall_start


def validate_rows(rows, prompts_by_name, n_predict, require_full_limit):
    errors = []
    checked = []
    for row in rows:
        prompt = prompts_by_name[row["prompt_name"]]
        response = row["response"]
        body = response.get("body") or {}
        timings = body.get("timings") or {}
        entry = {
            "job_index": row["job_index"],
            "prompt_name": row["prompt_name"],
            "http_status": response.get("http_status"),
            "cache_n": timings.get("cache_n"),
            "prompt_n": timings.get("prompt_n"),
            "predicted_n": timings.get("predicted_n"),
            "expected_prompt_tokens": prompt["expected_tokens"],
        }
        if response.get("http_status") != 200:
            entry["error"] = "http failure: " + str(response.get("error", ""))
        if timings.get("cache_n") != 0:
            entry["error"] = "prompt cache reuse detected"
        if prompt["expected_tokens"] is not None and timings.get("prompt_n") != prompt["expected_tokens"]:
            entry["error"] = "full prompt was not processed"
        if require_full_limit and timings.get("predicted_n") != n_predict:
            entry["error"] = "generation stopped before the fixed token limit"
        if body:
            sanity = output_sanity(body)
            entry["output_sanity"] = sanity
            if sanity.get("suspect"):
                entry["error"] = "degenerate-output sanity flag"
        if "error" in entry:
            errors.append(entry)
        checked.append(entry)
    return checked, errors


def summarize_wave(rows, wall_seconds):
    timings = [(x["response"].get("body") or {}).get("timings") or {} for x in rows]
    latencies = [x["response"].get("client_latency_s") for x in rows if x["response"].get("client_latency_s") is not None]
    predicted = sum(int(x.get("predicted_n") or 0) for x in timings)
    prompt_tokens = sum(int(x.get("prompt_n") or 0) for x in timings)
    return {
        "wall_seconds": wall_seconds,
        "requests": len(rows),
        "predicted_tokens": predicted,
        "prompt_tokens": prompt_tokens,
        "output_tokens_per_second": predicted/wall_seconds if wall_seconds > 0 else None,
        "output_plus_prompt_tokens_per_second": (predicted + prompt_tokens)/wall_seconds if wall_seconds > 0 else None,
        "latency_seconds_mean": statistics.fmean(latencies) if latencies else None,
        "latency_seconds_p50": statistics.median(latencies) if latencies else None,
        "latency_seconds_max": max(latencies) if latencies else None,
    }


def make_jobs(prompts, requests_per_prompt):
    jobs = []
    index = 0
    for repeat in range(requests_per_prompt):
        for prompt in prompts:
            jobs.append({"job_index": index, "repeat": repeat, "prompt": prompt})
            index += 1
    return jobs


def wait_for_gpu_idle(timeout_seconds=30):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        apps = query_memory(-1).get("compute_apps") or []
        if not apps:
            return
        time.sleep(0.5)
    raise TimeoutError("GPU compute processes did not exit before the next measurement round")


def run_round(args, round_index, spec_enabled, prompts, output_dir):
    name = ("dflash-q8" if spec_enabled else "dense") + f"-r{round_index}"
    port = args.base_port + round_index
    cmd = build_server_cmd(args, spec_enabled, port)
    result = {
        "name": name,
        "spec_enabled": spec_enabled,
        "command": cmd,
        "server_binary_sha256": sha256_file(args.server_binary),
        "target_model_sha256": sha256_file(args.model),
        "draft_model_sha256": sha256_file(args.draft_model) if spec_enabled else None,
        "status": "running",
    }
    log_path = output_dir/"logs"/f"{name}-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    wait_for_gpu_idle()
    result["memory_pre_launch"] = query_memory(-1)
    with open(log_path, "w", encoding="utf-8", newline="\n") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        result["server_pid"] = proc.pid
        base_url = f"http://127.0.0.1:{port}"
        try:
            wait_for_server(proc, base_url, args.startup_timeout)
            result["memory_post_load"] = query_memory(proc.pid)

            warmup_jobs = []
            for index in range(args.parallel):
                prompt = prompts[index % len(prompts)]
                warmup_jobs.append({"job_index": index, "repeat": 0, "prompt": prompt})
            warmup_rows, warmup_wall = run_wave(base_url, warmup_jobs, args.warmup_predict, args.request_timeout)
            warmup_checked, warmup_errors = validate_rows(warmup_rows, {x["name"]: x for x in prompts}, args.warmup_predict, False)
            result["warmup"] = {
                "wall_seconds": warmup_wall,
                "checks": warmup_checked,
                "errors": warmup_errors,
            }
            if warmup_errors:
                raise RuntimeError(f"warmup validation failed: {warmup_errors}")
            result["memory_post_warmup"] = query_memory(proc.pid)
            time.sleep(args.idle_seconds)

            metrics_before = get_metrics(base_url)
            jobs = make_jobs(prompts, args.requests_per_prompt)
            rows, wall_seconds = run_wave(base_url, jobs, args.n_predict, args.request_timeout)
            metrics_after = get_metrics(base_url)
            prompts_by_name = {x["name"]: x for x in prompts}
            checks, errors = validate_rows(rows, prompts_by_name, args.n_predict, args.require_full_limit)
            metrics_diff = diff_metrics(metrics_after, metrics_before)
            result["measurement"] = {
                "summary": summarize_wave(rows, wall_seconds),
                "checks": checks,
                "errors": errors,
                "rows": rows,
                "speculative_metrics": metrics_diff,
                "speculative_rates": metric_rates(metrics_diff),
            }
            if errors:
                raise RuntimeError(f"measurement validation failed: {errors}")
            result["memory_final"] = query_memory(proc.pid)
            result["status"] = "ok"
        except Exception as exc:
            result["status"] = "failed"
            result["error"] = str(exc)
            try:
                if log_path.exists():
                    result["server_log_tail"] = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
            except Exception:
                pass
        finally:
            terminate_server(proc)
    write_json(output_dir/"rounds"/f"{name}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="measure np=4 wall-clock throughput for Vaachas with DFlash on and off")
    parser.add_argument("--server-binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft-model", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompts", default="coding,reasoning,tool-call")
    parser.add_argument("--rounds", default="dense,spec")
    parser.add_argument("--requests-per-prompt", type=int, default=4)
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--warmup-predict", type=int, default=64)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--target-ngl", type=int, default=999)
    parser.add_argument("--draft-ngl", type=int, default=999)
    parser.add_argument("--spec-draft-n-max", type=int, default=15)
    parser.add_argument("--spec-draft-n-ubatch", type=int, default=512)
    parser.add_argument("--spec-draft-p-min", type=float, default=0.0)
    parser.add_argument("--flash-attention", default="on")
    parser.add_argument("--base-port", type=int, default=18840)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--request-timeout", type=int, default=900)
    parser.add_argument("--idle-seconds", type=float, default=2.0)
    parser.add_argument("--allow-early-eos", action="store_true")
    args = parser.parse_args()
    args.require_full_limit = not args.allow_early_eos

    selected = [x.strip() for x in args.prompts.split(",") if x.strip()]
    prompts = load_prompts(args.prompt_dir, selected)
    rounds = [x.strip() for x in args.rounds.split(",") if x.strip()]
    if not rounds or any(x not in ("dense", "spec") for x in rounds):
        raise ValueError("--rounds must be a comma-separated list of dense and/or spec")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {
            "rounds": rounds,
            "requests_per_prompt": args.requests_per_prompt,
            "n_predict": args.n_predict,
            "warmup_predict": args.warmup_predict,
            "parallel": args.parallel,
            "ctx": args.ctx,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "threads": args.threads,
            "target_ngl": args.target_ngl,
            "draft_ngl": args.draft_ngl,
            "spec_draft_n_max": args.spec_draft_n_max,
            "spec_draft_n_ubatch": args.spec_draft_n_ubatch,
            "spec_draft_p_min": args.spec_draft_p_min,
            "flash_attention": args.flash_attention,
            "require_full_limit": args.require_full_limit,
        },
        "platform": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "gpus": gpu_info(),
        },
        "server_binary": {"path": str(args.server_binary), "sha256": sha256_file(args.server_binary)},
        "target_model": {"path": str(args.model), "sha256": sha256_file(args.model)},
        "draft_model": {"path": str(args.draft_model), "sha256": sha256_file(args.draft_model)},
        "prompts": [{k: v for k, v in x.items() if k != "text"} for x in prompts],
        "note": "Exclusive-GPU wall-clock measurement. Every measured response must have cache_n=0, the exact full prompt token count, and the fixed predicted token count.",
    }
    write_json(args.output_dir/"manifest.json", manifest)

    results = []
    for index, kind in enumerate(rounds):
        results.append(run_round(args, index, kind == "spec", prompts, args.output_dir))

    pairs = []
    for index in range(len(results) - 1):
        a = results[index]
        b = results[index + 1]
        if a["spec_enabled"] == b["spec_enabled"] or a["status"] != "ok" or b["status"] != "ok":
            continue
        dense = a if not a["spec_enabled"] else b
        spec = a if a["spec_enabled"] else b
        dense_wall = dense["measurement"]["summary"]["wall_seconds"]
        spec_wall = spec["measurement"]["summary"]["wall_seconds"]
        pairs.append({
            "dense_round": dense["name"],
            "spec_round": spec["name"],
            "dense_wall_seconds": dense_wall,
            "spec_wall_seconds": spec_wall,
            "wall_speedup_dense_over_spec": dense_wall/spec_wall,
            "dense_output_tokens_per_second": dense["measurement"]["summary"]["output_tokens_per_second"],
            "spec_output_tokens_per_second": spec["measurement"]["summary"]["output_tokens_per_second"],
        })
    summary = {
        "format_version": 1,
        "rounds": {
            x["name"]: {
                "status": x["status"],
                "spec_enabled": x["spec_enabled"],
                "error": x.get("error"),
                "measurement_summary": (x.get("measurement") or {}).get("summary"),
                "speculative_rates": (x.get("measurement") or {}).get("speculative_rates"),
                "memory_post_load": x.get("memory_post_load"),
                "memory_post_warmup": x.get("memory_post_warmup"),
                "memory_final": x.get("memory_final"),
            }
            for x in results
        },
        "adjacent_pairs": pairs,
    }
    write_json(args.output_dir/"np4-summary.json", summary)
    for pair in pairs:
        print(f"{pair['dense_round']} vs {pair['spec_round']}: dense_wall={pair['dense_wall_seconds']:.3f}s spec_wall={pair['spec_wall_seconds']:.3f}s speedup={pair['wall_speedup_dense_over_spec']:.4f}x")

    return 1 if any(x["status"] != "ok" for x in results) else 0


if __name__ == "__main__":
    sys.exit(main())
