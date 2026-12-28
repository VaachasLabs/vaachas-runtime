#!/usr/bin/env python3

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from run_phase2_acceptance import (
    WARMUP_PROMPT,
    diff_metrics,
    get_metrics,
    metric_rates,
    output_sanity,
    query_memory,
    sha256_file,
    terminate_server,
    wait_for_server,
)
from run_phase2_np4_benchmark import (
    gpu_info,
    load_prompts,
    timed_completion,
    validate_rows,
    wait_for_gpu_idle,
    write_json,
)

ARM_ORDER = ["dense", "ngram", "dflash"]


def sha256_file_fresh(path):
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def file_state(path):
    path = Path(path)
    if not path.exists():
        return {"exists": False, "size_bytes": 0, "sha256": None}
    return {"exists": True, "size_bytes": path.stat().st_size, "sha256": sha256_file_fresh(path)}


def token_sha256(body):
    tokens = body.get("tokens") or []
    data = json.dumps(tokens, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def text_sha256(body):
    return hashlib.sha256((body.get("content") or "").encode("utf-8")).hexdigest()


def rotated_arms(offset):
    return ARM_ORDER[offset:] + ARM_ORDER[:offset]


def ngram_cache_path(output_dir, cycle):
    return Path(output_dir)/f"ngram-cache-dynamic-c{cycle:02d}.bin"


def build_server_cmd(args, arm, port, cache_path):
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
    if arm == "dflash":
        cmd.extend([
            "--model-draft", str(args.draft_model),
            "--spec-type", "draft-dflash2",
            "--spec-draft-n-max", str(args.dflash_n_max),
            "--spec-draft-n-ubatch", str(args.dflash_n_ubatch),
            "--spec-draft-p-min", str(args.dflash_p_min),
            "--spec-draft-ngl", str(args.draft_ngl),
            "--spec-draft-sampling", "greedy",
            "--spec-draft-backend-sampling",
        ])
    elif arm == "ngram":
        cmd.extend([
            "--spec-type", "ngram-cache",
            "--spec-draft-n-max", str(args.ngram_n_max),
            "--lookup-cache-dynamic", str(cache_path),
        ])
    elif arm != "dense":
        raise ValueError(f"unknown arm: {arm}")
    return cmd


def unit_measurement(row):
    response = row["response"]
    body = response.get("body") or {}
    timings = body.get("timings") or {}
    predicted_ms = float(timings.get("predicted_ms") or 0.0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    predicted_n = int(timings.get("predicted_n") or 0)
    return {
        "client_wall_seconds": response.get("client_latency_s"),
        "server_generation_seconds": predicted_ms/1000.0 if predicted_ms else None,
        "server_prompt_seconds": prompt_ms/1000.0 if prompt_ms else None,
        "predicted_tokens": predicted_n,
        "prompt_tokens": timings.get("prompt_n"),
        "decode_tokens_per_second": predicted_n/(predicted_ms/1000.0) if predicted_ms and predicted_n else None,
        "end_to_end_tokens_per_second": predicted_n/response.get("client_latency_s") if response.get("client_latency_s") and predicted_n else None,
        "output_token_sha256": token_sha256(body) if body else None,
        "output_text_sha256": text_sha256(body) if body else None,
        "output_sanity": output_sanity(body) if body else None,
    }


def run_unit(args, cycle, prompt_index, prompt, arm, position, sequence, output_dir):
    unit_name = f"c{cycle:02d}-{prompt['name']}-{arm}"
    port = args.base_port + sequence
    cache_path = ngram_cache_path(output_dir, cycle)
    cmd = build_server_cmd(args, arm, port, cache_path)
    result = {
        "name": unit_name,
        "cycle": cycle,
        "prompt_index": prompt_index,
        "prompt_name": prompt["name"],
        "prompt_sha256": prompt["sha256"],
        "arm": arm,
        "position_in_interleaving": position,
        "sequence": sequence,
        "command": cmd,
        "server_binary_sha256": sha256_file(args.server_binary),
        "target_model_sha256": sha256_file(args.model),
        "draft_model_sha256": sha256_file(args.draft_model) if arm == "dflash" else None,
        "ngram_cache_before": file_state(cache_path) if arm == "ngram" else None,
        "status": "running",
    }
    log_path = output_dir/"logs"/f"{unit_name}-server.log"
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

            warmup_prompt = WARMUP_PROMPT + f"# warmup variant for {prompt['name']}\n"
            warmup_response = timed_completion(base_url, warmup_prompt, args.warmup_predict, args.request_timeout)
            warmup_body = warmup_response.get("body") or {}
            warmup_timings = warmup_body.get("timings") or {}
            result["warmup"] = {
                "client_wall_seconds": warmup_response.get("client_latency_s"),
                "http_status": warmup_response.get("http_status"),
                "predicted_n": warmup_timings.get("predicted_n"),
                "prompt_n": warmup_timings.get("prompt_n"),
            }
            if warmup_response.get("http_status") != 200 or not warmup_timings.get("predicted_n"):
                raise RuntimeError(f"warmup request failed: {warmup_response.get('error', warmup_response.get('http_status'))}")
            result["memory_post_warmup"] = query_memory(proc.pid)
            time.sleep(args.idle_seconds)

            metrics_before = get_metrics(base_url)
            response = timed_completion(base_url, prompt["text"], args.n_predict, args.request_timeout)
            metrics_after = get_metrics(base_url)
            row = {
                "job_index": 0,
                "prompt_name": prompt["name"],
                "prompt_sha256": prompt["sha256"],
                "response": response,
            }
            checks, errors = validate_rows([row], {prompt["name"]: prompt}, args.n_predict, args.require_full_limit)
            metrics_diff = diff_metrics(metrics_after, metrics_before)
            result["measurement"] = {
                "summary": unit_measurement(row),
                "checks": checks,
                "errors": errors,
                "row": row,
                "speculative_metrics": metrics_diff,
                "speculative_rates": metric_rates(metrics_diff),
            }
            if errors:
                raise RuntimeError(f"measurement validation failed: {errors}")
            result["memory_final_before_shutdown"] = query_memory(proc.pid)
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
            if arm == "ngram":
                result["ngram_cache_after"] = file_state(cache_path)
            result["memory_post_shutdown"] = query_memory(-1)
    write_json(output_dir/"units"/f"{unit_name}.json", result)
    return result


def valid_units(results):
    return [x for x in results if x.get("status") == "ok" and x.get("measurement")]


def arm_summaries(results):
    out = {}
    for arm in ARM_ORDER:
        units = [x for x in valid_units(results) if x["arm"] == arm]
        walls = [x["measurement"]["summary"]["client_wall_seconds"] for x in units]
        gens = [x["measurement"]["summary"]["server_generation_seconds"] for x in units]
        predicted = sum(x["measurement"]["summary"]["predicted_tokens"] for x in units)
        draft = sum(x["measurement"]["speculative_metrics"]["draft_tokens"] for x in units)
        accepted = sum(x["measurement"]["speculative_metrics"]["accepted_tokens"] for x in units)
        steps = sum(x["measurement"]["speculative_metrics"]["verification_steps"] for x in units)
        out[arm] = {
            "requests": len(units),
            "predicted_tokens": predicted,
            "wall_seconds_total": sum(walls),
            "wall_seconds_mean": statistics.fmean(walls) if walls else None,
            "wall_seconds_p50": statistics.median(walls) if walls else None,
            "wall_seconds_min": min(walls) if walls else None,
            "wall_seconds_max": max(walls) if walls else None,
            "end_to_end_output_tokens_per_second": predicted/sum(walls) if walls and sum(walls) > 0 else None,
            "decode_output_tokens_per_second": predicted/sum(gens) if gens and sum(gens) > 0 else None,
            "server_generation_seconds_total": sum(gens),
            "speculative_totals": {
                "draft_tokens": draft,
                "accepted_tokens": accepted,
                "verification_steps": steps,
                "accept_rate": accepted/draft if draft else None,
                "accept_len": 1.0 + accepted/steps if steps else None,
            },
        }
    return out


def pair_rows(results):
    grouped = {}
    for unit in valid_units(results):
        grouped.setdefault((unit["cycle"], unit["prompt_name"]), {})[unit["arm"]] = unit
    rows = []
    for (cycle, prompt_name), by_arm in sorted(grouped.items()):
        if any(arm not in by_arm for arm in ARM_ORDER):
            continue
        dense = by_arm["dense"]["measurement"]["summary"]
        ngram = by_arm["ngram"]["measurement"]["summary"]
        dflash = by_arm["dflash"]["measurement"]["summary"]
        rows.append({
            "cycle": cycle,
            "prompt_name": prompt_name,
            "dense_wall_seconds": dense["client_wall_seconds"],
            "ngram_wall_seconds": ngram["client_wall_seconds"],
            "dflash_wall_seconds": dflash["client_wall_seconds"],
            "dense_decode_tps": dense["decode_tokens_per_second"],
            "ngram_decode_tps": ngram["decode_tokens_per_second"],
            "dflash_decode_tps": dflash["decode_tokens_per_second"],
            "ngram_wall_speedup_over_dense": dense["client_wall_seconds"]/ngram["client_wall_seconds"],
            "dflash_wall_speedup_over_dense": dense["client_wall_seconds"]/dflash["client_wall_seconds"],
            "dflash_wall_speedup_over_ngram": ngram["client_wall_seconds"]/dflash["client_wall_seconds"],
            "ngram_decode_speedup_over_dense": ngram["decode_tokens_per_second"]/dense["decode_tokens_per_second"],
            "dflash_decode_speedup_over_dense": dflash["decode_tokens_per_second"]/dense["decode_tokens_per_second"],
            "dflash_decode_speedup_over_ngram": dflash["decode_tokens_per_second"]/ngram["decode_tokens_per_second"],
        })
    return rows


def ratio_stats(values):
    values = [x for x in values if x and x > 0]
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "geometric_mean": math.exp(statistics.fmean(math.log(x) for x in values)),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def comparison_summary(rows):
    fields = [
        "ngram_wall_speedup_over_dense",
        "dflash_wall_speedup_over_dense",
        "dflash_wall_speedup_over_ngram",
        "ngram_decode_speedup_over_dense",
        "dflash_decode_speedup_over_dense",
        "dflash_decode_speedup_over_ngram",
    ]

    def block(subset):
        return {field: ratio_stats([x[field] for x in subset]) for field in fields}

    by_cycle = {}
    for cycle in sorted({x["cycle"] for x in rows}):
        by_cycle[str(cycle)] = block([x for x in rows if x["cycle"] == cycle])
    by_prompt = {}
    for prompt in sorted({x["prompt_name"] for x in rows}):
        by_prompt[prompt] = block([x for x in rows if x["prompt_name"] == prompt])
    warm_rows = [x for x in rows if x["cycle"] > 0]
    return {
        "overall": block(rows),
        "first_cycle": block([x for x in rows if x["cycle"] == 0]),
        "repeat_cycles": block(warm_rows),
        "by_cycle": by_cycle,
        "by_prompt": by_prompt,
    }


def main():
    parser = argparse.ArgumentParser(description="paired np=1 wall-clock benchmark: dense vs ngram-cache vs DFlash-Q8")
    parser.add_argument("--server-binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft-model", type=Path, required=True)
    parser.add_argument("--prompt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompts", default="coding,reasoning,tool-call")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--warmup-predict", type=int, default=64)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--target-ngl", type=int, default=999)
    parser.add_argument("--draft-ngl", type=int, default=999)
    parser.add_argument("--dflash-n-max", type=int, default=15)
    parser.add_argument("--dflash-n-ubatch", type=int, default=512)
    parser.add_argument("--dflash-p-min", type=float, default=0.0)
    parser.add_argument("--ngram-n-max", type=int, default=3)
    parser.add_argument("--flash-attention", default="on")
    parser.add_argument("--base-port", type=int, default=18940)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--request-timeout", type=int, default=900)
    parser.add_argument("--idle-seconds", type=float, default=1.0)
    parser.add_argument("--allow-early-eos", action="store_true")
    parser.add_argument("--reuse-ngram-cache", action="store_true")
    args = parser.parse_args()
    args.require_full_limit = not args.allow_early_eos

    if args.parallel != 1:
        raise ValueError("this benchmark is intentionally single-stream; --parallel must be 1")
    if args.cycles < 1:
        raise ValueError("--cycles must be positive")

    selected = [x.strip() for x in args.prompts.split(",") if x.strip()]
    if len(selected) != len(ARM_ORDER):
        raise ValueError("the Latin interleaving schedule requires exactly three prompts")
    prompts = load_prompts(args.prompt_dir, selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ngram_cache_paths = [ngram_cache_path(args.output_dir, cycle) for cycle in range(args.cycles)]
    existing_caches = [x for x in ngram_cache_paths if x.exists()]
    if existing_caches and not args.reuse_ngram_cache:
        raise ValueError(f"ngram dynamic cache already exists: {existing_caches[0]}; use a fresh output directory or --reuse-ngram-cache")

    schedule = []
    sequence = 0
    for cycle in range(args.cycles):
        for prompt_index, prompt in enumerate(prompts):
            order = rotated_arms((cycle + prompt_index) % len(ARM_ORDER))
            for position, arm in enumerate(order):
                schedule.append({
                    "sequence": sequence,
                    "cycle": cycle,
                    "prompt_index": prompt_index,
                    "prompt_name": prompt["name"],
                    "arm": arm,
                    "position_in_interleaving": position,
                })
                sequence += 1

    manifest = {
        "format_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {
            "cycles": args.cycles,
            "n_predict": args.n_predict,
            "warmup_predict": args.warmup_predict,
            "parallel": args.parallel,
            "ctx": args.ctx,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "threads": args.threads,
            "target_ngl": args.target_ngl,
            "draft_ngl": args.draft_ngl,
            "dflash_n_max": args.dflash_n_max,
            "dflash_n_ubatch": args.dflash_n_ubatch,
            "dflash_p_min": args.dflash_p_min,
            "ngram_n_max": args.ngram_n_max,
            "flash_attention": args.flash_attention,
            "require_full_limit": args.require_full_limit,
            "ngram_cache_persistence": "dynamic file persists across distinct prompts within each cycle and is reset every cycle, preventing exact cross-cycle prompt replay",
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
        "ngram_cache": {"paths": [str(x) for x in ngram_cache_paths], "initial_states": [file_state(x) for x in ngram_cache_paths]},
        "prompts": [{k: v for k, v in x.items() if k != "text"} for x in prompts],
        "schedule": schedule,
        "note": "Exclusive-GPU paired np=1 measurement. Each unit uses a fresh server, a controlled non-measurement warmup request that is excluded, and one measured fixed-length request. Wall time is client request latency including prompt evaluation; decode throughput excludes prompt evaluation using server timings.",
    }
    write_json(args.output_dir/"manifest.json", manifest)

    results = []
    for item in schedule:
        prompt = prompts[item["prompt_index"]]
        results.append(run_unit(
            args,
            item["cycle"],
            item["prompt_index"],
            prompt,
            item["arm"],
            item["position_in_interleaving"],
            item["sequence"],
            args.output_dir,
        ))

    arms = arm_summaries(results)
    pairs = pair_rows(results)
    comparisons = comparison_summary(pairs)
    summary = {
        "format_version": 1,
        "arms": arms,
        "paired_comparisons": comparisons,
        "paired_rows": pairs,
        "ngram_cache_final": [file_state(x) for x in ngram_cache_paths],
        "units": {
            x["name"]: {
                "status": x["status"],
                "cycle": x["cycle"],
                "prompt_name": x["prompt_name"],
                "arm": x["arm"],
                "position_in_interleaving": x["position_in_interleaving"],
                "error": x.get("error"),
                "measurement_summary": (x.get("measurement") or {}).get("summary"),
                "speculative_rates": (x.get("measurement") or {}).get("speculative_rates"),
                "ngram_cache_before": x.get("ngram_cache_before"),
                "ngram_cache_after": x.get("ngram_cache_after"),
            }
            for x in results
        },
    }
    write_json(args.output_dir/"singlestream-summary.json", summary)

    for arm in ARM_ORDER:
        block = arms[arm]
        print(
            f"{arm}: wall_mean={block['wall_seconds_mean']:.3f}s "
            f"e2e_tps={block['end_to_end_output_tokens_per_second']:.3f} "
            f"decode_tps={block['decode_output_tokens_per_second']:.3f} "
            f"requests={block['requests']}"
        )
    overall = comparisons["overall"]
    for field in ("ngram_wall_speedup_over_dense", "dflash_wall_speedup_over_dense", "dflash_wall_speedup_over_ngram"):
        stats = overall[field]
        if stats.get("count"):
            print(f"{field}: geomean={stats['geometric_mean']:.4f}x median={stats['median']:.4f}x n={stats['count']}")

    return 1 if any(x["status"] != "ok" for x in results) else 0


if __name__ == "__main__":
    sys.exit(main())
