#!/usr/bin/env python3
"""DFlash output-stability probe: fresh-process vs long-lived-server determinism.

Implements docs/DFLASH-RELEASE-INTEGRATION-v1.md section 9.
Compares exact token arrays across repetitions for dense / ngram / dflash arms,
in fresh server processes vs one long-lived server per arm.
Stdlib only. Runs on the remote GPU machine.
"""
import argparse
import hashlib
import json
import subprocess
import time
import urllib.request
import urllib.error
from pathlib import Path


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def wait_for_server(proc, base_url, timeout_seconds):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited during startup rc={proc.returncode}")
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError("server did not become healthy")


def terminate_server(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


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


def build_cmd(args, arm, port):
    cmd = [
        args.server_binary,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--offline",
        "--no-ui",
        "--parallel", "1",
        "--ctx-size", str(args.ctx),
        "--batch-size", "2048",
        "--ubatch-size", "512",
        "--threads", str(args.threads),
        "--temp", "0.0",
        "--seed", "42",
        "--cache-ram", "0",
        "-fa", args.fa,
        "--model", args.model,
        "--n-gpu-layers", "999",
    ]
    if arm == "ngram":
        cmd += ["--spec", "ngram"]
    elif arm == "dflash":
        cmd += ["--spec", "dflash", "-md", args.draft, "--spec-draft-ngl", "all"]
    elif arm != "dense":
        raise ValueError(arm)
    return cmd


def run_server(args, arm, port, log_path):
    cmd = build_cmd(args, arm, port)
    logf = open(log_path, "w")
    return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)


def one_request(base_url, prompt_text, n_predict, timeout=300):
    try:
        status, body = http_json(base_url + "/completion", completion_request(prompt_text, n_predict), timeout=timeout)
        return {"http_status": status, "body": body}
    except Exception as e:
        return {"http_status": None, "error": str(e)}


def summarize_response(resp):
    body = resp.get("body") or {}
    tokens = body.get("tokens") or []
    content = body.get("content") or ""
    timings = body.get("timings") or {}
    return {
        "http_status": resp.get("http_status"),
        "error": resp.get("error"),
        "n_tokens": len(tokens),
        "token_sha256": hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest() if tokens else None,
        "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "tokens": tokens,
        "content": content,
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "prompt_n": timings.get("prompt_n"),
    }


def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def analyze(rows):
    valid = [r for r in rows if r["response"].get("token_sha256")]
    hashes = sorted({r["response"]["token_sha256"] for r in valid})
    out = {
        "n_runs": len(rows),
        "n_valid": len(valid),
        "n_unique_token_hashes": len(hashes),
        "unique_hashes": hashes,
        "all_identical": len(hashes) == 1 and len(valid) == len(rows),
    }
    if len(valid) >= 2:
        base = valid[0]["response"]["tokens"]
        divs = []
        for r in valid[1:]:
            d = first_diff(base, r["response"]["tokens"])
            divs.append({
                "pair": "run%d-vs-run%d" % (valid[0]["rep"], r["rep"]),
                "first_diff_token_index": d,
                "shared_prefix_tokens": d,
                "identical": r["response"]["token_sha256"] == valid[0]["response"]["token_sha256"],
            })
        out["pairwise_vs_first"] = divs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps-fresh", type=int, default=4)
    ap.add_argument("--reps-lived", type=int, default=4)
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--base-port", type=int, default=18100)
    ap.add_argument("--arms", default="dense,ngram,dflash")
    ap.add_argument("--startup-timeout", type=int, default=600)
    ap.add_argument("--fa", default="on")
    args = ap.parse_args()

    prompt_bytes = Path(args.prompt).read_bytes()
    assert b"\r" not in prompt_bytes, "prompt must be LF"
    prompt_text = prompt_bytes.decode()
    out_dir = Path(args.out)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    result = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "args": {k: str(v) for k, v in vars(args).items()},
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
        "experiments": {},
    }

    port_counter = args.base_port
    for arm in args.arms.split(","):
        rows = []
        for rep in range(args.reps_fresh):
            port_counter += 1
            log_path = out_dir / "logs" / ("%s-fresh-r%d.log" % (arm, rep))
            proc = run_server(args, arm, port_counter, log_path)
            try:
                wait_for_server(proc, "http://127.0.0.1:%d" % port_counter, args.startup_timeout)
                resp = one_request("http://127.0.0.1:%d" % port_counter, prompt_text, args.n_predict)
            except Exception as e:
                resp = {"http_status": None, "error": "startup: %s" % e}
            terminate_server(proc)
            rows.append({"experiment": "fresh-process", "arm": arm, "rep": rep, "response": summarize_response(resp)})
            r = rows[-1]["response"]
            print("[%s fresh r%d] status=%s hash=%s ntok=%s" % (arm, rep, r["http_status"], str(r["token_sha256"])[:12], r["n_tokens"]), flush=True)
        result["experiments"][arm + "-fresh"] = {"rows": rows, "analysis": analyze(rows)}

        port_counter += 1
        log_path = out_dir / "logs" / ("%s-lived.log" % arm)
        rows = []
        proc = run_server(args, arm, port_counter, log_path)
        lived_ok = True
        try:
            wait_for_server(proc, "http://127.0.0.1:%d" % port_counter, args.startup_timeout)
        except Exception as e:
            lived_ok = False
            rows.append({"experiment": "long-lived", "arm": arm, "rep": -1, "response": {"http_status": None, "error": "startup: %s" % e, "tokens": [], "content": "", "token_sha256": None, "content_sha256": ""}})
        if lived_ok:
            for rep in range(args.reps_lived):
                resp = one_request("http://127.0.0.1:%d" % port_counter, prompt_text, args.n_predict)
                rows.append({"experiment": "long-lived", "arm": arm, "rep": rep, "response": summarize_response(resp)})
                r = rows[-1]["response"]
                print("[%s lived r%d] status=%s hash=%s ntok=%s" % (arm, rep, r["http_status"], str(r["token_sha256"])[:12], r["n_tokens"]), flush=True)
        terminate_server(proc)
        result["experiments"][arm + "-lived"] = {"rows": rows, "analysis": analyze(rows)}

        fa = result["experiments"][arm + "-fresh"]["rows"]
        la = result["experiments"][arm + "-lived"]["rows"]
        if fa and la and fa[0]["response"].get("tokens") and la[0]["response"].get("tokens"):
            d = first_diff(fa[0]["response"]["tokens"], la[0]["response"]["tokens"])
            result["experiments"][arm + "-crosscheck"] = {
                "fresh0_vs_lived0_identical": fa[0]["response"]["token_sha256"] == la[0]["response"]["token_sha256"],
                "first_diff_token_index": d,
            }

    (out_dir / "stability-result.json").write_text(json.dumps(result, indent=1))
    print("WROTE", out_dir / "stability-result.json", flush=True)

    for name, exp in result["experiments"].items():
        if "analysis" in exp:
            a = exp["analysis"]
            print("SUMMARY %s: valid=%d/%d unique_hashes=%d all_identical=%s" % (name, a["n_valid"], a["n_runs"], a["n_unique_token_hashes"], a["all_identical"]), flush=True)
        else:
            print("SUMMARY %s: %s" % (name, exp), flush=True)


if __name__ == "__main__":
    main()
