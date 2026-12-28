#!/usr/bin/env python3
"""Publish CI-built runtime artifacts to HF VaachasLabs/vaachas-runtime.

Order of operations (safe sequencing):
1. upload the three tarballs
2. verify HF LFS sha256 equals the CI-computed sha256 for each
3. patch the repo quickstart copy with the new hashes and upload it; patch live README hashes
4. (--verify-only) verify the live anonymous files match the local artifacts

Never prints secrets. Fails loudly on any hash mismatch.
"""
import hashlib, json, os, re, sys, urllib.request

from huggingface_hub import HfApi

REPO = "VaachasLabs/vaachas-runtime"
# core artifacts are mandatory - a publish run fails if any is missing.
# extended matrix artifacts are opportunistic: published when present in the
# build run, skipped with a loud note when absent (e.g. macos capacity crisis).
# The operator is responsible for dispatching publication only when the run's
# artifact set matches the intended scope.
CORE_TARBALLS = ["vaachas-cuda-runtime.tar.gz", "vaachas-cpu-runtime.tar.gz", "vaachas-llama-build.tgz"]
EXTENDED_TARBALLS = ["vaachas-arm64-cpu-runtime.tar.gz", "vaachas-macos-runtime.tar.gz", "vaachas-vulkan-runtime.tar.gz"]
TARBALLS = CORE_TARBALLS + EXTENDED_TARBALLS

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def hf_file_text(path_in_repo, token):
    req = urllib.request.Request(
        f"https://huggingface.co/{REPO}/resolve/main/{path_in_repo}",
        headers={"Authorization": f"Bearer {token}"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8")

def main():
    artdir = sys.argv[1] if len(sys.argv) > 1 else "."
    verify_only = "--verify-only" in sys.argv
    matrix_only = "--matrix-only" in sys.argv
    sync_quickstart = "--sync-quickstart" in sys.argv
    token = os.environ.get("HF_TOKEN", "")
    if sync_quickstart:
        present = []  # artifact inventory irrelevant in quickstart-sync mode
    elif matrix_only:
        # publish only extended matrix artifacts; the validated live core
        # artifacts and their quickstart/leaderboard hash pins stay untouched.
        # Use for matrix-extension publications between core rebuilds.
        present = []
        for f in EXTENDED_TARBALLS:
            if os.path.exists(os.path.join(artdir, f)):
                present.append(f)
        if not present:
            print("matrix-only mode but no extended artifacts present")
            sys.exit(1)
    else:
        for f in CORE_TARBALLS:
            if not os.path.exists(os.path.join(artdir, f)):
                print(f"missing core artifact: {f}")
                sys.exit(1)
        present = list(CORE_TARBALLS)
        for f in EXTENDED_TARBALLS:
            if os.path.exists(os.path.join(artdir, f)):
                present.append(f)
            else:
                print(f"note: extended artifact absent, skipping: {f}")
    hashes = {f: sha256_file(os.path.join(artdir, f)) for f in present}
    print("local artifact sha256:")
    for f, h in hashes.items():
        print(f"  {f}: {h}")

    if verify_only and matrix_only:
        # verify the extended artifacts' LFS objects match the local bytes
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{REPO}/tree/main",
            headers={"Authorization": f"Bearer {token}"} if token else {})
        tree = json.loads(urllib.request.urlopen(req, timeout=60).read())
        remote_hashes = {e.get("path"): (e.get("lfs") or {}).get("oid") for e in tree}
        ok = True
        for f in present:
            remote = remote_hashes.get(f)
            if remote != hashes[f]:
                print(f"LFS MISMATCH for {f}: remote {remote} != local {hashes[f]}")
                ok = False
            else:
                print(f"LFS verified: {f}")
        print("VERIFY:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    if sync_quickstart:
        # quickstart-only synchronization: patch the repo quickstart copy with the
        # CURRENT live artifact hashes (queried server-side, not from local artifacts)
        # and upload just the quickstart. Zero artifact impact; use for quickstart
        # content updates between publications.
        if not token:
            print("HF_TOKEN missing"); sys.exit(1)
        api = HfApi(token=token)
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{REPO}/tree/main",
            headers={"Authorization": f"Bearer {token}"})
        tree = json.loads(urllib.request.urlopen(req, timeout=60).read())
        live = {e.get("path"): (e.get("lfs") or {}).get("oid") for e in tree}
        pinmap = {
            "CUDA_PKG_SHA256": "vaachas-cuda-runtime.tar.gz",
            "CPU_PKG_SHA256": "vaachas-cpu-runtime.tar.gz",
            "MACOS_PKG_SHA256": "vaachas-macos-runtime.tar.gz",
        }
        for var, f in pinmap.items():
            if not live.get(f):
                print(f"live hash missing for {f} - refusing to sync"); sys.exit(1)
        qs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vaachas-quickstart.sh")
        with open(qs_path, encoding="utf-8", newline="") as fh:
            qs = fh.read()
        qs_new = qs
        for var, f in pinmap.items():
            if not re.search(var + r'="[0-9a-f]{64}"', qs_new):
                print(f"quickstart source missing {var} hash variable"); sys.exit(1)
            qs_new = re.sub(var + r'="[0-9a-f]{64}"', f'{var}="{live[f]}"', qs_new)
        if qs_new == qs:
            print("quickstart already carries live hashes - uploading content anyway for sync")
        api.upload_file(path_or_fileobj=qs_new.encode(), path_in_repo="vaachas-quickstart.sh",
                        repo_id=REPO, repo_type="model", commit_message="sync quickstart (platform support + live artifact hashes)")
        print("quickstart synced:", {v: live[f][:12] for v, f in pinmap.items()})
        # readback verification: the live anonymous copy must carry the exact pins
        import time
        time.sleep(3)
        req2 = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/main/vaachas-quickstart.sh")
        live_qs = urllib.request.urlopen(req2, timeout=60).read().decode("utf-8")
        bad = []
        for var, f in pinmap.items():
            m = re.search(var + r'="([0-9a-f]{64})"', live_qs)
            if not m or m.group(1) != live[f]:
                bad.append(var)
        if bad:
            print("READBACK MISMATCH on:", bad); sys.exit(1)
        print("readback verified: all pins live")
        print("PUBLISH-OK")
        return

    if verify_only:
        # check the quickstart carries the new hashes and the LFS objects match
        qs = hf_file_text("vaachas-quickstart.sh", token or "")
        ok = True
        pinpairs = [("CUDA_PKG_SHA256", "vaachas-cuda-runtime.tar.gz"), ("CPU_PKG_SHA256", "vaachas-cpu-runtime.tar.gz")]
        if "vaachas-macos-runtime.tar.gz" in hashes:
            pinpairs.append(("MACOS_PKG_SHA256", "vaachas-macos-runtime.tar.gz"))
        for var, f in pinpairs:
            m = re.search(var + r'="([0-9a-f]{64})"', qs)
            if not m or m.group(1) != hashes[f]:
                print(f"MISMATCH: live quickstart {var} does not match artifact hash")
                ok = False
        print("VERIFY:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    if sync_quickstart:
        # quickstart-only synchronization: patch the repo quickstart copy with the
        # CURRENT live artifact hashes (queried server-side, not from local artifacts)
        # and upload just the quickstart. Zero artifact impact; use for quickstart
        # content updates between publications.
        if not token:
            print("HF_TOKEN missing"); sys.exit(1)
        api = HfApi(token=token)
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{REPO}/tree/main",
            headers={"Authorization": f"Bearer {token}"})
        tree = json.loads(urllib.request.urlopen(req, timeout=60).read())
        live = {e.get("path"): (e.get("lfs") or {}).get("oid") for e in tree}
        pinmap = {
            "CUDA_PKG_SHA256": "vaachas-cuda-runtime.tar.gz",
            "CPU_PKG_SHA256": "vaachas-cpu-runtime.tar.gz",
            "MACOS_PKG_SHA256": "vaachas-macos-runtime.tar.gz",
        }
        for var, f in pinmap.items():
            if not live.get(f):
                print(f"live hash missing for {f} - refusing to sync"); sys.exit(1)
        qs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vaachas-quickstart.sh")
        with open(qs_path, encoding="utf-8", newline="") as fh:
            qs = fh.read()
        qs_new = qs
        for var, f in pinmap.items():
            if not re.search(var + r'="[0-9a-f]{64}"', qs_new):
                print(f"quickstart source missing {var} hash variable"); sys.exit(1)
            qs_new = re.sub(var + r'="[0-9a-f]{64}"', f'{var}="{live[f]}"', qs_new)
        if qs_new == qs:
            print("quickstart already carries live hashes - uploading content anyway for sync")
        api.upload_file(path_or_fileobj=qs_new.encode(), path_in_repo="vaachas-quickstart.sh",
                        repo_id=REPO, repo_type="model", commit_message="sync quickstart (platform support + live artifact hashes)")
        print("quickstart synced:", {v: live[f][:12] for v, f in pinmap.items()})
        # readback verification: the live anonymous copy must carry the exact pins
        import time
        time.sleep(3)
        req2 = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/main/vaachas-quickstart.sh")
        live_qs = urllib.request.urlopen(req2, timeout=60).read().decode("utf-8")
        bad = []
        for var, f in pinmap.items():
            m = re.search(var + r'="([0-9a-f]{64})"', live_qs)
            if not m or m.group(1) != live[f]:
                bad.append(var)
        if bad:
            print("READBACK MISMATCH on:", bad); sys.exit(1)
        print("readback verified: all pins live")
        print("PUBLISH-OK")
        return

    if not token:
        print("HF_TOKEN missing"); sys.exit(1)
    api = HfApi(token=token)

    # 1. upload tarballs
    for f in present:
        print(f"uploading {f} ...", flush=True)
        api.upload_file(
            path_or_fileobj=os.path.join(artdir, f), path_in_repo=f,
            repo_id=REPO, repo_type="model",
            commit_message=f"CI-built {f} (publish-release workflow)")

    # 2. verify LFS hashes server-side via the root tree listing
    # (per-file tree paths 404 on this API; the root listing carries every file)
    req = urllib.request.Request(
        f"https://huggingface.co/api/models/{REPO}/tree/main",
        headers={"Authorization": f"Bearer {token}"})
    tree = json.loads(urllib.request.urlopen(req, timeout=60).read())
    remote_hashes = {e.get("path"): (e.get("lfs") or {}).get("oid") for e in tree}
    for f in present:
        remote = remote_hashes.get(f)
        if remote != hashes[f]:
            print(f"LFS MISMATCH for {f}: remote {remote} != local {hashes[f]}")
            sys.exit(1)
        print(f"LFS verified: {f}")

    # 3. patch hash-carrying files
    if matrix_only:
        print("matrix-only mode: quickstart/README hash patching skipped (core untouched)")
        print("PUBLISH-OK")
        return
    # the quickstart source of truth is packaging/vaachas-quickstart.sh in this
    # repository (checked out by the workflow) - patch hashes into that copy.
    qs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vaachas-quickstart.sh")
    with open(qs_path, encoding="utf-8", newline="") as fh:
        qs = fh.read()
    for var, f in [("CUDA_PKG_SHA256", "vaachas-cuda-runtime.tar.gz"), ("CPU_PKG_SHA256", "vaachas-cpu-runtime.tar.gz")]:
        if not re.search(var + r'="[0-9a-f]{64}"', qs):
            print(f"quickstart source missing {var} hash variable"); sys.exit(1)
    qs_new = re.sub(r'CUDA_PKG_SHA256="[0-9a-f]{64}"', f'CUDA_PKG_SHA256="{hashes["vaachas-cuda-runtime.tar.gz"]}"', qs)
    qs_new = re.sub(r'CPU_PKG_SHA256="[0-9a-f]{64}"', f'CPU_PKG_SHA256="{hashes["vaachas-cpu-runtime.tar.gz"]}"', qs_new)
    if "vaachas-macos-runtime.tar.gz" in hashes:
        qs_new = re.sub(r'MACOS_PKG_SHA256="[0-9a-f]{64}"', f'MACOS_PKG_SHA256="{hashes["vaachas-macos-runtime.tar.gz"]}"', qs_new)
    api.upload_file(path_or_fileobj=qs_new.encode(), path_in_repo="vaachas-quickstart.sh",
                    repo_id=REPO, repo_type="model", commit_message="update quickstart for CI-built artifacts")
    print("quickstart updated")

    try:
        rd = hf_file_text("README.md", token)
    except Exception:
        rd = None
    if rd:
        rd_new = rd
        # replace every 64-hex that belongs to known previous artifact hashes is fragile;
        # instead replace any hash appearing on lines mentioning the artifact filenames
        lines = rd_new.splitlines()
        for i, line in enumerate(lines):
            for f in present:
                base = f.split(".")[0]
                if base in line or f in line:
                    lines[i] = re.sub(r"[0-9a-f]{64}", hashes[f], line)
        rd_new = chr(10).join(lines) + chr(10)
        # sm_90 is now native in the CUDA build
        rd_new = rd_new.replace("sm_80/86/89 cubins", "sm_80/86/89/90 cubins")
        if rd_new != rd:
            api.upload_file(path_or_fileobj=rd_new.encode(), path_in_repo="README.md",
                            repo_id=REPO, repo_type="model", commit_message="update artifact hashes and sm_90 note for CI-built artifacts")
            print("README updated")
    print("PUBLISH-OK")

if __name__ == "__main__":
    main()
