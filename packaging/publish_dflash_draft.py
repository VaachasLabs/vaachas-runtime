#!/usr/bin/env python3
"""Publish or verify the exact DFlash Q8 draft artifact in the Vaachas model repo.

The artifact is redistributed byte-for-byte from the pinned ggml-org conversion.
This script never prints HF_TOKEN and fails closed on size, sha256, or checksum
manifest mismatches. It intentionally does not edit README.md: model-card
disclosure requires human review.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

UPSTREAM_REPO = "ggml-org/Muse-Glimmer-1.5-30B-GGUF"
UPSTREAM_REVISION = "4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa"
MODEL_REPO = "VaachasLabs/Ternary-Vaachas-1.0-30B-GGUF"
DFLASH_FILE = "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"
DFLASH_SHA256 = "b261158ba7a3944c723da189adaa5f0f92fefe71310b4e7ae4bdd96c02331235"
DFLASH_SIZE = 2959526912
CHECKSUM_LINE = f"{DFLASH_SHA256}  {DFLASH_FILE}"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_text(path_in_repo, token=""):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(
        f"https://huggingface.co/{MODEL_REPO}/resolve/main/{path_in_repo}",
        headers=headers,
    )
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8")


def repo_tree(token=""):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(
        f"https://huggingface.co/api/models/{MODEL_REPO}/tree/main",
        headers=headers,
    )
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def remote_lfs_oid(path_in_repo, token=""):
    for entry in repo_tree(token):
        if entry.get("path") == path_in_repo:
            return (entry.get("lfs") or {}).get("oid")
    return None


def verify_local_artifact(path):
    size = os.path.getsize(path)
    if size != DFLASH_SIZE:
        raise RuntimeError(f"local {DFLASH_FILE} size mismatch: got {size}, expected {DFLASH_SIZE}")
    digest = sha256_file(path)
    if digest != DFLASH_SHA256:
        raise RuntimeError(f"local {DFLASH_FILE} sha256 mismatch: got {digest}, expected {DFLASH_SHA256}")
    print(f"local artifact verified: {DFLASH_FILE} size={DFLASH_SIZE} sha256={DFLASH_SHA256}")


def checksum_manifest_text(token):
    # fail closed: never treat an unreachable manifest as empty, or a later
    # upload could drop the existing model/mmproj checksum lines
    return repo_text("SHA256SUMS.txt", token)


def validate_manifest(text):
    matching = [line for line in text.splitlines() if line.split()[-1:] == [DFLASH_FILE]]
    if len(matching) > 1:
        raise RuntimeError(f"SHA256SUMS.txt has duplicate entries for {DFLASH_FILE}")
    if matching and matching[0] != CHECKSUM_LINE:
        raise RuntimeError(
            f"SHA256SUMS.txt entry for {DFLASH_FILE} does not match the pinned artifact; manual review required"
        )
    return bool(matching)


def updated_manifest(text):
    if validate_manifest(text):
        return text
    lines = text.splitlines()
    lines.append(CHECKSUM_LINE)
    return "\n".join(lines) + "\n"


def verify_remote(token):
    ok = True
    oid = remote_lfs_oid(DFLASH_FILE, token)
    if oid != DFLASH_SHA256:
        print(f"remote LFS mismatch for {DFLASH_FILE}: got {oid}, expected {DFLASH_SHA256}")
        ok = False
    else:
        print(f"remote LFS verified: {DFLASH_FILE}")
    try:
        if validate_manifest(repo_text("SHA256SUMS.txt", token)):
            print("SHA256SUMS.txt verified")
        else:
            print(f"SHA256SUMS.txt lacks an entry for {DFLASH_FILE}")
            ok = False
    except Exception as e:
        print(str(e))
        ok = False
    readme = repo_text("README.md", token)
    if DFLASH_FILE not in readme or DFLASH_SHA256 not in readme:
        print("note: README.md does not yet document the DFlash artifact; update the reviewed model-card text")
    else:
        print("README.md mentions the DFlash artifact and sha256")
    print("VERIFY:", "PASS" if ok else "FAIL")
    return ok


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    verify_only = "--verify-only" in sys.argv
    token = os.environ.get("HF_TOKEN", "")

    if verify_only:
        sys.exit(0 if verify_remote(token) else 1)

    if not token:
        print("HF_TOKEN missing")
        sys.exit(1)

    if args:
        artifact = args[0]
    else:
        print("downloading pinned upstream artifact (no token is used for the upstream download)")
        artifact = hf_hub_download(
            repo_id=UPSTREAM_REPO,
            filename=DFLASH_FILE,
            revision=UPSTREAM_REVISION,
            repo_type="model",
        )
    verify_local_artifact(artifact)

    api = HfApi(token=token)
    existing_oid = remote_lfs_oid(DFLASH_FILE, token)
    if existing_oid == DFLASH_SHA256:
        print("remote artifact already has the pinned LFS oid; upload skipped")
    elif existing_oid:
        print(f"remote {DFLASH_FILE} already exists with a different LFS oid: {existing_oid}")
        print("refusing to replace an artifact automatically; manual review required")
        sys.exit(1)
    else:
        print(f"uploading {DFLASH_FILE} to {MODEL_REPO}")
        api.upload_file(
            path_or_fileobj=artifact,
            path_in_repo=DFLASH_FILE,
            repo_id=MODEL_REPO,
            repo_type="model",
            commit_message="add experimental DFlash Q8 draft artifact",
        )

    manifest_before = checksum_manifest_text(token)
    manifest_after = updated_manifest(manifest_before)
    if manifest_after != manifest_before:
        api.upload_file(
            path_or_fileobj=manifest_after.encode("utf-8"),
            path_in_repo="SHA256SUMS.txt",
            repo_id=MODEL_REPO,
            repo_type="model",
            commit_message="add DFlash draft checksum",
        )
        print("SHA256SUMS.txt updated")
    else:
        print("SHA256SUMS.txt already correct")

    for attempt in range(10):
        time.sleep(2)
        if verify_remote(token):
            print("PUBLISH-OK")
            return
        if attempt == 9:
            break
    print("publication verification did not converge")
    sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)
