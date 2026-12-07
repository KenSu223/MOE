#!/usr/bin/env python3
"""Phase 10 (p10-llamamoe): provenance checks through the Hugging Face API (no authentication) and on the local snapshots.

pre  : listings (?blobs=true) of the three pinned repos and of the gated meta-llama/Meta-Llama-3-8B-Instruct (main). Checks that
       NousResearch/Meta-Llama-3-8B-Instruct @ 53346005 equals the Meta repo file for file: same git blob id (for LFS files the
       blob is the pointer, which holds the sha256 and size) and same LFS sha256 for every weight shard, config, tokenizer and
       licence file (README.md and the original/ consolidated checkpoint excepted). Writes results/relp_sva_moe/<key>/provenance/api_pre.json.
post : after the download, every local file of each pinned snapshot is hashed: LFS files by sha256 against the listing's
       lfs.sha256, other files by git blob sha1 against the listing's blobId; also re-fetches the listings (same revision ->
       same blobs). Writes .../provenance/local_post.json and exits non-zero on any mismatch.
Usage: python scripts/relp_p10_llamamoe_hfapi.py pre|post [keys...]   (default keys: the three Phase-10 models)
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_p10_llamamoe_common as C  # noqa: E402

KEYS = ("llamamoe2_top2", "llamamoe2_res", "llama3_8b_instruct")
META = ("meta-llama/Meta-Llama-3-8B-Instruct", "main")


def listing(repo, rev):
    url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
    req = urllib.request.Request(url, headers={"User-Agent": "generic-client"})
    d = json.loads(urllib.request.urlopen(req, timeout=60).read())
    files = {s["rfilename"]: {"blob": s.get("blobId"), "size": s.get("size"), "lfs_sha256": (s.get("lfs") or {}).get("sha256")}
             for s in d.get("siblings", [])}
    return {"repo": repo, "requested_revision": rev, "sha": d.get("sha"), "gated": d.get("gated"), "files": files}


def git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def pre(keys):
    out = {}
    for k in keys:
        repo, rev, _, _ = C.MODELS[k]
        L = listing(repo, rev)
        ok = L["sha"] == rev
        rec = {"listing": L, "revision_resolves": ok}
        if k == "llama3_8b_instruct":
            M = listing(*META)
            cmp = {}
            for f, x in M["files"].items():
                if f == "README.md" or f.startswith("original/"):
                    continue
                y = L["files"].get(f)
                cmp[f] = bool(y) and y["blob"] == x["blob"] and y["lfs_sha256"] == x["lfs_sha256"] and y["size"] == x["size"]
            rec.update(meta_listing={"repo": M["repo"], "sha": M["sha"], "gated": M["gated"]}, meta_file_equal=cmp,
                       identical_to_meta=all(cmp.values()))
            ok &= rec["identical_to_meta"]
        rec["passed"] = bool(ok)
        C.write_json(ROOT / "results/relp_sva_moe" / k / "provenance/api_pre.json", rec)
        out[k] = rec["passed"]
        print(k, "passed" if ok else "FAILED", {f: v for f, v in rec.get("meta_file_equal", {}).items()} or "")
    return all(out.values())


def post(keys):
    allok = True
    for k in keys:
        repo, rev, _, _ = C.MODELS[k]
        L = listing(repo, rev)
        d = C.model_dir(k)
        res = {}
        for f, x in sorted(L["files"].items()):
            p = d / f
            if not p.exists():
                res[f] = "not downloaded"
                continue
            if x["lfs_sha256"]:
                res[f] = "ok" if sha256(p) == x["lfs_sha256"] else "MISMATCH sha256"
            else:
                res[f] = "ok" if git_blob(p) == x["blob"] else "MISMATCH blob"
        shards = [f for f in L["files"] if f.endswith(".safetensors")]
        ok = all(res[f] == "ok" for f in shards) and not any(v.startswith("MISMATCH") for v in res.values())
        allok &= ok
        C.write_json(ROOT / "results/relp_sva_moe" / k / "provenance/local_post.json",
                     {"repo": repo, "revision": rev, "snapshot": str(d), "listing_sha": L["sha"], "files": res, "passed": ok})
        print(k, "passed" if ok else "FAILED", res)
    return allok


if __name__ == "__main__":
    mode, keys = sys.argv[1], (sys.argv[2:] or list(KEYS))
    sys.exit(0 if (pre if mode == "pre" else post)(keys) else 1)
