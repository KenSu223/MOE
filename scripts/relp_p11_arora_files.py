#!/usr/bin/env python3
"""Phase 11 X1 (agent p11-arora): checkpoint provenance for Arora et al.'s models (docs/relp_moe_phase11_plan.md X1).

No Hugging Face token exists on this machine; the gated repositories' metadata (LFS sha256 per weight shard, git blob id per small
file) is readable without auth at https://huggingface.co/api/models/<id>/revision/main?blobs=true (saved under
results/relp_p11/arora/api/). Public mirrors were chosen whose files are byte-identical to the gated ones (API comparison
2026-12-13, see MODELS). Every local file used is verified here against the GATED metadata: sha256 of the content for LFS files,
git blob sha1 (sha1(b"blob <size>\\0" + content)) for small files. Then a local snapshot directory is built (symlinks only) and an
HF-cache alias tree (results/relp_p11/arora/hf_alias/hub/models--<org>--<name>/snapshots/<gated sha>) lets the authors' scripts load
the model by its original id with HF_HUB_CACHE=<alias> and HF_HUB_OFFLINE=1 (as the Phase-10 driver did for Llama-3.1-8B).

Commands
  verify <key>   hash every used file of the model against the gated metadata; write results/relp_p11/arora/verify/files_<key>.json
                 and update results/relp_p11/arora/models.lock.json (exit 1 on any mismatch)
  alias          (re)build the alias tree for every verified model
  show           print the lock file
Stdlib only (any python)."""
import hashlib
import json
import os
import sys
from pathlib import Path

MOE = Path("/home/ubuntu/MOE")
HUB = Path("/opt/dlami/nvme/hf/hub")
OUT = MOE / "results/relp_p11/arora"
API = OUT / "api"
LOCAL = Path("/opt/dlami/nvme/hf/p11_local")          # local snapshot dirs (symlinks to the downloaded blobs), NVMe
ALIAS = OUT / "hf_alias/hub"
LOCK = OUT / "models.lock.json"

# key: gated id, gated revision (main on 2026-12-13), and per used file the mirror repo / revision it comes from
MODELS = {
    "llama31_8b": dict(gated="meta-llama/Llama-3.1-8B", gated_rev="d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
                       src={"*": ("NousResearch/Meta-Llama-3.1-8B", "1f47e50cdbe801ad8a5174156ec3a0655108fb9f")}),
    "llama31_8b_instruct": dict(gated="meta-llama/Llama-3.1-8B-Instruct", gated_rev="0e9e39f249a16976918f6564b8830bc894c89659",
                                src={"*": ("RedHatAI/Llama-3.1-8B-Instruct", "83c927477af31b2c66de4c0210ae5fa04b28289b")}),
    "gemma2_2b": dict(gated="google/gemma-2-2b", gated_rev="c5ebcd40d208330abc697524c919956e692655cf",
                      src={"*": ("TitanML/gemma-2-2b", "c8ad297bbc7ed0d0632ab38bd7893ce6df818a69")}),
    # no single public mirror is identical in every file: SillyTilly has the gated shards / tokenizer files but a different
    # config.json; rebnej has the gated config.json (and shards) but different tokenizer files. Each file below is taken from a
    # mirror whose copy of THAT file is identical to the gated one (verified by hash).
    "gemma2_9b": dict(gated="google/gemma-2-9b", gated_rev="33c193028431c2fde6c6e51f29e6f17b60cbfac6",
                      src={"*": ("SillyTilly/google-gemma-2-9b", "2688680c3916aa4fc9fe342d480a5284ca6b1f89"),
                           "config.json": ("rebnej/gemma-2-9b", "13c40cc6b98563bb6826fa4d6a55ff62d5286cbf")}),
}
SKIP = ("README.md", ".gitattributes", "LICENSE", "USE_POLICY.md", "NOTICE")   # not read by any code path (still listed in the lock)


def gated_meta(key):
    g = MODELS[key]["gated"].replace("/", "_")
    d = json.loads((API / f"{g}.json").read_text())
    return d


def used_files(key):
    d = gated_meta(key)
    out = []
    for s in d["siblings"]:
        f = s["rfilename"]
        if f.startswith("original/") or f.startswith("transformers/") or f in SKIP:
            continue
        out.append(s)
    return out


def snap(repo, rev):
    return HUB / ("models--" + repo.replace("/", "--")) / "snapshots" / rev


def source_of(key, f):
    src = MODELS[key]["src"]
    return src.get(f, src["*"])


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def git_blob(p):
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify(key):
    d = gated_meta(key)
    rows, ok = [], True
    for s in used_files(key):
        f = s["rfilename"]
        repo, rev = source_of(key, f)
        p = snap(repo, rev) / f
        r = dict(file=f, source=f"{repo}@{rev}", path=str(p), size_gated=s.get("size"))
        if not p.exists():
            r.update(status="missing")
            ok = False
            rows.append(r)
            continue
        r["size_local"] = p.stat().st_size
        lfs = (s.get("lfs") or {}).get("sha256")
        if lfs:
            h = sha256(p)
            r.update(kind="lfs_sha256", gated=lfs, local=h, status="identical" if h == lfs else "DIFFERENT")
        else:
            h = git_blob(p)
            r.update(kind="git_blob_sha1", gated=s["blobId"], local=h, status="identical" if h == s["blobId"] else "DIFFERENT")
        ok &= r["status"] == "identical" and r["size_local"] == r["size_gated"]
        rows.append(r)
        print(f"{r['status']:10s} {f} ({r['kind']})", flush=True)
    res = dict(key=key, gated=MODELS[key]["gated"], gated_revision=d.get("sha"), all_identical=bool(ok), files=rows,
               not_compared=[s["rfilename"] for s in d["siblings"] if s not in used_files(key)])
    (OUT / "verify").mkdir(parents=True, exist_ok=True)
    (OUT / "verify" / f"files_{key}.json").write_text(json.dumps(res, indent=1))
    if ok:
        build_local(key)
        lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
        lock[key] = dict(gated=MODELS[key]["gated"], gated_revision=d.get("sha"),
                         sources={f: "%s@%s" % source_of(key, f) for f in [s["rfilename"] for s in used_files(key)]},
                         local_snapshot=str(LOCAL / key), files={r["file"]: r["local"] for r in rows},
                         check="every used file hashed against the gated repository's API metadata (LFS sha256 / git blob sha1)")
        LOCK.write_text(json.dumps(lock, indent=1))
        build_alias()
    print(json.dumps(dict(key=key, all_identical=ok)))
    return ok


def build_local(key):
    """LOCAL/<key>/<file> -> the verified mirror file (symlink); only the used files."""
    dst = LOCAL / key
    dst.mkdir(parents=True, exist_ok=True)
    for s in used_files(key):
        f = s["rfilename"]
        repo, rev = source_of(key, f)
        tgt = (snap(repo, rev) / f).resolve()
        link = dst / f
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(tgt)


def build_alias():
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    for key, v in lock.items():
        d = ALIAS / ("models--" + v["gated"].replace("/", "--"))
        (d / "refs").mkdir(parents=True, exist_ok=True)
        (d / "snapshots").mkdir(parents=True, exist_ok=True)
        (d / "refs/main").write_text(v["gated_revision"])
        link = d / "snapshots" / v["gated_revision"]
        if link.is_symlink():
            link.unlink()
        link.symlink_to(Path(v["local_snapshot"]), target_is_directory=True)
        assert (link / "config.json").exists(), link
        print("alias", v["gated"], "->", v["local_snapshot"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "verify":
        sys.exit(0 if verify(sys.argv[2]) else 1)
    if cmd == "alias":
        build_alias()
    if cmd == "show":
        print(LOCK.read_text())
