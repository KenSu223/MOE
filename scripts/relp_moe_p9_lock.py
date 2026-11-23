"""Phase 9: register a model in data/relp_sva/models.lock.json (pinned repository / revision, tokenizer files copied to
data/relp_sva/tokenizer_<key>/ with their sha256), so that scripts/relp_sva_prepare.py --model <key> can build SVA manifests.
Safe for concurrent use (fcntl lock on the lock file). Usage:
  python scripts/relp_moe_p9_lock.py <key> <repository> <revision>      (snapshot read from $HF_HOME/hub)"""
import fcntl, hashlib, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "data/relp_sva/models.lock.json"
NAMES = ("config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
         "vocab.json", "merges.txt")


def main(key, repo, rev):
    hf = Path(os.environ.get("HF_HOME", "/opt/dlami/nvme/hf"))
    snap = hf / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if not (snap / "config.json").exists():
        raise SystemExit(f"snapshot missing: {snap}")
    files = [n for n in NAMES if (snap / n).exists()]
    dst = ROOT / f"data/relp_sva/tokenizer_{key}"
    dst.mkdir(parents=True, exist_ok=True)
    sha = {}
    for n in files:
        shutil.copyfile(snap / n, dst / n)
        sha[n] = hashlib.sha256((dst / n).read_bytes()).hexdigest()
    with open(LOCK, "r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        d = json.load(fh)
        new = {"repository": repo, "revision": rev, "tokenizer_files": files, "tokenizer_sha256": sha}
        if key in d["models"] and d["models"][key] != new:
            raise SystemExit(f"{key} already pinned differently in {LOCK}")
        d["models"][key] = new
        fh.seek(0); fh.truncate(); fh.write(json.dumps(d, indent=2) + "\n")
    print(f"pinned {key} = {repo}@{rev}: {files}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
