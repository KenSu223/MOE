#!/usr/bin/env bash
# Phase 11 X2 (agent p11-arora): public checkpoints for the original RelP benchmark, ONE AT A TIME (62 GB RAM), to the NVMe HF cache.
# Main-branch snapshots (the TransformerLens fork loads by name); the snapshot revisions are recorded in results/relp_p11/bench/models.lock.json
# by the chain after the download. Gemma-2-2B comes from the X1 alias (byte-identical to the gated repository).
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
unset HF_XET_HIGH_PERFORMANCE
HF=.venv-relp/bin/hf
for repo in gpt2 EleutherAI/pythia-410m Qwen/Qwen2-0.5B Qwen/Qwen2-7B; do
  for try in 1 2 3; do
    $HF download "$repo" --include "*.json" --include "*.safetensors" --include "*.txt" && break
    sleep 30
  done
done
python3 - <<'PY'
import json, pathlib
hub = pathlib.Path("/opt/dlami/nvme/hf/hub")
lock = {}
for repo in ("gpt2", "EleutherAI/pythia-410m", "Qwen/Qwen2-0.5B", "Qwen/Qwen2-7B"):
    d = hub / ("models--" + repo.replace("/", "--"))
    rev = (d / "refs/main").read_text().strip()
    lock[repo] = dict(revision=rev, files=sorted(p.name for p in (d / "snapshots" / rev).iterdir()))
lock["google/gemma-2-2b"] = "see results/relp_p11/arora/models.lock.json (gemma2_2b)"
out = pathlib.Path("/home/ubuntu/MOE/results/relp_p11/bench"); out.mkdir(parents=True, exist_ok=True)
(out / "models.lock.json").write_text(json.dumps(lock, indent=1))
print(json.dumps(lock, indent=1))
PY
echo "$(date -u +%FT%TZ) [p11-arora] X2 checkpoints downloaded (gpt2, pythia-410m, Qwen2-0.5B, Qwen2-7B; results/relp_p11/bench/models.lock.json)" >> logs/PROGRESS.md
