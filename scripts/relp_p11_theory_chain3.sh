#!/usr/bin/env bash
# Phase 11, agent p11-theory, chain 3 (appended): X5b, the coalitions of the random-order value implied by the measured switching
# curves for Qwen3-30B-A3B (plan: scripts/relp_p11_theory_analyze.py roplan, run after X5). One low-priority GPU job, four tasks.
# Launch detached:  setsid nohup bash scripts/relp_p11_theory_chain3.sh > logs/relp_p11_theory_chain3.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
H=/opt/dlami/nvme/hf/hub
log() { echo "$(date -u +%FT%TZ) [p11-theory/chain3] $*"; }
progress() { echo "$(date -u +%FT%TZ) [p11-theory] $*" >> logs/PROGRESS.md; }
dir=results/relp_p11/theory/ro/qwen3
for t in simple nounpp rc within_rc; do [ -f $dir/${t}_plan.parquet ] || { log "missing plan $t"; progress "FAIL X5b: missing plan $t"; exit 1; }; done
log "start qwen3"
bash scripts/gpu_queue.sh p11lo-theory-ro-qwen3 -- "$PY" scripts/relp_p11_theory_ro.py --model-key qwen3 \
  --model-dir $H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9 \
  --manifest-dir data/relp_sva/qwen3_paper_v1 --output-dir $dir >> logs/relp_p11_theory_jobs.log 2>&1
rc=$?
log "end qwen3 rc=$rc"
if [ $rc -eq 0 ]; then progress "DONE X5b random-order coalitions (Qwen3)"; else progress "FAIL X5b qwen3 rc=$rc (logs/relp_p11_theory_jobs.log)"; fi
