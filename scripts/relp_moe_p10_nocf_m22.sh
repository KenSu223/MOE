#!/usr/bin/env bash
# Phase 10 X7 part a, Mixtral-8x22B only (p10-gran): split out of scripts/relp_moe_p10_nocf_chain.sh so that it runs before the
# 8x22B checkpoint is deleted (coordinator, 2026-11-24). Normal-priority job names (p10-gran-...). Scores for all four SVA tasks,
# held-out tests for simple only (as in the chain). Same runner and arguments as the chain.
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_nocf_chain.log
D=/opt/dlami/nvme/hf/hub/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2
log() { echo "$(date -u +%FT%TZ) [p10-gran/nocf-m22] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-gran] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
job() {
  local name=$1 dir=$2; shift 2
  if complete "$dir"; then log "skip $name (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; fi
  mkdir -p "$(dirname "$dir")"
  log "start $name"
  bash scripts/gpu_queue.sh "p10-gran-nocf-m22-$name" -- "$PY" scripts/relp_sva_moe_run.py "$@" --output-dir "$dir" >> logs/relp_moe_p10_nocf_jobs.log 2>&1
  local rc=$?
  log "end $name rc=$rc"
  [ $rc -ne 0 ] && { fail=1; progress "FAIL nocf mixtral22 $name rc=$rc (logs/relp_moe_p10_nocf_jobs.log)"; }
  return $rc
}
for task in simple nounpp rc within_rc; do
  b=results/relp_sva_moe/mixtral22/paper/$task; o=results/relp_p10/nocf/sva/mixtral22/$task
  C=(--model-dir "$D" --manifest-dir data/relp_sva/mixtral22_paper_v1 --task $task --verification "$b/verify/verification.json")
  job "$task-score0" "$o/score_unpaired_zero" score "${C[@]}" --mode unpaired --pool non_special --baseline zero || continue
  [ "$task" = simple ] || continue
  job "$task-scorem" "$o/score_unpaired_mean" score "${C[@]}" --mode unpaired --pool non_special --baseline mean_q_routed --reuse-scores "$o/score_unpaired_zero" || continue
  for split in validation test; do
    job "$task-$split" "$o/$split" evaluate-multi "${C[@]}" --split $split --score-dirs "$o/score_unpaired_zero" "$o/score_unpaired_mean" --units neuron expert_position expert_all_positions
  done
done
log "mixtral22 done (failures: $fail)"
if [ $fail = 0 ]; then progress "DONE mixtral22 all (nocf mixtral22: unpaired scores x 4 tasks + simple held-out tests complete; no 8x22B work of p10-gran remains)"; else progress "mixtral22 nocf ended with failures; see logs/relp_moe_p10_nocf_jobs.log"; fi
