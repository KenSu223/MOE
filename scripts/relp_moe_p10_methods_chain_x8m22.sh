#!/usr/bin/env bash
# Phase 10, agent p10-methods: X8 on Mixtral-8x22B (the only part of the brief that needs its weights; the checkpoint is
# deleted after the DONE line). Per SVA task: exact patches of every subset of the experts routed at the subject token in
# layers 0-2 (40 discovery pairs; 2^n subsets, n = 6-9), then IG over the activations at layers 0-2 (10 steps, both endpoint
# conventions, rules grad_rw = Marks et al. and relp = the authors' hybrid). Resumable (complete run dirs are skipped).
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_methods_chain_x8m22.sh > logs/relp_moe_p10_methods_chain_x8m22.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_methods_chain.log
KEY=mixtral22
DIR=/opt/dlami/nvme/hf/hub/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2
log() { echo "$(date -u +%FT%TZ) [p10-methods/x8m22] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-methods] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
run() {   # run <task> <sub> <command> <args...>
  local task=$1 sub=$2 cmd=$3; shift 3
  local b=results/relp_sva_moe/$KEY/paper/$task dir=results/relp_sva_moe/$KEY/paper/$task/$sub
  if complete "$dir"; then log "skip $task/$sub (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  log "start $task/$sub"
  bash scripts/gpu_queue.sh "p10-methods-$sub-$KEY-$task" -- "$PY" scripts/relp_moe_p10_methods_run.py "$cmd" --model-dir "$DIR" \
    --manifest-dir "data/relp_sva/${KEY}_paper_v1" --task "$task" --verification "$b/verify/verification.json" --phase7-dir "$b" \
    --output-dir "$dir" "$@" >> "logs/relp_moe_p10_methods_jobs_${KEY}.log" 2>&1
  local rc=$?
  log "end $task/$sub rc=$rc"
  return $rc
}
log "chain start"
for task in simple nounpp rc within_rc; do
  run $task p10_x8 x8 --pairs 40 --layers 0 1 2 --max-exact 10 || { fail=1; progress "FAIL X8 $KEY/$task x8 (logs/relp_moe_p10_methods_jobs_${KEY}.log)"; }
done
for task in simple nounpp rc within_rc; do
  if ! run $task p10_igact_l02 igact --pairs 40 --layers 0 1 2 --steps 10 --variants grad_rw relp --chunk 40; then
    log "retry $task igact with chunk 10"
    run $task p10_igact_l02 igact --pairs 40 --layers 0 1 2 --steps 10 --variants grad_rw relp --chunk 10 || { fail=1; progress "FAIL X8 $KEY/$task igact_l02"; }
  fi
done
if [ $fail -eq 0 ]; then
  progress "DONE X8 mixtral22"
else
  progress "X8 mixtral22 chain ended with failures (see $LOG); GPU part NOT complete, checkpoint still needed"
fi
log "chain end (fail=$fail)"
