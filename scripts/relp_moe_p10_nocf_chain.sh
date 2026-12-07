#!/usr/bin/env bash
# Phase 10 X7 part a (p10-gran, tier 2): Arora et al.'s UNPAIRED RelP on SVA, i.e. attribution without a counterfactual (zero
# baseline for the attribution: q_A * beta_A on the clean sentence alone; metric logit(target) - logit(foil)), scored and evaluated
# with the Phase-7 protocol runner (scripts/relp_sva_moe_run.py, unchanged; dense models through scripts/relp_dense_verify.py) on
# the same held-out tests as the paired list (keep / remove under zero and mean ablation, noise / denoise).
# Output: results/relp_p10/nocf/sva/<model>/<task>/{score_unpaired_zero,score_unpaired_mean,validation,test}.
# Mixtral-8x22B: scores for all four tasks, held-out tests for simple only (the paired tests of the other three ran out of memory).
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_nocf_chain.sh > logs/relp_moe_p10_nocf_chain.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_nocf_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [mixtral22]=$H/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2
  [qwen3_4b]=$H/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da)
MODELS=${NOCF_MODELS:-"olmoe qwen3 mixtral qwen3_4b mistral7b mixtral22"}
TASKS=${NOCF_TASKS:-"simple nounpp rc within_rc"}
log() { echo "$(date -u +%FT%TZ) [p10-gran/nocf] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-gran] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
job() {  # job <model> <name> <outdir> <args...>
  local k=$1 name=$2 dir=$3; shift 3
  if complete "$dir"; then log "skip $name (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  mkdir -p "$(dirname "$dir")"
  local runner=(scripts/relp_sva_moe_run.py)
  case $k in qwen3_4b|mistral7b) runner=(scripts/relp_dense_verify.py --runner relp_sva_moe_run);; esac
  log "start $name"
  bash scripts/gpu_queue.sh "p10lo-gran-nocf-$name" -- "$PY" "${runner[@]}" "$@" --output-dir "$dir" >> logs/relp_moe_p10_nocf_jobs.log 2>&1
  local rc=$?
  log "end $name rc=$rc"
  [ $rc -ne 0 ] && { fail=1; progress "FAIL nocf $name rc=$rc (logs/relp_moe_p10_nocf_jobs.log)"; }
  return $rc
}
log "chain start (models: $MODELS; tasks: $TASKS)"
progress "X7a chain start (scripts/relp_moe_p10_nocf_chain.sh): unpaired RelP on SVA + held-out tests, six models"
for k in $MODELS; do
  [ -d "${DIRS[$k]}" ] || { log "SKIP $k: checkpoint missing"; progress "X7a skipped $k (checkpoint not on the NVMe)"; continue; }
  for task in $TASKS; do
    b=results/relp_sva_moe/$k/paper/$task; o=results/relp_p10/nocf/sva/$k/$task
    C=(--model-dir "${DIRS[$k]}" --manifest-dir data/relp_sva/${k}_paper_v1 --task $task --verification "$b/verify/verification.json")
    EB=(); case $k in qwen3_4b|mistral7b) EB=(--expert-budgets 1 2 5 10 20);; esac
    job $k "$k-$task-score0" "$o/score_unpaired_zero" score "${C[@]}" --mode unpaired --pool non_special --baseline zero "${EB[@]}" || continue
    if [ "$k" = mixtral22 ] && [ "$task" != simple ]; then continue; fi
    job $k "$k-$task-scorem" "$o/score_unpaired_mean" score "${C[@]}" --mode unpaired --pool non_special --baseline mean_q_routed \
      --reuse-scores "$o/score_unpaired_zero" "${EB[@]}" || continue
    for split in validation test; do
      job $k "$k-$task-$split" "$o/$split" evaluate-multi "${C[@]}" --split $split \
        --score-dirs "$o/score_unpaired_zero" "$o/score_unpaired_mean" --units neuron expert_position expert_all_positions
    done
    progress "X7a cell done: $k/$task"
  done
done
log "chain done (failures: $fail)"
progress "X7a chain done (failures: $fail)"
