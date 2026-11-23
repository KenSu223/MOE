#!/usr/bin/env bash
# Phase 9 chain E (step 4c): neuron-level RelP at the two role positions (scripts/relp_moe_p9_run4.py neurons) and single-neuron
# verification patches of each cell's top 100 + 100 matched random neurons (neuronpatch), for every step-4 cell (results/relp_p9)
# and the stage-3 cells (results/relp_p8). Each cell waits until its verify (chain D / stage 3) is complete. Low priority in the
# GPU queue (job names ^relp-p9n-, logs/gpu_queue_lowprio.txt). SVA neurons come from the Phase-7 score_endpointB aggregates.
# Launch detached:  setsid nohup bash scripts/relp_moe_p9_chain_e.sh > logs/relp_moe_p9_chain_e.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p9_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654)
declare -A SUB=([qwen3]=3000 [mixtral]=1500 [olmoe]=6000)
MODELS=${P9E_MODELS:-"qwen3 mixtral olmoe"}
TASKS=${P9E_TASKS:-"counterfact twohop l_ioi e3_e2a l_ant l_prop l_bind l_ind e1_e2a e1_a2e e3_a2e e3p3_a2e"}
log() { echo "$(date -u +%FT%TZ) [relp-p9/E] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
step() {  # step <model> <task> <man> <base> <command> [args]
  local model=$1 task=$2 man=$3 b=$4 cmd=$5; shift 5
  complete "$b/$cmd" && { log "skip $model/$task/$cmd (complete)"; return 0; }
  [ -e "$b/$cmd" ] && { mv "$b/$cmd" "$b/${cmd}_incomplete_$(date +%s)"; log "moved incomplete $b/$cmd aside"; }
  log "start $model-$task-$cmd"
  bash scripts/gpu_queue.sh "relp-p9n-$model-$task-$cmd" -- "$PY" scripts/relp_moe_p9_run4.py "$cmd" --model-dir "${DIRS[$model]}" \
    --manifest-dir "$man" --task "$task" --base-dir "$b" --sub-rows "${SUB[$model]}" "$@" >> "logs/relp_moe_p9_jobs_${model}.log" 2>&1
  local rc=$?
  log "end $model-$task-$cmd rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL $model/$task/$cmd rc=$rc (logs/relp_moe_p9_jobs_${model}.log)"; fi
  return $rc
}
log "chain E start"
progress "chain E start (scripts/relp_moe_p9_chain_e.sh): neuron-level RelP + single-neuron checks for the stage-3 / step-4 cells"
for model in $MODELS; do
  for task in $TASKS; do
    case $task in counterfact|twohop) man=data/relp_p8/${model}_${task}_v1; b=results/relp_p8/$model/$task ;;
                  *) man=data/relp_p9/${model}_${task}_v1; b=results/relp_p9/$model/$task ;; esac
    [ -f "$man/manifest.json" ] || continue
    while ! complete "$b/verify"; do
      if [ -f "$b/verify/run_meta.json" ] && grep -q '"status": "failed"' "$b/verify/run_meta.json"; then break; fi
      pgrep -f relp_moe_p9_chain_d.sh > /dev/null || [ -f "$b/verify/run_meta.json" ] || break
      sleep 120
    done
    complete "$b/verify" || { log "no passed verify for $model/$task; skipped"; continue; }
    step $model $task $man $b neurons || continue
    step $model $task $man $b neuronpatch
  done
done
[ $fail -eq 0 ] && progress "chain E DONE" || progress "chain E ended with failures (see $LOG)"
log "chain E end (fail=$fail)"
