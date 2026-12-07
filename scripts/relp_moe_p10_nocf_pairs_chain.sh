#!/usr/bin/env bash
# Phase 10 X7 part c (p10-gran, tier 2): PAIRED B2 (output language) and B3 (arithmetic operand) on Qwen3-30B-A3B, Mixtral-8x7B and
# OLMoE with the Phase-9 step-4 pipeline (scripts/relp_moe_p8_run3.py: verify -> rules -> path -> patch at the two role positions,
# discovery, denoise -> addback --nominate). Manifests: scripts/relp_moe_p10_nocf_pairs.py (build done on the CPU; scan here).
# Order (coordinator 2026-11-24): the three competence scans and the manifests first (small), then wait for the X7b chain to end
# (PROGRESS '[p10-gran] X7b chain done' or a '[p10-gran] FAIL X7b' line), then the step-4 runs. Low priority (p10lo-), resumable.
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_nocf_pairs_chain.sh > logs/relp_moe_p10_nocf_pairs_chain.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_nocf_pairs_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654)
declare -A SUB=([qwen3]=3000 [mixtral]=1500 [olmoe]=6000)
declare -A CHUNK=([qwen3]=50 [mixtral]=30 [olmoe]=100)
MODELS=${PAIRS_MODELS:-"olmoe qwen3 mixtral"}
TASKS=${PAIRS_TASKS:-"b3_arith b2_lang"}
log() { echo "$(date -u +%FT%TZ) [p10-gran/pairs] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-gran] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
log "chain start (models: $MODELS; tasks: $TASKS)"
progress "X7c chain start (scripts/relp_moe_p10_nocf_pairs_chain.sh): paired B2 language / B3 arithmetic, scans now, step-4 runs after the X7b chain"
for k in $MODELS; do
  o=results/relp_p10/nocf/paired/$k
  complete "$o" && { log "skip scan $k"; continue; }
  log "start scan $k"
  bash scripts/gpu_queue.sh "p10lo-gran-pairs-scan-$k" -- "$PY" scripts/relp_moe_p10_nocf_pairs.py scan --models $k --model-dir "${DIRS[$k]}" \
    >> logs/relp_moe_p10_nocf_pairs_jobs.log 2>&1 || { fail=1; progress "FAIL X7c scan $k"; }
  log "end scan $k"
done
"$PY" scripts/relp_moe_p10_nocf_pairs.py manifest --models $MODELS >> "$LOG" 2>&1 || { progress "FAIL X7c manifest"; exit 1; }
progress "X7c scans + manifests done (data/relp_p10/nocf/paired/<model>_<task>_v1); waiting for the X7b chain"
until grep -qE "\[p10-gran\] (X7b chain done|FAIL X7b)" logs/PROGRESS.md; do sleep 120; done
log "X7b finished; step-4 runs start"
step() {   # step <model> <task> <manifest-dir> <base-dir> <command> [extra args...]
  local model=$1 task=$2 man=$3 b=$4 cmd=$5; shift 5
  complete "$b/$cmd" && { log "skip $model/$task/$cmd (complete)"; return 0; }
  [ -e "$b/$cmd" ] && { mv "$b/$cmd" "$b/${cmd}_incomplete_$(date +%s)"; log "moved incomplete $b/$cmd aside"; }
  log "start $model-$task-$cmd"
  bash scripts/gpu_queue.sh "p10lo-gran-pairs-$model-$task-$cmd" -- "$PY" scripts/relp_moe_p8_run3.py "$cmd" --model-dir "${DIRS[$model]}" \
    --manifest-dir "$man" --task "$task" --base-dir "$b" --sub-rows "${SUB[$model]}" "$@" >> logs/relp_moe_p10_nocf_pairs_jobs.log 2>&1
  local rc=$?
  log "end $model-$task-$cmd rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL X7c $model/$task/$cmd rc=$rc (logs/relp_moe_p10_nocf_pairs_jobs.log)"; fi
  return $rc
}
for model in $MODELS; do
  for task in $TASKS; do
    man=data/relp_p10/nocf/paired/${model}_${task}_v1; b=results/relp_p10/nocf/paired/$model/$task
    [ -f "$man/manifest.json" ] || { log "no manifest $model/$task"; continue; }
    step $model $task $man $b verify || continue
    step $model $task $man $b rules || continue
    step $model $task $man $b path --chunk "${CHUNK[$model]}"
    step $model $task $man $b patch --patch-splits discovery --patch-positions roles --directions denoise || continue
    step $model $task $man $b addback --nominate
    progress "X7c cell done: $model/$task"
    /home/ubuntu/MOE/.venv-analysis/bin/python scripts/relp_moe_p10_nocf_pairs_analyze.py >> logs/relp_moe_p10_nocf_pairs_jobs.log 2>&1 || log "analysis failed"
  done
done
log "chain done (failures: $fail)"
progress "X7c chain done (failures: $fail); tables results/tables/relp_moe_p10_nocf_pairs.md"
