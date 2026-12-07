#!/usr/bin/env bash
# Phase 10 X9 (p10-gran, tier 2): held-out add-back with POSITION-FREE experts on SVA (scripts/relp_moe_p10_posfree_run.py).
# One GPU job per (model, task), low priority (p10lo-), resumable (complete runs are skipped). First job: OLMoE smoke (4 rows).
# The non-SVA tasks (CounterFact, IOI, WinoGrande e->a, ...) already have position-free ('all') add-back from Phase 9
# (results/relp_p{8,9}/<model>/<task>/{p9_addback,addback}); they are analysed on the CPU, no GPU needed.
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_posfree_chain.sh > logs/relp_moe_p10_posfree_chain.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_posfree_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [mixtral22]=$H/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2)
MODELS=${X9_MODELS:-"olmoe qwen3 mixtral mixtral22"}
TASKS=${X9_TASKS:-"simple nounpp rc within_rc"}
SMOKE=/tmp/claude-1000/-home-ubuntu-MOE/61769e71-ece8-4768-95a4-78ce5a685d2a/scratchpad/x9_smoke_olmoe_chain
log() { echo "$(date -u +%FT%TZ) [p10-gran/x9] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-gran] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
run() {  # run <model> <task> <outdir> [extra args]
  local k=$1 task=$2 out=$3; shift 3
  local b=results/relp_sva_moe/$k/paper/$task
  if complete "$out"; then log "skip $k/$task (complete)"; return 0; fi
  if [ ! -d "${DIRS[$k]}" ]; then log "SKIP $k/$task: checkpoint missing"; progress "X9 skipped $k/$task (checkpoint not on the NVMe)"; return 0; fi
  log "start $k/$task -> $out"
  bash scripts/gpu_queue.sh "p10lo-gran-x9-$k-$task" -- "$PY" scripts/relp_moe_p10_posfree_run.py \
    --model-dir "${DIRS[$k]}" --manifest-dir data/relp_sva/${k}_paper_v1 --task $task \
    --verification "$b/verify/verification.json" --phase7-dir "$b" --output-dir "$out" "$@" >> logs/relp_moe_p10_posfree_jobs.log 2>&1
  local rc=$?
  log "end $k/$task rc=$rc"
  [ $rc -ne 0 ] && { fail=1; progress "FAIL X9 $k/$task rc=$rc (logs/relp_moe_p10_posfree_jobs.log)"; }
  return $rc
}
log "chain start (models: $MODELS; tasks: $TASKS)"
progress "X9 chain start (scripts/relp_moe_p10_posfree_chain.sh): position-free SVA add-back, OLMoE smoke first"
run olmoe nounpp "$SMOKE" --max-rows 4 || { progress "FAIL X9 smoke; chain stopped"; log "smoke failed; stop"; exit 1; }
for k in $MODELS; do
  for task in $TASKS; do
    run $k $task results/relp_p10/posfree/$k/$task
  done
  progress "X9 model done: $k"
done
log "chain done (failures: $fail)"
progress "X9 chain done (failures: $fail)"
