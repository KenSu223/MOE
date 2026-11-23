#!/usr/bin/env bash
# Phase 9 chain D2 = chain D re-run after chain D exits with smaller buffers (--buf-gb 3, half the sub-rows; OOM fix for long WinoGrande prompts; complete steps skipped). Original header:
# Phase 9 chain D (docs/relp_moe_phase9_plan.md, step 4a / 4b): the 10 new tasks (manifests data/relp_p9/<model>_<task>_v1, agent
# p9-data) for the MoE models, with the stage-3 runner scripts/relp_moe_p8_run3.py:
#   verify -> rules (relp, grad, grad_rw, relp_nohalf, relp_rw) -> path (IG over the inputs: relp, relp_rw, grad_rw; 8 steps)
#   -> patch (exhaustive grid at the two role positions, discovery only, denoise; = the cross-task map's measurements)
#   -> addback (held-out rescue / disruption under RelP, IG, exact, Lu, random and nominate-then-patch rankings)
# then the nominate-then-patch add-back for the stage-3 cells (CounterFact, two-hop) into <base>/p9_addback.
# Launch detached:  setsid nohup bash scripts/relp_moe_p9_chain_d.sh > logs/relp_moe_p9_chain_d.out 2>&1 < /dev/null &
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
declare -A SUB=([qwen3]=1500 [mixtral]=700 [olmoe]=3000)
declare -A CHUNK=([qwen3]=25 [mixtral]=15 [olmoe]=50)
MODELS=${P9D_MODELS:-"qwen3 mixtral olmoe"}
TASKS=${P9D_TASKS:-"l_ioi e3_e2a l_ant l_prop l_bind l_ind e1_e2a e1_a2e e3_a2e e3p3_a2e"}
log() { echo "$(date -u +%FT%TZ) [relp-p9/D2] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
step() {   # step <model> <task> <manifest-dir> <base-dir> <command> [extra args...]   (output = <base>/<command> or --out-sub)
  local model=$1 task=$2 man=$3 b=$4 cmd=$5; shift 5
  local sub=$cmd; for x in "$@"; do [ "${prev:-}" = "--out-sub" ] && sub=$x; prev=$x; done; prev=
  complete "$b/$sub" && { log "skip $model/$task/$sub (complete)"; return 0; }
  [ -e "$b/$sub" ] && { mv "$b/$sub" "$b/${sub}_incomplete_$(date +%s)"; log "moved incomplete $b/$sub aside"; }
  log "start $model-$task-$sub"
  bash scripts/gpu_queue.sh "relp-p9-$model-$task-$sub" -- "$PY" scripts/relp_moe_p8_run3.py "$cmd" --model-dir "${DIRS[$model]}" \
    --manifest-dir "$man" --task "$task" --base-dir "$b" --sub-rows "${SUB[$model]}" --buf-gb 3 "$@" >> "logs/relp_moe_p9_jobs_${model}.log" 2>&1
  local rc=$?
  log "end $model-$task-$sub rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL $model/$task/$sub rc=$rc (logs/relp_moe_p9_jobs_${model}.log)"; fi
  return $rc
}
log "chain D2 waiting for chain D"; while pgrep -f "bash scripts/relp_moe_p9_chain_d.sh" > /dev/null; do sleep 120; done; log "chain D2 start (models: $MODELS; tasks: $TASKS)"
progress "chain D2 start (scripts/relp_moe_p9_chain_d2.sh; re-runs failed chain-D steps with --buf-gb 3): step-4 tasks for [$MODELS]"
for model in $MODELS; do
  for task in $TASKS; do
    man=data/relp_p9/${model}_${task}_v1; b=results/relp_p9/$model/$task
    [ -f "$man/manifest.json" ] || { log "no manifest for $model/$task (skipped by p9-data)"; continue; }
    step $model $task $man $b verify || { progress "VERIFY FAILED $model/$task"; continue; }
    step $model $task $man $b rules || continue
    step $model $task $man $b path --chunk "${CHUNK[$model]}"
    step $model $task $man $b patch --patch-splits discovery --patch-positions roles --directions denoise || continue
    step $model $task $man $b addback --nominate
    progress "step 4 cell done (D2): $model/$task"
  done
done
for model in qwen3 mixtral; do for task in counterfact twohop; do
  step $model $task data/relp_p8/${model}_${task}_v1 results/relp_p8/$model/$task addback --nominate --out-sub p9_addback
done; done
[ $fail -eq 0 ] && progress "chain D2 DONE" || progress "chain D2 ended with failures (see $LOG)"
log "chain D2 end (fail=$fail)"
