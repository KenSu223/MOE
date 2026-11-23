#!/usr/bin/env bash
# Phase 9 chain D3: after chain D2 exits, re-run the add-back of every step-4 / stage-3 cell whose path (IG) is complete but whose
# add-back was computed without it (rankings.json lacks path_grad_rw: the path step had failed before the add-back ran).
# The old add-back is kept as addback_noig. Wait pattern avoids matching launcher shells (checks the chain's bash process only).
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
log() { echo "$(date -u +%FT%TZ) [relp-p9/D3] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
alive() { ps -eo args= | grep -E "^bash scripts/relp_moe_p9_chain_d2?\.sh" > /dev/null; }
log "chain D3 waiting for chains D / D2"
while alive; do sleep 120; done
log "chain D3 start"
fail=0
for model in qwen3 mixtral olmoe; do
  for task in l_ioi e3_e2a l_ant l_prop l_bind l_ind e1_e2a e1_a2e e3_a2e e3p3_a2e; do
    man=data/relp_p9/${model}_${task}_v1; b=results/relp_p9/$model/$task
    complete "$b/path" && complete "$b/addback" || continue
    grep -q path_grad_rw "$b/addback/rankings.json" && continue
    mv "$b/addback" "$b/addback_noig"; log "start $model-$task-addback (with IG)"
    bash scripts/gpu_queue.sh "relp-p9-$model-$task-addback" -- "$PY" scripts/relp_moe_p8_run3.py addback --model-dir "${DIRS[$model]}" \
      --manifest-dir "$man" --task "$task" --base-dir "$b" --sub-rows "${SUB[$model]}" --buf-gb 3 --nominate >> "logs/relp_moe_p9_jobs_${model}.log" 2>&1
    rc=$?; log "end $model-$task-addback rc=$rc"; [ $rc -ne 0 ] && { fail=1; progress "FAIL $model/$task/addback (D3) rc=$rc"; }
  done
done
[ $fail -eq 0 ] && progress "chain D3 DONE" || progress "chain D3 ended with failures (see $LOG)"
log "chain D3 end (fail=$fail)"
