#!/usr/bin/env bash
# Phase 9 chain F2: after chain F exits, complete the dense step-4 cells whose path (IG) OOMed at the default --chunk 100 (all length
# buckets run concurrently in lockstep): path with --chunk 25, then role grid, add-back (nominate / signed), neurons, neuron patches.
# Complete steps are skipped. Waits on the chain's own bash process only (not on launcher shells).
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
AD=scripts/relp_dense_verify.py
LOG=logs/relp_moe_p9_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [qwen3_4b]=$H/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da)
log() { echo "$(date -u +%FT%TZ) [relp-p9/F2] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
job() {  # job <key> <name> <base> <cmd-dir> <runner> <args...>
  local key=$1 name=$2 b=$3 sub=$4 runner=$5; shift 5
  complete "$b/$sub" && return 0
  [ -e "$b/$sub" ] && { mv "$b/$sub" "$b/${sub}_incomplete_$(date +%s)"; log "moved incomplete $b/$sub aside"; }
  log "start $name"
  bash scripts/gpu_queue.sh "relp-p9-$name" -- "$PY" "$AD" --runner "$runner" "$@" >> "logs/relp_moe_p9_jobs_${key}.log" 2>&1
  local rc=$?; log "end $name rc=$rc"
  [ $rc -ne 0 ] && { fail=1; progress "FAIL $name rc=$rc (F2)"; }
  return $rc
}
log "chain F2 waiting for chain F"
while ps -eo args= | grep -E "^bash scripts/relp_moe_p9_chain_f\.sh" > /dev/null; do sleep 120; done
log "chain F2 start"
progress "chain F2 start (scripts/relp_moe_p9_chain_f2.sh): dense step-4 cells with path --chunk 25"
for k in qwen3_4b mistral7b; do
  for task in l_ioi e3_e2a l_ant l_prop l_bind l_ind e1_e2a e1_a2e e3_a2e e3p3_a2e; do
    man=data/relp_p9/${k}_${task}_v1; b=results/relp_p9/$k/$task
    [ -f "$man/manifest.json" ] && complete "$b/verify" && complete "$b/rules" || continue
    C=(--model-dir "${DIRS[$k]}" --manifest-dir "$man" --task $task --base-dir "$b")
    job $k "$k-$task-path" "$b" path relp_moe_p8_run3 path "${C[@]}" --chunk 25 || continue
    job $k "$k-$task-patch" "$b" patch relp_moe_p8_run3 patch "${C[@]}" --patch-splits discovery --patch-positions roles --directions denoise --buf-gb 3 || continue
    job $k "$k-$task-addback" "$b" addback relp_moe_p8_run3 addback "${C[@]}" --nominate
    job $k "$k-$task-neurons" "$b" neurons relp_moe_p9_run4 neurons "${C[@]}"
    job $k "$k-$task-neuronpatch" "$b" neuronpatch relp_moe_p9_run4 neuronpatch "${C[@]}"
    progress "4d dense step-4 cell done (F2): $k/$task"
  done
done
[ $fail -eq 0 ] && progress "chain F2 DONE" || progress "chain F2 ended with failures (see $LOG)"
log "chain F2 end (fail=$fail)"
