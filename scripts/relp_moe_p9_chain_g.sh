#!/usr/bin/env bash
# Phase 9 chain G: the 10 step-4 cells whose IG path ran out of memory in chains D2 / F2 (all length buckets of a long WinoGrande /
# IOI task in one lockstep pass). Path now runs 2 length buckets per pass (--bucket-batch 2; identical scores up to 1e-6), then the
# remaining steps: Mixtral (patch / neurons done) add-back; dense models (through the adapter) role grid, add-back, neurons, neuron patches.
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
AD=scripts/relp_dense_verify.py
LOG=logs/relp_moe_p9_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [qwen3_4b]=$H/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da)
declare -A CHUNK=([mixtral]=15 [qwen3_4b]=25 [mistral7b]=25)
declare -A SUB=([mixtral]=700 [qwen3_4b]=1500 [mistral7b]=1500)
log() { echo "$(date -u +%FT%TZ) [relp-p9/G] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
job() {  # job <key> <task> <sub> <script-or-runner> <args...>
  local k=$1 task=$2 sub=$3 tool=$4; shift 4
  local b=results/relp_p9/$k/$task
  complete "$b/$sub" && return 0
  [ -e "$b/$sub" ] && { mv "$b/$sub" "$b/${sub}_incomplete_$(date +%s)"; log "moved incomplete $b/$sub aside"; }
  log "start $k-$task-$sub"
  if [ "$k" = mixtral ]; then
    bash scripts/gpu_queue.sh "relp-p9-$k-$task-$sub" -- "$PY" "scripts/$tool.py" "$@" >> "logs/relp_moe_p9_jobs_${k}.log" 2>&1
  else
    bash scripts/gpu_queue.sh "relp-p9-$k-$task-$sub" -- "$PY" "$AD" --runner "$tool" "$@" >> "logs/relp_moe_p9_jobs_${k}.log" 2>&1
  fi
  local rc=$?; log "end $k-$task-$sub rc=$rc"
  [ $rc -ne 0 ] && { fail=1; progress "FAIL $k/$task/$sub rc=$rc (G)"; }
  return $rc
}
log "chain G start"
progress "chain G start (scripts/relp_moe_p9_chain_g.sh): 10 step-4 cells whose IG path OOMed, path with --bucket-batch 2"
for cell in mixtral:e3_e2a mixtral:e3_a2e mixtral:e3p3_a2e qwen3_4b:e3_e2a qwen3_4b:e3_a2e qwen3_4b:e3p3_a2e \
            mistral7b:l_ioi mistral7b:e3_e2a mistral7b:e3_a2e mistral7b:e3p3_a2e; do
  k=${cell%%:*}; task=${cell##*:}
  C=(--model-dir "${DIRS[$k]}" --manifest-dir "data/relp_p9/${k}_${task}_v1" --task "$task" --base-dir "results/relp_p9/$k/$task" --sub-rows "${SUB[$k]}")
  job $k $task path relp_moe_p8_run3 path "${C[@]}" --chunk "${CHUNK[$k]}" --bucket-batch 2 || continue
  job $k $task patch relp_moe_p8_run3 patch "${C[@]}" --patch-splits discovery --patch-positions roles --directions denoise --buf-gb 3 || continue
  job $k $task addback relp_moe_p8_run3 addback "${C[@]}" --nominate --buf-gb 3
  C4=("${C[@]:0:8}")
  job $k $task neurons relp_moe_p9_run4 neurons "${C4[@]}"
  job $k $task neuronpatch relp_moe_p9_run4 neuronpatch "${C4[@]}"
  progress "step 4 cell done (G): $k/$task"
done
[ $fail -eq 0 ] && progress "chain G DONE" || progress "chain G ended with failures (see $LOG)"
log "chain G end (fail=$fail)"
