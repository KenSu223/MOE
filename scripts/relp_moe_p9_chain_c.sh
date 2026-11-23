#!/usr/bin/env bash
# Phase 9 chain C (docs/relp_moe_phase9_plan.md, steps 2c-2e): waits for chain A, then
#   2c IG (activations): OLMoE all 4 SVA tasks (100 pairs, N = 10, plus N = 5 for convergence on simple / nounpp);
#      Qwen3 + Mixtral simple / nounpp (60 pairs, N = 5 = MIB's setting)
#   2d / 2e held-out add-back with every Phase-9 ranking (scripts/relp_moe_p9_run.py addback), 3 models x 4 tasks
# Launch detached:  setsid nohup bash scripts/relp_moe_p9_chain_c.sh > logs/relp_moe_p9_chain_c.out 2>&1 < /dev/null &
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
declare -A CH=([qwen3]=10 [mixtral]=6 [olmoe]=20)
log() { echo "$(date -u +%FT%TZ) [relp-p9/C] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
p9() {   # p9 <key> <task> <step> <command> <args...>
  local key=$1 task=$2 st=$3 cmd=$4; shift 4
  local b=results/relp_sva_moe/$key/paper/$task dir=results/relp_sva_moe/$key/paper/$task/$st
  if complete "$dir"; then log "skip $key-$task-$st (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  log "start $key-$task-$st"
  bash scripts/gpu_queue.sh "relp-p9-$key-$task-$st" -- "$PY" scripts/relp_moe_p9_run.py "$cmd" --model-dir "${DIRS[$key]}" \
    --manifest-dir "data/relp_sva/${key}_paper_v1" --task "$task" --verification "$b/verify/verification.json" --phase7-dir "$b" \
    --output-dir "$dir" "$@" >> "logs/relp_moe_p9_jobs_${key}.log" 2>&1
  local rc=$?
  log "end $key-$task-$st rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL $key/$task/$st rc=$rc (logs/relp_moe_p9_jobs_${key}.log)"; fi
  return $rc
}
log "chain C waiting for chain A"
while pgrep -f relp_moe_p9_chain_a.sh > /dev/null; do sleep 60; done
log "chain C start"
progress "chain C start (scripts/relp_moe_p9_chain_c.sh): IG (activations) and Phase-9 add-back"
for task in simple nounpp rc within_rc; do p9 olmoe $task p9_igact igact --pairs 100 --steps 10 --chunk ${CH[olmoe]}; done
for task in simple nounpp; do p9 olmoe $task p9_igact5 igact --pairs 100 --steps 5 --chunk ${CH[olmoe]}; done
for k in qwen3 mixtral; do for task in simple nounpp; do p9 $k $task p9_igact igact --pairs 60 --steps 5 --chunk ${CH[$k]}; done; done
progress "2c IG (activations) done"
for k in olmoe qwen3 mixtral; do for task in simple nounpp rc within_rc; do p9 $k $task p9_addback addback; done; done
progress "2d / 2e Phase-9 add-back done"
[ $fail -eq 0 ] && progress "chain C DONE" || progress "chain C ended with failures (see $LOG)"
log "chain C end (fail=$fail)"
