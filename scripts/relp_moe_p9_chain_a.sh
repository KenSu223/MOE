#!/usr/bin/env bash
# Phase 9 chain A (docs/relp_moe_phase9_plan.md):
#   3a OLMoE-1B-7B, bf16: the full Phase-7 + Phase-8 SVA pipeline (paper profile, 4 tasks); IG paths with the Phase-9 variants
#   3b OLMoE fp32 on simple + nounpp: verify, endpointB, exhaustive grid, noise repeats, probe, rules (noise-floor test)
#   2a / 2b Qwen3 + Mixtral-8x7B: IG over the inputs on all 4 tasks with variants relp, relp_rw, grad_rw (= IG), grad (frozen-router
#           path), both forms (path integral + standard EAP-IG-inputs), 8 steps -> p9_path8; 16 / 32 steps on simple + nounpp.
# Every GPU job through gpu_queue.sh; complete steps (run_meta status complete) are skipped, incomplete ones moved aside.
# Launch detached:  setsid nohup bash scripts/relp_moe_p9_chain_a.sh > logs/relp_moe_p9_chain_a.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p9_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [olmoe_fp32]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654)
declare -A MAN=([qwen3]=qwen3 [mixtral]=mixtral [olmoe]=olmoe [olmoe_fp32]=olmoe)
declare -A DT=([qwen3]=bfloat16 [mixtral]=bfloat16 [olmoe]=bfloat16 [olmoe_fp32]=float32)
declare -A SUB=([qwen3]=3000 [mixtral]=1500 [olmoe]=6000 [olmoe_fp32]=3000)
log() { echo "$(date -u +%FT%TZ) [relp-p9/A] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
job() {  # job <key> <name> <outdir> <script> <args...>
  local key=$1 name=$2 dir=$3 script=$4; shift 4
  if complete "$dir"; then log "skip $name (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  mkdir -p "$(dirname "$dir")"
  log "start $name"
  bash scripts/gpu_queue.sh "relp-p9-$name" -- "$PY" "$script" "$@" --output-dir "$dir" >> "logs/relp_moe_p9_jobs_${key}.log" 2>&1
  local rc=$?
  log "end $name rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL $name rc=$rc (logs/relp_moe_p9_jobs_${key}.log)"; fi
  return $rc
}
base() { echo "results/relp_sva_moe/$1/paper/$2"; }
c7() { echo "--model-dir ${DIRS[$1]} --manifest-dir data/relp_sva/${MAN[$1]}_paper_v1 --task $2 --dtype ${DT[$1]}"; }
p7() {   # p7 <key> <task> <step> <command> <args...>   (scripts/relp_sva_moe_run.py)
  local key=$1 task=$2 st=$3 cmd=$4; shift 4; local b; b=$(base "$key" "$task")
  local v=(); [ "$cmd" != verify ] && v=(--verification "$b/verify/verification.json")
  job "$key" "$key-$task-$st" "$b/$st" scripts/relp_sva_moe_run.py "$cmd" $(c7 "$key" "$task") "${v[@]}" "$@"
}
cmp() {  # cmp <key> <task> <step> <command> <args...>   (scripts/relp_moe_compare_run.py)
  local key=$1 task=$2 st=$3 cmd=$4; shift 4; local b; b=$(base "$key" "$task")
  job "$key" "$key-$task-$st" "$b/$st" scripts/relp_moe_compare_run.py "$cmd" $(c7 "$key" "$task") \
    --verification "$b/verify/verification.json" "$@"
}
p8() {   # p8 <key> <task> <step> <command> <args...>   (scripts/relp_moe_p8_run.py)
  local key=$1 task=$2 st=$3 cmd=$4; shift 4; local b; b=$(base "$key" "$task")
  job "$key" "$key-$task-$st" "$b/$st" scripts/relp_moe_p8_run.py "$cmd" $(c7 "$key" "$task") \
    --verification "$b/verify/verification.json" --phase7-dir "$b" --sub-rows "${SUB[$key]}" "$@"
}
VARS=(--path-variants relp relp_rw grad_rw grad --path-form both)

log "chain A start"
progress "chain A start (scripts/relp_moe_p9_chain_a.sh): OLMoE bf16 pipeline, OLMoE fp32 noise test, IG over the inputs for Qwen3 / Mixtral"
# ---- 3a: OLMoE bf16 ----
for task in simple nounpp rc within_rc; do
  k=olmoe; b=$(base $k $task)
  p7 $k $task verify verify || continue
  p7 $k $task score_zero score --mode paired --pool non_special --baseline zero || continue
  p7 $k $task score_mean score --mode paired --pool non_special --baseline mean_q_routed --reuse-scores "$b/score_zero"
  p7 $k $task validation evaluate-multi --split validation --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions
  p7 $k $task test evaluate-multi --split test --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions
  cmp $k $task score_endpointB endpointB || continue
  cmp $k $task patch_full patch || continue
  cmp $k $task p8_noise patch --splits discovery --max-rows 40
  p8 $k $task p8_probe probe || continue
  p8 $k $task p8_rules rules
  p8 $k $task p8_path path "${VARS[@]}"
  p8 $k $task p8_freeze freeze
  p8 $k $task p8_neuron neuron
  p8 $k $task p8_addback addback --rw-variant relp_rw
  progress "3a OLMoE bf16 pipeline done for $task"
done
# ---- 3b: OLMoE fp32 (noise floor) ----
for task in simple nounpp; do
  k=olmoe_fp32
  p7 $k $task verify verify || continue
  cmp $k $task score_endpointB endpointB || continue
  cmp $k $task patch_full patch || continue
  cmp $k $task p8_noise patch --splits discovery --max-rows 40
  p8 $k $task p8_probe probe || continue
  p8 $k $task p8_rules rules
  progress "3b OLMoE fp32 done for $task"
done
# ---- 2a / 2b: IG over the inputs, Qwen3 + Mixtral ----
for k in qwen3 mixtral; do
  for task in simple nounpp rc within_rc; do p8 $k $task p9_path8 path "${VARS[@]}" --path-steps 8; done
  for task in simple nounpp; do
    p8 $k $task p9_path16 path --path-variants relp grad_rw grad --path-form both --path-steps 16 --chunk 50
    p8 $k $task p9_path32 path --path-variants relp grad_rw grad --path-form both --path-steps 32 --chunk 25
  done
  progress "2a / 2b IG paths done for $k"
done
[ $fail -eq 0 ] && progress "chain A DONE" || progress "chain A ended with failures (see $LOG)"
log "chain A end (fail=$fail)"
