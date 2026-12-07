#!/usr/bin/env bash
# Phase 10 X5 (p10-llama), part 1: our SVA pipeline on Llama-3.1-8B (base), as Phase-9 chain F ran it for qwen3_4b / mistral7b,
# through the Llama runner adapter scripts/relp_p10_llama_engine.py (= scripts/relp_dense_verify.py + Llama dispatch).
#  stage verify (4 tasks)  -> PROGRESS "[p10-llama] DONE X5 verify"
#  per task: RelP scores (zero / mean_q_routed; whole-MLP budgets <= L), validation / test (neurons, layer-position MLPs, whole
#    MLPs), endpointB, exhaustive grid (patch_full), noise repeats, probe, rules, IG paths (8 steps, both forms), Phase-9 add-back
#    (four interventions)  -> "[p10-llama] DONE X5 addback" when all four add-backs exist
#  per task: Phase-8 neuron stage (top-1000 RelP neurons + matched random + the top unit's neurons, exact single-neuron patches)
#    -> "[p10-llama] DONE X5 neurons"
# Resumable: complete steps are skipped; incomplete dirs are moved aside. One GPU job per stage and task (scripts/gpu_queue.sh).
# Launch detached:  setsid nohup bash scripts/relp_p10_llama_chain.sh > logs/relp_p10_llama_chain.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
AD=scripts/relp_p10_llama_engine.py
LOG=logs/relp_p10_llama_chain.log
K=llama31_8b
MD=/opt/dlami/nvme/hf/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f
TASKS=${P10L_TASKS:-"simple nounpp rc within_rc"}
log() { echo "$(date -u +%FT%TZ) [p10-llama/chain] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-llama] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
job() {  # job <name> <outdir> <runner> <args...>
  local name=$1 dir=$2 runner=$3; shift 3
  if complete "$dir"; then log "skip $name (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  mkdir -p "$(dirname "$dir")"
  log "start $name"
  bash scripts/gpu_queue.sh "p10-llama-$name" -- "$PY" "$AD" --runner "$runner" "$@" --output-dir "$dir" >> logs/relp_p10_llama_jobs.log 2>&1
  local rc=$?
  log "end $name rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL X5 $name rc=$rc (logs/relp_p10_llama_jobs.log)"; fi
  return $rc
}
log "chain start ($TASKS)"
vfail=0
for task in $TASKS; do
  b=results/relp_sva_moe/$K/paper/$task
  job "$task-verify" "$b/verify" relp_sva_moe_run verify --model-dir "$MD" --manifest-dir data/relp_sva/${K}_paper_v1 --task $task || vfail=1
done
if [ $vfail -eq 0 ]; then progress "DONE X5 verify (Llama-3.1-8B, 4 SVA tasks, results/relp_sva_moe/$K/paper/*/verify)"
else progress "FAIL X5 verify (see $LOG)"; fi
for task in $TASKS; do
  b=results/relp_sva_moe/$K/paper/$task; C=(--model-dir "$MD" --manifest-dir data/relp_sva/${K}_paper_v1 --task $task)
  complete "$b/verify" || { log "no passed verify for $task; skipped"; continue; }
  V=(--verification "$b/verify/verification.json")
  job "$task-score_zero" "$b/score_zero" relp_sva_moe_run score "${C[@]}" "${V[@]}" --mode paired --pool non_special --baseline zero --expert-budgets 1 2 5 10 20 || continue
  job "$task-score_mean" "$b/score_mean" relp_sva_moe_run score "${C[@]}" "${V[@]}" --mode paired --pool non_special --baseline mean_q_routed --reuse-scores "$b/score_zero" --expert-budgets 1 2 5 10 20
  job "$task-validation" "$b/validation" relp_sva_moe_run evaluate-multi "${C[@]}" "${V[@]}" --split validation --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions
  job "$task-test" "$b/test" relp_sva_moe_run evaluate-multi "${C[@]}" "${V[@]}" --split test --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions
  job "$task-endpointB" "$b/score_endpointB" relp_moe_compare_run endpointB "${C[@]}" "${V[@]}" || continue
  job "$task-patch_full" "$b/patch_full" relp_moe_compare_run patch "${C[@]}" "${V[@]}" || continue
  job "$task-noise" "$b/p8_noise" relp_moe_compare_run patch "${C[@]}" "${V[@]}" --splits discovery --max-rows 40
  P8=(--phase7-dir "$b" --sub-rows 3000)
  job "$task-probe" "$b/p8_probe" relp_moe_p8_run probe "${C[@]}" "${V[@]}" "${P8[@]}" || continue
  job "$task-rules" "$b/p8_rules" relp_moe_p8_run rules "${C[@]}" "${V[@]}" "${P8[@]}"
  job "$task-path" "$b/p8_path" relp_moe_p8_run path "${C[@]}" "${V[@]}" "${P8[@]}" --path-variants relp grad_rw grad --path-form both
  job "$task-addback" "$b/p9_addback" relp_moe_p9_run addback "${C[@]}" "${V[@]}" --phase7-dir "$b"
  progress "X5 SVA pipeline done: $K/$task"
done
nab=0; for task in $TASKS; do complete results/relp_sva_moe/$K/paper/$task/p9_addback && nab=$((nab+1)); done
[ $nab -eq 4 ] && progress "DONE X5 addback (Llama-3.1-8B held-out add-back, 4 SVA tasks, results/relp_sva_moe/$K/paper/*/p9_addback)"
for task in $TASKS; do
  b=results/relp_sva_moe/$K/paper/$task; C=(--model-dir "$MD" --manifest-dir data/relp_sva/${K}_paper_v1 --task $task)
  complete "$b/patch_full" && complete "$b/score_zero" || continue
  job "$task-neuron" "$b/p8_neuron" relp_moe_p8_run neuron "${C[@]}" --verification "$b/verify/verification.json" --phase7-dir "$b" --sub-rows 3000
done
nn=0; for task in $TASKS; do complete results/relp_sva_moe/$K/paper/$task/p8_neuron && nn=$((nn+1)); done
[ $nn -eq 4 ] && progress "DONE X5 neurons (single-neuron patches, 4 SVA tasks)"
[ $fail -eq 0 ] && progress "DONE X5 chain (part 1, our pipeline; 0 failures)" || progress "FAIL X5 chain part 1 ended with failures (see $LOG)"
log "chain end (fail=$fail)"
