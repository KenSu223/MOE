#!/usr/bin/env bash
# Phase 9 chain F (step 4d): dense Qwen3-4B-Base and Mistral-7B-v0.1 through the dense adapter (scripts/relp_dense_verify.py).
#  SVA (4 tasks, results/relp_sva_moe/<key>/paper/<task>): verify, RelP scores (zero / mean_q_routed; whole-MLP budgets <= L),
#    validation / test (neurons, layer-position MLPs, whole MLPs), endpointB, exhaustive grid, noise repeats (no routing -> the
#    bf16 floor without routing amplification), probe, rules, IG paths, Phase-9 add-back.
#  step-4 tasks (results/relp_p9/<key>/<task>): verify, rules, path, role grid (discovery, denoise), add-back with nominate /
#    signed rankings, neuron-level RelP + single-neuron checks.
# Launch detached:  setsid nohup bash scripts/relp_moe_p9_chain_f.sh > logs/relp_moe_p9_chain_f.out 2>&1 < /dev/null &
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
MODELS=${P9F_MODELS:-"qwen3_4b mistral7b"}
STEP4=${P9F_TASKS:-"l_ioi e3_e2a l_ant l_prop l_bind l_ind e1_e2a e1_a2e e3_a2e e3p3_a2e"}
log() { echo "$(date -u +%FT%TZ) [relp-p9/F] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
job() {  # job <key> <name> <outdir|-> <runner> <args...>   (outdir '-' = the runner manages its own output dir)
  local key=$1 name=$2 dir=$3 runner=$4; shift 4
  if [ "$dir" != "-" ]; then
    if complete "$dir"; then log "skip $name (complete)"; return 0; fi
    if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
    mkdir -p "$(dirname "$dir")"; set -- "$@" --output-dir "$dir"
  fi
  log "start $name"
  bash scripts/gpu_queue.sh "relp-p9-$name" -- "$PY" "$AD" --runner "$runner" "$@" >> "logs/relp_moe_p9_jobs_${key}.log" 2>&1
  local rc=$?
  log "end $name rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL $name rc=$rc (logs/relp_moe_p9_jobs_${key}.log)"; fi
  return $rc
}
log "chain F start (dense: $MODELS)"
progress "chain F start (scripts/relp_moe_p9_chain_f.sh): dense Qwen3-4B / Mistral-7B, SVA + step-4 tasks"
for k in $MODELS; do
  for task in simple nounpp rc within_rc; do
    b=results/relp_sva_moe/$k/paper/$task; C=(--model-dir "${DIRS[$k]}" --manifest-dir data/relp_sva/${k}_paper_v1 --task $task)
    V=(--verification "$b/verify/verification.json")
    job $k "$k-$task-verify" "$b/verify" relp_sva_moe_run verify "${C[@]}" || continue
    job $k "$k-$task-score_zero" "$b/score_zero" relp_sva_moe_run score "${C[@]}" "${V[@]}" --mode paired --pool non_special --baseline zero --expert-budgets 1 2 5 10 20 || continue
    job $k "$k-$task-score_mean" "$b/score_mean" relp_sva_moe_run score "${C[@]}" "${V[@]}" --mode paired --pool non_special --baseline mean_q_routed --reuse-scores "$b/score_zero" --expert-budgets 1 2 5 10 20
    job $k "$k-$task-validation" "$b/validation" relp_sva_moe_run evaluate-multi "${C[@]}" "${V[@]}" --split validation --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions
    job $k "$k-$task-test" "$b/test" relp_sva_moe_run evaluate-multi "${C[@]}" "${V[@]}" --split test --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions
    job $k "$k-$task-endpointB" "$b/score_endpointB" relp_moe_compare_run endpointB "${C[@]}" "${V[@]}" || continue
    job $k "$k-$task-patch_full" "$b/patch_full" relp_moe_compare_run patch "${C[@]}" "${V[@]}" || continue
    job $k "$k-$task-noise" "$b/p8_noise" relp_moe_compare_run patch "${C[@]}" "${V[@]}" --splits discovery --max-rows 40
    P8=(--phase7-dir "$b" --sub-rows 3000)
    job $k "$k-$task-probe" "$b/p8_probe" relp_moe_p8_run probe "${C[@]}" "${V[@]}" "${P8[@]}" || continue
    job $k "$k-$task-rules" "$b/p8_rules" relp_moe_p8_run rules "${C[@]}" "${V[@]}" "${P8[@]}"
    job $k "$k-$task-path" "$b/p8_path" relp_moe_p8_run path "${C[@]}" "${V[@]}" "${P8[@]}" --path-variants relp grad_rw grad --path-form both
    job $k "$k-$task-addback" "$b/p9_addback" relp_moe_p9_run addback "${C[@]}" "${V[@]}" --phase7-dir "$b"
    progress "4d dense SVA done: $k/$task"
  done
  for task in $STEP4; do
    man=data/relp_p9/${k}_${task}_v1; b=results/relp_p9/$k/$task
    [ -f "$man/manifest.json" ] || continue
    C=(--model-dir "${DIRS[$k]}" --manifest-dir "$man" --task $task --base-dir "$b")
    for cmd in verify rules path; do
      complete "$b/$cmd" && continue
      job $k "$k-$task-$cmd" - relp_moe_p8_run3 $cmd "${C[@]}" || continue 2
    done
    complete "$b/patch" || job $k "$k-$task-patch" - relp_moe_p8_run3 patch "${C[@]}" --patch-splits discovery --patch-positions roles --directions denoise || continue
    complete "$b/addback" || job $k "$k-$task-addback" - relp_moe_p8_run3 addback "${C[@]}" --nominate
    complete "$b/neurons" || job $k "$k-$task-neurons" - relp_moe_p9_run4 neurons "${C[@]}"
    complete "$b/neuronpatch" || job $k "$k-$task-neuronpatch" - relp_moe_p9_run4 neuronpatch "${C[@]}"
    progress "4d dense step-4 cell done: $k/$task"
  done
done
[ $fail -eq 0 ] && progress "chain F DONE" || progress "chain F ended with failures (see $LOG)"
log "chain F end (fail=$fail)"
