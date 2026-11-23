#!/usr/bin/env bash
# Phase 9 chain B2 = chain B re-run after chain B exits, with --eval-chunk 260 for the evaluate steps (OOM fix for 8x22B; complete steps skipped). Original header:
# Phase 9 chain B (docs/relp_moe_phase9_plan.md, step 3c): Mixtral-8x22B-v0.1 (56 layers, 8 experts, top-2, <s> kept) on the 4 SVA
# tasks, paper profile, bf16: the Phase-7 pipeline (verify, RelP scores, validation / test, endpointB, exhaustive grid) and the
# Phase-8/9 essentials (noise repeats, probe, rules, IG paths with both forms, freeze on 50 pairs, Phase-9 add-back).
# Not run for this model (cost): neuron patches, IG (activations), the grouped profile. The first task's verify gate is the smoke.
# Launch detached:  setsid nohup bash scripts/relp_moe_p9_chain_b.sh > logs/relp_moe_p9_chain_b.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p9_chain.log
K=mixtral22
DIR=/opt/dlami/nvme/hf/hub/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2
SUB=${P9B_SUB:-600}
TASKS=${P9B_TASKS:-"simple nounpp rc within_rc"}
log() { echo "$(date -u +%FT%TZ) [relp-p9/B2] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [relp-p9] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
job() {  # job <name> <outdir> <script> <args...>
  local name=$1 dir=$2 script=$3; shift 3
  if complete "$dir"; then log "skip $name (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  mkdir -p "$(dirname "$dir")"
  log "start $name"
  bash scripts/gpu_queue.sh "relp-p9-$name" -- "$PY" "$script" "$@" --output-dir "$dir" >> "logs/relp_moe_p9_jobs_${K}.log" 2>&1
  local rc=$?
  log "end $name rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL $name rc=$rc (logs/relp_moe_p9_jobs_${K}.log)"; fi
  return $rc
}
c7() { echo "--model-dir $DIR --manifest-dir data/relp_sva/${K}_paper_v1 --task $1"; }
log "chain B2 waiting for chain B"; while pgrep -f relp_moe_p9_chain_b.sh > /dev/null; do sleep 120; done; log "chain B2 start (tasks: $TASKS)"
progress "chain B2 start (scripts/relp_moe_p9_chain_b2.sh; re-runs failed steps of chain B with --eval-chunk 260): Mixtral-8x22B on SVA ($TASKS)"
for task in $TASKS; do
  b=results/relp_sva_moe/$K/paper/$task; V=(--verification "$b/verify/verification.json")
  job "$K-$task-verify" "$b/verify" scripts/relp_sva_moe_run.py verify $(c7 $task) || { progress "VERIFY FAILED $K/$task"; continue; }
  job "$K-$task-score_zero" "$b/score_zero" scripts/relp_sva_moe_run.py score $(c7 $task) "${V[@]}" --mode paired --pool non_special --baseline zero || continue
  job "$K-$task-score_mean" "$b/score_mean" scripts/relp_sva_moe_run.py score $(c7 $task) "${V[@]}" --mode paired --pool non_special --baseline mean_q_routed --reuse-scores "$b/score_zero"
  job "$K-$task-validation" "$b/validation" scripts/relp_sva_moe_run.py evaluate-multi $(c7 $task) "${V[@]}" --split validation --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions --eval-chunk 260
  job "$K-$task-test" "$b/test" scripts/relp_sva_moe_run.py evaluate-multi $(c7 $task) "${V[@]}" --split test --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions --eval-chunk 260
  job "$K-$task-endpointB" "$b/score_endpointB" scripts/relp_moe_compare_run.py endpointB $(c7 $task) "${V[@]}" || continue
  job "$K-$task-patch_full" "$b/patch_full" scripts/relp_moe_compare_run.py patch $(c7 $task) "${V[@]}" || continue
  job "$K-$task-noise" "$b/p8_noise" scripts/relp_moe_compare_run.py patch $(c7 $task) "${V[@]}" --splits discovery --max-rows 40
  P8=(--phase7-dir "$b" --sub-rows "$SUB")
  job "$K-$task-probe" "$b/p8_probe" scripts/relp_moe_p8_run.py probe $(c7 $task) "${V[@]}" "${P8[@]}" || continue
  job "$K-$task-rules" "$b/p8_rules" scripts/relp_moe_p8_run.py rules $(c7 $task) "${V[@]}" "${P8[@]}"
  job "$K-$task-path" "$b/p8_path" scripts/relp_moe_p8_run.py path $(c7 $task) "${V[@]}" "${P8[@]}" --path-variants relp relp_rw grad_rw grad --path-form both --chunk 50
  job "$K-$task-freeze" "$b/p8_freeze" scripts/relp_moe_p8_run.py freeze $(c7 $task) "${V[@]}" "${P8[@]}" --freeze-rows 50
  job "$K-$task-addback" "$b/p9_addback" scripts/relp_moe_p9_run.py addback $(c7 $task) "${V[@]}" --phase7-dir "$b" --eval-chunk 260
  progress "3c Mixtral-8x22B done for $task"
done
[ $fail -eq 0 ] && progress "chain B2 DONE" || progress "chain B2 ended with failures (see $LOG)"
log "chain B2 end (fail=$fail)"
