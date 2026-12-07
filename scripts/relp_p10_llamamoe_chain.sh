#!/usr/bin/env bash
# Phase 10 (p10-llamamoe): the Llama-family MoE pipeline, detached and resumable (complete steps are skipped; incomplete output
# directories are moved aside). Every GPU step is one job through scripts/gpu_queue.sh (names p10-llamamoe-*).
#  stage 1  wait for "[relp-p10] NVMe freed" in logs/PROGRESS.md (cheap check every 10 min) and >= 52 GB free on the NVMe
#           -> download (scripts/relp_p10_llamamoe_download.sh; API provenance before / after)
#           -> engine vs the checkpoints' own code under transformers 4.42.4 (scripts/relp_p10_llamamoe_hfcheck.py), both MoE
#           -> competence scan (scripts/relp_p10_llamamoe_competence.py), 2 MoE + Llama-3-8B-Instruct + Llama-3.1-8B
#           -> gate (scripts/relp_p10_llamamoe_gate.py): a model whose engine check or competence fails is STOPPED here
#              (PROGRESS "[p10-llamamoe] STOP <key> ..."), the others continue; nothing of stage 2 runs for a stopped model.
#  stage 2  per model (top-2, top-1 + residual, dense parent) and SVA task, the Phase 7-9 pipeline as for Qwen3 / Mixtral /
#           OLMoE / Mixtral-8x22B (scripts/relp_moe_p9_chain_b.sh) and Llama-3.1-8B (scripts/relp_p10_llama_chain.sh), through the
#           adapter scripts/relp_p10_llamamoe_engine.py: verify (protocol gate, bit-exact vs the checkpoint's own classes),
#           score zero / mean, validation / test (neuron, expert_position, expert_all_positions), endpointB, patch_full, noise,
#           probe, rules, path (8 steps, both forms), freeze (50 pairs), Phase-9 add-back; then neurons (top-1000 RelP neurons
#           + matched random + the top unit's neurons, exact single-neuron patches).
#           Stage ends: PROGRESS "[p10-llamamoe] DONE <stage> <model>".
# Launch:  setsid nohup bash scripts/relp_p10_llamamoe_chain.sh > logs/relp_p10_llamamoe_chain.out 2>&1 < /dev/null &
# Env: P10LM_MODELS (stage-2 keys), P10LM_TASKS, P10LM_SKIP_WAIT=1 (no NVMe wait), P10LM_STAGE=1|2|all.
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
AD=scripts/relp_p10_llamamoe_engine.py
LOG=logs/relp_p10_llamamoe_chain.log
JOBS=logs/relp_p10_llamamoe_jobs.log
MODELS=${P10LM_MODELS:-"llamamoe2_top2 llamamoe2_res llama3_8b_instruct"}
TASKS=${P10LM_TASKS:-"simple nounpp rc within_rc"}
STAGE=${P10LM_STAGE:-all}
log() { echo "$(date -u +%FT%TZ) [p10-llamamoe/chain] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-llamamoe] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
mdir() { $PY -c "import sys; sys.path.insert(0, 'scripts'); import relp_p10_llamamoe_common as C; print(C.model_dir('$1'))"; }
fail=0
gjob() {  # gjob <name> <outdir|-> <cmd...>   one GPU job (skipped when outdir is complete)
  local name=$1 dir=$2; shift 2
  if [ "$dir" != "-" ] && complete "$dir"; then log "skip $name (complete)"; return 0; fi
  if [ "$dir" != "-" ] && [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  [ "$dir" != "-" ] && mkdir -p "$(dirname "$dir")"
  log "start $name"
  bash scripts/gpu_queue.sh "p10-llamamoe-$name" -- "$@" >> "$JOBS" 2>&1
  local rc=$?
  log "end $name rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL $name rc=$rc ($JOBS)"; fi
  return $rc
}
rjob() {  # rjob <name> <outdir> <runner> <args...>   a runner through the adapter
  local name=$1 dir=$2 runner=$3; shift 3
  gjob "$name" "$dir" "$PY" "$AD" --runner "$runner" "$@" --output-dir "$dir"
}

log "chain start (stage $STAGE; models $MODELS; tasks $TASKS)"
if [ "$STAGE" = all ] || [ "$STAGE" = 1 ]; then
  if [ "${P10LM_SKIP_WAIT:-0}" != 1 ]; then
    while ! grep -q "\[relp-p10\] NVMe freed" logs/PROGRESS.md; do sleep 600; done
    log "NVMe freed line seen"
  fi
  while [ "$(df --output=avail -B1G /opt/dlami/nvme | tail -1 | tr -d ' ')" -lt 52 ] && ! grep -q "\[p10-llamamoe\] DONE download" logs/PROGRESS.md; do
    log "waiting for >= 52 GB free on the NVMe"; sleep 600
  done
  if ! grep -q "\[p10-llamamoe\] DONE download" logs/PROGRESS.md; then
    log "download start"
    bash scripts/relp_p10_llamamoe_download.sh || { progress "FAIL download (logs/relp_p10_llamamoe_download.log)"; log "download failed"; exit 1; }
    log "download done"
  fi
  for k in llamamoe2_top2 llamamoe2_res; do
    gjob "hfcheck-$k" "results/relp_sva_moe/$k/hfcheck" "$PY" scripts/relp_p10_llamamoe_hfcheck.py "$k" \
      && progress "DONE hfcheck $k ($(grep -o '"all_bit_identical": [a-z]*' results/relp_sva_moe/$k/hfcheck/run_meta.json))"
  done
  for k in llamamoe2_top2 llamamoe2_res llama3_8b_instruct llama31_8b; do
    cdir=results/relp_sva_moe/$k/competence; [ $k = llama31_8b ] && cdir=results/relp_sva_moe/llamamoe_analysis/competence_$k
    gjob "competence-$k" "$cdir" "$PY" scripts/relp_p10_llamamoe_competence.py "$k" \
      && progress "DONE competence $k"
  done
  $PY scripts/relp_p10_llamamoe_gate.py >> "$LOG" 2>&1
  log "stage 1 end (fail=$fail)"
fi
[ "$STAGE" = 1 ] && exit 0

for K in $MODELS; do
  gate=results/relp_sva_moe/$K/gate.json
  if [ ! -f "$gate" ] || ! grep -q '"go": true' "$gate"; then log "skip $K (gate not passed: $gate)"; continue; fi
  MD=$(mdir $K)
  for task in $TASKS; do
    b=results/relp_sva_moe/$K/paper/$task; C=(--model-dir "$MD" --manifest-dir data/relp_sva/${K}_paper_v1 --task $task)
    rjob "$K-$task-verify" "$b/verify" relp_sva_moe_run verify "${C[@]}" || { progress "VERIFY FAILED $K/$task"; continue; }
    V=(--verification "$b/verify/verification.json")
    if [ "$K" = llama3_8b_instruct ]; then BUD=(--expert-budgets 1 2 5 10 20); else BUD=(); fi
    rjob "$K-$task-score_zero" "$b/score_zero" relp_sva_moe_run score "${C[@]}" "${V[@]}" --mode paired --pool non_special --baseline zero "${BUD[@]}" || continue
    rjob "$K-$task-score_mean" "$b/score_mean" relp_sva_moe_run score "${C[@]}" "${V[@]}" --mode paired --pool non_special --baseline mean_q_routed --reuse-scores "$b/score_zero" "${BUD[@]}"
    rjob "$K-$task-validation" "$b/validation" relp_sva_moe_run evaluate-multi "${C[@]}" "${V[@]}" --split validation --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions
    rjob "$K-$task-test" "$b/test" relp_sva_moe_run evaluate-multi "${C[@]}" "${V[@]}" --split test --score-dirs "$b/score_zero" "$b/score_mean" --units neuron expert_position expert_all_positions
    rjob "$K-$task-endpointB" "$b/score_endpointB" relp_moe_compare_run endpointB "${C[@]}" "${V[@]}" || continue
    rjob "$K-$task-patch_full" "$b/patch_full" relp_moe_compare_run patch "${C[@]}" "${V[@]}" || continue
    rjob "$K-$task-noise" "$b/p8_noise" relp_moe_compare_run patch "${C[@]}" "${V[@]}" --splits discovery --max-rows 40
    P8=(--phase7-dir "$b" --sub-rows 3000)
    rjob "$K-$task-probe" "$b/p8_probe" relp_moe_p8_run probe "${C[@]}" "${V[@]}" "${P8[@]}" || continue
    rjob "$K-$task-rules" "$b/p8_rules" relp_moe_p8_run rules "${C[@]}" "${V[@]}" "${P8[@]}"
    rjob "$K-$task-path" "$b/p8_path" relp_moe_p8_run path "${C[@]}" "${V[@]}" "${P8[@]}" --path-variants relp relp_rw grad_rw grad --path-form both --chunk 50
    rjob "$K-$task-freeze" "$b/p8_freeze" relp_moe_p8_run freeze "${C[@]}" "${V[@]}" "${P8[@]}" --freeze-rows 50
    rjob "$K-$task-addback" "$b/p9_addback" relp_moe_p9_run addback "${C[@]}" "${V[@]}" --phase7-dir "$b"
    progress "SVA pipeline done: $K/$task"
  done
  nab=0; for task in $TASKS; do complete results/relp_sva_moe/$K/paper/$task/p9_addback && nab=$((nab+1)); done
  [ $nab -eq 4 ] && progress "DONE sva $K (verify, scores, validation / test, endpointB, patch_full, noise, probe, rules, path, freeze, addback; results/relp_sva_moe/$K/paper/*)"
  for task in $TASKS; do
    b=results/relp_sva_moe/$K/paper/$task; C=(--model-dir "$MD" --manifest-dir data/relp_sva/${K}_paper_v1 --task $task)
    complete "$b/patch_full" && complete "$b/score_zero" || continue
    rjob "$K-$task-neuron" "$b/p8_neuron" relp_moe_p8_run neuron "${C[@]}" --verification "$b/verify/verification.json" --phase7-dir "$b" --sub-rows 3000
  done
  nn=0; for task in $TASKS; do complete results/relp_sva_moe/$K/paper/$task/p8_neuron && nn=$((nn+1)); done
  [ $nn -eq 4 ] && progress "DONE neurons $K (single-neuron patches, 4 SVA tasks)"
done
[ $fail -eq 0 ] && progress "DONE chain (stage $STAGE; 0 failures)" || progress "chain (stage $STAGE) ended with failures (see $LOG)"
log "chain end (fail=$fail)"
