#!/usr/bin/env bash
# Phase 10 X1 (docs/relp_moe_phase10_plan.md section 7; agent p10-x1): mean-baseline keep / remove (faithfulness /
# completeness) on the 12 non-SVA tasks, every ranking of the existing rescue / disruption add-back, two baselines
# (cal_clean = calibration clean mean by position class; patch_batch = the evaluated rows' patch-input mean, Arora et al.).
# One GPU job per cell: scripts/relp_moe_p8_run3.py addback --nominate --keep-remove -> <base>/addback_kr/ (dense models through
# scripts/relp_dense_verify.py). Resumable: complete cells are skipped, an interrupted cell is re-run from scratch.
# PROGRESS lines: "[p10-x1] DONE X1 <model>/<task>" per cell, "[p10-x1] DONE X1 all" at the end (only if every cell is complete).
# Yields to the tier-0 job p10-mech-l0e002-hf: before each cell it waits while that queue job exists (pattern anchored to the
# queue process's own command line, so launcher shells never match).
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_x1_chain.sh > logs/relp_moe_p10_x1_chain.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_x1_chain.log
JOBLOG=logs/relp_moe_p10_x1_jobs.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [qwen3_4b]=$H/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da)
declare -A DENSE=([qwen3_4b]=1 [mistral7b]=1)
# keep / remove flags (from the OLMoE smoke, 2026-11-24): the authors' baseline (patch_batch) for the signed rankings, the
# matched random sets and the all-units label; our baseline (cal_clean) for every label. --kr-gb = q / c records per pass.
PB="--kr-patch-rankings ${X1_PATCH_RANKINGS:-exact_signed relp_signed ig_signed random}"
declare -A KR=([qwen3]="$PB --kr-gb ${X1_GB_QWEN3:-8}" [mixtral]="$PB --kr-gb ${X1_GB_MIXTRAL:-7}" [olmoe]="$PB --kr-gb ${X1_GB_OLMOE:-8}"
               [qwen3_4b]="$PB --kr-gb ${X1_GB_DENSE:-8}" [mistral7b]="$PB --kr-gb ${X1_GB_DENSE:-8}")
MODELS=${X1_MODELS:-"olmoe qwen3_4b mistral7b qwen3 mixtral"}
STEP4="l_ioi l_bind l_ant l_prop l_ind e3_e2a e3_a2e e1_e2a e1_a2e e3p3_a2e"
log() { echo "$(date -u +%FT%TZ) [p10-x1] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-x1] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
yield_tier0() {
  while ps -eo args= | grep -Eq '^bash scripts/gpu_queue.sh p10-mech-l0e002-hf'; do sleep 30; done
}
cells() {   # model task manifest base
  local k=$1
  if [ "$k" = qwen3 ] || [ "$k" = mixtral ]; then
    for t in counterfact twohop; do echo "$k $t data/relp_p8/${k}_${t}_v1 results/relp_p8/$k/$t"; done
  fi
  for t in $STEP4; do
    [ -f "data/relp_p9/${k}_${t}_v1/manifest.json" ] && [ -d "results/relp_p9/$k/$t/patch" ] && echo "$k $t data/relp_p9/${k}_${t}_v1 results/relp_p9/$k/$t"
  done
}
fail=0; n=0
log "chain start (models: $MODELS)"
progress "X1 chain start (scripts/relp_moe_p10_x1_chain.sh): keep / remove on the non-SVA tasks, models [$MODELS]"
for k in $MODELS; do
  while read -r model task man b; do
    [ -z "$model" ] && continue
    n=$((n + 1))
    if complete "$b/addback_kr"; then log "skip $model/$task (complete)"; continue; fi
    yield_tier0
    if [ -n "${DENSE[$model]:-}" ]; then RUN=("$PY" scripts/relp_dense_verify.py --runner relp_moe_p8_run3); else RUN=("$PY" scripts/relp_moe_p8_run3.py); fi
    log "start $model/$task (${KR[$model]})"
    # shellcheck disable=SC2086
    bash scripts/gpu_queue.sh "p10-x1-$model-$task" -- "${RUN[@]}" addback --model-dir "${DIRS[$model]}" --manifest-dir "$man" \
      --task "$task" --base-dir "$b" --nominate --keep-remove ${KR[$model]} >> "$JOBLOG" 2>&1
    rc=$?
    log "end $model/$task rc=$rc"
    if [ $rc -ne 0 ] && ! complete "$b/addback_kr"; then   # one retry with half the per-pass memory (OOM guard)
      gb=$(echo "${KR[$model]}" | sed -n 's/.*--kr-gb \([0-9.]*\).*/\1/p'); half=$(python3 -c "print(max(1.0, ${gb:-5} / 2))")
      log "retry $model/$task with --kr-gb $half"
      # shellcheck disable=SC2086
      bash scripts/gpu_queue.sh "p10-x1-$model-$task" -- "${RUN[@]}" addback --model-dir "${DIRS[$model]}" --manifest-dir "$man" \
        --task "$task" --base-dir "$b" --nominate --keep-remove ${KR[$model]} --kr-gb "$half" >> "$JOBLOG" 2>&1
      rc=$?; log "end retry $model/$task rc=$rc"
    fi
    if [ $rc -eq 0 ] && complete "$b/addback_kr"; then
      progress "DONE X1 $model/$task"
      /home/ubuntu/MOE/.venv-analysis/bin/python scripts/relp_moe_p10_x1_table.py > logs/relp_moe_p10_x1_table.out 2>&1 || log "table refresh failed (CPU, see logs/relp_moe_p10_x1_table.out)"
    else
      fail=1; progress "FAIL X1 $model/$task rc=$rc ($JOBLOG)"
    fi
  done < <(cells "$k")
done
missing=0; total=0   # "DONE X1 all" only when every cell of all five models is complete (also after a partial X1_MODELS run)
for k in olmoe qwen3_4b mistral7b qwen3 mixtral; do
  while read -r model task man b; do
    [ -z "$model" ] && continue
    total=$((total + 1)); complete "$b/addback_kr" || missing=$((missing + 1))
  done < <(cells "$k")
done
if [ $fail -eq 0 ] && [ $missing -eq 0 ]; then progress "DONE X1 all ($total cells)"; log "chain end: all $total cells complete"; else
  progress "X1 chain ended: this run $n cells, failures=$fail, cells still missing $missing of $total (see $LOG); re-run the chain to resume"
  log "chain end (fail=$fail, missing=$missing)"; fi
