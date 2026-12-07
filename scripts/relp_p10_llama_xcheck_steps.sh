#!/usr/bin/env bash
# Phase 10 X5 (p10-llama), part 2: one BUNDLE of stages of the authors'-code cross-check, run INSIDE one GPU-queue job
# (scripts/relp_p10_llama_xcheck_chain2.sh calls: bash scripts/gpu_queue.sh p10-llama-xc-<bundle> -- bash scripts/relp_p10_llama_xcheck_steps.sh <bundle>).
# Each stage is its own python process (train and eval load different models); a stage is done when its output exists:
#   theirs train: results/relp_xcheck/llama31_8b/theirs/<variant>/<task>/*/train.pt   (their train.py also skips an existing train.pt)
#   theirs eval:  .../*/faithfulness_and_completeness/*.json
#   ours nodes / fc: results/relp_xcheck/llama31_8b/<task>/nodes_<tag>.pt / fc_<tag>_test.json
# Bundles: relp_theirs (relp_fixed + relp_released, all tasks), relp_ours (relp + relp --as-released on our pairs, all tasks),
#          ig_<task> (theirs ig_fixed, theirs ig_released, ours ig_fixed for one task).
# IG stages that fail at batch 10 are retried at batch 4 (memory only; NAP averages over all pairs). Exit code = number of failed stages.
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
X=scripts/relp_p10_llama_xcheck.py
MD=/opt/dlami/nvme/hf/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f
MAN=data/relp_sva/llama31_8b_paper_v1
OUT=results/relp_xcheck/llama31_8b
LOG=logs/relp_p10_llama_xcheck_chain.log
TASKS="simple nounpp rc within_rc"
nf=0
log() { echo "$(date -u +%FT%TZ) [p10-llama/xcheck-steps] $*" | tee -a "$LOG"; }
step() {  # step <label> <cmd...>
  local label=$1; shift; local t0=$(date +%s)
  "$@"; local rc=$?
  log "step $label rc=$rc ($(( $(date +%s) - t0 ))s)"
  return $rc
}
have() { compgen -G "$1" > /dev/null; }
theirs() {  # theirs <variant> <task>
  local v=$1 t=$2 d=$OUT/theirs/$1/$2
  mkdir -p "$d"
  if ! have "$d/*/train.pt"; then
    step "theirs $v $t train" "$PY" $X theirs --variant $v --task $t --stage train \
      || { [[ $v == *ig* ]] && step "theirs $v $t train b4" "$PY" $X theirs --variant $v --task $t --stage train --batch-size 4 \
           && echo "batch_size 4 (retry after a failure at 10)" > "$d/batch_note.txt"; } \
      || { nf=$((nf+1)); log "FAILED theirs $v $t train"; return 1; }
  fi
  [ -f "$d/nodes_export.pt" ] || "$PY" $X export --variant $v --task $t >> "$LOG" 2>&1 || log "export failed $v $t"
  if ! have "$d/*/faithfulness_and_completeness/*.json"; then
    step "theirs $v $t eval" "$PY" $X theirs --variant $v --task $t --stage eval || { nf=$((nf+1)); log "FAILED theirs $v $t eval"; return 1; }
  fi
}
ours() {  # ours <method> <task> [--as-released]
  local m=$1 t=$2 rel=${3:-} tag=$1 d=$OUT/$2
  [ -n "$rel" ] && tag=${m}_released
  mkdir -p "$d"
  if [ ! -f "$d/nodes_$tag.pt" ]; then
    step "ours $tag $t nodes" "$PY" $X ours nodes --model-dir $MD --manifest $MAN --task $t --method $m $rel --out-dir $d \
      || { [[ $m == ig* ]] && step "ours $tag $t nodes b4" "$PY" $X ours nodes --model-dir $MD --manifest $MAN --task $t --method $m $rel --batch-size 4 --out-dir $d; } \
      || { nf=$((nf+1)); log "FAILED ours $tag $t nodes"; return 1; }
  fi
  if [ ! -f "$d/fc_${tag}_test.json" ]; then
    step "ours $tag $t fc" "$PY" $X ours fc --model-dir $MD --manifest $MAN --task $t --method $m $rel --split test --out-dir $d \
      || { nf=$((nf+1)); log "FAILED ours $tag $t fc"; return 1; }
  fi
}
b=$1
log "bundle $b start"
case $b in
  relp_theirs) for t in $TASKS; do theirs relp_fixed $t; theirs relp_released $t; done ;;
  relp_ours)   for t in $TASKS; do ours relp $t; ours relp $t --as-released; done ;;
  ig_*)        t=${b#ig_}; theirs ig_fixed $t; theirs ig_released $t; ours ig_fixed $t ;;
  *) log "unknown bundle $b"; exit 99 ;;
esac
log "bundle $b end (failed stages: $nf)"
exit $nf
