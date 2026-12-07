#!/usr/bin/env bash
# Phase 10 X5 (p10-llama), part 2: the RelP authors' code on their own model Llama-3.1-8B (scripts/relp_p10_llama_xcheck.py; their
# environment /home/ubuntu/ext/TransluceAI_circuits/.venv; their repository read-only).
#  (i)  their pipeline (train.py + eval.py as pair_combined.sh runs them; their 300 train / 40 test pairs per SVA task, their thresholds):
#       relp_fixed, relp_released, ig_released, ig_fixed  (train and eval = two GPU jobs each)
#  (ii) their code on OUR pairs (data/relp_sva/llama31_8b_paper_v1: 300 discovery rows -> node scores, 40 test rows -> faithfulness /
#       completeness at K = 1 ... 1000): relp (mask restored), relp --as-released, ig_fixed  (driver scripts/relp_xcheck_transluce.py)
#  then the CPU analysis scripts/relp_p10_llama_xcheck_analyze.py (.venv-analysis).
# Order: all RelP jobs first (cheap), then IG. A failed IG train is retried once at batch 4 (memory only; NAP averages over all pairs).
# Resumable (done markers / output files). Launch detached:
#   setsid nohup bash scripts/relp_p10_llama_xcheck_chain.sh > logs/relp_p10_llama_xcheck_chain.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
PA=/home/ubuntu/MOE/.venv-analysis/bin/python
X=scripts/relp_p10_llama_xcheck.py
MD=/opt/dlami/nvme/hf/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f
MAN=data/relp_sva/llama31_8b_paper_v1
OUT=results/relp_xcheck/llama31_8b
LOG=logs/relp_p10_llama_xcheck_chain.log
JOBS=logs/relp_p10_llama_xcheck_jobs.log
TASKS=${P10X_TASKS:-"simple nounpp rc within_rc"}
log() { echo "$(date -u +%FT%TZ) [p10-llama/xcheck] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-llama] $*" >> logs/PROGRESS.md; }
fail=0
q() {  # q <job> <cmd...>
  local name=$1; shift
  log "start $name"
  bash scripts/gpu_queue.sh "p10-llama-xc-$name" -- "$@" >> "$JOBS" 2>&1
  local rc=$?
  log "end $name rc=$rc"
  return $rc
}
theirs() {  # theirs <variant> <task>
  local v=$1 t=$2 d=$OUT/theirs/$1/$2
  mkdir -p "$d"
  if [ ! -f "$d/.done_train" ]; then
    if q "theirs-$v-$t-train" "$PY" $X theirs --variant $v --task $t --stage train; then touch "$d/.done_train"
    elif [[ $v == ig_* || $v == relp_ig_* ]] && q "theirs-$v-$t-train-b4" "$PY" $X theirs --variant $v --task $t --stage train --batch-size 4; then
      touch "$d/.done_train"; echo "batch_size 4 (retry after a failure at 10)" > "$d/batch_note.txt"
    else fail=1; progress "FAIL X5 xcheck theirs $v $t train (see $JOBS)"; return 1; fi
  fi
  [ -f "$d/nodes_export.pt" ] || "$PY" $X export --variant $v --task $t >> "$LOG" 2>&1 || log "export failed $v $t"
  if [ ! -f "$d/.done_eval" ]; then
    if q "theirs-$v-$t-eval" "$PY" $X theirs --variant $v --task $t --stage eval; then touch "$d/.done_eval"
    else fail=1; progress "FAIL X5 xcheck theirs $v $t eval (see $JOBS)"; return 1; fi
  fi
}
ours() {  # ours <method> <task> [--as-released]
  local m=$1 t=$2 rel=${3:-} tag=$1 d=$OUT/$2
  [ -n "$rel" ] && tag=${m}_released
  mkdir -p "$d"
  if [ ! -f "$d/nodes_$tag.pt" ]; then
    if ! q "ours-$tag-$t-nodes" "$PY" $X ours nodes --model-dir $MD --manifest $MAN --task $t --method $m $rel --out-dir $d; then
      if [[ $m == ig* ]] && q "ours-$tag-$t-nodes-b4" "$PY" $X ours nodes --model-dir $MD --manifest $MAN --task $t --method $m $rel --batch-size 4 --out-dir $d; then :
      else fail=1; progress "FAIL X5 xcheck ours $tag $t nodes (see $JOBS)"; return 1; fi
    fi
  fi
  if [ ! -f "$d/fc_${tag}_test.json" ]; then
    q "ours-$tag-$t-fc" "$PY" $X ours fc --model-dir $MD --manifest $MAN --task $t --method $m $rel --split test --out-dir $d \
      || { fail=1; progress "FAIL X5 xcheck ours $tag $t fc (see $JOBS)"; return 1; }
  fi
}
log "chain start ($TASKS)"
"$PY" $X alias >> "$LOG" 2>&1
for t in $TASKS; do theirs relp_fixed $t; theirs relp_released $t; done
for t in $TASKS; do ours relp $t; ours relp $t --as-released; done
progress "X5 xcheck: RelP stages done (theirs fixed / released, ours fixed / released)"
for t in $TASKS; do theirs ig_fixed $t; theirs ig_released $t; done
for t in $TASKS; do ours ig_fixed $t; done
"$PA" scripts/relp_p10_llama_xcheck_analyze.py >> "$LOG" 2>&1 || { fail=1; progress "FAIL X5 xcheck analysis (see $LOG)"; }
[ $fail -eq 0 ] && progress "DONE X5 xcheck (authors' code on Llama-3.1-8B: their pairs + ours, released + fixed; 0 failures)" \
                || progress "FAIL X5 xcheck chain ended with failures (see $LOG)"
log "chain end (fail=$fail)"
