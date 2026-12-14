#!/usr/bin/env bash
# Phase 11 X1 (agent p11-arora): the formal grid, resumable. One GPU-queue job per (model, variant, task) = their train.py then their
# eval.py (two processes; scripts/relp_p11_arora.py theirs). Finished stages are skipped by their .done_<stage> markers. Order:
# Llama-3.1-8B -> Gemma-2-2B -> Llama-3.1-8B-Instruct -> Gemma-2-9B; within a model the RelP variants first, IG last.
# Llama-3.1-8B: relp_released / ig_fixed / ig_released reuse the Phase-10 train.pt (identical configuration; scripts/relp_p11_arora.py
# reuse) and are re-evaluated here (exact-K thresholds + per-example vectors); relp_fixed is re-run fresh (reproduction check).
# Gemma-2: no relp_released (their replacement model does not run on Gemma-2); the RelP variants use our port of their rules.
# After each model: CPU analysis + "[p11-arora] RESULT <model>: ..." in logs/PROGRESS.md. Failures: "[p11-arora] FAIL <job> rc=..".
# Launch: setsid nohup bash scripts/relp_p11_arora_chain.sh > logs/relp_p11_arora_chain.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
PA=/home/ubuntu/MOE/.venv-analysis/bin/python
D=scripts/relp_p11_arora.py
JOBS=logs/relp_p11_arora_jobs.log
TASKS="simple nounpp rc within_rc"
progress() { echo "$(date -u +%FT%TZ) [p11-arora] $*" >> logs/PROGRESS.md; }
log() { echo "$(date -u +%FT%TZ) [p11-arora/chain] $*"; }
nfail=0
# Priority: X1 is the phase's highest-priority GPU work. A high-priority marker for the chain's lifetime (the queue's own mechanism,
# logs/gpu_wait/<pid>.hi) keeps low-priority (^p11lo-) jobs from taking the lock in the gap between two of this chain's jobs.
mkdir -p logs/gpu_wait; touch logs/gpu_wait/$$.hi; trap 'rm -f logs/gpu_wait/$$.hi' EXIT
job() {  # job <model> <variant> <task>
  local m=$1 v=$2 t=$3 d=results/relp_p11/arora/theirs/$1/$2/$3
  [ -f $d/.done_eval ] && return 0
  local bs=""
  local cmd="[ -f $d/.done_train ] || $PY $D theirs --model $m --variant $v --task $t --stage train"
  if [[ $v == ig_* ]]; then   # IG at batch 10 can run out of memory on the larger models: retry the train stage at batch 4 (memory only)
    cmd="[ -f $d/.done_train ] || $PY $D theirs --model $m --variant $v --task $t --stage train || (echo 'retry at batch 4' && $PY $D theirs --model $m --variant $v --task $t --stage train --batch-size 4 && echo 'batch_size 4 (retry after a failure at 10)' > $d/batch_note.txt)"
  fi
  cmd="$cmd; [ -f $d/.done_train ] && $PY $D theirs --model $m --variant $v --task $t --stage eval"
  log "start $m $v $t"
  bash scripts/gpu_queue.sh "p11-arora-$m-$v-$t" -- bash -c "$cmd" >> $JOBS 2>&1
  local rc=$?
  log "end $m $v $t rc=$rc"
  if [ $rc -ne 0 ] || [ ! -f $d/.done_eval ]; then nfail=$((nfail+1)); progress "FAIL p11-arora-$m-$v-$t rc=$rc ($JOBS)"; fi
}
reuse() {  # reuse <variant> <task>  (Llama-3.1-8B, Phase-10 train.pt; CPU)
  local d=results/relp_p11/arora/theirs/llama31_8b/$1/$2
  [ -f $d/.done_train ] || $PY $D reuse --model llama31_8b --variant $1 --task $2 >> $JOBS 2>&1 || { nfail=$((nfail+1)); progress "FAIL reuse $1 $2"; }
}
analyze() {  # analyze <model>
  $PA scripts/relp_p11_arora_analyze.py main > logs/relp_p11_arora_analyze.log 2>&1 || { progress "FAIL analysis after $1 (logs/relp_p11_arora_analyze.log)"; return; }
  local h; h=$($PA scripts/relp_p11_arora_analyze.py headline $1 2>> logs/relp_p11_arora_analyze.log)
  [ -n "$h" ] && progress "RESULT $1: $h"
}
log "chain start"
# ---- Llama-3.1-8B (base)
for t in $TASKS; do for v in relp_released ig_fixed ig_released; do reuse $v $t; done; done
for v in relp_cf relp_fixed relp_nohalf relp_released; do for t in $TASKS; do job llama31_8b $v $t; done; done
for v in ig_fixed ig_released; do for t in $TASKS; do job llama31_8b $v $t; done; done   # eval only (train.pt reused)
analyze llama31_8b
# ---- Gemma-2-2B
for v in relp_fixed relp_cf relp_nohalf ig_fixed ig_released; do for t in $TASKS; do job gemma2_2b $v $t; done; done
analyze gemma2_2b
# ---- Llama-3.1-8B-Instruct
for v in relp_fixed relp_cf relp_released relp_nohalf ig_fixed; do for t in $TASKS; do job llama31_8b_instruct $v $t; done; done
analyze llama31_8b_instruct
# ---- Gemma-2-9B
for v in relp_fixed relp_cf relp_nohalf ig_fixed ig_released; do for t in $TASKS; do job gemma2_9b $v $t; done; done
analyze gemma2_9b
# ---- secondary: their eval on OUR 40 test pairs for the verification node scores (Llama-3.1-8B; RelP-cf / no half rule)
bash scripts/gpu_queue.sh p11-arora-ourpairs-fc -- $PY $D ours-fc --variants relp_cf relp_nohalf >> $JOBS 2>&1 || { nfail=$((nfail+1)); progress "FAIL p11-arora-ourpairs-fc"; }
$PA scripts/relp_p11_arora_analyze.py main > logs/relp_p11_arora_analyze.log 2>&1
[ $nfail -eq 0 ] && progress "DONE X1 grid (4 models; chain scripts/relp_p11_arora_chain.sh, 0 failures; table results/tables/relp_moe_p11_arora.md)" \
                 || progress "X1 chain ended with $nfail failures (see logs/relp_p11_arora_chain.log)"
log "chain end (failures: $nfail)"
