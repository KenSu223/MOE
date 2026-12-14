#!/usr/bin/env bash
# Phase 11 X1 diagnostic chain (agent p11-arora): 'relp_cf_noL02' = RelP-cf's node scores with layers 0-2 excluded, evaluated with the
# authors' eval.py (scripts/relp_p11_arora_derive.py). Per model it waits for that model's RESULT line of scripts/relp_p11_arora_chain.sh,
# then runs one eval-only GPU-queue job per task (~1-2 min each) and re-runs the analysis. Resumable (.done_eval markers).
# Launch: setsid nohup bash scripts/relp_p11_arora_chain2.sh > logs/relp_p11_arora_chain2.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
PA=/home/ubuntu/MOE/.venv-analysis/bin/python
J=logs/relp_p11_arora_jobs.log
progress() { echo "$(date -u +%FT%TZ) [p11-arora] $*" >> logs/PROGRESS.md; }
log() { echo "$(date -u +%FT%TZ) [p11-arora/chain2] $*"; }
nf=0
for m in llama31_8b gemma2_2b llama31_8b_instruct gemma2_9b; do
  until grep -q "\[p11-arora\] RESULT $m:" logs/PROGRESS.md || grep -q "\[p11-arora\] FAIL analysis after $m" logs/PROGRESS.md; do sleep 60; done
  for t in simple nounpp rc within_rc; do
    d=results/relp_p11/arora/theirs/$m/relp_cf_noL02/$t
    [ -f $d/.done_eval ] && continue
    [ -f results/relp_p11/arora/theirs/$m/relp_cf/$t/.done_eval ] || { log "skip $m $t (no relp_cf run)"; continue; }
    log "start $m $t"
    bash scripts/gpu_queue.sh p11-arora-diag-$m-$t -- bash -c "[ -f $d/.done_train ] || $PY scripts/relp_p11_arora_derive.py derive --model $m --task $t; $PY scripts/relp_p11_arora_derive.py eval --model $m --task $t" >> $J 2>&1
    rc=$?; log "end $m $t rc=$rc"
    [ $rc -ne 0 ] && { nf=$((nf+1)); progress "FAIL p11-arora-diag-$m-$t rc=$rc ($J)"; }
  done
  $PA scripts/relp_p11_arora_analyze.py main > logs/relp_p11_arora_analyze2.log 2>&1 || progress "FAIL diagnostic analysis after $m"
  log "diagnostic for $m done"
done
progress "diagnostic relp_cf_noL02 done for all models (failures: $nf)"
