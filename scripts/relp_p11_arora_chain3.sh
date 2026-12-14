#!/usr/bin/env bash
# Phase 11 X1 diagnosis chain (agent p11-arora): scripts/relp_p11_arora_tests.py per (model, task) = the formal runs' neuron sets under
# their mean-ablation tests, twin-reference keep, noising and rescue, orders |score| (theirs) and signed. Per model it waits until the
# diagnostic chain (scripts/relp_p11_arora_chain2.sh) has finished that model, then one GPU-queue job per task. Resumable.
# Launch: setsid nohup bash scripts/relp_p11_arora_chain3.sh > logs/relp_p11_arora_chain3.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
PA=/home/ubuntu/MOE/.venv-analysis/bin/python
J=logs/relp_p11_arora_jobs.log
progress() { echo "$(date -u +%FT%TZ) [p11-arora] $*" >> logs/PROGRESS.md; }
log() { echo "$(date -u +%FT%TZ) [p11-arora/chain3] $*"; }
nf=0
for m in llama31_8b gemma2_2b llama31_8b_instruct gemma2_9b; do
  until grep -q "diagnostic for $m done" logs/relp_p11_arora_chain2.log; do sleep 60; done
  for t in simple nounpp rc within_rc; do
    f=results/relp_p11/arora/tests/$m/$t/tests.json
    [ -f $f ] && continue
    log "start $m $t"
    bash scripts/gpu_queue.sh p11-arora-tests-$m-$t -- $PY scripts/relp_p11_arora_tests.py --model $m --task $t >> $J 2>&1
    rc=$?; log "end $m $t rc=$rc"
    [ $rc -ne 0 ] && { nf=$((nf+1)); progress "FAIL p11-arora-tests-$m-$t rc=$rc ($J)"; }
  done
  $PA scripts/relp_p11_arora_analyze.py tests > logs/relp_p11_arora_analyze3.log 2>&1 || progress "FAIL tests analysis after $m"
  log "tests for $m done"
done
progress "diagnosis tests done for all models (failures: $nf)"
