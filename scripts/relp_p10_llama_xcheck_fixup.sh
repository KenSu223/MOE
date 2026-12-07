#!/usr/bin/env bash
# Phase 10 X5 (p10-llama): fix-up for the part-2 chain. Their eval.py failed to load their own train.pt under torch 2.9.0
# (weights_only default); scripts/relp_p10_llama_xcheck.py now sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 for 'theirs'. This script
# (1) re-runs the one eval that failed (relp_fixed / simple) at once as its own queue job, (2) waits for the running chain's own bash
# process to exit (pattern anchored on the chain's command line, not on this script's), (3) runs the chain again: every finished
# stage is skipped by its marker / output file, so only failed or missing stages and the analysis run.
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
LOG=logs/relp_p10_llama_xcheck_chain.log
log() { echo "$(date -u +%FT%TZ) [p10-llama/xcheck-fixup] $*" | tee -a "$LOG"; }
d=results/relp_xcheck/llama31_8b/theirs/relp_fixed/simple
if [ ! -f $d/.done_eval ]; then
  log "start theirs-relp_fixed-simple-eval (re-run)"
  bash scripts/gpu_queue.sh p10-llama-xc-theirs-relp_fixed-simple-eval2 -- "$PY" scripts/relp_p10_llama_xcheck.py theirs --variant relp_fixed --task simple --stage eval >> logs/relp_p10_llama_xcheck_jobs.log 2>&1 \
    && touch $d/.done_eval
  log "end theirs-relp_fixed-simple-eval (re-run) rc=$?"
fi
while ps -eo args= | grep -E "^bash scripts/relp_p10_llama_xcheck_chain\.sh$" > /dev/null; do sleep 60; done
log "first pass of the chain exited; second pass"
bash scripts/relp_p10_llama_xcheck_chain.sh
