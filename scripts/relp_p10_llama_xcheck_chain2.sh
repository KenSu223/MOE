#!/usr/bin/env bash
# Phase 10 X5 (p10-llama), part 2, second chain: the stages of scripts/relp_p10_llama_xcheck_chain.sh (stopped 2026-11-24 ~05:30Z
# because the GPU queue was contended: ~30 min of lock waiting per 1-2 min stage) in 6 queue jobs. Each job runs one bundle of
# scripts/relp_p10_llama_xcheck_steps.sh (<= ~30 min of GPU work each); finished stages are skipped by their output files.
# Then the CPU analyses (part 2 and part 1) and the PROGRESS line "[p10-llama] DONE X5 xcheck".
# Launch detached:  setsid nohup bash scripts/relp_p10_llama_xcheck_chain2.sh > logs/relp_p10_llama_xcheck_chain2.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
PA=/home/ubuntu/MOE/.venv-analysis/bin/python
LOG=logs/relp_p10_llama_xcheck_chain.log
JOBS=logs/relp_p10_llama_xcheck_jobs.log
log() { echo "$(date -u +%FT%TZ) [p10-llama/xcheck2] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-llama] $*" >> logs/PROGRESS.md; }
fail=0
log "chain2 start"
"$PY" scripts/relp_p10_llama_xcheck.py alias >> "$LOG" 2>&1
for b in relp_theirs relp_ours ig_simple ig_nounpp ig_rc ig_within_rc; do
  log "start bundle $b"
  bash scripts/gpu_queue.sh "p10-llama-xc-$b" -- bash scripts/relp_p10_llama_xcheck_steps.sh $b >> "$JOBS" 2>&1
  rc=$?
  log "end bundle $b rc=$rc"
  if [ $rc -ne 0 ]; then fail=1; progress "FAIL X5 xcheck bundle $b rc=$rc (failed stages or queue timeout; see $LOG)"; fi
  [ $b = relp_ours ] && progress "X5 xcheck: RelP stages done (theirs fixed / released, ours fixed / released)"
done
"$PA" scripts/relp_p10_llama_xcheck_analyze.py >> "$LOG" 2>&1 || { fail=1; progress "FAIL X5 xcheck analysis (see $LOG)"; }
"$PA" scripts/relp_p10_llama_analyze.py > /dev/null 2>> "$LOG" || { fail=1; progress "FAIL X5 part-1 analysis (see $LOG)"; }
[ $fail -eq 0 ] && progress "DONE X5 xcheck (authors' code on Llama-3.1-8B: their pairs + ours, released + fixed; 0 failures; tables results/tables/relp_moe_p10_llama_{ours,xcheck}.md)" \
                || progress "FAIL X5 xcheck chain2 ended with failures (see $LOG)"
log "chain2 end (fail=$fail)"
