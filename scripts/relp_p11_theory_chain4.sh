#!/usr/bin/env bash
# Phase 11, agent p11-theory, chain 4 (replaces the false start of chain 3): waits for the X5 Qwen3 path states, builds the X5b plan
# (CPU), runs the X5b random-order coalition job for Qwen3 (scripts/relp_p11_theory_chain3.sh), then refreshes the A2 / A5 / A5b / A7
# tables and figures. Launch detached:  setsid nohup bash scripts/relp_p11_theory_chain4.sh > logs/relp_p11_theory_chain4.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
log() { echo "$(date -u +%FT%TZ) [p11-theory/chain4] $*"; }
progress() { echo "$(date -u +%FT%TZ) [p11-theory] $*" >> logs/PROGRESS.md; }
AN=".venv-analysis/bin/python scripts/relp_p11_theory_analyze.py"
until [ -f results/relp_p11/theory/path/qwen3/run_meta.json ] && grep -q '"status": "complete"' results/relp_p11/theory/path/qwen3/run_meta.json; do
  grep -q "FAIL X5 path qwen3" logs/PROGRESS.md && { log "X5 qwen3 failed; stop"; exit 1; }
  sleep 30
done
log "X5 qwen3 complete; plan"
$AN roplan >> logs/relp_p11_theory_analysis.log 2>&1 || { progress "FAIL X5b plan (logs/relp_p11_theory_analysis.log)"; exit 1; }
bash scripts/relp_p11_theory_chain3.sh >> logs/relp_p11_theory_chain3.log 2>&1
for it in a2 a5 a5b a6 a7; do $AN $it >> logs/relp_p11_theory_analysis.log 2>&1 || log "analysis $it failed"; done
log "chain4 end"
