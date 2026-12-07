#!/usr/bin/env bash
# Phase 10 X7b (p10-gran): wait for the OLMoE smoke (scripts/relp_moe_p10_nocf_beh_smoke.sh), check its outputs on the CPU, then
# start the full behaviour chain (scripts/relp_moe_p10_nocf_beh_chain.sh). Any failure is logged to PROGRESS and stops here.
cd /home/ubuntu/MOE
O=/tmp/claude-1000/-home-ubuntu-MOE/61769e71-ece8-4768-95a4-78ce5a685d2a/scratchpad/x7b_smoke_olmoe
progress() { echo "$(date -u +%FT%TZ) [p10-gran] $*" >> logs/PROGRESS.md; }
until grep -qE "SMOKE (OK|FAIL)" logs/relp_moe_p10_nocf_beh_smoke.log; do sleep 60; done
if ! grep -q "SMOKE OK" logs/relp_moe_p10_nocf_beh_smoke.log; then progress "FAIL X7b smoke (logs/relp_moe_p10_nocf_beh_smoke.log); full chain not started"; exit 1; fi
if ! /home/ubuntu/MOE/.venv-analysis/bin/python scripts/relp_moe_p10_nocf_beh_check.py "$O" >> logs/relp_moe_p10_nocf_beh_smoke.log 2>&1; then
  progress "FAIL X7b smoke check (logs/relp_moe_p10_nocf_beh_smoke.log); full chain not started"; exit 1; fi
progress "X7b smoke OK and checked; starting scripts/relp_moe_p10_nocf_beh_chain.sh"
exec bash scripts/relp_moe_p10_nocf_beh_chain.sh
