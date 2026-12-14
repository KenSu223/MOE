#!/usr/bin/env bash
# Phase 11 agent p11-moe: A4 route-swap re-runs (the first attempt in chain2 failed at the command dispatch, fixed 2026-12-14 07:10Z).
# Waits until chain2 has passed its route-swap stage, then runs every model whose route-swap run is not complete. Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/opt/dlami/nvme/hf
PY=.venv/bin/python
LOG=logs/relp_p11_moe_jobs.log
SVA="simple nounpp rc within_rc"
done_() { [ -f "$1/run_meta.json" ] && grep -q '"complete"' "$1/run_meta.json"; }
until grep -q "chain2: A4 route swap done" logs/PROGRESS.md; do sleep 30; done
rs() {   # rs <model> <tasks...>
  local k=$1; shift
  done_ results/relp_p11/moe/a4/routeswap/$k && return 0
  echo "$(date -u +%FT%TZ) >>> p11lo-moe-rsb-$k" >> $LOG
  bash scripts/gpu_queue.sh p11lo-moe-rsb-$k -- $PY scripts/relp_p11_moe_x6.py routeswap --model $k --task - --tasks "$@" >> $LOG 2>&1 || \
    echo "$(date -u +%FT%TZ) [p11-moe] FAIL p11lo-moe-rsb-$k (see $LOG)" >> logs/PROGRESS.md
}
rs qwen3 $SVA counterfact twohop l_ant l_prop
rs mixtral $SVA counterfact twohop l_ioi l_prop
rs olmoe $SVA l_ioi l_prop
rs llamamoe2_top2 $SVA l_ioi l_prop
rs llamamoe2_res $SVA l_ioi l_prop
echo "$(date -u +%FT%TZ) [p11-moe] chain6 (A4 route swap) ended" >> logs/PROGRESS.md
