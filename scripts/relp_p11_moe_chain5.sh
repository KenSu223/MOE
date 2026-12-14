#!/usr/bin/env bash
# Phase 11 agent p11-moe: X6 non-SVA re-runs (replaces chains 3 and 4; Mixtral with all length buckets per pass, as Phase 10 X1). Waits until chain2 has passed its X6 non-SVA stage, then re-runs every
# x6 run3 cell that is not complete. Mixtral with Phase 10 X1's memory profile (--gb 7: 4 masks x 3 routing variants per pass = the
# 12 (mask, baseline) pairs per pass of results/relp_p9/mixtral/l_ioi/addback_kr). Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/opt/dlami/nvme/hf
PY=.venv/bin/python
LOG=logs/relp_p11_moe_jobs.log
done_() { [ -f "$1/run_meta.json" ] && grep -q '"complete"' "$1/run_meta.json"; }
until grep -q "chain2: X6 other tasks done" logs/PROGRESS.md; do sleep 30; done
for k in qwen3 mixtral olmoe; do
  for t in l_ioi e3_e2a; do
    d=results/relp_p11/moe/x6/$k/$t
    done_ $d && continue
    extra=""; [ $k = mixtral ] && extra="--gb 7 --bucket-batch 0"
    echo "$(date -u +%FT%TZ) >>> p11lo-moe-x6r3d-$k-$t" >> $LOG
    bash scripts/gpu_queue.sh p11lo-moe-x6r3d-$k-$t -- $PY scripts/relp_p11_moe_x6.py run3 --model $k --task $t $extra >> $LOG 2>&1 || \
      echo "$(date -u +%FT%TZ) [p11-moe] FAIL p11lo-moe-x6r3d-$k-$t (see $LOG)" >> logs/PROGRESS.md
  done
done
echo "$(date -u +%FT%TZ) [p11-moe] chain5 (X6 non-SVA re-runs) ended" >> logs/PROGRESS.md
