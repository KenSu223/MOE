#!/usr/bin/env bash
# Phase 11 agent p11-moe, third GPU chain: re-runs of X6 non-SVA cells whose first run failed at the final run_meta write (key clash
# 'budgets' in relp_moe_p8_run3's done(); fixed 2026-12-14 06:25Z) or ran out of memory (Mixtral; masks now evaluated in passes, 06:40Z). Called at the end of chain2 (or on its own). Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/opt/dlami/nvme/hf
PY=.venv/bin/python
LOG=logs/relp_p11_moe_jobs.log
done_() { [ -f "$1/run_meta.json" ] && grep -q '"complete"' "$1/run_meta.json"; }
for k in qwen3 mixtral olmoe; do
  for t in l_ioi e3_e2a; do
    d=results/relp_p11/moe/x6/$k/$t
    done_ $d && continue
    extra=""; [ $k = mixtral ] && extra="--bucket-batch 2 --gb 3"
    echo "$(date -u +%FT%TZ) >>> p11lo-moe-x6r3b-$k-$t" >> $LOG
    bash scripts/gpu_queue.sh p11lo-moe-x6r3b-$k-$t -- $PY scripts/relp_p11_moe_x6.py run3 --model $k --task $t $extra >> $LOG 2>&1 || \
      echo "$(date -u +%FT%TZ) [p11-moe] FAIL p11lo-moe-x6r3b-$k-$t (see $LOG)" >> logs/PROGRESS.md
  done
done
echo "$(date -u +%FT%TZ) [p11-moe] chain3 (X6 non-SVA re-runs) ended" >> logs/PROGRESS.md
