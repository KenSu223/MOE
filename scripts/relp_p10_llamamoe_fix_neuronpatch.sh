#!/usr/bin/env bash
# Phase 10 (p10-llamamoe): re-run of llama3_8b_instruct/e3_e2a neuronpatch, which ran out of GPU memory in chain4 (2026-11-26 12:05Z)
# at the default budgets (--sub-rows 3000 --buf-gb 6); smaller budgets as Phase 9 used for Mistral-7B. Detached, through the GPU queue.
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
K=llama3_8b_instruct; CELL=e3_e2a; B=results/relp_p9/$K/$CELL
MD=$($PY -c "import sys; sys.path.insert(0, 'scripts'); import relp_p10_llamamoe_common as C; print(C.model_dir('$K'))")
[ -e "$B/neuronpatch" ] && mv "$B/neuronpatch" "$B/neuronpatch_incomplete_$(date +%s)"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash scripts/gpu_queue.sh "p10-llamamoe-$K-$CELL-neuronpatch-rerun" -- "$PY" scripts/relp_p10_llamamoe_engine.py \
  --runner relp_moe_p9_run4 neuronpatch --model-dir "$MD" --manifest-dir "data/relp_p9/${K}_${CELL}_v1" --task "$CELL" --base-dir "$B" \
  --sub-rows 300 --buf-gb 2 >> logs/relp_p10_llamamoe_jobs4.log 2>&1
rc=$?
if [ $rc -eq 0 ]; then echo "$(date -u +%FT%TZ) [p10-llamamoe] DONE step4 $K/$CELL (neuronpatch re-run with --sub-rows 300 --buf-gb 2 after the chain4 OOM)" >> logs/PROGRESS.md
else echo "$(date -u +%FT%TZ) [p10-llamamoe] FAIL step4 $K/$CELL/neuronpatch re-run rc=$rc (logs/relp_p10_llamamoe_jobs4.log)" >> logs/PROGRESS.md; fi
