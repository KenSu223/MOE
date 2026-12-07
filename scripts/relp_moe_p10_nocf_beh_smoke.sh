#!/usr/bin/env bash
# Phase 10 X7b smoke (p10-gran): OLMoE, 60 candidates per corpus, all four commands into the scratchpad.
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
D=/opt/dlami/nvme/hf/hub/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
O=/tmp/claude-1000/-home-ubuntu-MOE/61769e71-ece8-4768-95a4-78ce5a685d2a/scratchpad/x7b_smoke_olmoe
for c in scan calib attr eval; do
  bash scripts/gpu_queue.sh p10lo-gran-x7b-smoke-$c -- "$PY" scripts/relp_moe_p10_nocf_run.py $c --model olmoe --model-dir $D --out $O --small 60 --chunk 8 || { echo "SMOKE FAIL $c"; exit 1; }
done
echo "SMOKE OK"
