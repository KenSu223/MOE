#!/usr/bin/env bash
# Phase 10 A6 (p10-mech): early-layer write probe for the four MoE models (one GPU job per model, through the queue).
set -u
cd "$(dirname "$0")/.."
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
fail=0
for m in mixtral olmoe qwen3 mixtral22; do
  bash scripts/gpu_queue.sh p10-mech-early-probe-$m -- $PY scripts/relp_moe_p10_early_probe.py --model $m || fail=$((fail+1))
done
echo "$(date -u +%FT%TZ) [p10-mech] early-probe chain done (failures: $fail)" >> logs/PROGRESS.md
