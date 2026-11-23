#!/usr/bin/env bash
# docs/relp_transluce_check.md 2d: their IG over the activations with the interpolation actually applied (ig_fixed), 4 SVA tasks, Qwen3-4B,
# node scores on our 300 discovery pairs + their faithfulness / completeness on our 40 test pairs. Log tag [relp-xcheck].
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
MD=/opt/dlami/nvme/hf/hub/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
log() { echo "$(date -u +%Y-%m-%dT%H:%MZ) [relp-xcheck] $*" >> logs/PROGRESS.md; }
fail=0
for task in simple nounpp rc within_rc; do
  out=results/relp_xcheck/qwen3_4b/$task
  bs=10; [ $task = rc ] && bs=4
  [ -f $out/nodes_ig_fixed.pt ] || bash scripts/gpu_queue.sh xcheck-igfix-$task -- $PY scripts/relp_xcheck_transluce.py nodes --model-dir $MD --task $task --method ig_fixed --batch-size $bs --out-dir $out || { fail=$((fail+1)); log "FAILED igfix $task"; }
  [ -f $out/fc_ig_fixed_test.json ] || bash scripts/gpu_queue.sh xcheck-fc-igfix-$task -- $PY scripts/relp_xcheck_transluce.py fc --model-dir $MD --task $task --method ig_fixed --split test --out-dir $out || { fail=$((fail+1)); log "FAILED fc igfix $task"; }
done
log "ig_fixed chain done (failures: $fail)"
