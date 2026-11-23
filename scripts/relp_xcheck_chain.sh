#!/usr/bin/env bash
# docs/relp_transluce_check.md step 2: the authors' code on Qwen3-4B-Base, our SVA pairs (discovery 300 -> node scores; test 40 -> their
# faithfulness / completeness). RelP with the causal mask restored (default) and as released (non-causal replacement model), then their
# IG baseline (IG over MLP activations, 10 steps). Log tag [relp-xcheck].
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
MD=/opt/dlami/nvme/hf/hub/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
log() { echo "$(date -u +%Y-%m-%dT%H:%MZ) [relp-xcheck] $*" >> logs/PROGRESS.md; }
fail=0
run() { local name=$1; shift; bash scripts/gpu_queue.sh "$name" -- "$PY" scripts/relp_xcheck_transluce.py "$@" || { fail=$((fail+1)); log "FAILED $name"; }; }
for stage in relp relp_released ig; do
  for task in simple nounpp rc within_rc; do
    out=results/relp_xcheck/qwen3_4b/$task
    m=${stage%_released}; rel=(); [ "$stage" = relp_released ] && rel=(--as-released)
    [ -f $out/nodes_${stage}.pt ] || run xcheck-$stage-$task nodes --model-dir $MD --task $task --method $m "${rel[@]}" --out-dir $out
    [ -f $out/fc_${stage}_test.json ] || run xcheck-fc-$stage-$task fc --model-dir $MD --task $task --method $m "${rel[@]}" --split test --out-dir $out
  done
  log "stage $stage done (failures so far: $fail)"
done
/home/ubuntu/MOE/.venv-analysis/bin/python scripts/relp_xcheck_compare.py qwen3_4b > logs/relp_xcheck_compare.log 2>&1 || fail=$((fail+1))
log "chain done (failures: $fail)"
