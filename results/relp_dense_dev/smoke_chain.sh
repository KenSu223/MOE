#!/usr/bin/env bash
# p9-dense: Phase-7/8 tools on 8 discovery rows of the real dense checkpoints (scripts/relp_dense_verify.py --smoke).
set -uo pipefail
cd /home/ubuntu/MOE
Q=/opt/dlami/nvme/hf/hub/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
M=/opt/dlami/nvme/hf/hub/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da
for spec in "qwen3_4b $Q" "mistral7b $M"; do
  set -- $spec
  for task in simple nounpp; do
    out=results/relp_dense_dev/$1/paper/$task/smoke
    [ -f $out/summary.json ] && continue
    bash scripts/gpu_queue.sh relp-p9dense-smoke-$1-$task -- .venv-relp/bin/python scripts/relp_dense_verify.py --smoke \
      --model-dir $2 --manifest-dir data/relp_sva/$1_paper_v1 --task $task --rows 8 --output-dir $out \
      > results/relp_dense_dev/$1/paper/$task/smoke.log 2>&1
    echo "$1 $task smoke rc=$?"
  done
done
# runner-level smoke through the adapter on the full simple task: protocol score (zero baseline) + evaluate-multi on
# validation (three units), and the Phase-7 compare runner (endpoint B scores; patch grid on 4 rows per split)
for spec in "qwen3_4b $Q" "mistral7b $M"; do
  set -- $spec
  b=results/relp_dense_dev/$1/paper/simple
  V="--verification $b/verify/verification.json"
  C="--model-dir $2 --manifest-dir data/relp_sva/$1_paper_v1 --task simple"
  [ -f $b/score_zero/run_meta.json ] || bash scripts/gpu_queue.sh relp-p9dense-score-$1 -- .venv-relp/bin/python scripts/relp_dense_verify.py score $C $V --output-dir $b/score_zero > $b/score_zero.log 2>&1
  echo "$1 score rc=$?"
  [ -f $b/validation/run_meta.json ] || bash scripts/gpu_queue.sh relp-p9dense-eval-$1 -- .venv-relp/bin/python scripts/relp_dense_verify.py evaluate-multi $C $V --split validation --score-dirs $b/score_zero --units neuron expert_position expert_all_positions --output-dir $b/validation > $b/validation.log 2>&1
  echo "$1 evaluate-multi rc=$?"
  bash scripts/gpu_queue.sh relp-p9dense-endpointB-$1 -- .venv-relp/bin/python scripts/relp_dense_verify.py --runner relp_moe_compare_run endpointB $C $V --output-dir $b/score_endpointB > $b/score_endpointB.log 2>&1
  echo "$1 endpointB rc=$?"
  bash scripts/gpu_queue.sh relp-p9dense-patch-$1 -- .venv-relp/bin/python scripts/relp_dense_verify.py --runner relp_moe_compare_run patch $C $V --max-rows 4 --output-dir $b/patch_smoke > $b/patch_smoke.log 2>&1
  echo "$1 patch rc=$?"
done
