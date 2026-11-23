#!/usr/bin/env bash
# p9-dense: runner-level smoke through the adapter on the full simple task (run as ONE gpu_queue job): protocol score (zero
# baseline) + evaluate-multi on validation (three units), and the Phase-7 compare runner (endpoint B scores; patch grid on
# 4 rows per split), for both dense models.
set -uo pipefail
cd /home/ubuntu/MOE
Q=/opt/dlami/nvme/hf/hub/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
M=/opt/dlami/nvme/hf/hub/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da
PY=.venv-relp/bin/python
for spec in "qwen3_4b $Q" "mistral7b $M"; do
  set -- $spec
  b=results/relp_dense_dev/$1/paper/simple
  V="--verification $b/verify/verification.json"
  C="--model-dir $2 --manifest-dir data/relp_sva/$1_paper_v1 --task simple"
  t=$(date +%s); $PY scripts/relp_dense_verify.py score $C $V --output-dir $b/score_zero > $b/score_zero.log 2>&1; echo "$1 score rc=$? $(( $(date +%s) - t ))s"
  t=$(date +%s); $PY scripts/relp_dense_verify.py evaluate-multi $C $V --split validation --score-dirs $b/score_zero --units neuron expert_position expert_all_positions --output-dir $b/validation > $b/validation.log 2>&1; echo "$1 evaluate-multi rc=$? $(( $(date +%s) - t ))s"
  t=$(date +%s); $PY scripts/relp_dense_verify.py --runner relp_moe_compare_run endpointB $C $V --output-dir $b/score_endpointB > $b/score_endpointB.log 2>&1; echo "$1 endpointB rc=$? $(( $(date +%s) - t ))s"
  t=$(date +%s); $PY scripts/relp_dense_verify.py --runner relp_moe_compare_run patch $C $V --max-rows 4 --output-dir $b/patch_smoke > $b/patch_smoke.log 2>&1; echo "$1 patch rc=$? $(( $(date +%s) - t ))s"
done
