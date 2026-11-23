#!/usr/bin/env bash
# p9-dense: protocol evaluate-multi on validation for the units whose default budgets fit a dense model (neuron,
# expert_position = MLP at a position); expert_all_positions (= whole MLP layer, L units) needs --expert-budgets <= L.
set -uo pipefail
cd /home/ubuntu/MOE
Q=/opt/dlami/nvme/hf/hub/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
M=/opt/dlami/nvme/hf/hub/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da
for spec in "qwen3_4b $Q" "mistral7b $M"; do
  set -- $spec
  b=results/relp_dense_dev/$1/paper/simple
  t=$(date +%s); .venv-relp/bin/python scripts/relp_dense_verify.py evaluate-multi --model-dir $2 --manifest-dir data/relp_sva/$1_paper_v1 --task simple --verification $b/verify/verification.json --split validation --score-dirs $b/score_zero --units neuron expert_position --output-dir $b/validation_np > $b/validation_np.log 2>&1; echo "$1 evaluate-multi(neuron, expert_position) rc=$? $(( $(date +%s) - t ))s"
done
