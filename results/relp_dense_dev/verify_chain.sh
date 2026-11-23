#!/usr/bin/env bash
# p9-dense: the protocol's verify gate (scripts/relp_sva_moe_run.py verify via the dense adapter) on all SVA tasks.
# Usage: bash results/relp_dense_dev/verify_chain.sh <key> <snapshot dir>
set -uo pipefail
cd /home/ubuntu/MOE
key=$1; snap=$2
for task in simple rc within_rc nounpp; do
  out=results/relp_dense_dev/$key/paper/$task/verify
  [ -f $out/verification.json ] && continue
  mkdir -p $(dirname $out)
  bash scripts/gpu_queue.sh relp-p9dense-verify-$key-$task -- .venv-relp/bin/python scripts/relp_dense_verify.py verify \
    --model-dir $snap --manifest-dir data/relp_sva/${key}_paper_v1 --task $task --dtype bfloat16 --output-dir $out \
    > results/relp_dense_dev/$key/paper/$task/verify.log 2>&1
  echo "$key $task rc=$?"
done
