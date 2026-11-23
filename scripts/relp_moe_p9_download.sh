#!/usr/bin/env bash
# Phase 9 (2026-11-18): Mixtral-8x22B-v0.1 at a PINNED revision to the NVMe (ephemeral), for the RelP-vs-patching comparison on a
# second Mixtral-family model (user decision 2026-11-18). 281.2 GB in 59 safetensors shards; not gated.
# Dense checkpoints for step 4 are downloaded later (NVMe space: 311 GB free before this download).
# Same retry pattern as scripts/relp_moe_download.sh. Launch detached:  setsid nohup bash scripts/relp_moe_p9_download.sh >> logs/relp_moe_p9_download.log 2>&1 &
set -uo pipefail
export HF_HOME=/opt/dlami/nvme/hf
. /opt/dlami/nvme/hfenv/bin/activate
export HF_XET_HIGH_PERFORMANCE=1      # single download only (three in parallel OOM on 62 GB RAM)
dl() {
  local repo="$1" rev="$2"; local log="/home/ubuntu/MOE/logs/dl_$(echo "$repo" | tr '/' '_').log"
  local t0=$(date +%s); local rc=1
  for attempt in 1 2 3 4 5 6 7 8; do
    hf download "$repo" --revision "$rev" --include "*.safetensors" --include "*.json" --include "*.txt" \
      --include "*.model" --include "tokenizer*" >> "$log" 2>&1
    rc=$?; [ $rc -eq 0 ] && break
    echo "$(date +%T) $repo attempt $attempt failed rc=$rc, retrying in 20s" >> "$log"; sleep 20
  done
  echo "$(date -u +%FT%TZ) DONE $repo@$rev rc=$rc elapsed=$(( $(date +%s) - t0 ))s free_after=$(df -BG --output=avail /opt/dlami/nvme | tail -1)"
}
dl "${1:-mistralai/Mixtral-8x22B-v0.1}" "${2:-e1cd34ff1747406fb2277635ed25242803009bc2}"
