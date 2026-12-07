#!/usr/bin/env bash
# Phase 10 (p10-llamamoe), stage 1: download the two LLaMA-MoE v2 checkpoints and their exact dense parent at the pinned revisions
# (one --include per pattern: a list after a single --include is parsed as file names), sequentially (parallel high-performance
# xet downloads OOM on this machine), with provenance checks through the Hugging Face API before and after
# (scripts/relp_p10_llamamoe_hfapi.py: NousResearch/Meta-Llama-3-8B-Instruct = meta-llama/Meta-Llama-3-8B-Instruct file for file;
# every local shard's sha256 = the listing's LFS sha256). ~48 GB on the NVMe. Idempotent (hf download skips complete files).
set -euo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
LOG=logs/relp_p10_llamamoe_download.log
PY=.venv-relp/bin/python
progress() { echo "$(date -u +%FT%TZ) [p10-llamamoe] $*" >> logs/PROGRESS.md; }
echo "$(date -u +%FT%TZ) download start; NVMe free: $(df -h /opt/dlami/nvme | tail -1 | awk '{print $4}')" >> $LOG
$PY scripts/relp_p10_llamamoe_hfapi.py pre >> $LOG 2>&1
for spec in "llama-moe/LLaMA-MoE-v2-3_8B-2_8-sft@4f1c13a24d3fdd3f074c965194c5b67870fcbcab" \
            "llama-moe/LLaMA-MoE-v2-3_8B-residual-sft@a7c9b55c155a64d21a810cfe26ddeee74998b202" \
            "NousResearch/Meta-Llama-3-8B-Instruct@53346005fb0ef11d3b6a83b12c895cca40156b6c"; do
  repo=${spec%@*}; rev=${spec#*@}
  echo "$(date -u +%FT%TZ) $repo@$rev" >> $LOG
  .venv-relp/bin/hf download "$repo" --revision "$rev" --include "*.safetensors" --include "*.json" --include "*.py" \
      --include "LICENSE" --include "USE_POLICY.md" --include "README.md" >> $LOG 2>&1
done
$PY scripts/relp_p10_llamamoe_hfapi.py post >> $LOG 2>&1
echo "$(date -u +%FT%TZ) download done; NVMe free: $(df -h /opt/dlami/nvme | tail -1 | awk '{print $4}')" >> $LOG
progress "DONE download (LLaMA-MoE-v2 top-2 @4f1c13a2, residual @a7c9b55c, Llama-3-8B-Instruct @53346005 = meta-llama file for file; shard sha256 = LFS sha256; results/relp_sva_moe/<key>/provenance/)"
