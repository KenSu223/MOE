#!/usr/bin/env bash
# Phase 10 (2026-11-23): Llama-3.1-8B (base) for the RelP-paper reproduction. Source = NousResearch/Meta-Llama-3.1-8B at a pinned
# revision, whose files are identical to the gated meta-llama/Llama-3.1-8B (same LFS sha256 for every shard, same git blob ids for
# config / tokenizer / LICENSE; checked 2026-11-23 via the Hugging Face API). Llama 3.1 Community License applies.
set -euo pipefail
export HF_HOME=/opt/dlami/nvme/hf
cd "$(dirname "$0")/.."
.venv-relp/bin/hf download NousResearch/Meta-Llama-3.1-8B --revision 1f47e50cdbe801ad8a5174156ec3a0655108fb9f \
  --include "*.json" --include "*.safetensors" --include "LICENSE" --include "USE_POLICY.md" >> logs/relp_p10_llama_download.log 2>&1
SNAP=/opt/dlami/nvme/hf/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f
cd "$SNAP"
sha256sum model-0000*-of-00004.safetensors > /tmp/llama31_sha.txt
cat /tmp/llama31_sha.txt >> /home/ubuntu/MOE/logs/relp_p10_llama_download.log
grep -q f8b9704ab09cdeb097aa4a0a24bca96f906eec36bad63ab495bc21475058601b /tmp/llama31_sha.txt
grep -q c28b25e7541751056ee126627e007f8d4288319733285e9f7b17b9ff6eb313f0 /tmp/llama31_sha.txt
grep -q d8e9504dd4e4a146d484c52a97584ec14dac92237c46b064934af67a85e7d383 /tmp/llama31_sha.txt
grep -q e4486f35c040f683f7d790354f66c169c109eb9fa0954a4a35d7c458a108405d /tmp/llama31_sha.txt
echo "$(date -u +%FT%H:%MZ) [p10] Llama-3.1-8B downloaded and verified (4 shards = official sha256): $SNAP" >> /home/ubuntu/MOE/logs/PROGRESS.md
# 2026-11-23 fix: one --include per pattern (the first version listed the patterns after one --include, so the CLI took
# them as file names and skipped the json files; agent p10-llama fetched them at the pinned revision).
