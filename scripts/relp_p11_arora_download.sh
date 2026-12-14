#!/usr/bin/env bash
# Phase 11 X1 (agent p11-arora): download Arora et al.'s gated models from byte-identical public mirrors, ONE AT A TIME (62 GB RAM;
# no parallel / xet high-performance downloads), then hash every used file against the GATED repository's metadata
# (scripts/relp_p11_arora_files.py verify). Mirror choice and evidence: results/relp_p11/arora/api/*.json, files_<key>.json.
# Order: gemma-2-2b -> Llama-3.1-8B-Instruct -> gemma-2-9b. Llama-3.1-8B (base) is already on the NVMe (Phase 10) and only verified.
# Launch detached: setsid nohup bash scripts/relp_p11_arora_download.sh > logs/relp_p11_arora_download.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
unset HF_XET_HIGH_PERFORMANCE
HF=.venv-relp/bin/hf
PY=python3
progress() { echo "$(date -u +%FT%TZ) [p11-arora] $*" >> logs/PROGRESS.md; }
log() { echo "$(date -u +%FT%TZ) [p11-arora/download] $*"; }
dl() {  # dl <repo> <rev> <include...>
  local repo=$1 rev=$2; shift 2
  local inc=(); for p in "$@"; do inc+=(--include "$p"); done
  for try in 1 2 3; do
    log "download $repo@$rev try $try"
    $HF download "$repo" --revision "$rev" "${inc[@]}" && return 0
    sleep 30
  done
  return 1
}
verify() {  # verify <key>
  if $PY scripts/relp_p11_arora_files.py verify "$1"; then progress "model $1 verified: every used file identical to the gated repository (results/relp_p11/arora/verify/files_$1.json)"; return 0
  else progress "BLOCKED $1 file hashes differ from the gated repository (results/relp_p11/arora/verify/files_$1.json)"; return 1; fi
}
verify llama31_8b
dl TitanML/gemma-2-2b c8ad297bbc7ed0d0632ab38bd7893ce6df818a69 "*.json" "*.safetensors" "tokenizer.model" && verify gemma2_2b
dl RedHatAI/Llama-3.1-8B-Instruct 83c927477af31b2c66de4c0210ae5fa04b28289b "config.json" "generation_config.json" "model.safetensors.index.json" \
   "special_tokens_map.json" "tokenizer.json" "tokenizer_config.json" "*.safetensors" && verify llama31_8b_instruct
dl SillyTilly/google-gemma-2-9b 2688680c3916aa4fc9fe342d480a5284ca6b1f89 "*.json" "*.safetensors" "tokenizer.model" \
  && dl rebnej/gemma-2-9b 13c40cc6b98563bb6826fa4d6a55ff62d5286cbf "config.json" && verify gemma2_9b
log "done"
