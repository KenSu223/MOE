#!/usr/bin/env bash
# Phase 11, agent p11-theory: X5 (unit states along the input path, 16 steps, X8 pairs) for the six X8 models on disk
# (Mixtral-8x22B was deleted 2026-11-24; its X8 data stay usable for A2 / A6 but it has no path states).
# One low-priority GPU job per model (all four SVA tasks in one streamed pass); resumable (complete run dirs are skipped).
# Launch detached:  setsid nohup bash scripts/relp_p11_theory_chain.sh > logs/relp_p11_theory_chain.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [qwen3_4b]=$H/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da
  [llama31_8b]=$H/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f)
log() { echo "$(date -u +%FT%TZ) [p11-theory/chain] $*"; }
progress() { echo "$(date -u +%FT%TZ) [p11-theory] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fails=0
for key in olmoe qwen3_4b mistral7b llama31_8b mixtral qwen3; do
  dir=results/relp_p11/theory/path/$key
  if complete "$dir"; then log "skip $key (complete)"; continue; fi
  [ -e "$dir" ] && mv "$dir" "${dir}_incomplete_$(date +%s)"
  log "start $key"
  bash scripts/gpu_queue.sh "p11lo-theory-path-$key" -- "$PY" scripts/relp_p11_theory_path.py --model-key "$key" \
    --model-dir "${DIRS[$key]}" --manifest-dir "data/relp_sva/${key}_paper_v1" --output-dir "$dir" --steps 16 --pairs 40 \
    >> logs/relp_p11_theory_jobs.log 2>&1
  rc=$?
  log "end $key rc=$rc"
  if [ $rc -ne 0 ]; then fails=$((fails + 1)); progress "FAIL X5 path $key rc=$rc (logs/relp_p11_theory_jobs.log)"; fi
done
if [ $fails -eq 0 ]; then progress "DONE X5 path states (6 models; Mixtral-8x22B deleted, skipped)"; else progress "X5 chain ended with $fails failures"; fi
log "chain end (fails=$fails)"
