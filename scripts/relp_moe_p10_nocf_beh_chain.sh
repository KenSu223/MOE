#!/usr/bin/env bash
# Phase 10 X7 part b (p10-gran, tier 2): behaviours without counterfactual pairs (code vs prose, German vs English) on OLMoE,
# Qwen3-30B-A3B and Mixtral-8x7B: scan -> calib -> attr -> eval per model (scripts/relp_moe_p10_nocf_run.py), one low-priority GPU
# job each, resumable (complete stages are skipped), then the CPU analysis (scripts/relp_moe_p10_nocf_beh_analyze.py).
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_nocf_beh_chain.sh > logs/relp_moe_p10_nocf_beh_chain.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_nocf_beh_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0)
declare -A CHUNK=([olmoe]=50 [qwen3]=50 [mixtral]=25)
MODELS=${BEH_MODELS:-"olmoe qwen3 mixtral"}
log() { echo "$(date -u +%FT%TZ) [p10-gran/beh] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-gran] $*" >> logs/PROGRESS.md; }
fail=0
log "chain start (models: $MODELS)"
progress "X7b chain start (scripts/relp_moe_p10_nocf_beh_chain.sh): behaviours code / English / German without counterfactuals, $MODELS"
for k in $MODELS; do
  ok=1
  for c in scan calib attr eval; do
    log "start $k $c"
    bash scripts/gpu_queue.sh "p10lo-gran-beh-$k-$c" -- "$PY" scripts/relp_moe_p10_nocf_run.py $c --model $k --model-dir "${DIRS[$k]}" \
      --chunk ${CHUNK[$k]} >> logs/relp_moe_p10_nocf_beh_jobs.log 2>&1
    rc=$?
    log "end $k $c rc=$rc"
    if [ $rc -ne 0 ]; then fail=1; ok=0; progress "FAIL X7b $k $c rc=$rc (logs/relp_moe_p10_nocf_beh_jobs.log)"; break; fi
  done
  [ $ok = 1 ] && progress "X7b model done: $k"
  /home/ubuntu/MOE/.venv-analysis/bin/python scripts/relp_moe_p10_nocf_beh_analyze.py >> logs/relp_moe_p10_nocf_beh_jobs.log 2>&1 || log "analysis failed"
done
log "chain done (failures: $fail)"
progress "X7b chain done (failures: $fail); tables results/tables/relp_moe_p10_nocf_beh.md"
