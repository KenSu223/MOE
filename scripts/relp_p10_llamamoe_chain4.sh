#!/usr/bin/env bash
# Phase 10 (p10-llamamoe): the six step-4 tasks of the neuron-sharing comparison (l_ioi, l_bind, l_ant, l_prop, l_ind, e3_e2a) for
# the two LLaMA-MoE v2 checkpoints and their dense parent, LOW priority (GPU job names p10lo-llamamoe-*, logs/gpu_queue_lowprio.txt).
# Waits for each model's stage-1 gate (results/relp_sva_moe/<key>/gate.json "go": true; written by scripts/relp_p10_llamamoe_chain.sh).
#  per model: candidates exist (CPU, data/relp_p9/<key>_scan) -> scan (GPU: margins of every candidate pair / probe) -> case sets
#  (CPU, Phase-6 rules) -> manifests data/relp_p9/<key>_<cell>_v1 (CPU)   [scripts/relp_p10_llamamoe_p9prep.py]
#  per cell, as Phase-9 chains D / G (scripts/relp_moe_p8_run3.py and relp_moe_p9_run4.py through scripts/relp_p10_llamamoe_engine.py):
#  verify -> rules -> path (8 steps; 2 length buckets per pass) -> patch (role grid, discovery, denoise) -> addback (--nominate)
#  -> neurons -> neuronpatch.   Stage ends: PROGRESS "[p10-llamamoe] DONE step4 <key>/<cell>", "DONE step4 <key>".
# Launch:  setsid nohup bash scripts/relp_p10_llamamoe_chain4.sh > logs/relp_p10_llamamoe_chain4.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
AD=scripts/relp_p10_llamamoe_engine.py
LOG=logs/relp_p10_llamamoe_chain4.log
JOBS=logs/relp_p10_llamamoe_jobs4.log
MODELS=${P10LM4_MODELS:-"llamamoe2_top2 llamamoe2_res llama3_8b_instruct"}
CELLS=${P10LM4_CELLS:-"l_ioi l_bind l_ant l_prop l_ind e3_e2a"}
SUB=${P10LM4_SUB:-1500}
CHUNK=${P10LM4_CHUNK:-25}
log() { echo "$(date -u +%FT%TZ) [p10-llamamoe/chain4] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-llamamoe] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
mdir() { $PY -c "import sys; sys.path.insert(0, 'scripts'); import relp_p10_llamamoe_common as C; print(C.model_dir('$1'))"; }
fail=0
step() {  # step <key> <cell> <sub> <runner> <args...>
  local k=$1 cell=$2 sub=$3 runner=$4; shift 4
  local b=results/relp_p9/$k/$cell
  complete "$b/$sub" && { log "skip $k/$cell/$sub (complete)"; return 0; }
  [ -e "$b/$sub" ] && { mv "$b/$sub" "$b/${sub}_incomplete_$(date +%s)"; log "moved incomplete $b/$sub aside"; }
  log "start $k-$cell-$sub"
  bash scripts/gpu_queue.sh "p10lo-llamamoe-$k-$cell-$sub" -- "$PY" "$AD" --runner "$runner" "$@" >> "$JOBS" 2>&1
  local rc=$?
  log "end $k-$cell-$sub rc=$rc"
  [ $rc -ne 0 ] && { fail=1; progress "FAIL step4 $k/$cell/$sub rc=$rc ($JOBS)"; }
  return $rc
}
log "chain4 start (models $MODELS; cells $CELLS)"
for k in $MODELS; do
  while [ ! -f "results/relp_sva_moe/$k/gate.json" ]; do sleep 900; done
  grep -q '"go": true' "results/relp_sva_moe/$k/gate.json" || { log "skip $k (gate: stop)"; continue; }
  S=data/relp_p9/${k}_scan
  [ -f "$S/candidates.parquet" ] || $PY scripts/relp_p10_llamamoe_p9prep.py candidates $k >> "$LOG" 2>&1
  if [ ! -f "$S/scan_meta.json" ]; then
    log "start $k scan"
    bash scripts/gpu_queue.sh "p10lo-llamamoe-$k-p9scan" -- "$PY" scripts/relp_p10_llamamoe_p9prep.py scan $k >> "$JOBS" 2>&1 \
      || { fail=1; progress "FAIL step4 scan $k"; continue; }
  fi
  [ -f "$S/casesets_summary.json" ] || $PY scripts/relp_p10_llamamoe_p9prep.py casesets $k >> "$LOG" 2>&1 || { fail=1; progress "FAIL step4 casesets $k"; continue; }
  [ -f "$S/cells_summary.json" ] || $PY scripts/relp_p10_llamamoe_p9prep.py cells $k $CELLS >> "$LOG" 2>&1 || { fail=1; progress "FAIL step4 manifests $k"; continue; }
  MD=$(mdir $k)
  ndone=0
  for cell in $CELLS; do
    man=data/relp_p9/${k}_${cell}_v1
    [ -f "$man/manifest.json" ] || { log "no manifest for $k/$cell (case set insufficient?)"; continue; }
    C=(--model-dir "$MD" --manifest-dir "$man" --task "$cell" --base-dir "results/relp_p9/$k/$cell")
    step $k $cell verify relp_moe_p8_run3 verify "${C[@]}" --sub-rows "$SUB" || { progress "VERIFY FAILED step4 $k/$cell"; continue; }
    step $k $cell rules relp_moe_p8_run3 rules "${C[@]}" --sub-rows "$SUB" || continue
    step $k $cell path relp_moe_p8_run3 path "${C[@]}" --sub-rows "$SUB" --chunk "$CHUNK" --bucket-batch 2
    step $k $cell patch relp_moe_p8_run3 patch "${C[@]}" --sub-rows "$SUB" --patch-splits discovery --patch-positions roles --directions denoise --buf-gb 3 || continue
    step $k $cell addback relp_moe_p8_run3 addback "${C[@]}" --sub-rows "$SUB" --nominate --buf-gb 3
    step $k $cell neurons relp_moe_p9_run4 neurons "${C[@]}"
    step $k $cell neuronpatch relp_moe_p9_run4 neuronpatch "${C[@]}"
    complete "results/relp_p9/$k/$cell/neuronpatch" && { ndone=$((ndone+1)); progress "DONE step4 $k/$cell"; }
  done
  progress "DONE step4 $k ($ndone cells complete)"
done
[ $fail -eq 0 ] && progress "DONE chain4 (step-4 tasks; 0 failures)" || progress "chain4 ended with failures (see $LOG)"
log "chain4 end (fail=$fail)"
