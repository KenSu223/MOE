#!/usr/bin/env bash
# Phase 10, agent p10-methods (fix-up p10-methods2): re-run the X6 neuron add-back (naddback) cells of the main chain that ran
# out of GPU memory, with the memory-bounded runner scripts/relp_moe_p10_methods_run3b.py (same groups, same output format).
#   0. check: run3b on qwen3/counterfact (complete under run3) -> p10_naddback_check3b, compared row for row with
#      scripts/relp_moe_p10_methods_run3b_check.py (stops the chain if the keys differ)
#   1. per cell: wait until the main chain has passed it ('[p10-methods] DONE X6 <model>/<task>' or its end line), then, if
#      p10_naddback is not complete, run run3b (retry with half the pass budget)
#   2. after the main chain's end line: scripts/relp_moe_p10_methods_analyze.py all
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_methods_chain_fix.sh > logs/relp_moe_p10_methods_chain_fix.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_methods_chain.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [qwen3_4b]=$H/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da)
log() { echo "$(date -u +%FT%TZ) [p10-methods/fix] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-methods] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
main_done() { grep -qE "\[p10-methods\] main chain (DONE|ended)" logs/PROGRESS.md; }
fails=0
fail() { fails=$((fails + 1)); progress "FAIL $*"; }
r3b() {  # r3b <key> <task> <manifest> <base> <out-sub> <pass-gb>
  local key=$1 task=$2 man=$3 b=$4 sub=$5 gb=$6
  local dir=$b/$sub
  if complete "$dir"; then log "skip $key/$task/$sub (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  log "start $key/$task/$sub (run3b, pass-gb $gb)"
  bash scripts/gpu_queue.sh "p10-methods-fix-naddback-$key-$task" -- "$PY" scripts/relp_moe_p10_methods_run3b.py naddback \
    --model-dir "${DIRS[$key]}" --manifest-dir "$man" --task "$task" --base-dir "$b" --out-sub "$sub" --pass-gb "$gb" \
    >> "logs/relp_moe_p10_methods_jobs_${key}.log" 2>&1
  local rc=$?
  log "end $key/$task/$sub rc=$rc"
  return $rc
}

log "fix chain start"
# ---- 0. equivalence check on a cell that run3 completed
b=results/relp_p8/qwen3/counterfact
if r3b qwen3 counterfact data/relp_p8/qwen3_counterfact_v1 $b p10_naddback_check3b 1.0; then
  .venv-analysis/bin/python scripts/relp_moe_p10_methods_run3b_check.py $b/p10_naddback $b/p10_naddback_check3b > logs/relp_moe_p10_methods_run3b_check.json
  rc=$?
  log "check qwen3/counterfact run3 vs run3b rc=$rc ($(tr -d '\n ' < logs/relp_moe_p10_methods_run3b_check.json | cut -c1-300))"
  if [ $rc -eq 1 ]; then fail "X6 run3b check (keys differ; see logs/relp_moe_p10_methods_run3b_check.json)"; exit 1; fi
  progress "X6 run3b check on qwen3/counterfact: rc=$rc (0 = identical, 2 = keys identical, margins differ; logs/relp_moe_p10_methods_run3b_check.json)"
else
  fail "X6 run3b check run qwen3/counterfact"; exit 1
fi

# ---- 1. the cells of the main chain's X6 other-task loop
for cell in "qwen3 l_bind data/relp_p9/qwen3_l_bind_v1 results/relp_p9/qwen3/l_bind" \
            "mixtral l_bind data/relp_p9/mixtral_l_bind_v1 results/relp_p9/mixtral/l_bind" \
            "olmoe l_bind data/relp_p9/olmoe_l_bind_v1 results/relp_p9/olmoe/l_bind" \
            "qwen3_4b l_bind data/relp_p9/qwen3_4b_l_bind_v1 results/relp_p9/qwen3_4b/l_bind" \
            "mistral7b l_bind data/relp_p9/mistral7b_l_bind_v1 results/relp_p9/mistral7b/l_bind" \
            "qwen3 counterfact data/relp_p8/qwen3_counterfact_v1 results/relp_p8/qwen3/counterfact" \
            "mixtral counterfact data/relp_p8/mixtral_counterfact_v1 results/relp_p8/mixtral/counterfact"; do
  set -- $cell
  key=$1 task=$2 man=$3 b=$4
  until grep -qF "[p10-methods] DONE X6 $key/$task" logs/PROGRESS.md || main_done; do sleep 60; done
  if complete "$b/p10_naddback"; then log "skip $key/$task (naddback complete)"; continue; fi
  if ! complete "$b/p10_neurons"; then fail "X6 $key/$task naddback (fixed runner): p10_neurons missing"; continue; fi
  if r3b $key $task $man $b p10_naddback 4.0 || r3b $key $task $man $b p10_naddback 2.0; then
    progress "DONE X6 $key/$task naddback (fixed runner)"
  else
    fail "X6 $key/$task naddback (fixed runner)"
  fi
done

# ---- 2. analysis after the main chain's own final analysis
until main_done; do sleep 60; done
.venv-analysis/bin/python scripts/relp_moe_p10_methods_analyze.py all >> logs/relp_moe_p10_methods_analysis.log 2>&1 || log "analysis failed"
[ $fails -eq 0 ] && progress "DONE X6 fix all" || progress "X6 fix chain ended with $fails failures (see $LOG)"
log "fix chain end (fails=$fails)"
