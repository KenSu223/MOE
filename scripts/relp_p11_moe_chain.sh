#!/usr/bin/env bash
# Phase 11 agent p11-moe: detached, resumable GPU chain (finished outputs are skipped by the scripts themselves).
# Order: X8 corpus routing (5 MoEs) -> X3 MoE games (LLaMA-MoE x2) -> X3 parent games -> X4 dense neuron games.
# Every job goes through scripts/gpu_queue.sh with a low-priority name (p11lo-moe-*); failures are logged to logs/PROGRESS.md.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/opt/dlami/nvme/hf
PY=.venv/bin/python
LOG=logs/relp_p11_moe_jobs.log
TASKS="simple nounpp rc within_rc"
fails=0
run() {   # run <job-name> <command...>
  local name="$1"; shift
  echo "$(date -u +%FT%TZ) >>> $name: $*" >> "$LOG"
  bash scripts/gpu_queue.sh "$name" -- "$@" >> "$LOG" 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    fails=$((fails+1))
    echo "$(date -u +%FT%TZ) [p11-moe] FAIL $name rc=$rc (see $LOG)" >> logs/PROGRESS.md
  fi
  return 0
}
stage() { echo "$(date -u +%FT%TZ) [p11-moe] chain: $*" >> logs/PROGRESS.md; }

stage "start (X8 corpus, X3, X4)"
for k in llamamoe2_top2 llamamoe2_res olmoe qwen3 mixtral; do
  [ -f results/relp_p11/moe/corpus/$k/run_meta.json ] && grep -q '"complete"' results/relp_p11/moe/corpus/$k/run_meta.json && continue
  run p11lo-moe-x8-$k $PY scripts/relp_p11_moe_corpus.py run --model $k
done
stage "X8 corpus routing done"
for k in llamamoe2_top2 llamamoe2_res; do
  for t in $TASKS; do
    run p11lo-moe-x3moe-$k-$t $PY scripts/relp_p11_moe_games.py moe --model $k --task $t
  done
done
stage "X3 MoE games done"
for k in llamamoe2_top2 llamamoe2_res; do
  for t in $TASKS; do
    run p11lo-moe-x3par-$k-$t $PY scripts/relp_p11_moe_games.py parent --partition $k --task $t
  done
done
stage "X3 parent games done"
for k in qwen3_4b llama31_8b mistral7b; do
  for t in $TASKS; do
    run p11lo-moe-x4-$k-$t $PY scripts/relp_p11_moe_games.py neurons --model $k --task $t
  done
done
stage "X4 neuron games done"
if [ -f scripts/relp_p11_moe_chain2.sh ]; then
  stage "handing over to scripts/relp_p11_moe_chain2.sh"
  bash scripts/relp_p11_moe_chain2.sh
fi
stage "chain ended, failures: $fails"
