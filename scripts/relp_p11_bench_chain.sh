#!/usr/bin/env bash
# Phase 11 X2 (agent p11-arora): the original RelP benchmark (IOI, RelP Table 5) + the SVA early-site check, with the RelP authors'
# TransformerLens fork (scripts/relp_p11_bench.py; env /home/ubuntu/ext/relp_bench_env/.venv). One GPU-queue job per (command, model).
# Starts after X1's first model (Llama-3.1-8B) has its RESULT line, so X1 keeps the GPU first. Resumable (skips existing outputs).
# Launch: setsid nohup bash scripts/relp_p11_bench_chain.sh > logs/relp_p11_bench_chain.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
export WANDB_MODE=disabled
PB=/home/ubuntu/ext/relp_bench_env/.venv/bin/python
PA=/home/ubuntu/MOE/.venv-analysis/bin/python
B=scripts/relp_p11_bench.py
JOBS=logs/relp_p11_bench_jobs.log
progress() { echo "$(date -u +%FT%TZ) [p11-arora] $*" >> logs/PROGRESS.md; }
log() { echo "$(date -u +%FT%TZ) [p11-arora/bench] $*"; }
until grep -q "\[p11-arora\] RESULT llama31_8b" logs/PROGRESS.md || grep -q "\[p11-arora\] FAIL analysis after llama31_8b" logs/PROGRESS.md; do sleep 60; done
nf=0
job() {  # job <out-file> <name> <cmd...>
  local f=$1 name=$2; shift 2
  [ -f "$f" ] && return 0
  log "start $name"
  bash scripts/gpu_queue.sh "$name" -- "$@" >> $JOBS 2>&1
  local rc=$?
  log "end $name rc=$rc"
  [ $rc -ne 0 ] && { nf=$((nf+1)); progress "FAIL $name rc=$rc ($JOBS)"; }
}
R=results/relp_p11/bench
for m in gpt2 pythia410m qwen2_0p5b gemma2_2b qwen2_7b; do
  pre=""
  [ $m = gemma2_2b ] && pre="env HF_HUB_CACHE=/home/ubuntu/MOE/results/relp_p11/arora/hf_alias/hub HF_HUB_OFFLINE=1"
  job $R/ioi_$m.json p11-bench-ioi-$m $pre $PB $B ioi --model $m --n 100
  for t in simple nounpp; do
    [ $m = qwen2_7b ] && continue
    job $R/sva_${m}_$t.json p11-bench-sva-$m-$t $pre $PB $B sva --model $m --task $t --n 100
  done
done
$PA scripts/relp_p11_bench_analyze.py > logs/relp_p11_bench_analyze.log 2>&1 || { nf=$((nf+1)); progress "FAIL X2 analysis (logs/relp_p11_bench_analyze.log)"; }
[ $nf -eq 0 ] && progress "DONE X2 runs (IOI benchmark 5 models + SVA early-site check; table results/tables/relp_moe_p11_bench.md)" || progress "X2 chain ended with $nf failures"
log "end (failures: $nf)"
