#!/usr/bin/env bash
# Phase 11 X9, agent p11-tests (LOW priority GPU jobs p11lo-tests-*; they yield to high-priority jobs in scripts/gpu_queue.sh).
#  (a) twin-reference keep (keep_cf) for the X10 repair rankings (RelP-cf, RelP-cf + routing weight, no half rule; RelP, IG 2 / 8 steps,
#      RelP + 2-step interpolation and exact re-evaluated on the same masks) on the 23 X10 cells:
#        SVA x 6 models (scripts/relp_p11_tests_kcf_sva.py, wraps p10-x1's runner) and CounterFact x 2 + l_ioi / l_bind / e3_e2a x 5
#        (scripts/relp_p11_tests_kcf_r3.py, run3's role-unit masks + moetrace.relp_moe_p10_eval.run_addback_kcf)
#        -> results/relp_p11/tests/<model>/<task>/kcf/
#  (b) neuron-level RelP-cf on SVA for the six X10 SVA models: scores (relp, relp_nohalf, relp_cf, relp_cf_rw at endpoint B) and the
#      held-out neuron add-back under the four interventions (scripts/relp_p11_tests_neurons.py)
#        -> results/relp_p11/tests/<model>/<task>/{nscores,naddback}/
# Resumable: complete run dirs are skipped, incomplete ones moved aside. Failures -> logs/PROGRESS.md "[p11-tests] FAIL ...".
# Launch detached:  setsid nohup bash scripts/relp_p11_tests_chain.sh > logs/relp_p11_tests_chain.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_p11_tests_chain.log
JOBLOG=logs/relp_p11_tests_jobs.log
H=/opt/dlami/nvme/hf/hub
O=results/relp_p11/tests
declare -A DIRS=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [qwen3_4b]=$H/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da
  [llama31_8b]=$H/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f)
declare -A GB=([qwen3]=7 [mixtral]=6 [olmoe]=7 [qwen3_4b]=7 [mistral7b]=7 [llama31_8b]=7)
SVA_TASKS="simple nounpp rc within_rc"
MODELS="olmoe qwen3_4b mistral7b llama31_8b qwen3 mixtral"
log() { echo "$(date -u +%FT%TZ) [p11-tests/chain] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p11-tests] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fails=0
fail() { fails=$((fails + 1)); progress "FAIL $* ($JOBLOG)"; log "FAIL $*"; }
aside() { [ -e "$1" ] && ! complete "$1" && { mv "$1" "${1}_incomplete_$(date +%s)"; log "moved incomplete $1 aside"; }; return 0; }
q() { local name=$1; shift; bash scripts/gpu_queue.sh "$name" -- "$@" >> "$JOBLOG" 2>&1; }
sva_args() { local b=results/relp_sva_moe/$1/paper/$2
  echo "--model-dir ${DIRS[$1]} --manifest-dir data/relp_sva/$1_paper_v1 --task $2 --verification $b/verify/verification.json --phase7-dir $b"; }

kcf_sva() {   # model task
  local k=$1 t=$2 d=$O/$1/$2/kcf
  if complete "$d" && grep -q p11_wrapper "$d/run_meta.json"; then log "skip kcf $k/$t (complete)"; return 0; fi
  aside "$d"; log "start kcf $k/$t"
  # shellcheck disable=SC2046
  q "p11lo-tests-kcf-$k-$t" "$PY" scripts/relp_p11_tests_kcf_sva.py $(sva_args $k $t) --output-dir "$d" --gb "${GB[$k]}" \
    || { aside "$d"; q "p11lo-tests-kcf-$k-$t" "$PY" scripts/relp_p11_tests_kcf_sva.py $(sva_args $k $t) --output-dir "$d" --gb 2; } \
    || { fail "X9a kcf $k/$t"; return 1; }
  log "end kcf $k/$t"
}
kcf_r3() {    # model task
  local k=$1 t=$2 d=$O/$1/$2/kcf man b
  if [ "$t" = counterfact ]; then man=data/relp_p8/${k}_counterfact_v1; b=results/relp_p8/$k/counterfact
  else man=data/relp_p9/${k}_${t}_v1; b=results/relp_p9/$k/$t; fi
  if complete "$d"; then log "skip kcf $k/$t (complete)"; return 0; fi
  aside "$d"; log "start kcf $k/$t"
  q "p11lo-tests-kcf-$k-$t" "$PY" scripts/relp_p11_tests_kcf_r3.py --model-dir "${DIRS[$k]}" --manifest-dir "$man" --task "$t" \
      --base-dir "$b" --output-dir "$d" --gb "${GB[$k]}" --bucket-batch 4 \
    || { aside "$d"; q "p11lo-tests-kcf-$k-$t" "$PY" scripts/relp_p11_tests_kcf_r3.py --model-dir "${DIRS[$k]}" --manifest-dir "$man" \
           --task "$t" --base-dir "$b" --output-dir "$d" --gb 2 --bucket-batch 1; } \
    || { fail "X9a kcf $k/$t"; return 1; }
  log "end kcf $k/$t"
}
neur() {      # model task
  local k=$1 t=$2 ds=$O/$1/$2/nscores dn=$O/$1/$2/naddback
  if ! complete "$ds"; then
    aside "$ds"; log "start nscores $k/$t"
    # shellcheck disable=SC2046
    q "p11lo-tests-nscores-$k-$t" "$PY" scripts/relp_p11_tests_neurons.py scores $(sva_args $k $t) --output-dir "$ds" --chunk 300 \
      || { aside "$ds"; q "p11lo-tests-nscores-$k-$t" "$PY" scripts/relp_p11_tests_neurons.py scores $(sva_args $k $t) --output-dir "$ds" --chunk 60; } \
      || { fail "X9b nscores $k/$t"; return 1; }
  fi
  if complete "$dn"; then log "skip naddback $k/$t (complete)"; return 0; fi
  aside "$dn"; log "start naddback $k/$t"
  # shellcheck disable=SC2046
  q "p11lo-tests-nadd-$k-$t" "$PY" scripts/relp_p11_tests_neurons.py naddback $(sva_args $k $t) --output-dir "$dn" \
    || { aside "$dn"; q "p11lo-tests-nadd-$k-$t" "$PY" scripts/relp_p11_tests_neurons.py naddback $(sva_args $k $t) --output-dir "$dn" --label-gb 1.5; } \
    || { fail "X9b naddback $k/$t"; return 1; }
  log "end naddback $k/$t"
}

log "chain start"
progress "X9 chain start (scripts/relp_p11_tests_chain.sh; low priority p11lo-tests-*): (a) keep_cf for the repair rankings on the 23 X10 cells, (b) neuron-level RelP-cf on SVA x 6 models"
for k in $MODELS; do for t in $SVA_TASKS; do kcf_sva $k $t; done; done
progress "X9a SVA keep_cf done (24 task cells; failures so far: $fails)"
for k in olmoe qwen3_4b mistral7b qwen3 mixtral; do
  cells="l_ioi l_bind e3_e2a"; { [ $k = qwen3 ] || [ $k = mixtral ]; } && cells="counterfact $cells"
  for t in $cells; do kcf_r3 $k $t; done
done
progress "X9a other-task keep_cf done (17 cells; failures so far: $fails)"
.venv-analysis/bin/python scripts/relp_p11_tests_a1.py >> logs/relp_p11_tests_analysis.log 2>&1 || log "A1 analysis failed (logs/relp_p11_tests_analysis.log)"
for k in $MODELS; do for t in $SVA_TASKS; do neur $k $t; done; done
progress "X9b neuron-level RelP-cf done (24 task cells; failures so far: $fails)"
.venv-analysis/bin/python scripts/relp_p11_tests_a1.py >> logs/relp_p11_tests_analysis.log 2>&1 || log "A1 analysis failed (logs/relp_p11_tests_analysis.log)"
if [ $fails -eq 0 ]; then progress "X9 chain DONE (keep_cf 41 task cells, neuron-level RelP-cf 24 task cells; 0 failures)"; else
  progress "X9 chain ended with $fails failures (see $LOG); re-run the chain to resume"; fi
log "chain end (fails=$fails)"
