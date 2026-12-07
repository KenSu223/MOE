#!/usr/bin/env bash
# Phase 10 X1 follow-up (coordinator, 2026-11-24; agent p10-x1): keep_cf (and, as a check, remove_cf) = the twin sentence B as the
# frozen reference, the missing cell of (twin vs mean) x (set vs rest). Separate from the X1 keep / remove chain (not modified).
#  1. SVA, Mixtral-8x22B first (its checkpoint is deleted after every agent has logged; '[p10-x1] DONE mixtral22 all'), then
#     OLMoE simple with keep_cf + remove_cf (remove_cf = the add-back's noise, real-data check), then the other SVA cells:
#     scripts/relp_moe_p10_x1_kcf.py -> results/relp_sva_moe/<model>/paper/<task>/p10_kcf/ (labels of p9_addback, every ranking).
#  2. the non-SVA X1 cells: scripts/relp_moe_p8_run3.py addback --nominate --kcf (signed rankings + random + all-units label)
#     -> <base>/p10_kcf/ (dense models through scripts/relp_dense_verify.py).
# PROGRESS: "[p10-x1] DONE KCF <model>/<task>" per cell, "[p10-x1] DONE KCF all" at the end (only if every cell is complete).
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_x1_kcf_chain.sh > logs/relp_moe_p10_x1_kcf_chain.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_x1_kcf_chain.log
JOBLOG=logs/relp_moe_p10_x1_kcf_jobs.log
H=/opt/dlami/nvme/hf/hub
declare -A DIRS=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [mixtral22]=$H/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2
  [olmoe]=$H/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654
  [qwen3_4b]=$H/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da
  [llama31_8b]=$H/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f)
declare -A GB=([mixtral22]=4 [mixtral]=6 [qwen3]=7 [olmoe]=7 [qwen3_4b]=7 [mistral7b]=7 [llama31_8b]=7)
declare -A DENSE=([qwen3_4b]=1 [mistral7b]=1)
SVA_TASKS="simple nounpp rc within_rc"
STEP4="l_ioi l_bind l_ant l_prop l_ind e3_e2a e3_a2e e1_e2a e1_a2e e3p3_a2e"
KCF_RANK=${KCF_RANKINGS:-"exact_signed relp_signed ig_signed"}
log() { echo "$(date -u +%FT%TZ) [p10-x1/kcf] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-x1] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
yield_tier0() { while ps -eo args= | grep -Eq '^bash scripts/gpu_queue.sh p10-mech-l0e002-hf'; do sleep 30; done; }
fail=0
sva() {   # sva <model> <task> [kinds...]
  local k=$1 t=$2; shift 2
  local b=results/relp_sva_moe/$k/paper/$t
  complete "$b/p10_kcf" && { log "skip sva $k/$t (complete)"; return 0; }
  complete "$b/p9_addback" || { log "no p9_addback for $k/$t; skipped"; fail=1; return 1; }
  yield_tier0; log "start sva $k/$t"
  bash scripts/gpu_queue.sh "p10-x1-kcf-$k-$t" -- "$PY" scripts/relp_moe_p10_x1_kcf.py --model-dir "${DIRS[$k]}" \
    --manifest-dir "data/relp_sva/${k}_paper_v1" --task "$t" --verification "$b/verify/verification.json" --phase7-dir "$b" \
    --output-dir "$b/p10_kcf" --gb "${GB[$k]}" --kinds "${@:-keep_cf}" >> "$JOBLOG" 2>&1
  local rc=$?; log "end sva $k/$t rc=$rc"
  if [ $rc -ne 0 ] && ! complete "$b/p10_kcf"; then
    local half; half=$(python3 -c "print(max(1.0, ${GB[$k]} / 2))"); log "retry sva $k/$t with --gb $half"
    bash scripts/gpu_queue.sh "p10-x1-kcf-$k-$t" -- "$PY" scripts/relp_moe_p10_x1_kcf.py --model-dir "${DIRS[$k]}" \
      --manifest-dir "data/relp_sva/${k}_paper_v1" --task "$t" --verification "$b/verify/verification.json" --phase7-dir "$b" \
      --output-dir "$b/p10_kcf" --gb "$half" --kinds "${@:-keep_cf}" >> "$JOBLOG" 2>&1
    rc=$?; log "end retry sva $k/$t rc=$rc"
  fi
  if [ $rc -eq 0 ] && complete "$b/p10_kcf"; then progress "DONE KCF $k/$t"; else fail=1; progress "FAIL KCF $k/$t rc=$rc ($JOBLOG)"; return 1; fi
}
cell() {   # cell <model> <task> <manifest> <base>
  local k=$1 t=$2 man=$3 b=$4
  complete "$b/p10_kcf" && { log "skip $k/$t (complete)"; return 0; }
  yield_tier0; log "start $k/$t"
  if [ -n "${DENSE[$k]:-}" ]; then RUN=("$PY" scripts/relp_dense_verify.py --runner relp_moe_p8_run3); else RUN=("$PY" scripts/relp_moe_p8_run3.py); fi
  # shellcheck disable=SC2086
  bash scripts/gpu_queue.sh "p10-x1-kcf-$k-$t" -- "${RUN[@]}" addback --model-dir "${DIRS[$k]}" --manifest-dir "$man" --task "$t" \
    --base-dir "$b" --nominate --kcf --kcf-rankings $KCF_RANK --kcf-gb "${GB[$k]}" >> "$JOBLOG" 2>&1
  local rc=$?; log "end $k/$t rc=$rc"
  if [ $rc -ne 0 ] && ! complete "$b/p10_kcf"; then
    local half; half=$(python3 -c "print(max(1.0, ${GB[$k]} / 2))"); log "retry $k/$t with --kcf-gb $half"
    # shellcheck disable=SC2086
    bash scripts/gpu_queue.sh "p10-x1-kcf-$k-$t" -- "${RUN[@]}" addback --model-dir "${DIRS[$k]}" --manifest-dir "$man" --task "$t" \
      --base-dir "$b" --nominate --kcf --kcf-rankings $KCF_RANK --kcf-gb "$half" >> "$JOBLOG" 2>&1
    rc=$?; log "end retry $k/$t rc=$rc"
  fi
  if [ $rc -eq 0 ] && complete "$b/p10_kcf"; then progress "DONE KCF $k/$t"; else fail=1; progress "FAIL KCF $k/$t rc=$rc ($JOBLOG)"; fi
}
log "kcf chain start"
progress "KCF chain start (scripts/relp_moe_p10_x1_kcf_chain.sh): keep_cf (+ routing diagnostics) on SVA (7 models, Mixtral-8x22B first) and the 49 non-SVA X1 cells"
# 0 + 1a. ONE queue job (one lock acquisition; the queue is crowded and the 8x22B checkpoint is deleted soon): end-to-end smoke
# on OLMoE simple (keep_cf + remove_cf; remove_cf = the add-back's noise, real-data check), then Mixtral-8x22B's 4 SVA tasks.
yield_tier0
group_done() {
  complete results/relp_sva_moe/olmoe/paper/simple/p10_kcf || return 1
  local t; for t in $SVA_TASKS; do complete results/relp_sva_moe/mixtral22/paper/$t/p10_kcf || return 1; done
}
if group_done; then
  GROUP_DONE=1; log "group (tests, olmoe/simple, mixtral22) already complete"
else
  GROUP_DONE=0
fi
one() {   # model task kinds...  (inside the queue job)
  local k=$1 t=$2; shift 2; local b=results/relp_sva_moe/$k/paper/$t
  complete "$b/p10_kcf" && return 0
  "$PY" scripts/relp_moe_p10_x1_kcf.py --model-dir "${DIRS[$k]}" --manifest-dir "data/relp_sva/${k}_paper_v1" --task "$t" \
    --verification "$b/verify/verification.json" --phase7-dir "$b" --output-dir "$b/p10_kcf" --gb "${GB[$k]}" --kinds "$@"
}
export -f one complete; export PY; export DIRS_OLMOE="${DIRS[olmoe]}" DIRS_M22="${DIRS[mixtral22]}"
[ "$GROUP_DONE" = 1 ] || log "start group: tests, olmoe/simple smoke, mixtral22 x 4"
[ "$GROUP_DONE" = 1 ] || bash scripts/gpu_queue.sh p10-x1-kcf-olmoe-mixtral22 -- bash -c '
  declare -A DIRS=([olmoe]=$DIRS_OLMOE [mixtral22]=$DIRS_M22); declare -A GB=([olmoe]=7 [mixtral22]=4)
  "$PY" -m pytest tests/test_relp_moe_p10_eval.py -q -x -k "counterfactual or routing" > logs/relp_moe_p10_x1_test.out 2>&1 \
    || { echo "[group] tests failed (logs/relp_moe_p10_x1_test.out)"; exit 2; }
  one olmoe simple keep_cf remove_cf || { echo "[group] olmoe smoke failed"; exit 3; }
  for t in simple nounpp rc within_rc; do one mixtral22 $t keep_cf || echo "[group] mixtral22 $t failed"; done' >> "$JOBLOG" 2>&1
rc=$?; [ "$GROUP_DONE" = 1 ] || log "end group rc=$rc"
complete results/relp_sva_moe/olmoe/paper/simple/p10_kcf || { log "tests or OLMoE smoke failed (rc=$rc); chain stops"; progress "KCF chain stopped: tests or OLMoE smoke failed (rc=$rc; logs/relp_moe_p10_x1_test.out, $JOBLOG)"; exit 1; }
[ "$GROUP_DONE" = 1 ] || progress "DONE KCF olmoe/simple"
n22=0
for t in $SVA_TASKS; do
  if complete results/relp_sva_moe/mixtral22/paper/$t/p10_kcf; then n22=$((n22 + 1)); [ "$GROUP_DONE" = 1 ] || progress "DONE KCF mixtral22/$t"; else fail=1; progress "FAIL KCF mixtral22/$t ($JOBLOG)"; fi
done
if [ "$GROUP_DONE" = 1 ]; then :
elif [ $n22 -eq 4 ]; then
  progress "DONE mixtral22 all (keep_cf + routing diagnostics on the 4 SVA tasks, results/relp_sva_moe/mixtral22/paper/*/p10_kcf); the X1 keep / remove chain uses no Mixtral-8x22B (no step-4 / CounterFact / two-hop cells for it); nothing else of p10-x1 needs the 8x22B checkpoint"
else
  progress "KCF mixtral22 incomplete ($n22 / 4 SVA tasks; see $LOG) - agent p10-x1 decides between a re-run and NO mixtral22"
fi
# 1b. the other SVA cells
for k in olmoe qwen3_4b mistral7b llama31_8b qwen3 mixtral; do for t in $SVA_TASKS; do sva $k $t; done; done
# 2. non-SVA cells
for k in olmoe qwen3_4b mistral7b qwen3 mixtral; do
  if [ $k = qwen3 ] || [ $k = mixtral ]; then for t in counterfact twohop; do cell $k $t data/relp_p8/${k}_${t}_v1 results/relp_p8/$k/$t; done; fi
  for t in $STEP4; do
    [ -f "data/relp_p9/${k}_${t}_v1/manifest.json" ] && [ -d "results/relp_p9/$k/$t/patch" ] && cell $k $t data/relp_p9/${k}_${t}_v1 results/relp_p9/$k/$t
  done
done
missing=0
for k in mixtral22 olmoe qwen3_4b mistral7b llama31_8b qwen3 mixtral; do for t in $SVA_TASKS; do complete results/relp_sva_moe/$k/paper/$t/p10_kcf || missing=$((missing + 1)); done; done
for k in olmoe qwen3_4b mistral7b qwen3 mixtral; do
  if [ $k = qwen3 ] || [ $k = mixtral ]; then for t in counterfact twohop; do complete results/relp_p8/$k/$t/p10_kcf || missing=$((missing + 1)); done; fi
  for t in $STEP4; do [ -d "results/relp_p9/$k/$t/patch" ] && [ -f "data/relp_p9/${k}_${t}_v1/manifest.json" ] && { complete results/relp_p9/$k/$t/p10_kcf || missing=$((missing + 1)); }; done
done
if [ $missing -eq 0 ]; then progress "DONE KCF all (28 SVA + 49 non-SVA cells)"; log "kcf chain end: all complete"; else
  progress "KCF chain ended: $missing cells missing, failures=$fail (see $LOG); re-run the chain to resume"; log "kcf chain end (missing=$missing)"; fi
