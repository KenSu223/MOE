#!/usr/bin/env bash
# Phase 10, agent p10-methods: X10 (tier 2, low priority: job names p10lo-methods-*) = cheap repair of RelP's early-site miss.
#   SVA x Qwen3 / Mixtral-8x7B / OLMoE / Qwen3-4B / Mistral-7B / Llama-3.1-8B:
#     cfrules  single-pass product-rule variants (relp_cf, relp_cf_rw, relp_gatedet, relp_lxt, relp_nohalf; endpoints B, A)
#     path     one 4-step input path -> RelP + input interpolation / IG over the inputs with 1 / 2 / 4 steps, both forms, ends B / A / T
#     repair   held-out add-back (all four interventions) of these rankings (scripts/relp_moe_p9_run.py addback --extra-scores)
#   Before X10: exact Qwen3 X8 sub-games (x8sub) on simple / nounpp.
#   CounterFact (Qwen3, Mixtral) and l_ioi / l_bind / e3_e2a (Qwen3, Mixtral, OLMoE, Qwen3-4B, Mistral-7B): the same through
#     scripts/relp_moe_p10_methods_run3.py (rules, path, addback with keep / remove).
# Waits for the main chain's end line (X10 after X8 / X2 / X6). Resumable; one GPU job per cell.
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_methods_chain_repair.sh > logs/relp_moe_p10_methods_chain_repair.out 2>&1 < /dev/null &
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
  [mistral7b]=$H/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da
  [llama31_8b]=$H/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f)
declare -A PCH=([qwen3]=150 [mixtral]=60 [olmoe]=150 [qwen3_4b]=100 [mistral7b]=100 [llama31_8b]=100)
TASKS="simple nounpp rc within_rc"
log() { echo "$(date -u +%FT%TZ) [p10-methods/repair] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-methods] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fails=0
fail() { fails=$((fails + 1)); progress "FAIL $*"; }
job() {
  local key=$1 task=$2 sub=$3 tag=$4; shift 4
  local b=results/relp_sva_moe/$key/paper/$task dir=results/relp_sva_moe/$key/paper/$task/$sub
  if complete "$dir"; then log "skip $key/$task/$sub (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  log "start $key/$task/$sub"
  bash scripts/gpu_queue.sh "$tag-$key-$task" -- "$@" --model-dir "${DIRS[$key]}" --manifest-dir "data/relp_sva/${key}_paper_v1" \
    --task "$task" --verification "$b/verify/verification.json" --phase7-dir "$b" --output-dir "$dir" \
    >> "logs/relp_moe_p10_methods_jobs_${key}.log" 2>&1
  local rc=$?
  log "end $key/$task/$sub rc=$rc"
  return $rc
}
job3() {
  local key=$1 task=$2 man=$3 b=$4 cmd=$5; shift 5
  local sub; case $cmd in rules) sub=p10_cfrules;; path) sub=p10_path;; addback) sub=p10_repair;; neurons) sub=p10_neurons;; naddback) sub=p10_naddback;; esac
  local dir=$b/$sub
  if complete "$dir"; then log "skip $key/$task/$sub (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  log "start $key/$task/$sub"
  bash scripts/gpu_queue.sh "p10lo-methods-r3$cmd-$key-$task" -- "$PY" scripts/relp_moe_p10_methods_run3.py "$cmd" --model-dir "${DIRS[$key]}" \
    --manifest-dir "$man" --task "$task" --base-dir "$b" "$@" >> "logs/relp_moe_p10_methods_jobs_${key}.log" 2>&1
  local rc=$?
  log "end $key/$task/$sub rc=$rc"
  return $rc
}
M="$PY scripts/relp_moe_p10_methods_run.py"
P9() { case $1 in qwen3|mixtral|olmoe) echo "$PY" scripts/relp_moe_p9_run.py ;; *) echo "$PY" scripts/relp_p10_llama_engine.py --runner relp_moe_p9_run ;; esac; }

log "repair chain waiting for the main chain (X10 runs after X8 / X2 / X6)"
until grep -qE "\[p10-methods\] main chain (DONE|ended)" logs/PROGRESS.md; do sleep 120; done
log "repair chain start"
# X8 addition (coordinator 2026-11-24): exact sub-games for Qwen3 (top 8 units by sampled Shapley value, 2^8 subsets, 40 pairs),
# SVA simple + nounpp, low priority, before X10 (cap ~1.5 GPU-h)
for task in simple nounpp; do
  job qwen3 $task p10_x8sub p10lo-methods-x8sub $M x8sub --pairs 40 --sub-units 8 || fail "X8 qwen3/$task x8sub"
done
.venv-analysis/bin/python scripts/relp_moe_p10_methods_x8_analyze.py --models qwen3 --sub p10_x8sub \
  --out-dir results/relp_p10/shapley/qwen3_sub8 --table results/tables/relp_moe_p10_shapley_qwen3sub8.md \
  --fig-prefix results/figures/relp_moe_p10_shapley_qwen3sub8 >> logs/relp_moe_p10_methods_analysis.log 2>&1 || log "x8sub analysis failed"
progress "DONE X8 qwen3 sub-games"
for key in qwen3 mixtral olmoe qwen3_4b mistral7b llama31_8b; do
  for task in $TASKS; do
    job $key $task p10_cfrules p10lo-methods-cfrules $M cfrules --pairs 0 --chunk 300 \
      || job $key $task p10_cfrules p10lo-methods-cfrules $M cfrules --pairs 0 --chunk 60 || fail "X10 $key/$task cfrules"
    job $key $task p10_path p10lo-methods-path $M path --pairs 0 --path-steps 4 --coarse 1 2 4 --chunk ${PCH[$key]} \
      || job $key $task p10_path p10lo-methods-path $M path --pairs 0 --path-steps 4 --coarse 1 2 4 --chunk 30 || fail "X10 $key/$task path"
    b=results/relp_sva_moe/$key/paper/$task
    pdir=p8_path; [ -d $b/p9_path8 ] && pdir=p9_path8
    P=p10_path/scores_path.npz; Q=p10_cfrules/scores_B.npz
    ex="relp1T=$P:relp_path1_T relp2T=$P:relp_path2_T relp4T=$P:relp_path4_T relp2B=$P:relp_path2_B relp2A=$P:relp_path2_A"
    ex="$ex relp4B=$P:relp_path4_B relp4A=$P:relp_path4_A relpstd4T=$P:relp_std4_T ig2T=$P:grad_rw_path2_T ig4T=$P:grad_rw_path4_T"
    ex="$ex igstd4T=$P:grad_rw_std4_T relp8=$pdir/scores_path.npz:relp cf=$Q:relp_cf cfrw=$Q:relp_cf_rw gatedet=$Q:relp_gatedet"
    ex="$ex lxt=$Q:relp_lxt nohalf=$Q:relp_nohalf"
    rk="relp relp_signed ig_signed exact_signed"
    for x in $ex; do rk="$rk ${x%%=*}_signed"; done
    job $key $task p10_repair p10lo-methods-repair $(P9 $key) addback --extra-scores $ex --rankings $rk || fail "X10 $key/$task repair"
  done
  progress "DONE X10 sva $key"
done
for model in qwen3 mixtral olmoe qwen3_4b mistral7b; do
  cells="l_ioi l_bind e3_e2a"
  [ $model = qwen3 ] || [ $model = mixtral ] && cells="counterfact $cells"
  for task in $cells; do
    if [ $task = counterfact ]; then man=data/relp_p8/${model}_counterfact_v1; b=results/relp_p8/$model/counterfact
    else man=data/relp_p9/${model}_${task}_v1; b=results/relp_p9/$model/$task; fi
    [ -f $man/manifest.json ] || { log "no manifest $man"; continue; }
    job3 $model $task $man $b rules --bucket-batch 4 || job3 $model $task $man $b rules --bucket-batch 1 || fail "X10 $model/$task rules"
    job3 $model $task $man $b path --chunk 40 --bucket-batch 4 || job3 $model $task $man $b path --chunk 15 --bucket-batch 1 || fail "X10 $model/$task path"
    job3 $model $task $man $b addback --bucket-batch 4 || job3 $model $task $man $b addback --bucket-batch 1 --kr-gb 2 || fail "X10 $model/$task addback"
  done
  progress "DONE X10 other-tasks $model"
done
.venv-analysis/bin/python scripts/relp_moe_p10_methods_analyze.py repair >> logs/relp_moe_p10_methods_analysis.log 2>&1 || log "repair analysis failed"
[ $fails -eq 0 ] && progress "repair chain DONE (X10 + product rules)" || progress "repair chain ended with $fails failures (see $LOG)"
log "repair chain end (fails=$fails)"
