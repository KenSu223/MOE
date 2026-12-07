#!/usr/bin/env bash
# Phase 10, agent p10-methods: main chain after X8 on Mixtral-8x22B (waits for its end line in logs/PROGRESS.md).
#   X8  joint-effect reference at the early site for Mixtral-8x7B, the dense models (Qwen3-4B, Mistral-7B, Llama-3.1-8B),
#       Qwen3-30B-A3B and OLMoE (sampled permutations): IG over the activations at layers 0-2 (10 steps), then subset patches.
#   X2  IG over the activations, full coverage: rc / within_rc at 5 steps (Qwen3, Mixtral; 60 pairs), 10 steps on all four
#       tasks (Qwen3, Mixtral 60 pairs; OLMoE and the dense models 100 pairs) with both rules (grad_rw = Marks et al.,
#       relp = the authors' hybrid), both endpoint conventions and neuron-level scores; then held-out expert-position
#       add-back for the new rankings (scripts/relp_moe_p9_run.py addback --extra-scores ...).
#   X6  neuron-level scores (plain gradient, IG over the inputs in both forms, RelP + input interpolation; all discovery
#       pairs), then held-out neuron add-back under the four interventions.
# One GPU job per cell; resumable (complete run dirs are skipped; incomplete ones moved aside).
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_methods_chain_main.sh > logs/relp_moe_p10_methods_chain_main.out 2>&1 < /dev/null &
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
declare -A IGCH=([qwen3]=15 [mixtral]=12 [olmoe]=20 [qwen3_4b]=20 [mistral7b]=20 [llama31_8b]=20)
declare -A IGPAIRS=([qwen3]=60 [mixtral]=60 [olmoe]=100 [qwen3_4b]=100 [mistral7b]=100 [llama31_8b]=100)
TASKS="simple nounpp rc within_rc"
log() { echo "$(date -u +%FT%TZ) [p10-methods/main] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-methods] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fails=0
job() {   # job <key> <task> <sub> <jobtag> <python args...>   (args after the script: the command and its options)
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
M() { echo "$PY" scripts/relp_moe_p10_methods_run.py; }
# p9 add-back runner: MoE directly, dense / Llama through the Llama adapter (which also covers Qwen3 / Mistral dense)
P9() { case $1 in qwen3|mixtral|olmoe) echo "$PY" scripts/relp_moe_p9_run.py ;; *) echo "$PY" scripts/relp_p10_llama_engine.py --runner relp_moe_p9_run ;; esac; }
fail() { fails=$((fails + 1)); progress "FAIL $*"; }

log "main chain waiting for the X8 Mixtral-8x22B chain"
until grep -qE "\[p10-methods\] (DONE X8 mixtral22|X8 mixtral22 chain ended)" logs/PROGRESS.md; do sleep 60; done
log "main chain start"

# ---------------- X8: other models
for key in mixtral qwen3_4b mistral7b llama31_8b qwen3 olmoe; do
  for task in $TASKS; do
    job $key $task p10_igact_l02 p10-methods-igact02 $(M) igact --pairs 40 --layers 0 1 2 --steps 10 --variants grad_rw relp --chunk 40 \
      || job $key $task p10_igact_l02 p10-methods-igact02 $(M) igact --pairs 40 --layers 0 1 2 --steps 10 --variants grad_rw relp --chunk 10 \
      || fail "X8 $key/$task igact_l02"
    job $key $task p10_x8 p10-methods-x8 $(M) x8 --pairs 40 --layers 0 1 2 --max-exact 10 --perms 100 || fail "X8 $key/$task x8"
    if [ $key = qwen3 ] || [ $key = olmoe ]; then   # sampled cells: explicit forward greedy (exhaustive cells have it from the table)
      job $key $task p10_x8greedy p10-methods-x8greedy $(M) x8greedy --pairs 40 --greedy-steps 8 || fail "X8 $key/$task greedy"
    fi
  done
  progress "DONE X8 $key"
done
.venv-analysis/bin/python scripts/relp_moe_p10_methods_x8_analyze.py >> logs/relp_moe_p10_methods_analysis.log 2>&1 || log "x8 analysis failed"

# ---------------- X2: IG over the activations, full coverage
for key in qwen3 mixtral; do
  for task in rc within_rc; do
    job $key $task p10_igact5 p10-methods-igact5 $(M) igact --pairs 60 --steps 5 --variants grad_rw relp --chunk 20 \
      || job $key $task p10_igact5 p10-methods-igact5 $(M) igact --pairs 60 --steps 5 --variants grad_rw relp --chunk 6 \
      || fail "X2 $key/$task igact5"
  done
done
for key in qwen3_4b mistral7b llama31_8b olmoe qwen3 mixtral; do
  for task in $TASKS; do
    job $key $task p10_igact10 p10-methods-igact10 $(M) igact --pairs ${IGPAIRS[$key]} --steps 10 --variants grad_rw relp --neurons --chunk ${IGCH[$key]} \
      || job $key $task p10_igact10 p10-methods-igact10 $(M) igact --pairs ${IGPAIRS[$key]} --steps 10 --variants grad_rw relp --neurons --chunk 5 \
      || fail "X2 $key/$task igact10"
  done
  progress "DONE X2 igact $key"
done
for key in qwen3 mixtral olmoe qwen3_4b mistral7b llama31_8b; do
  for task in $TASKS; do
    b=results/relp_sva_moe/$key/paper/$task
    pdir=p8_path; [ -d $b/p9_path8 ] && pdir=p9_path8
    # signed versions of the Phase-9 rankings that exist only in |value| order (coordinator request): same names via --extra-scores
    ex="grad=p8_rules/scores_B.npz:grad path_relp=$pdir/scores_path.npz:relp path_grad=$pdir/scores_path.npz:grad"
    ex="$ex ig_inputs_std=$pdir/scores_path_std.npz:grad_rw"
    rk="relp relp_signed ig_signed exact_signed grad_signed path_relp_signed path_grad_signed ig_inputs_std_signed"
    if [ -f $b/p9_igact/scores_igact.npz ]; then
      ex="$ex ig_act=p9_igact/scores_igact.npz:grad_rw igact_relp=p9_igact/scores_igact.npz:relp"
      rk="$rk ig_act_signed igact_relp_signed"
    fi
    if [ -f $b/p10_igact10/scores_igact.npz ]; then
      ex="$ex igact10=p10_igact10/scores_igact.npz:grad_rw_B igact10A=p10_igact10/scores_igact.npz:grad_rw_A hybrid10=p10_igact10/scores_igact.npz:relp_B"
      rk="$rk igact10 igact10_signed igact10A_signed hybrid10 hybrid10_signed"
    fi
    if [ -f $b/p10_igact5/scores_igact.npz ]; then
      ex="$ex igact5=p10_igact5/scores_igact.npz:grad_rw_B hybrid5=p10_igact5/scores_igact.npz:relp_B"
      rk="$rk igact5 igact5_signed hybrid5_signed"
    fi
    job $key $task p10_addback p10-methods-addback $(P9 $key) addback --extra-scores $ex --rankings $rk || fail "X2 $key/$task addback"
  done
  progress "DONE X2 addback $key"
done

# ---------------- X6: neuron-level scores and held-out neuron add-back (SVA)
declare -A NCH=([qwen3]=100 [mixtral]=60 [olmoe]=100 [qwen3_4b]=100 [mistral7b]=100 [llama31_8b]=100)
for key in qwen3 mixtral olmoe qwen3_4b mistral7b llama31_8b; do
  for task in $TASKS; do
    job $key $task p10_neurons p10-methods-neurons $(M) neurons --pairs 0 --chunk ${NCH[$key]} \
      || job $key $task p10_neurons p10-methods-neurons $(M) neurons --pairs 0 --chunk 30 \
      || fail "X6 $key/$task neurons"
    job $key $task p10_naddback p10-methods-naddback $(M) naddback --igact-sub p10_igact10 \
      || job $key $task p10_naddback p10-methods-naddback $(M) naddback --igact-sub p10_igact10 --label-gb 1.5 \
      || fail "X6 $key/$task naddback"
  done
  progress "DONE X6 sva $key"
done
# ---------------- X6 on CounterFact and l_bind (neuron units at the two role positions; rescue / disruption)
job3() {  # job3 <key> <task> <manifest-dir> <base-dir> <command> <args...>
  local key=$1 task=$2 man=$3 b=$4 cmd=$5; shift 5
  local sub; case $cmd in rules) sub=p10_cfrules;; path) sub=p10_path;; addback) sub=p10_repair;; neurons) sub=p10_neurons;; naddback) sub=p10_naddback;; esac
  local dir=$b/$sub
  if complete "$dir"; then log "skip $key/$task/$sub (complete)"; return 0; fi
  if [ -e "$dir" ]; then mv "$dir" "${dir}_incomplete_$(date +%s)"; log "moved incomplete $dir aside"; fi
  log "start $key/$task/$sub"
  bash scripts/gpu_queue.sh "${JOBPFX:-p10-methods}-r3$cmd-$key-$task" -- "$PY" scripts/relp_moe_p10_methods_run3.py "$cmd" --model-dir "${DIRS[$key]}" \
    --manifest-dir "$man" --task "$task" --base-dir "$b" "$@" >> "logs/relp_moe_p10_methods_jobs_${key}.log" 2>&1
  local rc=$?
  log "end $key/$task/$sub rc=$rc"
  return $rc
}
for cell in "qwen3 counterfact data/relp_p8/qwen3_counterfact_v1 results/relp_p8/qwen3/counterfact" \
            "mixtral counterfact data/relp_p8/mixtral_counterfact_v1 results/relp_p8/mixtral/counterfact" \
            "qwen3 l_bind data/relp_p9/qwen3_l_bind_v1 results/relp_p9/qwen3/l_bind" \
            "mixtral l_bind data/relp_p9/mixtral_l_bind_v1 results/relp_p9/mixtral/l_bind" \
            "olmoe l_bind data/relp_p9/olmoe_l_bind_v1 results/relp_p9/olmoe/l_bind" \
            "qwen3_4b l_bind data/relp_p9/qwen3_4b_l_bind_v1 results/relp_p9/qwen3_4b/l_bind" \
            "mistral7b l_bind data/relp_p9/mistral7b_l_bind_v1 results/relp_p9/mistral7b/l_bind"; do
  set -- $cell
  job3 $1 $2 $3 $4 neurons --chunk 30 --group-batch 4 || job3 $1 $2 $3 $4 neurons --chunk 10 --group-batch 1 || fail "X6 $1/$2 neurons"
  job3 $1 $2 $3 $4 naddback --bucket-batch 4 || job3 $1 $2 $3 $4 naddback --bucket-batch 1 || fail "X6 $1/$2 naddback"
  progress "DONE X6 $1/$2"
done
.venv-analysis/bin/python scripts/relp_moe_p10_methods_analyze.py all >> logs/relp_moe_p10_methods_analysis.log 2>&1 || log "analysis failed"
[ $fails -eq 0 ] && progress "main chain DONE (X8 other models, X2, X6)" || progress "main chain ended with $fails failures (see $LOG)"
log "main chain end (fails=$fails)"
