#!/usr/bin/env bash
# Phase 10, agent p10-methods: held-out SVA add-back on Mixtral-8x22B for the SIGNED versions of rankings that Phase 9 only
# evaluated in |value| order (coordinator request, from p10-metrics): grad, path_relp, path_grad, ig_inputs_std (ig_act does not
# exist for 8x22B), plus relp_signed / ig_signed as same-run references; all four interventions, validation + test rows
# (scripts/relp_moe_p9_run.py addback --extra-scores, same names -> <name>_signed). Then waits for the X8 chain and writes the
# deletion trigger line "[p10-methods] DONE mixtral22 all" (nothing of p10-methods needs the 8x22B weights after it).
# Launch detached:  setsid nohup bash scripts/relp_moe_p10_methods_chain_m22signed.sh > logs/relp_moe_p10_methods_chain_m22signed.out 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/MOE/.venv-relp/bin/python
LOG=logs/relp_moe_p10_methods_chain.log
KEY=mixtral22
DIR=/opt/dlami/nvme/hf/hub/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2
log() { echo "$(date -u +%FT%TZ) [p10-methods/m22signed] $*" | tee -a "$LOG"; }
progress() { echo "$(date -u +%FT%TZ) [p10-methods] $*" >> logs/PROGRESS.md; }
complete() { [ -f "$1/run_meta.json" ] && grep -q '"status": "complete"' "$1/run_meta.json"; }
fail=0
for task in simple nounpp rc within_rc; do
  b=results/relp_sva_moe/$KEY/paper/$task
  dir=$b/p10_addback_signed
  if complete "$dir"; then log "skip $task (complete)"; continue; fi
  [ -e "$dir" ] && mv "$dir" "${dir}_incomplete_$(date +%s)"
  ex="grad=p8_rules/scores_B.npz:grad path_relp=p8_path/scores_path.npz:relp path_grad=p8_path/scores_path.npz:grad"
  ex="$ex ig_inputs_std=p8_path/scores_path_std.npz:grad_rw"
  log "start $task"
  bash scripts/gpu_queue.sh "p10-methods-signed-$KEY-$task" -- "$PY" scripts/relp_moe_p9_run.py addback --model-dir "$DIR" \
    --manifest-dir data/relp_sva/${KEY}_paper_v1 --task $task --verification $b/verify/verification.json --phase7-dir $b \
    --output-dir $dir --extra-scores $ex \
    --rankings relp_signed ig_signed grad_signed path_relp_signed path_grad_signed ig_inputs_std_signed \
    >> logs/relp_moe_p10_methods_jobs_${KEY}.log 2>&1
  rc=$?
  log "end $task rc=$rc"
  [ $rc -eq 0 ] || { fail=1; progress "FAIL signed add-back $KEY/$task (logs/relp_moe_p10_methods_jobs_${KEY}.log)"; }
done
until grep -qE "\[p10-methods\] (DONE X8 mixtral22|X8 mixtral22 chain ended)" logs/PROGRESS.md; do sleep 60; done
if [ $fail -eq 0 ] && grep -q "\[p10-methods\] DONE X8 mixtral22" logs/PROGRESS.md; then
  progress "DONE mixtral22 all (X8 subsets + IG over the activations at layers 0-2 + signed add-back; the 8x22B weights are no longer needed by p10-methods)"
else
  progress "mixtral22 work ended with failures; checkpoint still needed (see $LOG)"
fi
log "chain end (fail=$fail)"
