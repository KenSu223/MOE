#!/usr/bin/env bash
# Phase 11 X1 (agent p11-arora): verification before the formal runs (results/relp_p11/arora/verify/).
#  (b) our engine's RelP / no-half / RelP-cf neuron scores (endpoint A, 300 discovery pairs, 4 SVA tasks) vs the authors' code with
#      this driver's replacement models on the same pairs (relp_cf, relp_nohalf, relp_port; relp_fixed exists from Phase 10)
#  forward checks of the replacement models (Gemma-2 port, Llama port) against the plain model
#  smoke test of the formal pipeline: relp_cf on Llama-3.1-8B / simple (train + eval) - kept as the formal output if all checks pass
# Each bundle = one GPU-queue job. Launch: setsid nohup bash scripts/relp_p11_arora_verify.sh > logs/relp_p11_arora_verify.log 2>&1 < /dev/null &
set -uo pipefail
cd /home/ubuntu/MOE
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python
PR=/home/ubuntu/MOE/.venv-relp/bin/python
D=scripts/relp_p11_arora.py
progress() { echo "$(date -u +%FT%TZ) [p11-arora] $*" >> logs/PROGRESS.md; }
log() { echo "$(date -u +%FT%TZ) [p11-arora/verify] $*"; }
fail=0
q() { local name=$1; shift; log "start $name"; bash scripts/gpu_queue.sh "$name" -- "$@" >> logs/relp_p11_arora_jobs.log 2>&1; local rc=$?; log "end $name rc=$rc"
      [ $rc -ne 0 ] && { fail=1; progress "FAIL $name rc=$rc (logs/relp_p11_arora_jobs.log)"; }; return $rc; }
q p11-arora-verify-fwd bash -c "$PY $D fwdcheck --model gemma2_2b --variant relp_fixed --task nounpp && $PY $D fwdcheck --model llama31_8b --variant relp_port --task nounpp && $PY $D fwdcheck --model llama31_8b --variant relp_fixed --task nounpp"
q p11-arora-verify-engine bash -c "for t in simple nounpp rc within_rc; do [ -f results/relp_p11/arora/verify/ours_engine/\$t/nodes.pt ] || $PR scripts/relp_p11_arora_ours.py --task \$t || exit 1; done"
q p11-arora-verify-theirs-cf bash -c "for t in simple nounpp rc within_rc; do [ -f results/relp_p11/arora/verify/ours_pairs/\$t/nodes_relp_cf.pt ] || $PY $D ours --variant relp_cf --task \$t || exit 1; done"
q p11-arora-verify-theirs-nohalf bash -c "for t in simple nounpp rc within_rc; do [ -f results/relp_p11/arora/verify/ours_pairs/\$t/nodes_relp_nohalf.pt ] || $PY $D ours --variant relp_nohalf --task \$t || exit 1; done; [ -f results/relp_p11/arora/verify/ours_pairs/simple/nodes_relp_port.pt ] || $PY $D ours --variant relp_port --task simple"
q p11-arora-smoke-cf bash -c "d=results/relp_p11/arora/theirs/llama31_8b/relp_cf/simple; [ -f \$d/.done_train ] || $PY $D theirs --model llama31_8b --variant relp_cf --task simple --stage train || exit 1; [ -f \$d/.done_eval ] || $PY $D theirs --model llama31_8b --variant relp_cf --task simple --stage eval"
/home/ubuntu/MOE/.venv-analysis/bin/python scripts/relp_p11_arora_analyze.py verify || fail=1
[ $fail -eq 0 ] && progress "verification jobs done (results/relp_p11/arora/verify/); see verify_summary.json" || progress "verification chain ended with failures"
log "end fail=$fail"
