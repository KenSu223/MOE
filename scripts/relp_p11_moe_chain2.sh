#!/usr/bin/env bash
# Phase 11 agent p11-moe, second GPU chain (called at the end of relp_p11_moe_chain.sh, or on its own): X6 routing held under keep /
# remove, then the A4 additions (route-swap rescue; freeze decompositions of step-4 cells). Resumable: finished outputs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/opt/dlami/nvme/hf
PY=.venv/bin/python
LOG=logs/relp_p11_moe_jobs.log
fails=0
run() {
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
stage() { echo "$(date -u +%FT%TZ) [p11-moe] chain2: $*" >> logs/PROGRESS.md; }
done_() { [ -f "$1/run_meta.json" ] && grep -q '"complete"' "$1/run_meta.json"; }

stage "start (X6, A4 route swap, A4 freeze)"
[ -f results/relp_p11/moe/x6/check_qwen3_simple.json ] || run p11lo-moe-x6check-qwen3 $PY scripts/relp_p11_moe_x6.py check --model qwen3 --task simple
for k in qwen3 mixtral olmoe; do
  for t in simple nounpp rc within_rc; do
    done_ results/relp_p11/moe/x6/$k/$t || run p11lo-moe-x6sva-$k-$t $PY scripts/relp_p11_moe_x6.py sva --model $k --task $t
  done
done
stage "X6 SVA done"
for k in qwen3 mixtral olmoe; do
  for t in l_ioi e3_e2a; do
    done_ results/relp_p11/moe/x6/$k/$t || run p11lo-moe-x6r3-$k-$t $PY scripts/relp_p11_moe_x6.py run3 --model $k --task $t
  done
done
stage "X6 other tasks done"
SVA="simple nounpp rc within_rc"
done_ results/relp_p11/moe/a4/routeswap/qwen3 || run p11lo-moe-rs-qwen3 $PY scripts/relp_p11_moe_x6.py routeswap --model qwen3 --task - --tasks $SVA counterfact twohop l_ant l_prop
done_ results/relp_p11/moe/a4/routeswap/mixtral || run p11lo-moe-rs-mixtral $PY scripts/relp_p11_moe_x6.py routeswap --model mixtral --task - --tasks $SVA counterfact twohop l_ioi l_prop
done_ results/relp_p11/moe/a4/routeswap/olmoe || run p11lo-moe-rs-olmoe $PY scripts/relp_p11_moe_x6.py routeswap --model olmoe --task - --tasks $SVA l_ioi l_prop
for k in llamamoe2_top2 llamamoe2_res; do
  done_ results/relp_p11/moe/a4/routeswap/$k || run p11lo-moe-rs-$k $PY scripts/relp_p11_moe_x6.py routeswap --model $k --task - --tasks $SVA l_ioi l_prop
done
stage "A4 route swap done"
H=/opt/dlami/nvme/hf/hub
declare -A MD=(
  [qwen3]=$H/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9
  [mixtral]=$H/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0
  [llamamoe2_top2]=$H/models--llama-moe--LLaMA-MoE-v2-3_8B-2_8-sft/snapshots/4f1c13a24d3fdd3f074c965194c5b67870fcbcab
  [llamamoe2_res]=$H/models--llama-moe--LLaMA-MoE-v2-3_8B-residual-sft/snapshots/a7c9b55c155a64d21a810cfe26ddeee74998b202 )
for cell in llamamoe2_top2:l_ioi llamamoe2_top2:l_prop llamamoe2_res:l_ioi llamamoe2_res:l_prop qwen3:l_ant qwen3:l_prop mixtral:l_ioi mixtral:l_prop; do
  k=${cell%%:*}; t=${cell##*:}
  done_ results/relp_p11/moe/a4/freeze/$k/$t && continue
  args="freeze --model-dir ${MD[$k]} --manifest-dir data/relp_p9/${k}_${t}_v1 --task $t --base-dir results/relp_p9/$k/$t --out-sub ../../../relp_p11/moe/a4/freeze/$k/$t --sub-rows 3000"
  if [[ $k == llamamoe* ]]; then
    run p11lo-moe-fz-$k-$t $PY scripts/relp_p10_llamamoe_engine.py --runner relp_moe_p8_run3 $args
  else
    run p11lo-moe-fz-$k-$t $PY scripts/relp_moe_p8_run3.py $args
  fi
done
stage "A4 freeze done; chain2 ended, failures: $fails"
