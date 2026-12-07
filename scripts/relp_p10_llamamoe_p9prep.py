#!/usr/bin/env python3
"""Phase 10 (p10-llamamoe): step-4 manifests (Phase-9 conventions, data/relp_p9/<key>_<task>_v1) for the Llama-family models
(llamamoe2_top2, llamamoe2_res, llama3_8b_instruct), built exactly as scripts/relp_moe_p9_prepare.py builds OLMoE's: the Llama-3
tokenizer has no Phase-6 pair files, so the Qwen3 pools are re-tokenised under the Phase-6 structural rules (R1 / R2,
moetrace.ext14_data.make_pair), every candidate pair (and association probe) is scanned with the model (margin >= 1 both
directions), and the Phase-6 case-set rules select the items. relp_moe_p9_prepare.py is imported and its OLMoE functions are
reused unchanged, rebound per model in this process only: OSCAN -> data/relp_p9/<key>_scan/, tokenizer / snapshot "olmoe" -> the
key's pinned snapshot (tokenizer files checked against the key's SVA manifest), the scan engine -> the key's engine (LLaMA-MoE:
moetrace.relp_moe_llamamoe; Llama dense: scripts/relp_p10_llama_engine.py), source(..., key) -> the OLMoE-style case-set branch;
each manifest additionally records the scan funnel. Every model gets its OWN competence-based case set (as OLMoE in Phase 9).

  candidates <key>   CPU: re-tokenisation and probes -> data/relp_p9/<key>_scan/candidates.parquet, probes.parquet
  scan <key>         GPU (through scripts/gpu_queue.sh): margins of every candidate pair / probe
  casesets <key>     CPU: Phase-6 case-set rules -> data/relp_p9/<key>_scan/{pairs,case_sets}_<cell>.*
  cells <key> [cells...]   CPU: manifests data/relp_p9/<key>_<cell>_v1 (default: the six neuron-sharing cells)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import relp_p10_llamamoe_common as C  # noqa: E402

KEYS = ("llamamoe2_top2", "llamamoe2_res", "llama3_8b_instruct")
SIX = ("l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e3_e2a")


def bind(key):
    """Import relp_moe_p9_prepare and rebind its OLMoE path to `key` (this process only)."""
    import relp_moe_p9_prepare as P
    repo, rev, _, _ = C.MODELS[key]
    P.MODELS[key] = dict(proto=None, repo=repo, rev=rev, sva=key)
    P.OSCAN = P.OUT / f"{key}_scan"
    tok0, snap0, src0, wm0 = P.tokenizer, P.snapshot, P.source, P.write_manifest
    P.tokenizer = lambda m, _t=tok0: _t(key if m in ("olmoe", key) else m)
    P.snapshot = lambda m, _s=snap0: _s(key if m in ("olmoe", key) else m)
    P.source = lambda cell, model, reg, _s=src0: _s(cell, "olmoe" if model == key else model, reg)

    def wm(model, task, splits, extra, _w=wm0):
        if model == key:
            f = P.OSCAN / f"case_sets_{task}.json"
            extra = {**extra, "scan_funnel": json.loads(f.read_text())["funnel"], "scan_dir": str(P.OSCAN.relative_to(ROOT)),
                     "builder": "scripts/relp_p10_llamamoe_p9prep.py (relp_moe_p9_prepare's OLMoE path, rebound to this model)"}
        return _w(model, task, splits, extra)
    P.write_manifest = wm
    return P


def main():
    cmd, key = sys.argv[1], sys.argv[2]
    if key not in KEYS:
        raise SystemExit(f"key must be one of {KEYS}")
    P = bind(key)
    if cmd == "candidates":
        P.olmoe_candidates()
    elif cmd == "scan":
        import relp_p10_llamamoe_engine as AD
        AD.install()                        # relp_moe_stream.StreamRelP(...) -> the key's engine (LLaMA-MoE or Llama dense)
        mt = int(sys.argv[3]) if len(sys.argv) > 3 else 400000
        P.olmoe_scan(mt, 1024, 0)
    elif cmd == "casesets":
        P.olmoe_casesets()
    elif cmd == "cells":
        reg = json.loads(P.REG.read_text())
        cells = sys.argv[3:] or list(SIX)
        out = {}
        for cell in cells:
            n, why = P.build_cell(cell, key, reg)
            out[cell] = n if n is not None else {"skipped": why}
            print(cell, out[cell], flush=True)
            if n is not None:
                C.progress(f"READY step-4 manifest {key}/{cell} {n} (data/relp_p9/{key}_{cell}_v1)")
        C.write_json(P.OUT / f"{key}_scan" / "cells_summary.json", out)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
