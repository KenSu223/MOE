#!/usr/bin/env python3
"""Phase 10 (p10-llamamoe): stage-1 gate before any stage-2 GPU work (CPU; reads stage-1 outputs, writes
results/relp_sva_moe/<key>/gate.json with "go": true|false and the reasons; PROGRESS "STOP <key> ..." for a stopped model).

MoE checkpoints (llamamoe2_top2, llamamoe2_res):
  engine check: results/relp_sva_moe/<key>/hfcheck complete and either bit-identical to the checkpoint's own code under
    transformers 4.42.4, or within bf16 noise (max |dF| < 0.05 and every layer's top-k sets equal in every batch);
  competence ("clearly incompetent" -> STOP, per the coordinator's brief): STOP if most tasks fail (>= 3 of 4 tasks with a
    manifest pass rate < 0.5; pass = F_A >= 1 and F_B <= -1) or if any task's mean paired difference F_A - F_B < 1 logit
    (nothing to attribute). The usable-pair counts (manifest rows and the source-pool estimate) are reported next to the
    dense parent's and Llama-3.1-8B's in the gate file and in the section; SVA 'simple' has only ~131 content-unique eligible
    pairs in the whole source, so a literal ">= 300 + 120 usable pairs" is applied to the manifest rows, not as a hard gate.
Dense parent (llama3_8b_instruct): go when its competence scan exists (it is the reference, not gated on its own competence).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_p10_llamamoe_common as C  # noqa: E402


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    base = ROOT / "results/relp_sva_moe"
    comp = {k: load(C.competence_dir(k) / "summary.json") for k in C.MODELS}
    for k in ("llamamoe2_top2", "llamamoe2_res", "llama3_8b_instruct"):
        reasons, go = [], True
        c = comp[k]
        if c is None:
            go, reasons = False, ["no competence scan"]
        else:
            rates = {t: c["tasks"][t]["rate"] for t in C.TASKS}
            diff = {t: c["tasks"][t]["F_A_mean"] - c["tasks"][t]["F_B_mean"] for t in C.TASKS}
            if C.MODELS[k][2] == "moe":
                low = [t for t, r in rates.items() if r < 0.5]
                if len(low) >= 3:
                    go = False
                    reasons.append(f"most tasks fail: pass rate < 0.5 in {low}")
                flat = [t for t, d in diff.items() if d < 1]
                if flat:
                    go = False
                    reasons.append(f"mean F_A - F_B < 1 logit in {flat}")
        if C.MODELS[k][2] == "moe":
            h = load(base / k / "hfcheck/summary.json")
            if h is None:
                go = False
                reasons.append("no engine check against the checkpoint's own code")
            elif not h["all_bit_identical"]:
                b = h["batches"].values()
                ok = max(x["F_max_abs"] for x in b) < 0.05 and all(x["layers_topi_equal"] == x["layers"] for x in b)
                reasons.append(f"engine check not bit-identical; within bf16 noise: {ok}")
                go &= ok
        rec = {"model": k, "go": bool(go), "reasons": reasons or ["passed"], "utc": C.utc(),
               "competence": None if c is None else {t: {x: c["tasks"][t][x] for x in ("pass", "n", "rate", "pool_pass", "pool_n",
                                                                                     "usable_pool_estimate", "eligible_unique",
                                                                                     "F_A_mean", "F_B_mean")}
                                                     for t in C.TASKS},
               "reference": {r: (None if comp[r] is None else {t: comp[r]["tasks"][t]["rate"] for t in C.TASKS})
                             for r in ("llama3_8b_instruct", "llama31_8b")}}
        C.write_json(base / k / "gate.json", rec)
        print(k, "GO" if go else "STOP", rec["reasons"], flush=True)
        if not go:
            C.progress(f"STOP {k}: {'; '.join(rec['reasons'])} (results/relp_sva_moe/{k}/gate.json); stage 2 not run for it")
        else:
            C.progress(f"GATE {k} go ({'; '.join(rec['reasons'])})")


if __name__ == "__main__":
    main()
