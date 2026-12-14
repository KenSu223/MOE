#!/usr/bin/env python3
"""Phase 11, agent p11-theory, check for A7 (i) (docs/relp_moe_phase11_plan.md W3.4): are the early-site units NECESSARY?

For the X8 pairs (first --pairs discovery pairs per SVA task) the X8 game measures sufficiency (denoise: B with units patched from
A). This script measures the noising counterpart on the same units: the margin of input A with the X8 units' contributions at the
changed token replaced by the B run's (complete replacement: every expert routed in A or B at the position is in the set, so the
whole MoE / MLP output of those layers at that position becomes B's), for the sets
  N    all X8 units (layers 0-2),   L0   layer-0 units,   L12   layer-1 and layer-2 units,   empty (in-group baseline).
If the A - B difference survives with all units at B, it reaches the later layers through the embedding / attention path.
Uses moetrace.relp_moe_p10_methods.subset_margins with the roles of A and B swapped (no shared module is changed).
Outputs: <task>_nec.parquet (pair, set, margin), run_meta.json (checks: margins of A / B equal the X8 cases' B / A).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
TASKS = ("simple", "nounpp", "rc", "within_rc")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-key", required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT / "results/relp_sva_moe")
    p.add_argument("--pairs", type=int, default=40)
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace import relp_moe_p10_methods as M
    import relp_sva_moe_run as R
    from relp_moe_p10_methods_run import load_engine

    out = a.output_dir
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    m, ident_extra = load_engine(a.model_dir, "bfloat16")
    ident = {**R.identity(m, a.model_dir, S), **ident_extra(m)}
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "identity": ident, "status": "running",
              "script_sha256": S.sha(__file__), "manifest_sha256": S.sha(a.manifest_dir / "manifest.json")}
    S.write_json(out / "run_meta.json", common)
    t0 = time.time()
    layers = [0, 1, 2]
    E = max(m.E, 1)
    checks = {}
    for task in TASKS:
        meta, _ = S.read_split(a.manifest_dir, task, "calibration")
        S.check_tokenizer_files(a.model_dir, meta)
        vf = a.root / a.model_key / "paper" / task / "verify" / "verification.json"
        v = json.loads(vf.read_text())
        if not v.get("passed") or v["identity"] != ident or v["task"] != task:
            p.error(f"verification failed / stale for {task}")
        _, rows = S.read_split(a.manifest_dir, task, "discovery")
        rows = rows[:a.pairs]
        n = len(rows)
        xdir = a.root / a.model_key / "paper" / task / "p10_x8"
        xc, units = pd.read_parquet(xdir / "cases.parquet"), pd.read_parquet(xdir / "units.parquet")
        if list(xc.row_id) != [r["row_id"] for r in rows]:
            p.error(f"{task}: rows differ from X8")
        pos = rows[0]["changed_positions"][0]
        A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
        tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
        sets = {"empty": lambda l: False, "N": lambda l: True, "L0": lambda l: l == 0, "L12": lambda l: l > 0}
        plan = [(i, nm) for i in range(n) for nm in sets]
        Sx = torch.zeros(len(plan), len(layers), E, dtype=torch.bool)
        for r_, (i, nm) in enumerate(plan):
            for u in units[units.pair == i].itertuples():
                if sets[nm](int(u.layer)):
                    Sx[r_, layers.index(int(u.layer)), int(u.expert)] = True
        # roles swapped: the 'B' input of subset_margins is our A, the source is our B
        res = M.subset_margins(m, Bb, A, tg, fo, pos, layers, np.array([i for i, _ in plan]), Sx, log=print)
        df = pd.DataFrame({"pair": [i for i, _ in plan], "set": [nm for _, nm in plan], "margin": res["margin"].numpy()})
        df.to_parquet(out / f"{task}_nec.parquet", index=False)
        checks[task] = dict(marginA_vs_x8_maxabs=float(np.abs(res["margin_B"].numpy() - xc.margin_A.values).max()),
                            marginB_vs_x8_maxabs=float(np.abs(res["margin_A"].numpy() - xc.margin_B.values).max()))
        print(task, checks[task], flush=True)
    S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, "checks": checks,
                                         "semantics": "margin of A with the X8 units' contributions at the changed token in layers "
                                                      "0-2 replaced by the B run's (complete replacement; downstream recomputed)"})


if __name__ == "__main__":
    main()
