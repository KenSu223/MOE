#!/usr/bin/env python3
"""Phase 11, agent p11-theory, X5b (A5, Proposition 2 test on sampled games): exact values of the coalitions needed for the
random-order value implied by the measured switching curves.

Proposition 2 (iii): along a monotone path, the path attribution on the multilinear extension is the random-order value whose orders are
the arrival orders of independent switching times tau_u with distribution functions x_u(alpha). For Qwen3 (28 units, sampled X8 game)
this value cannot be read from stored subsets; this script patches the prefixes of orders drawn from the measured curves
(plan built on the CPU by `scripts/relp_p11_theory_analyze.py roplan`, file results/relp_p11/theory/ro/<model>/<task>_plan.parquet with
columns pair, mask) and stores v for every planned coalition (empty set included, same pass), with the X8 units / semantics
(moetrace.relp_moe_p10_methods.subset_margins: B with the set's experts at the changed token replaced by A's; downstream recomputed).
Outputs: <task>_ro.parquet (pair, mask, size, margin), run_meta.json.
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
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--pairs", type=int, default=40)
    p.add_argument("--group-rows", type=int, default=2048)
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace import relp_moe_p10_methods as M
    import relp_sva_moe_run as R
    from relp_moe_p10_methods_run import load_engine

    out = a.output_dir
    meta_f = out / "run_meta.json"
    if meta_f.exists() and json.loads(meta_f.read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    m, ident_extra = load_engine(a.model_dir, "bfloat16")
    ident = {**R.identity(m, a.model_dir, S), **ident_extra(m)}
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "identity": ident, "status": "running",
              "script_sha256": S.sha(__file__), "manifest_sha256": S.sha(a.manifest_dir / "manifest.json")}
    S.write_json(meta_f, common)
    t0 = time.time()
    layers = [0, 1, 2]
    E = max(m.E, 1)
    checks = {}
    for task in a.tasks:
        if (out / f"{task}_ro.parquet").exists():
            continue
        meta, _ = S.read_split(a.manifest_dir, task, "calibration")
        S.check_tokenizer_files(a.model_dir, meta)
        vf = a.root / a.model_key / "paper" / task / "verify" / "verification.json"
        v = json.loads(vf.read_text())
        if not v.get("passed") or v["identity"] != ident or v["task"] != task:
            p.error(f"verification failed / stale for {task}")
        _, rows = S.read_split(a.manifest_dir, task, "discovery")
        rows = rows[:a.pairs]
        xdir = a.root / a.model_key / "paper" / task / "p10_x8"
        xc, units = pd.read_parquet(xdir / "cases.parquet"), pd.read_parquet(xdir / "units.parquet")
        if list(xc.row_id) != [r["row_id"] for r in rows]:
            p.error(f"{task}: rows differ from X8")
        plan = pd.read_parquet(out / f"{task}_plan.parquet").sort_values(["pair", "mask"]).drop_duplicates()
        pos = rows[0]["changed_positions"][0]
        A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
        tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
        ulist = {i: [(int(u.layer), int(u.expert)) for u in units[units.pair == i].sort_values("unit").itertuples()]
                 for i in range(len(rows))}
        pi, mk = plan.pair.values.astype(np.int64), plan["mask"].values.astype(np.int64)
        Sx = torch.zeros(len(plan), len(layers), E, dtype=torch.bool)
        for r_, (i, msk) in enumerate(zip(pi, mk)):
            for x, (l, e) in enumerate(ulist[int(i)]):
                if msk >> x & 1:
                    Sx[r_, layers.index(l), e] = True
        res = M.subset_margins(m, A, Bb, tg, fo, pos, layers, pi, Sx, group_rows=a.group_rows, log=print)
        pd.DataFrame({"pair": pi, "mask": mk, "size": [bin(int(x)).count("1") for x in mk],
                      "margin": res["margin"].numpy()}).to_parquet(out / f"{task}_ro.parquet", index=False)
        checks[task] = dict(rows=len(plan), marginA_vs_x8_maxabs=float(np.abs(res["margin_A"].numpy() - xc.margin_A.values).max()),
                            marginB_vs_x8_maxabs=float(np.abs(res["margin_B"].numpy() - xc.margin_B.values).max()))
        print(task, checks[task], f"{time.time() - t0:.0f}s", flush=True)
    S.write_json(meta_f, {**common, "status": "complete", "seconds": time.time() - t0, "checks": checks,
                          "semantics": "v(S) = margin(S) - margin(empty) of the same pair and pass; X8 units and patch semantics"})


if __name__ == "__main__":
    main()
