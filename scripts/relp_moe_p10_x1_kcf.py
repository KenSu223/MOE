#!/usr/bin/env python3
"""Phase 10 X1 follow-up (coordinator, 2026-11-24): counterfactual-reference keep / remove on SVA, the missing cell of the
2 x 2 (reference: twin sentence vs mean) x (replaced side: the selected set vs the rest).

  keep_cf    input A; every MoE unit outside the selected set := its value in the unintervened twin run B (frozen, 'full'
             semantics); the selected units run live (MIB's counterfactual faithfulness at node level);
  remove_cf  input A; the selected units := B's values (frozen), everything else live (= the add-back's disruption / 'noise');
  empty_cf   every unit at every non-special position := B's value.
  normalised = (m - m_empty_cf) / (m_A - m_empty_cf), ratio of means (relp_sva.summarize convention).

Labels (rankings x budgets, random seeds, the all-units label) and rows (validation + test) are exactly those of the Phase-9
SVA add-back: scripts/relp_moe_p9_run.py addback runs unchanged with relp_sva_moe_run.evaluate replaced by a recorder (no
forward pass), into a temporary directory; the recorded masks are then evaluated here (identical masks once). Runner adapters:
scripts/relp_p10_llama_engine.install() (= relp_dense_verify.install + Llama; MoE checkpoints get the original classes).

Usage: python scripts/relp_moe_p10_x1_kcf.py --model-dir D --manifest-dir M --task T --verification V --phase7-dir P
       --output-dir <P>/p10_kcf [--kinds keep_cf [remove_cf]] [--gb 5]"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("--model-dir", "--manifest-dir", "--verification", "--phase7-dir", "--output-dir"):
        p.add_argument(f, type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--kinds", nargs="+", default=["keep_cf"], choices=("keep_cf", "remove_cf"))
    p.add_argument("--gb", type=float, default=5.0, help="GB of per-layer q / c records per pass")
    p.add_argument("--chunk-rows", type=int, default=1040)
    p.add_argument("--diag-budgets", type=int, nargs="*", default=[20, 50, 200],
                   help="routing diagnostics (keep / remove with the SVA mean, keep_cf) at these budgets; none = skip")
    p.add_argument("--diag-rankings", nargs="+", default=["exact_signed", "relp_signed", "ig_signed", "relp", "ig_inputs", "random"])
    p.add_argument("--diag-splits", nargs="+", default=["validation"])
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace import relp_moe_p10_eval as X
    out = a.output_dir
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "task": a.task, "status": "running",
              "script_sha256": S.sha(__file__), "p10_module_sha256": S.sha(ROOT / "moetrace/relp_moe_p10_eval.py"),
              "p9_run_sha256": S.sha(ROOT / "scripts/relp_moe_p9_run.py")}
    S.write_json(out / "run_meta.json", common)
    # 1. labels: the Phase-9 add-back with a recording evaluate()
    import relp_p10_llama_engine as LE
    R = LE.install()
    cap = {"masks": {}}

    def recorder(m, rows, jobs, pool, chunk_rows):
        cap["m"], cap["rows"] = m, rows
        for job in jobs:
            if job["unit"] != "expert_position":
                raise ValueError(job["unit"])
            cap["masks"].update(job["masks"])
        return [[] for _ in jobs]
    R.evaluate = recorder
    import relp_moe_p9_run as P9
    tmp = out / "_p9_labels"
    if tmp.exists():
        shutil.rmtree(tmp)
    argv0 = sys.argv
    sys.argv = [str(ROOT / "scripts/relp_moe_p9_run.py"), "addback", "--model-dir", str(a.model_dir), "--manifest-dir",
                str(a.manifest_dir), "--task", a.task, "--verification", str(a.verification), "--phase7-dir", str(a.phase7_dir),
                "--output-dir", str(tmp)]
    P9.main()
    sys.argv = argv0
    shutil.copy(tmp / "rankings.json", out / "rankings.json")
    shutil.rmtree(tmp)
    m, rows, masks = cap["m"], cap["rows"], cap["masks"]
    from relp_moe_p8_run import load_rows
    rows2, split_of = load_rows(S, a.manifest_dir, a.task, ["validation", "test"])
    if [r["row_id"] for r in rows2] != [r["row_id"] for r in rows]:
        raise SystemExit("row order differs from the Phase-9 add-back")
    print(f"labels recorded: {len(masks)} ({time.time() - t0:.0f}s)", flush=True)
    # 2. evaluation (identical masks once)
    uniq, index = X.unique_masks(masks)
    A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    pool = R.pool_mask(rows, "non_special")
    n, T = A.shape
    per_block = n * T * m.k * (m.I + m.H) * 2
    mpp = max(1, int(a.gb * 1e9 // per_block) // len(a.kinds))
    print(f"{len(uniq)} unique masks, {mpp} masks per pass", flush=True)
    margin, rc, empty = {}, {}, None
    for c0 in range(0, len(uniq), mpp):
        keys = list(range(c0, min(len(uniq), c0 + mpp)))
        r = X.evaluate_cf(m, A, Bb, tg, fo, pool, None, {k_: uniq[k_] for k_ in keys}, "expert_position", keys,
                          kinds=tuple(a.kinds), chunk_rows=a.chunk_rows, with_empty=empty is None)
        if empty is None:
            empty, rc_empty, mA, mB = r["empty_cf"], r["route_changes"]["empty_cf"], r["margin_A"], r["margin_B"]
        margin.update(r["margin"])
        rc.update(r["route_changes"])
        torch.cuda.empty_cache()
        print(f"masks {keys[-1] + 1}/{len(uniq)} ({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)",
              flush=True)
    diag_meta = run_diag(a, m, R, X, rows, split_of, masks, A, Bb, tg, fo, pool, out, t0) if a.diag_budgets else None
    recs = []
    for lab, ki in index.items():
        for kind in a.kinds:
            mg, ch = margin[(ki, kind)], rc[(ki, kind)]
            for i, row in enumerate(rows):
                recs.append({"row_id": row["row_id"], "group_id": row["group_id"], "split": split_of[i], "unit": "expert_position",
                             "ranking": lab.ranking, "seed": lab.seed, "budget": lab.budget, "intervention": kind,
                             "baseline": "twin_frozen", "margin": float(mg[i]), "margin_A": float(mA[i]), "margin_B": float(mB[i]),
                             "margin_empty": float(empty[i]), "route_changes": int(ch[i]), "mask_id": int(ki)})
    df = pd.DataFrame(recs)
    df.to_parquet(out / "interventions.parquet", index=False)
    pd.DataFrame({"row_id": [r["row_id"] for r in rows], "split": split_of, "margin_A": mA.numpy(), "margin_B": mB.numpy(),
                  "margin_empty_cf": empty.numpy(), "route_changes": rc_empty.numpy()}).to_parquet(out / "empty.parquet", index=False)
    X.summarize_kr(df).to_parquet(out / "summary.parquet", index=False)
    S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, "rows": len(rows),
                 "labels": len(masks), "unique_masks": len(uniq), "masks_per_pass": mpp, "kinds": a.kinds,
                 "definitions": {"keep_cf": "input A; every MoE unit outside the set := its value in the unintervened twin run B "
                                            "(frozen, full semantics incl. routing at the replaced site); the set runs live",
                                 "remove_cf": "input A; the set := B's values (frozen), the rest live (= the add-back's noise)",
                                 "empty_cf": "every unit at every non-special position := B's value"},
                 "normalization": "(m - m_empty_cf) / (m_A - m_empty_cf), ratio of means",
                 "labels_from": "scripts/relp_moe_p9_run.py addback with a recording evaluate() (same rows, rankings, budgets, seeds)",
                 "diag": diag_meta})
    print(f"kcf done in {time.time() - t0:.0f}s", flush=True)


def run_diag(a, m, R, X, rows, split_of, masks, A, Bb, tg, fo, pool, out, t0):
    """Routing diagnostics (coordinator, 2026-11-24): keep / remove with the SVA protocol's per-position mean (score_mean
    qmean) and keep_cf, at a few budgets, on the chosen split -> diag.parquet (per row x label x kind: margins, top-k switches
    and lost routing mass per layer at positions >= the first position the intervention can change)."""
    import pandas as pd
    import torch
    qmean = torch.load(a.phase7_dir / "score_mean/aggregate.pt", map_location="cpu", weights_only=True)["qmean"]
    vi = [i for i, sp in enumerate(split_of) if sp in a.diag_splits]
    seeds = sorted({lab.seed for lab in masks if lab.ranking == "random"})
    labs = [lab for lab in masks if lab.budget in a.diag_budgets and lab.ranking in a.diag_rankings
            and (lab.ranking != "random" or lab.seed == seeds[0])]
    kinds = ("keep", "remove", "keep_cf")
    n, T = len(vi), A.shape[1]
    per_block = n * T * m.k * (m.I + m.H) * 2
    bpp = max(len(kinds), int(a.gb * 1e9 // per_block) - 2)
    lpp = max(1, bpp // len(kinds))
    recs = []
    idx = torch.tensor(vi)
    for c0 in range(0, len(labs), lpp):
        part = labs[c0:c0 + lpp]
        dm = {j: masks[lab] for j, lab in enumerate(part)}
        r = X.evaluate_diag(m, A[idx], Bb[idx], [tg[i] for i in vi], [fo[i] for i in vi], pool[idx], dm, qmean,
                            [(j, kd) for j in dm for kd in kinds], chunk_rows=a.chunk_rows)
        for j, lab in enumerate(part):
            for kd in kinds:
                emp = r["margin"][("empty_cf" if kd.endswith("cf") else "empty", None)]
                key = (j, kd)
                for jj, i in enumerate(vi):
                    sw, lo, si = r["switch"][key][jj], r["lost"][key][jj], r["sites"][key][jj]
                    recs.append({"row_id": rows[i]["row_id"], "split": split_of[i], "ranking": lab.ranking, "seed": lab.seed,
                                 "budget": lab.budget, "intervention": kd, "margin": float(r["margin"][key][jj]),
                                 "margin_A": float(r["margin_A"][jj]), "margin_B": float(r["margin_B"][jj]), "margin_empty": float(emp[jj]),
                                 "switches": float(sw.sum()), "sites": float(si.sum()), "lost_mass": float(lo.sum()),
                                 "switch_by_layer": sw.tolist(), "lost_by_layer": lo.tolist(), "sites_by_layer": si.tolist()})
        for ek in ("empty", "empty_cf"):
            for jj, i in enumerate(vi):
                sw, lo, si = r["switch"][(ek, None)][jj], r["lost"][(ek, None)][jj], r["sites"][(ek, None)][jj]
                if c0 == 0:
                    recs.append({"row_id": rows[i]["row_id"], "split": split_of[i], "ranking": ek, "seed": 0, "budget": 0,
                                 "intervention": ek, "margin": float(r["margin"][(ek, None)][jj]), "margin_A": float(r["margin_A"][jj]),
                                 "margin_B": float(r["margin_B"][jj]), "margin_empty": float(r["margin"][(ek, None)][jj]),
                                 "switches": float(sw.sum()), "sites": float(si.sum()), "lost_mass": float(lo.sum()),
                                 "switch_by_layer": sw.tolist(), "lost_by_layer": lo.tolist(), "sites_by_layer": si.tolist()})
        torch.cuda.empty_cache()
        print(f"diag labels {min(len(labs), c0 + lpp)}/{len(labs)} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(recs).to_parquet(out / "diag.parquet", index=False)
    return {"budgets": a.diag_budgets, "rankings": a.diag_rankings, "random_seed": seeds[0] if seeds else None,
            "splits": a.diag_splits, "rows": len(vi), "labels": len(labs), "kinds": list(kinds),
            "mean": "SVA mean_q_routed per position (score_mean/aggregate.pt qmean)",
            "switch_def": "top-k set differs from the unablated A run, counted at (layer, position) with position >= p0 (first position the "
                          "intervention can change: first ablated position; twin kinds also >= the first position where A and B differ)",
            "lost_mass_def": "sum over counted sites of sum_{e routed in the unablated run} (w_unablated(e) - w_live(e)) (w_live = 0 if not routed)"}


if __name__ == "__main__":
    main()
