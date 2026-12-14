#!/usr/bin/env python3
"""Phase 11 X9(a), agent p11-tests: twin-reference keep (keep_cf) for the X10 repair rankings on the variable-length cells
(CounterFact under results/relp_p8/<model>/counterfact, step-4 tasks under results/relp_p9/<model>/<task>).

Units = role units (expert, or the dense MLP, at the last changed token or at the final token), built EXACTLY as
scripts/relp_moe_p10_methods_run3.py addback builds them for X10 (p10_repair): same score files (rules/, path/, patch/,
p10_path/, p10_cfrules/), same eligible set, same signed orders, same budgets, random sets matched to relp_B_signed with seeds
101-103 (+ budget); rankings.json is written in the same format so it can be compared with <base>/p10_repair/rankings.json.
One label is added: 'all' (every eligible role unit). The labels are evaluated with moetrace.relp_moe_p10_eval.run_addback_kcf
(the driver p10-x1 used through relp_moe_p8_run3.py addback --kcf): keep_cf = input A, every unit outside the set := its value
in the unintervened twin run B (frozen), the set runs live; empty_cf = every unit at B's value.
Default rankings evaluated: relp_B_signed (= RelP at endpoint B, X10's 'RelP'), relp_cf_signed, relp_cf_rw_signed,
relp_nohalf_signed, relp_path2_T_signed (RelP + 2-step input interpolation), grad_rw_path2_T_signed (IG over the inputs, 2 steps),
ig8_signed (IG over the inputs, 8 steps), exact_signed; plus random and all.

Usage: python scripts/relp_p11_tests_kcf_r3.py --model-dir D --manifest-dir M --task T --base-dir B
       --output-dir results/relp_p11/tests/<model>/<task>/kcf [--gb 5] [--bucket-batch 4] [--max-rows N]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ROLE_BUDGETS = [1, 2, 5, 10, 20, 50, 100, 200]                       # = relp_moe_p10_methods_run3.ROLE_BUDGETS
CF_VARIANTS = ["relp", "relp_nohalf", "relp_cf", "relp_cf_rw", "relp_gatedet", "relp_lxt"]
PATH_COLS = ["relp_path1_T", "relp_path2_T", "relp_path4_T", "relp_path2_B", "relp_path2_A", "relp_path4_B", "relp_path4_A",
             "relp_std2_T", "relp_std4_T", "grad_rw_path2_T", "grad_rw_path4_T", "grad_rw_std2_T", "grad_rw_std4_T"]
DEFAULT_RANKINGS = ["relp_B_signed", "relp_cf_signed", "relp_cf_rw_signed", "relp_nohalf_signed", "relp_path2_T_signed",
                    "grad_rw_path2_T_signed", "ig8_signed", "exact_signed"]


def build_masks(a, m, S, nd):
    """run3 addback's role-unit labels (verbatim logic) + the 'all' label. Returns (masks, order, n_el, sources)."""
    import numpy as np
    import pyarrow.dataset as ds
    import torch
    Label = namedtuple("Label", "ranking seed budget")
    L, E = m.L, m.E
    sA, sB = np.load(a.base_dir / "rules/scores_A.npz"), np.load(a.base_dir / "rules/scores_B.npz")
    f = (ds.field("direction") == "denoise") & (ds.field("kind") == "expert") & (ds.field("role") >= 0) & (ds.field("row") < nd)
    t = ds.dataset(a.base_dir / "patch/patch.parquet").to_table(filter=f, columns=["layer", "role", "expert", "effect"]).to_pandas()
    gx = t.groupby(["layer", "role", "expert"]).effect.agg(["sum", "size"])
    ix = [torch.tensor(gx.index.get_level_values(i).values, dtype=torch.long) for i in range(3)]
    xe = torch.zeros(L, 2, E, dtype=torch.float64)
    cnt = torch.zeros(L, 2, E, dtype=torch.long)
    xe[ix[0], ix[1], ix[2]] = torch.tensor(gx["sum"].values, dtype=torch.float64) / nd
    cnt[ix[0], ix[1], ix[2]] = torch.tensor(gx["size"].values, dtype=torch.long)
    vals = {"relp": torch.tensor(sA["v_relp_role"].mean(0)).double(), "relp_B": torch.tensor(sB["v_relp_role"].mean(0)).double(),
            "exact": xe}
    src = {}
    pth = a.base_dir / "path/scores_path.npz"
    if pth.exists():
        z = np.load(pth)
        for name, col in (("ig8", "grad_rw"), ("relp8", "relp")):
            if f"v_{col}_role" in z.files:
                vals[name] = torch.tensor(z[f"v_{col}_role"].mean(0)).double()
                src[name] = str(pth)
    pp = a.base_dir / "p10_path/scores_path.npz"
    if pp.exists():
        z = np.load(pp)
        for col in PATH_COLS:
            if f"v_{col}_role" in z.files:
                vals[col] = torch.tensor(z[f"v_{col}_role"].mean(0)).double()
                src[col] = str(pp)
    pc = a.base_dir / "p10_cfrules/scores_B.npz"
    if pc.exists():
        z = np.load(pc)
        for v_ in CF_VARIANTS[1:]:
            vals[v_] = torch.tensor(z[f"v_{v_}_role"].mean(0)).double()
            src[v_] = str(pc)
    elig = (cnt > 0) | torch.tensor(np.abs(sB["v_relp_role"]).sum(0) > 0)
    cand = torch.where(elig.reshape(-1))[0]
    order = {"relp": S.rank_indices(vals["relp"], elig, int(elig.sum()))}
    for k_, v_ in vals.items():
        order[f"{k_}_signed"] = cand[torch.argsort(-v_.reshape(-1)[cand], stable=True)]
    masks = {}
    n_el = int(elig.sum())
    for name, o in order.items():
        for b in ROLE_BUDGETS:
            if b > len(o) or b >= n_el:
                continue
            c_ = torch.zeros_like(elig)
            c_.reshape(-1)[o[:b]] = True
            masks[Label(name, 0, b)] = c_
            if name == "relp_B_signed":
                for seed in (101, 102, 103):
                    masks[Label("random", seed, b)] = S.random_matched(c_, elig, torch.Generator().manual_seed(seed + b))
    masks[Label("all", 0, n_el)] = elig.clone()
    return masks, order, n_el, src


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("--model-dir", "--manifest-dir", "--base-dir", "--output-dir"):
        p.add_argument(f, type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--rankings", nargs="+", default=DEFAULT_RANKINGS)
    p.add_argument("--gb", type=float, default=5.0, help="GB of per-layer q / c records per pass (run_addback_kcf)")
    p.add_argument("--bucket-batch", type=int, default=0, help="length buckets per lockstep pass (0 = all)")
    p.add_argument("--max-rows", type=int, default=0, help="smoke only")
    a = p.parse_args()
    import torch
    from moetrace import relp_sva as S
    from moetrace import relp_moe_p10_eval as X
    from moetrace.relp_moe_p8 import lockstep
    import relp_sva_moe_run as R
    import relp_moe_p8_run as P2
    import relp_moe_p10_methods_run as RUN
    from relp_moe_p8_run3 import buckets_of
    out = a.output_dir
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, ident_extra = RUN.load_engine(a.model_dir, "bfloat16")
    meta, _ = S.read_split(a.manifest_dir, a.task, "calibration")
    S.check_tokenizer_files(a.model_dir, meta)
    ident = {**R.identity(m, a.model_dir, S), **ident_extra(m)}
    vfile = a.base_dir / "verify/verification.json"
    v = json.loads(vfile.read_text())
    if not v.get("passed") or v["identity"] != ident or v["task"] != a.task or v["manifest_sha256"] != S.sha(a.manifest_dir / "manifest.json"):
        p.error("Verification is failed, stale, or for another model/task/manifest/runtime")
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "task": a.task, "identity": ident,
              "base_dir": str(a.base_dir), "manifest_sha256": S.sha(a.manifest_dir / "manifest.json"), "verification_sha256": S.sha(vfile),
              "script_sha256": S.sha(__file__), "p10_eval_sha256": S.sha(ROOT / "moetrace/relp_moe_p10_eval.py"), "status": "running"}
    S.write_json(out / "run_meta.json", common)
    log = lambda s_: print(f"{s_} ({time.time() - t0:.0f}s)", flush=True)

    def run_buckets(mm, rows, job, batch=0):
        items = list(buckets_of(rows).items())
        step = batch if batch and batch > 0 else len(items)
        res = {}
        for i0 in range(0, len(items), step):
            part = items[i0:i0 + step]
            rr = lockstep(mm, [lambda mp, idx=idx: job(mp, [rows[i] for i in idx], idx) for _, idx in part])
            res.update({T: (idx, r) for (T, idx), r in zip(part, rr)})
            torch.cuda.empty_cache()
            if step < len(items):
                log(f"buckets {min(len(items), i0 + step)}/{len(items)}")
        return res

    disc, _ = P2.load_rows(S, a.manifest_dir, a.task, ["discovery"], a.max_rows)
    masks, order, n_el, src = build_masks(a, m, S, len(disc))
    missing = [r for r in a.rankings if r not in order]
    if missing:
        p.error(f"unknown rankings {missing}; available {sorted(order)}")
    S.write_json(out / "rankings.json", {k_: o.tolist()[:300] for k_, o in order.items()})
    rows, split_of = P2.load_rows(S, a.manifest_dir, a.task, ["validation", "test"], a.max_rows)
    log(f"{len(order)} rankings, {len(masks)} labels, {n_el} eligible role units, {len(rows)} held-out rows")
    kc = X.run_addback_kcf(m, rows, split_of, {"role": masks}, lambda rr, jb, bb=0: run_buckets(m, rr, jb, bb), out,
                           kinds=("keep_cf",), rankings=set(a.rankings), gb=a.gb, bucket_batch=a.bucket_batch, log=log)
    S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, "rows": len(rows),
                 "rankings": a.rankings, "sources": src, "budgets": ROLE_BUDGETS, "eligible": n_el, "kcf": kc,
                 "masks": "relp_moe_p10_methods_run3.py addback role-unit labels (same rankings / budgets / random seeds) + 'all'",
                 "definitions": {"keep_cf": "input A; every MoE unit outside the set := its value in the unintervened twin run B "
                                            "(frozen, full semantics); the set runs live",
                                 "empty_cf": "every unit at every non-special position := B's value"},
                 "normalization": "(m - m_empty_cf) / (m_A - m_empty_cf), ratio of means"})
    log("p11 kcf (role units) done")


if __name__ == "__main__":
    main()
