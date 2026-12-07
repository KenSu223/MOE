"""Phase 9 GPU runner for SVA (docs/relp_moe_phase9_plan.md, step 2). Engine and earlier runners are imported, not modified.

  igact    step 2c: IG over each layer's own MoE output (Marks et al. 2024, eq. 4; moetrace.relp_moe_p9.ig_activations) on the
           first --pairs discovery pairs; N = --steps points alpha = 0 .. (N-1)/N plus alpha = 1 (forward only, completeness check).
           -> scores_igact.npz (sparse, per pair x layer x position x expert, one column per backward rule), F.npy [n, L, N + 1].
  addback  steps 2d / 2e: held-out add-back / removal curves (validation + test; denoise, noise, keep, remove) of expert-positions
           under the Phase-8 rankings plus IG (inputs, both forms), the frozen-router path, RelP-path variants, IG (activations) and
           nominate-then-patch lists (a method nominates its top N; the nominees are re-ranked by their exhaustive-grid exact
           discovery mean, i.e. as if only they had been patched; the rest keep the method's order).
Usage mirrors scripts/relp_moe_p8_run.py (same --model-dir / --manifest-dir / --task / --verification / --phase7-dir)."""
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

EP_BUDGETS = [1, 2, 5, 10, 20, 50, 100, 200, 500]
NOMINATE = (20, 50, 100, 200)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("igact", "addback"))
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--verification", type=Path, required=True)
    p.add_argument("--phase7-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--pairs", type=int, default=60, help="igact: first N discovery pairs")
    p.add_argument("--steps", type=int, default=10, help="igact: N (Marks et al.: 10)")
    p.add_argument("--variants", nargs="+", default=["grad_rw", "relp"], help="igact: backward rules (grad_rw = true gradient)")
    p.add_argument("--chunk", type=int, default=4, help="igact: pairs per pass")
    p.add_argument("--eval-chunk", type=int, default=1040)
    p.add_argument("--max-rows", type=int, default=0, help="smoke only")
    # Phase 10 (p10-methods, additive; defaults reproduce the Phase-9 behaviour): extra rankings from other score files
    p.add_argument("--extra-scores", nargs="*", default=[],
                   help="addback: NAME=RELPATH:COLUMN (sparse score file under --phase7-dir, per-pair rows); adds NAME (|value|) "
                        "and NAME_signed (helpful units first)")
    p.add_argument("--rankings", nargs="*", default=None,
                   help="addback: evaluate only these rankings (random sets need 'relp' in the list)")
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_p8 import RuleRelP
    import relp_sva_moe_run as R
    import relp_moe_p8_data as D
    from relp_moe_p8_run import load_rows
    meta, _ = S.read_split(a.manifest_dir, a.task, "calibration")
    S.check_tokenizer_files(a.model_dir, meta)
    m = RuleRelP(str(a.model_dir.resolve()), device=a.device, dtype=getattr(torch, a.dtype))
    ident = R.identity(m, a.model_dir, S)
    v = json.loads(a.verification.read_text())
    if not v.get("passed") or v["identity"] != ident or v["task"] != a.task or v["manifest_sha256"] != S.sha(a.manifest_dir / "manifest.json"):
        p.error("Verification is failed, stale, or for another model/task/manifest/runtime")
    out = a.output_dir
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "task": a.task,
              "manifest_sha256": S.sha(a.manifest_dir / "manifest.json"), "identity": ident,
              "verification_sha256": S.sha(a.verification), "script_sha256": S.sha(__file__),
              "p9_module_sha256": S.sha(ROOT / "moetrace/relp_moe_p9.py"), "status": "running"}
    S.write_json(out / "run_meta.json", common)
    t0 = time.time()
    p7 = a.phase7_dir
    done = lambda **kw: S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, **kw})

    if a.command == "igact":
        from moetrace.relp_moe_p9 import ig_activations
        rows, _ = load_rows(S, a.manifest_dir, a.task, ["discovery"], a.max_rows)
        rows = rows[:a.pairs]
        A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
        tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
        pm = R.pool_mask(rows, "non_special")
        res = ig_activations(m, A, Bb, tg, fo, pm, n_steps=a.steps, variants=tuple(a.variants), chunk=a.chunk,
                             log=lambda s: print(s, flush=True))
        D.save_sparse(out / "scores_igact.npz", {k_: res[k_] for k_ in a.variants})
        np.save(out / "F.npy", res["F"].numpy())
        Fm = res["F"].numpy()
        tot = {k_: res[k_].sum((2, 3)).numpy() for k_ in a.variants}              # [n, L] layer sums of the scores
        exact_layer = Fm[:, :, -1] - Fm[:, :, 0]
        comp = {k_: float(np.corrcoef(tot[k_].ravel(), exact_layer.ravel())[0, 1]) for k_ in a.variants}
        done(rows=len(rows), steps=a.steps, variants=a.variants, completeness_r=comp,
             completeness_note="Pearson over (pair, layer) of the summed scores vs F(alpha = 1) - F(alpha = 0) (whole-layer patch)",
             score="mean_alpha lambda_l(t) . (c_e^A(t) - c_e^B(t)), alpha = 0 .. (N-1)/N, MoE output of layer l interpolated")
        print(f"igact done in {time.time() - t0:.0f}s; completeness r {comp}", flush=True)
        return

    # ---- addback (steps 2d / 2e) ----
    rows, split_of = load_rows(S, a.manifest_dir, a.task, ["validation", "test"], a.max_rows)
    n_disc = len(load_rows(S, a.manifest_dir, a.task, ["discovery"])[0])
    agg = torch.load(p7 / "score_zero/aggregate.pt", map_location="cpu", weights_only=True)
    elig = agg["support"].any(-1)                                               # [L, T, E]
    L, T, E = elig.shape
    vals = {"relp": agg["mean"].sum(-1)}
    del agg
    vals["relp_B"] = torch.load(p7 / "score_endpointB/aggregate.pt", map_location="cpu", weights_only=True)["mean"].sum(-1)
    ex = D.exact_means(p7)
    xv = torch.zeros(L, T, E, dtype=torch.float64)
    xv[torch.tensor(ex.layer.values), torch.tensor(ex.pos.values), torch.tensor(ex.expert.values)] = torch.tensor(ex["mean"].values, dtype=torch.float64)
    vals["exact"] = xv

    def dense(sp, col, n_rows):
        x_ = torch.zeros(L, T, E, dtype=torch.float64)
        x_.index_put_((torch.tensor(sp.layer.values, dtype=torch.long), torch.tensor(sp.pos.values, dtype=torch.long),
                       torch.tensor(sp.expert.values, dtype=torch.long)), torch.tensor(sp[col].values, dtype=torch.float64),
                      accumulate=True)
        return x_ / n_rows

    sc = D.load_sparse(p7 / "p8_rules/scores_B.npz")
    vals["grad"] = dense(sc, "grad", n_disc)
    sources = {"p9_path8/scores_path.npz": {"grad_rw": "ig_inputs", "grad": "path_grad", "relp": "path_relp", "relp_rw": "path_relp_rw"},
               "p9_path8/scores_path_std.npz": {"grad_rw": "ig_inputs_std"},
               "p9_igact/scores_igact.npz": {"grad_rw": "ig_act", "relp": "igact_relp"}}
    if not (p7 / "p9_path8").exists():          # models whose Phase-9 path run lives in p8_path (OLMoE, Mixtral-8x22B)
        sources = {k_.replace("p9_path8/", "p8_path/"): v_ for k_, v_ in sources.items()}
    n_igact = None
    for f, cols in sources.items():
        if (p7 / f).exists():
            sp = D.load_sparse(p7 / f)
            nr = int(sp.row.max()) + 1 if "igact" in f else n_disc
            if "igact" in f:
                n_igact = nr
            for col, name in cols.items():
                if col in sp.columns:
                    vals[name] = dense(sp, col, nr)
    extra_rows = {}
    for spec in a.extra_scores:                  # Phase 10: NAME=RELPATH:COLUMN
        name, rest = spec.split("=", 1)
        rel, col = rest.rsplit(":", 1)
        sp = D.load_sparse(p7 / rel)
        nr = int(sp.row.max()) + 1
        vals[name] = dense(sp, col, nr)
        extra_rows[name] = nr
    # nominate-then-patch: method's top N re-ranked by the exact discovery mean, then the method's remaining order
    order = {k_: S.rank_indices(v_, elig, int(elig.sum())) for k_, v_ in vals.items()}
    ex_abs = xv.reshape(-1).abs()
    nominated, cost = {}, {}
    for meth in [x for x in ("relp", "ig_inputs", "ig_act") if x in order]:
        for N in NOMINATE:
            top = order[meth][:N]
            rer = top[torch.argsort(ex_abs[top], descending=True, stable=True)]
            nominated[f"nom_{meth}_{N}"] = torch.cat([rer, order[meth][N:]])
            cost[f"nom_{meth}_{N}"] = N
    if "ig_inputs" in order:
        for N in NOMINATE:
            u = list(dict.fromkeys(order["relp"][:N].tolist() + order["ig_inputs"][:N].tolist()))
            ut = torch.tensor(u, dtype=torch.long)
            rer = ut[torch.argsort(ex_abs[ut], descending=True, stable=True)]
            rest = [i for i in order["relp"].tolist() if i not in set(u)]
            nominated[f"nom_union_{N}"] = torch.cat([rer, torch.tensor(rest, dtype=torch.long)])
            cost[f"nom_union_{N}"] = len(u)
    order.update(nominated)
    cand = torch.where(elig.reshape(-1))[0]                      # signed rankings (helpful units first; the protocol ranks by |value|)
    for nm_, src_ in (("exact_signed", "exact"), ("relp_signed", "relp_B"), ("ig_signed", "ig_inputs")) + \
            tuple((f"{x}_signed", x) for x in extra_rows):
        if src_ in vals:
            order[nm_] = cand[torch.argsort(-vals[src_].reshape(-1)[cand], stable=True)]
    # Lu's order, as in Phase 8 (final position only)
    px = D.exact_means(p7, kind="position")
    lay_order = px[px.pos == T - 1].sort_values("mean", ascending=False).layer.tolist()
    ta = torch.load(p7 / "patch_full/routes.pt", weights_only=True)[0][:, :n_disc, T - 1]
    lu = []
    for l in lay_order:
        cnt = torch.bincount(ta[l].reshape(-1), minlength=E)
        cand = [e for e in range(E) if bool(elig[l, T - 1, e])]
        rec = sorted([e for e in cand if cnt[e] >= (n_disc + 1) // 2], key=lambda e: -float(xv[l, T - 1, e]))
        rest = sorted([e for e in cand if cnt[e] < (n_disc + 1) // 2], key=lambda e: -float(xv[l, T - 1, e]))
        lu += [l * T * E + (T - 1) * E + e for e in rec + rest]
    order["lu"] = torch.tensor(lu, dtype=torch.long)
    if a.rankings is not None:                   # Phase 10: subset of rankings
        missing = [x for x in a.rankings if x not in order]
        if missing:
            p.error(f"unknown rankings {missing}; available {sorted(order)}")
        order = {k_: order[k_] for k_ in a.rankings}
    Label = namedtuple("Label", "ranking seed budget")
    plan = json.loads((p7 / "score_mean/selection_plan.json").read_text())
    qmean = torch.load(p7 / "score_mean/aggregate.pt", map_location="cpu", weights_only=True)["qmean"]
    n_el = int(elig.sum())
    masks = {}
    for name, o in order.items():
        for b in EP_BUDGETS:
            if b > len(o) or b >= n_el:
                continue
            c_ = torch.zeros_like(elig)
            c_.reshape(-1)[o[:b]] = True
            masks[Label(name, 0, b)] = c_
            if name == "relp":
                for seed in plan["random_seeds"]:
                    masks[Label("random", seed, b)] = S.random_matched(c_, elig, torch.Generator().manual_seed(seed + b))
    masks[Label("all", 0, n_el)] = elig.clone()
    S.write_json(out / "rankings.json", {k_: o.tolist()[:500] for k_, o in order.items()})
    print(f"{len(order)} rankings, {len(masks)} labels, {n_el} eligible units", flush=True)
    job = {"masks": masks, "unit": "expert_position", "baseline": "mean_q_routed", "qmean": qmean}
    T_ = len(rows[0]["input_ids"])
    per_label = 4 * len(rows) * T_ * (m.k * m.I + m.k * m.H) * 2
    lpp = max(1, int(4e9 // per_label))
    labs = list(masks)
    rr = []
    for c0 in range(0, len(labs), lpp):
        sub = {**job, "masks": {k_: masks[k_] for k_ in labs[c0:c0 + lpp]}}
        rr += [r_ for r_ in R.evaluate(m, rows, [sub], "non_special", a.eval_chunk)[0] if r_["ranking"] is not None]
        print(f"labels {min(len(labs), c0 + lpp)}/{len(labs)} ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
    for r_ in rr:
        r_["unit"] = "expert_position"
        r_["split"] = split_of[[x["row_id"] for x in rows].index(r_["row_id"])]
    summ = []
    for sp in ("validation", "test", "all"):
        sub = [r_ for r_ in rr if sp == "all" or r_["split"] == sp]
        for s_ in S.summarize(sub):
            summ.append({**s_, "unit": "expert_position", "split": sp})
    pd.DataFrame(rr).to_parquet(out / "interventions.parquet", index=False)
    S.write_json(out / "summary.json", summ)
    done(rows=len(rows), rankings=list(order), nominate_cost_units=cost, n_disc=n_disc, n_igact_pairs=n_igact,
         extra_scores=a.extra_scores, extra_score_pairs=extra_rows,
         nominate_semantics="top N of the method re-ranked by |exact discovery mean| (exhaustive grid), rest in the method's order")
    print(f"addback done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
