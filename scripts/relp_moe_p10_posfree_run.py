"""Phase 10 X9 (p10-gran, GPU): held-out add-back / removal with POSITION-FREE experts on SVA.

A position-free unit is a whole expert (layer, expert): it is patched wherever it is routed, at every scored position (the
protocol's `expert_all_positions` unit, relp_sva_moe_run.evaluate; pool = non-special positions; before the changed word the
two sentences are identical, so noise / denoise act from the changed word to the final token). Its score is the sum over
positions of the signed discovery-mean expert-position scores (A8), for every ranking Phase 9 evaluated at expert-position
level (scripts/relp_moe_p9_run.py addback):
  |value| (the protocol's order):  relp (endpoint A, the Phase-7 list), relp_B, exact, ig_inputs
  signed (helpful first; primary):  exact_signed, relp_signed (B), grad_signed, ig_signed (IG over the inputs, path-integral form
                                    = conductance), ig_std_signed (IG over the inputs, EAP-IG standard form), path_relp_signed
                                    (RelP + input interpolation), ig_act_signed (IG over the activations, Marks et al.; where run)
  lu      Lu's order (final-position layers by exact whole-MoE rescue, recurrent experts first), experts deduplicated
  random  per-layer count matched to the relp list, seeds 101-103; all = every eligible expert
'exact' position-free = the SUM of single expert-position exact means (additive approximation, as in Phase 8 / 9's 'all' units).
Interventions on validation + test pairs (the Phase-9 held-out rows): denoise (rescue), noise (disruption), keep / remove with the
calibration mean baseline E[q | routed] (faithfulness / completeness), exactly as Phase 9's expert-position add-back, so the two
granularities are compared on the same rows. Nothing in the engine or the earlier runners is modified (imports only).
Output: <output-dir>/{interventions.parquet, summary.json, rankings.json, run_meta.json}."""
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

PF_BUDGETS = [1, 2, 5, 10, 20, 50, 100]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--verification", type=Path, required=True)
    p.add_argument("--phase7-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-chunk", type=int, default=1040)
    p.add_argument("--label-bytes", type=float, default=4e9, help="activation budget per evaluate() call (labels per call)")
    p.add_argument("--max-rows", type=int, default=0, help="smoke only")
    a = p.parse_args()
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_p8 import RuleRelP
    import relp_sva_moe_run as R
    import relp_moe_p8_data as D
    from relp_moe_p8_run import load_rows
    meta, _ = S.read_split(a.manifest_dir, a.task, "calibration")
    S.check_tokenizer_files(a.model_dir, meta)
    out = a.output_dir
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    m = RuleRelP(str(a.model_dir.resolve()), device=a.device, dtype=torch.bfloat16)
    ident = R.identity(m, a.model_dir, S)
    v = json.loads(a.verification.read_text())
    if not v.get("passed") or v["identity"] != ident or v["task"] != a.task or v["manifest_sha256"] != S.sha(a.manifest_dir / "manifest.json"):
        p.error("Verification is failed, stale, or for another model/task/manifest/runtime")
    out.mkdir(parents=True, exist_ok=True)
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "task": a.task,
              "manifest_sha256": S.sha(a.manifest_dir / "manifest.json"), "identity": ident,
              "verification_sha256": S.sha(a.verification), "script_sha256": S.sha(__file__), "status": "running"}
    S.write_json(out / "run_meta.json", common)
    t0 = time.time()
    p7 = a.phase7_dir

    rows, split_of = load_rows(S, a.manifest_dir, a.task, ["validation", "test"], a.max_rows)
    n_disc = len(load_rows(S, a.manifest_dir, a.task, ["discovery"])[0])
    agg = torch.load(p7 / "score_zero/aggregate.pt", map_location="cpu", weights_only=True)
    elig_ep = agg["support"].any(-1)                                            # [L, T, E]
    L, T, E = elig_ep.shape
    vals = {"relp": agg["mean"].sum(-1).double()}
    del agg
    vals["relp_B"] = torch.load(p7 / "score_endpointB/aggregate.pt", map_location="cpu", weights_only=True)["mean"].sum(-1).double()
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

    vals["grad"] = dense(D.load_sparse(p7 / "p8_rules/scores_B.npz"), "grad", n_disc)
    pdir = "p9_path8" if (p7 / "p9_path8/scores_path.npz").exists() else "p8_path"
    sources = {f"{pdir}/scores_path.npz": {"grad_rw": "ig_inputs", "relp": "path_relp"},
               f"{pdir}/scores_path_std.npz": {"grad_rw": "ig_inputs_std"},
               "p9_igact/scores_igact.npz": {"grad_rw": "ig_act"}}
    n_igact = None
    for f, cols in sources.items():
        if (p7 / f).exists():
            sp = D.load_sparse(p7 / f)
            nr = min(int(sp.row.max()) + 1, n_disc) if "igact" in f else n_disc
            sp = sp[sp.row < nr]
            if "igact" in f:
                n_igact = nr
            for col, name in cols.items():
                if col in sp.columns:
                    vals[name] = dense(sp, col, nr)
    # position-free: sum over positions (signed); eligible = experts with any eligible expert-position
    W = {k_: x_.sum(1) for k_, x_ in vals.items()}                              # [L, E]
    elig = elig_ep.any(1)
    for k_ in W:
        elig |= W[k_] != 0
    n_el = int(elig.sum())
    cand = torch.where(elig.reshape(-1))[0]
    order = {k_: S.rank_indices(W[k_], elig, n_el) for k_ in ("relp", "relp_B", "exact", "ig_inputs") if k_ in W}
    for nm_, src_ in (("exact_signed", "exact"), ("relp_signed", "relp_B"), ("grad_signed", "grad"), ("ig_signed", "ig_inputs"),
                      ("ig_std_signed", "ig_inputs_std"), ("path_relp_signed", "path_relp"), ("ig_act_signed", "ig_act")):
        if src_ in W:
            order[nm_] = cand[torch.argsort(-W[src_].reshape(-1)[cand], stable=True)]
    # Lu's order (Phase 8 / 9 at the final position), experts deduplicated
    px = D.exact_means(p7, kind="position")
    lay_order = px[px.pos == T - 1].sort_values("mean", ascending=False).layer.tolist()
    ta = torch.load(p7 / "patch_full/routes.pt", weights_only=True)[0][:, :n_disc, T - 1]
    lu = []
    for l in lay_order:
        cnt = torch.bincount(ta[l].reshape(-1), minlength=E)
        cands = [e for e in range(E) if bool(elig[l, e])]
        rec = sorted([e for e in cands if cnt[e] >= (n_disc + 1) // 2], key=lambda e: -float(xv[l, T - 1, e]))
        rest = sorted([e for e in cands if cnt[e] < (n_disc + 1) // 2], key=lambda e: -float(xv[l, T - 1, e]))
        lu += [l * E + e for e in rec + rest]
    order["lu"] = torch.tensor(lu, dtype=torch.long)
    Label = namedtuple("Label", "ranking seed budget")
    plan = json.loads((p7 / "score_mean/selection_plan.json").read_text())
    qmean = torch.load(p7 / "score_mean/aggregate.pt", map_location="cpu", weights_only=True)["qmean"]
    masks = {}
    for name, o in order.items():
        for b in PF_BUDGETS:
            if b > len(o) or b >= n_el:
                continue
            c_ = torch.zeros_like(elig)
            c_.reshape(-1)[o[:b]] = True
            masks[Label(name, 0, b)] = c_
            if name == "relp":
                for seed in plan["random_seeds"]:
                    gen = torch.Generator().manual_seed(seed + b)
                    masks[Label("random", seed, b)] = S.random_matched(c_[:, None, :], elig[:, None, :], gen)[:, 0, :]
    masks[Label("all", 0, n_el)] = elig.clone()
    S.write_json(out / "rankings.json", {k_: [[int(i_) // E, int(i_) % E] for i_ in o.tolist()[:300]] for k_, o in order.items()})
    print(f"{len(order)} rankings, {len(masks)} labels, {n_el} eligible position-free experts", flush=True)
    job = {"masks": masks, "unit": "expert_all_positions", "baseline": "mean_q_routed", "qmean": qmean}
    T_ = len(rows[0]["input_ids"])
    per_label = 4 * len(rows) * T_ * (m.k * m.I + m.k * m.H) * 2
    lpp = max(1, int(a.label_bytes // per_label))
    labs = list(masks)
    rr = []
    for c0 in range(0, len(labs), lpp):
        sub = {**job, "masks": {k_: masks[k_] for k_ in labs[c0:c0 + lpp]}}
        rr += [r_ for r_ in R.evaluate(m, rows, [sub], "non_special", a.eval_chunk)[0] if r_["ranking"] is not None]
        print(f"labels {min(len(labs), c0 + lpp)}/{len(labs)} ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
    ids = [x["row_id"] for x in rows]
    for r_ in rr:
        r_["unit"] = "expert_all_positions"
        r_["split"] = split_of[ids.index(r_["row_id"])]
    summ = []
    for sp in ("validation", "test", "all"):
        sub = [r_ for r_ in rr if sp == "all" or r_["split"] == sp]
        for s_ in S.summarize(sub):
            summ.append({**s_, "unit": "expert_all_positions", "split": sp})
    pd.DataFrame(rr).to_parquet(out / "interventions.parquet", index=False)
    S.write_json(out / "summary.json", summ)
    S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, "rows": len(rows),
                                         "rankings": list(order), "n_eligible": n_el, "n_disc": n_disc, "n_igact_pairs": n_igact,
                                         "path_dir": pdir, "budgets": PF_BUDGETS,
                                         "unit_semantics": "expert_all_positions: the expert at every non-special position, "
                                                           "baseline mean_q_routed for keep / remove"})
    print(f"posfree addback done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
