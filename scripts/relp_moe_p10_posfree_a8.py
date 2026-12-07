"""Phase 10 A8 (CPU, p10-gran): position-free experts.

Every ranking that scores expert-positions (layer, position, expert) is re-aggregated to position-free experts (layer, expert) by
summing the signed discovery-mean scores over positions. Then:
  within a task   the position-free list vs the expert list induced by the expert-position list (each expert at its best-ranked
                  position): overlap of the top K, distinct experts among the top K expert-positions, Spearman over experts,
                  how much signed mass survives the sum over positions (cancellation), and where the top position-free experts
                  write (changed word / final token / in between);
  across tasks    Jaccard of the top-K sets and Spearman over the union of the top 50, at both granularities. Expert-position units
                  are compared across tasks through their role (last changed token, final token); position-free units directly.

Methods (discovery means; an expert absent at both endpoints counts 0):
  exact          exhaustive single expert-position patches (SVA patch_full; stage-3 patch at all positions from the first changed
                 token; step-4 patch at the two role positions only). Its position-free score is the SUM of single-position
                 effects (additive approximation, not a joint patch; X9 measures the joint patch).
  relp_A / relp_B  RelP at endpoint A / B (SVA: Phase-7 score_endpointB/per_row_expert_scores.pt; other tasks: rules/scores_{A,B}.npz)
  grad           plain gradient, one point (endpoint B)
  ig_inputs      IG over the inputs, path-integral form (= conductance), 8 steps, gradient through the routing weights
  ig_inputs_std  IG over the inputs (EAP-IG, standard form), 8 steps (SVA only)
  path_relp      RelP + input interpolation (RelP rules on the 8-step input path)
  path_grad      plain gradient on the input path with the router frozen (SVA only)
  ig_act         IG over the activations (Marks et al.), first 60 / 100 discovery pairs (SVA simple / nounpp; OLMoE all four)
Rankings: signed (helpful units first) is primary; |value| secondary.
Outputs: results/relp_p10/posfree/a8_{within,cross,top}.parquet, results/tables/relp_moe_p10_posfree_a8.md."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p8_data as D  # noqa: E402

OUT = ROOT / "results/relp_p10/posfree"
TAB = ROOT / "results/tables/relp_moe_p10_posfree_a8.md"
SVA = ("simple", "nounpp", "rc", "within_rc")
STAGE3 = ("counterfact", "twohop")
STEP4 = ("l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e3_e2a", "e3_a2e", "e1_e2a", "e1_a2e", "e3p3_a2e")
MODELS = ("qwen3", "mixtral", "mixtral22", "olmoe")
METHODS = ("exact", "relp_A", "relp_B", "grad", "ig_inputs", "ig_inputs_std", "path_relp", "path_grad", "ig_act")
KS = (5, 10, 20, 50)
EP = ["layer", "pos", "expert"]
PF = ["layer", "expert"]


# ------------------------------------------------------------------------------------------------------------------ loading
def sva_cell(model, task):
    """-> (ep: DataFrame layer, pos, expert, <methods>), info dict (T, subject pos s, changed positions, n)."""
    d = D.task_dir(model, task)
    if not (d / "patch_full").exists() or not (d / "score_endpointB/per_row_expert_scores.pt").exists():
        return None
    disc = [json.loads(x) for x in open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl")]
    n, T = len(disc), len(disc[0]["input_ids"])
    ch = sorted(set(disc[0]["changed_positions"]))
    cols = [D.exact_means(d).set_index(EP)["mean"].rename("exact")]
    pr = torch.load(d / "score_endpointB/per_row_expert_scores.pt", map_location="cpu", weights_only=True)
    L, T_, E = pr["A"].shape[1:]
    idx = pd.MultiIndex.from_product([range(L), range(T_), range(E)], names=EP)
    for k, name in (("A", "relp_A"), ("B", "relp_B")):
        cols.append(pd.Series(pr[k].double().mean(0).reshape(-1).numpy(), index=idx, name=name))
    del pr
    path = d / "p9_path8" if (d / "p9_path8/scores_path.npz").exists() else d / "p8_path"
    srcs = [(d / "p8_rules/scores_B.npz", {"grad": "grad"}),
            (path / "scores_path.npz", {"grad_rw": "ig_inputs", "relp": "path_relp", "grad": "path_grad"}),
            (path / "scores_path_std.npz", {"grad_rw": "ig_inputs_std"}),
            (d / "p9_igact/scores_igact.npz", {"grad_rw": "ig_act"})]
    n_act = None
    for f, names in srcs:
        if not f.exists():
            continue
        sp = D.load_sparse(f)
        nr = min(int(sp.row.max()) + 1, n)
        if "igact" in str(f):
            n_act = nr
        sp = sp[sp.row < nr]
        for c, name in names.items():
            if c in sp.columns:
                cols.append((sp.groupby(EP)[c].sum() / nr).rename(name))
    ep = pd.concat(cols, axis=1)
    ep = ep[(ep.fillna(0) != 0).any(axis=1)]
    present = [c for c in ep.columns]
    ep = ep.fillna(0.0).reset_index()
    for m in METHODS:
        if m not in present:
            ep[m] = np.nan
    s = max(ch)
    ep["role"] = np.where(ep.pos == T - 1, 1, np.where(ep.pos == s, 0, -1))      # subject = final: role 1 (final) only
    ep["where"] = np.where(ep.pos == T - 1, "final", np.where(ep.pos.isin(ch), "changed", "between"))
    return ep, dict(T=T, s=s, n=n, n_act=n_act, family="SVA")


def run3_cell(base, model, task):
    """Stage-3 / step-4 cell: role-level units [L, 2, E] and all-position sums [L, E] per method."""
    if not (base / "patch/patch.parquet").exists() or not (base / "rules/scores_B.npz").exists():
        return None
    import pyarrow.dataset as ds
    rws = pd.read_parquet(base / "patch/rows.parquet")
    nd = int((rws.split == "discovery").sum())
    f = (ds.field("direction") == "denoise") & (ds.field("kind") == "expert") & (ds.field("row") < nd)
    t = ds.dataset(base / "patch/patch.parquet").to_table(filter=f, columns=["layer", "pos", "role", "cls", "expert", "effect"]).to_pandas()
    zB, zA = np.load(base / "rules/scores_B.npz"), np.load(base / "rules/scores_A.npz")
    L, _, E = zB["v_relp_role"].shape[1:]
    role_idx = pd.MultiIndex.from_product([range(L), range(2), range(E)], names=["layer", "role", "expert"])
    pf_idx = pd.MultiIndex.from_product([range(L), range(E)], names=PF)
    role, pf = {}, {}
    role["exact"] = t[t.role >= 0].groupby(["layer", "role", "expert"]).effect.sum() / nd
    pf["exact"] = t.groupby(PF).effect.sum() / nd
    srcs = [(zA, {"relp": "relp_A"}), (zB, {"relp": "relp_B", "grad": "grad"})]
    if (base / "path/scores_path.npz").exists():
        srcs.append((np.load(base / "path/scores_path.npz"), {"grad_rw": "ig_inputs", "relp": "path_relp"}))
    for z, names in srcs:
        for c, name in names.items():
            if f"v_{c}_role" in z.files:
                role[name] = pd.Series(z[f"v_{c}_role"].astype(np.float64).mean(0).reshape(-1), index=role_idx)
                pf[name] = pd.Series(z[f"v_{c}_all"].astype(np.float64).mean(0).reshape(-1), index=pf_idx)
    R = pd.DataFrame(role).fillna(0.0)
    P = pd.DataFrame(pf).fillna(0.0)
    R, P = R[(R != 0).any(axis=1)], P[(P != 0).any(axis=1)]
    for m in METHODS:
        if m not in R.columns:
            R[m], P[m] = np.nan, np.nan
    # where the exact position-free effect sits (classes 0 subject_other, 1 subject, 2 between, 3 final)
    cls = t.assign(where=np.select([t.cls == 3, t.cls.isin([0, 1])], ["final", "changed"], "between"))
    patched = json.loads((base / "patch/run_meta.json").read_text()).get("patch_positions") or "all"
    return R.reset_index(), P.reset_index(), dict(n=nd, family="stage3" if task in STAGE3 else "step4", patch_positions=patched,
                                                  exact_where=cls.groupby(PF + ["where"]).effect.sum() / nd)


def cells(model):
    out = {}
    for task in SVA:
        c = sva_cell(model, task)
        if c:
            ep, info = c
            pf = ep.groupby(PF)[list(METHODS)].sum(min_count=1).reset_index()
            role = ep[ep.role >= 0].drop(columns=["pos", "where"])
            out[task] = dict(ep=ep, pf=pf, role=role, info=info)
    for task, base in [(t, ROOT / f"results/relp_p8/{model}/{t}") for t in STAGE3] + [(t, ROOT / f"results/relp_p9/{model}/{t}") for t in STEP4]:
        c = run3_cell(base, model, task)
        if c:
            R, P, info = c
            out[task] = dict(ep=None, pf=P, role=R, info=info)
    return out


# ------------------------------------------------------------------------------------------------------------------ metrics
def order(s: pd.Series, signed: bool) -> list:
    s = s.dropna()
    s = s[s != 0]
    return list((s if signed else s.abs()).sort_values(ascending=False, kind="stable").index)


def expert_order_from_units(units: pd.DataFrame, m: str, signed: bool, ucols) -> list:
    """Experts in the order of their best-ranked unit (expert-position or role unit)."""
    o = order(units.set_index(ucols)[m], signed)
    seen, out = set(), []
    for u in o:
        k = (u[0], u[-1])
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def spearman(a: pd.Series, b: pd.Series) -> float:
    j = pd.concat([a, b], axis=1).fillna(0.0)
    if len(j) < 3 or j.iloc[:, 0].std() == 0 or j.iloc[:, 1].std() == 0:
        return np.nan
    return float(j.rank().corr().iloc[0, 1])


def within(model, task, c):
    rows = []
    info = c["info"]
    units = c["ep"] if c["ep"] is not None else c["role"]
    ucols = EP if c["ep"] is not None else ["layer", "role", "expert"]
    pf = c["pf"].set_index(PF)
    for m in METHODS:
        if units[m].isna().all() or pf[m].isna().all():
            continue
        u = units.set_index(ucols)[m]
        tmp = u.reset_index().assign(_a=u.abs().values).sort_values("_a", kind="stable")
        best = tmp.groupby(["layer", "expert"])[m].last()                                       # value at the strongest position
        tot_abs = u.abs().groupby(level=["layer", "expert"]).sum()
        r = dict(model=model, task=task, family=info["family"], method=m, unit_level="expert_position" if c["ep"] is not None else "role",
                 n_pf=int((pf[m] != 0).sum()), n_units=int((u != 0).sum()),
                 retained=float(pf[m].abs().sum() / max(tot_abs.sum(), 1e-12)),
                 spearman_pf_vs_best=spearman(pf[m], best))
        for signed in (True, False):
            tag = "s" if signed else "a"
            o_ep = expert_order_from_units(units, m, signed, ucols)
            o_pf = order(pf[m], signed)
            o_u = order(u, signed)
            for K in KS:
                r[f"{tag}_overlap@{K}"] = len(set(o_ep[:K]) & set(o_pf[:K])) / K if len(o_pf) >= K else np.nan
                r[f"{tag}_distinct@{K}"] = len({(x[0], x[-1]) for x in o_u[:K]}) / K if len(o_u) >= K else np.nan
            r[f"{tag}_top1_pf"] = f"L{o_pf[0][0]}E{o_pf[0][1]:03d}" if o_pf else ""
            r[f"{tag}_top1_ep"] = (f"L{o_u[0][0]}P{o_u[0][1]}E{o_u[0][2]:03d}" if c["ep"] is not None else
                                   f"L{o_u[0][0]}{'SF'[o_u[0][1]]}E{o_u[0][2]:03d}") if o_u else ""
        # where the signed top-20 position-free experts write (SVA: every position; others: exact only, from the grid)
        top = order(pf[m], True)[:20]
        if c["ep"] is not None and info["s"] != info["T"] - 1:       # SVA tasks whose changed word is not the final token
            w = c["ep"].set_index(PF).loc[top].groupby("where")[m].apply(lambda x: x.abs().sum())
            tw = w.sum()
            for k in ("changed", "final", "between"):
                r[f"top20_share_{k}"] = float(w.get(k, 0.0) / tw) if tw else np.nan
        elif m == "exact" and "exact_where" in info:
            ew = info["exact_where"]
            w = ew[ew.index.droplevel("where").isin(top)].abs().groupby(level="where").sum()
            tw = w.sum()
            for k in ("changed", "final", "between"):
                r[f"top20_share_{k}"] = float(w.get(k, 0.0) / tw) if tw else np.nan
        rows.append(r)
    return rows


def cross(model, cs):
    rows = []
    tasks = list(cs)
    for m in METHODS:
        for gran in ("role", "pf"):
            ucols = ["layer", "role", "expert"] if gran == "role" else PF
            ser = {t: cs[t][gran].set_index(ucols)[m] for t in tasks if not cs[t][gran][m].isna().all()}
            for a, b in itertools.combinations(list(ser), 2):
                fa, fb = cs[a]["info"]["family"], cs[b]["info"]["family"]
                grp = "SVA-SVA" if fa == fb == "SVA" else ("other-other" if "SVA" not in (fa, fb) else "SVA-other")
                r = dict(model=model, method=m, granularity=gran, a=a, b=b, group=grp)
                for signed in (True, False):
                    tag = "s" if signed else "a"
                    oa, ob = order(ser[a], signed), order(ser[b], signed)
                    for K in (10, 20):
                        sa, sb = set(oa[:K]), set(ob[:K])
                        r[f"{tag}_jaccard@{K}"] = len(sa & sb) / len(sa | sb) if sa | sb else np.nan
                    if signed:                     # cosine of the full signed score vectors (0 where a unit is absent)
                        j = pd.concat([ser[a], ser[b]], axis=1).fillna(0.0).values
                        nn = np.linalg.norm(j, axis=0)
                        r["cos_all"] = float(j[:, 0] @ j[:, 1] / (nn[0] * nn[1])) if nn.all() else np.nan
                rows.append(r)
    return rows


def topk_table(model, cs, m="exact", k=3):
    """Per task, the signed top-k position-free experts (share of the task's paired difference) and where they write."""
    rows = []
    for t, c in cs.items():
        pf = c["pf"].set_index(PF)[m]
        if pf.isna().all():
            continue
        den = None
        if c["info"]["family"] == "SVA":
            d = D.task_dir(model, t)
            cs_ = pd.read_parquet(d / "p8_rules/cases.parquet")
            den = float((cs_.margin_A - cs_.margin_B).mean())
        else:
            base = ROOT / ("results/relp_p8" if t in STAGE3 else "results/relp_p9") / model / t
            cs_ = pd.read_parquet(base / "rules/cases.parquet")
            den = float((cs_.margin_A - cs_.margin_B).mean())
        for rank, key in enumerate(order(pf, True)[:k], 1):
            rows.append(dict(model=model, task=t, method=m, rank=rank, unit=f"L{key[0]}E{key[1]:03d}", value=float(pf[key]),
                             share=float(pf[key] / den)))
    return rows


def md(df, floatfmt=".2f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join((f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else
                                      ("-" if isinstance(v, (float, np.floating)) else str(v))) for v in r.values) + " |")
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    W, C, TOP = [], [], []
    for model in MODELS:
        cs = cells(model)
        print(model, list(cs), flush=True)
        for t, c in cs.items():
            W += within(model, t, c)
        C += cross(model, cs)
        for m in ("exact", "ig_inputs", "relp_B"):
            TOP += topk_table(model, cs, m)
    W, C, TOP = pd.DataFrame(W), pd.DataFrame(C), pd.DataFrame(TOP)
    W.to_parquet(OUT / "a8_within.parquet", index=False)
    C.to_parquet(OUT / "a8_cross.parquet", index=False)
    TOP.to_parquet(OUT / "a8_top.parquet", index=False)
    report(W, C, TOP)


def report(W, C, TOP):
    L = ["# Position-free experts (Phase 10 A8)", "",
         "Generated by `scripts/relp_moe_p10_posfree_a8.py` (CPU). Position-free unit = (layer, expert), its score = the sum of the",
         "signed discovery-mean expert-position scores over positions. Signed rankings (helpful first) unless marked |.|.",
         "exact position-free = sum of single expert-position patches (additive approximation). Non-SVA expert-position units are the",
         "two role positions (last changed token, final token); step-4 exact grids cover only those two positions.", ""]
    # 1. within-task
    agg = (W.assign(fam=np.where(W.family == "SVA", "SVA", "other"))
           .groupby(["model", "fam", "method"])[["s_overlap@5", "s_overlap@10", "s_overlap@20", "s_distinct@20", "a_overlap@20",
                                                 "retained", "spearman_pf_vs_best"]].mean().reset_index())
    L += ["## 1. Within a task: position-free list vs the expert-position list", "",
          "overlap@K = shared experts among the top K of the position-free list and of the expert list induced by the expert-position",
          "list (each expert at its best-ranked position). distinct@20 = distinct experts among the top 20 expert-positions / 20.",
          "retained = sum |position-free| / sum |expert-position units| (SVA: 1 = no cancellation across positions; other tasks: the",
          "expert-position units are the two roles only, so > 1 = mass at the other positions). Mean over tasks.", "",
          md(agg), ""]
    sva = W[W.family == "SVA"]
    if "top20_share_final" in sva:
        sh = sva.groupby(["model", "method"])[["top20_share_changed", "top20_share_between", "top20_share_final"]].mean().reset_index()
        L += ["### Where the signed top-20 position-free experts write (SVA nounpp + rc, the tasks whose changed word is not final;",
              "share of the experts' summed |score| per position class)", "", md(sh), ""]
    ex = W[(W.family != "SVA") & (W.method == "exact")]
    if len(ex) and "top20_share_final" in ex:
        sh = ex.groupby(["model", "family"])[["top20_share_changed", "top20_share_between", "top20_share_final"]].mean().reset_index()
        L += ["### Same, exact patching on the other tasks (step 4: role positions only)", "", md(sh), ""]
    tops = W[["model", "task", "method", "s_top1_ep", "s_top1_pf"]]
    tops = tops[tops.method.isin(["exact", "relp_B", "ig_inputs"])]
    L += ["### Top-1 unit (signed) at both granularities", "", md(tops), ""]
    # 2. cross-task
    ca = C.groupby(["model", "method", "granularity", "group"])[["s_jaccard@10", "s_jaccard@20", "cos_all", "a_jaccard@20"]].mean()
    ca = ca.unstack("granularity")
    ca.columns = [f"{a}|{b}" for a, b in ca.columns]
    ca = ca.reset_index()
    keep = ["model", "method", "group"] + [c for c in ca.columns if c.startswith(("s_jaccard@10", "s_jaccard@20", "cos_all", "a_jaccard@20"))]
    L += ["## 2. Across tasks: consistency at both granularities", "",
          "Mean over task pairs. role = expert at a role position (last changed token or final token; SVA in-between positions",
          "dropped; a subject-final SVA task puts its subject unit on the final role); pf = position-free expert. cos_all = cosine of",
          "the two tasks' full signed score vectors (0 where a unit is absent).", "",
          md(ca[keep]), ""]
    tp = TOP.assign(cell=lambda d: d.unit + " " + d.share.map(lambda v: f"{v:+.2f}"))
    tp = tp.pivot_table(index=["model", "task"], columns=["method", "rank"], values="cell", aggfunc="first")
    tp.columns = [f"{a} #{b}" for a, b in tp.columns]
    L += ["## 3. Top position-free experts per task (signed; value / mean paired difference)", "", md(tp.reset_index()), ""]
    TAB.write_text("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
