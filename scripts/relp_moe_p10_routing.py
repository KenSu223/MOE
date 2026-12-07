#!/usr/bin/env python
"""Phase 10 A9 (p10-mech, CPU): routing statistics vs causal effect.

Unit = (layer, position, expert). Causal effect = exact single patch (denoise: F(B <- A) - F_B; complete replacement of the
expert's contribution at one layer and position, later layers natural), discovery-pair mean, 0 where the expert is routed in
neither run. Routing statistics, discovery pairs, computed at the same unit:
  freq_any   share of pairs in which the expert is routed at that (layer, position) in A or B
  freq_B     share of pairs routed in B (the patched run)
  w_B, w_A   mean routing weight in B / A (0 where not routed)            [SVA only: p8_probe router logits]
  dw         mean |w_A - w_B| (how much routing to the expert differs between the twins) [SVA only]
  one_sided  share of pairs routed in exactly one of A and B
Grids: SVA patch_full (positions from the changed token on; validation + test rows give held-out effects), step-4
results/relp_p9/<model>/<task>/patch and CounterFact / two-hop results/relp_p8/<model>/<task>/patch (role 0 = last changed
token, role 1 = final token; discovery only).
Outputs per (model, task): Spearman / Pearson of each statistic with |exact| over the units routed at least once, overall and in
two sites (changed token layers 0-2; final token last 8 layers); top-20 overlap of a statistic's list with the exact |value| list.
Simulated held-out rescue of a routing-only ranking: rank units on discovery, predict the rescue of the top K on held-out pairs as
the sum of the units' single-patch effects there / the held-out paired difference (additive approximation; SVA: validation +
test; other tasks: group-wise split half of the discovery pairs). The same simulation for the exact and RelP rankings, and the
real held-out add-back of exact and RelP from p9_addback (SVA) to show how good the additive approximation is.
Outputs: results/relp_p10/routing/{corr,sim}.parquet, results/tables/relp_moe_p10_routing.md, results/figures/relp_moe_p10_routing.png
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p8_data as D  # noqa: E402

OUT = ROOT / "results/relp_p10/routing"
TAB = ROOT / "results/tables/relp_moe_p10_routing.md"
FIG = ROOT / "results/figures/relp_moe_p10_routing.png"
MODELS = {"qwen3": (128, 8, "Qwen3-30B-A3B"), "mixtral": (8, 2, "Mixtral-8x7B"), "mixtral22": (8, 2, "Mixtral-8x22B"),
          "olmoe": (64, 8, "OLMoE-1B-7B")}
SVA = ("simple", "nounpp", "rc", "within_rc")
OTHER = [("step4", t) for t in ("l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e1_e2a", "e3_e2a", "e1_a2e", "e3_a2e", "e3p3_a2e")] + \
        [("stage3", t) for t in ("counterfact", "twohop")]
KEY = ["layer", "pos", "expert"]
STATS_SVA = ["freq_any", "freq_B", "w_B", "w_A", "dw", "one_sided"]
STATS_OTHER = ["freq_any", "freq_B", "one_sided"]
KS = [1, 5, 10, 20, 50]


def spearman(x, y):
    x, y = pd.Series(np.asarray(x, float)).rank().values, pd.Series(np.asarray(y, float)).rank().values
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def unit_means(e, n, col="effect"):
    return e.groupby(KEY)[col].sum() / n


def sva_task(model, task):
    d = D.task_dir(model, task)
    disc = [json.loads(x) for x in open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl")]
    n, T, t = len(disc), len(disc[0]["input_ids"]), disc[0]["changed_positions"][0]
    cols = ["split", "row", "direction", "kind", "layer", "pos", "expert", "active_A", "active_B", "margin_A", "margin_B", "effect"]
    f = (ds.field("direction") == "denoise") & (ds.field("kind") == "expert")
    x = ds.dataset(sorted(glob.glob(str(d / "patch_full/part_*.parquet")))).to_table(columns=cols, filter=f).to_pandas()
    disc_e = x[x.split == "discovery"]
    held = x[x.split.isin(["validation", "test"])].copy()
    held["hrow"] = held.split + ":" + held.row.astype(str)
    held_D = held.groupby("hrow").apply(lambda g: float(g.margin_A.iloc[0] - g.margin_B.iloc[0])).mean()
    nh = held.hrow.nunique()
    ex = unit_means(disc_e, n).rename("exact")
    exh = (held.groupby(KEY).effect.sum() / nh).rename("held")
    # routing from the gate probe (all positions, all rows: discovery, validation, test)
    lg = np.load(d / "p8_probe/router_logits.npy", mmap_mode="r")          # [2, rows, L, T, E] fp16
    pz = np.load(d / "p8_probe/probe.npz")
    E, k = MODELS[model][0], MODELS[model][1]
    di = np.where(pz["split"] == "discovery")[0]
    norm_topk = model != "olmoe"
    stats = {}
    L = lg.shape[2]
    for side, s in (("A", 0), ("B", 1)):
        a = np.asarray(lg[s][di], dtype=np.float32)                          # [n, L, T, E]
        p = np.exp(a - a.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        idx = np.argpartition(-p, k - 1, axis=-1)[..., :k]
        top = np.take_along_axis(p, idx, -1)
        if norm_topk:
            top = top / top.sum(-1, keepdims=True)
        w = np.zeros_like(p)
        np.put_along_axis(w, idx, top, -1)
        stats[side] = w
    wA, wB = stats["A"], stats["B"]
    rA, rB = wA > 0, wB > 0
    grid = pd.MultiIndex.from_product([range(L), range(t, T), range(E)], names=KEY)
    S = pd.DataFrame(index=grid)
    sl = (slice(None), slice(None), slice(t, T))
    S["freq_any"] = (rA | rB)[sl].mean(0).reshape(-1)
    S["freq_B"] = rB[sl].mean(0).reshape(-1)
    S["w_B"] = wB[sl].mean(0).reshape(-1)
    S["w_A"] = wA[sl].mean(0).reshape(-1)
    S["dw"] = np.abs(wA - wB)[sl].mean(0).reshape(-1)
    S["one_sided"] = (rA ^ rB)[sl].mean(0).reshape(-1)
    # check routing frequency against the grid's active flags
    chk = disc_e.assign(any_=disc_e.active_A | disc_e.active_B).groupby(KEY).any_.sum() / n
    J = S.join(ex, how="left").join(exh, how="left").fillna(0.0)
    common = chk.index.intersection(J.index)
    agree = float(np.abs(J.loc[common, "freq_any"].values - chk.loc[common].values).max()) if len(common) else np.nan
    # RelP (endpoint B) discovery means
    sc = D.load_sparse(d / "p8_rules/scores_B.npz")
    J = J.join((sc.groupby(KEY)["relp"].sum() / n).rename("relp"), how="left").fillna({"relp": 0.0})
    J = J.reset_index()
    J["site"] = np.select([(J.layer <= 2) & (J.pos == t), (J.layer >= L - 8) & (J.pos == T - 1)], ["early", "late"], "other")
    return J, dict(held_D=held_D, nh=nh, freq_check_maxabs=agree, L=L, t=t, T=T), None


def other_task(model, fam, task):
    d = ROOT / (f"results/relp_p9/{model}/{task}/patch" if fam == "step4" else f"results/relp_p8/{model}/{task}/patch")
    if not (d / "patch.parquet").exists():
        return None
    cols = ["row", "direction", "kind", "layer", "role", "expert", "active_A", "active_B", "margin_A", "margin_B", "effect"]
    x = ds.dataset(str(d / "patch.parquet")).to_table(columns=cols, filter=(ds.field("direction") == "denoise") &
                                                      (ds.field("role") >= 0)).to_pandas()
    rows = pd.read_parquet(d / "rows.parquet")
    if "split" in rows:
        rows = rows[rows.split == "discovery"]
    x = x[x.row.isin(set(rows.row))]
    grp = rows.set_index("row").group_id if "group_id" in rows else rows.set_index("row").row_id.str.rsplit(":", n=1).str[0]
    x = x.rename(columns={"role": "pos"})
    e = x[x.kind == "expert"].copy()
    e["group"] = grp.reindex(e.row.values).values
    n = e.row.nunique()
    S = e.assign(any_=e.active_A | e.active_B, b_=e.active_B, os_=e.active_A ^ e.active_B).groupby(KEY)[["any_", "b_", "os_"]].sum() / n
    S.columns = ["freq_any", "freq_B", "one_sided"]
    J = S.join(unit_means(e, n).rename("exact")).fillna(0.0).reset_index()
    L = int(x.layer.max()) + 1
    J["site"] = np.select([(J.layer <= 2) & (J.pos == 0), (J.layer >= L - 8) & (J.pos == 1)], ["early", "late"], "other")
    return J, dict(L=L, n=n), e


def corr_rows(J, stats, model, task, fam):
    out = []
    for site, g in (("all", J), ("early", J[J.site == "early"]), ("late", J[J.site == "late"])):
        g = g[g.freq_any > 0]
        for s in stats:
            out.append(dict(model=model, task=task, family=fam, site=site, stat=s, units=len(g),
                            spearman_abs=spearman(g[s], g.exact.abs()), pearson_abs=pearson(g[s], g.exact.abs()),
                            spearman_signed=spearman(g[s], g.exact),
                            top20=len(set(g.nlargest(20, s).index) & set(g.exact.abs().nlargest(20).index)) / 20 if len(g) >= 20 else np.nan))
        if "relp" in g:
            out.append(dict(model=model, task=task, family=fam, site=site, stat="relp (reference)", units=len(g),
                            spearman_abs=spearman(g.relp.abs(), g.exact.abs()), pearson_abs=pearson(g.relp.abs(), g.exact.abs()),
                            spearman_signed=spearman(g.relp, g.exact),
                            top20=len(set(g.relp.abs().nlargest(20).index) & set(g.exact.abs().nlargest(20).index)) / 20 if len(g) >= 20 else np.nan))
    return out


def sim_curve(order_units, held_eff, D_held):
    """additive prediction of held-out rescue for the first K units of a ranking"""
    v = held_eff.reindex(order_units).fillna(0.0).values
    cs = np.cumsum(v) / D_held
    return {K: float(cs[min(K, len(cs)) - 1]) for K in KS}


def rankings(J, cols):
    r = {}
    for s in cols:
        g = J[J.freq_any > 0]
        r[s] = list(g.sort_values(s, ascending=False).index)
    r["exact |value|"] = list(J.exact.abs().sort_values(ascending=False).index)
    r["exact signed"] = list(J.exact.sort_values(ascending=False).index)
    if "relp" in J:
        r["relp |value|"] = list(J.relp.abs().sort_values(ascending=False).index)
        r["relp signed"] = list(J.relp.sort_values(ascending=False).index)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C, SIM, META = [], [], []
    rng = np.random.default_rng(0)
    for model in MODELS:
        for task in SVA:
            d = D.task_dir(model, task)
            if not (d / "p8_probe/router_logits.npy").exists():
                continue
            J, meta, _ = sva_task(model, task)
            META.append(dict(model=model, task=task, **meta))
            C += corr_rows(J, STATS_SVA, model, task, "sva")
            held = J.held
            R = rankings(J, STATS_SVA)
            routed = list(J[J.freq_any > 0].index)
            for name, order in R.items():
                for K, v in sim_curve(order, held, meta["held_D"]).items():
                    SIM.append(dict(model=model, task=task, family="sva", ranking=name, K=K, sim=v))
            rv = [sim_curve(list(rng.permutation(routed)), held, meta["held_D"]) for _ in range(50)]
            for K in KS:
                SIM.append(dict(model=model, task=task, family="sva", ranking="random routed unit", K=K,
                                sim=float(np.mean([r[K] for r in rv]))))
            # real held-out add-back (p9_addback) for the exact and RelP lists
            f = d / "p9_addback/summary.json"
            if f.exists():
                for r in json.loads(f.read_text()):
                    if r.get("split") == "all" and r["intervention"] == "denoise" and r["budget"] in KS and \
                            r["ranking"] in ("exact", "relp_B", "exact_signed", "relp_signed"):
                        SIM.append(dict(model=model, task=task, family="sva", ranking=f"REAL {r['ranking']}", K=r["budget"],
                                        sim=r["normalized"]))
            print(f"[routing] {model} {task}: {len(J)} units, freq check {meta['freq_check_maxabs']:.3g}", flush=True)
        for fam, task in OTHER:
            res = other_task(model, fam, task)
            if res is None:
                continue
            J, meta, e = res
            C += corr_rows(J, STATS_OTHER, model, task, fam)
            # split half by group (5 random splits): rank on half 1, evaluate additive effects on half 2
            groups = e.group.unique()
            for rep in range(5):
                gsel = set(rng.permutation(groups)[: len(groups) // 2])
                e1, e2 = e[e.group.isin(gsel)], e[~e.group.isin(gsel)]
                n1, n2 = e1.row.nunique(), e2.row.nunique()
                if n1 < 10 or n2 < 10:
                    continue
                J1 = e1.assign(any_=e1.active_A | e1.active_B, b_=e1.active_B, os_=e1.active_A ^ e1.active_B).groupby(KEY)[
                    ["any_", "b_", "os_"]].sum() / n1
                J1.columns = ["freq_any", "freq_B", "one_sided"]
                J1 = J1.join(unit_means(e1, n1).rename("exact")).fillna(0.0)
                held = unit_means(e2, n2)
                D2 = float((e2.groupby("row").margin_A.first() - e2.groupby("row").margin_B.first()).mean())
                R = rankings(J1, STATS_OTHER)
                routed = list(J1[J1.freq_any > 0].index)
                R["random routed unit"] = [routed[i] for i in rng.permutation(len(routed))]
                for name, order in R.items():
                    for K, v in sim_curve(order, held, D2).items():
                        SIM.append(dict(model=model, task=task, family=fam, ranking=name, K=K, sim=v, rep=rep))
            print(f"[routing] {model} {task}: {len(J)} units", flush=True)
    Cdf = pd.DataFrame(C)
    Sdf = pd.DataFrame(SIM)
    Cdf.to_parquet(OUT / "corr.parquet", index=False)
    Sdf.to_parquet(OUT / "sim.parquet", index=False)
    pd.DataFrame(META).to_parquet(OUT / "meta.parquet", index=False)

    def fmt(v, nd=2):
        if isinstance(v, (float, np.floating)):
            return "-" if not np.isfinite(v) else f"{v:.{nd}f}"
        return str(v)

    def md(df, nd=2):
        cols = list(df.columns)
        Lh = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
        for _, r in df.iterrows():
            Lh.append("| " + " | ".join(fmt(r[c], nd) for c in cols) + " |")
        return "\n".join(Lh) + "\n"

    Cdf["fam2"] = np.where(Cdf.family == "sva", "SVA", "other tasks")
    CM = Cdf.groupby(["model", "fam2", "site", "stat"])[["spearman_abs", "pearson_abs", "top20"]].mean().reset_index()
    SM = Sdf.groupby(["model", "family", "ranking", "K"]).sim.mean().reset_index()
    SM["fam2"] = np.where(SM.family == "sva", "SVA (held-out)", "other tasks (split half)")
    SW = SM.groupby(["model", "fam2", "ranking", "K"]).sim.mean().unstack("K").reset_index()

    # figure: K = 20 simulated rescue by ranking, per model, SVA and other tasks
    show = ["exact signed", "relp signed", "freq_B", "w_B", "dw", "one_sided", "random routed unit"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, fam in zip(axes, ["SVA (held-out)", "other tasks (split half)"]):
        g = SW[SW.fam2 == fam]
        xs = np.arange(len(show))
        for i, m in enumerate(MODELS):
            gg = g[g.model == m].set_index("ranking").reindex(show)
            ax.bar(xs + i * 0.2 - 0.3, gg[20].values, width=0.2, label=MODELS[m][2])
        ax.set_xticks(xs, show, rotation=30, fontsize=8)
        ax.set_title(f"{fam}: additive rescue of the top 20 units", fontsize=9)
        ax.axhline(0, color="0.5", lw=0.6)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG, dpi=130)

    L = ["# A9: routing statistics vs causal effect\n",
         "Generated by `scripts/relp_moe_p10_routing.py` (CPU). Units = (layer, position, expert); exact = discovery mean of the "
         "single-expert swap (denoise); statistics defined in the script header (w_*, dw only for SVA, from the gate probe's router "
         "logits). Correlations over units routed at least once; 'early' = changed token, layers 0-2; 'late' = final token, last 8 "
         "layers. relp (reference) = RelP endpoint B on the same units.\n",
         "## 1. Rank correlation with |exact| (mean over tasks)\n", md(CM, 3),
         "## 2. Simulated rescue of a routing-only ranking (additive single-unit effects on held-out pairs)\n",
         "SVA: rank on discovery, add the validation + test single-patch effects of the top K units, divide by the held-out paired "
         "difference. Other tasks: the same on a group-wise split half of the discovery pairs (5 splits). 'REAL' rows = the measured "
         "joint held-out add-back of the same list (p9_addback) to show the additive approximation's error.\n",
         md(SW.rename(columns={k: f"K={k}" for k in KS}), 3),
         "## 3. Per task (SVA, all units)\n",
         md(Cdf[(Cdf.family == "sva") & (Cdf.site == "all")][["model", "task", "stat", "units", "spearman_abs", "pearson_abs", "top20"]], 3),
         "## 4. Checks\n", md(pd.DataFrame(META), 3)]
    TAB.write_text("\n".join(L))
    print("\n".join(L)[:12000])


if __name__ == "__main__":
    main()
