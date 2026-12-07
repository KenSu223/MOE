#!/usr/bin/env python
"""Phase 10 A6 + X3 (CPU part; p10-mech): early-site concentration vs routing at the changed token, from existing grids.

For every MoE model and task, per discovery pair, at the changed token (SVA: the changed position; step-4 / CounterFact /
two-hop: role 0 = the last changed token) and layers 0-2 (denoise, exact single patches, complete replacement):
  routing class   number of experts shared by the A and B top-k sets at that token (from the grid's active_A / active_B over
                  the union): same (shared = k), partly (0 < shared < k), disjoint (shared = 0)
  W               whole-MoE-output patch effect at (layer, token)
  single experts  effect of every expert routed in A or B; best = the largest in W's direction; best / W; sum of singles / W
  PR              participation ratio (sum |e|)^2 / sum e^2 over the union (effective number of experts carrying the effect)
Normalised by the pair's paired difference D = F_A - F_B where stated. Vector shares (what each expert writes) come from the
GPU probe scripts/relp_moe_p10_early_probe.py (results/relp_p10/early/probe_<model>_*.parquet) when present.

Grids: SVA results/relp_sva_moe/<model>/paper/<task>/patch_full; step-4 results/relp_p9/<model>/<task>/patch;
CounterFact / two-hop results/relp_p8/<model>/<task>/patch.
Outputs: results/relp_p10/early/{pairs,summary,class_summary,dominant}.parquet, results/tables/relp_moe_p10_early.md,
results/figures/relp_moe_p10_early_{classes,share}.png
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/relp_p10/early"
TAB = ROOT / "results/tables/relp_moe_p10_early.md"
FIG = ROOT / "results/figures"
MODELS = {"mixtral": (8, 2, "Mixtral-8x7B"), "mixtral22": (8, 2, "Mixtral-8x22B"), "qwen3": (128, 8, "Qwen3-30B-A3B"),
          "olmoe": (64, 8, "OLMoE-1B-7B")}
SVA = ("simple", "nounpp", "rc", "within_rc")
STEP4 = ("l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e1_e2a", "e3_e2a", "e1_a2e", "e3_a2e", "e3p3_a2e")
STAGE3 = ("counterfact", "twohop")
COLS = ["row", "direction", "kind", "layer", "pos", "expert", "active_A", "active_B", "margin_A", "margin_B", "effect"]


def sources():
    for m in MODELS:
        for t in SVA:
            d = ROOT / f"results/relp_sva_moe/{m}/paper/{t}/patch_full"
            if d.exists():
                yield m, t, "sva", d
        for t in STEP4:
            d = ROOT / f"results/relp_p9/{m}/{t}/patch"
            if (d / "patch.parquet").exists():
                yield m, t, "step4", d
        for t in STAGE3:
            d = ROOT / f"results/relp_p8/{m}/{t}/patch"
            if (d / "patch.parquet").exists():
                yield m, t, "stage3", d


def load(model, task, fam, d):
    if fam == "sva":
        t = json.loads(open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl").readline())["changed_positions"][0]
        f = (ds.field("split") == "discovery") & (ds.field("direction") == "denoise") & (ds.field("layer") <= 2) & \
            (ds.field("pos") == t)
        x = ds.dataset(sorted(glob.glob(str(d / "part_*.parquet")))).to_table(columns=COLS, filter=f).to_pandas()
    else:
        f = (ds.field("direction") == "denoise") & (ds.field("layer") <= 2) & (ds.field("role") == 0)
        x = ds.dataset(str(d / "patch.parquet")).to_table(columns=COLS + ["role"], filter=f).to_pandas()
        if fam == "stage3":   # discovery rows only (the stage-3 grid also holds other splits' rows if any)
            rows = pd.read_parquet(d / "rows.parquet")
            disc = set(rows[rows.split == "discovery"].row)
            x = x[x.row.isin(disc)]
    return x


def per_pair(x, k):
    pos = x[x.kind == "position"].set_index(["row", "layer"])
    ex = x[x.kind == "expert"]
    recs = []
    for (row, layer), g in ex.groupby(["row", "layer"]):
        if (row, layer) not in pos.index:
            continue
        p = pos.loc[(row, layer)]
        W = float(p.effect)
        D = float(p.margin_A - p.margin_B)
        shared = int((g.active_A & g.active_B).sum())
        e = g.effect.values.astype(float)
        sgn = 1.0 if W >= 0 else -1.0
        bi = int(np.argmax(sgn * e))
        best = float(e[bi])
        ssum = float(e.sum())
        pr = float(np.abs(e).sum() ** 2 / max((e ** 2).sum(), 1e-12))
        recs.append(dict(row=row, layer=layer, D=D, W=W, shared=shared, union=len(g),
                         cls="same" if shared == k else ("disjoint" if shared == 0 else "partly"),
                         best=best, best_expert=int(g.expert.values[bi]),
                         best_both=bool(g.active_A.values[bi] and g.active_B.values[bi]), sum_single=ssum, pr=pr))
    return pd.DataFrame(recs)


def summarise(P):
    out = []
    for (model, task, fam, layer), g in P.groupby(["model", "task", "family", "layer"]):
        E, k, _ = MODELS[model]
        big = g[(g.W / g.D) >= 0.25]
        out.append(dict(model=model, task=task, family=fam, layer=layer, E=E, k=k, pairs=len(g),
                        frac_same=(g.cls == "same").mean(), frac_partly=(g.cls == "partly").mean(),
                        frac_disjoint=(g.cls == "disjoint").mean(), mean_shared=g.shared.mean(),
                        W_over_D=g.W.sum() / g.D.sum(), best_over_W=g.best.sum() / g.W.sum() if g.W.sum() != 0 else np.nan,
                        sum_over_W=g.sum_single.sum() / g.W.sum() if g.W.sum() != 0 else np.nan,
                        best_over_W_median_big=float((big.best / big.W).median()) if len(big) else np.nan,
                        pairs_big=len(big), pr_median=g.pr.median(),
                        top_expert=int(g.best_expert.mode().iloc[0]), top_expert_frac=(g.best_expert == g.best_expert.mode().iloc[0]).mean(),
                        best_both_frac=g.best_both.mean()))
    return pd.DataFrame(out)


def class_summary(P):
    out = []
    for (model, layer, cls), g in P[P.layer == 0].groupby(["model", "layer", "cls"]):
        for fam_name, gg in (("all tasks", g), ("SVA", g[g.family == "sva"]), ("other tasks", g[g.family != "sva"])):
            if len(gg) < 5:
                continue
            big = gg[(gg.W / gg.D) >= 0.25]
            out.append(dict(model=model, layer=layer, cls=cls, family=fam_name, pairs=len(gg), tasks=gg.task.nunique(),
                            W_over_D=gg.W.sum() / gg.D.sum(),
                            best_over_W=gg.best.sum() / gg.W.sum() if gg.W.sum() != 0 else np.nan,
                            best_over_W_median_big=float((big.best / big.W).median()) if len(big) else np.nan,
                            pairs_big=len(big), pr_median=gg.pr.median()))
    return pd.DataFrame(out)


def probe_tables():
    """Vector shares at the changed token from the GPU probe (SVA only)."""
    rows = []
    for m in MODELS:
        fp, fe = OUT / f"probe_{m}_pairs.parquet", OUT / f"probe_{m}_experts.parquet"
        if not (fp.exists() and fe.exists()):
            continue
        p, e = pd.read_parquet(fp), pd.read_parquet(fe)
        for (task, layer), g in e.groupby(["task", "layer"]):
            pp = p[(p.task == task) & (p.layer == layer)]
            # per pair: the expert with the largest share of the MoE difference, its share, PR of |share_do|
            top = g.loc[g.groupby("row").share_do.idxmax()]
            prs = g.groupby("row").share_do.apply(lambda s: float(np.abs(s).sum() ** 2 / max((s ** 2).sum(), 1e-12)))
            dom = int(top.expert.mode().iloc[0])
            gd = g[g.expert == dom]
            rows.append(dict(model=m, task=task, layer=layer, pairs=len(pp), frac_same=(pp.n_shared == pp.k).mean(),
                             norm_dh_over_hB=(pp.norm_dh / pp.norm_hB).mean(), proj_moe=pp.proj_moe.mean(),
                             proj_attn=pp.proj_attn.mean(), proj_in=pp.proj_in.mean(),
                             top_share_do=top.share_do.mean(), top_share_dh=top.share_dh.mean(), pr_do_median=prs.median(),
                             dom_expert=dom, dom_frac=(top.expert == dom).mean(),
                             dom_share_oB=gd.share_oB.mean() if len(gd) else np.nan,
                             dom_share_do=gd.share_do.sum() / len(pp), dom_share_dh=gd.share_dh.sum() / len(pp),
                             dom_dc_over_hB=float((gd.set_index("row").norm_dc / pp.set_index("row").norm_hB).mean())))
    return pd.DataFrame(rows)


def fmt(v, nd=2):
    if isinstance(v, (float, np.floating)):
        return "-" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def md(df, nd=2):
    cols = list(df.columns)
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    for m, t, fam, d in sources():
        E, k, _ = MODELS[m]
        x = load(m, t, fam, d)
        if x.empty:
            continue
        P = per_pair(x, k)
        P["model"], P["task"], P["family"] = m, t, fam
        parts.append(P)
        print(f"[early] {m} {t}: {P.row.nunique()} pairs", flush=True)
    P = pd.concat(parts, ignore_index=True)
    P.to_parquet(OUT / "pairs.parquet", index=False)
    S = summarise(P)
    S.to_parquet(OUT / "summary.parquet", index=False)
    C = class_summary(P)
    C.to_parquet(OUT / "class_summary.parquet", index=False)
    V = probe_tables()
    if len(V):
        V.to_parquet(OUT / "probe_summary.parquet", index=False)

    # figures: routing class shares and best-single / whole-layer share at layer 0, per model and task
    s0 = S[S.layer == 0].copy()
    s0["label"] = s0.model.map(lambda m: MODELS[m][2]) + " " + s0.task
    s0 = s0.sort_values(["model", "family", "task"])
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4, 0.22 * len(s0))), sharey=True)
    y = np.arange(len(s0))
    axes[0].barh(y, s0.frac_same, color="#4C72B0", label="same top-k set")
    axes[0].barh(y, s0.frac_partly, left=s0.frac_same, color="#DD8452", label="partly shared")
    axes[0].barh(y, s0.frac_disjoint, left=s0.frac_same + s0.frac_partly, color="#C44E52", label="disjoint")
    axes[0].set_yticks(y, s0.label, fontsize=7)
    axes[0].set_xlabel("share of pairs (layer 0, changed token)")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    axes[1].barh(y, s0.best_over_W.clip(-0.2, 1.2), color="#55A868")
    axes[1].axvline(1, color="0.5", lw=0.8)
    axes[1].set_xlabel("best single expert / whole layer-0 MoE patch (ratio of sums)")
    for ax in axes:
        ax.invert_yaxis()
    fig.suptitle("Layer 0 at the changed token: routing agreement between the twins and single-expert concentration", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "relp_moe_p10_early_classes.png", dpi=130)

    # figure 2: per-pair best / W against shared experts, layer 0, per model
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, m in zip(axes, MODELS):
        g = P[(P.model == m) & (P.layer == 0) & ((P.W / P.D) >= 0.25)]
        if len(g) == 0:
            ax.set_title(f"{MODELS[m][2]}: no pair with W >= 0.25 D", fontsize=9)
            continue
        jit = np.random.default_rng(0).uniform(-0.15, 0.15, len(g))
        ax.scatter(g.shared + jit, (g.best / g.W).clip(-0.3, 1.3), s=5, alpha=0.4,
                   c=np.where(g.family == "sva", "#4C72B0", "#DD8452"))
        ax.set_xlabel(f"experts shared by A and B (k = {MODELS[m][1]})")
        ax.set_title(f"{MODELS[m][2]} ({len(g)} pairs; blue SVA)", fontsize=9)
    axes[0].set_ylabel("best single expert / whole layer 0")
    fig.tight_layout()
    fig.savefig(FIG / "relp_moe_p10_early_share.png", dpi=130)

    # markdown
    L = ["# A6 / X3: early-site concentration vs routing at the changed token\n",
         "Generated by `scripts/relp_moe_p10_early.py` (CPU) from the exact single-patch grids (denoise, discovery pairs; "
         "SVA: patch_full, step-4: results/relp_p9/<model>/<task>/patch, CounterFact / two-hop: results/relp_p8/<model>/<task>/patch). "
         "W = whole-MoE-output patch at (layer, changed token); D = F_A - F_B; best = largest single-expert patch in W's direction; "
         "PR = participation ratio of the single-expert effects over the experts routed in A or B. Classes: same = the A and "
         "B top-k sets are equal at that token; partly = some shared; disjoint = none shared. Ratios are ratios of sums over "
         "pairs; 'median (W >= 0.25 D)' is the per-pair median restricted to pairs where the layer carries at least a quarter "
         "of the difference.\n"]
    show = ["model", "task", "E", "k", "pairs", "frac_same", "frac_partly", "frac_disjoint", "W_over_D", "best_over_W",
            "best_over_W_median_big", "pairs_big", "sum_over_W", "pr_median", "top_expert", "top_expert_frac"]
    L.append("## 1. Layer 0, every model and task\n")
    L.append(md(S[S.layer == 0].sort_values(["model", "family", "task"])[show], 2))
    L.append("## 2. Layer 0 by routing class (pooled over tasks)\n")
    L.append("The test of the top-2 confounder: within one model, does single-expert concentration follow the routing class?\n")
    L.append(md(C.sort_values(["model", "family", "cls"]), 2))
    L.append("## 3. Layers 1-2 (SVA)\n")
    L.append(md(S[(S.layer > 0) & (S.family == "sva")].sort_values(["model", "task", "layer"])[["model", "task", "layer"] + show[4:]], 2))
    if len(V):
        L.append("## 4. What the experts write at the changed token (SVA, GPU probe outside our engines)\n")
        L.append("norm_dh_over_hB = ||h_A - h_B|| / ||h_B|| after the layer; proj_* = projection shares of the A - B difference of "
                 "the MoE output, the attention output and the incoming residual on the residual difference after the layer; "
                 "top_share_do = per pair, the largest single-expert share of the MoE difference (<Delta c_e, Delta o> / ||Delta o||^2); "
                 "pr_do = participation ratio of those shares; dom_expert = the expert most often largest; dom_share_* = its mean share "
                 "of the B output / the MoE difference / the residual difference (0 where not routed); dom_dc_over_hB = "
                 "||Delta c_dom|| / ||h_B||.\n")
        L.append(md(V.sort_values(["model", "task", "layer"]), 2))
    TAB.write_text("\n".join(L))
    print("\n".join(L)[:6000])


if __name__ == "__main__":
    main()
