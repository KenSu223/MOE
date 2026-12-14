#!/usr/bin/env python3
"""Phase 11 A4 (agent p11-moe, CPU): does the label information carried by LATER routing decisions predict the size of the routing
channel (the share of RelP's early-site error that later routing carries)?

Routing channel per cell (model x task): the early site = the whole MoE output at the changed (last subject) token, layers 0-2 (primary;
layer 0 alone as secondary). From the freeze decompositions (Phase 8 / 9 / 10 and the new runs of this item):
  routing = effect_natural - effect_R (later top-k sets and routing weights held at the unpatched run's values),
  share_gap = routing / (effect_natural - RelP)   (the paper plan's "routing share of RelP's early-site error"),
  share_exact = routing / effect_natural          (the share of the exact early effect that travels through later routing).
Label information in later routing (from the natural A / B runs of each pair, routing records of the patch grids): a pair's two runs
differ only by the label, so the conditional MI of an expert's routing indicator with the label given the pair is 1 bit if the
expert is routed in exactly one of the two runs and 0 otherwise; summed over the experts of a site it is |S_A xor S_B|. We report the
share of routing slots that flip between the twins, flip = |S_A xor S_B| / (2k), averaged over pairs and over
  later  = layers >= 3, positions from the first changed token on;  final = layers >= 3 at the final token;
  subject = layers >= 3 at the changed token;  early = layers 0-2 at the changed token.
For SVA also the unconditional MI with the subject's number (sum over experts, layers >= 3, final token).
Outputs: results/relp_p11/moe/a4/{channel,labelinfo,cells}.parquet, results/tables/relp_moe_p11_moe_channel.md,
results/figures/relp_moe_p11_moe_channel.png.  Run: .venv-analysis/bin/python scripts/relp_p11_moe_channel.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results/relp_p11/moe/a4"
TAB = ROOT / "results/tables/relp_moe_p11_moe_channel.md"
FIG = ROOT / "results/figures/relp_moe_p11_moe_channel.png"
SVA = ("simple", "nounpp", "rc", "within_rc")
E_R = {"qwen3": 128, "mixtral": 8, "mixtral22": 8, "olmoe": 64, "llamamoe2_top2": 8, "llamamoe2_res": 7}
K_R = {"qwen3": 8, "mixtral": 2, "mixtral22": 2, "olmoe": 8, "llamamoe2_top2": 2, "llamamoe2_res": 1}
LABEL = {"qwen3": "Qwen3-30B-A3B", "mixtral": "Mixtral-8x7B", "mixtral22": "Mixtral-8x22B", "olmoe": "OLMoE",
         "llamamoe2_top2": "LLaMA-MoE top-2", "llamamoe2_res": "LLaMA-MoE top-1+res"}


def task_family(task):
    return "SVA" if task in SVA else task


# ----------------------------------------------------------------------------------------------------------------------
# routing channel
# ----------------------------------------------------------------------------------------------------------------------
def channel_rows():
    rows = []

    def add(model, task, src, nat, R, relp, nat0=None, R0=None, relp0=None):
        rows.append(dict(model=model, task=task, family=task_family(task), src=src, exact=nat, relp=relp, routing=nat - R,
                         gap=nat - relp, share_gap=(nat - R) / (nat - relp) if abs(nat - relp) > 1e-9 else np.nan,
                         share_exact=(nat - R) / nat if abs(nat) > 1e-9 else np.nan,
                         exact_L0=nat0, share_gap_L0=((nat0 - R0) / (nat0 - relp0)) if nat0 is not None and abs(nat0 - relp0) > 1e-9 else np.nan))
    # SVA, Qwen3 / Mixtral (Phase 8) and OLMoE (Phase 9)
    for f in ("results/relp_sva_moe/p8/s23_freeze_units.parquet", "results/relp_sva_moe/p9_olmoe/s23_freeze_units.parquet"):
        p = ROOT / f
        if not p.exists():
            continue
        s = pd.read_parquet(p)
        s = s[(s.kind == "position") & (s.layer <= 2) & s.pos_class.str.startswith("subject")]
        for (model, task), g in s.groupby(["model", "task"]):
            g0 = g[g.layer == 0]
            add(model, task, f.split("/")[2], g.effect_natural.sum(), g.effect_R.sum(), g.relp.sum(),
                g0.effect_natural.sum(), g0.effect_R.sum(), g0.relp.sum())
    # SVA, Mixtral-8x22B (p8_freeze, computed here as relp_moe_p8_analyze does: unit means over the freeze rows; RelP = endpoint B)
    import relp_moe_p8_data as D8
    for task in SVA:
        b = ROOT / f"results/relp_sva_moe/mixtral22/paper/{task}"
        if not (b / "p8_freeze/freeze.parquet").exists():
            continue
        fz = pd.read_parquet(b / "p8_freeze/freeze.parquet")
        man = [json.loads(l) for l in (ROOT / f"data/relp_sva/mixtral22_paper_v1/{task}/discovery.jsonl").read_text().splitlines() if l.strip()]
        pos = man[0]["changed_positions"][0]
        fz = fz[(fz.kind == "position") & (fz.layer <= 2) & (fz.pos == pos)]
        nf = fz.row.nunique()
        sc = D8.load_sparse(b / "p8_rules/scores_B.npz")
        rws = set(fz.row.unique())
        sc = sc[sc.row.isin(rws) & (sc.layer <= 2) & (sc.pos == pos)]
        rel = sc.groupby("layer").relp.sum() / nf
        g = fz.groupby("layer")[["effect_natural", "effect_R"]].sum() / nf
        add("mixtral22", task, "p8_freeze (this item)", float(g.effect_natural.sum()), float(g.effect_R.sum()), float(rel.sum()),
            float(g.effect_natural.get(0, 0)), float(g.effect_R.get(0, 0)), float(rel.get(0, 0)))
    # SVA, LLaMA-MoE (Phase 10, whole layer 0 only)
    p = ROOT / "results/relp_sva_moe/llamamoe_analysis/freeze_early.parquet"
    if p.exists():
        s = pd.read_parquet(p)
        s = s[(s.kind == "position") & s.model.str.startswith("llamamoe")]
        for r in s.itertuples():
            add(r.model, r.task, "llamamoe freeze_early (layer 0)", r.natural, r.R, r.relp, r.natural, r.R, r.relp)
    # stage 3 (Phase 8): layers 0-2 at the subject role
    for model in ("qwen3", "mixtral"):
        for task in ("counterfact", "twohop"):
            p = ROOT / f"results/relp_p8/{model}/{task}/freeze_units.parquet"
            if not p.exists():
                continue
            s = pd.read_parquet(p)
            s = s[(s.kind == "position") & (s.layer <= 2) & (s.role == 0)]
            s0 = s[s.layer == 0]
            add(model, task, "relp_p8 freeze_units", s.effect_natural.sum(), s.effect_R.sum(), s.relp.sum(),
                s0.effect_natural.sum(), s0.effect_R.sum(), s0.relp.sum())
    # new freeze runs of this item (step-4 cells; scripts/relp_moe_p8_run3.py freeze into results/relp_p11/moe/a4/freeze/<model>/<task>)
    for d in sorted((OUT / "freeze").glob("*/*/run_meta.json")):
        if json.loads(d.read_text()).get("status") != "complete":
            continue
        model, task = d.parent.parent.name, d.parent.name
        base = ROOT / ("results/relp_p8" if task in ("counterfact", "twohop") else "results/relp_p9") / model / task
        fz = pd.read_parquet(d.parent / "freeze.parquet")
        spec = json.loads((d.parent / "units.json").read_text())
        nf = fz.row.nunique()
        effs = [c for c in fz.columns if c.startswith("effect_")]
        g = fz.groupby("unit")[effs].sum() / nf
        sB = np.load(base / "rules/scores_B.npz")
        rows_f = np.sort(fz.row.unique())
        rr = sB["v_relp_role"][rows_f].mean(0)                        # [L, 2, E]
        nat = R_ = rel = 0.0
        nat0 = R0 = rel0 = 0.0
        for ui, sp in enumerate(spec):
            if sp["kind"] != "position" or sp["role"] != 0 or sp["layer"] > 2 or ui not in g.index:
                continue
            v = float(rr[sp["layer"], 0].sum())
            nat += g.loc[ui, "effect_natural"]
            R_ += g.loc[ui, "effect_R"]
            rel += v
            if sp["layer"] == 0:
                nat0, R0, rel0 = g.loc[ui, "effect_natural"], g.loc[ui, "effect_R"], v
        add(model, task, "a4 freeze (this item)", nat, R_, rel, nat0, R0, rel0)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# label information in later routing
# ----------------------------------------------------------------------------------------------------------------------
def flip_stats(ta, tb, first, subj, E, k, L):
    """ta, tb [L, n, T, k] long; first / subj [n] (first changed / subject position). Returns dict of mean flip shares."""
    n, T = ta.shape[1], ta.shape[2]

    def ind(t):
        X = torch.zeros(*t.shape[:-1], E + 1, dtype=torch.bool)
        X.scatter_(-1, t.long().clamp(max=E), True)
        return X[..., :E]
    XA, XB = ind(ta), ind(tb)                                          # [L, n, T, E]
    fl = (XA ^ XB).sum(-1).float() / (2 * k)                            # [L, n, T]
    pos = torch.arange(T)[None, :]
    after = pos >= torch.as_tensor(first)[:, None]                      # [n, T]
    lay = torch.arange(L)[:, None, None]
    late = (lay >= 3)
    out = {}
    m = late & after[None]
    out["later"] = float((fl * m).sum() / m.sum())
    out["final"] = float(fl[3:, :, T - 1].mean())
    sj = torch.as_tensor(subj)
    out["subject"] = float(fl[3:, torch.arange(n), sj].mean())
    out["early"] = float(fl[:3, torch.arange(n), sj].mean())
    # by depth thirds at the final token
    for nm, lo, hi in (("final_l1", 3, L // 3), ("final_l2", L // 3, 2 * L // 3), ("final_l3", 2 * L // 3, L)):
        out[nm] = float(fl[lo:hi, :, T - 1].mean())
    return out


def label_mi_sva(ta, tb, yA, E, L):
    """Sum over experts of I(X_e; number) at the final token, mean over layers >= 3 (bits; plug-in)."""
    from relp_p11_moe_pairs import indicators, mi_label
    n, T = ta.shape[1], ta.shape[2]
    y = np.r_[yA, 1 - yA]
    vals = []
    for l in range(3, L):
        X = indicators(torch.cat([ta[l, :, T - 1], tb[l, :, T - 1]]), E)
        vals.append(mi_label(X, y).sum())
    return float(np.mean(vals))


def labelinfo_rows():
    out = []
    # SVA (patch_full routing: discovery + validation + test)
    for model in E_R:
        for task in SVA:
            f = ROOT / f"results/relp_sva_moe/{model}/paper/{task}/patch_full/routes.pt"
            if not f.exists():
                continue
            ta, tb = torch.load(f, weights_only=False)
            rows = []
            for sp in ("discovery", "validation", "test"):
                rows += [json.loads(l) for l in (ROOT / f"data/relp_sva/{model}_paper_v1/{task}/{sp}.jsonl").read_text().splitlines() if l.strip()]
            L, n = ta.shape[:2]
            first = np.array([min(r["changed_positions"]) for r in rows])
            subj = np.array([r["changed_positions"][-1] for r in rows])
            st = flip_stats(ta, tb, first, subj, E_R[model], K_R[model], L)
            from relp_p11_moe_pairs import number_label
            yA = number_label(rows, task)
            st["mi_number_final"] = label_mi_sva(ta, tb, yA, E_R[model], L)
            out.append(dict(model=model, task=task, family="SVA", pairs=n, **st))
    # stage 3 and step 4 (routes_T*.pt of the patch grids)
    for base in (ROOT / "results/relp_p8", ROOT / "results/relp_p9"):
        for d in sorted(base.glob("*/*/patch/rows.parquet")):
            model, task = d.parent.parent.parent.name, d.parent.parent.name
            if model not in E_R:
                continue
            rr = pd.read_parquet(d)
            acc, wts = {}, 0
            for f in sorted(d.parent.glob("routes_T*.pt")):
                z = torch.load(f, weights_only=False)
                ids = z["row_ids"]
                sub = rr.set_index("row_id").loc[ids]
                st = flip_stats(z["ta"], z["tb"], sub.first_changed.values, sub.subject_pos.values, E_R[model], K_R[model], z["ta"].shape[0])
                w = len(ids)
                for k_, v_ in st.items():
                    acc[k_] = acc.get(k_, 0.0) + v_ * w
                wts += w
            if wts:
                out.append(dict(model=model, task=task, family=task_family(task), pairs=wts, **{k_: v_ / wts for k_, v_ in acc.items()}))
    return pd.DataFrame(out)


def md(df, nd=3):
    cols = list(df.columns)
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in df.itertuples(index=False):
        s += "| " + " | ".join("" if isinstance(v, float) and not np.isfinite(v) else (f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v))
                               for v in r) + " |\n"
    return s


def main():
    from scipy.stats import pearsonr, spearmanr
    OUT.mkdir(parents=True, exist_ok=True)
    ch = channel_rows()
    ch.to_parquet(OUT / "channel.parquet", index=False)
    li = labelinfo_rows()
    li.to_parquet(OUT / "labelinfo.parquet", index=False)
    cells = ch.merge(li, on=["model", "task", "family"], how="left")
    lm = ROOT / "results/relp_p11/moe/a3/label_mi.parquet"          # A3 (b): per-expert I(routing; number), SVA
    if lm.exists():
        L = pd.read_parquet(lm)
        e = L[(L["where"] == "changed") & (L.layer <= 2)].groupby(["model", "task"]).mi.sum().rename("mi_number_early") / 3
        s_ = L[(L["where"] == "changed") & (L.layer >= 3)].groupby(["model", "task"]).apply(
            lambda h: h.groupby("layer").mi.sum().mean(), include_groups=False).rename("mi_number_subject_later")
        cells = cells.merge(e.reset_index(), on=["model", "task"], how="left").merge(s_.reset_index(), on=["model", "task"], how="left")
    rs = ROOT / "results/relp_p11/moe/a4/routeswap_summary.parquet"   # route-swap rescue (scripts/relp_p11_moe_x6_analyze.py)
    if rs.exists():
        R = pd.read_parquet(rs)
        for l0 in sorted(R.from_layer.unique()):
            for mode in sorted(R["mode"].unique()):
                x = R[(R.from_layer == l0) & (R["mode"] == mode)][["model", "task", "rescue"]].rename(columns={"rescue": f"swap_L{l0}_{mode}"})
                cells = cells.merge(x, on=["model", "task"], how="left")
    cells.to_parquet(OUT / "cells.parquet", index=False)
    print(cells[["model", "task", "exact", "relp", "share_gap", "share_exact", "later", "final", "subject", "early"]].round(3).to_string())
    # correlations over cells with an early site (exact >= 1 logit)
    use = cells[(cells.exact >= 1.0) & cells.later.notna()]
    cor = []
    for y in ("share_gap", "share_exact"):
        for x in ("later", "final", "subject", "early", "final_l1", "final_l2", "final_l3", "mi_number_early", "mi_number_subject_later",
                  "mi_number_final") + tuple(c for c in use.columns if c.startswith("swap_")):
            if x not in use:
                continue
            ok = use[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(ok) >= 4:
                rs = spearmanr(ok[x], ok[y])
                rp = pearsonr(ok[x], ok[y])
                cor.append(dict(y=y, x=x, cells=len(ok), spearman=rs.statistic, p_spearman=rs.pvalue, pearson=rp.statistic, p_pearson=rp.pvalue))
    cor = pd.DataFrame(cor)
    cor.to_parquet(OUT / "correlations.parquet", index=False)
    # per family (task-level means)
    t = "# Phase 11 A4: label information in later routing vs the routing channel\n\nGenerated by scripts/relp_p11_moe_channel.py (agent p11-moe).\n\n"
    t += "Early site = whole MoE output at the changed (last subject) token, layers 0-2; exact = denoise patch (logits, mean over the freeze " \
         "rows); routing = exact minus the patch with later top-k sets and weights frozen; share_gap = routing / (exact - RelP); share_exact = " \
         "routing / exact; *_L0 = layer 0 alone. Flip = share of routing slots that differ between the twin runs A and B (= the conditional " \
         "label information of the routing indicators, per slot); later = layers >= 3 from the first changed token on; final / subject = " \
         "layers >= 3 at that token; early = layers 0-2 at the changed token. mi_number_final = sum over experts of I(routing; number), " \
         "layers >= 3, final token (SVA only, bits).\n\n"
    cols = ["model", "task", "src", "exact", "relp", "routing", "share_gap", "share_exact", "exact_L0", "share_gap_L0", "early", "subject",
            "final", "later", "mi_number_early", "mi_number_subject_later", "mi_number_final"] + [c for c in cells.columns if c.startswith("swap_")]
    t += "## Cells\n\n" + md(cells[[c for c in cols if c in cells]].sort_values(["model", "task"]), 3) + "\n"
    t += "## Correlation over cells with an early site (exact >= 1 logit)\n\n" + md(cor, 3) + "\n"
    oth = li.merge(ch[["model", "task"]], on=["model", "task"], how="left", indicator=True)
    oth = oth[oth._merge == "left_only"].drop(columns="_merge")
    if len(oth):
        t += "## Cells without a freeze decomposition (label information only)\n\n" + md(oth[["model", "task", "pairs", "early", "subject", "final", "later"]], 3) + "\n"
    TAB.write_text(t)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        mk = {"SVA": "o", "counterfact": "s", "twohop": "^"}
        for i, x in enumerate(("later", "final")):
            for model, g in use.groupby("model"):
                for fam, gg in g.groupby("family"):
                    ax[i].scatter(gg[x], gg.share_gap, marker=mk.get(fam, "D"), s=40, label=f"{LABEL.get(model, model)} {fam}")
            ax[i].set_xlabel({"later": "flip share of later routing (layers >= 3, from the changed token)",
                              "final": "flip share of later routing at the final token"}[x])
            ax[i].set_ylabel("routing share of RelP's early-site error")
            ax[i].axhline(0, color="grey", lw=0.5)
        ax[0].legend(fontsize=6, ncol=2)
        fig.tight_layout()
        FIG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG, dpi=130)
    except Exception as e:  # noqa: BLE001
        print("figure failed", e)
    print(cor.round(3).to_string())


if __name__ == "__main__":
    main()
