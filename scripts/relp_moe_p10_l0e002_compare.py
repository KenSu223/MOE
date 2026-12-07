#!/usr/bin/env python
"""Phase 10 X3 (p10-mech), CPU: compare the outside-engine replication (scripts/relp_moe_p10_l0e002_hf.py ->
results/relp_p10/l0e002/hf/) with the project's engine grid (results/relp_sva_moe/mixtral/paper/<task>/patch_full, layer 0,
changed position, the same discovery rows), pair by pair.

Matches: HF expert_replace(e) <-> engine expert unit e; HF moe_layer <-> engine position unit; HF e2_add <-> engine expert 2
(alternative reading of the swap); HF base F_A / F_B <-> engine margin_A / margin_B.
Outputs: results/relp_p10/l0e002/hf_vs_engine.parquet, results/tables/relp_moe_p10_l0e002_hf.md,
results/figures/relp_moe_p10_l0e002_hf_scatter.png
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

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "results/relp_p10/l0e002/hf"
OUT = ROOT / "results/relp_p10/l0e002"
TAB = ROOT / "results/tables/relp_moe_p10_l0e002_hf.md"
FIG = ROOT / "results/figures/relp_moe_p10_l0e002_hf_scatter.png"
TASKS = ("simple", "nounpp", "rc", "within_rc")
COND_ORDER = ["expert_replace:E2", "e2_add", "expert_replace:co-routed (best)", "moe_except_e2", "moe_layer",
              "attn_component", "attn_natural", "emb_component", "resid_layer0", "emb_input"]
COND_TEXT = {
    "expert_replace:E2": "E002's contribution swapped (engine semantics: rebuild with the source's c_2)",
    "e2_add": "E002: add c_2^src - c_2^live (fp32)",
    "expert_replace:co-routed (best)": "co-routed expert swapped (the larger of the others routed at t)",
    "moe_except_e2": "whole layer-0 MoE output swapped EXCEPT E002",
    "moe_layer": "whole layer-0 MoE output swapped",
    "attn_component": "layer-0 attention output: its direct component added (MoE unchanged)",
    "attn_natural": "layer-0 attention output swapped, layer-0 MoE recomputed",
    "emb_component": "embedding: its skip-path component added (layer 0 sees the live token)",
    "resid_layer0": "whole residual after layer 0 at t swapped",
    "emb_input": "input token swapped (= the source run; sanity check)",
}


def load_engine(task, n):
    parts = sorted(glob.glob(str(ROOT / f"results/relp_sva_moe/mixtral/paper/{task}/patch_full/part_*.parquet")))
    d = pd.concat([pd.read_parquet(p) for p in parts])
    t = json.loads(open(ROOT / f"data/relp_sva/mixtral_paper_v1/{task}/discovery.jsonl").readline())["changed_positions"][0]
    d = d[(d.split == "discovery") & (d.row < n) & (d.layer == 0) & (d.pos == t)]
    return d


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    h = pd.read_parquet(HF / "rows.parquet")
    base = pd.read_parquet(HF / "base.parquet")
    dec = pd.read_parquet(HF / "decomposition.parquet")
    meta = json.load(open(HF / "run_meta.json"))
    n = max(meta["n_pairs"].values())
    joined, base_cmp = [], []
    for task in TASKS:
        eng = load_engine(task, n)
        hb = base[base.task == task].set_index("row")
        eb = eng.groupby("row")[["margin_A", "margin_B"]].first()
        bb = hb.join(eb)
        base_cmp.append(dict(task=task, n=len(bb), F_A_hf=bb.F_A.mean(), F_A_eng=bb.margin_A.mean(),
                             F_B_hf=bb.F_B.mean(), F_B_eng=bb.margin_B.mean(),
                             r_FA=pearson(bb.F_A, bb.margin_A), r_FB=pearson(bb.F_B, bb.margin_B),
                             maxabs_A=float((bb.F_A - bb.margin_A).abs().max()),
                             maxabs_B=float((bb.F_B - bb.margin_B).abs().max())))
        ht = h[h.task == task]
        ee = eng[eng.kind == "expert"][["row", "direction", "expert", "effect", "active_A", "active_B"]]
        ep = eng[eng.kind == "position"][["row", "direction", "effect"]]
        x = ht[ht.condition == "expert_replace"].merge(ee, on=["row", "direction", "expert"], suffixes=("_hf", "_eng"))
        x["match"] = np.where(x.expert == 2, "expert E2", "co-routed expert")
        x2 = ht[ht.condition == "e2_add"].merge(ee[ee.expert == 2], on=["row", "direction", "expert"],
                                                suffixes=("_hf", "_eng"))
        x2["match"] = "E2 add-difference vs engine E2"
        x3 = ht[ht.condition == "moe_layer"].merge(ep, on=["row", "direction"], suffixes=("_hf", "_eng"))
        x3["match"] = "whole layer-0 MoE"
        for xx in (x, x2, x3):
            xx["task"] = task
            joined.append(xx[["task", "row", "direction", "match", "expert", "effect_hf", "effect_eng",
                              "active_A_hf" if "active_A_hf" in xx else "active_A"]].rename(
                columns={"active_A_hf": "active_A"}))
        n_hf = ht[ht.condition == "expert_replace"].groupby(["row", "direction"]).size().sum()
        n_en = len(ee)
        assert n_hf == n_en == len(x), (task, n_hf, n_en, len(x))
    J = pd.concat(joined, ignore_index=True)
    J.to_parquet(OUT / "hf_vs_engine.parquet", index=False)
    B = pd.DataFrame(base_cmp)

    # agreement table
    agr = []
    for (task, match, direction), g in J.groupby(["task", "match", "direction"]):
        d = g.effect_hf - g.effect_eng
        agr.append(dict(task=task, unit=match, direction=direction, n=len(g), hf=g.effect_hf.mean(), engine=g.effect_eng.mean(),
                        mean_diff=d.mean(), sd_diff=d.std(), max_abs_diff=d.abs().max(),
                        pearson=pearson(g.effect_hf, g.effect_eng)))
    A = pd.DataFrame(agr)
    pooled = []
    for match, g in J.groupby("match"):
        d = g.effect_hf - g.effect_eng
        pooled.append(dict(unit=match, n=len(g), pearson=pearson(g.effect_hf, g.effect_eng), mean_diff=d.mean(),
                           sd_diff=d.std(), max_abs_diff=d.abs().max()))
    PO = pd.DataFrame(pooled)
    allu = J[J.match != "E2 add-difference vs engine E2"]
    pooled_all = pearson(allu.effect_hf, allu.effect_eng)

    # rescue per condition (share of F_A - F_B) by task and direction
    h2 = h.copy()
    h2["cond"] = h2.condition
    h2.loc[(h2.condition == "expert_replace") & (h2.expert == 2), "cond"] = "expert_replace:E2"
    co = h2[(h2.condition == "expert_replace") & (h2.expert != 2)]
    best = co.loc[co.groupby(["task", "row", "direction"]).effect.idxmax()].copy()
    best["cond"] = "expert_replace:co-routed (best)"
    h2 = pd.concat([h2[~((h2.condition == "expert_replace") & (h2.expert != 2))], best])
    R = h2.groupby(["cond", "task", "direction"]).agg(effect=("effect", "mean"), share=("share", "mean")).reset_index()

    # figure
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    cols = dict(simple="#4C72B0", nounpp="#DD8452", rc="#55A868", within_rc="#C44E52")
    for ax, match in zip(axes, ["expert E2", "co-routed expert", "whole layer-0 MoE"]):
        g = J[J.match == match]
        for task in TASKS:
            gg = g[g.task == task]
            ax.scatter(gg.effect_eng, gg.effect_hf, s=12, alpha=0.7, color=cols[task], label=task,
                       marker="o")
        lo = min(g.effect_eng.min(), g.effect_hf.min()) - 0.3
        hi = max(g.effect_eng.max(), g.effect_hf.max()) + 0.3
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
        ax.set_title(f"{match} (r = {pearson(g.effect_hf, g.effect_eng):.3f}, n = {len(g)})", fontsize=10)
        ax.set_xlabel("our engine: effect (logits)")
        ax.set_ylabel("transformers + hooks: effect (logits)")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Mixtral-8x7B, layer 0 at the changed token: outside-engine replication vs our engine "
                 "(40 discovery pairs per SVA task, denoise and noise)", fontsize=10)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=130)

    # markdown
    L = []
    L.append("# X3: Mixtral-8x7B L0E002 patch replicated outside our engines\n")
    L.append(f"Generated by `scripts/relp_moe_p10_l0e002_compare.py` from `results/relp_p10/l0e002/hf/` "
             f"(`scripts/relp_moe_p10_l0e002_hf.py`; transformers {meta['transformers']}, torch {meta['torch']}, "
             f"{meta['attn_implementation']} attention, bf16, imports moetrace: {meta['imports_moetrace']}; "
             f"{meta['seconds']:.0f} s on the A10G) and the engine grid `results/relp_sva_moe/mixtral/paper/<task>/patch_full`.\n")
    L.append(f"Pairs: first {n} discovery rows per task; changed position t = {meta['positions']}. "
             "Checks: recomposition of the per-slot contributions = MoE block output, max |diff| "
             + ", ".join(f"{t} {meta['checks'][t + '_recompose_maxabs']:.0g}" for t in TASKS)
             + "; emb + attention + MoE = layer-0 output, max |diff| "
             + ", ".join(f"{meta['checks'][t + '_decomp_maxabs']:.0g}" for t in TASKS)
             + "; input-token swap vs the source run's F, max |diff| over pairs "
             + ", ".join(f"{t} {meta['checks'][t + '_emb_input_maxabs_vs_src']:.2f}" for t in TASKS)
             + " (bf16 batch-shape noise).\n")
    L.append("## 1. Per-pair agreement with our engine\n")
    L.append("| unit | pairs x directions | Pearson | mean diff (HF - engine) | SD diff | max abs diff |")
    L.append("|---|---|---|---|---|---|")
    for _, r in PO.iterrows():
        L.append(f"| {r.unit} | {r.n} | {r.pearson:.4f} | {r.mean_diff:+.3f} | {r.sd_diff:.3f} | {r.max_abs_diff:.3f} |")
    L.append(f"\nAll matched units pooled (E2, co-routed, whole MoE; both directions; 4 tasks): Pearson {pooled_all:.4f}.\n")
    L.append("| task | unit | direction | n | HF mean | engine mean | mean diff | SD diff | Pearson |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in A.sort_values(["unit", "task", "direction"]).iterrows():
        L.append(f"| {r.task} | {r.unit} | {r.direction} | {r.n} | {r.hf:.3f} | {r.engine:.3f} | {r.mean_diff:+.3f} | "
                 f"{r.sd_diff:.3f} | {r.pearson:.3f} |")
    L.append("\nBase margins (F = logit(A's verb) - logit(B's verb)):\n")
    L.append("| task | n | F_A HF / engine | F_B HF / engine | Pearson F_A / F_B | max abs diff A / B |")
    L.append("|---|---|---|---|---|---|")
    for _, r in B.iterrows():
        L.append(f"| {r.task} | {r.n} | {r.F_A_hf:.3f} / {r.F_A_eng:.3f} | {r.F_B_hf:.3f} / {r.F_B_eng:.3f} | "
                 f"{r.r_FA:.4f} / {r.r_FB:.4f} | {r.maxabs_A:.3f} / {r.maxabs_B:.3f} |")
    L.append("\n## 2. Rescue per condition (share of F_A - F_B; denoise / noise)\n")
    L.append("| condition | " + " | ".join(TASKS) + " |")
    L.append("|---|" + "---|" * len(TASKS))
    for c in COND_ORDER:
        cells = []
        for task in TASKS:
            g = R[(R.cond == c) & (R.task == task)].set_index("direction")
            if len(g) == 0:
                cells.append("-")
                continue
            cells.append(f"{g.loc['denoise', 'share']:.3f} / {g.loc['noise', 'share']:.3f}")
        L.append(f"| {COND_TEXT[c]} | " + " | ".join(cells) + " |")
    L.append("\nIn logits (denoise; mean effect):\n")
    L.append("| condition | " + " | ".join(TASKS) + " |")
    L.append("|---|" + "---|" * len(TASKS))
    for c in COND_ORDER:
        cells = []
        for task in TASKS:
            g = R[(R.cond == c) & (R.task == task) & (R.direction == "denoise")]
            cells.append(f"{g.effect.iloc[0]:.2f}" if len(g) else "-")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L.append("\n## 3. What makes up the layer-0 A - B difference at t\n")
    L.append("Delta h1 = Delta embedding + Delta attention + sum_e Delta c_e (exact in bf16). Norms (mean over pairs) and "
             "projection shares <Delta component, Delta h1> / ||Delta h1||^2 (they sum to 1):\n")
    comp_cols = [c for c in dec.columns if c.startswith("norm_")]
    D = dec.groupby("task").mean(numeric_only=True)
    names = [c[5:] for c in comp_cols]
    L.append("| task | ||Delta h1|| | ||h1_B|| | " + " | ".join(f"{nm}: norm / share" for nm in names) + " | ||Delta c_2|| / ||h1_B|| |")
    L.append("|---|---|---|" + "---|" * len(names) + "---|")
    for task in TASKS:
        r = D.loc[task]
        cells = []
        for nm in names:
            v = r.get(f"norm_{nm}")
            cells.append("-" if pd.isna(v) else f"{v:.2f} / {r[f'proj_{nm}']:.2f}")
        rat = (dec[dec.task == task].norm_E2 / dec[dec.task == task].h1B_norm).mean()
        L.append(f"| {task} | {r.h1_diff_norm:.2f} | {r.h1B_norm:.2f} | " + " | ".join(cells) + f" | {rat:.2f} |")
    L.append("\n## 4. Route switches in later layers (patched row vs its unpatched input row)\n")
    L.append("| task | condition | mean switches at positions >= t | mean switches at positions < t |")
    L.append("|---|---|---|---|")
    S = h2.groupby(["task", "cond"])[["switches_later_pos_ge_t", "switches_later_pos_lt_t"]].mean()
    for task in TASKS:
        for c in ("expert_replace:E2", "expert_replace:co-routed (best)", "moe_layer", "emb_input"):
            r = S.loc[(task, c)]
            L.append(f"| {task} | {c} | {r.switches_later_pos_ge_t:.1f} | {r.switches_later_pos_lt_t:.2f} |")
    L.append("\nPositions before t receive identical inputs; their switches come from bf16 differences between the "
             "layer-0 batch of the base rows and that of the patched rows (different batch shapes), i.e. the same "
             "artefact as the engine's route_changes caveat (A11).\n")
    TAB.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
