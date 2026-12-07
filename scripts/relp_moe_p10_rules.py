#!/usr/bin/env python
"""Phase 10 A5 (p10-mech, CPU): one rule table, rule variant x model, on selection quality vs exhaustive patching.

Variants (moetrace/relp_moe_p8.RULES; one backward pass at endpoint B, discovery-pair means, an expert absent at both endpoints = 0):
  relp          the guide's rules: RMSNorm denominators, attention pattern and SiLU sigmoid frozen; half rule on SiLU(g) * u;
                routing weights frozen (= all relevance of w_e * E_e(x) to the expert output: "LRP-all" for the routing product)
  relp_nohalf   as relp without the half rule (product rule: full gradient to both factors of SiLU(g) * u)
  relp_nonorm / relp_noattn / relp_nogate   as relp with one rule off
  grad          plain gradient (attribution patching), routing frozen
  grad_rw       plain gradient incl. the routing weights (top-k set fixed)
  relp_rw       relp + gradient through the routing weights (product rule on w_e * E_e)
  relp_rw3      relp + the relevance of w * s * u split in three (uniform rule on the routing product)
  relp_soft*    relp_rw + straight-through soft top-k boundary (tau 0.5 / 1 / 2)
  path_*        8-step input-path versions where they exist (p8_path / p9_path8: relp, grad (= frozen-router path), grad_rw = IG over
                the inputs, relp_rw) - SVA simple / nounpp in Phase 8, all four tasks in Phase 9 for some models
Reference: exact single patches (patch_full, denoise, discovery means). Measures: Pearson over all expert-position units, top-20 /
top-50 overlap of the |value| lists, slope of exact on score (through 0) for the last 8 layers (calibration of late writers),
layer-0 ratio at the changed token (sum of the variant's scores over the experts at (0, t) / the exact whole-MoE patch there).
Held-out curves (validation + test, normalised; p9_addback / Phase-8 s21_addback): rescue (denoise), faithfulness (keep), completeness
(remove) at K = 5 / 20 / 50 for the rankings that have curves.
Step-4 cells (results/relp_p9/<model>/<task>/rules, role positions): relp, grad, grad_rw, relp_nohalf, relp_rw vs the step-4 exact grid.
Outputs: results/relp_p10/rules/{sva_rules,heldout,step4_rules}.parquet, results/tables/relp_moe_p10_rules.md,
results/figures/relp_moe_p10_rules.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p8_data as D  # noqa: E402  (pandas / numpy helpers only)

OUT = ROOT / "results/relp_p10/rules"
TAB = ROOT / "results/tables/relp_moe_p10_rules.md"
FIG = ROOT / "results/figures/relp_moe_p10_rules.png"
MODELS = ("qwen3", "mixtral", "mixtral22", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b")
DENSE = {"qwen3_4b", "mistral7b", "llama31_8b"}
LABEL = {"qwen3": "Qwen3-30B-A3B", "mixtral": "Mixtral-8x7B", "mixtral22": "Mixtral-8x22B", "olmoe": "OLMoE-1B-7B",
         "qwen3_4b": "Qwen3-4B (dense)", "mistral7b": "Mistral-7B (dense)", "llama31_8b": "Llama-3.1-8B (dense)"}
TASKS = ("simple", "nounpp", "rc", "within_rc")
STEP4 = ("l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e1_e2a", "e3_e2a", "e1_a2e", "e3_a2e", "e3p3_a2e")
KEY = ["layer", "pos", "expert"]


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def slope0(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else float("nan")


def topk_overlap(a, b, keys, K):
    ia = set(map(tuple, keys.loc[a.abs().sort_values(ascending=False).index[:K]].values))
    ib = set(map(tuple, keys.loc[b.abs().sort_values(ascending=False).index[:K]].values))
    return len(ia & ib) / K


def path_file(d):
    for sub in ("p9_path8", "p8_path"):
        f = d / sub / "scores_path.npz"
        if f.exists():
            return f
    return None


def sva_rules():
    recs = []
    for model in MODELS:
        for task in TASKS:
            d = D.task_dir(model, task)
            f = d / "p8_rules/scores_B.npz"
            if not f.exists() or not (d / "patch_full").exists():
                continue
            disc = [json.loads(x) for x in open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl")]
            n, T, t = len(disc), len(disc[0]["input_ids"]), disc[0]["changed_positions"][0]
            ex = D.exact_means(d).set_index(KEY)[["mean"]].rename(columns={"mean": "exact"})
            pu = D.exact_means(d, kind="position").set_index(["layer", "pos"])["mean"]
            sc = D.load_sparse(f)
            vs = [c for c in sc.columns if c not in KEY + ["row"]]
            mu = sc.groupby(KEY)[vs].sum() / n
            pf = path_file(d)
            if pf is not None:
                sp = D.load_sparse(pf)
                nr = min(int(sp.row.max()) + 1, n)
                pv = [c for c in sp.columns if c not in KEY + ["row"]]
                mp = (sp[sp.row < nr].groupby(KEY)[pv].sum() / nr).add_prefix("path_")
                mu = mu.join(mp, how="outer")
                vs += list(mp.columns)
            j = ex.join(mu, how="outer").fillna(0.0).reset_index()
            L = int(j.layer.max()) + 1
            keys = j[KEY]
            last8 = j[(j.layer >= L - 8) & (j.pos == T - 1)]
            l0 = j[(j.layer == 0) & (j.pos == t)]
            w0 = float(pu.get((0, t), np.nan))
            for v in vs:
                recs.append(dict(model=model, task=task, variant=v, dense=model in DENSE, units=len(j),
                                 pearson=pearson(j[v], j.exact), top20=topk_overlap(j.exact, j[v], keys, 20),
                                 top50=topk_overlap(j.exact, j[v], keys, 50), slope_last8=slope0(last8[v], last8.exact),
                                 pearson_last8=pearson(last8[v], last8.exact),
                                 l0_ratio=float(l0[v].sum() / w0) if np.isfinite(w0) and abs(w0) >= 1.0 else np.nan, l0_exact=w0))
            print(f"[rules] {model} {task}: {len(vs)} variants", flush=True)
    return pd.DataFrame(recs)


def heldout():
    rows = []
    for model in MODELS:
        for task in TASKS:
            f = ROOT / f"results/relp_sva_moe/{model}/paper/{task}/p9_addback/summary.json"
            if f.exists():
                for r in json.loads(f.read_text()):
                    if r.get("split") == "all" and r.get("unit", "expert_position") == "expert_position":
                        rows.append(dict(model=model, task=task, ranking=r["ranking"], budget=r["budget"],
                                         intervention=r["intervention"], value=r["normalized"], source="p9"))
    for p in (ROOT / "results/relp_sva_moe/p8/s21_addback.parquet", ROOT / "results/relp_sva_moe/p9_olmoe/s21_addback.parquet"):
        if p.exists():
            s = pd.read_parquet(p)
            s = s[(s.split == "all") & (s.unit == "expert_position") & (s.ranking == "rw")]
            for _, r in s.iterrows():
                rows.append(dict(model=r.model, task=r.task, ranking="soft_rw", budget=r.budget, intervention=r.intervention,
                                 value=r.normalized, source="p8"))
    H = pd.DataFrame(rows)
    H = H.groupby(["model", "task", "ranking", "budget", "intervention", "source"], as_index=False).value.mean()
    return H


def step4_rules():
    recs = []
    for model in ("qwen3", "mixtral", "olmoe", "qwen3_4b", "mistral7b"):
        for task in STEP4:
            d = ROOT / f"results/relp_p9/{model}/{task}"
            f = d / "rules/scores_B.npz"
            if not f.exists() or not (d / "patch/patch.parquet").exists():
                continue
            z = np.load(f)
            variants = [str(v) for v in z["variants"]]
            p = pd.read_parquet(d / "patch/patch.parquet", columns=["row", "direction", "kind", "layer", "role", "expert",
                                                                     "effect"])
            p = p[(p.direction == "denoise") & (p.kind == "expert") & (p.role >= 0)]
            n_rows = z[f"v_{variants[0]}_role"].shape[0]
            npatch = int(p.row.nunique())
            ex = p.groupby(["layer", "role", "expert"]).effect.sum() / npatch
            j = ex.rename("exact").reset_index()
            for v in variants:
                a = z[f"v_{v}_role"][:npatch].astype(np.float64).mean(0)   # [L, 2, E]
                j[v] = a[j.layer.values, j.role.values, j.expert.values]
            keys = j[["layer", "role", "expert"]]
            L = a.shape[0]
            l0 = j[(j.layer == 0) & (j.role == 0)]
            last8 = j[(j.layer >= L - 8) & (j.role == 1)]
            for v in variants:
                recs.append(dict(model=model, task=task, variant=v, dense=model in DENSE, pairs=npatch, rows_scored=n_rows,
                                 pearson=pearson(j[v], j.exact), top20=topk_overlap(j.exact, j[v], keys, 20),
                                 l0_score_over_exact=float(l0[v].sum() / l0.exact.sum()) if abs(l0.exact.sum()) > 1e-6 else np.nan,
                                 slope_last8=slope0(last8[v], last8.exact)))
    return pd.DataFrame(recs)


def fmt(v, nd=2):
    if isinstance(v, (float, np.floating)):
        return "-" if not np.isfinite(v) else f"{v:.{nd}f}"
    return str(v)


def md(df, nd=2):
    cols = list(df.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(L) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = sva_rules()
    R.to_parquet(OUT / "sva_rules.parquet", index=False)
    H = heldout()
    H.to_parquet(OUT / "heldout.parquet", index=False)
    S4 = step4_rules()
    S4.to_parquet(OUT / "step4_rules.parquet", index=False)

    core = ["relp", "relp_nohalf", "grad", "relp_nogate", "relp_nonorm", "relp_noattn", "grad_rw", "relp_rw", "relp_rw3",
            "relp_soft1", "path_relp", "path_relp_rw", "path_grad", "path_grad_rw"]
    M = R[R.variant.isin(core)].groupby(["model", "variant"])[["pearson", "top20", "top50", "slope_last8", "l0_ratio"]].mean()
    M = M.reset_index()
    M["model"] = pd.Categorical(M.model, MODELS)
    M["variant"] = pd.Categorical(M.variant, core)
    M = M.sort_values(["model", "variant"])

    # wide tables: one measure, variant x model
    def wide(col):
        w = M.pivot_table(index="variant", columns="model", values=col, observed=True)
        w = w[[m for m in MODELS if m in w.columns]]
        w.columns = [LABEL[c] for c in w.columns]
        return w.reset_index()

    # held-out: K = 5 / 20 / 50 for the rankings with curves
    hk = H[H.budget.isin([5, 20, 50]) & H.ranking.isin(["relp_B", "grad", "soft_rw", "path_relp", "path_relp_rw", "path_grad",
                                                       "ig_inputs"])]
    HW = hk.groupby(["model", "ranking", "intervention", "budget"]).value.mean().reset_index()

    def hwide(inter, K):
        w = HW[(HW.intervention == inter) & (HW.budget == K)].pivot_table(index="ranking", columns="model", values="value")
        w = w[[m for m in MODELS if m in w.columns]]
        w.columns = [LABEL[c] for c in w.columns]
        order = ["relp_B", "grad", "soft_rw", "path_relp", "path_relp_rw", "path_grad", "ig_inputs"]
        return w.reindex([o for o in order if o in w.index]).reset_index()

    # half-rule summary: relp vs relp_nohalf vs grad, MoE vs dense
    hr = R[R.variant.isin(["relp", "relp_nohalf", "grad"])].copy()
    hr["kind"] = np.where(hr.dense, "dense", "MoE")
    HR = hr.groupby(["kind", "variant"])[["pearson", "top20", "top50", "slope_last8", "l0_ratio"]].mean().reset_index()
    # routing-product summary (MoE only)
    rp = R[(~R.dense) & R.variant.isin(["relp", "relp_rw", "relp_rw3", "relp_soft1", "grad", "grad_rw", "path_relp",
                                         "path_relp_rw", "path_grad", "path_grad_rw"])]
    RP = rp.groupby(["variant"])[["pearson", "top20", "top50", "slope_last8", "l0_ratio"]].mean().reset_index()
    # step-4 summary
    S4M = S4.groupby(["model", "variant"])[["pearson", "top20", "l0_score_over_exact", "slope_last8"]].mean().reset_index()

    # figure: top-20 overlap and last-8 slope per variant, MoE vs dense
    vplot = ["relp", "relp_nohalf", "grad", "relp_nogate", "relp_rw", "relp_rw3", "grad_rw"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    for ax, meas, title in zip(axes, ["top20", "slope_last8", "l0_ratio"],
                               ["top-20 overlap with exact", "slope exact on score, last 8 layers (1 = calibrated)",
                                "layer-0 changed-token score / exact (log)"]):
        for i, m in enumerate(MODELS):
            g = M[(M.model == m)].set_index("variant").reindex(vplot)
            y = g[meas].values.astype(float)
            if meas == "l0_ratio":
                y = np.abs(y)
            ax.plot(range(len(vplot)), y, marker="o" if m in DENSE else "s", ls="--" if m in DENSE else "-",
                    color=cols[i], label=LABEL[m])
        ax.set_xticks(range(len(vplot)), vplot, rotation=40, fontsize=8)
        ax.set_title(title, fontsize=9)
        if meas == "l0_ratio":
            ax.set_yscale("log")
        if meas == "slope_last8":
            ax.axhline(1, color="0.6", lw=0.8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Backward-rule variants vs exhaustive patching (SVA, discovery means; dashed = dense models)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG, dpi=130)

    L = ["# A5: backward rules vs exhaustive patching, every model\n",
         "Generated by `scripts/relp_moe_p10_rules.py` (CPU) from `p8_rules` (endpoint B), `p8_path` / `p9_path8` and `patch_full` "
         "(SVA, discovery means, 4 tasks averaged), held-out curves from `p9_addback` / Phase-8 `s21_addback`, step-4 cells from "
         "`results/relp_p9/<model>/<task>/rules`. Variant definitions in the script header; `relp_rw` etc. are identical to `relp` in "
         "dense models (no router). top20 / top50 = overlap of the |value| lists with exact; slope_last8 = slope of exact on score "
         "through 0, final-position units of the last 8 layers (> 1 = the variant underestimates); l0_ratio = layer-0 score at the "
         "changed token / exact whole-MoE (MLP) patch there, only where that patch moves at least 1 logit (OLMoE never does: 0.03-0.13).\n"]
    for col, title in (("top20", "Top-20 overlap with exact"), ("top50", "Top-50 overlap with exact"),
                       ("pearson", "Pearson over all expert-position units"),
                       ("slope_last8", "Calibration of late writers: slope of exact on score, last 8 layers"),
                       ("l0_ratio", "Layer 0 at the changed token: score / exact whole-layer patch")):
        L.append(f"## {title}\n")
        L.append(md(wide(col), 3 if col != "l0_ratio" else 3))
    L.append("## Half rule (SiLU gate x up inside an expert / MLP): MoE vs dense, means over models and tasks\n")
    L.append(md(HR, 3))
    L.append("## Routing-weight x expert-output product (MoE models only), means over models and tasks\n")
    L.append("relp / path_relp = routing weights frozen (all relevance to the expert output, LRP-all); relp_rw / path_relp_rw = "
             "product rule (gradient also through the weights); relp_rw3 = uniform split of w * s * u (a 'half rule' extended to "
             "the routing product); relp_soft1 = relp_rw + soft top-k boundary.\n")
    L.append(md(RP, 3))
    for inter, name in (("denoise", "rescue"), ("keep", "faithfulness (keep, mean baseline)"),
                        ("remove", "completeness (remove; lower = better)")):
        for K in (5, 20):
            L.append(f"## Held-out {name}, K = {K} (validation + test, 4 tasks)\n")
            L.append(md(hwide(inter, K), 3))
    L.append("## Step-4 cells (role positions; mean over each model's tasks)\n")
    L.append(md(S4M, 3))
    L.append("## Per task (SVA)\n")
    L.append(md(R[R.variant.isin(core)].sort_values(["model", "task", "variant"]), 3))
    TAB.write_text("\n".join(L))
    print("\n".join(L)[:9000])


if __name__ == "__main__":
    main()
