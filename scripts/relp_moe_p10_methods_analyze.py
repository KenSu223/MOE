#!/usr/bin/env python3
"""Phase 10, agent p10-methods: CPU analysis (.venv-analysis) of X2 (IG over the activations), X6 (neuron-level method
comparison) and X10 (cheap repair of RelP: few-step input interpolation and single-pass counterfactual product rules).

  igact    completeness and endpoint conventions of p10_igact*; step convergence (5 vs 10 steps on the same pairs); layer-0
           early-site recovery; held-out expert-position add-back (p10_addback) at K = 5 / 20 / 50 under the four tests
           -> results/relp_p10/igact/*.parquet, results/tables/relp_moe_p10_igact.md, results/figures/relp_moe_p10_igact_*.png
  neurons  held-out neuron add-back (SVA: p10_naddback/summary.json; other tasks: p10_naddback/interventions.parquet) per
           ranking; neurons needed for 50 / 80 % rescue -> results/relp_p10/neurons/, relp_moe_p10_neurons.md, figure
  repair   held-out rescue / disruption / keep / remove of the repair rankings (SVA: p10_repair/summary.json; other tasks:
           p10_repair/interventions.parquet + kr/summary.parquet), layer-0 / subject-site recovery and cost
           -> results/relp_p10/repair/, relp_moe_p10_repair.md, figure
Normalisation everywhere: ratio of means (relp_sva.summarize): rescue (denoise) = (m - F_B) / (F_A - F_B); disruption (noise) =
(F_A - m) / (F_A - F_B); keep / remove = (m - m_empty) / (F_A - m_empty) (faithfulness / remaining after removal: lower = more
complete). Signed rankings (helpful units first) unless stated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p10_methods_common as C  # noqa: E402

MODELS = ["qwen3", "mixtral", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b"]
KIND_NAME = {"denoise": "rescue", "noise": "disruption", "keep": "faithfulness (keep)", "remove": "remaining after removal"}
TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"


def sva_summary(path: Path) -> pd.DataFrame:
    s = pd.DataFrame(json.loads(path.read_text()))
    s = s[s.split == "all"]
    rnd = s[s.ranking == "random"].groupby(["budget", "intervention"]).normalized.mean().reset_index().assign(ranking="random", seed=0)
    return pd.concat([s[s.ranking != "random"], rnd], ignore_index=True)[["ranking", "budget", "intervention", "normalized"]]


def ratio_from_records(df: pd.DataFrame) -> pd.DataFrame:
    """noise / denoise records (run3 style) -> normalized per (ranking, budget, intervention); random averaged over seeds."""
    g = df.groupby(["ranking", "seed", "budget", "intervention"])[["margin", "margin_A", "margin_B"]].mean().reset_index()
    den = g.margin_A - g.margin_B
    g["normalized"] = np.where(g.intervention == "denoise", (g.margin - g.margin_B) / den, (g.margin_A - g.margin) / den)
    return g.groupby(["ranking", "budget", "intervention"]).normalized.mean().reset_index()


def at_k(df, rk, K, kind):
    x = df[(df.ranking == rk) & (df.budget == K) & (df.intervention == kind)].normalized
    return float(x.iloc[0]) if len(x) else np.nan


def fmt(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"


def layer0_exact(p7: Path, pos: int) -> float:
    import glob
    import pyarrow.dataset as ds
    f = (ds.field("split") == "discovery") & (ds.field("direction") == "denoise") & (ds.field("kind") == "position") & (ds.field("layer") <= 2)
    d = ds.dataset(sorted(glob.glob(str(p7 / "patch_full/part_*.parquet")))).to_table(columns=["row", "layer", "pos", "effect"], filter=f).to_pandas()
    d = d[d.pos == pos]
    return d.groupby("layer").effect.mean()


# ======================================================================================================================
def cmd_igact(a):
    rows_c, rows_s, rows_e, rows_a = [], [], [], []
    for model in MODELS + ["mixtral22"]:
        for task in C.TASKS:
            p7 = C.task_dir(model, task)
            if not p7.exists():
                continue
            pos = json.loads(open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl").readline())["changed_positions"][0]
            ex0 = None
            for sub in ("p10_igact10", "p10_igact5", "p10_igact_l02", "p9_igact"):
                f = p7 / sub / "run_meta.json"
                if not f.exists():
                    continue
                meta = json.loads(f.read_text())
                if meta.get("status") != "complete":
                    continue
                comp = meta.get("completeness") or {k_: {"pearson": v_} for k_, v_ in (meta.get("completeness_r") or {}).items()}
                for k_, v_ in comp.items():
                    rows_c.append(dict(model=model, task=task, run=sub, steps=meta.get("steps"), pairs=meta.get("rows"), column=k_,
                                       completeness_r=v_.get("pearson"), sum_ratio=v_.get("sum_ratio"), seconds=meta.get("seconds")))
                # early site: layer-0 sum at the changed position / exact whole layer-0 patch (same pairs: mean over pairs)
                sp = C.load_sparse(p7 / sub / "scores_igact.npz")
                nr = int(sp.row.max()) + 1
                if ex0 is None:
                    ex0 = layer0_exact(p7, pos)
                for col in [c for c in sp.columns if c not in ("row", "layer", "pos", "expert")]:
                    for l in (0, 1, 2):
                        s_ = sp[(sp.layer == l) & (sp.pos == pos)][col].sum() / nr
                        rows_e.append(dict(model=model, task=task, run=sub, column=col, layer=l, score=s_, exact=float(ex0.get(l, np.nan))))
            # step convergence / endpoint conventions on the common pairs
            f10, f9 = p7 / "p10_igact10/scores_igact.npz", p7 / "p9_igact/scores_igact.npz"
            if f10.exists() and f9.exists():
                a10, a9 = C.load_sparse(f10), C.load_sparse(f9)
                n = min(int(a10.row.max()), int(a9.row.max())) + 1
                key = ["layer", "pos", "expert"]
                m10 = a10[a10.row < n].groupby(key)[["grad_rw_B", "grad_rw_A", "relp_B"]].sum() / n
                m9 = a9[a9.row < n].groupby(key)[["grad_rw", "relp"]].sum() / n
                j = m10.join(m9, how="outer").fillna(0)
                steps9 = json.loads((p7 / "p9_igact/run_meta.json").read_text()).get("steps")

                def top(x, k=20):
                    return set(x.abs().sort_values(ascending=False).index[:k])
                rows_s.append(dict(model=model, task=task, pairs=n, steps_p9=steps9,
                                   r_igact=float(np.corrcoef(j.grad_rw_B, j.grad_rw)[0, 1]),
                                   top20_igact=len(top(j.grad_rw_B) & top(j.grad_rw)) / 20,
                                   r_hybrid=float(np.corrcoef(j.relp_B, j.relp)[0, 1]),
                                   top20_hybrid=len(top(j.relp_B) & top(j.relp)) / 20,
                                   r_endB_endA=float(np.corrcoef(j.grad_rw_B, j.grad_rw_A)[0, 1]),
                                   top20_endB_endA=len(top(j.grad_rw_B) & top(j.grad_rw_A)) / 20))
            fss = [p7 / x / "summary.json" for x in ("p10_addback", "p10_addback_signed") if (p7 / x / "summary.json").exists()]
            if fss:
                s = pd.concat([sva_summary(x) for x in fss]).drop_duplicates(["ranking", "budget", "intervention"])
                for rk in s.ranking.unique():
                    for K in (5, 20, 50):
                        rows_a.append(dict(model=model, task=task, ranking=rk, K=K,
                                           **{KIND_NAME[k_]: at_k(s, rk, K, k_) for k_ in KIND_NAME}))
    out = ROOT / "results/relp_p10/igact"
    out.mkdir(parents=True, exist_ok=True)
    Cc, Ss, Ee, Aa = (pd.DataFrame(x) for x in (rows_c, rows_s, rows_e, rows_a))
    for nm, df in (("completeness", Cc), ("steps", Ss), ("early", Ee), ("addback", Aa)):
        df.to_parquet(out / f"{nm}.parquet", index=False)
    L = ["# X2: IG over the activations, full coverage (Marks et al.; and the authors' hybrid RelP + activation interpolation)\n",
         "Generated by `scripts/relp_moe_p10_methods_analyze.py igact`. Runs: `p10_igact10` (10 steps; Qwen3 / Mixtral-8x7B 60 pairs, "
         "OLMoE and the dense models 100 pairs), `p10_igact5` (5 steps, rc / within_rc, 60 pairs), Phase 9's `p9_igact` (5 steps "
         "Qwen3 / Mixtral simple / nounpp; 10 steps OLMoE). Columns: grad_rw = IG over the activations (true gradient), relp = RelP "
         "rules on the same interpolation (the authors' hybrid); _B = alpha from the corrupted run B (ours), _A = alpha from the clean "
         "run A (the authors' convention).\n"]
    if len(Cc):
        L.append("## 1. Completeness: summed scores of a layer vs the exact whole-layer patch (Pearson over pair x layer; mean over tasks)\n")
        L.append("| model | run | steps | IG act. (from B) | IG act. (from A) | hybrid (from B) | hybrid (from A) | sum ratio IG act. B / A |")
        L.append("|---|---|---|---|---|---|---|---|")
        for (m_, r_), g in Cc.groupby(["model", "run"], sort=False):
            gv = lambda c: g[g.column.isin([c, c.replace("_B", "")])]
            L.append(f"| {C.LABEL.get(m_, m_)} | {r_} | {g.steps.iloc[0]} | {fmt(gv('grad_rw_B').completeness_r.mean())} | "
                     f"{fmt(g[g.column == 'grad_rw_A'].completeness_r.mean())} | {fmt(gv('relp_B').completeness_r.mean())} | "
                     f"{fmt(g[g.column == 'relp_A'].completeness_r.mean())} | {fmt(g[g.column == 'grad_rw_B'].sum_ratio.mean())} / "
                     f"{fmt(g[g.column == 'grad_rw_A'].sum_ratio.mean())} |")
    if len(Ss):
        L.append("\n## 2. Step convergence and endpoint convention (unit scores averaged over the common pairs)\n")
        L.append("| model | task | pairs | Phase-9 steps | r(IG act. 10 steps, Phase 9) | top-20 overlap | r(hybrid) | top-20 | r(from B, from A) | top-20 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in Ss.itertuples():
            L.append(f"| {C.LABEL.get(r.model, r.model)} | {r.task} | {r.pairs} | {r.steps_p9} | {r.r_igact:.3f} | {r.top20_igact:.2f} | "
                     f"{r.r_hybrid:.3f} | {r.top20_hybrid:.2f} | {r.r_endB_endA:.3f} | {r.top20_endB_endA:.2f} |")
    if len(Ee):
        L.append("\n## 3. Early site: summed scores at the changed token / exact whole-layer patch, layer 0 (mean over tasks)\n")
        L.append("| model | run | column | layer 0 | layer 1 | layer 2 |")
        L.append("|---|---|---|---|---|---|")
        for (m_, r_, c_), g in Ee.groupby(["model", "run", "column"], sort=False):
            vals = []
            for l in (0, 1, 2):
                h = g[g.layer == l]
                vals.append(fmt((h.score / h.exact).mean()) if l == 0 else fmt(h.score.mean()) + " logits")
            L.append(f"| {C.LABEL.get(m_, m_)} | {r_} | {c_} | {vals[0]} | {vals[1]} | {vals[2]} |")
    if len(Aa):
        L.append("\n## 4. Held-out expert-position add-back (validation + test; mean over the four SVA tasks)\n")
        show = ["relp_signed", "ig_signed", "exact_signed", "grad_signed", "path_relp_signed", "path_grad_signed", "ig_inputs_std_signed",
                "ig_act_signed", "igact_relp_signed", "igact10_signed", "igact10A_signed", "hybrid10_signed", "igact5_signed",
                "hybrid5_signed", "random"]
        for K in (5, 20, 50):
            L.append(f"\n**K = {K}** (rescue / disruption / keep / remaining after removal)\n")
            L.append("| model | " + " | ".join(show) + " |")
            L.append("|---|" + "---|" * len(show))
            for m_, g in Aa[Aa.K == K].groupby("model", sort=False):
                cells = []
                for rk in show:
                    h = g[g.ranking == rk]
                    cells.append("-" if h.empty else " / ".join(fmt(h[KIND_NAME[k_]].mean()) for k_ in ("denoise", "noise", "keep", "remove")))
                L.append(f"| {C.LABEL.get(m_, m_)} | " + " | ".join(cells) + " |")
    (TAB / "relp_moe_p10_igact.md").write_text("\n".join(L) + "\n")
    print("wrote", TAB / "relp_moe_p10_igact.md")
    if len(Aa):
        curves_figure(MODELS, lambda m_, t_: C.task_dir(m_, t_) / "p10_addback/summary.json",
                      ["relp_signed", "ig_signed", "igact10_signed", "igact10A_signed", "hybrid10_signed", "random"],
                      FIG / "relp_moe_p10_igact_curves.png", "expert-positions K")


def curves_figure(models, path_of, ranks, fname, xlabel, tasks=C.TASKS, loader=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = ("denoise", "keep", "remove")
    have = [m_ for m_ in models if any(path_of(m_, t_).exists() for t_ in tasks)]
    if not have:
        return
    fig, axes = plt.subplots(len(kinds), len(have), figsize=(3.0 * len(have), 2.6 * len(kinds)), squeeze=False)
    for c, m_ in enumerate(have):
        frames = []
        for t_ in tasks:
            f = path_of(m_, t_)
            if f.exists():
                frames.append((loader or sva_summary)(f).assign(task=t_))
        if not frames:
            continue
        s = pd.concat(frames).groupby(["ranking", "budget", "intervention"]).normalized.mean().reset_index()
        for r, k_ in enumerate(kinds):
            ax = axes[r, c]
            for rk in ranks:
                h = s[(s.ranking == rk) & (s.intervention == k_)].sort_values("budget")
                if len(h):
                    ax.plot(h.budget, h.normalized, marker="o", ms=2, lw=1, label=rk, ls="--" if rk == "random" else "-")
            ax.set_xscale("log")
            ax.set_title(f"{C.LABEL.get(m_, m_)}: {KIND_NAME[k_]}", fontsize=7)
            ax.tick_params(labelsize=6)
            if r == len(kinds) - 1:
                ax.set_xlabel(xlabel, fontsize=7)
    axes[0, -1].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)
    print("wrote", fname)


# ======================================================================================================================
def cmd_neurons(a):
    rows = []
    for model in MODELS:
        for task in list(C.TASKS) + ["counterfact", "l_bind"]:
            if task in C.TASKS:
                f = C.task_dir(model, task) / "p10_naddback/summary.json"
                if not f.exists():
                    continue
                s = sva_summary(f)
            else:
                base = ROOT / ("results/relp_p8" if task == "counterfact" else "results/relp_p9") / model / task
                f = base / "p10_naddback/interventions.parquet"
                if not f.exists():
                    continue
                s = ratio_from_records(pd.read_parquet(f))
            for rk in s.ranking.unique():
                for K in sorted(s.budget.unique()):
                    rows.append(dict(model=model, task=task, ranking=rk, K=int(K),
                                     **{KIND_NAME[k_]: at_k(s, rk, K, k_) for k_ in KIND_NAME}))
    D = pd.DataFrame(rows)
    out = ROOT / "results/relp_p10/neurons"
    out.mkdir(parents=True, exist_ok=True)
    D.to_parquet(out / "naddback.parquet", index=False)
    if D.empty:
        print("no neuron add-back yet")
        return
    show = ["relp", "relp_B_signed", "grad_B_signed", "ig_std_signed", "ig_path_signed", "relp_path_signed", "igact_signed",
            "igact_A_signed", "hybrid_signed", "random"]
    lab = {"relp": "RelP (|value|, protocol)", "relp_B_signed": "RelP", "grad_B_signed": "plain gradient", "ig_std_signed": "IG inputs (EAP-IG)",
           "ig_path_signed": "IG inputs, path-integral", "relp_path_signed": "RelP + input interp.", "igact_signed": "IG activations",
           "igact_A_signed": "IG activations (from A)", "hybrid_signed": "RelP + activation interp. (hybrid)", "random": "random"}
    L = ["# X6: neuron-level method comparison (held-out; validation + test)\n",
         "Generated by `scripts/relp_moe_p10_methods_analyze.py neurons`. Neuron scores: RelP and the plain gradient at endpoint B; IG "
         "over the inputs in both forms and RelP + input interpolation (8 steps, all discovery pairs); IG over the activations and "
         "the hybrid from `p10_igact10` (10 steps; 60 pairs for Qwen3 / Mixtral, 100 otherwise). SVA: all four tests with the "
         "protocol's routed mean baseline; CounterFact / l_bind: rescue / disruption at the two role positions.\n"]

    def need(g, rk, frac):
        h = g[g.ranking == rk].groupby("K").rescue.mean().sort_index()
        ok = h[h >= frac]
        return int(ok.index[0]) if len(ok) else None
    for task_group, tasks in (("SVA (mean of 4 tasks)", list(C.TASKS)), ("CounterFact", ["counterfact"]), ("l_bind", ["l_bind"])):
        sub = D[D.task.isin(tasks)]
        if sub.empty:
            continue
        L.append(f"\n## {task_group}\n")
        for K in (50, 200, 1000):
            L.append(f"\n**K = {K} neurons** (rescue / disruption / keep / remaining after removal)\n")
            L.append("| model | " + " | ".join(lab[x] for x in show) + " |")
            L.append("|---|" + "---|" * len(show))
            for m_, g in sub[sub.K == K].groupby("model", sort=False):
                cells = []
                for rk in show:
                    h = g[g.ranking == rk]
                    cells.append("-" if h.empty else " / ".join(fmt(h[KIND_NAME[k_]].mean()) for k_ in ("denoise", "noise", "keep", "remove")))
                L.append(f"| {C.LABEL.get(m_, m_)} | " + " | ".join(cells) + " |")
        L.append("\n**Neurons needed for 50 % / 80 % rescue** (smallest budget reaching it; mean curve over the tasks)\n")
        L.append("| model | " + " | ".join(lab[x] for x in show[:-1]) + " |")
        L.append("|---|" + "---|" * (len(show) - 1))
        for m_, g in sub.groupby("model", sort=False):
            L.append(f"| {C.LABEL.get(m_, m_)} | " + " | ".join(f"{need(g, rk, .5) or '-'} / {need(g, rk, .8) or '-'}" for rk in show[:-1]) + " |")
    (TAB / "relp_moe_p10_neurons.md").write_text("\n".join(L) + "\n")
    print("wrote", TAB / "relp_moe_p10_neurons.md")
    curves_figure(MODELS, lambda m_, t_: C.task_dir(m_, t_) / "p10_naddback/summary.json",
                  ["relp_B_signed", "grad_B_signed", "ig_std_signed", "relp_path_signed", "igact_signed", "hybrid_signed", "random"],
                  FIG / "relp_moe_p10_neurons_curves.png", "neurons K")


# ======================================================================================================================
REPAIR_SHOW = ["relp_signed", "relp1T_signed", "relp2T_signed", "relp4T_signed", "relp8_signed", "relp2B_signed", "relp2A_signed",
               "relpstd4T_signed", "ig2T_signed", "ig4T_signed", "ig_signed", "cf_signed", "cfrw_signed", "gatedet_signed",
               "lxt_signed", "nohalf_signed", "exact_signed", "random"]
RUN3_ALIAS = {"relp_signed": "relpA_signed", "relp_B_signed": "relp_signed", "relp_path1_T_signed": "relp1T_signed", "relp_path2_T_signed": "relp2T_signed",
              "relp_path4_T_signed": "relp4T_signed", "relp8_signed": "relp8_signed", "relp_path2_B_signed": "relp2B_signed",
              "relp_path2_A_signed": "relp2A_signed", "relp_std4_T_signed": "relpstd4T_signed", "grad_rw_path2_T_signed": "ig2T_signed",
              "grad_rw_path4_T_signed": "ig4T_signed", "ig8_signed": "ig_signed", "relp_cf_signed": "cf_signed",
              "relp_cf_rw_signed": "cfrw_signed", "relp_gatedet_signed": "gatedet_signed", "relp_lxt_signed": "lxt_signed",
              "relp_nohalf_signed": "nohalf_signed", "exact_signed": "exact_signed", "random": "random"}


def rank_agreement(p7: Path, cols_by_file: dict) -> list:
    """X10 rank agreement on the discovery pairs (SVA): unit means (layer, position, expert) of each repair column vs the exact
    single patches (patch_full, denoise), IG over the inputs, path-integral form (= conductance, 8 steps) and EAP-IG (standard
    form, 8 steps). Pearson and Spearman over the union of units, overlap of the signed top 20, and the share of the signed top 20
    at layers 0-2 (the early site). Returns one dict per (column, reference)."""
    import glob
    import pyarrow.dataset as ds
    key = ["layer", "pos", "expert"]
    refs = {}
    if (p7 / "patch_full").exists():
        flt = (ds.field("split") == "discovery") & (ds.field("direction") == "denoise") & (ds.field("kind") == "expert")
        d = ds.dataset(sorted(glob.glob(str(p7 / "patch_full/part_*.parquet")))).to_table(
            columns=["row", "layer", "pos", "expert", "effect"], filter=flt).to_pandas()
        refs["exact"] = d.groupby(key).effect.sum() / d.row.nunique()
    pdir = p7 / "p9_path8" if (p7 / "p9_path8").exists() else p7 / "p8_path"
    for name, fn in (("conductance", "scores_path.npz"), ("eapig", "scores_path_std.npz")):
        if (pdir / fn).exists():
            s = C.load_sparse(pdir / fn)
            refs[name] = s.groupby(key).grad_rw.sum() / (int(s.row.max()) + 1)
    out = []
    for fpath, cols in cols_by_file.items():
        if not fpath.exists():
            continue
        s = C.load_sparse(fpath)
        cols = [c_ for c_ in cols if c_ in s.columns]
        m = s.groupby(key)[cols].sum() / (int(s.row.max()) + 1)
        for rname, ref in refs.items():
            j = m.join(ref.rename("_ref"), how="outer").fillna(0.0)
            top_ref = set(j["_ref"].sort_values(ascending=False).index[:20])
            for c_ in cols:
                top_c = j[c_].sort_values(ascending=False).index[:20]
                out.append(dict(column=c_, reference=rname, pearson=float(np.corrcoef(j[c_], j["_ref"])[0, 1]),
                                spearman=float(j[c_].rank().corr(j["_ref"].rank())), top20=len(set(top_c) & top_ref) / 20,
                                early20=float(np.mean([ix[0] <= 2 for ix in top_c])),
                                early20_ref=float(np.mean([ix[0] <= 2 for ix in top_ref]))))
    return out


def cmd_repair(a):
    rows, early, agree = [], [], []
    for model in MODELS:
        for task in list(C.TASKS) + ["counterfact", "l_ioi", "l_bind", "e3_e2a"]:
            if task in C.TASKS:
                p7 = C.task_dir(model, task)
                f = p7 / "p10_repair/summary.json"
                if not f.exists():
                    continue
                s = sva_summary(f)
                pos = json.loads(open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl").readline())["changed_positions"][0]
                ex0 = layer0_exact(p7, pos)
                for sub_, fn, cols in (("p10_cfrules", "scores_B.npz", ["relp", "relp_nohalf", "relp_cf", "relp_cf_rw", "relp_gatedet", "relp_lxt"]),
                                       ("p10_path", "scores_path.npz", ["relp_path1_T", "relp_path2_T", "relp_path4_T", "grad_rw_path2_T",
                                                                        "grad_rw_path4_T", "relp_std4_T", "grad_rw_std4_T"])):
                    if not (p7 / sub_ / fn).exists():
                        continue
                    sp = C.load_sparse(p7 / sub_ / fn)
                    nr = int(sp.row.max()) + 1
                    for c_ in cols:
                        if c_ in sp.columns:
                            early.append(dict(model=model, task=task, column=c_, layer0=sp[(sp.layer == 0) & (sp.pos == pos)][c_].sum() / nr,
                                              exact0=float(ex0.get(0, np.nan))))
                for r_ in rank_agreement(p7, {p7 / "p10_cfrules/scores_B.npz": ["relp", "relp_nohalf", "relp_cf", "relp_cf_rw", "relp_gatedet",
                                                                                 "relp_lxt"],
                                              p7 / "p10_path/scores_path.npz": ["relp_path1_T", "relp_path2_T", "relp_path4_T", "relp_path2_B",
                                                                                "relp_path2_A", "relp_std4_T", "grad_rw_path2_T",
                                                                                "grad_rw_path4_T", "grad_rw_std4_T"]}):
                    agree.append(dict(model=model, task=task, **r_))
            else:
                base = ROOT / ("results/relp_p8" if task == "counterfact" else "results/relp_p9") / model / task
                f = base / "p10_repair/interventions.parquet"
                if not f.exists():
                    continue
                s = ratio_from_records(pd.read_parquet(f))
                fk = base / "p10_repair/kr/summary.parquet"
                if fk.exists():
                    k = pd.read_parquet(fk)
                    k = k[(k.split == "all") & (k.baseline == "cal_clean")]
                    k = k.groupby(["ranking", "budget", "intervention"]).normalized.mean().reset_index()
                    s = pd.concat([s, k], ignore_index=True)
                s["ranking"] = s.ranking.map(lambda x: RUN3_ALIAS.get(x, x))
            for rk in s.ranking.unique():
                for K in (5, 20, 50):
                    rows.append(dict(model=model, task=task, ranking=rk, K=K, **{KIND_NAME[k_]: at_k(s, rk, K, k_) for k_ in KIND_NAME}))
    D, Ee, Ag = pd.DataFrame(rows), pd.DataFrame(early), pd.DataFrame(agree)
    out = ROOT / "results/relp_p10/repair"
    out.mkdir(parents=True, exist_ok=True)
    D.to_parquet(out / "addback.parquet", index=False)
    Ee.to_parquet(out / "early.parquet", index=False)
    Ag.to_parquet(out / "rank_agreement.parquet", index=False)
    if D.empty:
        print("no repair add-back yet")
        return
    lab = {"relp_signed": "RelP", "relp1T_signed": "RelP, mean of the 2 endpoints", "relp2T_signed": "RelP + interp. 2 steps",
           "relp4T_signed": "4 steps", "relp8_signed": "8 steps", "relp2B_signed": "2 steps from B", "relp2A_signed": "2 steps from A",
           "relpstd4T_signed": "4 steps, standard form", "ig2T_signed": "IG inputs 2 steps", "ig4T_signed": "IG inputs 4 steps",
           "ig_signed": "IG inputs 8 steps", "cf_signed": "RelP-cf", "cfrw_signed": "RelP-cf + routing weight", "gatedet_signed": "gate detached",
           "lxt_signed": "LXT router split", "nohalf_signed": "no half rule", "exact_signed": "exact single patches", "random": "random"}
    L = ["# X10: cheap repair of RelP's early-site miss (held-out; validation + test)\n",
         "Generated by `scripts/relp_moe_p10_methods_analyze.py repair`. Rankings (signed): RelP; RelP + input interpolation with 1 "
         "(mean of the two endpoints), 2, 4 steps (one 4-step forward; path-integral form, trapezoid unless 'from B' / 'from A'), Phase 9's "
         "8-step RelP path; IG over the inputs with 2 / 4 / 8 steps; single-pass product rules (moetrace.relp_moe_p10_methods.CF_RULES). "
         "Cells: rescue / disruption / keep / remaining after removal (SVA: the protocol's routed mean; other tasks: calibration clean mean "
         "by position class).\n"]
    for tg, tasks in (("SVA (mean of 4 tasks)", list(C.TASKS)), ("CounterFact", ["counterfact"]), ("l_ioi", ["l_ioi"]),
                      ("l_bind", ["l_bind"]), ("e3_e2a", ["e3_e2a"])):
        sub = D[D.task.isin(tasks)]
        if sub.empty:
            continue
        L.append(f"\n## {tg}\n")
        for K in (5, 20, 50):
            L.append(f"\n**K = {K}**\n")
            L.append("| ranking | " + " | ".join(C.LABEL.get(m_, m_) for m_ in sub.model.unique()) + " |")
            L.append("|---|" + "---|" * sub.model.nunique())
            for rk in REPAIR_SHOW:
                cells = []
                for m_ in sub.model.unique():
                    h = sub[(sub.model == m_) & (sub.K == K) & (sub.ranking == rk)]
                    cells.append("-" if h.empty else " / ".join(fmt(h[KIND_NAME[k_]].mean()) for k_ in ("denoise", "noise", "keep", "remove")))
                L.append(f"| {lab.get(rk, rk)} | " + " | ".join(cells) + " |")
    if len(Ag):
        L.append("\n## Rank agreement on the discovery pairs (SVA; unit means over pairs; mean over tasks)\n")
        L.append("Cells: Pearson / overlap of the signed top 20 with the reference; last column block: share of the column's signed top 20 "
                 "at layers 0-2 (the reference's share in the header row).\n")
        for ref in ("exact", "conductance", "eapig"):
            g = Ag[Ag.reference == ref]
            if g.empty:
                continue
            models = list(g.model.unique())
            L.append(f"\n**Reference: {ref}** (exact = exact single patches; conductance = IG over the inputs, path-integral form, 8 steps; "
                     "eapig = IG over the inputs, standard form, 8 steps)\n")
            L.append("| column | " + " | ".join(C.LABEL.get(m_, m_) for m_ in models) + " | top-20 at layers 0-2: " + " / ".join(
                fmt(g[g.model == m_].early20_ref.mean()) for m_ in models) + " |")
            L.append("|---|" + "---|" * (len(models) + 1))
            for c_, h in g.groupby("column", sort=False):
                cells = [f"{fmt(h[h.model == m_].pearson.mean())} / {fmt(h[h.model == m_].top20.mean())}" for m_ in models]
                L.append(f"| {c_} | " + " | ".join(cells) + " | " + " / ".join(fmt(h[h.model == m_].early20.mean()) for m_ in models) + " |")
    if len(Ee):
        L.append("\n## Early site (SVA): summed scores at layer 0, changed token / exact whole layer-0 patch (mean over tasks)\n")
        piv = Ee.assign(r=Ee.layer0 / Ee.exact0).groupby(["column", "model"]).r.mean().unstack()
        L.append("| column | " + " | ".join(C.LABEL.get(m_, m_) for m_ in piv.columns) + " |")
        L.append("|---|" + "---|" * len(piv.columns))
        for c_, r in piv.iterrows():
            L.append(f"| {c_} | " + " | ".join(fmt(x) for x in r.values) + " |")
    (TAB / "relp_moe_p10_repair.md").write_text("\n".join(L) + "\n")
    print("wrote", TAB / "relp_moe_p10_repair.md")
    curves_figure(MODELS, lambda m_, t_: C.task_dir(m_, t_) / "p10_repair/summary.json",
                  ["relp_signed", "relp2T_signed", "relp4T_signed", "ig4T_signed", "cf_signed", "cfrw_signed", "lxt_signed", "random"],
                  FIG / "relp_moe_p10_repair_curves.png", "expert-positions K")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("igact", "neurons", "repair", "all"))
    a = ap.parse_args()
    for c in (("igact", "neurons", "repair") if a.command == "all" else (a.command,)):
        try:
            {"igact": cmd_igact, "neurons": cmd_neurons, "repair": cmd_repair}[c](a)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"{c} failed: {e}")


if __name__ == "__main__":
    main()
