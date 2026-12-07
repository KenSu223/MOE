"""Phase 10 X9 analysis (CPU, p10-gran): add-back with position-free experts vs expert-position (role) units, held-out pairs.

Sources (validation + test pooled; ratio of means; random = mean of three matched seeds):
  SVA        expert-position units: results/relp_sva_moe/<m>/paper/<task>/p9_addback (Phase 9);
             position-free units: results/relp_p10/posfree/<m>/<task> (X9 GPU runs, scripts/relp_moe_p10_posfree_run.py).
             Both: denoise (rescue), noise (disruption), keep / remove with the calibration mean (faithfulness / completeness).
  other      results/relp_p8/<m>/{counterfact,twohop}/p9_addback and results/relp_p9/<m>/<task>/addback (Phase 9): unit 'role'
             (an expert at the last changed token or the final token) and unit 'all' (the expert at every position = position-free);
             denoise / noise only.
Ranking names are mapped to one vocabulary: exact_signed, relp_signed, ig_signed (IG over the inputs, path-integral form),
relp (|value|, endpoint A on SVA / endpoint A on other tasks), lu, random.
Outputs: results/relp_p10/posfree/x9_curves.parquet, results/tables/relp_moe_p10_posfree_x9.md,
results/figures/relp_moe_p10_posfree_x9.png."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/relp_p10/posfree"
TAB = ROOT / "results/tables/relp_moe_p10_posfree_x9.md"
FIG = ROOT / "results/figures/relp_moe_p10_posfree_x9.png"
SVA = ("simple", "nounpp", "rc", "within_rc")
OTHER = ("counterfact", "twohop", "l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e3_e2a", "e3_a2e", "e1_e2a", "e1_a2e", "e3p3_a2e")
FOCUS = ("counterfact", "l_ioi", "e3_e2a")
MODELS = ("qwen3", "mixtral", "olmoe", "mixtral22")
# map each source's ranking names to the common vocabulary
NAMES = {"exact_signed": "exact_signed", "relp_signed": "relp_signed", "ig_signed": "ig_signed", "relp": "relp", "lu": "lu",
         "random": "random", "all": "all", "ig_std_signed": "ig_std_signed", "path_relp_signed": "path_relp_signed",
         "grad_signed": "grad_signed", "ig_act_signed": "ig_act_signed", "exact": "exact", "ig_inputs": "ig_abs", "path_grad_rw": "ig_abs"}


def curves(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["ranking", "seed", "budget", "intervention"]
    g = df.groupby(keys)[["margin_A", "margin_B", "margin"] + (["margin_empty"] if "margin_empty" in df else [])].mean().reset_index()
    a, b, m = g.margin_A, g.margin_B, g.margin
    e = g.margin_empty if "margin_empty" in g else np.nan
    g["value"] = np.select([g.intervention == "denoise", g.intervention == "noise"], [(m - b) / (a - b), (a - m) / (a - b)], (m - e) / (a - e))
    return g.groupby(["ranking", "budget", "intervention"]).value.mean().reset_index()


def collect():
    rows = []
    for model in MODELS:
        for task in SVA:
            for unit, f in (("role", ROOT / f"results/relp_sva_moe/{model}/paper/{task}/p9_addback/interventions.parquet"),
                            ("all", OUT / f"{model}/{task}/interventions.parquet")):
                if f.exists():
                    c = curves(pd.read_parquet(f))
                    rows.append(c.assign(model=model, task=task, unit=unit, family="SVA"))
        for task in OTHER:
            base = ROOT / ("results/relp_p8" if task in ("counterfact", "twohop") else "results/relp_p9") / model / task
            f = base / ("p9_addback" if task in ("counterfact", "twohop") else "addback") / "interventions.parquet"
            if not f.exists():
                continue
            df = pd.read_parquet(f)
            for unit in ("role", "all"):
                rows.append(curves(df[df.unit == unit]).assign(model=model, task=task, unit=unit, family="other"))
    C = pd.concat(rows, ignore_index=True)
    C["ranking"] = C.ranking.map(lambda r: NAMES.get(r, r))
    return C


def k_for(c: pd.DataFrame, level=0.8):
    """Smallest budget whose value reaches `level` (NaN if never)."""
    c = c.sort_values("budget")
    hit = c[c.value >= level]
    return float(hit.budget.iat[0]) if len(hit) else np.nan


def md(df, floatfmt=".2f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join((f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else
                                      ("-" if isinstance(v, (float, np.floating)) else str(v))) for v in r.values) + " |")
    return "\n".join(out)


def figure(C):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = [("SVA (mean of 4)", "SVA"), ("CounterFact", "counterfact"), ("IOI", "l_ioi"), ("WinoGrande e->a", "e3_e2a")]
    models = [m for m in MODELS if (C.model == m).any()]
    meth = {"ig_signed": ("#2a78d6", "IG over the inputs (conductance)"), "relp_signed": ("#eb6834", "RelP"),
            "exact_signed": ("#1baf7a", "exact single patches"), "random": ("#8a8a8a", "random (matched)")}
    fig, axes = plt.subplots(len(models), len(cols), figsize=(3.1 * len(cols), 2.5 * len(models)), sharex=True, squeeze=False)
    for i, model in enumerate(models):
        for j, (title, key) in enumerate(cols):
            ax = axes[i, j]
            sub = C[(C.model == model) & (C.intervention == "denoise")]
            sub = sub[sub.family == "SVA"] if key == "SVA" else sub[sub.task == key]
            for r, (col, lab) in meth.items():
                for unit, ls in (("role", "--"), ("all", "-")):
                    s = sub[(sub.ranking == r) & (sub.unit == unit) & (sub.budget <= 200)]
                    if not len(s):
                        continue
                    s = s.groupby("budget").value.mean()
                    ax.plot(s.index, s.values, ls, color=col, lw=1.6 if unit == "all" else 1.1,
                            label=f"{lab}, {'position-free' if unit == 'all' else 'expert-position'}")
            if not ax.lines:
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="#8a8a8a")
            ax.set_xscale("log")
            ax.axhline(1, color="#cccccc", lw=0.8)
            ax.axhline(0, color="#cccccc", lw=0.8)
            ax.set_ylim(-0.3, 1.15)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{model}\nrescue", fontsize=9)
            if i == len(models) - 1:
                ax.set_xlabel("units K", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
    h, lab = axes[0, 0].get_legend_handles_labels()
    if not h:
        for ax in axes.ravel():
            h, lab = ax.get_legend_handles_labels()
            if h:
                break
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.suptitle("Held-out rescue: expert-position units (dashed) vs position-free experts (solid), signed rankings", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=140)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C = collect()
    C.to_parquet(OUT / "x9_curves.parquet", index=False)
    show = ["exact_signed", "relp_signed", "ig_signed", "relp", "lu", "random"]
    L = ["# Position-free experts: held-out add-back (Phase 10 X9)", "",
         "Generated by `scripts/relp_moe_p10_posfree_x9.py`. role = an expert at one position (SVA: any position; other tasks: last changed",
         "token or final token); all = the expert patched wherever it is routed (position-free). Values: share of the paired difference",
         "restored (denoise) / removed (noise) on validation + test pairs; keep / remove relative to the all-ablated run (mean baseline;",
         "SVA only). K = number of units. Disruption (noise) equals rescue (denoise) here because every held-out pair is present in",
         "both directions (A>B and B>A), so it is not shown.", ""]
    for fam, label in (("SVA", "SVA (mean of the four tasks)"), ("other", "Other tasks")):
        sub = C[(C.family == fam) & C.ranking.isin(show)]
        if not len(sub):
            continue
        if fam == "other":
            sub = sub[sub.task.isin(FOCUS)]
        ints = ["denoise", "keep", "remove"] if fam == "SVA" else ["denoise"]     # noise = denoise (both directions of every pair held out)
        t = (sub[sub.budget.isin([1, 5, 20]) & sub.intervention.isin(ints)]
             .groupby(["model"] + (["task"] if fam == "other" else []) + ["intervention", "ranking", "budget", "unit"]).value.mean()
             .unstack(["unit", "budget"]))
        t.columns = [f"{u} K={b}" for u, b in t.columns]
        order_cols = [c for u in ("role", "all") for c in (f"{u} K=1", f"{u} K=5", f"{u} K=20") if c in t.columns]
        L += [f"## {label}", "", md(t[order_cols].reset_index()), ""]
    # units needed for 80 % rescue, all cells
    rr = []
    for (model, task, unit, rk), g in C[(C.intervention == "denoise") & C.ranking.isin(show[:3])].groupby(["model", "task", "unit", "ranking"]):
        rr.append(dict(model=model, task=task, unit=unit, ranking=rk, k80=k_for(g)))
    R = pd.DataFrame(rr)
    if len(R):
        R["family"] = np.where(R.task.isin(SVA), "SVA", "other")
        s = R.groupby(["model", "family", "ranking", "unit"]).k80.agg(["median", lambda x: x.isna().mean()]).unstack("unit")
        s.columns = [f"{a if a == 'median' else 'never reach'} {u}" for a, u in s.columns]
        L += ["## Units needed for 80 % rescue (median over tasks; 'never reach' = share of tasks that stay below 80 % up to K = 100-200)", "",
              md(s.reset_index()), ""]
    TAB.write_text("\n".join(L) + "\n")
    figure(C)
    print("\n".join(L))


if __name__ == "__main__":
    main()
