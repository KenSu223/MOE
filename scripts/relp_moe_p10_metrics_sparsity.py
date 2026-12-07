"""Phase 10 A2 (CPU): the held-out add-back curves over the FRACTION of units instead of the count, two denominators.

  all     = every (layer, non-special position, expert) unit of the prompt (dense: every MLP slot; neurons: x I)
  routed  = the units routed at A or B in the pair (mean over the 80 held-out rows; dense: every slot; neurons: x I)
Areas: mean of the curve over a log-uniform grid (relp_moe_p10_metrics_common.GRIDS): routed share 10^-3 ... 1 (31 points, MIB's range
on a log scale), all units 10^-5 ... 1 (51 points), count K = 1 ... 200 (41 points); below the smallest measured set the curve takes
the empty set's value (0 for rescue / disruption / faithfulness, 1 for the completeness value), between points it is linear in log x,
above the 'all' point it is flat. Neuron level (RelP, the protocol's |value| ranking at endpoint A, mean and zero baselines):
count area K = 1 ... 1000 neurons, and the share of routed neurons at which each test reaches 50 % / 80 %.

Outputs: results/relp_p10/metrics/areas.parquet (every model x task x source x unit x baseline x ranking x test x grid),
results/tables/relp_moe_p10_sparsity.md, results/figures/relp_moe_p10_sparsity_{expert,neuron,granularity}.png.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relp_moe_p10_metrics_common as C  # noqa: E402
import relp_moe_p10_metrics_plot as P  # noqa: E402

plt = P.plt
warnings.filterwarnings("ignore", "Mean of empty slice")
SHOW = ("denoise", "keep", "remove")
TITLE = {"denoise": "Rescue", "noise": "Disruption", "keep": "Faithfulness (keep)", "remove": "Completeness value (remove; lower = better)"}


def areas(cv):
    out = []
    for key, s in cv.groupby(["model", "task", "source", "unit", "baseline", "ranking", "intervention"]):
        model, task, source, unit, base, rank, kind = key
        s = s.sort_values("K")
        r = dict(zip(["model", "task", "source", "unit", "baseline", "ranking", "intervention"], key))
        grids = ("logK", "routed", "all") if unit == "expert_position" else ("logK1000", "routed", "all")
        for g in grids:
            col = C.GRIDS[g][0]
            if col not in s or s[col].isna().all():
                continue
            r[g] = C.curve_area(s[col], s.value, kind, g)
        out.append(r)
    a = pd.DataFrame(out)
    return a.melt(id_vars=["model", "task", "source", "unit", "baseline", "ranking", "intervention"], var_name="grid",
                  value_name="area").dropna(subset=["area"])


def x_at(s, xcol, kind, thr):
    """Smallest x (log-interpolated) at which the curve reaches thr (completeness: value <= 1 - thr)."""
    s = s.sort_values(xcol)
    x, y = s[xcol].to_numpy(float), s.value.to_numpy(float)
    ok = (y <= 1 - thr) if kind == "remove" else (y >= thr)
    if not ok.any():
        return np.inf
    j = int(np.argmax(ok))
    if j == 0:
        return float(x[0])
    t = ((1 - thr if kind == "remove" else thr) - y[j - 1]) / (y[j] - y[j - 1])
    return float(np.exp(np.log(x[j - 1]) + t * (np.log(x[j]) - np.log(x[j - 1]))))


def task_mean_grid(cv, model, ranking, kind, xcol, xs, unit="expert_position", baseline="mean_q_routed"):
    ys = []
    for task, s in cv[(cv.model == model) & (cv.ranking == ranking) & (cv.intervention == kind) & (cv.unit == unit)
                      & (cv.baseline == baseline)].groupby("task"):
        ys.append(C.on_grid(s[xcol], s.value, kind, xs, below="nan"))
    if not ys:
        return None
    y = np.vstack(ys)
    return np.where(np.isnan(y).any(0), np.nan, np.nanmean(y, 0)) if len(ys) == len(C.TASKS) else None


def fig_expert(cv, models):
    xs = np.logspace(-5.5, 0, 120)
    fig, axs = plt.subplots(3, 4, figsize=(17, 11), sharey="row")
    cols = [("relp_signed", "frac_all"), ("relp_signed", "frac_routed"), ("ig_signed", "frac_all"), ("ig_signed", "frac_routed")]
    for r, kind in enumerate(SHOW):
        for c, (meth, xcol) in enumerate(cols):
            ax = axs[r, c]
            for model in models:
                y = task_mean_grid(cv, model, meth, kind, xcol, xs)
                if y is None:
                    continue
                dense = not C.ARCH[model]["moe"]
                ax.plot(xs, y, color=P.MODEL_COLOR[model], lw=2.0, ls="--" if dense else "-",
                        label=C.ARCH[model]["short"] + (" (dense)" if dense else ""))
            ax.set_xscale("log")
            ax.axhline(C.TARGET[kind], color=P.INK2, lw=0.8, ls=(0, (2, 2)))
            P.style_axes(ax)
            if r == 0:
                ax.set_title(f"{C.METHOD[meth][1]} (signed)\nx = share of {'ALL units' if xcol == 'frac_all' else 'ROUTED units'}",
                             fontsize=10)
            if c == 0:
                ax.set_ylabel(TITLE[kind])
            if r == 2:
                ax.set_xlabel("set size / " + ("L x positions x E" if xcol == "frac_all" else "units routed in the pair"))
    axs[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Sparsity axis: held-out SVA add-back over the fraction of units (mean of 4 tasks; expert at a layer and position, "
                 "dense: MLP)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    P.save(fig, C.FIG / "relp_moe_p10_sparsity_expert.png")


def fig_neuron(cv, models):
    xs_k = np.logspace(0, 3, 60)
    xs_f = np.logspace(-7, -2, 120)
    fig, axs = plt.subplots(3, 2, figsize=(12, 11))
    for r, kind in enumerate(SHOW):
        for c, (xcol, xs) in enumerate((("K", xs_k), ("frac_routed", xs_f))):
            ax = axs[r, c]
            for model in models:
                sub = cv[(cv.unit == "neuron") & (cv.baseline == "mean_q_routed") & (cv.model == model) & (cv.ranking == "relp")
                         & (cv.intervention == kind)]
                if sub.empty:
                    continue
                ys = [C.on_grid(s[xcol], s.value, kind, xs, below="nan") for _, s in sub.groupby("task")]
                y = np.vstack(ys)
                y = np.where(np.isnan(y).any(0), np.nan, y.mean(0)) if len(ys) > 1 else y[0]
                dense = not C.ARCH[model]["moe"]
                lab = C.ARCH[model]["short"] + (" (dense)" if dense else "") + ("" if len(ys) == len(C.TASKS) else " (simple only)")
                ax.plot(xs, y, color=P.MODEL_COLOR[model], lw=2.0, ls="--" if dense else "-", label=lab)
            ax.set_xscale("log")
            ax.axhline(C.TARGET[kind], color=P.INK2, lw=0.8, ls=(0, (2, 2)))
            P.style_axes(ax)
            if r == 0:
                ax.set_title("x = number of neurons" if c == 0 else "x = share of the neurons in routed experts (dense: all)")
            if c == 0:
                ax.set_ylabel(TITLE[kind])
    axs[0, 0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Neuron level: RelP's protocol ranking (|value|, endpoint A), mean baseline, held-out SVA (mean of 4 tasks)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    P.save(fig, C.FIG / "relp_moe_p10_sparsity_neuron.png")


def fig_granularity(cv, models):
    """Expert-level (RelP signed) vs neuron-level (RelP protocol) curves on one axis: share of the routed MLP neurons in the set
    (an expert-position unit = all I neurons of that expert at that position)."""
    xs = np.logspace(-7, 0, 160)
    fig, axs = plt.subplots(2, len(models), figsize=(3.1 * len(models), 6.4), sharey="row", squeeze=False)
    for c, model in enumerate(models):
        for r, kind in enumerate(("denoise", "keep")):
            ax = axs[r, c]
            for unit, meth, ls, lab in (("expert_position", "relp_signed", "-", "expert-position units (RelP signed)"),
                                         ("neuron", "relp", "--", "neurons (RelP protocol)")):
                sub = cv[(cv.unit == unit) & (cv.baseline == "mean_q_routed") & (cv.model == model) & (cv.ranking == meth)
                         & (cv.intervention == kind)]
                ys = [C.on_grid(s.frac_routed, s.value, kind, xs, below="nan") for _, s in sub.groupby("task")]
                if not ys:
                    continue
                y = np.vstack(ys)
                y = np.where(np.isnan(y).any(0), np.nan, y.mean(0)) if len(ys) > 1 else y[0]   # only where every task has data
                ax.plot(xs, y, color=P.MODEL_COLOR[model], ls=ls, lw=2.0, label=lab)
            ax.set_xscale("log")
            ax.set_xlim(1e-7, 1)
            ax.axhline(1, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
            P.style_axes(ax)
            if r == 0:
                ax.set_title(C.ARCH[model]["short"])
            if c == 0:
                ax.set_ylabel(TITLE[kind])
            if r == 1:
                ax.set_xlabel("share of routed neurons")
    axs[0, 0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Granularity: single neurons reach 50 % with 150-6,600x fewer routed neurons than expert-position units "
                 "(solid: experts, RelP signed; dashed: neurons, RelP protocol)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    P.save(fig, C.FIG / "relp_moe_p10_sparsity_granularity.png")


def main():
    cv = pd.read_parquet(C.OUT / "curves.parquet")
    models = [m for m in C.MODELS if m in set(cv.model)]
    a = areas(cv)
    a.to_parquet(C.OUT / "areas.parquet", index=False)
    dn = pd.read_parquet(C.OUT / "denoms.parquet")
    ep = cv[(cv.unit == "expert_position")]
    lines = ["# Phase 10 A2: sparsity axis (circuit size as a fraction of the units)", "",
             "Generated by scripts/relp_moe_p10_metrics_sparsity.py. Held-out SVA (80 pairs per task), ratio of means, mean of 4 tasks.",
             "Denominators: ALL = L x non-special positions x E (every expert at every layer and position; dense: every MLP slot);",
             "ROUTED = units routed at A or B in the pair (mean over held-out rows; dense = all). The fraction of a set is",
             "mean over rows of |set AND routed| / |routed| (a set's unit that the row does not route does not count).",
             "Areas = mean over a log-uniform grid; routed: 10^-3 ... 1, 31 points (MIB's 0.001 ... 1 range, log-spaced); all: 10^-5 ... 1,",
             "51 points; count: K = 1 ... 200, 41 points; neurons: K = 1 ... 1000, 46 points. Below the smallest measured set the curve",
             "takes the empty-set value (faithfulness / rescue 0, completeness value 1); linear in log x between points; flat above",
             "the largest set (all eligible units). 1 = perfect from the smallest fraction on; completeness area: lower = better.", ""]

    # 1. denominators
    d = dn.groupby("model")[["L", "T_ns", "E", "k", "all_units", "routed_pair", "routed_A", "all_neurons", "routed_neurons"]].mean()
    d["routed / all"] = d.routed_pair / d.all_units
    d = d.reindex(models)
    d.index = [C.ARCH[x]["short"] for x in d.index]
    lines += ["## 1. Denominators per prompt (mean of the 4 tasks; non-special positions only)", "",
              C.md(d, "{:,.3g}"), "",
              "An MoE prompt has E / k times more units than it routes (Qwen3 16x, OLMoE 8x, Mixtral 4x); a dense model routes all.", ""]

    # 2. fraction needed (expert level)
    rec = []
    for (model, task, rk), s0 in ep[ep.ranking.isin(list(C.SIGNED))].groupby(
            ["model", "task", "ranking"]):
        for kind in SHOW:
            s = s0[s0.intervention == kind]
            for thr in (0.5, 0.8):
                rec.append(dict(model=model, task=task, ranking=rk, test=C.TEST_NAME[kind], thr=thr,
                                K=x_at(s, "K", kind, thr), routed=x_at(s, "frac_routed", kind, thr), all=x_at(s, "frac_all", kind, thr)))
    fn = pd.DataFrame(rec)
    fn.to_parquet(C.OUT / "sparsity_needed.parquet", index=False)
    g = fn.groupby(["model", "test", "thr"])[["K", "routed", "all"]].median().reset_index()      # median over tasks and rankings
    for thr in (0.5, 0.8):
        t = g[g.thr == thr].pivot_table(index="model", columns="test", values=["routed", "all", "K"])
        t = t.reindex(models)
        t.index = [C.ARCH[x]["short"] for x in t.index]
        order = [(a_, b_) for a_ in ("K", "routed", "all") for b_ in ("rescue", "faithfulness", "completeness") if (a_, b_) in t.columns]
        t = t[order]
        t.columns = [f"{b} ({a})" for a, b in t.columns]
        lines += [f"## 2{'a' if thr == 0.5 else 'b'}. Set size at which each test reaches {int(thr * 100)} % (expert-position units; median over "
                  "tasks and the nine signed rankings)", "",
                  "K = units; routed / all = the set's share of the routed / all units (completeness: value <= " f"{1 - thr:.1f}" ").", "",
                  C.md(t, "{:.4g}"), ""]

    # 3. areas (expert level)
    ae = a[(a.unit == "expert_position") & a.ranking.isin(C.MAIN)]
    ae = ae.groupby(["model", "ranking", "intervention", "grid"]).area.agg(["mean", "size"]).reset_index()
    ae = ae[ae["size"] == ae.model.map(lambda m: ep[ep.model == m].task.nunique())]
    for grid in ("routed", "logK", "all"):
        t = ae[(ae.grid == grid) & ae.intervention.isin(SHOW)].pivot_table(index=["model", "ranking"], columns="intervention",
                                                                           values="mean")
        t = t.reindex(models, level=0)
        t = t[~((~t.index.get_level_values(0).map(lambda m: C.ARCH[m]["moe"])) & (t.index.get_level_values(1) == "random"))]
        t.index = [f"{C.ARCH[x]['short']} / {C.METHOD[y][1]}" for x, y in t.index]
        t = t[[c for c in SHOW if c in t.columns]]
        t.columns = [C.TEST_NAME[c] for c in t.columns]
        lines += [f"## 3{'abc'[('routed', 'logK', 'all').index(grid)]}. Areas over {dict(routed='log share of ROUTED units (10^-3 ... 1)', logK='log K (1 ... 200)', all='log share of ALL units (10^-5 ... 1)')[grid]}"
                  " (mean of 4 tasks; IG-act only where all 4 tasks exist)", "", C.md(t.rename_axis("model / ranking")), ""]

    # 4. MoE vs dense on one axis: best ranking per model per test (routed share)
    best = ae[(ae.grid == "routed") & ae.intervention.isin(SHOW) & (ae.ranking != "random")]
    rows = []
    for (model, kind), s in best.groupby(["model", "intervention"]):
        s = s.sort_values("mean", ascending=(kind == "remove"))
        rows.append(dict(model=C.ARCH[model]["short"], moe="MoE" if C.ARCH[model]["moe"] else "dense", test=C.TEST_NAME[kind],
                         best=C.METHOD[s.ranking.iat[0]][1], area=s["mean"].iat[0],
                         RelP=float(s[s.ranking == "relp_signed"]["mean"].iat[0]) if (s.ranking == "relp_signed").any() else np.nan,
                         IG=float(s[s.ranking == "ig_signed"]["mean"].iat[0]) if (s.ranking == "ig_signed").any() else np.nan))
    lines += ["## 4. MoE vs dense on the routed-share axis: best area per test (and RelP / IG-cond, signed)", "",
              C.md(pd.DataFrame(rows).set_index(["model", "moe", "test"]).reindex(
                  [(C.ARCH[m]["short"], "MoE" if C.ARCH[m]["moe"] else "dense", C.TEST_NAME[k]) for m in models for k in SHOW])), ""]

    # 5. neuron level
    nv = cv[(cv.unit == "neuron") & (cv.ranking == "relp") & cv.source.str.startswith("protocol")]
    rec = []
    for (model, task, base), s0 in nv.groupby(["model", "task", "baseline"]):
        for kind in SHOW:
            s = s0[s0.intervention == kind]
            r = dict(model=model, task=task, baseline=base, test=C.TEST_NAME[kind])
            for thr in (0.5, 0.8):
                r[f"K{int(thr * 100)}"] = x_at(s, "K", kind, thr)
                r[f"routed{int(thr * 100)}"] = x_at(s, "frac_routed", kind, thr)
            r["area_logK1000"] = C.curve_area(s.K, s.value, kind, "logK1000")
            rec.append(r)
    nn = pd.DataFrame(rec)
    nn.to_parquet(C.OUT / "sparsity_neuron.parquet", index=False)
    t = nn[nn.baseline == "mean_q_routed"].groupby(["model", "test"])[["K50", "K80", "routed50", "routed80", "area_logK1000"]].median()
    ntask = nv.groupby("model").task.nunique()
    t = t.reindex(models, level=0)
    t.index = [f"{C.ARCH[a_]['short']}{'' if ntask.get(a_, 0) == 4 else ' (simple only)'} / {b_}" for a_, b_ in t.index]
    sl = nv[(nv.baseline == "mean_q_routed") & (nv.intervention == "keep")].groupby(["model", "budget"])[["n_units", "n_slots"]].mean()
    sl = sl.unstack("budget")[[("n_units", 200), ("n_slots", 200), ("n_units", 1000), ("n_slots", 1000)]].reindex(models)
    sl.columns = ["expert-positions in top 200", "slots in top 200", "expert-positions in top 1000", "slots in top 1000"]
    sl.index = [C.ARCH[x]["short"] for x in sl.index]
    lines += ["## 5. Neuron level (RelP protocol ranking, |value|, endpoint A; mean baseline; median over tasks)", "",
              "K50 / K80 = neurons needed for 50 % / 80 % (inf = not reached by 1,000); routed50 / 80 = the same as a share of the",
              "neurons in routed experts (dense: all MLP neurons); area over log K, 1 ... 1,000 neurons.", "",
              C.md(t.rename_axis("model / test"), "{:.3g}"), "",
              "How many expert-positions and (layer, position) slots the top neuron sets touch (mean of tasks):", "",
              C.md(sl.round(1), "{:.1f}"), ""]
    # neuron-level method comparison (p10-methods X6, p10_naddback; signed rankings, mean baseline)
    nm = cv[(cv.unit == "neuron") & (cv.source == "p10_naddback") & cv.ranking.isin(list(C.NEURON_METHOD))]
    if not nm.empty:
        rec = []
        for (model, task, rk), s0 in nm.groupby(["model", "task", "ranking"]):
            for kind in SHOW:
                s = s0[s0.intervention == kind]
                rec.append(dict(model=model, task=task, ranking=rk, test=C.TEST_NAME[kind],
                                area=C.curve_area(s.K, s.value, kind, "logK1000"), K50=x_at(s, "K", kind, 0.5)))
        nmr = pd.DataFrame(rec)
        nmr.to_parquet(C.OUT / "sparsity_neuron_methods.parquet", index=False)
        nt = nmr.groupby(["model", "ranking", "test"]).agg(area=("area", "mean"), K50=("K50", "median"), tasks=("task", "nunique"))
        nt = nt.area.unstack("test").join(nt.K50.unstack("test"), rsuffix=" K50").join(nt.tasks.unstack("test").iloc[:, :1].rename(
            columns=lambda c: "tasks"))
        nt.index = [f"{C.ARCH[a_]['short']} / {C.NEURON_METHOD.get(b_, b_)}" for a_, b_ in nt.index]
        lines += ["## 5b. Neuron level, method comparison (p10-methods X6; signed rankings, mean baseline; 1 ... 2,000 neurons)", "",
                  "Area over log K 1 ... 1,000 neurons (completeness: area of the value left, lower = better) and the median K for 50 %.", "",
                  C.md(nt.rename_axis("model / ranking"), "{:.3g}"), ""]
    z = nn.pivot_table(index=["model", "test"], columns="baseline", values="area_logK1000", aggfunc="median").reindex(models, level=0)
    z.index = [f"{C.ARCH[a_]['short']} / {b_}" for a_, b_ in z.index]
    lines += ["Neuron-level areas over log K (1 ... 1,000) under the two baselines of the protocol (mean vs zero):", "",
              C.md(z.rename_axis("model / test")), ""]

    # 6. expert vs neuron granularity at equal quality (share of routed neurons)
    gg = []
    for model in models:
        for kind in ("denoise", "keep"):
            e_ = fn[(fn.model == model) & (fn.ranking == "relp_signed") & (fn.test == C.TEST_NAME[kind]) & (fn.thr == 0.5)].routed.median()
            n_ = nn[(nn.model == model) & (nn.baseline == "mean_q_routed") & (nn.test == C.TEST_NAME[kind])].routed50.median()
            gg.append(dict(model=C.ARCH[model]["short"], test=C.TEST_NAME[kind], expert_level=e_, neuron_level=n_,
                           ratio=e_ / n_ if np.isfinite(e_) and np.isfinite(n_) and n_ > 0 else np.nan))
    lines += ["## 6. Granularity: share of the routed neurons needed for 50 % with expert-position units (RelP signed) vs single",
              "neurons (RelP protocol); an expert-position unit counts as all of its I neurons", "",
              C.md(pd.DataFrame(gg).set_index(["model", "test"]), "{:.3g}"), ""]
    (C.TAB / "relp_moe_p10_sparsity.md").write_text("\n".join(lines) + "\n")
    print("wrote", C.TAB / "relp_moe_p10_sparsity.md")
    fig_expert(cv, models)
    fig_neuron(cv, models)
    fig_granularity(cv, models)


if __name__ == "__main__":
    main()
