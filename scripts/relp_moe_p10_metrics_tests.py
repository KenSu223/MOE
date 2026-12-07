"""Phase 10 A1 (CPU): anatomy of the four held-out tests on SVA (rescue, disruption, faithfulness = keep, completeness = remove).

Reads results/relp_p10/metrics/{curves,single_units,top_units,denoms,signed_check}.parquet (scripts/relp_moe_p10_metrics_data.py)
and the add-back rows for bootstrap intervals. Writes results/tables/relp_moe_p10_tests.md,
results/relp_p10/metrics/tests_{k50,interaction,classes}.parquet and results/figures/relp_moe_p10_tests_{curves,anatomy,interaction,path}.png.

Interaction across the set boundary: with f(X) = margin when only the units in X run live and every other routed unit sits at the
mean, keep(S) = (f(S) - f(0)) / (f(all) - f(0)) and remove(S) = (f(not S) - f(0)) / (f(all) - f(0)). If units added their effects
independently, keep(S) + remove(S) = 1. I(S) = 1 - keep(S) - remove(S) > 0 means the set's units need units outside the set (AND /
complementarity: necessary but not sufficient); I < 0 means the two halves substitute for each other (OR / redundancy).
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relp_moe_p10_metrics_common as C  # noqa: E402
import relp_moe_p10_metrics_plot as P  # noqa: E402

plt = P.plt
MAIN = [m for m in C.MAIN if m != "nom_relp_50"]
KS = (1, 5, 20, 50, 100, 200)


def load():
    cv = pd.read_parquet(C.OUT / "curves.parquet")
    ep = cv[cv.unit == "expert_position"]
    return cv, ep


def wide(ep):
    w = ep.pivot_table(index=["model", "task", "ranking", "budget"], columns="intervention", values="value").reset_index()
    f = ep[ep.intervention == "keep"][["model", "task", "ranking", "budget", "K", "frac_routed", "frac_routedA", "frac_all",
                                       "n_slots", "slot_cover", "final_cover"]]
    w = w.merge(f, on=["model", "task", "ranking", "budget"], how="left")
    w["I"] = 1 - w.keep - w.remove
    w["L"] = w.model.map(lambda m: C.ARCH[m]["L"])
    w["slots_per_layer"] = w.n_slots / w.L
    return w


def task_mean(w, cols):
    """Mean over the tasks, only where all tasks of the model have the budget."""
    g = w.groupby(["model", "ranking", "budget"])
    m = g[cols].mean()
    n = g.size()
    nt = w.groupby("model").task.nunique()
    keep = n.index.get_level_values("model").map(nt).values == n.values
    return m[keep].reset_index()


def classify(rescue, site, layer, L):
    rescue = np.asarray(rescue, float)
    return np.select([rescue < -0.02, (np.asarray(site) == "early") & (rescue >= 0.05), np.abs(rescue) < 0.02,
                      np.asarray(layer) >= np.asarray(L) / 2],
                     ["negative writer", "early cut point", "weak alone", "late writer"], "mid-layer writer")


def k_at(sub, col, thr, larger=True):
    """Smallest K (log-interpolated) at which the curve reaches thr (larger: value >= thr; else value <= thr)."""
    s = sub.sort_values("K")
    x, y = np.log(s.K.values.astype(float)), s[col].values
    ok = y >= thr if larger else y <= thr
    if not ok.any():
        return np.nan
    j = int(np.argmax(ok))
    if j == 0:
        return float(s.K.iat[0])
    y0, y1 = y[j - 1], y[j]
    t = (thr - y0) / (y1 - y0) if y1 != y0 else 1.0
    return float(np.exp(x[j - 1] + t * (x[j] - x[j - 1])))


def interp_at(sub, col, K):
    s = sub.sort_values("K")
    return float(np.interp(np.log(K), np.log(s.K.values.astype(float)), s[col].values))


# ------------------------------------------------------------------------------------------------------------- figures
def fig_curves(ep, models):
    m = task_mean(ep.pivot_table(index=["model", "task", "ranking", "budget"], columns="intervention", values="value").reset_index(),
                  list(C.TESTS))
    fig, axs = plt.subplots(len(models), 4, figsize=(15, 2.55 * len(models) + 1.2), sharex=True, squeeze=False)
    for r, model in enumerate(models):
        for c, kind in enumerate(C.TESTS):
            ax = axs[r, c]
            for meth in MAIN:
                if meth == "random" and not C.ARCH[model]["moe"]:     # dense: the matched random set equals RelP's
                    continue
                s = m[(m.model == model) & (m.ranking == meth) & m.budget.isin(C.BUDGETS)]
                if s.empty or s[kind].isna().all():
                    continue
                col, ls, mk, lw = P.MSTYLE[meth]
                ax.plot(s.budget, s[kind], color=col, ls=ls, lw=lw, marker=mk, ms=3.5 if mk else 0,
                        markerfacecolor=col if ls == "-" else P.SURF, zorder=5 if meth == "exact_signed" else 3)
            ax.set_xscale("log")
            ax.axhline(C.TARGET[kind], color=P.INK2, lw=0.8, ls=(0, (2, 2)))
            ax.set_ylim(-0.08, 1.15 if kind != "keep" else 1.35)
            P.style_axes(ax)
            if r == 0:
                ax.set_title({"denoise": "Rescue (twin, set swapped in)", "noise": "Disruption (twin, set swapped out)",
                              "keep": "Faithfulness (mean, rest ablated)", "remove": "Completeness (mean, set ablated; lower = better)"}[kind],
                             fontsize=9.5)
            if c == 0:
                ax.set_ylabel(C.ARCH[model]["short"], fontsize=10, fontweight="bold")
            if r == len(models) - 1:
                ax.set_xlabel("K units (expert at a layer and position; dense: MLP)")
    hs = [plt.Line2D([], [], color=P.MSTYLE[k][0], ls=P.MSTYLE[k][1], lw=P.MSTYLE[k][3], marker=P.MSTYLE[k][2], ms=5)
          for k in MAIN]
    fig.legend(hs, [C.METHOD[k][0] for k in MAIN], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.045), fontsize=8.5)
    fig.suptitle("The four held-out tests side by side (SVA, mean of 4 tasks, 80 held-out pairs per task)", fontsize=12,
                 fontweight="bold", y=0.998)
    fig.tight_layout(rect=(0, 0.035, 1, 0.985))
    P.save(fig, C.FIG / "relp_moe_p10_tests_curves.png")


def fig_anatomy(su):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    cls_col = {"early cut point": P.PAL[1], "late writer": P.PAL[0], "mid-layer writer": P.PAL[2], "negative writer": P.PAL[7],
               "weak alone": P.GREY}
    for cl, col in cls_col.items():
        s = su[su.cls == cl]
        if s.empty:
            continue
        axs[0].scatter(s.b1_denoise, 1 - s.b1_remove, s=34, color=col, edgecolor=P.SURF, lw=0.8, label=f"{cl} ({len(s)})", zorder=3)
        axs[1].scatter(s.b1_denoise, s.b1_keep, s=34, color=col, edgecolor=P.SURF, lw=0.8, zorder=3)
        axs[2].scatter(1 - s.b1_remove, s.b1_keep, s=34, color=col, edgecolor=P.SURF, lw=0.8, zorder=3)
    for ax, (xl, yl, t) in zip(axs, [("rescue (swap A into B)", "loss under mean ablation (1 - completeness value)",
                                       "Swap vs mean ablation of the unit"),
                                      ("rescue (swap A into B)", "faithfulness (keep only this unit)", "Swap vs keep-only"),
                                      ("loss under mean ablation", "faithfulness (keep only this unit)", "Necessary vs sufficient")]):
        lo, hi = -0.35, 1.05
        ax.plot([lo, hi], [lo, hi], color=P.INK2, lw=0.8, ls=(0, (2, 2)))
        ax.axhline(0, color=P.GRID, lw=1)
        ax.axvline(0, color=P.GRID, lw=1)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(t)
        P.style_axes(ax)
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Single units: the top-1 unit of every ranking, 6 models x 4 SVA tasks (budget-1 rows, held-out pairs)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    P.save(fig, C.FIG / "relp_moe_p10_tests_anatomy.png")


def fig_interaction(w, models):
    m = task_mean(w, ["I", "keep", "remove", "slots_per_layer", "final_cover", "frac_routedA"])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for model in models:
        col, mk = P.MODEL_COLOR[model], P.MODEL_MARK[model]
        for meth, ls in (("ig_signed", "-"), ("relp_signed", "--")):
            s = m[(m.model == model) & (m.ranking == meth) & m.budget.isin(C.BUDGETS)]
            axs[0].plot(s.budget, s.I, color=col, ls=ls, marker=mk, ms=4, lw=1.6,
                        label=C.ARCH[model]["short"] if meth == "ig_signed" else None)
        s = w[(w.model == model) & w.ranking.isin(MAIN) & (w.ranking != "random") & w.budget.isin(C.BUDGETS)]
        axs[1].scatter(s.slots_per_layer, s.keep, s=12, color=col, marker=mk, alpha=0.55, lw=0)
        axs[2].scatter(s.frac_routedA, s.keep, s=12, color=col, marker=mk, alpha=0.55, lw=0)
    axs[0].set_xscale("log")
    axs[0].axhline(0, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
    axs[0].set_xlabel("K units")
    axs[0].set_ylabel("I = 1 - faithfulness - completeness value")
    axs[0].set_title("Interaction across the set boundary\n(solid: IG-cond signed; dashed: RelP signed)")
    axs[0].legend(fontsize=8)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("(layer, position) slots touched by the set / number of layers")
    axs[1].set_ylabel("faithfulness (keep)")
    axs[1].set_title("Keep rises with the share of layers the set reaches\n(every model, task, ranking and K)")
    axs[1].axvline(1, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
    axs[2].set_xscale("log")
    axs[2].set_xlabel("share of the pair's routed units in the set (A routing)")
    axs[2].set_ylabel("faithfulness (keep)")
    axs[2].set_title("Same points over the routed-unit fraction")
    for ax in axs:
        P.style_axes(ax)
    hs = [plt.Line2D([], [], color=P.MODEL_COLOR[x], marker=P.MODEL_MARK[x], ls="none", ms=6) for x in models]
    axs[2].legend(hs, [C.ARCH[x]["short"] for x in models], fontsize=8, loc="upper left")
    fig.tight_layout()
    P.save(fig, C.FIG / "relp_moe_p10_tests_interaction.png")


# ------------------------------------------------------------------------------------------------------------- bootstrap
def boot_k20(models, B=1000):
    """Group-bootstrap 95 % intervals of keep, remove and I at K = 20 per cell and the model mean (tasks resampled
    independently) for the signed rankings."""
    out = []
    for model in models:
        reps = {}
        for model_, task in C.cells([model]):
            cell = C.Cell(C.cell_dir(model, task) / "p9_addback/interventions.parquet", model, task, "p9_addback")
            w = cell.boot_weights(B, seed=zlib.crc32(f"{model}/{task}".encode()))
            cv = cell.curves(np.vstack([np.ones(len(cell.rows)), w]))
            for meth in ("exact_signed", "relp_signed", "ig_signed"):
                j = cell.labels.index[(cell.labels.ranking == meth) & (cell.labels.budget == 20)]
                if len(j) == 0:
                    continue
                k_, r_ = cv["keep"][j[0]], cv["remove"][j[0]]
                reps.setdefault(meth, []).append((k_, r_))
                for name, v in (("keep", k_), ("remove", r_), ("I", 1 - k_ - r_)):
                    out.append(dict(model=model, task=task, ranking=meth, stat=name, value=v[0], lo=np.percentile(v[1:], 2.5),
                                    hi=np.percentile(v[1:], 97.5)))
        for meth, lst in reps.items():
            k_ = np.mean([x[0] for x in lst], 0)
            r_ = np.mean([x[1] for x in lst], 0)
            for name, v in (("keep", k_), ("remove", r_), ("I", 1 - k_ - r_)):
                out.append(dict(model=model, task="mean", ranking=meth, stat=name, value=v[0], lo=np.percentile(v[1:], 2.5),
                                hi=np.percentile(v[1:], 97.5)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------------- main
def main():
    cv, ep = load()
    models = [m for m in C.MODELS if m in set(ep.model)]
    w = wide(ep)
    dn = pd.read_parquet(C.OUT / "denoms.parquet")
    su = pd.read_parquet(C.OUT / "single_units.parquet")
    tu = pd.read_parquet(C.OUT / "top_units.parquet")
    sc = pd.read_parquet(C.OUT / "signed_check.parquet")
    lines = ["# Phase 10 A1: anatomy of the four held-out tests (SVA)", "",
             "Generated by scripts/relp_moe_p10_metrics_tests.py (data: scripts/relp_moe_p10_metrics_data.py). Held-out SVA pairs",
             "(validation + test, 80 per task), expert-position units (dense models: one MLP per layer and position), ratio of means.",
             "Methods: signed rankings (helpful units first) where a signed run exists (exact, RelP endpoint B, IG over the inputs in",
             "path-integral form = conductance); the other rankings exist only in |value| order (see the signed check).", ""]

    # 1. definitions
    lines += ["## 1. What each test does (code: scripts/relp_sva_moe_run.py evaluate, moetrace/relp_moe_stream.py Override)", "",
              "| test (intervention) | input | units in the set | every other routed unit | attention, embeddings, norms, router | value |",
              "|---|---|---|---|---|---|",
              "| rescue (denoise) | B | A's values, frozen | live (recomputed) | live | (m - B) / (A - B) |",
              "| disruption (noise) | A | B's values, frozen | live | live | (A - m) / (A - B) |",
              "| faithfulness (keep) | A | live | calibration mean, frozen | live | (m - E) / (A - E) |",
              "| completeness (remove) | A | calibration mean, frozen | live | live | (m - E) / (A - E); share LEFT, lower = better |",
              "",
              "E = margin with every routed unit at the mean. Units: (layer, position, expert) at every non-special position (BOS",
              "untouched); the mean is E[q | expert routed] per (layer, position, expert, neuron) over the 40 calibration A sentences",
              "(q includes the routing weight), applied only to experts the live router selects (unrouted experts stay absent; an",
              "expert never routed in calibration has mean 0). Swap semantics at a MoE site: an expert routed live but not in the",
              "source run gets q = 0, a source-only expert is added; later routing is recomputed, the patched layer is not rerouted.", ""]

    # 2. rescue = disruption
    d = w.dropna(subset=["denoise", "noise"])
    agg = d.groupby("model").apply(lambda x: pd.Series(dict(labels=len(x), max_abs_diff=(x.denoise - x.noise).abs().max(),
                                                             mean_abs_diff=(x.denoise - x.noise).abs().mean(),
                                                             pearson=np.corrcoef(x.denoise, x.noise)[0, 1])), include_groups=False)
    agg = agg.reindex(models)
    agg.index = [C.ARCH[x]["short"] for x in agg.index]
    agg["labels"] = agg["labels"].astype(int).astype(str)
    lines += ["## 2. Rescue and disruption are one experiment run in two directions", "",
              "Every add-back label (ranking x budget x task): |rescue - disruption|. The held-out rows contain both number directions",
              "(A singular / B plural and the reverse, roughly half each), so swapping the set from A into B and from B into A are mirror",
              "images on average and give the same share.", "", C.md(agg), ""]

    # 3. values per test at K
    m = task_mean(w, list(C.TESTS) + ["I"])
    rows = []
    for model in models:
        for meth in MAIN:
            s = m[(m.model == model) & (m.ranking == meth)].set_index("budget")
            if s.empty or (meth == "random" and not C.ARCH[model]["moe"]):
                continue
            r = dict(model=C.ARCH[model]["short"], method=C.METHOD[meth][1])
            for K in (1, 5, 20, 50, 100):
                if K in s.index:
                    r[f"K={K}"] = " / ".join(f"{s.loc[K, k_]:.2f}" for k_ in ("denoise", "keep", "remove"))
            rows.append(r)
    lines += ["## 3. The tests at K = 1 ... 100 (mean of 4 tasks): rescue / faithfulness / completeness value", "",
              "Disruption equals rescue within 0.03 (section 2) and is omitted. Completeness value = share LEFT (lower is better).", "",
              C.md(pd.DataFrame(rows)), ""]

    # 4. single units (budget 1)
    su["L"] = su.model.map(lambda x: C.ARCH[x]["L"])
    su["cls"] = classify(su.b1_denoise, su.site, su.layer, su.L)
    su["I"] = 1 - su.b1_keep - su.b1_remove
    u1 = su.drop_duplicates(["model", "task", "layer", "pos", "expert"]).copy()
    u1["unit"] = [f"L{a}P{b}E{c}" for a, b, c in zip(u1.layer, u1.pos, u1.expert)]
    u1["rankings"] = [", ".join(sorted(su[(su.model == r.model) & (su.task == r.task) & (su.layer == r.layer) & (su.pos == r.pos)
                                          & (su.expert == r.expert) & su.ranking.isin(MAIN)].ranking.map(lambda x: C.METHOD[x][1])))
                      for r in u1.itertuples()]
    u1 = u1[u1.rankings != ""]
    t = u1[["model", "task", "unit", "site", "cls", "b1_denoise", "b1_noise", "b1_keep", "b1_remove", "I", "single_rescue",
            "rankings"]].rename(columns={"b1_denoise": "rescue", "b1_noise": "disruption", "b1_keep": "faithfulness",
                                         "b1_remove": "completeness (left)", "single_rescue": "grid rescue"})
    t["model"] = t.model.map(lambda x: C.ARCH[x]["short"])
    cls_sum = u1.groupby("cls")[["b1_denoise", "b1_noise", "b1_keep", "b1_remove", "I"]].agg(["mean", "min", "max"]).round(3)
    cls_sum.columns = [f"{a}_{b}" for a, b in cls_sum.columns]
    cls_sum.insert(0, "units", u1.groupby("cls").size())
    lines += ["## 4. Single units: the top-1 unit of every ranking under all four tests (budget-1 rows)", "",
              "Classes from the held-out swap value and the site: early cut point = layers 0-2 at a changed position with rescue >= 0.05;",
              "late writer = rescue >= 0.02 in the second half of the layers; negative writer = rescue < -0.02; weak alone = |rescue| < 0.02.",
              "'grid rescue' = the same unit's rescue from the exhaustive single-unit grid on the same held-out rows (independent run).",
              "", "Per class:", "", C.md(cls_sum), "", "Every unit (rankings among the compared methods whose top-1 it is):", "",
              C.md(t.round(3).reset_index(drop=True)), "",
              f"Largest single-unit faithfulness in any cell: {su.b1_keep.max():.3f}. Agreement of budget-1 rescue with the grid's "
              f"rescue: Pearson {np.corrcoef(u1.dropna(subset=['single_rescue']).b1_denoise, u1.dropna(subset=['single_rescue']).single_rescue)[0, 1]:.3f}.",
              ""]

    # 5. top-20 composition by class
    tu["L"] = tu.model.map(lambda x: C.ARCH[x]["L"])
    tu["cls"] = classify(tu.single_rescue, tu.site, tu.layer, tu.L)
    comp = tu[(tu["rank"] <= 20) & tu.ranking.isin(MAIN)].groupby(["model", "task", "ranking", "cls"]).size().unstack(fill_value=0)
    comp = comp.groupby(["model", "ranking"]).mean()
    k20 = m[m.budget == 20].set_index(["model", "ranking"])[["denoise", "keep", "remove"]]
    comp = comp.join(k20)
    comp = comp.reset_index()
    comp["model"] = comp.model.map(lambda x: C.ARCH[x]["short"])
    comp["ranking"] = comp.ranking.map(lambda x: C.METHOD[x][1])
    comp = comp.set_index(["model", "ranking"])
    comp.to_parquet(C.OUT / "tests_classes.parquet")
    lines += ["## 5. What the top 20 of each ranking contain (units per class, mean of 4 tasks) and the tests at K = 20", "",
              "Classes from each unit's held-out single-unit rescue in the exhaustive grid (no single-unit keep / remove exists",
              "beyond budget 1; section 4 shows that every single unit keeps <= 0.11).", "", C.md(comp.round(2), "{:.2f}"), ""]

    # 6. units outside a K set; path coverage
    dm = dn.groupby("model")[["L", "T_ns", "k", "slots", "routed_A", "routed_pair", "all_units", "routed_neurons"]].mean()
    dm["K=20 as % of routed (A)"] = 100 * 20 / dm.routed_A
    dm["routed units outside K=20"] = dm.routed_A - 20
    dm["routed neurons outside 20 units"] = dm.routed_neurons - 20 * dm.index.map(lambda x: C.ARCH[x]["I"])
    lines += ["## 6. How many units sit outside a K-unit set (per held-out row, mean of 4 tasks)", "",
              "routed_A = (layer, position, expert) units routed at A at non-special positions = what keep sets to the mean;",
              "routed_pair = routed at A or B; slots = layers x non-special positions; dense: one unit per slot.", "",
              C.md(dm.reindex(models).rename(index=lambda x: C.ARCH[x]["short"]).round(1), "{:.1f}"), ""]

    # 7. units needed per test (50 % / 80 %)
    rec = []
    for (model, task, meth), s in w[w.ranking.isin(MAIN) & (w.ranking != "random")].groupby(["model", "task", "ranking"]):
        s = s[s.budget.isin(C.BUDGETS) | (s.ranking == "all")]
        r = dict(model=model, task=task, ranking=meth)
        for thr in (0.5, 0.8):
            r[f"rescue>={thr}"] = k_at(s, "denoise", thr)
            r[f"keep>={thr}"] = k_at(s, "keep", thr)
            r[f"remove<={1 - thr:.1f}"] = k_at(s, "remove", 1 - thr, larger=False)
        kk = r["keep>=0.5"]
        if np.isfinite(kk):
            r["slots at keep 0.5"] = interp_at(s, "n_slots", kk)
            r["slots/L at keep 0.5"] = r["slots at keep 0.5"] / C.ARCH[model]["L"]
            r["routed share at keep 0.5"] = interp_at(s, "frac_routedA", kk)
        rec.append(r)
    k50 = pd.DataFrame(rec)
    k50.to_parquet(C.OUT / "tests_k50.parquet")
    kcols = [c_ for c_ in k50.columns if c_.startswith(("rescue", "keep", "remove"))]
    k50i = k50.copy()
    k50i[kcols] = k50i[kcols].fillna(np.inf)                      # never reached within the budgets -> counts as larger
    g = k50i.groupby(["model", "ranking"]).median(numeric_only=True)
    g = g.reset_index()
    g["model"] = g.model.map(lambda x: C.ARCH[x]["short"])
    g["ranking"] = g.ranking.map(lambda x: C.METHOD[x][1])
    lines += ["## 7. Units needed to reach 50 % / 80 % under each test (median of 4 tasks; log-interpolated K)", "",
              "slots = distinct (layer, position) slots the set touches when keep first reaches 0.5; slots/L = the same per layer of the",
              "model; routed share = share of the row's A-routed units in the set.", "",
              C.md(g.set_index(["model", "ranking"]).round(2), "{:.2f}"), ""]
    gm = k50i.groupby("model")[["keep>=0.5", "slots/L at keep 0.5", "routed share at keep 0.5", "rescue>=0.5"]].median()
    gm["units per slot at keep 0.5"] = (k50.groupby("model")["keep>=0.5"].median()
                                        / k50.groupby("model")["slots at keep 0.5"].median())
    gm["L"] = [C.ARCH[x]["L"] for x in gm.index]
    gm["k / E"] = [f"{C.ARCH[x]['k']} / {C.ARCH[x]['E']}" for x in gm.index]
    gm.index = [C.ARCH[x]["short"] for x in gm.index]
    lines += ["Per model (median over tasks and rankings; inf = not reached by K = 500):", "",
              C.md(gm.reindex([C.ARCH[x]["short"] for x in models]).round(3)), ""]

    # correlation of keep with slots per layer
    pts = w[w.ranking.isin(MAIN) & (w.ranking != "random") & w.budget.isin(C.BUDGETS)].dropna(subset=["keep", "slots_per_layer"])
    from scipy.stats import spearmanr
    cor = []
    for xcol in ("slots_per_layer", "final_cover", "frac_routedA", "K"):
        rho_all = spearmanr(pts[xcol], pts.keep).statistic
        within = np.mean([spearmanr(s[xcol], s.keep).statistic for _, s in pts.groupby("model")])
        cor.append(dict(x=xcol, spearman_pooled=rho_all, spearman_within_model_mean=within))
    lines += [f"Keep against the size of the set, pooled over {len(models)} models x 4 tasks x 9 rankings x budgets 1-500 (Spearman):", "",
              C.md(pd.DataFrame(cor)), ""]

    # 8. interaction table
    it = m[m.ranking.isin(["exact_signed", "relp_signed", "path_relp_signed", "ig_signed", "igact10_signed"]) & m.budget.isin(KS)]
    it = it.pivot_table(index=["model", "ranking"], columns="budget", values="I").reindex(models, level=0)
    it.to_parquet(C.OUT / "tests_interaction.parquet")
    it.index = [f"{C.ARCH[a]['short']} / {C.METHOD[b][1]}" for a, b in it.index]
    lines += ["## 8. Interaction across the set boundary, I = 1 - faithfulness - completeness value (mean of 4 tasks)", "",
              "I > 0: the set's units need units outside it (AND); I < 0: the two halves substitute (OR); 0 = additive.", "",
              C.md(it.rename_axis("model / ranking"), "{:+.2f}"), ""]

    # 9. bootstrap at K = 20, and Mixtral-8x22B per task
    bt = boot_k20(models)
    bt.to_parquet(C.OUT / "tests_boot_k20.parquet")
    bm = bt[bt.task == "mean"].copy()
    bm["v"] = [f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in zip(bm.value, bm.lo, bm.hi)]
    bm = bm.pivot_table(index=["model", "ranking"], columns="stat", values="v", aggfunc="first").reindex(models, level=0)
    bm.index = [f"{C.ARCH[a]['short']} / {C.METHOD[b][1]}" for a, b in bm.index]
    bm = bm.rename_axis("model / ranking")
    lines += ["## 9. K = 20 with 95 % group-bootstrap intervals (1,000 resamples of held-out groups per task; mean of 4 tasks)", "",
              C.md(bm), ""]
    x22 = bt[(bt.model == "mixtral22") & (bt.task != "mean") & (bt.stat == "keep")].copy()
    if not x22.empty:
        x22["v"] = [f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in zip(x22.value, x22.lo, x22.hi)]
        x22 = x22.pivot_table(index="task", columns="ranking", values="v", aggfunc="first")
        sl = w[(w.model == "mixtral22") & (w.budget == 20) & w.ranking.isin(["exact_signed", "relp_signed", "ig_signed"])]
        sl = sl.groupby("task")[["n_slots", "slots_per_layer", "final_cover", "frac_routedA", "I"]].mean()
        lines += ["Mixtral-8x22B, faithfulness at K = 20 per task (signed rankings) and what the K = 20 sets cover (mean of the three):",
                  "", C.md(x22), "", C.md(sl.round(3)), ""]

    # 10. signed check
    scp = sc.pivot_table(index="model", columns="ranking", values="first_negative", aggfunc="min").reindex(models)
    scp.index = [C.ARCH[x]["short"] for x in scp.index]
    lines += ["## 10. Signed check: rank of the first unit with a negative method score in each |value| ranking (min over tasks)", "",
              "Up to that rank the |value| set equals the signed set. 1000000 = no negative unit in the stored top 500.", "",
              C.md(scp, "{:.0f}"), ""]

    # 11. signed vs |value| (p10-methods' signed add-backs)
    sv = []
    for sg, av in C.ABSV.items():
        a_ = m[m.ranking == sg].set_index(["model", "budget"])
        b_ = m[m.ranking == av].set_index(["model", "budget"])
        j = a_[["denoise", "keep", "remove"]].join(b_[["denoise", "keep", "remove"]], rsuffix="_abs", how="inner").reset_index()
        j = j[j.budget.isin([5, 20, 50])]
        for _, r in j.iterrows():
            sv.append(dict(model=r.model, method=C.METHOD[sg][1], K=r.budget, d_rescue=r.denoise - r.denoise_abs,
                           d_faith=r.keep - r.keep_abs, d_compl=r.remove - r.remove_abs))
    sv = pd.DataFrame(sv)
    if not sv.empty:
        sv["family"] = np.where(sv.model.map(lambda x: C.ARCH[x]["moe"]), "MoE", "dense")
        t11 = sv.groupby(["family", "method", "K"])[["d_rescue", "d_faith", "d_compl"]].mean().round(3)
        lines += ["## 11. Signed minus |value| order of the same method (mean over the family's models and 4 tasks)", "",
                  "d_faith > 0 = the signed set is more faithful; d_compl < 0 = removing the signed set leaves less (better).", "",
                  C.md(t11), ""]
        sv.to_parquet(C.OUT / "tests_signed_vs_abs.parquet", index=False)
    # 12. replication: Phase-9 runs vs p10-methods' re-runs of the same rankings
    rp = []
    for base in ("exact_signed", "relp_signed", "ig_signed"):
        for src in ("p10_addback", "p10_addback_signed"):
            a_ = ep[ep.ranking == base].set_index(["model", "task", "budget", "intervention"]).value
            b_ = ep[ep.ranking == f"{base}@{src}"].set_index(["model", "task", "budget", "intervention"]).value
            j = pd.concat([a_, b_], axis=1, keys=["p9", "p10"], join="inner").dropna()
            if len(j):
                rp.append(dict(ranking=base, rerun=src, labels=len(j), max_abs_diff=(j.p9 - j.p10).abs().max(),
                               mean_abs_diff=(j.p9 - j.p10).abs().mean(), pearson=np.corrcoef(j.p9, j.p10)[0, 1]))
    if rp:
        lines += ["## 12. Replication: Phase-9 add-back vs p10-methods' re-run of the same ranking (same rows, new batch)", "",
                  C.md(pd.DataFrame(rp).set_index(["ranking", "rerun"])), ""]
    # 13. the fourth cell of the 2 x 2: keep with the twin as reference (p10-x1's 'p10_kcf' runs, where they exist)
    kc = ep[ep.intervention.isin(["keep_cf", "remove_cf"]) & ep.ranking.str.endswith("@p10_kcf")].copy()
    if not kc.empty:
        kc["ranking"] = kc.ranking.str.replace("@p10_kcf", "", regex=False)
        base = ep[ep.intervention.isin(["denoise", "noise", "keep", "remove"]) & ~ep.ranking.str.contains("@")]
        both = pd.concat([kc, base[base.set_index(["model", "task"]).index.isin(kc.set_index(["model", "task"]).index)]])
        t13 = both[both.ranking.isin(["exact_signed", "relp_signed", "ig_signed"]) & both.budget.isin([5, 20, 50])].pivot_table(
            index=["model", "ranking", "budget"], columns="intervention", values="value")             # mean over the model's tasks
        t13 = t13.reindex([m_ for m_ in models if m_ in t13.index.get_level_values(0)], level=0)
        cols = [c_ for c_ in ("denoise", "noise", "keep_cf", "remove_cf", "keep", "remove") if c_ in t13.columns]
        lines += ["## 13. The fourth cell: faithfulness with the twin as reference (keep_cf; p10-x1)", "",
                  "keep_cf = input A, every unit OUTSIDE the set takes its value in the twin run B (frozen), the set runs live;",
                  "remove_cf = the set takes B's values, the rest live (= disruption with the all-twin state as 0 instead of B).",
                  "Both normalised (m - E_cf) / (A - E_cf), E_cf = every unit at its B value. Mean over each model's tasks:", "",
                  C.md(t13[cols].rename(columns=C.TEST_NAME)), ""]
    (C.TAB / "relp_moe_p10_tests.md").write_text("\n".join(lines) + "\n")
    print("wrote", C.TAB / "relp_moe_p10_tests.md")
    fig_curves(ep, models)
    fig_anatomy(u1)
    fig_interaction(w, models)


if __name__ == "__main__":
    main()
