"""Phase 9 method comparison figures (CPU; run scripts/relp_moe_p9_cmp_data.py first).

Methods: exact single-unit patching, RelP (one point / 8-step input path), plain gradient (one point / 8-step path with the
router frozen), IG over the inputs (path-integral and standard form), IG over the activations, plus Lu's order and matched
random as references. Data: results/relp_p9/analysis/{addback_long,ig_metrics,cmp_units,cmp_early,cmp_cost}.parquet and the
path margins in scores_path.npz. Outputs: results/figures/relp_moe_p9_cmp_*.png, results/tables/relp_moe_p9_cmp.md.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from relp_moe_p9_auc import md  # noqa: E402

AN = ROOT / "results/relp_p9/analysis"
FIG = ROOT / "results/figures"
TASKS = ("simple", "nounpp", "rc", "within_rc")
MODELS = ("qwen3", "mixtral", "mixtral22", "olmoe", "qwen3_4b", "mistral7b")
MOE = ("qwen3", "mixtral", "mixtral22", "olmoe")
SHORT = {"qwen3": "Qwen3\n30B-A3B", "mixtral": "Mixtral\n8x7B", "mixtral22": "Mixtral\n8x22B", "olmoe": "OLMoE\n1B-7B",
         "qwen3_4b": "Qwen3-4B\n(dense)", "mistral7b": "Mistral-7B\n(dense)"}
MNAME = {"qwen3": "Qwen3-30B-A3B", "mixtral": "Mixtral-8x7B", "mixtral22": "Mixtral-8x22B", "olmoe": "OLMoE-1B-7B",
         "qwen3_4b": "Qwen3-4B (dense)", "mistral7b": "Mistral-7B (dense)"}
BUDGETS = (1, 2, 5, 10, 20, 50, 100, 200)

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE, GREEN, VIOLET, GREY, LGREY, RED = "#2a78d6", "#eb6834", "#008300", "#6250d6", "#8a8984", "#b5b4ad", "#e34948"
# method -> (label, short label, colour, line style, marker, line width)
STYLE = {
    "exact": ("Exact patching, one unit at a time", "Exact", "#1f1f1e", "-", "D", 2.6),
    "relp": ("RelP, one point", "RelP", BLUE, "-", "o", 1.8),
    "path_relp": ("RelP, 8-step path", "RelP-8", BLUE, "--", "o", 1.8),
    "grad": ("Gradient, one point, router frozen", "Grad", ORANGE, "-", "^", 1.8),
    "path_grad": ("Gradient, 8-step path, router frozen", "Grad-8", ORANGE, "--", "^", 1.8),
    "ig_inputs": ("IG over inputs, path-integral form (8 steps)", "IG", GREEN, "-", "s", 2.2),
    "ig_inputs_std": ("IG over inputs, standard form (8 steps)", "IG-std", GREEN, "--", "s", 1.8),
    "ig_act": ("IG over activations (Marks et al.)", "IG-act", VIOLET, "-", "P", 1.8),
    "nom_relp_50": ("RelP top 50, re-ranked by 50 patches", "RelP+50 patches", BLUE, "none", "h", 0),
    "lu": ("Lu's layer-first order", "Lu", GREY, ":", None, 1.6),
    "random": ("Random (matched)", "Random", LGREY, "-.", None, 1.6),
}
CURVE_METHODS = ("exact", "relp", "path_relp", "grad", "path_grad", "ig_inputs_std", "ig_inputs", "lu", "random")
METRICS = {"denoise": ("Rescue", "share of the paired difference restored (higher is better)"),
           "keep": ("Faithfulness (RelP paper, keep)", "only these K kept, the rest set to the mean (higher is better)"),
           "remove": ("Completeness (RelP paper, remove)", "these K set to the mean, share left (lower is better)")}

plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 10.5, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})


def style_axes(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------------------------------------------------------ data
def addback():
    d = pd.read_parquet(AN / "addback_long.parquet")
    d = d[d.ranking != "relp"].replace({"ranking": {"relp_B": "relp"}})       # 'RelP' = endpoint B, as in the report
    d = d.groupby(["model", "task", "ranking", "budget", "intervention"]).value.mean().reset_index()   # seeds (random)
    return d


def task_mean(d, tasks=TASKS):
    """Mean over tasks, only where every task has the budget (no mixing of task sets along a curve)."""
    d = d[d.task.isin(tasks)]
    g = d.groupby(["model", "ranking", "budget", "intervention"]).value
    m = g.mean().reset_index()
    m["n"] = g.size().values
    return m[m.n == len(tasks)]


def costs():
    c = pd.read_parquet(AN / "cmp_cost.parquet")
    return c.groupby(["model", "method"]).seconds.mean()


# ----------------------------------------------------------------------------------------------------- 1-3 curves
def fig_curves(ab, inter, fname):
    title, sub = METRICS[inter]
    m = task_mean(ab)
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 8.2), sharex=True)
    for ax, model in zip(axs.ravel(), MODELS):
        for meth in CURVE_METHODS:
            s = m[(m.model == model) & (m.ranking == meth) & (m.intervention == inter) & m.budget.isin(BUDGETS)]
            if s.empty:
                continue
            lab, _, col, ls, mk, lw = STYLE[meth]
            ax.plot(s.budget, s.value, ls=ls, color=col, lw=lw, marker=mk, ms=4.5 if mk else 0,
                    markerfacecolor=col if ls == "-" else SURF, markeredgewidth=1.2, zorder=5 if meth == "exact" else 3)
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([str(b) for b in BUDGETS])
        ax.set_ylim(-0.03, 1.08)
        ax.axhline(1.0 if inter != "remove" else 0.0, color=INK2, lw=0.8, ls=(0, (2, 2)))
        for kk in (20, 50):
            ax.axvline(kk, color=GRID, lw=1.6, zorder=0)
        ax.set_title(MNAME[model])
        style_axes(ax)
    for ax in axs[1]:
        ax.set_xlabel("K = units added back (expert at one layer and position)")
    for ax in axs[:, 0]:
        ax.set_ylabel(title.split(" (")[0])
    hs = [Line2D([], [], color=STYLE[k][2], ls=STYLE[k][3], lw=STYLE[k][5], marker=STYLE[k][4], ms=5,
                 markerfacecolor=STYLE[k][2] if STYLE[k][3] == "-" else SURF) for k in CURVE_METHODS]
    fig.legend(hs, [STYLE[k][0] for k in CURVE_METHODS], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"{title} vs K, held-out SVA pairs (mean of 4 tasks): {sub}", fontsize=12, fontweight="bold", y=0.995)
    fig.text(0.5, 0.955, "Dense models: random omitted (one MLP per layer); curves stop where a task has fewer units than K.",
             ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    save(fig, fname)


# ----------------------------------------------------------------------------------------------------- 4 scoreboard
def fig_scoreboard(ab):
    m = task_mean(ab)
    rows = ["exact", "relp", "grad", "path_relp", "path_grad", "ig_inputs_std", "ig_inputs", "lu", "random"]
    panels = [("denoise", 5), ("denoise", 20), ("denoise", 50), ("keep", 20), ("keep", 50), ("remove", 20), ("remove", 50)]
    fig, axs = plt.subplots(2, 4, figsize=(19, 9.2))
    note = axs.ravel()[-1]
    note.axis("off")
    note.text(0.02, 0.95, "How to read\n\n"
              "Rescue: on the wrong sentence B, set only\nthe K units to their values from A;\nshare of the A-B margin restored.\n\n"
              "Faithfulness / completeness: the RelP\npaper's keep / remove with a mean\nbaseline (keep only the K / remove the K).\n\n"
              "Rows above the line are ranking methods;\nbold = best of them for that model.\n"
              "Completeness: lower is better, so its\nshading is reversed (darker = better).", va="top", fontsize=9.5, color=INK)
    tab = []
    for ax, (inter, K) in zip(axs.ravel(), panels):
        s = m[(m.intervention == inter) & (m.budget == K)].pivot_table(index="ranking", columns="model", values="value")
        s = s.reindex(index=rows, columns=list(MODELS))
        good = s if inter != "remove" else 1 - s
        ax.imshow(good.values, cmap="Blues", vmin=-0.1, vmax=1.05, aspect="auto")
        for i in range(s.shape[0]):
            col = good.iloc[:, :].values
            for jj in range(s.shape[1]):
                v = s.values[i, jj]
                if np.isnan(v):
                    ax.text(jj, i, "-", ha="center", va="center", color=INK2, fontsize=8.5)
                    continue
                best = np.nanmax(good.values[:7, jj]) if i < 7 else None
                bold = i < 7 and abs(good.values[i, jj] - best) < 0.005
                ax.text(jj, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if col[i, jj] > 0.62 else INK, fontweight="bold" if bold else "normal")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([SHORT[x] for x in MODELS], fontsize=8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([STYLE[r][0] for r in rows] if ax in axs[:, 0] else [], fontsize=8.2)
        name = METRICS[inter][0].split(" (")[0]
        ax.set_title(f"{name}, K = {K}" + ("  (lower is better)" if inter == "remove" else ""))
        ax.axhline(6.5, color=INK2, lw=1)
        for sp in ax.spines.values():
            sp.set_visible(False)
        t = s.copy()
        t.columns = [MNAME[c] for c in t.columns]
        t.index = [STYLE[r][0] for r in t.index]
        tab.append((f"{name} at K = {K}", t))
    fig.suptitle("Scoreboard: held-out SVA, mean of 4 tasks (bold = best ranking method per model; darker = better)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, "relp_moe_p9_cmp_scoreboard.png")
    return tab


# ----------------------------------------------------------------------------------------------------- 5 cost bars
def fig_cost():
    c = costs()
    groups = [("relp", "One point (RelP or gradient)", BLUE), ("ig_inputs", "8-step input path (RelP-8, Grad-8, IG: one shared run)", GREEN),
              ("ig_act", "IG over activations (scaled to all pairs)", VIOLET), ("exact", "Exact patching, every unit", "#1f1f1e"),
              ("nom_relp_50", "RelP + 50 patches per pair (estimate)", "#9cc0ea")]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    h = 0.15
    yt = []
    for i, model in enumerate(MODELS):
        y0 = i
        yt.append(y0)
        base = c.get((model, "relp"), np.nan)
        for g, (meth, lab, col) in enumerate(groups):
            v = c.get((model, meth), np.nan)
            y = y0 - 0.32 + g * h
            if np.isnan(v):
                ax.text(1.15, y, "not run", va="center", fontsize=7.5, color=INK2)
                continue
            ax.barh(y, v, height=h * 0.86, color=col, edgecolor=SURF, lw=0.6)
            ax.text(v * 1.08, y, f"{v:,.0f} s  ({v / base:.1f}x)", va="center", fontsize=7.6, color=INK)
    ax.set_yticks(yt)
    ax.set_yticklabels([MNAME[m] for m in MODELS])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1, 40000)
    ax.set_xlabel("wall-clock seconds per task on one A10G (300 discovery pairs; 236 for Mixtral / 8x22B / Mistral simple), mean of 4 tasks")
    style_axes(ax, "x")
    ax.legend([Patch(color=g[2]) for g in groups], [g[1] for g in groups], loc="lower right", fontsize=8.3)
    ax.set_title("What each method costs (multiple x = relative to one-point RelP)\n"
                 "One point: endpoint-B pass of a run that computed ~10 rule variants; path: one run computed 4 variants and both sum forms",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "relp_moe_p9_cmp_cost.png")


# ----------------------------------------------------------------------------------------------------- 6-8 frontier
LEFT = ("relp", "grad")


def place_labels(ax, pts, fs=7.6):
    """pts: list of (x, y, text, colour, method); one-point methods are labelled on the left, the rest on the right;
    labels on the same side and at a similar x are staggered so they do not overlap."""
    lo, hi = ax.get_ylim()
    sep = 0.06 * (hi - lo)
    for x, y, t, col, meth in pts:      # the nominate point sits between RelP and exact: label it underneath
        if meth == "nom_relp_50":
            ax.annotate(t.replace("+", "\n+ "), (x, y), xytext=(x, y - 1.15 * sep), fontsize=7, color=col, ha="center", va="top")
    pts = [p for p in pts if p[4] != "nom_relp_50"]
    for side in ("left", "right"):
        grp = sorted([p for p in pts if (p[4] in LEFT) == (side == "left")], key=lambda p: p[0])
        clusters = []                     # points at a similar x share one label column
        for p in grp:
            if clusters and abs(np.log10(clusters[-1][-1][0]) - np.log10(p[0])) < 0.45:
                clusters[-1].append(p)
            else:
                clusters.append([p])
        for cl in clusters:
            cl = sorted(cl, key=lambda p: -p[1])
            ys = [p[1] for p in cl]
            # keep labels at their points unless two are closer than sep; then spread the column around its centre
            pos = list(ys)
            if any(pos[i] - pos[i + 1] < sep for i in range(len(pos) - 1)):
                c = float(np.mean(ys))
                pos = [c + sep * ((len(cl) - 1) / 2 - i) for i in range(len(cl))]
            shift = max(0.0, pos[0] - (hi - 0.6 * sep)) or min(0.0, pos[-1] - (lo + 0.6 * sep))
            pos = [v - shift for v in pos]
            for (x, y, t, col, _), yy in zip(cl, pos):
                xt = x / 1.22 if side == "left" else x * 1.22
                ax.annotate(t, (x, y), xytext=(xt, yy), fontsize=fs, color=col, va="center",
                            ha="right" if side == "left" else "left",
                            arrowprops=dict(arrowstyle="-", color=GRID, lw=0.6) if abs(yy - y) > 1e-9 else None)


def fig_frontier(ab, inter, fname):
    title, sub = METRICS[inter]
    m = task_mean(ab)
    c = costs()
    meths = ["exact", "relp", "grad", "path_relp", "path_grad", "ig_inputs_std", "ig_inputs", "nom_relp_50"]
    fig, axs = plt.subplots(2, 4, figsize=(16.5, 8.8))
    lower = inter == "remove"
    ylims = {}
    for K in (20, 50):     # one y range per row, so models are compared on the same scale
        v = m[m.model.isin(MOE) & m.ranking.isin(meths) & (m.intervention == inter) & (m.budget == K)].value
        lo_, hi_ = float(v.min()), float(v.max())
        ylims[K] = (lo_ - 0.05, max(hi_ + 0.12, 1.06) if not lower else hi_ + 0.12)
    for r, K in enumerate((20, 50)):
        for ax, model in zip(axs[r], MOE):
            pts = []
            for meth in meths:
                key = meth
                s = m[(m.model == model) & (m.ranking == key) & (m.intervention == inter) & (m.budget == K)]
                x = c.get((model, meth), np.nan)
                if s.empty or np.isnan(x):
                    continue
                y = float(s.value.iat[0])
                lab, short, col, ls, mk, lw = STYLE[meth]
                hollow = ls == "--" or meth == "nom_relp_50"
                ax.scatter([x], [y], s=70 if meth not in ("exact", "nom_relp_50") else 85, marker=mk, color=SURF if hollow else col,
                           edgecolor=col, linewidth=1.6, zorder=4)
                pts.append((x, y, short, col, meth))
            # Pareto front: cheaper and better
            pp = sorted(pts, key=lambda p: (p[0], -p[1] if not lower else p[1]))
            front, best = [], None
            for x, y, t, _, _ in pp:
                ok = best is None or (y > best + 1e-9 if not lower else y < best - 1e-9)
                if ok:
                    front.append((x, y))
                    best = y
            if len(front) > 1:
                fx, fy = zip(*front)
                ax.step(fx, fy, where="post", color=INK2, lw=1, ls=(0, (3, 2)), zorder=2)
            ax.set_xscale("log")
            ax.set_ylim(*ylims[K])
            xs = [p[0] for p in pts]
            ax.set_xlim(min(xs) / 3.2, max(xs) * 3.4)
            place_labels(ax, pts)
            ax.set_title(f"{MNAME[model]}, K = {K}")
            style_axes(ax)
            if r == 1:
                ax.set_xlabel("seconds per task (log)")
        axs[r, 0].set_ylabel(f"{title.split(' (')[0]} at K = {K}")
    hs = [Line2D([], [], ls="none", marker=STYLE[k][4], ms=7, color=STYLE[k][2],
                 markerfacecolor=SURF if (STYLE[k][3] == "--" or k == "nom_relp_50") else STYLE[k][2]) for k in meths]
    hs.append(Line2D([], [], color=INK2, lw=1, ls=(0, (3, 2))))
    fig.legend(hs, [STYLE[k][0] for k in meths] + ["Pareto front (nothing cheaper is better)"], loc="lower center",
               ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"Cost vs {title.lower().split(' (')[0]}: {sub}", fontsize=12, fontweight="bold")
    fig.text(0.5, 0.935, "Held-out SVA, mean of 4 tasks. Path methods share one run (same x). "
             "'RelP+50 patches' = estimated cost of RelP plus 50 single patches per pair.", ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    save(fig, fname)


# ----------------------------------------------------------------------------------------------------- 9 early site
def fig_early():
    ig = pd.read_parquet(AN / "ig_metrics.parquet")
    e = pd.read_parquet(AN / "cmp_early.parquet")
    models = ("qwen3", "mixtral", "mixtral22", "qwen3_4b", "mistral7b")
    rows = [("exact_best", "Exact patch of the best single expert", "#1f1f1e", "D"),
            ("exact_sum", "Exact patches of single experts, summed", "#1f1f1e", "d"),
            ("relp", STYLE["relp"][0], BLUE, "o"), ("grad", STYLE["grad"][0], ORANGE, "^"),
            ("path_relp", STYLE["path_relp"][0], BLUE, "o"), ("path_grad", STYLE["path_grad"][0], ORANGE, "^"),
            ("ig_inputs_std", STYLE["ig_inputs_std"][0], GREEN, "s"), ("ig_inputs", STYLE["ig_inputs"][0], GREEN, "s"),
            ("ig_act", STYLE["ig_act"][0] + ", 2 tasks", VIOLET, "P")]
    fig, axs = plt.subplots(1, len(models), figsize=(17, 5.8), sharey=True)
    tab = {}
    for ax, model in zip(axs, models):
        for i, (key, lab, col, mk) in enumerate(rows):
            if key == "exact_best":
                v = (e[e.model == model].exact_best_single / e[e.model == model].early_whole).values
            elif key == "exact_sum":
                v = (e[e.model == model].exact_sum_single / e[e.model == model].early_whole).values
            else:
                scope = "subset" if key == "ig_act" else "all"
                s = ig[(ig.model == model) & (ig.method == key) & (ig.scope == scope)]
                v = s.early_recovery.values
            if len(v) == 0:
                ax.text(0.02, i, "not run", va="center", fontsize=7.5, color=INK2)
                continue
            hollow = key in ("path_relp", "path_grad", "ig_inputs_std", "exact_sum")
            ax.scatter(np.clip(v, -0.25, 2.25), [i] * len(v), s=16, color=col, alpha=0.35, zorder=3, linewidth=0)
            mv = float(np.mean(v))
            ax.scatter([min(mv, 2.25)], [i], s=70, marker=mk, color=SURF if hollow else col, edgecolor=col, lw=1.6, zorder=4)
            ax.text(2.42, i, f"{mv:.2f}", va="center", fontsize=8, color=INK)
            tab.setdefault(lab, {})[MNAME[model]] = mv
        ax.axvline(1, color=INK2, lw=1, ls=(0, (3, 2)))
        ax.axvline(0, color=GRID, lw=1)
        ax.set_xlim(-0.3, 2.75)
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
        w = e[e.model == model]
        ax.set_title(f"{MNAME[model]}\nwhole layers 0-2: {w.early_whole.mean():.1f} logits\n"
                     f"= {(w.early_whole / w.den).mean():.0%} of the A-B difference", fontsize=9.5)
        style_axes(ax, "x")
        ax.set_xlabel("share of the exact whole-layer patch")
    axs[0].set_yticks(range(len(rows)))
    axs[0].set_yticklabels([r[1] for r in rows], fontsize=8.5)
    axs[0].invert_yaxis()
    fig.suptitle("The early subject site (layers 0-2 at the changed word): how much of its true effect each method assigns",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.905, "Reference (dashed line = 1): patching the WHOLE MoE / MLP output of layers 0-2 at the changed word. "
             "Small dots = tasks, big marker = mean (number at right). OLMoE has no early site (0.1-0.3 logits) and is left out.",
             ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.895))
    save(fig, "relp_moe_p9_cmp_early_site.png")
    return pd.DataFrame(tab).T


def fig_early_rank(ab):
    e = pd.read_parquet(AN / "cmp_early.parquet")
    m = task_mean(ab)
    meths = ["exact", "relp", "grad", "path_relp", "path_grad", "ig_inputs_std", "ig_inputs"]
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.6), gridspec_kw=dict(height_ratios=[1, 1.05]))
    tab = {}
    for c, model in enumerate(MOE):
        w = e[e.model == model]
        ax = axs[0, c]
        for i, meth in enumerate(meths):
            v = w[f"{meth}_best_early_rank"].values
            col, mk = STYLE[meth][2], STYLE[meth][4]
            hollow = STYLE[meth][3] == "--"
            ax.scatter(v, [i] * len(v), s=22, color=col, alpha=0.45, linewidth=0, zorder=3)
            med = float(np.median(v))
            ax.scatter([med], [i], s=75, marker=mk, color=SURF if hollow else col, edgecolor=col, lw=1.6, zorder=4)
            tab.setdefault(STYLE[meth][0], {})[MNAME[model]] = med
        ax.set_xscale("log")
        ax.set_xlim(0.7, 300)
        ax.axvspan(0.7, 20.5, color="#eef4fc", zorder=0)
        ax.text(0.8, -0.75, "inside the top 20", fontsize=7.8, color=BLUE, va="center")
        ax.set_yticks(range(len(meths)))
        ax.set_yticklabels([STYLE[k][0] for k in meths] if c == 0 else [], fontsize=8.3)
        ax.set_ylim(len(meths) - 0.5, -1.2)
        ax.set_title(MNAME[model] + ("\n(no early site here: 0.1-0.3 logits)" if model == "olmoe" else ""))
        ax.set_xlabel("rank (log; 1 = first)")
        style_axes(ax, "x")
        # composition of the top 20
        ax = axs[1, c]
        for i, meth in enumerate(meths):
            a = w[f"{meth}_top20_early"].mean()
            f = w[f"{meth}_top20_final"].mean()
            o = w[f"{meth}_top20_other"].mean()
            ax.barh(i, a, color=RED, edgecolor=SURF, lw=1.5)
            ax.barh(i, f, left=a, color=BLUE, edgecolor=SURF, lw=1.5)
            ax.barh(i, o, left=a + f, color="#cfcec8", edgecolor=SURF, lw=1.5)
            if a >= 1:
                ax.text(a / 2, i, f"{a:.0f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            s = m[(m.model == model) & (m.ranking == meth) & (m.intervention == "denoise") & (m.budget == 20)]
            if len(s):
                ax.text(20.6, i, f"{s.value.iat[0]:.2f}", va="center", fontsize=8.5, color=INK)
        ax.text(20.6, -0.95, "rescue\nK = 20", fontsize=7.8, color=INK2, va="center")
        ax.set_xlim(0, 23.5)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_yticks(range(len(meths)))
        ax.set_yticklabels([STYLE[k][0] for k in meths] if c == 0 else [], fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xlabel("units in the method's top 20 (mean of 4 tasks)")
        style_axes(ax, "x")
    axs[1, 3].legend([Patch(color=RED), Patch(color=BLUE), Patch(color="#cfcec8")],
                     ["early site: layers 0-2, changed word", "final word, last 8 layers", "elsewhere"],
                     loc="lower right", fontsize=8, bbox_to_anchor=(1.0, -0.42))
    fig.suptitle("Where each method puts the early subject site", fontsize=12, fontweight="bold", y=0.995)
    fig.text(0.5, 0.945, "Top: rank of the highest early-site unit (dots = tasks, marker = median). "
             "Bottom: what fills each method's top 20, and the held-out rescue those 20 achieve.", ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.935))
    save(fig, "relp_moe_p9_cmp_early_rank.png")
    return pd.DataFrame(tab).T


# ----------------------------------------------------------------------------------------------------- 10 scatter
def fig_scatter():
    u = pd.read_parquet(AN / "cmp_units.parquet")
    meths = ["relp", "path_relp", "ig_inputs"]
    fig, axs = plt.subplots(len(MOE), 3, figsize=(12.5, 15.5))
    lt = 0.005
    for r, model in enumerate(MOE):
        s = u[u.model == model]
        x = s.exact / s.den
        for c, meth in enumerate(meths):
            ax = axs[r, c]
            y = s[meth] / s.den
            for site, col, sz, z in (("other", "#c9c8c2", 7, 2), ("final", BLUE, 14, 3), ("early", RED, 22, 4)):
                k = s.site == site
                ax.scatter(x[k], y[k], s=sz, color=col, alpha=0.75 if site != "other" else 0.5, linewidth=0, zorder=z)
            ax.set_xscale("symlog", linthresh=lt)
            ax.set_yscale("symlog", linthresh=lt)
            lim = (-0.3, 1.6)
            ax.set_xlim(*lim)
            ax.set_ylim(*lim)
            ax.plot([-1, 2], [-1, 2], color=INK2, lw=0.9, ls=(0, (3, 2)))
            ticks = [-0.1, 0, 0.01, 0.1, 1]
            ax.set_xticks(ticks)
            ax.set_xticklabels(["-0.1", "0", "0.01", "0.1", "1"])
            ax.set_yticks(ticks)
            ax.set_yticklabels(["-0.1", "0", "0.01", "0.1", "1"])
            style_axes(ax)
            if r == 0:
                ax.set_title(STYLE[meth][0])
            if c == 0:
                ax.set_ylabel(f"{MNAME[model]}\nmethod score / paired difference")
            if r == len(MOE) - 1:
                ax.set_xlabel("exact single-unit patch / paired difference")
    fig.legend([Line2D([], [], ls="none", marker="o", color=RED), Line2D([], [], ls="none", marker="o", color=BLUE),
                Line2D([], [], ls="none", marker="o", color="#c9c8c2"), Line2D([], [], color=INK2, ls=(0, (3, 2)))],
               ["early site: layers 0-2, changed word", "final word, last 8 layers", "elsewhere", "method = exact"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Every unit: exact single-unit patch (x) vs method score (y), 4 SVA tasks pooled, symmetric log axes",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.962, "Red points high up at x near 0 (Qwen3, 8x22B) = early units whose single patch does ~nothing but which IG "
             "scores high;\nred points far right (Mixtral L0E002) = one unit that does everything, which only IG scores near the diagonal.",
             ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.015, 1, 0.96))
    save(fig, "relp_moe_p9_cmp_scatter.png")


# ----------------------------------------------------------------------------------------------------- 11 path margins
def fig_path():
    sources = [("qwen3", "p9_path32"), ("mixtral", "p9_path32"), ("mixtral22", "p8_path"), ("olmoe", "p8_path"),
               ("qwen3_4b", "p8_path"), ("mistral7b", "p8_path")]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.6), sharey=True)
    rng = np.random.default_rng(0)
    tab = {}
    for ax, (model, sub) in zip(axs.ravel(), sources):
        dl = np.load(ROOT / f"results/relp_sva_moe/{model}/paper/simple/{sub}/scores_path.npz")["deltas"]
        S = dl.shape[0] - 1
        a = np.linspace(0, 1, S + 1)
        f = (dl - dl[0]) / (dl[-1] - dl[0])
        pick = rng.choice(f.shape[1], min(70, f.shape[1]), replace=False)
        for i in pick:
            ax.plot(a, f[:, i], color=GREEN, lw=0.6, alpha=0.25)
        med = np.median(f, 1)
        ax.plot(a, med, color=INK, lw=2.2, marker="o", ms=3)
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.9, ls=(0, (3, 2)))
        # where does the median cross one half?
        k = int(np.argmax(med >= 0.5))
        tab[MNAME[model]] = dict(steps=S, crossing=f"{a[k - 1]:.2f}-{a[k]:.2f}",
                                 share_jumping_in_one_step=float(np.mean(np.max(np.diff(f, axis=0), 0) > 0.5)))
        ax.set_title(f"{MNAME[model]}  ({S} steps)")
        ax.set_ylim(-0.25, 1.25)
        style_axes(ax)
    for ax in axs[1]:
        ax.set_xlabel("fraction of the way from B to A")
    for ax in axs[:, 0]:
        ax.set_ylabel("normalised F:  0 = value at B, 1 = value at A")
    fig.legend([Line2D([], [], color=GREEN, lw=0.8), Line2D([], [], color=INK, lw=2.2), Line2D([], [], color=INK2, ls=(0, (3, 2)))],
               ["one pair (70 random pairs)", "median over all pairs", "straight line (if F changed evenly along the path)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Why one-point methods miss the early site: along the input path the decision flips in one jump (SVA simple)",
                 fontsize=12, fontweight="bold", y=0.995)
    fig.text(0.5, 0.925, "x: the changed word's input embedding moved from the wrong sentence B (0) to the right sentence A (1); "
             "each point is a real forward pass. At B the curve is flat, so a gradient\ntaken there (one-point RelP / gradient) "
             "sees almost nothing; IG adds up the slopes along the whole path and so sees the jump.", ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    save(fig, "relp_moe_p9_cmp_path_margin.png")
    return pd.DataFrame(tab).T


# ----------------------------------------------------------------------------------------------------- 12 two IG kinds
def fig_igkinds(ab):
    tasks = ("simple", "nounpp")
    m = task_mean(ab, tasks)
    meths = ["exact", "relp", "ig_inputs_std", "ig_inputs", "ig_act"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.9), sharey=True)
    for ax, model in zip(axs, ("qwen3", "mixtral", "olmoe")):
        for meth in meths:
            s = m[(m.model == model) & (m.ranking == meth) & (m.intervention == "denoise") & m.budget.isin(BUDGETS)]
            if s.empty:
                continue
            lab, _, col, ls, mk, lw = STYLE[meth]
            ax.plot(s.budget, s.value, ls=ls, color=col, lw=lw, marker=mk, ms=4.5, markerfacecolor=col if ls == "-" else SURF)
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([str(b) for b in BUDGETS])
        ax.axhline(1, color=INK2, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(MNAME[model])
        ax.set_xlabel("K = units added back")
        style_axes(ax)
    axs[0].set_ylabel("rescue (held-out)")
    fig.legend([Line2D([], [], color=STYLE[k][2], ls=STYLE[k][3], lw=STYLE[k][5], marker=STYLE[k][4],
                       markerfacecolor=STYLE[k][2] if STYLE[k][3] == "-" else SURF) for k in meths],
               [STYLE[k][0] for k in meths], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Two kinds of IG: interpolate the input embedding vs each layer's own activation (SVA simple + nounpp)",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.905, "IG over activations: 5 steps on the first 60 discovery pairs (Qwen3, Mixtral), 10 steps on 100 (OLMoE); "
             "the others use all 300.", ha="center", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    save(fig, "relp_moe_p9_cmp_ig_kinds.png")


# ----------------------------------------------------------------------------------------------------- numbers for the text
def margins():
    """Raw held-out margins behind 'rescue at K = 20' (denoise): mean margin of B, of B with the K units from A, and of A."""
    out = []
    for model in MOE:
        for task in TASKS:
            f = ROOT / f"results/relp_sva_moe/{model}/paper/{task}/p9_addback/summary.json"
            for r in json.loads(f.read_text()):
                if r["split"] == "all" and r["intervention"] == "denoise" and r["budget"] == 20 and \
                        r["ranking"] in ("ig_inputs", "exact", "relp_B"):
                    out.append(dict(model=MNAME[model], task=task, ranking=r["ranking"], margin_B=r["margin_B"],
                                    margin_after=r["margin"], margin_A=r["margin_A"], rescue=r["normalized"]))
    d = pd.DataFrame(out)
    return d.groupby(["model", "ranking"])[["margin_B", "margin_after", "margin_A", "rescue"]].mean()


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ab = addback()
    fig_curves(ab, "denoise", "relp_moe_p9_cmp_rescue_curves.png")
    fig_curves(ab, "keep", "relp_moe_p9_cmp_faithfulness_curves.png")
    fig_curves(ab, "remove", "relp_moe_p9_cmp_completeness_curves.png")
    tab = fig_scoreboard(ab)
    fig_cost()
    fig_frontier(ab, "denoise", "relp_moe_p9_cmp_frontier_rescue.png")
    fig_frontier(ab, "keep", "relp_moe_p9_cmp_frontier_faithfulness.png")
    fig_frontier(ab, "remove", "relp_moe_p9_cmp_frontier_completeness.png")
    early = fig_early()
    ranks = fig_early_rank(ab)
    fig_scatter()
    path = fig_path()
    fig_igkinds(ab)
    c = pd.read_parquet(AN / "cmp_cost.parquet").groupby(["model", "method"]).seconds.mean().unstack()
    c.index = [MNAME[i] for i in c.index]
    lines = ["# Phase 9 method comparison: numbers behind the relp_moe_p9_cmp_* figures", "",
             "Generated by scripts/relp_moe_p9_cmp_figures.py (data: scripts/relp_moe_p9_cmp_data.py). Held-out SVA, mean of 4 tasks.", ""]
    for name, t in tab:
        lines += [f"## {name}", "", md(t), ""]
    lines += ["## Seconds per task (mean of 4 tasks)", "", md(c.round(0)), "",
              "## Early site: summed scores at layers 0-2 / exact whole-layer patch (mean of tasks)", "", md(early.round(3)), "",
              "## Rank of the best-ranked early-site unit (median of 4 tasks)", "", md(ranks), "",
              "## Margin along the input path (SVA simple)", "", md(path), "",
              "## Held-out margins behind rescue at K = 20 (logits, mean of 4 tasks)", "", md(margins().round(2)), ""]
    (ROOT / "results/tables/relp_moe_p9_cmp.md").write_text("\n".join(lines) + "\n")
    print("wrote results/tables/relp_moe_p9_cmp.md")


if __name__ == "__main__":
    main()
