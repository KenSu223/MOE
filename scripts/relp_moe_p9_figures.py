"""Phase 9 figures (CPU; style and palette of scripts/relp_moe_p8_figures.py). Writes results/figures/relp_moe_p9_<name>.png:
  rescue_curves   held-out rescue vs K under each ranking, mean of the 4 SVA tasks, one panel per model
  early_recovery  share of the exact early-site effect (layers 0-2 at the changed token, whole-layer patches) each method recovers
  noise_floor     SD of (repeat - original) single patches by layer band: MoE vs dense, bf16 vs fp32
  neurons         held-out rescue vs number of RelP-ranked neurons, dense vs MoE, mean of the 4 SVA tasks
  mixtral_layer0  whole layer-0 MoE output vs the best single layer-0 expert at the subject, Mixtral-8x7B vs 8x22B"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p8_data as D  # noqa: E402

FIG = ROOT / "results/figures"
BLUE, ORANGE, AQUA, VIOLET, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100"
INK, INK2, GRID, SURF, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#9a9994"
TASKS = ("simple", "nounpp", "rc", "within_rc")
NAME = {"qwen3": "Qwen3-30B-A3B (MoE)", "mixtral": "Mixtral-8x7B (MoE)", "olmoe": "OLMoE-1B-7B (MoE)",
        "mixtral22": "Mixtral-8x22B (MoE)", "qwen3_4b": "Qwen3-4B (dense)", "mistral7b": "Mistral-7B (dense)",
        "olmoe_fp32": "OLMoE-1B-7B, fp32"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 2})


def save(fig, name):
    fig.savefig(FIG / f"relp_moe_p9_{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def rescue_curves():
    f = ROOT / "results/relp_p9/analysis/addback_long.parquet"
    if not f.exists():
        return
    df = pd.read_parquet(f)
    df = df[(df.intervention == "denoise")]
    lines = [("relp_B", BLUE, "RelP", "-"), ("exact", ORANGE, "exhaustive single patches", "-"),
             ("ig_inputs_std", AQUA, "IG over the inputs", "-"), ("path_grad", AQUA, "interpolation only (router frozen)", ":"),
             ("ig_act", VIOLET, "IG over the activations", "-"), ("lu", YELLOW, "Lu's layer-first order", "-"),
             ("random", GREY, "random (matched)", "--")]
    models = [m for m in ("qwen3", "mixtral", "mixtral22", "olmoe", "qwen3_4b", "mistral7b") if m in set(df.model)]
    fig, axs = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.3), squeeze=False, sharey=True)
    for ax, m in zip(axs[0], models):
        x = df[df.model == m]
        nt = x.task.nunique()
        for rk, c, lab, ls in lines:
            xr = x[x.ranking == rk]
            if not len(xr):
                continue
            cnt = xr.groupby("budget").task.nunique()
            a = xr[xr.budget.isin(cnt[cnt == nt].index) & (xr.budget <= 200)].groupby("budget").value.mean()
            ax.plot(a.index, a.values, color=c, ls=ls, marker="o", ms=3, lw=1.6, label=lab)
        ax.set_xscale("log")
        ax.set_title(NAME[m], fontsize=9)
        ax.set_xlabel("expert-positions added back (K)")
        ax.set_ylim(-0.05, 1.05)
    axs[0, 0].set_ylabel("held-out rescue\n(share of the paired difference restored)")
    h, l = [], []
    for ax in axs[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8)
    fig.suptitle("Which ranking selects the units that matter? SVA, mean of 4 tasks, validation + test pairs", x=0.01, ha="left")
    save(fig, "rescue_curves")


def early_recovery():
    f = ROOT / "results/relp_p9/analysis/ig_metrics.parquet"
    if not f.exists():
        return
    R = pd.read_parquet(f)
    meth = [("relp", "RelP"), ("grad", "plain gradient"), ("path_grad", "interpolation only\n(router frozen)"),
            ("ig_inputs_std", "IG inputs\n(standard)"), ("ig_inputs", "IG inputs\n(path integral)"), ("ig_act", "IG activations")]
    models = [m for m in ("qwen3", "mixtral", "mixtral22", "qwen3_4b", "mistral7b") if m in set(R.model)]
    cols = [BLUE, GREY, AQUA, "#0f7a55", "#7fd6b3", VIOLET]
    fig, ax = plt.subplots(figsize=(1.6 * len(models) + 2.5, 3.4))
    w = 0.8 / len(meth)
    for k, ((mm, lab), c) in enumerate(zip(meth, cols)):
        vals = []
        for m in models:
            sc = "subset" if mm == "ig_act" else "all"
            v = R[(R.model == m) & (R.method == mm) & (R.scope == sc)].early_recovery
            vals.append(v.mean() if len(v) else np.nan)
        ax.bar(np.arange(len(models)) + (k - len(meth) / 2 + 0.5) * w, vals, width=w * 0.92, color=c, label=lab, zorder=3)
    ax.axhline(1, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(models)), [NAME[m] for m in models], fontsize=8)
    ax.set_ylabel("score sum / exact whole-layer effect\n(layers 0-2 at the changed token)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=7.5, ncol=6)
    ax.set_title("Early subject site: how much of the exact effect each method assigns (1 = all; mean of 4 SVA tasks)", loc="left")
    save(fig, "early_recovery")


def noise_floor():
    rows = []
    for m in ("qwen3", "qwen3_4b", "mixtral", "mistral7b", "olmoe", "olmoe_fp32", "mixtral22"):
        for task in ("simple", "nounpp"):
            d = D.task_dir(m, task)
            if not (d / "p8_noise").exists() or not (d / "patch_full").exists():
                continue
            try:
                a = D.patch_rows(d, "discovery", "denoise", "position", ["row", "layer", "pos", "effect"])
                b = D.patch_rows(d, "discovery", "denoise", "position", ["row", "layer", "pos", "effect"], sub="p8_noise")
            except Exception:
                continue
            j = a.merge(b, on=["row", "layer", "pos"], suffixes=("", "_rep"))
            L = int(j.layer.max()) + 1
            for band, sel in (("first half of layers", j.layer < L // 2), ("last 8 layers", j.layer >= L - 8)):
                dd = (j.effect_rep - j.effect)[sel]
                rows.append(dict(model=m, task=task, band=band, sd=float(dd.std())))
    if not rows:
        return
    T = pd.DataFrame(rows).groupby(["model", "band"]).sd.mean().unstack()
    order = [m for m in ("qwen3", "qwen3_4b", "mixtral22", "mixtral", "mistral7b", "olmoe", "olmoe_fp32") if m in T.index]
    T = T.loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for k, (band, c) in enumerate((("first half of layers", BLUE), ("last 8 layers", ORANGE))):
        ax.bar(np.arange(len(T)) + (k - 0.5) * 0.38, T[band].values, width=0.36, color=c, label=band, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(T)), [NAME[m] for m in T.index], fontsize=7.5, rotation=15, ha="right")
    ax.set_ylabel("SD of (repeat - original)\nwhole-layer patch, logits (log scale)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8, ncol=2)
    ax.set_title("Noise floor of exact patching: the same patch in another batch (simple + nounpp, 40 pairs)", loc="left")
    save(fig, "noise_floor")
    T.to_csv(ROOT / "results/tables/relp_moe_p9_noise_floor.csv")


def neurons():
    rows = []
    for m in ("qwen3_4b", "qwen3", "mistral7b", "mixtral", "olmoe"):
        for task in TASKS:
            fs = glob.glob(str(ROOT / f"results/relp_sva_moe/{m}/paper/{task}/validation/validation_neuron_zero/interventions.parquet")) + \
                 glob.glob(str(ROOT / f"results/relp_sva_moe/{m}/paper/{task}/test/test_neuron_zero/interventions.parquet"))
            if len(fs) < 2:
                continue
            iv = pd.concat([pd.read_parquet(f) for f in fs])
            iv = iv[(iv.intervention == "denoise") & (iv.ranking == "relp")]
            g = iv.groupby("budget")
            share = (g.margin.mean() - g.margin_B.mean()) / (g.margin_A.mean() - g.margin_B.mean())
            for k, v in share.items():
                rows.append(dict(model=m, task=task, budget=k, value=v))
    if not rows:
        return
    R = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    sty = {"qwen3_4b": (AQUA, "-"), "qwen3": (AQUA, "--"), "mistral7b": (ORANGE, "-"), "mixtral": (ORANGE, "--"), "olmoe": (VIOLET, "--")}
    for m, (c, ls) in sty.items():
        x = R[R.model == m]
        if not len(x):
            continue
        nt = x.task.nunique()
        a = x.groupby("budget").value.mean()
        ax.plot(a.index, a.values, color=c, ls=ls, marker="o", ms=3, lw=1.6, label=f"{NAME[m]} ({nt} tasks)")
    ax.set_xscale("log")
    ax.set_xlabel("neurons added back (RelP ranking)")
    ax.set_ylabel("held-out rescue")
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title("Neurons needed: dense (solid) vs MoE (dashed), SVA", loc="left")
    save(fig, "neurons")


def mixtral_layer0():
    rows = []
    for m in ("mixtral", "mixtral22"):
        for task in TASKS:
            d = D.task_dir(m, task)
            if not (d / "patch_full").exists():
                continue
            r0 = json.loads(open(ROOT / f"data/relp_sva/{m}_paper_v1/{task}/discovery.jsonl").readline())
            s = max(r0["changed_positions"])
            px = D.exact_means(d, kind="position")
            ex = D.exact_means(d)
            rows.append(dict(model=m, task=task, layer=float(px[(px.layer == 0) & (px.pos == s)]["mean"].sum()),
                             best=float(ex[(ex.layer == 0) & (ex.pos == s)]["mean"].max())))
    if not rows:
        return
    R = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.1), sharey=True)
    for ax, m in zip(axs, ("mixtral", "mixtral22")):
        x = R[R.model == m].set_index("task").reindex(list(TASKS))
        ax.bar(np.arange(4) - 0.2, x.layer.values, width=0.38, color=BLUE, label="whole layer-0 MoE output", zorder=3)
        ax.bar(np.arange(4) + 0.2, x.best.values, width=0.38, color=ORANGE, label="best single layer-0 expert", zorder=3)
        ax.set_xticks(np.arange(4), list(TASKS))
        ax.set_title(NAME[m], fontsize=9)
    axs[0].set_ylabel("exact rescue at the changed token\n(logits)")
    axs[0].legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Layer 0 at the SVA subject: one expert (8x7B) vs several experts together (8x22B)", x=0.01, ha="left", y=1.04)
    save(fig, "mixtral_layer0")


if __name__ == "__main__":
    for fn in (rescue_curves, early_recovery, noise_floor, neurons, mixtral_layer0):
        try:
            fn()
        except Exception as e:      # one failing figure must not block the others
            print("FAILED", fn.__name__, type(e).__name__, e)


def map_heatmap():
    """Unit x task matrix of normalised exact effects (each task's own grid) for the units in the top 20 of >= 3 tasks."""
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#c13332"])
    order = ["simple", "nounpp", "rc", "within_rc", "counterfact", "twohop", "l_ioi", "l_bind", "l_ant", "l_prop", "l_ind",
             "e3_e2a", "e1_e2a", "e3_a2e", "e1_a2e", "e3p3_a2e"]
    lab = {"simple": "SVA simple", "nounpp": "SVA nounpp", "rc": "SVA rc", "within_rc": "SVA within_rc", "counterfact": "CounterFact",
           "twohop": "two-hop", "l_ioi": "IOI", "l_bind": "binding", "l_ant": "antonym", "l_prop": "property", "l_ind": "induction",
           "e3_e2a": "Wino e->a", "e1_e2a": "Wino e->a stated", "e3_a2e": "Wino a->e", "e1_a2e": "Wino a->e stated", "e3p3_a2e": "Wino a->e P3"}
    U = pd.read_parquet(ROOT / "results/relp_p9/analysis/map_units.parquet")
    models = [m for m in ("qwen3", "mixtral", "olmoe") if m in set(U.model)]
    fig, axs = plt.subplots(1, len(models), figsize=(6.0 * len(models), 7.4), squeeze=False)
    fig.subplots_adjust(wspace=0.75)
    for ax, m in zip(axs[0], models):
        x = U[(U.model == m) & U.rank_ok]
        tasks = [t for t in order if t in set(x.task)]
        tops = {}
        for t in tasks:
            g = x[x.task == t]
            for k in g.reindex(g.exact.abs().sort_values(ascending=False).index).head(20)[["layer", "role", "expert"]].itertuples(index=False):
                tops[tuple(k)] = tops.get(tuple(k), 0) + 1
        keep = sorted([k for k, c in tops.items() if c >= 3], key=lambda k: (-tops[k], k))[:30]
        M = U[U.model == m].set_index(["layer", "role", "expert", "task"]).norm.unstack("task")
        M = M.reindex(keep)[tasks].fillna(0.0)
        vmax = max(0.05, float(np.nanpercentile(np.abs(M.values), 98)))
        im = ax.imshow(M.values, cmap=DIV, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")   # blue = against, red = restores
        ax.set_yticks(range(len(keep)), [f"L{l}{'S' if r == 0 else 'F'}E{e:03d} ({tops[(l, r, e)]})" for l, r, e in keep], fontsize=7)
        ax.set_xticks(range(len(tasks)), [lab[t] for t in tasks], rotation=60, ha="right", fontsize=7)
        ax.grid(False)
        ax.set_title(f"{NAME[m]}: units in the top 20 of >= 3 tasks", fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label("exact effect / paired difference", fontsize=7)
    fig.suptitle("Which experts serve which tasks (red = restores the answer, blue = writes against it; (n) = tasks with the unit in their top 20)",
                 x=0.01, ha="left", fontsize=9)
    save(fig, "map_heatmap")
