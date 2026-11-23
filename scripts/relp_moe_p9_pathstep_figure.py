#!/usr/bin/env python3
"""Figure for scripts/relp_moe_p9_pathstep_cpu.py: how the step along the input path builds up over depth (dense Qwen3-4B
and Mistral-7B, fp32 CPU, 33 points, 40 discovery pairs per SVA task).
  A, B  one typical nounpp pair per model: progress (0 = B sentence, 1 = A sentence) of the residual stream at the subject
        position after selected layers, and of the metric F
  C     sharpness by depth: share of the total progress made in the steepest eighth of the path (linear = 0.125, a perfect
        step = 1), median over pairs, mean over the 4 tasks; residual at the subject position; F at the right edge
Output: results/figures/relp_moe_p9_pathstep.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAMP = ["#b7d3f6", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # sequential blue, light = shallow
CAT = {"qwen3_4b": ("#2a78d6", "o", "-"), "mistral7b": ("#eb6834", "s", "--")}
NAME = {"qwen3_4b": "Qwen3-4B (dense)", "mistral7b": "Mistral-7B (dense)"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e3"
AL = np.linspace(0, 1, 33)


def sharp(P):
    seg = np.diff(P, axis=1)
    return np.lib.stride_tricks.sliding_window_view(seg, 4, axis=1).sum(-1).max(1)


def load(model):
    df = pd.read_parquet(ROOT / f"results/relp_p9/analysis/pathstep_{model}.parquet")
    df["P"] = list(np.stack(df.progress.values))
    df["win8"] = sharp(np.stack(df.P.values))
    return df


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, model in zip(axs[:2], ("qwen3_4b", "mistral7b")):
        df = load(model)
        L = int(df.layer.max())
        m = df[(df.task == "nounpp") & (df.quantity == "margin")]
        med = m.win8.median()
        pair = int(m.iloc[(m.win8 - med).abs().argsort().iloc[0]].pair)
        layers = [-1, 0, L // 4, L // 2, 3 * L // 4, L]
        for c, l in zip(RAMP, layers):
            r = df[(df.task == "nounpp") & (df.pair == pair) & (df.quantity == "resid") & (df.site == "subject") & (df.layer == l)]
            lab = "input embedding" if l == -1 else f"after layer {l}"
            ax.plot(AL, r.P.iloc[0], color=c, lw=2, label=lab)
        ax.plot(AL, m[m.pair == pair].P.iloc[0], color=INK, lw=2.4, ls="--", label="F = logit(answer) - logit(foil)")
        ax.set_title(f"{NAME[model]}, one nounpp pair\nresidual at the changed word, by depth", fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("position on the path  (0 = B sentence, 1 = A sentence)", fontsize=9.5, color=INK)
        ax.set_ylabel("progress from B to A", fontsize=9.5, color=INK)
        ax.set_ylim(-0.08, 1.08)
        style(ax)
        ax.legend(fontsize=8.3, frameon=False, loc="upper left")
    ax = axs[2]
    for model in ("qwen3_4b", "mistral7b"):
        df = load(model)
        L = int(df.layer.max())
        s = (df[(df.quantity == "resid") & (df.site == "subject")].groupby(["task", "layer"]).win8.median()
             .groupby("layer").mean())
        x = (s.index.values + 1) / (L + 1)
        col, mk, ls = CAT[model]
        ax.plot(x, s.values, color=col, ls=ls, lw=2, marker=mk, ms=4, markevery=4)
        fm = df[df.quantity == "margin"].groupby("task").win8.median().mean()
        ax.plot([1.06], [fm], marker=mk, ms=9, color=col, mec="white", mew=1.5, clip_on=False)
        ax.text(*((0.02, 0.51) if model == "qwen3_4b" else (0.40, 0.24)), NAME[model], fontsize=9.5, color=col, fontweight="bold")
    ax.axhline(0.125, color=MUTED, lw=1.2, ls=":")
    ax.text(0.98, 0.085, "straight line (no step) = 0.125", fontsize=8.5, color=MUTED, ha="right")
    ax.text(1.06, 1.01, "F\n(metric)", fontsize=8.5, color=INK, ha="center", va="top")
    ax.set_xlim(-0.02, 1.1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("depth  (0 = input embedding, 1 = last layer)", fontsize=9.5, color=INK)
    ax.set_ylabel("share of the change made in the steepest 1/8 of the path", fontsize=9.5, color=INK)
    ax.set_title("Sharpness by depth (residual at the changed word;\nmedian over 40 pairs, mean of 4 tasks; 1 = perfect step)",
                 fontsize=10.5, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    out = ROOT / "results/figures/relp_moe_p9_pathstep.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
