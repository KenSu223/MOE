#!/usr/bin/env python3
"""Phase 11, agent p11-theory: CPU analyses A2, A5, A6, A7 (docs/relp_moe_phase11_plan.md section 7). .venv-analysis.

  a2   Harsanyi spectrum of every X8 early site (results/relp_sva_moe/<model>/paper/<task>/p10_x8, qwen3 also p10_x8sub):
       per pair the Harsanyi dividends d_T (Moebius transform of v), signed / absolute mass by interaction order, a parametric
       bf16-noise bootstrap, minimal set sizes, classes by stated criteria, relation to the one-unit predictor (largest share of
       the residual A - B difference written by one unit at layer 0; results/relp_p10/early/probe_*_experts.parquet, dense: X5)
  a5   boundary of IG = Shapley from the X5 path states (results/relp_p11/theory/path/<model>)
  a6   which units each IG moves together (results/relp_p10/shapley/x8_units.parquet)
  a7   discussion-hypothesis checks
Outputs: results/relp_p11/theory/*.parquet, results/tables/relp_moe_p11_theory_<item>.md, results/figures/relp_moe_p11_theory_<item>*.png
Usage: python scripts/relp_p11_theory_analyze.py a2|a5|a6|a7
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/relp_sva_moe"
OUT = ROOT / "results/relp_p11/theory"
TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"
TASKS = ("simple", "nounpp", "rc", "within_rc")
MODELS = ["mixtral", "mixtral22", "qwen3", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b"]
LABEL = {"qwen3": "Qwen3-30B-A3B", "qwen3sub": "Qwen3-30B-A3B (8-unit sub-game)", "mixtral": "Mixtral-8x7B",
         "mixtral22": "Mixtral-8x22B", "olmoe": "OLMoE-1B-7B", "qwen3_4b": "Qwen3-4B (dense)", "mistral7b": "Mistral-7B (dense)",
         "llama31_8b": "Llama-3.1-8B (dense)"}


# ----------------------------------------------------------------------------------------------------------------------
# game helpers
# ----------------------------------------------------------------------------------------------------------------------
def popcount(x):
    x = np.asarray(x, dtype=np.int64)
    c = np.zeros_like(x)
    while np.any(x):
        c += x & 1
        x = x >> 1
    return c


def moebius(v: np.ndarray, n: int) -> np.ndarray:
    """Harsanyi dividends d[T] = sum_{S subset T} (-1)^{|T|-|S|} v[S] (fast subset transform). v [..., 2^n]."""
    d = np.array(v, dtype=np.float64, copy=True)
    idx = np.arange(1 << n)
    for i in range(n):
        b = 1 << i
        hi = idx[(idx & b) != 0]
        d[..., hi] -= d[..., hi ^ b]
    return d


def shapley_from_dividends(d: np.ndarray, n: int) -> np.ndarray:
    idx = np.arange(1 << n)
    sz = popcount(idx)
    out = np.zeros(n)
    for i in range(n):
        m = (idx & (1 << i)) != 0
        out[i] = (d[m] / sz[m]).sum()
    return out


def load_game(model: str, task: str, sub: str = "p10_x8"):
    xdir = RES / model / "paper" / task / sub
    if not (xdir / "run_meta.json").exists():
        return None
    if json.loads((xdir / "run_meta.json").read_text()).get("status") != "complete":
        return None
    return (pd.read_parquet(xdir / "subsets.parquet"), pd.read_parquet(xdir / "units.parquet"),
            pd.read_parquet(xdir / "cases.parquet"))


def noise_eps(model: str) -> float:
    """bf16 noise scale of one subset value: SD of (Phase-7 exhaustive single patch - X8 single patch) / sqrt(2) over all X8
    units of the model (two batch compositions of the same intervention). An upper bound on the within-pass noise."""
    U = pd.read_parquet(ROOT / "results/relp_p10/shapley/x8_units.parquet")
    g = U[(U.model == model)].dropna(subset=["single", "single_own"])
    if len(g) < 10:
        return float("nan")
    return float((g.single - g.single_own).std() / math.sqrt(2))


# ----------------------------------------------------------------------------------------------------------------------
# A2
# ----------------------------------------------------------------------------------------------------------------------
def a2_pairs(n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    cells = [(m, t, "p10_x8", m) for m in MODELS for t in TASKS] + [("qwen3", t, "p10_x8sub", "qwen3sub") for t in TASKS]
    eps_cache = {}
    for model, task, sub, label in cells:
        g = load_game(model, task, sub)
        if g is None:
            continue
        sub_df, units, cases = g
        if model not in eps_cache:
            eps_cache[model] = noise_eps(model)
        eps = eps_cache[model]
        for i in range(len(cases)):
            u = units[units.pair == i].sort_values("unit")
            nu = len(u)
            full = (1 << nu) - 1
            s = sub_df[sub_df.pair == i]
            v = dict(zip(s["mask"].astype(np.int64).tolist(), s["margin"].astype(np.float64).tolist()))
            v0 = v[0]
            val = {k: x - v0 for k, x in v.items()}
            vN = val[full]
            D = float(cases.margin_A[i] - cases.margin_B[i])
            exact = cases["mode"][i] == "exact"
            singles = np.array([val[1 << x] for x in range(nu)])
            pairs = np.array([val[(1 << x) | (1 << y)] - val[1 << x] - val[1 << y] for x in range(nu) for y in range(x + 1, nu)])
            loo = np.array([vN - val[full & ~(1 << x)] for x in range(nu)])
            r = dict(model=label, base_model=model, task=task, pair=i, mode="exact" if exact else "sampled", n_units=nu, D=D, vN=vN,
                     site_share=vN / D if D else np.nan, s1=singles.sum() / vN, s2=pairs.sum() / vN,
                     s3p=1 - (singles.sum() + pairs.sum()) / vN, max_single=singles.max() / vN, sum_loo=loo.sum() / vN,
                     eps=eps, layer0_units=int((u.layer == 0).sum()))
            # one-unit predictor inputs: which unit has the largest single / Shapley
            if exact:
                tab = np.array([val[mk] for mk in range(1 << nu)])
                d = moebius(tab, nu)
                sz = popcount(np.arange(1 << nu))
                tot_abs = np.abs(d[1:]).sum()
                for k in range(1, 4):
                    r[f"sign_o{k}"] = d[sz == k].sum() / vN
                    r[f"abs_o{k}"] = np.abs(d[sz == k]).sum() / tot_abs
                r["sign_o4p"] = d[sz >= 4].sum() / vN
                r["abs_o4p"] = np.abs(d[sz >= 4]).sum() / tot_abs
                r["mean_order_abs"] = float((sz[1:] * np.abs(d[1:])).sum() / tot_abs)
                r["interaction_abs"] = float(np.abs(d[sz >= 2]).sum() / tot_abs)
                # largest single dividend of order >= 2 (e.g. the AND term of a unanimity game)
                hi = np.flatnonzero(sz >= 2)
                j = hi[np.argmax(np.abs(d[hi]))] if len(hi) else 0
                r["top_div_order"] = int(sz[j]) if len(hi) else 0
                r["top_div_share"] = float(d[j] / vN) if len(hi) else 0.0
                # best-K and minimal coalition sizes
                bestk = np.array([tab[sz == k].max() for k in range(nu + 1)])
                for q in (0.5, 0.8):
                    ok = np.flatnonzero(bestk >= q * vN)
                    r[f"k{int(q * 100)}"] = int(ok[0]) if len(ok) else nu + 1
                r["best3"] = bestk[min(3, nu)] / vN
                # parametric noise bootstrap: iid N(0, eps^2) on every margin(S) (incl. the empty set)
                if np.isfinite(eps) and n_boot:
                    noise = rng.normal(0.0, eps, size=(n_boot, 1 << nu))
                    tb = tab[None] + noise - noise[:, :1]
                    db = moebius(tb, nu)
                    dn = moebius(noise - noise[:, :1], nu)                        # pure-noise dividends
                    for k in (1, 2, 3):
                        r[f"sign_o{k}_sd"] = float((db[:, sz == k].sum(1) / vN).std())
                    r["sign_o4p_sd"] = float((db[:, sz >= 4].sum(1) / vN).std())
                    r["interaction_abs_noise"] = float(np.mean(np.abs(dn[:, sz >= 2]).sum(1) /
                                                               np.maximum(np.abs(db[:, 1:]).sum(1), 1e-12)))
                    r["abs_hi_noise_logits"] = float(np.mean(np.abs(dn[:, sz >= 2]).sum(1)))
                    r["abs_hi_logits"] = float(np.abs(d[sz >= 2]).sum())
            rows.append(r)
    P = pd.DataFrame(rows)
    P["cls"] = P.apply(classify, axis=1)
    return P


def classify(r) -> str:
    """Stated criteria (per pair). Order of the tests matters."""
    if not np.isfinite(r.site_share) or r.site_share < 0.2:
        return "none"                    # the site carries < 20 % of the paired difference
    if r.max_single >= 0.8:
        return "one-unit"                # one unit's patch alone reaches 80 % of the joint effect
    if 0.8 <= r.s1 <= 1.2:
        return "additive"                # singles sum to 80-120 % of the joint effect, no single unit dominant
    if r.s1 < 0.5:
        return "threshold"               # interaction terms carry more than half of the joint effect
    if r.s1 > 1.2:
        return "redundant"               # singles over-count (OR-like)
    return "mixed"                       # 0.5 <= s1 < 0.8


def predictor_table() -> pd.DataFrame:
    """Per (model, task, pair): largest share of the residual A - B difference after layer 0 written by one layer-0 unit
    (projection <dc_u, dh0> / |dh0|^2), from the Phase-10 early probe (MoE) or the X5 base rows (dense, = the layer-0 MLP)."""
    out = []
    for model in ("mixtral", "mixtral22", "qwen3", "olmoe"):
        f = ROOT / f"results/relp_p10/early/probe_{model}_experts.parquet"
        if not f.exists():
            continue
        e = pd.read_parquet(f)
        e = e[e.layer == 0]
        top = e.groupby(["task", "row"]).share_dh.max().rename("top_share_dh0").reset_index()
        top["model"] = model
        out.append(top.rename(columns={"row": "pair"}))
    for model in ("qwen3_4b", "mistral7b", "llama31_8b"):
        pdir = OUT / "path" / model
        for task in TASKS:
            f = pdir / f"{task}_resid.npz"
            if not f.exists():
                continue
            z = np.load(f)
            dh0 = z["emb"] + z["attn0"] + z["moe0"]
            sh = (z["moe0"] * dh0).sum(1) / np.maximum((dh0 * dh0).sum(1), 1e-12)
            out.append(pd.DataFrame(dict(task=task, pair=np.arange(len(sh)), top_share_dh0=sh, model=model)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run_a2():
    from scipy.stats import spearmanr
    P = a2_pairs()
    pred = predictor_table()
    if len(pred):
        P = P.merge(pred.rename(columns={"model": "base_model"}), on=["base_model", "task", "pair"], how="left")
    OUT.mkdir(parents=True, exist_ok=True)
    P.to_parquet(OUT / "a2_pairs.parquet", index=False)
    L = ["# A2: Harsanyi spectrum of the early sites (Phase 11, agent p11-theory)\n",
         "Generated by `scripts/relp_p11_theory_analyze.py a2` from the X8 subset values (`results/relp_sva_moe/<model>/paper/<task>/"
         "p10_x8/subsets.parquet`; Qwen3 also the exact 8-unit sub-game `p10_x8sub`). Game per pair: players = units at the changed "
         "token in layers 0-2, v(S) = F(B with S patched from A) - F(B). Harsanyi dividends d_T = sum over S in T of "
         "(-1)^{|T|-|S|} v(S); v(N) = sum_T d_T. Signed shares: sum of the dividends of one order / v(N) (order 1 = sum of single "
         "patches; order 2 = sum of pairwise synergies v(ij) - v(i) - v(j)); for sampled games (Qwen3 28-unit, OLMoE) orders 1 and "
         "2 are exact and 'order >= 3' is the remainder. Absolute shares: |d_T| mass of one order / total |d| mass (exhaustive only). "
         "Ratios are means over pairs unless stated. eps = bf16 noise of one subset value (SD of the Phase-7 vs X8 single patch / "
         "sqrt 2); 'noise' columns = the same statistic computed from pure N(0, eps^2) noise on every subset value (200 draws).\n"]
    # cell table
    L.append("## 1. Spectrum per model (pairs pooled over the four SVA tasks; 40 pairs per task)\n")
    L.append("| model | pairs | units / pair | v(N) / D | order 1 (singles) | order 2 | order >= 3 | |d| mass at order >= 2 "
             "(noise-only) | mean order (by |d|) | k50 / k80 (median) | best 3-set / v(N) | eps (logits) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    order = ["mixtral", "qwen3_4b", "llama31_8b", "mistral7b", "mixtral22", "qwen3sub", "qwen3", "olmoe"]
    for m in order:
        g = P[P.model == m]
        if g.empty:
            continue
        ex = g[g["mode"] == "exact"]
        rs = lambda c: f"{g[c].median():.2f}"  # noqa: E731
        absm = f"{ex.interaction_abs.mean():.2f} ({ex.interaction_abs_noise.mean():.2f})" if len(ex) and "interaction_abs" in ex else "-"
        mo = f"{ex.mean_order_abs.mean():.2f}" if len(ex) else "-"
        kk = f"{ex.k50.median():.0f} / {ex.k80.median():.0f}" if len(ex) else "-"
        b3 = f"{(ex.best3 * ex.vN).sum() / ex.vN.sum():.2f}" if len(ex) else "-"
        sw = lambda c: f"{(g[c] * g.vN).sum() / g.vN.sum():+.2f}"  # noqa: E731  (ratio of sums)
        L.append(f"| {LABEL[m]} | {len(g)} | {g.n_units.mean():.1f} | {g.vN.sum() / g.D.sum():.2f} | {sw('s1')} | {sw('s2')} | "
                 f"{sw('s3p')} | {absm} | {mo} | {kk} | {b3} | {g.eps.iloc[0]:.3f} |")
    L.append("\nOrder shares are ratios of sums over pairs (sum over pairs of the order's dividends / sum of v(N)).\n")
    # exhaustive: orders 1, 2, 3, >= 4 with noise SD
    L.append("## 2. Exhaustive games: signed share by order (ratio of sums; in brackets the mean noise SD of a pair's share)\n")
    L.append("| model | task | order 1 | order 2 | order 3 | order >= 4 | largest higher-order dividend: order (median), share of v(N) (median) |")
    L.append("|---|---|---|---|---|---|---|")
    for m in order:
        for t in TASKS:
            g = P[(P.model == m) & (P.task == t) & (P["mode"] == "exact")]
            if g.empty:
                continue
            c = []
            for k in ("o1", "o2", "o3", "o4p"):
                sd = g.get(f"sign_{k}_sd")
                c.append(f"{(g[f'sign_{k}'] * g.vN).sum() / g.vN.sum():+.2f} ({sd.mean():.2f})" if sd is not None else "-")
            L.append(f"| {LABEL[m]} | {t} | " + " | ".join(c) + f" | {g.top_div_order.median():.0f}, {g.top_div_share.median():+.2f} |")
    # classes
    L.append("\n## 3. Classes by stated criteria (share of pairs)\n")
    L.append("Per pair, in this order: **none** v(N) / D < 0.2; **one-unit** the best single patch >= 0.8 v(N); **additive** sum of "
             "singles 0.8-1.2 v(N); **threshold** sum of singles < 0.5 v(N) (interaction terms carry more than half); **redundant** "
             "sum of singles > 1.2 v(N); **mixed** otherwise (0.5-0.8).\n")
    cls = ["one-unit", "additive", "mixed", "threshold", "redundant", "none"]
    L.append("| model | " + " | ".join(cls) + " | majority class |")
    L.append("|---|" + "---|" * (len(cls) + 1))
    for m in order:
        g = P[P.model == m]
        if g.empty:
            continue
        fr = g.cls.value_counts(normalize=True)
        L.append(f"| {LABEL[m]} | " + " | ".join(f"{fr.get(c, 0):.2f}" for c in cls) + f" | {fr.idxmax()} |")
    L.append("\nPer task (majority class, share):\n")
    for m in order:
        s = []
        for t in TASKS:
            g = P[(P.model == m) & (P.task == t)]
            if len(g):
                fr = g.cls.value_counts(normalize=True)
                s.append(f"{t} {fr.idxmax()} {fr.max():.2f}")
        if s:
            L.append(f"- {LABEL[m]}: " + "; ".join(s))
    # predictor
    if "top_share_dh0" in P.columns:
        L.append("\n## 4. The one-unit predictor: largest share of the residual difference after layer 0 written by one unit\n")
        L.append("Projection <dc_u, dh0> / |dh0|^2 of the largest layer-0 unit (MoE: Phase-10 early probe; dense: the layer-0 MLP, X5 "
                 "base rows). Spearman over pairs with the best single patch / v(N) and with the order-1 share; pairs with v(N) / D >= 0.2.\n")
        L.append("| model | pairs | median top share | Spearman (top share, best single / v(N)) | Spearman (top share, order-1 share) |")
        L.append("|---|---|---|---|---|")
        Q = P[(P.site_share >= 0.2) & P.top_share_dh0.notna() & (P.model != "qwen3sub")]
        for m in order + ["all"]:
            g = Q if m == "all" else Q[Q.model == m]
            if len(g) < 5:
                continue
            r1 = spearmanr(g.top_share_dh0, g.max_single.clip(-1, 2)).correlation
            r2 = spearmanr(g.top_share_dh0, g.s1.clip(-1, 2)).correlation
            L.append(f"| {LABEL.get(m, 'all models')} | {len(g)} | {g.top_share_dh0.median():.2f} | {r1:+.2f} | {r2:+.2f} |")
        # threshold rule
        L.append("\nRule check: a pair is called 'one-unit' by the predictor when the top share >= t. Agreement with the game's class "
                 "(one-unit vs not), pairs with a site:\n")
        for t_ in (0.3, 0.4, 0.5):
            pr = Q.top_share_dh0 >= t_
            tr = Q.cls == "one-unit"
            L.append(f"- t = {t_}: accuracy {np.mean(pr == tr):.2f} (predicted one-unit {pr.mean():.2f}, true {tr.mean():.2f})")
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "relp_moe_p11_theory_a2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    a2_figure(P)


def a2_figure(P):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["mixtral", "qwen3_4b", "llama31_8b", "mistral7b", "mixtral22", "qwen3sub", "qwen3", "olmoe"]
    order = [m for m in order if m in set(P.model)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    ax = axes[0]
    cols = {"s1": "#4C72B0", "s2": "#DD8452", "s3p": "#55A868"}
    names = {"s1": "order 1 (singles)", "s2": "order 2", "s3p": "order >= 3"}
    order1 = [m for m in order if m != "olmoe"]          # OLMoE has no site (v(N) ~ 0): its shares are noise
    x = np.arange(len(order1))
    pos_b = np.zeros(len(order1))
    neg_b = np.zeros(len(order1))
    for k in ("s1", "s2", "s3p"):
        vals = np.array([(P[P.model == m][k] * P[P.model == m].vN).sum() / P[P.model == m].vN.sum() for m in order1])
        bot = np.where(vals >= 0, pos_b, neg_b)
        ax.bar(x, vals, bottom=bot, color=cols[k], label=names[k])
        pos_b += np.clip(vals, 0, None)
        neg_b += np.clip(vals, None, 0)
    ax.axhline(1, color="grey", lw=0.6, ls="--")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[m] for m in order1], fontsize=6, rotation=35, ha="right")
    ax.set_ylabel("share of the joint effect v(N)")
    ax.set_title("Harsanyi mass by interaction order (signed)", fontsize=9)
    ax.legend(fontsize=7)
    # class shares
    ax = axes[1]
    cls = ["one-unit", "additive", "mixed", "threshold", "redundant", "none"]
    cc = ["#4C72B0", "#8172B3", "#937860", "#C44E52", "#DA8BC3", "#BBBBBB"]
    x = np.arange(len(order))
    bot = np.zeros(len(order))
    for c, col in zip(cls, cc):
        vals = np.array([(P[P.model == m].cls == c).mean() for m in order])
        ax.bar(x, vals, bottom=bot, color=col, label=c)
        bot += vals
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[m] for m in order], fontsize=6, rotation=35, ha="right")
    ax.set_ylabel("share of pairs")
    ax.set_title("Class of each pair's early site (stated criteria)", fontsize=9)
    ax.legend(fontsize=6, ncol=2)
    ax = axes[2]
    if "top_share_dh0" in P.columns:
        Q = P[(P.site_share >= 0.2) & P.top_share_dh0.notna() & (P.model != "qwen3sub")]
        for m in order:
            g = Q[Q.model == m]
            if len(g):
                ax.scatter(g.top_share_dh0, g.max_single.clip(-0.2, 1.3), s=7, alpha=0.6, label=LABEL[m])
        ax.set_xlabel("largest share of the layer-0 residual difference written by one unit")
        ax.set_ylabel("best single patch / v(N)")
        ax.axhline(0.8, color="grey", lw=0.5, ls="--")
        ax.legend(fontsize=6)
        ax.set_title("One-unit predictor vs the game", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "relp_moe_p11_theory_a2.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# A5
# ----------------------------------------------------------------------------------------------------------------------
def crossing(alpha: np.ndarray, p: np.ndarray, level: float = 0.5) -> float:
    """First alpha at which p reaches level (linear interpolation between grid points); 1.0 if never (it is 1 at the end)."""
    for j in range(1, len(p)):
        if p[j] >= level:
            if p[j] == p[j - 1]:
                return float(alpha[j])
            t = (level - p[j - 1]) / (p[j] - p[j - 1])
            return float(alpha[j - 1] + np.clip(t, 0, 1) * (alpha[j] - alpha[j - 1]))
    return 1.0


class Multilinear:
    """Owen's multilinear extension f(x) = sum_S v(S) prod_{i in S} x_i prod_{i not in S} (1 - x_i) of an exhaustive game."""

    def __init__(self, tab: np.ndarray, n: int):
        self.v, self.n = np.asarray(tab, float), n
        self.bits = ((np.arange(1 << n)[:, None] >> np.arange(n)[None]) & 1).astype(bool)      # [2^n, n]

    def f(self, X: np.ndarray) -> np.ndarray:
        """X [m, n] -> f [m]."""
        W = np.where(self.bits[None], X[:, None, :], 1 - X[:, None, :]).prod(-1)              # [m, 2^n]
        return W @ self.v

    def grad(self, X: np.ndarray) -> np.ndarray:
        """exact partial derivatives (f is affine in each coordinate): f(x_u = 1) - f(x_u = 0). [m, n]."""
        m, n = X.shape
        out = np.zeros((m, n))
        for u in range(n):
            X1, X0 = X.copy(), X.copy()
            X1[:, u], X0[:, u] = 1.0, 0.0
            out[:, u] = self.f(X1) - self.f(X0)
        return out

    def path_value(self, X: np.ndarray, nodes: int = 8) -> np.ndarray:
        """a_u = int grad_u f(x(t)) dx_u(t) along the piecewise-linear path through the rows of X (Gauss-Legendre per
        segment, exact for polynomial degree <= 2 * nodes - 1 >= n - 1)."""
        gl_x, gl_w = np.polynomial.legendre.leggauss(nodes)
        t, w = (gl_x + 1) / 2, gl_w / 2
        a = np.zeros(self.n)
        for j in range(len(X) - 1):
            d = X[j + 1] - X[j]
            pts = X[j][None] + t[:, None] * d[None]
            a += (w[:, None] * self.grad(pts)).sum(0) * d
        return a


def run_a5():
    from scipy.stats import spearmanr
    U8 = pd.read_parquet(ROOT / "results/relp_p10/shapley/x8_units.parquet")
    P2 = pd.read_parquet(OUT / "a2_pairs.parquet")
    cls = {(r.base_model, r.task, r.pair): r.cls for r in P2[P2.model != "qwen3sub"].itertuples()}
    pair_rows, unit_rows, path_rows = [], [], []
    for model in MODELS:
        pdir = OUT / "path" / model
        if not (pdir / "run_meta.json").exists():
            continue
        for task in TASKS:
            if not (pdir / f"{task}_curves.parquet").exists():
                continue
            cur = pd.read_parquet(pdir / f"{task}_curves.parquet")
            mz = np.load(pdir / f"{task}_margin.npz")
            mpath = mz["path"]                                                      # [K + 1, n]
            g8 = load_game(model, task)
            sub_df, units, cases = g8
            uu = U8[(U8.model == model) & (U8.task == task)]
            for i in range(len(cases)):
                c = cur[cur.pair == i]
                u8 = uu[uu.pair == i].sort_values("unit")
                nu = len(u8)
                K = int(c.step.max())
                alpha = np.arange(K + 1) / K
                Pm = c.pivot(index="unit", columns="step", values="p").sort_index().values           # [n, K + 1]
                Rt = c.pivot(index="unit", columns="step", values="routed").sort_index().values.astype(bool)
                Off = c.pivot(index="unit", columns="step", values="off").sort_index().values
                a50 = np.array([crossing(alpha, Pm[u]) for u in range(nu)])
                phi = u8.shapley.values
                vN = float(u8.vN.iloc[0])
                exact = cases["mode"][i] == "exact"
                # monotonicity of each unit's progress; routing switches along the path
                nonmono = np.array([np.max(np.maximum.accumulate(Pm[u]) - Pm[u]) for u in range(nu)])
                nswitch = (Rt[:, 1:] != Rt[:, :-1]).sum(1)
                wts = np.abs(phi)
                big = wts >= 0.05 * abs(vN) if vN else np.ones(nu, bool)
                wm = (wts * a50).sum() / max(wts.sum(), 1e-12)
                sd_w = math.sqrt((wts * (a50 - wm) ** 2).sum() / max(wts.sum(), 1e-12))
                sd_big = float(a50[big].std()) if big.sum() >= 2 else 0.0
                d = dict(model=model, task=task, pair=i, n_units=nu, mode="exact" if exact else "sampled", vN=vN,
                         cls=cls.get((model, task, i), "?"), sd_w=sd_w, sd_big=sd_big, n_big=int(big.sum()),
                         range_big=float(np.ptp(a50[big])) if big.sum() >= 2 else 0.0, mean_a50_w=wm,
                         frac_switching_units=float((nswitch > 0).mean()), max_nonmono=float(nonmono.max()),
                         off_mid=float(np.median(Off[:, K // 2])))
                for meth in ("ig_std", "ig_path", "igact", "single", "relp_B"):
                    d[f"r_{meth}"] = corr(u8[meth], phi)
                # margin along the path, normalised
                F = mpath[:, i] - mpath[0, i]
                Dp = F[-1]
                d["path_D"] = float(Dp)
                d["path_a50_margin"] = crossing(alpha, F / Dp) if Dp else np.nan
                d["path_nonmono"] = float(np.max(np.maximum.accumulate(F / Dp) - F / Dp)) if Dp else np.nan
                if exact:
                    s = sub_df[sub_df.pair == i]
                    v = dict(zip(s["mask"].astype(np.int64).tolist(), s["margin"].astype(np.float64).tolist()))
                    tab = np.array([v[mk] - v[0] for mk in range(1 << nu)])
                    ML = Multilinear(tab, nu)
                    X = Pm.T                                                         # [K + 1, n] measured coordinates
                    mpv = ML.path_value(X)
                    fx = ML.f(X)
                    d["r_mpv_phi"] = corr(mpv, phi)
                    d["r_ig_path_mpv"] = corr(u8.ig_path, mpv)
                    d["r_ig_std_mpv"] = corr(u8.ig_std, mpv)
                    d["mpv_dev"] = float(np.abs(mpv - phi).sum() / max(abs(vN), 1e-9))
                    d["igp_dev"] = float(np.abs(u8.ig_path.values - phi).sum() / max(abs(vN), 1e-9))
                    d["igs_dev"] = float(np.abs(u8.ig_std.values - phi).sum() / max(abs(vN), 1e-9))
                    # network margin along its path vs the multilinear extension at the measured unit coordinates
                    d["fit_r"] = corr(F, fx)
                    d["fit_mad"] = float(np.abs(F - fx).mean() / max(abs(vN), 1e-9))
                    for j in range(K + 1):
                        path_rows.append(dict(model=model, task=task, pair=i, step=j, alpha=alpha[j], F=F[j], f_ml=fx[j], vN=vN,
                                              cls=d["cls"]))
                    # straight (diagonal) control: path value on the diagonal must equal Shapley
                    if i < 3:
                        dg = ML.path_value(np.repeat(alpha[:, None], nu, 1))
                        d["diag_check"] = float(np.abs(dg - phi).max())
                else:
                    mpv = np.full(nu, np.nan)
                for x in range(nu):
                    unit_rows.append(dict(model=model, task=task, pair=i, unit=x, layer=int(u8.layer.values[x]),
                                          expert=int(u8.expert.values[x]), a50=a50[x], phi=phi[x], mpv=mpv[x],
                                          ig_std=u8.ig_std.values[x], ig_path=u8.ig_path.values[x], single=u8.single.values[x],
                                          vN=vN, n_switch=int(nswitch[x]), nonmono=float(nonmono[x]), cls=d["cls"],
                                          active_A=bool(u8.active_A.values[x]), active_B=bool(u8.active_B.values[x])))
                pair_rows.append(d)
    PR, UR, PA = pd.DataFrame(pair_rows), pd.DataFrame(unit_rows), pd.DataFrame(path_rows)
    PR.to_parquet(OUT / "a5_pairs.parquet", index=False)
    UR.to_parquet(OUT / "a5_units.parquet", index=False)
    PA.to_parquet(OUT / "a5_path.parquet", index=False)
    order = ["mixtral", "qwen3_4b", "llama31_8b", "mistral7b", "qwen3", "olmoe"]
    L = ["# A5: the boundary of IG = Shapley (Phase 11, agent p11-theory)\n",
         "Generated by `scripts/relp_p11_theory_analyze.py a5` from the X5 path states (`results/relp_p11/theory/path/<model>`, 16 "
         "steps, the 40 X8 pairs per task) and the X8 games / scores (`results/relp_p10/shapley/x8_units.parquet`). Mixtral-8x22B "
         "was deleted before X5 and is missing. Unit coordinate along the input path: x_u(alpha) = <c_u(alpha) - c_u(B), D_u> / "
         "|D_u|^2, D_u = c_u(A) - c_u(B) (path endpoints); switching point alpha_u = first alpha with x_u >= 0.5. Spread: SD of "
         "alpha_u weighted by |phi_u| (Shapley value). MPV = multilinear path value int grad_u f(x(alpha)) dx_u(alpha) of the "
         "exhaustive game's multilinear extension f along the measured path (exact quadrature on the piecewise-linear path); "
         "Proposition 2 says conductance = MPV under its assumptions. Diagonal check: the same quadrature on the diagonal "
         "reproduces the Shapley values.\n"]
    if "diag_check" in PR:
        L.append(f"Diagonal check (max |path value on the diagonal - Shapley| over the checked pairs): {PR.diag_check.max():.2e} logits.\n")
    L.append("## 1. How synchronously the units switch along the input path\n")
    L.append("| model | pairs | |phi|-weighted SD of alpha_u (median) | range of alpha_u over units with |phi| >= 0.05 v(N) (median) | "
             "units whose routing switches on the path | max backtrack of a unit's progress (median) | off-segment distance at alpha = 0.5 (median) | "
             "alpha at which the margin reaches 50 % (median) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in order:
        g = PR[(PR.model == m) & (PR.cls != "none")]
        if g.empty:
            g = PR[PR.model == m]
        if g.empty:
            continue
        L.append(f"| {LABEL[m]} | {len(g)} | {g.sd_w.median():.3f} | {g.range_big.median():.3f} | {g.frac_switching_units.mean():.2f} | "
                 f"{g.max_nonmono.median():.2f} | {g.off_mid.median():.2f} | {g.path_a50_margin.median():.2f} |")
    L.append("\n## 2. Does the network behave like the multilinear extension along its own path? (exhaustive games)\n")
    L.append("fit r: Pearson over the 17 path points of the margin change F(alpha) - F(B) with f(x(alpha)); MAD: mean |F - f| / v(N).\n")
    L.append("| model | pairs | fit r (median) | MAD / v(N) (median) | r(MPV, phi) | r(conductance, MPV) | r(conductance, phi) | r(EAP-IG, MPV) | "
             "r(EAP-IG, phi) | sum |MPV - phi| / v(N) | sum |conductance - phi| / v(N) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in order:
        g = PR[(PR.model == m) & (PR["mode"] == "exact") & (PR.cls != "none")]
        if g.empty:
            continue
        L.append(f"| {LABEL[m]} | {len(g)} | {g.fit_r.median():.2f} | {g.fit_mad.median():.2f} | {g.r_mpv_phi.mean():.2f} | "
                 f"{g.r_ig_path_mpv.mean():.2f} | {g.r_ig_path.mean():.2f} | {g.r_ig_std_mpv.mean():.2f} | {g.r_ig_std.mean():.2f} | "
                 f"{g.mpv_dev.median():.2f} | {g.igp_dev.median():.2f} |")
    L.append("\n## 3. The prediction: agreement with Shapley falls as switching spreads\n")
    L.append("Spearman over pairs (pairs with a site) between the |phi|-weighted spread of switching points and the per-pair Pearson "
             "of each method with phi; negative = the prediction holds. In brackets: pairs.\n")
    L.append("| model | class | EAP-IG | conductance | IG over the activations | single patch |")
    L.append("|---|---|---|---|---|---|")
    for m in order + ["all"]:
        for cl in ("all", "threshold", "one-unit"):
            g = PR if m == "all" else PR[PR.model == m]
            g = g[g.cls != "none"]
            if cl != "all":
                g = g[g.cls == cl]
            if len(g) < 8 or g.sd_w.std() == 0:
                continue
            cells = []
            for meth in ("ig_std", "ig_path", "igact", "single"):
                h = g.dropna(subset=[f"r_{meth}"])
                cells.append(f"{spearmanr(h.sd_w, h[f'r_{meth}']).correlation:+.2f}" if len(h) >= 8 else "-")
            L.append(f"| {LABEL.get(m, 'all models')} | {cl} ({len(g)}) | " + " | ".join(cells) + " |")
    L.append("\n## 4. Who gains: late vs early switchers (units of pairs with a site)\n")
    L.append("Spearman over units, within pairs (alpha_u minus the pair's |phi|-weighted mean) vs (method - phi) / |v(N)|. Prediction "
             "(Proposition 2): positive where the higher-order dividends are positive (complementary units: the last to switch "
             "collects the AND term), negative where they are negative (redundant units).\n")
    L.append("| model | class | units | conductance | EAP-IG | MPV (exhaustive) |")
    L.append("|---|---|---|---|---|---|")
    UR2 = UR.merge(PR[["model", "task", "pair", "mean_a50_w"]], on=["model", "task", "pair"])
    UR2["da"] = UR2.a50 - UR2.mean_a50_w
    for m in order:
        for cl in ("threshold", "one-unit"):
            g = UR2[(UR2.model == m) & (UR2.cls == cl)]
            if len(g) < 20:
                continue
            cells = [f"{spearmanr(g.da, (g[x] - g.phi) / g.vN.abs()).correlation:+.2f}" for x in ("ig_path", "ig_std")]
            h = g.dropna(subset=["mpv"])
            cells.append(f"{spearmanr(h.da, (h.mpv - h.phi) / h.vN.abs()).correlation:+.2f}" if len(h) >= 20 else "-")
            L.append(f"| {LABEL[m]} | {cl} | {len(g)} | " + " | ".join(cells) + " |")
    (TAB / "relp_moe_p11_theory_a5.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    a5_figure(PR, UR, PA)


def a5_figure(PR, UR, PA):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    # (a) example switching curves: one Qwen3 threshold pair, one Mixtral one-unit pair
    for ax, (m, title) in zip(axes[:2], (("qwen3", "Qwen3-30B-A3B"), ("mixtral", "Mixtral-8x7B"))):
        f = OUT / "path" / m / "simple_curves.parquet"
        if not f.exists():
            ax.axis("off")
            continue
        c = pd.read_parquet(f)
        u = UR[(UR.model == m) & (UR.task == "simple") & (UR.pair == 0)]
        top = u.reindex(u.phi.abs().sort_values(ascending=False).index).head(8)
        for r in top.itertuples():
            cc = c[(c.pair == 0) & (c.unit == r.unit)]
            ax.plot(cc.alpha, cc.p, lw=1 + 3 * abs(r.phi) / max(top.phi.abs().max(), 1e-9), label=f"L{r.layer}E{r.expert:03d} phi {r.phi:.2f}")
        mz = np.load(OUT / "path" / m / "simple_margin.npz")["path"][:, 0]
        ax.plot(np.linspace(0, 1, len(mz)), (mz - mz[0]) / (mz[-1] - mz[0]), "k--", lw=1.5, label="margin (normalised)")
        ax.axhline(0.5, color="grey", lw=0.5)
        ax.set_title(f"{title}, simple pair 0: unit coordinates on the input path", fontsize=8)
        ax.set_xlabel("alpha (B -> A)")
        ax.set_ylabel("x_u(alpha)")
        ax.legend(fontsize=5)
    # (c) spread vs agreement
    ax = axes[2]
    for m in ("mixtral", "qwen3", "mistral7b", "qwen3_4b", "llama31_8b"):
        g = PR[(PR.model == m) & (PR.cls != "none")]
        if len(g):
            ax.scatter(g.sd_w, g.r_ig_std, s=7, alpha=0.6, label=LABEL[m])
    ax.set_xlabel("|phi|-weighted SD of switching points")
    ax.set_ylabel("per-pair Pearson(EAP-IG, Shapley)")
    ax.legend(fontsize=6)
    ax.set_title("Spread of switching vs IG-Shapley agreement", fontsize=8)
    # (d) network margin vs multilinear extension along the path
    ax = axes[3]
    for m in ("mixtral", "mistral7b", "qwen3_4b", "llama31_8b"):
        g = PA[(PA.model == m) & (PA.cls != "none")]
        if len(g):
            ax.scatter(g.f_ml / g.vN, g.F / g.vN, s=3, alpha=0.3, label=LABEL[m])
    ax.plot([-0.2, 1.3], [-0.2, 1.3], color="grey", lw=0.6)
    ax.set_xlabel("multilinear extension f(x(alpha)) / v(N)")
    ax.set_ylabel("network margin change / v(N)")
    ax.set_title("Is the network multilinear along its path?", fontsize=8)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "relp_moe_p11_theory_a5.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# A6
# ----------------------------------------------------------------------------------------------------------------------
def shapley_tab(tab: np.ndarray, n: int) -> np.ndarray:
    return shapley_from_dividends(moebius(tab, n), n)


def restricted_shapley(val: dict, layers: np.ndarray) -> np.ndarray:
    """psi_u: Shapley value of unit u in the game restricted to the units of its own layer (units of other layers not
    patched: earlier layers at B, later layers live) = what IG over the activations of that layer computes when the game is
    multilinear (the layer's output interpolated on the diagonal of its own sub-cube, later layers live)."""
    out = np.zeros(len(layers))
    for l in np.unique(layers):
        idx = np.flatnonzero(layers == l)
        k = len(idx)
        tab = np.zeros(1 << k)
        for mk in range(1 << k):
            full_mk = 0
            for b in range(k):
                if mk >> b & 1:
                    full_mk |= 1 << int(idx[b])
            tab[mk] = val[full_mk]
        out[idx] = shapley_tab(tab, k)
    return out


A6_METHODS = ["igact", "igact_A", "igact_relp", "ig_std", "ig_path", "relp_B", "single"]


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def run_a6():
    U = pd.read_parquet(ROOT / "results/relp_p10/shapley/x8_units.parquet")
    P2 = pd.read_parquet(OUT / "a2_pairs.parquet")
    cls = {(r.base_model, r.task, r.pair): r.cls for r in P2[P2.model != "qwen3sub"].itertuples()}
    rows = []
    for model in MODELS:
        for task in TASKS:
            g = load_game(model, task)
            if g is None:
                continue
            sub_df, units, cases = g
            uu = U[(U.model == model) & (U.task == task)]
            for i in range(len(cases)):
                u = uu[uu.pair == i].sort_values("unit")
                nu = len(u)
                s = sub_df[sub_df.pair == i]
                v = dict(zip(s["mask"].astype(np.int64).tolist(), s["margin"].astype(np.float64).tolist()))
                val = {k: x - v[0] for k, x in v.items()}
                exact = cases["mode"][i] == "exact"
                lay = u.layer.values
                psi = restricted_shapley(val, lay) if exact else np.full(nu, np.nan)
                for x, r in enumerate(u.itertuples()):
                    d = dict(model=model, task=task, pair=i, unit=x, layer=int(r.layer), expert=int(r.expert), shapley=r.shapley,
                             psi=psi[x], vN=r.vN, D=r.D, cls=cls.get((model, task, i), "?"), mode="exact" if exact else "sampled")
                    for meth in A6_METHODS:
                        d[meth] = getattr(r, meth)
                    rows.append(d)
    A = pd.DataFrame(rows)
    A.to_parquet(OUT / "a6_units.parquet", index=False)
    # per pair agreement
    prs = []
    for (m, t, i), g in A.groupby(["model", "task", "pair"]):
        d = dict(model=m, task=t, pair=i, cls=g.cls.iloc[0], mode=g["mode"].iloc[0], n=len(g), multi_layer=g.layer.nunique() > 1)
        for meth in A6_METHODS + ["psi"]:
            d[f"r_{meth}_phi"] = corr(g[meth], g.shapley)
            if meth != "psi":
                d[f"r_{meth}_psi"] = corr(g[meth], g.psi)
            l0 = g[g.layer == 0]
            d[f"r0_{meth}_phi"] = corr(l0[meth], l0.shapley)
            # credit by layer group: method sum / Shapley sum (layer 0; layers 1-2)
            for nm, sel in (("L0", g.layer == 0), ("L12", g.layer > 0)):
                d[f"sum_{nm}_{meth}"] = g.loc[sel, meth].sum()
            d["sum_L0_phi"], d["sum_L12_phi"] = g.loc[g.layer == 0, "shapley"].sum(), g.loc[g.layer > 0, "shapley"].sum()
        d["vN"] = g.vN.iloc[0]
        prs.append(d)
    R = pd.DataFrame(prs)
    R.to_parquet(OUT / "a6_pairs.parquet", index=False)
    order = ["mixtral", "qwen3_4b", "llama31_8b", "mistral7b", "mixtral22", "qwen3", "olmoe"]
    L = ["# A6: which units each IG moves together (Phase 11, agent p11-theory)\n",
         "Generated by `scripts/relp_p11_theory_analyze.py a6` from `results/relp_p10/shapley/x8_units.parquet` (method scores, "
         "Shapley values) and the X8 subset values. phi = Shapley value of the full early-site game (units of layers 0-2 at the "
         "changed token); psi = Shapley value of the game restricted to the unit's OWN layer (units of other layers unpatched: "
         "earlier layers at B, later layers live), which is what IG over the activations of one layer computes when the game is "
         "multilinear (proof sketch in the section). Exhaustive games only for psi. r = Pearson over a pair's units, mean over pairs.\n"]
    L.append("## 1. Agreement with phi and with psi (exhaustive games; mean over pairs with a site)\n")
    L.append("| model | pairs | psi vs phi | IG over the activations (from B) vs phi / vs psi | IG over the activations (from A) vs phi / psi | "
             "hybrid (RelP + activation IG) vs phi / psi | EAP-IG (input path) vs phi / psi | conductance vs phi / psi | single patch vs phi / psi |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in order:
        g = R[(R.model == m) & (R["mode"] == "exact") & (R.cls != "none")]
        if g.empty:
            continue
        f = lambda c: f"{g[c].mean():.2f}"  # noqa: E731
        L.append(f"| {LABEL[m]} | {len(g)} | {f('r_psi_phi')} | {f('r_igact_phi')} / {f('r_igact_psi')} | {f('r_igact_A_phi')} / "
                 f"{f('r_igact_A_psi')} | {f('r_igact_relp_phi')} / {f('r_igact_relp_psi')} | {f('r_ig_std_phi')} / {f('r_ig_std_psi')} | "
                 f"{f('r_ig_path_phi')} / {f('r_ig_path_psi')} | {f('r_single_phi')} / {f('r_single_psi')} |")
    L.append("\n## 2. Credit by layer group: method sum / Shapley sum (ratio of sums over pairs with a site)\n")
    L.append("Layer 0 = the units of layer 0; layers 1-2 = the relays. 1.00 = the method gives the group its Shapley share.\n")
    L.append("| model | Shapley share of layers 1-2 | psi: L0 / L1-2 | IG act. (B): L0 / L1-2 | IG act. (A): L0 / L1-2 | EAP-IG: L0 / L1-2 | "
             "conductance: L0 / L1-2 | single: L0 / L1-2 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in order:
        g = R[(R.model == m) & (R.cls != "none")]
        if g.empty:
            continue
        p0, p12 = g.sum_L0_phi.sum(), g.sum_L12_phi.sum()
        cells = []
        for meth in ("psi", "igact", "igact_A", "ig_std", "ig_path", "single"):
            if meth == "psi" and g["mode"].iloc[0] != "exact":
                cells.append("-")
                continue
            cells.append(f"{g[f'sum_L0_{meth}'].sum() / p0:.2f} / {g[f'sum_L12_{meth}'].sum() / p12:.2f}")
        L.append(f"| {LABEL[m]} | {p12 / (p0 + p12):.2f} | " + " | ".join(cells) + " |")
    L.append("\n## 3. By class of site (exhaustive games, pooled over models): Pearson with phi over all units / within layer 0\n")
    L.append("| class | pairs | IG act. (B) all / L0 | EAP-IG all / L0 | conductance all / L0 | single all / L0 | IG act. vs psi (all) |")
    L.append("|---|---|---|---|---|---|---|")
    for c in ("one-unit", "additive", "mixed", "threshold"):
        g = R[(R.cls == c) & (R["mode"] == "exact")]
        if len(g) < 3:
            continue
        f = lambda a, b: f"{g[a].mean():.2f} / {g[b].mean():.2f}"  # noqa: E731
        L.append(f"| {c} | {len(g)} | {f('r_igact_phi', 'r0_igact_phi')} | {f('r_ig_std_phi', 'r0_ig_std_phi')} | "
                 f"{f('r_ig_path_phi', 'r0_ig_path_phi')} | {f('r_single_phi', 'r0_single_phi')} | {g.r_igact_psi.mean():.2f} |")
    L.append("\nThreshold pairs per model (exhaustive): Pearson with phi, all units / layer 0 only:\n")
    for m in order:
        g = R[(R.model == m) & (R.cls == "threshold") & (R["mode"] == "exact")]
        if len(g) < 3:
            continue
        L.append(f"- {LABEL[m]} ({len(g)} pairs): IG act. {g.r_igact_phi.mean():.2f} / {g.r0_igact_phi.mean():.2f}; EAP-IG "
                 f"{g.r_ig_std_phi.mean():.2f} / {g.r0_ig_std_phi.mean():.2f}; conductance {g.r_ig_path_phi.mean():.2f} / "
                 f"{g.r0_ig_path_phi.mean():.2f}; IG act. vs psi {g.r_igact_psi.mean():.2f}")
    g = R[(R.model == "qwen3")]
    L.append(f"\nQwen3-30B-A3B (sampled 28-unit game, psi not available): IG act. vs phi all {g.r_igact_phi.mean():.2f}, layer 0 "
             f"{g.r0_igact_phi.mean():.2f}; EAP-IG {g.r_ig_std_phi.mean():.2f} / {g.r0_ig_std_phi.mean():.2f}.")
    (TAB / "relp_moe_p11_theory_a6.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    a6_figure(R)


def a6_figure(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = ["mixtral", "llama31_8b", "mistral7b", "mixtral22", "qwen3"]
    meths = [("psi", "restricted game psi (Prop. 3)"), ("igact", "IG over the activations"), ("ig_std", "EAP-IG (input path)"),
             ("ig_path", "conductance (input path)"), ("single", "single patch")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for ax, grp, title in ((axes[0], "L0", "layer-0 units"), (axes[1], "L12", "relays (layers 1-2)")):
        w = 0.16
        for k, (m_, lab) in enumerate(meths):
            vals = []
            for m in models:
                g = R[(R.model == m) & (R.cls != "none")]
                den = g[f"sum_{grp}_phi"].sum()
                vals.append(g[f"sum_{grp}_{m_}"].sum() / den if (m_ != "psi" or g["mode"].iloc[0] == "exact") and den else np.nan)
            ax.bar(np.arange(len(models)) + (k - 2) * w, np.clip(np.array(vals, float), 0.005, None), w, label=lab)
        ax.axhline(1, color="grey", lw=0.6, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(0.004, 100)
        ax.set_xticks(np.arange(len(models)))
        ax.set_xticklabels([LABEL[m] for m in models], fontsize=7, rotation=20, ha="right")
        ax.set_ylabel("method sum / Shapley sum")
        ax.set_title(f"Credit given to the {title} (1 = Shapley share)", fontsize=9)
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "relp_moe_p11_theory_a6.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# A7
# ----------------------------------------------------------------------------------------------------------------------
POOLS = {  # per MLP layer: (layers, neurons per expert, experts, routed per token, always-on neurons); dense = 1 expert
    "qwen3": (48, 768, 128, 8, 0), "mixtral": (32, 14336, 8, 2, 0), "mixtral22": (56, 16384, 8, 2, 0), "olmoe": (16, 1024, 64, 8, 0),
    "llamamoe2_top2": (32, 1792, 8, 2, 0), "llamamoe2_res": (32, 1792, 7, 1, 1792), "qwen3_4b": (36, 9728, 1, 1, 0),
    "mistral7b": (32, 14336, 1, 1, 0), "llama31_8b": (32, 14336, 1, 1, 0), "llama3_8b_instruct": (32, 14336, 1, 1, 0)}
K80 = {  # neurons for 80 % held-out rescue, RelP protocol ranking, median over the SVA tasks (results/tables/relp_moe_p10_sparsity.md s. 5)
    "qwen3": 202, "mixtral": 171, "mixtral22": 287, "olmoe": 94.2, "llamamoe2_top2": 35.4, "llamamoe2_res": 29.5, "qwen3_4b": 84.6,
    "mistral7b": 64.6, "llama31_8b": 37.8, "llama3_8b_instruct": 37.1}
PARENT = {"mixtral": "mistral7b", "llamamoe2_top2": "llama3_8b_instruct", "llamamoe2_res": "llama3_8b_instruct", "qwen3": "qwen3_4b"}
DEPTH = {"qwen3": 48, "mixtral": 32, "olmoe": 16, "qwen3_4b": 36, "mistral7b": 32, "llama31_8b": 32}
LABEL7 = {**LABEL, "llamamoe2_top2": "LLaMA-MoE-v2 top-2", "llamamoe2_res": "LLaMA-MoE-v2 top-1 + residual",
          "llama3_8b_instruct": "Llama-3-8B-Instruct (dense)"}


def run_a7():
    from scipy.stats import spearmanr
    L = ["# A7: discussion-hypothesis checks (Phase 11, agent p11-theory)\n",
         "Generated by `scripts/relp_p11_theory_analyze.py a7`. Sources per part below.\n"]
    # ---- (i) OLMoE without an early site
    rows = []
    for model in MODELS:
        pdir = OUT / "path" / model
        for task in TASKS:
            f = pdir / f"{task}_resid.npz"
            if not f.exists():
                continue
            z = np.load(f)
            dh = {}
            acc = z["emb"].astype(np.float64)
            for l in (0, 1, 2):
                acc = acc + z[f"attn{l}"] + z[f"moe{l}"]
                dh[l] = acc.copy()
            def sh(x, l):
                return (x * dh[l]).sum(1) / np.maximum((dh[l] ** 2).sum(1), 1e-12)
            mz = np.load(pdir / f"{task}_margin.npz")["path"]
            F = mz - mz[0]
            Fn = F / np.where(F[-1] == 0, 1, F[-1])
            steep = np.max(Fn[2:] - Fn[:-2], axis=0)                    # largest change over 1/8 of the path (2 of 16 steps)
            for i in range(z["emb"].shape[0]):
                rows.append(dict(model=model, task=task, pair=i, emb_h0=sh(z["emb"], 0)[i], moe0_h0=sh(z["moe0"], 0)[i],
                                 attn0_h0=sh(z["attn0"], 0)[i], emb_h2=sh(z["emb"], 2)[i],
                                 moe012_h2=sh(z["moe0"] + z["moe1"] + z["moe2"], 2)[i],
                                 attn012_h2=sh(z["attn0"] + z["attn1"] + z["attn2"], 2)[i],
                                 rel_norm_dmoe0=float(np.linalg.norm(z["moe0"][i]) / max(np.linalg.norm(z["emb"][i]), 1e-9)),
                                 steep8=float(steep[i]), D=float(F[-1, i])))
    R1 = pd.DataFrame(rows)
    P2 = pd.read_parquet(OUT / "a2_pairs.parquet")
    R1 = R1.merge(P2[P2.model != "qwen3sub"][["base_model", "task", "pair", "site_share"]].rename(columns={"base_model": "model"}),
                  on=["model", "task", "pair"], how="left")
    R1.to_parquet(OUT / "a7_resid.parquet", index=False)
    L.append("## (i) OLMoE has no early site\n")
    L.append("Hypothesis (plan W3.4): in OLMoE the A - B difference reaches the later layers through the embedding / attention path, "
             "not through the layer-0-2 units and not through a threshold. Data: X5 base rows (projection shares of each component "
             "on the residual difference at the changed token after layer 0 / after layer 2), the X8 site share v(N) / D, and the "
             "margin along the 16-step input path (largest share of the change within 1/8 of the path).\n")
    L.append("| model | layer-0 MoE / MLP share of dh0 | embedding share of dh0 | attention-0 share of dh0 | MoE / MLP 0-2 share of dh2 | "
             "embedding share of dh2 | |d moe0| / |d emb| | site share v(N) / D | margin change in the steepest 1/8 of the path |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for m in ["mixtral", "qwen3", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b"]:
        g = R1[R1.model == m]
        if g.empty:
            continue
        L.append(f"| {LABEL[m]} | {g.moe0_h0.median():.2f} | {g.emb_h0.median():.2f} | {g.attn0_h0.median():.2f} | "
                 f"{g.moe012_h2.median():.2f} | {g.emb_h2.median():.2f} | {g.rel_norm_dmoe0.median():.2f} | {g.site_share.median():.2f} | "
                 f"{g.steep8.median():.2f} |")
    # necessity of the units (X5 chain 2): w(S) = F(A) - F(A with S at B), over D; sufficiency v(S) / D from X8
    nec = []
    for m in MODELS:
        for task in TASKS:
            f = OUT / "nec" / m / f"{task}_nec.parquet"
            g8 = load_game(m, task)
            if not f.exists() or g8 is None:
                continue
            nd = pd.read_parquet(f)
            _, units, cases = g8
            P8 = pd.read_parquet(ROOT / "results/relp_p10/shapley/x8_pairs.parquet")
            P8 = P8[(P8.model == m) & (P8.task == task)].set_index("pair")
            for i, g in nd.groupby("pair"):
                mm = dict(zip(g.set, g.margin))
                D = float(cases.margin_A[i] - cases.margin_B[i])
                nec.append(dict(model=m, task=task, pair=i, D=D, nec_N=(mm["empty"] - mm["N"]) / D, nec_L0=(mm["empty"] - mm["L0"]) / D,
                                nec_L12=(mm["empty"] - mm["L12"]) / D, suf_N=P8.loc[i, "vN"] / D, suf_L0=P8.loc[i, "layer0"] / D))
    if nec:
        NC = pd.DataFrame(nec)
        NC.to_parquet(OUT / "a7_necessity.parquet", index=False)
        L.append("\nNecessity vs sufficiency of the early-site units (X5 chain 2, `results/relp_p11/theory/nec/`; same 40 pairs per task; "
                 "share of D, medians over pairs): necessity = drop of F(A) when the units' contributions at the changed token are set "
                 "to B's; sufficiency = the X8 rescue of B by the same units.\n")
        L.append("| model | sufficiency, all units (v(N) / D) | sufficiency, layer 0 | necessity, all units | necessity, layer 0 | necessity, layers 1-2 |")
        L.append("|---|---|---|---|---|---|")
        for m in ["mixtral", "qwen3", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b"]:
            g = NC[NC.model == m]
            if len(g):
                L.append(f"| {LABEL[m]} | {g.suf_N.median():.2f} | {g.suf_L0.median():.2f} | {g.nec_N.median():.2f} | {g.nec_L0.median():.2f} | "
                         f"{g.nec_L12.median():.2f} |")
    # ---- (ii) neuron counts vs pool
    L.append("\n## (ii) Neurons for 80 % vs the neuron pool per layer\n")
    L.append("Hypothesis (plan W3.5): the number of neurons a global SVA circuit needs grows with the neuron pool of a layer. K80 = "
             "neurons for 80 % held-out rescue (RelP protocol ranking, median over the four SVA tasks; `results/tables/"
             "relp_moe_p10_sparsity.md` section 5; Mixtral-8x22B simple only). Active pool = neurons a token uses in one layer; total "
             "pool = all neurons of one layer (all experts).\n")
    L.append("| model | K80 | active pool | total pool | K80 / dense parent (sibling) | active pool / parent | total pool / parent |")
    L.append("|---|---|---|---|---|---|---|")
    pr = []
    for m, (nl, ne, E, k, res) in POOLS.items():
        act, tot = ne * k + res, ne * E + res
        par = PARENT.get(m)
        cells = ["-", "-", "-"]
        if par:
            pn = POOLS[par]
            pact, ptot = pn[1] * pn[3] + pn[4], pn[1] * pn[2] + pn[4]
            cells = [f"{K80[m] / K80[par]:.2f}", f"{act / pact:.2f}", f"{tot / ptot:.2f}"]
            pr.append((m, K80[m] / K80[par], act / pact, tot / ptot))
        L.append(f"| {LABEL7[m]} | {K80[m]:g} | {act:,} | {tot:,} | " + " | ".join(cells) + " |")
    lk = np.log([K80[m] for m in POOLS])
    for nm, idx in (("active", 0), ("total", 1)):
        x = np.log([POOLS[m][1] * (POOLS[m][3] if idx == 0 else POOLS[m][2]) + POOLS[m][4] for m in POOLS])
        b = np.polyfit(x, lk, 1)[0]
        rho = spearmanr(x, lk).correlation
        L.append(f"\n- Across the 10 models, log K80 on log {nm} pool: slope {b:.2f}, Spearman {rho:+.2f}.")
    L.append("- Matched pairs (MoE / its dense parent or sibling): " + "; ".join(
        f"{LABEL7[m]} K80 x{r:.2f} with active pool x{a:.2f}, total pool x{t:.2f}" for m, r, a, t in pr) + ".")
    # ---- (iii) non-monotone path margins
    L.append("\n## (iii) IG's failure on Qwen3 e3_e2a at K = 5: a non-monotone input path?\n")
    L.append("Margin along the 8-step input path (Phase 9 `path/scores_path.npz` `deltas`, all discovery pairs; SVA: `p9_path8` / "
             "`p8_path`). Per pair m_j = (F_j - F_B) / (F_A - F_B). Non-monotone = some backtrack max_j (max_{j' <= j} m_j' - m_j) "
             ">= 0.2, or overshoot max m_j >= 1.2, or undershoot min m_j <= -0.2. IG / RelP rescue at K = 5 from "
             "`results/relp_p10/repair/addback.parquet` (signed rankings, held-out).\n")
    nm_rows = []
    for f in sorted((ROOT / "results/relp_p9").glob("*/*/path/scores_path.npz")):
        model, task = f.parts[-4], f.parts[-3]
        z = np.load(f)
        if "deltas" not in z.files:
            continue
        nm_rows.append((model, task, z["deltas"]))
    for model in ("qwen3", "mixtral", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b"):
        for task in TASKS:
            p7 = RES / model / "paper" / task
            f = p7 / "p9_path8" / "scores_path.npz"
            f = f if f.exists() else p7 / "p8_path" / "scores_path.npz"
            if f.exists():
                nm_rows.append((model, task, np.load(f)["deltas"].T))
    AB = pd.read_parquet(ROOT / "results/relp_p10/repair/addback.parquet")
    ab = AB[AB.K == 5].pivot_table(index=["model", "task"], columns="ranking", values="rescue")
    out = []
    for model, task, dl in nm_rows:
        F = dl - dl[:, :1]
        Dd = F[:, -1]
        ok = np.abs(Dd) > 1e-6
        m_ = F[ok] / Dd[ok, None]
        back = np.max(np.maximum.accumulate(m_, axis=1) - m_, axis=1)
        nonmono = (back >= 0.2) | (m_.max(1) >= 1.2) | (m_.min(1) <= -0.2)
        steep = np.max(m_[:, 1:] - m_[:, :-1], axis=1)
        r = dict(model=model, task=task, pairs=int(ok.sum()), frac_nonmono=float(nonmono.mean()), median_backtrack=float(np.median(back)),
                 frac_overshoot=float((m_.max(1) >= 1.2).mean()), frac_undershoot=float((m_.min(1) <= -0.2).mean()),
                 steepest_step=float(np.median(steep)), frac_sign_flip=float((np.sign(dl[ok, 0]) == np.sign(dl[ok, -1])).mean()))
        if (model, task) in ab.index:
            row = ab.loc[(model, task)]
            r["relp_K5"] = row.get("relp_signed", np.nan)
            r["ig8_K5"] = row.get("ig_signed", np.nan)
            r["ig2_K5"] = row.get("ig2T_signed", np.nan)
        out.append(r)
    NM = pd.DataFrame(out)
    NM.to_parquet(OUT / "a7_path_monotone.parquet", index=False)
    L.append("| model | task | pairs | non-monotone pairs | overshoot >= 1.2 | undershoot <= -0.2 | median backtrack | median largest 1/8 step | "
             "rescue K = 5: RelP / IG 8 steps / IG 2 steps |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in NM.sort_values(["task", "model"]).itertuples():
        kk = f"{r.relp_K5:.2f} / {r.ig8_K5:.2f} / {r.ig2_K5:.2f}" if hasattr(r, "relp_K5") and np.isfinite(getattr(r, "relp_K5", np.nan)) else "-"
        L.append(f"| {LABEL7.get(r.model, r.model)} | {r.task} | {r.pairs} | {r.frac_nonmono:.2f} | {r.frac_overshoot:.2f} | "
                 f"{r.frac_undershoot:.2f} | {r.median_backtrack:.2f} | {r.steepest_step:.2f} | {kk} |")
    h = NM.dropna(subset=["relp_K5"]) if "relp_K5" in NM else NM.iloc[:0]
    if len(h) >= 5:
        gap = h.ig2_K5 - h.relp_K5
        L.append(f"\nAcross the {len(h)} cells with X10 add-back: Spearman(non-monotone share, IG 2 steps - RelP at K = 5) "
                 f"{spearmanr(h.frac_nonmono, gap).correlation:+.2f}; (median backtrack, gap) {spearmanr(h.median_backtrack, gap).correlation:+.2f}.")
    # ---- (iv) RelP-cf overshoot
    E = pd.read_parquet(ROOT / "results/relp_p10/repair/early.parquet")
    pv = E.pivot_table(index=["model", "task"], columns="column", values="layer0")
    ex = E.groupby(["model", "task"]).exact0.first()
    L.append("\n## (iv) RelP-cf overshoot vs depth and model\n")
    L.append("Summed scores at layer 0 and the changed token / exact whole layer-0 patch (`results/relp_p10/repair/early.parquet`, X10, "
             "all discovery pairs, SVA). Hypothesis (plan W3.7): RelP-cf is exact per gate product but the rest of the backward is "
             "linearised at one end, so errors compound with depth. OLMoE is left out (no early site, denominator ~0).\n")
    L.append("| model | layers | dense / MoE | exact layer-0 effect (logits, mean) | RelP | no half rule | RelP-cf | RelP-cf / no half rule | "
             "IG 2 steps (trapezoid) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    rows4 = []
    for m in ["qwen3", "mixtral", "qwen3_4b", "mistral7b", "llama31_8b"]:
        sel = [t for t in TASKS if (m, t) in pv.index and not (m == "mistral7b" and t == "within_rc")]
        r_ = lambda c: np.mean([pv.loc[(m, t), c] / ex.loc[(m, t)] for t in sel])  # noqa: E731
        ig2 = r_("grad_rw_path2_T") if "grad_rw_path2_T" in pv.columns else np.nan
        rows4.append((m, DEPTH[m], r_("relp_cf"), r_("relp_nohalf")))
        L.append(f"| {LABEL[m]} | {DEPTH[m]} | {'dense' if m in ('qwen3_4b', 'mistral7b', 'llama31_8b') else 'MoE'} | "
                 f"{np.mean([ex.loc[(m, t)] for t in sel]):.1f} | {r_('relp'):.2f} | {r_('relp_nohalf'):.2f} | {r_('relp_cf'):.2f} | "
                 f"{r_('relp_cf') / r_('relp_nohalf'):.1f} | {ig2:.2f} |")
    d_, cf_, nh_ = zip(*[(r[1], r[2], r[3]) for r in rows4])
    L.append(f"\nMistral-7B within_rc left out (exact layer-0 effect 0.6 logits; ratio 41.5). Spearman over the five models: (depth, "
             f"RelP-cf ratio) {spearmanr(d_, cf_).correlation:+.2f}; (no-half ratio, RelP-cf ratio) {spearmanr(nh_, cf_).correlation:+.2f}.")
    (TAB / "relp_moe_p11_theory_a7.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ----------------------------------------------------------------------------------------------------------------------
# A5b: random-order value from the measured switching curves (Proposition 2 (iii)); plan + analysis
# ----------------------------------------------------------------------------------------------------------------------
RO_R = 100


def monotone_cdf(p: np.ndarray) -> np.ndarray:
    x = np.clip(np.maximum.accumulate(p), 0.0, 1.0)
    x[0], x[-1] = 0.0, 1.0
    return x


def sample_orders(Pm: np.ndarray, R: int, rng) -> np.ndarray:
    """Pm [n, K + 1] progress curves -> R orders (argsort of independent switching times drawn from the monotone CDFs)."""
    n, K1 = Pm.shape
    alpha = np.linspace(0, 1, K1)
    tau = np.zeros((R, n))
    for u in range(n):
        x = monotone_cdf(Pm[u])
        U = rng.uniform(0, 1, R)
        j = np.searchsorted(x, U, side="left").clip(1, K1 - 1)
        x0, x1 = x[j - 1], x[j]
        t = np.where(x1 > x0, (U - x0) / np.maximum(x1 - x0, 1e-12), 0.5)
        tau[:, u] = alpha[j - 1] + np.clip(t, 0, 1) * (alpha[j] - alpha[j - 1])
    return np.argsort(tau + 1e-9 * rng.uniform(size=tau.shape), axis=1, kind="stable")


def ro_orders_for(model: str, task: str, seed: int = 11):
    cur = pd.read_parquet(OUT / "path" / model / f"{task}_curves.parquet")
    out = {}
    for i, c in cur.groupby("pair"):
        Pm = c.pivot(index="unit", columns="step", values="p").sort_index().values
        rng = np.random.default_rng(seed * 1000 + i + 100000 * TASKS.index(task))
        out[int(i)] = sample_orders(Pm, RO_R, rng)
    return out


def run_roplan():
    for model in ("qwen3",):
        d = OUT / "ro" / model
        d.mkdir(parents=True, exist_ok=True)
        for task in TASKS:
            if not (OUT / "path" / model / f"{task}_curves.parquet").exists():
                print("missing path states", model, task)
                continue
            orders = ro_orders_for(model, task)
            rows = []
            for i, O in orders.items():
                for o in O:
                    mk = 0
                    rows.append((i, 0))
                    for u in o:
                        mk |= 1 << int(u)
                        rows.append((i, mk))
            P = pd.DataFrame(rows, columns=["pair", "mask"]).drop_duplicates().sort_values(["pair", "mask"])
            P.to_parquet(d / f"{task}_plan.parquet", index=False)
            print(model, task, len(P), "coalitions")


def ro_value(orders: np.ndarray, val) -> np.ndarray:
    R, n = orders.shape
    a = np.zeros(n)
    for o in orders:
        mk, prev = 0, 0.0
        for u in o:
            mk |= 1 << int(u)
            cur = val(mk)
            a[u] += cur - prev
            prev = cur
    return a / R


def run_a5b():
    """Random-order value implied by the switching curves vs IG and Shapley; Mixtral / dense: validation against the exact MPV."""
    from scipy.stats import spearmanr
    U8 = pd.read_parquet(ROOT / "results/relp_p10/shapley/x8_units.parquet")
    P2 = pd.read_parquet(OUT / "a2_pairs.parquet")
    cls = {(r.base_model, r.task, r.pair): r.cls for r in P2[P2.model != "qwen3sub"].itertuples()}
    A5 = pd.read_parquet(OUT / "a5_units.parquet")
    rows, urows = [], []
    for model in ("mixtral", "mistral7b", "qwen3_4b", "llama31_8b", "qwen3"):
        for task in TASKS:
            if not (OUT / "path" / model / f"{task}_curves.parquet").exists():
                continue
            orders = ro_orders_for(model, task)
            g8 = load_game(model, task)
            sub_df, units, cases = g8
            if model == "qwen3":
                f = OUT / "ro" / model / f"{task}_ro.parquet"
                if not f.exists():
                    continue
                ro = pd.read_parquet(f)
            uu = U8[(U8.model == model) & (U8.task == task)]
            for i, O in orders.items():
                if model == "qwen3":
                    s = ro[ro.pair == i]
                else:
                    s = sub_df[sub_df.pair == i]
                v = dict(zip(s["mask"].astype(np.int64).tolist(), s["margin"].astype(np.float64).tolist()))
                v0 = v[0]
                a = ro_value(O, lambda mk: v[mk] - v0)
                u8 = uu[uu.pair == i].sort_values("unit")
                phi = u8.shapley.values
                am = A5[(A5.model == model) & (A5.task == task) & (A5.pair == i)].sort_values("unit")
                vN = float(u8.vN.iloc[0])
                d = dict(model=model, task=task, pair=i, cls=cls.get((model, task, i), "?"), vN=vN, ro_sum=a.sum() / vN,
                         r_ro_phi=corr(a, phi), r_igs_ro=corr(u8.ig_std, a), r_igs_phi=corr(u8.ig_std, phi),
                         r_igp_ro=corr(u8.ig_path, a), r_igp_phi=corr(u8.ig_path, phi),
                         r_igact_ro=corr(u8.igact, a), r_igact_phi=corr(u8.igact, phi))
                if am.mpv.notna().all() and len(am) == len(a):
                    d["r_ro_mpv"] = corr(a, am.mpv.values)
                    d["dev_ro_mpv"] = float(np.abs(a - am.mpv.values).sum() / abs(vN))
                rows.append(d)
                for x in range(len(a)):
                    urows.append(dict(model=model, task=task, pair=i, unit=x, ro=a[x], phi=phi[x], ig_std=u8.ig_std.values[x],
                                      ig_path=u8.ig_path.values[x], a50=am.a50.values[x] if len(am) == len(a) else np.nan,
                                      vN=vN, cls=d["cls"], layer=int(u8.layer.values[x])))
    R_, UR = pd.DataFrame(rows), pd.DataFrame(urows)
    R_.to_parquet(OUT / "a5b_pairs.parquet", index=False)
    UR.to_parquet(OUT / "a5b_units.parquet", index=False)
    L = ["\n## 5. Proposition 2 on the measured switching curves: the implied random-order value (RO)\n",
         f"RO = mean over {RO_R} orders drawn from the units' monotone switching curves (independent switching times, Prop. 2 (iii)) of "
         "the marginal-contribution vectors, evaluated on the TRUE game (exhaustive games: stored subsets; Qwen3: the order prefixes "
         "patched in X5b, `results/relp_p11/theory/ro/qwen3`). RO is what conductance would be if the network were multilinear in the "
         "unit coordinates (B4) with the measured switching; RO = phi when switching is synchronous. Validation: RO vs the exact "
         "quadrature MPV on the exhaustive games.\n"]
    L.append("| model | class | pairs | RO vs MPV (exact) | RO vs phi | EAP-IG vs RO / vs phi | conductance vs RO / vs phi | IG over the activations vs RO / vs phi |")
    L.append("|---|---|---|---|---|---|---|---|")
    for m in ("mixtral", "qwen3_4b", "llama31_8b", "mistral7b", "qwen3"):
        for cl in ("all", "threshold"):
            g = R_[(R_.model == m) & (R_.cls != "none")]
            if cl != "all":
                g = g[g.cls == cl]
            if len(g) < 5:
                continue
            rm = f"{g.r_ro_mpv.mean():.2f}" if "r_ro_mpv" in g and g.r_ro_mpv.notna().any() else "-"
            L.append(f"| {LABEL[m]} | {cl} | {len(g)} | {rm} | {g.r_ro_phi.mean():.2f} | {g.r_igs_ro.mean():.2f} / {g.r_igs_phi.mean():.2f} | "
                     f"{g.r_igp_ro.mean():.2f} / {g.r_igp_phi.mean():.2f} | {g.r_igact_ro.mean():.2f} / {g.r_igact_phi.mean():.2f} |")
    UR2 = UR.merge(R_[["model", "task", "pair"]], on=["model", "task", "pair"])
    L.append("\nSign of the bias (units of threshold pairs; Spearman of alpha_u minus the pair's mean switching point vs (score - phi) / |v(N)|):\n")
    for m in ("qwen3", "mistral7b"):
        g = UR2[(UR2.model == m) & (UR2.cls == "threshold")].copy()
        if len(g) < 20:
            continue
        g["da"] = g.a50 - g.groupby(["task", "pair"]).a50.transform("mean")
        L.append(f"- {LABEL[m]} ({len(g)} units): RO - phi {spearmanr(g.da, (g.ro - g.phi) / g.vN.abs()).correlation:+.2f}; "
                 f"conductance - phi {spearmanr(g.da, (g.ig_path - g.phi) / g.vN.abs()).correlation:+.2f}; EAP-IG - phi "
                 f"{spearmanr(g.da, (g.ig_std - g.phi) / g.vN.abs()).correlation:+.2f}")
    t = TAB / "relp_moe_p11_theory_a5.md"
    txt = t.read_text() if t.exists() else ""
    txt = txt.split("\n## 5. Proposition 2 on the measured switching curves")[0]
    t.write_text(txt.rstrip("\n") + "\n" + "\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", choices=("a2", "a5", "a5b", "roplan", "a6", "a7"))
    a = ap.parse_args()
    {"a2": run_a2, "a5": run_a5, "a5b": run_a5b, "roplan": run_roplan, "a6": run_a6, "a7": run_a7}[a.item]()


if __name__ == "__main__":
    main()
