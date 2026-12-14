#!/usr/bin/env python3
"""Phase 11 X3 / X4 analysis (agent p11-moe, CPU): structure of the early-site games of scripts/relp_p11_moe_games.py.

Per game and pair (v(S) = margin(S) - margin(empty), D = F_A - F_B):
  vN / D, sum of singles / vN, max single / vN, sum of leave-one-out effects / vN, Shapley values (exact or antithetic permutations),
  Harsanyi spectrum (exhaustive games: share of v(N) in dividends of order 1, 2, >= 3; signed and absolute), pairwise Shapley
  interaction index / vN (exhaustive), synergy at the empty set / vN, per-size marginal profile (sum over units of the mean marginal
  contribution at coalition size s, / vN; exhaustive: exact, sampled: from the permutations), best-K / greedy sets (exhaustive).
X3: LLaMA-MoE expert game ('moe') vs the dense parent with the same neuron groups ('routed') and with all 8 layer-0 groups + whole
layer-1 / layer-2 MLPs ('all'). X4: dense layer-0 MLP neurons (game with 'rest of MLP0' as a player; exact sub-game of the top 10;
budget curves).
Outputs: results/relp_p11/moe/{x3,x4}/analysis_*.parquet, results/tables/relp_moe_p11_moe_x3x4.md, results/figures/relp_moe_p11_moe_x3x4.png.
Run: .venv-analysis/bin/python scripts/relp_p11_moe_games_analyze.py"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moetrace import relp_moe_p10_methods as M  # noqa: E402  (CPU game helpers only)

X3 = ROOT / "results/relp_p11/moe/x3"
X4 = ROOT / "results/relp_p11/moe/x4"
TAB = ROOT / "results/tables/relp_moe_p11_moe_x3x4.md"
FIG = ROOT / "results/figures/relp_moe_p11_moe_x3x4.png"
TASKS = ("simple", "nounpp", "rc", "within_rc")


def complete(d: Path):
    f = d / "run_meta.json"
    return f.exists() and json.loads(f.read_text()).get("status") == "complete"


def mobius(tab: np.ndarray, n: int) -> np.ndarray:
    a = tab.astype(np.float64).copy()
    for i in range(n):
        b = 1 << i
        idx = np.arange(1 << n)
        sel = idx[(idx & b) != 0]
        a[sel] -= a[sel ^ b]
    return a


def popcount(x):
    return np.array([bin(int(v)).count("1") for v in np.atleast_1d(x)])


def game_rows(d: Path, tag: dict):
    """Per-pair and per-unit summaries of one game directory (x8 file format)."""
    sub = pd.read_parquet(d / "subsets.parquet")
    units = pd.read_parquet(d / "units.parquet")
    cases = pd.read_parquet(d / "cases.parquet")
    perms = np.load(d / "perms.npz")
    P, U, PR = [], [], []
    for i in range(len(cases)):
        u = units[units.pair == i].sort_values("unit")
        nu = len(u)
        full = (1 << nu) - 1
        s = sub[sub.pair == i]
        v = dict(zip(s["mask"].astype(np.int64).tolist(), s["margin"].tolist()))
        v0 = v[0]
        val = {k_: x - v0 for k_, x in v.items()}
        vN = val[full]
        D = float(cases.margin_A[i] - cases.margin_B[i])
        singles = np.array([val[1 << x] for x in range(nu)])
        loo = np.array([vN - val[full & ~(1 << x)] for x in range(nu)])
        exact = len(val) == (1 << nu)
        rec = dict(**tag, pair=i, n_units=nu, D=D, vN=vN, vN_D=vN / D if abs(D) > 1e-6 else np.nan, mode="exact" if exact else "sampled",
                   sum_singles=singles.sum(), max_single=singles.max(), sum_loo=loo.sum())
        syn_e = [val[(1 << x) | (1 << y)] - val[1 << x] - val[1 << y] for x in range(nu) for y in range(x + 1, nu) if ((1 << x) | (1 << y)) in val]
        rec["syn_empty_mean"] = float(np.mean(syn_e)) if syn_e else np.nan
        rec["syn_empty_sum"] = float(np.sum(syn_e)) if syn_e else np.nan
        if exact:
            tab = np.array([val[mk] for mk in range(1 << nu)])
            phi = M.shapley_exact(tab, nu)
            it = M.interactions_exact(tab, nu)
            iu = np.triu_indices(nu, 1)
            a = mobius(tab, nu)
            order = popcount(np.arange(1 << nu))
            rec.update(h1=a[order == 1].sum(), h2=a[order == 2].sum(), h3p=a[order >= 3].sum(),
                       h1_abs=np.abs(a[order == 1]).sum(), h2_abs=np.abs(a[order == 2]).sum(), h3p_abs=np.abs(a[order >= 3]).sum(),
                       six_mean=float(it["shapley"][iu].mean()) if nu > 1 else np.nan,
                       six_max=float(it["shapley"][iu].max()) if nu > 1 else np.nan,
                       six_pos_share=float((it["shapley"][iu] > 0.05 * abs(vN)).mean()) if nu > 1 else np.nan,
                       syn_full_mean=float(it["full"][iu].mean()) if nu > 1 else np.nan)
            bk = M.best_k_exact(tab, nu)
            for K in (1, 2, 3):
                if K <= nu:
                    rec[f"best{K}"] = bk[K]
            prof = M.size_profile(tab, nu)
            for s_ in range(nu):
                PR.append(dict(**tag, pair=i, size=s_, size_frac=s_ / max(nu - 1, 1), n_units=nu, sum_marginal=float(prof[:, s_].sum()), vN=vN))
            sh_order = np.argsort(-phi, kind="stable")
            for K in (1, 2, 3):
                mk = 0
                for x in sh_order[:K]:
                    mk |= 1 << int(x)
                rec[f"shapley_top{K}"] = val[mk]
        else:
            pl = perms[f"pair{i}"]
            phi, se = M.shapley_permutations(pl, lambda mk: val[mk])
            pm = M.prefix_masks(pl)
            margs = np.zeros((len(pl), nu))
            for p_ in range(len(pl)):
                vals = np.array([val[int(x)] for x in pm[p_]])
                margs[p_] = np.diff(vals)                          # marginal at prefix size s (position s in the permutation)
            for s_ in range(nu):
                PR.append(dict(**tag, pair=i, size=s_, size_frac=s_ / max(nu - 1, 1), n_units=nu, sum_marginal=float(nu * margs[:, s_].mean()), vN=vN))
            syn_f = [vN - val[full & ~(1 << x)] - val[full & ~(1 << y)] + val[full & ~((1 << x) | (1 << y))]
                     for x in range(nu) for y in range(x + 1, nu) if full & ~((1 << x) | (1 << y)) in val]
            rec["syn_full_mean"] = float(np.mean(syn_f)) if syn_f else np.nan
        rec["max_shapley"] = float(np.max(phi))
        for x, r in enumerate(u.itertuples()):
            U.append(dict(**tag, pair=i, unit=x, layer=int(r.layer), expert=int(r.expert), active_A=bool(r.active_A), active_B=bool(r.active_B),
                          single=singles[x], loo=loo[x], shapley=phi[x], vN=vN, D=D))
        P.append(rec)
    return P, U, PR


def load_all():
    P, U, PR = [], [], []
    for model in ("llamamoe2_top2", "llamamoe2_res"):
        for task in TASKS:
            d = X3 / model / task / "moe"
            if complete(d):
                p, u, pr = game_rows(d, dict(item="X3", model=model, partition=model, game="moe", task=task))
                P += p; U += u; PR += pr
            for game in ("routed", "all"):
                d = X3 / "llama3_8b_instruct" / model / task / game
                if complete(d):
                    p, u, pr = game_rows(d, dict(item="X3", model="llama3_8b_instruct", partition=model, game=game, task=task))
                    P += p; U += u; PR += pr
    for model in ("qwen3_4b", "llama31_8b", "mistral7b"):
        for task in TASKS:
            d = X4 / model / task
            if not complete(d):
                continue
            for game in ("game", "sub"):
                p, u, pr = game_rows(d / game, dict(item="X4", model=model, partition="-", game=game, task=task))
                P += p; U += u; PR += pr
    return pd.DataFrame(P), pd.DataFrame(U), pd.DataFrame(PR)


def ratio(df, num, den="vN"):
    return df[num].sum() / df[den].sum()


def md(df, nd=3):
    cols = list(df.columns)
    s = "| " + " | ".join(str(c) for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in df.itertuples(index=False):
        s += "| " + " | ".join("" if isinstance(v, float) and not np.isfinite(v) else (f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v))
                               for v in r) + " |\n"
    return s


def summarise(P: pd.DataFrame, PR: pd.DataFrame, U: pd.DataFrame):
    """Ratio-of-sums summaries per (item, model, partition, game, task) and pooled over tasks."""
    keys = ["item", "model", "partition", "game"]
    rows = []
    for grp, g in list(P.groupby(keys + ["task"])) + [(k_ + ("all tasks",), g) for k_, g in P.groupby(keys)]:
        d = dict(zip(keys + ["task"], grp))
        d.update(pairs=len(g), n_units=g.n_units.mean(), vN_D=ratio(g, "vN", "D"), singles=ratio(g, "sum_singles"), max_single=ratio(g, "max_single"),
                 loo=ratio(g, "sum_loo"), max_shapley=ratio(g, "max_shapley"), syn_empty_sum=ratio(g, "syn_empty_sum"))
        if "h1" in g and g.h1.notna().any():
            gg = g[g.h1.notna()]
            d.update(h1=ratio(gg, "h1"), h2=ratio(gg, "h2"), h3p=ratio(gg, "h3p"),
                     h_abs_ge3_share=float(gg.h3p_abs.sum() / (gg.h1_abs + gg.h2_abs + gg.h3p_abs).sum()),
                     six_mean_n=float((gg.six_mean / gg.vN.where(gg.vN.abs() > 0.5)).mean()),
                     best1=ratio(gg, "best1") if "best1" in gg else np.nan, best3=ratio(gg, "best3") if "best3" in gg else np.nan)
        rows.append(d)
    S = pd.DataFrame(rows)
    pf = []
    for grp, g in PR.groupby(keys):
        g = g.copy()
        g["fb"] = np.round(g.size_frac * 4) / 4
        x = g.groupby("fb").apply(lambda h: h.sum_marginal.sum() / h.vN.sum(), include_groups=False)
        pf.append(dict(zip(keys, grp), **{f"profile@{k_:.2f}": v_ for k_, v_ in x.items()}))
    return S, pd.DataFrame(pf)


def x3_partition_overlap():
    """How the top-2 partition and the residual partition relate (shared neuron sets per group pair, layers 0-2)."""
    a, b = X3 / "map_llamamoe2_top2.parquet", X3 / "map_llamamoe2_res.parquet"
    if not (a.exists() and b.exists()):
        return None
    A, B = pd.read_parquet(a), pd.read_parquet(b)
    out = []
    for l in sorted(A.layer.unique()):
        x = A[A.layer == l].set_index("parent").group
        y = B[B.layer == l].set_index("parent").group.reindex(x.index)
        ct = pd.crosstab(x, y)
        out.append(dict(layer=int(l), max_share_per_top2_group=float((ct.max(1) / ct.sum(1)).mean()),
                        residual_group_spread=int((ct[7] > 0).sum()) if 7 in ct.columns else -1))
    return pd.DataFrame(out)


def main():
    P, U, PR = load_all()
    if not len(P):
        print("no games yet")
        return
    (X3 / "analysis_pairs.parquet").parent.mkdir(parents=True, exist_ok=True)
    P.to_parquet(X3 / "analysis_pairs.parquet", index=False)
    U.to_parquet(X3 / "analysis_units.parquet", index=False)
    PR.to_parquet(X3 / "analysis_profile.parquet", index=False)
    S, PF = summarise(P, PR, U)
    S.to_parquet(X3 / "analysis_summary.parquet", index=False)
    t = "# Phase 11 X3 / X4: early-site games, MoE experts vs neuron groups of the dense parent; neurons inside a dense layer-0 MLP\n\n"
    t += "Generated by scripts/relp_p11_moe_games_analyze.py (agent p11-moe). SVA, first 40 discovery pairs per task, the changed noun. " \
         "Ratios are ratios of sums over pairs: vN_D = v(N) / (F_A - F_B); singles / max_single / loo / max_shapley / syn_empty_sum = sum of " \
         "single patches, the largest single patch, sum of leave-one-out effects, the largest Shapley value, the sum of pairwise synergies at " \
         "the empty set, each / v(N). Exhaustive games: h1 / h2 / h3p = share of v(N) in Harsanyi dividends of order 1 / 2 / >= 3 (signed; " \
         "h1 = singles), h_abs_ge3_share = share of the absolute dividend mass at order >= 3, six_mean_n = mean pairwise Shapley interaction " \
         "index / v(N), best1 / best3 = best single / best 3-set value / v(N).\n\n"
    cols = [c for c in ["item", "model", "partition", "game", "task", "pairs", "n_units", "vN_D", "singles", "max_single", "loo", "max_shapley",
                        "syn_empty_sum", "h1", "h2", "h3p", "h_abs_ge3_share", "six_mean_n", "best1", "best3"] if c in S]
    t += "## Per game (pooled over tasks)\n\n" + md(S[S.task == "all tasks"][cols], 3) + "\n"
    t += "## Per game and task\n\n" + md(S[S.task != "all tasks"][cols], 3) + "\n"
    t += "## Per-size marginal profile (sum over units of the mean marginal contribution at coalition size s, / v(N); s as a fraction of " \
         "n - 1, binned to quarters; additive = 1 everywhere, AND-like rises, OR-like falls)\n\n" + md(PF, 3) + "\n"
    ov = x3_partition_overlap()
    if ov is not None:
        t += "## X3: top-2 partition vs residual partition of the parent's neurons\n\nmax_share_per_top2_group = mean over the 8 top-2 groups of the " \
             "largest share of its neurons that fall into one group of the residual model; residual_group_spread = number of top-2 groups the " \
             "residual MLP's neurons come from.\n\n" + md(ov, 3) + "\n"
    # X3 unit tables: which group / expert carries the Shapley mass
    u3 = U[U.item == "X3"]
    if len(u3):
        g = u3.groupby(["model", "partition", "game", "layer", "expert"]).agg(pairs=("shapley", "size"), shapley=("shapley", "mean"),
                                                                              single=("single", "mean"), loo=("loo", "mean")).reset_index()
        g = g.sort_values(["partition", "game", "shapley"], ascending=[True, True, False]).groupby(["partition", "game"]).head(6)
        t += "## X3: largest Shapley values per game (logits, mean over the pairs in which the unit is a player; expert -1 = whole MLP)\n\n" + md(g, 3) + "\n"
    # X4 budget curves
    bud = []
    for model in ("qwen3_4b", "llama31_8b", "mistral7b"):
        for task in TASKS:
            f = X4 / model / task / "budget.parquet"
            if f.exists():
                b = pd.read_parquet(f)
                b["model"], b["task"] = model, task
                bud.append(b)
    if bud:
        B = pd.concat(bud)
        B.to_parquet(X4 / "analysis_budget.parquet", index=False)
        top = B[B.k == B.groupby("model").k.transform("max")][["model", "task", "pair", "order", "value"]].rename(columns={"value": "vMLP"})
        Bm = B.merge(top, on=["model", "task", "pair", "order"])
        Bm["kk"] = np.where(Bm.k == Bm.groupby("model").k.transform("max"), "all", Bm.k.astype(str))
        g = Bm.groupby(["model", "order", "kk"]).apply(lambda h: h.value.sum() / h.vMLP.sum(), include_groups=False).unstack("kk")
        g = g[[c for c in sorted([c for c in g.columns if c != "all"], key=int)] + ["all"]]
        t += "## X4: budget curves (value of the top-k layer-0 neurons / value of the whole layer-0 MLP; orders: exact = by mean exact single " \
             "effect (then IG), ig = IG over the inputs signed, ig_abs = |IG|; pooled over tasks)\n\n" + md(g.reset_index(), 2) + "\n"
        need = []
        for (model, order), h in Bm.groupby(["model", "order"]):
            c = h.groupby("k").apply(lambda q: q.value.sum() / q.vMLP.sum(), include_groups=False)
            k50 = next((int(k_) for k_, v_ in c.items() if v_ >= 0.5), np.nan)
            k80 = next((int(k_) for k_, v_ in c.items() if v_ >= 0.8), np.nan)
            need.append(dict(model=model, order=order, k50=k50, k80=k80))
        t += "Smallest budget reaching 50 % / 80 % of the layer-0 MLP's effect:\n\n" + md(pd.DataFrame(need), 0) + "\n"
    u4 = U[(U.item == "X4") & (U.game == "game")]
    if len(u4):
        g = u4.assign(rest=u4.expert < 0).groupby(["model", "rest"]).apply(lambda h: h.shapley.sum() / h.groupby(["task", "pair"]).vN.first().sum(),
                                                                         include_groups=False).unstack("rest")
        t += "## X4: Shapley share of the top neurons vs the rest of the layer-0 MLP (game with 'rest' as one player)\n\n" + md(g.reset_index(), 3) + "\n"
    TAB.write_text(t)
    figure(S, PR)
    print(S[S.task == "all tasks"][cols].round(3).to_string())


def figure(S, PR):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for grp, g in PR.groupby(["item", "model", "partition", "game"]):
        g = g.copy()
        g["fb"] = np.round(g.size_frac * 8) / 8
        x = g.groupby("fb").apply(lambda h: h.sum_marginal.sum() / h.vN.sum(), include_groups=False)
        lab = f"{grp[1]} {grp[3]}" + (f" ({grp[2].replace('llamamoe2_', '')})" if grp[0] == "X3" and grp[1].startswith("llama3") else "")
        ax[0 if grp[0] == "X3" else 1].plot(x.index, x.values, marker="o", label=lab)
    for a_, ti in zip(ax, ("X3: LLaMA-MoE experts vs parent neuron groups", "X4: neurons of the dense layer-0 MLP")):
        a_.axhline(1, color="grey", lw=0.6, ls=":")
        a_.set_xlabel("coalition size / (n - 1)")
        a_.set_ylabel("sum of mean marginals / v(N)")
        a_.set_title(ti, fontsize=10)
        a_.legend(fontsize=7)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=130)


if __name__ == "__main__":
    main()
