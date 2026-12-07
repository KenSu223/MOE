#!/usr/bin/env python3
"""Phase 10, X8 analysis (CPU, .venv-analysis): the joint-effect reference at the early site.

Reads results/relp_sva_moe/<model>/paper/<task>/p10_x8 (scripts/relp_moe_p10_methods_run.py x8) and every method's existing
per-pair scores (scripts/relp_moe_p10_methods_common.method_scores). Game per pair: players = experts routed at the subject token
in layers 0-2 in A or B (dense: the MLP of each layer), v(S) = F(B with S's contributions from A) - F(B) (denoise, exact patch).

Per pair: Shapley values (exact from all 2^n subsets, or Monte-Carlo from antithetic permutations with SE), Banzhaf values and
pairwise interactions (Shapley interaction index; synergy at the empty set and at the full set), greedy and best-K sets (exact),
synergy = v(N) - sum of singles. Per method (signed scores): sum over the early units / v(N), per-pair Pearson / Spearman with the
Shapley values, top-1 agreement, value of its top-K set / v(N) (all subsets known -> direct lookup; sampled pairs -> the method's
top-K sets were patched explicitly).

Outputs: results/relp_p10/shapley/{x8_units.parquet, x8_pairs.parquet, x8_methods.parquet, x8_sets.parquet, x8_interactions.parquet},
results/tables/relp_moe_p10_shapley.md, figures results/figures/relp_moe_p10_shapley_{scatter,sets,game}.png.
Usage: python scripts/relp_moe_p10_methods_x8_analyze.py [--models ...] [--sub p10_x8] [--out-tag ''] [--root results/relp_sva_moe]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p10_methods_common as C  # noqa: E402
from moetrace import relp_moe_p10_methods as M  # noqa: E402

METHODS = ["single", "relp_B", "relp_A", "grad_B", "ig_std", "ig_path", "relp_path", "path_grad", "igact", "igact_A", "igact_relp"]


def _corr(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _spear(x, y):
    from scipy.stats import spearmanr
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(spearmanr(x, y).correlation)


def analyse_cell(model: str, task: str, xdir: Path, p7: Path):
    meta = json.loads((xdir / "run_meta.json").read_text())
    if meta.get("status") != "complete":
        return None
    sub = pd.read_parquet(xdir / "subsets.parquet")
    units = pd.read_parquet(xdir / "units.parquet")
    cases = pd.read_parquet(xdir / "cases.parquet")
    perms = np.load(xdir / "perms.npz")
    msets = json.loads((xdir / "method_sets.json").read_text())
    layers, pos = meta["layers"], meta["position"]
    n = len(cases)
    E = int(units.expert.max()) + 1
    E = max(E, 1)
    # the engine's E (unrouted experts never appear); method_scores needs the full width
    E_full = {"qwen3": 128, "olmoe": 64, "mixtral": 8, "mixtral22": 8}.get(model, 1)
    sc = C.method_scores(p7, n, layers, pos, max(E, E_full))
    nrows = sc.pop("_n_rows")
    rows_u, rows_p, rows_s, rows_i = [], [], [], []
    for i in range(n):
        u = units[units.pair == i].sort_values("unit")
        nu = len(u)
        full = (1 << nu) - 1
        s = sub[sub.pair == i]
        v = dict(zip(s["mask"].astype(np.int64).tolist(), s["margin"].tolist()))
        v0 = v[0]
        val = {k_: x - v0 for k_, x in v.items()}
        vN = val[full]
        D = float(cases.margin_A[i] - cases.margin_B[i])
        exact = cases["mode"][i] == "exact"
        singles = np.array([val[1 << x] for x in range(nu)])
        loo = np.array([vN - val[full & ~(1 << x)] for x in range(nu)])
        if exact:
            tab = np.array([val[mk] for mk in range(1 << nu)])
            phi = M.shapley_exact(tab, nu)
            se = np.zeros(nu)
            bz = M.banzhaf_exact(tab, nu)
            it = M.interactions_exact(tab, nu)
            greedy = M.greedy_exact(tab, nu)
            prof = M.size_profile(tab, nu)
            ti = int(np.argmax(phi))
            for s_ in range(nu):
                rows_i.append(dict(model=model, task=task, pair=i, profile=True, size_frac=s_ / max(nu - 1, 1), size=s_,
                                   n_units=nu, sum_marginal=float(prof[:, s_].sum()), top_marginal=float(prof[ti, s_]),
                                   top_layer=int(u.layer.values[ti]), top_expert=int(u.expert.values[ti]), vN=vN))
            bestk = M.best_k_exact(tab, nu)
            sh_order = np.argsort(-phi, kind="stable")
        else:
            pl = perms[f"pair{i}"]
            phi, se = M.shapley_permutations(pl, lambda mk: val[mk])
            bz = np.full(nu, np.nan)
            it = {"empty": np.zeros((nu, nu)), "full": np.zeros((nu, nu)), "shapley": np.full((nu, nu), np.nan)}
            for x in range(nu):
                for y in range(x + 1, nu):
                    bx, by = 1 << x, 1 << y
                    it["empty"][x, y] = it["empty"][y, x] = val[bx | by] - val[bx] - val[by]
                    it["full"][x, y] = it["full"][y, x] = vN - val[full & ~bx] - val[full & ~by] + val[full & ~(bx | by)]
            greedy, bestk, sh_order = None, None, None
        # per-unit table
        for x, r in enumerate(u.itertuples()):
            d = dict(model=model, task=task, pair=i, unit=x, layer=r.layer, expert=r.expert, active_A=r.active_A,
                     active_B=r.active_B, shapley=phi[x], shapley_se=se[x], banzhaf=bz[x], single_own=singles[x],
                     leave_one_out=loo[x], vN=vN, D=D)
            for meth in METHODS:
                if meth in sc and i < nrows.get(meth, n):
                    d[meth] = float(sc[meth][i, layers.index(r.layer), r.expert])
            rows_u.append(d)
        # interactions: the pair of units with the largest |Shapley interaction| (exact) or |synergy at empty| (sampled)
        key = "shapley" if exact else "empty"
        iu = np.triu_indices(nu, 1)
        for x, y in zip(*iu):
            rows_i.append(dict(model=model, task=task, pair=i, a=int(x), b=int(y), layer_a=int(u.layer.values[x]),
                               layer_b=int(u.layer.values[y]), expert_a=int(u.expert.values[x]), expert_b=int(u.expert.values[y]),
                               shapley_ix=float(it["shapley"][x, y]), synergy_empty=float(it["empty"][x, y]),
                               synergy_full=float(it["full"][x, y]), vN=vN))
        # per-layer values (whole layer = all units of that layer)
        lay_val = {}
        for l in layers:
            mk = 0
            for x in np.flatnonzero(u.layer.values == l):
                mk |= 1 << int(x)
            lay_val[l] = val.get(mk, np.nan)
        rows_p.append(dict(model=model, task=task, pair=i, mode=cases["mode"][i], n_units=nu, D=D, vN=vN,
                           sum_singles=float(singles.sum()), max_single=float(singles.max()), sum_loo=float(loo.sum()),
                           sum_shapley=float(phi.sum()), max_shapley=float(phi.max()),
                           **{f"layer{l}": lay_val[l] for l in layers}))
        # set values: method top-K (signed), Shapley top-K, greedy, best-K
        Ks = range(1, nu + 1)
        for meth in METHODS + ["single_own", "shapley"]:
            if meth == "single_own":
                score = singles
            elif meth == "shapley":
                score = phi
            elif meth in sc and i < nrows.get(meth, n):
                score = np.array([sc[meth][i, layers.index(l), e] for l, e in zip(u.layer.values, u.expert.values)])
            else:
                continue
            order = np.argsort(-score, kind="stable")
            for K in Ks:
                mk = 0
                for x in order[:K]:
                    mk |= 1 << int(x)
                if mk in val:
                    rows_s.append(dict(model=model, task=task, pair=i, method=meth, K=K, value=val[mk], vN=vN, D=D, n_units=nu))
        gfile = xdir.parent / "p10_x8greedy" / "greedy.parquet"
        if greedy is None and gfile.exists():
            gd = pd.read_parquet(gfile)
            gd = gd[gd.pair == i].sort_values("step")
            greedy = [(int(r.unit), float(r.value)) for r in gd.itertuples()]
            for K, (_, gv) in enumerate(greedy, 1):
                rows_s.append(dict(model=model, task=task, pair=i, method="greedy", K=K, value=gv, vN=vN, D=D, n_units=nu))
            greedy = None
        if greedy is not None:
            for K, (_, gv) in enumerate(greedy, 1):
                rows_s.append(dict(model=model, task=task, pair=i, method="greedy", K=K, value=gv, vN=vN, D=D, n_units=nu))
            for K in Ks:
                rows_s.append(dict(model=model, task=task, pair=i, method="best", K=K, value=float(bestk[K]), vN=vN, D=D, n_units=nu))
    return pd.DataFrame(rows_u), pd.DataFrame(rows_p), pd.DataFrame(rows_s), pd.DataFrame(rows_i)


def method_metrics(U: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, task), g in U.groupby(["model", "task"]):
        vN_tot = g.drop_duplicates("pair").vN.sum()
        for meth in METHODS + ["single_own", "banzhaf"]:
            if meth not in g.columns:
                continue
            h = g.dropna(subset=[meth])
            if h.empty:
                continue
            pr = [p for p, q in h.groupby("pair")]
            per_r = [_corr(q[meth].values, q.shapley.values) for _, q in h.groupby("pair")]
            per_s = [_spear(q[meth].values, q.shapley.values) for _, q in h.groupby("pair")]
            top1 = [int(q[meth].values.argmax() == q.shapley.values.argmax()) for _, q in h.groupby("pair")]
            vsub = h.drop_duplicates("pair").vN.sum()
            out.append(dict(model=model, task=task, method=meth, pairs=len(pr),
                            sum_over_vN=float(h[meth].sum() / vsub) if vsub else np.nan,
                            pearson_pair=float(np.nanmean(per_r)), spearman_pair=float(np.nanmean(per_s)),
                            pearson_pooled=_corr(h[meth].values, h.shapley.values),
                            slope_shapley_on_method=float(np.polyfit(h[meth].values, h.shapley.values, 1)[0]) if h[meth].std() > 0 else np.nan,
                            top1_agree=float(np.mean(top1)), vN_total=float(vN_tot)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["mixtral22", "mixtral", "qwen3", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b"])
    ap.add_argument("--sub", default="p10_x8")
    ap.add_argument("--root", type=Path, default=ROOT / "results/relp_sva_moe")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/relp_p10/shapley")
    ap.add_argument("--table", type=Path, default=ROOT / "results/tables/relp_moe_p10_shapley.md")
    ap.add_argument("--fig-prefix", default=str(ROOT / "results/figures/relp_moe_p10_shapley"))
    a = ap.parse_args()
    parts = {k: [] for k in ("U", "P", "S", "I")}
    for model in a.models:
        for task in C.TASKS:
            p7 = a.root / model / "paper" / task
            xdir = p7 / a.sub
            if not (xdir / "run_meta.json").exists():
                continue
            r = analyse_cell(model, task, xdir, p7)
            if r is None:
                continue
            for k_, df in zip("UPSI", r):
                parts[k_].append(df)
            print(f"{model}/{task}: {len(r[1])} pairs", flush=True)
    if not parts["U"]:
        print("no complete X8 cells")
        return
    U, P, S, I = (pd.concat(parts[k_], ignore_index=True) for k_ in "UPSI")
    if "profile" in I.columns:
        PR = I[I.profile == True].drop(columns=[c for c in ("a", "b", "layer_a", "layer_b", "expert_a", "expert_b", "shapley_ix",  # noqa: E712
                                                            "synergy_empty", "synergy_full") if c in I.columns])
        I = I[I.profile != True].drop(columns=[c for c in ("profile", "size_frac", "size", "n_units", "sum_marginal", "top_marginal",  # noqa: E712
                                                           "top_layer", "top_expert") if c in I.columns])
        PR.to_parquet(a.out_dir / "x8_profile.parquet", index=False) if a.out_dir.mkdir(parents=True, exist_ok=True) is None else None
    else:
        PR = pd.DataFrame()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    U.to_parquet(a.out_dir / "x8_units.parquet", index=False)
    P.to_parquet(a.out_dir / "x8_pairs.parquet", index=False)
    S.to_parquet(a.out_dir / "x8_sets.parquet", index=False)
    I.to_parquet(a.out_dir / "x8_interactions.parquet", index=False)
    MM = method_metrics(U)
    MM.to_parquet(a.out_dir / "x8_methods.parquet", index=False)
    write_table(U, P, S, I, MM, a.table, PR)
    try:
        figures(U, P, S, MM, a.fig_prefix, PR)
    except Exception as e:  # noqa: BLE001
        print("figures failed:", e)


def write_table(U, P, S, I, MM, path: Path, PR=None):
    L = []
    L.append("# X8: joint-effect reference at the early site (Shapley values of the subject-token units, layers 0-2)\n")
    L.append("Generated by `scripts/relp_moe_p10_methods_x8_analyze.py`. Game per pair: players = experts routed at the subject "
             "token in layers 0-2 in A or B (dense: the layer's MLP); v(S) = F(B with S patched from A) - F(B) (exact, denoise). "
             "D = F_A - F_B. Ratios are ratios of sums over pairs.\n")
    L.append("## 1. The game: how the early-site effect is shared\n")
    L.append("| model | task | pairs | units / pair | v(N) / D | sum of singles / v(N) | best single / v(N) | max Shapley / v(N) | "
             "synergy v(N) - sum singles (logits) | sum leave-one-out / v(N) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for (m, t), g in P.groupby(["model", "task"], sort=False):
        vN = g.vN.sum()
        L.append(f"| {C.LABEL.get(m, m)} | {t} | {len(g)} | {g.n_units.mean():.1f} | {vN / g.D.sum():.2f} | "
                 f"{g.sum_singles.sum() / vN:.2f} | {g.max_single.sum() / vN:.2f} | {g.max_shapley.sum() / vN:.2f} | "
                 f"{(g.vN - g.sum_singles).mean():+.2f} | {g.sum_loo.sum() / vN:.2f} |")
    L.append("\n## 2. Which method's scores approximate the Shapley value\n")
    L.append("Per model, mean over tasks. sum / v(N): the method's scores summed over the early units, over the joint effect. "
             "r(pair): Pearson with the Shapley values over a pair's units, mean over pairs. top-1: same best unit.\n")
    meths = [x for x in ["single_own", "single", "relp_B", "relp_A", "grad_B", "ig_std", "ig_path", "relp_path", "path_grad", "igact",
                         "igact_A", "igact_relp", "banzhaf"] if x in set(MM.method)]
    for metric, name in (("sum_over_vN", "sum / v(N)"), ("pearson_pair", "r(pair)"), ("top1_agree", "top-1 agreement")):
        L.append(f"\n**{name}**\n")
        L.append("| model | " + " | ".join(C.METHOD_LABEL.get(x, x.replace("single_own", "single patches (this pass)")) for x in meths) + " |")
        L.append("|---|" + "---|" * len(meths))
        for m, g in MM.groupby("model", sort=False):
            cells = []
            for x in meths:
                h = g[g.method == x]
                cells.append(f"{h[metric].mean():.2f}" if len(h) else "-")
            L.append(f"| {C.LABEL.get(m, m)} | " + " | ".join(cells) + " |")
    L.append("\n## 3. Value of each method's top-K set (share of v(N); signed rankings)\n")
    order = ["best", "greedy", "shapley", "single_own", "single", "relp_B", "grad_B", "ig_std", "ig_path", "relp_path", "igact", "igact_relp"]
    for K in (1, 2, 3):
        L.append(f"\n**K = {K}**\n")
        ms = [x for x in order if x in set(S.method)]
        L.append("| model | task | " + " | ".join(ms) + " |")
        L.append("|---|---|" + "---|" * len(ms))
        for (m, t), g in S[S.K == K].groupby(["model", "task"], sort=False):
            cells = []
            for x in ms:
                h = g[g.method == x]
                cells.append(f"{h.value.sum() / h.vN.sum():.2f}" if len(h) else "-")
            L.append(f"| {C.LABEL.get(m, m)} | {t} | " + " | ".join(cells) + " |")
    L.append("\n## 4. Interactions\n")
    L.append("Per pair the strongest pairwise interaction (largest |Shapley interaction index| for exhaustive pairs, |synergy at the "
             "empty set| for sampled pairs), mean over pairs, and the share of the pair's v(N).\n")
    L.append("| model | task | mean top |interaction| / v(N) | sign of the top interaction (+ = complementary, - = redundant) | "
             "mean synergy at empty set over all unit pairs | at full set |")
    L.append("|---|---|---|---|---|---|")
    for (m, t), g in I.groupby(["model", "task"], sort=False):
        col = "shapley_ix" if g.shapley_ix.notna().all() else "synergy_empty"
        top = g.loc[g.groupby("pair")[col].apply(lambda s: s.abs().idxmax())]
        L.append(f"| {C.LABEL.get(m, m)} | {t} | {(top[col].abs() / top.vN).mean():.2f} | {np.mean(top[col] > 0):.2f} + | "
                 f"{g.synergy_empty.mean():+.3f} | {g.synergy_full.mean():+.3f} |")
    if PR is not None and len(PR):
        L.append("\n## 4b. Marginal contribution by coalition size (exhaustive pairs)\n")
        L.append("Sum over units of the mean marginal contribution at coalition size s, over v(N) (additive game: 1 at every s; "
                 "s = 0 = sum of single patches, s = n - 1 = sum of leave-one-out effects; Shapley = mean over s). Columns: s / (n - 1).\n")
        bins = [0, 0.25, 0.5, 0.75, 1.0]
        L.append("| model | task | " + " | ".join(f"s/(n-1) = {b:.2f}" for b in bins) + " | strongest unit's marginal at s = 0 / at s = n - 1 (logits) |")
        L.append("|---|---|" + "---|" * (len(bins) + 1))
        for (m, t), g in PR.groupby(["model", "task"], sort=False):
            cells = []
            for b in bins:
                h = g.loc[g.groupby("pair").size_frac.apply(lambda x: (x - b).abs().idxmin())]
                cells.append(f"{h.sum_marginal.sum() / h.vN.sum():.2f}")
            t0 = g[g["size"] == 0].top_marginal.mean()
            t1 = g[g.size_frac == 1.0].top_marginal.mean()
            L.append(f"| {C.LABEL.get(m, m)} | {t} | " + " | ".join(cells) + f" | {t0:.2f} / {t1:.2f} |")
    L.append("\n## 5. Which units carry the Shapley mass (mean Shapley value per (layer, expert), top 5 per cell)\n")
    for (m, t), g in U.groupby(["model", "task"], sort=False):
        n = g.pair.nunique()
        agg = g.groupby(["layer", "expert"]).agg(phi=("shapley", "sum"), single=("single_own", "sum"), cnt=("pair", "size"))
        agg = (agg / n).assign(cnt=lambda d: d.cnt * n).sort_values("phi", ascending=False).head(5)
        s = "; ".join(f"L{l}E{e:03d} phi {r.phi:.2f} single {r.single:.2f} ({int(r.cnt)} pairs)" for (l, e), r in agg.iterrows())
        L.append(f"- {C.LABEL.get(m, m)} {t}: {s}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")
    print("wrote", path)


def figures(U, P, S, MM, prefix, PR=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = list(dict.fromkeys(U.model))
    show = [x for x in ["single_own", "relp_B", "ig_std", "ig_path", "igact"] if x in U.columns or x == "single_own"]
    fig, axes = plt.subplots(len(models), len(show), figsize=(3.0 * len(show), 2.8 * len(models)), squeeze=False)
    for r, m in enumerate(models):
        g = U[U.model == m]
        for c, meth in enumerate(show):
            ax = axes[r, c]
            if meth not in g.columns or g[meth].isna().all():
                ax.axis("off")
                continue
            h = g.dropna(subset=[meth])
            ax.scatter(h[meth], h.shapley, s=4, alpha=0.4, c=h.layer, cmap="viridis")
            lo = min(h[meth].min(), h.shapley.min())
            hi = max(h[meth].max(), h.shapley.max())
            ax.plot([lo, hi], [lo, hi], color="grey", lw=0.6)
            ax.set_title(f"{C.LABEL.get(m, m)}\n{C.METHOD_LABEL.get(meth, 'single patches')}", fontsize=7)
            if c == 0:
                ax.set_ylabel("Shapley value (logits)", fontsize=7)
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(f"{prefix}_scatter.png", dpi=130)
    plt.close(fig)
    # set curves
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.0), squeeze=False)
    for c, m in enumerate(models):
        ax = axes[0, c]
        g = S[S.model == m]
        for meth in ["best", "greedy", "shapley", "single_own", "relp_B", "ig_std", "ig_path", "igact"]:
            h = g[g.method == meth]
            if h.empty:
                continue
            cur = h.groupby("K").apply(lambda d: d.value.sum() / d.vN.sum())
            cur = cur[cur.index <= 12]
            ax.plot(cur.index, cur.values, marker="o", ms=2, lw=1, label=C.METHOD_LABEL.get(meth, meth).replace("single_own", "single"))
        ax.set_title(C.LABEL.get(m, m), fontsize=8)
        ax.set_xlabel("K (units of the early site)", fontsize=7)
        ax.set_ylabel("v(top-K) / v(N)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.axhline(1, color="grey", lw=0.5)
    axes[0, -1].legend(fontsize=5, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{prefix}_sets.png", dpi=130)
    plt.close(fig)
    if PR is not None and len(PR):
        cells = list(PR.groupby(["model", "task"], sort=False).groups)
        mods = list(dict.fromkeys(m for m, _ in cells))
        fig, axes = plt.subplots(1, len(mods), figsize=(3.2 * len(mods), 2.8), squeeze=False)
        for c, m in enumerate(mods):
            ax = axes[0, c]
            for (m2, t), g in PR.groupby(["model", "task"], sort=False):
                if m2 != m:
                    continue
                cur = g.groupby(g.size_frac.round(2)).apply(lambda d: d.sum_marginal.sum() / d.vN.sum())
                ax.plot(cur.index, cur.values, marker="o", ms=2, lw=1, label=t)
            ax.axhline(1, color="grey", lw=0.5)
            ax.set_title(C.LABEL.get(m, m), fontsize=8)
            ax.set_xlabel("coalition size s / (n - 1)", fontsize=7)
            ax.set_ylabel("sum of marginals / v(N)", fontsize=7)
            ax.tick_params(labelsize=6)
            ax.legend(fontsize=5)
        fig.tight_layout()
        fig.savefig(f"{prefix}_profile.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
