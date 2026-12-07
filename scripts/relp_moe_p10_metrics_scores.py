"""Phase 10 A3 follow-up (CPU): the literature review's recommended scores (docs/lit/circuit_evaluation.md section 3.3) and
Shi et al.'s tests against random circuits, on the SVA held-out add-back.

Scores per (model, task, ranking), on the log-K grid K_j = 1, 2, 5, 10, 20, 50, 100, 200 (a K at or above the number of eligible
units takes the full eligible set's value), trapezoid weights on log K (central half-differences inside, half-intervals at the
ends; the CRS form of Vaidyanathan et al. 2026):
  capped curves R = clip(rescue, 0, 1), F = clip(faithfulness, 0, 1), N = clip(1 - completeness value, 0, 1)
  A_R, A_F, A_N = weighted means;  G = A_F + A_N - 1 (log-K area between the capped keep and remove curves = Bluecher et al.'s
  symmetric relevance gain with log weights);  H = 3 / (1/A_R + 1/A_F + 1/A_N);  CMD = weighted mean |1 - faithfulness| (uncapped)
  chance-corrected (MoE only: the matched random sets of p9_addback, RelP's layer / position counts, 3 seeds averaged):
  G - G_rand and H_cc = harmonic mean of (A - A_rand) / (1 - A_rand) over the three tests.
  small-K versions on K = 1 ... 20.
Definedness (the review: "H undefined, keep fails at all K"): keep fails at K if the 95 % bootstrap lower bound of
keep(K) - keep_random(K) is <= 0 (MoE) or of keep(K) is <= 0 (dense: no random reference stored); G and H are flagged undefined
when keep fails at every K of the grid.
Shi et al. (2410.13032) sufficiency / partial-necessity tests, adapted: per held-out row, does the ranking's K-set beat the matched
random set (mean margin of the 3 seeds) - higher margin under rescue and keep, lower under remove; one-sided binomial test of the
win rate against q* = 0.5; Holm correction within each (model, ranking, test) over tasks x budgets. Shi et al. draw many random
circuits and test over circuits; we have three random sets per budget, so the probability is over held-out inputs.
Outputs: results/relp_p10/metrics/scores{,_shi}.parquet, results/tables/relp_moe_p10_combined_scores.md,
results/tables/relp_moe_p10_tests_random.md, results/figures/relp_moe_p10_combined_scores.png.
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relp_moe_p10_metrics_common as C  # noqa: E402
import relp_moe_p10_metrics_plot as P  # noqa: E402

plt = P.plt
METHODS = C.CORE7
EXTRA = ("igact10_signed", "hybrid10_signed", "nom_relp_50", "lu")
KGRID = (1, 2, 5, 10, 20, 50, 100, 200)
KSMALL = (1, 2, 5, 10, 20)
B = 400


def logw(ks):
    lk = np.log(np.asarray(ks, float))
    w = np.zeros(len(lk))
    w[0] = (lk[1] - lk[0]) / 2
    w[-1] = (lk[-1] - lk[-2]) / 2
    w[1:-1] = (lk[2:] - lk[:-2]) / 2
    return w / w.sum()


def on_kgrid(budgets, V, n_el, V_all, ks):
    """V [len(budgets), R] -> [len(ks), R]: measured budgets, the full eligible set at K >= n_el, log-linear in between."""
    b = np.asarray(budgets, float)
    xs = np.append(b, float(n_el)) if V_all is not None else b
    Ys = np.vstack([V, V_all[None]]) if V_all is not None else V
    o = np.argsort(xs)
    xs, Ys = xs[o], Ys[o]
    out = []
    for k in ks:
        kk = min(float(k), xs[-1])
        j = np.searchsorted(xs, kk)
        if j < len(xs) and xs[j] == kk:
            out.append(Ys[j])
        else:
            t = (np.log(kk) - np.log(xs[j - 1])) / (np.log(xs[j]) - np.log(xs[j - 1]))
            out.append(Ys[j - 1] * (1 - t) + Ys[j] * t)
    return np.vstack(out)


def cell_curves(model, task):
    """{ranking: {kind: [len(KGRID), B + 1]}} (random: seed mean) and per-row margins for the Shi tests."""
    cell = C.MergedCell(model, task, "expert_position")
    w = cell.boot_weights(B, seed=zlib.crc32(f"scores/{model}/{task}".encode()))
    cv = cell.curves(np.vstack([np.ones(len(cell.rows)), w]))
    lab = cell.labels
    ia = lab.index[lab.ranking == "all"]
    n_el = int(lab.loc[ia[0], "budget"]) if len(ia) else None
    out = {}
    alias = C.alias_for(set(lab.ranking))
    for meth in METHODS + EXTRA + ("random",):
        if meth == "random" and not C.ARCH[model]["moe"]:
            continue
        src = alias.get(meth, meth)
        idx = lab.index[lab.ranking == src]
        if len(idx) == 0:
            continue
        d = {}
        for kind in C.TESTS:
            V = pd.DataFrame(cv[kind][idx]).assign(budget=lab.loc[idx, "budget"].values).groupby("budget").mean()
            d[kind] = on_kgrid(V.index.to_numpy(), V.to_numpy(), n_el, cv[kind][ia[0]] if len(ia) else None, KGRID)
        # faithfulness with the twin as reference (p10-x1's p10_kcf, labels '<name>@p10_kcf'), where it exists
        kidx = lab.index[lab.ranking == f"{src}@p10_kcf"]
        if "keep_cf" in cv and len(kidx):
            V = pd.DataFrame(cv["keep_cf"][kidx]).assign(budget=lab.loc[kidx, "budget"].values).groupby("budget").mean().dropna()
            if len(V):
                ka = lab.index[lab.ranking == "all@p10_kcf"]
                va = cv["keep_cf"][ka[0]] if len(ka) and np.isfinite(cv["keep_cf"][ka[0]][0]) else None
                d["keep_cf"] = on_kgrid(V.index.to_numpy(), V.to_numpy(), n_el, va, KGRID)
        d["fallback"] = src != meth
        out[meth] = d
    return out, cell


def scores_from(d, rand=None, ks=KGRID):
    sel = [KGRID.index(k) for k in ks]
    w = logw(ks)
    R = np.clip(d["denoise"][sel], 0, 1)
    F = np.clip(d["keep"][sel], 0, 1)
    N = np.clip(1 - d["remove"][sel], 0, 1)
    A = {"A_R": w @ R, "A_F": w @ F, "A_N": w @ N}
    s = dict(A)
    s["G"] = A["A_F"] + A["A_N"] - 1
    s["H"] = 3 / (1 / np.clip(A["A_R"], 1e-6, None) + 1 / np.clip(A["A_F"], 1e-6, None) + 1 / np.clip(A["A_N"], 1e-6, None))
    s["CMD_F"] = w @ np.abs(1 - d["keep"][sel])
    if "keep_cf" in d:
        s["A_Fcf"] = w @ np.clip(d["keep_cf"][sel], 0, 1)
    if rand is not None:
        Ar = scores_from(rand, None, ks)
        s["G_cc"] = s["G"] - Ar["G"]
        cc = [(A[k] - Ar[k]) / np.clip(1 - Ar[k], 1e-6, None) for k in ("A_R", "A_F", "A_N")]
        s["H_cc"] = np.where(np.min(cc, 0) > 0, 3 / np.sum([1 / np.clip(c, 1e-6, None) for c in cc], 0), np.nan)
        for k in ("A_R", "A_F", "A_N"):
            s[k + "_rand"] = Ar[k]
    return s


def keep_fails(d, rand, model, ks):
    """True per K if keep is not clearly above random (MoE) / above 0 (dense) at the 95 % level."""
    sel = [KGRID.index(k) for k in ks]
    diff = d["keep"][sel] - (rand["keep"][sel] if rand is not None else 0)
    lo = np.percentile(diff[:, 1:], 2.5, axis=1)
    return lo <= 0


def kendall_w(R):
    m, n = R.shape
    S = ((R.sum(0) - m * (n + 1) / 2) ** 2).sum()
    return 12 * S / (m ** 2 * (n ** 3 - n))


def shi_tests(model, task, cell):
    """Per ranking, budget and test: win rate of the ranking's set over the matched random set (per held-out row)."""
    lab = cell.labels
    out = []
    for kind in ("denoise", "keep", "remove"):
        M = cell.M[kind]
        rnd = lab[lab.ranking == "random"]
        rmean = {b: np.nanmean(M[s.index], 0) for b, s in rnd.groupby("budget")}
        for meth in METHODS + EXTRA:
            for j in lab.index[lab.ranking == meth]:
                b = int(lab.loc[j, "budget"])
                if b not in rmean:
                    continue
                d = M[j] - rmean[b]
                if kind == "remove":
                    d = -d
                win = int((d > 0).sum())
                n = int(np.isfinite(d).sum())
                bt = binomtest(win, n, 0.5, alternative="greater")
                out.append(dict(model=model, task=task, ranking=meth, K=b, test=C.TEST_NAME[kind], wins=win, n=n,
                                win_rate=win / n, p=bt.pvalue, lo95=bt.proportion_ci(0.95).low,
                                mean_gain=float(np.mean(d) / np.mean(cell.mA - (cell.mB if kind == "denoise" else cell.mE)))))
    return out


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    models = [m for m in C.MODELS if C.cells([m])]
    per, fails, shi = {}, [], []
    global fallback
    fallback = set()
    for model in models:
        acc = {}
        for _, task in C.cells([model]):
            cur, cell = cell_curves(model, task)
            rand = cur.get("random")
            for meth, d in cur.items():
                if meth == "random":
                    continue
                fbk = d.pop("fallback", False)
                if fbk:
                    fallback.add(model)
                for tag, ks in (("full", KGRID), ("small", KSMALL)):
                    acc.setdefault((meth, tag), []).append(scores_from(d, rand, ks))
                    kf = keep_fails(d, rand, model, ks)
                    fails.append(dict(model=model, task=task, ranking=meth, grid=tag, keep_fails_all=bool(kf.all()),
                                      keep_fail_share=float(kf.mean())))
            if C.ARCH[model]["moe"]:
                shi += shi_tests(model, task, cell)
            print(model, task, flush=True)
        ntask = len(C.cells([model]))
        for (meth, tag), lst in acc.items():
            if len(lst) != ntask:
                continue
            keys = set.intersection(*[set(s_) for s_ in lst])
            per[(model, meth, tag)] = {k: np.mean([s_[k] for s_ in lst], 0) for k in lst[0] if k in keys}
    recs = []
    for (model, meth, tag), s in per.items():
        for k, v in s.items():
            v = np.asarray(v)
            ok = np.isfinite(v)
            recs.append(dict(model=model, ranking=meth, grid=tag, score=k, value=float(v[0]),
                             lo=float(np.percentile(v[1:][ok[1:]], 2.5)) if ok[1:].any() else np.nan,
                             hi=float(np.percentile(v[1:][ok[1:]], 97.5)) if ok[1:].any() else np.nan))
    sc = pd.DataFrame(recs)
    fl = pd.DataFrame(fails)
    sc.to_parquet(C.OUT / "scores.parquet", index=False)
    fl.to_parquet(C.OUT / "scores_keepfail.parquet", index=False)
    sh = pd.DataFrame(shi)
    if not sh.empty:
        sh["p_holm"] = sh.groupby(["model", "ranking", "test"]).p.transform(lambda p: holm(p.values))
        sh.to_parquet(C.OUT / "scores_shi.parquet", index=False)
    sc["fallback"] = sc.model.isin(fallback)
    write_scores(sc, fl, models)
    write_shi(sh, models)
    fig(sc, models)


def write_scores(sc, fl, models):
    fbm0 = set(sc[sc.fallback].model) if "fallback" in sc else set()
    lines = ["# Phase 10 A3 follow-up: the literature review's scores G and H next to CMD and H_3 (SVA held-out)", "",
             "Generated by scripts/relp_moe_p10_metrics_scores.py (definitions in its docstring and docs/lit/circuit_evaluation.md 3.3).",
             "Log-K grid 1, 2, 5, 10, 20, 50, 100, 200 (small: 1-20); trapezoid weights on log K; capped curves; mean of 4 tasks;",
             f"95 % intervals from {B} group-bootstrap replicates per task. G in [-1, 1]: +1 = sufficient alone and necessary at every K;",
             "0 = keep and remove curves coincide. G_cc / H_cc = corrected by the matched random sets (MoE only; dense models have no",
             "random reference in the stored runs). H_3 = A3's harmonic mean over the routed-share grid (relp_moe_p10_combined.md).", ""]
    comb = pd.read_parquet(C.OUT / "combined.parquet")
    h3 = comb[comb.candidate == "H_3"].set_index(["model", "ranking"]).value
    rows = []
    for model in models:
        for meth in METHODS + EXTRA:
            s = sc[(sc.model == model) & (sc.ranking == meth) & (sc.grid == "full")].set_index("score")
            if s.empty:
                continue
            f = lambda k: (f"{s.loc[k, 'value']:.3f} [{s.loc[k, 'lo']:.2f}, {s.loc[k, 'hi']:.2f}]" if k in s.index and np.isfinite(s.loc[k, "value"])
                           else ("undefined" if k in s.index else "-"))
            ff = fl[(fl.model == model) & (fl.ranking == meth)]
            fbmark = " *" if model in fbm0 and meth in C.ABSV and meth not in ("exact_signed", "relp_signed", "ig_signed") else ""
            rows.append({"model / ranking": f"{C.ARCH[model]['short']} / {C.METHOD[meth][1]}{fbmark}", "A_R": f("A_R"), "A_F": f("A_F"),
                         "A_N": f("A_N"), "A_Fcf (twin)": f("A_Fcf"), "G": f("G"), "G_cc": f("G_cc"), "H": f("H"), "H_cc": f("H_cc"), "CMD_F": f("CMD_F"),
                         "H_3 (routed)": f"{h3.get((model, meth), np.nan):.3f}",
                         "keep fails at all K (1-200 / 1-20)": f"{int(ff[ff.grid == 'full'].keep_fails_all.sum())} / "
                                                               f"{int(ff[ff.grid == 'small'].keep_fails_all.sum())} of {ff.task.nunique()} tasks"})
    lines += ["## 1. Scores per model and ranking (log K 1-200)", "",
              "* = |value| order stands in (no signed re-run for this model). A_Fcf = capped faithfulness area with the TWIN as reference",
              "(p10-x1's keep_cf: every unit outside the set at its value in the other sentence).", "",
              C.md(pd.DataFrame(rows).set_index("model / ranking")), ""]
    # agreement
    ag = []
    fbm = set(sc[sc.fallback].model) if "fallback" in sc else set()
    for mset, mlabel, keepm in ((METHODS, "7 (|value| stand-ins for the new models)", lambda m: True),
                                (METHODS, "7 signed, models with signed runs", lambda m: m not in fbm),
                                (C.SIGNED, "9 signed (+ IG-act, RelP + act-interp)", lambda m: m not in fbm)):
      for tag in ("full", "small"):
        for score, lower in (("A_R", False), ("A_F", False), ("A_N", False), ("G", False), ("H", False), ("CMD_F", True), ("G_cc", False),
                             ("A_Fcf", False)):
            ms = [m for m in models if keepm(m) and all(((sc.model == m) & (sc.ranking == r) & (sc.grid == tag) & (sc.score == score)).any()
                                                        for r in mset)]
            if len(ms) < 2:
                continue
            M = np.array([[sc[(sc.model == m) & (sc.ranking == r) & (sc.grid == tag) & (sc.score == score)].value.iat[0]
                           for r in mset] for m in ms])
            sign = 1 if lower else -1
            Rk = np.argsort(np.argsort(sign * M, 1), 1) + 1.0
            best = pd.Series(Rk.mean(0), index=[C.METHOD[r][1] for r in mset]).sort_values()
            ag.append(dict(methods=mlabel, grid="K 1-200" if tag == "full" else "K 1-20", score=score, models=len(ms), W=kendall_w(Rk),
                           W_moe=kendall_w(Rk[[i for i, m in enumerate(ms) if C.ARCH[m]["moe"]]]) if sum(C.ARCH[m]["moe"] for m in ms) > 1 else np.nan,
                           order=" > ".join(best.index[:4])))
    if "H_3" in set(comb.candidate):
        ms = [m for m in models if all(((comb.model == m) & (comb.ranking == r) & (comb.candidate == "H_3")).any() for r in METHODS)]
        M = np.array([[h3[(m, r)] for r in METHODS] for m in ms])
        Rk = np.argsort(np.argsort(-M, 1), 1) + 1.0
        ag.append(dict(methods="7 signed", grid="routed share", score="H_3 (A3)", models=len(ms), W=kendall_w(Rk),
                       W_moe=kendall_w(Rk[[i for i, m in enumerate(ms) if C.ARCH[m]["moe"]]]),
                       order=" > ".join(pd.Series(Rk.mean(0), index=[C.METHOD[r][1] for r in METHODS]).sort_values().index[:4])))
    lines += ["## 2. Kendall's W of the method order across models (G_cc: MoE only; 9 methods: the six models with IG-act)", "",
              C.md(pd.DataFrame(ag).set_index(["methods", "grid", "score"])), ""]
    # agreement between G, H, H_3, CMD per model
    cc = []
    for m in models:
        v = {}
        for score in ("G", "H", "CMD_F", "A_R", "A_F", "A_N"):
            v[score] = [sc[(sc.model == m) & (sc.ranking == r) & (sc.grid == "full") & (sc.score == score)].value.iat[0] * (-1 if score == "CMD_F" else 1)
                        for r in METHODS]
        v["H_3"] = [h3[(m, r)] for r in METHODS]
        cc.append(pd.DataFrame(v).corr(method="spearman"))
    lines += ["## 3. Spearman of the method orders between scores (mean over models; CMD sign-flipped)", "",
              C.md((sum(cc) / len(cc)).loc[["G", "H", "H_3", "CMD_F"]]), ""]
    # undefined
    u = fl.groupby(["model", "grid"]).agg(rankings_tasks=("keep_fails_all", "size"), keep_fails_all=("keep_fails_all", "sum"),
                                          mean_fail_share=("keep_fail_share", "mean")).reset_index()
    u["model"] = u.model.map(lambda x: C.ARCH[x]["short"])
    lines += ["## 4. Where G and H are undefined: keep not above random (MoE) / above 0 (dense) at any K of the grid", "",
              "Counted over (ranking, task) cells; mean_fail_share = share of the grid's budgets at which keep fails.", "",
              C.md(u.set_index(["model", "grid"])), ""]
    (C.TAB / "relp_moe_p10_combined_scores.md").write_text("\n".join(lines) + "\n")
    print("wrote", C.TAB / "relp_moe_p10_combined_scores.md")


def write_shi(sh, models):
    lines = ["# Phase 10: is each ranking's set better than a matched random set? (Shi et al. 2024, adapted)", "",
             "Generated by scripts/relp_moe_p10_metrics_scores.py. MoE models only (dense models have no random reference in the stored",
             "runs). Per held-out row: the ranking's K-set wins if its margin is higher than the mean margin of the three matched random",
             "sets (rescue, faithfulness) or lower (completeness: removing it damages more). One-sided binomial test of the win rate",
             "against 0.5; Holm-corrected within each (model, ranking, test) over 4 tasks x 9 budgets. Random sets are matched to RelP's",
             "(endpoint A) layer / position counts, the same reference for every ranking.", ""]
    if sh.empty:
        (C.TAB / "relp_moe_p10_tests_random.md").write_text("\n".join(lines + ["No random sets found."]) + "\n")
        return
    sh = sh[sh.ranking.isin(METHODS)]
    g = sh.assign(passed=sh.p_holm < 0.05).groupby(["model", "ranking", "test"]).agg(
        cells=("passed", "size"), passed=("passed", "sum"), min_win_rate=("win_rate", "min"))
    ntask = sh.groupby("model").task.nunique()
    allp = sh.assign(ok=sh.p_holm < 0.05).groupby(["model", "ranking", "test", "K"]).ok.sum().reset_index()
    allp = allp[allp.ok == allp.model.map(ntask)]
    g["first K at which every task passes"] = allp.groupby(["model", "ranking", "test"]).K.min()
    g = g.reset_index()
    g["model"] = g.model.map(lambda x: C.ARCH[x]["short"])
    g["ranking"] = g.ranking.map(lambda x: C.METHOD[x][1])
    lines += ["## 1. Cells (task x K) in which the set beats random at Holm-corrected p < 0.05", "",
              C.md(g.set_index(["model", "ranking", "test"])), ""]
    # K <= 20 summary per model and test
    s20 = sh[sh.K <= 20].assign(passed=lambda x: x.p_holm < 0.05).groupby(["model", "test"]).passed.mean().unstack()
    s20.index = [C.ARCH[x]["short"] for x in s20.index]
    lines += ["## 2. Share of (ranking, task, K <= 20) cells that beat random, per model and test", "", C.md(s20), ""]
    x22 = sh[(sh.model == "mixtral22") & (sh.test == "faithfulness") & sh.K.isin([5, 10, 20, 50])]
    if not x22.empty:
        t = x22.pivot_table(index=["ranking", "K"], columns="task", values="p_holm")
        lines += ["## 3. Mixtral-8x22B faithfulness: Holm-corrected p of 'better than random' at K = 5-50", "", C.md(t, "{:.2g}"), ""]
    (C.TAB / "relp_moe_p10_tests_random.md").write_text("\n".join(lines) + "\n")
    print("wrote", C.TAB / "relp_moe_p10_tests_random.md")


def fig(sc, models):
    panels = [("A_R", "A_R (rescue)"), ("A_F", "A_F (faithfulness, capped)"), ("A_N", "A_N (1 - completeness value)"),
              ("G", "G = A_F + A_N - 1"), ("H", "H (harmonic mean)")]
    fig_, axs = plt.subplots(1, len(panels), figsize=(19, 5.6), sharey=True)
    for ax, (k, title) in zip(axs, panels):
        for i, m in enumerate(models):
            for j, r in enumerate(METHODS):
                s = sc[(sc.model == m) & (sc.ranking == r) & (sc.grid == "full") & (sc.score == k)]
                if s.empty:
                    continue
                col, ls, mk, _ = P.MSTYLE[r]
                y = i + (j - (len(METHODS) - 1) / 2) * 0.11
                v, lo, hi = s.value.iat[0], s.lo.iat[0], s.hi.iat[0]
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt=mk or "o", color=col, ms=5, mfc=col if ls == "-" else P.SURF,
                            elinewidth=1)
        if k == "G":
            ax.axvline(0, color=P.INK2, lw=0.8, ls=(0, (2, 2)))
        ax.set_title(title, fontsize=10)
        P.style_axes(ax, "x")
    axs[0].set_yticks(range(len(models)))
    axs[0].set_yticklabels([C.ARCH[m]["short"] for m in models])
    axs[0].invert_yaxis()
    hs = [plt.Line2D([], [], color=P.MSTYLE[r][0], marker=P.MSTYLE[r][2], ls="none", ms=6,
                     mfc=P.MSTYLE[r][0] if P.MSTYLE[r][1] == "-" else P.SURF) for r in METHODS]
    fig_.legend(hs, [C.METHOD[r][0] for r in METHODS], loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.08))
    fig_.suptitle("The review's scores over log K (1-200), capped curves, SVA held-out, mean of 4 tasks, 95 % bootstrap",
                  fontsize=12, fontweight="bold")
    fig_.tight_layout(rect=(0, 0.03, 1, 0.95))
    P.save(fig_, C.FIG / "relp_moe_p10_combined_scores.png")


if __name__ == "__main__":
    main()
