"""Phase 10 A3 (CPU): combined-score candidates on the SVA held-out curves, their agreement across models, and a recommendation.

Per (model, task, method) and test, on the log grid of the share of ROUTED units (10^-3 ... 1; relp_moe_p10_metrics_common.GRIDS):
  CPR_t = mean of f_t over the grid            (MIB's integrated circuit performance ratio, log grid; higher = better;
                                                 for completeness we use 1 - mean of the value LEFT so that higher = better)
  CMD_t = mean of |target_t - f_t| over the grid (MIB's integrated circuit-model difference; lower = better; target 1, completeness 0)
Candidates:
  profile        the 2 x 2 as numbers: CPR of rescue, disruption (twin reference) and of faithfulness, completeness (mean reference)
  H_fc           harmonic mean of CPR_keep (clipped to [0, 1]) and CPR_remove (= 1 - area of the value left)   [faithfulness x completeness]
  H_3            harmonic mean of CPR_rescue, CPR_keep (clipped), CPR_remove                                    [twin + both mean tests]
  CMD_3          mean of CMD_rescue, CMD_keep, CMD_remove (lower = better)
  mean_3         arithmetic mean of CPR_rescue, CPR_keep (clipped), CPR_remove
Agreement: per candidate, Kendall's W of the method order across the models and the mean pairwise Spearman between models; per model,
Spearman between candidates. Uncertainty: 400 group-bootstrap replicates per task (held-out groups resampled; tasks independent).
Methods compared: exact (signed), RelP (signed), gradient (|value|), RelP + input interpolation (|value|), gradient 8-step path
(|value|), EAP-IG (|value|), IG-cond (signed). (IG over the activations exists for 2 of 4 tasks in Qwen3 / Mixtral-8x7B and none in
the other MoE: shown in the per-model table where complete, not in the agreement statistics.)
Outputs: results/relp_p10/metrics/combined{,_boot}.parquet, results/tables/relp_moe_p10_combined.md,
results/figures/relp_moe_p10_combined.png.
"""
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relp_moe_p10_metrics_common as C  # noqa: E402
import relp_moe_p10_metrics_plot as P  # noqa: E402

plt = P.plt
METHODS = C.CORE7                                     # all seven signed rankings exist for all seven models
EXTRA = ("igact10_signed", "hybrid10_signed", "nom_relp_50", "lu", "random")
B = 400
GRID = "routed"


def grid_values(x, Y, kind, grid=GRID):
    """Y: [n_points, R] curve replicates at the measured x -> [n_grid, R] values (empty-set value below the first point, flat
    above the last, linear in log x between)."""
    col, lo, hi, n = C.GRIDS[grid]
    g = np.logspace(np.log10(lo), np.log10(hi), n)
    o = np.argsort(x)
    x, Y = np.asarray(x, float)[o], Y[o]
    lx, lg = np.log(x), np.log(g)
    j = np.clip(np.searchsorted(lx, lg) - 1, 0, len(x) - 2) if len(x) > 1 else np.zeros(len(g), int)
    if len(x) > 1:
        t = np.clip((lg - lx[j]) / (lx[j + 1] - lx[j]), 0, 1)[:, None]
        F = Y[j] * (1 - t) + Y[j + 1] * t
    else:
        F = np.repeat(Y[:1], len(g), 0)
    F[g < x[0]] = C.EMPTY[kind]
    return F


def cell_scores(model, task, xs_tab):
    """Per method x test: CPR and CMD replicates [B + 1] (column 0 = the point estimate)."""
    cell = C.MergedCell(model, task, "expert_position")
    w = cell.boot_weights(B, seed=zlib.crc32(f"combined/{model}/{task}".encode()))
    cv = cell.curves(np.vstack([np.ones(len(cell.rows)), w]))
    lab = cell.labels
    allx = xs_tab[(xs_tab.ranking == "all")]
    out = []
    alias = C.alias_for(set(lab.ranking))
    for meth in METHODS + EXTRA:
        src = alias.get(meth, meth)                                   # |value| order where no signed run exists (new models)
        idx = lab.index[lab.ranking == src].tolist()
        if not idx or (meth == "random" and not C.ARCH[model]["moe"]):    # dense: the matched random set is RelP's own set
            continue
        sub = lab.loc[idx]
        for kind in C.TESTS:
            if kind not in cv:
                continue
            V = cv[kind][idx]                                         # [labels, B + 1]
            if meth == "random":                                      # average the seeds per budget
                df = pd.DataFrame(V).assign(budget=sub.budget.values).groupby("budget").mean()
                budgets, V = df.index.to_numpy(), df.to_numpy()
            else:
                budgets = sub.budget.to_numpy()
            xm = xs_tab[xs_tab.ranking == src].set_index("budget")["frac_routed"]
            x = xm.reindex(budgets).to_numpy(float)
            # append the 'all' point (every eligible unit) so that all rankings end at the same full set
            ia = lab.index[lab.ranking == "all"].tolist()
            if ia and len(allx):
                x = np.append(x, float(allx.frac_routed.iat[0]))
                V = np.vstack([V, cv[kind][ia[0]][None]])
            ok = np.isfinite(x)
            r = dict(model=model, task=task, ranking=meth, test=kind, fallback=src != meth)
            Ks = np.append(budgets.astype(float), float(lab.loc[ia[0], "budget"])) if ia else budgets.astype(float)
            for g, xx in ((GRID, x), ("logK", Ks)):
                F = grid_values(xx[ok], V[ok], kind, g)
                cpr = F.mean(0) if kind != "remove" else 1 - F.mean(0)
                sfx = "" if g == GRID else "_K"
                r["cpr" + sfx] = cpr
                r["cmd" + sfx] = np.abs(C.TARGET[kind] - F).mean(0)
                r["cpr_clip" + sfx] = np.clip(F, None, 1).mean(0) if kind == "keep" else cpr
            out.append(r)
    return out


def candidates(d):
    """d: per (model, ranking) dict of test -> arrays [R]. Returns dict candidate -> [R]."""
    hm = lambda *a: len(a) / np.sum([1 / np.clip(x, 1e-6, None) for x in a], 0)
    r = {}
    for t in C.TESTS:
        r[f"CPR_{C.TEST_NAME[t]}"] = d[t]["cpr"]
        r[f"CMD_{C.TEST_NAME[t]}"] = d[t]["cmd"]
    r["H_fc"] = hm(np.clip(d["keep"]["cpr_clip"], 0, 1), np.clip(d["remove"]["cpr"], 0, 1))
    r["H_3"] = hm(np.clip(d["denoise"]["cpr"], 0, 1), np.clip(d["keep"]["cpr_clip"], 0, 1), np.clip(d["remove"]["cpr"], 0, 1))
    r["mean_3"] = (d["denoise"]["cpr"] + d["keep"]["cpr_clip"] + d["remove"]["cpr"]) / 3
    r["CMD_3"] = (d["denoise"]["cmd"] + d["keep"]["cmd"] + d["remove"]["cmd"]) / 3
    return r


LOWER_BETTER = lambda c: c.startswith("CMD")
CANDS = ["CPR_rescue", "CPR_disruption", "CPR_faithfulness", "CPR_completeness", "CMD_rescue", "CMD_faithfulness",
         "CMD_completeness", "H_fc", "H_3", "mean_3", "CMD_3"]


def kendall_w(R):
    """R: [m judges (models), n items (methods)] ranks -> Kendall's W (no tie correction)."""
    m, n = R.shape
    S = ((R.sum(0) - m * (n + 1) / 2) ** 2).sum()
    return 12 * S / (m ** 2 * (n ** 3 - n))


def main():
    cv = pd.read_parquet(C.OUT / "curves.parquet")
    ep = cv[(cv.unit == "expert_position") & (cv.intervention == "keep")]
    models = [m for m in C.MODELS if m in set(ep.model)]
    rows = []
    for model, task in C.cells(models):
        xs_tab = ep[(ep.model == model) & (ep.task == task)][["ranking", "budget", "frac_routed"]]
        rows += cell_scores(model, task, xs_tab)
        print(model, task, flush=True)
    # task means per replicate
    long = pd.DataFrame(rows)
    per, perK = {}, {}
    for (model, meth), s in long.groupby(["model", "ranking"]):
        if s.task.nunique() != long[long.model == model].task.nunique():
            continue
        keys = ("cpr", "cmd", "cpr_clip", "cpr_K", "cmd_K", "cpr_clip_K")
        d = {t: {k: np.mean(np.stack(s[s.test == t][k].to_list()), 0) for k in keys} for t in C.TESTS if (s.test == t).any()}
        if len(d) < 4:
            continue
        per[(model, meth)] = candidates(d)
        dK = {t: {k: v[k + "_K"] for k in ("cpr", "cmd", "cpr_clip")} for t, v in d.items()}
        perK[(model, meth)] = candidates(dK)
    recs = []
    for (model, meth), cd in per.items():
        for c, v in cd.items():
            recs.append(dict(model=model, ranking=meth, candidate=c, value=float(v[0]), lo=float(np.percentile(v[1:], 2.5)),
                             hi=float(np.percentile(v[1:], 97.5))))
    tab = pd.DataFrame(recs)
    tab.to_parquet(C.OUT / "combined.parquet", index=False)
    np.savez_compressed(C.OUT / "combined_boot.npz", **{f"{m}|{r}|{c}": v for (m, r), cd in per.items() for c, v in cd.items()})

    lines = ["# Phase 10 A3: combined-score candidates (SVA held-out curves)", "",
             "Generated by scripts/relp_moe_p10_metrics_combined.py. x axis: share of the pair's ROUTED units, log grid 10^-3 ... 1",
             "(31 points; empty set below the smallest measured set, flat above the full eligible set). CPR = mean of the curve over",
             "the grid (completeness: 1 - mean of the value LEFT, so higher = better); CMD = mean |target - curve| (lower = better).",
             "H_fc = harmonic mean of CPR_faithfulness (clipped at 1) and CPR_completeness; H_3 = harmonic mean of CPR rescue,",
             "faithfulness (clipped), completeness; mean_3 = their arithmetic mean; CMD_3 = mean of the three CMDs. 95 % intervals:",
             f"{B} group-bootstrap replicates of the held-out pairs per task. Methods: signed where a signed run exists (exact, RelP,",
             "IG-cond), |value| order otherwise (A1 section 10: identical to signed up to rank 12-124 in MoE, 1-20 in dense).", ""]
    # 1. per-model table of the main candidates
    show = ["CPR_rescue", "CPR_faithfulness", "CPR_completeness", "CMD_faithfulness", "H_fc", "H_3", "CMD_3"]
    t = tab[tab.candidate.isin(show)].copy()
    t["v"] = [f"{v:.3f} [{a:.2f}, {b:.2f}]" for v, a, b in zip(t.value, t.lo, t.hi)]
    t = t.pivot_table(index=["model", "ranking"], columns="candidate", values="v", aggfunc="first")[show]
    t = t.reindex([(m, r) for m in models for r in METHODS + EXTRA if (m, r) in t.index])
    t.index = [f"{C.ARCH[a]['short']} / {C.METHOD[b][1]}" for a, b in t.index]
    lines += ["## 1. Candidates per model and method (point estimate [95 % interval])", "", C.md(t.rename_axis("model / ranking")), ""]

    # 2. agreement across models
    core = [(m, r) for m in models for r in METHODS if (m, r) in per]
    mods = [m for m in models if all((m, r) in per for r in METHODS)]
    fb = sorted({r_["model"] for r_ in rows if r_.get("fallback")})
    mods_signed = [m for m in mods if m not in fb]
    ag = []
    for c in CANDS:
        M = np.array([[per[(m, r)][c][0] for r in METHODS] for m in mods])     # [models, methods]
        sign = 1 if LOWER_BETTER(c) else -1
        R = np.argsort(np.argsort(sign * M, 1), 1) + 1.0
        W = kendall_w(R)
        sp = [spearmanr(M[i], M[j]).statistic for i in range(len(mods)) for j in range(i + 1, len(mods))]
        # bootstrap W
        Wb = []
        for b in range(1, B + 1):
            Mb = np.array([[per[(m, r)][c][b] for r in METHODS] for m in mods])
            Wb.append(kendall_w(np.argsort(np.argsort(sign * Mb, 1), 1) + 1.0))
        moe = [i for i, m in enumerate(mods) if C.ARCH[m]["moe"]]
        Wm = kendall_w(R[moe]) if len(moe) > 1 else np.nan
        dense = [i for i, m in enumerate(mods) if not C.ARCH[m]["moe"]]
        Wd = kendall_w(R[dense]) if len(dense) > 1 else np.nan
        best = pd.Series(R.mean(0), index=[C.METHOD[r][1] for r in METHODS]).sort_values()
        # separation: mean over models of (best - median method) / bootstrap SD of that model's values
        spread = np.mean([(np.max(-sign * M[i]) - np.median(-sign * M[i])) /
                          np.mean([np.std([per[(mods[i], r)][c][1:]]) for r in METHODS]) for i in range(len(mods))])
        ag.append(dict(candidate=c, W=W, W_lo=np.percentile(Wb, 2.5), W_hi=np.percentile(Wb, 97.5), W_moe=Wm, W_dense=Wd,
                       mean_spearman=np.mean(sp), separation=spread, order=" > ".join(best.index[:4])))
    ag = pd.DataFrame(ag).set_index("candidate")
    # the same W over the models with signed runs only (without the |value| fallback models)
    if fb and len(mods_signed) > 1:
        ws = []
        for c in CANDS:
            M = np.array([[per[(m, r)][c][0] for r in METHODS] for m in mods_signed])
            sign = 1 if LOWER_BETTER(c) else -1
            ws.append(kendall_w(np.argsort(np.argsort(sign * M, 1), 1) + 1.0))
        ag.insert(1, f"W ({len(mods_signed)} models, all signed)", ws)
    ag.to_parquet(C.OUT / "combined_agreement.parquet")
    lines += [f"## 2. Do the models agree on the order of the {len(METHODS)} methods under each candidate? ({len(mods)} models)", "",
              "W = Kendall's coefficient of concordance of the method ranks across models (1 = same order everywhere, 0 = none) with",
              "its bootstrap 95 % interval; W_moe / W_dense = within the MoE / dense models; mean_spearman = mean pairwise Spearman",
              "between models; separation = (best - median method) in units of the bootstrap SD, mean over models (how far the",
              f"(models whose SVA add-back has no signed re-run use the |value| order of gradient, RelP + interpolation, gradient 8-step,",
              f" EAP-IG: {', '.join(C.ARCH[m]['short'] for m in fb) or 'none'}; the second W column leaves them out)",
              "candidate separates methods beyond sampling noise); order = mean-rank order, first four.", "",
              C.md(ag, "{:.3f}"), ""]
    # 3. agreement between candidates within a model
    cc = []
    for m in mods:
        V = pd.DataFrame({c: [per[(m, r)][c][0] * (-1 if LOWER_BETTER(c) else 1) for r in METHODS] for c in CANDS})
        cc.append(V.corr(method="spearman"))
    ccm = sum(cc) / len(cc)
    lines += ["## 3. Do the candidates agree with each other? (Spearman of the method orders, mean over models; CMD sign-flipped)", "",
              C.md(ccm.loc[["CPR_rescue", "CPR_faithfulness", "CPR_completeness", "H_fc", "H_3", "CMD_3"],
                           ["CPR_rescue", "CPR_faithfulness", "CPR_completeness", "H_fc", "H_3", "CMD_3"]]), ""]
    # robustness: the same candidates over log K (1 ... 200 units) instead of the routed share
    rb = []
    for c in ("CPR_rescue", "CPR_faithfulness", "CPR_completeness", "CMD_faithfulness", "H_fc", "H_3"):
        rho = [spearmanr([per[(m, r)][c][0] for r in METHODS], [perK[(m, r)][c][0] for r in METHODS]).statistic for m in mods]
        M = np.array([[perK[(m, r)][c][0] for r in METHODS] for m in mods])
        sign = 1 if LOWER_BETTER(c) else -1
        rb.append(dict(candidate=c, spearman_routed_vs_logK=np.mean(rho), min_over_models=np.min(rho),
                       W_logK=kendall_w(np.argsort(np.argsort(sign * M, 1), 1) + 1.0)))
    lines += ["Robustness to the x axis: the method order per model under the routed-share grid vs the count grid (log K, 1 ... 200):", "",
              C.md(pd.DataFrame(rb).set_index("candidate")), ""]
    # 4. winners per model
    wn = []
    for m in models:
        r_ = {"model": C.ARCH[m]["short"]}
        for c in ("CPR_rescue", "CPR_faithfulness", "CPR_completeness", "H_fc", "H_3"):
            vals = {r: per[(m, r)][c] for r in METHODS if (m, r) in per}
            if not vals:
                continue
            best = max(vals, key=lambda r: vals[r][0])
            # share of bootstrap replicates in which the best method stays best
            reps = np.array([vals[r][1:] for r in vals])
            share = float(np.mean(np.argmax(reps, 0) == list(vals).index(best)))
            r_[c] = f"{C.METHOD[best][1]} ({share:.2f})"
        wn.append(r_)
    lines += ["## 4. Best method per model under each candidate (share of bootstrap replicates in which it stays best)", "",
              C.md(pd.DataFrame(wn).set_index("model")), ""]
    (C.TAB / "relp_moe_p10_combined.md").write_text("\n".join(lines) + "\n")
    print("wrote", C.TAB / "relp_moe_p10_combined.md")
    fig(per, models)


def fig(per, models):
    cands = [("CPR_rescue", "Rescue area (twin)"), ("CPR_faithfulness", "Faithfulness area (mean, keep)"),
             ("CPR_completeness", "Completeness area (1 - value left)"), ("H_fc", "H_fc: harmonic mean of the two mean tests"),
             ("H_3", "H_3: harmonic mean of all three")]
    fig_, axs = plt.subplots(1, len(cands), figsize=(19, 5.6), sharey=True)
    for ax, (c, title) in zip(axs, cands):
        for i, m in enumerate(models):
            for j, r in enumerate(METHODS):
                if (m, r) not in per:
                    continue
                v = per[(m, r)][c]
                col, ls, mk, _ = P.MSTYLE[r]
                y = i + (j - (len(METHODS) - 1) / 2) * 0.11
                ax.errorbar(v[0], y, xerr=[[v[0] - np.percentile(v[1:], 2.5)], [np.percentile(v[1:], 97.5) - v[0]]],
                            fmt=mk or "o", color=col, ms=5, mfc=col if ls == "-" else P.SURF, elinewidth=1, capsize=0)
        ax.set_title(title, fontsize=10)
        P.style_axes(ax, "x")
        ax.set_xlabel("score (higher = better)")
    axs[0].set_yticks(range(len(models)))
    axs[0].set_yticklabels([C.ARCH[m]["short"] for m in models])
    axs[0].invert_yaxis()
    hs = [plt.Line2D([], [], color=P.MSTYLE[r][0], marker=P.MSTYLE[r][2], ls="none", ms=6,
                     mfc=P.MSTYLE[r][0] if P.MSTYLE[r][1] == "-" else P.SURF) for r in METHODS]
    fig_.legend(hs, [C.METHOD[r][0] for r in METHODS], loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.08))
    fig_.suptitle("Combined-score candidates over the log share of routed units (SVA held-out, mean of 4 tasks, 95 % bootstrap)",
                  fontsize=12, fontweight="bold")
    fig_.tight_layout(rect=(0, 0.03, 1, 0.96))
    P.save(fig_, C.FIG / "relp_moe_p10_combined.png")


if __name__ == "__main__":
    main()
