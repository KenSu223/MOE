"""Phase 10 A1 / A3 extension to the non-SVA tasks (CPU): the four tests, the twin-reference keep and the neuron level on the
non-SVA step-3 / step-4 cells (results/relp_p{8,9}/<model>/<task>/).

  swap (rescue / disruption)   addback (relp_p9) or p9_addback (relp_p8), whichever holds the keep / remove run's rankings
  keep / remove                addback_kr (p10-x1, X1): cal_clean = calibration clean mean by position class (the SVA definition),
                               patch_batch = mean over the evaluated rows' patch inputs (the authors' variant; signed rankings, random, all)
  keep_cf                      p10_kcf (p10-x1): every unit outside the set at its value in the twin run (frozen), normalised by the
                               all-twin state
  neuron level                 p10_naddback (p10-methods X6; CounterFact, binding): rescue / disruption of neuron sets at the two roles
Units: role units (expert at the last changed token / the final token) and whole experts (every position), analysed
separately (the runs store both under the same ranking names); ratio of means over validation + test rows; areas over log K
1 ... 200 (relp_moe_p10_metrics_common.GRIDS['logK']; neurons 1 ... 1,000); G / H as in relp_moe_p10_metrics_scores.py (capped curves).
Outputs: results/relp_p10/metrics/nonsva_{curves,areas,scores}.parquet, results/tables/relp_moe_p10_tests_nonsva.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relp_moe_p10_metrics_common as C  # noqa: E402

COMPARE = ("exact_signed", "relp_signed", "ig_signed", "grad", "path_relp")      # rankings every non-SVA cell has
LABEL = {"exact_signed": "Exact", "relp_signed": "RelP", "ig_signed": "IG-cond", "grad": "Grad (abs)", "path_relp": "RelP+interp (abs)",
         "lu": "Lu", "random": "Random"}
KGRID = (1, 2, 5, 10, 20, 50, 100, 200)


def swap_source(kr_dir: Path, kr_ranks):
    best, score = None, -1
    for name in ("addback", "p9_addback"):
        d = kr_dir.parent / name
        if C.complete(d):
            r = set(pd.read_parquet(d / "interventions.parquet", columns=["ranking"]).ranking.unique())
            s = len(r & kr_ranks)
            if s > score:
                best, score = d, s
    return best


def cell_long(path, model, task, source, kinds, baseline, unit):
    c = C.Cell(path, model, task, source, unit=unit)
    lg = c.long()
    return lg[lg.intervention.isin(kinds)].assign(baseline=baseline)


def load_cell(model, task, kr_path, unit):
    """One unit type of a cell: the runs hold role units ('role') and whole experts ('all') under the same ranking names."""
    kr = pd.read_parquet(kr_path)
    kr = kr[kr.unit == unit] if "unit" in kr.columns else kr
    out = []
    sw = swap_source(kr_path.parent, set(kr.ranking.unique()))
    if sw is not None:
        out.append(cell_long(sw / "interventions.parquet", model, task, sw.name, ["denoise", "noise"], "swap", unit))
    for base, s in kr.groupby("baseline"):
        tmp = C.OUT / f".tmp_kr_{model}_{task}_{base}_{unit}.parquet"
        s.to_parquet(tmp, index=False)
        out.append(cell_long(tmp, model, task, "addback_kr", ["keep", "remove"], base, unit))
        tmp.unlink()
    kcf = kr_path.parent.parent / "p10_kcf"
    if C.complete(kcf):
        out.append(cell_long(kcf / "interventions.parquet", model, task, "p10_kcf", ["keep_cf", "remove_cf"], "twin", unit))
    return pd.concat(out, ignore_index=True).assign(unit=unit)


def logw(ks):
    lk = np.log(np.asarray(ks, float))
    w = np.zeros(len(lk))
    w[0], w[-1] = (lk[1] - lk[0]) / 2, (lk[-1] - lk[-2]) / 2
    w[1:-1] = (lk[2:] - lk[:-2]) / 2
    return w / w.sum()


def on_k(s, kind, alls=None):
    """curve on KGRID; alls = the cell's 'all' label for this test (every eligible unit), used for K at or above it."""
    if alls is not None and len(alls):
        s = pd.concat([s, alls[["budget", "value"]]])
    s = s.sort_values("budget").drop_duplicates("budget")
    x, y = s.budget.to_numpy(float), s.value.to_numpy(float)
    f = np.interp(np.log(KGRID), np.log(x), y)
    return f


def kendall_w(R):
    m, n = R.shape
    S = ((R.sum(0) - m * (n + 1) / 2) ** 2).sum()
    return 12 * S / (m ** 2 * (n ** 3 - n))


UNITS = (("role", "Role units (an expert, or the dense MLP, at one of the two role positions: the last token of the changed word, "
                   "the final token)"),
         ("all", "Whole experts (an expert, or the dense MLP, at every position)"))


def score_cells(cv):
    """Capped log-K areas, G, H and the K = 20 values per (unit, model, task, ranking)."""
    rec = []
    allrows = cv[cv.ranking == "all"]
    w = logw(KGRID)
    for (u, m, t, r), s0 in cv[cv.ranking.isin(COMPARE + ("lu", "random"))].groupby(["unit", "model", "task", "ranking"]):
        a0 = allrows[(allrows.unit == u) & (allrows.model == m) & (allrows.task == t)]
        g = lambda kind, base: s0[(s0.intervention == kind) & (s0.baseline == base)]
        ga = lambda kind, base: a0[(a0.intervention == kind) & (a0.baseline == base)]
        sr, sk, srm, skc = g("denoise", "swap"), g("keep", "cal_clean"), g("remove", "cal_clean"), g("keep_cf", "twin")
        if sr.empty or sk.empty or srm.empty:
            continue
        R, F, N = (np.clip(on_k(sr, "denoise", ga("denoise", "swap")), 0, 1), np.clip(on_k(sk, "keep", ga("keep", "cal_clean")), 0, 1),
                   np.clip(1 - on_k(srm, "remove", ga("remove", "cal_clean")), 0, 1))
        A = dict(A_R=w @ R, A_F=w @ F, A_N=w @ N)
        r_ = dict(unit=u, model=m, task=t, ranking=r, moe=C.ARCH[m]["moe"], **A, G=A["A_F"] + A["A_N"] - 1,
                  H=3 / (1 / max(A["A_R"], 1e-6) + 1 / max(A["A_F"], 1e-6) + 1 / max(A["A_N"], 1e-6)))
        if not skc.empty:
            r_["A_Fcf"] = w @ np.clip(on_k(skc, "keep_cf", ga("keep_cf", "twin")), 0, 1)
        k20 = lambda s: float(s.set_index("budget").value.get(20, np.nan))
        r_.update(rescue20=k20(sr), keep20=k20(sk), remove20=k20(srm), keepcf20=k20(skc) if not skc.empty else np.nan)
        r_["I20"] = 1 - r_["keep20"] - r_["remove20"]
        pb_k, pb_r = g("keep", "patch_batch"), g("remove", "patch_batch")
        if not pb_k.empty and not pb_r.empty:
            r_["A_F_pb"] = w @ np.clip(on_k(pb_k, "keep", ga("keep", "patch_batch")), 0, 1)
            r_["A_N_pb"] = w @ np.clip(1 - on_k(pb_r, "remove", ga("remove", "patch_batch")), 0, 1)
        rec.append(r_)
    return pd.DataFrame(rec)


def unit_report(cv, sc, models, tag, title):
    lines = [f"## {tag}. {title}", ""]
    sw = cv[cv.baseline == "swap"].pivot_table(index=["model", "task", "ranking", "budget"], columns="intervention", values="value").dropna()
    lines += [f"### {tag}1. Rescue and disruption", "",
              f"Over {len(sw)} labels in {sw.reset_index()[['model', 'task']].drop_duplicates().shape[0]} cells: max |rescue - disruption| "
              f"{(sw.denoise - sw.noise).abs().max():.4f}, mean {(sw.denoise - sw.noise).abs().mean():.5f} (every pair appears in both "
              "directions in these manifests, so the identity of the literature review's derivation holds exactly).", ""]
    t = sc[sc.ranking.isin(COMPARE)].groupby(["model", "ranking"])[["A_R", "A_F", "A_Fcf", "A_N", "G", "H", "rescue20", "keep20",
                                                                    "keepcf20", "remove20", "I20"]].mean()
    t = t.reindex(models, level=0)
    t.index = [f"{C.ARCH[a]['short']} / {LABEL[b]}" for a, b in t.index]
    lines += [f"### {tag}2. Per model (mean over its tasks): capped log-K areas, G, H and the tests at K = 20", "",
              "A_Fcf / keepcf20 = faithfulness with the TWIN as reference (keep_cf). I20 = 1 - faithfulness - completeness value at K = 20.", "",
              C.md(t.rename_axis("model / ranking")), ""]
    best = []
    for (m, task_), s in sc[sc.ranking.isin(COMPARE)].groupby(["model", "task"]):
        r_ = dict(model=m, task=task_, moe=C.ARCH[m]["moe"])
        for col in ("A_R", "A_F", "A_Fcf", "A_N", "G", "H"):
            if col in s and s[col].notna().any():
                r_[col] = s.loc[s[col].idxmax(), "ranking"]
        best.append(r_)
    best = pd.DataFrame(best)
    cnt = []
    for fam, s in best.groupby("moe"):
        for col in ("A_R", "A_F", "A_Fcf", "A_N", "G", "H"):
            if col not in s:
                continue
            vc = s[col].value_counts()
            cnt.append(dict(family="MoE" if fam else "dense", score=col, cells=int(s[col].notna().sum()),
                            **{LABEL[k]: int(vc.get(k, 0)) for k in COMPARE}))
    lines += [f"### {tag}3. Which ranking is best per cell (counts of cells; capped log-K areas)", "",
              "A_N = 1 - area of the completeness value left (higher = better). A_Fcf: cells with a keep_cf run.", "",
              C.md(pd.DataFrame(cnt).set_index(["family", "score"]), "{:.0f}"), ""]
    ag = []
    for col in ("A_R", "A_F", "A_Fcf", "A_N", "G", "H"):
        if col not in sc:
            continue
        piv = sc[sc.ranking.isin(COMPARE)].pivot_table(index=["model", "task"], columns="ranking", values=col).dropna()
        for fam in (True, False, None):
            sub = piv if fam is None else piv[piv.index.get_level_values(0).map(lambda m: C.ARCH[m]["moe"]) == fam]
            if len(sub) < 2:
                continue
            Rk = np.argsort(np.argsort(-sub.to_numpy(), 1), 1) + 1.0
            ag.append(dict(score=col, cells="all" if fam is None else ("MoE" if fam else "dense"), n=len(sub), W=kendall_w(Rk)))
    lines += [f"### {tag}4. Kendall's W of the order of the five rankings across cells", "",
              C.md(pd.DataFrame(ag).pivot_table(index="score", columns="cells", values="W")), ""]
    tw = sc.dropna(subset=["A_Fcf"]) if "A_Fcf" in sc else sc.iloc[:0]
    tw = tw[tw.ranking.isin(COMPARE)]
    if not tw.empty:
        fam = tw.moe.map({True: "MoE", False: "dense"})
        d = (tw.A_Fcf - tw.A_F).groupby(fam).mean()
        lines += [f"### {tag}5. Faithfulness with the twin as reference vs the calibration mean", "",
                  f"{tw[['model', 'task']].drop_duplicates().shape[0]} cells, {len(tw)} (cell, ranking) pairs: A_Fcf - A_F mean "
                  f"{(tw.A_Fcf - tw.A_F).mean():+.3f} (MoE {d.get('MoE', np.nan):+.3f}, dense {d.get('dense', np.nan):+.3f}; range "
                  f"{(tw.A_Fcf - tw.A_F).min():+.3f} to {(tw.A_Fcf - tw.A_F).max():+.3f}); "
                  f"Spearman of the two over (cell, ranking) {tw[['A_F', 'A_Fcf']].corr(method='spearman').iloc[0, 1]:.3f}; at K = 20 "
                  f"keep_cf - keep mean {(tw.keepcf20 - tw.keep20).mean():+.3f}.", ""]
    pb = sc.dropna(subset=["A_F_pb"]) if "A_F_pb" in sc else sc.iloc[:0]
    if not pb.empty:
        lines += [f"### {tag}6. The authors' baseline (patch-batch mean) vs ours (calibration clean mean)", "",
                  f"{len(pb)} (cell, ranking) pairs: faithfulness area difference mean {(pb.A_F_pb - pb.A_F).mean():+.3f} "
                  f"(range {(pb.A_F_pb - pb.A_F).min():+.3f} to {(pb.A_F_pb - pb.A_F).max():+.3f}); completeness (1 - left) "
                  f"{(pb.A_N_pb - pb.A_N).mean():+.3f} (range {(pb.A_N_pb - pb.A_N).min():+.3f} to {(pb.A_N_pb - pb.A_N).max():+.3f}); "
                  f"Spearman of the method orders between baselines, mean over cells: "
                  f"{np.nanmean([s[['A_F', 'A_F_pb']].corr(method='spearman').iloc[0, 1] for _, s in pb.groupby(['model', 'task']) if len(s) > 2]):.3f}.", ""]
    return lines


def main():
    paths = C.nonsva_kr_paths()
    done = C.done_lines("[p10-x1] DONE X1")
    lines = ["# Phase 10: the four tests, the twin-reference keep and the neuron level on the non-SVA tasks", "",
             "Generated by scripts/relp_moe_p10_metrics_nonsva.py (definitions in its docstring). Validation + test rows, ratio of means;",
             "areas over log K 1 ... 200. Rankings compared in every cell: exact, RelP, IG-cond (signed; IG over the inputs, path-integral",
             "form), plain gradient and RelP + input interpolation (absolute-value orders: no signed run on these tasks). Every run holds",
             "two unit types under the same ranking names, analysed separately: role units (A) and whole experts (B).", "",
             f"Cells with a complete keep / remove run: {len(paths)}; PROGRESS lines '[p10-x1] DONE X1': {len(done)}.", ""]
    if not paths:
        for f in ("nonsva_curves.parquet", "nonsva_areas.parquet", "nonsva_scores.parquet"):
            (C.OUT / f).unlink(missing_ok=True)
        lines += ["PENDING: no addback_kr run is complete yet."]
        (C.TAB / "relp_moe_p10_tests_nonsva.md").write_text("\n".join(lines) + "\n")
        print("pending")
        return
    cv = pd.concat([load_cell(m, t, p, u) for u, _ in UNITS for m, t, p in paths], ignore_index=True)
    cv["moe"] = cv.model.map(lambda m: C.ARCH[m]["moe"] if m in C.ARCH else False)
    cv.to_parquet(C.OUT / "nonsva_curves.parquet", index=False)
    models = [m for m in C.MODELS if m in set(cv.model)]
    sc = score_cells(cv)
    sc.to_parquet(C.OUT / "nonsva_scores.parquet", index=False)

    # 0. the full unit set: what keep / keep_cf / remove give when every unit of the type is in the set
    a = cv[cv.ranking == "all"]
    a = a[a.intervention.isin(["denoise", "keep", "keep_cf", "remove"]) & a.baseline.isin(["swap", "cal_clean", "twin"])]
    full = a.groupby(["model", "unit", "intervention"]).value.mean().unstack()
    full = full.reindex([(m, u) for m in models for u, _ in UNITS]).dropna(how="all")
    full.index = [f"{C.ARCH[m]['short']} / {u}" for m, u in full.index]
    full.columns = [C.TEST_NAME.get(c, c) for c in full.columns]
    lines += ["## 0. The full unit set (every eligible unit in the set; mean over tasks)", "",
              "Role units leave every position outside the two roles outside the set: under keep those positions sit at the calibration",
              "mean (twin reference: at the twin's values, which equal A's before the changed word), so the full role set does not reach 1.",
              "Whole experts cover every position, as the SVA expert-position units do.", "",
              C.md(full.rename_axis("model / unit")), ""]

    for (u, title), tag in zip(UNITS, "AB"):
        lines += unit_report(cv[cv.unit == u], sc[sc.unit == u], models, tag, title)

    # C. role vs whole for the same ranking
    piv = sc[sc.ranking.isin(COMPARE)].pivot_table(index=["model", "task", "ranking"], columns="unit",
                                                   values=["A_R", "A_F", "A_Fcf", "A_N", "G", "H"])
    rows = []
    for fam in (True, False):
        s = piv[piv.index.get_level_values(0).map(lambda m: C.ARCH[m]["moe"]) == fam]
        for col in ("A_R", "A_F", "A_Fcf", "A_N", "G", "H"):
            if (col, "role") in s and (col, "all") in s:
                x = s[[(col, "role"), (col, "all")]].dropna()
                rows.append(dict(family="MoE" if fam else "dense", score=col, n=len(x), role=x[(col, "role")].mean(),
                                 whole=x[(col, "all")].mean(), spearman=x.corr(method="spearman").iloc[0, 1]))
    lines += ["## C. Role units vs whole experts (same rankings, same cells; means over (cell, ranking))", "",
              C.md(pd.DataFrame(rows).set_index(["family", "score"])), ""]

    # 7. neuron level (X6, p10_naddback; rescue / disruption of neuron sets at the two roles)
    nr = []
    import glob
    for p in sorted(glob.glob(str(C.ROOT / "results/relp_p[89]/*/*/p10_naddback/interventions.parquet"))):
        m, task_ = Path(p).parts[-4], Path(p).parts[-3]
        if not C.complete(Path(p).parent):
            continue
        lg = C.Cell(Path(p), m, task_, "p10_naddback").long()
        for r, s in lg[lg.intervention == "denoise"].groupby("ranking"):
            s = s.sort_values("budget")
            nr.append(dict(model=m, task=task_, ranking=r, area=C.curve_area(s.budget.astype(float), s.value, "denoise", "logK1000"),
                           at100=float(s.set_index("budget").value.get(100, np.nan))))
    if nr:
        nr = pd.DataFrame(nr)
        nt = nr.pivot_table(index=["model", "task"], columns="ranking", values="area")
        nt.index = [f"{C.ARCH[a]['short'] if a in C.ARCH else a} / {b}" for a, b in nt.index]
        lines += ["## D. Neuron level (p10-methods X6): rescue area over log K (1 ... 1,000 neurons) per method", "",
                  C.md(nt.rename(columns=lambda c: C.NEURON_METHOD.get(c, c)).rename_axis("model / task")), ""]
        nr.to_parquet(C.OUT / "nonsva_neuron.parquet", index=False)

    # appendix: every cell at K = 20, role units
    w20 = cv[(cv.unit == "role") & cv.baseline.isin(["swap", "cal_clean", "twin"]) & cv.ranking.isin(COMPARE) & (cv.budget == 20)]
    w20 = w20.pivot_table(index=["model", "task", "ranking"], columns="intervention", values="value")
    w20 = w20[[c for c in ("denoise", "noise", "keep", "keep_cf", "remove") if c in w20.columns]]
    w20.columns = [C.TEST_NAME.get(c, c) for c in w20.columns]
    lines += ["## Appendix: every cell at K = 20, role units (keep / remove: calibration mean)", "", C.md(w20), ""]
    (C.TAB / "relp_moe_p10_tests_nonsva.md").write_text("\n".join(lines) + "\n")
    print("wrote", C.TAB / "relp_moe_p10_tests_nonsva.md", len(paths), "cells")


if __name__ == "__main__":
    main()
