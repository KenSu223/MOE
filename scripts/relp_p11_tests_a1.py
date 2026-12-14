#!/usr/bin/env python3
"""Phase 11 A1 (agent p11-tests; CPU, .venv-analysis): RelP-cf and the other X10 repair rankings on the three circuit tests.

Data (read only):
  SVA (6 models x 4 tasks; expert-position units): results/relp_sva_moe/<model>/paper/<task>/p10_repair/interventions.parquet
      (denoise = rescue, noise = disruption, keep = faithfulness with the protocol's routed calibration mean, remove = completeness)
  other tasks (CounterFact x 2, l_ioi / l_bind / e3_e2a x 5; role units = an expert, or the dense MLP, at the changed token or the
      final token): <base>/p10_repair/interventions.parquet (rescue / disruption) and <base>/p10_repair/kr/interventions.parquet
      (keep / remove with the calibration clean mean by position class)
  twin-reference keep (keep_cf; every unit outside the set at its value in the twin run, frozen; X9(a)):
      results/relp_p11/tests/<model>/<task>/kcf/interventions.parquet (this agent) and, for SVA, p10-x1's p10_kcf (RelP, IG 8 steps,
      exact; same masks) as a fallback
  neuron level (SVA): p10-methods' X6 add-back p10_naddback and this agent's X9(b) results/relp_p11/tests/<model>/<task>/naddback
Definitions (as relp_moe_p10_metrics_scores.py): ratio of means over the held-out rows; log-K grid K = 1, 2, 5, 10, 20, 50, 100,
200 (a K at or above the eligible units takes the 'all' label's value where the run has one, otherwise the largest measured
budget); trapezoid weights on log K; capped curves R = clip(rescue), F = clip(keep), Fcf = clip(keep_cf), N = clip(1 - remaining
after removal), all clipped to [0, 1]; areas A_R, A_F, A_Fcf, A_N; H = harmonic mean of (A_R, A_F, A_N); Hcf = harmonic mean of
(A_R, A_Fcf, A_N); per task, then the mean over the SVA tasks of a model. Uncertainty: group bootstrap over held-out groups
(B replicates, the same row weights for every ranking and test of a task -> paired differences); SVA cells average the tasks'
replicates (tasks resampled independently); pooled differences average the cells' replicates (cells independent).
"Best or not significantly worse": per cell and score, the ranking with the highest point value is best; another ranking counts if
the 2.5 % quantile of (best - it) is <= 0.
Outputs: results/relp_p11/tests/a1/*.parquet, results/tables/relp_moe_p11_tests_cf.md, results/figures/relp_moe_p11_tests_*.png.
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p10_metrics_common as C  # noqa: E402
import relp_moe_p10_metrics_plot as P  # noqa: E402

plt = P.plt
OUT = ROOT / "results/relp_p11/tests/a1"
TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"
MINE = ROOT / "results/relp_p11/tests"
KGRID = (1, 2, 5, 10, 20, 50, 100, 200)
KSMALL = (1, 2, 5, 10, 20)
B = 1000
SVA_MODELS = ("qwen3", "mixtral", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b")
OTHER = {"qwen3": ("counterfact", "l_ioi", "l_bind", "e3_e2a"), "mixtral": ("counterfact", "l_ioi", "l_bind", "e3_e2a"),
         "olmoe": ("l_ioi", "l_bind", "e3_e2a"), "qwen3_4b": ("l_ioi", "l_bind", "e3_e2a"), "mistral7b": ("l_ioi", "l_bind", "e3_e2a")}
GROUPS = ("sva", "counterfact", "l_ioi", "l_bind", "e3_e2a")
GROUP_NAME = {"sva": "SVA (4 tasks)", "counterfact": "CounterFact", "l_ioi": "IOI", "l_bind": "binding", "e3_e2a": "e3_e2a"}
# canonical key, label, name in the SVA runs (relp_moe_p9_run.py), name in the role-unit runs (relp_moe_p10_methods_run3.py)
RANKS = [("relp", "RelP", "relp_signed", "relp_B_signed"),
         ("cf", "RelP-cf", "cf_signed", "relp_cf_signed"),
         ("cfrw", "RelP-cf + routing weight", "cfrw_signed", "relp_cf_rw_signed"),
         ("nohalf", "no half rule", "nohalf_signed", "relp_nohalf_signed"),
         ("gatedet", "gate detached", "gatedet_signed", "relp_gatedet_signed"),
         ("lxt", "LXT router split", "lxt_signed", "relp_lxt_signed"),
         ("relp2", "RelP + 2-step interpolation", "relp2T_signed", "relp_path2_T_signed"),
         ("relp4", "RelP + 4-step interpolation", "relp4T_signed", "relp_path4_T_signed"),
         ("ig2", "IG inputs, 2 steps", "ig2T_signed", "grad_rw_path2_T_signed"),
         ("ig4", "IG inputs, 4 steps", "ig4T_signed", "grad_rw_path4_T_signed"),
         ("ig8", "IG inputs, 8 steps", "ig_signed", "ig8_signed"),
         ("exact", "exact single patches", "exact_signed", "exact_signed"),
         ("random", "random", "random", "random")]
LAB = {k: l for k, l, _, _ in RANKS}
METHODS = [k for k, *_ in RANKS if k != "random"]
TESTS = ("denoise", "keep", "keep_cf", "remove")
TNAME = {"denoise": "rescue", "keep": "faithfulness (mean ref.)", "keep_cf": "faithfulness (twin ref.)", "remove": "remaining after removal"}
SCORES = ("A_R", "A_F", "A_Fcf", "A_N", "H", "Hcf", "A_R20", "A_F20", "A_Fcf20", "A_N20", "H20", "Hcf20")
SCORE_NAME = {"A_R": "rescue area", "A_F": "faithfulness area (mean ref.)", "A_Fcf": "faithfulness area (twin ref.)",
              "A_N": "completeness area (1 - remaining)", "H": "H (rescue, faithf. mean, compl.)", "Hcf": "H (rescue, faithf. twin, compl.)"}


def logw(ks):
    lk = np.log(np.asarray(ks, float))
    w = np.zeros(len(lk))
    w[0], w[-1] = (lk[1] - lk[0]) / 2, (lk[-1] - lk[-2]) / 2
    w[1:-1] = (lk[2:] - lk[:-2]) / 2
    return w / w.sum()


def on_kgrid(budgets, V, n_el, V_all):
    """V [len(budgets), R] -> [len(KGRID), R] (relp_moe_p10_metrics_scores.on_kgrid: log-linear between measured budgets, the full
    eligible set's value at K >= n_el when known, else the largest measured budget)."""
    b = np.asarray(budgets, float)
    xs = np.append(b, float(n_el)) if V_all is not None else b
    Ys = np.vstack([V, V_all[None]]) if V_all is not None else V
    o = np.argsort(xs)
    xs, Ys = xs[o], Ys[o]
    out = []
    for k in KGRID:
        kk = min(float(k), xs[-1])
        j = np.searchsorted(xs, kk)
        if j < len(xs) and xs[j] == kk:
            out.append(Ys[j])
        else:
            t = (np.log(kk) - np.log(xs[j - 1])) / (np.log(xs[j]) - np.log(xs[j - 1]))
            out.append(Ys[j - 1] * (1 - t) + Ys[j] * t)
    return np.vstack(out)


def base_dir(model, task):
    if task in C.TASKS:
        return C.cell_dir(model, task)
    return ROOT / ("results/relp_p8" if task == "counterfact" else "results/relp_p9") / model / task


def complete(d: Path) -> bool:
    f = d / "run_meta.json"
    return f.exists() and json.loads(f.read_text()).get("status") == "complete"


def sources(model, task):
    """[(path, kinds, name column index (2 = SVA names, 3 = role-unit names), tag)] for one task."""
    b = base_dir(model, task)
    out = []
    if task in C.TASKS:
        out.append((b / "p10_repair/interventions.parquet", ("denoise", "noise", "keep", "remove"), 2, "p10_repair"))
        if complete(MINE / model / task / "kcf"):
            out.append((MINE / model / task / "kcf/interventions.parquet", ("keep_cf",), 2, "p11_kcf"))
        if complete(b / "p10_kcf"):
            out.append((b / "p10_kcf/interventions.parquet", ("keep_cf",), 2, "p10_kcf"))
    else:
        out.append((b / "p10_repair/interventions.parquet", ("denoise", "noise"), 3, "p10_repair"))
        out.append((b / "p10_repair/kr/interventions.parquet", ("keep", "remove"), 3, "p10_repair_kr"))
        if complete(MINE / model / task / "kcf"):
            out.append((MINE / model / task / "kcf/interventions.parquet", ("keep_cf",), 3, "p11_kcf"))
    return out


def task_curves(model, task):
    """{rk: {test: [len(KGRID), B + 1]}} (column 0 = the point estimate) and the sources used per (rk, test)."""
    srcs = sources(model, task)
    cells = []
    for path, kinds, col, tag in srcs:
        unit = None if task in C.TASKS else "role"
        c = C.Cell(path, model, task, tag, unit=unit)
        cells.append((c, kinds, col, tag))
    rows0 = cells[0][0].rows.row_id.tolist()
    for c, *_ in cells[1:]:
        if c.rows.row_id.tolist() != rows0:
            raise ValueError(f"{model}/{task}: {c.source} has other rows")
    W = cells[0][0].boot_weights(B, seed=zlib.crc32(f"p11a1/{model}/{task}".encode()))
    W = np.vstack([np.ones(len(rows0)), W])
    res, used = {}, {}
    for c, kinds, col, tag in cells:
        cv = c.curves(W)
        lab = c.labels
        ia = lab.index[lab.ranking == "all"]
        n_el = int(lab.loc[ia[0], "budget"]) if len(ia) else None
        for rk in RANKS:
            if rk[0] == "random" and not C.ARCH[model]["moe"]:
                continue                          # dense: one unit per (layer, position) slot -> matched random = RelP's own set
            name = rk[col]
            idx = lab.index[lab.ranking == name]
            if len(idx) == 0:
                continue
            for kind in kinds:
                if kind not in cv or (rk[0] in res and kind in res[rk[0]]):
                    continue                      # first source wins (p11_kcf before p10_kcf)
                V = pd.DataFrame(cv[kind][idx]).assign(budget=lab.loc[idx, "budget"].values).groupby("budget").mean().dropna()
                if V.empty:
                    continue
                va = cv[kind][ia[0]] if len(ia) and np.isfinite(cv[kind][ia[0]][0]) else None
                res.setdefault(rk[0], {})[kind] = on_kgrid(V.index.to_numpy(), V.to_numpy(), n_el, va)
                used[(rk[0], kind)] = tag
    return res, used


def scores(d):
    """{score: [B + 1]} from one task's curves of one ranking."""
    s = {}
    for ks, suf in ((KGRID, ""), (KSMALL, "20")):
        sel = [KGRID.index(k) for k in ks]
        w = logw(ks)
        A = {}
        if "denoise" in d:
            A["A_R"] = w @ np.clip(d["denoise"][sel], 0, 1)
        if "keep" in d:
            A["A_F"] = w @ np.clip(d["keep"][sel], 0, 1)
        if "keep_cf" in d:
            A["A_Fcf"] = w @ np.clip(d["keep_cf"][sel], 0, 1)
        if "remove" in d:
            A["A_N"] = w @ np.clip(1 - d["remove"][sel], 0, 1)
        hm = lambda xs: 3 / sum(1 / np.clip(x, 1e-6, None) for x in xs)
        if all(k in A for k in ("A_R", "A_F", "A_N")):
            A["H"] = hm([A["A_R"], A["A_F"], A["A_N"]])
        if all(k in A for k in ("A_R", "A_Fcf", "A_N")):
            A["Hcf"] = hm([A["A_R"], A["A_Fcf"], A["A_N"]])
        s.update({k + suf: v for k, v in A.items()})
    return s


def build():
    """Per cell (model x group): replicate arrays of scores and of the raw curves (task means)."""
    cells, used_all, tpts = {}, [], []
    for model in SVA_MODELS:
        tasks = [("sva", t) for t in C.TASKS] + [(t, t) for t in OTHER.get(model, ())]
        for grp in GROUPS:
            ts = [t for g, t in tasks if g == grp]
            if not ts:
                continue
            per = []
            for t in ts:
                cur, used = task_curves(model, t)
                used_all += [dict(model=model, task=t, ranking=k[0], test=k[1], source=v) for k, v in used.items()]
                per.append({rk: (scores(d), d) for rk, d in cur.items()})
                for rk, d in cur.items():
                    for kind, M in d.items():
                        for j, K in enumerate(KGRID):
                            tpts.append(dict(model=model, group=grp, task=t, ranking=rk, test=kind, K=K, value=float(M[j, 0])))
            common = set.intersection(*[set(p) for p in per])
            agg = {}
            for rk in common:
                sc_keys = set.intersection(*[set(p[rk][0]) for p in per])
                cv_keys = set.intersection(*[set(p[rk][1]) for p in per])
                agg[rk] = ({k: np.mean([p[rk][0][k] for p in per], 0) for k in sc_keys},
                           {k: np.mean([p[rk][1][k] for p in per], 0) for k in cv_keys})
            cells[(model, grp)] = agg
            print(f"{model}/{grp}: {len(ts)} task(s), {len(agg)} rankings", flush=True)
    return cells, pd.DataFrame(used_all), pd.DataFrame(tpts)


def ci(x):
    return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def tables(cells):
    area, byk, paired, wins = [], [], [], []
    for (model, grp), agg in cells.items():
        moe = C.ARCH[model]["moe"]
        for rk, (sc, cv) in agg.items():
            for k, x in sc.items():
                p_, lo, hi = ci(x)
                area.append(dict(model=model, group=grp, moe=moe, ranking=rk, score=k, value=p_, lo=lo, hi=hi))
            for kind, M in cv.items():
                for j, K in enumerate(KGRID):
                    p_, lo, hi = ci(M[j])
                    byk.append(dict(model=model, group=grp, moe=moe, ranking=rk, test=kind, K=K, value=p_, lo=lo, hi=hi))
        for a_, b_ in (("cf", "relp"), ("cfrw", "relp"), ("nohalf", "relp"), ("relp2", "relp"), ("ig2", "relp"), ("cf", "ig2"),
                       ("cf", "nohalf"), ("relp", "ig8"), ("relp", "exact"), ("cf", "exact")):
            if a_ not in agg or b_ not in agg:
                continue
            for k in set(agg[a_][0]) & set(agg[b_][0]):
                d = agg[a_][0][k] - agg[b_][0][k]
                p_, lo, hi = ci(d)
                paired.append(dict(model=model, group=grp, moe=moe, a=a_, b=b_, measure=k, K=0, value=p_, lo=lo, hi=hi, rep=d))
            for kind in set(agg[a_][1]) & set(agg[b_][1]):
                for j, K in enumerate(KGRID):
                    d = agg[a_][1][kind][j] - agg[b_][1][kind][j]
                    p_, lo, hi = ci(d)
                    paired.append(dict(model=model, group=grp, moe=moe, a=a_, b=b_, measure=kind, K=K, value=p_, lo=lo, hi=hi, rep=d))
        for k in SCORES:
            have = {rk: agg[rk][0][k] for rk in METHODS if rk in agg and k in agg[rk][0]}
            if len(have) < 2:
                continue
            best = max(have, key=lambda r: have[r][0])
            for rk, x in have.items():
                d = have[best] - x
                wins.append(dict(model=model, group=grp, moe=moe, score=k, ranking=rk, best=best,
                                 ok=bool(np.percentile(d[1:], 2.5) <= 0) or rk == best, near=bool(d[0] <= 0.05),
                                 value=float(x[0])))
    return pd.DataFrame(area), pd.DataFrame(byk), pd.DataFrame(paired), pd.DataFrame(wins)


def pooled(paired, a_, b_, measure, K, sel=None):
    s = paired[(paired.a == a_) & (paired.b == b_) & (paired.measure == measure) & (paired.K == K)]
    if sel is not None:
        s = s[sel(s)]
    if s.empty:
        return None
    rep = np.mean(np.stack(s.rep.to_list()), 0)
    p_, lo, hi = ci(rep)
    return dict(n=len(s), value=p_, lo=lo, hi=hi, up=int((s.lo > 0).sum()), down=int((s.hi < 0).sum()))


def early_shares():
    """Share of each ranking's top-K at the early site: SVA layers 0-2 at a changed position; role units: the changed-token role
    (role 0) at layers 0-2. Plus the overlap of RelP-cf's and RelP's top-K. From p10_repair/rankings.json (signed orders)."""
    rec = []
    for model in SVA_MODELS:
        L, E = C.ARCH[model]["L"], C.ARCH[model]["E"]
        for t in list(C.TASKS) + list(OTHER.get(model, ())):
            grp = "sva" if t in C.TASKS else t
            rj = json.loads((base_dir(model, t) / "p10_repair/rankings.json").read_text())
            col = 2 if t in C.TASKS else 3
            tops = {}
            for rk in RANKS[:-1]:
                o = rj.get(rk[col])
                if o is None:
                    continue
                o = np.asarray(o, dtype=np.int64)
                if t in C.TASKS:
                    i = C.task_info(model, t)
                    l, p_, e = C.decode(o, model, t)
                    early = (l <= 2) & np.isin(p_, i["changed"])
                    chg = np.isin(p_, i["changed"])
                else:
                    l, rem = np.divmod(o, 2 * E)
                    role = rem // E
                    early = (l <= 2) & (role == 0)
                    chg = role == 0
                tops[rk[0]] = o
                for K in (1, 5, 20, 50):
                    rec.append(dict(model=model, group=grp, task=t, ranking=rk[0], K=K, early=float(early[:K].mean()),
                                    changed=float(chg[:K].mean())))
            if "cf" in tops and "relp" in tops:
                for K in (5, 20, 50):
                    rec.append(dict(model=model, group=grp, task=t, ranking="overlap_cf_relp", K=K,
                                    early=len(set(tops["cf"][:K]) & set(tops["relp"][:K])) / K, changed=np.nan))
    d = pd.DataFrame(rec)
    return d.groupby(["model", "group", "ranking", "K"], as_index=False)[["early", "changed"]].mean()


def top1_site():
    """Site of each ranking's top-1 unit per task (early = layers 0-2 at a changed position / changed-token role at layers 0-2)."""
    rec = []
    for model in SVA_MODELS:
        E = C.ARCH[model]["E"]
        for t in list(C.TASKS) + list(OTHER.get(model, ())):
            rj = json.loads((base_dir(model, t) / "p10_repair/rankings.json").read_text())
            col = 2 if t in C.TASKS else 3
            for rk in RANKS[:-1]:
                o = rj.get(rk[col])
                if not o:
                    continue
                if t in C.TASKS:
                    i = C.task_info(model, t)
                    l, p_, e = C.decode(np.asarray(o[:1]), model, t)
                    early = bool((l[0] <= 2) and (p_[0] in i["changed"]))
                    unit = f"L{l[0]}" + (f"E{e[0]:03d}" if E > 1 else "") + ("@chg" if p_[0] in i["changed"] else
                                                                         ("@fin" if p_[0] == i["final"] else f"@p{p_[0]}"))
                else:
                    l, rem = divmod(int(o[0]), 2 * E)
                    role, e = divmod(rem, E)
                    early = (l <= 2) and role == 0
                    unit = f"L{l}" + (f"E{e:03d}" if E > 1 else "") + ("@chg" if role == 0 else "@fin")
                rec.append(dict(model=model, task=t, ranking=rk[0], early=early, unit=unit))
    return pd.DataFrame(rec)


def why_table(tpts, early, top1):
    """Per task cell: top-1 anatomy (rescue / faithfulness / remaining after removal at K = 1) and the K = 5 changes RelP-cf - RelP
    against the change of the early share of the top 5 (task level)."""
    piv = tpts[tpts.K.isin([1, 5, 20])].pivot_table(index=["model", "group", "task", "ranking", "K"], columns="test", values="value")
    piv = piv.reset_index()
    an = piv[piv.K == 1].merge(top1, on=["model", "task", "ranking"], how="left")
    # early share per task (top 5)
    rec = []
    for model in SVA_MODELS:
        E = C.ARCH[model]["E"]
        for t in list(C.TASKS) + list(OTHER.get(model, ())):
            rj = json.loads((base_dir(model, t) / "p10_repair/rankings.json").read_text())
            col = 2 if t in C.TASKS else 3
            sh = {}
            for rk in RANKS[:-1]:
                o = rj.get(rk[col])
                if not o:
                    continue
                o = np.asarray(o[:20], dtype=np.int64)
                if t in C.TASKS:
                    i = C.task_info(model, t)
                    l, p_, e = C.decode(o, model, t)
                    ea = (l <= 2) & np.isin(p_, i["changed"])
                else:
                    l, rem = np.divmod(o, 2 * E)
                    ea = (l <= 2) & (rem // E == 0)
                sh[rk[0]] = (float(ea[:5].mean()), float(ea[:20].mean()))
            if "cf" not in sh or "relp" not in sh:
                continue
            g = lambda rk, kind, K: piv[(piv.model == model) & (piv.task == t) & (piv.ranking == rk) & (piv.K == K)][kind]
            row = dict(model=model, group="sva" if t in C.TASKS else t, task=t, d_early5=sh["cf"][0] - sh["relp"][0],
                       d_early20=sh["cf"][1] - sh["relp"][1], early5_cf=sh["cf"][0], early5_relp=sh["relp"][0])
            for kind in ("denoise", "keep", "keep_cf", "remove"):
                for K in (5, 20):
                    a_, b_ = g("cf", kind, K), g("relp", kind, K)
                    row[f"d_{kind}{K}"] = float(a_.iloc[0] - b_.iloc[0]) if len(a_) and len(b_) else np.nan
            rec.append(row)
    return an, pd.DataFrame(rec)


def neuron_level():
    """SVA neuron level: X6 (p10_naddback) + X9(b) (this agent's naddback): curves on K = 1 ... 2,000 with group bootstrap; per
    model mean over the tasks. Returns long table (model, ranking, test, K, value, lo, hi) and paired RelP-cf - RelP."""
    NK = (1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
    names = {"relp_B_signed": "relp", "ig_std_signed": "eapig", "ig_path_signed": "ig8", "relp_path_signed": "relp8",
             "grad_B_signed": "grad", "igact_signed": "igact", "random": "random"}
    mine = {"relp_cf_signed": "cf", "relp_cf_rw_signed": "cfrw", "relp_nohalf_signed": "nohalf", "relp_B_signed": "relp@p11",
            "random": "random@p11"}
    out, reps = [], {}
    for model in SVA_MODELS:
        per = []
        for t in C.TASKS:
            b = C.cell_dir(model, t)
            srcs = [(b / "p10_naddback/interventions.parquet", names)]
            if complete(MINE / model / t / "naddback"):
                srcs.append((MINE / model / t / "naddback/interventions.parquet", mine))
            W = None
            cur = {}
            for path, nm in srcs:
                if not path.exists():
                    continue
                c = C.Cell(path, model, t, path.parent.name, unit="neuron")
                if W is None:
                    W = np.vstack([np.ones(len(c.rows)), c.boot_weights(300, seed=zlib.crc32(f"p11n/{model}/{t}".encode()))])
                    rows0 = c.rows.row_id.tolist()
                elif c.rows.row_id.tolist() != rows0:
                    raise ValueError(f"neuron {model}/{t}: other rows")
                cv = c.curves(W)
                lab = c.labels
                for src_name, rk in nm.items():
                    idx = lab.index[lab.ranking == src_name]
                    if len(idx) == 0:
                        continue
                    for kind in ("denoise", "keep", "remove"):
                        V = pd.DataFrame(cv[kind][idx]).assign(budget=lab.loc[idx, "budget"].values).groupby("budget").mean()
                        V = V.reindex(NK)
                        cur.setdefault(rk, {})[kind] = V.to_numpy()
            per.append(cur)
        common = set.intersection(*[set(p) for p in per]) if per else set()
        for rk in common:
            for kind in ("denoise", "keep", "remove"):
                M = np.nanmean([p[rk][kind] for p in per], 0)               # [len(NK), R]
                reps[(model, rk, kind)] = M
                for j, K in enumerate(NK):
                    if np.isnan(M[j, 0]):
                        continue
                    p_, lo, hi = ci(M[j])
                    out.append(dict(model=model, ranking=rk, test=kind, K=K, value=p_, lo=lo, hi=hi))
    return pd.DataFrame(out), reps, NK


def fmt_ci(v, lo, hi, d=2):
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def write_table(area, byk, paired, wins, early, used, neur, nreps, NK, anat=None, why=None):
    L = ["# Phase 11 A1: RelP-cf and the other repair rankings on the three circuit tests", "",
         "Generated by `scripts/relp_p11_tests_a1.py` (definitions in its docstring). Held-out rows (validation + test), ratio of means, "
         "signed rankings (helpful units first). Units: SVA = expert-positions (dense: the MLP at a position); other tasks = role units "
         "(an expert or the MLP at the changed token or the final token). Areas = capped log-K areas over K = 1 ... 200 (suffix 20: "
         "K = 1 ... 20). Faithfulness has two references: the calibration mean (the RelP paper's test; mean ref.) and the twin sentence "
         "(MIB's counterfactual faithfulness; twin ref.). Completeness is reported as 1 - remaining after removal (higher = more "
         "complete) in the areas and as 'remaining after removal' (lower = more complete) at single K. Brackets: 95 % group-bootstrap "
         f"intervals ({B} replicates).", ""]
    cellname = lambda m, g: f"{C.ARCH[m]['short']} {GROUP_NAME[g]}"
    order = [(m, g) for g in GROUPS for m in SVA_MODELS if ((area.model == m) & (area.group == g)).any()]
    # 1. areas per cell
    L += ["## 1. Areas per cell (all 12 rankings and random; "
          "random omitted in dense cells)", ""]
    show = ["relp", "cf", "cfrw", "nohalf", "gatedet", "lxt", "relp2", "relp4", "ig2", "ig4", "ig8", "exact", "random"]
    for k in ("A_R", "A_F", "A_Fcf", "A_N", "H", "Hcf", "A_R20", "A_F20", "A_Fcf20", "A_N20"):
        s = area[area.score == k]
        if s.empty:
            continue
        L += [f"**{k}** ({SCORE_NAME.get(k.replace('20', ''), k)}{', K = 1 ... 20' if k.endswith('20') else ''})", "",
              "| cell | " + " | ".join(LAB[r] for r in show) + " |", "|---|" + "---|" * len(show)]
        for m, g in order:
            h = s[(s.model == m) & (s.group == g)].set_index("ranking")
            if h.empty:
                continue
            L.append(f"| {cellname(m, g)} | " + " | ".join(f"{h.value[r]:.2f}" if r in h.index else "-" for r in show) + " |")
        L.append("")
    # 2. paired RelP-cf - RelP
    L += ["## 2. Paired differences RelP-cf minus RelP (positive = RelP-cf better, except 'remaining after removal' where negative "
          "= RelP-cf more complete)", ""]
    for (a_, b_) in (("cf", "relp"), ("cfrw", "relp"), ("nohalf", "relp"), ("cf", "ig2")):
        L += [f"### {LAB[a_]} minus {LAB[b_]}", ""]
        meas = [("A_R", 0), ("A_F", 0), ("A_Fcf", 0), ("A_N", 0), ("H", 0), ("Hcf", 0), ("denoise", 5), ("denoise", 20), ("keep", 20),
                ("keep_cf", 5), ("keep_cf", 20), ("remove", 5), ("remove", 20), ("remove", 50)]
        hdr = [f"{m_} K={K}" if K else m_ for m_, K in meas]
        L += ["| cell | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(meas)]
        sub = paired[(paired.a == a_) & (paired.b == b_)]
        for m, g in order:
            cells_ = []
            for m_, K in meas:
                h = sub[(sub.model == m) & (sub.group == g) & (sub.measure == m_) & (sub.K == K)]
                if h.empty:
                    cells_.append("-")
                    continue
                r = h.iloc[0]
                star = "*" if (r.lo > 0 or r.hi < 0) else ""
                cells_.append(f"{r.value:+.2f}{star}")
            L.append(f"| {cellname(m, g)} | " + " | ".join(cells_) + " |")
        for tag, sel in (("pooled, all cells", None), ("pooled, SVA", lambda s: s.group == "sva"),
                         ("pooled, other tasks", lambda s: s.group != "sva"), ("pooled, MoE cells", lambda s: s.moe),
                         ("pooled, dense cells", lambda s: ~s.moe)):
            cells_ = []
            for m_, K in meas:
                r = pooled(paired, a_, b_, m_, K, sel)
                cells_.append("-" if r is None else f"{r['value']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] ({r['up']}+/{r['down']}-/{r['n']})")
            L.append(f"| **{tag}** | " + " | ".join(cells_) + " |")
        L += ["", "(* = 95 % interval excludes 0. Pooled rows: mean over cells [95 % interval] (cells significantly up / down / cells).)", ""]
    # 3. wins
    L += ["## 3. Best or not significantly worse (cells; out of the cells that have the score)", "",
          "Cell entries: cells where the ranking is best or not significantly worse (95 % paired bootstrap) (in brackets: within 0.05 "
          "of the best point value, the X10 criterion) / cells where the ranking has the score (the twin-reference keep was run for 8 "
          "rankings: RelP, RelP-cf, RelP-cf + routing weight, no half rule, RelP + 2-step interpolation, IG 2 and 8 steps, exact). The intervals cover held-out sampling only (rankings fixed), so ties are "
          "rare; differences below ~0.02 are at the level of bf16 batch noise.", ""]
    sc_show = ("A_R", "A_F", "A_Fcf", "A_N", "H", "Hcf", "A_R20", "A_F20", "A_Fcf20", "A_N20", "H20", "Hcf20")
    L += ["| ranking | " + " | ".join(sc_show) + " |", "|---|" + "---|" * len(sc_show)]
    for rk in METHODS:
        cells_ = []
        for k in sc_show:
            s = wins[(wins.score == k) & (wins.ranking == rk)]
            n = s[["model", "group"]].drop_duplicates().shape[0]
            if n == 0:
                cells_.append("-")
                continue
            cells_.append(f"{int(s.ok.sum())} ({int(s.near.sum())})/{n}")
        L.append(f"| {LAB[rk]} | " + " | ".join(cells_) + " |")
    L += ["", "Best ranking per cell (point estimate):", ""]
    for k in ("A_R", "A_F", "A_Fcf", "A_N", "H", "Hcf"):
        s = wins[wins.score == k].drop_duplicates(["model", "group"])
        if s.empty:
            continue
        L.append(f"- {k}: " + "; ".join(f"{cellname(r.model, r.group)} {LAB[r.best]}" for r in s.itertuples()))
    L.append("")
    # 4. by K
    L += ["## 4. The tests at single K (mean over the cells of a group; RelP / RelP-cf / IG 2 steps / exact / random)", ""]
    grp_sets = [("SVA, MoE (Qwen3, Mixtral, OLMoE)", lambda s: (s.group == "sva") & s.moe),
                ("SVA, dense (Qwen3-4B, Mistral-7B, Llama-3.1-8B)", lambda s: (s.group == "sva") & ~s.moe),
                ("CounterFact (Qwen3, Mixtral)", lambda s: s.group == "counterfact"),
                ("IOI (5 models)", lambda s: s.group == "l_ioi"), ("binding (5 models)", lambda s: s.group == "l_bind"),
                ("e3_e2a (5 models)", lambda s: s.group == "e3_e2a")]
    for kind in TESTS:
        L += [f"**{TNAME[kind]}**", "", "| group | K | " + " | ".join(LAB[r] for r in ("relp", "cf", "nohalf", "ig2", "ig8", "exact", "random")) + " |",
              "|---|---|" + "---|" * 7]
        for gname, sel in grp_sets:
            s = byk[(byk.test == kind)]
            s = s[sel(s)]
            if s.empty:
                continue
            for K in (1, 5, 20, 50, 200):
                h = s[s.K == K].groupby("ranking").value.mean()
                L.append(f"| {gname} | {K} | " + " | ".join(f"{h[r]:.2f}" if r in h.index else "-" for r in
                                                           ("relp", "cf", "nohalf", "ig2", "ig8", "exact", "random")) + " |")
        L.append("")
    # 5. drawback by test: RelP - IG 8 steps
    L += ["## 5. Where RelP's miss shows: RelP minus IG over the inputs (8 steps), mean over cells [95 % interval] (cells "
          "significantly below / above / cells)", "",
          "Rescue and faithfulness: negative = RelP worse. Remaining after removal: positive = RelP worse (less complete).", ""]
    for kind in TESTS:
        L += [f"**{TNAME[kind]}**", "", "| group | " + " | ".join(f"K = {K}" for K in (1, 5, 20, 50, 200)) + " |", "|---|" + "---|" * 5]
        for gname, sel in grp_sets:
            cells_ = []
            for K in (1, 5, 20, 50, 200):
                r = pooled(paired, "relp", "ig8", kind, K, sel)
                cells_.append("-" if r is None else f"{r['value']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] ({r['down']}/{r['up']}/{r['n']})")
            L.append(f"| {gname} | " + " | ".join(cells_) + " |")
        L.append("")
    # 5b. compact version for the section
    L += ["**Compact (values only): RelP minus IG 8 steps, mean over the cells of a group**", "",
          "| test | K | " + " | ".join(g for g, _ in grp_sets) + " |", "|---|---|" + "---|" * len(grp_sets)]
    for kind in TESTS:
        for K in (1, 5, 20, 50, 200):
            vals = []
            for gname, sel in grp_sets:
                r = pooled(paired, "relp", "ig8", kind, K, sel)
                vals.append("-" if r is None else f"{r['value']:+.2f}")
            L.append(f"| {TNAME[kind]} | {K} | " + " | ".join(vals) + " |")
    L.append("")
    # 6. neuron level
    if not neur.empty:
        L += ["## 6. Neuron level (SVA; mean of the 4 tasks; held-out; the protocol's routed mean for keep / remove)", "",
              "relp = RelP endpoint B (X6 run); cf / cfrw / nohalf = this agent's X9(b) run (relp@p11 = RelP re-evaluated in the same run); "
              "eapig = IG over the inputs, standard form; ig8 = path-integral form (conductance), 8 steps; random matched to RelP.", ""]
        rks = [r for r in ("relp", "relp@p11", "cf", "cfrw", "nohalf", "eapig", "ig8", "grad", "random") if r in set(neur.ranking)]
        for kind in ("denoise", "keep", "remove"):
            L += [f"**{TNAME[kind]}**", "", "| model | K | " + " | ".join(rks) + " |", "|---|---|" + "---|" * len(rks)]
            for m in SVA_MODELS:
                s = neur[(neur.model == m) & (neur.test == kind)]
                if s.empty:
                    continue
                for K in (10, 50, 200, 1000):
                    h = s[s.K == K].set_index("ranking").value
                    L.append(f"| {C.ARCH[m]['short']} | {K} | " + " | ".join(f"{h[r]:.2f}" if r in h.index else "-" for r in rks) + " |")
            L.append("")
        if any(k[1] == "cf" for k in nreps):
            L += ["Paired neuron-level differences RelP-cf minus RelP (same run), mean of 4 tasks [95 % interval]:", "",
                  "| model | " + " | ".join(f"{TNAME[k]} K={K}" for k in ("denoise", "keep", "remove") for K in (50, 200)) + " |",
                  "|---|" + "---|" * 6]
            for m in SVA_MODELS:
                if (m, "cf", "keep") not in nreps:
                    continue
                ref = "relp@p11" if (m, "relp@p11", "keep") in nreps else "relp"
                cells_ = []
                for k in ("denoise", "keep", "remove"):
                    for K in (50, 200):
                        j = NK.index(K)
                        d = nreps[(m, "cf", k)][j] - nreps[(m, ref, k)][j]
                        cells_.append(fmt_ci(*ci(d)))
                L.append(f"| {C.ARCH[m]['short']} | " + " | ".join(cells_) + " |")
            L.append("")
        L += ["Pooled over the models that have both rankings (mean of the per-model task means [95 % interval] (models significantly "
              "above / below / models)); rescue and faithfulness: positive = first ranking better; remaining: negative = first better:", "",
              "| comparison | test | " + " | ".join(f"K = {K}" for K in (10, 50, 200, 1000)) + " |", "|---|---|" + "---|" * 4]
        for a_, b_ in (("relp", "eapig"), ("cf", "relp"), ("cf", "eapig"), ("nohalf", "relp")):
            for k in ("denoise", "keep", "remove"):
                cells_ = []
                for K in (10, 50, 200, 1000):
                    j = NK.index(K)
                    ds = []
                    for m in SVA_MODELS:
                        aa = nreps.get((m, a_, k))
                        bk = "relp@p11" if (b_ == "relp" and (m, "relp@p11", k) in nreps) else b_
                        bb = nreps.get((m, bk, k))
                        if aa is not None and bb is not None and not np.isnan(aa[j, 0]) and not np.isnan(bb[j, 0]):
                            ds.append(aa[j] - bb[j])
                    if not ds:
                        cells_.append("-")
                        continue
                    rep = np.mean(ds, 0)
                    up = sum(np.percentile(d[1:], 2.5) > 0 for d in ds)
                    dn = sum(np.percentile(d[1:], 97.5) < 0 for d in ds)
                    v, lo, hi = ci(rep)
                    cells_.append(f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}] ({up}/{dn}/{len(ds)})")
                L.append(f"| {a_} - {b_} | {TNAME[k]} | " + " | ".join(cells_) + " |")
        L.append("")
    # 7. early shares
    L += ["## 7. Where the units sit: share of the top-K at the early site (SVA: layers 0-2 at a changed position; other tasks: "
          "the changed-token role at layers 0-2) and overlap of RelP-cf's top-K with RelP's", ""]
    rks = ["relp", "cf", "nohalf", "relp2", "ig2", "ig8", "exact"]
    L += ["| cell | K | " + " | ".join(LAB[r] for r in rks) + " | overlap RelP-cf / RelP |", "|---|---|" + "---|" * (len(rks) + 1)]
    for m, g in order:
        for K in (5, 20):
            h = early[(early.model == m) & (early.group == g) & (early.K == K)].set_index("ranking").early
            if h.empty:
                continue
            L.append(f"| {cellname(m, g)} | {K} | " + " | ".join(f"{h[r]:.2f}" if r in h.index else "-" for r in rks) +
                     f" | {h.get('overlap_cf_relp', np.nan):.2f} |")
    L.append("")
    if anat is not None and not anat.empty:
        L += ["## 8. Why: the top-1 unit of RelP and RelP-cf per task (held-out rescue / faithfulness (mean ref.) / remaining after "
              "removal at K = 1; early = layers 0-2 at the changed word)", "",
              "| model | task | RelP top-1 | rescue / faithf. / remaining | RelP-cf top-1 | rescue / faithf. / remaining |",
              "|---|---|---|---|---|---|"]
        for (m, t), s_ in anat.groupby(["model", "task"], sort=False):
            r0 = s_[s_.ranking == "relp"]
            r1 = s_[s_.ranking == "cf"]
            if r0.empty or r1.empty:
                continue
            f = lambda r: f"{r.denoise.iloc[0]:.2f} / {r.keep.iloc[0]:.2f} / {r.remove.iloc[0]:.2f}"
            L.append(f"| {C.ARCH[m]['short']} | {t} | {r0.unit.iloc[0]}{' (early)' if r0.early.iloc[0] else ''} | {f(r0)} | "
                     f"{r1.unit.iloc[0]}{' (early)' if r1.early.iloc[0] else ''} | {f(r1)} |")
        L.append("")
        e1 = anat[(anat.early == True) & anat.ranking.isin(["cf", "relp", "nohalf", "ig2", "ig8", "exact"])]  # noqa: E712
        l1 = anat[(anat.early == False) & anat.ranking.isin(["cf", "relp", "nohalf", "ig2", "ig8", "exact"])]  # noqa: E712
        if len(e1) and len(l1):
            L += [f"Top-1 units over the six rankings and 41 task cells: early ({len(e1)}): rescue median {e1.denoise.median():.2f}, "
                  f"faithfulness {e1.keep.median():.2f}, remaining after removal {e1.remove.median():.2f}; late / other ({len(l1)}): rescue "
                  f"{l1.denoise.median():.2f}, faithfulness {l1.keep.median():.2f}, remaining {l1.remove.median():.2f}.", ""]
    if why is not None and not why.empty:
        from scipy.stats import spearmanr
        L += ["## 9. Why: completeness and rescue changes at K = 5 against the change of the early share of the top 5 (task cells)", ""]
        for col in ("d_remove5", "d_denoise5", "d_keep20", "d_remove20"):
            x = why.dropna(subset=[col])
            if len(x) > 3:
                rho = spearmanr(x.d_early5 if col.endswith("5") else x.d_early20, x[col]).correlation
                L.append(f"- {col} vs change of the early share ({'top 5' if col.endswith('5') else 'top 20'}): Spearman {rho:.2f} over "
                         f"{len(x)} task cells")
        if anat is not None and not anat.empty:
            c1 = anat[anat.ranking == "cf"][["model", "task", "remove", "denoise"]].rename(columns={"remove": "left1", "denoise": "r1"})
            j = why.merge(c1, on=["model", "task"])
            e = j[j.d_early5 > 0].dropna(subset=["d_remove5"])
            if len(e) > 3:
                r1 = spearmanr(e.left1, e.d_remove5)
                r2 = spearmanr(e.d_early5 * e.left1, e.d_remove5)
                L.append(f"- over the {len(e)} task cells where RelP-cf moves early units into the top 5: change of remaining after removal at "
                         f"K = 5 vs the share of the margin LEFT when RelP-cf's top-1 unit alone is removed (redundancy of that unit): "
                         f"Spearman {r1.correlation:.2f} (p = {r1.pvalue:.3f}); vs (change of the early share) x (that redundancy): "
                         f"{r2.correlation:.2f} (p = {r2.pvalue:.3f})")
        L += ["", "| model | task | early share top 5: RelP -> RelP-cf | d rescue K=5 | d remaining K=5 | d faithf. K=20 | d remaining K=20 |",
              "|---|---|---|---|---|---|---|"]
        for r in why.itertuples():
            L.append(f"| {C.ARCH[r.model]['short']} | {r.task} | {r.early5_relp:.1f} -> {r.early5_cf:.1f} | {r.d_denoise5:+.2f} | "
                     f"{r.d_remove5:+.2f} | {r.d_keep20:+.2f} | {r.d_remove20:+.2f} |")
        L.append("")
    if not used.empty:
        u = used[used.test == "keep_cf"].groupby("source").size()
        L += [f"keep_cf sources ((model, task, ranking) triples): {u.to_dict()}", ""]
    (TAB / "relp_moe_p11_tests_cf.md").write_text("\n".join(L) + "\n")
    print("wrote", TAB / "relp_moe_p11_tests_cf.md")


RSTYLE = {"relp": (P.PAL[0], "-", "o", 1.9), "cf": (P.PAL[1], "-", "s", 2.1), "cfrw": (P.PAL[1], ":", "s", 1.3),
          "nohalf": (P.PAL[3], "--", "^", 1.6), "relp2": (P.PAL[0], "--", "v", 1.4), "ig2": (P.PAL[5], "-", "D", 1.9),
          "ig8": (P.PAL[5], ":", "P", 1.4), "exact": (P.BLACK, "-", "D", 1.6), "random": (P.LGREY, "-.", None, 1.5)}


def fig_curves(byk):
    groups = [("SVA, MoE", lambda s: (s.group == "sva") & s.moe), ("SVA, dense", lambda s: (s.group == "sva") & ~s.moe),
              ("IOI", lambda s: s.group == "l_ioi"), ("binding", lambda s: s.group == "l_bind"),
              ("e3_e2a", lambda s: s.group == "e3_e2a"), ("CounterFact", lambda s: s.group == "counterfact")]
    rks = ["relp", "cf", "nohalf", "ig2", "exact", "random"]
    fig, axes = plt.subplots(len(TESTS), len(groups), figsize=(2.75 * len(groups), 2.3 * len(TESTS)), squeeze=False, sharex=True)
    for c, (gname, sel) in enumerate(groups):
        for r, kind in enumerate(TESTS):
            ax = axes[r, c]
            s = byk[byk.test == kind]
            s = s[sel(s)]
            for rk in rks:
                h = s[s.ranking == rk].groupby("K").value.mean()
                if h.empty:
                    continue
                col, ls, mk, lw = RSTYLE[rk]
                ax.plot(h.index, h.values, color=col, ls=ls, marker=mk, ms=3, lw=lw, label=LAB[rk])
            ax.set_xscale("log")
            P.style_axes(ax)
            ax.axhline(1.0 if kind != "remove" else 0.0, color=P.GREY, lw=0.6, ls=":")
            if r == 0:
                ax.set_title(gname)
            if c == 0:
                ax.set_ylabel(TNAME[kind])
            if r == len(TESTS) - 1:
                ax.set_xlabel("K (units)")
            if s.empty:
                ax.text(0.5, 0.5, "pending (X9)", transform=ax.transAxes, ha="center", va="center", color=P.GREY)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", ncol=len(rks), bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("RelP-cf vs RelP on the three circuit tests (held-out, mean over the cells of each group; dash-dot grey = matched random, MoE cells only)",
                 y=1.07, fontsize=10)
    fig.tight_layout()
    P.save(fig, FIG / "relp_moe_p11_tests_curves.png")


def fig_paired(paired):
    meas = [("A_R", 0, "rescue area"), ("A_F", 0, "faithfulness area\n(mean ref.)"), ("A_Fcf", 0, "faithfulness area\n(twin ref.)"),
            ("A_N", 0, "completeness area\n(1 - remaining)"), ("remove", 5, "remaining after\nremoval, K = 5"),
            ("H", 0, "H\n(mean ref.)"), ("Hcf", 0, "H\n(twin ref.)")]
    sub = paired[(paired.a == "cf") & (paired.b == "relp")]
    cells_ = [(m, g) for g in GROUPS for m in SVA_MODELS if ((sub.model == m) & (sub.group == g)).any()]
    fig, axes = plt.subplots(1, len(meas), figsize=(2.2 * len(meas) + 1.5, 0.28 * len(cells_) + 1.4), sharey=True)
    y = np.arange(len(cells_))[::-1]
    for ax, (m_, K, title) in zip(axes, meas):
        for yi, (m, g) in zip(y, cells_):
            h = sub[(sub.model == m) & (sub.group == g) & (sub.measure == m_) & (sub.K == K)]
            if h.empty:
                continue
            r = h.iloc[0]
            good = (r.lo > 0) if m_ != "remove" else (r.hi < 0)
            bad = (r.hi < 0) if m_ != "remove" else (r.lo > 0)
            col = P.PAL[2] if good else (P.PAL[7] if bad else P.GREY)
            ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=1.4)
            ax.plot(r.value, yi, "o", color=col, ms=4)
        ax.axvline(0, color=P.INK2, lw=0.8)
        P.style_axes(ax, "x")
        ax.set_title(title, fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{C.ARCH[m]['short']} {GROUP_NAME[g]}" for m, g in cells_], fontsize=8)
    fig.suptitle("RelP-cf minus RelP per cell (95 % group-bootstrap interval; green = RelP-cf significantly better, red = worse)",
                 fontsize=10)
    fig.tight_layout()
    P.save(fig, FIG / "relp_moe_p11_tests_paired.png")


def fig_drawback(paired):
    groups = [("SVA, MoE", lambda s: (s.group == "sva") & s.moe, P.PAL[0], "o"),
              ("SVA, dense", lambda s: (s.group == "sva") & ~s.moe, P.PAL[6], "v"),
              ("IOI", lambda s: s.group == "l_ioi", P.PAL[1], "s"), ("binding", lambda s: s.group == "l_bind", P.PAL[7], "D"),
              ("e3_e2a", lambda s: s.group == "e3_e2a", P.PAL[3], "^"), ("CounterFact", lambda s: s.group == "counterfact", P.GREY, "P")]
    fig, axes = plt.subplots(1, len(TESTS), figsize=(3.3 * len(TESTS), 2.9), sharex=True)
    for ax, kind in zip(axes, TESTS):
        sign = -1 if kind == "remove" else 1
        for gname, sel, col, mk in groups:
            xs, ys, lo, hi = [], [], [], []
            for K in KGRID:
                r = pooled(paired, "relp", "ig8", kind, K, sel)
                if r is None:
                    continue
                xs.append(K)
                ys.append(sign * r["value"])
                a_, b_ = sign * r["lo"], sign * r["hi"]
                lo.append(min(a_, b_))
                hi.append(max(a_, b_))
            if xs:
                ax.plot(xs, ys, color=col, marker=mk, ms=3, lw=1.5, label=gname)
                ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0)
        ax.axhline(0, color=P.INK2, lw=0.8)
        ax.set_xscale("log")
        P.style_axes(ax)
        ax.set_title(TNAME[kind] if kind != "remove" else "completeness\n(sign flipped: below 0 = RelP less complete)", fontsize=9)
        ax.set_xlabel("K (units)")
    axes[0].set_ylabel("RelP minus IG over the inputs (8 steps)\n(below 0 = RelP worse)")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", ncol=len(groups), bbox_to_anchor=(0.5, 1.02), fontsize=8.5)
    fig.suptitle("Where RelP's early-site miss shows, by test and K (mean over the cells of a group; band = 95 % interval)",
                 fontsize=10, y=1.09)
    fig.tight_layout()
    P.save(fig, FIG / "relp_moe_p11_tests_drawback.png")


def fig_neurons(neur):
    if neur.empty:
        return
    rks = [r for r in ("relp", "cf", "nohalf", "eapig", "ig8", "random") if r in set(neur.ranking)]
    st = {"relp": RSTYLE["relp"], "cf": RSTYLE["cf"], "nohalf": RSTYLE["nohalf"], "eapig": (P.PAL[5], "-", "D", 1.9),
          "ig8": RSTYLE["ig8"], "random": RSTYLE["random"]}
    lab = {"relp": "RelP", "cf": "RelP-cf", "nohalf": "no half rule", "eapig": "IG inputs (EAP-IG)", "ig8": "IG inputs, path form",
           "random": "random"}
    fig, axes = plt.subplots(3, len(SVA_MODELS), figsize=(2.6 * len(SVA_MODELS), 6.6), squeeze=False, sharex=True)
    for c, m in enumerate(SVA_MODELS):
        for r, kind in enumerate(("denoise", "keep", "remove")):
            ax = axes[r, c]
            for rk in rks:
                h = neur[(neur.model == m) & (neur.test == kind) & (neur.ranking == rk)].sort_values("K")
                if h.empty:
                    continue
                col, ls, mk, lw = st[rk]
                ax.plot(h.K, h.value, color=col, ls=ls, marker=mk, ms=2.5, lw=lw, label=lab[rk])
            ax.set_xscale("log")
            P.style_axes(ax)
            ax.axvline(200, color=P.GREY, lw=0.6, ls=":")
            if r == 0:
                ax.set_title(C.ARCH[m]["short"])
            if c == 0:
                ax.set_ylabel(TNAME[kind])
            if r == 2:
                ax.set_xlabel("K (neurons)")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", ncol=len(rks), bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Neuron level, SVA (mean of 4 tasks; dotted line: K = 200, the size of Arora et al.'s circuits)", y=1.06, fontsize=10)
    fig.tight_layout()
    P.save(fig, FIG / "relp_moe_p11_tests_neurons.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells, used, tpts = build()
    area, byk, paired, wins = tables(cells)
    early = early_shares()
    top1 = top1_site()
    anat, why = why_table(tpts, early, top1)
    tpts.to_parquet(OUT / "task_points.parquet", index=False)
    anat.to_parquet(OUT / "top1_anatomy.parquet", index=False)
    why.to_parquet(OUT / "why.parquet", index=False)
    neur, nreps, NK = neuron_level()
    area.to_parquet(OUT / "areas.parquet", index=False)
    byk.to_parquet(OUT / "byK.parquet", index=False)
    paired.drop(columns="rep").to_parquet(OUT / "paired.parquet", index=False)
    wins.to_parquet(OUT / "wins.parquet", index=False)
    early.to_parquet(OUT / "early.parquet", index=False)
    neur.to_parquet(OUT / "neurons.parquet", index=False)
    used.to_parquet(OUT / "sources.parquet", index=False)
    write_table(area, byk, paired, wins, early, used, neur, nreps, NK, anat, why)
    fig_curves(byk)
    fig_paired(paired)
    fig_drawback(paired)
    fig_neurons(neur)
    # compact numbers for the section
    summ = {}
    for a_, b_ in (("cf", "relp"), ("nohalf", "relp"), ("cfrw", "relp"), ("cf", "ig2"), ("relp", "ig8")):
        for m_, K in (("A_R", 0), ("A_F", 0), ("A_Fcf", 0), ("A_N", 0), ("H", 0), ("Hcf", 0), ("denoise", 5), ("denoise", 20),
                      ("keep", 20), ("keep", 200), ("keep_cf", 5), ("keep_cf", 20), ("remove", 5), ("remove", 20), ("remove", 50)):
            for tag, sel in (("all", None), ("sva", lambda s: s.group == "sva"), ("other", lambda s: s.group != "sva")):
                r = pooled(paired, a_, b_, m_, K, sel)
                if r:
                    summ[f"{a_}-{b_}/{m_}/K{K}/{tag}"] = r
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print("done")


if __name__ == "__main__":
    main()
