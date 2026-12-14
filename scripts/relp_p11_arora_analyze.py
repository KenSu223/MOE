#!/usr/bin/env python3
"""Phase 11 X1 analysis (agent p11-arora; CPU, .venv-analysis): RelP-cf vs RelP in the authors' pipeline on Arora et al.'s models.

  verify   verification (b) / forward checks / unit test -> results/relp_p11/arora/verify/verify_summary.json,
           results/tables/relp_moe_p11_arora_verify.md
  main     (default) faithfulness F / completeness C of every (model, variant, task) run of scripts/relp_p11_arora.py theirs:
           - F, C at K = 10, 20, 50, 100, 200, 500 neurons, linear in log K between the thresholds of THEIR grid (as Phase 10 table 4.2),
             and the exact-K values (extra thresholds keeping exactly K neurons);
           - K(F >= 0.8), K(C <= 0.1): first circuit size on their grid from which the value stays passing (and on the finer
             grid = their grid + exact-K points);
           - capped log-K areas on K = 10 ... 500 (trapezoid in log K, exact-K values): A_F = mean clip(F, 0, 1), A_N = mean
             clip(1 - C, 0, 1), G = A_F + A_N - 1 (Phase-10 metrics section 4.1, without rescue);
           - bootstrap 95 % intervals over the 40 test pairs (2,000 resamples, paired across variants of a model / task; task means
             resample each task's pairs independently);
           - node scores (nodes_export.pt): share of the top 200 neurons in layers 0-2 and at the changed (subject) token; top-200
             overlap and Pearson between variants.
           -> results/tables/relp_moe_p11_arora.md, results/relp_p11/arora/summary.json, results/figures/relp_moe_p11_arora_curves.png"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from relp_moe_p9_auc import md  # noqa: E402

OUT = ROOT / "results/relp_p11/arora"
P10X = ROOT / "results/relp_xcheck/llama31_8b"
TASKS = ("simple", "nounpp", "rc", "within_rc")
MODELS = ("llama31_8b", "gemma2_2b", "llama31_8b_instruct", "gemma2_9b")
MNAME = {"llama31_8b": "Llama-3.1-8B", "gemma2_2b": "Gemma-2-2B", "llama31_8b_instruct": "Llama-3.1-8B-Instruct", "gemma2_9b": "Gemma-2-9B"}
VARIANTS = ("relp_released", "relp_fixed", "relp_cf", "relp_nohalf", "ig_fixed", "ig_released", "relp_cf_noL02")
VNAME = {"relp_released": "RelP as released (no causal mask)", "relp_fixed": "RelP, mask restored", "relp_cf": "RelP-cf",
         "relp_nohalf": "RelP without half rule", "ig_fixed": "IG over activations, interpolation applied",
         "ig_released": "IG over activations as released (= plain gradient)",
         "relp_cf_noL02": "diagnostic: RelP-cf ranking with layers 0-2 excluded"}
KS = (10, 20, 50, 100, 200, 500)
NB = 2000


# ------------------------------------------------------------------------------------------------------------------------------
def load(z):
    return torch.load(z, map_location="cpu", weights_only=False)


def nodes_arr(nodes):
    L = len([k for k in nodes if k.startswith("mlp_")])
    return np.stack([np.asarray(nodes[f"mlp_{l}"], dtype=np.float64) for l in range(L)])     # [L, T, I]


def topk(x, k):
    return set(np.argsort(-np.abs(x.ravel()), kind="stable")[:k].tolist())


def agree(x, y, name):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    assert x.shape == y.shape, (name, x.shape, y.shape)
    xf, yf = x.ravel(), y.ravel()
    r = dict(comparison=name, pearson=float(np.corrcoef(xf, yf)[0, 1]), slope=float(np.polyfit(xf, yf, 1)[0]),
             rel_l2=float(np.linalg.norm(yf - xf) / np.linalg.norm(xf)))
    for k in (10, 100, 1000):
        r[f"top{k}_overlap"] = len(topk(x, k) & topk(y, k)) / k
    r["top1_same"] = topk(x, 1) == topk(y, 1)
    return r


def cmd_verify():
    rows, fwd = [], []
    for t in TASKS:
        e = OUT / f"verify/ours_engine/{t}/nodes.pt"
        if not e.exists():
            continue
        ours = load(e)
        th = lambda v: OUT / f"verify/ours_pairs/{t}/nodes_{v}.pt"  # noqa: E731
        p10 = P10X / t / "nodes_relp.pt"
        if p10.exists():
            r = agree(ours["relp"].numpy(), nodes_arr(load(p10)["nodes"]), "our engine RelP vs authors' RelP (mask restored; Phase-10 run)")
            rows.append(dict(task=t, **r))
        for v, ov in (("relp_cf", "relp_cf"), ("relp_nohalf", "relp_nohalf")):
            if th(v).exists():
                rows.append(dict(task=t, **agree(ours[ov].numpy(), nodes_arr(load(th(v))["nodes"]), f"our engine {ov} vs authors' code {v} (this driver)")))
        if th("relp_port").exists() and p10.exists():
            rows.append(dict(task=t, **agree(nodes_arr(load(p10)["nodes"]), nodes_arr(load(th("relp_port"))["nodes"]),
                                             "authors' RelP vs our port of their rules (Gemma-2 code path) on Llama")))
        rows.append(dict(task=t, **agree(ours["relp"].numpy(), ours["relp_cf"].numpy(), "context: our RelP vs our RelP-cf")))
        # forward check of the authors' scoring model vs our engine margins (same rows)
        for v in ("relp_cf", "relp_nohalf"):
            mf = OUT / f"verify/ours_pairs/{t}/nodes_{v}_meta.json"
            cs = ROOT / f"results/relp_sva_moe/llama31_8b/paper/{t}/score_zero/cases.parquet"
            if mf.exists() and cs.exists():
                m = json.loads(mf.read_text())
                c = pd.read_parquet(cs).set_index("row_id")
                d = np.array(m["forward_check"]["margins"]) - c.loc[m["forward_check"]["rows"], "margin_A"].values
                fwd.append(dict(task=t, variant=v, tokenization_mismatches=m["tokenization_mismatches"],
                                max_abs_margin_diff_vs_our_engine=float(np.abs(d).max())))
    R = pd.DataFrame(rows)
    F = pd.DataFrame(fwd)
    fc = []
    for f in sorted((OUT / "verify").glob("fwdcheck_*.json")):
        d = json.loads(f.read_text())
        fc.append({k: v for k, v in d.items() if not isinstance(v, (list, dict))} |
                  ({"authors_own_replacement_model_on_gemma2 (evidence that their code does not support Gemma-2; not a check of our port)":
                    d["their_stop_nonlinear_grad_on_gemma2"]} if "their_stop_nonlinear_grad_on_gemma2" in d else {}))
    fc2 = []
    for f in sorted((OUT / "verify").glob("fwdcheck2_*.json")):
        d = json.loads(f.read_text())
        fc2.append(dict(model=d["model"], task=d["task"], n=d["n"], passed=d["passed"], logit_max=d["logit_max"],
                        exact_gate_bit_identical=d["exact_gate"]["bit_identical_logits"], exact_gate_max_logit_diff=d["exact_gate"]["max_abs_logit_diff"],
                        their_gate_rule_max_margin_diff=d["their_gate_rule"]["max_abs_margin_diff"],
                        their_gate_rule_mean_margin_diff=d["their_gate_rule"]["mean_margin_diff"],
                        bf16_step=d["their_gate_rule"]["bf16_step_at_max_logit"], norms_wrapped=d["n_norms_wrapped"],
                        norm_convention="; ".join(d["norm_convention"]), final_softcap=d["final_logit_softcap_wrapped"]))
    ut = json.loads((OUT / "verify/unittest_split.json").read_text()) if (OUT / "verify/unittest_split.json").exists() else {}
    files = {}
    for f in sorted((OUT / "verify").glob("files_*.json")):
        d = json.loads(f.read_text())
        files[d["key"]] = dict(gated=d["gated"], revision=d["gated_revision"], all_identical=d["all_identical"],
                               n_files=len(d["files"]), sources=sorted({r["source"] for r in d["files"]}))
    target = None
    cf = R[R.comparison.str.contains("relp_cf vs authors")] if len(R) else R
    if len(cf):
        target = dict(min_pearson=float(cf.pearson.min()), min_top100=float(cf.top100_overlap.min()),
                      passed=bool(cf.pearson.min() >= 0.999 and cf.top100_overlap.min() >= 0.98))
    summ = dict(node_agreement=R.to_dict("records"), forward_vs_engine=F.to_dict("records"), forward_checks=fc, gemma_port_native_forward=fc2, unittest=ut,
                files=files, relp_cf_target=target)
    (OUT / "verify/verify_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    lines = ["# Phase 11 X1 verification (p11-arora)", "", "Generated by scripts/relp_p11_arora_analyze.py verify.", "",
             "## Checkpoints (every used file hashed against the gated repository's API metadata)", "",
             md(pd.DataFrame([dict(model=k, **v) for k, v in files.items()]).set_index("model")) if files else "(none)", "",
             "## Unit test of the counterfactual split (one gated product; Delta h reconstructed from the cf coefficients)", "",
             md(pd.DataFrame({k: v for k, v in ut.items() if isinstance(v, dict)}).T.round(10)) if ut else "(not run)", "",
             "## Node scores on our 300 discovery pairs per task (Llama-3.1-8B; endpoint A = the authors' clean-run gradient)", "",
             md(R.set_index(["comparison", "task"]).round(4)) if len(R) else "(not run)", "",
             f"Target for RelP-cf (Pearson >= 0.999 and top-100 overlap >= 0.98 in every task): {target}", "",
             "## Forward of the authors' scoring model vs our engine (clean margins, first 20 rows)", "",
             md(F.set_index(["task", "variant"]).round(4)) if len(F) else "(not run)", "",
             "## Replacement model vs plain model forward (their 40 test examples, final-position margins / logits)", "",
             md(pd.DataFrame(fc).set_index(["model", "variant", "task"]).round(4)) if fc else "(not run)", "",
             "## Gemma-2 port vs the native HF forward (scripts/relp_p11_arora_fwdcheck2.py; same weights, their 40 test pairs)", "",
             "exact gate = the port with the gate value computed exactly (every other piece returns the exact HF value) -> must be bit-identical;",
             "their gate rule = the port as run (a = z * act(z)/(z + 1e-10) in bf16, the authors' RelPGradMLP value); passed = bit-identical and",
             "max |margin difference| <= 4 bf16 steps of the largest logit.", "",
             md(pd.DataFrame(fc2).set_index("model").round(4)) if fc2 else "(not run)", ""]
    (ROOT / "results/tables/relp_moe_p11_arora_verify.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------------------------------------
def run_files(model, variant, task):
    d = OUT / "theirs" / model / variant / task
    me = d / "run_meta_eval.json"
    pe = sorted(d.glob("*/per_example.pt"))
    if not me.exists() or not pe:
        return None
    meta = json.loads(me.read_text())
    js = sorted(d.glob("*/faithfulness_and_completeness/*.json"), key=lambda p: p.stat().st_mtime)
    data = json.loads(js[-1].read_text())
    P = load(pe[-1])
    n_grid, n_ex = meta["n_their_grid"], len(meta["exact_K"])
    assert len(data) == n_grid + n_ex + 2 == len(P["n_nodes"]), (model, variant, task)
    C = pd.DataFrame(data)
    C["idx"] = np.arange(len(C))
    C["kind"] = ["grid"] * n_grid + ["exact"] * n_ex + ["none", "all"]
    C["exact_K"] = [np.nan] * n_grid + list(meta["exact_K"]) + [np.nan, np.nan]
    fm, fe = P["fm"].double().numpy(), P["fempty"].double().numpy()
    fc, fcc = P["fc"].double().numpy(), P["fccomp"].double().numpy()
    chk = np.abs((fc.mean(1) - fe.mean()) / (fm.mean() - fe.mean()) - C.faithfulness.values).max()
    # their eval averages bf16 metric vectors in bf16 (.mean().item()); we average the same per-example values in fp64, so the
    # ratios differ from their json by bf16 rounding of the means (observed <= ~0.005)
    assert chk < 0.03, (model, variant, task, chk)
    return dict(curve=C, fm=fm, fe=fe, fc=fc, fcc=fcc, meta=meta, dir=d, json_check=float(chk))


def interp_grid(nn, val, k):
    """value at K = k nodes, linear in log K between the grid points that bracket k (nn sorted ascending, unique)."""
    if len(nn) < 2 or k < nn[0] or k > nn[-1]:
        return np.nan
    return float(np.interp(np.log(k), np.log(nn), val))


def grid_points(C, kinds=("grid",)):
    e = C[C.kind.isin(kinds) & (C.n_nodes > 0) & np.isfinite(C.absolute_threshold) & (C.absolute_threshold >= 0)]
    return e.sort_values("n_nodes")


def _interp_w(nu, k):
    """indices / weights of linear interpolation in log K on the ascending unique grid nu (None if k is outside)."""
    if len(nu) < 2 or k < nu[0] or k > nu[-1]:
        return None
    j = int(np.searchsorted(nu, k, side="right") - 1)
    j = min(j, len(nu) - 2)
    x0, x1 = np.log(nu[j]), np.log(nu[j + 1])
    w = 0.0 if x1 == x0 else (np.log(k) - x0) / (x1 - x0)
    return j, w


def _first_k(nvals, vals, thr, above=True):
    """vals [rows, B] sorted by nvals (ascending): smallest n from which every larger circuit passes; nan if none."""
    ok = (vals >= thr) if above else (vals <= thr)
    ok = np.flip(np.cumprod(np.flip(ok, 0), 0), 0).astype(bool)
    first = np.argmax(ok, 0)
    res = nvals[first].astype(float)
    res[~ok.any(0)] = np.nan
    return res


def curve_stats(run, idx=None):
    """F / C statistics of one run; idx [B, n] = resampled pair indices (bootstrap) or None. Returns {key: array [B]}."""
    fm, fe, fc, fcc = run["fm"], run["fe"], run["fc"], run["fcc"]
    if idx is None:
        idx = np.arange(len(fm))[None, :]
    fmB, feB = fm[idx].mean(-1), fe[idx].mean(-1)                         # [B]
    fcB, fccB = fc[:, idx].mean(-1), fcc[:, idx].mean(-1)                 # [n_thr, B]
    den = fmB - feB
    F = (fcB - feB) / den
    Cc = (fccB - feB) / den
    C = run["curve"]
    out = {}
    g = grid_points(C)
    gi, gn = g.idx.values, g.n_nodes.values.astype(float)
    nu = np.unique(gn)
    Fu = np.stack([F[gi[gn == x]].mean(0) for x in nu])
    Cu = np.stack([Cc[gi[gn == x]].mean(0) for x in nu])
    B = F.shape[1]
    for k in KS:
        jw = _interp_w(nu, k)
        if jw is None:
            out[f"F@{k}"] = out[f"C@{k}"] = np.full(B, np.nan)
        else:
            j, w = jw
            out[f"F@{k}"] = (1 - w) * Fu[j] + w * Fu[j + 1]
            out[f"C@{k}"] = (1 - w) * Cu[j] + w * Cu[j + 1]
    out["K(F>=0.8)"] = _first_k(gn, F[gi], 0.8)
    out["K(C<=0.1)"] = _first_k(gn, Cc[gi], 0.1, above=False)
    gf = grid_points(C, ("grid", "exact"))
    fi, fn = gf.idx.values, gf.n_nodes.values.astype(float)
    out["K(F>=0.8) fine"] = _first_k(fn, F[fi], 0.8)
    out["K(C<=0.1) fine"] = _first_k(fn, Cc[fi], 0.1, above=False)
    ex = C[C.kind == "exact"]
    exi = {int(k): i for k, i in zip(ex.exact_K, ex.idx)}
    for k in KS:
        out[f"xF@{k}"] = F[exi[k]] if k in exi else np.full(B, np.nan)
        out[f"xC@{k}"] = Cc[exi[k]] if k in exi else np.full(B, np.nan)
    lk = np.log(np.array(KS, dtype=float))
    w = np.zeros(len(KS))
    w[:-1] += np.diff(lk) / 2
    w[1:] += np.diff(lk) / 2
    w /= w.sum()
    fx = np.stack([out[f"xF@{k}"] for k in KS])
    cx = np.stack([out[f"xC@{k}"] for k in KS])
    out["A_F"] = np.sum(w[:, None] * np.clip(fx, 0, 1), 0)
    out["A_N"] = np.sum(w[:, None] * np.clip(1 - cx, 0, 1), 0)
    out["G"] = out["A_F"] + out["A_N"] - 1
    return out


STAT_KEYS = [f"F@{k}" for k in KS] + [f"C@{k}" for k in KS] + [f"xF@{k}" for k in KS] + [f"xC@{k}" for k in KS] + \
    ["K(F>=0.8)", "K(C<=0.1)", "K(F>=0.8) fine", "K(C<=0.1) fine", "A_F", "A_N", "G"]


def node_stats(run_dir):
    f = run_dir / "nodes_export.pt"
    if not f.exists():
        return None, None
    z = load(f)
    x = nodes_arr({k: v.numpy() for k, v in z["nodes"].items()})
    L, T, I = x.shape
    top = np.argsort(-np.abs(x.ravel()), kind="stable")[:200]
    l, t, _ = np.unravel_index(top, x.shape)
    ch = z.get("changed_positions")
    chpos = sorted({p for c in ch for p in c}) if ch else []
    s = dict(top200_L0_2=float(np.mean(l <= 2)), top200_changed_token=float(np.mean(np.isin(t, chpos))) if chpos else np.nan,
             top200_final_token=float(np.mean(t == T - 1)), top200_L0_2_changed=float(np.mean((l <= 2) & np.isin(t, chpos))) if chpos else np.nan,
             changed_positions=",".join(map(str, chpos)), T=T)
    tl = np.unravel_index(np.argmax(np.abs(x)), x.shape)
    s["top1"] = f"L{tl[0]} p{tl[1]} n{tl[2]}"
    ls = x.sum((1, 2))                                   # summed mean score per layer (logit-difference units, their sign)
    s.update(sum_L0=float(ls[0]), sum_L1_2=float(ls[1:3].sum()), sum_mid=float(ls[3:L - 3].sum()), sum_last3=float(ls[L - 3:].sum()),
             sum_total=float(ls.sum()))
    return s, x


def cmd_main():
    rng = np.random.default_rng(0)
    rows, boots, nodes_rows, pair_rows = [], {}, [], []
    for m in MODELS:
        for t in TASKS:
            runs = {v: run_files(m, v, t) for v in VARIANTS}
            runs = {v: r for v, r in runs.items() if r is not None}
            if not runs:
                continue
            n = len(next(iter(runs.values()))["fm"])
            idx = rng.integers(0, n, size=(NB, n))
            arrs = {}
            for v, r in runs.items():
                assert len(r["fm"]) == n
                st = curve_stats(r)
                rows.append(dict(model=m, task=t, variant=v, fm=float(r["fm"].mean()), fempty=float(r["fe"].mean()),
                                 **{k: float(st[k][0]) for k in STAT_KEYS}))
                sb = curve_stats(r, idx)
                arrs[v] = np.stack([sb[k] for k in STAT_KEYS], 1)                       # [NB, n_keys]
            boots[(m, t)] = arrs
            xs = {}
            for v in runs:
                s, x = node_stats(OUT / "theirs" / m / v / t)
                if s:
                    nodes_rows.append(dict(model=m, task=t, variant=v, **s))
                    xs[v] = x
            for a_, b_ in (("relp_fixed", "relp_cf"), ("relp_released", "relp_cf"), ("relp_fixed", "relp_nohalf"), ("relp_fixed", "ig_fixed"),
                           ("relp_cf", "ig_fixed"), ("relp_released", "relp_fixed")):
                if a_ in xs and b_ in xs:
                    pair_rows.append(dict(model=m, task=t, **agree(xs[a_], xs[b_], f"{a_} vs {b_}")))
    R = pd.DataFrame(rows)
    N = pd.DataFrame(nodes_rows)
    PR = pd.DataFrame(pair_rows)
    # task means with bootstrap CIs (tasks resampled independently; same draws for every variant of a model)
    mean_rows, diff_rows = [], []
    for m in MODELS:
        tasks = [t for t in TASKS if (m, t) in boots]
        if not tasks:
            continue
        vs = [v for v in VARIANTS if all(v in boots[(m, t)] for t in tasks)]
        for v in vs:
            B = np.nanmean(np.stack([boots[(m, t)][v] for t in tasks]), axis=0)          # [NB, n_keys]
            pt = R[(R.model == m) & (R.variant == v)][STAT_KEYS].mean()
            r = dict(model=m, variant=v, tasks=len(tasks))
            for j, k in enumerate(STAT_KEYS):
                r[k] = float(pt[k])
                lo, hi = np.nanpercentile(B[:, j], [2.5, 97.5]) if np.isfinite(B[:, j]).any() else (np.nan, np.nan)
                r[k + " lo"], r[k + " hi"] = float(lo), float(hi)
            mean_rows.append(r)
        for a_, b_ in (("relp_cf", "relp_fixed"), ("relp_cf", "relp_released"), ("relp_cf", "ig_fixed"), ("relp_cf", "relp_nohalf"),
                       ("relp_nohalf", "relp_fixed"), ("ig_fixed", "relp_fixed"), ("relp_cf_noL02", "relp_fixed"), ("relp_cf_noL02", "relp_cf")):
            if a_ in vs and b_ in vs:
                Ba = np.nanmean(np.stack([boots[(m, t)][a_] for t in tasks]), axis=0)
                Bb = np.nanmean(np.stack([boots[(m, t)][b_] for t in tasks]), axis=0)
                pa = R[(R.model == m) & (R.variant == a_)][STAT_KEYS].mean()
                pb = R[(R.model == m) & (R.variant == b_)][STAT_KEYS].mean()
                r = dict(model=m, comparison=f"{a_} - {b_}")
                for j, k in enumerate(STAT_KEYS):
                    if k.startswith("K("):
                        continue
                    d = Ba[:, j] - Bb[:, j]
                    r[k] = float(pa[k] - pb[k])
                    r[k + " lo"], r[k + " hi"] = (float(x) for x in np.nanpercentile(d, [2.5, 97.5]))
                diff_rows.append(r)
                # per task
                for t in tasks:
                    d = boots[(m, t)][a_] - boots[(m, t)][b_]
                    rt = dict(model=m, comparison=f"{a_} - {b_}", task=t)
                    for k in ("xF@50", "xF@100", "xF@200", "xC@50", "xC@100", "xC@200", "A_F", "A_N", "G"):
                        j = STAT_KEYS.index(k)
                        ra = R[(R.model == m) & (R.task == t) & (R.variant == a_)][k].values[0]
                        rb = R[(R.model == m) & (R.task == t) & (R.variant == b_)][k].values[0]
                        rt[k] = float(ra - rb)
                        rt[k + " ci"] = "[%.2f, %.2f]" % tuple(np.nanpercentile(d[:, j], [2.5, 97.5]))
                    diff_rows.append(rt)
    M = pd.DataFrame(mean_rows)
    D = pd.DataFrame(diff_rows)
    write_tables(R, M, D, N, PR)
    figure(R)


def fmt_ci(r, k, nd=2):
    if not np.isfinite(r.get(k, np.nan)):
        return "-"
    return f"{r[k]:.{nd}f} [{r[k + ' lo']:.{nd}f}, {r[k + ' hi']:.{nd}f}]"


def write_tables(R, M, D, N, PR):
    lines = ["# Phase 11 X1: RelP-cf vs RelP in the authors' pipeline on Arora et al.'s models (p11-arora)", "",
             "Generated by scripts/relp_p11_arora_analyze.py. Their train.py / eval.py (TransluceAI/circuits @ 2d215d4, locked env: torch 2.9.0,",
             "transformers 4.57.3, nnsight 0.3.7), their pair selection (seed 12, 300 train / 40 test), their mean ablation, neurons = MLP",
             "activations (down_proj inputs). F = faithfulness, C = completeness (lower = better). F@K / C@K: linear in log K between the",
             "thresholds of THEIR grid (Phase 10 table 4.2); xF / xC: exact K (extra thresholds). K(F>=0.8): first size on their grid from which",
             "F stays >= 0.8. A_F, A_N, G: capped log-K areas on K = 10 ... 500 (exact K). Intervals: bootstrap over the 40 test pairs (95 %).",
             "Variants: " + "; ".join(f"{k} = {v}" for k, v in VNAME.items()) + ".",
             "Gemma-2: RelP variants = our port of the authors' rules (their replacement model does not run on Gemma-2); relp_released n/a.", ""]
    if len(M):
        lines += ["## Headline: mean of the 4 SVA tasks at exactly K neurons (95 % bootstrap intervals)", ""]
        H = []
        for _, r in M.iterrows():
            kf = R[(R.model == r.model) & (R.variant == r.variant)].set_index("task")["K(F>=0.8)"].reindex(TASKS)
            kc = R[(R.model == r.model) & (R.variant == r.variant)].set_index("task")["K(C<=0.1)"].reindex(TASKS)
            kff = R[(R.model == r.model) & (R.variant == r.variant)].set_index("task")["K(F>=0.8) fine"].reindex(TASKS)
            H.append({"model": MNAME[r.model], "variant": r.variant, "F@50": fmt_ci(r, "xF@50"), "F@100": fmt_ci(r, "xF@100"),
                      "F@200": fmt_ci(r, "xF@200"), "C@50": fmt_ci(r, "xC@50"), "C@100": fmt_ci(r, "xC@100"), "C@200": fmt_ci(r, "xC@200"),
                      "K(F>=0.8) per task (their grid)": " / ".join("-" if not np.isfinite(x) else str(int(x)) for x in kf),
                      "K(F>=0.8) per task (fine)": " / ".join("-" if not np.isfinite(x) else str(int(x)) for x in kff),
                      "K(C<=0.1) per task (their grid)": " / ".join("-" if not np.isfinite(x) else str(int(x)) for x in kc),
                      "A_F": fmt_ci(r, "A_F"), "A_N": fmt_ci(r, "A_N"), "G": fmt_ci(r, "G")})
        lines += [md(pd.DataFrame(H).set_index(["model", "variant"])), "",
                  "K per task: simple / nounpp / rc / within_rc. Fine = their grid plus the exact-K points (5 ... 2000).", ""]
        lines += ["## Mean of the 4 tasks, all K (their-grid interpolation and exact K)", "",
                  md(M.set_index(["model", "variant"])[[f"F@{k}" for k in KS] + [f"C@{k}" for k in KS] +
                                                      [f"xF@{k}" for k in KS] + [f"xC@{k}" for k in KS]].round(3)), ""]
    if len(D):
        Dm = D[D.task.isna()] if "task" in D else D
        Dt = D[D.task.notna()] if "task" in D else pd.DataFrame()
        lines += ["## Differences at exactly K (task mean; 95 % bootstrap interval; for C lower is better, so a negative C difference favours the first)", ""]
        X = []
        for _, r in Dm.iterrows():
            X.append({"model": MNAME[r.model], "comparison": r.comparison,
                      **{k.replace("x", ""): fmt_ci(r, k) for k in ("xF@20", "xF@50", "xF@100", "xF@200", "xF@500", "xC@20", "xC@50", "xC@100",
                                                                     "xC@200", "A_F", "A_N", "G")}})
        lines += [md(pd.DataFrame(X).set_index(["model", "comparison"])), ""]
        if len(Dt):
            lines += ["## Differences per task", "", md(Dt.drop(columns=[c for c in Dt.columns if Dt[c].isna().all()]).set_index(
                ["model", "comparison", "task"]).round(3)), ""]
    lines += ["## Per run (task level)", "", md(R.set_index(["model", "variant", "task"])[["fm", "fempty"] + STAT_KEYS].round(3)), ""]
    if len(N):
        lines += ["## Top-200 neurons by |score|: where they are", "",
                  md(N.set_index(["model", "variant", "task"]).round(3)), ""]
        g = N.groupby(["model", "variant"])[["top200_L0_2", "top200_changed_token", "top200_L0_2_changed", "top200_final_token"]].mean()
        lines += ["### Mean of the 4 tasks", "", md(g.round(3)), ""]
        g2 = N.groupby(["model", "variant"])[["sum_L0", "sum_L1_2", "sum_mid", "sum_last3", "sum_total"]].mean()
        lines += ["### Summed scores per layer group (mean over the 300 train pairs, summed over positions and neurons; mean of the 4 tasks)", "",
                  "For IG fixed (interpolation of each layer's own activation) the layer sum approximates the exact effect of patching that",
                  "whole layer's MLP activations (Riemann error of 10 left points); the RelP variants are one-point rules.", "",
                  md(g2.round(2)), ""]
    if len(PR):
        lines += ["## Node-score agreement between variants (same train pairs)", "", md(PR.set_index(["model", "comparison", "task"]).round(3)), ""]
    (ROOT / "results/tables/relp_moe_p11_arora.md").write_text("\n".join(lines) + "\n")
    js = dict(runs=R.to_dict("records"), means=M.to_dict("records"), diffs=D.to_dict("records"), nodes=N.to_dict("records"),
              agreement=PR.to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(js, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("\n".join(lines[:60]))


def figure(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in MODELS if m in set(R.model)]
    if not ms:
        return
    col = {"relp_released": "#9e9e9e", "relp_fixed": "#1f77b4", "relp_cf": "#d62728", "relp_nohalf": "#ff7f0e", "ig_fixed": "#2ca02c",
           "ig_released": "#8c564b", "relp_cf_noL02": "#e377c2"}
    fig, ax = plt.subplots(2, len(ms), figsize=(4.2 * len(ms), 7), squeeze=False)
    for j, m in enumerate(ms):
        for v in VARIANTS:
            s = R[(R.model == m) & (R.variant == v)]
            if s.empty:
                continue
            f = [s[f"xF@{k}"].mean() for k in KS]
            c = [s[f"xC@{k}"].mean() for k in KS]
            ax[0, j].plot(KS, f, "-o", ms=3, color=col[v], label=v)
            ax[1, j].plot(KS, c, "-o", ms=3, color=col[v], label=v)
        for i, (yl, h) in enumerate((("faithfulness (mean of 4 tasks)", 0.8), ("completeness (lower = better)", 0.1))):
            ax[i, j].set_xscale("log")
            ax[i, j].axhline(h, color="k", lw=0.6, ls=":")
            ax[i, j].set_xlabel("K neurons")
            ax[i, j].set_ylabel(yl)
            ax[i, j].grid(alpha=0.3)
        ax[0, j].set_title(MNAME[m])
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Authors' pipeline (their pairs, tests, mean ablation): RelP variants vs RelP-cf vs IG over activations")
    fig.tight_layout()
    fig.savefig(ROOT / "results/figures/relp_moe_p11_arora_curves.png", dpi=130)


# ------------------------------------------------------------------------------------------------------------------------------
# diagnosis (coordinator request): composition of the top-K sets and the same sets under several tests / orderings
# ------------------------------------------------------------------------------------------------------------------------------
def composition():
    rows = []
    for m in MODELS:
        for t in TASKS:
            for v in VARIANTS:
                f = OUT / "theirs" / m / v / t / "nodes_export.pt"
                if not f.exists():
                    continue
                z = load(f)
                x = nodes_arr({k: vv.numpy() for k, vv in z["nodes"].items()})
                L, T, I = x.shape
                ch = sorted({p for c in z.get("changed_positions", []) for p in c})
                for order in ("abs", "signed"):
                    key = np.abs(x.ravel()) if order == "abs" else x.ravel()
                    top = np.argsort(-key, kind="stable")
                    for k in (50, 100, 200):
                        l, pos, _ = np.unravel_index(top[:k], x.shape)
                        rows.append(dict(model=m, variant=v, task=t, order=order, K=k, L0_2=float(np.mean(l <= 2)),
                                         changed_token=float(np.mean(np.isin(pos, ch))),
                                         L0_2_changed=float(np.mean((l <= 2) & np.isin(pos, ch))),
                                         final_last4=int(np.sum((pos == T - 1) & (l >= L - 4))),
                                         final_late_half=int(np.sum((pos == T - 1) & (l >= L // 2))),
                                         negative=int(np.sum(x.ravel()[top[:k]] < 0))))
    return pd.DataFrame(rows)


def cmd_tests():
    C = composition()
    rows = []
    for m in MODELS:
        for t in TASKS:
            f = OUT / "tests" / m / t / "tests.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            for v, rv in d["runs"].items():
                for key, r in rv.items():
                    if not isinstance(r, dict):
                        continue
                    order, k = key.split("_")
                    rows.append(dict(model=m, task=t, variant=v, order=order, K=int(k), **r))
    T = pd.DataFrame(rows)
    lines = ["# Phase 11 X1 diagnosis: composition of the top-K sets and the same sets under five tests (p11-arora)", "",
             "Generated by scripts/relp_p11_arora_analyze.py tests (data: scripts/relp_p11_arora_tests.py, the authors' run_with_ablations).",
             "Order 'abs' = their selection (|mean score| > threshold = top K by |score|), 'signed' = top K by signed score (helpful first; variant).",
             "F_mean / C_mean = their faithfulness / completeness (mean of the batch's patch activations); keep_cf = keep with each pair's own",
             "patch-run values as reference (twin); disrupt = share of m(clean) - m(patch) lost when the set takes the patch-run values (rest",
             "recomputed); rescue = share restored when the set takes the clean-run values in the patch run (rest recomputed). Means over the",
             "40 test pairs; mean of the tasks.", ""]
    if len(T):
        g = T.groupby(["model", "variant", "order", "K"])[["F_mean", "C_mean", "keep_cf", "disrupt", "rescue", "n_negative"]].mean().reset_index()
        for m in [x for x in MODELS if x in set(g.model)]:
            lines += [f"## {MNAME[m]}", "", md(g[g.model == m].drop(columns="model").set_index(["variant", "order", "K"]).round(3)), ""]
        # consistency: F_mean (abs) vs the formal exact-K faithfulness
        js = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {"runs": []}
        R = pd.DataFrame(js["runs"])
        chk = []
        for _, r in T[T.order == "abs"].iterrows():
            q = R[(R.model == r.model) & (R.task == r.task) & (R.variant == r.variant)] if len(R) else R
            if len(q) and f"xF@{r.K}" in q:
                chk.append(abs(float(q[f"xF@{r.K}"].values[0]) - r.F_mean))
        if chk:
            lines += [f"Consistency: |F_mean (this script, order abs) - formal exact-K faithfulness| max {max(chk):.4f} over {len(chk)} cells.", ""]
    if len(C):
        g = C.groupby(["model", "variant", "order", "K"])[["L0_2", "changed_token", "L0_2_changed", "final_last4", "final_late_half", "negative"]].mean()
        lines += ["## Composition of the top-K sets (mean of the tasks; shares, and counts of final-position neurons in the last 4 layers /",
                  "the late half, and of negative-score neurons)", "", md(g.round(3)), ""]
    (ROOT / "results/tables/relp_moe_p11_arora_diag.md").write_text("\n".join(lines) + "\n")
    (OUT / "diag_summary.json").write_text(json.dumps(dict(tests=T.to_dict("records"), composition=C.to_dict("records")), indent=1))
    print("\n".join(lines[:80]))


def cmd_headline(model):
    """One line for logs/PROGRESS.md from summary.json (task means)."""
    js = json.loads((OUT / "summary.json").read_text())
    M = {r["variant"]: r for r in js["means"] if r["model"] == model}
    R = pd.DataFrame(js["runs"])
    vs = [v for v in ("relp_cf", "relp_fixed", "relp_released", "relp_nohalf", "ig_fixed") if v in M]
    f = lambda k: "/".join(f"{M[v]['x' + k]:.2f}" for v in vs)  # noqa: E731
    kf = lambda v: "/".join("-" if not np.isfinite(x) else str(int(x)) for x in  # noqa: E731
                            R[(R.model == model) & (R.variant == v)].set_index("task")["K(F>=0.8) fine"].reindex(TASKS))
    D = {r["comparison"]: r for r in js["diffs"] if r["model"] == model and not isinstance(r.get("task"), str)}
    d = D.get("relp_cf - relp_fixed")
    dtxt = (f"; RelP-cf - RelP fixed: F@100 {d['xF@100']:+.2f} [{d['xF@100 lo']:+.2f}, {d['xF@100 hi']:+.2f}], F@200 {d['xF@200']:+.2f} "
            f"[{d['xF@200 lo']:+.2f}, {d['xF@200 hi']:+.2f}], C@100 {d['xC@100']:+.2f} [{d['xC@100 lo']:+.2f}, {d['xC@100 hi']:+.2f}]") if d else ""
    print(f"mean of 4 SVA tasks at exact K, {'/'.join(vs)}: F@50 {f('F@50')}, F@100 {f('F@100')}, F@200 {f('F@200')}, C@50 {f('C@50')}, "
          f"C@100 {f('C@100')}, C@200 {f('C@200')}; K(F>=0.8) (fine grid) per task cf {kf('relp_cf')} vs fixed {kf('relp_fixed')}{dtxt} "
          f"(results/tables/relp_moe_p11_arora.md)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "headline":
        cmd_headline(sys.argv[2])
    else:
        {"verify": cmd_verify, "main": cmd_main, "tests": cmd_tests}[cmd]()
