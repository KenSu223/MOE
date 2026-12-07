#!/usr/bin/env python3
"""Phase 10 X5 (p10-llama), part 2 analysis (CPU, .venv-analysis): the RelP authors' code on Llama-3.1-8B.

(i)  their pipeline on their pairs (results/relp_xcheck/llama31_8b/theirs/<variant>/<task>/): faithfulness / completeness curves from their
     eval.py (thresholds 0 + logspace(-6, 0, 30); n_nodes per threshold), interpolated per task at K = 10 ... 1000 neurons (linear in log K);
     the task-mean curve; the smallest K reaching faithfulness >= 0.8 / >= 0.9 and completeness <= 0.2 / <= 0.1; node-score agreement
     between variants (released vs fixed RelP; IG fixed / released vs RelP fixed) on the same pairs.
(ii) their code on our pairs (results/relp_xcheck/llama31_8b/<task>/): node scores vs our protocol RelP (endpoint A) and their eval on our
     40 test pairs next to our keep / remove (relp_xcheck_compare.node_rows / fc_rows, imported unchanged).
Writes results/tables/relp_moe_p10_llama_xcheck.md and results/relp_xcheck/llama31_8b/p10_xcheck.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from relp_moe_p9_auc import md  # noqa: E402

M = "llama31_8b"
OUT = ROOT / f"results/relp_xcheck/{M}"
TASKS = ("simple", "nounpp", "rc", "within_rc")
VARIANTS = ("relp_fixed", "relp_released", "ig_fixed", "ig_released", "relp_ig_fixed", "relp_ig_released")
VNAME = {"relp_fixed": "RelP, causal mask restored", "relp_released": "RelP as released (no causal mask)",
         "ig_fixed": "IG over activations, interpolation applied", "ig_released": "IG over activations as released (= plain gradient)",
         "relp_ig_fixed": "RelP + IG, both fixes", "relp_ig_released": "RelP + IG as released"}
KS = (10, 50, 100, 200, 500, 1000)


def their_curve(v, t):
    fs = sorted((OUT / "theirs" / v / t).glob("*/faithfulness_and_completeness/*.json"))
    if not fs:
        return None
    d = pd.DataFrame(json.loads(fs[-1].read_text()))
    d["idx"] = np.arange(len(d))
    return d


def interp(d, k, col):
    """value of col at K = k nodes, linear in log K between the two thresholds that bracket k (finite thresholds only)."""
    e = d[(d.n_nodes > 0) & np.isfinite(d.absolute_threshold) & (d.absolute_threshold >= 0)].sort_values("n_nodes")
    e = e.groupby("n_nodes")[col].mean().reset_index()
    if len(e) < 2 or k < e.n_nodes.min() or k > e.n_nodes.max():
        return np.nan
    return float(np.interp(np.log(k), np.log(e.n_nodes.values), e[col].values))


def first_k(d, col, thr, above=True):
    """smallest n_nodes (on the threshold grid) whose value passes thr and stays passing for every larger circuit."""
    e = d[(d.n_nodes > 0) & np.isfinite(d.absolute_threshold) & (d.absolute_threshold >= 0)].sort_values("n_nodes")
    ok = (e[col] >= thr) if above else (e[col] <= thr)
    ok = ok.values[::-1].cumprod()[::-1].astype(bool)                # passing from here to the largest circuit
    return int(e.n_nodes.values[ok][0]) if ok.any() else np.nan


def part_i():
    rows, curves, needs = [], [], []
    for v in VARIANTS:
        for t in TASKS:
            d = their_curve(v, t)
            if d is None:
                continue
            fm, fe = float(d.fm.iloc[0]), float(d.fempty.iloc[0])
            r = dict(variant=v, task=t, fm=fm, fempty=fe)
            for k in KS:
                r[f"F@{k}"] = interp(d, k, "faithfulness")
                r[f"C@{k}"] = interp(d, k, "completeness")
            rows.append(r)
            needs.append(dict(variant=v, task=t, **{f"K(F>={x})": first_k(d, "faithfulness", x) for x in (0.5, 0.8, 0.9)},
                              **{f"K(C<={x})": first_k(d, "completeness", x, above=False) for x in (0.2, 0.1)}))
            d2 = d.assign(variant=v, task=t)
            curves.append(d2)
    R = pd.DataFrame(rows)
    N = pd.DataFrame(needs)
    C = pd.concat(curves) if curves else pd.DataFrame()
    mean = None
    if len(C):
        fin = C[np.isfinite(C.absolute_threshold) & (C.absolute_threshold >= 0)]
        g = fin.groupby(["variant", "idx"])
        mean = g.agg(threshold=("absolute_threshold", "first"), n_nodes=("n_nodes", "mean"), faithfulness=("faithfulness", "mean"),
                     completeness=("completeness", "mean"), tasks=("task", "nunique")).reset_index()
        mean = mean[mean.tasks == len(TASKS)]
    return R, N, C, mean


def nodes_of(v, t):
    f = OUT / "theirs" / v / t / "nodes_export.pt"
    if not f.exists():
        return None, None
    z = torch.load(f, map_location="cpu", weights_only=False)
    L = len(z["nodes"])
    return np.stack([z["nodes"][f"mlp_{l}"].double().numpy() for l in range(L)]), z["examples"]


def topk(x, k):
    return set(np.argsort(-np.abs(x.ravel()), kind="stable")[:k].tolist())


def agreement():
    out = []
    for t in TASKS:
        ref, ex = nodes_of("relp_fixed", t)
        if ref is None:
            continue
        L, T, I = ref.shape
        for v in VARIANTS[1:]:
            y, _ = nodes_of(v, t)
            if y is None:
                continue
            x, yy = ref.ravel(), y.ravel()
            r = dict(task=t, versus=v, pearson=float(np.corrcoef(x, yy)[0, 1]), slope=float(np.polyfit(x, yy, 1)[0]))
            for k in (10, 100, 1000):
                r[f"top{k}_overlap"] = len(topk(ref, k) & topk(y, k)) / k
            r["top1_same"] = topk(ref, 1) == topk(y, 1)
            ty = np.unravel_index(np.argmax(np.abs(y)), y.shape)
            r["their_top1"] = f"L{ty[0]} p{ty[1]} n{ty[2]}"
            top200 = np.argsort(-np.abs(yy))[:200]
            r["top200_in_L0-2"] = float(np.mean(np.unravel_index(top200, y.shape)[0] <= 2))
            out.append(r)
        tr = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
        top200 = np.argsort(-np.abs(ref.ravel()))[:200]
        out.append(dict(task=t, versus="relp_fixed (itself)", pearson=1.0, their_top1=f"L{tr[0]} p{tr[1]} n{tr[2]}",
                        **{"top200_in_L0-2": float(np.mean(np.unravel_index(top200, ref.shape)[0] <= 2))}))
    return pd.DataFrame(out)


def overlap_with_ours():
    out = []
    for t in TASKS:
        _, ex = nodes_of("relp_fixed", t)
        if ex is None:
            continue
        ours = [json.loads(x) for x in open(ROOT / f"data/relp_sva/{M}_paper_v1/{t}/discovery.jsonl")]
        key = lambda e: (e["clean_prefix"], e["patch_prefix"])  # noqa: E731
        a, b = {key(e) for e in ex}, {key(e) for e in ours}
        out.append(dict(task=t, their_train=len(ex), our_discovery=len(ours), shared_pairs=len(a & b)))
    return pd.DataFrame(out)


def main():
    R, N, C, mean = part_i()
    A = agreement()
    O = overlap_with_ours()
    import relp_xcheck_compare as X
    B1 = X.node_rows(M)
    B2 = X.fc_rows(M)
    lines = ["# Phase 10 X5: the RelP authors' code on Llama-3.1-8B (their model)", "",
             "Generated by scripts/relp_p10_llama_xcheck_analyze.py. Code: github.com/TransluceAI/circuits @ 2d215d4 (read-only clone), their",
             "environment (torch 2.9.0, transformers 4.57.3, nnsight 0.3.7), driver scripts/relp_p10_llama_xcheck.py. Model: meta-llama/Llama-3.1-8B",
             "(served from NousResearch/Meta-Llama-3.1-8B@1f47e50, byte-identical). Variants: " +
             "; ".join(f"{k} = {v}" for k, v in VNAME.items()) + ".", "",
             "## (i) Their pipeline on their pairs (train.py 300 pairs, eval.py 40 test pairs per task; their thresholds)", "",
             "### Faithfulness F and completeness C at K neurons (per task, linear in log K between thresholds)", "",
             md(R.set_index(["variant", "task"]).round(3)) if len(R) else "(not run)", "",
             "### Mean of the 4 tasks at K neurons", "",
             md(R.groupby("variant")[[c for c in R.columns if c.startswith(("F@", "C@"))]].mean().reindex(
                 [v for v in VARIANTS if v in set(R.variant)]).round(3)) if len(R) else "(not run)", "",
             "### Smallest circuit (neurons) from which F stays >= x / C stays <= x (their threshold grid)", "",
             md(N.set_index(["variant", "task"])) if len(N) else "(not run)", "",
             "### Task-mean curve on their threshold grid (as averaged over tasks per threshold)", "",
             md(mean.set_index(["variant", "idx"]).round(4)) if mean is not None and len(mean) else "(not run)", "",
             "### Node scores on the same pairs: each variant vs RelP with the causal mask restored", "",
             md(A.set_index(["task", "versus"]).round(3)) if len(A) else "(not run)", "",
             "### Their selected train pairs vs our discovery pairs", "", md(O.set_index("task")) if len(O) else "(not run)", "",
             "## (ii) Their code on our pairs (300 discovery rows, 40 test rows of data/relp_sva/llama31_8b_paper_v1)", "",
             "### Node scores: their NAP vs our protocol RelP (score_zero aggregate, endpoint A, same rows)", "",
             md(B1.set_index(["their_method", "task"]).round(4)) if len(B1) else "(not run)", "",
             "### Faithfulness / completeness on our 40 test pairs at the same K: their eval (patch-batch mean) vs our protocol (calibration clean mean / zero)", "",
             md(B2.set_index(["their_method", "task", "K"]).round(3)) if len(B2) else "(not run)", ""]
    if len(B2):
        mb = B2.groupby(["their_method", "K"])[["their_faithfulness", "ours_keep_mean", "their_completeness", "ours_remove_mean"]].mean()
        lines += ["### Mean of the 4 tasks", "", md(mb.round(3)), ""]
    (ROOT / "results/tables/relp_moe_p10_llama_xcheck.md").write_text("\n".join(lines) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    js = dict(theirs=R.to_dict("records"), needs=N.to_dict("records"),
              mean_curve=mean.to_dict("records") if mean is not None else [], agreement=A.to_dict("records"),
              overlap=O.to_dict("records"), ours_nodes=B1.to_dict("records"), ours_fc=B2.to_dict("records"))
    (OUT / "p10_xcheck.json").write_text(json.dumps(js, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
