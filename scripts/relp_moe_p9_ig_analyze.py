"""Phase 9 step 2 analysis (CPU): every attribution method vs exact patching on SVA, per model x task.

Methods (discovery pair means, an expert absent at both endpoints counts 0):
  relp, grad, relp_nohalf      single point, endpoint B (p8_rules/scores_B.npz)
  path_relp, path_relp_rw      8-step path with RelP rules (p9_path8 or p8_path, path-integral form)
  ig_inputs                    8-step path, true gradient incl. routing weights (= IG over the inputs, path-integral form)
  ig_inputs_std                the same, standard EAP-IG-inputs form (scores_path_std.npz)
  path_grad                    8-step path, plain gradient with frozen routing (the missing cell of Phase 8)
  ig16, ig32                   IG over the inputs with 16 / 32 steps (simple, nounpp)
  ig_act, igact_relp           IG over each layer's own MoE output (Marks et al.), first n pairs only (p9_igact)
Metrics vs the exact denoise means of the same pairs: Pearson over all units and over last-8-layer units, top-K overlap (K by
|value|), and recovery = sum of the scores of all experts / sum of the exact WHOLE-MoE-output patch effects (one per layer and
position) at the early subject site (layers 0-2, changed positions) and at the final position in the last 8 layers (single expert
effects are not additive at the early site, so their sum is not the reference; Phase 8 used the same denominator). Methods with a pair subset (ig_act) are compared on that subset, and so are all
other methods in the "subset" rows (fair comparison).
Outputs: results/tables/relp_moe_p9_ig.md, results/relp_p9/analysis/ig_metrics.parquet."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p8_data as D  # noqa: E402
from relp_moe_p9_auc import md  # noqa: E402

TASKS = ("simple", "nounpp", "rc", "within_rc")
MODELS = ("qwen3", "mixtral", "olmoe", "mixtral22", "olmoe_fp32", "qwen3_4b", "mistral7b")
KEY = ["layer", "pos", "expert"]


def sources(d):
    path = d / "p9_path8" if (d / "p9_path8/scores_path.npz").exists() else d / "p8_path"
    return [(d / "p8_rules/scores_B.npz", {"relp": "relp", "grad": "grad", "relp_nohalf": "relp_nohalf"}),
            (path / "scores_path.npz", {"relp": "path_relp", "relp_rw": "path_relp_rw", "grad_rw": "ig_inputs", "grad": "path_grad"}),
            (path / "scores_path_std.npz", {"grad_rw": "ig_inputs_std"}),
            (d / "p9_path16/scores_path.npz", {"grad_rw": "ig16"}),
            (d / "p9_path32/scores_path.npz", {"grad_rw": "ig32"}),
            (d / "p9_igact/scores_igact.npz", {"grad_rw": "ig_act", "relp": "igact_relp"}),
            (d / "p9_igact5/scores_igact.npz", {"grad_rw": "ig_act5"})]


def unit_means(sp, col, rows):
    s = sp[sp.row < rows].groupby(KEY)[col].sum() / rows
    return s


def metrics(model, task):
    d = D.task_dir(model, task)
    if not (d / "patch_full").exists():
        return []
    man = {"olmoe_fp32": "olmoe"}.get(model, model)
    disc = [json.loads(x) for x in open(ROOT / f"data/relp_sva/{man}_paper_v1/{task}/discovery.jsonl")]
    n = len(disc)
    T = len(disc[0]["input_ids"])
    subj = sorted(set(disc[0]["changed_positions"]))
    pr = D.patch_rows(d, "discovery", "denoise", "expert", ["row", "layer", "pos", "expert", "effect"])
    pp = D.patch_rows(d, "discovery", "denoise", "position", ["row", "layer", "pos", "effect"])   # whole MoE output per position
    L = int(pr.layer.max()) + 1
    meth = {}
    nrows = {}
    for f, cols in sources(d):
        if not f.exists():
            continue
        sp = D.load_sparse(f)
        nr = int(sp.row.max()) + 1
        for c, name in cols.items():
            if c in sp.columns:
                meth[name] = sp[["row"] + KEY + [c]].rename(columns={c: "v"})
                nrows[name] = min(nr, n)
    out = []
    for scope, rows in (("all", n), ("subset", min(nrows.get("ig_act", n), n))):
        if scope == "subset" and rows == n:
            continue
        ex = pr[pr.row < rows].groupby(KEY).effect.sum() / rows
        px = pp[pp.row < rows].groupby(["layer", "pos"]).effect.sum() / rows
        px = px.reset_index()
        early_den = float(px[(px.layer <= 2) & px.pos.isin(subj)].effect.sum())
        fin_den = float(px[(px.layer >= L - 8) & (px.pos == T - 1)].effect.sum())
        for name, sp in meth.items():
            if nrows[name] < rows:
                continue
            sc = sp[sp.row < rows].groupby(KEY).v.sum() / rows
            j = pd.concat([ex.rename("exact"), sc.rename("score")], axis=1).fillna(0.0).reset_index()
            late = j.layer >= L - 8
            early = (j.layer <= 2) & j.pos.isin(subj)
            fin = late & (j.pos == T - 1)
            r = dict(model=model, task=task, scope=scope, pairs=rows, method=name,
                     pearson_all=float(np.corrcoef(j.exact, j.score)[0, 1]),
                     pearson_last8=float(np.corrcoef(j.exact[late], j.score[late])[0, 1]) if late.sum() > 2 else np.nan,
                     early_exact_layers=early_den, early_recovery=float(j.score[early].sum() / early_den),
                     final_last8_recovery=float(j.score[fin].sum() / fin_den) if fin_den else np.nan)
            for k in (10, 20, 100):
                te = set(j.reindex(j.exact.abs().sort_values(ascending=False).index[:k]).index)
                ts = set(j.reindex(j.score.abs().sort_values(ascending=False).index[:k]).index)
                r[f"top{k}"] = len(te & ts) / k
            out.append(r)
    return out


def main():
    rows = []
    for model in MODELS:
        for task in TASKS:
            rows += metrics(model, task)
    R = pd.DataFrame(rows)
    od = ROOT / "results/relp_p9/analysis"
    od.mkdir(parents=True, exist_ok=True)
    R.to_parquet(od / "ig_metrics.parquet", index=False)
    comp = []
    for model in MODELS:
        for task in TASKS:
            for sub in ("p9_igact", "p9_igact5"):
                f = D.task_dir(model, task) / sub / "run_meta.json"
                if f.exists() and json.loads(f.read_text()).get("status") == "complete":
                    mj = json.loads(f.read_text())
                    comp.append(dict(model=model, task=task, run=sub, steps=mj.get("steps"), pairs=mj.get("rows"),
                                     **{f"r_{k}": v for k, v in mj.get("completeness_r", {}).items()}))
    order = ["relp", "grad", "relp_nohalf", "path_grad", "path_relp", "path_relp_rw", "ig_inputs", "ig_inputs_std", "ig16", "ig32",
             "ig_act", "ig_act5", "igact_relp"]
    lines = ["# Attribution methods vs exact patching on SVA (Phase 9, step 2)", "",
             "Generated by scripts/relp_moe_p9_ig_analyze.py. Discovery means (absent = 0) vs exact denoise means of the same pairs.",
             "early_recovery = sum of all expert scores / sum of the exact whole-MoE-output patch effects, layers 0-2 at the changed positions;",
             "final_last8_recovery = the same at the final position in the last 8 layers; topK = overlap of the top K units by |value|.",
             "Methods: relp / grad / relp_nohalf = one point (endpoint B); path_* = 8-step path with that rule (path-integral form);",
             "ig_inputs = IG over the inputs (true gradient incl. routing weights), ig_inputs_std = its standard EAP-IG form;",
             "ig16 / ig32 = 16 / 32 steps; ig_act = IG over each layer's own MoE output (Marks et al.; first n pairs; 'subset' rows",
             "compare every method on those pairs).", ""]
    if len(R):
        for metric in ("early_recovery", "pearson_all", "pearson_last8", "top20", "top100"):
            t = R[R.scope == "all"].pivot_table(index=["model", "task"], columns="method", values=metric)
            t = t[[c for c in order if c in t.columns]]
            lines += [f"## {metric} (all discovery pairs)", "", md(t), ""]
        s = R[R.scope == "subset"]
        if len(s):
            for metric in ("early_recovery", "pearson_all", "top20"):
                t = s.pivot_table(index=["model", "task", "pairs"], columns="method", values=metric)
                lines += [f"## {metric} (pair subset of IG (activations))", "", md(t[[c for c in order if c in t.columns]]), ""]
    if comp:
        lines += ["## IG (activations): completeness", "",
                  "Pearson over (pair, layer) of the summed scores of a layer vs the exact effect of patching that layer's whole MoE",
                  "output (alpha = 1 minus alpha = 0 of the same run).", "", md(pd.DataFrame(comp).set_index(["model", "task", "run"])), ""]
    (ROOT / "results/tables/relp_moe_p9_ig.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
