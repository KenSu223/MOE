"""Phase 9 method comparison (CPU): collect everything the comparison figures need into three small tables.

Methods (SVA, discovery-pair means; an expert absent at both endpoints counts 0):
  exact          exhaustive single-unit activation patches (patch_full, denoise: F(B <- A) - F_B)
  relp           RelP, one point (endpoint B)                     p8_rules/scores_B.npz  'relp'
  grad           plain gradient, one point (endpoint B)            p8_rules/scores_B.npz  'grad'
  path_relp      RelP rules on the 8-step input path               p9_path8 | p8_path     'relp'
  path_grad      true gradient, routing weights frozen, 8 steps    p9_path8 | p8_path     'grad'
  ig_inputs      IG over the inputs, path-integral form, 8 steps   p9_path8 | p8_path     'grad_rw'
  ig_inputs_std  IG over the inputs, standard (EAP-IG) form        scores_path_std.npz    'grad_rw'
  ig_act         IG over the activations (Marks et al.), 5 / 10 steps, first 60 / 100 pairs   p9_igact 'grad_rw'
Outputs (results/relp_p9/analysis/):
  cmp_units.parquet  one row per (model, task, layer, pos, expert): exact and every method's mean score, plus the site class
                     (early = layers 0-2 at the changed positions; final = last 8 layers at the final position; other) and
                     the task's mean paired difference (den) for normalisation
  cmp_early.parquet  per (model, task): exact whole-MoE-output patch effect at the early site, best / summed single-expert
                     effects there, each method's summed score there, rank of the best early unit and early units in the top 20
  cmp_cost.parquet   per (model, task, method): wall-clock seconds of the run that produced the method (see cost())
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p8_data as D  # noqa: E402
import relp_moe_p9_ig_analyze as G  # noqa: E402

MODELS = ("qwen3", "mixtral", "mixtral22", "olmoe", "qwen3_4b", "mistral7b")
TASKS = ("simple", "nounpp", "rc", "within_rc")
KEY = ["layer", "pos", "expert"]
METHODS = ("relp", "grad", "path_relp", "path_grad", "ig_inputs", "ig_inputs_std", "ig_act")
OUT = ROOT / "results/relp_p9/analysis"


def path_dir(d):
    return d / "p9_path8" if (d / "p9_path8/scores_path.npz").exists() else d / "p8_path"


def units(model, task):
    d = D.task_dir(model, task)
    disc = [json.loads(x) for x in open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl")]
    n, T = len(disc), len(disc[0]["input_ids"])
    subj = sorted(set(disc[0]["changed_positions"]))
    ex = D.exact_means(d)[KEY + ["mean", "se"]].rename(columns={"mean": "exact", "se": "exact_se"}).set_index(KEY)
    L = int(ex.index.get_level_values("layer").max()) + 1
    cols = [ex]
    nrows = {}
    for f, names in G.sources(d):
        if not f.exists():
            continue
        sp = D.load_sparse(f)
        nr = min(int(sp.row.max()) + 1, n)
        for c, name in names.items():
            if name in METHODS and c in sp.columns:
                cols.append(G.unit_means(sp, c, nr).rename(name))
                nrows[name] = nr
    j = pd.concat(cols, axis=1).reset_index()
    for m in METHODS:
        if m not in j.columns:
            j[m] = np.nan
        elif m in nrows:
            j[m] = j[m].fillna(0.0)
    j["exact"] = j["exact"].fillna(0.0)
    j["site"] = np.where((j.layer <= 2) & j.pos.isin(subj), "early",
                         np.where((j.layer >= L - 8) & (j.pos == T - 1), "final", "other"))
    deltas = np.load(path_dir(d) / "scores_path.npz")["deltas"]
    j["den"] = float((deltas[-1] - deltas[0]).mean())
    j.insert(0, "task", task)
    j.insert(0, "model", model)
    px = D.exact_means(d, kind="position")
    early_w = float(px[(px.layer <= 2) & px.pos.isin(subj)]["mean"].sum())
    l0_w = float(px[(px.layer == 0) & px.pos.isin(subj)]["mean"].sum())
    return j, dict(n=n, T=T, L=L, subj=subj, early_w=early_w, l0_w=l0_w, nrows=nrows,
                   ig_act_pairs=nrows.get("ig_act"))


def early_summary(j, info):
    model, task = j.model.iat[0], j.task.iat[0]
    e = j[j.site == "early"]
    r = dict(model=model, task=task, early_whole=info["early_w"], l0_whole=info["l0_w"], den=j.den.iat[0],
             exact_best_single=float(e.exact.max()), exact_sum_single=float(e.exact.sum()),
             ig_act_pairs=info["ig_act_pairs"])
    for m in ("exact",) + METHODS:
        if j[m].isna().all():
            continue
        v = j[m].abs()
        rank = v.rank(ascending=False, method="first")
        r[f"{m}_early_sum"] = float(e[m].sum())
        r[f"{m}_best_early_rank"] = int(rank[e.index].min()) if len(e) else np.nan
        top = rank <= 20
        r[f"{m}_top20_early"] = int((top & (j.site == "early")).sum())
        r[f"{m}_top20_final"] = int((top & (j.site == "final")).sum())
        r[f"{m}_top20_other"] = int((top & (j.site == "other")).sum())
    # the single strongest early unit by exact patching, and where every method ranks it
    if len(e):
        u = e.exact.idxmax()
        r["top_early_unit"] = f"L{int(j.layer[u])}P{int(j.pos[u])}E{int(j.expert[u])}"
        for m in ("exact",) + METHODS:
            if not j[m].isna().all():
                r[f"{m}_rank_of_top_early"] = int(j[m].abs().rank(ascending=False, method="first")[u])
    return r


def cost(model, task, info):
    """Seconds of the run that produced each method, scaled to the task's discovery pairs.
    One-point methods: the endpoint-B pass of p8_rules (about ten rule variants share it). Path methods: the p9_path8 run
    (p8_path where there is none); four variants and both sum forms share it. Exact: patch_full scaled from its 380 / 316
    pairs. IG activations: p9_igact scaled from its 60 / 100 pairs. 'nom_relp_50': one-point RelP plus 50 single patches per
    pair at patch_full's per-unit rate (an estimate; no run did only this)."""
    d = D.task_dir(model, task)
    rd = lambda p: json.loads((d / p / "run_meta.json").read_text())
    n = info["n"]
    rules = rd("p8_rules")
    one = rules.get("seconds_B") or rules["seconds"] / 2
    pdir = path_dir(d).name
    pm = rd(pdir)
    pf = rd("patch_full")
    patch = pf["seconds"] * n / pf["rows"]
    per_unit = pf["seconds"] / pf["units"]
    out = [dict(method=m, seconds=one, run="p8_rules (endpoint B)") for m in ("relp", "grad")]
    out += [dict(method=m, seconds=pm["seconds"] * n / pm["rows"], run=pdir)
            for m in ("path_relp", "path_grad", "ig_inputs", "ig_inputs_std")]
    out.append(dict(method="exact", seconds=patch, run="patch_full"))
    out.append(dict(method="nom_relp_50", seconds=one + 50 * n * per_unit, run="estimate"))
    if (d / "p9_igact/run_meta.json").exists():
        ia = rd("p9_igact")
        out.append(dict(method="ig_act", seconds=ia["seconds"] * n / ia["rows"], run=f"p9_igact ({ia['rows']} pairs, {ia['steps']} steps)"))
    for o in out:
        o.update(model=model, task=task, pairs=n)
    return out


def main():
    allu, early, costs = [], [], []
    for model in MODELS:
        for task in TASKS:
            if not (D.task_dir(model, task) / "patch_full").exists():
                continue
            j, info = units(model, task)
            allu.append(j)
            early.append(early_summary(j, info))
            costs += cost(model, task, info)
            print(model, task, len(j), "units", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(allu, ignore_index=True).to_parquet(OUT / "cmp_units.parquet", index=False)
    pd.DataFrame(early).to_parquet(OUT / "cmp_early.parquet", index=False)
    pd.DataFrame(costs).to_parquet(OUT / "cmp_cost.parquet", index=False)


if __name__ == "__main__":
    main()
