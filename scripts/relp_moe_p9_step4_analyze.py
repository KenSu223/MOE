"""Phase 9 step 4 analysis (CPU): the 16-task cells (step-4 tasks in results/relp_p9, CounterFact / two-hop in results/relp_p8).

A. Held-out add-back per cell (role units; validation + test): rescue (denoise, share restored) and disruption (noise, share lost) at
   K = 5 / 20 / 50 under RelP (endpoint B), IG over the inputs, exhaustive single patches (|value| and signed), nominate-then-patch,
   Lu's order and random.  -> results/tables/relp_moe_p9_step4_addback.md, analysis/step4_addback.parquet
B. Neurons per cell (neurons/, neuronpatch/): top-100 RelP neurons vs exact single-neuron patches (Pearson, slope, sign agreement),
   matched-random noise floor, concentration of the RelP neuron scores.  -> relp_moe_p9_neurons.md, analysis/step4_neurons.parquet
C. Cross-task neuron sharing per model (final-token role): for the union of every task's top-100 neurons, in how many tasks' top 1,000
   each neuron appears; mean pairwise Jaccard of the top-1,000 sets.  -> relp_moe_p9_neurons.md (second part)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from relp_moe_p9_auc import md  # noqa: E402

MODELS = ("qwen3", "mixtral", "olmoe", "qwen3_4b", "mistral7b")
STEP4 = ("l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e3_e2a", "e3_a2e", "e1_e2a", "e1_a2e", "e3p3_a2e")
STAGE3 = ("counterfact", "twohop")
DENSE = ("qwen3_4b", "mistral7b")
RANKS = {"relp_signed": "RelP", "ig_signed": "IG inputs", "exact_signed": "exact", "relp_B": "RelP |value|",
         "path_grad_rw": "IG |value|", "exact": "exact |value|", "nom_union_50": "RelP+IG top-50 re-ranked (|value|)", "lu": "Lu",
         "random": "random"}   # signed = helpful units first (primary); |value| = the Phase-7 protocol's order (negative writers first)


def base(model, task):
    return ROOT / (f"results/relp_p8/{model}/{task}" if task in STAGE3 else f"results/relp_p9/{model}/{task}")


def addback():
    rows = []
    for model in MODELS:
        for task in STAGE3 + STEP4:
            b = base(model, task)
            f = b / ("p9_addback" if task in STAGE3 else "addback") / "interventions.parquet"
            if not f.exists():
                continue
            iv = pd.read_parquet(f)
            iv = iv[iv.unit == "role"]
            if model in DENSE:
                iv = iv[iv.ranking != "random"]              # MLP-level random = the RelP set (one unit per slot)
            g = iv.groupby(["ranking", "budget", "intervention"])[["margin", "margin_A", "margin_B"]].mean().reset_index()
            den = g.margin_A - g.margin_B
            g["value"] = np.where(g.intervention == "denoise", (g.margin - g.margin_B) / den, (g.margin_A - g.margin) / den)
            g["model"], g["task"] = model, task
            rows.append(g[["model", "task", "ranking", "budget", "intervention", "value"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def neurons():
    out, sets = [], {}
    for model in MODELS:
        for task in STAGE3 + STEP4:
            b = base(model, task)
            if not (b / "neurons/top.npz").exists():
                continue
            z = np.load(b / "neurons/top.npz")
            r = dict(model=model, task=task)
            for role in (0, 1):
                sc = np.abs(z[f"role{role}_score"])
                tot = float(z[f"role{role}_abs_total"])
                r[f"top100_share_r{role}"] = float(sc[:100].sum() / tot) if tot else np.nan
                r[f"top1000_share_r{role}"] = float(sc[:1000].sum() / tot) if tot else np.nan
            sets[(model, task)] = {tuple(x) for x in z["role1"][:1000].tolist()}, [tuple(x) for x in z["role1"][:100].tolist()]
            f = b / "neuronpatch/neuron_patch.parquet"
            if f.exists():
                p = pd.read_parquet(f)
                spec = json.loads((b / "neuronpatch/neurons.json").read_text())
                n_rows = int(json.loads((b / "neuronpatch/run_meta.json").read_text()).get("rows", p.row.nunique()))
                e = p.groupby("unit").effect.sum() / n_rows
                top = [k for k, s_ in enumerate(spec) if s_["src"] == "top"]
                rnd = [k for k, s_ in enumerate(spec) if s_["src"] == "random"]
                xs = np.array([spec[k]["relp"] for k in top])
                ys = e.reindex(top).fillna(0).values
                r["top_pearson"] = float(np.corrcoef(xs, ys)[0, 1])
                r["top_slope_exact_on_relp"] = float(np.polyfit(xs, ys, 1)[0])
                r["top_sign_agree"] = float(np.mean(np.sign(xs) == np.sign(ys)))
                r["top_mean_abs_exact"] = float(np.abs(ys).mean())
                r["random_mean_abs_exact"] = float(np.abs(e.reindex(rnd).fillna(0).values).mean())
            out.append(r)
    share = []
    common = sorted(set.intersection(*[{t for (m, t) in sets if m == mm} for mm in MODELS if any(m == mm for (m, _) in sets)]))
    for model in MODELS:
        for scope in ("all tasks", "common tasks"):
            ts = [t for (m, t) in sets if m == model and (scope == "all tasks" or t in common)]
            if len(ts) < 2:
                continue
            union = {u for t in ts for u in sets[(model, t)][1]}
            cnt = np.array([sum(u in sets[(model, t)][0] for t in ts) for u in union])
            jac = [len(sets[(model, a)][0] & sets[(model, b_)][0]) / len(sets[(model, a)][0] | sets[(model, b_)][0])
                   for i, a in enumerate(ts) for b_ in ts[i + 1:]]
            share.append(dict(model=model, scope=scope, tasks=len(ts), task_list=",".join(ts) if scope == "common tasks" else "",
                              union_top100=len(union), mean_tasks_per_top_neuron=float(cnt.mean()),
                              share_in_1_task=float(np.mean(cnt == 1)), share_in_ge3_tasks=float(np.mean(cnt >= 3)),
                              mean_pairwise_jaccard_top1000=float(np.mean(jac))))
    return pd.DataFrame(out), pd.DataFrame(share)
    for model in MODELS:
        ts = [t for (m, t) in sets if m == model]
        if len(ts) < 2:
            continue
        union = {u for t in ts for u in sets[(model, t)][1]}
        cnt = np.array([sum(u in sets[(model, t)][0] for t in ts) for u in union])
        jac = [len(sets[(model, a)][0] & sets[(model, b_)][0]) / len(sets[(model, a)][0] | sets[(model, b_)][0])
               for i, a in enumerate(ts) for b_ in ts[i + 1:]]
        share.append(dict(model=model, tasks=len(ts), union_top100=len(union), mean_tasks_per_top_neuron=float(cnt.mean()),
                          share_in_1_task=float(np.mean(cnt == 1)), share_in_ge3_tasks=float(np.mean(cnt >= 3)),
                          mean_pairwise_jaccard_top1000=float(np.mean(jac))))
    return pd.DataFrame(out), pd.DataFrame(share)


def main():
    od = ROOT / "results/relp_p9/analysis"
    od.mkdir(parents=True, exist_ok=True)
    A = addback()
    if len(A):
        A.to_parquet(od / "step4_addback.parquet", index=False)
        lines = ["# Held-out add-back on the step-4 tasks (Phase 9, step 4b)", "",
                 "Generated by scripts/relp_moe_p9_step4_analyze.py. Role units (last changed token, final token); validation + test pairs.",
                 "Rescue = share of the paired difference restored when only the K units carry the clean run; ratio of means.",
                 "Primary: signed rankings (helpful units first). |value| = the Phase-7 protocol's ranking by absolute effect, which puts strong",
                 "negative writers first and can drive the curve below 0 on tasks that have them. RelP+IG top-50",
                 "re-ranked = nominate-then-patch. Dense models: no random row (the MLP-level matched random set equals the RelP set).", ""]
        for K in (5, 20, 50):
            t = A[(A.intervention == "denoise") & (A.budget == K)].pivot_table(index=["model", "task"], columns="ranking", values="value")
            t = t[[c for c in RANKS if c in t.columns]].rename(columns=RANKS)
            lines += [f"## Rescue at K = {K}", "", md(t), ""]
        m = A[(A.intervention == "denoise") & A.budget.isin([5, 20, 50])].pivot_table(index=["model", "budget"], columns="ranking", values="value")
        lines += ["## Mean over each model's tasks", "", md(m[[c for c in RANKS if c in m.columns]].rename(columns=RANKS)), ""]
        (ROOT / "results/tables/relp_moe_p9_step4_addback.md").write_text("\n".join(lines) + "\n")
    N, S = neurons()
    if len(N):
        N.to_parquet(od / "step4_neurons.parquet", index=False)
        S.to_parquet(od / "step4_neuron_sharing.parquet", index=False)
        lines = ["# Neurons on the step-4 and stage-3 tasks (Phase 9, step 4c)", "",
                 "Generated by scripts/relp_moe_p9_step4_analyze.py. RelP neuron scores at the two roles (discovery means); top_* = the top 100",
                 "RelP neurons (both roles) vs exact single-neuron patches on the first 100 discovery rows; random = 100 matched random neurons",
                 "(same layer, role and expert). top100_share_r1 = share of the total |RelP| mass at the final token held by its top 100 neurons.", "",
                 md(N.set_index(["model", "task"]).round(3)), "",
                 "## Cross-task sharing of the top neurons (final-token role)", "",
                 "For the union of every task's top-100 neurons: in how many tasks' top 1,000 each appears (1 = task-specific).", "",
                 md(S.set_index("model").round(3)), ""]
        (ROOT / "results/tables/relp_moe_p9_neurons.md").write_text("\n".join(lines) + "\n")
    if len(A):
        print(A[(A.intervention == "denoise") & (A.budget == 20)].pivot_table(index="model", columns="ranking", values="value")[[c for c in RANKS if c in set(A.ranking)]].round(2).to_string())
    if len(S):
        print(S.round(3).to_string())
    if len(N):
        print(N.groupby("model")[["top100_share_r1", "top_pearson", "top_slope_exact_on_relp", "top_sign_agree", "top_mean_abs_exact", "random_mean_abs_exact"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
