#!/usr/bin/env python3
"""Phase 10 (p10-llamamoe), CPU: tables and figures for results/sections/relp_moe_p10_llamamoe.md.

Models: LLaMA-MoE-v2 top-2 (llamamoe2_top2), LLaMA-MoE-v2 top-1 + residual MLP (llamamoe2_res), their exact dense parent
Llama-3-8B-Instruct (llama3_8b_instruct), Llama-3.1-8B (llama31_8b, the RelP paper's model; agent p10-llama), and as references
from Phase 9 the top-2 MoE Mixtral-8x7B with its dense parent Mistral-7B. Everything is read from the run directories; whatever is
missing is left out (the script can run while the chain is still going).
  1. competence (results/relp_sva_moe/<key>/competence) and the engine checks (hfcheck, protocol verify)
  2. held-out SVA scoreboard in the format of results/tables/relp_moe_p9_cmp.md (p9_addback summaries, split 'all' = validation +
     test, expert-positions; RelP = endpoint B; mean of the 4 tasks where every task has the budget)
  3. early site (scripts/relp_moe_p9_cmp_data.units / early_summary): exact whole-layer patch at layers 0-2 at the changed token,
     best single unit, each method's summed score there, rank of the best early unit
  4. neurons needed (RelP neuron ranking, protocol evaluate, validation + test, zero baseline, denoise): budget at which the rescue
     reaches 50 % / 80 %, log-linear interpolation between the protocol budgets 1, 5, 10, 50, 100, 200, 500, 1000
  5. the residual MLP (llamamoe2_res): its share of the exact final-position effect and of the RelP top units
  6. cross-task neuron sharing on the six step-4 tasks (as scripts/relp_moe_p9_step4_analyze.neurons): mean pairwise Jaccard of the
     tasks' top-1,000 final-token neurons, share of the top-100 neurons in one task only
Outputs: results/tables/relp_moe_p10_llamamoe.md, results/relp_sva_moe/llamamoe_analysis/*.parquet,
results/figures/relp_moe_p10_llamamoe_{scoreboard,curves,early}.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from relp_moe_p9_auc import md  # noqa: E402

OUT = ROOT / "results/relp_sva_moe/llamamoe_analysis"
FIG = ROOT / "results/figures"
TASKS = ("simple", "nounpp", "rc", "within_rc")
SIX = ("l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e3_e2a")
MODELS = ("llamamoe2_top2", "llamamoe2_res", "llama3_8b_instruct", "llama31_8b", "mixtral", "mistral7b")
NAME = {"llamamoe2_top2": "LLaMA-MoE-v2 top-2", "llamamoe2_res": "LLaMA-MoE-v2 top-1 + residual",
        "llama3_8b_instruct": "Llama-3-8B-Instruct (dense parent)", "llama31_8b": "Llama-3.1-8B (dense)",
        "mixtral": "Mixtral-8x7B (top-2)", "mistral7b": "Mistral-7B (dense parent)"}
DENSE = ("llama3_8b_instruct", "llama31_8b", "mistral7b")
ROWS = {"exact": "Exact patching, one unit at a time", "relp": "RelP, one point", "grad": "Gradient, one point, router frozen",
        "path_relp": "RelP, 8-step path", "path_grad": "Gradient, 8-step path, router frozen",
        "ig_inputs_std": "IG over inputs, standard form (8 steps)", "ig_inputs": "IG over inputs, path-integral form (8 steps)",
        "lu": "Lu's layer-first order", "random": "Random (matched)"}
PANELS = [("denoise", 5, "Rescue"), ("denoise", 20, "Rescue"), ("denoise", 50, "Rescue"), ("keep", 20, "Faithfulness"),
          ("keep", 50, "Faithfulness"), ("remove", 20, "Completeness"), ("remove", 50, "Completeness")]


def rj(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def tdir(model, task):
    return ROOT / f"results/relp_sva_moe/{model}/paper/{task}"


# ---------------------------------------------------------------------------------------------------------------- 1
def competence():
    rows = []
    for m in MODELS[:4]:
        s = rj((ROOT / f"results/relp_sva_moe/{m}/competence" if m != "llama31_8b" else OUT / f"competence_{m}") / "summary.json")
        if s is None:
            continue
        for t in TASKS:
            x = s["tasks"][t]
            rows.append(dict(model=NAME[m], task=t, manifest_pass=f"{x['pass']}/{x['n']}", rate=round(x["rate"], 3),
                             source_pool=f"{x['pool_pass']}/{x['pool_n']}", usable_estimate=x.get("usable_pool_estimate"),
                             eligible=x.get("eligible_unique"), F_A=round(x["F_A_mean"], 2), F_B=round(x["F_B_mean"], 2)))
    return pd.DataFrame(rows)


def checks():
    rows = []
    for m in MODELS[:3]:
        h = rj(ROOT / f"results/relp_sva_moe/{m}/hfcheck/summary.json")
        if h is not None:
            b = h["batches"].values()
            rows.append(dict(model=NAME[m], check="engine vs own code, transformers " + h["reference"]["transformers"],
                             result=f"bit-identical: {h['all_bit_identical']}; batches {len(b)}; max |dF| "
                                    f"{max(x['F_max_abs'] for x in b):.3g}; top-k sets equal in "
                                    f"{sum(x['layers_topi_equal'] for x in b)}/{sum(x['layers'] for x in b)} layer-batches"))
        for t in TASKS:
            v = rj(tdir(m, t) / "verify/verification.json")
            if v is None:
                continue
            hf = [c for c in v["checks"] if "/HF/" in c["name"] and c.get("max_abs") is not None]
            rows.append(dict(model=NAME[m], check=f"protocol verify {t}",
                             result=f"passed {v['passed']}; {sum(c['passed'] for c in v['checks'])}/{len(v['checks'])} checks; "
                                    f"max |engine - native| {max(c['max_abs'] for c in hf):.3g}"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------- 2
def addback_long():
    rows = []
    for m in MODELS:
        for t in TASKS:
            s = rj(tdir(m, t) / "p9_addback/summary.json")
            if s is None:
                continue
            for r in s:
                if r.get("split") == "all":
                    rows.append(dict(model=m, task=t, ranking=r["ranking"], seed=r["seed"], budget=r["budget"],
                                     intervention=r["intervention"], value=r["normalized"]))
    d = pd.DataFrame(rows)
    if not len(d):
        return d
    d = d[~(d.model.isin(DENSE) & (d.ranking == "random"))]        # dense: the MLP-level random set = the RelP set
    d = d[d.ranking != "relp"].replace({"ranking": {"relp_B": "relp"}})
    return d.groupby(["model", "task", "ranking", "budget", "intervention"]).value.mean().reset_index()


def task_mean(d):
    g = d.groupby(["model", "ranking", "budget", "intervention"]).value
    m = g.mean().reset_index()
    m["n"] = g.size().values
    return m[m.n == len(TASKS)]


def scoreboard(ab):
    m = task_mean(ab)
    out = []
    for inter, K, name in PANELS:
        s = m[(m.intervention == inter) & (m.budget == K)].pivot_table(index="ranking", columns="model", values="value")
        s = s.reindex(index=list(ROWS), columns=[c for c in MODELS if c in s.columns])
        s.index = [ROWS[r] for r in s.index]
        s.columns = [NAME[c] for c in s.columns]
        out.append((f"{name} at K = {K}" + (" (lower is better)" if inter == "remove" else ""), s))
    return out


# ---------------------------------------------------------------------------------------------------------------- 3
def early():
    import relp_moe_p9_cmp_data as CD
    rows, units = [], []
    for m in MODELS[:4]:
        for t in TASKS:
            d = tdir(m, t)
            if not all((d / x / "run_meta.json").exists() for x in ("patch_full", "p8_rules")) or \
                    not ((d / "p8_path/scores_path.npz").exists() or (d / "p9_path8/scores_path.npz").exists()):
                continue
            j, info = CD.units(m, t)
            units.append(j)
            rows.append(CD.early_summary(j, info))
    ref = pd.read_parquet(ROOT / "results/relp_p9/analysis/cmp_early.parquet")
    ref = ref[ref.model.isin(["mixtral", "mistral7b"])]
    e = pd.concat([pd.DataFrame(rows), ref], ignore_index=True) if rows else ref
    return e, (pd.concat(units, ignore_index=True) if units else None)


def early_table(e):
    cols = {"l0_whole": "exact whole layer 0 (logits)", "early_whole": "exact whole layers 0-2", "exact_best_single":
            "best single unit (exact)", "relp_early_sum": "RelP sum at layers 0-2", "ig_inputs_early_sum": "IG (path) sum",
            "ig_inputs_std_early_sum": "IG (standard) sum", "den": "paired difference F_A - F_B",
            "relp_best_early_rank": "RelP rank of best early unit", "ig_inputs_best_early_rank": "IG rank of best early unit",
            "exact_best_early_rank": "exact rank of best early unit"}
    g = e.groupby("model")[[c for c in cols if c in e.columns]].mean()
    g = g.reindex([m for m in MODELS if m in g.index])
    g.index = [NAME[i] for i in g.index]
    return g.rename(columns=cols).round(2)


# ---------------------------------------------------------------------------------------------------------------- 4
def need(budgets, vals, target):
    """Smallest budget at which the curve reaches target, log-linear interpolation; nan if never."""
    b, v = np.asarray(budgets, float), np.asarray(vals, float)
    for i in range(len(b)):
        if v[i] >= target:
            if i == 0:
                return b[0]
            f = (target - v[i - 1]) / (v[i] - v[i - 1])
            return float(np.exp(np.log(b[i - 1]) + f * (np.log(b[i]) - np.log(b[i - 1]))))
    return np.nan


def neurons_needed():
    rows = []
    for m in MODELS:
        for t in TASKS:
            recs = []
            for sp in ("validation", "test"):
                f = tdir(m, t) / sp / f"{sp}_neuron_zero/interventions.parquet"
                if f.exists():
                    recs.append(pd.read_parquet(f))
            if len(recs) < 2:
                continue
            iv = pd.concat(recs)
            iv = iv[(iv.ranking == "relp") & (iv.intervention == "denoise")]
            g = iv.groupby("budget")[["margin", "margin_A", "margin_B"]].mean()
            res = ((g.margin - g.margin_B) / (g.margin_A - g.margin_B)).sort_index()
            rows.append(dict(model=m, task=t, n50=need(res.index, res.values, 0.5), n80=need(res.index, res.values, 0.8),
                             rescue_100=float(res.get(100, np.nan)), rescue_1000=float(res.get(1000, np.nan))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------- 5
def residual_expert(units):
    """llamamoe2_res: the residual MLP (engine expert 7) vs the routed experts at the final position and at the early site."""
    if units is None:
        return None
    u = units[units.model == "llamamoe2_res"]
    if not len(u):
        return None
    rows = []
    for t, g in u.groupby("task"):
        T = int(g.pos.max()) + 1
        fin = g[g.pos == T - 1]
        sh = fin[fin.expert == 7]
        top = g.assign(a=g.exact.abs()).nlargest(20, "a")
        topr = g.assign(a=g.relp.abs()).nlargest(20, "a")
        rows.append(dict(task=t, final_exact_shared=float(sh.exact.sum()), final_exact_routed=float(fin[fin.expert != 7].exact.sum()),
                         final_relp_shared=float(sh.relp.sum()), final_relp_routed=float(fin[fin.expert != 7].relp.sum()),
                         shared_in_exact_top20=int((top.expert == 7).sum()), shared_in_relp_top20=int((topr.expert == 7).sum()),
                         early_exact_shared=float(g[(g.site == "early") & (g.expert == 7)].exact.sum()),
                         early_exact_routed=float(g[(g.site == "early") & (g.expert != 7)].exact.sum())))
    return pd.DataFrame(rows)


def top_units(units, k=5):
    if units is None:
        return None
    rows = []
    for (m, t), g in units.groupby(["model", "task"]):
        ex = g.nlargest(k, "exact")
        rl = g.nlargest(k, "relp")
        rows.append(dict(model=NAME[m], task=t,
                         exact_top=", ".join(f"L{int(r.layer)}P{int(r.pos)}E{int(r.expert)} {r.exact:.2f}" for r in ex.itertuples()),
                         relp_top=", ".join(f"L{int(r.layer)}P{int(r.pos)}E{int(r.expert)} {r.relp:.2f}" for r in rl.itertuples()),
                         same_top1=bool(ex.index[0] == rl.index[0])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------- 6
def sharing():
    """Mean pairwise Jaccard of the tasks' top-1,000 final-token neurons and share of the union of top-100 neurons that sits in
    one task's top 1,000 only; scope 'own' = every step-4 task of the six the model has, 'common' = the four all three Llama
    models have (l_ioi, l_bind, l_ant, l_prop; also computed for the Phase-9 Mixtral / Mistral pair on the same four)."""
    common = ("l_ioi", "l_bind", "l_ant", "l_prop")
    out = []
    for m in ("llamamoe2_top2", "llamamoe2_res", "llama3_8b_instruct", "mixtral", "mistral7b"):
        sets = {}
        for t in SIX:
            f = ROOT / f"results/relp_p9/{m}/{t}/neurons/top.npz"
            if f.exists():
                z = np.load(f)
                sets[t] = ({tuple(x) for x in z["role1"][:1000].tolist()}, [tuple(x) for x in z["role1"][:100].tolist()])
        for scope, ts in (("own", sorted(sets)), ("common", [t for t in common if t in sets])):
            if len(ts) < 2:
                continue
            union = {u for t in ts for u in sets[t][1]}
            cnt = np.array([sum(u in sets[t][0] for t in ts) for u in union])
            jac = [len(sets[a][0] & sets[b][0]) / len(sets[a][0] | sets[b][0]) for i, a in enumerate(ts) for b in ts[i + 1:]]
            out.append(dict(model=m, scope=scope, tasks=",".join(ts), mean_pairwise_jaccard_top1000=float(np.mean(jac)),
                            share_in_1_task=float(np.mean(cnt == 1))))
    return pd.DataFrame(out)


def step4_addback():
    """Held-out rescue (denoise, share restored) on the step-4 tasks, role units, validation + test, as
    scripts/relp_moe_p9_step4_analyze.addback (signed rankings primary)."""
    rows = []
    for m in ("llamamoe2_top2", "llamamoe2_res", "llama3_8b_instruct"):
        for t in SIX:
            f = ROOT / f"results/relp_p9/{m}/{t}/addback/interventions.parquet"
            if not f.exists():
                continue
            iv = pd.read_parquet(f)
            iv = iv[iv.unit == "role"]
            if m in DENSE:
                iv = iv[iv.ranking != "random"]
            g = iv.groupby(["ranking", "budget", "intervention"])[["margin", "margin_A", "margin_B"]].mean().reset_index()
            den = g.margin_A - g.margin_B
            g["value"] = np.where(g.intervention == "denoise", (g.margin - g.margin_B) / den, (g.margin_A - g.margin) / den)
            g["model"], g["task"] = m, t
            rows.append(g[["model", "task", "ranking", "budget", "intervention", "value"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def step4_neurons():
    """Top-100 RelP neurons vs their exact single-neuron patches (neuronpatch), per cell: Pearson and slope."""
    import json as _j
    rows = []
    for m in ("llamamoe2_top2", "llamamoe2_res", "llama3_8b_instruct"):
        for t in SIX:
            b = ROOT / f"results/relp_p9/{m}/{t}"
            f = b / "neuronpatch/neuron_patch.parquet"
            if not f.exists():
                continue
            p = pd.read_parquet(f)
            spec = _j.loads((b / "neuronpatch/neurons.json").read_text())
            n_rows = int(_j.loads((b / "neuronpatch/run_meta.json").read_text()).get("rows", p.row.nunique()))
            e = p.groupby("unit").effect.sum() / n_rows
            top = [k for k, s_ in enumerate(spec) if s_["src"] == "top"]
            rnd = [k for k, s_ in enumerate(spec) if s_["src"] == "random"]
            xs = np.array([spec[k]["relp"] for k in top])
            ys = e.reindex(top).fillna(0).values
            rows.append(dict(model=m, task=t, pearson=float(np.corrcoef(xs, ys)[0, 1]), slope=float(np.polyfit(xs, ys, 1)[0]),
                             top_mean_abs=float(np.abs(ys).mean()), random_mean_abs=float(np.abs(e.reindex(rnd).fillna(0).values).mean())))
    return pd.DataFrame(rows)


def early_experts():
    """Exact denoise patches at the changed (subject) token, layers 0-1 (patch_full, discovery means; a pair in which the unit is
    absent counts 0): the whole MoE / MLP output per layer and every expert routed in >= 5 % of the pairs, with its routing rate
    in the A and B runs."""
    import relp_moe_p8_data as D
    rows = []
    for m in MODELS[:4]:
        for t in TASKS:
            d = tdir(m, t)
            if not (d / "patch_full/run_meta.json").exists():
                continue
            df = D.patch_rows(d, "discovery", "denoise", None, None)
            disc = [json.loads(x) for x in open(ROOT / f"data/relp_sva/{m}_paper_v1/{t}/discovery.jsonl")]
            sp = disc[0]["changed_positions"][-1]
            n = df.row.nunique()
            den = float((df.drop_duplicates("row").margin_A - df.drop_duplicates("row").margin_B).mean())
            for l in (0, 1):
                w = df[(df.kind == "position") & (df.pos == sp) & (df.layer == l)].effect.mean()
                rows.append(dict(model=m, task=t, layer=l, unit="whole", effect=float(w), rate_A=1.0, rate_B=1.0, den=den))
                e = df[(df.kind == "expert") & (df.pos == sp) & (df.layer == l)]
                g = e.groupby("expert").agg(eff=("effect", "sum"), rA=("active_A", "sum"), rB=("active_B", "sum"))
                for ex, r in g.iterrows():
                    if (r.rA + r.rB) / n >= 0.05:
                        rows.append(dict(model=m, task=t, layer=l, unit=f"E{int(ex)}", effect=float(r.eff / n), rate_A=float(r.rA / n),
                                         rate_B=float(r.rB / n), den=den))
    return pd.DataFrame(rows)


def fig_early(ee):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = [m for m in MODELS[:4] if m in set(ee.model)]
    fig, axs = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.4), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], ms):
        g = ee[ee.model == m].groupby(["layer", "unit"]).effect.mean().reset_index()
        g["share"] = g.effect / ee[ee.model == m].groupby("task").den.first().mean()
        g = g[(g.unit == "whole") | (g.share.abs() >= 0.01)]
        lab = [f"L{int(r.layer)} {'MoE/MLP' if r.unit == 'whole' else r.unit}" for r in g.itertuples()]
        col = ["#52514e" if u == "whole" else ("#2a78d6" if u != "E7" or m != "llamamoe2_res" else "#eb6834") for u in g.unit]
        ax.bar(range(len(g)), g.share, color=col)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(lab, rotation=60, fontsize=7)
        ax.set_title(NAME[m], fontsize=8.5)
        ax.axhline(0, color="#999", lw=0.8)
        ax.grid(axis="y", alpha=0.3)
    axs[0][0].set_ylabel("exact effect / (F_A - F_B)")
    fig.suptitle("Early site at the changed token: whole layer vs single experts (grey = whole MoE / MLP output; orange = residual MLP)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "relp_moe_p10_llamamoe_early.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------- figures
def fig_curves(ab):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = task_mean(ab)
    have = [x for x in MODELS if x in set(m.model)]
    meth = [("exact", "#1f1f1e", "-"), ("relp", "#2a78d6", "-"), ("ig_inputs", "#008300", "-"), ("ig_inputs_std", "#008300", "--"),
            ("grad", "#eb6834", "-"), ("lu", "#8a8984", ":"), ("random", "#b5b4ad", "-.")]
    fig, axs = plt.subplots(1, len(have), figsize=(3.4 * len(have), 3.3), sharey=True, squeeze=False)
    for ax, mod in zip(axs[0], have):
        for r, c, ls in meth:
            s = m[(m.model == mod) & (m.ranking == r) & (m.intervention == "denoise")].sort_values("budget")
            if len(s):
                ax.plot(s.budget, s.value, color=c, ls=ls, marker="o", ms=3, lw=1.6, label=ROWS[r])
        ax.set_xscale("log")
        ax.set_title(NAME[mod], fontsize=9)
        ax.set_xlabel("K expert-positions")
        ax.grid(alpha=0.3)
    axs[0][0].set_ylabel("rescue (share of F_A - F_B restored)")
    axs[0][-1].legend(fontsize=6.5, loc="lower right")
    fig.suptitle("Held-out SVA add-back (mean of 4 tasks): Llama family and the Mixtral / Mistral reference", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "relp_moe_p10_llamamoe_curves.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    lines = ["# Llama-family MoE (LLaMA-MoE v2) vs its dense parent: tables", "",
             "Generated by scripts/relp_p10_llamamoe_analyze.py. Models: " + "; ".join(f"{k} = {v}" for k, v in NAME.items()) + ".", ""]
    c = competence()
    if len(c):
        lines += ["## Competence (pass = F_A >= 1 and F_B <= -1; manifest rows = the 420 protocol rows per task)", "", md(c.set_index(["model", "task"])), ""]
    ch = checks()
    if len(ch):
        lines += ["## Engine checks", "", md(ch.set_index(["model", "check"])), ""]
    ab = addback_long()
    if len(ab):
        ab.to_parquet(OUT / "addback_long.parquet", index=False)
        for name, t in scoreboard(ab):
            lines += [f"## {name}", "", md(t.round(3)), ""]
        fig_curves(ab)
    ee = early_experts()
    if len(ee):
        ee.to_parquet(OUT / "early_experts.parquet", index=False)
        fig_early(ee)
        t = ee.groupby(["model", "layer", "unit"]).agg(effect=("effect", "mean"), rate_A=("rate_A", "mean"), rate_B=("rate_B", "mean"),
                                                         den=("den", "mean")).reset_index()
        t["share"] = t.effect / t.den
        t = t[(t.unit == "whole") | (t.share.abs() >= 0.02)]
        t["model"] = [NAME[x] for x in t.model]
        lines += ["## Early site per expert (changed token, layers 0-1; mean of 4 tasks; share = effect / (F_A - F_B))", "",
                  md(t.set_index(["model", "layer", "unit"])[["effect", "share", "rate_A", "rate_B"]].round(3)), ""]
    e, units = early()
    e.to_parquet(OUT / "early.parquet", index=False)
    lines += ["## Early site (changed token, layers 0-2; mean of tasks; logits)", "", md(early_table(e)), ""]
    if units is not None:
        units.to_parquet(OUT / "units.parquet", index=False)
        tu = top_units(units)
        lines += ["## Top-5 units, exact patching vs RelP (endpoint B), discovery means", "", md(tu.set_index(["model", "task"])), ""]
        re_ = residual_expert(units)
        if re_ is not None:
            lines += ["## The residual MLP (expert 7) of the top-1 model", "", md(re_.set_index("task").round(3)), ""]
    nn = neurons_needed()
    if len(nn):
        nn.to_parquet(OUT / "neurons_needed.parquet", index=False)
        t = nn.assign(cell=[f"{a:.0f} / {b:.0f}" for a, b in zip(nn.n50, nn.n80)]).pivot(index="task", columns="model", values="cell")
        t = t.reindex(columns=[m for m in MODELS if m in t.columns])
        t.columns = [NAME[x] for x in t.columns]
        lines += ["## Neurons (RelP ranking) needed for 50 % / 80 % rescue on held-out SVA pairs (protocol evaluate, zero baseline)", "", md(t), ""]
    sh = sharing()
    if len(sh):
        sh.to_parquet(OUT / "sharing.parquet", index=False)
        sh["model"] = [NAME.get(x, x) for x in sh.model]
        lines += ["## Cross-task sharing of the top final-token neurons (step-4 tasks; 'common' = l_ioi, l_bind, l_ant, l_prop)", "",
                  md(sh.set_index(["model", "scope"]).round(3)), ""]
    s4 = step4_addback()
    if len(s4):
        s4.to_parquet(OUT / "step4_addback.parquet", index=False)
        R4 = {"relp_signed": "RelP", "ig_signed": "IG inputs", "exact_signed": "exact", "relp_B": "RelP |value|", "exact": "exact |value|",
              "lu": "Lu", "random": "random"}
        for K in (5, 20):
            t = s4[(s4.intervention == "denoise") & (s4.budget == K)].pivot_table(index=["model", "task"], columns="ranking", values="value")
            t = t[[c for c in R4 if c in t.columns]].rename(columns=R4)
            t.index = pd.MultiIndex.from_tuples([(NAME[a], b) for a, b in t.index], names=["model", "task"])
            lines += [f"## Step-4 tasks: held-out rescue at K = {K} role units (signed rankings primary)", "", md(t.round(3)), ""]
    s4n = step4_neurons()
    if len(s4n):
        s4n.to_parquet(OUT / "step4_neurons.parquet", index=False)
        s4n["model"] = [NAME[x] for x in s4n.model]
        lines += ["## Step-4 tasks: top-100 RelP neurons vs exact single-neuron patches", "", md(s4n.set_index(["model", "task"]).round(3)), ""]
    (ROOT / "results/tables/relp_moe_p10_llamamoe.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
