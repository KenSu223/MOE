#!/usr/bin/env python3
"""Phase 10 X5 (p10-llama), part 1 analysis (CPU, .venv-analysis): our SVA pipeline on Llama-3.1-8B next to the two dense models of
Phase 9 (Qwen3-4B-Base, Mistral-7B-v0.1), in the format of results/tables/relp_moe_p9_cmp.md. Reads only; imports the Phase-8/9
analysis modules unchanged (their table writers are not called; scripts/relp_moe_p9_cmp_data.py is not edited).

Writes results/tables/relp_moe_p10_llama_ours.md and results/relp_sva_moe/llama31_8b/p10_summary.json:
  1. verification (protocol verify gate per task)
  2. held-out add-back (validation + test, 80 pairs), mean of 4 tasks: rescue K = 5 / 20 / 50, faithfulness (keep) K = 20 / 50,
     completeness (remove) K = 20 / 50, per ranking; as in the Phase-9 comparison (relp = endpoint B)
  3. cost (seconds per task) and the early site (layers 0-2 at the changed word) as relp_moe_p9_cmp_data computes them
  4. the RelP paper's own test on our protocol: neuron-level keep / remove (mean and zero baseline), test split, K = 1 ... 1000
  5. single-neuron exact patches vs RelP (Phase-8 S2.7 metrics)
  6. top units per task: exact vs RelP vs IG (layer, position)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from relp_moe_p9_auc import md  # noqa: E402

K = "llama31_8b"
MODELS = (K, "qwen3_4b", "mistral7b")
NAME = {K: "Llama-3.1-8B (dense)", "qwen3_4b": "Qwen3-4B (dense)", "mistral7b": "Mistral-7B (dense)"}
TASKS = ("simple", "nounpp", "rc", "within_rc")
ROWS = {"exact": "Exact patching, one unit at a time", "relp": "RelP, one point", "grad": "Gradient, one point, router frozen",
        "path_relp": "RelP, 8-step path", "path_grad": "Gradient, 8-step path, router frozen",
        "ig_inputs_std": "IG over inputs, standard form (8 steps)", "ig_inputs": "IG over inputs, path-integral form (8 steps)",
        "lu": "Lu's layer-first order"}
TD = lambda m, t: ROOT / f"results/relp_sva_moe/{m}/paper/{t}"          # noqa: E731


def verification():
    out = []
    for t in TASKS:
        v = json.loads((TD(K, t) / "verify/verification.json").read_text())
        hf = [c for c in v["checks"] if "/HF/" in c["name"]]
        out.append(dict(task=t, passed=v["passed"], checks=len(v["checks"]), hf_checks=len(hf),
                        hf_max_abs=max((c.get("max_abs") or 0.0) for c in hf),
                        max_abs_all=max((c.get("max_abs") or 0.0) for c in v["checks"]),
                        engine=v["identity"]["engine"].split(" ")[0], transformers=v["identity"]["transformers"]))
    return pd.DataFrame(out).set_index("task")


def addback():
    rows = []
    for m in MODELS:
        for t in TASKS:
            f = TD(m, t) / "p9_addback/summary.json"
            if not f.exists():
                continue
            for r in json.loads(f.read_text()):
                if r.get("split") == "all":
                    rows.append(dict(model=m, task=t, ranking=r["ranking"], seed=r["seed"], budget=r["budget"],
                                     intervention=r["intervention"], value=r["normalized"]))
    d = pd.DataFrame(rows)
    d = d[d.ranking != "relp"].replace({"ranking": {"relp_B": "relp"}})          # 'RelP' = endpoint B (as Phase 9)
    d = d.groupby(["model", "task", "ranking", "budget", "intervention"]).value.mean().reset_index()
    g = d.groupby(["model", "ranking", "budget", "intervention"]).value
    m = g.mean().reset_index()
    m["n"] = g.size().values
    return d, m[m.n == len(TASKS)]


def scoreboard(m):
    out = []
    for inter, name, ks in (("denoise", "Rescue", (5, 20, 50)), ("keep", "Faithfulness", (20, 50)), ("remove", "Completeness", (20, 50))):
        for k in ks:
            s = m[(m.intervention == inter) & (m.budget == k)].pivot_table(index="ranking", columns="model", values="value")
            s = s.reindex(index=list(ROWS), columns=list(MODELS))
            s.index = [ROWS[i] for i in s.index]
            s.columns = [NAME[c] for c in s.columns]
            out.append((f"{name} at K = {k}", s.round(3)))
    return out


def cost_and_early():
    import relp_moe_p9_cmp_data as C
    cs, early = [], []
    for m in MODELS:
        for t in TASKS:
            j, info = C.units(m, t)
            early.append(C.early_summary(j, info))
            cs += C.cost(m, t, info)
    c = pd.DataFrame(cs).groupby(["model", "method"]).seconds.mean().unstack()
    c.index = [NAME[i] for i in c.index]
    e = pd.DataFrame(early)
    cols = ["exact_early_sum", "relp_early_sum", "grad_early_sum", "path_relp_early_sum", "path_grad_early_sum", "ig_inputs_early_sum",
            "ig_inputs_std_early_sum"]
    em = e.groupby("model")[["early_whole", "l0_whole", "den"] + cols].mean()
    share = em[cols].div(em["early_whole"], axis=0)
    share.columns = [c_.replace("_early_sum", "") for c_ in cols]
    share.insert(0, "early_whole_logits", em["early_whole"])
    share.insert(1, "den_logits", em["den"])
    share.index = [NAME[i] for i in share.index]
    rk = e.groupby("model")[[c_ for c_ in e.columns if c_.endswith("_best_early_rank")]].median()
    rk.columns = [c_.replace("_best_early_rank", "") for c_ in rk.columns]
    rk.index = [NAME[i] for i in rk.index]
    top = e[e.model == K][["task", "top_early_unit", "exact_rank_of_top_early", "relp_rank_of_top_early", "ig_inputs_rank_of_top_early",
                           "exact_best_single", "early_whole", "den"]].set_index("task")
    return c, share, rk, top, e


def protocol_neurons():
    out = []
    for m in MODELS:
        for t in TASKS:
            for base in ("mean_q_routed", "zero"):
                f = TD(m, t) / f"test/test_neuron_{base}/summary.json"
                if not f.exists():
                    continue
                for r in json.loads(f.read_text()):
                    if r["intervention"] in ("keep", "remove"):
                        out.append(dict(model=m, task=t, baseline=base, ranking=r["ranking"], seed=r["seed"], K=r["budget"],
                                        intervention=r["intervention"], value=r["normalized"]))
    d = pd.DataFrame(out).groupby(["model", "task", "baseline", "ranking", "K", "intervention"]).value.mean().reset_index()
    mean4 = d.groupby(["model", "baseline", "ranking", "K", "intervention"]).value.mean().unstack(["intervention"])
    return d, mean4


def neurons():
    """Phase-8 S2.7 on Llama (relp_moe_p8_analyze.s27 with its table writer captured, not written)."""
    import relp_moe_p8_analyze as A
    cap = {}
    A.write_table = lambda name, title, blocks: cap.update({name: (title, blocks)})
    summ = {}
    A.s27([K], summ)
    return summ.get("s27", {}), cap


def top_units():
    import relp_moe_p8_data as D
    rows = []
    for t in TASKS:
        d = TD(K, t)
        ex = D.exact_means(d)
        ex = ex.reindex(ex["mean"].abs().sort_values(ascending=False).index)
        rk = json.loads((d / "score_endpointB/expert_position_ranking.json").read_text())
        disc = json.loads(open(ROOT / f"data/relp_sva/{K}_paper_v1/{t}/discovery.jsonl").readline())
        T, ch = len(disc["input_ids"]), disc["changed_positions"]
        lab = lambda l, p: f"L{int(l)} {'final' if p == T - 1 else ('subj' if p in ch else f'p{int(p)}')}"   # noqa: E731
        rows.append(dict(task=t, T=T, changed=ch, exact_top3=", ".join(lab(r.layer, r.pos) + f" ({r['mean']:.2f})" for _, r in ex.head(3).iterrows()),
                         relp_top3=", ".join(lab(c["coordinate"][0], c["coordinate"][1]) for c in rk[:3])))
    return pd.DataFrame(rows).set_index("task")


def main():
    ver = verification()
    d, m = addback()
    tabs = scoreboard(m)
    c, share, rk, early_top, e = cost_and_early()
    pn, pn4 = protocol_neurons()
    s27, cap = neurons()
    tu = top_units()
    lines = ["# Phase 10 X5: our SVA pipeline on Llama-3.1-8B (the RelP paper's model) next to the Phase-9 dense models", "",
             "Generated by scripts/relp_p10_llama_analyze.py. Engine: scripts/relp_p10_llama_engine.py (dense RelP engine + Llama-3.1 with",
             "llama3 RoPE scaling); manifests data/relp_sva/llama31_8b_paper_v1 (BOS kept); outputs results/relp_sva_moe/llama31_8b/paper/<task>/.",
             "Units = the whole MLP at one (layer, position) (dense: the one 'expert'); held-out = validation + test (80 pairs), mean of 4 tasks.", "",
             "## 1. Verification (protocol gate: engine vs native transformers LlamaDecoderLayer, same batch)", "", md(ver), ""]
    for name, t in tabs:
        lines += [f"## 2. {name}", "", md(t), ""]
    lines += ["## 3a. Seconds per task (mean of 4 tasks; as relp_moe_p9_cmp_data.cost)", "", md(c.round(0)), "",
              "## 3b. Early site: summed scores at layers 0-2, changed word / exact whole-MLP patches there (mean of tasks)", "",
              "early_whole_logits = sum of the exact whole-MLP patches at layers 0-2 at the changed word; den_logits = mean paired difference.", "",
              md(share.round(3)), "",
              "## 3c. Rank of the best-ranked early-site unit (median of 4 tasks)", "", md(rk), "",
              "## 3d. Llama: the strongest early unit (exact) and where each ranking puts it", "", md(early_top.round(2)), "",
              "## 3e. Llama: top-3 units by exact patching (mean effect, logits) and by RelP (endpoint B)", "", md(tu), ""]
    t4 = pn4.reset_index()
    for base in ("mean_q_routed", "zero"):
        s = t4[(t4.baseline == base)].pivot_table(index=["ranking", "K"], columns="model", values=["keep", "remove"])
        s.columns = [f"{a} {NAME[b]}" for a, b in s.columns]
        lines += [f"## 4. Our protocol, neuron level, test split (40 pairs), {base} baseline: keep (faithfulness) / remove (completeness), mean of 4 tasks", "",
                  md(s.round(3)), ""]
    if cap:
        for _, (title, blocks) in cap.items():
            lines += [f"## 5. {title} (Llama-3.1-8B)", ""]
            for bname, df, nd, note in blocks:
                lines += [f"### {bname}", "", md(df.round(nd)) if len(df) else "(none)", ""] + ([note, ""] if note else [])
    (ROOT / "results/tables/relp_moe_p10_llama_ours.md").write_text("\n".join(lines) + "\n")
    summ = dict(verification=ver.reset_index().to_dict("records"),
                scoreboard={n: t.reset_index().to_dict("records") for n, t in tabs},
                early_share=share.reset_index().to_dict("records"), early_llama=e[e.model == K].to_dict("records"),
                protocol_neurons=pn4.reset_index().to_dict("records"), neurons=s27, top_units=tu.reset_index().to_dict("records"))
    (ROOT / f"results/relp_sva_moe/{K}/p10_summary.json").write_text(json.dumps(summ, indent=1, default=lambda x: x if not hasattr(x, "item") else x.item()))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
