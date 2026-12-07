"""Phase 10 A10 (CPU, p10-gran): what changes without a counterfactual.

What exists on disk (Phase 7 protocol, all six models x four SVA tasks) and what it means:
  score_zero / score_mean   the SAME paired RelP list (endpoint A: (q_A - q_B) * beta_A, target - foil); 'zero' / 'mean' name the
                            ABLATION baseline used later by keep / remove (zero q, or the calibration mean E[q | routed]), not an
                            attribution baseline. score_endpointB = the paired list at endpoint B.
  validation / test         the list evaluated on held-out pairs: keep (faithfulness), remove (completeness), noise (disruption),
                            denoise (rescue), for neurons, expert-positions and whole experts, under both ablation baselines.
New (X7 part a, GPU, results/relp_p10/nocf/sva/<model>/<task>/): the UNPAIRED list (Arora et al.'s variant without a
counterfactual: zero baseline for the attribution, q_A * beta_A on the clean sentence alone; our metric stays target - foil),
evaluated on the same held-out tests.
Outputs: results/relp_p10/nocf/a10_{eval,lists}.parquet, results/tables/relp_moe_p10_nocf_a10.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p8_data as D  # noqa: E402

OUT = ROOT / "results/relp_p10/nocf"
TAB = ROOT / "results/tables/relp_moe_p10_nocf_a10.md"
MODELS = ("qwen3", "mixtral", "mixtral22", "olmoe", "qwen3_4b", "mistral7b")
TASKS = ("simple", "nounpp", "rc", "within_rc")
UNITS = ("neuron", "expert_position", "expert_all_positions")
BASES = ("zero", "mean_q_routed")
DENSE = ("qwen3_4b", "mistral7b")


def unpaired_dir(model, task):
    return ROOT / f"results/relp_p10/nocf/sva/{model}/{task}"


def load_eval(base_dir: Path, list_name: str):
    out = []
    for split in ("validation", "test"):
        for unit in UNITS:
            for bl in BASES:
                f = base_dir / split / f"{split}_{unit}_{bl}" / "interventions.parquet"
                if f.exists():
                    out.append(pd.read_parquet(f).assign(split=split, unit=unit, baseline=bl, list=list_name))
    return pd.concat(out, ignore_index=True) if out else None


def normalise(g: pd.DataFrame) -> pd.Series:
    """Ratio of means (protocol): keep / remove relative to the all-ablated run, noise / denoise relative to the pair difference."""
    a, b, e, m = g.margin_A.mean(), g.margin_B.mean(), g.margin_empty.mean(), g.margin.mean()
    kind = g.intervention.iat[0]
    if kind == "denoise":
        v = (m - b) / (a - b)
    elif kind == "noise":
        v = (a - m) / (a - b)
    else:
        v = (m - e) / (a - e)
    return pd.Series({"value": v, "n": len(g), "empty_over_A": e / a if a else np.nan, "empty": e, "A": a})


def eval_table():
    frames = []
    for model in MODELS:
        for task in TASKS:
            d = D.task_dir(model, task)
            ev = load_eval(d, "paired")
            if ev is not None:
                frames.append(ev.assign(model=model, task=task))
            ev = load_eval(unpaired_dir(model, task), "unpaired")
            if ev is not None:
                frames.append(ev.assign(model=model, task=task))
    df = pd.concat(frames, ignore_index=True)
    # validation + test pooled; random = mean over seeds after normalising each seed (ratio of means per seed)
    keys = ["model", "task", "list", "unit", "baseline", "ranking", "seed", "budget", "intervention"]
    g = df.groupby(keys)[["margin_A", "margin_B", "margin_empty", "margin"]].mean().reset_index()
    a, b, e, m = g.margin_A, g.margin_B, g.margin_empty, g.margin
    g["value"] = np.select([g.intervention == "denoise", g.intervention == "noise"], [(m - b) / (a - b), (a - m) / (a - b)], (m - e) / (a - e))
    g["empty_over_A"] = e / a
    g = g.groupby(keys[:6] + keys[7:])[["value", "empty_over_A", "margin_empty", "margin_A"]].mean().reset_index()
    return g


def ranking(path: Path):
    if not path.exists():
        return None
    x = json.loads(path.read_text())
    return pd.Series({tuple(int(c) for c in r["coordinate"]): r["score"] for r in x})


def list_compare(a: pd.Series, b: pd.Series, ks, signed=False):
    r = {}
    oa = (a if signed else a.abs()).sort_values(ascending=False, kind="stable").index
    ob = (b if signed else b.abs()).sort_values(ascending=False, kind="stable").index
    for k in ks:
        if len(oa) >= k and len(ob) >= k:
            r[f"top{k}"] = len(set(oa[:k]) & set(ob[:k])) / k
    j = pd.concat([a, b], axis=1).fillna(0.0)
    r["pearson"] = float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]) if len(j) > 2 else np.nan
    sa = np.sign(j.iloc[:, 0]) * np.sign(j.iloc[:, 1])
    top = j.iloc[:, 0].abs().sort_values(ascending=False).index[:20]
    r["sign_agree_top20"] = float((sa.loc[top] > 0).mean())
    return r


def lists_table():
    rows = []
    for model in MODELS:
        for task in TASKS:
            d = D.task_dir(model, task)
            disc = json.loads(open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl").readline())
            T, ch = len(disc["input_ids"]), sorted(disc["changed_positions"])
            for unit, ks in (("neuron", (10, 100, 1000)), ("expert_position", (1, 5, 20, 50)), ("expert_all_positions", (1, 5, 20))):
                pa = ranking(d / f"score_zero/{unit}_ranking.json")
                pb = ranking(d / f"score_endpointB/{unit}_ranking.json")
                up = ranking(unpaired_dir(model, task) / f"score_unpaired_zero/{unit}_ranking.json")
                for name, x, y in (("paired A vs paired B", pa, pb), ("unpaired vs paired A", up, pa), ("unpaired vs paired B", up, pb)):
                    if x is None or y is None:
                        continue
                    r = dict(model=model, task=task, unit=unit, comparison=name, **list_compare(x, y, ks))
                    if name.startswith("unpaired") and unit != "expert_all_positions":
                        pos = np.array([k[1] for k in x.abs().sort_values(ascending=False).index[:20]])
                        r["unpaired_top20_before_change"] = float((pos < min(ch)).mean())
                        r["unpaired_top20_final"] = float((pos == T - 1).mean())
                        r["unpaired_top20_changed"] = float(np.isin(pos, ch).mean())
                        name = lambda k: "L{}P{}E{:03d}".format(*k[:3]) + (f"N{k[3]}" if len(k) > 3 else "")
                        r["unpaired_top1"] = name(x.abs().idxmax())
                        r["paired_top1"] = name(y.abs().idxmax())
                    rows.append(r)
    return pd.DataFrame(rows)


def md(df, floatfmt=".2f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join((f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else
                                      ("-" if isinstance(v, (float, np.floating)) else str(v))) for v in r.values) + " |")
    return "\n".join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = eval_table()
    ev.to_parquet(OUT / "a10_eval.parquet", index=False)
    ls = lists_table()
    ls.to_parquet(OUT / "a10_lists.parquet", index=False)
    L = ["# No counterfactual (Phase 10 A10)", "", "Generated by `scripts/relp_moe_p10_nocf_a10.py` (CPU). Held-out = validation + test pooled "
         "(80 pairs per task); values are ratios of means (protocol). keep = faithfulness, remove = completeness (ideal 0), "
         "denoise = rescue, noise = disruption. random = mean over three layer / position matched seeds.", ""]
    # 1. the ablation baseline (same paired list)
    p = ev[(ev.list == "paired") & (ev.ranking == "relp")]
    piv = p[p.budget.isin([5, 20, 50]) & p.intervention.isin(["keep", "remove"])].pivot_table(
        index=["model", "unit", "intervention", "budget"], columns="baseline", values="value", aggfunc="mean").reset_index()
    emp = p.groupby(["model", "baseline"]).empty_over_A.mean().unstack("baseline").reset_index()
    L += ["## 1. Same paired list, zero vs mean ablation (mean of the four SVA tasks)", "",
          "F(empty) / F(A): the clean margin left when every unit of the pool is ablated (zero q vs the calibration mean).", "",
          md(emp), "", md(piv), ""]
    # 2. lists
    if len(ls):
        agg = ls.groupby(["model", "unit", "comparison"]).mean(numeric_only=True).reset_index()
        L += ["## 2. Lists: endpoint A vs B, unpaired vs paired (mean of tasks)", "", md(agg), ""]
        if "unpaired_top1" in ls:
            t1 = ls[ls.comparison == "unpaired vs paired A"][["model", "task", "unit", "unpaired_top1", "paired_top1"]].dropna()
            L += ["### Top-1 unit (|score|): unpaired vs paired endpoint A", "", md(t1), ""]
    # 3. held-out comparison of the two lists
    u = ev[ev.ranking.isin(["relp", "random"]) & ev.budget.isin([5, 20, 100, 1000])]
    if (u.list == "unpaired").any():
        tab = u.pivot_table(index=["model", "unit", "baseline", "intervention", "budget"], columns=["list", "ranking"], values="value",
                            aggfunc="mean")
        tab.columns = [f"{a}/{b}" for a, b in tab.columns]
        L += ["## 3. Held-out tests of the unpaired list vs the paired list (mean of tasks)", "", md(tab.reset_index()), ""]
    TAB.write_text("\n".join(L) + "\n")
    print("\n".join(L[:80]))


if __name__ == "__main__":
    main()
