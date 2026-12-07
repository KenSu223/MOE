#!/usr/bin/env python3
"""Phase 10 X1 (agent p10-x1): first table of mean-baseline keep / remove (faithfulness / completeness) on the non-SVA tasks.
CPU only (.venv-analysis). Reads every results/relp_p{8,9}/<model>/<task>/addback_kr/summary.parquet (complete runs only) and
writes results/relp_p10/x1/summary_all.parquet (all cells, split 'all' = validation + test) and prints markdown tables:
per model, mean over its tasks of the normalised keep / remove at K = 5 / 20 / 50, per ranking, unit = role (expert at a role
position) and whole expert, both baselines. The full analysis is agent p10-metrics' job."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen3", "mixtral", "olmoe", "qwen3_4b", "mistral7b")
LABEL = {"qwen3": "Qwen3-30B-A3B", "mixtral": "Mixtral-8x7B", "olmoe": "OLMoE", "qwen3_4b": "Qwen3-4B (dense)",
         "mistral7b": "Mistral-7B (dense)"}
RANK = [("exact_signed", "exact, signed"), ("relp_signed", "RelP, signed"), ("ig_signed", "IG inputs, signed"),
        ("exact", "exact |value|"), ("relp_B", "RelP |value|"), ("path_grad_rw", "IG inputs |value|"), ("grad", "gradient |value|"),
        ("path_relp", "RelP 8-step path |value|"), ("lu", "Lu order"), ("random", "random (3 seeds)")]
KS = (5, 20, 50)


def load():
    frames, cells = [], []
    for stage in ("relp_p8", "relp_p9"):
        for d in sorted((ROOT / "results" / stage).glob("*/*/addback_kr")):
            meta = d / "run_meta.json"
            if not (meta.exists() and json.loads(meta.read_text()).get("status") == "complete"):
                continue
            s = pd.read_parquet(d / "summary.parquet")
            s = s[s.split == "all"].copy()
            s["model"], s["task"] = d.parent.parent.name, d.parent.name
            frames.append(s)
            cells.append((d.parent.parent.name, d.parent.name))
    return pd.concat(frames, ignore_index=True), cells


def table(df, unit, baseline):
    d = df[(df.unit == unit) & (df.baseline == baseline) & df.budget.isin(KS)]
    d = d.groupby(["model", "task", "ranking", "budget", "intervention"]).normalized.mean().reset_index()   # random: mean of seeds
    g = d.groupby(["model", "ranking", "budget", "intervention"]).agg(v=("normalized", "mean"), n=("task", "nunique")).reset_index()
    lines = []
    models = [m for m in MODELS if m in set(g.model)]
    head = "| ranking | " + " | ".join(f"{LABEL[m]} K={k}" for m in models for k in KS) + " |"
    lines += [head, "|---|" + "---|" * (len(models) * len(KS))]
    for r, name in RANK:
        cells = []
        for m in models:
            for k in KS:
                x = g[(g.model == m) & (g.ranking == r) & (g.budget == k)]
                f = x[x.intervention == "keep"].v
                c = x[x.intervention == "remove"].v
                cells.append(f"{f.iloc[0]:.2f} / {c.iloc[0]:.2f}" if len(f) and len(c) else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    ntask = {m: int(g[g.model == m].n.max()) for m in models}
    return "\n".join(lines), ntask


SECTION = ROOT / "results/sections/relp_moe_p10_x1.md"
START, END = "<!-- X1 TABLES START (scripts/relp_moe_p10_x1_table.py) -->", "<!-- X1 TABLES END -->"


def main():
    from datetime import datetime, timezone
    df, cells = load()
    out = ROOT / "results/relp_p10/x1"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "summary_all.parquet", index=False)
    md = [f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')} from {len(cells)} complete cells: "
          + ", ".join(f"{m}/{t}" for m, t in cells) + ".", ""]
    for unit, uname in (("role", "expert at a role position (primary unit)"), ("all", "whole expert at every position")):
        for bl in ("cal_clean", "patch_batch"):
            t, nt = table(df, unit, bl)
            md += [f"**{uname}, baseline {bl}** (cells: faithfulness / completeness = keep / remove, normalised, mean over the "
                   f"model's tasks; tasks per model {nt})", "", t, ""]
    # baseline difference on identical labels (patch_batch - cal_clean)
    k = ["model", "task", "unit", "ranking", "seed", "budget", "intervention"]
    p = df.pivot_table(index=k, columns="baseline", values="normalized").dropna()
    if {"cal_clean", "patch_batch"} <= set(p.columns):
        p["diff"] = p.patch_batch - p.cal_clean
        q = p.reset_index()
        q = q[q.budget.isin(KS)]
        g = q.groupby(["model", "unit", "intervention"])["diff"].agg(mean="mean", mean_abs=lambda x: float(np.mean(np.abs(x))),
                                                                       max_abs=lambda x: float(np.max(np.abs(x))), n="size").reset_index()
        md += ["**Baseline difference** (patch_batch - cal_clean on labels that have both, K = 5 / 20 / 50, per task and label)", "",
               "| model | unit | test | mean | mean abs | max abs | n |", "|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            md.append(f"| {LABEL[r.model]} | {r.unit} | {'faithfulness' if r.intervention == 'keep' else 'completeness'} | "
                      f"{r.mean:+.3f} | {r.mean_abs:.3f} | {r.max_abs:.3f} | {r.n} |")
        md.append("")
    text = "\n".join(md)
    print(text)
    if SECTION.exists():
        s = SECTION.read_text()
        if START in s and END in s:
            s = s[:s.index(START) + len(START)] + "\n" + text + "\n" + s[s.index(END):]
        try:                                     # keep_cf / routing diagnostics block (scripts/relp_moe_p10_x1_diag.py)
            import importlib.util
            spec = importlib.util.spec_from_file_location("x1diag", ROOT / "scripts/relp_moe_p10_x1_diag.py")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ks, ke = "<!-- KCF TABLES START (scripts/relp_moe_p10_x1_diag.py) -->", "<!-- KCF TABLES END -->"
            if ks in s and ke in s:
                s = s[:s.index(ks) + len(ks)] + "\n" + mod.markdown() + "\n" + s[s.index(ke):]
        except Exception as e:                   # noqa: BLE001 (the X1 tables must not depend on it)
            print(f"kcf block not refreshed: {e}")
        SECTION.write_text(s)


if __name__ == "__main__":
    sys.exit(main())
