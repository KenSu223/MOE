"""Phase 10 A4 (CPU): cost against quality for every method, MoE vs dense, and which methods apply at which granularity.

Cost per discovery pair in forward-equivalent passes (FE), backward = 2 forward (stated assumption; docs/lit/ig_methods.md 1.6):
  RelP / gradient, one point           2 forward (A, B) + 1 backward                                   = 4
  path methods, 8 steps                9 points (B ... A, endpoints included), forward + backward each  = 27
    (RelP + input interpolation, gradient 8-step path with the router frozen, EAP-IG, IG-cond; one method per run)
  IG over the activations, N steps     per layer l and alpha: forward from l + backward to l = 3 (L - l) / L FE
                                       -> 2 + 3 N (L + 1) / 2   (N = 5 for Qwen3 / Mixtral-8x7B, 10 for OLMoE in our runs)
  exact patching, one unit at a time   2 + one forward per (layer, position, expert) unit routed at A or B at the patched
                                       positions (naive); with the clean prefix cached, each patch costs (L - l) / L FE
  nominate-then-patch (RelP top 50)    4 + 50 forwards
  Lu's layer-first order               2 + L whole-layer patches + one patch per routed expert at the final position
Measured seconds (secondary): scripts/relp_moe_p9_cmp_data.cost (run_meta of the runs that produced each method, per task of 300
pairs; layer-streamed engine, so the absolute numbers are not those of a resident model).
Quality: the A3 areas over the log share of routed units (results/relp_p10/metrics/combined.parquet).
Outputs: results/relp_p10/metrics/tradeoff.parquet, results/tables/relp_moe_p10_tradeoff.md, results/figures/relp_moe_p10_tradeoff.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relp_moe_p10_metrics_common as C  # noqa: E402
import relp_moe_p10_metrics_plot as P  # noqa: E402

plt = P.plt
SECONDS_KEY = {"exact_signed": "exact", "relp_signed": "relp", "grad_signed": "grad", "path_relp_signed": "path_relp",
               "path_grad_signed": "path_grad", "ig_inputs_std_signed": "ig_inputs_std", "ig_signed": "ig_inputs",
               "nom_relp_50": "nom_relp_50"}
ORDER = ("relp_signed", "grad_signed", "path_relp_signed", "path_grad_signed", "ig_inputs_std_signed", "ig_signed",
         "igact10_signed", "hybrid10_signed", "nom_relp_50", "exact_signed", "lu")


def fe(model):
    """Forward-equivalent passes per discovery pair, per method (mean over the model's tasks)."""
    L, k = C.ARCH[model]["L"], C.ARCH[model]["k"]
    out = {"relp_signed": 4.0, "grad_signed": 4.0, "path_relp_signed": 27.0, "path_grad_signed": 27.0, "ig_inputs_std_signed": 27.0,
           "ig_signed": 27.0}
    if any((C.cell_dir(model, t) / "p10_igact10/run_meta.json").exists() for t in C.TASKS):
        out["igact10_signed"] = out["hybrid10_signed"] = 2 + 3 * 10 * (L + 1) / 2     # one run gives both (two backward rules)
    naive, cached = [], []
    import pyarrow.dataset as ds
    for t in C.TASKS:
        fs = sorted((C.cell_dir(model, t) / "patch_full").glob("part_*.parquet"))
        if not fs:
            continue
        x = ds.dataset([str(p) for p in fs]).to_table(columns=["row", "layer"], filter=(ds.field("split") == "discovery") & (
            ds.field("direction") == "denoise") & (ds.field("kind") == "expert")).to_pandas()
        n = x.row.nunique()
        naive.append(len(x) / n)
        cached.append(((L - x.layer) / L).sum() / n)
    if naive:
        out["exact_signed"] = 2 + float(np.mean(naive))
        out["exact_cached"] = 2 + float(np.mean(cached))
        out["nom_relp_50"] = 4 + 50.0
    out["lu"] = 2 + L + L * k
    return out


def seconds(model):
    try:
        import relp_moe_p9_cmp_data as CD
    except Exception:          # noqa: BLE001
        return {}
    rows = []
    for t in C.TASKS:
        d = C.cell_dir(model, t)
        n = sum(1 for _ in open(C.ROOT / f"data/relp_sva/{model}_paper_v1/{t}/discovery.jsonl"))
        try:
            rows += CD.cost(model, t, {"n": n})
        except Exception as ex:  # noqa: BLE001
            print("seconds skipped", model, t, ex)
    if not rows:
        return {}
    s = pd.DataFrame(rows).groupby("method").seconds.mean()
    out = {k: float(s[v]) for k, v in SECONDS_KEY.items() if v in s.index}
    ia = []
    for t in C.TASKS:                                 # p10-methods' IG over the activations, 10 steps (per task of 300 pairs)
        f = C.cell_dir(model, t) / "p10_igact10/run_meta.json"
        if f.exists():
            m_ = json.loads(f.read_text())
            n = sum(1 for _ in open(C.ROOT / f"data/relp_sva/{model}_paper_v1/{t}/discovery.jsonl"))
            if m_.get("seconds") and m_.get("rows"):
                ia.append(m_["seconds"] * n / m_["rows"])
    if ia:
        out["igact10_signed"] = out["hybrid10_signed"] = float(np.mean(ia))
    return out


APPLICABILITY = [
    # method, expert (position-free), expert at a position, neuron, edge, cost, note
    ("Exact activation patching, one unit at a time", "applies (patch the expert wherever it is routed; X9)", "applies (our grid)",
     "applies, but one forward per neuron (~10^6 per pair): only verification of top lists", "path patching, one forward per edge",
     "U forwards per pair (U = routed units at the patched positions)",
     "bf16 noise floor (routing near-ties); misses effects that need several units at once"),
    ("Attribution patching (gradient, AtP; Nanda 2023, Syed et al. 2023)", "applies (sum over positions)", "applies", "applies (same backward)",
     "applies (EAP)", "2 fwd + 1 bwd", "router frozen: no credit for effects that travel through later expert choice"),
    ("AtP* (Kramar et al. 2024)", "applies", "applies", "applies", "applies",
     "AtP + QK fix (< 2 fwd) + GradDrop (L extra bwd)",
     "not run; the QK fix concerns attention query / key nodes only, so for expert or neuron units AtP* = AtP + GradDrop (guards against cancellation)"),
    ("RelP (Jafari et al. 2025; Arora et al. 2026)", "applies", "applies", "applies (the paper's unit)", "applies (RelP edges, Arora et al. 5.4)",
     "2 fwd + 1 bwd", "our MoE port freezes top-k set and routing weights (all relevance to the expert output), half rule inside the SiLU gate x up"),
    ("RelP + input interpolation (ours)", "applies", "applies", "applies", "applies", "(steps + 1) x (fwd + bwd)",
     "RelP's rules at every point of the input path"),
    ("IG over the inputs (EAP-IG standard form, Hanna et al. 2024; path-integral form = conductance)", "applies", "applies",
     "applies (not yet run at neuron level: X6)", "applies (EAP-IG edges)", "(steps + 1) x (fwd + bwd)",
     "the path crosses routing switches: we take the gradient through the routing weights with the top-k set recomputed per point"),
    ("IG over the activations (Marks et al. 2024; MIB EAP-IG-activations)", "applies", "applies", "applies (Arora et al.'s baseline)",
     "applies", "~ 3 N (L + 1) / 2 FE", "one interpolation per layer: cost grows with depth; our run: N = 5-10, 2 of 4 tasks in Qwen3 / Mixtral"),
    ("Edge-level EAP / EAP-IG (Syed et al. 2023; Hanna et al. 2024)", "edges between experts summed over positions", "applies: edge (expert, position) -> later (expert or head, position)",
     "neuron-to-neuron edges: storage O(neurons x downstream inputs)", "the native unit", "EAP 2 fwd + 1 bwd; EAP-IG x steps",
     "not run; with frozen routing, edges into unrouted experts are 0; all experts of a slot share one normed input, so their incoming edges differ only through each expert's own input gradient"),
    ("ACDC (Conmy et al. 2023)", "in principle", "in principle", "infeasible (millions of nodes)", "the native unit",
     "~ one forward per edge per threshold sweep", "not run: Qwen3 has ~10^5-10^6 expert-position edges per prompt; routing makes the graph input-dependent"),
    ("Attribution graphs with transcoders (Dunefsky et al. 2024; Ameisen et al. 2025)", "no (features replace experts)", "no",
     "replaced by transcoder features", "feature-to-feature edges", "training a (cross-layer) transcoder per MoE layer, then 1 bwd per target",
     "not run: no transcoders exist for these checkpoints; a layer transcoder would also absorb the router's choice"),
    ("SAE feature circuits (Marks et al. 2024)", "no (features)", "no", "replaced by SAE features", "feature edges (IG over activations)",
     "SAE training + IG-activations cost", "not run: no SAEs for these models; an SAE on the MoE output mixes the routed experts"),
    ("Lu et al.'s layer-first order", "layer then expert", "final position only", "no", "no", "L + L k forwards", "reference ordering"),
    ("Nominate-then-patch (RelP top N re-ranked by exact patches)", "applies", "applies", "applies", "no", "4 + N forwards",
     "adds nothing over RelP on SVA (Phase 9)"),
]


def main():
    comb = pd.read_parquet(C.OUT / "combined.parquet")
    scs = pd.read_parquet(C.OUT / "scores.parquet") if (C.OUT / "scores.parquet").exists() else None
    models = [m for m in C.MODELS if m in set(comb.model)]
    recs = []
    for model in models:
        f, s = fe(model), seconds(model)
        for meth in ORDER:
            if meth not in f:
                continue
            r = dict(model=model, moe=C.ARCH[model]["moe"], ranking=meth, FE=f[meth], seconds=s.get(meth, np.nan))
            if meth == "exact_signed":
                r["FE_cached"] = f.get("exact_cached")
            for c in ("CPR_rescue", "CPR_faithfulness", "CMD_faithfulness", "CPR_completeness", "H_fc", "H_3"):
                v = comb[(comb.model == model) & (comb.ranking == meth) & (comb.candidate == c)]
                r[c] = float(v.value.iat[0]) if len(v) else np.nan
            for c in ("A_R", "A_F", "A_N", "G", "H"):   # the review's log-K scores (scripts/relp_moe_p10_metrics_scores.py)
                v = scs[(scs.model == model) & (scs.ranking == meth) & (scs.score == c) & (scs.grid == "full")] if scs is not None else []
                r[c] = float(v.value.iat[0]) if len(v) else np.nan
            recs.append(r)
        print(model, flush=True)
    tr = pd.DataFrame(recs)
    tr.to_parquet(C.OUT / "tradeoff.parquet", index=False)

    lines = ["# Phase 10 A4: cost against quality, and which methods apply at which granularity", "",
             "Generated by scripts/relp_moe_p10_metrics_tradeoff.py. Cost = forward-equivalent passes (FE) per discovery pair with",
             "backward = 2 forward (assumption, stated as in docs/lit/ig_methods.md 1.6); seconds = measured per task of 300 pairs on",
             "the layer-streamed engine (secondary). Quality = A3 areas over the log share of routed units (10^-3 ... 1), SVA held-out,",
             "mean of 4 tasks; completeness area = 1 - value left (higher = better); CMD_faithfulness lower = better.", "",
             "## 1. Cost per method (FE per pair; exact: naive / with the clean prefix cached)", ""]
    c1 = tr.pivot_table(index="ranking", columns="model", values="FE").reindex(index=list(ORDER), columns=models)
    c1.columns = [C.ARCH[m]["short"] for m in c1.columns]
    c1.index = [C.METHOD[r][0] for r in c1.index]
    ex = tr[tr.ranking == "exact_signed"].set_index("model").FE_cached.reindex(models)
    lines += [C.md(c1, "{:,.0f}"), "", "Exact patching with the prefix cached: " +
              ", ".join(f"{C.ARCH[m]['short']} {v:,.0f}" for m, v in ex.items() if np.isfinite(v)) + " FE.", "",
              "Measured seconds per task (300 pairs):", ""]
    c2 = tr.pivot_table(index="ranking", columns="model", values="seconds").reindex(index=list(ORDER), columns=models)
    c2.columns = [C.ARCH[m]["short"] for m in c2.columns]
    c2.index = [C.METHOD[r][0] for r in c2.index]
    lines += [C.md(c2, "{:,.0f}"), ""]

    # 2. trade-off table: MoE mean vs dense mean
    q = ["A_R", "A_F", "A_N", "G", "H", "CPR_rescue", "CPR_faithfulness", "CMD_faithfulness", "CPR_completeness", "H_3"]
    # compare methods on the same models: only models where every method of ORDER exists (Mixtral-8x22B has no IG-act run)
    have = tr.dropna(subset=["CPR_rescue"]).groupby("model").ranking.nunique()
    common = [m for m in models if have.get(m, 0) == have.max()]
    left = [C.ARCH[m]["short"] for m in models if m not in common]
    tr_c = tr[tr.model.isin(common)]
    nm, nd = sum(C.ARCH[m]["moe"] for m in common), sum(not C.ARCH[m]["moe"] for m in common)
    g = tr_c.groupby(["ranking", "moe"])[["FE"] + q].mean().reset_index()
    g["family"] = np.where(g.moe, f"MoE ({nm})", f"dense ({nd})")
    t = g.pivot_table(index="ranking", columns="family", values=["FE"] + q)
    t = t.reindex([r for r in ORDER if r in t.index])
    t.columns = [f"{a} {b}" for a, b in t.columns]
    t = t[[f"{a} {b}" for a in ["FE"] + q for b in (f"MoE ({nm})", f"dense ({nd})") if f"{a} {b}" in t.columns]]
    t.index = [C.METHOD[r][1] for r in t.index]
    lines += ["## 2. Trade-off: cost against each test's area (mean over the MoE / dense models that have every method; "
              f"left out: {', '.join(left) or 'none'})", "",
              C.md(t.rename_axis("method")), ""]
    # quality per FE: best method within each cost class
    cls = {"one point (4 FE)": ("relp_signed", "grad_signed"),
           "input path (27 FE)": ("path_relp_signed", "path_grad_signed", "ig_inputs_std_signed", "ig_signed"),
           "activation path (250-740 FE)": ("igact10_signed", "hybrid10_signed"),
           "exhaustive (hundreds to thousands of FE)": ("exact_signed", "nom_relp_50")}
    rows = []
    for fam, sub in tr_c.groupby("moe"):
        for cname, ms in cls.items():
            s = sub[sub.ranking.isin(ms)].groupby("ranking")[q].mean()
            if s.empty:
                continue
            r = {"family": "MoE" if fam else "dense", "cost class": cname}
            for c in q:
                best = s[c].idxmin() if c.startswith("CMD") else s[c].idxmax()
                r[c] = f"{C.METHOD[best][1]} {s.loc[best, c]:.3f}"
            rows.append(r)
    lines += ["Best method within each cost class (mean over the family's models):", "",
              C.md(pd.DataFrame(rows).set_index(["family", "cost class"])), ""]

    # 3. applicability
    ap = pd.DataFrame(APPLICABILITY, columns=["method", "expert (position-free)", "expert at a position", "neuron", "edge",
                                              "cost per pair", "MoE note / why not run"])
    lines += ["## 3. Which methods apply at which granularity (MoE)", "",
              "'applies' = defined and computable with the same passes; what each needs or why it was not run in the last column.", "",
              C.md(ap.set_index("method")), ""]
    (C.TAB / "relp_moe_p10_tradeoff.md").write_text("\n".join(lines) + "\n")
    print("wrote", C.TAB / "relp_moe_p10_tradeoff.md")
    fig(tr_c, common)


SC = {"relp_signed": (P.PAL[0], "o"), "grad_signed": (P.PAL[1], "^"), "path_relp_signed": (P.PAL[0], "s"),
      "path_grad_signed": (P.PAL[1], "v"), "ig_inputs_std_signed": (P.PAL[5], "P"), "ig_signed": (P.PAL[5], "o"),
      "igact10_signed": (P.PAL[6], "X"), "hybrid10_signed": (P.PAL[6], "D"), "nom_relp_50": (P.PAL[0], "h"),
      "exact_signed": (P.BLACK, "D")}
JIT = {"relp_signed": 0.88, "grad_signed": 1.12, "path_relp_signed": 0.82, "path_grad_signed": 0.94, "ig_inputs_std_signed": 1.06,
       "ig_signed": 1.18, "igact10_signed": 0.93, "hybrid10_signed": 1.07, "nom_relp_50": 1.0, "exact_signed": 1.0}


def fig(tr, models):
    panels = [("CPR_rescue", "Rescue area (twin)"), ("CPR_faithfulness", "Faithfulness area (mean, keep)"),
              ("CPR_completeness", "Completeness area (1 - value left)"), ("H_3", "H_3 (harmonic mean of the three)")]
    fig_, axs = plt.subplots(2, 4, figsize=(19, 9), sharex=True)
    for r, (fam, fname) in enumerate(((True, "MoE (4 models)"), (False, "dense (3 models)"))):
        for ax, (c, title) in zip(axs[r], panels):
            for meth, (col, mk) in SC.items():
                s = tr[(tr.ranking == meth) & (tr.moe == fam)].dropna(subset=[c])
                if s.empty:
                    continue
                x = s.FE.mean() * JIT[meth]
                ax.scatter([x] * len(s), s[c], s=12, color=col, alpha=0.3, marker=mk, lw=0)
                ax.scatter(x, s[c].mean(), s=80, marker=mk, color=col, edgecolor=P.SURF, lw=1.0, zorder=4)
            ax.set_xscale("log")
            ax.set_title(f"{title}\n{fname}", fontsize=10)
            P.style_axes(ax)
            if r == 1:
                ax.set_xlabel("forward-equivalent passes per pair (log)")
        axs[r, 0].set_ylabel("area over the log share of routed units")
    hs = [plt.Line2D([], [], color=col, marker=mk, ls="none", ms=8) for col, mk in SC.values()]
    fig_.legend(hs, [C.METHOD[m][1] for m in SC], loc="lower center", ncol=9, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig_.suptitle("Cost against quality, SVA held-out (large = family mean, small = single models; x jittered within a cost class)",
                  fontsize=12, fontweight="bold")
    fig_.tight_layout(rect=(0, 0.03, 1, 0.96))
    P.save(fig_, C.FIG / "relp_moe_p10_tradeoff.png")


if __name__ == "__main__":
    main()
