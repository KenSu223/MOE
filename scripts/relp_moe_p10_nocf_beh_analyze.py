"""Phase 10 X7 part b analysis (CPU, p10-gran): behaviours without counterfactual pairs (code vs prose, German vs English).

Reads results/relp_p10/nocf/beh/<model>/{scan,calib,attr,eval} (scripts/relp_moe_p10_nocf_run.py) and writes
results/tables/relp_moe_p10_nocf_beh.md, results/figures/relp_moe_p10_nocf_beh.png, results/relp_p10/nocf/beh/summary.parquet.
  1. competence (share of windows whose target is the model's top-1 prediction) per corpus
  2. routing statistics (the literature's measure): per layer, the total-variation distance between a corpus' routing distribution
     and the other corpora's; the most specialised expert per corpus (frequency ratio)
  3. attribution vs routing lists: top-20 overlap of each attribution ranking with the routing-frequency and routing-specificity
     rankings; Spearman of the position-free attribution score with routing specificity over all experts
  4. causal test (dataset-mean ablation of the top-K position-free experts of a ranking built for corpus c): the share of the
     centred-logit margin lost on c's test windows (own) and on the other corpora's (other); specificity = own - other
Metric: F = logit(target) - mean_v logit(v) at the final position; removal share = 1 - (F_remove - F_empty) / (F - F_empty)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/relp_p10/nocf/beh"
TAB = ROOT / "results/tables/relp_moe_p10_nocf_beh.md"
FIG = ROOT / "results/figures/relp_moe_p10_nocf_beh.png"
MODELS = ("qwen3", "mixtral", "olmoe")
CORPORA = ("code", "en", "de")
RANKS = ("freq", "spec", "relp_zero", "grad_zero", "relp_resample", "grad_resample", "ig_mean", "relp_path_mean", "random")
LABEL = {"freq": "routing frequency", "spec": "routing specificity", "relp_zero": "RelP, zero baseline (unpaired)",
         "grad_zero": "gradient x activation, zero baseline", "relp_resample": "RelP, dataset-mean (resample) baseline",
         "grad_resample": "gradient, dataset-mean (resample) baseline", "ig_mean": "IG over the inputs (conductance), mean-embedding baseline",
         "relp_path_mean": "RelP + input interpolation, mean-embedding baseline", "random": "random (layer-matched)"}
ATTR_KEYS = {"relp_zero": "relp__zero__pf", "grad_zero": "grad__zero__pf", "relp_resample": "relp__resample__pf",
             "grad_resample": "grad__resample__pf", "ig_mean": "grad_rw__path__pf", "relp_path_mean": "relp__path__pf"}


def md(df, floatfmt=".2f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join((f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) and not np.isnan(v) else
                                      ("-" if isinstance(v, (float, np.floating)) else str(v))) for v in r.values) + " |")
    return "\n".join(out)


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def model_tables(model):
    d = BASE / model
    if not (d / "eval/run_meta.json").exists() or json.loads((d / "eval/run_meta.json").read_text()).get("status") != "complete":
        return None
    out = {}
    meta = json.loads((d / "scan/run_meta.json").read_text())
    out["competence"] = pd.DataFrame([dict(model=model, corpus=c, **v) for c, v in meta["selection"].items()])
    freq = torch.load(d / "eval/routing_freq.pt", weights_only=True)["freq"]
    L, E = freq["code"].shape
    k = float(freq["code"][0].sum())
    rows = []
    for c in CORPORA:
        oth = torch.stack([freq[o] for o in CORPORA if o != c]).mean(0)
        tv = 0.5 * (freq[c] / k - oth / k).abs().sum(1)                        # per layer, distributions normalised to 1
        eps = 0.01 * k / E
        ratio = (freq[c] + eps) / (oth + eps)
        top = int(torch.argmax(ratio * (freq[c] >= 0.5 * k / E)))            # most specialised expert among the not-rare ones
        rows.append(dict(model=model, corpus=c, tv_first3=float(tv[:3].mean()), tv_mid=float(tv[3:L - 3].mean()),
                         tv_last3=float(tv[L - 3:].mean()), tv_max_layer=int(tv.argmax()), tv_max=float(tv.max()),
                         top_spec_expert=f"L{top // E}E{top % E:03d}", top_spec_ratio=float(ratio.reshape(-1)[top]),
                         top_spec_freq=float(freq[c].reshape(-1)[top])))
    out["routing"] = pd.DataFrame(rows)
    # attribution vs routing lists
    rk = json.loads((d / "eval/rankings.json").read_text())
    lst = []
    for c in CORPORA:
        sc = np.load(d / f"attr/scores_{c}.npz")
        oth = torch.stack([freq[o] for o in CORPORA if o != c]).mean(0)
        spec = torch.log((freq[c] + 0.01 * k / E) / (oth + 0.01 * k / E)).reshape(-1).numpy()
        tops = {n: {tuple(x) for x in rk[f"{c}|{n}"][:20]} for n in RANKS if f"{c}|{n}" in rk}
        for n, key in ATTR_KEYS.items():
            a = sc[key].mean(0).reshape(-1)
            r = dict(model=model, corpus=c, ranking=n, top20_vs_freq=len(tops[n] & tops["freq"]) / 20,
                     top20_vs_spec=len(tops[n] & tops["spec"]) / 20, spearman_vs_spec=spearman(a, spec),
                     top20_vs_relp_zero=len(tops[n] & tops["relp_zero"]) / 20,
                     top20_layers=", ".join(str(lay) for lay in sorted({x[0] for x in rk[f"{c}|{n}"][:20]}))[:60])
            lst.append(r)
        Fv = sc["F"]
        lst.append(dict(model=model, corpus=c, ranking="F (metric at A / mean-emb input / zero input / resample)",
                        top20_layers=f"{Fv[:, -3].mean():.2f} / {Fv[:, 0].mean():.2f} / {Fv[:, -2].mean():.2f} / {Fv[:, -1].mean():.2f}"))
    out["lists"] = pd.DataFrame(lst)
    # causal test
    iv = pd.read_parquet(d / "eval/interventions.parquet")
    iv["target"] = iv.ranking.str.split("|").str[0]
    iv["name"] = iv.ranking.str.split("|").str[1]
    g = iv.groupby(["target", "name", "seed", "budget", "intervention", "corpus"])[["margin_A", "margin_empty", "margin"]].mean().reset_index()
    g["kept_share"] = (g.margin - g.margin_empty) / (g.margin_A - g.margin_empty)
    g = g.groupby(["target", "name", "budget", "intervention", "corpus"]).kept_share.mean().reset_index()
    g["own"] = g.target == g.corpus
    rem = g[g.intervention == "remove"].assign(lost=lambda x: 1 - x.kept_share)
    rr = rem.groupby(["target", "name", "budget", "own"]).lost.mean().unstack("own").rename(columns={True: "lost_own", False: "lost_other"})
    rr["specificity"] = rr.lost_own - rr.lost_other
    kp = g[(g.intervention == "keep") & g.own].set_index(["target", "name", "budget"]).kept_share.rename("keep_own")
    out["causal"] = rr.join(kp).reset_index().assign(model=model)
    return out


def figure(C):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [m for m in MODELS if (C.model == m).any()]
    cols = {"spec": ("#8a8a8a", "routing specificity"), "freq": ("#c3c2b7", "routing frequency"), "relp_zero": ("#eb6834", "RelP, zero"),
            "ig_mean": ("#2a78d6", "IG (conductance), mean emb."), "relp_resample": ("#1baf7a", "RelP, resample")}
    fig, axes = plt.subplots(len(models), len(CORPORA), figsize=(3.3 * len(CORPORA), 2.6 * len(models)), sharex=True, sharey=True, squeeze=False)
    for i, model in enumerate(models):
        for j, c in enumerate(CORPORA):
            ax = axes[i, j]
            s = C[(C.model == model) & (C.target == c)]
            for n, (col, lab) in cols.items():
                x = s[s.name == n].sort_values("budget")
                if len(x):
                    ax.plot(x.budget, x.lost_own, "-o", color=col, ms=3.5, lw=1.6, label=f"{lab}: own corpus")
                    ax.plot(x.budget, x.lost_other, "--", color=col, lw=1.0, label=f"{lab}: other corpora")
            r = s[s.name == "random"].sort_values("budget")
            if len(r):
                ax.plot(r.budget, r.lost_own, ":", color="#555555", lw=1.0, label="random: own corpus")
            ax.set_xscale("log")
            ax.axhline(0, color="#cccccc", lw=0.8)
            if i == 0:
                ax.set_title({"code": "code (Python)", "en": "English news", "de": "German news"}[c], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{model}\nmargin lost", fontsize=9)
            if i == len(models) - 1:
                ax.set_xlabel("experts removed (K)", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.suptitle("Dataset-mean ablation of the top-K position-free experts chosen for each corpus (solid: that corpus, dashed: the others)",
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0.1, 1, 0.96))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=140)


def main():
    parts = {m: model_tables(m) for m in MODELS}
    parts = {m: p for m, p in parts.items() if p}
    if not parts:
        print("no complete model yet")
        return
    cat = lambda key: pd.concat([p[key] for p in parts.values()], ignore_index=True)
    C = cat("causal")
    C.to_parquet(BASE / "summary.parquet", index=False)
    L = ["# Behaviours without counterfactual pairs (Phase 10 X7 part b)", "",
         "Generated by `scripts/relp_moe_p10_nocf_beh_analyze.py`. Corpora: Python (CPython 3.13 standard library), English and German",
         "news (WMT14 newstest2014, parallel). Windows of 24 tokens; target = the next token (contains a letter), kept when it is the model's",
         "top-1 prediction. Metric = centred logit of the target. Units = position-free experts.", "",
         "## 1. Competence and splits", "", md(cat("competence")), "",
         "## 2. Routing statistics (observational, the literature's measure)", "",
         "tv = total-variation distance between the corpus' per-layer routing distribution and the mean of the other two (0 = same routing,",
         "1 = disjoint); top_spec = the expert with the largest frequency ratio among experts routed at least half as often as uniform.", "",
         md(cat("routing")), "",
         "## 3. Attribution lists vs routing lists (per corpus)", "",
         "top20_vs_* = overlap of the attribution ranking's top-20 position-free experts with the routing-frequency / routing-specificity /",
         "unpaired-RelP top 20; spearman_vs_spec over all experts.", "", md(cat("lists")), "",
         "## 4. Causal test: dataset-mean ablation of the top-K experts chosen for a corpus", "",
         "lost_own / lost_other = share of the centred-logit margin lost on that corpus' test windows / on the other corpora's;",
         "specificity = own - other; keep_own = margin share left when ONLY the top K are kept (all other experts mean-ablated).", ""]
    t = C[C.budget.isin([5, 20, 50])].copy()
    t["name"] = t.name.map(lambda n: LABEL.get(n, n))
    L += [md(t[["model", "target", "name", "budget", "lost_own", "lost_other", "specificity", "keep_own"]]), ""]
    TAB.write_text("\n".join(L) + "\n")
    figure(C)
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
