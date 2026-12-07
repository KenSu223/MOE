#!/usr/bin/env python3
"""Phase 10 X1 follow-up (coordinator, 2026-11-24): routing under the faithfulness tests on SVA. CPU only (.venv-analysis).
Reads results/relp_sva_moe/<model>/paper/<task>/p10_kcf/diag.parquet (scripts/relp_moe_p10_x1_kcf.py) and the keep_cf rows,
and prints (and writes results/relp_p10/x1/diag_summary.parquet):
  * per model x intervention x ranking x K (mean over the 4 tasks): normalised margin ((m - m_empty) / (m_A - m_empty), ratio of
    means per task), share of counted (layer, position) sites whose top-k set switched, lost routing mass per site;
  * the same for the all-mean ('empty') and all-twin ('empty_cf') runs;
  * per row: Spearman correlation of keep's normalised margin with its switch share, pooled per model;
  * by layer thirds: switch share under keep at K = 20;
  * check: keep / remove margins here vs the Phase-9 add-back's (same labels, same rows; different batches) -> max |diff|."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("qwen3", "mixtral", "mixtral22", "olmoe", "qwen3_4b", "mistral7b", "llama31_8b")
TASKS = ("simple", "nounpp", "rc", "within_rc")


def load():
    out = []
    for k in MODELS:
        for t in TASKS:
            d = ROOT / f"results/relp_sva_moe/{k}/paper/{t}/p10_kcf"
            if (d / "diag.parquet").exists():
                x = pd.read_parquet(d / "diag.parquet")
                x["model"], x["task"] = k, t
                out.append(x)
    return pd.concat(out, ignore_index=True) if out else None


def main():
    (ROOT / "results/relp_p10/x1").mkdir(parents=True, exist_ok=True)
    compare_tests()
    df = load()
    if df is None:
        print("no diag.parquet yet")
        return
    df["switch_share"] = df.switches / df.sites.clip(lower=1)
    df["lost_per_site"] = df.lost_mass / df.sites.clip(lower=1)
    g = df.groupby(["model", "task", "intervention", "ranking", "budget"]).agg(
        m=("margin", "mean"), a=("margin_A", "mean"), e=("margin_empty", "mean"), sw=("switch_share", "mean"),
        lo=("lost_per_site", "mean"), n=("row_id", "size")).reset_index()
    g["norm"] = (g.m - g.e) / (g.a - g.e)
    s = g.groupby(["model", "intervention", "ranking", "budget"]).agg(norm=("norm", "mean"), switch_share=("sw", "mean"),
                                                                     lost_per_site=("lo", "mean"), tasks=("task", "nunique")).reset_index()
    out = ROOT / "results/relp_p10/x1"
    out.mkdir(parents=True, exist_ok=True)
    s.to_parquet(out / "diag_summary.parquet", index=False)
    pd.set_option("display.width", 200)
    for k in [m for m in MODELS if m in set(s.model)]:
        x = s[s.model == k]
        print(f"\n== {k} ({int(x.tasks.max())} tasks)")
        print(x[x.ranking.isin(["empty", "empty_cf"])][["intervention", "switch_share", "lost_per_site"]].round(3).to_string(index=False))
        y = x[x.ranking.isin(["exact_signed", "relp_signed", "ig_signed", "random"])]
        print(y.pivot_table(index=["ranking", "budget"], columns="intervention", values=["norm", "switch_share", "lost_per_site"]).round(3).to_string())
    # per row: does keep's value track the switching?
    kp = df[df.intervention == "keep"].copy()
    kp["norm_row"] = (kp.margin - kp.margin_empty) / (kp.margin_A - kp.margin_empty).where((kp.margin_A - kp.margin_empty).abs() > 1e-3)
    print("\nSpearman(keep normalised margin per row, switch share) per model:")
    for k, x in kp.groupby("model"):
        x = x.dropna(subset=["norm_row"])
        print(f"  {k}: {x.norm_row.rank().corr(x.switch_share.rank()):.3f} (n {len(x)})")
    # by layer thirds, keep at K = 20, signed rankings
    print("\nswitch share by layer third, keep, K = 20, signed rankings (mean over rows / tasks):")
    for k, x in df[(df.intervention == "keep") & (df.budget == 20) & df.ranking.str.endswith("signed")].groupby("model"):
        sw = np.stack(x.switch_by_layer.values)
        si = np.stack(x.sites_by_layer.values).clip(min=1)
        L = sw.shape[1]
        thirds = [slice(0, L // 3), slice(L // 3, 2 * L // 3), slice(2 * L // 3, L)]
        print(f"  {k}: " + " / ".join(f"{(sw[:, t].sum(1) / si[:, t].sum(1)).mean():.3f}" for t in thirds))
    # check against the Phase-9 add-back (keep / remove, same labels, same rows)
    print("\ncheck vs p9_addback keep / remove (max |margin difference| over matching rows):")
    for (k, t), x in df[df.intervention.isin(["keep", "remove"])].groupby(["model", "task"]):
        f = ROOT / f"results/relp_sva_moe/{k}/paper/{t}/p9_addback/interventions.parquet"
        if not f.exists():
            continue
        p9 = pd.read_parquet(f, columns=["row_id", "ranking", "seed", "budget", "intervention", "margin", "margin_empty"])
        mm = x.merge(p9, on=["row_id", "ranking", "seed", "budget", "intervention"], suffixes=("", "_p9"))
        print(f"  {k}/{t}: n {len(mm)}, max |d margin| {np.abs(mm.margin - mm.margin_p9).max():.4f}, "
              f"median {np.median(np.abs(mm.margin - mm.margin_p9)):.4f}, max |d empty| {np.abs(mm.margin_empty - mm.margin_empty_p9).max():.4f}")


def ratio(d, kind):
    """Normalised value per task of interventions in d (ratio of means): rescue (denoise) (m - B) / (A - B), disruption
    (noise) (A - m) / (A - B), others (m - empty) / (A - empty)."""
    m, a, b = d.margin.mean(), d.margin_A.mean(), d.margin_B.mean()
    if kind == "denoise":
        return (m - b) / (a - b)
    if kind == "noise":
        return (a - m) / (a - b)
    e = d.margin_empty.mean()
    return (m - e) / (a - e)


def compare_tests(ks=(5, 20, 50), rankings=("exact_signed", "relp_signed", "ig_signed")):
    """Per model, mean over tasks, same labels and held-out rows (validation + test): rescue | keep (mean) | keep_cf | disruption
    | remove (mean). SVA: p9_addback + p10_kcf (unit expert-position); non-SVA: addback (rescue / disruption), addback_kr
    (cal_clean keep / remove), p10_kcf (role units)."""
    rows = []
    for k in MODELS:
        for t in TASKS:
            b = ROOT / f"results/relp_sva_moe/{k}/paper/{t}"
            if not (b / "p10_kcf/run_meta.json").exists() or json.loads((b / "p10_kcf/run_meta.json").read_text()).get("status") != "complete":
                continue
            p9 = pd.read_parquet(b / "p9_addback/interventions.parquet")
            kc = pd.read_parquet(b / "p10_kcf/interventions.parquet")
            for r in rankings:
                for kk in ks:
                    x = {"family": "SVA", "model": k, "task": t, "ranking": r, "budget": kk}
                    for kind in ("denoise", "keep", "noise", "remove"):
                        d = p9[(p9.ranking == r) & (p9.budget == kk) & (p9.intervention == kind)]
                        x[kind] = ratio(d, kind) if len(d) else np.nan
                    d = kc[(kc.ranking == r) & (kc.budget == kk) & (kc.intervention == "keep_cf")]
                    x["keep_cf"] = ratio(d, "keep_cf") if len(d) else np.nan
                    rows.append(x)
    for stage in ("relp_p8", "relp_p9"):
        for d_ in sorted((ROOT / "results" / stage).glob("*/*/p10_kcf/run_meta.json")):
            if json.loads(d_.read_text()).get("status") != "complete":
                continue
            b = d_.parent.parent
            k, t = b.parent.name, b.name
            rb = b / ("p9_addback" if stage == "relp_p8" else "addback")
            if not (b / "addback_kr/summary.parquet").exists():
                continue
            ab = pd.read_parquet(rb / "interventions.parquet")
            kr = pd.read_parquet(b / "addback_kr/interventions.parquet")
            kc = pd.read_parquet(b / "p10_kcf/interventions.parquet")
            for r in rankings:
                for kk in ks:
                    x = {"family": "other", "model": k, "task": t, "ranking": r, "budget": kk}
                    for kind in ("denoise", "noise"):
                        d = ab[(ab.unit == "role") & (ab.ranking == r) & (ab.budget == kk) & (ab.intervention == kind)]
                        x[kind] = ratio(d, kind) if len(d) else np.nan
                    for kind in ("keep", "remove"):
                        d = kr[(kr.unit == "role") & (kr.baseline == "cal_clean") & (kr.ranking == r) & (kr.budget == kk) & (kr.intervention == kind)]
                        x[kind] = ratio(d, kind) if len(d) else np.nan
                    d = kc[(kc.unit == "role") & (kc.ranking == r) & (kc.budget == kk) & (kc.intervention == "keep_cf")]
                    x["keep_cf"] = ratio(d, "keep_cf") if len(d) else np.nan
                    rows.append(x)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_parquet(ROOT / "results/relp_p10/x1/tests_2x2.parquet", index=False)
    g = df.groupby(["family", "model", "budget"])[["denoise", "keep", "keep_cf", "noise", "remove"]].mean()
    g["tasks"] = df.groupby(["family", "model", "budget"]).task.nunique()
    print("\nrescue | keep (mean) | keep_cf (twin, rest frozen) | disruption | remove (mean); mean over tasks and the signed rankings")
    print(g.round(3).to_string())
    return g


def markdown() -> str:
    """Markdown block for results/sections/relp_moe_p10_x1.md (refreshed by scripts/relp_moe_p10_x1_table.py)."""
    import contextlib
    import io
    lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        g = compare_tests()
    if g is not None:
        g = g.reset_index()
        lines += ["**The 2 x 2 on the same labels and rows** (normalised, mean over the model's tasks and the three signed rankings; "
                  "SVA = expert-positions on validation + test, other = role units):", "",
                  "| family | model | K | rescue (twin, rest live) | keep (mean, rest frozen) | keep_cf (twin, rest frozen) | "
                  "disruption (twin, set replaced) | remove (mean, set replaced) | tasks |", "|---|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| {r.family} | {r.model} | {r.budget} | {r.denoise:.3f} | {r.keep:.3f} | {r.keep_cf:.3f} | {r.noise:.3f} | "
                         f"{r.remove:.3f} | {r.tasks} |")
        lines.append("")
    df = load()
    if df is None:
        return "\n".join(lines)
    df["switch_share"] = df.switches / df.sites.clip(lower=1)
    df["lost_per_site"] = df.lost_mass / df.sites.clip(lower=1)
    gg = df.groupby(["model", "task", "intervention", "ranking", "budget"]).agg(
        m=("margin", "mean"), a=("margin_A", "mean"), e=("margin_empty", "mean"), sw=("switch_share", "mean"),
        lo=("lost_per_site", "mean")).reset_index()
    gg["norm"] = (gg.m - gg.e) / (gg.a - gg.e)
    gg["grp"] = np.where(gg.ranking.str.endswith("signed"), "signed", gg.ranking)
    t = gg[gg.grp.isin(["signed", "random", "empty", "empty_cf"])].groupby(["model", "grp", "intervention", "budget"]).agg(
        norm=("norm", "mean"), sw=("sw", "mean"), lo=("lo", "mean"), tasks=("task", "nunique")).reset_index()
    lines += ["**Routing under the tests** (SVA validation pairs; switch = share of counted (layer, position) sites whose top-k set "
              "differs from the unablated run; lost = routing-weight mass per site that left the experts routed in the unablated run; "
              "'all units' rows = every unit at the mean (keep / remove) or at B (keep_cf); signed = mean of the three signed rankings):", "",
              "| model | set | K | keep: value / switch / lost | keep_cf: value / switch / lost | remove: value / switch / lost | tasks |",
              "|---|---|---|---|---|---|---|"]
    for k in [m for m in MODELS if m in set(t.model)]:
        x = t[t.model == k]
        e = x[x.grp == "empty"]
        ec = x[x.grp == "empty_cf"]
        if len(e) and len(ec):
            lines.append(f"| {k} | all units | - | 0 / {e.sw.iloc[0]:.2f} / {e.lo.iloc[0]:.3f} | 0 / {ec.sw.iloc[0]:.2f} / {ec.lo.iloc[0]:.3f} | "
                         f"- | {int(e.tasks.iloc[0])} |")
        for grp in ("signed", "random"):
            for kk in (20, 50, 200):
                y = x[(x.grp == grp) & (x.budget == kk)]
                if not len(y):
                    continue
                c = {iv: y[y.intervention == iv] for iv in ("keep", "keep_cf", "remove")}
                f = lambda z: f"{z.norm.iloc[0]:.2f} / {z.sw.iloc[0]:.2f} / {z.lo.iloc[0]:.3f}" if len(z) else "-"
                lines.append(f"| {k} | {grp} | {kk} | {f(c['keep'])} | {f(c['keep_cf'])} | {f(c['remove'])} | {int(y.tasks.max())} |")
    kp = df[df.intervention == "keep"].copy()
    den = (kp.margin_A - kp.margin_empty)
    kp["norm_row"] = (kp.margin - kp.margin_empty) / den.where(den.abs() > 1e-3)
    cors = []
    for k, x in kp.groupby("model"):
        x = x.dropna(subset=["norm_row"])
        cors.append(f"{k} {x.norm_row.rank().corr(x.switch_share.rank()):.2f}")
    lines += ["", "Per row, Spearman(keep value, switch share): " + ", ".join(cors) + "."]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
