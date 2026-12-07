"""Phase 10 A1-A4 data (CPU): every held-out add-back curve with its unit counts, plus the single-unit tables.

Outputs (results/relp_p10/metrics/):
  curves.parquet        one row per (model, task, source, unit, baseline, ranking, budget, intervention): value (ratio of means over
                        the 80 held-out rows, validation + test; random = mean of its 3 seeds), K (units in the set), and the set's
                        size as a fraction: frac_all = K / all units of the prompt (L x non-special positions x E [x I]);
                        frac_routed = mean over held-out rows of |set AND routed at A or B| / |routed at A or B| (the units the pair
                        uses); frac_routedA likewise with A's routing; slot statistics of the set (expert-position level):
                        n_slots = distinct (layer, position) slots, slot_cover = mean over rows of the share of A-routed slots whose
                        routed experts are ALL in the set, final_cover = share of A-routed units at the final position in the set.
  denoms.parquet        per cell: L, T, non-special positions, E, k, I, all units, routed units per row (pair / A), eligible units,
                        neuron counts.
  single_units.parquet  budget-1 rows: the top unit of every ranking with its value under the four tests, its site and its
                        held-out single-unit swap effects from the exhaustive grid (patch_full).
  top_units.parquet     the top 50 units of every ranking (rankings.json) with site, rank and held-out single-unit rescue /
                        disruption from patch_full (normalised by the held-out mean A - B).
  signed_check.parquet  per cell and |value| ranking: rank of its first unit with a negative method score (cmp_units.parquet).
Random sets for frac_routed: re-drawn here (same rule: RelP's layer / position counts, uniform among eligible units; eligibility
derived from the discovery routes, which matches the runs' support to within 0.3 %), 3 draws averaged.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relp_moe_p10_metrics_common as C  # noqa: E402


def fractions(model, task, held_rows, rankings, budgets_by_ranking, n_el):
    """Per (ranking, budget): K, frac_all, frac_routed, frac_routedA and slot statistics."""
    i = C.task_info(model, task)
    L, T, E = i["L"], i["T"], i["E"]
    den = C.denominators(model, task, held_rows)
    out = []
    pool = np.zeros(T, bool)
    pool[i["pool"]] = True

    def stats(flags):                     # flags: bool [n_sets, L*T*E]
        r = dict(frac_all=flags.sum(1) / den["all"])
        if den["rpair"] is None:          # dense without routes: every unit is routed in every row
            k = flags.sum(1).astype(float)
            r.update(frac_routed=k / den["routed"].mean(), frac_routedA=k / den["routed_A"].mean())
        else:
            rp, ra = den["rpair"].astype(np.float32), den["ra"].astype(np.float32)
            f = flags.astype(np.float32)
            r["frac_routed"] = ((f @ rp.T) / den["routed"][None]).mean(1)
            r["frac_routedA"] = ((f @ ra.T) / den["routed_A"][None]).mean(1)
        # slot statistics (A routing; a dense slot = its one MLP)
        f4 = flags.reshape(len(flags), L, T, E)
        r["n_slots"] = f4.any(-1).sum((1, 2))
        if den["ra"] is None:
            r["slot_cover"] = f4.any(-1)[:, :, pool].mean((1, 2))
            r["final_cover"] = f4[:, :, i["final"]].any(-1).mean(1)
        else:
            ra4 = den["ra"].reshape(-1, L, T, E)
            nsl = L * len(i["pool"])
            sc, fc = [], []
            for fl in f4:
                miss = (ra4 & ~fl[None]).any(-1)                       # [rows, L, T] slot has a routed expert outside the set
                sc.append(((~miss)[:, :, pool].sum((1, 2)) / nsl).mean())
                fin = ra4[:, :, i["final"]]
                fc.append(((fin & fl[None, :, i["final"]]).sum((1, 2)) / fin.sum((1, 2))).mean())
            r["slot_cover"], r["final_cover"] = np.array(sc), np.array(fc)
        return r

    elig = den["elig"] if den["elig"] is not None else np.tile(np.repeat(pool, E), L)
    for name, order in rankings.items():
        bs = [b for b in budgets_by_ranking.get(name, []) if b <= len(order)]
        if not bs:
            continue
        flags = C.flags_of([order[:b] for b in bs], model, task)
        s = stats(flags)
        for j, b in enumerate(bs):
            out.append(dict(ranking=name, budget=b, K=b, **{k_: float(v[j]) for k_, v in s.items()}))
    # 'all' = every eligible unit
    s = stats(elig[None])
    out.append(dict(ranking="all", budget=n_el, K=n_el, **{k_: float(v[0]) for k_, v in s.items()}))
    # random: RelP's (endpoint A, |value|) layer / position counts, uniform among eligible units there; 3 draws
    if "relp" in rankings and "random" in budgets_by_ranking:
        rng = np.random.default_rng(0)
        el = elig.reshape(L, T, E)
        for b in budgets_by_ranking["random"]:
            if b > len(rankings["relp"]):
                continue
            l, p, _ = C.decode(rankings["relp"][:b], model, task)
            draws = []
            for _ in range(3):
                fl = np.zeros((L, T, E), bool)
                for (ll, pp), cnt in pd.Series(list(zip(l, p))).value_counts().items():
                    cand = np.where(el[ll, pp])[0]
                    fl[ll, pp, rng.choice(cand, min(cnt, len(cand)), replace=False)] = True
                draws.append(fl.reshape(-1))
            s = stats(np.stack(draws))
            out.append(dict(ranking="random", budget=b, K=b, **{k_: float(np.mean(v)) for k_, v in s.items()}))
    return pd.DataFrame(out)


def neuron_fractions(model, task, held_rows, budgets, coords=None):
    """Neuron level. coords: {ranking: int [n, 4] (l, t, e, i)}; default = RelP's protocol top-1000 (score_mean/neuron_ranking.json).
    A ranking named 'random*' gets the expected routed share of random eligible neurons at the first non-random ranking's
    (layer, position) counts."""
    i = C.task_info(model, task)
    L, T, E, I = i["L"], i["T"], i["E"], i["I"]
    if coords is None:
        f = C.cell_dir(model, task) / "score_mean/neuron_ranking.json"
        if not f.exists():
            return pd.DataFrame()
        co = np.array([r["coordinate"] for r in json.loads(f.read_text())])
        coords = {"relp": co, "random": co}
    den = C.denominators(model, task, held_rows)
    nall = den["all"] * I
    out = []
    ref = next((v for k_, v in coords.items() if not k_.startswith("random")), None)
    for name, co in coords.items():
        for b in budgets:
            if b > len(co):
                continue
            c = (ref if name.startswith("random") else co)[:b]
            unit = (c[:, 0] * T + c[:, 1]) * E + c[:, 2]
            r = dict(ranking=name, budget=b, K=b, frac_all=b / nall)
            if den["rpair"] is None:
                r["frac_routed"] = r["frac_routedA"] = b / (den["routed"].mean() * I)
            elif name.startswith("random"):
                el = den["elig"].reshape(L, T, E)
                rp = den["rpair"].reshape(-1, L, T, E)
                exp_n = np.zeros(rp.shape[0])
                for (ll, pp), n_ in pd.Series(list(zip(c[:, 0], c[:, 1]))).value_counts().items():
                    exp_n += n_ * (rp[:, ll, pp] & el[ll, pp]).sum(1) / max(int(el[ll, pp].sum()), 1)
                r["frac_routed"] = r["frac_routedA"] = float((exp_n / (den["routed"] * I)).mean())
            else:
                r["frac_routed"] = float((den["rpair"][:, unit].sum(1) / (den["routed"] * I)).mean())
                r["frac_routedA"] = float((den["ra"][:, unit].sum(1) / (den["routed_A"] * I)).mean())
            if not name.startswith("random"):
                r.update(n_units=int(len(np.unique(unit))), n_slots=int(len(np.unique(c[:, 0] * T + c[:, 1]))))
            out.append(r)
    return pd.DataFrame(out)


def heldout_single(model, task):
    """Held-out (validation + test) single-unit swap effects from the exhaustive grid, normalised by mean(A - B)."""
    d = C.cell_dir(model, task) / "patch_full"
    fs = sorted(d.glob("part_*.parquet"))
    if not fs:
        return None
    import pyarrow.dataset as ds
    f = (ds.field("split") != "discovery") & (ds.field("kind") == "expert")
    t = ds.dataset([str(x) for x in fs]).to_table(columns=["row_id", "direction", "layer", "pos", "expert", "effect"],
                                                    filter=f).to_pandas()
    pos = ds.dataset([str(x) for x in fs]).to_table(columns=["row_id", "margin_A", "margin_B"],
                                                    filter=(ds.field("split") != "discovery") & (ds.field("kind") == "position")
                                                    ).to_pandas().drop_duplicates("row_id")
    n = len(pos)
    den = float((pos.margin_A - pos.margin_B).mean())
    g = t.groupby(["direction", "layer", "pos", "expert"]).effect
    s = (g.sum() / n / den).rename("v").reset_index()
    se = (np.sqrt((t.assign(e2=t.effect ** 2).groupby(["direction", "layer", "pos", "expert"]).e2.sum() / n
                   - (g.sum() / n) ** 2).clip(lower=0) / (n - 1)) / abs(den)).rename("se").reset_index()
    s = s.merge(se, on=["direction", "layer", "pos", "expert"])
    w = s.pivot_table(index=["layer", "pos", "expert"], columns="direction", values=["v", "se"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.rename(columns={"v_denoise": "single_rescue", "v_noise": "single_disruption", "se_denoise": "single_rescue_se",
                          "se_noise": "single_disruption_se"})
    return w, n


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    curves, denoms, singles, tops, signed = [], [], [], [], []
    units = pd.read_parquet(C.ROOT / "results/relp_p9/analysis/cmp_units.parquet") \
        if (C.ROOT / "results/relp_p9/analysis/cmp_units.parquet").exists() else None
    score_col = {"relp_B": "relp", "relp": "relp", "grad": "grad", "path_relp": "path_relp", "path_grad": "path_grad",
                 "ig_inputs": "ig_inputs", "ig_inputs_std": "ig_inputs_std", "ig_act": "ig_act", "exact": "exact"}
    for model, task in C.cells():
        i = C.task_info(model, task)
        # ---- expert-position add-backs: every complete run of the cell (Phase 9 + p10-methods), names made unique
        held = None
        mc = C.MergedCell(model, task, "expert_position")
        if mc:
            held = mc.rows.row_id.tolist()
            lg = mc.long()
            rk = mc.rankings
            n_el = int(lg[lg.ranking == "all"].budget.max()) if (lg.ranking == "all").any() else None
            bb = lg.groupby("ranking").budget.unique().map(lambda x: sorted(int(v) for v in x)).to_dict()
            fr = fractions(model, task, held, rk, {k_: v for k_, v in bb.items() if k_ != "all" and (k_ in rk or k_ == "random")}, n_el)
            lg = lg.merge(fr, on=["ranking", "budget"], how="left")
            lg["baseline"] = "mean_q_routed"
            curves.append(lg)
            # budget-1 table: the top unit of every ranking
            b1 = lg[lg.budget == 1].pivot_table(index="ranking", columns="intervention", values="value")
            hs = heldout_single(model, task)
            for name, order in rk.items():
                if name not in b1.index or "@" in name:
                    continue
                l, p, e = (int(x[0]) for x in C.decode(order[:1], model, task))
                r = dict(model=model, task=task, ranking=name, layer=l, pos=p, expert=e,
                         site=str(C.site(model, task, [l], [p])[0]), **{f"b1_{k_}": float(b1.loc[name, k_]) for k_ in b1.columns})
                if hs is not None and (l, p, e) in hs[0].index:
                    r.update(hs[0].loc[(l, p, e)].to_dict())
                singles.append(r)
            # top 50 of every ranking, with the held-out single-unit effects
            for name, order in rk.items():
                if name.startswith("nom_") or "@" in name:
                    continue
                l, p, e = C.decode(order[:50], model, task)
                t = pd.DataFrame(dict(model=model, task=task, ranking=name, rank=np.arange(1, len(l) + 1), layer=l, pos=p,
                                      expert=e, site=C.site(model, task, l, p)))
                if hs is not None:
                    t = t.merge(hs[0].reset_index(), on=["layer", "pos", "expert"], how="left")
                    for c_ in ("single_rescue", "single_disruption"):     # units outside the grid's positions: no swap effect
                        t[c_] = t[c_].fillna(0.0)
                tops.append(t)
            # first negative unit of each |value| ranking
            uu = units[(units.model == model) & (units.task == task)] if units is not None else pd.DataFrame()
            if uu.empty:                      # model added after the Phase-9 comparison table (e.g. Llama): same loader
                try:
                    import relp_moe_p9_cmp_data as CD
                    uu = CD.units(model, task)[0]
                except Exception as ex:       # noqa: BLE001
                    print("signed check skipped:", model, task, ex)
                    uu = pd.DataFrame()
            if not uu.empty:
                uu = uu.set_index(["layer", "pos", "expert"])
                for name, col in score_col.items():
                    if name not in rk or col not in uu.columns or uu[col].isna().all():
                        continue
                    l, p, e = C.decode(rk[name], model, task)
                    signed.append(dict(model=model, task=task, ranking=name,
                                       first_negative=C.first_negative_rank(uu[col], list(zip(l, p, e)))))
        # ---- neuron-level protocol curves (RelP endpoint A, |value|; mean and zero baselines)
        for base, paths in C.neuron_paths(model, task):
            cell = C.load_neuron_cell(model, task, base, paths)
            lg = cell.long()
            nf = neuron_fractions(model, task, cell.rows.row_id.tolist(), sorted(lg.budget.unique()))
            if not nf.empty:
                lg = lg.merge(nf, on=["ranking", "budget"], how="left")
            lg["baseline"] = base
            curves.append(lg)
        # ---- neuron-level add-backs of other methods (p10-methods X6: p10_naddback; mean baseline)
        mn = C.MergedCell(model, task, "neuron")
        if mn:
            lg = mn.long()
            sh = (C.task_info(model, task)["L"], C.task_info(model, task)["T"], C.task_info(model, task)["E"],
                  C.task_info(model, task)["I"])
            coords = {k_: np.stack(np.unravel_index(np.asarray(v, dtype=np.int64), sh), 1) for k_, v in mn.rankings.items()}
            if "random" in set(lg.ranking):
                ref = "relp_B_signed" if "relp_B_signed" in coords else next(iter(coords))
                coords = {"random": coords[ref], **coords}
            nf = neuron_fractions(model, task, mn.rows.row_id.tolist(), sorted(lg.budget.unique()), coords)
            lg = lg.merge(nf, on=["ranking", "budget"], how="left") if not nf.empty else lg
            lg["ranking"] = np.where(lg.ranking.isin(["relp", "random"]), lg.ranking + "@" + lg.source, lg.ranking)
            lg["baseline"] = "mean_q_routed"
            curves.append(lg)
        if held is not None:
            den = C.denominators(model, task, held)
            denoms.append(dict(model=model, task=task, L=i["L"], T=i["T"], T_ns=i["T_ns"], E=i["E"], k=i["k"], I=i["I"],
                               moe=i["moe"], all_units=den["all"], routed_pair=float(den["routed"].mean()),
                               routed_A=float(den["routed_A"].mean()), eligible=C.eligible_count(model, task),
                               slots=i["L"] * i["T_ns"], all_neurons=den["all"] * i["I"],
                               routed_neurons=float(den["routed"].mean()) * i["I"]))
        print(model, task, "done", flush=True)
    cv = pd.concat(curves, ignore_index=True)
    cv["moe"] = cv.model.map(lambda m: C.ARCH[m]["moe"])
    cv.to_parquet(C.OUT / "curves.parquet", index=False)
    pd.DataFrame(denoms).to_parquet(C.OUT / "denoms.parquet", index=False)
    pd.DataFrame(singles).to_parquet(C.OUT / "single_units.parquet", index=False)
    pd.concat(tops, ignore_index=True).to_parquet(C.OUT / "top_units.parquet", index=False)
    pd.DataFrame(signed).to_parquet(C.OUT / "signed_check.parquet", index=False)
    print("wrote", C.OUT)


if __name__ == "__main__":
    main()
