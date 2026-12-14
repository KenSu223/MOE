#!/usr/bin/env python3
"""Phase 11 A3 (agent p11-moe, CPU): pairwise expert statistics on three levels, and whether the cheap ones predict the causal one.

(a) Co-routing. Routing indicators X_e = 1[e in the top-k set of a token]. For expert pairs within a layer (same token) and between
    layers (same token): pointwise MI (PMI = log2 p(e, f) / p(e) p(f)), MI of the two indicators (bits) and normalised MI
    (NMI = MI / sqrt(H_e H_f)). Nulls: independence (PMI = MI = 0); for pairs within a layer a top-k-constrained null (Plackett-Luce
    top-k sampling with per-expert weights fitted to the observed inclusion frequencies: each token takes exactly k experts, no other
    dependence); for pairs between layers a token-permutation null (layer l+1's sets permuted across tokens: marginals and
    within-layer structure kept, the dependence across layers removed). Data: the generic corpus (X8: code / English / German,
    3,000 windows) and the task prompts (SVA patch_full routing records of runs A and B, all positions).
(b) Information about the label (SVA: the subject's number, singular vs plural). Per expert at the changed token and at the final
    token: I(X_e; Y) (bits, Miller-Madow corrected), significance against 200 label shuffles; per pair: interaction information
    II = I(X_e, X_f; Y) - I(X_e; Y) - I(X_f; Y) (> 0 synergy, < 0 redundancy); within-twin flip rate P(X_e(A) != X_e(B)) (= the
    conditional MI I(X_e; Y | pair) in bits, since a pair's two runs differ only by the label).
(c) Causal interaction. Phase 10 X8 at the early site (players = experts routed at the changed token in A or B at layers 0-2):
    Shapley interaction index (exhaustive games), synergy at the empty set v(ab) - v(a) - v(b) and at the full set; the exact Qwen3
    sub-games; X3's LLaMA-MoE games when present (results/relp_p11/moe/x3/<model>/<task>/moe); Phase 2's late-site exact subsets
    (CounterFact, Qwen3 L42 / L44, Mixtral no BOS L18 / L19; interaction = rescue(ab) - rescue(a) - rescue(b)).
Question: do (a) or (b) predict (c)? Spearman over unit pairs (instances and expert pairs), per model.

Outputs: results/relp_p11/moe/a3/*.parquet, results/tables/relp_moe_p11_moe_pairs.md, results/figures/relp_moe_p11_moe_pairs.png.
Run: .venv-analysis/bin/python scripts/relp_p11_moe_pairs.py"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/relp_p11/moe/a3"
TAB = ROOT / "results/tables/relp_moe_p11_moe_pairs.md"
FIG = ROOT / "results/figures/relp_moe_p11_moe_pairs.png"
TASKS = ("simple", "nounpp", "rc", "within_rc")
E_R = {"qwen3": 128, "mixtral": 8, "mixtral22": 8, "olmoe": 64, "llamamoe2_top2": 8, "llamamoe2_res": 7}
K_R = {"qwen3": 8, "mixtral": 2, "mixtral22": 2, "olmoe": 8, "llamamoe2_top2": 2, "llamamoe2_res": 1}
LABEL = {"qwen3": "Qwen3-30B-A3B", "mixtral": "Mixtral-8x7B", "mixtral22": "Mixtral-8x22B", "olmoe": "OLMoE",
         "llamamoe2_top2": "LLaMA-MoE top-2", "llamamoe2_res": "LLaMA-MoE top-1 + residual"}
LN2 = math.log(2)


# ----------------------------------------------------------------------------------------------------------------------
# information helpers
# ----------------------------------------------------------------------------------------------------------------------
def indicators(topi: torch.Tensor, E: int) -> torch.Tensor:
    """topi [N, k] (ids >= E = shared / padding slots ignored) -> bool [N, E]."""
    N = topi.shape[0]
    X = torch.zeros(N, E + 1, dtype=torch.bool)
    X.scatter_(1, topi.long().clamp(max=E), True)
    return X[:, :E]


def _h(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def pair_table(X: torch.Tensor, Y: torch.Tensor):
    """X [N, E], Y [N, F] bool -> dict of [E, F] float64: p11, pe, pf, mi (bits), pmi, nmi."""
    N = X.shape[0]
    Xf, Yf = X.double(), Y.double()
    n11 = (Xf.t() @ Yf).numpy()
    pe = Xf.mean(0).numpy()[:, None]
    pf = Yf.mean(0).numpy()[None, :]
    p11 = n11 / N
    p10, p01 = pe - p11, pf - p11
    p00 = 1 - pe - pf + p11
    mi = np.zeros_like(p11)
    for pj, a, b in ((p11, pe, pf), (p10, pe, 1 - pf), (p01, 1 - pe, pf), (p00, 1 - pe, 1 - pf)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(pj > 0, pj * np.log2(pj / (a * b)), 0.0)
        mi += np.nan_to_num(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.where(p11 > 0, np.log2(p11 / (pe * pf)), -np.inf)
        hh = np.sqrt(_h(pe) * _h(pf))
        nmi = np.where(hh > 1e-9, mi / np.where(hh > 1e-9, hh, 1.0), np.nan)
    return dict(p11=p11, pe=np.broadcast_to(pe, p11.shape), pf=np.broadcast_to(pf, p11.shape), mi=np.maximum(mi, 0), pmi=pmi, nmi=nmi)


def pl_null(p: np.ndarray, k: int, N: int, rng: np.random.Generator, iters: int = 40, M: int = 40000) -> torch.Tensor:
    """Top-k-constrained null: N token sets of exactly k experts drawn by Plackett-Luce (Gumbel top-k) with log-weights fitted so
    that the inclusion frequencies match p (bool [N, E])."""
    E = len(p)
    live = p > 0
    th = np.where(live, np.log(np.maximum(p, 1e-9)), -1e9)
    g = torch.Generator().manual_seed(int(rng.integers(1 << 31)))
    for _ in range(iters):
        G = -torch.log(-torch.log(torch.rand(M, E, generator=g).clamp(1e-12, 1 - 1e-12)))
        idx = torch.topk(torch.as_tensor(th)[None] + G, k, dim=1).indices
        q = np.bincount(idx.reshape(-1).numpy(), minlength=E) / M
        th = np.where(live, th + 0.7 * (np.log(np.maximum(p, 1e-9)) - np.log(np.maximum(q, 1e-9))), -1e9)
    G = -torch.log(-torch.log(torch.rand(N, E, generator=g).clamp(1e-12, 1 - 1e-12)))
    idx = torch.topk(torch.as_tensor(th)[None] + G, k, dim=1).indices
    return indicators(idx, E)


def mi_label(X: torch.Tensor, y: np.ndarray):
    """Per column of X [N, E] bool: I(X_e; y) in bits, Miller-Madow corrected (y binary)."""
    N = len(y)
    Xn = X.numpy().astype(np.float64)
    out = np.zeros(X.shape[1])
    py = np.array([1 - y.mean(), y.mean()])
    for e in range(X.shape[1]):
        x = Xn[:, e]
        joint = np.array([[np.mean((x == a) & (y == b)) for b in (0, 1)] for a in (0, 1)])
        px = joint.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(joint > 0, joint * np.log2(joint / (px[:, None] * py[None])), 0.0)
        cells = int((joint > 0).sum()) - int((px > 0).sum()) - int((py > 0).sum()) + 1
        out[e] = max(np.nansum(t) - max(cells, 0) / (2 * N * LN2), 0.0)
    return out


def mi_joint_label(xa, xb, y):
    """I((X_a, X_b); y), Miller-Madow corrected, bits."""
    N = len(y)
    s = xa.astype(int) * 2 + xb.astype(int)
    joint = np.array([[np.mean((s == a) & (y == b)) for b in (0, 1)] for a in range(4)])
    ps, py = joint.sum(1), joint.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(joint > 0, joint * np.log2(joint / (ps[:, None] * py[None])), 0.0)
    cells = int((joint > 0).sum()) - int((ps > 0).sum()) - int((py > 0).sum()) + 1
    return max(np.nansum(t) - max(cells, 0) / (2 * N * LN2), 0.0)


def spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return np.nan, np.nan, int(ok.sum())
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue), int(ok.sum())


# ----------------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------------
def corpus_routes(model):
    """bool indicators per layer [N_tok, E] at non-special positions, from X8 (results/relp_p11/moe/corpus) or the X7b scan."""
    f = ROOT / f"results/relp_p11/moe/corpus/{model}/routes.pt"
    if f.exists():
        z = torch.load(f, weights_only=False)
        ti, sp = z["topi"], z["special"]
        src = "X8"
    else:
        f = ROOT / f"results/relp_p10/nocf/beh/{model}/scan/routes.pt"
        if not f.exists():
            return None, None
        z = torch.load(f, weights_only=False)
        ti = z["topi"]
        rows = {json.loads(l)["row_id"]: json.loads(l) for l in (ROOT / f"data/relp_p10/nocf/{model}/candidates.jsonl").read_text().splitlines()}
        sp = torch.tensor([rows[r]["special_tokens_mask"] for r in z["row_ids"]], dtype=torch.bool)
        src = "X7b scan"
    N, L, T, k = ti.shape
    keep = ~sp.reshape(-1)
    X = [indicators(ti[:, l].reshape(N * T, k)[keep], E_R[model]) for l in range(L)]
    return X, src


def task_rows(model, task):
    rows = []
    for sp in ("discovery", "validation", "test"):
        rows += [json.loads(l) for l in (ROOT / f"data/relp_sva/{model}_paper_v1/{task}/{sp}.jsonl").read_text().splitlines() if l.strip()]
    return rows


def task_routes(model, task):
    """(ta, tb [L, n, T, k] long, rows, pos, y_A [n]) for the SVA patch_full routing records (rows = discovery + validation + test)."""
    f = ROOT / f"results/relp_sva_moe/{model}/paper/{task}/patch_full/routes.pt"
    if not f.exists():
        return None
    ta, tb = torch.load(f, weights_only=False)
    rows = task_rows(model, task)
    assert len(rows) == ta.shape[1], (model, task, len(rows), ta.shape)
    pos = rows[0]["changed_positions"][0]
    yA = number_label(rows, task)
    return ta, tb, rows, pos, yA


def number_label(rows, task):
    """Grammatical number of the CHANGED noun in run A (1 = plural): the first noun of 'case' (simple / nounpp / rc), the second for
    within_rc (whose changed noun is the embedded subject)."""
    j = 1 if task == "within_rc" else 0
    return np.array([1 if r["case"].split("_")[min(j, len(r["case"].split("_")) - 1)] == "plural" else 0 for r in rows])


# ----------------------------------------------------------------------------------------------------------------------
# (a) co-routing
# ----------------------------------------------------------------------------------------------------------------------
def coroute_summary(X: list, k: int, rng, tag: str, model: str, layers=None, null_layers=None):
    """Per layer within-layer and adjacent-layer statistics with their nulls. Returns (summary rows, per-pair frame for layers 0-3
    and the last layer)."""
    L = len(X)
    E = X[0].shape[1]
    layers = range(L) if layers is None else layers
    summ, pairs = [], []
    iu = np.triu_indices(E, 1)
    for l in layers:
        Xl = X[l]
        N = Xl.shape[0]
        t = pair_table(Xl, Xl)
        p = Xl.double().mean(0).numpy()
        Xn = pl_null(p, k, N, rng)
        tn = pair_table(Xn, Xn)
        live = (t["pe"][iu] > 0) & (t["pf"][iu] > 0)
        mi_o, mi_n = t["mi"][iu][live], tn["mi"][iu][live]
        pmi_o = t["pmi"][iu][live]
        pmi_n = tn["pmi"][iu][live]
        # significance per pair: observed co-occurrence count vs the null's count distribution (normal approximation of the
        # null's binomial variance per pair, p11_null * (1 - p11_null) / N)
        p11o, p11n = t["p11"][iu][live], tn["p11"][iu][live]
        z = (p11o - p11n) / np.sqrt(np.maximum(p11n * (1 - p11n), 1.0 / N) / N)
        row = dict(data=tag, model=model, kind="within", layer=l, tokens=N, pairs=int(live.sum()),
                   mi_sum=float(mi_o.sum()), mi_sum_null=float(mi_n.sum()), mi_mean=float(mi_o.mean()), mi_mean_null=float(mi_n.mean()),
                   nmi_mean=float(np.nanmean(t["nmi"][iu][live])), nmi_mean_null=float(np.nanmean(tn["nmi"][iu][live])),
                   share_pos=float((z > 4).mean()), share_neg=float((z < -4).mean()),
                   share_never=float((p11o == 0).mean()), share_never_null=float((p11n == 0).mean()),
                   pmi_p99=float(np.quantile(pmi_o[np.isfinite(pmi_o)], 0.99)) if np.isfinite(pmi_o).any() else np.nan,
                   pmi_p99_null=float(np.quantile(pmi_n[np.isfinite(pmi_n)], 0.99)) if np.isfinite(pmi_n).any() else np.nan)
        summ.append(row)
        if l + 1 < L:
            Xm = X[l + 1]
            t2 = pair_table(Xl, Xm)
            perm = torch.as_tensor(rng.permutation(N))
            t2n = pair_table(Xl, Xm[perm])
            live2 = (t2["pe"] > 0) & (t2["pf"] > 0)
            mo, mn = t2["mi"][live2], t2n["mi"][live2]
            p11o2, p11n2 = t2["p11"][live2], t2n["p11"][live2]
            z2 = (p11o2 - p11n2) / np.sqrt(np.maximum(p11n2 * (1 - p11n2), 1.0 / N) / N)
            # predictability of the next layer: per expert f at l+1 the largest NMI with any expert at l
            nm = np.where(live2, t2["nmi"], np.nan)
            nmn = np.where(live2, t2n["nmi"], np.nan)
            summ.append(dict(data=tag, model=model, kind="adjacent", layer=l, tokens=N, pairs=int(live2.sum()),
                             mi_sum=float(mo.sum()), mi_sum_null=float(mn.sum()), mi_mean=float(mo.mean()), mi_mean_null=float(mn.mean()),
                             nmi_mean=float(np.nanmean(nm)), nmi_mean_null=float(np.nanmean(nmn)),
                             share_pos=float((z2 > 4).mean()), share_neg=float((z2 < -4).mean()),
                             share_never=float((p11o2 == 0).mean()), share_never_null=float((p11n2 == 0).mean()),
                             max_nmi_parent=float(np.nanmean(np.nanmax(nm, 0))), max_nmi_parent_null=float(np.nanmean(np.nanmax(nmn, 0)))))
    return summ


def coroute_pairs(X: list, layers_ab: list) -> dict:
    """{(la, lb): pair_table} for the listed layer pairs (la <= lb; la == lb = within-layer)."""
    return {(la, lb): pair_table(X[la], X[lb]) for la, lb in layers_ab}


# ----------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    models = [m for m in E_R]
    # ---------------- (a) corpus and task co-routing summaries
    summ = []
    corpus_pt = {}
    for model in models:
        X, src = corpus_routes(model)
        if X is None:
            print(f"{model}: no corpus routing yet", flush=True)
            continue
        print(f"{model}: corpus routing from {src}, {X[0].shape[0]} tokens", flush=True)
        L = len(X)
        lay = sorted(set([0, 1, 2, 3, L // 4, L // 2, 3 * L // 4, L - 2, L - 1]))
        s = coroute_summary(X, K_R[model], rng, f"corpus ({src})", model, layers=lay)
        summ += s
        corpus_pt[model] = coroute_pairs(X, [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)] +
                                         ([(42, 42), (44, 44)] if model == "qwen3" else []) +
                                         ([(18, 18), (19, 19)] if model == "mixtral" else []))
    task_pt, label_rows, label_pair_rows = {}, [], []
    for model in models:
        for task in TASKS:
            tr = task_routes(model, task)
            if tr is None:
                continue
            ta, tb, rows, pos, yA = tr
            L, n, T, k = ta.shape
            E = E_R[model]
            # all positions of A and B runs (task prompts)
            Xall = [indicators(torch.cat([ta[l].reshape(n * T, k), tb[l].reshape(n * T, k)]), E) for l in range(L)]
            lay = sorted(set([0, 1, 2, 3, L // 2, L - 1]))
            summ += coroute_summary(Xall, K_R[model], rng, f"SVA {task} (all positions)", model, layers=lay)
            # the changed position (both runs): pair tables for layers 0-2 (the X8 players' layers)
            Xc = [indicators(torch.cat([ta[l, :, pos], tb[l, :, pos]]), E) for l in range(L)]
            task_pt[(model, task)] = coroute_pairs(Xc, [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)])
            # (b) label information at the changed token and at the final token
            y = np.r_[yA, 1 - yA]
            for where, t_ in (("changed", pos), ("final", T - 1)):
                for l in range(L):
                    Xl = indicators(torch.cat([ta[l, :, t_], tb[l, :, t_]]), E)
                    mi = mi_label(Xl, y)
                    flips = (indicators(ta[l, :, t_], E) ^ indicators(tb[l, :, t_], E)).double().mean(0).numpy()
                    p = Xl.double().mean(0).numpy()
                    # label-shuffle null of the largest per-expert MI in this layer
                    if where == "changed" and l <= 2 or where == "final" and l in (L // 2, L - 1):
                        mx = [mi_label(Xl, rng.permutation(y)).max() for _ in range(50)]
                        thr = float(np.quantile(mx, 0.95))
                    else:
                        thr = np.nan
                    for e in range(E):
                        if p[e] > 0:
                            label_rows.append(dict(model=model, task=task, where=where, layer=l, expert=e, p=float(p[e]), mi=float(mi[e]),
                                                   flip=float(flips[e]), null95_max=thr))
                    if where == "changed" and l <= 2:
                        act = np.flatnonzero((p >= 0.02) & (p <= 0.98))
                        Xn = Xl.numpy()
                        for ii, ea in enumerate(act):
                            for eb in act[ii + 1:]:
                                ij = mi_joint_label(Xn[:, ea], Xn[:, eb], y)
                                label_pair_rows.append(dict(model=model, task=task, la=l, ea=int(ea), lb=l, eb=int(eb), I_joint=ij,
                                                            I_a=float(mi[ea]), I_b=float(mi[eb]), II=ij - mi[ea] - mi[eb]))
                    if where == "changed" and l <= 1:     # cross-layer label pairs (l, l+1)
                        Xm = indicators(torch.cat([ta[l + 1, :, t_], tb[l + 1, :, t_]]), E)
                        pm = Xm.double().mean(0).numpy()
                        mim = mi_label(Xm, y)
                        a1 = np.flatnonzero((p >= 0.02) & (p <= 0.98))
                        a2 = np.flatnonzero((pm >= 0.02) & (pm <= 0.98))
                        Xn, Xmn = Xl.numpy(), Xm.numpy()
                        for ea in a1:
                            for eb in a2:
                                ij = mi_joint_label(Xn[:, ea], Xmn[:, eb], y)
                                label_pair_rows.append(dict(model=model, task=task, la=l, ea=int(ea), lb=l + 1, eb=int(eb), I_joint=ij,
                                                            I_a=float(mi[ea]), I_b=float(mim[eb]), II=ij - mi[ea] - mim[eb]))
            print(f"{model} {task}: task routing done", flush=True)
    S = pd.DataFrame(summ)
    S.to_parquet(OUT / "coroute_summary.parquet", index=False)
    LBL = pd.DataFrame(label_rows)
    LBL.to_parquet(OUT / "label_mi.parquet", index=False)
    LP = pd.DataFrame(label_pair_rows)
    LP.to_parquet(OUT / "label_pairs.parquet", index=False)
    # ---------------- (c) causal interactions at the early site + join
    I = pd.read_parquet(ROOT / "results/relp_p10/shapley/x8_interactions.parquet")
    I = I[I.a.notna()].copy()
    I["src"] = "X8"
    U = pd.read_parquet(ROOT / "results/relp_p10/shapley/x8_units.parquet")
    sub = ROOT / "results/relp_p10/shapley/qwen3_sub8/x8_interactions.parquet"
    if sub.exists():
        Is = pd.read_parquet(sub)
        Is = Is[Is.a.notna()].copy()
        Is["src"] = "X8 Qwen3 sub-game (exact, 8 units)"
        Us = pd.read_parquet(ROOT / "results/relp_p10/shapley/qwen3_sub8/x8_units.parquet")
        Is["model"] = "qwen3"
        Us["model"] = "qwen3"
        I = pd.concat([I, Is], ignore_index=True)
        U = pd.concat([U.assign(src="X8"), Us.assign(src="X8 Qwen3 sub-game (exact, 8 units)")], ignore_index=True)
    else:
        U["src"] = "X8"
    I, U = add_x3_games(I, U)
    I = I[I.model.isin(models)]
    U = U[U.model.isin(models)]
    J = join_features(I, U, task_pt, corpus_pt, LBL, LP)
    J.to_parquet(OUT / "early_pairs_joined.parquet", index=False)
    late = late_site(corpus_pt)
    if late is not None:
        late.to_parquet(OUT / "late_pairs_joined.parquet", index=False)
    C = correlations(J, late)
    C.to_parquet(OUT / "correlations.parquet", index=False)
    write_tables(S, LBL, LP, J, C, late)
    figure(S, J)
    print("A3 done", flush=True)


def add_x3_games(I, U):
    """Phase 11 X3 MoE games (LLaMA-MoE v2): exact Shapley interactions from the subsets (CPU), in the X8 interaction format."""
    import importlib
    sys.path.insert(0, str(ROOT))
    from moetrace import relp_moe_p10_methods as M
    extra_i, extra_u = [], []
    for model in ("llamamoe2_top2", "llamamoe2_res"):
        for task in TASKS:
            d = ROOT / f"results/relp_p11/moe/x3/{model}/{task}/moe"
            if not (d / "run_meta.json").exists() or json.loads((d / "run_meta.json").read_text()).get("status") != "complete":
                continue
            sub = pd.read_parquet(d / "subsets.parquet")
            units = pd.read_parquet(d / "units.parquet")
            cases = pd.read_parquet(d / "cases.parquet")
            for i in range(len(cases)):
                u = units[units.pair == i].sort_values("unit")
                nu = len(u)
                s = sub[sub.pair == i]
                v = dict(zip(s["mask"].astype(np.int64), s["margin"]))
                if cases["mode"][i] != "exact":
                    continue
                tab = np.array([v[mk] - v[0] for mk in range(1 << nu)])
                it = M.interactions_exact(tab, nu)
                phi = M.shapley_exact(tab, nu)
                vN = tab[-1]
                for x, r in enumerate(u.itertuples()):
                    extra_u.append(dict(model=model, task=task, pair=i, unit=x, layer=r.layer, expert=r.expert, active_A=r.active_A,
                                        active_B=r.active_B, shapley=phi[x], single_own=tab[1 << x], vN=vN, src="X3"))
                for x in range(nu):
                    for y in range(x + 1, nu):
                        extra_i.append(dict(model=model, task=task, pair=i, vN=vN, a=x, b=y, layer_a=u.layer.values[x], layer_b=u.layer.values[y],
                                            expert_a=u.expert.values[x], expert_b=u.expert.values[y], shapley_ix=it["shapley"][x, y],
                                            synergy_empty=it["empty"][x, y], synergy_full=it["full"][x, y], src="X3"))
    if extra_i:
        I = pd.concat([I, pd.DataFrame(extra_i)], ignore_index=True)
        U = pd.concat([U, pd.DataFrame(extra_u)], ignore_index=True)
    return I, U


def join_features(I, U, task_pt, corpus_pt, LBL, LP):
    """Per (model, task, pair, unit pair): causal interaction + routing / label features."""
    ua = U.set_index(["src", "model", "task", "pair", "unit"])
    lbl = LBL[LBL["where"] == "changed"].set_index(["model", "task", "layer", "expert"])
    lp = LP.set_index(["model", "task", "la", "ea", "lb", "eb"])
    recs = []
    for r in I.itertuples():
        la, lb, ea, eb = int(r.layer_a), int(r.layer_b), int(r.expert_a), int(r.expert_b)
        if (la, ea) > (lb, eb):
            la, lb, ea, eb = lb, la, eb, ea
        try:
            A_ = ua.loc[(r.src, r.model, r.task, r.pair, int(r.a))]
            B_ = ua.loc[(r.src, r.model, r.task, r.pair, int(r.b))]
        except KeyError:
            continue
        E = E_R[r.model]
        shared_a = ea >= E      # LLaMA-MoE residual MLP (engine expert 7) has no routing indicator
        shared_b = eb >= E
        f = dict(src=r.src, model=r.model, task=r.task, pair=r.pair, la=la, ea=ea, lb=lb, eb=eb, same_layer=la == lb, vN=r.vN,
                 shapley_ix=r.shapley_ix, synergy_empty=r.synergy_empty, synergy_full=r.synergy_full,
                 a_A=bool(A_.active_A), a_B=bool(A_.active_B), b_A=bool(B_.active_A), b_B=bool(B_.active_B),
                 single_a=float(A_.single_own), single_b=float(B_.single_own), shared=bool(shared_a or shared_b))
        # instance co-routing pattern: do the two experts share a run?
        f["co_A"] = f["a_A"] and f["b_A"]
        f["co_B"] = f["a_B"] and f["b_B"]
        f["co_any"] = f["co_A"] or f["co_B"]
        f["both_two_sided"] = (f["a_A"] != f["a_B"]) and (f["b_A"] != f["b_B"])
        if not f["shared"]:
            tp = task_pt.get((r.model, r.task), {}).get((la, lb))
            if tp is not None:
                f.update(task_pmi=tp["pmi"][ea, eb], task_mi=tp["mi"][ea, eb], task_nmi=tp["nmi"][ea, eb])
            cp = corpus_pt.get(r.model, {}).get((la, lb))
            if cp is not None:
                f.update(corpus_pmi=cp["pmi"][ea, eb], corpus_mi=cp["mi"][ea, eb], corpus_nmi=cp["nmi"][ea, eb])
            for nm_, (l_, e_) in (("a", (la, ea)), ("b", (lb, eb))):
                try:
                    x = lbl.loc[(r.model, r.task, l_, e_)]
                    f[f"lab_mi_{nm_}"], f[f"flip_{nm_}"] = float(x.mi), float(x.flip)
                except KeyError:
                    pass
            try:
                x = lp.loc[(r.model, r.task, la, ea, lb, eb)]
                f["lab_II"], f["lab_Ijoint"] = float(x.II), float(x.I_joint)
            except KeyError:
                pass
        recs.append(f)
    J = pd.DataFrame(recs)
    for c in ("shapley_ix", "synergy_empty", "synergy_full"):
        J[c + "_n"] = J[c] / J.vN.where(J.vN.abs() > 0.5)
    return J


def late_site(corpus_pt):
    """Phase 2 late-site exact pairwise interactions (CounterFact, GN; final position) joined with corpus co-routing (same layer)."""
    out = []
    for model, run, layers in (("qwen3", "qwen3", (42, 44)), ("mixtral", "mixtral_nobos", (18, 19))):
        for l in layers:
            f = ROOT / f"results/tables/ext5_rank_subsets_interaction_long_{run}_L{l}.parquet"
            if not f.exists():
                continue
            d = pd.read_parquet(f)
            g = d.groupby(["a", "b"]).agg(n=("interaction", "size"), inter=("interaction", "mean"), abs_inter=("interaction", lambda x: np.mean(np.abs(x))),
                                          r_a=("r_a", "mean"), r_b=("r_b", "mean"), r_ab=("r_ab", "mean")).reset_index()
            cp = corpus_pt.get(model, {}).get((l, l))
            if cp is not None:
                g["corpus_pmi"] = [cp["pmi"][int(a), int(b)] for a, b in zip(g.a, g.b)]
                g["corpus_nmi"] = [cp["nmi"][int(a), int(b)] for a, b in zip(g.a, g.b)]
            g["model"], g["layer"] = model, l
            out.append(g)
    return pd.concat(out, ignore_index=True) if out else None


def correlations(J, late):
    rows = []
    feats = ["task_pmi", "task_nmi", "corpus_pmi", "corpus_nmi", "lab_II", "lab_Ijoint", "co_any", "both_two_sided", "same_layer"]
    for (src, model), g in J.groupby(["src", "model"]):
        for target in ("shapley_ix_n", "synergy_empty_n", "synergy_full_n"):
            if g[target].notna().sum() < 10:
                continue
            for ft in feats:
                if ft not in g or g[ft].notna().sum() < 10:
                    continue
                x = g[ft].astype(float).replace([np.inf, -np.inf], np.nan)
                rho, p, n = spearman(x, g[target])
                rho_abs, p_abs, _ = spearman(x, g[target].abs())
                rows.append(dict(level="instance", src=src, model=model, target=target, feature=ft, rho=rho, p=p, n=n, rho_abs=rho_abs, p_abs=p_abs))
            # aggregated per expert pair (mean over sentence pairs, pairs seen >= 3 times)
            agg = g.groupby(["task", "la", "ea", "lb", "eb"]).agg(**{target: (target, "mean"), "cnt": (target, "size"),
                                                                  **{ft: (ft, "mean") for ft in feats if ft in g}}).reset_index()
            agg = agg[agg.cnt >= 3]
            for ft in feats:
                if ft not in agg or agg[ft].notna().sum() < 8:
                    continue
                x = agg[ft].astype(float).replace([np.inf, -np.inf], np.nan)
                rho, p, n = spearman(x, agg[target])
                rho_abs, p_abs, _ = spearman(x, agg[target].abs())
                rows.append(dict(level="expert pair", src=src, model=model, target=target, feature=ft, rho=rho, p=p, n=n, rho_abs=rho_abs, p_abs=p_abs))
    if late is not None:
        for (model, l), g in late[late.n >= 5].groupby(["model", "layer"]):
            for ft in ("corpus_pmi", "corpus_nmi"):
                if ft in g:
                    x = g[ft].replace([np.inf, -np.inf], np.nan)
                    rho, p, n = spearman(x, g.inter)
                    rho_abs, p_abs, _ = spearman(x, g.abs_inter)
                    rows.append(dict(level=f"late site L{l}", src="Phase 2 subsets", model=model, target="synergy_empty (rescue units)", feature=ft,
                                     rho=rho, p=p, n=n, rho_abs=rho_abs, p_abs=p_abs))
    return pd.DataFrame(rows)


def md(df, nd=3):
    cols = list(df.columns)
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in df.itertuples(index=False):
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else f"{v:.{nd}f}")
            else:
                cells.append(str(v))
        out += "| " + " | ".join(cells) + " |\n"
    return out


def write_tables(S, LBL, LP, J, C, late):
    t = "# Phase 11 A3: pairwise expert statistics (co-routing, label information, causal interaction)\n\n"
    t += "Generated by scripts/relp_p11_moe_pairs.py (agent p11-moe). MI in bits. Nulls: within a layer, top-k-constrained Plackett-Luce sets " \
         "with matched inclusion frequencies; between adjacent layers, a token permutation of layer l+1. share_pos / share_neg = share of " \
         "expert pairs whose co-occurrence exceeds / falls below the null's by more than 4 SD.\n\n"
    if len(S):
        x = S.copy()
        x["source"] = np.where(x.data.str.startswith("corpus"), "corpus", "SVA prompts")
        x["band"] = np.where(x.layer <= 2, "layers 0-2", "later layers")
        cols_ = [c for c in ("nmi_mean", "nmi_mean_null", "share_pos", "share_neg", "share_never", "share_never_null", "max_nmi_parent",
                             "max_nmi_parent_null") if c in x]
        g = x.groupby(["source", "model", "kind", "band"])[cols_].mean().reset_index()
        t += "## (a) Co-routing, corpus and SVA prompts (means over the sampled layers; SVA: also over the 4 tasks)\n\nwithin = expert pairs " \
             "of one layer (null: top-k-constrained Plackett-Luce); adjacent = expert at l vs expert at l+1, same token (null: token " \
             "permutation); max_nmi_parent = mean over the experts at l+1 of the largest NMI with any expert at l. Full per-layer table: " \
             "results/relp_p11/moe/a3/coroute_summary.parquet.\n\n" + md(g, 4) + "\n"
    if len(LBL):
        g = LBL.groupby(["model", "task", "where", "layer"]).agg(experts=("mi", "size"), mi_sum=("mi", "sum"), mi_max=("mi", "max"),
                                                              flip_sum=("flip", "sum"), null95=("null95_max", "first")).reset_index()
        g = g[(g.layer <= 3) | (g["where"] == "final")]
        t += "## (b) Label information (SVA number) carried by routing\n\nmi_sum = sum over experts of I(X_e; number); flip_sum = sum over " \
             "experts of the twin flip rate (= expected |S_A xor S_B|, the conditional label information in bits); null95 = 95th percentile " \
             "of the largest per-expert MI under label shuffles.\n\n"
        g2 = g.groupby(["model", "where", "layer"]).agg(mi_sum=("mi_sum", "mean"), mi_max=("mi_max", "mean"), flip_sum=("flip_sum", "mean"),
                                                         null95=("null95", "mean")).reset_index()
        g2 = g2[(g2.layer <= 3) | (g2["where"] == "final")]
        t += md(g2, 3) + "\n"
    if len(LP):
        g = LP.groupby(["model", "la", "lb"]).agg(pairs=("II", "size"), II_mean=("II", "mean"), share_syn=("II", lambda x: float((x > 0.01).mean())),
                                                share_red=("II", lambda x: float((x < -0.01).mean()))).reset_index()
        t += "## (b) Interaction information of expert pairs about the label (changed token)\n\n" + md(g, 3) + "\n"
    pf = ROOT / "results/relp_p10/shapley/x8_profile.parquet"
    if pf.exists():
        P = pd.read_parquet(pf)
        P = P[P.profile == True]  # noqa: E712
        ps = ROOT / "results/relp_p10/shapley/qwen3_sub8/x8_profile.parquet"
        if ps.exists():
            Q = pd.read_parquet(ps)
            Q = Q[Q.profile == True].assign(model="qwen3 (exact 8-unit sub-game)")  # noqa: E712
            P = pd.concat([P, Q])
        P["fb"] = np.round(P.size_frac * 4) / 4
        g = P.groupby(["model", "fb"]).apply(lambda h: h.sum_marginal.sum() / h.vN.sum(), include_groups=False).unstack("fb")
        g.columns = [f"size {c:.2f}" for c in g.columns]
        t += "## (c) Per-size marginal profile of the early-site games (X8, exhaustive games and the exact Qwen3 sub-game)\n\nSum over units of the " \
             "mean marginal contribution at coalition size s (s / (n - 1) binned to quarters), divided by v(N): additive = 1 at every size, " \
             "AND-like rises, OR-like falls. Pairwise interaction indices are blind to symmetric threshold games (a symmetric k-out-of-n game " \
             "with 2 <= k <= n - 1 has pairwise Shapley interaction 0), so this profile (all that any semivalue can see) is reported with " \
             "the pair statistics; Harsanyi spectra: agent p11-theory (results/relp_p11/theory/a2_pairs.parquet).\n\n" + md(g.reset_index(), 2) + "\n"
    if len(J):
        g = J.groupby(["src", "model"]).agg(instances=("vN", "size"), shapley_ix_n=("shapley_ix_n", "mean"), syn_empty_n=("synergy_empty_n", "mean"),
                                            syn_full_n=("synergy_full_n", "mean"), co_any=("co_any", "mean"), same_layer=("same_layer", "mean")).reset_index()
        t += "## (c) Causal interactions at the early site (per unit pair, divided by v(N))\n\n" + md(g, 3) + "\n"
        g = J.groupby(["src", "model", "co_any"]).agg(n=("vN", "size"), shapley_ix_n=("shapley_ix_n", "mean"), syn_empty_n=("synergy_empty_n", "mean"),
                                                      syn_full_n=("synergy_full_n", "mean")).reset_index()
        t += "### By whether the two experts share a run (co-routed in A or in B at the changed token)\n\n" + md(g, 3) + "\n"
    if len(C):
        t += "## Do (a) / (b) predict (c)? Spearman correlations\n\nrho = with the signed interaction, rho_abs = with its magnitude; " \
             "instance = one unit pair of one sentence pair; expert pair = mean over sentence pairs (>= 3).\n\n"
        t += md(C.sort_values(["level", "src", "model", "target", "feature"]), 3) + "\n"
    if late is not None:
        g = late.groupby(["model", "layer"]).agg(pairs=("n", "size"), mean_inter=("inter", "mean"), mean_abs_inter=("abs_inter", "mean")).reset_index()
        t += "## Late site (Phase 2 exact subsets, CounterFact GN): pairwise interactions\n\n" + md(g, 3) + "\n"
    TAB.write_text(t)


def figure(S, J):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    c = S[(S.kind == "adjacent") & S.data.str.startswith("corpus")]
    for model, g in c.groupby("model"):
        L = g.layer.max() + 2
        ax[0].plot(g.layer / L, g.max_nmi_parent, marker="o", label=LABEL.get(model, model))
        ax[0].plot(g.layer / L, g.max_nmi_parent_null, ls=":", color="grey")
    ax[0].set_xlabel("layer / depth")
    ax[0].set_ylabel("mean over experts of max NMI with layer l-1")
    ax[0].set_title("(a) Routing at l+1 predicted by routing at l (corpus)")
    ax[0].legend(fontsize=7)
    w = S[(S.kind == "within") & S.data.str.startswith("corpus")]
    for model, g in w.groupby("model"):
        L = g.layer.max() + 1
        ax[1].plot(g.layer / L, g.share_pos, marker="o", label=LABEL.get(model, model))
    ax[1].set_xlabel("layer / depth")
    ax[1].set_ylabel("share of expert pairs co-routed beyond the top-k null")
    ax[1].set_title("(a) Within-layer co-routing (corpus)")
    if len(J):
        for model, g in J[J.src.isin(["X8", "X3"])].groupby("model"):
            x = g.task_pmi.replace([np.inf, -np.inf], np.nan)
            ax[2].scatter(x, g.synergy_empty_n, s=5, alpha=0.4, label=LABEL.get(model, model))
        ax[2].set_xlabel("co-routing PMI at the changed token (task prompts)")
        ax[2].set_ylabel("causal synergy v(ab) - v(a) - v(b), / v(N)")
        ax[2].set_title("(c) vs (a): early-site pairs")
        ax[2].legend(fontsize=7)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=130)


if __name__ == "__main__":
    main()
