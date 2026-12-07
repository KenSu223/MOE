"""Phase 10 X7 part b (p10-gran, GPU): behaviours from the routing literature WITHOUT counterfactual pairs.

Data: data/relp_p10/nocf/<model>/candidates.jsonl (scripts/relp_moe_p10_nocf_data.py): windows of code / English / German text,
target = the actual next token (a word or identifier piece). Metric F = centred logit of the target at the final position,
logit(target) - mean_v logit(v) (the runner appends the mean unembedding row to W_U and uses it as the 'foil'; no contrast input).
Commands (one GPU job each; outputs under results/relp_p10/nocf/beh/<model>/<command>/):
  scan    one forward over all candidates: F, rank of the target, routing (top-k sets) at every position. Competent rows (the
          target is the model's top-1 prediction) are split per corpus into discovery / calibration / test (fixed order).
  calib   E[q | routed] per (layer, expert, neuron) pooled over positions and over the calibration rows of all corpora (the
          dataset mean used by the mean-ablation tests) and the dataset mean input embedding (the IG baseline).
  attr    discovery rows, one group per chunk with rows [b, path points, x, 0, r] (b = the mean-embedding input at every
          non-special position, x = the prompt, 0 = the all-zero embedding input (every q is exactly 0), r = another random
          discovery prompt). One reverse stream with RuleRelP rules relp / grad / grad_rw scores, per expert-position:
            zero baseline (Arora et al.'s unpaired variant):   q_x . beta_x                      (one point)
            resample (dataset-mean) baseline:                  (q_x - q_r) . beta_x               (one point, E_r[q_r] = mean)
            mean-embedding path (K steps):                     sum_j (q_j+1 - q_j) . (beta_j + beta_j+1) / 2
                 grad_rw on the path = IG over the inputs, path-integral form (= conductance); relp = RelP + input interpolation
  eval    test rows of all corpora; for each target corpus and ranking (routing frequency, routing specificity, attribution
          lists; position-free experts, signed) remove / keep with the dataset-mean ablation (relp_sva_moe_run.evaluate,
          unit expert_all_positions, baseline mean_q_routed; noise / denoise dropped: there is no second input).
Engine, protocol code and earlier runners are imported unchanged (R.KINDS is narrowed inside this process only)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
CORPORA = ("code", "en", "de")
SPLIT_N = {"discovery": 100, "calibration": 60, "test": 60}
BUDGETS = [1, 5, 20, 50]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("scan", "calib", "attr", "eval"))
    p.add_argument("--model", required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None, help="default results/relp_p10/nocf/beh/<model>")
    p.add_argument("--steps", type=int, default=4, help="attr: path steps from the mean-embedding baseline")
    p.add_argument("--chunk", type=int, default=50, help="attr: prompts per reverse stream")
    p.add_argument("--scan-chunk", type=int, default=500)
    p.add_argument("--eval-chunk", type=int, default=1040)
    p.add_argument("--label-bytes", type=float, default=4e9)
    p.add_argument("--small", type=int, default=0, help="smoke: candidates per corpus and rows per split")
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_p8 import RuleRelP, multi_backward, path_triples
    from moetrace.relp_moe_stream import Group, forward_pass
    import relp_sva_moe_run as R

    base = a.out or ROOT / f"results/relp_p10/nocf/beh/{a.model}"
    out = base / a.command
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "script_sha256": S.sha(__file__), "status": "running"}
    S.write_json(out / "run_meta.json", common)
    m = RuleRelP(str(a.model_dir.resolve()), device="cuda", dtype=torch.bfloat16)
    V = m.W_U.shape[0]
    m.W_U = torch.cat([m.W_U, m.W_U.float().mean(0, keepdim=True).to(m.W_U.dtype)])     # row V = mean unembedding
    rows_all = [json.loads(x) for x in open(ROOT / f"data/relp_p10/nocf/{a.model}/candidates.jsonl")]
    if a.small:
        keep = []
        for c in CORPORA:
            keep += [r for r in rows_all if r["corpus"] == c][:a.small]
        rows_all = keep
    for r in rows_all:
        r["foil_id"] = V
    T = len(rows_all[0]["input_ids"])
    special = torch.tensor(rows_all[0]["special_tokens_mask"], dtype=torch.bool)
    pool_t = ~special
    done = lambda **kw: S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, **kw})

    def sel_rows(split):
        sel = json.loads((base / "scan/selection.json").read_text())
        by = {r["row_id"]: r for r in rows_all}
        return {c: [by[i] for i in sel[c][split]] for c in CORPORA}

    if a.command == "scan":
        recs, topi = [], []
        for c0 in range(0, len(rows_all), a.scan_chunk):
            part = rows_all[c0:c0 + a.scan_chunk]
            g = Group("scan", R.ids_tensor(part), [r["target_id"] for r in part], [V] * len(part), record_route=True)
            forward_pass(m, [g])
            with torch.no_grad():
                normed = m.rms(g.h, m.final_norm)[:, -1].float()
                lg = normed @ m.W_U[:V].float().t()
                tg = torch.tensor([r["target_id"] for r in part], device=m.dev)
                tl = lg.gather(1, tg[:, None])[:, 0]
                rank = (lg > tl[:, None]).sum(1) + 1
            topi.append(torch.stack([x[0] for x in g.routes], 1).to(torch.int16))         # [n, L, T, k]
            for i, r in enumerate(part):
                recs.append(dict(row_id=r["row_id"], corpus=r["corpus"], F=float(g.delta[i]), rank=int(rank[i]),
                                 logit=float(tl[i]), target=r["target"]))
            del g, lg
            torch.cuda.empty_cache()
            print(f"scan {min(len(rows_all), c0 + a.scan_chunk)}/{len(rows_all)} ({time.time() - t0:.0f}s)", flush=True)
        df = pd.DataFrame(recs)
        df.to_parquet(out / "scan.parquet", index=False)
        torch.save({"topi": torch.cat(topi), "row_ids": [r["row_id"] for r in rows_all]}, out / "routes.pt")
        sel, counts = {}, {}
        n_need = {k_: (min(v_, max(2, a.small // 4)) if a.small else v_) for k_, v_ in SPLIT_N.items()}
        for c in CORPORA:
            d = df[df.corpus == c]
            ok = d[d["rank"] == 1].row_id.tolist()
            rule = "top-1"
            if len(ok) < sum(n_need.values()):
                ok += d[(d["rank"] > 1) & (d["rank"] <= 5)].row_id.tolist()
                rule = "top-1, then rank <= 5"
            sel[c], i0 = {}, 0
            for split, nn in n_need.items():
                sel[c][split] = ok[i0:i0 + nn]
                i0 += nn
            counts[c] = dict(candidates=len(d), top1=int((d["rank"] == 1).sum()), rule=rule,
                             **{s_: len(v_) for s_, v_ in sel[c].items()})
        S.write_json(out / "selection.json", sel)
        done(rows=len(df), selection=counts, metric="centred logit: logit(target) - mean_v logit(v), final position")
        print(json.dumps(counts), flush=True)
        return

    if a.command == "calib":
        cal = sum(sel_rows("calibration").values(), [])
        A = R.ids_tensor(cal)
        n = len(cal)
        sums = torch.zeros(m.L, m.E, m.I, dtype=torch.float64)
        counts = torch.zeros(m.L, m.E, dtype=torch.float64)
        pm = pool_t.to(m.dev)[None].expand(n, T).reshape(-1)
        g = Group("cal", A, [r["target_id"] for r in cal], [V] * n, pairs=True, keep=set())

        def on_layer(l, w, st):
            rec = st["layer_out"]["cal"]
            ti = rec.topi.view(n * T, -1)[pm]                      # [N, k]
            q = rec.q.view(n * T, ti.shape[1], -1)[pm].float()    # [N, k, I]
            s_ = torch.zeros(m.E, m.I, dtype=torch.float32, device=m.dev)
            s_.index_add_(0, ti.reshape(-1).long(), q.reshape(-1, q.shape[-1]))
            sums[l] += s_.double().cpu()
            counts[l] += torch.bincount(ti.reshape(-1).long(), minlength=m.E).double().cpu()
        forward_pass(m, [g], on_layer=on_layer)
        qmean = (sums / counts.clamp_min(1)[..., None]).float()
        with torch.no_grad():
            e = torch.nn.functional.embedding(A.to(m.dev), m.embed)[:, pool_t.to(m.dev)].float()
            emb_mean = e.reshape(-1, e.shape[-1]).mean(0).cpu()
        torch.save({"qmean": qmean, "counts": counts, "emb_mean": emb_mean, "n_rows": n}, out / "calib.pt")
        done(rows=n, unseen_experts=int((counts == 0).sum()), pooled="over non-special positions and rows of all corpora")
        return

    if a.command == "attr":
        disc = sel_rows("discovery")
        cal = torch.load(base / "calib/calib.pt", weights_only=True)
        emb_mean = cal["emb_mean"].to(m.dev)
        allx = sum(disc.values(), [])
        rng = np.random.default_rng(7)
        K = a.steps
        variants = ["relp", "grad", "grad_rw"]
        res = {}
        for c in CORPORA:
            rs = disc[c]
            acc = {}
            for c0 in range(0, len(rs), a.chunk):
                part = rs[c0:c0 + a.chunk]
                n = len(part)
                A = R.ids_tensor(part).to(m.dev)
                others = [allx[j] for j in rng.integers(0, len(allx), size=n)]
                others = [o if o["row_id"] != part[i]["row_id"] else allx[(allx.index(o) + 1) % len(allx)] for i, o in enumerate(others)]
                Rr = R.ids_tensor(others).to(m.dev)
                with torch.no_grad():
                    eA = torch.nn.functional.embedding(A, m.embed)
                    eB = torch.where(pool_t.to(m.dev)[None, :, None], emb_mean.to(eA.dtype)[None, None], eA)
                    pts = [eB] + [(eB.float() + (j / K) * (eA.float() - eB.float())).to(eA.dtype) for j in range(1, K)] + [eA]
                    pts += [torch.zeros_like(eA), torch.nn.functional.embedding(Rr, m.embed)]
                    h = torch.cat(pts)
                    tg = [r["target_id"] for r in part]
                    ids = torch.cat([A] * (K + 2) + [Rr]).cpu()
                    g = Group("attr", ids, tg * (K + 3), [V] * (n * (K + 3)), record_h_in=True)
                    cos, sin = m.rope(T, h)
                    mask = m.causal_mask(h.shape[0], T, h.dtype)
                    for l, w in m.stream():
                        g.h_in.append(h)
                        h, _ = m.layer(h, w, cos, sin, mask)
                        del w
                    g.h = h
                    g.delta = m.readout(h, g.target, g.foil)
                pt = path_triples(n, K)
                ar = torch.arange(n)
                xr, zr, rr = K * n + ar, (K + 1) * n + ar, (K + 2) * n + ar
                tri = dict(hi=torch.cat([pt["hi"], xr, xr]), lo=torch.cat([pt["lo"], zr, rr]), coef=torch.cat([pt["coef"], xr, xr]),
                           weight=torch.cat([pt["weight"], torch.ones(2 * n)]), pair=torch.cat([pt["pair"], n + ar, 2 * n + ar]),
                           n_pairs=3 * n)
                pool = pool_t[None].expand(3 * n, T)
                bk = multi_backward(m, g, tri, pool, variants)
                Fv = g.delta.float().cpu().view(K + 3, n)
                for v in variants:
                    pe = bk[v]["pair_expert"]                                  # [3n, L, T, E]
                    for kk, name in enumerate(("path", "zero", "resample")):
                        x = pe[kk * n:(kk + 1) * n]
                        acc.setdefault(f"{v}|{name}|pf", []).append(x.sum(2))            # [n, L, E] position-free
                        acc.setdefault(f"{v}|{name}|final", []).append(x[:, :, -1])      # [n, L, E]
                        acc.setdefault(f"{v}|{name}|pos", []).append(x.sum(0)[None])     # [1, L, T, E] (sum over rows)
                acc.setdefault("F", []).append(Fv.t())                                   # [n, K + 3]
                del g, bk, h, pts
                torch.cuda.empty_cache()
                print(f"attr {c} {min(len(rs), c0 + a.chunk)}/{len(rs)} ({time.time() - t0:.0f}s)", flush=True)
            res[c] = {k_: torch.cat(v_).numpy() for k_, v_ in acc.items()}
            res[c]["row_id"] = np.array([r["row_id"] for r in rs])
        for c, d in res.items():
            d = dict(d)
            for k_ in [k_ for k_ in d if k_.endswith("|pos")]:
                d[k_] = d[k_].sum(0)
            np.savez_compressed(out / f"scores_{c}.npz", **{k_.replace("|", "__"): v_ for k_, v_ in d.items()})
        done(rows={c: len(disc[c]) for c in CORPORA}, steps=K, variants=variants,
             arrays="<variant>__<baseline>__{pf [n, L, E] sum over positions, final [n, L, E], pos [L, T, E] summed over rows}; "
                    "F [n, K + 3] = metric at rows (mean-emb path 0..K, zero input, resample)",
             baselines="path = mean-embedding input -> prompt (K steps, trapezoid); zero = all-zero embedding input (q = 0 exactly); "
                       "resample = another random discovery prompt (its q estimates the dataset mean)")
        return

    # ---- eval
    test = sel_rows("test")
    rows = sum(test.values(), [])
    disc = sel_rows("discovery")
    cal = torch.load(base / "calib/calib.pt", weights_only=True)
    qmean = cal["qmean"][:, None].expand(m.L, T, m.E, m.I)
    sc = {c: np.load(base / f"attr/scores_{c}.npz") for c in CORPORA}
    rt = torch.load(base / "scan/routes.pt", weights_only=True)
    pos_of = {rid: i for i, rid in enumerate(rt["row_ids"])}
    freq = {}
    for c in CORPORA:
        ti = rt["topi"][[pos_of[r["row_id"]] for r in disc[c]]][:, :, pool_t].long()    # [n, L, T', k]
        f_ = torch.zeros(m.L, m.E)
        for l in range(m.L):
            f_[l] = torch.bincount(ti[:, l].reshape(-1), minlength=m.E).float() / ti[:, l, :, 0].numel()
        freq[c] = f_                                                                       # share of tokens routed to (l, e)
    eps = 0.01 * m.k / m.E
    elig = torch.ones(m.L, m.E, dtype=torch.bool)
    Label = namedtuple("Label", "ranking seed budget")
    orders, masks = {}, {}
    for c in CORPORA:
        oth = torch.stack([freq[o] for o in CORPORA if o != c]).mean(0)
        vals = {"freq": freq[c], "spec": torch.log((freq[c] + eps) / (oth + eps))}
        for key, name in (("relp__zero__pf", "relp_zero"), ("grad__zero__pf", "grad_zero"), ("relp__resample__pf", "relp_resample"),
                          ("grad__resample__pf", "grad_resample"), ("grad_rw__path__pf", "ig_mean"), ("relp__path__pf", "relp_path_mean")):
            vals[name] = torch.tensor(sc[c][key].mean(0))
        for name, v_ in vals.items():
            o = torch.argsort(-v_.reshape(-1).double(), stable=True)
            orders[f"{c}|{name}"] = o
            for b in BUDGETS:
                cm = torch.zeros(m.L * m.E, dtype=torch.bool)
                cm[o[:b]] = True
                masks[Label(f"{c}|{name}", 0, b)] = cm.view(m.L, m.E)
                if name == "relp_zero":
                    for seed in (101, 102):
                        gen = torch.Generator().manual_seed(seed + b)
                        masks[Label(f"{c}|random", seed, b)] = S.random_matched(cm.view(m.L, 1, m.E), elig[:, None, :], gen)[:, 0, :]
    S.write_json(out / "rankings.json", {k_: [[int(i_) // m.E, int(i_) % m.E] for i_ in o.tolist()[:100]] for k_, o in orders.items()})
    torch.save({"freq": {c: freq[c] for c in CORPORA}}, out / "routing_freq.pt")
    R.KINDS = ("remove", "keep")
    job = {"masks": masks, "unit": "expert_all_positions", "baseline": "mean_q_routed", "qmean": qmean}
    per_label = 2 * len(rows) * T * (m.k * m.I + m.k * m.H) * 2
    lpp = max(1, int(a.label_bytes // per_label))
    labs = list(masks)
    recs = []
    for c0 in range(0, len(labs), lpp):
        sub = {**job, "masks": {k_: masks[k_] for k_ in labs[c0:c0 + lpp]}}
        recs += [r_ for r_ in R.evaluate(m, rows, [sub], "non_special", a.eval_chunk)[0]]
        print(f"labels {min(len(labs), c0 + lpp)}/{len(labs)} ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
    corp = {r["row_id"]: r["corpus"] for r in rows}
    df = pd.DataFrame(recs)
    df["corpus"] = df.row_id.map(corp)
    df.to_parquet(out / "interventions.parquet", index=False)
    done(rows=len(rows), labels=len(masks), budgets=BUDGETS, interventions="remove / keep, dataset-mean ablation (pooled E[q | routed])")


if __name__ == "__main__":
    main()
