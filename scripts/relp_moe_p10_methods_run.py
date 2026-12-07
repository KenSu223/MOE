#!/usr/bin/env python3
"""Phase 10 GPU runner of agent p10-methods (docs/relp_moe_phase10_plan.md, items X2, X6, X8, X10) on the SVA manifests
(paper profile). Engines, Phase-7/8/9 runners and moetrace modules are imported, never modified. Works on MoE checkpoints
(RuleRelP), dense Qwen3 / Mistral (relp_dense_stream) and Llama (scripts/relp_p10_llama_engine.py); the verification gate is
the one of the Phase-7 runners (identity incl. the dense / Llama engine hashes).

  x8      joint-effect reference at the early site: the first --pairs discovery pairs; units = experts routed at the changed
          (subject) token in A or B at --layers (dense: the MLP of each layer); exact metric of every subset (2^n if
          n <= --max-exact) or of a sampled plan (empty, full, singles, leave-one-out, all pairs, all leave-two-out, the
          prefixes of --perms antithetic permutations, and the top-K sets of every available method's per-pair ranking).
          -> units.parquet, subsets.parquet (pair, mask, size, margin), perms.npz, cases.parquet
  x8sub   exact sub-game for a sampled X8 cell: per pair the --sub-units units with the largest sampled Shapley value (from
          <phase7-dir>/p10_x8), all 2^n subsets of them (the other units stay unpatched) -> p10_x8sub in the x8 file format
          (units, subsets, cases; mode 'exact'), so scripts/relp_moe_p10_methods_x8_analyze.py --sub p10_x8sub gives exact
          interaction indices and the coalition-size profile of the sub-game
  x8greedy forward greedy sets for the sampled (non-exhaustive) X8 cells: from <phase7-dir>/p10_x8's units, --greedy-steps
          passes; each adds to every pair's current set the unit with the largest exact value -> greedy.parquet
  igact   IG over the activations (moetrace.relp_moe_p10_methods.ig_activations_sel): --layers (default all), --steps N,
          gradients at alpha = 0..1 so that both endpoint conventions (from B = ours, from A = the authors') come from one run;
          --variants grad_rw (Marks et al.) and relp (the authors' hybrid) -> scores_igact.npz (columns <variant>_<B|A>), F.npy;
          --neurons: also neuron-level scores (mean over the pairs) -> neurons_igact.npz (top neurons per column, see save_top)
  neurons X6: neuron-level scores of the first --pairs discovery pairs (default all) for the plain gradient and RelP at
          endpoint B, IG over the inputs (standard form = EAP-IG; path-integral form = conductance) and RelP + input
          interpolation (path-integral form), --path-steps steps -> neurons.npz (top neurons per method), support.npz
  naddback X6: held-out (validation + test) neuron add-back under the four interventions (denoise = rescue, noise = disruption,
          keep = faithfulness, remove = completeness; mean_q_routed baseline as the protocol) for the neuron rankings of
          RelP (protocol |value| order and signed), p10_neurons (signed) and IG over the activations (signed; p10_igact10 or
          --igact-sub), with matched random sets -> interventions.parquet, summary.json
  path    X10: input-interpolation scores with few steps, all discovery pairs: ONE path forward with --path-steps points
          (default 4) and ONE reverse stream give, for every k in --coarse (default 1 2 4), the path-integral and the standard
          form anchored at B (left Riemann), at A (right) and the trapezoid, for the rules relp (= RelP + input interpolation)
          and grad_rw (= IG over the inputs) -> scores_path.npz columns <rule>_<path|std><k>_<B|A|T>, F along the path
  cfrules X10 addition: single-pass product-rule variants (moetrace.relp_moe_p10_methods.CF_RULES: relp_cf, relp_cf_rw,
          relp_gatedet, relp_lxt) next to relp and relp_nohalf, all discovery pairs, endpoints B and A
          -> scores_B.npz / scores_A.npz (per pair x layer x position x expert), seconds per endpoint
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def load_engine(model_dir, dtype):
    """(engine with switchable rules, identity_extra function) for MoE, dense Qwen3 / Mistral and Llama checkpoints."""
    import torch
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    if cfg["architectures"][0] == "LlamaForCausalLM":
        import relp_p10_llama_engine as LL
        return LL.load_engine(str(Path(model_dir).resolve()), "cuda", getattr(torch, dtype), True), LL.identity_extra
    from moetrace import relp_dense_stream as D
    return D.load_engine(str(Path(model_dir).resolve()), "cuda", getattr(torch, dtype), True), D.identity_extra


def save_top(path, means: dict, keep: int):
    """Sparse store of neuron-level scores: per method the union of the top `keep` neurons by |value| and by signed value.
    Arrays <method>_idx (flat index into shape) and <method>_val, plus shape and the number / |sum| of non-zero entries."""
    import numpy as np
    import torch
    arrs, shape = {}, None
    for k_, x_ in means.items():
        shape = x_.shape
        f = x_.reshape(-1).float()
        nz = int((f != 0).sum())
        kk = min(keep, nz)
        ia = torch.topk(f.abs(), kk).indices if kk else torch.empty(0, dtype=torch.long)
        isg = torch.topk(f, kk).indices if kk else torch.empty(0, dtype=torch.long)
        idx = torch.unique(torch.cat([ia, isg]))
        arrs[f"{k_}_idx"] = idx.numpy().astype(np.int64)
        arrs[f"{k_}_val"] = f[idx].numpy().astype(np.float32)
        arrs[f"{k_}_nonzero"] = np.array(nz)
        arrs[f"{k_}_abs_total"] = np.array(float(f.abs().sum()))
    np.savez_compressed(path, shape=np.array(shape), methods=np.array(list(means)), **arrs)


def load_top(path, method, shape=None):
    """Dense float64 tensor (zeros outside the stored top neurons) from save_top's file."""
    import numpy as np
    import torch
    z = np.load(path)
    shp = tuple(int(x) for x in z["shape"])
    x = torch.zeros(int(np.prod(shp)), dtype=torch.float64)
    x[torch.from_numpy(z[f"{method}_idx"])] = torch.from_numpy(z[f"{method}_val"]).double()
    return x.view(shp)


def naddback(a, m, S, R, out, done, log):
    """X6: neuron-level held-out add-back (all four interventions) under several methods' neuron rankings."""
    import time
    from collections import namedtuple
    import numpy as np
    import pandas as pd
    import torch
    from relp_moe_p8_run import load_rows
    t0 = time.time()
    p7 = a.phase7_dir
    rows, split_of = load_rows(S, a.manifest_dir, a.task, ["validation", "test"])
    agg = torch.load(p7 / "score_zero/aggregate.pt", map_location="cpu", weights_only=True)
    elig = agg["support"]                                                     # [L, T, E, I]
    vals = {"relp": agg["mean"]}
    del agg
    vals["relp_B"] = torch.load(p7 / "score_endpointB/aggregate.pt", map_location="cpu", weights_only=True)["mean"]
    src = {}
    nf = p7 / "p10_neurons/neurons.npz"
    if nf.exists():
        for meth in ("grad_B", "ig_std", "ig_path", "relp_path"):
            vals[meth] = load_top(nf, meth)
            src[meth] = str(nf)
    gf = p7 / a.igact_sub / "neurons_igact.npz"
    if gf.exists():
        for meth, col in (("igact", "grad_rw_B"), ("igact_A", "grad_rw_A"), ("hybrid", "relp_B")):
            vals[meth] = load_top(gf, col)
            src[meth] = str(gf)
    for k_, v_ in vals.items():
        if tuple(v_.shape) != tuple(elig.shape):
            raise ValueError(f"{k_}: shape {tuple(v_.shape)} != support {tuple(elig.shape)}")
    cand = torch.where(elig.reshape(-1))[0]
    order = {"relp": S.rank_indices(vals["relp"], elig, max(a.budgets))}       # the protocol's |value| order
    for k_, v_ in vals.items():
        x = v_.reshape(-1)[cand]
        order[f"{k_}_signed"] = cand[torch.argsort(-x, stable=True)[:max(a.budgets)]]
    plan = json.loads((p7 / "score_mean/selection_plan.json").read_text())
    qmean = torch.load(p7 / "score_mean/aggregate.pt", map_location="cpu", weights_only=True)["qmean"]
    Label = namedtuple("Label", "ranking seed budget")
    masks = {}
    n_el = int(elig.sum())
    for name, o in order.items():
        for b in a.budgets:
            if b > len(o) or b >= n_el:
                continue
            c_ = torch.zeros_like(elig)
            c_.reshape(-1)[o[:b]] = True
            masks[Label(name, 0, b)] = c_
            if name == "relp_B_signed":
                for seed in plan["random_seeds"]:
                    masks[Label("random", seed, b)] = S.random_matched(c_, elig, torch.Generator().manual_seed(seed + b))
    S.write_json(out / "rankings.json", {k_: o.tolist()[:max(a.budgets)] for k_, o in order.items()})
    log(f"naddback: {len(order)} rankings, {len(masks)} labels, {n_el} eligible neurons, {len(rows)} held-out rows")
    job = {"masks": masks, "unit": "neuron", "baseline": "mean_q_routed", "qmean": qmean}
    T_ = len(rows[0]["input_ids"])
    per_label = 4 * len(rows) * T_ * (m.k * m.I + m.k * m.H) * 2
    lpp = max(1, int(a.label_gb * 1e9 // per_label))
    labs = list(masks)
    rr = []
    for c0 in range(0, len(labs), lpp):
        sub = {**job, "masks": {k_: masks[k_] for k_ in labs[c0:c0 + lpp]}}
        rr += [r_ for r_ in R.evaluate(m, rows, [sub], "non_special", a.eval_chunk)[0] if r_["ranking"] is not None]
        log(f"labels {min(len(labs), c0 + lpp)}/{len(labs)} ({time.time() - t0:.0f}s)")
        torch.cuda.empty_cache()
    ids = [x["row_id"] for x in rows]
    for r_ in rr:
        r_["unit"] = "neuron"
        r_["split"] = split_of[ids.index(r_["row_id"])]
    summ = []
    for sp in ("validation", "test", "all"):
        sub = [r_ for r_ in rr if sp == "all" or r_["split"] == sp]
        for s_ in S.summarize(sub):
            summ.append({**s_, "unit": "neuron", "split": sp})
    pd.DataFrame(rr).to_parquet(out / "interventions.parquet", index=False)
    S.write_json(out / "summary.json", summ)
    done(rows=len(rows), rankings=list(order), sources=src, budgets=a.budgets, eligible=n_el,
         ranking_note="relp = the protocol's |mean score| order (endpoint A); *_signed = helpful neurons first; "
                      "random = matched to relp_B_signed (same layer / position counts)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("x8", "x8greedy", "x8sub", "igact", "neurons", "naddback", "path", "cfrules"))
    p.add_argument("--sub-units", type=int, default=8, help="x8sub: top units by sampled Shapley value (all 2^n subsets)")
    p.add_argument("--greedy-steps", type=int, default=8, help="x8greedy: forward greedy steps (one pass each)")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--verification", type=Path, required=True)
    p.add_argument("--phase7-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--pairs", type=int, default=40, help="first N discovery pairs")
    p.add_argument("--layers", type=int, nargs="*", default=None, help="x8: default 0 1 2; igact: default all layers")
    p.add_argument("--max-exact", type=int, default=10, help="x8: all 2^n subsets when n <= this")
    p.add_argument("--perms", type=int, default=100, help="x8: sampled permutations (antithetic pairs) when n > --max-exact")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group-rows", type=int, default=2048)
    p.add_argument("--steps", type=int, default=10, help="igact: N")
    p.add_argument("--variants", nargs="+", default=["grad_rw", "relp"])
    p.add_argument("--chunk", type=int, default=4, help="igact / neurons: pairs per pass")
    p.add_argument("--neurons", action="store_true", help="igact: also neuron-level scores")
    p.add_argument("--keep", type=int, default=20000, help="top neurons stored per method (by |value| and by signed value)")
    p.add_argument("--path-steps", type=int, default=8, help="neurons: steps; path: steps of the one fine forward")
    p.add_argument("--coarse", type=int, nargs="+", default=[1, 2, 4], help="path: step counts read from the fine forward")
    p.add_argument("--igact-sub", default="p10_igact10", help="naddback: run dir of IG over the activations (neurons_igact.npz)")
    p.add_argument("--budgets", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000])
    p.add_argument("--eval-chunk", type=int, default=1040)
    p.add_argument("--label-gb", type=float, default=4.0, help="naddback: memory budget per evaluation pass")
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    import relp_sva_moe_run as R
    import relp_moe_p10_methods_common as C
    from moetrace import relp_moe_p10_methods as M
    meta, _ = S.read_split(a.manifest_dir, a.task, "calibration")
    S.check_tokenizer_files(a.model_dir, meta)
    m, ident_extra = load_engine(a.model_dir, a.dtype)
    ident = {**R.identity(m, a.model_dir, S), **ident_extra(m)}
    v = json.loads(a.verification.read_text())
    if not v.get("passed") or v["identity"] != ident or v["task"] != a.task or v["manifest_sha256"] != S.sha(a.manifest_dir / "manifest.json"):
        p.error("Verification is failed, stale, or for another model/task/manifest/runtime")
    out = a.output_dir
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "task": a.task,
              "manifest_sha256": S.sha(a.manifest_dir / "manifest.json"), "identity": ident,
              "verification_sha256": S.sha(a.verification), "script_sha256": S.sha(__file__),
              "p10_module_sha256": S.sha(ROOT / "moetrace/relp_moe_p10_methods.py"), "status": "running"}
    S.write_json(out / "run_meta.json", common)
    t0 = time.time()
    done = lambda **kw: S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, **kw})
    _, rows = S.read_split(a.manifest_dir, a.task, "discovery")
    rows = rows[:a.pairs] if a.pairs > 0 else rows
    n = len(rows)
    A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
    T = A.shape[1]
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    log = lambda s: print(s, flush=True)

    if a.command == "igact":
        pm = R.pool_mask(rows, "non_special")
        res = M.ig_activations_sel(m, A, Bb, tg, fo, pm, n_steps=a.steps, variants=tuple(a.variants), chunk=a.chunk,
                                   layers=a.layers, neuron_total=a.neurons, log=log)
        import relp_moe_p8_data as D8
        D8.save_sparse(out / "scores_igact.npz", {f"{v_}_{e}": res[f"{v_}_{e}"] for v_ in a.variants for e in ("B", "A")})
        np.save(out / "F.npy", res["F"].numpy())
        if a.neurons:
            save_top(out / "neurons_igact.npz", {k_: x_ / n for k_, x_ in res["neuron"].items()}, a.keep)
        Fm = res["F"].numpy()
        lay = res["layers"]
        exact_layer = Fm[:, :, -1] - Fm[:, :, 0]                                   # [n, len(lay)]
        comp = {}
        for v_ in a.variants:
            for e in ("B", "A"):
                tot = res[f"{v_}_{e}"][:, lay].sum((2, 3)).numpy()
                comp[f"{v_}_{e}"] = {"pearson": float(np.corrcoef(tot.ravel(), exact_layer.ravel())[0, 1]),
                                     "sum_ratio": float(tot.sum() / exact_layer.sum())}
        done(rows=n, steps=a.steps, variants=a.variants, layers=lay, completeness=comp,
             completeness_note="per (pair, layer): summed scores vs F(alpha = 1) - F(alpha = 0) (exact whole-layer MoE-output patch)",
             score="sum_j w_j lambda_l(alpha_j, t) . (c_e^A(t) - c_e^B(t)); end B: alpha_j = 0..(N-1)/N (ours), end A: 1/N..1 (authors')")
        log(f"igact done in {time.time() - t0:.0f}s; completeness {comp}")
        return

    if a.command == "neurons":
        from moetrace.relp_moe_p8 import endpoint_triples, multi_backward, path_forward, path_triples
        from moetrace.relp_moe_p9 import standard_triples
        from moetrace.relp_moe_stream import Group, forward_pass
        pm = R.pool_mask(rows, "non_special")
        K = a.path_steps
        tot, support = {}, None
        def add(name, x):
            tot[name] = x.float() if name not in tot else tot[name] + x.float()
        for c0 in range(0, n, a.chunk):
            c1 = min(n, c0 + a.chunk)
            nc = c1 - c0
            Ac, Bc, tgc, foc, pmc = A[c0:c1], Bb[c0:c1], tg[c0:c1], fo[c0:c1], pm[c0:c1]
            g = Group("score", torch.cat([Ac, Bc]), tgc + tgc, foc + foc, record_h_in=True)
            forward_pass(m, [g])
            r = multi_backward(m, g, endpoint_triples(nc, "B"), pmc, ["relp", "grad"], neuron_agg=("relp", "grad"))
            add("relp_B", r["relp"]["total"]); add("grad_B", r["grad"]["total"])
            support = r["support"] if support is None else support | r["support"]
            del g, r
            gp = path_forward(m, Ac, Bc, tgc, foc, K)
            r = multi_backward(m, gp, path_triples(nc, K), pmc, ["relp", "grad_rw"], neuron_agg=("relp", "grad_rw"))
            add("relp_path", r["relp"]["total"]); add("ig_path", r["grad_rw"]["total"])
            del r
            r = multi_backward(m, gp, standard_triples(nc, K), pmc, ["relp", "grad_rw"], neuron_agg=("grad_rw",))
            add("ig_std", r["grad_rw"]["total"])
            del r, gp
            torch.cuda.empty_cache()
            log(f"neurons: pairs {c1}/{n} ({time.time() - t0:.0f}s)")
        means = {k_: x_ / n for k_, x_ in tot.items()}
        save_top(out / "neurons.npz", means, a.keep)
        np.savez_compressed(out / "support.npz", packed=np.packbits(support.numpy().reshape(-1)), shape=np.array(support.shape))
        chk = {}
        ref = a.phase7_dir / "score_endpointB/aggregate.pt"
        if ref.exists() and a.pairs <= 0:
            rm = torch.load(ref, map_location="cpu", weights_only=True)["mean"].float()
            x, y = means["relp_B"].reshape(-1), rm.reshape(-1)
            nz = (x != 0) | (y != 0)
            chk = {"relp_B_vs_phase7_endpointB_pearson": float(np.corrcoef(x[nz].numpy(), y[nz].numpy())[0, 1]),
                   "max_abs_diff": float((x - y).abs().max()), "ref_max_abs": float(y.abs().max())}
            log(f"check vs Phase-7 endpoint-B aggregate: {chk}")
        done(rows=n, path_steps=K, methods=sorted(means), check=chk, keep=a.keep,
             score="mean over pairs of the per-neuron score; relp_B / grad_B: (q_A - q_B) beta_B; ig_path / relp_path: "
                   "sum_j (q_{j+1} - q_j) (beta_j + beta_{j+1}) / 2 (rules grad_rw / relp); ig_std: (q_A - q_B) mean_j beta_j")
        return

    if a.command == "naddback":
        return naddback(a, m, S, R, out, done, log)

    if a.command == "cfrules":
        from moetrace.relp_moe_p8 import endpoint_triples, multi_backward
        from moetrace.relp_moe_stream import Group, forward_pass
        import relp_moe_p8_data as D8
        mv = M.cf_view(m)
        pm = R.pool_mask(rows, "non_special")
        vs = ["relp", "relp_nohalf", "relp_cf", "relp_cf_rw", "relp_gatedet", "relp_lxt"]
        pe = {ep: {v_: [] for v_ in vs} for ep in "BA"}
        secs = {"forward": 0.0, "B": 0.0, "A": 0.0}
        for c0 in range(0, n, a.chunk):
            c1 = min(n, c0 + a.chunk)
            nc = c1 - c0
            tf = time.time()
            g = Group("score", torch.cat([A[c0:c1], Bb[c0:c1]]), tg[c0:c1] + tg[c0:c1], fo[c0:c1] + fo[c0:c1], record_h_in=True)
            forward_pass(mv, [g])
            secs["forward"] += time.time() - tf
            for ep in "BA":
                tb = time.time()
                r = multi_backward(mv, g, endpoint_triples(nc, ep), pm[c0:c1], vs)
                for v_ in vs:
                    pe[ep][v_].append(r[v_]["pair_expert"])
                secs[ep] += time.time() - tb
                del r
            del g
            torch.cuda.empty_cache()
            log(f"cfrules: pairs {c1}/{n} ({time.time() - t0:.0f}s)")
        for ep in "BA":
            D8.save_sparse(out / f"scores_{ep}.npz", {k_: torch.cat(x_) for k_, x_ in pe[ep].items()})
        done(rows=n, variants=vs, seconds_parts=secs, rules={k_: M.CF_RULES[k_] for k_ in vs if k_ in M.CF_RULES},
             note="one reverse stream per endpoint serves all variants (cost per variant ~ one RelP backward)")
        return

    if a.command == "path":
        from moetrace.relp_moe_p8 import multi_backward, path_forward
        import relp_moe_p8_data as D8
        pm = R.pool_mask(rows, "non_special")
        K = a.path_steps
        vs = ["relp"] + [x for x in a.variants if x != "relp"]
        parts, dl, names = {}, [], None
        for c0 in range(0, n, a.chunk):
            c1 = min(n, c0 + a.chunk)
            nc = c1 - c0
            gp = path_forward(m, A[c0:c1], Bb[c0:c1], tg[c0:c1], fo[c0:c1], K)
            tri, names = M.multi_path_plan(nc, K, tuple(a.coarse))
            r = multi_backward(m, gp, tri, pm[c0:c1].repeat(len(names), 1), vs)
            for c, (k, form, e) in enumerate(names):
                for v_ in vs:
                    parts.setdefault(f"{v_}_{form}{k}_{e}", []).append(r[v_]["pair_expert"][c * nc:(c + 1) * nc])
            dl.append(gp.delta.float().view(K + 1, nc).t().cpu())
            del gp, r
            torch.cuda.empty_cache()
            log(f"path: pairs {c1}/{n} ({time.time() - t0:.0f}s)")
        D8.save_sparse(out / "scores_path.npz", {k_: torch.cat(x_) for k_, x_ in parts.items()},
                       extra={"deltas": torch.cat(dl).numpy()})
        done(rows=n, fine_steps=K, coarse=a.coarse, variants=vs, columns=sorted(parts),
             score="path: sum_j (q_{j+1} - q_j) . beta_c, c = j (B), j + 1 (A), mean (T); std: (q_A - q_B) . mean of beta over "
                   "the k + 1 points with weights of the end convention; coarse k read from the fine forward (stride K / k)")
        return

    if a.command == "x8sub":
        xdir = a.phase7_dir / "p10_x8"
        xm = json.loads((xdir / "run_meta.json").read_text())
        layers, pos = xm["layers"], xm["position"]
        units = pd.read_parquet(xdir / "units.parquet")
        sub = pd.read_parquet(xdir / "subsets.parquet")
        perms = np.load(xdir / "perms.npz")
        n = min(n, int(units.pair.max()) + 1)
        E = max(m.E, 1)
        plan, urows, chosen = [], [], {}
        for i in range(n):
            u = units[units.pair == i].sort_values("unit").reset_index(drop=True)
            si = sub[sub.pair == i]
            v = dict(zip(si["mask"].astype(np.int64).tolist(), si["margin"].tolist()))
            if f"pair{i}" in perms.files:
                phi, _ = M.shapley_permutations(perms[f"pair{i}"], lambda mk: v[mk] - v[0])
            else:                                                     # exhaustive cell: exact Shapley
                tab = np.array([v[mk] - v[0] for mk in range(1 << len(u))])
                phi = M.shapley_exact(tab, len(u))
            top = np.argsort(-phi, kind="stable")[:a.sub_units]
            chosen[i] = [int(x) for x in top]
            for j, x in enumerate(top):
                r = u.iloc[int(x)]
                urows.append(dict(pair=i, row_id=rows[i]["row_id"], unit=j, layer=int(r.layer), expert=int(r.expert),
                                  active_A=bool(r.active_A), active_B=bool(r.active_B), parent_unit=int(x), sampled_shapley=float(phi[x])))
            for mk in range(1 << len(top)):
                plan.append((i, mk))
        Sx = torch.zeros(len(plan), len(layers), E, dtype=torch.bool)
        U = pd.DataFrame(urows)
        for r_, (i, mk) in enumerate(plan):
            ui = U[U.pair == i]
            for j, (l, e) in enumerate(ui[["layer", "expert"]].values.tolist()):
                if mk >> j & 1:
                    Sx[r_, layers.index(l), e] = True
        log(f"x8sub: {len(plan)} subset rows ({n} pairs x 2^{a.sub_units})")
        res = M.subset_margins(m, A[:n], Bb[:n], tg[:n], fo[:n], pos, layers, np.array([i for i, _ in plan]), Sx,
                               group_rows=a.group_rows, log=log)
        mg = res["margin"].numpy()
        pd.DataFrame({"pair": [i for i, _ in plan], "mask": np.array([mk for _, mk in plan], dtype=np.int64),
                      "size": [bin(mk).count("1") for _, mk in plan], "margin": mg}).to_parquet(out / "subsets.parquet", index=False)
        U.to_parquet(out / "units.parquet", index=False)
        pd.DataFrame({"pair": range(n), "row_id": [r["row_id"] for r in rows[:n]], "margin_A": res["margin_A"].numpy(),
                      "margin_B": res["margin_B"].numpy(), "n_units": [len(chosen[i]) for i in range(n)], "mode": ["exact"] * n}
                     ).to_parquet(out / "cases.parquet", index=False)
        np.savez_compressed(out / "perms.npz")
        S.write_json(out / "method_sets.json", {})
        done(rows=n, layers=layers, position=pos, sub_units=a.sub_units, subset_rows=len(plan),
             semantics="sub-game of the top units by sampled Shapley value (p10_x8); the other units stay unpatched (B)")
        return

    if a.command == "x8greedy":
        xdir = a.phase7_dir / "p10_x8"
        xm = json.loads((xdir / "run_meta.json").read_text())
        layers, pos = xm["layers"], xm["position"]
        units = pd.read_parquet(xdir / "units.parquet")
        n = min(n, int(units.pair.max()) + 1)
        U = {i: units[units.pair == i].sort_values("unit")[["layer", "expert"]].values.tolist() for i in range(n)}
        cur = {i: 0 for i in range(n)}
        recs = []
        E = max(m.E, 1)
        for step in range(a.greedy_steps):
            plan = []
            for i in range(n):
                plan.append((i, 0))
                plan.append((i, cur[i]))
                plan += [(i, cur[i] | (1 << x)) for x in range(len(U[i])) if not cur[i] >> x & 1]
            Sx = torch.zeros(len(plan), len(layers), E, dtype=torch.bool)
            for r_, (i, mk) in enumerate(plan):
                for x, (l, e) in enumerate(U[i]):
                    if mk >> x & 1:
                        Sx[r_, layers.index(l), e] = True
            res = M.subset_margins(m, A[:n], Bb[:n], tg[:n], fo[:n], pos, layers, np.array([i for i, _ in plan]), Sx,
                                   group_rows=a.group_rows, log=log)
            mg = res["margin"].numpy()
            by = {}
            for (i, mk), v_ in zip(plan, mg):
                by.setdefault(i, []).append((mk, float(v_)))
            for i in range(n):
                lst = by[i]
                v0 = lst[0][1]
                cands = [(v_ - v0, mk) for mk, v_ in lst[2:]]
                if not cands:
                    continue
                best_v, best_mk = max(cands)
                added = (best_mk & ~cur[i]).bit_length() - 1
                cur[i] = best_mk
                recs.append(dict(pair=i, step=step + 1, unit=added, layer=U[i][added][0], expert=U[i][added][1], mask=best_mk,
                                 value=best_v, current_value_before=lst[1][1] - v0))
            log(f"x8greedy: step {step + 1}/{a.greedy_steps}")
            pd.DataFrame(recs).to_parquet(out / "greedy.parquet", index=False)
        done(rows=n, steps=a.greedy_steps, layers=layers, position=pos,
             semantics="value = F(B with the set patched from A) - F(B), both from the same pass; units = p10_x8/units.parquet")
        return

    # ---- x8
    layers = a.layers if a.layers else [0, 1, 2]
    poss = {tuple(r["changed_positions"]) for r in rows}
    if len(poss) != 1 or len(next(iter(poss))) != 1:
        p.error(f"x8 needs one changed position shared by all rows, got {poss}")
    pos = next(iter(poss))[0]
    dense = getattr(m, "dense", False)
    E = m.E
    if dense:
        ta = tb = torch.zeros(len(layers), n, T, 1, dtype=torch.long)
        lsel = list(range(len(layers)))
    else:
        ta, tb = M.early_routes(m, A, Bb, max(layers))
        lsel = layers
    units = []                                  # per pair: list of (layer, expert, active_A, active_B)
    for i in range(n):
        u = []
        for j, l in enumerate(layers):
            sa, sb = set(ta[lsel[j], i, pos].tolist()), set(tb[lsel[j], i, pos].tolist())
            u += [(l, e, int(e in sa), int(e in sb)) for e in sorted(sa | sb)]
        units.append(u)
    log(f"x8: units per pair min {min(map(len, units))} max {max(map(len, units))}")
    scores = C.method_scores(a.phase7_dir, n, layers, pos, E)
    nrows = scores.pop("_n_rows", {})
    rng = np.random.default_rng(a.seed)
    plan_rows, perms_all, mode = [], {}, []
    ks_grid = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24]
    method_sets = {}
    for i in range(n):
        u = units[i]
        nu = len(u)
        full = (1 << nu) - 1
        if nu <= a.max_exact:
            masks = list(range(1 << nu))
            mode.append("exact")
        else:
            mode.append("sampled")
            ms = {0, full}
            for x in range(nu):
                ms.add(1 << x)
                ms.add(full & ~(1 << x))
                for y in range(x + 1, nu):
                    ms.add((1 << x) | (1 << y))
                    ms.add(full & ~((1 << x) | (1 << y)))
            pl = M.permutation_plan(nu, a.perms, rng)
            perms_all[i] = pl
            ms.update(int(x) for x in M.prefix_masks(pl).ravel())
            for meth, sc in scores.items():
                if i >= nrows.get(meth, n):
                    continue
                vals = np.array([sc[i, layers.index(l), e] for (l, e, _, _) in u])
                order = np.argsort(-vals, kind="stable")
                for K in ks_grid:
                    if K < nu:
                        mk = 0
                        for x in order[:K]:
                            mk |= 1 << int(x)
                        ms.add(mk)
                        method_sets.setdefault(meth, {}).setdefault(i, {})[K] = mk
            masks = sorted(ms)
        for mk in masks:
            plan_rows.append((i, mk))
    R_ = len(plan_rows)
    Sx = torch.zeros(R_, len(layers), max(E, 1), dtype=torch.bool)
    for r_, (i, mk) in enumerate(plan_rows):
        for x, (l, e, _, _) in enumerate(units[i]):
            if mk >> x & 1:
                Sx[r_, layers.index(l), e] = True
    log(f"x8: {R_} subset rows ({sum(md == 'exact' for md in mode)} pairs exact, {sum(md == 'sampled' for md in mode)} sampled)")
    res = M.subset_margins(m, A, Bb, tg, fo, pos, layers, np.array([i for i, _ in plan_rows]), Sx, group_rows=a.group_rows, log=log)
    if not dense:
        mism = int((res["routes_A"][:, :, pos] != ta[layers][:, :, pos]).any(-1).sum()
                   + (res["routes_B"][:, :, pos] != tb[layers][:, :, pos]).any(-1).sum())
    else:
        mism = 0
    mg = res["margin"].numpy()
    pd.DataFrame({"pair": [i for i, _ in plan_rows], "mask": np.array([mk for _, mk in plan_rows], dtype=np.int64),
                  "size": [bin(mk).count("1") for _, mk in plan_rows], "margin": mg}).to_parquet(out / "subsets.parquet", index=False)
    pd.DataFrame([dict(pair=i, row_id=rows[i]["row_id"], unit=x, layer=l, expert=e, active_A=bool(aa), active_B=bool(bb))
                  for i in range(n) for x, (l, e, aa, bb) in enumerate(units[i])]).to_parquet(out / "units.parquet", index=False)
    pd.DataFrame({"pair": range(n), "row_id": [r["row_id"] for r in rows], "margin_A": res["margin_A"].numpy(),
                  "margin_B": res["margin_B"].numpy(), "n_units": [len(u) for u in units], "mode": mode}
                 ).to_parquet(out / "cases.parquet", index=False)
    np.savez_compressed(out / "perms.npz", **{f"pair{i}": pl for i, pl in perms_all.items()})
    S.write_json(out / "method_sets.json", {k_: {str(i): v_ for i, v_ in d_.items()} for k_, d_ in method_sets.items()})
    done(rows=n, layers=layers, position=pos, subset_rows=R_, route_mismatch_base_vs_units=mism, max_exact=a.max_exact,
         perms=a.perms, methods_for_sets=sorted(scores), method_rows=nrows,
         semantics="margin of input B with the selected experts' contributions at (layer, position) replaced by the A run's "
                   "(complete replacement; downstream routing recomputed); v(S) = margin(S) - margin(empty) of the same pair")
    log(f"x8 done in {time.time() - t0:.0f}s ({R_} rows, route mismatches {mism})")


if __name__ == "__main__":
    main()
