#!/usr/bin/env python3
"""Phase 10, agent p10-methods: X6 / X10 on tasks whose prompts vary in length (stage-3 / step-4 manifests; CounterFact under
results/relp_p8/<model>/counterfact, step-4 tasks under results/relp_p9/<model>/<task>). Rows are bucketed by length and
buckets share passes over the checkpoint (relp_moe_p8.lockstep), as in scripts/relp_moe_p8_run3.py, whose helpers are
imported (meta_of, buckets_of, reduce_pe); no earlier runner or engine file is modified. Units: role 0 = subject (last changed
token), role 1 = final token. Gate: <base-dir>/verify/verification.json (identity incl. the dense / Llama engine hashes).

  rules    discovery: role-level scores of RelP, no half rule and the single-pass product-rule variants of
           moetrace.relp_moe_p10_methods.CF_RULES at endpoints B and A -> p10_cfrules/scores_{B,A}.npz
  path     discovery: ONE path forward with --path-steps points (default 4) and one reverse stream -> coarse k = 1, 2, 4,
           path-integral / standard form, ends B / A / T, rules relp and grad_rw -> p10_path/scores_path.npz
  addback  validation + test: role-unit rankings (signed; RelP's |value| order as the protocol reference) from rules/,
           path/ (8 steps), patch/ (exact grid), p10_path/, p10_cfrules/; rescue / disruption (relp_moe_p8.evaluate_roles)
           and keep / remove (relp_moe_p10_eval.run_addback_kr, calibration clean mean by position class) -> p10_repair/
  neurons  discovery: neuron-level scores at the two roles (RelP and plain gradient at endpoint B; IG over the inputs in both
           forms and RelP + input interpolation, 8 steps) -> p10_neurons/neurons.npz, support.npz
  naddback validation + test: neuron rankings at the roles, rescue / disruption (relp_moe_p10_methods.evaluate_roles_n)
           -> p10_naddback/
"""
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

ROLE_BUDGETS = [1, 2, 5, 10, 20, 50, 100, 200]
NEURON_BUDGETS = [1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
CF_VARIANTS = ["relp", "relp_nohalf", "relp_cf", "relp_cf_rw", "relp_gatedet", "relp_lxt"]
PATH_COLS = ["relp_path1_T", "relp_path2_T", "relp_path4_T", "relp_path2_B", "relp_path2_A", "relp_path4_B", "relp_path4_A",
             "relp_std2_T", "relp_std4_T", "grad_rw_path2_T", "grad_rw_path4_T", "grad_rw_std2_T", "grad_rw_std4_T"]
SUBDIR = {"rules": "p10_cfrules", "path": "p10_path", "addback": "p10_repair", "neurons": "p10_neurons", "naddback": "p10_naddback"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=tuple(SUBDIR))
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--out-sub", default=None)
    p.add_argument("--path-steps", type=int, default=None, help="path: 4 (fine forward); neurons: 8")
    p.add_argument("--chunk", type=int, default=50, help="pairs per chunk inside a bucket (path / neurons)")
    p.add_argument("--bucket-batch", type=int, default=0, help="length buckets per lockstep pass (0 = all)")
    p.add_argument("--group-batch", type=int, default=8, help="neurons: (length, subject position) groups per pass")
    p.add_argument("--keep", type=int, default=20000)
    p.add_argument("--kr-gb", type=float, default=5.0)
    p.add_argument("--no-kr", action="store_true", help="addback: rescue / disruption only")
    p.add_argument("--max-rows", type=int, default=0, help="smoke only")
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace import relp_moe_p10_methods as M
    from moetrace.relp_moe_p8 import endpoint_triples, evaluate_roles, lockstep, multi_backward, path_forward, path_triples
    from moetrace.relp_moe_stream import Group, forward_pass
    import relp_sva_moe_run as R
    import relp_moe_p8_run as P2
    import relp_moe_p10_methods_run as RUN
    from relp_moe_p8_run3 import buckets_of, meta_of, reduce_pe
    out = a.base_dir / (a.out_sub or SUBDIR[a.command])
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, ident_extra = RUN.load_engine(a.model_dir, "bfloat16")
    meta, calibration = S.read_split(a.manifest_dir, a.task, "calibration")
    S.check_tokenizer_files(a.model_dir, meta)
    ident = {**R.identity(m, a.model_dir, S), **ident_extra(m)}
    vfile = a.base_dir / "verify/verification.json"
    v = json.loads(vfile.read_text())
    if not v.get("passed") or v["identity"] != ident or v["task"] != a.task or v["manifest_sha256"] != S.sha(a.manifest_dir / "manifest.json"):
        p.error("Verification is failed, stale, or for another model/task/manifest/runtime")
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "task": a.task, "identity": ident,
              "manifest_sha256": S.sha(a.manifest_dir / "manifest.json"), "verification_sha256": S.sha(vfile),
              "script_sha256": S.sha(__file__), "p10_module_sha256": S.sha(ROOT / "moetrace/relp_moe_p10_methods.py"), "status": "running"}
    S.write_json(out / "run_meta.json", common)
    log = lambda s_: print(f"{s_} ({time.time() - t0:.0f}s)", flush=True)

    def done(**kw):
        S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, **kw})
        log(f"{a.command} done")

    def tensors(rs):
        return R.ids_tensor(rs), R.ids_tensor(rs, True), [r["target_id"] for r in rs], [r["foil_id"] for r in rs]

    def run_buckets(mm, rows, job, batch=0):
        items = list(buckets_of(rows).items())
        step = batch if batch and batch > 0 else len(items)
        res = {}
        for i0 in range(0, len(items), step):
            part = items[i0:i0 + step]
            rr = lockstep(mm, [lambda mp, idx=idx: job(mp, [rows[i] for i in idx], idx) for _, idx in part])
            res.update({T: (idx, r) for (T, idx), r in zip(part, rr)})
            torch.cuda.empty_cache()
            if step < len(items):
                log(f"buckets {min(len(items), i0 + step)}/{len(items)}")
        return res

    def scatter(n, parts):
        full = None
        for idx, arr in parts:
            arr = np.asarray(arr)
            if full is None:
                full = np.zeros((n,) + arr.shape[1:], dtype=arr.dtype)
            full[np.asarray(idx)] = arr
        return full

    disc, _ = P2.load_rows(S, a.manifest_dir, a.task, ["discovery"], a.max_rows)
    nd = len(disc)

    # ------------------------------------------------------------------ rules / path (role-level scores)
    if a.command in ("rules", "path"):
        mv = M.cf_view(m)
        K = a.path_steps or 4

        def job(mp, rs, idx):
            A, Bb, tg, fo = tensors(rs)
            n = len(rs)
            ms = [meta_of(r) for r in rs]
            pm = R.pool_mask(rs, "non_special")
            o = {}
            if a.command == "rules":
                g = Group("score", torch.cat([A, Bb]), tg + tg, fo + fo, record_h_in=True)
                forward_pass(mp, [g])
                for ep in "BA":
                    res = multi_backward(mp, g, endpoint_triples(n, ep), pm, CF_VARIANTS)
                    for v_ in CF_VARIANTS:
                        o[(ep, v_)] = reduce_pe(res[v_]["pair_expert"], ms)
                    del res
                del g
            else:
                parts = {}
                for c0 in range(0, n, a.chunk):
                    c1 = min(n, c0 + a.chunk)
                    nc = c1 - c0
                    gp = path_forward(mp, A[c0:c1], Bb[c0:c1], tg[c0:c1], fo[c0:c1], K)
                    tri, names = M.multi_path_plan(nc, K, (1, 2, 4))
                    res = multi_backward(mp, gp, tri, pm[c0:c1].repeat(len(names), 1), ["relp", "grad_rw"])
                    for c, (k, form, e) in enumerate(names):
                        for v_ in ("relp", "grad_rw"):
                            parts.setdefault(f"{v_}_{form}{k}_{e}", []).append(res[v_]["pair_expert"][c * nc:(c + 1) * nc])
                    del gp, res
                    torch.cuda.empty_cache()
                for col, x in parts.items():
                    o[("P", col)] = reduce_pe(torch.cat(x), ms)
            torch.cuda.empty_cache()
            return o
        res = run_buckets(mv, disc, job, a.bucket_batch)
        cols = sorted({k_[1] for r in res.values() for k_ in r[1]})
        for ep in (("B", "A") if a.command == "rules" else ("P",)):
            arrays = {}
            for c in cols:
                for j, part in enumerate(("role", "all", "cls")):
                    arrays[f"v_{c}_{part}"] = scatter(nd, [(idx, r[(ep, c)][j].numpy()) for idx, r in res.values()]).astype(np.float32)
            np.savez_compressed(out / ("scores_path.npz" if ep == "P" else f"scores_{ep}.npz"), variants=np.array(cols),
                                row_id=np.array([r["row_id"] for r in disc]), **arrays)
        done(rows=nd, columns=cols, fine_steps=K if a.command == "path" else None,
             arrays="v_<col>_role [pair, layer, role(subject, final), expert]; _all [pair, layer, expert]; _cls [pair, layer, class]")
        return

    # ------------------------------------------------------------------ neurons (X6)
    if a.command == "neurons":
        K = a.path_steps or 8
        groups = {}
        for i, r in enumerate(disc):
            groups.setdefault((len(r["input_ids"]), r["roles"]["subject"]), []).append(i)
        names = ("relp_B", "grad_B", "relp_path", "ig_path", "ig_std")

        def job(mp, idx):
            rs = [disc[i] for i in idx]
            A, Bb, tg, fo = tensors(rs)
            n = len(rs)
            T = A.shape[1]
            s, f = rs[0]["roles"]["subject"], T - 1
            pm = R.pool_mask(rs, "non_special")
            tot = {}
            g = Group("n", torch.cat([A, Bb]), tg + tg, fo + fo, record_h_in=True)
            forward_pass(mp, [g])
            r_ = multi_backward(mp, g, endpoint_triples(n, "B"), pm, ["relp", "grad"], neuron_agg=("relp", "grad"), agg_positions=[s, f])
            tot["relp_B"], tot["grad_B"] = r_["relp"]["total"].float(), r_["grad"]["total"].float()
            sup = r_["support"][:, [s, f]]
            del g, r_
            for c0 in range(0, n, a.chunk):
                c1 = min(n, c0 + a.chunk)
                gp = path_forward(mp, A[c0:c1], Bb[c0:c1], tg[c0:c1], fo[c0:c1], K)
                r_ = multi_backward(mp, gp, path_triples(c1 - c0, K), pm[c0:c1], ["relp", "grad_rw"], neuron_agg=("relp", "grad_rw"),
                                    agg_positions=[s, f])
                for k_, src in (("relp_path", "relp"), ("ig_path", "grad_rw")):
                    tot[k_] = tot.get(k_, 0) + r_[src]["total"].float()
                del r_
                from moetrace.relp_moe_p9 import standard_triples
                r_ = multi_backward(mp, gp, standard_triples(c1 - c0, K), pm[c0:c1], ["relp", "grad_rw"], neuron_agg=("grad_rw",),
                                    agg_positions=[s, f])
                tot["ig_std"] = tot.get("ig_std", 0) + r_["grad_rw"]["total"].float()
                del r_, gp
                torch.cuda.empty_cache()
            return tot, sup
        keys = sorted(groups)
        acc, support = {}, None
        for i0 in range(0, len(keys), a.group_batch):
            part = lockstep(m, [lambda mp, k=k: job(mp, groups[k]) for k in keys[i0:i0 + a.group_batch]])
            for tot, sup in part:
                for k_, x_ in tot.items():
                    acc[k_] = x_ if k_ not in acc else acc[k_] + x_
                support = sup if support is None else support | sup
            del part
            torch.cuda.empty_cache()
            log(f"neurons: groups {min(len(keys), i0 + a.group_batch)}/{len(keys)}")
        means = {k_: acc[k_] / nd for k_ in names}
        RUN.save_top(out / "neurons.npz", means, a.keep)
        np.savez_compressed(out / "support.npz", packed=np.packbits(support.numpy().reshape(-1)), shape=np.array(support.shape))
        done(rows=nd, groups=len(keys), path_steps=K, methods=list(names), shape="[L, 2 (subject, final), E, I]",
             score="mean over discovery pairs of the per-neuron score at the role positions")
        return

    # ------------------------------------------------------------------ held-out evaluations
    rows, split_of = P2.load_rows(S, a.manifest_dir, a.task, ["validation", "test"], a.max_rows)
    Label = namedtuple("Label", "ranking seed budget")
    recs = []

    def collect(res, unit):
        for T, (idx, r) in res.items():
            for lab, d in r["margin"].items():
                for kind, mg in d.items():
                    for j, i in enumerate(idx):
                        recs.append({"row_id": rows[i]["row_id"], "group_id": rows[i]["group_id"], "split": split_of[i], "unit": unit,
                                     "ranking": lab.ranking, "seed": lab.seed, "budget": lab.budget, "intervention": kind,
                                     "margin": float(mg[j]), "margin_A": float(r["margin_A"][j]), "margin_B": float(r["margin_B"][j])})

    if a.command == "naddback":
        nf = a.base_dir / "p10_neurons"
        z = np.load(nf / "support.npz")
        elig = torch.from_numpy(np.unpackbits(z["packed"])[: int(np.prod(z["shape"]))].astype(bool).reshape(tuple(z["shape"])))
        vals = {k_: RUN.load_top(nf / "neurons.npz", k_) for k_ in ("relp_B", "grad_B", "relp_path", "ig_path", "ig_std")}
        cand = torch.where(elig.reshape(-1))[0]
        order = {f"{k_}_signed": cand[torch.argsort(-v_.reshape(-1)[cand], stable=True)[:max(NEURON_BUDGETS)]] for k_, v_ in vals.items()}
        order["relp"] = S.rank_indices(vals["relp_B"], elig, max(NEURON_BUDGETS))
        masks = {}
        for name, o in order.items():
            for b in NEURON_BUDGETS:
                if b > len(o):
                    continue
                c_ = torch.zeros_like(elig)
                c_.reshape(-1)[o[:b]] = True
                masks[Label(name, 0, b)] = c_
                if name == "relp_B_signed":
                    for seed in (101, 102, 103):
                        masks[Label("random", seed, b)] = S.random_matched(c_, elig, torch.Generator().manual_seed(seed + b))
        log(f"naddback: {len(order)} rankings, {len(masks)} labels, {int(elig.sum())} eligible neurons")
        labs = list(masks)
        per = 40
        for c0 in range(0, len(labs), per):
            sub = {k_: masks[k_] for k_ in labs[c0:c0 + per]}

            def job(mp, rs, idx, sub=sub):
                A, Bb, tg, fo = tensors(rs)
                rolepos = torch.tensor([[r["roles"]["subject"], r["roles"]["final"]] for r in rs])
                return M.evaluate_roles_n(mp, A, Bb, tg, fo, rolepos, sub)
            collect(run_buckets(m, rows, job, a.bucket_batch), "neuron_role")
            log(f"labels {min(len(labs), c0 + per)}/{len(labs)}")
        pd.DataFrame(recs).to_parquet(out / "interventions.parquet", index=False)
        done(rows=len(rows), rankings=list(order), budgets=NEURON_BUDGETS, eligible=int(elig.sum()),
             interventions="denoise: input B, the selected neurons' q := A's at the role positions; noise: input A, := B's")
        return

    # addback (role units)
    import pyarrow.dataset as ds
    L, E = m.L, m.E
    sA, sB = np.load(a.base_dir / "rules/scores_A.npz"), np.load(a.base_dir / "rules/scores_B.npz")
    f = (ds.field("direction") == "denoise") & (ds.field("kind") == "expert") & (ds.field("role") >= 0) & (ds.field("row") < nd)
    t = ds.dataset(a.base_dir / "patch/patch.parquet").to_table(filter=f, columns=["layer", "role", "expert", "effect"]).to_pandas()
    gx = t.groupby(["layer", "role", "expert"]).effect.agg(["sum", "size"])
    ix = [torch.tensor(gx.index.get_level_values(i).values, dtype=torch.long) for i in range(3)]
    xe = torch.zeros(L, 2, E, dtype=torch.float64)
    cnt = torch.zeros(L, 2, E, dtype=torch.long)
    xe[ix[0], ix[1], ix[2]] = torch.tensor(gx["sum"].values, dtype=torch.float64) / nd
    cnt[ix[0], ix[1], ix[2]] = torch.tensor(gx["size"].values, dtype=torch.long)
    vals = {"relp": torch.tensor(sA["v_relp_role"].mean(0)).double(), "relp_B": torch.tensor(sB["v_relp_role"].mean(0)).double(),
            "exact": xe}
    src = {}
    pth = a.base_dir / "path/scores_path.npz"
    if pth.exists():
        z = np.load(pth)
        for name, col in (("ig8", "grad_rw"), ("relp8", "relp")):
            if f"v_{col}_role" in z.files:
                vals[name] = torch.tensor(z[f"v_{col}_role"].mean(0)).double()
                src[name] = str(pth)
    pp = a.base_dir / "p10_path/scores_path.npz"
    if pp.exists():
        z = np.load(pp)
        for col in PATH_COLS:
            if f"v_{col}_role" in z.files:
                vals[col] = torch.tensor(z[f"v_{col}_role"].mean(0)).double()
                src[col] = str(pp)
    pc = a.base_dir / "p10_cfrules/scores_B.npz"
    if pc.exists():
        z = np.load(pc)
        for v_ in CF_VARIANTS[1:]:
            vals[v_] = torch.tensor(z[f"v_{v_}_role"].mean(0)).double()
            src[v_] = str(pc)
    elig = (cnt > 0) | torch.tensor(np.abs(sB["v_relp_role"]).sum(0) > 0)
    cand = torch.where(elig.reshape(-1))[0]
    order = {"relp": S.rank_indices(vals["relp"], elig, int(elig.sum()))}
    for k_, v_ in vals.items():
        order[f"{k_}_signed"] = cand[torch.argsort(-v_.reshape(-1)[cand], stable=True)]
    masks = {}
    n_el = int(elig.sum())
    for name, o in order.items():
        for b in ROLE_BUDGETS:
            if b > len(o) or b >= n_el:
                continue
            c_ = torch.zeros_like(elig)
            c_.reshape(-1)[o[:b]] = True
            masks[Label(name, 0, b)] = c_
            if name == "relp_B_signed":
                for seed in (101, 102, 103):
                    masks[Label("random", seed, b)] = S.random_matched(c_, elig, torch.Generator().manual_seed(seed + b))
    S.write_json(out / "rankings.json", {k_: o.tolist()[:300] for k_, o in order.items()})
    log(f"addback: {len(order)} rankings, {len(masks)} labels, {n_el} eligible role units")
    tok = sum(len(r["input_ids"]) for r in rows)
    per_label = 2 * tok * m.k * (m.I + m.H) * 2
    lpp = max(1, int(5e9 // per_label))
    labs = list(masks)
    for c0 in range(0, len(labs), lpp):
        sub = {k_: masks[k_] for k_ in labs[c0:c0 + lpp]}

        def job(mp, rs, idx, sub=sub):
            A, Bb, tg, fo = tensors(rs)
            pool = R.pool_mask(rs, "non_special")[0]
            rolepos = torch.tensor([[r["roles"]["subject"], r["roles"]["final"]] for r in rs])
            return evaluate_roles(mp, A, Bb, tg, fo, pool, rolepos, sub, "role")
        collect(run_buckets(m, rows, job, a.bucket_batch), "role")
        log(f"rescue / disruption: labels {min(len(labs), c0 + lpp)}/{len(labs)}")
    pd.DataFrame(recs).to_parquet(out / "interventions.parquet", index=False)
    kr = {}
    if not a.no_kr:
        from moetrace import relp_moe_p10_eval as X
        (out / "kr").mkdir(exist_ok=True)
        kr = X.run_addback_kr(m, rows, split_of, calibration, {"role": masks}, lambda rr, jb, bb=0: run_buckets(m, rr, jb, bb),
                              lockstep, out / "kr", baselines=("cal_clean",), gb=a.kr_gb, bucket_batch=a.bucket_batch, log=log)
    done(rows=len(rows), rankings=list(order), sources=src, budgets=ROLE_BUDGETS, eligible=n_el, kr=kr,
         interventions="interventions.parquet: denoise (rescue) / noise (disruption); kr/: keep (faithfulness) / remove "
                       "(completeness) with the calibration clean mean by position class (relp_moe_p10_eval)")


if __name__ == "__main__":
    main()
