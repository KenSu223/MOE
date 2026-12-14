#!/usr/bin/env python3
"""Phase 11 X6 (agent p11-moe): keep / remove (faithfulness / completeness, mean reference) with the ROUTING HELD at the unablated
run - the direct test of what the router does under ablation. New code; engines and moetrace modules are imported, never edited.

Interventions (input A; the mean reference of the protocol: an ablated unit's q := the mean q of that expert at that position (SVA,
score_mean/aggregate.pt qmean) or position class (other tasks, calibration clean inputs; moetrace/relp_moe_p10_eval.py), applied
only to experts routed in the run, as the Phase 9 / 10 tests):
  keep    every MoE unit except the selected ones at the mean;  remove  only the selected units at the mean;  empty  all units at the mean.
Routing variants (applied at every layer and position of the intervened rows):
  live    the top-k sets and weights are recomputed from the ablated run's own residual stream (= Phase 9 / 10 tests);
  hold    the top-k sets AND the routing weights are those of the unablated run A at the same (layer, position);
  hset    the top-k sets of run A, the weights recomputed by the ablated run's router on that set (relp_moe_p8._weights_on_set).
normalised = (m - m_empty) / (m_A - m_empty) with m_empty under the same routing variant (ratio of means); also reported raw.
RouteHold check (command check): holding the routes of an identical unablated run reproduces it bit for bit.

Commands:
  sva   --model qwen3|mixtral|olmoe --task T   labels = the Phase 9 SVA add-back (scripts/relp_moe_p9_run.py addback with a recording
        evaluate(), rankings relp / relp_signed / exact_signed / ig_signed / ig_inputs + matched random, budgets --budgets); rows =
        validation + test                                                -> results/relp_p11/moe/x6/<model>/<task>
  run3  --model M --task T  (step-4 / stage-3 cells; labels = scripts/relp_moe_p8_run3.py addback --nominate --keep-remove with its
        keep / remove driver replaced by this one; role units; cal_clean class means)   -> results/relp_p11/moe/x6/<model>/<task>
  check --model M --task T  RouteHold identity check on SVA rows."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results/relp_p11/moe/x6"
H = "/opt/dlami/nvme/hf/hub"
MODEL_DIRS = {
    "qwen3": f"{H}/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9",
    "mixtral": f"{H}/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0",
    "olmoe": f"{H}/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654",
    "llamamoe2_top2": f"{H}/models--llama-moe--LLaMA-MoE-v2-3_8B-2_8-sft/snapshots/4f1c13a24d3fdd3f074c965194c5b67870fcbcab",
    "llamamoe2_res": f"{H}/models--llama-moe--LLaMA-MoE-v2-3_8B-residual-sft/snapshots/a7c9b55c155a64d21a810cfe26ddeee74998b202",
}


def plain_engine(model):
    """Forward-only engine (MoE checkpoints; LLaMA-MoE through its own subclass)."""
    import torch
    if model.startswith("llamamoe"):
        from moetrace import relp_moe_llamamoe as LM
        LM.install_p8_dispatch()              # relp_moe_p8._weights_on_set (hset) dispatches to the LLaMA-MoE routing
        return LM.load_engine(MODEL_DIRS[model], "cuda", torch.bfloat16, rules=False)
    from moetrace.relp_moe_stream import StreamRelP
    return StreamRelP(MODEL_DIRS[model], "cuda", torch.bfloat16)
VARIANTS = ("live", "hold", "hset")
RANKINGS = ("relp", "relp_signed", "exact_signed", "ig_signed", "ig_inputs")


class RouteHold:
    """Routing of the intervened rows := the source group's at the same (row, position): rows bool [B] of the group, src LayerOut,
    src_rows long [n]; mode 'hold' (sets + weights) or 'hset' (sets; weights recomputed on the set)."""

    def __init__(self, rows, src, src_rows, mode):
        self.rows, self.src, self.src_rows, self.mode = rows, src, src_rows, mode


def _hold_layer(self, h, w, cos, sin, mask, relp=False, pairs=False, override=None, out_patch=None):
    import torch
    from moetrace import relp_moe_p8 as P8
    from moetrace.relp_moe_stream import LayerOut
    _weights_on_set = P8._weights_on_set
    ovs = [] if override is None else (list(override) if isinstance(override, (list, tuple)) else [override])
    holds = [o_ for o_ in ovs if isinstance(o_, RouteHold)]
    rest = [o_ for o_ in ovs if not isinstance(o_, RouteHold)]
    if not holds:
        return type(self).layer(self, h, w, cos, sin, mask, relp, pairs, rest or None, out_patch)
    B, T, Hd = h.shape
    a = self.attention(self.rms(h, w.ln1, relp), w, cos, sin, mask, relp)
    h = h + a
    xf = self.rms(h, w.ln2, relp).view(-1, Hd)
    topi, topw = self.route(xf, w)
    topi, topw = topi.clone(), topw.clone()
    ar = torch.arange(T, device=h.device)
    for hd in holds:
        r = torch.where(hd.rows)[0]
        if r.numel() == 0:
            continue
        tok = (r[:, None] * T + ar[None]).reshape(-1)
        stok = (hd.src_rows[:, None] * T + ar[None]).reshape(-1)
        topi[tok] = hd.src.topi[stok]
        if hd.mode == "hold":
            topw[tok] = hd.src.topw[stok].to(topw.dtype)
        else:
            topw[tok] = _weights_on_set(self, xf[tok], w, topi[tok]).to(topw.dtype)
    o, qp, cp = self.experts(xf, topi, topw, w, relp, pairs or bool(rest))
    rec = LayerOut(topi=topi, topw=topw, q=qp, c=cp)
    if rest:
        o = o.view(B, T, Hd)
        for ov in rest:
            o = self._apply_override(o, rec, w, ov)
        o = o.reshape(-1, Hd)
    o = o.reshape(B, T, Hd)
    if out_patch is not None:
        mk, val = out_patch
        o = torch.where(mk[..., None], val.to(o.dtype), o)
    rec.out = o.detach()
    return h + o, rec


def hold_view(m):
    from moetrace import relp_moe_p10_eval as X
    mv = X._fast_view(m)                 # MeanOverride / SourceOverride fast paths
    mv.layer = types.MethodType(_hold_layer, mv)
    return mv


def evaluate_hold(m, A, Bb, target, foil, pool, sel_fn, cm_fn, keys, variants=VARIANTS, chunk_rows=1040):
    """Generic keep / remove under routing variants for rows of one length.
    pool bool [n, T]; sel_fn(key, l) -> bool [n, T, E] (selected units, non-special positions); cm_fn(l, w) -> (cls long [n, T],
    table [C, E, H] = W_down q_mean per class, activation dtype). Returns margins {(kind, key, variant): [n]} incl. ('empty', None, v),
    margin_A / margin_B, switches {(kind, key, variant): [n]} (top-k sets that differ from the unablated A run, non-special positions)."""
    import torch
    from moetrace import relp_moe_p10_eval as X
    from moetrace.relp_moe_stream import Group, forward_pass
    n, T = A.shape
    dev, E, k = m.dev, m.E, m.k
    pool = pool.to(dev)
    pool3 = pool[:, :, None].expand(n, T, E)
    ar = torch.arange(n, device=dev)
    spec = [("empty", None, v) for v in variants] + [(kind, key, v) for key in keys for kind in ("keep", "remove") for v in variants]
    base = Group("base", torch.cat([A, Bb]), list(target) * 2, list(foil) * 2)
    per_group = max(1, chunk_rows // n)
    groups, blocks = [], []
    for c0 in range(0, len(spec), per_group):
        sub = spec[c0:c0 + per_group]
        blocks.append(sub)

        def ofn(l, w, st, sub=sub):
            src = st["layer_out"]["base"]
            cls, tab = cm_fn(l, w)
            out = []
            for bi, (kind, key, var) in enumerate(sub):
                rows_mask = torch.zeros(len(sub) * n, dtype=torch.bool, device=dev)
                rows_mask[bi * n:(bi + 1) * n] = True
                if kind == "empty":
                    S3 = pool3
                elif kind == "keep":
                    S3 = pool3 & ~sel_fn(key, l)
                else:
                    S3 = sel_fn(key, l)
                if var != "live":
                    out.append(RouteHold(rows_mask, src, ar, var))
                if bool(S3.any()):
                    out.append(X.MeanOverride(rows_mask, S3, cls, tab))
            return out or None
        groups.append(Group(f"h{c0}", A.repeat(len(sub), 1), list(target) * len(sub), list(foil) * len(sub), override_fn=ofn))
    sw = {g.name: torch.zeros(len(g.target), dtype=torch.long, device=dev) for g in groups}

    def on_layer(l, w, st):
        ref = st["layer_out"]["base"].topi.view(2 * n, T, k)[:n].sort(-1)[0]
        for g in groups:
            ti = st["layer_out"][g.name].topi.view(-1, n, T, k).sort(-1)[0]
            sw[g.name] += ((ti != ref[None]).any(-1) & pool[None]).sum(-1).reshape(-1)
    forward_pass(hold_view(m), [base] + groups, on_layer=on_layer)
    res = {"margin_A": base.delta[:n].float().cpu(), "margin_B": base.delta[n:].float().cpu(), "margin": {}, "switches": {}}
    for g, sb in zip(groups, blocks):
        mg = g.delta.float().cpu().view(len(sb), n)
        ch = sw[g.name].cpu().view(len(sb), n)
        for bi, sp in enumerate(sb):
            res["margin"][sp], res["switches"][sp] = mg[bi], ch[bi]
    return res


def keep_label(lab, budgets, rankings):
    if lab.budget not in budgets:
        return False
    if lab.ranking == "random":
        return True
    return lab.ranking in rankings


def records(res, rows, split_of, idx, labels_of, keyed_rows=True):
    recs = []
    for (kind, key, var), mg in res["margin"].items():
        if kind == "empty":
            continue
        emp = res["margin"][("empty", None, var)]
        for lab in labels_of[key]:
            for j, i in enumerate(idx):
                recs.append({"row_id": rows[i]["row_id"], "split": split_of[i], "ranking": lab.ranking, "seed": lab.seed,
                             "budget": lab.budget, "intervention": kind, "routing": var, "margin": float(mg[j]),
                             "margin_A": float(res["margin_A"][j]), "margin_B": float(res["margin_B"][j]), "margin_empty": float(emp[j]),
                             "switches": int(res["switches"][(kind, key, var)][j]), "switches_empty": int(res["switches"][("empty", None, var)][j])})
    return recs


def summarize(df):
    import numpy as np
    keys = ["ranking", "seed", "budget", "intervention", "routing"]
    g = df.groupby(keys)[["margin", "margin_A", "margin_empty", "switches"]].mean().reset_index()
    den = g.margin_A - g.margin_empty
    g["normalized"] = np.where(den.abs() > 1e-6, (g.margin - g.margin_empty) / den.where(den.abs() > 1e-6, 1.0), np.nan)
    g["n"] = df.groupby(keys).size().values
    return g


# ----------------------------------------------------------------------------------------------------------------------
def cmd_sva(a):
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace import relp_moe_p10_eval as X
    out = OUT / a.model / a.task
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p7 = ROOT / f"results/relp_sva_moe/{a.model}/paper/{a.task}"
    md, mdir = Path(MODEL_DIRS[a.model]), ROOT / f"data/relp_sva/{a.model}_paper_v1"
    import relp_p10_llama_engine as LE
    R = LE.install()
    cap = {"masks": {}}

    def recorder(m, rows, jobs, pool, chunk_rows):
        cap["m"], cap["rows"] = m, rows
        for job in jobs:
            cap["masks"].update(job["masks"])
        return [[] for _ in jobs]
    R.evaluate = recorder
    import relp_moe_p9_run as P9
    tmp = out / "_p9_labels"
    if tmp.exists():
        shutil.rmtree(tmp)
    argv0 = sys.argv
    sys.argv = [str(ROOT / "scripts/relp_moe_p9_run.py"), "addback", "--model-dir", str(md), "--manifest-dir", str(mdir), "--task", a.task,
                "--verification", str(p7 / "verify/verification.json"), "--phase7-dir", str(p7), "--output-dir", str(tmp),
                "--rankings", *RANKINGS]
    P9.main()
    sys.argv = argv0
    shutil.copy(tmp / "rankings.json", out / "rankings.json")
    shutil.rmtree(tmp)
    m, rows = cap["m"], cap["rows"]
    from relp_moe_p8_run import load_rows
    rows2, split_of = load_rows(S, mdir, a.task, ["validation", "test"])
    assert [r["row_id"] for r in rows2] == [r["row_id"] for r in rows]
    masks = {lab: mk for lab, mk in cap["masks"].items() if keep_label(lab, set(a.budgets), set(RANKINGS))}
    uniq, index = X.unique_masks(masks)
    labels_of = {}
    for lab, ki in index.items():
        labels_of.setdefault(ki, []).append(lab)
    print(f"{len(masks)} labels -> {len(uniq)} unique masks ({time.time() - t0:.0f}s)", flush=True)
    A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    pool = R.pool_mask(rows, "non_special")
    n, T = A.shape
    qmean = torch.load(p7 / "score_mean/aggregate.pt", map_location="cpu", weights_only=True)["qmean"]       # [L, T, E, I]
    dev = m.dev
    tabc = {}

    def cm_fn(l, w):
        if l not in tabc:
            tabc.clear()
            tq = qmean[l].to(dev, m.dtype)
            tabc[l] = torch.stack([torch.nn.functional.linear(tq[:, e], w.down[e]) for e in range(m.E)], 1)      # [T, E, H]
        return torch.arange(T, device=dev)[None].expand(n, T), tabc[l]
    selc = {}

    def sel_fn(key, l):
        ck = (key, l)
        if ck not in selc:
            if len(selc) > 4 * len(uniq):
                selc.clear()
            selc[ck] = uniq[key][l].to(dev)[None].expand(n, T, m.E) & pool.to(dev)[:, :, None]
        return selc[ck]
    keys = list(range(len(uniq)))
    per_mask = 3 * 2 * n * T * m.k * (m.I + m.H) * 2
    mpp = max(1, int(a.gb * 1e9 // per_mask))
    recs = []
    for c0 in range(0, len(keys), mpp):
        kk = keys[c0:c0 + mpp]
        res = evaluate_hold(m, A, Bb, tg, fo, pool, sel_fn, cm_fn, kk, chunk_rows=a.chunk_rows)
        recs += records(res, rows, split_of, list(range(n)), labels_of)
        torch.cuda.empty_cache()
        print(f"masks {min(len(keys), c0 + mpp)}/{len(keys)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(recs)
    df.to_parquet(out / "interventions.parquet", index=False)
    summarize(df).to_parquet(out / "summary.parquet", index=False)
    S.write_json(out / "run_meta.json", {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "status": "complete",
                 "seconds": time.time() - t0, "model": a.model, "task": a.task, "rows": n, "labels": len(masks), "unique_masks": len(uniq),
                 "budgets": a.budgets, "rankings": list(RANKINGS), "script_sha256": S.sha(__file__),
                 "mean": "score_mean/aggregate.pt qmean (per absolute position; mean_q_routed of the SVA protocol)",
                 "variants": {"live": "routing recomputed (Phase 9 / 10)", "hold": "top-k sets and weights of the unablated run A",
                              "hset": "top-k sets of run A, weights recomputed on the set"}})
    print(f"x6 sva done {time.time() - t0:.0f}s", flush=True)


def cmd_run3(a):
    """Non-SVA cells through scripts/relp_moe_p8_run3.py addback --nominate --keep-remove, with relp_moe_p10_eval.run_addback_kr
    replaced by kr_hold (labels, rows and buckets exactly as the Phase 10 X1 run; role units; cal_clean class means)."""
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_moe_p10_eval as X
    base_dir = ROOT / f"results/relp_p9/{a.model}/{a.task}"
    if a.task in ("counterfact", "twohop"):
        base_dir = ROOT / f"results/relp_p8/{a.model}/{a.task}"
    out = OUT / a.model / a.task
    rel = Path("../" * len(base_dir.relative_to(ROOT / "results").parts)) / out.relative_to(ROOT / "results")
    t0 = time.time()

    def kr_hold(m, rows, split_of, calibration, jobs, run_buckets, lockstep, out_, baselines=None, patch_rankings=None, gb=5.0,
                bucket_batch=0, log=print):
        cm = X.class_means(m, {"cal_clean": (calibration, "input_ids")}, lockstep, bucket_batch, log)
        means = cm["cal_clean"][0]
        masks = {lab: mk for lab, mk in jobs["role"].items() if keep_label(lab, set(a.budgets), {"relp", "relp_signed", "exact_signed", "ig_signed"})}
        uniq, index = X.unique_masks(masks)
        labels_of = {}
        for lab, ki in index.items():
            labels_of.setdefault(ki, []).append(lab)
        log(f"x6 run3: {len(masks)} labels -> {len(uniq)} unique masks")
        recs = []

        def job(mp, rs, idx):
            A = torch.tensor([r["input_ids"] for r in rs], dtype=torch.long)
            Bb = torch.tensor([r["reference_ids"] for r in rs], dtype=torch.long)
            cls = torch.from_numpy(np.stack([X.position_classes(r) for r in rs]))
            rolepos = torch.tensor([[r["roles"]["subject"], r["roles"]["final"]] for r in rs])
            n, T = A.shape
            dev = mp.dev
            cls_d = cls.to(dev)
            pool = cls_d >= 0
            pool3 = pool[:, :, None].expand(n, T, mp.E)
            rp = rolepos.to(dev)
            arn = torch.arange(n, device=dev)
            tabc, selc = {}, {}

            def cm_fn(l, w):
                if l not in tabc:
                    tabc.clear()
                    tq = means[l].to(dev, mp.dtype)                       # [C, E, I]
                    tabc[l] = torch.stack([torch.nn.functional.linear(tq[:, e], w.down[e]) for e in range(mp.E)], 1)
                return cls_d.clamp_min(0), tabc[l]

            def sel_fn(key, l):
                ck = (key, l)
                if ck not in selc:
                    if len(selc) > 4 * len(uniq):
                        selc.clear()
                    mk = uniq[key][l].to(dev)                              # [2, E]
                    s3 = torch.zeros(n, T, mp.E, dtype=torch.bool, device=dev)
                    for r_ in range(2):
                        s3[arn, rp[:, r_]] |= mk[r_][None, :]
                    selc[ck] = s3 & pool3
                return selc[ck]
            return evaluate_hold(mp, A, Bb, [r["target_id"] for r in rs], [r["foil_id"] for r in rs], pool, sel_fn, cm_fn,
                                 keys_now, chunk_rows=a.chunk_rows)
        # masks per pass from a memory budget (q and c records of every evaluated row, 3 routing variants x keep / remove)
        tok = sum(len(r["input_ids"]) for r in rows)
        per_mask = 3 * 2 * tok * m.k * (m.I + m.H) * 2
        mpp = max(1, int(a.gb * 1e9 // per_mask))
        log(f"x6 run3: {mpp} masks per pass ({len(uniq)} masks)")
        keys_all = list(range(len(uniq)))
        for c0 in range(0, len(keys_all), mpp):
            keys_now = keys_all[c0:c0 + mpp]
            res = run_buckets(rows, job, a.bucket_batch)
            for T, (idx, r) in res.items():
                recs += records(r, rows, split_of, idx, labels_of)
            import torch as _t
            _t.cuda.empty_cache()
            log(f"x6 run3: masks {min(len(keys_all), c0 + mpp)}/{len(keys_all)}")
        df = pd.DataFrame(recs)
        df.to_parquet(out_ / "interventions.parquet", index=False)
        summarize(df).to_parquet(out_ / "summary.parquet", index=False)
        return {"x6": "routing variants live / hold / hset (scripts/relp_p11_moe_x6.py)", "labels": len(masks), "unique_masks": len(uniq),
                "x6_budgets": a.budgets, "unit": "role", "baseline": "cal_clean"}
    X.run_addback_kr = kr_hold
    import relp_moe_p8_run3 as P3
    md = MODEL_DIRS[a.model]
    mdir = ROOT / (f"data/relp_p8/{a.model}_{a.task}_v1" if a.task in ("counterfact", "twohop") else f"data/relp_p9/{a.model}_{a.task}_v1")
    sys.argv = [str(ROOT / "scripts/relp_moe_p8_run3.py"), "addback", "--model-dir", md, "--manifest-dir",
                str(mdir), "--task", a.task, "--base-dir", str(base_dir), "--nominate",
                "--keep-remove", "--out-sub", str(rel), "--bucket-batch", str(a.bucket_batch)]
    P3.main()
    print(f"x6 run3 done {time.time() - t0:.0f}s", flush=True)


def cmd_check(a):
    """RouteHold identity: an A-row group with its routes held at an identical live A-row group (same composition) reproduces it bit
    for bit; with 'hset' as well. Also: holding at the base run (other batch composition) and the empty-mean block under both."""
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_stream import Group, forward_pass, StreamRelP
    import relp_sva_moe_run as R
    md, mdir = Path(MODEL_DIRS[a.model]), ROOT / f"data/relp_sva/{a.model}_paper_v1"
    m = plain_engine(a.model)
    _, rows = S.read_split(mdir, a.task, "validation")
    A = R.ids_tensor(rows)
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    n = A.shape[0]
    g1 = Group("live", A, tg, fo)
    allr = torch.ones(n, dtype=torch.bool, device=m.dev)
    ar = torch.arange(n, device=m.dev)
    g2 = Group("hold", A, tg, fo, override_fn=lambda l, w, st: [RouteHold(allr, st["layer_out"]["live"], ar, "hold")])
    g3 = Group("hset", A, tg, fo, override_fn=lambda l, w, st: [RouteHold(allr, st["layer_out"]["live"], ar, "hset")])
    forward_pass(hold_view(m), [g1, g2, g3])
    d1, d2, d3 = (g.delta.float().cpu() for g in (g1, g2, g3))
    res = {"model": a.model, "task": a.task, "rows": n, "hold_bit_identical": bool((d1 == d2).all()), "hset_bit_identical": bool((d1 == d3).all()),
           "hold_max_abs": float((d1 - d2).abs().max()), "hset_max_abs": float((d1 - d3).abs().max())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"check_{a.model}_{a.task}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    if not (res["hold_bit_identical"] and res["hset_bit_identical"]):
        raise SystemExit("RouteHold identity check failed")


def cmd_routeswap(a):
    """A4 addition: how much of the paired difference later ROUTING DECISIONS carry on their own. Input B, all experts compute on B's
    own residual stream, but the top-k sets (and weights: 'hold'; or only the sets: 'hset') at layers >= l0 are those of the twin run A
    at the same positions. rescue = (F - F_B) / (F_A - F_B). Cells: SVA tasks (first --rows discovery pairs) and stage-3 / step-4
    manifests (--tasks; rows of all lengths in lockstep)."""
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_p8 import lockstep
    from moetrace.relp_moe_stream import Group, StreamRelP, forward_pass
    import relp_sva_moe_run as R
    out = ROOT / "results/relp_p11/moe/a4/routeswap" / a.model
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = plain_engine(a.model)
    l0s = a.from_layers

    def groups_for(A, Bb, tg, fo):
        n = A.shape[0]
        dev = m.dev
        base = Group("base", torch.cat([A, Bb]), list(tg) * 2, list(fo) * 2)
        gs = []
        for l0 in l0s:
            for mode in ("hold", "hset"):
                allr = torch.ones(n, dtype=torch.bool, device=dev)
                ar = torch.arange(n, device=dev)

                def ofn(l, w, st, l0=l0, mode=mode, allr=allr, ar=ar):
                    if l < l0:
                        return None
                    return [RouteHold(allr, st["layer_out"]["base"], ar, mode)]
                gs.append(((l0, mode), Group(f"rs{l0}{mode}", Bb, list(tg), list(fo), override_fn=ofn)))
        return base, gs

    def run_rows(rows, task):
        bk = {}
        for i, r in enumerate(rows):
            bk.setdefault(len(r["input_ids"]), []).append(i)
        recs = []

        def job(mp, idx):
            rs = [rows[i] for i in idx]
            A, Bb = R.ids_tensor(rs), R.ids_tensor(rs, True)
            tg, fo = [r["target_id"] for r in rs], [r["foil_id"] for r in rs]
            base, gs = groups_for(A, Bb, tg, fo)
            forward_pass(hold_view(mp), [base] + [g for _, g in gs])
            n = len(rs)
            fa, fb = base.delta[:n].float().cpu(), base.delta[n:].float().cpu()
            return [(i, fa[j], fb[j], {key: float(g.delta[j]) for key, g in gs}) for j, i in enumerate(idx)]
        res = lockstep(m, [lambda mp, idx=idx: job(mp, idx) for idx in bk.values()])
        for part in res:
            for i, fa, fb, d in part:
                for (l0, mode), v in d.items():
                    recs.append(dict(task=task, row_id=rows[i]["row_id"], from_layer=l0, mode=mode, F_A=float(fa), F_B=float(fb), F=v))
        return recs
    allrec = []
    for task in a.tasks:
        f = out / f"{task}.parquet"
        if f.exists():
            continue
        if task in ("simple", "nounpp", "rc", "within_rc"):
            mdir = ROOT / f"data/relp_sva/{a.model}_paper_v1"
            _, rows = S.read_split(mdir, task, "discovery")
        else:
            mdir = ROOT / (f"data/relp_p8/{a.model}_{task}_v1" if task in ("counterfact", "twohop") else f"data/relp_p9/{a.model}_{task}_v1")
            _, rows = S.read_split(mdir, task, "discovery")
        rows = rows[:a.rows]
        rec = run_rows(rows, task)
        pd.DataFrame(rec).to_parquet(f, index=False)
        allrec += rec
        print(f"routeswap {a.model} {task}: {len(rows)} rows ({time.time() - t0:.0f}s)", flush=True)
    S.write_json(out / "run_meta.json", {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "status": "complete",
                 "seconds": time.time() - t0, "tasks": a.tasks, "rows": a.rows, "from_layers": l0s,
                 "semantics": "input B; at layers >= from_layer the top-k sets (hold: and weights; hset: weights recomputed on the set) "
                              "are those of the twin run A at the same position; experts compute on B's residual stream"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("sva", "run3", "check", "routeswap"))
    ap.add_argument("--tasks", nargs="+", default=["simple", "nounpp", "rc", "within_rc"])
    ap.add_argument("--rows", type=int, default=100)
    ap.add_argument("--from-layers", type=int, nargs="+", default=[0, 3])
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--model", required=True, choices=tuple(MODEL_DIRS))
    ap.add_argument("--task", required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[5, 20, 50])
    ap.add_argument("--gb", type=float, default=5.0)
    ap.add_argument("--chunk-rows", type=int, default=1040)
    ap.add_argument("--bucket-batch", type=int, default=4)
    a = ap.parse_args()
    {"sva": cmd_sva, "run3": cmd_run3, "check": cmd_check, "routeswap": cmd_routeswap}[a.command](a)


if __name__ == "__main__":
    main()
