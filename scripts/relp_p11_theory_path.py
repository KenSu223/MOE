#!/usr/bin/env python3
"""Phase 11, agent p11-theory, item X5 (docs/relp_moe_phase11_plan.md section 8): unit states along the input path.

For the X8 pairs (first --pairs discovery pairs of each SVA task, the same rows as results/relp_sva_moe/<model>/paper/<task>/p10_x8)
this runs ONE streamed forward per model over all four tasks with two groups per task:
  base  [A; B]                         (the composition of the X8 / early-probe base group)
  path  rows j * n + i, j = 0..K       (input embeddings of pair i at fraction j / K of the way from B to A, exactly as
                                        moetrace.relp_moe_p8.path_forward builds them; natural forward, own routing)
and records, at the changed position and layers --layers (default 0 1 2), the residual entering the layer, the attention output,
the MoE / MLP output and every routed expert's contribution c_e = w_e E_e(x) (dense: expert 0 = the MLP), plus the margin
F = logit(target) - logit(foil) of every row after the last layer. The layer is the engine's own StreamRelP.layer, replicated
from its primitives so that the attention output can be read; the replication is checked bit for bit against m.layer.

Outputs in --output-dir (per task, files prefixed <task>_):
  <task>_curves.parquet   per (pair, X8 unit, step): projection p = <c_u(j) - c_u(0), D_u> / |D_u|^2 with D_u = c_u(K) - c_u(0),
                          off-segment distance |c_u(j) - c_u(0) - p D_u| / |D_u|, routed flag, routing weight
  <task>_units.parquet    per (pair, X8 unit): |D_u|, |c_u(B)|, |c_u(A)|, step-0 / step-K reproduction of the base B / A rows,
                          routed in base A / B (X8 unit check)
  <task>_layers.parquet   per (pair, layer, step): projections of the whole MoE output, the attention output and the incoming
                          residual onto their own A - B change (same definition)
  <task>_resid.npz        base rows: per pair the A - B differences at the changed position of the embedding, the attention and
                          MoE outputs of each recorded layer, and of each X8 unit's contribution (float32) for the A7 decomposition
  <task>_margin.npz       margins: path [K + 1, n], base A [n], base B [n]
  run_meta.json           identity, checks (bit-exact layer replication, step-0 / step-K reproduction, margin agreement with X8)
Usage: python scripts/relp_p11_theory_path.py --model-key <key> --model-dir <dir> --manifest-dir data/relp_sva/<key>_paper_v1 \
         --output-dir results/relp_p11/theory/path/<key> [--steps 16] [--pairs 40]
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

TASKS = ("simple", "nounpp", "rc", "within_rc")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-key", required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT / "results/relp_sva_moe")
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--pairs", type=int, default=40)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from moetrace import relp_sva as S
    import relp_sva_moe_run as R
    from relp_moe_p10_methods_run import load_engine

    out = a.output_dir
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    m, ident_extra = load_engine(a.model_dir, a.dtype)
    ident = {**R.identity(m, a.model_dir, S), **ident_extra(m)}
    dense = bool(getattr(m, "dense", False))
    K, LAY = a.steps, list(a.layers)
    tasks = {}
    for task in a.tasks:
        meta, _ = S.read_split(a.manifest_dir, task, "calibration")
        S.check_tokenizer_files(a.model_dir, meta)
        vf = a.root / a.model_key / "paper" / task / "verify" / "verification.json"
        v = json.loads(vf.read_text())
        if not v.get("passed") or v["identity"] != ident or v["task"] != task or \
                v["manifest_sha256"] != S.sha(a.manifest_dir / "manifest.json"):
            p.error(f"verification failed / stale for {task}")
        _, rows = S.read_split(a.manifest_dir, task, "discovery")
        rows = rows[:a.pairs]
        xdir = a.root / a.model_key / "paper" / task / "p10_x8"
        xc = pd.read_parquet(xdir / "cases.parquet")
        if list(xc.row_id) != [r["row_id"] for r in rows]:
            p.error(f"{task}: rows differ from the X8 cases")
        poss = {tuple(r["changed_positions"]) for r in rows}
        if len(poss) != 1 or len(next(iter(poss))) != 1:
            p.error(f"{task}: needs one shared changed position, got {poss}")
        tasks[task] = dict(rows=rows, pos=next(iter(poss))[0], units=pd.read_parquet(xdir / "units.parquet"), x8cases=xc,
                           vsha=S.sha(vf))
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "identity": ident, "status": "running",
              "script_sha256": S.sha(__file__), "manifest_sha256": S.sha(a.manifest_dir / "manifest.json"),
              "verification_sha256": {t: d["vsha"] for t, d in tasks.items()}, "steps": K, "layers": LAY, "pairs": a.pairs}
    S.write_json(out / "run_meta.json", common)
    t0 = time.time()
    dev = m.dev

    # ---- groups: per task, base [A; B] and path (j * n + i)
    groups = []
    with torch.no_grad():
        for task, d in tasks.items():
            rows = d["rows"]
            n = len(rows)
            A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
            tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
            eA = F.embedding(A.to(dev), m.embed)
            eB = F.embedding(Bb.to(dev), m.embed)
            pts = [eB] + [(eB.float() + (j / K) * (eA.float() - eB.float())).to(eB.dtype) for j in range(1, K)] + [eA]
            groups.append(dict(task=task, kind="base", h=torch.cat([eA, eB]), tg=tg * 2, fo=fo * 2, n=n, pos=d["pos"], rec={}))
            groups.append(dict(task=task, kind="path", h=torch.cat(pts), tg=tg * (K + 1), fo=fo * (K + 1), n=n, pos=d["pos"],
                               rec={}))
        for g in groups:
            g["T"] = g["h"].shape[1]
            g["cos"], g["sin"] = m.rope(g["T"], g["h"])
            g["mask"] = m.causal_mask(g["h"].shape[0], g["T"], g["h"].dtype)
            g["emb_pos"] = g["h"][:, g["pos"]].float().cpu()
        checks = {"layer_replication_bit_exact": True}
        for l, w in m.stream():
            for gi, g in enumerate(groups):
                h = g["h"]
                Bn, T, H = h.shape
                a_ = m.attention(m.rms(h, w.ln1, False), w, g["cos"], g["sin"], g["mask"], False)
                h1 = h + a_
                xf = m.rms(h1, w.ln2, False).view(-1, H)
                topi, topw = m.route(xf, w)
                o, _, c = m.experts(xf, topi, topw, w, False, l in LAY)
                hn = h1 + o.view(Bn, T, H)
                if l == LAY[0] and g["kind"] == "base":
                    href, _ = m.layer(h, w, g["cos"], g["sin"], g["mask"])
                    checks["layer_replication_bit_exact"] &= bool(torch.equal(href, hn))
                    del href
                if l in LAY:
                    ps = g["pos"]
                    k = topi.shape[1]
                    idx = torch.arange(Bn, device=dev) * T + ps
                    g["rec"][l] = dict(hin=h[:, ps].float().cpu(), attn=a_[:, ps].float().cpu(),
                                       moe=o.view(Bn, T, H)[:, ps].float().cpu(), topi=topi[idx].cpu(),
                                       topw=topw[idx].float().cpu(), c=c[idx].float().cpu().view(Bn, k, H))
                g["h"] = hn
                del a_, h1, xf, topi, topw, o, c
            del w
        for g in groups:
            g["delta"] = m.readout(g["h"], g["tg"], g["fo"]).float().cpu().numpy()
            g["h"] = None
    secs_fwd = time.time() - t0

    # ---- per task outputs (CPU, float64)
    summ = {}
    for task, d in tasks.items():
        gb = next(g for g in groups if g["task"] == task and g["kind"] == "base")
        gp = next(g for g in groups if g["task"] == task and g["kind"] == "path")
        n = gb["n"]
        U = d["units"]
        cur_rows, unit_rows, lay_rows = [], [], []
        resid = {"emb": (gb["emb_pos"][:n] - gb["emb_pos"][n:]).numpy()}
        maxrel0 = maxrelK = 0.0
        route_mis = 0
        for l in LAY:
            rb, rp = gb["rec"][l], gp["rec"][l]
            resid[f"attn{l}"] = (rb["attn"][:n] - rb["attn"][n:]).numpy()
            resid[f"moe{l}"] = (rb["moe"][:n] - rb["moe"][n:]).numpy()
            for comp in ("moe", "attn", "hin"):
                X = rp[comp].double().view(K + 1, n, -1)
                Dl = X[K] - X[0]
                nn2 = (Dl * Dl).sum(-1).clamp_min(1e-30)
                pr = ((X - X[0]) * Dl).sum(-1) / nn2                                     # [K + 1, n]
                for i in range(n):
                    for j in range(K + 1):
                        lay_rows.append(dict(pair=i, layer=l, comp=comp, step=j, alpha=j / K, p=float(pr[j, i]),
                                             norm_D=float(nn2[i].sqrt())))

        def contrib(rec, row, e):
            hit = (rec["topi"][row] == e).nonzero()
            if hit.numel() == 0:
                return torch.zeros(rec["c"].shape[-1], dtype=torch.float64), False, 0.0
            s = int(hit[0, 0])
            return rec["c"][row, s].double(), True, float(rec["topw"][row, s])

        dunit = []
        for r_ in U.itertuples():
            i, l, e = int(r_.pair), int(r_.layer), int(r_.expert)
            rb, rp = gb["rec"][l], gp["rec"][l]
            cA, inA, _ = contrib(rb, i, e)
            cB, inB, _ = contrib(rb, n + i, e)
            if bool(inA) != bool(r_.active_A) or bool(inB) != bool(r_.active_B):
                route_mis += 1
            cs, rt, wt = zip(*[contrib(rp, j * n + i, e) for j in range(K + 1)])
            C_ = torch.stack(cs)                                                          # [K + 1, H]
            Du = C_[K] - C_[0]
            nD = float(Du.norm())
            rel0 = float((C_[0] - cB).norm() / max(float(cB.norm()), 1e-6)) if inB else float(C_[0].norm())
            relK = float((C_[K] - cA).norm() / max(float(cA.norm()), 1e-6)) if inA else float(C_[K].norm())
            maxrel0, maxrelK = max(maxrel0, rel0), max(maxrelK, relK)
            dunit.append((cA - cB).float().numpy())
            for j in range(K + 1):
                dj = C_[j] - C_[0]
                pj = float((dj @ Du) / max(nD ** 2, 1e-30))
                off = float((dj - pj * Du).norm() / max(nD, 1e-30))
                cur_rows.append(dict(pair=i, unit=int(r_.unit), layer=l, expert=e, step=j, alpha=j / K, p=pj, off=off,
                                     routed=bool(rt[j]), weight=wt[j]))
            unit_rows.append(dict(pair=i, unit=int(r_.unit), layer=l, expert=e, norm_D=nD, norm_cB=float(cB.norm()),
                                  norm_cA=float(cA.norm()), routed_A=inA, routed_B=inB, x8_active_A=bool(r_.active_A),
                                  x8_active_B=bool(r_.active_B), step0_vs_B=rel0, stepK_vs_A=relK,
                                  norm_DAB=float((cA - cB).norm())))
        resid["units"] = np.stack(dunit).astype(np.float32)
        resid["units_pair"] = U.pair.values.astype(np.int16)
        resid["units_unit"] = U.unit.values.astype(np.int16)
        np.savez_compressed(out / f"{task}_resid.npz", **resid)
        pd.DataFrame(cur_rows).to_parquet(out / f"{task}_curves.parquet", index=False)
        pd.DataFrame(unit_rows).to_parquet(out / f"{task}_units.parquet", index=False)
        pd.DataFrame(lay_rows).to_parquet(out / f"{task}_layers.parquet", index=False)
        mp = gp["delta"].reshape(K + 1, n)
        mA, mB = gb["delta"][:n], gb["delta"][n:]
        np.savez_compressed(out / f"{task}_margin.npz", path=mp, base_A=mA, base_B=mB)
        xc = d["x8cases"]
        summ[task] = dict(pos=d["pos"], T=gb["T"], route_mismatch_vs_x8_units=route_mis,
                          max_rel_step0_vs_baseB=maxrel0, max_rel_stepK_vs_baseA=maxrelK,
                          margin_step0_minus_baseB_maxabs=float(np.abs(mp[0] - mB).max()),
                          margin_stepK_minus_baseA_maxabs=float(np.abs(mp[K] - mA).max()),
                          margin_baseA_minus_x8_maxabs=float(np.abs(mA - xc.margin_A.values).max()),
                          margin_baseB_minus_x8_maxabs=float(np.abs(mB - xc.margin_B.values).max()))
        print(task, summ[task], flush=True)
    S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, "seconds_forward": secs_fwd,
                                         "dense": dense, "checks": {**checks, **summ},
                                         "semantics": "path rows: embeddings e_B + (j/K)(e_A - e_B) at every position (A and B differ "
                                                      "only at the changed position), natural forward with own routing; c_e = "
                                                      "routing weight x expert output at the changed position"})
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
