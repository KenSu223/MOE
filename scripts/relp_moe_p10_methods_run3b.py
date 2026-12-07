#!/usr/bin/env python3
"""Phase 10, agent p10-methods (fix-up by p10-methods2): memory-bounded X6 neuron add-back (`naddback`) on tasks whose prompts
vary in length - a drop-in replacement for `scripts/relp_moe_p10_methods_run3.py naddback`, which runs out of GPU memory when a
length bucket is large (l_bind: one bucket of 224 held-out rows x 21 tokens; 40 labels x 2 interventions x 224 rows are alive
at once in one streamed pass).

What is identical to run3 (by construction, so the output is the same row for row):
  * the verification gate, the held-out rows, the neuron rankings and the label set (6 rankings x 10 budgets + 3 random seeds
    matched to relp_B_signed), the interventions (denoise: input B, the selected neurons' q := A's at the two role positions;
    noise: input A, := B's) and the output file p10_naddback/interventions.parquet (same columns, same record order);
  * the evaluation batches: run3 evaluates labels in chunks of 40 (--orig-per); inside moetrace.relp_moe_p10_methods.
    evaluate_roles_n the 80 (label, intervention) specs of a chunk are cut into groups of max(1, 1040 // n) specs for a
    bucket of n rows, and every group is one batch. This runner forms exactly the same groups, but splits the list of groups
    of one (chunk, bucket) into several lockstep clients so that the rows alive in one pass stay under --pass-gb (estimate
    per token-row: (k*I + k*H) * 2 bytes, as the SVA runner's --label-gb). Lockstep clients never run concurrently and every
    group is its own batch, so the margins are bit-identical to an unbounded run3 pass.
Only naddback is implemented. Output: <base-dir>/<out-sub, default p10_naddback>/{interventions.parquet, run_meta.json}.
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

from relp_moe_p10_methods_run3 import NEURON_BUDGETS  # noqa: E402  (constants only; run3's main() is not called)

KINDS = ("noise", "denoise")


def eval_groups(m, A, Bb, target, foil, rolepos, mask_list, spec, slices):
    """moetrace.relp_moe_p10_methods.evaluate_roles_n restricted to the spec groups `slices` ([(s0, s1)] into `spec`, a list of
    (label index into mask_list, kind)); group construction, overrides and readout copied verbatim. Returns
    (margin_A [n], margin_B [n], {spec index: margin [n]})."""
    import torch
    from moetrace.relp_moe_p10_methods import RoleNeuronS
    from moetrace.relp_moe_stream import Group, Override, forward_pass
    n, T = A.shape
    dev = m.dev
    role_of = torch.full((n, T), 2, dtype=torch.long)
    for r in range(2):
        role_of[torch.arange(n), rolepos[:, r]] = r
    role_of = role_of.to(dev)
    ar = torch.arange(n, device=dev)
    base = Group("base", torch.cat([A, Bb]), list(target) * 2, list(foil) * 2, pairs=True, keep=set())
    groups = []
    for s0, s1 in slices:
        sub = spec[s0:s1]
        ids = torch.cat([(Bb if kind == "denoise" else A) for _, kind in sub])

        def ofn(l, w, st, sub=sub):
            out = []
            src = st["layer_out"]["base"]
            for bi, (li, kind) in enumerate(sub):
                mk = mask_list[li][l]
                if not bool(mk.any()):
                    continue
                rows_mask = torch.zeros(len(sub) * n, dtype=torch.bool, device=dev)
                rows_mask[bi * n:(bi + 1) * n] = True
                srows = ar + n if kind == "noise" else ar
                out.append(Override(rows=rows_mask, S=RoleNeuronS(mk.to(dev), role_of), value="source", src=src, src_rows=srows))
            return out or None
        groups.append(Group(f"ivn{s0}", ids, list(target) * len(sub), list(foil) * len(sub), override_fn=ofn))
    forward_pass(m, [base] + groups)
    res = {}
    for (s0, s1), g in zip(slices, groups):
        d = g.delta.float().cpu().view(s1 - s0, n)
        for j in range(s1 - s0):
            res[s0 + j] = d[j]
    return base.delta[:n].float().cpu(), base.delta[n:].float().cpu(), res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("naddback",))
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--out-sub", default="p10_naddback")
    p.add_argument("--pass-gb", type=float, default=4.0, help="estimated activation memory per lockstep pass")
    p.add_argument("--orig-per", type=int, default=40, help="run3's label chunk (defines the evaluation groups)")
    p.add_argument("--chunk-rows", type=int, default=1040, help="evaluate_roles_n's rows per group (defines the groups)")
    p.add_argument("--max-rows", type=int, default=0, help="smoke only")
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_p8 import lockstep
    import relp_sva_moe_run as R
    import relp_moe_p8_run as P2
    import relp_moe_p10_methods_run as RUN
    from relp_moe_p8_run3 import buckets_of
    out = a.base_dir / a.out_sub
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
              "script_sha256": S.sha(__file__), "p10_module_sha256": S.sha(ROOT / "moetrace/relp_moe_p10_methods.py"),
              "runner": "relp_moe_p10_methods_run3b (memory-bounded naddback; groups identical to run3)", "status": "running"}
    S.write_json(out / "run_meta.json", common)
    log = lambda s_: print(f"{s_} ({time.time() - t0:.0f}s)", flush=True)

    rows, split_of = P2.load_rows(S, a.manifest_dir, a.task, ["validation", "test"], a.max_rows)
    Label = namedtuple("Label", "ranking seed budget")
    # ---- rankings and labels: verbatim from run3 naddback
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
    mask_list = [masks[k_] for k_ in labs]
    buckets = list(buckets_of(rows).items())                      # [(T, [row index])], sorted by T (as run3)

    # ---- work plan: (chunk, bucket) -> run3's groups -> clients under the per-pass budget
    per_tok = (m.k * m.I + m.k * m.H) * 2
    cap = max(1, int(a.pass_gb * 1e9 // per_tok))                 # token-rows per pass
    chunks = [list(range(c0, min(len(labs), c0 + a.orig_per))) for c0 in range(0, len(labs), a.orig_per)]
    clients = []                                                  # dict(chunk, T, idx, spec, slices, cost)
    for ci, lab_ix in enumerate(chunks):
        spec = [(li, kind) for li in lab_ix for kind in KINDS]
        for T, idx in buckets:
            n = len(idx)
            pg = max(1, a.chunk_rows // n)
            gs = [(s0, min(len(spec), s0 + pg)) for s0 in range(0, len(spec), pg)]
            base_cost = 2 * n * T
            cur, cost = [], base_cost
            for s0, s1 in gs:
                c = (s1 - s0) * n * T
                if cur and cost + c > cap:
                    clients.append(dict(chunk=ci, T=T, idx=idx, spec=spec, slices=cur, cost=cost))
                    cur, cost = [], base_cost
                cur.append((s0, s1))
                cost += c
            clients.append(dict(chunk=ci, T=T, idx=idx, spec=spec, slices=cur, cost=cost))
    passes, cur, cost = [], [], 0
    for c in clients:
        if cur and cost + c["cost"] > cap:
            passes.append(cur)
            cur, cost = [], 0
        cur.append(c)
        cost += c["cost"]
    if cur:
        passes.append(cur)
    log(f"plan: {len(chunks)} label chunks x {len(buckets)} buckets -> {len(clients)} clients in {len(passes)} passes "
        f"(cap {cap} token-rows = {a.pass_gb} GB at {per_tok} B per token-row)")

    def tensors(rs):
        return R.ids_tensor(rs), R.ids_tensor(rs, True), [r["target_id"] for r in rs], [r["foil_id"] for r in rs]

    def job(mp, c):
        rs = [rows[i] for i in c["idx"]]
        A, Bb, tg, fo = tensors(rs)
        rolepos = torch.tensor([[r["roles"]["subject"], r["roles"]["final"]] for r in rs])
        return eval_groups(mp, A, Bb, tg, fo, rolepos, mask_list, c["spec"], c["slices"])

    got = {}                                                      # (chunk, T) -> {'A', 'B', spec index -> margin}
    for pi, part in enumerate(passes):
        rr = lockstep(m, [lambda mp, c=c: job(mp, c) for c in part])
        for c, (mA, mB, res) in zip(part, rr):
            d = got.setdefault((c["chunk"], c["T"]), {"A": mA, "B": mB, "m": {}})
            if not (torch.equal(d["A"], mA) and torch.equal(d["B"], mB)):
                log(f"WARNING base margins differ between clients of chunk {c['chunk']} T={c['T']}")
            d["m"].update(res)
        del rr
        torch.cuda.empty_cache()
        log(f"passes {pi + 1}/{len(passes)}")

    # ---- records in run3's order: chunk -> bucket (sorted T) -> label -> intervention -> row
    recs = []
    for ci, lab_ix in enumerate(chunks):
        for T, idx in buckets:
            d = got[(ci, T)]
            for k_, li in enumerate(lab_ix):
                lab = labs[li]
                for kk, kind in enumerate(KINDS):
                    mg = d["m"][2 * k_ + kk]
                    for j, i in enumerate(idx):
                        recs.append({"row_id": rows[i]["row_id"], "group_id": rows[i]["group_id"], "split": split_of[i],
                                     "unit": "neuron_role", "ranking": lab.ranking, "seed": lab.seed, "budget": lab.budget,
                                     "intervention": kind, "margin": float(mg[j]), "margin_A": float(d["A"][j]),
                                     "margin_B": float(d["B"][j])})
    pd.DataFrame(recs).to_parquet(out / "interventions.parquet", index=False)
    S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, "rows": len(rows),
                                         "rankings": list(order), "budgets": NEURON_BUDGETS, "eligible": int(elig.sum()),
                                         "interventions": "denoise: input B, the selected neurons' q := A's at the role positions; "
                                                          "noise: input A, := B's",
                                         "plan": {"pass_gb": a.pass_gb, "cap_token_rows": cap, "orig_per": a.orig_per,
                                                  "chunk_rows": a.chunk_rows, "clients": len(clients), "passes": len(passes)}})
    log("naddback done")


if __name__ == "__main__":
    main()
