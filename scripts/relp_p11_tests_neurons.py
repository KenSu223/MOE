#!/usr/bin/env python3
"""Phase 11 X9(b), agent p11-tests: neuron-level RelP-cf on SVA (the X6 comparison at Arora et al.'s granularity).

  scores   all discovery pairs; one forward of [A; B] per chunk and ONE reverse stream at endpoint B serve the rules relp,
           relp_nohalf, relp_cf, relp_cf_rw (moetrace.relp_moe_p10_methods.cf_view / CF_RULES; dense engines: relp_cf_rw =
           relp_cf); neuron-level totals = mean over pairs of (q_A - q_B) . beta_B per (layer, position, expert, neuron)
           -> neurons.npz (top neurons per rule, scripts/relp_moe_p10_methods_run.save_top format), support.npz, run_meta.json
           (checks: relp vs the Phase-7 endpoint-B aggregate; relp_cf neuron totals summed per expert vs p10_cfrules/scores_B.npz)
  naddback held-out (validation + test) neuron add-back under the four interventions (denoise = rescue, noise = disruption, keep =
           faithfulness, remove = completeness; the protocol's mean_q_routed baseline), as X6's naddback
           (scripts/relp_moe_p10_methods_run.py naddback): rankings relp_B_signed (RelP endpoint B, Phase-7 aggregate),
           relp_cf_signed, relp_cf_rw_signed (MoE only), relp_nohalf_signed; random sets matched to relp_B_signed with the plan's
           seeds (= X6's random masks); budgets 1 ... 2,000 -> interventions.parquet, summary.json
Engine loading and the verification gate are those of scripts/relp_moe_p10_methods_run.py (imported, unchanged).

Usage: python scripts/relp_p11_tests_neurons.py scores|naddback --model-dir D --manifest-dir M --task T --verification V
       --phase7-dir P --output-dir results/relp_p11/tests/<model>/<task>/{nscores,naddback} [--chunk N] [--scores-dir DIR]"""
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

RULES = ["relp", "relp_nohalf", "relp_cf", "relp_cf_rw"]
BUDGETS = [1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("scores", "naddback"))
    for f in ("--model-dir", "--manifest-dir", "--verification", "--phase7-dir", "--output-dir"):
        p.add_argument(f, type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--chunk", type=int, default=100, help="scores: pairs per pass")
    p.add_argument("--pairs", type=int, default=0, help="scores: first N discovery pairs (0 = all; smoke only otherwise)")
    p.add_argument("--keep", type=int, default=20000, help="top neurons stored per rule (by |value| and by signed value)")
    p.add_argument("--scores-dir", type=Path, default=None, help="naddback: the scores run (default <output-dir>/../nscores)")
    p.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    p.add_argument("--eval-chunk", type=int, default=1040)
    p.add_argument("--label-gb", type=float, default=4.0)
    p.add_argument("--max-rows", type=int, default=0, help="naddback smoke only")
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    import relp_sva_moe_run as R
    import relp_moe_p10_methods_run as RUN
    from moetrace import relp_moe_p10_methods as M
    meta, _ = S.read_split(a.manifest_dir, a.task, "calibration")
    S.check_tokenizer_files(a.model_dir, meta)
    m, ident_extra = RUN.load_engine(a.model_dir, "bfloat16")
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
              "manifest_sha256": S.sha(a.manifest_dir / "manifest.json"), "identity": ident, "verification_sha256": S.sha(a.verification),
              "script_sha256": S.sha(__file__), "p10_module_sha256": S.sha(ROOT / "moetrace/relp_moe_p10_methods.py"), "status": "running"}
    S.write_json(out / "run_meta.json", common)
    t0 = time.time()
    done = lambda **kw: S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, **kw})
    log = lambda s: print(f"{s} ({time.time() - t0:.0f}s)", flush=True)
    p7 = a.phase7_dir
    dense = bool(getattr(m, "dense", False)) or m.E == 1

    if a.command == "scores":
        from moetrace.relp_moe_p8 import endpoint_triples, multi_backward
        from moetrace.relp_moe_stream import Group, forward_pass
        _, rows = S.read_split(a.manifest_dir, a.task, "discovery")
        rows = rows[:a.pairs] if a.pairs > 0 else rows
        n = len(rows)
        A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
        tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
        pm = R.pool_mask(rows, "non_special")
        mv = M.cf_view(m)
        rules = [r_ for r_ in RULES if not (dense and r_ == "relp_cf_rw")]
        tot, support, pe = {}, None, {r_: [] for r_ in rules}
        for c0 in range(0, n, a.chunk):
            c1 = min(n, c0 + a.chunk)
            nc = c1 - c0
            g = Group("score", torch.cat([A[c0:c1], Bb[c0:c1]]), tg[c0:c1] + tg[c0:c1], fo[c0:c1] + fo[c0:c1], record_h_in=True)
            forward_pass(mv, [g])
            r = multi_backward(mv, g, endpoint_triples(nc, "B"), pm[c0:c1], rules, neuron_agg=tuple(rules))
            for r_ in rules:
                tot[r_] = r[r_]["total"].float() if r_ not in tot else tot[r_] + r[r_]["total"].float()
                pe[r_].append(r[r_]["pair_expert"].sum(0))                       # [L, T, E] summed over the chunk's pairs
            support = r["support"] if support is None else support | r["support"]
            del g, r
            torch.cuda.empty_cache()
            log(f"scores: pairs {c1}/{n}")
        means = {r_: x_ / n for r_, x_ in tot.items()}
        RUN.save_top(out / "neurons.npz", means, a.keep)
        np.savez_compressed(out / "support.npz", packed=np.packbits(support.numpy().reshape(-1)), shape=np.array(support.shape))
        chk = {}
        ref = p7 / "score_endpointB/aggregate.pt"
        if ref.exists() and a.pairs <= 0:
            rm = torch.load(ref, map_location="cpu", weights_only=True)["mean"].float()
            x, y = means["relp"].reshape(-1), rm.reshape(-1)
            nz = (x != 0) | (y != 0)
            chk["relp_vs_phase7_endpointB"] = {"pearson": float(np.corrcoef(x[nz].numpy(), y[nz].numpy())[0, 1]),
                                               "max_abs_diff": float((x - y).abs().max()), "ref_max_abs": float(y.abs().max())}
        cf = p7 / "p10_cfrules/scores_B.npz"
        if cf.exists() and a.pairs <= 0:
            import relp_moe_p10_methods_common as C
            sp = C.load_sparse(cf)
            nr = int(sp.row.max()) + 1
            for r_ in rules:
                if r_ not in sp.columns:
                    continue
                ex = torch.zeros(means[r_].shape[:3], dtype=torch.float64)
                ex.index_put_((torch.tensor(sp.layer.values, dtype=torch.long), torch.tensor(sp.pos.values, dtype=torch.long),
                               torch.tensor(sp.expert.values, dtype=torch.long)),
                              torch.tensor(sp[r_].values, dtype=torch.float64), accumulate=True)
                ex /= nr
                mine = torch.stack(pe[r_]).sum(0).double() / n                       # expert-level from this run's backward
                nsum = means[r_].double().sum(-1)                                    # neuron totals summed per expert
                chk[f"{r_}_vs_p10_cfrules"] = {
                    "pearson_expert": float(np.corrcoef(mine.reshape(-1).numpy(), ex.reshape(-1).numpy())[0, 1]),
                    "max_abs_diff_expert": float((mine - ex).abs().max()), "ref_max_abs": float(ex.abs().max()),
                    "neuron_sum_vs_expert_max_abs_diff": float((nsum - mine).abs().max())}
        log(f"checks: {chk}")
        done(rows=n, rules=rules, endpoint="B", check=chk, keep=a.keep, shape="[L, T, E, I]",
             score="mean over discovery pairs of (q_A - q_B) . beta_B per neuron; beta from each rule's own reverse stream "
                   "(relp_cf: exact two-endpoint split of SiLU(g) * u; relp_cf_rw: also of routing weight x expert output)")
        return

    # ---- naddback ----
    from relp_moe_p8_run import load_rows
    sdir = a.scores_dir or out.parent / "nscores"
    sm = json.loads((sdir / "run_meta.json").read_text())
    if sm.get("status") != "complete":
        p.error(f"scores run {sdir} is not complete")
    rows, split_of = load_rows(S, a.manifest_dir, a.task, ["validation", "test"], a.max_rows)
    agg = torch.load(p7 / "score_zero/aggregate.pt", map_location="cpu", weights_only=True)
    elig = agg["support"]                                                        # [L, T, E, I]
    del agg
    vals = {"relp_B": torch.load(p7 / "score_endpointB/aggregate.pt", map_location="cpu", weights_only=True)["mean"]}
    for r_ in ("relp_cf", "relp_cf_rw", "relp_nohalf"):
        if r_ in sm["rules"]:
            vals[r_] = RUN.load_top(sdir / "neurons.npz", r_)
    for k_, v_ in vals.items():
        if tuple(v_.shape) != tuple(elig.shape):
            raise ValueError(f"{k_}: shape {tuple(v_.shape)} != support {tuple(elig.shape)}")
    cand = torch.where(elig.reshape(-1))[0]
    order = {}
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
        log(f"labels {min(len(labs), c0 + lpp)}/{len(labs)}")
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
    done(rows=len(rows), rankings=list(order), scores_dir=str(sdir), budgets=a.budgets, eligible=n_el,
         ranking_note="*_signed = helpful neurons first; relp_B = Phase-7 endpoint-B aggregate (as X6); random = matched to relp_B_signed "
                      "(same layer / position counts, the plan's seeds, = X6's random masks)")


if __name__ == "__main__":
    main()
