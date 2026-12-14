#!/usr/bin/env python3
"""Phase 11 V1, agent p11-tests: is RelP's early-site miss a numerical (bf16) effect? Dense Qwen3-4B-Base, SVA, GPU.

For each dtype (bfloat16, float32) the same dense layer-streaming engine (moetrace.relp_dense_stream, the engine verified bit-exact
against transformers in bf16) computes, on the discovery pairs of each SVA task:
  RelP      endpoint-B scores (q_A - q_B) . beta_B (relp_moe_p8.multi_backward, rule 'relp'), also the plain gradient ('grad')
            and the counterfactual product rule ('relp_cf', via relp_moe_p10_methods.cf_view) for reference;
            summed at layer 0 and the changed token (the first changed position, as X10's early-site diagnostic);
  exact     the whole layer-0 MLP output at that position patched from A into B (relp_moe_p10_methods.subset_margins: complete
            replacement, downstream recomputed): F(patched) - F(B), within one batch composition;
  ratio     sum over pairs of the layer-0 changed-token score / sum of the exact effect (ratio of means), per task and method;
            per-pair Pearson of score vs exact effect.
No verification gate (no fp32 verification exists); instead, with --hf-check N, the margins F_A / F_B of the first N pairs from the
engine are compared with transformers' own forward in the same dtype on the GPU (after the engine is released).
Output: <output-dir>/v1.parquet (per dtype x task x pair: scores, exact), summary.json, run_meta.json.

Usage: python scripts/relp_p11_tests_v1.py --model-dir D --manifest-root data/relp_sva/qwen3_4b_paper_v1 --output-dir
       results/relp_p11/tests/v1/qwen3_4b [--tasks simple nounpp rc within_rc] [--pairs 300] [--chunk 100] [--hf-check 20]"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["simple", "nounpp", "rc", "within_rc"])
    p.add_argument("--dtypes", nargs="+", default=["bfloat16", "float32"])
    p.add_argument("--pairs", type=int, default=300)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--hf-check", type=int, default=20)
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace import relp_dense_stream as D
    from moetrace import relp_moe_p10_methods as M
    from moetrace.relp_moe_p8 import endpoint_triples, multi_backward
    from moetrace.relp_moe_stream import Group, forward_pass
    import relp_sva_moe_run as R
    out = a.output_dir
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "script_sha256": S.sha(__file__),
              "dense_engine_sha256": S.sha(ROOT / "moetrace/relp_dense_stream.py"), "torch": torch.__version__, "status": "running"}
    S.write_json(out / "run_meta.json", common)
    log = lambda s: print(f"{s} ({time.time() - t0:.0f}s)", flush=True)
    data = {}
    for task in a.tasks:
        meta, rows = S.read_split(a.manifest_root, task, "discovery")
        rows = rows[:a.pairs]
        data[task] = rows
    S.check_tokenizer_files(a.model_dir, meta)
    recs, margins = [], {}
    for dt in a.dtypes:
        m = D.load_engine(str(a.model_dir.resolve()), "cuda", getattr(torch, dt), True)
        if not getattr(m, "dense", False):
            raise SystemExit("V1 expects a dense checkpoint")
        mv = M.cf_view(m)
        for task, rows in data.items():
            n = len(rows)
            A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
            tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
            pm = R.pool_mask(rows, "non_special")
            pos = rows[0]["changed_positions"][0]
            if any(r["changed_positions"][0] != pos for r in rows):
                raise ValueError(f"{task}: changed position differs across pairs")
            sc = {v: np.zeros(n) for v in ("relp", "grad", "relp_cf")}
            sc_all0 = {v: np.zeros(n) for v in sc}
            fa, fb = np.zeros(n), np.zeros(n)
            for c0 in range(0, n, a.chunk):
                c1 = min(n, c0 + a.chunk)
                nc = c1 - c0
                g = Group("score", torch.cat([A[c0:c1], Bb[c0:c1]]), tg[c0:c1] + tg[c0:c1], fo[c0:c1] + fo[c0:c1], record_h_in=True)
                forward_pass(mv, [g])
                fa[c0:c1], fb[c0:c1] = g.delta[:nc].float().cpu().numpy(), g.delta[nc:].float().cpu().numpy()
                r = multi_backward(mv, g, endpoint_triples(nc, "B"), pm[c0:c1], ["relp", "grad", "relp_cf"])
                for v in sc:
                    pe = r[v]["pair_expert"]                                     # [nc, L, T, 1]
                    sc[v][c0:c1] = pe[:, 0, pos].sum(-1).double().numpy()
                    sc_all0[v][c0:c1] = pe[:, 0].sum((-1, -2)).double().numpy()
                del g, r
                torch.cuda.empty_cache()
            # exact whole layer-0 MLP patch at the changed position (denoise), empty + full per pair in one batch composition
            pair_idx = np.repeat(np.arange(n), 2)
            Sx = torch.zeros(2 * n, 1, 1, dtype=torch.bool)
            Sx[1::2] = True
            res = M.subset_margins(m, A, Bb, tg, fo, pos, [0], pair_idx, Sx, group_rows=2 * a.chunk, log=log)
            mg = res["margin"].double().numpy()
            exact = mg[1::2] - mg[0::2]
            margins[(dt, task)] = (res["margin_A"].numpy(), res["margin_B"].numpy())
            for i in range(n):
                recs.append(dict(dtype=dt, task=task, pair=i, row_id=rows[i]["row_id"], pos=pos, F_A=fa[i], F_B=fb[i],
                                 F_A_patchpass=float(res["margin_A"][i]), F_B_patchpass=float(res["margin_B"][i]), exact_l0=exact[i],
                                 **{f"{v}_l0pos": sc[v][i] for v in sc}, **{f"{v}_l0all": sc_all0[v][i] for v in sc}))
            log(f"{dt} {task}: exact {exact.mean():.3f}, relp {sc['relp'].mean():.4f} (ratio {sc['relp'].sum() / exact.sum():.4f}), "
                f"relp_cf ratio {sc['relp_cf'].sum() / exact.sum():.3f}, grad ratio {sc['grad'].sum() / exact.sum():.4f}")
        del m, mv
        gc.collect()
        torch.cuda.empty_cache()
    df = pd.DataFrame(recs)
    df.to_parquet(out / "v1.parquet", index=False)
    summ = {}
    for (dt, task), s in df.groupby(["dtype", "task"]):
        d = {"pairs": len(s), "exact_mean": float(s.exact_l0.mean()), "F_A_mean": float(s.F_A.mean()), "F_B_mean": float(s.F_B.mean())}
        for v in ("relp", "grad", "relp_cf"):
            d[f"{v}_ratio"] = float(s[f"{v}_l0pos"].sum() / s.exact_l0.sum())
            d[f"{v}_pearson"] = float(np.corrcoef(s[f"{v}_l0pos"], s.exact_l0)[0, 1])
            d[f"{v}_mean"] = float(s[f"{v}_l0pos"].mean())
        summ[f"{dt}/{task}"] = d
    if set(a.dtypes) >= {"bfloat16", "float32"}:
        x = df[df.dtype == "bfloat16"].set_index(["task", "pair"])
        y = df[df.dtype == "float32"].set_index(["task", "pair"])
        for col in ("F_A", "F_B", "exact_l0", "relp_l0pos", "grad_l0pos", "relp_cf_l0pos"):
            summ[f"bf16_vs_fp32/{col}"] = {"pearson": float(np.corrcoef(x[col], y[col])[0, 1]),
                                          "mean_abs_diff": float((x[col] - y[col]).abs().mean()),
                                          "mean_abs_fp32": float(y[col].abs().mean())}
    # transformers' own forward in each dtype (first N pairs per task) vs the engine's margins
    hf = {}
    if a.hf_check > 0:
        from transformers import AutoModelForCausalLM
        for dt in a.dtypes:
            model = AutoModelForCausalLM.from_pretrained(str(a.model_dir), dtype=getattr(torch, dt)).to("cuda").eval()
            for task, rows in data.items():
                rr = rows[:a.hf_check]
                A, Bb = R.ids_tensor(rr).cuda(), R.ids_tensor(rr, True).cuda()
                tg = torch.tensor([r["target_id"] for r in rr], device="cuda")
                fo = torch.tensor([r["foil_id"] for r in rr], device="cuda")
                with torch.no_grad():
                    out_ = []
                    for ids in (A, Bb):
                        lg = model(input_ids=ids).logits[:, -1].float()
                        out_.append((lg.gather(1, tg[:, None]) - lg.gather(1, fo[:, None]))[:, 0].cpu().numpy())
                s = df[(df.dtype == dt) & (df.task == task)].sort_values("pair").head(a.hf_check)
                hf[f"{dt}/{task}"] = {"max_abs_diff_F_A": float(np.abs(out_[0] - s.F_A.to_numpy()).max()),
                                      "max_abs_diff_F_B": float(np.abs(out_[1] - s.F_B.to_numpy()).max()),
                                      "mean_abs_F": float(np.abs(out_[0]).mean())}
            del model
            gc.collect()
            torch.cuda.empty_cache()
        log(f"hf check: {hf}")
    S.write_json(out / "summary.json", {"summary": summ, "hf_check": hf})
    S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, "tasks": a.tasks, "dtypes": a.dtypes,
                 "pairs": a.pairs, "hf_check_pairs": a.hf_check,
                 "definitions": {"score": "RelP endpoint B, summed at layer 0 and the first changed position, mean over discovery pairs",
                                 "exact": "F(B with the layer-0 MLP output at that position from A) - F(B), downstream recomputed",
                                 "ratio": "sum of scores / sum of exact effects (ratio of means)"}})
    log("V1 done")


if __name__ == "__main__":
    main()
