#!/usr/bin/env python3
"""Phase 10 (p10-llamamoe): the engine on a REAL LLaMA-MoE v2 checkpoint against the checkpoint's own code under transformers
4.42.4 (out of process: .venv-llamamoe + scripts/relp_p10_llamamoe_hfref.py, full model via from_pretrained(trust_remote_code)).

Inputs: the first --rows discovery rows of each SVA task of the model's paper manifest, as one batch [A rows; B rows] per task
(the composition the protocol's scoring uses) plus single-row batches of the first --singles rows (A and B). The engine runs
the same batch compositions in-process (.venv-relp). Compared per batch: the metric F (fp32 readout), the residual entering
the final norm (last position), every layer's MoE output (routed sum + residual MLP) at every position, and the routing
record (top-k sets and multipliers). Expected: equal bit for bit (same torch 2.15.0 + cu132 kernels in both environments,
same operations); any difference is reported with its size, never hidden.
Writes results/relp_sva_moe/<key>/hfcheck/{summary.json, summary.md, run_meta.json}; the dumped tensors are deleted.
Usage (GPU, through the queue): python scripts/relp_p10_llamamoe_hfcheck.py <key> [--rows 20] [--singles 2]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import relp_p10_llamamoe_common as C  # noqa: E402

REF_PY = ROOT / ".venv-llamamoe/bin/python"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("key")
    p.add_argument("--rows", type=int, default=20)
    p.add_argument("--singles", type=int, default=2)
    p.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    a = p.parse_args()
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_stream import Group, forward_pass
    out = ROOT / "results/relp_sva_moe" / a.key / "hfcheck"
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    md, mf = C.model_dir(a.key), C.manifest_dir(a.key)
    batches, names = [], []
    for task in C.TASKS:
        meta, rows = S.read_split(mf, task, "discovery")
        S.check_tokenizer_files(md, meta)
        rows = rows[: a.rows]
        A = torch.tensor([r["input_ids"] for r in rows])
        B = torch.tensor([r["reference_ids"] for r in rows])
        tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
        batches.append({"ids": torch.cat([A, B]), "target": tg + tg, "foil": fo + fo})
        names.append(f"{task}/batch{2 * len(rows)}")
        for i in range(a.singles):
            for side, X in (("A", A), ("B", B)):
                batches.append({"ids": X[i:i + 1], "target": tg[i:i + 1], "foil": fo[i:i + 1]})
                names.append(f"{task}/{rows[i]['row_id']}/{side}")
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    torch.save({"batches": batches, "dense_q": False}, tmp / "in.pt")
    env = dict(os.environ, HF_HOME=os.environ.get("HF_HOME", "/opt/dlami/nvme/hf"), TRANSFORMERS_VERBOSITY="error",
               HF_HUB_OFFLINE="1")
    r = subprocess.run([str(REF_PY), "-I", str(ROOT / "scripts/relp_p10_llamamoe_hfref.py"), "--model-dir", str(md),
                        "--inputs", str(tmp / "in.pt"), "--out", str(tmp / "out.pt"), "--dtype", a.dtype],
                       capture_output=True, text=True, env=env)
    (out / "hfref.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"reference failed (see {out / 'hfref.log'})")
    ref = torch.load(tmp / "out.pt", weights_only=False)
    t_ref = time.time() - t0
    m = C.load_engine(a.key, dtype=getattr(torch, a.dtype))
    groups = [Group(nm, b["ids"], b["target"], b["foil"], record_out=True, record_route=True) for nm, b in zip(names, batches)]
    forward_pass(m, groups)
    res, all_equal = {}, True
    for g, rb in zip(groups, ref["batches"]):
        B_, T_ = g.ids.shape
        d = g.delta.float().cpu()
        rec = {"rows": B_, "T": T_, "F_equal": bool(torch.equal(d, rb["F"])), "F_max_abs": float((d - rb["F"]).abs().max()),
               "F_mean_abs": float(rb["F"].abs().mean()),
               "final_residual_equal": bool(torch.equal(g.residual_final.cpu(), rb["final_residual"]))}
        oe, omax, te, we = [], 0.0, [], []
        for l in range(m.L):
            o = g.outs[l].cpu()
            oe.append(bool(torch.equal(o, rb["outs"][l])))
            omax = max(omax, float((o.float() - rb["outs"][l].float()).abs().max()))
            ti, tw = g.routes[l][0].reshape(B_ * T_, -1), g.routes[l][1].reshape(B_ * T_, -1)
            te.append(bool(torch.equal(ti, rb["topi"][l])))
            we.append(bool(torch.equal(tw, rb["topw"][l])))
        rec.update(layers_out_equal=int(sum(oe)), layers=m.L, out_max_abs=omax, layers_topi_equal=int(sum(te)),
                   layers_topw_equal=int(sum(we)), first_unequal_layer=next((l for l, x in enumerate(oe) if not x), None))
        all_equal &= rec["F_equal"] and rec["final_residual_equal"] and all(oe) and all(te) and all(we)
        res[g.name] = rec
    summ = {"model": a.key, "model_dir": str(md), "engine": type(m).__name__, "reference": ref["meta"],
            "all_bit_identical": bool(all_equal), "batches": res, "seconds_reference": round(t_ref, 1),
            "seconds_total": round(time.time() - t0, 1)}
    C.write_json(out / "summary.json", summ)
    lines = [f"# Engine vs the checkpoint's own code (transformers {ref['meta']['transformers']}), {a.key}", "",
             f"All quantities bit-identical: **{all_equal}**. Reference: {ref['meta']['model_class']}, attention "
             f"{ref['meta']['attn_implementation']}, moe_type {ref['meta']['moe_type']}, torch {ref['meta']['torch']}.", "",
             "| batch | rows x T | F equal | max abs dF | final residual equal | layers MoE out equal | max abs out | top-k sets equal | weights equal |",
             "|---|---|---|---|---|---|---|---|---|"]
    for nm, x in res.items():
        lines.append(f"| {nm} | {x['rows']} x {x['T']} | {x['F_equal']} | {x['F_max_abs']:.3g} | {x['final_residual_equal']} | "
                     f"{x['layers_out_equal']}/{x['layers']} | {x['out_max_abs']:.3g} | {x['layers_topi_equal']}/{x['layers']} | "
                     f"{x['layers_topw_equal']}/{x['layers']} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    shutil.rmtree(tmp)
    C.write_json(out / "run_meta.json", {"status": "complete", "utc": C.utc(), "command": sys.argv,
                                         "all_bit_identical": bool(all_equal), "seconds": summ["seconds_total"]})
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
