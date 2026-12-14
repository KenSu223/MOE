#!/usr/bin/env python3
"""Phase 11 X1 verification (b) (agent p11-arora): OUR engine's neuron-level scores at endpoint A for RelP, RelP without the half rule
and RelP-cf (moetrace/relp_moe_p10_methods.py CF_RULES), mean over the first --pairs discovery rows of
data/relp_sva/llama31_8b_paper_v1, to be compared with the authors' code running RelP-cf (scripts/relp_p11_arora.py ours).

Score per neuron (layer l, position t, neuron j) and pair: (q_A - q_B) . beta_A, q = SiLU(g) * u (down_proj input), beta_A = the
coefficient of the rule variant at the clean run A (= the authors' NAP steps 1: gradient at the clean run x (patch - clean) with the
metric logit(patch ans) - logit(clean ans); both signs flip). Engine: scripts/relp_p10_llama_engine.py (dense Llama on the Phase-9
dense stream engine) via relp_moe_p10_methods_run.load_engine; the Phase-7 verification gate (identity incl. engine hashes) is
required as in every Phase-10 runner. Runs in .venv-relp. Output: results/relp_p11/arora/verify/ours_engine/<task>/nodes.pt
({variant: float32 [L, T, I]}), run_meta.json. Modules are imported, never modified."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SNAP = "/opt/dlami/nvme/hf/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--pairs", type=int, default=300)
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--model-dir", default=SNAP)
    a = p.parse_args()
    import torch
    from moetrace import relp_sva as S
    from moetrace import relp_moe_p10_methods as M
    from moetrace.relp_moe_p8 import endpoint_triples, multi_backward
    from moetrace.relp_moe_stream import Group, forward_pass
    import relp_sva_moe_run as R
    from relp_moe_p10_methods_run import load_engine
    man = ROOT / "data/relp_sva/llama31_8b_paper_v1"
    p7 = ROOT / f"results/relp_sva_moe/llama31_8b/paper/{a.task}"
    meta, _ = S.read_split(man, a.task, "calibration")
    S.check_tokenizer_files(a.model_dir, meta)
    m, ident_extra = load_engine(a.model_dir, "bfloat16")
    ident = {**R.identity(m, a.model_dir, S), **ident_extra(m)}
    v = json.loads((p7 / "verify/verification.json").read_text())
    if not v.get("passed") or v["identity"] != ident or v["task"] != a.task or v["manifest_sha256"] != S.sha(man / "manifest.json"):
        raise SystemExit("verification gate failed (stale or for another model / task / runtime)")
    _, rows = S.read_split(man, a.task, "discovery")
    rows = rows[: a.pairs]
    n = len(rows)
    A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    pm = R.pool_mask(rows, "non_special")
    mv = M.cf_view(m)
    vs = ["relp", "relp_nohalf", "relp_cf"]
    tot = {}
    t0 = time.time()
    for c0 in range(0, n, a.chunk):
        c1 = min(n, c0 + a.chunk)
        nc = c1 - c0
        g = Group("score", torch.cat([A[c0:c1], Bb[c0:c1]]), tg[c0:c1] + tg[c0:c1], fo[c0:c1] + fo[c0:c1], record_h_in=True)
        forward_pass(mv, [g])
        r = multi_backward(mv, g, endpoint_triples(nc, "A"), pm[c0:c1], vs, neuron_agg=tuple(vs))
        for v_ in vs:
            x = r[v_]["total"][:, :, 0, :]                                   # [L, T, I] (dense: one expert)
            tot[v_] = x if v_ not in tot else tot[v_] + x
        del g, r
        torch.cuda.empty_cache()
        print(f"pairs {c1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    out = ROOT / f"results/relp_p11/arora/verify/ours_engine/{a.task}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({v_: (x / n).float() for v_, x in tot.items()} | {"rows": [r["row_id"] for r in rows]}, out / "nodes.pt")
    S.write_json(out / "run_meta.json", {"command": sys.argv, "task": a.task, "pairs": n, "variants": vs, "endpoint": "A",
                                          "rules": {k: M.CF_RULES[k] for k in vs if k in M.CF_RULES}, "identity": ident,
                                          "seconds": time.time() - t0, "score": "mean over pairs of (q_A - q_B) . beta_A per neuron"})
    print("saved", out / "nodes.pt")


if __name__ == "__main__":
    main()
