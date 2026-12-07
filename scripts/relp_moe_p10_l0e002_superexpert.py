#!/usr/bin/env python
"""Phase 10 A7 (p10-mech): does Mixtral-8x7B's "super expert" (layer 1 expert 3 at the first token; Su et al. 2025, arXiv
2507.23279) matter for SVA, and how necessary is L0E002 under zero ablation (as opposed to the swap)?

Outside our engines, like scripts/relp_moe_p10_l0e002_hf.py (whose helpers it imports; transformers 4.57.3 module classes in
the authors'-code env, one layer on the GPU at a time, bf16, eager attention, BOS kept). Each condition is run on both
sentences of every pair (A = input_ids, B = reference_ids), first N discovery pairs per SVA task:
  base
  L1E3@0     layer-1 expert 3's contribution removed at position 0 (<s>): MoE output rebuilt without it, the other routed
             expert keeps its weight (zero ablation, no renormalisation)
  L1E3@all   the same at every position
  L1E4@0     control: the co-routed expert at <s> (layer 1 expert 4) removed at position 0
  L0E2@t     layer-0 expert 2's contribution removed at the changed token t (zero ablation of the number expert)
  L0E2@all   layer-0 expert 2 removed at every position
  L0co@t     matched control: the OTHER expert routed at t (the co-routed partner of expert 2; expert code -1) removed
  ... reroute  the same expert's router logit set to -inf at those tokens before the softmax, so the token is routed to the
             next-best experts (re-routing knockout, as Phase 4's route_mask reroute)
Recorded: F = logit(A's verb) - logit(B's verb) at the last position for each sentence, the residual norm at position 0 after
layer 1 (the massive activation) and its largest |coordinate|.
Outputs: results/relp_p10/l0e002/superexpert/rows.parquet, run_meta.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRMSNorm, MixtralRotaryEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from relp_moe_p10_l0e002_hf import (DEFAULT_MODEL, TASKS, Checkpoint, MoEHooks, build_layer, causal_mask,  # noqa: E402
                                    load_task, sha256_file)

CONDS = [("base", None, None, None, None), ("L1E3@0", 1, 3, "bos", "zero"), ("L1E3@all", 1, 3, "all", "zero"),
         ("L1E4@0", 1, 4, "bos", "zero"), ("L0E2@t", 0, 2, "t", "zero"), ("L0E2@all", 0, 2, "all", "zero"),
         ("L1E3@0 reroute", 1, 3, "bos", "reroute"), ("L0E2@t reroute", 0, 2, "t", "reroute"),
         ("L0co@t", 0, -1, "t", "zero"), ("L0co@t reroute", 0, -1, "t", "reroute")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL)
    ap.add_argument("--manifest-dir", default=str(ROOT / "data/relp_sva/mixtral_paper_v1"))
    ap.add_argument("--n-pairs", type=int, default=40)
    ap.add_argument("--out", default=str(ROOT / "results/relp_p10/l0e002/superexpert"))
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    mdir = Path(args.model_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = MixtralConfig.from_pretrained(str(mdir))
    cfg._attn_implementation = "eager"
    E, k, L, H = cfg.num_local_experts, cfg.num_experts_per_tok, cfg.num_hidden_layers, cfg.hidden_size
    ck = Checkpoint(mdir)
    embed = ck.get("model.embed_tokens.weight", dev)
    W_U = ck.get("lm_head.weight", dev)
    fnorm = MixtralRMSNorm(H, eps=cfg.rms_norm_eps).to(dev, torch.bfloat16)
    fnorm.weight.data.copy_(ck.get("model.norm.weight", dev))
    rope = MixtralRotaryEmbedding(cfg, device=dev)
    G = {}
    for task in TASKS:
        rows, T = load_task(Path(args.manifest_dir), task, args.n_pairs)
        n, t = len(rows), rows[0]["changed_positions"][0]
        base = [r["input_ids"] for r in rows] + [r["reference_ids"] for r in rows]          # A_1..A_n, B_1..B_n
        ids = torch.tensor(base * len(CONDS), device=dev)
        h = F.embedding(ids, embed)
        cs = rope(h, torch.arange(T, device=dev)[None])
        G[task] = dict(rows=rows, n=n, T=T, t=t, h=h, cs=cs, mask=causal_mask(T, h.dtype, dev), nb=2 * n)
    bos_stats = {}
    for l in range(L):
        layer = build_layer(cfg, ck, l, dev)
        mh = MoEHooks(layer, E, k)
        mh.record = False
        with torch.no_grad():
            for task, g in G.items():
                T, t, nb = g["T"], g["t"], g["nb"]
                todo = []   # (row range, expert, positions) for zero ablation
                rer = []    # (flat token indices, expert) for re-routing
                for ci, (name, cl, ce, where, mode) in enumerate(CONDS):
                    if cl == l:
                        pos = [0] if where == "bos" else ([t] if where == "t" else list(range(T)))
                        if mode == "zero":
                            todo.append((range(ci * nb, (ci + 1) * nb), ce, pos))
                        else:
                            rer.append(([r * T + p for r in range(ci * nb, (ci + 1) * nb) for p in pos], ce))
                gh = None
                if rer:
                    def ghook(mod, inp, out, rer=rer):
                        out = out.clone()
                        for toks, e in rer:
                            ti = torch.tensor(toks, device=out.device)
                            if e == -1:   # the routed partner of expert 2 (top-2 of the unmodified logits, not expert 2)
                                top = torch.topk(out[ti].float(), 2, dim=-1)[1]
                                part = torch.where(top[:, 0] == 2, top[:, 1], top[:, 0])
                                out[ti, part] = float("-inf")
                            else:
                                out[ti, e] = float("-inf")
                        return out
                    gh = layer.block_sparse_moe.gate.register_forward_hook(ghook)
                if todo:
                    def rw(out_flat, sel, C, todo=todo, T=T):
                        z = torch.zeros(1, dtype=torch.long, device=out_flat.device)
                        for rr, e, pos in todo:
                            for r in rr:
                                for p in pos:
                                    tok = r * T + p
                                    ee = e
                                    if e == -1:
                                        others = [int(x) for x in sel[tok].tolist() if int(x) != 2]
                                        if not others:
                                            continue
                                        ee = others[0]
                                    if not (sel[tok] == ee).any():
                                        continue
                                    acc = torch.zeros(1, out_flat.shape[-1], dtype=out_flat.dtype, device=out_flat.device)
                                    for s in torch.argsort(sel[tok]).tolist():
                                        if int(sel[tok, s]) != ee:
                                            acc.index_add_(0, z, C[tok, s][None])
                                    out_flat[tok] = acc[0]
                        return out_flat
                    mh.rewrite = rw
                o = layer(g["h"], position_embeddings=g["cs"], attention_mask=g["mask"])
                g["h"] = o[0] if isinstance(o, tuple) else o
                mh.rewrite = None
                if gh is not None:
                    gh.remove()
                if l == 1:
                    h0 = g["h"][:, 0].float()
                    g["bos_norm"] = h0.norm(dim=-1).cpu()
                    g["bos_max"] = h0.abs().max(-1)[0].cpu()
        mh.remove()
        del layer
        torch.cuda.empty_cache()
        if l % 8 == 0 or l == L - 1:
            print(f"[superexpert] layer {l} ({time.time() - t0:.0f}s)", flush=True)
    recs = []
    with torch.no_grad():
        for task, g in G.items():
            n, nb = g["n"], g["nb"]
            tg = torch.tensor([r["target_id"] for r in g["rows"]], device=dev)
            fo = torch.tensor([r["foil_id"] for r in g["rows"]], device=dev)
            tg2, fo2 = torch.cat([tg, tg]).repeat(len(CONDS)), torch.cat([fo, fo]).repeat(len(CONDS))
            hN = fnorm(g["h"][:, -1])
            Fm = (hN.float() * (W_U[tg2].float() - W_U[fo2].float())).sum(-1).cpu()
            for ci, (name, *_rest) in enumerate(CONDS):
                for i in range(n):
                    a, b = ci * nb + i, ci * nb + n + i
                    recs.append(dict(task=task, row=i, row_id=g["rows"][i]["row_id"], condition=name, F_A=float(Fm[a]),
                                     F_B=float(Fm[b]), bos_norm_A=float(g["bos_norm"][a]), bos_max_A=float(g["bos_max"][a])))
    df = pd.DataFrame(recs)
    df.to_parquet(out / "rows.parquet", index=False)
    json.dump(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), command=sys.argv, status="complete",
                   seconds=time.time() - t0, conditions=[c[0] for c in CONDS], n_pairs={t: G[t]["n"] for t in G},
                   torch=torch.__version__, transformers=transformers.__version__, script_sha256=sha256_file(__file__),
                   imports_moetrace=any(m.startswith("moetrace") for m in sys.modules)), open(out / "run_meta.json", "w"),
              indent=1)
    df["D"] = df.F_A - df.F_B
    df["acc"] = (df.F_A > 0) & (df.F_B < 0)
    print(df.groupby(["task", "condition"])[["F_A", "F_B", "D", "acc", "bos_norm_A", "bos_max_A"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
