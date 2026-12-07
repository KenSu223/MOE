#!/usr/bin/env python
"""Phase 10 X3b (p10-mech): follow-ups on the Mixtral-8x7B layer-0 expert-2 (L0E002) result, outside our engines.

Same machinery as scripts/relp_moe_p10_l0e002_hf.py (imported helpers; transformers 4.57.3 module classes in the authors'-code
env, one decoder layer on the GPU at a time, bf16, eager attention, forward hooks; nothing from moetrace). One checkpoint pass
serves several "batches"; each batch has its own prompts, its own layer-0 configuration and its patched rows.

Per pair row: A = input_ids, B = reference_ids, F = logit(target) - logit(foil) at the last position (fp32 readout);
denoise effect = F(B <- A) - F_B (and noise = F_A - F(A <- B) where requested). Patches at layer 0 at the changed token t:
  expert_replace (e)  rebuild the MoE output with expert e's contribution from the source run (engine semantics, as in X3), for
                      every expert routed at t in A or B
  moe_layer           the whole layer-0 MoE output at t from the source run
Layer-0 configurations (applied to the base rows AND the patched rows of the batch; layers 1-31 natural):
  k = 1, 2, 3, 4      top-k at layer 0 only (renormalised weights, as Mixtral's block does for k = 2)
  force e             at the changed token, the router logits of expert 2 and expert e are exchanged in both sentences, so e
                      takes expert 2's place and weight (expert 2 drops to e's rank); every other position untouched
Modes (comma list in --modes):
  breadth   results/relp_p10/l0e002/nouns/pairs.jsonl (scripts/relp_moe_p10_l0e002_nouns.py: ~300 nouns x 3 verb pairs x 2 cases),
            '<s> The {noun}', default layer 0, denoise
  topk      SVA manifests (first N discovery pairs per task), one batch per k in {1, 2, 3, 4}, denoise
  force     SVA manifests, one batch per forced expert e in {0, 1, 3, 4, 5, 6, 7} plus the natural routing, denoise
  nobos     SVA manifests with <s> removed (add_special_tokens=False reading; t shifts by -1) and, for comparison, with <s>;
            denoise and noise; residual norm and largest |coordinate| per position after layers 0-3 (massive activations)
Outputs: results/relp_p10/l0e002/x3b/{rows,base,norms}.parquet, run_meta.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRMSNorm, MixtralRotaryEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from relp_moe_p10_l0e002_hf import (DEFAULT_MODEL, TASKS, Checkpoint, MoEHooks, build_layer, causal_mask,  # noqa: E402
                                    compose, sha256_file)


def sva_rows(task, n, bos=True):
    rows = [json.loads(l) for l in open(ROOT / f"data/relp_sva/mixtral_paper_v1/{task}/discovery.jsonl")][:n]
    out = []
    for r in rows:
        r = dict(r)
        if not bos:
            assert r["input_ids"][0] == 1 and r["reference_ids"][0] == 1
            r["input_ids"], r["reference_ids"] = r["input_ids"][1:], r["reference_ids"][1:]
            r["changed_positions"] = [p - 1 for p in r["changed_positions"]]
        out.append(r)
    return out


def make_batches(modes, n):
    B = []
    if "breadth" in modes:
        rows = [json.loads(l) for l in open(ROOT / "results/relp_p10/l0e002/nouns/pairs.jsonl")]
        B.append(dict(name="breadth", task="nouns", rows=rows, k=2, force=None, dirs=(0,), norms=False))
    for task in TASKS:
        if "topk" in modes:
            for k in (1, 2, 3, 4):
                B.append(dict(name=f"topk{k}", task=task, rows=sva_rows(task, n), k=k, force=None, dirs=(0,), norms=False))
        if "force" in modes:
            for e in (None, 0, 1, 3, 4, 5, 6, 7):
                B.append(dict(name=f"force{'' if e is None else e}" if e is not None else "force_none", task=task,
                              rows=sva_rows(task, n), k=2, force=e, dirs=(0,), norms=False))
        if "nobos" in modes:
            for bos in (True, False):
                B.append(dict(name="bos" if bos else "nobos", task=task, rows=sva_rows(task, n, bos), k=2, force=None,
                              dirs=(0, 1), norms=True))
    return B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL)
    ap.add_argument("--modes", default="breadth,topk,force,nobos")
    ap.add_argument("--n-pairs", type=int, default=40)
    ap.add_argument("--max-rows", type=int, default=0, help="smoke: first N rows of every batch")
    ap.add_argument("--max-layers", type=int, default=0, help="smoke: stop after this many layers")
    ap.add_argument("--sub-rows", type=int, default=4096)
    ap.add_argument("--out", default=str(ROOT / "results/relp_p10/l0e002/x3b"))
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    mdir = Path(args.model_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = MixtralConfig.from_pretrained(str(mdir))
    cfg._attn_implementation = "eager"
    E, k0, L, H = cfg.num_local_experts, cfg.num_experts_per_tok, cfg.num_hidden_layers, cfg.hidden_size
    n_layers = args.max_layers or L
    ck = Checkpoint(mdir)
    embed = ck.get("model.embed_tokens.weight", dev)
    W_U = ck.get("lm_head.weight", dev)
    fnorm = MixtralRMSNorm(H, eps=cfg.rms_norm_eps).to(dev, torch.bfloat16)
    fnorm.weight.data.copy_(ck.get("model.norm.weight", dev))
    rope = MixtralRotaryEmbedding(cfg, device=dev)
    batches = make_batches(set(args.modes.split(",")), args.n_pairs)
    for b in batches:
        if args.max_rows:
            b["rows"] = b["rows"][:args.max_rows]
        T = len(b["rows"][0]["input_ids"])
        assert all(len(r["input_ids"]) == T == len(r["reference_ids"]) for r in b["rows"])
        b["T"], b["t"] = T, b["rows"][0]["changed_positions"][0]
        assert all(r["changed_positions"] == [b["t"]] for r in b["rows"])

    # ---------------- layer 0 ----------------
    layer = build_layer(cfg, ck, 0, dev)
    blk = layer.block_sparse_moe
    mh = MoEHooks(layer, E, k0)
    checks = {}
    with torch.no_grad():
        for bi, b in enumerate(batches):
            T, t, rows = b["T"], b["t"], b["rows"]
            n = len(rows)
            blk.top_k = b["k"]
            mh.k = b["k"]
            gh = None
            if b["force"] is not None:
                fe = b["force"]

                def ghook(mod, inp, outp, fe=fe, T=T, t=t):
                    o = outp.clone()
                    idx = torch.arange(t, o.shape[0], T, device=o.device)
                    a = o[idx, 2].clone()
                    o[idx, 2] = o[idx, fe]
                    o[idx, fe] = a
                    return o
                gh = blk.gate.register_forward_hook(ghook)
            ids = torch.tensor([r["input_ids"] for r in rows] + [r["reference_ids"] for r in rows], device=dev)
            emb = F.embedding(ids, embed)
            cos, sin = rope(emb, torch.arange(T, device=dev)[None])
            mask = causal_mask(T, emb.dtype, dev)
            b["cs"], b["mask"] = (cos, sin), mask
            mh.record, mh.rewrite = True, None
            h1 = layer(emb, position_embeddings=(cos, sin), attention_mask=mask)
            h1 = h1[0] if isinstance(h1, tuple) else h1
            rec = mh.last
            sel = rec["sel"].view(2 * n, T, b["k"])
            C = rec["C"].view(2 * n, T, b["k"], H)
            mo = rec["out"].view(2 * n, T, H)
            j = list(range(0, 2 * n, max(1, n // 4)))
            checks[f"{b['name']}_{b['task']}_recompose_maxabs"] = float(max(
                (compose(sel[i, t], C[i, t], sel[i, t], C[i, t], set(), mo[i, t]).float() - mo[i, t].float()).abs().max()
                for i in j))
            specs = []
            for i in range(n):
                for d in b["dirs"]:
                    live, src = (n + i, i) if d == 0 else (i, n + i)
                    uni = sorted(set(sel[live, t].tolist()) | set(sel[src, t].tolist()))
                    for e in uni:
                        specs.append((i, d, "expert_replace", e, live, src))
                    specs.append((i, d, "moe_layer", -1, live, src))
            P = len(specs)
            pid = torch.stack([ids[s[4]] for s in specs])
            pemb = F.embedding(pid, embed)

            def moe_rw(out_flat, sel_live, C_live, specs=specs, T=T, t=t, sel=sel, C=C, mo=mo):
                for r, (i, d, c, e, live, src) in enumerate(specs):
                    tok = r * T + t
                    if c == "expert_replace":
                        out_flat[tok] = compose(sel_live[tok], C_live[tok], sel[src, t], C[src, t], {e}, out_flat)
                    else:
                        out_flat[tok] = mo[src, t]
                return out_flat
            mh.record, mh.rewrite = False, moe_rw
            ph1 = layer(pemb, position_embeddings=(cos, sin), attention_mask=mask)
            ph1 = ph1[0] if isinstance(ph1, tuple) else ph1
            psel = mh.last["sel"].view(P, T, b["k"])
            mh.rewrite = None
            if gh is not None:
                gh.remove()
            b["specs"] = specs
            b["sel0"] = sel[:, t].sort(-1)[0].cpu()                 # base layer-0 routing at t [2n, k]
            b["w0"] = rec["rw"].view(2 * n, T, b["k"])[:, t].float().cpu()
            b["sel0_raw"] = sel[:, t].cpu()
            b["h"] = torch.cat([h1, ph1])
            b["psel_ok"] = bool((psel[:, :t] == sel[[s[4] for s in specs]][:, :t]).all()) if t > 0 else True
            if b["norms"]:
                b["normrec"] = [(0, h1[:n].float().norm(dim=-1).cpu(), h1[:n].float().abs().max(-1)[0].cpu())]
        blk.top_k = k0
    mh.remove()
    del layer, blk
    torch.cuda.empty_cache()
    print(f"[x3b] layer 0 done ({time.time() - t0:.0f}s); {len(batches)} batches, "
          f"{sum(b['h'].shape[0] for b in batches)} rows", flush=True)

    # ---------------- layers 1..L-1 ----------------
    for l in range(1, n_layers):
        layer = build_layer(cfg, ck, l, dev)
        with torch.no_grad():
            for b in batches:
                outs = []
                for s0 in range(0, b["h"].shape[0], args.sub_rows):
                    o = layer(b["h"][s0:s0 + args.sub_rows], position_embeddings=b["cs"], attention_mask=b["mask"])
                    outs.append(o[0] if isinstance(o, tuple) else o)
                b["h"] = torch.cat(outs)
                if b["norms"] and l <= 3:
                    n = len(b["rows"])
                    b["normrec"].append((l, b["h"][:n].float().norm(dim=-1).cpu(), b["h"][:n].float().abs().max(-1)[0].cpu()))
        del layer
        torch.cuda.empty_cache()
        if l % 8 == 0 or l == n_layers - 1:
            print(f"[x3b] layer {l} ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- readout ----------------
    recs, base, norms = [], [], []
    with torch.no_grad():
        for b in batches:
            rows, specs, n, t = b["rows"], b["specs"], len(b["rows"]), b["t"]
            tg = torch.tensor([r["target_id"] for r in rows], device=dev)
            fo = torch.tensor([r["foil_id"] for r in rows], device=dev)
            pi = torch.tensor([s[0] for s in specs], device=dev, dtype=torch.long)
            tg2 = torch.cat([tg, tg, tg[pi]])
            fo2 = torch.cat([fo, fo, fo[pi]])
            hN = fnorm(b["h"][:, -1])
            Fm = (hN.float() * (W_U[tg2].float() - W_U[fo2].float())).sum(-1).cpu().numpy()
            FA, FB, FP = Fm[:n], Fm[n:2 * n], Fm[2 * n:]
            for i, r in enumerate(rows):
                sa, sb = b["sel0"][i].tolist(), b["sel0"][n + i].tolist()
                wa = {int(e): float(w) for e, w in zip(b["sel0_raw"][i].tolist(), b["w0"][i].tolist())}
                wb = {int(e): float(w) for e, w in zip(b["sel0_raw"][n + i].tolist(), b["w0"][n + i].tolist())}
                base.append(dict(batch=b["name"], task=b["task"], k=b["k"], force=-1 if b["force"] is None else b["force"],
                                 row=i, row_id=r.get("row_id"), noun=r.get("noun"), verbs=r.get("verbs"), case=r.get("case"),
                                 F_A=float(FA[i]), F_B=float(FB[i]), sel_A=sa, sel_B=sb, shared=len(set(sa) & set(sb)),
                                 w2_A=wa.get(2, 0.0), w2_B=wb.get(2, 0.0),
                                 wf_A=wa.get(b["force"], 0.0) if b["force"] is not None else np.nan,
                                 wf_B=wb.get(b["force"], 0.0) if b["force"] is not None else np.nan))
            for rr, (i, d, c, e, live, src) in enumerate(specs):
                Fp = float(FP[rr])
                eff = Fp - float(FB[i]) if d == 0 else float(FA[i]) - Fp
                recs.append(dict(batch=b["name"], task=b["task"], k=b["k"], force=-1 if b["force"] is None else b["force"],
                                 row=i, direction=("denoise", "noise")[d], condition=c, expert=int(e),
                                 active_A=e in b["sel0"][i].tolist(), active_B=e in b["sel0"][n + i].tolist(),
                                 F_A=float(FA[i]), F_B=float(FB[i]), F_patched=Fp, effect=eff,
                                 share=eff / (float(FA[i]) - float(FB[i])) if FA[i] != FB[i] else np.nan))
            if b["norms"]:
                for (l, nm, mx) in b["normrec"]:
                    for i in range(n):
                        for p in range(b["T"]):
                            norms.append(dict(batch=b["name"], task=b["task"], row=i, layer=l, pos=p, is_t=p == t,
                                              token=b["rows"][i]["input_ids"][p], norm=float(nm[i, p]), maxabs=float(mx[i, p])))
    pd.DataFrame(recs).to_parquet(out / "rows.parquet", index=False)
    pd.DataFrame(base).to_parquet(out / "base.parquet", index=False)
    if norms:
        pd.DataFrame(norms).to_parquet(out / "norms.parquet", index=False)
    json.dump(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), command=sys.argv,
                   status="complete" if n_layers == L else "smoke", seconds=time.time() - t0, layers_run=n_layers,
                   batches=[dict(name=b["name"], task=b["task"], k=b["k"], force=b["force"], rows=len(b["rows"]), T=b["T"],
                                 t=b["t"], patched=len(b["specs"]), prefix_routes_identical=b["psel_ok"]) for b in batches],
                   torch=torch.__version__, transformers=transformers.__version__, script_sha256=sha256_file(__file__),
                   checks=checks, imports_moetrace=any(m.startswith("moetrace") for m in sys.modules),
                   semantics=__doc__), open(out / "run_meta.json", "w"), indent=1)
    df = pd.DataFrame(recs)
    print(df.groupby(["batch", "condition"]).share.mean().round(3).to_string()[:3000], flush=True)
    print(f"[x3b] done in {time.time() - t0:.0f}s; recompose max {max(checks.values()):.3g}", flush=True)


if __name__ == "__main__":
    main()
