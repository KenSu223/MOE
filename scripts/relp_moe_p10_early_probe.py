#!/usr/bin/env python
"""Phase 10 A6 (p10-mech): what each expert writes at the changed token in layers 0-2 (SVA, discovery pairs).

GPU, independent of the project's engines (imports nothing from moetrace/; runs in the authors'-code environment
/home/ubuntu/ext/TransluceAI_circuits/.venv, transformers 4.57.3). Builds the first layers of a MoE model from the
transformers module classes (Mixtral / Qwen3-MoE / OLMoE decoder layers), one layer on the GPU at a time from the
safetensors, bf16, eager attention, BOS as in the Phase-7 manifests. Forward hooks record the per-slot expert contributions
c_e = w_e * E_e(x) exactly as the HF loop index_adds them (checked: recomposition = block output, bitwise).

Per pair (A = input_ids, B = reference_ids), layer l and the changed position t:
  pair-layer row:   routing class (shared experts between the A and B top-k sets), norms of the A - B difference of the
                    embedding (l = 0), attention output, MoE output and residual after the layer, and the projection
                    shares of the attention / MoE / incoming-residual differences on the residual difference
                    (<Delta x, Delta h_l> / ||Delta h_l||^2; they sum to 1)
  pair-layer-expert rows (experts routed at t in A or B): routed in A / B, routing weights, ||c_A||, ||c_B||, ||Delta c||,
                    share of the layer output (<c, o> / ||o||^2 in A and in B), share of the MoE difference
                    (<Delta c, Delta o> / ||Delta o||^2) and of the residual difference (<Delta c, Delta h_l> / ||Delta h_l||^2)
Outputs: results/relp_p10/early/probe_<model>_{pairs,experts}.parquet, probe_<model>_meta.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
HUB = "/opt/dlami/nvme/hf/hub"
MODELS = {
    "mixtral": f"{HUB}/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0",
    "mixtral22": f"{HUB}/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2",
    "qwen3": f"{HUB}/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9",
    "olmoe": f"{HUB}/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654",
}
TASKS = ("simple", "nounpp", "rc", "within_rc")


def family(model_type):
    if model_type == "mixtral":
        from transformers.models.mixtral import modeling_mixtral as M
        return M.MixtralConfig, M.MixtralDecoderLayer, M.MixtralRotaryEmbedding, "block_sparse_moe", True
    if model_type == "qwen3_moe":
        from transformers.models.qwen3_moe import modeling_qwen3_moe as M
        return M.Qwen3MoeConfig, M.Qwen3MoeDecoderLayer, M.Qwen3MoeRotaryEmbedding, "mlp", None
    if model_type == "olmoe":
        from transformers.models.olmoe import modeling_olmoe as M
        return M.OlmoeConfig, M.OlmoeDecoderLayer, M.OlmoeRotaryEmbedding, "mlp", None
    raise ValueError(model_type)


class Checkpoint:
    def __init__(self, d: Path):
        self.d = Path(d)
        self.map = json.load(open(self.d / "model.safetensors.index.json"))["weight_map"]
        self.handles = {}

    def get(self, name, dev):
        f = self.map[name]
        if f not in self.handles:
            self.handles[f] = safe_open(str(self.d / f), framework="pt", device="cpu")
        return self.handles[f].get_tensor(name).to(dev, torch.bfloat16)

    def layer_state(self, l, dev):
        pre = f"model.layers.{l}."
        return {k[len(pre):]: self.get(k, dev) for k in self.map if k.startswith(pre)}


class MoERec:
    def __init__(self, blk, E, k, norm_topk):
        self.E, self.k, self.norm = E, k, norm_topk
        self.raw, self.last = {}, None
        self.hs = [ex.register_forward_hook(self._eh(e)) for e, ex in enumerate(blk.experts)]
        self.hs.append(blk.register_forward_hook(self._bh))

    def _eh(self, e):
        def f(mod, inp, out):
            self.raw[e] = out
        return f

    def _bh(self, mod, inp, out):
        final, logits = out
        N, H = logits.shape[0], final.shape[-1]
        rw = F.softmax(logits, dim=1, dtype=torch.float)
        rw, sel = torch.topk(rw, self.k, dim=-1)
        if self.norm:
            rw = rw / rw.sum(dim=-1, keepdim=True)
        rw = rw.to(final.dtype)
        mask = F.one_hot(sel, num_classes=self.E).permute(2, 1, 0)
        C = torch.zeros(N, self.k, H, dtype=final.dtype, device=final.device)
        for e, o in self.raw.items():
            idx, top_x = torch.where(mask[e])
            if top_x.numel():
                C[top_x, idx] = o * rw[top_x, idx, None]
        self.raw = {}
        self.last = dict(sel=sel, rw=rw, C=C, out=final.reshape(N, H))
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--n-pairs", type=int, default=0, help="first N discovery rows (0 = all)")
    ap.add_argument("--out", default=str(ROOT / "results/relp_p10/early"))
    args = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    mdir = Path(MODELS[args.model])
    cfgd = json.load(open(mdir / "config.json"))
    Cfg, Layer, Rope, blk_attr, mix_norm = family(cfgd["model_type"])
    cfg = Cfg.from_pretrained(str(mdir))
    cfg._attn_implementation = "eager"
    E = getattr(cfg, "num_local_experts", None) or cfg.num_experts
    k = cfg.num_experts_per_tok
    norm_topk = True if mix_norm else bool(cfg.norm_topk_prob)
    H = cfg.hidden_size
    ck = Checkpoint(mdir)
    embed = ck.get("model.embed_tokens.weight", dev)
    rope = Rope(cfg, device=dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    G = {}
    for task in TASKS:
        rows = [json.loads(l) for l in open(ROOT / f"data/relp_sva/{args.model}_paper_v1/{task}/discovery.jsonl")]
        if args.n_pairs:
            rows = rows[:args.n_pairs]
        n, T = len(rows), len(rows[0]["input_ids"])
        t = rows[0]["changed_positions"][0]
        assert all(len(r["input_ids"]) == T and r["changed_positions"] == [t] for r in rows)
        ids = torch.tensor([r["input_ids"] for r in rows] + [r["reference_ids"] for r in rows], device=dev)
        h = F.embedding(ids, embed)
        cos, sin = rope(h, torch.arange(T, device=dev)[None])
        mask = torch.full((T, T), torch.finfo(h.dtype).min, dtype=h.dtype, device=dev).triu(1)[None, None]
        G[task] = dict(rows=rows, n=n, T=T, t=t, h=h, cs=(cos, sin), mask=mask, emb=h[:, t].float().clone())

    pair_recs, exp_recs, checks = [], [], {}
    for l in range(args.layers):
        with torch.device("meta"):
            layer = Layer(cfg, l)
        layer.load_state_dict(ck.layer_state(l, dev), strict=True, assign=True)
        layer.eval()
        blk = getattr(layer, blk_attr)
        rec = MoERec(blk, E, k, norm_topk)
        att = {}
        ha = layer.self_attn.register_forward_hook(lambda m, i, o: att.__setitem__("a", o[0].detach()))
        with torch.no_grad():
            for task, g in G.items():
                n, T, t = g["n"], g["T"], g["t"]
                hin = g["h"]
                hout = layer(hin, position_embeddings=g["cs"], attention_mask=g["mask"])
                hout = hout[0] if isinstance(hout, tuple) else hout
                a = att["a"]
                r = rec.last
                sel = r["sel"].view(2 * n, T, k)[:, t]
                rw = r["rw"].view(2 * n, T, k)[:, t].float()
                C = r["C"].view(2 * n, T, k, H)[:, t]
                o = r["out"].view(2 * n, T, H)[:, t]
                # check: recomposition in ascending expert order (bf16 index_add_) = block output
                maxd = 0.0
                for i in range(0, 2 * n, max(1, (2 * n) // 7)):
                    order = torch.argsort(sel[i])
                    acc = torch.zeros(1, H, dtype=o.dtype, device=dev)
                    for s in order.tolist():
                        acc.index_add_(0, torch.zeros(1, dtype=torch.long, device=dev), C[i, s][None])
                    maxd = max(maxd, float((acc[0].float() - o[i].float()).abs().max()))
                checks[f"{task}_L{l}_recompose_maxabs"] = maxd
                hin_t, hout_t = hin[:, t].float(), hout[:, t].float()
                at, ot = a[:, t].float(), o.float()
                for i in range(n):
                    A, B = i, n + i
                    dh = hout_t[A] - hout_t[B]
                    dh2 = float((dh * dh).sum()) or 1e-12
                    do = ot[A] - ot[B]
                    do2 = float((do * do).sum()) or 1e-12
                    da = at[A] - at[B]
                    dhin = hin_t[A] - hin_t[B]
                    sA, sB = set(sel[A].tolist()), set(sel[B].tolist())
                    pair_recs.append(dict(model=args.model, task=task, row=i, layer=l, t=t, E=E, k=k,
                                          n_shared=len(sA & sB), n_union=len(sA | sB),
                                          norm_dh=dh.norm().item(), norm_do=do.norm().item(), norm_da=da.norm().item(),
                                          norm_dhin=dhin.norm().item(), norm_hB=hout_t[B].norm().item(),
                                          norm_hA=hout_t[A].norm().item(), norm_oB=ot[B].norm().item(), norm_oA=ot[A].norm().item(),
                                          proj_attn=float((da * dh).sum()) / dh2, proj_moe=float((do * dh).sum()) / dh2,
                                          proj_in=float((dhin * dh).sum()) / dh2))
                    for e in sorted(sA | sB):
                        ia = (sel[A] == e).nonzero()
                        ib = (sel[B] == e).nonzero()
                        cA = C[A, ia[0, 0]].float() if ia.numel() else torch.zeros(H, device=dev)
                        cB = C[B, ib[0, 0]].float() if ib.numel() else torch.zeros(H, device=dev)
                        wA = float(rw[A, ia[0, 0]]) if ia.numel() else 0.0
                        wB = float(rw[B, ib[0, 0]]) if ib.numel() else 0.0
                        dc = cA - cB
                        exp_recs.append(dict(model=args.model, task=task, row=i, layer=l, expert=e, routed_A=bool(ia.numel()),
                                             routed_B=bool(ib.numel()), w_A=wA, w_B=wB, norm_cA=cA.norm().item(),
                                             norm_cB=cB.norm().item(), norm_dc=dc.norm().item(),
                                             share_oA=float((cA * ot[A]).sum()) / max(float((ot[A] ** 2).sum()), 1e-12),
                                             share_oB=float((cB * ot[B]).sum()) / max(float((ot[B] ** 2).sum()), 1e-12),
                                             share_do=float((dc * do).sum()) / do2, share_dh=float((dc * dh).sum()) / dh2))
                g["h"] = hout
        rec_h = rec.hs + [ha]
        for hh in rec_h:
            hh.remove()
        del layer, blk, rec
        torch.cuda.empty_cache()
        print(f"[early-probe] {args.model} layer {l} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(pair_recs).to_parquet(out / f"probe_{args.model}_pairs.parquet", index=False)
    pd.DataFrame(exp_recs).to_parquet(out / f"probe_{args.model}_experts.parquet", index=False)
    h = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    json.dump(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), command=sys.argv, status="complete",
                   seconds=time.time() - t0, model_dir=str(mdir), E=E, k=k, norm_topk=norm_topk, layers=args.layers,
                   pairs={t: G[t]["n"] for t in TASKS}, positions={t: G[t]["t"] for t in TASKS}, torch=torch.__version__,
                   transformers=transformers.__version__, script_sha256=h, checks=checks,
                   imports_moetrace=any(m.startswith("moetrace") for m in sys.modules)),
              open(out / f"probe_{args.model}_meta.json", "w"), indent=1)
    print(f"[early-probe] {args.model} done in {time.time() - t0:.0f}s; max recompose diff "
          f"{max(checks.values()):.3g}", flush=True)


if __name__ == "__main__":
    main()
