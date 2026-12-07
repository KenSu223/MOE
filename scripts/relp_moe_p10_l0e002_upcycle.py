#!/usr/bin/env python
"""Phase 10 X3b part 4 (p10-mech, CPU): Mixtral-8x7B's eight layer-0 experts vs Mistral-7B's layer-0 MLP.

1. Weights, neuron by neuron (as Phase 6 did at layer 20, scripts/ext14ci_upcycle.py, re-implemented here without moetrace):
   cosine of expert e's neuron i with Mistral neuron i (gate row w1 vs gate_proj, up row w3 vs up_proj, down column w2 vs
   down_proj); best match of every expert neuron among all Mistral neurons on the concatenated, separately normalised
   [gate | up | down] vectors; identity rate (best match = same index), mutual best matches, matched cosine; a shuffled control.
2. What they write at the changed token of the SVA pairs (Mixtral manifests; both models share the tokenizer; <s> kept): one
   layer-0 forward of each model in fp32 on the CPU (transformers MistralDecoderLayer / MixtralDecoderLayer, weights from the
   safetensors). For Mixtral, every expert's output E_e(x) at t is computed whether routed or not (unweighted) and the routed,
   weighted contributions c_e as the block does; for Mistral, the MLP0 output. Per pair: norms of the singular-plural (A - B)
   differences relative to the residual after layer 0, and cosines between Mixtral's differences (E2 weighted, each E_e
   unweighted, the embedding) and Mistral's MLP0 difference.
Outputs: results/relp_p10/l0e002/upcycle/{weights.parquet, writes.parquet, summary.json}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
HUB = "/opt/dlami/nvme/hf/hub"
MIX = f"{HUB}/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0"
MIS = next(Path(f"{HUB}/models--mistralai--Mistral-7B-v0.1/snapshots").iterdir())
OUT = ROOT / "results/relp_p10/l0e002/upcycle"
TASKS = ("simple", "nounpp", "rc", "within_rc")


class CK:
    def __init__(self, d):
        self.d = Path(d)
        self.map = json.load(open(self.d / "model.safetensors.index.json"))["weight_map"]
        self.h = {}

    def get(self, name):
        f = self.map[name]
        if f not in self.h:
            self.h[f] = safe_open(str(self.d / f), framework="pt", device="cpu")
        return self.h[f].get_tensor(name).float()

    def layer(self, l):
        pre = f"model.layers.{l}."
        return {k[len(pre):]: self.get(k) for k in self.map if k.startswith(pre)}


def rowcos(A, B):
    return ((A * B).sum(1) / (A.norm(dim=1) * B.norm(dim=1)).clamp_min(1e-12)).numpy()


def nvec(g, u, d):
    return torch.cat([F.normalize(g, dim=1), F.normalize(u, dim=1), F.normalize(d.t(), dim=1)], 1) / np.sqrt(3.0)


def best(X, Y, chunk=2048):
    idx, c1 = np.empty(X.shape[0], np.int64), np.empty(X.shape[0], np.float32)
    for s in range(0, X.shape[0], chunk):
        v, i = (X[s:s + chunk] @ Y.t()).max(1)
        idx[s:s + chunk], c1[s:s + chunk] = i.numpy(), v.numpy()
    return idx, c1


def main():
    t0 = time.time()
    torch.set_num_threads(12)
    OUT.mkdir(parents=True, exist_ok=True)
    mix, mis = CK(MIX), CK(MIS)
    Lm, Ld = mix.layer(0), mis.layer(0)
    g0, u0, d0 = Ld["mlp.gate_proj.weight"], Ld["mlp.up_proj.weight"], Ld["mlp.down_proj.weight"]
    Y = nvec(g0, u0, d0)
    wrec = []
    for e in range(8):
        g, u, d = (Lm[f"block_sparse_moe.experts.{e}.{w}.weight"] for w in ("w1", "w3", "w2"))
        cg, cu, cd = rowcos(g, g0), rowcos(u, u0), rowcos(d.t(), d0.t())
        X = nvec(g, u, d)
        idx, c1 = best(X, Y)
        ridx, _ = best(Y, X)
        mutual = ridx[idx] == np.arange(len(idx))
        rng = np.random.default_rng(e)
        Xs = nvec(g, u[rng.permutation(len(idx))], d[:, rng.permutation(len(idx))])
        _, cs = best(Xs[:4096], Y)
        wrec.append(dict(expert=e, gate_median=float(np.median(cg)), up_median=float(np.median(cu)),
                         down_median=float(np.median(cd)), frac_gate_gt05=float((cg > 0.5).mean()),
                         identity_rate=float((idx == np.arange(len(idx))).mean()), mutual_rate=float(mutual.mean()),
                         match_cos_median=float(np.median(c1)), shuffled_match_cos_median=float(np.median(cs)),
                         w_rel_diff=float(torch.cat([(g - g0).flatten(), (u - u0).flatten(), (d - d0).flatten()]).norm() /
                                          torch.cat([g0.flatten(), u0.flatten(), d0.flatten()]).norm())))
        print(f"[upcycle] E{e}: identity {wrec[-1]['identity_rate']:.3f}, match cos {wrec[-1]['match_cos_median']:.3f} "
              f"(shuffled {wrec[-1]['shuffled_match_cos_median']:.3f}) ({time.time() - t0:.0f}s)", flush=True)
    W = pd.DataFrame(wrec)
    W.to_parquet(OUT / "weights.parquet", index=False)

    # ---- what the layer-0 FFNs write at the changed token ----
    from transformers import MistralConfig, MixtralConfig
    from transformers.models.mistral.modeling_mistral import MistralDecoderLayer, MistralRotaryEmbedding
    from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer, MixtralRotaryEmbedding
    cm = MixtralConfig.from_pretrained(MIX)
    cd_ = MistralConfig.from_pretrained(str(MIS))
    for c in (cm, cd_):
        c._attn_implementation = "eager"
    with torch.device("meta"):
        lm, ld = MixtralDecoderLayer(cm, 0), MistralDecoderLayer(cd_, 0)
    lm.load_state_dict(Lm, assign=True)
    ld.load_state_dict(Ld, assign=True)
    lm.eval(), ld.eval()
    Em, Ed = mix.get("model.embed_tokens.weight"), mis.get("model.embed_tokens.weight")
    rm, rd = MixtralRotaryEmbedding(cm), MistralRotaryEmbedding(cd_)
    rec = []
    cap = {}
    hooks = [lm.self_attn.register_forward_hook(lambda m, i, o: cap.__setitem__("am", o[0])),
             lm.block_sparse_moe.register_forward_pre_hook(lambda m, i: cap.__setitem__("xm", i[0])),
             lm.block_sparse_moe.register_forward_hook(lambda m, i, o: cap.__setitem__("om", o)),
             ld.self_attn.register_forward_hook(lambda m, i, o: cap.__setitem__("ad", o[0])),
             ld.mlp.register_forward_pre_hook(lambda m, i: cap.__setitem__("xd", i[0])),
             ld.mlp.register_forward_hook(lambda m, i, o: cap.__setitem__("od", o))]
    with torch.no_grad():
        for task in TASKS:
            rows = [json.loads(l) for l in open(ROOT / f"data/relp_sva/mixtral_paper_v1/{task}/discovery.jsonl")][:80]
            T, t, n = len(rows[0]["input_ids"]), rows[0]["changed_positions"][0], len(rows)
            ids = torch.tensor([r["input_ids"] for r in rows] + [r["reference_ids"] for r in rows])
            pos = torch.arange(T)[None]
            mask = torch.full((T, T), torch.finfo(torch.float32).min).triu(1)[None, None]
            out = {}
            for tag, layer, E_, rope in (("m", lm, Em, rm), ("d", ld, Ed, rd)):
                h = F.embedding(ids, E_)
                cs = rope(h, pos)
                h1 = layer(h, position_embeddings=cs, attention_mask=mask)
                h1 = h1[0] if isinstance(h1, tuple) else h1
                out[tag] = dict(emb=h[:, t], h1=h1[:, t], attn=cap["a" + tag][:, t], x=cap["x" + tag].reshape(2 * n, T, -1)[:, t],
                                o=(cap["o" + tag][0] if tag == "m" else cap["o" + tag]).reshape(2 * n, T, -1)[:, t])
            # Mixtral: every expert's unweighted output at t, and the routing
            x = out["m"]["x"]
            logits = lm.block_sparse_moe.gate(x)
            rw = torch.softmax(logits, -1)
            top = torch.topk(rw, 2, -1)
            wts = top.values / top.values.sum(-1, keepdim=True)
            Eo = torch.stack([lm.block_sparse_moe.experts[e](x) for e in range(8)], 1)   # [2n, 8, H]
            c2 = torch.zeros(2 * n, x.shape[-1])
            for i in range(2 * n):
                for s in range(2):
                    if int(top.indices[i, s]) == 2:
                        c2[i] = Eo[i, 2] * wts[i, s]
            dmis = out["d"]["o"][:n] - out["d"]["o"][n:]
            for i in range(n):
                A, B = i, n + i
                r = dict(task=task, row=i, h1B_mix=float(out["m"]["h1"][B].norm()), h1B_mis=float(out["d"]["h1"][B].norm()),
                         d_emb=float((out["m"]["emb"][A] - out["m"]["emb"][B]).norm()),
                         d_attn_mix=float((out["m"]["attn"][A] - out["m"]["attn"][B]).norm()),
                         d_attn_mis=float((out["d"]["attn"][A] - out["d"]["attn"][B]).norm()),
                         d_moe=float((out["m"]["o"][A] - out["m"]["o"][B]).norm()), d_c2=float((c2[A] - c2[B]).norm()),
                         d_mlp0_mis=float(dmis[i].norm()), w2_A=float(rw[A, 2]), w2_B=float(rw[B, 2]),
                         cos_c2_mis=float(F.cosine_similarity(c2[A] - c2[B], dmis[i], 0)),
                         cos_moe_mis=float(F.cosine_similarity(out["m"]["o"][A] - out["m"]["o"][B], dmis[i], 0)),
                         cos_emb_mis=float(F.cosine_similarity(out["m"]["emb"][A] - out["m"]["emb"][B], dmis[i], 0)),
                         cos_c2_emb=float(F.cosine_similarity(c2[A] - c2[B], out["m"]["emb"][A] - out["m"]["emb"][B], 0)))
                for e in range(8):
                    de = Eo[A, e] - Eo[B, e]
                    r[f"dE{e}"] = float(de.norm())
                    r[f"E{e}_out"] = float(Eo[B, e].norm())
                    r[f"cosE{e}_mis"] = float(F.cosine_similarity(de, dmis[i], 0))
                    r[f"cosE{e}_E2"] = float(F.cosine_similarity(de, Eo[A, 2] - Eo[B, 2], 0))
                rec.append(r)
            print(f"[upcycle] writes {task} ({time.time() - t0:.0f}s)", flush=True)
    for h in hooks:
        h.remove()
    Wr = pd.DataFrame(rec)
    Wr.to_parquet(OUT / "writes.parquet", index=False)
    summ = dict(weights=W.to_dict(orient="records"),
                writes=Wr.drop(columns=["row"]).groupby("task").mean().round(4).to_dict(orient="index"),
                seconds=time.time() - t0, mistral_dir=str(MIS))
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1)
    print(W.round(3).to_string())
    print(Wr.drop(columns=["row"]).groupby("task").mean().round(3).T.to_string())


if __name__ == "__main__":
    main()
