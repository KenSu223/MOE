#!/usr/bin/env python
"""Phase 10 X3 (p10-mech): outside-engine replication of the Mixtral-8x7B layer-0 expert-2 (L0E002) patch on SVA.

Independent of the project's engines: this file imports nothing from moetrace/ (no relp_moe_stream / relp_moe_patch /
weights / arch) and is meant to run in the authors'-code environment
/home/ubuntu/ext/TransluceAI_circuits/.venv (transformers 4.57.3, torch 2.9). The model is built from the transformers
module classes (MixtralDecoderLayer, MixtralRotaryEmbedding, MixtralRMSNorm), one decoder layer resident on the GPU at a
time, its tensors read from the checkpoint's safetensors with the safetensors library (the full model does not fit in
24 GB and there is no disk for an offload folder). Forward hooks record and swap.

Pairs: the first N discovery rows of data/relp_sva/mixtral_paper_v1/<task>/discovery.jsonl (BOS kept, as in Phase 7).
A = input_ids (clean prefix), B = reference_ids (patch prefix); F = (W_U[target] - W_U[foil]) . final_norm(h)[last] in fp32
(target = A's answer). Directions: denoise = input B, source A, effect = F(B <- A) - F_B; noise = input A, source B,
effect = F_A - F(A <- B). Every swap is at layer 0 at the changed position t (the last subject token; within_rc: the
embedded subject); later layers run naturally (attention, routing and experts recomputed).

Conditions (one patched row each, per pair and direction; "live" = the input run, "src" = the source run):
  expert_replace (e)  layer-0 MoE output at t rebuilt from zeros in ascending expert order (the HF loop's order) from the live
                      per-slot contributions c = w_e * E_e(x), with expert e's taken from the source (0 if e is not routed
                      there; added if e is routed in the source only). One row per expert routed at t in A or B. This is
                      the semantics of the project's engine (moetrace/relp_moe_patch._recompose), re-implemented here.
  e2_add              MoE output at t + (c_2^src - c_2^live) in fp32, cast to bf16 (the "add the difference" reading)
  moe_layer           layer-0 MoE output at t := the source's
  moe_except_e2       layer-0 MoE output at t := rebuilt with every routed expert's contribution from the source except
                      expert 2, which stays live
  attn_component      residual after layer 0 at t += attn_src(t) - attn_live(t); the layer-0 MoE output is the live one
                      (attention's direct component of the layer-0 A-B difference)
  attn_natural        layer-0 attention output at t := the source's; the layer-0 MoE then runs on the new residual
                      (routing recomputed)
  emb_component       residual after layer 0 at t += emb_src(t) - emb_live(t): the embedding's skip path only (layer-0
                      attention and MoE still see the live embedding)
  emb_input           input embedding at t := the source's (= the source run itself; a sanity check: effect = F_A - F_B)
  resid_layer0        residual after layer 0 at t := the source's (embedding + attention + MoE at t together)

Checks written to run_meta.json: the per-slot contributions recomposed in the HF order reproduce the MoE block output
bitwise; residual decomposition emb + attn + MoE = layer output bitwise; emb_input reproduces F_src.

Outputs (results/relp_p10/l0e002/hf/): rows.parquet (one row per patched row), base.parquet (per pair: F_A, F_B, layer-0
routing at t), decomposition.parquet (per pair: norms and projection shares of the layer-0 A-B difference at t),
routes.npz (top-2 sets of every row, layer and position), run_meta.json.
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
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralDecoderLayer, MixtralRMSNorm, MixtralRotaryEmbedding

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ("/opt/dlami/nvme/hf/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/"
                 "fc7ac94680e38d7348cfa806e51218e6273104b0")
TASKS = ("simple", "nounpp", "rc", "within_rc")
FOCUS = 2  # the expert of interest (L0E002)
MOE_CONDS = ("expert_replace", "e2_add", "moe_layer", "moe_except_e2")
OTHER_CONDS = ("attn_component", "attn_natural", "emb_component", "emb_input", "resid_layer0")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Checkpoint:
    """Reads named tensors from the sharded safetensors checkpoint."""

    def __init__(self, d: Path):
        self.d = Path(d)
        self.map = json.load(open(self.d / "model.safetensors.index.json"))["weight_map"]
        self.handles = {}

    def get(self, name, dev):
        f = self.map[name]
        if f not in self.handles:
            self.handles[f] = safe_open(str(self.d / f), framework="pt", device="cpu")
        return self.handles[f].get_tensor(name).to(dev)

    def layer_state(self, l, dev):
        pre = f"model.layers.{l}."
        return {k[len(pre):]: self.get(k, dev) for k in self.map if k.startswith(pre)}


def build_layer(cfg, ck, l, dev):
    with torch.device("meta"):
        layer = MixtralDecoderLayer(cfg, l)
    layer.load_state_dict(ck.layer_state(l, dev), strict=True, assign=True)
    layer.eval()
    for p in layer.parameters():
        assert p.dtype == torch.bfloat16 and p.device.type == dev.type
    return layer


class MoEHooks:
    """Forward hooks on one layer's MoE block. Records, per token, the HF routing (top-k ids, weights cast to bf16), the
    per-slot contributions c = E_e(x) * w (the exact tensors the HF loop index_adds) and the block output; optionally
    rewrites the output through `rewrite(out [N, H], sel [N, k], C [N, k, H]) -> out`."""

    def __init__(self, layer, E, k):
        self.blk = layer.block_sparse_moe
        self.E, self.k = E, k
        self.raw = {}
        self.rewrite = None
        self.record = True
        self.last = None
        self.handles = [ex.register_forward_hook(self._exp_hook(e)) for e, ex in enumerate(self.blk.experts)]
        self.handles.append(self.blk.register_forward_hook(self._blk_hook))

    def _exp_hook(self, e):
        def f(mod, inp, out):
            self.raw[e] = out
        return f

    def _blk_hook(self, mod, inp, out):
        final, logits = out
        N = logits.shape[0]
        H = final.shape[-1]
        flat = final.reshape(N, H)
        # routing exactly as MixtralSparseMoeBlock.forward
        rw = F.softmax(logits, dim=1, dtype=torch.float)
        rw, sel = torch.topk(rw, self.k, dim=-1)
        rw = rw / rw.sum(dim=-1, keepdim=True)
        rw = rw.to(final.dtype)
        if not (self.record or self.rewrite is not None):
            self.raw = {}
            self.last = dict(sel=sel)
            return None
        mask = F.one_hot(sel, num_classes=self.E).permute(2, 1, 0)
        C = torch.zeros(N, self.k, H, dtype=final.dtype, device=final.device)
        for e, o in self.raw.items():
            idx, top_x = torch.where(mask[e])
            C[top_x, idx] = o * rw[top_x, idx, None]
        self.raw = {}
        if self.record:
            self.last = dict(sel=sel, rw=rw, C=C, out=flat.clone())
        else:
            self.last = dict(sel=sel)
        if self.rewrite is not None:
            new = self.rewrite(flat.clone(), sel, C)
            return (new.view_as(final), logits)
        return None

    def remove(self):
        for h in self.handles:
            h.remove()


class AttnHook:
    def __init__(self, layer):
        self.rewrite = None
        self.last = None
        self.h = layer.self_attn.register_forward_hook(self.f)

    def f(self, mod, inp, out):
        a = out[0]
        self.last = a.detach().clone()
        if self.rewrite is not None:
            return (self.rewrite(a.clone()),) + tuple(out[1:])
        return None

    def remove(self):
        self.h.remove()


class LayerHook:
    def __init__(self, layer):
        self.rewrite = None
        self.h = layer.register_forward_hook(self.f)

    def f(self, mod, inp, out):
        if self.rewrite is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        h = self.rewrite(h.clone())
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def remove(self):
        self.h.remove()


def compose(live_sel, live_C, src_sel, src_C, take, out_like):
    """MoE output at one token: every expert in `take` contributes its SOURCE contribution (0 if not routed in the
    source), every other expert its LIVE contribution (0 if not routed live); summed from zeros in ascending expert id
    with bf16 index_add_ (the HF loop's accumulation)."""
    entries = []
    for s, e in enumerate(live_sel.tolist()):
        if e not in take:
            entries.append((e, live_C[s]))
    for s, e in enumerate(src_sel.tolist()):
        if e in take:
            entries.append((e, src_C[s]))
    entries.sort(key=lambda x: x[0])
    acc = torch.zeros(1, out_like.shape[-1], dtype=out_like.dtype, device=out_like.device)
    z = torch.zeros(1, dtype=torch.long, device=out_like.device)
    for _, v in entries:
        acc.index_add_(0, z, v[None])
    return acc[0]


def causal_mask(T, dtype, dev):
    m = torch.full((T, T), torch.finfo(dtype).min, dtype=dtype, device=dev).triu(1)
    return m[None, None]


def load_task(manifest_dir: Path, task, n_pairs):
    rows = [json.loads(l) for l in open(manifest_dir / task / "discovery.jsonl")]
    if n_pairs > 0:
        rows = rows[:n_pairs]
    T = len(rows[0]["input_ids"])
    for r in rows:
        assert len(r["input_ids"]) == T == len(r["reference_ids"]), "fixed length per task expected"
        diff = [i for i in range(T) if r["input_ids"][i] != r["reference_ids"][i]]
        assert diff == r["changed_positions"] and len(diff) == 1, (r["row_id"], diff)
    return rows, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=DEFAULT_MODEL)
    ap.add_argument("--manifest-dir", default=str(ROOT / "data/relp_sva/mixtral_paper_v1"))
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--n-pairs", type=int, default=40, help="first N discovery rows per task (0 = all)")
    ap.add_argument("--max-layers", type=int, default=0, help="smoke only: stop after this many layers")
    ap.add_argument("--sub-rows", type=int, default=4096)
    ap.add_argument("--out", default=str(ROOT / "results/relp_p10/l0e002/hf"))
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    mdir = Path(args.model_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = MixtralConfig.from_pretrained(str(mdir))
    cfg._attn_implementation = "eager"
    E, k, L, H = cfg.num_local_experts, cfg.num_experts_per_tok, cfg.num_hidden_layers, cfg.hidden_size
    n_layers = args.max_layers or L
    ck = Checkpoint(mdir)
    embed = ck.get("model.embed_tokens.weight", dev)
    W_U = ck.get("lm_head.weight", dev)
    fnorm = MixtralRMSNorm(H, eps=cfg.rms_norm_eps).to(dev, torch.bfloat16)
    fnorm.weight.data.copy_(ck.get("model.norm.weight", dev))
    rope = MixtralRotaryEmbedding(cfg, device=dev)

    tasks = [t for t in args.tasks.split(",") if t]
    md = Path(args.manifest_dir)
    G = {}  # per task: state
    for task in tasks:
        rows, T = load_task(md, task, args.n_pairs)
        n = len(rows)
        ids = torch.tensor([r["input_ids"] for r in rows] + [r["reference_ids"] for r in rows], device=dev)
        G[task] = dict(rows=rows, T=T, n=n, t=rows[0]["changed_positions"][0], base_ids=ids,
                       target=torch.tensor([r["target_id"] for r in rows], device=dev),
                       foil=torch.tensor([r["foil_id"] for r in rows], device=dev))
        assert all(r["changed_positions"][0] == G[task]["t"] for r in rows)

    checks = {}
    # ------------------------------------------------------------------------------------------------------------
    # layer 0: base rows (record), then patched rows (swap through hooks)
    # ------------------------------------------------------------------------------------------------------------
    tl = time.time()
    layer = build_layer(cfg, ck, 0, dev)
    mh, ah, lh = MoEHooks(layer, E, k), AttnHook(layer), LayerHook(layer)
    load_s = time.time() - tl
    with torch.no_grad():
        for task, g in G.items():
            T, n, t = g["T"], g["n"], g["t"]
            pos = torch.arange(T, device=dev)[None]
            emb = F.embedding(g["base_ids"], embed)
            cos, sin = rope(emb, pos)
            mask = causal_mask(T, emb.dtype, dev)
            g["cos_sin"], g["mask"] = (cos, sin), mask
            h1 = layer(emb, position_embeddings=(cos, sin), attention_mask=mask)
            h1 = h1[0] if isinstance(h1, tuple) else h1
            attn = ah.last
            rec = mh.last
            nb = 2 * n
            sel = rec["sel"].view(nb, T, k)
            C = rec["C"].view(nb, T, k, H)
            mo = rec["out"].view(nb, T, H)
            # checks: recomposition and residual decomposition, bitwise
            recomp = torch.stack([compose(sel[i, p], C[i, p], sel[i, p], C[i, p], set(), mo[i, p])
                                  for i in range(nb) for p in range(T)]).view(nb, T, H)
            hmid = emb + attn
            checks[f"{task}_recompose_maxabs"] = float((recomp.float() - mo.float()).abs().max())
            checks[f"{task}_decomp_maxabs"] = float(((hmid + mo).float() - h1.float()).abs().max())
            g["L0"] = dict(emb=emb, attn=attn, sel=sel, C=C, mo=mo, h1=h1)

            # patched rows
            specs = []  # (pair, dir, cond, expert, live_row, src_row)
            for i in range(n):
                for d, (live, src) in enumerate(((n + i, i), (i, n + i))):
                    uni = sorted(set(sel[live, t].tolist()) | set(sel[src, t].tolist()))
                    for e in uni:
                        specs.append((i, d, "expert_replace", e, live, src))
                    specs.append((i, d, "e2_add", FOCUS, live, src))
                    specs.append((i, d, "moe_layer", -1, live, src))
                    specs.append((i, d, "moe_except_e2", -1, live, src))
                    for c in OTHER_CONDS:
                        specs.append((i, d, c, -1, live, src))
            P = len(specs)
            pid = torch.stack([g["base_ids"][s[5] if s[2] == "emb_input" else s[4]] for s in specs])
            pemb = F.embedding(pid, embed)

            def moe_rw(out_flat, sel_live, C_live, specs=specs, T=T, t=t, g=g):
                L0 = g["L0"]
                for r, (i, d, c, e, live, src) in enumerate(specs):
                    if c not in MOE_CONDS:
                        continue
                    tok = r * T + t
                    s_sel, s_C = L0["sel"][src, t], L0["C"][src, t]
                    if c == "expert_replace":
                        v = compose(sel_live[tok], C_live[tok], s_sel, s_C, {e}, out_flat)
                    elif c == "moe_except_e2":
                        uni = set(sel_live[tok].tolist()) | set(s_sel.tolist())
                        v = compose(sel_live[tok], C_live[tok], s_sel, s_C, uni - {FOCUS}, out_flat)
                    elif c == "moe_layer":
                        v = L0["mo"][src, t]
                    else:  # e2_add
                        cl = sel_live[tok] == FOCUS
                        cs = s_sel == FOCUS
                        c_live = C_live[tok][cl].float().sum(0) if cl.any() else torch.zeros(H, device=dev)
                        c_src = s_C[cs].float().sum(0) if cs.any() else torch.zeros(H, device=dev)
                        v = (out_flat[tok].float() + c_src - c_live).to(out_flat.dtype)
                    out_flat[tok] = v
                return out_flat

            def attn_rw(a, specs=specs, t=t, g=g):
                for r, s in enumerate(specs):
                    if s[2] == "attn_natural":
                        a[r, t] = g["L0"]["attn"][s[5], t]
                return a

            def layer_rw(h, specs=specs, t=t, g=g):
                L0 = g["L0"]
                for r, (i, d, c, e, live, src) in enumerate(specs):
                    if c == "attn_component":
                        h[r, t] = (h[r, t].float() + L0["attn"][src, t].float() - L0["attn"][live, t].float()).to(h.dtype)
                    elif c == "emb_component":
                        h[r, t] = (h[r, t].float() + L0["emb"][src, t].float() - L0["emb"][live, t].float()).to(h.dtype)
                    elif c == "resid_layer0":
                        h[r, t] = L0["h1"][src, t]
                return h

            mh.rewrite, ah.rewrite, lh.rewrite = moe_rw, attn_rw, layer_rw
            mh.record = False
            ph1 = layer(pemb, position_embeddings=(cos, sin), attention_mask=mask)
            ph1 = ph1[0] if isinstance(ph1, tuple) else ph1
            psel = mh.last["sel"].view(P, T, k)
            mh.rewrite = ah.rewrite = lh.rewrite = None
            mh.record = True
            g["specs"] = specs
            g["h"] = torch.cat([h1, ph1])          # all rows: base (2n) then patched (P)
            g["routes"] = [torch.cat([sel, psel]).sort(-1)[0].to(torch.int8).cpu()]
    mh.remove(); ah.remove(); lh.remove()
    del layer
    torch.cuda.empty_cache()
    print(f"[x3] layer 0 done ({time.time() - t0:.0f}s); checks {checks}", flush=True)

    # ------------------------------------------------------------------------------------------------------------
    # layers 1..L-1: every row natural
    # ------------------------------------------------------------------------------------------------------------
    for l in range(1, n_layers):
        tl = time.time()
        layer = build_layer(cfg, ck, l, dev)
        load_s += time.time() - tl
        mh = MoEHooks(layer, E, k)
        mh.record = False
        with torch.no_grad():
            for task, g in G.items():
                h = g["h"]
                cos, sin = g["cos_sin"]
                outs, sels = [], []
                for s0 in range(0, h.shape[0], args.sub_rows):
                    o = layer(h[s0:s0 + args.sub_rows], position_embeddings=(cos, sin), attention_mask=g["mask"])
                    outs.append(o[0] if isinstance(o, tuple) else o)
                    sels.append(mh.last["sel"].view(-1, g["T"], k))
                g["h"] = torch.cat(outs)
                g["routes"].append(torch.cat(sels).sort(-1)[0].to(torch.int8).cpu())
        mh.remove()
        del layer
        torch.cuda.empty_cache()
        if l % 4 == 0 or l == n_layers - 1:
            print(f"[x3] layer {l} done ({time.time() - t0:.0f}s, load {load_s:.0f}s)", flush=True)

    # ------------------------------------------------------------------------------------------------------------
    # readout, effects, tables
    # ------------------------------------------------------------------------------------------------------------
    recs, base_recs, dec_recs, route_arrays = [], [], [], {}
    with torch.no_grad():
        for task, g in G.items():
            n, T, t, specs = g["n"], g["T"], g["t"], g["specs"]
            hN = fnorm(g["h"][:, -1])
            tg = torch.cat([g["target"], g["target"]] + [g["target"][[s[0] for s in specs]]])
            fo = torch.cat([g["foil"], g["foil"]] + [g["foil"][[s[0] for s in specs]]])
            Fm = (hN.float() * (W_U[tg].float() - W_U[fo].float())).sum(-1).cpu().numpy()
            FA, FB, FP = Fm[:n], Fm[n:2 * n], Fm[2 * n:]
            R = torch.stack(g["routes"]).numpy()          # [layers, rows, T, k]
            route_arrays[task] = R
            L0 = g["L0"]
            for i, r in enumerate(g["rows"]):
                base_recs.append(dict(task=task, row=i, row_id=r["row_id"], case=r["case"], t=t, T=T, F_A=float(FA[i]),
                                      F_B=float(FB[i]), sel_A=sorted(L0["sel"][i, t].tolist()),
                                      sel_B=sorted(L0["sel"][n + i, t].tolist())))
                # layer-0 A - B difference at t, by component
                dA = {}
                emb_d = (L0["emb"][i, t].float() - L0["emb"][n + i, t].float())
                attn_d = (L0["attn"][i, t].float() - L0["attn"][n + i, t].float())
                moe_d = (L0["mo"][i, t].float() - L0["mo"][n + i, t].float())
                h1_d = (L0["h1"][i, t].float() - L0["h1"][n + i, t].float())
                comps = {"emb": emb_d, "attn": attn_d}
                for e in range(E):
                    ca = L0["C"][i, t][L0["sel"][i, t] == e].float().sum(0) if (L0["sel"][i, t] == e).any() else 0 * emb_d
                    cb = L0["C"][n + i, t][L0["sel"][n + i, t] == e].float().sum(0) if (L0["sel"][n + i, t] == e).any() else 0 * emb_d
                    if (L0["sel"][i, t] == e).any() or (L0["sel"][n + i, t] == e).any():
                        comps[f"E{e}"] = ca - cb
                nh = float(h1_d.norm())
                dA.update(task=task, row=i, h1_diff_norm=nh, moe_diff_norm=float(moe_d.norm()),
                          h1B_norm=float(L0["h1"][n + i, t].float().norm()),
                          h1A_norm=float(L0["h1"][i, t].float().norm()),
                          hmidB_norm=float((L0["emb"][n + i, t].float() + L0["attn"][n + i, t].float()).norm()))
                for name, v in comps.items():
                    dA[f"norm_{name}"] = float(v.norm())
                    dA[f"proj_{name}"] = float((v * h1_d).sum() / max(nh ** 2, 1e-12))
                dec_recs.append(dA)
            for r, (i, d, c, e, live, src) in enumerate(specs):
                Fp = float(FP[r])
                eff = Fp - float(FB[i]) if d == 0 else float(FA[i]) - Fp
                rowR = R[:, 2 * n + r]
                baseR = R[:, live]
                sw = (rowR != baseR).any(-1)            # [layers, T]
                recs.append(dict(task=task, row=i, row_id=g["rows"][i]["row_id"], direction=("denoise", "noise")[d],
                                 condition=c, expert=int(e),
                                 active_A=bool((L0["sel"][i, t] == e).any()) if e >= 0 else False,
                                 active_B=bool((L0["sel"][n + i, t] == e).any()) if e >= 0 else False,
                                 F_A=float(FA[i]), F_B=float(FB[i]), F_patched=Fp, effect=eff,
                                 share=eff / (float(FA[i]) - float(FB[i])),
                                 switch_l0_t=int(sw[0, t]),
                                 switches_later_pos_ge_t=int(sw[1:, t:].sum()),
                                 switches_later_pos_lt_t=int(sw[1:, :t].sum())))
            checks[f"{task}_emb_input_maxabs_vs_src"] = float(max(
                abs(x["F_patched"] - (x["F_A"] if x["direction"] == "denoise" else x["F_B"]))
                for x in recs if x["task"] == task and x["condition"] == "emb_input"))
    df = pd.DataFrame(recs)
    df.to_parquet(out / "rows.parquet", index=False)
    pd.DataFrame(base_recs).to_parquet(out / "base.parquet", index=False)
    pd.DataFrame(dec_recs).to_parquet(out / "decomposition.parquet", index=False)
    np.savez_compressed(out / "routes.npz", **route_arrays)
    meta = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), command=sys.argv,
                status="complete" if n_layers == L else "smoke", seconds=time.time() - t0, load_seconds=load_s,
                layers_run=n_layers, tasks=tasks, n_pairs={t: G[t]["n"] for t in tasks},
                positions={t: G[t]["t"] for t in tasks}, model_dir=str(mdir), dtype="bfloat16",
                attn_implementation="eager", python=sys.version.split()[0], torch=torch.__version__,
                transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                script_sha256=sha256_file(__file__),
                manifest_sha256=sha256_file(md / "manifest.json"),
                imports_moetrace=any(m.startswith("moetrace") for m in sys.modules),
                checks=checks,
                semantics=__doc__.split("Conditions")[1].split("Checks")[0].strip())
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1)
    s = df.groupby(["task", "direction", "condition"]).effect.mean().unstack(0)
    print(s.round(3).to_string(), flush=True)
    print(f"[x3] done in {time.time() - t0:.0f}s; checks {checks}", flush=True)


if __name__ == "__main__":
    main()
