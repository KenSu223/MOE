#!/usr/bin/env python3
"""Phase 10 (p10-llamamoe): out-of-process reference for LLaMA-MoE v2 = the checkpoint's own code under transformers 4.42.4.

Run with .venv-llamamoe/bin/python (Python 3.12, torch 2.15.0+cu132 = the torch of .venv-relp, transformers 4.42.4, tokenizers
0.19.1, numpy 1.26.4). No moetrace import. The model is loaded the way its card says:
AutoModelForCausalLM.from_pretrained(dir, trust_remote_code=True, torch_dtype=...) with the config's attention implementation set
to "eager" (the repo's config defaults to flash_attention_2; see load()), moved to the GPU, eval mode, use_cache=False.

The custom modeling_mixtral.py imports megablocks / scattermoe / stk at module level; those serve the moe_type values
'megablocks' / 'scattermoe' only. The released configs use moe_type 'modulelist' (the plain PyTorch expert loop), so stub
modules are registered for these imports (any use raises). transformers' check_imports also lists flash_attn (imported by the
file only when its own is_flash_attn_2_available() is true); its stub has no distribution metadata, so that check stays false
and the eager attention runs. The residual repo's file imports _prepare_4d_causal_attention_mask
from its training package smoe (not on PyPI); the stub re-exports transformers 4.42.4's helper of the same name, of which smoe's
is a copy (for prompts far shorter than sliding_window = 4096 every version returns the plain causal mask).

Input  --inputs X.pt: {"batches": [{"ids": LongTensor [B, T], "target": [B], "foil": [B]}, ...], "dense_q": bool}
Output --out Y.pt: {"meta": {...}, "batches": [{"F": fp32 [B] (= (W_U[target] - W_U[foil]) . final_norm(h)[:, -1] in fp32, the
  engine's metric), "logits_last": [B, V] (the model's own logits, model dtype), "final_residual": [B, H] (input of the final
  norm, last position), "outs": [L x [B, T, H]] (MoE output = routed sum + residual MLP), "topi" / "topw": [L x [N, k]] in the
  engine's representation (routed top-k, weight = renormalised probability cast to the model dtype x scale_factor; the
  residual MLP as expert n_routed with weight 1 in the last slot), "router_logits": [L x [N, n_routed]],
  "q": [L x [B, T, E, I]] if dense_q (expert w2 inputs x weight; residual MLP w2 input)}]}
"""
from __future__ import annotations

import argparse
import importlib.machinery
import sys
import time
import types


def install_stubs():
    import torch
    import transformers.modeling_attn_mask_utils as MU

    def unavailable(*a, **k):
        raise RuntimeError("megablocks / scattermoe / stk are not installed (moe_type 'modulelist' does not use them)")

    class Unavailable(torch.nn.Module):
        def __init__(self, *a, **k):
            unavailable()

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)   # find_spec works; importlib.metadata.version still fails
        m.__dict__.update(attrs)
        sys.modules[name] = m
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, m)
        return m
    mod("scattermoe")
    mod("scattermoe.mlp", GLUMLP=Unavailable)
    mod("stk", ops=types.SimpleNamespace(sdd=unavailable, mul=unavailable, dsd=unavailable))
    mod("megablocks")
    mod("megablocks.grouped_gemm_util", ops=types.SimpleNamespace(gmm=unavailable))
    mod("megablocks.layers")
    mod("megablocks.layers.activation_fn", act_fn=unavailable)
    mod("megablocks.layers.arguments", Arguments=Unavailable)
    mod("megablocks.layers.dmlp_registry", _REGISTRY={})
    mod("megablocks.layers.dmoe", ParallelDroplessMLP=Unavailable)
    mod("megablocks.layers.glu", memory_optimized_grouped_glu=unavailable)
    mod("flash_attn")             # only for transformers' check_imports: the file's is_flash_attn_2_available() stays False
    mod("smoe")
    mod("smoe.utils")
    mod("smoe.utils.modeling_attn_mask_utils", _prepare_4d_causal_attention_mask=MU._prepare_4d_causal_attention_mask)


LOAD_INFO = {}


def load(model_dir, dtype, device):
    import torch
    from transformers import AutoModelForCausalLM
    from transformers import AutoConfig
    install_stubs()
    # The repo's MixtralConfig reports flash_attention_2 when no implementation is set, and an attn_implementation= argument of
    # from_pretrained is lost (its __init__ stores it before PretrainedConfig.__init__ resets the field). Eager is set on the config
    # object instead (flash_attn is not installed here; eager is the definition the engine reproduces).
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    LOAD_INFO["config_default_attn_implementation"] = cfg._attn_implementation
    cfg._attn_implementation = "eager"
    model, info = AutoModelForCausalLM.from_pretrained(model_dir, config=cfg, trust_remote_code=True, torch_dtype=dtype,
                                                       output_loading_info=True)
    LOAD_INFO["loading_info"] = {k: sorted(map(str, v)) for k, v in info.items()}
    return model.to(device).eval()


def run_batch(model, ids, target, foil, dense_q, device):
    import torch
    import torch.nn.functional as F
    cfg = model.config
    layers = model.model.layers
    L = len(layers)
    Er, kr = cfg.num_local_experts, cfg.num_experts_per_tok
    shared = layers[0].mlp_residual is not None
    E = Er + int(shared)
    scale = float(cfg.scale_factor)
    B, T = ids.shape
    N = B * T
    rec = {"outs": [None] * L, "topi": [None] * L, "topw": [None] * L, "router_logits": [None] * L,
           "q": [None] * L if dense_q else None}
    st = {}
    handles = []

    def w2_pre(l, e):
        def hook(mod, args):
            st[(l, e)] = args[0].detach()
        return hook

    def moe_hook(l):
        def hook(mod, args, out):
            fin, logits = out
            scores = F.softmax(logits, dim=1, dtype=torch.float)
            rw, sel = torch.topk(scores, kr, dim=-1)
            rw = rw / rw.sum(dim=-1, keepdim=True)
            mult = rw.to(args[0].dtype) * scale
            st[(l, "routed")] = fin.detach().clone()      # the layer adds the residual MLP to this tensor in place
            rec["router_logits"][l] = logits.detach().cpu()
            ti, tw = sel, mult
            if shared:
                ti = torch.cat([ti, torch.full((N, 1), Er, dtype=ti.dtype, device=ti.device)], 1)
                tw = torch.cat([tw, torch.ones(N, 1, dtype=tw.dtype, device=tw.device)], 1)
            rec["topi"][l], rec["topw"][l] = ti.detach().cpu(), tw.detach().cpu()
            if not shared:
                rec["outs"][l] = fin.detach().cpu()
            if dense_q:
                I = cfg.intermediate_size
                q = torch.zeros(N, E, I, dtype=fin.dtype, device=fin.device)
                em = F.one_hot(sel, num_classes=Er).permute(2, 1, 0)
                for e in range(Er):
                    idx, top_x = torch.where(em[e])
                    if top_x.numel():
                        q[top_x, e] = (st[(l, e)] * mult[top_x, idx, None]).to(fin.dtype)
                st[(l, "q")] = q
                if not shared:
                    rec["q"][l] = q.view(B, T, E, I).cpu()
            return out
        return hook

    def res_hook(l):
        def hook(mod, args, out):
            rec["outs"][l] = (st[(l, "routed")] + out.detach()).cpu()
            if dense_q:
                q = st[(l, "q")]
                q[:, Er] = st[(l, "res")].reshape(N, -1).to(q.dtype)
                rec["q"][l] = q.view(B, T, E, -1).cpu()
            return out
        return hook

    def norm_pre(mod, args):
        st["final_residual"] = args[0][:, -1].detach()

    def norm_hook(mod, args, out):
        st["normed"] = out[:, -1].detach()

    for l, lay in enumerate(layers):
        moe = lay.block_sparse_moe
        if dense_q:
            for e in range(Er):
                handles.append(moe.experts[e].w2.register_forward_pre_hook(w2_pre(l, e)))
        handles.append(moe.register_forward_hook(moe_hook(l)))
        if shared:
            if dense_q:
                handles.append(lay.mlp_residual.w2.register_forward_pre_hook(w2_pre(l, "res")))
            handles.append(lay.mlp_residual.register_forward_hook(res_hook(l)))
    handles.append(model.model.norm.register_forward_pre_hook(norm_pre))
    handles.append(model.model.norm.register_forward_hook(norm_hook))
    try:
        with torch.no_grad():
            out = model(input_ids=ids.to(device), use_cache=False, output_router_logits=False, return_dict=True)
    finally:
        for h in handles:
            h.remove()
    W = model.lm_head.weight
    t = torch.as_tensor(target, device=device)
    f = torch.as_tensor(foil, device=device)
    Fm = (st["normed"].float() * (W[t].float() - W[f].float())).sum(-1)
    rec.update(F=Fm.cpu(), logits_last=out.logits[:, -1].detach().cpu(), final_residual=st["final_residual"].cpu())
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    import torch
    import transformers
    t0 = time.time()
    inp = torch.load(a.inputs, weights_only=True)
    model = load(a.model_dir, getattr(torch, a.dtype), a.device)
    t_load = time.time() - t0
    res = [run_batch(model, b["ids"], b["target"], b["foil"], bool(inp.get("dense_q", False)), a.device) for b in inp["batches"]]
    meta = {"torch": torch.__version__, "transformers": transformers.__version__, "python": sys.version.split()[0],
            "model_class": type(model).__module__ + "." + type(model).__name__,
            "attn_implementation": model.config._attn_implementation, "moe_type": model.config.moe_type,
            "scale_factor": float(model.config.scale_factor), "dtype": a.dtype, "load_seconds": round(t_load, 1),
            "total_seconds": round(time.time() - t0, 1),
            "rotary_cos_dtype": str(model.model.layers[0].self_attn.rotary_emb.cos_cached.dtype),
            "attn_class": type(model.model.layers[0].self_attn).__name__, **LOAD_INFO, "moe_class": type(model.model.layers[0].block_sparse_moe).__name__}
    torch.save({"meta": meta, "batches": res}, a.out)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
