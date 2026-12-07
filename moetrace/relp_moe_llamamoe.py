"""Phase 10 (p10-llamamoe): LLaMA-MoE v2 in the layer-streamed RelP engine, so that every Phase 7-9 tool runs on it unchanged.

Models (docs/lit/llama_moe_candidates.md, section 2.1): llama-moe/LLaMA-MoE-v2-3_8B-2_8-sft (8 routed experts, top-2) and
llama-moe/LLaMA-MoE-v2-3_8B-residual-sft (7 routed experts, top-1, plus an always-on residual MLP). Both are Llama-3-8B-Instruct
whose 14,336 MLP neurons were partitioned into 1,792-wide experts, then SFT-trained. Checkpoint format = Mixtral's
(MixtralForCausalLM, block_sparse_moe.experts.{e}.w1 / w2 / w3, block_sparse_moe.gate) plus mlp_residual.w1 / w2 / w3; the
forward is the repo's own modeling_mixtral.py (auto_map, written for transformers 4.42.4). Read from that code (both repos;
their files differ only in the unused attention-MoE / generation code and in where the 4-D mask helper is imported from):
* MixtralSparseMoeBlock (moe_type 'modulelist'): router logits = gate(x) (bf16) -> softmax in fp32 over all routed experts ->
  top-k -> renormalised -> cast to the activation dtype; expert e's output w2(SiLU(w1 x) * w3 x) is multiplied by
  (w_e * scale_factor) with scale_factor = 4.0 (a power of two: exact in bf16); bf16 index_add_ in ascending expert order.
  In the top-1 model the renormalised weight is identically 1, so the routed output is always 4 * E(x).
* MixtralDecoderLayer: the residual MLP (intermediate_size_residual = 1792) runs on the same post-attention-normed input and
  is added unscaled AFTER the routed sum (hidden_states += mlp_residual(x)).
* Attention: Mistral eager attention (no q / k norm, no bias, GQA 32 / 8, head_dim 128), scores divided by math.sqrt(head_dim)
  (on CUDA a division by a CPU scalar is a multiplication by its fp32 reciprocal, = * head_dim ** -0.5 bit for bit; tested);
  causal mask with finfo.min; sliding_window 4096 is inert for prompts shorter than ~4094 tokens (asserted).
* RoPE: Llama-3 theta 5e5 WITHOUT scaling; the repo's MixtralRotaryEmbedding builds its cos / sin cache once, on the CPU in
  fp32, cast to the default dtype that from_pretrained sets during __init__ (= the model dtype), and indexes it by position.
  The engine builds the same table the same way (rope_tables) instead of transformers 5.22.2's on-GPU computation.
* The model has no sdpa class: the default attention is eager. Native transformers Mixtral (no trust_remote_code) does not know
  scale_factor and drops mlp_residual (unexpected keys), i.e. computes a different model (tests/test_relp_moe_llamamoe.py).

Engine representation (subclasses of the verified engine; relp_moe_stream.py, relp_moe_p8.py, relp_moe_patch.py, weights.py,
arch.py are imported, never edited):
* Experts: E = n_routed + n_shared engine experts; the residual MLP is engine expert n_routed (index 7 in the residual model),
  stacked into the layer's gate_up / down tensors (LlamaMoeStore). k = top_k + n_shared slots: route() returns the routed top-k
  and appends the shared expert in the LAST slot with weight 1 (exact; no gradient). So the shared expert is an always-routed
  unit: it has q, contributions, RelP scores (with the half rule inside it like any expert), and every patch kind treats it as
  an expert routed in both runs.
* Routing weight = scale_factor * renormalised top-k probability (bf16), i.e. the multiplier of the expert output. q = (SiLU(g) *
  u) * w is then the down-projection input times the full multiplier, so q . (W_down^T lambda) is the expert's contribution
  and every tool that rebuilds outputs from q or from w is exact. Consequence for descriptive routing diagnostics: the
  routing-weight L1 of relp_sva_moe_run / relp_sva.route_change is in units of 4 x probability; the probe's tv_w is reported in
  probability units (divided by the scale).
* experts(): the repo's loop with SEPARATE gate / up projections (nn.Linear w1, w3), not the fused gate_up GEMM of the
  transformers-5.22.2 Mixtral path, so that the forward equals the repo's code bit for bit for the same batch.
* RuleRelP router variants: 'weights' (grad_rw, relp_rw): gradient through the routed weights (x scale; the top-1 model's
  renormalised weight has zero gradient by construction); 'weights3': relevance of w * s * u split in three for routed experts
  (the shared expert has no routing weight: its act keeps the RelP split); 'soft': straight-through soft top-k boundary over the
  routed top-(k_routed + r) experts, weights renormalised and scaled; the shared slot keeps weight 1.
  soft_r = r - n_shared, so that k + soft_r = k_routed + r, which is what relp_moe_p8_run's tau (tau_from_logits over the
  probe's routed logits) uses; the soft rule uses r = soft_r + n_shared extra routed experts.
* Module functions of relp_moe_p8 that compute routing or expert outputs outside the engine methods get LLaMA-MoE versions,
  dispatched at run time by install() (as scripts/relp_dense_verify.py does for dense models): _weights_on_set (routed slots,
  renormalised, scaled, shared weight 1), _experts_gate and _expert_out (separate projections), _apply_mix (mode 'renorm':
  the shared expert has no routing weight, so it is excluded from the weight sums and not rescaled; replaced if selected),
  gate_probe (routed experts only for logits / margins / Jaccard / tv_w / tau; SiLU-gate differences over experts routed in both
  runs incl. the shared one). Every other engine owner gets the original function.
* Native reference (verify): the checkpoint's own modeling_mixtral.py classes (MixtralDecoderLayer with eager attention,
  MixtralRMSNorm, MixtralRotaryEmbedding, the 4-D mask helper), exec'd in-process from the snapshot file (only those definitions;
  the file's module-level imports of megablocks / scattermoe / stk serve other moe_types). The layer computes its own RoPE
  from position_ids. q is captured at each expert's w2 input (x the routing multiplier, recomputed from the returned router
  logits with the repo's routing formula, which the forward does not expose) and at mlp_residual.w2; the MoE output = routed
  sum + residual MLP output. The full model under transformers 4.42.4 (.venv-llamamoe, trust_remote_code) is the out-of-process
  reference (scripts/relp_p10_llamamoe_hfref.py).
"""
from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import os
import sys
import types
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from . import relp_moe_p8 as P8
from .arch import spec_from_config
from .relp_moe_p8 import RULES, RuleRelP
from .relp_moe_stream import StreamRelP
from .weights import CheckpointStore, LayerStreamer

CUSTOM_FILE = "modeling_mixtral.py"
_NATIVE_DEFS = ("MixtralRMSNorm", "MixtralRotaryEmbedding", "rotate_half", "apply_rotary_pos_emb", "repeat_kv", "MixtralAttention",
                "MixtralBLockSparseTop2MLP", "MixtralSparseMoeBlock", "MixtralDecoderLayer", "AttentionMaskConverter",
                "_prepare_4d_causal_attention_mask")


def _config(model_dir) -> dict:
    with open(os.path.join(str(model_dir), "config.json")) as f:
        return json.load(f)


def is_llamamoe_config(cj: dict) -> bool:
    """LLaMA-MoE v2: Mixtral architecture name + the repo's custom fields (scale_factor, moe_type)."""
    return (cj.get("architectures") or [None])[0] == "MixtralForCausalLM" and "scale_factor" in cj and "moe_type" in cj


def is_llamamoe_dir(model_dir) -> bool:
    return is_llamamoe_config(_config(model_dir))


def check_config(cj: dict) -> None:
    """Guards: only the configuration this engine reproduces (the released v2 checkpoints)."""
    if not is_llamamoe_config(cj):
        raise ValueError("not a LLaMA-MoE v2 checkpoint")
    bad = {"moe_type": cj.get("moe_type") != "modulelist", "use_attn_moe": bool(cj.get("use_attn_moe")),
           "attn_experts": cj.get("attn_experts") is not None, "add_rescale_bias": bool(cj.get("add_rescale_bias")),
           "num_moe_contract_layers": int(cj.get("num_moe_contract_layers") or 0) != 0,
           "hidden_act": cj.get("hidden_act", "silu") != "silu", "attention_bias": bool(cj.get("attention_bias")),
           "mlp_bias": bool(cj.get("mlp_bias")), "rope_scaling": bool(cj.get("rope_scaling")),
           "pretraining_tp": int(cj.get("pretraining_tp", 1)) != 1, "clip_qkv": cj.get("clip_qkv") is not None,
           "scale_factor": not (float(cj["scale_factor"]) > 0),
           "intermediate_size_residual": cj.get("intermediate_size_residual") not in (None, cj["intermediate_size"]),
           "head_dim": "head_dim" in cj and cj["head_dim"] * cj["num_attention_heads"] != cj["hidden_size"]}
    bad = [k for k, v in bad.items() if v]
    if bad:
        raise ValueError(f"unsupported LLaMA-MoE configuration: {bad}")


def rope_tables(D: int, max_pos: int, base: float, dtype: torch.dtype):
    """cos / sin cache of the repo's MixtralRotaryEmbedding (__init__ + _set_cos_sin_cache): CPU, fp32, cast to the default
    dtype of from_pretrained's __init__ (= the model dtype). Returns CPU tensors [max_pos, D]."""
    inv_freq = 1.0 / (base ** (torch.arange(0, D, 2).float() / D))
    t = torch.arange(max_pos, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class LlamaMoeStore(CheckpointStore):
    """CheckpointStore whose layer buffers hold the routed experts 0..n_routed-1 (Mixtral keys) and, for the residual model, the
    residual MLP (mlp_residual.w1 / w3 / w2) as expert n_routed."""

    def __init__(self, snapshot: str, routed_spec, n_shared: int, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.routed_spec, self.n_shared = routed_spec, n_shared
        super().__init__(snapshot, replace(routed_spec, n_experts=routed_spec.n_experts + n_shared), device, dtype)

    @staticmethod
    def shared_keys(l: int):
        return tuple(f"model.layers.{l}.mlp_residual.{x}.weight" for x in ("w1", "w3", "w2"))

    def _fill_layer_host(self, l: int, buf) -> None:   # = CheckpointStore._fill_layer_host + the residual MLP
        s, sr = self.spec, self.routed_spec
        for e in range(sr.n_experts):
            buf.gate_up[e, : s.inter].copy_(self.cpu_tensor(s.k_gate.format(l=l, e=e)))
            buf.gate_up[e, s.inter:].copy_(self.cpu_tensor(s.k_up.format(l=l, e=e)))
            buf.down[e].copy_(self.cpu_tensor(s.k_down.format(l=l, e=e)))
        if self.n_shared:
            kg, ku, kd = self.shared_keys(l)
            e = sr.n_experts
            buf.gate_up[e, : s.inter].copy_(self.cpu_tensor(kg))
            buf.gate_up[e, s.inter:].copy_(self.cpu_tensor(ku))
            buf.down[e].copy_(self.cpu_tensor(kd))
        buf.small = {
            "ln1": self.cpu_tensor(s.k_ln1.format(l=l)), "ln2": self.cpu_tensor(s.k_ln2.format(l=l)),
            "wq": self.cpu_tensor(s.k_q.format(l=l)), "wk": self.cpu_tensor(s.k_k.format(l=l)),
            "wv": self.cpu_tensor(s.k_v.format(l=l)), "wo": self.cpu_tensor(s.k_o.format(l=l)),
            "router": self.cpu_tensor(s.k_router.format(l=l)), "q_norm": None, "k_norm": None,
        }
        buf.layer = l

    def expert_tensors(self, l: int, e: int):
        if self.n_shared and e == self.routed_spec.n_experts:
            kg, ku, kd = self.shared_keys(l)
            return self.cpu_tensor(kg), self.cpu_tensor(ku), self.cpu_tensor(kd)
        return super().expert_tensors(l, e)


# ----------------------------------------------------------------------------------------------------------------------
# the repo's own classes (native reference)
# ----------------------------------------------------------------------------------------------------------------------
def custom_namespace(model_dir) -> dict:
    """Exec the native-reference definitions of the checkpoint's modeling_mixtral.py (module docstring) in a fresh namespace."""
    from transformers.activations import ACT2FN
    path = Path(model_dir) / CUSTOM_FILE
    src = path.read_text()
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in _NATIVE_DEFS]
    sha = hashlib.sha256(src.encode()).hexdigest()
    name = f"_llamamoe_custom_modeling_{sha[:16]}"                 # a registered module (dataclasses looks its __module__ up)
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    ns = mod.__dict__
    ns.update({"torch": torch, "nn": torch.nn, "F": F, "math": math, "warnings": warnings,
               "Optional": Optional, "Tuple": Tuple, "Union": Union, "List": List, "Dict": Dict, "Any": Any, "Iterable": Iterable,
               "dataclass": dataclass, "ACT2FN": ACT2FN, "logger": logging.getLogger("llamamoe_custom_modeling"),
               "Cache": object, "MegablocksArguments": object})
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)   # noqa: S102 (the checkpoint's own code)
    missing = [x for x in _NATIVE_DEFS if x not in ns and x not in ("AttentionMaskConverter", "_prepare_4d_causal_attention_mask")]
    if missing:
        raise ValueError(f"{path} lacks {missing}")
    if "_prepare_4d_causal_attention_mask" not in ns:   # the residual repo imports it from its training package (smoe), a copy
        from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask as fn   # of transformers' helper
        ns["_prepare_4d_causal_attention_mask"] = fn
        ns["_mask_source"] = "transformers.modeling_attn_mask_utils"
    else:
        ns["_mask_source"] = CUSTOM_FILE
    ns["MISTRAL_ATTENTION_CLASSES"] = {"eager": ns["MixtralAttention"]}
    ns["MISTRAL_ATTENTION_MOE_CLASSES"] = {}
    ns["_sha256"] = sha
    return ns


# ----------------------------------------------------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------------------------------------------------
class LlamaMoeStreamRelP(StreamRelP):
    """StreamRelP for LLaMA-MoE v2 checkpoints (module docstring). attention / rms / act / readout / overrides / passes are the
    verified engine's; construction, RoPE tables, routing, the expert loop and the native reference are LLaMA-MoE's."""
    llamamoe = True
    dense = False

    def __init__(self, model_dir: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        # StreamRelP.__init__ is not called (it rejects the custom configuration). Same attributes, LLaMA-MoE values.
        self.model_dir = os.path.abspath(model_dir)
        self.config_json = cj = _config(self.model_dir)
        check_config(cj)
        sr = spec_from_config(cj)                       # arch.py's Mixtral spec: keys and shapes of the routed experts
        if sr.family != "mixtral" or sr.qk_norm is not None or not sr.norm_topk:
            raise ValueError(f"unexpected spec {sr}")
        self.n_routed, self.k_routed = sr.n_experts, sr.top_k
        self.n_shared = 1 if cj.get("intermediate_size_residual") else 0
        self.scale = float(cj["scale_factor"])
        self.family = "mixtral"                         # attention code path (no q / k norm)
        self.dev, self.dtype = device, dtype
        self.store = LlamaMoeStore(self.model_dir, sr, self.n_shared, device=device, dtype=dtype)
        self.spec = s = self.store.spec
        g = self.store.load_globals()
        self.embed, self.final_norm, self.W_U = g["embed"], g["norm"], g["head"]
        self.L, self.H, self.nH, self.nKV, self.D = s.n_layers, s.hidden, s.n_heads, s.n_kv_heads, s.head_dim
        self.E, self.k, self.I = sr.n_experts + self.n_shared, sr.top_k + self.n_shared, s.inter
        self.eps = s.rms_eps
        self.norm_topk = True
        self.cast_route = True                          # the repo casts the routing weights to the activation dtype
        self.scaling = self.D ** -0.5
        self.moe = True
        self.sliding_window = cj.get("sliding_window")
        self.max_pos = int(cj["max_position_embeddings"])
        cos, sin = rope_tables(self.D, self.max_pos, float(cj.get("rope_theta", 10000.0)), dtype)
        self._cos, self._sin = cos.to(device), sin.to(device)
        self.hfcfg = types.SimpleNamespace(**cj)        # config of the repo's classes (native reference only)
        self.hfcfg._attn_implementation = "eager"
        self.streamer = LayerStreamer(self.store)
        self._native = None
        self.soft_r = (2 if self.k_routed >= 4 else 1) - self.n_shared

    # ---- building blocks ---------------------------------------------------------------------------------------------
    def rope(self, T: int, like: torch.Tensor):
        if T > self.max_pos:
            raise ValueError("sequence longer than the RoPE cache")
        return self._cos[:T][None].to(like.dtype), self._sin[:T][None].to(like.dtype)

    def causal_mask(self, B: int, T: int, dtype) -> torch.Tensor:
        if self.sliding_window is not None and T >= self.sliding_window - 2:
            raise ValueError(f"sequence length {T} reaches the sliding window {self.sliding_window} (not implemented)")
        return super().causal_mask(B, T, dtype)

    def _router_mode(self, relp: bool = True) -> str:
        rule = getattr(self, "rule", None)
        if rule is None or not relp or not torch.is_grad_enabled():
            return "frozen"
        return rule["router"]

    def route(self, xf, w):
        """The repo's routing (softmax in fp32 -> top-k -> renormalise -> activation dtype) x scale_factor, plus the shared
        expert in the last slot with weight 1. Frozen (detached) unless a RuleRelP router variant is active."""
        logits = F.linear(xf, w.router)
        probs = F.softmax(logits, dim=-1, dtype=torch.float)
        topv, topi = torch.topk(probs, self.k_routed, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True)
        weff = topv.to(logits.dtype) * self.scale
        if self._router_mode() == "frozen":
            weff = weff.detach()
        else:
            self._ctx = (logits, probs)
        if self.n_shared:
            N = xf.shape[0]
            topi = torch.cat([topi, torch.full((N, self.n_shared), self.n_routed, dtype=topi.dtype, device=topi.device)], 1)
            weff = torch.cat([weff, torch.ones(N, self.n_shared, dtype=weff.dtype, device=weff.device)], 1)
        return topi, weff

    def experts(self, xf, topi, topw, w, relp, pairs: bool):
        """The repo's expert loop (separate w1 / w3 projections, output * multiplier, bf16 index_add_ in ascending expert
        order; the shared expert has the highest index, so it is added last as in the repo). Returns (out [N, H], q [N, k, I] |
        None, c [N, k, H] | None) as StreamRelP.experts. RuleRelP router variants 'soft' / 'weights3' are handled here."""
        mode = self._router_mode(relp) if topw.requires_grad else "frozen"
        if mode == "soft":
            if pairs:
                raise ValueError("router variants do not record pairs; take q from the 'relp' variant")
            return self._experts_soft(xf, topi, topw, w, relp)
        N, I = xf.shape[0], self.I
        final = torch.zeros_like(xf)
        qp = xf.new_zeros(N, self.k, I) if pairs else None
        cp = xf.new_zeros(N, self.k, self.H) if pairs else None
        if mode == "weights3":
            if pairs:
                raise ValueError("router variants do not record pairs; take q from the 'relp' variant")
            topw = topw.detach() + (topw - topw.detach()) / 3
        with torch.no_grad():
            em = F.one_hot(topi, num_classes=self.E + 1).permute(2, 1, 0)
            hit = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit[:, 0].tolist():
            if e == self.E:
                continue
            pos, tok = torch.where(em[e])
            cur = xf[tok]
            g = F.linear(cur, w.gate_up[e, :I])
            u = F.linear(cur, w.gate_up[e, I:])
            a = self.act(g, u, relp)
            if mode == "weights3" and e < self.n_routed:
                a = a.detach() + (a - a.detach()) * (2.0 / 3.0)
            y = F.linear(a, w.down[e])
            y = y * topw[tok, pos, None]
            yc = y.to(final.dtype)
            final.index_add_(0, tok, yc)
            if pairs:
                qp[tok, pos] = (a * topw[tok, pos, None]).to(self.dtype).detach()
                cp[tok, pos] = yc.detach()
        return final, qp, cp

    def _experts_soft(self, xf, topi, topw, w, relp):
        """RuleRelP 'soft' router variant for LLaMA-MoE (routed experts only; shared slot weight 1)."""
        N, I, kr, Er = xf.shape[0], self.I, self.k_routed, self.n_routed
        r = self.soft_r + self.n_shared
        logits, probs = self._ctx
        with torch.no_grad():
            extra_i = torch.topk(probs.detach().scatter(1, topi[:, :kr], -1.0), r, dim=-1)[1]
            ci = torch.cat([topi[:, :kr], extra_i], 1)
        cv = probs.gather(1, ci)
        lg = logits.float().gather(1, ci)
        theta = 0.5 * (lg[:, :kr].min(1)[0] + lg[:, kr:].max(1)[0])
        s = torch.sigmoid((lg - theta[:, None]) / self._tau)
        ps = cv.float() * s
        wsoft = ps / ps.sum(-1, keepdim=True) * self.scale
        whard = torch.cat([topw[:, :kr].detach().float(), torch.zeros(N, r, device=xf.device)], 1)
        wst = (whard + (wsoft - wsoft.detach())).to(logits.dtype)
        cand = ci
        if self.n_shared:
            cand = torch.cat([ci, topi[:, kr:]], 1)
            wst = torch.cat([wst, topw[:, kr:].detach()], 1)
        final = torch.zeros_like(xf)
        with torch.no_grad():
            em = F.one_hot(cand, num_classes=self.E + 1).permute(2, 1, 0)
            hit = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit[:, 0].tolist():
            if e == self.E:
                continue
            pos, tok = torch.where(em[e])
            cur = xf[tok]
            g = F.linear(cur, w.gate_up[e, :I])
            u = F.linear(cur, w.gate_up[e, I:])
            y = F.linear(self.act(g, u, relp), w.down[e])
            extra = (pos >= kr) & (pos < kr + r)
            if bool(extra.any()):   # not routed: value 0, only the boundary term of the router gets a gradient
                y = torch.where(extra[:, None], y.detach(), y)
            y = y * wst[tok, pos, None]
            final.index_add_(0, tok, y.to(final.dtype))
        return final, None, None

    # ---- native reference: the checkpoint's own code -------------------------------------------------------------------
    def native(self):
        if self._native is None:
            ns = custom_namespace(self.model_dir)
            cfg = self.hfcfg
            old = torch.get_default_dtype()
            torch.set_default_dtype(self.dtype)            # as from_pretrained(torch_dtype=...) during __init__
            try:
                with torch.device("meta"):
                    lay = ns["MixtralDecoderLayer"](cfg, layer_idx=0)
                    norm = ns["MixtralRMSNorm"](self.H, eps=cfg.rms_norm_eps)
                rot = ns["MixtralRotaryEmbedding"](self.H // cfg.num_attention_heads,
                                                   max_position_embeddings=cfg.max_position_embeddings, base=cfg.rope_theta)
            finally:
                torch.set_default_dtype(old)
            lay = lay.to_empty(device=self.dev).eval()
            lay.self_attn.rotary_emb = rot.to(self.dev)    # buffers built on the CPU at construction (not on meta)
            norm = norm.to_empty(device=self.dev).eval()
            norm.load_state_dict({"weight": self.final_norm}, strict=True, assign=True)
            self._native = dict(layer=lay, norm=norm, ns=ns)
        return self._native

    def native_load(self, w):
        lay = self.native()["layer"]
        I = self.I
        sd = {"input_layernorm.weight": w.ln1, "post_attention_layernorm.weight": w.ln2,
              "self_attn.q_proj.weight": w.wq, "self_attn.k_proj.weight": w.wk, "self_attn.v_proj.weight": w.wv,
              "self_attn.o_proj.weight": w.wo, "block_sparse_moe.gate.weight": w.router}
        for e in range(self.n_routed):
            sd.update({f"block_sparse_moe.experts.{e}.w1.weight": w.gate_up[e, :I],
                       f"block_sparse_moe.experts.{e}.w3.weight": w.gate_up[e, I:],
                       f"block_sparse_moe.experts.{e}.w2.weight": w.down[e]})
        if self.n_shared:
            e = self.n_routed
            sd.update({"mlp_residual.w1.weight": w.gate_up[e, :I], "mlp_residual.w3.weight": w.gate_up[e, I:],
                       "mlp_residual.w2.weight": w.down[e]})
        lay.load_state_dict(sd, strict=True, assign=True)
        return lay

    def native_mask(self, h):
        B, T = h.shape[:2]
        if self.sliding_window is not None and T >= self.sliding_window - 2:
            raise ValueError("sequence reaches the sliding window")
        fn = self.native()["ns"]["_prepare_4d_causal_attention_mask"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            return fn(None, (B, T), h, 0, sliding_window=self.hfcfg.sliding_window)

    def native_layer(self, lay, h, cos, sin, mask, capture: dict, out_patch=None):
        """One decoder layer of the repo's code (it computes its own RoPE from position_ids; cos / sin are not used). capture:
        q [B, T, E, I] (expert w2 inputs x routing multiplier; residual MLP w2 input), route (topi, topw) in the engine's
        representation, out (MoE output = routed sum + residual MLP, optionally patched), out_raw (unpatched)."""
        B, T, H = h.shape
        N, I, Er, kr = B * T, self.I, self.n_routed, self.k_routed
        moe = lay.block_sparse_moe
        acts, st = {}, {}
        handles = []

        def w2_pre(e):
            def hook(mod, args):
                acts[e] = args[0].detach()
            return hook

        def moe_hook(mod, args, out):
            fin, logits = out
            # routing as MixtralSparseMoeBlock.forward computes it (not returned by the forward)
            scores = F.softmax(logits, dim=1, dtype=torch.float)
            rw, sel = torch.topk(scores, kr, dim=-1)
            rw = rw / rw.sum(dim=-1, keepdim=True)
            rw = rw.to(args[0].dtype)
            mult = rw * self.scale
            q = torch.zeros(N, self.E, I, dtype=self.dtype, device=self.dev)
            em = F.one_hot(sel, num_classes=Er).permute(2, 1, 0)
            for e in range(Er):
                idx, top_x = torch.where(em[e])
                if top_x.numel():
                    q[top_x, e] = (acts[e] * mult[top_x, idx, None]).to(self.dtype)
            st["q"], st["sel"], st["mult"] = q, sel, mult
            st["routed"] = fin.detach().clone()          # the layer adds the residual MLP to this tensor in place
            if self.n_shared == 0:
                total = st["routed"]
                capture["out_raw"] = total
                if out_patch is not None:
                    mk, val = out_patch
                    fin = torch.where(mk[..., None], val.to(fin), fin)
                capture["out"] = fin.detach().clone()
                return fin, logits
            if out_patch is not None:
                mk, val = out_patch
                fin = torch.where(mk[..., None], val.to(fin), fin)
            return fin, logits

        def res_hook(mod, args, out):
            st["res"] = out.detach()
            st["q"][:, Er] = acts["res"].reshape(N, I).to(self.dtype)
            total = st["routed"] + out.detach()           # = the repo's hidden_states += mlp_residual(x)
            capture["out_raw"] = total
            if out_patch is not None:
                mk, val = out_patch
                capture["out"] = torch.where(mk[..., None], val.to(total), total)
                return torch.where(mk[..., None], torch.zeros_like(out), out)   # the routed part already holds the value
            capture["out"] = total
            return out

        for e in range(Er):
            handles.append(moe.experts[e].w2.register_forward_pre_hook(w2_pre(e)))
        handles.append(moe.register_forward_hook(moe_hook))
        if self.n_shared:
            handles.append(lay.mlp_residual.w2.register_forward_pre_hook(w2_pre("res")))
            handles.append(lay.mlp_residual.register_forward_hook(res_hook))
        try:
            pos = torch.arange(T, device=self.dev)[None]
            outs = lay(h, attention_mask=mask, position_ids=pos)
        finally:
            for hd in handles:
                hd.remove()
        sel, mult = st["sel"], st["mult"]
        if self.n_shared:
            sel = torch.cat([sel, torch.full((N, 1), Er, dtype=sel.dtype, device=sel.device)], 1)
            mult = torch.cat([mult, torch.ones(N, 1, dtype=mult.dtype, device=mult.device)], 1)
        capture["q"] = st["q"].view(B, T, self.E, I)
        capture["route"] = (sel.detach(), mult.detach())
        capture["out"] = capture["out"].view(B, T, H)
        return outs[0]


class LlamaMoeRuleRelP(LlamaMoeStreamRelP, RuleRelP):
    """RuleRelP (switchable backward rules) on LLaMA-MoE. MRO: LlamaMoeRuleRelP -> LlamaMoeStreamRelP -> RuleRelP -> StreamRelP:
    construction / rope / route / experts / native are LLaMA-MoE's (rule-aware), rms / act / attention / set_rule RuleRelP's."""

    def __init__(self, *a, **kw):
        LlamaMoeStreamRelP.__init__(self, *a, **kw)
        self.rule = dict(RULES["relp"])        # = RuleRelP.__init__ (which would call StreamRelP.__init__)
        self._tau = None
        self._ctx = None


def load_engine(model_dir, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, rules: bool = True):
    return (LlamaMoeRuleRelP if rules else LlamaMoeStreamRelP)(str(model_dir), device, dtype)


def identity_extra(m) -> dict:
    """Fields that bind a verification to this engine and to the checkpoint's custom code; {} for other engines."""
    if not getattr(m, "llamamoe", False):
        return {}
    return {"engine": "relp_moe_llamamoe.LlamaMoeStreamRelP (layer streaming; residual MLP = always-routed expert)",
            "native_reference": f"the checkpoint's {CUSTOM_FILE} (MixtralDecoderLayer, eager attention), exec'd in-process",
            "llamamoe_engine_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "custom_modeling_sha256": hashlib.sha256((Path(m.model_dir) / CUSTOM_FILE).read_bytes()).hexdigest(),
            "scale_factor": m.scale, "n_routed": m.n_routed, "k_routed": m.k_routed, "n_shared": m.n_shared}


# ----------------------------------------------------------------------------------------------------------------------
# LLaMA-MoE versions of relp_moe_p8's module functions (dispatched by install())
# ----------------------------------------------------------------------------------------------------------------------
def weights_on_set(m, xf, w, ti):
    """relp_moe_p8._weights_on_set: routing weights of the given set ti [N, k] (routed slots first, shared last) from this
    run's own router: routed probabilities renormalised over the set, cast, x scale; shared weight 1."""
    logits = F.linear(xf, w.router)
    probs = F.softmax(logits, dim=-1, dtype=torch.float)
    kr = m.k_routed
    tv = probs.gather(1, ti[:, :kr])
    tv = tv / tv.sum(dim=-1, keepdim=True)
    tv = tv.to(logits.dtype) * m.scale
    if m.n_shared:
        tv = torch.cat([tv, torch.ones(tv.shape[0], m.n_shared, dtype=tv.dtype, device=tv.device)], 1)
    return tv


def experts_gate(m, xf, topi, topw, w, capture=False, forced=None, want_q=False):
    """relp_moe_p8._experts_gate with the repo's separate w1 / w3 projections (= the engine forward)."""
    N, k, E, I = xf.shape[0], m.k, m.E, m.I
    final = torch.zeros_like(xf)
    cap = [xf.new_zeros(N, k, I) for _ in range(3)] if capture else None
    qp = xf.new_zeros(N, k, I) if want_q else None
    cp = xf.new_zeros(N, k, m.H) if want_q else None
    em = F.one_hot(topi, num_classes=E + 1).permute(2, 1, 0)
    hit = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
    for e in hit[:, 0].tolist():
        if e == E:
            continue
        pos, tok = torch.where(em[e])
        cur = xf[tok]
        g = F.linear(cur, w.gate_up[e, :I])
        u = F.linear(cur, w.gate_up[e, I:])
        if forced is None:
            sv = F.silu(g)
        else:
            sv = forced[1][tok, pos] + (g - forced[0][tok, pos]) * forced[2][tok, pos]
        a = sv * u
        if capture:
            cap[0][tok, pos], cap[1][tok, pos], cap[2][tok, pos] = g, sv, torch.sigmoid(g)
        y = F.linear(a, w.down[e])
        y = y * topw[tok, pos, None]
        yc = y.to(final.dtype)
        final.index_add_(0, tok, yc)
        if want_q:
            qp[tok, pos] = (a * topw[tok, pos, None]).to(m.dtype)
            cp[tok, pos] = yc
    return final, cap, qp, cp


def expert_out(m, w, e, x, wt, dtype):
    """relp_moe_p8._expert_out with separate projections; wt = the engine's routing multiplier (scale included)."""
    g = F.linear(x, w.gate_up[e, : m.I])
    u = F.linear(x, w.gate_up[e, m.I:])
    y = F.linear(m.act(g, u, False), w.down[e])
    return (y * wt[:, None]).to(dtype)


def apply_mix(m, o, rec, xf, w, ov, _orig=None):
    """relp_moe_p8._apply_mix; mode 'renorm' with the shared expert outside the routing-weight sums (module docstring)."""
    if ov.mode != "renorm":
        return _orig(m, o, rec, xf, w, ov)
    B, T, H = o.shape
    E, kr = m.E, m.k_routed
    rows = torch.where(ov.rows)[0]
    if rows.numel() == 0:
        return o
    sites = ov.S.any(-1)
    if not bool(sites.any()):
        return o
    pi, ti = torch.nonzero(sites, as_tuple=True)
    ri = rows[pi]
    lf = ri * T + ti
    sf = ov.src_rows[pi] * T + ti
    C = ov.S[pi, ti]
    l_ti, l_tw, l_c = rec.topi[lf], rec.topw[lf], rec.c[lf]
    s_ti, s_tw, s_c = ov.src.topi[sf], ov.src.topw[sf], ov.src.c[sf]
    inC_l, inC_s = C.gather(1, l_ti), C.gather(1, s_ti)
    dt = o.dtype
    routed = torch.zeros_like(inC_l)
    routed[:, :kr] = True
    f32 = lambda x: x.float()                                   # noqa: E731
    kept = torch.where(~inC_l & routed, f32(l_tw), torch.zeros_like(f32(l_tw))).sum(1) + \
        torch.where(inC_s & routed, f32(s_tw), torch.zeros_like(f32(s_tw))).sum(1)
    tot = torch.where(routed, f32(l_tw), torch.zeros_like(f32(l_tw))).sum(1)
    scale = torch.where(kept > 0, tot / kept.clamp_min(1e-30), torch.zeros_like(kept))
    slot_scale = torch.where(torch.cat([routed, routed], 1), scale[:, None], torch.ones_like(scale)[:, None])
    exp = torch.cat([l_ti, s_ti], 1)
    valid = torch.cat([~inC_l, inC_s], 1)
    contrib = (torch.cat([l_c, s_c], 1).float() * slot_scale[..., None]).to(dt)
    order = torch.argsort(torch.where(valid, exp, torch.full_like(exp, E + 1)), dim=1, stable=True)
    contrib = torch.gather(contrib, 1, order[..., None].expand(-1, -1, H))
    vs = torch.gather(valid, 1, order)
    acc = torch.zeros(contrib.shape[0], H, dtype=dt, device=o.device)
    for s in range(contrib.shape[1]):
        acc = acc + torch.where(vs[:, s, None], contrib[:, s], torch.zeros_like(contrib[:, s]))
    o = o.clone()
    o[ri, ti] = acc
    return o


def gate_probe(m, A: torch.Tensor, Bb: torch.Tensor, first_changed: int) -> dict:
    """relp_moe_p8.gate_probe for LLaMA-MoE (same keys): routing quantities over the ROUTED experts (logits [2, n, L, T,
    n_routed]; top-k_routed sets for jaccard / margins; tv_w of the routed weights in probability units; tau over the routed
    top-(k_routed + r)); SiLU-gate differences over experts routed in both runs (incl. the shared one); 'topi' = all k slots."""
    n, T = A.shape
    dev, H, k, kr, Er = m.dev, m.H, m.k, m.k_routed, m.n_routed
    r_extra = m.soft_r + m.n_shared
    names = ("jaccard", "tv_w", "margin_A", "margin_B", "dlogit_rms", "dsig_mean", "dsig_frac", "lognorm1", "lognorm2",
             "attn_tv", "resid_rel")
    res = {x: np.zeros((n, m.L, T), dtype=np.float32) for x in names}
    logits_all = np.zeros((2, n, m.L, T, Er), dtype=np.float16)
    topi_all = np.zeros((2, n, m.L, T, k), dtype=np.int16)
    tau = np.zeros(m.L, dtype=np.float64)
    with torch.no_grad():
        h = F.embedding(torch.cat([A, Bb]).to(dev), m.embed)
        cos, sin = m.rope(T, h)
        mask = m.causal_mask(2 * n, T, h.dtype)
        for l, w in m.stream():
            r1 = P8._rsq(m, h)
            a, p = P8._attention_p(m, m.rms(h, w.ln1), w, cos, sin, mask)
            hmid = h + a
            r2 = P8._rsq(m, hmid)
            xf = m.rms(hmid, w.ln2).view(-1, H)
            logits = F.linear(xf, w.router)
            topi, topw = m.route(xf, w)
            o, cap, _, _ = experts_gate(m, xf, topi, topw, w, capture=True)
            h = hmid + o.view(2 * n, T, H)
            lg = logits.float().view(2 * n, T, Er)
            ti = topi.view(2 * n, T, k)
            tr = ti[..., :kr]
            tw = topw.float().view(2 * n, T, k)[..., :kr] / m.scale
            sig = cap[2].view(2 * n, T, k, -1)
            wa = torch.zeros(n, T, Er, device=dev).scatter_(2, tr[:n], tw[:n])
            wb = torch.zeros(n, T, Er, device=dev).scatter_(2, tr[n:], tw[n:])
            ina = torch.zeros(n, T, Er, dtype=torch.bool, device=dev).scatter_(2, tr[:n], True)
            inb = torch.zeros(n, T, Er, dtype=torch.bool, device=dev).scatter_(2, tr[n:], True)
            inter = (ina & inb).sum(-1).float()
            res["jaccard"][:, l] = (inter / (ina | inb).sum(-1).float()).cpu().numpy()
            res["tv_w"][:, l] = (0.5 * (wa - wb).abs().sum(-1)).cpu().numpy()
            srt = lg.sort(-1, descending=True)[0]
            mg = srt[..., kr - 1] - srt[..., kr]
            res["margin_A"][:, l], res["margin_B"][:, l] = mg[:n].cpu().numpy(), mg[n:].cpu().numpy()
            dl = lg[:n] - lg[n:]
            res["dlogit_rms"][:, l] = dl.pow(2).mean(-1).sqrt().cpu().numpy()
            cand = lg[:n].topk(kr + r_extra, dim=-1)[1]
            dc = dl.gather(2, cand)[:, first_changed:]
            tau[l] = float(dc.double().pow(2).mean().sqrt())
            match = ti[:n][..., :, None] == ti[n:][..., None, :]
            both = match.any(-1)
            slot_b = match.float().argmax(-1)
            sig_b = torch.gather(sig[n:], 2, slot_b[..., None].expand(-1, -1, -1, sig.shape[-1]))
            ds = (sig[:n].float() - sig_b.float()).abs()
            cnt = both.sum(-1).float()
            res["dsig_mean"][:, l] = ((ds.mean(-1) * both).sum(-1) / cnt).cpu().numpy()
            res["dsig_frac"][:, l] = (((ds > 0.1).float().mean(-1) * both).sum(-1) / cnt).cpu().numpy()
            res["lognorm1"][:, l] = torch.log(r1[n:] / r1[:n]).squeeze(-1).cpu().numpy()
            res["lognorm2"][:, l] = torch.log(r2[n:] / r2[:n]).squeeze(-1).cpu().numpy()
            res["attn_tv"][:, l] = (0.5 * (p[:n].float() - p[n:].float()).abs().sum(-1)).mean(1).cpu().numpy()
            hf = h.float()
            res["resid_rel"][:, l] = ((hf[:n] - hf[n:]).norm(dim=-1) / hf[n:].norm(dim=-1)).cpu().numpy()
            logits_all[0, :, l], logits_all[1, :, l] = lg[:n].half().cpu().numpy(), lg[n:].half().cpu().numpy()
            topi_all[0, :, l], topi_all[1, :, l] = ti[:n].cpu().numpy(), ti[n:].cpu().numpy()
            del w, cap, o, a, p
    res.update(logits=logits_all, topi=topi_all, tau=tau)
    return res


_INSTALLED = {}


def _dispatch(orig, fn, name):
    def f(m, *a, **kw):
        if getattr(m, "llamamoe", False):
            return fn(m, *a, **kw) if name != "_apply_mix" else fn(m, *a, _orig=orig, **kw)
        return orig(m, *a, **kw)
    f.__name__ = getattr(orig, "__name__", name)
    f._llamamoe_orig = orig
    return f


def install_p8_dispatch() -> None:
    """Make relp_moe_p8's module functions dispatch LLaMA-MoE engines to the versions above (idempotent)."""
    for name, fn in (("_weights_on_set", weights_on_set), ("_experts_gate", experts_gate), ("_expert_out", expert_out),
                     ("_apply_mix", apply_mix), ("gate_probe", gate_probe)):
        cur = getattr(P8, name)
        if getattr(cur, "_llamamoe_orig", None) is not None:
            continue
        setattr(P8, name, _dispatch(cur, fn, name))
    _INSTALLED["p8"] = True
