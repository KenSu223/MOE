"""Phase 9, step 4d (p9-dense): the layer-streamed RelP engine for DENSE checkpoints, so that every Phase-7 / Phase-8 tool
(moetrace/relp_moe_stream.py, relp_moe_patch.py, relp_moe_p8.py, scripts/relp_sva_moe_run.py) runs unchanged on
Qwen3-4B-Base (Qwen3ForCausalLM) and Mistral-7B-v0.1 (MistralForCausalLM). The engine files are imported, never edited.

Representation: the dense MLP is an MoE layer with ONE expert (E = 1, k = 1) that every token routes to with weight 1.
* Weights: moetrace.weights already loads a dense MLP as expert 0 (gate_up [1, 2I, H], down [1, H, I], router None,
  arch.py families 'qwen3' / 'mistral'). stream() adds a zero router [1, H]: its softmax over one expert is exactly 1, so
  StreamRelP.route, relp_moe_p8's routing helpers (_route_logits, _weights_on_set) and every routing record work
  unchanged and constant (top-k set {0}, weight 1; no routing gradient: d softmax / d logit = p (1 - p) = 0).
* Neuron basis: q = (SiLU(W_gate x) * (W_up x)) * w with w = 1 (exact) = the input of the down projection, the dense
  node of the RelP paper and of relp_sva.native_capture; expert 0 at (layer, position) = the whole MLP output there.
* Forward numerics: experts() computes the MLP as transformers' Qwen3MLP / MistralMLP do (two separate projections,
  not the fused gate_up GEMM of the MoE engine), so that the functional forward equals the native HF decoder layer bit
  for bit for the same batch (the verify gate's tolerance needs that in bf16).
* Attention: Qwen3 dense attention = Qwen3-MoE attention (per-head q / k RMSNorm), Mistral attention = Mixtral attention.
  The engine code paths select the q / k norm by `family` (StreamRelP.attention, RuleRelP.attention,
  relp_moe_patch._attention_p), so `family` holds the ATTENTION family ('qwen3_moe' / 'mixtral') and `dense_family`
  holds arch.py's family ('qwen3' / 'mistral'). `dense` = True, `moe` = False.
* RelP rules (the RelP paper's dense rules, = ext14_circuit_relp.FModel for Mistral-7B): RMSNorm denominators detached,
  attention pattern detached, SiLU sigmoid gate detached, half rule on SiLU(g) * u. They are inherited unchanged from
  StreamRelP / RuleRelP (rms, act, attention); the frozen router has nothing to freeze.
* RuleRelP router variants: a dense model has no router, so every router variant equals its frozen-router counterpart
  (relp_rw = relp_rw3 = relp_soft* = relp, grad_rw = grad); experts() ignores the router mode.
* Native reference (verify): transformers' Qwen3DecoderLayer / MistralDecoderLayer with eager attention; q captured at
  the down projection's input, the MLP output by a forward hook; the native "routing" record is the constant one.
  Mistral's native mask is HF's sliding-window causal mask (= the causal mask while T <= sliding_window, asserted).

Construction:  m = load_engine(model_dir, device, dtype, rules=True)  -> DenseRuleRelP for dense configs, RuleRelP for
MoE configs (rules=False: DenseStreamRelP / StreamRelP).

Dense-specific replacement: relp_moe_p8.gate_probe needs E >= k + 1 experts (routing margins); gate_probe() below
returns the same keys for a dense model (constant routing fields; SiLU-gate / norm / attention / residual differences as
the original computes them) and dispatches to the original for MoE engines.
Meaningless (but harmless) for dense models: the routing outputs of the patch tools (route changes always 0, freeze
variants R / Rset = natural, routing-weight L1 = 0), router variants (above), expert units = position units.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .arch import spec_from_config
from .relp_moe_p8 import RULES, RuleRelP
from .relp_moe_p8 import gate_probe as _moe_gate_probe
from .relp_moe_stream import StreamRelP
from .weights import CheckpointStore, LayerStreamer

# HF architecture -> (arch.py dense family, attention family of the engine code paths)
DENSE_ARCH = {"Qwen3ForCausalLM": ("qwen3", "qwen3_moe"), "MistralForCausalLM": ("mistral", "mixtral")}
DENSE_MODEL_TYPES = ("qwen3", "mistral")


def is_dense_dir(model_dir) -> bool:
    with open(os.path.join(str(model_dir), "config.json")) as f:
        return json.load(f)["architectures"][0] in DENSE_ARCH


class DenseStreamRelP(StreamRelP):
    """StreamRelP for a dense checkpoint (module docstring). Every StreamRelP method not overridden here is used as is."""
    dense = True

    def __init__(self, model_dir: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        # StreamRelP.__init__ is not called: it accepts the three MoE families only. Same attributes, dense values.
        self.model_dir = os.path.abspath(model_dir)
        with open(os.path.join(self.model_dir, "config.json")) as f:
            self.config_json = json.load(f)
        cj = self.config_json
        arch = cj["architectures"][0]
        if arch not in DENSE_ARCH:
            raise ValueError(f"not a supported dense architecture: {arch}")
        self.spec = s = spec_from_config(cj)
        self.dense_family, self.family = DENSE_ARCH[arch]
        if s.family != self.dense_family or s.n_experts != 1 or s.top_k != 1 or s.k_router is not None or s.norm_topk:
            raise ValueError(f"unexpected dense spec {s}")
        if cj.get("hidden_act", "silu") != "silu":
            raise ValueError("SiLU MLP only")
        for kk in ("attention_bias", "mlp_bias"):
            if cj.get(kk):
                raise ValueError(f"unsupported configuration: {kk}")
        if cj.get("clip_qkv") is not None or s.k_qb is not None:
            raise ValueError("clip_qkv / q, k, v biases would need their own RelP rule audit")
        if (s.qk_norm == "per_head") != (self.family == "qwen3_moe"):
            raise ValueError("q / k norm variant does not match the attention family")
        self.dev, self.dtype = device, dtype
        self.store = CheckpointStore(self.model_dir, s, device=device, dtype=dtype)
        g = self.store.load_globals()
        self.embed, self.final_norm, self.W_U = g["embed"], g["norm"], g["head"]
        self.L, self.H, self.nH, self.nKV, self.D = s.n_layers, s.hidden, s.n_heads, s.n_kv_heads, s.head_dim
        self.E, self.k, self.I = 1, 1, s.inter
        self.eps = s.rms_eps
        self.norm_topk = False
        self.cast_route = self.family != "mixtral"   # as StreamRelP: routing weight 1 in the activation dtype (Qwen3) / fp32
        self.scaling = self.D ** -0.5
        self.moe = False
        self.sliding_window = s.sliding_window
        from transformers import AutoConfig
        hf = AutoConfig.from_pretrained(self.model_dir)
        hf._attn_implementation = "eager"
        self.hfcfg = hf
        if any(t != "full_attention" for t in (getattr(hf, "layer_types", None) or ["full_attention"])):
            raise ValueError("sliding-window layers are not supported")
        self._mods = self._hf_modules()
        self.rotary = self._mods["rotary"](config=hf).to(device)
        self.streamer = LayerStreamer(self.store)
        self._native = None
        self._router0 = torch.zeros(1, self.H, dtype=dtype, device=device)

    # ---- weights ---------------------------------------------------------------------------------------------------
    def stream(self, reverse: bool = False):
        """The checkpoint's layers (StreamRelP.stream) with the constant one-expert router attached."""
        for l, w in super().stream(reverse):
            w.router = self._router0
            yield l, w
            del w

    def _hf_modules(self) -> dict:
        if self.dense_family == "qwen3":
            from transformers.models.qwen3 import modeling_qwen3 as M
            return dict(layer=M.Qwen3DecoderLayer, norm=M.Qwen3RMSNorm, rotary=M.Qwen3RotaryEmbedding)
        from transformers.models.mistral import modeling_mistral as M
        return dict(layer=M.MistralDecoderLayer, norm=M.MistralRMSNorm, rotary=M.MistralRotaryEmbedding)

    # ---- the dense MLP as expert 0 -----------------------------------------------------------------------------------
    def experts(self, xf, topi, topw, w, relp, pairs: bool):
        """HF's dense MLP, down(SiLU(gate x) * (up x)), as expert 0 with routing weight topw (= 1, exact).
        Returns (out [N, H], q [N, 1, I] | None, c [N, 1, H] | None) as StreamRelP.experts. RuleRelP router variants are
        ignored (no router; = frozen routing)."""
        I = self.I
        g = F.linear(xf, w.gate_up[0, :I])          # separate projections, as Qwen3MLP / MistralMLP
        u = F.linear(xf, w.gate_up[0, I:])
        a = self.act(g, u, relp)
        y = F.linear(a, w.down[0])
        wt = topw[:, :1]
        yc = (y * wt).to(xf.dtype)
        if not pairs:
            return yc, None, None
        q = (a * wt).to(self.dtype).detach()[:, None]
        return yc, q, yc.detach()[:, None]

    def causal_mask(self, B: int, T: int, dtype) -> torch.Tensor:
        if self.sliding_window is not None and T > self.sliding_window:
            raise ValueError(f"sequence length {T} exceeds the sliding window {self.sliding_window} (not implemented)")
        return super().causal_mask(B, T, dtype)

    # ---- native HF reference (verification only) ---------------------------------------------------------------------
    def native_load(self, w):
        lay = self.native()["layer"]
        I = self.I
        sd = {"input_layernorm.weight": w.ln1, "post_attention_layernorm.weight": w.ln2,
              "self_attn.q_proj.weight": w.wq, "self_attn.k_proj.weight": w.wk, "self_attn.v_proj.weight": w.wv,
              "self_attn.o_proj.weight": w.wo, "mlp.gate_proj.weight": w.gate_up[0, :I],
              "mlp.up_proj.weight": w.gate_up[0, I:], "mlp.down_proj.weight": w.down[0]}
        if w.q_norm is not None:
            sd.update({"self_attn.q_norm.weight": w.q_norm, "self_attn.k_norm.weight": w.k_norm})
        lay.load_state_dict(sd, strict=True, assign=True)
        return lay

    def native_mask(self, h):
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        if self.sliding_window is not None and h.shape[1] > self.sliding_window:
            raise ValueError("sequence exceeds the sliding window")
        fn = create_sliding_window_causal_mask if (self.dense_family == "mistral" and self.hfcfg.sliding_window is not None) \
            else create_causal_mask    # = MistralModel / Qwen3Model
        pos = torch.arange(h.shape[1], device=self.dev)[None]
        return fn(config=self.hfcfg, inputs_embeds=h, attention_mask=None, past_key_values=None, position_ids=pos)

    def native_layer(self, lay, h, cos, sin, mask, capture: dict, out_patch=None):
        """One native HF dense decoder layer; q = the down projection's input (relp_sva.native_capture's dense node), the
        MLP output by a forward hook (optionally patched), the constant routing record of the one-expert view."""
        B, T = h.shape[:2]
        handles = []

        def down_pre(mod, args):
            capture["q"] = args[0].detach()[:, :, None, :]          # [B, T, 1, I]

        def out_hook(mod, args, out):
            capture["out_raw"] = out.detach()
            if out_patch is not None:
                mk, val = out_patch
                out = torch.where(mk[..., None], val.to(out), out)
            capture["out"] = out.detach()
            return out

        wdt = self.dtype if self.cast_route else torch.float32
        capture["route"] = (torch.zeros(B * T, 1, dtype=torch.long, device=self.dev),
                            torch.ones(B * T, 1, dtype=wdt, device=self.dev))
        handles.append(lay.mlp.down_proj.register_forward_pre_hook(down_pre))
        handles.append(lay.mlp.register_forward_hook(out_hook))
        try:
            pos = torch.arange(T, device=self.dev)[None]
            return lay(h, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
        finally:
            for hd in handles:
                hd.remove()


class DenseRuleRelP(DenseStreamRelP, RuleRelP):
    """RuleRelP (switchable backward rules) on a dense checkpoint. MRO: DenseRuleRelP -> DenseStreamRelP -> RuleRelP ->
    StreamRelP, so rms / act / attention / set_rule are RuleRelP's and stream / experts / native* are the dense ones."""

    def __init__(self, *a, **kw):
        DenseStreamRelP.__init__(self, *a, **kw)
        self.rule = dict(RULES["relp"])        # = RuleRelP.__init__ (which would call StreamRelP.__init__)
        self.soft_r = 2 if self.k >= 4 else 1
        self._tau = None
        self._ctx = None


def gate_probe(m, A: torch.Tensor, Bb: torch.Tensor, first_changed: int) -> dict:
    """relp_moe_p8.gate_probe for any engine: MoE engines -> the original; dense engines -> the same keys and shapes with
    the constant one-expert routing (jaccard 1, tv_w 0, dlogit_rms 0, tau 0, logits 0 [2, n, L, T, 1], topi 0; margin_A /
    margin_B nan: there is no competing expert), and the quantities RelP holds constant computed as gate_probe does:
    dsig_mean / dsig_frac over the MLP's neurons (the one expert is routed in both runs), lognorm1 / lognorm2, attn_tv,
    resid_rel. The forward is the engine's (HF-exact MLP)."""
    import numpy as np
    from . import relp_moe_p8 as P8
    if not getattr(m, "dense", False):
        return _moe_gate_probe(m, A, Bb, first_changed)
    n, T = A.shape
    dev, H = m.dev, m.H
    names = ("jaccard", "tv_w", "margin_A", "margin_B", "dlogit_rms", "dsig_mean", "dsig_frac", "lognorm1", "lognorm2",
             "attn_tv", "resid_rel")
    res = {x: np.zeros((n, m.L, T), dtype=np.float32) for x in names}
    res["jaccard"][:] = 1
    res["margin_A"][:] = np.nan
    res["margin_B"][:] = np.nan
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
            topi, topw = m.route(xf, w)
            o, _, _ = m.experts(xf, topi, topw, w, False, False)
            sig = torch.sigmoid(F.linear(xf, w.gate_up[0, : m.I])).view(2 * n, T, -1)
            h = hmid + o.view(2 * n, T, H)
            ds = (sig[:n].float() - sig[n:].float()).abs()
            res["dsig_mean"][:, l] = ds.mean(-1).cpu().numpy()
            res["dsig_frac"][:, l] = (ds > 0.1).float().mean(-1).cpu().numpy()
            res["lognorm1"][:, l] = torch.log(r1[n:] / r1[:n]).squeeze(-1).cpu().numpy()   # r = 1 / RMS
            res["lognorm2"][:, l] = torch.log(r2[n:] / r2[:n]).squeeze(-1).cpu().numpy()
            res["attn_tv"][:, l] = (0.5 * (p[:n].float() - p[n:].float()).abs().sum(-1)).mean(1).cpu().numpy()
            hf = h.float()
            res["resid_rel"][:, l] = ((hf[:n] - hf[n:]).norm(dim=-1) / hf[n:].norm(dim=-1)).cpu().numpy()
            del w, o, a, p
    res.update(logits=np.zeros((2, n, m.L, T, 1), dtype=np.float16), topi=np.zeros((2, n, m.L, T, 1), dtype=np.int16),
               tau=np.zeros(m.L, dtype=np.float64))
    return res


def load_engine(model_dir, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, rules: bool = True):
    """The engine for any supported checkpoint: dense configs -> DenseRuleRelP / DenseStreamRelP, MoE configs ->
    RuleRelP / StreamRelP (rules=True / False)."""
    if is_dense_dir(model_dir):
        return (DenseRuleRelP if rules else DenseStreamRelP)(str(model_dir), device, dtype)
    return (RuleRelP if rules else StreamRelP)(str(model_dir), device, dtype)


def identity_extra(m) -> dict:
    """Fields that bind a verification (scripts/relp_sva_moe_run.py identity) to the dense engine; {} for MoE engines.
    Class-independent (DenseStreamRelP for verify, DenseRuleRelP for the Phase-8 tools give the same identity)."""
    if not getattr(m, "dense", False):
        return {}
    src = Path(__file__)
    return {"engine": "relp_dense_stream.DenseStreamRelP (layer streaming; dense MLP = one expert of weight 1)",
            "native_reference": "transformers eager attention + dense MLP (Qwen3DecoderLayer / MistralDecoderLayer)",
            "dense_engine_sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
