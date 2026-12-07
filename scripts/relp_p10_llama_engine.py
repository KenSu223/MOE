#!/usr/bin/env python3
"""Phase 10 X5 (p10-llama): Llama-3.1 (LlamaForCausalLM, "llama3" RoPE scaling) for the dense RelP engine, and the runner adapter.

Why a separate module (not an edit of moetrace/relp_dense_stream.py): every dense verification binds its identity to
sha256(relp_dense_stream.py) (relp_dense_stream.identity_extra -> dense_engine_sha256). Any byte change there would make every
Phase-9 dense verification (results/relp_sva_moe/{qwen3_4b,mistral7b}/paper/*/verify, results/relp_p9/{qwen3_4b,mistral7b}/*/verify)
stale for the Phase-10 agents that re-use them (X1 / X2 / X6). Here the Llama classes SUBCLASS the dense engine; the dense module is
imported, never edited, so Qwen3 / Mistral runs keep their identity, and a Llama verification is bound to BOTH files
(dense_engine_sha256 + llama_engine_sha256). Merging into relp_dense_stream.py later = move LlamaStreamRelP.__init__'s spec branch
and _hf_modules' llama branch into DenseStreamRelP, add DENSE_ARCH["LlamaForCausalLM"] = ("llama", "mixtral"), then re-verify.

Llama-3.1-8B in the dense engine:
* Weights: Llama's checkpoint keys are Mistral's (model.layers.{l}.self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj,
  input / post_attention_layernorm, untied lm_head), so the ArchSpec is arch.py's dense 'mistral' spec of the same config with
  rope_scaling and sliding_window removed (arch.py asserts rope_scaling is absent; it is used only for weight keys and shapes).
  spec.rope_theta is not used by the engine.
* RoPE: the engine's cos / sin come from transformers' own LlamaRotaryEmbedding(config) (StreamRelP.rope), whose inv_freq
  is built by transformers' rope initialisation for rope_type "llama3" (factor 8, low / high frequency factors 1 / 4,
  original_max_position_embeddings 8192; attention_scaling 1.0). So the scaling is exactly transformers'.
* Attention = Mistral attention (no q / k norm, no biases, GQA 32 / 8 heads, head_dim 128, full causal mask, no sliding
  window): engine attention family 'mixtral' (as Mistral-7B). MLP = SwiGLU down(SiLU(gate x) * up x) = expert 0 (dense engine).
* Guards: LlamaForCausalLM, hidden_act silu, no attention / mlp bias, pretraining_tp 1, rope_type default or llama3, no
  sliding-window layer types, head_dim = hidden / heads.
* Native reference (verify): transformers' LlamaDecoderLayer with eager attention, create_causal_mask.

Runner adapter (CLI):  python scripts/relp_p10_llama_engine.py [--runner NAME] <runner arguments>
= scripts/relp_dense_verify.py (same runners, same adapters for Qwen3 / Mistral / MoE checkpoints) + Llama dispatch: engine
construction resolves Llama checkpoints to LlamaStreamRelP / LlamaRuleRelP, relp_sva_moe_run's model_type allow-list also
accepts 'llama' (mapped to its attention family), and identity() adds llama_engine_sha256 for Llama engines.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from moetrace import relp_dense_stream as D  # noqa: E402
from moetrace.arch import spec_from_config  # noqa: E402
from moetrace.relp_moe_p8 import RULES  # noqa: E402
from moetrace.weights import CheckpointStore, LayerStreamer  # noqa: E402

LLAMA_ARCH = "LlamaForCausalLM"
ATTN_FAMILY = "mixtral"          # engine attention code path (no q / k norm), as Mistral-7B


def _config(model_dir) -> dict:
    with open(os.path.join(str(model_dir), "config.json")) as f:
        return json.load(f)


def is_llama_dir(model_dir) -> bool:
    return _config(model_dir)["architectures"][0] == LLAMA_ARCH


def llama_spec(cj: dict):
    """arch.py's dense Mistral spec (keys, shapes) for a Llama config; RoPE is handled by transformers' rotary module."""
    if cj["architectures"][0] != LLAMA_ARCH:
        raise ValueError(f"not a Llama checkpoint: {cj['architectures']}")
    if cj.get("hidden_act", "silu") != "silu":
        raise ValueError("SiLU MLP only")
    for kk in ("attention_bias", "mlp_bias"):
        if cj.get(kk):
            raise ValueError(f"unsupported configuration: {kk}")
    if cj.get("pretraining_tp", 1) != 1:
        raise ValueError("pretraining_tp != 1")
    rs = cj.get("rope_scaling") or cj.get("rope_parameters") or {}
    if rs.get("rope_type", rs.get("type", "default")) not in ("default", "llama3"):
        raise ValueError(f"unsupported rope scaling {rs}")
    hd = cj.get("head_dim") or cj["hidden_size"] // cj["num_attention_heads"]
    if hd * cj["num_attention_heads"] != cj["hidden_size"]:
        raise ValueError("head_dim * heads != hidden (o_proj shape)")
    view = {k: v for k, v in cj.items() if k not in ("rope_scaling", "rope_parameters", "sliding_window")}
    view.update(architectures=["MistralForCausalLM"], model_type="mistral", sliding_window=None,
                rope_theta=float(cj.get("rope_theta", rs.get("rope_theta", 10000.0))))
    s = spec_from_config(view)
    if s.family != "mistral" or s.n_experts != 1 or s.top_k != 1 or s.k_router is not None or s.norm_topk \
            or s.sliding_window is not None or s.qk_norm is not None or s.k_qb is not None:
        raise ValueError(f"unexpected dense spec {s}")
    return replace(s, head_dim=hd)


class LlamaStreamRelP(D.DenseStreamRelP):
    """DenseStreamRelP for LlamaForCausalLM (module docstring). Only construction and the HF classes differ."""

    def __init__(self, model_dir: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        # = DenseStreamRelP.__init__ with the Llama spec (that __init__ accepts DENSE_ARCH only)
        self.model_dir = os.path.abspath(model_dir)
        self.config_json = _config(self.model_dir)
        cj = self.config_json
        self.spec = s = llama_spec(cj)
        self.dense_family, self.family = "llama", ATTN_FAMILY
        if cj.get("clip_qkv") is not None:
            raise ValueError("clip_qkv would need its own RelP rule audit")
        self.dev, self.dtype = device, dtype
        self.store = CheckpointStore(self.model_dir, s, device=device, dtype=dtype)
        g = self.store.load_globals()
        self.embed, self.final_norm, self.W_U = g["embed"], g["norm"], g["head"]
        self.L, self.H, self.nH, self.nKV, self.D = s.n_layers, s.hidden, s.n_heads, s.n_kv_heads, s.head_dim
        self.E, self.k, self.I = 1, 1, s.inter
        self.eps = s.rms_eps
        self.norm_topk = False
        self.cast_route = False      # = Mistral (attention family 'mixtral'): the constant routing weight 1 is fp32
        self.scaling = self.D ** -0.5
        self.moe = False
        self.sliding_window = None
        from transformers import AutoConfig
        hf = AutoConfig.from_pretrained(self.model_dir)
        hf._attn_implementation = "eager"
        self.hfcfg = hf
        if any(t != "full_attention" for t in (getattr(hf, "layer_types", None) or ["full_attention"])):
            raise ValueError("sliding-window layers are not supported")
        if (getattr(hf, "head_dim", None) or self.D) != self.D:
            raise ValueError("head_dim mismatch")
        self._mods = self._hf_modules()
        self.rotary = self._mods["rotary"](config=hf).to(device)
        self.streamer = LayerStreamer(self.store)
        self._native = None
        self._router0 = torch.zeros(1, self.H, dtype=dtype, device=device)

    def _hf_modules(self) -> dict:
        from transformers.models.llama import modeling_llama as M
        return dict(layer=M.LlamaDecoderLayer, norm=M.LlamaRMSNorm, rotary=M.LlamaRotaryEmbedding)


class LlamaRuleRelP(LlamaStreamRelP, D.DenseRuleRelP):
    """RuleRelP (switchable backward rules) on a Llama checkpoint. MRO: LlamaRuleRelP -> LlamaStreamRelP -> DenseRuleRelP ->
    DenseStreamRelP -> RuleRelP -> StreamRelP (construction / HF classes Llama's; everything else as DenseRuleRelP)."""

    def __init__(self, *a, **kw):
        LlamaStreamRelP.__init__(self, *a, **kw)
        self.rule = dict(RULES["relp"])        # = DenseRuleRelP.__init__
        self.soft_r = 2 if self.k >= 4 else 1
        self._tau = None
        self._ctx = None


def load_engine(model_dir, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, rules: bool = True):
    """Llama -> LlamaRuleRelP / LlamaStreamRelP; every other checkpoint -> relp_dense_stream.load_engine."""
    if is_llama_dir(model_dir):
        return (LlamaRuleRelP if rules else LlamaStreamRelP)(str(model_dir), device, dtype)
    return D.load_engine(model_dir, device, dtype, rules)


def identity_extra(m) -> dict:
    """relp_dense_stream.identity_extra (dense_engine_sha256 of the unchanged dense module) + this module's sha256 for Llama."""
    out = D.identity_extra(m)
    if isinstance(m, LlamaStreamRelP):
        out = {**out, "engine": "relp_p10_llama_engine.LlamaStreamRelP (layer streaming; dense MLP = one expert of weight 1)",
               "native_reference": "transformers eager attention + dense MLP (LlamaDecoderLayer, llama3 RoPE from LlamaRotaryEmbedding)",
               "llama_engine_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return out


class _ConfigJson:
    """json for relp_sva_moe_run: dense configs (incl. Llama) read with their attention family as model_type (allow-list only)."""

    def __init__(self):
        self._map = {a: f[1] for a, f in D.DENSE_ARCH.items()}
        self._map[LLAMA_ARCH] = ATTN_FAMILY

    def __getattr__(self, name):
        return getattr(json, name)

    def loads(self, s, *a, **kw):
        d = json.loads(s, *a, **kw)
        if isinstance(d, dict) and d.get("model_type") in ("qwen3", "mistral", "llama") and \
                (d.get("architectures") or [None])[0] in self._map:
            d = dict(d, model_type=self._map[d["architectures"][0]])
        return d


def install():
    """relp_dense_verify.install() (Qwen3 / Mistral / MoE adapters) + Llama dispatch. Returns relp_sva_moe_run."""
    import relp_dense_verify as V
    from moetrace import relp_moe_p8, relp_moe_stream
    R = V.install()
    prev_s, prev_r = relp_moe_stream.StreamRelP, relp_moe_p8.RuleRelP     # relp_dense_verify's factories

    def factory(prev, rules):
        def make(model_dir, device="cuda", dtype=torch.bfloat16):
            if is_llama_dir(model_dir):
                return (LlamaRuleRelP if rules else LlamaStreamRelP)(str(model_dir), device, dtype)
            return prev(model_dir, device=device, dtype=dtype)
        make.__name__ = getattr(prev, "__name__", "make")
        return make
    relp_moe_stream.StreamRelP = factory(prev_s, False)
    relp_moe_p8.RuleRelP = factory(prev_r, True)
    R.json = _ConfigJson()
    prev_identity = R.identity
    R.identity = lambda m, model_dir, S: {**prev_identity(m, model_dir, S), **identity_extra(m)}
    return R


def main(argv):
    import relp_dense_verify as V
    runner = "relp_sva_moe_run"
    if argv[:1] == ["--runner"]:
        runner, argv = argv[1], argv[2:]
    if runner not in V.RUNNERS:
        raise SystemExit(f"--runner must be one of {V.RUNNERS}")
    R = install()
    mod = R if runner == "relp_sva_moe_run" else importlib.import_module(runner)
    sys.argv = [str(ROOT / "scripts" / f"{runner}.py")] + list(argv)
    mod.main()


if __name__ == "__main__":
    main(sys.argv[1:])
