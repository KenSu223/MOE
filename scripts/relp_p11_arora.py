#!/usr/bin/env python3
"""Phase 11 X1 (agent p11-arora): RelP-cf in the RelP authors' own pipeline (github.com/TransluceAI/circuits @ 2d215d4, read-only
clone /home/ubuntu/ext/TransluceAI_circuits), on Arora et al.'s models (arXiv 2601.22594): Llama-3.1-8B, Llama-3.1-8B-Instruct,
Gemma-2-2B, Gemma-2-9B. Runs in their environment: /home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python (torch 2.9.0,
transformers 4.57.3, nnsight 0.3.7). Their files are never edited; everything is monkeypatched here, as in the Phase-10 driver
scripts/relp_p10_llama_xcheck.py (whose alias / env stub / parameter freezing / batched IG fix are reused).

RelP-cf (docs/relp_moe_phase11_plan.md X1; moetrace/relp_moe_p10_methods.py CF_RULES['relp_cf']): RelP's replacement model (frozen
RMSNorm coefficient, attention pattern detached, act(z)/z frozen = identity rule on SiLU / GELU) with the half rule on the gated
product h = a * b (a = act(gate x), b = up x) replaced by the exact two-endpoint split: backward coefficient for a = grad_h * (b + b')/2,
for b = grad_h * (a + a')/2, with a', b' from the PATCH run at the same layer and position. Then Delta h = Delta a (b + b')/2 +
Delta b (a + a')/2 per neuron exactly. Their NAP with steps = 1 takes the gradient at the clean run (alpha = 0), so a', b' are
cached by one no-grad forward of the replacement model over the patch prompts of each batch (RelPCfMLP 'record' mode) before
nap.patching_effect_ig runs (cf_effect_wrap).

Variants (theirs: their train.py / eval.py exactly as scripts/fc_evals/pair_combined.sh runs them; base args --config
sweep/fc_evaluation/sva_pair.yaml --method nap --num_train_examples 300 --model <id> --force_eval --dataset <task> --save_path <dir>)
  relp_released  "Stop grad + RelP grad (MLP acts)" as released (no causal mask under transformers 4.57.3; Llama only)
  relp_fixed     the same with the causal mask restored (ALL_MASK_ATTENTION_FUNCTIONS.register("noqk", eager_mask))
  relp_nohalf    their "Stop grad + RelP grad (no half rule)" (--disable_half_rule), mask restored
  relp_cf        mask restored + the counterfactual split (RelPCfMLP)
  relp_port      validation only: our port of their rules (used for Gemma-2) applied to Llama (exact-HF forward values)
  ig_fixed       their "IG baseline (MLP acts)" with the interpolation applied (Phase-10 patching_effect_ig_fixed_batched)
  ig_released    the same as released (under nnsight 0.3.7 the 10 alphas are not applied: plain gradient)
Gemma-2: their replacement model supports only Llama / Qwen3 (StraightThroughRMSNorm reads norm.variance_epsilon and multiplies by w;
Gemma2RMSNorm has .eps and multiplies by 1 + w; their "noqk" attention ignores Gemma-2's attention softcap), and the paper ran only IG
on Gemma-2 (App. E; scripts/fc_evals/node_eval.sh). For Gemma-2 the RelP variants use port_replacement(): the same rules written for
Gemma-2 (straight-through RMSNorm with the exact HF value and frozen coefficient rsqrt(mean x^2 + eps) (1 + w) on all four norms per
layer and the final norm; attention pattern incl. softcap detached; act(z)/z frozen for gelu_tanh; half / no half / cf on the product;
final logit softcap: identity rule, i.e. ratio softcap(y)/y frozen). 'fwdcheck' verifies the port's forward against the plain model.

Commands
  theirs     --model --variant --task --stage train|eval [--batch-size]: their train.py / eval.py (runpy, cwd = their repo). eval adds
             exact-K thresholds (K in KS_EXACT) after their own grid (constants.THRESHOLD_RANGE_MAPPING; their grid values unchanged)
             and records per-example metric vectors (fm, F(empty), F(C), F(C-bar)) -> per_example.pt for bootstrap CIs.
  reuse      --model llama31_8b --variant --task: copy the Phase-10 train.pt (results/relp_xcheck/llama31_8b/theirs) into this run dir
  export     --model --variant --task: train.pt (pickled SparseAct) -> nodes_export.pt (plain tensors) for the CPU analysis
  ours       --model llama31_8b --variant --task [--limit]: their NAP on OUR discovery rows (data/relp_sva/llama31_8b_paper_v1) with
             this driver's replacement models -> results/relp_p11/arora/verify/ours_pairs/<task>/nodes_<variant>.pt
  fwdcheck   --model [--variant]: plain HF vs replacement-model forward on their test examples (final-position margins), the exactness
             of the split on real activations (all layers, clean vs patch), and (Gemma) what their own stop_nonlinear_grad does
  unittest   CPU: the split is exact for one gated product (fp64 / fp32 / bf16); CfMult gradients
Memory: parameters of every from_pretrained model are frozen (requires_grad False; attributions need activation gradients only)."""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import runpy
import shutil
import sys
import time
from functools import partial
from pathlib import Path

MOE = Path("/home/ubuntu/MOE")
REPO = Path("/home/ubuntu/ext/TransluceAI_circuits")
OUT = MOE / "results/relp_p11/arora"
ALIAS = OUT / "hf_alias/hub"
P10 = MOE / "results/relp_xcheck/llama31_8b/theirs"
COMMIT = "2d215d4ba016ba8602b69d71fc0f1ad139a427b7"
MODELS = {"llama31_8b": "meta-llama/Llama-3.1-8B", "llama31_8b_instruct": "meta-llama/Llama-3.1-8B-Instruct",
          "gemma2_2b": "google/gemma-2-2b", "gemma2_9b": "google/gemma-2-9b"}
RELP = "--steps 1 --use_stop_grad --use_relp_grad --use_neurons --use_mlp_acts"
IG = "--steps 10 --use_neurons --use_mlp_acts --disable_stop_grad"
VARIANTS = {  # variant: (extra args of their train.py / eval.py, causal mask restored, rule)
    "relp_released": (RELP, False, "half"),
    "relp_fixed": (RELP, True, "half"),
    "relp_nohalf": (RELP + " --disable_half_rule", True, "nohalf"),
    "relp_cf": (RELP, True, "cf"),
    "relp_port": (RELP, True, "port"),
    "ig_fixed": (IG, False, "ig_fixed"),
    "ig_released": (IG, False, "ig_released"),
}
KS_EXACT = (5, 10, 20, 50, 100, 200, 500, 1000, 2000)
STATE = {"rule": None}
CF_MODULES = []
CAPTURE = {"calls": [], "result": None}


# ------------------------------------------------------------------------------------------------------------------------------
# environment (Phase-10 driver pattern)
# ------------------------------------------------------------------------------------------------------------------------------
def use_alias():
    os.environ["HF_HUB_CACHE"] = str(ALIAS)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # transformers 4.57.3 AutoTokenizer calls huggingface_hub.model_info(repo id) online even offline (mistral-regex check);
    # answer it offline for our four ids: no mistralai base-model tag.
    import types
    import huggingface_hub
    orig = huggingface_hub.model_info

    def model_info(repo_id, *a, **kw):
        if repo_id in MODELS.values():
            return types.SimpleNamespace(tags=[], id=repo_id)
        return orig(repo_id, *a, **kw)
    huggingface_hub.model_info = model_info


def stub_env_util():
    sys.path.insert(0, str(MOE / "scripts"))
    import relp_p10_llama_xcheck as P10D
    P10D.stub_env_util()


def freeze_parameters():
    from transformers.modeling_utils import PreTrainedModel
    if getattr(PreTrainedModel, "_p11_frozen", False):
        return
    orig = PreTrainedModel.from_pretrained.__func__

    def from_pretrained(cls, *a, **kw):
        m = orig(cls, *a, **kw)
        m.requires_grad_(False)
        return m
    PreTrainedModel.from_pretrained = classmethod(from_pretrained)
    PreTrainedModel._p11_frozen = True


def restore_causal_mask():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
    ALL_MASK_ATTENTION_FUNCTIONS.register("noqk", eager_mask)


def their_path():
    for p in (str(REPO / "scripts"), str(REPO)):
        if p not in sys.path:
            sys.path.insert(0, p)


# ------------------------------------------------------------------------------------------------------------------------------
# RelP-cf and the Gemma-2 port of their replacement model
# ------------------------------------------------------------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def make_classes():
    torch = _torch()
    from torch import nn
    from circuits.tracing.grad import StopGradientModule, ShapleyElementwiseMult

    class CfMult(torch.autograd.Function):
        """h = a * b; backward: d/da := (b + b')/2, d/db := (a + a')/2 (a', b' = the partner (patch) run, constants)."""
        @staticmethod
        def forward(ctx, a, b, ap, bp):
            ctx.save_for_backward(a, b, ap, bp)
            return a * b

        @staticmethod
        def backward(ctx, g):
            a, b, ap, bp = ctx.saved_tensors
            return g * ((b + bp) / 2), g * ((a + ap) / 2), None, None

    class RelPCfMLP(StopGradientModule):
        """= their RelPGradMLP (gate linearised: act(z)/(z + 1e-10) detached) with CfMult instead of ShapleyElementwiseMult.
        mode 'record': store (a, b) of this forward (the patch run); mode 'cf': backward with the stored partner."""

        def __init__(self, mlp):
            super().__init__()
            self.mlp = mlp
            self.down_proj = mlp.down_proj
            self.gate_proj = mlp.gate_proj
            self.up_proj = mlp.up_proj
            self.act_fn = mlp.act_fn
            self.mode, self.partner, self.cache = "cf", None, None
            CF_MODULES.append(self)

        def forward(self, x):
            z = self.mlp.gate_proj(x)
            coeff = (self.mlp.act_fn(z) / (z + 1e-10)).detach()
            a = z * coeff
            b = self.mlp.up_proj(x)
            if self.mode == "record":
                self.cache = (a.detach(), b.detach())
                h = a * b
            elif torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
                if self.partner is None:
                    raise RuntimeError("RelPCfMLP: gradient requested without a partner (patch-run) cache")
                ap, bp = self.partner
                if ap.shape != a.shape:
                    raise RuntimeError(f"RelPCfMLP: partner shape {tuple(ap.shape)} != {tuple(a.shape)}")
                h = CfMult.apply(a, b, ap, bp)
            else:
                h = a * b
            return self.mlp.down_proj(h)

    class ValueGrad(torch.autograd.Function):
        """forward: the given exact value y; backward: d/dx := c (a frozen coefficient, broadcast to x). Keeps the replacement
        model's forward bit-identical to HF while the backward uses the linearised rule."""
        @staticmethod
        def forward(ctx, x, y, c):
            ctx.save_for_backward(c)
            ctx.xdtype = x.dtype
            return y.detach().clone()

        @staticmethod
        def backward(ctx, g):
            c, = ctx.saved_tensors
            return (g.float() * c).to(ctx.xdtype), None, None

    class STNorm(StopGradientModule):
        """Straight-through RMSNorm for Llama / Gemma-2: value = the HF module's own output; gradient = frozen coefficient
        rsqrt(mean x^2 + eps) * (w + offset) (offset 1 for Gemma2RMSNorm, 0 for LlamaRMSNorm), computed in fp32."""

        def __init__(self, norm, offset):
            super().__init__()
            self.norm = norm
            self.norm.weight.requires_grad_(False)
            self.weight = norm.weight
            self.offset = offset
            self.eps = getattr(norm, "variance_epsilon", None) or getattr(norm, "eps")

        def forward(self, x):
            with torch.no_grad():
                y = self.norm(x)
                xf = x.float()
                c = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * (self.norm.weight.float() + self.offset)
            return ValueGrad.apply(x, y, c)

    class NoQKAny(StopGradientModule):
        """Attention with the softmax pattern detached (gradient through V / OV only), incl. Gemma-2's attention softcap."""

        def __init__(self, attn):
            super().__init__()
            self.attn = attn
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
            self.attn.config._attn_implementation = "noqk_any"

        def forward(self, *args, **kwargs):
            return self.attn(*args, **kwargs)

    class SoftcapIdentityHead(StopGradientModule):
        """lm_head + Gemma-2 final logit softcap, value = HF's c * tanh(y / c); gradient: identity rule (ratio softcap(y)/y frozen)."""

        def __init__(self, head, cap):
            super().__init__()
            self.head = head
            self.weight = head.weight
            self.cap = cap

        def forward(self, h):
            y = self.head(h)
            with torch.no_grad():
                s = y / self.cap
                s = torch.tanh(s)
                s = s * self.cap
                yf = y.float()
                r = torch.where(yf.abs() > 1e-6, s.float() / yf, torch.ones_like(yf))
            return ValueGrad.apply(y, s, r)

    return dict(CfMult=CfMult, ValueGrad=ValueGrad, RelPCfMLP=RelPCfMLP, STNorm=STNorm, NoQKAny=NoQKAny, SoftcapIdentityHead=SoftcapIdentityHead,
                ShapleyElementwiseMult=ShapleyElementwiseMult)


def noqk_any(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kwargs):
    """= transformers' eager_attention_forward (Llama / Gemma-2: same operations in the same order) with the pattern detached."""
    torch = _torch()
    from torch import nn
    from transformers.models.llama.modeling_llama import repeat_kv
    if scaling is None:
        scaling = module.head_dim ** -0.5
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if softcap is not None:
        w = w / softcap
        w = torch.tanh(w)
        w = w * softcap
    if attention_mask is not None:
        w = w + attention_mask[:, :, :, : key_states.shape[-2]]
    w = nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype).detach()
    out = torch.matmul(w, value_states).transpose(1, 2).contiguous()
    return out, w


def register_noqk_any():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS["noqk_any"] = noqk_any
    ALL_MASK_ATTENTION_FUNCTIONS.register("noqk_any", eager_mask)        # causal (and sliding-window) masks as for eager


def port_replacement(model, half=True, cf=False):
    """Their stop_nonlinear_grad(use_relp_grad=True) rules written for Llama AND Gemma-2 (module docstring)."""
    C = make_classes()
    from circuits.tracing.grad import RelPGradMLP
    register_noqk_any()
    gemma = model.config.model_type == "gemma2"
    off = 1.0 if gemma else 0.0
    model.model.norm = C["STNorm"](model.model.norm, off)
    for layer in model.model.layers:
        for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            if hasattr(layer, nm):
                setattr(layer, nm, C["STNorm"](getattr(layer, nm), off))
        layer.self_attn = C["NoQKAny"](layer.self_attn)
        layer.mlp = C["RelPCfMLP"](layer.mlp) if cf else RelPGradMLP(layer.mlp, half)
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap is not None:
        model.lm_head = C["SoftcapIdentityHead"](model.lm_head, cap)
        model.config.final_logit_softcapping = None
    return model


def install_replacement_patch():
    """Replace circuits.tracing.grad.stop_nonlinear_grad (looked up by train.py at import) by a dispatcher on STATE['rule']."""
    import circuits.tracing.grad as G
    orig = G.stop_nonlinear_grad

    def stop_nonlinear_grad(model, use_relp_grad=False, use_half_rule=True):
        rule = STATE["rule"]
        assert use_relp_grad, "only the RelP replacement model is used here"
        if model.config.model_type == "gemma2" or rule == "port":
            return port_replacement(model, half=use_half_rule, cf=(rule == "cf"))
        if rule == "cf":
            C = make_classes()
            m = orig(model, use_relp_grad=True, use_half_rule=True)            # their norms + attention; MLPs replaced below
            for layer in m.model.layers:
                layer.mlp = C["RelPCfMLP"](layer.mlp.mlp)
            return m
        return orig(model, use_relp_grad=use_relp_grad, use_half_rule=use_half_rule)
    G.stop_nonlinear_grad = stop_nonlinear_grad
    G._p11_orig_stop = orig


def cf_effect_wrap(orig):
    torch = _torch()

    def effect(clean, patch, model, submodules, dictionaries, metric_fn, steps=10, metric_kwargs=dict(), suffix_length=None):
        assert steps == 1 and patch is not None and CF_MODULES
        for m in CF_MODULES:
            m.mode, m.cache, m.partner = "record", None, None
        with torch.no_grad(), model.trace(patch):
            _ = model.output.logits[:, -1, :].save()
        for m in CF_MODULES:
            assert m.cache is not None, "patch-run cache missing"
            m.partner, m.cache, m.mode = m.cache, None, "cf"
        try:
            return orig(clean, patch, model, submodules, dictionaries, metric_fn, steps=steps, metric_kwargs=metric_kwargs,
                        suffix_length=suffix_length)
        finally:
            for m in CF_MODULES:
                m.partner = None
    return effect


def install_effect_patch(rule):
    import circuits.evals.nap as nap_mod
    if rule == "cf":
        nap_mod.patching_effect_ig = cf_effect_wrap(nap_mod.patching_effect_ig)
    elif rule == "ig_fixed":
        import relp_p10_llama_xcheck as P10D
        nap_mod.patching_effect_ig = P10D.patching_effect_ig_fixed_batched


def install_capture():
    """Per-example metric vectors of their eval (their code returns only batch means)."""
    torch = _torch()
    import circuits.evals.base as base
    orig_run = base.run_with_ablations

    def run_with_ablations(*a, **kw):
        v = orig_run(*a, **kw)
        CAPTURE["calls"].append(v.detach().float().cpu().clone())
        return v
    base.run_with_ablations = run_with_ablations
    orig_inf = base.BaseMethod.inference_faithfulness_and_completeness

    def inference(self, examples, thresholds, **kw):
        CAPTURE["calls"].clear()
        data = orig_inf(self, examples, thresholds, **kw)
        ca = torch.tensor([self.tokenizer(e["clean_answer"]).input_ids[-1] for e in examples], device=self.device)
        pa = torch.tensor([self.tokenizer(e["patch_answer"]).input_ids[-1] for e in examples], device=self.device)
        mf = partial(base.logit_difference_metric_fn, patch_answer_idxs=ca, clean_answer_idxs=pa)
        with torch.no_grad(), self.model.trace([e["clean_prefix"] for e in examples]):
            m = mf(self.model).save()
        calls = CAPTURE["calls"]
        assert len(calls) == 1 + 2 * len(data), (len(calls), len(data))
        CAPTURE["result"] = dict(fm=m.value.float().cpu(), fempty=calls[0], fc=torch.stack(calls[1::2]), fccomp=torch.stack(calls[2::2]),
                                 n_nodes=[d["n_nodes"] for d in data], absolute_threshold=[d["absolute_threshold"] for d in data],
                                 faithfulness=[d["faithfulness"] for d in data], completeness=[d["completeness"] for d in data],
                                 examples=examples)
        return data
    base.BaseMethod.inference_faithfulness_and_completeness = inference


# ------------------------------------------------------------------------------------------------------------------------------
# commands
# ------------------------------------------------------------------------------------------------------------------------------
def run_dir(model, variant, task):
    return OUT / "theirs" / model / variant / task


def base_args(model, variant, task, batch_size=0):
    extra, _, _ = VARIANTS[variant]
    a = ["--config", "sweep/fc_evaluation/sva_pair.yaml", "--method", "nap", "--num_train_examples", "300", "--model", MODELS[model],
         "--force_eval", "--dataset", task, "--save_path", str(run_dir(model, variant, task))]
    if batch_size:
        a += ["--batch_size", str(batch_size)]
    return a + extra.split()


def setup(variant, model):
    _, fix_mask, rule = VARIANTS[variant]
    if MODELS[model].startswith("google/") and variant == "relp_released":
        raise SystemExit("relp_released does not exist for Gemma-2 (their replacement model does not support it)")
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    use_alias()
    stub_env_util()
    freeze_parameters()
    their_path()
    if fix_mask:
        restore_causal_mask()
    STATE["rule"] = rule
    install_replacement_patch()
    install_effect_patch(rule)
    return rule


def train_pt(d):
    fs = sorted(glob.glob(str(d / "*" / "train.pt")))
    return Path(fs[-1]) if fs else None


def exact_thresholds(tp):
    torch = _torch()
    z = torch.load(tp, map_location="cpu", weights_only=False)
    flat = torch.cat([v.act.abs().float().flatten() for k, v in z["nodes"].items() if k.startswith("mlp_")])
    flat = flat[flat > 0].sort(descending=True).values
    return [float(flat[k]) for k in KS_EXACT if k < len(flat)]


def env_versions():
    import nnsight
    import torch
    import transformers
    return dict(torch=torch.__version__, transformers=transformers.__version__, nnsight=nnsight.__version__)


def cmd_theirs(a):
    rule = setup(a.variant, a.model)
    d = run_dir(a.model, a.variant, a.task)
    d.mkdir(parents=True, exist_ok=True)
    args = base_args(a.model, a.variant, a.task, a.batch_size)
    meta = dict(model=a.model, model_id=MODELS[a.model], variant=a.variant, task=a.task, stage=a.stage, rule=rule, args=args,
                causal_mask_restored=VARIANTS[a.variant][1], command=sys.argv, repo_commit=COMMIT, parameters_frozen_for_memory=True,
                lock=json.loads((OUT / "models.lock.json").read_text()).get(a.model), utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    os.chdir(REPO)
    t0 = time.time()
    if a.stage == "eval":
        import circuits.utils.constants as K
        tp = train_pt(d)
        assert tp is not None, f"no train.pt under {d}"
        grid = list(K.THRESHOLD_RANGE_MAPPING[MODELS[a.model]])
        ex = exact_thresholds(tp)
        K.THRESHOLD_RANGE_MAPPING[MODELS[a.model]] = grid + ex
        meta.update(n_their_grid=len(grid), their_grid=grid, exact_K=list(KS_EXACT[:len(ex)]), exact_thresholds=ex, train_pt=str(tp))
        install_capture()
    sys.argv = [f"scripts/{a.stage}.py"] + args
    print(f"[p11-arora] {a.model} {a.variant} {a.task} {a.stage}: {' '.join(sys.argv)}", flush=True)
    runpy.run_path(str(REPO / "scripts" / f"{a.stage}.py"), run_name="__main__")
    meta["seconds"] = round(time.time() - t0, 1)
    if a.stage == "eval":
        torch = _torch()
        r = CAPTURE["result"]
        assert r is not None
        tp = train_pt(d)
        torch.save(r, tp.parent / "per_example.pt")
        meta["fm_mean_check"] = float(r["fm"].mean())
    else:
        export(a.model, a.variant, a.task)
    meta.update(env_versions())
    meta["utc_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (d / f"run_meta_{a.stage}.json").write_text(json.dumps(meta, indent=1))
    (d / f".done_{a.stage}").touch()


def export(model, variant, task):
    torch = _torch()
    their_path()
    d = run_dir(model, variant, task)
    tp = train_pt(d)
    z = torch.load(tp, map_location="cpu", weights_only=False)
    nodes = {k: v.act.float().cpu() for k, v in z["nodes"].items() if k.startswith("mlp_")}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[model], use_fast=True)
    changed, lens = [], set()
    for e in z["examples"]:
        ci, pi = tok(e["clean_prefix"]).input_ids, tok(e["patch_prefix"]).input_ids
        lens.add((len(ci), len(pi)))
        changed.append([i for i, (x, y) in enumerate(zip(ci, pi)) if x != y])
    torch.save({"nodes": nodes, "examples": z["examples"], "source": str(tp), "changed_positions": changed,
                "prefix_lengths": sorted(lens)}, d / "nodes_export.pt")
    print("exported", d / "nodes_export.pt", len(nodes), "layers", len(z["examples"]), "examples")


def cmd_export(a):
    use_alias()
    stub_env_util()
    their_path()
    export(a.model, a.variant, a.task)


def cmd_reuse(a):
    assert a.model == "llama31_8b" and a.variant in ("relp_released", "relp_fixed", "ig_fixed", "ig_released")
    src = train_pt(P10 / a.variant / a.task)
    assert src is not None
    d = run_dir(a.model, a.variant, a.task) / src.parent.name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, d / "train.pt")
    old = json.loads((P10 / a.variant / a.task / "p10_meta_train.json").read_text())
    exp = base_args(a.model, a.variant, a.task)
    same = [x for x in old["args"] if not x.startswith("/")] == [x for x in exp if not x.startswith("/")]
    use_alias()
    stub_env_util()
    their_path()
    export(a.model, a.variant, a.task)
    (run_dir(a.model, a.variant, a.task) / "run_meta_train.json").write_text(json.dumps(dict(
        reused_from=str(src), phase10_meta=old, same_arguments_except_save_path=same, command=sys.argv), indent=1))
    (run_dir(a.model, a.variant, a.task) / ".done_train").touch()
    print("reused", src, "same args:", same)


def cmd_ours(a):
    """Their NAP (steps 1) on OUR discovery rows with this driver's replacement model for the variant (verification (b))."""
    torch = _torch()
    rule = setup(a.variant, a.model)
    import relp_xcheck_transluce as X                        # helpers of the Qwen3-4B cross-check (read_rows, examples_of, method_of)
    from nnsight import LanguageModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import circuits.tracing.grad as G
    mid = MODELS[a.model]
    hf = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
    tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
    tok.pad_token = tok.eos_token
    hf = G.stop_nonlinear_grad(hf, use_relp_grad=True, use_half_rule=(rule != "nohalf"))
    model = LanguageModel(hf, tokenizer=tok, device_map="auto", dispatch=True, attn_implementation="eager", torch_dtype=torch.bfloat16)
    man = MOE / "data/relp_sva/llama31_8b_paper_v1"
    rows = X.read_rows(man, a.task, "discovery")[: a.limit or None]
    bad = X.check_rows(model, rows)
    chk = rows[:20]
    with torch.no_grad(), model.trace([r["clean_prefix"] for r in chk]):
        lg = model.output.logits[:, -1, :].save()
    lg = lg.value.float().cpu()
    margins = [float(lg[i, r["target_id"]] - lg[i, r["foil_id"]]) for i, r in enumerate(chk)]
    m = X.method_of(model, model.config.num_hidden_layers, "train", batch_size=a.batch_size or 10)
    t0 = time.time()
    m.train(X.examples_of(rows), steps=1)
    sec = time.time() - t0
    out = OUT / "verify/ours_pairs" / a.task
    out.mkdir(parents=True, exist_ok=True)
    nodes = {k: v.act.float().cpu() for k, v in m.nodes.items()}
    torch.save({"nodes": nodes, "rows": [r["row_id"] for r in rows], "variant": a.variant}, out / f"nodes_{a.variant}.pt")
    meta = dict(command=sys.argv, task=a.task, n=len(rows), tokenization_mismatches=bad, variant=a.variant, rule=rule,
                forward_check=dict(rows=[r["row_id"] for r in chk], margins=margins), seconds=sec, repo_commit=COMMIT, **env_versions())
    (out / f"nodes_{a.variant}_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "forward_check"}))


def split_errors(a, b, ap, bp):
    """max |Delta a (b + b')/2 + Delta b (a + a')/2 - (a b - a' b')| relative to max |a b - a' b'|, in fp64."""
    a, b, ap, bp = (x.double() for x in (a, b, ap, bp))
    dh = a * b - ap * bp
    rec = (a - ap) * (b + bp) / 2 + (b - bp) * (a + ap) / 2
    return float((rec - dh).abs().max()), float(dh.abs().max())


def cmd_unittest(a):
    torch = _torch()
    their_path()
    stub_env_util()
    C = make_classes()
    g = torch.Generator().manual_seed(0)
    res = {}
    for dt in (torch.float64, torch.float32, torch.bfloat16):
        x = [torch.randn(64, 7, 512, generator=g).to(dt) for _ in range(4)]
        a_, b_, ap, bp = x
        aa, bb = a_.clone().requires_grad_(True), b_.clone().requires_grad_(True)
        h = C["CfMult"].apply(aa, bb, ap, bp)
        h.backward(torch.ones_like(h))
        # attribution of Delta h to the two factors with the cf coefficients, summed per neuron
        att = (aa.grad.double() * (a_ - ap).double() + bb.grad.double() * (b_ - bp).double())
        dh = (a_.double() * b_.double() - ap.double() * bp.double())
        err_grad = float((att - dh).abs().max())
        err_alg, scale = split_errors(a_, b_, ap, bp)
        # the half rule (their RelP) relative to zero, for contrast: 0.5 b . Delta a + 0.5 a . Delta b
        half = 0.5 * b_.double() * (a_ - ap).double() + 0.5 * a_.double() * (b_ - bp).double()
        res[str(dt)] = dict(max_abs_error_autograd=err_grad, max_abs_error_algebra=err_alg, max_abs_delta_h=scale,
                            rel_error_autograd=err_grad / scale, half_rule_rel_error=float((half - dh).abs().max()) / scale,
                            forward_equals_product=bool(torch.equal(h.detach(), a_ * b_)))
        print(dt, res[str(dt)])
    ok = res["torch.float64"]["rel_error_autograd"] < 1e-12 and res["torch.float32"]["rel_error_autograd"] < 1e-5
    res["passed"] = bool(ok)
    res["note"] = ("gradients are taken in the tensor dtype (bf16 rounding of (b + b')/2 limits bf16); the identity is exact in exact "
                   "arithmetic: (a - a')(b + b')/2 + (b - b')(a + a')/2 = ab - a'b'")
    (OUT / "verify").mkdir(parents=True, exist_ok=True)
    (OUT / "verify/unittest_split.json").write_text(json.dumps(res, indent=1))


def cmd_fwdcheck(a):
    """Plain vs replacement forward on their test examples; split exactness on real activations; Gemma: their own code."""
    torch = _torch()
    rule = setup(a.variant, a.model)
    from nnsight import LanguageModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from circuits.utils.data_loading_utils import load_examples_helper
    import circuits.tracing.grad as G
    mid = MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token                   # as their train.py does for the replacement model
    hf = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
    lm0 = LanguageModel(hf, tokenizer=tok, device_map="auto", dispatch=True)
    os.chdir(REPO)
    ex = load_examples_helper(a.task, str(REPO / f"data/feature_circuits/{a.task}_test.json"), 40, lm0,
                              use_min_length_only=True, allow_length_mismatch=False)
    enc = lambda key: tok([e[key] for e in ex], return_tensors="pt").to("cuda")  # noqa: E731
    ci, pi = enc("clean_prefix"), enc("patch_prefix")
    cans = torch.tensor([tok(e["clean_answer"]).input_ids[-1] for e in ex], device="cuda")
    pans = torch.tensor([tok(e["patch_answer"]).input_ids[-1] for e in ex], device="cuda")

    def margins(m, ids):
        with torch.no_grad():
            lg = m(**ids).logits[:, -1, :].float()
        return (lg.gather(1, cans[:, None]) - lg.gather(1, pans[:, None])).squeeze(1).cpu(), lg.cpu()
    m_plain, lg_plain = margins(hf, ci)
    out = dict(model=a.model, variant=a.variant, task=a.task, n=len(ex), plain_margin_mean=float(m_plain.mean()))
    hf = G.stop_nonlinear_grad(hf, use_relp_grad=True, use_half_rule=(rule != "nohalf"))
    for mm in CF_MODULES:
        mm.mode = "record"
    m_rep, lg_rep = margins(hf, ci)
    out.update(replacement_margin_mean=float(m_rep.mean()), max_abs_margin_diff=float((m_rep - m_plain).abs().max()),
               max_abs_logit_diff=float((lg_rep - lg_plain).abs().max()), logit_scale=float(lg_plain.abs().max()),
               margins_plain=m_plain.tolist()[:10], margins_replacement=m_rep.tolist()[:10])
    if CF_MODULES:                                 # split exactness on real activations: clean (A) vs patch (B), every layer
        cache_c = [mm.cache for mm in CF_MODULES]
        margins(hf, pi)
        cache_p = [mm.cache for mm in CF_MODULES]
        errs = [split_errors(c[0], c[1], p[0], p[1]) for c, p in zip(cache_c, cache_p)]
        out["split_max_abs_error_per_layer"] = [e[0] for e in errs]
        out["split_max_abs_delta_h_per_layer"] = [e[1] for e in errs]
        out["split_max_rel_error"] = max(e[0] / max(e[1], 1e-30) for e in errs)
        for mm in CF_MODULES:
            mm.mode, mm.cache = "cf", None
    if a.model.startswith("gemma") and a.their_code_check:
        del hf, lm0
        gc.collect()
        torch.cuda.empty_cache()
        hf2 = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
        try:
            hf2 = G._p11_orig_stop(hf2, use_relp_grad=True, use_half_rule=True)
            m2, _ = margins(hf2, ci)
            out["their_stop_nonlinear_grad_on_gemma2"] = dict(ran=True, margin_mean=float(m2.mean()),
                                                              max_abs_margin_diff_vs_plain=float((m2 - m_plain).abs().max()))
        except Exception as e:  # noqa: BLE001
            out["their_stop_nonlinear_grad_on_gemma2"] = dict(ran=False, error=f"{type(e).__name__}: {e}")
    out.update(env_versions())
    (OUT / "verify").mkdir(parents=True, exist_ok=True)
    (OUT / f"verify/fwdcheck_{a.model}_{a.variant}_{a.task}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_ours_fc(a):
    """Secondary: the authors' eval (mean ablation over the patch inputs of the batch) on OUR 40 test pairs, with the node scores of
    'ours' (their code on our 300 discovery pairs); thresholds keep exactly K neurons (relp_xcheck_transluce.cmd_fc, unchanged)."""
    from types import SimpleNamespace
    freeze_parameters()
    stub_env_util()
    their_path()
    import relp_xcheck_transluce as X
    snap = "/opt/dlami/nvme/hf/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f"
    for t in ("simple", "nounpp", "rc", "within_rc"):
        d = OUT / "verify/ours_pairs" / t
        for v in a.variants:
            if not (d / f"nodes_{v}.pt").exists() or (d / f"fc_{v}_test.json").exists():
                continue
            X.cmd_fc(SimpleNamespace(model_dir=snap, manifest=str(MOE / "data/relp_sva/llama31_8b_paper_v1"), task=t, split="test", limit=0,
                                     budgets=[1, 5, 10, 20, 50, 100, 200, 500, 1000], out_dir=str(d), method=v, as_released=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("theirs", "reuse", "export", "ours", "ours-fc", "fwdcheck", "unittest"))
    p.add_argument("--variants", nargs="+", default=["relp_cf", "relp_nohalf"], help="ours-fc")
    p.add_argument("--model", choices=tuple(MODELS), default="llama31_8b")
    p.add_argument("--variant", choices=tuple(VARIANTS), default="relp_cf")
    p.add_argument("--task", default="simple")
    p.add_argument("--stage", choices=("train", "eval"), default="train")
    p.add_argument("--batch-size", type=int, default=0, help="train: --batch_size of their train.py (memory only; 0 = yaml's 10)")
    p.add_argument("--limit", type=int, default=0, help="ours: first N discovery rows (0 = all 300)")
    p.add_argument("--their-code-check", action="store_true", help="fwdcheck (Gemma): also try their own stop_nonlinear_grad")
    a = p.parse_args()
    {"theirs": cmd_theirs, "reuse": cmd_reuse, "export": cmd_export, "ours": cmd_ours, "ours-fc": cmd_ours_fc, "fwdcheck": cmd_fwdcheck,
     "unittest": cmd_unittest}[a.cmd](a)


if __name__ == "__main__":
    main()
