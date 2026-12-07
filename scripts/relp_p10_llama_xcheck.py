#!/usr/bin/env python3
"""Phase 10 X5 (p10-llama), part 2: the RelP authors' code (github.com/TransluceAI/circuits @ 2d215d4, read-only clone in
/home/ubuntu/ext/TransluceAI_circuits) on THEIR model, Llama-3.1-8B (base). Runs in their environment:
/home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python (torch 2.9.0, transformers 4.57.3, nnsight 0.3.7).

Commands
  alias    build the Hugging Face cache alias results/relp_xcheck/llama31_8b/hf_alias/hub/models--meta-llama--Llama-3.1-8B
           (refs/main + a snapshot symlink to the NousResearch snapshot, whose files = meta-llama's; plan 11.2). With
           HF_HUB_CACHE=<alias>/hub and HF_HUB_OFFLINE=1 their scripts load "meta-llama/Llama-3.1-8B" by its own name, so
           every name-keyed constant of theirs (layers, thresholds, the Llama neuron loader) applies unchanged. Symlinks only
           (root disk); no file on the NVMe.
  theirs   (i) their pipeline as the paper ran it: scripts/fc_evals/pair_combined.sh's run_experiment = `python scripts/train.py
           <base args> <extra>` then `python scripts/eval.py <base args> <extra>`, with base args = --config
           sweep/fc_evaluation/sva_pair.yaml --method nap --num_train_examples 300 --model meta-llama/Llama-3.1-8B --force_eval
           --dataset <task> --save_path <out>. Their train.py / eval.py run unchanged (runpy, cwd = their repo); their own example
           selection (seed 12, min length only; 300 train / 40 test) and their thresholds (0 + logspace(-6, 0, 30), inf, -1).
           --variant:
             relp_released  "Stop grad + RelP grad (MLP acts)" (--steps 1 --use_stop_grad --use_relp_grad --use_neurons
                            --use_mlp_acts) exactly as released: under transformers 4.57.3 the replacement model's custom attention
                            "noqk" has no registered mask function -> attention_mask = None -> NO causal mask (docs/relp_transluce_check.md 2b)
             relp_fixed     the same with ALL_MASK_ATTENTION_FUNCTIONS.register("noqk", eager_mask) before loading (mask restored)
             ig_released    "IG baseline (MLP acts)" (--steps 10 --use_neurons --use_mlp_acts --disable_stop_grad) as released: under
                            nnsight 0.3.7 the 10 alphas (one tracer.invoke each) are not applied -> plain gradient (2d.1)
             ig_fixed       the same with nap.patching_effect_ig replaced by the same formula with the interpolation applied
                            (patching_effect_ig_fixed_batched: all alphas stacked as one batch of the same trace; = the per-alpha
                            traces of scripts/relp_xcheck_transluce.py's ig_fixed, see `selftest`)
             relp_ig_released / relp_ig_fixed  "Stop grad + RelP grad + IG" (--steps 10 on the replacement model): released = no
                            mask and no interpolation; fixed = mask restored + interpolation applied
           --stage train | eval | both.
  ours     (ii) their code on OUR SVA pairs (data/relp_sva/llama31_8b_paper_v1): scripts/relp_xcheck_transluce.py (the Qwen3-4B
           cross-check driver, imported unchanged) nodes / fc, with the memory adaptation below and the batched ig_fixed.
  export   CPU: their train.pt (pickled SparseAct) -> nodes_export.pt (plain tensors + their examples) for the analysis.
  selftest patching_effect_ig_fixed_batched = the driver's per-alpha patching_effect_ig_fixed (a few pairs, layers 0 / 15 / 31).

Loading (theirs, eval): TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1, because their eval.py's torch.load(train.pt) fails under their locked torch
2.9.0 (default weights_only=True; train.pt holds pickled SparseAct objects).

Memory adaptation (all commands): every model returned by transformers' from_pretrained gets requires_grad_(False) on its
parameters. Their attributions take gradients w.r.t. activations only (f.act.grad); with 8B parameters the default parameter
gradients (16 GB in bf16) do not fit next to the weights on a 24 GB A10G. No computed quantity changes.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
from functools import partial
from pathlib import Path

MOE = Path("/home/ubuntu/MOE")
REPO = Path("/home/ubuntu/ext/TransluceAI_circuits")
SNAP = Path("/opt/dlami/nvme/hf/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f")
REV = SNAP.name
OUT = MOE / "results/relp_xcheck/llama31_8b"
ALIAS = OUT / "hf_alias/hub"
MODEL = "meta-llama/Llama-3.1-8B"
VARIANTS = {
    "relp_released": ("--steps 1 --use_stop_grad --use_relp_grad --use_neurons --use_mlp_acts", False, False),
    "relp_fixed": ("--steps 1 --use_stop_grad --use_relp_grad --use_neurons --use_mlp_acts", True, False),
    "ig_released": ("--steps 10 --use_neurons --use_mlp_acts --disable_stop_grad", False, False),
    "ig_fixed": ("--steps 10 --use_neurons --use_mlp_acts --disable_stop_grad", False, True),
    "relp_ig_released": ("--steps 10 --use_stop_grad --use_relp_grad --use_neurons --use_mlp_acts", False, False),
    "relp_ig_fixed": ("--steps 10 --use_stop_grad --use_relp_grad --use_neurons --use_mlp_acts", True, True),
}


def build_alias():
    d = ALIAS / "models--meta-llama--Llama-3.1-8B"
    (d / "refs").mkdir(parents=True, exist_ok=True)
    (d / "snapshots").mkdir(parents=True, exist_ok=True)
    (d / "refs/main").write_text(REV)
    link = d / "snapshots" / REV
    if not link.exists():
        link.symlink_to(SNAP, target_is_directory=True)
    assert (link / "config.json").exists() and (link / "model-00004-of-00004.safetensors").exists()
    print(f"alias ready: {d} -> {SNAP}")


def stub_env_util():
    """Their lib/util/subject.py imports env_util.ENV, whose import requires a .env file (their .env.template: API keys, HF token)
    found by walking up from lib/env_util. Their repository stays read-only, so the package is replaced by a stub whose ENV has
    every field None (= an empty .env). ENV is used only for HF_TOKEN in util.subject.Subject (not on the NAP / eval path)."""
    import types
    fields = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN", "TOGETHER_API_KEY", "PERPLEXITY_API_KEY", "MORPH_API_KEY",
              "PG_USER", "PG_PASSWORD", "PG_HOST", "PG_PORT", "PG_DATABASE", "DOCENT_PG_USER", "DOCENT_PG_PASSWORD",
              "DOCENT_PG_HOST", "DOCENT_PG_PORT", "DOCENT_PG_DATABASE", "LLM_CACHE_PATH", "INSPECT_EXPERIMENT_CACHE_PATH",
              "EVAL_LOGS_DIR", "ENV_TYPE")
    mod = types.ModuleType("env_util")
    mod.ENV = types.SimpleNamespace(**{f: None for f in fields})
    sys.modules["env_util"] = mod


def use_alias():
    os.environ["HF_HUB_CACHE"] = str(ALIAS)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # transformers 4.57.3 AutoTokenizer calls huggingface_hub.model_info(repo id) online (mistral-regex check: is the model's
    # base_model tag mistralai?) even in offline mode. Answer it offline for this repo: no mistralai base model tag.
    import types
    import huggingface_hub
    orig = huggingface_hub.model_info

    def model_info(repo_id, *a, **kw):
        if repo_id == MODEL:
            return types.SimpleNamespace(tags=[], id=MODEL)
        return orig(repo_id, *a, **kw)
    huggingface_hub.model_info = model_info


def freeze_parameters():
    """Memory only: parameters of every from_pretrained model get requires_grad = False (module docstring)."""
    from transformers.modeling_utils import PreTrainedModel
    orig = PreTrainedModel.from_pretrained.__func__

    def from_pretrained(cls, *a, **kw):
        m = orig(cls, *a, **kw)
        m.requires_grad_(False)
        return m
    PreTrainedModel.from_pretrained = classmethod(from_pretrained)


def restore_causal_mask():
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
    ALL_MASK_ATTENTION_FUNCTIONS.register("noqk", eager_mask)


def patching_effect_ig_fixed_batched(clean, patch, model, submodules, dictionaries, metric_fn, steps=10, metric_kwargs=dict(),
                                     suffix_length=None):
    """= circuits.evals.nap.patching_effect_ig (IG over each submodule's own activation; alpha = 0, 1/steps, ..., (steps-1)/steps
    from the clean run; other layers on the clean input; effect = mean gradient x (patch - clean)), with the interpolation
    actually applied: the `steps` interpolated activations are stacked along the batch of ONE trace of the repeated clean inputs
    (the released version puts each alpha in its own tracer.invoke, which nnsight 0.3.7 does not apply). Identity dictionaries
    (neurons) only; equal-length prompts (their SVA selection and our manifests). Same values as the per-alpha traces of
    scripts/relp_xcheck_transluce.patching_effect_ig_fixed (selftest)."""
    import torch
    from circuits.evals.nap import EffectOut
    from circuits.utils.modeling_utils import SparseAct
    from dictionary_learning.dictionary import IdentityDict
    assert suffix_length is None and all(isinstance(dictionaries[s], IdentityDict) for s in submodules)
    assert isinstance(metric_fn, partial) and not metric_kwargs
    clean_states, patch_states = {}, {}
    with torch.no_grad(), model.trace(clean):
        for sm in submodules:
            clean_states[sm] = sm.get_activation().save()
        m_clean = metric_fn(model).save()
    with torch.no_grad(), model.trace(patch):
        for sm in submodules:
            patch_states[sm] = sm.get_activation().save()
        m_patch = metric_fn(model).save()
    total = (m_patch.value - m_clean.value).detach()
    B = len(clean)
    rep = list(clean) * steps                                                    # alpha-major
    metric_rep = partial(metric_fn.func, *metric_fn.args,
                         **{k: (v.repeat(steps) if torch.is_tensor(v) else v) for k, v in metric_fn.keywords.items()})
    effects = {}
    for sm in submodules:
        xc, xp = clean_states[sm].value.detach(), patch_states[sm].value.detach()
        assert xc.shape == xp.shape and xc.shape[0] == B
        alphas = torch.arange(steps, device=xc.device, dtype=torch.float32) / steps
        f = torch.cat([((1 - a) * xc + a * xp) for a in alphas.tolist()]).detach().requires_grad_(True)
        with model.trace(rep):
            sm.set_activation(f)
            metric_rep(model).sum().backward()
        g = f.grad.float().view(steps, *xc.shape).mean(0)
        act = g * (xp - xc).float()
        effects[sm] = SparseAct(act=act, resc=torch.zeros(*act.shape[:-1], 1, device=act.device))
    return EffectOut(effects, None, None, total)


def cmd_theirs(a):
    extra, fix_mask, fix_ig = VARIANTS[a.variant]
    # Their eval.py (NAP.load: torch.load(train.pt) without weights_only) cannot read their own train.pt under their locked
    # torch 2.9.0, whose default is weights_only=True (pickled SparseAct objects). torch's documented override for files one
    # trusts (here: written by their train.py in the step before) restores the pre-2.6 default. Environment only; no code change.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    use_alias()
    stub_env_util()
    freeze_parameters()
    if fix_mask:
        restore_causal_mask()
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts"))
    os.chdir(REPO)
    if fix_ig:
        import circuits.evals.nap as nap_mod
        nap_mod.patching_effect_ig = patching_effect_ig_fixed_batched     # NAP.train looks it up at call time
    save = OUT / "theirs" / a.variant / a.task
    base = ["--config", "sweep/fc_evaluation/sva_pair.yaml", "--method", "nap", "--num_train_examples", "300", "--model", MODEL,
            "--force_eval", "--dataset", a.task, "--save_path", str(save)]
    if a.batch_size:
        base += ["--batch_size", str(a.batch_size)]
    args = base + extra.split()
    meta = dict(variant=a.variant, task=a.task, args=args, causal_mask_restored=fix_mask, interpolation_applied=fix_ig,
                parameters_frozen_for_memory=True, repo_commit="2d215d4ba016ba8602b69d71fc0f1ad139a427b7")
    for stage in (("train", "eval") if a.stage == "both" else (a.stage,)):
        t0 = time.time()
        sys.argv = [f"scripts/{stage}.py"] + args
        print(f"[p10-llama] {a.variant} {a.task} {stage}: {' '.join(sys.argv)}", flush=True)
        runpy.run_path(str(REPO / "scripts" / f"{stage}.py"), run_name="__main__")
        meta[f"{stage}_seconds"] = round(time.time() - t0, 1)
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    import torch
    import transformers
    import nnsight
    meta.update(torch=torch.__version__, transformers=transformers.__version__, nnsight=nnsight.__version__)
    save.mkdir(parents=True, exist_ok=True)
    (save / f"p10_meta_{a.stage}.json").write_text(json.dumps(meta, indent=1))


def cmd_export(a):
    """CPU, their environment: train.pt (pickled SparseAct objects) -> nodes_export.pt with plain tensors {mlp_i: [T, I] float32}
    and their selected examples, so that the analysis (.venv-analysis, no circuits package) can read it."""
    import torch
    stub_env_util()
    sys.path.insert(0, str(REPO))
    for f in sorted((OUT / "theirs").glob(f"{a.variant}/{a.task}/*/train.pt")):
        z = torch.load(f, map_location="cpu", weights_only=False)
        nodes = {k: v.act.float().cpu() for k, v in z["nodes"].items() if k.startswith("mlp_")}
        dst = f.parent.parent / "nodes_export.pt"
        torch.save({"nodes": nodes, "examples": z["examples"], "source": str(f)}, dst)
        print("exported", dst, len(nodes), "layers", len(z["examples"]), "examples")


def driver():
    sys.path.insert(0, str(MOE / "scripts"))
    import relp_xcheck_transluce as X
    X.patching_effect_ig_fixed = patching_effect_ig_fixed_batched                # cmd_nodes installs it for --method ig_fixed
    return X


def cmd_ours(rest):
    freeze_parameters()
    X = driver()
    sys.argv = ["relp_xcheck_transluce.py"] + rest
    X.main()


def cmd_selftest(a):
    import torch
    freeze_parameters()
    restore_causal_mask()
    X = driver()
    import circuits.evals.nap as nap_mod
    from circuits.evals.base import logit_difference_metric_fn
    model = X.load_model(str(SNAP), relp=False)
    rows = X.read_rows(MOE / "data/relp_sva/llama31_8b_paper_v1", a.task, "discovery")[: a.rows]
    tok = model.tokenizer
    clean = [r["clean_prefix"] for r in rows]
    patch = [r["patch_prefix"] for r in rows]
    ca = torch.tensor([tok(r["clean_answer"]).input_ids[-1] for r in rows], device="cuda")
    pa = torch.tensor([tok(r["patch_answer"]).input_ids[-1] for r in rows], device="cuda")
    mf = partial(logit_difference_metric_fn, patch_answer_idxs=pa, clean_answer_idxs=ca)
    m = X.method_of(model, model.config.num_hidden_layers, "train")
    subs = [m.submodules.mlps[i] for i in (0, 15, 31)]
    import importlib
    Xorig = importlib.reload(X)                                                  # the driver's own per-alpha version
    t0 = time.time()
    per_alpha = Xorig.patching_effect_ig_fixed(clean, patch, model, subs, m.dictionaries, mf, steps=10)
    t1 = time.time()
    batched = patching_effect_ig_fixed_batched(clean, patch, model, subs, m.dictionaries, mf, steps=10)
    t2 = time.time()
    rel = nap_mod.patching_effect_ig(clean, patch, model, subs, m.dictionaries, mf, steps=10)      # released (multi-invoke)
    out = {"rows": len(rows), "task": a.task, "seconds_per_alpha": round(t1 - t0, 1), "seconds_batched": round(t2 - t1, 1)}
    for sm in subs:
        x, y, z = per_alpha.effects[sm].act.float(), batched.effects[sm].act.float(), rel.effects[sm].act.float()
        out[sm.name] = {"sum_per_alpha": float(x.sum()), "sum_batched": float(y.sum()), "sum_released": float(z.sum()),
                        "max_abs_diff_batched": float((x - y).abs().max()), "max_abs": float(x.abs().max()),
                        "rel_l2_batched": float((x - y).norm() / x.norm())}
    out["total_effect"] = float(per_alpha.total_effect.float().mean())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"selftest_igfixed_{a.task}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    if sys.argv[1:2] == ["ours"]:                       # everything after 'ours' goes to the driver unchanged
        return cmd_ours(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("alias", "theirs", "ours", "selftest", "export"))
    p.add_argument("--variant", choices=tuple(VARIANTS), default="relp_fixed")
    p.add_argument("--task", default="simple")
    p.add_argument("--stage", choices=("train", "eval", "both"), default="both")
    p.add_argument("--batch-size", type=int, default=0, help="theirs: --batch_size for train.py (memory only; 0 = their yaml's 10)")
    p.add_argument("--rows", type=int, default=6, help="selftest: pairs")
    a = p.parse_args()
    if a.cmd == "alias":
        return build_alias()
    if a.cmd == "theirs":
        return cmd_theirs(a)
    if a.cmd == "export":
        return cmd_export(a)
    return cmd_selftest(a)


if __name__ == "__main__":
    main()
