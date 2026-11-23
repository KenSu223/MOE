"""Run the authors' RelP / IG / faithfulness code (github.com/TransluceAI/circuits @ 2d215d4, cloned to /home/ubuntu/ext) on our SVA
pairs, for the numerical cross-check of docs/relp_transluce_check.md (step 2).

Runs in the authors' environment: /home/ubuntu/ext/TransluceAI_circuits/.venv/bin/python (Python 3.12, their uv.lock: torch 2.9.0,
transformers 4.57.3, nnsight 0.3.7). Does not import moetrace. Their files are not edited. One adapter: their submodule loader
(load_saes_and_submodules) accepts only Llama-3.1-8B / Gemma-2 by name; for --use_neurons --use_mlp_acts it builds, per layer,
Submodule("mlp_i", layer.mlp.down_proj, use_input=True) with IdentityDict(intermediate_size). neuron_submodules() builds exactly these
objects for any model with model.model.layers[i].mlp.down_proj and is patched into circuits.evals.nap.

Commands (model = local snapshot dir; examples = our manifest rows in file order):
  nodes   their NAP.train on the discovery rows. --method relp: stop_nonlinear_grad(use_relp_grad, half rule) model, steps = 1
          (pair_combined.sh: "Stop grad + RelP grad (MLP acts)"); --method ig: plain model, steps = 10 ("IG baseline (MLP acts)");
          --method relp_ig: RelP model, steps = 10 ("Stop grad + RelP grad + IG"); --method ig_fixed: their IG formula with every
          alpha in its own trace (patching_effect_ig_fixed; the released multi-invoke version does not interpolate under nnsight 0.3.7). Saves nodes_<method>.pt {mlp_i: [T, I] float32}.
  fc      their inference_faithfulness_and_completeness_with_nodes (eval.py: plain model, mean ablation over the PATCH inputs of the
          evaluated batch) on --split rows (default test), with absolute thresholds chosen so that exactly K nodes are kept for
          K in --budgets. Saves fc_<method>_<split>.json.
  --as-released  keep the released behaviour of their replacement model under their locked transformers 4.57.3: the custom attention
          name "noqk" is not registered in ALL_MASK_ATTENTION_FUNCTIONS, so masking_utils passes attention_mask=None and the replacement
          model runs WITHOUT a causal mask (found 2026-11-22). Default: register "noqk" -> eager_mask before loading (their files unchanged),
          which restores the causal mask; outputs get the suffix "_released" when the flag is set.
  select  their own example selection (load_examples_helper, seed 12, min length only) for one task: train / test rows -> jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path("/home/ubuntu/ext/TransluceAI_circuits")
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
from nnsight import LanguageModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import circuits.evals.nap as nap_mod  # noqa: E402
from circuits.evals.nap import NAP  # noqa: E402
from circuits.tracing.grad import stop_nonlinear_grad  # noqa: E402
from circuits.utils.dictionary_loading_utils import DictionaryStash  # noqa: E402
from circuits.utils.modeling_utils import SparseAct, Submodule  # noqa: E402
from dictionary_learning.dictionary import IdentityDict  # noqa: E402

DTYPE = torch.bfloat16
BATCH = 10   # sva_pair.yaml; --batch-size only bounds memory (NAP averages over all examples)


def neuron_submodules(model, thru_layer=None, separate_by_type=False, include_embed=True, include_attn=True, include_mlp=True,
                      include_resid=True, use_transcoder=False, neurons=False, dtype=torch.float32, device="cpu", module_dims=None,
                      use_mlp_acts=False, width="8x"):
    """= the authors' Llama loader for neurons=True, use_mlp_acts=True, MLP only (dictionary_loading_utils.py:335-361)."""
    assert neurons and use_mlp_acts and include_mlp and not (include_attn or include_resid or include_embed or use_transcoder)
    mlps, dictionaries = [], {}
    for i, layer in enumerate(model.model.layers):
        mlp = Submodule(name=f"mlp_{i}", submodule=layer.mlp.down_proj, use_input=True)
        mlps.append(mlp)
        dictionaries[mlp] = IdentityDict(module_dims["mlp"])
    if separate_by_type:
        return DictionaryStash(None, [], mlps, [], []), dictionaries
    return mlps, dictionaries


nap_mod.load_saes_and_submodules = neuron_submodules


def patching_effect_ig_fixed(clean, patch, model, submodules, dictionaries, metric_fn, steps=10, metric_kwargs=dict(),
                             suffix_length=None):
    """= nap.patching_effect_ig (IG over each layer's own activations, alpha = 0, 1/steps, ..., (steps - 1)/steps from the clean run),
    except that every alpha runs in its own trace. In the locked nnsight 0.3.7, set_activation inside several tracer.invoke() blocks of
    one trace does not reach the forward pass (2026-11-23: metric at alpha 0 / 0.5 / 1 identical), which turns the original into the
    plain gradient at the clean point repeated `steps` times. Identity dictionaries only (neurons), as used here."""
    assert suffix_length is None
    clean_states, patch_states = {}, {}
    with torch.no_grad(), model.trace(clean):
        for sm in submodules:
            clean_states[sm] = sm.get_activation().save()
        m_clean = metric_fn(model, **metric_kwargs).save()
    with torch.no_grad(), model.trace(patch):
        for sm in submodules:
            patch_states[sm] = sm.get_activation().save()
        m_patch = metric_fn(model, **metric_kwargs).save()
    total = (m_patch.value - m_clean.value).detach()
    effects = {}
    for sm in submodules:
        xc, xp = clean_states[sm].value.detach(), patch_states[sm].value.detach()
        gsum = torch.zeros_like(xc, dtype=torch.float32)
        for step in range(steps):
            alpha = step / steps
            f = ((1 - alpha) * xc + alpha * xp).detach().requires_grad_(True)
            with model.trace(clean):
                sm.set_activation(f)
                metric_fn(model, **metric_kwargs).sum().backward()
            gsum += f.grad.float()
        act = gsum / steps * (xp - xc).float()
        effects[sm] = SparseAct(act=act, resc=torch.zeros(*act.shape[:-1], 1, device=act.device))
    return nap_mod.EffectOut(effects, None, None, total)


def margs(**kw):
    """The argument namespace train.py / eval.py build from sweep/fc_evaluation/sva_pair.yaml + pair_combined.sh."""
    a = dict(device="cuda", seed=42, batch_size=10, auc_test_random=False, auc_test_handle_errors="default", auc_test_ablation_type="mean",
             use_transcoder=False, use_neurons=True, nopair=False, nodes_only=False, aggregation="mean", node_threshold=0.2,
             submodule_types=["mlp"], use_mlp_acts=True, width="8x", effect_method="ig", suffix_length=None)
    a.update(kw)
    return SimpleNamespace(**a)


def load_model(model_dir, relp):
    if relp:  # train.py, method nap with --use_stop_grad (lines 98-133)
        hf = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=DTYPE, device_map="auto", attn_implementation="eager")
        tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        tok.pad_token = tok.eos_token
        hf = stop_nonlinear_grad(hf, use_relp_grad=True, use_half_rule=True)
        return LanguageModel(hf, tokenizer=tok, device_map="auto", dispatch=True, attn_implementation="eager", torch_dtype=DTYPE)
    # train.py without --use_stop_grad, and eval.py
    return LanguageModel(model_dir, device_map="auto", dispatch=True, attn_implementation="eager", torch_dtype=DTYPE)


def read_rows(manifest, task, split):
    return [json.loads(x) for x in open(Path(manifest) / task / f"{split}.jsonl")]


def check_rows(model, rows):
    tok = model.tokenizer
    bad = 0
    for r in rows:
        ok = (tok(r["clean_prefix"]).input_ids == r["input_ids"] and tok(r["patch_prefix"]).input_ids == r["reference_ids"]
              and tok(r["clean_answer"]).input_ids[-1] == r["target_id"] and tok(r["patch_answer"]).input_ids[-1] == r["foil_id"])
        bad += not ok
    return bad


def examples_of(rows):
    return [{k: r[k] for k in ("clean_prefix", "clean_answer", "patch_prefix", "patch_answer")} for r in rows]


def method_of(model, n_layers, mode, **kw):
    kw.setdefault("batch_size", BATCH)
    return NAP(model, margs(**kw), mode, n_layers=n_layers, dtype=DTYPE, include_embed=False, parallel_attn=False)


def tag(a):
    return a.method + ("_released" if a.as_released else "")


def cmd_nodes(a):
    relp = a.method in ("relp", "relp_ig")
    steps = 1 if a.method == "relp" else 10
    if a.method == "ig_fixed":
        nap_mod.patching_effect_ig = patching_effect_ig_fixed   # NAP.train looks the effect function up at call time
    model = load_model(a.model_dir, relp)
    n_layers = model.config.num_hidden_layers
    rows = read_rows(a.manifest, a.task, a.split)[: a.limit or None]
    bad = check_rows(model, rows)
    # forward check of the model used for scoring: clean margins of the first 20 rows (compared with our engine's margin_A)
    chk = rows[:20]
    with torch.no_grad(), model.trace([r["clean_prefix"] for r in chk]):
        lg = model.output.logits[:, -1, :].save()
    lg = lg.value.float().cpu()
    margins = [float(lg[i, r["target_id"]] - lg[i, r["foil_id"]]) for i, r in enumerate(chk)]
    m = method_of(model, n_layers, "train")
    t0 = time.time()
    m.train(examples_of(rows), steps=steps)
    sec = time.time() - t0
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nodes = {k: v.act.float().cpu() for k, v in m.nodes.items()}
    torch.save({"nodes": nodes, "rows": [r["row_id"] for r in rows], "method": a.method, "steps": steps}, out / f"nodes_{tag(a)}.pt")
    meta = dict(command=sys.argv, task=a.task, split=a.split, n=len(rows), tokenization_mismatches=bad, method=a.method, steps=steps, as_released=a.as_released,
                forward_check=dict(rows=[r["row_id"] for r in chk], margins=margins),
                seconds=sec, torch=torch.__version__, repo_commit="2d215d4ba016ba8602b69d71fc0f1ad139a427b7",
                adapter="neuron_submodules (= their Llama neuron / MLP-acts loader)")
    (out / f"nodes_{tag(a)}_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def cmd_fc(a):
    model = load_model(a.model_dir, relp=False)
    n_layers = model.config.num_hidden_layers
    rows = read_rows(a.manifest, a.task, a.split)[: a.limit or None]
    bad = check_rows(model, rows)
    m = method_of(model, n_layers, "eval")
    m.submodules = [s for s in m.submodules.mlps]   # = NAP.load's flattening (start_layer 0)
    z = torch.load(Path(a.out_dir) / f"nodes_{tag(a)}.pt", weights_only=False)
    m.nodes = {k: SparseAct(act=v.to(DTYPE).to("cuda"), resc=torch.zeros(v.shape[0], 1, dtype=DTYPE, device="cuda"))
               for k, v in z["nodes"].items()}
    flat = torch.cat([v.abs().flatten() for v in z["nodes"].values()]).sort(descending=True).values
    thr = [float(flat[k]) for k in a.budgets if k < len(flat)]   # keep |score| > thr -> the top K (no ties expected)
    t0 = time.time()
    data = m.inference_faithfulness_and_completeness_with_nodes(examples_of(rows), thr, component="nodes")
    for d, k in zip(data, list(a.budgets) + ["none", "all"]):
        d["budget"] = k
    out = Path(a.out_dir)
    (out / f"fc_{tag(a)}_{a.split}.json").write_text(json.dumps(dict(task=a.task, split=a.split, n=len(rows), tokenization_mismatches=bad,
                                                                     seconds=time.time() - t0, data=data), indent=1))
    print(json.dumps([(d["budget"], d["n_nodes"], round(d["faithfulness"], 4), round(d["completeness"], 4)) for d in data]))


def cmd_select(a):
    from circuits.utils.data_loading_utils import load_examples_helper
    model = LanguageModel(a.model_dir, device_map="cpu", dispatch=False, torch_dtype=DTYPE)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", 300), ("test", 40)):
        ex = load_examples_helper(a.task, str(REPO / f"data/feature_circuits/{a.task}_{split}.json"), n, model,
                                  **({} if split == "train" else dict(use_min_length_only=True, allow_length_mismatch=False)))
        with open(out / f"their_{split}.jsonl", "w") as f:
            for e in ex:
                f.write(json.dumps(e) + "\n")
        print(split, len(ex))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("nodes", "fc", "select"))
    p.add_argument("--model-dir", required=True)
    p.add_argument("--manifest", default="/home/ubuntu/MOE/data/relp_sva/qwen3_4b_paper_v1")
    p.add_argument("--task", required=True)
    p.add_argument("--split", default="discovery")
    p.add_argument("--method", default="relp", choices=("relp", "ig", "relp_ig", "ig_fixed"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--budgets", type=int, nargs="*", default=[1, 5, 10, 50, 100, 200, 500, 1000])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--as-released", action="store_true")
    p.add_argument("--batch-size", type=int, default=10)
    a = p.parse_args()
    global BATCH
    BATCH = a.batch_size
    if not a.as_released:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
        ALL_MASK_ATTENTION_FUNCTIONS.register("noqk", eager_mask)
    {"nodes": cmd_nodes, "fc": cmd_fc, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
