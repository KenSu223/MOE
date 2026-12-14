#!/usr/bin/env python3
"""Phase 11 X2 (agent p11-arora): the original RelP benchmark (Jafari, Eberle, Khakzar, Nanda 2025, arXiv 2508.21258, Table 5) with
RelP and RelP-cf, run with the authors' own code: their TransformerLens fork (github.com/FarnoushRJ/RelP @ 8219d6d, clone in
/home/ubuntu/ext/FarnoushRJ_RelP, used unchanged; environment /home/ubuntu/ext/relp_bench_env/.venv: torch 2.4.1, transformers 4.44.2).

IOI (paper section 5.1 / App. A-B): 100 prompt pairs from the paper's three templates (Table 2; "Then, [B] and [A] went to the [PLACE].
[B] gave a [OBJECT] to"), patch = the subject (S2) and indirect object swapped with every other token kept (as in their
demos/lrp_patching.ipynb: "... Mary gave ..." vs "... John gave ..."); metric L = logit(original target) - logit(patch target) at the
final position of the original prompt. Activation patching (AP): the activation of one component at one (layer, position) of the
original run replaced by the patch run's -> change of L, per prompt. AtP / RelP: gradient (plain / LRP-modified) of L at the original
run x (patch - original activation), summed over the hidden dimension. Components: residual stream (hook_resid_pre), attention output
(hook_attn_out), MLP output (hook_mlp_out). Pearson correlation between AP and the attribution, (a) over the template-mean grids
(layer x position, the three templates' grids concatenated; their notebook averages the batch) and (b) pooled over prompt x layer x
position. Names / places / objects: lists below, filtered to single tokens (with leading space) in each model's tokenizer; template
and words drawn with random.Random(0). Not specified by the paper: name lists, aggregation, dtype (fp32 here except Qwen2-7B: bf16,
fp32 does not fit 24 GB).

Methods
  atp          plain gradient (cfg.use_lrp False)
  relp_readme  their README / notebook usage: cfg.use_lrp = True and cfg.LRP_rules set AFTER from_pretrained. The fork picks the
               activation function (ModifiedAct = Identity-rule) when the MLP is constructed, so this usage applies the LN-rule and the
               Half-rule but NOT the Identity-rule (GELU / SiLU keep their true gradient)
  relp         paper Table 4: LN-rule, Identity-rule (activation re-selected after setting cfg.use_lrp), 0-rule, Half-rule on gated MLPs
  relp_cf      relp with the half rule on act(gate x) * (W_in x) replaced by the counterfactual split (d/da := (b + b')/2,
               d/db := (a + a')/2, a', b' from the patch run at the same layer and position); differs from relp only in gated MLPs
  eapig2       EAP-IG (Hanna et al.; IG over the inputs, standard form) with 2 steps: plain gradients at the input embeddings
               interpolated original -> patch at alpha = 0.25 and 0.75 (midpoints), averaged, x (patch - original activation); for
               comparison with Li & Subramani 2026 (EAP-IG vs RelP agreement with activation patching)

SVA early-site check (sva): the authors' SVA pairs (TransluceAI data/feature_circuits <task>_train.json; clean / patch prefixes differ
in the subject's number), up to --n pairs of the most common equal token length with single-token answers; L = logit(clean answer) -
logit(patch answer) at the clean run; AP and attributions on hook_mlp_out at every (layer, position) (patch -> clean); per method the
rank of the layer-0 MLP at the changed (subject) token among all (layer, position) MLP units by |mean|, its mean score / mean AP.

Commands: ioi --model <key> | sva --model <key> --task simple|nounpp. Output: results/relp_p11/bench/<cmd>_<model>[_<task>].{json,npz}."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

MOE = Path("/home/ubuntu/MOE")
OUT = MOE / "results/relp_p11/bench"
TC = Path("/home/ubuntu/ext/TransluceAI_circuits")
MODELS = {"gpt2": ("gpt2-small", torch.float32), "pythia410m": ("EleutherAI/pythia-410m", torch.float32),
          "qwen2_0p5b": ("Qwen/Qwen2-0.5B", torch.float32), "qwen2_7b": ("Qwen/Qwen2-7B", torch.bfloat16),
          "gemma2_2b": ("google/gemma-2-2b", torch.float32)}
TEMPLATES = ["Then, {B} and {A} went to the {PLACE}. {S} gave a {OBJECT} to",
             "When, {B} and {A} went to the {PLACE}. {S} gave a {OBJECT} to",
             "After {B} and {A} went to the {PLACE}, {S} gave a {OBJECT} to"]
NAMES = ["Mary", "John", "Tom", "James", "Dan", "Sid", "Martin", "Amy", "Michael", "Sarah", "David", "Lisa", "Robert", "Emma", "Paul",
         "Anna", "Mark", "Laura", "Peter", "Kate", "George", "Alice", "Jack", "Rose", "Henry", "Grace", "Chris", "Helen", "Steve", "Jane",
         "Frank", "Ruth", "Brian", "Julia", "Kevin", "Linda", "Eric", "Susan", "Adam", "Karen"]
PLACES = ["store", "park", "school", "office", "garden", "house", "station", "hospital", "restaurant", "church", "beach", "market"]
OBJECTS = ["ring", "bag", "ball", "book", "drink", "apple", "letter", "gift", "kiss", "bone", "computer", "snack"]
COMPONENTS = ("resid_pre", "attn_out", "mlp_out")
METHODS = ("atp", "relp_readme", "relp", "relp_cf", "eapig2")
IG_ALPHAS = (0.25, 0.75)
STATE = {"mode": None, "cache": {}, "partner": None}
# The metric reads only the final position. Slicing the final normalised residual to the last position before the unembedding gives
# identical metric values and gradients, and avoids [rows, T, vocab] logits (Gemma-2: 256k vocabulary; final softcap is elementwise).
LAST = ("ln_final.hook_normalized", lambda act, hook: act[:, -1:, :])
DEV = os.environ.get("BENCH_DEVICE", "cuda")


class CfMult(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, ap, bp):
        ctx.save_for_backward(a, b, ap, bp)
        return a * b

    @staticmethod
    def backward(ctx, g):
        a, b, ap, bp = ctx.saved_tensors
        return g * ((b + bp) / 2), g * ((a + ap) / 2), None, None


def install_cf():
    """Wrap their GatedMLP.forward (unchanged otherwise) so that, when STATE['mode'] is 'record' / 'cf', the gated product uses the
    counterfactual split with the patch run's (act(pre), pre_linear) cached per layer."""
    from transformer_lens.components.mlps import gated_mlp as GM
    from transformer_lens.utilities.addmm import batch_addmm
    orig = GM.GatedMLP.forward

    def forward(self, x):
        if STATE["mode"] not in ("record", "cf") or (self.cfg.is_layer_norm_activation() and self.hook_mid is not None and self.ln is not None):
            return orig(self, x)
        pre_act = self.hook_pre(torch.matmul(x, self.W_gate))
        pre_linear = self.hook_pre_linear(torch.matmul(x, self.W_in))
        a = self.act_fn(pre_act)
        key = id(self)
        if STATE["mode"] == "record":
            STATE["cache"][key] = (a.detach(), pre_linear.detach())
            gate_out = a * pre_linear
        else:
            ap, bp = STATE["partner"][key]
            gate_out = CfMult.apply(a, pre_linear, ap, bp) if torch.is_grad_enabled() else a * pre_linear
        post_act = self.hook_post(gate_out + self.b_in)
        return batch_addmm(self.b_out, self.W_out, post_act)
    GM.GatedMLP.forward = forward


def load(key, method):
    import transformer_lens
    name, dtype = MODELS[key]
    m = transformer_lens.HookedTransformer.from_pretrained(name, dtype=dtype, device=DEV)
    m.requires_grad_(False)
    if method in ("relp_readme", "relp", "relp_cf"):        # atp / eapig2: plain model
        m.cfg.use_lrp = True
        m.cfg.LRP_rules = ["LN-rule", "Identity-rule", "Half-rule"]
        if method in ("relp", "relp_cf"):
            for b in m.blocks:
                b.mlp.select_activation_function()        # applies the Identity-rule (ModifiedAct) as the paper's Table 4 states
    return m


def single(tok, w):
    return len(tok(" " + w, add_special_tokens=False)["input_ids"]) == 1


def ioi_pairs(m, n=100, seed=0):
    tok = m.tokenizer
    names = [x for x in NAMES if single(tok, x)]
    places = [x for x in PLACES if single(tok, x)]
    objs = [x for x in OBJECTS if single(tok, x)]
    rng = random.Random(seed)
    out = []
    for i in range(n):
        t = rng.randrange(3)
        A, B = rng.sample(names, 2)
        pl, ob = rng.choice(places), rng.choice(objs)
        orig = TEMPLATES[t].format(A=A, B=B, S=B, PLACE=pl, OBJECT=ob)
        patch = TEMPLATES[t].format(A=A, B=B, S=A, PLACE=pl, OBJECT=ob)
        out.append(dict(template=t, orig=orig, patch=patch, target=" " + A, foil=" " + B))
    return out, dict(names=names, places=places, objects=objs)


def hook_names(m, comps):
    return [f"blocks.{l}.hook_{c}" for c in comps for l in range(m.cfg.n_layers)]


def attributions(m, method, toks_o, toks_p, tgt, foil, comps):
    """per-prompt attribution [len(comps), L, T, n] of L = logit(tgt) - logit(foil) at the original run."""
    names = hook_names(m, comps)
    emb_names = ["hook_embed"] + (["hook_pos_embed"] if m.cfg.positional_embedding_type == "standard" else [])
    with torch.no_grad():
        _, cache_p = m.run_with_cache(toks_p, names_filter=lambda nm: nm in names or nm in emb_names)
        _, cache_o = m.run_with_cache(toks_o, names_filter=lambda nm: nm in names)
        if method == "relp_cf":
            STATE["mode"], STATE["cache"] = "record", {}
            m(toks_p)
            STATE["partner"], STATE["mode"] = STATE["cache"], "cf"
    alphas = IG_ALPHAS if method == "eapig2" else (0.0,)
    gsum = {}
    for alpha in alphas:
        grads = {}

        def fwd(act, hook):
            act.register_hook(lambda g, nm=hook.name: grads.__setitem__(nm, g.detach().float()))
            return act

        def emb(act, hook, alpha=alpha):
            x = act if alpha == 0.0 else act + alpha * (cache_p[hook.name] - act)
            return x.detach().requires_grad_(True)
        hooks = [(nm, fwd) for nm in names] + [(nm, emb) for nm in emb_names] + [LAST]
        with torch.enable_grad():
            logits = m.run_with_hooks(toks_o, fwd_hooks=hooks)
            lg = logits[:, -1, :].float()
            Lv = lg.gather(1, tgt[:, None]) - lg.gather(1, foil[:, None])
            Lv.sum().backward()
        for k, v in grads.items():
            gsum[k] = v / len(alphas) if k not in gsum else gsum[k] + v / len(alphas)
        del logits
    STATE["mode"], STATE["partner"] = None, None
    L, T, n = m.cfg.n_layers, toks_o.shape[1], toks_o.shape[0]
    out = np.zeros((len(comps), L, T, n), dtype=np.float64)
    for ci, c in enumerate(comps):
        for l in range(L):
            nm = f"blocks.{l}.hook_{c}"
            d = (cache_p[nm].float() - cache_o[nm].float())
            out[ci, l] = (gsum[nm] * d).sum(-1).T.double().cpu().numpy()
    return out, None


def act_patch(m, toks_o, toks_p, tgt, foil, comps, max_rows=600):
    """per-prompt AP effect [len(comps), L, T, n]: L(original with (component, layer, position) from the patch run) - L(original)."""
    L, T, n = m.cfg.n_layers, toks_o.shape[1], toks_o.shape[0]
    names = hook_names(m, comps)
    with torch.no_grad():
        _, cache_p = m.run_with_cache(toks_p, names_filter=lambda nm: nm in names)
        lg = m.run_with_hooks(toks_o, fwd_hooks=[LAST])[:, -1, :].float()
        base = (lg.gather(1, tgt[:, None]) - lg.gather(1, foil[:, None])).squeeze(1)
        out = np.zeros((len(comps), L, T, n), dtype=np.float64)
        # TransformerLens returns logits at every position: bound the rows so that the logits stay <= ~1.5 GB (Gemma-2: 256k vocabulary)
        max_rows = max(n, min(max_rows, int(4e8 / (m.cfg.d_vocab * 4))))     # last-position logits only (LAST); bounded anyway
        per = max(1, max_rows // n)
        for ci, c in enumerate(comps):
            for l in range(L):
                nm = f"blocks.{l}.hook_{c}"
                src = cache_p[nm]
                for p0 in range(0, T, per):
                    ps = list(range(p0, min(T, p0 + per)))
                    rows = toks_o.repeat(len(ps), 1)

                    def hk(act, hook, ps=ps):
                        for j, p in enumerate(ps):
                            act[j * n:(j + 1) * n, p] = src[:, p]
                        return act
                    lg2 = m.run_with_hooks(rows, fwd_hooks=[(nm, hk), LAST])[:, -1, :].float()
                    eff = (lg2.gather(1, tgt.repeat(len(ps))[:, None]) - lg2.gather(1, foil.repeat(len(ps))[:, None])).squeeze(1)
                    eff = (eff.view(len(ps), n) - base[None]).double().cpu().numpy()
                    for j, p in enumerate(ps):
                        out[ci, l, p] = eff[j]
    return out, base.double().cpu().numpy()


def pearson(x, y):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    return float(np.corrcoef(x, y)[0, 1])


def run_methods(key, groups, comps, gated):
    """groups: list of (toks_o, toks_p, tgt, foil, meta). Returns AP and attributions per group."""
    res = {"ap": [], "base": []}
    m = load(key, "atp")
    for g in groups:
        ap, base = act_patch(m, *g[:4], comps)
        res["ap"].append(ap)
        res["base"].append(base)
    del m
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    for meth in METHODS:
        if meth == "relp_cf" and not gated:
            continue
        m = load(key, meth)
        res[meth] = [attributions(m, meth, *g[:4], comps)[0] for g in groups]
        del m
        gc.collect()
        torch.cuda.empty_cache()
    return res


def cmd_ioi(a):
    install_cf()
    m0 = load(a.model, "atp")
    pairs, words = ioi_pairs(m0, a.n)
    gated = m0.cfg.gated_mlp
    tok = m0.tokenizer
    groups = []
    for t in range(3):
        P = [p for p in pairs if p["template"] == t]
        if not P:
            continue
        to, tp = m0.to_tokens([p["orig"] for p in P]), m0.to_tokens([p["patch"] for p in P])
        assert to.shape == tp.shape and (to != tp).sum(1).eq(1).all(), "pairs must differ in exactly one token"
        tg = torch.tensor([tok(p["target"], add_special_tokens=False)["input_ids"][0] for p in P], device=DEV)
        fo = torch.tensor([tok(p["foil"], add_special_tokens=False)["input_ids"][0] for p in P], device=DEV)
        groups.append((to, tp, tg, fo, dict(template=t, n=len(P), T=int(to.shape[1]))))
    del m0
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    t0 = time.time()
    res = run_methods(a.model, groups, COMPONENTS, gated)
    out = dict(model=a.model, hf=MODELS[a.model][0], dtype=str(MODELS[a.model][1]), n=a.n, gated_mlp=bool(gated), words=words,
               groups=[g[4] for g in groups], seconds=time.time() - t0, clean_margin_mean=float(np.mean(np.concatenate(res["base"]))),
               pearson={}, versions=dict(torch=torch.__version__, transformers=__import__("transformers").__version__))
    for meth in METHODS:
        if meth not in res:
            continue
        for ci, c in enumerate(COMPONENTS):
            grid_ap = np.concatenate([x[ci].mean(-1).ravel() for x in res["ap"]])
            grid_at = np.concatenate([x[ci].mean(-1).ravel() for x in res[meth]])
            pool_ap = np.concatenate([x[ci].ravel() for x in res["ap"]])
            pool_at = np.concatenate([x[ci].ravel() for x in res[meth]])
            out["pearson"][f"{meth}/{c}"] = dict(template_mean_grid=pearson(grid_ap, grid_at), pooled=pearson(pool_ap, pool_at))
    # layer-0 MLP at the changed name token (S2): AP vs each method, per template (template means) and ranks among the MLP grid
    out["mlp0_s2"] = {}
    ci = COMPONENTS.index("mlp_out")
    for gi, g in enumerate(groups):
        p = int((g[0] != g[1]).nonzero()[0, 1])
        ap = res["ap"][gi][ci].mean(-1)
        order = lambda x: np.argsort(-np.abs(x.ravel()), kind="stable")  # noqa: E731
        rk = lambda x: int(np.where(order(x) == p)[0][0]) + 1           # noqa: E731  (layer 0 -> flat index p)
        r = dict(template=g[4]["template"], s2_position=p, ap=float(ap[0, p]), ap_rank=rk(ap))
        for meth in METHODS:
            if meth in res:
                x = res[meth][gi][ci].mean(-1)
                r[meth] = float(x[0, p])
                r[meth + "_rank"] = rk(x)
        out["mlp0_s2"][str(g[4]["template"])] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ioi_{a.model}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(OUT / f"ioi_{a.model}.npz", **{f"{k}_{i}": v for k, vs in res.items() for i, v in enumerate(vs)})
    print(json.dumps(out["pearson"], indent=1))


def sva_pairs(m, task, n):
    tok = m.tokenizer
    rows = [json.loads(x) for x in open(TC / f"data/feature_circuits/{task}_train.json")]
    random.Random(12).shuffle(rows)
    keep = []
    for r in rows:
        to, tp = m.to_tokens(r["clean_prefix"])[0], m.to_tokens(r["patch_prefix"])[0]
        ca, pa = tok(r["clean_answer"], add_special_tokens=False)["input_ids"], tok(r["patch_answer"], add_special_tokens=False)["input_ids"]
        if len(to) != len(tp) or len(ca) != 1 or len(pa) != 1:
            continue
        keep.append((len(to), r, ca[0], pa[0]))
    from collections import Counter
    T = Counter(k[0] for k in keep).most_common(1)[0][0]
    keep = [k for k in keep if k[0] == T][:n]
    to = m.to_tokens([k[1]["clean_prefix"] for k in keep])
    tp = m.to_tokens([k[1]["patch_prefix"] for k in keep])
    tg = torch.tensor([k[2] for k in keep], device=DEV)
    fo = torch.tensor([k[3] for k in keep], device=DEV)
    return to, tp, tg, fo, T


def cmd_sva(a):
    install_cf()
    m0 = load(a.model, "atp")
    gated = m0.cfg.gated_mlp
    to, tp, tg, fo, T = sva_pairs(m0, a.task, a.n)
    changed = sorted(set((to != tp).nonzero()[:, 1].tolist()))
    del m0
    torch.cuda.empty_cache()
    res = run_methods(a.model, [(to, tp, tg, fo, {})], ("mlp_out",), gated)
    ap = res["ap"][0][0].mean(-1)                                     # [L, T] mean AP of the MLP output
    out = dict(model=a.model, task=a.task, n=int(to.shape[0]), T=int(T), changed_positions=changed, gated_mlp=bool(gated),
               clean_margin_mean=float(np.mean(res["base"][0])), units={})
    p = changed[0]

    def rank(x, l, pos):
        order = np.argsort(-np.abs(x.ravel()), kind="stable")
        return int(np.where(order == l * x.shape[1] + pos)[0][0]) + 1
    out["units"]["ap"] = dict(L0_changed=float(ap[0, p]), rank_L0_changed=rank(ap, 0, p), top1=str(np.unravel_index(np.argmax(np.abs(ap)), ap.shape)),
                              L0_changed_over_clean_margin=float(ap[0, p] / res["base"][0].mean()))
    for meth in METHODS:
        if meth not in res:
            continue
        x = res[meth][0][0].mean(-1)
        out["units"][meth] = dict(L0_changed=float(x[0, p]), ratio_to_ap=float(x[0, p] / ap[0, p]), rank_L0_changed=rank(x, 0, p),
                                  top1=str(np.unravel_index(np.argmax(np.abs(x)), x.shape)), pearson_mlp_grid=pearson(ap, x),
                                  layers0_2_sum_ratio=float(x[:3].sum() / ap[:3].sum()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"sva_{a.model}_{a.task}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(OUT / f"sva_{a.model}_{a.task}.npz", ap=res["ap"][0], **{m_: res[m_][0] for m_ in METHODS if m_ in res})
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("ioi", "sva"))
    p.add_argument("--model", choices=tuple(MODELS), required=True)
    p.add_argument("--task", default="simple")
    p.add_argument("--n", type=int, default=100)
    a = p.parse_args()
    os.environ.setdefault("WANDB_MODE", "disabled")
    {"ioi": cmd_ioi, "sva": cmd_sva}[a.cmd](a)


if __name__ == "__main__":
    main()
