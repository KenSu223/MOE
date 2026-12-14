#!/usr/bin/env python3
"""Phase 11 X1 diagnosis (agent p11-arora, coordinator request 2026-12-13): the SAME neuron sets as the formal runs (their train.pt node
scores, their 40 test pairs per task), evaluated under several tests and two orderings, with the authors' own run_with_ablations
(circuits/evals/base.py) so that the intervention code is theirs. Runs in the authors' environment.

Selection (their default, primary): their eval keeps a node when |mean score| > threshold (`self.nodes[...].abs() > threshold`), i.e.
the top K by |score| (order 'abs'). Variant (labelled): order 'signed' = top K by the signed score, helpful first (with their metric
logit(patch ans) - logit(clean ans) and effect = grad x (patch - clean), a positive score means the neuron's clean value supports the
clean answer).

Tests per K (ratios of means over the 40 test pairs; m = logit(clean ans) - logit(patch ans), their eval metric):
  F_mean   their faithfulness: clean run, non-circuit MLP neurons at the mean of the batch's patch activations; (m(C) - m(empty)) /
           (m(M) - m(empty)) with the same ablation  [= their eval.py; checked against the formal runs at the same K]
  C_mean   their completeness: circuit neurons at that mean, the rest natural
  keep_cf  twin-reference keep: as F_mean but the non-circuit neurons take each pair's OWN patch-run values (identity ablation)
  disrupt  noising with the twin, rest recomputed: clean run, circuit neurons from the pair's patch run; (m(M) - m) / (m(M) - m(patch))
  rescue   denoising with the twin, rest recomputed: PATCH run, circuit neurons from the pair's clean run; (m - m(patch)) / (m(M) - m(patch))
Output: results/relp_p11/arora/tests/<model>/<task>/tests.json, per_example.pt."""
import argparse
import json
import os
import sys
import time
from functools import partial

sys.path.insert(0, "/home/ubuntu/MOE/scripts")
import relp_p11_arora as D  # noqa: E402

KS = (10, 20, 50, 100, 200, 500)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--variants", nargs="+", default=["relp_released", "relp_fixed", "relp_cf", "relp_nohalf", "ig_fixed", "relp_cf_noL02"])
    p.add_argument("--orders", nargs="+", default=["abs", "signed"])
    a = p.parse_args()
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    D.use_alias()
    D.stub_env_util()
    D.freeze_parameters()
    D.their_path()
    import torch
    from nnsight import LanguageModel
    import circuits.evals.base as base
    from circuits.evals.nap import NAP
    from circuits.utils.data_loading_utils import load_examples_helper
    from circuits.utils.modeling_utils import SparseAct
    import relp_xcheck_transluce as X
    orig_abl = base.ablation_fn

    def ablation_fn(x, ablation_type="mean"):
        return x if ablation_type == "identity" else orig_abl(x, ablation_type)     # identity = each pair's own patch-run values
    base.ablation_fn = ablation_fn
    os.chdir(D.REPO)
    mid = D.MODELS[a.model]
    model = LanguageModel(mid, device_map="cuda", dispatch=True, attn_implementation="eager", torch_dtype=torch.bfloat16)
    nl = model.config.num_hidden_layers
    ex = load_examples_helper(a.task, str(D.REPO / f"data/feature_circuits/{a.task}_test.json"), 40, model, use_min_length_only=True,
                              allow_length_mismatch=False)
    tok = model.tokenizer
    clean, patch = [e["clean_prefix"] for e in ex], [e["patch_prefix"] for e in ex]
    ca = torch.tensor([tok(e["clean_answer"]).input_ids[-1] for e in ex], device="cuda")
    pa = torch.tensor([tok(e["patch_answer"]).input_ids[-1] for e in ex], device="cuda")
    mf = partial(base.logit_difference_metric_fn, patch_answer_idxs=ca, clean_answer_idxs=pa)    # = their eval's (flipped) metric
    with torch.no_grad():
        with model.trace(clean):
            m_c = mf(model).save()
        with model.trace(patch):
            m_p = mf(model).save()
    fm, fp = m_c.value.float().cpu(), m_p.value.float().cpu()
    out = dict(model=a.model, task=a.task, n=len(ex), fm=float(fm.mean()), fpatch=float(fp.mean()), ks=list(KS), runs={}, command=sys.argv)
    per = dict(fm=fm, fpatch=fp, examples=ex)
    t0 = time.time()
    for v in a.variants:
        tp = D.train_pt(D.run_dir(a.model, v, a.task))
        if tp is None:
            continue
        meth = NAP(model, X.margs(), "eval", n_layers=nl, dtype=torch.bfloat16, include_embed=False, parallel_attn=False)
        meth.load(str(tp), start_layer=0, use_weight_based_nodes=False)
        subs = meth.submodules
        S = torch.stack([meth.nodes[s.name].act.float() for s in subs])               # [L, T, I] signed mean scores
        L, T, I = S.shape

        def masks(idx):
            flat = torch.zeros(L * T * I, dtype=torch.bool, device=S.device)
            flat[idx] = True
            mk = flat.view(L, T, I)
            return {s: SparseAct(act=mk[l].clone(), resc=torch.zeros(T, 1, dtype=torch.bool, device=S.device)) for l, s in enumerate(subs)}

        def rwa(cl, pt, nodes, abl, complement=False):
            with torch.no_grad():
                return base.run_with_ablations(cl, pt, model, subs, meth.dictionaries, nodes, mf, complement=complement,
                                               test_ablation_type=abl, handle_errors="default").float().cpu()
        none = torch.tensor([], dtype=torch.long, device=S.device)
        fe_mean = rwa(clean, patch, masks(none), "mean")
        fe_cf = rwa(clean, patch, masks(none), "identity")
        rv = dict(fempty_mean=float(fe_mean.mean()), fempty_cf=float(fe_cf.mean()))
        pv = dict(fempty_mean=fe_mean, fempty_cf=fe_cf)
        for order in a.orders:
            key = S.abs().flatten() if order == "abs" else S.flatten()
            top = torch.argsort(key, descending=True)
            for k in KS:
                nd = lambda: masks(top[:k])  # noqa: E731
                r = dict(keep_mean=rwa(clean, patch, nd(), "mean"), rem_mean=rwa(clean, patch, nd(), "mean", complement=True),
                         keep_cf=rwa(clean, patch, nd(), "identity"), noised=rwa(clean, patch, nd(), "identity", complement=True),
                         rescued=rwa(patch, clean, nd(), "identity", complement=True))
                pv[f"{order}_{k}"] = r
                M = {q: float(x.mean()) for q, x in r.items()}
                rv[f"{order}_{k}"] = dict(
                    F_mean=(M["keep_mean"] - rv["fempty_mean"]) / (out["fm"] - rv["fempty_mean"]),
                    C_mean=(M["rem_mean"] - rv["fempty_mean"]) / (out["fm"] - rv["fempty_mean"]),
                    keep_cf=(M["keep_cf"] - rv["fempty_cf"]) / (out["fm"] - rv["fempty_cf"]),
                    disrupt=(out["fm"] - M["noised"]) / (out["fm"] - out["fpatch"]),
                    rescue=(M["rescued"] - out["fpatch"]) / (out["fm"] - out["fpatch"]),
                    n_negative=int((S.flatten()[top[:k]] < 0).sum()))
        out["runs"][v] = rv
        per[v] = pv
        print(v, json.dumps({k: {q: round(x, 3) if isinstance(x, float) else x for q, x in r.items()} for k, r in rv.items() if isinstance(r, dict)}), flush=True)
        del meth
    out["seconds"] = time.time() - t0
    out.update(D.env_versions())
    d = D.OUT / "tests" / a.model / a.task
    d.mkdir(parents=True, exist_ok=True)
    (d / "tests.json").write_text(json.dumps(out, indent=1))
    torch.save(per, d / "per_example.pt")


if __name__ == "__main__":
    main()
