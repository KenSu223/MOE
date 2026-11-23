#!/usr/bin/env python3
"""Where does the step along the input path form? (CPU, fp32, transformers; dense models only.)

The Phase 8/9 path runs interpolate the input embeddings from the B to the A sentence (only the changed word differs) and
find the metric F = logit(target) - logit(foil) jumping in the middle of the path in every model. Here, for a dense model
on the CPU in fp32, the same straight line with finer steps (default 33 points), and every layer's quantities recorded at
the changed position and at the final position:
  resid_l   residual stream after decoder layer l (l = -1: the input embeddings)
  attn_l    attention output of layer l
  mlp_l     MLP output of layer l
  norm0     the layer-0 input after its RMSNorm
Progress of a quantity v along the path: p(a) = <v(a) - v(0), v(1) - v(0)> / |v(1) - v(0)|^2 (0 at B, 1 at A; = a if v is
linear in a). Summary: share of the total progress made in the middle quarter of the path (a in [0.375, 0.625]; linear =
0.25, a step at the midpoint = 1), per pair, median over pairs; the same for F.

Output: results/relp_p9/analysis/pathstep_<model>.parquet (one row per pair, task, quantity, layer, site: progress at every
point) and pathstep_<model>_meta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "data/relp_sva/models.lock.json").read_text())["models"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("qwen3_4b", "mistral7b"))
    p.add_argument("--tasks", default="simple,nounpp,rc,within_rc")
    p.add_argument("--pairs", type=int, default=40)
    p.add_argument("--points", type=int, default=33)
    p.add_argument("--chunk", type=int, default=264)
    p.add_argument("--threads", type=int, default=14)
    a = p.parse_args()
    os.environ.setdefault("HF_HOME", "/opt/dlami/nvme/hf")
    torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM
    spec = LOCK[a.model]
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(spec["repository"], revision=spec["revision"], dtype=torch.float32)
    model.eval()
    layers = model.model.layers
    L = len(layers)
    alphas = np.linspace(0.0, 1.0, a.points)
    rows, meta = [], dict(model=a.model, repository=spec["repository"], revision=spec["revision"], dtype="float32",
                          device="cpu", points=a.points, pairs=a.pairs, tasks=a.tasks.split(","), check={})
    for task in a.tasks.split(","):
        recs = [json.loads(x) for x in open(ROOT / f"data/relp_sva/{a.model}_paper_v1/{task}/discovery.jsonl")][:a.pairs]
        A = torch.tensor([r["input_ids"] for r in recs])
        B = torch.tensor([r["reference_ids"] for r in recs])
        n, T = A.shape
        subj = min(min(r["changed_positions"]) for r in recs)
        assert all(r["changed_positions"] == recs[0]["changed_positions"] for r in recs)
        tg = torch.tensor([r["target_id"] for r in recs])
        fo = torch.tensor([r["foil_id"] for r in recs])
        emb = model.get_input_embeddings()
        with torch.no_grad():
            eA, eB = emb(A).float(), emb(B).float()
            X = torch.stack([eB + float(al) * (eA - eB) for al in alphas], 1).reshape(n * a.points, T, -1)   # [n*P, T, H]
        sites = sorted({subj, T - 1})
        cap = {}

        def hook(name):
            def f(mod, inp, out):
                o = out[0] if isinstance(out, tuple) else out
                cap.setdefault(name, []).append(o[:, sites].detach().float().clone())
            return f
        hs = []
        for l, lay in enumerate(layers):
            hs.append(lay.register_forward_hook(hook(f"resid_{l}")))
            hs.append(lay.self_attn.register_forward_hook(hook(f"attn_{l}")))
            hs.append(lay.mlp.register_forward_hook(hook(f"mlp_{l}")))
        margins = []
        with torch.no_grad():
            for c0 in range(0, X.shape[0], a.chunk):
                out = model(inputs_embeds=X[c0:c0 + a.chunk])
                lg = out.logits[:, -1].float()
                idx = torch.arange(c0, min(X.shape[0], c0 + a.chunk))
                pi = idx // a.points
                margins.append(lg[torch.arange(len(idx)), tg[pi]] - lg[torch.arange(len(idx)), fo[pi]])
            norm0 = layers[0].input_layernorm(X)[:, sites].float()
        for h in hs:
            h.remove()
        F = torch.cat(margins).view(n, a.points)
        Q = {k: torch.cat(v).view(n, a.points, len(sites), -1) for k, v in cap.items()}
        Q["resid_-1"] = X[:, sites].view(n, a.points, len(sites), -1)
        Q["norm0_0"] = norm0.view(n, a.points, len(sites), -1)
        cap.clear()
        # check against the streamed bf16 engine's path endpoints (same pairs, same order)
        td = ROOT / f"results/relp_sva_moe/{a.model}/paper/{task}"
        f = next((td / s / "scores_path.npz" for s in ("p9_path8", "p8_path") if (td / s / "scores_path.npz").exists()), None)
        if f is not None:
            d = np.load(f)["deltas"]
            meta["check"][task] = dict(cpu_B=float(F[:, 0].mean()), cpu_A=float(F[:, -1].mean()),
                                       engine_B=float(d[0, :n].mean()), engine_A=float(d[-1, :n].mean()),
                                       max_abs_diff_B=float(np.abs(F[:, 0].numpy() - d[0, :n]).max()),
                                       max_abs_diff_A=float(np.abs(F[:, -1].numpy() - d[-1, :n]).max()))
        for i in range(n):
            rows.append(dict(task=task, pair=i, quantity="margin", layer=-1, site="final", subj=subj, T=T,
                             progress=((F[i] - F[i, 0]) / (F[i, -1] - F[i, 0])).numpy().astype(np.float32),
                             total=float(F[i, -1] - F[i, 0])))
        for k, v in Q.items():
            qn, l = k.rsplit("_", 1)
            for si, s in enumerate(sites):
                dv = v[:, :, si] - v[:, :1, si]                           # [n, P, H]
                ref = dv[:, -1]
                den = (ref * ref).sum(-1).clamp_min(1e-12)
                prog = (dv * ref[:, None]).sum(-1) / den[:, None]         # [n, P]
                for i in range(n):
                    rows.append(dict(task=task, pair=i, quantity=qn, layer=int(l), site="subject" if s == subj else "final",
                                     subj=subj, T=T, progress=prog[i].numpy().astype(np.float32),
                                     total=float(den[i].sqrt())))
                    if s == subj and s == T - 1:
                        rows.append(dict(rows[-1], site="final"))
        print(f"{task}: n={n} T={T} subject={subj} done at {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "results/relp_p9/analysis"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df["progress"] = df.progress.map(list)
    df.to_parquet(out / f"pathstep_{a.model}.parquet", index=False)
    meta["seconds"] = time.time() - t0
    meta["alphas"] = alphas.tolist()
    (out / f"pathstep_{a.model}_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta["check"], indent=1))


if __name__ == "__main__":
    main()
