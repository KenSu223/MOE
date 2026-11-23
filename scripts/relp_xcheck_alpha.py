"""Shape of the metric along the two IG paths at the early site (Qwen3-4B-Base, .venv-relp, plain HF bf16 eager; docs/relp_transluce_check.md 2d).

For the first N discovery pairs of a task, F(alpha) = logit(clean answer) - logit(patch answer) on the CLEAN input while
  act   the layer-0 MLP activation (down_proj input, all positions) is (1 - alpha) * clean + alpha * patch   (the authors' IG over activations,
        path of layer 0; everything else natural), or
  inp   the input embeddings are (1 - alpha) * clean + alpha * patch                                        (IG over the inputs).
Also the gradient of F w.r.t. the layer-0 MLP activation along the act path, and the IG estimates for layer 0 (sum over its neurons):
left Riemann with alpha = 0, 0.1, ..., 0.9 (the authors' implementation), and a fine 50-step midpoint sum, vs the exact change F(1) - F(0)."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("--task", default="simple")
p.add_argument("--n", type=int, default=20)
p.add_argument("--out", required=True)
a = p.parse_args()
rows = [json.loads(x) for x in open(ROOT / f"data/relp_sva/qwen3_4b_paper_v1/{a.task}/discovery.jsonl")][: a.n]
m = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager")
m.requires_grad_(False)
A = torch.tensor([r["input_ids"] for r in rows], device="cuda")
B = torch.tensor([r["reference_ids"] for r in rows], device="cuda")
tgt = torch.tensor([r["target_id"] for r in rows], device="cuda")
foil = torch.tensor([r["foil_id"] for r in rows], device="cuda")
dp = m.model.layers[0].mlp.down_proj
cap, rep = {}, {}


def pre(mod, args):
    if "x" in rep:
        return (rep["x"],)
    cap["x"] = args[0].detach()


h = dp.register_forward_pre_hook(pre)


def F(**kw):
    lg = m(**kw).logits[:, -1].float()
    return lg.gather(1, tgt[:, None])[:, 0] - lg.gather(1, foil[:, None])[:, 0]


with torch.no_grad():
    F(input_ids=A); xa = cap["x"].clone()
    F(input_ids=B); xb = cap["x"].clone()
    ea, eb = m.model.embed_tokens(A), m.model.embed_tokens(B)
alphas = [i / 20 for i in range(21)] + [0.96, 0.97, 0.98, 0.99]
alphas = sorted(set(alphas))
res = dict(task=a.task, n=len(rows), alphas=alphas, act=[], inp=[], grad_dot=[])
for al in alphas:
    x = ((1 - al) * xa + al * xb).requires_grad_(True)
    rep["x"] = x
    f = F(input_ids=A)
    g, = torch.autograd.grad(f.sum(), x)
    res["act"].append(f.detach().mean().item())
    res["grad_dot"].append((g.float() * (xb - xa).float()).sum(dim=(1, 2)).mean().item())   # dF/dalpha along the act path
    rep.pop("x")
    with torch.no_grad():
        res["inp"].append(F(inputs_embeds=(1 - al) * ea + al * eb).mean().item())
# IG estimates for layer 0 along the act path
def ig(points):
    tot = 0.0
    for al in points:
        x = ((1 - al) * xa + al * xb).requires_grad_(True)
        rep["x"] = x
        g, = torch.autograd.grad(F(input_ids=A).sum(), x)
        rep.pop("x")
        tot += (g.float() * (xb - xa).float()).sum(dim=(1, 2)).mean().item()
    return tot / len(points)
res["ig_left10"] = ig([i / 10 for i in range(10)])
res["ig_mid50"] = ig([(i + 0.5) / 50 for i in range(50)])
res["exact_change"] = res["act"][-1] - res["act"][0]
h.remove()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k not in ("alphas", "act", "inp", "grad_dot")}))
for al, f1, f2, gd in zip(alphas, res["act"], res["inp"], res["grad_dot"]):
    print(f"alpha {al:.2f}  F_act {f1:7.3f}  F_inp {f2:7.3f}  dF/dalpha(act) {gd:8.3f}")
