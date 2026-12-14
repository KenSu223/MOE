#!/usr/bin/env python3
"""Phase 11 X3 (agent p11-moe), step 1 (CPU): recover the neuron -> expert partition of LLaMA-MoE v2 relative to its dense parent.

LLaMA-MoE v2 (arXiv 2411.15708) partitions the 14,336 MLP neurons of Llama-3-8B-Instruct into experts (8 x 1,792 for the top-2
model; 1,792 "most shared" neurons as an always-on residual MLP + 7 x 1,792 routed experts for the top-1 + residual model) and then
SFT-trains everything, so the rows no longer match exactly. For every MoE neuron (expert e, local index j) at layers 0-2 we find the
parent neuron with the largest cosine of the gate rows (w1 vs gate_proj), and check it against the up rows (w3 vs up_proj) and the
down columns (w2 vs down_proj). Match quality: best cosine, runner-up cosine, agreement of the three argmaxes, and whether the
matching is a bijection (every parent neuron matched exactly once). A bijection with a large margin means the partition is recovered.

Output: results/relp_p11/moe/x3/map_<model>.parquet (layer, group = engine expert index (residual = 7 in the residual model),
local, parent, cos_gate, cos_gate_2nd, parent_up, cos_up, parent_down, cos_down) and map_summary.json.
Usage: CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/relp_p11_moe_map.py [--layers 0 1 2]"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
HUB = Path("/opt/dlami/nvme/hf/hub")
MODELS = {"llamamoe2_top2": "models--llama-moe--LLaMA-MoE-v2-3_8B-2_8-sft",
          "llamamoe2_res": "models--llama-moe--LLaMA-MoE-v2-3_8B-residual-sft"}
PARENT = "models--NousResearch--Meta-Llama-3-8B-Instruct"
OUT = ROOT / "results/relp_p11/moe/x3"


class Ckpt:
    def __init__(self, repo):
        snap = sorted(glob.glob(str(HUB / repo / "snapshots/*")))[0]
        self.snap = Path(snap)
        self.map = json.loads((self.snap / "model.safetensors.index.json").read_text())["weight_map"]
        self._h = {}

    def get(self, key) -> torch.Tensor:
        f = self.map[key]
        if f not in self._h:
            self._h[f] = safe_open(str(self.snap / f), framework="pt")
        return self._h[f].get_tensor(key).float()


def best_match(X: torch.Tensor, Y: torch.Tensor, chunk: int = 2048):
    """Rows of X vs rows of Y by cosine: (argmax [n], best [n], second best [n])."""
    Xn = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Yn = Y / Y.norm(dim=1, keepdim=True).clamp_min(1e-12)
    idx, b1, b2 = [], [], []
    for c0 in range(0, len(Xn), chunk):
        s = Xn[c0:c0 + chunk] @ Yn.t()
        v, i = torch.topk(s, 2, dim=1)
        idx.append(i[:, 0])
        b1.append(v[:, 0])
        b2.append(v[:, 1])
    return torch.cat(idx).numpy(), torch.cat(b1).numpy(), torch.cat(b2).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    torch.set_num_threads(12)
    OUT.mkdir(parents=True, exist_ok=True)
    par = Ckpt(PARENT)
    summary = {}
    for key, repo in MODELS.items():
        moe = Ckpt(repo)
        cfg = json.loads((moe.snap / "config.json").read_text())
        n_routed = cfg["num_local_experts"]
        has_res = "intermediate_size_residual" in cfg and any(k.startswith("model.layers.0.mlp_residual") for k in moe.map)
        recs = []
        for l in a.layers:
            pg = par.get(f"model.layers.{l}.mlp.gate_proj.weight")          # [I, H]
            pu = par.get(f"model.layers.{l}.mlp.up_proj.weight")
            pd_ = par.get(f"model.layers.{l}.mlp.down_proj.weight").t().contiguous()   # [I, H] (columns of down)
            groups = [(e, f"model.layers.{l}.block_sparse_moe.experts.{e}") for e in range(n_routed)]
            if has_res:
                groups.append((n_routed, f"model.layers.{l}.mlp_residual"))   # engine index of the shared expert
            for e, pre in groups:
                g = moe.get(pre + ".w1.weight")
                u = moe.get(pre + ".w3.weight")
                d = moe.get(pre + ".w2.weight").t().contiguous()
                ig, cg, cg2 = best_match(g, pg)
                iu, cu, _ = best_match(u, pu)
                idn, cd, _ = best_match(d, pd_)
                for j in range(len(ig)):
                    recs.append((l, e, j, int(ig[j]), float(cg[j]), float(cg2[j]), int(iu[j]), float(cu[j]), int(idn[j]), float(cd[j])))
                print(f"{key} L{l} group {e}: gate cos median {np.median(cg):.3f} min {cg.min():.3f}, 2nd median {np.median(cg2):.3f}; "
                      f"agree gate/up {np.mean(ig == iu):.3f} gate/down {np.mean(ig == idn):.3f}", flush=True)
        df = pd.DataFrame(recs, columns=["layer", "group", "local", "parent", "cos_gate", "cos_gate_2nd", "parent_up", "cos_up",
                                         "parent_down", "cos_down"])
        df.to_parquet(OUT / f"map_{key}.parquet", index=False)
        s = {}
        for l, x in df.groupby("layer"):
            cnt = np.bincount(x.parent.values, minlength=pg.shape[0])
            s[int(l)] = {"neurons": int(len(x)), "parent_neurons": int(pg.shape[0]),
                         "bijection": bool((cnt == 1).all()), "parents_unmatched": int((cnt == 0).sum()),
                         "parents_multi": int((cnt > 1).sum()),
                         "cos_gate_median": float(x.cos_gate.median()), "cos_gate_p01": float(x.cos_gate.quantile(0.01)),
                         "cos_gate_min": float(x.cos_gate.min()), "cos_gate_2nd_max": float(x.cos_gate_2nd.max()),
                         "cos_gate_2nd_median": float(x.cos_gate_2nd.median()),
                         "agree_gate_up": float((x.parent == x.parent_up).mean()), "agree_gate_down": float((x.parent == x.parent_down).mean()),
                         "cos_up_median": float(x.cos_up.median()), "cos_down_median": float(x.cos_down.median()),
                         "group_sizes": {int(k): int(v) for k, v in x.groupby("group").size().items()}}
            print(key, l, json.dumps(s[int(l)]), flush=True)
        summary[key] = s
    (OUT / "map_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
