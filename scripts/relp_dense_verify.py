#!/usr/bin/env python3
"""Phase 9 (p9-dense): run the RelP runners on DENSE checkpoints (Qwen3-4B-Base, Mistral-7B-v0.1) without editing them.

Usage:  python scripts/relp_dense_verify.py [--runner NAME] <the runner's own arguments>
        python scripts/relp_dense_verify.py --smoke --model-dir D --manifest-dir M [--task T] [--rows N] --output-dir O
NAME = relp_sva_moe_run (default; verify / score / evaluate / evaluate-multi), relp_moe_p8_run, relp_moe_p8_run3,
relp_moe_compare_run. The runner's main() runs unchanged, with three adapters that only act on dense checkpoints (MoE
checkpoints get exactly the original classes, identity and probe):
  1. engine construction: StreamRelP(...) / RuleRelP(...) inside the runner resolve to moetrace.relp_dense_stream's
     DenseStreamRelP / DenseRuleRelP for dense configs (the original class otherwise);
  2. relp_sva_moe_run's model_type allow-list (qwen3_moe / mixtral / olmoe) also accepts qwen3 / mistral (all other
     config checks - biases, clip_qkv, sliding window vs prompt length - run on the real config values);
  3. relp_sva_moe_run.identity(m, ...) adds relp_dense_stream.identity_extra(m) (engine name, dense module sha256), so a
     verification is bound to the dense engine and every later command must go through this adapter as well.
  4. relp_moe_p8.gate_probe resolves to relp_dense_stream.gate_probe (same keys for a dense model; the original for MoE),
     so that relp_moe_p8_run.py probe / rules / path (tau from the probe's router logits = 0) run on dense models.
The minimal permanent change to the runners that makes this adapter unnecessary is described in the p9-dense report.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
RUNNERS = ("relp_sva_moe_run", "relp_moe_p8_run", "relp_moe_p8_run3", "relp_moe_compare_run", "relp_moe_p9_run", "relp_moe_p9_run4")   # p9 runners added by the coordinator


class _ConfigJson:
    """json for relp_sva_moe_run: a dense config.json reads with its attention family as model_type (allow-list only)."""

    def __init__(self, dense_arch):
        self._dense = dense_arch

    def __getattr__(self, name):
        return getattr(json, name)

    def loads(self, s, *a, **kw):
        d = json.loads(s, *a, **kw)
        if isinstance(d, dict) and d.get("model_type") in ("qwen3", "mistral") and \
                (d.get("architectures") or [None])[0] in self._dense:
            d = dict(d, model_type=self._dense[d["architectures"][0]][1])
        return d


def install():
    import torch
    from moetrace import relp_moe_p8, relp_moe_patch, relp_moe_stream, relp_sva  # noqa: F401  (classes bound first)
    from moetrace import relp_dense_stream as D
    try:                                   # Phase-9 modules that may subclass the engine classes: import them unpatched
        importlib.import_module("moetrace.relp_moe_p9")
    except Exception:                      # noqa: BLE001 (optional module)
        pass
    import relp_sva_moe_run as R
    orig_s, orig_r = relp_moe_stream.StreamRelP, relp_moe_p8.RuleRelP

    def factory(orig, rules):
        def make(model_dir, device="cuda", dtype=torch.bfloat16):
            if D.is_dense_dir(model_dir):
                return (D.DenseRuleRelP if rules else D.DenseStreamRelP)(str(model_dir), device, dtype)
            return orig(model_dir, device=device, dtype=dtype)
        make.__name__ = orig.__name__
        return make
    relp_moe_stream.StreamRelP = factory(orig_s, False)
    relp_moe_p8.RuleRelP = factory(orig_r, True)
    relp_moe_p8.gate_probe = D.gate_probe          # dense: constant-routing probe; MoE: the original gate_probe
    R.json = _ConfigJson(D.DENSE_ARCH)
    orig_identity = R.identity
    R.identity = lambda m, model_dir, S: {**orig_identity(m, model_dir, S), **D.identity_extra(m)}
    return R


def smoke(argv):
    """--smoke: the Phase-7 / Phase-8 tools on a few discovery rows of a real dense checkpoint (development evidence, not a
    protocol run): forward, multi_backward (relp / grad, endpoints A / B, neuron totals), exact position / MLP / neuron
    patches (patch_p8 natural + A), evaluate_roles, lockstep; consistency of patch_p8's own expert loop (fused gate_up GEMM)
    with the engine forward (separate projections, = HF); timings and peak GPU memory -> <output-dir>/summary.json."""
    import argparse
    import time
    from collections import namedtuple
    import numpy as np
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_dense_stream import load_engine
    from moetrace.relp_moe_p8 import endpoint_triples, evaluate_roles, lockstep, multi_backward, patch_p8
    from moetrace.relp_moe_stream import Group, forward_pass
    p = argparse.ArgumentParser(description=smoke.__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--task", default="simple")
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(argv)
    if a.output_dir.exists():
        p.error("Output directory exists")
    meta, rows = S.read_split(a.manifest_dir, a.task, "discovery")
    S.check_tokenizer_files(a.model_dir, meta)
    rows = rows[: a.rows]
    t0 = time.time()
    m = load_engine(a.model_dir.resolve(), "cuda", getattr(torch, a.dtype))
    torch.cuda.reset_peak_memory_stats()
    out, tm = {"model_dir": str(a.model_dir), "task": a.task, "rows": [r["row_id"] for r in rows], "class": type(m).__name__,
               "family": m.family, "dense_family": m.dense_family, "L": m.L, "I": m.I}, {}
    n = len(rows)
    A = torch.tensor([r["input_ids"] for r in rows])
    Bb = torch.tensor([r["reference_ids"] for r in rows])
    T = A.shape[1]
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    pool = torch.stack([S.position_mask(r, "non_special") for r in rows])
    first = min(min(r["changed_positions"]) for r in rows)

    def tick(name, t):
        tm[name] = round(time.time() - t, 2)
        print(f"{name}: {tm[name]} s", flush=True)
    t = time.time()
    g = Group("s", torch.cat([A, Bb]), tg * 2, fo * 2, record_h_in=True)
    forward_pass(m, [g])
    tick("forward", t)
    out["margin_A"], out["margin_B"] = g.delta[:n].tolist(), g.delta[n:].tolist()
    t = time.time()
    res = {ep: multi_backward(m, g, endpoint_triples(n, ep), pool, ["relp", "grad", "grad_rw"], neuron_agg=("relp",))
           for ep in ("A", "B")}
    tick("multi_backward_AB", t)
    out["grad_rw_equals_grad"] = all(torch.equal(res[ep]["grad_rw"]["pair_expert"], res[ep]["grad"]["pair_expert"]) for ep in "AB")
    pe = {ep: {v: res[ep][v]["pair_expert"][..., 0].double() for v in ("relp", "grad")} for ep in "AB"}   # [n, L, T]
    pos = list(range(first, T))
    sB = pe["B"]["relp"][:, :, pos]                                           # endpoint B predicts the denoise effect
    # exact patches: every (layer, position >= first changed) whole-MLP unit, denoise; natural + frozen attention
    units = np.array([(i, 0, 0, l, tt, 0, 1, 1, -1) for i in range(n) for l in range(m.L) for tt in pos], dtype=np.int64)
    t = time.time()
    pp = patch_p8(m, A, Bb, tg, fo, units, variants=("natural", "A"))
    tick("patch_p8_positions", t)
    out["patch_p8_base_vs_engine_max_abs"] = float(max(np.abs(pp["margin_A"] - g.delta[:n].cpu().numpy()).max(),
                                                       np.abs(pp["margin_B"] - g.delta[n:].cpu().numpy()).max()))
    eff = (pp["margin"][:, 0] - pp["margin_B"][units[:, 0]]).reshape(n, m.L, len(pos))
    x, y = sB.numpy().ravel(), eff.ravel()
    out["position_units"] = {"n": int(x.size), "pearson_relpB_vs_exact": float(np.corrcoef(x, y)[0, 1]),
                             "slope_exact_on_relp": float(np.polyfit(x, y, 1)[0]),
                             "top5_relp_layer_pos": [(int(j) // len(pos), pos[int(j) % len(pos)])
                                                     for j in np.argsort(-np.abs(sB.mean(0).numpy()).ravel())[:5]],
                             "top5_exact_layer_pos": [(int(j) // len(pos), pos[int(j) % len(pos)])
                                                      for j in np.argsort(-np.abs(eff.mean(0)).ravel())[:5]],
                             "paired_difference_mean": float((pp["margin_A"] - pp["margin_B"]).mean())}
    # neuron units: the 30 neurons with the largest |mean RelP endpoint-A score|, exact single-neuron denoise patches
    tot = res["A"]["relp"]["total"][:, :, 0]                                   # [L, T, I] summed over rows
    top = torch.topk(tot.abs().reshape(-1), 30).indices
    lti = np.stack(np.unravel_index(top.numpy(), tot.shape), 1)
    nu = np.array([(i, 0, 2, l, tt, 0, 1, 1, j) for i in range(n) for (l, tt, j) in lti.tolist()], dtype=np.int64)
    t = time.time()
    pn = patch_p8(m, A, Bb, tg, fo, nu)
    tick("patch_p8_neurons", t)
    tr = multi_backward(m, g, endpoint_triples(n, "B"), pool, ["relp"],
                        track=torch.tensor([(l, tt, 0, j) for (l, tt, j) in lti.tolist()]))["relp"]["tracked"]   # [n, 30]
    ne = (pn["margin"][:, 0] - pn["margin_B"][nu[:, 0]]).reshape(n, 30)
    out["neuron_units"] = {"n": int(ne.size), "pearson_relpB_vs_exact": float(np.corrcoef(tr.numpy().ravel(), ne.ravel())[0, 1]),
                           "top_neurons": lti[:10].tolist()}
    # role add-back: the top-K (layer, role) MLP units by RelP endpoint B, roles = first changed token, final token
    rolepos = torch.tensor([[first, T - 1]] * n)
    sc = pe["B"]["relp"].mean(0)[:, [first, T - 1]]                           # [L, 2]
    Label = namedtuple("Label", "K")
    masks = {}
    order = torch.argsort(sc.abs().reshape(-1), descending=True)
    for K in (1, 2, 5, 10):
        mk = torch.zeros(m.L * 2, dtype=torch.bool)
        mk[order[:K]] = True
        masks[Label(K)] = mk.view(m.L, 2, 1)
    t = time.time()
    ev = evaluate_roles(m, A, Bb, tg, fo, pool[0], rolepos, masks, "role")
    tick("evaluate_roles", t)
    dAB = (ev["margin_A"] - ev["margin_B"]).mean()
    out["role_addback_rescue"] = {str(k.K): float((v["denoise"] - ev["margin_B"]).mean() / dAB) for k, v in ev["margin"].items()}
    # lockstep: two half-batches served by shared passes = each alone
    t = time.time()
    halves = [(A[: n // 2], Bb[: n // 2], tg[: n // 2], fo[: n // 2]), (A[n // 2:], Bb[n // 2:], tg[n // 2:], fo[n // 2:])]
    alone = [Group("x", torch.cat([h[0], h[1]]), h[2] * 2, h[3] * 2) for h in halves]
    for gx in alone:
        forward_pass(m, [gx])

    def job(mp, h):
        gx = Group("x", torch.cat([h[0], h[1]]), h[2] * 2, h[3] * 2)
        forward_pass(mp, [gx])
        return gx.delta
    together = lockstep(m, [lambda mp, h=h: job(mp, h) for h in halves])
    out["lockstep_equals_alone"] = all(torch.equal(x.delta, y) for x, y in zip(alone, together))
    tick("lockstep", t)
    out["seconds"], out["peak_gpu_gb"] = tm, round(torch.cuda.max_memory_allocated() / 2**30, 2)
    out["total_seconds"] = round(time.time() - t0, 1)
    a.output_dir.mkdir(parents=True)
    S.write_json(a.output_dir / "summary.json", out)
    print(json.dumps(out, indent=1), flush=True)


def main(argv):
    if argv[:1] == ["--smoke"]:
        return smoke(argv[1:])
    runner = "relp_sva_moe_run"
    if argv[:1] == ["--runner"]:
        runner, argv = argv[1], argv[2:]
    if runner not in RUNNERS:
        raise SystemExit(f"--runner must be one of {RUNNERS}")
    R = install()
    mod = R if runner == "relp_sva_moe_run" else importlib.import_module(runner)
    sys.argv = [str(ROOT / "scripts" / f"{runner}.py")] + list(argv)
    mod.main()


if __name__ == "__main__":
    main(sys.argv[1:])
