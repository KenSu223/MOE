#!/usr/bin/env python3
"""Phase 9 step 4c (docs/relp_moe_phase9_plan.md): neuron-level RelP on the variable-length tasks (stage-3 / step-4 manifests).
Works on the base dir of the stage-3 runner (results/relp_p9/<model>/<task> or results/relp_p8/<model>/<task>; needs its verify).

  neurons      discovery rows, RelP at endpoint B, neuron-level totals at the two role positions (subject = last changed token,
               final = last token). Rows are grouped by (length, subject position), so the role positions are columns of the
               multi_backward neuron aggregate; groups share passes over the checkpoint (lockstep).
               -> neurons/top.npz: the top --keep neurons per role by |mean score| (layer, role, expert, neuron, mean score),
                  plus per-expert sums [L, 2, E] (= the expert-level RelP of rules/, a consistency check).
  neuronpatch  exact single-neuron patches (denoise: this neuron's q := the clean run's) at the role positions, first --rows
               discovery rows, for the top --top neurons of `neurons` and --top matched random neurons (same layer, role and
               expert routed in the row) -> neuronpatch/neuron_patch.parquet.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def load_engine(model_dir, dtype, rule=True):
    """MoE engine (RuleRelP) or, for a dense checkpoint, the p9-dense module (dense MLP = one always-routed expert)."""
    import torch
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    arch = cfg["architectures"][0]
    if arch in ("Qwen3ForCausalLM", "MistralForCausalLM"):
        from moetrace.relp_dense_stream import load_engine as dense_engine
        return dense_engine(str(model_dir), dtype=getattr(torch, dtype), rules=rule)
    from moetrace.relp_moe_p8 import RuleRelP
    from moetrace.relp_moe_stream import StreamRelP
    cls = RuleRelP if rule else StreamRelP
    return cls(str(Path(model_dir).resolve()), device="cuda", dtype=getattr(torch, dtype))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("neurons", "neuronpatch"))
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-dir", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--keep", type=int, default=5000, help="neurons: top neurons kept per role")
    p.add_argument("--top", type=int, default=100, help="neuronpatch: top neurons patched (and as many random ones)")
    p.add_argument("--rows", type=int, default=100, help="neuronpatch: first N discovery rows")
    p.add_argument("--buf-gb", type=float, default=6.0)
    p.add_argument("--group-batch", type=int, default=8, help="neurons: (length, subject position) groups per pass (memory)")
    p.add_argument("--sub-rows", type=int, default=3000)
    p.add_argument("--max-rows", type=int, default=0)
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_p8 import endpoint_triples, lockstep, multi_backward
    from moetrace.relp_moe_stream import Group, forward_pass
    import relp_sva_moe_run as R
    import relp_moe_p8_run as P2
    from relp_moe_p8_run3 import buckets_of, meta_of
    out = a.base_dir / a.command
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = load_engine(a.model_dir, a.dtype, rule=True)
    meta, _ = S.read_split(a.manifest_dir, a.task, "calibration")
    S.check_tokenizer_files(a.model_dir, meta)
    ident = R.identity(m, a.model_dir, S)
    vfile = a.base_dir / "verify/verification.json"
    v = json.loads(vfile.read_text())
    if not v.get("passed") or v["identity"] != ident or v["task"] != a.task or v["manifest_sha256"] != S.sha(a.manifest_dir / "manifest.json"):
        p.error("Verification is failed, stale, or for another model/task/manifest/runtime")
    common = {"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "task": a.task, "script_sha256": S.sha(__file__),
              "identity": ident, "verification_sha256": S.sha(vfile), "status": "running"}
    S.write_json(out / "run_meta.json", common)
    rows, _ = P2.load_rows(S, a.manifest_dir, a.task, ["discovery"], a.max_rows)
    n = len(rows)
    L, E, I = m.L, m.E, m.I

    def done(**kw):
        S.write_json(out / "run_meta.json", {**common, "status": "complete", "seconds": time.time() - t0, **kw})
        print(f"{a.command} done in {time.time() - t0:.0f}s", flush=True)

    if a.command == "neurons":
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault((len(r["input_ids"]), r["roles"]["subject"]), []).append(i)

        def job(mp, idx):
            rs = [rows[i] for i in idx]
            A, Bb = R.ids_tensor(rs), R.ids_tensor(rs, True)
            tg, fo = [r["target_id"] for r in rs], [r["foil_id"] for r in rs]
            g = Group("n", torch.cat([A, Bb]), tg + tg, fo + fo, record_h_in=True)
            forward_pass(mp, [g])
            pool = R.pool_mask(rs, "non_special")
            T = A.shape[1]
            s, f = rs[0]["roles"]["subject"], T - 1
            res = multi_backward(mp, g, endpoint_triples(len(rs), "B"), pool, ["relp"], neuron_agg=("relp",), agg_positions=[s, f])
            return res["relp"]["total"].float()                          # [L, 2 (subject, final), E, I] sum over the group's pairs
        keys = sorted(groups)
        tot = None
        for i0 in range(0, len(keys), a.group_batch):          # groups of one batch share a pass; batches = separate passes
            part = lockstep(m, [lambda mp, k=k: job(mp, groups[k]) for k in keys[i0:i0 + a.group_batch]])
            s_ = sum(part)
            tot = s_ if tot is None else tot + s_
            del part
            torch.cuda.empty_cache()
            print(f"neurons: groups {min(len(keys), i0 + a.group_batch)}/{len(keys)} ({time.time() - t0:.0f}s)", flush=True)
        tot = tot / n                                               # mean over the discovery pairs (absent = 0)
        ex_sum = tot.sum(-1).numpy()                                     # [L, 2, E]
        arrs = {}
        for role in (0, 1):
            x = tot[:, role].reshape(-1)
            k = min(a.keep, int((x != 0).sum()))
            top = torch.argsort(x.abs(), descending=True)[:k]
            l_, e_, i_ = np.unravel_index(top.numpy(), (L, E, I))
            arrs[f"role{role}"] = np.stack([l_, e_, i_], 1).astype(np.int32)
            arrs[f"role{role}_score"] = x[top].numpy().astype(np.float32)
            arrs[f"role{role}_nonzero"] = np.array(int((x != 0).sum()))
            arrs[f"role{role}_abs_total"] = np.array(float(x.abs().sum()))
        np.savez_compressed(out / "top.npz", expert_sum=ex_sum, shape=np.array([L, 2, E, I]), **arrs)
        done(rows=n, groups=len(keys), keep=a.keep, score="RelP endpoint B, per-pair (q_A - q_B) . beta_B summed over pairs / n")
        return

    # ---- neuronpatch
    z = np.load(a.base_dir / "neurons/top.npz")
    rows = rows[: a.rows]
    cand = []
    for role in (0, 1):
        for (l_, e_, i_), sc in zip(z[f"role{role}"], z[f"role{role}_score"]):
            cand.append((abs(float(sc)), int(l_), role, int(e_), int(i_), float(sc)))
    cand.sort(reverse=True)
    top = cand[: a.top]
    rng = np.random.default_rng(101)
    spec = [dict(src="top", layer=l_, role=r_, expert=e_, neuron=i_, relp=sc) for _, l_, r_, e_, i_, sc in top]
    seen = {(s_["layer"], s_["role"], s_["expert"], s_["neuron"]) for s_ in spec}
    for s_ in list(spec):                                                # matched random: same layer, role and expert, other neuron
        for _ in range(20):
            i_ = int(rng.integers(I))
            key = (s_["layer"], s_["role"], s_["expert"], i_)
            if key not in seen:
                seen.add(key)
                spec.append(dict(src="random", layer=s_["layer"], role=s_["role"], expert=s_["expert"], neuron=i_, relp=None))
                break
    S.write_json(out / "neurons.json", spec)
    from moetrace.relp_moe_patch import routes_pass
    bk = buckets_of(rows)

    def job(mp, idx):
        rs = [rows[i] for i in idx]
        A, Bb = R.ids_tensor(rs), R.ids_tensor(rs, True)
        tg, fo = [r["target_id"] for r in rs], [r["foil_id"] for r in rs]
        ta, tb = routes_pass(mp, A, Bb)
        ta, tb = ta.numpy(), tb.numpy()
        us, si = [], []
        for j, r in enumerate(rs):
            ms = meta_of(r)
            for k_, s_ in enumerate(spec):
                t = (ms[1], ms[2])[s_["role"]]
                l_, e_ = s_["layer"], s_["expert"]
                aa, bb = e_ in ta[l_, j, t], e_ in tb[l_, j, t]
                if aa or bb:
                    us.append((j, 0, 2, l_, t, e_, int(aa), int(bb), s_["neuron"]))
                    si.append(k_)
        u = np.asarray(us, dtype=np.int64).reshape(-1, 9)
        r_ = P2.run_units(mp, A, Bb, tg, fo, u, ("natural",), a.buf_gb / max(1, len(bk)), a.sub_rows, out, f"np_T{A.shape[1]}")
        return u, np.asarray(si), r_
    res = lockstep(m, [lambda mp, idx=idx: job(mp, idx) for idx in bk.values()])
    frames = []
    for (T, idx), (u, si, r_) in zip(bk.items(), res):
        if not len(u):
            continue
        frames.append(pd.DataFrame({"row": np.asarray(idx)[u[:, 0]], "unit": si, "layer": u[:, 3], "pos": u[:, 4], "expert": u[:, 5],
                                    "neuron": u[:, 8], "active_A": u[:, 6].astype(bool), "active_B": u[:, 7].astype(bool),
                                    "effect": r_["margin"][:, 0] - r_["margin_B"], "margin_B": r_["margin_B"],
                                    "route_changes": r_["route_changes"]}))
    df = pd.concat(frames, ignore_index=True)
    df["src"] = [spec[k_]["src"] for k_ in df.unit]
    df["role"] = [spec[k_]["role"] for k_ in df.unit]
    df.to_parquet(out / "neuron_patch.parquet", index=False)
    done(rows=len(rows), neurons=len(spec), patched=int(len(df)),
         unit_semantics="this neuron's q := the clean run's q at the role position (0 if the expert is not routed there); denoise")


if __name__ == "__main__":
    main()
