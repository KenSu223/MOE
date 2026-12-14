#!/usr/bin/env python3
"""Phase 11 X3 / X4 (agent p11-moe): cooperative games at the early site (SVA, the changed noun, layers 0-2) whose players are
experts of an MoE or GROUPS OF NEURONS of a dense MLP. New code; the verified engines and moetrace modules are imported, never edited.

Game (as Phase 10 X8): for pair i, v(S) = F(B with the players in S replaced by the A run's values at the changed position) - F(B),
denoise, everything downstream recomputed (incl. routing). Expert players use moetrace.relp_moe_p10_methods.SetOverride (complete
replacement of an expert's contribution, X8's semantics). Neuron-group players replace the selected neurons' activations at the
down-projection input (q = SiLU(W_gate x) * (W_up x), the RelP node) by the A run's and rebuild the MLP output as W_down q
(= the engine's partial-replacement semantics, StreamRelP._apply_override value='source'); see GroupOverride below.

Commands (all: the first --pairs discovery pairs of an SVA task; outputs in the X8 file format units / subsets / cases parquet):
  moe     X3, LLaMA-MoE v2 (--model llamamoe2_top2 | llamamoe2_res): players = experts routed at the changed token in A or B at layers 0-2
          (the residual model's always-on residual MLP = engine expert 7 is a player at every layer). Exhaustive if n <= --max-exact,
          else X8's sampled plan.                                                 -> results/relp_p11/moe/x3/<model>/<task>/moe
  parent  X3, the dense parent Llama-3-8B-Instruct with its layer 0-2 MLP neurons grouped by the partition of --partition (map from
          scripts/relp_p11_moe_map.py). Games: 'routed' = the groups of the experts that are players in the MoE game of the same pair
          (results of `moe` needed); 'all' = the 8 groups of layer 0 + the whole layer-1 MLP + the whole layer-2 MLP (10 players,
          exhaustive).                                        -> results/relp_p11/moe/x3/llama3_8b_instruct/<partition>/<task>/<game>
  neurons X4, dense model (--model qwen3_4b | llama31_8b | mistral7b): stage 1 = exact single-neuron patches of a candidate pool of
          layer-0 neurons at the changed token (top --pool by |score| of IG over the inputs (both forms) and RelP, Phase 10 p10_neurons);
          stage 2 = players: the top --top-exact neurons by mean exact effect + the top --top-ig by IG (union) + 'rest of the layer-0 MLP'
          (one player), X8's sampled plan; stage 3 = exact sub-game of the --sub top neurons (others unpatched); stage 4 = budget curve
          (top-k neurons by exact / IG ranking, k = 1 .. all).                                -> results/relp_p11/moe/x4/<model>/<task>
  verify  checks on the dense parent: (a) GroupOverride with every neuron selected = the whole-MLP SetOverride patch; (b) GroupOverride
          = the engine's own Override(value='source') with a neuron-level selection, bit for bit (same rows); (c) empty selection = F(B).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import types
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT3 = ROOT / "results/relp_p11/moe/x3"
OUT4 = ROOT / "results/relp_p11/moe/x4"
H = "/opt/dlami/nvme/hf/hub"
MODEL_DIRS = {
    "llamamoe2_top2": f"{H}/models--llama-moe--LLaMA-MoE-v2-3_8B-2_8-sft/snapshots/4f1c13a24d3fdd3f074c965194c5b67870fcbcab",
    "llamamoe2_res": f"{H}/models--llama-moe--LLaMA-MoE-v2-3_8B-residual-sft/snapshots/a7c9b55c155a64d21a810cfe26ddeee74998b202",
    "llama3_8b_instruct": f"{H}/models--NousResearch--Meta-Llama-3-8B-Instruct/snapshots/53346005fb0ef11d3b6a83b12c895cca40156b6c",
    "qwen3_4b": f"{H}/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539",
    "mistral7b": f"{H}/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da",
    "llama31_8b": f"{H}/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f",
}


# ======================================================================================================================
# neuron-group patches at one position (dense engines: expert 0 = the whole MLP)
# ======================================================================================================================
@dataclass
class GroupOverride:
    rows: object        # long [n] intervened rows of the group
    pos: int
    mask: object        # bool [n, I] neurons whose q is replaced by the source run's
    src: object         # LayerOut of the source group at this layer (pairs=True: .q [N_src, k, I])
    src_rows: object    # long [n]


def _grp_layer(self, h, w, cos, sin, mask, relp=False, pairs=False, override=None, out_patch=None):
    import torch
    import torch.nn.functional as F
    from moetrace.relp_moe_stream import LayerOut
    ovs = [] if override is None else (list(override) if isinstance(override, (list, tuple)) else [override])
    gos = [o_ for o_ in ovs if isinstance(o_, GroupOverride)]
    rest = [o_ for o_ in ovs if not isinstance(o_, GroupOverride)]
    if not gos:
        return type(self).layer(self, h, w, cos, sin, mask, relp, pairs, rest or None, out_patch)
    B, T, Hd = h.shape
    a = self.attention(self.rms(h, w.ln1, relp), w, cos, sin, mask, relp)
    h = h + a
    xf = self.rms(h, w.ln2, relp).view(-1, Hd)
    topi, topw = self.route(xf, w)
    o, qp, cp = self.experts(xf, topi, topw, w, relp, True)
    rec = LayerOut(topi=topi, topw=topw, q=qp, c=cp)
    o = o.view(B, T, Hd)
    for ov in rest:
        o = self._apply_override(o, rec, w, ov)
    for go in gos:
        if go.rows.numel() == 0:
            continue
        tok = go.rows * T + go.pos
        q_l = qp[tok, 0]                                             # [n, I] live q (dense: k = 1, weight 1)
        q_s = go.src.q[go.src_rows * T + go.pos, 0].to(q_l.dtype)
        qn = torch.where(go.mask, q_s, q_l)
        val = F.linear(qn.to(o.dtype), w.down[0])                    # = the engine's W_down q_final for partial replacement
        o = o.clone()
        o[go.rows, go.pos] = val.to(o.dtype)
    if out_patch is not None:
        mk, val = out_patch
        o = torch.where(mk[..., None], val.to(o.dtype), o)
    rec.out = o.detach()
    return h + o, rec


def grp_view(m):
    mv = copy.copy(m)
    mv.layer = types.MethodType(_grp_layer, mv)
    return mv


def group_subset_margins(m, A, Bb, target, foil, pos, layers, pair_idx, sel, members, group_rows=1024, log=print):
    """F of input B of pair pair_idx[r] with, at each layer layers[j], the neurons of the groups g with sel[r, j, g] replaced by the
    A run's at position pos. sel bool [R, nL, G]; members {layer: bool [G, I]} (CPU). Rows of one pair stay in one batch group
    (rows sorted by pair). Returns {'margin' [R], 'margin_A' [n], 'margin_B' [n]}."""
    import numpy as np
    import torch
    from moetrace.relp_moe_stream import Group, forward_pass
    n, T = A.shape
    dev = m.dev
    pair_idx = np.asarray(pair_idx)
    R = len(pair_idx)
    base = Group("base", torch.cat([A, Bb]), list(target) * 2, list(foil) * 2, pairs=True, keep=set())
    if R and np.any(np.diff(pair_idx) < 0):
        raise ValueError("rows must be sorted by pair")
    ends = (np.flatnonzero(np.r_[pair_idx[1:] != pair_idx[:-1], True]) + 1).tolist() if R else []
    bounds, g0, prev = [0], 0, 0
    for s in ends:
        if s - g0 > group_rows and prev > g0:
            bounds.append(prev)
            g0 = prev
        prev = s
    bounds.append(R)
    memb = {l: members[l].to(dev).float() for l in layers}
    groups = []
    for gi in range(len(bounds) - 1):
        r0, r1 = bounds[gi], bounds[gi + 1]
        pi = torch.as_tensor(pair_idx[r0:r1], dtype=torch.long)
        sg = sel[r0:r1].to(dev)
        pid = pi.to(dev)

        def ofn(l, w, st, sg=sg, pid=pid):
            if l not in layers:
                return None
            sl = sg[:, layers.index(l)]                              # [r, G]
            act = torch.where(sl.any(-1))[0]
            if act.numel() == 0:
                return None
            mk = (sl[act].float() @ memb[l]) > 0                     # [n_act, I]
            return GroupOverride(rows=act, pos=pos, mask=mk, src=st["layer_out"]["base"], src_rows=pid[act])
        groups.append(Group(f"s{gi}", Bb[pi], [target[i] for i in pi.tolist()], [foil[i] for i in pi.tolist()], override_fn=ofn))
    log(f"group_subset_margins: {R} rows in {len(groups)} groups")
    forward_pass(grp_view(m), [base] + groups)
    return {"margin": torch.cat([g.delta.float().cpu() for g in groups]) if groups else torch.zeros(0),
            "margin_A": base.delta[:n].float().cpu(), "margin_B": base.delta[n:].float().cpu()}


# ======================================================================================================================
# plans
# ======================================================================================================================
def sampled_plan(nu, n_perm, rng, extra=()):
    from moetrace import relp_moe_p10_methods as M
    full = (1 << nu) - 1
    ms = {0, full}
    for x in range(nu):
        ms.add(1 << x)
        ms.add(full & ~(1 << x))
        for y in range(x + 1, nu):
            ms.add((1 << x) | (1 << y))
            ms.add(full & ~((1 << x) | (1 << y)))
    pl = M.permutation_plan(nu, n_perm, rng)
    ms.update(int(x) for x in M.prefix_masks(pl).ravel())
    ms.update(int(x) for x in extra)
    return sorted(ms), pl


# ======================================================================================================================
# setup
# ======================================================================================================================
def setup(key, task, pairs, dtype="bfloat16"):
    """(engine, R module, S module, rows, A, Bb, target, foil, pos, identity) with the verification gate of the Phase-7 runners."""
    import torch
    from moetrace import relp_sva as S
    import relp_p10_llamamoe_engine as LME
    R = LME.install()                                   # dense Qwen3 / Mistral / Llama + LLaMA-MoE dispatch, identity extras
    from moetrace import relp_moe_p8
    md = Path(MODEL_DIRS[key])
    mdir = ROOT / f"data/relp_sva/{key}_paper_v1"
    meta, _ = S.read_split(mdir, task, "calibration")
    S.check_tokenizer_files(md, meta)
    m = relp_moe_p8.RuleRelP(str(md), device="cuda", dtype=getattr(torch, dtype))
    ident = R.identity(m, md, S)
    vf = ROOT / f"results/relp_sva_moe/{key}/paper/{task}/verify/verification.json"
    v = json.loads(vf.read_text())
    if not v.get("passed") or v["identity"] != ident or v["task"] != task or v["manifest_sha256"] != S.sha(mdir / "manifest.json"):
        diff = sorted(k_ for k_ in set(v["identity"]) | set(ident) if v["identity"].get(k_) != ident.get(k_))
        raise SystemExit(f"Verification is failed, stale, or for another model/task/manifest/runtime (differs: {diff})")
    _, rows = S.read_split(mdir, task, "discovery")
    rows = rows[:pairs] if pairs > 0 else rows
    A, Bb = R.ids_tensor(rows), R.ids_tensor(rows, True)
    poss = {tuple(r["changed_positions"]) for r in rows}
    if len(poss) != 1 or len(next(iter(poss))) != 1:
        raise SystemExit(f"needs one changed position shared by all rows, got {poss}")
    pos = next(iter(poss))[0]
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    return m, R, S, rows, A, Bb, tg, fo, pos, ident, vf


def write_game(out, plan_rows, mg, units_df, cases_df, perms, S, meta):
    import numpy as np
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"pair": [i for i, _ in plan_rows], "mask": np.array([mk for _, mk in plan_rows], dtype=np.int64),
                  "size": [bin(mk).count("1") for _, mk in plan_rows], "margin": mg}).to_parquet(out / "subsets.parquet", index=False)
    units_df.to_parquet(out / "units.parquet", index=False)
    cases_df.to_parquet(out / "cases.parquet", index=False)
    np.savez_compressed(out / "perms.npz", **{f"pair{i}": pl for i, pl in perms.items()})
    S.write_json(out / "run_meta.json", meta)


def is_complete(out):
    f = out / "run_meta.json"
    return f.exists() and json.loads(f.read_text()).get("status") == "complete"


# ======================================================================================================================
# commands
# ======================================================================================================================
def cmd_moe(a):
    import numpy as np
    import pandas as pd
    import torch
    from moetrace import relp_moe_p10_methods as M
    out = OUT3 / a.model / a.task / "moe"
    if is_complete(out):
        print("complete; nothing to do")
        return
    t0 = time.time()
    m, R, S, rows, A, Bb, tg, fo, pos, ident, vf = setup(a.model, a.task, a.pairs)
    layers = [0, 1, 2]
    n, T = A.shape
    ta, tb = M.early_routes(m, A, Bb, max(layers))
    units = []
    for i in range(n):
        u = []
        for l in layers:
            sa, sb = set(ta[l, i, pos].tolist()), set(tb[l, i, pos].tolist())
            u += [(l, e, int(e in sa), int(e in sb)) for e in sorted(sa | sb)]
        units.append(u)
    rng = np.random.default_rng(a.seed)
    plan, perms, mode = [], {}, []
    for i in range(n):
        nu = len(units[i])
        if nu <= a.max_exact:
            masks = list(range(1 << nu))
            mode.append("exact")
        else:
            masks, pl = sampled_plan(nu, a.perms, rng)
            perms[i] = pl
            mode.append("sampled")
        plan += [(i, mk) for mk in masks]
    Sx = torch.zeros(len(plan), len(layers), m.E, dtype=torch.bool)
    for r_, (i, mk) in enumerate(plan):
        for x, (l, e, _, _) in enumerate(units[i]):
            if mk >> x & 1:
                Sx[r_, layers.index(l), e] = True
    print(f"moe {a.model} {a.task}: units per pair {min(map(len, units))}-{max(map(len, units))}; {len(plan)} rows", flush=True)
    res = M.subset_margins(m, A, Bb, tg, fo, pos, layers, np.array([i for i, _ in plan]), Sx, group_rows=a.group_rows,
                           log=lambda s_: print(s_, flush=True))
    mism = int((res["routes_A"][:, :, pos] != ta[layers][:, :, pos]).any(-1).sum() + (res["routes_B"][:, :, pos] != tb[layers][:, :, pos]).any(-1).sum())
    U = pd.DataFrame([dict(pair=i, row_id=rows[i]["row_id"], unit=x, layer=l, expert=e, active_A=bool(aa), active_B=bool(bb))
                      for i in range(n) for x, (l, e, aa, bb) in enumerate(units[i])])
    C = pd.DataFrame({"pair": range(n), "row_id": [r["row_id"] for r in rows], "margin_A": res["margin_A"].numpy(),
                      "margin_B": res["margin_B"].numpy(), "n_units": [len(u) for u in units], "mode": mode})
    write_game(out, plan, res["margin"].numpy(), U, C, perms, S, {
        "utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "status": "complete", "seconds": time.time() - t0,
        "model": a.model, "task": a.task, "identity": ident, "verification_sha256": S.sha(vf), "script_sha256": S.sha(__file__),
        "rows": n, "layers": layers, "position": pos, "subset_rows": len(plan), "max_exact": a.max_exact, "perms": a.perms,
        "route_mismatch_base_vs_units": mism,
        "semantics": "X8: margin of B with the selected experts' contributions at (layer, changed position) replaced by A's (complete "
                     "replacement; downstream routing recomputed); residual model: engine expert 7 = the always-on residual MLP"})
    print(f"moe done {time.time() - t0:.0f}s", flush=True)


def load_members(partition, layers, I):
    import pandas as pd
    import torch
    mp = pd.read_parquet(OUT3 / f"map_{partition}.parquet")
    G = int(mp.group.max()) + 1
    mem = {}
    for l in layers:
        x = mp[mp.layer == l]
        t = torch.zeros(G, I, dtype=torch.bool)
        t[torch.as_tensor(x.group.values, dtype=torch.long), torch.as_tensor(x.parent.values, dtype=torch.long)] = True
        assert int(t.sum()) == I and bool((t.sum(0) == 1).all()), "partition is not a bijection"
        mem[l] = t
    return mem, G


def cmd_parent(a):
    import numpy as np
    import pandas as pd
    import torch
    key = "llama3_8b_instruct"
    games = [g for g in a.games if not is_complete(OUT3 / key / a.partition / a.task / g)]
    if not games:
        print("complete; nothing to do")
        return
    t0 = time.time()
    m, R, S, rows, A, Bb, tg, fo, pos, ident, vf = setup(key, a.task, a.pairs)
    layers = [0, 1, 2]
    n = A.shape[0]
    mem, G = load_members(a.partition, layers, m.I)
    rng = np.random.default_rng(a.seed)
    for game in games:
        out = OUT3 / key / a.partition / a.task / game
        t1 = time.time()
        if game == "routed":
            mu = pd.read_parquet(OUT3 / a.partition / a.task / "moe/units.parquet")
            units = [[(int(r.layer), int(r.expert), bool(r.active_A), bool(r.active_B)) for r in mu[mu.pair == i].sort_values("unit").itertuples()]
                     for i in range(n)]
        else:
            units = [[(0, g, True, True) for g in range(G)] + [(1, -1, True, True), (2, -1, True, True)] for _ in range(n)]
        plan, perms, mode = [], {}, []
        for i in range(n):
            nu = len(units[i])
            if nu <= a.max_exact:
                masks = list(range(1 << nu))
                mode.append("exact")
            else:
                masks, pl = sampled_plan(nu, a.perms, rng)
                perms[i] = pl
                mode.append("sampled")
            plan += [(i, mk) for mk in masks]
        sel = torch.zeros(len(plan), len(layers), G, dtype=torch.bool)
        for r_, (i, mk) in enumerate(plan):
            for x, (l, g, _, _) in enumerate(units[i]):
                if mk >> x & 1:
                    if g < 0:
                        sel[r_, layers.index(l), :] = True        # the whole MLP of that layer
                    else:
                        sel[r_, layers.index(l), g] = True
        print(f"parent {a.partition} {a.task} {game}: {len(plan)} rows", flush=True)
        res = group_subset_margins(m, A, Bb, tg, fo, pos, layers, np.array([i for i, _ in plan]), sel, mem, group_rows=a.group_rows,
                                   log=lambda s_: print(s_, flush=True))
        U = pd.DataFrame([dict(pair=i, row_id=rows[i]["row_id"], unit=x, layer=l, expert=g, active_A=aa, active_B=bb)
                          for i in range(n) for x, (l, g, aa, bb) in enumerate(units[i])])
        C = pd.DataFrame({"pair": range(n), "row_id": [r["row_id"] for r in rows], "margin_A": res["margin_A"].numpy(),
                          "margin_B": res["margin_B"].numpy(), "n_units": [len(u) for u in units], "mode": mode})
        write_game(out, plan, res["margin"].numpy(), U, C, perms, S, {
            "utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "status": "complete", "seconds": time.time() - t1,
            "model": key, "partition": a.partition, "game": game, "task": a.task, "identity": ident, "verification_sha256": S.sha(vf),
            "script_sha256": S.sha(__file__), "rows": n, "layers": layers, "position": pos, "subset_rows": len(plan),
            "semantics": "players = neuron groups of the parent's MLP (partition of the MoE, recovered by weight matching: "
                         "results/relp_p11/moe/x3/map_<partition>.parquet); a selected group's neurons get q := A's q at the changed "
                         "position, MLP output := W_down q (expert = -1: the whole MLP of that layer); downstream recomputed",
            "game_def": {"routed": "groups of the experts that are players in the MoE game of the same pair (units.parquet of `moe`)",
                         "all": "8 groups of layer 0 + whole layer-1 MLP + whole layer-2 MLP"}[game]})
        print(f"parent {game} done {time.time() - t1:.0f}s", flush=True)
    print(f"parent done {time.time() - t0:.0f}s", flush=True)


def load_neuron_scores(key, task, pos, I):
    """{method: float64 [I]} layer-0 neuron scores at the changed position (mean over the discovery pairs) from Phase 10 p10_neurons."""
    import numpy as np
    z = np.load(ROOT / f"results/relp_sva_moe/{key}/paper/{task}/p10_neurons/neurons.npz")
    shp = tuple(int(x) for x in z["shape"])       # [L, T, E, I]
    out = {}
    for meth in [str(x) for x in z["methods"]]:
        v = np.zeros(int(np.prod(shp)))
        v[z[f"{meth}_idx"]] = z[f"{meth}_val"]
        out[meth] = v.reshape(shp)[0, pos, 0, :I].astype(np.float64)
    return out


def cmd_neurons(a):
    import numpy as np
    import pandas as pd
    import torch
    out = OUT4 / a.model / a.task
    if is_complete(out):
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, R, S, rows, A, Bb, tg, fo, pos, ident, vf = setup(a.model, a.task, a.pairs)
    n, I = A.shape[0], m.I
    sc = load_neuron_scores(a.model, a.task, pos, I)
    lay = [0]
    # ---- stage 1: exact single-neuron patches of the candidate pool
    pool = []
    for meth in ("ig_path", "ig_std", "relp_B"):
        if meth in sc:
            pool += np.argsort(-np.abs(sc[meth]), kind="stable")[:a.pool].tolist()
    pool = sorted(set(int(x) for x in pool))
    P = len(pool)
    plan1 = [(i, j) for i in range(n) for j in range(-1, P)]                 # -1 = empty set (F(B) in the same batch)
    sel = torch.zeros(len(plan1), 1, P + 1, dtype=torch.bool)
    for r_, (i, j) in enumerate(plan1):
        if j >= 0:
            sel[r_, 0, j] = True
    mem = torch.zeros(P + 1, I, dtype=torch.bool)
    for j, nn_ in enumerate(pool):
        mem[j, nn_] = True
    mem[P] = True                                                             # unused here (whole MLP)
    r1 = group_subset_margins(m, A, Bb, tg, fo, pos, lay, np.array([i for i, _ in plan1]), sel, {0: mem}, group_rows=a.group_rows,
                              log=lambda s_: print(s_, flush=True))
    mg1 = r1["margin"].numpy().reshape(n, P + 1)
    single = mg1[:, 1:] - mg1[:, :1]                                           # [n, P]
    pd.DataFrame({"neuron": np.repeat(pool, 1), "exact_mean": single.mean(0), "exact_sd": single.std(0),
                  **{f"score_{k_}": v_[pool] for k_, v_ in sc.items()}}).to_parquet(out / "singles.parquet", index=False)
    np.save(out / "singles_per_pair.npy", single.astype(np.float32))
    # ---- stage 2: players
    ex_order = [pool[j] for j in np.argsort(-single.mean(0), kind="stable")]
    ig_order = np.argsort(-sc["ig_path"], kind="stable").tolist()             # signed: helpful first
    players = list(dict.fromkeys(ex_order[:a.top_exact] + [x for x in ig_order[:a.top_ig]]))
    nP = len(players)
    mem2 = torch.zeros(nP + 1, I, dtype=torch.bool)
    for j, nn_ in enumerate(players):
        mem2[j, nn_] = True
    mem2[nP] = True
    mem2[nP, players] = False                                                 # 'rest of the layer-0 MLP'
    nu = nP + 1
    rng = np.random.default_rng(a.seed)
    plan2, perms = [], {}
    # budget curves (stage 4) in the same pass: top-k neurons by exact single effect / by IG, as extra groups
    budgets = [k_ for k_ in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192) if k_ < I] + [I]
    for i in range(n):
        masks, pl = sampled_plan(nu, a.perms, rng)
        perms[i] = pl
        plan2 += [(i, mk) for mk in masks]
    sel2 = torch.zeros(len(plan2), 1, nu, dtype=torch.bool)
    for r_, (i, mk) in enumerate(plan2):
        for x in range(nu):
            if mk >> x & 1:
                sel2[r_, 0, x] = True
    r2 = group_subset_margins(m, A, Bb, tg, fo, pos, lay, np.array([i for i, _ in plan2]), sel2, {0: mem2}, group_rows=a.group_rows,
                              log=lambda s_: print(s_, flush=True))
    U = pd.DataFrame([dict(pair=i, row_id=rows[i]["row_id"], unit=x, layer=0, expert=(players[x] if x < nP else -1),
                           active_A=True, active_B=True) for i in range(n) for x in range(nu)])
    C = pd.DataFrame({"pair": range(n), "row_id": [r["row_id"] for r in rows], "margin_A": r2["margin_A"].numpy(),
                      "margin_B": r2["margin_B"].numpy(), "n_units": [nu] * n, "mode": ["sampled"] * n})
    write_game(out / "game", plan2, r2["margin"].numpy(), U, C, perms, S, {"status": "complete", "players": players,
               "rest_player": nP, "note": "expert column = parent neuron index; -1 = the rest of the layer-0 MLP"})
    # ---- stage 3: exact sub-game of the top --sub neurons by exact single effect (others unpatched)
    subp = ex_order[:a.sub]
    ns = len(subp)
    plan3 = [(i, mk) for i in range(min(n, a.sub_pairs)) for mk in range(1 << ns)]
    mem3 = torch.zeros(ns, I, dtype=torch.bool)
    for j, nn_ in enumerate(subp):
        mem3[j, nn_] = True
    sel3 = torch.zeros(len(plan3), 1, ns, dtype=torch.bool)
    for r_, (i, mk) in enumerate(plan3):
        for x in range(ns):
            if mk >> x & 1:
                sel3[r_, 0, x] = True
    r3 = group_subset_margins(m, A, Bb, tg, fo, pos, lay, np.array([i for i, _ in plan3]), sel3, {0: mem3}, group_rows=a.group_rows,
                              log=lambda s_: print(s_, flush=True))
    n3 = min(n, a.sub_pairs)
    U3 = pd.DataFrame([dict(pair=i, row_id=rows[i]["row_id"], unit=x, layer=0, expert=subp[x], active_A=True, active_B=True)
                       for i in range(n3) for x in range(ns)])
    C3 = pd.DataFrame({"pair": range(n3), "row_id": [r["row_id"] for r in rows[:n3]], "margin_A": r3["margin_A"].numpy()[:n3],
                       "margin_B": r3["margin_B"].numpy()[:n3], "n_units": [ns] * n3, "mode": ["exact"] * n3})
    write_game(out / "sub", plan3, r3["margin"].numpy(), U3, C3, {}, S, {"status": "complete", "players": subp})
    # ---- stage 4: budget curves
    orders = {"exact": ex_order + [x for x in ig_order if x not in set(ex_order)],
              "ig": ig_order, "ig_abs": np.argsort(-np.abs(sc["ig_path"]), kind="stable").tolist()}
    names = [(o, k_) for o in orders for k_ in budgets]
    mem4 = torch.zeros(len(names), I, dtype=torch.bool)
    for j, (o, k_) in enumerate(names):
        mem4[j, orders[o][:k_]] = True
    plan4 = [(i, j) for i in range(n) for j in range(-1, len(names))]
    sel4 = torch.zeros(len(plan4), 1, len(names), dtype=torch.bool)
    for r_, (i, j) in enumerate(plan4):
        if j >= 0:
            sel4[r_, 0, j] = True
    r4 = group_subset_margins(m, A, Bb, tg, fo, pos, lay, np.array([i for i, _ in plan4]), sel4, {0: mem4}, group_rows=a.group_rows,
                              log=lambda s_: print(s_, flush=True))
    mg4 = r4["margin"].numpy().reshape(n, len(names) + 1)
    pd.DataFrame([dict(pair=i, order=o, k=k_, value=float(mg4[i, j + 1] - mg4[i, 0]), D=float(r4["margin_A"][i] - r4["margin_B"][i]))
                  for i in range(n) for j, (o, k_) in enumerate(names)]).to_parquet(out / "budget.parquet", index=False)
    S.write_json(out / "run_meta.json", {
        "utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "status": "complete", "seconds": time.time() - t0,
        "model": a.model, "task": a.task, "identity": ident, "verification_sha256": S.sha(vf), "script_sha256": S.sha(__file__),
        "rows": n, "position": pos, "pool": pool, "players": players, "sub_players": subp, "budgets": budgets,
        "semantics": "layer-0 MLP neurons at the changed position: q := A's q (the down-projection input), output := W_down q; "
                     "downstream recomputed; game players = neurons + the rest of the layer-0 MLP (one player)"})
    print(f"neurons done {time.time() - t0:.0f}s", flush=True)


def cmd_verify(a):
    import numpy as np
    import torch
    from moetrace import relp_moe_p10_methods as M
    from moetrace.relp_moe_stream import Group, Override, forward_pass
    key = a.model
    m, R, S, rows, A, Bb, tg, fo, pos, ident, vf = setup(key, a.task, a.pairs)
    n, T = A.shape
    I = m.I
    layers = [0, 1, 2]
    g = torch.Generator().manual_seed(0)
    G = 8
    mem = {l: torch.zeros(G, I, dtype=torch.bool) for l in layers}
    perm = torch.randperm(I, generator=g)
    for l in layers:
        for j in range(G):
            mem[l][j, perm[j::G]] = True
    # (a) all groups at layer l vs whole-MLP SetOverride; (c) empty
    plan = [(i, c) for i in range(n) for c in range(4)]          # c: 0 empty, 1-3 = all groups at layer c-1
    sel = torch.zeros(len(plan), 3, G, dtype=torch.bool)
    Sx = torch.zeros(len(plan), 3, 1, dtype=torch.bool)
    for r_, (i, c) in enumerate(plan):
        if c:
            sel[r_, c - 1] = True
            Sx[r_, c - 1, 0] = True
    rg = group_subset_margins(m, A, Bb, tg, fo, pos, layers, np.array([i for i, _ in plan]), sel, mem)
    rs = M.subset_margins(m, A, Bb, tg, fo, pos, layers, np.array([i for i, _ in plan]), Sx)
    dg, ds = rg["margin"].numpy(), rs["margin"].numpy()
    c = np.array([c for _, c in plan])
    res = {"a_whole_layer_max_abs_diff": float(np.abs(dg - ds)[c > 0].max()), "a_whole_layer_mean_effect": float((ds - np.repeat(ds[c == 0], 4))[c > 0].mean()),
           "c_empty_vs_B_max_abs_diff": float(np.abs(dg[c == 0] - rg["margin_B"].numpy()).max())}
    # (b) random group subsets: GroupOverride vs the engine's Override(value='source') with a neuron-level S (same rows)
    rng = np.random.default_rng(1)
    picks = [(i, int(rng.integers(1, 1 << (3 * G)))) for i in range(n)]
    selb = torch.zeros(n, 3, G, dtype=torch.bool)
    for r_, (i, mk) in enumerate(picks):
        for b in range(3 * G):
            if mk >> b & 1:
                selb[r_, b // G, b % G] = True
    rgb = group_subset_margins(m, A, Bb, tg, fo, pos, layers, np.arange(n), selb, mem, group_rows=10 ** 6)
    base = Group("base", torch.cat([A, Bb]), list(tg) * 2, list(fo) * 2, pairs=True, keep=set())
    dev = m.dev

    def ofn(l, w, st):
        if l not in layers:
            return None
        sl = selb[:, layers.index(l)].to(dev)
        act = sl.any(-1)
        if not bool(act.any()):
            return None
        mk = (sl.float() @ mem[l].to(dev).float()) > 0                  # [n, I]
        Sfull = torch.zeros(n, T, 1, I, dtype=torch.bool, device=dev)
        Sfull[:, pos, 0] = mk
        return Override(rows=act, S=Sfull[act], value="source", src=st["layer_out"]["base"], src_rows=torch.where(act)[0])
    ge = Group("eng", Bb, list(tg), list(fo), override_fn=ofn)
    forward_pass(m, [base, ge])
    de = ge.delta.float().cpu().numpy()
    res["b_engine_override_max_abs_diff"] = float(np.abs(de - rgb["margin"].numpy()).max())
    res["b_bit_identical"] = bool((de == rgb["margin"].numpy()).all())
    res["b_mean_effect"] = float((rgb["margin"].numpy() - rgb["margin_B"].numpy()).mean())
    out = OUT3 / "verify"
    out.mkdir(parents=True, exist_ok=True)
    S.write_json(out / f"verify_{key}_{a.task}.json", {"utc": datetime.now(timezone.utc).isoformat(), "rows": n, "identity": ident, **res})
    print(json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("moe", "parent", "neurons", "verify"))
    ap.add_argument("--model", default="llama3_8b_instruct")
    ap.add_argument("--partition", choices=("llamamoe2_top2", "llamamoe2_res"))
    ap.add_argument("--games", nargs="+", default=["routed", "all"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--max-exact", type=int, default=12)
    ap.add_argument("--perms", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--group-rows", type=int, default=1024)
    ap.add_argument("--pool", type=int, default=64, help="neurons: candidates per scoring method")
    ap.add_argument("--top-exact", type=int, default=8)
    ap.add_argument("--top-ig", type=int, default=8)
    ap.add_argument("--sub", type=int, default=10)
    ap.add_argument("--sub-pairs", type=int, default=20)
    a = ap.parse_args()
    {"moe": cmd_moe, "parent": cmd_parent, "neurons": cmd_neurons, "verify": cmd_verify}[a.command](a)


if __name__ == "__main__":
    main()
