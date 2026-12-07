"""Phase 10, agent p10-methods (docs/relp_moe_phase10_plan.md, items X2, X6, X8, X10). Imports the verified engines
(moetrace/relp_moe_stream.py, relp_moe_p8.py, relp_moe_p9.py, relp_dense_stream.py) and edits none of them.

X8  joint effects at the early site
    SetOverride / set_view   exact patch of a SET of expert units at one position per row (complete replacement of each
                             selected expert's contribution by the source run's, as relp_moe_patch / the Override 'source'
                             semantics: an expert routed only in the source is injected, one routed only live is removed);
                             works on MoE and dense engines (dense: expert 0 = the whole MLP output at the position).
    early_routes             top-k sets of the A and B rows at the first layers (same batch composition as the patch pass)
    subset_margins           metric of every (pair, subset) row in one streamed pass
    shapley_exact, interactions_exact, banzhaf_exact, greedy_exact, best_k_exact      (CPU, from all 2^n subset values)
    permutation_plan, shapley_permutations                                             (CPU, sampled antithetic permutations)
X2  ig_activations_sel       IG over the selected layers' own MoE outputs (Marks et al. 2024 eq. 4), gradients at the N + 1
                             points alpha = 0, 1/N, ..., 1, so that one run gives the left Riemann sum from B (ours; =
                             relp_moe_p9.ig_activations for all layers) and from A (the authors' convention: alpha from the clean
                             run), per backward rule (grad_rw = true gradient; relp = the authors' hybrid "RelP grad + IG")
X6 / X10 path_triples_ends, standard_triples_ends   triples for relp_moe_p8.multi_backward that give the path-integral and the
                             standard (EAP-IG) form anchored at B (left Riemann), at A (right Riemann) and the trapezoid, from one
                             forward of relp_moe_p8.path_forward; stacked so that one reverse stream serves all conventions.
"""
from __future__ import annotations

import copy
import math
import types
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

# engine imports are local to the GPU functions, so that the CPU game helpers import without safetensors


# ======================================================================================================================
# X8: set patches at one position
# ======================================================================================================================
@dataclass
class SetOverride:
    """Complete replacement of a set of experts' contributions at one position per intervened row.
    rows [n] long: intervened rows of the group; pos [n] long: the position of each row; S [n, E] bool: experts whose
    contribution is replaced by the source run's (0 if not routed there); src: the source group's LayerOut of this layer
    (needs .topi and .c, i.e. the source group runs with pairs=True); src_rows [n] long: row index in the source group."""
    rows: torch.Tensor
    pos: torch.Tensor
    S: torch.Tensor
    src: object                   # relp_moe_stream.LayerOut
    src_rows: torch.Tensor


def _apply_set(m, o, xf, topi, topw, w, ov: SetOverride):
    B, T, H = o.shape
    if ov.rows.numel() == 0:
        return o
    tok = ov.rows * T + ov.pos
    ti_l, tw_l = topi[tok], topw[tok]
    _, _, c_l = m.experts(xf[tok], ti_l, tw_l, w, False, True)          # live contributions [n, k, H] (engine expert loop)
    stok = ov.src_rows * T + ov.pos
    ti_s, c_s = ov.src.topi[stok], ov.src.c[stok]
    E = m.E
    sel_l = ov.S.gather(1, ti_l)
    sel_s = ov.S.gather(1, ti_s)
    exp = torch.cat([ti_l, ti_s], 1)
    valid = torch.cat([~sel_l, sel_s], 1)
    contrib = torch.cat([c_l, c_s.to(c_l.dtype)], 1)
    # accumulate in ascending expert order from zeros (as the HF loop's index_add_ and the engine's Override)
    order = torch.argsort(torch.where(valid, exp, torch.full_like(exp, E + 1)), dim=1, stable=True)
    contrib = torch.gather(contrib, 1, order[..., None].expand(-1, -1, H))
    vs = torch.gather(valid, 1, order)
    acc = torch.zeros(tok.numel(), H, dtype=o.dtype, device=o.device)
    for s in range(contrib.shape[1]):
        acc = acc + torch.where(vs[:, s, None], contrib[:, s], torch.zeros_like(contrib[:, s]))
    o = o.clone()
    o[ov.rows, ov.pos] = acc
    return o


def _set_layer(self, h, w, cos, sin, mask, relp=False, pairs=False, override=None, out_patch=None):
    """StreamRelP.layer (same operations) that also applies SetOverride objects; other overrides go to the engine."""
    ovs = [] if override is None else (list(override) if isinstance(override, (list, tuple)) else [override])
    sets = [o_ for o_ in ovs if isinstance(o_, SetOverride)]
    rest = [o_ for o_ in ovs if not isinstance(o_, SetOverride)]
    if not sets:
        return type(self).layer(self, h, w, cos, sin, mask, relp, pairs, rest or None, out_patch)
    from .relp_moe_stream import LayerOut
    B, T, H = h.shape
    a = self.attention(self.rms(h, w.ln1, relp), w, cos, sin, mask, relp)
    h = h + a
    xf = self.rms(h, w.ln2, relp).view(-1, H)
    topi, topw = self.route(xf, w)
    o, qp, cp = self.experts(xf, topi, topw, w, relp, pairs or bool(rest))
    rec = LayerOut(topi=topi, topw=topw, q=qp, c=cp)
    o = o.view(B, T, H)
    for ov in rest:
        o = self._apply_override(o, rec, w, ov)
    for ov in sets:
        o = _apply_set(self, o, xf, topi, topw, w, ov)
    if out_patch is not None:
        mk, val = out_patch
        o = torch.where(mk[..., None], val.to(o.dtype), o)
    rec.out = o.detach()
    return h + o, rec


def set_view(m):
    """A shallow copy of the engine whose layer() also applies SetOverride objects (the engine object is not changed)."""
    mv = copy.copy(m)
    mv.layer = types.MethodType(_set_layer, mv)
    return mv


def stream_layers(m, layers):
    """Iterate only the given layers of the checkpoint (whole iteration, so the prefetch thread ends cleanly), with the
    per-layer addition of the dense engine (its constant one-expert router). m.stream() resets the layer list later."""
    m.streamer.layers = list(layers)
    for l, w in iter(m.streamer):
        if getattr(m, "dense", False):
            w.router = m._router0
        yield l, w
        del w


def early_routes(m, A, Bb, upto: int):
    """Top-k sets of the rows [A; B] at layers 0..upto (one batch, the composition of subset_margins' base group).
    Returns (topi_A [upto + 1, n, T, k], topi_B [...]) on the CPU."""
    n, T = A.shape
    out = []
    with torch.no_grad():
        h = F.embedding(torch.cat([A, Bb]).to(m.dev), m.embed)
        cos, sin = m.rope(T, h)
        mask = m.causal_mask(2 * n, T, h.dtype)
        for l, w in stream_layers(m, range(upto + 1)):
            h, rec = m.layer(h, w, cos, sin, mask)
            out.append(rec.topi.view(2 * n, T, -1).cpu())
            del w, rec
    ti = torch.stack(out)
    return ti[:, :n], ti[:, n:]


def subset_margins(m, A, Bb, target, foil, pos: int, layers: list, pair_idx, S: torch.Tensor, group_rows: int = 2048,
                   log=print) -> dict:
    """Metric F of the input B of pair pair_idx[r] with the experts S[r, j] (bool [R, len(layers), E]) at layer layers[j]
    and position pos replaced by the A run's (complete replacement; downstream routing recomputed). Rows of one pair stay
    in one group (one batch), so that v(S) = F(S) - F(empty set) is computed within one batch composition when the empty
    set is one of the pair's rows. Returns {'margin' float32 [R], 'margin_A' [n], 'margin_B' [n], 'routes_A' / 'routes_B'
    [len(layers), n, T, k] (base group's routing, for the unit check)}."""
    from .relp_moe_stream import Group, forward_pass
    n, T = A.shape
    dev = m.dev
    pair_idx = np.asarray(pair_idx)
    R = len(pair_idx)
    layers = list(layers)
    base = Group("base", torch.cat([A, Bb]), list(target) * 2, list(foil) * 2, pairs=True, keep=set(), record_route=True)
    # groups of whole pairs (rows must be sorted by pair), about group_rows rows each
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
    groups = []
    for gi in range(len(bounds) - 1):
        r0, r1 = bounds[gi], bounds[gi + 1]
        pi = torch.as_tensor(pair_idx[r0:r1], dtype=torch.long)
        Sg = S[r0:r1].to(dev)
        pid = pi.to(dev)

        def ofn(l, w, st, Sg=Sg, pid=pid):
            if l not in layers:
                return None
            Sl = Sg[:, layers.index(l)]
            act = torch.where(Sl.any(-1))[0]
            if act.numel() == 0:
                return None
            return SetOverride(rows=act, pos=torch.full_like(act, pos), S=Sl[act], src=st["layer_out"]["base"],
                               src_rows=pid[act])
        groups.append(Group(f"s{gi}", Bb[pi], [target[i] for i in pi.tolist()], [foil[i] for i in pi.tolist()],
                            override_fn=ofn))
    log(f"subset_margins: {R} rows in {len(groups)} groups")
    forward_pass(set_view(m), [base] + groups)
    rt = torch.stack([base.routes[l][0] for l in layers])                    # [len(layers), 2n, T, k]
    return {"margin": torch.cat([g.delta.float().cpu() for g in groups]), "margin_A": base.delta[:n].float().cpu(),
            "margin_B": base.delta[n:].float().cpu(), "routes_A": rt[:, :n], "routes_B": rt[:, n:]}


# ----------------------------------------------------------------------------------------------------------------------
# cooperative-game quantities (CPU). v: float64 [2^n], v[mask] = value of the coalition whose bit i is unit i.
# ----------------------------------------------------------------------------------------------------------------------
def _popcount(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.int64)
    c = np.zeros_like(x)
    while True:
        nz = x != 0
        if not nz.any():
            return c
        c += (x & 1)
        x >>= 1


def shapley_exact(v: np.ndarray, n: int) -> np.ndarray:
    masks = np.arange(1 << n)
    size = _popcount(masks)
    w = np.array([math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        b = 1 << i
        S = masks[(masks & b) == 0]
        phi[i] = float((w[size[S]] * (v[S | b] - v[S])).sum())
    return phi


def banzhaf_exact(v: np.ndarray, n: int) -> np.ndarray:
    masks = np.arange(1 << n)
    out = np.zeros(n)
    for i in range(n):
        b = 1 << i
        S = masks[(masks & b) == 0]
        out[i] = float((v[S | b] - v[S]).mean())
    return out


def interactions_exact(v: np.ndarray, n: int) -> dict:
    """Pairwise interaction of units i, j: 'shapley' = Shapley interaction index (Grabisch and Roubens 1999),
    'empty' = v(ij) - v(i) - v(j) + v(0) (synergy when nothing else is patched), 'full' = the same discrete derivative in
    the context of all other units (v(N) - v(N - i) - v(N - j) + v(N - ij)). Each [n, n] symmetric, diagonal 0."""
    masks = np.arange(1 << n)
    size = _popcount(masks)
    full = (1 << n) - 1
    w = np.array([math.factorial(s) * math.factorial(n - s - 2) / math.factorial(n - 1) for s in range(max(n - 1, 1))]) \
        if n >= 2 else np.zeros(1)
    out = {k: np.zeros((n, n)) for k in ("shapley", "empty", "full")}
    for i in range(n):
        for j in range(i + 1, n):
            bi, bj = 1 << i, 1 << j
            S = masks[(masks & (bi | bj)) == 0]
            d = v[S | bi | bj] - v[S | bi] - v[S | bj] + v[S]
            out["shapley"][i, j] = out["shapley"][j, i] = float((w[size[S]] * d).sum())
            out["empty"][i, j] = out["empty"][j, i] = float(v[bi | bj] - v[bi] - v[bj] + v[0])
            out["full"][i, j] = out["full"][j, i] = float(v[full] - v[full & ~bi] - v[full & ~bj] + v[full & ~(bi | bj)])
    return out


def size_profile(v: np.ndarray, n: int) -> np.ndarray:
    """Mean marginal contribution of every unit at each coalition size: [n, n] with entry (i, s) = mean over coalitions S of
    size s not containing i of v(S + i) - v(S). s = 0 is the single patch, s = n - 1 the leave-one-out effect; the Shapley
    value is the mean over s (Owen 1972: the integral of the multilinear extension's gradient along the diagonal). Rising in s
    = complementary units (each needs the others: AND-like), falling = redundant units (OR-like); flat = additive."""
    masks = np.arange(1 << n)
    size = _popcount(masks)
    out = np.zeros((n, n))
    for i in range(n):
        b = 1 << i
        S = masks[(masks & b) == 0]
        d = v[S | b] - v[S]
        sz = size[S]
        for s_ in range(n):
            out[i, s_] = d[sz == s_].mean()
    return out


def greedy_exact(v: np.ndarray, n: int) -> list:
    """Forward greedy from the empty set (largest value at each step). Returns [(added unit, value after adding)]."""
    cur, out, left = 0, [], set(range(n))
    while left:
        best = max(left, key=lambda i: (v[cur | (1 << i)], -i))
        cur |= 1 << best
        left.discard(best)
        out.append((best, float(v[cur])))
    return out


def best_k_exact(v: np.ndarray, n: int) -> np.ndarray:
    """max over coalitions of size K of v, K = 0..n."""
    size = _popcount(np.arange(1 << n))
    return np.array([float(v[size == k].max()) for k in range(n + 1)])


def permutation_plan(n: int, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """n_perm permutations of range(n) in antithetic pairs (a permutation and its reverse). int [n_perm, n]."""
    half = (n_perm + 1) // 2
    ps = [rng.permutation(n) for _ in range(half)]
    out = []
    for p in ps:
        out += [p, p[::-1].copy()]
    return np.asarray(out[:n_perm], dtype=np.int64)


def prefix_masks(perms: np.ndarray) -> np.ndarray:
    """Bitmask of every prefix (sizes 0..n) of every permutation: int64 [P, n + 1]."""
    P, n = perms.shape
    out = np.zeros((P, n + 1), dtype=np.int64)
    for k in range(n):
        out[:, k + 1] = out[:, k] | (np.int64(1) << perms[:, k])
    return out


def shapley_permutations(perms: np.ndarray, value_of) -> tuple:
    """Monte-Carlo Shapley values from permutations (antithetic pairs averaged first for the SE). value_of: callable
    mask -> value. Returns (phi [n], se [n])."""
    P, n = perms.shape
    pm = prefix_masks(perms)
    marg = np.zeros((P, n))
    for p in range(P):
        vals = np.array([value_of(int(x)) for x in pm[p]])
        marg[p, perms[p]] = np.diff(vals)
    if P >= 2 and P % 2 == 0:
        pairs = marg.reshape(P // 2, 2, n).mean(1)
        return marg.mean(0), pairs.std(0, ddof=1) / np.sqrt(P // 2)
    return marg.mean(0), marg.std(0, ddof=1) / np.sqrt(max(P, 1)) if P > 1 else np.zeros(n)


# ======================================================================================================================
# X2: IG over the activations of selected layers, both endpoints
# ======================================================================================================================
def _records_sel(m, A, Bb, layers):
    """Forward of [A; B] up to max(layers): per selected layer the residual entering it (B rows), the MoE outputs of A and
    B, the routed q and top-k sets of both runs (CPU)."""
    n, T = A.shape
    ids = torch.cat([A, Bb]).to(m.dev)
    rec = {}
    with torch.no_grad():
        h = F.embedding(ids, m.embed)
        cos, sin = m.rope(T, h)
        mask = m.causal_mask(2 * n, T, h.dtype)
        for l, w in stream_layers(m, range(max(layers) + 1)):
            hin = h
            h, r = m.layer(h, w, cos, sin, mask, pairs=True)
            if l in layers:
                k = m.k
                q = r.q.view(2 * n, T, k, -1)
                ti = r.topi.view(2 * n, T, k)
                rec[l] = dict(hB=hin[n:].cpu(), oA=r.out[:n].cpu(), oB=r.out[n:].cpu(), qA=q[:n].cpu(), qB=q[n:].cpu(),
                              iA=ti[:n].cpu(), iB=ti[n:].cpu())
            del w, r
    return rec


def ig_activations_sel(m, A, Bb, target, foil, pool, n_steps: int = 10, variants=("grad_rw",), chunk: int = 4,
                       layers=None, neuron_total: bool = False, log=print) -> dict:
    """IG over each selected layer's own MoE output (Marks et al. 2024, eq. 4), with gradients at alpha = j / N, j = 0..N.

    For pair i, selected layer l and alpha: run B to layer l, set the MoE output of layer l at every position to
    alpha * o_A + (1 - alpha) * o_B, run later layers naturally; lambda = dF / d(MoE output of layer l) through later layers
    with the variant's backward rule. Score of (i, l, t, e) = sum_j w_j lambda_j(t) . (c_e^A(t) - c_e^B(t)) with
      'B' (ours, = relp_moe_p9.ig_activations): w_j = 1 / N for j = 0..N-1 (left Riemann sum from the corrupted run B),
      'A' (the authors' convention, alpha from the clean run A): w_j = 1 / N for j = 1..N.
    The trapezoid is their mean. layers=None: all layers. Returns {f'{variant}_{end}': float32 [n, L, T, E]} for end in
    (B, A), 'F' float32 [n, len(layers), N + 1] (metric at every alpha; F[..., N] - F[..., 0] = exact whole-layer patch),
    'layers', 'seconds'; with neuron_total also 'neuron': {f'{variant}_{end}': float32 [L, T, E, I] (CPU), the per-neuron
    scores (q_A - q_B)_j (W_down^T lambda-bar)_j summed over the pairs (pool positions only)}."""
    import time
    t0 = time.time()
    n, T = A.shape
    L, E, H, dev = m.L, m.E, m.H, m.dev
    lay = list(range(L)) if layers is None else sorted(set(int(x) for x in layers))
    first = lay[0]
    NA = n_steps + 1
    alphas = [j / n_steps for j in range(NA)]
    rec = _records_sel(m, A, Bb, lay)
    log(f"ig_activations_sel: endpoint records ({time.time() - t0:.0f}s)")
    ends = ("B", "A")
    out = {f"{v}_{e}": torch.zeros(n, L, T, E, dtype=torch.float32) for v in variants for e in ends}
    Fm = torch.zeros(n, len(lay), NA, dtype=torch.float32)
    ntot = {f"{v}_{e}": torch.zeros(L, T, E, m.I, dtype=torch.float32) for v in variants for e in ends} if neuron_total else None
    pool = pool.to(dev)
    al = torch.tensor(alphas, dtype=torch.float32, device=dev)
    wts = {"B": torch.tensor([1.0 / n_steps] * n_steps + [0.0], device=dev),
           "A": torch.tensor([0.0] + [1.0 / n_steps] * n_steps, device=dev)}
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        nc = c1 - c0
        G = nc * NA                                  # rows added per selected layer: (pair, alpha), pair-major
        tg = torch.as_tensor(list(target[c0:c1]), device=dev).repeat_interleave(NA)
        fo = torch.as_tensor(list(foil[c0:c1]), device=dev).repeat_interleave(NA)
        h = None
        h_in, patches = {}, {}
        with torch.no_grad():
            for j, w in stream_layers(m, range(first, L)):
                if j in rec:
                    oA = rec[j]["oA"][c0:c1].to(dev).float()
                    oB = rec[j]["oB"][c0:c1].to(dev).float()
                    val = (oB[:, None] + al[None, :, None, None] * (oA - oB)[:, None]).reshape(G, T, H).to(m.dtype)
                    new = rec[j]["hB"][c0:c1].to(dev).repeat_interleave(NA, 0)
                    h = new if h is None else torch.cat([h, new])
                    patches[j] = val.cpu()
                R = h.shape[0]
                h_in[j] = h.cpu()
                cos, sin = m.rope(T, h)
                if j in rec:
                    mk = torch.zeros(R, T, dtype=torch.bool, device=dev)
                    mk[R - G:] = True
                    vfull = torch.zeros(R, T, H, dtype=m.dtype, device=dev)
                    vfull[R - G:] = val
                    h, _ = m.layer(h, w, cos, sin, m.causal_mask(R, T, h.dtype), out_patch=(mk, vfull))
                    del vfull, mk
                else:
                    h, _ = m.layer(h, w, cos, sin, m.causal_mask(R, T, h.dtype))
                del w
            hL = h                                    # rows ordered by (selected layer, pair, alpha)
            nl = len(lay)
            d = m.readout(hL, tg.repeat(nl).tolist(), fo.repeat(nl).tolist())
            Fm[c0:c1] = d.view(nl, nc, NA).permute(1, 0, 2).float().cpu()
        lam = {}
        for v in variants:
            m.set_rule(v, 1.0)
            with torch.enable_grad():
                x = hL.detach().requires_grad_(True)
                dd = m.readout(x, tg.repeat(nl).tolist(), fo.repeat(nl).tolist(), relp=True)
                lam[v], = torch.autograd.grad(dd.sum(), x)
        del hL, h
        wm = {e: wts[e].repeat(nc) for e in ends}     # [G] weight of each new row per convention
        for j, w in stream_layers(m, range(L - 1, first - 1, -1)):
            R = G * sum(1 for x in lay if x <= j)
            if j in rec:
                qA, qB = rec[j]["qA"][c0:c1].to(dev), rec[j]["qB"][c0:c1].to(dev)       # [nc, T, k, I]
                iA, iB = rec[j]["iA"][c0:c1].to(dev), rec[j]["iB"][c0:c1].to(dev)       # [nc, T, k]
                for v in variants:
                    lj = lam[v][R - G:R].float()                                       # [G, T, H]
                    for e_ in ends:
                        lbar = (lj * wm[e_][:, None, None]).view(nc, NA, T, H).sum(1)     # [nc, T, H]
                        for e in torch.unique(torch.cat([iA, iB])).tolist():
                            ina, inb = iA == e, iB == e
                            sel = (ina.any(-1) | inb.any(-1)) & pool[c0:c1]
                            if not sel.any():
                                continue
                            qa = (qA * ina[..., None]).sum(2).float()
                            qb = (qB * inb[..., None]).sum(2).float()
                            beta = F.linear(lbar.to(w.down[e].dtype), w.down[e].t()).float()
                            scn = (qa - qb) * beta * sel[..., None]                       # [nc, T, I]
                            out[f"{v}_{e_}"][c0:c1, j, :, e] += scn.sum(-1).cpu()
                            if ntot is not None:
                                ntot[f"{v}_{e_}"][j, :, e] += scn.sum(0).cpu()
            if j == first:
                del w
                break
            hin = h_in[j].to(dev)
            cos, sin = m.rope(T, hin)
            mask = m.causal_mask(R, T, hin.dtype)
            op = None
            if j in rec:
                mk = torch.zeros(R, T, dtype=torch.bool, device=dev)
                mk[R - G:] = True
                vfull = torch.zeros(R, T, H, dtype=m.dtype, device=dev)
                vfull[R - G:] = patches[j].to(dev)
                op = (mk, vfull)
            for v in variants:
                m.set_rule(v, 1.0)
                go = lam[v][:R].clone()
                if j in rec:
                    go[R - G:] = 0
                with torch.enable_grad():
                    x = hin.detach().requires_grad_(True)
                    ho, _ = m.layer(x, w, cos, sin, mask, relp=True, out_patch=op)
                    gi, = torch.autograd.grad(ho, x, grad_outputs=go)
                lam[v] = (gi[:R - G] if j in rec else gi).detach()
                del ho, x, gi
            del hin, op, w
        m.set_rule("relp", 1.0)
        log(f"ig_activations_sel: pairs {c1}/{n} ({time.time() - t0:.0f}s)")
        del h_in, patches, lam
        torch.cuda.empty_cache()
    res = dict(out)
    res["F"] = Fm
    res["layers"] = lay
    if ntot is not None:
        res["neuron"] = ntot
    res["seconds"] = time.time() - t0
    return res


# ======================================================================================================================
# X6 / X10: path triples anchored at B, at A, and the trapezoid, stacked for one reverse stream
# ======================================================================================================================
def path_triples_ends(n: int, steps: int, ends=("B", "A", "T"), offset: int = 0, stride: int = 1) -> dict:
    """Path-integral form on the rows of relp_moe_p8.path_forward: point j of this path (j = 0 (B) .. steps (A)) is row
    j * stride * n + i of a forward with steps * stride steps (stride > 1: a coarser path read from a finer forward).
    sum_j (q_{j+1} - q_j) . beta_c with beta_c = beta_j (end 'B', left Riemann from B), beta_{j+1} ('A'), or their mean ('T',
    = relp_moe_p8.path_triples). Convention c occupies pair slots offset + c * n + i (n_pairs = offset + len(ends) * n)."""
    hi, lo, coef, pair, wt = [], [], [], [], []
    ar = torch.arange(n)
    for ci, e in enumerate(ends):
        for j in range(steps):
            cs = {"B": [(j, 1.0)], "A": [(j + 1, 1.0)], "T": [(j, 0.5), (j + 1, 0.5)]}[e]
            for c, wgt in cs:
                hi.append((j + 1) * stride * n + ar)
                lo.append(j * stride * n + ar)
                coef.append(c * stride * n + ar)
                pair.append(offset + ci * n + ar)
                wt.append(torch.full((n,), wgt))
    hi, lo, coef, pair, wt = (torch.cat(x) for x in (hi, lo, coef, pair, wt))
    return dict(hi=hi, lo=lo, coef=coef, weight=wt, pair=pair, n_pairs=offset + len(ends) * n)


def standard_triples_ends(n: int, steps: int, ends=("B", "A", "T"), offset: int = 0, stride: int = 1) -> dict:
    """Standard form (EAP-IG-inputs): (q_A - q_B) . sum_j w_j beta_j with w_j = 1 / steps for j = 0..steps-1 ('B'),
    j = 1..steps ('A'), trapezoid ('T', = relp_moe_p9.standard_triples). Point j = row j * stride * n + i; pair slots
    offset + c * n + i."""
    hi, lo, coef, pair, wt = [], [], [], [], []
    ar = torch.arange(n)
    top = steps * stride * n
    for ci, e in enumerate(ends):
        for j in range(steps + 1):
            w_ = {"B": (1.0 if j < steps else 0.0), "A": (1.0 if j > 0 else 0.0),
                  "T": (0.5 if j in (0, steps) else 1.0)}[e] / steps
            if w_ == 0:
                continue
            hi.append(top + ar)
            lo.append(ar)
            coef.append(j * stride * n + ar)
            pair.append(offset + ci * n + ar)
            wt.append(torch.full((n,), w_))
    hi, lo, coef, pair, wt = (torch.cat(x) for x in (hi, lo, coef, pair, wt))
    return dict(hi=hi, lo=lo, coef=coef, weight=wt, pair=pair, n_pairs=offset + len(ends) * n)


def multi_path_plan(n: int, K: int, coarse=(1, 2, 4), ends=("B", "A", "T")) -> tuple:
    """Triples for every coarse step count k (K % k == 0) in both forms and all endpoint conventions, read from ONE
    path_forward with K steps. Returns (stacked triples, list of (k, form, end) in pair-slot order)."""
    trs, names, off = [], [], 0
    for k in coarse:
        if K % k:
            raise ValueError(f"{k} does not divide {K}")
        trs.append(path_triples_ends(n, k, ends, offset=off, stride=K // k))
        names += [(k, "path", e) for e in ends]
        off += len(ends) * n
        trs.append(standard_triples_ends(n, k, ends, offset=off, stride=K // k))
        names += [(k, "std", e) for e in ends]
        off += len(ends) * n
    return stack_triples(*trs), names


def stack_triples(*tr) -> dict:
    """Concatenate triple sets whose pair slots are already disjoint (n_pairs = the largest)."""
    out = {k: torch.cat([t[k] for t in tr]) for k in ("hi", "lo", "coef", "weight", "pair")}
    out["n_pairs"] = max(int(t["n_pairs"]) for t in tr)
    return out


# ======================================================================================================================
# X10 addition (coordinator, from docs/lit/relp_rules.md 3.7): single-pass product rules for a COUNTERFACTUAL difference
# ======================================================================================================================
# RelP's half rule splits a product relative to zero. For the difference between two runs the exact split of a bilinear term
# is  ab - a'b' = (a - a') (b + b') / 2 + (b - b') (a + a') / 2 : each factor's change times the MEAN of the other factor at the
# two endpoints. As a backward rule at either endpoint: d(ab)/da := (b + b') / 2, d(ab)/db := (a + a') / 2.
#   relp_cf       RelP (frozen norm denominators, attention pattern, SiLU sigmoid; frozen routing) with this midpoint rule on
#                 the expert's SiLU(g) * u product instead of the half rule. The partner endpoint's g', u' are computed from the
#                 partner token's MoE input (the same expert's weights; also where the partner does not route to the expert).
#   relp_cf_rw    the same, plus the midpoint rule on the routing weight x expert output product (w E(x)): d/dE := (w + w') / 2,
#                 d/dw := (E + E') / 2 (w' = 0 where the partner does not route to the expert); the gradient through w reaches
#                 the router logits (top-k set frozen).
#   relp_gatedet  the authors' "gate detached" variant: SiLU(g) detached, all relevance to u (no half rule; LRP-all of
#                 Arras et al. 2019).
#   relp_lxt      AttnLRP / LXT's router split: 1/2 of the relevance of w E(x) to the router (gradient through w, top-k
#                 frozen), 1/2 to the expert, inside which the half rule gives 1/4 to the gate and 1/4 to u.
# Forward values are the natural ones in every variant. The cf rules need the backward group's rows to be [A; B] with equal
# halves (endpoint groups of relp_moe_p8.multi_backward); the partner of token t is t +- N / 2. Dense engines (one expert of
# weight 1): relp_cf_rw = relp_cf, relp_lxt = RelP with the expert branch halved (no router to receive the other half).
_RB = dict(norm=True, attn=True, gate=True, half=True, router="frozen", tau=None)
CF_RULES = {
    "relp_cf": dict(_RB, half=False, cf="act"),
    "relp_cf_rw": dict(_RB, half=False, router="weights", cf="both"),
    "relp_gatedet": dict(_RB, half=False, gate_detach=True),
    "relp_lxt": dict(_RB, router="weights", lxt=True),
    "relp_nohalf_rw": dict(_RB, half=False, router="weights"),          # reference (tests): no half rule, gradient through w
}


class CfRulesMixin:
    """Mixin for RuleRelP / DenseRuleRelP (and their subclasses): CF_RULES in set_rule() and the expert loop."""

    def set_rule(self, name, tau_layer=None):
        if name in CF_RULES:
            self.rule = dict(CF_RULES[name])
            self._tau = None
            return
        super().set_rule(name, tau_layer)

    def _gu(self, x, w, e):
        if getattr(self, "dense", False):
            I = self.I
            return F.linear(x, w.gate_up[0, :I]), F.linear(x, w.gate_up[0, I:])
        return F.linear(x, w.gate_up[e]).chunk(2, dim=-1)

    def experts(self, xf, topi, topw, w, relp, pairs):
        r = self.rule
        special = relp and torch.is_grad_enabled() and any(r.get(k_) for k_ in ("cf", "lxt", "gate_detach"))
        if not special:
            return super().experts(xf, topi, topw, w, relp, pairs)
        if pairs:
            raise ValueError("CF rule variants do not record pairs; take q from the 'relp' variant")
        N, dev = xf.shape[0], xf.device
        cf = r.get("cf")
        if cf and N % 2:
            raise ValueError("cf rules need backward rows [A; B] with equal halves")
        dense = getattr(self, "dense", False)
        E = 1 if dense else self.E
        ptok_all = (torch.arange(N, device=dev) + N // 2) % N if cf else None
        wt_full = None
        if cf == "both":
            wt_full = torch.zeros(N, E, dtype=torch.float32, device=dev).scatter_(1, topi, topw.detach().float())
        final = torch.zeros_like(xf)
        if dense:
            hits = [(0, torch.zeros(N, dtype=torch.long, device=dev), torch.arange(N, device=dev))]
        else:
            with torch.no_grad():
                em = F.one_hot(topi, num_classes=E + 1).permute(2, 1, 0)
                hit = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
            hits = []
            for e in hit[:, 0].tolist():
                if e == E:
                    continue
                pos, tok = torch.where(em[e])
                hits.append((e, pos, tok))
        for e, pos, tok in hits:
            g, u = self._gu(xf[tok], w, e)
            gp = up = None
            if cf:
                with torch.no_grad():
                    gp, up = self._gu(xf.detach()[ptok_all[tok]], w, e)
            if r.get("gate_detach"):
                a = F.silu(g).detach() * u
            elif cf:
                sg = torch.sigmoid(g).detach()
                s = g * sg
                s = s + (F.silu(g) - s).detach()                 # identity rule on SiLU (sigmoid frozen), value = SiLU(g)
                sp = F.silu(gp)
                expr = s * ((u.detach() + up) / 2) + ((s.detach() + sp) / 2) * u
                a = (F.silu(g) * u).detach() + (expr - expr.detach())
            else:                                                 # lxt: RelP's act (half rule, frozen sigmoid)
                a = self.act(g, u, True)
            y = F.linear(a, w.down[e])
            wt = topw[tok, pos, None]
            if cf == "both":
                with torch.no_grad():
                    Ep = F.linear(F.silu(gp) * up, w.down[e])
                    wp = wt_full[ptok_all[tok], e][:, None].to(wt.dtype)
                expr = y * ((wt.detach() + wp) / 2) + ((y.detach() + Ep) / 2) * wt
                yv = (y * wt).detach() + (expr - expr.detach())
            elif r.get("lxt"):
                yv = 0.5 * (y * wt.detach() + y.detach() * wt)
            else:
                yv = y * wt
            final.index_add_(0, tok, yv.to(final.dtype))
        return final, None, None


_CF_CLASSES = {}


def cf_view(m):
    """A shallow copy of the engine whose class also knows CF_RULES (the engine object itself is not changed)."""
    base = type(m)
    if base not in _CF_CLASSES:
        _CF_CLASSES[base] = type("Cf" + base.__name__, (CfRulesMixin, base), {})
    mv = copy.copy(m)
    mv.__class__ = _CF_CLASSES[base]
    return mv


# ======================================================================================================================
# X6 on variable-length tasks: neuron units at the two role positions, held-out noise / denoise
# ======================================================================================================================
class RoleNeuronS:
    """Stands in for Override.S ([n, T, E, I]) without materialising it: S[i, t, e, j] = mask[r, e, j] if position t of row i
    is role r (0 subject, 1 final), else False. StreamRelP._apply_override only calls .dim() and S[ar_n, ar_t, e_safe]."""

    def __init__(self, mask_l: torch.Tensor, role_of: torch.Tensor):
        E, I = mask_l.shape[1:]
        self.table = torch.cat([mask_l, torch.zeros(1, E, I, dtype=torch.bool, device=mask_l.device)])   # [3, E, I]
        self.role_of = role_of                                                                            # [n, T] in {0, 1, 2}

    def dim(self):
        return 4

    def __getitem__(self, idx):
        ar_n, ar_t, e_safe = idx
        return self.table[self.role_of[ar_n, ar_t].expand_as(e_safe), e_safe]


def evaluate_roles_n(m, A, Bb, target, foil, rolepos, masks: dict, chunk_rows: int = 1040) -> dict:
    """relp_moe_p8.evaluate_roles for NEURON units at the role positions: masks {label: bool [L, 2, E, I]} (role r of row i
    sits at rolepos[i, r]); denoise: input B, the selected neurons' q := the A run's; noise: input A, := the B run's (the
    engine's Override 'source' semantics: a partially replaced expert contributes W_down q_final). Returns {'margin_A',
    'margin_B', 'margin': {label: {'noise': [n], 'denoise': [n]}}}."""
    from .relp_moe_stream import Group, Override, forward_pass
    n, T = A.shape
    dev = m.dev
    labels = list(masks)
    spec = [(li, kind) for li in range(len(labels)) for kind in ("noise", "denoise")]
    role_of = torch.full((n, T), 2, dtype=torch.long)
    for r in range(2):
        role_of[torch.arange(n), rolepos[:, r]] = r
    role_of = role_of.to(dev)
    ar = torch.arange(n, device=dev)
    base = Group("base", torch.cat([A, Bb]), list(target) * 2, list(foil) * 2, pairs=True, keep=set())
    per_group = max(1, chunk_rows // n)
    groups = []
    for c0 in range(0, len(spec), per_group):
        sub = spec[c0:c0 + per_group]
        ids = torch.cat([(Bb if kind == "denoise" else A) for _, kind in sub])

        def ofn(l, w, st, sub=sub):
            out = []
            src = st["layer_out"]["base"]
            for bi, (li, kind) in enumerate(sub):
                mk = masks[labels[li]][l]
                if not bool(mk.any()):
                    continue
                rows_mask = torch.zeros(len(sub) * n, dtype=torch.bool, device=dev)
                rows_mask[bi * n:(bi + 1) * n] = True
                srows = ar + n if kind == "noise" else ar
                out.append(Override(rows=rows_mask, S=RoleNeuronS(mk.to(dev), role_of), value="source", src=src, src_rows=srows))
            return out or None
        groups.append(Group(f"ivn{c0}", ids, list(target) * len(sub), list(foil) * len(sub), override_fn=ofn))
    forward_pass(m, [base] + groups)
    mg = torch.cat([g.delta.float().cpu() for g in groups]).view(len(spec), n)
    res = {"margin_A": base.delta[:n].float().cpu(), "margin_B": base.delta[n:].float().cpu(), "margin": {}}
    for si, (li, kind) in enumerate(spec):
        res["margin"].setdefault(labels[li], {})[kind] = mg[si]
    return res
