"""GPU tests of moetrace/relp_moe_p10_methods.py (Phase 10, p10-methods) on tiny random HF checkpoints (helpers from the
Phase-7/8/9 tests). Run through the queue:
  bash scripts/gpu_queue.sh p10-methods-test -- .venv-relp/bin/python -m pytest tests/test_relp_moe_p10_methods.py -q

1. Set patches (X8): subset_margins = the engine's verified Override ('source', complete (position, expert) replacement)
   for random expert sets over several layers (MoE families) and = the whole-MLP output patch (dense families); singletons =
   relp_moe_p8.patch_p8 expert units; the whole union of a layer = the position unit (whole MoE output).
2. Cooperative-game helpers: Shapley efficiency / symmetry / dummy on a known game, interaction index of a pure product
   game, all n! permutations = exact Shapley.
3. ig_activations_sel: with all layers, convention 'B' = relp_moe_p9.ig_activations (both rules) and F identical;
   convention 'A' = a brute-force transformers-autograd reference with alpha = 1/N .. 1; a layer subset = the full run at
   those layers.
4. path_triples_ends / standard_triples_ends: 'T' = relp_moe_p8.path_triples / relp_moe_p9.standard_triples; with one step
   'B' / 'A' = the single-point endpoint scores.
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
from test_relp_moe_stream import DEV, FAMS, hf_model, tiny  # noqa: E402
from test_relp_moe_patch import pair_batch  # noqa: E402
from moetrace import relp_moe_p10_methods as M  # noqa: E402
from moetrace.relp_moe_p8 import RuleRelP, endpoint_triples, multi_backward, patch_p8, path_forward, path_triples  # noqa: E402
from moetrace.relp_moe_stream import Group, Override, forward_pass  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _engine_override_margin(m, A, Bb, tg, fo, pos, layers, pair_idx, S):
    """Reference: the engine's Override (value 'source') with S[r, j] expanded to [T, E, I] at position pos."""
    n, T = A.shape
    base = Group("base", torch.cat([A, Bb]), tg * 2, fo * 2, pairs=True, keep=set())
    pi = torch.as_tensor(pair_idx)

    def ofn(l, w, st):
        if l not in layers:
            return None
        Sl = torch.zeros(len(pi), T, m.E, m.I, dtype=torch.bool, device=DEV)
        Sl[:, pos] = S[:, layers.index(l)].to(DEV)[..., None]
        return Override(rows=torch.ones(len(pi), dtype=torch.bool, device=DEV), S=Sl, value="source",
                        src=st["layer_out"]["base"], src_rows=pi.to(DEV))
    g = Group("iv", Bb[pi], [tg[i] for i in pi.tolist()], [fo[i] for i in pi.tolist()], override_fn=ofn)
    forward_pass(m, [base, g])
    return g.delta.float().cpu()


@pytest.mark.parametrize("family", FAMS)
def test_set_patch_equals_engine_override(family, tmp_path):
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T, pos = 3, 5, 2
    A, Bb = pair_batch(n, T, 51)
    tg, fo = [5, 6, 7], [9, 10, 11]
    layers = [0, 1, 2]
    ta, tb = M.early_routes(m, A, Bb, 2)
    gen = torch.Generator().manual_seed(3)
    pair_idx, S = [], []
    for i in range(n):
        units = [(j, e) for j, l in enumerate(layers) for e in sorted(set(ta[l, i, pos].tolist()) | set(tb[l, i, pos].tolist()))]
        for r in range(12):
            s = torch.zeros(len(layers), m.E, dtype=torch.bool)
            pick = torch.rand(len(units), generator=gen) < 0.5 if r else torch.zeros(len(units), dtype=torch.bool)
            for (j, e), p in zip(units, pick.tolist()):
                s[j, e] = p
            pair_idx.append(i)
            S.append(s)
    S = torch.stack(S)
    res = M.subset_margins(m, A, Bb, tg, fo, pos, layers, np.array(pair_idx), S, group_rows=10, log=lambda *_: None)
    ref = _engine_override_margin(m, A, Bb, tg, fo, pos, layers, pair_idx, S)
    torch.testing.assert_close(res["margin"], ref, rtol=1e-4, atol=1e-4)
    assert torch.equal(res["routes_A"], ta) and torch.equal(res["routes_B"], tb)
    # singletons = patch_p8 expert units; the whole union of one layer = the position unit
    units, pi2, S2 = [], [], []
    for i in range(n):
        for l in layers:
            un = sorted(set(ta[l, i, pos].tolist()) | set(tb[l, i, pos].tolist()))
            for e in un:
                units.append((i, 0, 1, l, pos, e, int(e in ta[l, i, pos].tolist()), int(e in tb[l, i, pos].tolist()), -1))
                s = torch.zeros(len(layers), m.E, dtype=torch.bool)
                s[layers.index(l), e] = True
                pi2.append(i)
                S2.append(s)
            units.append((i, 0, 0, l, pos, -1, 0, 0, -1))
            s = torch.zeros(len(layers), m.E, dtype=torch.bool)
            s[layers.index(l), un] = True
            pi2.append(i)
            S2.append(s)
    pp = patch_p8(m, A, Bb, tg, fo, np.asarray(units, dtype=np.int64))
    res2 = M.subset_margins(m, A, Bb, tg, fo, pos, layers, np.array(pi2), torch.stack(S2), log=lambda *_: None)
    np.testing.assert_allclose(res2["margin"].numpy(), pp["margin"][:, 0], rtol=1e-4, atol=1e-4)


def test_set_patch_dense(tmp_path):
    from test_relp_dense_stream import tiny as dense_tiny
    from moetrace.relp_dense_stream import load_engine
    for fam in ("qwen3", "mistral"):
        d = dense_tiny(fam, tmp_path)
        m = load_engine(d, DEV, torch.float32)
        n, T, pos = 2, 5, 2
        A, Bb = pair_batch(n, T, 61)
        tg, fo = [5, 6], [9, 10]
        layers = [0, 1, 2]
        S = torch.tensor([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=torch.bool)[:, :, None]
        S = torch.cat([S, S])
        pi = np.repeat(np.arange(n), 8)
        res = M.subset_margins(m, A, Bb, tg, fo, pos, layers, pi, S, log=lambda *_: None)
        # reference: MLP outputs at pos replaced by A's (out_patch with A's recorded outputs)
        ga = Group("A", A, tg, fo, record_out=True)
        forward_pass(m, [ga])
        refs = []
        for r in range(len(pi)):
            i = int(pi[r])
            mk = torch.zeros(1, T, dtype=torch.bool, device=DEV)
            mk[0, pos] = True
            sel = [layers[j] for j in range(3) if bool(S[r, j, 0])]
            ga2 = Group("A", A[i:i + 1], tg[i:i + 1], fo[i:i + 1], record_out=True)
            g = Group("p", Bb[i:i + 1], tg[i:i + 1], fo[i:i + 1],
                      out_patch_fn=lambda l, st, sel=sel: (mk, st["groups"]["A"].outs[l]) if l in sel else None)
            forward_pass(m, [ga2, g])
            refs.append(float(g.delta[0]))
        np.testing.assert_allclose(res["margin"].numpy(), np.array(refs), rtol=1e-4, atol=1e-4)


def test_game_helpers():
    n = 4
    w = np.array([1.0, 2.0, 0.0, -0.5])
    v = np.zeros(1 << n)
    for mask in range(1 << n):
        s = [i for i in range(n) if mask >> i & 1]
        v[mask] = sum(w[i] for i in s) + (3.0 if (0 in s and 1 in s) else 0.0)   # additive + AND of units 0, 1
    phi = M.shapley_exact(v, n)
    np.testing.assert_allclose(phi, [2.5, 3.5, 0.0, -0.5])
    assert abs(phi.sum() - (v[-1] - v[0])) < 1e-12
    it = M.interactions_exact(v, n)
    assert abs(it["shapley"][0, 1] - 3.0) < 1e-12 and abs(it["empty"][0, 1] - 3.0) < 1e-12 and abs(it["full"][0, 1] - 3.0) < 1e-12
    assert abs(it["shapley"][0, 2]) < 1e-12
    np.testing.assert_allclose(M.banzhaf_exact(v, n), [2.5, 3.5, 0.0, -0.5])
    perms = np.array(list(itertools.permutations(range(n))))
    phi_p, _ = M.shapley_permutations(perms, lambda mk: v[mk])
    np.testing.assert_allclose(phi_p, phi, atol=1e-12)
    g = M.greedy_exact(v, n)
    assert g[0][0] == 1 and abs(g[1][1] - 6.0) < 1e-12
    bk = M.best_k_exact(v, n)
    assert abs(bk[2] - 6.0) < 1e-12 and bk[0] == 0
    pl = M.permutation_plan(5, 6, np.random.default_rng(0))
    assert (pl[1] == pl[0][::-1]).all() and all(sorted(p) == list(range(5)) for p in pl)
    pm = M.prefix_masks(pl)
    assert (pm[:, -1] == 31).all() and (pm[:, 0] == 0).all()


@pytest.mark.parametrize("family", FAMS)
def test_ig_activations_sel(family, tmp_path):
    from moetrace.relp_moe_p9 import ig_activations
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T, N = 3, 5, 4
    A, Bb = pair_batch(n, T, 95)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    pool[:, 0] = False
    ref = ig_activations(m, A, Bb, tg, fo, pool, n_steps=N, variants=("grad_rw", "relp"), chunk=2, log=lambda *_: None)
    new = M.ig_activations_sel(m, A, Bb, tg, fo, pool, n_steps=N, variants=("grad_rw", "relp"), chunk=2, log=lambda *_: None)
    for v in ("grad_rw", "relp"):
        torch.testing.assert_close(new[f"{v}_B"], ref[v], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(new["F"], ref["F"], rtol=1e-6, atol=1e-6)
    sub = M.ig_activations_sel(m, A, Bb, tg, fo, pool, n_steps=N, variants=("grad_rw", "relp"), chunk=3, layers=[0, 2],
                               log=lambda *_: None)
    for key in ("grad_rw_B", "grad_rw_A", "relp_A"):
        torch.testing.assert_close(sub[key][:, [0, 2]], new[key][:, [0, 2]], rtol=1e-4, atol=1e-5)
        assert float(sub[key][:, 1].abs().max()) == 0.0
    torch.testing.assert_close(sub["F"], new["F"][:, [0, 2]], rtol=1e-5, atol=1e-5)
    # convention 'A' (alpha = 1/N .. 1) vs transformers autograd
    g = Group("e", torch.cat([A, Bb]), tg * 2, fo * 2, pairs=True)
    forward_pass(m, [g])
    hf = hf_model(d, torch.float32)
    W = (hf.lm_head.weight[tg] - hf.lm_head.weight[fo]).detach()
    outs = {}
    hs = [lay.mlp.register_forward_hook(lambda m_, a, o, l=l: outs.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach()))
          for l, lay in enumerate(hf.model.layers)]
    with torch.no_grad():
        hf.model(A.to(DEV), use_cache=False); oA = dict(outs)
        hf.model(Bb.to(DEV), use_cache=False); oB = dict(outs)
    for h_ in hs:
        h_.remove()
    L, E, k = m.L, m.E, m.k
    refA = torch.zeros(n, L, T, E)
    for l in range(L):
        for al in [x / N for x in range(1, N + 1)]:
            val = (oB[l] + al * (oA[l] - oB[l])).clone().requires_grad_(True)

            def hook(m_, a, o, val=val):
                return (val, *o[1:]) if isinstance(o, tuple) else val
            hh = hf.model.layers[l].mlp.register_forward_hook(hook)
            with torch.enable_grad():
                hid = hf.model(Bb.to(DEV), use_cache=False).last_hidden_state[:, -1]
                lam, = torch.autograd.grad((hid * W).sum(-1).sum(), val)
            hh.remove()
            rec = g.records[l]
            c = rec.c.view(2 * n, T, k, -1)
            ti = rec.topi.view(2 * n, T, k)
            for e in range(E):
                dc = (c[:n] * (ti[:n] == e)[..., None]).sum(2) - (c[n:] * (ti[n:] == e)[..., None]).sum(2)
                refA[:, l, :, e] += ((dc.float() * lam.float()).sum(-1) * pool.to(DEV)).cpu() / N
    torch.testing.assert_close(new["grad_rw_A"], refA, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("family", FAMS)
def test_path_triples_ends(family, tmp_path):
    from moetrace.relp_moe_p9 import standard_triples
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T, K = 3, 5, 3
    A, Bb = pair_batch(n, T, 71)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    vs = ["relp", "grad_rw"]
    gp = path_forward(m, A, Bb, tg, fo, K)
    tri = M.stack_triples(M.path_triples_ends(n, K), M.standard_triples_ends(n, K, offset=3 * n))
    res = multi_backward(m, gp, tri, pool.repeat(6, 1), vs)
    ref_p = multi_backward(m, gp, path_triples(n, K), pool, vs)
    ref_s = multi_backward(m, gp, standard_triples(n, K), pool, vs)
    for v in vs:
        pe = res[v]["pair_expert"]
        torch.testing.assert_close(pe[2 * n:3 * n], ref_p[v]["pair_expert"], rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(pe[5 * n:6 * n], ref_s[v]["pair_expert"], rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(0.5 * (pe[0:n] + pe[n:2 * n]), pe[2 * n:3 * n], rtol=1e-4, atol=1e-6)
    g1 = path_forward(m, A, Bb, tg, fo, 1)
    r1 = multi_backward(m, g1, M.path_triples_ends(n, 1, ends=("B", "A")), pool.repeat(2, 1), vs)
    gAB = Group("s", torch.cat([A, Bb]), tg * 2, fo * 2, record_h_in=True)
    forward_pass(m, [gAB])
    for ep, sl in (("B", slice(0, n)), ("A", slice(n, 2 * n))):
        e = multi_backward(m, gAB, endpoint_triples(n, ep), pool, vs)
        for v in vs:
            torch.testing.assert_close(r1[v]["pair_expert"][sl], e[v]["pair_expert"], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("family", FAMS)
def test_ig_activations_neuron_totals(family, tmp_path):
    """neuron_total: the per-neuron scores summed over neurons and pairs = the expert-level scores summed over pairs."""
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T, N = 3, 5, 3
    A, Bb = pair_batch(n, T, 97)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    pool[:, 0] = False
    r = M.ig_activations_sel(m, A, Bb, tg, fo, pool, n_steps=N, variants=("grad_rw", "relp"), chunk=2, neuron_total=True,
                             log=lambda *_: None)
    for key, x in r["neuron"].items():
        torch.testing.assert_close(x.sum(-1), r[key].sum(0), rtol=1e-4, atol=1e-5)
        assert float(x[:, 0].abs().max()) == 0.0          # position 0 is outside the pool


@pytest.mark.parametrize("family", FAMS)
def test_multi_path_plan_strides(family, tmp_path):
    """Coarse paths read from one fine forward (stride) = the same path computed from its own forward."""
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 73)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    vs = ["relp", "grad_rw"]
    g4 = path_forward(m, A, Bb, tg, fo, 4)
    tri, names = M.multi_path_plan(n, 4, coarse=(1, 2, 4))
    res = multi_backward(m, g4, tri, pool.repeat(len(names), 1), vs)
    for k in (1, 2, 4):
        gk = path_forward(m, A, Bb, tg, fo, k)
        ref = multi_backward(m, gk, M.stack_triples(M.path_triples_ends(n, k), M.standard_triples_ends(n, k, offset=3 * n)),
                             pool.repeat(6, 1), vs)
        for c, (kk, form, e) in enumerate(names):
            if kk != k:
                continue
            j = (0 if form == "path" else 3) + "BAT".index(e)
            for v in vs:
                torch.testing.assert_close(res[v]["pair_expert"][c * n:(c + 1) * n], ref[v]["pair_expert"][j * n:(j + 1) * n],
                                           rtol=1e-4, atol=1e-5)


def _cf_engines(tmp_path):
    from test_relp_dense_stream import tiny as dense_tiny
    from moetrace.relp_dense_stream import load_engine
    out = []
    for fam in FAMS:
        out.append((fam, RuleRelP(str(tiny(fam, tmp_path)), DEV, torch.float32)))
    for fam in ("qwen3", "mistral"):
        out.append((fam, load_engine(dense_tiny(fam, tmp_path), DEV, torch.float32)))
    return out


def _emb_grad(m, ids, tg, fo, rule):
    """dF / d(input embeddings) of every row under a backward rule (whole tiny model in one autograd graph)."""
    m.set_rule(rule)
    T = ids.shape[1]
    with torch.enable_grad():
        h0 = torch.nn.functional.embedding(ids.to(DEV), m.embed).detach().requires_grad_(True)
        cos, sin = m.rope(T, h0)
        mask = m.causal_mask(ids.shape[0], T, h0.dtype)
        h = h0
        for l, w in m.stream():
            h, _ = m.layer(h, w, cos, sin, mask, relp=True)
        d = m.readout(h, tg, fo, relp=True)
        gr, = torch.autograd.grad(d.sum(), h0)
    m.set_rule("relp")
    return d.detach(), gr


def test_cf_rules(tmp_path):
    """CF rule variants: natural forward values; finite endpoint scores that differ from RelP; with A = B (partner = the
    row itself) the midpoint rules reduce to 'no half rule' (relp_cf = relp_nohalf; relp_cf_rw = no half rule + gradient
    through the routing weights), compared on the gradient w.r.t. the input embeddings."""
    for fam, m0 in _cf_engines(tmp_path):
        m = M.cf_view(m0)
        n, T = 3, 5
        A, Bb = pair_batch(n, T, 81)
        tg, fo = [5, 6, 7], [9, 10, 11]
        pool = torch.ones(n, T, dtype=torch.bool)
        g = Group("s", torch.cat([A, Bb]), tg * 2, fo * 2, record_h_in=True)
        forward_pass(m, [g])
        vs = ["relp", "relp_cf", "relp_cf_rw", "relp_gatedet", "relp_lxt", "relp_nohalf"]
        r = multi_backward(m, g, endpoint_triples(n, "B"), pool, vs)
        for v in vs:
            assert torch.isfinite(r[v]["pair_expert"]).all(), (fam, v)
        for v in vs[1:5]:
            assert not torch.allclose(r[v]["pair_expert"], r["relp"]["pair_expert"]), (fam, v)
            d, _ = _emb_grad(m, torch.cat([A, Bb]), tg * 2, fo * 2, v)
            torch.testing.assert_close(d, g.delta.float(), rtol=1e-5, atol=1e-5)
        AA = torch.cat([A, A])
        for va, vb in (("relp_cf", "relp_nohalf"), ("relp_cf_rw", "relp_nohalf_rw")):
            _, ga = _emb_grad(m, AA, tg * 2, fo * 2, va)
            _, gb = _emb_grad(m, AA, tg * 2, fo * 2, vb)
            torch.testing.assert_close(ga, gb, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("family", FAMS)
def test_evaluate_roles_n_equals_dense_override(family, tmp_path):
    """Neuron units at role positions: evaluate_roles_n = the engine's Override with an explicit [n, T, E, I] selection."""
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T = 3, 6
    A, Bb = pair_batch(n, T, 91)
    tg, fo = [5, 6, 7], [9, 10, 11]
    rolepos = torch.tensor([[2, 5], [3, 5], [2, 5]])
    gen = torch.Generator().manual_seed(4)
    masks = {k: torch.rand(m.L, 2, m.E, m.I, generator=gen) < 0.3 for k in ("a", "b")}
    res = M.evaluate_roles_n(m, A, Bb, tg, fo, rolepos, masks, chunk_rows=6)
    for lab, mk in masks.items():
        for kind in ("noise", "denoise"):
            base = Group("base", torch.cat([A, Bb]), tg * 2, fo * 2, pairs=True, keep=set())

            def ofn(l, w, st, mk=mk, kind=kind):
                S = torch.zeros(n, T, m.E, m.I, dtype=torch.bool, device=DEV)
                for i in range(n):
                    for r in range(2):
                        S[i, rolepos[i, r]] = mk[l, r].to(DEV)
                return Override(rows=torch.ones(n, dtype=torch.bool, device=DEV), S=S, value="source", src=st["layer_out"]["base"],
                                src_rows=torch.arange(n, device=DEV) + (n if kind == "noise" else 0))
            g = Group("iv", A if kind == "noise" else Bb, tg, fo, override_fn=ofn)
            forward_pass(m, [base, g])
            torch.testing.assert_close(res["margin"][lab][kind], g.delta.float().cpu(), rtol=1e-4, atol=1e-4)
