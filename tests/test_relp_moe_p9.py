"""GPU tests of moetrace/relp_moe_p9.py on tiny random HF checkpoints (helpers from the Phase-7/8 tests).
Run through the queue: bash scripts/gpu_queue.sh relp-test-p9 -- .venv-relp/bin/python -m pytest tests/test_relp_moe_p9.py -q
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from test_relp_moe_stream import DEV, FAMS, tiny  # noqa: E402
from test_relp_moe_patch import pair_batch  # noqa: E402
from moetrace.relp_moe_p8 import RuleRelP, multi_backward, path_forward, path_triples  # noqa: E402
from moetrace.relp_moe_p9 import standard_triples  # noqa: E402
from moetrace.relp_moe_stream import Group, forward_pass  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("family", FAMS)
def test_standard_ig_form(family, tmp_path):
    """One step: standard form = path-integral form; K steps: standard form = sum_j w_j (q_A - q_B) . beta_j computed
    point by point."""
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 93)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    vs = ["relp", "grad_rw", "grad"]
    g1 = path_forward(m, A, Bb, tg, fo, 1)
    inc = multi_backward(m, g1, path_triples(n, 1), pool, vs)
    std = multi_backward(m, g1, standard_triples(n, 1), pool, vs)
    for v in vs:
        torch.testing.assert_close(std[v]["pair_expert"], inc[v]["pair_expert"], rtol=1e-4, atol=1e-6)
    K = 4
    gk = path_forward(m, A, Bb, tg, fo, K)
    std = multi_backward(m, gk, standard_triples(n, K), pool, vs)
    ar = torch.arange(n)
    ref = {v: torch.zeros_like(std[v]["pair_expert"]) for v in vs}
    for j in range(K + 1):
        tri = dict(hi=K * n + ar, lo=ar, coef=j * n + ar, weight=torch.ones(n), pair=ar, n_pairs=n)
        r = multi_backward(m, gk, tri, pool, vs)
        w = (0.5 if j in (0, K) else 1.0) / K
        for v in vs:
            ref[v] += w * r[v]["pair_expert"]
    for v in vs:
        torch.testing.assert_close(std[v]["pair_expert"], ref[v], rtol=1e-4, atol=1e-6)
    tot_std = std["grad_rw"]["pair_expert"].sum()
    assert torch.isfinite(tot_std)


@pytest.mark.parametrize("family", FAMS)
def test_ig_activations_equals_hf_autograd(family, tmp_path):
    """IG (activations): the streamed implementation equals a brute-force reference on the transformers model (fp32): for every
    pair, layer and alpha, the MoE output of that layer is replaced by alpha * o_A + (1 - alpha) * o_B inside the HF forward of
    the corrupted input, the metric is differentiated by plain autograd (true gradient = rule grad_rw), and the per-expert score
    is mean_alpha lambda . (c_e^A - c_e^B) with c_e from the engine's endpoint records. Also F at alpha = 0 / 1 = the
    corrupted run / the exact whole-layer patch."""
    from test_relp_moe_stream import hf_model
    from moetrace.relp_moe_p9 import ig_activations
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T, N = 3, 5, 4
    A, Bb = pair_batch(n, T, 95)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    pool[:, 0] = False
    res = ig_activations(m, A, Bb, tg, fo, pool, n_steps=N, variants=("grad_rw", "relp"), chunk=2, log=lambda *_: None)
    # engine endpoint records: per-expert contributions of A and B
    g = Group("e", torch.cat([A, Bb]), tg * 2, fo * 2, pairs=True)
    forward_pass(m, [g])
    hf = hf_model(d, torch.float32)
    W = (hf.lm_head.weight[tg] - hf.lm_head.weight[fo]).detach()           # [n, H]
    outs = {}
    hs = [lay.mlp.register_forward_hook(lambda m_, a, o, l=l: outs.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach()))
          for l, lay in enumerate(hf.model.layers)]
    with torch.no_grad():
        hf.model(A.to(DEV), use_cache=False); oA = dict(outs)
        hf.model(Bb.to(DEV), use_cache=False); oB = dict(outs)
    for h_ in hs:
        h_.remove()
    L, E = m.L, m.E
    ref = torch.zeros(n, L, T, E)
    Fref = torch.zeros(n, L, N + 1)
    for l in range(L):
        for j, al in enumerate([x / N for x in range(N)] + [1.0]):
            val = (oB[l] + al * (oA[l] - oB[l])).clone().requires_grad_(True)
            def hook(m_, a, o, val=val):
                return (val, *o[1:]) if isinstance(o, tuple) else val
            hh = hf.model.layers[l].mlp.register_forward_hook(hook)
            with torch.enable_grad():
                hid = hf.model(Bb.to(DEV), use_cache=False).last_hidden_state[:, -1]
                F_ = (hid * W).sum(-1)
                lam, = torch.autograd.grad(F_.sum(), val)
            hh.remove()
            Fref[:, l, j] = F_.detach().cpu()
            if j == N:
                continue
            rec = g.records[l]
            k = m.k
            c = rec.c.view(2 * n, T, k, -1)
            ti = rec.topi.view(2 * n, T, k)
            for e in range(E):
                dc = (c[:n] * (ti[:n] == e)[..., None]).sum(2) - (c[n:] * (ti[n:] == e)[..., None]).sum(2)   # [n, T, H]
                ref[:, l, :, e] += ((dc.float() * lam.float()).sum(-1) * pool.to(DEV)).cpu() / N
    torch.testing.assert_close(res["F"], Fref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(res["grad_rw"], ref, rtol=1e-3, atol=1e-5)
    assert torch.isfinite(res["relp"]).all() and not torch.allclose(res["relp"], res["grad_rw"])


@pytest.mark.parametrize("family", FAMS)
def test_neuron_total_at_selected_positions(family, tmp_path):
    """multi_backward(agg_positions=[s, f]) = the full neuron total at those positions (Phase 9 role-level neuron scores)."""
    d = tiny(family, tmp_path)
    m = RuleRelP(str(d), DEV, torch.float32)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 97)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    g = Group("s", torch.cat([A, Bb]), tg * 2, fo * 2, record_h_in=True)
    forward_pass(m, [g])
    from moetrace.relp_moe_p8 import endpoint_triples
    full = multi_backward(m, g, endpoint_triples(n, "B"), pool, ["relp"], neuron_agg=("relp",))["relp"]["total"]
    sel = multi_backward(m, g, endpoint_triples(n, "B"), pool, ["relp"], neuron_agg=("relp",), agg_positions=[2, 4])["relp"]["total"]
    assert sel.shape[1] == 2
    torch.testing.assert_close(sel, full[:, [2, 4]], rtol=0, atol=0)
