"""Phase 9 (docs/relp_moe_phase9_plan.md): IG baselines on top of the verified streamed engine (imports only; the engine and
relp_moe_p8 are not modified).

standard_triples   IG over the inputs in the standard form (Hanna et al. 2024, EAP-IG-inputs; MIB "AP-IG-inputs"):
                   score = (q_A - q_B) . mean_j beta_j along the straight line between the B and A input embeddings
                   (trapezoid weights over the steps + 1 points of relp_moe_p8.path_forward). relp_moe_p8.path_triples is the
                   path-integral form sum_j (q_{j+1} - q_j) . (beta_j + beta_{j+1}) / 2 (same forward, same backward rules).
"""
from __future__ import annotations

import torch


def standard_triples(n: int, steps: int) -> dict:
    """Rows of relp_moe_p8.path_forward (row = j * n + i; j = 0 is B, j = steps is A): score of pair i =
    sum_j w_j (q_A - q_B) . beta_j with trapezoid weights w_0 = w_steps = 1 / (2 steps), w_j = 1 / steps otherwise."""
    ar = torch.arange(n)
    hi, lo, coef, pair, wt = [], [], [], [], []
    for j in range(steps + 1):
        hi.append(steps * n + ar)
        lo.append(ar)
        coef.append(j * n + ar)
        pair.append(ar)
        wt.append(torch.full((n,), (0.5 if j in (0, steps) else 1.0) / steps))
    hi, lo, coef, pair, wt = (torch.cat(x) for x in (hi, lo, coef, pair, wt))
    return dict(hi=hi, lo=lo, coef=coef, weight=wt, pair=pair, n_pairs=n)


# ----------------------------------------------------------------------------------------------------------------------
# IG over each layer's own activations (Marks et al. 2024, eq. 4; MIB "AP-IG-activations")
# ----------------------------------------------------------------------------------------------------------------------
def _endpoint_records(m, A, Bb):
    """Forward of [A; B]: per layer the residual entering it (B rows), the MoE outputs of A and B, and the routed q / topi of
    both runs (CPU). Returns dict of lists over layers."""
    import torch.nn.functional as F
    n, T = A.shape
    ids = torch.cat([A, Bb]).to(m.dev)
    rec = {"hB": [], "oA": [], "oB": [], "qA": [], "qB": [], "iA": [], "iB": []}
    with torch.no_grad():
        h = F.embedding(ids, m.embed)
        cos, sin = m.rope(T, h)
        mask = m.causal_mask(2 * n, T, h.dtype)
        for l, w in m.stream():
            rec["hB"].append(h[n:].cpu())
            h, r = m.layer(h, w, cos, sin, mask, pairs=True)
            k = m.k
            q = r.q.view(2 * n, T, k, -1)
            ti = r.topi.view(2 * n, T, k)
            rec["oA"].append(r.out[:n].cpu()); rec["oB"].append(r.out[n:].cpu())
            rec["qA"].append(q[:n].cpu()); rec["qB"].append(q[n:].cpu())
            rec["iA"].append(ti[:n].cpu()); rec["iB"].append(ti[n:].cpu())
            del w, r
    return rec


def ig_activations(m, A, Bb, target, foil, pool, n_steps: int = 10, variants=("grad_rw",), chunk: int = 4,
                   with_endpoint: bool = True, log=print) -> dict:
    """IG over each layer's own MoE output, Marks et al. (2024) eq. 4 with N = n_steps, alpha = 0, 1/N, ..., (N - 1)/N.

    For pair i, layer l and alpha: the corrupted input B runs to layer l; at layer l the MoE output at every position is set to
    alpha * o_A + (1 - alpha) * o_B (attention of layer l and everything below = run B); later layers run naturally (their own
    routing). lambda = dF / d(MoE output of layer l), through the later layers with the variant's backward rule (grad_rw = the
    true gradient of the natural model wherever no top-k set switches). Score of (i, l, t, e) = mean_alpha lambda(t) .
    (c_e^A(t) - c_e^B(t)), c_e = routing-weighted output of expert e (0 if not routed); computed as (q_A - q_B) . W_down[e]^T lambda.
    with_endpoint: also run alpha = 1 (forward only) -> 'F' [n, L, N + 1] holds the metric at every point, so that
    F[..., N] - F[..., 0] is the exact effect of patching the whole MoE output of layer l (completeness check).
    m: RuleRelP. pool: bool [n, T] (positions scored). Returns {variant: float32 [n, L, T, E]} + 'F' + 'seconds'."""
    import time
    import torch.nn.functional as F
    t0 = time.time()
    n, T = A.shape
    L, E, H, dev = m.L, m.E, m.H, m.dev
    alphas = [j / n_steps for j in range(n_steps)] + ([1.0] if with_endpoint else [])
    NA = len(alphas)
    rec = _endpoint_records(m, A, Bb)
    log(f"ig_activations: endpoint records ({time.time() - t0:.0f}s)")
    out = {v: torch.zeros(n, L, T, E, dtype=torch.float32) for v in variants}
    Fm = torch.zeros(n, L, NA, dtype=torch.float32)
    pool = pool.to(dev)
    al = torch.tensor(alphas, dtype=torch.float32, device=dev)
    contrib = torch.tensor([1.0] * n_steps + [0.0] * (NA - n_steps), device=dev)     # rows that enter the mean
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        nc = c1 - c0
        G = nc * NA                                  # rows added per layer: (pair, alpha), pair-major
        tg = torch.as_tensor(list(target[c0:c1]), device=dev).repeat_interleave(NA)
        fo = torch.as_tensor(list(foil[c0:c1]), device=dev).repeat_interleave(NA)
        h = None
        h_in = []                                    # CPU, residual entering layer j of the active rows (l_r <= j)
        patches = []                                 # per layer j: interpolated MoE output of its new rows [G, T, H] (CPU)
        with torch.no_grad():
            for j, w in m.stream():
                oA = rec["oA"][j][c0:c1].to(dev).float()
                oB = rec["oB"][j][c0:c1].to(dev).float()
                val = (oB[:, None] + al[None, :, None, None] * (oA - oB)[:, None]).reshape(G, T, H).to(m.dtype)
                new = rec["hB"][j][c0:c1].to(dev).repeat_interleave(NA, 0)
                h = new if h is None else torch.cat([h, new])
                R = h.shape[0]
                h_in.append(h.cpu())
                patches.append(val.cpu())
                mk = torch.zeros(R, T, dtype=torch.bool, device=dev)
                mk[R - G:] = True
                vfull = torch.zeros(R, T, H, dtype=m.dtype, device=dev)
                vfull[R - G:] = val
                cos, sin = m.rope(T, h)
                h, _ = m.layer(h, w, cos, sin, m.causal_mask(R, T, h.dtype), out_patch=(mk, vfull))
                del w, vfull, mk
            hL = h                                    # rows ordered by (layer of the patch, pair, alpha)
            d = m.readout(hL, tg.repeat(L).tolist(), fo.repeat(L).tolist())
            Fm[c0:c1] = d.view(L, nc, NA).permute(1, 0, 2).float().cpu()
        lam = {}
        for v in variants:
            m.set_rule(v, 1.0)
            with torch.enable_grad():
                x = hL.detach().requires_grad_(True)
                dd = m.readout(x, tg.repeat(L).tolist(), fo.repeat(L).tolist(), relp=True)
                lam[v], = torch.autograd.grad(dd.sum(), x)
        del hL, h
        wmean = (contrib / n_steps).repeat(nc)       # [G] weight of each new row in the alpha mean
        for j, w in m.stream(reverse=True):
            R = (j + 1) * G
            # 1) rows patched at layer j: lambda = dF / d(MoE output of layer j) = gradient entering layer j from above
            for v in variants:
                lj = lam[v][R - G:R].float()                                         # [G, T, H]
                lbar = (lj * wmean[:, None, None]).view(nc, NA, T, H).sum(1)          # [nc, T, H]
                qA, qB = rec["qA"][j][c0:c1].to(dev), rec["qB"][j][c0:c1].to(dev)     # [nc, T, k, I]
                iA, iB = rec["iA"][j][c0:c1].to(dev), rec["iB"][j][c0:c1].to(dev)     # [nc, T, k]
                for e in torch.unique(torch.cat([iA, iB])).tolist():
                    ina, inb = iA == e, iB == e                                       # [nc, T, k]
                    sel = (ina.any(-1) | inb.any(-1)) & pool[c0:c1]
                    if not sel.any():
                        continue
                    qa = (qA * ina[..., None]).sum(2).float()                         # [nc, T, I]
                    qb = (qB * inb[..., None]).sum(2).float()
                    beta = F.linear(lbar.to(w.down[e].dtype), w.down[e].t()).float()  # [nc, T, I]
                    sc = ((qa - qb) * beta).sum(-1) * sel
                    out[v][c0:c1, j, :, e] += sc.cpu()
            if j == 0:
                break
            # 2) propagate the rows patched below layer j through layer j (same batch as the forward)
            hin = h_in[j].to(dev)
            mk = torch.zeros(R, T, dtype=torch.bool, device=dev)
            mk[R - G:] = True
            vfull = torch.zeros(R, T, H, dtype=m.dtype, device=dev)
            vfull[R - G:] = patches[j].to(dev)
            cos, sin = m.rope(T, hin)
            mask = m.causal_mask(R, T, hin.dtype)
            for v in variants:
                m.set_rule(v, 1.0)
                go = lam[v][:R].clone()
                go[R - G:] = 0
                with torch.enable_grad():
                    x = hin.detach().requires_grad_(True)
                    ho, _ = m.layer(x, w, cos, sin, mask, relp=True, out_patch=(mk, vfull))
                    gi, = torch.autograd.grad(ho, x, grad_outputs=go)
                lam[v] = gi[:R - G].detach()
                del ho, x, gi
            del hin, vfull, mk, w
        m.set_rule("relp", 1.0)
        log(f"ig_activations: pairs {c1}/{n} ({time.time() - t0:.0f}s)")
        del h_in, patches, lam
        torch.cuda.empty_cache()
    res = dict(out)
    res["F"] = Fm
    res["seconds"] = time.time() - t0
    return res
