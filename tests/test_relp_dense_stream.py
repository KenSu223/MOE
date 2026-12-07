"""GPU tests of moetrace/relp_dense_stream.py (Phase 9, p9-dense) on tiny random HF checkpoints of the two dense families
(Qwen3ForCausalLM with tied embeddings and per-head q / k norms; MistralForCausalLM with a sliding window), saved by
transformers 5.22.2. Run through the queue:
  bash scripts/gpu_queue.sh relp-p9dense-tests -- .venv-relp/bin/python -m pytest tests/test_relp_dense_stream.py -q

1. The streamed functional forward equals the full HF model (eager) bit for bit in bf16 and fp32 for the same batch, and
   so does the streamed native harness used by `verify`; the RelP forward has the same values.
2. RelP / plain-gradient / single-rule-off scores (relp_backward, relp_backward_endpoint, multi_backward incl. path
   triples, tracked neurons and neuron totals) equal an independent whole-graph autograd reference that implements the
   RelP paper's dense rules as switches (RMSNorm denominators, attention pattern, SiLU gate detached; half rule), fp32.
   For Mistral also against ext14_circuit_relp.FModel (Phase 6). Router variants equal their frozen counterparts.
3. patch_p8 (position, expert = whole MLP, neuron units; natural and every freeze variant), patch_pass, diagnose_pass,
   evaluate_roles and the protocol evaluate equal brute-force recomputation with the reference; lockstep = separate runs.
4. scripts/relp_dense_verify.py runs scripts/relp_sva_moe_run.py verify / score / evaluate / evaluate-multi.

Phase 10 (p10-llama, 2026-11-23): a third family, LlamaForCausalLM with "llama3" RoPE scaling (tiny checkpoint whose
original_max_position_embeddings = 16 puts the rotary frequencies in all three llama3 regimes: kept, smoothed, divided by
the factor). Its engine classes live in scripts/relp_p10_llama_engine.py (subclasses of the dense engine; the dense module is
unchanged so that the Phase-9 dense verification identities stay valid); every parametrised test above runs on it too, the
adapter test runs scripts/relp_p10_llama_engine.py, and test_llama_* check the RoPE scaling, guards, dispatch and identity.
"""
import json
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from moetrace.relp_dense_stream import DenseRuleRelP, DenseStreamRelP, identity_extra, load_engine  # noqa: E402
from moetrace.relp_moe_p8 import (FREEZE, RULES, endpoint_triples, evaluate_roles, lockstep, multi_backward,  # noqa: E402
                                  patch_p8, path_forward, path_triples)
from moetrace.relp_moe_patch import (diagnose_pass, enumerate_units, patch_pass, relp_backward_endpoint,  # noqa: E402
                                     routes_pass)
from moetrace.relp_moe_stream import Group, Override, forward_pass, relp_backward  # noqa: E402
import relp_p10_llama_engine as LL  # noqa: E402  (Phase 10: Llama classes, subclasses of the dense engine)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (layer streamer uses pinned memory)")
DEV = "cuda"
FAMS = ("qwen3", "mistral", "llama")
NONE = dict(norm=False, attn=False, gate=False, half=False)
LLAMA3_ROPE = dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=16)


def stream_cls(family):
    return LL.LlamaStreamRelP if family == "llama" else DenseStreamRelP


def rule_cls(family):
    return LL.LlamaRuleRelP if family == "llama" else DenseRuleRelP


def tiny(family, tmp_path, seed=7):
    from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM, Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    common = dict(vocab_size=48, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                  intermediate_size=12, max_position_embeddings=64, rms_norm_eps=1e-6)
    if family == "qwen3":
        m = Qwen3ForCausalLM(Qwen3Config(head_dim=16, tie_word_embeddings=True, **common))
    elif family == "llama":
        m = LlamaForCausalLM(LlamaConfig(tie_word_embeddings=False, rope_theta=10000.0, rope_scaling=dict(LLAMA3_ROPE), **common))
    else:
        m = MistralForCausalLM(MistralConfig(sliding_window=16, tie_word_embeddings=False, **common))
    with torch.no_grad():  # larger random weights; random norm weights (incl. q / k norms) so that loading them matters
        for p in m.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.3)
            else:
                p.copy_(1 + 0.3 * torch.randn_like(p))
    d = tmp_path / family
    m.save_pretrained(d)
    return d


def hf_model(d, dtype):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(d, dtype=dtype, attn_implementation="eager").to(DEV).eval()


def make_ids(B, T, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(2, 48, (B, T), generator=g)


def pair_batch(n, T, seed):
    A = make_ids(n, T, seed)
    Bb = A.clone()
    Bb[:, 2] = make_ids(n, 1, seed + 1)[:, 0]
    return A, Bb


def u9(u8, neuron=-1):
    return np.concatenate([u8, np.full((len(u8), 1), neuron, dtype=np.int64)], 1)


def scored(m, A, Bb, tg, fo):
    g = Group("s", torch.cat([A, Bb]), tg * 2, fo * 2, record_h_in=True)
    forward_pass(m, [g])
    return g


# ---- independent reference: whole graph, HF parameters, RelP rules as switches ------------------------------------------
class DenseRef:
    def __init__(self, model):
        c = model.config
        self.m = model
        self.L, self.H, self.nH, self.nKV = c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.num_key_value_heads
        self.D = getattr(c, "head_dim", None) or self.H // self.nH
        self.eps = c.rms_norm_eps
        self.qk = hasattr(model.model.layers[0].self_attn, "q_norm")
        self.W_U = model.lm_head.weight

    def embed(self, ids):
        return self.m.model.embed_tokens.weight[ids.to(DEV)].detach()

    def rms(self, x, w, frozen, r=None):
        xf = x.float()
        if r is None:
            r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if frozen:
            r = r.detach()
        return w * (xf * r).to(x.dtype), r

    @staticmethod
    def act(g, u, rules, forced=None):
        if forced is not None:                       # SiLU gate held at the base run (patch_p8 'G')
            g_b, s_b, sig_b = forced
            return (s_b + (g - g_b) * sig_b) * u
        if rules["gate"]:
            s = g * torch.sigmoid(g).detach()
            s = s + (F.silu(g) - s).detach()
        else:
            s = F.silu(g)
        if rules["half"]:
            return 0.5 * (s * u.detach() + s.detach() * u)
        return s * u

    def forward(self, h, tg, fo, rules=NONE, interv=None, force=None, r_final=None, record=False, grad=False):
        """h: input embeddings [B, T, H]. interv {l: (S, V)}: q := where(S, V, q) (S, V broadcast to [B, T, I]).
        force {l: {'p', 'r1', 'r2', 'gate'}}: attention pattern / residual-stream norm denominators / SiLU gates held at
        given values. r_final: final-norm denominator [B, 1]. Returns delta, q (list), out (list), rec (base quantities)."""
        mm = self.m.model
        B, T, _ = h.shape
        if grad:
            h = h.detach().requires_grad_(True)
        cos, sin = mm.rotary_emb(h, torch.arange(T, device=DEV)[None])
        cos, sin = cos[:, None], sin[:, None]
        causal = torch.full((T, T), float("-inf"), device=DEV).triu(1)
        rot = lambda t: torch.cat((-t[..., self.D // 2:], t[..., : self.D // 2]), -1)  # noqa: E731
        qs, outs = [], []
        rec = {k: [] for k in ("p", "r1", "r2", "gate", "h")}
        for l, lay in enumerate(mm.layers):
            fl = (force or {}).get(l, {})
            at = lay.self_attn
            x, r1 = self.rms(h, lay.input_layernorm.weight, rules["norm"], fl.get("r1"))
            q = F.linear(x, at.q_proj.weight).view(B, T, self.nH, self.D)
            k = F.linear(x, at.k_proj.weight).view(B, T, self.nKV, self.D)
            v = F.linear(x, at.v_proj.weight).view(B, T, self.nKV, self.D).transpose(1, 2)
            if self.qk:
                q = self.rms(q, at.q_norm.weight, rules["norm"])[0]
                k = self.rms(k, at.k_norm.weight, rules["norm"])[0]
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
            rep = self.nH // self.nKV
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            if "p" in fl:
                p = fl["p"]
            else:
                p = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * self.D ** -0.5 + causal, -1, dtype=torch.float32).to(q.dtype)
                if rules["attn"]:
                    p = p.detach()
            a = F.linear(torch.matmul(p, v).transpose(1, 2).reshape(B, T, -1), at.o_proj.weight)
            h = h + a
            x2, r2 = self.rms(h, lay.post_attention_layernorm.weight, rules["norm"], fl.get("r2"))
            mlp = lay.mlp
            g, u = F.linear(x2, mlp.gate_proj.weight), F.linear(x2, mlp.up_proj.weight)
            qn = self.act(g, u, rules, fl.get("gate"))
            if interv is not None and l in interv:
                S, V = interv[l]
                qn = torch.where(S, V.to(qn.dtype), qn)
            qs.append(qn)
            o = F.linear(qn, mlp.down_proj.weight)
            outs.append(o)
            if record:
                rec["p"].append(p.detach())
                rec["r1"].append(r1.detach())
                rec["r2"].append(r2.detach())
                rec["gate"].append((g.detach(), F.silu(g).detach(), torch.sigmoid(g).detach()))
            h = h + o
            if record:
                rec["h"].append(h.detach())
        hN, rf = self.rms(h[:, -1], mm.norm.weight, rules["norm"], r_final)
        u = self.W_U[torch.as_tensor(tg, device=DEV)].float() - self.W_U[torch.as_tensor(fo, device=DEV)].float()
        delta = (hN.float() * u).sum(-1)
        return dict(delta=delta, q=qs, out=outs, rec=rec, r_final=rf.detach(), h=h)


def ref_rules(name):
    return {k: RULES[name][k] for k in ("norm", "attn", "gate", "half")}


def ref_point_q_beta(R, h, t, f, rules):
    """q (list of [T, I]) and beta = d delta / d q (list of [T, I]) at one input point (one row)."""
    with torch.enable_grad():
        r = R.forward(h, [t], [f], rules=rules, grad=True)
        beta = torch.autograd.grad(r["delta"].sum(), r["q"])
    return [q[0].detach().float() for q in r["q"]], [b[0].float() for b in beta]


def ref_scores(R, A, Bb, tg, fo, rules, coef, pool):
    """[n, L, T, I] neuron scores (q_A - q_B) . beta_coef per pair (pool-masked), the reference for endpoint triples."""
    n, T = A.shape
    out = []
    for i in range(n):
        qa, ba = ref_point_q_beta(R, R.embed(A[i:i + 1]), tg[i], fo[i], rules)
        qb, bb = ref_point_q_beta(R, R.embed(Bb[i:i + 1]), tg[i], fo[i], rules)
        beta = ba if coef == "A" else bb
        pm = pool[i].to(DEV)[:, None].float()
        out.append(torch.stack([(qa[l] - qb[l]) * beta[l] * pm for l in range(R.L)]))
    return torch.stack(out).cpu()


def ref_path_scores(R, A, Bb, tg, fo, rules, steps, pool):
    """[n, L, T, I]: sum_j (q_{j+1} - q_j) . (beta_j + beta_{j+1}) / 2 along the embedding line B -> A (path_triples)."""
    n, T = A.shape
    out = []
    for i in range(n):
        eA, eB = R.embed(A[i:i + 1]), R.embed(Bb[i:i + 1])
        pts = [eB] + [(eB.float() + (j / steps) * (eA.float() - eB.float())).to(eB.dtype) for j in range(1, steps)] + [eA]
        qb = [ref_point_q_beta(R, p, tg[i], fo[i], rules) for p in pts]
        pm = pool[i].to(DEV)[:, None].float()
        sc = []
        for l in range(R.L):
            s = sum((qb[j + 1][0][l] - qb[j][0][l]) * 0.5 * (qb[j][1][l] + qb[j + 1][1][l]) for j in range(steps))
            sc.append(s * pm)
        out.append(torch.stack(sc))
    return torch.stack(out).cpu()


# ======================================================================================================================
@pytest.mark.parametrize("family", FAMS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_streamed_forward_equals_hf_model(family, dtype, tmp_path):
    d = tiny(family, tmp_path)
    ref = hf_model(d, dtype)
    ids = make_ids(5, 6)
    tg, fo = [3] * 5, [9] * 5
    outs, qs, hs = {}, {}, []
    for l, lay in enumerate(ref.model.layers):
        hs.append(lay.mlp.register_forward_hook(lambda m_, a, o, l=l: outs.__setitem__(l, o.detach())))
        hs.append(lay.mlp.down_proj.register_forward_pre_hook(lambda m_, a, l=l: qs.__setitem__(l, a[0].detach())))
    with torch.no_grad():
        normed = ref.model(ids.to(DEV), use_cache=False).last_hidden_state
    for h in hs:
        h.remove()
    W = ref.lm_head.weight
    delta_hf = (normed[:, -1].float() * (W[torch.tensor(tg, device=DEV)].float() - W[torch.tensor(fo, device=DEV)].float())).sum(-1)
    for cls in (stream_cls(family), rule_cls(family)):
        m = cls(str(d), DEV, dtype)
        assert (m.E, m.k, m.moe, m.dense) == (1, 1, False, True)
        gf = Group("f", ids, tg, fo, record_out=True, record_route=True, record_dense_q=True)
        gn = Group("n", ids, tg, fo, native=True, record_out=True, record_route=True, record_dense_q=True)
        gr = Group("r", ids, tg, fo, relp=True, record_out=True, record_dense_q=True)
        forward_pass(m, [gf, gn, gr])
        for g in (gf, gn, gr):
            assert torch.equal(g.delta, delta_hf), (cls.__name__, g.name, (g.delta - delta_hf).abs().max())
            for l in range(m.L):
                assert torch.equal(g.outs[l], outs[l]), (g.name, l)
                assert torch.equal(g.dense_q[l][:, :, 0], qs[l].cpu()), (g.name, l)
        for g in (gf, gn):
            for l in range(m.L):
                assert torch.equal(g.routes[l][0], torch.zeros(5, 6, 1, dtype=torch.long))
                assert (g.routes[l][1] == 1).all()
                assert g.routes[l][1].dtype == gn.routes[l][1].dtype


@pytest.mark.parametrize("family", FAMS)
def test_complete_position_patches_are_bitwise_output_patches(family, tmp_path):
    """bf16: complete-position q patch = MLP output patch = native output hook patch; patch_p8 expert unit = position
    unit (the one expert IS the MLP)."""
    d = tiny(family, tmp_path)
    m = stream_cls(family)(str(d), DEV, torch.bfloat16)
    T = 6
    A = make_ids(1, T, 31)
    Bb = A.clone()
    Bb[0, 1] = 41
    tg, fo = [5], [9]
    for l_patch in range(m.L):
        Sfull = torch.zeros(T, 1, m.I, dtype=torch.bool, device=DEV)
        Sfull[-1] = True
        bt = torch.zeros(1, T, dtype=torch.bool, device=DEV)
        bt[0, -1] = True
        ga = Group("A", A, tg, fo, pairs=True, keep=set(), record_out=True)
        gh = Group("Ahf", A, tg, fo, native=True, record_out=True)
        gq = Group("q", Bb, tg, fo, override_fn=lambda l, w, st: Override(
            rows=torch.tensor([True], device=DEV), S=Sfull, value="source", src=st["layer_out"]["A"],
            src_rows=torch.tensor([0], device=DEV)) if l == l_patch else None)
        go = Group("o", Bb, tg, fo, out_patch_fn=lambda l, st: (bt, st["groups"]["A"].outs[l]) if l == l_patch else None)
        gn = Group("n", Bb, tg, fo, native=True, out_patch_fn=lambda l, st: (bt, st["groups"]["Ahf"].outs[l]) if l == l_patch else None)
        forward_pass(m, [ga, gh, gq, go, gn])
        assert torch.equal(gq.delta, go.delta) and torch.equal(gq.delta, gn.delta), l_patch
    n = 2
    A2, B2 = pair_batch(n, T, 33)
    units = np.array([(i, di, kind, l, t, 0, 1, 1, -1) for i in range(n) for di in (0, 1) for kind in (0, 1)
                      for l in range(m.L) for t in (2, 4, 5)], dtype=np.int64)
    out = patch_p8(m, A2, B2, [5, 6], [9, 10], units, variants=("natural", "R", "Rset"), sub_rows=5)
    pos, exp = out["margin"][units[:, 2] == 0], out["margin"][units[:, 2] == 1]
    assert np.array_equal(pos, exp)
    assert np.array_equal(out["margin"][:, 0], out["margin"][:, 1]) and np.array_equal(out["margin"][:, 0], out["margin"][:, 2])
    assert (out["route_changes"] == 0).all()
    # the dense model needs no rerouting bookkeeping: routes_pass / enumerate_units give expert 0 everywhere
    ta, tb = routes_pass(m, A2, B2)
    assert (ta == 0).all() and (tb == 0).all() and ta.shape == (m.L, n, T, 1)
    eu = enumerate_units(ta.numpy(), tb.numpy(), positions=[2, 5])
    assert len(eu) == n * 2 * m.L * 2 * 2 and set(eu[eu[:, 2] == 1, 5].tolist()) == {0}


@pytest.mark.parametrize("family", FAMS)
@pytest.mark.parametrize("mode", ["paired", "unpaired"])
def test_relp_backward_equals_autograd_reference(family, mode, tmp_path):
    """relp_moe_stream.relp_backward (the protocol's score) = the four-rule autograd reference (fp32)."""
    d = tiny(family, tmp_path)
    R = DenseRef(hf_model(d, torch.float32))
    m = stream_cls(family)(str(d), DEV, torch.float32)
    n, T = 4, 6
    A, Bb = pair_batch(n, T, 11)
    tg, fo = [5, 6, 7, 8], [9, 10, 11, 12]
    pool = torch.ones(n, T, dtype=torch.bool)
    pool[:, 0] = False                            # a special-token-like position is excluded from scoring
    ids = torch.cat([A, Bb]) if mode == "paired" else A
    g = Group("s", ids, tg * (2 if mode == "paired" else 1), fo * (2 if mode == "paired" else 1), record_h_in=True)
    forward_pass(m, [g])
    total, support, _ = relp_backward(m, g, n, pool, mode)
    rules = ref_rules("relp")
    exp = torch.zeros(m.L, T, 1, m.I, dtype=torch.float64)
    exp_sup = torch.zeros(m.L, T, 1, m.I, dtype=torch.bool)
    for i in range(n):
        qa, ba = ref_point_q_beta(R, R.embed(A[i:i + 1]), tg[i], fo[i], rules)
        qb = ref_point_q_beta(R, R.embed(Bb[i:i + 1]), tg[i], fo[i], rules)[0] if mode == "paired" else [torch.zeros_like(x) for x in qa]
        pm = pool[i].to(DEV)[:, None]
        for l in range(m.L):
            exp[l, :, 0] += torch.where(pm, (qa[l] - qb[l]) * ba[l], 0).double().cpu()
            exp_sup[l, :, 0] |= (((qa[l] != 0) | (qb[l] != 0)) & pm).cpu()
    assert torch.equal(support.cpu(), exp_sup)
    torch.testing.assert_close(total.cpu(), exp, rtol=2e-4, atol=1e-5)
    torch.testing.assert_close(total.sum(-1).cpu(), exp.sum(-1), rtol=2e-4, atol=1e-5)
    assert exp.abs().max() > 1e-2                 # not a vacuous comparison


@pytest.mark.parametrize("family", FAMS)
def test_rule_variants_equal_autograd_reference(family, tmp_path):
    """multi_backward: every non-router variant (relp, grad = plain autograd, single rules off) at endpoints A and B = the
    reference with the same switches; router variants = their frozen counterparts bit for bit (no router); tracked
    neurons and neuron totals; relp_backward_endpoint('A') = relp_backward, ('B') = reference."""
    d = tiny(family, tmp_path)
    R = DenseRef(hf_model(d, torch.float32))
    m = rule_cls(family)(str(d), DEV, torch.float32)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 51)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    pool[:, 0] = False
    g = scored(m, A, Bb, tg, fo)
    plain = ["relp", "grad", "relp_nohalf", "relp_nonorm", "relp_noattn", "relp_nogate"]
    router = {"relp_rw": "relp", "relp_rw3": "relp", "relp_soft05": "relp", "relp_soft1": "relp", "relp_soft2": "relp",
              "grad_rw": "grad"}
    assert set(plain) | set(router) == set(RULES)
    tau = torch.ones(m.L)
    for ep in ("A", "B"):
        res = multi_backward(m, g, endpoint_triples(n, ep), pool, plain + list(router), neuron_agg=("relp", "grad"), tau=tau)
        for v in plain:
            exp = ref_scores(R, A, Bb, tg, fo, ref_rules(v), ep, pool)                  # [n, L, T, I]
            torch.testing.assert_close(res[v]["pair_expert"][..., 0].double(), exp.sum(-1).double(), rtol=2e-4, atol=1e-5)
            if v in ("relp", "grad"):
                torch.testing.assert_close(res[v]["total"][:, :, 0], exp.sum(0).double(), rtol=2e-4, atol=1e-5)
            assert exp.abs().max() > 1e-2
        for v, base in router.items():
            assert torch.equal(res[v]["pair_expert"], res[base]["pair_expert"]), (ep, v)
        assert not torch.equal(res["relp"]["pair_expert"], res["grad"]["pair_expert"])
        for v in plain[2:]:
            assert not torch.equal(res[v]["pair_expert"], res["relp"]["pair_expert"]), v
        # protocol / Phase-7 entry points
        t0, s0, r0 = relp_backward_endpoint(m, g, n, pool, ep, per_row=True)
        assert torch.equal(res["relp"]["total"], t0.cpu()) and torch.equal(res["support"], s0.cpu())
        assert torch.equal(res["relp"]["pair_expert"], r0)
        if ep == "A":
            t1, s1, _ = relp_backward(m, g, n, pool, "paired")
            assert torch.equal(t0, t1) and torch.equal(s0, s1)
        # tracked neurons = the reference's per-pair neuron scores
        track = torch.tensor([(l, t, 0, j) for l in range(m.L) for t in (2, 4) for j in (0, 5, m.I - 1)])
        tr = multi_backward(m, g, endpoint_triples(n, ep), pool, ["relp", "grad"], track=track)
        for v in ("relp", "grad"):
            exp = ref_scores(R, A, Bb, tg, fo, ref_rules(v), ep, pool)
            torch.testing.assert_close(tr[v]["tracked"].double(), exp[:, track[:, 0], track[:, 1], track[:, 3]].double(),
                                       rtol=2e-4, atol=1e-5)


def test_relp_equals_phase6_fmodel_on_mistral(tmp_path):
    """Second, pre-existing reference (ext14_circuit_relp.FModel, Phase 6 RelP for Mistral-7B): node gradients with and
    without the RelP rules = multi_backward 'relp' / 'grad' at endpoint A (fp32)."""
    from moetrace.ext14_circuit_relp import FModel
    d = tiny("mistral", tmp_path)
    fm = FModel(str(d), device=DEV, dtype=torch.float32)
    m = DenseRuleRelP(str(d), DEV, torch.float32)
    n, T = 3, 6
    A, Bb = pair_batch(n, T, 57)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    g = scored(m, A, Bb, tg, fo)
    res = multi_backward(m, g, endpoint_triples(n, "A"), pool, ["relp", "grad"])
    with torch.no_grad():
        qa = fm.forward(A.to(DEV), tg, fo, record=True)["q"]
        qb = fm.forward(Bb.to(DEV), tg, fo, record=True)["q"]
    for v, relp in (("relp", True), ("grad", False)):
        _, grads = fm.node_grads(A.to(DEV), tg, fo, relp)
        exp = torch.stack([((qa[l] - qb[l]) * grads[l]).sum(-1) for l in range(m.L)], 1).cpu()     # [n, L, T]
        torch.testing.assert_close(res[v]["pair_expert"][..., 0], exp, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize("family", FAMS)
def test_path_scores_equal_reference(family, tmp_path):
    """path_forward + path_triples (IG-style path, 3 steps) = the reference integrated point by point; endpoints of the
    path = the two runs; one segment = mean of the endpoint scores."""
    d = tiny(family, tmp_path)
    R = DenseRef(hf_model(d, torch.float32))
    m = rule_cls(family)(str(d), DEV, torch.float32)
    n, T, steps = 2, 5, 3
    A, Bb = pair_batch(n, T, 91)
    tg, fo = [5, 6], [9, 10]
    pool = torch.ones(n, T, dtype=torch.bool)
    g = scored(m, A, Bb, tg, fo)
    gp = path_forward(m, A, Bb, tg, fo, steps)
    torch.testing.assert_close(gp.delta[:n], g.delta[n:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gp.delta[-n:], g.delta[:n], rtol=1e-5, atol=1e-5)
    res = multi_backward(m, gp, path_triples(n, steps), pool, ["relp", "grad", "grad_rw"])
    for v in ("relp", "grad"):
        exp = ref_path_scores(R, A, Bb, tg, fo, ref_rules(v), steps, pool)
        torch.testing.assert_close(res[v]["pair_expert"][..., 0].double(), exp.sum(-1).double(), rtol=2e-4, atol=1e-5)
    assert torch.equal(res["grad"]["pair_expert"], res["grad_rw"]["pair_expert"])
    g1 = path_forward(m, A, Bb, tg, fo, 1)
    one = multi_backward(m, g1, path_triples(n, 1), pool, ["relp"])["relp"]["pair_expert"]
    ea = multi_backward(m, g, endpoint_triples(n, "A"), pool, ["relp"])["relp"]["pair_expert"]
    eb = multi_backward(m, g, endpoint_triples(n, "B"), pool, ["relp"])["relp"]["pair_expert"]
    torch.testing.assert_close(one, 0.5 * (ea + eb), rtol=1e-4, atol=1e-5)


def _ref_unit(R, A, Bb, tg, fo, unit, variant):
    """Brute force for one patch_p8 unit: the input run with q at (layer, position[, neuron]) := the source run's, later
    layers frozen to the unpatched input run as the variant says. Returns (margin, direct)."""
    i, di, kind, l, t, e, _, _, nj = (int(x) for x in unit)
    inp, src = (Bb, A) if di == 0 else (A, Bb)
    with torch.no_grad():
        ri = R.forward(R.embed(inp[i:i + 1]), [tg[i]], [fo[i]], record=True)
        rs = R.forward(R.embed(src[i:i + 1]), [tg[i]], [fo[i]])
        T = A.shape[1]
        S = torch.zeros(1, T, R.m.config.intermediate_size, dtype=torch.bool, device=DEV)
        if kind == 2:
            S[0, t, nj] = True
        else:
            S[0, t] = True
        f_r, f_set, f_a, f_n, f_g = FREEZE[variant]
        force = {}
        for l2 in range(l + 1, R.L):
            fl = {}
            if f_a:
                fl["p"] = ri["rec"]["p"][l2]
            if f_n:
                fl["r1"], fl["r2"] = ri["rec"]["r1"][l2], ri["rec"]["r2"][l2]
            if f_g:
                fl["gate"] = ri["rec"]["gate"][l2]
            force[l2] = fl
        r = R.forward(R.embed(inp[i:i + 1]), [tg[i]], [fo[i]], interv={l: (S, rs["q"][l])}, force=force,
                      r_final=ri["r_final"] if f_n else None)
        direct = float("nan")
        if t == T - 1:
            dq = torch.where(S, rs["q"][l], ri["q"][l])[0, t] - ri["q"][l][0, t]
            do = F.linear(dq, R.m.model.layers[l].mlp.down_proj.weight)
            udir = (R.W_U[tg[i]].float() - R.W_U[fo[i]].float()) * R.m.model.norm.weight.float()
            direct = float((do.float() * udir).sum() * ri["r_final"][0, 0])
    return float(r["delta"][0]), direct


@pytest.mark.parametrize("family", FAMS)
def test_patch_tools_equal_brute_force(family, tmp_path):
    """patch_p8 (position / expert / neuron units, natural and freeze variants A, N, RA, RAN, RANG; R / Rset = natural),
    its direct effect, patch_pass and diagnose_pass = brute-force recomputation with the reference (fp32)."""
    d = tiny(family, tmp_path)
    R = DenseRef(hf_model(d, torch.float32))
    m = rule_cls(family)(str(d), DEV, torch.float32)
    n, T = 2, 5
    A, Bb = pair_batch(n, T, 61)
    tg, fo = [5, 6], [9, 10]
    ta, tb = routes_pass(m, A, Bb)
    u8 = enumerate_units(ta.numpy(), tb.numpy(), positions=[2, 3, 4])           # position units and expert-0 units
    units = np.concatenate([u9(u8), u9(u8[u8[:, 2] == 1], 0), u9(u8[u8[:, 2] == 1], 7)])
    units[len(u8):, 2] = 2                                                      # neuron units 0 and 7
    var = ("natural", "R", "Rset", "A", "N", "RA", "RAN", "RANG")
    out = patch_p8(m, A, Bb, tg, fo, units, variants=var, sub_rows=7)
    for vi, v in enumerate(var):
        ref = np.array([_ref_unit(R, A, Bb, tg, fo, u, v)[0] for u in units])
        np.testing.assert_allclose(out["margin"][:, vi], ref, rtol=1e-4, atol=1e-4, err_msg=v)
    dref = np.array([_ref_unit(R, A, Bb, tg, fo, u, "natural")[1] for u in units])
    np.testing.assert_allclose(out["direct"], dref, rtol=1e-4, atol=1e-4, equal_nan=True)
    assert np.isfinite(dref).sum() > 0
    inp = np.where(units[:, 1] == 0, out["margin_B"][units[:, 0]], out["margin_A"][units[:, 0]])
    assert np.abs(out["margin"][:, 0] - inp).max() > 1e-3
    for vi in (3, 4, 7):
        assert np.abs(out["margin"][:, vi] - out["margin"][:, 0]).max() > 1e-4, var[vi]
    # Phase-7 patch tools on the same units (position + expert units)
    pp = patch_pass(m, A, Bb, tg, fo, u8, sub_rows=7)
    np.testing.assert_allclose(pp.margin, out["margin"][: len(u8), 0], rtol=1e-5, atol=1e-5)
    assert (pp.route_changes == 0).all()
    dg = diagnose_pass(m, A, Bb, tg, fo, u8, sub_rows=5)
    np.testing.assert_allclose(dg["frozen_routing"], dg["natural"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(dg["natural"], pp.margin, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dg["frozen_attention"], out["margin"][: len(u8), 3], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dg["direct"], out["direct"][: len(u8)], rtol=1e-5, atol=1e-5, equal_nan=True)
    # null patch: every variant returns the unpatched margin
    z = patch_p8(m, A, Bb, tg, fo, units, variants=tuple(FREEZE), sub_rows=7, scale=0.0)
    base = np.where(units[:, 1] == 0, z["margin_B"][units[:, 0]], z["margin_A"][units[:, 0]])
    for i in range(len(FREEZE)):
        np.testing.assert_allclose(z["margin"][:, i], base, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("family", FAMS)
def test_rules_are_derivatives_of_the_frozen_models(family, tmp_path):
    """Finite differences of a scaled whole-MLP-output patch (denoise) against the endpoint-B scores: 'grad' (= 'grad_rw')
    = derivative of the natural dense model; 'relp_nohalf' = derivative of the model with everything RelP holds fixed
    frozen (RANG); 'relp' (half rule) is not, except in the last layer."""
    d = tiny(family, tmp_path)
    m = rule_cls(family)(str(d), DEV, torch.float32)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 81)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    g = scored(m, A, Bb, tg, fo)
    res = multi_backward(m, g, endpoint_triples(n, "B"), pool, ["relp", "grad", "relp_nohalf"])
    units = np.array([(i, 0, 0, l, t, -1, 0, 0, -1) for i in range(n) for l in range(m.L) for t in (2, 3, 4)], dtype=np.int64)
    eps = 0.02
    var = ("natural", "RANG")
    up = patch_p8(m, A, Bb, tg, fo, units, variants=var, scale=eps)
    dn = patch_p8(m, A, Bb, tg, fo, units, variants=var, scale=-eps)
    fd = (up["margin"] - dn["margin"]) / (2 * eps)
    i, l, t = units[:, 0], units[:, 3], units[:, 4]
    for vi, rule in ((0, "grad"), (1, "relp_nohalf")):
        sc = res[rule]["pair_expert"][i, l, t, 0].numpy()
        np.testing.assert_allclose(fd[:, vi], sc, rtol=3e-2, atol=3e-3, err_msg=rule)
    sc = res["relp"]["pair_expert"][i, l, t, 0].numpy()
    last = l == m.L - 1
    np.testing.assert_allclose(fd[last, 1], sc[last], rtol=3e-2, atol=3e-3)
    assert np.abs(fd[~last, 1] - sc[~last]).max() > 1e-2


@pytest.mark.parametrize("family", FAMS)
def test_evaluate_roles_equals_brute_force_and_protocol(family, tmp_path):
    """evaluate_roles (role units = the MLP at per-row positions; 'all' = the MLP at every pool position of a layer) =
    the reference with q := source q at the selected sites, and = the protocol's evaluate (relp_sva_moe_run)."""
    import relp_sva_moe_run as Rn
    d = tiny(family, tmp_path)
    R = DenseRef(hf_model(d, torch.float32))
    m = stream_cls(family)(str(d), DEV, torch.float32)
    n, T = 3, 6
    A, Bb = pair_batch(n, T, 111)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(T, dtype=torch.bool)
    pool[0] = False
    rolepos = torch.tensor([[2, T - 1], [3, T - 1], [2, 4]])
    Label = namedtuple("Label", "ranking seed budget")
    gen = torch.Generator().manual_seed(5)
    role_masks = {Label("a", 0, k_): torch.rand(m.L, 2, 1, generator=gen) < p_ for k_, p_ in ((1, 0.3), (2, 0.7))}
    role_masks[Label("a", 0, 3)] = torch.ones(m.L, 2, 1, dtype=torch.bool)
    all_masks = {Label("w", 0, 1): torch.tensor([[True], [False], [True]]), Label("w", 0, 2): torch.ones(m.L, 1, dtype=torch.bool)}
    I = m.I
    with torch.no_grad():
        runs = {(nm, i): R.forward(R.embed(x[i:i + 1]), [tg[i]], [fo[i]]) for nm, x in (("A", A), ("B", Bb)) for i in range(n)}
    for masks, unit in ((role_masks, "role"), (all_masks, "all")):
        out = evaluate_roles(m, A, Bb, tg, fo, pool, rolepos, masks, unit, chunk_rows=7)
        for lab, mk in masks.items():
            for kind in ("noise", "denoise"):
                for i in range(n):
                    inp, src = ("A", "B") if kind == "noise" else ("B", "A")
                    interv = {}
                    for l in range(m.L):
                        S = torch.zeros(1, T, I, dtype=torch.bool, device=DEV)
                        if unit == "role":
                            for r in range(2):
                                if mk[l, r, 0]:
                                    S[0, rolepos[i, r]] = True
                        elif mk[l, 0]:
                            S[0, pool.to(DEV)] = True
                        interv[l] = (S, runs[(src, i)]["q"][l])
                    with torch.no_grad():
                        x = A if inp == "A" else Bb
                        exp = R.forward(R.embed(x[i:i + 1]), [tg[i]], [fo[i]], interv=interv)["delta"]
                    assert abs(float(out["margin"][lab][kind][i]) - float(exp[0])) < 1e-4, (unit, lab, kind, i)
    # the protocol's batched evaluate (fixed positions) agrees with evaluate_roles
    rows = [{"row_id": f"r{i}", "group_id": f"g{i}", "input_ids": A[i].tolist(), "reference_ids": Bb[i].tolist(),
             "target_id": tg[i], "foil_id": fo[i], "special_tokens_mask": [1] + [0] * (T - 1)} for i in range(n)]
    pos = [2, T - 1]
    ep = {}
    for lab, mk in role_masks.items():
        x = torch.zeros(m.L, T, 1, dtype=torch.bool)
        x[:, pos[0]], x[:, pos[1]] = mk[:, 0], mk[:, 1]
        ep[lab] = x
    ref = Rn.evaluate(m, rows, [{"masks": ep, "unit": "expert_position", "baseline": "zero", "qmean": None}], "non_special", 1040)
    outf = evaluate_roles(m, A, Bb, tg, fo, pool, torch.tensor([pos] * n), role_masks, "role")
    for r in ref[0]:
        if r["intervention"] in ("noise", "denoise"):
            lab = Label(r["ranking"], r["seed"], r["budget"])
            assert abs(float(outf["margin"][lab][r["intervention"]][int(r["row_id"][1:])]) - r["margin"]) < 1e-4
            assert r["topk_changed_layer_positions"] == 0 and r["routing_weight_l1"] == 0


@pytest.mark.parametrize("family", FAMS)
def test_lockstep_equals_separate_runs(family, tmp_path):
    """Buckets of different length served by shared passes = each bucket alone, bit for bit (bf16)."""
    d = tiny(family, tmp_path)
    m = rule_cls(family)(str(d), DEV, torch.bfloat16)
    buckets = []
    for bi, (n, T) in enumerate(((3, 5), (2, 7), (4, 4))):
        A, Bb = pair_batch(n, T, 100 + bi)
        buckets.append((A, Bb, [5 + i for i in range(n)], [20 + i for i in range(n)]))

    def job(mp, b, extra_pass):
        A, Bb, tg, fo = b
        n, T = A.shape
        pool = torch.ones(n, T, dtype=torch.bool)
        g = scored(mp, A, Bb, tg, fo)
        res = multi_backward(mp, g, endpoint_triples(n, "B"), pool, ["relp", "grad"])
        ta, tb = routes_pass(mp, A, Bb)
        units = u9(enumerate_units(ta.numpy(), tb.numpy(), positions=[2, T - 1]))
        out = [g.delta.cpu(), res["relp"]["pair_expert"], res["grad"]["pair_expert"],
               torch.from_numpy(patch_p8(mp, A, Bb, tg, fo, units, variants=("natural", "A"), sub_rows=7)["margin"])]
        if extra_pass:
            out.append(scored(mp, A, Bb, tg, fo).delta.cpu())
        return out

    alone = [job(m, b, i == 1) for i, b in enumerate(buckets)]
    together = lockstep(m, [lambda mp, b=b, i=i: job(mp, b, i == 1) for i, b in enumerate(buckets)])
    for a, t in zip(alone, together):
        assert len(a) == len(t)
        for x, y in zip(a, t):
            assert torch.equal(x, y)


@pytest.mark.parametrize("family", FAMS)
def test_gate_probe_dense(family, tmp_path):
    """relp_dense_stream.gate_probe: the keys / shapes of relp_moe_p8.gate_probe; constant routing fields; SiLU-gate, norm,
    attention and residual differences = the reference's records (fp32); zero for identical runs; MoE engines get the
    original probe; the runner adapter dispatches relp_moe_p8.gate_probe."""
    import relp_dense_verify
    from moetrace import relp_moe_p8
    from moetrace.relp_dense_stream import gate_probe
    sys.path.insert(0, str(ROOT / "tests"))
    from test_relp_moe_stream import tiny as tiny_moe
    d = tiny(family, tmp_path)
    R = DenseRef(hf_model(d, torch.float32))
    m = rule_cls(family)(str(d), DEV, torch.float32)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 121)
    pr = gate_probe(m, A, Bb, 2)
    dm = tiny_moe("mixtral", tmp_path)
    mm = load_engine(dm, DEV, torch.float32)
    ref_moe = relp_moe_p8.gate_probe(mm, A, Bb, 2)
    assert set(pr) == set(ref_moe)
    for key, v in ref_moe.items():
        assert pr[key].shape[:-1] == v.shape[:-1] if key in ("logits", "topi") else pr[key].shape == v.shape, key
    assert (pr["jaccard"] == 1).all() and (pr["tv_w"] == 0).all() and np.isnan(pr["margin_A"]).all() and (pr["tau"] == 0).all()
    with torch.no_grad():
        ra = [R.forward(R.embed(A[i:i + 1]), [5], [9], record=True)["rec"] for i in range(n)]
        rb = [R.forward(R.embed(Bb[i:i + 1]), [5], [9], record=True)["rec"] for i in range(n)]
    for i in range(n):
        for l in range(m.L):
            ds = (ra[i]["gate"][l][2] - rb[i]["gate"][l][2]).abs()[0]
            np.testing.assert_allclose(pr["dsig_mean"][i, l], ds.mean(-1).cpu().numpy(), rtol=1e-4, atol=1e-6)
            np.testing.assert_allclose(pr["lognorm1"][i, l], torch.log(rb[i]["r1"][l] / ra[i]["r1"][l])[0, :, 0].cpu().numpy(), rtol=1e-4, atol=1e-6)
            np.testing.assert_allclose(pr["lognorm2"][i, l], torch.log(rb[i]["r2"][l] / ra[i]["r2"][l])[0, :, 0].cpu().numpy(), rtol=1e-4, atol=1e-6)
            tv = (0.5 * (ra[i]["p"][l] - rb[i]["p"][l]).abs().sum(-1)).mean(1)[0]
            np.testing.assert_allclose(pr["attn_tv"][i, l], tv.cpu().numpy(), rtol=1e-4, atol=1e-6)
            rr = (ra[i]["h"][l] - rb[i]["h"][l]).norm(dim=-1) / rb[i]["h"][l].norm(dim=-1)
            np.testing.assert_allclose(pr["resid_rel"][i, l], rr[0].cpu().numpy(), rtol=1e-4, atol=1e-6)
    assert pr["dsig_mean"][:, :, 2:].max() > 0 and pr["attn_tv"][:, 1:, 3:].max() > 0
    same = gate_probe(m, A, A, 2)
    for key in ("dsig_mean", "lognorm1", "lognorm2", "attn_tv", "resid_rel"):
        assert np.abs(same[key]).max() == 0, key
    orig = relp_moe_p8.gate_probe
    try:
        relp_dense_verify.install()
        assert relp_moe_p8.gate_probe is gate_probe
        assert np.array_equal(relp_moe_p8.gate_probe(mm, A, Bb, 2)["jaccard"], ref_moe["jaccard"])
    finally:
        import importlib
        from moetrace import relp_moe_stream
        relp_moe_p8.gate_probe = orig
        relp_moe_p8.RuleRelP = DenseRuleRelP.__mro__[2]
        relp_moe_stream.StreamRelP = DenseStreamRelP.__mro__[1]
        importlib.reload(sys.modules["relp_sva_moe_run"])


def test_construction_guards_and_dispatch(tmp_path):
    """load_engine dispatch (dense -> dense classes, MoE -> the original classes), the sliding-window guard, identity
    fields, and the runner adapter leaves MoE engines untouched."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_relp_moe_stream import tiny as tiny_moe
    from moetrace.relp_moe_p8 import RuleRelP
    from moetrace.relp_moe_stream import StreamRelP
    d = tiny("mistral", tmp_path)
    m = load_engine(d, DEV, torch.float32)
    assert type(m) is DenseRuleRelP and type(load_engine(d, DEV, torch.float32, rules=False)) is DenseStreamRelP
    assert (m.family, m.dense_family, m.sliding_window) == ("mixtral", "mistral", 16)
    with pytest.raises(ValueError):
        forward_pass(m, [Group("long", make_ids(1, 17), [3], [4])])
    q = load_engine(tiny("qwen3", tmp_path), DEV, torch.float32)
    assert (q.family, q.dense_family) == ("qwen3_moe", "qwen3") and torch.equal(q.W_U, q.embed)
    dm = tiny_moe("mixtral", tmp_path)
    mm = load_engine(dm, DEV, torch.float32)
    assert type(mm) is RuleRelP and type(load_engine(dm, DEV, torch.float32, rules=False)) is StreamRelP
    assert identity_extra(mm) == {} and identity_extra(m)["dense_engine_sha256"] == identity_extra(q)["dense_engine_sha256"]


@pytest.mark.parametrize("family", FAMS)
def test_cli_verify_score_evaluate_through_adapter(family, tmp_path):
    """scripts/relp_dense_verify.py runs relp_sva_moe_run.py verify (gate passes), score (zero and mean_q_routed),
    evaluate (three units) and evaluate-multi on a dense checkpoint; a stale identity is rejected."""
    from moetrace import relp_sva as S
    d = tiny(family, tmp_path)
    root = tmp_path / "manifest"
    task = root / "simple"
    task.mkdir(parents=True)
    rows = []
    gen = torch.Generator().manual_seed(9)
    for i in range(6):
        a = torch.randint(2, 48, (5,), generator=gen).tolist()
        b = list(a)
        b[1] = (a[1] + 7) % 46 + 2
        rows.append({"row_id": f"tiny:{i}", "group_id": f"g{i % 3}", "input_ids": a, "reference_ids": b,
                     "target_id": 6 + i, "foil_id": 20 + i, "special_tokens_mask": [1, 0, 0, 0, 0]})
    hashes = {}
    for split in ("calibration", "discovery", "validation", "test"):
        path = task / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        hashes[split] = S.sha(path)
    S.write_json(root / "manifest.json", {"model": {"revision": "synthetic"}, "source_revision": "synthetic",
                                          "tokenizer_sha256": {"config.json": S.sha(d / "config.json")},
                                          "tasks": {"simple": {"files_sha256": hashes}}})
    common = ["--model-dir", str(d), "--manifest-dir", str(root), "--task", "simple", "--dtype", "bfloat16"]

    def run(command, extra, ok=True, adapter=True):
        adapter_script = "scripts/relp_p10_llama_engine.py" if family == "llama" else "scripts/relp_dense_verify.py"
        script = ROOT / (adapter_script if adapter else "scripts/relp_sva_moe_run.py")
        r = subprocess.run([sys.executable, str(script), command] + common + extra, capture_output=True, text=True)
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
        return r
    run("verify", ["--output-dir", str(tmp_path / "plain_runner")], ok=False, adapter=False)   # the runner alone refuses
    ver = tmp_path / "verify"
    run("verify", ["--output-dir", str(ver), "--verify-cases", "2"])
    rep = json.loads((ver / "verification.json").read_text())
    assert rep["passed"] and len(rep["checks"]) > 50 and "dense_engine_sha256" in rep["identity"]
    assert ("llama_engine_sha256" in rep["identity"]) == (family == "llama")
    assert all(c.get("max_abs") in (None, 0.0) for c in rep["checks"] if "/HF/" in c["name"])   # bit-exact vs native
    for baseline in ("zero", "mean_q_routed"):
        score = tmp_path / f"score_{baseline}"
        run("score", ["--output-dir", str(score), "--verification", str(ver / "verification.json"), "--baseline", baseline,
                      "--neuron-budgets", "1", "3", "--expert-budgets", "1", "2", "--random-seeds", "101", "--score-chunk", "4"])
        agg = torch.load(score / "aggregate.pt", weights_only=True)
        assert agg["mean"].shape[:3] == (3, 5, 1) and not agg["support"][:, 0].any()
    for unit in ("neuron", "expert_position", "expert_all_positions"):
        dest = tmp_path / ("evaluate_" + unit)
        run("evaluate", ["--output-dir", str(dest), "--verification", str(ver / "verification.json"),
                         "--score-dir", str(tmp_path / "score_zero"), "--unit", unit, "--eval-chunk", "7"])
        recs = [json.loads(x) for x in (dest / "interventions.jsonl").read_text().splitlines()]
        assert len(recs) == len(rows) * 2 * 2 * 4 and all(r["topk_changed_layer_positions"] == 0 for r in recs)
    multi = tmp_path / "multi"
    run("evaluate-multi", ["--output-dir", str(multi), "--verification", str(ver / "verification.json"),
                           "--score-dirs", str(tmp_path / "score_zero"), str(tmp_path / "score_mean_q_routed"),
                           "--units", "neuron", "expert_position", "--eval-chunk", "13"])
    assert json.loads((multi / "run_meta.json").read_text())["status"] == "complete"
    data = json.loads((ver / "verification.json").read_text())
    data["identity"]["dense_engine_sha256"] = "stale"
    S.write_json(ver / "bad.json", data)
    run("score", ["--output-dir", str(tmp_path / "rejected"), "--verification", str(ver / "bad.json")], ok=False)
    assert not (tmp_path / "rejected").exists()


# ---- Phase 10 (p10-llama): Llama-specific checks -----------------------------------------------------------------------
def test_llama_rope_scaling_is_transformers_llama3(tmp_path):
    """The engine's rotary tables = transformers' LlamaRotaryEmbedding with rope_type llama3 (all three frequency regimes
    present in the tiny config), differ from unscaled RoPE, and the bf16 streamed forward equals the HF model only with them
    (a copy of the checkpoint without rope scaling gives different margins)."""
    from transformers import AutoConfig
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    d = tiny("llama", tmp_path)
    m = LL.LlamaStreamRelP(str(d), DEV, torch.bfloat16)
    cfg = AutoConfig.from_pretrained(d)
    ref = LlamaRotaryEmbedding(config=cfg).to(DEV)
    assert ref.rope_type == "llama3" and m.rotary.rope_type == "llama3" and torch.equal(m.rotary.inv_freq, ref.inv_freq)
    D_ = m.D
    plain = 1.0 / (10000.0 ** (torch.arange(0, D_, 2, dtype=torch.float32, device=DEV) / D_))
    ratio = (m.rotary.inv_freq / plain).cpu()
    assert (ratio[1:] - 1 / 8).abs().max() < 1e-6                          # low frequencies divided by the factor
    assert 1 / 8 < float(ratio[0]) < 1.0                                   # wavelength 6.3 in (4, 16): smoothed
    x = torch.zeros(1, 6, m.H, dtype=torch.bfloat16, device=DEV)
    c1, s1 = m.rope(6, x)
    c2, s2 = ref(x, position_ids=torch.arange(6, device=DEV)[None])
    assert torch.equal(c1, c2) and torch.equal(s1, s2)
    # the scaling matters for the forward: the same weights without rope scaling give different margins
    ids = make_ids(3, 6)
    g = Group("s", ids, [3] * 3, [9] * 3)
    forward_pass(m, [g])
    import shutil
    d2 = tmp_path / "llama_norope"
    shutil.copytree(d, d2)
    cj = json.loads((d2 / "config.json").read_text())
    cj.pop("rope_parameters", None)
    cj.pop("rope_scaling", None)
    cj["rope_theta"] = 10000.0
    (d2 / "config.json").write_text(json.dumps(cj))
    m2 = LL.LlamaStreamRelP(str(d2), DEV, torch.bfloat16)
    g2 = Group("s", ids, [3] * 3, [9] * 3)
    forward_pass(m2, [g2])
    assert (g.delta - g2.delta).abs().max() > 1e-2


def test_llama_construction_guards_dispatch_identity(tmp_path):
    """load_engine dispatch (Llama -> Llama classes, others -> relp_dense_stream.load_engine), attributes, guards (other
    rope types, pretraining_tp, biases), identity: dense_engine_sha256 = the unchanged dense module's, plus
    llama_engine_sha256; the runner adapter's factories dispatch Llama and leave Mistral / MoE untouched."""
    import shutil
    from moetrace.relp_dense_stream import identity_extra as dense_identity
    from moetrace.relp_moe_p8 import RuleRelP
    from moetrace.relp_moe_stream import StreamRelP
    d = tiny("llama", tmp_path)
    m = LL.load_engine(d, DEV, torch.float32)
    assert type(m) is LL.LlamaRuleRelP and type(LL.load_engine(d, DEV, torch.float32, rules=False)) is LL.LlamaStreamRelP
    assert isinstance(m, DenseRuleRelP) and m.dense and not m.moe
    assert (m.family, m.dense_family, m.sliding_window, m.E, m.k, m.cast_route) == ("mixtral", "llama", None, 1, 1, False)
    assert m.spec.family == "mistral" and m.D == 8 and torch.equal(m.W_U.cpu(), hf_model(d, torch.float32).lm_head.weight.cpu())
    dm = tiny("mistral", tmp_path)
    assert type(LL.load_engine(dm, DEV, torch.float32)) is DenseRuleRelP
    ide = LL.identity_extra(m)
    assert ide["dense_engine_sha256"] == dense_identity(DenseRuleRelP(str(dm), DEV, torch.float32))["dense_engine_sha256"]
    assert "llama_engine_sha256" in ide and "llama_engine_sha256" not in LL.identity_extra(DenseRuleRelP(str(dm), DEV, torch.float32))
    for change in ({"rope_parameters": dict(LLAMA3_ROPE, rope_type="yarn", rope_theta=10000.0)}, {"pretraining_tp": 2},
                   {"attention_bias": True}, {"mlp_bias": True}, {"hidden_act": "gelu"}):
        d2 = tmp_path / f"bad_{len(list(tmp_path.iterdir()))}"
        shutil.copytree(d, d2)
        cj = json.loads((d2 / "config.json").read_text())
        cj.update(change)
        (d2 / "config.json").write_text(json.dumps(cj))
        with pytest.raises(ValueError):
            LL.LlamaStreamRelP(str(d2), DEV, torch.float32)
    from moetrace import relp_moe_p8, relp_moe_stream
    sys.path.insert(0, str(ROOT / "tests"))
    from test_relp_moe_stream import tiny as tiny_moe
    orig = (relp_moe_p8.gate_probe, relp_moe_p8.RuleRelP, relp_moe_stream.StreamRelP)
    try:
        LL.install()
        assert type(relp_moe_p8.RuleRelP(str(d), DEV, torch.float32)) is LL.LlamaRuleRelP
        assert type(relp_moe_stream.StreamRelP(str(d), DEV, torch.float32)) is LL.LlamaStreamRelP
        assert type(relp_moe_p8.RuleRelP(str(dm), DEV, torch.float32)) is DenseRuleRelP
        assert type(relp_moe_stream.StreamRelP(str(tiny_moe("mixtral", tmp_path)), DEV, torch.float32)) is StreamRelP
    finally:
        import importlib
        relp_moe_p8.gate_probe, relp_moe_p8.RuleRelP, relp_moe_stream.StreamRelP = orig
        assert relp_moe_p8.RuleRelP is RuleRelP
        importlib.reload(sys.modules["relp_sva_moe_run"])
