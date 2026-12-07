"""GPU tests of moetrace/relp_moe_llamamoe.py (Phase 10, p10-llamamoe) on tiny random LLaMA-MoE v2 checkpoints of both released
variants ('top2': 6 routed experts, top-2; 'res': 5 routed experts, top-1 + the residual MLP), written in the checkpoints'
own format (Mixtral key names + mlp_residual, scale_factor 4.0, the repo's modeling_mixtral.py / configuration_mixtral.py copied
from the pinned snapshots). Run through the queue:
  bash scripts/gpu_queue.sh p10-llamamoe-tests -- .venv-relp/bin/python -m pytest tests/test_relp_moe_llamamoe.py -q

1. Forward: the streamed functional forward = the repo's own classes in-process (the native harness of `verify`) and = the
   full model under transformers 4.42.4 with trust_remote_code (.venv-llamamoe, scripts/relp_p10_llamamoe_hfref.py), bit for bit
   (bf16 and fp32, same batch); RoPE tables = the repo's; attention's division by sqrt(head_dim) = the engine's scaling; native
   transformers-5.22.2 Mixtral (no remote code) drops the residual MLP / ignores the scale, i.e. is another model.
2. RelP: relp_backward (paired / unpaired) = an independent all-expert whole-graph autograd reference (scale, residual MLP as
   an always-routed expert with the half rule); rule 'relp' of RuleRelP = the engine; multi_backward = relp_backward_endpoint;
   router variants keep forward values; 'grad_rw' = 'grad' in the top-1 model (renormalised top-1 weight is constant);
   finite differences of frozen models = the plain-gradient / no-half rules.
3. Patching: q overrides = the dense reference; complete-position q patch = output patch = native output patch; patch_p8 =
   patch_pass / diagnose_pass; neuron units = engine overrides; lockstep; evaluate_roles = protocol evaluate; evaluate_mix (all
   five semantics) = a hand-built reference in which the residual MLP is outside the routing weights.
4. CLI: scripts/relp_p10_llamamoe_engine.py runs relp_sva_moe_run verify (bit-exact checks) / score / evaluate-multi and the
   Phase-8 probe; the identity is bound to this engine; the plain runner would build a different (Mixtral) model.
"""
import json
import math
import os
import shutil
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
from moetrace import relp_moe_llamamoe as LM  # noqa: E402  (binds the original engine classes first)
from moetrace.relp_moe_p8 import (FREEZE, RULES, endpoint_triples, evaluate_roles, lockstep, multi_backward,  # noqa: E402
                                  patch_p8, path_forward, path_triples)
from moetrace import relp_moe_p8 as P8  # noqa: E402
from moetrace.relp_moe_patch import (diagnose_pass, enumerate_units, patch_pass, relp_backward_endpoint,  # noqa: E402
                                     routes_pass)
from moetrace.relp_moe_stream import Group, Override, StreamRelP, forward_pass, relp_backward  # noqa: E402

LM.install_p8_dispatch()
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (layer streamer uses pinned memory)")
DEV = "cuda"
HUB = Path("/opt/dlami/nvme/hf/hub")
SNAP = {"top2": HUB / "models--llama-moe--LLaMA-MoE-v2-3_8B-2_8-sft/snapshots/4f1c13a24d3fdd3f074c965194c5b67870fcbcab",
        "res": HUB / "models--llama-moe--LLaMA-MoE-v2-3_8B-residual-sft/snapshots/a7c9b55c155a64d21a810cfe26ddeee74998b202"}
VARS = ("top2", "res")
REF_PY = ROOT / ".venv-llamamoe/bin/python"
ALL = list(RULES)


def tiny(variant, tmp_path, seed=7):
    """Tiny random checkpoint in the released format (bf16 safetensors, the repo's config fields and code files)."""
    from safetensors.torch import save_file
    src = SNAP[variant]
    cj = json.loads((src / "config.json").read_text())
    H, I, L, nH, nKV, V = 32, 12, 3, 4, 2, 48
    D = H // nH
    cj.update(vocab_size=V, hidden_size=H, num_hidden_layers=L, num_attention_heads=nH, num_key_value_heads=nKV,
              intermediate_size=I, max_position_embeddings=64, rms_norm_eps=1e-6, bos_token_id=1, eos_token_id=2)
    if variant == "top2":
        cj.update(num_local_experts=6, num_experts_per_tok=2)
    else:
        cj.update(num_local_experts=5, num_experts_per_tok=1, intermediate_size_residual=I)
    Er = cj["num_local_experts"]
    g = torch.Generator().manual_seed(seed)
    mat = lambda *s: torch.randn(*s, generator=g) * 0.3          # noqa: E731
    vec = lambda n: 1 + 0.3 * torch.randn(n, generator=g)        # noqa: E731
    t = {"model.embed_tokens.weight": mat(V, H), "model.norm.weight": vec(H), "lm_head.weight": mat(V, H)}
    for l in range(L):
        p = f"model.layers.{l}."
        t.update({p + "input_layernorm.weight": vec(H), p + "post_attention_layernorm.weight": vec(H),
                  p + "self_attn.q_proj.weight": mat(nH * D, H), p + "self_attn.k_proj.weight": mat(nKV * D, H),
                  p + "self_attn.v_proj.weight": mat(nKV * D, H), p + "self_attn.o_proj.weight": mat(H, nH * D),
                  p + "block_sparse_moe.gate.weight": mat(Er, H)})
        for e in range(Er):
            q = p + f"block_sparse_moe.experts.{e}."
            t.update({q + "w1.weight": mat(I, H), q + "w2.weight": mat(H, I), q + "w3.weight": mat(I, H)})
        if variant == "res":
            t.update({p + "mlp_residual.w1.weight": mat(I, H), p + "mlp_residual.w2.weight": mat(H, I),
                      p + "mlp_residual.w3.weight": mat(I, H)})
    d = tmp_path / variant
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in t.items()}, str(d / "model.safetensors"), metadata={"format": "pt"})
    (d / "config.json").write_text(json.dumps(cj, indent=1))
    for f in ("modeling_mixtral.py", "configuration_mixtral.py"):
        shutil.copy(src / f, d / f)
    return d


def make_ids(B, T, seed=3):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(2, 48, (B, T), generator=gen)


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


# ---- independent reference: all experts, whole graph, weights read from the safetensors file ---------------------------
class LMRef:
    """FModel-style all-expert model: q_e = w_e * act_e for every engine expert (routed: scale x renormalised top-k
    probability; residual MLP: weight 1), o = sum_e W_down,e q_e; RelP rules as detach switches (fp32)."""

    def __init__(self, d, dtype=torch.float32):
        from safetensors.torch import load_file
        cj = json.loads((Path(d) / "config.json").read_text())
        self.t = {k: v.to(DEV, dtype) for k, v in load_file(str(Path(d) / "model.safetensors")).items()}
        self.L, self.H, self.nH, self.nKV = cj["num_hidden_layers"], cj["hidden_size"], cj["num_attention_heads"], cj["num_key_value_heads"]
        self.D = self.H // self.nH
        self.Er, self.kr = cj["num_local_experts"], cj["num_experts_per_tok"]
        self.sh = 1 if cj.get("intermediate_size_residual") else 0
        self.E = self.Er + self.sh
        self.scale = float(cj["scale_factor"])
        self.eps = cj["rms_norm_eps"]
        cos, sin = LM.rope_tables(self.D, cj["max_position_embeddings"], float(cj["rope_theta"]), dtype)
        self.cos, self.sin = cos.to(DEV), sin.to(DEV)
        self.dtype = dtype

    def rms(self, x, w, relp):
        r = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        if relp:
            r = r.detach()
        return w * (x.float() * r).to(x.dtype)

    @staticmethod
    def act(g, u, relp):
        if relp:
            sg = torch.sigmoid(g).detach()
            s = g * sg
            s = s + (F.silu(g) - s).detach()
            return 0.5 * (s * u.detach() + s.detach() * u)
        return F.silu(g) * u

    def expert_w(self, l, e):
        p = f"model.layers.{l}." + (f"block_sparse_moe.experts.{e}." if e < self.Er else "mlp_residual.")
        return self.t[p + "w1.weight"], self.t[p + "w3.weight"], self.t[p + "w2.weight"]

    def forward(self, ids, target, foil, relp=False, grad=False, interv=None):
        """interv: {layer: (S [B, T, E, I] bool, V [B, T, E, I], routed_only bool)}"""
        t = self.t
        B, T = ids.shape
        h = t["model.embed_tokens.weight"][ids]
        if grad:
            h = h.detach().requires_grad_(True)
        cos, sin = self.cos[:T][None, None], self.sin[:T][None, None]
        causal = torch.full((T, T), float("-inf"), device=DEV).triu(1)
        qs = []
        for l in range(self.L):
            p = f"model.layers.{l}."
            x = self.rms(h, t[p + "input_layernorm.weight"], relp)
            q = F.linear(x, t[p + "self_attn.q_proj.weight"]).view(B, T, self.nH, self.D).transpose(1, 2)
            k = F.linear(x, t[p + "self_attn.k_proj.weight"]).view(B, T, self.nKV, self.D).transpose(1, 2)
            v = F.linear(x, t[p + "self_attn.v_proj.weight"]).view(B, T, self.nKV, self.D).transpose(1, 2)
            rot = lambda z: torch.cat((-z[..., self.D // 2:], z[..., : self.D // 2]), -1)   # noqa: E731
            q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
            rep = self.nH // self.nKV
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            pa = torch.softmax(torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.D) + causal, -1, dtype=torch.float32).to(q.dtype)
            if relp:
                pa = pa.detach()
            h = h + F.linear(torch.matmul(pa, v).transpose(1, 2).reshape(B, T, -1), t[p + "self_attn.o_proj.weight"])
            x2 = self.rms(h, t[p + "post_attention_layernorm.weight"], relp).reshape(B * T, self.H)
            pr = torch.softmax(F.linear(x2, t[p + "block_sparse_moe.gate.weight"]).float(), -1)
            tv, ti = torch.topk(pr, self.kr, -1)
            tv = tv / tv.sum(-1, keepdim=True) * self.scale
            w = torch.zeros(B * T, self.E, dtype=torch.float32, device=DEV).scatter(1, ti, tv)
            if self.sh:
                w[:, self.Er] = 1.0
            w = w.detach()
            qn = []
            for e in range(self.E):
                w1, w3, _ = self.expert_w(l, e)
                qn.append(w[:, e, None] * self.act(F.linear(x2, w1), F.linear(x2, w3), relp))
            qn = torch.stack(qn, 1).to(h.dtype).view(B, T, self.E, -1)
            if interv and l in interv:
                S, V, routed = interv[l]
                if routed:
                    S = S & (w.view(B, T, self.E, 1) > 0)
                qn = torch.where(S, V.to(qn.dtype), qn)
            qs.append(qn)
            Wd = torch.stack([self.expert_w(l, e)[2] for e in range(self.E)])          # [E, H, I]
            h = h + torch.einsum("btei,ehi->bth", qn, Wd)
        hN = self.rms(h, t["model.norm.weight"], relp)[:, -1]
        W = t["lm_head.weight"]
        u = W[torch.tensor(target, device=DEV)].float() - W[torch.tensor(foil, device=DEV)].float()
        return (hN.float() * u).sum(-1), qs


def hf442(d, batches, dtype, tmp_path, dense_q=False):
    """The full model under transformers 4.42.4 (.venv-llamamoe), out of process."""
    if not REF_PY.exists():
        pytest.skip(".venv-llamamoe missing")
    inp, out = tmp_path / "hfref_in.pt", tmp_path / "hfref_out.pt"
    torch.save({"batches": batches, "dense_q": dense_q}, inp)
    env = dict(os.environ, HF_HOME=str(tmp_path / "hf_home"), HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error")
    r = subprocess.run([str(REF_PY), "-I", str(ROOT / "scripts/relp_p10_llamamoe_hfref.py"), "--model-dir", str(d), "--inputs", str(inp),
                        "--out", str(out), "--dtype", dtype], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    return torch.load(out, weights_only=False)


# ======================================================================================================================
# 1. forward
# ======================================================================================================================
@pytest.mark.parametrize("variant", VARS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_forward_equals_custom_code(variant, dtype, tmp_path):
    """Engine (functional) = the repo's classes in-process (native harness) = the full model under transformers 4.42.4."""
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, dtype)
    assert (m.E, m.k) == ((6, 2) if variant == "top2" else (6, 2)) and m.n_shared == (variant == "res") and m.scale == 4.0
    ids = make_ids(5, 6)
    tg, fo = [3] * 5, [9] * 5
    gf = Group("f", ids, tg, fo, record_out=True, record_route=True, record_dense_q=True)
    gn = Group("n", ids, tg, fo, native=True, record_out=True, record_route=True, record_dense_q=True)
    singles = [Group(f"s{i}", ids[i:i + 1], tg[:1], fo[:1], record_out=True, record_route=True) for i in range(2)]
    forward_pass(m, [gf, gn] + singles)
    assert torch.equal(gf.delta, gn.delta), (gf.delta - gn.delta).abs().max()
    assert torch.equal(gf.residual_final, gn.residual_final)
    for l in range(m.L):
        assert torch.equal(gf.outs[l], gn.outs[l]), l
        assert torch.equal(gf.routes[l][0], gn.routes[l][0]) and torch.equal(gf.routes[l][1], gn.routes[l][1]), l
        assert torch.equal(gf.dense_q[l], gn.dense_q[l]), l
    # the full model under transformers 4.42.4 (trust_remote_code), same batch compositions
    sname = "bfloat16" if dtype == torch.bfloat16 else "float32"
    ref = hf442(d, [{"ids": ids, "target": tg, "foil": fo}, {"ids": ids[:1], "target": tg[:1], "foil": fo[:1]},
                    {"ids": ids[1:2], "target": tg[:1], "foil": fo[:1]}], sname, tmp_path, dense_q=True)
    assert ref["meta"]["transformers"] == "4.42.4" and ref["meta"]["attn_implementation"] == "eager"
    assert ref["meta"]["attn_class"] == "MixtralAttention" and ref["meta"]["moe_class"] == "MixtralSparseMoeBlock"
    assert not any(ref["meta"]["loading_info"].values()), ref["meta"]["loading_info"]     # every weight loaded, none left over
    assert ref["meta"]["rotary_cos_dtype"] == str(dtype)
    for g, rb in zip([gf] + singles, ref["batches"]):
        assert torch.equal(g.delta.cpu(), rb["F"]), (g.name, (g.delta.cpu() - rb["F"]).abs().max())
        assert torch.equal(g.residual_final.cpu(), rb["final_residual"]), g.name
        for l in range(m.L):
            assert torch.equal(g.outs[l].cpu(), rb["outs"][l]), (g.name, l)
            B, T = g.ids.shape
            assert torch.equal(g.routes[l][0].reshape(B * T, -1), rb["topi"][l]), (g.name, l)
            assert torch.equal(g.routes[l][1].reshape(B * T, -1), rb["topw"][l]), (g.name, l)
    rb = ref["batches"][0]
    for l in range(m.L):
        assert torch.equal(gf.dense_q[l], rb["q"][l]), l
    # the model's own logits agree with the engine's metric (same final norm and head, fp32 readout of two rows)
    lg = rb["logits_last"].float()
    np.testing.assert_allclose((lg[:, 3] - lg[:, 9]).numpy(), gf.delta.cpu().numpy(), rtol=2e-2, atol=0.3 if dtype == torch.bfloat16 else 1e-4)


@pytest.mark.parametrize("variant", VARS)
def test_routing_scale_and_shared_slot(variant, tmp_path):
    """Routing record = scale x renormalised top-k (top-1: exactly 4), residual MLP in the last slot with weight 1; the unit
    enumeration of the patch tools contains it; zeroing it changes the output."""
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.bfloat16)
    A, Bb = pair_batch(3, 5, 41)
    ta, tb = routes_pass(m, A, Bb)
    g = Group("r", A, [5] * 3, [9] * 3, record_route=True)
    forward_pass(m, [g])
    for l in range(m.L):
        ti, tw = g.routes[l]
        if variant == "res":
            assert (ti[..., -1] == m.n_routed).all() and (tw[..., -1] == 1).all() and (tw[..., 0] == 4).all()
            assert (ti[..., 0] < m.n_routed).all()
        else:
            assert (ti < m.n_routed).all() and torch.allclose(tw.float().sum(-1), torch.full(tw.shape[:2], 4.0), atol=0.05)
    units = enumerate_units(ta.numpy(), tb.numpy(), positions=[2, 4], layer_units=False)
    assert ((units[:, 5] == m.n_routed).any()) == (variant == "res")
    if variant == "res":
        S = torch.zeros(5, m.E, m.I, dtype=torch.bool, device=DEV)
        S[:, m.n_routed] = True
        gz = Group("z", A, [5] * 3, [9] * 3, override_fn=lambda l, w, st: Override(
            rows=torch.ones(3, dtype=torch.bool, device=DEV), S=S, value="zero") if l == 1 else None)
        g0 = Group("o", A, [5] * 3, [9] * 3)
        forward_pass(m, [gz, g0])
        assert (gz.delta - g0.delta).abs().max() > 1e-2


def test_attention_division_equals_scaling():
    """The repo divides attention scores by math.sqrt(head_dim); the engine multiplies by head_dim ** -0.5: on CUDA a division
    by a CPU scalar is a multiplication by its fp32 reciprocal, and the two scalars are the same fp32 number."""
    gen = torch.Generator(device=DEV).manual_seed(0)
    for D in (8, 16, 128):
        for dt in (torch.bfloat16, torch.float32):
            x = (torch.randn(64, 257, device=DEV, generator=gen) * 30).to(dt)
            assert torch.equal(x / math.sqrt(D), x * D ** -0.5), (D, dt)


@pytest.mark.parametrize("variant", VARS)
def test_rope_tables_are_the_repos(variant, tmp_path):
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.bfloat16)
    ns = m.native()["ns"]
    rot = m.native()["layer"].self_attn.rotary_emb
    c, s = rot(torch.zeros(1, device=DEV, dtype=torch.bfloat16), seq_len=7)
    c2, s2 = m.rope(7, torch.zeros(1, device=DEV, dtype=torch.bfloat16))
    assert torch.equal(c, c2[0]) and torch.equal(s, s2[0]) and c.dtype == torch.bfloat16
    assert ns["_mask_source"] == ("modeling_mixtral.py" if variant == "top2" else "transformers.modeling_attn_mask_utils")
    # transformers 5.22.2's rotary computes the same angles on the GPU; the cache is the repo's construction
    assert m.config_json["rope_scaling"] is None and m.config_json["rope_theta"] == 500000.0


@pytest.mark.parametrize("variant", VARS)
def test_native_mixtral_is_another_model(variant, tmp_path):
    """Loading the checkpoint with transformers 5.22.2's own MixtralForCausalLM (no remote code) ignores scale_factor and drops
    mlp_residual: different margins (the research note's pitfall)."""
    from transformers import MixtralForCausalLM
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.float32)
    ids = make_ids(3, 6)
    g = Group("f", ids, [3] * 3, [9] * 3)
    forward_pass(m, [g])
    nat, info = MixtralForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager",
                                                   experts_implementation="eager", output_loading_info=True)
    nat = nat.to(DEV).eval()
    assert any("mlp_residual" in k for k in info["unexpected_keys"]) == (variant == "res")
    with torch.no_grad():
        h = nat.model(ids.to(DEV), use_cache=False).last_hidden_state[:, -1]
    W = nat.lm_head.weight
    dn = (h.float() * (W[3] - W[9]).float()).sum(-1)
    assert (dn - g.delta).abs().max() > 1e-2


# ======================================================================================================================
# 2. RelP
# ======================================================================================================================
@pytest.mark.parametrize("variant", VARS)
@pytest.mark.parametrize("mode", ["paired", "unpaired"])
def test_relp_scores_equal_all_expert_reference(variant, mode, tmp_path):
    d = tiny(variant, tmp_path)
    R = LMRef(d)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.float32)
    n, T = 4, 6
    A, Bb = make_ids(n, T, 11), make_ids(n, T, 11).clone()
    Bb[:, 2] = make_ids(n, 1, 12)[:, 0]
    tg, fo = [5, 6, 7, 8], [9, 10, 11, 12]
    pool = torch.ones(n, T, dtype=torch.bool)
    pool[:, 0] = False
    ids = torch.cat([A, Bb]) if mode == "paired" else A
    g = Group("s", ids, tg * (2 if mode == "paired" else 1), fo * (2 if mode == "paired" else 1), record_h_in=True)
    forward_pass(m, [g])
    with torch.no_grad():
        d_ref, _ = R.forward(ids.to(DEV), g.target, g.foil)
    torch.testing.assert_close(g.delta, d_ref, rtol=1e-4, atol=1e-4)
    total, support, _ = relp_backward(m, g, n, pool, mode)
    exp_total, exp_sup = torch.zeros_like(total), torch.zeros_like(support)
    for i in range(n):
        with torch.no_grad():
            _, qb = R.forward(Bb[i:i + 1].to(DEV), tg[i:i + 1], fo[i:i + 1])
        with torch.enable_grad():
            da, qa = R.forward(A[i:i + 1].to(DEV), tg[i:i + 1], fo[i:i + 1], relp=True, grad=True)
            beta = torch.autograd.grad(da.sum(), qa)
        for l in range(R.L):
            ref = qb[l][0] if mode == "paired" else torch.zeros_like(qa[l][0])
            sc = (qa[l][0].detach().float() - ref.float()) * beta[l][0].float()
            pm = pool[i].to(DEV)[:, None, None]
            exp_total[l] += torch.where(pm, sc, 0).double()
            exp_sup[l] |= ((qa[l][0] != 0) | (ref != 0)) & pm
    assert torch.equal(support, exp_sup)
    torch.testing.assert_close(total, exp_total, rtol=2e-4, atol=1e-5)
    if variant == "res":   # the residual MLP is scored at every scored position (always routed)
        assert support[:, 1:, m.n_routed].any(-1).all() and total[:, :, m.n_routed].abs().sum() > 0


@pytest.mark.parametrize("variant", VARS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_relp_variant_is_the_engine(variant, dtype, tmp_path):
    d = tiny(variant, tmp_path)
    m0, m = LM.LlamaMoeStreamRelP(str(d), DEV, dtype), LM.LlamaMoeRuleRelP(str(d), DEV, dtype)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 51)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    pool[:, 0] = False
    g0, g = scored(m0, A, Bb, tg, fo), scored(m, A, Bb, tg, fo)
    assert torch.equal(g0.delta, g.delta)
    tau = torch.ones(m.L)
    for ep in ("A", "B"):
        t0, s0, r0 = relp_backward_endpoint(m0, g0, n, pool, ep, per_row=True)
        one = multi_backward(m, g, endpoint_triples(n, ep), pool, ["relp"], neuron_agg=("relp",))
        many = multi_backward(m, g, endpoint_triples(n, ep), pool, ALL, neuron_agg=("relp", "relp_rw"), tau=tau)
        for res in (one, many):
            assert torch.equal(res["relp"]["total"], t0.cpu())
            assert torch.equal(res["support"], s0.cpu())
            assert torch.equal(res["relp"]["pair_expert"], r0)
        for v in ALL:
            assert torch.isfinite(many[v]["pair_expert"]).all(), v
    if dtype == torch.float32:
        assert not torch.equal(many["relp"]["pair_expert"], many["grad"]["pair_expert"])
        assert not torch.equal(many["relp"]["pair_expert"], many["relp_soft1"]["pair_expert"])
        if variant == "top2":
            assert not torch.equal(many["relp"]["pair_expert"], many["relp_rw"]["pair_expert"])
        else:   # renormalised top-1 weight = scale, constant: no gradient through the routing weights
            for a_, b_ in (("relp", "relp_rw"), ("grad", "grad_rw")):   # x / x: zero up to the autograd rounding of div
                torch.testing.assert_close(many[a_]["pair_expert"], many[b_]["pair_expert"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("variant", VARS)
def test_router_variants_keep_forward_values(variant, tmp_path):
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeRuleRelP(str(d), DEV, torch.bfloat16)
    A, Bb = pair_batch(3, 5, 52)
    g = scored(m, A, Bb, [5, 6, 7], [9, 10, 11])
    cos, sin = m.rope(5, g.h)
    mask = m.causal_mask(6, 5, g.h.dtype)
    for l, w in m.stream():
        outs = {}
        for v in ("relp", "relp_rw", "relp_rw3", "relp_soft1", "relp_nonorm", "relp_noattn"):
            m.set_rule(v, 1.0)
            with torch.enable_grad():
                hin = g.h_in[l].detach().requires_grad_(True)
                outs[v], _ = m.layer(hin, w, cos, sin, mask, relp=True)
        for v in outs:
            assert torch.equal(outs[v], outs["relp"]), (l, v)
    m.set_rule("relp")


@pytest.mark.parametrize("variant", VARS)
def test_rules_are_derivatives_of_the_frozen_models(variant, tmp_path):
    """Finite differences of a scaled whole-output patch against the endpoint-B scores: 'grad' = model with later routing
    frozen (R); 'relp_nohalf' = model with everything RelP holds fixed frozen (RANG); 'grad_rw' = natural model."""
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeRuleRelP(str(d), DEV, torch.float32)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 81)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    g = scored(m, A, Bb, tg, fo)
    res = multi_backward(m, g, endpoint_triples(n, "B"), pool, ["relp", "grad", "grad_rw", "relp_nohalf"])
    units = np.array([(i, 0, 0, l, t, -1, 0, 0, -1) for i in range(n) for l in range(m.L) for t in (2, 3, 4)], dtype=np.int64)
    eps = 0.005          # (0.02 in the Phase-8 tests; the x4 expert scale makes these random tiny models more curved)
    var = ("R", "natural", "RANG")
    up = patch_p8(m, A, Bb, tg, fo, units, variants=var, scale=eps)
    dn = patch_p8(m, A, Bb, tg, fo, units, variants=var, scale=-eps)
    fd = (up["margin"] - dn["margin"]) / (2 * eps)
    i, l, t = units[:, 0], units[:, 3], units[:, 4]
    for vi, rule, frac in ((0, "grad", 1.0), (1, "grad_rw", 0.85), (2, "relp_nohalf", 1.0)):
        sc = res[rule]["pair_expert"][i, l, t].sum(-1).numpy()
        ok = np.abs(fd[:, vi] - sc) <= 3e-3 + 3e-2 * np.abs(sc)
        if rule == "grad_rw":
            ok |= (up["route_changes"] + dn["route_changes"]) > 0
        assert ok.mean() >= frac, (rule, ok.mean(), np.abs(fd[:, vi] - sc).max())
    sc = res["relp"]["pair_expert"][i, l, t].sum(-1).numpy()
    last = l == m.L - 1
    np.testing.assert_allclose(fd[last, 2], sc[last], rtol=3e-2, atol=3e-3)
    assert np.abs(fd[~last, 2] - sc[~last]).max() > 1e-2


@pytest.mark.parametrize("variant", VARS)
def test_path_and_probe(variant, tmp_path):
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeRuleRelP(str(d), DEV, torch.float32)
    n, T = 3, 5
    A, Bb = pair_batch(n, T, 91)
    tg, fo = [5, 6, 7], [9, 10, 11]
    pool = torch.ones(n, T, dtype=torch.bool)
    g = scored(m, A, Bb, tg, fo)
    ea = multi_backward(m, g, endpoint_triples(n, "A"), pool, ["relp"])["relp"]["pair_expert"]
    eb = multi_backward(m, g, endpoint_triples(n, "B"), pool, ["relp"])["relp"]["pair_expert"]
    gp = path_forward(m, A, Bb, tg, fo, 1)
    torch.testing.assert_close(gp.delta, torch.cat([g.delta[n:], g.delta[:n]]), rtol=1e-5, atol=1e-5)
    pe = multi_backward(m, gp, path_triples(n, 1), pool, ["relp"])["relp"]["pair_expert"]
    torch.testing.assert_close(pe, 0.5 * (ea + eb), rtol=1e-4, atol=1e-5)
    g4 = path_forward(m, A, Bb, tg, fo, 4)
    p4 = multi_backward(m, g4, path_triples(n, 4), pool, ["relp", "relp_rw"])
    assert torch.isfinite(p4["relp"]["pair_expert"]).all() and not torch.equal(p4["relp"]["pair_expert"], pe)
    pr = P8.gate_probe(m, A, Bb, 2)                                  # dispatched to the LLaMA-MoE probe
    assert pr["logits"].shape[-1] == m.n_routed and pr["topi"].shape[-1] == m.k
    ta, tb = routes_pass(m, A, Bb)
    assert (np.sort(pr["topi"][0], -1) == np.sort(ta.permute(1, 0, 2, 3).numpy(), -1)).all()
    assert (np.sort(pr["topi"][1], -1) == np.sort(tb.permute(1, 0, 2, 3).numpy(), -1)).all()
    assert (pr["jaccard"][:, :, :2] == 1).all() and (pr["tv_w"][:, :, :2] == 0).all() and (pr["resid_rel"][:, :, :2] == 0).all()
    assert pr["jaccard"].min() < 1 and pr["attn_tv"][:, :, 2:].max() > 0 and (pr["tau"] > 0).all()
    assert pr["tv_w"].max() <= 1.0 + 1e-6                              # probability units
    same = P8.gate_probe(m, A, A, 2)
    for key in ("tv_w", "dlogit_rms", "dsig_mean", "lognorm1", "lognorm2", "attn_tv", "resid_rel"):
        assert np.nanmax(np.abs(same[key])) == 0, key
    # relp_moe_p8_run's tau = tau_from_logits over the routed logits with k + soft_r = k_routed + r
    import relp_moe_p8_data as D8
    tau = D8.tau_from_logits(pr["logits"], np.arange(n), 2, m.k, m.soft_r)
    np.testing.assert_allclose(tau, pr["tau"], rtol=1e-2, atol=1e-2)


# ======================================================================================================================
# 3. patching
# ======================================================================================================================
@pytest.mark.parametrize("variant", VARS)
def test_overrides_equal_dense_reference(variant, tmp_path):
    d = tiny(variant, tmp_path)
    R = LMRef(d)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.float32)
    T = 6
    A = make_ids(1, T, 21)
    Bb = A.clone()
    Bb[0, 3] = 40
    tg, fo = [5], [9]
    gen = torch.Generator().manual_seed(5)
    S = {l: torch.rand(T, m.E, m.I, generator=gen) < 0.4 for l in range(m.L)}
    for l in range(m.L):
        S[l][-1, : m.E // 2] = True
        S[l][2, -1] = True                       # the residual MLP (res) / the last routed expert (top2), completely
    mean_q = {l: torch.randn(T, m.E, m.I, generator=gen) * 0.1 for l in range(m.L)}
    with torch.no_grad():
        _, qa_ref = R.forward(A.to(DEV), tg, fo)
        _, qb_ref = R.forward(Bb.to(DEV), tg, fo)
    for kind, (inp, src) in {"zero": (A, None), "mean": (A, None), "noise": (A, "B"), "denoise": (Bb, "A")}.items():
        interv = {}
        for l in range(m.L):
            Sl = S[l][None].to(DEV)
            if kind == "zero":
                interv[l] = (Sl, torch.zeros_like(qa_ref[l]), False)
            elif kind == "mean":
                interv[l] = (Sl, mean_q[l][None].to(DEV), True)
            else:
                interv[l] = (Sl, (qb_ref if src == "B" else qa_ref)[l], False)
        with torch.no_grad():
            d_ref, _ = R.forward(inp.to(DEV), tg, fo, interv=interv)
        base = Group("base", torch.cat([A, Bb]), tg * 2, fo * 2, pairs=True, keep=set())

        def ofn(l, w, st, kind=kind, src=src):
            Sl = S[l].to(DEV)
            if kind in ("zero", "mean"):
                return Override(rows=torch.tensor([True], device=DEV), S=Sl, value=kind,
                                mean_q=mean_q[l].to(DEV, m.dtype) if kind == "mean" else None)
            return Override(rows=torch.tensor([True], device=DEV), S=Sl, value="source", src=st["layer_out"]["base"],
                            src_rows=torch.tensor([1 if src == "B" else 0], device=DEV))
        gi = Group("iv", inp, tg, fo, override_fn=ofn)
        forward_pass(m, [base, gi])
        torch.testing.assert_close(gi.delta, d_ref, rtol=1e-4, atol=1e-4), kind


@pytest.mark.parametrize("variant", VARS)
def test_complete_position_q_patch_is_bitwise_output_patch(variant, tmp_path):
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.bfloat16)
    T = 6
    A = make_ids(1, T, 31)
    Bb = A.clone()
    Bb[0, 1] = 41
    tg, fo = [5], [9]
    for l_patch in range(m.L):
        Sfull = torch.zeros(T, m.E, m.I, dtype=torch.bool, device=DEV)
        Sfull[-1] = True
        bt = torch.zeros(1, T, dtype=torch.bool, device=DEV)
        bt[0, -1] = True
        ga = Group("A", A, tg, fo, pairs=True, keep=set(), record_out=True)
        gq = Group("q", Bb, tg, fo, override_fn=lambda l, w, st: Override(
            rows=torch.tensor([True], device=DEV), S=Sfull, value="source", src=st["layer_out"]["A"],
            src_rows=torch.tensor([0], device=DEV)) if l == l_patch else None)
        go = Group("o", Bb, tg, fo, out_patch_fn=lambda l, st: (bt, st["groups"]["A"].outs[l]) if l == l_patch else None)
        gn = Group("n", Bb, tg, fo, native=True, out_patch_fn=lambda l, st: (bt, st["groups"]["A"].outs[l]) if l == l_patch else None)
        forward_pass(m, [ga, gq, go, gn])
        assert torch.equal(gq.delta, go.delta), (l_patch, gq.delta, go.delta)
        assert torch.equal(gq.delta, gn.delta), (l_patch, gq.delta, gn.delta)


@pytest.mark.parametrize("variant", VARS)
def test_patch_p8_equals_phase7_patches(variant, tmp_path):
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.float32)
    n, T = 2, 5
    A, Bb = pair_batch(n, T, 61)
    tg, fo = [5, 6], [9, 10]
    ta, tb = routes_pass(m, A, Bb)
    units = enumerate_units(ta.numpy(), tb.numpy(), positions=[2, 3, 4])
    ref = patch_pass(m, A, Bb, tg, fo, units)
    dg = diagnose_pass(m, A, Bb, tg, fo, units, sub_rows=5)
    out = patch_p8(m, A, Bb, tg, fo, u9(units), variants=("natural", "R", "A", "RA", "Rset", "N", "RAN", "RANG"), sub_rows=7)
    np.testing.assert_allclose(out["margin"][:, 0], ref.margin, rtol=1e-5, atol=1e-5)
    assert (out["route_changes"] == ref.route_changes).all()
    np.testing.assert_allclose(out["margin_A"], ref.margin_A, rtol=1e-6, atol=1e-6)
    for i, v in ((1, "frozen_routing"), (2, "frozen_attention"), (3, "frozen_both")):
        np.testing.assert_allclose(out["margin"][:, i], dg[v], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out["direct"], dg["direct"], rtol=1e-5, atol=1e-5, equal_nan=True)
    same = ref.route_changes == 0
    assert same.any() and (~same).any()
    np.testing.assert_allclose(out["margin"][same, 4], out["margin"][same, 0], rtol=1e-5, atol=1e-5)
    assert np.abs(out["margin"][:, 7] - out["margin"][:, 0]).max() > 1e-3
    z = patch_p8(m, A, Bb, tg, fo, u9(units), variants=tuple(FREEZE), sub_rows=7, scale=0.0)
    base = np.where(units[:, 1] == 0, z["margin_B"][units[:, 0]], z["margin_A"][units[:, 0]])
    for i in range(len(FREEZE)):
        np.testing.assert_allclose(z["margin"][:, i], base, rtol=1e-5, atol=1e-5)
    # bf16: patch_p8's expert loop (dispatched _experts_gate) = the engine forward bit for bit
    mb = LM.LlamaMoeStreamRelP(str(d), DEV, torch.bfloat16)
    gb = scored(mb, A, Bb, tg, fo)
    zb = patch_p8(mb, A, Bb, tg, fo, u9(units)[:3], variants=("natural", "Rset"), sub_rows=7)
    assert np.array_equal(zb["margin_A"], gb.delta[:n].cpu().numpy()) and np.array_equal(zb["margin_B"], gb.delta[n:].cpu().numpy())


@pytest.mark.parametrize("variant", VARS)
def test_neuron_unit_equals_engine_override(variant, tmp_path):
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.float32)
    n, T = 2, 5
    A, Bb = pair_batch(n, T, 71)
    tg, fo = [5, 6], [9, 10]
    ta, tb = routes_pass(m, A, Bb)
    u8 = enumerate_units(ta.numpy(), tb.numpy(), positions=[2, 4], layer_units=False)
    units = np.concatenate([u9(u8, 0), u9(u8, 7)])
    units[:, 2] = 2
    res = patch_p8(m, A, Bb, tg, fo, units, sub_rows=9)
    base = Group("base", torch.cat([A, Bb]), tg * 2, fo * 2, pairs=True, keep=set())
    groups = [base]
    for j, (i, di, _, l, t, e, _, _, nj) in enumerate(units.tolist()):
        rsrc = i if di == 0 else n + i
        ids = (Bb if di == 0 else A)[i:i + 1]
        S = torch.zeros(T, m.E, m.I, dtype=torch.bool, device=DEV)
        S[t, e, nj] = True
        groups.append(Group(f"u{j}", ids, [tg[i]], [fo[i]], override_fn=lambda l_, w, st, l=l, S=S, rsrc=rsrc: Override(
            rows=torch.tensor([True], device=DEV), S=S, value="source", src=st["layer_out"]["base"],
            src_rows=torch.tensor([rsrc], device=DEV)) if l_ == l else None))
    forward_pass(m, groups)
    bf = np.array([float(g.delta[0]) for g in groups[1:]])
    np.testing.assert_allclose(res["margin"][:, 0], bf, rtol=1e-4, atol=1e-4)
    inp = np.where(units[:, 1] == 0, res["margin_B"][units[:, 0]], res["margin_A"][units[:, 0]])
    assert np.abs(res["margin"][:, 0] - inp).max() > 1e-4


@pytest.mark.parametrize("variant", VARS)
def test_lockstep_equals_separate_runs(variant, tmp_path):
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeRuleRelP(str(d), DEV, torch.bfloat16)
    buckets = []
    for bi, (n, T) in enumerate(((3, 5), (2, 7), (4, 4))):
        A, Bb = pair_batch(n, T, 100 + bi)
        buckets.append((A, Bb, [5 + i for i in range(n)], [20 + i for i in range(n)]))

    def job(mp, b, extra_pass):
        A, Bb, tg, fo = b
        n, T = A.shape
        pool = torch.ones(n, T, dtype=torch.bool)
        g = scored(mp, A, Bb, tg, fo)
        res = multi_backward(mp, g, endpoint_triples(n, "B"), pool, ["relp", "grad_rw", "relp_rw"])
        ta, tb = routes_pass(mp, A, Bb)
        units = u9(enumerate_units(ta.numpy(), tb.numpy(), positions=[2, T - 1]))
        out = [g.delta.cpu(), res["relp"]["pair_expert"], res["grad_rw"]["pair_expert"], res["relp_rw"]["pair_expert"],
               torch.from_numpy(patch_p8(mp, A, Bb, tg, fo, units, variants=("natural", "R"), sub_rows=7)["margin"])]
        if extra_pass:
            out.append(scored(mp, A, Bb, tg, fo).delta.cpu())
        return out

    alone = [job(m, b, i == 1) for i, b in enumerate(buckets)]
    together = lockstep(m, [lambda mp, b=b, i=i: job(mp, b, i == 1) for i, b in enumerate(buckets)])
    for a, t in zip(alone, together):
        assert len(a) == len(t)
        for x, y in zip(a, t):
            assert torch.equal(x, y)


@pytest.mark.parametrize("variant", VARS)
def test_evaluate_roles_equals_protocol_evaluate(variant, tmp_path):
    import relp_sva_moe_run as R
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.float32)
    n, T = 3, 6
    A, Bb = pair_batch(n, T, 111)
    tg, fo = [5, 6, 7], [9, 10, 11]
    rows = [{"row_id": f"r{i}", "group_id": f"g{i}", "input_ids": A[i].tolist(), "reference_ids": Bb[i].tolist(),
             "target_id": tg[i], "foil_id": fo[i], "special_tokens_mask": [1] + [0] * (T - 1)} for i in range(n)]
    Label = namedtuple("Label", "ranking seed budget")
    g = torch.Generator().manual_seed(5)
    role_masks = {Label("a", 0, k_): torch.rand(m.L, 2, m.E, generator=g) < p_ for k_, p_ in ((1, 0.15), (2, 0.5), (3, 1.0))}
    all_masks = {Label("w", 0, k_): torch.rand(m.L, m.E, generator=g) < p_ for k_, p_ in ((1, 0.2), (2, 0.6))}
    pos = [2, T - 1]
    ep = {}
    for lab, mk in role_masks.items():
        x = torch.zeros(m.L, T, m.E, dtype=torch.bool)
        x[:, pos[0]], x[:, pos[1]] = mk[:, 0], mk[:, 1]
        ep[lab] = x
    ref = R.evaluate(m, rows, [{"masks": ep, "unit": "expert_position", "baseline": "zero", "qmean": None},
                               {"masks": all_masks, "unit": "expert_all_positions", "baseline": "zero", "qmean": None}],
                     "non_special", 1040)
    pool = R.pool_mask(rows, "non_special")[0]
    rolepos = torch.tensor([pos] * n)
    for masks, unit, recs in ((role_masks, "role", ref[0]), (all_masks, "all", ref[1])):
        out = evaluate_roles(m, A, Bb, tg, fo, pool, rolepos, masks, unit, chunk_rows=7)
        for r in recs:
            if r["intervention"] not in ("noise", "denoise"):
                continue
            lab = Label(r["ranking"], r["seed"], r["budget"])
            i = int(r["row_id"][1:])
            assert abs(float(out["margin"][lab][r["intervention"]][i]) - r["margin"]) < 1e-4, (unit, lab, r["intervention"], i)


def _mix_reference(m, A, Bb, tg, fo, layer, pos, Cset, mode, kind):
    """Hand-built MoE output at (layer, pos) for every row (fp32, expert by expert): routed experts with weight scale x
    renormalised top-k probability; the residual MLP (engine expert n_routed) with weight 1, outside the routing weights
    (never rescaled; its content swapped only when selected); injected with the engine's whole-output patch."""
    n, T = A.shape
    live_ids, src_ids = (Bb, A) if kind == "denoise" else (A, Bb)
    cap = {}
    g0 = Group("ref", torch.cat([live_ids, src_ids]), list(tg) * 2, list(fo) * 2, record_h_in=True)
    Er = m.n_routed

    def on_layer(l, w, st):
        if l != layer:
            return
        h = g0.h_in[l]
        cos, sin = m.rope(T, h)
        hm = h + m.attention(m.rms(h, w.ln1), w, cos, sin, m.causal_mask(2 * n, T, h.dtype), False)
        x = m.rms(hm, w.ln2)[:, pos].float()
        probs = torch.softmax(F.linear(x, w.router.float()), -1)
        topv, topi = probs.topk(m.k_routed, -1)
        topv = topv / topv.sum(-1, keepdim=True) * m.scale

        def u(e, xx):
            gg, uu = F.linear(xx, w.gate_up[e, : m.I].float()), F.linear(xx, w.gate_up[e, m.I:].float())
            return F.linear(F.silu(gg) * uu, w.down[e].float())
        outs = []
        for i in range(n):
            xl, xs = x[i], x[n + i]
            Rl = {int(e): float(v) for e, v in zip(topi[i], topv[i])}
            Rs = {int(e): float(v) for e, v in zip(topi[n + i], topv[n + i])}
            o = torch.zeros_like(xl)
            if mode == "full":
                for e, gl in Rl.items():
                    if e not in Cset:
                        o += gl * u(e, xl)
                for e, gs in Rs.items():
                    if e in Cset:
                        o += gs * u(e, xs)
            elif mode in ("content_both", "content_all"):
                for e, gl in Rl.items():
                    swap = e in Cset and (mode == "content_all" or e in Rs)
                    o += gl * u(e, xs if swap else xl)
            elif mode == "renorm":
                kept = sum(gl for e, gl in Rl.items() if e not in Cset) + sum(gs for e, gs in Rs.items() if e in Cset)
                s = sum(Rl.values()) / kept if kept > 0 else 0.0
                for e, gl in Rl.items():
                    if e not in Cset:
                        o += s * gl * u(e, xl)
                for e, gs in Rs.items():
                    if e in Cset:
                        o += s * gs * u(e, xs)
            else:  # route
                for e, gs in Rs.items():
                    o += gs * u(e, xs if e in Cset else xl)
            if m.n_shared:   # residual MLP: always present, weight 1, swapped iff selected
                o += u(Er, xs if Er in Cset else xl)
            outs.append(o)
        cap["o"] = torch.stack(outs)
    forward_pass(m, [g0], on_layer=on_layer)
    mk = torch.zeros(n, T, dtype=torch.bool, device=DEV)
    mk[:, pos] = True
    vals = torch.zeros(n, T, cap["o"].shape[-1], device=DEV)
    vals[:, pos] = cap["o"]
    gp = Group("pat", live_ids, list(tg), list(fo), out_patch_fn=lambda l, st: (mk, vals) if l == layer else None)
    forward_pass(m, [gp])
    return gp.delta.float().cpu()


@pytest.mark.parametrize("variant", VARS)
def test_evaluate_mix(variant, tmp_path):
    from moetrace.relp_moe_p8 import MIX_MODES, evaluate_mix
    d = tiny(variant, tmp_path)
    m = LM.LlamaMoeStreamRelP(str(d), DEV, torch.float32)
    n, T = 4, 6
    A, Bb = pair_batch(n, T, 222)
    tg, fo = [5, 6, 7, 8], [9, 10, 11, 12]
    pool = torch.ones(T, dtype=torch.bool)
    rolepos = torch.arange(T)[None].expand(n, T).contiguous()
    Label = namedtuple("Label", "name")
    gen = torch.Generator().manual_seed(3)
    masks = {Label("sparse"): torch.rand(m.L, T, m.E, generator=gen) < 0.2,
             Label("dense"): torch.rand(m.L, T, m.E, generator=gen) < 0.6}
    allm = torch.zeros(m.L, T, m.E, dtype=torch.bool)
    allm[:, 2:] = True
    masks[Label("all")] = allm
    sites = {Label("site1"): (1, 3, {0, 1, 2, 3}), Label("site2"): (0, 2, {2, 4}), Label("site3"): (2, 5, {1, m.E - 1}),
             Label("site4"): (1, 2, {0, 1, 2, 3, 4, 5})}
    for lab, (l, t, cs) in sites.items():
        x = torch.zeros(m.L, T, m.E, dtype=torch.bool)
        x[l, t, sorted(cs)] = True
        masks[lab] = x
    out = evaluate_mix(m, A, Bb, tg, fo, pool, rolepos, masks, "role", chunk_rows=9)
    ref = evaluate_roles(m, A, Bb, tg, fo, pool, rolepos, masks, "role", chunk_rows=7)
    for lab in masks:
        for kind in ("noise", "denoise"):
            assert torch.allclose(out["margin"][lab]["full"][kind], ref["margin"][lab][kind], atol=1e-4), (lab, kind)
    for lab, (l, t, cs) in sites.items():
        for mode in MIX_MODES:
            for kind in ("noise", "denoise"):
                r = _mix_reference(m, A, Bb, tg, fo, l, t, cs, mode, kind)
                assert torch.allclose(out["margin"][lab][mode][kind], r, atol=1e-4), (lab, mode, kind, out["margin"][lab][mode][kind], r)
    allx = Label("all")
    for kind in ("noise", "denoise"):
        assert torch.allclose(out["margin"][allx]["route"][kind], out["margin"][allx]["full"][kind], atol=1e-5)
        assert torch.allclose(out["margin"][allx]["renorm"][kind], out["margin"][allx]["full"][kind], atol=1e-4)


# ======================================================================================================================
# 4. CLI through the adapter
# ======================================================================================================================
@pytest.mark.parametrize("variant", VARS)
def test_cli_through_adapter(variant, tmp_path):
    from moetrace import relp_sva as S
    d = tiny(variant, tmp_path)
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
                     "target_id": 6 + i, "foil_id": 20 + i, "special_tokens_mask": [1, 0, 0, 0, 0],
                     "changed_positions": [1]})
    hashes = {}
    for split in ("calibration", "discovery", "validation", "test"):
        path = task / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        hashes[split] = S.sha(path)
    S.write_json(root / "manifest.json", {"model": {"revision": "synthetic"}, "source_revision": "synthetic",
                                          "tokenizer_sha256": {"config.json": S.sha(d / "config.json")},
                                          "tasks": {"simple": {"files_sha256": hashes}}})
    common = ["--model-dir", str(d), "--manifest-dir", str(root), "--task", "simple", "--dtype", "bfloat16"]

    def run(args, ok=True, adapter=True):
        script = ROOT / ("scripts/relp_p10_llamamoe_engine.py" if adapter else "scripts/relp_sva_moe_run.py")
        r = subprocess.run([sys.executable, str(script)] + args, capture_output=True, text=True)
        if ok is not None:
            assert (r.returncode == 0) == ok, r.stdout + r.stderr
        return r
    ver = tmp_path / "verify"
    run(["verify"] + common + ["--output-dir", str(ver), "--verify-cases", "2"])
    rep = json.loads((ver / "verification.json").read_text())
    assert rep["passed"] and len(rep["checks"]) > 50 and "llamamoe_engine_sha256" in rep["identity"]
    assert rep["identity"]["custom_modeling_sha256"] == S.sha(d / "modeling_mixtral.py")
    assert all(c.get("max_abs") in (None, 0.0) for c in rep["checks"] if "/HF/" in c["name"])   # bit-exact vs the repo's code
    # the plain runner builds transformers' Mixtral reading (no scale, no residual MLP): another identity, refused later
    plain = tmp_path / "verify_plain"
    rr = run(["verify"] + common + ["--output-dir", str(plain), "--verify-cases", "2"], ok=None, adapter=False)
    if rr.returncode == 0:
        rp = json.loads((plain / "verification.json").read_text())
        assert "llamamoe_engine_sha256" not in rp["identity"]
    V = ["--verification", str(ver / "verification.json")]
    score = tmp_path / "score_zero"
    run(["score"] + common + V + ["--output-dir", str(score), "--baseline", "zero", "--neuron-budgets", "1", "3",
                                  "--expert-budgets", "1", "2", "--random-seeds", "101", "--score-chunk", "4"])
    if rr.returncode == 0:   # a verification of the plain runner is refused by the adapter (other identity)
        run(["score"] + common + ["--verification", str(plain / "verification.json"), "--output-dir", str(tmp_path / "rej")], ok=False)
    agg = torch.load(score / "aggregate.pt", weights_only=True)
    assert agg["mean"].shape[2] == (6 if variant == "top2" else 6) and not agg["support"][:, 0].any()
    multi = tmp_path / "multi"
    run(["evaluate-multi"] + common + V + ["--output-dir", str(multi), "--score-dirs", str(score), "--units", "neuron",
                                           "expert_position", "expert_all_positions", "--eval-chunk", "13"])
    assert json.loads((multi / "run_meta.json").read_text())["status"] == "complete"
    # Phase-8 probe through the adapter (dispatched gate_probe)
    probe = tmp_path / "p8_probe"
    run(["--runner", "relp_moe_p8_run", "probe"] + common + V + ["--phase7-dir", str(tmp_path), "--output-dir", str(probe)])
    meta = json.loads((probe / "run_meta.json").read_text())
    assert meta["status"] == "complete" and meta["k"] + meta["soft_r"] == (3 if variant == "top2" else 2)
    lg = np.load(probe / "router_logits.npy")
    assert lg.shape[-1] == (6 if variant == "top2" else 5)
