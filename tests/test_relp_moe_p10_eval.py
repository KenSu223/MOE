"""GPU tests of moetrace/relp_moe_p10_eval.py (Phase 10 X1, mean-baseline keep / remove with per-row role positions) on
tiny random HF checkpoints (MoE: Qwen3-MoE, Mixtral, OLMoE; dense: Qwen3, Mistral).
Run through the queue: bash scripts/gpu_queue.sh p10-x1-test -- .venv-relp/bin/python -m pytest tests/test_relp_moe_p10_eval.py -q
"""
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
from test_relp_moe_stream import DEV, FAMS, tiny  # noqa: E402
from test_relp_moe_patch import pair_batch  # noqa: E402
import test_relp_dense_stream as TD  # noqa: E402
from moetrace import relp_moe_p10_eval as X  # noqa: E402
from moetrace.relp_moe_p8 import lockstep  # noqa: E402
from moetrace.relp_moe_stream import Group, StreamRelP, forward_pass  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
Label = namedtuple("Label", "ranking seed budget")
ALLFAMS = FAMS + ("qwen3", "mistral")


def engine(family, tmp_path, dtype=torch.float32):
    if family in FAMS:
        return StreamRelP(str(tiny(family, tmp_path)), DEV, dtype)
    from moetrace.relp_dense_stream import DenseStreamRelP
    return DenseStreamRelP(str(TD.tiny(family, tmp_path)), DEV, dtype)


def make_rows(A, Bb, roles, special_first=True):
    n, T = A.shape
    return [{"row_id": f"r{i}", "group_id": f"g{i}", "input_ids": A[i].tolist(), "reference_ids": Bb[i].tolist(),
             "target_id": 5 + i, "foil_id": 20 + i, "special_tokens_mask": ([1] if special_first else [0]) + [0] * (T - 1),
             "roles": {"subject": int(roles[i][0]), "final": int(roles[i][1])}} for i in range(n)]


def per_position_qmean(table, cls_row):
    """[L, C, E, I] class table -> [L, T, E, I] per-position mean of one row (special positions: zeros)."""
    L, C, E, I = table.shape
    q = torch.zeros(L, len(cls_row), E, I, dtype=table.dtype)
    for t, c in enumerate(cls_row):
        if c >= 0:
            q[:, t] = table[:, c]
    return q


def random_masks(m, g):
    role = {Label("a", 0, k_): torch.rand(m.L, 2, m.E, generator=g) < p_ for k_, p_ in ((1, 0.15), (2, 0.5))}
    role[Label("full", 0, 3)] = torch.ones(m.L, 2, m.E, dtype=torch.bool)
    role[Label("none", 0, 4)] = torch.zeros(m.L, 2, m.E, dtype=torch.bool)
    role[Label("one", 0, 5)] = torch.zeros(m.L, 2, m.E, dtype=torch.bool)
    role[Label("one", 0, 5)][1, 0, 0] = True
    whole = {Label("w", 0, k_): torch.rand(m.L, m.E, generator=g) < p_ for k_, p_ in ((1, 0.3), (2, 0.7))}
    whole[Label("wfull", 0, 3)] = torch.ones(m.L, m.E, dtype=torch.bool)
    return role, whole


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("family", ALLFAMS)
def test_keep_remove_equals_protocol_evaluate(family, fast, tmp_path):
    """With the roles at the same positions in every row, keep / remove / empty = the SVA protocol's evaluate() with
    baseline mean_q_routed and the per-position mean that the class table implies."""
    import relp_sva_moe_run as R
    m = engine(family, tmp_path)
    n, T = 3, 7
    A, Bb = pair_batch(n, T, 211)
    pos = [2, T - 1]
    rows = make_rows(A, Bb, [pos] * n)
    g = torch.Generator().manual_seed(9)
    tabs = {"cal_clean": 0.5 * torch.randn(m.L, 4, m.E, m.I, generator=g),
            "patch_batch": 0.5 * torch.randn(m.L, 4, m.E, m.I, generator=g)}
    cls = torch.from_numpy(np.stack([X.position_classes(r) for r in rows]))
    assert cls[0].tolist() == [-1, 2, 0, 3, 3, 3, 1]
    role, whole = random_masks(m, g)
    for unit, masks, sva_unit in (("role", role, "expert_position"), ("all", whole, "expert_all_positions")):
        keys = list(masks)
        todo = [(ki, bl) for ki in range(len(keys)) for bl in tabs]
        out = X.evaluate_kr(m, A, Bb, [r["target_id"] for r in rows], [r["foil_id"] for r in rows], cls,
                            torch.tensor([pos] * n), dict(enumerate(masks.values())), unit, tabs, todo, chunk_rows=7, fast=fast)
        for bl, tab in tabs.items():
            qmean = per_position_qmean(tab, cls[0].tolist())
            if unit == "role":
                sva_masks = {}
                for lab, mk in masks.items():
                    x = torch.zeros(m.L, T, m.E, dtype=torch.bool)
                    x[:, pos[0]], x[:, pos[1]] = mk[:, 0], mk[:, 1]
                    sva_masks[lab] = x
            else:
                sva_masks = masks
            ref = R.evaluate(m, rows, [{"masks": sva_masks, "unit": sva_unit, "baseline": "mean_q_routed", "qmean": qmean}],
                             "non_special", 1040)[0]
            for r in ref:
                i = int(r["row_id"][1:])
                assert abs(float(out["empty"][bl][i]) - r["margin_empty"]) < 1e-4
                assert abs(float(out["margin_A"][i]) - r["margin_A"]) < 1e-5
                if r["intervention"] in X.KR_KINDS:
                    ki = keys.index(Label(r["ranking"], r["seed"], r["budget"]))
                    got = float(out["margin"][(ki, bl, r["intervention"])][i])
                    assert abs(got - r["margin"]) < 1e-4, (unit, bl, r["ranking"], r["budget"], r["intervention"], i, got, r["margin"])


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("family", ALLFAMS)
def test_per_row_roles_equal_single_row_runs(family, fast, tmp_path):
    """Rows of one length whose roles sit at different positions: the batched evaluation = each row alone through the
    protocol's evaluate() with that row's own per-position mean (checks the per-row class lookup); identities."""
    import relp_sva_moe_run as R
    m = engine(family, tmp_path)
    n, T = 4, 8
    A, Bb = pair_batch(n, T, 301)
    roles = [[2, 7], [4, 7], [1, 7], [6, 7]]               # [1, 7]: the subject role sits on the first non-special position
    rows = make_rows(A, Bb, roles, special_first=family not in ("qwen3_moe", "olmoe", "qwen3"))
    g = torch.Generator().manual_seed(17)
    tabs = {"cal_clean": 0.5 * torch.randn(m.L, 4, m.E, m.I, generator=g)}
    cls = torch.from_numpy(np.stack([X.position_classes(r) for r in rows]))
    role, whole = random_masks(m, g)
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    for unit, masks in (("role", role), ("all", whole)):
        keys = list(masks)
        todo = [(ki, "cal_clean") for ki in range(len(keys))]
        out = X.evaluate_kr(m, A, Bb, tg, fo, cls, torch.tensor(roles), dict(enumerate(masks.values())), unit, tabs, todo,
                            fast=fast)
        for i, row in enumerate(rows):
            qmean = per_position_qmean(tabs["cal_clean"], cls[i].tolist())
            if unit == "role":
                sm = {}
                for lab, mk in masks.items():
                    x = torch.zeros(m.L, T, m.E, dtype=torch.bool)
                    x[:, roles[i][0]] |= mk[:, 0]
                    x[:, roles[i][1]] |= mk[:, 1]
                    sm[lab] = x
                ref = R.evaluate(m, [row], [{"masks": sm, "unit": "expert_position", "baseline": "mean_q_routed",
                                             "qmean": qmean}], "non_special", 1040)[0]
            else:
                ref = R.evaluate(m, [row], [{"masks": masks, "unit": "expert_all_positions", "baseline": "mean_q_routed",
                                             "qmean": qmean}], "non_special", 1040)[0]
            for r in ref:
                assert abs(float(out["empty"]["cal_clean"][i]) - r["margin_empty"]) < 1e-4
                if r["intervention"] in X.KR_KINDS:
                    ki = keys.index(Label(r["ranking"], r["seed"], r["budget"]))
                    assert abs(float(out["margin"][(ki, "cal_clean", r["intervention"])][i]) - r["margin"]) < 1e-4
        # identities: keep(everything) = A, remove(nothing) = A, keep(nothing) = remove(everything) = empty
        full = keys.index(Label("full" if unit == "role" else "wfull", 0, 3))
        mA, emp = out["margin_A"], out["empty"]["cal_clean"]
        if unit == "all":
            torch.testing.assert_close(out["margin"][(full, "cal_clean", "keep")], mA, atol=1e-4, rtol=0)
            torch.testing.assert_close(out["margin"][(full, "cal_clean", "remove")], emp, atol=1e-4, rtol=0)
            assert int(out["route_changes"][(full, "cal_clean", "keep")].sum()) == 0
        else:
            none = keys.index(Label("none", 0, 4))
            torch.testing.assert_close(out["margin"][(none, "cal_clean", "remove")], mA, atol=1e-4, rtol=0)
            torch.testing.assert_close(out["margin"][(none, "cal_clean", "keep")], emp, atol=1e-4, rtol=0)
        assert not torch.allclose(emp, mA, atol=1e-3)                       # the baseline does something


@pytest.mark.parametrize("family", ("qwen3_moe", "mixtral", "qwen3"))
def test_class_means_brute_force(family, tmp_path):
    """class_means over two length buckets (lockstep) = a per-row, per-position brute force from dense q and the routes."""
    m = engine(family, tmp_path)
    rows = []
    for bi, (n, T, roles) in enumerate(((3, 6, [[2, 5], [3, 5], [1, 5]]), (2, 8, [[4, 7], [5, 7]]))):
        A, Bb = pair_batch(n, T, 400 + bi)
        rows += make_rows(A, Bb, roles, special_first=(bi == 0))
    res = X.class_means(m, {"a": (rows, "input_ids"), "b": (rows, "reference_ids")}, lockstep, bucket_batch=0, log=lambda s: None)
    for name, field in (("a", "input_ids"), ("b", "reference_ids")):
        sums = torch.zeros(m.L, 4, m.E, m.I, dtype=torch.float64)
        cnt = torch.zeros(m.L, 4, m.E, dtype=torch.float64)
        for r in rows:
            g = Group("x", torch.tensor([r[field]]), [r["target_id"]], [r["foil_id"]], record_dense_q=True, record_route=True)
            forward_pass(m, [g])
            cls = X.position_classes(r)
            for l in range(m.L):
                q = g.dense_q[l][0].double()                       # [T, E, I]
                ti = g.routes[l][0][0]                              # [T, k]
                for t, c in enumerate(cls):
                    if c < 0:
                        continue
                    for e in ti[t].tolist():
                        sums[l, c, e] += q[t, e]
                        cnt[l, c, e] += 1
        mean, counts = res[name]
        assert torch.equal(counts, cnt.to(torch.int64))
        torch.testing.assert_close(mean.double(), sums / cnt.clamp_min(1)[..., None], atol=1e-5, rtol=1e-4)


def test_unique_masks_and_summary():
    import pandas as pd
    a = torch.zeros(2, 3, dtype=torch.bool)
    b = a.clone()
    b[0, 1] = True
    masks = {Label("x", 0, 1): a, Label("y", 0, 1): b, Label("z", 0, 1): b.clone()}
    uniq, index = X.unique_masks(masks)
    assert len(uniq) == 2 and index[Label("y", 0, 1)] == index[Label("z", 0, 1)] != index[Label("x", 0, 1)]
    df = pd.DataFrame({"split": ["validation", "test"], "unit": "role", "baseline": "cal_clean", "ranking": "x", "seed": 0,
                       "budget": 1, "intervention": "keep", "margin": [1.0, 3.0], "margin_A": [2.0, 4.0],
                       "margin_B": [0.0, 0.0], "margin_empty": [0.0, 2.0], "route_changes": [0, 0]})
    s = X.summarize_kr(df)
    assert abs(float(s[s.split == "all"].normalized.iloc[0]) - (2.0 - 1.0) / (3.0 - 1.0)) < 1e-12


@pytest.mark.parametrize("family", ALLFAMS)
def test_fast_path_equals_engine_path_bf16(family, tmp_path):
    """bf16 (the run dtype): the fast mean lookup = the engine's per-pair mean recomputation up to bf16 GEMM-shape noise."""
    m = engine(family, tmp_path, torch.bfloat16)
    n, T = 4, 8
    A, Bb = pair_batch(n, T, 501)
    roles = [[2, 7], [4, 7], [1, 7], [6, 7]]
    rows = make_rows(A, Bb, roles, special_first=family in ("mixtral", "mistral"))
    g = torch.Generator().manual_seed(23)
    tabs = {"cal_clean": 0.5 * torch.randn(m.L, 4, m.E, m.I, generator=g), "patch_batch": 0.5 * torch.randn(m.L, 4, m.E, m.I, generator=g)}
    cls = torch.from_numpy(np.stack([X.position_classes(r) for r in rows]))
    role, whole = random_masks(m, g)
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    for unit, masks in (("role", role), ("all", whole)):
        todo = [(ki, bl) for ki in range(len(masks)) for bl in tabs]
        a = X.evaluate_kr(m, A, Bb, tg, fo, cls, torch.tensor(roles), dict(enumerate(masks.values())), unit, tabs, todo, fast=True)
        b = X.evaluate_kr(m, A, Bb, tg, fo, cls, torch.tensor(roles), dict(enumerate(masks.values())), unit, tabs, todo, fast=False)
        for key in b["margin"]:
            torch.testing.assert_close(a["margin"][key], b["margin"][key], atol=0.05, rtol=0)
        for bl in tabs:
            torch.testing.assert_close(a["empty"][bl], b["empty"][bl], atol=0.05, rtol=0)


@pytest.mark.parametrize("family", ALLFAMS)
def test_counterfactual_keep_remove(family, tmp_path):
    """keep_cf / remove_cf / empty_cf: fast path = the engine's value='source' path (fp32); remove_cf = the add-back's noise
    (relp_moe_p8.evaluate_roles, same definition); identities keep_cf(everything) = m_A, keep_cf(nothing) = empty_cf,
    remove_cf(nothing) = m_A; fixed-position masks ('expert_position') = role masks placed at the same positions."""
    from moetrace.relp_moe_p8 import evaluate_roles
    m = engine(family, tmp_path)
    n, T = 4, 8
    A, Bb = pair_batch(n, T, 601)
    roles = [[2, 7], [4, 7], [1, 7], [6, 7]]
    rows = make_rows(A, Bb, roles, special_first=family in ("mixtral", "mistral"))
    pool = torch.from_numpy(np.stack([X.position_classes(r) for r in rows])) >= 0
    g = torch.Generator().manual_seed(29)
    role, whole = random_masks(m, g)
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    for unit, masks in (("role", role), ("all", whole)):
        keys = list(masks)
        dm = dict(enumerate(masks.values()))
        a = X.evaluate_cf(m, A, Bb, tg, fo, pool, torch.tensor(roles), dm, unit, list(dm), fast=True)
        b = X.evaluate_cf(m, A, Bb, tg, fo, pool, torch.tensor(roles), dm, unit, list(dm), fast=False, chunk_rows=9)
        torch.testing.assert_close(a["empty_cf"], b["empty_cf"], atol=1e-5, rtol=0)
        for key in b["margin"]:
            torch.testing.assert_close(a["margin"][key], b["margin"][key], atol=1e-5, rtol=0)
        ref = evaluate_roles(m, A, Bb, tg, fo, pool[0], torch.tensor(roles), masks, unit)
        for ki, lab in enumerate(keys):
            torch.testing.assert_close(a["margin"][(ki, "remove_cf")], ref["margin"][lab]["noise"], atol=1e-4, rtol=0)
        assert not torch.allclose(a["empty_cf"], a["margin_A"], atol=1e-3)
        if unit == "all":
            full = keys.index(Label("wfull", 0, 3))
            torch.testing.assert_close(a["margin"][(full, "keep_cf")], a["margin_A"], atol=1e-4, rtol=0)
        else:
            none = keys.index(Label("none", 0, 4))
            torch.testing.assert_close(a["margin"][(none, "keep_cf")], a["empty_cf"], atol=1e-4, rtol=0)
            torch.testing.assert_close(a["margin"][(none, "remove_cf")], a["margin_A"], atol=1e-4, rtol=0)
    # fixed positions: an [L, T, E] mask = the role mask at the same positions when every row has the same roles
    same = [[2, 7]] * n
    ep = {}
    for ki, mk in enumerate(role.values()):
        x = torch.zeros(m.L, T, m.E, dtype=torch.bool)
        x[:, 2], x[:, 7] = mk[:, 0], mk[:, 1]
        ep[ki] = x
    a = X.evaluate_cf(m, A, Bb, tg, fo, pool, torch.tensor(same), dict(enumerate(role.values())), "role", list(ep))
    b = X.evaluate_cf(m, A, Bb, tg, fo, pool, None, ep, "expert_position", list(ep))
    for key in a["margin"]:
        torch.testing.assert_close(a["margin"][key], b["margin"][key], atol=1e-5, rtol=0)


@pytest.mark.parametrize("family", ("qwen3_moe", "mixtral", "mistral"))
def test_counterfactual_fast_bf16(family, tmp_path):
    m = engine(family, tmp_path, torch.bfloat16)
    n, T = 4, 8
    A, Bb = pair_batch(n, T, 611)
    roles = [[2, 7], [4, 7], [1, 7], [6, 7]]
    rows = make_rows(A, Bb, roles, special_first=family != "qwen3_moe")
    pool = torch.from_numpy(np.stack([X.position_classes(r) for r in rows])) >= 0
    role, _ = random_masks(m, torch.Generator().manual_seed(31))
    dm = dict(enumerate(role.values()))
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    a = X.evaluate_cf(m, A, Bb, tg, fo, pool, torch.tensor(roles), dm, "role", list(dm), fast=True)
    b = X.evaluate_cf(m, A, Bb, tg, fo, pool, torch.tensor(roles), dm, "role", list(dm), fast=False)
    for key in b["margin"]:
        torch.testing.assert_close(a["margin"][key], b["margin"][key], atol=1e-6, rtol=0)


@pytest.mark.parametrize("family", ("qwen3_moe", "mixtral", "olmoe", "mistral"))
def test_routing_diagnostics(family, tmp_path):
    """evaluate_diag: margins = the protocol's evaluate() (keep / remove / empty, mean_q_routed per position) and
    evaluate_cf (keep_cf / remove_cf / empty_cf); route switches and lost routing mass = a brute force from recorded routes
    of the engine's own Override paths, counted at positions >= p0."""
    import relp_sva_moe_run as R
    from moetrace.relp_moe_stream import Override
    m = engine(family, tmp_path)
    n, T = 3, 7
    A, Bb = pair_batch(n, T, 701)                                  # A and B differ at position 2
    rows = make_rows(A, Bb, [[2, T - 1]] * n, special_first=family in ("mixtral", "mistral"))
    pool = R.pool_mask(rows, "non_special")
    g = torch.Generator().manual_seed(41)
    qmean = 0.5 * torch.randn(m.L, T, m.E, m.I, generator=g)
    masks = {}
    for ki, p_ in enumerate((0.1, 0.4)):
        x = torch.rand(m.L, T, m.E, generator=g) < p_
        x[:, :3] = False                                            # selected units from position 3 on
        masks[ki] = x
    todo = [(ki, kind) for ki in masks for kind in ("keep", "remove", "keep_cf", "remove_cf")]
    tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
    res = X.evaluate_diag(m, A, Bb, tg, fo, pool, masks, qmean, todo)
    Label2 = namedtuple("Label", "ranking seed budget")
    labs = {Label2("x", 0, ki): mk for ki, mk in masks.items()}
    ref = R.evaluate(m, rows, [{"masks": labs, "unit": "expert_position", "baseline": "mean_q_routed", "qmean": qmean}],
                     "non_special", 1040)[0]
    for r in ref:
        i = int(r["row_id"][1:])
        assert abs(float(res["margin"][("empty", None)][i]) - r["margin_empty"]) < 1e-4
        if r["intervention"] in ("keep", "remove"):
            assert abs(float(res["margin"][(r["budget"], r["intervention"])][i]) - r["margin"]) < 1e-4
    cf = X.evaluate_cf(m, A, Bb, tg, fo, pool, None, masks, "expert_position", list(masks))
    torch.testing.assert_close(res["margin"][("empty_cf", None)], cf["empty_cf"], atol=1e-4, rtol=0)
    for ki in masks:
        for kind in ("keep_cf", "remove_cf"):
            torch.testing.assert_close(res["margin"][(ki, kind)], cf["margin"][(ki, kind)], atol=1e-4, rtol=0)
    # brute force of the routing statistics with the engine's Override paths and recorded routes
    base = Group("base", torch.cat([A, Bb]), tg * 2, fo * 2, pairs=True, keep=set(), record_route=True)
    first_pool = int(torch.nonzero(pool[0])[0, 0])
    checks = [(("empty", None), None, "empty"), (("empty_cf", None), None, "empty_cf")] + [((ki, kd), ki, kd) for ki, kd in todo]
    grs = []
    for key, ki, kind in checks:
        def ofn(l, w, st, ki=ki, kind=kind):
            p3 = pool.to(DEV)[:, :, None].expand(n, T, m.E)
            S3 = p3 if ki is None else masks[ki][l].to(DEV)[None] & p3
            if kind in ("keep", "keep_cf"):
                S3 = p3 & ~S3
            if not bool(S3.any()):
                return None
            S4 = S3[..., None].expand(n, T, m.E, m.I)
            rows_ = torch.ones(n, dtype=torch.bool, device=DEV)
            if kind in ("empty", "keep", "remove"):
                return Override(rows=rows_, S=S4, value="mean", mean_q=qmean[l].to(DEV, m.dtype))
            return Override(rows=rows_, S=S4, value="source", src=st["layer_out"]["base"], src_rows=torch.arange(n, device=DEV) + n)
        grs.append(Group(f"b{len(grs)}", A, tg, fo, override_fn=ofn, record_route=True))
    forward_pass(m, [base] + grs)
    for (key, ki, kind), gr in zip(checks, grs):
        if ki is None or kind in ("keep", "keep_cf"):
            p0 = first_pool
        else:
            sel_t = torch.nonzero(masks[ki].any(0).any(-1))
            p0 = int(sel_t[0, 0]) if len(sel_t) else T                # nothing selected: nothing is counted
        if kind.endswith("cf"):
            p0 = max(p0, 2)
        for l in range(m.L):
            bi, bw = base.routes[l][0][:n], base.routes[l][1][:n].float()
            li, lw = gr.routes[l][0], gr.routes[l][1].float()
            for i in range(n):
                sw = lo = 0.0
                for t in range(p0, T):
                    if not bool(pool[i, t]):
                        continue
                    sw += float(set(bi[i, t].tolist()) != set(li[i, t].tolist()))
                    wl = {int(e): float(v) for e, v in zip(li[i, t], lw[i, t])}
                    lo += float(bw[i, t].sum()) - sum(wl.get(int(e), 0.0) for e in bi[i, t])
                assert abs(float(res["switch"][key][i, l]) - sw) < 1e-6, (key, l, i)
                assert abs(float(res["lost"][key][i, l]) - lo) < 1e-4, (key, l, i)
    if m.E > 1:                                                     # a dense MLP (one expert, always routed) never switches
        assert float(res["switch"][("empty", None)].sum()) > 0
    else:
        assert float(res["switch"][("empty", None)].sum()) == 0 and float(res["lost"][("empty", None)].abs().sum()) == 0
