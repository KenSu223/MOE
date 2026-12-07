"""Phase 10 X1 (docs/relp_moe_phase10_plan.md section 7): mean-baseline keep / remove (faithfulness / completeness) for tasks
whose prompts vary in length and whose units sit at per-row role positions (stage-3 / step-4 manifests, runner
scripts/relp_moe_p8_run3.py addback --keep-remove). Imports the verified engine only; nothing in relp_moe_stream.py,
relp_sva.py, weights.py, arch.py or relp_moe_p8.py is modified.

Definitions (mirror of the SVA add-back, scripts/relp_sva_moe_run.evaluate with baseline 'mean_q_routed'):
  * every intervened row runs the CLEAN input A; attention, embeddings and the final norm stay natural;
  * an ablated (layer, position, expert) unit gets q := mean q of that expert at that position class (q = routing weight x
    SiLU(g) * u, the down_proj input), applied only where the expert is routed in the live run ('routed' restriction;
    StreamRelP._apply_override value='mean'); unrouted experts stay absent;
  * empty: every MoE unit at every non-special position of every layer at the mean;
    keep (faithfulness): every unit except the selected ones at the mean;
    remove (completeness): only the selected units at the mean;
  * normalised = (m - m_empty) / (m_A - m_empty), ratio of means (relp_sva.summarize).
The SVA protocol's mean is per absolute position (one template per task). Here positions are not aligned across rows, so
the mean is per POSITION CLASS: 0 = subject role (last changed token), 1 = final token, 2 = first non-special position (the
attention-sink position of models without BOS; kept apart so that a sink-sized write is not pooled into other positions),
3 = every other non-special position (pooled); -1 = special tokens (never ablated, as in SVA). A role class wins over 'first'.
Two baselines:
  cal_clean    calibration split, clean inputs A (= the SVA definition);
  patch_batch  the evaluated rows' (validation + test) patch inputs B (the authors' variant, Arora et al. 2026: mean over
               the patch run of the evaluated batch, here by position class; routed-conditioned as ours).
Unit selections: role unit = bool [L, 2, E] (role r of row i at rolepos[i, r]); whole-expert unit = bool [L, E] (the expert
at every non-special position), as relp_moe_p8.evaluate_roles.
"""
from __future__ import annotations

import numpy as np
import torch

CLASSES = ("subject", "final", "first", "other")
KR_KINDS = ("keep", "remove")
BASELINES = ("cal_clean", "patch_batch")


def position_classes(row) -> np.ndarray:
    """Class of every position of a manifest row (module docstring): int64 [T]."""
    spec = np.asarray(row["special_tokens_mask"], dtype=bool)
    T = len(spec)
    cls = np.full(T, 3, dtype=np.int64)
    ns = np.where(~spec)[0]
    if len(ns):
        cls[ns[0]] = 2
    cls[row["roles"]["subject"]] = 0
    cls[row["roles"]["final"]] = 1
    cls[spec] = -1
    return cls


class _ClassMean:
    """Stands in for Override.mean_q ([T, E, I], one value per position shared by all rows) when the value depends on the
    row: StreamRelP._apply_override reads mean_q[ar_t, topi] with topi [n, T, k] of the intervened rows (ascending row
    order of the group); this returns table[cls[i, t], topi[i, t, j]] -> [n, T, k, I]. table [C, E, I], cls [n, T]."""

    def __init__(self, table: torch.Tensor, cls: torch.Tensor):
        self.table, self.cls = table, cls.clamp_min(0)

    def __getitem__(self, idx):
        _, topi = idx
        return self.table[self.cls[:, :, None].expand_as(topi), topi]


class MeanOverride:
    """Expert-level mean replacement for the fast path (evaluate_kr(fast=True)): rows [B] bool (intervened rows of the
    group), S3 [n, T, E] bool (selected experts per row and position), cls [n, T] long (position class, >= 0), cmean
    [C, E, H] = W_down[e] q_mean[c, e] in the activation dtype (the contribution the engine's 'mean' value computes per pair)."""

    def __init__(self, rows, S3, cls, cmean):
        self.rows, self.S3, self.cls, self.cmean = rows, S3, cls.clamp_min(0), cmean


def apply_mean_fast(m, o, rec, ov: MeanOverride):
    """StreamRelP._apply_override for value='mean' with whole-expert selections (every neuron of a selected expert), with
    the replacement contribution looked up instead of recomputed per pair; same accumulation (ascending expert order from
    zeros, as the HF loop's index_add_). Unrouted experts stay absent ('routed' restriction)."""
    B, T, H = o.shape
    k = m.k
    rows = torch.where(ov.rows)[0]
    if rows.numel() == 0:
        return o
    n = rows.numel()
    topi = rec.topi.view(B, T, k)[rows]                                   # [n, T, k]
    c_l = rec.c.view(B, T, k, H)[rows]                                    # [n, T, k, H]
    sel = torch.gather(ov.S3, 2, topi)                                    # [n, T, k]
    cm = ov.cmean[ov.cls[:, :, None].expand_as(topi), topi]               # [n, T, k, H]
    contrib = torch.where(sel[..., None], cm.to(c_l.dtype), c_l)
    order = torch.argsort(topi, dim=-1, stable=True)
    contrib = torch.gather(contrib, 2, order[..., None].expand(-1, -1, -1, H)).reshape(n * T, k, H)
    acc = torch.zeros(n * T, H, dtype=o.dtype, device=o.device)
    tok = torch.arange(n * T, device=o.device)
    for s_ in range(k):
        acc.index_add_(0, tok, contrib[:, s_])
    o = o.clone()
    o[rows] = acc.view(n, T, H)
    return o


class SourceOverride:
    """Expert-level replacement by another run's routed contributions (the engine's value='source' with every neuron of a
    selected expert, 'full' semantics): rows [B] bool; S3 [n, T, E] bool; src = LayerOut of the source group at this layer
    (pairs=True, so .c exists); src_rows [n] row of each intervened row in the source group."""

    def __init__(self, rows, S3, src, src_rows):
        self.rows, self.S3, self.src, self.src_rows = rows, S3, src, src_rows


def apply_source_fast(m, o, rec, ov: SourceOverride):
    """StreamRelP._apply_override for value='source' with whole-expert selections, on the (token, slot) contributions only
    (no q tensors): a selected expert routed live takes the source run's contribution if the source routes it too, else
    nothing; a selected expert routed only in the source is added with its source contribution; unselected live experts
    keep theirs. Same accumulation order as the engine (ascending expert id from zeros)."""
    B, T, H = o.shape
    k, E = m.k, m.E
    rows = torch.where(ov.rows)[0]
    if rows.numel() == 0:
        return o
    n = rows.numel()
    topi = rec.topi.view(B, T, k)[rows]
    c_l = rec.c.view(B, T, k, H)[rows]
    Ts = ov.src.topi.shape[0] // T
    s_topi = ov.src.topi.view(Ts, T, k)[ov.src_rows]
    s_c = ov.src.c.view(Ts, T, k, H)[ov.src_rows]
    match = topi[..., :, None] == s_topi[..., None, :]                   # [n, T, k(live), k(src)]
    in_src = match.any(-1)
    s_slot = match.float().argmax(-1)
    c_src_live = torch.gather(s_c, 2, s_slot[..., None].expand(-1, -1, -1, H))
    c_src_live = torch.where(in_src[..., None], c_src_live, torch.zeros_like(c_src_live))
    s_only = ~(s_topi[..., :, None] == topi[..., None, :]).any(-1)       # [n, T, k(src)]
    exp_all = torch.cat([topi, torch.where(s_only, s_topi, torch.full_like(s_topi, E))], -1)
    valid = torch.cat([torch.ones_like(s_only), s_only], -1)
    sel = torch.gather(ov.S3, 2, exp_all.clamp_max(E - 1)) & valid       # [n, T, 2k]
    contrib = torch.where(sel[..., None], torch.cat([c_src_live, s_c], 2), torch.cat([c_l, torch.zeros_like(s_c)], 2))
    contrib = torch.where(valid[..., None], contrib, torch.zeros_like(contrib))
    order = torch.argsort(torch.where(valid, exp_all, torch.full_like(exp_all, E + 1)), dim=-1, stable=True)
    contrib = torch.gather(contrib, 2, order[..., None].expand(-1, -1, -1, H)).reshape(n * T, -1, H)
    acc = torch.zeros(n * T, H, dtype=o.dtype, device=o.device)
    tok = torch.arange(n * T, device=o.device)
    for s_ in range(contrib.shape[1]):
        acc.index_add_(0, tok, contrib[:, s_])
    o = o.clone()
    o[rows] = acc.view(n, T, H)
    return o


def _fast_view(m):
    """Shallow copy of m (a lockstep client copy keeps its stream) whose _apply_override handles MeanOverride objects."""
    import copy
    mm = copy.copy(m)
    orig = m._apply_override

    def ao(o, rec, w, ov):
        if isinstance(ov, MeanOverride):
            return apply_mean_fast(mm, o, rec, ov)
        if isinstance(ov, SourceOverride):
            return apply_source_fast(mm, o, rec, ov)
        return orig(o, rec, w, ov)
    mm._apply_override = ao
    return mm


# ----------------------------------------------------------------------------------------------------------------------
# means per position class
# ----------------------------------------------------------------------------------------------------------------------
class ClassAccumulator:
    """Sums / counts of routed q per (layer, class, expert, neuron); counts from the true top-k sets (relp_sva.calibrate_q)."""

    def __init__(self, L, E, I, C=len(CLASSES)):
        self.sums = torch.zeros(L, C, E, I, dtype=torch.float64)
        self.counts = torch.zeros(L, C, E, dtype=torch.float64)
        self.C, self.E = C, E

    def add(self, l, rec, cls_d, B, T, k):
        """rec: LayerOut of a group with pairs=True (q [B*T, k, I], topi [B*T, k]); cls_d [B, T] long on the device."""
        c = cls_d.reshape(-1)                                    # [B*T]
        ok = c >= 0
        idx = (c[:, None] * self.E + rec.topi)[ok].reshape(-1)  # [N_ok * k]
        q = rec.q[ok].reshape(-1, rec.q.shape[-1]).double()
        s = torch.zeros(self.C * self.E, q.shape[-1], dtype=torch.float64, device=q.device).index_add_(0, idx, q)
        n_ = torch.zeros(self.C * self.E, dtype=torch.float64, device=q.device).index_add_(
            0, idx, torch.ones_like(idx, dtype=torch.float64))
        self.sums[l] += s.view(self.C, self.E, -1).cpu()
        self.counts[l] += n_.view(self.C, self.E).cpu()

    def mean(self):
        return (self.sums / self.counts.clamp_min(1)[..., None]).float(), self.counts.to(torch.int64)


def class_means(m, sets: dict, lockstep, bucket_batch: int = 0, log=print) -> dict:
    """sets: {name: (rows, 'input_ids' | 'reference_ids')}. One streamed forward per length bucket of every set (buckets of
    all sets served in lockstep, at most bucket_batch per pass if > 0). Returns {name: (mean float32 [L, C, E, I],
    counts int64 [L, C, E])}."""
    from .relp_moe_stream import Group, forward_pass
    acc = {name: ClassAccumulator(m.L, m.E, m.I) for name in sets}
    jobs = []
    for name, (rows, field) in sets.items():
        bk = {}
        for r in rows:
            bk.setdefault(len(r[field]), []).append(r)
        for T, rs in sorted(bk.items()):
            jobs.append((name, field, rs))

    def job(mp, name, field, rs):
        ids = torch.tensor([r[field] for r in rs], dtype=torch.long)
        B, T = ids.shape
        cls_d = torch.from_numpy(np.stack([position_classes(r) for r in rs])).to(mp.dev)
        g = Group("cal", ids, [r["target_id"] for r in rs], [r["foil_id"] for r in rs], pairs=True, keep=set())

        def on_layer(l, w, st):
            acc[name].add(l, st["layer_out"]["cal"], cls_d, B, T, mp.k)
        forward_pass(mp, [g], on_layer=on_layer)
        return B
    step = bucket_batch if bucket_batch and bucket_batch > 0 else len(jobs)
    for j0 in range(0, len(jobs), step):
        part = jobs[j0:j0 + step]
        lockstep(m, [lambda mp, j=j: job(mp, *j) for j in part])
        torch.cuda.empty_cache()
        log(f"class means: buckets {min(len(jobs), j0 + step)}/{len(jobs)}")
    return {name: a.mean() for name, a in acc.items()}


# ----------------------------------------------------------------------------------------------------------------------
# keep / remove for the rows of one length bucket
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_kr(m, A: torch.Tensor, Bb: torch.Tensor, target: list, foil: list, cls: torch.Tensor, rolepos: torch.Tensor,
                masks: dict, unit: str, means: dict, todo: list, chunk_rows: int = 1040, with_empty: bool = True,
                fast: bool = True) -> dict:
    """Mean-baseline keep / remove for rows of one length (module docstring).
    cls [n, T] long (position_classes; the pool = cls >= 0); rolepos [n, 2]; masks {key: bool [L, 2, E] (unit 'role') or
    [L, E] (unit 'all')}; means {baseline: float32 [L, C, E, I] (CPU)}; todo: list of (key, baseline), each evaluated with
    keep and remove; one 'empty' block per baseline in `means`.
    Returns {'margin_A' [n], 'margin_B' [n], 'empty': {bl: [n]}, 'margin': {(key, bl, kind): [n]},
    'route_changes': {('empty', bl) | (key, bl, kind): [n]}} (float32 / int64, cpu). route_changes = number of
    (layer, non-special position) whose top-k set differs from the unablated A run."""
    from .relp_moe_stream import Group, Override, forward_pass
    n, T = A.shape
    dev, L, E, I, k = m.dev, m.L, m.E, m.I, m.k
    spec = [("empty", bl, None) for bl in means] if with_empty else []
    spec += [(kind, bl, key) for key, bl in todo for kind in KR_KINDS]
    cls_d = cls.to(dev)
    pool = cls_d >= 0                                            # [n, T]
    pool3 = pool[:, :, None].expand(n, T, E)
    rp = rolepos.to(dev)
    ar = torch.arange(n, device=dev)
    base = Group("base", torch.cat([A, Bb]), list(target) * 2, list(foil) * 2)
    per_group = max(1, chunk_rows // n)
    sel_cache, tab_cache = {}, {}

    def sel(key, l):
        """bool [n, T, E]: the selected units of mask `key` at layer l (non-special positions only)."""
        ck = (key, l)
        if ck not in sel_cache:
            mk = masks[key][l].to(dev)
            if unit == "all":
                s3 = mk[None, None, :] & pool3
            else:
                s3 = torch.zeros(n, T, E, dtype=torch.bool, device=dev)
                for r in range(rp.shape[1]):
                    s3[ar, rp[:, r]] |= mk[r][None, :]
                s3 &= pool3
            sel_cache[ck] = s3
        return sel_cache[ck]

    def table(bl, l):
        ck = (bl, l)
        if ck not in tab_cache:
            tab_cache[ck] = means[bl][l].to(dev, m.dtype)
        return tab_cache[ck]

    def ctable(bl, l, w):
        """[C, E, H]: W_down[e] q_mean[c, e] (activation dtype), as the engine computes it per pair."""
        ck = (bl + "/c", l)
        if ck not in tab_cache:
            tq = table(bl, l)
            tab_cache[ck] = torch.stack([torch.nn.functional.linear(tq[:, e], w.down[e]) for e in range(E)], 1)
        return tab_cache[ck]

    groups = []
    for c0 in range(0, len(spec), per_group):
        sub = spec[c0:c0 + per_group]

        def ofn(l, w, st, sub=sub):
            for d_ in (sel_cache, tab_cache):                    # device tensors of earlier layers are no longer needed
                for ck in [x for x in d_ if x[1] != l]:
                    del d_[ck]
            out = []
            for bi, (kind, bl, key) in enumerate(sub):
                if kind == "empty":
                    S = pool3
                elif kind == "keep":
                    S = pool3 & ~sel(key, l)
                else:
                    S = sel(key, l)
                    if not bool(S.any()):
                        continue
                rows_mask = torch.zeros(len(sub) * n, dtype=torch.bool, device=dev)
                rows_mask[bi * n:(bi + 1) * n] = True
                if fast:
                    out.append(MeanOverride(rows_mask, S, cls_d, ctable(bl, l, w)))
                else:
                    out.append(Override(rows=rows_mask, S=S[..., None].expand(n, T, E, I), value="mean",
                                        mean_q=_ClassMean(table(bl, l), cls_d)))
            return out or None
        groups.append(Group(f"kr{c0}", A.repeat(len(sub), 1), list(target) * len(sub), list(foil) * len(sub),
                            override_fn=ofn))
    changes = {g.name: torch.zeros(len(g.target), dtype=torch.long, device=dev) for g in groups}

    def on_layer(l, w, st):
        ref = st["layer_out"]["base"].topi.view(2 * n, T, k)[:n].sort(-1)[0]
        for g in groups:
            ti = st["layer_out"][g.name].topi.view(-1, n, T, k).sort(-1)[0]
            changes[g.name] += ((ti != ref[None]).any(-1) & pool[None]).sum(-1).reshape(-1)
    forward_pass(_fast_view(m) if fast else m, [base] + groups, on_layer=on_layer)
    mg = torch.cat([g.delta.float().cpu() for g in groups]).view(len(spec), n)
    ch = torch.cat([changes[g.name].cpu() for g in groups]).view(len(spec), n)
    res = {"margin_A": base.delta[:n].float().cpu(), "margin_B": base.delta[n:].float().cpu(), "empty": {}, "margin": {},
           "route_changes": {}}
    for si, (kind, bl, key) in enumerate(spec):
        if kind == "empty":
            res["empty"][bl] = mg[si]
            res["route_changes"][("empty", bl)] = ch[si]
        else:
            res["margin"][(key, bl, kind)] = mg[si]
            res["route_changes"][(key, bl, kind)] = ch[si]
    return res


# ----------------------------------------------------------------------------------------------------------------------
# counterfactual reference (the twin sentence B, frozen): keep_cf / remove_cf
# ----------------------------------------------------------------------------------------------------------------------
CF_KINDS = ("keep_cf", "remove_cf")


def evaluate_cf(m, A: torch.Tensor, Bb: torch.Tensor, target: list, foil: list, pool: torch.Tensor, rolepos, masks: dict,
                unit: str, todo: list, kinds=CF_KINDS, chunk_rows: int = 1040, with_empty: bool = True, fast: bool = True) -> dict:
    """Counterfactual-reference tests on input A (MIB-style counterfactual ablation), rows of one length:
      keep_cf:   every MoE unit outside the selected set := its value in the unintervened twin run B (frozen: taken from the B
                 run, not recomputed; 'full' semantics, i.e. B's routed contributions at that (position, expert), incl. experts
                 routed only in B); the selected units run live on A;
      remove_cf: the selected units := B's values (frozen), everything else live on A (= the disruption / 'noise' add-back);
      empty_cf:  every unit at every non-special position := B's value (keep_cf of the empty set).
    pool [n, T] bool (non-special positions); masks {key: bool [L, 2, E] (unit 'role', positions rolepos [n, 2]), [L, E]
    ('all': every pool position) or [L, T, E] ('expert_position': fixed positions)}; todo: mask keys to evaluate.
    Returns {'margin_A', 'margin_B', 'empty_cf' [n], 'margin': {(key, kind): [n]}, 'route_changes': {...}} (cpu)."""
    from .relp_moe_stream import Group, Override, forward_pass
    n, T = A.shape
    dev, E, I, k = m.dev, m.E, m.I, m.k
    pool = pool.to(dev)
    pool3 = pool[:, :, None].expand(n, T, E)
    rp = rolepos.to(dev) if rolepos is not None else None
    ar = torch.arange(n, device=dev)
    spec = [("empty_cf", None)] if with_empty else []
    spec += [(kind, key) for key in todo for kind in kinds]
    base = Group("base", torch.cat([A, Bb]), list(target) * 2, list(foil) * 2, pairs=True, keep=set())
    per_group = max(1, chunk_rows // n)
    sel_cache = {}

    def sel(key, l):
        ck = (key, l)
        if ck not in sel_cache:
            mk = masks[key][l].to(dev)
            if unit == "all":
                s3 = mk[None, None, :] & pool3
            elif unit == "expert_position":
                s3 = mk[None] & pool3
            else:
                s3 = torch.zeros(n, T, E, dtype=torch.bool, device=dev)
                for r in range(rp.shape[1]):
                    s3[ar, rp[:, r]] |= mk[r][None, :]
                s3 &= pool3
            sel_cache[ck] = s3
        return sel_cache[ck]

    groups = []
    for c0 in range(0, len(spec), per_group):
        sub = spec[c0:c0 + per_group]

        def ofn(l, w, st, sub=sub):
            for ck in [x for x in sel_cache if x[1] != l]:
                del sel_cache[ck]
            src = st["layer_out"]["base"]
            out = []
            for bi, (kind, key) in enumerate(sub):
                if kind == "empty_cf":
                    S3 = pool3
                elif kind == "keep_cf":
                    S3 = pool3 & ~sel(key, l)
                else:
                    S3 = sel(key, l)
                    if not bool(S3.any()):
                        continue
                rows_mask = torch.zeros(len(sub) * n, dtype=torch.bool, device=dev)
                rows_mask[bi * n:(bi + 1) * n] = True
                if fast:
                    out.append(SourceOverride(rows_mask, S3, src, ar + n))
                else:
                    out.append(Override(rows=rows_mask, S=S3[..., None].expand(n, T, E, I), value="source", src=src,
                                        src_rows=ar + n))
            return out or None
        groups.append(Group(f"cf{c0}", A.repeat(len(sub), 1), list(target) * len(sub), list(foil) * len(sub),
                            override_fn=ofn))
    changes = {g.name: torch.zeros(len(g.target), dtype=torch.long, device=dev) for g in groups}

    def on_layer(l, w, st):
        ref = st["layer_out"]["base"].topi.view(2 * n, T, k)[:n].sort(-1)[0]
        for g in groups:
            ti = st["layer_out"][g.name].topi.view(-1, n, T, k).sort(-1)[0]
            changes[g.name] += ((ti != ref[None]).any(-1) & pool[None]).sum(-1).reshape(-1)
    forward_pass(_fast_view(m) if fast else m, [base] + groups, on_layer=on_layer)
    mg = torch.cat([g.delta.float().cpu() for g in groups]).view(len(spec), n) if groups else torch.zeros(0, n)
    ch = torch.cat([changes[g.name].cpu() for g in groups]).view(len(spec), n) if groups else torch.zeros(0, n)
    res = {"margin_A": base.delta[:n].float().cpu(), "margin_B": base.delta[n:].float().cpu(), "margin": {}, "route_changes": {}}
    for si, (kind, key) in enumerate(spec):
        if kind == "empty_cf":
            res["empty_cf"] = mg[si]
            res["route_changes"]["empty_cf"] = ch[si]
        else:
            res["margin"][(key, kind)] = mg[si]
            res["route_changes"][(key, kind)] = ch[si]
    return res


# ----------------------------------------------------------------------------------------------------------------------
# routing diagnostics under keep / remove (mean) and keep_cf / remove_cf (twin), SVA (fixed positions)
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_diag(m, A: torch.Tensor, Bb: torch.Tensor, target: list, foil: list, pool: torch.Tensor, masks: dict,
                  qmean: torch.Tensor, todo: list, chunk_rows: int = 1040) -> dict:
    """SVA rows of one template (units = expert-positions, masks {key: bool [L, T, E]}), qmean float [L, T, E, I] = the
    per-position mean_q_routed of the SVA protocol (score_mean/aggregate.pt). todo: [(key, kind)], kind in keep / remove
    (mean reference) / keep_cf / remove_cf (twin reference, frozen); blocks 'empty' (all units at the mean) and 'empty_cf'
    (all units := B) are always run. Per block row and layer: the number of positions t >= p0 whose top-k set differs from
    the unablated A run, and the routing-weight mass lost on the experts routed in the unablated run (sum over those
    positions of sum_{e in R_A} w_A(e) - sum_{e in R_A} w_live(e)). p0 = the first position at which the intervention can
    change a value: the first ablated position (mean kinds); for the twin kinds max(first ablated position, first position
    where A and B differ). Returns margins + 'switch', 'lost', 'sites' {(key, kind) | ('empty' | 'empty_cf', None): [n, L]}."""
    from .relp_moe_stream import Group, forward_pass
    n, T = A.shape
    dev, L, E, k = m.dev, m.L, m.E, m.k
    pool = pool.to(dev)
    pool3 = pool[:, :, None].expand(n, T, E)
    ar = torch.arange(n, device=dev)
    pos_cls = torch.arange(T, device=dev)[None].expand(n, T)
    first_pool = int(torch.nonzero(pool[0])[0, 0])
    diff = (A != Bb)
    first_diff = torch.where(diff.any(1), diff.float().argmax(1), torch.full((n,), T)).to(dev)
    spec = [("empty", None), ("empty_cf", None)] + [(kind, key) for key, kind in todo]

    def p0_of(kind, key):
        if kind in ("empty", "keep", "empty_cf", "keep_cf"):
            p = torch.full((n,), first_pool, device=dev)
        else:
            sel_t = torch.nonzero(masks[key].any(0).any(-1))
            p = torch.full((n,), int(sel_t[0, 0]) if len(sel_t) else T, device=dev)
        return torch.maximum(p, first_diff) if kind.endswith("cf") else p
    p0 = {sp: p0_of(*sp) for sp in spec}
    base = Group("base", torch.cat([A, Bb]), list(target) * 2, list(foil) * 2, pairs=True, keep=set())
    per_group = max(1, chunk_rows // n)
    tab = {}

    def cmean(l, w):
        if l not in tab:
            tab.clear()
            tq = qmean[l].to(dev, m.dtype)                                    # [T, E, I]
            tab[l] = torch.stack([torch.nn.functional.linear(tq[:, e], w.down[e]) for e in range(E)], 1)   # [T, E, H]
        return tab[l]
    groups, blocks = [], []
    for c0 in range(0, len(spec), per_group):
        sub = spec[c0:c0 + per_group]
        blocks.append(sub)

        def ofn(l, w, st, sub=sub):
            src = st["layer_out"]["base"]
            out = []
            for bi, (kind, key) in enumerate(sub):
                S3 = pool3 if kind in ("empty", "empty_cf") else (masks[key][l].to(dev)[None] & pool3)
                if kind in ("keep", "keep_cf"):
                    S3 = pool3 & ~S3
                if not bool(S3.any()):
                    continue
                rows_mask = torch.zeros(len(sub) * n, dtype=torch.bool, device=dev)
                rows_mask[bi * n:(bi + 1) * n] = True
                if kind in ("empty", "keep", "remove"):
                    out.append(MeanOverride(rows_mask, S3, pos_cls, cmean(l, w)))
                else:
                    out.append(SourceOverride(rows_mask, S3, src, ar + n))
            return out or None
        groups.append(Group(f"dg{c0}", A.repeat(len(sub), 1), list(target) * len(sub), list(foil) * len(sub), override_fn=ofn))
    acc = {g.name: (torch.zeros(len(sb), n, L, device=dev), torch.zeros(len(sb), n, L, device=dev),
                    torch.zeros(len(sb), n, L, device=dev)) for g, sb in zip(groups, blocks)}
    tpos = torch.arange(T, device=dev)

    def on_layer(l, w, st):
        rb = st["layer_out"]["base"]
        bi_ = rb.topi.view(2 * n, T, k)[:n]
        bw_ = rb.topw.view(2 * n, T, k)[:n].float()
        bsort = bi_.sort(-1)[0]
        for g, sb in zip(groups, blocks):
            rec = st["layer_out"][g.name]
            ti = rec.topi.view(len(sb), n, T, k)
            tw = rec.topw.view(len(sb), n, T, k).float()
            sw = (ti.sort(-1)[0] != bsort[None]).any(-1)                                   # [nb, n, T]
            match = ti[..., :, None] == bi_[None, :, :, None, :]                            # [nb, n, T, k(live), k(base)]
            live_on_base = (tw[..., :, None] * match).sum(-2).sum(-1)                       # [nb, n, T]
            lost = bw_.sum(-1)[None] - live_on_base
            p0s = torch.stack([p0[sp] for sp in sb])                                        # [nb, n]
            ok = (tpos[None, None, :] >= p0s[..., None]) & pool[None]
            a_sw, a_lo, a_si = acc[g.name]
            a_sw[:, :, l] = (sw & ok).sum(-1).float()
            a_lo[:, :, l] = (lost * ok).sum(-1)
            a_si[:, :, l] = ok.sum(-1).float()
    forward_pass(_fast_view(m), [base] + groups, on_layer=on_layer)
    res = {"margin_A": base.delta[:n].float().cpu(), "margin_B": base.delta[n:].float().cpu(), "margin": {}, "switch": {},
           "lost": {}, "sites": {}}
    for g, sb in zip(groups, blocks):
        mg = g.delta.float().cpu().view(len(sb), n)
        a_sw, a_lo, a_si = (x.cpu() for x in acc[g.name])
        for bi, (kind, key) in enumerate(sb):
            kk = (key, kind) if key is not None else (kind, None)
            res["margin"][kk], res["switch"][kk], res["lost"][kk], res["sites"][kk] = mg[bi], a_sw[bi], a_lo[bi], a_si[bi]
    return res


# ----------------------------------------------------------------------------------------------------------------------
# labels -> unique masks, summaries
# ----------------------------------------------------------------------------------------------------------------------
def unique_masks(masks: dict):
    """{label: bool tensor} -> (list of unique masks, {label: index}); identical selections (e.g. a nominate ranking at a
    budget >= its N and the ranking it re-orders) are evaluated once."""
    uniq, key_of, index = [], {}, {}
    for lab, mk in masks.items():
        b = mk.numpy().tobytes()
        if b not in key_of:
            key_of[b] = len(uniq)
            uniq.append(mk)
        index[lab] = key_of[b]
    return uniq, index


def run_addback_kr(m, rows, split_of, calibration, jobs, run_buckets, lockstep, out, baselines=BASELINES,
                   patch_rankings=None, gb=5.0, bucket_batch=0, log=print) -> dict:
    """The keep / remove add-back of one stage-3 / step-4 cell (driver for relp_moe_p8_run3.py addback --keep-remove).
    rows / split_of: held-out rows (validation + test); calibration: calibration rows; jobs: {'role' | 'all': {Label:
    mask}} exactly as built for the noise / denoise add-back; run_buckets(rows, job, batch) and lockstep from the runner.
    patch_rankings: None = the patch_batch baseline for every label, else only for labels whose ranking is in the set.
    Writes <out>/interventions.parquet (one row per held-out row x unit x label x baseline x intervention), summary.parquet,
    means_counts.pt. Returns metadata for run_meta.json."""
    import time
    import pandas as pd
    t0 = time.time()
    sets = {}
    if "cal_clean" in baselines:
        sets["cal_clean"] = (calibration, "input_ids")
    if "patch_batch" in baselines:
        sets["patch_batch"] = (rows, "reference_ids")
    cm = class_means(m, sets, lockstep, bucket_batch, log)
    means = {bl: cm[bl][0] for bl in baselines}
    torch.save({bl: cm[bl][1].to(torch.int32) for bl in baselines} | {"classes": CLASSES}, out / "means_counts.pt")
    cover = {bl: {CLASSES[c]: float((cm[bl][1][:, c] > 0).float().mean()) for c in range(len(CLASSES))} for bl in baselines}
    log(f"class means done ({time.time() - t0:.0f}s); share of (layer, expert) with >= 1 routed token per class: {cover}")
    tok = sum(len(r["input_ids"]) for r in rows)
    per_pair = 2 * tok * m.k * (m.I + m.H) * 2                      # keep + remove blocks of all rows: q and c records (bf16)
    ppp = max(1, int(gb * 1e9 // per_pair))
    recs, empty, rc_empty = [], {}, {}
    n_eval = {}
    for unit, masks in jobs.items():
        uniq, index = unique_masks(masks)
        need = {}
        for lab, ki in index.items():
            for bl in baselines:
                if bl == "cal_clean" or patch_rankings is None or lab.ranking in patch_rankings or lab.ranking == "all":
                    need.setdefault(ki, set()).add(bl)
        todo = [(ki, bl) for ki in sorted(need) for bl in baselines if bl in need[ki]]
        labels_of = {}
        for lab, ki in index.items():
            labels_of.setdefault(ki, []).append(lab)
        n_eval[unit] = {"labels": len(masks), "unique_masks": len(uniq), "mask_baseline_pairs": len(todo)}
        log(f"{unit}: {len(masks)} labels -> {len(uniq)} unique masks, {len(todo)} (mask, baseline) pairs, {ppp} per pass")
        for c0 in range(0, len(todo), ppp):
            sub = todo[c0:c0 + ppp]
            sub_masks = {ki: uniq[ki] for ki in {x[0] for x in sub}}
            first = not empty

            def job(mp, rs, idx, sub=sub, sub_masks=sub_masks, unit=unit, first=first):
                A = torch.tensor([r["input_ids"] for r in rs], dtype=torch.long)
                Bb = torch.tensor([r["reference_ids"] for r in rs], dtype=torch.long)
                cls = torch.from_numpy(np.stack([position_classes(r) for r in rs]))
                rolepos = torch.tensor([[r["roles"]["subject"], r["roles"]["final"]] for r in rs])
                return evaluate_kr(mp, A, Bb, [r["target_id"] for r in rs], [r["foil_id"] for r in rs], cls, rolepos,
                                   sub_masks, unit, means, sub, with_empty=first)
            torch.cuda.reset_peak_memory_stats()
            res = run_buckets(rows, job, bucket_batch)
            for T, (idx, r) in res.items():
                for j, i in enumerate(idx):
                    if first:
                        for bl in baselines:
                            empty[(bl, i)] = float(r["empty"][bl][j])
                            rc_empty[(bl, i)] = int(r["route_changes"][("empty", bl)][j])
                for (ki, bl, kind), mg in r["margin"].items():
                    rc = r["route_changes"][(ki, bl, kind)]
                    for lab in labels_of[ki]:
                        if bl not in need[ki] or (bl == "patch_batch" and patch_rankings is not None
                                                  and lab.ranking not in patch_rankings and lab.ranking != "all"):
                            continue
                        for j, i in enumerate(idx):
                            recs.append({"row_id": rows[i]["row_id"], "group_id": rows[i]["group_id"], "split": split_of[i],
                                         "unit": unit, "ranking": lab.ranking, "seed": lab.seed, "budget": lab.budget,
                                         "intervention": kind, "baseline": bl, "margin": float(mg[j]),
                                         "margin_A": float(r["margin_A"][j]), "margin_B": float(r["margin_B"][j]),
                                         "margin_empty": empty[(bl, i)], "route_changes": int(rc[j]), "mask_id": int(ki)})
            torch.cuda.empty_cache()
            log(f"{unit}: pairs {min(len(todo), c0 + ppp)}/{len(todo)} ({time.time() - t0:.0f}s, peak "
                f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)")
    df = pd.DataFrame(recs)
    df.to_parquet(out / "interventions.parquet", index=False)
    pd.DataFrame([{"row_id": rows[i]["row_id"], "split": split_of[i], "baseline": bl, "margin_empty": empty[(bl, i)],
                   "route_changes": rc_empty[(bl, i)]} for bl in baselines for i in range(len(rows))]
                 ).to_parquet(out / "empty.parquet", index=False)
    summarize_kr(df).to_parquet(out / "summary.parquet", index=False)
    return {"baselines": list(baselines), "patch_batch_rankings": "all" if patch_rankings is None else sorted(patch_rankings),
            "classes": list(CLASSES), "mean_coverage": cover, "evaluated": n_eval, "pairs_per_pass": ppp, "kr_gb": gb,
            "calibration_rows": len(calibration), "heldout_rows": len(rows), "kr_seconds": time.time() - t0}


def run_addback_kcf(m, rows, split_of, jobs, run_buckets, out, kinds=("keep_cf",), rankings=None, gb=5.0, bucket_batch=0,
                    log=print) -> dict:
    """keep_cf / remove_cf for one stage-3 / step-4 cell (driver for relp_moe_p8_run3.py addback --kcf): the labels of the
    noise / denoise add-back (jobs {'role' | 'all': {Label: mask}}), restricted to `rankings` (None = all) plus the random and
    all-units labels. Writes <out>/interventions.parquet (baseline 'twin_frozen'), empty.parquet, summary.parquet."""
    import time
    import pandas as pd
    t0 = time.time()
    tok = sum(len(r["input_ids"]) for r in rows)
    per_block = tok * m.k * (m.I + m.H) * 2
    mpp = max(1, int(gb * 1e9 // per_block) // len(kinds))
    recs, empty, info = {}, {}, {}
    recs = []
    for unit, masks in jobs.items():
        sel_ = {lab: mk for lab, mk in masks.items()
                if rankings is None or lab.ranking in rankings or lab.ranking in ("random", "all")}
        uniq, index = unique_masks(sel_)
        labels_of = {}
        for lab, ki in index.items():
            labels_of.setdefault(ki, []).append(lab)
        info[unit] = {"labels": len(sel_), "unique_masks": len(uniq)}
        log(f"{unit}: {len(sel_)} labels -> {len(uniq)} unique masks, {mpp} per pass")
        for c0 in range(0, len(uniq), mpp):
            keys = list(range(c0, min(len(uniq), c0 + mpp)))
            first = not empty

            def job(mp, rs, idx, keys=keys, uniq=uniq, unit=unit, first=first):
                A = torch.tensor([r["input_ids"] for r in rs], dtype=torch.long)
                Bb = torch.tensor([r["reference_ids"] for r in rs], dtype=torch.long)
                pool = torch.from_numpy(np.stack([position_classes(r) for r in rs])) >= 0
                rolepos = torch.tensor([[r["roles"]["subject"], r["roles"]["final"]] for r in rs])
                return evaluate_cf(mp, A, Bb, [r["target_id"] for r in rs], [r["foil_id"] for r in rs], pool, rolepos,
                                   {k_: uniq[k_] for k_ in keys}, unit, keys, kinds=kinds, with_empty=first)
            res = run_buckets(rows, job, bucket_batch)
            for T, (idx, r) in res.items():
                for j, i in enumerate(idx):
                    if first:
                        empty[i] = (float(r["empty_cf"][j]), int(r["route_changes"]["empty_cf"][j]))
                for (ki, kind), mg in r["margin"].items():
                    ch = r["route_changes"][(ki, kind)]
                    for lab in labels_of[ki]:
                        for j, i in enumerate(idx):
                            recs.append({"row_id": rows[i]["row_id"], "group_id": rows[i]["group_id"], "split": split_of[i],
                                         "unit": unit, "ranking": lab.ranking, "seed": lab.seed, "budget": lab.budget,
                                         "intervention": kind, "baseline": "twin_frozen", "margin": float(mg[j]),
                                         "margin_A": float(r["margin_A"][j]), "margin_B": float(r["margin_B"][j]),
                                         "margin_empty": empty[i][0], "route_changes": int(ch[j]), "mask_id": int(ki)})
            torch.cuda.empty_cache()
            log(f"{unit}: masks {keys[-1] + 1}/{len(uniq)} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(recs)
    df.to_parquet(out / "interventions.parquet", index=False)
    pd.DataFrame([{"row_id": rows[i]["row_id"], "split": split_of[i], "margin_empty_cf": v[0], "route_changes": v[1]}
                  for i, v in sorted(empty.items())]).to_parquet(out / "empty.parquet", index=False)
    summarize_kr(df).to_parquet(out / "summary.parquet", index=False)
    return {"kinds": list(kinds), "rankings": "all" if rankings is None else sorted(rankings) + ["random", "all"],
            "evaluated": info, "masks_per_pass": mpp, "kcf_seconds": time.time() - t0}


def summarize_kr(df):
    """Ratio-of-means summary per (split, unit, baseline, ranking, seed, budget, intervention); split 'all' = validation +
    test. normalized = (mean margin - mean margin_empty) / (mean margin_A - mean margin_empty) (relp_sva.summarize)."""
    import pandas as pd
    keys = ["unit", "baseline", "ranking", "seed", "budget", "intervention"]
    out = []
    for sp in sorted(df.split.unique()) + ["all"]:
        d = df if sp == "all" else df[df.split == sp]
        g = d.groupby(keys)[["margin", "margin_A", "margin_B", "margin_empty", "route_changes"]].mean().reset_index()
        g["n"] = d.groupby(keys).size().values
        den = g.margin_A - g.margin_empty
        g["normalized"] = np.where(den.abs() > 1e-6, (g.margin - g.margin_empty) / den.where(den.abs() > 1e-6, 1.0), np.nan)
        g["denominator"] = den
        g["split"] = sp
        out.append(g)
    return pd.concat(out, ignore_index=True)
