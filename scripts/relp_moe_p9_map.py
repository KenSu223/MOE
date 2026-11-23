"""Phase 9 step 4b (CPU): expert specialization map across tasks.

Units = (layer, role, expert); role 0 = subject (last changed token), role 1 = final token. For tasks whose changed word is the last
token (SVA simple / within_rc) both roles are the same position and the unit is recorded under both.
Per model x task (discovery means, an expert absent at both endpoints counts 0):
  exact  denoise effect of patching that expert's output at that role position (exhaustive grid: SVA patch_full, stage-3 patch,
         step-4 role grid)
  relp   RelP at endpoint B;   ig  IG over the inputs (8 steps)
  delta  mean paired difference (clean margin - corrupted margin), used to normalise effects across tasks
Because every task's grid patches every routed expert at both roles in every layer, the effect of task X's top unit on task Y is
read from Y's grid (cross-task entries are measured, not assumed 0).
Outputs: results/relp_p9/analysis/map_units.parquet, map_tasks.parquet, results/tables/relp_moe_p9_map.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relp_moe_p8_data as D  # noqa: E402
from relp_moe_p9_auc import md  # noqa: E402

SVA = ("simple", "nounpp", "rc", "within_rc")
STAGE3 = ("counterfact", "twohop")
STEP4 = ("l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e3_e2a", "e3_a2e", "e1_e2a", "e1_a2e", "e3p3_a2e")
LABEL = {"simple": "SVA simple", "nounpp": "SVA nounpp", "rc": "SVA rc", "within_rc": "SVA within_rc", "counterfact": "CounterFact",
         "twohop": "two-hop capitals", "l_ioi": "IOI", "l_bind": "binding look-up", "l_ant": "antonym", "l_prop": "object property",
         "l_ind": "induction", "e3_e2a": "WinoGrande e->a (original)", "e3_a2e": "WinoGrande a->e (original)",
         "e1_e2a": "WinoGrande e->a (stated)", "e1_a2e": "WinoGrande a->e (stated)", "e3p3_a2e": "WinoGrande a->e (P3 frame)"}
KEY = ["layer", "role", "expert"]


def sva_cell(model, task):
    d = D.task_dir(model, task)
    if not (d / "patch_full").exists() or not (d / "p8_rules/scores_B.npz").exists():
        return None
    man = {"olmoe_fp32": "olmoe"}.get(model, model)
    r0 = json.loads(open(ROOT / f"data/relp_sva/{man}_paper_v1/{task}/discovery.jsonl").readline())
    T, s = len(r0["input_ids"]), max(r0["changed_positions"])
    n = sum(1 for _ in open(ROOT / f"data/relp_sva/{man}_paper_v1/{task}/discovery.jsonl"))
    ex = D.exact_means(d).rename(columns={"mean": "exact"})[["layer", "pos", "expert", "exact"]]
    sc = D.load_sparse(d / "p8_rules/scores_B.npz")
    rl = (sc.groupby(["layer", "pos", "expert"]).relp.sum() / n).rename("relp")
    pth = d / "p9_path8/scores_path.npz" if (d / "p9_path8/scores_path.npz").exists() else d / "p8_path/scores_path.npz"
    parts = [ex.set_index(["layer", "pos", "expert"]).exact, rl]
    if pth.exists():
        sp = D.load_sparse(pth)
        parts.append((sp.groupby(["layer", "pos", "expert"]).grad_rw.sum() / n).rename("ig"))
    u = pd.concat(parts, axis=1).fillna(0.0).reset_index()
    rows = []
    for role, pos in ((0, s), (1, T - 1)):
        x = u[u.pos == pos].drop(columns="pos").assign(role=role)
        rows.append(x)
    cs = pd.read_parquet(d / "p8_rules/cases.parquet")
    out = pd.concat(rows, ignore_index=True)
    out["rank_ok"] = (out.role == 1) | (s != T - 1)          # subject = final: rank on the final role only (no double count)
    return out, float((cs.margin_A - cs.margin_B).mean()), n


def run3_cell(base):
    if not (base / "patch/patch.parquet").exists() or not (base / "rules/scores_B.npz").exists():
        return None
    import pyarrow.dataset as ds
    rws = pd.read_parquet(base / "patch/rows.parquet")
    nd = int((rws.split == "discovery").sum())
    f = (ds.field("direction") == "denoise") & (ds.field("kind") == "expert") & (ds.field("role") >= 0) & (ds.field("row") < nd)
    t = ds.dataset(base / "patch/patch.parquet").to_table(filter=f, columns=KEY + ["effect"]).to_pandas()
    ex = (t.groupby(KEY).effect.sum() / nd).rename("exact")
    z = np.load(base / "rules/scores_B.npz")
    rl = z["v_relp_role"].mean(0)                                          # [L, 2, E]
    L, _, E = rl.shape
    idx = pd.MultiIndex.from_product([range(L), range(2), range(E)], names=KEY)
    parts = [ex, pd.Series(rl.reshape(-1), index=idx, name="relp")]
    if (base / "path/scores_path.npz").exists():
        zp = np.load(base / "path/scores_path.npz")
        if "v_grad_rw_role" in zp.files:
            parts.append(pd.Series(zp["v_grad_rw_role"].mean(0).reshape(-1), index=idx, name="ig"))
    u = pd.concat(parts, axis=1).fillna(0.0)
    u = u[(u != 0).any(axis=1)].reset_index()
    u["rank_ok"] = True
    cs = pd.read_parquet(base / "rules/cases.parquet")
    return u, float((cs.margin_A - cs.margin_B).mean()), nd


def cells(model):
    out = {}
    for task in SVA:
        c = sva_cell(model, task)
        if c:
            out[task] = c
    for task in STAGE3:
        c = run3_cell(ROOT / f"results/relp_p8/{model}/{task}")
        if c:
            out[task] = c
    for task in STEP4:
        c = run3_cell(ROOT / f"results/relp_p9/{model}/{task}")
        if c:
            out[task] = c
    return out


def topk(s, k):
    return set(s.abs().sort_values(ascending=False).index[:k])


def uname(k):
    l_, r_, e_ = (int(x) for x in k)
    return f"L{l_}{'S' if r_ == 0 else 'F'}E{e_:03d}"


def main():
    allu, tasks_tab, lines = [], [], ["# Expert specialization map (Phase 9, step 4b)", "",
        "Generated by scripts/relp_moe_p9_map.py. Units = (layer, role, expert); role 0 = last changed token, role 1 = final token.",
        "exact = discovery-mean denoise effect of patching that expert at that role (exhaustive grid); norm = exact / the task's mean",
        "paired difference. Cross-task entries come from each task's own grid (measured). Unit names: L<layer><S|F>E<expert>, S = last",
        "changed token, F = final token. Tasks whose changed word is the final token are ranked on F only (S = F there).", ""]
    for model in ("qwen3", "mixtral", "olmoe", "mixtral22"):
        cs = cells(model)
        if not cs:
            continue
        frames = []
        for task, (u, delta, n) in cs.items():
            u = u.copy()
            u["task"], u["delta"], u["norm"] = task, delta, u.exact / delta
            u["model"] = model
            frames.append(u)
            ix = u[u.rank_ok].set_index(KEY)
            te = topk(ix.exact, 20)
            r = dict(model=model, task=task, pairs=n, delta=delta, top1_exact=uname(ix.exact.abs().idxmax()),
                     top1_relp=uname(ix.relp.abs().idxmax()), same_top1=ix.exact.abs().idxmax() == ix.relp.abs().idxmax(),
                     top20_relp=len(te & topk(ix.relp, 20)) / 20)
            if "ig" in ix:
                r["top20_ig"] = len(te & topk(ix.ig, 20)) / 20
            r["sum_top20_single_effects_over_delta"] = float(ix.exact.loc[list(te)].sum() / delta)
            pos = ix.exact.sort_values(ascending=False)
            r["top3_positive"] = ", ".join(f"{uname(k)} {v / delta:+.3f}" for k, v in pos.head(3).items())
            r["top2_negative"] = ", ".join(f"{uname(k)} {v / delta:+.3f}" for k, v in pos.tail(2)[::-1].items() if v < 0)
            tasks_tab.append(r)
        U = pd.concat(frames, ignore_index=True)
        allu.append(U)
        # union of every task's top-20 (exact) -> unit x task matrix of normalised effects
        tops = set()
        for task, g in U.groupby("task"):
            tops |= topk(g[g.rank_ok].set_index(KEY).exact, 20)
        M = U.set_index(KEY + ["task"]).norm.unstack("task").reindex(list(tops)).fillna(0.0)
        M = M[[t for t in (*SVA, *STAGE3, *STEP4) if t in M.columns]]
        intop = pd.DataFrame({t: [k in topk(U[(U.task == t) & U.rank_ok].set_index(KEY).exact, 20) for k in M.index] for t in M.columns}, index=M.index)
        spec = (M.abs().max(1) / M.abs().sum(1)).rename("specialisation")
        ntop = intop.sum(1).rename("tasks_in_top20")
        S = pd.concat([ntop, spec, M.abs().max(1).rename("max_norm")], axis=1).sort_values(["tasks_in_top20", "max_norm"], ascending=False)
        lines += [f"## {model}: units in the top 20 of several tasks", "",
                  f"{len(M)} distinct units in the union of the {M.shape[1]} tasks' top-20 lists; {int((ntop >= 2).sum())} are in the top 20 of",
                  f"two or more tasks, {int((ntop >= 4).sum())} of four or more. specialisation = max |norm| / sum |norm| over tasks (1 = one task only).", "",
                  md(S.head(25).reset_index().assign(unit=lambda d: [uname(k) for k in zip(d.layer, d.role, d.expert)])
                     .set_index("unit")[["tasks_in_top20", "specialisation", "max_norm"]]), ""]
        # task similarity: cosine of normalised exact vectors over the union, and the same from RelP only
        def cos(V):
            X = V.values.T
            X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            return pd.DataFrame(X @ X.T, index=V.columns, columns=V.columns)
        Mr = (U.assign(nr=U.relp / U.delta).set_index(KEY + ["task"]).nr.unstack("task").reindex(list(tops)).fillna(0.0))[M.columns]
        Ce, Cr = cos(M), cos(Mr)
        iu = np.triu_indices(len(Ce), 1)
        r_map = float(np.corrcoef(Ce.values[iu], Cr.values[iu])[0, 1]) if len(iu[0]) > 2 else float("nan")
        lines += [f"## {model}: task similarity over shared units (cosine of normalised exact effects)", "",
                  f"Correlation between the exact-based and the RelP-based similarity matrices (upper triangle): r = {r_map:.3f}.", "",
                  md(Ce.round(2).rename(index=LABEL, columns=LABEL)), ""]
        M.to_parquet(ROOT / f"results/relp_p9/analysis/map_matrix_{model}.parquet")
    od = ROOT / "results/relp_p9/analysis"
    od.mkdir(parents=True, exist_ok=True)
    pd.concat(allu, ignore_index=True).to_parquet(od / "map_units.parquet", index=False)
    TT = pd.DataFrame(tasks_tab)
    TT.to_parquet(od / "map_tasks.parquet", index=False)
    lines[6:6] = ["## Per task: top unit and agreement of the lists", "", md(TT.set_index(["model", "task"])), ""]
    (ROOT / "results/tables/relp_moe_p9_map.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
