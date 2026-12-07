#!/usr/bin/env python3
"""Phase 10 (p10-llamamoe): behaviour-only SVA competence scan.

For one model and every row of the four SVA tasks (all splits of its paper manifest: 300 discovery + 40 calibration + 40
validation + 40 test; raw prefixes, tokenizer defaults, BOS as the tokenizer adds it): F = logit(target) - logit(foil) at the
final position (the engine's fp32 readout, = the protocol metric) for the A prefix and the B (reference) prefix, one streamed
forward pass for all tasks. A pair is competent when both directions are right with margin >= 1: F_A >= 1 and F_B <= -1.
Pool: besides the 420 manifest rows, up to --pool rows per task drawn (random.Random(12), content-unique) from ALL rows of the
pinned SVA source that pass the manifest's alignment rules for this tokenizer (scripts/relp_sva_prepare.encode_rows + the task's
frozen token-to-word signature); usable_pool_estimate = pass rate x eligible content-unique rows. The coordinator's stop rule
("fewer than about 300 + 120 usable pairs per task") is applied to that estimate.
Writes results/relp_sva_moe/<key>/competence/{rows.parquet, summary.json, run_meta.json} (Llama-3.1-8B:
results/relp_sva_moe/llamamoe_analysis/competence_llama31_8b/) and one PROGRESS line per task:
  <UTC> [p10-llamamoe] COMPETENCE <model> <task> pass=<n>/<N>
Usage (GPU, through the queue):  python scripts/relp_p10_llamamoe_competence.py <key> [<key> ...]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import relp_p10_llamamoe_common as C  # noqa: E402


def pool_rows(key: str, task: str, n_max: int, exclude: set):
    """Eligible source rows of one task for this tokenizer (manifest alignment rules), content-unique, minus the manifest's
    content ids; a seed-12 sample of at most n_max. Returns (rows, n_eligible_unique)."""
    import random
    from transformers import AutoTokenizer
    import relp_sva_prepare as P
    root = ROOT / "data/relp_sva"
    man = json.loads((C.manifest_dir(key) / "manifest.json").read_text())
    sig = tuple(man["tasks"][task]["signature"])
    tok = AutoTokenizer.from_pretrained(root / f"tokenizer_{key}", local_files_only=True, use_fast=True)
    raw = []
    for split in ("train", "test"):
        data = (root / "raw" / f"{task}_{split}.json").read_text().splitlines()
        raw += [{**json.loads(x), "row_id": f"{task}:{split}:{i + 1}", "source_split": split} for i, x in enumerate(data) if x.strip()]
    enc, _ = P.encode_rows(raw, tok, task)
    seen, uniq = set(), []
    for r in enc:
        if tuple(r["token_word_map"]) == sig and r["content_id"] not in seen:
            seen.add(r["content_id"])
            uniq.append(r)
    pool = [r for r in uniq if r["content_id"] not in exclude]
    pool.sort(key=lambda r: r["content_id"])
    random.Random(12).shuffle(pool)
    return pool[:n_max], len(uniq)


def scan(key: str, n_pool: int = 2000) -> dict:
    import pandas as pd
    import torch
    from moetrace import relp_sva as S
    from moetrace.relp_moe_stream import Group, forward_pass
    out = C.competence_dir(key)
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print(f"{key}: complete; nothing to do")
        return json.loads((out / "summary.json").read_text())
    t0 = time.time()
    md, mf = C.model_dir(key), C.manifest_dir(key)
    meta0, _ = S.read_split(mf, "simple", "calibration")
    S.check_tokenizer_files(md, meta0)
    m = C.load_engine(key)
    groups, rows_of = [], {}
    n_elig = {}
    for task in C.TASKS:
        rows = []
        for split in C.SPLITS:
            _, rs = S.read_split(mf, task, split)
            rows += [dict(r, split=split) for r in rs]
        if n_pool:
            pr, n_elig[task] = pool_rows(key, task, n_pool, {r["content_id"] for r in rows})
            rows += [dict(r, split="pool") for r in pr]
        rows_of[task] = rows
        A = torch.tensor([r["input_ids"] for r in rows])
        B = torch.tensor([r["reference_ids"] for r in rows])
        tg, fo = [r["target_id"] for r in rows], [r["foil_id"] for r in rows]
        groups.append(Group(task, torch.cat([A, B]), tg + tg, fo + fo))
    forward_pass(m, groups)
    recs, summ = [], {"model": key, "label": C.MODELS[key][3], "class": type(m).__name__, "tasks": {}}
    for g in groups:
        rows = rows_of[g.name]
        n = len(rows)
        d = g.delta.float().cpu()
        fa, fb = d[:n], d[n:]
        ok = (fa >= 1) & (fb <= -1)
        for i, r in enumerate(rows):
            recs.append({"task": g.name, "row_id": r["row_id"], "split": r["split"], "F_A": float(fa[i]), "F_B": float(fb[i]),
                         "pass": bool(ok[i])})
        by_split = {s: {"pass": int(sum(bool(ok[i]) for i, r in enumerate(rows) if r["split"] == s)),
                        "n": sum(r["split"] == s for r in rows)} for s in C.SPLITS + ("pool",)}
        man = torch.tensor([r["split"] != "pool" for r in rows])
        pm = ~man
        rate_pool = float(ok[pm].float().mean()) if pm.any() else float("nan")
        fam, fbm = fa[man], fb[man]
        summ["tasks"][g.name] = {"pass": int(ok[man].sum()), "n": int(man.sum()), "rate": float(ok[man].float().mean()),
                                 "pool_n": int(pm.sum()), "pool_pass": int(ok[pm].sum()), "pool_rate": rate_pool,
                                 "eligible_unique": n_elig.get(g.name),
                                 "usable_pool_estimate": int(round(rate_pool * n_elig[g.name])) if g.name in n_elig else None,
                                 "A_correct": float((fam > 0).float().mean()), "B_correct": float((fbm < 0).float().mean()),
                                 "F_A_mean": float(fam.mean()), "F_B_mean": float(fbm.mean()),
                                 "F_A_median": float(fam.median()), "F_B_median": float(fbm.median()), "by_split": by_split}
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_parquet(out / "rows.parquet", index=False)
    summ["seconds"] = round(time.time() - t0, 1)
    C.write_json(out / "summary.json", summ)
    C.write_json(out / "run_meta.json", {"status": "complete", "utc": C.utc(), "command": sys.argv, "model_dir": str(md),
                                         "manifest_dir": str(mf), "rule": "pass = F_A >= 1 and F_B <= -1", "pool": n_pool,
                                         "manifest_sha256": S.sha(mf / "manifest.json"), "seconds": summ["seconds"]})
    for task, s in summ["tasks"].items():
        C.progress(f"COMPETENCE {key} {task} pass={s['pass']}/{s['n']} (manifest rows; source pool: {s['pool_pass']}/{s['pool_n']} "
                   f"-> ~{s['usable_pool_estimate']} usable of {s['eligible_unique']} eligible)")
    print(json.dumps(summ, indent=1), flush=True)
    del m
    torch.cuda.empty_cache()
    return summ


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keys", nargs="+")
    ap.add_argument("--pool", type=int, default=2000, help="source-pool rows per task (0 = manifest rows only)")
    a = ap.parse_args()
    for k in a.keys:
        scan(k, a.pool)
