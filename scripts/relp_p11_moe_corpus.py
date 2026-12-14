#!/usr/bin/env python3
"""Phase 11 X8 (agent p11-moe): routing-only pass on a generic corpus, the baseline for co-routing statistics (A3).

Corpus = the Phase 10 X7b windows (scripts/relp_moe_p10_nocf_data.py): CPython 3.13 standard library code, WMT14 newstest2014
English and German; 1,000 windows of 24 content tokens per corpus (random non-overlapping offsets, seed as X7b), BOS in front where
the model's manifests use one (Mixtral, OLMoE, Llama-3 family). Qwen3 / Mixtral / OLMoE reuse the X7b candidate files as they are
(data/relp_p10/nocf/<model>/candidates.jsonl); LLaMA-MoE v2 gets the same windows cut with the Llama-3 tokenizer (command build).

  build              LLaMA-MoE windows -> results/relp_p11/moe/corpus/data/llamamoe/candidates.jsonl (CPU)
  run --model KEY    one streamed forward of all 3,000 windows; top-k ids and routing probabilities at every layer and token
                     -> results/relp_p11/moe/corpus/<KEY>/routes.pt {topi int16 [N, L, T, k], topw float16 [N, L, T, k] (probability
                     units: LLaMA-MoE's x4 scale removed; the residual model's always-on residual MLP slot dropped), row_ids, corpus,
                     special [N, T] bool}, run_meta.json
Keys: qwen3, mixtral, olmoe, llamamoe2_top2, llamamoe2_res."""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results/relp_p11/moe/corpus"
HUB = Path("/opt/dlami/nvme/hf/hub")
REPO = {"qwen3": "models--Qwen--Qwen3-30B-A3B-Base", "mixtral": "models--mistralai--Mixtral-8x7B-v0.1",
        "olmoe": "models--allenai--OLMoE-1B-7B-0125", "llamamoe2_top2": "models--llama-moe--LLaMA-MoE-v2-3_8B-2_8-sft",
        "llamamoe2_res": "models--llama-moe--LLaMA-MoE-v2-3_8B-residual-sft"}
LOCK = ROOT / "data/relp_sva/models.lock.json"


def model_dir(key):
    rev = json.loads(LOCK.read_text())["models"].get(key, {}).get("revision")
    snaps = sorted(glob.glob(str(HUB / REPO[key] / "snapshots/*")))
    if rev:
        snaps = [s for s in snaps if Path(s).name == rev] or snaps
    return Path(snaps[0])


def candidates(key):
    f = (OUT / "data/llamamoe/candidates.jsonl") if key.startswith("llamamoe") else (ROOT / f"data/relp_p10/nocf/{key}/candidates.jsonl")
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]


def build():
    import relp_moe_p10_nocf_data as ND
    from transformers import AutoTokenizer
    texts, n_files = ND.corpora()
    tok = AutoTokenizer.from_pretrained(str(ROOT / "data/relp_sva/tokenizer_llamamoe2_top2"))
    bos = [tok.bos_token_id]
    T = 24
    rows, stats = [], {}
    for corpus, text in texts.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        rng = random.Random(1000 + len(corpus))
        starts = list(range(0, len(ids) - T - 1, T + 1))
        rng.shuffle(starts)
        kept = 0
        for s in starts:
            win, tgt = ids[s:s + T], ids[s + T]
            if not ND.LETTER.search(tok.decode([tgt])):
                continue
            inp = bos + win
            rows.append({"row_id": f"{corpus}:{s}", "group_id": f"{corpus}:{s}", "corpus": corpus, "input_ids": inp,
                         "reference_ids": inp, "target_id": tgt, "foil_id": -1, "special_tokens_mask": [1] + [0] * T,
                         "text": tok.decode(win)})
            kept += 1
            if kept >= 1000:
                break
        stats[corpus] = dict(stream_tokens=len(ids), windows_possible=len(starts), kept=kept)
    d = OUT / "data/llamamoe"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "candidates.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (d / "build.json").write_text(json.dumps({"T_content": T, "bos": bos, "per_corpus": stats, "stdlib_files_available": n_files,
                                              "tokenizer": "data/relp_sva/tokenizer_llamamoe2_top2",
                                              "rule": "as scripts/relp_moe_p10_nocf_data.py (same seeds, windows, target rule)"}, indent=1))
    print(stats, flush=True)


def run(key, group_rows):
    import torch
    out = OUT / key
    if (out / "run_meta.json").exists() and json.loads((out / "run_meta.json").read_text()).get("status") == "complete":
        print("complete; nothing to do")
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    md = model_dir(key)
    if key.startswith("llamamoe"):
        from moetrace import relp_moe_llamamoe as LM
        m = LM.load_engine(str(md), "cuda", torch.bfloat16, rules=False)
        n_sh = getattr(m, "n_shared", m.E - json.loads((md / "config.json").read_text())["num_local_experts"])
        scale = float(json.loads((md / "config.json").read_text()).get("scale_factor", 1.0))
    else:
        from moetrace.relp_moe_stream import StreamRelP
        m = StreamRelP(str(md), "cuda", torch.bfloat16)
        n_sh, scale = 0, 1.0
    from moetrace.relp_moe_stream import Group, forward_pass
    rows = candidates(key)
    Ts = {len(r["input_ids"]) for r in rows}
    assert len(Ts) == 1, Ts
    ids = torch.tensor([r["input_ids"] for r in rows], dtype=torch.long)
    groups = [Group(f"g{i}", ids[i:i + group_rows], [r["target_id"] for r in rows[i:i + group_rows]],
                    [r["target_id"] for r in rows[i:i + group_rows]], record_route=True) for i in range(0, len(rows), group_rows)]
    S = json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "status": "running"})
    (out / "run_meta.json").write_text(S)
    forward_pass(m, groups)
    k_r = m.k - n_sh
    topi = torch.cat([torch.stack([x[0][..., :k_r] for x in g.routes], 1) for g in groups]).to(torch.int16)       # [N, L, T, k]
    topw = torch.cat([torch.stack([x[1][..., :k_r].float() for x in g.routes], 1) for g in groups]) / scale
    if n_sh:   # the shared slot is the last one and has weight 1 (exact); check
        sh = torch.cat([torch.stack([x[0][..., k_r:] for x in g.routes], 1) for g in groups])
        assert bool((sh == m.E - 1).all()), "shared slot is not the last expert"
    special = torch.tensor([r["special_tokens_mask"] for r in rows], dtype=torch.bool)
    torch.save({"topi": topi, "topw": topw.to(torch.float16), "row_ids": [r["row_id"] for r in rows],
                "corpus": [r["corpus"] for r in rows], "special": special, "n_experts_routed": int(m.E - n_sh),
                "k_routed": int(k_r)}, out / "routes.pt")
    wsum = topw.sum(-1)
    (out / "run_meta.json").write_text(json.dumps({
        "utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "status": "complete", "seconds": time.time() - t0,
        "model_dir": str(md), "rows": len(rows), "T": next(iter(Ts)), "layers": m.L, "experts_routed": int(m.E - n_sh), "k_routed": int(k_r),
        "shared_slots_dropped": int(n_sh), "scale_removed": scale,
        "weight_sum_range": [float(wsum.min()), float(wsum.max())],
        "candidates": "data/relp_p10/nocf/<model>/candidates.jsonl (X7b)" if not key.startswith("llamamoe") else
                      "results/relp_p11/moe/corpus/data/llamamoe/candidates.jsonl (X7b windows, Llama-3 tokenizer)"}, indent=1))
    print(f"{key}: {len(rows)} windows, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("build", "run"))
    ap.add_argument("--model", choices=tuple(REPO))
    ap.add_argument("--group-rows", type=int, default=500)
    a = ap.parse_args()
    if a.command == "build":
        build()
    else:
        run(a.model, a.group_rows)


if __name__ == "__main__":
    main()
