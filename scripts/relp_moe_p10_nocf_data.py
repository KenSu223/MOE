"""Phase 10 X7 (p10-gran) data: next-token windows for behaviours the routing literature studies, WITHOUT counterfactual pairs.

Corpora (one 'behaviour' = a corpus contrasted with another; no pairing at the item level):
  code   Python source of the CPython 3.13 standard library (/usr/lib/python3.13, *.py, test packages excluded), files in a
         fixed shuffled order, concatenated (Direction 3 used the same source for its code routing statistics)
  en     WMT14 newstest2014 English side (data/relp_p10/nocf/raw/wmt14, documents in order, sentences joined by a space)
  de     the German side of the same sentences
Behaviours: domain = code vs en; language = de vs en.
Per model tokenizer (the pinned SVA tokenizer files): the corpus is tokenised as one stream (no special tokens), windows of
T content tokens are cut at random offsets (seed 0, non-overlapping), the target is the next token, kept only if it contains a
letter (no whitespace / punctuation targets, so the three corpora ask for word or identifier tokens). Mixtral / OLMoE windows get
the tokenizer's BOS in front (special_tokens_mask = 1, excluded from scoring), as their SVA manifests do. foil_id = -1: the runner
appends the mean unembedding row and scores the centred logit logit(target) - mean_v logit(v).
Output: data/relp_p10/nocf/<model>/candidates.jsonl (+ build.json)."""
import argparse
import glob
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/relp_p10/nocf"
TOK = {"qwen3": "data/relp_sva/tokenizer_qwen3", "mixtral": "data/relp_sva/tokenizer_mixtral", "olmoe": "data/relp_sva/tokenizer"}
STDLIB = "/usr/lib/python3.13"
WMT = ROOT / "data/relp_p10/nocf/raw/wmt14/de-en/test-00000-of-00001.parquet"
LETTER = re.compile(r"[A-Za-zÄÖÜäöüß]")


def corpora():
    import pandas as pd
    files = sorted(f for f in glob.glob(f"{STDLIB}/**/*.py", recursive=True)
                   if "/test" not in f[len(STDLIB):] and "/idlelib/" not in f and "site-packages" not in f)
    random.Random(0).shuffle(files)
    code = []
    for f in files[:400]:
        try:
            code.append(open(f, encoding="utf-8").read())
        except (UnicodeDecodeError, OSError):
            continue
    w = pd.read_parquet(WMT).translation
    return {"code": "\n\n".join(code), "en": " ".join(x["en"] for x in w), "de": " ".join(x["de"] for x in w)}, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3", "mixtral", "olmoe"])
    ap.add_argument("--T", type=int, default=24, help="content tokens per window")
    ap.add_argument("--n", type=int, default=1000, help="candidate windows per corpus")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    texts, n_files = corpora()
    for model in a.models:
        tok = AutoTokenizer.from_pretrained(str(ROOT / TOK[model]))
        bos = [tok.bos_token_id] if model in ("mixtral", "olmoe") and tok.bos_token_id is not None else []
        rows, stats = [], {}
        for corpus, text in texts.items():
            ids = tok(text, add_special_tokens=False)["input_ids"]
            rng = random.Random(1000 + len(corpus))
            starts = list(range(0, len(ids) - a.T - 1, a.T + 1))
            rng.shuffle(starts)
            kept = 0
            for s in starts:
                win, tgt = ids[s:s + a.T], ids[s + a.T]
                if not LETTER.search(tok.decode([tgt])):
                    continue
                inp = bos + win
                rows.append({"row_id": f"{corpus}:{s}", "group_id": f"{corpus}:{s}", "corpus": corpus, "input_ids": inp,
                             "reference_ids": inp, "target_id": tgt, "foil_id": -1,
                             "special_tokens_mask": [1] * len(bos) + [0] * a.T, "text": tok.decode(win),
                             "target": tok.decode([tgt])})
                kept += 1
                if kept >= a.n:
                    break
            stats[corpus] = dict(stream_tokens=len(ids), windows_possible=len(starts), kept=kept)
        d = OUT / model
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "candidates.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump({"T_content": a.T, "bos": bos, "per_corpus": stats, "stdlib_files_available": n_files, "stdlib_files_used": 400,
                   "tokenizer": TOK[model], "wmt": str(WMT.relative_to(ROOT)), "target_rule": "contains a letter"},
                  open(d / "build.json", "w"), indent=1)
        print(model, stats, flush=True)


if __name__ == "__main__":
    main()
