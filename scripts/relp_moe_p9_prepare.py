#!/usr/bin/env python3
"""Phase 9 step 4a (docs/relp_moe_phase9_plan.md sections 6-7, agent p9-data): stage-3 manifests for the Phase-3 / Phase-6
paired-prompt tasks, in the format of scripts/relp_moe_p8_prepare.py, so that scripts/relp_moe_p8_run3.py runs them unchanged:
  --manifest-dir data/relp_p9/<model>_<task>_v1 --task <task>

Tasks = Phase-6 cells (registry data/dial/p6_conditions.json): ladder l_ioi, l_bind, l_ant, l_prop, l_ind; WinoGrande e3_e2a,
e3_a2e, e1_e2a, e1_a2e, e3p3_a2e. l_ioi of qwen3 / mixtral = the Phase-3 IOI S2 -> IO pairs (data/ioi/pairs_s2io_<proto>.parquet,
case_sets_s2io.json).
Models: qwen3 (proto qwen3), mixtral (mixtral_bos, <s> kept), qwen3_4b / mistral7b (dense; token ids of the Phase-6 pair files,
checked with the family tokenizer now and with the pinned dense tokenizer by `check-dense` once it is on disk), olmoe (no Phase-6
pairs: the Qwen3 pools re-tokenised with the OLMoE tokenizer under the Phase-6 structural rules R1 / R2 (moetrace.ext14_data.make_pair),
an own competence scan (margin >= 1 both directions) and own association probes, then the Phase-6 case-set rules).

Rows (one per direction of every pair; B -> A has clean / reference and target / foil exchanged): input_ids (clean), reference_ids
(corrupted), target_id, foil_id, special_tokens_mask, changed_positions (= positions where the ids differ = the Phase-6 str_pos),
subject_positions (= changed_positions), roles {"subject": last changed token, "final": last token}, row_id, group_id (= the item,
Phase-6 unit src_pair_id: both directions and every order / template of an item share it), plus task metadata.
Splits: discovery = the case set's discovery pairs; the case set's validation pairs -> groups shuffled with random.Random(12):
calibration = the first groups until >= min(15, max(2, n_heldout_pairs // 4)) pairs and >= 4 rows of one length, the rest halved
into validation / test by group (as stage 3). Phase-6 'pooled' cells (discovery = validation) are split by the items' fixed Phase-6
split instead. Discovery and held-out rows are ordered by a seed-12 shuffle of the pairs (both directions adjacent), so run3's
first-N-row commands (noise, freeze) see a random subset.

  cell --cell C --model M     one manifest (prints the audit; PROGRESS line with --progress)
  all [--models ...]          every cell x model; skips -> data/relp_p9/skips.json
  olmoe-candidates            CPU: OLMoE re-tokenisation of pools and association probes -> data/relp_p9/olmoe_scan/
  olmoe-scan                  GPU (through scripts/gpu_queue.sh): margins of every candidate / probe (streamed engine, bf16)
  olmoe-casesets              CPU: Phase-6 case-set rules on the OLMoE scan -> data/relp_p9/olmoe_scan/{pairs,case_sets}_<cell>.*
  check-dense                 re-derive every id of the dense manifests with the pinned dense tokenizer; fill tokenizer_sha256
                              (READY lines for the dense models are written here, with --progress)
  summary                     markdown funnel table (task x model) for data/relp_p9/README.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/relp_p9"
OSCAN = OUT / "olmoe_scan"
REG = ROOT / "data/dial/p6_conditions.json"
HUB = Path(os.environ.get("HF_HOME", "/opt/dlami/nvme/hf")) / "hub"
CELLS = ["l_ioi", "l_bind", "l_ant", "l_prop", "l_ind", "e3_e2a", "e3_a2e", "e1_e2a", "e1_a2e", "e3p3_a2e"]
WINO = ["e3_e2a", "e3_a2e", "e1_e2a", "e1_a2e", "e3p3_a2e"]
CAP, MIN_ALL = 128, 64          # Phase-6 cap per split; Phase-6 'insufficient' = < 64 pairs in discovery + validation
QWEN_TOK = ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
MISTRAL_TOK = ["config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model"]
MODELS = {
    "qwen3": dict(proto="qwen3", repo="Qwen/Qwen3-30B-A3B-Base", rev="1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9", sva="qwen3"),
    "mixtral": dict(proto="mixtral_bos", repo="mistralai/Mixtral-8x7B-v0.1", rev="fc7ac94680e38d7348cfa806e51218e6273104b0", sva="mixtral"),
    "olmoe": dict(proto=None, repo="allenai/OLMoE-1B-7B-0125", rev="9b0c1aa87e34a20052389dce1f0cf01da783f654", sva="olmoe"),
    "qwen3_4b": dict(proto="qwen3_4b", repo="Qwen/Qwen3-4B-Base", rev="906bfd4b4dc7f14ee4320094d8b41684abff8539", sva=None,
                     family_model="qwen3", tok_files=QWEN_TOK, check_files=QWEN_TOK[:3]),
    "mistral7b": dict(proto="mistral7b_bos", repo="mistralai/Mistral-7B-v0.1", rev="27d67f1b5f57dc0953326b2601d68371d40ea8da", sva=None,
                      family_model="mixtral", tok_files=MISTRAL_TOK, check_files=MISTRAL_TOK),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snapshot(model):
    m = MODELS[model]
    return HUB / f"models--{m['repo'].replace('/', '--')}" / "snapshots" / m["rev"]


def snapshot_ready(model):
    s = snapshot(model)
    return all((s / f).exists() for f in (MODELS[model].get("tok_files") or ["config.json", "tokenizer_config.json"]))


_TOK = {}


def tokenizer(model):
    """Tokenizer of the pinned snapshot; for the MoE models its files must equal the SVA manifest's sha256."""
    if model not in _TOK:
        from transformers import AutoTokenizer
        s = snapshot(model)
        sva = MODELS[model]["sva"]
        if sva:
            man = json.loads((ROOT / f"data/relp_sva/{sva}_paper_v1/manifest.json").read_text())
            for n, h in man["model"]["tokenizer_sha256"].items():
                assert sha(s / n) == h, ("pinned snapshot differs from the SVA manifest", model, n)
        _TOK[model] = AutoTokenizer.from_pretrained(str(s))
    return _TOK[model]


def cont(tok, ids, prompt, ans):
    """Phase-6 rule (moetrace.data._single_token_continuation): tok(prompt + ' ' + ans) = ids + exactly one token."""
    full = tok(prompt + " " + ans, add_special_tokens=True)["input_ids"]
    if len(full) != len(ids) + 1 or full[: len(ids)] != ids:
        return None
    return int(full[-1])


def jl(x):
    return [int(v) for v in (json.loads(x) if isinstance(x, str) else x)]


def progress(line):
    with open(ROOT / "logs/PROGRESS.md", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} [p9-data] {line}\n")


# ---------------------------------------------------------------------------------------------------------------------
# sources: one normalised pair table per (cell, model) + the case set's discovery / held-out pairs
# ---------------------------------------------------------------------------------------------------------------------
def case_label(cell, r):
    if cell == "l_ioi":
        return str(r.get("template_type"))
    if cell in ("l_bind", "l_ind"):
        return f"o{int(r['order'])}"
    if cell == "l_ant":
        return f"t{int(float(r['template']))}"
    if cell == "l_prop":
        return str(r.get("relation"))
    nm = r.get("names")
    nm = nm == "True" if isinstance(nm, str) else bool(nm)
    return ("names" if nm else "objects") + f"|o{int(r['order'])}"


def normalise(cell, p):
    """Standard columns: pair_idx, pair_id, group, prompt_a/b, ids_a/b (lists), str_pos (list), trig_a/b, answer_a/b, case, order,
    split_fixed, d_clean_a / d_clean_b (scan margins in A's orientation: logit(trig_a) - logit(trig_b) on A / on B)."""
    import pandas as pd
    p = p.copy()
    if "answer_a" not in p:            # Phase-3 IOI: A's answer = IO, B's answer = S
        p["answer_a"], p["answer_b"] = p.io, p.s
    if "src_pair_id" not in p:
        p["src_pair_id"] = p.pair_id
    if "order" not in p:
        p["order"] = 1
    rec = pd.DataFrame({"pair_idx": p.pidx.astype(int).values, "pair_id": p.pair_id.values, "group": p.src_pair_id.values,
                        "prompt_a": p.prompt_a.values, "prompt_b": p.prompt_b.values,
                        "ids_a": [jl(x) for x in p.ids_a], "ids_b": [jl(x) for x in p.ids_b],
                        "str_pos": [jl(x) for x in (p.str_pos if "str_pos" in p else p.opt_pos)],
                        "trig_a": p.trig_a.astype(int).values, "trig_b": p.trig_b.astype(int).values,
                        "answer_a": p.answer_a.astype(str).values, "answer_b": p.answer_b.astype(str).values,
                        "case": [case_label(cell, r) for r in p.to_dict("records")], "order": p.order.astype(int).values,
                        "split_fixed": p.split.values if "split" in p else None,
                        "d_clean_a": p.d_clean_a.astype(float).values if "d_clean_a" in p else float("nan"),
                        "d_clean_b": p.d_clean_b.astype(float).values if "d_clean_b" in p else float("nan")})
    assert rec.pair_idx.is_unique and rec.pair_id.is_unique, cell
    return rec.set_index("pair_idx", drop=False)


def source(cell, model, reg):
    """-> (pairs table, discovery pair_idx, held-out pair_idx, info) or (None, reason)."""
    import pandas as pd
    info = {}
    if model == "olmoe":
        pf, csf = OSCAN / f"pairs_{cell}.parquet", OSCAN / f"case_sets_{cell}.json"
        if not csf.exists():
            return None, "no OLMoE case set (olmoe-casesets not run, or the cell is insufficient)"
        cs = json.loads(csf.read_text())
        if cs.get("insufficient"):
            return None, f"OLMoE insufficient: {cs['insufficient']}"
        p = pd.read_parquet(pf)
    else:
        proto = MODELS[model]["proto"]
        ent = reg["conditions"][cell].get(proto)
        if ent is None:
            return None, f"no registry entry {cell}/{proto}"
        if ent.get("behaviour_only") or ent.get("insufficient"):
            return None, (f"registry {cell}/{proto}: behaviour_only={ent.get('behaviour_only')}, insufficient={ent.get('insufficient')} "
                          f"(split sizes {ent.get('split_sizes')})")
        if cell == "l_ioi" and not ent.get("pair_file"):
            pf, csf = ROOT / f"data/ioi/pairs_s2io_{proto}.parquet", ROOT / "data/ioi/case_sets_s2io.json"
            p = pd.read_parquet(pf)
            sc = pd.read_parquet(ROOT / f"results/ioi_{proto}/scan_pairs.parquet", columns=["pair_id", "d_clean", "d_s2io"])
            p = p.merge(sc.rename(columns={"d_clean": "d_clean_a", "d_s2io": "d_clean_b"}), on="pair_id", how="left")
            info["scan"] = f"results/ioi_{proto}/scan_pairs.parquet (d_clean, d_s2io)"
        else:
            pf, csf = ROOT / ent["pair_file"], ROOT / ent["case_sets"]
            p = pd.read_parquet(pf)
        cs = json.loads(csf.read_text())
    pio = cs["pair_idx_of"]
    p = p[p.pair_id.isin(pio)].copy()
    p["pidx"] = p.pair_id.map(pio).astype(int)
    t = normalise(cell, p)
    disc, val = [int(i) for i in cs["pairs"]["discovery"]], [int(i) for i in cs["pairs"]["validation"]]
    for k, v in (("discovery", disc), ("validation", val)):
        assert sorted(cs["directed"][k]) == sorted(2 * i + d for i in v for d in (0, 1)), ("directed set is not both directions", cell, k)
        assert set(v) <= set(t.index), (cell, k, "pairs missing from the pair file")
    info.update(pair_file=str(Path(pf).relative_to(ROOT)), case_sets=str(Path(csf).relative_to(ROOT)),
                source_sha256={Path(pf).name: sha(pf), Path(csf).name: sha(csf)}, case_set_pairs={"discovery": len(disc), "validation": len(val)})
    if set(disc) & set(val):
        assert set(disc) == set(val), (cell, model, "partial overlap of discovery and validation")
        fx = t.loc[disc, "split_fixed"]
        assert fx.notna().all(), (cell, model, "pooled cell without a fixed split")
        info["pooled"] = (f"Phase-6 pooled cell (discovery = validation = {len(disc)} pairs); split here by the items' fixed Phase-6 "
                          f"split: {int((fx == 'discovery').sum())} discovery / {int((fx == 'validation').sum())} held-out pairs")
        disc, val = sorted(fx[fx == "discovery"].index), sorted(fx[fx == "validation"].index)
    g_d, g_v = set(t.loc[disc, "group"]), set(t.loc[val, "group"])
    assert not (g_d & g_v), (cell, model, "an item is in discovery and held-out")
    return (t, disc, val, info), None


# ---------------------------------------------------------------------------------------------------------------------
# rows, checks, splits, manifest
# ---------------------------------------------------------------------------------------------------------------------
def check_pair(tok, r):
    """Re-derive ids, answers and changed positions with tok; returns (masks A / B, list of failures)."""
    bad = []
    ea = tok(r.prompt_a, add_special_tokens=True, return_special_tokens_mask=True)
    eb = tok(r.prompt_b, add_special_tokens=True, return_special_tokens_mask=True)
    if list(ea["input_ids"]) != r.ids_a or list(eb["input_ids"]) != r.ids_b:
        bad.append("ids")
    if (cont(tok, r.ids_a, r.prompt_a, r.answer_a), cont(tok, r.ids_b, r.prompt_b, r.answer_b)) != (r.trig_a, r.trig_b):
        bad.append("answer_ids")
    if (cont(tok, r.ids_a, r.prompt_a, r.answer_b), cont(tok, r.ids_b, r.prompt_b, r.answer_a)) != (r.trig_b, r.trig_a):
        bad.append("answer_ids_cross")
    T = len(r.ids_a)
    changed = [i for i, (x, y) in enumerate(zip(r.ids_a, r.ids_b)) if x != y]
    if len(r.ids_b) != T or changed != sorted(r.str_pos) or not changed or changed[-1] >= T - 1 or r.trig_a == r.trig_b:
        bad.append("structure")
    if list(ea["special_tokens_mask"]) != list(eb["special_tokens_mask"]):
        bad.append("special_mask")
    return list(ea["special_tokens_mask"]), bad


def rows_of_pair(task, model, r, mask):
    changed = sorted(r.str_pos)
    T = len(r.ids_a)
    out = []
    for d in (0, 1):
        if d == 0:
            ids, ref, tg, fo, pc, pr, ac, ar, mc, mr = (r.ids_a, r.ids_b, r.trig_a, r.trig_b, r.prompt_a, r.prompt_b, r.answer_a,
                                                        r.answer_b, r.d_clean_a, r.d_clean_b)
        else:
            ids, ref, tg, fo, pc, pr, ac, ar, mc, mr = (r.ids_b, r.ids_a, r.trig_b, r.trig_a, r.prompt_b, r.prompt_a, r.answer_b,
                                                        r.answer_a, -r.d_clean_b, -r.d_clean_a)
        out.append({"clean_prefix": pc, "patch_prefix": pr, "clean_answer": " " + ac, "patch_answer": " " + ar, "case": r.case,
                    "row_id": f"{task}:{r.pair_id}:{'AB'[d]}>{'BA'[d]}", "group_id": str(r.group),
                    "input_ids": list(ids), "reference_ids": list(ref), "target_id": int(tg), "foil_id": int(fo),
                    "special_tokens_mask": mask, "changed_positions": changed, "subject_positions": changed,
                    "roles": {"subject": changed[-1], "final": T - 1},
                    "task": task, "pair_id": r.pair_id, "pair_idx": int(r.pair_idx), "direction": d, "order": int(r.order),
                    "split_phase6": None if r.split_fixed is None or r.split_fixed != r.split_fixed else str(r.split_fixed),
                    "scan_margin_clean": None if mc != mc else float(mc), "scan_margin_reference": None if mr != mr else float(mr)})
    return out


def split_heldout(t, val):
    """Stage-3 semantics on groups (items): seed-12 shuffle; calibration, then the rest halved into validation / test."""
    groups = sorted(set(t.loc[val, "group"]), key=lambda g: min(t.index[t.group == g]))
    random.Random(12).shuffle(groups)
    gp = {g: sorted(i for i in val if t.at[i, "group"] == g) for g in groups}
    need = min(15, max(2, len(val) // 4))
    cal, j = [], 0
    while j < len(groups):
        npairs = sum(len(gp[g]) for g in cal)
        lens = Counter(len(t.at[i, "ids_a"]) for g in cal for i in gp[g])
        if npairs >= need and lens and max(lens.values()) >= 2:      # >= 2 pairs = 4 rows of one length (verify gate)
            break
        cal.append(groups[j])
        j += 1
    rest = groups[j:]
    v, te = rest[: len(rest) // 2], rest[len(rest) // 2:]
    return {"calibration": [i for g in cal for i in gp[g]], "validation": [i for g in v for i in gp[g]],
            "test": [i for g in te for i in gp[g]]}, need


def model_block(model):
    """(model dict, tokenizer_sha256 dict | None) for the manifest."""
    m = MODELS[model]
    if m["sva"]:
        sva = json.loads((ROOT / f"data/relp_sva/{m['sva']}_paper_v1/manifest.json").read_text())
        return sva["model"], sva["tokenizer_sha256"]
    s = snapshot(model)
    blk = {"repository": m["repo"], "revision": m["rev"], "tokenizer_files": m["tok_files"]}
    if snapshot_ready(model):
        blk["tokenizer_sha256"] = {n: sha(s / n) for n in m["tok_files"] if (s / n).exists()}
        return blk, {n: blk["tokenizer_sha256"][n] for n in m["check_files"] if n in blk["tokenizer_sha256"]}
    blk["tokenizer_sha256"] = None
    return blk, None


def write_manifest(model, task, splits, extra):
    """As relp_moe_p8_prepare.write_manifest (calibration starts with 4 rows of its modal length; disjoint groups); out dir
    data/relp_p9/<model>_<task>_v1."""
    cal = splits["calibration"]
    lens = Counter(len(r["input_ids"]) for r in cal)
    modal = max(lens, key=lambda k: (lens[k], -k))
    first = [r for r in cal if len(r["input_ids"]) == modal][:4]
    assert len(first) == 4, "need 4 calibration rows of one length"
    splits["calibration"] = first + [r for r in cal if r not in first]
    d = OUT / f"{model}_{task}_v1"
    (d / task).mkdir(parents=True, exist_ok=True)
    files, audit = {}, {}
    for sp, rows in splits.items():
        assert len({r["row_id"] for r in rows}) == len(rows), (sp, "duplicate row ids")
        f = d / task / f"{sp}.jsonl"
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        files[sp] = sha(f)
        span = [len(r["input_ids"]) - min(r["changed_positions"]) for r in rows]
        audit[sp] = {"rows": len(rows), "groups": len({r["group_id"] for r in rows}), "pairs": len({r["pair_id"] for r in rows}),
                     "lengths": dict(sorted(Counter(len(r["input_ids"]) for r in rows).items())),
                     "positions_first_change_to_final": {"mean": round(sum(span) / len(span), 2), "max": max(span)},
                     "cases": dict(sorted(Counter(r["case"] for r in rows).items()))}
        # run3 reads the special-token mask of a bucket's first row for every row of the bucket
        by_len = {}
        for r in rows:
            by_len.setdefault(len(r["input_ids"]), set()).add(tuple(r["special_tokens_mask"]))
        assert all(len(v) == 1 for v in by_len.values()), (sp, "special-token masks differ within a length bucket")
    for a, b in (("discovery", "calibration"), ("discovery", "validation"), ("discovery", "test"), ("validation", "test"),
                 ("calibration", "validation"), ("calibration", "test")):
        assert not ({r["group_id"] for r in splits[a]} & {r["group_id"] for r in splits[b]}), (a, b)
    blk, chk = model_block(model)
    man = {"schema": 1, "profile": "p9", "seed": 12, "model": blk, "tokenizer_sha256": chk,
           "source_revision": extra.pop("source_revision"), "tokenization": "raw prefix, add_special_tokens=True, no chat template, no padding",
           "roles": {"subject": "last changed token (the swapped word; one token in every row)", "final": "last token"},
           "prepare_script_sha256": sha(__file__), "tasks": {task: {"task": task, "files_sha256": files, "audit": audit, **extra}}}
    (d / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    return d, audit


def build_cell(cell, model, reg, quiet=False):
    """-> (row counts per split, None) or (None, skip reason)."""
    src, why = source(cell, model, reg)
    if src is None:
        return None, why
    t, disc, val, info = src
    m = MODELS[model]
    if m["sva"] is None and not snapshot_ready(model):
        tok_model, check = m["family_model"], f"family tokenizer {m['family_model']} (pinned dense tokenizer pending: check-dense)"
    else:
        tok_model, check = model, "pinned tokenizer of this model"
    tok = tokenizer(tok_model)
    masks, fails = {}, Counter()
    for r in t.loc[sorted(set(disc) | set(val))].itertuples():
        masks[r.pair_idx], bad = check_pair(tok, r)
        fails.update(bad)
    assert not fails, (cell, model, dict(fails))
    order = sorted(set(disc) | set(val))
    random.Random(12).shuffle(order)
    rank = {i: k for k, i in enumerate(order)}
    held, need = split_heldout(t, val)
    sets = {"discovery": sorted(disc, key=rank.get), **{k: sorted(v, key=rank.get) for k, v in held.items()}}
    splits = {k: [row for i in v for row in rows_of_pair(cell, model, t.loc[i], masks[i])] for k, v in sets.items()}
    for k in ("validation", "test"):
        if not splits[k]:
            return None, f"empty {k} split after calibration ({len(val)} held-out pairs)"
    extra = {"source_revision": f"{info['pair_file']} + {info['case_sets']}", "source": info,
             "ids_checked_with": check, "id_check_failures": 0,
             "split_rule": (f"discovery = case-set discovery pairs; held-out pairs -> groups (items) shuffled with random.Random(12): "
                            f"calibration until >= {need} pairs and 4 rows of one length, rest halved into validation / test"),
             "group_id": "item (Phase-6 src_pair_id; Phase-3 IOI: pair_id)", "selection_uses_model_outputs": True}
    if model == "olmoe":
        extra["olmoe_funnel"] = json.loads((OSCAN / f"case_sets_{cell}.json").read_text())["funnel"]
    d, audit = write_manifest(model, cell, splits, extra)
    n = {k: audit[k]["rows"] for k in ("discovery", "calibration", "validation", "test")}
    if not quiet:
        print(json.dumps({"manifest": str(d.relative_to(ROOT)), "rows": n, "pooled": info.get("pooled"), "ids_checked_with": check}))
    return n, None


# ---------------------------------------------------------------------------------------------------------------------
# OLMoE: re-tokenisation, scan, case sets
# ---------------------------------------------------------------------------------------------------------------------
def olmoe_pool(cell):
    """The Qwen3 pool of the cell (every pair scanned for Qwen3 in Phase 6; l_ioi: the Phase-6 l_ioi build of the Phase-3 items)."""
    import pandas as pd
    if cell == "l_ioi":
        return pd.read_parquet(ROOT / "data/dial/build/l_ioi_qwen.parquet"), "data/dial/build/l_ioi_qwen.parquet"
    f = f"data/dial/pairs_{cell}_qwen3.parquet"
    return pd.read_parquet(ROOT / f), f


def olmoe_candidates():
    import pandas as pd
    from moetrace import ext14_data as X
    tok = tokenizer("olmoe")
    OSCAN.mkdir(parents=True, exist_ok=True)
    keep_cols = ["pair_id", "pair_idx", "src_pair_id", "order", "split", "rank", "names", "core776", "word_a", "word_b", "ans_a", "ans_b",
                 "template", "relation", "template_type", "answer_a", "answer_b", "prompt_a", "prompt_b"]
    recs, funnel, srcs = [], {}, {}
    for cell in CELLS:
        p, f = olmoe_pool(cell)
        srcs[cell] = {"file": f, "sha256": sha(ROOT / f)}
        why = Counter()
        for r in p.to_dict("records"):
            pr, w = X.make_pair(tok, True, X.Text().add(r["prompt_a"]), X.Text().add(r["prompt_b"]), str(r["answer_a"]), str(r["answer_b"]), 1)
            why[w] += 1
            rec = {"cell": cell, **{c: r.get(c) for c in keep_cols if c in r}, "why": w, "ok": pr is not None}
            if pr is not None:
                rec.update(ids_a=pr["ids_a"], ids_b=pr["ids_b"], str_pos=pr["str_pos"], trig_a=pr["trig_a"], trig_b=pr["trig_b"],
                           n_tokens=pr["n_tokens"])
            recs.append(rec)
        funnel[cell] = {"pool_pairs": len(p), "pool_items": int(p.src_pair_id.nunique()), "structural": dict(why)}
        print(cell, funnel[cell], flush=True)
    c = pd.DataFrame(recs)
    for col in ("template", "relation", "template_type", "names", "core776", "rank", "word_a", "word_b", "ans_a", "ans_b"):
        if col in c:
            c[col] = c[col].astype(object).where(c[col].notna(), None).astype(str)
    c.to_parquet(OSCAN / "candidates.parquet", index=False)
    # association probes (Phase-5 v1 / v2, the Stage-2 'full' specs) for every WinoGrande key of a structurally valid pair
    w = c[c.cell.isin(WINO) & c.ok]
    keys = {X.probe_key(n == "True", str(a).lower(), str(b).lower(), x, y) for n, a, b, x, y in zip(w.names, w.word_a, w.word_b, w.ans_a, w.ans_b)}
    sp = pd.read_parquet(ROOT / "data/dial/build/probe_specs_full_qwen.parquet")
    sp = sp[sp.key.isin(keys)].copy()
    pr, pwhy = [], Counter()
    for r in sp.itertuples():
        k = json.loads(r.key)
        ids = tok(r.prompt, add_special_tokens=True)["input_ids"]
        ea, eb = cont(tok, ids, r.prompt, k[3]), cont(tok, ids, r.prompt, k[4])
        ok = ea is not None and eb is not None and ea != eb
        pwhy["ok" if ok else "entity_not_single_token"] += 1
        pr.append({"key": r.key, "src": r.src, "version": r.version, "slot": r.slot, "prompt": r.prompt, "ids": json.dumps(ids),
                   "ea": ea if ok else -1, "eb": eb if ok else -1, "ok": ok})
    pdf = pd.DataFrame(pr)
    pdf.to_parquet(OSCAN / "probes.parquet", index=False)
    meta = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tokenizer": str(snapshot("olmoe")), "sources": srcs,
            "probe_specs": {"file": "data/dial/build/probe_specs_full_qwen.parquet", "sha256": sha(ROOT / "data/dial/build/probe_specs_full_qwen.parquet")},
            "rules": "moetrace.ext14_data.make_pair (R1 single-token answers after both prompts, answer id independent of the prompt, "
                     "different answers; R2 equal length, exactly 1 differing token, not the final token), add_special_tokens=True",
            "funnel": funnel, "probes": {"keys": len(keys), "rows": len(pdf), **dict(pwhy)}, "script_sha256": sha(__file__)}
    (OSCAN / "candidates_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta["probes"]), "candidates:", int(c.ok.sum()), "of", len(c))


def olmoe_scan(max_tokens, chunk, smoke=0):
    """Final-position Delta = logit(trig_a) - logit(trig_b) (probes: logit(ea) - logit(eb)) and top-1 for every prompt.
    smoke > 0: first `smoke` pairs and probes only, outputs prefixed smoke_."""
    import numpy as np
    import pandas as pd
    import torch
    from moetrace.relp_moe_stream import Group, StreamRelP, forward_pass
    t0 = time.time()
    c = pd.read_parquet(OSCAN / "candidates.parquet")
    c = c[c.ok].reset_index(drop=True)
    pr = pd.read_parquet(OSCAN / "probes.parquet")
    pr = pr[pr.ok].reset_index(drop=True)
    pre = ""
    if smoke:
        c, pr, pre = c.head(smoke), pr.head(smoke), "smoke_"
    items = []          # (kind, index, ab, ids, target, foil)
    for i, r in enumerate(c.itertuples()):
        items.append(("pair", i, 0, jl(r.ids_a), int(r.trig_a), int(r.trig_b)))
        items.append(("pair", i, 1, jl(r.ids_b), int(r.trig_a), int(r.trig_b)))
    for i, r in enumerate(pr.itertuples()):
        items.append(("probe", i, 0, jl(r.ids), int(r.ea), int(r.eb)))
    m = StreamRelP(str(snapshot("olmoe")), device="cuda", dtype=torch.bfloat16)
    WU = m.W_U.float()
    bk = {}
    for j, it in enumerate(items):
        bk.setdefault(len(it[3]), []).append(j)
    groups = []
    for T, idx in sorted(bk.items()):
        for c0 in range(0, len(idx), chunk):
            groups.append((T, idx[c0:c0 + chunk]))
    delta, top1 = np.full(len(items), np.nan), np.full(len(items), -1, dtype=np.int64)
    calls, cur, tok_n = [], [], 0
    for T, idx in groups:
        if cur and tok_n + T * len(idx) > max_tokens:
            calls.append(cur)
            cur, tok_n = [], 0
        cur.append((T, idx))
        tok_n += T * len(idx)
    if cur:
        calls.append(cur)
    for ci, call in enumerate(calls):
        gs = [Group(f"g{k}", torch.tensor([items[j][3] for j in idx]), [items[j][4] for j in idx], [items[j][5] for j in idx])
              for k, (T, idx) in enumerate(call)]
        forward_pass(m, gs)
        for g, (T, idx) in zip(gs, call):
            delta[idx] = g.delta.float().cpu().numpy()
            normed = m.rms(g.h[:, -1:], m.final_norm)[:, 0].float()
            top1[idx] = (normed @ WU.t()).argmax(-1).cpu().numpy()
            g.h = None
        del gs
        torch.cuda.empty_cache()
        print(f"pass {ci + 1}/{len(calls)}: {sum(len(i) for _, i in call)} prompts ({time.time() - t0:.0f}s)", flush=True)
    kind = np.array([it[0] for it in items])
    pi = np.array([it[1] for it in items])
    ab = np.array([it[2] for it in items])
    sel = kind == "pair"
    da, db = np.full(len(c), np.nan), np.full(len(c), np.nan)
    ta, tb = np.full(len(c), -1), np.full(len(c), -1)
    da[pi[sel & (ab == 0)]], db[pi[sel & (ab == 1)]] = delta[sel & (ab == 0)], delta[sel & (ab == 1)]
    ta[pi[sel & (ab == 0)]], tb[pi[sel & (ab == 1)]] = top1[sel & (ab == 0)], top1[sel & (ab == 1)]
    sp = pd.DataFrame({"cell": c.cell, "pair_id": c.pair_id, "d_clean_a": da, "d_clean_b": db, "top1_a": ta, "top1_b": tb})
    sp.to_parquet(OSCAN / f"{pre}scan_pairs.parquet", index=False)
    sq = pr[["key", "src", "version", "slot"]].copy()
    sq["delta"], sq["top1"] = delta[kind == "probe"], top1[kind == "probe"]
    sq.to_parquet(OSCAN / f"{pre}scan_probes.parquet", index=False)
    meta = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": "complete", "seconds": round(time.time() - t0, 1),
            "model_dir": str(snapshot("olmoe")), "dtype": "bfloat16", "engine": "moetrace.relp_moe_stream.StreamRelP forward_pass",
            "engine_sha256": sha(ROOT / "moetrace/relp_moe_stream.py"), "torch": torch.__version__,
            "prompts": len(items), "pairs": len(c), "probes": len(pr), "passes": len(calls), "max_tokens": max_tokens, "chunk": chunk,
            "candidates_sha256": sha(OSCAN / "candidates.parquet"), "probes_sha256": sha(OSCAN / "probes.parquet"),
            "metric": "logit(trig_a) - logit(trig_b) at the final position (fp32 readout of the bf16 residual), top-1 over the vocabulary",
            "command": sys.argv, "script_sha256": sha(__file__)}
    (OSCAN / f"{pre}scan_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("seconds", "prompts", "pairs", "probes", "passes")}))


def item_pass(df, col="margin"):
    """As scripts/ext14_casesets.item_pass: an item passes if every built pair passes (two-order frames: both orders built)."""
    g = df.groupby("src_pair_id")
    ok = g[col].all()
    if "order" in df and df.order.nunique() > 1:
        ok &= g.order.nunique() == g.order.nunique().max()
    return ok


def select(df, ok_items, prio, asc):
    """As scripts/ext14_casesets.select: items in priority order per fixed split until CAP pairs."""
    sp = {}
    for split in ("discovery", "validation"):
        sub = df[(df.split == split) & df.src_pair_id.isin(ok_items)]
        items = sub.drop_duplicates("src_pair_id").sort_values(prio, ascending=asc).src_pair_id.tolist()
        per = sub.groupby("src_pair_id").size()
        take, n = [], 0
        for k in items:
            if n + per[k] > CAP:
                break
            take.append(k)
            n += per[k]
        sp[split] = sorted(int(i) for i in sub[sub.src_pair_id.isin(take)].pair_idx)
    return sp


def olmoe_casesets():
    import numpy as np
    import pandas as pd
    from moetrace import ext13_p5 as P5
    from moetrace import ext14_data as X
    c = pd.read_parquet(OSCAN / "candidates.parquet")
    sc = pd.read_parquet(OSCAN / "scan_pairs.parquet")
    c = c.merge(sc, on=["cell", "pair_id"], how="left")
    c["pair_idx"] = c.pair_idx.astype(int)
    c["order"] = c.order.astype(int)
    c["rank"] = pd.to_numeric(c["rank"], errors="coerce")
    c["margin"] = c.ok & (c.d_clean_a >= 1.0) & (c.d_clean_b <= -1.0)
    c["reverse_margin"] = c.ok & (c.d_clean_a <= -1.0) & (c.d_clean_b >= 1.0)
    c["top1_both"] = c.ok & (c.top1_a == c.trig_a) & (c.top1_b == c.trig_b)
    # probe values: mean Delta per (key, version, trigger) as scripts/ext14_scan.py --part probes
    pq = pd.read_parquet(OSCAN / "scan_probes.parquet")
    pq["trig"] = pq.slot.str[0]
    g = pq.groupby(["key", "version", "trig"]).delta.mean().unstack(["version", "trig"])
    g.columns = [f"{v}_{t}" for v, t in g.columns]
    vals = {k: tuple(float(r.get(cn, np.nan)) for cn in ("v1_a", "v1_b", "v2_a", "v2_b")) for k, r in g.to_dict("index").items()}
    keyf = lambda d: [X.probe_key(n == "True", str(a).lower(), str(b).lower(), x, y) for n, a, b, x, y in zip(d.names, d.word_a, d.word_b, d.ans_a, d.ans_b)]
    # responding probes: Stage-2 rule of scripts/ext14_casesets.probe_R (>= 10 % of the trigger probes of the passing e3_a2e / e3p3_a2e
    # items reach |probe| >= 1; none -> both, flagged)
    keys = set()
    for cell in ("e3_a2e", "e3p3_a2e"):
        s = c[(c.cell == cell) & c.ok]
        ok = item_pass(s)
        keys |= set(keyf(s[s.src_pair_id.isin(ok[ok].index)]))
    frac = {}
    for i, v in ((0, "v1"), (2, "v2")):
        x = np.array([vals[k][i:i + 2] for k in keys if k in vals], dtype=float).ravel()
        x = x[np.isfinite(x)]
        frac[v] = float((np.abs(x) >= 1).mean()) if len(x) else 0.0
    R = [v for v in ("v1", "v2") if frac[v] >= P5.RESPOND_FRAC] or ["v1", "v2"]
    probeR = {"R": R, "frac_ge1": frac, "n_keys": len(keys), "flag_none_responds": not any(frac[v] >= P5.RESPOND_FRAC for v in frac)}
    # n_pass_dialE over the five WinoGrande cells built here (Phase 6 counted nine Dial-E cells)
    npass = Counter()
    for cell in WINO:
        s = c[(c.cell == cell) & c.ok]
        for k, v in item_pass(s).items():
            npass[k] += int(v)
    summary = {}
    for cell in CELLS:
        s = c[(c.cell == cell) & c.ok].copy()
        ok = item_pass(s)
        ok_items = set(ok[ok].index)
        n_pass_all = len(ok_items)
        # preferred = items of Qwen3's case set for the cell (OLMoE's counterpart; maximises shared items)
        if cell == "l_ioi":
            q = json.loads((ROOT / "data/ioi/case_sets_s2io.json").read_text())
            inv = {v: k for k, v in q["pair_idx_of"].items()}
            pref = {inv[i] for k in ("discovery", "validation") for i in q["pairs"][k]}
        else:
            q = json.loads((ROOT / f"data/dial/case_sets_{cell}_qwen3.json").read_text())
            qp = pd.read_parquet(ROOT / f"data/dial/pairs_{cell}_qwen3.parquet", columns=["pair_idx", "src_pair_id"])
            pref = set(qp[qp.pair_idx.isin(set(q["pairs"]["discovery"]) | set(q["pairs"]["validation"]))].src_pair_id)
        s["preferred"] = s.src_pair_id.isin(pref)
        oth = ROOT / f"data/dial/build/{cell}_mistral.parquet"
        s["both_fams"] = s.pair_id.isin(set(pd.read_parquet(oth, columns=["pair_id"]).pair_id)) if oth.exists() else False
        strata = None
        if cell in WINO:
            arr = np.array([vals.get(k, (np.nan,) * 4) for k in keyf(s)], dtype=float).reshape(len(s), 4)
            s["probe_v1_a"], s["probe_v1_b"], s["probe_v2_a"], s["probe_v2_b"] = arr.T
            s["stratum_assoc"] = [P5.assoc_stratum({"v1": (r[0], r[1]), "v2": (r[2], r[3])}, R) for r in arr]
            strata = {str(k): int(v) for k, v in s.drop_duplicates("src_pair_id").stratum_assoc.value_counts().items()}
            ok_items &= set(s[s.stratum_assoc == "neutral"].src_pair_id)
            s["n_pass_dialE"] = s.src_pair_id.map(npass).fillna(0).astype(int)
            s["is_core"] = s.core776 == "True"
            prio, asc = ["preferred", "is_core", "n_pass_dialE", "both_fams", "rank"], [False, False, False, False, True]
        else:
            prio, asc = ["preferred", "both_fams", "rank"], [False, False, True]
        sp = select(s, ok_items, prio, asc)
        n_val, n_all = len(sp["validation"]), len(sp["discovery"]) + len(sp["validation"])
        insufficient = (f"{n_all} pairs in discovery + validation < {MIN_ALL} (Phase-6 rule)" if n_all < MIN_ALL else
                        (f"no discovery or no validation pairs ({len(sp['discovery'])} / {n_val})" if not sp["discovery"] or not sp["validation"] else None))
        allc = c[c.cell == cell]
        funnel = {"pool_pairs": int(len(allc)), "pool_items": int(allc.src_pair_id.nunique()), "structural_ok_pairs": int(allc.ok.sum()),
                  "structural_reasons": {str(k): int(v) for k, v in allc.why.value_counts().items()},
                  "margin_pairs": int(s.margin.sum()), "items_pass_margin": n_pass_all, "assoc_strata_items": strata,
                  "items_pass_used": len(ok_items), "selected_pairs": {"discovery": len(sp["discovery"]), "validation": n_val},
                  "selected_preferred_pairs": int(s[s.pair_idx.isin(sp["discovery"] + sp["validation"])].preferred.sum()),
                  "margin_rate_pairs": round(float(s.margin.mean()), 4) if len(s) else None,
                  "top1_rate_selected": round(float(s[s.pair_idx.isin(sp["discovery"] + sp["validation"])].top1_both.mean()), 4) if n_all else None,
                  "small_validation": n_val < MIN_ALL, "priority": prio, "probe_R": probeR if cell in WINO else None}
        s.to_parquet(OSCAN / f"pairs_{cell}.parquet", index=False)
        cs = {"note": f"p9-data OLMoE case set {cell}: Phase-6 rules (item passes margin >= 1 both directions in every built pair; WinoGrande "
                      "cells association-neutral by OLMoE's own probes; fixed item split; cap 128 pairs per split, priority " + str(prio) + ")",
              "pair_idx_of": {p_: int(i) for p_, i in zip(s.pair_id, s.pair_idx)}, "pairs": sp,
              "directed": {k: [2 * int(i) + d for i in v for d in (0, 1)] for k, v in sp.items()}, "funnel": funnel, "insufficient": insufficient}
        (OSCAN / f"case_sets_{cell}.json").write_text(json.dumps(cs, indent=1) + "\n")
        summary[cell] = {k: funnel[k] for k in ("structural_ok_pairs", "margin_pairs", "items_pass_margin", "items_pass_used", "selected_pairs")}
        summary[cell]["insufficient"] = insufficient
        print(cell, json.dumps(summary[cell]), flush=True)
    (OSCAN / "casesets_summary.json").write_text(json.dumps({"probe_R": probeR, "cells": summary}, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# dense: check against the pinned dense tokenizer
# ---------------------------------------------------------------------------------------------------------------------
def check_dense(models, prog=False):
    from moetrace import relp_sva as S
    out = {}
    for model in models:
        if not snapshot_ready(model):
            out[model] = f"pending: {snapshot(model)} not on disk"
            continue
        tok = tokenizer(model)
        res = {}
        for cell in CELLS:
            d = OUT / f"{model}_{cell}_v1"
            if not (d / "manifest.json").exists():
                continue
            man = json.loads((d / "manifest.json").read_text())
            n = bad = 0
            for sp in man["tasks"][cell]["files_sha256"]:
                _, rows = S.read_split(d, cell, sp)
                for r in rows:
                    n += 1
                    e = tok(r["clean_prefix"], add_special_tokens=True, return_special_tokens_mask=True)
                    ok = (list(e["input_ids"]) == r["input_ids"] and list(e["special_tokens_mask"]) == r["special_tokens_mask"]
                          and tok(r["patch_prefix"], add_special_tokens=True)["input_ids"] == r["reference_ids"]
                          and cont(tok, r["input_ids"], r["clean_prefix"], r["clean_answer"][1:]) == r["target_id"]
                          and cont(tok, r["reference_ids"], r["patch_prefix"], r["patch_answer"][1:]) == r["foil_id"])
                    bad += not ok
            res[cell] = {"rows": n, "mismatches": bad}
            if bad == 0:
                if prog:
                    au = man["tasks"][cell]["audit"]
                    progress(f"READY {model}/{cell} rows d/c/v/t = " + "/".join(str(au[k]["rows"]) for k in ("discovery", "calibration", "validation", "test")))
                blk, chk = model_block(model)
                man["model"], man["tokenizer_sha256"] = blk, chk
                man["tasks"][cell]["ids_checked_with"] = f"pinned tokenizer {MODELS[model]['repo']}@{MODELS[model]['rev']} (check-dense)"
                (d / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
        out[model] = res
    print(json.dumps(out, indent=1))
    return out


def summary():
    """Markdown funnel table (task x model) from the registry, the OLMoE case sets and the manifests."""
    reg = json.loads(REG.read_text())
    skips = json.loads((OUT / "skips.json").read_text()) if (OUT / "skips.json").exists() else {}
    lines = ["| task | model | source pool pairs | margin pairs | case set d / v pairs | split used | rows d / c / v / t | groups d / c / v / t |",
             "|---|---|---|---|---|---|---|---|"]
    for cell in CELLS:
        for model in MODELS:
            key = f"{model}/{cell}"
            d = OUT / f"{model}_{cell}_v1/manifest.json"
            if model == "olmoe":
                f = OSCAN / f"case_sets_{cell}.json"
                fu = json.loads(f.read_text())["funnel"] if f.exists() else None
                pool = f"{fu['pool_pairs']} (structural ok {fu['structural_ok_pairs']})" if fu else "-"
                marg = str(fu["margin_pairs"]) if fu else "-"
                cs = "{discovery} / {validation}".format(**fu["selected_pairs"]) if fu else "-"
            else:
                ent = reg["conditions"][cell].get(MODELS[model]["proto"], {})
                pool, marg = str(ent.get("n_pool", "Phase-3 IOI 1600")), str(ent.get("n_margin", "1590 (both models)"))
                ss = ent.get("split_sizes")
                cs = f"{ss['discovery']} / {ss['validation']}" if ss else "128 / 128"
            if not d.exists():
                lines.append(f"| {cell} | {model} | {pool} | {marg} | {cs} | SKIP: {skips.get(key, 'not built')} | - | - |")
                continue
            t = json.loads(d.read_text())["tasks"][cell]
            au = t["audit"]
            sp = "fixed Phase-6 split (pooled cell)" if t["source"].get("pooled") else "case set"
            if "pending" in t.get("ids_checked_with", ""):
                sp += "; dense tokenizer check pending"
            r = " / ".join(str(au[k]["rows"]) for k in ("discovery", "calibration", "validation", "test"))
            g = " / ".join(str(au[k]["groups"]) for k in ("discovery", "calibration", "validation", "test"))
            lines.append(f"| {cell} | {model} | {pool} | {marg} | {cs} | {sp} | {r} | {g} |")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("cell", "all", "olmoe-candidates", "olmoe-scan", "olmoe-casesets", "check-dense", "summary"))
    p.add_argument("--cell", choices=CELLS)
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--cells", nargs="+", default=CELLS)
    p.add_argument("--progress", action="store_true", help="append READY lines to logs/PROGRESS.md")
    p.add_argument("--max-tokens", type=int, default=400000, help="olmoe-scan: tokens per forward pass")
    p.add_argument("--chunk", type=int, default=1024, help="olmoe-scan: rows per group")
    p.add_argument("--smoke", type=int, default=0, help="olmoe-scan: first N pairs / probes only (outputs smoke_*)")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.command == "olmoe-candidates":
        return olmoe_candidates()
    if a.command == "olmoe-scan":
        return olmoe_scan(a.max_tokens, a.chunk, a.smoke)
    if a.command == "olmoe-casesets":
        return olmoe_casesets()
    if a.command == "summary":
        return summary()
    if a.command == "check-dense":
        return check_dense([m for m in a.models if MODELS[m]["sva"] is None], a.progress)
    reg = json.loads(REG.read_text())
    todo = [(a.cell, a.model)] if a.command == "cell" else [(c_, m_) for m_ in a.models for c_ in a.cells]
    skf = OUT / "skips.json"
    skips = json.loads(skf.read_text()) if skf.exists() else {}
    for cell, model in todo:
        n, why = build_cell(cell, model, reg)
        key = f"{model}/{cell}"
        if n is None:
            skips[key] = why
            print(json.dumps({"skip": key, "why": why}))
        else:
            skips.pop(key, None)
            if a.progress and (MODELS[model]["sva"] or snapshot_ready(model)):   # dense: READY only after the pinned-tokenizer check
                progress(f"READY {model}/{cell} rows d/c/v/t = {n['discovery']}/{n['calibration']}/{n['validation']}/{n['test']}")
    skf.write_text(json.dumps(dict(sorted(skips.items())), indent=1) + "\n")


if __name__ == "__main__":
    main()
