"""Contract checks of the Phase-9 step-4 manifests (data/relp_p9/<model>_<task>_v1, scripts/relp_moe_p9_prepare.py) against what
scripts/relp_moe_p8_run3.py reads. CPU only; skips when no manifest exists."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
DIRS = sorted(p.parent for p in (ROOT / "data/relp_p9").glob("*_v1/manifest.json"))
SPLITS = ("calibration", "discovery", "validation", "test")


@pytest.mark.parametrize("d", DIRS, ids=[p.name for p in DIRS])
def test_manifest_contract(d):
    from moetrace import relp_sva as S
    import relp_moe_p8_run3 as R3
    man = json.loads((d / "manifest.json").read_text())
    (task,) = man["tasks"]
    assert d.name.endswith(f"_{task}_v1")
    groups, rows_of = {}, {}
    for sp in SPLITS:
        _, rows = S.read_split(d, task, sp)          # checksum as run3 reads it
        rows_of[sp] = rows
        groups[sp] = {r["group_id"] for r in rows}
        assert man["tasks"][task]["audit"][sp]["rows"] == len(rows)
        by_pair = {}
        for r in rows:
            T = len(r["input_ids"])
            assert len(r["reference_ids"]) == T == len(r["special_tokens_mask"])
            ch = [i for i, (a, b) in enumerate(zip(r["input_ids"], r["reference_ids"])) if a != b]
            assert ch and ch == r["changed_positions"] == r["subject_positions"]
            assert r["roles"] == {"subject": ch[-1], "final": T - 1} and ch[-1] < T - 1
            assert r["target_id"] != r["foil_id"]
            first, s, f, cls = R3.meta_of(r)                 # run3's own row reader
            assert (first, s, f) == (ch[0], ch[-1], T - 1) and cls[f] == 3 and cls[s] == 1
            by_pair.setdefault(r["pair_id"], []).append(r)
        for pid, rs in by_pair.items():                       # both directions, exchanged
            assert len(rs) == 2, pid
            a, b = sorted(rs, key=lambda x: x["direction"])
            assert (a["input_ids"], a["target_id"]) == (b["reference_ids"], b["foil_id"])
            assert (b["input_ids"], b["target_id"]) == (a["reference_ids"], a["foil_id"])
            assert a["group_id"] == b["group_id"]
        lens = {}
        for r in rows:                                        # run3 uses a bucket's first special-token mask for the bucket
            lens.setdefault(len(r["input_ids"]), set()).add(tuple(r["special_tokens_mask"]))
        assert all(len(v) == 1 for v in lens.values())
    cal = rows_of["calibration"][:4]
    assert len({len(r["input_ids"]) for r in cal}) == 1      # run3 verify gate
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            assert not (groups[a] & groups[b]), (a, b)
    ids = Counter(r["row_id"] for sp in SPLITS for r in rows_of[sp])
    assert max(ids.values()) == 1


@pytest.mark.parametrize("d", [p for p in DIRS if not p.name.startswith(("qwen3_4b_", "mistral7b_"))],
                         ids=lambda p: p.name)
def test_tokenizer_pins(d):
    """MoE manifests: tokenizer files of the pinned snapshot equal the manifest (run3's check_tokenizer_files)."""
    import relp_moe_p9_prepare as P
    from moetrace import relp_sva as S
    model = next(m for m in P.MODELS if d.name.startswith(m + "_") and P.MODELS[m]["sva"])
    S.check_tokenizer_files(P.snapshot(model), json.loads((d / "manifest.json").read_text()))
