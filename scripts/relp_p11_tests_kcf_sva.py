#!/usr/bin/env python3
"""Phase 11 X9(a), agent p11-tests: twin-reference keep (keep_cf) for the X10 repair rankings on the SVA cells.

keep_cf = input A; every MoE unit outside the selected set := its value in the unintervened twin run B (frozen, full semantics);
the set runs live; normalised (m - m_empty_cf) / (m_A - m_empty_cf), ratio of means (MIB's counterfactual faithfulness).

This is a thin wrapper around p10-x1's runner scripts/relp_moe_p10_x1_kcf.py (called unchanged): its label recorder runs
scripts/relp_moe_p9_run.py addback; here that call gets the X10 extra score files and a ranking subset appended, exactly as
p10-methods' repair chain built p10_repair (scripts/relp_moe_p10_methods_chain_repair.sh), so the masks are the X10 masks.
Default rankings: relp (needed for the matched random sets), relp_signed (RelP, endpoint B), ig_signed (IG over the inputs, 8
steps), exact_signed, cf_signed (RelP-cf), cfrw_signed (RelP-cf + routing weight), nohalf_signed (no half rule), ig2T_signed
(IG over the inputs, 2 steps), relp2T_signed (RelP + 2-step input interpolation); plus random and all.
No routing diagnostics (p10-x1 ran them).

Usage: python scripts/relp_p11_tests_kcf_sva.py --model-dir D --manifest-dir M --task T --verification V --phase7-dir P
       --output-dir results/relp_p11/tests/<model>/<task>/kcf [--gb 5] [--rankings ...]"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_RANKINGS = ["relp", "relp_signed", "ig_signed", "exact_signed", "cf_signed", "cfrw_signed", "nohalf_signed", "ig2T_signed",
                    "relp2T_signed"]


def extra_scores(p7: Path):
    P, Q = "p10_path/scores_path.npz", "p10_cfrules/scores_B.npz"
    return [f"relp2T={P}:relp_path2_T", f"ig2T={P}:grad_rw_path2_T", f"cf={Q}:relp_cf", f"cfrw={Q}:relp_cf_rw",
            f"nohalf={Q}:relp_nohalf"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("--model-dir", "--manifest-dir", "--verification", "--phase7-dir", "--output-dir"):
        p.add_argument(f, type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--gb", type=float, default=5.0)
    p.add_argument("--rankings", nargs="+", default=DEFAULT_RANKINGS)
    a = p.parse_args()
    if "relp" not in a.rankings:
        p.error("'relp' must be among the rankings (the random sets are matched to it)")
    out = a.output_dir
    meta_f = out / "run_meta.json"
    if meta_f.exists() and json.loads(meta_f.read_text()).get("status") == "complete" and "p11_wrapper" in json.loads(meta_f.read_text()):
        print("complete; nothing to do")
        return
    ex = extra_scores(a.phase7_dir)
    import relp_moe_p9_run as P9
    orig = P9.main

    def patched():
        sys.argv += ["--extra-scores", *ex, "--rankings", *a.rankings]
        return orig()
    P9.main = patched
    import relp_moe_p10_x1_kcf as K
    argv0 = sys.argv
    sys.argv = [str(ROOT / "scripts/relp_moe_p10_x1_kcf.py"), "--model-dir", str(a.model_dir), "--manifest-dir", str(a.manifest_dir),
                "--task", a.task, "--verification", str(a.verification), "--phase7-dir", str(a.phase7_dir), "--output-dir", str(out),
                "--gb", str(a.gb), "--kinds", "keep_cf", "--diag-budgets"]
    K.main()
    sys.argv = argv0
    from moetrace import relp_sva as S
    m = json.loads(meta_f.read_text())
    m["p11_wrapper"] = {"utc": datetime.now(timezone.utc).isoformat(), "command": argv0, "script_sha256": S.sha(__file__),
                        "extra_scores": ex, "rankings": a.rankings,
                        "note": "scripts/relp_moe_p10_x1_kcf.py called unchanged; its relp_moe_p9_run.py addback label recorder got "
                                "--extra-scores / --rankings appended (the X10 p10_repair rankings)"}
    S.write_json(meta_f, m)
    print("p11 kcf (SVA) done", flush=True)


if __name__ == "__main__":
    main()
