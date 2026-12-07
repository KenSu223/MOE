#!/usr/bin/env python3
"""Compare two naddback outputs (interventions.parquet) row for row: run3 (reference) vs run3b (memory-bounded runner).
Exit 0 if the keys (row_id, ranking, seed, budget, intervention) agree in the same order and the margins agree within --tol
(default 1e-3 logits = identical up to float printing); exit 2 if keys agree but margins differ more (prints the size);
exit 1 if the keys differ. Usage: relp_moe_p10_methods_run3b_check.py <reference dir or parquet> <candidate dir or parquet>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load(p):
    p = Path(p)
    return pd.read_parquet(p / "interventions.parquet" if p.is_dir() else p)


def main():
    tol = 1e-3
    args = [a for a in sys.argv[1:] if not a.startswith("--tol=")]
    for a in sys.argv[1:]:
        if a.startswith("--tol="):
            tol = float(a.split("=", 1)[1])
    ref, can = load(args[0]), load(args[1])
    key = ["row_id", "split", "unit", "ranking", "seed", "budget", "intervention"]
    out = {"rows_ref": len(ref), "rows_candidate": len(can), "columns_equal": list(ref.columns) == list(can.columns)}
    same_keys = len(ref) == len(can) and all((ref[k].values == can[k].values).all() for k in key)
    out["keys_same_order"] = bool(same_keys)
    if not same_keys:
        a = ref.set_index(key).sort_index()
        b = can.set_index(key).sort_index()
        out["keys_same_set"] = bool(len(a) == len(b) and a.index.equals(b.index))
        if not out["keys_same_set"]:
            print(json.dumps(out, indent=1))
            sys.exit(1)
        ref, can = a.reset_index(), b.reset_index()
    for c in ("margin", "margin_A", "margin_B"):
        d = np.abs(ref[c].values - can[c].values)
        out[c] = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()), "share_identical": float((d == 0).mean()),
                  "pearson": float(np.corrcoef(ref[c].values, can[c].values)[0, 1])}
    print(json.dumps(out, indent=1))
    sys.exit(0 if max(out[c]["max_abs_diff"] for c in ("margin", "margin_A", "margin_B")) <= tol else 2)


if __name__ == "__main__":
    main()
