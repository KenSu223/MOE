"""Phase 10 X7b (p10-gran): CPU sanity check of a behaviour run directory (smoke or full). Exit 1 on any failure.
Checks: selection non-empty per corpus; calib means finite; attribution arrays finite and non-zero; the all-zero input gives F = 0;
evaluation rows present with finite margins."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

d = Path(sys.argv[1])
bad = []
sel = json.loads((d / "scan/selection.json").read_text())
for c, v in sel.items():
    if not all(len(x) for x in v.values()):
        bad.append(f"empty split in {c}: { {k: len(x) for k, x in v.items()} }")
cal = torch.load(d / "calib/calib.pt", weights_only=True)
if not torch.isfinite(cal["qmean"]).all() or not torch.isfinite(cal["emb_mean"]).all():
    bad.append("calib not finite")
for f in sorted((d / "attr").glob("scores_*.npz")):
    z = np.load(f)
    for k in z.files:
        if k == "row_id":
            continue
        if not np.isfinite(z[k]).all():
            bad.append(f"{f.name}:{k} not finite")
        elif k.endswith("__pf") and not np.abs(z[k]).sum() > 0:
            bad.append(f"{f.name}:{k} all zero")
    Fz = z["F"][:, -2]
    if np.abs(Fz).max() > 1e-3:
        bad.append(f"{f.name}: F at the zero input not 0 (max {np.abs(Fz).max():.3g})")
    print(f.name, "F x / mean-emb / zero / resample:", z["F"][:, -3].mean().round(2), z["F"][:, 0].mean().round(2),
          np.abs(Fz).max(), z["F"][:, -1].mean().round(2),
          "| relp zero pf sum", float(z["relp__zero__pf"].sum(axis=(1, 2)).mean()), "F", float(z["F"][:, -3].mean()))
iv = pd.read_parquet(d / "eval/interventions.parquet")
if not len(iv) or not np.isfinite(iv.margin).all():
    bad.append("eval rows missing or not finite")
print("eval rows", len(iv), iv.ranking.nunique(), "labels")
print("FAIL: " + "; ".join(bad) if bad else "CHECK OK")
sys.exit(1 if bad else 0)
