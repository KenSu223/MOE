"""Phase 10 A1-A4 (agent p10-metrics): re-run every analysis in order and list what is still pending (CPU only).

  python scripts/relp_moe_p10_metrics_all.py [--log]

Order: data (curves, unit counts, single units) -> A1 tests -> A2 sparsity -> A3 combined -> A3 G / H / random tests (scores)
-> A4 trade-off -> non-SVA extension. A twin-reference keep ('keep_cf' rows in an add-back run) is normalised by the twin.
New inputs are picked up automatically: any model in relp_moe_p10_metrics_common.ARCH with a complete p9_addback (e.g. Llama-3.1-8B),
expert-position add-backs under results/relp_sva_moe/<model>/paper/<task>/p10_*/ (p10-methods), and keep / remove runs under
results/relp_p{8,9}/<model>/<task>/addback_kr/ (p10-x1). Neuron-level curves of methods other than RelP (p10-methods, X6) are
listed as pending until they appear as p10_* neuron add-backs.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import relp_moe_p10_metrics_common as C  # noqa: E402

STEPS = ("relp_moe_p10_metrics_data.py", "relp_moe_p10_metrics_tests.py", "relp_moe_p10_metrics_sparsity.py",
         "relp_moe_p10_metrics_combined.py", "relp_moe_p10_metrics_scores.py", "relp_moe_p10_metrics_tradeoff.py",
         "relp_moe_p10_metrics_nonsva.py")


def pending():
    out = []
    have = {m for m, _ in C.cells()}
    miss = [m for m in C.MODELS if m not in have]
    if miss:
        out.append(f"SVA add-back missing for: {', '.join(miss)}")
    x1 = C.nonsva_kr_paths()
    out.append(f"X1 keep / remove on non-SVA tasks: {len(x1)} complete cells, {len(C.done_lines('[p10-x1] DONE X1'))} DONE lines")
    p10 = sorted({p.parent.name for p in C.SVA.glob("*/paper/*/p10_*/interventions.parquet")})
    out.append("p10-methods add-backs found: " + (", ".join(p10) if p10 else "none (neuron-level method comparison X6 pending)"))
    out.append(f"p10-methods DONE lines: {len(C.done_lines('[p10-methods] DONE'))}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", action="store_true", help="append a PROGRESS line")
    a = ap.parse_args()
    py = sys.executable
    for s in STEPS:
        print(f"== {s}", flush=True)
        subprocess.run([py, str(C.ROOT / "scripts" / s)], check=True)
    p = pending()
    print("\n".join(["pending:"] + p))
    if a.log:
        C.log_progress("A1-A4 re-run (scripts/relp_moe_p10_metrics_all.py); " + "; ".join(p))


if __name__ == "__main__":
    main()
