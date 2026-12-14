#!/usr/bin/env python3
"""Phase 11 X1 diagnostic (agent p11-arora): a ranking derived from an existing run's node scores, evaluated with the authors' eval.py.
  derive: copy <source>'s train.pt into results/relp_p11/arora/theirs/<model>/<name>/<task>/ with the scores of --zero-layers set to 0
          (those neurons can never pass a threshold > 0, i.e. they are excluded from every circuit); everything else unchanged.
  eval:   the driver's 'theirs --stage eval' on the derived run (exact-K thresholds + per-example vectors), with VARIANTS[name] =
          VARIANTS[source] so that their eval sees the same arguments.
Used for 'relp_cf_noL02' (RelP-cf without layers 0-2: does the counterfactual rule rank the later neurons as well as RelP, i.e. is
any loss of RelP-cf caused by the early neurons it adds?). Runs in the authors' environment."""
import argparse
import json
import shutil
import sys
from types import SimpleNamespace

sys.path.insert(0, "/home/ubuntu/MOE/scripts")
import relp_p11_arora as D  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("derive", "eval"))
    p.add_argument("--model", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--source", default="relp_cf")
    p.add_argument("--name", default="relp_cf_noL02")
    p.add_argument("--zero-layers", type=int, nargs="+", default=[0, 1, 2])
    a = p.parse_args()
    D.VARIANTS[a.name] = D.VARIANTS[a.source]
    if a.cmd == "eval":
        return D.cmd_theirs(SimpleNamespace(model=a.model, variant=a.name, task=a.task, stage="eval", batch_size=0))
    D.use_alias()
    D.stub_env_util()
    D.their_path()
    import torch
    src = D.train_pt(D.run_dir(a.model, a.source, a.task))
    assert src is not None
    dst = D.run_dir(a.model, a.name, a.task) / src.parent.name
    dst.mkdir(parents=True, exist_ok=True)
    z = torch.load(src, map_location="cpu", weights_only=False)
    for l in a.zero_layers:
        z["nodes"][f"mlp_{l}"].act.zero_()
    torch.save(z, dst / "train.pt")
    D.export(a.model, a.name, a.task)
    d = D.run_dir(a.model, a.name, a.task)
    (d / "run_meta_train.json").write_text(json.dumps(dict(derived_from=str(src), zero_layers=a.zero_layers, command=sys.argv), indent=1))
    (d / ".done_train").touch()
    print("derived", dst)


if __name__ == "__main__":
    main()
