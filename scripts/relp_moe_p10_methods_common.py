"""Phase 10 (p10-methods): CPU helpers shared by scripts/relp_moe_p10_methods_run.py and the analysis scripts.

Method names (signed scores; helpful = positive = moves F toward the A run when B is the input, i.e. the denoise direction):
  single       exact single-unit patch (patch_full grid, discovery, denoise; per pair)
  relp_B       RelP at endpoint B (p8_rules/scores_B.npz 'relp')          relp_A   RelP at endpoint A ('relp' of scores_A.npz)
  grad_B       plain gradient (attribution patching) at endpoint B ('grad' of scores_B.npz)
  ig_std       IG over the inputs (EAP-IG, standard form), 8 steps (scores_path_std.npz 'grad_rw')
  ig_path      IG over the inputs, path-integral form (= conductance), 8 steps (scores_path.npz 'grad_rw')
  relp_path    RelP + input interpolation, path-integral form, 8 steps (scores_path.npz 'relp')
  path_grad    plain gradient on the 8-step input path with the router frozen (scores_path.npz 'grad')
  igact        IG over the activations (Marks et al.), from B; 10 steps where p10_igact* exists, else Phase 9's p9_igact
  igact_A      IG over the activations, alpha from the clean run A (the authors' convention; p10 runs only)
  igact_relp   RelP + activation interpolation (the authors' hybrid "RelP grad + IG"), from B
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H = "/opt/dlami/nvme/hf/hub"
MODEL_DIRS = {
    "qwen3": f"{H}/models--Qwen--Qwen3-30B-A3B-Base/snapshots/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9",
    "mixtral": f"{H}/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0",
    "mixtral22": f"{H}/models--mistralai--Mixtral-8x22B-v0.1/snapshots/e1cd34ff1747406fb2277635ed25242803009bc2",
    "olmoe": f"{H}/models--allenai--OLMoE-1B-7B-0125/snapshots/9b0c1aa87e34a20052389dce1f0cf01da783f654",
    "qwen3_4b": f"{H}/models--Qwen--Qwen3-4B-Base/snapshots/906bfd4b4dc7f14ee4320094d8b41684abff8539",
    "mistral7b": f"{H}/models--mistralai--Mistral-7B-v0.1/snapshots/27d67f1b5f57dc0953326b2601d68371d40ea8da",
    "llama31_8b": f"{H}/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f",
}
LABEL = {"qwen3": "Qwen3-30B-A3B", "mixtral": "Mixtral-8x7B", "mixtral22": "Mixtral-8x22B", "olmoe": "OLMoE-1B-7B",
         "qwen3_4b": "Qwen3-4B (dense)", "mistral7b": "Mistral-7B (dense)", "llama31_8b": "Llama-3.1-8B (dense)"}
TASKS = ("simple", "nounpp", "rc", "within_rc")
METHOD_LABEL = {
    "single": "exact single patches", "relp_B": "RelP (endpoint B)", "relp_A": "RelP (endpoint A)",
    "grad_B": "plain gradient (endpoint B)", "ig_std": "IG over the inputs (EAP-IG, standard form)",
    "ig_path": "IG over the inputs, path-integral form (= conductance)", "relp_path": "RelP + input interpolation",
    "path_grad": "input path, router frozen (plain gradient)", "igact": "IG over the activations (Marks et al.)",
    "igact_A": "IG over the activations, from the clean run (authors' convention)",
    "igact_relp": "RelP + activation interpolation (the authors' hybrid)", "shapley": "Shapley value",
}


def task_dir(model, task):
    return ROOT / "results/relp_sva_moe" / model / "paper" / task


def load_sparse(path: Path):
    import pandas as pd
    z = np.load(path)
    df = pd.DataFrame({k: z[k] for k in ("row", "layer", "pos", "expert")})
    for v in z["variants"]:
        df[str(v)] = z[f"v_{v}"]
    return df


def _dense_sel(df, col, n, layers, pos, E):
    """[n, len(layers), E] float64 of column col at position pos for rows < n."""
    out = np.zeros((n, len(layers), E))
    if col not in df.columns:
        return None
    d = df[(df.row < n) & (df.pos == pos) & df.layer.isin(layers)]
    li = {l: j for j, l in enumerate(layers)}
    out[d.row.values, [li[x] for x in d.layer.values], d.expert.values] = d[col].values
    return out


def igact_source(p7: Path):
    """Best available IG-over-the-activations score file for this cell: (path, n_rows, steps, columns map)."""
    for sub, steps in (("p10_igact10", 10), ("p10_igact_l02", 10), ("p10_igact5", 5)):
        f = p7 / sub / "scores_igact.npz"
        if f.exists() and json.loads((p7 / sub / "run_meta.json").read_text()).get("status") == "complete":
            return f, steps, {"igact": "grad_rw_B", "igact_A": "grad_rw_A", "igact_relp": "relp_B"}
    f = p7 / "p9_igact" / "scores_igact.npz"
    if f.exists():
        steps = json.loads((p7 / "p9_igact" / "run_meta.json").read_text()).get("steps")
        return f, steps, {"igact": "grad_rw", "igact_relp": "relp"}
    return None, None, {}


def method_scores(p7: Path, n: int, layers: list, pos: int, E: int, with_single: bool = True) -> dict:
    """Per-pair scores of every available method at (layers, position pos) for the first n discovery pairs:
    {method: float64 [n_m, len(layers), E]} where n_m = n (or fewer rows for IG over the activations if only Phase 9's
    first 60 pairs exist; then rows >= n_m are missing). Also '_n_rows' {method: rows available}."""
    out, nrows = {}, {}
    rb, ra = p7 / "p8_rules/scores_B.npz", p7 / "p8_rules/scores_A.npz"
    if rb.exists():
        sb = load_sparse(rb)
        for name, col in (("relp_B", "relp"), ("grad_B", "grad")):
            x = _dense_sel(sb, col, n, layers, pos, E)
            if x is not None:
                out[name] = x
    if ra.exists():
        x = _dense_sel(load_sparse(ra), "relp", n, layers, pos, E)
        if x is not None:
            out["relp_A"] = x
    pdir = p7 / "p9_path8" if (p7 / "p9_path8").exists() else p7 / "p8_path"
    if (pdir / "scores_path.npz").exists():
        sp = load_sparse(pdir / "scores_path.npz")
        for name, col in (("ig_path", "grad_rw"), ("relp_path", "relp"), ("path_grad", "grad")):
            x = _dense_sel(sp, col, n, layers, pos, E)
            if x is not None:
                out[name] = x
    if (pdir / "scores_path_std.npz").exists():
        x = _dense_sel(load_sparse(pdir / "scores_path_std.npz"), "grad_rw", n, layers, pos, E)
        if x is not None:
            out["ig_std"] = x
    f, steps, cols = igact_source(p7)
    if f is not None:
        sp = load_sparse(f)
        nr = min(n, int(sp.row.max()) + 1)
        for name, col in cols.items():
            x = _dense_sel(sp, col, nr, layers, pos, E)
            if x is not None:
                out[name] = x
                nrows[name] = nr
    if with_single and (p7 / "patch_full").exists():
        import glob
        import pyarrow.dataset as ds
        flt = (ds.field("split") == "discovery") & (ds.field("direction") == "denoise") & (ds.field("kind") == "expert")
        df = ds.dataset(sorted(glob.glob(str(p7 / "patch_full/part_*.parquet")))).to_table(
            columns=["row", "layer", "pos", "expert", "effect"], filter=flt).to_pandas()
        x = _dense_sel(df.rename(columns={"effect": "single"}), "single", n, layers, pos, E)
        out["single"] = x
    for k_ in out:
        nrows.setdefault(k_, n)
    out["_n_rows"] = nrows
    return out


def read_rows(manifest_dir: Path, task: str, split: str):
    rows = [json.loads(x) for x in open(Path(manifest_dir) / task / f"{split}.jsonl")]
    return rows
