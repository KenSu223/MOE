"""Phase 10, items A1-A4 (agent p10-metrics): shared constants and loaders (CPU only; pandas / numpy / torch-cpu).

Data read (never written):
  results/relp_sva_moe/<model>/paper/<task>/p9_addback/{interventions.parquet,rankings.json}   held-out add-back (expert-positions)
  results/relp_sva_moe/<model>/paper/<task>/p10_*/interventions.parquet                        later expert-position add-backs (p10-methods)
  results/relp_sva_moe/<model>/paper/<task>/{validation,test}/<split>_neuron_<baseline>/interventions.parquet   neuron protocol curves
  results/relp_sva_moe/<model>/paper/<task>/patch_full/{routes.pt,part_*.parquet}             routes of every SVA row, single-unit patches
  results/relp_sva_moe/<model>/paper/<task>/score_mean/neuron_ranking.json                     the protocol's top-1000 neurons (RelP, endpoint A)
  data/relp_sva/<model>_paper_v1/<task>/discovery.jsonl                                       token positions

The four tests (scripts/relp_sva_moe_run.py evaluate + moetrace/relp_moe_stream.py Override; ratio of means over the 80 held-out rows):
  denoise = rescue        input B; units in the set take A's values (frozen); every other unit runs live      (m - B) / (A - B)
  noise   = disruption    input A; units in the set take B's values (frozen); every other unit runs live      (A - m) / (A - B)
  keep    = faithfulness  input A; every routed unit OUTSIDE the set takes the calibration mean (frozen); set live   (m - E) / (A - E)
  remove  = completeness  input A; units in the set take the calibration mean (frozen); every other unit live         (m - E) / (A - E)
  E = margin with every routed unit at the mean ('empty'). Attention, embeddings, norms and the router always run live.
"""
from __future__ import annotations

import glob
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/relp_p10/metrics"
TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"
SVA = ROOT / "results/relp_sva_moe"
PROGRESS = ROOT / "logs/PROGRESS.md"

TASKS = ("simple", "nounpp", "rc", "within_rc")
# config.json of the pinned checkpoints (data/relp_sva/*_paper_v1/manifest.json); dense MLP = one expert routed with weight 1
ARCH = {
    "qwen3": dict(L=48, E=128, k=8, I=768, name="Qwen3-30B-A3B", short="Qwen3-30B", moe=True, family="Qwen3"),
    "mixtral": dict(L=32, E=8, k=2, I=14336, name="Mixtral-8x7B", short="Mixtral-8x7B", moe=True, family="Mistral"),
    "mixtral22": dict(L=56, E=8, k=2, I=16384, name="Mixtral-8x22B", short="Mixtral-8x22B", moe=True, family="Mistral"),
    "olmoe": dict(L=16, E=64, k=8, I=1024, name="OLMoE-1B-7B", short="OLMoE", moe=True, family="OLMo"),
    "qwen3_4b": dict(L=36, E=1, k=1, I=9728, name="Qwen3-4B (dense)", short="Qwen3-4B", moe=False, family="Qwen3"),
    "mistral7b": dict(L=32, E=1, k=1, I=14336, name="Mistral-7B (dense)", short="Mistral-7B", moe=False, family="Mistral"),
    "llama31_8b": dict(L=32, E=1, k=1, I=14336, name="Llama-3.1-8B (dense)", short="Llama-3.1-8B", moe=False, family="Llama"),
    # LLaMA-MoE v2 (p10-llamamoe): experts = partitions of Llama-3-8B-Instruct's MLP neurons; residual model: engine expert 7 = the
    # always-on residual MLP (k = 1 routed + 1 always-on slot)
    "llamamoe2_top2": dict(L=32, E=8, k=2, I=1792, name="LLaMA-MoE-v2 top-2 of 8", short="LLaMA-MoE top-2", moe=True, family="Llama"),
    "llamamoe2_res": dict(L=32, E=8, k=2, I=1792, name="LLaMA-MoE-v2 top-1 of 7 + residual", short="LLaMA-MoE res", moe=True,
                          family="Llama"),
    "llama3_8b_instruct": dict(L=32, E=1, k=1, I=14336, name="Llama-3-8B-Instruct (dense parent)", short="Llama-3-8B-Inst", moe=False,
                               family="Llama"),
}
MODELS = tuple(ARCH)
MOE = tuple(m for m in MODELS if ARCH[m]["moe"])
DENSE = tuple(m for m in MODELS if not ARCH[m]["moe"])

TESTS = ("denoise", "noise", "keep", "remove")
TEST_NAME = {"denoise": "rescue", "noise": "disruption", "keep": "faithfulness", "remove": "completeness",
             "keep_cf": "faithfulness (twin reference)", "remove_cf": "completeness (twin reference)"}
TARGET = {"denoise": 1.0, "noise": 1.0, "keep": 1.0, "remove": 0.0, "keep_cf": 1.0, "remove_cf": 0.0}   # perfect set

# ranking name in the add-back runs -> (precise method name, short label, signed order?)
METHOD = {
    "exact_signed": ("Exact patching, one unit at a time (signed)", "Exact", True),
    "exact": ("Exact patching, one unit at a time (absolute value)", "Exact (abs)", False),
    "relp_signed": ("RelP, one point, endpoint B (signed)", "RelP", True),
    "relp_B": ("RelP, one point, endpoint B (absolute value)", "RelP (abs)", False),
    "relp": ("RelP, one point, endpoint A (absolute value, protocol)", "RelP-A (abs)", False),
    "grad": ("Gradient, one point, router frozen (absolute value)", "Grad (abs)", False),
    "path_relp": ("RelP + input interpolation, 8 steps (absolute value)", "RelP+interp (abs)", False),
    "path_grad": ("Gradient, 8-step input path, router frozen (absolute value)", "Grad-8 (abs)", False),
    "ig_signed": ("IG over the inputs, path-integral form (= conductance), 8 steps (signed)", "IG-cond", True),
    "ig_inputs": ("IG over the inputs, path-integral form (= conductance), 8 steps (absolute value)", "IG-cond (abs)", False),
    "ig_inputs_std": ("IG over the inputs (EAP-IG, standard form), 8 steps (absolute value)", "EAP-IG (abs)", False),
    "ig_act": ("IG over the activations (Marks et al.), 5-10 steps (absolute value)", "IG-act (abs)", False),
    "igact10_signed": ("IG over the activations (Marks et al.), 10 steps, endpoint B (signed)", "IG-act", True),
    "igact10A_signed": ("IG over the activations (Marks et al.), 10 steps, endpoint A (signed)", "IG-act A", True),
    "igact10": ("IG over the activations (Marks et al.), 10 steps, endpoint B (absolute value)", "IG-act (abs)", False),
    "hybrid10_signed": ("RelP rules + interpolation of each layer's own activation, 10 steps (signed; the authors' 'RelP + IG')", "RelP+act-interp", True),
    "hybrid10": ("RelP rules + interpolation of each layer's own activation, 10 steps (absolute value)", "RelP+act-interp (abs)", False),
    "grad_signed": ("Gradient, one point, router frozen (signed; p10-methods)", "Grad", True),
    "path_relp_signed": ("RelP + input interpolation, 8 steps (signed; p10-methods)", "RelP+interp", True),
    "path_grad_signed": ("Gradient, 8-step input path, router frozen (signed; p10-methods)", "Grad-8", True),
    "ig_inputs_std_signed": ("IG over the inputs (EAP-IG, standard form), 8 steps (signed; p10-methods)", "EAP-IG", True),
    "path_grad_rw": ("IG over the inputs, path-integral form (= conductance), 8 steps (absolute value; non-SVA name)", "IG-cond (abs)", False),
    "exact_noL0-2": ("Exact patching without layers 0-2 (absolute value)", "Exact no L0-2", False),
    "nom_relp_50": ("RelP top 50 re-ranked by 50 exact patches (nominate-then-patch)", "RelP+50 patches", False),
    "lu": ("Lu's layer-first order", "Lu", False),
    "random": ("Random, matched to RelP's layer / position counts", "Random", False),
}
# the comparison set (signed where a signed run exists; the rest are |value| orders, see signed_check)
# signed rankings (helpful units first): the comparison set. The first seven exist for every model (Phase 9 + p10-methods'
# signed add-backs); IG over the activations and its RelP-rule hybrid (p10-methods X2, 10 steps) for every model but Mixtral-8x22B.
SIGNED = ("exact_signed", "relp_signed", "grad_signed", "path_relp_signed", "path_grad_signed", "ig_inputs_std_signed", "ig_signed",
          "igact10_signed", "hybrid10_signed")
CORE7 = SIGNED[:7]
ABSV = {"grad_signed": "grad", "path_relp_signed": "path_relp", "path_grad_signed": "path_grad", "ig_inputs_std_signed": "ig_inputs_std",
        "relp_signed": "relp_B", "ig_signed": "ig_inputs", "exact_signed": "exact", "igact10_signed": "igact10", "hybrid10_signed": "hybrid10"}
MAIN = SIGNED + ("lu", "random")
# models whose SVA add-back has no p10-methods signed re-run (the LLaMA-MoE v2 pair, Llama-3-8B-Instruct): the |value| order stands in


def alias_for(available) -> dict:
    """signed ranking -> ranking actually used in a cell: itself, or its |value| order where no signed run exists."""
    out = {}
    for sg in SIGNED:
        if sg in available:
            out[sg] = sg
        elif ABSV.get(sg) in available:
            out[sg] = ABSV[sg]
    return out
# neuron-level rankings of p10-methods X6 (p10_naddback)
NEURON_METHOD = {"relp": "RelP, endpoint A (absolute value, protocol)", "relp_signed": "RelP, endpoint A (signed)",
                 "relp_B_signed": "RelP, endpoint B (signed)", "grad_B_signed": "Gradient, endpoint B (signed)",
                 "ig_std_signed": "IG over the inputs (EAP-IG, standard form; signed)",
                 "ig_path_signed": "IG over the inputs, path-integral form (= conductance; signed)",
                 "relp_path_signed": "RelP + input interpolation (signed)",
                 "igact_signed": "IG over the activations, endpoint B (signed)", "igact_A_signed": "IG over the activations, endpoint A (signed)",
                 "hybrid_signed": "RelP rules + activation interpolation (signed)", "random": "Random, matched to RelP B (signed)"}
BUDGETS = (1, 2, 5, 10, 20, 50, 100, 200, 500)


def log_progress(msg: str):
    from datetime import datetime, timezone
    with open(PROGRESS, "a") as f:
        f.write(f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ')} [p10-metrics] {msg}\n")


def md(t: pd.DataFrame, fmt="{:.3f}") -> str:
    """Markdown table (index levels become leading columns; NaN -> blank)."""
    t = t.reset_index() if not isinstance(t.index, pd.RangeIndex) else t
    f = lambda v: "" if (isinstance(v, float) and np.isnan(v)) else (fmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
    rows = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    rows += ["| " + " | ".join(f(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(rows)


# --------------------------------------------------------------------------------------------------------------- cells
def cell_dir(model, task) -> Path:
    return SVA / model / "paper" / task


def complete(d: Path) -> bool:
    f = d / "run_meta.json"
    return f.exists() and json.loads(f.read_text()).get("status") == "complete" and (d / "interventions.parquet").exists()


def cells(models=MODELS):
    """(model, task) with a complete p9_addback run."""
    return [(m, t) for m in models for t in TASKS if complete(cell_dir(m, t) / "p9_addback")]


@lru_cache(maxsize=None)
def task_info(model, task) -> dict:
    r = json.loads(open(ROOT / f"data/relp_sva/{model}_paper_v1/{task}/discovery.jsonl").readline())
    T = len(r["input_ids"])
    pool = [t for t in range(T) if not r["special_tokens_mask"][t]]
    a = ARCH[model]
    return dict(T=T, pool=pool, T_ns=len(pool), changed=sorted(r["changed_positions"]), final=T - 1, **a)


def decode(flat, model, task):
    """flat index into [L, T, E] -> (layer, pos, expert) arrays."""
    i = task_info(model, task)
    flat = np.asarray(flat, dtype=np.int64)
    l, rem = np.divmod(flat, i["T"] * i["E"])
    p, e = np.divmod(rem, i["E"])
    return l, p, e


def site(model, task, l, p):
    """early = layers 0-2 at a changed position; final = last 8 layers at the final position; mid = the rest."""
    i = task_info(model, task)
    l, p = np.asarray(l), np.asarray(p)
    return np.where((l <= 2) & np.isin(p, i["changed"]), "early",
                    np.where((l >= i["L"] - 8) & (p == i["final"]), "final", "other"))


# ----------------------------------------------------------------------------------------------------- add-back matrices
class Cell:
    """Held-out add-back of one (model, task, source): margins as [label, row] matrices per intervention, so that curves and
    bootstrap replicates are ratios of (weighted) means. Labels = (ranking, seed, budget)."""

    UNIT_PRIORITY = ("expert_position", "role", "neuron", "neuron_role", "all")

    def __init__(self, path: Path, model, task, source, unit=None):
        df = pd.read_parquet(path)
        if "unit" in df.columns:
            df = df[df.unit.isin(list(self.UNIT_PRIORITY)) | df.unit.isna()]
            # one unit type per Cell: the non-SVA runs hold role units AND whole experts under the same ranking names and
            # budgets, which must not share a label (unit=None: the first of UNIT_PRIORITY present)
            have = set(df.unit.dropna().unique())
            if len(have) > 1 or (unit is not None and unit in have):
                pick = unit if unit is not None else next(u for u in self.UNIT_PRIORITY if u in have)
                df = df[df.unit == pick]
        self.model, self.task, self.source = model, task, source
        self.unit = str(df.unit.iat[0]) if "unit" in df.columns else "expert_position"
        rows = df.drop_duplicates("row_id")[["row_id", "group_id"] + (["split"] if "split" in df.columns else [])]
        self.rows = rows.sort_values("row_id").reset_index(drop=True)          # same order in every run of the cell
        ri = {r: j for j, r in enumerate(self.rows.row_id)}
        base = df.drop_duplicates("row_id").set_index("row_id").loc[self.rows.row_id]
        self.mA = base.margin_A.to_numpy(float)
        self.mB = base.margin_B.to_numpy(float)
        self.mE = base.margin_empty.to_numpy(float) if "margin_empty" in base.columns else np.full(len(base), np.nan)
        # optional twin-reference keep ('keep_cf': rest replaced by the twin's values); its empty state if the run stores it
        self.mEcf = base.margin_empty_cf.to_numpy(float) if "margin_empty_cf" in base.columns else self.mB
        if "baseline" in df.columns and set(df.baseline.dropna().unique()) <= {"twin_frozen", "twin"}:
            self.mEcf = self.mE          # a twin-reference run (p10-x1 'p10_kcf'): its margin_empty IS the all-twin state
        lab = df[["ranking", "seed", "budget"]].drop_duplicates().sort_values(["ranking", "seed", "budget"])
        self.labels = lab.reset_index(drop=True)
        li = {tuple(x): j for j, x in enumerate(self.labels.itertuples(index=False))}
        self.M = {}
        kinds = list(TESTS) + sorted(k for k in df.intervention.unique() if k not in TESTS)
        for kind in kinds:
            s = df[df.intervention == kind]
            if s.empty:
                continue
            M = np.full((len(self.labels), len(self.rows)), np.nan)
            M[[li[x] for x in zip(s.ranking, s.seed, s.budget)], s.row_id.map(ri).to_numpy()] = s.margin.to_numpy(float)
            self.M[kind] = M

    def groups(self):
        g = self.rows.group_id.astype("category").cat.codes.to_numpy()
        return g, int(g.max()) + 1

    def curves(self, w=None) -> dict:
        """{intervention: [n_labels, R]} normalised values (ratio of weighted means). w: [R, n_rows] row weights (rows of a
        replicate), default = one replicate with equal weights."""
        if w is None:
            w = np.ones((1, len(self.rows)))
        w = w / w.sum(1, keepdims=True)
        a, b, e, ecf = w @ self.mA, w @ self.mB, w @ self.mE, w @ self.mEcf
        out = {}
        for kind, M in self.M.items():
            m = np.nan_to_num(M) @ w.T                                    # [labels, R]
            if kind == "denoise":
                v = (m - b) / (a - b)
            elif kind == "noise":
                v = (a - m) / (a - b)
            elif kind in ("keep", "remove"):
                v = (m - e) / (a - e)
            else:                                                         # twin-reference keep / remove variants (e.g. keep_cf)
                v = (m - ecf) / (a - ecf)
            out[kind] = v
        return out

    def boot_weights(self, B=1000, seed=0):
        """Group bootstrap (held-out groups resampled with replacement) -> row weights [B, n_rows]."""
        g, G = self.groups()
        rng = np.random.default_rng(seed)
        cnt = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)])
        return cnt[:, g].astype(float)

    def long(self, w=None) -> pd.DataFrame:
        """Seed-averaged long table: ranking, budget, intervention, value (random: mean over its seeds)."""
        cv = self.curves(w)
        out = []
        for kind, v in cv.items():
            d = self.labels.assign(value=v[:, 0], intervention=kind)
            out.append(d)
        d = pd.concat(out)
        d = d.groupby(["ranking", "budget", "intervention"], as_index=False).value.mean()
        return d.assign(model=self.model, task=self.task, source=self.source, unit=self.unit)


def addback_paths(model, task):
    """[(source, path)]: p9_addback plus every complete p10_* add-back with an interventions.parquet (p10-methods)."""
    d = cell_dir(model, task)
    out = []
    if complete(d / "p9_addback"):
        out.append(("p9_addback", d / "p9_addback/interventions.parquet"))
    for p in sorted(d.glob("p10_*")):
        if p.is_dir() and complete(p):
            out.append((p.name, p / "interventions.parquet"))
    return out


EP_SOURCES = ("p9_addback", "p10_addback_signed", "p10_addback")


def unit_of(path: Path) -> str:
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["unit"]) if "unit" in pq.read_schema(path).names else None
    if t is None:
        return "expert_position"
    u = [x for x in set(t.column("unit").to_pylist()) if x not in ("all", None)]
    return u[0] if u else "expert_position"


class MergedCell:
    """Every complete add-back run of one (model, task) at one unit level, on the same held-out rows. Later runs that re-use a
    name of an earlier run are renamed '<name>@<source>' (e.g. p10-methods' re-run of relp_signed), so that every label is unique;
    each run keeps its own base margins (ratio of means per run). Neuron level: the protocol's runs are not included here."""

    def __init__(self, model, task, unit="expert_position"):
        d = cell_dir(model, task)
        paths = [(s_, d / s_ / "interventions.parquet") for s_ in EP_SOURCES if complete(d / s_)]
        paths += [(p_.name, p_ / "interventions.parquet") for p_ in sorted(d.glob("p10_*"))
                  if p_.is_dir() and p_.name not in EP_SOURCES and complete(p_)]
        self.cells, seen, self.rankings = [], set(), {}
        for source, path in paths:
            if unit_of(path) != unit:
                continue
            c = Cell(path, model, task, source)
            if self.cells and list(c.rows.row_id) != list(self.cells[0].rows.row_id):
                print(f"MergedCell: {model}/{task}/{source} has other rows; skipped")
                continue
            names = set(c.labels.ranking)
            rk = json.loads((path.parent / "rankings.json").read_text()) if (path.parent / "rankings.json").exists() else {}
            if self.cells:
                clash = c.labels.ranking.isin(seen)
                c.labels.loc[clash, "ranking"] = c.labels.loc[clash, "ranking"] + "@" + source
                rk = {(k_ + "@" + source if k_ in seen else k_): v for k_, v in rk.items()}
            seen |= names
            self.rankings.update(rk)
            self.cells.append(c)
        self.model, self.task, self.unit = model, task, unit
        if self.cells:
            c0 = self.cells[0]
            self.rows, self.mA, self.mB, self.mE = c0.rows, c0.mA, c0.mB, c0.mE
            self.labels = pd.concat([c.labels.assign(source=c.source) for c in self.cells], ignore_index=True)
            self.M = {k: np.vstack([c.M[k] if k in c.M else np.full((len(c.labels), len(self.rows)), np.nan) for c in self.cells])
                      for k in set().union(*[c.M for c in self.cells])}

    def __bool__(self):
        return bool(self.cells)

    def boot_weights(self, B=1000, seed=0):
        return self.cells[0].boot_weights(B, seed)

    def curves(self, w=None):
        parts = [c.curves(w) for c in self.cells]
        out = {}
        for k in self.M:
            out[k] = np.vstack([p_[k] if k in p_ else np.full((len(c.labels), (1 if w is None else len(w))), np.nan)
                                for p_, c in zip(parts, self.cells)])
        return out

    def long(self, w=None):
        return pd.concat([c.long(w).assign(source=c.source) for c in self.cells], ignore_index=True)


def neuron_paths(model, task):
    """[(baseline, [paths of validation and test])] for the protocol's neuron-level runs, plus p10_* neuron add-backs."""
    d = cell_dir(model, task)
    out = []
    for base in ("mean_q_routed", "zero"):
        ps = [d / sp / f"{sp}_neuron_{base}" / "interventions.parquet" for sp in ("validation", "test")]
        if all(p.exists() for p in ps):
            out.append((base, ps))
    return out


def load_neuron_cell(model, task, baseline, paths):
    """Validation + test neuron-level runs pooled into one Cell-like object (the protocol ranks by |RelP| at endpoint A)."""
    dfs = []
    for p in paths:
        x = pd.read_parquet(p)
        x["split"] = "validation" if "/validation/" in str(p) else "test"
        dfs.append(x)
    df = pd.concat(dfs, ignore_index=True)
    df["unit"] = "neuron"
    tmp = OUT / f".tmp_neuron_{model}_{task}_{baseline}.parquet"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(tmp, index=False)
    c = Cell(tmp, model, task, f"protocol_neuron_{baseline}")
    tmp.unlink()
    return c


# ------------------------------------------------------------------------------------------------------------- routes
@lru_cache(maxsize=None)
def routes(model, task):
    """(topA, topB) int16 [L, rows, T, k] of every SVA row (discovery 0-299, validation 300-339, test 340-379) from
    patch_full/routes.pt, and the row_id of each row. Dense models: constant expert 0."""
    d = cell_dir(model, task) / "patch_full"
    i = task_info(model, task)
    ids = row_ids(model, task)
    if not ARCH[model]["moe"] or not (d / "routes.pt").exists():
        n = len(ids) if ids is not None else 380
        z = np.zeros((i["L"], n, i["T"], 1), dtype=np.int16)
        return z, z, ids
    import torch
    ta, tb = torch.load(d / "routes.pt", weights_only=True)
    return ta.numpy().astype(np.int16), tb.numpy().astype(np.int16), ids


@lru_cache(maxsize=None)
def row_ids(model, task):
    """row index -> row_id of patch_full (manifest order: discovery, validation, test)."""
    d = cell_dir(model, task) / "patch_full"
    fs = sorted(glob.glob(str(d / "part_*.parquet")))
    if not fs:
        return None
    import pyarrow.dataset as ds
    t = ds.dataset(fs).to_table(columns=["row", "row_id"]).to_pandas().drop_duplicates("row")
    return t.sort_values("row").row_id.tolist()


@lru_cache(maxsize=None)
def routed_sets(model, task):
    """Per row: bool [L, T, E] routed at A or B ('in the pair') and at A, restricted to non-special positions; eligible units
    = routed at A or B in any discovery row (= the protocol's support for q != 0)."""
    i = task_info(model, task)
    ta, tb, ids = routes(model, task)
    L, n, T, k = ta.shape
    E = i["E"]
    pool = np.zeros(T, bool)
    pool[i["pool"]] = True
    ra = np.zeros((n, L, T, E), bool)
    rb = np.zeros((n, L, T, E), bool)
    li, ni, ti, ki = np.indices(ta.shape)
    ra[ni.ravel(), li.ravel(), ti.ravel(), ta.ravel()] = True
    rb[ni.ravel(), li.ravel(), ti.ravel(), tb.ravel()] = True
    ra &= pool[None, None, :, None]
    rb &= pool[None, None, :, None]
    ndisc = 300 if n >= 300 else n
    elig = (ra[:ndisc] | rb[:ndisc]).any(0)
    return ra, rb, elig, ids


def heldout_index(model, task, rid_list):
    ids = routes(model, task)[2]
    if ids is None:
        return None
    pos = {r: j for j, r in enumerate(ids)}
    return np.array([pos[r] for r in rid_list])


def flags_of(sets_flat, model, task):
    """bool [n_sets, L*T*E] from lists of flat indices."""
    i = task_info(model, task)
    N = i["L"] * i["T"] * i["E"]
    out = np.zeros((len(sets_flat), N), bool)
    for j, s in enumerate(sets_flat):
        out[j, np.asarray(s, dtype=np.int64)] = True
    return out


def denominators(model, task, held_rows):
    """Unit counts per held-out row: all = L x T_ns x E; routed (pair) = |routed at A or B|; routed_A; neurons likewise x I."""
    i = task_info(model, task)
    ra, rb, elig, _ = routed_sets(model, task)
    hi = heldout_index(model, task, held_rows)
    all_units = i["L"] * i["T_ns"] * i["E"]
    if hi is None:                                                       # no routes on disk (dense): every unit routed
        rp = np.full(len(held_rows), i["L"] * i["T_ns"] * i["k"])
        return dict(all=all_units, routed=rp.astype(float), routed_A=rp.astype(float), elig=None, ra=None, rpair=None)
    rpair = (ra[hi] | rb[hi]).reshape(len(hi), -1)
    rA = ra[hi].reshape(len(hi), -1)
    return dict(all=all_units, routed=rpair.sum(1).astype(float), routed_A=rA.sum(1).astype(float), elig=elig.reshape(-1),
                ra=rA, rpair=rpair)


def eligible_count(model, task):
    return int(routed_sets(model, task)[2].sum())


# ------------------------------------------------------------------------------------------------------------- misc
def first_negative_rank(scores_by_unit: pd.Series, order_units) -> int:
    v = scores_by_unit.reindex(order_units).to_numpy()
    neg = np.where(v < 0)[0]
    return int(neg[0]) + 1 if len(neg) else 10 ** 6


def done_lines(tag: str):
    """PROGRESS lines of another agent that announce finished data, e.g. tag='[p10-x1] DONE X1'."""
    if not PROGRESS.exists():
        return []
    return [ln.strip() for ln in PROGRESS.read_text().splitlines() if tag in ln]


def nonsva_kr_paths():
    """X1 outputs (agent p10-x1): results/relp_p{8,9}/<model>/<task>/addback_kr/interventions.parquet."""
    out = []
    for p in sorted(glob.glob(str(ROOT / "results/relp_p[89]/*/*/addback_kr/interventions.parquet"))):
        parts = Path(p).parts
        model, task = parts[-4], parts[-3]
        if complete(Path(p).parent):
            out.append((model, task, Path(p)))
    return out


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ------------------------------------------------------------------------------------------------------------- areas
EMPTY = {"denoise": 0.0, "noise": 0.0, "keep": 0.0, "remove": 1.0, "keep_cf": 0.0, "remove_cf": 1.0}   # empty-set values
GRIDS = {   # name -> (x column, low end, high end, points); log-uniform grids, f = empty-set value below the smallest set
    "logK": ("K", 1.0, 200.0, 41),                      # count axis K = 1 ... 200 (Phase 9's AUC range)
    "routed": ("frac_routed", 1e-3, 1.0, 31),           # share of the pair's routed units, MIB's 0.001 ... 1 on a log grid
    "all": ("frac_all", 1e-5, 1.0, 51),                 # share of all (layer, position, expert) units of the prompt
    "logK1000": ("K", 1.0, 1000.0, 46),                 # neuron level: K = 1 ... 1000 neurons (the protocol's budgets)
}


def on_grid(x, y, kind, xs, below="empty"):
    """A curve's value on the points xs (log-linear interpolation; below the smallest measured x: the empty set's value, or
    NaN with below='nan'; above the largest: NaN)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    o = np.argsort(x)
    x, y = x[o], y[o]
    f = np.interp(np.log(xs), np.log(x), y)
    f[xs < x[0]] = EMPTY[kind] if below == "empty" else np.nan
    f[xs > x[-1] * 1.0000001] = np.nan
    return f


def curve_area(x, y, kind, grid):
    """Mean of f over a log-uniform grid (= normalised area over log x). x, y: the measured points of one curve (budgets and the
    'all' point); f below the smallest measured x = the empty set's value; between points: linear in log x; above the largest
    measured x: the value there (adding never-routed units changes nothing)."""
    col, lo, hi, n = GRIDS[grid]
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    if len(x) == 0:
        return np.nan
    o = np.argsort(x)
    x, y = x[o], y[o]
    g = np.logspace(np.log10(lo), np.log10(hi), n)
    f = np.interp(np.log(g), np.log(x), y)
    f[g < x[0]] = EMPTY[kind]
    return float(f.mean())
