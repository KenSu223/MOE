"""Phase 10 (p10-llamamoe): model registry and small helpers shared by the scripts/relp_p10_llamamoe_*.py tools."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUB = Path(os.environ.get("HF_HOME", "/opt/dlami/nvme/hf")) / "hub"


def snap(repo: str, rev: str) -> Path:
    return HUB / f"models--{repo.replace('/', '--')}" / "snapshots" / rev


# key -> (repository, revision, kind, label)
MODELS = {
    "llamamoe2_top2": ("llama-moe/LLaMA-MoE-v2-3_8B-2_8-sft", "4f1c13a24d3fdd3f074c965194c5b67870fcbcab", "moe",
                       "LLaMA-MoE-v2 8 experts top-2"),
    "llamamoe2_res": ("llama-moe/LLaMA-MoE-v2-3_8B-residual-sft", "a7c9b55c155a64d21a810cfe26ddeee74998b202", "moe",
                      "LLaMA-MoE-v2 7 experts top-1 + residual MLP"),
    "llama3_8b_instruct": ("NousResearch/Meta-Llama-3-8B-Instruct", "53346005fb0ef11d3b6a83b12c895cca40156b6c", "dense",
                           "Llama-3-8B-Instruct (dense parent)"),
    "llama31_8b": ("NousResearch/Meta-Llama-3.1-8B", "1f47e50cdbe801ad8a5174156ec3a0655108fb9f", "dense",
                   "Llama-3.1-8B (RelP paper's model; p10-llama)"),
}
TASKS = ("simple", "nounpp", "rc", "within_rc")
SPLITS = ("discovery", "calibration", "validation", "test")


OWN = ("llamamoe2_top2", "llamamoe2_res", "llama3_8b_instruct")
ANALYSIS = ROOT / "results/relp_sva_moe/llamamoe_analysis"


def competence_dir(key: str) -> Path:
    """This agent's competence scans: results/relp_sva_moe/<key>/competence for its own models, the analysis directory for
    the others (Llama-3.1-8B's run directory belongs to agent p10-llama)."""
    return ROOT / "results/relp_sva_moe" / key / "competence" if key in OWN else ANALYSIS / f"competence_{key}"


def model_dir(key: str) -> Path:
    repo, rev, _, _ = MODELS[key]
    return snap(repo, rev)


def manifest_dir(key: str) -> Path:
    return ROOT / "data/relp_sva" / f"{key}_paper_v1"


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def progress(msg: str) -> None:
    with open(ROOT / "logs/PROGRESS.md", "a") as f:
        f.write(f"{utc()} [p10-llamamoe] {msg}\n")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


def load_engine(key_or_dir, device="cuda", dtype=None, rules=False):
    """LLaMA-MoE -> relp_moe_llamamoe engines; Llama dense -> p10-llama's engines (scripts/relp_p10_llama_engine.py)."""
    import sys
    import torch
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    from moetrace import relp_moe_llamamoe as LM
    import relp_p10_llama_engine as LL
    d = model_dir(key_or_dir) if key_or_dir in MODELS else Path(key_or_dir)
    dtype = dtype or torch.bfloat16
    if LM.is_llamamoe_dir(d):
        return LM.load_engine(d, device, dtype, rules)
    return LL.load_engine(d, device, dtype, rules)
