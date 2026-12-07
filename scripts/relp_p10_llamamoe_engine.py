#!/usr/bin/env python3
"""Phase 10 (p10-llamamoe): runner adapter for LLaMA-MoE v2 checkpoints (moetrace/relp_moe_llamamoe.py).

Usage:  python scripts/relp_p10_llamamoe_engine.py [--runner NAME] <the runner's own arguments>
NAME = relp_sva_moe_run (default; verify / score / evaluate / evaluate-multi), relp_moe_compare_run, relp_moe_p8_run,
relp_moe_p8_run3, relp_moe_p9_run, relp_moe_p9_run4. The runner's main() runs unchanged. The adapter = agent p10-llama's
scripts/relp_p10_llama_engine.py (dense Qwen3 / Mistral / Llama dispatch on top of scripts/relp_dense_verify.py; MoE
checkpoints get the original classes) + LLaMA-MoE dispatch, which only acts on LLaMA-MoE v2 checkpoints:
  1. engine construction: StreamRelP(...) / RuleRelP(...) inside the runners resolve to LlamaMoeStreamRelP / LlamaMoeRuleRelP
     for LLaMA-MoE configs (Mixtral architecture name + scale_factor / moe_type);
  2. relp_moe_p8's module functions _weights_on_set, _experts_gate, _expert_out, _apply_mix and gate_probe dispatch LLaMA-MoE
     engines to their LLaMA-MoE versions (relp_moe_llamamoe.install_p8_dispatch; other engines get the previous function);
  3. relp_sva_moe_run.identity(m, ...) adds relp_moe_llamamoe.identity_extra(m) (engine module sha256, the checkpoint's custom
     modeling_mixtral.py sha256, scale / experts), so a verification is bound to this engine and every later command must go
     through this adapter as well (the plain runner computes another identity and refuses the verification).
The dense parent (NousResearch/Meta-Llama-3-8B-Instruct, LlamaForCausalLM) runs through the same adapter (p10-llama's classes).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def install():
    """p10-llama's install() + LLaMA-MoE dispatch (module docstring). Returns relp_sva_moe_run."""
    from moetrace import relp_moe_llamamoe as LM   # binds the original engine classes before any factory replaces them
    import relp_p10_llama_engine as LL
    from moetrace import relp_moe_p8, relp_moe_stream
    R = LL.install()
    prev_s, prev_r = relp_moe_stream.StreamRelP, relp_moe_p8.RuleRelP

    def factory(prev, rules):
        def make(model_dir, device="cuda", dtype=torch.bfloat16):
            if LM.is_llamamoe_dir(model_dir):
                return (LM.LlamaMoeRuleRelP if rules else LM.LlamaMoeStreamRelP)(str(model_dir), device, dtype)
            return prev(model_dir, device=device, dtype=dtype)
        make.__name__ = getattr(prev, "__name__", "make")
        return make
    relp_moe_stream.StreamRelP = factory(prev_s, False)
    relp_moe_p8.RuleRelP = factory(prev_r, True)
    LM.install_p8_dispatch()
    prev_identity = R.identity
    R.identity = lambda m, model_dir, S: {**prev_identity(m, model_dir, S), **LM.identity_extra(m)}
    return R


def main(argv):
    import relp_dense_verify as V
    runner = "relp_sva_moe_run"
    if argv[:1] == ["--runner"]:
        runner, argv = argv[1], argv[2:]
    if runner not in V.RUNNERS:
        raise SystemExit(f"--runner must be one of {V.RUNNERS}")
    R = install()
    mod = R if runner == "relp_sva_moe_run" else importlib.import_module(runner)
    sys.argv = [str(ROOT / "scripts" / f"{runner}.py")] + list(argv)
    mod.main()


if __name__ == "__main__":
    main(sys.argv[1:])
