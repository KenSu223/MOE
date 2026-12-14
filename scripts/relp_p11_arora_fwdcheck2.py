#!/usr/bin/env python3
"""Phase 11 X1 (agent p11-arora): native-forward check of the Gemma-2 replacement model (our port of the authors' RelP rules,
scripts/relp_p11_arora.py port_replacement), requested by the coordinator before Gemma numbers are reported as final.

For each model: the plain HF model (eager attention, bf16) and the replacement model built from the SAME weights in place, on the authors'
40 test pairs of one SVA task (their selection), final-position logits:
  (1) 'exact gate': the port with the gate value computed exactly (value act(z), gradient act(z)/z frozen, as their rule) - every other
      piece of the port (four RMSNorms per layer + final norm with eps and the (1 + weight) convention in fp32, attention incl. softcap,
      final logit softcap) returns the exact HF value, so the logits must be bit-identical to the plain model;
  (2) 'their gate rule': the port as used in the runs (a = z * (act(z) / (z + 1e-10)), the authors' RelPGradMLP / RelPCfMLP value), whose
      bf16 rounding is the only forward deviation; reported with the same check of the authors' own Llama replacement model for scale.
Also records how each norm is read (eps attribute, weight offset) so the convention is on file. Runs in the authors' environment.
Output: results/relp_p11/arora/verify/fwdcheck2_<model>.json (passed = (1) bit-identical and (2) max |margin diff| <= 4 bf16 steps of the
largest logit)."""
import json
import sys
import types
from pathlib import Path

sys.path.insert(0, "/home/ubuntu/MOE/scripts")
import relp_p11_arora as D  # noqa: E402


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--task", default="nounpp")
    a = p.parse_args()
    D.setup("relp_cf", a.model)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nnsight import LanguageModel
    from circuits.utils.data_loading_utils import load_examples_helper
    import circuits.tracing.grad as G
    import os
    mid = D.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(mid, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    hf = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
    lm0 = LanguageModel(hf, tokenizer=tok, device_map="auto", dispatch=True)
    os.chdir(D.REPO)
    ex = load_examples_helper(a.task, str(D.REPO / f"data/feature_circuits/{a.task}_test.json"), 40, lm0, use_min_length_only=True,
                              allow_length_mismatch=False)
    ids = tok([e["clean_prefix"] for e in ex], return_tensors="pt").to("cuda")
    ca = torch.tensor([tok(e["clean_answer"]).input_ids[-1] for e in ex], device="cuda")
    pa = torch.tensor([tok(e["patch_answer"]).input_ids[-1] for e in ex], device="cuda")

    def run(m):
        with torch.no_grad():
            lg = m(**ids).logits[:, -1, :]
        mg = (lg.float().gather(1, ca[:, None]) - lg.float().gather(1, pa[:, None])).squeeze(1)
        return lg.detach().clone(), mg.cpu()
    lg0, m0 = run(hf)
    out = dict(model=a.model, task=a.task, n=len(ex), plain_margin_mean=float(m0.mean()), logit_max=float(lg0.float().abs().max()))
    hf = G.stop_nonlinear_grad(hf, use_relp_grad=True, use_half_rule=True)
    norms = [mm for mm in hf.modules() if type(mm).__name__ == "STNorm"]
    out["norm_convention"] = sorted({f"{type(n.norm).__name__}: eps={n.eps} from '{'variance_epsilon' if hasattr(n.norm, 'variance_epsilon') else 'eps'}', weight offset {n.offset}" for n in norms})
    out["n_norms_wrapped"] = len(norms)
    out["final_logit_softcap_wrapped"] = type(hf.lm_head).__name__
    cf = list(D.CF_MODULES)
    C = D.make_classes()
    for mm in cf:
        mm.mode = "record"

    def exact_forward(self, x):
        z = self.mlp.gate_proj(x)
        coeff = (self.mlp.act_fn(z) / (z + 1e-10)).detach()
        a_ = C["ValueGrad"].apply(z, self.mlp.act_fn(z), coeff.float())          # value act(z) exactly, gradient = their frozen ratio
        b_ = self.mlp.up_proj(x)
        return self.mlp.down_proj(a_ * b_)
    orig_fw = {id(mm): mm.forward for mm in cf}
    for mm in cf:
        mm.forward = types.MethodType(exact_forward, mm)
    lg1, m1 = run(hf)
    for mm in cf:
        mm.forward = orig_fw[id(mm)]
    lg2, m2 = run(hf)
    ulp = 2.0 ** (torch.floor(torch.log2(torch.tensor(out["logit_max"]))).item() - 7)       # bf16 step at the largest logit
    out.update(exact_gate=dict(bit_identical_logits=bool(torch.equal(lg1, lg0)), max_abs_logit_diff=float((lg1.float() - lg0.float()).abs().max()),
                               max_abs_margin_diff=float((m1 - m0).abs().max())),
               their_gate_rule=dict(max_abs_logit_diff=float((lg2.float() - lg0.float()).abs().max()), max_abs_margin_diff=float((m2 - m0).abs().max()),
                                    mean_margin_diff=float((m2 - m0).mean()), bf16_step_at_max_logit=ulp))
    out["passed"] = bool(out["exact_gate"]["bit_identical_logits"] and out["their_gate_rule"]["max_abs_margin_diff"] <= 4 * ulp)
    out.update(D.env_versions())
    f = D.OUT / f"verify/fwdcheck2_{a.model}.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
