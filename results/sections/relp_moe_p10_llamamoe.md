# Phase 10: the Llama-family MoE (LLaMA-MoE v2) next to its dense parent

Agent p10-llamamoe, 2026-11-23 to 2026-11-29. Plan: docs/relp_moe_phase10_plan.md section 11.6; model choice:
docs/lit/llama_moe_candidates.md. All tables: `results/tables/relp_moe_p10_llamamoe.md` (script `scripts/relp_p10_llamamoe_analyze.py`,
CPU, re-runnable); figures `results/figures/relp_moe_p10_llamamoe_{curves,early}.png`. GPU: ~6.7 h of queue jobs for the three models
(SVA ~3.4 h, step-4 ~3.2 h, checks / scans / tests ~0.1 h), 286 jobs, 2 failures (first test run; one step-4 OOM, re-run).

**Main results.**
1. **No single layer-0 expert in either LLaMA-MoE checkpoint.** The dense parent's layer-0 MLP at the changed noun carries 0.93 of the
   SVA difference (one unit). Top-2 splits it over two routed experts (L0E4 0.11, L0E5 0.17) and a layer-1 expert (L1E3 0.22). These
   units are strongly non-additive: the whole layer-0 MoE carries 0.70. In the top-1 + residual model, the **always-on residual MLP**
   carries it (L0E7 0.62 of 0.80 for layer 0); the routed expert at layer 0 (always E5, for both the singular and the plural noun)
   carries nothing. So within one family, top-2 routing does not produce a Mixtral-L0E002-like expert. The single early expert
   appears where an unrouted (always-on) MLP exists.
2. **The method ranking matches Phase 9.** On held-out rescue at K = 5:
   - IG over the inputs: 0.92 / 0.94 / 0.99 (top-2 / top-1 + residual / dense parent);
   - exact single patches: 0.87 / 0.85 / 0.98;
   - RelP: 0.53 / 0.67 / 0.77.

   RelP catches up by K = 20 (0.96 / 0.98 / 1.00). RelP misses the early site in every model (layers 0-2 sum 0.7-0.9 of 7-8 logits).
   The router plays no part in that miss (later routing <= 2 % of the gap). The miss is the half rule in the dense parent and in the
   residual MLP (71-72 %), and the expert nonlinearity / norms in top-2 (80 %), as in Mixtral (72 %).
3. **Phase 9's "MoE needs more neurons, shares them less" does not hold in this family.**
   - Neurons for 80 % rescue on SVA: 31-53 (top-2) and 27-45 (top-1 + residual) vs 32-40 (dense parent). Mixtral needs 2.4-3.6x
     Mistral's.
   - Cross-task Jaccard of the top-1,000 final-token neurons on the four step-4 tasks all three have: 0.068 / 0.071 (MoE) vs 0.059
     (dense parent). Mixtral vs Mistral on the same four tasks: 0.002 vs 0.020.

   LLaMA-MoE keeps its parent's neuron pool (8 x 1,792 = 14,336 per layer), whereas Mixtral has 8x Mistral's. So the Phase-9 contrast
   is a pool-size / training-history effect of the Mixtral pair, not an effect of routing as such.

## 1. Models and provenance

| key | repository @ revision | what it is |
|---|---|---|
| llamamoe2_top2 | llama-moe/LLaMA-MoE-v2-3_8B-2_8-sft @ 4f1c13a2 | Llama-3-8B-Instruct MLP (14,336 neurons) cut into 8 experts of 1,792 neurons, top-2 router, SFT only |
| llamamoe2_res | llama-moe/LLaMA-MoE-v2-3_8B-residual-sft @ a7c9b55c | the same parent: 1,792 "most shared" neurons as an always-on residual MLP + 7 routed experts, top-1 |
| llama3_8b_instruct | NousResearch/Meta-Llama-3-8B-Instruct @ 53346005 | the exact dense parent |
| llama31_8b | NousResearch/Meta-Llama-3.1-8B @ 1f47e50c | the RelP paper's model (agent p10-llama), reference |

- NousResearch/Meta-Llama-3-8B-Instruct @ 53346005 equals the gated meta-llama/Meta-Llama-3-8B-Instruct file for file. Every shard,
  the config, the tokenizer files, the licence and the use policy have the same git blob id, i.e. the same LFS pointer, sha256 and
  size (Hugging Face API without authentication). After the download every local shard of the three repos matched its listed LFS
  sha256 and every small file its blob id (`scripts/relp_p10_llamamoe_hfapi.py pre|post`;
  `results/relp_sva_moe/<key>/provenance/{api_pre,local_post}.json`).
- Pins: `data/relp_sva/models.lock.json` (keys llamamoe2_top2, llamamoe2_res, llama3_8b_instruct; via `scripts/relp_moe_p9_lock.py`).
- The three tokenizers equal Meta-Llama-3-8B's `tokenizer.json`. The SVA manifests `data/relp_sva/<key>_paper_v1` equal
  Llama-3.1-8B's row for row: ids, targets, foils and masks; 300 / 40 / 40 / 40 rows per task; `<|begin_of_text|>` kept, as the
  tokenizer adds it.

## 2. Architecture, read from the checkpoints' own code

The checkpoints ship their own `modeling_mixtral.py` (auto_map; written for transformers 4.42.4). The two repos' files differ only in
unused attention-MoE / generation code and in where the 4-D mask helper is imported from. All points of the research note were confirmed:

- **Router** (`MixtralSparseMoeBlock`, moe_type `modulelist`): bf16 logits -> softmax in fp32 over the routed experts -> top-k ->
  renormalised -> cast to bf16. Each expert's output is multiplied by **w_e x scale_factor**, with scale_factor = 4.0. The outputs are
  added with bf16 `index_add_` in ascending expert order. In the top-1 model the renormalised weight is identically 1, so the routed
  output is 4 E(x).
- **Residual MLP** (residual model only): `mlp_residual` (SwiGLU, 1,792 wide) runs on the same post-attention-normed input. It is
  unscaled and added after the routed sum.
- **Attention**: Mistral-style eager attention (no q / k norm, no bias, 32 / 8 heads, head_dim 128), scores divided by
  `math.sqrt(128)`; `sliding_window` 4096 has no effect on SVA prompts. The repo's `MixtralConfig` reports
  **flash_attention_2 when no implementation is set**. An `attn_implementation="eager"` argument of `from_pretrained` is lost: the
  config's `__init__` stores it before `PretrainedConfig.__init__` resets the field. The reference therefore sets eager on the config
  object.
- **RoPE**: Llama-3, theta 5e5, no scaling. The cos / sin cache is built on the CPU in fp32 at `__init__` and cast to the model dtype.
- **Pitfall confirmed**: transformers' own `MixtralForCausalLM` loads these checkpoints without `trust_remote_code` and without an
  error, but it ignores `scale_factor` and drops `mlp_residual`, giving a different model (test `test_native_mixtral_is_another_model`).
  The plain Phase-7 runner would build that reading. It is never used for these models: its verification identity differs, so the
  adapter's later commands refuse it.

## 3. Engine and verification

`moetrace/relp_moe_llamamoe.py` subclasses the verified streamed engine (`StreamRelP`, `RuleRelP`); no engine file was edited. Runner
adapter: `scripts/relp_p10_llamamoe_engine.py` (= p10-llama's Llama adapter + LLaMA-MoE dispatch). The dense parent runs through it
with p10-llama's Llama classes.

- **Units.** The residual MLP is engine expert 7 of the residual model (7 routed + 1; 2 slots: the top-1 slot and an always-on slot
  with weight 1). It is an always-routed expert with q, contributions and RelP scores (half rule inside it like any expert), and every
  patch kind treats it as an expert routed in both runs. The engine's routing weight is the output multiplier, 4 x the renormalised
  probability, so routing-weight L1 diagnostics are in units of 4 x probability; the probe's tv_w is in probability units.
- **Numerics.** Separate gate / up projections, routing weights cast before the scale, and RoPE tables built as the repo builds them.
  Division by sqrt(128) = multiplication by 128^-0.5 on CUDA (tested).
- **Dispatch.** The relp_moe_p8 module functions that compute routing or expert outputs outside the engine get LLaMA-MoE versions at
  run time: `_weights_on_set`, `_experts_gate`, `_expert_out`, `_apply_mix` (renorm mode: the residual MLP sits outside the weight
  sums) and `gate_probe`.
- **Verification.**
  - Tests: `tests/test_relp_moe_llamamoe.py`, 41/41 pass, on tiny random checkpoints of both variants in the released format.
    - The forward equals the repo's classes in-process and the full model under transformers 4.42.4 (`.venv-llamamoe`, Python 3.12,
      torch 2.15.0+cu132, `trust_remote_code`), bit for bit in bf16 and fp32.
    - RelP equals an all-expert autograd reference; finite differences match the frozen models.
    - Every patch tool (overrides, patch_p8 with all freeze variants, neuron units, lockstep, evaluate_roles, all five evaluate_mix
      semantics) equals its reference.
    - The CLI runs through the adapter (verify / score / evaluate-multi / probe).
  - Real checkpoints:
    - `hfcheck` against the full model under transformers 4.42.4 (no missing or unexpected weights): **bit-identical** for both MoEs
      (20 batches each: 40-row task batches and single rows; metric, final residual, every layer's MoE output, top-k sets and
      multipliers; `results/relp_sva_moe/<key>/hfcheck/summary.md`).
    - The protocol `verify` passes 1444/1444 checks with max |engine - native| = 0 for all 3 models x 4 tasks.

## 4. Competence (SVA, behaviour only)

A pair passes when F_A >= 1 and F_B <= -1. Scan: the 420 manifest rows per task, plus up to 2,000 rows from the source pool of each
task (`scripts/relp_p10_llamamoe_competence.py`).

| task | top-2 | top-1 + residual | Llama-3-8B-Instruct | Llama-3.1-8B |
|---|---|---|---|---|
| simple | 420/420 | 420/420 | 410/420 | 420/420 |
| nounpp | 346/420 (0.82) | 278/420 (0.66) | 373/420 (0.89) | 365/420 (0.87) |
| rc | 236/420 (0.56) | 262/420 (0.62) | 391/420 (0.93) | 393/420 (0.94) |
| within_rc | 351/420 (0.84) | 375/420 (0.89) | 404/420 (0.96) | 393/420 (0.94) |

Both MoE checkpoints are clearly worse than their parent on agreement across a relative clause (rc), but they are not incompetent.
- Mean F_A - F_B is 4.6-12 logits in every task.
- The source pool holds roughly 1,000-16,000 usable pairs per task, except simple, which has only 131 distinct pairs for every model.

The stop rule did not fire. The gate (`scripts/relp_p10_llamamoe_gate.py`; >= 3 of 4 tasks below 0.5, or a mean difference < 1 logit)
passed both MoEs. As for every model before, the protocol uses all manifest rows, not only the competent ones.

## 5. SVA: method comparison

Format of `results/tables/relp_moe_p9_cmp.md`: held-out validation + test pairs, expert-position units, mean of the 4 tasks; RelP =
endpoint B. The last two columns are the Phase-9 top-2 / dense reference pair. Dense rows have no random control (the MLP-level random
set equals the RelP set). **Unit size differs:** a dense unit is a whole 14,336-neuron MLP at one position, a LLaMA-MoE unit one
1,792-neuron expert. Compare dense and MoE columns by the ranking of the methods within a column, not by the levels.

**Rescue at K = 5**

| method | top-2 | top-1 + res. | Llama-3-8B-Instr. | Llama-3.1-8B | Mixtral-8x7B | Mistral-7B |
|---|---|---|---|---|---|---|
| Exact patching, one unit at a time | 0.869 | 0.849 | 0.982 | 0.978 | 0.973 | 0.699 |
| RelP, one point | 0.529 | 0.674 | 0.767 | 0.669 | 0.402 | 0.523 |
| Gradient, one point, router frozen | 0.516 | 0.613 | 0.692 | 0.665 | 0.401 | 0.523 |
| RelP, 8-step path | 0.756 | 0.856 | 0.982 | 0.980 | 0.727 | 0.633 |
| Gradient, 8-step path, router frozen | 0.897 | 0.943 | 0.983 | 0.974 | 0.974 | 0.973 |
| IG over inputs, standard form (8 steps) | **0.918** | **0.943** | **0.989** | **0.987** | 0.978 | 0.974 |
| IG over inputs, path-integral form (8 steps) | 0.899 | 0.947 | 0.983 | 0.974 | 0.973 | 0.973 |
| Lu's layer-first order | 0.608 | 0.666 | 0.827 | 0.814 | 0.586 | 0.615 |
| Random (matched) | 0.233 | 0.379 | | | 0.118 | |

**Rescue at K = 20**

| method | top-2 | top-1 + res. | Llama-3-8B-Instr. | Llama-3.1-8B | Mixtral-8x7B | Mistral-7B |
|---|---|---|---|---|---|---|
| Exact patching, one unit at a time | 0.968 | 0.972 | 0.996 | 0.996 | 0.983 | 0.991 |
| RelP, one point | 0.955 | 0.975 | 0.995 | 0.994 | 0.936 | 0.958 |
| Gradient, one point, router frozen | 0.811 | 0.846 | 0.959 | 0.985 | 0.825 | 0.899 |
| IG over inputs, standard form (8 steps) | 0.984 | 0.997 | 0.997 | 0.997 | 0.994 | 0.997 |
| Lu's layer-first order | 0.812 | 0.846 | 0.907 | 0.902 | 0.697 | 0.829 |
| Random (matched) | 0.713 | 0.753 | | | 0.313 | |

**Faithfulness (RelP paper, keep; mean baseline) at K = 20 / completeness (remove; lower is better) at K = 20**

| method | top-2 | top-1 + res. | Llama-3-8B-Instr. | Llama-3.1-8B | Mixtral-8x7B | Mistral-7B |
|---|---|---|---|---|---|---|
| Exact, faithfulness / completeness | 0.457 / 0.136 | 0.584 / 0.101 | 0.499 / 0.021 | 0.478 / 0.028 | 0.128 / 0.356 | 0.502 / 0.179 |
| RelP | 0.524 / 0.145 | 0.619 / 0.086 | 0.529 / 0.019 | 0.430 / 0.025 | 0.053 / 0.345 | 0.291 / 0.172 |
| RelP, 8-step path | 0.760 / 0.108 | 0.817 / 0.072 | 0.678 / 0.016 | 0.649 / 0.016 | 0.154 / 0.249 | 0.731 / 0.115 |
| IG over inputs, standard form | 0.587 / 0.095 | 0.768 / 0.049 | 0.676 / 0.007 | 0.624 / 0.014 | 0.124 / 0.201 | 0.547 / 0.068 |
| Random (matched) | 0.097 / 0.522 | 0.050 / 0.436 | | | 0.005 / 0.759 | |

The full set (K = 50, all rows) is in the tables file; curves are in `relp_moe_p10_llamamoe_curves.png`.

- **Same ranking as in every Phase-9 model.** IG over the inputs (standard form) is best or tied at every K, and exact single patches
  come second at K = 5. One-point RelP and the plain gradient trail at K = 5 and catch up by K = 20. Lu's layer-first order is the
  worst effect-based ranking.
- **The gap at small K is larger in the MoEs than in their parent** (RelP at K = 5: 0.53 top-2, 0.67 top-1 + residual, 0.77 dense),
  for the reason in section 6.
- **Mixtral's collapse of mean-baseline faithfulness is not a top-2 property.** At K = 20, Mixtral reaches 0.05 (RelP) and 0.13
  (exact); LLaMA-MoE top-2 reaches 0.52 and 0.46, at its parent's level.
- **Completeness needs more MoE units than dense units** at the same K: 0.09-0.15 vs 0.02. At equal K the MoE units hold 1/8 of a
  dense unit's neurons.
- **The matched random control is weak in these models** (0.71-0.75 at K = 20). Each (layer, position) site has only two candidate
  units (2 routed of 8; or routed + residual), so a random set placed at the RelP set's sites often contains the same units.
- **Top units.**
  - Top-2: L31E6 at the final token is the top unit of exact patching and RelP in 4/4 tasks.
  - Top-1 + residual: the residual MLP dominates late too. L31E7 at the final token is RelP's top unit in 4/4 tasks, and the
    residual MLP holds 10-14 of the exact top 20. The exact top-1 is the early L0E7.
  - Dense parent: the exact top-1 is the layer-0 MLP at the noun (6.5-9.8 logits); RelP's top-1 is the layer-31 MLP at the final token.

## 6. The early site, and top-2 vs top-1 + residual (the "Mixtral routes 2 experts" question within one family)

Exact denoise patches at the changed noun, discovery means, share of F_A - F_B, mean of 4 tasks
(`relp_moe_p10_llamamoe_early.png`, `results/relp_sva_moe/llamamoe_analysis/early_experts.parquet`):

| model | whole layer 0 | best single unit at layer 0 | routed at A / B | whole layer 1 | best layer-1 unit |
|---|---|---|---|---|---|
| Llama-3-8B-Instruct (dense parent) | 0.93 | the MLP 0.93 | - | 0.03 | - |
| Llama-3.1-8B | 0.92 | the MLP 0.92 | - | 0.02 | - |
| LLaMA-MoE top-1 + residual | 0.80 | **residual MLP E7 0.62** (routed E5: 0.01) | E5 for every noun, both forms | 0.09 | E7 0.03 |
| LLaMA-MoE top-2 | 0.70 | E5 0.17, E4 0.11 | E4 always; second slot noun-dependent (E5 in ~47 %) | 0.23 | **E3 0.22** (always routed) |
| Mixtral-8x7B (Phase 7-9) | ~0.98 | **E2 0.96** | E2 in both runs | small | - |

- **Top-2 has no single early expert.**
  - Its layer-0 effect is spread over the two routed slots and partly moved into layer 1. In 31-39 % of the pairs the singular and
    the plural noun route to different layer-0 sets.
  - The singles are strongly non-additive: the sum of single layer-0 experts is 1.3-3.3 logits against 3.0-7.7 for the whole
    layer-0 MoE.
  - This is the Mixtral-8x22B pattern of Phase 9 (E7 + a noun-dependent second slot), not Mixtral-8x7B's L0E002.
- **Top-1 + residual moves the early site into the always-on residual MLP.** The routed layer-0 expert is the same for every noun and
  carries nothing. The residual MLP alone restores 0.62 of the difference: one unit, like the dense parent's layer-0 MLP.
- **Reading for the top-k confound.** Within one parent, the number of routed experts does not by itself create a single early
  expert: top-2 spreads the effect. A single early unit appears where an MLP is always on (residual MLP; dense MLP). Mixtral's L0E002
  is therefore a property of Mixtral's expert (a full 14,336-wide MLP that the early token's features land in), not of top-2 routing
  in general. This rests on one family and two checkpoints.
- **Why RelP misses the early site.** The gap between the exact effect and RelP at layer 0 was decomposed by re-running the patches
  with later quantities frozen, as in Phase 8 (`p8_freeze`; summed over 4 tasks; `llamamoe_analysis/freeze_early.parquet`):

  | unit | exact | RelP | later routing | attention | norm + nonlinearity | half rule |
  |---|---|---|---|---|---|---|
  | dense parent, layer-0 MLP | 30.8 | 1.5 | 0 % | 1 % | 28 % | 71 % |
  | top-1 + residual, residual MLP E7 | 21.5 | 1.4 | 2 % | -2 % | 28 % | 72 % |
  | top-1 + residual, whole layer 0 | 26.9 | 1.7 | 0 % | 1 % | -9 % | 108 % |
  | top-2, whole layer 0 | 20.7 | 1.5 | 0 % | -1 % | 80 % | 20 % |
  | Mixtral-8x7B, whole layer 0 (for comparison) | 31.8 | 0.6 | 1 % | 2 % | 72 % | 25 % |

  The router contributes nothing in this family; Qwen3's early-site gap, by contrast, was 60-87 % later routing.
  - The always-on MLPs (dense, residual) lose the effect mostly to the half rule.
  - The top-2 model loses it mostly to the nonlinearity, as Mixtral does.
  - RelP ranks the best early unit 8th-11th (mean over tasks) in every Llama-family model; IG over the inputs ranks it 1st.

## 7. Neurons needed and cross-task sharing

**Neurons (RelP ranking) for 50 % / 80 % rescue on held-out SVA pairs** (protocol evaluate, zero baseline, log-linear interpolation
between the budgets 1, 5, 10, 50, 100, 200, 500, 1000; this reproduces Phase 9's Mixtral / Mistral numbers exactly):

| task | top-2 | top-1 + residual | Llama-3-8B-Instruct | Llama-3.1-8B | Mixtral-8x7B | Mistral-7B |
|---|---|---|---|---|---|---|
| simple | 11 / 33 | 9 / 27 | 15 / 35 | 15 / 36 | 38 / 137 | 17 / 56 |
| nounpp | 16 / 53 | 8 / 30 | 16 / 40 | 16 / 40 | 76 / 205 | 24 / 73 |
| rc | 9 / 37 | 12 / 45 | 16 / 39 | 16 / 40 | 112 / 319 | 38 / 89 |
| within_rc | 11 / 31 | 9 / 27 | 14 / 32 | 13 / 31 | 24 / 106 | 14 / 38 |

The LLaMA-MoEs need about as many neurons as their parent; the top-1 + residual model needs slightly fewer. Phase 9's "the MoE needs
2.4-3.6x the neurons of its dense model" (Mixtral vs Mistral) does not reproduce in a family where the MoE partitions the parent's neurons.

**Cross-task sharing** of the top final-token neurons on the step-4 tasks: mean pairwise Jaccard of the tasks' top-1,000, and the
share of the union of top-100 neurons that is in one task's top 1,000 only.

| model | own step-4 tasks | Jaccard / one-task share | 4 common tasks (IOI, binding, antonym, property) |
|---|---|---|---|
| LLaMA-MoE top-2 | IOI, binding, antonym, property, induction | 0.080 / 0.62 | 0.068 / 0.73 |
| LLaMA-MoE top-1 + residual | same five | 0.089 / 0.66 | 0.071 / 0.79 |
| Llama-3-8B-Instruct | IOI, binding, antonym, property, WinoGrande e3_e2a | 0.058 / 0.80 | 0.059 / 0.89 |
| Mixtral-8x7B (Phase 9) | all six | 0.010 / 0.89 | 0.002 / 0.99 |
| Mistral-7B (Phase 9) | all six | 0.027 / 0.81 | 0.020 / 0.95 |

Within the Llama family the MoEs reuse their top neurons slightly *more* across tasks than the dense parent does. Mixtral reuses them
far less than Mistral.
- The difference that fits both pairs is the size of the neuron pool. LLaMA-MoE has 14,336 neurons per layer, as its parent; Mixtral
  has 8 x 14,336, against Mistral's 14,336.
- Training history differs too: LLaMA-MoE was SFT-only for ~7-8B tokens; Mixtral's experts were trained separately.
- So "MoE neurons are more task-specific" is not a general property of routing. Like Phase 9's measure, this is a proxy (which neurons
  different tasks rank highly).

**Step-4 tasks per model and why** (`data/relp_p9/<key>_scan/casesets_summary.json`; Phase-6 rules: margin >= 1 both ways for every
built pair of an item, association-neutral items for WinoGrande, >= 64 pairs in discovery + validation):

| model | run (cells) | missing, reason |
|---|---|---|
| top-2 | l_ioi, l_bind, l_ant, l_prop, l_ind (5) | e3_e2a: 296 of 648 pairs pass the margin, but only 55 pairs remain association-neutral (< 64) |
| top-1 + residual | same 5 (l_ant small: 102 discovery rows) | e3_e2a: 268 pass the margin, 17 neutral (< 64) |
| Llama-3-8B-Instruct | l_ioi, l_bind, l_ant, l_prop, e3_e2a (5) | l_ind: only 126 of 1,600 induction pairs pass the margin (26 items, 52 pairs < 64) |

(The skip text in `cells_summary.json` says "OLMoE insufficient"; that label comes from the reused OLMoE code path and refers to the
model named in the file.)
- On the step-4 tasks, IG over the inputs is again the best selector. Rescue at K = 5 role units, IG vs RelP:
  - top-2: 0.49-0.96 vs 0.09-0.56;
  - top-1 + residual: 0.61-1.00 vs 0.19-0.49.
- Top-100 RelP neurons vs exact single-neuron patches: Pearson 0.49-0.94 (top-2), 0.61-0.91 (top-1 + residual), 0.72-0.97 (dense
  parent); slopes 0.5-1.4.

## 8. Deviations, caveats, files

- **The incident.** llama3_8b_instruct / e3_e2a / neuronpatch ran out of GPU memory at the default budgets in chain4. It was re-run
  with `--sub-rows 300 --buf-gb 2` (`scripts/relp_p10_llamamoe_fix_neuronpatch.sh`, 59 s, complete). There were no other failed
  pipeline jobs.
- **Self-matched wait line.** The chain's wait for `[relp-p10] NVMe freed` matched this agent's own PROGRESS line, which quoted the
  string. The real gate was the chain's >= 52 GB free-space check, so the downloads started only after Mixtral-8x22B was deleted.
- **Competence.** The MoEs are weaker than the parent on rc (0.56 / 0.62 pass); all manifest rows are used, as for every model.
- **Unit size.** Dense rows of the scoreboard are whole-MLP units, MoE rows 1/8-MLP experts; compare rankings within a column.
- **Only SFT checkpoints exist.** There is no pre-SFT LLaMA-MoE v2, and the dense parent is the Instruct model, so the family
  comparison is Instruct-to-SFT-MoE. Llama-3.1-8B base behaves like Llama-3-8B-Instruct on everything measured here.
- **Code.**
  - Engine and tests: `moetrace/relp_moe_llamamoe.py`, `tests/test_relp_moe_llamamoe.py`.
  - Scripts: `scripts/relp_p10_llamamoe_{engine,common,hfref,hfcheck,hfapi,competence,gate,p9prep,analyze}.py` and
    `scripts/relp_p10_llamamoe_{download,chain,chain4,fix_neuronpatch}.sh`; environment `.venv-llamamoe`.
- **Data**: `data/relp_sva/{llamamoe2_top2,llamamoe2_res,llama3_8b_instruct}_paper_v1`, `data/relp_sva/tokenizer_<key>`,
  `data/relp_p9/<key>_scan`, `data/relp_p9/<key>_<cell>_v1`.
- **Results**: `results/relp_sva_moe/<key>/` (provenance, hfcheck, competence, gate, paper/<task>/...), `results/relp_p9/<key>/<cell>/`,
  `results/relp_sva_moe/llamamoe_analysis/`.
