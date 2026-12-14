# Phase 11 X1: RelP-cf on Arora et al.'s models, with their code and their tests

Agent p11-arora, 2026-12-13. Plan item X1 of `docs/relp_moe_phase11_plan.md` (user request: does our RelP-cf beat the performance Arora
et al. get with RelP, on their models, with their code and tests?). Tables: `results/tables/relp_moe_p11_arora.md` (results),
`results/tables/relp_moe_p11_arora_verify.md` (verification). Outputs: `results/relp_p11/arora/`. Code: `scripts/relp_p11_arora.py`
(driver, authors' environment), `scripts/relp_p11_arora_ours.py` (our engine, verification), `scripts/relp_p11_arora_analyze.py`
(CPU analysis), chains `scripts/relp_p11_arora_{download,verify,chain}.sh`, provenance `scripts/relp_p11_arora_files.py`.

**Status: final (2026-12-14 ~04:00Z).** X1 grid complete for the four models (0 failures in the grid; Gemma-2-9B IG fixed / released ran
at batch 4 for nounpp, rc, within_rc after an out-of-memory at batch 10, memory only); diagnosis (`relp_cf_noL02`, five-test evaluation, signed
order) complete for all four models; X2 complete for five models. GPU (queue log): X1 grid + verification 4.9 h, diagnosis 0.6 h, X2 0.7 h; 6.2 h.

**Answer.** RelP-cf beats Arora et al.'s RelP in their own pipeline and tests on both Gemma-2 models and loses on both Llama-3.1-8B models
(faithfulness F, mean of 4 SVA tasks, exactly 100 neurons; RelP-cf minus RelP with the causal mask restored, 95 % bootstrap interval over the
40 test pairs): Llama-3.1-8B -0.21 [-0.25, -0.18], Llama-3.1-8B-Instruct -0.31 [-0.34, -0.28], Gemma-2-2B +0.29 [0.25, 0.33], Gemma-2-9B +0.14
[0.12, 0.16]. Against RelP as released (Llama only) the same sign. Completeness moves little (|delta C@100| <= 0.04). The Llama loss comes with a
depth-dependent overshoot of RelP-cf's scores that fills its top sets with early and middle subject-token neurons (top 100: 2.5-4
final-position late-layer neurons vs 44 for RelP); on Gemma the overshoot is weaker, the exact early site is weak, and a large part of
RelP-cf's win under the authors' |score| selection is that its top sets hold fewer negative-score neurons: with signed selection (a labelled
variant) its advantage remains only at K <= 50. The family split is consistent with these differences but is not shown to be caused by any one
architectural feature (section 5.4). On swap tests (rescue) RelP-cf wins at small K only where an early site exists (Llama). The authors'
own "no half rule" variant is the best RelP variant on Llama at K <= 100.

## 1. What was run

- **Code**: the authors' `scripts/train.py` / `scripts/eval.py` (github.com/TransluceAI/circuits @ 2d215d4, read-only clone, their locked
  environment: torch 2.9.0, transformers 4.57.3, nnsight 0.3.7), launched exactly as `scripts/fc_evals/pair_combined.sh` does
  (`--config sweep/fc_evaluation/sva_pair.yaml --method nap --num_train_examples 300`), with their pair selection (seed 12, shortest
  token length; 300 train / 40 test per task), their mean ablation (mean over the patch inputs of the 40 test pairs) and their threshold
  grid (Llama: 0 + logspace(-6, 0, 30); Gemma-2: 0 + logspace(-4, 0, 15)). Nodes = MLP activations (down_proj inputs, one per layer,
  position, neuron). Tasks: the four SVA tasks (simple, nounpp, rc, within_rc).
- **Adaptations that change no computed number** (as in Phase 10): HF-cache alias so their scripts load the models by their original
  ids; stub of their `env_util`; offline answer to transformers' online `model_info` call; parameters frozen (memory only);
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` so their eval can read their own train.pt. Added for this phase: their eval additionally gets
  exact-K thresholds (K = 5 ... 2000) after their own grid, and per-example metric vectors are recorded (their code returns only means),
  for bootstrap intervals. Their grid points are unchanged.
- **Variants**:
  - RelP released: "Stop grad + RelP grad (MLP acts)" as released (no causal mask under transformers 4.57.3; `docs/relp_transluce_check.md` 2b);
  - RelP fixed: the same with the causal mask restored;
  - **RelP-cf**: RelP fixed with the half rule on the gated product h = a * b replaced by the exact two-endpoint split
    (d/da := (b + b')/2, d/db := (a + a')/2; a', b' = act(gate x') and up x' of the patch run at the same layer and position, cached by
    one no-grad forward of the replacement model over each batch's patch prompts). Everything else (frozen RMSNorm coefficient,
    detached attention pattern, act(z)/z frozen) is their replacement model;
  - RelP without the half rule: their own `--disable_half_rule` code path, mask restored;
  - IG fixed: their "IG baseline (MLP acts)" with the interpolation applied (10 steps; Phase-10 batched fix);
  - IG released (= plain gradient under nnsight 0.3.7): only where it is the paper's own method (Gemma-2) or already on disk (Llama-3.1-8B).
- **Models** (Arora et al. 2601.22594): meta-llama/Llama-3.1-8B, meta-llama/Llama-3.1-8B-Instruct, google/gemma-2-2b, google/gemma-2-9b
  (base "pt" models: the paper's Gemma results use the Gemma Scope pt SAEs; `node_eval.sh` defaults to google/gemma-2-9b). All bf16.

## 2. Checkpoints (no Hugging Face token on this machine)

Gated metadata (LFS sha256 per shard, git blob id per small file) read without auth from the Hub API (saved in
`results/relp_p11/arora/api/`). Every used file of every model was hashed after download and matches the gated repository
(`results/relp_p11/arora/verify/files_<model>.json`, pins in `results/relp_p11/arora/models.lock.json`):

| model | gated revision | source of the files | differences to the gated repo |
|---|---|---|---|
| Llama-3.1-8B | d04e592 | NousResearch/Meta-Llama-3.1-8B @ 1f47e50 (Phase 10) | README only |
| Llama-3.1-8B-Instruct | 0e9e39f | RedHatAI/Llama-3.1-8B-Instruct @ 83c9274 | README, an extra NOTICE file (NousResearch's copy has a different tokenizer_config.json, not used) |
| Gemma-2-2B | c5ebcd4 | TitanML/gemma-2-2b @ c8ad297 | none (every file identical) |
| Gemma-2-9B | 33c1930 | shards, tokenizer, generation config, index: SillyTilly/google-gemma-2-9b @ 2688680; config.json: rebnej/gemma-2-9b @ 13c40cc | none in the used files (no single mirror is identical in every file: SillyTilly's config.json differs, rebnej's tokenizer files differ; each file is taken from a mirror whose copy of that file is identical) |

## 3. Gemma-2 in the paper and in the authors' code

- The paper's Gemma-2 results (App. E, "Paired SVA results with Gemma-2 models") compare neuron bases with Gemma Scope SAE bases using
  the same framework; the released Gemma script `scripts/fc_evals/node_eval.sh` runs only IG baselines (MLP acts, resid, SAE, MLP
  outputs). **The paper reports no RelP numbers for Gemma-2.**
- Their RelP replacement model cannot run on Gemma-2: `StraightThroughRMSNorm` reads `norm.variance_epsilon` (Gemma2RMSNorm has `eps`;
  verified: AttributeError) and multiplies by w where Gemma-2 uses 1 + w; their "noqk" attention ignores Gemma-2's attention softcap.
- For Gemma-2 the RelP variants therefore use our port of their rules (`port_replacement`): exact HF forward values with the same
  linearisation (frozen RMSNorm coefficient rsqrt(mean x^2 + eps)(1 + w) on all four norms per layer and the final norm; attention
  pattern incl. softcap detached; act(z)/z frozen for GELU-tanh; half / no half / cf on the product; final logit softcap by the identity
  rule, ratio frozen). The port is validated on Llama against their own code (section 4).

## 4. Verification (complete, 2026-12-13; `results/tables/relp_moe_p11_arora_verify.md`, `results/relp_p11/arora/verify/`)

- **(a) The split is exact for one gated product** (`unittest_split.json`): with the RelP-cf coefficients, grad_a (a - a') + grad_b (b - b')
  reconstructs a b - a' b' to relative error 1e-16 in fp64 and 6e-8 in fp32 (bf16: 4e-3, the rounding of (b + b')/2 in bf16); the half rule
  relative to zero misses by 0.93-1.00 of the largest Delta h on the same random tensors. On real activations (`fwdcheck_*_relp_cf_nounpp.json`;
  40 test pairs, clean vs patch, every layer, computed in fp64 from the bf16 values) the reconstruction error is 0.0 in all 32 Llama-3.1-8B
  layers and all 26 Gemma-2-2B layers.
- **(b) The authors' code with RelP-cf = our engine's RelP-cf** (Llama-3.1-8B, our 300 discovery pairs per task, endpoint A = their clean-run
  gradient; our side `scripts/relp_p11_arora_ours.py` with `CF_RULES['relp_cf']` of Phase 10):

  | comparison | Pearson | slope | top-10 / 100 / 1000 overlap |
  |---|---|---|---|
  | RelP-cf, their code (this driver) vs our engine, 4 tasks | 0.99999-1.00000 | 0.994-1.004 | 1.00 / 0.99-1.00 / 0.990-0.993 |
  | RelP without half rule, their `--disable_half_rule` vs our `relp_nohalf` | 0.99993-0.99998 | 0.998-1.006 | 1.00 / 0.98-1.00 / 0.989-0.996 |
  | our engine RelP vs their RelP (mask restored, Phase-10 run) | 0.99998 (simple) | 1.001 | (= Phase 10) |
  | our port of their rules (the Gemma-2 code path) on Llama vs their own replacement model (simple) | 0.99999 | 1.000 | 1.00 / 0.99 / 0.994 |

  Target (Pearson ~1.000, top-100 >= 0.98) met in every task. The remaining differences are bf16 (their replacement model computes the
  RMSNorm coefficient in bf16; our engine and the port use the exact HF forward).
- **Forward of the replacement models vs the plain model** (their 40 nounpp test pairs, final-position margins): Llama-3.1-8B their RelP
  model max |margin difference| 0.0625 (logits up to 17; one bf16 step), our port 0.0625; Gemma-2-2B port 0.25 (logits up to 29; two bf16
  steps; the port's norms and softcap return the exact HF value, the remainder is the gate linearisation a = z (act(z)/z) in bf16, which is
  their rule). Their own stop_nonlinear_grad on Gemma-2: `AttributeError: 'Gemma2RMSNorm' object has no attribute 'variance_epsilon'`
  (evidence that their code does not support Gemma-2; not a check of our port).
- **Gemma-2 port vs the native forward** (`scripts/relp_p11_arora_fwdcheck2.py`, `verify/fwdcheck2_gemma2_{2b,9b}.json`; coordinator's request):
  with the gate value computed exactly, the port's logits are **bit-identical** to the native HF forward on the 40 nounpp test pairs for
  both Gemma-2-2B and Gemma-2-9B (all 105 / 169 RMSNorms wrapped, read with `eps` = 1e-6 and the (1 + weight) convention in fp32; attention
  softcap inside the detached pattern; final logit softcap wrapped). As run (the authors' gate value a = z act(z)/(z + 1e-10) in bf16): max
  |margin difference| 0.25 / 0.19, mean 0.003 (two bf16 steps at logits up to 29-30). Passed.
- **(c) RelP fixed reproduces Phase 10** on Llama-3.1-8B: see section 5.1 (fresh run in this driver vs the Phase-10 run, same pairs).

## 5. Results

Numbers are means of the four SVA tasks at exactly K neurons (extra thresholds), with 95 % bootstrap intervals over the 40 test pairs;
F = faithfulness (higher better, values above 1 occur under mean ablation), C = completeness (lower better). K(F >= 0.8) per task on the
fine grid (their thresholds + exact-K points). Full tables: `results/tables/relp_moe_p11_arora.md`.

### 5.1 Four-model answer (exactly K neurons, mean of 4 tasks; intervals in `results/tables/relp_moe_p11_arora.md`)

| model | variant | F@50 | F@100 [95 % CI] | F@200 | C@100 | K(F >= 0.8) per task | G |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | RelP released | 0.30 | 0.78 [0.73, 0.85] | 1.07 | 0.12 | 178 / 99 / 99 / 150 | 0.27 |
| | RelP fixed | 0.24 | 0.74 [0.69, 0.81] | 1.17 | 0.12 | 183 / 154 / 157 / 120 | 0.27 |
| | **RelP-cf** | 0.28 | **0.53** [0.48, 0.59] | 0.86 | 0.14 | 418 / 181 / 139 / 200 | 0.16 |
| | no half rule | **0.45** | **0.85** [0.79, 0.92] | 1.07 | 0.10 | 190 / 100 / 100 / 100 | **0.38** |
| | IG fixed | 0.11 | 0.64 [0.59, 0.70] | 1.11 | 0.12 | 164 / 127 / 135 / 111 | 0.22 |
| Llama-3.1-8B-Instruct | RelP released | 0.31 | 0.78 [0.72, 0.84] | 1.07 | 0.12 | 166 / 94 / 145 / 157 | 0.28 |
| | RelP fixed | 0.26 | 0.79 [0.74, 0.86] | 1.17 | 0.10 | 171 / 100 / 157 / 118 | 0.29 |
| | **RelP-cf** | 0.27 | **0.48** [0.44, 0.53] | 0.80 | 0.14 | 376 / 200 / 199 / 353 | 0.13 |
| | no half rule | **0.46** | 0.79 [0.74, 0.86] | 1.07 | 0.10 | 166 / 98 / 99 / 153 | **0.37** |
| | IG fixed | 0.14 | 0.63 [0.59, 0.69] | 1.11 | 0.11 | 160 / 120 / 136 / 108 | 0.22 |
| Gemma-2-2B | RelP (port) | 0.39 | 0.62 [0.57, 0.68] | 0.95 | 0.15 | 187 / 179 / 171 / 192 | 0.35 |
| | **RelP-cf** | **0.74** | **0.91** [0.86, 0.98] | 0.98 | 0.13 | **123 / 88 / 50 / 96** | **0.51** |
| | no half rule | 0.41 | 0.68 [0.63, 0.73] | 0.96 | 0.14 | 179 / 129 / 149 / 163 | 0.39 |
| | IG fixed | 0.42 | 0.67 [0.62, 0.73] | 0.90 | 0.13 | 342 / 200 / 188 / 200 | 0.38 |
| | IG released (the paper's Gemma method as run) | 0.33 | 0.48 [0.42, 0.54] | 0.67 | 0.14 | 500 / - / 331 / 466 | 0.25 |
| Gemma-2-9B | RelP (port) | 0.33 | 0.55 [0.51, 0.59] | 0.78 | 0.21 | 200 / 199 / 200 / 466 | 0.22 |
| | **RelP-cf** | **0.54** | **0.69** [0.65, 0.74] | **0.82** | 0.20 | 196 / 180 / 199 / 500 | **0.33** |
| | no half rule | 0.41 | 0.59 [0.55, 0.64] | 0.82 | 0.20 | 199 / 169 / 178 / 395 | 0.26 |
| | IG fixed | 0.34 | 0.48 [0.44, 0.52] | 0.71 | 0.21 | 346 / 244 / 379 / 500 | 0.21 |
| | IG released | 0.33 | 0.41 [0.37, 0.44] | 0.68 | 0.23 | 305 / 436 / 351 / 564 | 0.16 |

Paired differences RelP-cf - RelP fixed (95 % CI): F@50 / F@100 / F@200 / C@100: Llama-3.1-8B +0.04 [-0.01, 0.08] / -0.21 [-0.25, -0.18] / -0.31
[-0.35, -0.28] / +0.03 [-0.00, 0.05]; Llama-3.1-8B-Instruct 0.00 [-0.03, 0.04] / -0.31 [-0.34, -0.28] / -0.37 [-0.41, -0.34] / +0.04 [0.02, 0.06];
Gemma-2-2B +0.35 [0.32, 0.40] / +0.29 [0.25, 0.33] / +0.03 [0.01, 0.05] / -0.02 [-0.03, 0.00]; Gemma-2-9B +0.21 [0.19, 0.24] / +0.14 [0.12, 0.16] /
+0.03 [0.02, 0.05] / -0.01 [-0.02, 0.00]. RelP-cf - RelP released (Llama models): F@100 -0.25 [-0.29, -0.23] / -0.29 [-0.32, -0.27].
RelP-cf - IG fixed at F@100: -0.10 / -0.15 (Llama, Instruct), +0.24 / +0.21 (Gemma-2-2B / 9B). No half rule - RelP fixed at F@50: +0.21 / +0.19
/ +0.02 / +0.08 (Llama / Instruct / Gemma-2-2B / 9B); at F@200 -0.10 / -0.10 / +0.01 / +0.04. Llama-3.1-8B-Instruct behaves like the base model (same
ordering of the variants; F values within about 0.06 of the base model's).

### 5.2 Llama-3.1-8B in detail (the paper's model)

Reproduction check (c): the fresh RelP-fixed run in this driver is bit-identical to Phase 10 (same 300 train pairs, node scores max |diff|
0, F / C identical at every threshold); the re-evaluations of the reused Phase-10 train.pt (RelP released, IG fixed / released) give the
Phase-10 F / C exactly.

| variant | F@50 | F@100 | F@200 | C@50 | C@100 | C@200 | K(F >= 0.8) per task | A_F | A_N | G |
|---|---|---|---|---|---|---|---|---|---|---|
| RelP released | 0.30 [0.25, 0.36] | 0.78 [0.73, 0.85] | 1.07 [1.01, 1.15] | 0.28 | 0.12 | 0.05 | 178 / 99 / 99 / 150 | 0.53 | 0.74 | 0.27 |
| RelP fixed | 0.24 [0.19, 0.30] | 0.74 [0.69, 0.81] | 1.17 [1.11, 1.25] | 0.26 | 0.12 | 0.04 | 183 / 154 / 157 / 120 | 0.51 | 0.76 | 0.27 |
| **RelP-cf** | 0.28 [0.25, 0.31] | **0.53** [0.48, 0.59] | **0.86** [0.79, 0.93] | 0.29 | 0.14 | 0.07 | 418 / 181 / 139 / 200 | 0.45 | 0.70 | 0.16 |
| RelP, no half rule | **0.45** [0.40, 0.52] | **0.85** [0.79, 0.92] | 1.07 [1.01, 1.15] | **0.20** | 0.10 | 0.05 | 190 / 100 / 100 / 100 | **0.59** | **0.79** | **0.38** |
| IG fixed (activations) | 0.11 [0.06, 0.18] | 0.64 [0.59, 0.70] | 1.11 [1.05, 1.19] | 0.29 | 0.12 | 0.04 | 164 / 127 / 135 / 111 | 0.46 | 0.75 | 0.22 |
| IG released (= gradient) | -0.01 | 0.04 | 1.01 | 0.29 | 0.17 | 0.05 | 196 / 200 / 200 / 199 | 0.32 | 0.75 | 0.07 |

(K per task: simple / nounpp / rc / within_rc. A_F, A_N, G: capped log-K areas on K = 10 ... 500.)

- **RelP-cf does not beat RelP on Llama-3.1-8B.** Paired differences RelP-cf - RelP fixed: F@100 -0.21 [-0.25, -0.18], F@200 -0.31
  [-0.35, -0.28], F@500 -0.40; C@20 +0.13 [0.08, 0.18], C@100 +0.03 [-0.00, 0.05], C@200 +0.03 [0.01, 0.05]; only F@20 (+0.05 [0.00, 0.10])
  and F@50 (+0.04 [-0.01, 0.08]) are not worse. Against RelP as released the same (F@100 -0.25, F@200 -0.21). Per task, F@200 is lower in
  4 / 4 tasks (-0.17 to -0.42, every interval below 0); K(F >= 0.8) is larger in 3 / 4 tasks (simple 418 vs 183, nounpp 181 vs 154, within_rc 200
  vs 120) and smaller in rc (139 vs 157). RelP-cf is also below IG fixed from K = 100 on (F@200 -0.25 [-0.29, -0.21]) and above it at K = 50 (+0.16).
- **Why: RelP-cf's scores grow with the distance from the output.** Summed scores per layer group (mean of 4 tasks, mean over the 300
  train pairs): last 3 layers RelP-cf 6.4 vs RelP 5.1, IG fixed 5.4 (agree); layers 3 to L-4: 70.2 vs 7.0 / 10.0; layers 1-2: 29.0 vs 0.3 / 0.5;
  layer 0: 95.4 vs 0.36 / 6.8 (IG fixed, which interpolates each layer's own activation, approximates the exact whole-layer effect). So the
  counterfactual split, exact for each product, compounds an overshoot backwards through the depth (each gated product's backward uses the
  endpoint mean of the other factor while the rest of the replacement model, the frozen norm coefficients, gate ratios and attention
  pattern, is linearised at the clean run). Consequences: RelP-cf's top-1 neuron is L0 n1015 at the changed (subject) token in 4 / 4 tasks
  (IG fixed's top-1 too; RelP's is a L31 final-token writer); 42.5 % of its top 200 lie in layers 0-2 (RelP fixed 3.8 %, RelP released
  4.2 %, no half rule 17.5 %, IG fixed 18.1 %) and 85 % at the changed token (RelP 64 %). Node-score agreement: RelP-cf vs RelP Pearson
  0.20-0.25, top-100 overlap 0.33-0.38; RelP-cf vs IG fixed Pearson 0.77-0.81 (same top-1), slope 0.05 (RelP-cf scores ~20 x larger).
- **The early neurons are not the cause** (diagnostic `relp_cf_noL02`: RelP-cf's ranking with layers 0-2 excluded, evaluated by their eval):
  F@100 / F@200 0.24 / 0.32, i.e. worse than RelP-cf (-0.29 [-0.38, -0.20] / -0.54 [-0.65, -0.43]) and far below RelP (-0.50 / -0.85);
  completeness about unchanged. So RelP-cf misranks the middle-layer neurons for the authors' keep test (the overshoot inflates neurons at
  the changed token in layers 3 to L-4), and its early subject neurons partly compensate.
- **Unexpected: the authors' own "no half rule" variant is the best RelP variant at small and middle K** (paired vs RelP fixed: F@50 +0.21
  [0.19, 0.24], F@100 +0.10 [0.08, 0.13], C@50 -0.06 [-0.07, -0.04], C@100 -0.02 [-0.03, -0.01], G +0.11 [0.09, 0.13]; F@200 -0.10 where both
  are above 1). Its code path exists in the release (`--disable_half_rule`) but the paper reports no numbers for it.


### 5.3 Diagnosis on Llama-3.1-8B (coordinator request; `results/tables/relp_moe_p11_arora_diag.md`, `scripts/relp_p11_arora_tests.py`)

The same neuron sets as the formal runs (their train.pt scores, their 40 test pairs per task), evaluated with the authors' own
`run_with_ablations` under five tests and two orderings. Means of the four tasks.

1. **Selection.** Their eval keeps a node when |mean score| > threshold, i.e. the top K by |score| (the signed mean over pairs of grad x
   (patch - clean) under their metric logit(patch ans) - logit(clean ans); positive = the neuron's clean value supports the clean answer).
   About 12 of the top 100 are negative-score neurons for every RelP variant. Ordering by the signed score (helpful first; labelled variant)
   raises their faithfulness for every method: F@100 RelP fixed 0.75 -> 1.16, RelP released 0.78 -> 1.06, RelP-cf 0.53 -> 0.64, no half rule
   0.85 -> 1.09, IG fixed 0.64 -> 0.98; completeness improves a little (C@100 0.12 -> 0.08 for RelP). RelP-cf stays last under either order
   (signed F@200 1.05 vs RelP 1.54). (This script's F at "exactly K" can differ from the formal exact-K value by up to 0.05: the formal
   thresholds keep slightly fewer than K neurons where bf16 scores tie, e.g. 19 for K = 20.)
2. **Composition** (|score| order, top 100): final-position neurons in the last 4 layers RelP-cf 2.5, RelP fixed 44, RelP released 41.5,
   IG fixed 37, no half rule 25.5; share in layers 0-2: 0.49 / 0.04 / 0.04 / 0.19 / 0.17; share at the changed (subject) token 0.89 / 0.62 /
   0.65 / 0.66 / 0.68. The hypothesis holds in its first half (RelP-cf's sets hold almost no late writers); but early neurons alone are not the
   reason (relp_cf_noL02 is worse still, section 5.2): the middle-layer overshoot takes the slots as well.
3. **Test dependence** (same sets):

   | K | rescue: RelP fixed / RelP-cf / no half / IG fixed | twin-reference keep: same order | their F (mean ablation): same order |
   |---|---|---|---|
   | 10 | 0.37 / **0.78** / **0.80** / 0.51 | 0.00 / 0.01 / 0.02 / 0.01 | 0.00 / 0.03 / 0.07 / 0.02 |
   | 20 | 0.53 / **0.83** / **0.87** / 0.67 | 0.00 / 0.02 / 0.03 / 0.01 | 0.00 / 0.05 / 0.13 / 0.03 |
   | 50 | 0.91 / 0.90 / 0.93 / 0.89 | 0.02 / 0.08 / 0.10 / 0.02 | 0.25 / 0.28 / 0.46 / 0.12 |
   | 100 | 0.95 / 0.95 / 0.96 / 0.96 | 0.12 / 0.21 / 0.35 / 0.12 | 0.75 / 0.53 / 0.85 / 0.64 |
   | 200 | 0.97 / 0.98 / 0.98 / 0.98 | 0.43 / 0.42 / 0.55 / 0.37 | 1.17 / 0.87 / 1.07 / 1.11 |
   | 500 | 0.99 / 0.99 / 0.99 / 0.99 | 0.79 / 0.62 / 0.77 / 0.77 | 1.48 / 1.08 / 1.38 / 1.44 |

   Disruption (the set takes the patch-run values, rest recomputed) follows rescue (K = 10: 0.37 / 0.76 / 0.78 / 0.52). **RelP-cf wins the
   swap tests at small K** (it finds the subject neurons that carry the difference when moved together with the rest of the network) **and
   loses the authors' mean-ablation faithfulness from K = 100 on**; the twin-reference keep sits in between. **RelP without the half rule is
   at least as good as RelP-cf on every test at every K** and at least as good as RelP fixed except mean-ablation F at K >= 200 (both above
   1) and twin-reference keep at K = 500 (0.77 vs 0.79).

### 5.4 Diagnosis across the four models (`results/tables/relp_moe_p11_arora_diag.md`, `results/tables/relp_moe_p11_arora.md`)

**Overshoot by depth band.** Summed mean scores per layer group, RelP-cf / IG fixed (IG fixed interpolates each layer's own activation, so its
layer sum approximates the exact effect of patching that layer's MLP activations):

| model | layer 0 | layers 1-2 | layers 3 to L-4 | last 3 layers | IG fixed: share of its total in layer 0 | RelP-cf: share of its total in layers 0-2 |
|---|---|---|---|---|---|---|
| Llama-3.1-8B | 95 / 6.8 (14 x) | 29 / 0.5 (55 x) | 70 / 10.0 (7.0 x) | 6.4 / 5.4 (1.2 x) | 0.30 | 0.62 |
| Llama-3.1-8B-Instruct | 89 / 6.7 (13 x) | 26 / 0.5 (58 x) | 64 / 9.2 (6.9 x) | 6.6 / 5.5 (1.2 x) | 0.31 | 0.62 |
| Gemma-2-2B | 11 / 1.0 (11 x) | 7.1 / 0.4 (19 x) | 52 / 14.3 (3.7 x) | 6.3 / 3.7 (1.7 x) | 0.05 | 0.23 |
| Gemma-2-9B | 4.2 / 0.2 (22 x) | 1.0 / 0.05 (20 x) | 61 / 16.2 (3.8 x) | 7.3 / 3.5 (2.1 x) | 0.01 | 0.07 |

RelP-cf overshoots in every model and more the farther from the output; in Llama the overshoot multiplies a strong early site (30 % of IG's
mass in layer 0), so 62 % of RelP-cf's mass ends up in layers 0-2; in Gemma the early site is weak (1-5 %; X2 also finds no dominant layer-0
unit in Gemma2-2B) and the middle-band overshoot is about half as large.

**Composition of the top 100 (their |score| selection):**

| model | in layers 0-2: RelP-cf / RelP fixed | at the subject token | final-position neurons in the last 4 layers | negative-score neurons in the top 50 / 100 |
|---|---|---|---|---|
| Llama-3.1-8B | 0.49 / 0.04 | 0.89 / 0.62 | 2.5 / 44 | 4.5 / 13 vs 5.0 / 12.5 |
| Llama-3.1-8B-Instruct | 0.47 / 0.04 | 0.88 / 0.62 | 4.0 / 44 | 3.8 / 14 vs 5.0 / 11 |
| Gemma-2-2B | 0.18 / 0.03 | 0.74 / 0.60 | 18.5 / 48 | 2.0 / 15 vs 10.5 / 27 |
| Gemma-2-9B | 0.02 / 0.00 | 0.68 / 0.58 | 19 / 46 | 1.8 / 14 vs 7.8 / 23 |

(Top 50 / 200 follow the same pattern; IG fixed and the no-half rule lie between RelP and RelP-cf: Llama top 100 in layers 0-2 0.18 / 0.17.)

**Early neurons (diagnostic `relp_cf_noL02`, RelP-cf without layers 0-2):** F@100 vs RelP-cf -0.29 (Llama), -0.24 (Instruct), -0.14 (Gemma-2-2B),
0.00 (Gemma-2-9B: its sets hold no layer 0-2 neurons). The early neurons help RelP-cf where it has them; removing them does not recover RelP.

**Selection by sign** (variant; same sets re-ranked): signed order raises F for every method in every model (e.g. RelP fixed F@100 0.75 -> 1.16
Llama, 0.63 -> 1.17 Gemma-2-2B). F (mean ablation) at K = 50 / 100 / 200, RelP-cf vs RelP fixed:

| model | |score| (theirs) | signed |
|---|---|---|
| Llama-3.1-8B | 0.28 / 0.53 / 0.87 vs 0.25 / 0.75 / 1.17 | 0.30 / 0.64 / 1.05 vs 0.33 / 1.16 / 1.54 |
| Llama-3.1-8B-Instruct | 0.26 / 0.48 / 0.80 vs 0.26 / 0.81 / 1.18 | 0.30 / 0.62 / 1.08 vs 0.37 / 1.16 / 1.57 |
| Gemma-2-2B | 0.75 / 0.92 / 0.99 vs 0.39 / 0.63 / 0.95 | 0.78 / 1.10 / 1.30 vs 0.60 / 1.17 / 1.48 |
| Gemma-2-9B | 0.54 / 0.69 / 0.82 vs 0.33 / 0.56 / 0.78 | 0.56 / 0.85 / 1.10 vs 0.46 / 0.87 / 1.25 |

(values from the diagnosis script, which takes exactly K by argsort; the formal exact-K values differ by <= 0.05.) On Gemma, most of RelP-cf's
advantage under the authors' |score| selection disappears under signed selection: it keeps K = 50 (+0.18 / +0.10) and falls behind from K = 200
(-0.18 / -0.15). Its |score| sets contain far fewer negative-score neurons at K = 50 (2 vs 8-11 for RelP), which fits this; on Llama the sign
does not change the ranking of the methods.

**Test dependence** (same sets, |score| order):

| model | rescue K = 10 / 20: RelP-cf vs RelP fixed | twin-reference keep K = 50 / 100 / 200: RelP-cf vs RelP fixed |
|---|---|---|
| Llama-3.1-8B | 0.78 / 0.83 vs 0.37 / 0.53 | 0.08 / 0.21 / 0.42 vs 0.02 / 0.12 / 0.43 |
| Llama-3.1-8B-Instruct | 0.77 / 0.82 vs 0.39 / 0.57 | 0.09 / 0.21 / 0.43 vs 0.03 / 0.16 / 0.45 |
| Gemma-2-2B | 0.52 / 0.63 vs 0.54 / 0.67 | 0.41 / 0.67 / 0.80 vs 0.12 / 0.26 / 0.67 |
| Gemma-2-9B | 0.43 / 0.55 vs 0.44 / 0.54 | 0.29 / 0.50 / 0.68 vs 0.10 / 0.24 / 0.49 |

Rescue at small K rewards RelP-cf only where there is an early site (Llama); in Gemma all methods tie on rescue (no single early unit to find)
and RelP-cf is ahead from K = 100 by 0.01-0.04. The twin-reference keep favours RelP-cf in all four models at K = 50-100 (also under signed
order in Gemma: K = 100 0.88 vs 0.67, 0.65 vs 0.43) but not on Llama at K >= 200.

**Is the family split explained?** Partly, and only by correlation. What differs between the families, measured: (i) the strength of the
exact early site (IG layer-0 share 0.30-0.31 Llama vs 0.01-0.05 Gemma); (ii) the size and location of RelP-cf's overshoot (middle band 7 x vs
3.7-3.8 x; 62 % vs 7-23 % of its mass in layers 0-2); (iii) the composition of the top sets (Llama RelP-cf keeps 2.5-4 late final-position
writers in its top 100, Gemma 18.5-19, RelP about 45 in all four); (iv) how many negative-score neurons RelP's |score| sets hold (Gemma 8-11 of
the top 50, Llama 5). (i)-(iii) line up with the Llama loss, (iv) with much of the Gemma win. Architectural differences that could produce
(i)-(ii) - Gemma-2's GeGLU with the tanh-approximated GELU gate instead of SwiGLU, its sandwich norms (an extra RMSNorm after attention and after
the MLP, each with a frozen coefficient in the replacement model), attention and final-logit soft-capping, the sqrt(d) embedding scale - were
not varied, so we cannot attribute the split to any of them. With two families and four models the evidence is consistent with "RelP-cf
helps where the early site is weak and hurts where its overshoot amplifies a strong one", not proof of it.

## 6. X2: the original RelP benchmark (Jafari et al. 2025, Table 5) with RelP-cf

Code: the RelP authors' TransformerLens fork (github.com/FarnoushRJ/RelP @ 8219d6d, clone `/home/ubuntu/ext/FarnoushRJ_RelP`, unchanged;
separate environment `/home/ubuntu/ext/relp_bench_env/.venv`: torch 2.4.1, transformers 4.44.2, their fork installed editable), driver
`scripts/relp_p11_bench.py`, chain `scripts/relp_p11_bench_chain.sh`, table `results/tables/relp_moe_p11_bench.md`, outputs
`results/relp_p11/bench/`. Models: GPT-2 small, Pythia-410M (non-gated), Qwen2-0.5B, Gemma2-2B (fp32), Qwen2-7B (bf16; fp32 does not fit).

- **Benchmark as described** (paper 5.1 / App. A-B): 100 IOI pairs from the paper's three templates (Table 2), patch = subject (S2) and
  indirect object swapped with every other token kept (as in their `demos/lrp_patching.ipynb`), metric = logit(original target) - logit(patch
  target); activation patching of one component at one (layer, position) (patch activation into the original run) vs attribution = gradient at
  the original run x (patch - original) summed over the hidden dimension; residual stream, attention output, MLP output; Pearson
  correlation over the template-mean (layer x position) grids and, secondarily, pooled over prompts. Not specified by the paper and chosen
  here: name / place / object lists (single tokens in each tokenizer), the aggregation, dtype.
- **Which rules their code really applies** (coordinator's lead from L1; their open GitHub issue #2, no reply): the fork selects the
  activation function (`ModifiedAct`, the Identity-rule) when the MLP is constructed (`select_activation_function` in `__init__`), while the
  README and the notebook set `cfg.use_lrp` / `cfg.LRP_rules` after `from_pretrained`. Verified at run time: after the README usage the MLP's
  `act_fn` is the plain function, not `ModifiedAct`. So the README usage applies the LN-rule and the Half-rule (both checked at forward time)
  but **not** the Identity-rule. We run both: `relp_readme` (as their README) and `relp` (paper Table 4: activation re-selected after setting
  the flags, Identity-rule on); plus `atp`, `relp_cf` (gated models) and `eapig2` (EAP-IG, 2 steps, for comparison with Li & Subramani 2026).
- **IOI results** (Pearson over the template-mean layer x position grids; resid / attention / MLP output; paper Table 5 in brackets as AtP | RelP):

  | model | AtP | RelP, README usage (Identity-rule off) | RelP, Table 4 rules | RelP-cf | EAP-IG, 2 steps | paper AtP / RelP |
  |---|---|---|---|---|---|---|
  | GPT-2 small (fp32) | 0.85 / 0.97 / 0.68 | 0.96 / 0.97 / 0.98 | 0.99 / 0.95 / **0.99** | n/a | 0.93 / 0.98 / 0.94 | 0.75 / 0.98 / 0.20 \| 0.97 / 0.96 / 0.99 |
  | Pythia-410M (fp32) | 0.74 / 0.86 / 0.51 | 0.75 / 0.88 / **0.52** | 0.88 / 0.87 / 0.90 | n/a | 0.85 / 0.88 / 0.89 | 0.70 / 0.88 / 0.50 \| 0.87 / 0.90 / 0.95 |
  | Qwen2-0.5B (fp32) | 0.69 / 0.95 / 0.70 | 0.89 / 0.95 / 0.94 | 0.93 / 0.94 / 0.97 | 0.95 / 0.98 / 0.89 | 0.86 / 0.94 / 0.92 | 0.68 / 0.93 / 0.72 \| 0.92 / 0.97 / 0.98 |
  | Gemma2-2B (fp32) | 0.29 / 0.90 / 0.87 | 0.69 / 0.90 / 0.85 | 0.74 / 0.90 / 0.78 | 0.87 / 0.94 / 0.69 | 0.63 / 0.88 / 0.77 | 0.39 / 0.94 / 0.91 \| 0.77 / 0.96 / 0.95 |
  | Qwen2-7B (bf16) | 0.30 / 0.41 / 0.39 | 0.55 / 0.52 / 0.51 | 0.60 / 0.57 / 0.54 | **0.89 / 0.73 / 0.67** | 0.33 / 0.42 / 0.40 | 0.23 / 0.40 / 0.47 \| 0.55 / 0.57 / 0.62 |

  - Their RelP numbers reproduce with the Table-4 rules (Identity-rule on): GPT-2 MLP 0.99 (paper 0.99), Qwen2-0.5B 0.93 / 0.94 / 0.97, Qwen2-7B
    0.60 / 0.57 / 0.54 (paper 0.55 / 0.57 / 0.62); Pythia-410M and Gemma2-2B lower on the MLP (0.90 vs 0.95, 0.78 vs 0.95). Our AtP is higher than
    the paper's on the GPT-2 MLP (0.68 vs 0.20), the one large gap; the aggregation is not specified in the paper.
  - **The README usage silently drops the Identity-rule** and this matters where the activation dominates: Pythia-410M MLP 0.52 (= AtP 0.51) vs
    0.90 with the rule; GPT-2 0.98 vs 0.99, Qwen2-0.5B 0.94 vs 0.97. The paper's Pythia number (0.95) is only reached with the rule on, so the
    published numbers were most likely computed with it active.
  - **RelP-cf on the gated models**: much better than RelP on RelP's weakest model, Qwen2-7B (residual 0.89 vs 0.60, attention 0.73 vs 0.57,
    MLP 0.67 vs 0.54), better on residual / attention in Gemma2-2B (0.87 / 0.94 vs 0.74 / 0.90) and Qwen2-0.5B (0.95 / 0.98 vs 0.93 / 0.94), but
    worse on the MLP outputs of the two small gated models (0.69 vs 0.78, 0.89 vs 0.97).
  - Layer-0 MLP at the changed name token (S2; IOI): in the three non-gated / small models it is the top AP unit (AP -5.5 to -9.6 logits) and
    RelP ranks it first (RelP / AP 0.32-0.85 in GPT-2, Pythia, Qwen2-0.5B: their MLP0 claim holds on IOI). In Qwen2-7B it is also the top AP unit
    (-4.7 to -7.4) but RelP gives 0.04-0.09 of it (rank 7-11), RelP-cf 0.15-0.24 (rank 4-5), AtP / EAP-IG ~0. Gemma2-2B has no layer-0 effect at
    S2 (AP |0.03-0.07|, rank 22-37).
- **SVA early-site check** (the authors' SVA pairs, 100 per task; layer-0 MLP output at the subject token, AP vs attribution):

  | model | task | AP at L0 / subject (rank) | RelP / AP (rank) | RelP README / AP | AtP / AP | EAP-IG 2 steps / AP (rank) | RelP-cf / AP (rank) |
  |---|---|---|---|---|---|---|---|
  | GPT-2 small | simple | -9.13 (1) | 0.05 (7) | 0.01 | 0.01 | 0.03 (7) | n/a |
  | GPT-2 small | nounpp | -6.35 (1) | 0.01 (14) | -0.03 | -0.01 | 0.02 (12) | n/a |
  | Pythia-410M | simple | -10.58 (1) | 0.07 (6) | 0.04 | 0.06 | 0.31 (1) | n/a |
  | Pythia-410M | nounpp | -6.97 (1) | 0.06 (5) | 0.01 | 0.02 | 0.33 (1) | n/a |
  | Qwen2-0.5B | simple | -9.61 (1) | 0.08 (7) | 0.04 | 0.04 | 0.29 (1) | 1.86 (1) |
  | Qwen2-0.5B | nounpp | -5.65 (1) | 0.09 (5) | 0.04 | 0.02 | 0.38 (1) | 1.99 (1) |
  | Gemma2-2B | simple | -1.89 (8; top unit L22) | 0.26 (11) | 0.14 | 0.18 | 0.86 (8) | 5.67 (1) |
  | Gemma2-2B | nounpp | -0.93 (7; top unit L22) | 0.28 (14) | 0.09 | 0.00 | 0.98 (7) | 6.75 (1) |

  **In the non-gated GPT-2 small and Pythia-410M the subject's layer-0 MLP is the top unit on SVA (AP = about twice the clean margin, i.e.
  the whole swap) and RelP, with the authors' own code and rules, scores it at 1-7 % and ranks it 5th-14th.** So RelP's miss at the early SVA
  site is not specific to gated MLPs or to MoE; on IOI the same layer-0 MLP (at the name) is handled. RelP-cf ranks the site first in the
  gated models but overshoots (1.9-6.8 x the AP), the same overshoot as in X1; in Gemma2-2B, which has no dominant layer-0 site (top unit
  L22 at the final token), that overshoot makes RelP-cf put a minor unit first (MLP-grid Pearson 0.77-0.79 vs RelP 0.97-0.98).

## 7. Caveats and deviations

- **Gemma-2 RelP numbers are ours, not the authors'**: the paper reports none, and their replacement model does not run on Gemma-2; we ported
  their rules (validated on Llama against their code: Pearson 0.99999; on Gemma-2 the port's forward is bit-identical to HF with the exact gate
  value). Choices the port had to make: the final logit softcap uses the identity rule (ratio frozen), the attention softcap sits inside the
  detached pattern.
- Llama-3.1-8B-Instruct is evaluated on the SVA tasks (the brief); the paper uses the Instruct model for its capitals / user-modelling case
  studies, not for SVA.
- Intervals are bootstrap over the 40 test pairs only; the 300 train pairs (their selection) are fixed, so the variance of the attribution
  itself is not in the intervals. bf16 nondeterminism between batch shapes is ~0.01 in F (Phase 10).
- Our F / C point values average the per-example metric vectors in fp64; their eval averages in bf16 (differences <= 0.005). Exact-K values come
  from extra thresholds; their own grid points are unchanged; where bf16 scores tie at the threshold their eval keeps slightly fewer than K
  neurons (e.g. 19 for K = 20), so the diagnosis script's "exactly K" F can differ from the formal exact-K value by up to 0.05.
- Their eval uses one mean-ablation reference (the mean of the 40 test pairs' patch activations); the diagnosis adds the twin reference, noising
  and rescue on the same sets. Their selection is by |score|; the signed order is reported as a labelled variant only.
- IG released (= plain gradient) is reported where it is the paper's method as actually run (Gemma-2) or already on disk (Llama-3.1-8B).
- X2: the paper does not give the name / place / object lists, the aggregation or the dtype; we used single-token lists per tokenizer,
  template-mean grids (pooled per prompt as a second view), fp32 except Qwen2-7B (bf16). Our AtP on the GPT-2 MLP (0.68) is far from the paper's
  0.20; everything else is within ~0.05 except the Gemma2-2B / Pythia-410M MLP for RelP. The TransformerLens slice to the last position before
  the unembedding (memory) leaves every metric value unchanged (GPT-2 regression 1e-7).
- **Dropped: their eval on OUR 40 test pairs** (`ours-fc`, the secondary item). It ran out of memory at load (another 21 GB in use at that
  moment). Not re-run: the verification (b) already shows that their code with RelP-cf gives our engine's node scores on our pairs (Pearson
  >= 0.99999), and our own pipeline evaluates RelP-cf on our pairs (Phase 10 X10, unit level; X9 of this phase at neuron level), so the run
  would add only their mean-ablation baseline on a second pair set.
- Gemma-2-9B: IG fixed / IG released for nounpp, rc and within_rc ran at batch 4 after an out-of-memory at their default batch 10 (memory
  only; their NAP averages over all pairs, so the scores do not depend on the batch size up to bf16 batch-shape noise).
- GPU priority: the X1 chain held a high-priority marker in the queue for its lifetime (the queue's own mechanism), so low-priority (^p11lo-)
  jobs waited between X1 jobs; the X2 jobs (high priority by name) interleaved with X1.
