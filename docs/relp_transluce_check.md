# Our RelP vs the authors' code (TransluceAI/circuits)

User request 2026-11-22: check whether our RelP implementation matches the authors' code, in two steps: (1) read and compare the
code; (2) a numerical comparison on the same model and the same SVA pairs. Log tag `[relp-xcheck]`.

Repository: github.com/TransluceAI/circuits, cloned to `/home/ubuntu/ext/TransluceAI_circuits` (outside the project repo), HEAD =
`2d215d4` ("ADAG release", 2026-04-10) = the commit our SVA data were pinned to (`data/relp_sva/sources.lock.json`). The repository is
the ADAG library (arXiv 2604.07615) and also contains the code of the sparse-circuits paper (arXiv 2601.22594): node attribution
`circuits/evals/nap.py`, faithfulness / completeness `circuits/evals/base.py`, replacement model `circuits/tracing/grad/__init__.py`,
SVA runs `scripts/fc_evals/pair_combined.sh` with `sweep/fc_evaluation/sva_pair.yaml`.

Until now we used only its data (the 8 SVA files). All code (Phase 6 `moetrace/ext14_circuit_relp.py`, Phase 7 guide + streamed engine,
Phases 8-9) was written from the paper's text and never compared with the authors' code.

## 1. Code comparison (step 1, done 2026-11-22)

The paper's SVA RelP run is `scripts/train.py --method nap --steps 1 --use_stop_grad --use_relp_grad --use_neurons --use_mlp_acts`
(pair_combined.sh:220) on Llama-3.1-8B (base), 300 training pairs, evaluation `scripts/eval.py` on 40 test pairs.

| item | authors' code | ours (Phase 7 protocol, dense engine; MoE extension) | same? |
|---|---|---|---|
| node | input of `down_proj` per (layer, position, neuron) (`--use_mlp_acts`, dictionary_loading_utils.py:335) | q = SiLU(g) * u per (layer, position[, expert], neuron) | same |
| RMSNorm | coefficient detached, straight-through (grad/__init__.py:57-82) | denominator detached | same |
| attention | softmax pattern detached, gradient through V only (grad/__init__.py:85-135) | same (Qwen3 q / k norms irrelevant once the pattern is detached) | same |
| SiLU gate | act(z) / (z + 1e-10) detached, i.e. sigmoid(z) frozen (grad/__init__.py:222) | sigmoid frozen | same |
| gate * up | Shapley half rule, 0.5 to each factor (grad/__init__.py:182-200) | half rule | same |
| MoE | not supported (Llama, Qwen3 dense, Gemma) | frozen top-k set and routing weights, q_e = w_e a_e, half rule on a_e | ours only |
| score | NAP `patching_effect_ig` with steps = 1: alpha = 0 -> gradient at the CLEAN run, effect = grad . (q_patch - q_clean) with metric logit(patch ans) - logit(clean ans) (nap.py:16-93) | R = (q_A - q_B) . beta_A with metric logit(clean ans) - logit(patch ans); A = clean | identical (both signs flipped) |
| aggregation | `aggregation: mean` -> signed mean over examples, kept per position (nap.py:569-573; sva_pair.yaml:13) | signed mean per coordinate | same |
| selection | |mean score| > absolute threshold, thresholds 0 + logspace(-6, 0, 30) for Llama (constants.py) | top-K by |mean score| (budgets 1 ... 1000) | same ranking, different grid |
| data | official files, Random(12) shuffle, then filters, keep only the minimum token length (`use_min_length_only`), first 300 train / 40 test (data_loading_utils.py:164-240) | same files, filters + shortest token->word signature fixed on train, then Random(12), 300 discovery / 40 calibration / 40 validation; 40 test | same idea; different rows (shuffle before vs after filtering; stricter signature; other tokenizers) |
| metric readout | bf16 logits of the HF model | fp32 readout of (W_U[t] - W_U[f]) . final_norm(h) | numerics only |
| forward values | replacement RMSNorm computes the coefficient in bf16 (comment says fp32, code does not cast), so activations differ from HF by a few bf16 ulps | HF-exact forward (verified bit for bit) | numerics only |
| faithfulness / completeness | mean ablation; mean = per-position mean over the PATCH inputs of the 40 test pairs themselves (base.py:50-59, 78); F(empty) = all MLP nodes ablated; ratio of means (base.py:707) | `mean_q_routed`: mean of q over the CLEAN inputs of the calibration split, per (layer, position, expert), applied only where the expert is routed (MoE extension; Phase 7 also reported the zero baseline); ratio of means | DIFFERENT baseline (see below) |
| IG baseline (paper, node level) | "IG baseline (MLP acts)": `--steps 10 --disable_stop_grad` = IG over each layer's own activations (Marks et al.), true gradient, alpha = 0, 0.1, ..., 0.9 starting at the clean run, other layers run on the clean input (nap.py:16-93; paper section 4: "We specifically use IG-activations"). The IG-inputs implementation exists (nap.py:106-212) but its SVA run is commented out (pair_combined.sh:229) | Phase 9 main IG = IG over the INPUTS (8 steps; path-integral and standard form, trapezoid); Phase 9 "IG over the activations" = Marks form but run on the corrupted input B with alpha weighting A (mirror endpoint), 5-10 steps, expert level | different methods under the same name |
| RelP + IG variant | "Stop grad + RelP grad + IG": RelP rules + interpolation of the node's own activation, 10 steps (pair_combined.sh:230) | Phase 8/9 "RelP, 8-step path": RelP rules + interpolation of the INPUTS | different variant |
| endpoint used for rankings | clean run (A) | Phase 7 protocol: A; Phase 8/9 add-backs and the map mostly endpoint B (gradient at the corrupted run, matches the denoise intervention) | deliberate deviation; on SVA the A and B means nearly coincide (Phase 7) |

### What this means

1. **The RelP rules, the node, the score formula and sign, the aggregation and the ranking are the authors'.** Every RelP number in
   Phases 7-9 is RelP as the authors define and implement it, with our documented MoE extension. Nothing in the rules needs changing.
2. **The faithfulness / completeness baseline differs.** The authors mean-ablate to the average PATCH activation of the evaluation batch;
   we use a calibration-split CLEAN mean, conditioned on routing in MoE. On SVA the two means should be close (both agreement directions
   are in every split), but this is untested. Our primary criteria (rescue / disruption) are not in the paper, so the affected results
   are only the keep / remove columns of Phases 7-9.
3. **The paper's "IG" is IG over the activations, not IG over the inputs.** Phase 9's statement "IG beats RelP" concerns IG over the
   inputs, a method the paper did not run on SVA nodes. For IG over the activations Phase 9 agrees with the paper (Qwen3 SVA held-out
   rescue at K = 20: IG activations 0.78 vs RelP 0.79). Reports must name the variant every time.
4. **Endpoint.** Rankings in Phase 8/9 that use endpoint B are a mirror of the paper's choice; to be stated wherever they are compared
   with the paper.

## 2. Numerical comparison (step 2, plan)

- Model: Qwen3-4B-Base (dense Qwen3, supported by the authors' code, on the NVMe, with Phase-9 SVA manifests and results). The paper's
  Llama-3.1-8B is gated (needs the user's Hugging Face token; none on this machine) - optional.
- Environment: separate `.venv-transluce` with the authors' pinned versions (torch 2.9.0, transformers 4.57.3, nnsight 0.3.7,
  dictionary-learning 0.1.0, accelerate 1.12.0) and their local `lib/util`; their code unchanged except model entries in
  `circuits/utils/constants.py` (Qwen3-4B-Base layer count etc.), recorded as a patch.
- 2a. Same pairs, node scores: their `stop_nonlinear_grad` + NAP (`steps 1`) on our discovery pairs (qwen3_4b_paper_v1, 4 tasks) vs our
  RelP means on the same pairs: Pearson, slope, max relative difference, top-100 / top-1000 overlap.
- 2b. Their full pipeline (train.py + eval.py, their own row selection) on Qwen3-4B: faithfulness / completeness curves vs ours; then
  their evaluation on our test pairs with both baselines (their patch-batch mean, our calibration clean mean) to size the baseline effect.
- 2c (optional, cheap): their IG baseline (IG over MLP activations, 10 steps) on the same pairs vs our IG variants.

## 2b. Finding during step 2: the released replacement model is not causal (2026-11-22)

`stop_nonlinear_grad` registers the custom attention function "noqk" (grad/__init__.py:110) and sets
`config._attn_implementation = "noqk"`. Under the locked transformers 4.57.3, `masking_utils._preprocess_mask_arguments` returns
`attention_mask=None` for any implementation name not registered in `ALL_MASK_ATTENTION_FUNCTIONS` ("custom attention without
equivalent mask creation: we don't need a mask"), and `noqk_attention_forward` only adds a mask when one is passed. The RelP replacement
model therefore runs WITHOUT a causal mask: every position attends to later positions. Evidence (Qwen3-4B-Base, first 5 simple discovery
pairs, clean margins): plain HF 4.44 / 4.19 / 3.50 / 4.38 / 5.25; their wrapper -1.44 / 4.19 / 0.06 / 3.75 / 3.38 (mask seen by the
attention function: None); their wrapper after `ALL_MASK_ATTENTION_FUNCTIONS.register("noqk", eager_mask)` 4.44 / 4.19 / 3.50 / 4.31 /
5.13 (4D causal mask; remaining differences = their bf16 RMSNorm coefficient). Affected: everything scored with the stop-gradient model
(RelP node scores in nap.py, and any other path that calls stop_nonlinear_grad) under transformers versions with masking_utils
(>= 4.53 or so); not affected: the plain-model IG baseline and the faithfulness / completeness evaluation (eval.py loads the plain
model). Whether the paper's published numbers are affected depends on the transformers version used for them, which the repository does
not record outside the lock file. Our driver restores the mask by default (their files unchanged) and also runs the released behaviour
(`--as-released`) to size the effect.

## 2c. Results of step 2 (2026-11-22; Qwen3-4B-Base, our 300 discovery / 40 test pairs per SVA task; `results/tables/relp_xcheck_transluce.md`)

Node scores, the authors' NAP vs our protocol RelP (endpoint A) on the same pairs:

| their run | Pearson | slope | rel. L2 | top-10 / 100 / 1000 overlap | same top-1 | max clean-margin difference vs our engine |
|---|---|---|---|---|---|---|
| RelP, causal mask restored | 1.000 (all 4 tasks) | 0.997-1.002 | 0.006-0.009 | 1.00 / 0.99-1.00 / 0.987-0.995 | 4 / 4 | 0.10-0.20 (bf16 logits) |
| RelP as released (no causal mask) | 0.63-0.80 | 0.29-0.39 | 0.68-0.78 | 0.40-0.80 / 0.45-0.66 / 0.28-0.49 | 2 / 4 | 5.7-9.3 |
| their IG baseline (IG over MLP activations, 10 steps) | 0.97-0.99 | 0.92-1.05 | 0.18-0.24 | 0.80-0.90 / 0.85-0.90 / 0.64-0.77 | 4 / 4 | 0.11-0.20 |

Faithfulness / completeness on the same 40 test pairs (mean of 4 tasks; each side its own ranking and baseline):

| K | their RelP (mask restored) F / C | ours F (keep) / C (remove), calibration clean mean | their RelP as released F / C | their IG F / C |
|---|---|---|---|---|
| 50 | 0.07 / 0.28 | 0.08 / 0.28 | 0.04 / 0.34 | 0.04 / 0.28 |
| 100 | 0.14 / 0.20 | 0.19 / 0.20 | 0.16 / 0.23 | 0.09 / 0.21 |
| 200 | 0.69 / 0.11 | 0.59 / 0.11 | 0.59 / 0.15 | 0.20 / 0.16 |
| 500 | 1.35 / 0.03 | 1.33 / 0.02 | 1.08 / 0.08 | 0.55 / 0.07 |
| 1000 | 1.34 / 0.01 | 1.31 / 0.00 | 1.27 / 0.04 | 0.93 / 0.04 |

Reading:
- With the causal mask restored, the authors' RelP and ours are the same computation; the < 1 % differences are bf16 (their RMSNorm
  coefficient and logits in bf16, our fp32 readout).
- The faithfulness baseline (their patch-batch mean vs our calibration clean mean) moves faithfulness by up to about 0.1 on the steep
  part of the curve (K = 100-200) and completeness by <= 0.01; rankings are the same, so this is the baseline alone.
- The released (non-causal) replacement model gives clearly different node scores and worse circuits (K = 500: faithfulness 1.08 vs 1.35,
  completeness 0.08 vs 0.03), i.e. it would bias a RelP-vs-IG comparison against RelP; RelP still beats their IG baseline.
- Their IG baseline as released ranks neurons close to RelP but its circuits are less faithful at equal K (K = 200: 0.20 vs 0.69).
  CORRECTION (section 2d): in the locked environment this "IG" does not interpolate; it is the plain gradient.
- Not done: the paper's own model Llama-3.1-8B (gated; needs the user's Hugging Face login); their own row selection (`select`);
  edge-level (ENAP / ADAG) code; the MoE parts (no authors' code exists for them).
- Incident: their IG on rc ran out of memory at batch 10 (10 steps x 10 pairs, parameter gradients of the plain model); rerun at batch 4
  (`--batch-size` only bounds memory; NAP averages over all pairs).

## 2d. Why RelP wins the authors' faithfulness test although it misses the early site (2026-11-23)

Question (user): Phase 9 found that RelP underestimates the layer-0 subject site even in dense Qwen3-4B, yet in the authors' test RelP beats
their IG (K = 200: faithfulness 0.69 vs 0.20). Tables `results/tables/relp_xcheck_explain.md` (`scripts/relp_xcheck_explain.py`),
`results/relp_xcheck/qwen3_4b/alpha_{simple,nounpp}.json` (`scripts/relp_xcheck_alpha.py`).

1. **The authors' IG baseline does not interpolate in their locked environment.** `patching_effect_ig` puts the 10 alphas in 10
   `tracer.invoke()` blocks of one nnsight trace; under nnsight 0.3.7 `set_activation` inside these invokes does not reach the forward
   pass (layer-0 MLP acts set to (1 - a) clean + a patch: metric -5.16 at a = 0, 0.5 and 1; a single-invoke trace gives -5.18 -> +5.26).
   Every step therefore takes the gradient at the clean point, and "IG" = plain gradient x (patch - clean) (attribution patching with
   the true gradient): steps 1 vs 10 give the same layer-0 sum (0.21 / 0.23 per pair, simple). So the reproduced "RelP > IG" is
   RelP > plain gradient, which Phase 8 also found (top-20 0.96 vs 0.90). Their IG-inputs function uses the same multi-invoke pattern
   (not tested).
2. **Done correctly, IG over the activations does see the layer-0 site.** Interpolating the layer-0 MLP activation (all positions) on the
   clean input, plain HF: F moves from +4.96 to -4.79 (simple) with the transition at alpha 0.3-0.85; the 10-point left Riemann IG sum
   over layer 0 is 75 % / 92 % of the exact change (simple / nounpp), 50 midpoints 101 % / 100 %. The authors' formula with one trace per
   alpha (`--method ig_fixed`) gives 7.36 per pair on 20 simple pairs (released version 0.23). The earlier statement "the paper's IG
   misses the early site like RelP" (section 2c reading) is withdrawn: it was the plain gradient.
3. **The faithfulness / completeness tests barely need the early site; the rescue test needs it most.** The exact top-1 unit (whole
   MLP output at one position) is layer 0 at the changed token in all four tasks (RelP ranks it 13th-19th). Alone it restores
   0.97-0.99 of the difference when swapped in from the other sentence (rescue), but mean-ablating it alone leaves 0.62-0.95 of the
   margin (completeness test: not necessary) and keeping only it with everything else at the mean gives 0.01-0.04 (faithfulness test:
   useless alone). The subject's number reaches the verb also through the embedding and attention, so the layer-0 MLP is dominant
   (it wins when the two sentences conflict) but redundant (removing it to a neutral mean costs little). Mean-ablation tests reward the
   late writers, which RelP and the plain gradient rank well; swap tests reward the cheapest cut point, which is the early site.
   (Source: Phase 9 unit-level held-out add-back, Qwen3-4B, exact top-1 unit, 80 rows = validation + test, our calibration CLEAN
   mean. keep / remove run on sentence A alone, scale 1 = A untouched, 0 = every MLP output at the mean (attention and embeddings
   natural; mean margin -0.08 to 0.15); rescue runs B with A's unit pasted in. All three are ratios of means over the 80 rows. Per row:
   remove median 0.80 / 0.96 / 0.81 / 0.92 (simple / nounpp / rc / within_rc), lowest decile <= 0.40 / 0.72 / 0.42 / -0.20; keep 90th
   percentile <= 0.02 / 0.06 / 0.08 / 0.03.)
4. Phase 9 unit-level data (held-out, calibration mean) show the same: at K = 20 IG over the inputs beats RelP also on keep in Qwen3-4B
   (0.78 vs 0.62), Qwen3-30B (0.36 vs 0.27), OLMoE (0.71 vs 0.62), Mixtral (0.09 vs 0.06); on remove IG is better in the dense model and
   Mixtral but worse in Qwen3-30B (0.45 vs 0.27 remaining) and OLMoE (0.21 vs 0.19).
5. **Result (2026-11-23, `scripts/relp_xcheck_chain2.sh`, 0 failures, ~2.9 GPU-h; table `results/tables/relp_xcheck_transluce.md`):
   with the interpolation applied, the authors' own IG over the activations beats RelP on THEIR faithfulness test.** Same 300 discovery
   pairs, same 40 test pairs, same eval code, mean of the four tasks:

   | K | faithfulness IG fixed / RelP / IG as released | completeness IG fixed / RelP (lower = better) |
   |---|---|---|
   | 5 | 0.01 / -0.01 / -0.01 | 0.85 / 0.73 |
   | 10 | 0.02 / -0.00 / -0.01 | 0.61 / 0.56 |
   | 50 | 0.26 / 0.07 / 0.04 | 0.28 / 0.28 |
   | 100 | 0.53 / 0.14 / 0.09 | 0.19 / 0.20 |
   | 200 | 0.98 / 0.69 / 0.20 | 0.11 / 0.11 |
   | 500 | 1.34 / 1.35 / 0.55 | 0.02 / 0.03 |
   | 1000 | 1.36 / 1.34 / 0.93 | 0.01 / 0.01 |

   Faithfulness: IG fixed > RelP in 4 / 4 tasks at K = 50, 100 and 200 (K = 200: simple 1.20 vs 1.13, nounpp 0.59 vs -0.22, rc 1.09 vs
   0.91, within_rc 1.04 vs 0.96); tie from K = 500. Completeness: IG fixed worse at K = 5-10 (its top units include redundant layer-0
   neurons), equal at 50, marginally better from 100. Node scores vs our RelP: Pearson 0.71-0.81, top-1 differs in 4 / 4 (IG fixed top-1 =
   a layer-0 neuron at the subject, n1424 in three tasks; RelP top-1 = L34 / L35 final-token writers); 18-23 % of IG fixed's top 200 sit
   in layers 0-2 (RelP 1-2 %), early recovery 0.91-0.995 (RelP 0.025). Cost: RelP ~190 s per task (300 pairs, incl. load), IG fixed
   ~1,900 s (rc 4,700 s at batch 4).
   **Amendment to item 3**: the layer-0 site is useless ALONE under keep (0.01-0.04) but not useless in combination: kept together with
   the late writers it raises faithfulness (IG fixed's top 200 = ~40 early + ~160 late neurons beats RelP's ~200 late ones). Item 3
   holds for single units and for the remove test at small K, not for the keep test of mixed sets. Untested directly (a GPU check would
   evaluate RelP's top 160 + IG fixed's early 40). So the paper's "RelP > IG" at node level is an artefact of the non-interpolating IG.

## 3. Status

- [x] step 1 code comparison (2026-11-22)
- [x] step 2 environment: `/home/ubuntu/ext/TransluceAI_circuits/.venv` (uv sync --frozen of their lock, vllm skipped; Python 3.12.16,
  torch 2.9.0+cu128, transformers 4.57.3, nnsight 0.3.7). Driver `scripts/relp_xcheck_transluce.py`, chain `scripts/relp_xcheck_chain.sh`,
  comparison `scripts/relp_xcheck_compare.py` -> `results/tables/relp_xcheck_transluce.md`, outputs `results/relp_xcheck/qwen3_4b/<task>/`.
  Adapter: their submodule loader accepts only Llama-3.1-8B / Gemma-2 by name; the driver builds the same neuron objects for Qwen3-4B.
- [x] 2a node scores, 2b faithfulness / completeness on our test pairs, 2c their IG baseline: DONE 2026-11-22 22:02Z (~1 GPU-h; section 2c).
- [x] 2d IG over the activations with the interpolation applied (`--method ig_fixed`, chain `scripts/relp_xcheck_chain2.sh`): DONE
  2026-11-23 07:53Z (~2.9 GPU-h); compare / explain re-run 21:45Z (section 2d item 5).
- [ ] optional: Llama-3.1-8B (user's HF login), their own row selection, reporting the causal-mask bug upstream (user's decision).
