# Phase 10 A1-A4: what the four tests measure, why they disagree, a summary score, the size axis, and cost

Agent p10-metrics, 2026-11-23/29, CPU only. Plan: `docs/relp_moe_phase10_plan.md` sections 3 (N1, N6, N14), 4.2 (Q3), 6 (A1-A4).
Data: the held-out SVA add-back (`results/relp_sva_moe/<model>/paper/<task>/`: Phase 9's `p9_addback` and p10-methods' `p10_addback`
/ `p10_addback_signed`, 80 held-out pairs per task = validation + test, expert-position units; dense models: one MLP per layer and
position) for ten models (MoE: Qwen3-30B-A3B, Mixtral-8x7B, Mixtral-8x22B, OLMoE-1B-7B, LLaMA-MoE-v2 top-2 of 8 and top-1 of 7 +
residual; dense: Qwen3-4B, Mistral-7B, Llama-3.1-8B, Llama-3-8B-Instruct = LLaMA-MoE-v2's parent); the twin-reference keep
(p10-x1's `p10_kcf`, 28 SVA cells); the protocol's neuron-level curves (`validation/`, `test/`, RelP) and p10-methods' neuron-level
add-back (`p10_naddback`, X6: SVA for six models, CounterFact and binding); and the non-SVA tasks (49 cells of Phase 8 / 9 step 3-4:
keep / remove from p10-x1's `addback_kr` (X1), twin keep from `p10_kcf`, swap curves from the cells' add-back runs). Every number is a
ratio of means over the held-out rows.
Scripts: `scripts/relp_moe_p10_metrics_{common,data,tests,sparsity,combined,scores,tradeoff,nonsva,plot,all}.py`
(`python scripts/relp_moe_p10_metrics_all.py` re-runs everything). Tables:
`results/tables/relp_moe_p10_{tests,sparsity,combined,combined_scores,tests_random,tradeoff,tests_nonsva}.md`. Figures:
`results/figures/relp_moe_p10_*`. Intermediate data: `results/relp_p10/metrics/`.

Method names: "RelP" = one point, endpoint B; "RelP + input interpolation" = RelP's rules on the 8-step input path; "EAP-IG" = IG over
the inputs, standard form (Hanna et al.); "IG-cond" = IG over the inputs, path-integral form (= conductance); "IG-act" = IG over the
activations (Marks et al.), 10 steps, endpoint B; "RelP + activation interpolation" = RelP's rules with each layer's own activation
interpolated, 10 steps (the authors' "RelP + IG"); "exact" = exhaustive single-unit activation patching; "gradient" = one point, router
frozen; "gradient 8-step" = the input path with the router frozen. **All rankings are signed (helpful units first)**: exact, RelP and
IG-cond from Phase 9, the other six from p10-methods' signed add-backs (2026-11-24). The earlier |value| versions of four of them are
kept for the comparison in section 2.7. Exceptions: the three new SVA models (LLaMA-MoE-v2 top-2 / residual, Llama-3-8B-Instruct) and
the non-SVA tasks have signed runs only for exact, RelP and IG-cond; their gradient, RelP + input interpolation, gradient 8-step and
EAP-IG orders are |value| orders (marked * or "(abs)" in the tables), and they have no run of IG over the activations.

## Summary

1. **The four tests are three experiments, and all four cells of the 2 x 2 now exist.** Rescue and disruption coincide on the
   held-out means (SVA: Pearson >= 0.997 over every label in the seven original models, 0.980-1.000 in the three new ones; non-SVA:
   mean |difference| 0.0004, largest 0.04 over 49 cells), as the literature review derives for pair sets that contain both
   directions; per pair they differ (mean |difference| 0.03-0.12). The real axes are the reference (the twin sentence vs a
   number-neutral mean) and the replaced side (the set vs the rest). The fourth cell, faithfulness with the twin as reference (the rest
   frozen at the twin's values; MIB's counterfactual faithfulness), ran on 28 SVA and 49 non-SVA cells.
2. **They disagree because they reward different units.** Every single unit keeps <= 0.11 of the margin under faithfulness. Late
   writers sit on the diagonal (loss under mean ablation = swap effect, median difference -0.008). Early cut points (Mixtral L0E002,
   8x22B L0E7, the dense layer-0 MLPs) restore 0.08-0.99 under the swap but lose <= 0.01 under mean ablation in the Mistral family
   (redundant: an OR with the embedding), while the Llama layer-0 MLP is also necessary (loss 0.16-0.95, in both Llama-3 models).
3. **Faithfulness is an AND over the path.** I = 1 - faithfulness - completeness value (0 if units add up) is 0.08-0.69 at K = 20
   in the MoE models and -0.05-0.56 in the dense ones. A set passes keep only when it reaches most layers: keep follows "slots touched
   per layer" (Spearman 0.87 pooled, 0.90 within model) better than K (0.81). 50 % needs 1-7.5 units under rescue, 1.7-17 under
   completeness, 13-71 under faithfulness.
4. **Mixtral-8x22B's faithfulness at K = 20 (0.007-0.029 for the seven signed rankings)** is depth times top-2: its K = 20 sets touch
   12-14 slots of a 56-layer model (0.21-0.25 per layer), keep needs ~0.72 slots per layer (~72 units, ~1.8 routed experts per slot);
   the same sets are necessary (completeness value 0.45-0.48), so I ~ 0.5. Every ranking, exact included, gives <= 0.03.
5. **Top-2 routing alone does not make keep hard** (new models, 6.4). LLaMA-MoE-v2, whose experts are carved out of
   Llama-3-8B-Instruct's MLP, needs as few units as its dense parent for faithfulness 50 % (K 16.5-17.0 vs 17.5) and keeps 0.49-0.73 at
   K = 20; Mixtral-8x7B, upcycled from Mistral-7B, needs twice its parent's (36 vs 19) and keeps 0.05-0.13. LLaMA-MoE reaches keep 0.5 with
   0.42-0.53 slots per layer and 1.1-1.25 units per slot, Mixtral-8x7B with 0.72-1.02 and 1.5-1.85.
6. **Size axis.** By all units, fine-grained MoE circuits look 10-100x sparser than dense ones; by the units the pair actually routes,
   Mixtral-family circuits are as large as dense ones (faithfulness 50 % at 10-11 % of routed units vs 7-13 % dense), Qwen3 / OLMoE
   5-8x smaller (1.4 % / 2.2 %) and LLaMA-MoE 2-3x smaller (4.6-5.0 %). At the neuron level the ten models need 6e-6 to 1.3e-4 of the
   routed neurons (8x22B faithfulness: not reached); neurons need 150-6,600x fewer routed neurons than expert units. **Final choice:** log K for every score and method
   comparison; the share of active (routed-in-the-pair) units for every statement about circuit size across models; the share of all
   units only with E / k.
7. **Signed rankings remove the dense faithfulness bias** (2.7): signed minus |value| at K = 20-50 is +0.04 to +0.10 on faithfulness in
   the dense models (their negative last-layer writers drop out), <= 0.016 in the MoE models; method conclusions do not change.
8. **Combined score.** No candidate orders the methods the same way in every model. Faithfulness is the most consistent test (Kendall's
   W 0.84-0.85 as an area over the seven signed models and over all ten), rescue 0.68-0.71, completeness the least (0.12-0.16;
   uncorrelated with rescue). The review's scores on log K (1-200): G (area between the capped keep and remove curves) W 0.53 (10 models:
   0.57), **H** (harmonic mean of the three capped areas) **W 0.67 (10 models: 0.68; MoE 0.75-0.82)**. G is negative for every ranking in
   Mixtral-8x7B and 8x22B; on K <= 20, G / H are undefined in 8x22B for 13 of 36 ranking-task cells.
9. **Better than random (Shi et al.'s tests, MoE).** Per held-out row against the matched random sets: rescue beats random in 83-99 % of
   the (ranking, task, K <= 20) cells, completeness in 74-96 %, faithfulness in 74-79 % in Qwen3 / OLMoE, 52-53 % in LLaMA-MoE, 25 % in
   Mixtral-8x7B and 6 % in 8x22B.
10. **IG over the activations (10 steps; every original model but 8x22B) is not worth its cost**: it ties the input-path methods (H 0.55
   vs 0.55-0.58 MoE, 0.66 vs 0.66-0.68 dense) at 250-740 forward equivalents per pair against 27; RelP + activation interpolation
   likewise. **Neurons** (X6, SVA, six models): the expert-level order repeats - RelP + input interpolation best on faithfulness in 6 of
   6, IG over the inputs best on rescue in 4 of 6, a RelP variant best on completeness in 5 of 6.
11. **Cost.** At 27 forward equivalents per pair the best input-path method beats or matches exhaustive patching (90-1,300) on every test,
   in MoE and dense models; one-point RelP (4) is the best cheap method on every test.
12. **Non-SVA tasks (49 cells; 6.1).** The runs hold two unit types under the same ranking names, analysed separately. With whole experts
   (every position, comparable with the SVA units) IG-cond is the best of the five rankings in most cells on every test but completeness
   (rescue 26 / 31 MoE and 14 / 18 dense cells; faithfulness 25 / 31, 14 / 18; H 25 / 31, 16 / 18; completeness 14 / 31 in MoE, RelP 9,
   exact 6); G is negative for every ranking in the three MoE models; W across cells H 0.75, G 0.71, rescue 0.70, faithfulness 0.58,
   completeness 0.57. With role units (an expert at the changed word or the final token) mean-reference faithfulness is capped by the
   positions the units do not cover: keeping every role unit gives -0.02 to 0.33 of the margin, so its method order is noise (W 0.15);
   the twin reference reaches 0.83-0.95 and orders methods consistently (W 0.75).
13. **The full 2 x 2 (6.2).** On SVA, twin-reference faithfulness is LOWER than mean-reference faithfulness in every model and ranking
   (log-K areas 0.02-0.48 vs 0.16-0.54): the rest frozen at the other sentence's values pushes the margin the wrong way (spoofing). On
   the non-SVA whole experts it is close (+0.05, Spearman 0.78), for role units higher (+0.21) because the mean also ablates the
   uncovered positions. IG-cond gives the highest twin-reference faithfulness of the rankings that have it (exact, RelP, IG-cond, RelP
   top 50 + patches, Lu) in 28 of 28 SVA cells and 49 of 49 non-SVA cells (both unit types).
14. **Recommendation (D3; 4.3).** Report three experiments - the swap (rescue = disruption), faithfulness under BOTH references, and
   completeness - as capped log-K areas with bootstrap intervals and matched-random rows. One number: H on log K; mean-test companion:
   G (with G_cc where a random reference exists); faithfulness also as CMD. When units do not cover every position, report faithfulness
   with the twin reference (or restrict the mean replacement to the units' positions). Size axis as in item 6.

## 1. What each test does (A1; code checked)

Code: `scripts/relp_sva_moe_run.py` `evaluate` (built by `scripts/relp_moe_p9_run.py addback`), `moetrace/relp_moe_stream.py`
`Override` / `_apply_override`, `moetrace/relp_sva.py` `summarize`, `calibrate_q`, `position_mask`.

| test (intervention) | input | units in the set | every other routed unit | attention, embeddings, norms, router | value |
|---|---|---|---|---|---|
| rescue (denoise) | B | A's values, frozen | live (recomputed) | live | (m - B) / (A - B) |
| disruption (noise) | A | B's values, frozen | live | live | (A - m) / (A - B) |
| faithfulness (keep) | A | live | calibration mean, frozen | live | (m - E) / (A - E) |
| completeness (remove) | A | calibration mean, frozen | live | live | (m - E) / (A - E); share LEFT, lower = better |

- **What is mean-ablated.** Units are (layer, position, expert) at every non-special position of every layer (BOS untouched; for
  dense models expert 0 = the MLP). The value is q = routing weight x SiLU(g) * u, the input of the down projection; the mean is
  E[q | expert routed] per (layer, position, expert, neuron) over the 40 calibration A sentences (both number directions). It is
  applied only to experts the LIVE router selects; unrouted experts stay absent; an expert never routed in calibration gets 0. The
  router, attention, embeddings and norms are never ablated. E (empty) = every routed unit at the mean: -0.18 to +0.46 logits against
  A = 2.8 to 5.6, i.e. close to the midpoint of A and B.
- **Swap semantics at an MoE site.** An expert routed live but not in the source run gets q = 0, a source-only expert is added;
  routing below is recomputed, the patched layer is not rerouted (Phase 8 2.1b: five semantics, same conclusions).
- **The 2 x 2.** Reference (twin / mean) x replaced side (set / rest). Twin-set = disruption (rescue = the same with A and B
  exchanged); mean-set = completeness; mean-rest = faithfulness; twin-rest (MIB's counterfactual faithfulness: everything outside the
  circuit gets the twin's values) is p10-x1's keep_cf (section 6.2). A third difference rides on the second axis: whatever is replaced is frozen,
  so in faithfulness nothing downstream of a kept unit can react, while in the other three tests everything outside the set reacts.
- **Rescue = disruption** (`relp_moe_p10_tests.md` section 2): over 672-1,122 labels per model, mean |difference| 0.002-0.011, Pearson
  0.997-1.000. This confirms the literature review's derivation (`docs/lit/circuit_evaluation.md` 2.1): disruption on (A, B) is
  rescue on (B, A) with the sign flipped, so the two means coincide when the pair set contains both directions. Our held-out pairs
  appear in one direction each (73-79 of the 76-80 held-out groups are singletons), but both directions are present about half each (e.g. simple:
  23 / 17 plural-A rows in validation, 19 / 21 in test). Per row the identity does not hold: for the signed exact, RelP and IG-cond
  sets at K = 1, 5, 20 the mean |rescue - disruption| per row is 0.03-0.12 and the row-level correlation 0.07-0.47, and the offset
  has opposite signs in the two directions (plural-A rows +0.01 to +0.08, singular-A rows -0.01 to -0.06 in five of seven models;
  +0.04 / -0.035 at K = 1, 0.00 at K = 20) - the per-direction AND / OR asymmetry of Heimersheim and Nanda, cancelled by the balanced
  mix. On tasks whose manifest holds both directions of every pair the identity is exact: over the 49 non-SVA cells the largest
  |rescue - disruption| is 0.03 (role units) / 0.04 (whole experts) and the mean 0.0004 (bf16 level). The three new SVA models agree
  (Pearson 0.995 / 0.980 / 1.000). Disruption is therefore not reported separately below; on a task whose pairs are not balanced across
  directions, report both.

Vocabulary (checked against `docs/lit/circuit_evaluation.md` 1.5 and 2.1):
- **Rescue** = denoising (Heimersheim and Nanda 2404.15255), Miller et al.'s (2407.08734) Table 3 row "corrupt input, restore clean,
  circuit": pair-specific *sufficiency of a cross-section*. H&N: denoising "shows whether the patched activations were sufficient to
  restore the model behaviour. This implies the components make up a cross-section of the circuit"; Miller et al.: this direction
  "allows the signal from the clean input to flow through edges not included in the circuit". That is why one early cut point can
  restore everything.
- **Disruption** = noising (H&N), row "clean input, ablate circuit": pair-specific *necessity against a conflicting value*. In Li and
  Janson's (2409.09951) terms the swap is a *partial* (counterfactual) ablation: it deletes only the pair-specific information and
  *spoofs* with B's value ("causes the model to treat x like a different input x'").
- **Faithfulness** (keep, mean) = row "clean input, ablate complement -> maintain performance": task-general *sufficiency of C alone*.
  Chen et al. (2505.10039) Corollary 1: the minimal set with optimal faithfulness holds "all edges from the AND gates, all edges from
  the ADDER gates, and any one edge from each OR gate" - so a set that holds one member of a serial chain keeps ~nothing.
- **Completeness** (remove, mean) = row "clean input, ablate circuit -> destroy performance" with a mean value: task-general *necessity
  against a neutral value*. Chen et al. Corollary 1: the minimal set with optimal completeness holds "all edges from the OR gates, all
  edges from the ADDER gates, and any one edge from each AND gate" - so OR-redundant units (backups) score as unnecessary. The mean is
  one of Li and Janson's *total* ablations: mostly deletion, though it can still spoof by moving activations off distribution.
- Miller et al.: faithfulness moves with the ablation value, the node / edge level and the positions ablated ("The task cannot be
  separated from the ablation methodology"); our keep ablates every non-special position, their "lower faithfulness" setting.
- Our earlier wording ("sufficient cut", "necessity under deletion", "AND along the path", "spoofing") matches these sources; the one
  correction is that a mean is not spoofing-free (Li and Janson), only much less spoofing than the twin.

## 2. Why the tests disagree (A1)

![four tests](../figures/relp_moe_p10_tests_curves.png)

### 2.1 Single units

![single units](../figures/relp_moe_p10_tests_anatomy.png)

The top-1 unit of every signed ranking under all four tests (budget-1 rows; 70 distinct units in 28 cells; `relp_moe_p10_tests.md` section 4):

| class (held-out swap value, site) | units | rescue | faithfulness | completeness value (left) | I |
|---|---|---|---|---|---|
| early cut point (layers 0-2 at the changed word, rescue >= 0.05) | 19 | 0.08-0.99 | 0.00-0.04 | 0.05-1.03 | -0.04 to 0.93 |
| late writer (second half, rescue >= 0.02) | 42 | 0.07-0.35 | -0.02-0.11 | 0.70-0.94 | 0.04-0.31 |
| negative writer (Qwen3-4B last layer; top-1 only of the absolute-value orders) | (2) | -0.29 / -0.18 | 0.00 | 1.32 / 1.20 | -0.32 / -0.20 |
| weak alone (IG-cond's Qwen3 top-1 L2E115; Lu's L0 picks) | 7 | <= 0.011 | <= 0.03 | 1.00-1.01 | ~0 |

- **No single unit is faithful.** The largest single-unit faithfulness in any cell is 0.109 (OLMoE L12E004). A late writer kept alone
  reads a residual in which everything upstream sits at the number-neutral mean, so it writes its mean output.
- **Late writers are linear.** Their loss under mean ablation equals their swap effect (median difference -0.008, interquartile range
  -0.025 to 0.001). For a unit that adds c_A or c_B to the margin, the mean is near (c_A + c_B) / 2 and A - E near (A - B) / 2, so
  (c_A - c_mean) / (A - E) = (c_A - c_B) / (A - B): the two normalisations cancel.
- **Early cut points are dominant but redundant.** In the Mistral family the swap restores 0.08-0.99 (Mixtral L0E002 0.91-0.98,
  8x22B L0E7 0.12-0.18, Mistral-7B L0 MLP 0.08-0.49) while mean ablation loses <= 0.01 (completeness value 0.99-1.03): given B's value
  the unit overrides the number carried by the embedding and attention (spoofing); given a neutral mean it does not, and the rest
  recomputes the number (an OR). Qwen3-4B's layer-0 MLP is partly necessary (value left 0.62-0.95) and Llama-3.1-8B's clearly
  (0.05-0.70; nounpp 0.05): in Llama the early unit is an AND link. Llama-3-8B-Instruct's layer-0 MLP behaves the same (swap 0.91-0.98,
  value left 0.05-0.84). LLaMA-MoE-v2 has no dominant early unit: top-2's best early experts restore 0.14-0.35 (L1E3); the residual
  variant's always-on residual expert L0E7 restores 0.53-0.74 and is redundant under mean ablation (value left 0.80-0.93), like
  Mixtral's L0E002 but weaker.
- **Joint-only units.** IG-cond ranks Qwen3 L2E115 first in all four tasks; alone it moves nothing under any test (<= 0.011). Its value
  is joint (Phase 9: only the whole early layer matters).

### 2.2 Sets: interaction across the set boundary

With f(X) = margin when only the units in X run live and every other routed unit sits at the mean, faithfulness(S) = (f(S) - f(0)) /
(f(all) - f(0)) and the completeness value(S) = (f(not S) - f(0)) / (f(all) - f(0)). If units added up, the two would sum to 1.
**I(S) = 1 - faithfulness - completeness value** is the normalised interaction between the set and the rest: > 0 = the set's units need
units outside it (AND, complementarity), < 0 = the two halves substitute (OR), 0 = additive.

![interaction](../figures/relp_moe_p10_tests_interaction.png)

| K = 20, signed rankings, 95 % group bootstrap | I (exact) | I (RelP) | I (IG-cond) | faithfulness (RelP) | completeness value (RelP) |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 0.46 [0.41, 0.52] | 0.46 [0.41, 0.52] | 0.19 [0.15, 0.23] | 0.27 | 0.27 |
| Mixtral-8x7B | 0.52 [0.48, 0.55] | 0.60 [0.57, 0.63] | 0.69 [0.62, 0.76] | 0.05 | 0.34 |
| Mixtral-8x22B | 0.51 [0.48, 0.54] | 0.55 [0.51, 0.58] | 0.49 [0.42, 0.55] | 0.01 | 0.45 |
| OLMoE | 0.21 [0.18, 0.24] | 0.19 [0.16, 0.22] | 0.08 [0.05, 0.11] | 0.62 | 0.19 |
| Qwen3-4B | 0.12 [0.07, 0.16] | 0.19 [0.15, 0.23] | -0.00 [-0.06, 0.05] | 0.77 | 0.04 |
| Mistral-7B | 0.31 [0.27, 0.34] | 0.54 [0.49, 0.59] | 0.31 [0.28, 0.35] | 0.31 | 0.15 |
| Llama-3.1-8B | 0.49 [0.46, 0.53] | 0.55 [0.50, 0.59] | 0.36 [0.32, 0.39] | 0.43 | 0.03 |
| LLaMA-MoE-v2 top-2 | 0.38 [0.32, 0.44] | 0.28 [0.22, 0.34] | 0.26 [0.20, 0.30] | 0.58 | 0.14 |
| LLaMA-MoE-v2 residual | 0.26 [0.17, 0.33] | 0.28 [0.20, 0.36] | 0.23 [0.15, 0.30] | 0.63 | 0.09 |
| Llama-3-8B-Instruct | 0.48 [0.44, 0.52] | 0.45 [0.41, 0.50] | 0.35 [0.31, 0.39] | 0.53 | 0.02 |

I is -0.02 to 0.22 for most single units (0.68 for Llama's layer-0 MLP), peaks at K = 5-50 (0.19-0.82) and falls to 0 or below (down
to -0.26, overshoot) once the set holds the full path (`relp_moe_p10_tests.md` section 8). A middle-sized set is necessary (removing it loses half the margin) but not sufficient (keeping only
it restores little): its units need the rest of the path.

### 2.3 What it takes to pass each test

| median over tasks and the nine signed rankings | units for rescue 50 % | for completeness <= 0.5 | for faithfulness 50 % | slots per layer at faithfulness 0.5 | routed units per slot | layers |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B (8 of 128) | 5.8 | 7.6 | 28-30 | 0.36 | 1.7 | 48 |
| Mixtral-8x7B (2 of 8) | 1.0 | 10.6 | 36-39 | 0.68 | 1.6 | 32 |
| Mixtral-8x22B (2 of 8) | 7.5 | 17.1 | 71-72 | 0.72 | 1.8 | 56 |
| OLMoE (8 of 64) | 3.7 | 4.3 | 15 | 0.55 | 1.7 | 16 |
| Qwen3-4B (dense) | 1.0 | 2.9 | 13 | 0.39 | 0.9 | 36 |
| Mistral-7B (dense) | 3.0 | 6.0 | 19 | 0.60 | 1.0 | 32 |
| Llama-3.1-8B (dense) | 1.0 | 2.3 | 18-19 | 0.57 | 1.0 | 32 |
| LLaMA-MoE-v2 top-2 (2 of 8) | 2.3 | 3.9 | 17 | 0.42-0.53 | 1.1-1.25 | 32 |
| LLaMA-MoE-v2 residual (1 of 7 + residual) | 1.0 | 3.5 | 15-18 | 0.41-0.46 | 1.1-1.3 | 32 |
| Llama-3-8B-Instruct (dense) | 1.0 | 1.7 | 16-21 | 0.53-0.69 | 1.0 | 32 |

(`relp_moe_p10_sparsity.md` section 2a; the faithfulness range adds the median over the nine rankings plus Lu and random in
`relp_moe_p10_tests.md` section 7, which also gives the slot columns; a slot = one layer at one position.) Over every model, task,
ranking and K, faithfulness follows the number of slots the set touches per layer (Spearman 0.87 pooled, 0.90 within a model) more closely
than K (0.81) or the routed share (0.72). Rescue needs one cut point; faithfulness needs a path through roughly half to three quarters of
the layers, with ~1.6-1.8 routed experts per slot in Qwen3, OLMoE and the Mixtral family. LLaMA-MoE-v2 needs fewer slots (0.41-0.53 per
layer) and ~1.2 experts per slot (rows for the three new models: exact, RelP and IG-cond only).

### 2.4 Why Mixtral-8x22B's faithfulness at K = 20 is 0.01-0.03

| K = 20 | faithfulness (exact / RelP / IG-cond, signed) | slots touched | per layer | share of the final position's routed units | I |
|---|---|---|---|---|---|
| simple | 0.00 / -0.01 / 0.01 | 11.7 | 0.21 | 0.13 | 0.66 |
| nounpp | 0.03 / 0.02 / 0.02 | 12.3 | 0.22 | 0.07 | 0.46 |
| rc | 0.03 / 0.01 / 0.05 | 14.0 | 0.25 | 0.08 | 0.32 |
| within_rc | 0.00 / 0.01 / 0.02 | 13.7 | 0.24 | 0.15 | 0.63 |

1. No unit is faithful alone (the 8x22B top units keep <= 0.006).
2. Faithfulness needs a path: in 8x22B it reaches 0.5 at ~0.72 slots per layer = ~40 slots x 1.8 routed experts = ~72 units. The K = 20
   sets of every ranking reach 0.21-0.25 slots per layer. Mixtral-8x7B (32 layers) needs ~39 units for the same 0.5 and has 0.05-0.15 at
   K = 20; OLMoE (16 layers) needs ~15 and has 0.60-0.75.
3. The same K = 20 sets are necessary: removing them leaves 0.45-0.48, so I ~ 0.5.
4. It is not a method failure: all seven signed rankings give 0.007-0.029 (bootstrap intervals include 0 for exact and RelP). At the neuron level (simple only) RelP's top 1,000 neurons keep 0.21.
So: depth (56 layers) x top-2 granularity (each routed expert is half of its slot's MLP, both are needed) x the freezing of everything
outside the set.

### 2.5 How many units sit outside a K-unit set

| per held-out row (mean of 4 tasks) | layers x positions | routed units at A | routed in the pair (A or B) | all units | K = 20 as % of routed | routed neurons outside 20 units |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 216 | 1,728 | 1,970 | 27,648 | 1.2 % | 1.50 M |
| Mixtral-8x7B | 144 | 288 | 319 | 1,152 | 6.9 % | 4.28 M |
| Mixtral-8x22B | 252 | 504 | 566 | 2,016 | 4.0 % | 8.94 M |
| OLMoE | 72 | 576 | 632 | 4,608 | 3.5 % | 0.63 M |
| Qwen3-4B | 162 | 162 | 162 | 162 | 12.3 % | 1.38 M |
| Mistral-7B / Llama-3.1-8B / Llama-3-8B-Instruct | 144 | 144 | 144 | 144 | 13.9 % | 1.78 M |
| LLaMA-MoE-v2 top-2 / residual | 144 | 288 | 299 / 304 | 1,152 | 6.7 % / 6.6 % | 0.50 M |

Under faithfulness all of the "routed units at A" minus the kept ones sit at the mean. A dense K = 20 set covers 12-14 % of the slots, an
MoE K = 20 set 1-7 % of the routed units and a smaller share of the slots.

### 2.6 Which test supports which claim

- **Rescue (= disruption)**: "these units carry the A-vs-B information at a cut through the model" - good for locating where the contrast
  enters (early cut points) and where it is written (late writers). It rewards a single dominant unit and says nothing about whether the
  rest of the circuit is in the set.
- **Completeness**: "these units are necessary under deletion" - blind to redundant units (OR), so an early unit that dominates the swap
  can score 0; it orders the methods differently in every model (section 4).
- **Faithfulness**: "these units alone carry the behaviour" - an AND over the whole path; tiny for every small set in deep top-2 models;
  the right test for a circuit claim, the wrong one for "where does the information enter".

### 2.7 Signed vs |value| order, and a replication

p10-methods re-ran the add-back with signed versions of the rankings that existed only in |value| order (gradient, RelP + input
interpolation, gradient 8-step, EAP-IG; plus IG over the activations and RelP + activation interpolation in both orders).
`relp_moe_p10_tests.md` sections 11-12.

| signed minus absolute-value order, mean over the family's models and 4 tasks | K = 5 | K = 20 | K = 50 |
|---|---|---|---|
| faithfulness, dense (8 methods) | 0.00-0.01 | +0.04 to +0.09 | +0.07 to +0.10 |
| completeness value left, dense | -0.03 to -0.07 | -0.01 to -0.02 | ~0 |
| rescue, dense | 0.00 to +0.07 | ~0 | ~0 |
| any test, MoE (8 methods) | <= 0.001 | <= 0.023 | <= 0.016 |

- **The dense faithfulness bias was real and is gone**: |value| orders put the dense models' negative last-layer writers (Qwen3-4B L35,
  rank 1-20) into small sets; signed orders raise dense faithfulness at K = 20-50 by 0.04-0.10. In the MoE models the first negative unit
  of a |value| ranking sits at rank 12-124, so nothing changes there (<= 0.02).
- **Conclusions that change**: the dense best-method entries move (Qwen3-4B: faithfulness winner EAP-IG instead of IG-cond); the
  cross-model agreement on faithfulness rises (Kendall's W 0.59 -> 0.84 on the routed-share grid) and on the combined scores (H_3 0.51 ->
  0.64). The MoE results and every statement of sections 2.1-2.6 stand.
- **Replication**: p10-methods' re-runs of the Phase-9 signed rankings (exact, RelP, IG-cond; same rows, new batches) agree with Phase 9
  at Pearson 1.000, mean |difference| 0.001, largest 0.036 over 752 labels (`relp_moe_p10_tests.md` section 12).


## 3. Sparsity axis (A2)

![sparsity](../figures/relp_moe_p10_sparsity_expert.png)

Denominators (per prompt, non-special positions): ALL = layers x positions x E; ROUTED = units routed at A or B in the pair (dense =
all). The share of a set = mean over rows of |set AND routed| / |routed|. Areas = mean over a log grid: routed share 10^-3 ... 1 (31
points, MIB's range), all units 10^-5 ... 1 (51 points); below the smallest measured set the curve is the empty set (0, or 1 for the
completeness value), linear in log x between points, flat above the full eligible set.

| share of units at which the test reaches 50 % (median over tasks and the nine signed rankings) | rescue: routed / all | faithfulness: routed / all | completeness: routed / all |
|---|---|---|---|
| Qwen3-30B-A3B | 0.28 % / 0.019 % | 1.4 % / 0.10 % | 0.37 % / 0.025 % |
| Mixtral-8x7B | 0.68 % / 0.20 % | 11.0 % / 4.2 % | 3.8 % / 1.2 % |
| Mixtral-8x22B | 1.4 % / 0.45 % | 10.0 % / 3.2 % | 3.0 % / 1.0 % |
| OLMoE | 0.56 % / 0.077 % | 2.2 % / 0.30 % | 0.66 % / 0.086 % |
| Qwen3-4B | 1.4 % | 7.4 % | 1.9 % |
| Mistral-7B | 1.7 % | 12.7 % | 4.7 % |
| Llama-3.1-8B | 1.3 % | 11.7 % | 1.6 % |
| LLaMA-MoE-v2 top-2 | 0.83 % / 0.22 % | 5.0 % / 1.3 % | 1.6 % / 0.44 % |
| LLaMA-MoE-v2 residual | 0.50 % / 0.13 % | 4.6 % / 1.2 % | 0.92 % / 0.25 % |
| Llama-3-8B-Instruct | 0.90 % | 12.4 % | 1.7 % |

- **"MoE circuits are sparse" depends on the denominator.** Over all units an MoE has E / k times more units than it uses (Qwen3 16x,
  OLMoE 8x, Mixtral 4x), so fine-grained MoE circuits look 10-100x sparser than dense ones. Over the routed units the Mixtral family
  needs as large a share as the dense models (10-11 % vs 7-13 % for faithfulness), LLaMA-MoE-v2 2-3x less than its dense parent
  (4.6-5.0 % vs 12.4 %, at the same count K ~ 17), and Qwen3 / OLMoE 5-8x less (1.4 % / 2.2 %).
- **Neurons** (RelP protocol ranking, mean baseline; `relp_moe_p10_sparsity.md` section 5, figure `relp_moe_p10_sparsity_neuron.png`):
  faithfulness 50 % at 2.7e-5 (Mistral-7B), 3.0e-5 (both Llama-3), 3.7e-5 / 9.8e-5 (LLaMA-MoE-v2 residual / top-2), 4.4e-5 (Mixtral),
  4.9e-5 (OLMoE), 8.3e-5 (Qwen3-30B), 1.3e-4 (Qwen3-4B) of the routed neurons = 20-242 neurons; Mixtral-8x22B (simple only) does not
  reach 50 % with 1,000 (0.21). On this axis MoE and dense overlap.
- **Granularity** (`relp_moe_p10_sparsity_granularity.png`): for 50 % rescue or faithfulness, expert-position units need 150-490x (Qwen3,
  OLMoE), 450-1,340x (LLaMA-MoE-v2) and 740-6,600x (Mixtral family, dense) more routed neurons than single neurons. An expert unit
  carries hundreds of irrelevant neurons.
- **Neuron-level method comparison** (p10-methods X6, signed rankings, mean baseline, 4 tasks each; `relp_moe_p10_sparsity.md` section
  5b; Qwen3-30B, Mixtral-8x7B, OLMoE, Qwen3-4B, Mistral-7B, Llama-3.1-8B): the expert-level pattern repeats. Faithfulness: RelP + input
  interpolation best in 6 of 6 (area over log K 1-1,000: 0.37 Mixtral ... 0.83 OLMoE; median K for 50 % 20-108 neurons, vs one-point
  RelP 31-187). Rescue: IG over the inputs (EAP-IG or IG-cond) best in 4 of 6 (median K 3-18 neurons vs RelP 15-47), RelP + input
  interpolation in OLMoE and Qwen3-4B. Completeness: a RelP variant leaves the least in 5 of 6 (IG-cond in Llama; IG over the inputs
  leaves 0.04-0.09 more in the MoE models). IG over the activations is never best. Endpoint A or B makes no difference (RelP A = B within
  0.008). Non-SVA neurons: section 6.3.
- **Zero baseline**: at the neuron level, zero-ablating everything outside the set gives faithfulness ~0 for 1-1,000 neurons in every model
  (areas -0.01 to 0.04 vs 0.02-0.67 with the mean); rescue is baseline-free and completeness changes by <= 0.04. The zero baseline is not
  usable for the keep test.
- **Size axis, reconciled with the review** (`docs/lit/circuit_evaluation.md` 4.3: log count primary, share of ACTIVE units
  secondary). Our "routed in the pair" share IS the review's active-unit share (the union of the two sentences' routed units; at
  neuron level the neurons of routed experts). The two recommendations differ only in which axis comes first, and the data say
  where each belongs: (1) **scores and method comparisons use log K** - it is what a method outputs and what verification cost
  scales with, and per-model method orders are the same on both axes (Spearman 0.93-0.99, `relp_moe_p10_combined.md`), so nothing
  is gained by the share there; (2) **every statement about circuit size across models (MoE vs dense, Qwen3 vs Mixtral) uses the
  active-unit share**, because a count means different things in models of different depth and width (K = 20 is 1 % of Qwen3's
  routed units and 14 % of a dense model's); (3) the share of ALL units is given only as a labelled third number with the E / k
  factor (16x Qwen3, 8x OLMoE, 4x Mixtral). Final choice: log K primary, active share for size claims. The A2 areas above stay as the
  size statement; the A3 scores below are recomputed on log K.

## 4. Combined score (A3)

![combined](../figures/relp_moe_p10_combined.png)

Candidates per (model, method), on the routed-share grid: CPR_t = area (MIB's integrated circuit performance; completeness: 1 - area of the
value left), CMD_t = mean |target - curve| (MIB's circuit-model distance; penalises overshoot), H_fc = harmonic mean of faithfulness
(clipped at 1) and completeness, H_3 = harmonic mean of rescue, faithfulness (clipped) and completeness, mean_3, CMD_3. The seven signed
rankings that exist for all seven models (exact, RelP, gradient, RelP + input interpolation, gradient 8-step, EAP-IG, IG-cond), 400
bootstrap replicates (`relp_moe_p10_combined.md`).

| candidate (signed rankings) | Kendall's W across models [95 %] | W, MoE only | W, dense only | separation (best - median, in bootstrap SDs) | method order (first four) |
|---|---|---|---|---|---|
| rescue (CPR) | 0.68 [0.63, 0.69] | 0.65 | 0.87 | 10.0 | EAP-IG > gradient 8-step > IG-cond > exact |
| faithfulness (CPR) | **0.84** [0.78, 0.90] | 0.86 | 0.86 | 2.0 | RelP + input interp > EAP-IG > gradient 8-step > IG-cond |
| faithfulness (CMD) | 0.75 [0.70, 0.78] | 0.88 | 0.70 | 2.1 | RelP + input interp > EAP-IG > gradient 8-step > IG-cond |
| completeness (CPR) | **0.16** [0.12, 0.26] | 0.59 | 0.18 | 3.3 | RelP + input interp > RelP > gradient 8-step > EAP-IG |
| H_fc | 0.63 [0.52, 0.66] | 0.76 | 0.75 | 4.0 | RelP + input interp > EAP-IG > gradient 8-step > IG-cond |
| H_3 | 0.64 [0.52, 0.67] | 0.65 | 0.79 | 3.3 | EAP-IG > gradient 8-step > RelP + input interp > IG-cond |
| CMD_3 | 0.54 [0.46, 0.58] | 0.50 | 0.81 | 5.3 | EAP-IG > gradient 8-step > RelP + input interp > IG-cond |

(With the earlier |value| orders for four methods W was 0.64 / 0.59 / 0.84 / 0.14 / 0.50 / 0.51 / 0.53: the signed rankings raise the
agreement on faithfulness and on the combined scores, mostly through the dense models. With the three new models added - 10 models,
|value| orders standing in for four of their seven rankings - W is 0.70 / 0.72 / 0.80 / 0.14 / 0.68 / 0.69 / 0.62 in the order of the
table, with the same leading methods.)

- **The tests order the methods differently.** Spearman between the method orders (mean over models): rescue vs faithfulness 0.64, rescue
  vs completeness 0.06, faithfulness vs completeness 0.26. Rescue rewards the input-path methods (they find the early cut points);
  completeness rewards one-point RelP in Qwen3 and OLMoE (the late writers, whose removal costs; IG's early units are redundant),
  RelP + input interpolation in the Mixtral family and Mistral-7B, EAP-IG in Llama, the gradient 8-step path in Qwen3-4B.
- **Best method per model** (share of bootstrap replicates in which it stays best): rescue EAP-IG in 5 of 7 (0.92-1.00); faithfulness
  RelP + input interpolation in 5 of 7; H_fc RelP + input interpolation in 5 of 7; H_3 EAP-IG in 4, RelP + input interpolation in 3.
- **Robust to the x axis**: the same candidates over log K instead of the routed share give the same per-model method orders (Spearman
  0.93-0.99 on average, minimum 0.79).

### 4.1 The review's scores G and H (log K), next to H_3 and CMD

`relp_moe_p10_combined_scores.md`, figure `relp_moe_p10_combined_scores.png`, script `scripts/relp_moe_p10_metrics_scores.py`. Log-K
grid 1, 2, 5, 10, 20, 50, 100, 200 (a K at or above the eligible units takes the full set's value), trapezoid weights on log K (the
CRS form of Vaidyanathan et al. 2026), capped curves R = clip(rescue), F = clip(faithfulness), N = clip(1 - completeness value);
A_R, A_F, A_N their weighted means; **G = A_F + A_N - 1** (the log-K area between the capped keep and remove curves: Bluecher et
al.'s symmetric relevance gain with Vaidyanathan et al.'s size weighting); **H = 3 / (1/A_R + 1/A_F + 1/A_N)**; chance-corrected
G_cc = G - G_random and H_cc (harmonic mean of (A - A_rand) / (1 - A_rand)) for the MoE models, whose runs hold matched random sets.

| log K 1-200, mean of 4 tasks, signed | G (exact / RelP / RelP + input interp / EAP-IG / IG-cond / IG-act) | G_cc (same) | H (same) |
|---|---|---|---|
| Qwen3-30B-A3B | -0.08 / 0.03 / 0.05 / 0.01 / -0.07 / 0.01 | 0.77 / 0.88 / 0.91 / 0.87 / 0.79 / 0.87 | 0.47 / 0.54 / 0.55 / 0.55 / 0.51 / 0.54 |
| Mixtral-8x7B | -0.19 / -0.13 / -0.04 / -0.08 / -0.09 / -0.15 | 0.40 / 0.47 / 0.55 / 0.51 / 0.50 / 0.44 | 0.44 / 0.45 / 0.52 / 0.52 / 0.51 / 0.47 |
| Mixtral-8x22B | -0.36 / -0.31 / -0.23 / -0.29 / -0.29 / - | 0.32 / 0.37 / 0.45 / 0.39 / 0.39 / - | 0.29 / 0.32 / 0.40 / 0.39 / 0.38 / - |
| OLMoE | 0.22 / 0.21 / 0.25 / 0.22 / 0.16 / 0.24 | 0.97 / 0.97 / 1.00 / 0.98 / 0.92 / 0.99 | 0.63 / 0.63 / 0.65 / 0.64 / 0.62 / 0.64 |
| Qwen3-4B | 0.32 / 0.24 / 0.31 / 0.34 / 0.34 / 0.32 | - | 0.72 / 0.64 / 0.68 / 0.73 / 0.73 / 0.72 |
| Mistral-7B | 0.10 / 0.09 / 0.18 / 0.08 / 0.08 / 0.10 | - | 0.60 / 0.57 / 0.62 / 0.61 / 0.61 / 0.60 |
| Llama-3.1-8B | 0.35 / 0.19 / 0.30 / 0.38 / 0.35 / 0.34 | - | 0.68 / 0.61 / 0.67 / 0.71 / 0.70 / 0.67 |
| LLaMA-MoE-v2 top-2 | 0.21 / 0.17 / 0.25* / 0.23* / 0.20 / - | 0.45 / 0.41 / 0.49* / 0.46* / 0.43 / - | 0.65 / 0.61 / 0.67* / 0.65* / 0.65 / - |
| LLaMA-MoE-v2 residual | 0.23 / 0.21 / 0.29* / 0.30* / 0.29 / - | 0.49 / 0.47 / 0.55* / 0.55* / 0.55 / - | 0.67 / 0.63 / 0.68* / 0.70* / 0.70 / - |
| Llama-3-8B-Instruct | 0.34 / 0.24 / 0.30* / 0.38* / 0.36 / - | - | 0.68 / 0.64 / 0.67* / 0.71* / 0.70 / - |

| Kendall's W of the 7 signed rankings (7 models) | log K 1-200 | of which MoE | log K 1-20 | of which MoE |
|---|---|---|---|---|
| A_R (rescue) | 0.68 | 0.64 | 0.52 | 0.46 |
| A_F (faithfulness, capped) | 0.85 | 0.93 | 0.76 | 0.75 |
| A_N (completeness) | 0.15 | 0.52 | 0.16 | 0.73 |
| **G** | 0.53 | 0.73 | 0.25 | 0.70 |
| **H** | **0.67** | 0.82 | 0.76 | 0.75 |
| CMD of faithfulness | 0.78 | 0.93 | 0.76 | 0.75 |
| G_cc (MoE only) | 0.73 | | 0.70 | |
| H_3 (A3, routed-share grid) | 0.64 | 0.65 | | |

(* = |value| order; no signed re-run for that model.) With the three new models (10 models, |value| stand-ins marked *): A_R 0.71
(MoE 0.63), A_F 0.84 (0.88), A_N 0.12 (0.23), G 0.57 (0.73), **H 0.68 (0.75)**, CMD 0.82 (0.93); H on K <= 20 0.73. With IG over the
activations and RelP + activation interpolation added (9 rankings, the six models that have them): H 0.58 (MoE 0.74), G 0.41 (0.63),
faithfulness 0.84 (0.94), completeness 0.09 (0.39). G is positive in LLaMA-MoE-v2 (0.17-0.30) as in the dense models: its sets are
both sufficient and necessary on balance, unlike those of Qwen3 and the Mixtral family.

- **G is negative in the Mixtral family and near 0 in Qwen3** for every ranking: averaged over log K, their sets are on balance neither
  sufficient alone nor necessary (keep stays near 0 up to K = 20-50, while removal leaves half the margin). The random reference is
  worse still (G_cc 0.30-0.55 for the attribution rankings, 0.07-0.09 for Lu's order), so G_cc is positive everywhere. G separates the
  dense models and OLMoE (0.08-0.38) from the rest.
- **Where G and H are undefined.** Following the review ("H undefined, keep fails at all K"), keep fails at a budget when its 95 %
  bootstrap lower bound is not above the matched random set's (MoE) or above 0 (dense). On K = 1-200 this happens only for Lu's order
  (Mixtral-8x7B and 8x22B, nounpp and rc) and the signed gradient in Mixtral-8x7B nounpp. On K = 1-20 it happens in 13 of 36 (ranking,
  task) cells of Mixtral-8x22B (RelP and RelP + input interpolation in 2 of 4 tasks; exact, gradient, gradient 8-step, IG-cond and
  nominate-then-patch in 1; Lu in 4), 6 of 44 in Mixtral-8x7B and <= 2 elsewhere (`relp_moe_p10_combined_scores.md` section 4). So the
  small-K G / H of 8x22B should be printed as undefined, not as a number.
- **Agreement between the summaries** (Spearman of method orders, mean over the ten models): G vs H 0.90, H vs H_3 0.94, G vs H_3 0.85,
  H vs CMD 0.83. H on log K and A3's H_3 on the routed share are the same idea and order methods alike.
- **Mean-rank order**: G on log K 1-200: RelP + input interpolation > EAP-IG > gradient 8-step > exact; H: RelP + input interpolation >
  EAP-IG > gradient 8-step > IG-cond; H on K <= 20: EAP-IG > RelP + input interpolation > gradient 8-step > exact.

### 4.2 Is each ranking's set better than random? (Shi et al. 2410.13032, adapted)

`relp_moe_p10_tests_random.md`. Shi et al. test sufficiency ("the probability that C* is more faithful to M than C_r is at least q*")
and partial necessity ("knocking out C* damages the faithfulness ... more than knocking out a random reference circuit") with binomial
tests over random circuits. The stored runs hold three random sets per budget (matched to RelP's layer / position counts, MoE models
only), so we test over held-out inputs: per row, the ranking's K-set wins if its margin beats the mean of the three random sets
(higher under rescue and faithfulness, lower under completeness); one-sided binomial test against q* = 0.5, Holm-corrected over
4 tasks x 9 budgets per (model, ranking, test). Signed rankings.

| share of (ranking, task, K <= 20) cells better than random (Holm p < 0.05) | rescue | faithfulness | completeness |
|---|---|---|---|
| Qwen3-30B-A3B | 0.99 | 0.74 | 0.96 |
| OLMoE | 0.99 | 0.79 | 0.96 |
| Mixtral-8x7B | 0.99 | 0.25 | 0.80 |
| Mixtral-8x22B | 0.83 | 0.06 | 0.74 |
| LLaMA-MoE-v2 top-2 | 0.88 | 0.52 | 0.80 |
| LLaMA-MoE-v2 residual | 0.97 | 0.53 | 0.75 |

- First budget at which all four tasks pass the faithfulness test: Qwen3 K = 2 (EAP-IG), 5 (IG-cond), 10 (gradient 8-step), 20 (RelP +
  input interpolation), 50 (exact, RelP); OLMoE 2-10; Mixtral-8x22B 50 (EAP-IG, IG-cond, gradient 8-step, RelP + input interpolation),
  100 (RelP), never by K = 500 for exact and the gradient; Mixtral-8x7B never for most rankings.
- The matched random reference is stringent in the top-2 models: it picks among the experts eligible at the same (layer, position)
  slots, ~4 per slot in Mixtral (25 in Qwen3, 19 in OLMoE), so it often contains the method's own units; and keep depends mostly on the
  slots a set reaches (2.3), which the reference copies. In Mixtral the test therefore asks whether the choice of expert inside the
  slots matters beyond the slots.
- The sign test is conservative where gains are concentrated in a subset of rows (8x22B, RelP at K = 50: mean gain 0.03-0.16 of the
  margin, win rate 0.48-0.59).

### 4.3 Final recommendation (decision D3): tests, combined score, size axis

Based on ten SVA models, 49 non-SVA cells, both references and the neuron level.

**Tests.**
1. Run and report **three experiments**, not four: the swap (rescue; disruption is the same number whenever the pairs contain both
   directions - check it once, as a consistency test, then drop it), faithfulness (keep) and completeness (remove).
2. Report faithfulness with **both references**: the calibration mean (the RelP paper's test) and the twin (MIB's counterfactual
   faithfulness). They are not interchangeable: the twin is harder on SVA in every model and ranking (log-K area 0.02-0.48 vs 0.16-0.54),
   close on the non-SVA whole experts (+0.05) and easier where the units leave positions uncovered (+0.21 for role units). Both agree on
   the winner more often than any other test does (twin: IG-cond in 28 / 28 SVA and 49 / 49 non-SVA cells; W 0.75 across non-SVA cells).
3. **Units must cover every position the reference replaces.** Mean-reference faithfulness of role units is capped at -0.02-0.33 by the
   uncovered positions and its method order is noise (W 0.15). For position-restricted units use the twin reference, or restrict the mean
   replacement to the units' positions.
4. The mean baseline variant does not matter for method choice (patch-batch vs calibration mean: areas within 0.14, method orders
   Spearman 0.96 for whole experts). The zero baseline does (neuron level: faithfulness ~0 for every set) and should not be used for keep.

**Combined score.**
5. Always print the profile - the three capped areas A_R, A_F, A_N on log K with bootstrap intervals and matched-random rows; their
   method orders correlate at 0.06-0.64.
6. One number: **H on log K** (harmonic mean of the three capped areas; the review's candidate 2). It cannot be won on one test, it is the
   most consistent across models among the combined scores (W 0.67 over the seven signed models, 0.68 over ten, 0.75 over non-SVA
   whole-expert cells) and it orders methods like A3's H_3 on the routed share (Spearman 0.94). Print "undefined" where keep never
   beats random on the grid (8x22B, K <= 20).
7. Mean-test companion: **G** (the review's candidate 1; area between the capped keep and remove curves), with G_cc where a random
   reference exists - it says in one number whether the sets are both sufficient and necessary (negative for every ranking in Qwen3
   and the Mixtral family; positive in OLMoE, LLaMA-MoE-v2 and the dense models). Less consistent (W 0.53-0.57) because completeness is.
8. Faithfulness also as CMD (W 0.78-0.82; penalises overshoot to 1.3-1.4 in dense models).
9. Never average completeness away: least consistent across models (W 0.12-0.16 SVA, 0.57 non-SVA) but still clearly better than
   random (74-96 % of small-K MoE cells): informative, model-specific.

**Size axis.**
10. **log K** (1-200) for every score and method comparison: it is what a method outputs and what verification cost scales with, and
   method orders are the same as on the routed share (Spearman 0.93-0.99).
11. The **active-unit share** (units routed in the pair; dense: all) for every statement about circuit size across models: by it the
   Mixtral family's circuits are as large as dense ones, LLaMA-MoE-v2's 2-3x and Qwen3 / OLMoE's 5-8x smaller.
12. The share of **all** units only as a labelled third number with the factor E / k (16x Qwen3, 8x OLMoE, 4x Mixtral and LLaMA-MoE-v2):
   by it every fine-grained MoE looks 10-100x sparser than a dense model, which is a property of the denominator.

## 5. Cost against quality (A4)

![trade-off](../figures/relp_moe_p10_tradeoff.png)

Cost per discovery pair in forward-equivalent passes (FE), backward = 2 forward (assumption; `docs/lit/ig_methods.md` 1.6): one-point
RelP / gradient 4 (2 forward + 1 backward); input-path methods 27 (9 points x forward + backward); IG over the activations and RelP +
activation interpolation (one run gives both) 2 + 3N(L + 1)/2 with N = 10 (257 OLMoE ... 737 Qwen3); exact patching 2 + one forward per
routed unit at the patched positions (Qwen3 1,296, OLMoE 410, Mixtral-8x22B 372, Mixtral-8x7B 208, dense 90-101; 47-659 with the clean
prefix cached); RelP top 50 + 50 patches 54; Lu's order 2 + L + L k (66-434). Measured seconds on the layer-streamed engine are in
`relp_moe_p10_tradeoff.md` section 1 (there a backward costs ~10x a batched patch, so seconds and FE rank exact patching differently).

| signed; mean over the 3 MoE (Qwen3, Mixtral-8x7B, OLMoE) / 3 dense models; log K 1-200 | FE / pair | A_R MoE / dense | A_F MoE / dense | A_N MoE / dense | G MoE / dense | H MoE / dense |
|---|---|---|---|---|---|---|
| RelP | 4 | 0.70 / 0.77 | 0.40 / 0.43 | 0.64 / 0.74 | 0.04 / 0.17 | 0.54 / 0.60 |
| gradient | 4 | 0.66 / 0.76 | 0.33 / 0.40 | 0.63 / 0.74 | -0.04 / 0.14 | 0.46 / 0.58 |
| RelP + input interpolation | 27 | 0.75 / 0.81 | 0.45 / 0.50 | 0.64 / 0.76 | 0.09 / 0.26 | 0.58 / 0.66 |
| gradient 8-step (router frozen) | 27 | 0.80 / 0.97 | 0.43 / 0.49 | 0.61 / 0.77 | 0.04 / 0.26 | 0.56 / 0.68 |
| EAP-IG | 27 | 0.81 / 0.96 | 0.43 / 0.49 | 0.62 / 0.78 | 0.05 / 0.27 | 0.57 / 0.68 |
| IG-cond | 27 | 0.80 / 0.97 | 0.42 / 0.49 | 0.58 / 0.77 | 0.00 / 0.26 | 0.55 / 0.68 |
| IG over the activations | 257-737 | 0.80 / 0.93 | 0.42 / 0.47 | 0.61 / 0.78 | 0.03 / 0.25 | 0.55 / 0.66 |
| RelP + activation interpolation | 257-737 | 0.74 / 0.81 | 0.42 / 0.47 | 0.64 / 0.76 | 0.06 / 0.23 | 0.56 / 0.64 |
| RelP top 50 + 50 patches | 54 | 0.79 / 0.93 | 0.40 / 0.45 | 0.62 / 0.76 | 0.03 / 0.22 | 0.55 / 0.65 |
| exact | 208-1,296 / 90-101 | 0.79 / 0.93 | 0.37 / 0.47 | 0.61 / 0.78 | -0.02 / 0.26 | 0.51 / 0.67 |
| Lu's order | 98-434 / 66-74 | 0.53 / 0.81 | 0.11 / 0.35 | 0.36 / 0.73 | -0.54 / 0.08 | 0.19 / 0.54 |

(Mixtral-8x22B and the three new models have no run of IG over the activations and are left out of this table so that every row covers
the same models; their rows are in `relp_moe_p10_combined_scores.md`. On them the input-path methods are again at or near the top on H:
8x22B 0.38-0.40 vs exact 0.29 and RelP 0.32; LLaMA-MoE-v2 0.65-0.70 vs 0.65-0.67 / 0.61-0.63; Llama-3-8B-Instruct 0.67-0.71 vs 0.68 /
0.64.)

- **Same trend in MoE and dense on the swap test**: the IG-type input-path methods beat one-point methods by +0.10-0.11 (MoE) /
  +0.19-0.20 (dense, where one-point methods miss the layer-0 cut point; RelP + input interpolation gains only +0.05 / +0.04) and match or
  beat exhaustive patching at 1/3 (dense) to 1/50 (Qwen3) of its cost.
- **On the mean tests the gains are small** (+0.05 / +0.07 on A_F, MoE / dense) and one-point RelP is as good as any method on completeness in the MoE
  models. RelP beats the plain gradient at equal cost on every test in both families.
- **IG over the activations (10 steps, full coverage) buys nothing for its cost**: on the same six models it ties the input-path methods
  on every test (H 0.55 vs 0.55-0.58 MoE, 0.66 vs 0.66-0.68 dense) at 10-27x their forward equivalents; RelP + activation interpolation
  (the authors' "RelP + IG") ties RelP + input interpolation. Its two endpoints (A vs B) give nearly the same curves (Pearson 0.998 over
  752 labels, mean |difference| 0.008, largest 0.20 on faithfulness).

**Applicability** (full table with what each method needs: `relp_moe_p10_tradeoff.md` section 3):

| method | expert (position-free) | expert at a position | neuron | edge | run here? |
|---|---|---|---|---|---|
| exact activation patching | yes | yes | only as verification (~10^6 per pair) | path patching, one forward per edge | yes |
| attribution patching (gradient) | yes | yes | yes | yes (EAP) | yes |
| AtP* | yes | yes | yes | yes | no; for expert / neuron units it is AtP + GradDrop (its QK fix is for attention) |
| RelP | yes | yes | yes | yes (RelP edges) | yes |
| RelP + input interpolation | yes | yes | yes | yes | yes |
| IG over the inputs (EAP-IG, conductance) | yes | yes | yes | yes (EAP-IG) | yes (neurons: X6) |
| IG over the activations / RelP + activation interpolation | yes | yes | yes | yes | yes (10 steps; not Mixtral-8x22B) |
| edge-level EAP / EAP-IG | - | edges (expert, position) -> later unit | storage-bound | native | no |
| ACDC | in principle | in principle | infeasible | native, one forward per edge | no: 10^5-10^6 edges, input-dependent graph |
| attribution graphs / transcoders | no | no | replaced by features | feature edges | no: needs trained transcoders that also absorb the router |
| SAE feature circuits | no | no | replaced by features | feature edges | no: no SAEs for these models |

## 6. Non-SVA tasks, the full 2 x 2, neurons and the new models

### 6.1 Non-SVA tasks (X1: 49 cells)

`relp_moe_p10_tests_nonsva.md`, script `scripts/relp_moe_p10_metrics_nonsva.py`. Cells: Qwen3-30B (12 tasks: CounterFact, two-hop
capitals, ten step-4 tasks), Mixtral-8x7B (12), OLMoE (7), Qwen3-4B (10), Mistral-7B (8) = 31 MoE + 18 dense; validation + test rows.
Rankings: exact, RelP and IG-cond (signed) and the plain gradient and RelP + input interpolation (|value| orders; no signed run on these
tasks, so their low scores partly reflect the order, cf. 2.7). keep / remove: p10-x1's `addback_kr` with the calibration clean mean (our
SVA definition) and the authors' patch-batch mean; twin keep: `p10_kcf`; swap: the cell's add-back run.

**Two unit types.** Every non-SVA run stores role units (an expert, or the dense MLP, at one of two positions: the last token of the
changed word and the final token) and whole experts (an expert at every position) under the same ranking names and budgets. An earlier
version of the loader merged them, so whole-expert values overwrote role values at shared budgets; it now keeps one unit type per run
(`Cell(unit=...)`, 2026-11-29) and the two are reported separately. The SVA runs hold one unit type each and are unchanged (all SVA
tables re-generated identical).

| mean over the model's tasks; exact / RelP / IG-cond | whole experts: H | whole experts: G | whole: rescue at K = 20 | whole: faithfulness at K = 20 | role units, IG-cond: faithfulness area, mean / twin reference | full role set: faithfulness, mean / twin |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 0.19 / 0.18 / 0.24 | -0.50 / -0.53 / -0.47 | 0.51 / 0.45 / 0.75 | 0.11 / 0.11 / 0.17 | 0.10 / 0.26 | 0.33 / 0.89 |
| Mixtral-8x7B | 0.24 / 0.25 / 0.37 | -0.31 / -0.38 / -0.18 | 0.87 / 0.65 / 0.99 | 0.01 / 0.01 / 0.01 | 0.05 / 0.30 | 0.16 / 0.83 |
| OLMoE | 0.33 / 0.32 / 0.36 | -0.20 / -0.24 / -0.17 | 0.66 / 0.62 / 0.68 | 0.27 / 0.26 / 0.32 | 0.20 / 0.44 | 0.32 / 0.92 |
| Qwen3-4B | 0.68 / 0.58 / 0.71 | 0.39 / 0.12 / 0.43 | 1.00 / 0.97 / 1.00 | 0.51 / 0.49 / 0.68 | 0.09 / 0.56 | 0.07 / 0.95 |
| Mistral-7B | 0.65 / 0.56 / 0.71 | 0.26 / 0.08 / 0.37 | 1.00 / 1.00 / 1.00 | 0.60 / 0.54 / 1.01 | 0.05 / 0.48 | -0.02 / 0.90 |

- **Rescue = disruption** in every cell (largest |difference| 0.03 role units, 0.04 whole experts; mean 0.0004): every manifest holds
  both directions of each pair.
- **Whole experts (comparable with the SVA units).** IG-cond is the best of the five rankings in most cells on every test but
  completeness: rescue 26 / 31 MoE and 14 / 18 dense cells, faithfulness 25 / 31 and 14 / 18, twin faithfulness 31 / 31 and 18 / 18,
  H 25 / 31 and 16 / 18, G 23 / 31 and 17 / 18; completeness 14 / 31 in the MoE models (RelP 9, exact 6) and 14 / 18 in the dense
  ones. G is negative for every ranking in the three MoE models (-0.17 to -0.68): on these tasks MoE sets up to K = 200 are on balance
  neither sufficient nor necessary, while the dense models' signed sets are (0.08-0.43). H is lower than on SVA in the MoE models
  (0.18-0.37 vs 0.29-0.65) and similar in the dense ones (0.56-0.71). Mixtral-8x7B again keeps ~0.01 at K = 20 while the swap
  restores 0.65-0.99.
- **Agreement across cells** (Kendall's W of the five rankings over the 49 cells, whole experts): H 0.75 (MoE 0.67, dense 0.90), twin
  faithfulness 0.75, G 0.71, rescue 0.70, faithfulness 0.58, completeness 0.57 (MoE 0.46, dense 0.89). H is again the most consistent
  combined score.
- **Role units: the mean reference fails.** Keep holds everything outside the set at the mean, and for role units that includes every
  position outside the two roles. Keeping every role unit therefore gives only -0.02 to 0.33 of the margin (mean over each model's
  tasks), the faithfulness areas stay <= 0.20 for every ranking (model means), and their method order is noise (W 0.15 across cells; Spearman with
  the whole-expert order 0.39 dense, 0.73 MoE). The twin reference leaves the uncovered positions near A (they share every token but
  the changed word): the full role set keeps 0.83-0.95, and the twin faithfulness orders methods as consistently as for whole experts
  (W 0.75; Spearman with whole experts 0.93-0.98). Rescue, completeness and G order methods alike for the two unit types (Spearman
  0.83-0.98).
- **The authors' patch-batch mean** changes the faithfulness area by -0.07 to +0.13 (mean +0.01) and the completeness area by <= 0.08
  for whole experts (role units: up to 0.14 / 0.11); method orders between the two baselines: Spearman 0.96 (whole experts), 0.80 (role
  units, where faithfulness is near its floor).

### 6.2 The full 2 x 2: faithfulness with the twin as reference

`relp_moe_p10_tests.md` section 13 (SVA, per K), `relp_moe_p10_combined_scores.md` column A_Fcf (SVA areas),
`relp_moe_p10_tests_nonsva.md` sections A5 / B5. keep_cf = input A, every unit outside the set frozen at its value in the twin run,
the set live; normalised by the all-twin state E_cf.

| SVA, log-K area 1-200, mean of 4 tasks | faithfulness, mean reference (exact / RelP / IG-cond) | faithfulness, twin reference (same) |
|---|---|---|
| Qwen3-30B-A3B | 0.32 / 0.41 / 0.42 | 0.02 / 0.18 / 0.26 |
| Mixtral-8x7B | 0.27 / 0.28 / 0.31 | 0.11 / 0.14 / 0.21 |
| Mixtral-8x22B | 0.16 / 0.17 / 0.23 | 0.04 / 0.04 / 0.11 |
| OLMoE | 0.52 / 0.51 / 0.53 | 0.28 / 0.31 / 0.37 |
| Qwen3-4B | 0.53 / 0.47 / 0.54 | 0.42 / 0.41 / 0.48 |
| Mistral-7B | 0.44 / 0.40 / 0.45 | 0.31 / 0.34 / 0.38 |
| Llama-3.1-8B | 0.44 / 0.42 / 0.47 | 0.38 / 0.37 / 0.43 |

- **On SVA the twin reference is harder in every model and ranking.** At K = 20 Qwen3 keeps 0.004-0.10 with the twin vs 0.27-0.36 with
  the mean; by K = 50 the twin values approach 1 only in the dense models (0.74-1.18, where the mean values overshoot). Freezing the
  rest at the other sentence's values pushes the margin toward the other number (spoofing in Li & Janson's sense: the replaced units
  carry the other sentence's information), so the set has to override it; the mean is neutral. The low faithfulness of small sets is a
  property of freezing the rest, and the twin makes it worse.
- **On the non-SVA tasks it is not harder.** Whole experts: twin minus mean +0.05 (MoE +0.05, dense +0.05; Spearman 0.78), K = 20
  +0.11; role units +0.21 (Spearman -0.09), for the coverage reason of 6.1. So which reference is stricter depends on the task and on
  what the units cover; neither is a conservative default.
- **The winner does not depend on the reference here**: IG-cond has the highest twin faithfulness of the rankings that have it (exact,
  RelP, IG-cond, RelP top 50 + patches, Lu) in 28 of 28 SVA cells and 49 of 49 non-SVA cells (both unit types); among exact, RelP and
  IG-cond it also has the highest mean-reference faithfulness area in 7 of 7 SVA models and 40 of 49 non-SVA whole-expert cells (over
  all nine SVA rankings RelP + input interpolation leads the mean reference in 5 of 7 models; it has no signed twin run). The twin
  reference is the most consistent single test across non-SVA cells (W 0.75).
- remove_cf (the set at the twin's values; OLMoE only) mirrors rescue (value left = 1 - rescue within 0.01-0.03), as its definition
  implies; it is the disruption test with a different zero and adds nothing.

### 6.3 Neurons on the non-SVA tasks (X6)

Rescue area over log K 1-1,000 neurons at the two roles (`relp_moe_p10_tests_nonsva.md` section D; SVA neurons: section 3).

| rescue area | IG over the inputs (EAP-IG / IG-cond) | gradient (B, signed) | RelP (B, signed) | RelP + input interpolation | RelP protocol order (A, |value|) | matched random |
|---|---|---|---|---|---|---|
| binding (Qwen3-30B, Mixtral-8x7B, OLMoE, Qwen3-4B, Mistral-7B) | 0.39-0.54 | 0.25-0.52 | 0.07-0.12 | 0.07-0.13 | -0.35 to -0.71 | ~0 |
| CounterFact (Qwen3-30B, Mixtral-8x7B) | 0.06-0.11 | 0.07-0.10 | 0.09-0.11 | 0.08-0.11 | 0.01-0.05 | ~0 |

- On binding, IG over the inputs is the best neuron selector in every model; the signed one-point RelP and RelP + input interpolation
  fall far behind the plain gradient, and RelP's protocol |value| order is worse than random (its first neurons push the margin the
  wrong way). At the SVA neuron level RelP + input interpolation was best on faithfulness; on rescue the non-SVA result extends the SVA
  one (IG over the inputs best) by a wide margin.
- On binding IG over the inputs restores the whole difference with 100-1,000 neurons (Qwen3: 0.88-0.91 at 100, 1.02-1.04 at 1,000),
  signed RelP 0.10 / 0.25-0.26.
- On CounterFact every method's area is <= 0.11: 1,000 neurons at the two roles restore 0.20-0.32 (2,000: 0.26-0.40), against 0.38-0.60
  for 20 role-unit experts (whole experts 0.44-0.98). The fact contrast is spread over many neurons; the signed one-point RelP is
  marginally best and IG-cond worst there.

### 6.4 The new SVA models: LLaMA-MoE-v2 and its dense parent

LLaMA-MoE-v2 (`llamamoe2_top2`: 8 experts, top-2; `llamamoe2_res`: 7 routed experts, top-1, plus one always-on residual expert, E7) has
experts of 1,792 neurons carved out of Llama-3-8B-Instruct's 14,336-neuron MLP; Llama-3-8B-Instruct was added as the dense parent.
Rankings: exact, RelP, IG-cond signed; the gradient, gradient 8-step, RelP + input interpolation and EAP-IG as |value| stand-ins (*);
no IG over the activations, no twin keep.

| | faithfulness 50 % at K (routed share) | keep at K = 20 (exact / RelP / IG-cond) | I at K = 20 | slots per layer, units per slot at keep 0.5 | G | H |
|---|---|---|---|---|---|---|
| LLaMA-MoE-v2 top-2 | 17.0 (5.0 %) | 0.49 / 0.58 / 0.63 | 0.26-0.38 | 0.42-0.53, 1.1-1.25 | 0.04*-0.25 | 0.53*-0.67 |
| LLaMA-MoE-v2 residual | 16.5 (4.6 %) | 0.65 / 0.63 / 0.73 | 0.23-0.28 | 0.41-0.46, 1.1-1.3 | 0.04*-0.30 | 0.52*-0.70 |
| Llama-3-8B-Instruct (parent) | 17.5 (12.4 %) | 0.50 / 0.53 / 0.63 | 0.35-0.48 | 0.53-0.69, 1.0 | 0.14*-0.38 | 0.58*-0.71 |
| Mixtral-8x7B (for comparison) | 35.6 (11.0 %) | 0.13 / 0.05 / 0.09 | 0.52-0.69 | 0.72-1.02, 1.5-1.85 | -0.23 to -0.04 | 0.31-0.52 |
| Mistral-7B (Mixtral's parent) | 18.9 (12.7 %) | 0.54 / 0.31 / 0.61 | 0.31-0.54 | 0.60, 1.0 | 0.04-0.18 | 0.53-0.62 |

- **Top-2 routing alone does not make keep hard.** LLaMA-MoE-v2 needs the same number of units as its dense parent for faithfulness
  50 % and keeps 0.49-0.73 at K = 20, while Mixtral-8x7B needs twice its parent's and keeps 0.05-0.13. Its K = 20 sets touch as many
  (layer, position) slots as a dense model's (16.3-16.5 vs 17.6-20; Mixtral 11.9) and it reaches keep 0.5 with ~1.2 experts per slot
  (Mixtral 1.5-1.85). What separates Mixtral is how its effect is spread over its experts (upcycled full-width experts, two needed per
  slot), not the number of routed experts.
- **Early units**: no dominant early cut point (top-2: <= 0.35; residual: the always-on residual expert L0E7, 0.53-0.74, redundant under
  mean ablation); late writers at L31 (E6 / E7, swap 0.27-0.39) as in the other models. Rescue = disruption on the means (Pearson 0.995 /
  0.980; per unit up to 0.15 apart in the early experts).
- **Size**: by the active-unit share LLaMA-MoE-v2's circuits are 2-3x smaller than its parent's at the same count; by all units 9-10x
  smaller (E / k = 4).
- **Methods**: G and H are dense-like (G positive for every attribution ranking, H 0.61-0.70 for the signed ones; Mixtral 0.31-0.52).
  IG-cond is best on faithfulness (bootstrap share 0.99 in both) and rescue (0.47-0.53, i.e. tied); H_3: RelP + input interpolation*
  (top-2) and EAP-IG* (residual); completeness: exact (top-2), EAP-IG* (residual). Matched-random tests: faithfulness better than random
  in 52-53 % of the small-K cells (Mixtral 25 %, Qwen3 74 %).
- **Llama-3-8B-Instruct = Llama-3.1-8B** in every number (H 0.64-0.71 vs 0.61-0.71; EAP-IG best on H in both; layer-0 MLP an AND link
  in both): instruction tuning does not change the evaluation.

## 7. Caveats

- Four SVA tasks per model, 80 held-out rows per task; non-SVA 7-12 tasks per model, 5 models.
- The three new SVA models and every non-SVA cell have signed runs only for exact, RelP and IG-cond; their other rankings are |value|
  orders, which hurt dense faithfulness by 0.04-0.10 on SVA (2.7). No IG over the activations for Mixtral-8x22B and the new models; no
  twin keep for the new models; Mixtral-8x22B's neuron curves only for simple.
- Non-SVA neurons: rescue only, binding and CounterFact only.
- Single-unit faithfulness / completeness exist only for each ranking's top unit (budget-1 rows); the classes of section 2.1 for deeper
  units use their swap values only.
- Routed-share fractions use the routes of the same held-out rows from the exhaustive grid run; the eligible set derived from those
  routes matches the add-back runs' support to within 0.3 % (bf16 routing near-ties); random sets were redrawn with the same rule.
- Dense "random" equals RelP's own set (one MLP per slot) and is omitted.
- Seconds are from the layer-streamed engine and not comparable with a resident model; the FE accounting is the primary cost.

## Files

- Scripts: `scripts/relp_moe_p10_metrics_common.py` (definitions, loaders incl. `MergedCell` for runs of one cell, area grids), `_data.py` (curves, unit counts, single units),
  `_tests.py` (A1), `_sparsity.py` (A2), `_combined.py` (A3), `_scores.py` (G, H, Shi tests), `_tradeoff.py` (A4), `_nonsva.py` (X1 extension), `_plot.py`, `_all.py`.
- Tables: `results/tables/relp_moe_p10_tests.md`, `relp_moe_p10_sparsity.md`, `relp_moe_p10_combined.md`,
  `relp_moe_p10_combined_scores.md` (G, H, CMD, W, undefined cells), `relp_moe_p10_tests_random.md` (Shi tests), `relp_moe_p10_tradeoff.md`,
  `relp_moe_p10_tests_nonsva.md`.
- Figures: `results/figures/relp_moe_p10_tests_{curves,anatomy,interaction}.png`, `relp_moe_p10_sparsity_{expert,neuron,granularity}.png`,
  `relp_moe_p10_combined.png`, `relp_moe_p10_combined_scores.png`, `relp_moe_p10_tradeoff.png`.
- Data: `results/relp_p10/metrics/{curves,denoms,single_units,top_units,signed_check,areas,combined,scores,scores_shi,scores_keepfail,
  tradeoff,...}.parquet`; non-SVA: `nonsva_curves.parquet` (long curves with a `unit` column: role / all), `nonsva_scores.parquet`
  (areas, G, H, K = 20 values per unit, cell and ranking), `nonsva_neuron.parquet`.
- Logs: `logs/relp_moe_p10_metrics_all_final2.log` (last full run, 2026-11-29).
