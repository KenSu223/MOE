# Phase 10: granularity, attribution without counterfactuals, and routing-literature behaviours (agent p10-gran)

Items A8 (position-free experts, CPU), X9 (add-back with position-free experts, GPU tier 2), A10 (no counterfactual, CPU) and
X7 (behaviours from the routing literature without counterfactual pairs, GPU tier 2) of `docs/relp_moe_phase10_plan.md`
(notes N5, N18, N19). Conventions: methods are judged as selectors (effects measured by activation patching on held-out pairs);
signed rankings (helpful units first) are primary; IG variants are named in full every time.

Status (2026-11-29): all items done. GPU: X9 2.1 h, X7 part a (unpaired RelP on SVA, six models) 2.6 h, part b (code / English /
German without pairs) 1.5 h, part c (paired B2 language / B3 arithmetic) 3.4 h; 0 failed jobs. Nothing committed.

## Summary

1. **Position-free experts change nothing about which experts are selected within a task.** Summing an expert's signed scores over
   positions gives almost the same top list as the expert-position list (top-20 overlap 0.96 on SVA, 0.88-0.95 on the other tasks,
   mean over methods and models), because a top expert is strong at one position: the top 20 expert-positions contain 19.5
   distinct experts on average (at least 16), and summing over positions keeps 0.97 of the signed mass on SVA on average (at least
   0.79; little cancellation).
2. **Held-out add-back is about the same at both granularities where the changed word is one token** (SVA: means over the four tasks
   differ by <= 0.08 at K = 1 / 5 / 20 for the signed exact, RelP and IG rankings in all four models; single cells up to +0.33 and
   -0.52; IOI, WinoGrande and the other step-4 tasks -0.10 to +0.09) and **better with position-free experts where the information sits at
   several tokens**: Mixtral CounterFact (multi-token subjects) at K = 20, exact single patches 0.60 -> 0.95, IG over the inputs
   (conductance) 0.56 -> 0.98, RelP 0.51 -> 0.81, random 0.14 -> 0.40. Mixtral-8x22B's distributed layer-0 site is not rescued by
   position-free experts (exact 0.66 vs 0.68 at K = 20): its number signal is carried partly by which second expert is routed, not by a
   whole expert's output across positions.
3. **Position-free experts are more consistent across tasks, but only where an early unit sits at different positions in different
   tasks.** SVA-SVA top-20 Jaccard, position-free vs role units: Mixtral exact 0.46 vs 0.32 (cosine of the score vectors 0.98 vs
   0.35: L0E002 is the subject's expert in every SVA task, but at the final role in simple / within_rc and at the subject role in
   nounpp / rc), IG over the inputs 0.46-0.62 vs 0.22-0.33 in all four MoE models; RelP and exact patching in Qwen3 / OLMoE
   (late final-token experts) 0.48-0.59 vs 0.43-0.45. Across task families the top lists stay disjoint at both granularities
   (SVA vs other tasks: Jaccard 0.00-0.13).
4. **The Phase-7 `score_zero` / `score_mean` are not unpaired attributions.** Both are the same paired RelP list (endpoint A);
   "zero" / "mean" name the ablation baseline of the keep / remove tests. On the same list, zero ablation gives much lower
   faithfulness than mean ablation (keep at K = 20 expert-positions: Qwen3 -0.01 vs 0.27, OLMoE 0.04 vs 0.62, Qwen3-4B -0.02 vs 0.62)
   and leaves more of the margin after removal (completeness at K = 20: Mixtral 0.62 vs 0.34, Mixtral-8x22B 0.61 vs 0.32).
5. **Arora et al.'s unpaired variant (RelP with a zero attribution baseline on the clean sentence alone) finds first-token
   units.** Its top-1 is a position-0 / first-token unit in four of six models in every SVA task: in Qwen3 the three "super experts" of
   Su et al. (L1E068, L2E092, L3E082 at position 0, ranks 1, 2, 4-5), in OLMoE L2E030, in dense Qwen3-4B its layer-6 MLP, in
   Mixtral-8x22B L1E007 at the first scored token. These units carry nothing pair-specific (the paired score gives them 0). On the
   paired held-out tests the unpaired list is less complete in all six models (remove at K = 20: 0.16-0.47 vs 0.06-0.34) and rescues
   less at K = 5 where sink units are scored (Qwen3 0.15 vs 0.45, OLMoE 0.09 vs 0.60, 8x22B 0.24 vs 0.43), but more where one early
   unit at the changed word carries the difference (Mixtral-8x7B 0.86 vs 0.40, Qwen3-4B 0.99 vs 0.55): the zero baseline credits
   that unit's whole write, which the paired score underestimates.
6. **Routing-literature behaviours.** Paired (part c, 4.4): the output-language decision (French vs German translation) and the
   result of single-digit arithmetic are written by a few late experts at the final token (Qwen3 L43E066 alone carries 0.51 of the
   arithmetic difference; OLMoE L11E059 0.77 of the language difference), the changed word is read by middle-layer experts, layers
   0-2 carry <= 0.03; the SAE-labelled "arithmetic expert" Qwen3 L30E076 has no effect; IG over the inputs is the best or tied
   selector at K = 5 in 5 of 6 cells. Unpaired (part b, 4.2): the zero baseline selects the first-token super experts in every
   corpus (generic: their removal hurts code, English and German alike); a dataset-mean baseline selects German experts that match
   the paired test (OLMoE top 3 identical) and are specific (Qwen3 0.67 of the German margin vs 0.06 of the others at K = 20); routing
   frequency / specificity sets are weaker selectors in 8 of 9 cells and name Mixtral's super expert L1E003 "English-specific".

## 1. A8: position-free experts (CPU)

Script `scripts/relp_moe_p10_posfree_a8.py`; table `results/tables/relp_moe_p10_posfree_a8.md`; data
`results/relp_p10/posfree/a8_{within,cross,top}.parquet`.

**Definition.** Position-free expert (layer, expert): its score is the sum over positions of the signed discovery-mean expert-position
scores. Methods: exact single expert-position patches (position-free = sum of single-position effects, an additive approximation;
X9 measures the joint patch), RelP at endpoints A and B, plain gradient, IG over the inputs (path-integral form = conductance; EAP-IG
standard form on SVA), RelP + input interpolation, frozen-router path, IG over the activations (Marks et al.; SVA simple / nounpp in
Qwen3 / Mixtral, all four in OLMoE). Cells: SVA x {Qwen3-30B-A3B, Mixtral-8x7B, Mixtral-8x22B, OLMoE}; CounterFact and two-hop
(Qwen3, Mixtral; grid at every position from the first changed token); the ten step-4 tasks (Qwen3, Mixtral, OLMoE 7; grid at the
two role positions only). Dense models are left out: their "expert" is the layer's MLP, so a position-free unit is a whole layer.

**Within a task** (signed lists; mean over methods):

| | top-20 overlap, position-free vs expert-position | distinct experts among the top 20 expert-positions | signed mass kept by the sum over positions |
|---|---|---|---|
| SVA (4 models) | 0.96 (0.70-1.00) | 0.80-1.00 | 0.79-1.00 |
| CounterFact, two-hop | 0.88 (0.75-1.00) | 0.95-1.00 | (role units only) |
| step-4 tasks | 0.95 (0.75-1.00) | 0.95-1.00 | (role units only) |

- A top expert is strong at one position. Repeats (the same expert at two of the top-20 positions) occur only in OLMoE and Qwen3 SVA
  (distinct 0.80-0.85 at worst), and the sum over positions cancels little.
- Where the top position-free experts write (SVA nounpp + rc, share of their summed |score|; changed word / final token): exact
  patching Qwen3 0.09 / 0.88, Mixtral 0.63 / 0.34, Mixtral-8x22B 0.27 / 0.71, OLMoE 0.20 / 0.73; RelP 0.11-0.17 / 0.73-0.86; IG over
  the inputs (conductance) 0.59-0.91 / 0.08-0.33. The methods differ in where they look (Phase 9: interpolation recovers the early
  site), and summing over positions does not change that.
- The top-1 position-free expert is the expert of the top-1 expert-position unit in 135 of 141 cells (SVA: exact 16 / 16, RelP 15 / 16,
  IG over the inputs 15 / 16; other tasks: 29 / 31, 30 / 31, 30 / 31).
  IG's top-1 on SVA is an early expert at the changed word (Qwen3 L2E115 in 4 / 4 tasks, Mixtral L0E002 4 / 4, Mixtral-8x22B L0E007
  3 / 4, OLMoE L7E016 in simple / nounpp at expert-position level), exact patching's and RelP's a late final-token expert except in
  Mixtral (L0E002).

**Across tasks** (mean over task pairs; role = expert at the last changed token or at the final token; SVA in-between positions
dropped; a subject-final SVA task puts its subject unit on the final role):

| SVA-SVA, top-20 Jaccard (cosine of the score vectors) | position-free | role |
|---|---|---|
| Mixtral, exact | 0.46 (0.98) | 0.32 (0.35) |
| Mixtral, IG over the inputs | 0.46 (0.92) | 0.22 (0.35) |
| Mixtral-8x22B, IG over the inputs | 0.52 (0.81) | 0.22 (0.37) |
| Qwen3, IG over the inputs | 0.62 (0.86) | 0.27 (0.44) |
| OLMoE, IG over the inputs | 0.58 (0.92) | 0.33 (0.54) |
| Qwen3, RelP (B) / exact | 0.48 / 0.48 (0.79 / 0.70) | 0.45 / 0.45 (0.78 / 0.69) |
| OLMoE, RelP (B) / exact | 0.56 / 0.59 (0.87 / 0.87) | 0.43 / 0.44 (0.85 / 0.83) |

- Position-free units raise cross-task consistency where the ranking contains early units at the changed word, because the changed
  word sits at different positions in different tasks (and coincides with the final token in simple / within_rc). For rankings that
  are dominated by final-token experts (RelP, exact in Qwen3 / OLMoE) the two granularities agree.
- Across task families (SVA vs CounterFact / two-hop / step 4) the top-20 lists are disjoint at both granularities (Jaccard
  0.00-0.13); within the non-SVA families 0.05-0.20. The Phase-9 reading (late experts specialise by task family) is not an artefact
  of the unit.
- Top position-free experts per task: `relp_moe_p10_posfree_a8.md` section 3 (e.g. Qwen3 SVA L41E036 / L46E030, facts L44E069, antonym
  L41E090, property L41E087, the generalist L44E116; Mixtral L0E002 on SVA, binding and entity -> attribute, L0E007 on attribute ->
  entity and antonym).

## 2. X9: add-back with position-free experts (GPU tier 2)

Runner `scripts/relp_moe_p10_posfree_run.py` (new; imports the protocol's `evaluate` unchanged), chain
`scripts/relp_moe_p10_posfree_chain.sh` (16 jobs + an OLMoE smoke, 0 failures, 2.1 GPU-h: OLMoE 0.06, Qwen3 0.18, Mixtral 0.33,
Mixtral-8x22B 1.5), outputs `results/relp_p10/posfree/<model>/<task>/`; analysis `scripts/relp_moe_p10_posfree_x9.py` ->
`results/tables/relp_moe_p10_posfree_x9.md`, `results/figures/relp_moe_p10_posfree_x9.png`, `results/relp_p10/posfree/x9_curves.parquet`.

**Design.** A position-free unit is the whole expert, patched wherever it is routed (the protocol's `expert_all_positions` unit: every
non-special position; before the changed word the two sentences are identical, so the swap acts from the changed word to the final
token). Rankings = A8's position-free scores: |value| (RelP A = the Phase-7 list, RelP B, exact, IG over the inputs) and signed (exact,
RelP B, plain gradient, IG over the inputs in both forms, RelP + input interpolation, IG over the activations where run), Lu's order,
matched random. SVA: validation + test pairs (80 per task), denoise (rescue), noise (disruption), keep / remove with the calibration
mean (faithfulness / completeness), exactly as Phase 9's expert-position add-back on the same rows. **The non-SVA tasks needed no GPU
run:** Phase 9's add-back already evaluated position-free experts (`unit = all`) next to role units for every stage-3 and step-4 cell,
with the same rankings (denoise / noise only); X9 analyses them.

![X9](../figures/relp_moe_p10_posfree_x9.png)

Rescue at K = 1 / 5 / 20 (signed rankings; expert-position -> position-free):

| | exact single patches | IG over the inputs (conductance) | RelP | random |
|---|---|---|---|---|
| SVA Qwen3 | 0.21/0.45/0.79 -> 0.24/0.51/0.79 | 0.01/0.38/0.96 -> 0.01/0.40/0.97 | 0.21/0.45/0.79 -> 0.24/0.51/0.79 | 0.12 -> 0.05 (K 20) |
| SVA Mixtral | 0.96/0.97/0.98 -> 0.96/0.97/0.99 | 0.96/0.97/0.99 -> 0.96/0.99/0.99 | 0.13/0.40/0.94 -> 0.14/0.40/0.94 | 0.31 -> 0.38 |
| SVA Mixtral-8x22B | 0.15/0.39/0.66 -> 0.15/0.39/0.68 | 0.15/0.53/0.99 -> 0.15/0.53/0.99 | 0.11/0.33/0.64 -> 0.12/0.33/0.68 | 0.32 -> 0.26 |
| SVA OLMoE | 0.21/0.62/0.89 -> 0.25/0.64/0.91 | 0.14/0.55/0.94 -> 0.22/0.62/0.95 | 0.20/0.60/0.89 -> 0.25/0.63/0.91 | 0.15 -> 0.09 |
| CounterFact Qwen3 | 0.09/0.22/0.40 -> 0.09/0.22/0.44 | 0.07/0.19/0.38 -> 0.08/0.21/0.49 | 0.09/0.22/0.40 -> 0.09/0.23/0.44 | 0.05 -> 0.00 |
| CounterFact Mixtral | 0.05/0.18/0.60 -> 0.12/0.60/0.95 | 0.05/0.15/0.56 -> 0.09/0.61/0.98 | 0.05/0.20/0.51 -> 0.06/0.26/0.81 | 0.14 -> 0.40 |
| IOI, WinoGrande and the other step-4 tasks | differences -0.10 to +0.09 at K <= 20 | | | |

- **SVA and the single-token tasks: about the same** (means over the four SVA tasks within 0.08 at K = 1 / 5 / 20 for every ranking
  and model; single cells differ more in both directions: OLMoE nounpp K = 1, IG's top expert patched at every position restores 0.37
  vs 0.04 at its best position; Mixtral rc K = 10, RelP 0.42 vs 0.95; step-4 tasks -0.10 to +0.09; faithfulness and completeness
  likewise, e.g. Qwen3 keep at K = 20 0.28 -> 0.28 exact, 0.36 -> 0.41 IG; OLMoE 0.60 -> 0.67 exact). The method ranking is unchanged
  (IG over the inputs first on rescue in Qwen3 and Mixtral-8x22B; exact and IG tie in Mixtral through L0E002; all close in OLMoE).
- **Multi-token subjects: position-free experts help a lot in Mixtral.** CounterFact subjects span several tokens; a role unit covers only
  the last one, a position-free expert covers all of them. Mixtral's layer-0 subject experts (L0E001 / L0E002 / L0E003) then carry most
  of the difference (K = 5: exact 0.18 -> 0.60, IG 0.15 -> 0.61). Qwen3 gains less (+0.04-0.11 at K = 20): its CounterFact signal is in
  late final-token experts (L44E069, L42E115). Mixtral two-hop gains 0.03-0.07 at K = 20 (IG 0.93 -> 1.00).
- **Mixtral-8x22B's early site stays distributed** at the expert level even position-free (exact 0.66 -> 0.68, RelP 0.64 -> 0.68 at
  K = 20; only IG reaches 0.99 at both granularities): the subject's number is carried partly by which second expert is routed (Phase 9,
  3.3), which no whole-expert swap of a fixed list reproduces.
- **Random sets** gain with position-free units only where a few experts carry a multi-token site (Mixtral CounterFact 0.14 -> 0.40,
  WinoGrande 0.09 -> 0.19); elsewhere they lose (Qwen3 SVA 0.12 -> 0.05), because a layer-matched random whole expert is mostly not
  routed at the informative positions.
- Disruption (noise) equals rescue on every cell here, because each held-out pair is evaluated in both directions (A>B and B>A).

Reading for D4 (headline unit): expert-position units remain the right unit for the method comparison (it is what the methods score, and
both granularities give the same method ranking); position-free experts are the natural unit for statements about what an expert does
across tasks (A8) and for tasks whose information spans several tokens.

## 3. A10: no counterfactual (CPU, plus the GPU run of X7 part a)

Script `scripts/relp_moe_p10_nocf_a10.py`; table `results/tables/relp_moe_p10_nocf_a10.md`; data `results/relp_p10/nocf/a10_{eval,lists}.parquet`.

### 3.1 What was on disk

The brief assumed that the Phase-7 protocol ran RelP with zero and mean baselines. It did not: `score_zero` and `score_mean` hold the
same paired attribution (endpoint A, (q_A - q_B) . beta_A; `score_mean` re-uses `score_zero`'s scores via `--reuse-scores`); "zero" and
"mean" are the ablation baseline locked for the keep / remove tests (zero q, or the calibration mean E[q | routed]). `score_endpointB`
is the paired list at endpoint B. No unpaired attribution existed, so X7 part a ran it (3.3).

### 3.2 Same paired list, zero vs mean ablation (all six models x four SVA tasks)

| K = 20 expert-positions (mean of tasks) | keep, mean | keep, zero | remove, mean | remove, zero |
|---|---|---|---|---|
| Qwen3-30B-A3B | 0.27 | -0.01 | 0.27 | 0.40 |
| Mixtral-8x7B | 0.05 | 0.01 | 0.34 | 0.62 |
| Mixtral-8x22B (simple only) | -0.00 | 0.05 | 0.32 | 0.61 |
| OLMoE | 0.62 | 0.04 | 0.19 | 0.34 |
| Qwen3-4B (dense) | 0.62 | -0.02 | 0.06 | 0.10 |
| Mistral-7B (dense) | 0.29 | 0.00 | 0.17 | 0.30 |

- With every unit of the pool ablated the margin is ~0 under both baselines (F(empty) / F(A) between -0.01 and 0.05), so the difference
  is in what a kept set can do: **under zero ablation a small kept set restores almost nothing** (keep <= 0.05 at K = 20
  expert-positions and at K = 50 neurons in all six models; whole experts at K = 50: Mixtral 0.33, OLMoE 0.19), because the rest of the network is pushed off its input distribution; under mean
  ablation the same sets restore 0.27-0.62 in Qwen3, OLMoE and the dense models.
- **Removing the same top set hurts less under zero ablation** (completeness at K = 20 expert-positions 0.34-0.62 vs 0.19-0.34 in
  the MoE models; at the neuron level the two baselines agree within 0.04). Zero
  output is not "no information" for these experts; the calibration mean (over both numbers) removes the number signal more cleanly.
- The two lists of the paired protocol (endpoints A and B) are the same list: Pearson 1.00, top-20 expert-position overlap 0.96-1.00,
  top-1000 neurons 0.95-0.97 in all six models (each held-out pair is present in both directions).

### 3.3 The unpaired variant (X7 part a, GPU)

Chain `scripts/relp_moe_p10_nocf_chain.sh` (the protocol runner `relp_sva_moe_run.py score --mode unpaired`, unchanged; dense models
through `relp_dense_verify.py`), outputs `results/relp_p10/nocf/sva/<model>/<task>/`. Attribution q_A . beta_A on the clean sentence
alone (zero attribution baseline; the metric is still logit(target) - logit(foil) on that sentence, whereas the authors' public
no-pair branch uses the single correct-answer logit); evaluated on the same held-out pairs and tests as the paired list.

Complete for all six models (four SVA tasks each; Mixtral-8x22B: scores for four tasks, held-out tests on simple only, as its
paired tests). GPU: about 2.5 h in total (`scripts/relp_moe_p10_nocf_{chain,m22}.sh`, 0 failures).

**Lists** (unpaired vs paired endpoint A, mean of tasks):

| | Pearson, expert-positions | top-20 / top-50 overlap, expert-positions | top-100 / top-1000 overlap, neurons | unpaired top-20 expert-positions before the changed word / at it / at the final token | unpaired top-1 (all four tasks) |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 0.27 | 0.39 / 0.59 | 0.56 / 0.43 | 0.45 / 0.32 / 0.50 | L1E068 at position 0 |
| OLMoE | 0.37 | 0.45 / 0.55 | 0.54 / 0.43 | 0.41 / 0.40 / 0.45 | L2E030 at position 0 |
| Mixtral-8x22B | 0.27 | 0.56 / 0.61 | 0.65 / 0.50 | 0.15 / 0.60 / 0.68 | L1E007 at position 1 ("The") |
| Qwen3-4B (dense) | 0.32 | 0.62 / 0.76 | 0.47 / 0.34 | 0.30 / 0.44 / 0.59 | layer-6 MLP at position 0 |
| Mixtral-8x7B | 0.77 | 0.65 / 0.63 | 0.72 / 0.51 | 0.19 / 0.54 / 0.70 | = paired top-1 in 2 / 4 |
| Mistral-7B (dense) | 0.81 | 0.75 / 0.83 | 0.64 / 0.38 | 0.00 / 0.62 / 0.88 | = paired top-1 in 1 / 4 |

(position classes overlap where the changed word is the final token; Mixtral / Mistral position 0 is BOS, which the protocol does not
score)

- **Without a counterfactual the top units are first-token units.** Qwen3's unpaired top-1 in all four tasks is L1E068 at position 0,
  then L2E092 at position 0, with L3E082 at position 0 at rank 4-5: exactly the three "super experts" that Su et al. (arXiv
  2507.23279) find behind the first-token attention sink and massive activations in Qwen3-30B-A3B (`docs/lit/moe_specialisation.md`,
  `docs/lit/early_experts.md`). OLMoE's top three are position-0 units (L2E030, L1E018, L0E005); dense Qwen3-4B's top-1 is its layer-6
  MLP at position 0; Mixtral-8x22B's is L1E007 at the first scored token. These units are identical in the two sentences of every pair,
  so the paired score gives them exactly 0. Where the first content token is not a sink (Mixtral-8x7B, Mistral-7B; BOS unscored) the
  unpaired list is close to the paired one (Pearson 0.77-0.81).

**Held-out tests of the two lists** (validation + test pairs, calibration-mean baseline; paired / unpaired):

| | rescue, K = 5 expert-positions | rescue, K = 20 | faithfulness (keep), K = 20 | completeness (remove, ideal 0), K = 20 | rescue, K = 100 neurons |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 0.45 / 0.15 | 0.78 / 0.54 | 0.27 / 0.25 | 0.27 / 0.47 | 0.66 / 0.55 |
| OLMoE | 0.60 / 0.09 | 0.89 / 0.74 | 0.62 / 0.32 | 0.19 / 0.30 | 0.83 / 0.66 |
| Mixtral-8x22B (simple) | 0.43 / 0.24 | 0.80 / 0.89 | -0.00 / -0.01 | 0.32 / 0.40 | 0.54 / 0.46 |
| Qwen3-4B (dense) | 0.55 / 0.99 | 1.00 / 1.00 | 0.62 / 0.36 | 0.06 / 0.16 | 0.81 / 0.73 |
| Mixtral-8x7B | 0.40 / 0.86 | 0.94 / 0.98 | 0.05 / 0.11 | 0.34 / 0.42 | 0.63 / 0.65 |
| Mistral-7B (dense) | 0.52 / 0.62 | 0.96 / 0.99 | 0.29 / 0.46 | 0.17 / 0.23 | 0.92 / 0.89 |

- **Completeness is worse for the unpaired list in all six models** (removing its top 20 leaves 0.16-0.47 vs 0.06-0.34), and at the
  neuron level it rescues less in five of six.
- **Rescue at small K splits the models in two.** Where first-token units are scored (Qwen3, OLMoE, Mixtral-8x22B) the unpaired list
  spends its first slots on them and loses (K = 5: 0.09-0.24 vs 0.43-0.60). Where a single early unit at the changed word carries the
  difference (Mixtral L0E002, Qwen3-4B's layer-0 MLP, Mistral-7B's early MLPs), the zero baseline helps: q_A . beta_A credits the
  unit's whole write, whereas the paired score (q_A - q_B) . beta_A linearises a large write and underestimates it (Phase 8), so the
  unpaired list ranks it early (K = 5: 0.62-0.99 vs 0.40-0.55).
- Faithfulness moves both ways (worse in Qwen3-4B / OLMoE, better in Mistral-7B / Mixtral-8x7B).

**What a reader of the unpaired variant would find.** Single-prompt attribution answers "what does this prediction depend on",
and the answer is dominated by units every prediction depends on (first-token sink / massive-activation experts and MLPs) plus the
late writers of the answer; the paired score answers "what carries the difference" and removes the first group exactly. For a task
with a natural twin the paired score is the better selector on completeness in every model and on rescue wherever sink units are
scored; the unpaired variant is usable only with sink positions excluded (as Mistral-family BOS exclusion does by accident), and it
then credits large early writes that the paired linearisation misses. In Arora et al.'s unpaired setting the task contrast enters
only through the evaluation (mean ablation), not through the attribution.

## 4. X7: behaviours from the routing literature, without and with counterfactual pairs

### 4.1 Part b: design (written before the runs)

**Question (notes N18, N19; Sarah's storyline).** `docs/lit/moe_specialisation.md` (section 1.2) maps which behaviours have causal
evidence and which only routing statistics, and proposes five behaviours (B1 token type / morphology, B2 language, B3 arithmetic,
B4 word sense, B5 domain), each as a one-token counterfactual pair. X7 asks the complementary question of the brief: when there is
NO counterfactual twin, (a) which experts do attribution methods select with the baselines then available (zero, dataset mean),
(b) are they the experts that routing statistics single out, and (c) does removing them hurt the behaviour, specifically? Where
causal and observational accounts were compared in the literature they diverge (frequency-selected experts are weaker intervention
targets than gradient-selected ones in 24 of 25 conditions, Siddiky et al. 2026; "routing mass predicts neither causal importance
nor selectivity", Salomone et al. 2026; no routing statistic predicts single-expert ablation effects, Engmann et al. 2026).

**Behaviours (three).**
- **SVA agreement (the B1 anchor; part a, 3.3):** the same behaviour with and without its counterfactual twin, so paired and
  unpaired lists can be compared on one held-out test.
- **B5 domain, Python code vs English prose (part b):** routing claim: OLMoE has domain-specialised experts, Mixtral little domain
  specialisation (Muennighoff et al. 2025; Jiang et al. 2024), OpenMoE none; Qwen3-30B-A3B layer-30 code experts from SAE
  contributions (Zhuo et al. 2026).
- **B2 language, German vs English (part b):** routing claim: language-specific routing in early and late layers, shared in the
  middle (Bandarkar et al. 2026; Yan et al. 2026); causal evidence only from masking / steering tens of experts (Qwen3: early
  language-exclusive experts carry understanding, late ones output-language consistency, Chen et al. 2026). OLMoE is
  English-centred and serves as the literature's negative control.
B2 and B3 (arithmetic) were added later as paired tasks (part c, 4.3-4.4); B4 (word sense) needs constructed sense pairs and is
left open; B1's paired forms (noun number at scale) belong to p10-mech's L0E002 dossier (X3b).

**Data** (`scripts/relp_moe_p10_nocf_data.py`, `data/relp_p10/nocf/<model>/candidates.jsonl`): code = CPython 3.13 standard library
(400 files in a fixed shuffled order; tests and idlelib excluded); English / German = WMT14 newstest2014 (3,003 parallel sentences,
documents in order). Windows of 24 tokens cut at random non-overlapping offsets (1,000 candidates per corpus and model), target = the
next token, kept only if it contains a letter (no whitespace / punctuation targets). Mixtral windows get BOS in front (excluded from
scoring), as in its SVA manifests. Competence: a window is used when its target is the model's top-1 prediction; per corpus 100
discovery, 60 calibration, 60 test windows.

**Metric.** Centred logit of the target at the final position, F = logit(target) - mean_v logit(v) (the runner appends the mean
unembedding row to W_U and uses it as the foil; no contrast input).

**Attribution without a counterfactual** (`scripts/relp_moe_p10_nocf_run.py attr`; one forward + one reverse stream per chunk, the
Phase-8 `multi_backward` with rules relp / grad / grad_rw):
- zero baseline (Arora et al.'s unpaired variant): q_x . beta_x, computed as (q_x - q_0) . beta_x with the all-zero embedding input,
  whose q is exactly 0 at every layer (RMSNorm of 0 is 0; no biases);
- dataset-mean baseline: (q_x - q_r) . beta_x with r = a random other discovery window (all corpora); averaged over windows this is
  (q_x - E[q]) . beta_x, the attribution counterpart of mean ablation;
- path from the dataset-mean input embedding to the prompt (4 steps, trapezoid; special positions kept): IG over the inputs
  (path-integral form = conductance; rule grad_rw) and RelP + input interpolation (rule relp). A path from the ZERO embedding is
  not used: with RMSNorm the network is scale-invariant at the first layer, so every point of that path except the origin computes
  the same layer-0 output, and the whole change sits in an ill-conditioned step at alpha = 0.
Scores are summed over positions (position-free experts, A8) and averaged over a corpus' discovery windows.

**Routing statistics** (from the scan's top-k sets on the discovery windows): frequency = share of a corpus' tokens routed to (layer,
expert); specificity = log ratio of that frequency to the mean frequency on the other two corpora (smoothed by 1 % of the uniform
share).

**Causal test** (`eval`): for each corpus c and each ranking built for c (routing frequency, routing specificity, the six attribution
lists, two layer-matched random sets), the top-K position-free experts (K = 1, 5, 20, 50) are mean-ablated (E[q | routed] pooled over
positions and over the calibration windows of all corpora) on the test windows of all three corpora (remove), or everything else is
(keep). Read-outs: margin share lost on c (own) and on the other corpora (other); specificity = own - other.

**Predictions** (from the literature, written before the runs): (P1) routing distributions of code differ from prose more in OLMoE
and Qwen3 than in Mixtral; German routing differs from English most in early and late layers and least in the middle, weakly in
OLMoE. (P2) routing-frequency and routing-specificity sets are weaker causal selectors than attribution sets at equal K (own-corpus
margin lost). (P3) without a counterfactual the attribution lists pick experts that serve next-token prediction in general: their
specificity (own minus other corpora) is well below their own-corpus effect, and the zero-baseline lists contain more generic
units than the dataset-mean ones. (P4) for language, attribution-selected experts sit in early and late layers, not in the middle.

**Budget.** OLMoE / Qwen3 / Mixtral x four stages, about 1.5-2 GPU-h (scan 3,000 windows; attribution 300 windows x 7 rows; evaluation
~120 labels x 2 interventions x 180 test windows). Actual: part b 1.5 GPU-h, part a 2.6 GPU-h (X7 limit 8 GPU-h); part c 3.4 GPU-h
on its own budget (4 GPU-h).

### 4.2 Part b: results

Chain `scripts/relp_moe_p10_nocf_beh_chain.sh` (OLMoE, Qwen3-30B-A3B, Mixtral-8x7B; 12 jobs, 0 failures, 1.5 GPU-h; the OLMoE smoke
before it ran every stage, but its check failed only because 60 candidates left no English test windows). Analysis
`scripts/relp_moe_p10_nocf_beh_analyze.py` -> `results/tables/relp_moe_p10_nocf_beh.md`, `results/figures/relp_moe_p10_nocf_beh.png`.
Competence: 37-60 % of the 1,000 candidate windows per corpus have the target as top-1; 100 / 60 / 60 used per corpus.

![X7b](../figures/relp_moe_p10_nocf_beh.png)

**Routing statistics (P1).** Total-variation distance between a corpus' per-layer routing and the other two corpora's (first 3 /
middle / last 3 layers):

| | code | German | English |
|---|---|---|---|
| Qwen3-30B-A3B | 0.58 / 0.72 / 0.73 | 0.44 / 0.41 / 0.64 | 0.39 / 0.41 / 0.63 |
| OLMoE | 0.34 / 0.54 / 0.58 | 0.34 / 0.36 / 0.49 | 0.28 / 0.39 / 0.58 |
| Mixtral-8x7B | 0.07 / 0.10 / 0.13 | 0.05 / 0.06 / 0.07 | 0.05 / 0.07 / 0.08 |

- Code is routed apart from prose in Qwen3 and OLMoE and almost not in Mixtral, as the literature reports (OLMoE domain-specialised,
  Mixtral not; Muennighoff et al. 2025, Jiang et al. 2024). German differs most in the last layers; the middle is not a dip (Qwen3
  0.44 / 0.41 / 0.64). OLMoE's German routing differs as much as Qwen3's. P1 partly held.

**Which experts each method selects.**
- **Zero baseline (Arora et al.'s unpaired RelP).** In Qwen3 its top 3 in all three corpora are the super experts L1E068, L2E092 and
  L3E082 (summed over positions, the position-0 units of A10). OLMoE's top 2 are L1E018 and L2E030 in all three corpora. IG from the
  mean embedding picks the same early units.
- **Dataset-mean (resample) baseline.** It drops most of them and keeps late experts that agree with the paired results:
  - OLMoE German: top 3 L14E027, L11E059, L13E021 = exactly the top 3 of the paired output-language task (4.4: 0.77 / 0.51 / 0.28 of
    the paired difference).
  - Qwen3 German: L44E052, L40E113, L45E041; L45E041 is also the paired task's top unit (0.19).
  - Mixtral German: late L31E001, L31E003, L29E001, L28E000; its routing-specific L28E004 is in the paired top 5.
- Routing-frequency and routing-specificity lists share 0.30-0.75 of their top 20 with the attribution lists for German in Qwen3 and
  OLMoE, and 0.00-0.25 elsewhere (OLMoE code up to 0.50).

**Causal test: dataset-mean ablation of the top K experts chosen for one corpus (P2, P3).** Share of the centred-logit margin
lost, own corpus / other corpora, K = 20:

| | routing frequency | routing specificity | RelP, zero baseline | RelP, resample baseline | IG over the inputs (conductance), mean embedding | random |
|---|---|---|---|---|---|---|
| Qwen3 code | 0.09 / 0.02 | 0.04 / 0.00 | 0.24 / 0.12 | 0.13 / 0.13 | 0.24 / 0.11 | 0.01 |
| Qwen3 German | 0.51 / 0.01 | 0.14 / 0.00 | 0.60 / 0.25 | 0.67 / 0.06 | 0.61 / 0.15 | 0.00 |
| Qwen3 English | 0.04 / 0.04 | 0.00 / 0.00 | 0.30 / 0.11 | 0.21 / 0.13 | 0.05 / 0.14 | 0.00 |
| OLMoE code | 0.17 / 0.01 | 0.17 / 0.00 | 1.00 / 0.61 | 0.24 / 0.03 | 0.99 / 0.58 | 0.02 |
| OLMoE German | 0.65 / 0.07 | 0.56 / 0.04 | 0.80 / 0.54 | 0.69 / 0.09 | 0.63 / 0.06 | 0.05 |
| OLMoE English | 0.02 / 0.02 | -0.02 / -0.00 | 0.60 / 0.73 | 0.08 / 0.16 | 0.54 / 0.69 | 0.02 |
| Mixtral code | 0.16 / 0.06 | 0.12 / 0.09 | 0.50 / 0.61 | 0.41 / 0.42 | 0.56 / 0.50 | 0.35 |
| Mixtral German | 0.05 / 0.12 | 0.05 / 0.05 | 0.46 / 0.35 | 0.47 / 0.35 | 0.46 / 0.43 | 0.18 |
| Mixtral English | 0.09 / 0.04 | 0.44 / 0.17 | 0.38 / 0.40 | 0.44 / 0.44 | 0.45 / 0.49 | 0.18 |

- **P2 (routing statistics are weaker selectors) held in 8 of 9 cells.** The best attribution set removes more of the own-corpus
  margin than either routing set; Mixtral English is a tie (0.45 vs 0.44). Two routing sets are nonetheless strong:
  - German frequency sets in Qwen3 (0.51) and OLMoE (0.65) come close to the best attribution set and are highly specific (other
    corpora 0.01-0.07). These high-frequency German experts are the causal ones.
  - Mixtral's English routing-specificity set removes 0.44 at K = 20, and 0.42 with its top-1 alone, L1E003. That is the Mixtral
    "super expert" of the literature (Su et al.; Cui and Yao), whose ablation hurts every corpus (0.17 on the others).
- **P3 (attribution sets without a counterfactual are generic) held for the zero baseline.**
  - Its sets hurt the other corpora almost as much as the own corpus: Qwen3 0.11-0.25, OLMoE 0.54-0.73, Mixtral 0.35-0.61. OLMoE
    English is worse on the other corpora than on English. The reason is that these sets contain the first-token super experts
    every prediction uses.
  - The dataset-mean (resample) baseline gives specific sets where the behaviour has its own experts (German: Qwen3 0.67 vs 0.06,
    OLMoE 0.69 vs 0.09) but not in Mixtral.
  - In Mixtral nothing is specific: random 20-expert sets already remove 0.18-0.35 (top-2 of 8, each expert handles a quarter of
    the tokens), and every attribution set hurts all corpora about equally.
- **P4 (German experts early and late, not in the middle) held in Qwen3, partly in Mixtral, not in OLMoE.**
  - Qwen3: the German RelP and IG top 20 lie in layers 0-5 and 39-47, nothing in between.
  - Mixtral: layer 0 plus 16-31 for RelP, layers 0-5 plus 31 for IG.
  - OLMoE (16 layers): spread over all layers.
- **Code (B5):** no attribution set is specific in Qwen3 (own 0.24 vs other 0.11 at best) or Mixtral. OLMoE's zero-baseline and IG
  sets remove the whole code margin (1.00), but also 0.6 of the prose margins. Zhuo et al.'s SAE-labelled Python expert Qwen3 L30E113 is
  in the routing top 20 (frequency rank 16, specificity 17) but not in any attribution top 20 (ranks 22-67 or beyond 100), and the
  routing-frequency set that contains it removes only 0.09 of the code margin. The attribution lists' code units are Qwen3 L42E009,
  L45E066 and L47E008 (resample baseline) and the super experts (zero baseline).

**Reading.** Without counterfactual pairs, the baseline decides what the attribution finds:
- The zero baseline finds what every next-token prediction needs (the first-token super experts, then late writers).
- A dataset-mean baseline finds the behaviour's own experts where they exist. For German they agree with the paired causal test
  (OLMoE top 3 identical, Qwen3 L45E041 shared) and with the experts the language is routed to most often.
- Routing statistics alone select those experts only when frequency and causal role coincide (German in Qwen3 / OLMoE). They miss
  them for code and English, and they can name a generic sink expert as "English-specific" (Mixtral L1E003).

### 4.3 Part c: paired B2 and B3 (design, written before the runs)

Added by the coordinator (2026-11-24) so that two routing-literature behaviours also get a causal test with counterfactual pairs; B1
(token type / morphology) is covered by p10-mech's X3b noun-breadth study (302 singular / plural noun pairs in Mixtral,
`results/relp_p10/l0e002/nouns/`, section 2 of `results/sections/relp_moe_p10_mech.md`) and not duplicated here.

- **b2_lang (output language).** `The English word "sun" in Spanish is "sol". The English word "{w}" in {French | German} is "` ->
  the first token of the French / German translation (203 common English nouns with one-word translations, list in
  `scripts/relp_moe_p10_nocf_pairs.py`; the one-shot example is in a third language so it favours neither). Changed token = the
  language name; roles: S = the language name, F = the opening quote (two positions later).
- **b3_arith (operand).** Three shots `1+2=3 / 5-4=1 / 2+6=8`, then `{a}{+|-}{b}=` vs `{a}{+|-}{b'}=` -> the single-digit result
  (330 pairs: every single-digit addition / subtraction with a single-digit result, second operand swapped). Roles: S = the second
  operand, F = `=`. No spaces, so every tokenizer gives one token per digit.
- **Manifests** (`data/relp_p10/nocf/paired/<model>_<task>_v1`, step-4 format): boundary-safe single-token answers, equal lengths,
  exactly one changed position (all 533 candidate pairs pass in all three tokenizers); competence = margin >= 1 on both prompts (a
  GPU scan); groups shuffled with seed 12; discovery <= 100 pairs, held-out <= 80 pairs (calibration >= 15 pairs incl. 4 rows of
  one length for the verify gate, the rest halved into validation / test).
- **Runs** (`scripts/relp_moe_p10_nocf_pairs_chain.sh`, after the X7b chain): exactly the Phase-9 step-4 cell: verify, RelP / plain
  gradient / rule variants at both endpoints, IG over the inputs (8 steps, conductance form), the exhaustive single-expert grid at
  the two roles (discovery, denoise), held-out add-back (validation + test) with signed rankings, nominate-then-patch, Lu's order,
  matched random, role units and position-free experts. Models Qwen3-30B-A3B, Mixtral-8x7B, OLMoE. Estimated 2.5-3 GPU-h.
- **Predictions from the literature.** (C1, language) the output-language decision is written by late final-position experts, and the
  language name is read early at its own position; the middle layers matter least (language-specific routing early and late,
  shared middle: Bandarkar et al. 2026, Yan et al. 2026; Qwen3 late language-exclusive experts carry output-language consistency:
  Chen et al. 2026); OLMoE, English-centred, passes few pairs. (C2, arithmetic) the operand is read by early experts at its position
  and the result written by mid / late experts at `=`; if Zhuo et al.'s SAE-labelled Qwen3 L30E076 is an arithmetic expert it ranks
  high in the exact grid; more experts are needed for 80 % rescue than in the retrieval tasks (pruning breaks math first: Chen et al.
  2026, Lu et al. 2024). (C3) the method ranking of Phase 9 holds (IG over the inputs >= exact >= RelP where an early site exists).

### 4.4 Part c: results

Chain `scripts/relp_moe_p10_nocf_pairs_chain.sh` (6 cells, 0 failures, 3.4 GPU-h), table `results/tables/relp_moe_p10_nocf_pairs.md`
(`scripts/relp_moe_p10_nocf_pairs_analyze.py`), runs `results/relp_p10/nocf/paired/<model>/<task>/`.

**Competence.** 194-198 of 203 language pairs and 329-330 of 330 arithmetic pairs pass the margin rule in all three models, OLMoE
included (it is not a negative control for this format: choosing a French vs a German first token is easy for it). Splits:
100 discovery, 15 calibration, 32 validation, 33 test pairs per cell.

**Held-out rescue** (signed rankings, role units, K = 1 / 5 / 20; position-free experts within 0.06 for exact and IG, RelP up to
+0.12 (OLMoE b2 at K = 5), random sets differ more; full table in `relp_moe_p10_nocf_pairs.md`):

| | exact single patches | RelP | IG over the inputs (conductance) | Lu's order | random, K = 20 |
|---|---|---|---|---|---|
| b2_lang Qwen3 | 0.20 / 0.66 / 0.95 | 0.19 / 0.60 / 0.95 | 0.00 / 0.97 / 1.00 | 0.39 at K = 20 | 0.05 |
| b2_lang Mixtral | 0.12 / 0.54 / 1.00 | 0.15 / 0.48 / 0.91 | 0.05 / 1.00 / 1.00 | 0.76 | 0.72 |
| b2_lang OLMoE | 0.76 / 0.94 / 1.00 | 0.50 / 0.84 / 1.00 | 0.76 / 0.93 / 1.00 | 0.89 | 0.18 |
| b3_arith Qwen3 | 0.49 / 0.76 / 0.95 | 0.50 / 0.82 / 0.95 | 0.01 / 0.51 / 0.97 | 0.75 | 0.09 |
| b3_arith Mixtral | 0.10 / 0.58 / 0.93 | 0.11 / 0.61 / 0.90 | 0.01 / 0.96 / 1.00 | 0.79 | 0.73 |
| b3_arith OLMoE | 0.44 / 0.89 / 0.98 | 0.41 / 0.85 / 0.98 | 0.44 / 0.91 / 0.99 | 0.81 | 0.30 |

**Where the effect sits** (share of the summed positive single-expert effects):
- **At the final token, in the late layers.** Final token, last third of the layers: b2 Qwen3 0.69, Mixtral 0.63, OLMoE 0.94; b3 0.72,
  0.60, 0.77. At the changed token (language name / operand) the single-expert effects sit in the middle layers (b2 Mixtral 0.12, b3
  OLMoE 0.17, Qwen3 0.07-0.09); layers 0-2 carry at most 0.03 at either role.
- **Single late experts carry much of the decision.** Language: Qwen3 L45E041 (0.19 of the paired difference) and L46E066 (0.17) at
  the quote, plus L39E032 at the language name (0.12); Mixtral L26E005, L31E002 (0.14 each), L19E006 (0.11; the Direction-3 "sink
  expert" of L19); OLMoE L11E059 alone 0.77, L14E027 0.51. Arithmetic: Qwen3 **L43E066 alone 0.51** of the difference (0.49 held-out
  at K = 1); Mixtral spread (L28E006 0.10, L31E007 0.09, L20E006 0.08, and L16E003 at the operand 0.06); OLMoE L11E043 0.51,
  L13E055 0.43, L10E062 0.38, and L9E007 at the operand 0.28.
- **The literature's SAE-labelled arithmetic expert has no causal role here**: Qwen3 L30E076 (Zhuo et al. 2026) has exact effect 0.00
  at both roles (rank 298 and 1,276 of 1,932 units).
- IG's top-5 again starts with changed-token experts whose single effects are ~0 (Qwen3 b2: L0E110, L4E070, L5E055 at the language
  name, 0.01 each), yet its sets rescue the most or tie at K = 5 in five of six cells (0.91-1.00): the joint early-site effect of Phase 9.
  The exception is Qwen3 arithmetic, where one late expert carries half the difference and IG's early units delay it (K = 5: 0.51
  vs 0.76-0.82); by K = 20 all three methods reach 0.95-0.97.

**Predictions (4.3).**
- C1 (language) partly held. The output language is written late at the final position, as the language-specific late-layer
  claims suggest. But the language name is not read early at its own position (middle layers instead), and OLMoE passes almost
  every pair. The early language specificity reported by routing papers concerns the INPUT language, which this swap does not change.
- C2 (arithmetic) partly held. The result is written by late experts at `=`, and the operand is read by middle-layer experts at its
  position. L30E076 plays no role. Fewer experts are needed than predicted: one expert restores half the difference in Qwen3 and in
  OLMoE, and the curves reach 80 % with 5-20 units, faster than the retrieval tasks of Phase 9 (Qwen3 mean 0.48 at K = 20).
  The pruning claim "math needs many experts" does not apply to single-digit arithmetic.
- C3 (method ranking) held in 5 of 6 cells. IG over the inputs is first or tied at K = 5 everywhere except Qwen3 arithmetic; Lu's
  order is the weakest effect-based ranking in Qwen3 (b2 0.39 at K = 20). Random sets are high in Mixtral (0.72-0.73 at K = 20 of
  512 role units).

## 5. Files

- Scripts: `scripts/relp_moe_p10_posfree_{a8,run,x9}.py`, `scripts/relp_moe_p10_posfree_chain.sh`,
  `scripts/relp_moe_p10_nocf_{a10,data,run,beh_analyze,beh_check,pairs,pairs_analyze}.py`,
  `scripts/relp_moe_p10_nocf_{chain,m22,beh_smoke,beh_launch,beh_chain,pairs_chain}.sh`.
- Results: `results/relp_p10/posfree/` (A8 tables, X9 runs and curves), `results/relp_p10/nocf/` (A10 tables, `sva/` unpaired runs,
  `beh/` behaviour runs); tables `results/tables/relp_moe_p10_{posfree_a8,posfree_x9,nocf_a10,nocf_beh,nocf_pairs}.md`; figures
  `results/figures/relp_moe_p10_{posfree_x9,nocf_beh}.png`.
- Data: `data/relp_p10/nocf/` (WMT14 newstest2014 de-en parquet under `raw/`, candidate windows per model; `paired/`: B2 / B3
  candidates and step-4 manifests). Results of part c: `results/relp_p10/nocf/paired/<model>/{scan.parquet,<task>/}`.
