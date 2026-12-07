# Phase 10 X1: faithfulness and completeness on the 12 non-SVA tasks

Agent p10-x1, 2026-11-23/24 (docs/relp_moe_phase10_plan.md section 7, item X1; context rows N1 / N4). Before X1 the mean-baseline
tests (faithfulness = keep, completeness = remove, the RelP paper's two tests) existed only for SVA; the other tasks had rescue /
disruption (swap with the twin sentence) only. X1 adds keep / remove on the same held-out rows, for every ranking and every budget
the rescue / disruption add-back already uses, so that all four tests exist on all tasks. The full analysis (anatomy of the tests,
sparsity axis, combined score) is agent p10-metrics' job; this section gives the definition, coverage, checks and the main
tables. **Status: complete** (X1 49 / 49 cells 2026-11-25 13:51Z; keep_cf 77 / 77 cells 16:32Z; final text 2026-11-29).

## 1. Definition

Mirror of the SVA add-back (`scripts/relp_sva_moe_run.evaluate`, baseline `mean_q_routed`, used by `scripts/relp_moe_p9_run.py
addback`), applied to the stage-3 / step-4 add-back of `scripts/relp_moe_p8_run3.py` (same rankings, labels and held-out rows):

- Every intervened row runs the clean sentence A. Only MoE (or dense MLP) outputs are touched; attention, embeddings and norms stay
  natural. A unit = one expert at one position (the role unit) or one expert at every position (the whole-expert unit).
- Ablating a unit sets its q (the down_proj input including the routing weight) to the mean q of that expert at that position
  class, applied only where the expert is routed in the live run (the "routed" restriction of `mean_q_routed`; unrouted experts stay
  absent). Special tokens (Mixtral / Mistral BOS) are never ablated, as in SVA.
- empty = every unit at every non-special position of every layer at the mean; keep = every unit except the selected ones at the
  mean; remove = only the selected units at the mean.
- Normalised value = (m - m_empty) / (m_A - m_empty), ratio of means over rows (as `relp_sva.summarize`): keep = faithfulness
  (1 = the selected units alone carry the clean margin), remove = completeness reported as the remaining share (0 = nothing left
  without them). Rows store the raw margins (margin_A, margin_B, margin_empty, margin after the intervention) and the number of
  (layer, position) top-k sets that differ from the clean run, so any other normalisation can be computed later.
- **Mean per position class instead of per absolute position.** SVA has one template per task, so its mean is per (layer, position,
  expert). Here prompts vary in length and the units sit at each row's own role positions, so the mean is per (layer, class, expert,
  neuron) with four classes: 0 = subject role (last changed token), 1 = final token, 2 = first non-special position, 3 = every other
  non-special position (pooled). The SVA definition ablates every position, not only the units' positions, hence the pooled class.
  Class 2 is an addition to the brief: in the models without BOS (Qwen3-30B-A3B, OLMoE, Qwen3-4B) the first token is the attention
  sink, and pooling its expert writes into the other positions would inject sink-sized values elsewhere; a role class wins over it.
- **Two baselines.** `cal_clean` (ours) = mean over the calibration split's clean inputs A (16-40 rows per task; = the SVA
  definition). `patch_batch` (the authors' variant, Arora et al. 2026, TransluceAI/circuits `evals/base.py`: mean over the patch
  run of the evaluated batch) = mean over the patch inputs B of the evaluated rows (validation + test together), by the same classes
  and with the same routed restriction. `patch_batch` is run for the signed rankings (exact, RelP endpoint B, IG over the inputs),
  the matched random sets and the all-units label; `cal_clean` for every label (budget reason, section 3). The OLMoE smoke cell
  has both baselines for every label.
- Identical selections (e.g. a nominate-then-patch ranking at a budget >= its N and the ranking it re-orders) are evaluated once and
  copied to every label (`mask_id` column).

## 2. Coverage

49 cells = every non-SVA cell that has a rescue / disruption add-back: Qwen3-30B-A3B and Mixtral-8x7B 12 tasks each (CounterFact,
two-hop, IOI, binding, antonym, property, induction, WinoGrande e3_e2a / e3_a2e / e1_e2a / e1_a2e / e3p3_a2e), OLMoE 7 (no
e3_a2e / e1_a2e / e3p3_a2e: too few competent pairs, `data/relp_p9/skips.json`), Qwen3-4B 10, Mistral-7B 8 (no e1_* cells:
behaviour-only in Phase 6). No CounterFact / two-hop cells exist for OLMoE and the dense models. Units, rankings, budgets and rows
are those of the existing add-back (`results/relp_p8/<model>/<task>/p9_addback/`, `results/relp_p9/<model>/<task>/addback/`):
role units at K = 1 ... 200 and whole experts at K = 1 ... 100 for exact / RelP (endpoints A and B) / gradient / IG over the inputs /
RelP 8-step path / Lu's order / nominate-then-patch / signed rankings, 3 random seeds, and the all-units label.

**Done: 49 / 49 X1 cells and 77 / 77 keep_cf cells** (28 SVA = 7 models x 4 tasks, every Phase-9 add-back label; 49 non-SVA
with the signed rankings, random sets and the all-units label). Three Mistral-7B WinoGrande cells (e3_e2a, e3_a2e, e3p3_a2e)
failed at the first try and passed on the automatic retry at half the per-pass memory. GPU time: X1 9.7 h, keep_cf 3.6 h
(SVA 1.3 h, of which Mixtral-8x22B 0.9 h; non-SVA 2.3 h).

## 3. Checks and cost

- Tests `tests/test_relp_moe_p10_eval.py` on tiny random checkpoints of all five families (Qwen3-MoE, Mixtral, OLMoE, dense Qwen3,
  Mistral): with the roles at fixed positions keep / remove / empty equal the SVA protocol's `evaluate()` (baseline `mean_q_routed`,
  per-position mean implied by the class table); rows whose roles sit at different positions equal single-row runs; class means
  equal a brute-force per-position sum; identities keep(everything) = m_A, remove(nothing) = m_A, keep(nothing) = remove(everything)
  = m_empty; the fast mean lookup (below) equals the engine's per-pair mean path.
- Existing behaviour unchanged: the noise / denoise add-back of olmoe/l_ind re-run with the modified runner gives the same 29,568
  rows bit for bit and the same rankings.
- Incident (2026-11-24): the X1 chain was paused with SIGSTOP at 05:21Z (to let the Mixtral-8x22B job take the GPU lock) and was
  not resumed before a usage limit; it sat stopped until 20:13Z (cells done before: olmoe l_ioi / l_bind / l_ant, the last one
  logged late). Killed and relaunched detached; complete cells are skipped. No GPU work was lost or repeated.
- Speed: the engine's `mean` override recomputes W_down q_mean for every replaced (token, slot) pair; under keep that is nearly
  every pair of every layer (OLMoE smoke: 223 s vs 92 s for noise / denoise). The runner uses a lookup instead (`apply_mean_fast`:
  the replacement contribution depends only on (layer, class, expert), computed once per layer), installed on a shallow copy of the
  engine; equality with the engine path is tested (fp32 exact to 1e-4; bf16 to GEMM-shape noise). Measured cost with the
  lookup and the chosen baseline scope: OLMoE cells 0.78-0.85 of the noise / denoise add-back's time.

## 4. Results

### 4.1 Main table (signed rankings)

Normalised values, mean over the model's tasks (n) and the three signed rankings (exact, RelP endpoint B, IG over the inputs;
helpful units first, Phase 9 section 10). keep = faithfulness, remove = completeness as the remaining share (lower = more
complete), both with our baseline (cal_clean); keep_cf = keep with the twin sentence as the frozen reference (section 5); rescue
= the existing swap test on the same labels and rows. K counts units: role units in the non-SVA tasks (an expert at the last
changed or the final token; a dense model has only L x 2 such units, so K = 20 is 28-31 % of all its units), expert-positions
over all positions in SVA. Source: `results/relp_p10/x1/tests_2x2.parquet`; per-ranking tables in 4.3.

| tasks | model | n | K = 5: keep / keep_cf / remove | K = 20: keep / keep_cf / remove | K = 50: keep / keep_cf / remove | rescue K = 5 / 20 / 50 |
|---|---|---|---|---|---|---|
| non-SVA (role units) | Qwen3-30B-A3B | 12 | 0.02 / 0.05 / 0.81 | 0.07 / 0.14 / 0.65 | 0.15 / 0.24 / 0.53 | 0.30 / 0.55 / 0.68 |
| non-SVA (role units) | Mixtral-8x7B | 12 | 0.00 / 0.01 / 0.78 | 0.00 / 0.06 / 0.41 | 0.01 / 0.29 / 0.18 | 0.54 / 0.79 / 0.95 |
| non-SVA (role units) | OLMoE | 7 | 0.08 / 0.13 / 0.69 | 0.20 / 0.37 / 0.42 | 0.32 / 0.64 / 0.28 | 0.36 / 0.63 / 0.77 |
| non-SVA (role units) | Qwen3-4B (dense) | 10 | 0.00 / 0.10 / 0.29 | 0.14 / 0.65 / 0.08 | 0.19 / 1.42 / 0.04 | 0.86 / 0.98 / 0.99 |
| non-SVA (role units) | Mistral-7B (dense) | 8 | 0.00 / 0.05 / 0.47 | 0.04 / 0.54 / 0.06 | 0.04 / 1.34 / 0.02 | 0.77 / 0.99 / 1.00 |
| SVA (expert-positions) | Qwen3-30B-A3B | 4 | 0.13 / 0.01 / 0.62 | 0.30 / 0.04 / 0.33 | 0.67 / 0.21 / 0.17 | 0.43 / 0.84 / 0.95 |
| SVA (expert-positions) | Mixtral-8x7B | 4 | 0.01 / 0.00 / 0.65 | 0.09 / 0.01 / 0.31 | 0.56 / 0.11 / 0.10 | 0.78 / 0.97 / 0.99 |
| SVA (expert-positions) | Mixtral-8x22B | 4 | 0.00 / 0.00 / 0.76 | 0.02 / 0.00 / 0.47 | 0.20 / 0.01 / 0.21 | 0.42 / 0.76 / 0.94 |
| SVA (expert-positions) | OLMoE | 4 | 0.17 / 0.02 / 0.48 | 0.64 / 0.13 / 0.20 | 0.99 / 0.67 / 0.06 | 0.59 / 0.90 / 0.97 |
| SVA (expert-positions) | Qwen3-4B (dense) | 4 | 0.06 / 0.02 / 0.32 | 0.87 / 0.50 / 0.03 | 1.25 / 1.16 / -0.01 | 0.88 / 1.00 / 1.00 |
| SVA (expert-positions) | Mistral-7B (dense) | 4 | 0.02 / 0.01 / 0.59 | 0.49 / 0.08 / 0.13 | 1.07 / 0.88 / 0.01 | 0.74 / 0.98 / 1.00 |
| SVA (expert-positions) | Llama-3.1-8B (dense) | 4 | 0.02 / 0.02 / 0.25 | 0.51 / 0.23 / 0.02 | 1.11 / 1.00 / 0.00 | 0.87 / 1.00 / 1.00 |

### 4.2 Readings

- **Faithfulness is far below rescue for the same sets.** Non-SVA, K = 20: keep 0.00-0.20 in the MoE models (Mixtral-8x7B 0.004,
  Qwen3 0.07, OLMoE 0.20) while rescue is 0.55-0.79; the dense models keep 0.04-0.14 against rescue 0.98-0.99. Completeness at
  K = 20 leaves 0.41-0.65 of the margin in the MoE models and 0.06-0.08 in the dense ones (their K = 20 is a quarter of all units;
  the sparsity axis in % is p10-metrics' item A2). Random sets in the MoE models: keep 0.00-0.02, remove 0.90-1.19 (in the dense
  models the layer-matched random set is the RelP set itself, Phase 9 section 10, so it is no control there).
- **Rankings.** The signed rankings are clearly more complete than their |value| versions (K = 20 remove, e.g. Qwen3 0.62-0.67 vs
  0.87-1.00, Mixtral-8x7B 0.21-0.57 vs 0.30-1.04; negative writers first hurt) and tie or win on keep. On keep at K = 20 exact,
  RelP and IG over the inputs are within 0.04 of each other in four models (IG ahead in Qwen3 and OLMoE), Mistral-7B being the
  exception (exact 0.09, RelP 0.00); on remove IG is clearly best in Mixtral-8x7B (0.21 vs exact 0.46, RelP 0.57). Lu's order
  stays near zero on keep (0.00-0.03) (tables in 4.3).
- **The baseline hardly matters.** The authors' baseline (patch_batch: mean over the evaluated rows' B inputs) differs from ours
  by +0.00 to +0.02 on average (mean |difference| 0.01-0.03 per model and test, largest single label 0.38, Mixtral-8x7B remove).
- **The twin reference does not lower faithfulness everywhere.** In SVA keep_cf < keep in all 7 models at K = 20 (27 of 28 task
  cells); in the non-SVA tasks keep_cf > keep in all 5 models (37 of 49 cells), up to 1.34-1.42 at K = 50 in the dense models.
  The difference is what "everything else" covers. keep_cf freezes the rest at B's values, and before the first changed token B's
  values are A's own, so the shared prefix stays intact; keep sets that prefix to the mean too. The non-SVA prompts have 73 % of
  their positions before the change (SVA 42 %), and across all 77 cells the share of shared prefix predicts keep_cf - keep
  (Spearman 0.60); the non-SVA tasks with a short prefix (CounterFact 8 %, property 42 %, antonym 63 %) have keep_cf < keep like SVA
  (two-hop, with a 77 % prefix but keep_cf < keep, is the one task off the pattern). Where the prompt after the change dominates, B's frozen values push toward the foil and
  keep_cf is the harshest test.
- **What is constant: the frozen rest.** Rescue (twin reference, the rest recomputed on B) beats keep_cf (twin reference, the rest
  frozen at B) in 28 / 28 SVA cells and 44 / 49 non-SVA cells at K = 20; the five exceptions are IOI, binding and induction cells
  (Qwen3 / OLMoE IOI, OLMoE / Mistral-7B binding, Qwen3-4B induction), tasks with long shared prefixes, where keep_cf ties or
  overshoots rescue.
  So the low faithfulness of small sets comes from freezing every unit outside the set (no relay or transformation of the set's
  write by the rest of the MoE), not from the mean as a reference.

### 4.3 Per-ranking tables (auto-generated)

K = number of units. The block below is regenerated by `scripts/relp_moe_p10_x1_table.py`.

<!-- X1 TABLES START (scripts/relp_moe_p10_x1_table.py) -->
Generated 2026-11-29 19:03Z from 49 complete cells: mixtral/counterfact, mixtral/twohop, qwen3/counterfact, qwen3/twohop, mistral7b/e3_a2e, mistral7b/e3_e2a, mistral7b/e3p3_a2e, mistral7b/l_ant, mistral7b/l_bind, mistral7b/l_ind, mistral7b/l_ioi, mistral7b/l_prop, mixtral/e1_a2e, mixtral/e1_e2a, mixtral/e3_a2e, mixtral/e3_e2a, mixtral/e3p3_a2e, mixtral/l_ant, mixtral/l_bind, mixtral/l_ind, mixtral/l_ioi, mixtral/l_prop, olmoe/e1_e2a, olmoe/e3_e2a, olmoe/l_ant, olmoe/l_bind, olmoe/l_ind, olmoe/l_ioi, olmoe/l_prop, qwen3/e1_a2e, qwen3/e1_e2a, qwen3/e3_a2e, qwen3/e3_e2a, qwen3/e3p3_a2e, qwen3/l_ant, qwen3/l_bind, qwen3/l_ind, qwen3/l_ioi, qwen3/l_prop, qwen3_4b/e1_a2e, qwen3_4b/e1_e2a, qwen3_4b/e3_a2e, qwen3_4b/e3_e2a, qwen3_4b/e3p3_a2e, qwen3_4b/l_ant, qwen3_4b/l_bind, qwen3_4b/l_ind, qwen3_4b/l_ioi, qwen3_4b/l_prop.

**expert at a role position (primary unit), baseline cal_clean** (cells: faithfulness / completeness = keep / remove, normalised, mean over the model's tasks; tasks per model {'qwen3': 12, 'mixtral': 12, 'olmoe': 7, 'qwen3_4b': 10, 'mistral7b': 8})

| ranking | Qwen3-30B-A3B K=5 | Qwen3-30B-A3B K=20 | Qwen3-30B-A3B K=50 | Mixtral-8x7B K=5 | Mixtral-8x7B K=20 | Mixtral-8x7B K=50 | OLMoE K=5 | OLMoE K=20 | OLMoE K=50 | Qwen3-4B (dense) K=5 | Qwen3-4B (dense) K=20 | Qwen3-4B (dense) K=50 | Mistral-7B (dense) K=5 | Mistral-7B (dense) K=20 | Mistral-7B (dense) K=50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact, signed | 0.02 / 0.78 | 0.07 / 0.62 | 0.13 / 0.52 | 0.00 / 0.78 | 0.01 / 0.46 | 0.03 / 0.21 | 0.08 / 0.65 | 0.19 / 0.40 | 0.30 / 0.28 | 0.01 / 0.18 | 0.14 / 0.08 | 0.20 / 0.03 | 0.00 / 0.45 | 0.09 / 0.09 | 0.06 / 0.04 |
| RelP, signed | 0.02 / 0.81 | 0.06 / 0.67 | 0.14 / 0.57 | -0.00 / 0.82 | 0.00 / 0.57 | -0.02 / 0.25 | 0.06 / 0.72 | 0.19 / 0.44 | 0.32 / 0.32 | 0.00 / 0.54 | 0.13 / 0.11 | 0.17 / 0.06 | 0.00 / 0.73 | 0.00 / 0.07 | 0.02 / 0.01 |
| IG inputs, signed | 0.02 / 0.86 | 0.08 / 0.67 | 0.17 / 0.50 | 0.00 / 0.74 | 0.00 / 0.21 | 0.02 / 0.08 | 0.10 / 0.70 | 0.23 / 0.43 | 0.33 / 0.26 | 0.00 / 0.14 | 0.14 / 0.05 | 0.19 / 0.03 | 0.00 / 0.21 | 0.02 / 0.03 | 0.03 / 0.01 |
| exact |value| | 0.00 / 0.95 | 0.05 / 0.93 | 0.09 / 0.80 | 0.00 / 1.12 | 0.01 / 0.78 | 0.02 / 0.38 | 0.07 / 0.83 | 0.18 / 0.55 | 0.27 / 0.43 | 0.01 / 0.29 | 0.08 / 0.13 | 0.07 / 0.03 | 0.00 / 0.79 | 0.04 / 0.17 | 0.03 / 0.02 |
| RelP |value| | 0.01 / 0.99 | 0.03 / 1.00 | 0.09 / 0.90 | -0.00 / 1.22 | 0.00 / 1.04 | -0.03 / 0.63 | 0.06 / 0.87 | 0.18 / 0.69 | 0.30 / 0.49 | -0.01 / 1.11 | 0.08 / 0.21 | 0.06 / 0.03 | -0.00 / 1.30 | -0.02 / 0.33 | 0.03 / 0.02 |
| IG inputs |value| | 0.01 / 0.97 | 0.06 / 0.87 | 0.13 / 0.74 | 0.00 / 0.79 | 0.00 / 0.30 | 0.02 / 0.11 | 0.09 / 0.85 | 0.22 / 0.57 | 0.31 / 0.40 | 0.00 / 0.19 | 0.08 / 0.07 | 0.05 / 0.03 | 0.00 / 0.30 | 0.00 / 0.06 | 0.03 / 0.02 |
| gradient |value| | 0.00 / 0.98 | 0.03 / 0.96 | 0.07 / 0.81 | 0.00 / 1.18 | 0.00 / 0.89 | 0.01 / 0.45 | 0.05 / 0.86 | 0.17 / 0.56 | 0.26 / 0.44 | 0.00 / 1.02 | 0.02 / 0.30 | 0.04 / 0.03 | 0.00 / 1.19 | 0.01 / 0.54 | 0.05 / 0.02 |
| RelP 8-step path |value| | 0.01 / 0.98 | 0.05 / 1.01 | 0.11 / 0.88 | 0.00 / 1.22 | 0.00 / 0.98 | -0.01 / 0.53 | 0.07 / 0.87 | 0.20 / 0.68 | 0.30 / 0.45 | 0.00 / 1.02 | 0.07 / 0.20 | 0.08 / 0.08 | 0.00 / 1.25 | -0.03 / 0.24 | 0.04 / 0.02 |
| Lu order | 0.01 / 0.89 | 0.01 / 0.86 | 0.02 / 0.80 | -0.00 / 0.89 | -0.00 / 0.71 | 0.00 / 0.53 | 0.02 / 0.82 | 0.02 / 0.78 | 0.03 / 0.66 | 0.00 / 0.59 | 0.00 / 0.46 | - | 0.00 / 0.67 | 0.00 / 0.43 | - |
| random (3 seeds) | 0.00 / 0.99 | 0.01 / 1.05 | 0.01 / 1.06 | 0.00 / 1.19 | -0.00 / 1.07 | 0.00 / 0.96 | 0.00 / 0.98 | 0.01 / 0.98 | 0.02 / 0.90 | -0.01 / 1.11 | 0.08 / 0.21 | 0.06 / 0.03 | -0.00 / 1.30 | -0.02 / 0.33 | 0.03 / 0.02 |

**expert at a role position (primary unit), baseline patch_batch** (cells: faithfulness / completeness = keep / remove, normalised, mean over the model's tasks; tasks per model {'qwen3': 12, 'mixtral': 12, 'olmoe': 7, 'qwen3_4b': 10, 'mistral7b': 8})

| ranking | Qwen3-30B-A3B K=5 | Qwen3-30B-A3B K=20 | Qwen3-30B-A3B K=50 | Mixtral-8x7B K=5 | Mixtral-8x7B K=20 | Mixtral-8x7B K=50 | OLMoE K=5 | OLMoE K=20 | OLMoE K=50 | Qwen3-4B (dense) K=5 | Qwen3-4B (dense) K=20 | Qwen3-4B (dense) K=50 | Mistral-7B (dense) K=5 | Mistral-7B (dense) K=20 | Mistral-7B (dense) K=50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact, signed | 0.03 / 0.78 | 0.11 / 0.62 | 0.19 / 0.52 | 0.00 / 0.79 | 0.01 / 0.48 | 0.07 / 0.23 | 0.07 / 0.66 | 0.18 / 0.41 | 0.28 / 0.28 | 0.01 / 0.25 | 0.15 / 0.10 | 0.20 / 0.04 | 0.00 / 0.54 | 0.10 / 0.10 | 0.07 / 0.05 |
| RelP, signed | 0.03 / 0.81 | 0.09 / 0.67 | 0.19 / 0.57 | 0.00 / 0.82 | 0.01 / 0.59 | 0.02 / 0.28 | 0.07 / 0.73 | 0.18 / 0.45 | 0.29 / 0.32 | 0.00 / 0.57 | 0.14 / 0.13 | 0.17 / 0.07 | 0.00 / 0.72 | 0.00 / 0.08 | 0.02 / 0.01 |
| IG inputs, signed | 0.03 / 0.88 | 0.12 / 0.69 | 0.22 / 0.53 | 0.00 / 0.82 | 0.01 / 0.24 | 0.06 / 0.08 | 0.10 / 0.70 | 0.21 / 0.44 | 0.30 / 0.27 | 0.00 / 0.19 | 0.14 / 0.06 | 0.19 / 0.03 | 0.00 / 0.31 | 0.03 / 0.03 | 0.05 / 0.01 |
| exact |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| RelP |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| IG inputs |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| gradient |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| RelP 8-step path |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| Lu order | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| random (3 seeds) | 0.00 / 0.99 | 0.01 / 1.05 | 0.02 / 1.06 | -0.00 / 1.19 | 0.00 / 1.08 | 0.00 / 0.98 | 0.00 / 0.98 | 0.01 / 0.98 | 0.02 / 0.90 | -0.00 / 1.12 | 0.07 / 0.24 | 0.06 / 0.03 | 0.00 / 1.32 | -0.01 / 0.38 | 0.05 / 0.03 |

**whole expert at every position, baseline cal_clean** (cells: faithfulness / completeness = keep / remove, normalised, mean over the model's tasks; tasks per model {'qwen3': 12, 'mixtral': 12, 'olmoe': 7, 'qwen3_4b': 10, 'mistral7b': 8})

| ranking | Qwen3-30B-A3B K=5 | Qwen3-30B-A3B K=20 | Qwen3-30B-A3B K=50 | Mixtral-8x7B K=5 | Mixtral-8x7B K=20 | Mixtral-8x7B K=50 | OLMoE K=5 | OLMoE K=20 | OLMoE K=50 | Qwen3-4B (dense) K=5 | Qwen3-4B (dense) K=20 | Qwen3-4B (dense) K=50 | Mistral-7B (dense) K=5 | Mistral-7B (dense) K=20 | Mistral-7B (dense) K=50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact, signed | 0.02 / 0.75 | 0.11 / 0.60 | 0.20 / 0.48 | 0.00 / 0.68 | 0.01 / 0.35 | 0.09 / 0.09 | 0.09 / 0.64 | 0.26 / 0.33 | 0.42 / 0.20 | 0.01 / 0.06 | 0.51 / 0.00 | - | 0.00 / 0.27 | 0.59 / 0.00 | - |
| RelP, signed | 0.05 / 0.80 | 0.11 / 0.66 | 0.21 / 0.54 | -0.00 / 0.81 | 0.00 / 0.50 | 0.06 / 0.15 | 0.08 / 0.70 | 0.26 / 0.37 | 0.45 / 0.23 | 0.01 / 0.59 | 0.49 / 0.02 | - | 0.00 / 0.67 | 0.54 / 0.00 | - |
| IG inputs, signed | 0.06 / 0.86 | 0.17 / 0.64 | 0.32 / 0.48 | 0.00 / 0.68 | 0.01 / 0.14 | 0.18 / 0.01 | 0.12 / 0.69 | 0.32 / 0.36 | 0.54 / 0.16 | 0.01 / 0.02 | 0.68 / 0.00 | - | 0.02 / 0.01 | 1.01 / 0.00 | - |
| exact |value| | 0.01 / 0.93 | 0.07 / 0.90 | 0.13 / 0.76 | 0.00 / 0.98 | 0.01 / 0.59 | 0.05 / 0.19 | 0.07 / 0.78 | 0.18 / 0.45 | 0.34 / 0.25 | 0.01 / 0.07 | 0.32 / 0.00 | - | 0.00 / 0.43 | 0.20 / 0.01 | - |
| RelP |value| | 0.02 / 0.98 | 0.06 / 0.98 | 0.12 / 0.85 | -0.00 / 1.21 | 0.01 / 0.91 | 0.03 / 0.36 | 0.06 / 0.81 | 0.19 / 0.54 | 0.36 / 0.31 | -0.00 / 1.06 | 0.23 / 0.03 | - | 0.00 / 1.22 | 0.16 / 0.03 | - |
| IG inputs |value| | 0.03 / 0.96 | 0.11 / 0.83 | 0.21 / 0.69 | 0.00 / 0.70 | 0.01 / 0.21 | 0.15 / 0.02 | 0.09 / 0.77 | 0.26 / 0.45 | 0.40 / 0.22 | 0.01 / 0.03 | 0.37 / 0.00 | - | 0.02 / 0.01 | 0.63 / 0.00 | - |
| gradient |value| | 0.00 / 0.93 | 0.04 / 0.92 | 0.10 / 0.76 | 0.00 / 1.15 | 0.00 / 0.73 | 0.01 / 0.34 | 0.05 / 0.77 | 0.18 / 0.45 | 0.31 / 0.27 | 0.00 / 0.91 | 0.14 / 0.08 | - | 0.00 / 1.01 | 0.02 / 0.06 | - |
| RelP 8-step path |value| | 0.02 / 0.98 | 0.08 / 0.99 | 0.15 / 0.84 | 0.00 / 1.20 | 0.00 / 0.88 | 0.07 / 0.29 | 0.07 / 0.81 | 0.22 / 0.54 | 0.37 / 0.29 | 0.01 / 0.98 | 0.26 / 0.03 | - | 0.00 / 1.23 | 0.21 / 0.03 | - |
| Lu order | 0.01 / 0.87 | 0.02 / 0.84 | 0.02 / 0.78 | 0.00 / 0.88 | 0.00 / 0.66 | 0.00 / 0.44 | 0.02 / 0.81 | 0.02 / 0.76 | 0.03 / 0.63 | 0.00 / 0.56 | -0.03 / 0.11 | - | 0.00 / 0.58 | 0.10 / 0.04 | - |
| random (3 seeds) | 0.01 / 1.00 | 0.01 / 1.03 | 0.02 / 1.02 | 0.00 / 1.10 | 0.00 / 1.03 | 0.00 / 0.85 | 0.00 / 1.00 | 0.01 / 1.01 | 0.02 / 0.94 | -0.00 / 1.06 | 0.23 / 0.03 | - | 0.00 / 1.22 | 0.16 / 0.03 | - |

**whole expert at every position, baseline patch_batch** (cells: faithfulness / completeness = keep / remove, normalised, mean over the model's tasks; tasks per model {'qwen3': 12, 'mixtral': 12, 'olmoe': 7, 'qwen3_4b': 10, 'mistral7b': 8})

| ranking | Qwen3-30B-A3B K=5 | Qwen3-30B-A3B K=20 | Qwen3-30B-A3B K=50 | Mixtral-8x7B K=5 | Mixtral-8x7B K=20 | Mixtral-8x7B K=50 | OLMoE K=5 | OLMoE K=20 | OLMoE K=50 | Qwen3-4B (dense) K=5 | Qwen3-4B (dense) K=20 | Qwen3-4B (dense) K=50 | Mistral-7B (dense) K=5 | Mistral-7B (dense) K=20 | Mistral-7B (dense) K=50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact, signed | 0.03 / 0.75 | 0.15 / 0.60 | 0.27 / 0.47 | 0.00 / 0.69 | 0.01 / 0.35 | 0.13 / 0.10 | 0.09 / 0.64 | 0.25 / 0.34 | 0.40 / 0.20 | 0.01 / 0.08 | 0.52 / 0.00 | - | 0.01 / 0.32 | 0.65 / 0.00 | - |
| RelP, signed | 0.05 / 0.80 | 0.15 / 0.65 | 0.27 / 0.54 | 0.00 / 0.81 | 0.01 / 0.52 | 0.10 / 0.15 | 0.08 / 0.71 | 0.25 / 0.37 | 0.43 / 0.24 | 0.01 / 0.60 | 0.50 / 0.02 | - | 0.00 / 0.67 | 0.60 / -0.00 | - |
| IG inputs, signed | 0.07 / 0.88 | 0.20 / 0.65 | 0.39 / 0.49 | 0.00 / 0.73 | 0.01 / 0.17 | 0.22 / 0.01 | 0.11 / 0.69 | 0.30 / 0.37 | 0.51 / 0.16 | 0.01 / 0.03 | 0.73 / 0.00 | - | 0.02 / 0.02 | 1.07 / 0.00 | - |
| exact |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| RelP |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| IG inputs |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| gradient |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| RelP 8-step path |value| | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| Lu order | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| random (3 seeds) | 0.01 / 1.00 | 0.01 / 1.03 | 0.02 / 1.03 | 0.00 / 1.10 | 0.00 / 1.04 | 0.00 / 0.87 | 0.00 / 1.00 | 0.01 / 1.01 | 0.02 / 0.93 | -0.00 / 1.06 | 0.24 / 0.03 | - | 0.00 / 1.24 | 0.17 / 0.04 | - |

**Baseline difference** (patch_batch - cal_clean on labels that have both, K = 5 / 20 / 50, per task and label)

| model | unit | test | mean | mean abs | max abs | n |
|---|---|---|---|---|---|---|
| Mistral-7B (dense) | all | faithfulness | +0.016 | 0.020 | 0.180 | 96 |
| Mistral-7B (dense) | all | completeness | +0.011 | 0.019 | 0.139 | 96 |
| Mistral-7B (dense) | role | faithfulness | +0.008 | 0.012 | 0.100 | 144 |
| Mistral-7B (dense) | role | completeness | +0.024 | 0.031 | 0.343 | 144 |
| Mixtral-8x7B | all | faithfulness | +0.008 | 0.011 | 0.277 | 216 |
| Mixtral-8x7B | all | completeness | +0.011 | 0.030 | 0.186 | 216 |
| Mixtral-8x7B | role | faithfulness | +0.007 | 0.010 | 0.256 | 216 |
| Mixtral-8x7B | role | completeness | +0.016 | 0.030 | 0.380 | 216 |
| OLMoE | all | faithfulness | -0.006 | 0.021 | 0.281 | 126 |
| OLMoE | all | completeness | +0.001 | 0.014 | 0.057 | 126 |
| OLMoE | role | faithfulness | -0.007 | 0.016 | 0.134 | 126 |
| OLMoE | role | completeness | +0.003 | 0.015 | 0.072 | 126 |
| Qwen3-30B-A3B | all | faithfulness | +0.019 | 0.023 | 0.273 | 216 |
| Qwen3-30B-A3B | all | completeness | +0.001 | 0.014 | 0.111 | 216 |
| Qwen3-30B-A3B | role | faithfulness | +0.017 | 0.020 | 0.248 | 216 |
| Qwen3-30B-A3B | role | completeness | +0.004 | 0.016 | 0.136 | 216 |
| Qwen3-4B (dense) | all | faithfulness | +0.006 | 0.017 | 0.128 | 120 |
| Qwen3-4B (dense) | all | completeness | +0.003 | 0.017 | 0.114 | 120 |
| Qwen3-4B (dense) | role | faithfulness | +0.001 | 0.010 | 0.104 | 180 |
| Qwen3-4B (dense) | role | completeness | +0.020 | 0.028 | 0.181 | 180 |

<!-- X1 TABLES END -->

## 5. The fourth cell: keep with the twin sentence as the reference (keep_cf)

Coordinator request 2026-11-24 (p10-metrics: the four tests are three experiments on a 2 x 2 of reference = twin sentence vs mean,
replaced side = the selected set vs the rest). Existing cells: mean x set = remove (completeness), mean x rest = keep (faithfulness),
twin x set = disruption ("noise": input A, the set := B's values, the rest live). Missing: twin x rest = **keep_cf** (MIB's
counterfactual faithfulness at node level): input A; every MoE unit outside the set := its value in the unintervened twin run B,
frozen (taken from the B run, not recomputed; 'full' semantics, i.e. B's routed contribution at that (position, expert), including
experts routed only in B); the set runs live. empty_cf = every unit at every non-special position := B's value; normalised =
(m - m_empty_cf) / (m_A - m_empty_cf). Its complement **remove_cf** (set := B frozen, rest live on A) is the disruption add-back by
construction; it is implemented, tested equal to `evaluate_roles` noise, run on OLMoE simple as a real-data check, and otherwise
not re-run. Rescue (denoise: input B, set := A's values, rest recomputed on B) and keep_cf (input A, set live, rest frozen at B)
both carry A's information in the set only and B's in the rest of the MoE; they differ in whether the rest is recomputed (and in
which input feeds embeddings and attention). keep vs keep_cf isolates the reference; keep_cf vs rescue isolates the freezing.

Runs (chain `scripts/relp_moe_p10_x1_kcf_chain.sh`, outputs `p10_kcf/`): SVA for seven models (Qwen3-30B-A3B, Mixtral-8x7B,
Mixtral-8x22B, OLMoE, Qwen3-4B, Mistral-7B, Llama-3.1-8B), validation + test, every label of the Phase-9 add-back
(`scripts/relp_moe_p9_run.py addback` runs unchanged with a recording `evaluate()`; `scripts/relp_moe_p10_x1_kcf.py`); the 49 non-SVA
X1 cells with the signed rankings, the random sets and the all-units label (`relp_moe_p8_run3.py addback --kcf`).

**Routing under the tests** (coordinator request, 2026-11-24: is Mixtral-8x22B's keep collapse, K = 20 keeps 0.01-0.03, caused by
routing switching to off-distribution experts under the mean?). On the SVA validation pairs at K = 20 / 50 / 200 (signed rankings,
RelP, IG over the inputs, one random seed) keep and remove with the SVA protocol's per-position mean and keep_cf are re-run with
per-row routing records (`diag.parquet`): per layer, the number of positions whose top-k set differs from the unablated A run and the
routing-weight mass lost on the experts routed in the unablated run, counted only at positions >= the first position the
intervention can change (the first ablated position; for the twin kinds also >= the first position where A and B differ), which
removes the earlier-position artefact of the old route_changes count (PROGRESS 2026-11-23 17:52Z). Summary:
`scripts/relp_moe_p10_x1_diag.py`.

<!-- KCF TABLES START (scripts/relp_moe_p10_x1_diag.py) -->
**The 2 x 2 on the same labels and rows** (normalised, mean over the model's tasks and the three signed rankings; SVA = expert-positions on validation + test, other = role units):

| family | model | K | rescue (twin, rest live) | keep (mean, rest frozen) | keep_cf (twin, rest frozen) | disruption (twin, set replaced) | remove (mean, set replaced) | tasks |
|---|---|---|---|---|---|---|---|---|
| SVA | llama31_8b | 5 | 0.874 | 0.024 | 0.019 | 0.873 | 0.247 | 4 |
| SVA | llama31_8b | 20 | 0.995 | 0.512 | 0.228 | 0.996 | 0.024 | 4 |
| SVA | llama31_8b | 50 | 0.999 | 1.115 | 1.004 | 0.999 | 0.001 | 4 |
| SVA | mistral7b | 5 | 0.737 | 0.016 | 0.005 | 0.731 | 0.591 | 4 |
| SVA | mistral7b | 20 | 0.979 | 0.486 | 0.078 | 0.977 | 0.127 | 4 |
| SVA | mistral7b | 50 | 0.998 | 1.068 | 0.881 | 0.997 | 0.009 | 4 |
| SVA | mixtral | 5 | 0.782 | 0.008 | 0.002 | 0.778 | 0.651 | 4 |
| SVA | mixtral | 20 | 0.969 | 0.092 | 0.010 | 0.969 | 0.307 | 4 |
| SVA | mixtral | 50 | 0.995 | 0.564 | 0.114 | 0.996 | 0.104 | 4 |
| SVA | mixtral22 | 5 | 0.415 | 0.001 | 0.001 | 0.415 | 0.759 | 4 |
| SVA | mixtral22 | 20 | 0.763 | 0.016 | 0.003 | 0.762 | 0.467 | 4 |
| SVA | mixtral22 | 50 | 0.939 | 0.204 | 0.011 | 0.937 | 0.206 | 4 |
| SVA | olmoe | 5 | 0.591 | 0.172 | 0.022 | 0.596 | 0.481 | 4 |
| SVA | olmoe | 20 | 0.905 | 0.644 | 0.134 | 0.908 | 0.196 | 4 |
| SVA | olmoe | 50 | 0.971 | 0.986 | 0.673 | 0.973 | 0.055 | 4 |
| SVA | qwen3 | 5 | 0.427 | 0.135 | 0.006 | 0.425 | 0.622 | 4 |
| SVA | qwen3 | 20 | 0.845 | 0.302 | 0.035 | 0.848 | 0.326 | 4 |
| SVA | qwen3 | 50 | 0.946 | 0.667 | 0.212 | 0.947 | 0.166 | 4 |
| SVA | qwen3_4b | 5 | 0.883 | 0.058 | 0.023 | 0.883 | 0.321 | 4 |
| SVA | qwen3_4b | 20 | 0.998 | 0.871 | 0.497 | 0.998 | 0.028 | 4 |
| SVA | qwen3_4b | 50 | 0.999 | 1.250 | 1.163 | 0.998 | -0.009 | 4 |
| other | mistral7b | 5 | 0.770 | 0.002 | 0.045 | 0.770 | 0.465 | 8 |
| other | mistral7b | 20 | 0.992 | 0.036 | 0.538 | 0.992 | 0.062 | 8 |
| other | mistral7b | 50 | 0.997 | 0.035 | 1.344 | 0.997 | 0.021 | 8 |
| other | mixtral | 5 | 0.543 | 0.001 | 0.011 | 0.544 | 0.779 | 12 |
| other | mixtral | 20 | 0.786 | 0.004 | 0.065 | 0.785 | 0.413 | 12 |
| other | mixtral | 50 | 0.948 | 0.012 | 0.291 | 0.947 | 0.180 | 12 |
| other | olmoe | 5 | 0.358 | 0.080 | 0.131 | 0.358 | 0.691 | 7 |
| other | olmoe | 20 | 0.629 | 0.203 | 0.369 | 0.629 | 0.422 | 7 |
| other | olmoe | 50 | 0.766 | 0.316 | 0.641 | 0.766 | 0.284 | 7 |
| other | qwen3 | 5 | 0.303 | 0.021 | 0.046 | 0.303 | 0.814 | 12 |
| other | qwen3 | 20 | 0.547 | 0.071 | 0.139 | 0.547 | 0.652 | 12 |
| other | qwen3 | 50 | 0.682 | 0.148 | 0.241 | 0.682 | 0.531 | 12 |
| other | qwen3_4b | 5 | 0.857 | 0.005 | 0.103 | 0.857 | 0.289 | 10 |
| other | qwen3_4b | 20 | 0.985 | 0.137 | 0.652 | 0.985 | 0.080 | 10 |
| other | qwen3_4b | 50 | 0.994 | 0.189 | 1.422 | 0.994 | 0.041 | 10 |

**Routing under the tests** (SVA validation pairs; switch = share of counted (layer, position) sites whose top-k set differs from the unablated run; lost = routing-weight mass per site that left the experts routed in the unablated run; 'all units' rows = every unit at the mean (keep / remove) or at B (keep_cf); signed = mean of the three signed rankings):

| model | set | K | keep: value / switch / lost | keep_cf: value / switch / lost | remove: value / switch / lost | tasks |
|---|---|---|---|---|---|---|
| qwen3 | all units | - | 0 / 0.74 / 0.140 | 0 / 0.90 / 0.177 | - | 4 |
| qwen3 | signed | 20 | 0.32 / 0.73 / 0.136 | 0.03 / 0.89 / 0.169 | 0.35 / 0.35 / 0.034 | 4 |
| qwen3 | signed | 50 | 0.68 / 0.72 / 0.129 | 0.21 / 0.87 / 0.158 | 0.17 / 0.64 / 0.072 | 4 |
| qwen3 | signed | 200 | 0.99 / 0.70 / 0.112 | 0.71 / 0.81 / 0.123 | 0.05 / 0.85 / 0.136 | 4 |
| qwen3 | random | 20 | 0.04 / 0.74 / 0.140 | 0.00 / 0.90 / 0.177 | 0.83 / 0.15 / 0.010 | 4 |
| qwen3 | random | 50 | 0.02 / 0.73 / 0.139 | 0.00 / 0.90 / 0.176 | 0.89 / 0.23 / 0.017 | 4 |
| qwen3 | random | 200 | 0.29 / 0.73 / 0.137 | 0.01 / 0.90 / 0.174 | 0.60 / 0.41 / 0.032 | 4 |
| mixtral | all units | - | 0 / 0.32 / 0.139 | 0 / 0.38 / 0.155 | - | 4 |
| mixtral | signed | 20 | 0.11 / 0.30 / 0.128 | 0.01 / 0.36 / 0.145 | 0.30 / 0.24 / 0.093 | 4 |
| mixtral | signed | 50 | 0.59 / 0.26 / 0.112 | 0.12 / 0.31 / 0.121 | 0.11 / 0.34 / 0.138 | 4 |
| mixtral | signed | 200 | 1.02 / 0.18 / 0.074 | 0.84 / 0.11 / 0.039 | 0.01 / 0.31 / 0.131 | 4 |
| mixtral | random | 20 | 0.00 / 0.32 / 0.139 | 0.00 / 0.38 / 0.154 | 0.89 / 0.03 / 0.009 | 4 |
| mixtral | random | 50 | 0.08 / 0.30 / 0.131 | 0.00 / 0.37 / 0.148 | 0.59 / 0.21 / 0.074 | 4 |
| mixtral | random | 200 | 0.77 / 0.23 / 0.098 | 0.50 / 0.15 / 0.054 | 0.14 / 0.26 / 0.107 | 4 |
| mixtral22 | all units | - | 0 / 0.36 / 0.155 | 0 / 0.41 / 0.172 | - | 4 |
| mixtral22 | signed | 20 | 0.02 / 0.35 / 0.150 | 0.00 / 0.40 / 0.165 | 0.48 / 0.17 / 0.064 | 4 |
| mixtral22 | signed | 50 | 0.24 / 0.34 / 0.145 | 0.01 / 0.38 / 0.158 | 0.21 / 0.27 / 0.106 | 4 |
| mixtral22 | signed | 200 | 0.99 / 0.25 / 0.102 | 0.64 / 0.19 / 0.068 | 0.02 / 0.43 / 0.185 | 4 |
| mixtral22 | random | 20 | 0.00 / 0.35 / 0.156 | 0.00 / 0.41 / 0.172 | 0.72 / 0.06 / 0.017 | 4 |
| mixtral22 | random | 50 | 0.01 / 0.36 / 0.156 | 0.00 / 0.41 / 0.172 | 0.60 / 0.09 / 0.026 | 4 |
| mixtral22 | random | 200 | 0.56 / 0.31 / 0.129 | 0.16 / 0.34 / 0.133 | 0.31 / 0.35 / 0.146 | 4 |
| olmoe | all units | - | 0 / 0.57 / 0.020 | 0 / 0.76 / 0.050 | - | 4 |
| olmoe | signed | 20 | 0.66 / 0.56 / 0.022 | 0.13 / 0.74 / 0.046 | 0.20 / 0.30 / 0.011 | 4 |
| olmoe | signed | 50 | 0.99 / 0.53 / 0.022 | 0.67 / 0.67 / 0.036 | 0.06 / 0.57 / 0.021 | 4 |
| olmoe | signed | 200 | 1.08 / 0.46 / 0.019 | 1.00 / 0.51 / 0.021 | 0.00 / 0.72 / 0.027 | 4 |
| olmoe | random | 20 | 0.02 / 0.57 / 0.022 | -0.00 / 0.76 / 0.050 | 0.93 / 0.11 / 0.003 | 4 |
| olmoe | random | 50 | 0.08 / 0.57 / 0.023 | 0.00 / 0.76 / 0.050 | 0.69 / 0.17 / 0.004 | 4 |
| olmoe | random | 200 | 0.46 / 0.54 / 0.023 | 0.24 / 0.71 / 0.039 | 0.45 / 0.51 / 0.016 | 4 |
| qwen3_4b | all units | - | 0 / 0.00 / 0.000 | 0 / 0.00 / 0.000 | - | 4 |
| qwen3_4b | signed | 20 | 0.88 / 0.00 / 0.000 | 0.49 / 0.00 / 0.000 | 0.04 / 0.00 / 0.000 | 4 |
| qwen3_4b | signed | 50 | 1.23 / 0.00 / 0.000 | 1.16 / 0.00 / 0.000 | -0.00 / 0.00 / 0.000 | 4 |
| qwen3_4b | signed | 200 | 1.31 / 0.00 / 0.000 | 1.35 / 0.00 / 0.000 | 0.00 / 0.00 / 0.000 | 1 |
| qwen3_4b | random | 20 | 0.63 / 0.00 / 0.000 | 0.32 / 0.00 / 0.000 | 0.07 / 0.00 / 0.000 | 4 |
| qwen3_4b | random | 50 | 1.05 / 0.00 / 0.000 | 0.99 / 0.00 / 0.000 | -0.01 / 0.00 / 0.000 | 4 |
| qwen3_4b | random | 200 | 1.00 / 0.00 / 0.000 | 1.00 / 0.00 / 0.000 | -0.00 / 0.00 / 0.000 | 1 |
| mistral7b | all units | - | 0 / 0.00 / 0.000 | 0 / 0.00 / 0.000 | - | 4 |
| mistral7b | signed | 20 | 0.50 / 0.00 / 0.000 | 0.08 / 0.00 / 0.000 | 0.13 / 0.00 / 0.000 | 4 |
| mistral7b | signed | 50 | 1.08 / 0.00 / 0.000 | 0.88 / 0.00 / 0.000 | 0.01 / 0.00 / 0.000 | 4 |
| mistral7b | random | 20 | 0.29 / 0.00 / 0.000 | 0.01 / 0.00 / 0.000 | 0.17 / 0.00 / 0.000 | 4 |
| mistral7b | random | 50 | 1.05 / 0.00 / 0.000 | 0.92 / 0.00 / 0.000 | 0.02 / 0.00 / 0.000 | 4 |
| llama31_8b | all units | - | 0 / 0.00 / 0.000 | 0 / 0.00 / 0.000 | - | 4 |
| llama31_8b | signed | 20 | 0.53 / 0.00 / 0.000 | 0.23 / 0.00 / 0.000 | 0.03 / 0.00 / 0.000 | 4 |
| llama31_8b | signed | 50 | 1.11 / 0.00 / 0.000 | 1.00 / 0.00 / 0.000 | -0.01 / 0.00 / 0.000 | 4 |
| llama31_8b | random | 20 | 0.46 / 0.00 / 0.000 | 0.11 / 0.00 / 0.000 | 0.03 / 0.00 / 0.000 | 4 |
| llama31_8b | random | 50 | 1.09 / 0.00 / 0.000 | 0.99 / 0.00 / 0.000 | -0.01 / 0.00 / 0.000 | 4 |

Per row, Spearman(keep value, switch share): llama31_8b nan, mistral7b nan, mixtral -0.49, mixtral22 -0.39, olmoe -0.11, qwen3 -0.24, qwen3_4b nan.
<!-- KCF TABLES END -->

**Answer: the keep collapse of Mixtral-8x22B is not explained by routing switching to off-distribution experts under the mean.**
SVA validation pairs, signed rankings, mean of 4 tasks (rows of the table above):

| model | keep K = 20 | keep K = 200 | switched top-k sets under keep, K = 20 / all units at the mean / random K = 20 | same at K = 200 | lost routing mass per site, keep K = 20 / all at mean | keep_cf K = 20 | rescue K = 20 |
|---|---|---|---|---|---|---|---|
| Mixtral-8x22B | 0.02 | 0.99 | 0.35 / 0.36 / 0.35 | 0.25 | 0.150 / 0.155 | 0.00 | 0.76 |
| Mixtral-8x7B | 0.11 | 1.02 | 0.30 / 0.32 / 0.32 | 0.18 | 0.128 / 0.139 | 0.01 | 0.97 |
| Qwen3-30B-A3B | 0.32 | 0.99 | 0.73 / 0.74 / 0.74 | 0.70 | 0.136 / 0.140 | 0.03 | 0.84 |
| OLMoE | 0.66 | 1.08 | 0.56 / 0.57 / 0.57 | 0.46 | 0.022 / 0.020 (weights not renormalised) | 0.13 | 0.90 |

1. Across models, more switching does not mean a lower keep: Qwen3 switches 74 % of the counted top-k sets under the mean
   (8x22B 36 %) yet keeps 0.32 at K = 20 (8x22B 0.02), and at K = 200 Qwen3 reaches 0.99 with 70 % of the sets still switched and
   11 % of the routing mass still off the original experts. Mixtral-8x7B, with the least switching (32 %), keeps only 0.11.
2. Within a model, a K = 20 set leaves the routing as disturbed as the all-mean run or a random set; per row, keep and the switch
   share correlate weakly (Spearman -0.39 8x22B, -0.49 Mixtral-8x7B, -0.24 Qwen3, -0.11 OLMoE).
3. The in-distribution twin reference collapses at least as badly (keep_cf 0.00-0.03 in the three large MoEs at K = 20), and the
   same reference with the rest recomputed (rescue) restores 0.76-0.97. The collapse is the frozen rest (4.2), strongest in the
   Mixtral family, where the late writers depend on the distributed early site (Phase 9: 8x22B layer 0 carries 4.7-9.1 logits
   across experts).
Caveats: no keep run with routing held at the unablated run (the direct test of the routing channel); for the twin kinds a
"switch" also counts B's legitimate routing after the change; the dense models have no routing (all switch counts 0).

## 6. Files

- Code: `moetrace/relp_moe_p10_eval.py` (position classes, class means, `evaluate_kr`, fast mean path, driver `run_addback_kr`,
  `summarize_kr`); `scripts/relp_moe_p8_run3.py addback --keep-remove [--kr-baselines] [--kr-patch-rankings] [--kr-gb]` (add-back
  part only); chain `scripts/relp_moe_p10_x1_chain.sh`; table `scripts/relp_moe_p10_x1_table.py`; tests `tests/test_relp_moe_p10_eval.py`.
- Outputs per cell `results/relp_p{8,9}/<model>/<task>/addback_kr/`: `interventions.parquet` (one row per held-out row x unit x
  label x baseline x test: margin, margin_A, margin_B, margin_empty, route_changes, mask_id), `empty.parquet`, `summary.parquet`
  (ratio of means per split incl. 'all'), `rankings.json` (= the existing add-back's), `means_counts.pt` (routed-token counts per
  layer x class x expert, both baselines), `run_meta.json`. All cells: `results/relp_p10/x1/summary_all.parquet`.
- keep_cf: `moetrace/relp_moe_p10_eval.py` (`evaluate_cf`, `apply_source_fast`, `evaluate_diag`, `run_addback_kcf`);
  `scripts/relp_moe_p10_x1_kcf.py` (SVA), `scripts/relp_moe_p8_run3.py addback --kcf` (non-SVA), chain
  `scripts/relp_moe_p10_x1_kcf_chain.sh`, summary `scripts/relp_moe_p10_x1_diag.py`; outputs `results/relp_sva_moe/<model>/paper/<task>/p10_kcf/`
  (`interventions.parquet`, `empty.parquet`, `summary.parquet`, `diag.parquet`, `rankings.json`) and `results/relp_p{8,9}/<model>/<task>/p10_kcf/`.
- Logs: `logs/relp_moe_p10_x1_chain.log`, `logs/relp_moe_p10_x1_jobs.log`, `logs/relp_moe_p10_x1_kcf_chain.log`,
  `logs/relp_moe_p10_x1_kcf_jobs.log`; PROGRESS lines `[p10-x1] DONE X1 <model>/<task>`, `[p10-x1] DONE KCF <model>/<task>`.
