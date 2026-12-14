# Phase 11, tests: RelP-cf on the three circuit tests (A1), the missing RelP-cf evaluations (X9), RelP's early-site miss in fp32 (V1)

Agent p11-tests, 2026-12-13. Plan: `docs/relp_moe_phase11_plan.md`, items A1, X9 and V1 (sections 3, 4, 7, 8). Status: A1 done on the
data of Phase 10 (keep with the mean reference, rescue, completeness); X9 running (section 6); V1 done (section 5).

Names used throughout:
- **RelP** = RelP at endpoint B (one backward pass, the half rule on every gate product). **RelP-cf** = RelP with the exact
  two-endpoint split of the gate product SiLU(g) x u (each factor's change times the mean of the other factor at the two endpoints)
  instead of the half rule; same cost as RelP (`moetrace.relp_moe_p10_methods.CF_RULES`). **RelP-cf + routing weight** = the same split
  also for routing weight x expert output. **No half rule** = RelP with the gate product left unsplit. **RelP + 2-step interpolation** =
  RelP's rules on a 2-step input path. **IG 2 / 8 steps** = IG over the inputs, path-integral form, 2 or 8 steps (8 steps =
  conductance). **Exact** = exhaustive single-unit activation patching. All rankings are signed (helpful units first).
- The three circuit tests (held-out validation + test rows, ratio of means): **rescue** = the set takes the other sentence's values
  (denoise; = disruption on these balanced pair sets); **faithfulness** = only the set runs, everything else is replaced by a reference:
  the calibration mean (**mean reference**, the RelP paper's keep) or the twin sentence's values (**twin reference**, MIB's counterfactual
  faithfulness, X9); **completeness** = the set is replaced by the mean, reported as **remaining after removal** (lower = more complete)
  or as the area of 1 - remaining (higher = more complete).
- **Areas**: capped log-K areas over K = 1, 2, 5, 10, 20, 50, 100, 200 (`relp_moe_p10_metrics_scores.py` definition: curves clipped to
  [0, 1], trapezoid weights on log K); **H** = harmonic mean of the rescue, faithfulness and completeness areas (H with the mean reference;
  **Hcf** with the twin reference). SVA cells are the mean of the four tasks; uncertainty = 95 % group bootstrap over held-out groups
  (1,000 replicates, paired across rankings). These intervals cover held-out sampling only; differences below ~0.02 are at the level of
  bf16 batch noise (same masks evaluated in two passes differ by 0.0004-0.016 logits on average).
- **Units**: SVA = expert-positions (dense models: the MLP at a position); the other tasks = role units (an expert or the MLP at the
  changed token or at the final token), exactly the X10 units.
- **Cells** (23, as X10): SVA x 6 models (Qwen3-30B-A3B, Mixtral-8x7B, OLMoE, Qwen3-4B, Mistral-7B, Llama-3.1-8B); CounterFact x 2
  (Qwen3, Mixtral); IOI (l_ioi), binding (l_bind) and e3_e2a x 5 (Qwen3, Mixtral, OLMoE, Qwen3-4B, Mistral-7B).

## 0. Code, data, checks

- `scripts/relp_p11_tests_a1.py` (CPU, `.venv-analysis`): A1 analysis; reads X10's `p10_repair` runs (SVA:
  `results/relp_sva_moe/<model>/paper/<task>/p10_repair/interventions.parquet`; other tasks: `<base>/p10_repair/interventions.parquet` +
  `kr/interventions.parquet`), p10-x1's `p10_kcf`, X6's `p10_naddback` and this agent's X9 runs; loaders and the group bootstrap are
  `relp_moe_p10_metrics_common.Cell` (imported, unchanged). Outputs `results/relp_p11/tests/a1/*.parquet`, table
  `results/tables/relp_moe_p11_tests_cf.md`, figures `results/figures/relp_moe_p11_tests_{curves,paired,drawback,neurons}.png`.
- `scripts/relp_p11_tests_kcf_sva.py` (X9a, SVA): calls p10-x1's runner `scripts/relp_moe_p10_x1_kcf.py` unchanged; its label recorder
  (`relp_moe_p9_run.py addback`) gets the X10 extra score files and a ranking subset appended, so the masks are X10's.
- `scripts/relp_p11_tests_kcf_r3.py` (X9a, other tasks): run3's role-unit masks (`relp_moe_p10_methods_run3.py addback`, copied logic) +
  an 'all' label, evaluated with `moetrace.relp_moe_p10_eval.run_addback_kcf` (p10-x1's driver).
- `scripts/relp_p11_tests_neurons.py` (X9b): neuron scores for relp / relp_nohalf / relp_cf / relp_cf_rw at endpoint B in one reverse
  stream (`relp_moe_p8.multi_backward` on `cf_view`), then the held-out neuron add-back under the four interventions as X6.
- `scripts/relp_p11_tests_v1.py` (V1), `scripts/relp_p11_tests_chain.sh` (detached, resumable chain; job names `p11lo-tests-*`).
- **Checks.** (1) The keep_cf runners rebuild X10's masks exactly: `rankings.json` identical to `p10_repair/rankings.json` for every
  ranking (OLMoE simple and l_ioi, Llama-3.1-8B simple, Qwen3-4B l_ioi). (2) keep_cf of RelP / IG 8 steps / exact on the same masks
  reproduces p10-x1's `p10_kcf`: mean |margin difference| 0.007 logits (OLMoE simple, max 0.89 on one row = a routing near-tie) and
  0.0004 (Llama simple, max 0.055). (3) Neuron level: the RelP neuron scores equal the Phase-7 endpoint-B aggregate (Pearson 0.99995 /
  0.99997, OLMoE / Qwen3-4B simple); RelP-cf's neuron scores summed per expert equal X10's expert-level relp_cf scores (Pearson 0.99998,
  neuron-sum vs expert identity to 3e-7); X6's RelP neuron add-back is reproduced (mean |margin difference| 0.016 logits).

## 1. A1 answer in short

**Does RelP-cf improve faithfulness?** Yes, under both references, wherever the test can see a difference.
- *Twin reference* (rest frozen at the other sentence's values; X9a, all 23 cells): area +0.043 pooled (95 % interval [+0.041, +0.044];
  19 cells better, 4 worse). SVA +0.065 (6 / 6 models); K = 20 +0.20 in 6 / 6 (Qwen3-4B 0.37 -> 0.76, Llama 0.11 -> 0.36, OLMoE 0.07 ->
  0.31, Mistral-7B 0.01 -> 0.19), K = 50 Qwen3 0.12 -> 0.55, Mixtral 0.03 -> 0.34; on SVA RelP-cf's area equals or exceeds IG 2 steps
  in 5 of 6 models (+0.014 pooled). Other tasks +0.035 (13 better / 4 worse): better on e3_e2a in 5 / 5 models (Mixtral 0.08 -> 0.20,
  Qwen3-4B K = 20 0.06 -> 0.39, Mistral-7B 0.00 -> 0.34), Mixtral / Mistral-7B IOI (+0.08 / +0.09), OLMoE / Qwen3-4B binding (+0.07 /
  +0.15); worse on Mistral-7B binding (0.45 -> 0.30; K = 20 1.28 -> 0.05) and Qwen3 binding (0.06 -> 0.03). On the other tasks IG stays
  well ahead (RelP-cf minus IG 2 steps -0.12; binding 0.03-0.34 vs 0.47-0.70).
- *Mean reference* (the RelP paper's keep): SVA +0.046 [+0.040, +0.050] in 6 / 6 models; K = 20 +0.14 in 5 / 6 (Qwen3 0.27 -> 0.47,
  Mixtral 0.05 -> 0.20, Qwen3-4B 0.77 -> 1.02, Mistral-7B 0.31 -> 0.51; Llama 0.43 -> 0.44); in Qwen3 and Mixtral RelP-cf's K = 20 keep
  is the best of all 13 rankings. On the role-unit tasks this test cannot answer: it keeps about 0 for every ranking (areas 0.00-0.07,
  except OLMoE IOI 0.38 and Qwen3 IOI 0.18), because the mean also replaces the positions no role unit covers. (CounterFact is blind
  under the twin reference too, 0.00-0.05: the earlier subject tokens are not units.)

**Does RelP-cf improve completeness?** Not in general; it depends on whether the early units it promotes are necessary. Completeness
area (1 - remaining) +0.020 pooled over 23 cells (11 better, 7 worse); SVA -0.020 (worse in Qwen3 -0.10, OLMoE -0.08, Mistral-7B
-0.06; better in Llama +0.12, Qwen3-4B +0.02; Mixtral -0.01, not significant); other tasks +0.034 (better in Mixtral IOI +0.22,
Mistral-7B IOI +0.21, Qwen3-4B binding +0.12, OLMoE binding +0.06, Mixtral CounterFact +0.04; worse in Mistral-7B binding -0.07,
Qwen3 / OLMoE IOI -0.02). At small K the cost is clearest: remaining after removal at K = 5 is higher with RelP-cf on SVA in 4 of 6
models (Qwen3 0.57 -> 0.77, Mixtral 0.63 -> 0.79, OLMoE 0.43 -> 0.58, Mistral-7B 0.52 -> 0.67) and lower in Qwen3-4B (0.37 -> 0.29)
and Llama (0.39 -> 0.22); by K = 50 RelP-cf is as complete or more (-0.03 pooled, 9 cells better, 5 worse).

**Rescue** (for reference): area +0.081 pooled (17 better, 2 worse), concentrated where the miss is the gate product: SVA in Mixtral
(+0.30), Qwen3-4B (+0.21), Mistral-7B (+0.20), Llama (+0.18); IOI in Mixtral (+0.35) and Mistral-7B (+0.30); e3_e2a in Mixtral
(+0.11). It changes nothing (|difference| <= 0.05) on binding, CounterFact, Qwen3's and OLMoE's IOI / e3_e2a, Qwen3 SVA (+0.02) and
OLMoE SVA (+0.00).

**Combined scores.** Hcf (rescue, twin-reference faithfulness, completeness) +0.059 pooled (18 cells better, 4 worse; SVA +0.074, 6 / 6;
other tasks +0.054); H (mean reference) +0.017 (11 / 2). Best or not significantly worse (95 % paired bootstrap; in brackets within 0.05
of the best, the X10 criterion), out of 23 cells:

| score | RelP | RelP-cf | no half rule | RelP + 2-step interp. | IG 2 steps | IG 8 steps | exact |
|---|---|---|---|---|---|---|---|
| rescue area | 0 (8) | 6 (14) | 3 (12) | 3 (9) | 13 (23) | 10 (23) | 5 (15) |
| faithfulness area, mean ref. | 6 (17) | 12 (21) | 10 (20) | 9 (20) | 8 (22) | 11 (23) | 9 (21) |
| faithfulness area, twin ref. | 0 (4) | 5 (16) | 0 (11) | 0 (11) | 5 (22) | 18 (23) | 0 (4) |
| completeness area | 5 (12) | 2 (11) | 5 (14) | 4 (13) | 6 (17) | 9 (18) | 6 (15) |
| H, mean ref. | 5 (18) | 10 (22) | 10 (21) | 9 (21) | 7 (22) | 10 (23) | 8 (20) |
| Hcf, twin ref. | 0 (6) | 5 (16) | 1 (10) | 2 (9) | 8 (23) | 17 (23) | 0 (6) |

RelP-cf is the best RelP variant on every score except completeness, but it does not reach IG over the inputs outside SVA (Hcf within
0.05 of the best in 16 of 23 cells vs 23 / 23 for IG 2 and 8 steps). The full table with all 12 rankings (gate detached, LXT router split,
RelP + 4-step interpolation, IG 4 steps included) is `relp_moe_p11_tests_cf.md` section 3.

**Why.** RelP-cf's top-ranked unit becomes the layer-0 unit at the changed word wherever the half rule hid it (top-1 in 4 / 4 SVA
tasks of Mixtral (L0E002), Mistral-7B, Llama-3.1-8B and Qwen3-4B, and in Mixtral / Mistral-7B IOI). Alone that unit restores 0.89-0.99
of the difference under the swap (Mistral-7B 0.08-0.49), but it is redundant under mean removal in the Mistral family (remaining after
removing it alone 0.99-1.03: given a neutral value the rest of the network recomputes the number, an OR) and necessary in Llama
(0.05-0.70) and partly in Qwen3-4B (0.62-0.95) (Phase 10 anatomy, p10-metrics 2.1; `relp_moe_p11_tests_cf.md` section 8). So a small
RelP-cf set holds a sufficient but redundant unit in place of a necessary late writer: rescue and faithfulness rise, completeness falls,
except where the early unit is also necessary. Over the 23 task cells where RelP-cf moves early units into its top 5, the change of
remaining after removal at K = 5 follows the redundancy of RelP-cf's top-1 unit (Spearman 0.54, p = 0.008; 0.58 with the change of the
early share as weight). The twin-reference test rewards the same units most strongly: with every other unit at the twin's values, the
number reaches the output only through the set, so a set without the changed-word unit keeps nothing (RelP at K = 20 on SVA: 0.00-0.11
in 5 of 6 models). In Qwen3 the early site is an AND of about eight experts (Phase 10 X8 sub-games); RelP-cf ranks single members first
(L2E115: rescue 0.00 alone, remaining 1.00 alone), so at K = 5 it loses rescue (-0.06) and completeness (+0.20) and gains only once
the coalition is inside the set (K = 20: rescue +0.19, keep +0.20; twin keep K = 50 +0.43).

**No half rule** gets much of the same gain with less completeness cost: rescue area +0.075 (18 better, 1 worse), faithfulness +0.015
(mean) / +0.025 (twin), completeness +0.028 (13 better / 6 worse), remaining at K = 5 -0.048 (9 cells better, 3 worse; SVA -0.02 vs
RelP-cf's +0.07), Hcf +0.039 (21 / 1). Its layer-0 calibration ratio is 0.1-2 (RelP-cf 1.3-15), so it promotes fewer early units into
very small sets; on SVA it is weaker than RelP-cf under the twin reference (K = 20 +0.075 vs +0.20). **RelP-cf + routing weight**
equals RelP-cf within 0.02 everywhere except Mixtral e3_e2a (rescue area 0.70 vs 0.74).

## 2. Per cell (capped log-K areas; RelP -> RelP-cf; in brackets IG 2 steps)

| cell | rescue | faithfulness (mean ref.) | completeness (1 - remaining) | rescue K = 5 | keep K = 20 | remaining K = 5 | remaining K = 20 |
|---|---|---|---|---|---|---|---|
| Qwen3-30B SVA | 0.67 -> 0.69 (0.68) | 0.41 -> 0.45 (0.39) | 0.62 -> 0.52 (0.48) | 0.45 -> 0.39 | 0.27 -> 0.47 | 0.57 -> 0.77 | 0.27 -> 0.45 |
| Mixtral-8x7B SVA | 0.69 -> 0.99 (0.99) | 0.28 -> 0.33 (0.30) | 0.59 -> 0.58 (0.58) | 0.40 -> 0.98 | 0.05 -> 0.20 | 0.63 -> 0.79 | 0.34 -> 0.22 |
| OLMoE SVA | 0.73 -> 0.73 (0.72) | 0.51 -> 0.54 (0.53) | 0.70 -> 0.62 (0.63) | 0.60 -> 0.61 | 0.62 -> 0.68 | 0.43 -> 0.58 | 0.18 -> 0.25 |
| Qwen3-4B SVA | 0.78 -> 1.00 (0.97) | 0.47 -> 0.58 (0.54) | 0.77 -> 0.79 (0.79) | 0.67 -> 0.99 | 0.77 -> 1.02 | 0.37 -> 0.29 | 0.04 -> 0.00 |
| Mistral-7B SVA | 0.73 -> 0.93 (0.93) | 0.40 -> 0.44 (0.45) | 0.69 -> 0.63 (0.62) | 0.54 -> 0.97 | 0.31 -> 0.51 | 0.52 -> 0.67 | 0.15 -> 0.08 |
| Llama-3.1-8B SVA | 0.80 -> 0.98 (0.98) | 0.42 -> 0.44 (0.47) | 0.77 -> 0.88 (0.89) | 0.67 -> 0.97 | 0.43 -> 0.44 | 0.39 -> 0.22 | 0.03 -> 0.03 |
| Qwen3-30B CounterFact | 0.38 -> 0.38 (0.37) | 0.04 -> 0.05 (0.05) | 0.28 -> 0.29 (0.28) | 0.22 -> 0.19 | 0.03 -> 0.03 | 0.88 -> 0.89 | 0.74 -> 0.72 |
| Mixtral-8x7B CounterFact | 0.45 -> 0.47 (0.47) | 0.03 -> 0.05 (0.05) | 0.30 -> 0.34 (0.42) | 0.20 -> 0.22 | 0.00 -> 0.01 | 0.93 -> 0.93 | 0.77 -> 0.62 |
| Qwen3-30B IOI | 0.48 -> 0.49 (0.53) | 0.18 -> 0.18 (0.20) | 0.22 -> 0.20 (0.22) | 0.11 -> 0.11 | 0.22 -> 0.22 | 0.94 -> 0.94 | 0.73 -> 0.75 |
| Mixtral-8x7B IOI | 0.54 -> 0.89 (0.90) | 0.00 -> 0.00 (0.00) | 0.46 -> 0.68 (0.73) | 0.11 -> 0.94 | -0.02 -> -0.06 | 0.90 -> 0.53 | 0.52 -> 0.06 |
| OLMoE IOI | 0.49 -> 0.48 (0.56) | 0.38 -> 0.39 (0.47) | 0.50 -> 0.48 (0.56) | 0.30 -> 0.30 | 0.42 -> 0.53 | 0.61 -> 0.61 | 0.39 -> 0.52 |
| Qwen3-4B IOI | 1.00 -> 1.00 (1.00) | 0.00 -> 0.00 (0.00) | 0.93 -> 0.94 (0.94) | 1.00 -> 1.00 | -0.37 -> -0.37 | 0.08 -> 0.09 | 0.05 -> 0.05 |
| Mistral-7B IOI | 0.67 -> 0.97 (0.97) | 0.00 -> 0.00 (0.00) | 0.58 -> 0.79 (0.84) | 0.26 -> 1.00 | -0.64 -> -0.69 | 0.82 -> 0.36 | 0.11 -> 0.02 |
| Qwen3-30B binding | 0.21 -> 0.21 (0.80) | 0.00 -> 0.00 (0.00) | 0.05 -> 0.05 (0.34) | 0.09 -> 0.08 | 0.00 -> 0.00 | 0.99 -> 0.99 | 0.96 -> 0.95 |
| Mixtral-8x7B binding | 0.46 -> 0.46 (0.97) | 0.00 -> 0.00 (0.00) | 0.33 -> 0.33 (0.70) | 0.15 -> 0.16 | 0.00 -> 0.00 | 0.92 -> 0.91 | 0.83 -> 0.83 |
| OLMoE binding | 0.33 -> 0.38 (0.55) | 0.00 -> 0.01 (0.00) | 0.25 -> 0.31 (0.39) | 0.16 -> 0.16 | 0.01 -> 0.01 | 0.93 -> 0.93 | 0.67 -> 0.65 |
| Qwen3-4B binding | 0.54 -> 0.58 (1.00) | 0.00 -> 0.00 (0.00) | 0.38 -> 0.50 (0.98) | 0.36 -> 0.36 | 0.00 -> 0.00 | 0.75 -> 0.75 | 0.50 -> 0.52 |
| Mistral-7B binding | 0.61 -> 0.60 (0.99) | 0.01 -> 0.01 (0.01) | 0.55 -> 0.48 (0.76) | 0.23 -> 0.23 | 0.01 -> 0.00 | 0.85 -> 0.85 | 0.11 -> 0.52 |
| Qwen3-30B e3_e2a | 0.47 -> 0.48 (0.45) | 0.01 -> 0.02 (0.01) | 0.43 -> 0.42 (0.21) | 0.30 -> 0.30 | 0.00 -> 0.01 | 0.73 -> 0.74 | 0.53 -> 0.53 |
| Mixtral-8x7B e3_e2a | 0.63 -> 0.74 (0.92) | 0.01 -> 0.02 (0.01) | 0.55 -> 0.55 (0.45) | 0.44 -> 0.67 | 0.00 -> 0.00 | 0.66 -> 0.71 | 0.36 -> 0.36 |
| OLMoE e3_e2a | 0.64 -> 0.64 (0.60) | 0.04 -> 0.05 (0.05) | 0.59 -> 0.59 (0.52) | 0.46 -> 0.47 | 0.02 -> 0.02 | 0.60 -> 0.58 | 0.31 -> 0.31 |
| Qwen3-4B e3_e2a | 0.79 -> 0.80 (1.00) | 0.01 -> 0.01 (0.01) | 0.74 -> 0.75 (0.82) | 0.68 -> 0.68 | 0.00 -> 0.01 | 0.40 -> 0.40 | 0.07 -> 0.07 |
| Mistral-7B e3_e2a | 0.73 -> 0.77 (0.97) | 0.06 -> 0.07 (0.06) | 0.68 -> 0.70 (0.69) | 0.57 -> 0.59 | 0.00 -> 0.03 | 0.53 -> 0.51 | 0.17 -> 0.06 |
Twin-reference faithfulness (X9a) and Hcf (RelP -> RelP-cf; in brackets IG 2 steps):

| cell | faithfulness area, twin ref. | keep_cf K = 20 | keep_cf K = 50 | Hcf |
|---|---|---|---|---|
| Qwen3-30B SVA | 0.18 -> 0.28 (0.24) | 0.01 -> 0.12 | 0.12 -> 0.55 | 0.35 -> 0.42 (0.39) |
| Mixtral-8x7B SVA | 0.14 -> 0.22 (0.21) | 0.00 -> 0.02 | 0.03 -> 0.34 | 0.29 -> 0.40 (0.39) |
| OLMoE SVA | 0.31 -> 0.37 (0.36) | 0.07 -> 0.31 | 0.68 -> 0.77 | 0.50 -> 0.53 (0.52) |
| Qwen3-4B SVA | 0.41 -> 0.49 (0.45) | 0.37 -> 0.76 | 1.18 -> 1.17 | 0.59 -> 0.69 (0.67) |
| Mistral-7B SVA | 0.34 -> 0.37 (0.37) | 0.01 -> 0.19 | 0.96 -> 0.95 | 0.52 -> 0.56 (0.56) |
| Llama-3.1-8B SVA | 0.37 -> 0.42 (0.43) | 0.11 -> 0.36 | 1.01 -> 1.01 | 0.57 -> 0.66 (0.67) |
| Qwen3-30B CounterFact | 0.00 -> 0.01 (0.00) | 0.00 -> 0.00 | 0.00 -> 0.00 | 0.01 -> 0.02 (0.01) |
| Mixtral-8x7B CounterFact | 0.03 -> 0.05 (0.04) | 0.00 -> 0.00 | 0.00 -> 0.03 | 0.08 -> 0.12 (0.11) |
| Qwen3-30B IOI | 0.66 -> 0.66 (0.65) | 0.85 -> 0.86 | 1.01 -> 1.08 | 0.37 -> 0.35 (0.37) |
| Mixtral-8x7B IOI | 0.29 -> 0.37 (0.41) | 0.01 -> 0.14 | 0.61 -> 0.92 | 0.40 -> 0.57 (0.61) |
| OLMoE IOI | 0.66 -> 0.65 (0.70) | 1.07 -> 0.92 | 1.33 -> 1.33 | 0.54 -> 0.53 (0.60) |
| Qwen3-4B IOI | 0.59 -> 0.59 (0.65) | 0.92 -> 0.92 | 1.09 -> 1.10 | 0.80 -> 0.80 (0.83) |
| Mistral-7B IOI | 0.42 -> 0.51 (0.53) | 0.54 -> 0.83 | 1.12 -> 1.17 | 0.54 -> 0.70 (0.73) |
| Qwen3-30B binding | 0.06 -> 0.03 (0.57) | 0.00 -> 0.00 | 0.02 -> 0.02 | 0.07 -> 0.05 (0.50) |
| Mixtral-8x7B binding | 0.20 -> 0.20 (0.47) | 0.00 -> 0.00 | 0.01 -> 0.03 | 0.29 -> 0.30 (0.65) |
| OLMoE binding | 0.25 -> 0.32 (0.67) | 0.10 -> 0.10 | 0.40 -> 0.61 | 0.27 -> 0.33 (0.51) |
| Qwen3-4B binding | 0.19 -> 0.34 (0.70) | 0.00 -> 0.00 | 0.01 -> 1.71 | 0.30 -> 0.45 (0.87) |
| Mistral-7B binding | 0.45 -> 0.30 (0.62) | 1.28 -> 0.05 | 1.66 -> 1.71 | 0.53 -> 0.43 (0.76) |
| Qwen3-30B e3_e2a | 0.00 -> 0.04 (0.05) | 0.00 -> 0.00 | 0.00 -> 0.01 | 0.01 -> 0.10 (0.11) |
| Mixtral-8x7B e3_e2a | 0.08 -> 0.20 (0.21) | 0.00 -> 0.01 | 0.01 -> 0.05 | 0.18 -> 0.37 (0.38) |
| OLMoE e3_e2a | 0.15 -> 0.24 (0.26) | 0.07 -> 0.09 | 0.15 -> 0.37 | 0.30 -> 0.40 (0.40) |
| Qwen3-4B e3_e2a | 0.35 -> 0.40 (0.44) | 0.06 -> 0.39 | 1.35 -> 1.30 | 0.55 -> 0.59 (0.67) |
| Mistral-7B e3_e2a | 0.34 -> 0.39 (0.41) | 0.00 -> 0.34 | 1.21 -> 1.21 | 0.52 -> 0.57 (0.61) |

(keep_cf above 1 = the kept set pushes the margin beyond the A sentence's: overshoot; the areas cap the curves at 1.)

![RelP-cf minus RelP per cell](../figures/relp_moe_p11_tests_paired.png)

![curves](../figures/relp_moe_p11_tests_curves.png)

- RelP-cf reaches IG's rescue (within 0.02 of IG 2 steps) on SVA in all six models and on Mixtral / Mistral-7B IOI; it stays far below
  IG on binding (0.21-0.60 vs 0.55-1.00) and on Mixtral e3_e2a (0.74 vs 0.92).
- Faithfulness with the mean reference: RelP-cf >= IG 2 steps on SVA in Qwen3 (+0.06), Mixtral (+0.03), OLMoE (+0.01), Qwen3-4B
  (+0.04); below in Mistral-7B (-0.01) and Llama (-0.03).
- Completeness: RelP-cf and IG 2 steps share the small-K cost on SVA (remaining at K = 5, MoE mean 0.71 and 0.75 vs RelP 0.54);
  IG is much more complete than every RelP variant on binding (remaining at K = 5 0.46 vs 0.89).

## 3. Where RelP's miss shows and where it is hidden (RelP minus IG over the inputs, 8 steps)

![drawback](../figures/relp_moe_p11_tests_drawback.png)

Mean over the cells of a group; rescue and faithfulness: negative = RelP worse; remaining after removal: positive = RelP worse
(`relp_moe_p11_tests_cf.md` section 5 has the 95 % intervals and the counts of cells significantly below / above).

| test | K | SVA, MoE (3) | SVA, dense (3) | CounterFact (2) | IOI (5) | binding (5) | e3_e2a (5) |
|---|---|---|---|---|---|---|---|
| rescue | 1 | -0.19 | -0.53 | +0.01 | -0.15 | -0.43 | -0.29 |
| rescue | 5 | -0.15 | -0.35 | +0.04 | -0.34 | -0.61 | -0.22 |
| rescue | 20 | -0.09 | -0.01 | -0.02 | -0.05 | -0.46 | -0.07 |
| rescue | 200 | +0.00 | +0.00 | -0.01 | -0.01 | -0.12 | -0.03 |
| faithfulness, mean ref. | 20 | -0.07 | -0.24 | -0.01 | -0.16 | +0.00 | -0.01 |
| faithfulness, mean ref. | 50 | -0.06 | +0.02 | -0.05 | -0.13 | -0.00 | -0.01 |
| faithfulness, mean ref. | 200 | +0.01 | +0.00 | -0.01 | -0.11 | +0.00 | +0.00 |
| faithfulness, twin ref. | 5 | -0.01 | -0.02 | +0.00 | -0.07 | -0.29 | -0.01 |
| faithfulness, twin ref. | 20 | -0.11 | -0.29 | -0.00 | -0.18 | -1.07 | -0.19 |
| faithfulness, twin ref. | 50 | -0.24 | +0.01 | -0.02 | -0.21 | -1.29 | -0.10 |
| faithfulness, twin ref. | 200 | +0.01 | +0.00 | -0.01 | -0.06 | -0.40 | -0.12 |
| remaining after removal | 1 | -0.14 | +0.11 | +0.01 | +0.03 | +0.17 | +0.01 |
| remaining after removal | 5 | -0.11 | +0.04 | +0.03 | +0.24 | +0.46 | -0.03 |
| remaining after removal | 20 | -0.03 | +0.04 | +0.18 | +0.11 | +0.37 | -0.01 |
| remaining after removal | 200 | +0.00 | -0.00 | +0.02 | +0.03 | +0.18 | -0.01 |

(Binding under the twin reference: IG's sets overshoot, keep_cf 1.0-1.8 at K = 20, while every RelP variant keeps ~0 in 4 of 5 models.)

**Statement of the drawback.** RelP under-ranks units whose effect on the output is strongly nonlinear in the input difference: the
unit at the changed word in the first layers (Mixtral's L0E002, the dense layer-0 MLPs, Qwen3's coalition of early experts), the
subject-token route in IOI, the binding token. The miss is a property of the ranking; whether a test reveals it depends on the test, K and
task:
- It **shows** where a test rewards a small set that must contain such a unit. Rescue at K <= 20: RelP minus IG 8 steps at K = 5 -0.32
  pooled, worse in 15 of 23 cells (SVA dense -0.35, binding -0.61, IOI -0.34, e3_e2a -0.22). Twin-reference faithfulness at K = 5-50
  (K = 20: -0.36 pooled, worse in 23 / 23 cells; SVA -0.20, binding -1.07), because with the twin everywhere else the number reaches
  the output only through the set. Mean-reference faithfulness at K = 20 on SVA (dense -0.24, MoE -0.07) and on IOI (-0.16). At neuron
  level: rescue and mean-reference faithfulness at <= 50 neurons (section 4).
- It is **hidden** in mean-reference faithfulness at large K: SVA at K = 200 +0.004 [+0.001, +0.009] (MoE +0.01, dense +0.00), and at
  neuron level at 200 neurons -0.01 [-0.02, +0.01] against EAP-IG (RelP above in 4 of 6 models, below in 2; section 4). Once a set
  holds a path through most layers, the late writers that RelP ranks well carry that test, and the early unit is redundant under a
  neutral replacement (an OR with the embedding in the Mistral family). This is the regime of Arora et al.'s mean-ablation circuits of
  about 200 neurons, so their test cannot show the miss. It is also hidden on CounterFact under both references (role units leave the
  earlier subject tokens uncovered; every ranking keeps ~0).
- It is **reversed** in SVA completeness at small K (RelP more complete than IG: remaining at K = 1 / 5 -0.14 / -0.11 in the MoE models),
  because the units RelP misses are sufficient but redundant and the late writers it ranks first are necessary. Completeness shows the miss
  only where the missed unit is also necessary: IOI (+0.24 at K = 5), binding (+0.46), CounterFact at K = 20 (+0.18), the dense models'
  SVA at K = 1 (+0.11; Llama's necessary layer-0 MLP).
- Precision is not the cause (V1, section 5): the ratio is the same in fp32.

## 4. Neuron level (X6 + X9b)

X6 (Phase 10) already shows the same split at Arora et al.'s granularity (SVA, mean of the four tasks; RelP vs IG over the inputs,
standard form (EAP-IG)): rescue at 10 neurons Mixtral 0.24 vs 0.58, Mistral-7B 0.38 vs 0.74, Llama 0.38 vs 0.83; mean-reference keep at
50 neurons Qwen3 0.30 vs 0.56, Qwen3-4B 0.14 vs 0.72, Mistral-7B 0.51 vs 0.78; but at 200 neurons RelP's keep equals or exceeds IG's in
Qwen3 (1.15 vs 1.14), OLMoE (1.67 vs 1.60), Mistral-7B (1.59 vs 1.50), Llama (1.47 vs 1.43), slightly below in Qwen3-4B (1.63 vs 1.78),
below in Mixtral (0.58 vs 0.70); completeness at 200 neurons is the same for all methods (remaining 0.00-0.24).

RelP-cf at neuron level (X9b; 24 task cells, 0 failures, chain done 2026-12-14 09:03Z; full tables in `relp_moe_p11_tests_cf.md`
section 6; this paragraph written by the coordinator from that table because the agent's session ended before it could):
- RelP-cf minus RelP, pooled over the six models (models significantly above / below): rescue K = 10 / 50 / 200 +0.17 / +0.15 / +0.03
  (3-5 / 0-2 of 6); mean-reference faithfulness K = 50 +0.22 (5 / 1) but K = 200 -0.13 (2 / 4) and K = 1000 -0.16 (0 / 6); remaining
  after removal K = 10 / 50 +0.15 / +0.05 (worse in 5 / 0 of 6), equal from K = 200.
- By model: the gain at K = 50 is largest where an early site exists and the half rule hid it (faithfulness Qwen3-4B +0.80, Qwen3 +0.27,
  Mistral-7B +0.18, Mixtral +0.14, OLMoE +0.12); Llama-3.1-8B is the exception, worse at every K (faithfulness K = 50 -0.17, K = 200
  -0.42; rescue unchanged), matching the result in Arora et al.'s own pipeline (`relp_moe_p11_arora.md`).
- Against IG over the inputs (EAP-IG): RelP-cf ties on rescue (within 0.01 at every K) but trails on faithfulness at large K (-0.14 at
  K = 200) and on small-K completeness (+0.07 at K = 10).
- No half rule: rescue +0.09 and faithfulness +0.18 at K = 50 (6 / 0), about neutral at K = 200 (+0.02) and completeness unchanged; at
  neuron level it is the safer change.
- Reading: at neuron granularity RelP-cf's uncalibrated scores (layer-0 sums 1.3-15x the exact effect) pull early and middle-layer
  neurons into the set; this helps up to K ~ 50 and costs faithfulness once the late writers are needed (K >= 200), the regime of Arora
  et al.'s "~200 neurons" headline.

![neurons](../figures/relp_moe_p11_tests_neurons.png)

## 5. V1: is the early-site miss numerics? No.

Qwen3-4B-Base (dense), all 300 discovery pairs per SVA task, the same layer-streaming engine in bf16 and fp32 (`scripts/relp_p11_tests_v1.py`,
`results/relp_p11/tests/v1/qwen3_4b/`). RelP's summed endpoint-B score at layer 0 and the changed token, over the exact effect of patching
the whole layer-0 MLP output at that token (ratio of means):

| task | exact layer-0 effect (logits, bf16 / fp32) | RelP ratio bf16 | RelP ratio fp32 | plain gradient bf16 / fp32 | RelP-cf bf16 / fp32 |
|---|---|---|---|---|---|
| simple | 10.37 / 10.38 | 0.0183 | 0.0183 | 0.023 / 0.023 | 0.34 / 0.34 |
| nounpp | 6.86 / 6.84 | 0.0147 | 0.0146 | 0.009 / 0.009 | 0.35 / 0.35 |
| rc | 5.80 / 5.78 | 0.0168 | 0.0168 | 0.018 / 0.018 | 0.31 / 0.31 |
| within_rc | 8.34 / 8.34 | 0.0169 | 0.0168 | 0.013 / 0.013 | 0.32 / 0.32 |

- Per pair, the bf16 and fp32 RelP layer-0 scores agree at Pearson 0.9998 (mean |difference| 0.002 logits on a mean of 0.15); the exact
  effects at 0.9998 (0.04 logits on 7.8).
- The fp32 engine matches transformers' own fp32 forward to <= 9e-5 logits on the first 20 pairs per task (bf16: <= 0.20, transformers'
  default attention kernel vs our eager reference).
- RelP sees 1.5-1.8 % of the layer-0 effect in both precisions (X10's bf16 value for Qwen3-4B: 1.5-1.8 %). The miss is linearisation (the
  half rule and the frozen nonlinearities), not bf16 rounding.
- **Mistral-7B** (second dense model; `results/relp_p11/tests/v1/mistral7b/`; no transformers check, its fp32 weights do not fit the
  GPU): RelP ratio fp32 / bf16 simple 0.031 / 0.031, nounpp 0.050 / 0.050, rc 0.061 / 0.061, within_rc 0.219 / 0.222 (there the exact
  layer-0 effect is only 0.62 logits); per-pair Pearson bf16 vs fp32 0.9998 for RelP, 0.9996 for the exact effect; RelP-cf 5.8-8.6 (41
  on within_rc) in both precisions. The same values as X10's bf16 diagnostic (0.031-0.221).

## 6. Run status

- A1: done on the Phase-10 data (2026-12-13); re-run automatically by the X9 chain when keep_cf and the neuron runs land.
- X9 chain (`scripts/relp_p11_tests_chain.sh`, log `logs/relp_p11_tests_chain.log`, job log `logs/relp_p11_tests_jobs.log`): started
  2026-12-13 21:01Z; (a) keep_cf for 24 SVA task cells + 17 other cells, (b) neuron scores + add-back for 24 SVA task cells.
- V1: Qwen3-4B done (178 s); Mistral-7B queued.

## 7. Caveats

- Intervals cover held-out sampling with the rankings fixed (discovery pairs not resampled) and not bf16 batch noise; many differences
  are "significant" but below ~0.02, which we do not interpret.
- Dense models have one unit per (layer, position) slot, so the matched random set equals RelP's own set; random rows are omitted there.
- Role units leave positions uncovered, so mean-reference faithfulness on the non-SVA tasks is capped near 0 (p10-metrics 6.1); use the
  twin reference there.
- On the role-unit runs no 'all' label exists for rescue / keep / remove, so K = 100 / 200 take the largest measured budget in the dense
  models (64-72 role units); the same for every ranking of a cell.
- The why-analysis uses the top-1 units' single-unit tests and the Phase-10 anatomy; it does not patch the early and late parts of a
  RelP-cf set separately.
