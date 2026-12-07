# Phase 9: IG as a baseline, two more MoE models, an expert specialization map, dense vs sparse circuits

Plan and live status: `docs/relp_moe_phase9_plan.md` (the team's feedback F1-F14 is mapped there). Builds on Phase 7
(`results/sections/relp_moe_sva.md`) and Phase 8 (`results/sections/relp_moe_p8.md`). **Complete (2026-11-18 to 11-20; 54.3 GPU-h).**

**Provisional framing (user, 2026-11-18).**
- Main line:
  1. RelP ported to MoE with a frozen router selects the same late experts as exhaustive patching, cheaply.
  2. It misses early-layer information that travels through later routing or through large single-expert writes; interpolation (IG)
     recovers it.
  3. The cheap method, with patching to verify its nominees, maps expert roles across many tasks, down to neurons, and against dense models.
- Primary criterion: grouped held-out rescue (patching measures the effect of each method's top-K set on held-out pairs); list overlap
  with exhaustive single patches is secondary, because single exact patches have a bf16 / routing noise floor (Phase 8, section 2.4).

## Summary

1. **IG over the inputs is the best selector of units, in every model and on 16 tasks** (held-out grouped rescue, the primary criterion).
   - SVA, K = 20 (mean of 4 tasks): Qwen3 0.96 vs RelP 0.79 and exhaustive single patches 0.79; Mixtral-8x22B 0.99 vs 0.64 / 0.66;
     OLMoE 0.94 vs 0.89 / 0.89; Mixtral-8x7B 0.99 vs 0.94 / 0.98.
   - 31 cells of the other tasks: IG beats RelP in 24 and loses in 3; beats the exhaustive list in 22 and loses in 3.
2. **The interpolation is what recovers the early site.** In the four models with a large early site (Qwen3-30B-A3B, Mixtral-8x7B,
   Mixtral-8x22B, dense Qwen3-4B), single-point methods give 0-6 % of the exact layer 0-2 effect at the changed token (RelP 3-6 %), in MoE
   and dense models alike. The 8-step path with the router frozen already gives 0.68-1.50, IG 0.74-1.53; RelP's rules on the same path give
   0.10-0.22. (Mistral-7B's and OLMoE's early sites are small, so their ratios are not comparable.)
3. **Exhaustive single patches are a weak reference.** In bf16 they carry a noise floor (Qwen3-30B-A3B 0.20 logits, three times its dense
   sibling; in fp32 it vanishes, x30,000), and they miss early effects spread over several experts (Mixtral-8x22B: layer 0 carries 4.7-9.1
   logits, no single expert more than 1.35). Nominate-then-patch adds nothing over RelP.
4. **Rank by sign.** Retrieval tasks have experts that write against the answer; the protocol's |value| order puts them first and drives
   the RelP curve below zero in 11 cells.
5. **Model differences.** OLMoE has no early site (RelP = exact = IG); Mixtral-8x22B spreads it over a fixed expert plus a number-dependent
   second slot (routing carries information at layer 0); 8x7B puts it in one expert; dense Qwen3-4B in its layer-0 MLP.
6. **Expert map.** RelP's task map equals the exact one where no early site dominates (r 0.992 Qwen3, 0.995 OLMoE). Late experts
   specialise by task family (Qwen3: SVA L41E036, facts L44E069, entity -> attribute L43E081 / L41E117, attribute -> entity L37E032,
   antonym L41E090), with a generalist (L44E116) and a family of experts that write against the answer in retrieval tasks.
7. **Dense vs MoE.** The MoE models need more neurons per task (1.5-4.8x Qwen3-4B, 2.4-3.6x Mistral-7B on SVA) but their top neurons are
   more task-specific (cross-task Jaccard 0.010-0.017 vs 0.027-0.041).
8. **Numbers behind the team's questions** are in sections 1 (rc, L0E002, IG naming, AUC), 2 (IG), 3 (models), 4 (map, neurons, dense);
   predictions in section 5; the recommended main line and criterion in section 6.

## 1. Answers that need no new runs (step 1)

### 1.1 Why rc looks noisier in the four-task scatter (F1)

`results/tables/relp_moe_p9_rc.md`. rc is not less stable; its scatter holds five times as many points, almost all of them weak.

| Qwen3 | positions with units | units | units whose exact mean differs from 0 (> 2 SE) | paired difference (logits) | top-20 / top-100 overlap, RelP vs exact |
|---|---|---|---|---|---|
| simple (subject = last word) | 1 | 1,550 | 46 % | 10.5 | 1.00 / 0.50 |
| within_rc | 1 | 1,801 | 13 % | 8.5 | 0.95 / 0.80 |
| nounpp | 4 | 6,408 | 9 % | 7.7 | 1.00 / 0.60 |
| rc (subject followed by a relative clause) | 5 | 7,743 | 5 % | 7.0 | 0.90 / 0.66 |

- **Size.** The number of units grows with the number of positions between the changed word and the final token (rc: 5). The extra
  units sit at the in-between positions and are mostly weak.
- **Signal.** rc also has the smallest paired difference, while the noise of a single patch does not shrink.
- **Grey points** are units whose exact mean cannot be told from 0. They measure exact patching's noise, not RelP's.
- **Top of the lists.** Among the top 50, rc agrees as well as the other tasks. Mixtral shows the same order (rc 28 % of units
  non-zero, simple 90 %).

### 1.2 Why Mixtral's L0E002 matters on SVA and not on CounterFact or two-hop (F14)

`results/tables/relp_moe_p9_l0.md`. L0E002 is not an agreement expert. It is the layer-0 expert that Mixtral's router assigns to the
subject nouns of the SVA templates.

| task | pairs in which L0E002 is routed | routed in both runs | exact effect of L0E002 at the last subject token | the other layer-0 experts |
|---|---|---|---|---|
| SVA simple / nounpp / rc / within_rc | 100 % | 100 % | 9.9 / 7.6 / 5.8 / 7.5 | each within ±0.03 |
| CounterFact | 48 % (96 / 201) | - | 0.41 | E1 0.60 (124 pairs), E3 0.36, E4 0.24, E7 0.21 |
| two-hop | 73 % (218 / 300) | - | 1.14 | E1 0.35, E7 0.21, E3 0.19 |

- **SVA.** The singular and plural forms of every subject noun go to E002 in both runs, so swapping E002's output swaps the
  noun's number information. One expert restores the whole difference.
- **CounterFact and two-hop.** The subject tokens are names and city pieces, and layer 0 spreads them over several experts. The early
  site is still large (layers 0-2 at the last subject token: 8.4 and 15.3 logits), but it is shared by many experts.
- **Reading.** Layer-0 experts specialise by token type, not by task. With 8 experts and top-2, all common nouns of the SVA templates land
  on one expert.

### 1.3 Names: the "8-step path gradient" is IG over the inputs (F5, F6)

Two Phase-8 path variants were easy to confuse:
- **"Gradient through the routing weights, 8-step path"** is integrated gradients with the input embeddings interpolated (Hanna et
  al. 2024's EAP-IG-inputs; MIB's AP-IG-inputs), applied to MoE expert outputs.
  - It differs from the standard form only in how the path is summed. Ours sums the increments of each unit's activation times the
    trapezoid gradient (a path integral that adds up exactly over a layer). The standard form multiplies the total difference by the
    mean gradient. Both forms are computed from Phase 9 on (step 2).
  - From here on it is called **IG (inputs)**.
- **"RelP, 8-step path"** keeps RelP's four rules and adds the interpolation.
- **IG (activations)** (Marks et al. 2024; MIB's AP-IG-activations) interpolates each layer's own activations instead of the input. It is
  added in step 2.
  - Marks et al. report the same failure we see: attribution patching underestimates layer-0 MLP and early residual nodes, and IG
    fixes it.
  - On MIB, IG-inputs with counterfactual inputs is the best circuit-localisation method overall.

### 1.4 One number per curve: area under the held-out rescue curve (F13)

`results/tables/relp_moe_p9_auc.md` (`scripts/relp_moe_p9_auc.py`). AUC is the area under rescue(K) over log K, K = 1-200 units,
normalised so that 1 means the whole difference is restored from the first unit on. MIB's integrated circuit performance uses the
same idea.

| mean over cells (SVA + CounterFact + two-hop) | RelP | exact patching | IG (inputs)* | plain gradient | Lu's order | random |
|---|---|---|---|---|---|---|
| Qwen3 | 0.646 | 0.630 | 0.654 | 0.620 | 0.460 | 0.108 |
| Mixtral | 0.645 | 0.850 | 0.787 | 0.608 | 0.330 | 0.404 |

\* IG exists on 4 of the 6 cells so far (SVA simple and nounpp, CounterFact, two-hop); step 2 completes it.

- **Mixtral.** Exact patching leads because of L0E002 at K = 1, and IG recovers most of that lead.
- **Qwen3.** RelP, exact patching and IG are within 0.03 of each other.
- **Random is high in Mixtral** (8 experts per layer, so random sets often contain L0E002).

## 2. IG baselines (step 2)

Tables: `results/tables/relp_moe_p9_ig.md` (methods vs exact, per task), `results/tables/relp_moe_p9_addback.md` (held-out add-back
under every ranking), `results/tables/relp_moe_p9_auc.md`. Figures: `relp_moe_p9_early_recovery.png`, `relp_moe_p9_rescue_curves.png`.

### 2.1 The early subject site: interpolation recovers what single-point methods miss (F4, F5, F11)

![early recovery](../figures/relp_moe_p9_early_recovery.png)

Sum of a method's scores over layers 0-2 at the changed token, divided by the exact whole-layer patch effect there (mean of the four
SVA tasks, range in brackets):

| method | Qwen3-30B-A3B | Mixtral-8x7B | Mixtral-8x22B | Qwen3-4B (dense) |
|---|---|---|---|---|
| plain gradient, one point | 0.02 | 0.00 | 0.01 | 0.02 |
| RelP, one point | 0.06 | 0.04 | 0.03 | 0.03 |
| RelP, 8-step path | 0.22 | 0.14 | 0.10 | 0.13 |
| plain gradient, 8-step path, router frozen | 0.68 (0.40-1.00) | 1.22 | 1.04 | 1.50 |
| IG over the inputs, standard form (EAP-IG) | 0.78 (0.35-1.08) | 0.74 | 0.75 | 0.97 |
| IG over the inputs, path-integral form | 1.53 (0.71-2.09) | 1.28 | 1.11 | 1.50 |
| IG over the activations (Marks et al.; 60 pairs, simple + nounpp) | 0.46 | 1.25 | - | - |

> **Caveat (added 2026-11-24, Phase 10 A11; logged 2026-11-23 17:30Z).** The ratios in this table divide a method's scores summed over
> layers 0-2 at the changed token by the sum of the three whole-layer patches there. That mixes layers: the whole-layer patches at layers
> 1-2 are small (mean 0.07-0.70 logits) while the path methods put 1.6-7.2 logits there (the same early signal relayed and counted again
> in each layer), so the 0.68-1.53 above are not "fraction of the early site recovered", and "the path-integral form overshoots" is not a
> general result. The clean comparison is per layer and per unit (`scripts/relp_moe_p10_rules.py` / `results/tables/relp_moe_p10_rules.md`,
> recomputed from `cmp_units.parquet`; ratio of 4-task means):
>
> | layer 0 only: score / exact whole-layer patch | Qwen3-30B-A3B | Mixtral-8x7B | Mixtral-8x22B | Qwen3-4B (dense) | Mistral-7B (dense) |
> |---|---|---|---|---|---|
> | exact whole-layer-0 patch (logits) | 4.98 | 7.82 | 6.40 | 7.84 | 2.64 |
> | RelP, one point | 0.03 | 0.02 | 0.02 | 0.02 | 0.05 |
> | plain gradient, one point | 0.01 | 0.00 | 0.00 | 0.02 | 0.02 |
> | RelP, 8-step path | 0.08 | 0.06 | 0.06 | 0.07 | 0.20 |
> | plain gradient, 8-step path, router frozen | 0.29 | 0.62 | 0.51 | 0.92 | 1.82 |
> | IG over the inputs, standard form | 0.50 | 0.50 | 0.47 | 0.77 | 1.40 |
> | IG over the inputs, path-integral form | 0.72 | 0.65 | 0.54 | 0.92 | 1.82 |
> | IG over the activations (simple + nounpp) | 0.55 | 1.39 | - | - | - |
>
> Per unit, the strongest early unit: Mixtral L0E002 IG 4.60 vs single patch 7.68 (0.60); Qwen3 L2E115 IG 1.95 vs single patch 0.06
> (about 30x: a unit that matters only jointly). Mistral-7B's ratio above 1 reflects its small layer-0 effect (2.64 logits; its early
> site is spread over the embedding and the layer 0-2 MLPs). The qualitative reading of this section (single-point methods miss the
> layer-0 site; interpolation recovers most of it; RelP's rules damp it) is unchanged.

- **Single-point methods miss the site in every model, dense included.** RelP gives 3-6 % of the exact effect, the plain gradient 0-2 %.
  The dense Qwen3-4B behaves like the MoE models: its layer-0 MLP at the subject alone restores 10.4 of the 10.5-logit difference
  (simple), and RelP assigns it 3 %.
- **The interpolation is what recovers it.**
  - The 8-step path with the router held frozen already gives 0.68-1.50, without any gradient through the routing.
  - Letting the gradient through the routing weights adds the rest in Qwen3 (path-integral form 1.53).
  - RelP's own rules damp the gain: RelP on the same path gives only 0.10-0.22, because the half rule and the frozen SiLU gates keep the
    early scores small at every point of the path.
- **Built-in check:** in the dense model there is no router, so the frozen-router path and IG are the same computation; they agree
  exactly (1.50 and 1.50).
- **The two IG forms differ.** The path-integral form (increments of each unit along the path) overshoots (1.1-1.5); the standard form
  (total difference times the mean gradient) stays near or below 1 (0.74-0.97). For a ranking both work (2.4).
- **IG over the activations** (each layer's own MoE output interpolated, later layers natural) sits between RelP and IG over the inputs
  in Qwen3 (0.46) and matches IG in Mixtral-8x7B (1.25, i.e. it finds L0E002).

### 2.2 Step count and convergence

- IG over the inputs with 8, 16 and 32 steps (Qwen3, simple and nounpp): unit-level Pearson 0.97 / 0.99 (8 vs 16) and 0.96 / 0.99
  (16 vs 32). The early-site share still moves from 8 to 16 steps on simple (1.34 to 1.99; 32 steps 1.88), where the decision is close
  to a step function of the subject embedding; 8 steps are enough for a ranking, not for exact early-site magnitudes.
- IG over the activations: completeness (sum over a layer's experts vs the exact whole-layer patch, Pearson over pair x layer) is
  0.99 / 0.99 in OLMoE with 10 steps but only 0.56 / 0.74 in Qwen3 with 5 steps (`relp_moe_p9_ig.md`).

### 2.3 Agreement with exhaustive single patches (secondary criterion)

| top-20 overlap with exact (mean of 4 SVA tasks) | RelP | plain gradient | frozen-router path | IG standard | IG path integral |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 0.96 | 0.90 | 0.59 | 0.56 | 0.34 |
| Mixtral-8x7B | 0.89 | 0.90 | 0.34 | 0.51 | 0.34 |
| Mixtral-8x22B | 0.86 | 0.94 | 0.24 | 0.44 | 0.22 |
| OLMoE-1B-7B | 0.92 | 0.95 | 0.61 | 0.68 | 0.56 |
| Qwen3-4B (dense) | 0.94 | 0.91 | 0.75 | 0.79 | 0.75 |

- RelP's list agrees best with exhaustive single patches; IG's list agrees least. Late final-position experts agree under every method
  (last-8-layer Pearson 0.96-0.997).
- The difference is the early units: IG puts many early subject-site experts in its top 20 that single patches rate low because each of
  them alone does little (2.4, 3.4).

### 2.4 Held-out rescue under every ranking (primary criterion)

![rescue curves](../figures/relp_moe_p9_rescue_curves.png)

Share of the paired difference restored on validation + test pairs when only the K selected expert-positions carry the clean run
(mean of the four SVA tasks):

| K = 20 (K = 5 in brackets) | RelP | exact (single patches) | IG inputs | interpolation only, router frozen | IG activations* | RelP top 50 re-ranked by patching | Lu's order | random |
|---|---|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 0.79 (0.45) | 0.79 (0.45) | **0.96** (0.38) | 0.89 | 0.78 | 0.79 | 0.50 | 0.12 |
| Mixtral-8x7B | 0.94 (0.40) | 0.98 (0.97) | **0.99** (0.97) | 0.99 | 1.00 | 0.98 | 0.70 | 0.31 |
| Mixtral-8x22B | 0.64 (0.33) | 0.66 (0.39) | **0.99** (0.53) | 0.99 | - | 0.66 | 0.57 | 0.32 |
| OLMoE-1B-7B | 0.89 (0.60) | 0.89 (0.62) | **0.94** (0.55) | 0.93 | 0.90 | 0.89 | 0.34 | 0.15 |
| Qwen3-4B (dense) | 1.00 (0.55) | 1.00 (0.99) | 1.00 (0.99) | 1.00 | - | 1.00 | 0.87 | - |

\* IG activations: simple and nounpp only (Qwen3, Mixtral-8x7B); all four tasks in OLMoE.

- **IG over the inputs is the best selector in every model at K = 20.** The gain over RelP is largest where an early site exists and
  is spread over several units (Mixtral-8x22B +0.35, Qwen3 +0.17); in OLMoE, which has no early site (3.1), the methods are close.
- **Exhaustive single patches are not the best reference for selection.**
  - In Mixtral-8x7B and Qwen3-4B they win at K = 5, because one early unit carries the difference (L0E002; the layer-0 MLP).
  - Where the early effect is spread over several experts (Mixtral-8x22B) or routing-mediated (Qwen3), each expert alone is small and
    the single-patch list misses them; IG finds them.
  - At K = 50 the single-patch list stalls in Qwen3 (0.88 vs RelP 0.95, IG 0.99): its tail is noise (Phase 8, section 2.4).
- **Nominate-then-patch adds nothing:** re-ranking RelP's top 50 by their single-patch effects gives the single-patch list's numbers.
- **Signed ranking** (helpful units first) changes the exhaustive list by at most +0.02 on SVA; it matters on IOI (section 4).
- **Area under the curves** (`relp_moe_p9_auc.md`): the same order, IG first or tied first in every model.

## 3. OLMoE, Mixtral-8x22B and the dense models (step 3; dense SVA part of step 4d)

### 3.1 OLMoE-1B-7B: no early site, the methods agree

- **Where the effects are.** Whole-layer patches at the subject in layers 0-2 restore 0.03-0.13 logits (Qwen3 4-6, Mixtral 6-10). OLMoE's
  effects sit in layers 7-15; patching one early layer does not move the decision.
- **Consequence.** RelP, exhaustive patches and the plain gradient give the same held-out rescue (K = 20: 0.89, 0.89, 0.88); IG is
  slightly better (0.94). Prediction P4 (later routing explains >= 50 % of an early gap) is untestable: there is no early gap.
- **Residual bias.** RelP underestimates the middle layers at the subject by about half (simple, layers 12-13: exact 3.5 / 2.7, RelP 1.4 /
  1.8); the last layer is exact (4.3 / 4.3).
- Phase-8 tables for OLMoE: `results/tables/relp_moe_p9_olmoe_*.md` (layer distribution, rules, freeze decomposition, neurons, add-back).

### 3.2 The noise floor is numerical precision (OLMoE in fp32)

![noise floor](../figures/relp_moe_p9_noise_floor.png)

| SD of (repeat - original), whole-layer patches | first half of the layers | last 8 layers |
|---|---|---|
| Qwen3-30B-A3B, bf16 | 0.196 | 0.130 |
| Qwen3-4B (dense), bf16 | 0.064 | 0.039 |
| Mixtral-8x7B, bf16 | 0.087 | 0.045 |
| Mixtral-8x22B, bf16 | 0.054 | 0.027 |
| OLMoE-1B-7B, bf16 | 0.072 | 0.078 |
| OLMoE-1B-7B, fp32 | 0.000002 | 0.000002 |

- In fp32 the repeat noise of single patches drops by a factor of about 30,000 (max |difference| 1.4e-5 logits); the mean effects are
  unchanged (1.26 vs 1.26). Prediction P5 holds for the noise itself.
- The noise is bf16 rounding that depends on the batch shape. In the same family the MoE has three times the dense model's noise
  (Qwen3-30B-A3B 0.20 vs Qwen3-4B 0.06): routing near-ties amplify it.
- On 300-pair means the fp32 run changes the RelP-exact agreement only marginally (OLMoE layers 0-7: Pearson 0.950 -> 0.956 simple,
  0.883 -> 0.893 nounpp); the remaining disagreement is RelP's own approximation. P5's second half holds only weakly.

### 3.3 Mixtral-8x22B: the same late experts, a different early mechanism (F12)

![Mixtral layer 0](../figures/relp_moe_p9_mixtral_layer0.png)

- **Same pairs.** The SVA manifests of Mixtral-8x22B are Mixtral-8x7B's token for token, so the two sizes are compared on identical pairs.
- **Late experts agree** between RelP and exact patching as in every other model (last-8-layer Pearson 0.996; top units L55E0, L53E6,
  L55E1 at the final position). Prediction P2 holds.
- **The early site exists but no single expert carries it** (prediction P1 failed).
  - Whole layer-0 MoE output at the subject: 9.1 / 6.1 / 6.0 / 4.7 logits (simple / nounpp / rc / within_rc), as large as in 8x7B.
  - Best single layer-0 expert: 1.35 / 0.88 / 0.98 / 0.07 (8x7B: L0E002 alone 9.9 / 7.6 / 5.8 / 7.5).
  - Routing explains why: E7 takes the subject noun in both sentences of every pair (as E002 does in 8x7B), but the second top-2 slot
    changes with the noun's number (E2, E3, E4 or E5; one-sided in 30-53 % of the pairs). Number is partly carried by which second expert
    is chosen, so no single expert patch restores it, while the whole layer does.
- **Selection:** at K = 20 IG restores 0.98-1.00 in every task, RelP 0.48-0.81, the exhaustive single-patch list 0.55-0.77 (2.4).
  Prediction P3 (IG recovers >= 50 % of the early site) holds (1.04-1.11 path, 0.75 standard).
- **Not run for 8x22B:** neuron patches, IG over the activations, and the protocol's neuron-level validation / test for nounpp, rc and
  within_rc (out of memory on 24 GB; section 7). The Phase-9 add-back covers all four tasks.

### 3.4 Dense vs MoE on SVA (F3, F8; first part of step 4d)

![neurons](../figures/relp_moe_p9_neurons.png)

Neurons (RelP ranking) needed to restore 50 % / 80 % of the paired difference on held-out pairs:

See the table in section 4.5 (all six models, the same held-out SVA pairs).

- **The MoE does not need fewer neurons.** Within the Qwen3 family the 30B MoE needs 1.5-4.8 times as many neurons as the dense 4B model
  for 80 %, although both use a similar number of active MLP neurons per token (about 0.3 M). Prediction D1 failed on SVA.
- The dense model's early site is one layer-0 MLP that carries the whole difference (as Mixtral's L0E002), and a few of its neurons
  suffice; the MoE spreads the same information over more neurons.
- Mistral-7B (Mixtral's dense parent) and the cross-task comparison: section 4.5.

## 4. Sixteen tasks: which ranking selects, which experts serve which tasks, neurons, dense vs MoE (step 4)

### 4.1 What was run

- **Tasks (16):** SVA simple / nounpp / rc / within_rc, CounterFact, two-hop capitals, IOI (S2 -> IO), binding look-up, antonym, object
  property, induction, and five WinoGrande cells (entity -> attribute: original, stated; attribute -> entity: original, stated, P3 frame).
  The ten new tasks reuse the competence-filtered pair files of Phases 3 and 6 (agent p9-data; `data/relp_p9/README.md`).
- **Models:** Qwen3-30B-A3B and Mixtral-8x7B (16 tasks each), OLMoE (11; it fails the attribute -> entity cells), dense Qwen3-4B (14) and
  Mistral-7B (12; its stated WinoGrande cells are too small). Skips: `data/relp_p9/skips.json`.
- **Per cell:** verify gate; RelP, plain gradient and IG over the inputs (8 steps); the exhaustive single-patch grid at the two role
  positions (last changed token, final token; discovery, denoise); held-out add-back (validation + test) under every ranking; RelP
  neuron scores at both roles and single-neuron checks of the top 100 (plus 100 matched random neurons).
- **Cost and incidents:** 25.5 GPU-h for step 4 (Phase 9 in total: 54.3 GPU-h; IG on SVA 8.7, Mixtral-8x22B 16.9, OLMoE 1.4, dense SVA 1.9). Long WinoGrande prompts ran out of memory when all length buckets shared one pass;
  the re-runs process two buckets per pass (identical scores up to 1e-6). Plan section 10 lists every incident.

### 4.2 Which ranking selects the units that matter (primary criterion, 16 tasks)

`results/tables/relp_moe_p9_step4_addback.md`. Held-out rescue with K = 20 role units (mean over each model's tasks):

| | RelP | IG over the inputs | exhaustive single patches | Lu's order | random |
|---|---|---|---|---|---|
| Qwen3-30B-A3B (12 tasks) | 0.43 | **0.73** | 0.48 | 0.18 | -0.04 |
| Mixtral-8x7B (12) | 0.59 | **0.94** | 0.82 | 0.38 | 0.00 |
| OLMoE-1B-7B (7) | 0.60 | **0.66** | 0.63 | 0.27 | 0.04 |

(Signed rankings: helpful units first. Dense models are not in the table: their unit is a whole MLP, 64-72 units per model, so K = 20
covers a third of the model.)

- **IG over the inputs is the best selector on the new tasks too.** Across the 31 MoE cells of the table (step-4 tasks, CounterFact and
  two-hop) it beats RelP by more than 0.02 in 24 cells and loses in 3; it beats the exhaustive single-patch list in 22 and loses in 3. The largest gains are tasks with an early
  site at the changed token (binding: Qwen3 1.00 vs RelP 0.17; WinoGrande attribute -> entity, stated: Mixtral 0.98 vs 0.40).
- **Rank by sign, not by absolute value.** Many tasks have experts that write against the answer (IOI, binding, induction, attribute ->
  entity). The protocol's |value| order adds them first: at K = 20 the |value| RelP list restores less than nothing in 11 cells (Mixtral
  binding -0.93) and the |value| exhaustive list in 4. On SVA, which has few such experts, the two orders coincide (section 2.4).

### 4.3 Which experts serve which tasks

![map](../figures/relp_moe_p9_map_heatmap.png)

`results/tables/relp_moe_p9_map.md`. Each task's top units come from its own exhaustive grid, and so does the effect of every other task's
top unit on it (measured, not assumed 0).

- **RelP reproduces the map where there is no strong early site.** The task-similarity matrix computed from RelP alone correlates with the
  one from exact patching at r = 0.992 (Qwen3) and 0.995 (OLMoE); same top unit in 13 / 16 and 8 / 11 tasks. In Mixtral the exact top
  unit of 9 tasks is the layer-0 expert at the changed token (L0E002, section 1.2), which RelP misses: r = 0.44, same top unit in 3 / 16.
- **Late experts specialise by task family (Qwen3; effects as a share of the paired difference):**

  | task family | experts that restore the answer |
  |---|---|
  | SVA | L41E036 (up to 0.31), L46E030 (0.10), L45E017, L44E088 / E099, L47E111 |
  | facts, two-hop | L44E069 (two-hop 0.60, CounterFact 0.09), L42E115 |
  | WinoGrande entity -> attribute | L43E081 (0.09-0.10), L41E117 (the Phase-3 expert, 0.08-0.09) |
  | WinoGrande attribute -> entity | L37E032 (the Phase-5 expert, 0.04-0.07) |
  | antonym / object property | L41E090 (0.15) / L41E087 (0.14) |
  | retrieval tasks (attribute -> entity, binding, induction, property) | L44E116, a generalist (0.03-0.06 in six tasks) |

- **A family of experts that write against the answer.** L46E117, L47E078, L45E027, L47E086, L46E061 and others sit in the top 20 of five or
  six retrieval tasks with negative effects (IOI: L47E086 -0.16, L45E027 -0.14; induction: L46E117 -0.12). On IOI no expert restores more
  than 0.01: the answer is written by attention (Phase 3: attention share 0.92) and the MoE mostly pushes back, like the negative name movers
  of the IOI circuit.
- **Mixtral:** L0E002 restores 0.92-0.98 of the SVA difference and 0.47-0.56 on binding and entity -> attribute: a token-type expert at
  layer 0 that many tasks route through. L20E000 (the Phase-3 WinoGrande expert) restores entity -> attribute (0.14-0.15). L31E003, L30E001,
  L29E006 write against the answer in most retrieval tasks.
- **OLMoE:** one group of experts for SVA (L12E004, L13E000, L15E028), another for antonym and entity -> attribute (L13E040, L12E011).

### 4.4 Neurons

`results/tables/relp_moe_p9_neurons.md`.

- **RelP's top neurons are real:** for each cell's top 100, exact single-neuron patches agree with RelP at Pearson 0.83-0.92 (mean per
  model), slope 0.79-0.90, sign agreement 0.94-0.98; matched random neurons have 20-50 times smaller effects (0.001-0.003 vs 0.04-0.05).
- **Concentration:** the top 100 neurons hold 15-17 % of the final-token |RelP| mass in Qwen3, OLMoE and both dense models, 8 % in Mixtral.

### 4.5 Dense vs MoE (F3, F8)

Neurons (RelP ranking) needed to restore 50 % / 80 % of the paired difference on held-out SVA pairs:

| task | Qwen3-4B (dense) | Qwen3-30B-A3B (MoE) | Mistral-7B (dense) | Mixtral-8x7B (MoE) | OLMoE | Mixtral-8x22B |
|---|---|---|---|---|---|---|
| simple | 8 / 49 | 77 / 235 | 17 / 56 | 38 / 137 | 28 / 85 | 80 / 287 |
| nounpp | 21 / 117 | 22 / 176 | 24 / 73 | 76 / 205 | 29 / 108 | - |
| rc | 25 / 145 | 33 / 227 | 38 / 89 | 112 / 319 | 18 / 104 | - |
| within_rc | 10 / 52 | 34 / 156 | 14 / 38 | 24 / 106 | 19 / 65 | - |

Cross-task sharing of the top neurons on the six step-4 tasks every model has (IOI, binding, antonym, property, induction, WinoGrande
entity -> attribute):

| | mean pairwise Jaccard of the tasks' top-1,000 neurons | share of top-100 neurons in one task only |
|---|---|---|
| Qwen3-4B (dense) | 0.041 | 65 % |
| Qwen3-30B-A3B (MoE) | 0.012 | 89 % |
| Mistral-7B (dense) | 0.027 | 81 % |
| Mixtral-8x7B (MoE) | 0.010 | 89 % |
| OLMoE-1B-7B (MoE) | 0.017 | 82 % |

- **The MoE models need more neurons per task, not fewer:** 1.5-4.8 times the dense Qwen3-4B and 2.4-3.6 times Mistral-7B for 80 % on SVA,
  with a similar number of active MLP neurons per token. Predictions D1 (fewer neurons) and D2 (Mixtral = Mistral-7B) fail on this measure.
- **But their neurons are more task-specific:** the dense models reuse their top neurons across tasks 2.7-3.4 times as often (Jaccard), and
  a third of the dense Qwen3-4B's top neurons serve two or more tasks against a tenth in the MoE. This is the direction the team expected
  for "less superposition in MoE"; it is a proxy (which neurons different tasks rank highly), not a measurement of superposition.
- **The early site in the dense models:** Qwen3-4B's layer-0 MLP at the subject carries the whole SVA difference (10.4 of 10.5) and RelP
  gives it 3 %; in Mistral-7B the layer-0 MLP carries less (0.6-4.6 of 6.3-10.0), whereas its upcycled child Mixtral routes the subject to
  one layer-0 expert that carries all of it.

## 5. Predictions written before the runs

| # | prediction (plan section 5 / 6) | outcome |
|---|---|---|
| P1 | Mixtral-8x22B: one layer-0 subject expert carries most of the SVA difference, as L0E002 in 8x7B | **failed**: the layer is as important (4.7-9.1 logits) but split over E7 and a number-dependent second expert (best single expert 0.07-1.35) |
| P2 | late final-position experts agree in OLMoE and 8x22B (same top-1 in >= 3 / 4 tasks, last-8 Pearson >= 0.9) | **partly**: last-8 Pearson 0.98 (OLMoE), 0.996 (8x22B) held; same top-1 only in 2 / 4 (OLMoE: exact top-1 L12E004, a middle-layer unit RelP underestimates) and 1 / 4 (8x22B: exact top-1 a layer-0 unit) |
| P3 | IG over the inputs recovers >= 50 % of the early site | held in every model with an early site (0.74-0.97 standard form, 1.1-1.5 path-integral form) |
| P4 | OLMoE behaves like Qwen3 (later routing >= 50 % of the early gap) | untestable: OLMoE has no early site (0.03-0.13 logits) |
| P5 | fp32 lowers the repeat SD >= 10x and raises early-layer agreement | held for the noise (x30,000); agreement rises only marginally (0.950 -> 0.956, 0.883 -> 0.893) |
| D1 | the MoE needs fewer neurons than the dense model of its family, and its neurons serve fewer tasks | **split**: more neurons (failed), more task-specific (held) |
| D2 | Mixtral = Mistral-7B on both measures | **failed**: Mixtral needs 2.4-3.6x the neurons and shares them less (0.010 vs 0.027) |

## 6. Answers to the team's feedback, and the main line

| feedback | answer |
|---|---|
| F1 rc noisier | five times the units, mostly weak; the grey points are exact patching's noise (1.1) |
| F2 / F10 ground truth, shortcomings | single exact patches are noisy (bf16 x routing, 3.2) and miss distributed early effects (3.3); held-out grouped rescue is the reference. RelP's shortcoming: the early site, where a layer writes a large signal that later layers depend on (Qwen3, Mixtral, Qwen3-4B; not OLMoE) |
| F3 transfer dense -> sparse | the same failure appears in the dense model (3 % of its layer-0 site); MoE adds a second channel (later routing, Phase 8) |
| F4-F6 IG, interpolation, 8-step RelP | the interpolation recovers the early site; the routing gradient adds to it; RelP's rules damp it (2.1). "8-step gradient" = IG over the inputs |
| F7 what efficiency unlocks | a 16-task expert map from one backward pass per task (4.3); RelP's map equals the exact map where there is no early site |
| F8 circuits, sparsity, superposition | MoE neurons: more per task, more task-specific (4.5) |
| F9 one-sided experts | unchanged from Phase 8 (section 2.7 there) |
| F11 fix for the early miss | IG over the inputs, best selector in every model and on 16 tasks (2.4, 4.2) |
| F12 other models | OLMoE (no early site), Mixtral-8x22B (distributed early site, same late picture) |
| F13 other evaluation | area under the held-out curves; signed vs absolute ranking; nominate-then-patch adds nothing |
| F14 L0E002 | a token-type expert for SVA's subject nouns (1.2) |

**Main line (recommendation, still the user's decision):**
1. RelP ported to MoE selects the same late experts as exhaustive patching in every model and on 16 tasks, and reproduces the exact
   task map where no early site dominates, at a fraction of the cost.
2. It misses early units that carry a large signal at the changed token, in MoE and dense models alike; in MoE that signal also travels
   through later routing. Interpolation fixes it: IG over the inputs is the best selector in every model and task family.
3. What it shows about MoE: experts specialise by task family; a family of late experts writes against the answer in retrieval tasks;
   layer-0 experts specialise by token type; MoE circuits use more neurons than dense ones, but more task-specific ones.

**Criterion (recommendation):** held-out grouped rescue with signed rankings, area under the curve as a summary; list overlap with
exhaustive single patches only as a secondary check, because single patches are noisy and miss distributed early effects.

## 7. Caveats

- **Mixtral-8x22B:** no neuron patches or IG over the activations; the protocol's neuron-level validation / test only for simple (the other
  three ran out of memory on 24 GB; the Phase-9 add-back covers all four tasks).
- **IG over the activations** was run on SVA simple / nounpp only for Qwen3 and Mixtral, with 5 steps; its completeness in Qwen3 is 0.56-0.74.
- **Unit level:** dense models have one MLP unit per layer and position, so unit-level add-back is not comparable with MoE experts (their
  comparison is at the neuron level); the matched-random control is not defined for them.
- **Step-4 grids** cover the two role positions, discovery pairs, denoise only; nominate-then-patch is simulated from these grids.
- **Neuron sharing** is a proxy for superposition (overlap of top-ranked neurons across tasks), on six tasks.
- **Neuron counts per task** come from SVA only (the protocol's neuron-level held-out evaluation exists for fixed-length tasks); the step-4
  neuron results are verification, concentration and sharing.
- **Data:** the ten new tasks inherit the Phase-3 / Phase-6 pair construction and competence filters; OLMoE skips the attribute -> entity
  cells (below 64 passing pairs), Mistral-7B the stated WinoGrande cells.
- **Numerics:** bf16 throughout except the OLMoE fp32 check; single exact patches carry the noise floor of 3.2.
- **Route-switch counts (added 2026-11-24, Phase 10 A11; logged 2026-11-23 17:52Z).** The `route_changes` count of Phases 7-8 (later
  (layer, position) top-k sets that differ from the unpatched run) includes positions BEFORE the patched one, whose inputs are identical;
  there only bf16 batch-shape differences can flip near-tied routers (Qwen3 simple, whole-layer-0 patch at the subject: median 55
  switches although only 47 later sets exist at the subject position). The outside-engine replication (`results/tables/relp_moe_p10_l0e002_hf.md`
  section 4) shows the same artefact in plain transformers: 0-2.1 flips per patched row at positions before the patch (Mixtral rc, within_rc)
  against 13-35 at and after it for the L0E002 swap. Counts therefore cannot show whether a patch moves later routing toward the source
  run's; the freeze-based numbers this report cites from Phase 8 (Qwen3 layer 0: 5.84 / 4.90 / 3.82 / 5.38 logits natural vs 0.88 / 1.47 /
  1.60 / 0.98 with later sets frozen) do not use the count and stand.

## 8. Files

- Code: `moetrace/relp_moe_p9.py` (standard IG triples, IG over the activations), `moetrace/relp_dense_stream.py` (dense engine),
  `scripts/relp_moe_p9_{run,run4}.py` (IG activations, SVA add-back; neurons, neuron patches), `scripts/relp_dense_verify.py` (dense adapter),
  `scripts/relp_moe_p9_prepare.py` (step-4 manifests), `scripts/relp_moe_p9_lock.py`, `scripts/relp_moe_p9_download.sh`; options added to
  `scripts/relp_moe_p8_run.py` (`--path-form`, `--dtype`) and `scripts/relp_moe_p8_run3.py` (`--patch-splits`, `--patch-positions`,
  `--nominate`, `--out-sub`, `--bucket-batch`), `multi_backward(agg_positions=...)` in `moetrace/relp_moe_p8.py`.
- Tests: `tests/test_relp_moe_p9.py` (standard IG, IG over the activations vs transformers autograd, neuron totals at chosen positions),
  `tests/test_relp_dense_stream.py` (28), `tests/test_relp_moe_p9_prepare.py` (72).
- Chains: `scripts/relp_moe_p9_chain_{a,b,b2,c,d,d2,d3,e,f,f2,g}.sh`.
- Analysis: `scripts/relp_moe_p9_{step1,auc,ig_analyze,addback_analyze,map,step4_analyze,figures}.py`; tables `results/tables/relp_moe_p9_*`;
  figures `results/figures/relp_moe_p9_*`; outputs `results/relp_sva_moe/{olmoe,olmoe_fp32,mixtral22,qwen3_4b,mistral7b}/`,
  `results/relp_sva_moe/*/paper/*/p9_*`, `results/relp_p9/`.
- Data: `data/relp_p9/` (step-4 manifests), `data/relp_sva/{mixtral22,qwen3_4b,mistral7b}_paper_v1`.
