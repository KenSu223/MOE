# Phase 10, methods: a Shapley reference at the early site, IG over the activations, neuron-level comparison, cheap repairs of RelP

Agent p10-methods. Plan: `docs/relp_moe_phase10_plan.md`, items X8, X2, X6 and X10 (section 7; context in section 3, rows N2, N3, N9
and N13). The cheap-repair item X10 also covers the single-pass counterfactual product rules from `docs/lit/relp_rules.md` (section 3.7).
Status and numbers: sections 1-4 (all items complete, 2026-11-29). Run log and the out-of-memory fix: section 6. Caveats: section 7.

Method names used throughout:
- **IG over the inputs (EAP-IG, standard form)**: the input embeddings are interpolated from B to A, and the total difference q_A - q_B
  is multiplied by the mean gradient (Hanna et al. 2024).
- **IG over the inputs, path-integral form (= conductance)**: the same path; the increments of each unit along the path are multiplied
  by the trapezoid gradient (Dhamdhere et al. 2018).
- **IG over the activations (Marks et al.)**: each layer's own MoE output is interpolated; later layers run naturally.
- **RelP + input interpolation**: RelP's rules on the input path.
- **RelP + activation interpolation (the authors' hybrid)**: RelP's rules on the activation path; Arora et al.'s "Stop grad + RelP
  grad + IG".
- **Signed rankings** put helpful units first. They are primary throughout. Effects are always measured by activation patching on
  held-out pairs (validation + test).

## 0. Code and verification

- **Module.** `moetrace/relp_moe_p10_methods.py` is new. It imports the verified engines and edits none of them.
  - Set patches: `SetOverride` / `set_view` / `subset_margins`.
  - Game quantities: Shapley and Banzhaf values, interaction indices, greedy and best-K sets, the coalition-size profile, and
    antithetic permutations.
  - `ig_activations_sel`: IG over the activations at chosen layers. Gradients are taken at alpha = 0..1, so one run gives both
    endpoint conventions, and neuron totals are optional.
  - Path triples for one fine path forward: 1 / 2 / 4 steps, both forms, endpoints B / A / trapezoid.
  - `CF_RULES` with `cf_view`: the counterfactual product rules.
  - `evaluate_roles_n`: neuron units at role positions.
- **Tests.** `tests/test_relp_moe_p10_methods.py`, on tiny checkpoints of the three MoE families and the two dense families:
  - set patches equal the engine's Override, patch_p8's single units and the whole-layer patch;
  - the game helpers match known games;
  - `ig_activations_sel` equals `relp_moe_p9.ig_activations` (endpoint B), and transformers autograd for endpoint A;
  - the stride paths equal separately computed paths;
  - the counterfactual rules keep the forward values and reduce to "no half rule" when A = B;
  - the neuron role evaluation equals an explicit Override.
- **Runners and analysis.**
  - `scripts/relp_moe_p10_methods_run.py`, SVA commands: x8, igact, neurons, naddback, path, cfrules.
  - `scripts/relp_moe_p10_methods_run3.py`, variable-length tasks: rules, path, addback, neurons, naddback.
  - Additive `--extra-scores` / `--rankings` options in `scripts/relp_moe_p9_run.py addback`. The defaults reproduce Phase 9.
  - Analysis: `scripts/relp_moe_p10_methods_{x8_analyze,analyze}.py`.
  - Chains: `scripts/relp_moe_p10_methods_chain_{x8m22,m22signed,main,repair}.sh`.
- **Cross-check against Phase 7.** On Mixtral-8x22B simple, the single-unit and whole-layer subsets of X8 reproduce the Phase-7 exact
  grid (`patch_full`) at Pearson 0.99992 (437 values, max |difference| 0.21 logits = bf16 batch noise).

## 1. X8: a joint-effect reference at the early site (why IG captures what single patches miss)

Table `results/tables/relp_moe_p10_shapley.md`; rows `results/relp_p10/shapley/x8_*.parquet`; figures
`results/figures/relp_moe_p10_shapley_{scatter,sets,profile}.png`. Script `scripts/relp_moe_p10_methods_x8_analyze.py`.

**Setup.**
- For the first 40 discovery pairs of each SVA task, the players are the experts routed at the changed (subject) token in layers 0-2
  in run A or run B. Dense models have three players: the MLP of each layer. v(S) = F(B with S's contributions replaced by A's) -
  F(B): exact, denoise, downstream routing recomputed.
- Mixtral-8x7B / 8x22B have 6-9 players per pair, and the dense models 3. For these, all 2^n subsets are patched. Qwen3 and OLMoE
  have 25-30 players. For them the plan is sampled: empty and full set, singles, leave-one-out, all pairs and leave-two-out sets,
  100 antithetic permutations, and every method's top-K sets. Forward greedy runs as a separate pass.
- From these values: Shapley values (exact, or Monte Carlo with SE), Banzhaf values, interaction indices, best-K and greedy sets,
  and the marginal contribution as a function of coalition size.

**Mixtral-8x22B (all four SVA tasks).**
- **The early site carries the whole difference, but no unit carries it alone.**
  - v(N) / (F_A - F_B) = 0.97-0.99.
  - The single patches sum to only 0.02-0.19 of v(N) (within_rc: 0.02); the best single unit gives 0.02-0.17.
  - Synergy, v(N) minus the sum of singles, is +5.6 to +9.0 logits per pair.
- **The game is a threshold.** Sum the units' mean marginal contributions at a fixed coalition size and divide by v(N); an additive
  game gives 1 at every size. Here the sum is:
  - 0.02-0.19 at the empty coalition (= the single patches);
  - 1.1-1.8 when half the units are patched;
  - 0.36-0.95 at the full coalition (= the leave-one-out effects; within_rc 0.95, i.e. hardly any redundancy).

  So the units are complementary at first (AND-like: one unit's patch matters only once enough of the others are patched) and
  redundant near the full set (OR-like). The strongest unit's marginal rises from 0.1-1.4 logits (alone) to 2.0-6.0 (last one added).
  This is the step that Phase 9 saw along the input path, read at the level of units.
- **Who carries the joint effect (Shapley values).**
  - L0E007, the expert both runs route the noun to: 2.0-3.9 logits (single patch 0.0-1.3).
  - The number-dependent second top-2 slot (L0E005 / L0E004 / L0E003 / L0E002, present in 13-31 of 40 pairs): 0.4-2.4 logits
    each.
  - Layer-1 / layer-2 experts (L1E002, L2E001): about 0.4-0.7 each, with single patches of about 0. They pass the layer-0 change on
    and matter only when it is present.
- **Which scores approximate the Shapley value** (mean over 4 tasks: Pearson with the Shapley values over a pair's units, mean over
  pairs / same top unit / sum over the units as a share of v(N)):

  | method | r(pair) | top-1 | sum / v(N) |
  |---|---|---|---|
  | IG over the inputs (EAP-IG, standard form) | 0.93 | 0.95 | 0.63 |
  | IG over the inputs, path-integral form (= conductance) | 0.82 | 0.96 | 0.89 |
  | input path with the router frozen | 0.82 | 0.96 | 0.84 |
  | RelP + input interpolation | 0.71 | 0.72 | 0.09 |
  | exact single patches | 0.38 | 0.49 | 0.11 |
  | RelP (endpoint A / B) | 0.35 / 0.19 | 0.39 / 0.35 | 0.02 |
  | plain gradient (endpoint B) | 0.08 | 0.28 | 0.01 |

  Banzhaf values rank like the Shapley values (r 0.99) but sum to 1.36 x v(N). IG over the activations at layers 0-2 is added
  when its 8x22B runs finish.
- **Sets.** Value of a method's top-3 units as a share of v(N) (simple / nounpp / rc / within_rc):
  - best possible 3-set: 0.95 / 0.82 / 0.94 / 0.77;
  - Shapley top 3: 0.94 / 0.77 / 0.92 / 0.76;
  - EAP-IG: 0.84 / 0.70 / 0.90 / 0.75;
  - conductance: 0.72 / 0.64 / 0.77 / 0.75;
  - forward greedy: 0.72 / 0.57 / 0.79 / 0.65. Greedy is itself myopic here: its first pick is the best single.
  - single patches: 0.50-0.56 / 0.35-0.38 / 0.47-0.50 / 0.18-0.21;
  - RelP: 0.19 / 0.27 / 0.33 / 0.20.

**Answer to the team's question.** Owen (1972): the Shapley value equals the integral of the gradient of the game's multilinear
extension along the diagonal, where every unit is switched on to the same degree t, from 0 to 1.
- IG over the inputs moves every unit jointly from B to A, so it samples the middle of the path, where the complementary units are
  partly present and each one's marginal contribution is large.
- A single patch is the marginal contribution at the empty coalition, the flat start of the threshold. RelP and the plain gradient
  are first-order expansions at an endpoint and see the same flat start.

Take-away: when an effect needs several units at once (Mixtral-8x22B: the fixed noun expert plus a number-dependent second expert,
and the layer-1/2 experts that relay them), single-unit effects, and endpoint attributions of any kind, underrate every member of the
coalition. Path methods approximate each member's share of the joint effect, and their top-K sets restore it.

## 1b. X8 on the other six models

Same setup, 40 pairs per task. All subsets for Mixtral-8x7B (6.6-7.4 players) and the dense models (3 players: the MLPs of layers
0-2); sampled plans for Qwen3-30B-A3B (27-28 players) and OLMoE (28-29). Same table and figures as section 1.

The early site comes in three kinds:

- **One unit carries it, and the game is additive (Mixtral-8x7B, Qwen3-4B, Llama-3.1-8B).**
  - Mixtral-8x7B: L0E002 alone gives 0.95-0.99 of v(N) (single patch 6.2-9.7 logits, Shapley value 5.8-8.5). The singles sum to
    0.96-1.02 of v(N) and synergy is within ±0.25 logits. Only near the full set are the units redundant (leave-one-out sum
    0.46-0.65).
  - Qwen3-4B and Llama-3.1-8B: the layer-0 MLP alone gives 0.90-1.00 of v(N).
  - Here single patches are the Shapley values (r 1.00), and every method that finds the top unit has the right set.
- **A threshold game (Mixtral-8x22B, section 1; Mistral-7B; Qwen3-30B-A3B).**
  - Mistral-7B, a dense model: the singles sum to 0.14-0.50 of v(N) and synergy is +3.8 to +6.3 logits per pair. The layer-0 MLP
    has Shapley value 3.6-6.4 logits against a single patch of 0.5-4.4. The layer-1 and layer-2 MLPs have 1.1-2.1 each against
    singles of 0.05-0.36. This is the relay of section 1 in a dense model, so a threshold game does not need routing.
  - Qwen3-30B-A3B: the 27-28 units carry 0.95-0.99 of F_A - F_B jointly. Yet the singles sum to -0.09 to +0.10 of v(N), and the
    leave-one-out effects sum to -0.04 to +0.16. No unit matters alone, and none matters as the last one added. The Shapley mass
    is spread out: the largest unit holds 0.20-0.23 of v(N) (L2E115 1.3-2.0 logits; L0E091, L1E002, L0E105, L0E028 0.5-1.0).
    Top-3 sets reach only 0.06-0.20 of v(N), even when chosen by the Shapley values themselves. So this early site is a
    coalition of many experts, which fits Phase 8's finding that it acts through later routing.
  - **Exact Qwen3 sub-games** (`p10_x8sub`; simple and nounpp, 40 pairs; per pair the 8 units with the largest sampled Shapley
    value, all 2^8 subsets, the other units unpatched; table `results/tables/relp_moe_p10_shapley_qwen3sub8.md`):
    - These 8 units alone carry 0.96 / 0.89 of F_A - F_B (simple / nounpp). Yet their singles sum to 0.02-0.04 of it, and the best
      single unit gives 0.02-0.03.
    - Their leave-one-out effects sum to 1.02 / 0.79: inside the sub-game each unit is needed. It is a near-pure AND of about eight
      experts, which the 28-unit game hid behind redundancy.
    - Marginal contributions by coalition size (share of v(N), from empty to full): 0.02-0.04 -> 0.11-0.13 -> 1.46-1.71 -> 2.59-2.75
      -> 0.79-1.02. The strongest unit is worth 0.08-0.09 logits alone and 2.2-4.1 logits as the last unit added.
    - The best 3-set reaches only 0.13-0.18. The top pairwise interaction is complementary in 85-88 % of pairs; at the full set the
      units are redundant (mean pair synergy -1.1 to -1.4 logits).
    - Carriers: L2E115 (Shapley value 1.5-2.3 logits), L1E002, L0E091, L0E105, L0E028, L0E087 (0.7-1.1 each); every single patch is
      at most 0.05.
    - Agreement with the exact Shapley values (Pearson over a pair's units / top-1):
      - Banzhaf 0.97 / 0.93;
      - the hybrid 0.63 / 0.60;
      - router-frozen input path 0.59 / 0.51;
      - conductance 0.58 / 0.47;
      - EAP-IG 0.56 / 0.40;
      - IG over the activations 0.43-0.46 / 0.59-0.60;
      - RelP 0.35-0.41 / 0.47-0.50;
      - exact single patches 0.15 / 0.25.
    - Scores summed over the 8 units, as a share of v(N): conductance 0.73, IG over the activations 0.39-0.51, EAP-IG 0.39, RelP
      0.03, single patches 0.02.
    - In this strong-AND game no method ranks within a pair well. The path methods and the hybrid are the least bad; single patches
      are nearly blind.
- **No early site (OLMoE).** v(N) is 0.03-0.04 of F_A - F_B, so the game is bf16 noise, and its method agreement means nothing.

Which scores track the Shapley values (r(pair) / top-1, mean over tasks; table section 2):

| method | Qwen3-30B-A3B | Mixtral-8x7B | Mistral-7B | Llama-3.1-8B | Qwen3-4B |
|---|---|---|---|---|---|
| IG over the inputs (EAP-IG, standard form) | 0.81 / 0.44 | 0.95 / 0.98 | 0.93 / 0.96 | 0.99 / 1.00 | 0.98 / 0.99 |
| IG over the inputs, path-integral form (= conductance) | 0.82 / 0.53 | 0.89 / 0.98 | 0.94 / 0.96 | 0.93 / 0.99 | 0.98 / 0.98 |
| IG over the activations (Marks et al.), from B / from A | 0.62 / 0.39, 0.67 / 0.41 | 0.97 / 0.99, 0.98 / 0.99 | 0.75 / 0.81, 0.86 / 0.87 | 1.00 / 1.00 | 1.00 / 1.00 |
| RelP + activation interpolation (the authors' hybrid) | 0.78 / 0.58 | 0.95 / 1.00 | 0.90 / 0.92 | 1.00 / 1.00 | 0.98 / 0.99 |
| RelP + input interpolation | 0.70 / 0.52 | 0.80 / 0.89 | 0.79 / 0.90 | 0.96 / 1.00 | 0.82 / 0.95 |
| RelP (endpoint B) | 0.59 / 0.50 | 0.67 / 0.83 | 0.64 / 0.74 | 0.84 / 0.89 | 0.54 / 0.70 |
| exact single patches | 0.12 / 0.14 | 1.00 / 1.00 | 0.80 / 0.82 | 1.00 / 1.00 | 1.00 / 1.00 |
| plain gradient (endpoint B) | 0.24 / 0.17 | 0.11 / 0.38 | 0.11 / 0.34 | 0.23 / 0.47 | 0.33 / 0.59 |

- The input-path IGs track the Shapley values best wherever a joint effect exists (Qwen3, Mistral-7B, Mixtral-8x22B). Single
  patches fail exactly there (Qwen3 0.12, Mixtral-8x22B 0.38).
- IG over the activations tracks them in the one-unit models but less well in the threshold games (Qwen3 0.62, Mistral-7B 0.75,
  8x22B 0.88). Starting the interpolation from the clean run (the authors' convention) helps a little.
- Summed scores as a share of v(N), a calibration diagnostic only: EAP-IG 0.50 / 0.79 / 1.01 (Qwen3 / Mixtral-8x7B / Mistral-7B),
  conductance 0.95 / 1.33 / 1.75, IG over the activations 0.41 / 0.86 / 0.25, RelP 0.02-0.08 in every model with an early site.

## 2. X2: IG over the activations, full coverage

Runs:
- `p10_igact5`: 5 steps, rc / within_rc, Qwen3 and Mixtral-8x7B, 60 pairs.
- `p10_igact10`: 10 steps, all four tasks. 60 pairs for Qwen3 / Mixtral-8x7B; 100 for OLMoE, Qwen3-4B, Mistral-7B and Llama-3.1-8B.
  Rules: grad_rw (= Marks et al.) and relp (= the authors' hybrid). Gradients are taken at alpha = 0..1, so both endpoint
  conventions (from B = ours, from A = the authors') come from one run. Neuron-level scores are included.
- Held-out add-back `p10_addback`, all four interventions, for:
  - the new rankings;
  - the signed versions of grad, path_relp, path_grad, ig_inputs_std and ig_act (coordinator request). On Mixtral-8x22B these are in
    `p10_addback_signed`, run before the checkpoint's deletion.

Table `results/tables/relp_moe_p10_igact.md` and figure `relp_moe_p10_igact_curves.png`: `scripts/relp_moe_p10_methods_analyze.py igact`;
rows `results/relp_p10/igact/{completeness,steps,early,addback}.parquet`. All 24 SVA cells (6 models x 4 tasks) ran; Mixtral-8x22B
has only layers 0-2 (section 1).

**The interpolation itself (discovery pairs).**
- Converged: 10 steps vs Phase 9's 5 steps give unit scores at Pearson 0.96-1.00 (top-20 overlap 0.90-1.00; Qwen3 / Mixtral simple
  and nounpp, OLMoE all four).
- The endpoint convention hardly matters: from B (ours) vs from A (the authors') Pearson 0.98-1.00, top-20 overlap 0.95-1.00.
- Completeness (Pearson over pair x layer of the summed scores of a layer vs the exact whole-layer MoE / MLP patch): IG over the
  activations 0.81 (Qwen3), 0.73 (Mixtral-8x7B), 0.99 (OLMoE), 0.91-0.98 (dense); the hybrid only 0.59 / 0.43 / 0.95 / 0.57-0.70.
- Early site (summed scores at layer 0 at the changed token / exact whole layer-0 patch, mean over tasks): IG over the activations
  0.59 / 0.81 (Qwen3 / Mixtral-8x7B; from A 0.78 / 0.82), Qwen3-4B 0.99, Llama-3.1-8B 0.92, Mistral-7B 0.62 (from A 1.31),
  Mixtral-8x22B 0.43 (from A 0.72). The hybrid recovers 0.08-0.10 in the MoEs and 0.09-0.22 in the dense models, as little as RelP:
  RelP's rules, not the choice of path, damp the early site.

**Held-out expert-position add-back** (signed rankings; validation + test; mean of the four tasks; rescue / faithfulness (keep) /
remaining after removal; K = 20):

| ranking | Qwen3-30B-A3B | Mixtral-8x7B | OLMoE | Qwen3-4B | Mistral-7B | Llama-3.1-8B |
|---|---|---|---|---|---|---|
| RelP (endpoint B) | 0.78 / 0.27 / 0.27 | 0.94 / 0.05 / 0.34 | 0.89 / 0.62 / 0.18 | 1.00 / 0.77 / 0.04 | 0.95 / 0.31 / 0.15 | 0.99 / 0.43 / 0.03 |
| IG over the inputs (EAP-IG, standard form), 8 steps | 0.94 / 0.46 / 0.33 | 0.99 / 0.13 / 0.20 | 0.94 / 0.69 / 0.22 | 1.00 / 0.95 / 0.00 | 1.00 / 0.58 / 0.06 | 1.00 / 0.62 / 0.01 |
| IG over the inputs, path-integral form (= conductance), 8 steps | 0.96 / 0.36 / 0.45 | 0.99 / 0.09 / 0.22 | 0.94 / 0.71 / 0.22 | 1.00 / 1.00 / 0.00 | 0.99 / 0.61 / 0.08 | 0.99 / 0.63 / 0.02 |
| RelP + input interpolation, 8 steps | 0.79 / 0.40 / 0.29 | 0.99 / 0.15 / 0.25 | 0.92 / 0.75 / 0.18 | 1.00 / 1.04 / 0.01 | 0.99 / 0.79 / 0.10 | 0.99 / 0.65 / 0.02 |
| IG over the activations (Marks et al.), 10 steps, from B | 0.85 / 0.46 / 0.31 | 0.99 / 0.10 / 0.35 | 0.90 / 0.66 / 0.17 | 1.00 / 0.81 / 0.05 | 0.99 / 0.51 / 0.16 | 1.00 / 0.41 / 0.03 |
| the same, from A (the authors' convention) | 0.89 / 0.46 / 0.32 | 1.00 / 0.12 / 0.33 | 0.90 / 0.69 / 0.17 | 1.00 / 0.84 / 0.04 | 1.00 / 0.57 / 0.14 | 1.00 / 0.46 / 0.03 |
| RelP + activation interpolation (the authors' hybrid), 10 steps | 0.78 / 0.30 / 0.27 | 0.98 / 0.12 / 0.34 | 0.90 / 0.65 / 0.18 | 1.00 / 0.96 / 0.02 | 0.99 / 0.52 / 0.15 | 0.99 / 0.50 / 0.02 |
| exact single patches | 0.79 / 0.28 / 0.27 | 0.98 / 0.13 / 0.36 | 0.89 / 0.60 / 0.19 | 1.00 / 0.84 / 0.04 | 0.99 / 0.54 / 0.16 | 1.00 / 0.48 / 0.03 |
| random (matched to RelP) | 0.12 / 0.02 / 0.88 | 0.31 / 0.01 / 0.76 | 0.15 / 0.03 / 0.89 | 1.00 / 0.62 / 0.06 | 0.96 / 0.29 / 0.17 | 0.99 / 0.44 / 0.03 |

- **IG over the activations is not the better IG.** Rescue: it sits between RelP and the input-path IGs in Qwen3 (0.85-0.89 vs
  0.94-0.96 vs 0.78) and below them in OLMoE (0.90 vs 0.94). Faithfulness: it ties EAP-IG in Qwen3 (0.46) and falls behind the
  input-path methods in every dense model (0.41-0.84 vs 0.58-1.04). Completeness: like RelP / exact patching (Mixtral-8x7B 0.33-0.35
  vs EAP-IG 0.20). At K = 5 it ties exact patching in Mixtral-8x7B and the dense models (it finds the one dominant early unit) and
  loses to RelP in Qwen3 (rescue 0.36-0.39 vs 0.45).
- It costs 257-737 forward-equivalents per pair against 27 for the input-path methods (p10-metrics, `relp_moe_p10_tradeoff.md`),
  and it was run on 60-100 pairs instead of 300 (a handicap, section 7).
- **The hybrid tracks RelP**, not IG: same layer-0 miss, same rescue in Qwen3 (0.78), better faithfulness in the dense models.
  The authors' "RelP + IG" therefore inherits RelP's early-site blind spot.
- **Mixtral-8x7B: the router-frozen input path equals conductance, and this is real, not a loader alias.** The two rankings read
  different columns of `p9_path8/scores_path.npz`: `grad` for the router-frozen path, `grad_rw` for conductance, which lets the
  gradient through the routing weights. Per pair they differ by up to 1.1-3.2 logits. Their unit means agree at Pearson
  0.9994-0.9999 (max |difference| 0.14-0.45 logits), and their top-K sets are identical up to K = 20 (49-50 of 50 at K = 50). The
  held-out values therefore differ by at most 0.004-0.066 (bf16 batch noise or one unit), which rounds to the same numbers in the
  table. The routing-weight term matters in Qwen3 (unit Pearson 0.89-0.97, 45-46 of the top 50 shared) and a little in OLMoE (0.99).
- **Endpoint convention:** at K = 20, from A is equal to or slightly better than from B in every model (rescue +0.00 to +0.04,
  faithfulness +0.00 to +0.06).
- At K = 50 every ranking reaches rescue >= 0.96 except the plain gradient (0.83-0.95 in the MoEs), RelP in Mixtral-8x22B (0.93)
  and exact single patches in Qwen3 (0.89). Faithfulness separates them further (Qwen3: RelP + input interpolation and the
  router-frozen input path 0.83, conductance 0.80, EAP-IG 0.77, RelP and the hybrid 0.76, IG over the activations 0.71, exact
  single patches 0.45, plain gradient 0.37).

## 3. X6: neuron-level method comparison

- **Scores, all discovery pairs** (`p10_neurons`): RelP and the plain gradient at endpoint B; IG over the inputs in both forms and
  RelP + input interpolation (8 steps). IG over the activations and the hybrid come from `p10_igact10`.
- **SVA held-out add-back** (`p10_naddback`): neurons under the four interventions, the protocol's routed mean baseline, budgets
  1-2,000, matched random sets.
- **CounterFact and l_bind**: neuron units at the two role positions, rescue / disruption (`scripts/relp_moe_p10_methods_run3.py`;
  l_bind with `scripts/relp_moe_p10_methods_run3b.py`, below). Mean-baseline keep / remove for neuron units on variable-length tasks
  is not implemented (section 7).
- Table `results/tables/relp_moe_p10_neurons.md`, figure `results/figures/relp_moe_p10_neurons_curves.png`
  (`... analyze.py neurons`); rows `results/relp_p10/neurons/naddback.parquet`.

**SVA, six models x four tasks** (signed rankings; mean of the tasks; rescue / faithfulness (keep) / remaining after removal; random
sets give 0.00 / 0.00 / 1.00 at every K shown):

| K = 50 neurons | Qwen3-30B-A3B | Mixtral-8x7B | OLMoE | Qwen3-4B | Mistral-7B | Llama-3.1-8B |
|---|---|---|---|---|---|---|
| RelP (endpoint B) | 0.61 / 0.30 / 0.41 | 0.54 / 0.01 / 0.51 | 0.68 / 0.71 / 0.36 | 0.82 / 0.14 / 0.16 | 0.78 / 0.51 / 0.28 | 0.92 / 0.47 / 0.15 |
| plain gradient (endpoint B) | 0.60 / 0.31 / 0.42 | 0.52 / 0.01 / 0.51 | 0.66 / 0.61 / 0.37 | 0.82 / 0.12 / 0.16 | 0.71 / 0.09 / 0.31 | 0.77 / 0.08 / 0.20 |
| IG over the inputs (EAP-IG, standard form) | 0.77 / 0.56 / 0.46 | 0.84 / 0.07 / 0.54 | 0.83 / 0.92 / 0.40 | 0.97 / 0.72 / 0.19 | 0.92 / 0.78 / 0.28 | 0.94 / 0.63 / 0.12 |
| IG over the inputs, path-integral form (= conductance) | 0.84 / 0.52 / 0.50 | 0.86 / 0.10 / 0.58 | 0.84 / 0.87 / 0.41 | 0.96 / 0.84 / 0.17 | 0.90 / 0.82 / 0.29 | 0.93 / 0.64 / 0.14 |
| RelP + input interpolation | 0.66 / 0.58 / 0.43 | 0.78 / 0.12 / 0.53 | 0.83 / 0.98 / 0.38 | 0.89 / 0.83 / 0.17 | 0.91 / 0.97 / 0.25 | 0.93 / 0.75 / 0.12 |
| IG over the activations (Marks et al.), from B | 0.68 / 0.53 / 0.45 | 0.73 / 0.03 / 0.56 | 0.72 / 0.80 / 0.35 | 0.92 / 0.35 / 0.20 | 0.82 / 0.35 / 0.31 | 0.90 / 0.28 / 0.20 |
| the same, from A | 0.69 / 0.52 / 0.46 | 0.75 / 0.04 / 0.56 | 0.74 / 0.85 / 0.35 | 0.92 / 0.37 / 0.20 | 0.85 / 0.40 / 0.31 | 0.93 / 0.38 / 0.17 |
| RelP + activation interpolation (hybrid) | 0.61 / 0.49 / 0.42 | 0.57 / 0.04 / 0.51 | 0.71 / 0.79 / 0.35 | 0.83 / 0.32 / 0.16 | 0.87 / 0.69 / 0.27 | 0.93 / 0.63 / 0.13 |

Neurons needed for 50 % / 80 % rescue (smallest budget on the grid 1, 5, 10, 20, 50, 100, 200, 500 reaching it; mean curve over the
tasks): EAP-IG and conductance 10-20 / 50-100 in Qwen3 and Mixtral-8x7B, against 50 / 200 for RelP and the plain gradient (Mixtral
gradient 50 / 500) and 50 / 100-200 for IG over the activations and the hybrid. In the dense models the input-path IGs need 5-20 /
10-50.

- **The expert-level order holds at neuron level.** Rescue: the input-path IGs lead or tie in every model (K = 50: +0.15 to +0.32
  over RelP in the MoEs), IG over the activations is in between, RelP, the plain gradient and the hybrid trail. The gap is largest in
  Mixtral-8x7B (0.84-0.86 vs 0.54), whose early site is one layer-0 expert with a large nonlinear effect (Phase 8).
- **Faithfulness (keep)** favours RelP + input interpolation (best or tied in all six models at K = 50), then the input-path IGs.
  The plain gradient is the worst in the dense models (0.08-0.12 vs 0.47-0.51 for RelP in Mistral / Llama), IG over the
  activations is weak in the dense models (0.28-0.40).
- **Completeness (remaining after removal; lower = more complete)** favours the one-point methods slightly: RelP 0.41 / 0.51 / 0.36
  vs conductance 0.50 / 0.58 / 0.41 (Qwen3 / Mixtral / OLMoE, K = 50). Removal of a top set is mostly a test of the late writers,
  which every method finds; the extra early neurons that the IGs rank high help rescue and keep, not removal.
- Mixtral-8x7B neurons are never faithful at these budgets (keep <= 0.12 at K = 50, <= 0.47 at K = 100): its decision is spread over
  many neurons of few experts that mean ablation removes together.

**CounterFact (Qwen3, Mixtral-8x7B; 175 held-out rows; neurons at the subject's last token and the final token).** Neuron sets at
the two role positions restore little: rescue at K = 1,000 is 0.27-0.32 (Qwen3) and 0.21-0.29 (Mixtral) for the signed rankings.
Qwen3 matches Phase 8's role-unit expert sets (0.32 at K = 20 experts); Mixtral stays below them (0.43-0.57). The methods tie or
nearly: RelP (endpoint B, signed) 0.32 / 0.29, EAP-IG 0.30 / 0.26, RelP + input interpolation 0.31 / 0.27, the plain gradient
0.31 / 0.24, conductance lowest (0.27 / 0.21); RelP's |value| order is much worse (0.20 / 0.11). The ceiling is set by the two role
positions (the earlier subject tokens are not units here), not by the method.

**l_bind (binding; five models; 224 held-out rows of 21-22 tokens; neurons at the changed token and the final token).**

Rescue at K = 50 / 200 / 1,000 neurons. Disruption gives the same numbers to two decimals. IG over the activations was not run
on l_bind.

| ranking | Qwen3-30B-A3B | Mixtral-8x7B | OLMoE | Qwen3-4B | Mistral-7B |
|---|---|---|---|---|---|
| IG over the inputs, path-integral form (= conductance) | 0.73 / 0.99 / 1.04 | 0.38 / 0.87 / 1.00 | 0.60 / 0.77 / 0.96 | 0.73 / 0.94 / 1.01 | 0.81 / 1.00 / 1.01 |
| IG over the inputs (EAP-IG, standard form) | 0.70 / 0.98 / 1.02 | 0.35 / 0.89 / 0.99 | 0.59 / 0.80 / 0.97 | 0.69 / 0.92 / 0.99 | 0.84 / 1.00 / 1.01 |
| plain gradient (endpoint B) | 0.37 / 0.59 / 0.79 | 0.25 / 0.41 / 0.63 | 0.57 / 0.77 / 1.01 | 0.37 / 0.61 / 0.86 | 0.30 / 0.47 / 0.78 |
| RelP (endpoint B, signed) | 0.08 / 0.11 / 0.26 | 0.06 / 0.11 / 0.23 | 0.09 / 0.17 / 0.32 | 0.09 / 0.21 / 0.34 | 0.12 / 0.21 / 0.33 |
| RelP + input interpolation | 0.08 / 0.10 / 0.25 | 0.06 / 0.12 / 0.23 | 0.09 / 0.17 / 0.34 | 0.09 / 0.21 / 0.39 | 0.12 / 0.21 / 0.33 |
| RelP, the protocol's \|value\| order | -0.48 / -0.69 / -0.75 | -0.41 / -0.94 / -1.38 | -0.45 / -0.57 / -0.45 | -0.64 / -0.76 / -0.66 | -0.82 / -1.17 / -1.31 |
| random (matched to RelP) | 0.01 / 0.00 / 0.01 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / -0.02 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |

- **This is the clearest early-site miss in the project, now at neuron level.**
  - The input-path IGs reach 50 % rescue with 50 neurons (Mixtral-8x7B: 100) and 80 % with 50-200 (OLMoE: 500).
  - RelP never reaches 50 %, even with 2,000 neurons. Adding input interpolation changes nothing: RelP and RelP + input
    interpolation correlate at 0.999-1.000 over neurons.
  - The plain gradient is in between and needs 100-500 neurons for 50 % (OLMoE: 50).
- **Where the units sit.**
  - The IGs' top 50 neurons are mostly at the changed (subject) token: 45 / 45 / 33 / 42 / 48 of 50 (Qwen3 / Mixtral / OLMoE /
    Qwen3-4B / Mistral). Many are in layers 0-4: 23 / 32 / 7 / 24 / 30. Qwen3's first picks are L0E110 and L2E070.
  - RelP's top 50 contains no subject-token neuron in any model. They are late final-token neurons (Qwen3 layers 43-44).
- **What the scores see at the subject token.** Summed discovery scores at the subject role:
  - conductance 12.4 / 13.5 / 5.1 / 17.3 / 19.2 logits;
  - plain gradient 0.5-1.9;
  - RelP 0.02-0.09.
  - The expert-level role scores of the Phase-9 runner show the same picture: RelP 0.02-0.05, RelP + 8-step input interpolation
    0.03-0.07, IG 2.7-13.7. So this is not an artefact of the neuron runner.
  - The no-half-rule variant also stays at 0.03-0.10, so the half rule is not the cause. The effect of the changed token is
    nonlinear along the path, which hurts every one-point method. RelP's other linearisations (frozen attention and normalisation)
    remove even the gradient's small share. Which rule is responsible was not tested: `relp_noattn` was not run on l_bind.
- **Rank by sign.** RelP's protocol order puts final-token neurons with large negative scores first. Their summed final-role scores
  are -1.8 to -2.9 logits in the four models other than OLMoE. Patching them pushes the margin the wrong way (-0.4 to -1.4), as
  Phase 9 found for expert-positions.

## 4. X10: cheap repair of RelP's early-site miss

**Question.** Does a single-pass rule, or RelP with only 2-4 interpolation steps, recover what RelP misses at the early site, at
RelP's cost or close to it? Judged as selectors: held-out rescue / faithfulness (keep) / remaining after removal at K = 5 / 20 / 50
(signed rankings), plus rank agreement on the discovery pairs. Layer-0 sums are a calibration diagnostic only.

**Candidates** (`moetrace.relp_moe_p10_methods.CF_RULES`; `docs/lit/relp_rules.md` 3.7):
- Single pass, at RelP's cost (one forward and one backward per pair and endpoint):
  - RelP-cf (`relp_cf`): the exact two-endpoint split of the gate product SiLU(g) x u, Δa·(b+b')/2 + Δb·(a+a')/2, instead of the
    half rule;
  - RelP-cf + routing weight (`relp_cf_rw`): the same split also for routing weight x expert output (top-k frozen);
  - gate detached (`relp_gatedet`): the authors' variant;
  - LXT router split (`relp_lxt`): AttnLRP / LXT's 1/2 router split;
  - no half rule (`relp_nohalf`), as a control.
- Few-step input interpolation: one 4-step input path gives, from the same forward, RelP + input interpolation and IG over the inputs
  with 1 / 2 / 4 steps, in both forms and with the endpoint anchored at B, at A or at both (trapezoid). The cost is about k + 1 RelP
  passes. Wall clock on Qwen3 simple (300 pairs): RelP's rule family 43 s per endpoint, the 4-step path with all of its coarse
  variants 114 s, Phase 9's 8-step path 260 s.
- Cells: SVA x 6 models (4 tasks each); CounterFact (Qwen3, Mixtral-8x7B); l_ioi / l_bind / e3_e2a (Qwen3, Mixtral-8x7B, OLMoE,
  Qwen3-4B, Mistral-7B). That makes 23 model x task-group cells.
- Outputs: `p10_cfrules`, `p10_path`, `p10_repair` (+ `kr/` on the other tasks). Table `results/tables/relp_moe_p10_repair.md`,
  figure `results/figures/relp_moe_p10_repair_curves.png`, rows `results/relp_p10/repair/{addback,early,rank_agreement}.parquet`.
  All 123 X10 run dirs are complete; ten first attempts of `p10_path` (Mixtral, the dense models) ran out of GPU memory, and their
  smaller-chunk retries passed.

**Overall (23 cells; held-out rescue, mean over cells; in brackets the number of cells within 0.05 of the best ranking):**

| ranking | K = 5 | K = 20 | K = 50 | remaining after removal, K = 20 (lower = better) |
|---|---|---|---|---|
| RelP (endpoint B) | 0.39 (8) | 0.74 (9) | 0.86 (15) | 0.38 |
| RelP + input interpolation, 2 steps | 0.46 (10) | 0.76 (14) | 0.87 (18) | 0.36 |
| RelP + input interpolation, 4 steps | 0.45 (9) | 0.75 (14) | 0.86 (18) | 0.37 |
| RelP-cf | 0.54 (13) | 0.77 (15) | 0.88 (19) | 0.37 |
| RelP-cf + routing weight | 0.52 (12) | 0.77 (15) | 0.88 (19) | 0.37 |
| no half rule | 0.54 (12) | 0.78 (14) | 0.88 (19) | 0.34 |
| gate detached | 0.38 (6) | 0.71 (11) | 0.86 (15) | 0.40 |
| LXT router split | 0.39 (8) | 0.69 (8) | 0.83 (15) | 0.42 |
| IG over the inputs, 2 steps | 0.70 (19) | 0.88 (22) | 0.94 (23) | 0.27 |
| IG over the inputs, 8 steps (conductance) | 0.71 (18) | 0.88 (21) | 0.94 (22) | 0.26 |
| exact single patches | 0.65 (15) | 0.80 (15) | 0.85 (15) | 0.34 |

**Answer.**
- **RelP-cf repairs the miss where it is the gate product, at RelP's cost, but not everywhere.** Share of the RelP-to-IG rescue gap
  that it closes, in the cells where the gap is >= 0.10:
  - SVA: 0.99-1.02 at K = 5 in Mixtral-8x7B, Qwen3-4B, Mistral-7B and Llama-3.1-8B; 1.07 at K = 20 in Qwen3 (rescue 0.97 vs RelP
    0.78, IG 0.96);
  - l_ioi: Mixtral-8x7B 0.98 (rescue 0.94 vs 0.11 at K = 5) and Mistral-7B 1.00;
  - e3_e2a: Mixtral-8x7B 0.48 at K = 5 and 0.83 at K = 20;
  - l_bind: 0.00 in all five models; OLMoE l_ioi: 0.01 at K = 5 and -0.79 at K = 20.
  - RelP-cf + routing weight is no better: it equals RelP-cf or is worse (Mixtral e3_e2a at K = 5: 0.44 vs 0.67). The
    routing-weight product is not where RelP loses the early site.
- **Where it repairs, it also helps faithfulness, but it can cost completeness.**
  - Keep at K = 20 on SVA: Qwen3 0.47 and Mixtral-8x7B 0.20, the best of all rankings (RelP 0.27 / 0.05, 8-step IG 0.36 / 0.09).
  - In Qwen3 the extra early units push late writers out of small sets. At K = 5, RelP-cf's rescue is 0.39 vs RelP's 0.45, and its
    remaining after removal is 0.77 vs 0.57 (K = 20: 0.45 vs 0.27).
- **No half rule alone** repairs much of it: it closes 0.80-1.03 of the SVA gap in Mixtral, Mistral-7B and Llama, but only 0.20 in
  Qwen3-4B, 0.08 in Qwen3 at K = 20 and 0.83 in Mixtral l_ioi. So in Mixtral, Mistral-7B and Llama the half rule is most of the
  miss; in Qwen3 and Qwen3-4B the counterfactual split of the gate product is needed.
- **RelP + 2 / 4-step input interpolation repairs only part of it.**
  - Gap closed on SVA at K = 5: Mixtral 1.00 (2 steps) / 0.79 (4 steps); Llama 1.02; Mistral-7B 0.30 / 0.19; Qwen3-4B 0.00.
    Qwen3 at K = 20: 0.21.
  - Gap closed on the other tasks: l_ioi in Mistral-7B 0.76; nothing on l_bind, on l_ioi in Mixtral (0.11) or on e3_e2a at K = 5.
  - More steps do not help (4 steps <= 2 steps): RelP's rules on the path damp the interpolated early effect (Phase 9; section 2).
  - Its strength is faithfulness. Keep at K = 20 on SVA: Mistral-7B 0.77, Llama 0.64, Qwen3-4B 1.03 and Qwen3 0.42, against RelP's
    0.31 / 0.43 / 0.77 / 0.27. With any number of steps (2, 4 or 8) RelP + input interpolation gives the best keep in the dense
    models.
- **Gate detached and the LXT router split never repair it and are often worse than RelP.** At K = 20: Qwen3 SVA gate detached 0.72;
  Mixtral SVA LXT 0.74 vs 0.94; Mixtral l_ioi 0.31-0.33 vs 0.92.
- **IG over the inputs with 2 steps is the cheap repair.** It closes 0.56-1.19 of every gap (median 1.00) at about 3 RelP passes,
  and 2 steps rank as well as 8. It is within 0.05 of the best ranking in 22 of 23 cells at K = 20.
  - It is not universally the best: Qwen3 e3_e2a at K = 5 gives 0.04 (2 steps) vs RelP 0.30; OLMoE e3_e2a 0.35 vs 0.46.
- **l_bind defeats every RelP variant** (rescue at K = 20, MoE: Qwen3 0.16-0.18, Mixtral 0.28 (no half rule 0.70), OLMoE 0.39-0.40;
  IG 0.72-1.00). This matches the neuron level (section 3): on l_bind RelP gives the changed token about zero score under every rule
  tested. The loss is therefore not in the gate product or the half rule but in RelP's other linearisations (frozen attention or
  normalisation; not isolated).
- **CounterFact:** all rankings within ±0.05 of each other (role units at two positions; no early-site gap to repair).

**Rank agreement on the discovery pairs** (SVA; unit means; `rank_agreement.parquet`; Pearson / top-20 overlap):
- Against conductance (8 steps):
  - RelP-cf 0.82-0.94 / 0.69-0.90, against RelP's 0.10-0.70 / 0.29-0.72 and RelP + 2 steps' 0.42-0.85 / 0.48-0.90.
  - The share of RelP-cf's top 20 at layers 0-2 matches conductance's (Qwen3 0.45 vs 0.43, Mixtral 0.34 vs 0.30, OLMoE 0.24 vs
    0.22). RelP's share is 0.00-0.06 and RelP + 2 steps' 0.09-0.17.
  - IG with 2 / 4 steps agrees with 8 steps at Pearson 0.71-0.98 / 0.79-0.99 (top-20 0.84-0.96 / 0.91-0.99).
- Against exact single patches:
  - RelP-cf moves away: top-20 overlap 0.33-0.78 vs RelP's 0.88-0.96.
  - This is the same split as in sections 1-1b: exact single patches miss joint early effects, so agreement with them is not the
    target where the early site is a coalition.

**Calibration (diagnostic only).** Summed scores at layer 0 and the changed token, over the exact whole layer-0 patch, in Qwen3 /
Mixtral-8x7B / Mistral-7B / Llama-3.1-8B:

| scores | ratio |
|---|---|
| RelP | 0.03 / 0.02 / 0.09 / 0.05 |
| gate detached, LXT | <= 0.03 |
| no half rule | 0.11 / 0.25 / 2.0 / 0.60 |
| RelP + input interpolation, 2 steps | 0.15 / 0.13 / 0.41 / 0.32 |
| RelP-cf | 1.3 / 2.3 / 15.4 / 13.9 |
| IG over the inputs, 2 steps | 1.9 / 1.9 / 4.8 / 2.2 |

- RelP-cf's scores are not a calibrated decomposition: in the dense models they overshoot more than tenfold. It is useful as a
  ranking only.
- OLMoE (no early site; the denominator is near 0) and Qwen3-4B (few-step IG gives 0.27-0.31 while its rankings are perfect, likely a
  quadrature effect of the sharp layer-0 step) are left out of this ratio.

**Take-away for the paper.**
- One single-pass change to RelP, the counterfactual split of the gate product (RelP-cf), brings RelP to IG's level on SVA and l_ioi
  at no extra cost.
- It does not fix l_bind, where RelP's frozen attention and normalisation path is the likely culprit.
- 2-step IG over the inputs is the robust cheap choice, at about 3x RelP's cost.

## 6. Run status (2026-11-29; nothing running)

| chain | what | state |
|---|---|---|
| `scripts/relp_moe_p10_methods_chain_x8m22.sh`, `..._m22signed.sh` | X8 and signed add-back on Mixtral-8x22B | done 2026-11-24 07:40Z (checkpoint released) |
| `scripts/relp_moe_p10_methods_chain_main.sh` | X8 on six models, X2, X6 (SVA, CounterFact, l_bind) | ended 2026-11-25 14:12Z with 4 failures, all l_bind neuron add-backs (out of GPU memory: qwen3, mixtral, olmoe, mistral7b); re-run below |
| `scripts/relp_moe_p10_methods_chain_fix.sh` | the failed l_bind neuron add-backs with the memory-bounded runner | done 14:22Z, 0 failures; all five l_bind cells complete (qwen3_4b ran under run3) |
| `scripts/relp_moe_p10_methods_chain_repair.sh` | low priority (`p10lo-`): exact Qwen3 X8 sub-games (simple, nounpp), then X10 (SVA x 6 models; CounterFact, l_ioi, l_bind, e3_e2a x 5 models) | done: sub-games 2026-11-25 16:59Z, X10 SVA 2026-11-26 01:43Z, other tasks 18:26Z (`repair chain DONE`); 0 failures after retries (10 first `p10_path` attempts ran out of GPU memory and passed with smaller chunks) |

**Out-of-memory fix for the neuron add-back (2026-11-25).** On l_bind every held-out row has the same length, so all 224 rows form
one bucket, and run3 held 40 labels x 2 interventions x 224 rows in one streamed pass. `--bucket-batch` cannot split that.
- `scripts/relp_moe_p10_methods_run3b.py` (command `naddback`) forms exactly run3's evaluation groups: 40-label chunks, then
  `max(1, 1040 // n)` specs per group inside `evaluate_roles_n`. It spreads the groups of each (chunk, bucket) over lockstep
  clients and passes under `--pass-gb` (default 4 GB, estimated at (k I + k H) x 2 bytes per token-row).
- Lockstep clients never run concurrently and every group is its own batch, so the margins are those of an unbounded run3 pass.
  The output (`interventions.parquet`, same columns, same record order) is read unchanged by the analysis scripts.
- **Checks** (`scripts/relp_moe_p10_methods_run3b_check.py`): OLMoE l_bind smoke (24 rows; run3 vs run3b in 5 passes), 4,320
  records bit-identical; the complete qwen3/counterfact cell (run3b at 1 GB in 16 passes vs the existing run3 output), 31,500
  records with the same keys and order and max |difference| 0 (`logs/relp_moe_p10_methods_run3b_check.json`;
  copy in `results/relp_p8/qwen3/counterfact/p10_naddback_check3b`).
- Run times: Qwen3 9 min, Mixtral-8x7B 27 min, OLMoE 2.5 min, Mistral-7B 5 min.

Every chain is resumable: complete run dirs are skipped, incomplete ones are moved aside. Failures are logged to `logs/PROGRESS.md`
as `[p10-methods] FAIL ...`; chain log `logs/relp_moe_p10_methods_chain.log`; job logs `logs/relp_moe_p10_methods_jobs_<model>.log`.
Last full analysis: `scripts/relp_moe_p10_methods_analyze.py all` on 2026-11-29 (all X2 / X6 / X10 data) and
`scripts/relp_moe_p10_methods_x8_analyze.py` (X8; Qwen3 sub-games via `--sub p10_x8sub`, run by the repair chain). `... analyze.py
repair` also writes rank agreement with exact single patches, conductance and EAP-IG (`results/relp_p10/repair/rank_agreement.parquet`).
GPU time of all p10-methods jobs (`logs/gpu_queue.log`): about 34 GPU-h. By item: X8 ~2.2 (incl. Mixtral-8x22B and the Qwen3
sub-games), X2 ~4.5, X6 ~8.4, X10 ~19, of which 10.7 h are the keep / remove add-backs on the other tasks.

## 7. Caveats and deviations

- **X8 players.** The players are the experts routed in A or B (6-9 per pair in Mixtral), not "2 per layer". The full coalition is
  then exactly the whole-MoE-output patch of layers 0-2.
- **Sampled cells (Qwen3, OLMoE).** Only antithetic Monte-Carlo Shapley values (with SE) and synergy at the empty / full set are
  available; the Shapley interaction index needs exhaustive cells. For Qwen3 an exact sub-game is added (top 8 units by sampled
  Shapley value, other units unpatched; `p10_x8sub`, table `relp_moe_p10_shapley_qwen3sub8.md`). Its interaction indices describe
  the sub-game, not the full 25-30-unit game. Greedy runs as separate passes (8 steps), so its values carry
  bf16 noise between passes (OLMoE smoke: about 0.02 logits).
- **Pair counts for IG over the activations.** 60 pairs for Qwen3 / Mixtral and 100 elsewhere, against 300 for the input-path
  methods; this handicaps its held-out rankings (as in Phase 9).
- **Neuron-level keep / remove** on CounterFact / l_bind is not implemented; only rescue / disruption. IG over the activations and
  the hybrid have neuron scores only on SVA (`p10_igact10`), so they are missing from the CounterFact / l_bind neuron tables.
- **Counterfactual product rules.**
  - The partner's g' and u' are computed with the same expert's weights from the partner token's MoE input, also when the partner
    does not route to that expert.
  - In dense models relp_cf_rw equals relp_cf (routing weight 1), and relp_lxt halves the MLP branch (no router to take the other
    half).
- **X10.**
  - Rank agreement is computed on SVA only. The other tasks' scores are role-unit arrays, judged by held-out curves only.
  - Keep / remove on the other tasks use role units with the calibration clean mean by position class (`relp_moe_p10_eval`). Keep is
    near 0 there for every ranking, so only rescue and removal separate the methods.
  - RelP-cf's summed scores are not calibrated (up to 15 times the exact layer-0 effect in the dense models). Use it as a ranking only.
  - The l_bind failure of every RelP variant is attributed to RelP's frozen attention or normalisation by elimination (half rule, gate
    product and router products ruled out); `relp_noattn` / `relp_nonorm` were not run on l_bind.
  - Few-step IG underestimates the layer-0 sum in Qwen3-4B (0.27-0.31) while its rankings are perfect; not investigated.

