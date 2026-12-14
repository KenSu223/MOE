# Phase 11, theory: the coalition finding formalised, IG vs Shapley, and discussion hypotheses

Agent p11-theory. Plan: `docs/relp_moe_phase11_plan.md`, items A2, X5 + A5, A6, A7, W1, W2 (sections 7-9; ownership section 12). The
team asked to "formalize our [coalition] finding", for the "pros and cons of using IG / Shapley values over input interpolation", and for
hypotheses in the discussion. Code: `scripts/relp_p11_theory_path.py` (X5, GPU), `scripts/relp_p11_theory_nec.py` (necessity check, GPU),
`scripts/relp_p11_theory_analyze.py` (A2 / A5 / A6 / A7, CPU), chains `scripts/relp_p11_theory_chain{,2}.sh`. Rows in
`results/relp_p11/theory/`, tables `results/tables/relp_moe_p11_theory_{a2,a5,a6,a7}.md`, figures `results/figures/relp_moe_p11_theory_*.png`.

Status: see section 0.

## 0. Summary

Status 2026-12-14 03:40Z: A2, A5 (six models), A6, A7 (ii)-(iv), W1, W2 done; the A7 (i) necessity check is queued (chain 2, low
priority) and analyses itself (section 9).

- **A2, formalised classes.** The Harsanyi spectrum separates the early sites by the ORDER of the interaction: order 1 (one unit;
  Mixtral-8x7B, Qwen3-4B, Llama-3.1-8B: singles 0.99-1.01 of v(N)); order 2 that saturates at order 3 (Mistral-7B +1.48 / -0.87,
  Mixtral-8x22B +1.04; two units reach 80 %); high order (Qwen3: orders 1-2 carry 0.03-0.04, five of eight units needed for 80 %);
  none (OLMoE, v(N) / D 0.03). Stated criteria reproduce the Phase-10 labels; the one-unit predictor (largest layer-0 share of the residual
  difference >= 0.4) agrees with the class in 92 % of 960 pairs (between models, not within).
- **W1.** Definitions (site game, Harsanyi dividends, multilinear extension), Proposition 1 (Owen, classical) with what single patches,
  endpoint gradients and Banzhaf see, Corollary 1 (unanimity, symmetric threshold, single-index threshold), Proposition 2 (path attribution
  along any monotone network path = random-order value of independent switching times; synchronous -> Shapley; step switching -> one
  marginal vector; synergy terms go to the LAST switcher, redundancy to the first; classical in substance), bridge assumptions B1-B5 and
  three remarks (non-multilinear response, cross-layer mediation, site not carrying the change), the semivalue / duality vocabulary,
  Proposition 3 (ours: IG over the activations of one layer = Shapley of the layer's restricted game; drops every cross-layer dividend),
  Observation 2 (tests in Harsanyi form + the freezing term); all proofs written out.
- **A6.** IG over the activations computes the per-layer game: relays get 0.04-0.11 of their Shapley credit, as Proposition 3 predicts
  (0.04 / 0.12); in Mistral-7B it agrees with the restricted game at 0.95 and with Shapley at 0.75. The input path keeps cross-layer terms
  (EAP-IG 0.93) but double-counts mediated effects (relays 0.4-9x their share).
- **A5 (six models, Mixtral-8x22B deleted).** Units of a site switch close together on the input path (|phi|-weighted SD of switching
  points 0.005-0.03; Qwen3 0.066, about one grid step; a quarter of the MoE units switch by routing, at the same alpha). The value implied
  by the measured switching equals Shapley (exhaustive games r 0.99-1.00; Qwen3 0.91 between two Monte-Carlo estimates), and IG does not
  track it better than Shapley (Qwen3 EAP-IG 0.73 vs 0.81): asynchrony explains none of the IG-Shapley gap, in Qwen3 included. The gap
  comes from the step-like (non-multilinear) response and from relays. Proposition 2 is a boundary our sites stay inside.
- **A7.** (i) OLMoE: the early units write as little as Qwen3's and Mistral's at layer 0, but by layer 2 the embedding still carries 0.64
  of the difference (others <= 0.24); the margin is still a step along the path, read from the embedding path ("no threshold" rejected).
  (ii) neurons for 80 % follow the total neuron pool per layer, not the active pool. (iii) Qwen3 e3_e2a: the path is monotone (rejected);
  IG's top 5 are members of the early near-unanimity coalition (incomplete coalition; IG recovers at K = 20 / 50). (iv) RelP-cf's
  overshoot is not depth (Spearman -0.78); it is 5-23x the no-half-rule scale in every model.
- **W2.** Pros / cons table with theory and our numbers per row (axioms, interaction terms counted, path, baseline, off-distribution
  points, router switches, cost, credit vs selection, Banzhaf, noise).

## 1. Setting and vocabulary (used in every section)

- **Site game** (Phase 10 X8): for a pair (A = the sentence whose answer counts positive, B = its twin), the players N are the units at
  the changed token in layers 0-2 (MoE: every expert routed there in A or B; dense: the MLP of each layer). v(S) = F(B with the units of
  S replaced by their A contributions) - F(B); everything else is recomputed (downstream routing included). D = F(A) - F(B); site share
  = v(N) / D. 40 discovery pairs per SVA task; exhaustive (all 2^n subsets) for Mixtral-8x7B, Mixtral-8x22B and the dense models,
  sampled for Qwen3-30B-A3B and OLMoE (singles, pairs, leave-one-out, leave-two-out, 100 antithetic permutations), plus Qwen3's exact
  8-unit sub-games (`p10_x8sub`, simple / nounpp).
- **Harsanyi dividend** d(T) = sum over S in T of (-1)^{|T|-|S|} v(S) (Moebius transform); v(S) = sum over T in S of d(T). Order of a
  dividend = |T|. Order-1 mass = sum of single patches; order-2 mass = sum of pairwise synergies v(ij) - v(i) - v(j).
- Sign convention: d(T) > 0 = synergy (complementary, AND-like), d(T) < 0 = redundancy (OR-like correction), as in Grabisch and shapiq
  (`docs/lit/coalitions_interactions.md` section 2).

## 2. A2: the Harsanyi spectrum of each early site

Table `results/tables/relp_moe_p11_theory_a2.md`, rows `results/relp_p11/theory/a2_pairs.parquet`, figure
`results/figures/relp_moe_p11_theory_a2.png`. 40 pairs x 4 SVA tasks per model; shares are ratios of sums over pairs.

**Spectrum.** Share of the joint effect v(N) carried by dividends of each order (signed):

| model | site share v(N) / D | order 1 (= sum of singles) | order 2 | order >= 3 | best 3-set / v(N) | k80 (median) |
|---|---|---|---|---|---|---|
| Mixtral-8x7B | 0.99 | +0.99 | +0.10 | -0.09 | 1.00 | 1 |
| Qwen3-4B (dense) | 0.99 | +1.01 | +0.01 | -0.01 | 1.00 | 1 |
| Llama-3.1-8B (dense) | 0.96 | +0.99 | +0.14 | -0.13 | 1.00 | 1 |
| Mistral-7B (dense) | 0.96 | +0.39 | +1.48 | -0.87 | 1.00 | 2 (of 3) |
| Mixtral-8x22B | 0.98 | +0.11 | +1.04 | -0.14 | 0.87 | 2 |
| Qwen3-30B-A3B, exact 8-unit sub-game | 0.93 | +0.03 | +0.01 | +0.96 | 0.16 | 5 |
| Qwen3-30B-A3B, sampled 28-unit game | 0.97 | +0.03 | -0.12 | +1.08 | - | - |
| OLMoE-1B-7B | 0.03 | (bf16 noise) | | | | |

k80 = the smallest K whose best K-set reaches 0.8 v(N) (exhaustive games only).

- **Three kinds of site, separated by the ORDER of the interaction, not only by its size.**
  - *Order 1 (one unit, additive)*: Mixtral-8x7B, Qwen3-4B, Llama-3.1-8B. Singles sum to 0.99-1.01 of v(N); higher orders cancel to
    within 0.15.
  - *Order 2 with redundancy at order 3 (pairwise complementarity that saturates)*: Mistral-7B (order 2 +1.48, order 3 -0.87; the largest
    higher-order dividend is the triple, median -0.65 to -0.95 of v(N)) and Mixtral-8x22B (order 2 +1.04). Two units suffice for 80 %
    (k80 = 2). Where the order-2 mass sits (mean per pair, share of v(N)): Mixtral-8x22B within layer 0 0.54 (L0E007 with the
    number-dependent second slot: E5 0.21, E4 0.13, E2 0.13, E3 0.06) and across layers 0.46 (L0 x L1 0.26, L0 x L2 0.20; L0E007 with
    L2E001 / L1E007 / L1E002, 0.07-0.09 each); Mistral-7B L0 x L1 0.59, L0 x L2 0.58, L1 x L2 0.34.
  - *High order (near-unanimity)*: Qwen3-30B-A3B. Orders 1 and 2 together carry 0.03-0.04 of v(N); orders >= 3 carry 0.96 (sub-game) to
    1.08 (full game); the largest single dividend of the sub-game is the full 8-unit term (median +1.7 / +3.0 of v(N) for nounpp /
    simple, compensated by alternating lower-order terms). k80 = 5 of 8 units; the best 3-set gives 0.16.
- **Noise.** bf16 noise of one subset value eps = 0.02-0.06 logits (0.15 in Qwen3; SD of Phase-7 vs X8 single patches / sqrt 2). The
  Moebius transform amplifies it by 2^{|T|/2} per dividend, so the order >= 3 split of a single Mixtral / Qwen3 pair is noisy (per-pair
  SD of the order-3 share 0.4-0.8 in Mixtral-8x22B, 1.5-2.2 in the Qwen3 sub-game; parametric bootstrap, 200 draws). Orders 1 and 2 are
  robust (per-pair SD <= 0.06 and <= 0.3; ratios over 40 pairs divide these by about 6), and so is "order >= 3" computed as the remainder
  1 - order 1 - order 2. The absolute |d| mass at orders >= 2 is noise-dominated in Mixtral-8x7B (0.73 measured vs 0.48 from pure noise)
  and is reported only as a diagnostic.

**Classes by stated criteria** (per pair, tested in this order; `classify` in the script):
1. **none**: v(N) / D < 0.2 (the site carries less than a fifth of the paired difference);
2. **one-unit**: the best single patch >= 0.8 v(N);
3. **additive**: sum of singles 0.8-1.2 v(N) with no dominant unit;
4. **threshold**: sum of singles < 0.5 v(N) (interaction terms carry more than half of the joint effect);
5. **redundant**: sum of singles > 1.2 v(N);
6. **mixed**: otherwise (sum of singles 0.5-0.8 v(N)).

| model | one-unit | additive | mixed | threshold | none | majority |
|---|---|---|---|---|---|---|
| Mixtral-8x7B | 0.98 | 0.01 | 0.01 | 0.00 | 0.00 | one-unit |
| Qwen3-4B (dense) | 0.99 | 0.01 | 0.00 | 0.00 | 0.00 | one-unit |
| Llama-3.1-8B (dense) | 0.94 | 0.02 | 0.04 | 0.00 | 0.00 | one-unit |
| Mistral-7B (dense) | 0.19 | 0.02 | 0.14 | 0.65 | 0.00 | threshold |
| Mixtral-8x22B | 0.07 | 0.01 | 0.01 | 0.91 | 0.00 | threshold |
| Qwen3-30B-A3B (sampled game) | 0.00 | 0.03 | 0.04 | 0.92 | 0.00 | threshold |
| Qwen3-30B-A3B (exact sub-game) | 0.00 | 0.00 | 0.01 | 0.97 | 0.01 | threshold |
| OLMoE-1B-7B | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | none |

Pairwise interaction indices are not used for the classes: a symmetric k-out-of-n threshold game has zero Shapley pair interactions for 2 <= k <= n - 1 (section 5.3b), so the spectrum by order and the per-size profile are the classifiers.

The Phase-10 labels survive as stated criteria, with one refinement: "threshold" covers two different orders (pairwise in Mistral-7B and
Mixtral-8x22B, high-order in Qwen3), and the order predicts how many units a set needs (k80 = 2 vs 5). Per task the majority class is the
model's class in 27 of 28 cells; Mistral-7B is threshold in 50-57 % of simple / nounpp / rc pairs (one-unit in most of the rest) and 97 %
of within_rc.

**The one-unit predictor** (largest share of the residual A - B difference after layer 0 written by one unit, <dc_u, dh0> / |dh0|^2;
MoE from the Phase-10 early probe, dense from the X5 base rows):

- Across the 960 pairs with a site, it predicts the class: Spearman with the best single patch / v(N) +0.78, with the order-1 share
  +0.71. The rule "one-unit if the top share >= 0.4" agrees with the game's class in 92 % of pairs (0.84 at t = 0.3, 0.81 at t = 0.5).
  Model medians: Qwen3-4B 0.86, Mixtral-8x7B 0.62, Llama-3.1-8B 0.47 (all one-unit); Mistral-7B 0.31, Mixtral-8x22B 0.30, Qwen3 0.08
  (all threshold).
- Within a model it predicts little (Spearman -0.19 to +0.32): pairs of one model differ little in how the write is divided, so the
  predictor is a property of the model (how the layer-0 write is split among units and the embedding), not of the pair.
- Caveat: the top share in Mixtral-8x22B can be large while the unit does nothing alone (simple pair 0: L0E002 writes 0.57 of dh0, single
  patch 0.03 logits, Shapley value 2.0): writing a large share is necessary but not sufficient for a one-unit site, since the read is a
  threshold on the sum (section 5, Corollary 1c).

## 3. A6: which units each IG moves together

Table `results/tables/relp_moe_p11_theory_a6.md`, rows `results/relp_p11/theory/a6_{units,pairs}.parquet`. Method scores and Shapley
values from `results/relp_p10/shapley/x8_units.parquet` (IG over the activations: 10 steps, layers 0-2, Phase 10 `p10_igact_l02`).

**Question** (paper plan 7.3.2). IG over the activations (Marks et al.) interpolates one layer's output at a time, with the earlier layers
at B and the later layers live. Does it track the Shapley value within a layer and miss coalitions that span layers 0-2?

**Prediction from the theory** (section 5, Proposition 3): for the units of layer l it computes, when the game is multilinear, the
Shapley value psi of the game restricted to that layer's units, psi_u = sum over T containing u with T inside layer l of d(T) / |T|. It
keeps every within-layer dividend and drops every dividend that spans layers. psi is computed exactly from the X8 subsets.

**Agreement** (exhaustive games, pairs with a site; Pearson over a pair's units, mean over pairs; phi = full-game Shapley):

| model | psi vs phi | IG over the activations vs phi / vs psi | from the clean run vs phi / psi | EAP-IG (input path) vs phi / psi | single patch vs phi / psi |
|---|---|---|---|---|---|
| Mixtral-8x7B | 1.00 | 0.97 / 0.98 | 0.98 / 0.98 | 0.95 / 0.94 | 1.00 / 1.00 |
| Qwen3-4B (dense) | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.98 / 0.98 | 1.00 / 1.00 |
| Llama-3.1-8B (dense) | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.99 / 0.99 | 1.00 / 1.00 |
| Mistral-7B (dense) | 0.79 | 0.75 / **0.95** | 0.86 / 0.95 | **0.93** / 0.76 | 0.80 / 0.99 |
| Mixtral-8x22B | 0.82 | 0.88 / 0.87 | 0.94 / 0.91 | **0.93** / 0.80 | 0.38 / 0.39 |

**Credit given to the relays** (layer-1 and layer-2 units; method sum / Shapley sum, ratio of sums over pairs with a site):

| model | Shapley share of layers 1-2 | psi (prediction) | IG over the activations (from B / from A) | EAP-IG | conductance | single patch |
|---|---|---|---|---|---|---|
| Mixtral-8x7B | 0.11 | 0.29 | 0.24 / 0.37 | 2.37 | 5.80 | 0.10 |
| Llama-3.1-8B (dense) | 0.08 | 0.54 | 0.53 / 0.64 | 3.91 | 9.36 | 0.54 |
| Mistral-7B (dense) | 0.38 | 0.12 | 0.11 / 0.15 | 1.29 | 2.87 | 0.12 |
| Mixtral-8x22B | 0.25 | 0.04 | 0.04 / 0.05 | 0.89 | 1.68 | 0.02 |
| Qwen3-30B-A3B (sampled) | 0.48 | - | 0.09 / 0.16 | 0.41 | 1.07 | 0.00 |

**Answer.**
- **Yes: IG over the activations computes the per-layer game.** Where the site spans layers (Mistral-7B, Mixtral-8x22B, Qwen3: relays
  hold 0.25-0.48 of the Shapley mass) it gives the relays 0.04-0.11 of their Shapley credit (from A 0.05-0.16), exactly what the
  restricted game predicts (psi 0.04 / 0.12 vs IG 0.04 / 0.11 in Mixtral-8x22B / Mistral-7B), and it agrees with psi better than with
  phi in Mistral-7B (0.95 vs 0.75). In Mixtral-8x22B 0.54 of the order-2 mass is within layer 0, so psi and phi still agree at 0.82 and
  IG over the activations tracks both (0.87-0.94); within layer 0 its agreement with phi is 0.89 on the threshold pairs.
- **In the dense chain the per-layer game is the single patch.** With one unit per layer, the restricted game of a layer is the unit's
  single patch (psi = single patch, r 0.99 in Mistral-7B), so IG over the activations inherits the single patch's blindness to the
  cross-layer coalition: 0.75 vs phi, as single patches (0.80).
- **The input path moves all layers together**, so EAP-IG keeps the cross-layer terms (0.93 vs phi in Mistral-7B and Mixtral-8x22B) but,
  being a path method across a chain, it double-counts mediated effects: relays receive 0.41-3.9 of their Shapley credit under EAP-IG and
  1.07-9.4 under conductance (Remark 2 in section 5: the layer-0 unit's gradient includes the path through the relay, and the relay's own
  movement includes its response to layer 0). This is a calibration error; the ranking survives (r 0.93).
- **By class** (pooled, exhaustive): one-unit pairs (510) IG over the activations 0.99 / EAP-IG 0.98 / single 1.00; threshold pairs
  (250) 0.77 / 0.93 / 0.47. So the activation-path variant is as good as the input path where one unit or one layer carries the site
  and falls behind where the coalition spans layers.
- Layer-0 under-crediting in Mixtral-8x22B (IG over the activations gives layer 0 0.44 of its Shapley sum from B, 0.67 from A; psi
  1.03) is a quadrature effect of the 10-step left sum on a step (Phase 10: its layer-0 completeness is 0.43 from B, 0.72 from A), not a
  coalition effect.

## 4. A5: the boundary of IG = Shapley (X5 path states)

Table `results/tables/relp_moe_p11_theory_a5.md`, rows `results/relp_p11/theory/a5_{pairs,units,path}.parquet` and `a5b_*`, figure
`results/figures/relp_moe_p11_theory_a5.png`.

**X5 run** (`scripts/relp_p11_theory_path.py`, chain `scripts/relp_p11_theory_chain.sh`, one low-priority GPU job per model, all four SVA
tasks in one streamed pass; Mixtral-8x22B was deleted on 2026-11-24 and is skipped; its X8 data stay in A2 / A6). For the 40 X8 pairs per
task: 17 points of the straight input path from B to A (alpha = j / 16, embeddings built exactly as `relp_moe_p8.path_forward`), natural
forward with live routing, and at layers 0-2 at the changed token every routed expert's contribution, the attention output and the
incoming residual; the margin after the last layer. Checks (`run_meta.json` per model): the replicated layer equals the engine's
`m.layer` bit for bit; the base rows' margins equal the X8 margins exactly (max |difference| 0.0); the X8 unit sets are reproduced
(0 routing mismatches); path step 0 / step 16 vs the base B / A rows (other batch composition): unit outputs median relative difference
0.8-1.3 % with routing flips in 0-1 % of units, margins within 0.05-0.47 logits (bf16 batch-composition noise, the known floor).

**Unit coordinate and switching point.** x_u(alpha) = <c_u(alpha) - c_u(B), Delta_u> / |Delta_u|^2 with Delta_u the path's own end-to-end
change; switching point alpha_u = first alpha with x_u >= 0.5 (linear interpolation). Spread = SD of alpha_u weighted by |phi_u|.

**4.1 The units of a site switch together** (pairs with a site):

| model | |phi|-weighted SD of alpha_u (median) | range of alpha_u over units with |phi| >= 0.05 v(N) (median) | units whose routing switches on the path | off-segment distance at alpha = 0.5 (median, share of |Delta_u|) | alpha where the margin reaches 50 % (median) |
|---|---|---|---|---|---|
| Mixtral-8x7B | 0.028 | 0.000 | 0.25 | 0.21 | 0.51 |
| Qwen3-4B (dense) | 0.009 | 0.000 | 0.00 | 0.27 | 0.54 |
| Llama-3.1-8B (dense) | 0.005 | 0.000 | 0.00 | 0.43 | 0.50 |
| Mistral-7B (dense) | 0.009 | 0.023 | 0.00 | 0.21 | 0.49 |
| OLMoE-1B-7B (no site) | 0.101 | 0.444 | 0.31 | 0.25 | 0.50 |
| Qwen3-30B-A3B | 0.066 | 0.138 | 0.27 | 0.22 | 0.49 |

- In every model with a site the units that matter cross 50 % of their change within about one grid step of each other (1 / 16 =
  0.0625), around alpha = 0.5, where the margin itself steps. A quarter of Mixtral-8x7B's units switch by routing (an expert enters or
  leaves the top-2 set on the path): those are step functions (Proposition 2 (v)), but they switch at the same alpha as the rest.
- B3 (segment motion) holds only roughly: at alpha = 0.5 a unit's contribution is 0.21-0.43 |Delta_u| away from its segment (the
  coordinate is a projection; the curve bends in the hidden space).

**4.2 The multilinear model along the measured path** (exhaustive games, pairs with a site):

| model | fit r: network margin F(alpha) vs f(x(alpha)) (median) | mean |F - f| / v(N) (median) | r(MPV, phi) | r(conductance, MPV) / r(conductance, phi) | r(EAP-IG, MPV) / r(EAP-IG, phi) |
|---|---|---|---|---|---|
| Mixtral-8x7B | 0.91 | 0.20 | 1.00 | 0.89 / 0.89 | 0.95 / 0.95 |
| Qwen3-4B (dense) | 0.90 | 0.20 | 1.00 | 0.98 / 0.98 | 0.98 / 0.98 |
| Llama-3.1-8B (dense) | 0.91 | 0.20 | 1.00 | 0.93 / 0.93 | 0.99 / 0.99 |
| Mistral-7B (dense) | 0.93 | 0.18 | 0.99 | 0.92 / 0.94 | 0.91 / 0.93 |

MPV = int grad_u f(x(alpha)) dx_u(alpha), the path value of Proposition 2 on the game's multilinear extension along the measured curves
(exact Gauss-Legendre quadrature on the piecewise-linear path; on the diagonal it reproduces the Shapley values to 4e-15 logits).

- **Asynchrony explains none of the IG-Shapley gap in these models.** With synchronous switching Proposition 2 (iv) predicts MPV = phi,
  and it is (r 0.99-1.00; sum |MPV - phi| <= 0.03 v(N)). The remaining disagreement of IG with phi (r 0.89-0.99) is therefore the other
  bridge assumptions: B4 (the network's margin along its path is a sharper step than the multilinear extension at the measured unit
  coordinates: r 0.90-0.93, mean error 0.18-0.20 v(N); Remark 1) and B2 (relays: conductance over-credits them, A6 / Remark 2).
- **Prediction "agreement falls as switching spreads"**: inside one model there is too little spread to test it (Spearman between spread
  and per-pair agreement -0.23 to +0.24, different signs by model and method); pooled over models (-0.28 for EAP-IG) it reflects the
  model differences, not the mechanism. **Sign of the bias**: no consistent sign (Spearman of alpha_u vs conductance - phi between -0.12
  and +0.04 in the one-unit models and -0.07 in Mistral-7B's threshold pairs), as expected when the switching times coincide.
- **Conductance vs EAP-IG** (L3's prediction that the path-integral form departs more under asynchrony): conductance trails EAP-IG in
  Mixtral-8x7B (0.89 vs 0.95) and Llama-3.1-8B (0.93 vs 0.99), equal elsewhere; with synchronous switching the gap comes from
  conductance's over-crediting of relays (Remark 2), not from asynchrony.

**4.3 Qwen3-30B-A3B (the near-unanimity site).** Path states in (2026-12-14 03:26Z; checks as above: bit-exact layer, base margins =
X8, 0 unit mismatches). Its units switch less synchronously than anywhere else (|phi|-weighted SD 0.066, about one grid step; range over
the units that matter 0.14; 27 % of units switch by routing; max backtrack of a unit's progress 0.08), yet inside Qwen3 the spread does
not predict the per-pair agreement with phi (Spearman +0.01 EAP-IG, -0.12 conductance; threshold pairs -0.00 / -0.10) and switching time
has no sign relation to IG - phi (-0.03 / -0.02 over 4,076 units of threshold pairs). Pooled over the six models the spread does go with
lower agreement (EAP-IG -0.58), but that is the model contrast (Qwen3 has both the widest spread and the lowest agreement), confounded
with the order of its game. The random-order test decides whether the spread that exists matters.

**4.4 The random-order test (X5b; `results/tables/relp_moe_p11_theory_a5.md` section 5).** For every pair, 100 orders were drawn from
the units' monotone switching curves (independent switching times, Proposition 2 (iii)) and their prefixes patched on the true game
(`scripts/relp_p11_theory_ro.py`, 95,000-98,000 coalitions per task, 460 s of GPU, base margins = X8 exactly). RO = the mean marginal
vector = what conductance would be if the network were multilinear in the unit coordinates with the measured switching.

| model | pairs | RO vs exact MPV | RO vs phi | EAP-IG vs RO / vs phi | conductance vs RO / vs phi | IG over the activations vs RO / vs phi |
|---|---|---|---|---|---|---|
| Mixtral-8x7B | 160 | 1.00 | 1.00 | 0.95 / 0.95 | 0.89 / 0.89 | 0.97 / 0.97 |
| Mistral-7B (dense) | 160 | 0.94 | 0.94 | 0.88 / 0.93 | 0.88 / 0.94 | 0.72 / 0.75 |
| Qwen3-30B-A3B | 160 | (sampled game) | 0.91 | 0.73 / 0.81 | 0.83 / 0.82 | 0.52 / 0.62 |

- **In Qwen3 too, the switching-implied value is the Shapley value up to sampling noise** (r 0.91 between two 100-order Monte-Carlo
  estimates; Mistral-7B with exhaustive values 0.94), and IG does NOT follow it better than it follows phi (EAP-IG 0.73 vs 0.81,
  conductance 0.83 vs 0.82); the sign test is flat (RO - phi +0.04, conductance - phi -0.02 over 4,076 units).
- **Verdict on Proposition 2 as the explanation of Qwen3's IG-Shapley gap: rejected.** The input path is effectively the diagonal at every
  measured site; the paper should state Proposition 2 as the boundary (what would break IG = Shapley) and report that our sites are inside
  it. The gap (EAP-IG 0.81 in the 28-unit game, 0.56 in the 8-unit sub-game) comes from the other bridge assumptions: the network's
  non-multilinear response (Remark 1; in Qwen3 the response along the path is a step of a near-unanimity game) and cross-layer
  mediation (Remark 2; relays hold 0.48 of Qwen3's Shapley mass, EAP-IG gives them 0.41 of it, conductance 1.07, A6).
- The prediction of the paper plan (7.3.1: "agreement falls as the spread of switching points grows; would explain 0.93 in Mixtral-8x22B vs
  0.56 in Qwen3") therefore does not hold as a mechanism: Qwen3 has the widest spread and the lowest agreement, but within Qwen3 the spread
  predicts nothing and the random-order value implied by the spread is Shapley.

Original plan for the RO test (kept for the record): Its path states (`p11lo-theory-path-qwen3`, ~3 min of GPU) wait in the
low-priority queue (section 9). The test is ready and automated (chain 4): build 100 orders per pair from the measured switching curves
(Proposition 2 (iii)), patch their prefixes on the true game (`scripts/relp_p11_theory_ro.py`), and compare EAP-IG / conductance with
the implied random-order value RO and with phi (`a5b`; validated on the exhaustive games: RO vs exact MPV r 1.00 in Mixtral-8x7B and the
one-unit dense models, 0.94 in Mistral-7B where 3 units and strong interactions make 100 orders noisy). If Qwen3's units switch at
different alphas, Proposition 2 predicts r(IG, RO) > r(IG, phi) and a positive sign between switching time and IG - phi (synergy terms
go to the last switcher); if they switch together, as in every other model, the IG-Shapley gap in Qwen3 (0.81-0.82 in the 28-unit game,
0.56-0.58 in the sub-game) comes from B4 / B2, not from the path.

## 5. W1: formal section (appendix-style draft, with proofs)

What is classical is labelled, with its source; proofs are written out here even where the result is classical, so that every step the
paper uses can be checked. Citations: `docs/lit/coalitions_interactions.md` (L2) and `docs/lit/ig_vs_shapley.md` (L3).

### 5.1 Definitions

**Definition 1 (site game; denoising).** Fix a pair (A, B) that differs at one token position t, and a metric F (logit of the answer
minus logit of the foil, computed from the last position). Let N = {1, ..., n} be the units at position t in layers 0-2: in an MoE every
expert routed at t in run A or run B (expert e of layer l is one unit), in a dense model the MLP of each layer. Unit u writes the
contribution c_u^A in run A and c_u^B in run B (c = 0 when the expert is not routed; for an MoE c_u = w_u E_u(x), routing weight times
expert output). For S subset of N,

  v(S) = F(B ; do(c_u := c_u^A for u in S)) - F(B),

where every other quantity of the B run (units outside S, attention, later layers, downstream routing) is recomputed from the patched
state. v(empty) = 0. D = F(A) - F(B) is the paired difference and v(N) / D the site share.

Remarks. (a) Units outside S are live, not clamped at B: a layer-1 expert outside S responds to a patched layer-0 expert. (b) A unit
routed in only one run is injected or removed by the patch (complete replacement), so routing differences are part of the game. (c) The
noising game on the same units is w(S) = F(A) - F(A ; do(c_u := c_u^B, u in S)); if the units mediate the whole difference (assumption
B1 below; then F(A ; S at B) = F(B ; N \ S at A)), w(S) = D - v(N \ S), the dual game of v when D = v(N).

**Definition 2 (Harsanyi dividends; classical: Harsanyi 1963, Rota 1964).** d(T) = sum over S subset of T of (-1)^{|T| - |S|} v(S), and
by Moebius inversion v(S) = sum over T subset of S of d(T). Equivalently v = sum_T d(T) u_T with the unanimity games u_T(S) = 1[T subset
of S]. The order of a dividend is |T|; M_k = sum over |T| = k of d(T) and v(N) = sum_k M_k.

**Definition 3 (multilinear extension; classical: Owen 1972).** f(x) = sum_S v(S) prod_{i in S} x_i prod_{i not in S} (1 - x_i) for x in
[0, 1]^n.

**Lemma 1.** f(x) = sum_T d(T) prod_{i in T} x_i.
*Proof.* Substitute v(S) = sum_{T subset S} d(T) and exchange the sums: f(x) = sum_T d(T) sum_{S superset T} prod_{i in S} x_i prod_{i not
in S} (1 - x_i). For fixed T the inner sum factorises over i not in T as prod_{i in T} x_i prod_{j not in T} (x_j + (1 - x_j)) = prod_{i in
T} x_i. QED.

Consequences used below: f is affine in each coordinate, so its partial derivative is the finite difference
d_i f(x) = f(x; x_i = 1) - f(x; x_i = 0) = sum_{T containing i} d(T) prod_{j in T \ i} x_j. The Shapley value has the Harsanyi form
phi_i = sum_{T containing i} d(T) / |T| (Harsanyi 1963) and the Banzhaf value beta_i = sum_{T containing i} d(T) / 2^{|T| - 1}.

### 5.2 Proposition 1 (classical; Owen 1972, Thm 5) and what single-point methods see

**Proposition 1.** phi_i = integral from 0 to 1 of d_i f(t, ..., t) dt.
*Proof.* On the diagonal, d_i f(t 1) = sum_{T containing i} d(T) t^{|T| - 1} (Lemma 1); integrating t^{k - 1} over [0, 1] gives 1 / k,
hence sum_{T containing i} d(T) / |T| = phi_i. QED.

**What the cheaper quantities are, in the same picture.**
- A single denoising patch is v({i}) = f(e_i) - f(0) = d({i}): the integral of d_i f along the edge of the cube from the empty corner. It
  sees only the order-1 dividend of unit i.
- The derivative of f at the empty corner is d_i f(0) = d({i}) as well (f is affine along each edge). A gradient method at the corrupted
  end (attribution patching; RelP, which is a gradient with modified rules) differentiates the NETWORK's own function g, not f, at x = 0.
  Writing g for the network's response as a function of unit coordinates (section 5.3), the endpoint gradient is d_i g(0). It agrees
  with d({i}) only if g is linear along the edge; along an edge on which g is a step (a one-unit early site read through a threshold)
  d_i g(0) is near 0 while v({i}) is large. This is the first face of corner bias (RelP credits 2-8 % even at one-unit sites; Phase 10).
- The Banzhaf value is d_i f at the centre (1/2, ..., 1/2) (classical; Owen 1975): one point, but in the middle of the cube.
- A leave-one-out (noising) patch is v(N) - v(N \ i) = sum_{T containing i} d(T): it counts every term that contains i in full.

**Corollary 1 (threshold and unanimity games).** Let c > 0 and T subset of N with |T| = k >= 2.
(a) *Unanimity*, v = c u_T: for i in T, single patch v({i}) = 0, endpoint gradient of f d_i f(0) = 0, phi_i = c / k, beta_i = c / 2^{k-1},
    leave-one-out = c; units outside T get 0 everywhere.
(b) *Symmetric threshold* (k-member q-out-of-k game, 2 <= q <= k): v(S) = c 1[|S intersect T| >= q]. For i in T: v({i}) = 0, d_i f(0) =
    0, phi_i = c / k (symmetry and efficiency), beta_i = c C(k - 1, q - 1) / 2^{k-1}, leave-one-out = c if q = k and 0 if q < k (redundancy
    at the top).
(c) *Single-index threshold* (the network-like case): v(S) = h(sum_{i in S} a_i) with h increasing, h(0) = 0. If h is flat below a
    threshold theta (h(s) ~ 0 for s < theta) and a_i < theta for every i, then every single patch is ~0 although sum_i phi_i = v(N) =
    h(sum_i a_i). A unit that writes a large share a_i / sum_j a_j can still have v({i}) ~ 0 whenever a_i < theta (the Mixtral-8x22B
    caveat in section 2).
*Proof.* (a) v({i}) = c u_T({i}) = 0 since k >= 2; d_i f(0) = d({i}) = 0 by Lemma 1 (u_T has the single dividend d(T) = c); Harsanyi
form: phi_i = c / k, beta_i = c / 2^{k-1}; v(N) - v(N \ i) = c - 0. (b) v({i}) = 0 since q >= 2, and d({i}) = v({i}) = 0; the game is
symmetric in the members of T and units outside T are null, so efficiency gives phi_i = c / k; beta_i = 2^{-(k-1)} times the number of
subsets S of T \ i with |S| = q - 1 (the only coalitions where i is pivotal), times c; v(N \ i) restricted to T has k - 1 members, which is
>= q iff q < k. (c) v({i}) = h(a_i) ~ 0 for a_i < theta; efficiency of the Shapley value. QED.

Measured counterparts: Qwen3's sub-game is close to (a)/(c) with a smooth h (singles 0.02-0.04 of v(N), leave-one-out sum 0.79-1.02,
Shapley mass spread, k80 = 5; section 2), Mixtral-8x22B to a pairwise version (order 2 carries v(N)), the one-unit sites to the additive
case (Corollary 1 does not apply; single patches = Shapley, r 1.00).

### 5.3 Proposition 2 (path attributions along a network-made path)

Input interpolation e(alpha) = e_B + alpha (e_A - e_B) moves each unit's contribution along a curve c_u(alpha) chosen by the network.
Write x_u(alpha) for the unit's progress (measured in A5 as the projection of c_u(alpha) - c_u^B on Delta_u = c_u^A - c_u^B, divided by
|Delta_u|^2).

**Proposition 2 (path attribution on the multilinear extension).** Let gamma(alpha) = (x_1(alpha), ..., x_n(alpha)), alpha in [0, 1],
with every x_i continuous and nondecreasing, x_i(0) = 0, x_i(1) = 1, and define the path attribution
a_i = integral from 0 to 1 of d_i f(gamma(alpha)) dx_i(alpha) (a Stieltjes integral). Then
(i) *efficiency*: sum_i a_i = v(N);
(ii) *Harsanyi form*: a_i = sum_{T containing i} d(T) pi_i(T), with pi_i(T) = integral of prod_{j in T \ i} x_j(alpha) dx_i(alpha);
(iii) *random-order form*: let tau_1, ..., tau_n be independent random switching times with distribution functions P(tau_j <= alpha) =
    x_j(alpha). Then pi_i(T) = P(tau_i > tau_j for all j in T \ i), the probability that i is the LAST member of T to switch, and sum_{i in
    T} pi_i(T) = 1 for every T;
(iv) *synchronous switching gives Shapley*: if x_i = x_j for all i, j, then a = phi for every game; conversely a = phi for every game iff
    pi_i(T) = 1 / |T| for all T and all i in T;
(v) *step switching gives one marginal vector*: if x_i(alpha) = 1[alpha >= alpha_i] with distinct alpha_i, then a_i = v(P_i + i) - v(P_i)
    with P_i = {j : alpha_j < alpha_i}, the marginal contribution of i in the switching order;
(vi) *direction of the bias*: a positive dividend d(T) > 0 (synergy, AND-like) is credited to the members of T that switch LAST, a
    negative dividend d(T) < 0 (redundancy, OR-like) is charged to the members that switch last, so the early switchers keep the credit of
    the redundant units; and |a_i - phi_i| <= sum_{T containing i, |T| >= 2} |d(T)| |pi_i(T) - 1 / |T||.
*Proof.* (i) The map alpha -> f(gamma(alpha)) is absolutely continuous (f is a polynomial, gamma of bounded variation), and its total
change is f(1) - f(0) = v(N) - v(empty) = v(N); by the chain rule for Stieltjes integrals of a C^1 function of BV coordinates, the total
change equals sum_i integral d_i f(gamma) dx_i. (ii) Insert d_i f from Lemma 1 and exchange the finite sum with the integral.
(iii) x_i is the distribution function of tau_i, so integral phi(alpha) dx_i(alpha) = E[phi(tau_i)]. With phi(alpha) = prod_{j in T \ i}
P(tau_j <= alpha) and independence, E[prod_j P(tau_j <= tau_i | tau_i)] = P(tau_j <= tau_i for all j in T \ i). Because the x_j are
continuous the tau_j have no atoms, ties have probability 0, and exactly one member of T is last: sum_{i in T} pi_i(T) = 1.
(iv) Equal x_j make the tau_j i.i.d., hence exchangeable: each member of T is last with probability 1 / |T|, and (ii) becomes the
Harsanyi form of phi. Conversely the unanimity games form a basis of the games on N; applying a = phi to v = u_T gives pi_i(T) = 1 / |T|.
(v) Steps are the limit of continuous distribution functions concentrated at alpha_i; then pi_i(T) = prod_{j in T \ i} 1[alpha_j <
alpha_i], so a_i = sum over T containing i with T \ i inside P_i of d(T) = sum_{T subset of P_i + i} d(T) - sum_{T subset of P_i} d(T) =
v(P_i + i) - v(P_i). (vi) By (iii) the share of d(T) received by i is the probability that i is the last of T to switch, so later
switching raises the share of every term containing i, whatever its sign; positive terms therefore go to late switchers and negative
terms are charged to them. The bound follows from (ii) and phi_i = sum d(T) / |T|. QED.

Status: classical in substance. Sun & Sundararajan (2011) note that every path method is equivalent to a value-variant random order
method for a multilinear characteristic function, and Friedman (2004) represents additive cost-sharing methods as mixtures of path
methods; Owen's diagonal formula is the case (iv). The explicit form with independent switching times, the step limit (v) and the sign
statement (vi) are written out here because the paper uses them; we did not find them stated for network-made unit paths. Correction to
the paper plan (7.3.1, "IG favours early switchers"): that holds only for redundant (OR-like) terms; for complementary (AND-like) terms
the bias is toward late switchers (also noted by L3, `docs/lit/ig_vs_shapley.md` 1.1).

**From the network to Proposition 2: the bridge assumptions.** Conductance (IG over the inputs, path-integral form) gives unit u the
score integral of grad_{c_u} F(alpha) . dc_u(alpha). It equals the a_u of Proposition 2 when
- (B1) *mediation*: along the input path, F(e(alpha)) - F(B) = g(x(alpha)) for a function g of the unit coordinates only (the units carry
  the whole input change; measured by the site share v(N) / D);
- (B2) *parallel units*: no unit's contribution depends on another unit's (true within one layer, false for relays across layers);
- (B3) *segment motion*: c_u(alpha) = c_u^B + x_u(alpha) Delta_u (each unit moves along its own segment);
- (B4) *multilinearity*: g = f on the cube (the network interpolates between patched corners multilinearly);
- (B5) *monotone switching*: every x_u is nondecreasing (needed for (iii)-(vi); (i)-(ii) hold without it).
Under B1-B3, grad_{c_u} F . Delta_u = d_u g, so conductance = integral of d_u g(x) dx_u, and B4 turns it into a_u. EAP-IG (standard form)
gives instead Delta_u . (mean gradient over the path) = integral of d_u g(x(alpha)) dalpha: under B4 this is sum_T d(T) integral of
prod_{j in T \ u} x_j(alpha) dalpha, i.e. the random-order value in which u's OWN switching time is replaced by a uniform clock, so on a
non-diagonal path EAP-IG is not efficient, and it reacts to the others' switching but not to u's own. Prediction (L3): conductance, which
credits a unit at the moment it switches, departs from Shapley more than EAP-IG when switching is asynchronous.

**Remark 1 (non-multilinear networks; B4 fails).** Even on a synchronous (diagonal) path, a path method returns the Aumann-Shapley value
of the network's own g, which equals the Shapley value of v for every pair of endpoints iff g is multilinear plus additively separable
(classical: Sun & Sundararajan 2011, Thms 4.1 and 4.4). For the single-index threshold g(x) = h(sum_i a_i x_i) the diagonal gives
integral of a_u h'(t sum_j a_j) dt = (a_u / sum_j a_j)(h(sum_j a_j) - h(0)): shares in proportion to the write a_u (IG's
Proportionality axiom, Sundararajan & Najmi 2020), whereas Shapley gives shares by pivotality (the weighted-majority power index of
Shapley & Shubik 1954). Example (L3): weights 0.45 / 0.45 / 0.10 with a threshold that any two units cross: IG 0.45 / 0.45 / 0.10,
Shapley 1/3 each. Along the network path, a_u(g) - a_u(f) = integral of d_u (g - f)(x(alpha)) dx_u(alpha), which A5 bounds empirically by
comparing the network's margin F(alpha) with f(x(alpha)).

**Remark 2 (mediation across layers; B2 fails).** If unit j (layer 1) responds to unit i (layer 0), the backward gradient at c_i includes
the path through j, and j's own movement dc_j includes its response to i, so the mediated effect is credited to both: conductance summed
over the units of several layers exceeds the joint effect. Measured: sum of conductance scores / v(N) = 1.33 (Mixtral-8x7B), 1.75
(Mistral-7B) (Phase 10 X8), and relays receive 1.07-9.4 times their Shapley credit (A6). Within a layer B2 holds.

**Remark 3 (the site does not carry the whole change; B1 fails).** If v(N) / D is small, the input path's change passes through other
components (embedding, attention at the token) and no statement about the units' game constrains IG's unit scores. OLMoE (site share
0.02-0.04) is the case: IG's unit scores there are about the non-site path, not about a game with an effect.

### 5.3b Semivalues, duality and corner bias (classical vocabulary; L2)

- **Semivalues** (Dubey, Neyman & Weber 1981): psi_i^p = sum over sizes s of p_s times the mean marginal contribution of i over
  coalitions of size s not containing i, with weights p_s >= 0 summing to 1. A single denoising patch is the semivalue with p_0 = 1 (all
  weight on the empty coalition), a leave-one-out (single noising) patch the one with p_{n-1} = 1 (all weight on the full coalition), the
  Shapley value has uniform weights over sizes and the Banzhaf value binomial weights C(n-1, s) / 2^{n-1}. "Corner bias" is the
  statement that single patches are the two extreme semivalues; the per-size marginal profile (Phase 10 `x8_profile`) is everything any
  semivalue can see (Fried 2026, via L2), and the Shapley value is its plain mean.
- **Duality.** The noising game is the dual of the denoising game, w(S) = v(N) - v(N \ S) (under B1 with D = v(N); Remark (c) of
  Definition 1; Grabisch, Marichal & Roubens 2000). Two lines: for i not in S, w(S + i) - w(S) = v(N \ S) - v(N \ S \ i), the marginal
  contribution of i in v at the coalition N \ S \ i, of size n - 1 - |S|. Hence a semivalue with weights p_s on w equals the semivalue
  with weights p_{n-1-s} on v. Shapley weights (s! (n - s - 1)! / n! per coalition, uniform over sizes) and Banzhaf weights are symmetric
  under s -> n - 1 - s, so both values are the same in the denoising and the noising direction and need no patch direction; the single
  denoising patch and the leave-one-out swap roles. In Harsanyi terms the dual game has dividends d*(T) = (-1)^{|T|+1} sum over U
  containing T of d(U) (co-Moebius; Grabisch et al. 2000), so an AND term of v becomes an alternating family in w, which is the
  AND / OR swap of Observation 2.
- **Pairwise indices are not enough to classify a site** (L2 1.3). In the symmetric k-out-of-n game with 2 <= k <= n - 1 the Shapley
  interaction index of every pair is exactly 0 (its diagonal integrand, Marichal & Mathonet 2011 eq. (30), is positive below the step
  and negative above it), and the second differences at the empty / full coalitions vanish for 3 <= k <= n - 2. Sites are therefore
  classified by the Harsanyi spectrum (signed mass by order) and the per-size marginal profile (section 2), and pairwise indices are
  reported only alongside.

### 5.3c Positioning (what is classical, what was stated in principle, what is ours)

- *Classical, cited not re-proved in the paper*: Owen 1972 Thm 5 (Proposition 1), Owen 1975 (Banzhaf = gradient at the centre), Sun &
  Sundararajan 2011 Thms 4.1 / 4.4 (path value = Shapley iff multilinear plus additively separable; every path method is a random-order
  method for multilinear games), Friedman 2004 (path representation of cost-sharing methods), Dubey, Neyman & Weber 1981 (semivalues),
  Grabisch & Roubens 1999 and Marichal & Mathonet 2011 (interaction indices and their diagonal form), Deng et al. 2024 (TPAMI: gradient x
  input allocates no interaction term, occlusion all of it, IG in proportion to each variable's degree, Shapley equally).
- *Stated in principle for circuits*: Heimersheim & Nanda 2024 (section 2.4: denoising misses AND, noising misses OR, on a two-input
  example); Chen et al. 2025 (NeurIPS; AND / OR / ADDER and the faithfulness-completeness corollary at edge level; Observation 2 restates
  it in Harsanyi form); Vaidyanathan et al. 2026 (NeurIPS; an interaction term in every patch, Thm 4.1, whose xINT is the Harsanyi
  dividend of the noising game, plus interacting early MLPs in GPT-2 Greater-Than, App. C); Kadu et al. 2026 (arXiv 2611.39166;
  single-site patching misses interactions that joint patching finds).
- *Ours*: (1) measured, exhaustive Harsanyi spectra of real early sites in seven models, with a stated classification and its predictor
  (section 2); (2) the explicit random-order / step-limit / sign form of path attributions along a network-made path and its bridge
  assumptions B1-B5, tested on the measured switching curves (Proposition 2, section 4); (3) Proposition 3, IG over the activations of one
  layer = the restricted game, which drops cross-layer dividends, and its test (section 3); (4) the freezing term that separates keep
  from rescue (Observation 2); (5) the selection consequence for held-out circuits (section 6.3).

### 5.4 Proposition 3 (IG over the activations of one layer = the layer's restricted game) [ours]

**Proposition 3.** Let L be the units of one layer. IG over the activations of that layer (Marks et al. 2024: the layer's output is
interpolated o(alpha) = o^B + alpha (o^A - o^B) inside the B run, earlier layers at B, later layers live; unit u gets integral of
grad_o F(o(alpha)) . Delta_u dalpha) computes, if the layer's response g_L is multilinear, the Shapley value of the game v restricted to
the subsets of L:
  psi_u = sum over T containing u with T subset of L of d(T) / |T|.
It keeps every dividend inside the layer and drops every dividend whose members span layers; its total over the layer is v(L), the whole-
layer patch, not v(N).
*Proof.* The layer output is the sum of its units' contributions (o = sum over routed experts of w_e E_e(x)), so o(alpha) = sum_{u in L}
(c_u^B + alpha Delta_u): every unit of the layer moves on the diagonal of the layer's sub-cube, and the score is diagonal IG of g_L(x_L) =
F(B ; c_u = c_u^B + x_u Delta_u for u in L, later layers live). At the vertices, g_L(1_S) = v(S) for S subset of L: in v(S) the units of
L outside S are live, and live they equal their B values because everything before the layer is at B. If g_L is multilinear,
Proposition 1 applied to the restricted game gives its Shapley value. The dividends of a restricted game are those of v on subsets of L,
because d(T) depends only on v on the subsets of T (Definition 2), which gives the formula; efficiency of the restricted Shapley value
gives the total v(L). QED.

Data (A6): relays receive 0.04-0.11 of their Shapley credit under IG over the activations, as psi predicts (0.04 / 0.12); in Mistral-7B
IG over the activations agrees with psi at 0.95 and with phi at 0.75.

Scope note. Marks et al. interpolate the layer's output at every position, so the players of the per-layer game are the layer's units at
all positions; psi in A6 uses only the units at the changed token (the X8 players), with the later positions' units of the same layer left
live. For the simple task the changed token is the last position, so the two coincide; for the other tasks later positions exist and psi
is an approximation of the proposition's game.

### 5.5 Observation 2 (the tests in Harsanyi form; a restatement of Chen et al. 2025 Cor. 1, plus the freezing term)

Under B1 with D = v(N), for a selected set S of site units:
- *rescue* (denoise S into B; = the X8 game): R(S) = v(S) = sum_{T subset of S} d(T). A synergy term counts only when ALL its members are
  selected;
- *removal* (noise S in A; remaining after removal = 1 - w(S) / D): w(S) = v(N) - v(N \ S) = sum_{T intersect S nonempty} d(T). A
  synergy term is removed as soon as ONE member is selected;
- redundancy terms work the other way: for OR(i, j) = u_i + u_j - u_{ij}, R({i}) = 1 but w({i}) = 1 - 1 = 0 (removing one of two backups
  removes nothing);
- *keep* with the twin reference (keep_cf: the complement of S set to B inside A) equals rescue only if the unselected units are allowed
  to respond. In the circuit tests the players are ALL units of the network and the unselected ones are clamped at the reference, while
  in rescue they are live. With v_live (Definition 1) and v_clamp(S) = F(B ; S at A, every unit outside S clamped at B) - F(B):
  rescue - keep_cf = v_live(S) - v_clamp(S) = the response of the unselected downstream units to the selected ones (the freezing term).
  It vanishes when S is closed under downstream mediation and is positive when downstream units amplify S. Measured: rescue > keep_cf in
  72 of 77 cells (Phase 10, `relp_moe_p10_x1.md`); the mean-reference keep adds a second term (reference = mean, not B).
- Consequence for selection (also the "credit vs selection" row of W2): no score can make a set of fewer than m members of an m-member
  synergy term sufficient (Corollary 1a); a ranking by credit (Shapley, IG) spreads an AND term over its members (1/m each), so a top-K
  set with K < m restores none of it. Measured in Qwen3's SVA site: top-K sets by EAP-IG restore 0.09 / 0.44 / 0.87 of v(N) at K = 3 / 5
  / 8, by Shapley 0.12 / 0.66 / 0.96 (`results/relp_p10/shapley/x8_sets.parquet`).

## 6. A7: discussion-hypothesis checks

Table `results/tables/relp_moe_p11_theory_a7.md`, rows `results/relp_p11/theory/a7_{resid,path_monotone}.parquet`. Each check: hypothesis,
evidence, verdict.

### 6.1 (i) OLMoE has no early site

- **Hypothesis** (plan W3.4): in OLMoE the A - B difference reaches the later layers through the embedding / attention path, not through
  the layer-0-2 units and not through a threshold.
- **Evidence** (X5 base rows: projection shares <component, dh> / |dh|^2 of the residual difference at the changed token after layer 0
  (dh0) and after layer 2 (dh2), medians over the 160 X8 pairs; site share from X8; step sharpness = largest share of the margin change
  within 1/8 of the 16-step input path):

  | model | layer-0 MoE / MLP share of dh0 | embedding share of dh0 | MoE / MLP 0-2 share of dh2 | embedding share of dh2 | site share v(N) / D | margin change in the steepest 1/8 of the path |
  |---|---|---|---|---|---|---|
  | Mixtral-8x7B | 0.67 | 0.32 | 0.82 | 0.10 | 0.99 | 0.93 |
  | Qwen3-4B (dense) | 0.86 | 0.02 | 0.87 | 0.02 | 0.99 | 0.87 |
  | Llama-3.1-8B (dense) | 0.47 | 0.52 | 0.78 | 0.19 | 0.97 | 0.80 |
  | Mistral-7B (dense) | 0.31 | 0.69 | 0.71 | 0.24 | 0.98 | 0.88 |
  | OLMoE-1B-7B | 0.15 | 0.86 | 0.38 | 0.64 | 0.02 | 0.80 |

  Qwen3-30B-A3B at layer 0 (Phase-10 early probe, 300 pairs per task): MoE 0.25-0.30, embedding 0.68-0.74, site share 0.97.
- **Verdict: half supported.** (1) *Not through the units*: supported. OLMoE's units write little (layer 0: 0.15 of dh0), but so do
  Qwen3's (0.25-0.30) and Mistral-7B's (0.31), which have full sites (0.97-0.98); the difference is what happens by layer 2: in every model
  with a site the units of layers 0-2 have rewritten the difference (0.71-0.87 of dh2, embedding <= 0.24), in OLMoE the embedding still
  carries 0.64 of dh2 and the units 0.38, and patching all of them restores 0.02 of D. (2) *Not through a threshold*: rejected. OLMoE's
  margin is as step-like along the input path as the others' (0.80 of the change within one eighth of the path vs 0.80-0.93), so a
  threshold exists but is read from the embedding / attention path, not from the early units. The necessity check (A with all layer-0-2
  units set to B; `scripts/relp_p11_theory_nec.py`, chain 2, run 2026-12-14 03:42-03:59Z) tests the remaining step directly (table below).
- **Necessity vs sufficiency** (added by the coordinator from `scripts/relp_p11_theory_analyze.py a7`, `results/relp_p11/theory/nec/`; same
  40 pairs per task; share of D, medians over pairs; necessity = drop of F(A) when the units' contributions at the changed token are set to
  B's; sufficiency = the X8 rescue of B by the same units):

  | model | sufficiency, all units (v(N) / D) | sufficiency, layer 0 | necessity, all units | necessity, layer 0 | necessity, layers 1-2 |
  |---|---|---|---|---|---|
  | Mixtral-8x7B | 0.99 | 0.99 | 0.99 | 0.99 | 0.15 |
  | Qwen3-30B-A3B | 0.98 | 0.94 | 0.98 | 0.83 | 0.51 |
  | OLMoE-1B-7B | 0.02 | n/a | 0.03 | 0.01 | 0.02 |
  | Qwen3-4B (dense) | 0.99 | 0.99 | 0.99 | 0.99 | 0.01 |
  | Mistral-7B (dense) | 0.98 | 0.10 | 0.97 | 0.25 | 0.32 |
  | Llama-3.1-8B (dense) | 0.97 | 0.95 | 0.98 | 0.96 | 0.11 |

  Under the swap the early units are as necessary as they are sufficient (all units: 0.97-0.99 both ways) wherever a site exists, and in
  OLMoE neither (0.02 / 0.03): setting every layer-0-2 unit at the changed token to B's value leaves A's decision intact, so the difference
  reaches the later layers by another path (embedding / attention). **Verdict for (1) "not through the units": confirmed.** Note that
  this swap-necessity differs from the mean-ablation redundancy of Phase 10 (removing the dominant early unit to its mean leaves
  0.62-0.99 in some models): replacing a unit by the twin's value inserts the other number; replacing it by a mean only silences it.
  In Mistral-7B layer 0 alone is neither sufficient (0.10) nor necessary (0.25), consistent with its cross-layer threshold game (A2).
- Reading for the discussion: whether an early site exists depends on whether the first layers' FFNs rewrite the token's difference
  before later layers read it; OLMoE's later layers read the embedding difference itself.

### 6.2 (ii) Neurons for 80 % vs the neuron pool per layer

- **Hypothesis** (plan W3.5): a global SVA neuron circuit needs more neurons when a layer offers more neurons.
- **Evidence** (K80 = neurons for 80 % held-out rescue, RelP protocol ranking, median over the SVA tasks, `relp_moe_p10_sparsity.md`
  section 5; pools from the checkpoints' configs):

  | model / dense parent or sibling | K80 ratio | active pool ratio (neurons a token uses per layer) | total pool ratio (all experts of a layer) |
  |---|---|---|---|
  | Mixtral-8x7B / Mistral-7B (upcycled copies) | 2.65 (171 / 64.6) | 2.00 | 8.0 |
  | Qwen3-30B-A3B / Qwen3-4B (sibling) | 2.39 (202 / 84.6) | 0.63 | 10.1 |
  | LLaMA-MoE-v2 top-2 / Llama-3-8B-Instruct (partition) | 0.95 (35.4 / 37.1) | 0.25 | 1.0 |
  | LLaMA-MoE-v2 top-1 + residual / Llama-3-8B-Instruct | 0.80 (29.5 / 37.1) | 0.25 | 1.0 |

  Across the 10 models, log K80 on log total pool: slope 0.67, Spearman +0.73; on log active pool: slope 0.59, Spearman +0.53.
- **Verdict: supported for the TOTAL pool, rejected for the active pool.** Qwen3-30B-A3B uses fewer active neurons per token than its
  dense sibling (0.63x) yet needs 2.4x the neurons; LLaMA-MoE uses a quarter of its parent's active neurons and needs the same number.
  What the three matched pairs share is the total pool: 8-10x larger in Mixtral and Qwen3 (K80 x2.4-2.7), equal in LLaMA-MoE (x0.8-1.0).
  A global circuit must cover every expert that some pair routes to; when experts are copies (Mixtral, upcycled) or many small experts
  (Qwen3), the same function sits in several experts and the global set needs several of them; when experts partition one dense MLP
  (LLaMA-MoE), each parent neuron exists once. The copy reading is a hypothesis: it predicts that Mixtral's top neurons include matched
  neurons (same Mistral-7B neuron index, Phase 6) in several experts; not tested here (neuron lists are on the root disk). Caveat: 3
  matched pairs, RelP's ranking (not exhaustive), SVA only.

### 6.3 (iii) IG's failure on Qwen3 e3_e2a at K = 5

- **Hypothesis** (plan W3.8): the margin along the input path is non-monotone there, so IG's attributions cancel.
- **Evidence** (8-step input paths of Phase 9, all discovery pairs; 79 model x task cells incl. LLaMA-MoE and Llama-3-8B-Instruct):
  Qwen3 e3_e2a has 2 % non-monotone pairs (backtrack >= 0.2 or overshoot / undershoot beyond 0.2), median backtrack 0.03, and 94 % of the
  margin change in the steepest eighth of the path: a clean monotone step. Non-monotone paths are rare everywhere (0-9 % in the
  Qwen3 / Mixtral / OLMoE / dense cells) except the LLaMA-MoE models (8-59 %). Across the 39 cells with X10 add-back, the non-monotone
  share does not predict IG's K = 5 deficit against RelP (Spearman +0.06).
- **Verdict: rejected.** **Alternative, supported: an incomplete coalition.** IG's top 5 units in Qwen3 e3_e2a are five subject-token
  experts, four of them at layers 0-2 (L0E124, L2E006, L0E011, L0E064, plus L5E062); RelP's and exact patching's top 5 are late writers.
  Qwen3's early sites are high-order near-unanimity games (section 2: orders 1-2 carry 0.03-0.04 of v(N), k80 = 5 of 8, best 3-set 0.16),
  so five members of the coalition restore little (Corollary 1a; on SVA, EAP-IG's top-K sets of the site restore 0.09 / 0.44 / 0.87 of
  v(N) at K = 3 / 5 / 8). The prediction that follows holds: IG catches up once K covers the coalition (K = 20: IG 2 steps 0.57 vs RelP
  0.53; K = 50: 0.86 vs 0.68; `results/relp_p10/repair/addback.parquet`). The same mechanism with a smaller coalition explains why IG
  does not fail at K = 5 on Qwen3 l_bind (0.77), where four of its top five are also early units. This is the credit-vs-selection
  trade-off of section 5.5 / W2 seen in held-out data.

### 6.4 (iv) RelP-cf overshoot vs depth and model

- **Hypothesis** (plan W3.7): RelP-cf is exact per gate product, but the rest of the backward is linearised at one end, so the errors
  compound with depth.
- **Evidence** (summed layer-0 scores at the changed token / exact whole layer-0 patch, SVA, X10 `early.parquet`; Mistral-7B within_rc
  excluded, exact effect 0.6 logits):

  | model | layers | RelP | no half rule | RelP-cf | RelP-cf / no half rule | IG 2 steps |
  |---|---|---|---|---|---|---|
  | Qwen3-30B-A3B (MoE) | 48 | 0.03 | 0.11 | 1.29 | 11.3 | 1.88 |
  | Mixtral-8x7B (MoE) | 32 | 0.02 | 0.25 | 2.25 | 9.1 | 1.90 |
  | Qwen3-4B (dense) | 36 | 0.02 | 0.06 | 0.33 | 5.4 | 0.31 |
  | Mistral-7B (dense) | 32 | 0.05 | 0.78 | 6.74 | 8.7 | 4.75 |
  | Llama-3.1-8B (dense) | 32 | 0.05 | 0.60 | 13.90 | 23.4 | 2.17 |

- **Verdict: depth rejected** (Spearman over the five models -0.78: the deepest model overshoots least; Qwen3-4B undershoots at 0.33).
  MoE vs dense does not explain it either (Qwen3-4B 0.33 vs Llama-3.1-8B 13.9). The overshoot factorises: RelP-cf's ratio is 5-23x the
  no-half-rule ratio in every model (Spearman between the two ratios +0.90), so the counterfactual gate split multiplies the scale that
  the rest of RelP's backward already sets, and that scale is a model property (0.06-0.78 without the half rule). Refined hypothesis:
  the overshoot is set by how RelP's frozen non-gate pieces (attention, normalisation) scale the relevance reaching layer 0 at endpoint
  B, multiplied by the secant-vs-tangent ratio of the gates; testing it needs the X7 freeze decomposition (path 2). IG with 2 steps also
  overshoots in Mistral-7B (4.75) and undershoots in Qwen3-4B (0.31), so part of the model dependence is the quadrature of a sharp step,
  not RelP's rules.

## 7. W2: IG vs Shapley as tools, pros and cons (draft subsection + appendix table)

"IG" = IG over the inputs (EAP-IG standard form, or the path-integral form = conductance) or over the activations (Marks et al.);
"Shapley" = the exact or sampled Shapley value of the site game (Definition 1). Theory column from `docs/lit/ig_vs_shapley.md` (L3) and
section 5; data column with the source of every number.

| row | what theory says | what our data show |
|---|---|---|
| Efficiency (scores sum to the joint effect) | Shapley: yes, by construction. IG: complete for the input-space path as a whole (sum over all nodes of one layer plus the residual bypass = D); on a network-made path the site's unit scores are efficient only under B1-B3 (conductance) and not at all for the standard form off the diagonal (Prop. 2 bridge); across layers mediated effects are counted twice (Remark 2). IG over the activations: complete per layer w.r.t. the whole-layer patch v(L), not v(N) (Prop. 3) | Sum over the site's units / v(N): conductance 0.89 (Mixtral-8x22B), 0.95 / 1.33 / 1.75 (Qwen3 / Mixtral-8x7B / Mistral-7B); EAP-IG 0.63, 0.50 / 0.79 / 1.01; IG over the activations 0.41 / 0.86 / 0.25; RelP 0.02-0.08 (Phase 10 X8, `x8_methods.parquet`) |
| Symmetry | Shapley: equal units get equal credit. IG: symmetric on the diagonal for a symmetric function; on a network path, units with equal roles but different switching times get different credit (Prop. 2 (vi)) | Units of a site switch within about one grid step of each other on the input path (|phi|-weighted SD 0.005-0.03), so the asymmetry has little room; no consistent sign between switching time and IG - phi (A5) |
| Dummy / null unit | Both give 0 to a unit that never changes F (IG: Delta_u = 0 or zero gradient along the path) | Units routed in neither run are not players of the game; IG gives them their (small) path credit; no conflict observed |
| Linearity | Both linear in the game / function | - |
| Implementation invariance | IG over the inputs: invariant (depends on the function only; Sundararajan et al. 2017); node-level IG depends on which node is scored. Shapley: depends on the unit set and the intervention semantics (complete replacement, live downstream), not on how the network computes v | Unit choice matters for both: expert vs expert-position vs neuron rankings differ (Phase 10 granularity); the patch semantics move Qwen3's values by up to 0.15 (Phase 8, five semantics) |
| Which interaction terms each counts | Shapley: every dividend split equally among its members (1 / |T|). Banzhaf: 1 / 2^{|T|-1} (discounts high orders). Single patch: order 1 only; leave-one-out: every term containing the unit in full. IG on the diagonal of a multilinear game: = Shapley; IG over the activations: only the dividends inside one layer (Prop. 3); endpoint gradients: order 1, linear part only (Deng et al. 2024; section 5.2) | Agreement with phi (r per pair): single patches 0.12 (Qwen3) / 0.38 (8x22B); EAP-IG 0.81 / 0.93; conductance 0.82 / 0.82; IG over the activations 0.62 / 0.88; Banzhaf 0.97 even in Qwen3's near-unanimity sub-game (A2: orders >= 3 carry 0.96) |
| Path dependence | Shapley: none (vertices only). IG: path-dependent; along the straight input path the units follow a network-made path; equals Shapley iff units switch synchronously AND the response is multilinear (Prop. 2 (iv), Remark 1); bias toward the last switcher for synergy terms, the first for redundancy terms (Prop. 2 (vi)) | Multilinear path value along the measured curves = Shapley (r 0.99-1.00, 4 exhaustive models), i.e. the network path is effectively the diagonal at these sites; IG's remaining gap to Shapley (r 0.89-0.99) is Remark 1 / 2, not the path (A5) |
| Baseline / endpoint dependence | Both need a reference (B); Shapley through v, IG through the path's start. Endpoint convention of IG over the activations (from B vs from A) is a quadrature choice | From A vs from B: Pearson 0.98-1.00, top-20 overlap 0.95-1.00 (Phase 10 X2); the twin (B) vs mean reference changes faithfulness by test and task (Phase 10 X1, 2 x 2) |
| Off-distribution evaluation points | IG: interpolated embeddings are not tokens; intermediate states may be off-manifold (Sturmfels et al. 2020, via L3). Shapley of a patching game: hybrid runs (units from A inside B) are also off-distribution, but only at the 2^n vertices | The margin along the input path is monotone in 91-100 % of pairs in every Qwen3 / Mixtral / OLMoE / dense cell (A7 (iii), 79 cells), non-monotone in 8-59 % for LLaMA-MoE; the network's margin follows the multilinear extension at the measured unit coordinates with r 0.90-0.93 (dense, A5) |
| Router switches along the path (MoE only) | IG with live routing: a unit routed in one run only switches on or off at one alpha (a step, Prop. 2 (v)): its credit is its marginal contribution at the moment of the switch. With a frozen router the path is smooth but the routing channel is missing. Shapley: routing differences are inside v (complete replacement injects / removes experts; downstream routing live) | 25 % of Mixtral-8x7B's site units and 31 % of OLMoE's switch by routing along the input path (step switching), at the same alpha as the rest (A5); router-frozen path vs live: Mixtral-8x7B identical rankings (unit Pearson 0.9994-0.9999), Qwen3 0.89-0.97 (Phase 10 X2); the routing channel carries 20-91 % of RelP's early-site error in five of six Qwen3 / Mixtral task cells (Phase 8) |
| Cost | IG over the inputs: (k + 1) forward passes + 1 reverse stream per pair for k steps (2-step IG ~3 RelP passes; 8 steps ~9); IG over the activations: 257-737 forward-equivalents per pair (Phase 10 trade-off). Exact Shapley: 2^n patched runs per pair; sampling: O(permutations x n) | Exhaustive X8 games: 64-1,024 subsets per pair for top-2 MoEs (n = 6-10; Mixtral 5,120-8,192 rows per task, 70-95 s in one streamed pass; 8x22B 4,288-10,752 rows, 283-290 s); Qwen3 / OLMoE 28 units: 2^28 infeasible, sampled plan ~3,100 subsets per pair (125,000-134,000 rows per task, 35-144 s per pass); Monte-Carlo SE of Qwen3's Shapley values 0.04 logits (median) vs median |phi| 0.10 |
| Credit vs selection | Credit and selection have different references: Shapley for credit, the best K-set of the same game for selection (Covert et al. 2021; Fryer et al. 2021, via L3). A ranking by credit splits an AND term 1 / m among its members, so a top-K set with K < m restores none of it (Observation 2 consequence) | Top-3 sets of the Mixtral-8x22B site: optimum 0.82-0.95 of v(N), Shapley order 0.77-0.94, EAP-IG 0.70-0.90, single patches 0.18-0.56, RelP 0.19-0.33. Qwen3 SVA site: top-K by EAP-IG 0.09 / 0.44 / 0.87, by Shapley 0.12 / 0.66 / 0.96 at K = 3 / 5 / 8. Held-out consequence: Qwen3 e3_e2a at K = 5 IG 0.04-0.21 vs RelP 0.30, recovered by K = 20 / 50 (A7 (iii)) |
| Banzhaf vs Shapley | Same Harsanyi terms, different weights (1 / |T| vs 1 / 2^{|T|-1}); Banzhaf is the gradient at the cube centre, not efficient, most robust to noise among semivalues (Wang & Jia 2023, via L3) | Qwen3 sub-game: Banzhaf vs Shapley 0.97 / top-1 0.93; Mixtral-8x22B: r 0.99, but Banzhaf sums to 1.36 v(N) |
| Noise | Shapley inherits the noise of 2^n patched values (bf16; plus Monte-Carlo SE when sampled); Harsanyi dividends amplify it by 2^{|T|/2}. IG: bf16 noise in gradients plus quadrature error (few steps: rankings converge before magnitudes) | eps = 0.02-0.06 logits per subset value (0.15 in Qwen3); per-pair SD of the order-3 share 0.4-2.2 (A2 bootstrap); IG 2 vs 8 steps unit Pearson 0.71-0.98, rankings as good (Phase 10 X10); layer-0 completeness of 10-step IG over the activations 0.43 (from B) vs 0.72 (from A) on 8x22B's step |

**Reading for the paper (one paragraph).** Shapley values are the reference for credit at a site whose units can all be patched, and
the only one of the two that is defined without a path; they cost 2^n patches (or sampling), inherit the noise of every patch, and as a
selector they need the whole coalition. IG over the inputs is a cheap approximation whose error has a stated cause: it is a random-order
value whose order is the network's switching order (Proposition 2), it reweights interaction terms when the network is not multilinear
(Remark 1), and across layers it double-counts mediated effects (Remark 2); IG over the activations is exact for the per-layer game and
blind to cross-layer coalitions (Proposition 3). In our sites the units of a layer switch close together on the input path, so EAP-IG
tracks Shapley (0.81-0.99 per model) and is the practical choice, with exhaustive Shapley on the 6-10-unit sites of top-2 MoEs as the
check.

## 8. Files, runs and caveats

- GPU runs (all low priority, `p11lo-theory-*`): X5 path states `results/relp_p11/theory/path/<model>/` (6 models; 13-114 s each;
  checks in each `run_meta.json`); necessity check `results/relp_p11/theory/nec/<model>/`; X5b random-order coalitions for Qwen3
  `results/relp_p11/theory/ro/qwen3/` (plan from `scripts/relp_p11_theory_analyze.py roplan`, 100 orders per pair).
- CPU: `scripts/relp_p11_theory_analyze.py a2 | a5 | a5b | a6 | a7` (`.venv-analysis`), each rewriting its table and figure.
- Caveats.
  - Mixtral-8x22B has no path states (deleted before Phase 11); it enters A2 and A6 only.
  - SVA only, 40 discovery pairs per task, the early site only (layers 0-2 at the changed token); the late site and the other tasks are
    not covered by the games.
  - Qwen3 and OLMoE games are sampled; their order >= 3 share is a remainder (1 - order 1 - order 2) and their Shapley values carry a
    Monte-Carlo SE (Qwen3 median 0.04 logits vs median |phi| 0.10).
  - The unit coordinate x_u is a projection; units bend away from their segments (0.21-0.43 |Delta_u| at alpha = 0.5), so B3 holds only
    approximately and Proposition 2 is a model of IG, checked against the data, not an identity for these networks.
  - psi in A6 uses the changed-token units only (section 5.4 scope note).
  - A7 (ii) rests on three matched pairs and RelP's neuron ranking; A7 (iv) on five models.
  - bf16 throughout; X5's own batch composition differs from X8's (unit outputs 0.8-1.3 % apart, routing flips in 0-1 % of units).

## 9. Pending (automated) and how to finish

- Done: X5 Qwen3 (2026-12-14 03:26Z, after 6.2 h in the low-priority queue), X5b (03:36Z), A5 tables / figure refreshed by chain 4.
- Done (2026-12-14 03:59Z): chain 2, the necessity check; table copied into section 6.1 by the coordinator. Original instruction: run
  `.venv-analysis/bin/python scripts/relp_p11_theory_analyze.py a7`, which adds the necessity table to
  `results/tables/relp_moe_p11_theory_a7.md`, and copy it into section 6.1 (expected: OLMoE keeps most of D with all early units at B;
  the models with a site lose most of it).
