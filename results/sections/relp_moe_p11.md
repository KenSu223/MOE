# Phase 11: answers to the team meeting of the week of 2026-12-07 (synthesis)

Plan, decisions, agents and live status: `docs/relp_moe_phase11_plan.md`. Runs 2026-12-13 20:50Z to 2026-12-14 09:03Z; GPU 11.5 h in total
(Arora-model experiments and the original RelP benchmark 6.2 h, RelP-cf test evaluations incl. neuron level 2.2 h, MoE mechanism items
2.7 h, formal checks 0.4 h). Builds on Phases 7-10 (`results/sections/relp_moe_p10.md`) and the paper plan (`docs/paper_storyline_icml2027.md`).

Component sections (each with its tables, figures, verification and caveats):

| section | content | agent |
|---|---|---|
| `relp_moe_p11_arora.md` | RelP-cf on Arora et al.'s models (Llama-3.1-8B base / Instruct, Gemma-2 2B / 9B) in the authors' code and tests; diagnosis; the original RelP benchmark (5 models) | p11-arora |
| `relp_moe_p11_tests.md` | RelP-cf on rescue / faithfulness (mean and twin reference) / completeness, 23 cells; neuron level; fp32 check | p11-tests |
| `relp_moe_p11_moe.md` | matched-parent games, neuron coalitions in dense layer-0 MLPs, routing held under ablation, corpus routing, pairs of experts, what predicts the routing channel | p11-moe |
| `relp_moe_p11_theory.md` | Harsanyi spectra of the early sites, the IG = Shapley boundary on the input path, IG over the activations, discussion-hypothesis checks, the formal section with proofs, IG vs Shapley pros / cons | p11-theory |
| `docs/lit/{relp_drawback_novelty,coalitions_interactions,ig_vs_shapley,moe_mechanisms_align,dense_mechanisms_align}.md` | five literature reviews (BibTeX merged into `docs/lit/references.bib`, 431 entries) | p11-lit-* |

## Summary: one answer per meeting note

1. **"Are we the first to find the drawback of RelP?"** Partly. Li & Subramani (arXiv 2605.08348, v3 2026-10 and an ICLR 2027
   rebuttal) already report that RelP places circuits later than EAP-IG and agrees less with activation patching (Spearman 0.66-0.75 vs
   0.92-0.97). Nobody localises, sizes or explains the miss; the dense attribution-patching precedent (Marks et al. App. H, Nanda) is
   known. Safe claim: "the first localisation, sizing and explanation of RelP's errors" (`relp_drawback_novelty.md` 3).
2. **"Is it true?"** Yes, and it is general. Not numerics (fp32 = bf16: RelP gives the layer-0 site 1.5-1.8 % of the exact effect in
   Qwen3-4B, 3-6 % in Mistral-7B, in both precisions). Not gating: in RelP's own non-gated models (GPT-2 small, Pythia-410M) on SVA the
   subject's layer-0 MLP is the top exact unit and RelP scores it 1-7 % (rank 5-14). Not our port: the authors' code gives our RelP
   (Pearson 0.99998). The RelP paper's "MLP0 is fine" holds on IOI only, and its Table 5 reproduces only with the identity rule switched
   on, which the README usage leaves off. The miss shows under rescue at small K and under twin-reference faithfulness; it is hidden by
   large-K mean-ablation faithfulness, the test Arora et al. report.
3. **"Coalition effect literature - formalise"** Done (`relp_moe_p11_theory.md` 5). The vocabulary is classical: site game, Harsanyi
   dividends, semivalues (a single patch = all weight on the empty coalition, leave-one-out = the full one, Banzhaf / Shapley between),
   duality of noising / denoising; Owen 1972 (Shapley = gradient of the multilinear extension along the diagonal); Sun & Sundararajan
   2011 (IG = Shapley iff multilinear + additively separable). New: an exact game over internal units of pretrained LLMs and MoEs used to
   judge attribution methods (none found), the measured taxonomy by interaction order, and Proposition 3 (IG over one layer's
   activations = that layer's restricted game). Stated in principle before: Heimersheim & Nanda, Chen et al. 2025, Vaidyanathan et al.
   2026 (their interaction term is the Harsanyi dividend of the noising game), Kadu et al. 2026.
4. **"Pros and cons of IG / Shapley over input interpolation"** A 13-row table with theory and our numbers (`relp_moe_p11_theory.md`
   7, `ig_vs_shapley.md` 2). Main points: Shapley is the reference for credit, the best K-set for selection; IG equals Shapley only for
   multilinear games; input-path IG keeps cross-layer coalition terms but double-counts mediated effects (relays 0.4-9x their Shapley
   share); IG over the activations drops cross-layer terms (relays 0.04-0.11); unit switching along the path is synchronous, so
   asynchrony does not explain IG's remaining gap to Shapley, the step-like (non-multilinear) response does.
5. **"Hypotheses in the discussion"** Eight hypotheses checked; four supported, three rejected, one partly (section 6).
6. **"Statistics for pairs of experts like mutual information"** Done on three levels. Co-routing and label synergy do not predict causal
   pair interactions (|Spearman| <= 0.1 in the fine-grained MoEs, even for shards of one MLP); where a site is an order >= 3 coalition no
   pairwise statistic can see it. What does predict a causal quantity is the label information in later routing: it tracks the routing
   channel (Pearson 0.93, 20 SVA cells).
7. **"Does RelP-cf improve completeness / faithfulness?"** In our pipeline (whole experts, 23 cells): faithfulness yes under both
   references (twin +0.043, 19 / 4 cells; SVA 6 / 6); completeness only where the early units it adds are necessary (+0.02, 11 / 7;
   worse at K = 5 on SVA in 4 / 6). Removing the half rule alone gets most of the gain at less completeness cost.
8. **"!! Does RelP-cf give more interesting stuff on Arora's models?"** Mixed, and not robust: in Arora et al.'s own pipeline RelP-cf
   beats their RelP on both Gemma-2 models (F@100 +0.29 / +0.14) and loses on both Llama-3.1-8B models (-0.21 / -0.31). The Gemma win
   comes mostly from their |score| selection (with signed selection it remains only at K = 50); on Llama the authors' own unreported "no
   half rule" variant is the best RelP. A practical finding for their pipeline: selecting by signed score raises every method (their
   RelP F@100 0.75 -> 1.16 on Llama).
9. **"Say something about how MoE works; align / contrast with MoE and dense work"** Four findings (section 5): (a) early features are
   neuron coalitions inherited from the dense MLP; the MoE decides whether they appear as one expert or a coalition of experts, it does
   not create them; (b) a routing channel exists where later routing encodes the label, and it is an AND of the early write and the later
   switch; (c) the router under ablation does not cause the low faithfulness of small circuits but changes method comparisons; (d)
   observational pair statistics do not reveal causal coalitions.
10. **"MoE: what is good / not; common drawbacks across MoE / dense"** Two tables in section 7.

## 1. What was run

| item | question | models | GPU-h |
|---|---|---|---|
| L1-L5 | five literature reviews | - | - |
| X1 | RelP-cf vs RelP in Arora et al.'s pipeline (their code, pairs, thresholds, mean ablation; neurons) | Llama-3.1-8B, -Instruct, Gemma-2-2B, -9B | ~5.5 |
| X2 | the original RelP benchmark (IOI component agreement) + SVA early-site check | GPT-2 small, Pythia-410M, Qwen2-0.5B, Qwen2-7B, Gemma2-2B | ~0.7 |
| A1 / X9 | RelP-cf on rescue, faithfulness (mean and twin reference), completeness; neuron level | 23 cells (6 SVA models + 5 x 3 other tasks + CounterFact x 2) | ~2.2+ |
| V1 | fp32 vs bf16 RelP early-site score | Qwen3-4B, Mistral-7B | (in A1 / X9) |
| X3 | matched-parent games: partitioned experts vs the same neuron groups in the parent | LLaMA-MoE v2 top-2, top-1 + residual; Llama-3-8B-Instruct | (in 2.7) |
| X4 | neuron games inside dense layer-0 MLPs | Qwen3-4B, Llama-3.1-8B, Mistral-7B | (in 2.7) |
| X6 | keep / remove with routing held at the unablated run | Qwen3-30B-A3B, Mixtral-8x7B, OLMoE; SVA + 2 tasks | (in 2.7) |
| X8, A3, A4 | corpus routing; pairs of experts; label information in routing vs the routing channel | 5 MoEs | (in 2.7) |
| A2, X5, A6, A7 | Harsanyi spectra; switching points along the input path; IG over the activations; hypothesis checks | 7 X8 models (8x22B where data exist) | 0.4 |

Every new engine path was verified (RelP-cf in the authors' code vs ours Pearson >= 0.99999; Gemma-2 port bit-identical to the HF
forward with the exact gate; path replay bit-exact; route hold reproduces an unablated run bit for bit; partition recovery a bijection).
Checkpoints that are gated were taken from public copies whose every used file is hash-identical to the gated repository.

## 2. RelP's drawback: novelty and validity

- **Literature** (`relp_drawback_novelty.md`): closest are Li & Subramani (RelP later in depth, necessity 0.11 vs 0.56, weaker agreement
  with activation patching), Yao et al. EMNLP 2026 (their stop-gradient RelP "will underweight neurons whose contributions depend on
  downstream MLP processing"), Zhang & Wang (attribution-patching violations concentrated in layer 0), Matryoshka (IG-inputs above RelP on
  MIB). Arora et al.'s four ICML 2026 reviews do not raise early layers, the half rule or the IG baseline. Neither TransluceAI/circuits
  nor the RelP repository has a report of the defects we found.
- **Validity checks**: fp32 (V1), non-gated models (X2), the authors' code (Phase 10 + X1 verification), Shapley references (Phase 10).
- **Where it shows** (`relp_moe_p11_tests.md` 3): RelP minus 8-step IG at K = 5 rescue -0.32 (worse in 15 / 23 cells); twin-reference
  keep at K = 20 -0.20 on SVA; hidden in mean-reference keep at K >= 200 (+0.004 on SVA); reversed for small-K completeness on SVA (RelP's
  late writers are necessary, the early units it misses are redundant under mean removal in some models).
- **Claim wording for the paper**: "To our knowledge, this is the first localisation, sizing and explanation of RelP's errors. Li and
  Subramani (2026) observe that RelP and EAP-IG disagree ...; our results show where this disagreement comes from and why." Do not
  claim to be first to find a drawback, that the layer-0 miss of single-point attribution is new, or that RelP was never compared with
  input IG.

## 3. Coalitions, formally (`relp_moe_p11_theory.md`)

- **Taxonomy by interaction order** (A2; Harsanyi spectrum of exhaustive / sampled early-site games):
  - order 1 (one unit): Mixtral-8x7B, Qwen3-4B, Llama-3.1-8B (singles 0.99-1.01 of v(N));
  - order 2, cancelled at order 3: Mistral-7B (+1.48 / -0.87), Mixtral-8x22B (+1.04; half inside layer 0, half across layers);
  - high order: Qwen3-30B-A3B (orders 1 + 2 carry 0.03-0.04; 5 of 8 units for 80 %);
  - none: OLMoE. Predictor "largest layer-0 share of the residual difference >= 0.4" matches 92 % of 960 pairs (between models).
- **Necessity vs sufficiency under the swap** (A7 i): wherever a site exists, all early units are as necessary as sufficient (0.97-0.99
  both); in OLMoE neither (0.02 / 0.03): its difference travels by the embedding / attention path, while its margin is still a step along
  the input path.
- **IG and Shapley on the input path** (A5, 6 models): units switch nearly together (weighted SD 0.005-0.03; Qwen3 0.066); the
  random-order value implied by the measured switching equals Shapley (r 0.99-1.00; Qwen3 0.91 with sampling); IG does not follow it
  better than Shapley, and the late-vs-early switcher sign test is flat. The paper plan's "asynchronous switching" explanation fails;
  the gap comes from the non-multilinear (step-like) response (network margin vs multilinear extension r 0.90-0.93) and double-counted
  relays. Proposition 2 (classical in substance) gives synergy to the LAST unit to switch; the plan's "favours early switchers" is
  corrected.
- **IG over the activations** (A6, Proposition 3): computes each layer's restricted game, so cross-layer relays get 0.04-0.11 of their
  Shapley share; EAP-IG keeps them (r 0.93 with Shapley) but over-credits relays 0.4-9x.
- **Formal section W1** written with proofs (definitions, Prop. 1 Owen, Corollary 1, Prop. 2 with bridge assumptions, Prop. 3,
  Observation 2 with the freezing term); **W2** pros / cons table.

## 4. RelP-cf: our tests, Arora et al.'s models, the original benchmark

**Our pipeline** (`relp_moe_p11_tests.md` 1; whole experts, held-out, capped log-K areas, 95 % paired bootstrap):

| test | RelP-cf minus RelP, pooled over 23 cells | cells better / worse | notes |
|---|---|---|---|
| rescue | +0.081 | 17 / 2 | where the miss is the gate product (SVA Mixtral, Mistral, Qwen3-4B, Llama; IOI Mixtral, Mistral) |
| faithfulness, mean reference | SVA +0.046 (6 / 6) | - | role-unit tasks: test blind (~0 for every ranking) |
| faithfulness, twin reference | +0.043 | 19 / 4 | SVA +0.065, 6 / 6, K = 20 +0.20; other tasks +0.035, still 0.12 below IG |
| completeness | +0.020 | 11 / 7 | SVA -0.020; worse at K = 5 in 4 / 6 SVA models |
| Hcf (rescue, twin faithfulness, completeness) | +0.059 | 18 / 4 | within 0.05 of the best in 16 / 23 cells (IG 23 / 23) |

Why: RelP-cf ranks the layer-0 changed-word unit first where the half rule hid it; that unit is sufficient (0.89-0.99 alone) but
redundant under mean removal in the Mistral family and necessary in Llama; the K = 5 completeness change follows that redundancy
(Spearman 0.54, p = 0.008). Binding is not repaired by any RelP variant (loss in frozen attention / normalisation). No half rule gets
most of the gain with less completeness cost (Hcf +0.039, 21 / 1).

**Neuron level in our pipeline** (X9b, six SVA models, `relp_moe_p11_tests_cf.md` 6): RelP-cf minus RelP, pooled: rescue K = 10 / 50
/ 200 +0.17 / +0.15 / +0.03; mean-reference faithfulness K = 50 +0.22 (5 of 6 models better) but K = 200 -0.13 and K = 1000 -0.16 (0 of 6
better); remaining after removal worse at K = 10 / 50 (+0.15 / +0.05). Llama-3.1-8B is worse at every K (faithfulness K = 200 -0.42),
as in Arora et al.'s pipeline. RelP-cf ties EAP-IG on rescue but trails it on large-K faithfulness (-0.14 at K = 200). No half rule:
+0.18 faithfulness at K = 50, neutral at K = 200, completeness unchanged. So at neuron level RelP-cf helps small circuits (K <= 50) and
hurts the ~200-neuron regime of Arora et al.'s headline, which is where their test looks.

**Arora et al.'s pipeline** (`relp_moe_p11_arora.md`; their code, pairs, thresholds, mean ablation, MLP-activation neurons):

| model | F@100 RelP fixed -> RelP-cf | RelP-cf minus RelP fixed (95 % CI) | best RelP variant at K <= 100 |
|---|---|---|---|
| Llama-3.1-8B | 0.74 -> 0.53 | -0.21 [-0.25, -0.18] | no half rule (F@100 0.85) |
| Llama-3.1-8B-Instruct | 0.79 -> 0.48 | -0.31 [-0.34, -0.28] | no half rule |
| Gemma-2-2B (our port of their rules) | 0.62 -> 0.91 | +0.29 [0.25, 0.33] | RelP-cf |
| Gemma-2-9B (our port) | 0.55 -> 0.69 | +0.14 [0.12, 0.16] | RelP-cf |

- Completeness barely moves (|delta C@100| <= 0.04).
- Diagnosis (correlational): RelP-cf's scores overshoot more the farther a layer is from the output (middle layers ~7x IG on Llama,
  ~3.7x on Gemma); Llama has a strong early site (layer 0 holds 30 % of IG's mass vs 1-5 % on Gemma), which the overshoot amplifies until
  RelP-cf's top 100 holds 2.5-4 late writers vs ~44 for RelP.
- Their evaluation selects by |score|; signed order raises every method and removes most of RelP-cf's Gemma win (left at K = 50 only).
- Same neuron sets under our tests: rescue favours RelP-cf at small K only where an early site exists (Llama K = 10: 0.78 vs 0.37);
  twin-reference keep favours RelP-cf at K = 50-100 in all four models.
- The authors' code cannot run Gemma-2 (`variance_epsilon` error); the paper has no RelP numbers for Gemma.

**Original RelP benchmark** (X2): Table 5 reproduces only with the identity rule switched on (Pythia-410M MLP 0.52 without, 0.90 with);
RelP-cf lifts RelP's weakest model Qwen2-7B from 0.60 / 0.57 / 0.54 to 0.89 / 0.73 / 0.67 (residual / attention / MLP) and lowers MLP
agreement on Qwen2-0.5B and Gemma2-2B.

**Reading.** RelP-cf is a real but partial and architecture-dependent repair: it reliably helps swap-type tests and twin-reference
faithfulness, it does not beat RelP on Arora et al.'s headline test on their main model, and a simpler change (no half rule) is as good
or better in most places. It does not carry a methods paper on its own (consistent with the paper plan 3.6). The robust lessons are
(i) RelP's early-site miss, (ii) method rankings flip with the test, and (iii) signed selection.

## 5. What this says about how MoEs work (aligned with MoE and dense work)

| finding | evidence | prior MoE work | prior dense work |
|---|---|---|---|
| Early features are neuron coalitions inherited from the dense MLP; the MoE only decides whether they appear as one expert or a coalition of experts | dense layer-0 MLPs: best neuron <= 2 % of D, 16 / 32 IG-ranked neurons restore 0.55-0.67 / 0.83-0.85, single-patch ranking fails (X4); LLaMA-MoE top-2 experts reproduce the parent's game over the same neuron groups (singles 0.62 vs 0.61, order 2 +0.73 vs +0.74); the residual model re-concentrates it (5.5 vs 1.2 logits); Mixtral keeps one unit because its experts are full copies of Mistral's MLP0 (Phase 10) | agrees with design-level precedents (He et al. 2410.07524: a sharded MLP reproduces the parent only if every shard is selected; MoEfication); contrasts with "one expert = one skill" and with "one expert dominates" (true at the late site only); first causal test | agrees with superposition / distributed early features (Gurnee et al. "Finding Neurons in a Haystack"; "Fact Finding": detokenisation as a Boolean AND); first exact neuron games at a real site |
| A routing channel exists where later routing encodes the label; it is an AND of the early write and the later expert switch | channel tracks label information in later routing (Pearson 0.93, 20 SVA cells) and route-swap rescue (Spearman 0.78, 28 cells); routing alone restores <= 0.27; Qwen3 L2E115 routed at the noun iff plural (1.00 bit); LLaMA-MoE no channel in any cell | agrees with Xu et al. 2611.26075 and concurrent Ahmed & Bandarkar 2612.12529 (frozen downstream routers remove 31-44 % of an early misroute's damage); new: task / model dependence and a predictor | no dense analogue (closest: attention-pattern changes, self-repair) |
| The router under ablation does not cause the low faithfulness of small circuits but changes method comparisons | holding routing moves keep / remove by <= 0.13; OLMoE re-routing partly repairs, Qwen3 / Mixtral re-routing hurts; Qwen3 K = 20 order flips (IG +0.09 live vs RelP / exact +0.12 held) | new | dense tests freeze nothing comparable |
| Observational pair statistics do not reveal causal coalitions | co-routing and label synergy vs causal pair interaction |Spearman| <= 0.1 (fine-grained MoEs, also LLaMA-MoE shards); order >= 3 sites invisible to pairwise indices | contrasts with co-activation-based merging / pruning heuristics; agrees with "observational synergy != interventional synergy" (Riedl & Rosas 2026) and with routing statistics not ranking units (Engmann et al.) | - |
| OLMoE carries the difference past its early units | early units neither sufficient nor necessary (0.02 / 0.03); embedding still 0.64 of the residual difference after layer 2 | new | - |
| Circuit size follows the neuron pool per layer | K80 x2.4-2.7 for an 8-10x pool (Mixtral, Qwen3), x0.8-1.0 for LLaMA-MoE | contrasts in raw count with "MoEs have fewer, cleaner units" (Herbst et al., Goodfire); agrees on specificity | Arora et al. ~200 neurons |

Earlier MoE findings that stay (Phase 10): routing statistics do not rank causal importance; super experts dominate zero-baseline
attribution; Mixtral L0E002 is real, sufficient not necessary, explained by upcycling; late experts write task-specifically.

## 6. Discussion hypotheses (plan W3) and verdicts

| # | result | hypothesis | test | verdict |
|---|---|---|---|---|
| 1 | early site one unit vs coalition | decided by how the dense MLP was cut into experts | X3, X4, A2 | **revised**: the coalition exists in the dense MLP's neurons; the cut decides only whether it is exposed as several experts (partition, fine-grained) or hidden in one (copies, always-on residual) |
| 2 | routing channel depends on the task | large when later routing carries the label | A4 | supported (Pearson 0.93); mostly a Qwen3-vs-rest contrast |
| 3 | binding defeats every RelP variant | frozen attention pattern | (X7, not run) | open |
| 4 | OLMoE has no early site | difference not routed through the early units | A7 i + necessity | supported ("no threshold" rejected) |
| 5 | Mixtral needs more neurons than Mistral, LLaMA-MoE as many as its parent | neuron pool per layer | A7 ii | supported (three matched pairs) |
| 6 | keep collapses for small circuits in MoEs | routing switches under ablation | X6 | rejected (<= 0.13) |
| 7 | RelP-cf overshoots | errors compound with depth | A7 iv, X1 diagnosis | partly: overshoot grows with distance from the output within a model (X1), not with model depth across models (A7 iv) |
| 8 | IG fails on Qwen3 e3_e2a at K = 5 | non-monotone path | A7 iii | rejected; cause: an incomplete AND coalition at K = 5 |
| - | IG's gap to Shapley | asynchronous switching along the path | A5 | rejected; non-multilinear response and relays |

## 7. MoE good / not for interpretability; drawbacks shared with dense models

| | for attribution and circuit work, MoE is ... | evidence |
|---|---|---|
| good | discrete, sparse units: exact all-subset references at real sites | X8 games (6-9 players) |
| good | a dense parent with a recoverable partition: controlled inherited-vs-created tests | X3 (bijection, cos 0.99) |
| good | one expert can carry a behaviour; late experts are task-specific | Mixtral L0E002; Phase 9 map |
| good | routing statistics are a cheap screen | Phase 10 (screen, not rank) |
| bad | features can be split over experts so no expert matters alone | Qwen3 order >= 3 site; LLaMA-MoE top-2 |
| bad | a routing channel (write x switch) that frozen-router attribution and pairwise routing statistics cannot see | A4, A3 |
| bad | a live router changes method comparisons under ablation | X6 |
| bad | noisier exhaustive references (routing near-ties) | Phase 9 (bf16 floor 3x the dense sibling) |
| bad | size and unit conventions mislead (E / k sparsity illusion; pool-dependent neuron counts) | Phase 10, A7 ii |

| drawback | dense | MoE | best dense citation |
|---|---|---|---|
| one-point linearisation misses thresholded early writes (RelP, attribution patching) | yes (incl. non-gated GPT-2 / Pythia) | yes | Marks et al. App. H |
| single-unit patches miss coalitions; single-neuron ranking fails inside an MLP | yes (X4) | yes (more often at expert level) | Zhang & Nanda sec. 5 |
| frozen attention / normalisation hide attention-driven computation (binding) | yes | yes | Ameisen et al. 2025 |
| tests disagree by design; swap vs mean ablation disagree on early units | yes | yes | Chen et al. 2025; Heimersheim & Nanda |
| zero baselines favour massive-activation units | yes | yes (super experts) | Sun et al. 2024 |
| |score| selection mixes in anti-writers; signed selection helps | yes (Llama, Gemma) | yes (Phases 9-10) | McGrath et al. 2023; Gurnee et al. 2024 |
| routing channel, route-flip noise, routing statistics as attributions | no | yes | - |

## 8. What the results mean for the paper (input to the path decision)

- **Path 2 (RelP methods paper) is not supported by these data.** RelP-cf does not beat RelP on Arora et al.'s headline test on their
  main model; its Gemma win mostly disappears with signed selection; "no half rule" is as good in most cells; RelP-cf is uncalibrated
  (layer-0 sums 1.3-15x the exact effect) and does not repair binding. A methods paper would need the full counterfactual rule set (X7,
  not run) to be calibrated and to fix binding.
- **Path 1 (method comparison + how MoEs work) is strengthened.** New material: a formal section with proofs; a validated and general
  RelP drawback with precise claim wording; the "inherited coalition" result with a matched parent; a routing channel with a predictor;
  pair statistics that fail as a negative control; the router's role under ablation; method rankings that flip with the test (Arora
  models).
- Corrections the paper plan needs: the "MoE-amplified: how the MLP was cut decides whether an early site is one unit or a coalition"
  row (plan 3.7) becomes "the coalition is inherited from the dense MLP; the cut decides whether it is exposed"; the "early switchers"
  remark (plan 7.2 / 7.3.1) is replaced by Proposition 2 (synergy to the last switcher) and the A5 result; the routing-channel row gains
  the predictor; cite Ahmed & Bandarkar 2612.12529 (concurrent) and Li & Subramani 2605.08348 (precedent).

## 9. Caveats

- SVA dominates the formal and MoE items (early site, 40 pairs per task); the routing-channel correlation rests mostly on Qwen3 vs the
  rest; X3 rests on one family of SFT checkpoints; A7 ii on three matched pairs.
- Gemma-2 RelP numbers come from our port of the authors' rules (their code cannot run Gemma-2); Instruct models are evaluated on SVA,
  which the paper does not do; X1 intervals cover the 40 test pairs only.
- X2's word lists and aggregation are unspecified in the RelP paper; our attribution-patching MLP agreement on GPT-2 (0.68) is far from
  the paper's 0.20.
- Mixtral-8x22B was deleted: no path states, no route swap.
- Not run: X7 (full counterfactual rules, binding decomposition), pending the path decision; the secondary X1 evaluation on our pairs
  (out of memory at load; covered by X10 and the verification).

## 10. Decisions for the user

1. Path: path 1 (recommended on these data) or still path 2 (then X7 first, ~1-2 days code + 4-6 GPU-h).
2. Whether to report the signed-selection finding and the release defects (causal mask, IG interpolation, identity rule off in the
   README usage) neutrally in the paper's appendix (no upstream reports, as decided earlier).
3. Venue timing: ICML 2027 (paper 2027-01-22) with the corrections of section 8.
4. Commit and push of Phase 11 (results, sections, scripts; large regenerable files to be gitignored as in Phase 10).
