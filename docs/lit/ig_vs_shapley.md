# Integrated gradients (path methods) vs Shapley values as attribution and selection tools: pros and cons

Literature review for Phase 11 (item L3 of `docs/relp_moe_phase11_plan.md`; the team note "Pros and cons of using IG / Shapley values
over input interpolation"; feeds W2, A5, A6). Agent p11-lit-igshap, 2026-12-13. Extends `docs/lit/ig_methods.md` (IG variants, EAP-IG,
MIB names, conductance, Ancona et al. Prop. 4, Dhamdhere et al., quadrature in circuit papers, MoE switching: Nguyen 2026, Xu et al.
2026), which is not repeated; coalition / interaction theory (Harsanyi dividends, interaction indices, AND / OR literature) is L2's file
`docs/lit/coalitions_interactions.md`.

Status marks per entry: **[read in full]** = full text opened and queried for the cited points; **[read in part]** = full text opened,
only the named part read (long HTML pages are cut by the reader; the part is stated); **[abstract]** = abstract / listing page or a
search-engine summary of it only; **[unverified]** = not opened in this review (classical references cited from other papers).
Statements marked "(our derivation)" are ours, not the cited authors'.

**Notation.** Clean sentence A, counterfactual sentence B, metric F (logit difference). At a site, the players are units u = 1..n
(experts / expert-positions / neurons / MLPs) with states q_u^B, q_u^A. The **unit game** is v(S) = F(run on B with the units in S set to
their A-states, everything else recomputed) − F(B): this is **Baseline Shapley (BShap)** in the sense of Sundararajan & Najmi with B as
the baseline, and an interventional (do-) value function in the sense of Janzing et al. The Shapley value φ_u averages u's marginal
contributions v(S ∪ u) − v(S) with weight |S|!(n−|S|−1)!/n!; the Banzhaf value β_u averages them uniformly over the 2^{n−1} sets S.
Write s ∈ [0,1]^n for continuous "switch" variables and ṽ for the multilinear extension of v. **IG over the inputs** (EAP-IG / our
standard form) and **conductance** (our path-integral form) move the input embedding from B to A; each unit then moves along its own
network-made path q_u(α). **IG over the activations** (Marks et al.) moves one layer's activation from one run toward the other with
everything else natural.

---

## 1. Answers by topic

### 1.1 Path methods, their axioms, and exactly when IG equals the Shapley value

- **Two continuous extensions of the Shapley value.** IG is the Aumann-Shapley cost-sharing rule (Aumann & Shapley 1974; Sundararajan
  et al. 2017); the discrete Shapley value of the corner game is the Shapley-Shubik rule. Both are path methods: Friedman (2004) represents
  every additive cost-sharing method as a mixture of path methods and uses the paths behind Aumann-Shapley, Shapley-Shubik and serial
  cost sharing to prove their consistency [abstract]; the paths are the diagonal (Aumann-Shapley) and the uniform mixture of the n!
  one-at-a-time, axis-parallel paths (Shapley-Shubik) (standard; our wording). Sundararajan & Najmi (2020,
  §4.1) give the bridge in ML terms: splitting each feature into m micro-features, "as m increases, the density of the random walks
  converges to the diagonal of the hypercube, and if the function f is smooth, then running Shapley on these micro-features is equivalent
  to running IG on the original features."
- **The axioms that separate them.** Sundararajan & Najmi (2020, Cor. 4.3 / 4.4): BShap is the unique method with Linearity, Dummy,
  Affine Scale Invariance (ASI), **Demand Monotonicity** and Symmetry; IG is the unique method with Linearity, Dummy, ASI,
  **Proportionality** and Symmetry. Proportionality: "If the function f can be rewritten as a function of sum x_i, and the baseline (x') is
  zero, then the attributions are proportional to the explicand values(x)." Demand Monotonicity: "the attribution of feature i should only
  increase if the value of feature i increases, with all else held fixed." So the one axiom that differs is proportional sharing (IG) vs
  pivot-based sharing (Shapley).
- **Exactly when they coincide.** Sun & Sundararajan (2011, Thm 4.1 and converse Thm 4.4): "the Aumann-Shapley method coincides with
  the Shapley-Shubik method for multilinear functions", and if the two agree for a function, the function is a multilinear plus an
  additively separable function [read in part]. Owen (1972) [abstract]: for EVERY game, φ_u = ∫₀¹ ∂_u ṽ(t·1) dt, i.e. the Shapley value is
  IG applied to the game's multilinear extension along the diagonal; Owen (1975) [abstract]: the Banzhaf value is ∂_u ṽ at the centre
  (½, ..., ½). Hama, Mase & Owen (2022, Thm 1, Cor. 1) re-prove the coincidence for sums of products of one-variable functions and note
  that a ratio of multilinear terms (their cohort-Shapley value function) is only "very nearly multilinear over most, though not all, of
  [0,1]^d" [read in part]. Deng et al. (2024, Thms 7 and 9) give the general allocation rule for analytic functions: the Shapley value
  allocates each Taylor interaction term "uniformly ... to all the s=|S| variables involved", IG allocates it with weight "proportional to
  the degree κ_i of the variable i" [read in part]; Lundstrom & Razaviyayn (2023): "IG distributes the function change of F(y)=y^m to x_i in
  proportion to m_i" (x₁¹⁰⁰x₂: IG 100/101 vs Shapley ½).
  **Reading for us (our derivation):** IG along the straight line between the B- and A-states of the units equals the exact unit-game
  Shapley value iff F, as a function of the unit states on that box, is multilinear plus additive. Three things break it in our setting:
  (i) **non-multilinear dependence**, e.g. a steep threshold of a weighted sum F = g(Σ w_u s_u): IG then gives shares ∝ w_u (Proportionality,
  after ASI rescaling), while Shapley gives pivotality shares (a weighted-majority power index); example: weights 0.45 / 0.45 / 0.10,
  threshold 0.5, any two units suffice: Shapley ⅓ each, IG 0.45 / 0.45 / 0.10, Banzhaf ½ each; the classic "weight is not power" result of
  voting theory (Banzhaf 1965 [unverified]); (ii) **non-diagonal unit paths**: input interpolation moves unit u along q_u(α); if
  q_u(α) − q_u^B = h_u(α)(q_u^A − q_u^B), input-path conductance restricted to the site is the path method with path (h_1, ..., h_n) in switch
  space (a monotone path method in Friedman's sense if every h_u is monotone). With equal h_u it is the diagonal; otherwise it is biased
  toward the units that are **pivotal along that path**: in a complementary (AND-like) game the units that switch on LAST (their increment
  happens when the partners are present: for F = Π s_v, unit u's credit is ∫ Π_{v≠u} h_v dh_u), in a redundant (OR-like) game the units
  that switch on FIRST, in a k-of-n threshold the k-th. **Correction to `docs/paper_storyline_icml2027.md` 7.2 Remark / `docs/lit/
  paper_exemplars_theory.md` ("favours early switchers") and A5:** early switchers are favoured only where the site is redundant; in
  Qwen3's near-AND game the bias is toward late switchers. A5 should record, per unit, the α at which it switches and test the sign of the
  bias against the game's Harsanyi profile (L2 / A2), not only the spread.
  The two forms react differently (our derivation): conductance (path-integral form) is the path method above, ∫ ∂_u F(h(α)) dh_u(α); the
  standard form (EAP-IG) is Δq_u · ∫ ∂_u F(h(α)) dα, i.e. it averages the partners' presence uniformly over α instead of at the moment u
  moves. For two AND partners with unit 1 switching at α ≈ 0.2 and unit 2 at α ≈ 0.8, conductance gives ≈ 0 / 1, the standard form
  ≈ 0.2 / 0.8, Shapley ½ / ½. Both coincide with Shapley on the diagonal; off it the standard form is the less extreme. This may be why
  EAP-IG tracks Shapley better than conductance at 8x22B (0.93 vs 0.82); in Qwen3 the two are level (0.56 / 0.58 in the sub-game, 0.81 /
  0.82 in the 28-unit game), so the evidence is mixed: a testable prediction for A5 (the gap should grow with the spread of switching
  points).
  (iii) **mediation**: input IG perturbs the input, so the gradient for unit u is taken with every bypass route (the
  embedding in the residual stream, attention, other positions) at its α-state, whereas the game holds those routes at B; the link to the
  unit game requires the site to carry nearly all of F(A) − F(B) (v(N) / (F_A − F_B) = 0.97-0.99 at 8x22B, 0.89-0.96 for the Qwen3
  sub-game) (our derivation).
- **Uniqueness claims for IG are weaker than often cited.** Lundstrom, Huang & Razaviyayn (2022): Sundararajan et al.'s Prop. 2 (path
  methods are the only methods satisfying their axioms, citing Friedman) is false outside Friedman's cost-sharing class (non-decreasing
  C¹ functions, non-negative shares); it is restored with an extra axiom, non-decreasing positivity (Thms 2, 3); non-monotone paths give
  negative shares for non-decreasing F (x₁x₂² example: (−2/3, 5/3)); with ReLU / max "IG(x,F) may fail to be Lipschitz continuous in x"
  [read in part]. Lerma & Lucas (2021) show that straight-line IG "is not the unique path method that is symmetry-preserving", while calling
  their counterexample "artificial" [read in full]. Kapishnikov et al. (2021): "each path from the baseline to the input constitutes a
  different attribution method" [read in part].
- **Non-straight paths.** Guided IG (Kapishnikov et al. 2021) moves the features with the smallest gradient first to avoid "regions of
  correlated, high-magnitude gradients on irrelevant pixels found along the straight line integration path", keeps completeness, and is
  longer than the straight path; Blur IG (Xu, Venugopalan & Sundararajan 2020) removes the baseline by a scale-space path [abstract];
  Split IG (Miglani et al. 2020) integrates only the unsaturated part, since gradients in saturated regions "contribute disproportionately"
  [abstract]; DIG (Sanyal & Ren 2021) uses monotone paths through word embeddings; Sequential IG (Enguehard 2023) moves one word at a time
  with the others fixed [abstract]. Every one of these is a different point in Friedman's family: none is closer to the Shapley value by
  construction (our reading). For units, our network-made unit path is fixed by the model; we choose only the input path (straight).
- **Quadrature and step counts.** Sundararajan et al.: 20-300 steps for completeness within 5 %. Sotoudeh & Thakur (2019, ExactLine: exact
  IG for piecewise-linear networks): with the usual step counts "the approximate IG has an error of 25−45%" on CIFAR10 networks, "the
  existing use of IG in practice may be misleading", and the trapezoid rule needs 20-40 % fewer samples than left / right sums [read in
  part]. Captum's default is Gauss-Legendre, 50 steps, with an optional "convergence delta" (completeness residual) [read in full].
  Janizek et al. bound the Riemann error by the left-right gap (via `ig_methods.md`). Circuit papers: Hanna et al.: m = 2 unfaithful on
  Greater-Than, m > 2 all similar; MIB Z = 5; Marks / Arora N = 10 (all in `ig_methods.md`). Reading: magnitudes need many steps, rankings
  few; our 2 = 8 steps for ranking is consistent with Hanna et al. on all but one task; the completeness residual is the cheap check.

### 1.2 Baselines / endpoints and off-distribution intermediate points

- **Baseline dependence is the price of completeness.** Both IG and BShap explain F(x) − F(x′) relative to a chosen x′. Sturmfels,
  Lundberg & Lee (2020): with a black-image baseline "integrated gradients will not highlight black pixels as important"; six baselines
  compared, "We have many baselines and no conclusion about which one is the 'best'" [read in full]. Chen, Covert, Lundberg & Lee (2023):
  "the choice of baseline heavily influences the feature attributions", all-zero baselines are counterintuitive because the meaning of
  zero is arbitrary [read in full]. Remedies average over baselines: expected gradients (Erion et al. 2021: IG averaged over references
  drawn from the data, one gradient per sample; "also a diagonal path method", so it keeps IG's axioms) [read in part]; SHAP's
  GradientExplainer describes expected gradients as approximating SHAP values [read in full]; random-baseline Shapley (RBShap, Sundararajan &
  Najmi). **For us the baseline is not a free parameter: it is the counterfactual sentence B**, which is the recommended choice in circuit
  work (MIB: counterfactual ablations beat mean / optimal; Heimersheim & Nanda; Zhang & Nanda; see `ig_methods.md`). The remaining
  dependence is on which counterfactual is chosen (donor choice), the same for IG and Shapley.
- **Off-distribution points: both methods visit them, at different places.** IG's interior points are interpolated inputs: Sturmfels et
  al.: "those interpolated images don't belong to the original training distribution either"; for text, interpolated embeddings
  correspond to no word (Sanyal & Ren 2021: word-approximation error of the straight path 0.344 vs 0.227-0.229 for DIG on DistilBERT /
  SST2, "not close to zero yet"; weak correlation 0.32 with log-odds, so harm is unproven) [read in part]; Enguehard (2023): interpolating
  all words at once produces sentences with no clear meaning [abstract]. Shapley's evaluation points are **hybrid states**: some units at
  their A-states, the rest at their B-states, everything downstream recomputed. In tabular ML this is the off-manifold problem of
  interventional / baseline Shapley (Frye et al. 2021: such methods "evaluate the model outside its domain of validity"; a model retuned to
  agree on 98.5 % of the data hides its use of a feature from off-manifold Shapley) [read in part]; Kumar et al. (2020): interventional
  methods "evaluate the model on out-of-distribution samples" [read in part]; Hase, Xie & Bansal (2021): removal-based explanations and their
  metrics rest on out-of-distribution counterfactual inputs ("socially misaligned") [read in part]. In mechanistic interpretability the
  analogue is patched internal states activating "a dormant parallel pathway" (Makelov, Lange & Nanda 2023) [abstract]. The on-manifold
  alternative (conditional Shapley) is not available to us and not wanted: it credits units the model does not use (Janzing et al. 2020:
  "ϕi≠0 does not imply that f depends on xi"; Sundararajan & Najmi Example 3.3: CES credits 7 of 10 dummy features); Chen, Janizek,
  Lundberg & Lee (2020): "Being true to the model is the best choice for most applications" [read in part]. **So both our methods are
  "true to the model" (interventional), and both are exposed to off-distribution evaluation**; the difference (our reading) is that IG's
  interior points are off-manifold in the INPUT (an embedding between two words, then natural computation), whereas Shapley's hybrids are
  real unit states in unnatural combinations, the same kind of state every patching experiment (rescue, keep, remove) already uses.

### 1.3 Shapley values as an explanation tool: value functions, cost, problems, Banzhaf

- **Value functions.** SHAP defines the game by conditional expectations and then approximates it under "feature independence" and
  "model linearity" (Lundberg & Lee 2017, Eqs. 11-12) [read in part]; Janzing et al. (2020) argue the independence formula is in fact the
  correct, interventional one [read in part]; Sundararajan & Najmi separate CES, BShap and RBShap. Our unit game (patching) is BShap /
  interventional by construction.
- **Cost and estimators.** Exact: 2^n evaluations ("several techniques must examine all 2^d subsets", Covert, Lundberg & Lee 2021) [read in
  part]; NP-hard in general (Chen et al. 2023). Sampling: permutation sampling (Castro, Gómez & Tejada 2009, any semivalue) [abstract];
  KernelSHAP = weighted least squares with the Shapley kernel (Lundberg & Lee Thm 2; regression cost O(2^M + M³) exact) and its unbiased /
  paired-sampling versions (Covert & Lee 2021) [abstract]; multilinear-extension sampling (Okhrati & Lipani 2021: sample q ∈ [0,1], include
  each player with probability q, estimators "converge to the true Shapley values as Q and M increase") [read in part]; kernel herding /
  QMC permutations (Mitchell et al. 2022) [abstract]; SVARM, variance O(log n / (T − n)) (Kolpaczki et al. 2024) [abstract]. Benchmarks:
  antithetic sampling gives "near-best convergence in practice"; antithetic KernelSHAP fastest at 10-79 features (Chen et al. 2023). For
  network components: Neuron Shapley ≈ 4.5×10⁷ forward passes for Inception-v3, with truncation and a bandit that only separates the top
  k, ~11× fewer samples (Ghorbani & Zou 2020) [read in part]; sampled Shapley over attention heads costs 124-252× a per-head patch scan,
  up to 7.3 h per task on Qwen3 (Vaidyanathan et al. 2026, Slaying the Hydra v2) [read in full]; MSA over all 256 Mixtral-8x7B experts
  (1,000 orderings) "just under nine days" on one A100 (Dixit et al. 2025) [read in part]. Our sites (n = 6-9) need 64-512 patched passes per
  pair, exactly enumerable; Qwen3's 27-28 units are not.
- **Known problems.** Kumar et al. (2020): no clean choice of value function; interventional evaluation off-distribution; for a product of
  independent zero-mean features every feature gets f(x)/d "regardless of its own value"; Shapley values give no contrastive or actionable
  answer; use only "in narrowly constrained settings where they admit a clear interpretation" [read in part]. Kumar et al. (2021, Shapley
  residuals): a vector-valued measure of what the Shapley value loses for non-additive games [abstract]. Huang & Marques-Silva (2023):
  Shapley values can rank provably irrelevant features above relevant ones [abstract]. Bilodeau et al. (2024, PNAS): for any complete and
  linear method (IG and SHAP both are, App. Props A.3 / A.6), testing local model behaviour (recourse, spurious features, sensitivity) is
  no better than random guessing on rich model classes (Thm 3.3 / 3.4), while "repeated model evaluations" succeed (Thm 5.1) [read in part]
  — a statement about local sensitivity hypotheses, not about selecting a sufficient set of units (our reading).
- **Removal-based explanations and selection.** Covert, Lundberg & Lee (2021) classify methods by (removal, model behaviour, summary);
  summaries are attribution (Shapley, Banzhaf, leave-one-out) or **selection** (a subset: L2X, INVASE, masking); "the Shapley value
  provides the most complete explanation" for attribution, but selection explanations "do not seem to satisfy properties that are
  analogous to the efficiency or additivity axioms", and "these properties are insufficient to derive a unique, axiomatic approach"
  [read in part]. Leave-one-out "may lead to near-zero attributions for groups of correlated features".
- **Banzhaf and other semivalues.** Banzhaf = uniform weights over coalitions (a semivalue); the gradient of ṽ at the centre (Owen 1975);
  the best unweighted least-squares additive approximation of the game (Hammer & Holzman 1992, via Wang & Jia [unverified]); characterised by
  2-efficiency (Lehrer 1988) [abstract]. Data Banzhaf (Wang & Jia 2023): Banzhaf "achieves the largest safety margin among all semivalues"
  (Thm 4.6) against perturbations of the utility (noise), and an estimator reusing every evaluation for every player saves a factor n in
  samples (Thm 4.9); efficiency "receives more controversy than the other three" axioms and is "considered not essential" for ranking
  [read in part]. WeightedSHAP (Kwon & Zou 2022): the Shapley value's equal weighting of coalition sizes can be "mathematically suboptimal by
  assigning larger attributions for less influential features"; learning the semivalue weights to recover the prediction with few top
  features always beats Shapley on that criterion [read in part]. In Harsanyi form (standard; our derivation) φ_u = Σ_{S∋u} d_S/|S| and
  β_u = Σ_{S∋u} d_S/2^{|S|−1}: the two rank units alike when the dividends sit at one order, and Banzhaf discounts high-order dividends
  exponentially; this is why Banzhaf tracks Shapley at 0.97 even in Qwen3's near-AND sub-game while path methods do not.

### 1.4 Shapley vs selection (credit allocation vs finding a sufficient set)

- **The literature separates the two goals.** Fryer, Strümke & Nguyen (2021): the axioms "may, in some cases, imply the opposite" of what
  feature selection needs; a feature's average over all sub-models "may not be indicative of the particular performance of that feature
  in the set of optimal submodels"; "secret holder" example: a feature worthless alone but making any team maximally valuable gets the
  LOWEST Shapley value although it is in both optimal pairs [read in part]. Covert et al. (2021): selection is a separate summary without an
  axiomatic solution. Kwon & Zou (2022): reweighting coalitions improves top-k recovery. Hase et al. (2021): a search method (Parallel Local
  Search) beats salience methods (LIME best among them; IG included) on sufficiency (+12.9 points over LIME) and comprehensiveness (+20.8)
  at a matched budget of ~1,000 passes [read in part]. Neuron Shapley (Ghorbani & Zou) is the counter-example where Shapley-based top-k
  removal beats conductance (top-10 / top-20 class-specific filters: accuracy 20 % / 8 % vs 64 % / 40 %) [read in part]; Slaying the Hydra
  v2: sampled Shapley top heads give the highest kill and faithfulness on Qwen3 (0.78 / 0.57) but the lowest task-specificity ("net" 0.19
  vs 0.49 for their optimised method; "Sampled Shapley values do not improve net and cost far more") [read in full].
- **What the theory implies for AND sites (our derivation).** In a unanimity game of m units, φ_u = d/m for every member and 0 outside,
  so the Shapley ranking finds the members; but no set of K < m units has any value, whatever the score. An additive score can rank a
  coalition correctly; it cannot make a smaller set sufficient. In a k-of-n threshold, any k members are sufficient, and Shapley's top-k is
  optimal if the game is symmetric; with unequal weights Shapley's pivotality and IG's proportionality can disagree on credit while both
  select a sufficient set (example in 1.1). Selection by marginal gains from the empty set (forward greedy) is myopic at AND / threshold
  sites (its first pick is the best single; classical guarantees for greedy need submodularity, Nemhauser, Wolsey & Fisher 1978
  [unverified]); our forward greedy 0.57-0.79 vs Shapley top-3 0.77-0.94 at 8x22B is that effect.
- **Consequence.** Shapley is the reference for CREDIT (who carries the joint effect); the reference for SELECTION is the best K-set of the
  same game (which we have: "optimum" column). Both should be reported; neither should be called "the ground truth" for the other.

### 1.5 Use in circuit discovery / mechanistic interpretability, and MoE

- **Gradient path methods are the standard selectors**: EAP-IG (Hanna et al. 2024), MIB's best method EAP-IG-inputs with counterfactual
  ablations, IG over the activations (Marks et al.), AtP / AtP* as single-point approximations (all in `ig_methods.md`). None of these
  papers compares against a Shapley reference.
- **Shapley over network components** has a long but separate history: Multi-perturbation Shapley-value Analysis (MSA; Keinan et al.
  2004) [abstract], with the argument that lesioning one element at a time "provides misleading results" (Fakhar & Hilgetag 2022)
  [abstract]; Neuron Shapley (Ghorbani & Zou 2020); Shapley Head Pruning (Held & Yang 2023) [abstract]; MSA over the 256 experts of a
  4-bit Mixtral-8x7B-Instruct (Dixit et al. 2025: layer-0 expert 3 cuts average accuracy by 16 % from 87.8 %; first and last layers matter
  most for factual recall) [read in part]; MoE expert pruning by sampled Shapley values with "Router-Guided Importance Sampling" (Shapley-MoE,
  Huang et al., NeurIPS 2025, Qwen2-57B-A14B) [abstract] and over observed top-k coalitions (SHAPE, Zhang 2026; Qwen3-30B-A3B) [abstract].
  **IG vs Shapley on the same network components**: only Neuron Shapley (CNN filters vs conductance) and Slaying the Hydra v2 (sampled
  Shapley vs EAP / EAP-IG / per-head patching on GPT-2 and Qwen3 heads, scored by circuit metrics, not by agreement with Shapley). No paper
  measures agreement of IG-type scores with an exact Shapley reference on transformer components, and none on MoE experts (to our
  knowledge, from the searches of this review and `ig_methods.md`).
- **Interaction effects in single patches.** Vaidyanathan et al. (2026, Curse of Multiple Mediators): every patch estimate contains an
  interaction term INT that "scales with the distance between clean and patched component activations" (Prop. 3.2, zero when the
  downstream map is affine); remedies "will require full combinatorial or recursive search over mediators"; they use exact patching
  "rather than fast approximations such as attribution patching or integrated gradients" [read in part].
- **Routing switches (MoE).** IG's completeness needs F differentiable almost everywhere along the path; top-k switching makes F jump,
  and "A nonzero net jump therefore remains outside that derivative approximation" (Xu et al. 2026, Prop. 1); in OLMoE the completeness
  residual of input IG with recomputed routing is 47-121 % and not monotone in steps, frozen routing 17-37 % (Nguyen 2026); details in
  `ig_methods.md` 1.5. A Shapley value over unit patches has no such gap: every coalition is a full forward pass with routing recomputed,
  so routing-channel effects are inside v(S) and hence inside φ (our reading); the price is that v(S) is itself discontinuous in the
  patched states, which only matters for interpolating methods.

---

## 2. Pros and cons table

"IG" = path methods over the inputs as we use them (EAP-IG standard form; conductance path-integral form; 2-8 steps; routing recomputed
at every point but not differentiated). "Shapley" = the exact or sampled Shapley value of the unit game (BShap with B as the baseline,
downstream recomputed). Each cell: what the literature says, then (→) what our data show. Our numbers: `results/sections/relp_moe_p10.md`
section 3 and `relp_moe_p10_methods.md` 1-1b (X8), Phase 9 report.

| row | IG (path methods) | Shapley value (exact / sampled) | best citations | our evidence |
|---|---|---|---|---|
| **Axioms** | + completeness / efficiency, linearity, dummy, symmetry, ASI, implementation invariance; unique with **Proportionality**. − uniqueness among path methods needs extra axioms (non-decreasing positivity); straight line not the only symmetric path; for internal units only conductance is complete, the standard form (EAP-IG) is not | + efficiency, symmetry, dummy, linearity; unique with **Demand Monotonicity** (BShap) or strong monotonicity (Young 1985); − efficiency itself is contested for ranking uses | Sundararajan & Najmi 2020 Cor. 4.3 / 4.4; Lundstrom et al. 2022 Thms 2-3; Lerma & Lucas 2021; Wang & Jia 2023; Dhamdhere et al. 2019 | EAP-IG sums to 0.39-0.63 of v(N) at the threshold / AND sites, conductance 0.73-0.89 (8x22B, Qwen3 sub-game); neither sum is the selection criterion |
| **When they agree** | equals Shapley iff F is multilinear + additive on the box, the units move along the diagonal and the site mediates the input change; otherwise shares Taylor interaction terms ∝ degree, and single-index thresholds ∝ weights | Shapley = IG of the multilinear extension along the diagonal (always); shares every interaction term equally | Sun & Sundararajan 2011 Thms 4.1, 4.4; Owen 1972; Deng et al. 2024 Thms 7, 9; Lundstrom & Razaviyayn 2023; Hama et al. 2022 | 8x22B threshold game EAP-IG r 0.93 (conductance 0.82); Mistral-7B 0.93; Qwen3 28-unit game (sampled Shapley) 0.81; Qwen3 exact 8-unit near-AND sub-game 0.56 |
| **Behaviour by game type** | additive: = single effects; AND (multilinear): 1/m each = Shapley; OR: ½ each (2 units); steep weighted threshold: ∝ weights, not pivotality; non-diagonal unit path: credit to the units pivotal along the path (last switchers in AND, first in OR) | additive: = single effects; AND: d/m each; OR: shares; threshold: pivotality (power index); averages all coalition sizes equally | Owen 1972; Sundararajan & Najmi Remark 4.5 (min: IG gives all to the argmin, BShap 2.5 / −1.5); Kumar et al. 2020 (product); Banzhaf 1965 [unverified]; our derivation | additive Mixtral-8x7B / Qwen3-4B / Llama: every method agrees (singles = Shapley r 1.00); Qwen3 near-AND: no method ranks well, path methods least bad |
| **Path dependence** | − every path is a different method; straight input line chosen by convention; network-made unit paths are not diagonal; Guided / Blur / Split / Discretized / Sequential IG all change the answer | + no path: a set function on 2^n corners; − hides the "how" (one number per unit) | Kapishnikov et al. 2021; Friedman 2004; Lundstrom et al. 2022 App. C; Sanyal & Ren 2021 | at 8x22B the standard and path-integral forms track Shapley at r 0.93 vs 0.82, the router-frozen path 0.82: the form of the path integral matters, the router choice little |
| **Baseline / endpoint dependence** | − explains F(A) − F(B) relative to B; zero / blurred / mean baselines change attributions; + with a counterfactual pair the baseline is a real sentence | − same (BShap needs a baseline; CES / RBShap average baselines at the cost of dummy violations) | Sturmfels et al. 2020; Chen et al. 2023; Sundararajan & Najmi 2020; MIB 2025 | both use the same B; donor choice is shared |
| **Off-distribution evaluation points** | − interior points are interpolated embeddings that match no token; + downstream computation is natural | − hybrid unit states (some units at A, others at B), the off-manifold problem of interventional Shapley; + each unit state is a real activation; conditional (on-manifold) Shapley is worse for our purpose (credits unused units) | Sturmfels et al.; Sanyal & Ren 2021; Frye et al. 2021; Kumar et al. 2020; Janzing et al. 2020; Hase et al. 2021; Makelov et al. 2023 | no direct measurement; both are exposed |
| **Discontinuities (top-k switches)** | − derivative misses the jump at a switch; more steps do not help; completeness residual 47-121 % in OLMoE; frozen routing changes the function attributed; + values at path points include the switches, conductance books a unit's own jump | + each v(S) is a full forward pass with routing recomputed, so routing-channel effects are included; − none specific | Xu et al. 2026 Prop. 1; Nguyen 2026; Sundararajan et al. 2017 (measure-zero condition) | router-frozen path recovers 0.68-1.50 of the exact early effect; routing channel 20-91 % of RelP's early-site error by task (Phase 8) |
| **Cost** | + 2-8 steps × (forward + backward) for ALL units at once; IG over the activations costs × layers (O(Z·L)) | − exact 2^n passes per pair; sampled: hundreds of orderings, each ≈ a full patch scan; + bandit / truncation if only the top-k is wanted | MIB 2025 (cost classes); Ghorbani & Zou 2020; Vaidyanathan et al. 2026b (124-252× a patch scan); Dixit et al. 2025 (9 days, 256 experts); Chen et al. 2023 | 2-step IG ≈ 3 RelP passes; IG over the activations 10-27× more for the same quality; exact Shapley 64-512 patches per pair at n = 6-9 |
| **Variance / numerical noise** | + deterministic given the steps; − discretisation error (25-45 % in vision at standard counts; trapezoid helps); magnitudes need many steps, rankings few | − sampling variance (antithetic / stratified / MSR reduce it); − exact values inherit the bf16 noise of 2^n patched passes; Banzhaf maximises the safety margin against noise | Sotoudeh & Thakur 2019; Hanna et al. 2024 App. C; Chen et al. 2023; Wang & Jia 2023 Thm 4.6 | 2 steps rank like 8 (Phase 9: r 0.96-0.99 between 8 / 16 / 32); Banzhaf vs Shapley r 0.97-0.99 (noise-robust semivalue agrees); exact single patches have a bf16 floor ~0.2 logits (Qwen3) |
| **Credit vs selection** | an additive score: ranks coalition members if the path passes through the coalition's steep region; cannot make K < m units of an AND sufficient | the credit reference by axioms; for selection only a proxy (secret-holder failure; size-averaging; low task-specificity of Shapley head circuits); best K-set is a different object with no axiomatic solution | Fryer et al. 2021; Covert et al. 2021; Kwon & Zou 2022; Hase et al. 2021; Ghorbani & Zou 2020; Vaidyanathan et al. 2026b | top-3 value at 8x22B: optimum 0.82-0.95, Shapley 0.77-0.94, EAP-IG 0.70-0.90, conductance 0.64-0.77, greedy 0.57-0.79, singles 0.35-0.56, RelP 0.19-0.33; Qwen3 best 3-set only 0.13-0.18 |
| **Implementation invariance / choice of players** | + invariant to the network's implementation for input attributions; − for internal units the answer depends on the layer / basis chosen; consistent under splitting a unit whose parts enter additively (proportional) | + depends only on v; − not invariant to how players are defined: splitting an expert into neurons or merging units changes every share (duplicates split credit) | Sundararajan et al. 2017; Dhamdhere et al. 2019; Sundararajan & Najmi 2020 §4.1 (micro-features → IG); Kumar et al. 2020 (redundant features) | expert vs neuron vs expert-position games are different games (A2 / X4 should state the player set) |
| **What the number answers** | share of F(A) − F(B) flowing through the unit along one path; not a counterfactual about the unit alone | average marginal contribution over all coalitions (sizes weighted equally); not a counterfactual about the unit alone; not actionable | Kumar et al. 2020; Bilodeau et al. 2024 (complete + linear methods fail local-behaviour tests) | the three causal tests (rescue / keep / remove) are evaluated separately; neither score substitutes for them |
| **Applicability** | needs a.e. differentiable F and continuous units; not for trees / binary players | any set function (discrete units, discontinuous F) | Chen et al. 2023 §8; Sundararajan & Najmi §1 | experts are discrete players: Shapley is natural, IG works through their continuous states |

**Summary of the table.** IG's strengths are cost, determinism and a known relation to the Shapley value (equal on multilinear games
along the diagonal); its weaknesses are path / baseline choice, interpolated inputs, and blindness to jumps. Shapley's strengths are
axioms that hold for any game (discrete units, routing switches included) and a clean interpretation as credit; its weaknesses are cost
(2^n), sampling noise, dependence on the player set and on hybrid states, and the fact that credit is not selection. Banzhaf sits between:
same ranking as Shapley in our games, more robust to noise, cheaper to estimate, not efficient.

---

## 3. Recommendations for our setting (W2, A5, A6)

1. **Keep IG over the inputs (2 steps) as the selector, and state why in game terms.** It is a path method; along the diagonal it is the
   Shapley value of any multilinear site game (Owen 1972; Sun & Sundararajan 2011), and input interpolation moves all site units jointly,
   so it samples the steep middle of a threshold where single patches and endpoint gradients sample the flat corner (Ancona et al. Prop. 4
   and Dhamdhere et al. in `ig_methods.md`). Say explicitly that this is an approximation with two known failure conditions:
   non-multilinear dependence (proportional vs pivotal sharing) and non-diagonal unit paths.
2. **A5 (boundary of the IG = Shapley link): test the sign, not only the spread.** Theory predicts that a non-diagonal unit path credits
   the units that are pivotal along it: late switchers in complementary (AND-like) games, early switchers in redundant (OR-like) games
   (section 1.1, our derivation from the path-method form). Per pair, record each unit's switching point α_u (X5 per-step states) and
   regress (IG share − Shapley share) on α_u separately for pairs whose Harsanyi mass is complementary vs redundant (A2). The paper plan's
   Remark ("favours early switchers") must be corrected or conditioned. Second prediction: conductance departs from Shapley more than the
   standard form as switching points spread (it concentrates credit at the switching moment; section 1.1), which would explain 0.93 vs
   0.82 at 8x22B. Third: agreement needs mediation (v(N) close to F_A − F_B); report it per pair.
3. **A6 (IG over the activations):** by construction it moves one layer at a time with the others at the base run, i.e. a block-axis path
   from one corner of the unit cube (MIB: "this interpolation for each layer separately"; Hanna et al.'s library interpolates each layer in
   turn). From the B corner (our convention) a member of a cross-layer AND gets ≈ its single-patch share; from the A corner (Marks' and
   Arora's code) ≈ its leave-one-out share. Within a layer all units move together (diagonal inside the block), so it should track Shapley
   within layers and fail for coalitions spanning layers 0-2 (our derivation). This predicts the observed Qwen3 numbers (0.62 from B,
   0.67 from A vs EAP-IG 0.81) and can be checked on `x8_units.parquet` by splitting unit pairs by layer.
4. **Keep the exact Shapley value as the CREDIT reference where n ≤ ~10, and report Banzhaf beside it.** Describe it as Baseline Shapley
   with B as the baseline, interventional ("true to the model": Janzing et al.; Chen et al. 2020), with downstream routing recomputed so
   that routing-channel effects are inside the game (unlike any derivative method: Xu et al. Prop. 1). Banzhaf is the most noise-robust
   semivalue (Wang & Jia Thm 4.6) and ranks like Shapley in our games (r 0.97-0.99): its agreement is the natural noise ceiling for "does a
   method track Shapley".
5. **Do not use Shapley as the SELECTION reference.** For sets, compare with the best K-set of the same game (the "optimum" column), as the
   selection literature does (Covert et al. 2021; Fryer et al. 2021; Hase et al. 2021). State the AND-site limit: no score, Shapley
   included, makes K < m members of an m-unit AND sufficient (Qwen3 best 3-set 0.13-0.18).
6. **Report agreement with care in near-symmetric games.** When the members of a coalition have nearly equal Shapley values, the
   within-pair Pearson r is driven by small residual differences (our derivation); report the share of v(N) captured by the top-K units and
   a rank statistic (Kendall τ / top-1) next to r, and the Banzhaf agreement as a ceiling.
7. **Steps and quadrature.** Rankings converge at a few steps, magnitudes do not (Hanna et al.; Sotoudeh & Thakur: 25-45 % magnitude error
   at standard counts); keep the trapezoid rule (fewer samples than left / right sums), and report the completeness residual (Captum's
   "convergence delta") as a diagnostic, with the MoE caveat that switches leave a residual no step count removes (Nguyen; Xu et al.).
8. **Off-distribution caveat, stated once for both methods.** IG evaluates interpolated embeddings (Sturmfels et al.; Sanyal & Ren),
   Shapley evaluates hybrid unit states (Frye et al.; Kumar et al.; Makelov et al.); our endpoints are real sentences of a counterfactual
   pair (MIB's best ablation). We have no measurement of the harm; a cheap check would compare the logit-lens / norm statistics of the
   hybrid states and of the interpolated runs with those of natural runs.
9. **Positioning sentence (draft).** "Path attributions and Shapley values are two continuous extensions of the same cooperative-game
   solution; they coincide on multilinear games along the diagonal (Owen 1972; Sun & Sundararajan 2011). Early sites in MoE models give an
   exactly enumerable game of 6-9 experts, so we can measure where input-path IG departs from the Shapley value and whether that matters
   for selecting sufficient sets. To our knowledge no prior work compares gradient path attributions with an exact Shapley reference on
   transformer components."

---

## 4. Annotated entries

### 4.1 Cooperative game theory

- **Shapley, L. S. 1953.** A value for n-person games. In *Contributions to the Theory of Games II*, Princeton UP, 307-317. Efficiency,
  symmetry, dummy, additivity characterise the value. *Relevance:* the reference rule. **[unverified]**
- **Aumann, R. J.; Shapley, L. S. 1974.** *Values of Non-Atomic Games.* Princeton UP. The diagonal (Aumann-Shapley) value for continuous
  players; IG's cost-sharing rule. **[unverified]**
- **Owen, G. 1972.** Multilinear extensions of games. *Management Science* 18(5, part 2): 64-79. https://doi.org/10.1287/mnsc.18.5.64.
  Multilinear extension ṽ on [0,1]^n agreeing with v at the corners; the Shapley value equals the integral of ∂_u ṽ along the main diagonal
  (statement as given by citing papers: Hama, Mase & Owen 2022; Giménez & Puente via search). *Relevance:* Proposition 1 of the paper plan.
  **[abstract]**
- **Owen, G. 1975.** Multilinear extensions and the Banzhaf value. *Naval Research Logistics Quarterly* 22(4): 741-750. The Banzhaf value
  is the gradient of ṽ at the midpoint (½, ..., ½) of the cube. *Relevance:* Banzhaf = one-point "IG" at the centre of the cube, Shapley =
  diagonal average; explains why the two rank alike when dividends sit at one order. **[abstract]**
- **Banzhaf, J. F. 1965.** Weighted voting doesn't work: a mathematical analysis. *Rutgers Law Review* 19: 317-343. Voting power is not
  proportional to weight. *Relevance:* the proportional (IG) vs pivotal (Shapley) contrast in weighted threshold games. **[unverified]**
- **Lehrer, E. 1988.** An axiomatization of the Banzhaf value. *International Journal of Game Theory* 17(2): 89-99.
  https://doi.org/10.1007/BF01254541. Characterisation via 2-efficiency (Remark 3, per citing sources). **[abstract]**
- **Young, H. P. 1985.** Monotonic solutions of cooperative games. *International Journal of Game Theory* 14: 65-72. Shapley value unique
  under efficiency, symmetry and strong monotonicity. **[unverified]**
- **Hammer, P. L.; Holzman, R. 1992.** Approximations of pseudo-Boolean functions; applications to game theory. *ZOR - Methods and Models
  of Operations Research* 36: 3-21. Banzhaf = coefficients of the best least-squares linear approximation (as cited by Wang & Jia 2023).
  **[unverified]**
- **Friedman, E. J. 2004.** Paths and consistency in additive cost sharing. *International Journal of Game Theory* 32(4): 501-518.
  https://doi.org/10.1007/s001820400173. Direct proof that additive cost-sharing methods are sums of path methods; consistency of
  Aumann-Shapley, Shapley-Shubik and serial cost sharing via their paths. *Relevance:* places IG, Shapley and order-based (one unit at a
  time) attributions in one family; our input-IG on units is a (network-made) path method. **[abstract]**
- **Sun, Y.; Sundararajan, M. 2011.** Axiomatic attribution for multilinear functions. arXiv:1102.0989 (ACM EC 2011 per common citation,
  venue [unverified]). https://arxiv.org/abs/1102.0989. Aumann-Shapley-Shubik method unique under Dummy, Additivity, Conditional
  Nonnegativity, ASI and Anonymity for multilinear-plus-additive characteristic functions (Cors 3.4, 4.3); Thm 4.1: "the Aumann-Shapley
  method coincides with the Shapley-Shubik method for multilinear functions"; Thm 4.4: agreement implies multilinear + additively separable;
  "such a uniqueness result does not hold for characteristic functions outside this class". Applications to pay-per-click advertising,
  portfolio analysis. *Relevance:* the exact condition under which IG = Shapley. **[read in part]** (first ~85 % of the ar5iv HTML).
- **Nemhauser, G. L.; Wolsey, L. A.; Fisher, M. L. 1978.** An analysis of approximations for maximizing submodular set functions - I.
  *Mathematical Programming* 14: 265-294. Greedy (1 − 1/e) guarantee for monotone submodular maximisation. *Relevance:* why forward
  greedy fails at complementary (supermodular) sites. **[unverified]**

### 4.2 IG and path methods

- **Sundararajan, M.; Taly, A.; Yan, Q. 2017.** Axiomatic attribution for deep networks. ICML 2017. arXiv:1703.01365. IG, completeness,
  path methods, Aumann-Shapley, 20-300 steps. See `ig_methods.md` (**[read in full]** there).
- **Sundararajan, M.; Najmi, A. 2020.** The many Shapley values for model explanation. ICML 2020 (PMLR 119). arXiv:1908.08474.
  https://proceedings.mlr.press/v119/sundararajan20b.html. CES / BShap / RBShap / IG; axioms Dummy, Efficiency, Linearity, Symmetry, ASI,
  Demand Monotonicity, Proportionality (§2.6, quoted in 1.1); Cor. 4.3 (BShap unique with Linearity, Dummy, ASI, Demand Monotonicity,
  Symmetry), Cor. 4.4 (IG unique with Linearity, Dummy, ASI, Proportionality, Symmetry), Thm 4.2 (Shapley-Shubik uniqueness in cost
  sharing, from Friedman & Moulin); Lemma 4.6 / 4.8 (BShap as a limit of CES; RBShap = CES for independent features); Example 3.3 and
  the diabetes experiment ("CES assigns non-zero attributions" to 7 of 10 dummy features); Remark 4.5: min(x) with x = (5, 1): "IG attributes
  the entire change ... to the arg min", BShap 2.5 / −1.5, "It is not immediately clear which interpretation is obviously superior"; cube of
  a sum: IG 180 / 36, BShap 170 / 46, "The IG results appear a bit more principled"; §4.1 micro-feature limit (quoted in 1.1); "BShap is
  likely to construct more unrealistic inputs" than IG's scaled inputs (§4.2); IG "is therefore not applicable to models like tree
  ensembles". Appendix B: a claim in SHAP that symmetry is redundant "is incorrect". *Relevance:* the axiomatic split between IG and our
  unit-game Shapley (= BShap). **[read in full]** (ar5iv; targeted queries; upgrades the [abstract] mark in `ig_methods.md`).
- **Lundstrom, D.; Huang, T.; Razaviyayn, M. 2022.** A rigorous study of integrated gradients method and extensions to internal neuron
  attributions. ICML 2022. arXiv:2202.11912. Sundararajan et al.'s Prop. 2 false outside Friedman's class; Friedman's Thm 1 restated
  (complete + linear + sensitivity(b) iff an ensemble of monotone path methods, on non-decreasing C¹ functions with non-negative
  attributions); counterexamples: F = x₁x₂ with a non-monotone path gives (1, −1); F = x₁x₂² gives (−2/3, 5/3); Thms 2-3 restore the
  characterisation with non-decreasing positivity on C¹ / analytic-plus-max classes (null-set condition on the path); Thm 4 Lipschitz bound
  M + (|a_i − b_i|/2)·L when ∇F is L-Lipschitz, failure with ReLU / max; §6 internal neurons: conductance as a path method, the path "may not
  be monotone"; distributional IG. *Relevance:* conductance of experts is a (possibly non-monotone) path method; uniqueness claims to avoid.
  **[read in part]** (first ~74 % of the ar5iv HTML).
- **Lerma, M.; Lucas, M. 2021.** Symmetry-preserving paths in integrated gradients. arXiv:2103.13533. Thm 1 (a strictly monotone smooth
  path preserves symmetry of x_i, x_j iff γ_i = γ_j); Cor. 1 (straight line symmetric); Counterexample 1 (a curved path that preserves
  symmetry vacuously when endpoints are not symmetric); Example 1 (F = x₁x₂, a curved path breaks symmetry); conclusion: "IG with straight
  line paths is not the unique path method that is symmetry-preserving", with no reason to replace it "without justification".
  **[read in full]** (ar5iv).
- **Lundstrom, D.; Razaviyayn, M. 2023.** A unifying framework to the analysis of interaction methods using synergy functions (arXiv title
  "Distributing synergy functions"). ICML 2023. arXiv:2305.03100. Shapley distributes each synergy equally among its features; "IG distributes
  the function change of F(y)=y^m to x_i in proportion to m_i"; x₁¹⁰⁰x₂ example (IG "much more equitable than the Shapley value"); the
  Shapley value "only considers F evaluated at the points" with each feature at input or baseline. Does not state the multilinear
  coincidence (that is Sun & Sundararajan 2011). **[read in part]** (first ~68 %).
- **Deng, H.; Zou, N.; Du, M.; Chen, W.; Feng, G.; Yang, Z.; Li, Z.; Zhang, Q. 2024.** Understanding and unifying fourteen attribution
  methods with Taylor interactions. arXiv:2303.01506 (IEEE TPAMI 2024 per later citations; venue [unverified]). Fourteen methods as weighted
  sums of Taylor independent and interaction effects; Thm 9 (Shapley): each interaction effect "uniformly allocated to all the s=|S|
  variables involved"; Thm 7 (IG): weight "proportional to the degree κ_i of the variable i"; Table 5: Shapley, IG, expected gradients,
  DeepLIFT Rescale / RevealCancel, DeepSHAP satisfy their three fairness principles. *Relevance:* generalises the multilinear coincidence
  (equal when every variable of each interaction term has degree 1). **[read in part]** (first ~59 %).
- **Hama, N.; Mase, M.; Owen, A. B. 2022.** Model free variable importance for high dimensional data. arXiv:2211.08414. IG version of cohort
  Shapley (IGCS); §3.2: "Sun and Sundararajan (2011) note that this match happens for functions f:[0,1]^d→ℝ that are multilinear"; Thm 1:
  for f(z) = Π_{j∈u} h(z_j), IG on [0,1]^d matches the Shapley values with ν(u) = f(1_u:0_{−u}); Cor. 1 sums of such products; Remark 2:
  these interaction functions are "still quite special"; their ratio value function is only "very nearly multilinear over most, though not
  all, of [0,1]^d". *Relevance:* the coincidence and its fragility outside multilinear functions. **[read in part]** (first ~90 %).
- **Kapishnikov, A.; Venugopalan, S.; Avci, B.; Wedin, B.; Terry, M.; Bolukbasi, T. 2021.** Guided integrated gradients: an adaptive path
  method for removing noise. CVPR 2021, 5050-5058. arXiv:2106.09788. Noise source: "regions of correlated, high-magnitude gradients on
  irrelevant pixels found along the straight line integration path"; adaptive path moves the smallest-gradient features first; keeps
  completeness, sensitivity, implementation invariance, symmetry (App. A); "each path from the baseline to the input constitutes a different
  attribution method". **[read in part]**
- **Xu, S.; Venugopalan, S.; Sundararajan, M. 2020.** Attribution in scale and space (Blur IG). CVPR 2020. arXiv:2004.03383. Removes the
  baseline ("the choice of baseline has a significant effect on the explanations") with a scale-space path. **[abstract]**
- **Miglani, V.; Kokhlikyan, N.; Alsallakh, B.; Martin, M.; Reblitz-Richardson, O. 2020.** Investigating saturation effects in integrated
  gradients. arXiv:2010.12697 (ICML 2020 WHI workshop per common citation, [unverified]). Gradients in saturated parts of the path dominate;
  Split IG integrates only the unsaturated part. **[abstract]** (search summary).
- **Sanyal, S.; Ren, X. 2021.** Discretized integrated gradients for explaining language models. EMNLP 2021. arXiv:2108.13654. Straight-line
  points "are not necessarily representative of the discrete word embedding distribution"; anchor-word monotone paths; WAE 0.344 (IG) vs
  0.229 / 0.227 (DIG) on DistilBERT-SST2; weak correlation (0.32) of log-odds with WAE; m = 30; DIG's integration error grows with m.
  *Relevance:* off-manifold interior points of input IG in LMs. **[read in part]**
- **Enguehard, J. 2023.** Sequential integrated gradients: a simple but effective method for explaining language models. Findings of ACL
  2023, 7555-7565. arXiv:2305.15853. Moves one word at a time with the others fixed (a one-axis path; gives up the joint movement that makes
  input IG Shapley-like, our reading); mask-token baseline. **[abstract]**
- **Sturmfels, P.; Lundberg, S.; Lee, S.-I. 2020.** Visualizing the impact of feature attribution baselines. *Distill* 5(1).
  https://distill.pub/2020/attribution-baselines/. Quoted in 1.2 (missingness, six baselines, interpolated images off-distribution, no best
  baseline). **[read in full]**
- **Erion, G.; Janizek, J. D.; Sturmfels, P.; Lundberg, S. M.; Lee, S.-I. 2021.** Improving performance of deep learning models with
  axiomatic attribution priors and expected gradients. *Nature Machine Intelligence* 3: 620-631 (venue per common citation; the arXiv page
  does not list it). arXiv:1906.10670. Expected gradients = IG averaged over references from the data and α ~ U(0,1), one gradient per
  sample; "also a diagonal path method, it satisfies the same axioms as integrated gradients". **[read in part]** (first ~88 %).
- **Sotoudeh, M.; Thakur, A. V. 2019.** Computing linear restrictions of neural networks. NeurIPS 2019 (per common citation; page shows
  arXiv only). arXiv:1908.06214. ExactLine: "the first method for exactly computing integrated gradients"; "the approximate IG has an error
  of 25−45%" (CIFAR10, Table 1); trapezoid needs "significantly less" samples than left / right sums, "a per-image reduction ... of 20−40%".
  **[read in part]**
- **Captum documentation, IntegratedGradients.** https://captum.ai/api/integrated_gradients.html. Defaults n_steps = 50, method =
  gausslegendre; riemann_right / left / middle / trapezoid available; return_convergence_delta. **[read in full]**
- **SHAP documentation, GradientExplainer.** https://shap.readthedocs.io/en/latest/generated/shap.GradientExplainer.html. "Expected
  gradients an extension of the integrated gradients method"; IG "require[s] a single reference value"; attributions sum to output minus
  expected output. **[read in full]**
- **Singhi, S.; Kumari, A. 2024.** Strengthening interpretability: an investigative study of integrated gradient methods. arXiv:2409.09043.
  Reproducibility study; step count matters. **[abstract]**

### 4.3 Shapley values for explanations: value functions, estimators, problems, semivalues

- **Lundberg, S. M.; Lee, S.-I. 2017.** A unified approach to interpreting model predictions. NeurIPS 2017. arXiv:1705.07874. Thm 1
  (unique additive explanation with local accuracy, missingness, consistency); Thm 2 (Shapley kernel π(z′) = (M − 1)/[C(M, |z′|)·|z′|·(M −
  |z′|)]); Eqs. 11-12 (feature independence, model linearity); Deep SHAP from DeepLIFT; Kernel SHAP more sample-efficient than Shapley
  sampling; exact regression O(2^M + M³). **[read in part]**
- **Castro, J.; Gómez, D.; Tejada, J. 2009.** Polynomial calculation of the Shapley value based on sampling. *Computers & Operations
  Research* 36(5): 1726-1730. https://doi.org/10.1016/j.cor.2008.04.004. Permutation sampling for the Shapley value or any semivalue.
  **[abstract]**
- **Covert, I.; Lee, S.-I. 2021.** Improving KernelSHAP: practical Shapley value estimation via linear regression. AISTATS 2021.
  arXiv:2012.01536. Unbiased KernelSHAP, convergence detection, uncertainty estimates, paired-sampling variance reduction. **[abstract]**
- **Mitchell, R.; Cooper, J.; Frank, E.; Holmes, G. 2022.** Sampling permutations for Shapley value estimation. arXiv:2104.12199 (JMLR 23,
  2022, per common citation; venue [unverified]). Kernel herding / Bayesian quadrature over permutations; smaller RMSE at equal
  evaluations. **[abstract]**
- **Okhrati, R.; Lipani, A. 2021.** A multilinear sampling algorithm to estimate Shapley values. ICPR 2020 (per common citation; venue
  [unverified]). arXiv:2010.12082. Uses Owen's representation S_j = ∫₀¹ e_j(q) dq (Eqs. 2-3); Bernoulli(q) coalitions on a q-grid; Prop.
  IV.1 convergence; variance reduction vs permutation sampling. *Relevance:* a sampler that is literally "IG on the multilinear extension".
  **[read in part]**
- **Kolpaczki, P.; Bengs, V.; Muschalik, M.; Hüllermeier, E. 2024.** Approximating the Shapley value without marginal contributions. AAAI
  2024, 38(12): 13246-13255. arXiv:2302.00736. SVARM / Stratified SVARM; variance O(log n / (T − n)). **[abstract]**
- **Chen, H.; Covert, I. C.; Lundberg, S. M.; Lee, S.-I. 2023.** Algorithms to estimate Shapley value feature attributions. *Nature
  Machine Intelligence* 5: 590-601. arXiv:2207.07605. Two axes (removal: baseline / marginal / conditional; estimation: model-agnostic vs
  specific); baseline "heavily influences the feature attributions"; marginal = off-manifold but functional; conditional = on-manifold but
  credits unused correlated features; ApproShapley and KernelSHAP the only sampling estimators guaranteed efficient; antithetic sampling
  "near-best convergence in practice"; DeepLIFT "biased estimates of baseline Shapley values"; IG tied to Aumann-Shapley, needs gradients,
  "cannot be used for ... tree models"; only LinearSHAP and interventional TreeSHAP unbiased; recommends marginal or conditional over fixed
  baselines. **[read in full]** (both halves of the ar5iv HTML queried).
- **Frye, C.; de Mijolla, D.; Begley, T.; Cowton, L.; Stanley, M.; Feige, I. 2021.** Shapley explainability on the data manifold. ICLR
  2021 (per common citation; page shows arXiv). arXiv:2006.01272. Off-manifold Shapley "evaluate[s] the model outside its domain of
  validity"; manipulation (98.5 % agreement, zero off-manifold value for sex); on-manifold value function by VAE or supervised surrogate.
  **[read in part]**
- **Janzing, D.; Minorics, L.; Blöbaum, P. 2020.** Feature relevance quantification in explainable AI: a causal problem. AISTATS 2020.
  arXiv:1910.13413. "unconditional rather than conditional expectations provide the right notion of dropping features"; f = x₁ example
  (conditional Shapley of x₂ = x₁/2 − 1/4); Lemma 1 "ϕi≠0 does not imply that f depends on xi"; SHAP's independence approximation is "the
  right one in the first place". *Relevance:* patching = interventional value function. **[read in part]**
- **Chen, H.; Janizek, J. D.; Lundberg, S.; Lee, S.-I. 2020.** True to the model or true to the data? arXiv:2006.16234 (ICML 2020 WHI
  workshop per common citation, [unverified]). Interventional vs observational; "Being true to the model is the best choice for most
  applications of explainable AI"; observational spreads importance among correlated features. **[read in part]**
- **Kumar, I. E.; Venkatasubramanian, S.; Scheidegger, C.; Friedler, S. 2020.** Problems with Shapley-value-based explanations as feature
  importance measures. ICML 2020. arXiv:2002.11097. Mathematical problems (value-function choice, OOD evaluation, redundant features,
  additivity) and human-centric problems (contrastive, actionable); product example; use only "in narrowly constrained settings where they
  admit a clear interpretation". **[read in part]**
- **Kumar, I. E.; Scheidegger, C.; Venkatasubramanian, S.; Friedler, S. 2021.** Shapley residuals: quantifying the limits of the Shapley value
  for explanations. NeurIPS 2021, 26598-26608. Residual vectors capture what Shapley values lose; "a warning to practitioners".
  **[abstract]**
- **Fryer, D.; Strümke, I.; Nguyen, H. 2021.** Shapley values for feature selection: the good, the bad, and the axioms. arXiv:2102.10936
  (IEEE Access 9, 2021, per common citation; venue [unverified]). Axioms may "imply the opposite" of selection needs; taxicab (null-player)
  and secret-holder examples; average over sub-models vs optimal sub-models; small teams weighted more; SAGE better than mean |SHAP| in most
  experiments. **[read in part]**
- **Covert, I.; Lundberg, S.; Lee, S.-I. 2021.** Explaining by removing: a unified framework for model explanation. JMLR 22(209): 1-90.
  arXiv:2011.14878. Three dimensions; attribution vs selection summaries; Shapley "the most complete explanation"; Banzhaf "cannot be viewed
  as a division of the grand coalition's value"; leave-one-out near zero for correlated groups; 2^d subsets; Banzhaf = optimal coefficients
  of an unweighted regression (App. B.3); selection explanations lack efficiency / additivity analogues and a unique axiomatic solution
  (App. C.2). Gradient methods are outside the removal framework ("infinitesimal perturbations"). **[read in part]** (body to ~35 % and
  appendices 63-98 %).
- **Huang, X.; Marques-Silva, J. 2023.** The inadequacy of Shapley values for explainability. arXiv:2302.08160. Shapley values can rank
  provably irrelevant features above relevant ones. **[abstract]**
- **Bilodeau, B.; Jaques, N.; Koh, P. W.; Kim, B. 2024.** Impossibility theorems for feature attribution. PNAS 121(2): e2304406120.
  arXiv:2212.11870. Defs 3.1-3.2 (complete, linear); IG and SHAP complete and linear (Props A.3, A.6); Thm 3.3 (specificity ≤ 1 −
  sensitivity for any hypothesis test built on such attributions), Thm 3.4 (any attribution compatible with the local behaviour), Cor. 3.9
  (recourse, spurious features), Prop. 3.10 (sign wrong ≥ ¼ of the time on a simple polynomial class); Thm 5.1 brute-force evaluations
  succeed; needs rich model classes (Assumption 2); linear models exact. **[read in part]** (first ~66 %).
- **Wang, J. T.; Jia, R. 2023.** Data Banzhaf: a robust data valuation framework for machine learning. AISTATS 2023. arXiv:2205.15466.
  Banzhaf as a semivalue (Def. 4.5); safety margin (Def. 4.2); Thm 4.6 Banzhaf "achieves the largest safety margin among all semivalues";
  Thm 4.4 Shapley slightly more stable than LOO; MSR estimator O(1/ε² log(n/δ)) vs O(n/ε² log(n/δ)) (Thms 4.8-4.9), not available for
  Shapley; Shapley rankings across SGD runs Spearman ≈ 0.038; efficiency "considered not essential in ML" for ranking. **[read in part]**
  (first ~55 %).
- **Kwon, Y.; Zou, J. 2022.** WeightedSHAP: analyzing and improving Shapley based feature attributions. NeurIPS 2022. arXiv:2209.13429.
  Shapley's equal weights "mathematically suboptimal by assigning larger attributions for less influential features"; learned semivalue
  weights maximise prediction recovery with top features; "always lower prediction recovery errors than the MCI and the Shapley value";
  efficiency "not crucial in the attribution". **[read in part]** (first ~84 %).
- **Hase, P.; Xie, H.; Bansal, M. 2021.** The out-of-distribution problem in explainability and search methods for feature importance
  explanations. NeurIPS 2021. arXiv:2106.00786. Removal counterfactuals OOD, "socially misaligned"; counterfactual training; Parallel Local
  Search best (up to +12.9 sufficiency / +20.8 comprehensiveness over LIME), budget ~1,000 passes; IG 11 h vs PLS 5 h for 500 points; Kernel
  SHAP not evaluated. *Relevance:* search beats salience for selection. **[read in part]** (first ~81 %).
- **Slack, D.; Hilgard, S.; Jia, E.; Singh, S.; Lakkaraju, H. 2020.** Fooling LIME and SHAP: adversarial attacks on post hoc explanation
  methods. arXiv:1911.02508 (AIES 2020 per common citation; venue [unverified]). Scaffolded biased classifiers whose LIME / SHAP
  explanations look innocuous. **[abstract]**
- **Ancona, M.; Öztireli, C.; Gross, M. 2019.** Explaining deep neural networks with a polynomial time algorithm for Shapley values
  approximation (DASP). ICML 2019, PMLR 97: 272-281. arXiv:1903.10992. Uncertainty-propagation approximation of Shapley values; claims
  better approximations than other attribution methods. **[abstract]**

### 4.4 Shapley values of network components; mechanistic interpretability; MoE

- **Keinan, A.; Sandbank, B.; Hilgetag, C. C.; Meilijson, I.; Ruppin, E. 2004.** Fair attribution of functional contribution in artificial
  and biological networks. *Neural Computation* 16(9): 1887-1915. https://doi.org/10.1162/0899766041336387. Multi-perturbation Shapley
  value analysis (MSA) from multiple-lesion data. *Relevance:* the oldest Shapley-over-units reference. **[abstract]**
- **Fakhar, K.; Hilgetag, C. C. 2022.** Systematic perturbation of an artificial neural network: a step towards quantifying causal
  contributions in the brain. *PLOS Computational Biology* 18(6): e1010250 (per PMC listing; [unverified] details). Lesioning one element
  at a time is misleading; argues for exhaustive perturbation regimes. **[abstract]** (search summary).
- **Dixit, S.; Fakhar, K.; Hadaeghi, F.; Mineault, P.; Kording, K.; Hilgetag, C. C. 2025.** Who does what in deep learning?
  Multidimensional game-theoretic attribution of function of neural units. arXiv:2506.19732. MSA with 1,000 sampled orderings over the 256
  experts of a 4-bit Mixtral-8x7B-Instruct, perturbation = "excluding the contribution of the targeted expert" (routing handling not
  stated); layer-0 expert 3 lowers mean accuracy 16 % from 87.8 %; early-layer experts general, late-layer domain-specific; "just under nine
  days" on one A100; LRP, IG and SHAP said to "struggle with interactions" (no comparison run). *Relevance:* Shapley over Mixtral experts
  exists; quantised Instruct model and task accuracy as value function, so not comparable to our bf16 base, logit-difference games.
  **[read in part]**
- **Ghorbani, A.; Zou, J. 2020.** Neuron Shapley: discovering the responsible neurons. NeurIPS 2020. arXiv:2002.09815. Value = performance
  with a filter set kept (others fixed to their mean output); truncated MC + bandit that targets the top-k ("more interested in accurately
  identifying the important contributing neurons"); vs conductance: top-30 removal to random vs ~2× as many for conductance; class-specific
  top-10 / 20: 20 % / 8 % vs 64 % / 40 %; ~4.5×10⁷ forward passes, ~21 h vs ~19 h for conductance. **[read in part]**
- **Held, W.; Yang, D. 2023.** Shapley head pruning: identifying and removing interference in multilingual transformers. EACL 2023.
  arXiv:2210.05709. Shapley values of attention heads ("a credit allocation metric") to find interfering heads; up to 24.7 % gains.
  **[abstract]**
- **Vaidyanathan, S.; Urbaniak, R.; Bunnapradist, E.; Naim, M.; Waxman, D. 2026.** Slaying the Hydra: interaction-aware circuit discovery
  in language models. arXiv:2610.04017 (v2, 4 Dec 2026, "adds comparisons with sampled Shapley values"). WISE estimands, JuntaLearner;
  App. G: antithetic permutation-sampled Shapley values of heads, v(S) = NIE of patching S, 256 orderings (GPT-2, 144 heads) / 128 (Qwen3,
  448 heads), "One ordering costs about as much as one exact per-head NIE pass", 124-252× per-head NIE; Table 8 (kill / faithfulness /
  net, Qwen3 means): sampled Shapley 0.78 / 0.57 / 0.19, task-optimised JuntaLearner 0.77 / 0.54 / 0.49, per-head NIE 0.74 / 0.52 / 0.34;
  "Its circuits also remove the control tasks"; "Nine of their top ten heads stop changing after 8 to 32 orderings"; without witnesses the
  contrast "ranks components by their Shapley values in expectation" (App. A). Table 1 includes EAP-IG (signed kill 0.53, net 0.29).
  *Relevance:* the only IG-family vs Shapley comparison on transformer components; Shapley top-K = high faithfulness, low specificity.
  **[read in full]** (both halves of the HTML).
- **Vaidyanathan, S.; Arbour, D.; Mueller, A.; Niekum, S.; Jensen, D. 2026.** The curse of multiple mediators: hidden interaction effects in
  activation patching. arXiv:2606.27510 (v2). INT in every patch estimate, "INT scales with the distance between clean and patched component
  activations" (Prop. 3.2), zero for affine downstream maps; exact patching chosen over attribution patching / IG; control of INT "will
  require full combinatorial or recursive search over mediators"; symmetric token swap collapsed INT in their study (§5.4). **[read in
  part]** (first ~78 %; upgrades the [abstract] mark in `ig_methods.md`).
- **Makelov, A.; Lange, G.; Nanda, N. 2023.** Is this the subspace you are looking for? An interpretability illusion for subspace
  activation patching. arXiv:2311.17030 (NeurIPS 2023 ATTRIB workshop; later ICLR 2024 per common citation, [unverified]). Patches can work
  by "activating a dormant parallel pathway". *Relevance:* hybrid patched states may be off-distribution. **[abstract]**
- **Huang, W.; Zhang, Y.; Zheng, X.; Chao, F.; Ji, R.; Cao, L. 2025.** Discovering important experts for mixture-of-experts models pruning
  through a theoretical perspective (Shapley-MoE). NeurIPS 2025. Monte Carlo Shapley values of experts with "Early Truncation" and
  "Router-Guided Importance Sampling"; Qwen2-57B-A14B −25 % experts, +0.92 perplexity. **[abstract]**
- **Zhang, Y. 2026.** SHAPE: coalition-aware expert pruning for sparse mixture-of-experts LLMs. arXiv:2606.09886. Shapley-style values over
  observed top-k coalitions from routing traces; argues prior criteria "score experts independently"; Qwen3-30B-A3B, GPT-OSS-20B,
  DeepSeek-V2-Lite. **[abstract]**
- Circuit-discovery methods (EAP-IG, MIB, Marks et al., AtP / AtP*, RelP) and MoE switching papers (Nguyen 2026 arXiv:2605.23080; Xu et
  al. 2026 arXiv:2611.26075): see `docs/lit/ig_methods.md` sections 1.3-1.5 and 2.3-2.5 (statuses there).

---

## 5. Gaps (what could not be found or checked)

- **No exact-Shapley vs IG comparison on transformer components** was found; the closest are Slaying the Hydra v2 (sampled Shapley vs
  EAP-IG, judged by circuit metrics) and Neuron Shapley (CNN filters vs conductance). No Banzhaf values of LLM components were found.
- **Classical sources not opened:** Shapley 1953, Aumann & Shapley 1974, Owen 1972 / 1975 (abstracts and citing statements only), Banzhaf
  1965, Young 1985, Hammer & Holzman 1992, Friedman 2004 (abstract only; full text behind Springer), Nemhauser et al. 1978.
- **The path-bias sign** (late switchers credited in AND games, early in OR games) is our derivation from the path-method form; no source
  states it for network-made unit paths. Likewise the block-axis reading of IG over the activations, the proportional-vs-pivotal example,
  and the Harsanyi-form Banzhaf / Shapley comparison are ours (standard algebra).
- **Venues** marked "per common citation" were not confirmed on the source page (Sun & Sundararajan EC 2011, Mitchell et al. JMLR, Fryer et
  al. IEEE Access, Okhrati & Lipani ICPR, Frye et al. ICLR, Erion et al. Nat. Mach. Intell., Sotoudeh & Thakur NeurIPS, Deng et al. TPAMI,
  Slack et al. AIES, Makelov et al. ICLR).
- **Partially read long papers:** Covert et al. 2021 (≈ 60 % of 285k characters), Lundstrom et al. 2022, Bilodeau et al. 2024, Wang & Jia
  2023 (the MSR proofs), Dixit et al. 2025 (only the Mixtral section queried).
- **Off-distribution harm in our setting is unmeasured** for both methods (interpolated embeddings vs hybrid unit states).

---

## 6. BibTeX

Keys already in `docs/lit/references.bib` are not repeated (sundararajan2017axiomatic, sundararajan2020many, lundstrom2022rigorous,
lundstrom2023unifying, bilodeau2024impossibility, ghorbani2020neuron, held2023shapley, aumann1974values, janizek2021explaining,
vaidyanathan2026curse, vaidyanathan2026slaying, hanna2024faith, mueller2025mib, marks2025sparse, nguyen2026attribution, xu2026understanding,
dhamdhere2019important, ancona2018towards). New entries:

```bibtex
@incollection{shapley1953value,
  title     = {A Value for n-Person Games},
  author    = {Shapley, Lloyd S.},
  booktitle = {Contributions to the Theory of Games II},
  publisher = {Princeton University Press}, pages = {307--317}, year = {1953},
  note      = {Not opened in this review}
}

@article{owen1972multilinear,
  title   = {Multilinear Extensions of Games},
  author  = {Owen, Guillermo},
  journal = {Management Science}, volume = {18}, number = {5-part-2}, pages = {64--79}, year = {1972},
  doi     = {10.1287/mnsc.18.5.64}, note = {Abstract and citing statements only}
}

@article{owen1975banzhaf,
  title   = {Multilinear Extensions and the {B}anzhaf Value},
  author  = {Owen, Guillermo},
  journal = {Naval Research Logistics Quarterly}, volume = {22}, number = {4}, pages = {741--750}, year = {1975},
  note    = {Abstract only}
}

@article{banzhaf1965weighted,
  title   = {Weighted Voting Doesn't Work: A Mathematical Analysis},
  author  = {Banzhaf, John F.},
  journal = {Rutgers Law Review}, volume = {19}, pages = {317--343}, year = {1965},
  note    = {Not opened in this review}
}

@article{lehrer1988axiomatization,
  title   = {An Axiomatization of the {B}anzhaf Value},
  author  = {Lehrer, Ehud},
  journal = {International Journal of Game Theory}, volume = {17}, number = {2}, pages = {89--99}, year = {1988},
  doi     = {10.1007/BF01254541}
}

@article{young1985monotonic,
  title   = {Monotonic Solutions of Cooperative Games},
  author  = {Young, H. Peyton},
  journal = {International Journal of Game Theory}, volume = {14}, pages = {65--72}, year = {1985},
  note    = {Not opened in this review}
}

@article{hammer1992approximations,
  title   = {Approximations of Pseudo-{B}oolean Functions; Applications to Game Theory},
  author  = {Hammer, Peter L. and Holzman, Ron},
  journal = {ZOR -- Methods and Models of Operations Research}, volume = {36}, pages = {3--21}, year = {1992},
  note    = {Not opened in this review; cited via Wang and Jia 2023}
}

@article{friedman2004paths,
  title   = {Paths and Consistency in Additive Cost Sharing},
  author  = {Friedman, Eric J.},
  journal = {International Journal of Game Theory}, volume = {32}, number = {4}, pages = {501--518}, year = {2004},
  doi     = {10.1007/s001820400173}
}

@misc{sun2011axiomatic,
  title         = {Axiomatic Attribution for Multilinear Functions},
  author        = {Sun, Yi and Sundararajan, Mukund},
  year          = {2011},
  eprint        = {1102.0989},
  archivePrefix = {arXiv},
  note          = {ACM EC 2011 per common citation (venue not confirmed here)}
}

@article{nemhauser1978analysis,
  title   = {An Analysis of Approximations for Maximizing Submodular Set Functions -- {I}},
  author  = {Nemhauser, George L. and Wolsey, Laurence A. and Fisher, Marshall L.},
  journal = {Mathematical Programming}, volume = {14}, pages = {265--294}, year = {1978},
  note    = {Not opened in this review}
}

@misc{lerma2021symmetry,
  title         = {Symmetry-Preserving Paths in Integrated Gradients},
  author        = {Lerma, Miguel and Lucas, Mirtha},
  year          = {2021},
  eprint        = {2103.13533},
  archivePrefix = {arXiv}
}

@article{deng2024unifying,
  title   = {Understanding and Unifying Fourteen Attribution Methods with {T}aylor Interactions},
  author  = {Deng, Huiqi and Zou, Na and Du, Mengnan and Chen, Weifu and Feng, Guocan and Yang, Ziwei and Li, Zheyang and Zhang, Quanshi},
  journal = {arXiv preprint arXiv:2303.01506}, year = {2023},
  note    = {IEEE TPAMI 2024 per common citation (venue not confirmed here)}
}

@misc{hama2022model,
  title         = {Model Free Variable Importance for High Dimensional Data},
  author        = {Hama, Naofumi and Mase, Masayoshi and Owen, Art B.},
  year          = {2022},
  eprint        = {2211.08414},
  archivePrefix = {arXiv}
}

@inproceedings{kapishnikov2021guided,
  title     = {Guided Integrated Gradients: An Adaptive Path Method for Removing Noise},
  author    = {Kapishnikov, Andrei and Venugopalan, Subhashini and Avci, Besim and Wedin, Ben and Terry, Michael and Bolukbasi, Tolga},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, pages = {5050--5058}, year = {2021},
  eprint    = {2106.09788}, archivePrefix = {arXiv}
}

@inproceedings{xu2020attribution,
  title     = {Attribution in Scale and Space},
  author    = {Xu, Shawn and Venugopalan, Subhashini and Sundararajan, Mukund},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, year = {2020},
  eprint    = {2004.03383}, archivePrefix = {arXiv}
}

@misc{miglani2020investigating,
  title         = {Investigating Saturation Effects in Integrated Gradients},
  author        = {Miglani, Vivek and Kokhlikyan, Narine and Alsallakh, Bilal and Martin, Miguel and Reblitz-Richardson, Orion},
  year          = {2020},
  eprint        = {2010.12697},
  archivePrefix = {arXiv}
}

@inproceedings{sanyal2021discretized,
  title     = {Discretized Integrated Gradients for Explaining Language Models},
  author    = {Sanyal, Soumya and Ren, Xiang},
  booktitle = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (EMNLP)}, year = {2021},
  eprint    = {2108.13654}, archivePrefix = {arXiv}
}

@inproceedings{enguehard2023sequential,
  title     = {Sequential Integrated Gradients: a simple but effective method for explaining language models},
  author    = {Enguehard, Joseph},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2023}, pages = {7555--7565}, year = {2023},
  eprint    = {2305.15853}, archivePrefix = {arXiv}
}

@article{sturmfels2020visualizing,
  title   = {Visualizing the Impact of Feature Attribution Baselines},
  author  = {Sturmfels, Pascal and Lundberg, Scott and Lee, Su-In},
  journal = {Distill}, year = {2020}, doi = {10.23915/distill.00022},
  url     = {https://distill.pub/2020/attribution-baselines/}
}

@article{erion2021improving,
  title   = {Improving Performance of Deep Learning Models with Axiomatic Attribution Priors and Expected Gradients},
  author  = {Erion, Gabriel and Janizek, Joseph D. and Sturmfels, Pascal and Lundberg, Scott M. and Lee, Su-In},
  journal = {Nature Machine Intelligence}, volume = {3}, pages = {620--631}, year = {2021},
  eprint  = {1906.10670}, archivePrefix = {arXiv}, note = {Venue per common citation}
}

@inproceedings{sotoudeh2019computing,
  title     = {Computing Linear Restrictions of Neural Networks},
  author    = {Sotoudeh, Matthew and Thakur, Aditya V.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, year = {2019},
  eprint    = {1908.06214}, archivePrefix = {arXiv}, note = {Venue per common citation}
}

@misc{captum_ig,
  title        = {Captum: {IntegratedGradients} {API} documentation},
  author       = {{Captum contributors}},
  howpublished = {\url{https://captum.ai/api/integrated_gradients.html}},
  note         = {Defaults n\_steps = 50, method = gausslegendre; accessed 2026-12-13}
}

@inproceedings{lundberg2017unified,
  title     = {A Unified Approach to Interpreting Model Predictions},
  author    = {Lundberg, Scott M. and Lee, Su-In},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, year = {2017},
  eprint    = {1705.07874}, archivePrefix = {arXiv}
}

@article{castro2009polynomial,
  title   = {Polynomial Calculation of the {S}hapley Value Based on Sampling},
  author  = {Castro, Javier and G{\'o}mez, Daniel and Tejada, Juan},
  journal = {Computers \& Operations Research}, volume = {36}, number = {5}, pages = {1726--1730}, year = {2009},
  doi     = {10.1016/j.cor.2008.04.004}
}

@inproceedings{covert2021improving,
  title     = {Improving {KernelSHAP}: Practical {S}hapley Value Estimation via Linear Regression},
  author    = {Covert, Ian and Lee, Su-In},
  booktitle = {Proceedings of the 24th International Conference on Artificial Intelligence and Statistics (AISTATS)}, year = {2021},
  eprint    = {2012.01536}, archivePrefix = {arXiv}
}

@misc{mitchell2022sampling,
  title         = {Sampling Permutations for {S}hapley Value Estimation},
  author        = {Mitchell, Rory and Cooper, Joshua and Frank, Eibe and Holmes, Geoffrey},
  year          = {2022},
  eprint        = {2104.12199},
  archivePrefix = {arXiv},
  note          = {JMLR 23 (2022) per common citation}
}

@misc{okhrati2021multilinear,
  title         = {A Multilinear Sampling Algorithm to Estimate {S}hapley Values},
  author        = {Okhrati, Ramin and Lipani, Aldo},
  year          = {2020},
  eprint        = {2010.12082},
  archivePrefix = {arXiv},
  note          = {ICPR 2020 per common citation}
}

@inproceedings{kolpaczki2024approximating,
  title     = {Approximating the {S}hapley Value without Marginal Contributions},
  author    = {Kolpaczki, Patrick and Bengs, Viktor and Muschalik, Maximilian and H{\"u}llermeier, Eyke},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence}, volume = {38}, number = {12}, pages = {13246--13255}, year = {2024},
  eprint    = {2302.00736}, archivePrefix = {arXiv}
}

@article{chen2023algorithms,
  title   = {Algorithms to Estimate {S}hapley Value Feature Attributions},
  author  = {Chen, Hugh and Covert, Ian C. and Lundberg, Scott M. and Lee, Su-In},
  journal = {Nature Machine Intelligence}, volume = {5}, pages = {590--601}, year = {2023},
  eprint  = {2207.07605}, archivePrefix = {arXiv}
}

@inproceedings{frye2021shapley,
  title     = {Shapley Explainability on the Data Manifold},
  author    = {Frye, Christopher and de Mijolla, Damien and Begley, Tom and Cowton, Laurence and Stanley, Megan and Feige, Ilya},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2021},
  eprint    = {2006.01272}, archivePrefix = {arXiv}, note = {Venue per common citation}
}

@inproceedings{janzing2020feature,
  title     = {Feature Relevance Quantification in Explainable {AI}: A Causal Problem},
  author    = {Janzing, Dominik and Minorics, Lenon and Bl{\"o}baum, Patrick},
  booktitle = {Proceedings of the 23rd International Conference on Artificial Intelligence and Statistics (AISTATS)}, year = {2020},
  eprint    = {1910.13413}, archivePrefix = {arXiv}
}

@misc{chen2020true,
  title         = {True to the Model or True to the Data?},
  author        = {Chen, Hugh and Janizek, Joseph D. and Lundberg, Scott and Lee, Su-In},
  year          = {2020},
  eprint        = {2006.16234},
  archivePrefix = {arXiv}
}

@inproceedings{kumar2020problems,
  title     = {Problems with {S}hapley-Value-Based Explanations as Feature Importance Measures},
  author    = {Kumar, I. Elizabeth and Venkatasubramanian, Suresh and Scheidegger, Carlos and Friedler, Sorelle},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning (ICML)}, year = {2020},
  eprint    = {2002.11097}, archivePrefix = {arXiv}
}

@inproceedings{kumar2021shapley,
  title     = {Shapley Residuals: Quantifying the Limits of the {S}hapley Value for Explanations},
  author    = {Kumar, I. Elizabeth and Scheidegger, Carlos and Venkatasubramanian, Suresh and Friedler, Sorelle},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, volume = {34}, pages = {26598--26608}, year = {2021}
}

@misc{fryer2021shapley,
  title         = {Shapley Values for Feature Selection: The Good, the Bad, and the Axioms},
  author        = {Fryer, Daniel and Str{\"u}mke, Inga and Nguyen, Hien},
  year          = {2021},
  eprint        = {2102.10936},
  archivePrefix = {arXiv},
  note          = {IEEE Access 9 (2021) per common citation}
}

@article{covert2021explaining,
  title   = {Explaining by Removing: A Unified Framework for Model Explanation},
  author  = {Covert, Ian and Lundberg, Scott and Lee, Su-In},
  journal = {Journal of Machine Learning Research}, volume = {22}, number = {209}, pages = {1--90}, year = {2021},
  eprint  = {2011.14878}, archivePrefix = {arXiv}
}

@misc{huang2023inadequacy,
  title         = {The Inadequacy of {S}hapley Values for Explainability},
  author        = {Huang, Xuanxiang and Marques-Silva, Joao},
  year          = {2023},
  eprint        = {2302.08160},
  archivePrefix = {arXiv}
}

@inproceedings{wang2023databanzhaf,
  title     = {Data {B}anzhaf: A Robust Data Valuation Framework for Machine Learning},
  author    = {Wang, Jiachen T. and Jia, Ruoxi},
  booktitle = {Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS)}, year = {2023},
  eprint    = {2205.15466}, archivePrefix = {arXiv}
}

@inproceedings{kwon2022weightedshap,
  title     = {{WeightedSHAP}: Analyzing and Improving {S}hapley Based Feature Attributions},
  author    = {Kwon, Yongchan and Zou, James},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, year = {2022},
  eprint    = {2209.13429}, archivePrefix = {arXiv}
}

@inproceedings{hase2021ood,
  title     = {The Out-of-Distribution Problem in Explainability and Search Methods for Feature Importance Explanations},
  author    = {Hase, Peter and Xie, Harry and Bansal, Mohit},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, year = {2021},
  eprint    = {2106.00786}, archivePrefix = {arXiv}
}

@misc{slack2020fooling,
  title         = {Fooling {LIME} and {SHAP}: Adversarial Attacks on Post hoc Explanation Methods},
  author        = {Slack, Dylan and Hilgard, Sophie and Jia, Emily and Singh, Sameer and Lakkaraju, Himabindu},
  year          = {2020},
  eprint        = {1911.02508},
  archivePrefix = {arXiv},
  note          = {AIES 2020 per common citation}
}

@inproceedings{ancona2019explaining,
  title     = {Explaining Deep Neural Networks with a Polynomial Time Algorithm for {S}hapley Values Approximation},
  author    = {Ancona, Marco and {\"O}ztireli, Cengiz and Gross, Markus},
  booktitle = {Proceedings of the 36th International Conference on Machine Learning (ICML)}, series = {PMLR}, volume = {97}, pages = {272--281}, year = {2019},
  eprint    = {1903.10992}, archivePrefix = {arXiv}
}

@article{keinan2004fair,
  title   = {Fair Attribution of Functional Contribution in Artificial and Biological Networks},
  author  = {Keinan, Alon and Sandbank, Ben and Hilgetag, Claus C. and Meilijson, Isaac and Ruppin, Eytan},
  journal = {Neural Computation}, volume = {16}, number = {9}, pages = {1887--1915}, year = {2004},
  doi     = {10.1162/0899766041336387}
}

@article{fakhar2022systematic,
  title   = {Systematic Perturbation of an Artificial Neural Network: A Step Towards Quantifying Causal Contributions in the Brain},
  author  = {Fakhar, Kayson and Hilgetag, Claus C.},
  journal = {PLOS Computational Biology}, year = {2022},
  note    = {Search summary only; volume / article number not confirmed}
}

@misc{dixit2025who,
  title         = {Who Does What in Deep Learning? Multidimensional Game-Theoretic Attribution of Function of Neural Units},
  author        = {Dixit, Shrey and Fakhar, Kayson and Hadaeghi, Fatemeh and Mineault, Patrick and Kording, Konrad and Hilgetag, Claus C.},
  year          = {2025},
  eprint        = {2506.19732},
  archivePrefix = {arXiv}
}

@misc{makelov2023subspace,
  title         = {Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching},
  author        = {Makelov, Aleksandar and Lange, Georg and Nanda, Neel},
  year          = {2023},
  eprint        = {2311.17030},
  archivePrefix = {arXiv}
}

@inproceedings{huang2025shapleymoe,
  title     = {Discovering Important Experts for Mixture-of-Experts Models Pruning Through a Theoretical Perspective},
  author    = {Huang, Weizhong and Zhang, Yuxin and Zheng, Xiawu and Chao, Fei and Ji, Rongrong and Cao, Liujuan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, volume = {38}, year = {2025},
  doi       = {10.52202/085713-4538}
}

@misc{zhang2026shape,
  title         = {{SHAPE}: Coalition-Aware Expert Pruning for Sparse Mixture-of-Experts {LLMs}},
  author        = {Zhang, Yuhao},
  year          = {2026},
  eprint        = {2606.09886},
  archivePrefix = {arXiv}
}
```
