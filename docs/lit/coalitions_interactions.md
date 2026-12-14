# Coalitions and interactions: literature review (Phase 11, task L2)

Agent p11-lit-coal, 2026-12-13. Status: COMPLETE (searches of 2026-12-13; about 60 works, 30 opened in full text or in the relevant
sections). Extends `docs/lit/ig_methods.md` (IG, Integrated Hessians, Neuron Shapley, Lundstrom & Razaviyayn), `docs/lit/circuit_evaluation.md`
(Chen et al. 2025, Vaidyanathan et al.), `docs/lit/moe_specialisation.md` / `docs/lit/moe_mechanisms_align.md` (co-activation, pruning) and
`docs/paper_storyline_icml2027.md` § 7.2; entries already read there are cross-referenced, not re-read.

Question from the team: "Coalition effect literatures - formalize our finding / if other people have talked about this" and
"Calculate statistics for pairs of experts like mutual information".

Read-status marks: **[read in full]** = the relevant paper read end to end or the relevant sections in full; **[read in part]** =
the named sections; **[abstract]** = abstract / landing page only; **[unverified]** = known from secondary sources, not opened.

## 1. Answers

**Our finding in one line.** At the early site (units at the changed token, layers 0-2) the value of a set of patched units can be additive
with one carrier (Mixtral-8x7B L0E002; dense Qwen3-4B / Llama-3.1-8B MLP0), a threshold game (Mixtral-8x22B, Mistral-7B), a near-pure AND
of about eight experts (Qwen3-30B-A3B sub-game), or absent (OLMoE); late answer-writing experts are additive. Single patches and
single-point gradients miss the coalition sites; input-path IG tracks Shapley; Banzhaf tracks Shapley best in the AND game.

### 1.1 Topic by topic

1. **Cooperative game theory.** Everything we need is classical and citable. Harsanyi dividends = Möbius transform a(T) of the game; every
   game is a unique sum of unanimity (AND) games and the Shapley value gives each member 1/|T| of each dividend. Owen 1972 (Thm 5): Shapley
   = ∫_0^1 ∂f/∂x_i(t, ..., t) dt for the multilinear extension f; equivalently the expected marginal contribution to a random coalition of
   density q, averaged over q (Okhrati & Lipani). Owen 1975: Banzhaf = ∂f/∂x_i at (1/2, ..., 1/2). Grabisch 1997 / Grabisch & Roubens 1999:
   Shapley and Banzhaf interaction indices (pairwise: average of v(T∪ij) − v(T∪i) − v(T∪j) + v(T); > 0 synergy, < 0 redundancy); the general
   diagonal form I_Sh(S) = ∫_0^1 Δ_S f(t, ..., t) dt is eq. (30) of Marichal & Mathonet 2011. Dubey, Neyman & Weber 1981: semivalues
   (weights p_k over coalition sizes); the single denoising patch (p_0 = 1) and leave-one-out (p_{n−1} = 1) are the two extreme semivalues,
   Banzhaf and Shapley two interior ones. Threshold games = weighted majority games (Shapley & Shubik 1954; Banzhaf / Chow parameters,
   Dubey & Shapley 1979). Aumann-Shapley 1974 = IG. **Boundary theorem**: Aumann-Shapley and Shapley(-Shubik) agree iff the function is
   multilinear plus additively separable (Sun & Sundararajan 2011, Thms 4.1 and 4.4).
2. **Interaction attribution in ML.** Shapley-Taylor (Sundararajan et al. 2020; explicitly re-derives Owen's Thm 5 as its k = 1 case),
   Faith-Shap (Tsai et al. 2023), k-SII / n-Shapley (Bordt & von Luxburg 2023), SHAP-IQ and KernelSHAP-IQ (Fumagalli et al. 2023, 2024),
   shapiq (Muschalik et al. 2024, exact computers for 18 indices incl. Möbius and co-Möbius), Integrated Hessians (Janizek et al. 2021),
   Archipelago / NID (Tsang et al.), SHAP interaction values (Lundberg et al. 2020), Deng et al. 2024 (TPAMI: 14 attribution methods differ
   only in how they allocate Taylor interaction effects; Gradient×Input allocates none, Occlusion-1 allocates every interaction in full,
   IG by degree, Shapley 1/|S|). Component-level Shapley exists for CNN filters (Neuron Shapley), attention heads (Shapley head pruning;
   sampled-Shapley baselines in "Slaying the Hydra"), MoE experts for pruning (Shapley-MoE NeurIPS 2025, SHAPE 2026). All of these are on
   inputs, or sampled, or for pruning; none is an exact all-subset game over the units of an LLM used to judge attribution methods.
3. **AND-OR interactions (Zhang group).** AND interaction = Harsanyi dividend over masked input variables; OR interaction = the same with
   masked and unmasked states swapped; sparsity theory (Ren et al. ICLR 2024) with an assumption (vanishing high-order derivatives) that a
   threshold site violates. Applied to LLMs only over input tokens (OPT, LLaMA, BERT); no use with internal units found.
4. **Mechanistic interpretability.** Heimersheim & Nanda 2024 (§ 2.4, hypothetical two-input AND / OR: denoising misses AND, noising
   misses OR); Chen et al. 2025 (edge-level AND / OR / ADDER gates in GPT-2 circuits, faithfulness vs completeness); Mueller 2024 (redundant
   causes "are systematically missed", search over sets "may be necessary", simultaneous overdetermination "not yet attested in large
   language models"); Vaidyanathan et al. 2026 NeurIPS (INT term in every patch; multi-component decomposition whose terms are Harsanyi
   dividends without the name; GPT-2 Greater-Than early MLPs interact; greedy NIE ranking misses mechanisms "only discoverable through
   combinatorial search"); Kadu et al. 2026 (single-site patching misses most of a polynomial interaction class; joint patching shows the
   interaction ten times more clearly in 171/185 runs); hydra effect / self-repair / backups (OR side); Fact Finding (the early-MLP subject
   lookup is "a Boolean AND on the raw tokens", "not localisable to specific neurons or even a single layer"); Gurnee et al. (early layers
   use sparse combinations of neurons in superposition); Chughtai et al. (late factual recall is additive). AtP* takes single-node patching
   as ground truth; its false negatives are saturation and cancellation, not coalitions.
5. **MoE.** Co-activation is reported as a conditional frequency (OLMoE eq. 6: weak within a layer) or groups (Tang et al.; standing
   committee), cross-layer co-routing is strong (ExFlow, MoETuner); DeepSeekMoE argues for "combinatorial flexibility" of fine-grained
   experts without testing it; pruning papers now treat experts as coalitional (NAEE enumerates expert subsets for Mixtral; Shapley-MoE;
   SHAPE; HOPE's pairwise term is a co-selection-weighted product of output norms, an upper bound, not a measured interaction). The only
   pairwise synergy between experts in the literature is observational (Urbina-Rodriguez et al. 2026: ΦID on expert-output norm time series in
   DeepSeek-V2-Lite). No causal pairwise or group interaction between experts at a fixed token was found.
6. **Information theory.** Interaction information / co-information (McGill 1954; Bell 2003: a Möbius inversion of entropy) confounds
   synergy and redundancy (Williams & Beer 2010), hence PID (I_min, BROJA, I_ccs; O-information for many variables). LLM work: synergistic
   core in middle layers, redundant early and late layers (Urbina-Rodriguez et al. 2026; "composition band", Zhang et al. 2026). Observational
   and interventional synergy differ by definition: "Observational synergy ≠ interventional synergy" (Riedl & Rosas 2026, reporting table);
   Jansma 2025 (NeurIPS) gives an interventional PID-style decomposition by Möbius inversion and notes that Shapley values "fail to
   disentangle unique, redundant, and synergistic contributions". Notably, the observational studies call early layers redundant, while our
   interventional games find early sites synergistic: a concrete case where the two notions can disagree.

### 1.2 Synthesis (topic 7)

**Has the coalition effect been shown before?** In parts, not as a whole.
- *Stated in principle*: AND / OR blindness of one-directional single patches (Heimersheim & Nanda 2024, two-input thought example; Chen et
  al. 2025 at edge level), missed redundant causes (Mueller 2024), interaction terms in every patch (Vaidyanathan et al. 2026), single-site
  blindness to polynomial interactions (Kadu et al. 2026), sliding windows seeing joint effects of layers (Zhang & Nanda 2024).
- *Shown for inputs, not units*: Deng et al. 2024 prove that gradient×input allocates no interaction effect, occlusion allocates all,
  IG and Shapley share them; the Zhang group measures AND / OR interactions between input tokens of LLMs.
- *Shown for components, not LLMs or not against an exact reference*: Neuron Shapley (CNN filters, sampled; Shapley beats conductance);
  Shapley head pruning and Slaying the Hydra (sampled head Shapley values as a baseline); Vaidyanathan et al. App. C (pairwise
  interactions of GPT-2 early MLPs, noising direction).
- *Not found anywhere*: an exact all-subset game over internal units of a pretrained LLM or MoE at a localised site; a taxonomy of measured
  sites (additive / threshold / AND / none) across models; the comparison of single patches, endpoint gradients (RelP, AtP) and path
  methods (IG over inputs and activations) against exact Shapley and Banzhaf values; the explanation of that ranking via the multilinear
  extension. Mueller wrote in 2024 that "simultaneous overdetermination has not yet been attested in large language models"; partial
  evidence has appeared since (OR gates at edge level, Chen et al. 2025; overlapping early MLPs in GPT-2 Greater-Than, Vaidyanathan et al.
  2026 App. C). Our 28-unit Qwen3 game (singles ≈ 0, leave-one-out ≈ 0, joint 0.95-0.99) is overdetermination by coalitions (no unit
  necessary at the full set) combined with conjunction (no unit sufficient alone), measured exactly over many units; claim it in those
  words, not as the first attestation of redundancy.

**Formal language to adopt** (details in section 2): players, coalitions and the game v(S) of a site; denoising game and its dual
(noising); Harsanyi dividends; additive (inessential), unanimity (AND), k-out-of-n / weighted majority (threshold) and dual-unanimity (OR)
games; semivalues (single patch = p_0, leave-one-out = p_{n−1}, Banzhaf, Shapley); Shapley interaction index for pairs; multilinear
extension, Owen's diagonal formula, Banzhaf at the centre; Aumann-Shapley (IG) and the Sun-Sundararajan agreement theorem as the boundary.

**What we can cite instead of proving.** (i) Owen's Thm 5 (via Sundararajan et al. 2020 § 3.1 or Okhrati & Lipani eqs. 2-3), with the
interaction generalisation from Marichal & Mathonet eq. (30); (ii) Banzhaf at the centre (Owen 1975; Marichal & Mathonet eqs. 4-5); (iii)
the IG = Shapley iff multilinear + additive statement (Sun & Sundararajan 2011, Thms 4.1, 4.4), with Lundstrom & Razaviyayn 2023 for the
size of the departure; (iv) unanimity-game values (Harsanyi; Sundararajan et al. 2020 Prop. 4 for Shapley-Taylor); (v) semivalue family
(Dubey, Neyman & Weber 1981), with Fried 2026 for "all semivalues jointly see only the per-size synergy profile"; (vi) the AND / OR
restatement of faithfulness vs completeness (Chen et al. 2025 Cor. 1); (vii) interaction terms in patching (Vaidyanathan et al. 2026
Thm 4.1). The corollary "a single patch or an endpoint gradient gives 0 to every member of a k-out-of-n game with k ≥ 2, Shapley gives
1/n" is a two-line consequence; state it as ours but elementary.

**What is novel for us** (to claim precisely): (1) all-subset games over the units at a localised site (exact for 3-9 experts / MLPs, sampled
Shapley values for the 27-29-unit Qwen3 / OLMoE games) in seven pretrained LLMs, dense and MoE; (2) the measured taxonomy and its predictor (share of the difference one unit writes); (3) the empirical ranking of
selectors against the exact reference (input IG ≈ Shapley, Banzhaf best in the AND game, RelP and single patches poor) and its explanation by
semivalue weights / Owen's diagonal, with the Sun-Sundararajan condition as a testable boundary (units that switch on at different points
of the path); (4) "exhaustive single-unit patching is not a gold standard" at threshold sites (AtP*, RelP and most method evaluations assume
it is); (5) MoE-specific: a fine-grained top-8 MoE computes the early site through a coalition of about eight experts (consistent with
DeepSeekMoE's untested combinatorial argument; a within-layer sub-game would test it), a coarse top-2 upcycled MoE through one expert;
(6) the planned comparison of co-routing / label information with interventional interactions between experts, which no paper has made.

### 1.3 Worked threshold example (our derivation; for the paper's corollary)

k-out-of-n game u^{(k)}(S) = 1[|S| ≥ k]. Harsanyi dividends a(T) = (−1)^{|T|−k} C(|T|−1, k−1) for |T| ≥ k, else 0 (alternating signs at
every order ≥ k; k = n is the unanimity game, k = 1 the OR game). Multilinear extension on the diagonal f(t, ..., t) = P[Bin(n, t) ≥ k];
∂_i f(t, ..., t) = C(n−1, k−1) t^{k−1} (1 − t)^{n−k}, which integrates to 1/n (Shapley), peaks at t* = (k − 1)/(n − 1) (the "step" along the
path), equals 0 at t = 0 for k ≥ 2 (single denoising patch, endpoint gradient at the corrupted run) and 0 at t = 1 for k ≤ n − 1
(leave-one-out, endpoint gradient at the clean run), and C(n−1, k−1)/2^{n−1} at t = 1/2 (Banzhaf; the Banzhaf values sum to
n·C(n−1, k−1)/2^{n−1}, above 1 near k = n/2, cf. our 8x22B sum 1.36 × v(N)). Pair interactions: the integrand of the pairwise
Shapley interaction index (Marichal & Mathonet eq. 30), ∂²f/∂x_i∂x_j(t, ..., t) = P[Bin(n−2, t) = k−2] − P[Bin(n−2, t) = k−1], is positive
early on the path and negative late (complementary below the threshold, redundant above it), the measured profile "complementary at the
empty coalition, redundant at the full one". **Caution:** it integrates to exactly 0 for 2 ≤ k ≤ n − 1 (both terms integrate to 1/(n−1)),
to +1/(n−1) for the unanimity game and to −1/(n−1) for the OR game. A symmetric threshold game therefore has zero Shapley pair
interactions. Corner second differences do not fix this either: Δ_ij u(∅) = 1 only for k = 2 (0 for k ≥ 3) and Δ_ij u(N ∖ ij) = −1 only
for k = n − 1. Pairwise statistics of any kind are blind to a threshold of order ≥ 3; the complete descriptions are the per-size marginal
profile (all that semivalues can see, Fried 2026) and the Harsanyi spectrum. Report those with the pair indices.

## 2. Recommended formal vocabulary (and the citation for each classical result)

| our term / object | standard name | definition (one line) | cite |
|---|---|---|---|
| units at the site | players N, coalition S ⊆ N | | Shapley 1953 |
| metric with S clean on the corrupted run, minus the corrupted metric | (denoising) game v(S), baseline Shapley game | v(∅) = 0, v(N) = joint effect | Sundararajan & Najmi 2020 (BShap) |
| effect of corrupting S on the clean run | dual game v*(S) = v(N) − v(N ∖ S) | noising = dual of denoising | Grabisch, Marichal & Roubens 2000 (dual, co-Möbius) |
| interaction term of a set | Harsanyi dividend = Möbius transform a(S) | Σ_{T⊆S} (−1)^{|S|−|T|} v(T) | Harsanyi 1963; Grabisch et al. 2000; = Zhang group "AND interaction"; = Vaidyanathan et al. "xINT" (sign) |
| additive site | additive (inessential) game; ADDER | a(T) = 0 for |T| ≥ 2 | Chen et al. 2025 (ADDER) |
| AND site | unanimity game u_T | v(S) = 1 iff T ⊆ S | Harsanyi 1963; Sundararajan et al. 2020 Prop. 4 |
| OR site (backups) | dual unanimity game | v(S) = 1 iff S ∩ T ≠ ∅ | Chen et al. 2024 (OR interactions); Chen et al. 2025 |
| threshold site | k-out-of-n / weighted majority (simple) game | v(S) = 1 iff Σ_{i∈S} w_i ≥ q | Shapley & Shubik 1954; Dubey & Shapley 1979 |
| single denoising patch | marginal at the empty coalition; semivalue with p_0 = 1 | v({i}) − v(∅) | Dubey, Neyman & Weber 1981 |
| single noising patch | leave-one-out; semivalue with p_{n−1} = 1 | v(N) − v(N ∖ i) | Wang & Jia 2023 (LOO as a semivalue) |
| per-size marginal profile | total synergy at each coalition size (everything semivalues see) | Σ_{|S|=k, S∌i} [v(S∪i) − v(S)] / C(n−1, k) | Fried 2026 |
| Shapley value | Shapley value (efficient semivalue) | uniform over sizes | Shapley 1953 |
| Banzhaf value | Banzhaf value (binomial semivalue) | 2^{−(n−1)} Σ_{T⊆N∖i} [v(T∪i) − v(T)] | Banzhaf 1965; Owen 1975 |
| pair interaction | Shapley (or Banzhaf) interaction index; synergy / redundancy | Σ_T w(t) Δ_{ij} v(T) | Grabisch 1997; Grabisch & Roubens 1999; Murofushi & Soneda 1993 |
| synergy at the empty / full set | discrete second difference at a context | Δ_{ij} v(∅), Δ_{ij} v(N ∖ ij) | Tsang et al. 2020 (ArchDetect, two contexts) |
| continuous interpolation of units | multilinear extension f (of the corner game) vs the network's mask function F(m) | f(x) = Σ_S v(S) Π_{i∈S} x_i Π_{i∉S}(1 − x_i) | Owen 1972 |
| "Shapley = IG along the diagonal" | Owen's diagonal formula | φ_i = ∫_0^1 ∂_i f(t, ..., t) dt | Owen 1972, Thm 5 (as cited by Sundararajan et al. 2020 § 3.1) |
| interaction form | Shapley interaction index along the diagonal | I_Sh(S) = ∫_0^1 Δ_S f(t, ..., t) dt | Marichal & Mathonet 2011 eq. (30) |
| Banzhaf as one point | gradient at the centre of the cube | β_i = ∂_i f(1/2, ..., 1/2) | Owen 1975; Marichal & Mathonet 2011 eqs. (4)-(5) |
| IG over joint masks / inputs | Aumann-Shapley value | ∫_0^1 ∂_i F(t·1) dt (straight path) | Aumann & Shapley 1974; Sundararajan et al. 2017 |
| when IG = Shapley | Sun-Sundararajan agreement theorem | iff F is multilinear + additively separable | Sun & Sundararajan 2011, Thms 4.1, 4.4; Lundstrom & Razaviyayn 2023 |
| how methods split interactions | allocation of Taylor interaction effects | Grad×Input none; occlusion all; IG by degree; Shapley 1/|S| | Deng et al. 2024 (TPAMI) |
| efficient pairwise decomposition | Faith-Shap / k-SII / Shapley-Taylor (order 2) | singles + pairs sum to v(N) | Tsai et al. 2023; Bordt & von Luxburg 2023; Sundararajan et al. 2020 |
| co-routing statistic | mutual information of routing indicators; OLMoE "co-activation" = conditional frequency | I(R_i; R_j); N_ij / N_i | Muennighoff et al. 2025 eq. (6) |
| label synergy of two experts | interaction information (whole minus sum = Syn − Rdn), PID atoms | I(Y; R_i, R_j) − I(Y; R_i) − I(Y; R_j) | McGill 1954; Williams & Beer 2010; Bertschinger et al. 2014 |
| observational vs causal synergy | "Observational synergy ≠ interventional synergy" | | Riedl & Rosas 2026; Jansma 2025; Ay & Polani 2008 |

Notation advice. (1) Say "game" and "Harsanyi dividend" once with the Möbius formula and then use "interaction"; avoid "AND interaction"
for anything but a dividend. (2) Report signs as synergy (> 0) / redundancy (< 0), as shapiq and Grabisch do. (3) Name the two patch
directions as a game and its dual, then the self-duality of Shapley / Banzhaf explains why they need no direction. (4) Call our
"threshold" sites weighted-majority (threshold) games only when the profile is complementary-then-redundant; call the Qwen3 sub-game a
"near-unanimity game" (leave-one-out sum 0.79-1.02) rather than "pure AND". (5) Keep "coalition" for sets of units that are patched
together, not for routing co-occurrence (SHAPE and the standing-committee paper use "coalition" / "committee" for co-routed sets; say
"co-routed set" for those). (6) For pairwise expert statistics, compute three things on the same pairs and keep their names apart:
co-routing mutual information (observational, routing only), label synergy / redundancy (observational, PID with a stated redundancy
function and a shuffled null, bias-corrected), and the interventional pair interaction (Shapley interaction index, plus Δ_ij at the empty
and full coalitions), and keep the per-size profile and Harsanyi spectrum next to them because pair statistics miss thresholds of order ≥ 3
(section 1.3). Within one layer under top-k routing the indicators are mechanically dependent (their sum is k), so the co-routing
null must condition on k (our note).

## 3. Annotated entries

### 3.1 Cooperative game theory: the classical objects

Notation used below (ours, matching the sources): players N = {1, ..., n} (here: units at the changed token in layers 0-2); a game
v : 2^N -> R with v(S) = metric when the units in S are patched (denoising: S set to clean, rest corrupted); the multilinear extension
f(x) = Σ_S v(S) Π_{i∈S} x_i Π_{i∉S} (1 - x_i); Möbius transform / Harsanyi dividend a(S) = Σ_{T⊆S} (-1)^{|S|-|T|} v(T); discrete
derivative Δ_S v(T) = Σ_{L⊆S} (-1)^{|S|-|L|} v(T ∪ L), T ⊆ N \ S; unanimity game u_T(S) = 1 if T ⊆ S else 0.

- **Shapley, L. S. (1953). A value for n-person games.** In Kuhn & Tucker (eds.), Contributions to the Theory of Games II, Annals of
  Mathematics Studies 28, 307-317. Princeton University Press. **[unverified]** (standard; definition and axioms reproduced verbatim in
  Fumagalli et al. 2023, Def. 3.2: "The SV is I^SV(i) = Σ_{T⊆D\{i}} (d−t−1)! t! / d! δ_{i}(T)" with symmetry, linearity, dummy,
  efficiency). Relation: the allocation we use as reference; its four axioms are the reason it is the reference.
- **Harsanyi, J. C. (1963). A simplified bargaining model for the n-person cooperative game.** International Economic Review 4(2),
  194-220. **[unverified]** (not opened; cited as the origin of "Harsanyi dividends" by Chen et al. 2024, Ren et al. 2024, and as the
  Möbius transform by Grabisch et al.). Content as used in the ML literature: every game is a unique sum of unanimity games,
  v = Σ_T a(T) u_T, and the Shapley value splits each dividend equally among its members, φ_i = Σ_{T∋i} a(T)/|T| (this form is
  eq. (30) of Marichal & Mathonet 2011 with S = {i}; see below). Relation: the "Harsanyi spectrum" of a measured site (mass of a(T) by
  |T|) is the cleanest description of additive (mass at |T| = 1), AND (mass at |T| = n) and threshold (mass spread over large |T| with
  alternating signs) sites.
- **Banzhaf, J. F. III (1965). Weighted voting doesn't work: a mathematical analysis.** Rutgers Law Review 19, 317-343. **[unverified]**
  (also Penrose 1946; Coleman 1971). The Banzhaf value β_i = 2^{-(n-1)} Σ_{T⊆N\{i}} [v(T ∪ i) − v(T)] weights every coalition equally.
  Relation: Banzhaf tracked our exact Shapley values best in Qwen3's eight-expert AND sub-game (Pearson 0.97 / top-1 0.93).
- **Owen, G. (1972). Multilinear extensions of games.** Management Science 18(5, Part 2), P64-P79. **[unverified]** (paywalled; the
  statements below are taken verbatim from three secondary sources that cite it). (i) Definition: f is linear in each variable and
  coincides with v at the corners of the cube. (ii) **Owen's Theorem 5** (theorem number from Sundararajan, Dhamdhere & Agarwal 2020,
  § 3.1: "Theorem 3 reduces to the result by [18] (Theorem 5) showing that the Shapley value can be obtained by integrating the gradient
  of f along the diagonal line", [18] = Owen 1972): φ_i(v) = ∫_0^1 ∂f/∂x_i (t, ..., t) dt. (iii) Probabilistic form (Okhrati & Lipani
  2021, eqs. (2)-(3), citing Owen 1972): S_j(v) = ∫_0^1 e_j(q) dq with e_j(q) = E[v(E_j ∪ {j}) − v(E_j)], where E_j contains every other
  player independently with probability q. So ∂f/∂x_j at (q, ..., q) is the expected marginal contribution of j to a random coalition
  of density q. Relation: this is Proposition 1 of our paper plan. A single denoising patch is e_j(0) (marginal at the empty
  coalition, the corner q = 0); a single noising patch (leave-one-out) is e_j(1); Shapley averages e_j over q ∈ [0, 1]; Banzhaf is
  e_j(1/2). The identity is classical and must be labelled as Owen's.
- **Owen, G. (1975). Multilinear extensions and the Banzhaf value.** Naval Research Logistics Quarterly 22(4), 741-750. **[unverified]**
  (cited for the Banzhaf form by Marichal & Mathonet via Owen 1988). Statement as quoted in Marichal & Mathonet 2011, eqs. (4)-(5):
  "I_B(f, S) = (Δ_S f̄)(1/2) = ∫_{[0,1]^n} Δ_S f̄(x) dx" and "I_B(f, S) = (D_S f̄)(1/2) = ∫_{[0,1]^n} D_S f̄(x) dx", i.e. the Banzhaf
  value is the gradient of the multilinear extension at the centre of the cube (and its average over the whole cube). Relation: the
  "half-way" reading of Banzhaf; explains why Banzhaf is the natural single-point summary of a threshold game whose step lies near
  half the coalition size.
- **Owen, G. (1988). Multilinear extensions of games.** In A. E. Roth (ed.), The Shapley Value: Essays in Honor of Lloyd S. Shapley,
  139-151. Cambridge University Press. **[unverified]**. The accessible restatement cited by Marichal & Mathonet for eq. (4).
- **Shapley, L. S., Shubik, M. (1954). A method for evaluating the distribution of power in a committee system.** American Political
  Science Review 48(3), 787-792. **[unverified]**. The Shapley value of simple (0/1) games, in particular weighted majority (threshold)
  games [q; w_1, ..., w_n] with v(S) = 1 iff Σ_{i∈S} w_i ≥ q. Relation: the formal name for our "threshold game" is a weighted
  majority game; with equal weights and quota k it is the k-out-of-n game, whose Shapley values are 1/n each while every single
  patch from the empty coalition is 0 when k > 1 and every leave-one-out is 0 when k < n.
- **Dubey, P., Shapley, L. S. (1979). Mathematical properties of the Banzhaf power index.** Mathematics of Operations Research 4(2),
  99-131. **[unverified]**. Banzhaf values of weighted majority games; link to the Chow parameters of linear threshold functions
  (Chow 1961; O'Donnell 2014, "Analysis of Boolean Functions", ch. 2 and 5: the influence of a coordinate equals its Banzhaf value up to
  normalisation [unverified]). Relation: a threshold unit (a neuron or a gate after a residual sum) is a linear threshold function of
  its inputs; its Banzhaf values are its degree-1 Fourier coefficients.
- **Dubey, P., Neyman, A., Weber, R. J. (1981). Value theory without efficiency.** Mathematics of Operations Research 6(1), 122-128.
  **[abstract]** (search snippets; full text not opened). A semivalue is "a symmetric positive linear operator on a space of games, which
  leaves the additive games fixed"; the class "is completely characterized for the space of finite-player games, and for the space pNA of
  nonatomic games" (the characterisation involves the moments of a probability distribution on [0, 1]; for pNA a later Neyman report
  restates it as integrating the multilinear extension along the diagonal against a density g(t), [unverified] in detail). Finite-game form
  as restated verbatim by Fried 2026 (below): weights p = (p_k), p_k ≥ 0, Σ_k C(n−1, k) p_k = 1, "ψ^p_i(v) = Σ_{S∌i} p_{|S|} [v(S ∪ i) −
  v(S)]"; "these are exactly the values satisfying linearity, anonymity, positivity, and the dummy axiom"; Shapley p_k = k!(n−k−1)!/n!,
  Banzhaf p_k = 2^{−(n−1)}. Relation: **the unifying vocabulary for every single-unit score in our comparison.** The single denoising patch is
  the degenerate semivalue p_0 = 1 (Owen measure: point mass at q = 0), the single noising patch / leave-one-out is p_{n−1} = 1 (point mass
  at q = 1; Wang & Jia 2023 also call leave-one-out a semivalue), Banzhaf is the point mass at q = 1/2, Shapley the uniform measure on
  [0, 1] (our identification via Owen's formula ∂_i f(q, ..., q) = Σ_{S∌i} q^{|S|} (1 − q)^{n−1−|S|} [v(S ∪ i) − v(S)]). Only Shapley is
  efficient.
- **Weber, R. J. (1988). Probabilistic values for games.** In Roth (ed.), The Shapley Value, 101-119. Cambridge University Press.
  **[unverified]**. Probabilistic values (marginal contributions averaged under a distribution over coalitions); the general family.
- **Fried, M. (2026). What semivalues cannot see: the information content of anonymous marginal values.** arXiv:2607.07013. **[read in
  part]** (abstract, section 2). "In Harsanyi-dividend coordinates the joint information of all semivalues is exactly each player's total
  synergy at each coalition size"; semivalue definition and DNW characterisation as quoted above; the common kernel of all semivalues is
  non-zero from four players (Kleinberg & Weiss 1985; Amer, Derks & Giménez 2003). Relation: our "coalition-size profile" (each unit's mean
  marginal contribution at each coalition size, summed and divided by v(N)) is precisely the information that the whole semivalue family
  can see; reporting the profile is therefore the complete semivalue-level description of a site, and the single patch, Banzhaf, Shapley
  and leave-one-out are four weightings of it.
- **Duality of patch directions (our derivation, elementary; the dual game and co-Möbius transform are in Grabisch, Marichal & Roubens
  2000).** Let F(1_S) be the metric with the units in S clean and the others corrupted, and v_D(S) = F(1_S) − F(0) (denoising game). The
  effect of corrupting S on the clean run is F(1) − F(1_{N∖S}) = v_D(N) − v_D(N ∖ S) = v_D*(S), the **dual game**. Every semivalue whose
  weights are symmetric under k ↔ n − 1 − k (Shapley, Banzhaf) is self-dual: φ_i(v*) = φ_i(v). So Shapley and Banzhaf values do not depend on
  the patch direction, while the single denoising patch (p_0) of v_D equals the single noising patch only for additive games; the
  Harsanyi dividends of v_D* are the co-Möbius / "OR" interactions of v_D (cf. Chen et al. 2024: OR = AND with the masked and unmasked
  states swapped). This turns Heimersheim & Nanda's "denoising misses AND, noising misses OR" into one statement about the two extreme
  semivalues of one game.
- **Murofushi, T., Soneda, S. (1993). Techniques for reading fuzzy measures (III): interaction index.** Proc. 9th Fuzzy Systems
  Symposium, Sapporo, 693-696 (in Japanese). **[unverified]**. First pairwise Shapley interaction index (per Marichal & Mathonet 2011:
  Owen's 1972 "co-value" of a pair, an average of v(S ∪ {i,j}) − v(S ∪ {i}) − v(S ∪ {j}) + v(S), "was rediscovered and interpreted as an
  interaction index by Murofushi and Soneda").
- **Grabisch, M. (1997). k-order additive discrete fuzzy measures and their representation.** Fuzzy Sets and Systems 92(2), 167-189.
  **[unverified]**. General Shapley interaction index for any coalition S; k-additive games (Möbius mass only on |T| ≤ k).
- **Grabisch, M., Roubens, M. (1999). An axiomatic approach to the concept of interaction among players in cooperative games.**
  International Journal of Game Theory 28(4), 547-565. DOI 10.1007/s001820050125. **[abstract]** (paywalled; RePEc abstract: axioms
  linearity, dummy player, symmetry, plus "two equivalent recursive axioms" extending the Banzhaf and Shapley values; both indices
  expressed through pseudo-Boolean functions). Definitions as quoted by Sundararajan et al. 2020 eq. (7) and Fumagalli et al. 2023
  Def. 3.5: Shapley interaction index I_Sh(S) = Σ_{T⊆N\S} (n−t−s)! t! / (n−s+1)! Δ_S v(T); Banzhaf interaction index I_B(S) =
  2^{-(n-s)} Σ_{T⊆N\S} Δ_S v(T). For a pair, Δ_{ij} v(T) = v(T∪ij) − v(T∪i) − v(T∪j) + v(T): positive = complementary (synergy), negative
  = substitutes (redundancy). Relation: the pairwise interaction we computed in X8 is I_Sh({i,j}); the standard citation is this paper
  (with Grabisch 1997 for the definition).
- **Grabisch, M., Marichal, J.-L., Roubens, M. (2000). Equivalent representations of set functions.** Mathematics of Operations Research
  25(2), 157-178. **[unverified]**. Conversion formulas between v, the Möbius transform, the Shapley and Banzhaf interaction indices, and
  the co-Möbius transform; Banzhaf interaction as the leading coefficient of the best least-squares approximation of degree |S|
  (as summarised by Marichal & Mathonet 2011, p. 3 and eq. (9)).
- **Hammer, P. L., Holzman, R. (1992). Approximations of pseudo-Boolean functions; applications to game theory.** ZOR - Methods and
  Models of Operations Research 36(1), 3-21. **[unverified]**. Banzhaf values = linear coefficients of the best (unweighted) least-squares
  approximation of v by a degree-1 function (per Marichal & Mathonet 2011, p. 2-3).
- **Charnes, A., Golany, B., Keane, M., Rousseau, J. (1988). Extremal principle solutions of games in characteristic function form:
  core, Chebychev and Shapley value generalizations.** In Econometrics of Planning and Efficiency, 123-133. **[unverified]**. Shapley
  value = solution of a weighted, efficiency-constrained least-squares approximation of v by an additive game (per Marichal & Mathonet;
  the basis of KernelSHAP).
- **Marichal, J.-L., Mathonet, P. (2011). Weighted Banzhaf power and interaction indexes through weighted approximations of games.**
  European Journal of Operational Research 211(2), 352-358. arXiv:1001.3052. **[read in part]** (sections 1-2, 5.1). The most
  convenient verbatim source for the classical identities: multilinear extension "f̄(x) = Σ_{S⊆N} f(S) Π_{i∈S} x_i Π_{i∈N∖S} (1 − x_i) =
  Σ_{S⊆N} a(S) Π_{i∈S} x_i"; Banzhaf eqs. (4)-(5) above; and **eq. (30)**: "I_Sh(f, S) = Σ_{T⊇S} a(T)/(|T| − |S| + 1) = ∫_0^1 (Δ_S f̄)(x,
  ..., x) dx", i.e. the Shapley interaction index of any coalition is the integral of the corresponding mixed derivative of the
  multilinear extension along the diagonal (S = {i} gives Owen's Theorem 5). Also eq. (31): I_Sh = ∫_0^1 I_{B,(p,...,p)} dp (Shapley
  interaction = average over p of the p-weighted Banzhaf interaction, players joining independently with probability p), and the
  remark that Straffin (1977) proposed such integral forms for power indices. Relation: cite eq. (30) for the general (interaction)
  form of Proposition 1; it gives the pairwise version for free (the Shapley interaction of a pair is the mixed second derivative of f
  integrated along the diagonal; Integrated-Hessian-like).
- **Fujimoto, K., Kojadinovic, I., Marichal, J.-L. (2006). Axiomatic characterizations of probabilistic and cardinal-probabilistic
  interaction indices.** Games and Economic Behavior 55(1), 72-99. **[unverified]** (orbilu PDF did not load). The reference
  framework (probabilistic interaction indices = expected discrete derivatives under a coalition distribution); the class to which
  Shapley, Banzhaf and their interaction indices belong.
- **Straffin, P. D. (1977). Homogeneity, independence, and power indices.** Public Choice 30, 107-118. **[unverified]**. Power indices as
  integrals over a "probability of voting yes" p; Shapley = uniform p shared by all players, Banzhaf = p = 1/2 (per Marichal & Mathonet,
  Remark 6(b)). Relation: the probabilistic reading of our single patch (p = 0), leave-one-out (p = 1), Banzhaf (p = 1/2), Shapley
  (p uniform).
- **Aumann, R. J., Shapley, L. S. (1974). Values of Non-Atomic Games.** Princeton University Press. **[unverified]**. The continuous
  (non-atomic) counterpart: the Aumann-Shapley value integrates the gradient along the straight line from 0 to x; integrated gradients
  is this rule (Sundararajan et al. 2017; Lundstrom & Razaviyayn 2023; see `docs/lit/ig_methods.md`). Relation: IG over joint masks of
  the coalition = Aumann-Shapley of the continuous game F(m) = network with unit i interpolated by m_i; it equals Owen's discrete
  Shapley value exactly when F is multilinear in m (see 3.2, Lundstrom & Razaviyayn).
- **Okhrati, R., Lipani, A. (2021). A multilinear sampling algorithm to estimate Shapley values.** ICPR 2020 (25th International
  Conference on Pattern Recognition), arXiv:2010.12082. **[read in part]** (sections 3-4). "Owen sampling": discretise q into Q steps,
  sample M Bernoulli(q) coalitions per step, average marginal contributions; MSE below permutation (Castro) sampling; "Halved Owen"
  uses antithetic coalitions. Relation: the estimator that matches Proposition 1 literally; a cheap Shapley estimator for the
  27-28-unit Qwen3 / OLMoE games (we used antithetic permutation sampling), and the form in which "IG over joint masks" and "Owen
  sampling" are the same integral, one taken through the network's continuous interpolation, the other through random coalitions.
- **Wang, J. T., Jia, R. (2023). Data Banzhaf: a robust data valuation framework for machine learning.** AISTATS 2023, PMLR 206,
  arXiv:2205.15466. **[unverified]** (to verify: the claim that the Banzhaf value has the largest "safety margin" among semivalues
  when the utility is noisy). Relation: if verified, a principled reason why Banzhaf tracked the exact values best in the bf16-noisy
  Qwen3 sub-game.

### 3.2 Interaction attribution in machine learning

- **Sundararajan, M., Dhamdhere, K., Agarwal, A. (2020). The Shapley Taylor interaction index.** ICML 2020, PMLR 119. arXiv:1902.05622
  (arXiv author order Dhamdhere, Sundararajan, Agarwal). **[read in part]** (sections 1-4). Shapley-Taylor index of order k: for |S| < k
  the discrete derivative at the empty set, for |S| = k "the discrete derivative at the largest set of elements that precede all of the
  elements of S", averaged over orderings; closed form Thm 1: I^k_S = (k/n) Σ_{T⊆N\S} δ_S F(T) / C(n−1, t). Axioms: linearity, dummy,
  symmetry, efficiency, **interaction distribution** (Prop. 4: for a unanimity function F_T, every |S| = k subset of T gets 1/C(t, k)).
  § 3.1, Thm 3: the order-k indices are the Taylor coefficients at 0 of g(t) = f(t, ..., t) (f = multilinear extension) with the
  Lagrange remainder "∫_0^1 k(1 − t)^{k−1} Δ_S f(t, ..., t) dt = I^k_S(F) where |S| = k"; "For k = 1 ... Theorem 3 reduces to the result
  by [18] (Theorem 5) showing that the Shapley value can be obtained by integrating the gradient of f along the diagonal line". § 4.1:
  for F = x1 + x2 + x3 + c·x1x2x3 Shapley-Taylor gives each pair c/3 while the Shapley interaction index gives c/2 each ("amplifies").
  Relation: (a) the citable statement that Owen's Theorem 5 is the diagonal formula; (b) the truncated-Taylor reading: a single
  denoising patch is exactly the first-order Taylor term of g at 0 (Δ_i f(0) = v({i}) − v(∅)), so "single patch = zeroth corner" is
  Shapley-Taylor's lower-order term; (c) a pure AND of n units has no first- or second-order Taylor term at 0, so all of it sits in the
  remainder.
- **Tsai, C.-P., Yeh, C.-K., Ravikumar, P. (2023). Faith-Shap: the faithful Shapley interaction index.** JMLR 24(94), 1-42.
  arXiv:2203.00870. **[read in part]** (sections 1-5). Interaction indices as coefficients of the best weighted polynomial (order ℓ)
  approximation of v; Thm 19: the unique faithful index satisfying interaction linearity, symmetry, dummy and efficiency has Shapley-kernel
  weights µ(S) ∝ (d − 1)/[C(d, |S|) |S| (d − |S|)], µ(∅) = µ([d]) = ∞; Thm 17 Faith-Banzhaf (uniform weights). Notes that the Shapley and
  Banzhaf interaction indices "do not satisfy the interaction efficiency axiom". Relation: if we report an efficient pairwise
  decomposition of a site (singles + pairs summing to v(N) − v(∅)), Faith-Shap (order 2) is the principled choice; its residual
  measures how much of a site is beyond pairs (for an eight-unit AND game, almost all of it).
- **Bordt, S., von Luxburg, U. (2023). From Shapley values to generalized additive models and back.** AISTATS 2023, PMLR 206.
  arXiv:2209.04012. **[abstract]**. n-Shapley values (k-SII): efficient aggregation of the Shapley interaction index up to order n;
  "the original Shapely Values recover GAMs without variable interactions". Relation: k-SII is shapiq's recommended default; Shapley
  values are exact descriptions only of additive games, which is the formal reason single patches equal Shapley values at our additive
  sites (Mixtral-8x7B, Qwen3-4B, Llama-3.1-8B; r 1.00).
- **Fumagalli, F., Muschalik, M., Kolpaczki, P., Hüllermeier, E., Hammer, B. (2023). SHAP-IQ: unified approximation of any-order Shapley
  interactions.** NeurIPS 2023. arXiv:2303.01179. **[read in part]** (sections 1-3). Def. 3.1 discrete derivative; Def. 3.3 cardinal
  interaction index (CII) I^m(S) = Σ_{T⊆D\S} m_s(t) δ_S(T); Remark 3.4: every index satisfying generalised linearity, symmetry and dummy
  is a CII (Grabisch & Roubens); SII weights (d − t − s)! t! / (d − s + 1)!; efficiency fails for SII, hence n-SII, STI, FSI. Relation:
  the unifying notation (CII) for every index we compute; SHAP-IQ is a sampling estimator for the larger (27-29-unit) games.
- **Fumagalli, F., Muschalik, M., Kolpaczki, P., Hüllermeier, E., Hammer, B. (2024). KernelSHAP-IQ: weighted least square optimization for
  Shapley interactions.** ICML 2024, PMLR 235. arXiv:2405.10852. **[unverified]** here (sections read in
  `docs/lit/paper_exemplars_theory.md` 1.10-1.12 context: uses sums of unanimity models (SOUMs) with analytic interactions as ground
  truth). Relation: SOUMs are the natural synthetic calibration for our threshold / AND lens (planted unanimity games).
- **Muschalik, M., Baniecki, H., Fumagalli, F., Kolpaczki, P., Hammer, B., Hüllermeier, E. (2024). shapiq: Shapley interactions for machine
  learning.** NeurIPS 2024 Datasets and Benchmarks. arXiv:2410.01649. Code https://github.com/mmschlk/shapiq. **[read in part]**
  (sections 1-3). Exact computation of 18 indices (Table 1: Möbius, co-Möbius, SII, BII, k-SII, STII, FSII, FBII, joint SV, chaining II,
  generalised values); for the highest order every SI "yield[s] the Möbius Interaction (MI), or Möbius transform", "the isolated joint
  contribution"; "A positive value indicates synergy, whereas a negative value indicates redundancy of S given T"; benchmark of 11
  applications with pre-computed games; "k-SII is a good default choice". Relation: we can load our exact 2^n tables (`x8_interactions`)
  into shapiq's ExactComputer to obtain every index with a standard implementation, which answers "custom code" objections; the
  co-Möbius transform is the OR (noising-direction) counterpart.
- **Janizek, J. D., Sturmfels, P., Lee, S.-I. (2021). Explaining explanations: axiomatic feature interactions for deep networks.**
  JMLR 22(104), 1-54. arXiv:2002.04138. **[read in full]** in `docs/lit/ig_methods.md` (Integrated Hessians = IG of IG; interactions
  sum to F(x) − F(x′); ReLU replaced by SoftPlus). Relation: the continuous analogue of Marichal & Mathonet eq. (30) for pairs;
  Integrated Hessians over joint unit masks would be the path estimator of the pairwise Shapley-type interaction.
- **Lundstrom, D., Razaviyayn, M. (2023). A unifying framework to the analysis of interaction methods using synergy functions.** ICML
  2023, PMLR 202. arXiv:2305.03100. **[read]** in `docs/lit/ig_methods.md` (IG splits a monomial's synergy in proportion to the
  exponents, Shapley equally; Integrated Hessians spreads to all subsets; Shapley-Taylor top-distributing). Relation: **the boundary of
  Proposition 1**: on the continuous mask game F(m), IG = Aumann-Shapley; for multilinear terms (exponent 1 in each mask) IG equals
  the discrete Shapley value; for a term m_i^p m_j (unit i entering non-linearly) IG over-credits i (share p/(p+1)), which is the
  "early switcher" bias in our paper plan § 7.3.1.
- **Deng, H., Zou, N., Du, M., Chen, W., Feng, G., Yang, Z., Li, Z., Zhang, Q. (2024). Unifying fourteen post-hoc attribution methods with
  Taylor interactions.** IEEE TPAMI 46(7), 4625-4640. arXiv:2303.01506. **[read in part]** (abstract, section 3.4, Table 1). Attribution
  scores of 14 methods = weighted sums of Taylor "independent effects" φ(κ) and "interaction effects" I(κ); "The essential difference
  among the fourteen attribution methods mainly lies in the weights of allocating different effects". Thm 2: Gradient×Input allocates
  only the first-order independent term; Thm 3: Occlusion-1 (remove one variable from the full input = leave-one-out) allocates the
  whole generic independent effect **and every interaction containing i in full**; Thm 7: IG allocates each I(κ) "proportional to the
  degree κ_i"; Thm 9: Shapley gives 1/|S|. Three principles of fair allocation; Shapley, IG and DeepLIFT-Rescale satisfy all. Relation:
  the input-attribution counterpart of our Proposition 1 + corollary; cite for "single-point gradients allocate no interaction effect,
  leave-one-out allocates every interaction in full, IG / Shapley share it". Attribution patching = Gradient×Input on activations
  (Thm 2 row); the single denoising patch (adding one unit to the empty coalition) allocates only i's generic independent effect, no
  interaction (our derivation from their decomposition, by symmetry with Thm 3).
- **Tsang, M., Cheng, D., Liu, Y. (2018). Detecting statistical interactions from neural network weights (NID).** ICLR 2018.
  arXiv:1705.04977. **[unverified]**. Reads interactions off first-layer weights of an MLP. Relation: background only.
- **Tsang, M., Rambhatla, S., Liu, Y. (2020). How does this interaction affect me? Interpretable attribution for feature interactions
  (Archipelago).** NeurIPS 2020. arXiv:2006.10965. **[unverified]**. ArchDetect (pairwise discrete second differences at a baseline and
  the input) + ArchAttribute. Relation: ArchDetect's "δ at two contexts" is exactly synergy at the empty and full coalition, the two
  numbers we report for the sampled Qwen3 / OLMoE games.
- **Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., Lee, S.-I. (2020).
  From local explanations to global understanding with explainable AI for trees.** Nature Machine Intelligence 2, 56-67.
  **[unverified]**. SHAP interaction values = Shapley interaction index for pairs (exact for trees). Relation: the most-cited ML name
  for I_Sh({i,j}).
- **Ghorbani, A., Zou, J. (2020). Neuron Shapley: discovering the responsible neurons.** NeurIPS 2020. arXiv:2002.09815. **[read in
  full]** in `docs/lit/ig_methods.md` (CNN filters; Shapley vs conductance under removal tests; ~4.5×10^7 forward passes). Relation: the
  only earlier IG-family vs Shapley comparison on model components; vision, not transformers, not paired counterfactuals.
- **Held, W., Yang, D. (2023). Shapley head pruning: identifying and removing interference in multilingual transformers.** EACL 2023.
  arXiv:2210.05709. **[abstract]**. Shapley values of attention heads by permutation sampling. Relation: transformer components as
  Shapley players exist; no comparison with gradient or path methods.
- **Ethayarajh, K., Jurafsky, D. (2021). Attention flow is Shapley value explanation.** ACL 2021 (short). arXiv:2105.14652.
  **[unverified]**. Relation: an earlier "X is a Shapley value" identity for transformers (game on the attention graph), background.
- **Murdoch, W. J., Liu, P. J., Yu, B. (2018). Beyond word importance: contextual decomposition to extract interactions from LSTMs.**
  ICLR 2018. arXiv:1801.05453. **[unverified]**; **Hsu, A. R., Zhou, G., Cherapanamjeri, Y., Huang, Y., Odisho, A., Carroll, P. R., Yu, B.
  (2025). Efficient automated circuit discovery in transformers using contextual decomposition (CD-T).** ICLR 2025. arXiv:2407.00886.
  **[unverified]**. Relation: an interaction-aware decomposition used for circuit discovery; not a cooperative-game index.
- **Baniecki, H., Biecek, P., Fumagalli, F. (2026). The metagame of interpretability and meta-attributions.** NeurIPS 2026.
  arXiv:2605.06295. **[read in part]** in `docs/lit/paper_exemplars_theory.md` 1.11 (Shapley interactions and integrated Hessians
  implicitly decompose an attribution into directional meta-attributions; analytic toy table per method). Relation: the closest 2026
  top-venue paper linking Shapley interactions and path (Hessian) attributions in transformers; inputs, not internal units.
- **Enouen, J., Liu, Y. (2025). InstaSHAP: interpretable additive models explain Shapley values instantly.** ICLR 2025. arXiv:2502.14177.
  **[read in part]** in `docs/lit/paper_exemplars_theory.md` 1.12 (Thm 1: "SHAP will succeed on any hypothesis for some hypothesis space
  H if and only if H is completely free of feature interactions"). Relation: the iff statement behind "single patches equal Shapley
  only at additive sites".

### 3.3 The AND-OR interaction line (Quanshi Zhang's group)

- **Ren, J., Li, M., Chen, Q., Deng, H., Zhang, Q. (2023). Defining and quantifying the emergence of sparse concepts in DNNs.** CVPR
  2023. arXiv:2111.06206. **[abstract]**. "the inference score of a DNN can be disentangled into the effects of a few interactive
  concepts", "causal patterns in a sparse, symbolic causal graph"; uses Harsanyi dividends over input variables. Relation: the
  origin of "interactions as concepts"; inputs only.
- **Li, M., Zhang, Q. (2023). Does a neural network really encode symbolic concepts?** ICML 2023, PMLR 202. arXiv:2302.13080.
  **[abstract]**. Trustworthiness of interaction concepts (sparsity, transferability across samples and models, discrimination);
  introduces the AND-OR decomposition used later. Relation: background.
- **Ren, Q., Gao, J., Shen, W., Zhang, Q. (2024). Where we have arrived in proving the emergence of sparse interaction primitives in DNNs.**
  ICLR 2024. arXiv:2305.01939. **[read in part]** (abstract, section 1, LLM figure). Proof that under three conditions ("The high-order
  derivatives of the network output with respect to the input variables are all zero", monotone confidence under occlusion, no
  significant degradation on occluded samples) a DNN "will only encode a relatively small number of sparse interactions between input
  variables"; experiments on OPT-1.3B, LLaMA-7B, Aquila-7B. Relation: their sparsity condition (i) fails exactly at a threshold site: a
  k-of-n game has non-zero Harsanyi dividends at every order from k to n (section 1.3), so a threshold site predicts a dense spectrum over
  large coalitions (the spectra of our Qwen3 / Mixtral-8x22B sites are not computed yet; plan item "Harsanyi spectrum of each measured
  site"); we can cite them for "sparse interactions are typical" and test whether the early site is the exception at the unit level.
- **Chen, L., Lou, S., Huang, B., Zhang, Q. (2024). Defining and extracting generalizable interaction primitives from DNNs.** ICLR 2024.
  arXiv:2401.16318. **[read in part]** (section 2). Verbatim definitions: AND interaction = Harsanyi dividend "I_and(S|x) := Σ_{T⊆S}
  (−1)^{|S|−|T|} v(x_T)" (eq. 1), OR interaction "I_or(S|x) := − Σ_{T⊆S} (−1)^{|S|−|T|} v(x_{N\T})" (eq. 2); "an OR interaction can be
  regarded as a specific AND interaction, if we inverse the definition of the masked state and the unmasked state of an input
  variable"; universal matching theorem (Thm 1-2: v(x_T) = Σ_{S⊆T} I_and(S|x_T) + Σ_{S∩T≠∅} I_or(S|x_T)); models BERT, LLaMA, OPT-1.3B.
  Relation: in a paired-counterfactual game the denoising game (clean units on a corrupted run) and the noising game (corrupted units on
  a clean run) are each other's "inverted masking"; the AND interactions of one are the OR interactions of the other. This is the formal
  version of Heimersheim & Nanda's AND / OR example and Chen et al. 2025's gates; cite next to them.
- **Zhou, H., Zhang, H., Deng, H., Liu, D., Shen, W., Chan, S.-H., Zhang, Q. (2024). Explaining generalization power of a DNN using
  interactions.** NeurIPS 2024. arXiv:2302.13091. **[unverified]**. High-order interactions generalise worse than low-order ones.
- **Lou, S., Chen, Y., Liang, X., Lin, L., Zhang, Q. (2024). Quantifying in-context reasoning effects and memorization effects in LLMs.**
  arXiv:2405.11880. **[unverified]**. AND-OR interactions between input tokens of LLMs used to separate memorisation from in-context
  reasoning. Relation: AND-OR in LLMs is applied to INPUT tokens; no paper of this line was found that defines the players as
  internal units (neurons, heads, experts) of a transformer.
- Later LLM applications found by search (2026 identifiers, not opened): "Cross-LLM consistency in inference: evidence from shared
  interactions" (arXiv 2606.08129) and "Evaluating and explaining prompt sensitivity of LLMs using interactions" (arXiv 2608.18539).
  **[unverified]**. Both use input-token AND-OR interactions.

### 3.4 Path methods vs Shapley: the boundary theorem

- **Sun, Y., Sundararajan, M. (2011). Axiomatic attribution for multilinear functions.** Proc. 12th ACM Conference on Electronic
  Commerce (EC '11), 177-178 (extended abstract); full version arXiv:1102.0989. **[read in part]** (abstract, section 1, Thms 4.1 and
  4.4). **Thm 4.1**: "If f is the sum of a multilinear function and an additively separable function, then the Aumann-Shapley
  (Definition 1.4) and Shapley-Shubik (Definition 1.5) attribution methods agree for f." **Thm 4.4**: "If the Aumann-Shapley and
  Shapley-Shubik attribution methods agree for some cost function f, then f is the sum of a multilinear function and an additively
  separable function." Ex. 4.2: for f = r1 r2 with r = 0 "both methods correspond to an equal split". Also: "every path method (a
  continuous concept) is equivalent to some value-variant random order method (a combinatorial concept) for a multilinear characteristic
  function". Relation: **this is the exact boundary of Proposition 1.** Define F(m), m ∈ [0,1]^n, as the network with unit i's
  activation interpolated m_i·clean + (1 − m_i)·corrupt. IG over the joint masks (straight line from m = 0 to m = 1) is the
  Aumann-Shapley value of F; the Shapley value of the corner game v(S) = F(1_S) is Shapley-Shubik. They agree for every pair of
  endpoints iff F is multilinear + additive in m, i.e. iff ∂²F/∂m_i² = 0 everywhere (no unit enters its own effect non-linearly).
  Lundstrom & Razaviyayn 2023 give the quantitative version (IG splits a monomial m_i^p m_j in proportion p : 1). Owen's Theorem 5 is
  the special case "F equals the multilinear extension of v". Cite Sun & Sundararajan (with Owen 1972) rather than re-proving.
- **Sundararajan, M., Najmi, A. (2020). The many Shapley values for model explanation.** ICML 2020. arXiv:1908.08474. **[abstract]**
  in `docs/lit/ig_methods.md` (Baseline Shapley BShap; IG as "another extension of Shapley value to the continuous setting"). Relation:
  our game is BShap with the corrupted run as baseline and the clean run as explicand, over units instead of features.
- **Ancona, M., Öztireli, C., Gross, M. (2019). Explaining deep neural networks with a polynomial time algorithm for Shapley values
  approximation (DASP).** ICML 2019, PMLR 97. arXiv:1903.10992. **[read in part]** (section 3). "Integrated Gradients ... can be shown to
  compute Aumann-Shapley values (Aumann & Shapley, 1974), an extension of Shapley values for infinite games where each individual
  player has a negligible contribution. While this method has better theoretical properties, it is not yet clear how well these
  assumptions apply to real scenarios where the number of input features is limited"; Prop. 2: Shapley values are the only attribution
  satisfying completeness, null player, symmetry, linearity, continuity (from Sun & Sundararajan 2011). Relation: the reviewer-anticipated
  "IG vs Shapley is known" citation; it states the gap (finite players) that the multilinearity condition closes. Note: Ancona et al.
  do NOT state Owen's diagonal formula; the explicit Owen statement in the ML literature is in Sundararajan, Dhamdhere & Agarwal 2020
  (§ 3.1), Okhrati & Lipani 2021, and the shapiq / SHAP-IQ background.
- **Lundstrom, D., Huang, T., Razaviyayn, M. (2022). A rigorous study of integrated gradients method and extensions to internal neuron
  attributions.** ICML 2022, PMLR 162. arXiv:2202.11912. **[unverified]**. Relation: internal-neuron IG (conductance-type) axioms;
  background for "IG over the activations".
- **Dhamdhere, K., Sundararajan, M., Yan, Q. (2019). How important is a neuron? (conductance).** ICLR 2019. arXiv:1805.12233.
  **[unverified]** here (cited as conductance in `docs/lit/ig_methods.md`). Relation: our "path-integral form" of input IG.

### 3.5 Mechanistic interpretability: joint effects, AND / OR, redundancy, self-repair

- **Heimersheim, S., Nanda, N. (2024). How to use and interpret activation patching.** arXiv:2404.15255. **[read in part]** (sections
  2.3-2.5). § 2.3: denoising = "which activations were sufficient to restore", noising = "which activations were necessary";
  "these two directions can be very different, and are not just symmetric mirrors". **§ 2.4 "Example: AND gate vs OR gate"**
  (hypothetical): for C = A AND B, "Denoising either A or B has no effect on the output ... Denoising found only one of the circuit
  components", noising finds all; for C = A OR B the reverse. "These AND and OR structures can appear in real-world transformers as
  serial-dependent components (e.g. a later attention head depending on an earlier one) or parallel components (such as redundant
  backup attention heads)." Relation: the standard mech-interp citation for "single denoising patches miss AND". It is a thought
  example with two players; our sites are measured n-player games where the AND structure is a threshold over 6-28 experts and where
  even noising (leave-one-out) can be blind (Qwen3 28-unit game: leave-one-out sum −0.04 to +0.16).
- **Chen, Zhu, Yang, Wang (2025). Rethinking circuit completeness in language models: AND, OR, and ADDER gates.** NeurIPS 2025 (poster).
  arXiv:2505.10039. **[read in full]** in `docs/lit/circuit_evaluation.md` (sections 1-3) and `docs/lit/paper_exemplars_theory.md` 1.2.
  Def. 1 (gates as receiver-node logic), Fig. 1 (empirical check: ΔKL when removing 1 vs 2 edges), Corollary 1 (minimal faithful set =
  all AND + ADDER edges + one edge per OR gate; minimal complete set = all OR + ADDER + one edge per AND gate). Relation: the edge-level,
  two-input version of our unit-level coalition lens; their gates are the |T| = 2 unanimity game (AND), its dual (OR) and the additive game
  (ADDER). Observation 2 of our plan restates Corollary 1 in Harsanyi form.
- **Mueller, A. (2024). Missed causes and ambiguous effects: counterfactuals pose challenges for interpreting neural networks.** ICML 2024
  Workshop on Mechanistic Interpretability (per acknowledgements); arXiv:2407.04690. **[read in part]** (abstract, sections 4-5).
  "(i) counterfactual theories do not effectively capture multiple independently sufficient causes of the same effect, which leads us to
  miss certain causes entirely"; § 4 "Redundant causes are systematically missed": overdetermination (Hall's rock throwers) and
  preemption (backup heads, hydra effect); "If one does not test all possible combinations of model components, then one is not guaranteed
  to recall the full mechanism"; "some type of search over sets of components—rather than individual components—may be necessary";
  § 5: "simultaneous overdetermination has not yet been attested in large language models"; "when multiple causes trigger the same effect
  in a neural network, it will often be additive, rather than truly redundant". Relation: the clearest prior statement of the problem in
  the counterfactual (OR / overdetermination) direction. Our sites supply LLM evidence of exactly this kind: in the 28-unit Qwen3 game
  every unit is redundant at the full coalition (leave-one-out ≈ 0, overdetermination) and useless at the empty one (AND); a
  threshold game is overdetermined and conjunctive at once. Cite as the conceptual precursor; claim only the exact, many-unit measurement (see 1.2).
- **Vaidyanathan, S., Arbour, D., Mueller, A., Niekum, S., Jensen, D. (2026). The curse of multiple mediators: hidden interaction effects in
  activation patching.** NeurIPS 2026. arXiv:2606.27510. **[read in part]** (abstract, sections 3-4, App. C). NIE = path-specific effect +
  INT; Prop. 3.1 (noising and denoising "are not symmetrical operations"); Prop. 3.2 (INT as curvature; negligible when locally affine);
  **Thm 4.1**: Y(∅) − Y(C) = Σ_{M∈C} NIE(M) + Σ_{T⊆C,|T|≥2} xINT(T) with "xINT(T) = − Σ_{R⊆T} (−1)^{|T|−|R|} Y(R)" (this is the Möbius
  transform / Harsanyi dividend of the noising game, without the name; no game-theory citation in the paper); App. C: early MLPs of the
  GPT-2 Greater-Than circuit, "ablating MLP1 alone lowers the logit difference by 0.374 and MLP2 alone by 0.517, but ablating both lowers it
  by 1.107"; abstract: INT signals "when greedy NIE-based component ranking will miss mechanisms only discoverable through combinatorial
  search". Relation: the closest theory paper. Their xINT = our Harsanyi dividends; their Greater-Than result is a dense early-MLP coalition
  in the noising direction. We add: the cooperative-game name (so Shapley / Banzhaf / interaction indices and their axioms come for free),
  the denoising direction, exact all-subset games at expert level, and the method comparison (which cheap selector recovers the
  interaction-aware allocation).
- **Vaidyanathan, S., Urbaniak, R., Bunnapradist, E., Naim, M., Waxman, D. (2026). Slaying the hydra: interaction-aware circuit discovery in
  language models.** arXiv:2610.04017 (v2). **[read in part]** (sections 1-3, results, App. A, G). WISE estimands averaging set effects over
  random sets with witness pinning; JuntaLearner; "Without witnesses and with every set size weighted equally, this contrast ranks
  components by their Shapley values in expectation"; "Sampled Shapley values do not improve net and cost far more"; "On Qwen3, signed
  EAP-IG matches the strongest methods on kill for four of five tasks". Relation: a set-level, interaction-aware competitor at head level
  (GPT-2, Qwen3-1.7B, Llama-3.1-8B); no exact games, no MoE.
- **Kadu, A., Kalyanasundaram, A., Krishnan, A. (2026). What can activation patching actually establish? Reachable-state geometry and the
  limits of mechanistic evidence.** NeurIPS 2026 Workshop TAE (poster); arXiv:2611.39166. **[read in part]** (abstract). Single-site patching
  "misses 30.0% of the dimensions of the cubic hypothesis class with two sites and 71.4% with five" on affine connections; the predicted
  interaction "was over ten times more visible, in mean square, under joint patching ... than under single-site patching in 171/185 runs"
  (GPT-2 small, Qwen3-8B, Qwen3.5-9B); four-point transport contrast. Relation: independent 2026 evidence that single-site patching is blind
  to interactions that joint patching sees; no cooperative-game indices.
- **Kramár, J., Lieberum, T., Shah, R., Nanda, N. (2024). AtP*: an efficient and scalable method for localizing LLM behaviour to components.**
  arXiv:2403.00745. **[read in part]** (sections 2-3, 5.1). Ground truth = single-node activation patching c(n) (Eq. 1); false negatives
  from attention saturation and from cancellation of direct and indirect effects; the subsampling estimator "is unbiased if there are no
  interaction effects". Relation: AtP* takes single-node patching as the gold standard; our coalition sites are where that gold standard is
  itself blind, which is separate from saturation (paper plan § 7.2).
- **McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., Legg, S. (2023). The hydra effect: emergent self-repair in language model computations.**
  arXiv:2307.15771. **[abstract]**. "ablations of one attention layer of a language model cause another layer to compensate"; late MLPs
  "downregulate the maximum-likelihood token". Relation: OR-type (preemptive) redundancy between components.
- **Rushing, C., Nanda, N. (2024). Explorations of self-repair in language models.** ICML 2024, PMLR 235. arXiv:2402.15390. **[abstract]**.
  Self-repair across model families on the full distribution, "imperfect" and "noisy"; mechanisms: final LayerNorm scaling and "sparse sets
  of neurons implementing Anti-Erasure". Relation: OR / compensation; noising-direction blindness.
- **Wang, K., Variengien, A., Conmy, A., Shlegeris, B., Steinhardt, J. (2023). Interpretability in the wild: a circuit for indirect object
  identification in GPT-2 small.** ICLR 2023. arXiv:2211.00593. **[unverified]** here (backup name movers; MLP0 knockout in App. J, see
  `docs/lit/early_experts.md`). Relation: canonical OR (backup) example.
- **Gong, Z., Lu, H., Wang, T., et al. (2026). Conditional co-ablation: recovering self-repair backups in transformer circuits.** arXiv:2607.01940. **[abstract]**
  in `docs/lit/ig_methods.md`. Relation: OR / backup blind spot of single-state attributions.
- **Li, M., Janson, L. (2024). Optimal ablation for interpretability.** NeurIPS 2024. arXiv:2409.09951. **[unverified]**. Relation: the
  choice of "absent" state changes the game (counterfactual vs mean vs optimal); our players' absent state is the corrupted run.
- **Zhang, F., Nanda, N. (2024). Towards best practices of activation patching in language models: metrics and methods.** ICLR 2024.
  arXiv:2309.16042. **[read]** in `docs/lit/circuit_evaluation.md` (sliding windows capture joint effects "which no individual layer can
  single-handedly achieve"). Relation: an early empirical note that windows (coalitions of layers) see what single layers do not.
- **Nanda, N., Rajamanoharan, S., Kramár, J., Shah, R. (2023). Fact finding: attempting to reverse-engineer factual recall on the neuron
  level (posts 1-5).** AI Alignment Forum / LessWrong, Dec 2023. **[read in part]** (posts 1 and 3 through fetch summaries with verbatim
  quotes). Post 1: the lookup "was not localisable to specific neurons or even a single layer"; early MLPs as a "multi-token embedding";
  "fallen short of the main goal of a mechanistic understanding of computation in superposition". Post 3: "this is a lookup table where each
  entry is a Boolean AND on the raw tokens producing an attribute"; "We expect it to involve the non-linearities somehow to implement an
  AND"; "each neuron fire[s] for many athletes, and each athlete having many lookup neurons" (superposition); "ablating individual neurons
  is somewhat hard to reason about". Relation: the closest dense precedent for a distributed early site that performs an AND over tokens;
  they did not compute coalition games over neurons. Our early sites are the unit-level picture of such a lookup.
- **Gurnee, W., Nanda, N., Pauly, M., Harvey, K., Troitskii, D., Bertsimas, D. (2023). Finding neurons in a haystack: case studies with
  sparse probing.** TMLR 2023. arXiv:2305.01610. **[abstract]**. "early layers make use of sparse combinations of neurons to represent many
  features in superposition". Relation: distributed early features are expected; a coalition site is their causal counterpart.
- **Elhage, N., Hume, T., Olsson, C., et al. (2022). Toy models of superposition.** Transformer Circuits Thread. **[unverified]**.
  Relation: background for why features are spread over many units.
- **Geiger, A., Wu, Z., Potts, C., Icard, T., Goodman, N. (2024). Finding alignments between interpretable causal variables and distributed
  neural representations (DAS).** CLeaR 2024, PMLR 236. arXiv:2303.02536. **[unverified]**. Relation: an alternative remedy (search for a
  distributed direction instead of units); orthogonal to the unit-level game.
- **Chughtai, B., Cooney, A., Nanda, N. (2024). Summing up the facts: additive mechanisms behind factual recall in LLMs.** NeurIPS 2023
  ATTRIB workshop; arXiv:2402.07321. **[abstract]**. Factual recall sums "multiple independent contributions" that are "constructively
  interfering on the correct attribute". Relation: the dense precedent for our finding that late answer-writing experts interact additively
  (pairwise interactions ≈ 0): late sites are ADDER / additive games, early sites are not.
- **Ameisen, E., Lindsey, J., Pearce, A., Gurnee, W., Turner, N. L., Chen, B., Citro, C., Abrahams, D., Carter, S., Hosmer, B., et al. (2025).
  Circuit tracing: revealing computational graphs in language models.** Transformer Circuits Thread. **[read in part]** per
  `docs/lit/relp_rules.md` ("we freeze attention patterns and normalization denominators"; transcoders make feature-feature interactions
  linear). Relation: attribution graphs are linear by construction once frozen, so they cannot represent a threshold among their nodes
  except through the frozen nonlinearity at the evaluated point; the same single-point limitation as RelP.
- **Zhang & Wang (2026). When attribution patching lies.** NeurIPS 2026. arXiv:2606.09899. **[read]** per `docs/paper_storyline_icml2027.md`
  § 7.2 (attribution-patching error from the downstream network, largest at layer 0, dense models). Relation: same layer-0 miss; we explain
  it as a coalition effect shared by exact single patches.

### 3.6 MoE: co-activation, combinatorics, coalition-aware expert scores

- **Muennighoff, N., et al. (2025). OLMoE: open mixture-of-experts language models.** ICLR 2025. arXiv:2409.02060. **[read in part]**
  (section 5.2). Eq. (6): "Expert co-activation(E_i, E_j) = N_{E_i,E_j} / N_{E_i}" (a conditional frequency, asymmetric); "there is no
  strong co-activation among experts in one layer, with only few exceptions". Relation: the standard MoE co-routing statistic; it is a
  conditional probability, not a mutual information, and carries no causal content.
- **Dai, D., et al. (2024). DeepSeekMoE: towards ultimate expert specialization in mixture-of-experts language models.** ACL 2024.
  arXiv:2401.06066. **[read in part]** (section 3.1). Top-2 of 16 "can yield 120 possible combinations"; top-8 of 64 "can yield 4,426,165,368
  potential combinations"; "the fine-grained expert segmentation strategy substantially enhances the combinatorial flexibility of activated
  experts". Relation: the design argument assumes that knowledge is carried by combinations of fine-grained experts. Our Qwen3 (top-8 of
  128) early site is a near-unanimity coalition of about eight experts spread over layers 0-2 (most in layer 0), whereas coarse top-2
  Mixtral-8x7B has one carrying expert (L0E002). This is consistent with the combinatorial argument but not a direct test of it (the
  argument concerns the k experts of one layer); a within-layer sub-game would make it one.
- **Zhang, Z., Lin, Y., Liu, Z., Li, P., Sun, M., Zhou, J. (2022). MoEfication: transformer feed-forward layers are mixtures of experts.**
  Findings of ACL 2022. arXiv:2110.01786. **[read in part]** per `docs/lit/moe_specialisation.md` (sections 3-4). FFN neurons grouped into
  experts by co-activation (graph partitioning). Relation: co-activation as the grouping principle in dense-to-MoE conversion.
- **Li, P., Zhang, Z., Yadav, P., Sung, Y.-L., Cheng, Y., Bansal, M., Chen, T. (2024). Merge, then compress: demystify efficient SMoE with
  hints from its routing policy (MC-SMoE).** ICLR 2024. arXiv:2310.01334. **[abstract]**. M-SMoE "leverages routing statistics to guide
  expert merging"; "dominant experts and their 'group members'". Relation: routing statistics as a proxy for functional similarity.
- **Lu, X., Liu, Q., Xu, Y., Zhou, A., Huang, S., Zhang, B., Yan, J., Li, H. (2024). Not all experts are equal: efficient expert pruning and
  skipping for mixture-of-experts LLMs (NAEE).** ACL 2024. arXiv:2402.14800. **[read in part]** (section 3.2). "we enumerate expert
  combinations based on the preset parameter r"; "The expert subset corresponding to the minimum reconstruction loss is retained" (Eq. 3;
  Mixtral, C(8, 6) = 28 subsets per layer). Relation: exhaustive expert-subset evaluation in Mixtral exists, for pruning (layer-output
  reconstruction), not for attribution.
- **Huang, W., Zhang, Y., Zheng, X., Chao, F., Ji, R., Cao, L. (2025). Discovering important experts for mixture-of-experts models pruning
  through a theoretical perspective (Shapley-MoE).** NeurIPS 2025 (poster). **[abstract]** (NeurIPS virtual page). Expert pruning by Monte
  Carlo Shapley values with early truncation and router-guided importance sampling; Qwen2-57B-A14B: 25 % of experts removed, perplexity
  +0.92, >96.4 % zero-shot accuracy retained. Relation: Shapley over experts exists for pruning (global, per layer); not paired counterfactual
  attribution, no comparison with single-expert patching or gradients.
- **Zhang, Y. (2026). SHAPE: coalition-aware expert pruning for sparse mixture-of-experts LLMs.** arXiv:2606.09886. **[abstract]**. Routing
  traces as an empirical cooperative game; "Shapley-style attribution over observed top-k coalitions"; keeps the minimal subset covering an
  α fraction of non-negative Shapley mass (Qwen3-30B-A3B, GPT-OSS-20B, DeepSeek-V2-Lite). Relation: "MoE inference is inherently coalitional"
  is now a stated premise in MoE pruning; the game there is observational (routing co-occurrence), ours interventional.
- **Tseng, A. M., Kaul, P., Zancato, L., Xia, W., Soatto, S. (2026). Higher-order pruning of experts in mixture-of-experts language models
  (HOPE).** arXiv:2609.18916 (v3). **[read in part]** (section 3; also `docs/lit/moe_specialisation.md`). A second-order bound with pairwise
  term "F_{i,j} = (1/N) Σ_{x∈X_{i,j}} g_i(x) g_j(x) ‖f_i(x)‖₂ ‖f_j(x)‖₂, where X_{i,j} = {x : i, j ∈ T(x)}" (co-selected tokens only); REAP is
  the first-order special case. Relation: an explicit "co-routing magnitude = pairwise interaction" assumption (an upper bound, not a
  measured joint-removal effect); our planned test (does co-routing predict causal synergy?) checks exactly this assumption.
- **Wang, Y., Xu, Y., Shen, N., Su, J., Huang, J., Zhu, Z. (2026). The illusion of specialization: unveiling the domain-invariant "standing
  committee" in mixture-of-experts models.** ACL 2026. arXiv:2601.03425. **[abstract]**. A compact group of routed experts takes most of the
  routing mass across domains (OLMoE, Qwen3-30B-A3B, DeepSeek-V2-Lite); suppressing its routing weights hurts MMLU. Relation: group-level
  routing statistics; the group is defined by routing mass, not by joint causal effect.
- **Tang, Y., Tang, Y., Zhang, N., Chen, M., Li, Y. (2025/2026). Unveiling hidden collaboration within mixture-of-experts in large language
  models / Specialization through collaboration: understanding expert interaction in mixture-of-expert large language models.** arXiv
  2504.12359; EACL 2026 (Long), 2326-2339 (link between the two versions [unverified], see `docs/lit/moe_mechanisms_align.md`). **[read in
  full]** (arXiv version) per `docs/lit/moe_specialisation.md`. Co-activation groups across layers by sparse dictionary learning; pruning.
  Relation: co-activation groups, observational. Cross-layer co-routing is strong (ExFlow 2401.08383, MoETuner 2502.06643; summarised in
  `docs/lit/moe_mechanisms_align.md` finding 9), within-layer co-activation weak (OLMoE).
- **Tian, H., Xu, B., Li, S. (2026). Beyond geometric complementarity: coherent overlap in sparse mixture-of-experts routing.** arXiv:2607.28308.
  **[abstract]**. Co-selected experts' subspaces overlap, yet adding later experts improves next-token prediction in 24 of 39 frozen-route
  comparisons ("coherent overlap"). Relation: functional value of co-selected expert sets, measured by add-in interventions.
- **Engmann et al. (2026). From observation to intervention: a causal audit of expert importance in mixture-of-experts models.** arXiv
  2606.10703 (non-archival workshop). Covered in `docs/lit/moe_attribution_novelty.md`; "no observational metric predicts causal expert
  importance". Relation: the single-expert version of our co-routing-vs-causal-synergy question.
- **FLAME-MoE (Kang et al. 2025, arXiv:2505.20225).** **[unverified]** (search summary): adopts OLMoE's conditional co-activation score and
  reports sparse co-activation rising with depth. Relation: background statistic.
- **No paper found** that measures, for pairs of experts, (a) mutual information of their routing indicators, (b) the interventional
  pairwise interaction (joint vs single patches), and relates (a) to (b). Searches: co-activation / co-occurrence / mutual information /
  joint knockout / pairwise interaction with MoE terms (2026-12-13).

### 3.7 Information-theoretic pairwise statistics: synergy and redundancy

- **McGill, W. J. (1954). Multivariate information transmission.** Psychometrika 19(2), 97-116. **[unverified]**. Interaction information.
- **Bell, A. J. (2003). The co-information lattice.** Proc. 4th Int. Symposium on Independent Component Analysis and Blind Signal Separation
  (ICA 2003), 921-926. **[unverified]**. Co-information as the Möbius inversion of (signed) entropy over the subset lattice. Relation: the
  information-theoretic twin of the Harsanyi dividend: both are Möbius transforms on the Boolean lattice, of different set functions
  (joint entropy of an observational distribution vs the interventional value v(S)).
- **Williams, P. L., Beer, R. D. (2010). Nonnegative decomposition of multivariate information.** arXiv:1004.2515. **[read in part]**
  (abstract, sections I-II). Interaction information (McGill; "also known as multiple mutual information, co-information, and synergy")
  "suffers from the problem that it is sometimes negative"; redundancy I_min "as the minimum information that any source provides about
  each possible outcome of the variable, averaged over all possible outcomes"; a redundancy lattice and partial information atoms; "the
  negativity of interaction information can be explained by its confounding of redundancy and synergy"; XOR as the canonical synergy.
  Relation: for two experts R1, R2 and a label Y (e.g. singular vs plural), I(Y; R1, R2) − I(Y; R1) − I(Y; R2) = Syn − Rdn (whole-minus-sum).
  The interventional analogue is the pair synergy at the empty coalition, Δ_{ij} v(∅) = v(ij) − v(i) − v(j) + v(∅).
- **Bertschinger, N., Rauh, J., Olbrich, E., Jost, J., Ay, N. (2014). Quantifying unique information.** Entropy 16(4), 2161-2183.
  **[unverified]** (BROJA PID). **Harder, M., Salge, C., Polani, D. (2013). Bivariate measure of redundant information.** Phys. Rev. E 87,
  012130. **[unverified]**. **Ince, R. A. A. (2017). Measuring multivariate redundant information with pointwise common change in surprisal.**
  Entropy 19(7), 318. **[unverified]**. Relation: the competing redundancy functions; any expert-pair PID must state which one (MMI is the
  usual default for Gaussian estimates, BROJA for discrete).
- **Timme, N., Alford, W., Flecker, B., Beggs, J. M. (2014). Synergy, redundancy, and multivariate information measures: an
  experimentalist's perspective.** Journal of Computational Neuroscience 36(2), 119-140. **[unverified]**. Review of measures.
- **Rosas, F. E., Mediano, P. A. M., Gastpar, M., Jensen, H. J. (2019). Quantifying high-order interdependencies via multivariate extensions of
  the mutual information (O-information).** Physical Review E 100, 032305. **[unverified]**. Relation: a tractable sign (redundancy- vs
  synergy-dominated) for many variables, e.g. the 8-28 early-site experts' routing indicators.
- **Luppi, A. I., Mediano, P. A. M., Rosas, F. E., et al. (2022). A synergistic core for human brain evolution and cognition.** Nature
  Neuroscience 25, 771-782. **[unverified]**. Synergy-dominated association cortex vs redundant sensorimotor periphery (ΦID).
- **Urbina-Rodriguez, P., Fountas, Z., Rosas, F. E., Wang, J., Luppi, A. I., Bou-Ammar, H., Shanahan, M., Mediano, P. A. M. (2026). A brain-like
  synergistic core in LLMs drives behaviour and learning.** arXiv:2601.06851. **[read in part]** (abstract, methods). ΦID on pairs of time
  series of the L2 norm of each head's (or, for DeepSeek-V2-Lite, each expert's) output over 100 generated tokens; persistent synergy
  (Syn→Syn) and redundancy (Red→Red) after Luppi et al.; "areas in middle layers exhibit synergistic processing while early and late layers
  rely on redundancy"; absent at random initialisation; ablating (Gaussian noise into the expert's parameters) in synergy order causes larger
  KL changes than random order; RL fine-tuning of synergistic components helps more. Relation: **the only work found that computes pairwise
  synergy / redundancy between MoE experts.** It is observational (no target label; norms over time), and it reports early layers as
  REDUNDANT, whereas our interventional games find the early site SYNERGISTIC (AND / threshold) in Qwen3-30B-A3B and Mixtral-8x22B. The two
  notions measure different things; this is the clearest published reason to compute both on the same experts and to state that they can
  disagree.
- **Zhang, J., Shen, Z., Dong, X., Xiong, G. (2026). The composition band: where language models turn context into abstraction.** arXiv
  2603.29735. **[abstract]**. "Probes and activation patching ask where a known variable is stored, and they cannot tell information that
  several components create jointly from information they merely share"; ΦID between attention-head pairs; synergy dominates a mid-depth
  band, absent under randomised time, tokens or weights. Relation: claims patching cannot see joint information; our all-subset patching does
  see joint causal effects, so the claim holds for single-site patching only.
- **Riedl, C., Rosas, F. E. (2026). Claims of emergence in AI should be grounded in information decomposition.** arXiv:2610.28479.
  **[read in part]** (abstract, section 5, reporting table). "a system's behavior is emergent only if it carries synergistic information
  about task-relevant outcomes"; reporting table: "Observational synergy ≠ interventional synergy; correlational PID alone does not license a
  causal reading"; LLM-circuit pairwise synergy is "Blind to high-order; needs null; add ablation for causal claims"; plug-in MI "is
  positively biased and inflates synergy". Relation: a 2026 position paper that already states the distinction we want to test; cite it
  when motivating the comparison of co-routing / label PID with interventional interactions, and follow its reporting rules (nulls,
  bias correction).
- **Jansma, A. (2025). Decomposing interventional causality into synergistic, redundant, and unique components.** NeurIPS 2025.
  arXiv:2501.11447. **[read in part]** (abstract, sections 1-2, 4.4, discussion). Decomposes an interventional causal-power measure by Möbius
  inversion over the PID redundancy lattice; "a proper causal decomposition must be interventional in nature"; Shapley values are "closely
  related to the decomposition presented here ... but fail to disentangle unique, redundant, and synergistic contributions"; "exerting the
  synergistic causal power of a set of variables necessitates a joint intervention"; example on input words of a DistilBERT sentiment model;
  suggests intervening on LLM computational graphs as future work. Relation: the interventional-PID bridge; the PID lattice is finer than the
  Harsanyi (Boolean-lattice) decomposition, which cannot separate redundancy from synergy inside one coalition. Possible extension, not a
  requirement.
- **Martínez-Sánchez, Á., Arranz, G., Lozano-Durán, A. (2024). Decomposing causality into its synergistic, unique, and redundant components
  (SURD).** Nature Communications 15, 9296. **[abstract]**. Observational (information-theoretic) "causality" decomposition from time series.
  Relation: criticised by Jansma 2025 as observational.
- **Jansma, A. (2023). Higher-order interactions and their duals reveal synergy and logical dependence beyond Shannon-information.** Entropy
  25(4), 648. arXiv:2205.04440. **[abstract]**. Model-free interactions = Möbius inversion of surprisal on a Boolean algebra; they and their
  order-dual separate all six two-input logic gates. Relation: the AND / OR (dual) structure on the information side.
- **Jansma, A., Mediano, P. A. M., Rosas, F. E. (2025). The fast Möbius transform: an algebraic approach to information decomposition.**
  Physical Review Research 7(3), 033049. **[unverified]** (cited by Riedl & Rosas and Jansma 2025). Relation: computational tool for PID atoms;
  the Boolean-lattice fast Möbius transform is what our 2^n Harsanyi computation uses.
- **Bouchaffra, D. (2026). A game theoretic free energy analysis of higher order synergy in attention heads of large language models.** arXiv
  2605.09515 (submitted to Neural Networks). **[abstract]**. Harsanyi dividends of a coalition "free energy" that reduces to the joint entropy of
  discretised head outputs; pairwise dividends = mutual information, triple dividends = interaction information, "consistently negative"
  (redundancy) in BERT, GPT-2, Llama. Relation: an observational (entropy) Harsanyi decomposition over heads, the information-side mirror of
  ours.
- **Tax, T. M. S., Mediano, P. A. M., Shanahan, M. (2017). The partial information decomposition of generative neural network models.**
  Entropy 19(9), 474. **[unverified]**; **Ehrlich, D. A., Schneider, A. C., Priesemann, V., Wibral, M., Makkeh, A. (2023). A measure of the
  complexity of neural representations based on partial information decomposition.** TMLR. **[unverified]**; **Liang, P. P., et al. (2023).
  Quantifying & modeling multimodal interactions: an information decomposition framework.** NeurIPS 2023. **[unverified]**. Relation: PID
  applied to neural networks before LLMs.
- **Ay, N., Polani, D. (2008). Information flows in causal networks.** Advances in Complex Systems 11(1), 17-41. **[unverified]**. Relation:
  the classical argument that observational (mutual-information) dependence and interventional "information flow" differ.

## 4. BibTeX

Keys reuse those of `docs/lit/references.bib` and the other topic files where the work is already there (marked "existing key").
Venue strings for 2026 preprints are as stated on arXiv on 2026-12-13.

```bibtex
% ---- 3.1 cooperative game theory ----
@incollection{shapley1953value,
  title={A Value for n-Person Games}, author={Shapley, Lloyd S.},
  booktitle={Contributions to the Theory of Games II}, editor={Kuhn, Harold W. and Tucker, Albert W.},
  series={Annals of Mathematics Studies}, volume={28}, pages={307--317}, publisher={Princeton University Press}, year={1953}
}
@article{harsanyi1963simplified,
  title={A Simplified Bargaining Model for the n-Person Cooperative Game}, author={Harsanyi, John C.},
  journal={International Economic Review}, volume={4}, number={2}, pages={194--220}, year={1963}, note={Not opened}
}
@article{banzhaf1965weighted,
  title={Weighted Voting Doesn't Work: A Mathematical Analysis}, author={Banzhaf, John F., III},
  journal={Rutgers Law Review}, volume={19}, pages={317--343}, year={1965}, note={Not opened}
}
@article{owen1972multilinear,
  title={Multilinear Extensions of Games}, author={Owen, Guillermo},
  journal={Management Science}, volume={18}, number={5, Part 2}, pages={P64--P79}, year={1972},
  note={Theorem 5 = diagonal formula for the Shapley value (as cited by Sundararajan et al. 2020); not opened}
}
@article{owen1975banzhaf,
  title={Multilinear Extensions and the {Banzhaf} Value}, author={Owen, Guillermo},
  journal={Naval Research Logistics Quarterly}, volume={22}, number={4}, pages={741--750}, year={1975}, note={Not opened}
}
@incollection{owen1988multilinear,
  title={Multilinear Extensions of Games}, author={Owen, Guillermo},
  booktitle={The Shapley Value: Essays in Honor of Lloyd S. Shapley}, editor={Roth, Alvin E.}, pages={139--151},
  publisher={Cambridge University Press}, year={1988}, note={Not opened}
}
@article{shapley1954method,
  title={A Method for Evaluating the Distribution of Power in a Committee System}, author={Shapley, Lloyd S. and Shubik, Martin},
  journal={American Political Science Review}, volume={48}, number={3}, pages={787--792}, year={1954}, note={Not opened}
}
@article{dubey1979banzhaf,
  title={Mathematical Properties of the {Banzhaf} Power Index}, author={Dubey, Pradeep and Shapley, Lloyd S.},
  journal={Mathematics of Operations Research}, volume={4}, number={2}, pages={99--131}, year={1979}, note={Not opened}
}
@article{dubey1981value,
  title={Value Theory without Efficiency}, author={Dubey, Pradeep and Neyman, Abraham and Weber, Robert J.},
  journal={Mathematics of Operations Research}, volume={6}, number={1}, pages={122--128}, year={1981}, note={Semivalues; abstract only}
}
@incollection{weber1988probabilistic,
  title={Probabilistic Values for Games}, author={Weber, Robert J.},
  booktitle={The Shapley Value: Essays in Honor of Lloyd S. Shapley}, editor={Roth, Alvin E.}, pages={101--119},
  publisher={Cambridge University Press}, year={1988}, note={Not opened}
}
@inproceedings{murofushi1993techniques,
  title={Techniques for Reading Fuzzy Measures ({III}): Interaction Index}, author={Murofushi, Toshiaki and Soneda, S.},
  booktitle={Proceedings of the 9th Fuzzy Systems Symposium}, address={Sapporo, Japan}, pages={693--696}, year={1993},
  note={In Japanese; not opened}
}
@article{grabisch1997kadditive,
  title={k-Order Additive Discrete Fuzzy Measures and Their Representation}, author={Grabisch, Michel},
  journal={Fuzzy Sets and Systems}, volume={92}, number={2}, pages={167--189}, year={1997}, note={Not opened}
}
@article{grabisch1999axiomatic,
  title={An Axiomatic Approach to the Concept of Interaction among Players in Cooperative Games}, author={Grabisch, Michel and Roubens, Marc},
  journal={International Journal of Game Theory}, volume={28}, number={4}, pages={547--565}, year={1999}, doi={10.1007/s001820050125},
  note={Abstract only}
}
@article{grabisch2000equivalent,
  title={Equivalent Representations of Set Functions}, author={Grabisch, Michel and Marichal, Jean-Luc and Roubens, Marc},
  journal={Mathematics of Operations Research}, volume={25}, number={2}, pages={157--178}, year={2000}, note={Not opened}
}
@article{hammer1992approximations,
  title={Approximations of Pseudo-{Boolean} Functions; Applications to Game Theory}, author={Hammer, Peter L. and Holzman, Ron},
  journal={ZOR -- Methods and Models of Operations Research}, volume={36}, number={1}, pages={3--21}, year={1992}, note={Not opened}
}
@incollection{charnes1988extremal,
  title={Extremal Principle Solutions of Games in Characteristic Function Form: Core, {Chebychev} and {Shapley} Value Generalizations},
  author={Charnes, A. and Golany, B. and Keane, M. and Rousseau, J.}, booktitle={Econometrics of Planning and Efficiency},
  pages={123--133}, publisher={Kluwer}, year={1988}, note={Not opened}
}
@article{marichal2011weighted,
  title={Weighted {Banzhaf} Power and Interaction Indexes through Weighted Approximations of Games}, author={Marichal, Jean-Luc and Mathonet, Pierre},
  journal={European Journal of Operational Research}, volume={211}, number={2}, pages={352--358}, year={2011},
  eprint={1001.3052}, archivePrefix={arXiv}, note={Eq. (30): Shapley interaction index as a diagonal integral of the multilinear extension}
}
@article{fujimoto2006axiomatic,
  title={Axiomatic Characterizations of Probabilistic and Cardinal-Probabilistic Interaction Indices},
  author={Fujimoto, Katsushige and Kojadinovic, Ivan and Marichal, Jean-Luc},
  journal={Games and Economic Behavior}, volume={55}, number={1}, pages={72--99}, year={2006}, note={Not opened}
}
@article{straffin1977homogeneity,
  title={Homogeneity, Independence, and Power Indices}, author={Straffin, Philip D.},
  journal={Public Choice}, volume={30}, pages={107--118}, year={1977}, note={Not opened}
}
@book{aumann1974values,
  title={Values of Non-Atomic Games}, author={Aumann, Robert J. and Shapley, Lloyd S.},
  publisher={Princeton University Press}, year={1974}, note={Existing key; not opened}
}
@inproceedings{okhrati2021multilinear,
  title={A Multilinear Sampling Algorithm to Estimate {Shapley} Values}, author={Okhrati, Ramin and Lipani, Aldo},
  booktitle={25th International Conference on Pattern Recognition (ICPR 2020)}, year={2021}, eprint={2010.12082}, archivePrefix={arXiv}
}
@inproceedings{wang2023databanzhaf,
  title={Data {Banzhaf}: A Robust Data Valuation Framework for Machine Learning}, author={Wang, Jiachen T. and Jia, Ruoxi},
  booktitle={Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS)}, series={PMLR},
  volume={206}, year={2023}, eprint={2205.15466}, archivePrefix={arXiv}
}
@misc{fried2026semivalues,
  title={What Semivalues Cannot See: The Information Content of Anonymous Marginal Values}, author={Fried, Matthew},
  year={2026}, eprint={2607.07013}, archivePrefix={arXiv}
}

% ---- 3.2 interaction attribution in ML ----
@inproceedings{sundararajan2020shapley,
  title={The {Shapley} {Taylor} Interaction Index}, author={Sundararajan, Mukund and Dhamdhere, Kedar and Agarwal, Ashish},
  booktitle={Proceedings of the 37th International Conference on Machine Learning (ICML)}, series={PMLR}, volume={119}, year={2020},
  eprint={1902.05622}, archivePrefix={arXiv}, note={Existing key}
}
@article{tsai2023faithshap,
  title={{Faith-Shap}: The Faithful {Shapley} Interaction Index}, author={Tsai, Che-Ping and Yeh, Chih-Kuan and Ravikumar, Pradeep},
  journal={Journal of Machine Learning Research}, volume={24}, number={94}, pages={1--42}, year={2023}, eprint={2203.00870}, archivePrefix={arXiv}
}
@inproceedings{bordt2023shapley,
  title={From {Shapley} Values to Generalized Additive Models and Back}, author={Bordt, Sebastian and von Luxburg, Ulrike},
  booktitle={Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS)}, series={PMLR},
  volume={206}, year={2023}, eprint={2209.04012}, archivePrefix={arXiv}
}
@inproceedings{fumagalli2023shapiq,
  title={{SHAP-IQ}: Unified Approximation of any-order {Shapley} Interactions},
  author={Fumagalli, Fabian and Muschalik, Maximilian and Kolpaczki, Patrick and H{\"u}llermeier, Eyke and Hammer, Barbara},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2023}, eprint={2303.01179}, archivePrefix={arXiv}
}
@inproceedings{fumagalli2024kernelshapiq,
  title={{KernelSHAP-IQ}: Weighted Least Square Optimization for {Shapley} Interactions},
  author={Fumagalli, Fabian and Muschalik, Maximilian and Kolpaczki, Patrick and H{\"u}llermeier, Eyke and Hammer, Barbara},
  booktitle={Proceedings of the 41st International Conference on Machine Learning (ICML)}, series={PMLR}, volume={235}, year={2024},
  eprint={2405.10852}, archivePrefix={arXiv}
}
@inproceedings{muschalik2024shapiq,
  title={shapiq: {Shapley} Interactions for Machine Learning},
  author={Muschalik, Maximilian and Baniecki, Hubert and Fumagalli, Fabian and Kolpaczki, Patrick and Hammer, Barbara and H{\"u}llermeier, Eyke},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track}, year={2024},
  eprint={2410.01649}, archivePrefix={arXiv}
}
@article{janizek2021explaining,
  title={Explaining Explanations: Axiomatic Feature Interactions for Deep Networks}, author={Janizek, Joseph D. and Sturmfels, Pascal and Lee, Su-In},
  journal={Journal of Machine Learning Research}, volume={22}, number={104}, pages={1--54}, year={2021}, eprint={2002.04138}, archivePrefix={arXiv},
  note={Existing key}
}
@inproceedings{lundstrom2023unifying,
  title={A Unifying Framework to the Analysis of Interaction Methods using Synergy Functions}, author={Lundstrom, Daniel and Razaviyayn, Meisam},
  booktitle={Proceedings of the 40th International Conference on Machine Learning (ICML)}, series={PMLR}, volume={202}, year={2023},
  eprint={2305.03100}, archivePrefix={arXiv}, note={Existing key}
}
@article{deng2024unifying,
  title={Unifying Fourteen Post-Hoc Attribution Methods with {Taylor} Interactions},
  author={Deng, Huiqi and Zou, Na and Du, Mengnan and Chen, Weifu and Feng, Guocan and Yang, Ziwei and Li, Zheyang and Zhang, Quanshi},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, volume={46}, number={7}, pages={4625--4640}, year={2024},
  eprint={2303.01506}, archivePrefix={arXiv}
}
@inproceedings{tsang2018detecting,
  title={Detecting Statistical Interactions from Neural Network Weights}, author={Tsang, Michael and Cheng, Dehua and Liu, Yan},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2018}, eprint={1705.04977}, archivePrefix={arXiv}, note={Not opened}
}
@inproceedings{tsang2020archipelago,
  title={How Does This Interaction Affect Me? Interpretable Attribution for Feature Interactions}, author={Tsang, Michael and Rambhatla, Sirisha and Liu, Yan},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2020}, eprint={2006.10965}, archivePrefix={arXiv}, note={Not opened}
}
@article{lundberg2020trees,
  title={From Local Explanations to Global Understanding with Explainable {AI} for Trees},
  author={Lundberg, Scott M. and Erion, Gabriel and Chen, Hugh and DeGrave, Alex and Prutkin, Jordan M. and Nair, Bala and Katz, Ronit and Himmelfarb, Jonathan and Bansal, Nisha and Lee, Su-In},
  journal={Nature Machine Intelligence}, volume={2}, pages={56--67}, year={2020}, note={Not opened}
}
@inproceedings{ghorbani2020neuron,
  title={Neuron {Shapley}: Discovering the Responsible Neurons}, author={Ghorbani, Amirata and Zou, James},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2020}, eprint={2002.09815}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{held2023shapley,
  title={Shapley Head Pruning: Identifying and Removing Interference in Multilingual Transformers}, author={Held, William and Yang, Diyi},
  booktitle={Proceedings of EACL 2023}, year={2023}, eprint={2210.05709}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{ethayarajh2021attention,
  title={Attention Flows are {Shapley} Value Explanations}, author={Ethayarajh, Kawin and Jurafsky, Dan},
  booktitle={Proceedings of ACL-IJCNLP 2021 (Short Papers)}, year={2021}, eprint={2105.14652}, archivePrefix={arXiv}, note={Not opened; title as recalled, verify}
}
@inproceedings{murdoch2018beyond,
  title={Beyond Word Importance: Contextual Decomposition to Extract Interactions from {LSTMs}}, author={Murdoch, W. James and Liu, Peter J. and Yu, Bin},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2018}, eprint={1801.05453}, archivePrefix={arXiv}, note={Not opened}
}
@inproceedings{hsu2025cdt,
  title={Efficient Automated Circuit Discovery in Transformers using Contextual Decomposition},
  author={Hsu, Aliyah R. and Zhou, Georgia and Cherapanamjeri, Yeshwanth and Huang, Yaxuan and Odisho, Anobel and Carroll, Peter R. and Yu, Bin},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2025}, eprint={2407.00886}, archivePrefix={arXiv}, note={Not opened}
}
@inproceedings{baniecki2026metagame,
  title={The Metagame of Interpretability and Meta-Attributions}, author={Baniecki, Hubert and Biecek, Przemyslaw and Fumagalli, Fabian},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2026}, eprint={2605.06295}, archivePrefix={arXiv}
}
@inproceedings{enouen2025instashap,
  title={{InstaSHAP}: Interpretable Additive Models Explain {Shapley} Values Instantly}, author={Enouen, James and Liu, Yan},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2025}, eprint={2502.14177}, archivePrefix={arXiv}
}

% ---- 3.3 AND-OR interactions ----
@inproceedings{ren2023defining,
  title={Defining and Quantifying the Emergence of Sparse Concepts in {DNNs}}, author={Ren, Jie and Li, Mingjie and Chen, Qirui and Deng, Huiqi and Zhang, Quanshi},
  booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, year={2023}, eprint={2111.06206}, archivePrefix={arXiv}
}
@inproceedings{li2023does,
  title={Does a Neural Network Really Encode Symbolic Concepts?}, author={Li, Mingjie and Zhang, Quanshi},
  booktitle={Proceedings of the 40th International Conference on Machine Learning (ICML)}, series={PMLR}, volume={202}, year={2023},
  eprint={2302.13080}, archivePrefix={arXiv}
}
@inproceedings{ren2024where,
  title={Where We Have Arrived in Proving the Emergence of Sparse Interaction Primitives in {DNNs}}, author={Ren, Qihan and Gao, Jiayang and Shen, Wen and Zhang, Quanshi},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2024}, eprint={2305.01939}, archivePrefix={arXiv}
}
@inproceedings{chen2024defining,
  title={Defining and Extracting Generalizable Interaction Primitives from {DNNs}}, author={Chen, Lu and Lou, Siyu and Huang, Benhao and Zhang, Quanshi},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2024}, eprint={2401.16318}, archivePrefix={arXiv}
}
@inproceedings{zhou2024explaining,
  title={Explaining Generalization Power of a {DNN} Using Interactions},
  author={Zhou, Huilin and Zhang, Hao and Deng, Huiqi and Liu, Dongrui and Shen, Wen and Chan, Shih-Han and Zhang, Quanshi},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2024}, eprint={2302.13091}, archivePrefix={arXiv}, note={Not opened}
}
@misc{lou2024quantifying,
  title={Quantifying In-Context Reasoning Effects and Memorization Effects in {LLMs}}, author={Lou, Siyu and Chen, Yuntian and Liang, Xiaodan and Lin, Liang and Zhang, Quanshi},
  year={2024}, eprint={2405.11880}, archivePrefix={arXiv}, note={Not opened}
}

% ---- 3.4 path methods vs Shapley ----
@inproceedings{sun2011axiomatic,
  title={Axiomatic Attribution for Multilinear Functions}, author={Sun, Yi and Sundararajan, Mukund},
  booktitle={Proceedings of the 12th ACM Conference on Electronic Commerce (EC '11)}, pages={177--178}, year={2011},
  doi={10.1145/1993574.1993601}, eprint={1102.0989}, archivePrefix={arXiv},
  note={Thms 4.1 and 4.4: Aumann-Shapley = Shapley-Shubik iff multilinear plus additively separable}
}
@inproceedings{sundararajan2020many,
  title={The Many {Shapley} Values for Model Explanation}, author={Sundararajan, Mukund and Najmi, Amir},
  booktitle={Proceedings of the 37th International Conference on Machine Learning (ICML)}, series={PMLR}, volume={119}, year={2020},
  eprint={1908.08474}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{ancona2019explaining,
  title={Explaining Deep Neural Networks with a Polynomial Time Algorithm for {Shapley} Values Approximation},
  author={Ancona, Marco and {\"O}ztireli, Cengiz and Gross, Markus},
  booktitle={Proceedings of the 36th International Conference on Machine Learning (ICML)}, series={PMLR}, volume={97}, year={2019},
  eprint={1903.10992}, archivePrefix={arXiv}
}
@inproceedings{lundstrom2022rigorous,
  title={A Rigorous Study of Integrated Gradients Method and Extensions to Internal Neuron Attributions},
  author={Lundstrom, Daniel and Huang, Tianjian and Razaviyayn, Meisam},
  booktitle={Proceedings of the 39th International Conference on Machine Learning (ICML)}, series={PMLR}, volume={162}, year={2022},
  eprint={2202.11912}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{dhamdhere2019important,
  title={How Important Is a Neuron?}, author={Dhamdhere, Kedar and Sundararajan, Mukund and Yan, Qiqi},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2019}, eprint={1805.12233}, archivePrefix={arXiv}, note={Existing key}
}

% ---- 3.5 mechanistic interpretability ----
@misc{heimersheim2024use,
  title={How to Use and Interpret Activation Patching}, author={Heimersheim, Stefan and Nanda, Neel},
  year={2024}, eprint={2404.15255}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{chen2025rethinking,
  title={Rethinking Circuit Completeness in Language Models: {AND}, {OR}, and {ADDER} Gates}, author={Chen, Hang and Zhu, Jiaying and Yang, Xinyu and Wang, Wenya},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2025}, eprint={2505.10039}, archivePrefix={arXiv},
  note={Key and authors as in circuit_evaluation.md}
}
@misc{mueller2024missed,
  title={Missed Causes and Ambiguous Effects: Counterfactuals Pose Challenges for Interpreting Neural Networks}, author={Mueller, Aaron},
  year={2024}, eprint={2407.04690}, archivePrefix={arXiv}, note={ICML 2024 Mechanistic Interpretability Workshop (per acknowledgements)}
}
@inproceedings{vaidyanathan2026curse,
  title={The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching},
  author={Vaidyanathan, Sankaran and Arbour, David and Mueller, Aaron and Niekum, Scott and Jensen, David},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2026}, eprint={2606.27510}, archivePrefix={arXiv}, note={Existing key}
}
@misc{vaidyanathan2026slaying,
  title={Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models},
  author={Vaidyanathan, Sankaran and Urbaniak, Rafal and Bunnapradist, Emily and Naim, Michelangelo and Waxman, Daniel},
  year={2026}, eprint={2610.04017}, archivePrefix={arXiv}, note={Existing key}
}
@misc{kadu2026patching,
  title={What Can Activation Patching Actually Establish? Reachable-State Geometry and the Limits of Mechanistic Evidence},
  author={Kadu, Ankush and Kalyanasundaram, Ananth and Krishnan, Aswanth},
  year={2026}, eprint={2611.39166}, archivePrefix={arXiv}, note={NeurIPS 2026 Workshop TAE (poster)}
}
@misc{kramar2024atp,
  title={{AtP*}: An Efficient and Scalable Method for Localizing {LLM} Behaviour to Components}, author={Kram{\'a}r, J{\'a}nos and Lieberum, Tom and Shah, Rohin and Nanda, Neel},
  year={2024}, eprint={2403.00745}, archivePrefix={arXiv}, note={Existing key}
}
@misc{mcgrath2023hydra,
  title={The Hydra Effect: Emergent Self-Repair in Language Model Computations}, author={McGrath, Thomas and Rahtz, Matthew and Kram{\'a}r, J{\'a}nos and Mikulik, Vladimir and Legg, Shane},
  year={2023}, eprint={2307.15771}, archivePrefix={arXiv}
}
@inproceedings{rushing2024explorations,
  title={Explorations of Self-Repair in Language Models}, author={Rushing, Cody and Nanda, Neel},
  booktitle={Proceedings of the 41st International Conference on Machine Learning (ICML)}, series={PMLR}, volume={235}, year={2024},
  eprint={2402.15390}, archivePrefix={arXiv}
}
@inproceedings{wang2023interpretability,
  title={Interpretability in the Wild: a Circuit for Indirect Object Identification in {GPT-2} Small},
  author={Wang, Kevin and Variengien, Alexandre and Conmy, Arthur and Shlegeris, Buck and Steinhardt, Jacob},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2023}, eprint={2211.00593}, archivePrefix={arXiv}, note={Existing key}
}
@misc{gong2026conditional,
  title={Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits}, author={Gong, Zhiren and Lu, He and Wang, Tiantong and Zhang, Yichi and Wang, Yixin and Zeng, Zihao and Xiao, Ming and Yuen, Chau and others},
  year={2026}, eprint={2607.01940}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{li2024optimal,
  title={Optimal Ablation for Interpretability}, author={Li, Maximilian and Janson, Lucas},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2024}, eprint={2409.09951}, archivePrefix={arXiv}, note={Not opened}
}
@inproceedings{zhang2024patching,
  title={Towards Best Practices of Activation Patching in Language Models: Metrics and Methods}, author={Zhang, Fred and Nanda, Neel},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2024}, eprint={2309.16042}, archivePrefix={arXiv}, note={Existing key}
}
@misc{nanda2023factfinding,
  title={Fact Finding: Attempting to Reverse-Engineer Factual Recall on the Neuron Level (Posts 1--5)},
  author={Nanda, Neel and Rajamanoharan, Senthooran and Kram{\'a}r, J{\'a}nos and Shah, Rohin},
  year={2023}, howpublished={AI Alignment Forum / LessWrong, \url{https://www.lesswrong.com/s/hpWHhjvjn67LJ4xXX}}, note={Existing key}
}
@article{gurnee2023haystack,
  title={Finding Neurons in a Haystack: Case Studies with Sparse Probing},
  author={Gurnee, Wes and Nanda, Neel and Pauly, Matthew and Harvey, Katherine and Troitskii, Dmitrii and Bertsimas, Dimitris},
  journal={Transactions on Machine Learning Research}, year={2023}, eprint={2305.01610}, archivePrefix={arXiv}, note={Existing key}
}
@misc{elhage2022superposition,
  title={Toy Models of Superposition}, author={Elhage, Nelson and Hume, Tristan and Olsson, Catherine and others},
  year={2022}, howpublished={Transformer Circuits Thread}, eprint={2209.10652}, archivePrefix={arXiv}, note={Not opened}
}
@inproceedings{geiger2024finding,
  title={Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations},
  author={Geiger, Atticus and Wu, Zhengxuan and Potts, Christopher and Icard, Thomas and Goodman, Noah},
  booktitle={Proceedings of the Third Conference on Causal Learning and Reasoning (CLeaR)}, series={PMLR}, volume={236}, year={2024},
  eprint={2303.02536}, archivePrefix={arXiv}, note={Not opened}
}
@misc{chughtai2024summing,
  title={Summing Up the Facts: Additive Mechanisms Behind Factual Recall in {LLMs}}, author={Chughtai, Bilal and Cooney, Alan and Nanda, Neel},
  year={2024}, eprint={2402.07321}, archivePrefix={arXiv}, note={NeurIPS 2023 ATTRIB workshop}
}
@misc{ameisen2025circuit,
  title={Circuit Tracing: Revealing Computational Graphs in Language Models}, author={Ameisen, Emmanuel and Lindsey, Jack and Pearce, Adam and others},
  year={2025}, howpublished={Transformer Circuits Thread}, note={Existing key}
}

% ---- 3.6 MoE ----
@inproceedings{muennighoff2025olmoe,
  title={{OLMoE}: Open Mixture-of-Experts Language Models}, author={Muennighoff, Niklas and others},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2025}, eprint={2409.02060}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{dai2024deepseekmoe,
  title={{DeepSeekMoE}: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models}, author={Dai, Damai and others},
  booktitle={Proceedings of ACL 2024}, year={2024}, eprint={2401.06066}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{zhang2022moefication,
  title={{MoEfication}: Transformer Feed-forward Layers are Mixtures of Experts},
  author={Zhang, Zhengyan and Lin, Yankai and Liu, Zhiyuan and Li, Peng and Sun, Maosong and Zhou, Jie},
  booktitle={Findings of ACL 2022}, year={2022}, eprint={2110.01786}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{li2024merge,
  title={Merge, Then Compress: Demystify Efficient {SMoE} with Hints from Its Routing Policy},
  author={Li, Pingzhi and Zhang, Zhenyu and Yadav, Prateek and Sung, Yi-Lin and Cheng, Yu and Bansal, Mohit and Chen, Tianlong},
  booktitle={International Conference on Learning Representations (ICLR)}, year={2024}, eprint={2310.01334}, archivePrefix={arXiv}
}
@inproceedings{lu2024notall,
  title={Not All Experts are Equal: Efficient Expert Pruning and Skipping for Mixture-of-Experts Large Language Models},
  author={Lu, Xudong and Liu, Qi and Xu, Yuhui and Zhou, Aojun and Huang, Siyuan and Zhang, Bo and Yan, Junchi and Li, Hongsheng},
  booktitle={Proceedings of ACL 2024}, year={2024}, eprint={2402.14800}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{huang2025shapleymoe,
  title={Discovering Important Experts for Mixture-of-Experts Models Pruning Through a Theoretical Perspective},
  author={Huang, Weizhong and Zhang, Yuxin and Zheng, Xiawu and Chao, Fei and Ji, Rongrong and Cao, Liujuan},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2025}, note={Shapley-MoE; NeurIPS virtual page}
}
@misc{zhang2026shape,
  title={{SHAPE}: Coalition-Aware Expert Pruning for Sparse Mixture-of-Experts {LLMs}}, author={Zhang, Yuhao},
  year={2026}, eprint={2606.09886}, archivePrefix={arXiv}
}
@misc{tseng2026hope,
  title={Higher-order Pruning of Experts in Mixture-of-Experts Language Models}, author={Tseng, Alex M. and Kaul, Prannay and Zancato, Luca and Xia, Wei and Soatto, Stefano},
  year={2026}, eprint={2609.18916}, archivePrefix={arXiv}, note={Existing key}
}
@inproceedings{wang2026committee,
  title={The Illusion of Specialization: Unveiling the Domain-Invariant ``Standing Committee'' in Mixture-of-Experts Models},
  author={Wang, Yan and Xu, Yitao and Shen, Nanhan and Su, Jinyan and Huang, Jimin and Zhu, Zining},
  booktitle={Proceedings of ACL 2026}, year={2026}, eprint={2601.03425}, archivePrefix={arXiv}, note={Existing key}
}
@misc{tang2025collaboration,
  title={Unveiling Hidden Collaboration within Mixture-of-Experts in Large Language Models}, author={Tang, Yuanbo and Tang, Yan and Zhang, Naifan and Chen, Meixuan and Li, Yang},
  year={2025}, eprint={2504.12359}, archivePrefix={arXiv}, note={Existing key; EACL 2026 version titled "Specialization through Collaboration" [unverified link]}
}
@misc{tian2026coherent,
  title={Beyond Geometric Complementarity: Coherent Overlap in Sparse Mixture-of-Experts Routing}, author={Tian, Huiyuan and Xu, Bonan and Li, Shijian},
  year={2026}, eprint={2607.28308}, archivePrefix={arXiv}
}

% ---- 3.7 information theory ----
@article{mcgill1954multivariate,
  title={Multivariate Information Transmission}, author={McGill, William J.},
  journal={Psychometrika}, volume={19}, number={2}, pages={97--116}, year={1954}, note={Not opened}
}
@inproceedings{bell2003coinformation,
  title={The Co-Information Lattice}, author={Bell, Anthony J.},
  booktitle={Proceedings of the 4th International Symposium on Independent Component Analysis and Blind Signal Separation (ICA 2003)},
  pages={921--926}, year={2003}, note={Not opened}
}
@misc{williams2010nonnegative,
  title={Nonnegative Decomposition of Multivariate Information}, author={Williams, Paul L. and Beer, Randall D.},
  year={2010}, eprint={1004.2515}, archivePrefix={arXiv}
}
@article{bertschinger2014quantifying,
  title={Quantifying Unique Information}, author={Bertschinger, Nils and Rauh, Johannes and Olbrich, Eckehard and Jost, J{\"u}rgen and Ay, Nihat},
  journal={Entropy}, volume={16}, number={4}, pages={2161--2183}, year={2014}, note={Not opened}
}
@article{harder2013bivariate,
  title={Bivariate Measure of Redundant Information}, author={Harder, Malte and Salge, Christoph and Polani, Daniel},
  journal={Physical Review E}, volume={87}, pages={012130}, year={2013}, note={Not opened}
}
@article{ince2017measuring,
  title={Measuring Multivariate Redundant Information with Pointwise Common Change in Surprisal}, author={Ince, Robin A. A.},
  journal={Entropy}, volume={19}, number={7}, pages={318}, year={2017}, note={Not opened}
}
@article{timme2014synergy,
  title={Synergy, Redundancy, and Multivariate Information Measures: An Experimentalist's Perspective},
  author={Timme, Nicholas and Alford, Wesley and Flecker, Benjamin and Beggs, John M.},
  journal={Journal of Computational Neuroscience}, volume={36}, number={2}, pages={119--140}, year={2014}, note={Not opened}
}
@article{rosas2019oinformation,
  title={Quantifying High-Order Interdependencies via Multivariate Extensions of the Mutual Information},
  author={Rosas, Fernando E. and Mediano, Pedro A. M. and Gastpar, Michael and Jensen, Henrik J.},
  journal={Physical Review E}, volume={100}, pages={032305}, year={2019}, note={Not opened}
}
@article{luppi2022synergistic,
  title={A Synergistic Core for Human Brain Evolution and Cognition}, author={Luppi, Andrea I. and Mediano, Pedro A. M. and Rosas, Fernando E. and others},
  journal={Nature Neuroscience}, volume={25}, pages={771--782}, year={2022}, note={Not opened}
}
@misc{urbinarodriguez2026synergistic,
  title={A Brain-like Synergistic Core in {LLMs} Drives Behaviour and Learning},
  author={Urbina-Rodriguez, Pedro and Fountas, Zafeirios and Rosas, Fernando E. and Wang, Jun and Luppi, Andrea I. and Bou-Ammar, Haitham and Shanahan, Murray and Mediano, Pedro A. M.},
  year={2026}, eprint={2601.06851}, archivePrefix={arXiv}
}
@misc{zhang2026composition,
  title={The Composition Band: Where Language Models Turn Context into Abstraction}, author={Zhang, Junjie and Shen, Zhen and Dong, Xisong and Xiong, Gang},
  year={2026}, eprint={2603.29735}, archivePrefix={arXiv}
}
@misc{riedl2026emergence,
  title={Claims of Emergence in {AI} Should Be Grounded in Information Decomposition}, author={Riedl, Christoph and Rosas, Fernando E.},
  year={2026}, eprint={2610.28479}, archivePrefix={arXiv}
}
@inproceedings{jansma2025interventional,
  title={Decomposing Interventional Causality into Synergistic, Redundant, and Unique Components}, author={Jansma, Abel},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2025}, eprint={2501.11447}, archivePrefix={arXiv}
}
@article{martinezsanchez2024surd,
  title={Decomposing Causality into Its Synergistic, Unique, and Redundant Components}, author={Mart{\'\i}nez-S{\'a}nchez, {\'A}lvaro and Arranz, Gonzalo and Lozano-Dur{\'a}n, Adri{\'a}n},
  journal={Nature Communications}, volume={15}, pages={9296}, year={2024}, doi={10.1038/s41467-024-53373-4}
}
@article{jansma2023higher,
  title={Higher-Order Interactions and Their Duals Reveal Synergy and Logical Dependence beyond {Shannon}-Information}, author={Jansma, Abel},
  journal={Entropy}, volume={25}, number={4}, pages={648}, year={2023}, doi={10.3390/e25040648}, eprint={2205.04440}, archivePrefix={arXiv}
}
@article{jansma2025fast,
  title={The Fast {M}{\"o}bius Transform: An Algebraic Approach to Information Decomposition}, author={Jansma, Abel and Mediano, Pedro A. M. and Rosas, Fernando E.},
  journal={Physical Review Research}, volume={7}, number={3}, pages={033049}, year={2025}, note={Not opened}
}
@misc{bouchaffra2026free,
  title={A Game Theoretic Free Energy Analysis of Higher Order Synergy in Attention Heads of Large Language Models}, author={Bouchaffra, Djamel},
  year={2026}, eprint={2605.09515}, archivePrefix={arXiv}
}
@article{tax2017pid,
  title={The Partial Information Decomposition of Generative Neural Network Models}, author={Tax, Tycho M. S. and Mediano, Pedro A. M. and Shanahan, Murray},
  journal={Entropy}, volume={19}, number={9}, pages={474}, year={2017}, note={Not opened}
}
@article{ehrlich2023measure,
  title={A Measure of the Complexity of Neural Representations based on Partial Information Decomposition},
  author={Ehrlich, David A. and Schneider, Andreas C. and Priesemann, Viola and Wibral, Michael and Makkeh, Abdullah},
  journal={Transactions on Machine Learning Research}, year={2023}, note={Not opened}
}
@inproceedings{liang2023quantifying,
  title={Quantifying \& Modeling Multimodal Interactions: An Information Decomposition Framework}, author={Liang, Paul Pu and others},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)}, year={2023}, note={Not opened}
}
@article{ay2008information,
  title={Information Flows in Causal Networks}, author={Ay, Nihat and Polani, Daniel},
  journal={Advances in Complex Systems}, volume={11}, number={1}, pages={17--41}, year={2008}, note={Not opened}
}
```
