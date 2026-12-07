# Integrated gradients and other path attribution methods for model internals: definitions, best practice, cost, discrete computations

Literature review for the Phase 10 paper (attribution / circuit-discovery methods on sparse MoE language models; item L1 and the
method side of L7 in `docs/relp_moe_phase10_plan.md`). Written 2026-11-23/24. Scope: provenance and exact definitions of the
gradient / path methods we compare; best practice (what to interpolate, endpoints, steps, baselines, quadrature); why Arora et al.
used IG over the activations; cost conventions and cost-vs-quality comparisons; attribution across discrete switches (top-k
routing). Positioning against MoE-interpretability papers is another agent's file.

Status marks per source: **[read in full]** = the full text (arXiv HTML or PDF text) was opened and queried for the points cited
here (for very long HTML pages the note says which part); **[abstract]** = abstract page only; **[unverified]** = not opened in this
review (cited from memory or another paper's description). Numbers and quotes below were seen in the source unless marked
"(our reading)" or "(our derivation)". Code statements cite the file that was read.

Notation used throughout. Clean input x (our sentence A), counterfactual input x′ (our sentence B); F = the metric (logit
difference); y = an internal unit (node, neuron, expert-position) with activation y(x); straight input path γ(α) = x′ + α (x − x′) on
the input embeddings, α ∈ [0, 1]; β(α) = ∂F/∂y evaluated on the forward pass at γ(α); "do(y = v)" = set y to v by intervention and
recompute everything downstream.

---

## 1. Answers to the questions

### 1.1 Provenance and exact definitions

| method | what is interpolated / where the gradient is taken | score of unit y (continuous form) | discretisation in the source | completeness | source |
|---|---|---|---|---|---|
| Integrated gradients (IG) | the input x along γ | IG_i = (x_i − x′_i) ∫₀¹ ∂F(γ(α))/∂x_i dα | Riemann sum; "somewhere between 20 and 300 steps are enough to approximate the integral (within 5%)" | Σ_i IG_i = F(x) − F(x′) | Sundararajan, Taly, Yan 2017 |
| path IG (general path methods) | the input along any path γ | ∫₀¹ ∂F(γ(α))/∂γ_i · dγ_i/dα dα | - | yes (fundamental theorem for line integrals) | Sundararajan et al. 2017; Shrikumar et al. 2018 eq. 1 |
| internal influence | the input along γ; gradient at the hidden unit | ∫₀¹ ∂F(γ(α))/∂y dα (no difference factor) | - | no | Leino et al. 2018 [unverified], as defined in Dhamdhere et al. eq. 4 |
| conductance (total conductance) | the input along γ; flow through hidden unit y | Cond^y(x) = Σ_i (x_i − x′_i) ∫₀¹ ∂F/∂y · ∂y/∂x_i dα = ∫₀¹ ∂F/∂y · dy(γ(α))/dα dα | Shrikumar et al. eq. 7: Σ_{i=1}^{n} ∂F(x^(i))/∂y · (y(x^(i)) − y(x^(i−1))) (right point) | conductances of one hidden layer "add up to the difference between the predictions F(x) − F(x′)" (holds for a layer that every path crosses) | Dhamdhere, Sundararajan, Yan 2018 (eqs. 2, 3); Shrikumar, Su, Kundaje 2018 (eqs. 6, 7) |
| "Neuron Integrated Gradients" (Shrikumar's name) | = total conductance computed as path IG on the hidden layer | as above | eq. 7 | as above | Shrikumar et al. 2018 |
| attribution patching (AtP), first form | linearisation at the corrupted prompt | `(corrupted_grad_x * (clean_x - corrupted_x)).sum()` | one point | no | Nanda, blog "Attribution Patching: Activation Patching At Industrial Scale" (page dated "Feb 4", year not shown; usually cited as 2023; work done Feb-Mar 2022 per its acknowledgements) |
| EAP (edge attribution patching) | linearisation at the clean run | (e_corr − e_clean) · ∂L/∂e at e_clean; abs value used | one point | no | Syed, Rager, Conmy 2023 |
| AtP / AtP* | linearisation at the clean run | (n(x_noise) − n(x_clean))ᵀ ∂L/∂n at n(x_clean); AtP* adds a QK fix (recompute the attention softmax exactly, gradient only after it) and GradDrop (drop each layer's residual gradient in turn, average abs estimates with factor L/(L−1)) | one point (+ L extra backward passes for GradDrop) | no | Kramár, Lieberum, Shah, Nanda 2024 |
| EAP-IG (Hanna et al.) = MIB "EAP-IG-inputs" | the INPUT EMBEDDINGS along γ (corrupted z′ → clean z) | edge (u, v): (z′_u − z_u) · (1/m) Σ_{k=1}^{m} ∂L(z′ + (k/m)(z − z′))/∂z_v | m = 5, right points k = 1..m (corrupted endpoint not evaluated) | no (for internal units; see below) | Hanna, Pezzelle, Belinkov 2024, eq. 3 |
| node form of the above (MIB "NAP-IG"; Arora et al. "IG-inputs") | same | IGinp_y ≈ (y(x) − y(x′)) · (1/n) Σ_i ∂F(x^(i))/∂y | same | no | MIB 2025; Arora et al. 2026 App. A |
| "clean-corrupted" | gradients at the two endpoints only | (z′_u − z_u)ᵀ (½ ∇_v L(s) + ½ ∇_v L(s′)) | 2 points | no | Hanna et al. 2024 App. D (credited to N. Nanda) |
| IG over the activations (Marks et al.) = MIB "EAP-IG-activations" | the unit's OWN activation, by intervention; everything downstream recomputed | IE_ig(a) = (a_patch − a_clean) · (1/N) Σ_α ∇_a m evaluated at do(a = α a_clean + (1 − α) a_patch) | N = 10; α ∈ {0, 1/N, ..., (N−1)/N} as printed (patch endpoint in, clean endpoint out) | no | Marks et al. 2024 (SFC), eq. 4 |
| knowledge-neuron IG (precursor of the above) | one FFN neuron's activation scaled from 0 to its value | Attr(w) = w̄ ∫₀¹ ∂P_x(α w̄)/∂w dα | m = 20 | no | Dai et al. 2022 |
| "partial EAP-IG in activation space" (Hanna's name for the Miller et al. variant) | ALL edge masks moved together from 0 (ablated) to 1 (clean) | ∂L/∂mask_e averaged over mask values s/n, s = 0..n | n + 1 points | yes over all edges, since the masks are the inputs of L (our derivation) | AutoCircuit `mask_gradient_prune_scores` (code read); Hanna et al. App. D; not described in Miller et al.'s paper |
| EAP-GP | an adaptive path ("GradPath") that "adaptively follows the direction of the difference between gradients on corrupted and clean inputs" | path IG along that path | - | - | Zhang L. et al. 2025 [abstract] |
| Integrated Hessians | IG applied to IG | Γ_ij(x) = φ_j(φ_i(x)) (double path integral) | "less than 300 samples", "around 50" often enough | interactions add up to F(x) − F(x′) | Janizek, Sturmfels, Lee 2021 |
| Shapley-Taylor interaction index | set function of feature subsets | Taylor series of the multilinear extension, interactions up to size k | sampling | efficiency | Sundararajan, Dhamdhere, Agarwal 2020 [abstract] |
| Aumann-Shapley | cost sharing for continuous players | "Integrated gradients correspond to a cost-sharing method called Aumann-Shapley" | - | yes | Aumann & Shapley 1974 [unverified]; Sundararajan et al. 2017; Lundstrom & Razaviyayn 2023 |
| path patching | exact intervention on chosen paths (sender → receiver), not a gradient | exact | 1 forward pass per path hypothesis | - | Goldowsky-Dill et al. 2023 [abstract]; Wang et al. 2023 [unverified] |
| ACDC | iterative exact edge pruning by KL / metric threshold | exact | many forward passes | - | Conmy et al. 2023 [abstract] |

Implementation details that differ from the printed formulas (code read for this review):

- **Endpoints in Marks et al.'s code.** `saprmarks/feature-circuits`, `attribution.py`, `_pe_ig`: `alpha = step / steps; f = (1 - alpha) *
  clean_state + alpha * patch_state`, steps = 10, i.e. the CLEAN endpoint is included and the patch endpoint excluded, the opposite of
  eq. 4 as printed. The node is set on the clean run (`tracer.invoke(clean)`; `submodule.set_activation(...)`), so every other node
  runs naturally around it. The score is `grad @ delta` with delta = patch − clean (− clean for the zero baseline).
- **Arora et al. copy this function.** `TransluceAI/circuits` (HEAD 2d215d4), `circuits/evals/nap.py`, `patching_effect_ig` is the same
  loop (clean endpoint included); in the zero-baseline (unpaired) case it sets `delta = clean_state` where Marks has `-clean_state`,
  which flips every sign; node selection uses absolute values (`circuits/evals/base.py`, `.abs()`), so the selected set is unaffected
  (our reading).
- **Hanna et al.'s library.** `hannamw/EAP-IG`, `src/eap/attribute.py` (last change to the file 2025-05-20): `get_scores_eap_ig` uses
  `input_activations_corrupted + (k / steps) * (clean − corrupted)` for k = 0..steps−1 (corrupted endpoint IN, clean OUT, left rule),
  unlike eq. 3 of the paper (k = 1..m). `get_scores_ig_activations` interpolates the input node, then each attention layer and each MLP
  in turn (k = 1..steps, right rule); because the backward hook (`utils.py`, `gradient_hook`) adds activation-difference × gradient to
  every edge on every backward pass, and scores are divided by (number of interpolated nodes × steps), an edge's score in this
  implementation averages gradients taken while EACH node in turn is interpolated, not only its own source node (our reading of the
  code). Default `steps=30` in the library; MIB uses Z = 5 ("We use Z=5, following Hanna et al. (2024)").
- **MIB's printed formula** (App. D.2, eq. 4, as extracted): IÊ = (a − a′) · (1/Z) Σ_{z=0}^{Z} ∂m(a′ + (z/Z)(a − a′))/∂a, interpolation from
  a′ (counterfactual) to a; "EAP-IG-inputs only interpolates between intermediate activations at the input embeddings", while
  EAP-IG-activations "requires us to perform this interpolation for each layer separately".
- **Arora et al.'s edge-level IG.** `circuits/core/jvp.py` (`ig_mode`): "ig-inputs" = mean of the gradients at steps 1..n times the total
  source difference (right rule); "conductance" = Σ over steps of gradient × the step-wise source activation difference (the
  Shrikumar eq. 7 form). The interpolation multiplies the input embeddings by α (`embeds = embeds * alpha`), i.e. a zero baseline.

**Is our "path-integral form" exactly conductance? Yes, up to the quadrature rule.** Ours (`moetrace/relp_moe_p9.py` docstring;
`relp_moe_p8.path_triples`): score(u) = Σ_{j=0}^{S−1} (q_{j+1} − q_j) · (β_j + β_{j+1})/2 along the straight line between the B and A
input embeddings, q = the unit's activation (expert down-projection input, routing-weighted, 0 when not routed), β = ∂F/∂q. This is
the trapezoid discretisation of the Stieltjes integral ∫ β dq, which is Dhamdhere et al.'s total conductance in Shrikumar et al.'s
form (eq. 6). Shrikumar's eq. 7 and Arora et al.'s `jvp.py` "conductance" mode use the right-point rule instead. Arora et al. App. A
call conductance "arguably the most principled application of IG to internals" and note that it "is not used in recent benchmarks
of gradient-based attribution". Arora, Acharya et al. 2026 (Matryoshka attribution, App.) state that the node-level IG used on MIB
"uses the following (technically mathematically incorrect) expression, derived from the edge-level EAP-IG" and that "The correct
operationalisation is conductance". Two differences from a textbook conductance remain in our MoE implementation: (i) the forward at
every path point is natural (`relp_moe_p8.path_forward`: "natural forward of every point (its own routing)"), so top-k sets are
recomputed along the path and q jumps when an expert enters or leaves the top-k; the increment form assigns that jump times the
average gradient of the two neighbouring points to the unit (our reading); (ii) the backward variant decides whether the gradient
flows through the routing weights ("grad_rw") or not ("router frozen"); no variant differentiates the top-k selection itself.

**Is our "standard form" exactly EAP-IG-inputs? Yes, at node level, up to the quadrature rule.** Ours: score(u) = (q_A − q_B) ·
Σ_j w_j β_j with trapezoid weights w_0 = w_S = 1/(2S), w_j = 1/S otherwise (`standard_triples`), i.e. the total activation difference
times the path-averaged gradient. Hanna et al.'s eq. 3 (edges) and its node form (MIB NAP-IG; Arora et al. App. A "IG-inputs") use
the right-point mean over k = 1..m; Hanna's library code uses the left points. Arora et al. App. A: IG-inputs is "nearly identical"
to conductance, the only difference being that it averages the gradient first and multiplies by the total difference. Unlike
conductance it is not complete for internal units unless the unit's activation moves linearly in α (true for the input embeddings
themselves, not for anything after the first nonlinearity) (our derivation from the two formulas).

**IG over the activations** (ours: `ig_activations`, "Marks et al. (2024) eq. 4 with N = n_steps, alpha = 0, 1/N, ..., (N − 1)/N"; the
corrupted input B runs to layer l, the MoE output of layer l at every position is set to α o_A + (1 − α) o_B, later layers run
naturally with their own routing) matches Marks et al.'s printed eq. 4 (patch endpoint included) and differs from their code and
Arora et al.'s code only in which endpoint is included and in the base run (ours B with the layer moved toward A; theirs the clean
run with the node moved toward the patch).

### 1.2 What theory says about IG vs single-unit patches when units act jointly

1. **Completeness is a statement about the whole path, not about single units.** IG's attributions add up to F(x) − F(x′) for the
   input features (Sundararajan et al.), and conductances of one hidden layer add up to the same difference (Dhamdhere et al.,
   footnote: chain rule over the layer). Nothing ties one unit's IG / conductance to the effect of patching that unit alone. Ancona et
   al. 2018 make this precise: Sensitivity-n requires that "the sum of the attributions for any subset of features of cardinality n is
   equal to the variation of the output"; n = N is completeness; Proposition 4: the methods satisfy Sensitivity-n "for all values of n if
   and only if applied to a linear model". A single-unit patch is a Sensitivity-1 test, a K-unit add-back is a Sensitivity-K test, so no
   additive attribution can match single patches and set effects at once in a nonlinear model.
2. **Single-unit ablations favour local, one-point methods by construction.** Dhamdhere et al.: one-at-a-time ablation "is pretty much
   like computing a discrete gradient. So it is going to be artifactually similar to gradient*ablation"; "ablations artifactually
   favor gradient*activation". Their numbers: Pearson with single-filter ablation scores on Inception, conductance 0.79,
   gradient × activation 0.92, internal influence 0.487, activation 0.07; on a sentiment CNN conductance 0.88, gradient × activation
   0.99, internal influence −0.43, activation 0.19. Our Phase-9 pattern (single-patch lists agree best with RelP / the plain gradient,
   least with IG; IG selects the best sets) is the same effect.
3. **How path methods split joint effects (interactions).** Lundstrom & Razaviyayn 2023 (synergy functions): on analytic functions
   gradient-based methods are determined by their action on monomials; "IG distributes the function change of F(y)=y^m to x_i in
   proportion to m_i" (example: x1^100 x2 gives x1 the share 100/101), while "the Shapley value distributes the function gain ... equally
   among all i∈S". For a multilinear term (all exponents 1, e.g. an AND of two units, f = a·b) IG therefore splits the joint effect
   equally, like the Shapley value (our derivation from the stated rule). A single-unit DENOISING patch of a or b alone gives 0 for an AND
   and the full effect for each unit of an OR; a NOISING patch gives the opposite (Heimersheim & Nanda 2024: AND circuit, "Denoising
   either A or B has no effect on the output"; backups act as OR gates). IG and Shapley sit between the two single-patch extremes:
   they give each member of an AND or OR half of the joint effect (our derivation). This is the mechanism by which IG ranks members of a
   distributed early site (several experts that act together) above what their single patches show.
4. **Interaction attributions.** Integrated Hessians (Γ_ij = IG of IG; interactions sum to F(x) − F(x′); ReLU networks have zero second
   derivatives, so ReLU is replaced by SoftPlus at explanation time); Shapley-Taylor (truncated Taylor series of the multilinear
   extension, interaction distribution axiom). Lundstrom & Razaviyayn: Integrated Hessians "distributes a portion of any pure
   interaction monomial to all nonempty subsets of features"; Shapley-Taylor is "top-distributing". None of these has been applied to
   circuit components in language models in the sources found here.
5. **Saturation.** Dhamdhere et al. 4.2: with z = max(y, 1) at x = 1 the gradient of z w.r.t. y is 0, so gradient × activation gives y
   zero while conductance, which integrates over the non-saturated part of the path, gives 1. The same reason motivates EAP-IG (Hanna
   et al.: a zero-gradient activation "will not contribute to the attribution" even when it changes) and EAP-GP ("edge attribution
   scores become insensitive to input changes"). Saturation is the smooth version of the switching problem in section 1.5.
6. **Sign and scale.** Dhamdhere et al.: gradient × activation "can overshoot" (f(x) = x into max(y − 1, 0) at x = 1 − ε scores 1 − ε for
   an output of 0); internal influence can get the sign wrong because it lacks the scaling terms. Conductance satisfies linearity and
   is "appropriately insensitive".
7. **Interaction terms inside single patches (2026 work).** Vaidyanathan, Arbour, Mueller, Niekum, Jensen 2026 re-derive activation
   patching from causal mediation analysis: the patch estimate "does not solely capture the causal effect through the specific
   component" but includes an interaction term (INT); they prove that INT "scales with the distance between clean and patched
   activations", is negligible when the model is locally affine, and decomposes into pairwise and higher-order group interactions; in
   the GPT-2 IOI circuit, components whose importance depends on others appear "either invisible or artificially inflated" [abstract].
   Follow-ups target the OR case (backups): Vaidyanathan et al. 2026 ("Slaying the Hydra", WISE estimands over sets of causes and
   witnesses; "a primary component can inhibit the activation of a backup") [abstract]; Gong et al. 2026 (conditional co-ablation, GPT-2
   small IOI backup recovery ROC-AUC 0.941 vs 0.815 for the strongest intact-state attribution baseline) [abstract]. Large early-site
   patches (a whole subject token's layer-0 write) are exactly the large-distance regime where INT is large.

**Empirical comparison of IG-type scores with Shapley values of model components.** One direct comparison was found: Neuron Shapley
(Ghorbani & Zou 2020) compares Shapley values of CNN filters with conductance ("the recent state-of-the-art gradient-based method"):
on Inception-v3, removing the top 30 Shapley filters reduces accuracy to random while conductance needs about twice as many filters;
top-10 / top-20 Shapley filters drop accuracy from 74 % to 38 % / 8 %; class-specific ("Carousel") top-10 / top-20: conductance 64 % /
40 %, Shapley 20 % / 8 %; cost ~4.5×10⁷ forward passes (Shapley, bandit sampling) vs ~4.6×10⁷ gradient passes (conductance). Earlier,
Shrikumar et al. compared Neuron IG (= conductance) with DeepLIFT on a removal test (MAE of predicted vs actual change after removing
the 10 % most-changed neurons): first conv layer Neuron IG 457.9 (n = 10) / 458.5 (n = 100), DeepLIFT default 422.2, gradient ×
difference 457.3; second layer 255.5 / 255.7 vs DeepLIFT 145.7. For transformer components no Shapley-vs-IG comparison was found;
Shapley values of attention heads exist (Held & Yang, "Shapley Head Pruning", 2022/2023, [unverified]) without a gradient comparison
in what we saw.

### 1.3 Best practice: what to interpolate, endpoints, steps, baselines, quadrature

**Inputs vs activations.**
- Hanna et al. (GPT-2 small; six tasks): the activation variant of Marks et al. "achieves performance similar to that of our EAP-IG"
  and "works roughly as well as Marks et al.'s slower EAP-IG variant across tasks"; EAP-IG beats the Miller et al. variant "on all
  tasks except IOI"; the clean-corrupted baseline is strong, EAP-IG beats it "only on the SVA task".
- MIB (GPT-2 small, Qwen-2.5 0.5B, Gemma-2 2B, Llama-3.1 8B; InterpBench): "On both metrics, EAP-IG-inputs with CF ablations generally
  performs best"; EAP-IG-activations and UGS are "competitive with EAP-IG-inputs w.r.t. CMD"; on InterpBench (ground truth)
  EAP-IG-activations has the highest AUROC 0.81 vs EAP-IG-inputs 0.71. CMD (lower = better), Table 2, EAP-IG-inputs / EAP-IG-activations
  / EAP (CF) / EActP: IOI GPT-2 0.03 / 0.03 / 0.03 / 0.02; IOI Qwen-2.5 0.02 / 0.01 / 0.15 / 0.49; IOI Gemma-2 0.04 / 0.03 / 0.06 / -;
  IOI Llama-3.1 0.01 / 0.01 / 0.01 / -; arithmetic Llama 0.00 / 0.00 / 0.01 / -; MCQA Qwen 0.08 / 0.05 / 0.07 / 0.36; MCQA Gemma 0.06 /
  0.07 / 0.08 / -; MCQA Llama 0.14 / 0.13 / 0.09 / -; ARC-E Gemma 0.04 / 0.04 / 0.04 / -; ARC-E Llama 0.11 / 0.30 / 0.11 / -; ARC-C Llama
  0.22 / 0.37 / 0.18 / - (column assignment confirmed against Arora et al. App. C, which reprints the Llama columns). Node circuits:
  NAP (CF) vs NAP-IG (CF), e.g. IOI Llama 0.29 vs 0.19, ARC-C Llama 0.69 vs 0.67; "node-level circuits do poorly, likely because each
  node included 'costs' many edges". So: inputs win on average, activations win on the one model with a known circuit and on several
  small-model cells, and lose badly on the Llama ARC cells.
- Arora et al. 2026 App. C (Llama-3.1, MIB CMD; IOI / arithmetic / MCQA / ARC-E / ARC-C / average): EAP-IG-inp. (CF) 0.01 / 0.00 / 0.14 /
  0.11 / 0.22 / 0.10; EAP-IG-act. (CF) 0.01 / 0.00 / 0.13 / 0.30 / 0.37 / 0.16; EAP (CF) 0.01 / 0.01 / 0.09 / 0.11 / 0.18 / 0.08; RelP
  0.01 / 0.00 / 0.11 / 0.15 / 0.15 / 0.08; NAP-IG (CF) average 0.41, NAP (CF) 0.45; random 0.74.
- Arora, Acharya et al. 2026 (Matryoshka attribution) compare, on MIB / MIB+, node-level IG interpolating the inputs ("x⁽ⁱ⁾ =
  (i/m)·b + (1 − i/m)·s", m = 5, 10 or 30) with RelP and input × gradient; "node" = "each attention head, MLP block, and the input"
  (MIB+ adds neuron and SAE-feature bases, Llama only). Their paired-significance table reports MAttr's CPR gain over each baseline at
  node level: I×G +1.60, IG (m = 5) +1.24, RelP +1.33, IG (m = 10) +0.77 (a smaller gain = a stronger baseline, so IG over the inputs
  ranks above RelP there); absolute per-method CPR values are only in figures. They state that the standard form and conductance "seem
  to strongly agree on MIB, suggesting that the per-step activation delta when interpolating inputs does not vary substantially in
  Transformer language models".
- Marks et al.: attribution patching "underestimates the true IE" for "nodes in the layer 0 MLP and early residual stream layers"
  (Pythia-70M / Gemma-2-2B, App. H, Figure 25 on 30 "across RC" inputs); "we find that IE^ig significantly improves accuracy over IE^atp
  for these components, so we use it" (the stated reason for their IG). Nanda's blog says the same about attribution patching in
  general: it "works badly for residual streams and MLP0, well for everything else".

**Endpoints and direction.** Conventions differ and are rarely stated as a choice:
- linearisation at the corrupted run (Nanda's blog: "a linear approximation to the model at the corrupted prompt") vs at the clean run
  (Syed et al.; AtP*: "∂ℒ/∂n evaluated at n(x_clean)"); Syed et al. note that interpolating to the corrupted input gives a concave curve,
  so the linear estimate overestimates some edges (fitted slope 0.531 vs activation patching; R² = 0.27);
- right rule from the corrupted end (Hanna eq. 3: corrupted endpoint not evaluated), left rule including the corrupted end (Hanna's
  code), Z + 1 points (MIB eq. 4), patch endpoint in (Marks eq. 4) vs clean endpoint in (Marks' and Arora's code);
- Heimersheim & Nanda 2024: denoising "shows whether the patched activations were sufficient", noising "whether ... necessary"; "these
  two directions can be very different, and are not just symmetric mirrors of each other". For IG the direction does not matter in
  the limit (the path integral is the same up to sign), only the discretisation error does (our derivation); the endpoint convention
  of the TEST (denoise vs noise) does matter.

**Number of steps and convergence.**
- Sundararajan et al.: 20-300 steps for completeness within 5 % (image / text classifiers).
- Hanna et al. App. C: m ∈ {2, 3, 5, 7, 10, 15, 20, 30, 50}; "At m=2 steps EAP-IG produces an unfaithful circuits for Greater-Than"; "All
  circuits found with m>2 have similar, high, faithfulness across tasks"; "Although our results suggest even m=3 steps would suffice,
  we use m=5, to leave a margin for error".
- Marks et al.: N = 10. Arora et al.: 10 steps. MIB: Z = 5. Dai et al.: m = 20.
- Shrikumar et al.: Neuron IG MAE identical at n = 10 and n = 100 (457.9 vs 458.5; 255.5 vs 255.7).
- Janizek et al.: "less than 300 samples" for interaction completeness, "around 50" often.
- Nguyen 2026 (OLMoE, IG over input embeddings, zero baseline, right Riemann): median completeness residual with routing recomputed 56 %
  (n = 20), 121 % (n = 50), 47 % (n = 200), i.e. not monotone in n; frozen routing 37 % (n = 50), 17 % (n = 200), not reaching zero.
- Xu et al. 2026: denser derivative paths do not help across routing switches (HVP20 vs HVP5 MAE 0.05691 vs 0.05692 Qwen3.6, 0.11344
  vs 0.11515 Gemma 4).
- Swain & Singhi 2024 (RiemannOpt): optimised sample points, "up to 20% improvement in Insertion Scores" and up to four-fold lower
  cost [abstract].
- Reading: rankings stabilise at a handful of steps (Hanna; our Phase 9: Pearson 0.96-0.99 between 8, 16 and 32 steps), magnitudes
  near a step-like change do not, and across discrete switches no step count closes the gap (Nguyen, Xu).

**Baselines (counterfactual vs zero vs mean).**
- MIB: "Circuits found with CF ablations outperform those found with mean or optimal ablations; the latter two score similarly"
  (EAP (mean) vs EAP (CF) CMD, IOI GPT-2 0.29 vs 0.03; IOI Qwen 0.18 vs 0.15).
- Heimersheim & Nanda: "Generally we recommend corrupted-prompt-based techniques, noising and denoising"; mean ablation is "slightly
  more principled than zero ablating"; Gaussian noise "can sometimes be ineffective".
- Sundararajan et al.: zero embedding as the text baseline; "We recommend that developers check that the baseline has a near-zero
  score". Nguyen 2026 uses a zero embedding baseline; Arora et al.'s unpaired setting uses a zero baseline (Section 5.3; code: `patch
  is None` → zeros); Dai et al. scale the neuron from 0.
- Méloux, Portet, Peyrard 2025: aggregation (sum vs median) and counterfactual type (patching, mean, mean-positional, zero) "change
  circuits substantially" (their Table 2; e.g. Greater-Than EAP-IG-inputs (median, patching) Jaccard 0.086 to the median circuit).
- Miller, Chughtai, Saunders 2024: faithfulness moves with mean vs resample ablation, node vs edge, token positions, order of averaging
  (evaluation side; see the evaluation file).

**Riemann vs trapezoid.** No circuit-discovery paper compares quadrature rules. The sources use: right points (Hanna eq. 3; Shrikumar
eq. 7; Nguyen; Arora `jvp.py`), left points (Marks eq. 4 and code with opposite endpoints; Hanna's code; Xu's IG5 "five-point
left-Riemann"), Z + 1 points (MIB eq. 4), Gauss-Legendre is the default in Captum [unverified]. Our trapezoid rule is the symmetric
choice; for a ranking the rule matters less than the step count (our Phase 9 data).

### 1.4 Why did Arora et al. (2601.22594) use IG over the activations?

- **Stated reason: none.** v1 and v2 (ICML 2026 spotlight, camera-ready) say only "We specifically use IG-activations, proposed in
  Marks et al. (2025)" with a footnote to App. A. App. A ("Different operationalisations of IG on internals") defines conductance
  ("arguably the most principled application of IG to internals"; "seems expensive to compute"; "will use a lot of memory if you want
  to parallelise"; the Shrikumar simplification is "much cheaper"), IG-inputs ("nearly identical") and IG-activations ("essentially IG
  but pretending that y is an input variable") and says these are benchmarked "in later sections", but gives no choice rationale. The
  body's only IG remarks motivate RelP: IG is "inefficient to compute due to the need for multiple backward passes" and "imprecise due to
  the need to numerically estimate it with samples"; "IG is computed with 10 backward passes in our setup, while RelP requires only one
  backward pass".
- **Inherited pipeline (code evidence).** `circuits/evals/nap.py`: class `NAP` "Implementation of sparse feature circuit. ref:
  https://arxiv.org/pdf/2403.19647"; `patching_effect_ig` is a near-verbatim copy of Marks et al.'s `_pe_ig` (same loop, same
  endpoint, same `SparseAct` bookkeeping). The SVA data, metrics and SAE baselines are also Marks et al.'s. The plausible reason is
  inheritance of the SFC code path (our inference).
- **They had IG over the inputs for neurons in code but did not report it.** The same file implements `patching_effect_eap_ig_inputs`
  (node-level IG-inputs, standard form, 10 steps, `effect_method="ig-inputs"`) and a stub `patching_effect_conductance_inputs` (body
  `pass`). `scripts/case_studies/sva/make_plot.py` loads results named `EFFECTIG-INPUTS_USE_NEURONS..._DISABLE_STOP_GRAD` with the
  label "IG-inputs (acts.)", next to "RelP + IG (acts.)" (= "Linear + ST + IG", RelP rules with 10 steps) and "RelP, no half rule
  (acts.)"; `scripts/fc_evals/pair_combined.sh` has the IG-inputs neuron run commented out (`# run_experiment "$dataset" "IG-inputs
  baseline" "--steps 10 --use_neurons --use_mlp_acts --effect_method ig-inputs --disable_stop_grad"`). None of these three variants
  appears in the paper (v1, v2). In their implementation IG-inputs re-runs the full interpolation for every submodule (two traces per
  submodule), so it would cost about as much as IG over the activations (our reading).
- **Reviews.** The ICML 2026 OpenReview forum (id OrviwFWcN4) returned a browser-verification page and the API a challenge error; reviews
  could not be read (gap).
- **Does anyone run IG over the inputs for node / neuron selection and compare it with RelP or IG over the activations?**
  (a) MIB: NAP-IG (node-level IG-inputs) vs NAP at component level (heads / MLP blocks), not vs RelP or IG-activations at nodes.
  (b) Arora, Acharya et al. 2026 (Matryoshka attribution, Stanford; first author is also the first author of the RelP-neuron paper):
  node-level IG over inputs (m = 5, 10) vs RelP vs I×G on MIB, where nodes are heads, MLP blocks and the input; IG (m = 10) is closer to
  their method than RelP (gain +0.77 vs +1.33 CPR), i.e. IG over the inputs beats RelP at COMPONENT level there. Whether the same holds
  on the MIB+ neuron bases could not be read from the text (figures only). (c) Our project: IG over the inputs (both forms) vs RelP vs IG over the activations
  at expert-position and neuron level on 4 MoE + 2-3 dense models; and the authors'-code cross-check (`docs/relp_transluce_check.md`):
  with the interpolation actually applied, IG over the activations beats RelP on Arora et al.'s own faithfulness test on Qwen3-4B. No
  third-party paper compares IG-inputs and IG-activations for NEURON selection.

### 1.5 Attribution across discrete / switching computations (method side only)

**What the theory guarantees.**
- IG and conductance need F to be differentiable almost everywhere along the path: Sundararajan et al. (footnote) require that "the set
  of discontinuous points has measure zero" and note that networks "built out of Sigmoids, ReLUs, and pooling operators satisfy this
  condition". Lundstrom, Huang, Razaviyayn 2022: with such non-smooth units "IG(x,F) may fail to be Lipschitz continuous in x"; their
  uniqueness results need the non-analytic boundary to meet the path in a null set ("∂D∩Pγ is a null set"); conductance is a path method
  because H_j(γ) is a path, and "this path may not be monotone". Lundstrom & Razaviyayn 2023: "models using max or ReLU functions are not
  analytic"; for max(x1, x2) the IG integral along the diagonal is not well defined.
- A ReLU / SiLU gate is continuous, so the path integral still adds up; the gradient is merely discontinuous (ReLU) or smooth (SiLU).
  Top-k routing is different: when the top-k set switches at α*, the routed output jumps, so F itself has a jump. Xu et al. 2026
  (Proposition 1, App. A.4): along a piecewise-smooth path, f(1) − f(0) = ∫ f′ + Σ (jumps at selection boundaries); a Riemann sum of
  derivatives converges only to the integral term, "A nonzero net jump therefore remains outside that derivative approximation". More
  steps cannot fix this (their HVP20 ≈ HVP5).

**Measured in MoE models.**
- Nguyen 2026 (OLMoE-1B-7B, bf16, IG on input embeddings, zero baseline, right Riemann, 120 Natural Questions prompts; Qwen1.5-MoE-A2.7B
  and Mixtral-8x7B piloted with "the same qualitative behavior"): with top-k "recomputed" at every interpolation point the median
  completeness residual is 56 % / 121 % / 47 % at n = 20 / 50 / 200; with the selection from the real input replayed ("frozen"; gate
  weights still vary and carry gradient) 37 % (n = 50) and 17 % (n = 200); frozen < recomputed on 60/60 questions at n = 50 and 57/60 at
  n = 200; "The frozen residual does not reach zero, so freezing does not restore exact completeness." The paper treats freezing as a
  conditioning choice of the "attribution contract", and argues that judging MoE attributions by completeness alone would wrongly
  reject rankings that pass faithfulness tests. It proposes no straight-through, piecewise or switch-detecting integration.
- Xu et al. 2026 (Qwen3.6-35B-A3B, Gemma4-26B-A4B-it, 8 experts selected per routed layer; 158 MMLU-Pro / SuperGPQA / HLE questions;
  replace one active expert at three source layers by one of the 16 highest-scoring inactive experts; ground truth = native edited
  forward, change in logit(a) − logit(b); FP32): at least one downstream expert set changes in 91.5 % (Qwen) / 83.5 % (Gemma) of joint
  edits, 3.18 / 2.27 layers on average. Comparators: AtP (f′(0)), HVP1 (f′(0) + ½ f″(0)), HVP5 (5-step sum of first- and second-order
  terms with routers recomputed at each sample), IG5 ("five-point left-Riemann integrated gradients", no Hessian terms). Their
  predictor adds S_nat − S_fix, the difference between a compiled response model with downstream experts reselected vs fixed. MAE vs
  HVP5: Qwen 0.0626 → 0.0250 (MMLU-Pro, −60.0 %), 0.0500 → 0.0185, 0.0327 → 0.0125; Gemma 0.1144 → 0.0602 (−47.4 %), 0.0722 → 0.0412,
  0.0653 → 0.0507; on Gemma MMLU-Pro AtP 0.1478, IG5 0.1162 (IG5 beats HVP1 0.1209 there). Routing control: with downstream sets held
  fixed HVP5's MAE drops from 0.055332 to 0.000249 (Qwen) and 0.121509 to 0.001385 (Gemma) while mean |Δ| stays at 91.2 % / 92.8 %, i.e.
  derivative methods are accurate except for the switches. Ranking (24 questions, 32 joint candidates): Recall@5 63.3 % → 79.2 % (Qwen),
  78.3 % → 83.3 % (Gemma). BF16 runs show smaller gains (Qwen 0.1281 vs 0.1199; Gemma 0.1631 vs 0.1396, MMLU-Pro).
- AttnLRP (Achtibat et al. 2024) names MoE routing as a challenge and evaluates Mixtral-8x7B input attribution without a router rule
  (seed scan, [V] there; not re-read here).

**Gradients through discrete selection, from the training literature (no attribution evaluation).**
- Straight-through estimator: Bengio, Léonard, Courville 2013 "heuristically copies the gradient with respect to the stochastic output
  directly as an estimator" of the gradient w.r.t. the pre-threshold input.
- MoE training ignores the selection's gradient: "typical MoE training ... strategically neglects certain gradient terms" (Liu, Gao,
  Chen 2023, SparseMixer; midpoint-method approximation of those terms) [abstract]; routers receive "only a sparse backward update"
  (Panda et al. 2025, Default MoE: stand-in outputs, an EMA of expert outputs, for non-activated experts so that "the router [can]
  receive signals from every expert for each token") [abstract].
- These give attribution candidates for a router-aware gradient (straight-through for the top-k mask; default-vector outputs for
  unrouted experts) but nobody has evaluated them as attribution methods; our Phase-8 single-pass router-aware rules "change nothing",
  consistent with Xu et al.'s point that the error is the jump, not a missing local derivative.

**Saturation and gates in smooth networks.** DeepLIFT's rescale rule (Shrikumar, Greenside, Kundaje 2017) uses difference quotients
(f(z) − f(z̄))/(z − z̄) instead of derivatives (Ancona et al. Proposition 2), and "is most often a good approximation of Integrated
Gradients" but diverges with multiplicative interactions such as LSTM gates (Ancona et al.). The RelP half rule for gated MLPs is the
LRP answer to the same product problem (see the RelP / LRP file). EAP-GP's adaptive path addresses saturation, not switching.

**Reading for our setting (our synthesis).** (i) Along our input path the forward is natural, so top-k sets switch; the
path-integral (conductance) form books each unit's own jump as increment × trapezoid gradient, the standard form does not (its
gradient is 0 wherever the expert is not routed); neither books the jump that unit u causes in a LATER layer's routing (Xu et al.'s
missing term), which in our Phase-8 decomposition was 60-87 % of the Qwen3 early-site effect. (ii) Freezing the routing in the
FORWARD (Nguyen's "frozen") restores near-completeness for the frozen model, but then attributes a different function; our
"router frozen" variant freezes only the BACKWARD. (iii) The one method that captures downstream switches by construction is an exact
patch (or Xu et al.'s compiled response model); IG over the inputs captures them only through the forward values at the path points.

### 1.6 Cost accounting and cost-vs-quality comparisons

Conventions found:

| source | unit of cost | numbers |
|---|---|---|
| Nanda blog (2023) | forward / backward passes | attribution patching: "two forward and one backward pass" for all patches; activation patching: "a separate forward pass per activation patched"; estimated "30,000x speedup" for GPT-2 XL, 100-token prompt |
| Syed et al. 2023 | passes | "two forward passes and one backward pass"; ACDC's forward-pass count grows with nodes; no timings |
| Kramár et al. 2024 (AtP*) | **"Cost is measured in forward passes"**; verification counted per node; total = estimation + verification | AtP = 2 forward + 1 backward per prompt pair; QK fix < 2 forward passes; GradDrop adds L backward passes (reducible to (L+1)/2); no backward/forward ratio stated; curves of verified recall vs cost (a cost-quality frontier) on Pythia up to 12B |
| Hanna et al. 2024 | multiples of EAP | EAP-IG "is m times slower"; "EAP-IG is thus 5 times slower than EAP"; the activation variant is slower, its cost "scales with model depth" |
| Marks et al. 2024 | scaling | extra cost of IG over AtP "scales linearly in N and the serial depth of m's computation graph" |
| MIB 2025 | asymptotic forward passes | ActP O(n) (n = edges); AP O(1); AP-IG-inputs O(Z); AP-IG-activations O(Z·L); methods taking over a week excluded; UGS memory-bound |
| Jafari et al. 2025 (RelP) | passes | RelP "two forward passes and one backward pass", same as AtP; IG costs more (no runtime) |
| Arora et al. 2026 | backward passes | "IG is computed with 10 backward passes in our setup, while RelP requires only one backward pass"; their implementation "relies on serial calls to the torch.autograd.grad function which leads to low compute utilisation" |
| Shrikumar et al. 2018 | seconds | Neuron IG 564 s (n = 10) / 1083 s (n = 100) vs DeepLIFT 15.3 s, rescale-only 13.7 s, gradient × difference 13.8 s (MNIST, Colab) |
| Ghorbani & Zou 2020 | forward vs gradient passes | Neuron Shapley ~4.5×10⁷ forward passes vs conductance ~4.6×10⁷ gradient passes (Inception-v3) |
| Janizek et al. 2021 | forward passes | other pairwise interaction methods "require at least O(d^2) separate forward passes" |
| Zhang & Wang 2026 (HVP correction) | backward-pass units | AtP 1, standard HVP 2, MS-HVP 2K, IG S (per head per prompt); HVP = 1 forward + 2 backward ≈ 3× a backward; 2.8× wall-clock on Pythia-410M; matched-cost comparisons and an error-vs-backward-pass-cost figure (frontier) |
| Zhang, Zheng, Wang 2026 (Guided-AP) | seconds per layer and "checks" (exact measurements) | to reach 1 % mean relative error on Gemma-2-9B IOI: 2,416 checks, 2.08 s/layer vs 16.37 s/layer for plain verification (7.9×); singleton IG (4 points) ~74 s, MS-HVP (4 steps) ~132 s, selective HVP ~18.7 s per layer |
| Xu et al. 2026 | seconds | 32 joint edits: Qwen compile 67.3 s, HVP1 44.3 s, HVP5 219.7 s, forward 2.33 s; Gemma 68.9 / 10.7 / 52.4 / 2.10 s; "Direct edited forward execution is much cheaper than derivative computation" |
| Matryoshka (2026) | backward passes per task (figure); forward passes for interchange interventions | mask-learning sweeps "cost ≈50× as much as MAttr" |
| CircuitKIT (2026) | qualitative | EAP-GP "roughly twice as much as EAP-IG at the same step count"; ACDC "one forward pass per candidate edge" |
| BlackboxNLP 2025 shared task | none | "A factor we have not directly evaluated for is the time complexity of each method." |

**Frontiers / leaderboards.** Cost-quality curves exist only in AtP* (verified recall vs forward passes; AtP, AtP+QKfix, AtP*,
subsampling, blocks, hierarchical, iterative; no IG), Zhang & Wang 2026 (top-k relative error vs backward-pass cost; AtP, HVP, MS-HVP,
IG), Guided-AP (error vs checks / seconds; AtP, AtP*+AP, HVP variants, singleton IG) and Xu et al. (MAE plus seconds). The MIB
leaderboard ranks by CPR / CMD without a cost column (MIB gives only asymptotic classes; the live leaderboard page did not load for this
review); GIM claims "state-of-the-art results on the circuit localization track" and Matryoshka reports 5.6 vs 1.95 for the next entrant
on the edge-level leaderboard. **No source places RelP, AtP / AtP*, EAP-IG over inputs, IG over activations and exhaustive patching on
one cost axis; none does so for an MoE.** Two conventions coexist: forward-pass equivalents (AtP*, MIB, ACDC-style exact patching) and
backward-pass units (Arora, Zhang & Wang); none states a backward:forward ratio except implicitly (Zhang & Wang: HVP = 1 forward + 2
backward ≈ 3 backward). Recommendation for our paper: count forward-pass equivalents with backward = 2 forward stated explicitly as an
assumption, and also report measured GPU-seconds, since layer streaming makes our backward costs non-standard.

---

## 2. Annotated bibliography

Format: citation (venue as listed by Semantic Scholar / the paper; arXiv ID) - models, method, findings - relevance - status.

### 2.1 IG and attribution to internal units

- **Sundararajan, Taly, Yan 2017.** Axiomatic Attribution for Deep Networks. ICML 2017. arXiv:1703.01365.
  Image / text / chemistry models. Axioms sensitivity and implementation invariance; IG; completeness; path methods ("Integrated
  gradients is the unique path method that is symmetry-preserving"); Aumann-Shapley; 20-300 steps for completeness within 5 %; zero
  embedding baseline; discontinuities of measure zero allowed.
  *Relevance:* definition, completeness, step rule of thumb. *Status:* [read in full] (ar5iv, targeted).
- **Dhamdhere, Sundararajan, Yan 2019.** How Important Is a Neuron? ICLR 2019 (arXiv v1 2018 "under submission"). arXiv:1805.12233.
  Inception (ImageNet), sentiment CNN. Defines conductance (eqs. 2-3), layer-wise completeness, linearity, insensitivity; saturation
  example; compares with activation, gradient × activation, internal influence. Single-filter ablation Pearson: conductance 0.79,
  gradient × activation 0.92 ("artifactually" favoured by one-at-a-time ablations), internal influence 0.487, activation 0.07 (Inception);
  0.88 / 0.99 / −0.43 / 0.19 (sentiment). 3.7 filter ablations on average flip a prediction. Feature selection (Table 1, aggregate
  over 4 tasks, 20 features): conductance 87.79 vs gradient × activation 84.39, influence 72.50, activations 60.45.
  *Relevance:* our path-integral form = total conductance; single-unit ablations favour one-point methods. *Status:* [read in full] (PDF text).
- **Shrikumar, Su, Kundaje 2018.** Computationally Efficient Measures of Internal Neuron Importance. arXiv:1807.09946 (7 pages; no venue listed).
  MNIST CNN. Proves total conductance = path IG on the hidden layer (eq. 6); "Neuron Integrated Gradients" = the right-point sum eq. 7;
  removal test MAE: Neuron IG 457.9 (n = 10) / 458.5 (n = 100) vs DeepLIFT 422.2 (layer 1), 255.5 / 255.7 vs 145.7 (layer 2); runtime
  564 s / 1083 s vs ~15 s.
  *Relevance:* the cheap formula we and Arora et al. use for conductance; naming trap ("Neuron IG" ≠ Marks-style). *Status:* [read in full] (PDF text).
- **Leino, Sen, Datta, Fredrikson, Li 2018.** Influence-Directed Explanations for Deep Convolutional Networks. ITC 2018. arXiv:1802.03788.
  Internal (distributional) influence = path-averaged gradient at a hidden unit.
  *Relevance:* = our standard form without the difference factor. *Status:* [unverified] (definition read in Dhamdhere eq. 4).
- **Lundstrom, Huang, Razaviyayn 2022.** A Rigorous Study of Integrated Gradients Method and Extensions to Internal Neuron Attributions.
  ICML 2022. arXiv:2202.11912. Gaps in IG uniqueness claims, extra axiom (non-decreasing positivity), Lipschitz failures with ReLU / max,
  internal neuron attribution = conductance on a possibly non-monotone path.
  *Relevance:* theory for conductance of hidden units and non-smooth models. *Status:* [read in full] (first ~74 % of the HTML).
- **Lundstrom, Razaviyayn 2023.** A Unifying Framework to the Analysis of Interaction Methods using Synergy Functions. ICML 2023 (PMLR 202);
  arXiv:2305.03100 ("Distributing Synergy Functions..."). Gradient-based methods are determined by their action on monomials; IG splits in
  proportion to exponents, Shapley equally; Integrated Hessians spreads to all subsets; Shapley-Taylor top-distributing; IG = Aumann-Shapley.
  *Relevance:* how IG shares AND / OR joint effects. *Status:* [read in full] (first ~68 % of the HTML).
- **Ancona, Ceolini, Öztireli, Gross 2018.** Towards better understanding of gradient-based attribution methods for Deep Neural Networks.
  ICLR 2018. arXiv:1711.06104. ε-LRP = gradient × input for ReLU nets; DeepLIFT rescale = difference × modified gradient, "most often a
  good approximation of Integrated Gradients", diverges with multiplicative gates; Sensitivity-n; Proposition 4 (all n only for linear models).
  *Relevance:* formal reason single patches and set tests cannot both match any additive attribution; LRP / RelP link. *Status:* [read in full] (ar5iv, targeted).
- **Shrikumar, Greenside, Kundaje 2017.** Learning Important Features Through Propagating Activation Differences (DeepLIFT). ICML 2017. arXiv:1704.02685.
  *Relevance:* difference-quotient rules as the one-pass alternative to IG. *Status:* [unverified] (metadata; content via Ancona and Shrikumar 2018).
- **Dai, Dong, Hao, Sui, Chang, Wei 2022.** Knowledge Neurons in Pretrained Transformers. ACL 2022. arXiv:2104.08696.
  BERT. IG over one FFN neuron's activation from 0 to its value, m = 20; motivates IG by the two axioms.
  *Relevance:* earliest IG-over-activations neuron selection in transformers (zero baseline). *Status:* [read in full] (ar5iv, targeted).
- **Sundararajan, Najmi 2020.** The many Shapley values for model explanation. ICML 2020. arXiv:1908.08474. Different Shapley operationalisations
  give different results; Baseline Shapley (BShap) with a uniqueness result; contrasted with IG as "another extension of Shapley value to the
  continuous setting". *Relevance:* baseline-Shapley = the natural set-level reference for a counterfactual pair. *Status:* [abstract].
- **Aumann, Shapley 1974.** Values of Non-Atomic Games. Princeton University Press. *Relevance:* origin of IG's cost-sharing rule. *Status:* [unverified].
- **Swain, Singhi 2024.** Riemann Sum Optimization for Accurate Integrated Gradients Computation (RiemannOpt). NeurIPS 2024 workshop (Interpretable AI).
  arXiv:2410.04118. Optimised sample points; "up to 20% improvement in Insertion Scores", cost down "by up to four folds". *Relevance:* quadrature choice. *Status:* [abstract].
- **Suzuki, Hino, Murata 2026.** LIG: Layer-wise Integrated Gradients for Within-Layer Flow Analysis in Transformers. arXiv:2606.21564.
  BERT-base; set-to-set IG at attention / MLP boundaries composed LRP-style. *Relevance:* another "IG on internals" variant (module-local
  baselines). *Status:* [abstract].

### 2.2 Interactions, joint effects, Shapley references

- **Janizek, Sturmfels, Lee 2021.** Explaining Explanations: Axiomatic Feature Interactions for Deep Networks. JMLR 22. arXiv:2002.04138.
  Integrated Hessians (IG of IG); interaction completeness; SoftPlus replaces ReLU; < 300 samples, often ~50; other pairwise methods need
  O(d²) forward passes. *Relevance:* candidate pairwise-interaction reference for early-site experts. *Status:* [read in full] (first ~74 %).
- **Sundararajan, Dhamdhere, Agarwal 2020.** The Shapley Taylor Interaction Index. ICML 2020. arXiv:1902.05622. Interactions up to order k;
  interaction distribution axiom; Taylor series of the multilinear extension. *Relevance:* set-level reference. *Status:* [abstract].
- **Ghorbani, Zou 2020.** Neuron Shapley: Discovering the Responsible Neurons. NeurIPS 2020. arXiv:2002.09815.
  Inception-v3, SqueezeNet. Shapley values of filters via bandit sampling vs conductance: removing 30 top Shapley filters → random
  accuracy, conductance needs ~2×; top-10 / 20 Shapley 74 % → 38 % / 8 %; class-specific conductance 64 % / 40 % vs Shapley 20 % / 8 %;
  ~4.5×10⁷ forward vs ~4.6×10⁷ gradient passes. *Relevance:* the only empirical IG-family-vs-Shapley comparison on model components found;
  removal-based (Sensitivity-K) test favours Shapley. *Status:* [read in full] (ar5iv, targeted).
- **Held, Yang 2023.** Shapley Head Pruning: Identifying and Removing Interference in Multilingual Transformers. EACL 2023. arXiv:2210.05709.
  Shapley values of attention heads (gated heads, permutation sampling). *Relevance:* Shapley over transformer components exists; no IG
  comparison seen. *Status:* [unverified] (metadata + search snippet).
- **Heimersheim, Nanda 2024.** How to use and interpret activation patching. arXiv:2404.15255.
  Denoising = sufficiency, noising = necessity, "not just symmetric mirrors"; AND / OR examples; backups as OR gates; recommends
  corrupted-prompt patching over zero / mean ablation; attribution patching as a speed-up only. *Relevance:* AND / OR vocabulary for
  single patches vs IG. *Status:* [read in full].
- **Vaidyanathan, Arbour, Mueller, Niekum, Jensen 2026.** The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching.
  arXiv:2606.27510. GPT-2 IOI; interaction term INT in every patch estimate; scales with clean-patched distance, negligible when locally
  affine. *Relevance:* theory for why large early-site single patches mislead. *Status:* [abstract].
- **Vaidyanathan, Urbaniak, Bunnapradist, Naim, Waxman 2026.** Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models.
  arXiv:2610.04017. WISE estimands over sets of causes and witnesses; JuntaLearner beats attribution baselines on CRS (S2 citation
  context: compared with signed exact per-head NIE, EAP, EAP-IG, MAttr). *Relevance:* set-level, interaction-aware alternative to IG. *Status:* [abstract].
- **Gong et al. 2026.** Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits. arXiv:2607.01940 (v3).
  GPT-2 small IOI, 8 other models; backup recovery ROC-AUC 0.941 vs 0.815 for the best intact-state attribution baseline (S2 context: the
  baselines include AtP, EAP-IG with five steps, AtP* GradDrop). *Relevance:* OR / backup blind spot of all single-state attributions. *Status:* [abstract].

### 2.3 Attribution patching family and gradient circuit discovery

- **Nanda 2023.** Attribution Patching: Activation Patching At Industrial Scale. Blog post (neelnanda.io), page dated "Feb 4" (year not shown; cited as 2023 by later papers).
  Linearisation at the corrupted prompt; 2 forward + 1 backward; "works badly for residual streams and MLP0"; IG named "my favourite" for
  internals. *Relevance:* origin of AtP and of the early-layer failure. *Status:* [read in full].
- **Syed, Rager, Conmy 2024.** Attribution Patching Outperforms Automated Circuit Discovery. BlackboxNLP 2024 (arXiv 2023). arXiv:2310.10348.
  GPT-2 small (IOI, Greater-Than), Docstring model. EAP at the clean run; best AUC on IOI / Greater-Than, ACDC wins Docstring; R² = 0.27
  vs activation patching, slope 0.531. *Relevance:* EAP baseline; clean-point linearisation. *Status:* [read in full].
- **Kramár, Lieberum, Shah, Nanda 2024.** AtP*: An efficient and scalable method for localizing LLM behaviour to components. arXiv:2403.00745.
  Pythia 410M-12B; NeuronNodes, AttentionNodes; failure modes attention saturation and cancellation; QK fix, GradDrop; cost in forward
  passes; verified-recall-vs-cost curves; MLP linearisation "may be fairly bad in some cases"; no IG. *Relevance:* cost convention and the
  only large-scale AtP frontier. *Status:* [read in full].
- **Hanna, Pezzelle, Belinkov 2024.** Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms. COLM 2024
  [venue unverified; S2 lists arXiv]. arXiv:2403.17806. GPT-2 small, six tasks (+ GPT-2 XL, Pythia-2.8B in App. K). EAP-IG (input
  embeddings, m = 5); faithfulness over overlap; EAP-IG vs activation patching Pearson consistently above 0.8; step ablation; Marks-style
  activation variant similar but slower; clean-corrupted baseline strong. *Relevance:* our standard form. *Status:* [read in full].
- **Marks, Rager, Michaud, Belinkov, Bau, Mueller 2025.** Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in
  Language Models. ICLR 2025. arXiv:2403.19647. Pythia-70M, Gemma-2-2B; SVA templates; IG over each node's own activation (eq. 4, N = 10);
  AtP underestimates layer-0 MLP and early residual nodes, IG fixes it (App. H); faithfulness / completeness with mean ablation.
  *Relevance:* IG over the activations; the early-layer failure. *Status:* [read in full].
- **Miller, Chughtai, Saunders 2024.** Transformer Circuit Faithfulness Metrics are not Robust. COLM 2024 (acknowledges COLM reviewers;
  S2 lists arXiv). arXiv:2407.08734. Faithfulness depends on ablation type, node / edge, positions, averaging order; AutoCircuit library
  (its `mask_gradient_prune_scores` with `integrated_grad_samples` is the "Miller et al. variant" of Hanna et al.). *Relevance:* evaluation
  fragility; joint mask-IG. *Status:* [read in full] + code read.
- **Zhang L., Dong, Zhang Z., Yang, Hu, Liu, Zhou, Wang 2025.** EAP-GP: Mitigating Saturation Effect in Gradient-based Automated Circuit
  Identification. NeurIPS 2025 (per S2 and 2609.35890's reference list). arXiv:2502.06852. GPT-2 S / M / XL, six datasets; adaptive path;
  faithfulness gains "up to 17.7%". *Relevance:* adaptive-path IG. *Status:* [abstract].
- **Elimadi 2026.** Representational Simplicity and Circuit Size Dissociate in a Threshold-Dependent Way. arXiv:2609.35890 (v2; "Under
  review at ICLR 2027"). GPT-2 small standard vs adversarially trained; EAP-IG (m = 5); App. G EAP-GP pilot on IOI / Greater-Than (32,491
  edges): area under the faithfulness curve on IOI EAP-GP −0.97 / −0.70 vs EAP-IG 0.87 / 0.60; "EAP-GP did not outperform EAP-IG on our graph
  for either task or model"; no reference implementation existed; "a genuine implementation bug ... cannot be ruled out". *Relevance:* the
  "EAP-GP non-replication" of the seed scan is this appendix, a pilot, not a replication study. *Status:* [read in full] (App. G).
- **Jafari, Eberle, Khakzar, Nanda 2025.** RelP: Faithful and Efficient Circuit Discovery via Relevance Patching. NeurIPS 2025 Mechanistic
  Interpretability Workshop. arXiv:2508.21258. GPT-2 S/M/L, Pythia-70M/410M, Qwen2-0.5B/7B, Gemma2-2B; 100 IOI pairs; PCC with activation
  patching AtP / RelP, e.g. MLP outputs GPT-2 large 0.006 / 0.956, Qwen2-7B residual 0.230 / 0.549; IG (10 steps) only in the SFC
  comparison (Pythia-70M SVA), where RelP's faithfulness is "comparable"; 2 forward + 1 backward. *Relevance:* the RelP baseline.
  *Status:* [read in full].
- **Arora, Wu, Steinhardt, Schwettmann 2026.** Language Model Circuits Are Sparse in the Neuron Basis. ICML 2026 (spotlight; PMLR 306).
  arXiv:2601.22594 (v1 Jan 2026, v2 Jun 2026). Llama-3.1-8B (SVA, capitals), Gemma-2 2B / 9B (App. E); RelP vs IG-activations at
  neuron level: "RelP outperforms IG in almost all settings"; ~200 MLP-activation neurons for near-perfect faithfulness / completeness;
  App. A IG operationalisations; App. B half rule; App. C MIB CMD (numbers in 1.3). *Relevance:* the paper whose node-level IG choice we
  question. *Status:* [read in full] (v2 both halves; v1 first half) + code read.
- **Arora, Wu, Steinhardt, Schwettmann 2026.** ADAG: Automatically Describing Attribution Graphs. arXiv:2604.07615. Llama 3.1 8B Instruct,
  Qwen3 32B; RelP node and edge attributions; the tracing algorithm "identified to be optimal in" Arora et al. (2026). *Relevance:* the
  same group's pipeline uses RelP, not IG. *Status:* [read in full] (first ~72 %).
- **Edin, Christensen, Csordás, Ruotsalo, Wu, Maistro, Huang, Maaløe 2025.** Correcting Gradient-Based Circuit Localization via
  Interaction-Aware Backpropagation (GIM). arXiv:2505.17630 (v4 2026). Attention self-repair makes gradients vanish ("softmax
  redistribution"); claims state of the art on MIB circuit localization. *Relevance:* another one-pass modified-gradient competitor. *Status:* [abstract].
- **Zhang, Wang 2026.** When Attribution Patching Lies: Diagnosis and a Second-Order Correction. arXiv:2606.09899 (v2). GPT-2, Pythia
  410M / 2.8B, Qwen2.5-1.5B, Gemma 2B / 9B, Llama-3.1-8B; error = ½ δᵀHδ + higher order, network-level Hessian 22-66× local curvature;
  HVP correction; top-5 relative error Pythia-410M IOI AtP 22.34 %, HVP 47.48 %, MS-HVP (K = 5) 18.03 %, IG (S = 10) 17.26 %; GPT-2 IOI
  18.07 / 12.00 / 2.97 / 3.30 %; matched-cost comparisons. *Relevance:* per-unit IG vs second-order corrections at matched cost.
  *Status:* [read in full] (first ~57 % of the HTML).
- **Zhang, Zheng, Wang 2026.** Correcting Attribution Patching with a Few Exact Measurements (Guided-AP). arXiv:2610.27393. Gemma-2-9B,
  Qwen3-14B / 32B (MLP neurons), Qwen3-8B, Qwen2.5-7B-Instruct (heads); IOI, factual completion, SVA; pilot exact checks shift AtP
  estimates; Gemma-2-9B relative AP error Guided-AP 0.952 / 1.230 / 0.723 % vs plain AtP 1.474 / 1.828 / 1.404 %, singleton IG (4 points)
  1.313 / 1.757 / 0.924 %. *Relevance:* closest to "nominate then patch"; optimises estimation error, not set selection. *Status:* [read in full] (first ~82 %).
- **Arora, Acharya, Hu, Zhang, Goodman, Jurafsky, Potts 2026.** Matryoshka attribution: Learning to attribute language model outputs to
  representations and weights. arXiv:2609.25518. MIB / MIB+ (GPT-2 small, Qwen2.5-0.5B, Gemma-2-2B, Llama-3.1-8B); learned nested masks;
  baselines I×G, IG (inputs, m = 5 / 10 / 30), interchange interventions, EG, GIM, AttnLRP, RelP; standard form vs conductance "seem to
  strongly agree on MIB"; edge-level leaderboard 5.6 vs 1.95. *Relevance:* only other node-level IG-inputs vs RelP comparison; claims the two
  IG forms agree (our data disagree for MoE / early sites). *Status:* [read in full] (both halves; tables partly figures only).
- **Goldowsky-Dill, MacLeod, Sato, Arora 2023.** Localizing Model Behavior with Path Patching. arXiv:2304.05969. *Relevance:* exact path-level
  interventions. *Status:* [abstract].
- **Conmy, Mavor-Parker, Lynch, Heimersheim, Garriga-Alonso 2023.** Towards Automated Circuit Discovery for Mechanistic Interpretability
  (ACDC). NeurIPS 2023. arXiv:2304.14997. GPT-2 small Greater-Than: 68 of 32,000 edges, 5/5 component types. *Relevance:* exact-pruning
  baseline. *Status:* [abstract].
- **Wang, Variengien, Conmy, Shlegeris, Steinhardt 2023.** Interpretability in the Wild: a Circuit for Indirect Object Identification in
  GPT-2 Small. ICLR 2023. arXiv:2211.00593. *Relevance:* path patching origin, backups. *Status:* [unverified] (metadata; content via the seed scan).

### 2.4 Benchmarks, stability, toolkits

- **Mueller, Geiger, Wiegreffe, Arad, ..., Belinkov 2025.** MIB: A Mechanistic Interpretability Benchmark. ICML 2025. arXiv:2504.13151 (v2).
  GPT-2 small, Qwen-2.5 0.5B, Gemma-2 2B, Llama-3.1 8B, InterpBench; circuit localization (CPR, CMD) and causal variable tracks; EAP-IG-inputs
  best on average, EAP-IG-activations best AUROC on InterpBench (0.81), CF > mean ≈ optimal ablation, node circuits poor, EActP "does not
  always perform best"; cost classes. *Relevance:* the standard benchmark and naming; per-model numbers in 1.3. *Status:* [read in full].
- **Arad, Belinkov, Chen, Kim, Mohebbi, Mueller, Sarti, Tutek 2025.** Findings of the BlackboxNLP 2025 Shared Task: Localizing Circuits and
  Causal Variables in Language Models. BlackboxNLP 2025. arXiv:2511.18409. Three teams, eight methods; ensembles (Mondorf et al.), bootstrapped
  sign-consistency + ILP (Nikankin et al.), Isolating Path Effects (Brunello et al.); IOI GPT-2 CPR EAP-IG-inputs 1.85, Hybrid-Ens 2.43, IPE
  2.24; "there is no clear winner"; time complexity not evaluated. *Relevance:* state of the leaderboard; no IG-setting findings. *Status:* [read in full].
- **Mondorf et al. 2025.** BlackboxNLP-2025 MIB Shared Task: Exploring Ensemble Strategies for Circuit Localization Methods. BlackboxNLP 2025.
  arXiv:2510.06811. Parallel ensembles of EAP / EAP-IG-inputs / EAP-IG-activations scores; EAP-IG warm start for edge pruning. *Relevance:*
  combining attribution methods. *Status:* [abstract].
- **Méloux, Portet, Peyrard 2025.** Mechanistic Interpretability as Statistical Estimation: A Variance Analysis. arXiv:2510.00845 (v4 2026).
  GPT-2 small, Llama-3.2-1B (+Instruct); IOI, SVA, Greater-Than; EAP, EAP-IG (inputs / activations), clean-corrupted; bootstrap Jaccard
  0.561 (CV 0.335); EAP adds variance over exact CMA (CV > 1 vs ≈ 0.5); "different EAP variants are not converging on the same circuit";
  ablation type and aggregation change circuits. *Relevance:* stability reporting; bf16 / noise-floor argument. *Status:* [read in full].
- **Wu, Tonin, Cevher 2026.** Demystifying Variance in Circuit Discovery of LLMs. arXiv:2606.16920. Resampling, rephrasing and sample-wise
  variance of EAP-IG; CEAP. *Relevance:* stability. *Status:* [abstract].
- **Seth, Gosalia, Kasliwal, Sankarapu 2026.** CircuitKIT: Circuit Discovery, Evaluation, and Application Toolkit for Mechanistic
  Interpretability. arXiv:2607.19317. Stable: eap-ig, eap, eap-gp, acdc, ibcircuit, cdt; research: eap-ig-activations, eap-clean-corrupted,
  eap-exact, atp-gd, relp, peap, eap-ifr; "EAP-IG is the recommended default"; TransformerLens models, no MoE; no cost table. *Relevance:*
  which methods a reviewer expects. *Status:* [read in full] (first ~61 %).
- **Senthil Kumar 2026.** Circuit Condensation: Post-Training that Concentrates a Behavior's Causal Circuit. arXiv:2608.27254 (v2). EAP, EAP-IG,
  EAP-GP as frozen baselines on GPT-2 small, Llama-3.2, Gemma-3, Qwen3 0.6-4B; EAP-GP audited against exact single-edge patching (App. C, not
  read). *Relevance:* another independent EAP-GP use. *Status:* [read in full] (first ~57 %).

### 2.5 Discrete selection, routing, gradient estimators

- **Nguyen 2026.** The Attribution Contract for Generative Language Models. arXiv:2605.23080 (v3 Aug 2026). OLMoE-1B-7B (bf16), Qwen1.5-MoE and
  Mixtral pilots, masked diffusion models; IG over input embeddings with zero baseline; MoE completeness residual recomputed vs frozen
  routing (numbers in 1.3 / 1.5); self-attribution ~29 % of mass. *Relevance:* closest prior work on IG with frozen vs recomputed routing.
  *Status:* [read in full].
- **Xu, Zhang, Zhao, Liu 2026.** Understanding MoE Decisions Beyond Gradients. arXiv:2611.26075 (v1, 19 Nov 2026). Qwen3.6-35B-A3B,
  Gemma4-26B-A4B-it; expert replacement; jump term outside any derivative sum; routing-aware predictor (numbers in 1.5). *Relevance:* the
  routing-switch channel of our Phase 8, formalised; IG5 included as a baseline. *Status:* [read in full].
- **Bengio, Léonard, Courville 2013.** Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.
  arXiv:1308.3432. Straight-through estimator. *Relevance:* candidate gradient through top-k masks. *Status:* [abstract].
- **Liu, Gao, Chen 2023.** Sparse Backpropagation for MoE Training (SparseMixer). arXiv:2310.00811. *Relevance:* neglected routing gradient
  terms and their approximation. *Status:* [abstract].
- **Panda, Baherwani, Sarwar, Thérien, Sahu, Goldstein, Chakraborty 2025.** Dense Backpropagation Improves Training for Sparse
  Mixture-of-Experts (Default MoE). NeurIPS 2025. arXiv:2504.12463. *Relevance:* default outputs for unrouted experts = a possible
  attribution baseline for unrouted units. *Status:* [abstract].
- **Achtibat et al. 2024.** AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers. ICML 2024. arXiv:2402.05602.
  *Relevance:* LRP on Mixtral without a router rule. *Status:* [unverified] here (seed scan read it).

### 2.6 Code read for this review

- `TransluceAI/circuits` @ 2d215d4 (local clone `/home/ubuntu/ext/TransluceAI_circuits`): `circuits/evals/nap.py`, `circuits/core/jvp.py`,
  `circuits/evals/base.py`, `scripts/fc_evals/pair_combined.sh`, `scripts/case_studies/sva/make_plot.py`.
- `saprmarks/feature-circuits` `attribution.py` (`_pe_ig`, `_pe_attrib`, `_pe_exact`, `jvp`).
- `hannamw/EAP-IG` `src/eap/attribute.py`, `src/eap/utils.py` (`get_scores_eap_ig`, `get_scores_ig_activations`, `gradient_hook`).
- `UFO-101/auto-circuit` `auto_circuit/prune_algos/mask_gradient.py` (`mask_gradient_prune_scores`).

---

## 3. What our results add to, or contradict in, this literature

Our numbers below are from `results/sections/relp_moe_p9.md`, `results/tables/relp_moe_p9_cmp.md` and the authors'-code cross-check
summarised in `CLAUDE.md` (`docs/relp_transluce_check.md`).

1. **IG over the inputs as the best selector: agrees with MIB, Hanna et al. and Matryoshka; new for MoE units and neurons.** MIB finds
   EAP-IG-inputs best on average (edges, dense models); Matryoshka finds node-level IG over the inputs ahead of RelP on MIB components.
   We find IG over the inputs the best expert-position selector under the held-out denoising swap on all four MoE models (SVA, K = 20:
   0.96 / 0.99 / 0.99 / 0.94 vs RelP 0.79 / 0.94 / 0.64 / 0.89) and in 24 of 31 other-task cells. No prior work tests any IG variant on
   MoE units against exhaustive expert patching.
2. **Contradicts the node-level "RelP > IG" of Arora et al. as a general statement.** Their IG is IG over the ACTIVATIONS; their paper
   never reports IG over the inputs for neurons (their code has it, commented out of the run script). Our cross-check: their IG baseline
   collapses to the plain gradient under their locked nnsight; with the interpolation applied, IG over the activations beats RelP on their
   own faithfulness test on Qwen3-4B (K = 50 / 100 / 200: 0.26 / 0.53 / 0.98 vs 0.07 / 0.14 / 0.69). This must be stated with the
   version caveat (one dense model, their environment) until the Llama-3.1-8B run.
3. **The early-site miss is the known AtP failure, now quantified and shown to survive RelP's rules.** Nanda's blog ("works badly for
   residual streams and MLP0"), Marks et al. App. H (layer-0 MLP and early residual underestimated, IG fixes it) and Hanna et al.'s
   zero-gradient motivation anticipate it in dense models. We quantify it per method on MoE and dense models (share of the exact layer
   0-2 effect: RelP 0.03-0.06, plain gradient 0.00-0.02; 8-step frozen-router path 0.68-1.50; IG standard 0.74-0.97; path-integral
   1.11-1.53) and show that RelP's rules applied ALONG the same path still give only 0.10-0.22 (Mistral-7B 0.53): the damping comes from
   the rules (half rule, frozen SiLU gate), which no paper reports. It is not MoE-specific (dense Qwen3-4B, RelP 0.03).
4. **The two IG forms do NOT agree in our setting, contrary to Matryoshka's "seem to strongly agree on MIB".** Early-site share standard
   vs path-integral 0.78 vs 1.53 (Qwen3-30B-A3B), 0.75 vs 1.28 (Mixtral-8x7B), 0.97 vs 1.50 (Qwen3-4B); top-20 overlap with exhaustive
   patches 0.56 vs 0.34 (Qwen3), 0.79 vs 0.75 (Qwen3-4B). Matryoshka's own explanation ("the per-step activation delta when interpolating
   inputs does not vary substantially") names the condition that fails here: at the early subject site the unit's activation changes
   non-uniformly along the input path (our path-step check: the step of F builds up over the first ~4 layers), and MoE units jump when
   top-k sets switch. Both forms rank well; only conductance is complete per layer.
5. **Exhaustive single patches are a biased reference, as the attribution theory predicts.** Dhamdhere et al. ("ablations
   artifactually favor gradient*activation"), Ancona et al. (Proposition 4: Sensitivity-1 and Sensitivity-N together only for linear
   models), Vaidyanathan et al. 2026 (interaction term in every patch, growing with patch distance) and Neuron Shapley (removal tests
   favour Shapley over conductance) all predict our pattern: RelP / the plain gradient agree best with single patches (top-20 overlap
   0.86-0.96), IG least (0.22-0.79), yet IG selects the best sets. Our bf16 noise floor (Qwen3-30B-A3B 0.20 logits; vanishes in fp32)
   adds a numerical reason that the stability papers (Méloux et al.; Wu et al.) do not discuss.
6. **Routing: complementary to Nguyen 2026 and Xu et al. 2026, not overlapping in what is measured.** Nguyen measures completeness of
   input-token IG on OLMoE (recomputed routing residual 47-121 %, frozen 17-37 %); Xu et al. measure prediction error of single expert
   replacements in two top-8 models and formalise the jump term. Neither evaluates selection quality, compares against exhaustive
   expert patching, uses counterfactual pairs, or covers top-2 models. Our results: (a) IG over the inputs with routing RECOMPUTED in
   the forward is the best selector even though its completeness is not guaranteed (consistent with Nguyen's remark that completeness
   alone would wrongly reject good rankings); (b) our Phase-8 decomposition (later top-k switches 60-87 % of the Qwen3 early-site
   effect) is Xu et al.'s jump term measured at the subject site; (c) single-pass router-aware rules change nothing (Phase 8), as Xu et
   al.'s Proposition 1 implies; (d) OLMoE has no early site and all methods agree, so Nguyen's OLMoE-only MoE result cannot show the
   selection consequence that Qwen3 and the Mixtrals show.
7. **Steps.** Hanna et al. (m > 2 enough for faithful circuits) and our ranking stability (Pearson 0.96-0.99 between 8, 16 and 32 steps)
   agree; our early-site magnitudes do not converge by 8 steps (simple: 1.34 → 1.99 → 1.88 at 8 / 16 / 32), in line with Nguyen's
   non-monotone residuals and Xu et al.'s HVP20 ≈ HVP5. IG over the activations: completeness 0.99 in OLMoE (10 steps, Pearson over pair ×
   layer) vs 0.56 / 0.74 in Qwen3 (5 steps); no paper reports completeness of IG over the activations on an MoE.
8. **Cost: the first frontier with every method family on MoE models.** Seconds per task (mean of 4 SVA tasks; `relp_moe_p9_cmp.md`):
   Qwen3-30B-A3B RelP 57, exhaustive patching 505, IG over inputs (8 steps) 281, IG over activations 1890; Mixtral-8x7B 77 / 330 / 623 /
   5881; Mixtral-8x22B RelP 263, exhaustive 1874, IG inputs 4528; OLMoE 15 / 56 / 63 / 208; dense Qwen3-4B 14 / 57 / 50. Two points are new
   relative to the cost literature: in a layer-streamed engine, batched exhaustive single-expert patching is CHEAPER than 8-step IG over
   the inputs on the Mixtrals, so MIB's asymptotic classes (exact O(n) vs IG O(Z)) do not predict wall-clock order at expert granularity;
   and IG over the activations costs 3-10× IG over the inputs, matching MIB's O(Z·L) vs O(Z).
9. **Nominate-then-patch adds nothing for selection (ours) vs Guided-AP improves estimation (Zhang et al. 2026).** Different targets:
   Guided-AP corrects per-unit effect estimates; re-ranking RelP's top 50 by exact single patches reproduces the single-patch list, whose
   failure is the joint-effect blindness of item 5, not estimation error.
10. **Naming for the paper.** Use "IG over the inputs, standard form (EAP-IG / IG-inputs; Hanna et al. 2024)", "IG over the inputs,
    conductance form (Dhamdhere et al. 2019; computed as in Shrikumar et al. 2018)" and "IG over the activations (Marks et al. 2025;
    knowledge-neuron form of Dai et al. 2022 with a counterfactual baseline)"; state quadrature (trapezoid, 8 steps), endpoints (B → A,
    both included) and that top-k is recomputed in the forward and not differentiated.

---

## 4. BibTeX

```bibtex
@inproceedings{sundararajan2017axiomatic,
  title={Axiomatic Attribution for Deep Networks},
  author={Sundararajan, Mukund and Taly, Ankur and Yan, Qiqi},
  booktitle={Proceedings of the 34th International Conference on Machine Learning (ICML)},
  year={2017},
  eprint={1703.01365},
  archivePrefix={arXiv}
}
@inproceedings{dhamdhere2019important,
  title={How Important Is a Neuron?},
  author={Dhamdhere, Kedar and Sundararajan, Mukund and Yan, Qiqi},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2019},
  eprint={1805.12233},
  archivePrefix={arXiv}
}
@article{shrikumar2018computationally,
  title={Computationally Efficient Measures of Internal Neuron Importance},
  author={Shrikumar, Avanti and Su, Jocelin and Kundaje, Anshul},
  journal={arXiv preprint arXiv:1807.09946},
  year={2018}
}
@inproceedings{leino2018influence,
  title={Influence-Directed Explanations for Deep Convolutional Networks},
  author={Leino, Klas and Sen, Shayak and Datta, Anupam and Fredrikson, Matt and Li, Linyi},
  booktitle={IEEE International Test Conference (ITC)},
  year={2018},
  eprint={1802.03788},
  archivePrefix={arXiv},
  note={Not opened in this review}
}
@inproceedings{lundstrom2022rigorous,
  title={A Rigorous Study of Integrated Gradients Method and Extensions to Internal Neuron Attributions},
  author={Lundstrom, Daniel and Huang, Tianjian and Razaviyayn, Meisam},
  booktitle={Proceedings of the 39th International Conference on Machine Learning (ICML)},
  year={2022},
  eprint={2202.11912},
  archivePrefix={arXiv}
}
@inproceedings{lundstrom2023unifying,
  title={A Unifying Framework to the Analysis of Interaction Methods using Synergy Functions},
  author={Lundstrom, Daniel and Razaviyayn, Meisam},
  booktitle={Proceedings of the 40th International Conference on Machine Learning (ICML)},
  series={PMLR},
  volume={202},
  year={2023},
  eprint={2305.03100},
  archivePrefix={arXiv}
}
@inproceedings{ancona2018towards,
  title={Towards Better Understanding of Gradient-Based Attribution Methods for Deep Neural Networks},
  author={Ancona, Marco and Ceolini, Enea and {\"O}ztireli, Cengiz and Gross, Markus},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2018},
  eprint={1711.06104},
  archivePrefix={arXiv}
}
@inproceedings{shrikumar2017learning,
  title={Learning Important Features Through Propagating Activation Differences},
  author={Shrikumar, Avanti and Greenside, Peyton and Kundaje, Anshul},
  booktitle={Proceedings of the 34th International Conference on Machine Learning (ICML)},
  year={2017},
  eprint={1704.02685},
  archivePrefix={arXiv}
}
@inproceedings{dai2022knowledge,
  title={Knowledge Neurons in Pretrained Transformers},
  author={Dai, Damai and Dong, Li and Hao, Yaru and Sui, Zhifang and Chang, Baobao and Wei, Furu},
  booktitle={Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year={2022},
  eprint={2104.08696},
  archivePrefix={arXiv}
}
@inproceedings{sundararajan2020many,
  title={The Many Shapley Values for Model Explanation},
  author={Sundararajan, Mukund and Najmi, Amir},
  booktitle={Proceedings of the 37th International Conference on Machine Learning (ICML)},
  year={2020},
  eprint={1908.08474},
  archivePrefix={arXiv}
}
@book{aumann1974values,
  title={Values of Non-Atomic Games},
  author={Aumann, Robert J. and Shapley, Lloyd S.},
  publisher={Princeton University Press},
  year={1974}
}
@article{swain2024riemann,
  title={Riemann Sum Optimization for Accurate Integrated Gradients Computation},
  author={Swain, Swadesh and Singhi, Shree},
  journal={arXiv preprint arXiv:2410.04118},
  note={Interpretable AI: Past, Present and Future Workshop at NeurIPS 2024},
  year={2024}
}
@article{suzuki2026lig,
  title={{LIG}: Layer-wise Integrated Gradients for Within-Layer Flow Analysis in Transformers},
  author={Suzuki, Eito and Hino, Hideitsu and Murata, Noboru},
  journal={arXiv preprint arXiv:2606.21564},
  year={2026}
}
@article{janizek2021explaining,
  title={Explaining Explanations: Axiomatic Feature Interactions for Deep Networks},
  author={Janizek, Joseph D. and Sturmfels, Pascal and Lee, Su-In},
  journal={Journal of Machine Learning Research},
  volume={22},
  year={2021},
  eprint={2002.04138},
  archivePrefix={arXiv}
}
@inproceedings{sundararajan2020shapley,
  title={The Shapley Taylor Interaction Index},
  author={Sundararajan, Mukund and Dhamdhere, Kedar and Agarwal, Ashish},
  booktitle={Proceedings of the 37th International Conference on Machine Learning (ICML)},
  year={2020},
  eprint={1902.05622},
  archivePrefix={arXiv}
}
@inproceedings{ghorbani2020neuron,
  title={Neuron Shapley: Discovering the Responsible Neurons},
  author={Ghorbani, Amirata and Zou, James},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2020},
  eprint={2002.09815},
  archivePrefix={arXiv}
}
@inproceedings{held2023shapley,
  title={Shapley Head Pruning: Identifying and Removing Interference in Multilingual Transformers},
  author={Held, William and Yang, Diyi},
  booktitle={Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  year={2023},
  eprint={2210.05709},
  archivePrefix={arXiv}
}
@article{heimersheim2024use,
  title={How to Use and Interpret Activation Patching},
  author={Heimersheim, Stefan and Nanda, Neel},
  journal={arXiv preprint arXiv:2404.15255},
  year={2024}
}
@article{vaidyanathan2026curse,
  title={The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching},
  author={Vaidyanathan, Sankaran and Arbour, David and Mueller, Aaron and Niekum, Scott and Jensen, David},
  journal={arXiv preprint arXiv:2606.27510},
  year={2026}
}
@article{vaidyanathan2026slaying,
  title={Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models},
  author={Vaidyanathan, Sankaran and Urbaniak, Rafal and Bunnapradist, Emily and Naim, Michelangelo and Waxman, Daniel},
  journal={arXiv preprint arXiv:2610.04017},
  year={2026}
}
@article{gong2026conditional,
  title={Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits},
  author={Gong, Zhiren and Lu, He and Wang, Tiantong and Zhang, Yichi and Wang, Yixin and Zeng, Zihao and Xiao, Ming and Yuen, Chau and Lim, Wei Yang Bryan},
  journal={arXiv preprint arXiv:2607.01940},
  year={2026}
}
@misc{nanda2023attribution,
  title={Attribution Patching: Activation Patching At Industrial Scale},
  author={Nanda, Neel},
  howpublished={Blog post, \url{https://www.neelnanda.io/mechanistic-interpretability/attribution-patching}},
  year={2023}
}
@inproceedings{syed2024attribution,
  title={Attribution Patching Outperforms Automated Circuit Discovery},
  author={Syed, Aaquib and Rager, Can and Conmy, Arthur},
  booktitle={Proceedings of the 7th BlackboxNLP Workshop: Analyzing and Interpreting Neural Networks for NLP},
  year={2024},
  eprint={2310.10348},
  archivePrefix={arXiv}
}
@article{kramar2024atp,
  title={{AtP*}: An Efficient and Scalable Method for Localizing {LLM} Behaviour to Components},
  author={Kram{\'a}r, J{\'a}nos and Lieberum, Tom and Shah, Rohin and Nanda, Neel},
  journal={arXiv preprint arXiv:2403.00745},
  year={2024}
}
@inproceedings{hanna2024faith,
  title={Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms},
  author={Hanna, Michael and Pezzelle, Sandro and Belinkov, Yonatan},
  booktitle={Conference on Language Modeling (COLM)},
  year={2024},
  eprint={2403.17806},
  archivePrefix={arXiv},
  note={Venue to be confirmed}
}
@inproceedings{marks2025sparse,
  title={Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models},
  author={Marks, Samuel and Rager, Can and Michaud, Eric J. and Belinkov, Yonatan and Bau, David and Mueller, Aaron},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  eprint={2403.19647},
  archivePrefix={arXiv}
}
@article{miller2024transformer,
  title={Transformer Circuit Faithfulness Metrics Are Not Robust},
  author={Miller, Joseph and Chughtai, Bilal and Saunders, William},
  journal={arXiv preprint arXiv:2407.08734},
  note={COLM 2024},
  year={2024}
}
@inproceedings{zhang2025eapgp,
  title={{EAP-GP}: Mitigating Saturation Effect in Gradient-based Automated Circuit Identification},
  author={Zhang, Lin and Dong, Wenshuo and Zhang, Zhuoran and Yang, Shu and Hu, Lijie and Liu, Ninghao and Zhou, Pan and Wang, Di},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025},
  eprint={2502.06852},
  archivePrefix={arXiv}
}
@article{elimadi2026representational,
  title={Representational Simplicity and Circuit Size Dissociate in a Threshold-Dependent Way: A Controlled Test via Adversarial Training},
  author={Elimadi, Adam},
  journal={arXiv preprint arXiv:2609.35890},
  year={2026}
}
@article{jafari2025relp,
  title={{RelP}: Faithful and Efficient Circuit Discovery via Relevance Patching},
  author={Jafari, Farnoush Rezaei and Eberle, Oliver and Khakzar, Ashkan and Nanda, Neel},
  journal={arXiv preprint arXiv:2508.21258},
  note={Mechanistic Interpretability Workshop at NeurIPS 2025},
  year={2025}
}
@inproceedings{arora2026language,
  title={Language Model Circuits Are Sparse in the Neuron Basis},
  author={Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series={PMLR},
  volume={306},
  year={2026},
  eprint={2601.22594},
  archivePrefix={arXiv}
}
@article{arora2026adag,
  title={{ADAG}: Automatically Describing Attribution Graphs},
  author={Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  journal={arXiv preprint arXiv:2604.07615},
  year={2026}
}
@article{edin2025gim,
  title={Correcting Gradient-Based Circuit Localization via Interaction-Aware Backpropagation},
  author={Edin, Joakim and Christensen, Casper L. and Csord{\'a}s, R{\'o}bert and Ruotsalo, Tuukka and Wu, Zhengxuan and Maistro, Maria and Huang, Jing and Maal{\o}e, Lars},
  journal={arXiv preprint arXiv:2505.17630},
  year={2025}
}
@article{zhang2026attribution,
  title={When Attribution Patching Lies: Diagnosis and a Second-Order Correction},
  author={Zhang, Luyang and Wang, Jialu},
  journal={arXiv preprint arXiv:2606.09899},
  year={2026}
}
@article{zhang2026correcting,
  title={Correcting Attribution Patching with a Few Exact Measurements},
  author={Zhang, Luyang and Zheng, Minxing and Wang, Jialu},
  journal={arXiv preprint arXiv:2610.27393},
  year={2026}
}
@article{arora2026matryoshka,
  title={Matryoshka Attribution: Learning to Attribute Language Model Outputs to Representations and Weights},
  author={Arora, Aryaman and Acharya, Kirill and Hu, Nathan and Zhang, Yanzhe and Goodman, Noah and Jurafsky, Dan and Potts, Christopher},
  journal={arXiv preprint arXiv:2609.25518},
  year={2026}
}
@article{goldowskydill2023localizing,
  title={Localizing Model Behavior with Path Patching},
  author={Goldowsky-Dill, Nicholas and MacLeod, Chris and Sato, Lucas and Arora, Aryaman},
  journal={arXiv preprint arXiv:2304.05969},
  year={2023}
}
@inproceedings{conmy2023towards,
  title={Towards Automated Circuit Discovery for Mechanistic Interpretability},
  author={Conmy, Arthur and Mavor-Parker, Augustine N. and Lynch, Aengus and Heimersheim, Stefan and Garriga-Alonso, Adri{\`a}},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2023},
  eprint={2304.14997},
  archivePrefix={arXiv}
}
@inproceedings{wang2023interpretability,
  title={Interpretability in the Wild: a Circuit for Indirect Object Identification in {GPT-2} Small},
  author={Wang, Kevin and Variengien, Alexandre and Conmy, Arthur and Shlegeris, Buck and Steinhardt, Jacob},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2023},
  eprint={2211.00593},
  archivePrefix={arXiv}
}
@inproceedings{mueller2025mib,
  title={{MIB}: A Mechanistic Interpretability Benchmark},
  author={Mueller, Aaron and Geiger, Atticus and Wiegreffe, Sarah and Arad, Dana and others and Belinkov, Yonatan},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year={2025},
  eprint={2504.13151},
  archivePrefix={arXiv},
  note={Full author list to be completed from the paper; only these five names were checked}
}
@inproceedings{arad2025findings,
  title={Findings of the {BlackboxNLP} 2025 Shared Task: Localizing Circuits and Causal Variables in Language Models},
  author={Arad, Dana and Belinkov, Yonatan and Chen, Hanjie and Kim, Najoung and Mohebbi, Hosein and Mueller, Aaron and Sarti, Gabriele and Tutek, Martin},
  booktitle={Proceedings of the 8th BlackboxNLP Workshop: Analyzing and Interpreting Neural Networks for NLP},
  year={2025},
  eprint={2511.18409},
  archivePrefix={arXiv}
}
@inproceedings{mondorf2025blackboxnlp,
  title={{BlackboxNLP}-2025 {MIB} Shared Task: Exploring Ensemble Strategies for Circuit Localization Methods},
  author={Mondorf, Philipp and Wang, Mingyang and Gerstner, Sebastian and Hakimi, Ahmad Dawar and Liu, Yihong and Veloso, Leonor and Zhou, Shijia and Sch{\"u}tze, Hinrich and Plank, Barbara},
  booktitle={Proceedings of the 8th BlackboxNLP Workshop: Analyzing and Interpreting Neural Networks for NLP},
  year={2025},
  eprint={2510.06811},
  archivePrefix={arXiv}
}
@article{meloux2025mechanistic,
  title={Mechanistic Interpretability as Statistical Estimation: A Variance Analysis},
  author={M{\'e}loux, Maxime and Portet, Fran{\c{c}}ois and Peyrard, Maxime},
  journal={arXiv preprint arXiv:2510.00845},
  year={2025}
}
@article{wu2026demystifying,
  title={Demystifying Variance in Circuit Discovery of {LLMs}},
  author={Wu, Frank Zhengqing and Tonin, Francesco and Cevher, Volkan},
  journal={arXiv preprint arXiv:2606.16920},
  year={2026}
}
@article{seth2026circuitkit,
  title={{CircuitKIT}: Circuit Discovery, Evaluation, and Application Toolkit for Mechanistic Interpretability},
  author={Seth, Pratinav and Gosalia, Hem and Kasliwal, Aditya and Sankarapu, Vinay Kumar},
  journal={arXiv preprint arXiv:2607.19317},
  year={2026}
}
@article{senthilkumar2026circuit,
  title={Circuit Condensation: Post-Training that Concentrates a Behavior's Causal Circuit},
  author={Senthil Kumar, Sai Adith},
  journal={arXiv preprint arXiv:2608.27254},
  year={2026}
}
@article{nguyen2026attribution,
  title={The Attribution Contract for Generative Language Models},
  author={Nguyen, Giang},
  journal={arXiv preprint arXiv:2605.23080},
  year={2026}
}
@article{xu2026understanding,
  title={Understanding {MoE} Decisions Beyond Gradients},
  author={Xu, Zhen and Zhang, Zitao and Zhao, Kevin and Liu, Xuefeng},
  journal={arXiv preprint arXiv:2611.26075},
  year={2026}
}
@article{bengio2013estimating,
  title={Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation},
  author={Bengio, Yoshua and L{\'e}onard, Nicholas and Courville, Aaron},
  journal={arXiv preprint arXiv:1308.3432},
  year={2013}
}
@article{liu2023sparse,
  title={Sparse Backpropagation for {MoE} Training},
  author={Liu, Liyuan and Gao, Jianfeng and Chen, Weizhu},
  journal={arXiv preprint arXiv:2310.00811},
  year={2023}
}
@inproceedings{panda2025dense,
  title={Dense Backpropagation Improves Training for Sparse Mixture-of-Experts},
  author={Panda, Ashwinee and Baherwani, Vatsal and Sarwar, Zain and Th{\'e}rien, Benjamin and Sahu, Sambit and Goldstein, Tom and Chakraborty, Supriyo},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025},
  eprint={2504.12463},
  archivePrefix={arXiv}
}
@inproceedings{achtibat2024attnlrp,
  title={{AttnLRP}: Attention-Aware Layer-Wise Relevance Propagation for Transformers},
  author={Achtibat, Reduan and others},
  booktitle={Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year={2024},
  eprint={2402.05602},
  archivePrefix={arXiv},
  note={Not opened in this review}
}
```

---

## 5. Gaps: what could not be found or checked

- **Arora et al.'s reviews.** OpenReview forum OrviwFWcN4 (ICML 2026) returned a browser challenge; the API needs the same challenge. Any
  reviewer question about IG-inputs vs IG-activations is unknown. Their code shows they implemented node-level IG-inputs (and planned
  conductance) but did not report it; why is not documented anywhere we could read.
- **The seed scan's "EAP-GP non-replication 2609.35890"** is an appendix pilot in an adversarial-training paper, explicitly not a
  replication; no dedicated replication of EAP-GP was found. EAP-GP has "no reference implementation" according to two 2026 papers.
- **No IG-vs-Shapley comparison on transformer components.** The only empirical IG-family vs Shapley comparison on model components is
  Neuron Shapley (CNN filters, conductance). Owen's multilinear-extension result (Shapley value = diagonal path integral of the
  multilinear extension) would link IG over joint masks to Shapley values; not re-read here [unverified].
- **No quadrature comparison** (Riemann left / right / trapezoid / Gauss-Legendre) for circuit discovery; Captum's default could not be
  checked in this review.
- **No study of IG step counts on MoE models beyond Nguyen's completeness residuals**; no study of IG over the activations on MoE.
- **MIB leaderboard** (Hugging Face space) did not render; current entries (RelP, GIM, MAttr, ensembles) and whether any has a cost
  column are unchecked. MIB's per-task CPR table was read only as a flattened extraction (CMD columns confirmed against Arora et al.).
- **Matryoshka's absolute node-level CPR values** are only in figures; the MIB+ neuron-basis comparison of IG-inputs vs RelP could not
  be read.
- **Partially read long papers**: Zhang & Wang 2606.09899 (appendix F matched-compute tables), Guided-AP (last ~18 %), CircuitKIT (last
  ~39 %), Circuit Condensation (App. C, the EAP-GP audit), Lundstrom 2022/2023 and Integrated Hessians (last quarter), ADAG (last
  ~28 %). Abstract only: EAP-GP, GIM, Shapley-Taylor, BShap, path patching, ACDC, the two Vaidyanathan papers, conditional co-ablation,
  CEAP, SparseMixer, Default MoE, RiemannOpt, LIG.
- **Venues not confirmed from the source page**: Hanna et al. (COLM 2024 per common citation; Semantic Scholar lists arXiv), Miller et
  al. (COLM 2024 inferred from their acknowledgements), Syed et al. (BlackboxNLP per Semantic Scholar), EAP-GP (NeurIPS 2025 per Semantic
  Scholar and a citing paper). Others are as listed by Semantic Scholar's venue field.
- **Leino et al. 2018 (internal influence), DeepLIFT, AttnLRP, Held & Yang, Wang et al. (IOI), Aumann & Shapley** were not opened.
- **Straight-through / default-output gradients as attribution methods**: no evaluation found anywhere; only training-side papers.
