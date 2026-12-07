# LRP-family propagation rules, the half rule, gated products and routing (literature for RelP on MoE LLMs)

Phase 10 literature item L2 (`docs/relp_moe_phase10_plan.md` section 5, seed scan 5.1(b)). Written 2026-11-23/24 by the
literature sub-agent "relp_rules". Scope: the rules RelP inherits from LRP, the origin and justification of the half rule, every
comparison of rules for multiplicative gates found, any treatment of mixture-of-experts routing, published failure analyses, and the
theory of when a single-point linearised attribution is exact.

Status marks: **[read in full]** = full text (arXiv HTML / ar5iv) downloaded and the relevant sections read; **[read in part]** =
full text downloaded and searched, only the cited passages read; **[abstract]** = abstract or listing page only;
**[unverified]** = known from a citing paper or a search snippet, source not opened. Numbers are quoted only from sources marked
read in full / read in part, unless flagged. "Our" = this project (Phases 7-9).

Our RelP port, for reference (Phase 7 guide): frozen top-k membership and frozen routing weights (all relevance of w_e · E_e(x) to
E_e(x), none to the router); half rule on SiLU(g) ⊙ u inside each expert, with the SiLU sigmoid frozen; frozen RMSNorm denominators;
frozen attention patterns; LRP-0 (= gradient x input) on linear maps.

---

## 1. Answers to the questions

### Q1. LRP rules relevant to transformers, the half rule, and comparisons of rules for multiplicative gates

**1a. The rules and their exact forms.**

| rule | form (relevance R, activations a, weights w) | origin | as used in RelP / our port |
|---|---|---|---|
| LRP-0, LRP-ε, LRP-γ | one formula: R_j = Σ_k a_j ρ(w_jk) / (ε + Σ_{0,j} a_j ρ(w_jk)) · R_k with ρ(w) = w + γ w⁺; LRP-0: ε = γ = 0 | Bach et al. 2015 (0, ε, αβ); Montavon et al. 2019 (γ); formula as printed in Samek et al. 2021 | RelP uses the 0-rule on linear maps ("For linear layers, the 0-rule is equivalent to Gradient × Input", RelP section 4) |
| z⁺ (= αβ with α = 1, β = 0; = LRP-γ with γ → ∞) | R_i = Σ_j (w_ij x_i)⁺ / Σ_i' (w_i'j x_i')⁺ · R_j | Deep Taylor decomposition (Montavon et al. 2017): root point chosen in the positive orthant for ReLU inputs | not used |
| identity rule | elementwise one-input function: R_in = R_out (AttnLRP eq. 9); implemented as gradient x input with the ratio f(x)/x detached (LXT `identity_rule_implicit`) | AttnLRP; for SiLU the same operation is MambaLRP's x ⊙ [σ(x)]_cst and Arora et al.'s x · Freeze(σ(x)) | our frozen SiLU sigmoid inside each expert |
| LN rule | treat α = (ε + Var[x])^(-1/2) as a constant; R(x_i) = Σ_j x_i(δ_ij − 1/N) / Σ_i' x_i'(δ_i'j − 1/N) · R(y_j) | Ali et al. 2022 ("LN-rule"); AttnLRP Prop. 3.4 derives it as a Taylor expansion at reference point 0, which reduces to the identity rule | our frozen RMSNorm denominators |
| AH rule | view the attention probabilities p_ij as constants ("gating terms"): R(x_i) = Σ_j x_i p_ij / Σ_i' x_i' p_i'j · R(y_j); the query side gets zero relevance | Ali et al. 2022; they state that "this strategy has also been used and justified theoretically for LSTM blocks (Arras et al., 2019)" | our frozen attention patterns; RelP lists it but did not use it (RelP Table 4) |
| CP-LRP | AttnLRP's name for Ali et al.'s "Conservative Propagation" (LN rule + AH rule + ε / 0 rule). In AttnLRP's LLaMA-2 / Mixtral runs CP-LRP also treats the SiLU gate and the routing weights as constants: "we regard the non-linearity as constant weight and attribute only through the FFN path using the ε-rule" (AttnLRP App. B.4) | AttnLRP 2024 | this is exactly our router treatment |
| AttnLRP softmax rule | R_i^{l−1} = x_i (R_i^l − s_i Σ_j R_j^l) (Prop. 3.1: Taylor at x, the bias absorbs part of the relevance). In gradient x input form this is the ordinary gradient through the softmax times its input | AttnLRP 2024 | not used (we freeze) |
| uniform rule | for f = Π_{i=1}^{N} x_i: R_i = R / N (Prop. 3.2); matrix product A·V: R(A_ji) = Σ_p A_ji V_ip R_jp / (2 O_jp + ε) (Prop. 3.3) | AttnLRP 2024 | N = 2 is the half rule |
| MambaLRP rules | SiLU: x ⊙ [σ(x)]_cst; selective SSM: input-dependent parameters (Ā, B̄, C) detached; multiplicative gate y = z_A · z_B: y = 0.5 (z_A z_B) + 0.5 [z_A z_B]_cst (half rule) | Jafari et al. 2024 | RelP's "Identity-rule" and "Half-rule" cite this paper |
| half rule (RelP Table 1) | 0.5 · (x ⊙ g(x)) + 0.5 · [(x ⊙ g(x))]_const | cited to MambaLRP and Arras et al. 2019 (chapter) | inside each expert |

**1b. Origin of the half rule.**

- Arjona-Medina et al. (RUDDER; arXiv 2018, NeurIPS 2019), Appendix A9.4.2 "LRP for Products" (z = x1·x2, x1, x2 > 0): "Alternative 1:
  R_{x1←z} = 0.5 R_z, R_{x2←z} = 0.5 R_z. The relevance is equally distributed." Their stated **preferred** solution is a different one
  ("Alternative 2": a deep Taylor decomposition around (a, a), giving the proportional split x1 / (x1 + x2) as a → 0, applied to
  min-max-scaled inputs). So RUDDER introduced the 50/50 split but did not prefer it. [read in part]
- Arras et al. 2017 (WASSA) proposed the opposite rule for LSTM gates, R_gate = 0, R_signal = R ("signal-take-all"): "the gate neuron
  decides already in the forward pass how much of the information contained in the source neuron should be retained". [read in part]
- Arras et al. 2019 (BlackboxNLP) named four variants: LRP-all (Arras 2017), LRP-prop (z_g/(z_g+z_s) split; Ding et al. 2017,
  Arjona-Medina et al. 2018), LRP-abs, and LRP-half (R_g = R_s = 0.5 R_j; credited to Arjona-Medina et al. 2018). [read in full]
- Arras, Arjona-Medina et al. 2019 (book chapter "Explaining and Interpreting LSTMs", LNCS 11700) give a deep Taylor justification for
  LRP-all only: with the relevance model sigm(z_g)·tanh(z_s)·c_p the nearest root point is (z_g, 0), the first-order gate term is zero,
  and with an identity or ReLU signal activation the decomposition (R_g, R_s) = (0, R_p) is exact. Their Table 1 marks LRP-all as derived
  from DTD and LRP-prop / LRP-abs / LRP-half as not. [read in part]
- The half rule entered transformers through AttnLRP (uniform rule, 1/N for an N-factor product), MambaLRP (gated SSM) and then RelP
  and Arora et al. (gated MLPs).

**1c. Derivations of the half rule (all are for a decomposition relative to ZERO).**

1. *Shapley value with a zero baseline* (AttnLRP App. A.3.2): for f = Π x_i every coalition missing one factor has value 0, so all
   factors are symmetric and efficiency gives φ_i = f / N.
2. *Taylor expansion at the point x with the bias distributed uniformly* (AttnLRP App. A.3.2): Σ_i x_i ∂f/∂x_i = N f for a product, so
   gradient x input counts f N times; renormalising gives 1/N each.
3. *Euler's theorem* (Arora et al. 2026, App. B): with SiLU's sigmoid frozen, the gated MLP h(x) = s ⊙ W_gate x ⊙ W_up x is homogeneous
   of degree 2, so x · ∂h/∂x = 2h; halving restores "completeness". The general statement is Hesse et al. 2021, Prop. 3.2: for F strictly
   positively homogeneous of degree k, IG with the zero baseline equals (1/k) · x · ∇F(x), computable in one backward pass.
4. *GIM's double-counting example* (Edin et al. 2025/26, eq. 8): A = QK with Q = X W_Q, K = X W_K, X = 3, W_Q = 4, W_K = 5, counterfactual
   X̃ = 0: true change 180, gradient estimate 360, "exactly twice the true change".
5. *Our derivation for a counterfactual pair* (not found in this form in the literature): for h = a·b and a reference (a', b') the
   two-player Shapley value and straight-line IG coincide: φ_a = (a − a')(b + b')/2, φ_b = (b − b')(a + a')/2, summing exactly to
   ab − a'b'. This equals the half rule (φ_a = a·b/2) only when the reference is zero; if only a changes (b' = b) the exact share of a
   is (a − a')·b, i.e. the FULL gradient, twice the half rule. More generally, for any quadratic map the gradient at the midpoint (or the
   mean of the two endpoint gradients) times the difference is exact. GIM's own limitation section says the same in words: "The Gradient
   Norm correction assumes that both multiplicative inputs (e.g., Q and K) fully depend on the variable being perturbed ... In such cases,
   dividing by 2 is too coarse a correction."

So every published justification of the half rule is a statement about decomposing an activation relative to zero. RelP uses the rule
inside Δv · ρ, i.e. for a counterfactual difference, where none of these derivations applies; there the half rule is a heuristic whose
calibration has to be measured (we did: section 3).

**1d. Comparisons of rules for multiplicative gates, with numbers.**

| paper | gate type, model | rules compared | metric | result |
|---|---|---|---|---|
| Arras et al. 2019 (BlackboxNLP) [read in full] | LSTM gates; 50 one-unit LSTMs on toy addition / subtraction; bi-LSTM on SST (5 classes) | LRP-all, -prop, -abs, -half, G×I, occlusion, CD | toy: correlation (%) of relevance with the two input numbers; SST: accuracy change when removing up to 3 words, scaled to random = 0 and occlusion = 100 | addition ρ(R_a, n_a) / ρ(R_b, n_b): LRP-all 99.995 / 99.995, LRP-half 29.035 / 51.460, LRP-prop 0.785 / 10.111, LRP-abs 7.002 / 12.410; subtraction: LRP-all 98.5 / −99.3, LRP-half 7.7 / −28.9. SST decreasing order: LRP-all 97, LRP-half −3, LRP-prop 15, LRP-abs −1, G×I 66, CD 92 |
| Arras, Arjona-Medina et al. 2019 (chapter) [read in part] | same LSTMs | same | same toy table; SST removal curves | "LRP-prop, LRP-abs, LRP-half are almost equivalent to random" on SST; LRP-all on par with occlusion and CD |
| Poerner et al. 2018 (ACL) [read in part] | GRU, LSTM, QGRU, QLSTM; incl. a morphosyntactic (subject-verb) agreement task | no gate-rule comparison: both LRP and DeepLIFT "treat gates as weights" (= LRP-all), motivated by Ancona et al.'s LSTM results | pointing game | "LIMSSE, LRP and DeepLIFT are the most effective explanation methods" |
| Ali et al. 2022 (ICML) [read in part] | attention probabilities as gates (AH rule = signal-take-all for attention), BERT-type / graph transformers | G×I vs AH vs LN vs AH+LN | area under activation curve (AUAC, higher better) | SST-2: G×I .847, LRP(AH) .855, LRP(LN) .907, LRP(AH+LN) .908; IMDB: .920, .911, .935, .939 |
| Achtibat et al. 2024 (AttnLRP, ICML) Table B.4 [read in full] | SwiGLU gate (LLaMA-2-7B, Mixtral-8x7B), routing weight × expert output (Mixtral) | CP-LRP (gate / router detached = LRP-all) replaced cumulatively by AttnLRP rules (attention; then "FFN × non-linearity" = identity + uniform rule; then "routing layer") | LLaMA-2: area between perturbation curves (higher better); Mixtral / Flan-T5: SQuAD v2 top-1 accuracy (IoU) of the answer token | LLaMA-2 IMDB 1.72 → 2.09 (attention) → 2.50 (gated FFN); Wikipedia 7.85 → 9.49 → 10.93. Mixtral 0.50 (0.40) → 0.70 (0.53) → 0.78 (0.57) → **0.96 (0.72) after the routing rule**. Flan-T5 0.90 (0.83) → 0.94 (0.84). Caveats: cumulative ablation, input-token attribution, Mixtral weights in 4-bit, plausibility metric |
| Jafari et al. 2024 (MambaLRP, NeurIPS) Table 8, Table 2 [read in full] | Mamba block gate SSM(x) · SiLU(Linear(x)) | detach the gate z_B (= LRP-all) vs half rule; and no gate rule at all (plain product, conservation broken) | ΔA^F (higher better) on SST-2 / ImageNet | detach gate 1.577 / 3.592; half 1.978 / 4.715; no gate rule 1.721 / 4.022. The authors did not test detaching the SSM branch ("limits capturing long-range dependencies") |
| Edin et al. 2025/26 (GIM) Table 3 [read in part] | QK, AV and MLP gate-projection products in instruction-tuned Gemma-2 2B, LLaMA-3.2 1B / 3B, Qwen-2.5 1.5B / 3B | GIM with vs without "Gradient Norm" (÷2 at the three products) | BoolQ comprehensiveness (higher better), input-token attribution | without Gradient Norm: Gemma-2 2B 0.59 → 0.09, LLaMA-3.2 1B 0.69 → 0.45, 3B 0.72 → 0.47, Qwen-2.5 1.5B 0.68 → 0.37, 3B 0.61 → 0.18. Note GIM keeps the gradient through SiLU and softmax (with temperature 2), unlike RelP |
| Arora et al. 2026 code, `scripts/fc_evals/pair_combined.sh` [read in full, code] | SwiGLU, Llama-3.1-8B | "Stop grad (MLP acts)" (gate branch detached = LRP-all), RelP, RelP without the half rule, RelP + IG | faithfulness / completeness curves | variants exist in the released code (plot labels "RelP, no gate", "RelP, no half rule", "RelP + IG (acts.)"); **no numbers for them are given in the paper text** |
| our Phase 8 (`results/tables/relp_moe_p8_rules.md`) | SwiGLU inside experts; router product; Qwen3-30B-A3B, Mixtral-8x7B, SVA | RelP, no half rule, SiLU gate not frozen, plain gradient, three router treatments | agreement with exhaustive patching | section 3 below |

Reading of the evidence: for LSTM-type sigmoid gates (a gate that "controls the flow" of a tanh signal) signal-take-all wins by a wide
margin; for the SiLU-gated products of Mamba blocks and SwiGLU MLPs, the half / uniform rule wins over detaching the gate; the only
published test of a router rule (AttnLRP, Mixtral) favours splitting relevance into the router over signal-take-all, but on an
input-attribution plausibility metric in a 4-bit model. No study compares rules by agreement with activation patching, which is our
criterion.

Two further 2025-26 data points on gated / bilinear products (added after the table was drafted):

- **You et al. 2025, "When LRP Diverges from Leave-One-Out in Transformers"** (arXiv 2510.18810) [read in part]: proves that AttnLRP's
  bilinear (uniform-rule) propagation violates implementation invariance (two factorisations of the same linear-attention function get
  different attributions; IG does not), and finds that CP-LRP (attention weights frozen, i.e. signal-take-all for the attention "gate")
  correlates better with leave-one-out than AttnLRP: Pearson r = 0.52 vs 0.22 on SST (BERT); smaller gains on IMDB; the gain sits in
  middle-to-late layers, while AttnLRP's bilinear rule helps more in early layers. This is the only paper found that scores LRP rules
  against a perturbation reference, the kind of criterion we use, and there freezing beats splitting.
- **Jantsch et al. 2026, "Dual Path Attribution" (DPA)** (arXiv 2603.19742) [read in part]: for SwiGLU it propagates a target vector
  through a convex combination μ_up · (up path) + μ_gate · (gate path), μ_up + μ_gate = 1, i.e. a tunable generalisation of the half rule
  (the half rule is μ = 0.5; signal-take-all is μ_up = 1). Their sensitivity sweep: input attribution is best with 50-70 % weight on the
  content paths, component attribution peaks near 20 %; they use 0.5. Their limitations state that "extending it to MoE or Mamba
  architectures requires deriving a new inverse function".

### Q2. RelP (Jafari, Eberle, Khakzar, Nanda 2025) and its follow-ups

**Venue.** arXiv 2508.21258 v2 (30 Oct 2025) carries the LaTeX workshop header "Mechanistic Interpretability Workshop at NeurIPS 2025";
the authors' GitHub repository title reads "[NeurIPS 2025 MechInterp Workshop - Spotlight]" (seen in search results). It is a workshop
paper, not a main-track publication. Semantic Scholar lists it as arXiv only. [read in full]

**Definition.** c_RelP(n) = E[(n(x_patch) − n(x_orig))ᵀ ρ(L(M(x_orig)))], where ρ is the LRP propagation coefficient (the "gradient" of
the LRP-modified backward pass) evaluated at the original input; two forward passes and one backward pass.

**Rule set per model (RelP Table 4).** LN rule, identity rule and LRP-0 for every model (GPT-2 family, Pythia family, Qwen2 family,
Gemma2-2B); the half rule only for Qwen2 and Gemma2-2B, "as other models used in our experiments did not include multiplicative gating
operations"; "No attention-specific rule (e.g., AH-rule) was used" (attention patterns are NOT frozen in the RelP paper itself; Arora et al.
freeze them). The γ- and ε-rules are listed in Table 1 but the experiments use the 0-rule.

**Results by model and component** (IOI, 100 prompt pairs, Pearson correlation with activation patching, RelP Table 5):

| model | residual AtP | residual RelP | attention AtP | attention RelP | MLP AtP | MLP RelP |
|---|---|---|---|---|---|---|
| GPT-2 small | 0.753 | 0.968 | 0.979 | 0.962 | 0.195 | 0.992 |
| GPT-2 medium | 0.671 | 0.884 | 0.961 | 0.982 | 0.551 | 0.993 |
| GPT-2 large | 0.740 | 0.853 | 0.461 | 0.965 | 0.006 | 0.956 |
| Pythia-70M | 0.728 | 0.898 | 0.981 | 0.986 | 0.507 | 0.967 |
| Pythia-410M | 0.695 | 0.874 | 0.879 | 0.903 | 0.501 | 0.948 |
| Qwen2-0.5B | 0.684 | 0.922 | 0.933 | 0.965 | 0.717 | 0.981 |
| Qwen2-7B | 0.230 | 0.549 | 0.395 | 0.569 | 0.471 | 0.622 |
| Gemma2-2B | 0.391 | 0.769 | 0.942 | 0.956 | 0.910 | 0.952 |

The only multi-billion gated model, Qwen2-7B, has the lowest agreement for every component. Qualitatively (Figure 2, GPT-2 small) the
authors state RelP "shows notably better alignment in the residual stream and at MLP0, where AtP's estimates are less reliable", citing
Nanda's observation that MLP0 acts as an "extended embedding". SVA (Pythia-70M, Marks et al.'s SAEs, 300 discovery / 100 held-out
pairs, first third of the circuit excluded from evaluation): RelP's feature circuits reach faithfulness "comparable" to IG with 10 steps;
"about 100 features account for the majority of performance, whereas roughly 1,500 neurons are needed to explain half"; RelP improves on
IG for neuron circuits.

**Stated limits** (section 7, quoted in substance): rule choice is model-specific overhead; gains on attention outputs are smaller and "a
deeper analysis of gradient structure in self-attention, combined with more careful rule selection, could improve attribution
faithfulness"; only small and medium open models; templatic tasks with predefined original / patch pairs and single-token metrics; free-form
generation and settings without counterfactual inputs left open. No statement about large perturbations, early layers in gated models or
MoE.

**Follow-ups that use RelP and how they treat gates, norms and attention.**

| work | models | gate (SwiGLU / GELU) | norms | attention | router | notes |
|---|---|---|---|---|---|---|
| Arora, Wu, Steinhardt, Schwettmann 2026, ICML 2026 spotlight per OpenReview / ICML listing (arXiv 2601.22594) [read in full] | Llama-3.1-8B (base, Instruct), Gemma-2 2B / 9B | SiLU sigmoid frozen; half rule on the gated product, justified by Euler (App. B) | RMSNorm denominator frozen ("straight-through") | pattern frozen (QK detached) | n/a (dense) | "We concurrently developed the RelP attribution method along with Jafari et al. (2025)". Node scores RelP; edges RelP with stop-gradients on intermediate MLPs. MIB circuit localisation, Llama-3.1, CMD (lower better): RelP 0.08 average vs EAP (CF) 0.08, EAP-IG-inp. (CF) 0.10, EAP-IG-act. (CF) 0.16. Code variants "no gate" (gate detached), "no half rule", "+ IG" exist without reported numbers (Q5) |
| Arora et al. 2026, ADAG (arXiv 2604.07615) [read in part] | Llama 3.1 8B Instruct; Qwen3 32B (appendix) | as Arora et al.: "freezes nonlinearities (e.g. SiLU, softmax) ... and halves the gradient via elementwise multiplications" | frozen | QK paths stopped | n/a | claims exact conservation Σ h · ∂M/∂h = M for the replacement model (App. A, eq. 8), i.e. relative to zero |
| Li & Subramani 2026 (arXiv 2605.08348) [read in part] | Gemma-2 2B (+IT), Llama-3.2 3B (+Instruct), Qwen3 4B, OLMo-2-1B | Table 1: σ̃(u) = u ⊙ Freeze(σ(u)/u); "For gated MLPs, we halve the gradients through the product using the LRP half rule"; product written ½ σ̃(u) ⊙ v + ½ Freeze(σ̃(u) ⊙ v) | Freeze(√(ε + mean x²)) | Σ_k Freeze(A_qk) v_k | n/a | EAP-IG and RelP component scores correlate weakly (mean Spearman 0.36 on the same example); circuit overlap Jaccard 0.23 (components) / 0.16 (neurons) |
| Yao, Boguraev, Pimentel, Mahowald 2026, EMNLP 2026 (arXiv 2610.33299) [read in part] | Pythia checkpoints (GELU) | GELU "replaced by their local linear gates" | LayerNorm centring and scaling frozen | probabilities detached | n/a | unpaired RelP (activation × gradient) as a hypothesis generator, then causal validation; IG-over-activations check: all 18 final-circuit neurons (pythia-1b) within the top 35 of both rankings, 44 of the top 50 shared |
| Shabalin & Piotrowski 2026 (arXiv 2610.24521, workshop "Interpretability as a Science") Appendix N [read in part] | Gemma 3 (dense); Gemma 4 26B-A4B (MoE, 128 routed experts, top-8, shared expert); preliminary on Qwen3-Coder-Next-Base and Qwen3.5-A3B-Base | not described for the MoE | not described | not described | **not described**: Appendix N says only that they "build RelP neuron attribution graphs [Arora et al., 2026] for 23 short prompts" and sum influence per (layer, expert) | within-layer Gini of per-expert influence 0.92 vs 0.62 if spread evenly over the 8 active experts (0.88 vs 0.55 for layers with ≥ 20 routed nodes); "the top expert always taking up a majority of the influence" among routed experts, but the shared expert dominates: routed experts "struggle to achieve above 50% of the influence" in most layers; authors flag a possible "problem with the formulation of attribution graphs" |
| Chen, He, Mesgarani 2026, PIE (arXiv 2604.16889) [read in part] | cross-layer transcoders on Llama-3.2-1B, Gemma-2-2B | n/a (CLT features) | not stated | not stated | n/a | "CLT-RelP" baseline, rules not specified beyond "LRP coefficients"; at K = 50 their FAP has faithfulness 0.30 vs CLT-RelP 0.15 (Llama); methods converge for K ≥ 400 |
| Poupart 2025, TDHook (arXiv 2509.25475) [read in part] | library paper | — | — | — | — | "the results of the RelP method are sensitive to the LRP rules used, notably the results using the AH-rule"; "only methods closely related to the gradient are relevant for attribution patching" (figures only) |
| Zhang & Wang 2026 (arXiv 2606.09899) [read in full, sections 1-4] | GPT-2 … Gemma-2-9B, Llama-3.1-8B | — | — | — | — | cites RelP as an "alternative attribution rule" but omits it from the comparison "due to different granularity" |
| Zhou, Zhou, Jia, May 2026, negation (arXiv 2605.03052) [read in part] | — | — | — | — | — | uses a path-patching variant that ignores attention-pattern changes "following Jafari et al. (2025)" |
| Wang et al. 2026, Mechanist (arXiv 2608.12036); Ramesh, Dou, Xu 2026, probe-targeted attribution (arXiv 2606.05486) [read in part] | — | — | — | — | — | cite RelP only |
| our Phases 7-9 | Qwen3-30B-A3B, Mixtral-8x7B / 8x22B, OLMoE, Qwen3-4B, Mistral-7B | frozen σ + half rule | frozen | frozen | frozen weights and top-k | the only RelP application to MoE with an exhaustive-patching reference that we found |

Semantic Scholar's citation list for RelP (queried 2026-11-23) returned 11 citing papers and missed Arora et al., ADAG, PIE and
Shabalin & Piotrowski; the table above was assembled from those, web search and reference lists.

### Q3. LRP / RelP / DeepLIFT / gradient x input treatments of mixture-of-experts routing

**Summary.** Only one paper publishes a relevance rule for an MoE router and tests it (AttnLRP on Mixtral, input attribution). Its open
code (LXT) has the rule for Mixtral and, since 2026-08-11, for Qwen3-MoE. No paper treats top-k selection inside a propagation rule
(everyone freezes membership), none compares softmax vs sigmoid routers, shared experts or input-scaled routing (Llama-4) for
attribution, and no LRP work on vision MoEs or classic gating networks was found. The 2026 MoE attribution papers that address routing
do so with path / second-order methods, not with propagation rules.

**What AttnLRP did with the Mixtral router.**
- Paper (App. B.4, Table B.4) [read in full]: writes the routing layer as Σ_i Softmax(TopK(W_g x))_i FFN_i(x) and evaluates three
  cumulative substitutions; for the CP-LRP baseline "we regard the non-linearity as constant weight and attribute only through the FFN
  path using the ε-rule" (routing weight and SiLU gate treated as constants). The "+ Routing Layer" row (AttnLRP rules on the router)
  raises SQuAD v2 top-1 / IoU from 0.78 / 0.57 to 0.96 / 0.72. The text does not spell out the router rule. Mixtral weights were 4-bit
  (bitsandbytes), computation bf16; the attributed quantity is input tokens, not internal units.
- Code (github.com/rachtibat/LRP-eXplains-Transformers, `lxt/explicit/models/mixtral.py`, "lxt 2.0" commit 6bfe2c8865, 2025-03-19)
  [read]: the AttnLRP composite maps `GateWeightMultiplication` (routing weight × expert output) to `UniformRule` (½ / ½),
  `NormWeight` (top-k renormalisation w / Σw) to `EpsilonRule`, the router softmax to `lf.softmax` (AttnLRP Prop. 3.1, "Deep Taylor
  Decomposition at x (with bias)"), `SiluWeightMultiplication` to `UniformRule`, SiLU to `IdentityRule`; `torch.topk` indices carry
  no relevance (membership frozen). The CP-LRP composite maps `GateWeightMultiplication` to `EpsilonRule` and `NormWeight` / SiLU to
  `StopRelevanceRule`, so no relevance reaches the router: CP-LRP on Mixtral = signal-take-all for the router product.
- Code, Qwen3-MoE (`lxt/efficient/models/qwen3_moe.py`, commit 2ab094b450 "add qwen 3 moew", 2026-08-11) [read]: inside each expert
  `identity_rule_implicit(act_fn, gate) * up` followed by `divide_gradient(·, 2)`; after `· top_k_weights` another
  `divide_gradient(·, 2)`. The router softmax and the top-k renormalisation receive the ordinary gradient (which equals the DTD softmax
  rule in gradient x input form). So LXT's AttnLRP for Qwen3-MoE gives the expert output ½ and the router ½ of the relevance of each
  w_e · E_e(x), and inside the expert the gate and up branches ¼ each. No paper evaluates this Qwen3-MoE implementation.

**Other MoE attribution work and its router treatment.**

| work | model | attribution | router treatment | finding |
|---|---|---|---|---|
| Xu, Zhang, Zhao, Liu 2026, "Understanding MoE Decisions Beyond Gradients" (arXiv 2611.26075) [read in part] | Qwen3.6-35B-A3B, Gemma4-26B-A4B-it, fp32; 158 MMLU-Pro / SuperGPQA / HLE stems | predict the effect of replacing one active expert at 1-3 layers at the final position: AtP, HVP1 / HVP5 / HVP20 (Zhang & Wang 2026), plus a "structural correction" S_nat − S_fix from a routing response model | derivative baselines recompute routing at sample points; their predictor models later router-score changes and the resulting expert switches explicitly | error reduction vs the multistep baseline 60 % (Qwen3.6) and 47 % (Gemma4); holding later expert identities fixed cuts HVP5 error from 0.0553 to 0.000249 (Qwen) and 0.1215 to 0.001385 (Gemma) while effects keep 91.2 % / 92.8 % of their size; HVP5 → HVP20 leaves the gap (0.05692 → 0.05691 Qwen). Proposition 1: for a piecewise-smooth path, f(1) − f(0) = ∫ f′ + Σ jumps at top-k boundaries, and refining the derivative grid cannot recover the jumps |
| Nguyen 2026, "The Attribution Contract for Generative Language Models" (arXiv 2605.23080) [read in part] | OLMoE-1B-7B (bf16), pilots on Qwen1.5-MoE-A2.7B and Mixtral-8x7B | IG over the input embeddings, zero baseline, right Riemann | recomputed vs frozen router selection along the path | completeness residual (median) recomputed 56 % / 121 % / 47 % at 20 / 50 / 200 steps; frozen 37 % at 50 → 17 % at 200; "Discrete expert selection sits on the integration path and re-runs inside the attributed forward pass, injecting output changes that carry no gradient." Rankings still beat random under deletion / insertion (91 % / 78 % of targets) |
| Li, Zhang, Endo, Wahib 2026, ICLR (no arXiv found) [abstract] | four MoE LLMs | recursive decomposition of a router's decision into contributions of earlier components | the router logit is the explained quantity | "MoE layer outputs usually contribute more than attention layer outputs to the routing decisions of subsequent layers" |
| Shabalin & Piotrowski 2026, App. N [read in part] | Gemma 4 26B-A4B | RelP neuron attribution graphs | not described | see Q2 |
| Shokouhinejad et al. 2026 (arXiv 2602.19025; MAKE) [read in part] | graph MoE for malware, top-k routing, six experts | IG per expert on the expert head | per-expert edge scores aggregated with the router gates α_i (the gate is a fixed weight; nothing is attributed to the router) | Top-2 with load balancing gives the best fidelity |
| Wang et al. 2026, CoCo (arXiv 2608.06400) [abstract] | MoE reward models | contribution contrast (routing weight × expert score, chosen vs rejected) | exact decomposition of the final MoE head, no propagation | "routing weights only reveal which prompts an expert receives, not how it judges responses" |
| Schwab, Miladinovic, Karlen 2019, attentive mixtures of experts (AAAI; arXiv 1802.02195) [read in part] | AMEs on tabular / time-series data | own Granger-causal objective; DeepLIFT baseline | — | "there, to our knowledge, currently exists no DeepLIFT propagation rule for attentive gating networks" (they ran DeepLIFT on a separate feed-forward network instead) |
| our Phase 8 (`relp_moe_p8.py` RULES) | Qwen3-30B-A3B, Mixtral-8x7B | RelP variants | `relp_rw` (full gradient through routing weights, top-k fixed), `relp_rw3` (relevance of w · SiLU(g) · u split in three = AttnLRP uniform rule with N = 3), `relp_soft*` (straight-through soft top-k boundary) | section 3 |

**The specific questions.**
- *Routing weight × expert output.* Published options: (i) signal-take-all (CP-LRP / Ali et al.'s gating view / our RelP port);
  (ii) uniform rule ½ / ½ with relevance continuing into the router (AttnLRP Mixtral, LXT Qwen3-MoE); (iii) DPA-style tunable split
  (dense only). Evidence: AttnLRP's Mixtral number favours (ii) for input attribution; nothing compares them by agreement with patching
  except our rw / rw3 variants.
- *Top-k selection.* Frozen everywhere (index tensors carry no relevance in LXT; RelP, Arora et al. and our port freeze it). The only
  treatments of switching are non-propagation methods: Xu et al.'s response model and IG with recomputed routing (Nguyen; our IG over
  the inputs, Phase 9). Our soft top-k straight-through variant is, as far as found, the only single-pass attempt, and it changed nothing.
- *Softmax vs sigmoid routers.* No attribution paper compares them. Two theory notes from the LRP literature: AttnLRP's softmax rule
  (Prop. 3.1) keeps a bias term because softmax(0) = 1/N; for an elementwise sigmoid the identity rule would apply, and AttnLRP (Remark
  A.2.1) and Ancona et al. 2018 warn that identity / ε-LRP propagation through functions with f(0) ≠ 0 (sigmoid, softplus) can be
  numerically unstable or diverge from other methods. Under frozen routing (our rule) the router type is irrelevant.
- *Shared experts.* No rule paper; Shabalin & Piotrowski find the shared expert dominates RelP influence on Gemma 4.
- *Routing weight on the expert INPUT (Llama-4).* In transformers 5.22.2 `Llama4TextMoe` computes `routed_in = hidden_states *
  router_scores` with `router_scores = sigmoid(top-k router logits)` (others −inf → 0), then the experts, plus an ungated shared expert.
  No attribution paper treats this placement. Note (ours): with the SiLU sigmoid frozen, the expert output is homogeneous of degree 2 in
  the scaled input, so the routing score enters quadratically; freezing it (signal-take-all) still conserves relevance, but a uniform
  split between "router" and "expert" is no longer a two-factor product.
- *Vision MoEs, conditional computation, classic gating networks (Jacobs et al. 1991; Jordan & Jacobs 1994).* No relevance-propagation
  or DeepLIFT treatment found (searches on arXiv, Semantic Scholar and the web, 2026-11-23); the AME paper's remark above is the only
  explicit statement of the gap.

### Q4. Failure analyses, criticisms and sanity checks of LRP-type / modified-backprop rules

**Classic (vision / small models).**
- Adebayo et al. 2018 (NeurIPS), model and data randomisation tests: "Gradients & GradCAM pass the sanity checks, while Guided BackProp &
  Guided GradCAM are invariant to higher layer parameters; hence, fail." [read in part]
- Sixt, Granz, Landgraf 2020 (ICML), "When Explanations Lie": DTD, LRP (z⁺ / αβ variants), Excitation BP, PatternAttribution, Deconv,
  RectGrad and Guided BP produce explanations "independent of the parameters of later layers", because products of non-negative matrices
  converge to rank 1; DeepLIFT is the only modified-backprop method that passes; LRP-z (= LRP-0) "can be considered a gradient-based and not
  a modified BP method" and does not converge. [read in part] Relevance for us: RelP uses LRP-0 plus detach rules, i.e. gradient x input on a
  linearised model, so the rank-1 collapse does not apply; it would apply if the γ / z⁺ rules were used.
- Kindermans et al. 2019 (LNCS 11700): constant input shifts break input invariance for several methods; reference-point methods (IG,
  DTD) satisfy it only for suitable references. [read in part]
- Sundararajan et al. 2017 (ICML): LRP and DeepLIFT "break Implementation Invariance" (they compute "discrete gradients"); gradients break
  Sensitivity in flat regions. [read in part] You et al. 2025 prove the same for AttnLRP's bilinear rule. [read in part]
- Ancona et al. 2018 (ICLR): ε-LRP = gradient x input for ReLU networks, = DeepLIFT with zero baseline for bias-free nets with f(0) = 0;
  "When the nonlinearities are such that f(0) ≠ 0, ε-LRP diverges from other methods"; DeepLIFT (Rescale) "does not satisfy
  Completeness" with multiplicative interactions (counter-example h = ReLU(x1 − 1) · ReLU(x2)); Prop. 4: no method satisfies
  Sensitivity-n for all n unless the model behaves linearly. [read in part]
- Arras et al. 2019 (both): LRP-half / -prop / -abs fail on LSTM gates (Q1d). [read in full / in part]
- Binder et al. 2023 (CVPR): model-randomisation checks are inadequate to rank methods (uninformative maps with zero pixel-wise
  covariance score well; top-down randomisation preserves activation scales). [abstract read]
- Bilodeau et al. 2024 (PNAS): "any feature attribution method that is complete and linear—for example, Integrated Gradients and SHAP—can
  provably fail to improve on random guessing for inferring model behaviour" for moderately rich model classes. [abstract read]

**LLM-specific, large perturbations and non-local effects (the closest analogues of our early-site miss).**
- Marks et al. 2025 (Sparse Feature Circuits, ICLR), section 3 and App. H, Pythia-70M SAE features: attribution patching "accurately
  estimates IEs ... with the exception of nodes in the layer 0 MLP and early residual stream layers, where [it] underestimates the true IE";
  IG over the activations "significantly improves accuracy over" attribution patching "for these components". [read in part] This is the
  dense, GELU precursor of our early-site finding; RelP's own paper claims the opposite tendency for MLP0 in GPT-2 (Q2).
- Kramár et al. 2024 (AtP*): two classes of false negatives, attention saturation (fixed by recomputing the softmax for Q / K patches) and
  cancellation between direct and indirect effects (GradDrop); Pythia up to 12B. [read in part]
- Nanda 2022/23 (blog, as quoted by RelP and SFC): attribution patching fails on the residual stream and on MLP0, an "extended
  embedding" where the linear approximation is unstable. [unverified, not opened]
- Edin et al. 2025/26 (GIM): "attention self-repair" (softmax redistribution makes gradients vanish for influential attention scores, an
  OR-gate interaction) and LayerNorm rescaling self-repair; fixes: temperature-adjusted softmax gradients, LayerNorm freeze, Gradient Norm
  (÷2). They state the ÷2 is "an oversimplification". [read in part]
- Zhang & Wang 2026, "When Attribution Patching Lies" (arXiv 2606.09899): the dominant first-order error is "the network's response to
  the intervention, rather than ... the local nonlinearity at the patched component"; network-level curvature exceeds local curvature by
  2-66x with r = 0.04, and correcting with the local f″(z) gives > 750 % error; a Hessian-vector-product correction reduces top-5
  relative error by 72-90 % (heads) and 56-67 % (pre-activation MLP neurons), only 2-7 % for post-activation neurons; a reliability score
  flags > 50 % errors with ROC AUC 0.70; Pythia-410M IOI is a case where |δ| exceeds the Taylor convergence radius; the smoothness
  assumption (twice differentiable along the patch segment) excludes discontinuities such as top-k switches. [read in part, sections 1-4
  and App. B]
- Xu et al. 2026 and Nguyen 2026 (Q3): in MoE models the dominant error of derivative methods is later expert re-selection, which no
  number of derivative samples captures.
- Li & Subramani 2026: EAP-IG and RelP disagree on the same examples (mean Spearman 0.36). [read in part]
- Meloux, Portet, Peyrard 2025 (arXiv 2510.00845): EAP / EAP-IG circuits vary under prompt and hyperparameter changes. [unverified here,
  from the Phase 10 seed scan]
- No published failure analysis of RelP itself was found (also confirmed by the seed scan); TDHook's rule-sensitivity figures are the
  closest.

### Q5. When single-point linearised attribution is exact or fails; LRP combined with path integration

**Exactness conditions found in the literature.**
1. Linear models: all methods agree (Ancona et al. 2018 Prop. 4; Samek et al. 2021 worked example).
2. Bias-free ReLU networks: ε-LRP = gradient x input = DeepLIFT (zero baseline) (Ancona Prop. 3); LRP-0 at every layer = Taylor
   decomposition at εx, ε → 0, and IG on the path (0, x] equals the same (Samek et al. 2021, section "Connections between Explanation Methods", Propositions 2-3).
3. Positively homogeneous functions of degree k with the zero baseline: IG = (1/k) · x · ∇F (Hesse et al. 2021 Prop. 3.2) — the
   general form of the half rule (k = 2) and of Arora et al.'s Euler argument.
4. Quadratic maps (our derivation, consistent with Q1c item 5): f(b) − f(a) = ∇f((a+b)/2) · (b − a) = ½ (∇f(a) + ∇f(b)) · (b − a)
   exactly. Hanna et al. 2024 (EAP-IG, App. D) found that averaging the gradients at the clean and the corrupted input ("Clean-Corrupted
   baseline") "is quite strong": EAP-IG beats it only on SVA. [read in part]
5. DeepLIFT Rescale = (x − x̄) times a modified gradient whose nonlinearity factors are secants (f(z) − f(z̄)) / (z − z̄) (Ancona Prop. 2):
   exact per elementwise nonlinearity given the two runs, single pass, but not complete through products.

**Failure regimes.**
- Taylor remainder: first-order error ½ δᵀHδ + O(|δ|³) with the NETWORK Hessian; most of it downstream (Zhang & Wang 2026).
- Saturation / flat regions and thresholds: zero gradient at the input although the function changed (IG Sensitivity(a); DeepLIFT Figs.
  1-2; EAP-IG's motivation; AtP* attention saturation; GIM attention self-repair).
- Discontinuities: top-k expert switches create jumps that lie outside every derivative-based approximation (Xu et al. Prop. 1); IG with
  recomputed routing loses completeness (Nguyen).
- Impossibility: complete and linear attributions can be no better than random for inferring behaviour (Bilodeau et al. 2024).

**LRP combined with path integration.**
- **Arora et al.'s code, "Stop grad + RelP grad + IG"** (`scripts/fc_evals/pair_combined.sh` line 230: `--steps 10 --use_stop_grad
  --use_relp_grad --use_neurons --use_mlp_acts`; plotted as "Linear + ST + IG" → "RelP + IG (acts.)" in
  `scripts/case_studies/sva/make_plot.py`) [read in full, code]. What it computes (`circuits/evals/nap.py::patching_effect_ig` on the
  model wrapped by `circuits/tracing/grad/__init__.py::stop_nonlinear_grad(use_relp_grad=True)`): for each MLP-activation submodule
  separately, the submodule's own activation is set to f_α = (1 − α) f_clean + α f_patch for α = 0, 0.1, …, 0.9 (left Riemann sum,
  10 points, the patch endpoint excluded), the CLEAN prompt is run with that one activation replaced (all later layers natural), the metric
  is summed over the 10 copies and back-propagated through the RelP replacement model (RMSNorm coefficient detached, attention weights
  detached via the "noqk" attention function, SiLU coefficient act(g)/g detached, half rule on gate · up); score = mean gradient ·
  (f_patch − f_clean). So it is IG over the activations (Marks et al.) with RelP's rules re-linearised at every path point. The forward
  values are exact (detaches act only in the backward pass). No result for this variant appears in the paper text. Note our cross-check
  (`docs/relp_transluce_check.md`, CLAUDE.md): under the released environment the "noqk" attention has no causal mask, and the
  multi-invoke loop of `patching_effect_ig` ignores `set_activation` under nnsight 0.3.7, so the released IG baseline is the plain gradient.
  "RelP + IG" runs through the same function, so as released it most likely reduces to plain RelP (inference from the shared code path;
  not run here).
- Other variants in the same code: "Stop grad (MLP acts)" = gate branch fully detached (`StopGradGateMLP`: `act_fn(gate_proj(x)).detach()
  * up_proj(x)`), i.e. signal-take-all on the SwiGLU product; "no half rule" = `ShapleyElementwiseMult` with factor 1.0; an older
  `ShapleyGradMLP` in `circuits/core/grad.py` uses an approximate Shapley rule for linear + SiLU (citing Li & Cui 2019, arXiv 1909.06143)
  and an optional Shapley rule for QK (½ at each matmul, softmax relevance redistributed proportionally to the output); neither is used
  in the paper.
- RelP paper: RelP vs IG (10 steps) as alternatives, no combination.
- LIG (Suzuki, Hino, Murata 2026, arXiv 2606.21564) [read in part]: replaces the rules by set-to-set IG at nonlinear module boundaries
  (attention, MLP) and composes the module-level IG "in the spirit of LRP", with "IG completeness playing the role of LRP-style
  conservation at each boundary". The reverse of RelP-on-a-path.
- Multi-step second-order corrections: MS-HVP (Zhang & Wang 2026) splits the patch into K sub-steps with an HVP correction each
  (1/K² error rate); Integrated Hessians (Janizek et al. 2021, JMLR) [title / venue only].
- EAP-GP (Zhang et al. 2025, NeurIPS per Semantic Scholar; arXiv 2502.06852): adaptive integration path against saturation. [unverified
  here, seed scan]
- Conductance (Dhamdhere et al. 2019) and its equivalence to the path-integral form (Shrikumar et al. 2018, arXiv 1807.09946), as
  discussed in Arora et al. App. A. [unverified here]
- Samek et al. 2021 argue against integrating on (0, x] for ReLU networks (it reduces to one gradient at εx) and use a smoothed IG.
- No paper named "integrated LRP" (LRP rules applied along a path and evaluated against patching) was found.

---

## 2. Annotated bibliography

Format: citation — models / method / findings — relevance to us — status.

### A. LRP foundations

- **Bach, Binder, Montavon, Klauschen, Müller, Samek 2015.** On pixel-wise explanations for non-linear classifier decisions by
  layer-wise relevance propagation. PLoS ONE 10(7): e0130140. — Introduces LRP, conservation, the ε- and αβ-rules. — Origin of the
  LRP-0 / ε rules RelP uses. — [unverified: not opened; rule forms taken from Samek et al. 2021 and AttnLRP]
- **Montavon, Lapuschkin, Binder, Samek, Müller 2017.** Explaining nonlinear classification decisions with deep Taylor decomposition.
  Pattern Recognition 65: 211-222. arXiv 1512.02479. — DTD: relevance of a layer = first-order Taylor terms at a root point; nearest-root,
  w², z⁺ (positive inputs, = αβ with α = 1, β = 0) and z^B (bounded inputs) rules; one-layer and deep ReLU nets on MNIST. — The root-point
  view explains why rules differ (LRP-all = root (z_g, 0); uniform rule = root 0 / Shapley). — [read in part]
- **Montavon, Binder, Lapuschkin, Samek, Müller 2019.** Layer-wise relevance propagation: an overview. In Explainable AI (LNCS 11700),
  193-209. — LRP-0 / ε / γ and recommended layer-wise composites. — Source of the γ-rule. — [unverified: paywalled / certificate error;
  content via Samek et al. 2021]
- **Samek, Montavon, Lapuschkin, Anders, Müller 2021.** Explaining deep neural networks and beyond: a review of methods and applications.
  Proc. IEEE 109(3): 247-278. arXiv 2003.07631. — Generic LRP-0/ε/γ formula; LRP-γ "particularly robust and suitable for the lower-layer
  convolutions", ε / 0 for other layers; propositions: for bias-free rectifier nets IG on (0, x] and LRP-0 both equal a Taylor
  decomposition at εx. — Exact rule forms and an exactness condition. — [read in part]

### B. LRP rules for transformers

- **Ali, Schnake, Eberle, Montavon, Müller, Wolf 2022.** XAI for Transformers: better explanations through conservative propagation.
  ICML 2022. arXiv 2202.07304. — Shows gradient x input breaks conservation in attention heads and LayerNorm; AH-rule (detach attention
  probabilities, "gating terms") and LN-rule (detach the normalising factor); AUAC e.g. SST-2 G×I .847 / AH .855 / LN .907 / AH+LN .908. —
  The source of two of our three frozen quantities; explicitly links freezing a gate to Arras et al.'s LSTM rule. — [read in part]
- **Achtibat, Hatefi, Dreyer, Jain, Wiegand, Lapuschkin, Samek 2024.** AttnLRP: attention-aware layer-wise relevance propagation for
  transformers. ICML 2024 (PMLR 235). arXiv 2402.05602. — Softmax rule (DTD at x with bias), uniform rule (1/N, Shapley zero baseline or
  Taylor), matmul rule, LN = identity; ε in LLMs, γ in ViTs; LLaMA-2-7B, Mixtral-8x7B (4-bit), Flan-T5-XL, ViTs. Table 1: AttnLRP best on
  all; Mixtral SQuAD top-1 (IoU) AttnLRP 0.96 (0.72) vs CP-LRP 0.50 (0.40), IG 0.68 (0.44); Table B.4 cumulative rule ablation incl. the
  routing layer (Q1d, Q3). Names MoE routing as a challenge. — The only published router rule test; the uniform rule = our half rule. —
  [read in full]
- **Bakish, Zimerman, Chefer, Wolf 2025.** Revisiting LRP: positional attribution as the missing ingredient for transformer
  explainability. NeurIPS 2025 (per Semantic Scholar). arXiv 2506.02138. — Rules for positional encodings. — Cited by RelP as further
  transformer rules; not about gates. — [unverified: title / venue only]
- **Chefer, Gur, Wolf 2021.** Transformer interpretability beyond attention visualization. CVPR 2021. — LRP-0 on matmuls with a post-hoc
  normalisation for conservation, combined with attention rollout (as described by AttnLRP App. A.2.2). — Background. — [unverified]
- **Voita, Sennrich, Titov 2021.** Analyzing the source and target contributions to predictions in neural machine translation. ACL-IJCNLP
  2021. — DTD-based LRP for transformers (z⁺, bias distributed uniformly; per AttnLRP App. A.2.2). — Background. — [unverified]
- **Ding, Liu, Luan, Sun 2017.** Visualizing and understanding neural machine translation. ACL 2017. — LRP for NMT with the proportional
  (LRP-prop) gate rule (per Arras et al. 2019). — Background. — [unverified]
- **You, Zeng, Tsai, Yamada, Zhao 2025.** When LRP diverges from leave-one-out in transformers. arXiv 2510.18810. — Proves AttnLRP's
  bilinear rule violates implementation invariance; CP-LRP (frozen attention) correlates better with leave-one-out than AttnLRP (SST, BERT:
  r = 0.52 vs 0.22); freezing helps in middle-to-late layers. — Evidence that freezing a gate can beat splitting when the criterion is a
  perturbation effect. — [read in part]
- **Jantsch, Koh, Lee et al. 2026.** Dual Path Attribution: efficient attribution for SwiGLU-transformers through layer-wise target
  propagation. arXiv 2603.19742 (v2). — Tunable split μ_up + μ_gate = 1 between SwiGLU content and control paths; best component
  attribution near 20 % content weight, input attribution 50-70 %; uses 0.5. States MoE needs new derivations. — A parametrised half rule;
  shows the split is a free parameter in practice. — [read in part]

### C. Gates and multiplicative interactions (LSTM, SSM, gated MLP)

- **Arras, Montavon, Müller, Samek 2017.** Explaining recurrent neural network predictions in sentiment analysis. WASSA @ EMNLP 2017,
  159-168. arXiv 1706.07206. — Introduces the gate rule R_gate = 0, R_source = R (later "LRP-all"); LSTM on SST. — The precedent for our
  router treatment. — [read in part]
- **Arjona-Medina, Gillhofer, Widrich, Unterthiner, Brandstetter, Hochreiter 2019.** RUDDER: return decomposition for delayed rewards.
  NeurIPS 2019 (32): 13544-13555. arXiv 1806.07857. — App. A9.4.2 "LRP for Products": 0.5 / 0.5 split ("Alternative 1"), preferred
  solution a DTD-based proportional split; LSTM variants adapted for LRP. — First appearance of the half rule. — [read in part]
- **Arras, Osman, Müller, Samek 2019.** Evaluating recurrent neural network explanations. BlackboxNLP @ ACL 2019, 113-126. arXiv
  1904.11829. — Names LRP-all / -prop / -abs / -half; toy arithmetic (50 LSTMs) and SST-5: LRP-all ≈ occlusion and CD, LRP-half poor
  (numbers in Q1d). — Strongest published evidence against the half rule for sigmoid gates. — [read in full]
- **Arras, Arjona-Medina, Widrich, Montavon, Gillhofer, Müller, Hochreiter, Samek 2019.** Explaining and interpreting LSTMs. In Explainable
  AI (LNCS 11700), 211-238. arXiv 1909.12114. — DTD justification of LRP-all (root (z_g, 0)); Table 1 marks only LRP-all as DTD-derived;
  same toy / SST experiments; LSTM variants suited to other rules. — RelP cites it for the half rule, although the chapter's own evidence
  favours LRP-all. — [read in part]
- **Poerner, Schütze, Roth 2018.** Evaluating neural network explanation methods using hybrid documents and morphosyntactic agreement.
  ACL 2018, 340-350. — GRU / LSTM / QRNN; subject-verb agreement among the tasks; LRP and DeepLIFT with gates treated as weights are the most
  consistent methods. — Agreement task and gate-as-weight precedent. — [read in part]
- **Rezaei Jafari, Montavon, Müller, Eberle 2024.** MambaLRP: explaining selective state space sequence models. NeurIPS 2024. arXiv
  2406.07592. — SiLU rule (detach σ), SSM rule (detach input-dependent parameters), half rule on the block gate; Mamba-130M/1.4B/2.8B, Vim;
  half 1.978 / 4.715 vs gate detached 1.577 / 3.592 vs no gate rule 1.721 / 4.022 (ΔA^F, SST-2 / ImageNet). — RelP's direct source for the
  identity and half rules. — [read in full]
- **Edin, Christensen, Csordás, Ruotsalo, Wu, Maistro, Huang, Maaløe 2025/2026.** GIM: improved interpretability for large language models
  (v4 title: Correcting gradient-based circuit localization via interaction-aware backpropagation). arXiv 2505.17630. — Temperature-adjusted
  softmax gradients, LayerNorm freeze, Gradient Norm (÷2 at QK, AV and MLP gate products); Gemma-2, LLaMA-3.2/3.1, Qwen-2.5; MIB and
  feature attribution; ablations in Q1d; admits the ÷2 is too coarse when the two factors depend unequally on the perturbed variable. —
  Independent LLM evidence for halving and an explicit statement of its limit. — [read in part]
- **Li & Cui 2019.** Shapley interpretation and activation in neural networks. arXiv 1909.06143. — Closed-form Shapley for linear + ReLU;
  used by an unpublished Shapley SiLU rule in Arora et al.'s code. — Code provenance only. — [unverified: title only]

### D. RelP and follow-ups

- **Rezaei Jafari, Eberle, Khakzar, Nanda 2025.** RelP: faithful and efficient circuit discovery in language models via relevance
  patching. Mechanistic Interpretability Workshop at NeurIPS 2025. arXiv 2508.21258. — Rules, venue, Table 5, limits in Q2. — The method
  we port. — [read in full]
- **Arora, Wu, Steinhardt, Schwettmann 2026.** Language model circuits are sparse in the neuron basis. ICML 2026 (PMLR 306; spotlight per
  OpenReview, from search results). arXiv 2601.22594. — RelP on MLP activations (frozen RMSNorm, σ, attention; half rule), IG over the
  activations as the baseline, SVA on Llama-3.1-8B; App. B Euler justification; MIB CMD RelP 0.08 (Q2). — Our protocol's source. — [read
  in full (sections 3-5, App. A-C)]
- **Arora, Wu, Steinhardt, Schwettmann 2026.** ADAG: automatically describing attribution graphs. arXiv 2604.07615. — Same RelP backbone,
  Llama 3.1 8B Instruct, Qwen3 32B. — Follow-up, no rule change. — [read in part]
- **Li & Subramani 2026.** How much do circuits tell us? Measuring the consistency and specificity of language model circuits. arXiv
  2605.08348. — Explicit RelP replacement rules (Table 1); EAP-IG vs RelP Spearman 0.36. — Shows RelP and EAP-IG rank differently. —
  [read in part]
- **Yao, Boguraev, Pimentel, Mahowald 2026.** The emergence and sparsification of a syntactic circuit. EMNLP 2026. arXiv 2610.33299. —
  Unpaired RelP on Pythia for agreement; IG check (44 of top 50 shared). — RelP on SVA-like agreement in a dense GELU model. — [read in
  part]
- **Shabalin & Piotrowski 2026.** Comparing sparsified MLPs and transcoders: many transcoder features are neurons in disguise. Workshop
  "Interpretability as a Science". arXiv 2610.24521. — App. N: RelP neuron graphs on Gemma 4 26B-A4B; router treatment not described;
  numbers in Q2. — The only other RelP-on-MoE application. — [read in part]
- **Chen, He, Mesgarani 2026.** Prune, Interpret, Evaluate (PIE). arXiv 2604.16889. — CLT-RelP baseline on cross-layer transcoders. —
  Peripheral. — [read in part]
- **Poupart 2025.** TDHook: a lightweight framework for interpretability. arXiv 2509.25475. — Reimplements RelP; reports rule
  sensitivity. — Peripheral. — [read in part]
- **Hatefi, Dreyer, Achtibat, Kahardipraja, Wiegand, Samek, Binder, Lapuschkin 2025.** Attribution-guided pruning for insight and control:
  circuit discovery and targeted correction in small-scale LLMs. arXiv 2506.13727. — LRP / AttnLRP relevance of parameters for circuit
  extraction by pruning (OPT-125M and others). — LRP-based circuit discovery that is not patching-based. — [read in part]

### E. MoE routing and attribution

- **Xu, Zhang, Zhao, Liu 2026.** Understanding MoE decisions beyond gradients. arXiv 2611.26075. — Q3 table. — Independent confirmation
  that later expert switches dominate derivative error. — [read in part]
- **Nguyen 2026.** The attribution contract for generative language models. arXiv 2605.23080. — Q3 table. — IG with frozen vs recomputed
  routing on OLMoE. — [read in part]
- **Li, Zhang, Endo, Wahib 2026.** Understanding cross-layer contributions to mixture-of-experts routing in LLMs. ICLR 2026. — Router
  decisions decomposed into upstream contributions. — Attribution OF the router, complementary to relevance THROUGH it. — [abstract]
- **Shokouhinejad, Razavi-Far, Higgins, Ghorbani 2026.** Routing-aware explanations for mixture of experts graph models in malware
  detection. Machine Learning and Knowledge Extraction; arXiv 2602.19025. — Gate-weighted aggregation of per-expert IG. — Gate treated as
  a constant weight. — [read in part]
- **Wang, Mu, Jobanputra, Wang, Oh, Valera, Demberg 2026.** Beyond routing weights: faithful response-level interpretation of MoE reward
  models via contribution contrast. arXiv 2608.06400. — Routing weights alone are not explanations. — Peripheral. — [abstract]
- **Schwab, Miladinovic, Karlen 2019.** Granger-causal attentive mixtures of experts: learning important features with neural networks.
  AAAI 2019, 4846-4853. arXiv 1802.02195. — States no DeepLIFT rule exists for attentive gating networks. — Gap statement. — [read in part]
- **Jacobs, Jordan, Nowlan, Hinton 1991.** Adaptive mixtures of local experts. Neural Computation 3(1): 79-87; **Jordan & Jacobs 1994.**
  Hierarchical mixtures of experts and the EM algorithm. Neural Computation 6(2): 181-214. — Gating networks; no attribution content. —
  Historical anchor for "gating network". — [unverified]

### F. Failure analyses and sanity checks

- **Adebayo, Gilmer, Muelly, Goodfellow, Hardt, Kim 2018.** Sanity checks for saliency maps. NeurIPS 2018. arXiv 1810.03292. — Q4. —
  [read in part]
- **Sixt, Granz, Landgraf 2020.** When explanations lie: why many modified BP attributions fail. ICML 2020 (PMLR 119): 9046-9057. arXiv
  1912.09818. — Q4. — [read in part]
- **Kindermans, Hooker, Adebayo, Alber, Schütt, Dähne, Erhan, Kim 2019.** The (un)reliability of saliency methods. In Explainable AI
  (LNCS 11700), 267-280. arXiv 1711.00867. — Q4. — [read in part]
- **Binder, Weber, Lapuschkin, Montavon, Müller, Samek 2023.** Shortcomings of top-down randomization-based sanity checks for evaluations of
  deep neural network explanations. CVPR 2023, 16143-16152. arXiv 2211.12486. — Q4. — [abstract]
- **Bilodeau, Jaques, Koh, Kim 2024.** Impossibility theorems for feature attribution. PNAS 121. arXiv 2212.11870. — Q4. — [abstract]
- **Kramár, Lieberum, Shah, Nanda 2024.** AtP*: an efficient and scalable method for localizing LLM behaviour to components. arXiv
  2403.00745. — Q4. — [read in part]
- **Marks, Rager, Michaud, Belinkov, Bau, Mueller 2025.** Sparse feature circuits: discovering and editing interpretable causal graphs in
  language models. ICLR 2025. arXiv 2403.19647. — Q4 (layer-0 MLP underestimated by attribution patching). — [read in part]
- **Zhang & Wang 2026.** When attribution patching lies: diagnosis and a second-order correction. arXiv 2606.09899 (v2). — Q4 / Q5. —
  [read in part]
- **Nanda 2023.** Attribution patching: activation patching at industrial scale. Blog post. — Q4. — [unverified]
- **Meloux, Portet, Peyrard 2025.** Mechanistic interpretability as statistical estimation: a variance analysis of EAP-IG. arXiv
  2510.00845. — Q4. — [unverified here]

### G. Linearisation theory, path and second-order methods

- **Sundararajan, Taly, Yan 2017.** Axiomatic attribution for deep networks. ICML 2017. arXiv 1703.01365. — Sensitivity, implementation
  invariance, path methods; LRP / DeepLIFT break implementation invariance. — [read in part]
- **Shrikumar, Greenside, Kundaje 2017.** Learning important features through propagating activation differences (DeepLIFT). ICML 2017
  (PMLR 70): 3145-3153. arXiv 1704.02685. — Difference-from-reference; Rescale / RevealCancel; saturation and threshold examples. — The
  reference-based alternative to single-point rules. — [read in part]
- **Ancona, Ceolini, Öztireli, Gross 2018.** Towards better understanding of gradient-based attribution methods for deep neural networks.
  ICLR 2018. arXiv 1711.06104. — Q4 / Q5. — [read in part]
- **Hesse, Schaub-Meyer, Roth 2021.** Fast axiomatic attribution for neural networks. NeurIPS 2021: 19513-19524. arXiv 2111.07668. —
  Prop. 3.2: IG (zero baseline) = (1/k) x · ∇F for degree-k homogeneous F. — The general theorem behind the half rule. — [read in part]
- **Hanna, Pezzelle, Belinkov 2024.** Have faith in faithfulness: going beyond circuit overlap when finding model mechanisms (EAP-IG).
  COLM 2024. arXiv 2403.17806. — Zero-gradient motivation; m = 5; App. D clean-corrupted gradient average strong. — [read in part]
- **Syed, Rager, Conmy 2024.** Attribution patching outperforms automated circuit discovery. BlackboxNLP 2024. arXiv 2310.10348. — EAP. —
  [unverified here]
- **Janizek, Sturmfels, Lee 2021.** Explaining explanations: axiomatic feature interactions for deep networks (Integrated Hessians).
  JMLR. arXiv 2002.04138. — [unverified: title / venue only]
- **Zhang, Dong, Zhang, Yang, Hu, Liu, Zhou, Wang 2025.** EAP-GP: mitigating saturation effect in gradient-based automated circuit
  identification. NeurIPS 2025 (per Semantic Scholar). arXiv 2502.06852. — [unverified here]
- **Suzuki, Hino, Murata 2026.** LIG: layer-wise integrated gradients for within-layer flow analysis in transformers. arXiv 2606.21564. —
  Q5. — [read in part]
- **Dhamdhere, Sundararajan, Yan 2019.** How important is a neuron? (conductance). ICLR 2019. arXiv 1805.12233; **Shrikumar, Su, Kundaje
  2018.** Computationally efficient measures of internal neuron importance. arXiv 1807.09946. — Path-integral form for internal units. —
  [unverified here]
- **Ameisen, Lindsey, Pearce, Gurnee, Turner, Chen, Citro, Abrahams, Carter, Hosmer et al. 2025.** Circuit tracing: revealing computational
  graphs in language models. Transformer Circuits Thread. — Local replacement model: "we freeze attention patterns and normalization
  denominators" and use transcoders so that feature-feature interactions are linear; graphs "do not contain information about the
  influence of nodes on other nodes via their influence on attention patterns". — The other lineage of the freeze rules RelP uses. —
  [read in part]
- **Heimersheim & Nanda 2024.** How to use and interpret activation patching. arXiv 2404.15255. — Background. — [unverified here]

### H. Code artifacts read

- **LXT (LRP-eXplains-Transformers)**, github.com/rachtibat/LRP-eXplains-Transformers: `lxt/explicit/models/mixtral.py` (commit
  6bfe2c8865, 2025-03-19), `lxt/efficient/models/qwen3_moe.py` (commit 2ab094b450, 2026-08-11), `lxt/efficient/rules.py`,
  `lxt/efficient/patches.py`, `lxt/explicit/functional.py` (HEAD f043441775, 2026-08-11). — Router rules (Q3).
- **TransluceAI/circuits**, local clone `/home/ubuntu/ext/TransluceAI_circuits` (HEAD 2d215d4): `circuits/tracing/grad/__init__.py`,
  `circuits/core/grad.py`, `circuits/evals/nap.py`, `circuits/evals/enap.py`, `scripts/fc_evals/pair_combined.sh`,
  `scripts/case_studies/sva/make_plot.py`, `scripts/args/args.py`, `scripts/train.py`. — RelP variants and RelP + IG (Q5).
- **transformers 5.22.2** (`.venv-relp`), `models/llama4/modeling_llama4.py`: `Llama4Router`, `Llama4TextMoe` (Q3).

---

## 3. What our results add to or contradict in this literature

Numbers from `results/sections/relp_moe_p8.md` (2.5, 2.8, 2.9), `results/tables/relp_moe_p8_rules.md` and
`results/sections/relp_moe_p9.md` (2.1).

1. **The half rule is justified for decompositions from zero but used on counterfactual differences; we are the only ones to calibrate it
   against patching.** All published derivations (Shapley with zero baseline, Taylor with uniform bias, Euler / Hesse) concern relevance
   relative to zero, and the published evaluations use input-perturbation or plausibility metrics (AttnLRP, MambaLRP, GIM). For small
   perturbations of the replacement model the first-order exact coefficient of a gated product is the full product rule, not half of it
   (Q1c item 5). Yet on single neurons RelP is calibrated (slope exact-on-score 0.92-1.04; true gradient 1.00-1.14; RelP without the half
   rule 0.47-0.88, i.e. too large), so the calibration is a cancellation: the half rule offsets the inflation from the frozen σ / norm /
   attention derivatives (our reading, stated in p8 2.5). For large late writes RelP underestimates (last-8 slope 1.18 Qwen3 / 1.05
   Mixtral; without the half rule 1.02 / 0.98), consistent with Zhang & Wang's finding that the dominant error is downstream curvature.
   Arora et al.'s App. B claim that RelP "satisfies completeness" holds only in the zero-reference sense; for Δv · ρ against the
   counterfactual effect it fails badly at the early site (below).
2. **The early-site miss has a dense precedent and contradicts RelP's MLP0 claim for gated models.** Marks et al. (App. H) report
   attribution patching underestimating the layer-0 MLP and early residual in Pythia-70M and IG repairing it; we see RelP at 3-6 % of the
   exact layer 0-2 subject effect in Qwen3-30B-A3B, Mixtral-8x7B / 8x22B AND dense Qwen3-4B (3 %), plain gradient 0-2 %, so the miss is not
   MoE-specific. The RelP paper's qualitative claim that RelP aligns better at MLP0 (GPT-2 small, GELU, no half rule, IOI name swap) does
   not carry over to SwiGLU models with the half rule on SVA. Our path runs show why: more than half of the change of F happens within one
   of 8 interpolation steps in 93-100 % of pairs (median largest step 84-92 %), the threshold / saturation regime where single-point
   methods fail by construction (IG's Sensitivity(a), DeepLIFT Figs. 1-2, Zhang & Wang's "beyond the convergence radius" case).
3. **Router rules: the literature's only test favours splitting; ours shows the choice does not matter for selection, and that the
   routing effect is discrete.** AttnLRP's routing rule lifts Mixtral SQuAD top-1 from 0.78 to 0.96 (input attribution, 4-bit). Against
   exhaustive patching (SVA, endpoint B, mean of 4 tasks) the router treatment barely moves anything: Qwen3 all-unit Pearson / top-20 overlap /
   layer-0 score-to-exact ratio = 0.975 / 0.963 / 0.028 frozen (RelP), 0.975 / 0.950 / 0.033 full gradient through the weights (rw),
   0.971 / 0.963 / 0.022 three-way uniform split (rw3 ≈ AttnLRP's uniform rule with N = 3), 0.975 / 0.950 / 0.034 soft top-k; Mixtral (all-unit Pearson dominated by L0E002)
   0.291 / 0.887 / 0.019, 0.296 / 0.887 / 0.020, 0.249 / 0.863 / 0.008. The reason is in p8 2.8: at Qwen3's early site later top-k SET
   switches carry 60-87 % of the gap and later routing WEIGHTS only 7-28 %; no rule that propagates through continuous routing weights at
   one point can see set switches. Xu et al. 2026 (holding later expert identities fixed removes almost all derivative error) and Nguyen
   2026 (recomputed routing breaks IG completeness on OLMoE) are independent confirmations from other MoE families; we add the
   decomposition by frozen quantity and the finding that the Mixtral L0E002 gap is NOT routing (~1 %) but the expert's own nonlinearity
   (52-69 %) and the half rule (15-27 %).
4. **Gate rule evidence inside experts is mixed, as in the literature.** Removing the half rule raises Qwen3's layer-0 ratio from 0.028
   to 0.114 (Mixtral 0.019 → 0.246) and the late-expert Pearson (0.986 → 0.991) but lowers the top-20 overlap with exact (0.963 → 0.850);
   unfreezing σ (true SiLU derivative, half rule kept) lowers top-20 to 0.925 and raises the slope to 1.36. This mirrors the split
   literature: LRP-all wins for LSTM sigmoid gates (Arras), the half rule wins for Mamba / SwiGLU on perturbation metrics (MambaLRP,
   AttnLRP, GIM), and freezing beats splitting against leave-one-out for attention (You et al.). Nobody else has measured the gate rule's
   effect separately on early and late units.
5. **RelP rules on an interpolation path damp the early site.** RelP evaluated along the 8-step input path recovers 0.10-0.22 of the
   exact layer 0-2 effect, the plain gradient on the same path 0.68-1.50, IG over the inputs 0.74-0.97 (standard form). Arora et al.'s
   code contains the analogous hybrid over the activations ("RelP + IG (acts.)") with no published numbers (and, as released, it
   probably does not interpolate; Q5); LIG (IG at module boundaries)
   and MS-HVP are the published hybrids, neither evaluated on MoE or against exhaustive patching. As far as found, this is new.
6. **Late writers agree.** RelP vs exact on late final-position experts (Pearson 0.98-0.99, top-1 shared in 4 / 4 non-SVA cells) is in
   line with RelP's Table 5 for small models and with Zhang & Wang's observation that post-activation units are near-linear (HVP gains
   2-7 %). Caveat from the RelP paper itself: its lowest agreement is for its only multi-billion gated model, Qwen2-7B (0.55-0.62).
7. **Terminology.** The literature supports calling our router treatment "signal-take-all (LRP-all) on the routing-weight × expert-output
   product": Arras et al. 2019 define LRP-all as R_gate = 0, R_signal = R for a product of a [0, 1]-valued gate and a signal, and Arras et
   al. 2017 motivate it by the gate deciding "in the forward pass how much of the information ... should be retained" — a routing weight
   is such a gate; Ali et al. 2022 call attention probabilities "gating terms" and justify detaching them by the same LSTM rule; AttnLRP's
   CP-LRP baseline applies exactly this treatment to Mixtral's routing weights. Two precisions for the paper: (a) LRP-all was defined as a
   relevance redistribution rule; in the gradient x input form used by RelP it is "detach the gate", the same thing for a two-factor
   product; (b) it says nothing about top-k membership, which we freeze separately (no rule in the literature treats it). Suggested
   wording: "we freeze routing weights and expert selection; for the product w_e · E_e(x) this is the signal-take-all rule (LRP-all) of
   Arras et al. (2017, 2019), the same choice CP-LRP (Ali et al., 2022) makes for attention probabilities and that Achtibat et al.
   (2024) used as their CP-LRP baseline for Mixtral routing".
8. **Is there a better-founded router rule?** Not for our purpose. The uniform rule has the stronger derivation for conservation from
   zero (Shapley, DTD) and the only published empirical win (AttnLRP's Mixtral input attribution), but (i) its derivation does not apply
   to counterfactual differences, (ii) it violates implementation invariance (You et al.), (iii) it still freezes top-k membership, which
   carries most of the routing effect we measure, and (iv) our rw3 variant (its N = 3 form) changed nothing against patching. The
   principled rule for a patched product is the reference-based split Δw · (E + E′)/2 + ΔE · (w + w′)/2 (exact for the product, reduces to
   signal-take-all when w′ = w and to the half rule when the reference is zero); it is our derivation, unpublished as an LRP rule, and like
   all propagation rules it cannot see later set switches. Those need either path methods with recomputed routing (IG over the inputs,
   our Phase 9 winner, at the price of completeness, Nguyen) or a structural correction (Xu et al.).

---

## 4. BibTeX

Entries marked `note = {unverified}` were not opened (venue / pages from Semantic Scholar or citing papers).

```bibtex
@article{bach2015pixel,
  title   = {On Pixel-Wise Explanations for Non-Linear Classifier Decisions by Layer-Wise Relevance Propagation},
  author  = {Bach, Sebastian and Binder, Alexander and Montavon, Gr{\'e}goire and Klauschen, Frederick and M{\"u}ller, Klaus-Robert and Samek, Wojciech},
  journal = {PLoS ONE}, volume = {10}, number = {7}, pages = {e0130140}, year = {2015}, note = {unverified}
}
@article{montavon2017explaining,
  title   = {Explaining Nonlinear Classification Decisions with Deep {T}aylor Decomposition},
  author  = {Montavon, Gr{\'e}goire and Lapuschkin, Sebastian and Binder, Alexander and Samek, Wojciech and M{\"u}ller, Klaus-Robert},
  journal = {Pattern Recognition}, volume = {65}, pages = {211--222}, year = {2017}, eprint = {1512.02479}, archivePrefix = {arXiv}
}
@incollection{montavon2019layer,
  title     = {Layer-Wise Relevance Propagation: An Overview},
  author    = {Montavon, Gr{\'e}goire and Binder, Alexander and Lapuschkin, Sebastian and Samek, Wojciech and M{\"u}ller, Klaus-Robert},
  booktitle = {Explainable AI: Interpreting, Explaining and Visualizing Deep Learning}, series = {LNCS}, volume = {11700},
  pages = {193--209}, publisher = {Springer}, year = {2019}, note = {unverified}
}
@article{samek2021explaining,
  title   = {Explaining Deep Neural Networks and Beyond: A Review of Methods and Applications},
  author  = {Samek, Wojciech and Montavon, Gr{\'e}goire and Lapuschkin, Sebastian and Anders, Christopher J. and M{\"u}ller, Klaus-Robert},
  journal = {Proceedings of the IEEE}, volume = {109}, number = {3}, pages = {247--278}, year = {2021}, eprint = {2003.07631}, archivePrefix = {arXiv}
}
@inproceedings{ali2022xai,
  title     = {{XAI} for Transformers: Better Explanations through Conservative Propagation},
  author    = {Ali, Ameen and Schnake, Thomas and Eberle, Oliver and Montavon, Gr{\'e}goire and M{\"u}ller, Klaus-Robert and Wolf, Lior},
  booktitle = {International Conference on Machine Learning (ICML)}, year = {2022}, eprint = {2202.07304}, archivePrefix = {arXiv}
}
@inproceedings{achtibat2024attnlrp,
  title     = {{AttnLRP}: Attention-Aware Layer-Wise Relevance Propagation for Transformers},
  author    = {Achtibat, Reduan and Hatefi, Sayed Mohammad Vakilzadeh and Dreyer, Maximilian and Jain, Aakriti and Wiegand, Thomas and Lapuschkin, Sebastian and Samek, Wojciech},
  booktitle = {International Conference on Machine Learning (ICML)}, year = {2024}, eprint = {2402.05602}, archivePrefix = {arXiv}
}
@inproceedings{bakish2025revisiting,
  title     = {Revisiting {LRP}: Positional Attribution as the Missing Ingredient for Transformer Explainability},
  author    = {Bakish, Yarden and Zimerman, Itamar and Chefer, Hila and Wolf, Lior},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, year = {2025}, eprint = {2506.02138}, archivePrefix = {arXiv}, note = {unverified}
}
@inproceedings{chefer2021transformer,
  title     = {Transformer Interpretability Beyond Attention Visualization},
  author    = {Chefer, Hila and Gur, Shir and Wolf, Lior},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, year = {2021}, note = {unverified}
}
@inproceedings{voita2021analyzing,
  title     = {Analyzing the Source and Target Contributions to Predictions in Neural Machine Translation},
  author    = {Voita, Elena and Sennrich, Rico and Titov, Ivan},
  booktitle = {Proceedings of ACL-IJCNLP}, year = {2021}, note = {unverified}
}
@inproceedings{ding2017visualizing,
  title     = {Visualizing and Understanding Neural Machine Translation},
  author    = {Ding, Yanzhuo and Liu, Yang and Luan, Huanbo and Sun, Maosong},
  booktitle = {Proceedings of ACL}, year = {2017}, note = {unverified}
}
@article{you2025lrp,
  title   = {When {LRP} Diverges from Leave-One-Out in Transformers},
  author  = {You, Weiqiu and Zeng, Siqi and Tsai, Yao-Hung Hubert and Yamada, Makoto and Zhao, Han},
  journal = {arXiv preprint arXiv:2510.18810}, year = {2025}
}
@article{jantsch2026dual,
  title   = {Dual Path Attribution: Efficient Attribution for {SwiGLU}-Transformers through Layer-Wise Target Propagation},
  author  = {Jantsch, Lasse M. and Koh, Dong-Jae and Lee, Seonghyeon and others},
  journal = {arXiv preprint arXiv:2603.19742}, year = {2026}
}
@inproceedings{arras2017explaining,
  title     = {Explaining Recurrent Neural Network Predictions in Sentiment Analysis},
  author    = {Arras, Leila and Montavon, Gr{\'e}goire and M{\"u}ller, Klaus-Robert and Samek, Wojciech},
  booktitle = {Proceedings of the 8th Workshop on Computational Approaches to Subjectivity, Sentiment and Social Media Analysis (WASSA)},
  pages = {159--168}, year = {2017}, eprint = {1706.07206}, archivePrefix = {arXiv}
}
@inproceedings{arjonamedina2019rudder,
  title     = {{RUDDER}: Return Decomposition for Delayed Rewards},
  author    = {Arjona-Medina, Jose A. and Gillhofer, Michael and Widrich, Michael and Unterthiner, Thomas and Brandstetter, Johannes and Hochreiter, Sepp},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, volume = {32}, pages = {13544--13555}, year = {2019},
  eprint = {1806.07857}, archivePrefix = {arXiv}
}
@inproceedings{arras2019evaluating,
  title     = {Evaluating Recurrent Neural Network Explanations},
  author    = {Arras, Leila and Osman, Ahmed and M{\"u}ller, Klaus-Robert and Samek, Wojciech},
  booktitle = {Proceedings of the 2019 ACL Workshop BlackboxNLP}, pages = {113--126}, year = {2019}, eprint = {1904.11829}, archivePrefix = {arXiv}
}
@incollection{arras2019explaining,
  title     = {Explaining and Interpreting {LSTMs}},
  author    = {Arras, Leila and Arjona-Medina, Jos{\'e} and Widrich, Michael and Montavon, Gr{\'e}goire and Gillhofer, Michael and M{\"u}ller, Klaus-Robert and Hochreiter, Sepp and Samek, Wojciech},
  booktitle = {Explainable AI: Interpreting, Explaining and Visualizing Deep Learning}, series = {LNCS}, volume = {11700},
  pages = {211--238}, publisher = {Springer}, year = {2019}, eprint = {1909.12114}, archivePrefix = {arXiv}
}
@inproceedings{poerner2018evaluating,
  title     = {Evaluating Neural Network Explanation Methods Using Hybrid Documents and Morphosyntactic Agreement},
  author    = {Poerner, Nina and Sch{\"u}tze, Hinrich and Roth, Benjamin},
  booktitle = {Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages = {340--350}, year = {2018}, doi = {10.18653/v1/P18-1032}
}
@inproceedings{jafari2024mambalrp,
  title     = {{MambaLRP}: Explaining Selective State Space Sequence Models},
  author    = {Rezaei Jafari, Farnoush and Montavon, Gr{\'e}goire and M{\"u}ller, Klaus-Robert and Eberle, Oliver},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, year = {2024}, eprint = {2406.07592}, archivePrefix = {arXiv}
}
@article{edin2025gim,
  title   = {{GIM}: Improved Interpretability for Large Language Models (v4: Correcting Gradient-Based Circuit Localization via Interaction-Aware Backpropagation)},
  author  = {Edin, Joakim and Christensen, Casper L. and Csord{\'a}s, R{\'o}bert and Ruotsalo, Tuukka and Wu, Zhengxuan and Maistro, Maria and Huang, Jing and Maal{\o}e, Lars},
  journal = {arXiv preprint arXiv:2505.17630}, year = {2025}
}
@article{li2019shapley,
  title   = {Shapley Interpretation and Activation in Neural Networks},
  author  = {Li, Yadong and Cui, Xin},
  journal = {arXiv preprint arXiv:1909.06143}, year = {2019}, note = {unverified}
}
@inproceedings{jafari2025relp,
  title     = {{RelP}: Faithful and Efficient Circuit Discovery in Language Models via Relevance Patching},
  author    = {Rezaei Jafari, Farnoush and Eberle, Oliver and Khakzar, Ashkan and Nanda, Neel},
  booktitle = {Mechanistic Interpretability Workshop at NeurIPS 2025}, year = {2025}, eprint = {2508.21258}, archivePrefix = {arXiv}
}
@inproceedings{arora2026language,
  title     = {Language Model Circuits Are Sparse in the Neuron Basis},
  author    = {Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  booktitle = {International Conference on Machine Learning (ICML)}, year = {2026}, eprint = {2601.22594}, archivePrefix = {arXiv},
  note      = {venue from the ICML / PMLR listing in search results}
}
@article{arora2026adag,
  title   = {{ADAG}: Automatically Describing Attribution Graphs},
  author  = {Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  journal = {arXiv preprint arXiv:2604.07615}, year = {2026}
}
@article{li2026much,
  title   = {How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits},
  author  = {Li, Michael and Subramani, Nishant},
  journal = {arXiv preprint arXiv:2605.08348}, year = {2026}
}
@inproceedings{yao2026emergence,
  title     = {The Emergence and Sparsification of a Syntactic Circuit},
  author    = {Yao, Qing and Boguraev, Sasha and Pimentel, Tiago and Mahowald, Kyle},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)}, year = {2026},
  eprint    = {2610.33299}, archivePrefix = {arXiv}
}
@article{shabalin2026comparing,
  title   = {Comparing Sparsified {MLPs} and Transcoders: Many Transcoder Features Are Neurons in Disguise},
  author  = {Shabalin, Stepan and Piotrowski, Mateusz},
  journal = {arXiv preprint arXiv:2610.24521}, year = {2026}, note = {Interpretability as a Science workshop}
}
@article{chen2026pie,
  title   = {Prune, Interpret, Evaluate ({PIE}): A Cross-Layer Transcoder-Native Framework for Efficient Circuit Discovery via Feature Attribution},
  author  = {Chen, Qinhao and He, Linyang and Mesgarani, Nima},
  journal = {arXiv preprint arXiv:2604.16889}, year = {2026}
}
@article{poupart2025tdhook,
  title   = {{TDHook}: A Lightweight Framework for Interpretability},
  author  = {Poupart, Yoann},
  journal = {arXiv preprint arXiv:2509.25475}, year = {2025}
}
@article{hatefi2025attribution,
  title   = {Attribution-Guided Pruning for Insight and Control: Circuit Discovery and Targeted Correction in Small-scale {LLMs}},
  author  = {Hatefi, Sayed Mohammad Vakilzadeh and Dreyer, Maximilian and Achtibat, Reduan and Kahardipraja, Patrick and Wiegand, Thomas and Samek, Wojciech and Binder, Alexander and Lapuschkin, Sebastian},
  journal = {arXiv preprint arXiv:2506.13727}, year = {2025}
}
@article{xu2026understanding,
  title   = {Understanding {MoE} Decisions Beyond Gradients},
  author  = {Xu, Zhen and Zhang, Zitao and Zhao, Kevin and Liu, Xuefeng},
  journal = {arXiv preprint arXiv:2611.26075}, year = {2026}
}
@article{nguyen2026attribution,
  title   = {The Attribution Contract for Generative Language Models},
  author  = {Nguyen, Giang-Son},
  journal = {arXiv preprint arXiv:2605.23080}, year = {2026}
}
@inproceedings{li2026understanding,
  title     = {Understanding Cross-Layer Contributions to Mixture-of-Experts Routing in {LLMs}},
  author    = {Li, Wengang and Zhang, Lingqi and Endo, Toshio and Wahib, Mohamed},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2026}
}
@article{shokouhinejad2026routing,
  title   = {Routing-Aware Explanations for Mixture of Experts Graph Models in Malware Detection},
  author  = {Shokouhinejad, Hossein and Razavi-Far, Roozbeh and Higgins, Griffin and Ghorbani, Ali A.},
  journal = {Machine Learning and Knowledge Extraction}, year = {2026}, eprint = {2602.19025}, archivePrefix = {arXiv}
}
@article{wang2026beyond,
  title   = {Beyond Routing Weights: Faithful Response-Level Interpretation of Mixture-of-Experts Reward Models via Contribution Contrast},
  author  = {Wang, Yifan and Mu, Jinyi and Jobanputra, Mayank and Wang, Yu and Oh, Soyoung and Valera, Isabel and Demberg, Vera},
  journal = {arXiv preprint arXiv:2608.06400}, year = {2026}
}
@inproceedings{schwab2019granger,
  title     = {Granger-Causal Attentive Mixtures of Experts: Learning Important Features with Neural Networks},
  author    = {Schwab, Patrick and Miladinovic, Djordje and Karlen, Walter},
  booktitle = {AAAI Conference on Artificial Intelligence}, pages = {4846--4853}, year = {2019}, eprint = {1802.02195}, archivePrefix = {arXiv}
}
@article{jacobs1991adaptive,
  title   = {Adaptive Mixtures of Local Experts},
  author  = {Jacobs, Robert A. and Jordan, Michael I. and Nowlan, Steven J. and Hinton, Geoffrey E.},
  journal = {Neural Computation}, volume = {3}, number = {1}, pages = {79--87}, year = {1991}, note = {unverified}
}
@article{jordan1994hierarchical,
  title   = {Hierarchical Mixtures of Experts and the {EM} Algorithm},
  author  = {Jordan, Michael I. and Jacobs, Robert A.},
  journal = {Neural Computation}, volume = {6}, number = {2}, pages = {181--214}, year = {1994}, note = {unverified}
}
@inproceedings{adebayo2018sanity,
  title     = {Sanity Checks for Saliency Maps},
  author    = {Adebayo, Julius and Gilmer, Justin and Muelly, Michael and Goodfellow, Ian and Hardt, Moritz and Kim, Been},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, year = {2018}, eprint = {1810.03292}, archivePrefix = {arXiv}
}
@inproceedings{sixt2020explanations,
  title     = {When Explanations Lie: Why Many Modified {BP} Attributions Fail},
  author    = {Sixt, Leon and Granz, Maximilian and Landgraf, Tim},
  booktitle = {International Conference on Machine Learning (ICML)}, pages = {9046--9057}, year = {2020}, eprint = {1912.09818}, archivePrefix = {arXiv}
}
@incollection{kindermans2019unreliability,
  title     = {The (Un)reliability of Saliency Methods},
  author    = {Kindermans, Pieter-Jan and Hooker, Sara and Adebayo, Julius and Alber, Maximilian and Sch{\"u}tt, Kristof T. and D{\"a}hne, Sven and Erhan, Dumitru and Kim, Been},
  booktitle = {Explainable AI: Interpreting, Explaining and Visualizing Deep Learning}, series = {LNCS}, volume = {11700},
  pages = {267--280}, publisher = {Springer}, year = {2019}, eprint = {1711.00867}, archivePrefix = {arXiv}
}
@inproceedings{binder2023shortcomings,
  title     = {Shortcomings of Top-Down Randomization-Based Sanity Checks for Evaluations of Deep Neural Network Explanations},
  author    = {Binder, Alexander and Weber, Leander and Lapuschkin, Sebastian and Montavon, Gr{\'e}goire and M{\"u}ller, Klaus-Robert and Samek, Wojciech},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)}, pages = {16143--16152}, year = {2023},
  eprint    = {2211.12486}, archivePrefix = {arXiv}
}
@article{bilodeau2024impossibility,
  title   = {Impossibility Theorems for Feature Attribution},
  author  = {Bilodeau, Blair and Jaques, Natasha and Koh, Pang Wei and Kim, Been},
  journal = {Proceedings of the National Academy of Sciences}, volume = {121}, year = {2024}, eprint = {2212.11870}, archivePrefix = {arXiv}
}
@article{kramar2024atp,
  title   = {{AtP*}: An Efficient and Scalable Method for Localizing {LLM} Behaviour to Components},
  author  = {Kram{\'a}r, J{\'a}nos and Lieberum, Tom and Shah, Rohin and Nanda, Neel},
  journal = {arXiv preprint arXiv:2403.00745}, year = {2024}
}
@inproceedings{marks2025sparse,
  title     = {Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models},
  author    = {Marks, Samuel and Rager, Can and Michaud, Eric J. and Belinkov, Yonatan and Bau, David and Mueller, Aaron},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2025}, eprint = {2403.19647}, archivePrefix = {arXiv}
}
@article{zhang2026attribution,
  title   = {When Attribution Patching Lies: Diagnosis and a Second-Order Correction},
  author  = {Zhang, Luyang and Wang, Jialu},
  journal = {arXiv preprint arXiv:2606.09899}, year = {2026}
}
@misc{nanda2023attribution,
  title  = {Attribution Patching: Activation Patching at Industrial Scale},
  author = {Nanda, Neel}, year = {2023},
  howpublished = {\url{https://www.neelnanda.io/mechanistic-interpretability/attribution-patching}}, note = {unverified}
}
@article{meloux2025mechanistic,
  title   = {Mechanistic Interpretability as Statistical Estimation: A Variance Analysis of {EAP-IG}},
  author  = {M{\'e}loux, Maxime and Portet, Fran{\c{c}}ois and Peyrard, Maxime},
  journal = {arXiv preprint arXiv:2510.00845}, year = {2025}, note = {unverified}
}
@inproceedings{sundararajan2017axiomatic,
  title     = {Axiomatic Attribution for Deep Networks},
  author    = {Sundararajan, Mukund and Taly, Ankur and Yan, Qiqi},
  booktitle = {International Conference on Machine Learning (ICML)}, year = {2017}, eprint = {1703.01365}, archivePrefix = {arXiv}
}
@inproceedings{shrikumar2017learning,
  title     = {Learning Important Features Through Propagating Activation Differences},
  author    = {Shrikumar, Avanti and Greenside, Peyton and Kundaje, Anshul},
  booktitle = {International Conference on Machine Learning (ICML)}, pages = {3145--3153}, year = {2017}, eprint = {1704.02685}, archivePrefix = {arXiv}
}
@inproceedings{ancona2018towards,
  title     = {Towards Better Understanding of Gradient-Based Attribution Methods for Deep Neural Networks},
  author    = {Ancona, Marco and Ceolini, Enea and {\"O}ztireli, Cengiz and Gross, Markus},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2018}, eprint = {1711.06104}, archivePrefix = {arXiv}
}
@inproceedings{hesse2021fast,
  title     = {Fast Axiomatic Attribution for Neural Networks},
  author    = {Hesse, Robin and Schaub-Meyer, Simone and Roth, Stefan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, pages = {19513--19524}, year = {2021}, eprint = {2111.07668}, archivePrefix = {arXiv}
}
@inproceedings{hanna2024have,
  title     = {Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms},
  author    = {Hanna, Michael and Pezzelle, Sandro and Belinkov, Yonatan},
  booktitle = {Conference on Language Modeling (COLM)}, year = {2024}, eprint = {2403.17806}, archivePrefix = {arXiv}
}
@inproceedings{syed2024attribution,
  title     = {Attribution Patching Outperforms Automated Circuit Discovery},
  author    = {Syed, Aaquib and Rager, Can and Conmy, Arthur},
  booktitle = {Proceedings of the 7th BlackboxNLP Workshop}, year = {2024}, eprint = {2310.10348}, archivePrefix = {arXiv}, note = {unverified}
}
@article{janizek2021explaining,
  title   = {Explaining Explanations: Axiomatic Feature Interactions for Deep Networks},
  author  = {Janizek, Joseph D. and Sturmfels, Pascal and Lee, Su-In},
  journal = {Journal of Machine Learning Research}, year = {2021}, eprint = {2002.04138}, archivePrefix = {arXiv}, note = {unverified}
}
@inproceedings{zhang2025eapgp,
  title     = {{EAP-GP}: Mitigating Saturation Effect in Gradient-based Automated Circuit Identification},
  author    = {Zhang, Lin and Dong, Wenshuo and Zhang, Zhuoran and Yang, Shu and Hu, Lijie and Liu, Ninghao and Zhou, Pan and Wang, Di},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)}, year = {2025}, eprint = {2502.06852}, archivePrefix = {arXiv}, note = {unverified}
}
@article{suzuki2026lig,
  title   = {{LIG}: Layer-wise Integrated Gradients for Within-Layer Flow Analysis in Transformers},
  author  = {Suzuki, Eight and Hino, Hideitsu and Murata, Noboru},
  journal = {arXiv preprint arXiv:2606.21564}, year = {2026}
}
@inproceedings{dhamdhere2019important,
  title     = {How Important Is a Neuron?},
  author    = {Dhamdhere, Kedar and Sundararajan, Mukund and Yan, Qiqi},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2019}, eprint = {1805.12233}, archivePrefix = {arXiv}, note = {unverified}
}
@article{shrikumar2018computationally,
  title   = {Computationally Efficient Measures of Internal Neuron Importance},
  author  = {Shrikumar, Avanti and Su, Jocelin and Kundaje, Anshul},
  journal = {arXiv preprint arXiv:1807.09946}, year = {2018}, note = {unverified}
}
@article{ameisen2025circuit,
  title   = {Circuit Tracing: Revealing Computational Graphs in Language Models},
  author  = {Ameisen, Emmanuel and Lindsey, Jack and Pearce, Adam and Gurnee, Wes and Turner, Nicholas L. and Chen, Brian and Citro, Craig and Abrahams, David and Carter, Shan and Hosmer, Basil and others},
  journal = {Transformer Circuits Thread}, year = {2025},
  url     = {https://transformer-circuits.pub/2025/attribution-graphs/methods.html}
}
@article{heimersheim2024use,
  title   = {How to Use and Interpret Activation Patching},
  author  = {Heimersheim, Stefan and Nanda, Neel},
  journal = {arXiv preprint arXiv:2404.15255}, year = {2024}, note = {unverified}
}
@article{zhou2026negation,
  title   = {How Language Models Process Negation},
  author  = {Zhou, Zhejian and Zhou, Tianyi and Jia, Robin and May, Jonathan},
  journal = {arXiv preprint arXiv:2605.03052}, year = {2026}
}
@article{ramesh2026localizing,
  title   = {Localizing Prompt Ambiguity in Large Language Models with Probe-Targeted Attribution},
  author  = {Ramesh, Govind and Dou, Yao and Xu, Wei},
  journal = {arXiv preprint arXiv:2606.05486}, year = {2026}, note = {EMNLP 2026 per Semantic Scholar; cites RelP only}
}
@article{wang2026mechanist,
  title   = {Mechanist: {AI} as a Scientific Instrument for Discovering the Mechanisms of Intelligence},
  author  = {Wang, Mengru and Fang, Junfeng and Qiao, Shuofei and Xu, Zhenqian and Xu, Haoming and Wang, Haoxiong and Deng, Shumin and Yang, Linyi and Xu, Xin and Yao, Yunzhi and others},
  journal = {arXiv preprint arXiv:2608.12036}, year = {2026}
}
@inproceedings{mueller2025mib,
  title     = {{MIB}: A Mechanistic Interpretability Benchmark},
  author    = {Mueller, Aaron and others},
  booktitle = {International Conference on Machine Learning (ICML)}, year = {2025}, eprint = {2504.13151}, archivePrefix = {arXiv},
  note      = {unverified here; numbers quoted via Arora et al. App. C}
}
@misc{achtibat2024lxt,
  title  = {{LXT}: {LRP} eXplains Transformers (code; Mixtral composites in commit 6bfe2c8865, Qwen3-MoE in commit 2ab094b450)},
  author = {Achtibat, Reduan and others}, year = {2026},
  howpublished = {\url{https://github.com/rachtibat/LRP-eXplains-Transformers}}
}
@misc{transluce2026circuits,
  title  = {{TransluceAI/circuits}: code for ``Language Model Circuits Are Sparse in the Neuron Basis'' (HEAD 2d215d4)},
  author = {{Transluce}}, year = {2026}, howpublished = {\url{https://github.com/TransluceAI/circuits}}
}
```

---

## 5. Gaps (searched for, not found)

- **No RelP-on-MoE paper states its router treatment.** Shabalin & Piotrowski's Appendix N is silent on it; no other RelP / LRP circuit
  paper on an MoE was found.
- **No rule comparison against activation patching** for any gated product (SwiGLU, LSTM, routing). Published comparisons use input
  perturbation, plausibility or leave-one-out (You et al., the closest).
- **No propagation rule for top-k selection** (expert membership), no comparison of softmax vs sigmoid routers, no treatment of shared
  experts or of input-scaled routing (Llama-4) in any attribution paper; no LRP / DeepLIFT for vision MoEs, conditional computation or
  classic gating networks (the AME paper states the DeepLIFT gap explicitly).
- **No published failure analysis of RelP**, and no paper reporting a large-write / early-layer miss of LRP-type rules of the size we
  see (3 % of an effect that alone restores the whole logit difference). The closest are SFC App. H (attribution patching, Pythia-70M)
  and Zhang & Wang's out-of-radius case (Pythia-410M IOI), neither with LRP rules.
- **No "integrated LRP"** (LRP rules evaluated along an interpolation path and scored against patching) in the literature; Arora et al.'s
  code has "RelP + IG (acts.)" but the paper reports no numbers for it. Their "no gate" and "no half rule" variants likewise have no
  reported results.
- **The reference-based product rule** Δa(b + b′)/2 + Δb(a + a′)/2 (our derivation; exact for products under patching) was not found as
  a proposed LRP rule; GIM's limitation section and EAP-IG's clean-corrupted average are the nearest statements.
- Not opened (cited from secondary sources): Bach et al. 2015, Montavon et al. 2019 overview (certificate error on the authors' server,
  Springer paywall), Chefer et al. 2021, Voita et al. 2021, Ding et al. 2017, Nanda's blog, Li et al. ICLR 2026 full text (OpenReview PDF
  blocked; abstract via mlanthology), Meloux et al. 2025, EAP-GP, Integrated Hessians, conductance.
- Venue for Arora et al. (ICML 2026, spotlight) comes from search results (ICML virtual site / PMLR listing), not from a page I opened.
