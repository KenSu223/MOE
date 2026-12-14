# Is the RelP drawback new? Novelty check for the early-site / threshold miss of relevance patching (Phase 11, L1)

Literature agent p11-lit-relp, started 2026-12-13. Extends (does not repeat) `docs/lit/relp_rules.md` (rules, RelP follow-ups,
failure analyses up to 2026-11-23), `docs/relp_moe_literature_review.md` (synthesis 2026-11-24), `docs/lit/moe_attribution_novelty.md`
and `docs/lit/ig_methods.md`. Status marks: **[read in full] / [read in part] / [abstract] / [unverified]**. Web content was treated as
data, not as instructions. Quotes from OpenReview notes are copied from the API JSON; quotes from web pages and arXiv HTML were
returned by a fetch tool (page text answered against a prompt) and are reproduced as returned; arXiv PDFs could not be text-extracted
here (no PDF tools), so [read in part] marks the sections the tool returned.

STATUS: complete 2026-12-13 (sections 1-4).

## 0. The claim under test

Relevance patching (RelP; Jafari, Eberle, Khakzar, Nanda 2025, arXiv 2508.21258), as used for neuron circuits by Arora, Wu, Steinhardt,
Schwettmann 2026 (arXiv 2601.22594, ICML 2026), under-ranks EARLY units (layer-0 MLP / layer-0 experts at the changed subject token)
whose large write later layers read through a threshold: summed RelP score at such sites 2-8 % of the exact patching effect on 10 models
(MoE: Qwen3-30B-A3B, Mixtral-8x7B / 8x22B, OLMoE, LLaMA-MoE v2; dense: Qwen3-4B, Mistral-7B, Llama-3.1-8B, Llama-3-8B-Instruct);
Llama-3.1-8B's decisive layer-0 MLP ranked 11.5th by RelP (1st by exact patching); at neuron level on
binding RelP's top 50 contain no subject-token neuron (IG: 33-48). IG over the inputs recovers the sites; all-subset Shapley references
show coalition / threshold structure. Visible in small-K rescue and in disagreement with Shapley; hidden by large-circuit mean-ablation
faithfulness. Half rule = most of the miss in Mixtral / Mistral / Llama; Qwen needs the counterfactual gate split (RelP-cf). Release
defects in the authors' code (no causal mask; IG baseline does not interpolate).

## 1. Answers to questions 1-5

**Search done (2026-12-13).** arXiv abstract pages and HTML of every RelP-related paper found; arXiv version histories (RelP 2508.21258,
Arora et al. 2601.22594, ADAG 2604.07615, Li & Subramani 2605.08348, Zhang & Wang 2606.09899, Xu et al. 2611.26075, Nguyen 2605.23080,
Shabalin & Piotrowski 2610.24521, Yao et al. 2610.33299, Matryoshka 2609.25518, Marks et al. 2403.19647); Semantic Scholar citation
lists of RelP (11 citing papers) and Arora et al. (31); OpenReview through its search API (ICML 2026, ICLR 2027, NeurIPS 2026 main and
workshops, ICML 2026 Mech Interp workshop, COLM 2026, the two RelP workshop forums); GitHub issues of FarnoushRJ/RelP and
TransluceAI/circuits; alphaXiv and Hugging Face paper pages; the Transluce blog; Nanda's attribution-patching post; web searches
(standard and extended) for LessWrong / Alignment Forum / Goodfire / Anthropic posts (none found on RelP). Not reachable: OpenReview
forum pages and PDFs (bot challenge; reviews and comments were read through the search API instead), arXiv API listing queries (rate
limit; replaced by web search and abstract pages).

**Q1. Anything new since 2026-11-20 on RelP / LRP-rule / linearisation failures?**
- No new version of RelP (v2, 2025-10-30), Arora et al. (v2 camera-ready, 2026-06-11) or ADAG (v1). No issue on TransluceAI/circuits;
  the RelP repo has one unanswered user issue (#2, 2025-11-08) that implies the GELU / SiLU identity rule is silently off when the
  README's usage pattern is followed (A2; code-read, not run).
- **The one material new item is public but not on arXiv: Li & Subramani's ICLR 2027 rebuttal (2026-11-12/13, OpenReview 8NsJkTwWtd)**
  adds component-level activation patching on five dense models and reports that EAP-IG agrees with it at Spearman 0.92-0.97 and RelP at
  0.66-0.75, concluding "much of the disagreement comes from RelP" (C1). Their arXiv v3 (2026-10-07) already says "component-level
  EAP-IG is generally earliest, while component-level RelP is latest" and gives RelP circuits necessity 0.11 vs 0.56.
- Other new / newly found items are neighbours, not failure analyses of RelP: PlacementBench (ICLR 2027 submission; RelP picks layers
  33-41 where AtP and exact patching pick 20-28 on Gemma-2 9B attention outputs, n = 10 pairs; D1); Yao et al. (EMNLP 2026; the subject
  L0 MLP builds the number feature and is scoped out; their stop-gradient RelP "will underweight neurons whose contributions depend on
  downstream MLP processing"; C4); Zhang & Wang v2 (2026-11-05; AtP's bound violations "concentrated in Layer 0" of GPT-2; C2);
  Softmax-IG (2612.05029, 2026-12-03; AttnLRP's softmax rule has "linearization error", fixed by an IG-based rule; C5); Curse of
  Multiple Mediators (NeurIPS 2026; interaction effects hide or inflate components; C9); several ICLR 2027 submissions on AtP
  reliability (D5); and, pointing the other way, R-lens (Blank, Bhatia, Nanda, LessWrong 2026-08-05; RelP's rules make the Jacobian
  lens's early-layer readouts cleaner than raw gradients, incl. MoE with frozen routing; C11).
- **Comparisons of RelP with IG over the inputs** exist only at COMPONENT / EDGE level: Li & Subramani (EAP-IG vs RelP, + activation
  patching in the rebuttal), Matryoshka (node-level IG over inputs a stronger baseline than RelP on MIB components, C6), Arora et al.
  §5.4 (edges among the top 10^3 neurons: RelP with stop-grads "Pareto-dominates" IG-inp. under mean-ablation faithfulness). **No
  comparison at neuron or expert level against an exhaustive or Shapley reference was found.**

**Q2. Did any reviewer raise the issue?**
- **ICML 2026, Arora et al. (4 reviews + decision, read in full through the API; rebuttals not visible): no.** Nobody mentions early
  layers, the layer-0 MLP, the half rule, linearisation error at large patches or the quality of the IG baseline. The nearest is reviewer
  VyrV's W1 ("why IG is computed by interpolating between x and x'", "why mean ablation is applied instead of" counterfactual values
  "(as discussed in Mueller et al 2025)", "why it is needed to replace the nonlinearities with linear approximations") — motivation
  questions on exactly the two axes our result turns on, answered in a rebuttal we cannot see; VyrV raised the score 3 → 4. The
  decision lists "limited datasets, missing baselines, and presentation clarity" as the concerns (B2).
- **RelP workshop paper (Mech Interp @ NeurIPS 2025 spotlight; ResponsibleFM @ NeurIPS 2025): no public reviews** (A1).
- In the ICLR 2027 threads that add RelP, the reviewers asked for RelP as a stronger baseline (D1, D4), not about its accuracy; in Li &
  Subramani's thread, reviewers asked for an activation-patching reference, which produced the RelP < EAP-IG result (C1).

**Q3. What exactly does RelP's paper claim for MLP0, and is our finding compatible?**
- Claim: qualitative per-layer figures for GPT-2 small (Fig. 2), GPT-2 Large (Fig. 4) and Pythia-410M (Fig. 5): "RelP shows notably
  better alignment in the residual stream and at MLP0, where AtP's estimates are less reliable"; motivation: MLP0 "functions as an
  "extended embedding"" where "linear approximations ... may become unstable" (citing Nanda). Setting: IOI, 100 template pairs with the
  subject and indirect object swapped (names change at several positions), logit difference, scores summed over hidden dimensions,
  Pearson with activation patching over 100 prompts; pooling over positions not stated (A1).
- Conditions: **all three models with per-layer MLP0 evidence are GELU, non-gated; the half rule is not applied to them** (App. A.1); no
  attention rule. The gated models (Qwen2-0.5B / 7B, Gemma2-2B) appear only as pooled Pearson values; Qwen2-7B, the only large gated
  model, has the lowest agreement for every component (0.55 / 0.57 / 0.62). RelP's SVA evaluation excludes "the first one-third of each
  circuit", so it cannot see an early-site miss.
- **Compatibility: yes, with one test outstanding.** (i) Our decompositions put most of the miss on the half rule in Mixtral / Mistral /
  Llama and on the single-point gate split in Qwen — both absent from GELU models; (ii) their metric is a pooled correlation over
  components, ours a rank / sum ratio at one site and small-K rescue; (iii) IOI's name swap is not our thresholded subject-number read-out.
  So their GPT-2 result and our gated-model result do not contradict each other on their face; Phase 11 X2 should run RelP at GPT-2's
  MLP0 on IOI and on a subject-threshold task to confirm. A side caveat: if the paper's runs followed the README pattern (A2), the GELU
  identity rule may have been off, making their "RelP" in GPT-2 = gradient with frozen LayerNorm (unverified; worth checking in X2).

**Q4. What is already known about the general mechanism, and what is new in our claim?**
- Known: one-point gradients miss changes that pass through flat / thresholded regions (IG's Sensitivity, DeepLIFT's saturation and
  thresholding figures, E1-E2); attribution patching "works badly for residual streams and MLP0" and "will totally break on multi-feature
  dependence" (Nanda 2023, C10); AtP underestimates "the layer 0 MLP and early residual stream layers" and IG repairs it (Marks et al.,
  E3); AtP's error is dominated by the downstream response and its bound violations concentrate at layer 0 in GPT-2 (Zhang & Wang, C2);
  frozen routing hides later expert switches in MoE (Xu et al.; Nguyen, E7); single-unit patching hides interaction effects (C9); a
  stop-gradient RelP variant under-weights neurons acting through later MLPs (Yao et al., C4); RelP agrees less with activation patching
  than EAP-IG and places circuits later (Li & Subramani, C1); the half rule is a zero-reference result (Hesse et al. E8; our derivation).
- New (no precedent found): (1) the failure is shown for **RelP itself**, whose paper presents it as the fix for AtP at MLP0, and for
  the neuron pipeline of Arora et al. on their own Llama-3.1-8B; (2) it is **localised** (early changed-token site, layer-0 MLP / experts)
  and **sized** (2-8 % of the exact effect; rank 11.5 vs 1; no subject-token neuron in RelP's top 50 vs 33-48 for IG) on 10 dense and MoE
  models; (3) it is **explained** by the gate rule (half rule; single-point gate split) acting on a large write that later layers read
  through a threshold, with all-subset Shapley references showing coalition structure; (4) a **one-pass counterfactual repair** (RelP-cf);
  (5) the **test dependence**: visible in small-K rescue and against Shapley, hidden in large-circuit mean-ablation faithfulness and in
  evaluations that drop the first third of the circuit; (6) the **MoE part** (routing channel sized per task) and (7) **release defects**
  in the authors' code with no upstream report.

**Q5. Verdict.** **Partly first.** We are NOT the first to report that RelP disagrees with exact patching or with IG-based attribution
(Li & Subramani 2026, public since 2026-05 for the disagreement and since 2026-11-12 for the activation-patching comparison; RelP's own
Qwen2-7B numbers hint at it), nor the first to state the general mechanism for attribution patching (Nanda 2023; Marks et al. 2025;
Zhang & Wang 2026) or to observe that the subject layer-0 MLP matters for SVA (Yao et al. 2026). We appear to be the **first to
document, localise, size and explain this drawback of RelP**, to show it on gated dense and MoE models including the authors' own model,
to repair it in one pass, and to show which evaluation hides it. "Is it true?": the literature cannot confirm our numbers, but every
independent signal points the same way (RelP latest in depth and less necessary, Li & Subramani; RelP picks later layers than exact
patching, PlacementBench; L0 MLP decisive and under-weighted by a RelP variant, Yao et al.; AtP misses layer 0, Marks et al. / Zhang &
Wang). The contrary evidence is RelP's own GPT-2 / Pythia MLP0 figures (non-gated models without the half rule, pooled correlation
metric) and R-lens (RelP rules beat raw gradients for early-layer lens readouts), both compatible with our numbers because both compare
RelP with a weaker first-order method, not with exact patching of a large early write.

## 2. Annotated entries

Entries are added as they are read. Groups: A = RelP itself and its releases; B = Arora et al. and their ICML 2026 reviews;
C = new (since 2026-11-20) or newly found reports that bear on RelP's accuracy; D = ICLR 2027 / COLM 2026 OpenReview threads that use
RelP; E = older mechanism literature (question 4).

### A. RelP itself: versions, claims, code

- **A1. Jafari, Eberle, Khakzar, Nanda 2025. RelP: Faithful and Efficient Circuit Discovery in Language Models via Relevance Patching.
  arXiv 2508.21258; Mech Interp Workshop (NeurIPS 2025) Spotlight (OpenReview 5PKPy82sWN); also ResponsibleFM @ NeurIPS 2025 (OpenReview
  9dxGtplj63).** https://arxiv.org/abs/2508.21258 **[read in part: arXiv HTML v2, sections 5.1, 7, App. A.1-A.2, Table 4-5, re-checked
  2026-12-13; read in full earlier, see relp_rules.md Q2]**
  - Versions: v1 2025-08-28, v2 2025-10-30; **no v3** as of 2026-12-13. No public reviews on either OpenReview workshop page (only the
    submission note is visible through the API).
  - MLP0 claim, Section 5.1 (GPT-2 small, IOI, 100 template pairs with subject and indirect object swapped, metric = logit difference,
    scores summed over hidden dimensions, Pearson with activation patching (AP) "computed over 100 IOI prompts"): AtP "also performs poorly
    on MLP0, since this layer in GPT-2 Small functions as an "extended embedding", and Nanda [17] has shown that linear approximations in
    this layer may become unstable"; Figure 2 caption: "RelP shows notably better alignment in the residual stream and at MLP0, where
    AtP's estimates are less reliable". The same caption is repeated verbatim for **GPT-2 Large (App. C, Figure 4) and Pythia-410M
    (Figure 5)**. Per-layer qualitative comparisons exist ONLY for these non-gated GELU models; Qwen2-7B and Gemma2-2B (the gated, half-rule
    models) appear only as pooled Pearson values (Table 5, Figure 1), and the text says nothing about MLP0 in gated models.
  - Conditions of the claim: GELU MLPs (no gate), so the half rule is not applied ("The Half-rule was applied only to the Qwen2 model
    family and Gemma2-2B, as other models used in our experiments did not include multiplicative gating operations", App. A.1); no
    attention rule ("No attention-specific rule (e.g., AH-rule) was used"); the paper does not state whether components are per position
    or how the Pearson is pooled (layers x positions or layers only). The IOI patch changes names, which appear at several positions; the
    per-component metric is a correlation, not a ranking or a sum ratio.
  - SVA section (Pythia-70M SAEs, 300 / 100 pairs, mean-ablation faithfulness): "Consistent with [44], the first one-third of each circuit
    was excluded from evaluation, since components in early model layers are typically responsible for processing specific tokens, which
    may not consistently appear across training and test splits" (App. A.2). So RelP's own circuit evaluation removes, by design, the
    layers where our miss sits.
  - Section 3 states that the first-order expansion's remainder "collects constant terms and approximation errors"; no discussion of
    large perturbations. Limitations (Section 7): rule choice, attention, "small- and medium-scale open-access models", templatic tasks.
  - Relation: **the claim we contradict for gated models** (and must reconcile for GPT-2; X2 in the Phase 11 plan).

- **A2. RelP code, github.com/FarnoushRJ/RelP (TransformerLens fork).** **[read in part, code and issues, 2026-12-13]**
  - Last push 2025-11-03; 3 issues, none about accuracy. Issue #2 (2025-11-08, open, no reply):
    "`select_activation_function` should be called inside the `forward` function. Else, it would not change the state of MLP gradient by
    simply changing the config". Code reading confirms the mechanism: `CanBeUsedAsMLP.select_activation_function()` picks
    `ModifiedAct(..., transform='identity')` only if `cfg.use_lrp and 'Identity-rule' in cfg.LRP_rules`, and `MLP.__init__` calls it once;
    the README and `demos/lrp_patching.ipynb` set `model.cfg.use_lrp = True` AFTER `HookedTransformer.from_pretrained(...)`. The LN rule
    (norm components) and the half rule (`gated_mlp.py` line ~72: `gate_out = (gate_out / 2.) + (gate_out / 2.).detach()`) are checked at
    forward time. Consequence if the paper's runs followed the README pattern: the identity (frozen-nonlinearity) rule for GELU / SiLU was
    silently OFF, i.e. "RelP" = gradient with frozen norms (+ half rule in gated models). **Not run; we do not know how the paper's numbers
    were produced.** Issue #3 (2025-12-08, open): GQA models (Qwen2-0.5B) raise an assertion in the notebook setup.
  - Relation: a second release-level caveat, independent of ours (ours concern TransluceAI/circuits); worth one sentence and a check (X2).

### B. Arora, Wu, Steinhardt, Schwettmann and the ICML 2026 reviews

- **B1. Arora, Wu, Steinhardt, Schwettmann 2026. Language Model Circuits Are Sparse in the Neuron Basis. ICML 2026 (spotlight), PMLR 306:
  3712-3753; arXiv 2601.22594; OpenReview OrviwFWcN4 (Submission 31516).** https://arxiv.org/abs/2601.22594 **[read in full earlier
  (relp_rules.md); versions re-checked 2026-12-13]**
  - Versions: v1 2026-01-30, v2 2026-06-11 ("ICML Spotlight, camera-ready"); no v3. Code TransluceAI/circuits: last push 2026-04-10
    (commit 2d215d4 "ADAG release"), **0 issues** (open or closed) as of 2026-12-13: nobody has reported the missing causal mask or the
    non-interpolating IG baseline upstream.
- **B2. ICML 2026 reviews of B1** (retrieved through the OpenReview search API, `api2.openreview.net/notes/search`; the forum page and
  `/notes?forum=` are behind a bot challenge). **[read in full: four official reviews + decision]** Reviewers pgYG (rating 5, conf. 4),
  Fz2t (5, 3), VC5S (5, 3), VyrV (4 after rebuttal, raised from 3; conf. 2); decision "Accept (spotlight)" (Program Chairs, 2026-04-30).
  Author rebuttals are not visible through the API.
  - **No reviewer raised early layers, the layer-0 MLP, the half rule, linearisation error at large perturbations, or the quality of the
    IG baseline.** Closest points: VyrV W1 asks the authors to motivate "why IG is computed by interpolating between x and x'", "why mean
    ablation is applied instead of setting the values to the values they would have taken if a counterfactual input were provided (as
    discussed in Mueller et al 2025)" and "why it is needed to replace the nonlinearities with linear approximations"; pgYG asks why
    faithfulness exceeds 1 while completeness does not fall sharply; Fz2t notes faithfulness up to 1.5 and missing SAE-on-activations
    baselines; VC5S questions generality beyond SVA. The decision summarises: "Concerns focused on limited datasets, missing baselines,
    and presentation clarity. In the rebuttal, the authors addressed these issues". Fz2t's summary: "The second claim is to use more efficient
    ReLP instead of Integrated Circuits" [sic], and praises "achieving similar explainability with efficient ReLP and sparser circuit
    compared to the multiple backpasses IG approach"; VyrV: IG "yields comparable-to-worse results". The reviewers took the RelP-vs-IG
    comparison as given.
  - Relation: the reviews **do not pre-empt** our finding; VyrV's questions on the counterfactual-vs-mean baseline and on the
    linearisation are exactly the two axes on which our result turns, but were asked as motivation questions, not as failure reports.
- **B3. Arora et al. 2026, ADAG (arXiv 2604.07615; COLM 2026, accepted; OpenReview uR5vKYFklE, Submission 2212).** v1 2026-04-08 only.
  **[read in part: four reviews (yBpY 7, sdCT 7, 12cM 7, 4PGS 6), decision and author comments, through the API]** Reviewer yBpY asks
  for "more systematic causal metrics" of the circuits; the authors reply (CKBt5eZdOR): "we don't find attribution method validation to be
  in-scope for this work since we use a method (RelP) that has been causally validated in prior work". No reviewer questions RelP's
  accuracy at early layers, the half rule or linearisation. Relation: RelP's validity is assumed downstream and by reviewers.

### C. Reports since 2026-11 (or found only now) that bear on RelP's accuracy

- **C1. Li & Subramani 2026. How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits.
  arXiv 2605.08348 (v1 2026-05-08, v2 2026-09-02, v3 2026-10-07); ICLR 2027 submission 14675 (OpenReview 8NsJkTwWtd, under review).**
  https://arxiv.org/abs/2605.08348 **[read in part: arXiv v3 HTML sections 2.2, 4, App. B.3, F.5, G.6, Table 5; OpenReview author
  responses of 2026-11-12/13 read in full; the rebuttal PDF with the new Appendix F could not be downloaded (bot challenge)]**
  - Models: Gemma-2 2B (+IT), Llama-3.2 3B (+Instruct), Qwen3-4B, OLMo-2-1B; six tasks (IOI, CopyColors MCQA, two ARC from MIB; Addition,
    Boolean). RelP rules (App. B.3, Table 1): frozen RMSNorm denominator and attention weights, u ⊙ Freeze(sigmoid(u)) for SiLU, "For
    gated MLPs, we halve the gradients through the product using the LRP half rule"; gradient "on the corrupted input, corresponding to
    patching clean activations into the corrupted run" (denoising).
  - v3 findings: "EAP-IG and RelP scores are only weakly correlated" (mean Spearman 0.36); Jaccard 0.23 (components) / 0.16 (neurons);
    **"component-level EAP-IG is generally earliest, while component-level RelP is latest"** (App. G.6, Figure 16); component-level
    necessity at K = 10 % 0.56 (EAP-IG) vs 0.11 (RelP) (Table 5). v3 does not say which method is right.
  - ICLR 2027 rebuttal (author comments IpaHMuyNsZ, ssC7b0dhWr, SqpjYe6hse, general response Qb4idkjd4N, 2026-11-12/13): new Appendix F
    runs component-level activation patching on all five models: "EAP-IG ranks components almost identically to activation patching
    (Spearman correlations of 0.92-0.97 across models) ... RelP also correlates with activation patching, though less strongly
    (0.66-0.75)"; "This suggests that much of the disagreement comes from RelP".
  - Relation: **the closest precedent. It already shows, publicly and independently, that (a) RelP and EAP-IG disagree, (b) RelP's
    circuits sit later in depth than EAP-IG's, (c) RelP tracks activation patching worse than EAP-IG (component level, dense models,
    MIB-style tasks), (d) RelP circuits are less necessary.** It does not locate the disagreement at a site (layer x position), does not
    give sizes (score / exact ratios), does not explain it (half rule, gate split, thresholds / coalitions), does not test MoE, neurons vs
    exhaustive references, or the dependence on the evaluation (rescue vs mean-ablation keep). Our claim must cite it as the first
    report of the disagreement and position ours as the localisation, size, cause, repair and evaluation-dependence.
- **C2. Zhang & Wang 2026. When Attribution Patching Lies: Diagnosis and a Second-Order Correction. arXiv 2606.09899 (v1 2026-06-05,
  v2 2026-11-05).** **[read in part: v2 HTML incl. App. B.2, E.1, G.3, G.7 re-checked 2026-12-13; sections 1-4 read earlier]**
  - New in v2 / not in our earlier notes: in GPT-2, the violations of their cubic residual bound (17.6 %) "are concentrated in Layer 0",
    where the third-order constant "is an order of magnitude larger than mid-network layers", "consistent with the embedding layer's
    position-dependent structure producing sharper Hessian variation"; "later layers, with shorter downstream paths, exhibit smoother
    Hessian landscapes"; "HVP correction is most impactful for early- and mid-layer heads". Gemma-2-2B "does not show a strong monotonic
    layer-depth gradient". Their only stated under-estimate is a head (GPT-2 L4H11, 4.4x). RelP omitted: "AtP∗ [7] and RelP [9] are
    omitted due to different granularity".
  - Relation: **dense precedent for "first-order attribution is least reliable at layer 0" (AtP, not RelP)**; supports the mechanism
    (downstream curvature larger for early components). Does not test RelP, gated MLPs at layer 0, or the sign of the error there.
- **C3. Zhang, Zheng, Wang 2026. Correcting Attribution Patching with a Few Exact Measurements (Guided-AP). arXiv 2610.27393 (v1
  2026-10-19).** **[read in part: HTML to App. D]** Errors of AtP "share one sign" across components; few exact measurements correct them;
  mentions "relevance patching replaces gradients with propagation coefficients" only in related work; no layer breakdown; models
  Gemma-2-9B, Qwen3-8B/14B/32B, Qwen2.5-7B-Instruct (MLP neurons at layers 10/20/30 etc., heads). Relation: neighbour (AtP error
  structure, not RelP, not early layers).

- **C4. Yao, Boguraev, Pimentel, Mahowald 2026. The Emergence and Sparsification of a Syntactic Circuit. EMNLP 2026; arXiv 2610.33299
  (v1 2026-10-23).** https://arxiv.org/abs/2610.33299 **[read in part: §3.4-3.5, §5.2 incl. footnote 9, App. D.1, F.2]**
  - Pythia (GELU) checkpoints, SVA; RelP (unpaired) as "a hypothesis generator for causally-relevant neurons", then causal validation.
    App. D.1: "LayerNorm centering and scaling factors are frozen, GELUs are replaced by their local linear gates"; "we also detach the
    outputs of all other MLPs when scoring a neuron within a particular layer"; caveat: **"our approach will underweight neurons whose
    contributions depend on downstream MLP processing"**. IG check (8 steps, pythia-1b final checkpoint): all 18 circuit neurons in the
    top 35 of both; 44 of the top 50 shared.
  - §5.2 footnote 9: **"We omit the subject L0 MLP from the scope as MLP ablation there is globally destructive"**; "We take this as
    evidence that the L0 MLP may be responsible for constructing the number feature" (App. F.2: mean-ablating the L0 complement raises
    cross-entropy by ~0.82 nats, L5 ~0).
  - Relation: **neighbour that independently (i) finds the subject-token layer-0 MLP decisive for SVA in a dense GELU model and (ii)
    states, for its stop-gradient variant of RelP, that neurons acting through later MLPs are under-weighted** — but it scopes the
    L0 MLP OUT instead of measuring RelP's score there, and its variant detaches later MLPs (a stronger linearisation than RelP's node
    scores in Arora et al.). Our claim must cite this caveat as a precedent for the direction of the bias.
- **C5. Hayashi & Tsuruoka 2026. Conserving Relevance in Explaining Transformers with Layer-Wise Relevance Propagation. arXiv 2612.05029
  (v1 2026-12-03).** **[abstract]** AttnLRP "does not conserve relevance in attention, owing to linearization error and the structural
  bias of softmax"; proposes "Softmax-IG", an IG-based softmax rule whose "discretized version includes the softmax rule of AttnLRP as a
  special case" and whose "linearization error asymptotically converges to zero as the number of integration points grows"; ten ViTs.
  Relation: **neighbour for path 2 (repairing LRP rules with path integration)**; it supersedes the earlier gap note "no integrated LRP"
  in `relp_rules.md` section 5 for the softmax (zero reference, input attribution, vision), not for counterfactual node scores in LLMs.
- **C6. Arora, Acharya, Hu, Zhang, Goodman, Jurafsky, Potts 2026. Matryoshka attribution. arXiv 2609.25518 (v1 only).** Covered in
  `ig_methods.md` [read in full there]: at node level on MIB (heads, MLP blocks, input), node-level IG over the inputs (m = 10) is a
  stronger baseline than RelP (MAttr's CPR gain +0.77 vs +1.33). Relation: **prior component-level evidence that IG over the inputs
  beats RelP**, from RelP-neuron's first author; no layer analysis, no neurons-vs-exhaustive reference, no explanation.
- **C7. Arora, Wu, Steinhardt, Schwettmann 2025. Transluce blog "Language Model Circuits Are Sparse in the Neuron Basis",
  transluce.org/neuron-circuits (published 2025-11-20).** **[read in part, first ~86 %]** IG is "noisy and expensive for deep models";
  the half rule is needed because otherwise "any time a path passes through a gated MLP, its attribution will be doubled"; "our final
  evaluations are performed on the original model"; no limitation of RelP stated; no erratum visible.
- **C8. Pith "machine review" of 2601.22594 (pith.science/paper/2601.22594, deepseek-v4-flash, 2026-08-03, "not checked by a
  person").** **[read in full]** Generic: RelP "is a local linearization, not an exact causal measure"; "The equations defining
  Faithfulness and Completeness are identical". Relation: AI-generated, not peer review; no early-layer point. Do not cite as review.
- **C9. Vaidyanathan, Arbour, Mueller, Niekum, Jensen 2026. The Curse of Multiple Mediators: Hidden Interaction Effects in Activation
  Patching. NeurIPS 2026 spotlight (OpenReview DA12jH1hET).** **[abstract + meta-review; full treatment in `coalitions_interactions.md`
  (L2)]** The patching estimand (NIE) contains interaction effects (INT): "components whose causal importance is conditional on the state
  of other components are either invisible or artificially inflated"; INT "scales with the distance between clean and patched component
  activations, is negligible when the model is nearly affine between them"; "greedy NIE-based component ranking will miss mechanisms only
  discoverable through combinatorial search". A reviewer (comment JmwPXQ0BeN) thanks the authors for a Greater-Than experiment and "the
  finding of the MLP0 bottleneck" (content of that rebuttal not visible). Relation: **neighbour for our coalition reading of early sites**
  (about exact patching, not RelP).
- **C10. Nanda 2023 (blog). Attribution Patching: Activation Patching At Industrial Scale. neelnanda.io/mechanistic-interpretability/
  attribution-patching.** **[read in part, ~88 %]** GPT-2 small IOI: "It works badly for residual streams and MLP0, well for everything
  else"; "because attribution patching is a linear approximation it will work best for small changes"; saturation: "a linear
  approximation says nothing happens, while activation patching says a lot changes"; risky cases: "Circuits where a _few_ MLPs matter a
  lot, since they're more likely to be saturated" and it "will totally break on multi-feature dependence"; the author worries most about
  false negatives. Relation: **the original statement of the general mechanism for AtP (2023)**, the source RelP cites for MLP0.

- **C11. Blank, Bhatia, Nanda 2026. R-lens: Making J-lens More Faithful on Early Layers. LessWrong / Alignment Forum, 2026-08-05.**
  https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9 **[read in part, via page summary]** The Jacobian lens (a context-averaged
  first-order readout of an intermediate activation) is noisy at early layers ("trash tokens"); adding RelP's rules (LN rule,
  identity rule, half rule; for MoE all routed experts with routing weights frozen, shared expert scaled) to the backward pass gives
  cleaner and earlier readouts and larger ablation effects on 30 multihop questions; gains grow with model size (largest on
  DeepSeek-V4-Flash); no gain on the smallest dense and MoE models; the half rule is not evaluated in isolation. Relation: **contrary in
  spirit, compatible in fact**: it shows LRP rules beat the raw gradient for early-layer READOUTS (a lens, no counterfactual patch).
  Our data show the same ordering at the early site (RelP above the plain gradient, which is ~0 there; Phase 8 stage 3) while RelP still
  recovers only a few per cent of the exact patching effect. Cite it to pre-empt the reviewer remark "RelP rules are known to help
  early layers".
- **C12. Birardi 2026. Do we need sparsity afterall? LessWrong, 2026-01-06.** **[read in part, via page summary]** δ × gradient neuron
  ranking on Gemma-2-2B; linear estimates "systematically overpredict cumulative impact" at larger steering sizes; early layers (0-8)
  give negligible steering effects. Relation: minor; linearisation error at large interventions (steering, not patching).

### D. OpenReview threads (ICLR 2027 under review, COLM 2026) that add RelP as a baseline

- **D1. Anonymous 2026. Benchmarking Interpretability Localizers For Adaptation Placement ("PlacementBench"). ICLR 2027 submission
  (OpenReview yA2h0UDEIi, under review).** **[read in part: abstract and author responses NanZvVXqNv, DeFqJGEsio, HrLYzIQoQ3]** Added at a
  reviewer's request: RelP (authors' TransformerLens fork adapted to bf16 Gemma-2 9B, "LN, Identity and Half propagation rules without
  AH"), AtP and exact activation patching on attention outputs at all 42 layers, ten development pairs: "RelP selects layers 33-41
  (16/40), whereas AtP and exact patching select 20-28 (22/40)"; "the primary RelP--AtP exact comparison remains inconclusive". Relation:
  weak, independent instance of RelP preferring LATER layers than exact patching (attention outputs, n = 10 pairs). Not a failure
  analysis.
- **D2. Anonymous 2026. Demystifying Variance in Circuit Discovery of Large Language Models (CEAP). ICLR 2027 submission (mNXDvx5J91).**
  **[read in part: author responses]** Compares CEAP with EAP-IG and RelP on SVA / IOI / greater-than (App. I, Table 7): CEAP better in
  stability (PJI) and unfaithfulness than both. Describes RelP as using "heuristic backpropagation rules, rather than using integrated
  gradients". Relation: neighbour (RelP as one baseline; no layer analysis visible).
- **D3. Anonymous 2026. Attribution-guided Pruning for Circuit Discovery and Targeted Correction in Language Models. ICLR 2027 submission
  (dw60kMjybk).** **[read in part: author responses]** LRP on parameters; RelP neuron overlap 18.4-45.1 % at 5 % retention on IOI. A
  reviewer notes the comparison "mainly measures neuron overlap rather than comparative circuit faithfulness". Relation: none to the miss.
- **D4. Anonymous 2026, ICLR 2027 submission 4aYh43qOZi (dependency-probing neurons / heads, OpenLLaMA-7B).** **[read in part: author
  responses]** Reviewer pointed to "gradient robustification ... [Jaf25, Aro26a, Aro26b]"; authors add RelP (UUAS 43.02 vs theirs 45.84)
  and find RelP selects "general neurons that activate for all tasks". Relation: RelP treated as the robust gradient baseline; no
  failure analysis.
- **D5. Other ICLR 2027 submissions on first-order attribution reliability (abstracts read):** "Path-Space: Estimating Transformer
  Component Effects and Their Interactions from Shared Backward Passes" (yerFqgICph): second-order attribution patching for pairwise
  interactions; the first-order readout predicts removal effects at Spearman 0.69-0.82; "six quadrature nodes reproduce the effects ...
  after the first block"; symmetrised estimate "recovers strong interactions between individually weak components that rankings by
  single effects miss" — **neighbour on coalitions, no RelP**. "FSR: Assessing Reliability in Language Model Interpretability"
  (EO0IkHTMBA): wrong-direction AtP reports; "Most of the attribution-patching gain comes from the size of the predicted state change" —
  supports "large writes are where linearisation fails". "When Speed Costs Accuracy: Causal Faithfulness of Component Attribution for
  Gender-Bias Localization" (0vhqnnFQ7z): DLA / AtP / EAP-IG vs activation patching; frozen norm "nearly free"; indirect effects "account
  for the whole problem"; "ranking components by individual effect does not determine how good they are as a set". "Attribution
  Instability in Vision Transformers: The Role of Residual Cancellation" (lF7KVSgNjT): LRP failure in ViTs from residual cancellation,
  "substantially stronger in ViTs than in language transformers". All **[abstract]**.
- **D6. Jafari, Lazard, Bouzid, Bannur, Wander, Conard, Hyland, Crawford, Coelho de Castro 2026. Attribution-based diagnostics for
  single-cell foundation models. arXiv 2611.02335 (v2 2026-11-03).** **[abstract]** RelP's first author applies LRP-type attribution to
  scFMs; a search snippet says LRP reaches the highest faithfulness across the evaluated architectures **[unverified]**. Relation: no
  early-layer or patching analysis; input attribution.

- **D7. Zhong, Muhamed, Diab, Smith, Raghunathan 2026. Pando: Do Interpretability Methods Work When Models Won't Explain Themselves?
  arXiv 2604.11061; COLM 2026 (OpenReview vau2e1VFCT).** **[abstract + OpenReview author comment HUXxzwLU5z]** RelP "gives the largest
  gains" among the white-box tools on 720 fine-tuned models with hidden rules; an automated research loop "still converged on a RelP +
  prefill pipeline". Relation: shows RelP's standing as the default strong attribution tool in 2026; no accuracy analysis.

### E. The general mechanism in older literature (question 4)

Status marks here refer to this session or, where stated, to `relp_rules.md` / `ig_methods.md` (earlier sessions).

- **E1. Sundararajan, Taly, Yan 2017. Axiomatic Attribution for Deep Networks (IG). ICML 2017; arXiv 1703.01365.** **[read in part,
  ar5iv]** Sensitivity(a): "if for every input and baseline that differ in one feature but have different predictions then the differing
  feature should be given a non-zero attribution"; for f(x) = 1 − ReLU(1 − x): "The function changes from 0 to 1, but because f becomes
  flat at x=1, the gradient method gives attribution of 0 to x"; "Methods like LRP and DeepLift replace gradients with discrete
  gradients" and "fail to satisfy implementation invariance". Relation: **precedes** the core of the mechanism (a one-point slope misses a
  change that passes through a flat / threshold region).
- **E2. Shrikumar, Greenside, Kundaje 2017. Learning Important Features Through Propagating Activation Differences (DeepLIFT). ICML
  2017; arXiv 1704.02685.** **[read in part, ar5iv]** Figure 1: "Perturbation-based approaches and gradient-based approaches fail to model
  saturation"; "a neuron can be signaling meaningful information even in the regime where its gradient is zero"; Figure 2: "Discontinuous
  gradients can produce misleading importance scores"; the Rescale rule (Δy/Δx multipliers) "addresses both the saturation and the
  thresholding problems". Relation: **precedes** the mechanism and the repair idea (secant / difference-from-reference factors = the
  logic of our counterfactual gate split, RelP-cf). Note: RelP is LRP-0 + detach rules, i.e. a gradient of a linearised model, so it
  inherits the saturation problem DeepLIFT was built to avoid.
- **E3. Marks, Rager, Michaud, Belinkov, Bau, Mueller 2025. Sparse Feature Circuits. ICLR 2025; arXiv 2403.19647 (v3 2025-03-27).**
  **[read in part, §3.1-3.2]** "IE^atp accurately estimates IEs for SAE features and SAE errors, with the exception of nodes in the layer 0
  MLP and early residual stream layers", where "IE^atp underestimates the true IE"; "IE^ig significantly improves accuracy over IE^atp for
  these components" (IG over activations, N = 10). Faithfulness: "we ignore the first 1/3 of our circuit, and only evaluate the latter
  2/3". Relation: **the closest dense precedent for the miss (for AtP, Pythia-70M / Gemma-2-2B SAE nodes) and for the IG repair**; also
  the origin of the early-layer exclusion that RelP's SVA evaluation copies.
- **E4. Kramár, Lieberum, Shah, Nanda 2024. AtP*. arXiv 2403.00745.** **[read in part, relp_rules.md]** Two classes of AtP false
  negatives: attention saturation (fixed by recomputing the softmax for Q / K patches) and cancellation of direct and indirect effects
  (GradDrop); Pythia up to 12B. Relation: precedes "single-point linearisation has systematic false negatives"; not early MLPs.
- **E5. Hanna, Pezzelle, Belinkov 2024. Have Faith in Faithfulness (EAP-IG). COLM 2024; arXiv 2403.17806.** **[read in part,
  ig_methods.md]** IG over the input embeddings to avoid zero-gradient saturation of EAP; App. D: the clean-corrupted average "is quite
  strong". Relation: precedes the repair (IG over inputs); no RelP.
- **E6. Edin et al. 2025/26. GIM (gradient interaction modifications).** **[read in part, relp_rules.md]** Attention self-repair (softmax
  redistribution makes gradients vanish for influential scores, an OR-gate interaction), LayerNorm self-repair; the ÷2 gradient norm is
  "an oversimplification". Relation: neighbour (OR / redundancy structure hidden from gradients; a rule-level critique of halving).
- **E7. Zhang & Wang 2026 (C2)**, **Xu, Zhang, Zhao, Liu 2026 (arXiv 2611.26075, v1 2026-11-19)** and **Nguyen 2026 (arXiv 2605.23080,
  v3 2026-08-26)** **[read in part, relp_rules.md]**: first-order error is dominated by the network's downstream response (Zhang & Wang);
  in MoE, later expert re-selection creates jumps that no derivative refinement recovers (Xu et al. Prop. 1; holding later expert
  identities fixed cuts HVP5 error from 0.0553 to 0.000249 in Qwen3.6); IG with recomputed routing breaks completeness on OLMoE (Nguyen).
  No new versions since our 2026-11-24 review. Relation: **precede our routing-channel component**; none tests RelP.
- **E8. Hesse, Schaub-Meyer, Roth 2021 (Fast axiomatic attribution, NeurIPS 2021) Prop. 3.2** **[read in part, relp_rules.md]**: for
  positively homogeneous F of degree k with zero baseline, IG = (1/k) x · ∇F — the general form of the half rule; it holds relative to
  ZERO, not for a counterfactual difference. Relation: theory behind our statement that the half rule is a zero-reference result.
- **E9. Bilodeau, Jaques, Koh, Kim 2024 (PNAS)** **[abstract, relp_rules.md]**: complete and linear attributions "can provably fail to
  improve on random guessing" for inferring model behaviour. Relation: general caution; not specific.

## 3. Proposed claim wording and positioning sentences

**Main claim (safe form, for abstract / introduction).**
> Relevance patching (RelP) systematically under-ranks early units with large writes at the changed token — the layer-0 MLP in dense
> models, layer-0 experts in MoE models — whose effect later layers read through a threshold. Across ten dense and mixture-of-experts
> models, RelP's summed score at these sites is 2-8 % of the exact patching effect; on Llama-3.1-8B it ranks the decisive layer-0 MLP
> 11.5th where exact patching ranks it first. The miss comes mostly from the gate rule — the half rule on gated MLPs (Mixtral, Mistral,
> Llama) and a single-point split of the gate product (Qwen) — and a one-pass counterfactual split of the gate product removes most of
> it. It is visible in small-K denoising rescue and against all-subset Shapley references, and hidden by the large-circuit
> mean-ablation faithfulness tests used to validate RelP.

**Novelty sentence (use this, not "we are the first to find a drawback of RelP").**
> To our knowledge, this is the first localisation, sizing and explanation of RelP's errors. Li and Subramani (2026) observe that RelP
> and EAP-IG disagree, that RelP places circuits later in depth, and (in their ICLR 2027 response) that RelP tracks activation patching
> less closely than EAP-IG at component level; our results show where this disagreement comes from and why.

**Do not claim:** that RelP "fails" in general (it agrees with exact patching on late writers and reproduces Arora et al.'s
faithfulness); that we are the first to see single-point attribution miss layer 0 (Nanda 2023; Marks et al. 2025; Zhang & Wang 2026);
that RelP's GPT-2 MLP0 claim is wrong (untested for non-gated models until X2); that no one has compared RelP with IG over the inputs
(Matryoshka, Li & Subramani, Arora et al. §5.4 at component / edge level — say "at neuron and expert level, against exhaustive and
Shapley references").

**Positioning sentences, one per neighbour (for related work).**
- *Jafari et al. 2025 (RelP).* "Jafari et al. introduce RelP to fix attribution patching where its linearisation is least reliable,
  including GPT-2's layer-0 MLP; their per-layer evidence is for GELU models in which the half rule is inactive. In gated models, where
  the half rule applies, we find the opposite at the early changed-token site." (After X2: add whether GPT-2 reproduces their figure.)
- *Arora et al. 2026.* "Arora et al. validate RelP neuron circuits with mean-ablation faithfulness at about 10^2 neurons, which we
  reproduce; this test depends little on the early site, so it cannot reveal the miss. Their IG baseline, as released, does not
  interpolate, and their replacement model lacks a causal mask under the locked library versions; with both fixed, IG over the
  activations beats RelP on their own faithfulness test (our check on Qwen3-4B)."
- *Li & Subramani 2026.* "Li and Subramani report weak agreement between RelP and EAP-IG (Spearman 0.36), RelP circuits placed later in
  depth, and lower agreement of RelP with activation patching (0.66-0.75 vs 0.92-0.97, component level); we localise this disagreement
  to the early changed-token site and trace it to the gate rule."
- *Nanda 2023; Marks et al. 2025.* "That attribution patching fails at the layer-0 MLP was noted by Nanda (2023) and quantified for SAE
  features by Marks et al. (2025), who repaired it with integrated gradients; RelP was proposed in part as a single-pass fix. We show the
  fix does not carry over to gated MLPs."
- *Zhang & Wang 2026.* "Zhang and Wang show that attribution patching's first-order error is dominated by the network's downstream
  response, and the violations of their error bound concentrate at layer 0 in GPT-2; the early-site miss of RelP is a case of this, with the threshold read by later layers
  as the downstream nonlinearity, and it survives RelP's frozen-norm and frozen-nonlinearity rules."
- *Yao et al. 2026.* "Yao et al. find the subject's layer-0 MLP decisive for agreement in Pythia and scope it out of their RelP-derived
  circuit, noting that their stop-gradient scores under-weight neurons acting through later MLPs; we measure that site directly and find
  that RelP's full node scores also miss it."
- *Xu et al. 2026; Nguyen 2026.* "In MoE models part of the early-site effect travels through later routing changes, which no
  frozen-router or derivative method sees (Xu et al.; Nguyen); we size this channel per task at the sites where RelP fails, and show that
  the miss persists in dense models, where no routing exists."
- *Vaidyanathan et al. 2026.* "Single-unit patching hides interaction effects (Vaidyanathan et al.); all-subset Shapley references at
  the early site show such coalitions and explain why single patches and single-point attributions disagree there."
- *Arora, Acharya et al. 2026 (Matryoshka); Hanna et al. 2024.* "IG over the inputs is a stronger component-level baseline than RelP on
  MIB (Matryoshka) and is MIB's best edge method (EAP-IG); we extend the comparison to expert and neuron level on MoE and dense models
  and explain the gap."
- *Shrikumar et al. 2017; Sundararajan et al. 2017.* "That a one-point gradient misses a change passing through a flat or thresholded
  region is the founding argument of DeepLIFT and IG; RelP, the gradient of a linearised replacement model, inherits it, and our
  counterfactual gate split is the DeepLIFT secant applied to the gate product."
- *Blank, Bhatia, Nanda 2026 (R-lens).* "LRP rules improve over raw gradients for early-layer readouts (R-lens); we find the same
  ordering at the early changed-token site, but RelP still recovers only 2-8 % of the exact patching effect there, so the improvement
  over the gradient is not enough for counterfactual attribution."
- *Shabalin & Piotrowski 2026.* "RelP attribution graphs have been built for an MoE (Gemma 4) without stating the router treatment and
  with a flagged possible formulation problem; we give the first validation of RelP on MoE against exhaustive patching."

**Priority / dates to keep straight.** Li & Subramani's disagreement result is public since arXiv v1 (2026-05-08), the depth result since
v3 (2026-10-07), the activation-patching comparison since their OpenReview responses (2026-11-12/13; not yet on arXiv). Our own
early-site findings date from Phase 7-9 internal reports (2026-11-07 to 2026-11-20) and are unpublished, so they establish no public
priority.

## 4. BibTeX for new works

Works already in `docs/lit/references.bib` are cited with their existing keys: `jafari2025relp`, `arora2026language`, `arora2026adag`,
`arora2026matryoshka`, `li2026much`, `zhang2026attribution`, `zhang2026correcting`, `yao2026emergence`, `xu2026understanding`,
`nguyen2026attribution`, `vaidyanathan2026curse` (arXiv 2606.27510; NeurIPS 2026 spotlight per OpenReview DA12jH1hET),
`wu2026demystifying` (arXiv 2606.16920; the anonymous ICLR 2027 submission mNXDvx5J91 "Demystifying Variance in Circuit Discovery of Large
Language Models" appears to be the same work — same title stem and CEAP method; not verified), `marks2025sparse`, `nanda2023attribution`,
`kramar2024atp`, `hanna2024faith`, `edin2025gim`, `hesse2021fast`, `bilodeau2024impossibility`, `sundararajan2017axiomatic`,
`shrikumar2017learning`, `transluce2026circuits` (code). New entries (not merged into references.bib, per the task brief):

```bibtex
@misc{li2026much_openreview,
  title  = {How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits ({ICLR} 2027 submission 14675, rebuttal revision with Appendix F and author responses)},
  author = {Li, Michael and Subramani, Nishant},
  year   = {2026},
  howpublished = {OpenReview, \url{https://openreview.net/forum?id=8NsJkTwWtd}},
  note   = {Author responses of 2026-11-12/13 report component-level activation patching vs EAP-IG (Spearman 0.92--0.97) and RelP (0.66--0.75)}
}
@misc{arora2026icmlreviews,
  title  = {Official reviews and decision for ``Language Model Circuits Are Sparse in the Neuron Basis'' ({ICML} 2026 Submission 31516)},
  author = {{ICML 2026 Program Committee}},
  year   = {2026},
  howpublished = {OpenReview, \url{https://openreview.net/forum?id=OrviwFWcN4}},
  note   = {Four reviews (pgYG, Fz2t, VC5S, VyrV) and decision, Accept (spotlight), 2026-04-30}
}
@misc{jafari2025relpcode,
  title  = {{FarnoushRJ/RelP}: Official implementation of ``{RelP}: Faithful and Efficient Circuit Discovery in Language Models via Relevance Patching''},
  author = {Jafari, Farnoush Rezaei},
  year   = {2025},
  howpublished = {\url{https://github.com/FarnoushRJ/RelP}},
  note   = {Last push 2025-11-03; issue \#2 (2025-11-08) on activation-rule selection at construction time}
}
@misc{arora2025neuroncircuitsblog,
  title  = {Language Model Circuits Are Sparse in the Neuron Basis},
  author = {Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  year   = {2025},
  howpublished = {Transluce blog, \url{https://transluce.org/neuron-circuits}},
  note   = {Published 2025-11-20}
}
@misc{hayashi2026conserving,
  title  = {Conserving Relevance in Explaining Transformers with Layer-Wise Relevance Propagation},
  author = {Hayashi, Ukyo and Tsuruoka, Yoshimasa},
  year   = {2026}, eprint = {2612.05029}, archivePrefix = {arXiv}
}
@misc{jafari2026singlecell,
  title  = {Attribution-based diagnostics for single-cell foundation models},
  author = {Jafari, Farnoush Rezaei and Lazard, Tristan and Bouzid, Kenza and Bannur, Shruthi and Wander, Jeremiah and Conard, Ashley Mae and Hyland, Stephanie and Crawford, Lorin and Coelho de Castro, Daniel},
  year   = {2026}, eprint = {2611.02335}, archivePrefix = {arXiv}
}
@misc{zhong2026pando,
  title  = {Pando: Do Interpretability Methods Work When Models Won't Explain Themselves?},
  author = {Zhong, Ziqian and Muhamed, Aashiq and Diab, Mona T. and Smith, Virginia and Raghunathan, Aditi},
  year   = {2026}, eprint = {2604.11061}, archivePrefix = {arXiv}, note = {COLM 2026}
}
@misc{anon2026placementbench,
  title  = {Benchmarking Interpretability Localizers For Adaptation Placement},
  author = {Anonymous},
  year   = {2026},
  howpublished = {{ICLR} 2027 submission under review, OpenReview \url{https://openreview.net/forum?id=yA2h0UDEIi}}
}
@misc{anon2026embeddingheads,
  title  = {From Embeddings to Attention Heads: Input-Agnostic Tracing of Embedding-{MLP}-Attention Circuits in {LLMs}},
  author = {Anonymous},
  year   = {2026},
  howpublished = {{ICLR} 2027 submission under review, OpenReview \url{https://openreview.net/forum?id=4aYh43qOZi}}
}
@misc{anon2026attributionpruning,
  title  = {Attribution-guided Pruning for Circuit Discovery and Targeted Correction in Language Models},
  author = {Anonymous},
  year   = {2026},
  howpublished = {{ICLR} 2027 submission under review, OpenReview \url{https://openreview.net/forum?id=dw60kMjybk}}
}
@misc{anon2026pathspace,
  title  = {Path-Space: Estimating Transformer Component Effects and Their Interactions from Shared Backward Passes},
  author = {Anonymous},
  year   = {2026},
  howpublished = {{ICLR} 2027 submission under review, OpenReview \url{https://openreview.net/forum?id=yerFqgICph}}
}
@misc{anon2026fsr,
  title  = {{FSR}: Assessing Reliability in Language Model Interpretability},
  author = {Anonymous},
  year   = {2026},
  howpublished = {{ICLR} 2027 submission under review, OpenReview \url{https://openreview.net/forum?id=EO0IkHTMBA}}
}
@misc{anon2026speedcosts,
  title  = {When Speed Costs Accuracy: Causal Faithfulness of Component Attribution for Gender-Bias Localization},
  author = {Anonymous},
  year   = {2026},
  howpublished = {{ICLR} 2027 submission under review, OpenReview \url{https://openreview.net/forum?id=0vhqnnFQ7z}}
}
@misc{anon2026reslrp,
  title  = {Attribution Instability in Vision Transformers: The Role of Residual Cancellation},
  author = {Anonymous},
  year   = {2026},
  howpublished = {{ICLR} 2027 submission under review, OpenReview \url{https://openreview.net/forum?id=lF7KVSgNjT}}
}
@misc{blank2026rlens,
  title  = {R-lens: Making {J}-lens More Faithful on Early Layers},
  author = {Blank, Camila and Bhatia, Agam and Nanda, Neel},
  year   = {2026},
  howpublished = {LessWrong / AI Alignment Forum, \url{https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers}},
  note   = {Posted 2026-08-05}
}
@misc{birardi2026sparsity,
  title  = {Do we need sparsity afterall?},
  author = {Birardi, Giuseppe},
  year   = {2026},
  howpublished = {LessWrong, \url{https://www.lesswrong.com/posts/Hk8tCLZKdAPHdoSdb/do-we-need-sparsity-afterall}},
  note   = {Posted 2026-01-06}
}
@misc{pith2026arora,
  title  = {Machine review of ``Language Model Circuits Are Sparse in the Neuron Basis'' (arXiv:2601.22594)},
  author = {{Pith}},
  year   = {2026},
  howpublished = {\url{https://pith.science/paper/2601.22594}},
  note   = {AI-generated (deepseek-v4-flash), not checked by a person; not a peer review}
}
```
