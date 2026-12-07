# Paper exemplars: theory + evaluation papers on attribution, ablation, patching and circuit tests

Purpose: structure and writing models for the ICML 2027 paper (8 pages + appendix; abstract 2027-01-14, paper 2027-01-22).
This file is about how papers are BUILT (page budget, where the theory sits, Figure 1, how theory meets experiments, how
contributions are stated). Findings of these papers are covered in `circuit_evaluation.md`, `ig_methods.md`, `relp_rules.md`;
they are repeated here only where needed for positioning. Written 2026-12-07 by a research sub-agent.

Status marks: **[full text read]** = main text read end to end (appendix skimmed via headings); **[main text read]** = all
main-text sections read, appendix by headings only; **[sections read]** = intro + the named sections; **[abstract only]**.
Page numbers come from `pdftotext` on the arXiv (or proceedings) PDF; "p3-6" = the section starts on page 3 and ends on page 6.

Access notes (for whoever continues this):
- arXiv HTML / PDF and proceedings.neurips.cc were read with curl in this session (WebFetch's resolver could not reach them).
- **OpenReview reviews could not be read**: the forum endpoint (`api2.openreview.net/notes?forum=...`) and the PDF endpoint answer
  with a bot challenge. I did not try to get around it. Venue and presentation type (poster / spotlight) come from the OpenReview
  search endpoint, which did answer, and from conference pages. Forum IDs for manual reading are listed in each entry.
- The ICLR 2024 camera-ready of Makelov et al. was not readable (OpenReview PDF behind the same challenge). Its entry describes the
  arXiv v2 long version.

---------------------------------------------------------------------------------------------------------------------------------

## 0. Short answer

Five most useful exemplars:
1. **Vaidyanathan, Arbour, Mueller, Niekum, Jensen 2026, "The Curse of Multiple Mediators" (NeurIPS 2026)**. Same shape as our core
   argument, and our closest competitor: two definitions, two propositions and one theorem in the main text, each followed by one
   figure or worked number that checks it, then a case study on a ground truth with a subsection defending why it counts as ground
   truth. Borrow: the intro's findings list (a)-(e), each mapped to a proposition; the "prediction then check" figure (Prop. 3.2 ->
   Fig. 2); the negative control (Tracr: no interaction, as predicted); the ground-truth defence subsection (5.4).
2. **Chen, Zhu, Yang, Wang 2025, "Rethinking circuit completeness: AND, OR, ADDER gates" (NeurIPS 2025 poster)**. One definition, one
   corollary, a toy schematic and a ✓/○/× capability table that classifies whole method families before any experiment. Borrow: the
   capability matrix (Table 1) and the "headline + pointer to appendix" subsections that fit breadth into 9 pages.
3. **Li & Janson 2024, "Optimal ablation for interpretability" (NeurIPS 2024 spotlight)**. Only three formal statements, but each comes
   out of an italic motivating question split into four elements; one 5-line proposition with its proof in the main text; then three
   "Application:" sections. Borrow: the question-to-definition derivation and the tight 3-page theory section.
4. **Han, Srinivas, Lakkaraju 2022, "Which explanation should I choose?" (NeurIPS 2022; older than the 2023-2026 window but the model
   for a "one lens explains why methods disagree" paper)**. Borrow: a correspondence table that maps each method to one parameter of
   the lens (Table 1), and one experiment per theoretical claim.
5. **Makelov, Lange, Nanda 2024, "Is this the subspace you are looking for?" (ICLR 2024 poster)** together with **Hanna, Pezzelle,
   Belinkov 2024 (COLM 2024)**. Borrow: Figure 1 as a 2-D geometric picture of the mechanism (Makelov), or a 1-D "flat derivative"
   sketch (Hanna). Both make a mathematical point readable in 10 seconds.

Recommendation in one paragraph: lead with the empirical puzzle (input-IG beats single patches, attribution patching and RelP as a unit
selector across 10 models x 16 tasks), then give a compact game lens in about 1.5 pages:
- Definition 1, the site game v(S), with the three tests read as values of the same game seen from different corners.
- Proposition 1, the Owen diagonal identity and what each method samples. Label it classical, with a corollary for threshold and
  unanimity games.
- Observation 2, the tests in Möbius / AND-OR form, explicitly a restatement of Chen et al.'s Corollary 1 plus the freezing term.
- Remark 3, the half rule against the exact counterfactual product split.

Make Figure 1 a two-panel figure: a 2-unit threshold game on [0,1]^2 showing axis, endpoint and diagonal paths, next to one real
all-subset MoE early site. State 4-5 predictions before the experiments, including a negative control (additive site: all methods
agree) and a falsifiable boundary case (units that switch on at different interpolation points make input-IG depart from Shapley;
this matches Qwen3's AND game). Claim novelty for the consequences and the tractable ground truth, not for the identity. Details in
section 4.

---------------------------------------------------------------------------------------------------------------------------------

## 1. Exemplar dissections

### 1.1 Vaidyanathan, Arbour, Mueller, Niekum, Jensen (2026). The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching. NeurIPS 2026.
- Link: arXiv 2606.27510 (v2, 2026-11-25; arXiv comment "NeurIPS 2026"; NeurIPS 2026 poster page `neurips.cc/virtual/2026/poster/154497`).
  Code `github.com/sankaranv/mech-interp-mediation-analysis`. **[full text read]** (main text; proofs App. A by headings).
- Why relevant: it is the nearest published theory+evaluation paper to our coalition argument, and the most likely "this is known"
  citation. Its Theorem 4.1 is the Möbius / Harsanyi decomposition of a multi-unit patch. Its discussion concludes that controlling
  interactions exactly "will require full combinatorial or recursive search over mediators, rendering exact methods intractable". Its
  experiments use "exact activation patching rather than fast approximations such as attribution patching or integrated gradients".
  So the paper leaves open (i) a setting where the full game is tractable (our MoE early sites) and (ii) which cheap method recovers
  the interaction-aware allocation (our IG / Shapley result).
- Thesis: the activation-patching estimand (NIE) contains an interaction term INT, so NIE = PIE + INT, and INT is not a nuisance to
  remove but a diagnostic. Title framing: a named curse plus a precise subtitle. The abstract moves from "we re-derive", through "a
  natural response ... has predictable failure modes" and "we demonstrate ... we prove", to the reframing "INT is not a nuisance ...
  but rather a diagnostic".
- Structure (10 pages main, NeurIPS):

  | section | pages | content |
  |---|---|---|
  | 1 Introduction | p1-3 | standard practice -> known failure modes with citations -> "principled reason to suspect" (recanting witness; residual stream bypass) -> "we prove" -> findings (a)-(e), each tied to a proposition or section -> one reframing paragraph |
  | 2 Background | p3 | Def. 2.1 (NIE), Def. 2.2 (noising / denoising estimators) |
  | 3 Interaction effects | p3-6 | Prop. 3.1 (single mediator: denoising = PIE, noising = PIE + INT, TE = PIE + PDE + INT); paragraph "INT and ranking divergence" + Fig. 1; Prop. 3.2 (INT = δ_M^T H̄ δ_B, bound, zero conditions) + Fig. 2; Tracr paragraph |
  | 4 Multi-component interactions | p6-7 | Thm. 4.1 (multi-unit noising effect = Σ NIE + Σ_{|T|≥2} xINT(T)); "Faithfulness and knockouts" worked example with CIs |
  | 5 Case study, GPT-2 IOI | p7-10 | 5.1 INT patterns by head group (Fig. 3); 5.2 diagnosing rankings (Fig. 4); 5.3 pairwise interactions; **5.4 "The IOI circuit as ground truth"** |
  | 6 Discussion and future work | p10 | interactions as an analysis tool; heuristics to shrink the search |

- Theory budget: 2 definitions, 2 propositions, 1 theorem in the main text (about 3.5 of 10 pages); all proofs in App. A (pp. 15-19).
  Every formal statement is followed within half a page by a figure or a number that checks it.
- Figures / tables: 4 figures, 0 main-text tables. **Figure 1 = headline empirical result**: Spearman correlation between NIE and PIE
  rankings across tasks and model families, down to ρ = 0.15. It is not a schematic. Fig. 2 checks Prop. 3.2 (|INT| grows about
  linearly as the patched activation is interpolated). Figs. 3-4 are case-study scatter and rank plots with the misranked heads outlined.
- No toy example. The "toy" role is played by the Tracr programs (INT < 1e-5 in 99 of 129 programs) and by the semantic closeness of
  the corruptions (SVA ρ = 0.996), i.e. by settings where the theory predicts no interaction.
- Theory to experiments: **prediction then test**. Prop. 3.2 predicts that INT scales with the distance between activations and
  vanishes for additive downstream maps. That is tested by the interpolation plot, by the corruption-similarity ordering of Fig. 1,
  by Tracr, and as an after-the-fact explanation of Vig et al.'s "NIE ≈ PIE". Thm. 4.1 is applied to a concrete puzzle: ablating all
  144 heads costs less than ablating the 26-head circuit, with cross-interaction −2.52 ± 0.08.
- Contributions: phrased as "Our key findings include the following: (a) ... (e)", each with a pointer to a figure, proposition or
  section. There is no separate contributions list.
- Reception: NeurIPS 2026 per the arXiv comment and the poster page; presentation type beyond "poster" and reviews not accessible.
- Writing devices to copy:
  - the reframing sentence "INT is not a nuisance ... but a diagnostic";
  - a real-world analogy for interaction (the H. pylori epidemiology example) in a footnote-like paragraph;
  - an explicit statement of what the paper does NOT use (no fast approximations);
  - a ground-truth defence subsection built from three run-in paragraphs.

### 1.2 Chen, Zhu, Yang, Wang (2025). Rethinking Circuit Completeness in Language Models: AND, OR, and ADDER Gates. NeurIPS 2025 (poster).
- Link: arXiv 2505.10039 v2 (comment "accepted by NeurIPS 2025 (poster)"); OpenReview forum `1WkolvkTVi` (venue string "NeurIPS 2025
  poster"). **[full text read]** (main text; App. B-D by headings and captions).
- Why relevant: it states the AND / OR account of faithfulness vs completeness that we want to use for point (iii), in a format that
  got accepted with very little formal machinery.
- Thesis: incompleteness comes from OR gates that noising-based discovery only partly finds. Splitting circuits into AND / OR / ADDER
  gates gives the minimal requirements for faithfulness and for completeness, and combining noising with denoising recovers all gates.
- Structure (9 pages main):

  | section | pages | content |
  |---|---|---|
  | 1 Introduction | p1-2 | motivation; a 2-path OR example in prose; 3 numbered contributions (long, each 4-6 lines) |
  | 2 Preliminaries | p2-4 | 2.1 discovery: noising (Ns) and denoising (Dn) objectives, eqs. 1-2; three method families; 2.2 evaluation: faithfulness, completeness, sparsity |
  | 3 Circuit logic | p4-6 | Def. 1 (AND / OR / ADDER as receiver-node logic); **Fig. 1 empirical check of the gate definitions** (ΔKL when removing 1 vs 2 edges); Fig. 2 toy schematic; Corollary 1; **Table 1 capability matrix**; Fig. 3 Venn diagram (granularity alignment) |
  | 4 Discovering logically sound circuits | p6-8 | Ns+Dn objective (eq. 3); validation on IOI / GT / SA: completeness curves (Fig. 4), Hamming stability (Table 3), faithfulness (Fig. 5) |
  | 5 Exploration on logical gates | p8-9 | three one-paragraph subsections, each "In Appendix X, we ..." + one sentence of result (Fig. 6 = 2-layer gate examples) |
  | 6 Conclusions | p9 | summary; limitations; societal impact |

- Theory budget: 1 definition + 1 corollary in the main text (about 2 of 9 pages). The proof of Corollary 1 is in App. C. The toy model
  is in App. D, but its schematic (Fig. 2) is in the main text, next to the corollary it illustrates.
- Figures / tables: 6 figures, 3 tables in the main text. **Figure 1 = empirical validation of the definition** (box plots), placed in
  section 3 before the corollary. The schematic is Figure 2.
- Theory to experiments: the corollary is stated, then used deductively to fill Table 1 (which method family recovers which gate;
  ✓ / ○ / ×), then tested (Ns+Dn improves completeness most for linear estimation, i.e. EAP, which Table 1 marks as recovering no OR
  edge). So a classification before the experiments, followed by tests. Section 5 is descriptive.
- Contributions: numbered, three, each mixing claim and evidence ("Moreover, we conduct experiments to provide empirical evidence
  supporting these theoretical conclusions").
- Reception: poster. Reviews not accessible (forum behind a challenge).
- Devices: Table 1 (method family x gate type x test, with ✓ / ○ / ×); the toy figure caption that states the toy game in symbols
  ("Suppose that A1 ∧ A2 = B1, A3 ∨ A4 = B2, and B1 + B2 = C"); section 5's appendix-pointer paragraphs.

### 1.3 Li & Janson (2024). Optimal ablation for interpretability. NeurIPS 2024 (spotlight).
- Link: arXiv 2409.09951; proceedings.neurips.cc (camera-ready, 50 pp., same section structure as arXiv); OpenReview `opt72TYzwZ`
  (venue string "NeurIPS 2024 spotlight"). **[full text read]** (main text).
- Why relevant: a short, accepted (spotlight) theory+evaluation paper about which reference value an ablation should use. Its theory
  is about as compact as ours can be, and its "Application:" sections carry the evaluation.
- Thesis: set an ablated component to the constant that minimises expected loss. Among all "total ablation" methods this gives the
  smallest loss gap, so the excess gap of zero / mean / resample ablation is "spoofing", not deletion.
- Structure (10 pages main; no "Conclusion" section, it ends with "6 Future work"):

  | section | pages | content |
  |---|---|---|
  | 1 Introduction | p1-2 | interpretability -> ablation practice varies (zero / mean / noise) -> "we present OA" -> section-by-section roadmap (no bullet list) |
  | 2 Optimal ablation | p2-5 | 2.1 Motivation: italic question "What is the best performance on subtask D the model M could have achieved without component A?" split into elements I-IV, which yield Def. 2.1 (total ablation); deletion vs spoofing; 2.2 prior work; 2.3 Def. 2.2 (OA) + **Prop. 2.3 with a 5-line proof in the main text**; 2.4 single-component comparison on IOI (Table 1) |
  | 3 Application: circuit discovery | p5-7 | method (new search algorithm UGS) + Pareto frontiers (Fig. 1) |
  | 4 Application: factual recall | p7-9 | causal tracing with OA (Fig. 2) |
  | 5 Application: latent prediction | p9-10 | OCA lens vs tuned lens (Figs. 3-4) |
  | 6 Future work | p10 | one paragraph |

- Theory budget: 2 definitions + 1 proposition in the main text (about 3 of 10 pages, including prior work). The proof sits in the main
  text because it is 5 lines (tower property). Commentary (OA as nonlinear mean ablation, constrained forms) goes to App. D.
- Figures / tables: 4 figures, 1 table. **Figure 1 = headline result of the first application** (Pareto frontier); there is no
  schematic anywhere.
- Theory to experiments: the proposition is a guarantee (OA ≤ any total ablation), and the experiments measure how large the gap is
  ("Δ_opt accounts for only 11.1% of Δ_zero ... highest rank correlation (0.907) with Δ_CF"). They then show downstream benefits. It
  is a "definition justified by an optimality property, then usefulness" design rather than prediction-then-test.
- Contributions: not listed. The roadmap paragraph names one result per section.
- Reception: spotlight. Reviews not accessible.
- Devices: the motivating question in italics with numbered elements, each turned into a formal requirement; naming the two effects
  (deletion vs spoofing) so the rest of the paper can refer to them; Limitations moved to App. A.

### 1.4 Han, Srinivas, Lakkaraju (2022). Which Explanation Should I Choose? A Function Approximation Perspective to Characterizing Post Hoc Explanations. NeurIPS 2022.
- Link: arXiv 2206.01254; NeurIPS 2022 poster page `neurips.cc/virtual/2022/poster/54101`; code `github.com/AI4LIFE-GROUP/lfa`.
  **[main text read]**. Outside the 2023-2026 window, kept because it is the cleanest model of "one lens explains why methods differ
  and how to choose".
- Why relevant: our paper also has to explain why methods disagree and tell readers which one to use. Han et al. do this for eight
  methods (LIME, C-LIME, KernelSHAP, Occlusion, Vanilla Gradients, Grad x Input, SmoothGrad, IG).
- Thesis: all eight methods perform local function approximation (LFA) and differ only in neighbourhood and loss. Hence there is no
  free lunch, and a method is preferable if it recovers the model when the model lies in the explanation class.
- Structure (10 pages main):

  | section | pages | content |
  |---|---|---|
  | 1 Introduction | p1-2 | conceptual problem ("What is an explanation?") + practical problem (disagreement problem) -> 4 numbered contributions |
  | 2 Related work | p2-3 | short |
  | 3 Explanation as LFA | p3-5 | Def. 1 (LFA); **Table 1 correspondence (method -> neighbourhood, loss, operator)**; 3.1 gradient methods (Prop., Thm.); 3.2 binary-noise methods (Thm.); 3.3 which methods are NOT LFA |
  | 4 When do explanations recover the model? | p5-7 | Thm. 3 no free lunch (proof sketch in main, full proof App. A.3); Def. 2 model recovery as "guiding principle"; Remarks 1-2 (continuous vs binary inputs); 4.3 designing new methods |
  | 5 Empirical evaluation | p7-10 | three experiments, one per theoretical claim (Figs. 1-3) |
  | 6 Conclusions and future work | p10 | |

- Theory budget: about 8 formal environments in the main text (definitions, propositions, theorems, remarks), about 4.5 of 10 pages.
  Proofs are in App. A, except one short one in the main text.
- Figures / tables: 3 figures, 1 table. **Figure 1 = empirical check of the unification** (heatmap of distances between explanations
  that the theory says coincide). There is no schematic: the theory is "visualised" by Table 1.
- Theory to experiments: explicitly confirmatory. Experiment 1 checks the unification, Experiment 2 the recovery remarks, Experiment 3
  the no-free-lunch theorem ("Results illustrate the no free lunch theorem").
- Contributions: four numbered items (unification, theorem, guiding principle, empirical validation).
- Reception: NeurIPS 2022 (poster page). Reviews not checked.
- Devices: the correspondence table; framing through a named practical problem (the "disagreement problem") that the theory resolves;
  a "guiding principle" phrased as a sanity check.

### 1.5 Shi, Beltran-Velez, Nazaret, Zheng, Garriga-Alonso, Jesson, Makar, Blei (2024). Hypothesis Testing the Circuit Hypothesis in LLMs. NeurIPS 2024 (poster).
- Link: arXiv 2410.13032; OpenReview `5ai2YFAXV7` ("NeurIPS 2024 poster"; an earlier version was an ICML 2024 MI Workshop oral, forum
  `ibSNv9cldu`); package `circuitry`. **[main text read]**.
- Why relevant: turns informal circuit criteria into formal, testable statements and uses synthetic circuits as positive controls. This
  is the template for presenting our three tests as formal statements.
- Thesis: formalise three idealised properties (mechanism preservation, mechanism localisation, minimality) as hypothesis tests. Synthetic
  circuits pass; discovered circuits pass to varying degrees.
- Structure (10 pages main):

  | section | pages | content |
  |---|---|---|
  | 1 Introduction (+1.1 related work) | p1-2 | circuit hypothesis -> three numbered ideal properties -> findings in prose -> 3 numbered contributions |
  | 2 MI and LLMs | p2-4 | computation graph; tasks (Example 1, Greater-Than); circuits (Fig. 1 schematic graph); faithfulness |
  | 3 Hypothesis testing on circuits | p4-7 | the five components of a test listed generically; 3.1 three idealised tests; 3.2 two flexible tests (sufficiency, partial necessity) with user-chosen q* |
  | 4 Empirical studies | p7-10 | six circuits (two synthetic Tracr, four discovered); Table 1 ✓ / × per circuit per test; Figs. 2-3; Table 2 |
  | 5 Discussion & limitations | p10 | |

- Theory budget: no theorems. A formal test design (null hypotheses as displayed equations) takes about 3 pages. Statistical details
  (equivalence, quantile, HSIC independence test) are in App. B.
- Figures / tables: 3 figures, 2 tables. **Figure 1 = schematic computational graph** of a two-layer, two-head model, used to define a
  circuit and its complement.
- Theory to experiments: definitional. The tests are the theory, and the synthetic circuits act as positive controls ("synthetic circuits
  ... align with the idealized properties").
- Contributions: three numbered (tests, procedures + software, empirical study).
- Reception: poster. Reviews not accessible.
- Devices: the ✓ / × results table with synthetic rows shaded as controls; "idealised vs flexible" versions of each test (strict
  version for the theory, graded version for practice).

### 1.6 Makelov, Lange, Nanda (2024). Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching. ICLR 2024 (poster).
- Link: arXiv 2311.17030 v2 (comment "NeurIPS 2023 Workshop on Attributing Model Behavior at Scale"; 58 pp., long version); OpenReview
  `Ebt7JgMHv1` ("ICLR 2024 poster"; camera-ready not readable here). **[sections read]** (abstract, intro, section 3 headings, Figure 1;
  structure from the arXiv long version, so page numbers are not ICLR's).
- Why relevant: a named failure mode of a standard interpretability method, explained by a simple mathematical picture, shown in a toy
  network and then in real tasks. Our "coalition blindness" of single-point methods has the same shape.
- Thesis: a subspace patch can make the output behave as if a feature changed by activating a dormant parallel pathway through a
  causally disconnected subspace. It is an "illusion", and the paper shows what extra evidence a faithful subspace needs.
- Structure (arXiv long version): 1 Intro; 2 Related work; **3 "A conceptual view of the illusion"** (3.1 preliminaries, 3.2 intuition,
  3.3 the illusion in a toy model, 3.4 detecting it in practice, 3.5 formalisation of causally disconnected and dormant subspaces);
  4 the illusion in IOI; 5 a faithful direction in IOI (the success case); 6 factual recall and its link to rank-1 editing; 7 reasons
  to expect the illusion to be common; 8 discussion, limitations, recommendations. Lemmas and proofs only in the appendix (A.2, D.4).
- Figures: **Figure 1 = 2-D geometric schematic of "the key mathematical phenomenon"**: projecting onto v and v⊥ and recombining gives
  a patched vector orthogonal to both originals. The caption walks through the components with circled numbers and points to a
  step-by-step appendix figure.
- Theory to experiments: intuition, then toy model, then detection criteria, then real cases, then a success case. The paper also
  includes the case where the method works, which guards against the reading that the method is useless.
- Reception: ICLR 2024 poster. Reviews not accessible.
- Devices: name the phenomenon (illusion; dormant vs disconnected); a 2-D figure of the mechanism; a "success case" section;
  recommendations at the end.

### 1.7 Zhang & Nanda (2024). Towards Best Practices of Activation Patching in Language Models: Metrics and Methods. ICLR 2024 (poster).
- Link: arXiv 2309.16042 v2 (comment "27 pages. ICLR 2024"); OpenReview `Hf17y6u9BC` ("ICLR 2024 poster"). **[sections read]** (intro in
  full; section structure, captions). The PDF is also in the repo root (gitignored).
- Why relevant: the accepted model for a storyline-C paper ("the methodological choice changes the conclusion"), with conceptual
  arguments instead of theorems. Our project already follows its recommendations (STR, logit difference).
- Thesis: corruption method, metric and sliding-window choices change localisation results. With "conceptual arguments for why certain
  metrics or methods may be preferred", the paper recommends STR and logit difference.
- Structure (9 pages): 1 Introduction (two bold run-in paragraphs: **"Findings"** and **"Recommendations for practice"**); 2 Background
  (2.1 activation patching, 2.2 problem settings); 3 Corruption methods (results + "evidence for OOD behaviour in Gaussian noise");
  4 Evaluation metrics; 5 Sliding-window patching; 6 Discussion and recommendations (one paragraph per degree of freedom, plus "Which
  tokens to corrupt?"); 7 Related work; 8 Conclusion. Pages: background p2-3, corruption p3-6, metrics p6-7, window p7-8,
  recommendations p8-9.
- Figures / tables: 5 figures, 1 table. **Figure 1 = workflow schematic of activation patching** (run the intervention on every
  component, plot the effects).
- Theory to experiments: explanation after the fact (OOD argument for Gaussian noise backed by attention evidence). No formal statements.
- Contributions: the "Findings" paragraph with forward references to subsections.
- Reception: poster. Reviews not accessible.
- Devices: one section per "degree of freedom"; a closing recommendations section that mirrors the findings one to one.

### 1.8 Miller, Chughtai, Saunders (2024). Transformer Circuit Faithfulness Metrics Are Not Robust. COLM 2024.
- Link: arXiv 2407.08734 (comment "CoLM 2024 Conference Paper. 11 page main body. 11 page appendix. 12 figures"); COLM submission
  `zSf8PJyQb2` (submitted title "Transformer Circuit Evaluation Metrics Are Not Robust"). **[sections read]**.
- Why relevant: a methodology paper whose taxonomy is its main device. It is cited in our lit files for its findings; here it matters
  for its tables.
- Thesis: faithfulness scores reflect the researcher's ablation choices as much as the circuit, so "the task a circuit is required to
  perform depends on the ablation used to test it".
- Structure (11 pages main): 1 Intro (two questions in italics: "What do circuit faithfulness metrics actually show? To what extent are
  they a useful test of the circuit and to what extent are they a reflection of the experimental methodology?"); 2 Related work;
  **3 Measuring faithfulness (about 4 pages)**: Table 1 "the six-tuple that defines ablation methodology" (granularity, component, value,
  token positions, direction, set); **Table 2 survey of the methodologies of seven prior works ("each methodology differs from all of
  the others in at least one aspect")**; Table 3 four directional patching methodologies; Figs. 1-2 schematics; 4 Sensitivity (IOI,
  Docstring, Sports); 5 Optimal circuits depend on prompts and ablation; 6 Conclusion (recommendations).
- Figures / tables: 5 figures, 3 tables; Figure 1 = schematic of factorised and "treeified" transformer views.
- Theory to experiments: taxonomy first, then sensitivity demonstrations. No formal statements.
- Reception: accepted at COLM 2024. Reviews not checked.
- Devices: **the survey table of prior works' choices**. For us: how MoE-attribution and circuit papers choose unit, direction,
  reference value, frozen vs recomputed rest, and test. Also the six-tuple as a compact definition of "an evaluation protocol".

### 1.9 Hanna, Pezzelle, Belinkov (2024). Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms. COLM 2024.
- Link: arXiv 2403.17806 (comment "COLM 2024"). **[sections read]** (intro, section 4.4, captions). The EAP-IG paper; findings in
  `ig_methods.md`.
- Why relevant: (a) **its Figure 1 already makes the "flat derivative at the endpoint" argument for IG**, which reviewers will hold
  against our Proposition 1, so we must say how coalition blindness differs (section 5 below); (b) its section 4.4 "Why does EAP-IG
  work?" shows how to write an after-the-fact explanation honestly. The answer there is not lower estimation error but better ranking
  of the few edges that matter (top-n overlap at n < 50).
- Structure (10 pages main): 1 Intro (overlap is the common criterion; faithfulness is what justifies circuits; 3 contributions);
  2 circuits framework (Fig. 2 SVA schematic); 3 EAP-IG (1 page); 4 evaluating faithfulness (tasks, methods, results, **4.4 Why does
  EAP-IG work?**); 5 overlap vs faithfulness; 6 discussion.
- Figures: 5 figures, 0 tables. **Figure 1 = left: 1-D loss curve with a flat derivative at z although moving z to z′ changes the loss;
  right: headline faithfulness**, i.e. a schematic and a result in one figure.
- Reception: COLM 2024. Reviews not checked.
- Devices: a Figure 1 that combines a schematic panel with a result panel; a "why does it work?" subsection that tests candidate
  explanations and rejects the obvious one.

### 1.10 Kang, Butler, Agarwal, Erginbas, Pedarsani, Yu, Ramchandran (2025). SPEX: Scaling Feature Interaction Explanations for LLMs. ICML 2025.
- Link: arXiv 2502.13870; PMLR 267:28878-28903; ICML 2025 poster page `icml.cc/virtual/2025/poster/44009`; follow-up ProxySPEX (NeurIPS
  2025, spotlight per a search summary [not verified]). **[sections read]** (intro, formulation, problem statement, captions).
- Why relevant: an ICML (two-column, 8-page) paper whose premise is that marginal attributions miss interactions in LLMs. It shows how
  to sell an interaction argument to an ML audience and how to introduce a set-function formalism in half a page.
- Thesis: LLM outputs are driven by a few sparse, low-degree interactions; a sparse Fourier transform with channel decoding finds them
  at n ≈ 1000 features.
- Structure (about 8.5 pages, two-column): 1 Intro (Fig. 1 three running examples; italic central question "Can we perform interaction
  attribution at scale ...?"; Fig. 2 positioning; Fig. 3 method schematic; an "Evaluation overview" bullet list); 2 Related work;
  3 Fourier formulation (run-in bold headers: Model input / Value function / Fourier transform / Sparsity, each explained on the running
  example); 4 Problem statement; 5 Algorithm; 6 Experiments (faithfulness and runtime, removal, recovery of human-labelled interactions);
  7 Case studies; 8 Conclusion.
- Theory budget: no theorem in the main text (one lemma in App. A). The formalism is about 1 page.
- Figures / tables: 8 figures, 0 tables. **Figure 1 = running examples where marginal methods fail** ("never fails": marginal methods give
  positive attribution to both "never" and "fails"; SPEX finds the interaction). **Figure 2 = positioning sketch**: marginal methods
  scale but miss interactions, interaction indices capture them but do not scale, SPEX does both. (KernelSHAP-IQ, ICML 2024, opens with
  the same "never" x "fails" example.)
- Theory to experiments: method paper. The interaction premise is motivated by citations and examples, then faithfulness of the surrogate
  is measured.
- Reception: ICML 2025. Reviews not checked.
- Devices: a running example used inside the definitions (x = "Her acting never fails to impress"; S = {3} gives "Her acting [MASK]
  fails to impress"); the two-axis positioning figure; the italic central question.

### 1.11 Baniecki, Biecek, Fumagalli (2026). The Metagame of Interpretability and Meta-Attributions. NeurIPS 2026.
- Link: arXiv 2605.06295 v2 (comment "NeurIPS 2026"). **[sections read]** (intro, section 2, Table 1, theorem list).
- Why relevant: a 2026 top-venue paper that brings cooperative-game theory to gradient and LRP attributions in transformers. It shows how
  to tabulate what each method assigns on an analytic toy function, and it proves a link between Shapley interactions and integrated
  Hessians, a neighbour of our Owen / IG link.
- Thesis: cast an attribution φ_i as a cooperative game over the other features. Its Shapley value gives directional
  meta-attributions φ_{j->i} that sum to φ_i, and Shapley interactions and integrated Hessians perform this decomposition implicitly.
- Structure (10 pages main): 1 Intro (Fig. 1 = toy transformer on integer addition, comparing integrated Hessians, AttnLRP and
  meta-attributions; 4 numbered contributions); 2 Theoretical background (2.1 interaction quantification, 2.2 limitations, with **Table 1
  "Analytical interactions φ_{j->i} for f(x) = x1 + I, I := x1·x2²"**, one row per method family); 3 The metagame (3 definitions,
  2 theorems, 1 corollary; proofs App. B); 4 Applications (LLM token interactions, vision-language encoders, diffusion transformers);
  5 Related work; 6 Conclusion. App. A = "Illustrative example".
- Theory to experiments: theory first (decomposition theorems), then "applications" that show usefulness. No prediction-then-test.
- Reception: NeurIPS 2026 per the arXiv comment; presentation type unknown.
- Devices: **the analytic toy table** (rows = methods, columns = the share each assigns to individual vs interaction terms, with a "sum"
  column for efficiency); a Figure 1 on a tiny transformer where the answer is known by construction.

### 1.12 Enouen & Liu (2025). InstaSHAP: Interpretable Additive Models Explain Shapley Values Instantly. ICLR 2025.
- Link: arXiv 2502.14177 (PDF header "Published as a conference paper at ICLR 2025"). **[sections read]** (intro, section 3).
- Why relevant: an "if and only if" theorem saying exactly when a popular attribution fails under interactions, used to unify
  "piecemeal" critiques. That framing is useful for us ("several known failures of single-point methods share one cause").
- Thesis: SHAP ≅ first-order functional ANOVA. "SHAP will succeed on any hypothesis for some hypothesis space H if and only if H is
  completely free of feature interactions" (Thm. 1); Faith-SHAP-k ≅ ANOVA-k (Thm. 2); neither separates synergy from redundancy.
- Structure (about 10 pages): 1 Intro ("many of these critiques have been made piecemeal without an overall sense of their underlying
  causes"); 2 Background (explaining by removing / interpreting by adding / functional ANOVA, with Fig. 2 "simple examples ... which
  demonstrate each of the two major types of feature interactions: synergistic interactions and redundant interactions"); 3 Representation
  power (an "impossibility theorem" that also characterises the positive cases); 4-5 method; 6-7 experiments; 8 conclusion.
- Theory budget: 4 theorems in the main text, proofs in App. C.
- Reception: ICLR 2025. Reviews not checked.
- Devices: a two-sided characterisation (when it fails AND when it works); a toy figure with one synergy (AND) and one redundancy (OR)
  example side by side.

### 1.13 Secondary exemplars (short)
- **Kramár, Lieberum, Shah, Nanda (2024). AtP*.** arXiv 2403.00745, Google DeepMind report; **no peer-reviewed venue found** (DeepMind
  page and DBLP list arXiv). **[sections read]**. Structure worth copying for the cost axis: **Figure 1 = cost to find the top causal
  nodes relative to an oracle** (headline). Fig. 3 = a schematic of the failure mode (a linear approximation of softmax at saturated
  endpoints), and section 3.2 "Diagnostics" bounds false negatives by sampling. The section "5.4 Recommendation" ends the discussion. It
  is a precedent for the "endpoint gradient sits on a flat region" argument, but within one unit's nonlinearity, not across units.
- **Fumagalli, Muschalik, Kolpaczki, Hüllermeier, Hammer (2024). KernelSHAP-IQ.** ICML 2024 (arXiv 2405.10852). **[sections read]**
  (structure, captions). A theory-heavy ICML paper (14 formal environments in the main text). Two parts worth copying: Fig. 3, which
  links the SII, k-SII and k-additive approximation in one schematic, and the use of **sums of unanimity models (SOUMs) with analytic
  Shapley interactions as ground truth**, a model for an analytic threshold game as our calibration check.
- **Mueller et al. (2025). MIB: A Mechanistic Interpretability Benchmark.** ICML 2025 (arXiv 2504.13151). **[sections read]** (structure,
  captions). The benchmark template for storyline S: Materials (tasks, counterfactuals, models, leaderboard) -> one track per section
  (metrics defined graphically in Fig. 2: CPR = area under the faithfulness curve, CMD) -> results -> related work. A result to keep in
  mind: benchmark papers lead with the protocol, not with an insight.
- **Vaidyanathan, Urbaniak et al. (2026). Slaying the Hydra: Interaction-Aware Circuit Discovery.** arXiv 2610.04017 v2 (2026-12-04;
  comment "v2: revised after review; adds comparisons with sampled Shapley values, learned masks and set-size schedules"). Venue not
  stated. **[sections read]** (headings, Shapley appendix). The comment is the only reviewer signal found in this survey: **reviewers
  asked for Shapley baselines**. They report "Sampled Shapley values do not improve net and cost far more" and "On Qwen3, signed EAP-IG
  matches the strongest methods on kill for four of five tasks". This is a direct competitor on interaction-aware ranking; it uses
  heads and witnesses, not MoE experts, and not the IG = Shapley link.
- **Chen, Lou, Huang, Zhang (2024). Defining and extracting generalizable interaction primitives from DNNs.** ICLR 2024 (arXiv 2401.16318).
  **[sections read]** (section 2.1). Positioning only: the Quanshi Zhang group defines **AND interactions as Harsanyi dividends and OR
  interactions as their counterpart with masked and unmasked states swapped**, with a sparsity theory (Ren et al.). Our "AND / OR"
  wording has this XAI precedent as well as the mech-interp one (Heimersheim & Nanda 2024; Chen et al. 2025). Same group: **Deng et al.,
  "Unifying fourteen post-hoc attribution methods with Taylor interactions", IEEE TPAMI 46(7), 2024** **[abstract only]**: methods differ
  "in the weights of allocating different effects", i.e. in how they split interaction effects. That is the same idea as our Proposition 1,
  for input attributions.
- **Covert, Lundberg, Lee (2021). Explaining by Removing.** JMLR (arXiv 2011.14878). **[abstract only]**. A three-axis taxonomy (how
  features are removed, what behaviour is explained, how influence is summarised) unifying 26 methods. A model for a compact methods
  table along "removal / reference state / summary".
- **Heimersheim & Nanda (2024). How to use and interpret activation patching.** arXiv 2404.15255, tutorial, no venue. **[abstract only]**
  here (findings in `circuit_evaluation.md`). The usual citation for "noising finds AND, denoising finds OR". Cite it next to Chen et al.
- **Okhrati & Lipani (2020). A multilinear sampling algorithm to estimate Shapley values.** ICPR 2020 (arXiv 2010.12082). **[abstract
  only]**. A precedent for estimating Shapley values by sampling Owen's multilinear extension along the diagonal. Cite it with Owen (1972)
  so nobody thinks we claim the identity.
- **Lundstrom & Razaviyayn (2023).** ICML 2023 per `ig_methods.md` (arXiv 2305.03100, "Distributing synergy functions"). **[sections
  read]** (structure). A pure theory paper: Möbius transforms as "a complete account of interactions", axioms, how IG and integrated
  Hessians distribute synergies; 15 formal environments, proofs in the appendix. It is the reference for "how IG splits pure
  interactions", and the paper we must cite when we say IG splits an AND term equally.

---------------------------------------------------------------------------------------------------------------------------------

## 2. Comparison across exemplars

| paper | venue | main pp. | theory share | formal statements in main | proofs | Figure 1 | toy | theory -> experiments | contributions style |
|---|---|---|---|---|---|---|---|---|---|
| Curse of Multiple Mediators | NeurIPS 2026 | 10 | ~35 % | 2 Def, 2 Prop, 1 Thm | App. | headline result across models | none (Tracr as negative control) | prediction -> check, per statement | findings (a)-(e) with pointers |
| Chen et al. AND/OR/ADDER | NeurIPS 2025 poster | 9 | ~22 % | 1 Def, 1 Cor | App. | empirical check of definition | schematic in main (Fig. 2), model in App. | deductive table -> tests | 3 numbered, long |
| Li & Janson OA | NeurIPS 2024 spotlight | 10 | ~30 % | 2 Def, 1 Prop | 5-line proof in main | result of first application | none | guarantee -> size of gap -> uses | roadmap paragraph |
| Han et al. LFA | NeurIPS 2022 | 10 | ~45 % | ~8 (Def, Prop, Thm, Remarks) | App. (1 short in main) | empirical check of unification | none | one experiment per claim | 4 numbered |
| Shi et al. hypothesis tests | NeurIPS 2024 poster | 10 | ~30 % (test design) | displayed nulls, no theorems | App. B (stats) | schematic graph | Tracr circuits as controls | definitional; controls | 3 numbered |
| Makelov et al. illusion | ICLR 2024 poster | (long arXiv) | section 3 conceptual | lemmas only in App. | App. | 2-D geometric mechanism | toy network in section 3 | intuition -> toy -> real -> success case | prose |
| Zhang & Nanda best practices | ICLR 2024 poster | 9 | 0 (conceptual arguments) | none | - | workflow schematic | none | explanation after the fact | "Findings" + "Recommendations" paragraphs |
| Miller et al. metrics not robust | COLM 2024 | 11 | ~35 % (taxonomy) | none | - | schematic | none | taxonomy -> sensitivity | prose |
| Hanna et al. EAP-IG | COLM 2024 | 10 | ~10 % | none | - | schematic + result | 1-D sketch | explanation tested in 4.4 | 3 numbered |
| SPEX | ICML 2025 | ~8.5 (2-col) | ~12 % (formalism) | none (lemma in App.) | App. | running examples of failure | running example throughout | method premise | evaluation-overview bullets |
| Metagame | NeurIPS 2026 | 10 | ~35 % | 3 Def, 2 Thm, 1 Cor | App. | tiny transformer, known answer | analytic table (Table 1) | theory -> applications | 4 numbered |
| InstaSHAP | ICLR 2025 | ~10 | ~20 % | 4 Thm | App. | correspondence schematic | synergy vs redundancy toy (Fig. 2) | iff theorem -> method -> experiments | prose |

Patterns:
- Accepted theory+evaluation papers in this area keep the theory to **1-5 formal statements in the main text** and put **all long proofs
  in the appendix**. When a proof is 3-5 lines (Li & Janson), it stays in the main text, which makes the claim look modest and checkable.
- The theory share ranges from about 20 % to 35 % of the main text (Han et al.'s 45 % is a theory-first paper). For an 8-page ICML paper
  that means **1.5-2.5 pages**.
- **Figure 1 is either the headline result (Curse, Li & Janson, AtP*) or a picture of the mechanism (Makelov, Hanna, Chen's Fig. 2, Shi,
  Zhang & Nanda).** The two strongest papers on "methods miss something" (Makelov, Hanna, SPEX) all open with the mechanism or the failing
  example.
- In the papers that read least "bolted-on" (Curse, Han, Chen), **each formal statement is immediately followed by its own empirical
  check**: a figure, a ✓/× table or a worked number. The theory is never a block separate from the evidence.

---------------------------------------------------------------------------------------------------------------------------------

## 3. Synthesis

### 3a. How successful papers fit a theoretical lens into an empirical paper without it feeling bolted on
1. **The lens answers a question the reader already has.** Li & Janson start from an italic question; Han et al. from the "disagreement
   problem"; Curse from known failure modes (backup heads invisible to patching, faithfulness instability, all-heads knockout weaker than
   circuit knockout). The theory arrives as the explanation of an observed puzzle, not as a preamble.
2. **Small statements, each tied to evidence.** Curse alternates statement and check (Prop. 3.1 -> Fig. 1, Prop. 3.2 -> Fig. 2, Thm. 4.1 ->
   the knockout puzzle with CIs). Chen puts Fig. 1 (empirical gate check) BEFORE Corollary 1. Han runs one experiment per claim.
3. **The lens classifies methods before the experiments.** Chen's Table 1 and Han's Table 1 turn the theory into a prediction for every
   method family. The experimental section then reads as filling in or confirming that table.
4. **Negative controls predicted by the theory.** Curse shows INT ≈ 0 exactly where Prop. 3.2 says it should be (Tracr, near-identical
   prompts); Shi's synthetic circuits pass the tests. Showing where the effect is absent is what makes the lens credible.
5. **A named phenomenon.** "Illusion" (Makelov), "spoofing" vs "deletion" (Li & Janson), "INT" and "the curse" (Vaidyanathan), "AND / OR /
   ADDER" (Chen). A name lets the experimental sections refer back to the theory in two words.
6. **Proofs and generality in the appendix, intuition in the main text.** Every exemplar does this. The main text carries the statement,
   one sentence of intuition and its consequence for practice.
7. **Honest scope.** Curse's "What INT is not" style and Makelov's success case pre-empt "so the method is useless?". Hanna's 4.4 rejects
   the obvious explanation ("lower error") before giving the right one.

### 3b. Which storylines these shapes support
- **(B) insight-first** is supported by the strongest recent accepts: Curse (NeurIPS 2026), Li & Janson (spotlight), Makelov (ICLR),
  Han (NeurIPS). All lead with one conceptual claim and use broad experiments as evidence. Our insight (single-point attribution samples
  the corner of a coalition game; MoE early sites make the whole game computable) has this shape, and it matches the "intractable
  combinatorial search" gap Curse leaves open.
- **(C) evaluation methodology** is supported by Zhang & Nanda, Miller, Shi and Chen, but the space is crowded and partly taken. Chen et al.
  already derive test-specific minimal sets from AND / OR; Miller et al. already show test sensitivity; Curse already decomposes
  faithfulness into interactions. As a headline, C risks "known". As one section ("why the three tests disagree") it is strong and cheap,
  because we can restate Chen's corollary in game form and add the freezing term with our keep_cf evidence.
- **(S) systematic evaluation** is supported by MIB and Hanna et al., but pure benchmark papers lead with protocol. Without an explanation,
  a 10-model x 16-task table invites "an evaluation paper with no insight", and an 8-page ICML paper cannot hold the full benchmark anyway.
- **Recommendation: B as the frame, S as the body of evidence, C as one section.** That is the Curse layout: theory sections that each end
  in a check, then a case study (for us: the early-site all-subset ground truth), with the broad benchmark as the second evidence block.
  Sarah's storyline (S) survives as the evidence and as the title's second half. For example, "...: evaluating attribution methods on
  mixture-of-experts LLMs".

### 3c. Concrete recommendation for presenting our theory

**Placement and budget (8 pages)**

| block | pages | content |
|---|---|---|
| 1 Introduction | 1.25 | the puzzle (IG over the inputs beats single patches, attribution patching and RelP as a selector in most of the 31 MoE cells; RelP paper's opposite claim) -> known failure modes of single-unit scores (backups, interaction terms, flat gradients; cite Curse, Chen, Hanna, AtP*) -> "a principled reason to suspect" (MoE routing makes the site a small discrete game; threshold readouts) -> findings (a)-(e) with pointers -> 3-4 numbered contributions; Figure 1 here |
| 2 Setup | 0.75 | units, the three tests, the methods; Definition 1 (site game); **methods table** (see devices) |
| 3 Why single-point methods miss coalitions | 1.0 | Proposition 1 + Corollary; Observation 2 (tests); Remark 3 (half rule vs counterfactual split); predictions P1-P5 as a short list |
| 4 Early sites as a tractable ground truth | 1.25 | all-subset patching (additive / threshold / AND / none); agreement with Shapley per method; a subsection defending the ground truth (Curse 5.4 style) |
| 5 Selectors across 10 models x 16 tasks | 1.5 | rescue / faithfulness / completeness / H; dense controls; cost axis |
| 6 What the router adds; a cheap repair | 0.75 | routing channel (Qwen3) vs linearisation; RelP-cf; 2-step IG |
| 7 Related work | 0.5 | |
| 8 Discussion, limitations | 0.5 | including "when single patches are enough" (additive sites) |

**What to state formally (draft wording; check every equation before use):**
- *Definition 1 (site game).* For a prompt pair (x, x′) and the set N of units at a site, write v(S) for the change in the logit
  difference when the units in S take their x-values in the run on x′, everything else recomputed (rescue game; v(∅) = 0, v(N) = joint
  site effect).
  - single-patch rescue = v({i}) (marginal at the empty corner);
  - single-patch disruption = v(N) − v(N \ {i}) (marginal at the full corner);
  - rescue of a set = v(S); completeness of S = v(N) − v(N \ S);
  - faithfulness of S = v evaluated with the rest frozen at a mean reference (a different game, whose reference corner moves).
  One sentence: "the three tests evaluate one set from three corners of the same cube."
- *Proposition 1 (diagonal = Shapley; Owen 1972; cf. Okhrati & Lipani 2020, Sundararajan & Najmi 2020, Lundstrom & Razaviyayn 2023).*
  With ṽ the multilinear extension of v on [0,1]^N, φ_i^Shapley = ∫₀¹ ∂_i ṽ(t·1) dt. The other methods sample other points:
  - the single-patch rescue is the integral of ∂_i ṽ along the axis from the empty corner (∫₀¹ ∂_i ṽ(t·e_i) dt = v({i}));
  - the endpoint gradient (attribution patching on the corrupted run) is ∂_i ṽ(0);
  - a path method with path γ gives ∫ ∂_i ṽ(γ(t)) γ_i′(t) dt, which equals φ^Shapley when γ is the diagonal.
  *Corollary (threshold / unanimity games).* If v(S) = 1[|S| ≥ k] with 2 ≤ k ≤ n, or v is the unanimity game v(S) = 1[S = N] (multilinear
  extension ṽ(s) = Π_j s_j), then single-patch rescue and the endpoint gradient are 0 for every member, while φ_i = 1/n by symmetry and
  efficiency (unanimity: ∫₀¹ t^{n−1} dt = 1/n). Single-point selectors then
  rank coalition members no better than non-members.
  Keep the proof in the main text if it fits in 4 lines (the Li & Janson move); otherwise put it in the appendix.
- *Remark (when input-IG is not Shapley).* Input interpolation moves the site's units along a network-determined path, not exactly the
  diagonal. If units switch on at different interpolation points, IG returns a path value that favours early switchers. **Prediction:
  agreement between input-IG and Shapley falls as the spread of switching points grows.** This would explain why 8x22B agrees well
  (0.93) while Qwen3's AND game does not (EAP-IG 0.56, Banzhaf 0.97; `results/sections/relp_moe_p10.md` section 3). It is a falsifiable
  boundary condition and turns a weakness into a check (Curse's Prop. 3.2 -> Fig. 2 move). Needs a CPU analysis of the switching
  points along the input path; not yet done as far as I know.
- *Observation 2 (tests in game form; restating Chen et al. 2025, Corollary 1).* In the Möbius (Harsanyi) form of v, an AND term counts
  toward rescue / keep only when all its members are in S, and toward removal as soon as one member is. An OR term behaves the other way
  round. Additive sites make all tests agree. Freezing the rest (keep) adds a reference-shift term that recomputing (rescue) does not
  have. This is our addition, supported by keep_cf losing to rescue in 72 / 77 cells. Present it as an "Observation", with the citation
  in its header, so nobody reads it as claimed novelty.
- *Remark 3 (half rule vs counterfactual product split).* The half rule splits a gated product g·u relative to zero. For a counterfactual
  difference, the exact two-player split of a product is Δ(gu) = ḡ·Δu + ū·Δg with ḡ, ū the midpoints, which is also the Shapley (and
  IG) split of a bilinear term. If RelP-cf is this split (please check against `relp_moe_p10_methods.md`), the repair falls out of the
  same lens: "exact for the bilinear gate, partial because the rest of the network is not bilinear". That ties point (iv) to point (ii)
  and avoids a fourth separate story.

**Toy figure (Figure 1, two panels; Makelov + Hanna + Metagame style)**
- (a) A heatmap of a 2-unit smooth threshold game, f(s1, s2) = σ(κ(s1 + s2 − 1.5)) on [0,1]², with three paths drawn: the two axis paths
  from the corrupted corner (single patches: almost flat), the endpoint-gradient arrows at (0,0) (almost zero), and the diagonal (Shapley
  / input-IG: crosses the steep band). An inset bar chart shows what each method assigns to unit 1 (single patch, AtP, RelP-like
  zero-baseline rule, IG-diagonal, Shapley, Banzhaf) against the joint effect.
- (b) The same bar chart for one real early site from the all-subset runs: Mixtral-8x22B threshold game or Qwen3-30B-A3B near-pure AND.
  Show singles summing to 2-19 % of the joint effect, Shapley, input-IG, RelP.
- A small analytic table in the main text or the appendix (Metagame Table 1 / KernelSHAP-IQ SOUM style): rows = methods, columns =
  additive game / 2-of-2 AND / 2-of-3 threshold / OR, entries = assigned share. This makes the method classification checkable by hand.

**Predictions to state before the experiments (short list in section 3, checked in sections 4-5)**
- P1: at threshold / AND sites, single-patch rescues sum to a small share of the joint effect (observed 0.02-0.19).
- P2: agreement with Shapley orders the methods by how jointly they move units: input-IG > conductance > single patches > RelP (observed
  0.93 / 0.82 / 0.38 / 0.19-0.35 in 8x22B).
- P3 (negative control): at additive sites, all methods agree: Mixtral-8x7B L0E002 carries 0.95-0.99 of the joint effect alone;
  OLMoE has no early site (RelP = exact = IG in Phase 9).
- P4 (boundary): input-IG departs from Shapley where switching points spread (Qwen3 AND game), see the Remark.
- P5 (tests): rescue / keep favour complete AND coalitions, completeness favours OR coalitions; small-K keep collapses through freezing,
  not through routing switches.

**Phrasing so reviewers do not dismiss it as "known"**
- Say what is classical in the first sentence of section 3: "The identity below is classical (Owen, 1972). Interaction terms in activation
  patching were recently formalised (Vaidyanathan et al., 2026), and AND / OR structure explains why noising and denoising disagree
  (Heimersheim & Nanda, 2024; Chen et al., 2025). What has been missing is a setting where the full game can be computed, and an account
  of which point of the game each attribution method samples."
- Then claim three things that are ours:
  1. MoE early sites are small discrete games (a few routed experts per layer at the changed token), so the all-subset game is tractable
     and gives a ground truth. This answers Curse's "intractable combinatorial search" directly; quote it.
  2. The selector consequence: single patches, endpoint gradients and zero-baseline rules sample the empty corner and miss coalition
     members, while input interpolation samples the diagonal. The prediction is quantitative and checked across 10 models.
  3. The boundary condition (switching spread) and the negative controls.
- Separate "coalition blindness" from gradient saturation (Hanna Fig. 1; AtP* Fig. 3). Saturation is a flat region in ONE unit's response
  and is cured by interpolating that unit. Coalition blindness is a property of SEVERAL units together: the exact single patch, with no
  gradient involved, is also blind. A per-unit path with the other units held fixed converges to the single patch, by the fundamental
  theorem of calculus in one coordinate; only paths that move the units together recover the coalition. Check which units each IG variant
  moves jointly before writing this: Marks et al.'s activation IG may interpolate a whole submodule at once, which would explain why it
  matched input-IG in quality.
- Give the phenomenon a name (e.g. "coalition blindness" or "corner bias") and use it in section titles, as Makelov's "illusion" and
  Curse's "INT" are used.
- Do not over-claim generality: state that additive sites exist and that there single patches are fine. Including that case helps
  credibility, as Makelov's success case does.

### 3d. Borrowable devices (with source)
1. **Findings list (a)-(e) in the introduction, each pointing to a proposition, figure or section.** (Curse of Multiple Mediators, section 1.)
2. **Statement -> immediate check rhythm**: every formal statement is followed by a figure or a worked number. (Curse, Props. 3.1-3.2 and
   Thm. 4.1; Han et al., one experiment per claim.)
3. **Capability matrix with ✓ / ○ / ×**: method family x site type (additive / threshold-AND / OR / routing channel) x test, filled
   deductively from the lens and then checked. (Chen et al., Table 1.)
4. **Correspondence table: each method expressed as one parameter of the lens**. For us: which point or path of the cube it evaluates,
   which reference state, frozen vs recomputed rest, and cost in passes. (Han et al., Table 1; Miller et al., Table 1 six-tuple; Covert
   et al., three axes.)
5. **Analytic toy table**: rows = methods, columns = toy games, entries = assigned shares, with a "sum" column for efficiency. (Metagame,
   Table 1; KernelSHAP-IQ, SOUM ground truth.)
6. **Figure 1 as a mechanism picture**: 2-D geometry of the failure, or a schematic panel next to a result panel. (Makelov, Fig. 1;
   Hanna, Fig. 1; SPEX, Fig. 1 running example.)
7. **Negative control predicted by the theory** (additive sites, OLMoE). (Curse: Tracr INT ≈ 0; Shi: synthetic circuits as controls.)
8. **Ground-truth defence subsection** with three run-in paragraphs, e.g. small discrete unit sets, exhaustive subsets feasible,
   replication outside our engines. (Curse, section 5.4.)
9. **Survey table of prior protocols**: how earlier MoE-attribution / circuit papers chose unit, direction, reference, frozen rest and test.
   It shows that "each differs from the others in at least one aspect" and motivates a unified evaluation. (Miller et al., Table 2.)
10. **Italic motivating question decomposed into elements, each giving a formal requirement.** For us: "How much of a site's effect
    belongs to each unit?", whose elements (efficiency, symmetry, null player) lead to the Shapley value, after which we ask which method
    approximates it. (Li & Janson, section 2.1.)
11. **"Headline + pointer" subsections** that give one result in 2-3 sentences and send the reader to the appendix. This is how breadth
    fits in 8 pages. (Chen et al., section 5.)
12. **Positioning / cost figure**: a cost vs agreement-with-Shapley frontier (or cost relative to an oracle). (SPEX, Fig. 2; AtP*, Fig. 1.)
13. **Reframing sentence**: "coalition structure is not a nuisance for attribution but a measurable property of a site". (Curse, abstract
    and section 6.)

---------------------------------------------------------------------------------------------------------------------------------

## 4. Positioning risks found while reading (for the related-work paragraph)

| likely objection | source | suggested answer |
|---|---|---|
| "Patching contains interaction terms; greedy single-unit ranking misses mechanisms; this is known." | Vaidyanathan et al. 2026 (NeurIPS) | Agree and cite. They study exact patching only and call full control intractable; we give a tractable ground truth (MoE sites) and show which cheap method recovers the interaction-aware allocation. |
| "AND / OR explains noising vs denoising and faithfulness vs completeness; known." | Heimersheim & Nanda 2024; Chen et al. 2025; Zhang group (Harsanyi AND / OR, ICLR 2024) | Present as a restatement ("Observation"), add the freezing term and the evidence that is ours (keep_cf vs rescue). |
| "IG beats gradients because of saturation; known." | Hanna et al. 2024 Fig. 1; AtP* Fig. 3 | Coalition blindness also affects exact single patches (no gradient involved); per-unit interpolation does not fix it; joint interpolation does. |
| "IG = Shapley on the multilinear extension; known." | Owen 1972; Okhrati & Lipani 2020; Sundararajan & Najmi 2020; Lundstrom & Razaviyayn 2023 | Say so in the proposition header; the novelty is the consequence for unit selection, the boundary condition and the 10-model test. |
| "Attribution methods differ in how they allocate interaction effects; known." | Deng et al. 2024 (TPAMI, 14 methods); Metagame 2026 | Those are input attributions on vision / NLP inputs; ours are internal units in LLMs, judged by causal held-out tests, with an exact game reference. |
| "Shapley baselines are needed." | Slaying the Hydra v2 comment ("revised after review; adds comparisons with sampled Shapley values") | We have exact all-subset Shapley at early sites; say so early. |

---------------------------------------------------------------------------------------------------------------------------------

## 5. Sources

Read with curl in this session (arXiv HTML / PDF unless noted):
- Vaidyanathan et al. 2026, https://arxiv.org/abs/2606.27510 ; https://neurips.cc/virtual/2026/poster/154497
- Chen, Zhu, Yang, Wang 2025, https://arxiv.org/abs/2505.10039 ; https://neurips.cc/virtual/2025/poster/120228 (OpenReview forum 1WkolvkTVi)
- Li & Janson 2024, https://arxiv.org/abs/2409.09951 ; https://proceedings.neurips.cc/paper_files/paper/2024/hash/c55e6792923cc16fd6ed5c3f672420a5-Abstract-Conference.html (OpenReview opt72TYzwZ)
- Han, Srinivas, Lakkaraju 2022, https://arxiv.org/abs/2206.01254 ; https://neurips.cc/virtual/2022/poster/54101
- Shi et al. 2024, https://arxiv.org/abs/2410.13032 (OpenReview 5ai2YFAXV7)
- Makelov, Lange, Nanda 2024, https://arxiv.org/abs/2311.17030 (OpenReview Ebt7JgMHv1)
- Zhang & Nanda 2024, https://arxiv.org/abs/2309.16042 (OpenReview Hf17y6u9BC)
- Miller, Chughtai, Saunders 2024, https://arxiv.org/abs/2407.08734 (COLM submission zSf8PJyQb2)
- Hanna, Pezzelle, Belinkov 2024, https://arxiv.org/abs/2403.17806
- Kang et al. 2025 (SPEX), https://arxiv.org/abs/2502.13870 ; https://proceedings.mlr.press/v267/kang25a.html ; https://icml.cc/virtual/2025/poster/44009
- Baniecki, Biecek, Fumagalli 2026 (Metagame), https://arxiv.org/abs/2605.06295
- Enouen & Liu 2025 (InstaSHAP), https://arxiv.org/abs/2502.14177
- Kramár et al. 2024 (AtP*), https://arxiv.org/abs/2403.00745 ; https://deepmind.google/research/publications/68553/
- Fumagalli et al. 2024 (KernelSHAP-IQ), https://arxiv.org/abs/2405.10852
- Mueller et al. 2025 (MIB), https://arxiv.org/abs/2504.13151
- Vaidyanathan, Urbaniak et al. 2026 (Slaying the Hydra), https://arxiv.org/abs/2610.04017
- Chen, Lou, Huang, Zhang 2024, https://arxiv.org/abs/2401.16318 ; https://iclr.cc/virtual/2024/poster/18753
- Deng et al. 2024 (TPAMI), https://arxiv.org/abs/2303.01506 ; https://digitalcommons.njit.edu/fac_pubs/317 (venue record)
- Covert, Lundberg, Lee 2021, https://arxiv.org/abs/2011.14878
- Heimersheim & Nanda 2024, https://arxiv.org/abs/2404.15255
- Okhrati & Lipani 2020, https://arxiv.org/abs/2010.12082
- Lundstrom & Razaviyayn 2023, https://arxiv.org/abs/2305.03100
Venue / presentation strings for OpenReview-hosted papers came from the public OpenReview search endpoint (api2.openreview.net/notes/search).
Reviews and meta-reviews were not accessible (bot challenge on the forum endpoint).
