# Paper exemplars: method-comparison and benchmark papers for interpretability methods (structure and writing)

Prepared 2026-12-07 for the ICML 2027 paper (deadline 2027-01-22; 8 pages + unlimited appendix). Scope: published papers
(ICML / NeurIPS / ICLR 2024-2026, COLM as secondary) that compare or stress-test interpretability methods, read for HOW
they are organised and written, not for their findings (the findings are in `docs/lit/*.md`). The team's own research
questions Q1-Q4 are in `docs/relp_moe_phase10_plan.md` section 4.2; the skeleton in section 4c below maps onto them.

## 0. How this was produced, and what could not be checked

- Full text came from the arXiv HTML (LaTeXML) of each paper, downloaded with curl and converted to an outline (section
  headings, word counts per section, every figure / table caption with the section it sits in), then read in the parts
  listed per paper. Status marks: **[HTML sections read: ...]** = the listed parts were read in the arXiv HTML;
  **[abstract only]** = only the abstract or search snippets. No paper was read word for word end to end.
- Venue and presentation type (poster / spotlight / oral) come from the OpenReview search index (api2.openreview.net
  `/notes/search`, field `venue`), cross-checked with PMLR or the ICML virtual site where a search result showed it.
- **Reviews and scores could not be read.** Every OpenReview forum / note request (`/notes?forum=...`, `/notes?id=...`)
  came back with `403 ChallengeRequiredError` (an anti-bot challenge). I did not try to get around it. A web search for
  review text found nothing. So the "Reception" lines below give only the decision and presentation type.
- Page budgets per section are **estimates**: each section's share of the main-text word count (tables and captions
  excluded) times the venue page limit (ICML 8, ICLR 2024 / NeurIPS 2024 / COLM 2024 9, ICLR 2025 10; these limits are my
  assumption). Figures are ignored, so treat every number as plus or minus 0.5 page. Camera-ready versions (which most
  HTML versions are) have one extra page.
- "Main-text F / T" = figures / tables whose captions sit before the bibliography.

## 1. At a glance

| # | Paper (short) | Venue (OpenReview index) | Shape | Storyline it supports | Main-text F / T | Figure 1 | Device most worth borrowing |
|---|---|---|---|---|---|---|---|
| 1 | MIB (Mueller et al.) | ICML 2025 poster | benchmark, two tracks | S | 3 / 3 | overview schematic | scoreboard table (methods x task-model, Random row, "-" if intractable); exact patching as one row, not the referee |
| 2 | AxBench (Wu et al.) | ICML 2025 spotlight | benchmark + new baseline | S | 4 / 3 | results plot of ALL methods on two axes | question-and-answer title; page-1 results figure; underline = "not significantly worse than best"; win rate vs a reference method |
| 3 | SAEBench (Karvonen et al.) | ICML 2025 poster | benchmark, 8 metrics | S, C | 3 / 1 | schematic of four capabilities | bold takeaway sentence opening each result subsection; "metrics cannot be combined into one score"; practitioner's guide |
| 4 | Are SAEs Useful? (Kantamneni et al.) | ICML 2025 poster | negative-result evaluation | S | 12 / 2 | teaser bar chart above the intro | "Why didn't this work" section that reconciles with a prior positive claim; "quiver of arrows" protocol |
| 5 | Best practices of activation patching (Zhang & Nanda) | ICLR 2024 poster | methodology study | C | 5 / 1 | (none on page 1) workflow schematic in Background | "Findings" + "Recommendations for practice" paragraphs in the intro; closing "Discussion and recommendations" |
| 6 | Have Faith in Faithfulness (Hanna et al.) | COLM 2024 | method + evaluation critique | B, C | 5 / 0 | concept (flat gradient at the point) + headline result | one-line moral in abstract ("overlap is no substitute for faithfulness"); "Why does EAP-IG work?" section |
| 7 | Circuit faithfulness metrics are not robust (Miller et al.) | COLM 2024 | evaluation critique | C | 5 / 3 | factorised / treeified transformer views | table showing seven prior works all evaluate differently; claim-titled sections |
| 8 | InterpBench (Gupta et al.) | NeurIPS 2024 D&B poster | ground-truth testbed | B | 9 / 0 | "known circuit but realistic weights" | numbered RQs incl. a REALISM RQ for the testbed |
| 9 | AtP* (Kramár et al.) | no peer-reviewed venue found (arXiv / CoRR 2024) | systematic method study + fix | B, S | 9 / 1 | cost-of-verified-recall curves vs an oracle diagonal | cost curve + scalar relative cost; failure-mode taxonomy; "Recommendation" subsection |
| 10 | Pando (Zhong et al.) | COLM 2026 | controlled benchmark | S, B | 4 / 4 | design schematic + headline result panels | named confounder; contributions = benchmark / evaluation / mechanistic explanation of failures; question-headed result subsections |
| 11 | NeuronEval (Oikarinen et al.) | ICML 2025 poster | unify metrics + sanity checks | C | 3 / 4 | contribution overview | "unify N prior evaluations in one framework, then meta-evaluate"; table of what prior work used |
| 12 | How Much Do Circuits Tell Us? (Li & Subramani) | ICLR 2027 submission (under review); COLM 2026 Sci-FM workshop oral | evaluation of circuits across tasks x models | C | 5 / 0 | criteria schematic | numbered bold findings in the intro; claim-headed result paragraphs; granularity contrast (component vs neuron) |
| 13 | Hypothesis testing the circuit hypothesis (Shi et al.) | NeurIPS 2024 poster | evaluation methodology | C | 3 / 2 | (in sec. 2) toy graph | idealised vs flexible tests; check-mark table circuits x tests |
| 14 | Is MI identifiable? (Méloux et al.) | ICLR 2025 poster | conceptual + exhaustive toy study | B | 3 / 0 | (in sec. 2) abstraction diagram | "small enough to enumerate every candidate" argument; question-headed discussion |
| 15 | Edge Pruning (Bhaskar et al.) | NeurIPS 2024 spotlight | method paper | (form only) | 4 / 2 | method schematic | claim-headed result paragraphs; RQ-labelled scale-up case study |
| 16 | Neuron-basis circuits / RelP (Arora et al.) | ICML 2026 spotlight | claim-first method study | B (form) | 7 / 2 | first results figure (in sec. 5) | claim title; claim-titled result subsections |
| 17 | When Attribution Patching Lies (Zhang & Wang) | NeurIPS 2026 poster | diagnosis + correction | B | 6 / 1 | "Screen-Flag-Fix" pipeline | big error table (14 model-task pairs x 6 methods); recommendation map by scale and budget |
| 18 | Sparse Feature Circuits (Marks et al.) | ICLR 2025 oral | method + application | (form only) | 5 / 2 | overview | faithfulness / completeness curve figure on held-out data |

Rows 1-12 are dissected in full below (section 2); rows 13-18 more briefly (section 3).

## 2. Core exemplars

### 2.1 MIB: A Mechanistic Interpretability Benchmark

- **Citation.** Aaron Mueller, Atticus Geiger, Sarah Wiegreffe, Dana Arad, Iván Arcuschin, Adam Belfki, Yik Siu Chan, Jaden
  Fiotto-Kaufman, Tal Haklay, Michael Hanna, Jing Huang, Rohan Gupta, Yaniv Nikankin, Hadas Orgad, Nikhil Prakash, Anja
  Reusch, Aruna Sankaranarayanan, Shun Shao, Alessandro Stolfo, Martin Tutek, Amir Zur, David Bau, Yonatan Belinkov.
  ICML 2025 (PMLR 267, pp. 45069-45108), poster. arXiv 2504.13151; OpenReview sSrOwve6vb; PMLR `mueller25a`.
  One search result shows the ICML virtual site also listing it at the Actionable Interpretability workshop; PMLR and OpenReview
  list it as a main-conference paper. **[HTML sections read: abstract, 1, 3.3, 4.7, 5, 6, Appendix B, all headings and captions]**
- **Why relevant.** Both topic and organisation: the only cross-method benchmark of circuit localisation, and it already
  contains our two IG variants (EAP-IG-inputs vs EAP-IG-activations) and exact edge patching as contestants.
- **Thesis and framing.** The abstract opens with a question ("How can we know whether new mechanistic interpretability
  methods achieve real improvements?"), names the benchmark, gives one sentence per track's winner, and closes on a
  field-level claim ("MIB enables meaningful comparisons, and increases our confidence that there has been real progress
  in the field"). Title = benchmark acronym + plain description. The intro's framing line: "A benchmark is a claim as to
  what should be considered important to a field."
- **Structure (est. pages, 8-page budget; this HTML's word count is inflated by inline example tables, so the shares are rough).**
  1 Introduction (~0.6) | 2 Materials: tasks, counterfactual inputs, models, leaderboard (~1.5) | 3 Circuit Localization
  Track: metrics, baselines, results (~2.3) | 4 Causal Variable Localization Track (~2.5) | 5 Related Work (~0.3, three
  run-in paragraphs, at the END) | 6 Conclusions (~0.1). Impact statement and author contributions after. Appendix: A notation
  table, **B Limitations**, C materials, D circuit-track details (method descriptions incl. attribution patching, EAP-IG,
  IFR, UGS, optimal ablation; further results), E InterpBench training, F causal-variable details.
- **Figures and tables (3 / 3).** Fig 1: overview schematic (two tracks, standard datasets and metrics, public leaderboards).
  Table 1: model performance on every task (shows the models can do the tasks before any attribution). Fig 2: the
  faithfulness metric defined as a picture (CPR = area under the faithfulness curve, CMD = area between curve and 1).
  Table 2: the circuit scoreboard. Fig 3: schematic of the causal-variable submission and evaluation. Table 3: causal-variable
  results, one sub-table per task.
- **Breadth.** One scoreboard per track. Table 2 = rows: method x ablation type (Random, EActP (CF), EAP (mean / CF / OA),
  EAP-IG-inputs (CF), EAP-IG-activations (CF), NAP, ...), columns: task x model (two-level header) plus an InterpBench
  AUROC column; bold = best, underline = second; "-" where a method is intractable. The second metric (CPR) and split
  scores go to the appendix (Tables 14, 17). Method descriptions live in the appendix, the main text keeps one paragraph.
- **Contributions.** Not bulleted. Prose: "Beyond standardizing evaluations, MIB yields several scientific insights ... This
  is evidence that (1) there is clear differentiation between methods, and (2) there has been real progress." Results
  summary sentence in bold ("**EAP-IG-inputs achieves the highest performance**"); the causal-variable discussion uses
  claim-titled run-in paragraphs ("Distributed alignment search (DAS) consistently achieves the best results.", "DBM on
  standard hidden dimensions is a strong baseline.", "There is room for future submissions to establish state-of-the-art
  results on the benchmark.").
- **Borrowable devices.**
  - Exact patching is a ROW of the scoreboard, not the referee, and the text explains why it can lose: "edge activation
    patching (EActP) does not always perform best, despite computing exact IEs for each edge ... it estimates the effect of
    ablating each edge independently; this may imperfectly predict the effect of ablating multiple edges in tandem". This
    is the published precedent for our "exhaustive single patching is not a gold standard" (finding 2); cite it and go
    further (our all-subset Shapley reference measures the joint effect).
  - A Random row and "-" for intractable cells: keeps a sparse grid honest (our IG-over-activations OOM cells on
    Mixtral-8x22B).
  - The metric defined by a figure rather than an equation block (Fig 2).
  - Limitations in the appendix (saves ~0.4 page); its Limitations admit that completeness "cannot be tractably computed
    without access to the ground-truth set" except on InterpBench, which is exactly the gap an MoE all-subset reference fills.
- **Reception.** Decision: accepted (poster). Reviews not readable (OpenReview challenge).

### 2.2 AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders

- **Citation.** Zhengxuan Wu, Aryaman Arora, Atticus Geiger, Zheng Wang, Jing Huang, Dan Jurafsky, Christopher D. Manning,
  Christopher Potts. ICML 2025, **spotlight** poster (OpenReview K2CckZjNy0). arXiv 2501.17148.
  **[HTML sections read: abstract, 1, 2, 3 intro, 5, 6, 7, all headings and captions]**
- **Why relevant.** Organisation: the cleanest example of an S-paper with a thesis. A benchmark of many method families,
  two evaluation axes, and one headline that is a verdict on a popular method.
- **Thesis and framing.** Title = benchmark name + question + answer ("Steering LLMs? Even Simple Baselines Outperform
  Sparse Autoencoders"). The conclusion closes the loop explicitly: "To answer the question in the title of this work: ...".
  Abstract: motivation, "there is no benchmark for making direct comparisons", benchmark, one verdict per axis ("For
  steering, we find that prompting outperforms all existing methods ... For concept detection, representation-based
  methods such as difference-in-means, perform the best. On both evaluations, SAEs are not competitive."), the new
  method, the release.
- **Structure (est., 8 pages).** 1 Introduction (~0.7) | 2 Related work (~0.7, EARLY, two run-in paragraphs) | 3 AxBench:
  data generation, concept detection, model steering (~2.1) | 4 Methods: one run-in paragraph per method, ~12 of them
  (~2.6) | 5 Results (~1.4) | 6 Discussion: three claim-titled run-in paragraphs (~0.4) | 7 Conclusion (~0.1). Appendix:
  historical notes, concept lists, ablations, gradient baselines (IxG, IG), prompts, hyperparameters, dataset statistics,
  generations.
- **Figures and tables (4 / 3).** **Fig 1 (page 1): "Average results across eight tasks on concept detection (0-2) vs.
  model steering (0-2) for all methods on AxBench"**, i.e. every method placed on the two evaluation axes at once (caption
  read; image not viewed). Fig 2: key components (data collection example, synthetic data pipeline, SAE vs supervised
  dictionary pipelines). Table 1: mean AUROC per method, columns = model x layer + Avg. Fig 3: F1 vs class balance.
  Table 2: steering scores, same layout. Fig 4: concept score vs instruction score as the steering factor varies (a
  trade-off curve per method). Table 3: win rate against SAEs.
- **Breadth.** Rows = methods, columns = (model, layer) + "Avg."; **bold = best, underline = "no significant difference vs.
  the best performer"** (paired t-test), gray rows = non-representation baselines (prompting, finetuning) so the reader
  sees where the reference methods sit. Win rate per concept against one reference method condenses a large grid into one
  number per method. Everything per concept goes to the appendix.
- **Contributions.** Prose in the intro (benchmark; evaluation of many methods; new method ReFT-r1; released dictionaries),
  no bullets. The Discussion uses three claim-titled paragraphs ("Simple yet powerful baselines.", "SDL vs. SAEs.", "SAE
  concept label quality.").
- **Borrowable devices.** (i) page-1 figure that IS the scoreboard (two axes, every method); our analogue: held-out rescue vs
  faithfulness (or vs cost) per method, averaged over cells, MoE and dense marked differently. (ii) Underline = "not
  significantly different from the best", which turns a noisy grid into an honest ranking. (iii) Win rate vs a reference
  method, our "IG over the inputs beats RelP in 24 of 31 cells" in table form. (iv) Question in the title answered in the
  conclusion's first sentence.
- **Reception.** Spotlight. Reviews not readable.

### 2.3 SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability

- **Citation.** Adam Karvonen, Can Rager, Johnny Lin, Curt Tigges, Joseph Bloom, David Chanin, Yeu-Tong Lau, Eoin Farrell,
  Callum McDougall, Kola Ayonrinde, Demian Till, Matthew Wearden, Arthur Conmy, Samuel Marks, Neel Nanda. ICML 2025 poster
  (OpenReview qrU3yNfX0d). arXiv 2503.09532. **[HTML sections read: abstract, 1, 3.5, 4 (openings of 4.1-4.6), 5, 6, all
  headings and captions]**
- **Why relevant.** Organisation of a many-metric evaluation; it argues explicitly that the metrics disagree and should not
  be merged, which is our storyline C and our open combined-score decision.
- **Thesis and framing.** "gains on proxy metrics do not reliably translate to better practical performance". Title =
  benchmark name + description. The intro opens with a question ("How can we evaluate dictionary learning for language
  model interpretability?").
- **Structure (est., 8 pages).** 1 Introduction with three numbered contributions (~0.8) | 2 Related work (~0.7, early) | 3
  SAEBench: metrics, split into existing / adapted / novel metrics, then **3.5 Practitioner's Guide** (~3.0) | 4 Results:
  4.1 comparing architectures, 4.2 dictionary-size scaling, 4.3 task-dependent sparsity, 4.4 monitoring training, 4.5 model
  scale, **4.6 Unexpected Findings and Limitations** (~2.5) | 5 Limitations (~0.5, in the main text, four bold-led
  paragraphs) | 6 Conclusion (~0.5). Appendix: compute cost table, training details, extended related work, per-metric
  evaluation details, random-init baseline, scaling and training-dynamics plots, Gemma-Scope results, all suites.
- **Figures and tables (3 / 1).** Fig 1: schematic of the four capabilities (concept detection, interpretability,
  reconstruction, disentanglement). Fig 2: one multi-panel figure, each metric vs sparsity for the 65k-width Gemma-2-2B
  suite. Table 1: list of evaluated architectures. Fig 3: width scaling per architecture.
- **Breadth.** A **representative slice** carries the main text ("We discuss 65k width SAEs trained on Gemma-2-2B unless
  noted otherwise. Similar trends exist at smaller dictionary widths, as seen in Appendix J"); every other suite is one
  appendix figure each (Figs 18-23), plus an interactive website.
- **Contributions.** Numbered list of three (suite of eight evaluations incl. two novel metrics; 200+ SAEs trained and
  evaluated; "a nuanced analysis ... Many of these trends are invisible to traditional SAE evaluation metrics").
- **Borrowable devices.** (i) **Each result subsection opens with a bold one-sentence takeaway**, e.g. "**Matryoshka Batch
  TopK SAEs perform best on concept detection and feature disentanglement tasks, especially in the typical L0 range of
  40-200 (5 of 8 metrics).**" (ii) A "Practitioner's Guide" subsection of about 75 words (train several sparsities, compare
  on the Pareto frontier). (iii) The limitation "**Metrics cannot
  be meaningfully combined into a single score.** ... any attempt to combine metrics into a single score would require
  arbitrary weighting choices that could obscure important trade-offs": ready-made wording if the team decides against a
  combined score, or the argument to rebut if it decides for one. (iv) "Unexpected Findings" as a named subsection.
- **Reception.** Poster. Reviews not readable.

### 2.4 Are Sparse Autoencoders Useful? A Case Study in Sparse Probing

- **Citation.** Subhash Kantamneni, Joshua Engels, Senthooran Rajamanoharan, Max Tegmark, Neel Nanda. ICML 2025 poster
  (OpenReview rNfzT8YkgO). arXiv 2502.16681. **[HTML sections read: abstract, 1, 5, 7 incl. its Limitations, all headings and
  captions]**
- **Why relevant.** Organisation of a rigorous negative-result evaluation of a popular method, with an explicit section
  reconciling the result with an earlier positive claim, which is our situation with Arora et al.'s "RelP > IG".
- **Thesis and framing.** Question title + scope qualifier ("A Case Study in Sparse Probing"). Abstract: lack of ground
  truth -> downstream utility as evidence -> hypothesis that SAEs should help in hard regimes -> "However ..." -> "our findings
  highlight ... the need to rigorously evaluate interpretability methods on downstream tasks with strong baselines".
- **Structure (est., 8 pages).** Teaser Fig 1 with the title block | 1 Introduction (~1.3; two numbered bold reasons why
  probing is the right test) | 2 Methodology incl. "Experimental Setup: Quiver of Arrows" (~1.6) | 3 Comparing probing
  techniques in four regimes (~1.3) | 4 Interpretability (~2.3) | **5 Why Didn't This Work: Illusions of SAE Probes** (~0.5) |
  6 Assessing improvements in SAE architectures (~0.3) | 7 Conclusion with a bold "Limitations" paragraph (~0.7).
  **Related work only in Appendix A.**
- **Figures and tables (12 / 2).** Fig 1 (teaser): "SAE probes underperform the baseline of logistic regression in each regime
  when taking the mean across datasets." Many small single-message figures follow (one per regime / claim).
- **Breadth.** 113 datasets reduced to means per regime; the "quiver of arrows" protocol (add the new method to a toolkit
  of baselines, pick the best by validation, ask whether test accuracy of the chosen method rises) answers "does it add
  value?" in one number; Llama-3.1-8B replication in Appendix F.
- **Borrowable devices.** (i) The **"Why didn't this work"** section: states the prior positive result, offers two
  explanations (dataset subset; weak baseline), tests both. Our analogue: "Why RelP beat IG in Arora et al. and not here"
  (their IG-over-activations baseline, the authors'-code issues we found, model dependence). (ii) A teaser figure placed
  above the intro that states the verdict. (iii) Related work moved to the appendix to free main-text space (legitimate when
  the intro already positions the work). (iv) Conclusion tone: "We do not consider this work to be a wholesale critique of
  the SAE paradigm. Instead, we view it as a single rigorously evaluated datapoint", the right register for criticising
  RelP without overclaiming.
- **Reception.** Poster. Reviews not readable.

### 2.5 Towards Best Practices of Activation Patching in Language Models: Metrics and Methods

- **Citation.** Fred Zhang, Neel Nanda. ICLR 2024 poster (OpenReview Hf17y6u9BC). arXiv 2309.16042. **[HTML sections read:
  abstract, 1, 6, all headings and captions]**
- **Why relevant.** Organisation of a methodology study whose output is recommendations. Already the basis of the team's
  Direction 6; here only its form matters.
- **Thesis and framing.** Directive title ("Towards Best Practices of ..."). Abstract: "little consensus on the choice of
  hyperparameters" -> "we systematically examine" -> "varying these hyperparameters could lead to disparate interpretability
  results" -> "we provide recommendations".
- **Structure (est., 9 pages).** 1 Introduction (~1.6) ending in two run-in paragraphs titled **"Findings"** and
  **"Recommendations for practice"** | 2 Background (~1.2) | 3 Corruption methods (~2.1) | 4 Evaluation metrics (~1.2) | 5
  Sliding window patching (~0.6) | **6 Discussion and recommendations** (~1.4; run-in paragraphs per decision: evaluation
  metrics, sliding window, which tokens to corrupt) | 7 Related work (~0.5, late) | 8 Conclusion (~0.4). Appendix: one
  appendix per additional setting (GPT-J arithmetic, docstring, greater-than, ...).
- **Figures and tables (5 / 1).** No figure on page 1; Fig 1 (Background) = the patching workflow. Table 1: "Inconsistency in
  circuit discovery" (which heads each method detects under GN vs STR): one table that shows two settings giving different
  answers.
- **Breadth.** One primary setting per claim (GPT-2 XL factual recall; GPT-2 small IOI); every other task / model in the
  appendix.
- **Borrowable devices.** (i) The intro's "Findings" + "Recommendations for practice" pair. (ii) Recommendations stated as
  defaults with a fallback ("we recommend STR whenever possible. GN may be considered as an alternative when ..."). (iii)
  In Section 6 the authors explain joint-window effects as "A window of patched layers may jointly perform a crucial
  piece of computation ... which no individual layer can single-handedly achieve": the earliest published wording of our
  coalition point, worth citing in finding 2.
- **Reception.** Poster. Reviews not readable.

### 2.6 Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms

- **Citation.** Michael Hanna, Sandro Pezzelle, Yonatan Belinkov. COLM 2024 (OpenReview TZ0CCGDcuT; earlier ICML 2024 MI
  workshop spotlight). arXiv 2403.17806. **[HTML sections read: abstract, 1, 4.4, 6, all headings and captions]**
- **Why relevant.** Both. It introduces EAP-IG (our "IG over the inputs") and argues an evaluation point (overlap vs
  faithfulness) that has the same shape as ours (single-patch agreement vs joint effect).
- **Thesis and framing.** Directive title + subtitle that states the move ("Going Beyond Circuit Overlap ..."). The
  abstract's last sentence is a portable moral: "We conclude more generally that when comparing circuits, measuring overlap
  is no substitute for measuring faithfulness."
- **Structure (est., 9 pages).** 1 Introduction (~1.0) | 2 The circuits framework and circuit finding (~1.7; background
  and prior methods; **no separate related-work section**) | 3 EAP with integrated gradients (~1.0) | 4 Evaluating edge
  attribution faithfulness: tasks, methods, results, **4.4 Why Does EAP-IG Work?** (~2.9) | 5 Overlap and faithfulness
  (~1.6) | 6 Discussion: bold-led paragraphs "Completeness", "Bridging the gap between overlap and faithfulness", "Best
  practices for circuits" (~0.8). Larger-model replications in Appendix K.
- **Figures and tables (5 / 0).** **Fig 1 (page 1): left, a conceptual sketch (the loss's derivative at the clean activation
  is flat although the activation clearly matters; IG integrates along the path); right, the headline faithfulness result.**
  Fig 3: faithfulness curves per task. Fig 4: correlation of EAP / EAP-IG scores with activation patching. Fig 5: overlap
  vs cross-task faithfulness.
- **Contributions.** Prose with ordinals ("three main contributions. First ... Second ... Third ...").
- **Borrowable devices.** (i) **Fig 1 = concept + result in one figure**; our concept panel would show a threshold /
  coalition (each expert alone ~0, jointly large) where the gradient at the point and single patches see nothing and the
  path integral sees the joint effect. (ii) A mechanism section titled as a question about the winner ("Why does EAP-IG
  work?"), which first rejects the obvious explanation (lower estimation error) and then gives the real one (higher
  correlation with patching). Our analogue: "Why does IG track the Shapley reference?" (multilinear extension). (iii) The
  abstract-closing moral.
- **Reception.** COLM accepted. Reviews not readable.

### 2.7 Transformer Circuit Faithfulness Metrics Are Not Robust

- **Citation.** Joseph Miller, Bilal Chughtai, William Saunders. COLM 2024 (OpenReview zSf8PJyQb2, listed there under the
  title "Transformer Circuit Evaluation Metrics Are Not Robust"). arXiv 2407.08734. **[HTML sections read: abstract, 1, 6,
  all headings and captions]**
- **Why relevant.** Organisation of a storyline-C paper: the evaluation itself is the object of study.
- **Thesis and framing.** Claim title. Abstract: "existing circuit faithfulness scores reflect both the methodological
  choices of researchers as well as the actual components of the circuit - the task a circuit is required to perform depends
  on the ablation used to test it."
- **Structure (est., 9 pages).** 1 Introduction (~0.8; states the questions "What do circuit faithfulness metrics actually
  show? To what extent are they a useful test of the circuit and to what extent are they a reflection of the experimental
  methodology?") | 2 Related work (~1.0) | 3 Measuring faithfulness: the degrees of freedom one by one (granularity, component
  type, ablation value, token positions, direction) (~3.1) | **4 Faithfulness Metrics are Sensitive to Ablation
  Methodology** (~2.2) | **5 Optimal Circuits Are Defined By Prompts and Ablation Methodologies** (~1.4) | 6 Conclusion with
  recommendations (~0.4).
- **Figures and tables (5 / 3).** Table 1: "The six-tuple that defines ablation methodology". **Table 2: "Summary of the
  patching methodologies used by seven previous works. Note that each methodology differs from all of the others in at
  least one aspect."** Fig 2: two ways of testing a circuit side by side. Fig 3-4: sensitivity of the IOI faithfulness score.
- **Borrowable devices.** (i) **The "everyone does it differently" table** (Table 2). Our analogue: a table of how Arora et
  al., MIB, Marks et al., Hanna et al. and we define faithfulness / completeness (keep or remove, baseline, unit, which
  inputs the mean is taken over). (ii) Claim-titled sections. (iii) The conclusion turns the critique into a choice the
  reader must make: "Do you want your IOI circuit to include the mechanism that decides it needs to output a name? Then use
  zero ablations. ... The task cannot be separated from the ablation methodology." Our test-disagreement section can end
  with the same "if you want X, use test Y" form.
- **Reception.** COLM accepted. Reviews not readable.

### 2.8 InterpBench: Semi-Synthetic Transformers for Evaluating Mechanistic Interpretability Techniques

- **Citation.** Rohan Gupta, Iván Arcuschin, Thomas Kwa, Adrià Garriga-Alonso. NeurIPS 2024 Datasets and Benchmarks track,
  poster (OpenReview R9gR9MPuD5). arXiv 2407.14494. **[HTML sections read: abstract, 1, 1.1, 5 (RQ list, RQ4), all headings
  and captions]**
- **Why relevant.** The template for a ground-truth argument (storyline B): methods are scored against units known to be
  causal.
- **Thesis and framing.** Benchmark name + description. Abstract: "it is difficult to validate such methods when the true
  algorithm is unknown" -> models with known circuits.
- **Structure (est., 9 pages).** 1 Introduction + 1.1 Contributions (~1.7) | 2 Related work (~0.8) | 3 Strict Interchange
  Intervention Training (~1.2) | 4 InterpBench (~1.3) | 5 Evaluation, organised by **RQ1 (IIT correct?), RQ2 (SIIT correct?),
  RQ3 (Realism), RQ4 (Benchmark)** (~3.2) | 6 Conclusion with Limitations / Future work / Societal impacts paragraphs (~0.8).
- **Figures and tables (9 / 0).** Fig 1: "SIIT transformers implement a known ground-truth circuit, but their weights and
  activations are similar to the ones in naturally trained transformers". Fig 2: weight histograms (Tracr vs SIIT vs
  natural). Fig 9: AUROC of circuit-discovery methods.
- **Borrowable devices.** (i) **A realism RQ for the testbed**: before using the ground truth to rank methods, show the
  testbed behaves like the real thing. For us: show that the expert-level all-subset reference agrees with other evidence
  (e.g., the same early-site miss in dense models; the reference is computed on the production checkpoints, not a toy) and
  say plainly where it is limited (only small unit sets at one site). (ii) RQ-numbered evaluation section. (iii) Method
  differences reported with effect sizes and rank tests in the appendix (Vargha-Delaney A12, Mann-Whitney).
- **Reception.** D&B poster. Reviews not readable.

### 2.9 AtP*: An Efficient and Scalable Method for Localizing LLM Behaviour to Components

- **Citation.** János Kramár, Tom Lieberum, Rohin Shah, Neel Nanda. arXiv 2403.00745 (2024). **No peer-reviewed venue
  found** (the OpenReview index lists only CoRR 2024); treat as a preprint. **[HTML sections read: abstract, 1, 4.2, 5.4, all
  headings and captions]**
- **Why relevant.** Topic: the closest set-up to ours (exhaustive activation patching as the reference for cheap methods,
  neuron and attention nodes, systematic comparison, failure modes of the gradient approximation). Form: cost-vs-recall
  plots.
- **Thesis and framing.** Method name as title. Abstract: cost of exhaustive patching -> two failure modes of AtP (false
  negatives) -> AtP* -> "the first systematic study of AtP and alternative methods" -> a statistical bound on remaining false
  negatives.
- **Structure (est.; long DeepMind preprint, not a conference format).** 1 Introduction with bulleted contributions | 2
  Background (problem statement, attribution patching) | 3 Methods: failure modes "False negatives from attention
  saturation" and "False negatives from cancellation", diagnostics, baselines | 4 Experiments | 5 Discussion: limitations,
  extensions, applications, **5.4 Recommendation** | 6 Related work | 7 Conclusion.
- **Figures and tables (9 / 1).** **Fig 1 (page 1): "Costs of finding the most causally-important nodes in Pythia-12B using
  different methods" with an oracle diagonal ("each node must be verified, thus y >= x").** Fig 2: one scalar per method and
  model, "relative cost", an inverse-rank-weighted geometric mean over K so that every order of magnitude of K weighs the same.
- **Borrowable devices.** (i) **Cost-of-verified-recall curve with an oracle line**, and a scalar summary weighted per order of
  magnitude (same idea as the log-weighted size summaries recommended in `circuit_evaluation.md` 4.3). Our cost-vs-quality
  frontier can follow this form. Note: our Phase 9 found nominate-then-patch adds nothing, so present AtP*'s verification
  idea as tested, not adopted. (ii) A named failure-mode taxonomy ("saturation", "cancellation"); ours: "coalition /
  threshold" and "routing channel". (iii) A recommendation subsection organised by two practitioner choices (granularity;
  confidence vs compute), ending with scope: "these recommendations are best-substantiated in settings similar to those we
  studied ... we recommend looking before you leap."
- **Reception.** Not peer reviewed as far as found.

### 2.10 Pando: Do Interpretability Methods Work When Models Won't Explain Themselves?

- **Citation.** Ziqian Zhong, Aashiq Muhamed, Mona T. Diab, Virginia Smith, Aditi Raghunathan. COLM 2026 (OpenReview index).
  arXiv 2604.11061. **[HTML sections read: abstract, 1, all headings and captions]**
- **Why relevant.** Organisation of a 2026 benchmark paper with a control that rules out a confounder; it also evaluates RelP
  against gradients, logit lens, SAEs and circuit tracing (not in the team's bib yet; its finding: gradient methods, RelP
  largest, help when explanations are absent or misleading).
- **Thesis and framing.** Question title. The intro names a confounder ("the black-box elicitation confounder") and builds
  the benchmark around a control axis that removes it.
- **Structure (est., 9 pages).** 1 Introduction (~1.6) | 2 Benchmark design incl. a proposition that formalises the
  confounder (~4.1) | 3 Methods compared, one table (~0.7) | 4 Results with **question-headed subsections** ("How does the
  interpretability advantage scale with depth and sample count?", "What do interpretability tools actually read?", "How
  much can a research agent improve an interpretability agent?") (~2.5) | 5 Conclusion (~0.2). Limitations, future work and
  **related work all in the appendix** (A, B, C).
- **Figures and tables (4 / 4).** **Fig 1: design schematic on the left, "Right panels show prediction accuracy averaged over
  scenarios and models".** Table 2: methods compared. Table 3: main results with 90 % CIs.
- **Contributions.** Numbered, each with a bold lead: **Pando** (the benchmark), **An empirical evaluation**, **A
  mechanistic analysis** explaining why most white-box methods fail.
- **Borrowable devices.** (i) Fig 1 = design + headline numbers. (ii) The three-part contribution shape benchmark /
  evaluation / mechanism, which is exactly S + B for us (comparison; coalition explanation of the miss). (iii) A named,
  formalised confounder; our candidate: "frozen-rest" or "single-point" bias, only if the name survives scrutiny. (iv)
  Results subsections phrased as questions.
- **Reception.** COLM 2026 accepted. Reviews not readable.

### 2.11 Evaluating Neuron Explanations: A Unified Framework with Sanity Checks

- **Citation.** Tuomas Oikarinen, Ge Yan, Tsui-Wei Weng. ICML 2025 poster (PMLR 267, pp. 47090-47131). arXiv 2506.05774.
  **[HTML sections read: 1, all headings and captions]**
- **Why relevant.** Organisation of a C-type paper at ICML: collect the evaluation metrics in use, unify them in one formal
  frame, then run meta-evaluations that some metrics fail.
- **Thesis and framing.** Descriptive title with the two moves (unified framework; sanity checks).
- **Structure (est., 8 pages).** 1 Introduction with three bulleted contributions (~0.7) | 2 Definitions, incl. question
  subheads ("What is an individual unit in a neural network?", "What are the goals of an explanation?") (~0.8) | 3 A unified
  evaluation framework (~2.2) | **4 Meta-Evaluation #1: Sanity Checks for Evaluation Metrics** (~2.6) | **5 Meta Evaluation #2:
  Performance on Neurons with Known Concepts** (~0.8) | 6 Discussion: relevance to realistic failure modes, conclusions
  (~0.8). No related-work section in the main text (discussion of related work in Appendix B).
- **Figures and tables (3 / 4).** Fig 1: overview of the contributions. **Table 1: "Summary of evaluations used in existing
  work"** (which metric each prior paper used). Table 2: one "pet neuron" scored by every metric (a single worked example
  that shows the metrics disagree). Table 4: metrics ranked on neurons with known concepts, bold best / underline second.
- **Borrowable devices.** (i) The bullet "Out of the 18 metrics tested only the following pass the tests: ..." names
  winners and losers in the contributions list. (ii) A single worked example run through every test (Table 2): for us one
  pair and one early-site coalition scored by rescue, faithfulness and completeness. (iii) "Meta-evaluation" as the name of
  the section that tests the tests, with a known-answer check (their neurons with known concepts; our all-subset reference).
- **Reception.** Poster. Reviews not readable.

### 2.12 How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits (under review)

- **Citation.** Michael Li, Nishant Subramani. ICLR 2027 submission (OpenReview 8NsJkTwWtd, under review); COLM 2026 Sci-FM
  workshop oral (OpenReview gE8q1TxmVi). arXiv 2605.08348. Already in the bib (`li2026much`) for its findings.
  **[HTML sections read: abstract, 1, all headings and captions]** Included because it is the newest paper with our
  ingredients (EAP-IG and RelP; component vs neuron granularity; tasks x models) and shows how a current submission is written.
- **Structure (est., 9 pages).** 1 Introduction (~1.1) | 2 Background (~0.8) | 3 Methodology (~2.2) | 4 Within-task consistency
  (~1.2) | 5 Cross-task specificity (~1.3) | 6 Discussion with question subheads ("Why do circuits overlap?", "What does this
  mean for circuit-level analysis?") (~1.1) | 7 Related work (~0.5, late) | 8 Conclusion (~0.8).
- **Writing devices.** Intro lists two **numbered bold findings** that are each a contrast ("**Component-level circuits are
  consistent but not specific.**" / "**Neuron-level circuits are specific but not consistent.**"); every result paragraph in
  4-5 is headed by its claim ("Different attribution methods find different circuits.", "Consistency emerges early and
  degrades over training."). Fig 1 = the evaluation criteria as a schematic (necessity, sufficiency, consistency,
  specificity). Results averaged over five models in each figure, per-model in the appendix.
- **Reception.** Under review; nothing citable as accepted.

## 3. Secondary exemplars (shorter)

- **Shi, Beltran-Velez, Nazaret, Zheng, Garriga-Alonso, Jesson, Makar, Blei. "Hypothesis Testing the Circuit Hypothesis in
  LLMs." NeurIPS 2024 poster** (OpenReview 5ai2YFAXV7; ICML 2024 MI workshop oral). arXiv 2410.13032. **[HTML sections read:
  abstract, 1, 5, headings, captions]** C-type. The intro enumerates three ideal properties (mechanism preservation,
  localisation, minimality); Section 3 splits tests into "Idealized tests" and "Flexible tests"; Table 2 is a check-mark grid
  (circuit x test: significantly better than a random circuit or not). Borrow: the idealised-vs-flexible split (our three
  tests as stringent vs graded versions of one question) and the check-mark summary. Related work sits inside the intro
  (1.1). Discussion and limitations share one short section.
- **Méloux, Portet, Maniu, Peyrard. "Everything, Everywhere, All at Once: Is Mechanistic Interpretability Identifiable?"
  ICLR 2025 poster** (OpenReview 5IWJBStfU7). arXiv 2502.20914. **[HTML sections read: abstract, 1, headings, captions]** B-type
  argument by exhaustive enumeration: "multi-layer perceptrons small enough to allow a complete enumeration of candidate
  explanations". The intro poses four numbered questions (i)-(iv) and answers each in one clause; the discussion has
  question-headed subsections ("Does lack of unicity matter?", "If yes, how can we aim to resolve it?", "Is
  identifiability even achievable?", "From toy models to real models"). Borrow: the enumeration argument (our early sites
  have few enough clean-active experts per token that all subsets can be patched, so the reference is exact there, on a real
  model, not a toy), and question-headed discussion.
- **Bhaskar, Wettig, Friedman, Chen. "Finding Transformer Circuits with Edge Pruning." NeurIPS 2024 spotlight** (OpenReview
  8oSY3rA9jY). arXiv 2406.16778. **[HTML sections read: headings, captions, end of 1]** Method paper; form only. Numbered
  contributions; result paragraphs headed by claims ("Edge Pruning outperforms prior methods on more complex tasks.", "Edge
  Pruning can scale to 100K examples.", "Edge Pruning finds ground-truth circuits in Tracr programs."); a scale-up case study
  with RQ labels in the paragraph heads ("(RQ1) Edge Pruning produces extremely sparse circuits.").
- **Arora, Wu, Steinhardt, Schwettmann. "Language Model Circuits Are Sparse in the Neuron Basis." ICML 2026 spotlight**
  (OpenReview OrviwFWcN4). arXiv 2601.22594. **[HTML sections read: abstract, 1, headings, captions]** Known to the team for its
  content. Form: claim title; bold claims in abstract and intro ("**MLP neurons are as sparse a feature basis as SAEs**");
  two numbered changes; result subsections titled as claims ("5.1 MLP activations are much sparser than MLP outputs", "5.2
  RelP closes the gap ...", "5.3 The same findings hold on unpaired data", "5.4 RelP finds more faithful edges than IG");
  a case study; Discussion with a Limitations paragraph. Figure 1 is the first results figure (inside Section 5), not a teaser.
  Main text 7 figures / 2 tables in 8 pages: dense with small faithfulness / completeness plots.
- **Zhang, Wang. "When Attribution Patching Lies: Diagnosis and a Second-Order Correction." NeurIPS 2026 poster** (OpenReview
  9z06SMMtXu). arXiv 2606.09899. In the bib for content (`zhang2026attribution`); the NeurIPS 2026 acceptance appears to be new
  information for the bib. **[HTML sections read: abstract, 1, headings, captions]** B-type diagnosis. Claim-led title; bold
  titled contribution bullets ("**A reframe of attribution patching reliability.**", "**A scalable second-order
  correction.**", "**A design space for attribution-patching refinement.**"); Fig 1 = a three-step practitioner pipeline
  ("Screen-Flag-Fix"); Table 1 = top-5 relative error across fourteen model-task pairs and six methods (one table carries the
  breadth); a cost-accuracy comparison against IG (appendix Fig 7) and a **"Recommendation map. Choose method by scale and
  budget."** (appendix Table 12). Borrow: the recommendation map (method x model scale x budget) and the single big error
  table. Its finding (the dominant error comes from the downstream network response) is close to ours; position against it.
- **Marks, Rager, Michaud, Belinkov, Bau, Mueller. "Sparse Feature Circuits." ICLR 2025 oral** (OpenReview I4e82CIDxv). arXiv
  2403.19647. **[HTML sections read: headings, captions]** Method + application, form only: overview Fig 1; faithfulness and
  completeness curves on held-out data with faint per-task lines and a bold average (Fig 3) — a compact way to show several
  tasks in one panel; "Limitations" as a short numbered main-text section.

Considered, not dissected: RAVEL (Huang et al., ACL 2024; feature-disentanglement benchmark), CausalGym (Arora et al., ACL
2024), ACDC (Conmy et al., NeurIPS 2023), DATE-LM (NeurIPS 2025 D&B; data attribution), SteeringSafety (ICML 2026), "Faithfulness
Under the Distribution" (Zhu et al., ICLR 2026; attribution evaluation for vision with diffusion in-filling), "Certified
Circuits" (ICML 2026). All [abstract only or title only]; none is a closer organisational model than the papers above.

## 4. Synthesis

### 4a. Recurring organisational patterns

1. **Title types.** (i) Benchmark name + description (MIB, SAEBench, InterpBench); (ii) name + question + answer (AxBench);
   (iii) question (Kantamneni, Méloux, Pando, Li & Subramani); (iv) claim (Miller, Arora, Zhang & Wang); (v) directive
   (Zhang & Nanda, Hanna). Every accepted S-paper still carries ONE verdict in the title or the abstract's first results
   sentence ("Even Simple Baselines Outperform Sparse Autoencoders"; "SAE features are not better than neurons").
2. **Abstracts** follow: problem in one sentence (often a question) -> "there is no X for comparing" -> what we built / ran,
   with counts (models, tasks, methods) -> one sentence per verdict -> implication for the field. 150-230 words.
3. **Figure 1** is one of three kinds: (a) overview schematic of the benchmark (MIB, SAEBench, InterpBench, Li & Subramani,
   NeuronEval); (b) the scoreboard itself or a verdict chart on page 1 (AxBench, Kantamneni, AtP*); (c) concept + headline
   result side by side (Hanna, Pando). Methods / insight papers prefer (c); pure benchmarks (a). Kind (a) wastes page 1
   for a paper without a public benchmark artefact.
4. **Contributions.** Four styles: numbered list (SAEBench, Edge Pruning, Pando, AtP*), prose with ordinals (Hanna, MIB),
   RQ list (InterpBench), "Findings" + "Recommendations" paragraphs (Zhang & Nanda). The papers with the clearest message
   put the verdicts INTO the contribution bullets (NeuronEval's "only the following pass the tests", Li & Subramani's bold
   contrasts).
5. **Result sections are written claim-first.** Bold takeaway sentence at the start of a subsection (SAEBench), claim-headed
   run-in paragraphs (MIB 4.7, Edge Pruning, Li & Subramani), claim-titled subsections (Arora, Miller), or question-headed
   subsections (Pando). No exemplar narrates a table cell by cell.
6. **Breadth in 8-9 pages** is handled by (a) one scoreboard table with a two-level column header (MIB, AxBench, Zhang & Wang),
   (b) averaging over a dimension with the full grid in the appendix (AxBench "Avg.", Li & Subramani averaged over five
   models, Kantamneni means over 113 datasets), (c) one representative slice in the main text with "similar trends in
   Appendix X" (SAEBench, Zhang & Nanda), (d) win rate or "passes / fails" counts (AxBench, NeuronEval, Shi). Method
   descriptions move to the appendix (MIB, AxBench's gradient baselines).
7. **A "why" section** sits after the scoreboard in the papers that read best: "Why does EAP-IG work?" (Hanna), "Why didn't
   this work" (Kantamneni), "What do interpretability tools actually read?" (Pando), failure-mode taxonomy (AtP*).
8. **Related work position**: early (AxBench, SAEBench, Miller, InterpBench, Arora, Zhang & Wang), late (MIB, Zhang & Nanda,
   AtP*, Edge Pruning, SFC, Li & Subramani), or appendix only (Kantamneni, Pando; NeuronEval and Hanna fold it into
   background). Late or appendix is common for evaluation papers whose intro already does the positioning.
9. **Limitations**: main text (SAEBench section 5, Kantamneni, InterpBench) or appendix (MIB App. B, Pando App. A).
10. **Recommendations for practitioners** appear in most method-comparison papers: SAEBench 3.5, AtP* 5.4, Zhang & Nanda 6,
    Hanna 6 ("Best practices for circuits"), Miller 6, Zhang & Wang's recommendation map, NeuronEval's guidelines.

### 4b. Which storyline each exemplar's shape supports

| Storyline | Exemplars whose SHAPE fits | Why | Caveat for us |
|---|---|---|---|
| **S** (systematic evaluation with RQs) | MIB, AxBench, SAEBench, Kantamneni, Pando; AtP* partly | many methods x models x tasks, a scoreboard, verdicts per axis | accepted S-papers either release an artefact (leaderboard, SAE suite, 720 models) or carry a sharp verdict; a comparison without either reads as a report. We have no public benchmark, so the verdict must carry it (and releasing the harness, per-cell results and the all-subset reference values would help) |
| **B** (insight-first: single-point attribution misses coalitions; MoE experts give a tractable ground truth) | Hanna (concept figure, "why it works"), InterpBench (known-truth testbed + realism RQ), Méloux (exhaustive enumeration), AtP* (named failure modes vs exhaustive reference), Zhang & Wang (diagnosis of the error source), Arora (claim-first form) | one mechanism claim, evidence that generalises it, and a testbed that makes it checkable | B alone overlaps with Zhang & Wang (NeurIPS 2026) and Xu et al. (expert replacement switches routing); positioning must be explicit |
| **C** (rescue / faithfulness / completeness measure different things) | Miller, Zhang & Nanda, NeuronEval, Shi, SAEBench's "no single score", Hanna's overlap vs faithfulness, Li & Subramani | evaluation as the object of study; tables of prior practice; meta-evaluation against a known answer | C as the whole paper competes with Miller (COLM 2024) and the MIB metric section; stronger as one section with the AND / OR + freezing explanation |

Reading across the table: the accepted papers that best match our material are **S-shaped papers with a B-type headline and a
mechanism section** (AxBench + Hanna + Pando). That argues for **S as the frame, B as the headline finding and Figure 1, C as
one section**, which is also what the team's Q1-Q4 already imply.

### 4c. Recommended skeleton (8 pages)

**Title templates** (pick one shape, then wordsmith):
- AxBench shape (name or topic + question + answer): "Attributing Mixture-of-Experts LLMs? Single-Point Methods Miss Expert Coalitions".
- Question shape (Kantamneni / Pando): "Do Attribution Methods Find the Experts That Matter? An Evaluation on Mixture-of-Experts LLMs".
- Claim shape (Miller / Arora): "Single-Point Attribution Misses Coalitions: Evaluating Circuit Discovery on Mixture-of-Experts Models".

**Abstract (~200 words)**: one-sentence problem (methods built and benchmarked on dense models; MoEs add a router and
discrete experts) -> what we ran, with counts (N methods, 10 models incl. dense siblings, 16 tasks, 3 units, 3 tests) -> three
verdicts (every method finds late experts; single-point methods miss early coalitions that IG over the inputs recovers, best
in ~25 / 31 MoE cells; the three tests disagree for structural reasons) -> one MoE-knowledge result -> one recommendation.

| § | Section | Pages | Content | Exemplar for the form |
|---|---|---|---|---|
| 1 | Introduction | 1.0 | problem; why MoEs are a good testbed (discrete units, all subsets patchable at early sites: the ground-truth argument); Q1-Q4 in bold; a "Findings" paragraph with 3-4 numbered bold claims; one-line "Recommendations"; Figure 1 on page 1 | Zhang & Nanda (Findings / Recommendations), Li & Subramani (bold numbered findings), InterpBench / Méloux (testbed argument) |
| 2 | Setup: methods, units, tests | 1.25 | Table 1 = methods x {single-point or path, what is frozen, cost in forward-equivalents, granularity}; the three tests as one small schematic (keep / remove / swap); held-out protocol in one paragraph; full definitions in the appendix | Miller Table 1 / Fig 2, MIB Fig 2 |
| 3 | Q1: Which method selects the units that matter? | 1.5 | scoreboard Table 2 (format below); cost-vs-quality frontier Fig 3; one bold takeaway per paragraph; late experts: all methods agree | AxBench Tables 1-3, MIB Table 2, AtP* Figs 1-2, SAEBench takeaways |
| 4 | Why single-point methods miss early sites: coalitions | 1.5 | all-subset Shapley reference; single patches sum to 2-19 % of the joint effect; IG tracks Shapley (multilinear extension), RelP and single patches do not; same miss in dense models; "exhaustive single patching is not a gold standard" (cite MIB's EActP paragraph and Zhang & Nanda's window remark as precedents) | Hanna 4.4 ("Why does EAP-IG work?"), Pando 4.3, AtP* failure modes |
| 5 | Q2: What does the router add? | 0.75 | one channel: effects carried by later route switches; decomposition panel; why it does not explain the whole miss | Zhang & Wang (error-source decomposition) |
| 6 | Q3: Why the three tests disagree | 0.75 | AND / OR structure x freezing the rest; one worked example scored by every test; check-mark or 2 x 2 table; "if you want X, use test Y" close; stance on a combined score | NeuronEval Table 2, Shi Table 2, Miller conclusion, SAEBench limitation |
| 7 | Q4: MoE knowledge, and reconciling with prior claims | 0.5 | L0E002 (upcycling); routing statistics vs causal importance; "Why RelP > IG did not transfer" (their model, their IG baseline) | Kantamneni section 5 |
| 8 | Related work, recommendations, limitations, conclusion | 0.75 | related work 0.4 (positioning against Xu et al., Zhang & Wang, Nguyen, Engmann et al., MIB); recommendations for practitioners as 4-5 one-line defaults with fallbacks; limitations 3 sentences (rest in appendix) | MIB section 5 (late, short), AtP* 5.4, SAEBench 3.5 |

**Figure 1 concept** (concept + result, Hanna / Pando kind). Left half: an MoE layer at the changed token with three experts
whose joint patch restores the answer while each single patch restores ~0 (a threshold / AND); arrows show what each method
sees: gradient or RelP at the clean point (flat, misses), single patches (sum ~ 2-19 % of the joint effect), IG along the
path (sees the joint effect), all-subset Shapley (the reference). Right half: the headline numbers, either (a) for each method
the share of the early-site joint effect it attributes (bars, MoE and dense models side by side), or (b) an AxBench-style plot
of every method on two axes (held-out rescue vs faithfulness, or vs cost), averaged over cells. Option (a) sells B; option
(b) sells S; (a) with a small inset of (b) does both.

**Scoreboard (Table 2) format.**
- Rows = methods grouped by family: exhaustive single patching, attribution patching (plain gradient), RelP, RelP + path,
  IG over the inputs (2 / 8 / 32 steps), IG over the activations, routing-statistics baseline, Random (matched K).
- Columns = models with a two-level header (MoE group, e.g. Qwen3-30B-A3B, Mixtral-8x7B, Mixtral-8x22B, OLMoE, LLaMA-MoE v2
  variants | dense group, e.g. Qwen3-4B, Mistral-7B, Llama-3.1-8B; use the final model set), then "wins / cells" and "cost
  (forward-equivalents)".
- Cell = mean over tasks of held-out rescue at K = 20 (or a log-weighted area over K, see `circuit_evaluation.md` 3.3); one
  scoreboard per test is too much for the main text: put rescue in Table 2, faithfulness and completeness as two columns of
  ranks or in a compact second table, full per-task grids in the appendix.
- **Bold = best; underline = not significantly worse than the best** (paired bootstrap over pairs or tasks); "-" = not run
  (OOM / intractable) with a footnote. Gray the reference rows (exhaustive patching, Random) so they read as anchors.

**Appendix plan** (unlimited): A method definitions and rules (incl. the half rule), B test definitions and baselines, C
per-task x per-model grids for all three tests, D the all-subset reference (enumeration, cost, checks), E router
decomposition details, F replication of Arora et al. on Llama-3.1-8B, G L0E002 dossier, H extended related work, I
limitations, J compute.

### 4d. Writing devices to borrow

1. **Page-1 figure that carries the verdict** (concept + result): Hanna et al. Fig 1; Pando Fig 1. Alternative, the
   scoreboard as a figure: AxBench Fig 1.
2. **Question in the title, answered in the conclusion's first sentence**: AxBench ("To answer the question in the title of
   this work: ...").
3. **"Findings" + "Recommendations for practice" paragraphs at the end of the intro**, mirrored by a closing
   recommendations section with defaults and fallbacks: Zhang & Nanda (sections 1 and 6).
4. **Bold one-sentence takeaway opening each result subsection**, or claim-headed run-in paragraphs: SAEBench section 4; Li &
   Subramani sections 4-5; MIB 4.7.
5. **Scoreboard conventions**: bold best + underline "no significant difference vs the best" (AxBench Table 1); a Random row
   and "-" for intractable cells (MIB Table 2); win rate against one reference method (AxBench Table 3).
6. **Exact patching as a contestant, not the referee**, with the reason it can lose (independence assumption): MIB 3.3; plus
   Hanna's portable moral ("measuring overlap is no substitute for measuring faithfulness") as the template for ours
   ("agreeing with single patches is no substitute for recovering the joint effect").
7. **Ground-truth testbed argument with a realism check**: InterpBench RQ3; Méloux's "small enough to allow a complete
   enumeration".
8. **"Everyone evaluates differently" table** of prior practice: Miller Table 2; NeuronEval Table 1.
9. **Cost curve with an oracle line and an order-of-magnitude-weighted scalar**: AtP* Figs 1-2; recommendation map by scale and
   budget: Zhang & Wang appendix Table 12.
10. **"Why didn't this work" reconciliation with a prior positive claim**, written in a non-polemical register ("a single
    rigorously evaluated datapoint"): Kantamneni et al. sections 5 and 7.
11. **Representative slice + "similar trends in Appendix X"**, and the explicit "metrics cannot be meaningfully combined into a
    single score" limitation (or its rebuttal): SAEBench sections 4 and 5.

## 5. Sources (all accessed 2026-12-07)

arXiv HTML: 2504.13151 (MIB), 2501.17148 (AxBench), 2503.09532 (SAEBench), 2502.16681 (Kantamneni et al.), 2309.16042 (Zhang &
Nanda), 2403.17806 (Hanna et al.), 2407.08734 (Miller et al.), 2407.14494 (InterpBench), 2403.00745 (AtP*), 2604.11061 (Pando),
2506.05774 (NeuronEval), 2605.08348 (Li & Subramani), 2410.13032 (Shi et al.), 2502.20914 (Méloux et al.), 2406.16778 (Edge
Pruning), 2601.22594 (Arora et al.), 2606.09899 (Zhang & Wang), 2403.19647 (Sparse Feature Circuits) — each at
https://arxiv.org/html/<id>. Venues: OpenReview search index (https://api2.openreview.net/notes/search), forum ids given per
paper (forum pages themselves blocked by a challenge); PMLR pages https://proceedings.mlr.press/v267/mueller25a.html and
https://proceedings.mlr.press/v267/oikarinen25a.html (via search results).
