# Exemplar papers for structure and writing: multi-model findings papers and "does it transfer to a new architecture" papers

Written 2026-12-07 by a research agent for the ICML 2027 paper plan (`docs/paper_storyline_icml2027.md` section 7). This file covers
**organisation and writing**, not findings. It does not repeat the literature review in `docs/lit/*.md`.

## How this was read, and status marks

- Sources: arXiv HTML (headings, every figure and table caption, abstract, introduction, conclusion and the named sections) plus the arXiv
  PDF (page of each section, page of the references, figure and table pages). Section-to-page maps came from a small script over the PDF
  text. They are accurate to about ±0.5 page. Page numbers refer to the arXiv PDF version named in each entry. Where that version is the
  submission version and not the camera-ready, the entry says so.
- Status marks: **[HTML sections read]** = all headings and captions, abstract, introduction, conclusion and the sections named in the entry
  were read. No paper was read word for word from start to end, so nothing is marked [full text read]. **[abstract only]** = only the abstract,
  the arXiv comment field or search-engine summaries were seen.
- **Reception.** The OpenReview API (`api2.openreview.net/notes?forum=...`) answers every request with HTTP 403 "ChallengeRequiredError":
  a bot check by OpenReview itself, not by our proxy. So **no reviewer scores or criticisms could be read for any paper.** Reception below is
  limited to decision and presentation type, taken from the arXiv comment field, the PDF header, or the conference's virtual-site URL as
  returned by web search. None of these is a review.
- Network note: arXiv was not reachable from this session at first. A personal environment "MOE" (allowed hosts: arxiv.org, openreview.net,
  api2.openreview.net, proceedings.neurips.cc, aclanthology.org) was created with the user's approval and this session moved onto it.

## 0. Summary

Main exemplars (top-venue, exemplary organisation), in order of usefulness to us:

| # | paper | venue | borrow |
|---|---|---|---|
| 1 | Sharma, Atkinson, Bau: Locating and Editing Factual Associations in Mamba | COLM 2024 | the transfer frame: "a qualified yes", catalogued mismatches, a section titled as a question, one matched dense control, and a closing claim that the *task*, not the architecture, induces the pattern |
| 2 | Arditi et al.: Refusal in LMs Is Mediated by a Single Direction | NeurIPS 2024 | claim title; Figure 1 shows **all 13 models** in one panel; finding-as-section-title; summary tables show "the largest model from each family" with full results in the appendix |
| 3 | Wang et al.: Towards Universality (Transformer vs Mamba) | ICLR 2025 | **baselines and skylines**: calibrate the cross-architecture gap against within-architecture variation; bold claim-sentences as paragraph heads; a named nuance ("Off-by-One motif") |
| 4 | Skean et al.: Layer by Layer | ICML 2025 oral | the ICML two-column density we need (6 figures, 0 tables, ~9 pp camera-ready); "Key Takeaway" box at the top of each section; Figure 1 averages 32 tasks on a **depth-percentage** axis so models of different depth share one plot |
| 5 | Gu et al.: When Attention Sink Emerges | ICLR 2025 spotlight | one section per factor, each ending in a numbered **Takeaways** box; related work moved entirely to the appendix ("We defer full discussions on related work to Appendix A") |

Further exemplars: Tigges et al. (NeurIPS 2024; contribution bullets that are bolded findings; consistency across scale as the result), Stolfo
et al. (NeurIPS 2024; footnote "main paper = two models, rest in the appendix"), Sun et al. (COLM 2024; a named phenomenon and a
"First / Second / Third / Last" abstract), Lad et al. (NeurIPS 2025; question-mark title, a hypothesis → signature table), Su et al. (ICLR
2026; MoE "Super Experts", progressively deeper (i)(ii)(iii) insights), Endy et al. (ACL 2025; universal vs architecture-specific triage,
relative-depth axis), Paulo et al. (AAAI 2025; "largely work out of the box", plus a new variant that uses the new architecture). Secondary
notes: Yang et al. (ACL 2024; RQ-keyed summary figure), Marks & Tegmark (COLM 2024), Engels et al. (ICLR 2025).

Recommended skeleton (details in 3d): Intro 1.0 p → Setup 1.25 p → four finding sections of ~1.1 p each, every one with a claim as its title,
one figure, and a two-line takeaway box at the end → a 0.5-p "MoE knowledge" box with a practitioner checklist → 0.5 p related work +
0.25 p limitations and conclusion; the extended related work goes in the appendix. Six figures, each tied to one finding. Every figure gets
an all-models panel (Arditi / Skean style) next to a running-example panel (one MoE and its dense sibling, Sharma / Stolfo style).

---

## 1. Kind 1: multi-model empirical-findings papers

### 1.1 Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda (2024). Refusal in Language Models Is Mediated by a Single Direction.

- **Venue:** NeurIPS 2024 main track; the virtual-site URL returned by search is a poster page (`neurips.cc/virtual/2024/poster/93566`).
  Links: arXiv 2406.11717; proceedings `proceedings.neurips.cc/paper_files/paper/2024/hash/f545448535dfde4f9786555403ab7c49-Abstract.html`.
  **[HTML sections read]** (arXiv v3 and the NeurIPS camera-ready PDF have the same layout).
- **Why relevant:** the standard example of one crisp claim shown on many open models (13 chat models, up to 72B). It shows how to state
  generality in one figure and then go deep on a few models.
- **Thesis / framing:** claim title (the finding is the title). Abstract formula: context (refusal is widespread, its mechanism poorly
  understood) → "we show that refusal is mediated by a one-dimensional subspace, across 13 popular open-source chat models up to 72B" →
  operational definition (erase → no refusal; add → refusal on harmless prompts) → application (white-box jailbreak) → mechanistic bonus
  (adversarial suffixes) → implication (brittleness of safety fine-tuning) → broader lesson ("model internals ... practical methods").
- **Structure (camera-ready, 10 pp main text + acknowledgements; references p12; appendix A–N to p40/47):** 1 Introduction (p1–2, with
  Fig. 1–2) ~1.7 p; 2 Methodology (background, datasets and models, direction extraction, interventions, evaluation) p3–4 ~2 p; **3 "Refusal
  is mediated by a single direction"** p5 ~1 p; 4 "A white-box jailbreak via weight orthogonalization" p6–7 ~2 p; 5 "Mechanistic analysis of
  adversarial suffixes" p8 ~1 p; 6 Related work p9 ~1 p (four bold run-in topics); 7 Discussion (with Limitations and Ethics) p10 ~0.5 p.
- **Figures / tables in the main text:** 6 figures, 3 tables. **Figure 1** = for every model, refusal score and safety score with and without
  ablating the direction (all 13 models in one panel), next to a qualitative example (prompt, generation without and with the intervention).
  Fig. 3 = the same for inducing refusal. Table 1 = model families, sizes, alignment type.
- **Findings numbered or boxed?** Neither. The findings are the section titles (§3, §4 and §5.1 "Adversarial suffixes suppress the
  refusal-mediating direction", §5.2 "... hijack the attention of important heads"). Captions open with the result ("Ablating the 'refusal
  direction' reduces refusal rates and elicits unsafe completions.").
- **Breadth handling:** aggregate first, then a subset. Figs. 1 and 3 cover all models. Table 3 caption: "We display the largest model from
  each model family. Full results are reported in §G.1." The mechanistic §5 uses one model (Qwen 1.8B Chat, per Appendix H). Appendix K holds
  qualitative examples per model.
- **Reception:** accepted; no reviews readable (OpenReview challenge).

### 1.2 Sun, Chen, Kolter, Liu (2024). Massive Activations in Large Language Models.

- **Venue:** COLM 2024 (arXiv comment: "First Conference on Language Modeling (COLM), 2024"). arXiv 2402.17762. **[HTML sections read]**.
  The arXiv layout has a ~12.5-page main text (references p13). It may not match the COLM camera-ready (not checked).
- **Why relevant:** a named phenomenon shown on many LLMs (and ViTs), with one striking illustration and an appendix gallery.
- **Thesis / framing:** a name ("We call them massive activations"). Abstract formula, worth copying: "We observe an empirical phenomenon ...
  We call them X. **First**, we demonstrate the widespread existence ... **Second**, we find their values largely stay constant ... and they
  function as indispensable bias terms. **Third**, these ... lead to the concentration of attention ... **Last**, we also study ... Vision
  Transformers."
- **Structure:** 1 Introduction p1–2; 2 Massive Activations (existence, properties, locations) p1–5; 3 Massive Activations Act as Biases p5–7;
  4 Effects on Attention p7–10; 5 Massive Activations in Vision Transformers p10–12; 6 Related Work p12; 7 Conclusion and Discussion p13.
  So: phenomenon → function → mechanism → generalisation, one section each.
- **Figures / tables:** about 14 figures and 5 tables in the main text, 45 figures in all. **Figure 1** = a 3-D plot of activation magnitudes
  (sequence × feature) for LLaMA2-7B, with the caption explaining which dimensions and tokens carry the massive activations.
- **Findings:** stated in the abstract and the introduction as First…Last, not boxed. Short bold run-in paragraphs ("Existence in LLMs.",
  "Properties.", "Why these layers and tokens?").
- **Breadth handling:** one model as the illustration (Fig. 1), two more in the main text (LLaMA2-13B, Mixtral-8x7B, Figs. 2–3), a quantitative
  table across models (Table 1: top-1, top-10 and median magnitudes for three LLMs). Appendix A has **one figure per further model** (Figs.
  15–25: 11 more checkpoints, including chat versions) and a per-layer panel for all models (Fig. 29).
- **Reception:** accepted; no reviews readable.

### 1.3 Gu, Pang, Du, Liu, Zhang, Du, Wang, Lin (2025). When Attention Sink Emerges in Language Models: An Empirical View.

- **Venue:** ICLR 2025 **Spotlight** (arXiv comment). arXiv 2410.10781; proceedings
  `proceedings.iclr.cc/paper_files/paper/2025/hash/f1b04face60081b689ba740d39ea8f37-Abstract-Conference.html`. **[HTML sections read]**
  (arXiv v2 = camera-ready header).
- **Why relevant:** the cleanest example of **one section per factor, each closing with a numbered takeaway box**. Also shows that a
  spotlight paper can put all related work in the appendix.
- **Thesis / framing:** "When ..." question-like title with the subtitle "An Empirical View". The introduction ends with a three-bullet
  "We have the following conclusions" list, written as findings.
- **Structure (10 pp; references p11):** 1 Introduction p1–2 (~1 p); 2 Preliminaries on LMs and attention sink p2–4 (~2 p); 3 Properties of
  attention sink in open-source LMs (first token acts as biases; metric; inputs; model families) p4–5; then four factor sections:
  4 optimization p5–6, 5 data distribution p6, 6 loss function p6–7, 7 model architecture (positional embedding, pre/post-norm, attention
  biases, attention operation) p7–10; 8 Future work p10. **No related-work section in the main text** ("We defer full discussions on related
  work to Appendix A").
- **Figures / tables:** 8 figures and 6 tables in the main text, 30 / 15 in all. **Figure 1** = an architecture and packing-strategy schematic
  (a setup figure, not a result). Figure 2 = the first result (one model, LLaMA3-8B Base).
- **Findings:** **boxed.** The arXiv HTML shows the takeaways inside a drawn box (an `ltx_picture` wrapper, which is how tcolorbox renders).
  Each factor section ends with "Takeaways: 1. … 2. …". Example: "1. Attention sink emerges after LMs are trained effectively. 2. Attention
  sink appears less obvious in LMs trained with small learning rates."
- **Breadth handling:** two layers of evidence. (i) Open-source LMs (LLaMA2 / LLaMA3 / OPT / Pythia / GPT-2 / Mistral) establish the
  phenomenon in §3 with compact tables (Table 1 left: input types; right: base vs chat). (ii) Controlled pre-training of ~60M LLaMA-style
  models isolates each factor in §4–7. The per-model figures for open models go to Appendix C.
- **Reception:** spotlight; no reviews readable.

### 1.4 Stolfo, Wu, Gurnee, Belinkov, Song, Sachan, Nanda (2024). Confidence Regulation Neurons in Language Models.

- **Venue:** NeurIPS 2024 (PDF header). arXiv 2406.16254. **[HTML sections read]**.
- **Why relevant:** a component-level finding shown on several model families. It has the clearest statement of the "representative models in
  the main text" policy.
- **Thesis / framing:** a noun-phrase title (it names the component class). Abstract: an unexplored question → two components → mechanism →
  case study.
- **Structure (9 pp main text; references p10):** 1 Introduction ~1 p (with Fig. 1); 2 Background ~0.5 p; 3 Entropy neurons p2–6 (identify;
  mechanism; null space; **3.4 "Universality across model families"**) ~3.5 p; 4 Token frequency neurons p6–7; 5 Examples of neuron activity
  p7–8; 6 Case study: Induction p8–9; 7 Related work p9 (~0.5 p); 8 Conclusion p10. Limitations are in Appendix A.
- **Figures / tables:** 5 figures in the main text, no tables. **Figure 1** = a scatter of the effect of mean-ablating each final-layer
  neuron on entropy vs the change in prediction, with the LayerNorm-dependent neurons highlighted. This one figure carries the paper's idea
  (large change in confidence, little change in prediction).
- **Findings:** a numbered contributions list "(1) … (2) …" in the introduction. Multi-panel figures (a)–(f) do the heavy lifting.
- **Breadth handling (borrowable footnote):** "In the main paper, we report detailed results for GPT-2 Small and LLaMA2 7B. Results for
  other models are provided in the Appendix." §3.4 then gives one sentence for the remaining models ("We repeat these analyses on GPT-2
  Medium, Pythia 410M and 1B, Phi 2, and Gemma 2B, obtaining overall consistent results (Appendix F)").
- **Reception:** accepted; no reviews readable.

### 1.5 Tigges, Hanna, Yu, Biderman (2024). LLM Circuit Analyses Are Consistent Across Training and Scale.

- **Venue:** NeurIPS 2024 (PDF header). arXiv 2407.10827. **[HTML sections read]**.
- **Why relevant:** a circuit-discovery study (EAP-IG circuits) across many models (Pythia 70M–2.8B at 154 checkpoints, plus 6.9B and 12B)
  and four tasks (IOI, Greater-Than, Gendered Pronouns, SVA). Its result is a **consistency ("it carries over") result**, which is close to our
  "methods mostly transfer".
- **Thesis / framing:** a claim title. The introduction opens with the gap ("most research ... studies models at one snapshot in time") and
  turns it into a question ("to what extent do those circuits hold as training continues?").
- **Structure (10 pp; references p11):** 1 Introduction ~0.7 p; 2 Methods (circuits, circuit finding, models, tasks) p1–4 ~2.5 p; 3 Circuit
  Formation (behaviour; component emergence) p4–6; 4 Algorithmic Stability and Generalizability in Post-Formation Circuits p6–9; 5 Graph-Level
  Circuit Analysis p9; 6 Discussion ("Implications for Interpretability Research", "Quantization Model of Neural Scaling", "Limitations and
  Future Work") p10; 7 Related Work p10–11.
- **Figures / tables:** 5 figures, no tables. **Figure 1** = task behaviour across models and training time for every task; caption = finding
  ("Across tasks and scales, model abilities tend to develop at the same number of tokens.").
- **Findings:** the contribution list is three **bold claims**, each followed by evidence: "Performance acquisition and functional component
  emergence are similar across scale: …", "Circuit algorithms often remain stable despite component-level fluctuations: …", "Graph-level
  circuit attributes vary across training but correlate with model size: …". Then a "Taken as a whole" sentence.
- **Breadth handling:** all models × tasks in Fig. 1 (grid); the deep algorithmic analysis on one model (Pythia-160m IOI, Figs. 3–4); a summary
  statistic for all models (EWMA Jaccard, Fig. 5); other circuit methods and sizes in Appendices B–C.
- **How they frame exceptions:** inside the claim ("despite component-level fluctuations"; "but we also observe exceptions: constituents can
  shift significantly even late in training"). Limitations are honest and specific (one model family; simple tasks).
- **Reception:** accepted; no reviews readable.

### 1.6 Skean, Arefin, Zhao, Patel, Naghiyev, LeCun, Shwartz-Ziv (2025). Layer by Layer: Uncovering Hidden Representations in Language Models.

- **Venue:** ICML 2025 **Oral** (ICML virtual oral page, found by search); PMLR v267 (`proceedings.mlr.press/v267/skean25a.html`).
  arXiv 2502.02013 v2 ("update for ICML2025 camera-ready"). **[HTML sections read]**.
- **Why relevant:** **an ICML-format exemplar**, two columns, which is our format. It packs many architectures (transformers, an SSM,
  encoders, vision) and 32 MTEB tasks into ~9 camera-ready pages with 6 figures and no tables.
- **Thesis / framing:** a "Name: description" title. The abstract sets conventional wisdom against the finding ("outputs ... typically rely on
  the final layers ... However, our analysis shows that intermediate layers can encode even richer representations").
- **Structure (refs p10):** 1 Introduction p1–2 (with Fig. 1; "A unified framework" bullets; "**Key findings and contributions**" bullets);
  2 Related Work p2–3 (four bold run-in topics); 3 A Unified Framework for Neural Representations p3–5 (metrics, theorems); 4 Empirical Results
  p5–8 (downstream tasks; architectural and scale differences; training progression; CoT fine-tuning); 5 Extreme Input Conditions p8;
  6 Comparison to Vision Transformers p8–9; 7 Discussion and Conclusion p9; Impact Statement.
- **Figures / tables:** 6 figures, 0 tables in the main text. **Figure 1** = the average score over 32 MTEB tasks for every layer, three
  architectures; caption title = finding ("Intermediate layers consistently outperform final layers on downstream tasks"); "The x-axis is the
  **depth percentage** of the layer, rather than the layer number which varies across models."
- **Findings:** **boxed.** Seven "Key Takeaway" boxes, one at the **start** of each (sub)section (e.g. "Key Takeaway: Intermediate layers of
  language models consistently outperform final layers across all architectures and tasks, challenging the conventional wisdom ..."). Bold
  run-in paragraph heads state observations ("Key observation.", "Intermediate Layers Undergo the Most Change.", "Early Layers Stabilize
  Quickly.").
- **Breadth handling:** aggregate over tasks in Fig. 1; one model (Pythia 410M) for metric-vs-performance correlations (Fig. 3) and training
  dynamics (Fig. 4); architecture differences in prose plus one figure; the rest in the appendix.
- **Architecture-general claim:** "This pattern is evident in both transformers and SSMs, suggesting a broad architecture-agnostic effect";
  "the training objective, rather than the data modality, is the key driver."
- **Reception:** oral; no reviews readable.

### 1.7 Lad, Lee, Gurnee, Tegmark (2025). The Remarkable Robustness of LLMs: Stages of Inference?

- **Venue:** NeurIPS 2025, listed as a poster (virtual-site URL from search). arXiv 2406.19384 (v3 = "Preprint. Under review.", i.e. the
  submission layout). **[HTML sections read]**.
- **Why relevant:** a multi-family study (Pythia, GPT-2, Qwen 2.5, LLaMA 3.2, Phi; 124M–6.9B, per the abstract and search summary). It turns
  scattered evidence into a named framework with a summary table, and uses a **question-mark title** to signal a hypothesis.
- **Thesis / framing:** a claim followed by "?". The abstract gives the surprising number first ("models retain 72–95% of their original top-1
  prediction accuracy without any fine-tuning"), then the non-uniformity, then the four-stage hypothesis numbered (1)–(4) inline.
- **Structure (9 pp; refs p10):** 1 Introduction p1–3 (~2 p, including Fig. 1 and **Table 1 "Our Hypothesis: Universal Inference Stages"**:
  stage, name, function, observable signatures); 2 Experimental Protocol p3 (~0.5 p, Table 2 architectures); 3 Robustness p3–4; 4 Stages of
  Inference Hypothesis, one subsection per stage (4.1 Detokenization … 4.4 Residual Sharpening) p4–8; 5 Related Work p8–9; 6 Concluding
  Remarks p9.
- **Figures / tables:** about 6 figures and 2 tables in the main text. **Figure 1** = "Statistical signatures of universal stages of inference
  across three model families": four signature curves per family over depth.
- **Breadth handling:** one summary figure across families, then one subsection per stage with evidence pooled across models; per-model
  benchmark tables and extra analyses in Appendix A.1–A.11.
- **Reception:** accepted; no reviews readable.

### 1.8 Su, Li, Zhang, Ye, Xue, Qian, Xie, Wong, Yuan (2026). Unveiling Super Experts in Mixture-of-Experts Large Language Models.

- **Venue:** ICLR 2026 (PDF header "Published as a conference paper at ICLR 2026"; virtual-site poster page). arXiv 2507.23279 v3.
  **[HTML sections read]**. Possible overlap with the MoE-exemplar agent's file (`paper_exemplars_moe.md`).
- **Why relevant:** a recent top-venue MoE findings paper across several MoE families (Qwen3-30B-A3B and Base, DeepSeek-V2-Lite and Chat,
  Mixtral-8x7B and Instruct, DeepSeek-R1). Its subject (rare decisive experts) is close to our Mixtral layer-0 expert.
- **Thesis / framing:** a named discovery ("We refer to these experts as Super Experts"). The introduction poses a direct question in italics
  ("Is there a small subset of distinct experts that plays an exceptionally critical role ...?"). The abstract promises "progressively deeper
  insights" and numbers them (i) characterisation, (ii) importance, (iii) why (attention sinks).
- **Structure (9 pp; refs p10):** 1 Introduction p1–3 (~2 p; with a section-by-section preview); 2 Preliminaries on MoE LLMs p3; 3 Super
  Experts: Discovery and Localization p3–6; 4 The Importance of Super Experts p6–7; 5 Understanding the Impact of Super Experts Compression
  p7–9 (5.1 "Super Experts as the Origin of Systematic Outliers in MoE LLMs", 5.2 "Super Experts Compression Disrupts Attention Sinks");
  6 Related Work p9 (narrow: expert-level compression; outliers in Appendix B); 7 Conclusion; ethics, reproducibility and LLM-use statements.
- **Figures / tables:** about 9 figures and 5 tables in the main text. **Figure 1** = one striking result: perplexity when pruning three Super
  Experts vs random experts in Qwen3-30B-A3B.
- **Breadth handling:** a mechanism figure on one model (Fig. 3, Qwen3); one heat-map panel per model in a single figure (Fig. 5 (a)–(f), six
  checkpoints); a table listing each model's Super Experts (Table 2); per-task tables split into non-reasoning and reasoning models.
- **Reception:** accepted; no reviews readable.

### 1.9 Secondary findings exemplars (shorter notes)

- **Yang, Gribovskaya, Kassner, Geva, Riedel (2024). Do Large Language Models Latently Perform Multi-Hop Reasoning?** ACL 2024 (arXiv
  comment). arXiv 2402.16837. **[HTML sections read]**. Question title. The method is split into two hops, one section per hop (§5 first hop,
  §6 second hop, §7 both together). **Figure 3 is an RQ-keyed summary figure:** its panels are labelled "RQ1 entity substitution result
  (§5)", "RQ2 result (§6)", "RQ1&2 … (§7)", across LLaMA-2 7B / 13B / 70B. One figure lets a reader see every answer and where it is argued.
  Figure 1 is a schematic of the two hops with the running example ("The mother of the singer of 'Superstition' is").
- **Marks & Tegmark (2024). The Geometry of Truth.** COLM 2024 (PDF header). arXiv 2310.06824. **[HTML sections read]** (headings, captions,
  introduction). Findings as introduction bullets ("Evidence that linear representations of truth emerge with scale …"). Representative model
  in the main text (LLaMA-2-13B for patching and PCA), the largest model for the eye-catching Figure 1 (PCA of LLaMA-2-70B), full patching and
  generalisation results in Appendices B and D. Related work is a subsection of the introduction (§1.1).
- **Engels, Michaud, Liao, Gurnee, Tegmark (2025). Not All Language Model Features Are One-Dimensionally Linear.** ICLR 2025 (PDF header).
  arXiv 2405.14860. **[HTML sections read]** (headings, captions). A negative-of-folklore claim title. Structure built on **formal
  definitions** (Definition 1–3, Hypotheses 1–2 with "changes underlined") before the experiments. Figure 1 = circular representations
  (days, months, years) in GPT-2-small. Useful only for the device of stating the folklore as a hypothesis and then the refined hypothesis
  next to it.
- **Gurnee et al. (2024). Universal Neurons in GPT2 Language Models.** TMLR 2024 (per search). arXiv 2401.12181. **[abstract only]**. Not
  dissected (journal, not a conference format).

---

## 2. Kind 2: "does a dense-transformer technique transfer to a new architecture" papers

### 2.1 Sen Sharma, Atkinson, Bau (2024). Locating and Editing Factual Associations in Mamba.

- **Venue:** COLM 2024 (PDF header "Published as a conference paper at COLM 2024"). arXiv 2404.03646. **[HTML sections read]** (abstract,
  introduction, §6, discussion, every caption).
- **Why relevant:** **the closest structural template for our situation.** The paper takes an established dense-transformer toolbox
  (activation patching / causal tracing, ROME, linear relational embeddings, attention knockout), applies each tool to a new architecture,
  reports "mostly yes, with one tool that does not transfer cleanly", and explains why.
- **Thesis / framing:** a descriptive title (the dense paper's title with "in Mamba"). The introduction raises the paper to a field-level
  methodological question: "Our paper is a case study confronting a key methodological challenge that broadly faces interpretability
  researchers: as state-of-the-art neural network architectures evolve, we must ask, can the detailed analytical methods and tools developed
  for one neural architecture ... be generalized and applied to a different neural architecture ...? In this paper we are able to answer the
  question with **a qualified 'yes'** ... We also discuss **mismatches** ...". The abstract lists "four lines of experiments" as First…Finally
  and closes with "despite significant differences in architectural approach, when it comes to factual recall, the two architectures share
  many similarities."
- **Structure (COLM, ~9.5 pp main text; refs p11):** 1 Introduction p1–2 (~1 p); 2 Background on Mamba p2–3 (~1 p; Fig. 1 = MambaBlock
  diagram); one section per transferred tool: 3 Locating Key States for Factual Recall (activation patching) p3–5; 4 Editing Facts With ROME
  p5–7; 5 Linearity of Relation Embedding p7–8; **6 "Attention Knock-out in Mamba?"** (the section title is a question; this is the tool that
  transfers only partly) p8–10; 7 Related Works p10; 8 Discussion p10; Ethics; Reproducibility.
- **Figures / tables:** 8 figures, no tables. Figure 1 = architecture diagram (setup). Result figures put Mamba and the dense control side by
  side where it matters (Fig. 6: ROME by layer, (a) Mamba-2.8b, (b) Pythia-2.8b).
- **Breadth handling:** one matched pair (Mamba-2.8b, "the largest available LM in Mamba family", vs similarly sized Pythia-2.8b); the dense
  model's counterpart analyses are in Appendices D–E, so the main text stays on the new architecture.
- **How "mostly transfers" becomes the contribution:** (1) a field-level question; (2) the qualified yes; (3) one section per tool, the failure
  case titled as a question and explained by the architecture (Conv + SSM make cutting a single edge hard, so they mean-ablate instead, "not as
  surgical", with caveats); (4) a **closing explanation that moves the cause from the architecture to the task**: "the autoregressive language
  modeling task itself induces a pattern of localized factual recall that is independent of modeling architecture ... We hypothesize that other
  future autoregressive LMs architectures should expect to see similar locality". (5) An optimistic, practical last line ("many of the tools ...
  can be adapted to work with Mamba").
- **Reception:** accepted; no reviews readable.

### 2.2 Wang, Ge, Shu, Tang, Zhou, He, Qiu (2025). Towards Universality: Studying Mechanistic Similarity Across Language Model Architectures.

- **Venue:** ICLR 2025 (proceedings `proceedings.iclr.cc/paper_files/paper/2025/hash/e3c3473812173643147170188ef2b141-Abstract-Conference.html`;
  virtual-site poster page). arXiv 2410.06672 v2 = the submission layout ("Preprint. Under Review."). **[HTML sections read]**.
- **Why relevant:** a cross-architecture similarity study (Pythia-160M vs Mamba-130M, same tokenizer and data; RWKV in Appendix D). It
  introduces a **calibration device** that makes "similar but not identical" a measured quantity.
- **Thesis / framing:** a "Name: description" title. The introduction poses one question in italics ("Will mechanistic findings in one model
  transfer to others?") and explains why the answer matters ("how much of their current understanding will be of use in the future"). It lists
  four axes of universality (training, size, architecture, modality) and picks one. It sets expectations: the answer "lies somewhere in the
  middle of the spectrum".
- **Structure (10 pp; refs p11):** 1 Introduction p1–2; 2 Related Work p2–3 (four subsections); 3 Preliminaries (models; "A Brief Mathematical
  Framework of Mamba Circuits"; SAEs) p3–4; 4 Cross-Architecture Universality with Feature Similarity p4–7 (4.3 **Baselines and Skylines**,
  4.4 Results, 4.5 Depth Specialization); 5 A Complexity-Based Interpretation of Similarity Difference p7–9; 6 Zooming Out to Induction Circuit
  Universality p9–10 (6.2 "Mamba and Transformer Implement The Same Induction Algorithm", 6.3 "Local Convolution of Mamba Prefers
  Off-by-One"); 7 Conclusion and Limitation p10–11.
- **Figures / tables:** 7 figures, no tables in the main text. Figure 1 = MambaBlock diagram. Figure 3 = distributions for the main experiment
  next to the neuron baseline and two skylines.
- **Findings:** **bold claim-sentences as paragraph heads**, e.g. "SAE Similarity Significantly Outperforms Neuron Baseline.",
  "Cross-Architecture Similarity Slightly Falls Short of Skylines.", "Higher MPPC pairs are mostly simple features.", "Layer 17 SSM States Are
  Key in Induction." Subsection titles are also claims (6.2, 6.3).
- **The baseline / skyline device (borrow):** a floor (the neuron basis, where cross-architecture comparison "does not make intuitive sense")
  and two ceilings (same architecture with another model seed; same model with another SAE seed). The cross-architecture result is reported
  between them ("an average of 0.74, compared to 0.76 for model seed variant and 0.81 for SAE seed variant"). The per-feature difference to the
  seed skyline is defined as "the marginal effect of architectural changes".
- **How "mostly similar" becomes the contribution:** a quantified gap against within-architecture variation, an explanation of the residual
  (feature complexity), and one **named nuance** (the Off-by-One motif) that gives the reader a memorable architecture-specific difference.
- **Reception:** accepted; no reviews readable.

### 2.3 Endy, Grosbard, Ran-Milo, Slutzky, Tshuva, Giryes (2025). Mamba Knockout for Unraveling Factual Information Flow.

- **Venue:** ACL 2025 (arXiv comment "Accepted to ACL 2025"). Secondary venue for our purpose. arXiv 2505.24244. **[HTML sections read]**.
- **Why relevant:** a many-model transfer study (Mamba-1 at three sizes, Mamba-2, Falcon-Mamba, GPT-2 at several sizes, then Llama 3 and
  Mistral as extra transformer controls). Two devices we can use directly: an explicit **universal vs architecture-specific triage**, and a
  **relative-depth x-axis**.
- **Framing:** the abstract ends: "some phenomena vary between Mamba models and Transformer-based models, while others appear universally across
  all models inspected—**hinting that these may be inherent to LLMs in general**." §4.3 "Architecture Consistency" tests whether a pattern is an
  architecture effect by adding sizes and extra transformer families.
- **Structure (8 pp main + limitations; refs p10):** 1 Introduction; 2 Related Work (extended version in Appendix A); 3 Methodology (attention
  knockout; SSMs; hidden attention of Mamba-1; implicit linear attention of Mamba-2; a new "feature knockout") p2–4; 4 Experiments (datasets;
  information flow to the last token; architecture consistency; feature knockout; case studies; window size) p4–7; 5 Conclusion; 6 Limitations.
- **Figures:** about 10 small figures in the main text, no tables. **Figure 1** overlays all models on one axis: "The x-axis represents the
  relative depth of the first layer within the 9-layer attention knockout window"; four panels (subject, relation, last token, first token). The
  caption gives the reading: "Notice that subject token knockout yields a consistent performance drop across models ... In contrast, knockouts
  of other tokens produce less robust and more variable outcomes."
- **Constructive add-on:** "feature knockout", which uses SSM structure the dense tool cannot (compare our exact all-subset references, which
  only discrete experts make tractable).

### 2.4 Paulo, Marshall, Belrose (2025). Do Transformer Interpretability Methods Transfer to RNNs?

- **Venue:** AAAI 2025 (AAAI proceedings vol. 39 no. 26, DOI 10.1609/aaai.v39i26.34969, per search; arXiv title "Does Transformer
  Interpretability Transfer to RNNs?"). Secondary venue. arXiv 2404.05971 v1 (preprint layout). **[HTML sections read]**.
- **Why relevant:** a **method-by-method transfer test** (contrastive activation addition, tuned lens, probes on "quirky" models) on Mamba and
  RWKV, each against a similar-size transformer. Its structure matches a "test N methods on a new architecture" paper.
- **Framing:** a question title. Abstract: motivation (RNNs now match transformers) → "we examine if selected interpretability methods
  originally designed for transformer language models will transfer" → "Our results show that **most of these techniques are effective** when
  applied to RNNs, and we show that it is possible to **improve some of them by taking advantage of RNNs' compressed state**." The introduction
  lists the three reproduced findings as a numbered list with one sentence each on what the original paper found.
- **Structure (~8 pp preprint; refs p9):** 1 Introduction; 2 Architectures (Mamba, RWKV; Figs. 1–2 = block diagrams); one section per method,
  each with "Methodology" and "Results" subsections: 3 Contrastive activation addition (with 3.3 a new "Steering with the state") p1–5; 4 Tuned
  lens p5–7; 5 "Quirky" models p7–9; 6 Conclusion p9.
- **Figures / tables:** about 8 figures and 2 tables in the main text. Result figures pair an RNN with a transformer of similar size (Fig. 3
  Mamba 2.8b vs BTLM 3b; Fig. 4 RWKV-v5 vs Llama 2). Captions state the comparison ("We observe a somewhat smaller steering response on Mamba
  ... than on BTLM ...").
- **How "mostly transfers" is told:** the conclusion: "the interpretability tools we examined largely work 'out-of-the-box' for state-of-the-art
  RNN architectures, and ... the performance recovered is **similar, but not identical**, to that of transformers." Plus a new variant that only
  the new architecture allows (state steering), so the paper has a constructive contribution. A limitation names what was not tested
  (mechanistic / circuit tools), which is exactly the gap our paper fills for MoEs.

### 2.5 Other transfer papers seen (not dissected)

- Kong, Lee, Jo. **Mechanism Shift During Post-training from Autoregressive to Masked Diffusion Language Models** (arXiv 2601.14758; arXiv
  comment: accepted at EMNLP 2026). **[abstract only]**. Circuit comparison of autoregressive models with their diffusion-post-trained versions.
- Wang et al. **DLM-Scope** (arXiv 2602.05859; SAEs for diffusion LMs; no venue in the arXiv comment). **[abstract only]**.
- Ensign & Garriga-Alonso. **Investigating the Indirect Object Identification circuit in Mamba** (arXiv 2407.14008; no venue in the arXiv
  comment). **[abstract only]**.
- No ICML / NeurIPS / ICLR 2025–2026 paper that tests circuit-discovery or attribution methods on MoE, hybrid or diffusion LMs was found by
  search. NeurIPS 2026 schedule titles ("Cross-Model Circuit Discovery", "DifFRACT …") appeared in search results, but they are titles only and
  their content and status were not verified.

---

## 3. Cross-paper table

| paper | venue | title type | models / tasks | main-text figs / tables | Figure 1 | findings device | related work |
|---|---|---|---|---|---|---|---|
| Arditi | NeurIPS 24 | claim | 13 chat models; 1 behaviour | 6 / 3 | all models, one bar panel + example | finding = section title | §6, before discussion |
| Sun | COLM 24 | name | ~14 LLMs + ViTs | ~14 / 5 (arXiv) | one model, 3-D magnitude plot | First/Second/Third/Last abstract | §6, end |
| Gu | ICLR 25 spot. | "When …: An Empirical View" | ~6 open families + own 60M runs | 8 / 6 | setup schematic | **Takeaways box at section end** | appendix only |
| Stolfo | NeurIPS 24 | noun phrase | 7 models; 1 case study | 5 / 0 | one scatter carrying the idea | numbered contributions | §7, end |
| Tigges | NeurIPS 24 | claim | Pythia 70M–12B × 154 ckpts; 4 tasks | 5 / 0 | all models × tasks grid | **bold-claim contribution bullets** | §7, end |
| Skean | ICML 25 oral | "Name: description" | 3+ architectures; 32 tasks | 6 / 0 | task-averaged curve, **depth %** axis | **Key Takeaway box at section start** | §2, front |
| Lad | NeurIPS 25 | claim + "?" | 5 families, 124M–6.9B | ~6 / 2 | signatures across 3 families | hypothesis → signature **table** | §5, end |
| Su | ICLR 26 | name | ~7 MoE checkpoints | ~9 / 5 | single striking result | (i)(ii)(iii) progressive insights | §6 narrow + appendix |
| Sharma | COLM 24 | descriptive | 1 pair (Mamba vs Pythia) | 8 / 0 | architecture diagram | **"qualified yes"; question as a section title** | §7, end |
| Wang | ICLR 25 | "Name: description" | 1 pair + RWKV (app.) | 7 / 0 | architecture diagram | **baselines / skylines**; bold claim paragraph heads | §2, front |
| Endy | ACL 25 | descriptive | ~10 models, 2 families + controls | ~10 / 0 | all models, **relative depth** | universal vs specific triage | §2 + appendix |
| Paulo | AAAI 25 | question | 2 RNNs + 2 transformers; 3 methods | ~8 / 2 | architecture diagram | method-per-section, "similar but not identical" | none in main text |
| Yang | ACL 24 | question | LLaMA-2 7/13/70B | — | method schematic | **RQ-keyed summary figure** | §2, front |

---

## 4. Synthesis

### (a) Patterns for compressing a large grid of results

1. **Aggregate first, depth second.** Arditi (Fig. 1: 13 models), Tigges (Fig. 1: all models × tasks), Skean (Fig. 1: 32 tasks averaged) and Lad
   (Fig. 1: three families) establish generality in the first figure. Then they go deep on one or two models (Arditi §5 on one model; Tigges
   Pythia-160m; Skean Pythia 410M). No exemplar shows the full grid in the main text. The grid always goes to the appendix, often one figure or
   table per model (Sun Figs. 15–25; Arditi §G; Gu App. C; Stolfo App. F–G).
2. **State the representative-model policy explicitly, once.** Stolfo's footnote ("In the main paper, we report detailed results for GPT-2 Small
   and LLaMA2 7B. Results for other models are provided in the Appendix.") and Arditi's caption ("We display the largest model from each model
   family. Full results are reported in §G.1."). Reviewers then do not ask where the other models went.
3. **One matched control instead of many.** Sharma uses one new-architecture model and one similar-size dense model; Wang uses one pair (plus
   RWKV in the appendix); Paulo pairs each RNN with a similar-size transformer. Our dense siblings (Mistral-7B ↔ Mixtral-8x7B; Qwen3-4B ↔
   Qwen3-30B-A3B; Llama-3-8B-Instruct ↔ LLaMA-MoE v2; Llama-3.1-8B as the Arora et al. model) fit this device exactly: show each finding on one pair, and give the full model list in an
   aggregate panel.
4. **Normalise depth so models share an axis.** Skean ("depth percentage of the layer, rather than the layer number which varies across models")
   and Endy ("relative depth") overlay models of different depth. For us (16 to 56 layers across ten models), every layer-profile figure (where
   the effect sits; RelP vs exact vs IG) should use relative depth, with layer 0 kept as its own tick because the early site is layer 0–2.
5. **One section per finding (or per factor), titled as the claim.** Arditi, Su, Wang (§6.2) and Tigges' bullets make the finding the heading. Gu
   uses one section per factor (optimization, data, loss, architecture), each ending in takeaways. Sharma and Paulo use one section per
   transferred tool. A reader who skims headings and boxes gets the whole paper.
6. **Main-text budgets in practice:** 5–9 figures and 0–6 tables in 8–10 one-column pages (NeurIPS / ICLR / COLM). Skean shows 6 figures and no
   tables in an ICML two-column camera-ready. The coordinator's plan (6 figures + 2 tables in 8 ICML pages) is at the dense end but within the
   observed range. Tables in these papers are small (model lists, a hypothesis table, a per-family summary). Large scoreboards are figures
   (dot or strip plots), not tables.
7. **Related work is short or moved.** Gu (spotlight) and Paulo have none in the main text; Endy and Su keep a short one with an extended version
   in the appendix; the rest spend ≤ 1 page, usually just before the discussion. With 8 pages, 0.5 p in the main text plus an appendix version is
   enough.

### (b) How transfer papers make "mostly transfers" a positive contribution

1. **Raise the question to field level before answering it.** Sharma: "a key methodological challenge that broadly faces interpretability
   researchers: as ... architectures evolve ... can the ... tools developed for one neural architecture ... be generalized". Wang: "Will
   mechanistic findings in one model transfer to others? The answer ... may tell interpretability researchers how much of their current
   understanding will be of use in the future." A "yes, mostly" then answers a question the community cares about. It is not a non-result.
2. **Pre-commit to a nuanced answer.** Wang: the answer "lies somewhere in the middle of the spectrum". Sharma: "a qualified 'yes'". Paulo:
   "similar, but not identical". The reader expects exceptions, and the exceptions become the interesting part.
3. **Give the exceptions their own section, explained mechanistically.** Sharma §6 "Attention Knock-out in Mamba?" (the tool cannot cut one
   edge because of Conv + SSM); Wang §6.3 (Off-by-One, caused by the local convolution); Endy (architecture-specific token reliance). The
   exception is tied to a named architectural feature. This matches our "router channel": one MoE-specific mechanism (later routing switches)
   that frozen-router methods hide.
4. **Calibrate the gap against within-architecture variation.** Wang's baselines and skylines turn "similar" into "0.74 vs a seed ceiling of
   0.76". For us, the **dense siblings are the skyline**: if RelP misses the early site in dense Llama-3.1-8B / Mistral-7B / Qwen3-4B by a
   similar margin, the MoE-specific part is the difference. That is our finding (3) said in Wang's language ("the marginal effect of the
   architecture").
5. **Move the cause from the architecture to the task or objective.** Sharma: "the autoregressive language modeling task itself induces a pattern
   ... independent of modeling architecture"; Skean: "the training objective, rather than the data modality, is the key driver"; Endy: "inherent
   to LLMs in general". Our parallel: the early-site miss is a property of **coalition effects plus single-point linearisation**, not of routing.
   This is the S+B spine.
6. **Add something only the new architecture allows.** Paulo: state steering; Endy: feature knockout; Wang: SAE matching across bases. Ours:
   discrete, sparse experts make exhaustive single-unit patching and exact all-subset (Shapley) references tractable (the "MoE as testbed"
   argument), plus the cheap repair (2-step input IG).
7. **End on practical optimism.** Sharma: "many of the tools ... can be adapted to work with Mamba". Paulo: "largely work out-of-the-box". Our
   equivalent is a practitioner checklist: which method at which cost, which test for which claim.

### (c) Which of our storylines these shapes support

- **S+B (coordinator's recommendation) is the best supported.** The transfer papers (Sharma COLM, Wang ICLR, Paulo AAAI, Endy ACL) show that "a
  dense toolbox on a new architecture: qualified yes + explained mismatch + a new tool" is publishable when the paper (i) frames it as a
  field-level question, (ii) explains the mismatch, and (iii) relocates the cause. The findings papers show that a named mechanism and claim
  titles (Arditi, Tigges, Sun, Su) give such a study a memorable centre. "Coalitions" can play the role of "massive activations" or "super
  experts" as a name.
- **B (insight-first) is supported only if generality is shown broadly.** Arditi needed 13 models for "a single direction"; Skean needed 32 tasks
  and several architectures. Our coalition evidence (Shapley at the early site, SVA, a subset of models) is narrower, so B as the frame invites
  "show it on more models and tasks". This agrees with the coordinator's assessment.
- **S as four parallel RQs** resembles Yang (RQ1 / RQ2) and Paulo (one section per method). Both are fine papers, but the reader gets several
  "mostly, except" answers without a centre. Yang shows how to keep RQs readable (an RQ-keyed summary figure). Our S+B can keep Sarah's question
  order as section order and still have one spine.
- **C (evaluation methodology)** is not represented in this slice (see the benchmark / reviewer files).
- **Title shapes.** Claim titles dominate the multi-model findings papers (Arditi, Tigges, Engels). "Name: description" is the second shape
  (Skean, Wang, Gu's subtitle). Question titles appear in the transfer and RQ papers (Paulo, Yang; Lad's "?"). For S+B the evidence favours a
  claim with a descriptive subtitle, as the coordinator proposed ("Coalitions, Not Routers: What Attribution Methods Miss in Mixture-of-Experts
  Language Models"). If the team wants to stay neutral, the safe fallback is the Paulo / Sharma shape ("Do Circuit-Discovery Methods Transfer to
  Mixture-of-Experts LLMs?"), with the qualified answer in the abstract's first result sentence.

### (d) Recommended main-text skeleton (8 ICML pages)

This agrees with the coordinator's section 4 outline and adds the devices above.

| § | title (claim-shaped) | pages | main-text item | devices |
|---|---|---|---|---|
| 1 | Introduction | 1.0 | **Fig. 1** | Sharma's field-level question ("as architectures move to sparse experts, do tools validated on dense models still find the right units?") and qualified-yes answer in paragraph 2; Tigges-style contributions as **bold findings**, each pointing to its section; one-line representative-model policy (Stolfo) |
| 2 | Setup: units, methods, tests | 1.25 | **Table 1** (method × router treatment × cost × granularity); 2 × 2 test inset | Wang-style "baselines and skylines" stated here: random sets = floor, exhaustive / all-subset patching = reference, dense siblings = architecture skyline |
| 3 | Finding 1. Attribution methods agree on the experts that write the answer and diverge at early sites | 1.1 | **Fig. 2** scoreboard | Arditi aggregate: every model and test in one panel (dots per method, MoE and dense panels); caption title = finding; takeaway box |
| 4 | Finding 2. Early sites are coalition games that single-point methods cannot see | 1.25 | **Fig. 3** where the effect sits (relative depth; exact vs RelP vs IG; MoE and dense overlaid) and **Fig. 4** coalition (threshold profile, Shapley vs method scores, top-3 sets) | Skean / Endy relative-depth axis; name the phenomenon once (Sun / Su) and use the name throughout; takeaway box |
| 5 | Finding 3. The router adds one channel; the main failure is shared with dense models | 1.0 | **Fig. 5** error decomposition per model with the dense siblings as the skyline (+ routing frequency vs causal effect) | Wang's "marginal effect of architecture"; Sharma's relocation of the cause ("a property of coalition effects and linearisation, not of routing"); takeaway box |
| 6 | Finding 4. The three tests disagree by design | 1.0 | **Fig. 6** single-unit anatomy, units needed per test, rescue vs keep | Gu-style numbered takeaways (what to report: H on log K, size as a share of active units) |
| 7 | What this means for MoE interpretability | 0.6 | **Table 2** (cheap options: cost vs quality) + a boxed case "a coalition of one: Mixtral's layer-0 noun-number expert" | Su-style named case; routing statistics ≠ causal importance in two sentences; the Arora et al. reproduction in one neutral sentence pointing to the appendix |
| 8 | Related work · limitations · conclusion | 0.8 | — | Gu / Endy: compact here, extended in the appendix; Sharma-style closing hypothesis and practical last line |

Totals: 8.0 pages, 6 figures, 2 tables. The figures, one finding each:

1. **Fig. 1 (thesis).** Left: an MoE layer with the three unit types. Middle: a late answer-writing expert (all methods agree) vs an early coalition
   (threshold curve; single patches and RelP see the empty corner, input IG integrates along the path). Right: a one-row scoreboard strip for all ten
   models (the Arditi move of showing every model in the first figure).
2. **Fig. 2 (Finding 1, transfer).** Method × model dots (area over log K) for rescue / faithfulness / completeness, MoE and dense in separate panels,
   random floor drawn. Caption title: "Input-path IG is the best selector across 10 models and 16 tasks."
3. **Fig. 3 (Finding 1b, where).** Share of the effect by relative depth, exact vs RelP vs IG, a running-example MoE and its dense sibling overlaid
   (Sharma pair), small multiples for the remaining models in the appendix. Caption title: "Single-point methods miss the early site, in MoE and dense
   models alike."
4. **Fig. 4 (Finding 2, coalition).** Threshold profiles in three model kinds; Shapley vs method scores; value of top-3 sets.
5. **Fig. 5 (Finding 3, router).** Stacked bars of RelP's early-site error by cause (later routing switches / routing weights / linearisation / half
   rule) per model, with the dense siblings as the reference bars; an inset with routing frequency vs exact effect.
6. **Fig. 6 (Finding 4, tests).** Single-unit anatomy (swap vs mean ablation), units needed for 50 % under each test, rescue vs keep.

Abstract formula (Sun + Su + Sharma): context (methods validated on dense; models moving to MoE) → the question → the evidence base in one
sentence (models, tasks, granularities, references only MoEs make tractable) → "**We find a qualified yes:**" (i) agreement on late writers;
(ii) the early-site coalition miss and who tracks it; (iii) the router's one channel, with the miss also in dense models; (iv) why the tests
disagree → practical recommendation (2-step IG at ~3 RelP passes).

### (e) Borrowable writing devices

1. **Takeaway box per finding section.** Gu (end of section, numbered "Takeaways: 1. … 2. …") or Skean (a "Key Takeaway" box at the start of each
   section). For an 8-page ICML paper, one or two lines at the end of each finding section (Gu) cost ~3 lines each and give skimmers the paper.
2. **Finding as section title.** Arditi §3 "Refusal is mediated by a single direction"; Wang §6.2 "Mamba and Transformer Implement The Same
   Induction Algorithm"; Su §5.1–5.2.
3. **Bold claim sentences as paragraph heads.** Wang ("SAE Similarity Significantly Outperforms Neuron Baseline.", "Cross-Architecture
   Similarity Slightly Falls Short of Skylines."); Skean ("Intermediate Layers Undergo the Most Change."). These replace sub-subsections and save
   vertical space in two-column ICML.
4. **Caption title = the finding.** Arditi Fig. 1 ("Ablating the 'refusal direction' reduces refusal rates and elicits unsafe completions."),
   Skean Fig. 1, Tigges Fig. 1, and Endy's "Notice that …" sentence pointing at the pattern to see.
5. **Contributions as bold findings with section pointers.** Tigges ("**Circuit algorithms often remain stable despite component-level
   fluctuations:** …"), Skean ("Key findings and contributions"), Yang's RQ labels.
6. **Representative-model sentence and "largest per family" tables.** Stolfo's footnote; Arditi's Table 3 caption. One sentence spares many
   reviewer questions.
7. **Baselines and skylines.** Wang §4.3: a floor and within-architecture ceilings, with the cross-architecture number placed between them. For us:
   random floor, exhaustive / Shapley reference, dense-sibling skyline.
8. **"Qualified yes" plus a question-titled exception section.** Sharma's introduction ("we are able to answer the question with a qualified
   'yes' ... We also discuss mismatches") and §6 "Attention Knock-out in Mamba?". Our candidate: "Does the router break attribution?" for §5.
9. **Relocate the cause in the discussion.** Sharma ("the autoregressive language modeling task itself induces ..."), Skean ("the training
   objective, rather than the data modality"), Endy ("inherent to LLMs in general").
10. **Name the phenomenon, once.** Sun ("We call them massive activations"), Su ("We refer to these experts as Super Experts"), Wang ("what we call
    Off-by-One motif"). A short name for the early-site coalition miss would let every later section refer to it in two words.
11. **Relative-depth axis.** Skean, Endy. Needed for any figure that overlays our ten models.
12. **Abstract as a numbered progression.** Sun's First/Second/Third/Last; Su's "(i) … (ii) … (iii)" "progressively deeper insights"; Lad's
    inline (1)–(4).
13. **RQ-keyed summary figure.** Yang Fig. 3, whose panels are labelled "RQ1 … (§5)", "RQ2 … (§6)". Useful if the team keeps Sarah's questions
    as visible RQs: Fig. 1's right panel could carry the four answers with section pointers.
14. **Hypothesis / signature table.** Lad Table 1 (stage → function → observable signatures). A compact alternative for us: a "finding → evidence →
    models where it holds → appendix" table at the end of the introduction or in §7.

## 5. Caveats

- No reviews were read (the OpenReview bot check blocks the API). Statements about what reviewers liked are therefore absent, not inferred.
- Page budgets come from arXiv PDFs. For Wang (ICLR 2025), Lad (NeurIPS 2025) and Paulo (AAAI 2025) the arXiv version is the submission or
  preprint layout, not the camera-ready. For Sun the arXiv layout may differ from the COLM camera-ready.
- Figure and table counts per main text are from caption positions and are approximate where subfigure labels confuse the count (Sun, Lad,
  Endy are marked "about").
- Model lists for Lad come from the abstract and search summaries. All other model counts were read in the papers.
