# Paper exemplars, slice "MoE interpretability / analysis": structure, framing, writing, reception

Written 2026-12-07 by a research agent for the ICML 2027 paper plan (`docs/paper_storyline_icml2027.md`, section 7). Scope: accepted
top-venue papers (ICML / ICLR / NeurIPS 2024-2026; ACL-family and preprints only as secondary or positioning) that analyse experts,
routing or causal roles of experts in MoE LLMs, read for **how they are organised, framed and written** and how they were received.
Their findings are already in `docs/lit/moe_attribution_novelty.md`, `moe_specialisation.md` and `early_experts.md` and are not repeated
here except where a finding is a framing device. BibTeX keys refer to `docs/lit/references.bib`.

## How the sources were read (read this before trusting a detail)

- **Network.** In this session `arxiv.org`, `export.arxiv.org`, `openreview.net`, `api2.openreview.net`, `proceedings.mlr.press`,
  `aclanthology.org` and a conference-text mirror were blocked (DNS failure or a proxy 403). So **no OpenReview review, score or
  meta-review could be read.** No reviewer quote below comes from OpenReview. To get the reviews, allow `api2.openreview.net` (or
  `openreview.net`) and query `https://api2.openreview.net/notes?forum=<id>` for the forum ids listed per paper.
- **What worked:** web search (it can quote snippets from arXiv HTML, ICLR proceedings PDFs and iclr.cc / icml.cc pages), and
  `raw.githubusercontent.com`. PMLR keeps every ICML paper on GitHub (`mlresearch/v267` = ICML 2025, `mlresearch/v306` = ICML 2026),
  so the **ICML papers were read in full** from their camera-ready PDFs. Authors' repository READMEs were read the same way.
- **Status marks:**
  - [full text read]: the camera-ready PDF was read by this agent.
  - [team notes, read in full]: the team's earlier literature files say the paper was read in full. Structure here is reconstructed from
    those notes plus search snippets.
  - [search extracts]: section titles, venue or claims come from web-search snippets of the paper or its venue pages. They may be
    incomplete.
  - [abstract only].
- Venues were checked on the venue's own page (iclr.cc / icml.cc virtual pages, PMLR volume, ACL Anthology listing) where possible.
  Oral / spotlight status is given only where a venue page states it.

---

## 0. Summary

**The five most useful exemplars for our paper**

1. **Herbst, Wermter, Lee, "The Expert Strikes Back", ICML 2026** [full text read]. The closest accepted analogue: an MoE
   interpretability analysis over 12 models (6 MoE, 6 dense), with dense controls matched by active parameters. What to borrow:
   - the "unit of analysis" framing;
   - an intro that promises to resolve a named debate;
   - contribution bullets that end in "(cf. Section N)";
   - a 0.3-page MoE background in which "component" covers both an expert and a dense FFN;
   - Figure 1 as the headline MoE-vs-dense result plot;
   - a design axis that only MoEs have (routing sparsity N_A/N) used as the explanatory x-axis;
   - breadth where measurements are cheap, depth on one model where they are expensive;
   - a one-paragraph limitations note on scale.
2. **Lasy, Cai, Ayonrinde, "RouterInterp", ICML 2026** [full text read]. Borrow:
   - named, boxed hypotheses (the folklore "Specialisation Hypothesis", split into a Domain and a Superposed variant);
   - a Discussion paragraph that opens "A common objection to this picture is ..." and reconciles conflicting MoE evidence;
   - a lean main text (3 figures, 2 tables);
   - a limitations paragraph that names the model count.
3. **Fayyaz et al., "SteerMoE", ICLR 2026 poster** [search extracts + README]. Borrow the practical pay-off framing (test-time control, plus
   "unique vulnerabilities in MoE LLMs") and breadth stated as one number in the abstract ("11 benchmarks and 6 LLMs").
4. **Su et al., "Unveiling Super Experts", ICLR 2026 poster** [search extracts + team notes]. Borrow:
   - a named object that only MoEs have, stated with a vivid single number ("3 of 6,144 experts");
   - a mechanism section (massive activations, then attention sinks);
   - random experts of the same number as the control in every pruning claim.
5. **Muennighoff et al., "OLMoE", ICLR 2025 Oral** [search extracts + team notes]. Borrow the MoE-analysis block built as "four
   properties specific to MoEs", one subsection and one figure each (router saturation, co-activation, domain specialisation, vocabulary
   specialisation). Also Figure 1 as a cost-vs-performance frontier.

**Key reviewer expectations.** These are inferred: no reviews could be read. The evidence is what accepted papers pre-empt and what
later papers criticised.
- Several MoE families, and an explicit sentence on scale.
- Dense controls matched by active parameters and family, whenever a claim compares MoE with dense.
- An interventional check beyond routing statistics, with matched random-expert or control-prompt baselines.
- Trivial baselines for any automated label score.
- A stated practical pay-off.
- One named thesis, not a list of observations.
- No quantised weights in the object of study (Herbst quantised Mixtral to 8 bits; we can contrast our bf16, bit-exact engines).

**Framing recommendation.** Successful MoE papers sell the MoE as an **opportunity or lens** ("experts are the right unit"; "a few
experts control behaviour"). None of the accepted ones sells it as "MoE breaks method X". Our data fit the lens framing:
- the expert is a discrete, routed, sparse unit;
- that makes exhaustive patching and exact Shapley references tractable;
- with those references we can measure which part of attribution's failure is MoE-specific (the routing channel) and which is general
  (coalitions at early sites, present in dense siblings too).

Present "the router is only one channel" as a **decomposition result**, which is a positive finding, and not as a null. Details are in
section 3(d).

---

## 1. Per-paper dissections

### 1.1 Herbst, Wermter, Lee (2026). "The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level." ICML 2026 (PMLR 306:42781-42820). [full text read]

- Links: PMLR camera-ready `raw.githubusercontent.com/mlresearch/v306/main/assets/herbst26a/herbst26a.pdf`; arXiv 2604.02178 (v1
  2026-04-02, v2 2026-05-15); ICML poster page icml.cc/virtual/2026/poster/61679 (oral / spotlight status not found; a second icml.cc
  entry, 79414, is probably the mechanistic-interpretability workshop listing the team noted). Code: github.com/jerryy33/MoE_analysis.
  `[herbst2026expert]`.
- **Why relevant.** It is the closest accepted top-venue MoE interpretability analysis. It covers three of our models (Qwen3-30B-A3B,
  OLMoE, Mixtral-8x7B) and has dense controls. It is organised like an analysis paper, not a method paper.
- **Thesis.** Sparse routing makes expert neurons less polysemantic than dense FFN neurons, increasingly so as routing gets sparser. So the
  whole expert is a usable unit of analysis, and experts turn out to be "fine-grained task experts".
- **Framing.** "MoE as a path to interpretability" and "expert = unit of analysis". The title is a pun ("Strikes Back"). The abstract
  frames an open question ("whether their sparsity makes them inherently easier to interpret than dense FFNs"), gives the comparative
  finding, then a "leveraging this finding, we zoom out" pivot, and promises to "resolve the debate on specialization". The MoE-specific
  claim is positive: MoEs are *more* interpretable.
- **Structure** (camera-ready, 9 pages main text plus an impact statement; 40 pages in total):

| § | content | pages (approx.) |
|---|---|---|
| 1 | Introduction: motivation; MoE as an under-explored alternative to SAEs; the question; findings; debate resolution; 3 contribution bullets, each ending "(cf. Section N)" | 1.0 |
| 2 | Related work, organised by debate, not by method family: interpretability in dense transformers; MoE as a path to interpretability; architectures aimed at interpretability; "The Debate on Expert Specialization" | 0.6 |
| 3 | Preliminaries: residual stream; MoE in one paragraph with the SwiGLU expert equation and y = Σ g_i E_i(x); "component" = expert or dense FFN; logit lens / DLA; automatic interpretability | 0.7 |
| 4 | Quantifying monosemanticity: probe selection; "Experts approach monosemanticity"; consistency across concept categories; impact of routing sparsity (N_A/N as x-axis); "From neurons to experts" (bridge) | 2.5 |
| 5 | Expert-level interpretability: automatic labelling; expert interpretability (F1); causal attribution (trigger-target prompts, DLA rank, matched vs control prompts) | 1.5 |
| 6 | Expert specialisation: taxonomy of roles (Table 1); experts in the output embedding space (JSD specialisation vs a random-expert baseline; routing vs functional specialisation) | 2.0 |
| 7-8 | Discussion ("The scaling of sparsity", "Experts as sub-circuits", "Limitations", one paragraph); Conclusion | 0.7 |

  - Main text: **7 figures + 1 table.** Appendix A-K: further probing results, model selection (Table 2 lists N, N_A, shared experts),
    datasets, failure cases, case studies, the formal score definition, prompts, all labels.
  - **Figure 1 is the headline result, not a schematic:** best-layer probe F1 against k for four matched MoE / dense pairs (OLMoE / OLMo-1B,
    Qwen3-30B-A3B / Qwen3-4B, GLM-4.7-Flash / Llama-3.2-3B, Mixtral / Pythia-12B), MoE in blue and dense in red, 95 % CIs, with "see
    Figure 8a in Appendix A for additional model comparisons".
  - **MoE background:** one paragraph and two equations inside Preliminaries. The term "component" lets one notation cover expert and
    FFN. Routing sparsity N_A/N is defined once and reused as the explanatory variable.
- **Breadth handling.**
  - 12 models (6 MoE, 6 dense). Dense matched "based on active parameter count, and if available from the same model family". A
    within-family comparison (OLMoE-1B-7B vs OLMo-1B and OLMo-7B) controls for total parameters.
  - Depth tapers with cost: probing on all 12 models; automatic labelling on 3 MoEs (8 / 3 / 3 layers); the causal check on 1 model (OLMoE,
    3 layers, 10 experts x 20 prompts).
  - Cross-model results are summarised by a scalar design axis (N_A/N), not by tables of models: "Mixtral-8x7B, the densest MoE in our
    study (N_A/N = 0.25) ... noticeably lower than ... Qwen3-30B-A3B (N_A/N ≈ 0.06)".
  - Mixtral run with 8-bit quantisation (App. B).
- **How contributions are stated.** Three bullets of the form "We show / We demonstrate / We provide empirical evidence ... (cf. Section
  N)", one per main section, so the bullets double as a reading guide. The findings sentences are confident ("near-optimal F1 scores at
  k = 1", "resolve the debate").
- **Limitations** (one paragraph in the Discussion). "While our results are consistent across 12 models ... we were unable to include
  the largest current MoE models, such as DeepSeek-V3; however ... we expect our findings to hold", and "we do not claim that experts are
  entirely monosemantic".
- **Reception.**
  - ICML reviews are not public, and none were found.
  - Later critique: RouterInterp (ICML 2026) argues that expert-label F1 needs a trivial-classifier baseline (0.67 in its setting)
    [team notes, `moe_specialisation.md`].
  - Salomone et al. (2606.25092, preprint) report that apparent expert modularity "mostly dissolves" under pre-registered causal tests
    [abstract].
  - Herbst's only causal-sounding evidence is DLA, which our held-out patching can test directly. Their L44-E69 "geography" label
    matches our CounterFact top expert [team notes].
- **Borrow:**
  - debate-resolution framing;
  - the "component" abstraction;
  - Figure 1 = result with MoE vs dense colour coding;
  - the N_A/N axis (our models span Mixtral 0.25 / LLaMA-MoE top-2 / OLMoE 0.125 / Qwen3 0.0625; we can plot the early-site miss or the
    routing-channel share against it);
  - breadth-then-depth;
  - the matched vs control prompt check;
  - their sentence that "being selected by the router only means the expert was given the opportunity to process the token", which
    directly supports our claim C6.

### 1.2 Lasy, Cai, Ayonrinde (2026). "RouterInterp: Understanding Superposed Specialisation in Mixture of Experts Routing." ICML 2026 (PMLR 306:62858-62883). [full text read]

- Links: `raw.githubusercontent.com/mlresearch/v306/main/assets/lasy26a/lasy26a.pdf`; arXiv 2610.11775; code github.com/ilyalasy/routerinterp.
  `[lasy2026routerinterp]`.
- **Why relevant.** An accepted ICML paper that corrects MoE folklore with a named alternative hypothesis. It is organised hypothesis
  first and method second, which is the shape of our coalition storyline.
- **Thesis.** Experts specialise in disjoint unions of fine-grained features (the "Superposed Specialisation Hypothesis"), not in one
  domain. SAE features explain routing better than token statistics.
- **Framing.** "MoE folklore is wrong, here is the replacement". The intro sets out the folklore in a **display box** ("The Specialisation
  Hypothesis: Sparse MoE models work well because ..."), then a second box with the two alternatives (DSH vs SSH). The abstract's MoE-specific claim:
  "interpretability efforts that assume this hypothesis have generally been unsuccessful"; the payoff is "a previously uninterpretable
  component of foundation models".
- **Structure** (9 pages main):

| § | content | pages |
|---|---|---|
| 1 | Intro with three boxed hypothesis definitions; 4 contribution bullets with section pointers and headline numbers | 1.5 |
| 2 | Background: SAEs (equations); MoE (softmax over router logits, top-k, Eq. 4 y = Σ p_i E_i(x), one sentence on load balancing) | 1.0 |
| 3 | SAE features as routing predictors (Table 1) | 1.5 |
| 4 | Specialisation hypotheses: definitions (Fig. 2 illustration), theoretical motivation, empirical evidence (Fig. 3) | 2.0 |
| 5 | RouterInterp: method, setup, results (Table 2) | 1.5 |
| 6-7 | Discussion (opens with the reconciliation paragraph), Limitations, Conclusion | 1.0 |

  - Main text: **3 figures + 2 tables.**
  - **Figure 1 is a method schematic** (SAE latents, then per-feature explanations, then an expert-level explanation) with a long
    caption that states the thesis ("While no single monosemantic concept captures an expert's behavior, aggregating multiple features
    makes routing understandable").
- **Breadth.** Two MoE models (OLMoE-1B-7B, gpt-oss-20b), no dense control (none is needed: the router has no dense analogue). The
  limitations paragraph says so: "our evaluation was performed on two models ... in the 1B-20B parameter range".
- **Contributions.** Four bullets, each with a number and a section pointer ("0.74 and 0.73 macro-F1 ... (Section 3)").
- **Device worth copying verbatim in spirit** (Discussion): "A common objection to this picture is that clear, single-role expert
  specialisation is easy to find: expert pruning can drop half a model's experts ..., multilingual models contain experts that fire
  preferentially on particular languages (Bandarkar et al., 2026), and a small, identifiable set of experts can be toggled to reliably
  switch a specific behaviour (Fayyaz et al., 2026). None of this contradicts SSH. Each result shows that an expert participates in a
  language, task, or behaviour; none shows that this is the only thing the expert does." This is the template for our C6 paragraph
  (routing-labelled experts can be causally inert).
- **Reception.** Not on OpenReview publicly; no reviews found. Too recent for citations.
- **Borrow:** boxed hypotheses (for us, a "router hypothesis" vs a "coalition hypothesis" for why attribution misses the early site); the
  reconciliation paragraph; a lean figure budget; numbers inside the contribution bullets.

### 1.3 Fayyaz, Modarressi, Deilamsalehy, Dernoncourt, Rossi, Bui, Schütze, Peng (2026). "Steering MoE LLMs via Expert (De)Activation." ICLR 2026, poster. [search extracts + README abstract; partial table of contents; content in team notes, read in full]

- Links: iclr.cc/virtual/2026/poster/10006841; OpenReview forum `v5Yl9V8rJs` (published 2026-01-26); arXiv 2509.09660; code
  github.com/adobe-research/SteerMoE. `[fayyaz2026steermoe]`. (Shares authors with Lu et al. 2606.03780, the paper we reproduced.)
- **Why relevant.** A successful ICLR MoE paper that turns an expert-level analysis into a practical tool and claims an MoE-specific risk.
- **Thesis.** Experts whose activation rate differs between paired inputs with opposite behaviours ("risk difference") are behaviour-linked.
  (De)activating them at inference steers faithfulness and safety without retraining.
- **Framing.** "Expert = control knob", plus an MoE-specific vulnerability. Abstract: "Across 11 benchmarks and 6 LLMs, our steering raises
  safety by up to +20% and faithfulness by +27% ... safety drops by -41% alone, and -100% when combined with existing jailbreak methods
  ... while revealing unique vulnerabilities in MoE LLMs." Breadth as one number in the abstract; a risk as a second-order hook.
- **Structure** (partial, from search snippets of the arXiv HTML):
  - 1 Introduction;
  - 2 Background and Related Work (2.1 MoE transformer architectures; 2.2 prior work on expert analysis; 2.3 LLM steering and alignment);
  - 3 Methodology (3.1 paired-example routing-difference detection; 3.2 steering setup);
  - 4 Experiments, split by behaviour (4.1.x faithfulness, 4.2.x safety);
  - appendix A.1.2 "How many experts to (de)activate", A.1.3 "Why deactivation is preferable to activation", Figure A.1 comparing
    risk difference with log-odds and a paired t-test.
  - MoE background gets its own subsection (2.1). The README shows the main figure as an animation and a method figure; the content of
    Figure 1 was not verified.
- **Breadth.** 6 MoE LLMs: gpt-oss-20b / 120b, Qwen3-30B-A3B, Mixtral-8x7B-Instruct, OLMoE-Instruct, Phi-3.5-MoE [team notes, read in
  full]. 11 benchmarks. No dense control (none needed). Includes **random / bottom-k expert controls** (100 experts, no effect) [team
  notes], the matched-random device reviewers expect.
- **Reception.**
  - Accepted (poster). Reviews not obtained (OpenReview blocked).
  - Later critiques: MASCing (2604.27818) notes that SteerMoE detects safety experts from top-k activations in the final response only
    [search summary]. RARE (2608.21236) reports that routing-based "safety experts" are not reliable predictors of effective steering
    directions [search summary, not verified]. RouterInterp's reconciliation paragraph (1.2).
- **Borrow:** method plus practical payoff; one-number breadth in the abstract; random / bottom-k controls next to the selected experts;
  appendix questions phrased as questions ("How many experts ...", "Why deactivation ...").

### 1.4 Su et al. (2026). "Unveiling Super Experts in Mixture-of-Experts Large Language Models." ICLR 2026, poster. [search extracts + team notes, read in full]

- Links: iclr.cc/virtual/2026/poster/10010189; arXiv 2507.23279 (v1 2025-07-31, v2 2025-11-12); code github.com/ZunhaiSu/Super-Experts-Profilling.
  `[su2026superexperts]`.
- **Why relevant.** An accepted paper built around a named MoE-specific object. Our zero-baseline result (unpaired attribution ranks
  these "super experts" first) connects to it.
- **Thesis.** A handful of experts (Qwen3-30B-A3B L1E68, L2E92, L3E82; Mixtral L1E3) produce the massive activations that create attention
  sinks. Pruning them ("3 of 6,144 experts") collapses the model.
- **Framing.** "MoE-specific object", carried by a dramatic minimal intervention. The phenomenon is linked to a known dense phenomenon
  (massive activations, attention sinks), so the MoE claim is "where the dense mechanism lives in an MoE".
- **Structure** (partial):
  - §3 starts with 3.1 "Super Experts Induce Massive Activations";
  - §4 "The Importance of Super Experts" (pruning compared against the original model and random pruning of the same number of experts);
  - attention-sink collapse as the mechanism;
  - appendix cross-domain analysis of super experts and sink tokens.
  - The first contribution bullet characterises SEs "as a rare but critical subset of experts".
- **Breadth.** Qwen3-30B-A3B (Base / Instruct / Thinking), DeepSeek-V2-Lite (-Chat), DeepSeek-R1, Mixtral-8x7B (Base / Instruct) [team
  notes]. No dense control (the dense analogue, "super weights" / massive activations, is cited, not run).
- **Reception.** Accepted (poster); reviews not obtained. Follow-ups cite it as the reference for critical early experts (e.g. 2610.22454).
  The team's early-experts review notes it is about layers 1-4 at the first token, not layer 0 at content tokens.
- **Borrow:** a vivid single number; every causal claim paired with a random-expert control of equal size; tie the MoE object to a known
  dense mechanism. This is exactly the move for our Mixtral L0E002 box: "a coalition of one, inherited from Mistral-7B's first MLP by
  upcycling".

### 1.5 Li, Zhang, Endo, Wahib (2026). "Understanding Cross-layer Contributions to Mixture-of-Experts Routing in LLMs." ICLR 2026, poster. [abstract + search extracts]

- Links: iclr.cc/virtual/2026/poster/10010907; OpenReview `BqyPLOkxFY`; proceedings PDF
  proceedings.iclr.cc/paper_files/paper/2026/file/3efdd3cd3d70da09ec6ed3b3d17d2fd5-Paper-Conference.pdf (blocked here); no arXiv version.
  `[li2026crosslayer]`.
- **Why relevant.** It is the accepted paper on the *input side of our routing channel*: which earlier components drive later routing.
  The coordinator asked for its structure. This is all that could be recovered without the PDF:
- **Thesis.** A lightweight recursive decomposition of router inputs into contributions of earlier components (tokens, attention layers,
  MoE outputs, attention heads) shows three things: MoE outputs drive later routing more than attention does; "MoE entanglement" (MoE
  activity co-occurs with later MoE activity); and some components influence routing many layers later.
- **Framing.** A method for a component that only MoEs have (the router), claimed as "the first cross-layer perspective on routing
  interpretability" (contribution list, per search). Practical payoff: the contribution maps as a prior for inference-time scheduling such
  as **expert prefetching** (the authors are HPC researchers at Institute of Science Tokyo / RIKEN). The appendix has a sensitivity check
  that the result is insensitive to top-K.
- **Breadth.** Four open LLMs; OLMoE and Qwen3 are named in snippets, the other two were not verified. No dense control.
- **Reception.** Accepted (poster); reviews not obtained.
  - Independent evaluation: Javat and Kazakov (2609.34634) compare it with exhaustive interventions on router margins. Its Spearman is
    0.570 / 0.620 vs 0.721 / 0.782 for gradient x component [team notes]. So an accepted decomposition method was later found weaker than
    a simple gradient baseline, which is a reminder that reviewers did not demand intervention ground truth for it but later papers did.
- **Borrow:** a systems payoff paragraph (for us: cost per method, a 2-step IG at about 3 RelP passes); a sensitivity check on the MoE
  hyperparameter (top-k). Position: our routing-channel result is the output-side complement of their input-side decomposition.

### 1.6 Bandarkar, Yang, Fayyaz, Hu, Peng (2026). "Multilingual Routing in Mixture-of-Experts." ICLR 2026, poster. [search extracts + team notes, read in full]

- Links: iclr.cc/virtual/2026/poster/10008774; arXiv 2510.04694; proceedings PDF (ICLR 2026, `1b558190...`). `[bandarkar2026multilingual]`.
- **Why relevant.** An analysis-then-intervention paper over four MoE families (OLMoE, Qwen3-30B-A3B, Phi-3.5-MoE, gpt-oss-20b), a
  structure close to Sarah's "behaviours from the routing literature, tested causally".
- **Thesis.** Routing is language-specific in early and late layers and shared in the middle. Middle-layer alignment with English correlates
  with performance (OLMoE r between -0.95 and -0.80 [team notes]). Steering the router toward English task experts in the middle layers
  helps (+1-2 points), interventions elsewhere only hurt.
- **Framing.** "Routing as a lens on multilinguality", plus a test-time intervention. The analysis yields a layer profile that motivates a
  targeted intervention, and the negative controls (other layers, multilingual-specialised experts) are part of the story.
- **Structure.** Analysis of routing divergence across layers on parallel data (FLORES), then correlation with per-language performance,
  then steering, then negative controls (exact section titles not recovered).
- **Reception.** Accepted (poster); reviews not obtained. The second-order paper by the same first author, "Knowledge Localization ..." (1.13),
  went on to NeurIPS 2026.
- **Borrow:** analysis, intervention, and negative controls (wrong layer / wrong experts), each shown as a result; modest effect sizes
  (+1-2 points) reported honestly were acceptable at ICLR when the mechanism story was clear.

### 1.7 Muennighoff et al. (2025). "OLMoE: Open Mixture-of-Experts Language Models." ICLR 2025, **Oral** (Oral Session 4F). [search extracts + team notes, sections read]

- Links: iclr.cc/virtual/2025/oral/31734; arXiv 2409.02060; github.com/allenai/OLMoE. `[muennighoff2025olmoe]`.
- **Why relevant.** A model paper, but its MoE-analysis section is the most-cited template for "what is specific to MoEs", and it is
  one of our models.
- **Thesis of the analysis section.** OLMoE-1B-7B shows early router saturation, weak co-activation, and domain and vocabulary
  specialisation (more than Mixtral, which "exhibits little domain specialization").
- **Framing.** "Analysis of four properties specific to MoEs". Openness is the main hook ("the most open MoE").
- **Structure (analysis):**
  - §5.1 router saturation, §5.2 expert co-activation, §5.3 domain specialisation, §5.4 vocabulary specialisation; one metric, one figure
    and one comparison model (Mixtral) each. In the NeurIPS 2024 ENLSP workshop version the same block was §4.1-4.4.
  - **Figure 1** = "performance, cost, and degree of openness of open MoE and dense LMs" (MMLU vs active parameters, with
    model-active-total naming).
  - Main design-decision experiments come before the analysis.
- **Breadth.** One model analysed, with Mixtral as the comparison in the specialisation analyses.
- **Reception.** Oral at ICLR 2025 (venue page). The specialisation claims were later challenged at the level of interpretation by
  "The Myth of Expert Specialization in MoEs: Why Routing Reflects Geometry, Not Necessarily Domain Expertise" (Wang, Hayou, Nalisnick,
  arXiv 2604.09780; no venue found) [title / abstract level].
- **Borrow:** the "N properties specific to MoEs" block, with one paragraph, one figure and one comparator each; a cost-vs-quality frontier
  as Figure 1 (we have the cost-vs-quality frontier for attribution methods, `relp_moe_p9_cmp_*`); naming models by active / total
  parameters in the figure.

### 1.8 Yang, Venhoff, Khakzar, Schroeder de Witt, Dokania, Bibi, Torr (2025). "Mixture of Experts Made Intrinsically Interpretable" (MoE-X). ICML 2025, poster (PMLR 267:71231-71248). [full text: headings, pp. 1-2 and conclusion read]

- Links: `raw.githubusercontent.com/mlresearch/v267/main/assets/yang25ag/yang25ag.pdf`; icml.cc/virtual/2025/poster/46377; OpenReview
  `6QERrXMLP2`; arXiv 2503.07639. `[yang2025moex]`.
- **Why relevant.** An architecture paper, but it shows how ICML accepted "MoE as an interpretability opportunity" and how a ground-truth
  testbed was argued for.
- **Thesis.** Wide and sparse MLPs are more interpretable. An MoE is a wide sparse MLP, so with ReLU experts and sparsity-aware routing it
  becomes intrinsically interpretable at GPT-2 scale without losing perplexity.
- **Framing.** "MoE is a natural fit for interpretability" (section title 4.2). It uses a ground-truth testbed: "Chess provides an excellent
  natural 'ground truth' for interpretability because the board state can be used as a reference".
- **Structure** (9 pages):
  - 1 Introduction (4 lettered contributions);
  - 2 Related work;
  - **3 "Preliminary Study: What Architectural Choices Influence Interpretability"**: a motivating experiment on chess that identifies
    width and sparsity before the method is introduced;
  - 4 MoE for intrinsic interpretability (4.2 "SMoE is a natural fit", 4.3 design);
  - 5 Experiments (chess, natural language, ablations);
  - 6 Conclusion. No limitations section.
  - Main text: 9 figures + 3 tables (dense). **Figure 1** = architecture schematic contrasting dense MLP / wide sparse MLP / MoE-X layer.
- **Reception.** Accepted (poster). Reviews not checked (OpenReview blocked).
- **Borrow:** the "preliminary study" section that motivates the main analysis with one clean experiment (for us: one task where every
  method agrees on the late writer and disagrees at the early site); the ground-truth testbed sentence ("expert sparsity makes exhaustive
  single-expert patching and exact all-subset Shapley values tractable").

### 1.9 Park, Ahn, Kim, Kang (2025). "Monet: Mixture of Monosemantic Experts for Transformers." ICLR 2025, poster. [README + abstract only]

- Links: iclr.cc/virtual/2025/poster/31204; arXiv 2412.04139; github.com/dmis-lab/Monet. `[park2025monet]`.
- **Relevance / framing.** An architecture with 262,144 experts per layer, positioned against SAEs ("post-hoc reconstruction"). The
  "expert = monosemantic unit" framing is shown through knowledge-control demonstrations (domain masking, language masking, toxicity
  purging, per the README). The MoE claim is "interpretable by design".
- **Reception.** Accepted (poster); reviews not obtained. Not a structural model for an analysis paper; listed for the framing lineage
  that Herbst et al. build on ("MoE as a path to interpretability").

### 1.10 Lo, Huang, Qiu, Wang, Fu (2025). "A Closer Look into Mixture-of-Experts in Large Language Models." Findings of NAACL 2025. [README + search extracts + team notes, read in full]

- Links: aclanthology.org/2025.findings-naacl.251; arXiv 2406.18219; github.com/kamanphoebe/Look-into-MoEs. `[lo2025closer]`.
- **Why relevant.** A pure observational MoE analysis that includes our Mixtral-8x7B / 8x22B and the dense parent Mistral-7B.
- **Thesis.** Studying parameters (static) and behaviour (dynamic) of Mixtral-8x7B / 8x22B, DeepSeekMoE and Grok-1 yields three
  "intriguing observations":
  - "Neurons act like fine-grained experts";
  - "The router usually selects experts with larger output norms";
  - "Expert diversity increases with depth, while the last layer is an outlier".
  It then gives "suggestions for a broad spectrum of MoE practitioners, such as router design and expert allocation".
- **Structure.** Static parameter analysis, then dynamic behaviour analysis, then numbered observations, then practitioner suggestions.
  Each experiment is titled as in the code notebooks.
- **Breadth.** Four MoEs plus dense Mistral-7B as a reference (Mixtral experts' cosine to Mistral about 0.6 [team notes]).
- **Reception.** Findings, not main conference. The "list of observations" format without one thesis is the likely reason. Widely cited
  as the "router picks high-norm experts" source.
- **Borrow:** the practitioner-suggestions section (our checklist). **Avoid:** the list-of-observations frame, which is exactly the risk of
  storyline S as is.

### 1.11 Lu, Modarressi, Liu, Schütze (2026). "Expert-Aware Causal Tracing of Factual Recall in Sparse MoE Language Models." EMNLP 2026 main (ACL Anthology 2026.emnlp-main.1422). [team notes, read in full; abstract via search]

- `[lu2026expertaware]`. The paper we reproduced.
- **Framing.** The abstract starts from a limitation of a dense method ("block-level rescue does not establish whether the recovery
  localizes to an individual expert or depends on the routed expert set") and makes the expert the new unit. It ends with a *conditional*
  claim: expert-level localisation "depends on the model and protocol rather than being universal". It describes itself as "a controlled
  diagnostic, not a complete account of natural factual recall".
- **Structure / breadth.** One task (CounterFact), two MoE models, one corruption type, final position only. Discovery / validation split,
  specificity against same-layer active controls, coalition checks. Its own limitations name the gap we fill: no "dense-model baseline or
  a direct numerical benchmark against MoE attribution methods" [team notes].
- **Reception.** Accepted at EMNLP main. A web search for the paper surfaces our public reproduction repository (github.com/KenSu223/MOE)
  with a summary of the BOS finding. **This matters for double-blind review** (the storyline file already flags the repository).
- **Borrow:** a hedged, model-conditional conclusion stated as a finding; "controlled diagnostic" self-positioning. Cite it as the
  layer-first baseline ordering.

### 1.12 Li, Wang, Zhou, Jiang, Liu, Hu (2025). "Decoding Knowledge Attribution in Mixture-of-Experts: A Framework of Basic-Refinement Collaboration and Efficiency Analysis." ACL 2025 main. [team notes, read in full]

- `[li2025decoding]`.
- **Why relevant.** The only accepted ACL-family paper that applies an attribution score to MoE and dense models side by side (Qwen1.5-MoE,
  OLMoE, Mixtral vs Qwen1.5-7B, Llama-7B, Mistral-7B).
- **Framing.** A named framework ("basic-refinement collaboration") and an efficiency claim ("layer efficiency" 0.307 vs 0.203). The MoE
  claim is "MoE uses its layers more efficiently than dense".
- **Weakness for our purposes.** One attribution score, no ground truth for it [team notes]. That is the gap our method comparison fills,
  so cite it as "attribution on MoE vs dense without validating the attribution".
- **Borrow:** a three-MoE / three-dense pairing table in the setup.

### 1.13 Bandarkar, Ansell, Cohn (2026). "Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency." NeurIPS 2026 (cited as such by later papers; OpenReview listing). [abstract only]

- arXiv 2603.17102. `[bandarkar2026knowledge]`.
- **Framing device.** It turns a model flaw (cross-lingual inconsistency) into an interpretability *signal* (contrastive router logits),
  "XICI". It states its scope limit as a feature: the method applies only to facts that show inconsistency, "the ones that tend to
  localize". About 20 of about 6,000 experts deactivated break over 40 % of answers (secondary summary).
- **Borrow:** turn a weakness into an instrument. For us: the router's discreteness, usually seen as an obstacle for gradients, is what
  makes exact references tractable.

### 1.14 Jelassi et al. (2025). "Mixture of Parrots: Experts Improve Memorization More than Reasoning." ICLR 2025, poster. [abstract only]

- arXiv 2410.19034; iclr.cc/virtual/2025/poster/30684. `[jelassi2024parrots]`.
- **Why listed.** The cleanest accepted example of a **MoE-vs-dense claim with matched controls**: same active parameters, more experts
  help memorisation but not reasoning; theory plus synthetic tasks plus pretrained comparisons. Not interpretability, but it shows the
  standard reviewers accept for "is this MoE-specific?": compare at matched active *and* total parameters.

### 1.15 Positioning papers (not exemplars; how to place ourselves against them)

- **Xu, Zhang, Zhao, Liu (2026), "Understanding MoE Decisions Beyond Gradients", arXiv 2611.26075** (preprint, 2026-11-19) [team notes,
  read in full].
  - What it is: expert *replacement* at three mid layers of the final position on MCQ letters, FP32, two models (Qwen3.6-35B-A3B,
    Gemma4-26B-A4B). Its title sells "MoE needs more than gradients"; its mechanism (later routing switches) is the same as our channel C4.
  - Positioning:
    1. They establish the mechanism for expert replacements. We locate and size it at the sites where attribution fails (early, subject
       token) under counterfactual patching, in bf16, across four MoE families.
    2. We show it is *not the main failure*: the same early-site miss appears in dense siblings and in Mixtral / LLaMA-MoE without any
       routing contribution.
    3. Their fixed-routing control keeps 91-93 % of the effect, whereas at our Qwen3 early site most of RelP's error is the routing
       channel. The two results are consistent: routing matters where effects are large and early.
  - Cite them as prior work for the mechanism, not as a competitor.
- **Engmann, Medeiros Adriano, Giese (2026), "From Observation to Intervention: A Causal Audit of Expert Importance in MoE Models", arXiv
  2606.10703, ICML 2026 Workshop on Philosophy of Science Meets ML (non-archival)** [team notes, read in full].
  - Routing statistics do not predict the loss change under single-expert ablation.
  - Positioning: we agree and extend from loss on WikiText to task-specific paired counterfactuals and to attribution methods (routing
    top-20 overlap with exhaustive patching 0.01-0.34 vs RelP 0.86-0.96).
  - Their title shape ("From Observation to Intervention") is a good model for our section on routing statistics.
- **Ye, Yuan, Sharkey (2026), "Polysemantic Experts, Monosemantic Paths: Routing as Control in MoEs", arXiv 2604.17837**. It has an
  iclr.cc 2026 virtual page (id 10022305), but whether that is the main track or a workshop was not verified. It frames routing as a
  "control channel" separate from content, a useful vocabulary for "the router is one channel".
- **Salomone, Gandhi, Asaria (2026), "How Modular Is a Frontier Mixture-of-Experts? A Pre-registered Causal Test in Which Apparent Expert
  Modularity Mostly Dissolves", arXiv 2606.25092** (preprint) [abstract]. A subtitle that states the finding, and pre-registration; our
  Phase 6 had a pre-registration too, which could be mentioned if any Phase-6 material is used.

---

## 2. Side-by-side

| paper | venue | MoE models | dense controls | causal evidence | Fig. 1 | main-text figs / tables | MoE background | MoE framing |
|---|---|---|---|---|---|---|---|---|
| Herbst et al. | ICML 2026 | 6 (+6 dense) | yes, matched by active params / family; OLMo family for total params | DLA rank, matched vs control prompts (1 model) | headline result (MoE blue vs dense red) | 7 / 1 | 1 paragraph + 2 equations in Preliminaries; "component" | MoE as lens; expert = unit; resolve a debate |
| RouterInterp | ICML 2026 | 2 | no | none (predictive / explanatory) | method schematic with thesis caption | 3 / 2 | §2.2, 1 equation + top-k + load balancing | correct folklore with boxed hypotheses |
| SteerMoE | ICLR 2026 poster | 6 | no | (de)activation steering, random / bottom-k controls | not verified (README: animated main figure) | n/a | §2.1 subsection | expert = control knob; MoE-specific vulnerability |
| Super Experts | ICLR 2026 poster | 3 families (7 checkpoints) | no (dense mechanism cited) | pruning vs random pruning | not verified | n/a | n/a | named MoE object, tied to a dense mechanism |
| Cross-layer routing | ICLR 2026 poster | 4 | no | none in paper (later evaluated by others) | not verified | n/a | n/a | method for an MoE-only component; systems payoff |
| Multilingual routing | ICLR 2026 poster | 4 | no | router steering + negative controls | not verified | n/a | n/a | routing as a lens; analysis then intervention |
| OLMoE (analysis §5) | ICLR 2025 Oral | 1 (+Mixtral) | no | none (statistics) | cost-performance-openness frontier | n/a | model paper | "four properties specific to MoEs" |
| MoE-X | ICML 2025 poster | own models | dense GPT-2-like baselines | probing on chess ground truth | architecture schematic | 9 / 3 | rewrites MoE as a wide sparse MLP | MoE as a natural fit for interpretability |
| Lo et al. | Findings NAACL 2025 | 4 | Mistral-7B reference | none | n/a | n/a | n/a | observations + suggestions |
| Lu et al. | EMNLP 2026 | 2 | no (named as a limitation) | activation patching | n/a | n/a | n/a | dense method lifted to expert level; conditional claim |
| Li et al. | ACL 2025 | 3 | 3 dense | blocking / forcing; no ground truth for the attribution | n/a | n/a | n/a | named framework; MoE vs dense efficiency |

---

## 3. Synthesis

### (a) How successful MoE-analysis papers frame MoE-specific vs general claims

1. **MoE as opportunity / lens** (Herbst, MoE-X, Monet, Bandarkar's XICI). The MoE claim is that MoEs make something *easier*: units are
   less polysemantic, experts are labelable, router logits localise knowledge. When the claim compares MoE with dense, it comes with
   matched dense controls (Herbst; Jelassi et al. for capabilities). The general lesson is phrased as a trend to watch ("the industry trend
   toward ... fewer active experts ... is simultaneously making these models more monosemantic", Herbst).
2. **MoE-only object or knob** (Super Experts, SteerMoE, Cross-layer routing, Multilingual routing). The object exists only in MoEs
   (expert, router), so no dense control is expected. Generality is shown across several MoE families, and a practical payoff (pruning
   safety, steering, prefetching) carries the significance. Where a dense analogue exists, the paper ties the MoE object to it (Super
   Experts to massive activations / attention sinks).
3. **Correcting MoE folklore** (RouterInterp, Herbst's "debate", OLMoE vs Mixtral specialisation, Engmann's observation vs intervention).
   The successful ones name the folklore explicitly, give a replacement hypothesis, and reconcile apparently contrary evidence in the
   discussion.
4. **No accepted paper we found frames the MoE as breaking a method.** The two closest framings ("beyond gradients", "attribution
   contract") are preprints (Xu et al., Nguyen 2605.23080). Accepted papers that lift a dense method to MoEs (Lu et al., Li et al.) frame
   the expert as a *finer unit* the dense method could not reach, and state MoE dependence conditionally ("depends on the model and
   protocol").

Implication for us: our MoE-specific findings (routing channel; routing statistics are not attributions; upcycled layer-0 expert; super
experts under a zero baseline) fit pattern 3 (correct folklore). Our general finding (coalitions at early sites, present in dense too) fits
pattern 1 if it is told as "the MoE makes the reference computable". Telling it as "MoE breaks attribution" puts us in the framing no
accepted paper used, and contradicts our own dense controls.

### (b) What reviewers demanded

No OpenReview reviews could be read, so this is **inferred** from (i) what accepted papers pre-empt in limitations and controls, (ii) later
critiques, and (iii) the gaps the papers' own limitations sections name. Points marked "strong" are pre-empted by several accepted papers.

1. **Several MoE families and a scale sentence** (strong).
   - Herbst covers 12 models and still writes a limitations paragraph on DeepSeek-V3-class models.
   - RouterInterp's limitations name "two models ... 1B-20B".
   - SteerMoE puts "6 LLMs" in the abstract.
   - We have 6 MoE + 4 dense, but Mixtral-8x22B on SVA only. Say so in one sentence, as Herbst does.
2. **Matched dense controls for any MoE-vs-dense claim** (strong). Herbst matches by active parameters and family and adds a family-internal
   total-parameter control; Lo et al. use the dense parent; Li et al. pair three and three. Our pairs are better than theirs: Mistral-7B is
   Mixtral's literal parent, Llama-3.1-8B relates to LLaMA-MoE v2, Qwen3-4B to Qwen3-30B-A3B. Make the pairing a table in §2.
3. **Interventional evidence beyond routing statistics** (strong; later papers punish its absence).
   - Herbst added a "Causal Attribution" subsection with control prompts even though it is only DLA.
   - Engmann's whole paper, Salomone's pre-registered test and RouterInterp's reconciliation all target routing-statistics claims.
   - Cross-layer routing was later beaten by gradient x component against interventions.
   - Our held-out patching is the answer. Make it visible in Figure 1 or Table 1.
4. **Matched random / trivial baselines** (strong): random experts of equal number (Super Experts), random / bottom-k experts (SteerMoE),
   random-expert JSD baseline (Herbst),
   trivial-classifier floor for label F1 (RouterInterp's critique), control prompts (Herbst), wrong-layer controls (Bandarkar). Every
   scoreboard in our paper should show the matched-random row.
5. **A practical payoff** (medium): steering (SteerMoE, Bandarkar), compression (Super Experts), prefetching (Cross-layer), practitioner
   suggestions (Lo et al.). Ours: which method at which cost, 2-step IG, which test for which claim, the active-unit size axis.
6. **One thesis, not observations** (medium; Lo et al.'s observation list went to Findings; the ICML / ICLR papers each have one named
   thesis).
7. **Numerics** (low but cheap): Herbst ran Mixtral in 8-bit. Our bf16, bit-exact engines and the measured noise floor deserve one
   sentence in §2.

### (c) Which storyline each exemplar supports

| storyline | supporting exemplars | lesson |
|---|---|---|
| **S** (systematic evaluation, research questions) | OLMoE §5 (four properties, one subsection each); Lo et al. (observations + suggestions); SteerMoE (breadth in one number) | works as *structure* inside a paper with a thesis; as the whole frame it risks the "list of observations" outcome (Lo et al. -> Findings) |
| **B** (insight first: coalitions; MoE as tractable ground truth) | Herbst (unit of analysis + debate resolution); RouterInterp (named hypothesis vs folklore); MoE-X (ground-truth testbed sentence); Super Experts (named object, vivid number); Bandarkar XICI (flaw turned into instrument) | every accepted ICML paper in this slice has a single named thesis; this is the strongest support for S+B |
| **C** (evaluation methodology) | Engmann (observation vs intervention, workshop only); Cross-layer routing (method, later evaluated by others); RouterInterp's explanation-score metric | in this slice, methodology-first MoE papers did not reach main tracks on methodology alone; use C as one finding (the 2 x 2 of tests), not as the frame |

Net: the slice supports **S+B** (the team's recommendation): Sarah's questions as the section skeleton (as in OLMoE §5), one named thesis
(as in Herbst and RouterInterp), and the MoE as the instrument that makes the reference computable (as in MoE-X and Bandarkar).

### (d) Recommended framing for our MoE angle

**Title options** (MoE angle explicit, claim-shaped; the pun-title precedent "The Expert Strikes Back" shows ICML accepts a light title if
the abstract is precise):

1. *Coalitions, Not Routers: What Attribution Methods Miss in Mixture-of-Experts Language Models* (the team's; claim title; strongest
   if Figure 1 shows the decomposition).
2. *Experts as Ground Truth: Evaluating Circuit Discovery on Mixture-of-Experts Language Models* (lens / testbed framing in the title;
   safest for "MoE as instrument").
3. *Where Attribution Fails in Mixture-of-Experts Models, and Why the Router Is Not to Blame* (folklore-correction framing).
4. *Do Attribution Methods Transfer to Mixture-of-Experts LLMs? Yes for Experts that Write, No for Experts that Act Together*
   (question title with the answer, Salomone-style subtitle).

**Presenting "the router is only one channel" as a positive finding.**

- *Name the folklore and the alternative, RouterInterp-style* (a box or a bold sentence in the introduction):
  - "Router hypothesis: gradient-based attribution fails on MoEs because top-k routing is discrete and frozen in the backward pass."
  - "Coalition hypothesis: attribution fails where effects need several units to act together, in any architecture."
  - Then show that the data separate them: dense siblings fail at the same early sites; in Mixtral and LLaMA-MoE the router plays no part
    in RelP's miss; in Qwen3 the routing channel carries 60-87 % of the early-site error. So the router hypothesis is right *where it
    applies* and is not the main obstacle.
- *Sell the decomposition, not the null.* "We separate what is MoE-specific from what is general" is a contribution (no prior paper had the
  dense siblings and the exact references to do it). Use a stacked-bar figure: error share by cause (routing switches / routing weights /
  linearisation / half rule) per model, MoE and dense side by side. This is the figure that makes "one channel" visible and positive.
- *Make the MoE the instrument* (MoE-X / Bandarkar move): "Because each token uses a few discrete experts, we can patch every expert
  exhaustively and compute exact all-subset Shapley values at the early site, references out of reach in dense models." That sentence
  turns the MoE from villain into the reason the study is possible.
- *Borrow Herbst's design axis.* Plot the routing-channel share (or the early-site miss) against N_A/N and upcycled-vs-scratch across
  Mixtral (0.25, upcycled), LLaMA-MoE v2 (upcycled, top-2 and top-1 + shared), OLMoE (0.125), Qwen3 (0.0625). If the routing channel
  grows with sparsity, the MoE-specific part has a predictor, a stronger statement than "small". If it does not, state that.
- *Reconcile with the routing literature* (RouterInterp's "common objection" paragraph). Routing studies show that an expert *participates*
  in a behaviour; our causal tests show which experts *carry* the answer; the two disagree because routing frequency is not effect.

**Positioning against the three closest papers** (one sentence each for the related-work paragraph):

- *Xu et al. 2611.26075:* "Concurrent work shows that replacing an expert changes later expert choices, which first- and second-order
  estimates miss (Xu et al., 2026). We find the same channel at the early sites where attribution fails under counterfactual patching,
  size it across four MoE families, and show it is not the main source of error: dense siblings fail at the same sites."
- *Herbst et al. 2604.02178:* "Herbst et al. argue that the expert is the natural unit of analysis in MoEs and support expert labels with
  direct logit attribution. We take the expert as the unit and ask which attribution methods find the experts that causally carry a
  behaviour under held-out patching. Late answer-writing experts are found by every method; early experts that act in coalitions are not."
  Our routing-vs-causal finding agrees with their own observation that routing only gives an expert "the opportunity to process the token".
- *Engmann et al. 2606.10703:* "Routing statistics do not predict the effect of ablating an expert (Engmann et al., 2026). We confirm this
  for task-specific paired counterfactuals and show that attribution methods, unlike routing statistics, recover the causally important
  experts (top-20 overlap 0.86-0.96 vs 0.01-0.34)." Mark it as a non-archival workshop paper.

### (e) Borrowable devices

| # | device | source | how we would use it |
|---|---|---|---|
| 1 | Contribution bullets that end in "(cf. Section N)" and carry a number | Herbst §1; RouterInterp §1 | 4-5 bullets mapping one-to-one onto §3-§7 |
| 2 | Named, boxed hypotheses (the folklore and its alternatives) | RouterInterp §1 (Specialisation / DSH / SSH) | "Router hypothesis" vs "Coalition hypothesis" box in the introduction |
| 3 | Related work organised by debates, ending in "our work bridges this gap" | Herbst §2 ("The Debate on Expert Specialization") | paragraphs "Does the router break attribution?", "Are routing statistics attributions?", "What counts as ground truth?" |
| 4 | MoE background in one paragraph plus two equations; one word ("component") for expert and dense FFN | Herbst §3; RouterInterp §2.2 | "unit" = expert, expert at a position, or neuron, and the same for the dense MLP (expert 0), so MoE and dense share notation |
| 5 | Figure 1 = the headline result with MoE / dense colour coding (not a schematic) | Herbst Fig. 1; OLMoE Fig. 1 (frontier) | left: decomposition of the early-site miss by cause, MoE vs dense; right: method scoreboard; or a cost-vs-quality frontier of methods |
| 6 | An MoE design axis as the x-axis of a cross-model figure | Herbst §4.4 (N_A/N) | routing-channel share / early-site miss vs N_A/N, marked upcycled vs scratch |
| 7 | Breadth for cheap measurements, depth on one or two models for expensive ones, said explicitly | Herbst (12 / 3 / 1 models) | scoreboard on all 10 models; Shapley at the early site on 2-3; Mixtral L0E002 dossier on one |
| 8 | A matched-random or control row in every causal claim | Super Experts (random pruning of equal size); Herbst (control prompts, random-expert baseline) | matched-random sets in every add-back curve and table |
| 9 | "A common objection to this picture is ..." paragraph that reconciles conflicting MoE evidence | RouterInterp §6 | reconcile routing-label studies (SteerMoE, Bandarkar, Do et al.) with our routing-vs-causal result |
| 10 | A preliminary / motivating study before the main method section | MoE-X §3 | one task, one model: all methods agree on L44E069-type writers, diverge at the subject-token layer-0 site |
| 11 | Tie the MoE-specific object to a known dense mechanism | Super Experts (massive activations, attention sinks) | Mixtral L0E002 = Mistral-7B's first MLP copied by upcycling; the router picks one copy for nouns |
| 12 | "N properties specific to MoEs" block, one subsection and one figure each | OLMoE §5.1-5.4 | §5 "What the router adds": routing channel / routing statistics / upcycled experts / zero-baseline super experts |
| 13 | Practitioner suggestions as a closing section | Lo et al.; Cross-layer (prefetching) | checklist: method by cost, test by claim, size as a share of active units |
| 14 | A hedged, conditional conclusion stated as a finding | Lu et al. ("depends on the model and protocol") | "the routing channel is large in Qwen3 and absent in Mixtral / LLaMA-MoE" as a result, not an apology |
| 15 | A limitations paragraph that names scale and what is *not* claimed | Herbst §7 | "8x22B on SVA only; no model above 141B; we do not claim the routing channel is negligible in every MoE" |
| 16 | Expert naming convention stated once | Herbst ("M-L0-E0") | state 0-based L·E· naming in §2 |

---

## 4. Gaps and what to do next

- **Reviews.** None were read (OpenReview blocked). With `api2.openreview.net` allowed, fetch forums `v5Yl9V8rJs` (SteerMoE), `BqyPLOkxFY`
  (Cross-layer routing), the Super Experts and Multilingual Routing forums (ids via their iclr.cc poster pages 10010189 / 10008774),
  `xXTkbTBmqq` (OLMoE, id from a papers.cool link), Monet (`10gw1SHY3p` or `1Ogw1SHY3p`; two spellings seen in search results), and
  `6QERrXMLP2` (MoE-X, if ICML 2025 reviews are public). Read the weaknesses and the meta-review. Rejected or withdrawn ICLR 2025 / 2026
  submissions on MoE interpretability would be even more informative and can only be found on OpenReview.
- **ICLR full texts** (SteerMoE, Super Experts, Cross-layer routing, Multilingual Routing) were reconstructed from snippets. Section titles
  are partial and figure counts are unknown. arXiv HTML access would complete them in minutes.
- Oral / spotlight status known only for OLMoE (Oral). Herbst's ICML 2026 status beyond "poster page" was not found.
- The double-blind issue: a web search for Lu et al. returns the team's public repository with the reproduction summary (section 1.11).

## Sources (accessed 2026-12-07)

- Herbst et al., ICML 2026 camera-ready: https://raw.githubusercontent.com/mlresearch/v306/main/assets/herbst26a/herbst26a.pdf ; https://proceedings.mlr.press/v306/herbst26a.html ; https://icml.cc/virtual/2026/poster/61679 ; https://github.com/jerryy33/MoE_analysis
- RouterInterp, ICML 2026 camera-ready: https://raw.githubusercontent.com/mlresearch/v306/main/assets/lasy26a/lasy26a.pdf ; https://proceedings.mlr.press/v306/
- MoE-X, ICML 2025 camera-ready: https://raw.githubusercontent.com/mlresearch/v267/main/assets/yang25ag/yang25ag.pdf ; https://icml.cc/virtual/2025/poster/46377
- SteerMoE: https://iclr.cc/virtual/2026/poster/10006841 ; https://openreview.net/forum?id=v5Yl9V8rJs ; https://github.com/adobe-research/SteerMoE ; https://arxiv.org/html/2509.09660 (via search snippets)
- Super Experts: https://iclr.cc/virtual/2026/poster/10010189 ; https://mlanthology.org/iclr/2026/su2026iclr-unveiling/ ; https://arxiv.org/html/2507.23279 (via search snippets) ; https://github.com/ZunhaiSu/Super-Experts-Profilling
- Cross-layer routing: https://iclr.cc/virtual/2026/poster/10010907 ; https://proceedings.iclr.cc/paper_files/paper/2026/file/3efdd3cd3d70da09ec6ed3b3d17d2fd5-Paper-Conference.pdf (via search snippets) ; https://mlanthology.org/iclr/2026/li2026iclr-understanding/
- Multilingual routing: https://iclr.cc/virtual/2026/poster/10008774 ; https://huggingface.co/papers/2510.04694 (via search snippets)
- OLMoE: https://iclr.cc/virtual/2025/oral/31734 ; https://proceedings.iclr.cc/paper_files/paper/2025/file/9b224ace8963c9385ad5e2b5c9039b97-Paper-Conference.pdf (via search snippets)
- Monet: https://iclr.cc/virtual/2025/poster/31204 ; https://github.com/dmis-lab/Monet
- Lo et al.: https://aclanthology.org/2025.findings-naacl.251/ ; https://github.com/kamanphoebe/Look-into-MoEs
- Lu et al.: https://aclanthology.org/2026.emnlp-main.1422/
- Knowledge localization: https://arxiv.org/pdf/2603.17102 (via search snippets)
- Mixture of Parrots: https://iclr.cc/virtual/2025/poster/30684
- Ye et al.: https://iclr.cc/virtual/2026/10022305
- Team notes: `docs/lit/moe_attribution_novelty.md` (Xu, Engmann, Herbst, Lu, Li, cross-layer), `docs/lit/moe_specialisation.md` (Bandarkar, RouterInterp, OLMoE, Lo, SteerMoE), `docs/lit/early_experts.md` (Su et al.)
