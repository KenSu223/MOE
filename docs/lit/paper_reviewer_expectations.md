# Reviewer expectations for the MoE attribution paper: ICML 2027 rules and lessons from public reviews

Written 2026-12-07 by a research sub-agent for the Phase 10 paper. The report has two parts:
- Part A checks the ICML 2027 rules on icml.cc and gives the status of COLM 2027 and NeurIPS 2027.
- Part B reads the public reviews of 14 analogue papers (ICLR 2024-2026, NeurIPS 2024-2025, COLM 2024, BlackboxNLP 2024) and turns them into the objections we should expect under each candidate storyline:
  - S: a benchmark of attribution methods on MoEs.
  - B: insight first.
  - C: evaluation methodology.

Nothing here was run on the GPU. Only this file was written.

## Verification tags

Every claim carries one of these tags:
- **[seen at X]**: I read it myself on the page or in the file X. The abbreviations below stand for the full URLs.
- **[from search snippet]**: taken from a search-engine result snippet only.
- **[unverified]**: my inference, or a memory I could not check.

| Abbreviation | Full source |
|---|---|
| CFP | https://icml.cc/Conferences/2027/CallForPapers |
| AUTH | https://icml.cc/Conferences/2027/AuthorInstructions |
| REV | https://icml.cc/Conferences/2027/ReviewerInstructions |
| TYPES | https://icml.cc/Conferences/2027/ContributionTypes |
| QUOTA | https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas |
| GENAI | https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors |
| POS | https://icml.cc/Conferences/2027/CallForPositionPapers |
| DATES | https://icml.cc/Conferences/2027/Dates |
| BLOG | https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/ |
| PC:<file> | papercopilot/paperlists, file `<file>` (git clone of github.com/papercopilot/paperlists; ratings as `;`-joined lists in ascending order) |
| HF:nhop | https://huggingface.co/datasets/nhop/OpenReview (OpenReview notes; ICLR 2024, COLM 2024, BlackboxNLP 2024) |
| HF:i25 | https://huggingface.co/datasets/smallari/openreview-iclr2025-peer-reviews-RAW |
| HF:i26 | https://huggingface.co/datasets/JerMa88/ICLR_Peer_Reviews_2026 |
| HF:nips | https://huggingface.co/datasets/djroytburg/NeurIPS-2023-2025 |
| HF:raw | https://huggingface.co/datasets/P0u4a/openreview_raw (NeurIPS 2024 D&B, including rebuttals) |

All HF sources were read through `datasets-server.huggingface.co/filter` and searched by OpenReview forum id.

How the sources were reached:
- **OpenReview itself.** Direct access was blocked. api2.openreview.net returned 403 "ChallengeRequiredError", and the forum pages redirect to a Cloudflare Turnstile challenge. I did not try to get around this.
- **Review texts.** They therefore come from Hugging Face mirrors of OpenReview, and the scores come from papercopilot.
- **Network.** Reaching icml.cc and these mirrors needed two network-allowlist changes for this session's environment, both approved by the user through the permission prompt.
- **Not found.** ICML 2026 review texts (for example Arora et al., "The Expert Strikes Back") are in none of the mirrors I tried. For ICML 2026 only the scores are available. Miller et al., COLM 2024 ("Circuit faithfulness metrics are not robust") was not found in HF:nhop.

---

## Part A. ICML 2027 rules

### A.1 Core facts

| Item | Rule | Tag |
|---|---|---|
| Edition, place, dates | 44th ICML, Rio de Janeiro, July 31 - August 6, 2027 | [seen at CFP], [seen at BLOG] |
| OpenReview account | Recommended by Dec 31, 2026 AOE. Accounts without an institutional email can take up to two weeks to activate. | [seen at CFP] |
| Submission site opens | Jan 8, 2027 | [seen at CFP] / [seen at DATES] |
| Abstract deadline | **Jan 14, 2027, 11:59 PM AOE**. The author list is fixed from then on (reordering allowed). Placeholder abstracts may be removed. | [seen at CFP], [seen at DATES] |
| Full paper deadline | **Jan 22, 2027, 11:59 PM AOE**, strict, no extensions | [seen at CFP], [seen at DATES] |
| Supplementary material | No separate deadline. It is submitted with the paper. | [seen at CFP] |
| Pending change | "ICML is planning to make some updates to the submission process (but not the submission format). We will announce them by December 15, please stay tuned." **Re-check after 2026-12-15.** | [seen at CFP] |
| Two-stage review | ACs flag clear rejects before reviewer assignment, and an SAC must confirm. "when in doubt, papers go to full review". First-stage rejections are notified "by February 23, 2027 with a short justification". | [seen at CFP], [seen at BLOG] |
| Reviewing timeline | Bidding Feb 5-11. Reviewing Feb 24 - Mar 16. Reviewer-author discussion Apr 7-13. Reviewer-AC discussion Apr 14-22. Notification May 3, 2027. Camera-ready May 28. | [seen at REV], [seen at DATES], [seen at AUTH] |
| Page limit | "8 pages for the main paper, with unlimited pages for references, the impact statement, and appendices". Camera-ready gets one extra page (9). | [seen at CFP], [seen at AUTH] |
| Over-length | Automatic rejection. LaTeX only. PDF at most 50 MB at submission, 20 MB at camera-ready. | [seen at AUTH] |
| Template | `icml2027.zip` style files; camera-ready uses `\usepackage[accepted]{icml2027}` | [seen at AUTH] |
| Double blind | "Authors are allowed to post versions of their work on preprint servers such as arXiv". "Under no circumstances should the work be advertised as an ICML submission". The submitted version must not refer to the non-anonymised version. Talks are allowed. | [seen at CFP] |
| Code | Encouraged: "Reproducibility of results and easy availability of code will be taken into account in the decision-making process." Submit as an anonymised zip (author names and licenses removed), or as an anonymous GitHub repo "on a branch that will not be modified after the submission deadline". No links to non-anonymised repositories. No acknowledgements in the submission. | [seen at AUTH] |
| Concurrent work | "Works made public less than two months before the full-paper deadline are considered concurrent". Discussing them is welcome but not required. | [seen at AUTH], [seen at CFP] |
| Dual submission | No paper identical or substantially similar to work published, accepted, or under review elsewhere. "Any concurrent ICML submissions with an overlapping set of authors will also be treated as prior work". Workshops without archival proceedings are fine. | [seen at CFP] |
| Quotas | At most 20 submissions per author. Each submission designates one author as reciprocal reviewer; one author can be designated for at most 6 submissions. At most one submission in which no author is an eligible reciprocal reviewer. Authors with 3 or more submissions must serve on the program committee. Quota violations still present at the full-paper deadline lead to random desk rejection of the excess submissions. | [seen at QUOTA], [seen at CFP], [seen at BLOG] |
| Reciprocal reviewer eligibility | At least one paper accepted by Jan 14, 2027 at an established venue (ICML, NeurIPS, ICLR, UAI, AISTATS, JMLR, TMLR, the ACL family, COLM, CVPR, ...). Workshop and position papers do not count. The reciprocal reviewer must review during Feb 24 - Mar 16, 2027. | [seen at QUOTA] |
| Reviewer LLM policy | One policy for everyone, equal to ICML 2026 "Policy B (permissive)". Reviewers may use privacy-compliant LLMs to understand the paper and related work and to polish reviews. "Delegating judgement and critique to the LLM ... is not allowed." | [seen at BLOG], [seen at CFP] |
| Author AI disclosure | **Mandatory AI Disclosure Statement** in an unnumbered section next to the Acknowledgements and Impact Statement, before the References. It does not count toward the page limit. Routine editing is exempt. Code generation, literature synthesis, data analysis and drafting with AI must be disclosed. The use "should not, by itself, be treated positively or negatively". | [seen at AUTH], [seen at GENAI], [seen at BLOG] |
| Impact Statement | Required, before the References, not counted toward the page limit. A default one-sentence statement is allowed verbatim. | [seen at CFP] |
| Lay summary | Required at camera-ready, entered in OpenReview | [seen at CFP], [seen at AUTH] |
| Self-ranking | Required from authors with several submissions. Visible only to PCs; ACs see a coarse disagreement measure. | [seen at CFP] |
| Conflict-of-interest paragraph | Needed at camera-ready if a paper evaluates a model of an author's employer | [seen at AUTH] |
| Rebuttal | "There are three rounds in the author-reviewer discussion (rebuttal, reviewer follow-up, author follow-up), each limited to 5000 characters." Responses become visible to reviewers only after the response period. "There is no option to upload a revised version of the paper during the author feedback period." No non-anonymised or shortened URLs. Normally 3 reviews. | [seen at REV], [seen at AUTH] |
| Public reviews | After decisions, the reviews and meta-reviews of accepted papers and of opted-in rejected papers are made public | [seen at REV], [seen at AUTH] |
| Review form | Soundness, presentation, significance and originality on 1-4. Overall 1-6 (6 Strong Accept ... 4 Weak accept ... 1 Strong Reject). Confidence 1-5. A final justification after the rebuttal. | [seen at REV] |
| Originality guidance | "a work that provides novel insights by evaluating existing methods, or demonstrates improved understanding is also equally valuable." | [seen at REV] |

### A.2 Contribution types (new for ICML 2027, all in the main track)

The types are General, Theory, Application-driven, Concept and Feasibility, Negative Results, "Datasets, Evaluations and Benchmarks" (DEB) and Position papers [seen at CFP], [seen at TYPES]. They were introduced at NeurIPS 2026 and are extended at ICML 2027 by DEB and Position papers [seen at BLOG]. The authors select the type. Reviewers evaluate the paper against that type, and a reviewer who thinks another type fits better tells the AC confidentially [seen at REV].

DEB, verbatim excerpts [seen at TYPES]:
- The type is for papers whose "primary contribution advances the resources, methods, or scientific understanding used to evaluate machine learning systems".
- Examples it lists:
  - "developing new evaluation methodologies or metrics"
  - "auditing or stress testing machine learning systems"
  - "identifying limitations, contamination, saturation, bias, or failure modes in widely used benchmarks or evaluations"
  - "conducting substantive data centric or evaluation focused empirical analyses that lead to new scientific understanding"
- "does not need to introduce a new learning algorithm".
- "Authors should clearly state what scientific claims the dataset, benchmark, or evaluation supports and explain the assumptions and limitations under which those claims hold."

Reviewer guidance for DEB [seen at REV]:
- Soundness: "Does the paper state clearly which scientific claims ... the evaluation supports, and are these claims well supported (e.g., ... validity of metrics ...)? Are assumptions and limitations stated?"
- Presentation: "Is the resource documented well enough to be understood and reused".
- Significance: "Does the contribution improve how ML systems are evaluated or understood?"
- Originality: "Does it measure something not measured before, measure it more reliably, or reveal failures of existing evaluations?"

Negative Results [seen at TYPES]:
- "a rigorous and informative negative finding that changes our understanding of an important question".
- "A failed experiment alone is not sufficient."
- "The originality and significance bar for Negative Results contributions is high."

Requests for more evidence [seen at TYPES]:
- "A paper should not be penalized for lacking a form of evidence that is not necessary to establish its primary contribution".
- Reviewers should also not ask for evidence that "would effectively require the authors to turn the submission into a different type of contribution".

Position papers [seen at POS]:
- Main track, type "Position Paper".
- The title starts with "Position:".
- A required "Alternative Views" section.
- No impact statement or lay summary.

This is not a fit for us.

### A.3 Other venues

| Venue | Status | Tag |
|---|---|---|
| COLM 2027 | Not announced. colmweb.org now says COLM "has moved" to colm.cc. COLM 2026 had its abstract deadline on Mar 26 and its paper deadline on Mar 31, 2026 (conference Oct 6-9, 2026, San Francisco). | [seen at https://colmweb.org] for the move; [from search snippet] for the 2026 dates and the "not announced" status |
| NeurIPS 2027 | Only "2027 -- Europe" is listed. The 2027 Dates and CallForPapers pages return 404. One third-party site gives abstract May 14 / paper May 21, 2027, unconfirmed. NeurIPS 2026 had abstract May 4 / paper May 6 and an Evaluations & Datasets track. | [seen at https://neurips.cc/Conferences/FutureMeetings], [seen at neurips.cc/Conferences/2027/Dates (404)]; [from search snippet] for the third-party and 2026 dates |

What the calendar implies [unverified; inferred from the dates above]:
- A first-stage ICML rejection (Feb 23) arrives before the likely COLM deadline (late March), so such a paper could move to COLM.
- A paper in full review is decided on May 3, after the likely COLM deadline but before the likely NeurIPS deadline. ICML -> NeurIPS 2027 is therefore the natural fallback chain.
- Submitting to ICML and COLM at the same time breaks the dual-submission rule.

### A.4 What the rules imply for this paper

These are inferences from Part A, all [unverified] as advice.

1. **The contribution type is a strategic choice.**
   - DEB explicitly values "reveal failures of existing evaluations" and evaluation-driven understanding, and does not require a new method. That disarms the most common objection to evaluation papers in Part B: "no new method", "light on novelty", "workshop paper".
   - Storylines S and C fit DEB; storyline B fits General.
   - Negative Results is a poor fit: our results are mixed (methods transfer for late experts), and the bar is stated as high.
2. **Nothing can be added after submission.** No revised PDF is allowed during the rebuttal, and each rebuttal round is limited to 5000 characters (about 700-800 words). Every control a reviewer is likely to ask for must therefore already sit in the appendix: AtP*, a DeepSeek-style model, random and bottom-K rows, CIs, cost. Prepare a compact table set in advance that can be quoted in plain text.
3. **Reviews of accepted papers become public.** The tone of the Arora et al. reproduction matters beyond the decision.
4. **Anonymity.**
   - The code must be submitted as an anonymised zip, or on a frozen anonymous branch, never as a link to the project's own repository.
   - An upstream bug report to the RelP authors (decision D6) filed under a personal account before or during review could de-anonymise us to likely reviewers. Their area is ours, and their paper is an ICML 2026 Spotlight [seen at PC:icml2026]. The policy does not forbid such a report; this is a judgement call for the user.
5. **The AI disclosure is mandatory and should be specific.** This project used AI agents for code, analyses, literature synthesis and drafting. The disclosure should also say how results were verified: bit-identical checks against HF, the cross-check with the authors' code, and the bf16 noise floor.
6. **Concurrent work** (public after about 2026-11-22) need not be discussed. Older close preprints must be discussed:
   - arXiv 2610.24521 (RelP on Gemma 4) and 2605.23080 (IG on OLMoE) are older than two months [unverified dates, inferred from the arXiv numbers].
   - Check the posting date of arXiv 2611.26075 (the routing channel under expert replacement): numbered November 2026, it may fall on either side of the cutoff.
7. **Splitting the work into two ICML submissions** (for example a separate Arora reproduction) would make each "prior work" for the other ("concurrent ICML submissions with an overlapping set of authors").
8. **Camera-ready COI.** If any author works for Alibaba (Qwen), Mistral, AI2 (OLMoE) or Meta (Llama), add the COI paragraph at camera-ready.

---

## Part B. What reviewers of analogue papers objected to

### B.1 Score scales (needed to read the numbers)

- ICLR 2024 / 2025: 1-10. ICLR 2026: on the 0/2/4/6/8 grid, as stored in HF:i26 [seen at HF:i26 rows].
- NeurIPS 2024: 1-10.
- NeurIPS 2025 and ICML 2027: 1-6 [seen at REV for ICML 2027]. For NeurIPS 2025 I read the values in HF:nips. That the scale is 1-6 is [unverified], but it is consistent with the values seen.
- ICML 2026: the papercopilot "recommendation" field. Its scale is [unverified], but it is consistent with 1-6.
- COLM 2024: 1-10.

### B.2 Digests of the analogue papers

Ratings come from PC files unless an HF tag is given. Quotes are verbatim from the HF dumps, checked with grep against the downloaded text. The dumps show titles and forum ids only, so author names are given from memory [unverified].

**1. Zhang & Nanda, "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods", ICLR 2024 Poster (forum Hf17y6u9BC).**
- Scores: 6;6;8 [seen at PC:iclr2024]. One reviewer: "I have raised my score to an accept (8)" [seen at HF:nhop].
- Analogue: the closest model of an evaluation-of-methods paper.
- Meta-review: weaknesses "centered on the impact of the work - whether these hyperparameter issues are a real problem in practice and whether the analysis ... is 'enough' or if there should be some kind of methods component" [seen at HF:nhop].
- Criticisms [seen at HF:nhop]:
  - "My biggest concern is relevance to the community: other than Meng et. al, are there other papers using gaussian noise?"
  - "the recommended course of action (STR) can be more difficult to actually implement"
  - "it feels a bit light on the novelty"
  - "it might be a good fit for a workshop"
  - "Are the methods at least consistent within themselves?"
- Rebuttal [seen at HF:nhop]:
  - "while the main contribution of our work may be unglamorous, we believe it is crucial as it provides the rigor for the field moving forward"
  - a posted list of about two dozen papers that use activation patching
  - added definitions and an appendix.
- Lesson: an evaluation paper is judged on (a) whether the problem matters in practice and (b) whether it offers something actionable. The authors defended prevalence with a list of papers.

**2. Adithya Bhaskar et al., "Finding Transformer Circuits With Edge Pruning", NeurIPS 2024 Spotlight (8oSY3rA9jY).**
- Scores: 3;7;8;8 [seen at PC:nips2024].
- Criticisms [seen at HF:nips]:
  - The objective was not matched across methods: "both EAP and ACDC originally use logit difference as the optimization objective. Therefore, I am concerned that this is not an apples-to-apples comparison with prior work."
  - "circuit metrics may be misleading". The reviewer asks for node / edge IoU against the manual circuit.
  - "Could Edge Pruning scale to neuron or subspace-level components?"
  - The score-3 reviewer questions novelty against the pruning literature.

**3. Maximilian Li & Lucas Janson, "Optimal ablation for interpretability", NeurIPS 2024 Spotlight (opt72TYzwZ).**
- Scores: 4;8;8;9 [seen at PC:nips2024].
- Praise: "The paper is ambitious in a way rarely seen in ML papers" [seen at HF:nips].
- Criticisms [seen at HF:nips]:
  - "Importance is not well-defined concept in causation"
  - Counterfactual patching is defended because it "selects *known* counterfactual inputs".
  - "The paper suffers from trying to do so much in nine pages". The reviewer suggests dropping the third case study.
  - The score-4 reviewer: "Novelty concerns ... e.g., https://arxiv.org/abs/2309.16042 also focus on systematically evaluating activation patching".
  - Same reviewer: "given that the proposed method explicitly optimizes for ablation loss minimization, it is unclear why making this the primary evaluation metric ... is insightful".
- Lesson: ambition is rewarded, but page pressure, an undefined "importance" estimand, and evaluating on the metric one optimises are recurring attacks.

**4. Claudia Shi et al., "Hypothesis Testing the Circuit Hypothesis in LLMs", NeurIPS 2024 Poster (5ai2YFAXV7).**
- Scores: 6;6;7 [seen at PC:nips2024].
- Criticisms [seen at HF:nips]:
  - "the proposed tests are either too stringent, or can be sensitive to the circuit size and the choice of the reference distribution"
  - redundancy and multiple circuits
  - the effect of different choices of activation patching
  - node granularity.

**5. "Rethinking Circuit Completeness in Language Models: AND, OR, and ADDER Gates", NeurIPS 2025 Poster (1WkolvkTVi).**
- Scores: 2;4;4;4;5 [seen at PC:nips2025].
- Relevance: our test analysis cites its "Chen et al. Cor. 1".
- Criticisms [seen at HF:nips]:
  - Corollaries "are described not quite rigorously, but rather using high-level arguments using intuition"
  - "All experiments are done on GPT2-small"
  - "is there a statistically significant difference ...? I would hope to see error bars"
  - missing citations "for linear estimation: EAP-IG ... and AtP*"
  - "it is more or less accepted that previous approaches to completeness evaluation are problematic, but ... there has been no empirical or critical examination of this. I believe this work could have taken that step."
- Lesson for us: if we lean on its AND/OR corollary, we should state and prove it ourselves. That reviewer also explicitly wanted a critical empirical examination of completeness measures, which is our storyline C.

**6. "EAP-GP: Mitigating Saturation Effect in Gradient-based Automated Circuit Identification", NeurIPS 2025 Poster (lGyXq0LOeQ).**
- Scores: 2;5;5;5 [seen at PC:nips2025].
- Criticisms (mostly from the score-2 reviewer) [seen at HF:nips]:
  - It "does not provide any new insights into the interpretation of LMs ... such work risks turning automatic circuit discovery into a leaderboard benchmarking task".
  - It must "empirically show that the method works because of why they say it works".
  - "Syed et al.'s benchmark is not representative of modern models" (RoPE, RMSNorm; use MIB).
  - "This paper needs to compare with AtP*".
  - "How ubiquitous is the saturation effect within a model, across models, across tasks?"
- The other reviewers raised run variability, evaluation on a test set, cost relative to EAP-IG, and whether ground-truth circuits are questionable [seen at HF:nips; paraphrased].
- Lesson: this is the most direct template for objections to storyline S.

**7. "SAFEx: Analyzing Vulnerabilities of MoE-Based LLMs via Stable Safety-critical Expert Identification", NeurIPS 2025 Poster (VwsXmcMyg5).**
- Scores: 3;4;5;5 [seen at PC:nips2025].
- Criticisms [seen at HF:nips]:
  - "the core finding ... mirrors conclusions from prior studies on dense models ... what unique safety challenges are intrinsic to MoE models, beyond this structural analogy?"
  - "If one were to analyze the safety attribution at the neuron level within experts, would the results be distinguishable from those observed in dense architectures? This could clarify whether the MoE-specific framing is essential or incidental."
  - Disabling experts may reflect "broader harm to the model's overall functionality".
- Lesson: the canonical "is it really about MoE?" objection, which applies to us directly.

**8. Hanna, Pezzelle, Belinkov, "Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms" (EAP-IG), COLM 2024 Poster (TZ0CCGDcuT).**
- Scores: 6;7;8 [seen at PC:colm2024].
- Meta-review: "simple yet effective, which reviewers found 'elegant'"; "There were concerns about how faithfulness was quantified" [seen at HF:nhop].
- Criticisms [seen at HF:nhop]:
  - Faithfulness is "**conditioned on** zero-ablate or mean-ablate interventions"
  - "there is a potential 'hydra-effect,' where multiple circuits exist"
  - The claim that few IG steps suffice "is based on a set of toy tasks".
  - "EAP-IG is limited by the need of such pre-defined pairs ... confidence intervals should be reported".
- Lesson: our main method winner comes from this paper. Its reviewers' doubts (ablation type, number of steps, pairs) are exactly what we can now answer at scale.

**9. Syed, Rager, Conmy, "Attribution Patching Outperforms Automated Circuit Discovery", BlackboxNLP 2024 (accepted).**
- Mean normalised score 0.67 [seen at HF:nhop].
- Criticisms [seen at HF:nhop]:
  - "almost identical to" a prior blog post
  - "does not introduce any new methodology"
  - small models, faithfulness not measured [paraphrase].
- Lesson: a method-comparison paper without a new method or mechanism went to a workshop.

**10. Marks et al., "Sparse Feature Circuits", ICLR 2025 Oral (I4e82CIDxv).**
- Scores: 8;8;8;8 [seen at HF:i25].
- Criticisms [seen at HF:i25]:
  - "faithfulness and completeness metrics ... are assessed primarily on grammatical tasks like subject-verb agreement, which may not generalize"
  - "Have you checked when/why these approximations break down? This seems especially relevant for early layers where you note integrated gradients improves accuracy."
  - dependence on SAE quality
  - contrastive pairs [paraphrase].
- Lesson: even a top paper drew the "SVA only" and "where do linear approximations fail, especially early" questions. Our early-site analysis answers the second directly.

**11. "Monet: Mixture of Monosemantic Experts for Transformers", ICLR 2025 Accept (1Ogw1SHY3p).**
- Scores: 8;8;6;6 [seen at HF:i25].
- Criticisms [seen at HF:i25]:
  - "it is important to maybe compare the Monet method with standard MoEs"
  - "A baseline using the ordinary MLP neurons of the LLaMA model would be very valuable".
- Lesson: the expected baselines are dense neurons and standard MoE experts. We have both.

**12. Rejected ICLR 2025 papers that show failure modes.**
- **GIG** ("Decompose the model: ... generalized integrated gradients", avlfmW32qO). Scores 5;3;6;6, Reject [seen at HF:i25].
  - "such idea is quite similar to LRP"
  - single model (ResNet-50)
  - "What is the sensitivity of the method to hyperparameters"
  - "How does GIG compare in computational performance with other attribution methods?"
- **"Fantastic Experts and How to Find Them"** (MoE expert-level sparsification, UUZuwDv8iw). Scores 5;5;3, Reject [seen at HF:i25].
  - "conducted on a single pre-trained MoE model, specifically the Mistral 8x7B Base ... it remains unclear whether these conclusions are gener[alizable]"
  - "Writing style is verbose with low information density".
- **"Scaling Sparse Feature Circuits For Studying In-Context Learning"** (Pa1vr1Prww). Scores 3;6;5;6, Reject [seen at HF:i25].
  - "It seems hard for me to find the main contribution of this paper"
  - only one model
  - missing cost and ablation studies.
  - It was later accepted at ICML 2025 [from search snippet in an earlier step; unverified here].

**13. Li et al., "Understanding Cross-layer Contributions to Mixture-of-Experts Routing in LLMs", ICLR 2026 Poster (BqyPLOkxFY).**
- Scores: 6;6;4;4 [seen at HF:i26].
- It is the closest MoE-interpretability analogue. Our literature notes said its OpenReview pass was "still owed"; this covers its reviews.
- Criticisms [seen at HF:i26]:
  - "The analysis is entirely correlational ... The paper lacks interventional experiments"
  - "$LN(x+y) ≠ LN(x) + LN(y)$ ... So is such decomposition really make sense?"
  - "Missing Attribution Method Comparison: No comparison is made with gradient-based attribution methods or causal intervention methods"
  - "Mixtral's Top-k value of 2 might amplify locality effects"
  - "Does this paper re-find the massive activation phenomenon? ... attention sink"
  - "Underdeveloped Link to 'Super Experts'"
  - "Fragmented Narrative ... it buries the paper's core discovery".
- Lesson: an MoE paper reviewed in 2025-26 was asked for exactly what we have: interventions, attribution baselines, a top-k analysis, and the link to massive activations and super experts. This is evidence that our package matches current expectations.

**14. "Steering MoE LLMs via Expert (De)Activation" (SteerMoE), ICLR 2026 Poster (v5Yl9V8rJs).**
- Scores: 4;6;6;6 [seen at HF:i26].
- Criticisms [seen at HF:i26]:
  - "The selection of experts should be compared against random selection, the bottom K experts, etc."
  - "no comparison to other steering methods (representation engineering, activation patching ...)"
  - "Standard deviations or error bars are missing"
  - "The code is not provided"
  - "The method assumes the availability of paired data which might not be available in practice."

**15. Gupta et al., "InterpBench", NeurIPS 2024 D&B Poster (R9gR9MPuD5).**
- Scores: 5;5;7;7 [seen at PC:nips2024]. One reviewer: "I will update my score to 5" [seen at HF:raw].
- Analogue: a benchmark for interpretability methods.
- Criticisms [seen at HF:raw]:
  - The models "may not fully represent the complexity and challenges faced by large models".
  - "this InterpBench only focus on MI for attention routes. However, there are many different aspects ... neuron level, dictionary level, feature level in SAE".
  - loss-weight hyperparameters undocumented
  - "The experimental results lack relevant explanations ... the inconsistency between the results on INTERPBENCH and previous evaluations is not explained."
- Rebuttal [seen at HF:raw]:
  - framed the benchmark as "a basic 'sanity check' that a circuit discovery algorithm needs to satisfy"
  - added Mann-Whitney U tests with Vargha-Delaney effect sizes and two more methods (EAP, EAP-IG)
  - argued that GPT-2's IOI "is not a *correct circuit*".
- Meta-review: "this benchmark does fulfill an important need in the sense that no similar benchmark exists yet" [seen at HF:raw].

**Scores only.** These are close neighbours and possible reviewer pools; no review text was available.

| Paper | Venue | Decision | Scores | Tag |
|---|---|---|---|---|
| Arora et al., "Language Model Circuits Are Sparse in the Neuron Basis" (OrviwFWcN4) | ICML 2026 | Spotlight | recommendation 4;5;5;5; soundness 2;4;3;3; presentation 2;2;4;3 | [seen at PC:icml2026] |
| "The Expert Strikes Back: Interpreting MoE LMs at Expert Level" (npMOaMWWrW) | ICML 2026 | Poster | 2;3;4;4; originality 3;3;3;2 | [seen at PC:icml2026] |
| "RouterInterp" (rDNCWfRd69) | ICML 2026 | Poster | 3;4;4;4 | [seen at PC:icml2026] |
| "Mechanistic Interpretability as Statistical Estimation: A Variance Analysis" (Z7KqxFpWzN) | ICML 2026 | Poster | 4;4;5;5 | [seen at PC:icml2026] |
| "Certified Circuits" (IU0c9sP5b5) | ICML 2026 | Poster | 4;4;5;5 | [seen at PC:icml2026] |
| MIB (sSrOwve6vb) | ICML 2025 | Poster | 3;3;3;4 | [seen at PC:icml2025] |
| "Two Experts Are All You Need for Steering Thinking" (x7fCiuCCAu) | NeurIPS 2025 | Poster | 4;4;4;5 | [seen at PC:nips2025] |
| CD-T, contextual decomposition circuits (41HlN8XYM5) | ICLR 2025 | Accept | 5;6;8; one reviewer: "discuss the practical utility" | [seen at HF:i25] |

Reading of the table [unverified]: in 2026 MoE-interpretability papers are accepted at ICML with mid scores (around 3-4 of 6). An expert-level MoE interpretability paper was accepted with one score of 2. The neuron-basis RelP paper got a Spotlight despite soundness 2 and presentation 2 from one reviewer each.

---

## Part C. Objections we should expect, and how to pre-empt them

### C.1 Catalogue of objections

Each objection has three parts:
- **(i) Pattern evidence**: the review quotes from Part B that show it recurs.
- **(ii) Our coverage**: from `results/sections/relp_moe_p10.md` and the Phase 7-9 reports.
- **(iii) Pre-emption**.

Coverage statements are my reading of our reports, not new results.

**O1. "The MoE framing is incidental; the findings mirror dense models."**
- (i) SAFEx: "mirrors conclusions from prior studies on dense models" and "whether the MoE-specific framing is essential or incidental". Monet: "compare ... with standard MoEs", "ordinary MLP neurons". Cross-layer routing: "re-find the massive activation phenomenon?".
- (ii) Partly, and our own results sharpen the attack:
  - Every MoE family has a dense sibling: Mistral-7B, Qwen3-4B, Llama-3.1-8B, the LLaMA-MoE parent.
  - The early-site failure is NOT MoE-specific (Llama-3.1-8B; binding in five models).
  - What is MoE-specific: the routing channel in Qwen3, which a frozen router hides; routing statistics do not rank causal importance; upcycling explains Mixtral L0E002; sizes on an E/k scale.
  - Phase 9's "MoE neurons are more task-specific" contrast did not generalise.
- (iii) Make the dense-vs-MoE comparison a column in the main results table.
  - State in the intro which findings are general and which are MoE-specific.
  - Frame the MoE angle as "practitioners attribute at expert level and read routing statistics as attributions; we test whether that is safe". The question is MoE-specific even when the answer is "same as dense, except one channel".
  - Pose SAFEx's question in the paper and answer it.

**O2. "What is the ground truth? Your reference (exhaustive patching) is itself unreliable."**
- (i) Optimal ablation: "Importance is not well-defined concept in causation". Have Faith: faithfulness "conditioned on" the ablation type. Edge Pruning: "circuit metrics may be misleading". InterpBench rebuttal: the IOI circuit "is not a *correct circuit*".
- (ii) Yes.
  - Methods are judged as selectors by held-out set-level interventions: rescue, keep and remove with matched random rows.
  - Single-patch agreement is deliberately not the criterion: we measured a bf16 noise floor, amplified by routing near-ties, and blindness to coalitions.
  - An all-subset Shapley reference covers the early sites.
- (iii) Define the estimand formally in section 2: the held-out effect of the top-K set under three interventions.
  - Explain in one paragraph why single-patch agreement is not used, with the noise-floor figure.
  - Keep "importance" out of the text; use "the effect of intervention X on metric Y".

**O3. "Too much; fragmented; the main contribution is hard to find."**
- (i) Optimal ablation: "trying to do so much in nine pages". Cross-layer: "Fragmented Narrative ... buries the paper's core discovery". Scaling SFC: "hard for me to find the main contribution". Fantastic Experts: "low information density".
- (ii) This is our highest presentation risk: 10 models, 16 tasks, about 10 methods, 3-4 tests, 3 granularities, plus an Arora reproduction and the L0E002 dossier, in 8 pages.
- (iii) One thesis sentence, 3-4 numbered claims, one figure per claim. Everything else goes to the appendix.
  - Reduce the Arora reproduction and the LLaMA-MoE family to a paragraph each in the main text.
  - Fix the vocabulary once (rescue / keep / remove, or MIB's CPR / CMD) and never vary it.

**O4. "A leaderboard without insight; show the winner wins for the reason you state."**
- (i) EAP-GP: "risks turning automatic circuit discovery into a leaderboard benchmarking task", "empirically show that the method works because of why they say it works". Syed et al.: "does not introduce any new methodology". Zhang & Nanda meta-review: "whether the analysis ... is 'enough' or if there should be some kind of methods component".
- (ii) Yes.
  - The mechanism: the early site is a coalition (threshold or AND) game. IG over the inputs tracks Shapley values (Pearson 0.93 vs single patches 0.38 and RelP 0.19-0.35 in Mixtral-8x22B), with an Owen-multilinear explanation.
  - A methods component: RelP-cf, and 2-step IG within 0.05 of the best.
- (iii) Lead with the mechanism and let the leaderboard support it.
  - Show across cells that the size of the early-site effect predicts the IG-RelP gap. That answers EAP-GP's "how ubiquitous" question.
  - Put the cheap repair in the main text.

**O5. "Missing baselines; comparisons not like-for-like."**
- (i) EAP-GP: "This paper needs to compare with AtP*". Rethinking completeness: missing "EAP-IG ... and AtP*". Edge Pruning: "not an apples-to-apples comparison". SteerMoE: "compared against random selection, the bottom K experts". Cross-layer: "No comparison ... with gradient-based attribution methods or causal intervention methods". Monet: standard-MoE and dense-neuron baselines.
- (ii) Mostly covered: exhaustive patching, attribution patching, RelP and four rule variants, two input-IG forms, IG over the activations, routing statistics, matched random, the dense siblings.
  - Not covered: **AtP*** (Kramár et al. 2024), learned-mask / pruning methods (Edge Pruning, subnetwork probing), edge-level EAP-IG, optimal ablation, and SAE / transcoder feature circuits.
- (iii) Add AtP* or explain why its QK fix does not apply to expert and neuron units (we do not rank attention heads); its GradDrop part would apply. Include bottom-K and random rows in every main curve.
  - A node-level learned mask at expert granularity would answer the pruning school, if GPU time allows [unverified feasibility].
  - State that every method is scored on the same logit-difference metric, the same pairs and the same signed ranking.

**O6. "Limited tasks, models or scale; not representative of modern MoEs."**
- (i) SFC: "assessed primarily on grammatical tasks like subject-verb agreement, which may not generalize". Fantastic Experts: "a single pre-trained MoE model". Cross-layer: "Mixtral's Top-k value of 2 might amplify locality effects". EAP-GP: "not representative of modern models". Rethinking: "All experiments are done on GPT2-small". Have Faith: few IG steps "based on a set of toy tasks".
- (ii) Strong: 6 MoE models in 4 families plus 4 dense ones; 16 tasks; top-k of 1, 2 and 8, shared experts, k varied at layer 0.
  - Gaps: DeepSeek-style fine-grained MoE with shared experts (only LLaMA-MoE top-1+shared and, in earlier phases, Qwen2-57B); Mixtral-8x22B on SVA only; nothing above about 140B; only single-token next-token tasks (no generation, multi-token answers or reasoning); mostly base models.
- (iii) A model table with the routing design: E, k, shared, granularity, upcycled vs from scratch.
  - A one-line rationale for the tasks: they cover syntax, retrieval, binding and in-context tasks.
  - If the engine allows, add one DeepSeek-family or Qwen-MoE model with shared experts [unverified feasibility].
  - List generation and reasoning as limitations.

**O7. "Variance, error bars, held-out evaluation, cost."**
- (i) EAP-GP: run variability, a test set, cost relative to EAP-IG. SteerMoE: "Standard deviations or error bars are missing". Have Faith: "confidence intervals should be reported". Rethinking: "I would hope to see error bars". InterpBench: added Mann-Whitney U tests. GIG: computational comparison.
- (ii) Yes: held-out pairs, bootstrap CIs, matched random rows, a bf16 noise floor, cost in forward-pass equivalents, Kendall W across models.
- (iii) Put CIs on every main curve. Count "best in cell" only where a paired bootstrap separates the methods, and report ties. Put the cost table in the main text.

**O8. "Linearised attributions (norms, frozen router) are invalid; your evidence is correlational."**
- (i) Cross-layer: "$LN(x+y) ≠ LN(x) + LN(y)$", "entirely correlational ... lacks interventional experiments". SFC: "when/why these approximations break down? ... early layers". GIG: "quite similar to LRP".
- (ii) Yes.
  - Every claim is scored by interventions.
  - The Phase 8 freeze decomposition attributes RelP's error to routing switches, routing weights, expert nonlinearity, the half rule, attention and norms.
  - A rules table covers 7 models.
- (iii) A figure: "where the linearisation breaks, by layer and model". This is literally the question asked of SFC.

**O9. "The metrics are ill-defined or ad hoc (faithfulness, completeness, H)."**
- (i) Rethinking: corollaries "not quite rigorously" argued, and "no empirical or critical examination" of completeness measures. Shi: tests "too stringent, or ... sensitive to the circuit size and the choice of the reference distribution". Have Faith: faithfulness "conditioned on" the ablation. Miller et al., COLM 2024 (title known, review text not found).
- (ii) Yes, and this is central for storyline C.
  - The 2x2 (twin vs mean reference) x (set vs rest replaced).
  - The zero baseline is unusable; the AND / OR explanation.
  - The H-based method order is consistent across models and cells (Kendall W 0.67-0.75).
  - Our mean and the authors' mean give the same order (Spearman 0.96).
- (iii) A definitions box with every test as an equation.
  - Prove the AND / OR statements ourselves rather than citing a criticised corollary.
  - Justify H by its properties and show that the conclusions do not depend on it.
  - Use MIB's names (CPR / CMD) where they apply.

**O10. "The reproduction of Arora et al. is unfair, or the bug claims are wrong."**
- (i) Indirect, [unverified] as a pattern:
  - Reviewers judged a critique of one prior paper by its generality. Zhang & Nanda: "other than Meng et. al, are there other papers using gaussian noise?".
  - The InterpBench reviewers asked for "the inconsistency between the results ... and previous evaluations" to be explained.
  - Arora et al. is an ICML 2026 Spotlight [seen at PC:icml2026], so its authors and their circle are a likely reviewer pool.
- (ii) Strong evidence:
  - Their headline "~200 neurons" claim reproduces on their own model.
  - Their mask-restored RelP equals ours (Pearson 1.000).
  - The IG baseline as released is the plain gradient.
  - The fixed IG beats RelP on Qwen3-4B and trails it narrowly on Llama.
- (iii) Lead with what reproduces. Describe the defects neutrally ("as released" vs "as described"), with the diff in the anonymised supplement.
  - Make model dependence the scientific point, not the bug.
  - Keep "bug" out of the abstract.
  - Decide D6 (an upstream report) with the anonymity trade-off in mind (A.4 item 4).

**O11. "Is this a known MoE phenomenon (massive activations, attention sinks, super experts) or a known result (routing statistics vs causal importance)?"**
- (i) Cross-layer: "re-find the massive activation phenomenon?", "Underdeveloped Link to 'Super Experts'".
- (ii) Yes.
  - Mixtral L1E3 is the super expert, distinct from L0E002.
  - A zero baseline ranks the first-token super experts first in 4 of 6 models.
  - Routing statistics do not rank effect; this is consistent with Engmann et al., cited as prior work.
- (iii) A small table in related work: phenomenon -> our causal test -> result. Credit Engmann et al. and Su et al. explicitly.

**O12. "Practical value: does any of this change what practitioners should do?"**
- (i) Zhang & Nanda meta-review: "whether these hyperparameter issues are a real problem in practice". Zhang & Nanda reviewer: STR "more difficult to actually implement". CD-T: "discuss the practical utility".
- (ii) Yes:
  - 2-step IG is within 0.05 of the best ranking at about 3x RelP's cost.
  - RelP-cf is a single-pass repair.
  - We give recommended tests and a single summary number.
  - Attribution without pairs works with a dataset-mean baseline.
- (iii) A "recommendations" box and a cost-vs-quality frontier figure in the main text.

**O13. "It needs counterfactual pairs."**
- (i) SteerMoE: "assumes the availability of paired data which might not be available in practice". Have Faith: "limited by the need of such pre-defined pairs".
- (ii) Partly.
  - Unpaired attribution with a dataset-mean baseline finds the German experts (OLMoE top 3 identical to the paired test).
  - A zero baseline fails and ranks super experts first.
- (iii) A short subsection or appendix with the unpaired results.

**O14. "Scope of units: no edges, no SAE / transcoder features."**
- (i) Edge Pruning: "scale to neuron or subspace-level components?". InterpBench: "neuron level, dictionary level, feature level in SAE". Shi: node granularity. SAFEx: neuron level within experts.
- (ii) Partly: experts, expert-positions and neurons; no edges or features.
- (iii) Argue that experts (and neurons) are the natural MoE units and the ones the RelP paper uses (nodes = neurons). Name edges and features as future work.

**O15. "Redundancy, multiple circuits, self-repair (hydra)."**
- (i) Have Faith: "hydra-effect, where multiple circuits exist". Shi: redundancy and multiple circuits.
- (ii) Yes.
  - Completeness is blind to OR units.
  - Early units are dominant but redundant: the swap restores 0.97-0.99 of the difference, while mean-ablating them leaves 0.62-1.01 of it.
  - Earlier phases measured self-repair.
- (iii) Name the hydra effect explicitly in the test analysis.

**O16. "Not novel relative to Zhang & Nanda, MIB, Hanna et al., Marks et al. App. H, or the IG theory (Ancona, Owen)."**
- (i) Optimal ablation: "Novelty concerns ... 2309.16042 also focus on systematically evaluating activation patching". Zhang & Nanda: "a bit light on the novelty", "a good fit for a workshop". Syed: "almost identical to" a prior post. GIG: "similar to LRP".
- (ii) Partly.
  - New: expert units on pretrained MoEs with dense siblings; the routing channel; the structural explanation of why the tests disagree; the Shapley reference at early sites; the size axis.
  - Not new: that IG beats attribution patching (Hanna et al.), early-layer failures (Marks et al. App. H), the Owen / Shapley link (Ancona et al.; Dhamdhere et al.).
- (iii) A novelty table against the 8-10 closest works, built from the literature review's novelty table.
  - Claim the increments precisely.
  - Choose the DEB type, whose originality criterion ("measure something not measured before, measure it more reliably, or reveal failures of existing evaluations") fits.

**O17. "Reproducibility: custom engine, no code."**
- (i) SteerMoE: "The code is not provided". InterpBench: undocumented hyperparameters. AUTH: reproducibility "will be taken into account in the decision-making process" [seen at AUTH].
- (ii) The code exists, and every engine is verified bit-identical to the HF forward.
- (iii) An anonymised zip with a verification script and a table of pinned model revisions in the appendix.

**O18. "Do the conclusions depend on analysis choices (K, IG steps, baselines, the Shapley player set, the unit definition)?"**
- (i) GIG: "sensitivity of the method to hyperparameters". SteerMoE: "no principled selection method" for the number of experts. Shi: "sensitive to the circuit size and the choice of the reference distribution". Scaling SFC: asks for an ablation of the L1 value. InterpBench: SIIT weights.
- (ii) Mostly covered:
  - IG steps 2 to 32.
  - Mean, twin and zero baselines.
  - Log-K areas instead of a single K.
  - Two unit definitions (expert-position vs whole expert).
  - Open: the Shapley player set is "units at the changed token in layers 0-2", a design choice.
- (iii) A sensitivity appendix, including a larger or random player set for Shapley.

### C.2 Ranking by storyline

Ratings: severity is H(igh), M(edium) or L(ow). "Covered?" means our existing results answer the objection: Y(es), P(artly) or N(o).

**Storyline S: benchmark of attribution methods on MoEs.** Best type: DEB.

| Rank | Objection | Severity | Covered? | S-specific pre-emption |
|---|---|---|---|---|
| 1 | O1 MoE framing incidental | H | P | Our own result (the failure is not MoE-specific) makes this the S killer. Turn it into a reported finding ("transfers like dense, plus one routing channel") and keep the MoE-only pieces (routing statistics, the router channel, expert units, the E/k size axis) prominent. |
| 2 | O4 leaderboard without insight | H | Y | Put the coalition mechanism in section 3, not the appendix |
| 3 | O5 missing baselines (AtP*, masks, MIB) | H | P | Run AtP*, or argue its inapplicability; add bottom-K and random rows; position against MIB |
| 4 | O6 coverage of modern MoEs | M-H | P | Routing-design table; one shared-expert fine-grained model if feasible |
| 5 | O3 too much content | H | P | Main text: 4 MoE + 3 dense models, 4 task families; the rest in the appendix |
| 6 | O2 reference / ground truth | M | Y | Estimand box and noise-floor figure |
| 7 | O9 metric validity | M | Y | Definitions box and the stability of method orders |
| 8 | O7 stats / cost | M | Y | CIs, significance-aware cell counts, cost table |
| 9 | O17 reusability (DEB presentation criterion) | M | P | Release the harness as a reusable benchmark: tasks, pairs, unit definitions, scripts |
| 10 | O14 granularity | M | P | Scope paragraph |
| 11 | O16 novelty vs MIB / Zhang & Nanda | M | P | Novelty table |
| 12 | O10 Arora reproduction tone | M | Y | Appendix case study, neutral wording |
| 13 | O11 known MoE phenomena | L-M | Y | Related-work table |

**Storyline B: insight first** (the early site is a coalition game; the router adds one channel; upcycling explains L0E002; routing statistics are not attributions). Best type: General.

| Rank | Objection | Severity | Covered? | B-specific pre-emption |
|---|---|---|---|---|
| 1 | O16 insights already known (Hanna; Marks App. H; Ancona / Owen; Engmann) | H | P | State precisely what is new: the coalition structure measured by all-subset patching in pretrained LMs, its prevalence across 10 models, and the router channel. Cite the theory as the tool, not the finding. |
| 2 | O6 do the insights generalise? The coalition game is shown in 3 of 7 models (additive in 3, absent in OLMoE) | H | P | Report the prevalence honestly: additive vs threshold vs AND vs none. Make "which structure, and what predicts it" (the share of the residual difference one unit writes) the finding. |
| 3 | O18 Shapley design choices | H | P | Sensitivity of the game classification to the player set and the baseline |
| 4 | O3 which insight is the main one? | H | P | Pick one headline (coalition games explain the method ranking); the others are supporting |
| 5 | O1 why MoE at all? | M-H | P | B can drop the MoE-specificity claim and present MoEs as the setting where expert-level attribution and routing heuristics are used |
| 6 | O8 linearisation validity | M | Y | Freeze-decomposition figure |
| 7 | O11 relation to super experts / massive activations / upcycling | M | Y | Cite Su et al. and the upcycling literature; L0E002 is new but needs the replication outside our engines in the main text |
| 8 | O2 reference | M | Y | As for S |
| 9 | O12 practical value of the insights | M | Y | Show what to do differently: 2-step IG, RelP-cf, never a zero baseline |
| 10 | O15 hydra / redundancy | M | Y | AND / OR language |
| 11 | O7 statistics | M | Y | As for S |
| 12 | O10 Arora | L-M | Y | Appendix only |

**Storyline C: evaluation methodology** (why rescue, faithfulness and completeness disagree; recommended tests and summary score; failures of existing evaluations, including the Arora baseline). Best type: DEB.

| Rank | Objection | Severity | Covered? | C-specific pre-emption |
|---|---|---|---|---|
| 1 | O16 novelty vs MIB (CPR / CMD), Zhang & Nanda, Miller et al., Hanna et al. | H | P | Our increment is the structural explanation (AND / OR, frozen-rest vs recomputed-rest) with evidence across 10 models, the twin-reference cell, and the failure of the mean reference for role units. Map every metric to MIB's names. |
| 2 | O9 rigour of definitions and claims | H | Y | Formal definitions and our own proofs of the AND / OR statements |
| 3 | O12 does metric choice change conclusions? ("a real problem in practice") | H | Y | Show that method rankings flip between tests and that Arora et al.'s "RelP > IG" flips with a correct baseline. This is the C analogue of Zhang & Nanda's paper list. |
| 4 | O1 why on MoEs? The methodology is generic | M-H | P | Present MoEs as the stress case (routing switches under ablation, E/k sparsity illusions), keeping dense controls in every figure |
| 5 | O2 validation against a planted ground truth | M-H | P | The Shapley reference partly serves. A small planted-coalition sanity check (InterpBench style) would pre-empt "how do you know the tests are right?" [unverified feasibility] |
| 6 | O18 sensitivity of the recommended score H | M | Y | Show method orders under H, G, CMD and per-test areas |
| 7 | O3 presentation | M | P | Organise around one 2x2 figure |
| 8 | O7 statistics | M | Y | As for S |
| 9 | O15 hydra / OR units | M | Y | Central to the explanation; state it in the abstract |
| 10 | O10 Arora as a case study | M | Y | For C, the reproduction is evidence of "failures of existing evaluations", so keep it in the main text but neutral |
| 11 | O6 generality | M | Y | 10 models, 16 tasks |
| 12 | O17 tooling as a reusable resource | M | P | Release the evaluation harness |

### C.3 Overall recommendations (my judgement, [unverified])

1. **Type and storyline.** S or C submitted as DEB is the safer pairing: the type's reviewer guidance removes the "no new method / workshop paper" objection (O16, O4) that hurt Zhang & Nanda's reviews and sent Syed et al. to a workshop.
   - A hybrid is possible: lead with C's question ("why the tests disagree, and what that does to method comparisons"), use S's 10-model comparison as evidence, and use B's coalition mechanism as the explanation.
   - This addresses EAP-GP's "leaderboard" critique and SAFEx's "MoE incidental" critique together.
2. **Freeze the appendix before Jan 22.** No revision is possible during the rebuttal and each round is 5000 characters. AtP* (or its inapplicability), bottom-K and random rows, CIs, the cost table, the sensitivity analyses and the model-design table must all be in the submission.
3. **Answer SAFEx's question in the paper.** It is the single most likely objection to any MoE-interpretability paper in this cycle, and our dense siblings are the best asset against it.
4. **Re-check icml.cc after Dec 15, 2026** for the announced "updates to the submission process".
5. **Watch the concurrent-work cutoff (about 2026-11-22)** when deciding which 2026 preprints must be discussed.

## Appendix: access log and limits

- Official ICML pages were read as fetched HTML converted to text (scratchpad `icml_pages/`). The quotes in Part A were re-checked by grep on 2026-12-07.
- Review texts were read for: Zhang & Nanda; Edge Pruning; Optimal ablation; Shi et al.; Rethinking completeness; EAP-GP; SAFEx; Have Faith; Syed et al.; SFC; Monet; GIG; Fantastic Experts; Scaling SFC; CD-T; cross-layer routing; SteerMoE; InterpBench.
- Rebuttals were visible only in HF:nhop (Zhang & Nanda) and HF:raw (InterpBench). The NeurIPS and ICLR 2025 / 2026 mirrors hold reviews only.
- Not available: ICML 2026 review texts (OpenReview challenge; not in HF:raw; one HF dataset named ICML_2026 dates from January 2026 and was not opened); Miller et al., COLM 2024; MIB reviews.
- All quotes are verbatim from the mirror dumps; spelling errors are the reviewers'. Paraphrases are marked "[paraphrase]" or by the absence of quotation marks.
