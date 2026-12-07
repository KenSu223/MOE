# Novelty check: attribution and circuit discovery on sparse MoE language models

Literature item "novelty check" of the Phase 10 paper plan (`docs/relp_moe_phase10_plan.md`, sections 4.4 and 5.1(c)). Written by the
lit-novelty sub-agent, 2026-11-23/24. Scope: every work that applies attribution, circuit discovery, feature circuits, transcoders / SAEs /
cross-layer transcoders / attribution graphs, path patching, activation patching, causal tracing, direct logit attribution (DLA) or knockout
to a mixture-of-experts (MoE) LANGUAGE model, 2023-2026, including workshop papers, reports and repositories.

Sources searched (2026-11-23/24): arXiv API (35 keyword queries on abstracts, e.g. `abs:"mixture-of-experts" AND abs:"activation patching"`),
arXiv HTML full texts, Semantic Scholar Graph API (citations of six seed papers; 14 keyword searches), web search (Google-like) for
OpenReview / ICLR / ICML / NeurIPS / COLM / ACL pages, the ICML 2026 Mechanistic Interpretability workshop page, LessWrong, Neuronpedia,
Goodfire's research page, GitHub (`gh search repos`). OpenReview PDFs and API were blocked by a bot challenge (HTTP 403), so the ICLR 2026
paper on cross-layer routing contributions could only be read at abstract level (see Gaps).

Status marks: **[read in full]** = the main text (and the appendices named) were read from the arXiv HTML or the primary web page;
**[read: sections]** = the named sections were read; **[abstract]** = abstract / listing page only; **[unverified]** = known only from a
search snippet or another paper's citation. Every number below was seen in the source named; numbers about OUR results come from
`CLAUDE.md` / the Phase 7-9 reports and are marked "ours".

---

## 1. Answers

### 1.1 The close papers, one by one

Format per paper: models; granularity; methods compared; ground truth; tasks; key numbers; overlap with our claims (a)-(h) (listed in 1.2);
what is different.

#### Xu, Zhang, Zhao, Liu (2026-11-19), "Understanding MoE Decisions Beyond Gradients", arXiv 2611.26075 [read in full, incl. appendices A-K]

- **Models:** Qwen3.6-35B-A3B and Gemma4-26B-A4B-it (256 / 128 experts, 8 active), text pathway; main runs in **FP32** (TF32 off, FP64
  accumulation in their compiled response model); earlier BF16 runs reported only in Appendix K.
- **Granularity / intervention:** expert REPLACEMENT at the final prompt position: at one, two or three designated source layers (zero-based
  Qwen 27/31/35, Gemma 17/21/25) one active expert (router rank 8, 4 or 1) is swapped for one of the 16 highest-scoring inactive experts;
  native routing elsewhere. Not a clean/corrupt patch between two inputs, no neurons, no other positions or layers.
- **Methods compared:** first-order attribution patching (AtP, without the AtP* fixes), HVP1 (gradient + second derivative), HVP5 / HVP20
  (multistep, routing recomputed at every sample), IG5 (5-point left-Riemann integrated gradients along the same expert-interpolation path),
  a "fixed response" and "full response" structural model, their predictor (HVP1 + S_natural - S_fixed, a router-recurrence estimate of
  downstream expert re-selection), and a measured-single-sum reference.
- **Ground truth:** effects measured by executing the edited model (exhaustive over a declared candidate pool: 13 interventions per question
  on 158 questions; 32 joint candidates on 24 questions).
- **Tasks:** 158 multiple-choice questions (56 MMLU-Pro, 52 SuperGPQA, 50 HLE); readout = fixed next-token logit contrast (reference answer
  vs highest-scoring competitor).
- **Key numbers:** MAE reduction vs HVP5 60.0 / 63.0 / 61.7 % (Qwen; MMLU-Pro / SuperGPQA / HLE) and 47.4 / 43.0 / 22.4 % (Gemma).
  Recall@5 among 32 joint candidates: Qwen AtP 54.2, HVP5 63.3, theirs 79.2; Gemma 62.5 / 78.3 / 83.3. Holding later expert identities
  fixed in the real model: HVP5 MAE 0.055332 -> 0.000249 (Qwen), 0.121509 -> 0.001385 (Gemma), while mean |effect| keeps 91.2 % / 92.8 %.
  At least one downstream expert set changes in 91.5 % (Qwen) / 83.5 % (Gemma) of joint conditions, mean 3.18 / 2.27 changed layers.
  HVP5 -> HVP20 changes Qwen MAE only 0.05692 -> 0.05691. IG5 is slightly better than AtP (e.g. Qwen MMLU-Pro 0.0629 vs 0.0676). Cost:
  their predictor is MORE expensive than direct execution (Table 7, Qwen: HVP5 219.7 s, forward 2.33 s for 32 candidates). BF16 runs: HVP5
  vs corrected 0.1281 vs 0.1199 (Qwen), 0.1631 vs 0.1396 (Gemma), "smaller relative advantages".
- **Overlap with us:** (c) directly: an intervention on an expert changes later expert selections and derivative-based estimates miss that
  part; fixing later routing makes the gradient estimate nearly exact. This is the same mechanism as our Phase 8 decomposition (Qwen3 early
  site: later top-k switches 60-87 % of RelP's error), shown on two other MoE models. (e) partially: they note BF16 shrinks their gains
  and that finite-precision rounding "requires separate treatment"; they do not study the noise floor of exact patches. (h) partially: they
  compare AtP / IG5 / HVP against exhaustive execution on MoE, but only for expert replacements at three mid layers of the final position.
- **What is different:** no clean/corrupt task pairs, no circuits (no add-back, faithfulness or completeness curves), no RelP, no IG over the
  inputs, no neuron or expert-position granularity, no dense comparison, no early (layer 0-2) sites, readout on MCQ letters only, FP32 only
  for the main claims. Their fixed-routing control keeps 91-93 % of the effect size, whereas our early-site effects are carried MOSTLY by
  later routing (Qwen3 SVA early site) -> our result is a stronger, site-specific version of theirs, and our claim must cite them as prior
  for the mechanism. They do not cite RelP, Arora et al., MIB or Lu et al.

#### Shabalin and Piotrowski (2026-10-17), "Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise", arXiv 2610.24521, NeurIPS 2026 workshop "Interpretability as a Science" [read: abstract, 1, 2.4, 5, 6, Appendix A table 3, C.2, N, O]

- **Models:** 13 transcoders on dense models 1B-27B (main text); MoE only in appendices: Gemma 4 26B-A4B (30 layers, shared expert + 128
  routed, top-8) for bigram probing and Appendix N; Qwen3.5-35B-A3B (shared 512-neuron expert + 256 routed experts of 512 neurons) for MoE
  transcoders (Appendix O); manual inspection of Qwen3-Coder-Next-Base (top-10 of 512) and Qwen3.5-A3B-Base (top-8 of 256).
- **Granularity / methods:** RelP neuron attribution graphs (after Arora et al.), node influence summed per (layer, expert); transcoders vs
  sparsified MLP neurons.
- **Ground truth:** none for the MoE part (no patching comparison); replacement score for the dense attribution graphs.
- **Tasks (Appendix N):** 23 short prompts (code, non-English text, factual recall, sequence continuation, arithmetic).
- **Key numbers (Appendix N):** within a layer the Gini index of per-expert influence averages 0.92 (0.62 if each node's influence is spread
  evenly over its token's eight active experts); 0.88 vs 0.55 on layers with >= 20 routed nodes in every graph; the top routed expert always
  takes a majority of the routed influence; but in most layers routed experts "struggle to achieve above 50 %" of the influence against the
  shared expert, and layers 25-29 prune all routed nodes. Authors call this "preliminary" and possibly "a problem with the formulation of
  attribution graphs". Appendix O: TopK transcoders at layer 26 of Qwen3.5-35B-A3B: 15.8 % (random init) / 30.7 % (neuron init) neuron
  features; recommendation "for MoE models, this practically means not using transcoders at all". Bigram probing: Gemma 4 26B-A4B neurons
  match bigrams in 20.1 % of cases, "much higher than any dense model could hope to achieve".
- **Overlap with us:** RelP neuron graphs on an MoE exist (so "first RelP on MoE" is not claimable). Concentration of a layer's influence in
  one or two experts is compatible with our late-expert findings (a, f). The bigram result is a weak precedent for (g) (MoE neurons more
  specific).
- **What is different:** no ground truth, no method comparison, no frozen-router discussion, no early-site analysis, no tasks with
  counterfactual pairs, a shared-expert model unlike ours.

#### Nguyen (2026; v3 2026-08-26), "The Attribution Contract for Generative Language Models", arXiv 2605.23080 [read: abstract, 1, 4 (all), 4.4, 6, 7, reproducibility]

- **Models:** OLMoE-1B-7B (bf16, A100), plus a "pilot" on Qwen1.5-MoE-A2.7B and Mixtral-8x7B; masked-diffusion Steerling-8B for the process
  contrast.
- **Granularity / method:** embedding-injection IG over the INPUT TOKEN embeddings, zero baseline, right-Riemann, target = sampled-token
  logit; attribution to prompt / generated tokens (feature attribution), not to internal units.
- **Ground truth:** IG's completeness identity; deletion / insertion tests for the ranking.
- **Tasks:** first 120 Natural Questions Open validation questions, greedy answers up to 16 tokens (60 for the routing-floor sweep).
- **Key numbers:** completeness residual with recomputed routing (median) 56 % (n = 20), 121 % (n = 50), 47 % (n = 200); with the top-k
  selection frozen at the real input 37 % (n = 50) -> 17 % (n = 200); frozen below recomputed on 60/60 questions at n = 50 and 57/60 at
  n = 200. Qwen1.5-MoE and Mixtral pilots: "the same qualitative behavior". Despite failed completeness, rankings beat random on 91 %
  (deletion) / 78 % (insertion) of targets; Spearman between residual and faithfulness gap -0.26 / -0.22.
- **Overlap with us:** our "frozen-router path" for IG over the inputs (Phase 9) is the same design choice; their finding that recomputed
  top-k on the path breaks completeness is the input-token analogue of (c). It is the prior work for "freeze the routing on the IG path".
- **What is different:** token attribution, not component or circuit discovery; no ground truth from patching; no method comparison
  besides frozen vs recomputed routing; no internal units, no expert or neuron selection.

#### Engmann, Medeiros Adriano, Giese (2026-06-09/16), "From Observation to Intervention: A Causal Audit of Expert Importance in Mixture-of-Experts Models", arXiv 2606.10703, ICML 2026 Workshop on Philosophy of Science Meets Machine Learning (non-archival) [read in full, main text]

- **Models:** OLMoE-1B-7B-0924, Qwen1.5-MoE-A2.7B, DeepSeek-V2-Lite.
- **Granularity / method:** single routed expert, zero-ablated at one token (shared experts untouched); four observational pruning metrics
  (utilisation, activation norm, mean routing weight when active, activation SD) and a per-token routing-weight control.
- **Ground truth:** per-token loss change under router-aware single-expert ablation (WikiText-2, n = 200 tokens per cell).
- **Key numbers:** 60 metric x layer cells, all |Cohen's d| < 0.23, none significant under their Bonferroni + Wilcoxon rule; per-token
  routing weight predicts importance only at OLMoE layer 15 (d = +0.231, 95 % CI [+0.09, +0.37], p = 0.0013). Progressive ablation in
  OLMoE: removing 7 of 8 active experts at layers 0-9 changes mean loss by < +0.083 nats; layer 15 +0.155 at k = 2, +0.431 at k = 7.
  Single-expert residual displacement grows 41x from layer 0 (0.0041) to layer 15 (0.1697).
- **Overlap with us:** none of our eight claims directly; it supports the plan's analysis "does routing frequency predict causal effect"
  (routing statistics vs patching). Its late-layer concentration in OLMoE agrees with our "late experts carry the effect" (a).
- **What is different:** observational statistics vs ablation, no attribution methods, no tasks with counterfactual pairs.

#### Herbst, Wermter, Lee (2026), "The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level", arXiv 2604.02178, ICML 2026 (also listed at the ICML 2026 mechanistic interpretability workshop) [read: abstract, 1, 3 (DLA), 4, 5, 6, 7, Appendix B]

- **Models:** 12 (dense OLMo-1B/7B, Llama-3.2-3B, Qwen3-4B-Base, Ministral-3-3B, Pythia-12B; MoE OLMoE-1B-7B, ERNIE-4.5-21B-A3B,
  Qwen3-30B-A3B, gpt-oss-20b, GLM-4.7-Flash, Mixtral-8x7B-v0.1 with 8-bit quantisation).
- **Granularity / methods:** k-sparse probing of expert neurons (58 concepts; MoE probes restricted to tokens routed to the expert), LLM
  auto-interpretation of whole experts (all experts in 8 layers of OLMoE, 3 of ERNIE, 3 of Qwen3-30B-A3B), "causal attribution" = the
  expert's DLA rank for a target word on synthetic trigger-target prompts (OLMoE layers 4, 9, 14; 10 experts x 20 cases each).
- **Ground truth:** probe F1; scorer F1; DLA rank (no patching or ablation).
- **Key findings:** expert neurons less polysemantic than dense FFN neurons, gap widening with routing sparsity (Mixtral, N_A/N = 0.25,
  lowest among MoEs; Qwen3-30B-A3B, about 0.06, highest); experts are "fine-grained task experts"; taxonomy "early experts bind morphology,
  mid-layer experts stabilize syntax, deeper experts retrieve domain knowledge, and late experts enforce formatting"; on control prompts the
  expert was not routed in 80 % of cases.
- **Overlap with us:** (f) observationally (task-specialised late experts; early morphological / token-level experts) and (g) the
  specificity half (MoE neurons less polysemantic). Same three MoE models as ours partly (Qwen3-30B-A3B, OLMoE, Mixtral-8x7B).
- **What is different:** no counterfactual patching, no circuits, no neuron counts per task, DLA as the only causal-sounding evidence,
  Mixtral quantised.

#### Lu, Modarressi, Liu, Schütze (2026), "Expert-Aware Causal Tracing of Factual Recall in Sparse MoE Language Models", arXiv 2606.03780 (v2 2026-09-03); EMNLP 2026 main per the ACL Anthology listing 2026.emnlp-main.1422 (seen in a search result; arXiv comment still "Preprint") [read in full, main text; we reproduced it]

- **Models:** Qwen3-30B-A3B-Base, Mixtral-8x7B-v0.1.
- **Granularity / method:** Gaussian noise on subject-token embeddings (sigma = 3 x embedding SD), clean MoE-block output patched at the
  final position, layer chosen on 128 discovery cases, then clean-minus-noised expert updates under fixed routing; specificity against
  same-layer active controls; matched-size routed-set controls (v2).
- **Ground truth:** activation patching itself (rescue in logit difference).
- **Tasks:** CounterFact single-token true/foil contrasts, 256 cases per model (+ relaxed 512).
- **Key numbers (Table 2):** Qwen3 L44 rescue +0.901 [+0.752, +1.053], L44E069 +0.463, Spec +0.400; Mixtral L19 +0.457 [+0.331, +0.579],
  L19E006 +0.099, Spec -0.175; L44E069 = 51.4 % of mean L44 rescue; Mixtral clean top-2 beats sampled pairs by +0.303.
- **Overlap with us:** the "Lu-style ordering" baseline of (h) and the late final-position expert of (a) (L44E069 is also our CounterFact
  top unit under every method). Its own limitation section says it does not include "a dense-model baseline or a direct numerical benchmark
  against MoE attribution methods" -> exactly the gap our paper fills.
- **What is different:** one corruption type, one task, two models, final position only, no attribution methods.

#### Papers citing Lu et al. (Semantic Scholar, 2026-11-23: one citing paper)

- **Du, Rossi, Hu (2026-11-19), "RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models", arXiv
  2611.25780** [read: abstract, 1, 3, 7]. Nine MoE checkpoints (Qwen3.6-35B-A3B, Qwen3-30B-A3B, GLM-4.7-Flash, Nemotron-3.5 Lightning
  30B-A3B, Nemotron-3 Nano 30B-A3B, Gemma 4 26B-A4B, OLMoE-1B-7B, GPT-OSS-20B / 120B); 290 PRMBench correct / erroneous step pairs;
  activation replacement at three interfaces (router logits, MoE outputs, post-MoE residual) by layer and token window. Router-logit probes
  separate correct from erroneous steps (AUROC 0.80-0.88 in eight checkpoints); all-layer router-logit replacement changes the verification
  margin in all nine checkpoints, more than a norm-matched random replacement, but the change rarely follows the donor step's correctness
  (resolved positive in one of nine); post-MoE residual replacement is larger than router-logit or MoE-output replacement in all 36
  comparisons. Cites Lu et al. as related "factual recall" work. Overlap: routing interventions as a causal channel (c), interface choice
  matters (our five patch semantics). Different: no attribution methods, no unit-level selection.

#### Li, Wang, Zhou, Jiang, Liu, Hu (2025), "Decoding Knowledge Attribution in Mixture-of-Experts: A Framework of Basic-Refinement Collaboration and Efficiency Analysis", ACL 2025, arXiv 2505.24593 [read in full, main text]

- **Models:** Qwen1.5-MoE, OLMoE, Mixtral-8x7B vs dense Qwen1.5-7B, Llama-7B, Mistral-7B.
- **Granularity / method:** neuron-level "log-probability increase" attribution (Yu and Ananiadou 2024: log p(x | v + h) - log p(x | h), a
  logit-lens style direct effect) extended to expert neurons with the gating weight; expert blocking (MRR); an IG path analysis from heads to
  expert activations; head suppression and expert forcing.
- **Ground truth:** expert blocking / forcing (accuracy, MRR); no comparison of attribution with patching.
- **Tasks:** relational factual recall (birthplace, capital, language, fruit colour, superclass).
- **Key numbers:** "layer efficiency" Qwen1.5-MoE 0.307 vs Qwen1.5-7B 0.203 (Table 1); blocking the top-10 experts: Qwen1.5-MoE MRR 0.71 ->
  0.40 on country_capital_city (the abstract's "43 %"), OLMoE "76 % drop" (abstract); Mixtral top-1 vs top-2 routing HIT@10 0.86 vs 0.90,
  top-0 0.00 (Table 3); suppressing head H19_12 lowers the top-4 gating probability by 54 % and MRR by 29 %; "28 % of the attribution for
  expert activations" linked to specific heads (IG path analysis).
- **Overlap with us:** MoE vs dense comparison of attribution (g, weakly); late refinement by routed experts (a, f).
- **What is different:** a single attribution score (no method comparison), no counterfactual pairs, no ground truth for the attribution.

#### Bistras and Johnson (2026-10-20), "The Router Already Knows", arXiv 2610.27421 [read in full]

Gemma 4 26B-A4B, block 15 only, 10M C4 tokens, three seeds. Per-expert SAE / transcoder banks addressed by the frozen router ("NR-SAE"):
component explained variance 0.518 vs 0.481 (wide rank bank), 0.458 (candidate-matched), 0.387 (random identity); transcoder 0.432 vs 0.347 /
0.371 / 0.118. "Semantic interpretability, downstream loss, and causal faithfulness remain untested." Overlap: none of (a)-(h); relevant
only as "dictionaries on MoE outputs use the router's partition". Different: no attribution, no causal test.

#### Islam, Atanasova, Augenstein (2026-10-15), "Explaining the Roles of Experts in Mixture-of-Experts LLMs for Personalization", arXiv 2610.22127 [read: abstract, 1-2, 4.2, 6.4, 6.5, 7]

OLMoE-1B-7B (0125), Qwen3-30B-A3B (2507) and Mixtral-8x7B (v0.1), fine-tuned for personalisation (router then experts); crosscoders on
personalised vs non-personalised activations at one middle layer; latents mapped to experts by routing-frequency contrast; Qwen3 latent-to-
expert mapping stability S = 0.81, distinctiveness D = 0.94; causal checks = patching the latents into the base model (KL to the
personalised model) and boosting the mapped experts' router logits (beta = 2). Overlap: MoE + crosscoder + causal checks; none of (a)-(h).
Different: fine-tuning diff, generation-level KL, no method comparison.

#### Siddiky (2026-05-22), "Safety-Oriented Routing Analysis of Mixtral MoE Under Benign and Harmful Prompts", arXiv 2605.24270 (course project, EE609) [read: abstract, method IV-B/C]

Mixtral 8x7B-Instruct; activation-based routing frequency vs a gradient score (mean |gradient| of the router-gate weights under the sequence
loss) over 256 layer-expert pairs; gradient importance concentrated in final layers; suppressing the top-5 benign-dominant experts lowers
restricted responses 24 -> 14 (activation-derived) and 34 -> 22 (gradient-derived) of 100 prompts. Overlap: a gradient vs frequency
comparison on Mixtral, weakly (a). Different: gradient on router parameters, behaviour-level outcome, no ground truth per expert.

#### Javat and Kazakov (2026-09-28), "A Persistent State for Auditable Mixture-of-Experts Routing", arXiv 2609.34634 [read: abstract, 2.2-2.3, 5.5]

New architecture (scratchpad state read only by routers) in sparsely upcycled SmolLM2- and Gemma-based models trained by the authors.
Compares attribution of routing margins with exhaustive full-forward source interventions: within-target Spearman ledger 0.369 / 0.823 vs
largest write norm 0.187 / 0.341, gradient x write 0.769 / 0.890 (SmolLM2 / Gemma); on ordinary MoEs the routing attribution of Li et al.
(ICLR 2026) 0.570 / 0.620 vs gradient x component 0.721 / 0.782. Overlap: "attribution vs exhaustive intervention" in an MoE (h), but the
target is a ROUTER MARGIN in small self-trained models. Different: no output behaviour, no pretrained open MoE LLM, no circuits.

#### Li, Zhang, Endo, Wahib (2026), "Understanding Cross-Layer Contributions to Mixture-of-Experts Routing in LLMs", ICLR 2026 (OpenReview BqyPLOkxFY; no arXiv version found) [abstract]

Abstract (ICLR virtual page and ML Anthology, paraphrased): a lightweight recursive decomposition of a router's decision into contributions
of earlier components; four open LLMs; MoE-layer outputs usually influence later routing more than attention outputs; "MoE entanglement"
(MoE activity in one layer co-occurs with activity in later layers); some components affect routing many layers later. Javat and Kazakov
evaluate it against interventions (numbers above). Overlap: the router as a target of attribution and cross-layer routing influence, i.e.
the input side of our routing channel (c). Different: explains router decisions, not task outputs; no method comparison against patching
of the output (except as reported by Javat and Kazakov). Full text not read (OpenReview blocked).

#### Chaudhari, Gulati, Hundia, Karra, Raval (2026-03-06), "MoE Lens - An Expert Is All You Need", arXiv 2603.05806, ICLR 2025 Workshop on Sparsity in LLMs [read in full]

DeepSeekMoE (64 routed + 2 shared, top-6; OLMoE in the appendix); routing-frequency specialisation on English / code / French; an extended
logit lens of the top-weighted expert plus the residual; cosine similarity between top-1-expert and top-6 hidden states "as high as 0.95";
perplexity rises "by only 5 %" with a single expert. Overlap: concentration of a layer's write in one expert (a, f) observationally.
Different: no causal tests beyond top-k reduction, no attribution methods.

#### Other close work found in this scan (not in the coordinator's list)

- **Tigges, Kowal, McGrath, Lewis, Cammarata (Goodfire, 2026-11-10), "Neurons as an Interpretable Basis"** (web report; companion to
  Cammarata's essay "Neural Networks Are Already Clean") [read: abstract, sparsity results, RelP circuits section, Table 9]. Qwen3.6-35B-A3B.
  Ablating the 92.2 % weakest routed-neuron activations per forward pass (layer top-320 by |activation| x routing weight, shared expert
  untouched) costs "1.2-2.2 points" on log-likelihood benchmarks; RelP ("with some modifications") attribution graphs: "A few thousand
  neurons, 0.2 to 0.8 % of the active routed units, recover 90 % of the margin. Random sets of the same size recover at most 0.02"; over
  about 1,000 generated tokens the median kept set is 519 of 163,840 active neurons (middle half 119-2,075). Some experiments keep routing
  fixed to the clean run. -> Second RelP-on-MoE study, and the closest precedent for our neuron-count claim (g); no dense comparison on the
  same tasks, no patching ground truth beyond keep-ablations. [The RelP modifications appendix was not found in the HTML.]
- **Kompella and Mahajan (2026-08), "Decided Upstream, Written Late: Locating and Pricing the Cross-Lingual Refusal Circuit of a
  Multilingual MoE", arXiv 2608.08032** [read: 2, 5, 6, Appendix C]. Sarvam-30B (layer 0 dense, layers 1-18 MoE, 128 experts top-6) and
  Qwen3-30B-A3B. Two attribution methods on the refusal logit: DLA (moe17 -3.0, moe18 +2.5, attn18 -2.0, partly cancelling) and
  gradient x activation (moe18 +9.5, attn18 -8.9). Qwen3-30B-A3B: late MoE writer +10.2 at L47 and an attention opposer at L40 (-10.2) that
  DLA misses. Interventions priced: damping attn18 x 0.5 recovers 0.54 of compliant malicious prompts at 1.09x perplexity. Overlap: (a) a
  late MoE writer found by two methods; a "negative" component in the same circuit (cf. our negative writers, f); two attribution methods
  disagree (h, weakly). Different: one behaviour, block-level, no ground-truth comparison of the methods, layer 0 is dense in Sarvam.
- **Ye, Yuan, Sharkey (2026-04-20), "Polysemantic Experts, Monosemantic Paths: Routing as Control in MoEs", arXiv 2604.17837** [read:
  abstract, 1, model list, probing results]. Qwen3-30B-A3B, gpt-oss-20b, GLM-4.5-Air, OLMoE, Granite-4-Tiny, DeepSeek-V2-Lite. Exact
  split of the residual into a router-visible control channel and a router-blind content channel; language, token identity and position
  live mostly in the content channel; "they re-enter only at the earliest and final layers, where routing interfaces with token-level
  representations"; expert paths are more monosemantic than single experts. Overlap: (f) layer-0 token-type experts (consistent), (c) the
  router reads a small subspace. Different: no output attribution or circuits.
- **Salomone, Gandhi, Asaria (2026-06-23), "How Modular Is a Frontier Mixture-of-Experts? A Pre-registered Causal Test in Which Apparent
  Expert Modularity Mostly Dissolves", arXiv 2606.25092** [abstract]. Command A+ (218B total / 25B active; 128 experts, 8 active + 1
  shared); routing-mass atlas, six pre-registered family -> axis hypotheses, ablation vs size-matched random experts; 1 of 6 families
  (Arabic) is a clean selective module; positive control on Qwen3-30B-A3B. Overlap: (f) caution: expert families defined by routing mass
  are rarely selective under ablation.
- **Zhuo, Zhang, Lin, Lu (2026-11-05), "SAE Interprets MoE", arXiv 2611.08089** [abstract]. SAE on the MoE-layer output of Qwen3-30B-A3B
  (layers 4, 30, 46); each latent's pre-activation decomposes exactly over experts; "contribution is far more concentrated than gating";
  experts specialise below coarse domains (Java vs front-end web code; geometry vs arithmetic / polynomials). Overlap: (f).
- **Bandarkar, Ansell, Cohn (2026), "Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency", arXiv
  2603.17102, NeurIPS 2026** [abstract + model list]. Qwen3-30B-A3B; router-logit contrast between languages where a fact is / is not
  recalled; deactivating "about 20 out of 6000 experts" makes the model fail in "over 40 % of cases". Overlap: causal expert localisation
  on our Qwen3 model (f); different: knockout of routing-contrast experts, no attribution comparison.
- **Hu et al. (2026), "Awakening Dormant Experts: Counterfactual Routing to Mitigate MoE Hallucinations", arXiv 2604.14246** [abstract +
  method paragraph]. Counterfactual Expert Impact (CEI) "derived from virtual ablation" to find experts that are causally important but
  low-scored by the router; Qwen3-30B-A3B, DeepSeek-V2-Lite, others; +3.1 % factual accuracy on average. Overlap: causal expert scores
  disagree with router scores (Engmann-like).
- **Gu (2026-07-14), "Detecting a Route Flip Is Easier Than Knowing Whether to Fix It", arXiv 2608.11212** [abstract]. Simulated 4-bit
  KV-cache quantisation flips top-k routes; on OLMoE-1B-7B about a third of the quantisation damage is route-mediated (RMF about 0.31);
  the router margin detects a flip (AUC 0.772) but not whether it helps or hurts. Overlap: (e) small numerical disturbances flip routes and
  route flips carry a large share of the damage; different: quantisation, not bf16 patching noise.
- **Caruzzo, Yoo, Kim (2026-08-16), "Routing Divergence Is Not Evidence of Behavioral Influence in Same-Weight MoE Self-Distillation",
  arXiv 2608.15787** [abstract]. Exact blockwise split of an MoE block's change into a routing term (gates at fixed content) and a content
  term; seven checkpoints (incl. Qwen3-30B-A3B, OLMoE, DeepSeek-V2-Lite); the full routing term "moves outputs by less than half the
  natural context effect and is largely reproduced by matched-norm noise". Overlap: our five patch semantics at the MoE site (Phase 8
  follow-up: content-only vs routing-moved); different: self-distillation setting, no unit attribution.
- **Wang et al. (2026), "Routing Drift Alone Does Not Diagnose Failure in Merged MoE LLMs", arXiv 2609.32821** [abstract]. Counterfactual
  routing interventions in DeepSeekMoE, OLMoE, Qwen3-MoE; routing differences poorly predict the likelihood gain of route restoration.
- **Yoon, Wang, Chen, Ok (2026-05-08), "When Are Experts Misrouted?", arXiv 2605.07260** [abstract]. Equal-compute alternative routes per
  token in Qwen3-30B-A3B, GPT-OSS-20B, DeepSeek-V2-Lite, OLMoE: the router is uninformative on "fragile" tokens where lower-loss routes
  exist. Related to (e) (routing near-ties) only loosely.
- **Hu, Li, Peng, Hu, Xu, Cai (2026-01), "What Gets Activated: Uncovering Domain and Driver Experts in MoE Language Models", arXiv
  2601.10159** [read: method excerpts]. Mixtral-8x7B, DeepSeek-MoE-16B, Qwen1.5-MoE-A2.7B; "driver experts" by a KL-divergence causal-effect
  metric under expert perturbation; tokens early in a sentence more often trigger driver experts.
- **Wang, Li, Chen, Chu, Fan, Hu (2026-01-13), "Deconstructing Pre-training: Knowledge Attribution Analysis in MoE and Dense Models",
  arXiv 2601.08383, AAAI 2026** [abstract]. OLMoE-1B-7B vs OLMo-7B checkpoints; Gated-LPI neuron attribution; "The top approximately 1 % of
  MoE neurons capture over 45 % of positive updates", absent in the dense baseline; masking the ten most important attention heads lowers
  relational HIT@10 by < 10 % (MoE) vs > 50 % (dense). Overlap: (g) MoE vs dense neuron concentration, observational attribution only.
- **Chaudhari, Hundia, Gulati (2026-03-06), "Sparse Crosscoders for diffing MoEs and Dense models", arXiv 2603.05805** [abstract via
  search]. Self-trained 5-layer MoE vs dense: the MoE learns fewer unique, more specific features. (g) in a toy setting.
- **Xu, Yongzhong (2026-06-03), "Pattern Selectivity is Not Task-Causal Structure", arXiv 2606.05378** [abstract]. Attention-head
  screen-and-ablate circuits on Pythia-1B, OLMo-1B and OLMoE-1B-7B for IOI, greater-than, successor, variable binding; no two (task, model)
  cells share the primary causal screen. Heads only.
- **"LLMs Know They're Wrong and Agree Anyway: The Shared Sycophancy-Lying Circuit", arXiv 2604.19117** [full-text excerpts]. Head-level
  patching in 13 checkpoints incl. Mixtral-8x7B-Instruct ("the first MoE validation at the instructed-lying head level", rho = 0.93).
  Heads only.
- **Achtibat et al. (2024), "AttnLRP", ICML 2024, arXiv 2402.05602** [read: excerpts]. LRP for transformers, evaluated on Mixtral 8x7b
  (input-token attribution on SQuAD v2 / Wikipedia); names "the routing networks in Mixture of Experts (MoE) models" as a challenge; no
  router-specific rule. The only pre-2025 gradient-attribution method paper that evaluates an MoE LM.
- **Hypothesis-level neighbours without attribution** (routing or steering studies with causal interventions): SteerMoE (Fayyaz et al.,
  ICLR 2026, arXiv 2509.09660), Multilingual Routing (Bandarkar et al., ICLR 2026, arXiv 2510.04694), RouterInterp (Lasy, Cai, Ayonrinde,
  ICML 2026, arXiv 2610.11775), Super Experts (Su et al., ICLR 2026, arXiv 2507.23279), "What MoE Routing Controls" (Athmaram, Rao, Ma,
  arXiv 2611.22120), "The Myth of Expert Specialization in MoEs" (Wang, Hayou, Nalisnick, arXiv 2604.09780), "Understanding MoE Language
  Models Beyond Expert Boundaries" (RAMP; Zhou et al., arXiv 2611.13975), Geometric Routing (arXiv 2604.14434), MoEEdit (Gu et al., ICLR
  2026). These belong to the specialisation review (`docs/lit/moe_specialisation.md`) and are listed in the bibliography only.
- **Dense-only method papers that bear on our claims** (no MoE): Marks et al. 2025 (Sparse Feature Circuits; attribution patching
  underestimates the layer-0 MLP and early residual stream, IG fixes it), Zhang and Wang 2026 (arXiv 2606.09899; attribution-patching error
  comes from downstream nonlinearities; layer 0 has the largest third-order term), Zhang, Zheng, Wang 2026 (Guided-AP, arXiv 2610.27393),
  MIB (Mueller et al. 2025), Hanna et al. 2024 (EAP-IG), Kramár et al. 2024 (AtP*), Jafari et al. 2025 (RelP), Arora et al. 2026.
  None of these evaluates an MoE model (checked in their full texts: Arora et al. mention MoE only in the discussion).

### 1.2 Our claims against the literature

Verdicts: **pre-empted** (the claim, as we would state it, is already published), **partially pre-empted** (the mechanism or one half is
published; our version adds something specific that must be stated as the delta), **novel** (nothing found after the searches above).

**(a) Late final-position experts are found by every method.** *Partially pre-empted.*
Known: the late final-position expert itself (Lu et al. 2606.03780: Qwen3 L44E069 by patching; our CounterFact top unit under every
method); late MoE writers found by two attribution methods in Qwen3-30B-A3B and Sarvam-30B (Kompella and Mahajan 2608.08032: DLA and
gradient x activation agree "on sign and location" of the late MoE writer); one or two dominant experts per layer in RelP graphs (Shabalin
and Piotrowski 2610.24521, Appendix N); expert DLA ranks on matched prompts (Herbst et al. 2604.02178); late-layer concentration of causal
expert importance in OLMoE (Engmann et al. 2606.10703). The dense analogue (attribution patching is accurate for later components) is in
Marks et al. 2403.19647 ("attribution patching is generally quite good", exceptions only in layer 0 / early residual). Not found: any
study showing that RelP, the plain gradient, attribution patching, IG (two kinds) and exhaustive patching agree on the late units of a
pretrained MoE (our last-8-layer Pearson 0.96-0.997). Delta to state: agreement measured against exhaustive expert patching, across
methods, models and tasks.

**(b) Single-point methods (RelP, plain gradient) miss early large-write sites, in MoE and dense models alike.** *Partially pre-empted
(dense, attribution patching); novel for RelP and for MoE.*
Known (dense): Marks et al. 2403.19647, section 3 and Appendix H: attribution patching "underestimates the true IE" for "the layer 0 MLP and
early residual stream layers", and their IG variant "significantly improves" these, "consistent with prior work (Nanda, 2022; Kramár et al.,
2024)". Zhang and Wang 2606.09899 (dense, five families): attribution-patching error comes from downstream nonlinearities, and layer 0 has
the largest third-order term ("median 0.065 (L0)" vs "0.001-0.002" mid-network). Not found: (i) the same failure for RelP's LRP rules
(RelP and Arora et al. report no early-site analysis; on Qwen3-4B we found RelP gives the layer-0 site 3 %); (ii) any MoE measurement; (iii)
that the miss survives the half rule and every single-pass router-aware rule we tried. Delta to state: Marks et al.'s observation extends
to RelP and to MoE models (Qwen3-30B-A3B, Mixtral-8x7B / 8x22B) and to dense Qwen3-4B / Mistral-7B with quantified shares (RelP 3-6 % of
the exact layer 0-2 effect; IG over the inputs 0.68-1.50), and it disappears where there is no early site (OLMoE).

**(c) In MoE there is an extra channel: effects carried by later routing changes, which a frozen router hides.** *Partially pre-empted
(mechanism published by Xu et al. 2611.26075 four days before this scan; input-attribution analogue by Nguyen 2605.23080).*
Known: Xu et al.: replacing an expert switches later expert selections in 91.5 % / 83.5 % of joint conditions; derivative predictors (AtP,
HVP1/5/20, IG5) miss the resulting jumps; with later expert identities fixed, HVP5 error falls from 0.0553 to 0.000249 (Qwen3.6) while the
effect keeps 91.2 % of its size. Nguyen: recomputing top-k along the IG path leaves a 47-121 % completeness residual on OLMoE; freezing the
selection lowers it to 17-37 %. Related: Gu 2608.11212 (about a third of 4-bit KV quantisation damage in OLMoE is route-mediated); Li et al.
ICLR 2026 (earlier MoE outputs shape later routing more than attention); Caruzzo et al. 2608.15787 (the routing term at a block moves
outputs less than half the context effect and is mimicked by matched-norm noise); RouteVerify (router-logit replacement moves judgments,
not along correctness). Not found: (i) the routing channel as the reason a widely used circuit method (RelP, frozen router by design)
misses a specific site; (ii) its size at that site: in Qwen3 the later top-k switches carry 60-87 % of RelP's early-site error on SVA
(CounterFact 61 %, two-hop 36 %), whereas fixing later routing at Xu et al.'s mid-layer replacements removes only 7-9 % of the mean effect size (91.2 % / 92.8 % retained, which they stress is "not a mediated-effect fraction"); (iii) its
dependence on model and task (Mixtral SVA: routing about 1 %, the miss is linearisation; Mixtral two-hop 46 %); (iv) that it is the ONLY
MoE-specific part of the early miss (the miss itself also occurs in dense models, claim b). Required wording: cite Xu et al. for the
mechanism ("replacement switches later routing, which derivatives miss") and Nguyen for freezing routing on an IG path; claim the
site-specific decomposition and its consequence for circuit discovery.

**(d) IG over the inputs is the best selector under a denoising-swap test.** *Partially pre-empted for dense edges; novel for MoE units.*
Known (dense): MIB 2504.13151: "EAP-IG-inputs with CF ablations generally performs best" on CMD and AUROC (edges; GPT-2 Small, Qwen-2.5
0.5B, Gemma-2 2B, Llama-3.1 8B; no MoE); Hanna et al. 2403.17806 introduce input interpolation (EAP-IG). Known (MoE, different setting):
Xu et al.'s IG5 (activation-path IG over the expert replacement, routing recomputed) is slightly better than AtP (e.g. 0.0629 vs 0.0676 MAE)
but far worse than their routing-aware predictor; Nguyen uses input IG on OLMoE for token attribution only. Not found: input IG (standard
or conductance form) vs RelP vs IG over the activations for selecting experts, expert-positions or neurons in any MoE; Arora et al. use IG
over the activations for neurons and never test IG over the inputs for neuron selection. Delta: held-out rescue at K = 20 (SVA mean) IG over
the inputs 0.96 / 0.99 / 0.99 / 0.94 vs RelP 0.79 / 0.94 / 0.64 / 0.89 (ours; Qwen3 / Mixtral-8x7B / 8x22B / OLMoE), 24 of 31 other cells.

**(e) Exhaustive single expert patches are a weak reference: bf16 noise amplified by routing near-ties; distributed early effects.**
*Partially pre-empted (ingredients), novel (as a statement about the reference).*
Known ingredients: small numerical disturbances flip top-k routes and route flips carry damage (Gu 2608.11212); Xu et al. run their main
study in FP32 and report that BF16 shrinks their gains ("Finite-precision score rounding ... require[s] separate treatment"); MIB: exact edge
activation patching "does not always perform best"; single-unit patches miss redundant or OR-structured effects (Heimersheim and Nanda
2404.15255, dense); Lu et al. find routed-set but not singleton specificity in Mixtral (distributed effects at the expert level); Engmann
et al. report wide per-token ablation intervals (half-widths near 0.14 at n = 200). Not found: a measurement of the noise floor of single
expert patches in bf16 MoE models and its routing-near-tie amplification (ours: Qwen3 noise floor 0.20 logits, three times its dense sibling;
fp32 OLMoE far lower), nor the argument that this bounds method agreement, nor distributed layer-0 effects in Mixtral-8x22B (4.7-9.1 logits at
layer 0, best single expert <= 1.35).

**(f) Expert task map: late experts specialise by task family; experts that write against the answer in retrieval tasks; layer-0 experts
specialise by token type.** *Partially pre-empted (observational specialisation); novel as a causal map and for the negative-writer
family.*
Known: fine-grained task experts and an early-morphological -> late-formatting hierarchy (Herbst et al., DLA + auto-interp, includes
Qwen3-30B-A3B and OLMoE); sub-domain experts by SAE contribution on Qwen3-30B-A3B (Zhuo et al. 2611.08089); knowledge-centric experts by
routing contrast + knockout on Qwen3-30B-A3B (Bandarkar et al. 2603.17102); expert families defined by routing mass are rarely selective
under ablation (Salomone et al. 2606.25092, Command A+); token identity drives routing at the earliest (and final) layers (Ye et al.
2604.17837; OpenMoE 2402.01739 "routing decisions ... predominantly based on token IDs"); late MoE writer plus an opposing component in a
refusal circuit (Kompella and Mahajan; the opposer is attention, a DLA-negative MoE block at L17 in Sarvam). Dense precedents for
suppressing units exist (negative name movers in IOI, Wang et al. 2211.00593; copy suppression, McDougall et al. 2310.04625 [unverified
here]). Not found: (i) a causal (patching-validated) expert map across many tasks in one MoE; (ii) a FAMILY of late routed experts that
write against the answer in retrieval tasks; (iii) a single layer-0 expert whose patch restores a whole task difference (Mixtral L0E002)
as a token-type unit (the literature's dominant Mixtral expert is layer 1 expert 3, a super expert at the first token; Su et al.
2507.23279).

**(g) MoE circuits need more neurons than dense ones, but more task-specific ones.** *Partially pre-empted (specificity, observational);
novel (matched causal comparison).*
Known: MoE expert neurons less polysemantic than dense FFN neurons under k-sparse probing (Herbst et al.); Gemma 4 26B-A4B neurons match
bigrams in 20.1 % of cases (Shabalin and Piotrowski); toy MoEs learn fewer, more specific crosscoder features (Chaudhari et al.
2603.05805) and network sparsity raises monosemanticity (Chaudhari, Nuer, Thorstenson 2510.23671); "the top approximately 1 % of MoE
neurons capture over 45 % of positive updates" in OLMoE pre-training (Wang et al. 2601.08383). Circuit size in an MoE: Goodfire (Tigges et
al. 2026): "a few thousand neurons, 0.2 to 0.8 % of the active routed units, recover 90 % of the margin" in Qwen3.6-35B-A3B, but without a
dense comparison on the same tasks. Not found: neuron counts of task circuits in an MoE vs its dense sibling on identical tasks with the
same method, together with cross-task overlap (ours: 1.5-4.8x Qwen3-4B, 2.4-3.6x Mistral-7B; cross-task Jaccard 0.010-0.017 vs
0.027-0.041). Note the tension to discuss: "more neurons" (ours) vs "sparse, few neurons" (Goodfire) is a matter of denominators.

**(h) The comparison itself** (exhaustive patching vs Lu-style ordering vs attribution patching vs RelP vs IG over the inputs (two forms) vs
IG over the activations vs RelP + input interpolation; expert, expert-position and neuron granularity; Qwen3-30B-A3B, Mixtral-8x7B,
Mixtral-8x22B, OLMoE-1B-7B plus dense Qwen3-4B, Mistral-7B, Llama-3.1-8B; 16 tasks; rescue, disruption, faithfulness, completeness).
*Novel.* Closest: Xu et al. (AtP, HVP, IG5 vs exhaustive execution of expert replacements; two MoE models; three mid layers at the final
position; no circuits, no RelP, no neurons, no dense models); Javat and Kazakov (gradient x write and a routing attribution vs exhaustive
interventions, but for router margins in self-trained upcycled MoEs); MIB and Arora et al. (multi-method comparisons with faithfulness /
completeness, dense only); Shabalin and Piotrowski and Goodfire (RelP on MoE without a ground-truth comparison); Lu et al. (one method on
two MoE models; their limitations name "a direct numerical benchmark against MoE attribution methods" as missing). No benchmark (MIB, the
RelP paper, Arora et al.) contains an MoE model.

### 1.3 Citation map (Semantic Scholar Graph API, queried 2026-11-23)

Method: all citing papers of six seed papers were fetched; every citing paper with an arXiv ID (327 unique) was screened by abstract and by a
full-text regular-expression search of its arXiv HTML for MoE model names and MoE terms; every hit was read in context. Papers without
arXiv HTML could only be screened by title / abstract. **S2 coverage is incomplete for very recent work**: Shabalin and Piotrowski
(cites Arora et al. and RelP) and Goodfire's report (cites both) are not in the S2 citation lists.

| seed paper | citing papers in S2 | citing papers that apply the cited method family to an MoE language model |
|---|---|---|
| Lu et al. 2606.03780 (expert-aware causal tracing) | 1 | RouteVerify 2611.25780 (nine MoE checkpoints; routing / MoE-output / residual replacement; cites Lu et al. as related factual-recall work) |
| Arora et al. 2601.22594 (neuron circuits, RelP + IG-activations) | 31 | none in S2. "Sparsely gated tiny linear experts" 2606.07414 (Schug et al.) builds a new sparsely gated linear-neuron FFN and interprets its circuits (trained from scratch, not a pretrained MoE). Outside S2: Shabalin and Piotrowski 2610.24521 (RelP graphs on Gemma 4 26B-A4B) and Goodfire 2026 (RelP graphs on Qwen3.6-35B-A3B) |
| RelP, Jafari et al. 2508.21258 | 11 | none (all dense; e.g. Zhang and Wang 2606.09899, consistency / specificity 2605.08348, formal circuit discovery 2602.16823) |
| MIB, Mueller et al. 2504.13151 | 70 | none (MoE models appear only as judges / agents, e.g. gpt-oss-120b as a grader in 2611.00420) |
| AtP*, Kramár et al. 2403.00745 | 141 | Xu et al. 2611.26075 (AtP / HVP on expert replacements in Qwen3.6-35B-A3B, Gemma4-26B-A4B) |
| EAP-IG, Hanna et al. 2403.17806 | 193 | Xu et al. 2611.26075; "The Shared Sycophancy-Lying Circuit" 2604.19117 (head-level patching in 13 checkpoints incl. Mixtral-8x7B-Instruct) |

Reading: as of 2026-11-23 the circuit-discovery method papers (AtP*, EAP-IG, MIB, RelP, Arora et al.) have been carried to pretrained MoE
language models at the expert or neuron level by three works (Xu et al.: AtP / HVP / IG5 on expert replacements; Shabalin and Piotrowski
and Goodfire: RelP graphs), plus single-behaviour uses of gradient x activation (Kompella and Mahajan) and router-gate gradients (Siddiky)
that do not cite them; none compares several methods against a ground truth on circuits.

### 1.4 Suggested related-work paragraph (about 250 words) and positioning statement (about 100 words)

**Related work (draft).** Circuit-discovery methods were developed and benchmarked on dense transformers: attribution patching and AtP*
(Syed et al., 2024; Kramár et al., 2024), integrated-gradients variants that interpolate the inputs (EAP-IG; Hanna et al., 2024) or the
activations (Marks et al., 2025), and relevance patching (RelP; Jafari et al., 2025), which Arora et al. (2026) used to find sparse neuron
circuits. MIB (Mueller et al., 2025) compares such methods on four dense models; none of these evaluations includes a mixture-of-experts
model. MoE interpretability has mostly studied routing statistics and expert specialisation (Herbst et al., 2026; Ye et al., 2026;
Salomone et al., 2026), and causal work has ablated, steered or patched experts (Lu et al., 2026; Fayyaz et al., 2026; Engmann et al.,
2026). Gradient-based attribution on MoEs is recent and isolated: RelP attribution graphs on Gemma 4 and Qwen3.6 report concentrated,
sparse expert and neuron circuits without a ground-truth comparison (Shabalin and Piotrowski, 2026; Tigges et al., 2026); recomputing
top-k routing along an IG path breaks completeness, and freezing it helps (Nguyen, 2026); and an expert replacement switches later expert
choices, which first- and second-order estimates miss (Xu et al., 2026). In dense models, single-point estimates are least accurate in the
earliest layers (Marks et al., 2025; Zhang and Wang, 2026). We bring these lines together: we benchmark the methods a reviewer would expect
against exhaustive expert patching on four MoE models and their dense relatives, at expert, expert-position and neuron granularity and
under four circuit tests, and we separate the failure MoEs share with dense models (early large-write sites) from the one they add
(effects carried by later routing changes).

**Positioning (draft).** We provide the first systematic evaluation of circuit-discovery methods on sparse mixture-of-experts language
models against exhaustive expert patching. Prior MoE work either applies one attribution method without ground truth (RelP graphs on Gemma
4 and Qwen3.6), studies one intervention family on a fixed set of expert replacements (Xu et al.), or explains routing rather than
behaviour. Across four MoE models, three dense relatives, sixteen tasks and four tests, we show which dense-model conclusions transfer,
that the router adds one failure channel, already identified by Xu et al. for expert replacements, which we locate and size at the early
sites where RelP fails, and why the tests disagree.

---

## 2. Annotated bibliography

Grouped: A = attribution / causal-intervention work on pretrained MoE LMs (the novelty set); B = MoE routing / specialisation work that
uses interventions but no attribution method (adjacent; detailed in `docs/lit/moe_specialisation.md` and `docs/lit/early_experts.md`);
C = dense-model method papers our claims are measured against. BibTeX keys in brackets.

### A. Attribution, circuits, dictionaries or causal tests on MoE language models

1. **[xu2026beyond]** Zhen Xu, Zitao Zhang, Kevin Zhao, Xuefeng Liu. 2026. *Understanding MoE Decisions Beyond Gradients.* arXiv 2611.26075.
   Models: Qwen3.6-35B-A3B, Gemma4-26B-A4B-it (FP32). Method: predicting the logit-contrast effect of expert replacements (1-3 layers,
   final position) with AtP, HVP1/5/20, IG5 and a routing-aware structural correction; ground truth = executed edits. Findings: MAE -60 to
   -63 % (Qwen) and -22 to -47 % (Gemma) vs HVP5; Recall@5 79.2 vs 63.3 (Qwen); with later expert identities fixed HVP5 error 0.0553 ->
   0.000249 while 91.2 % of the effect remains. Relevance: the published mechanism for claim (c); closest multi-method comparison on MoE.
   Status: [read in full].
2. **[shabalin2026neurons]** Stepan Shabalin, Mateusz Piotrowski. 2026. *Comparing Sparsified MLPs and Transcoders: Many Transcoder Features
   Are Neurons in Disguise.* NeurIPS 2026 workshop Interpretability as a Science; arXiv 2610.24521. Models: 13 dense transcoders; MoE
   appendices on Gemma 4 26B-A4B and Qwen3.5-35B-A3B. Method: RelP neuron attribution graphs; transcoders vs thresholded neurons. Findings
   (MoE): per-expert influence Gini 0.92 vs 0.62 under even spreading; top routed expert takes a majority of routed influence; routed
   experts often below 50 % against the shared expert; MoE transcoders have 15.8 / 30.7 % neuron features; MoE neurons match bigrams in
   20.1 % of cases. Relevance: RelP on an MoE exists (no ground truth). Status: [read: abstract, 1, 2.4, 5, 6, App. A, C.2, N, O].
3. **[tigges2026neurons]** Curt Tigges, Matthew Kowal, Thomas McGrath, Owen Lewis, Nick Cammarata. 2026. *Neurons as an Interpretable
   Basis.* Goodfire research report, 2026-11-10, https://www.goodfire.com/research/neurons-as-an-interpretable-basis. Model: Qwen3.6-35B-A3B.
   Method: activation-percentile sparsification, RelP attribution graphs (modified), agent-written neuron descriptions. Findings: ablating
   92.2 % of the weakest routed-neuron activations costs 1.2-2.2 points on log-likelihood benchmarks; a few thousand neurons (0.2-0.8 % of
   active routed units) recover 90 % of the margin, random sets <= 0.02; median kept set over about 1,000 generated tokens 519 of 163,840
   active neurons. Relevance: second RelP-on-MoE study; precedent for neuron-count claims (g). Status: [read: abstract, sparsity, RelP
   circuits].
4. **[nguyen2026attribution]** Giang Nguyen. 2026. *The Attribution Contract for Generative Language Models.* arXiv 2605.23080 (v3).
   Model: OLMoE-1B-7B (bf16), pilots on Qwen1.5-MoE-A2.7B and Mixtral-8x7B. Method: input-embedding IG on the sampled-token logit, zero
   baseline, recomputed vs frozen top-k on the path. Findings: completeness residual 56 / 121 / 47 % (recomputed; n = 20 / 50 / 200) vs
   37 -> 17 % (frozen; n = 50 -> 200); rankings still beat random in 91 % (deletion) / 78 % (insertion) of targets. Relevance: prior for
   freezing routing on an IG path (our frozen-router input IG) and for (c). Status: [read: 1, 4, 6, 7].
5. **[engmann2026observation]** Leonard Engmann, Christian Medeiros Adriano, Holger Giese. 2026. *From Observation to Intervention: A Causal
   Audit of Expert Importance in Mixture-of-Experts Models.* ICML 2026 PhilML workshop (non-archival); arXiv 2606.10703. Models: OLMoE-1B-7B-
   0924, Qwen1.5-MoE-A2.7B, DeepSeek-V2-Lite. Method: four routing statistics vs per-token single-expert zero ablation. Findings: all 60
   cells |d| < 0.23; per-token routing weight d = +0.231 at OLMoE layer 15 only; removing 7 of 8 experts at OLMoE layers 0-9 costs < 0.083
   nats. Relevance: routing statistics do not predict causal importance (our routing-vs-effect analysis). Status: [read in full].
6. **[herbst2026expert]** Jeremy Herbst, Stefan Wermter, Jae Hee Lee. 2026. *The Expert Strikes Back: Interpreting Mixture-of-Experts Language
   Models at Expert Level.* ICML 2026; arXiv 2604.02178. Models: 6 MoE (incl. Qwen3-30B-A3B, OLMoE-1B-7B, Mixtral-8x7B in 8-bit) + 6 dense.
   Method: k-sparse probing, expert auto-interpretation, DLA rank. Findings: expert neurons less polysemantic, more so with sparser
   routing; experts are fine-grained task experts; early morphological -> late formatting. Relevance: (f), (g) observational precedent.
   Status: [read: 1, 3, 4, 5, 6, 7, App. B].
7. **[lu2026expert]** Yuetian Lu, Ali Modarressi, Yihong Liu, Hinrich Schütze. 2026. *Expert-Aware Causal Tracing of Factual Recall in Sparse
   MoE Language Models.* EMNLP 2026 (ACL Anthology 2026.emnlp-main.1422, per search listing and Semantic Scholar venue); arXiv 2606.03780.
   Models: Qwen3-30B-A3B-Base, Mixtral-8x7B-v0.1. Method: Gaussian subject noise, MoE-block then expert-contribution patching, specificity.
   Findings: Qwen3 L44 +0.901, L44E069 +0.463 (Spec +0.400, 51.4 % of the layer); Mixtral L19 +0.457, L19E006 Spec -0.175, routed-set
   specificity +0.303. Relevance: our "Lu-style ordering" baseline; its limitations name the missing benchmark against attribution methods.
   Status: [read in full].
8. **[du2026routeverify]** Yucheng Du, Ryan A. Rossi, Xiyang Hu. 2026. *RouteVerify: Routing Interventions for Step-Level Verification in
   Mixture-of-Experts Models.* arXiv 2611.25780. Models: nine MoE checkpoints. Method: donor -> receiver replacement of router logits, MoE
   outputs, post-MoE residuals on 290 PRMBench pairs. Findings: router-logit probes AUROC 0.80-0.88 (8 checkpoints); all-layer router
   replacement moves the margin in 9/9 but follows donor correctness in 1/9. Relevance: the only S2 citer of Lu et al.; interface choice
   at the MoE site. Status: [read: abstract, 1, 3, 7].
9. **[li2025decoding]** Junzhuo Li, Bo Wang, Xiuze Zhou, Peijie Jiang, Jia Liu, Xuming Hu. 2025. *Decoding Knowledge Attribution in Mixture-
   of-Experts: A Framework of Basic-Refinement Collaboration and Efficiency Analysis.* ACL 2025; arXiv 2505.24593. Models: Qwen1.5-MoE,
   OLMoE, Mixtral-8x7B; dense Qwen1.5-7B, Llama-7B, Mistral-7B. Method: gated log-probability-increase neuron attribution, expert blocking,
   IG head -> expert paths. Findings: top-10 expert blocking MRR 0.71 -> 0.40 (Qwen1.5-MoE, capitals), OLMoE 76 % drop; Mixtral top-1 vs
   top-2 HIT@10 0.86 vs 0.90. Relevance: earliest MoE-vs-dense attribution comparison; no ground-truth test of the attribution. Status:
   [read in full, main text].
10. **[bistras2026router]** Andrew Bistras, Marty Johnson. 2026. *The Router Already Knows.* arXiv 2610.27421. Model: Gemma 4 26B-A4B block
    15. Method: router-addressed per-expert SAE / transcoder banks vs matched controls. Findings: EV 0.518 vs 0.481 / 0.458 / 0.387; causal
    faithfulness untested. Relevance: dictionary learning on MoE; not attribution. Status: [read in full].
11. **[islam2026explaining]** Sekh Mainul Islam, Pepa Atanasova, Isabelle Augenstein. 2026. *Explaining the Roles of Experts in Mixture-of-
    Experts LLMs for Personalization.* arXiv 2610.22127. Models: OLMoE-1B-7B, Qwen3-30B-A3B, Mixtral-8x7B (fine-tuned). Method: crosscoders
    on personalised vs base activations; latent -> expert mapping; latent patching and router-logit boosting. Findings: Qwen3 mapping
    S = 0.81, D = 0.94; personalised latents reduce KL more than matched random latents. Relevance: crosscoder + causal check on MoE.
    Status: [read: 1, 2, 4.2, 6.4, 6.5, 7].
12. **[siddiky2026safety]** Md Nurul Absar Siddiky. 2026. *Safety-Oriented Routing Analysis of Mixtral MoE Under Benign and Harmful
    Prompts.* arXiv 2605.24270 (course project). Model: Mixtral 8x7B-Instruct. Method: routing frequency vs router-gate gradient magnitude;
    expert suppression. Findings: gradient importance concentrated in final layers; suppression lowers restricted responses 24 -> 14 and
    34 -> 22 of 100. Relevance: low. Status: [read: abstract, IV-B, IV-C].
13. **[javat2026persistent]** Abdurrahman Javat, Allan Kazakov. 2026. *A Persistent State for Auditable Mixture-of-Experts Routing.* arXiv
    2609.34634. Models: self-trained upcycled SmolLM2- and Gemma-based MoEs. Method: routing ledger vs gradient x write vs Li et al. (2026)
    vs exhaustive full-forward interventions on router margins. Findings: Spearman ledger 0.369 / 0.823, gradient x write 0.769 / 0.890;
    on ordinary MoEs Li et al. 0.570 / 0.620 vs gradient x component 0.721 / 0.782. Relevance: the only other "attribution vs exhaustive
    intervention" table on MoE (router target). Status: [read: abstract, 2.2-2.3, 5.5].
14. **[li2026crosslayer]** Wengang Li, Lingqi Zhang, Toshio Endo, Mohamed Wahib. 2026. *Understanding Cross-Layer Contributions to Mixture-of-
    Experts Routing in LLMs.* ICLR 2026, OpenReview BqyPLOkxFY. Four open LLMs; recursive decomposition of router decisions into earlier
    components; MoE outputs influence later routing more than attention; "MoE entanglement". Relevance: input side of (c). Status: [abstract].
15. **[chaudhari2026moelens]** Marmik Chaudhari, Idhant Gulati, Nishkal Hundia, Pranav Karra, Shivam Raval. 2026. *MoE Lens - An Expert Is
    All You Need.* ICLR 2025 Workshop on Sparsity in LLMs; arXiv 2603.05806. Model: DeepSeekMoE (OLMoE appendix). Method: routing frequency,
    extended logit lens. Findings: top-1-expert hidden state cosine up to 0.95 with the top-6 state; perplexity +5 % with one expert.
    Relevance: observational concentration. Status: [read in full].
16. **[kompella2026decided]** Ramakrishna P. Kompella, Aadit Mahajan. 2026. *Decided Upstream, Written Late: Locating and Pricing the
    Cross-Lingual Refusal Circuit of a Multilingual MoE.* arXiv 2608.08032. Models: Sarvam-30B, Qwen3-30B-A3B. Method: DLA vs gradient x
    activation, steering, scaling interventions. Findings: late MoE writer (moe18 +9.5; Qwen3 L47 +10.2) and an attention opposer (attn18
    -8.9; Qwen3 L40 -10.2) that DLA under-reports; damping attn18 x 0.5 recovers 0.54 at 1.09x perplexity. Relevance: (a), (f), two methods
    disagreeing on an MoE. Status: [read: 2, 5, 6, App. C].
17. **[ye2026polysemantic]** Charles Ye, Bo Yuan, Lee Sharkey. 2026. *Polysemantic Experts, Monosemantic Paths: Routing as Control in MoEs.*
    arXiv 2604.17837. Six MoE models (incl. Qwen3-30B-A3B, OLMoE, gpt-oss-20b, DeepSeek-V2-Lite). Method: router-visible / router-blind
    decomposition, probes. Findings: surface features (language, token ID, position) mostly router-blind, re-entering routing "only at the
    earliest and final layers"; expert paths monosemantic. Relevance: (f) layer-0 token routing; (c). Status: [read: abstract, 1, models,
    probing].
18. **[salomone2026modular]** Tony Salomone, Deep Gandhi, Ali Asaria. 2026. *How Modular Is a Frontier Mixture-of-Experts? A Pre-registered
    Causal Test in Which Apparent Expert Modularity Mostly Dissolves.* arXiv 2606.25092. Command A+ (218B / 25B active), Qwen3-30B-A3B
    positive control; family ablations vs random; 1 of 6 families a clean module. Relevance: (f) caution. Status: [abstract].
19. **[zhuo2026sae]** Anyuan Zhuo, Shaohua Zhang, Yuan Lin, Pinyan Lu. 2026. *SAE Interprets MoE: Sparse AutoEncoders Reveal That MoE Experts
    Exhibit Human-Interpretable Fine-Grained Specialization.* arXiv 2611.08089. Qwen3-30B-A3B layers 4, 30, 46; SAE latents decomposed
    exactly over experts; contribution more concentrated than gating. Relevance: (f). Status: [abstract].
20. **[bandarkar2026knowledge]** Lucas Bandarkar, Alan Ansell, Trevor Cohn. 2026. *Knowledge Localization in Mixture-of-Experts LLMs Using
    Cross-Lingual Inconsistency.* NeurIPS 2026; arXiv 2603.17102. Qwen3-30B-A3B; router-logit contrast; deactivating about 20 of 6,000
    experts breaks the answer in over 40 % of cases. Relevance: (f) causal knowledge experts. Status: [abstract].
21. **[hu2026awakening]** Wentao Hu, Yanbo Zhai, Xiaohui Hu, Mingkuan Zhao, Shanhong Yu, Xue Liu, Kaidong Yu, Shuangyong Song, Xuelong Li.
    2026. *Awakening Dormant Experts: Counterfactual Routing to Mitigate MoE Hallucinations.* arXiv 2604.14246. Qwen3-30B-A3B, DeepSeek-V2-
    Lite, others; Counterfactual Expert Impact by virtual ablation; +3.1 % factual accuracy. Status: [abstract + method paragraph].
22. **[gu2026routeflip]** Parvel Gu. 2026. *Detecting a Route Flip Is Easier Than Knowing Whether to Fix It: Causal Route-Mediated Damage in
    Quantized Mixture-of-Experts.* arXiv 2608.11212. OLMoE-1B-7B (+ two architectures); route-mediated fraction of 4-bit KV damage about
    0.31; flip detection AUC 0.772, helpful vs harmful at chance. Relevance: (e), (c). Status: [abstract].
23. **[caruzzo2026routing]** Cedric Caruzzo, Donggeun Yoo, Tae Soo Kim. 2026. *Routing Divergence Is Not Evidence of Behavioral Influence in
    Same-Weight MoE Self-Distillation.* arXiv 2608.15787. Seven checkpoints; exact routing-term / content-term split; routing term < half the
    context effect, mimicked by matched-norm noise. Relevance: patch semantics at the MoE site. Status: [abstract].
24. **[wang2026drift]** Yuanyi Wang et al. 2026. *Routing Drift Alone Does Not Diagnose Failure in Merged MoE LLMs.* arXiv 2609.32821.
    DeepSeekMoE, OLMoE, Qwen3-MoE; counterfactual routing interventions. Status: [abstract].
25. **[yoon2026misrouted]** Youngsik Yoon, Siwei Wang, Wei Chen, Jungseul Ok. 2026. *When Are Experts Misrouted? Counterfactual Routing
    Analysis in Mixture-of-Experts Language Models.* arXiv 2605.07260. Qwen3-30B-A3B, GPT-OSS-20B, DeepSeek-V2-Lite, OLMoE. Status: [abstract].
26. **[hu2026activated]** Guimin Hu, Meng Li, Qiwei Peng, Lijie Hu, Boyan Xu, Ruichu Cai. 2026. *What Gets Activated: Uncovering Domain and
    Driver Experts in MoE Language Models.* arXiv 2601.10159. Mixtral-8x7B, DeepSeek-MoE-16B, Qwen1.5-MoE-A2.7B; KL-based causal-effect
    metric. Status: [read: method excerpts].
27. **[wang2026deconstructing]** Bo Wang, Junzhuo Li, Hong Chen, Yuanlin Chu, Yuxuan Fan, Xuming Hu. 2026. *Deconstructing Pre-training:
    Knowledge Attribution Analysis in MoE and Dense Models.* AAAI 2026; arXiv 2601.08383. OLMoE vs OLMo-7B checkpoints; Gated-LPI; top ~1 %
    of MoE neurons carry > 45 % of positive updates; head masking < 10 % (MoE) vs > 50 % (dense) HIT@10 loss. Relevance: (g). Status:
    [abstract].
28. **[chaudhari2026crosscoders]** Marmik Chaudhari, Nishkal Hundia, Idhant Gulati. 2026. *Sparse Crosscoders for diffing MoEs and Dense
    models.* arXiv 2603.05805. Toy 5-layer MoE vs dense; fewer, more specific MoE features. Status: [abstract, via search summary].
29. **[chaudhari2025sparsity]** Marmik Chaudhari, Jeremi Nuer, Rome Thorstenson. 2025. *Sparsity and Superposition in Mixture of Experts.*
    arXiv 2510.23671. Toy models; network sparsity -> monosemanticity. Status: [abstract].
30. **[xu2026pattern]** Yongzhong Xu. 2026. *Pattern Selectivity is Not Task-Causal Structure.* arXiv 2606.05378. Head circuits in Pythia-1B,
    OLMo-1B, OLMoE-1B-7B. Status: [abstract].
31. **[pandey2026sycophancy]** Manav Pandey. 2026. *LLMs Know They're Wrong and Agree Anyway: The Shared Sycophancy-Lying Circuit.* arXiv
    2604.19117. Head-level patching in 13 checkpoints incl. Mixtral-8x7B-Instruct (rho = 0.93). Status: [read: excerpts].
32. **[achtibat2024attnlrp]** Reduan Achtibat, Sayed Mohammad Vakilzadeh Hatefi, Maximilian Dreyer, Aakriti Jain, Thomas Wiegand, Sebastian
    Lapuschkin, Wojciech Samek. 2024. *AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers.* ICML 2024; arXiv
    2402.05602. Input attribution evaluated on Mixtral 8x7b; routing named as a challenge, no router rule. Status: [read: excerpts].
33. **[schug2026sparsely]** Simon Schug. 2026. *Sparsely gated tiny linear experts.* arXiv 2606.07414. Trained sparsely gated linear-neuron
    FFNs; interprets their circuits; cites Arora et al. and Herbst et al. Relevance: low. Status: [abstract + excerpt].
34. **[yap2026behavioral]** Jia Qing Yap. 2026. *Behavioral Steering in a 35B MoE Language Model via SAE-Decoded Probe Vectors.* arXiv
    2603.16335. SAEs on Qwen3.5-35B-A3B residual stream; steering. Status: [abstract].
35. **[deng2026qwenscope]** Boyi Deng et al. 2026. *Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models.*
    arXiv 2605.11887. SAE suite for Qwen3 / Qwen3.5 incl. MoE variants. Status: [abstract].
36. **[sathyanarayanan2026bypassing]** Anish Sathyanarayanan, Aditya Nagarsekar, Aarush Rathore. 2026. *Bypassing the Rationale: Causal
    Auditing of Implicit Reasoning in Language Models.* arXiv 2602.03994. Layerwise activation patching of CoT tokens; MoE models "show more
    distributed mediation". Status: [abstract].
37. **[c4554ndr42026moecircuit]** c4554ndr4 (GitHub handle). 2026. *moe-circuit-discovery.* https://github.com/c4554ndr4/moe-circuit-discovery.
    GPT-OSS-20B; contrastive route-weighted activation ranking of expert neurons, ablation of 200 neurons lowers detected refusals 43/60 ->
    0/60 in one run. Status: [read: README].

### B. MoE routing and specialisation with interventions but no attribution method (adjacent)

38. **[fayyaz2026steering]** Mohsen Fayyaz et al. 2026. *Steering MoE LLMs via Expert (De)Activation.* ICLR 2026; arXiv 2509.09660. 11
    benchmarks, 6 LLMs (incl. Qwen3-30B-A3B); safety up to +20 %, faithfulness +27 %. Status: [abstract].
39. **[bandarkar2026multilingual]** Lucas Bandarkar, Chenyuan Yang, Mohsen Fayyaz, Junlin Hu, Nanyun Peng. 2026. *Multilingual Routing in
    Mixture-of-Experts.* ICLR 2026; arXiv 2510.04694. Language-specific routing early and late, aligned in the middle. Status: [abstract].
40. **[lasy2026routerinterp]** Ilya Lasy, Nora Yinuo Cai, Kola Ayonrinde. 2026. *RouterInterp: Understanding Superposed Specialisation in
    Mixture of Experts Routing.* ICML 2026; arXiv 2610.11775. gpt-oss-20b; SAE features explain routing with about 65 % higher detection
    accuracy than token statistics. Status: [abstract].
41. **[su2026super]** Zunhai Su et al. 2026. *Unveiling Super Experts in Mixture-of-Experts Large Language Models.* ICLR 2026; arXiv
    2507.23279. Pruning three of 6,144 experts breaks Qwen3-30B-A3B; super experts cause massive activations. Status: [abstract].
42. **[athmaram2026routing]** Mukund Athmaram, Manoj Rao, Liang Ma. 2026. *What MoE Routing Controls: Causal Interventions on Expert
    Trajectories.* arXiv 2611.22120. Router-logit path steering in Qwen3-30B-A3B. Status: [abstract].
43. **[wang2026myth]** Xi Wang, Soufiane Hayou, Eric Nalisnick. 2026. *The Myth of Expert Specialization in MoEs.* arXiv 2604.09780.
    Status: [abstract].
44. **[zhou2026ramp]** Zhenhong Zhou, Mao Zheng, Mingyang Song, Qiankun Li, Kun Wang, Junfeng Fang. 2026. *Understanding Mixture-of-Experts
    Language Models Beyond Expert Boundaries.* arXiv 2611.13975. Routing-aware magnitude profiling of domain neuron sets (58-74 % overlap
    within domain, 15-24 % across). Status: [abstract].
45. **[ternovtsii2026geometric]** Ivan Ternovtsii, Yurii Bilak. 2026. *Geometric Routing Enables Causal Expert Control in Mixture of
    Experts.* arXiv 2604.14434. Self-trained cosine-routed rank-1 experts; early layers separate tokens by frequency. Status: [abstract].
46. **[gu2026moeedit]** Yupu Gu, Rongzhe Wei, Andy Zhu, Pan Li. 2026. *MoEEdit: Efficient and Routing-Stable Knowledge Editing for
    Mixture-of-Experts LLMs.* ICLR 2026; arXiv 2602.10965. Status: [unverified] (title / venue only).
47. **[jiang2024mixtral]** Albert Q. Jiang et al. 2024. *Mixtral of Experts.* arXiv 2401.04088. Status: [abstract].
48. **[xue2024openmoe]** Fuzhao Xue et al. 2024. *OpenMoE.* arXiv 2402.01739. Routing "predominantly based on token IDs". Status: [abstract].
49. **[muennighoff2025olmoe]** Niklas Muennighoff et al. 2025. *OLMoE: Open Mixture-of-Experts Language Models.* arXiv 2409.02060 (venue not checked here).
    Status: [abstract].
50. **[olson2025probing]** Matthew Lyle Olson et al. 2025. *Probing Semantic Routing in Large Mixture-of-Expert Models.* Findings of ACL
    2025; arXiv 2502.10928. Status: [abstract].
51. **[zhang2026locate]** Hengyuan Zhang et al. 2026. *Locate, Steer, and Improve: A Practical Survey of Actionable Mechanistic
    Interpretability in Large Language Models.* Findings of ACL 2026; arXiv 2601.14004. Says MoE routers / routing decisions are "natural
    functional objects" for dense localisation tools. Status: [read: MoE paragraph].
52. **[simeonc2022mixture]** simeon_c. 2022. *Are Mixture-of-Experts Transformers More Interpretable Than Dense Transformers?* LessWrong,
    2022-12-31. Discussion only, no experiments. Status: [read via fetch summary].
53. EXACT: *Expert Attribution via Causal Tracing for Targeted Knowledge Unlearning in Mixture-of-Experts Language Models.* International
    Conference on Intelligent Computing 2026 (Semantic Scholar venue); ResearchGate only; per a search snippet it screens experts by
    differential routing and verifies them by causal tracing with routing frozen. Authors and arXiv ID not found. Status: [unverified]; no
    BibTeX entry.

### C. Dense-model method papers our claims are measured against (none evaluates an MoE)

54. **[marks2025sparse]** Samuel Marks, Can Rager, Eric J. Michaud, Yonatan Belinkov, David Bau, Aaron Mueller. 2025. *Sparse Feature Circuits.*
    ICLR 2025; arXiv 2403.19647. AtP underestimates the layer-0 MLP and early residual stream; IG over the activations fixes it. Status:
    [read: section 3, Appendix H text].
55. **[zhang2026lies]** Luyang Zhang, Jialu Wang. 2026. *When Attribution Patching Lies: Diagnosis and a Second-Order Correction.* arXiv
    2606.09899. Five dense families (124M-9B); error from downstream nonlinearities; layer 0 largest third-order term; HVP correction.
    Status: [read: abstract, excerpts].
56. **[zhang2026guided]** Luyang Zhang, Minxing Zheng, Jialu Wang. 2026. *Correcting Attribution Patching with a Few Exact Measurements.*
    arXiv 2610.27393. Dense (Gemma, Qwen3-8B/14B/32B); close to our nominate-then-patch. Status: [abstract].
57. **[mueller2025mib]** Aaron Mueller et al. 2025. *MIB: A Mechanistic Interpretability Benchmark.* ICML 2025; arXiv 2504.13151. EAP-IG-
    inputs with counterfactual ablation generally best; exact edge patching "does not always perform best"; four dense models. Status:
    [read: abstract, 3.3].
58. **[hanna2024faith]** Michael Hanna, Sandro Pezzelle, Yonatan Belinkov. 2024. *Have Faith in Faithfulness.* COLM 2024; arXiv 2403.17806.
    EAP-IG (input interpolation). Status: [checked: no MoE; details in docs/lit/ig_methods.md].
59. **[kramar2024atp]** János Kramár, Tom Lieberum, Rohin Shah, Neel Nanda. 2024. *AtP*.* arXiv 2403.00745. Status: [checked: no MoE].
60. **[jafari2025relp]** Farnoush Rezaei Jafari, Oliver Eberle, Ashkan Khakzar, Neel Nanda. 2025. *RelP.* arXiv 2508.21258. Status:
    [checked: no MoE].
61. **[arora2026sparse]** Aryaman Arora, Zhengxuan Wu, Jacob Steinhardt, Sarah Schwettmann. 2026. *Language Model Circuits Are Sparse in the
    Neuron Basis.* arXiv 2601.22594. MoE only in the discussion ("mixture-of-experts MLPs explicitly enforce sparsity"). Status: [checked:
    MoE paragraph].
62. **[syed2024attribution]** Aaquib Syed, Can Rager, Arthur Conmy. 2024. *Attribution Patching Outperforms Automated Circuit Discovery.*
    BlackboxNLP 2024. Status: [unverified] (reference from Xu et al.).
63. **[heimersheim2024patching]** Stefan Heimersheim, Neel Nanda. 2024. *How to use and interpret activation patching.* arXiv 2404.15255.
    Status: [not re-read here; see docs/lit/circuit_evaluation.md].
64. **[wang2023ioi]** Kevin Wang, Alexandre Variengien, Arthur Conmy, Buck Shlegeris, Jacob Steinhardt. 2023. *Interpretability in the Wild.*
    ICLR 2023; arXiv 2211.00593. Negative name movers. Status: [not re-read].
65. **[mcdougall2023copy]** Callum McDougall, Arthur Conmy, Cody Rushing, Thomas McGrath, Neel Nanda. 2023. *Copy Suppression.* arXiv
    2310.04625. Status: [unverified here].
66. **[meng2022locating]** Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov. 2022. *Locating and Editing Factual Associations in GPT.*
    NeurIPS 2022; arXiv 2202.05262. Status: [not re-read].

---

## 3. Claim-by-claim novelty table

| claim | verdict | must cite | our delta (what no paper has) |
|---|---|---|---|
| (a) late final-position experts found by every method | partially pre-empted | Lu et al. 2026; Kompella and Mahajan 2026; Shabalin and Piotrowski 2026 (App. N); Herbst et al. 2026; Marks et al. 2025 (dense: AtP accurate except early layers) | agreement of RelP, gradient, AtP, two IG kinds with EXHAUSTIVE expert patching, across 4 MoE models and 16 tasks (last-8-layer Pearson 0.96-0.997) |
| (b) single-point methods miss early large-write sites, MoE and dense alike | partially pre-empted (dense AtP) | Marks et al. 2025 (layer-0 MLP / early residual underestimated, IG fixes); Zhang and Wang 2026 (layer-0 nonlinearity); Kramár et al. 2024 | the miss holds for RelP's LRP rules too, in MoE and dense; sized against exact patches (RelP 3-6 % vs IG over inputs 0.68-1.50 of the layer 0-2 effect); absent where there is no early site (OLMoE) |
| (c) extra MoE channel: later routing changes hidden by a frozen router | partially pre-empted (mechanism) | Xu et al. 2026 (replacement switches later routing; derivatives miss it); Nguyen 2026 (recomputed top-k breaks IG completeness; freezing helps); Gu 2026; Li et al. ICLR 2026 | the channel explains RelP's early-site miss; sized per site / model / task (Qwen3 SVA 60-87 %, CounterFact 61 %, two-hop 36 %; Mixtral SVA about 1 %); late experts unaffected; it is the only MoE-specific part of the early miss |
| (d) IG over the inputs is the best selector under the denoising swap | partially pre-empted (dense edges) | MIB 2025; Hanna et al. 2024; Arora et al. 2026 (IG over activations for neurons); Xu et al. 2026 (IG5 on expert replacements) | first test on MoE units (experts, expert-positions, neurons) against RelP and IG over the activations; two IG forms (standard, conductance); frozen-router path |
| (e) exhaustive single expert patches are a weak reference | partially pre-empted (ingredients) | Gu 2026 (numerical route flips); Xu et al. 2026 (FP32 vs BF16); MIB 2025 (exact patching not always best); Heimersheim and Nanda 2024; Lu et al. 2026 (routed-set, not singleton) | measured bf16 noise floor of single-expert patches and its amplification by routing near-ties (MoE 3x its dense sibling; fp32 removes it); distributed layer-0 effects in Mixtral-8x22B; consequence: method agreement is bounded by the reference's reliability |
| (f) expert task map (task families; negative writers in retrieval; layer-0 token-type experts) | partially pre-empted (observational) | Herbst et al. 2026; Zhuo et al. 2026; Bandarkar, Ansell, Cohn 2026; Salomone et al. 2026; Ye et al. 2026; Xue et al. 2024 (OpenMoE); Su et al. 2026 (super experts); Kompella and Mahajan 2026 (opposing components) | causal (patching-validated) map over 16 tasks; a family of late routed experts writing against the answer in retrieval tasks; a single layer-0 token-type expert carrying a whole task difference (Mixtral L0E002) |
| (g) MoE circuits need more neurons, but more task-specific ones | partially pre-empted (specificity, observational) | Herbst et al. 2026; Shabalin and Piotrowski 2026; Tigges et al. 2026 (Goodfire; sizes in an MoE, no dense comparison); Wang et al. 2026 (AAAI); Chaudhari et al. 2026 / 2025 (toy) | matched MoE vs dense causal circuits on identical tasks with one method: 1.5-4.8x (Qwen3-4B) and 2.4-3.6x (Mistral-7B) more neurons, cross-task Jaccard 0.010-0.017 vs 0.027-0.041 |
| (h) the comparison itself (7 method variants, 3 granularities, 4 MoE + 3 dense models, 16 tasks, 4 tests) | novel | Xu et al. 2026; Javat and Kazakov 2026; MIB 2025; Arora et al. 2026; Lu et al. 2026 (limitations name this gap) | no published benchmark of circuit-discovery methods on pretrained MoE LMs against exhaustive patching; no MoE in MIB, RelP or Arora et al. |

The papers we must engage with most (in order): Xu et al. 2611.26075 (mechanism of (c), closest method comparison); Shabalin and
Piotrowski 2610.24521 together with Tigges et al. (Goodfire) 2026 (RelP on MoE; neuron sparsity in an MoE, (g)); Nguyen 2605.23080 (frozen
routing on the IG path); Marks et al. 2403.19647 (dense precedent of (b)); Herbst et al. 2604.02178 (specialisation and neuron specificity,
(f), (g)); Lu et al. 2606.03780 (our baseline, and the gap it names).

---

## 4. BibTeX

Generated from arXiv metadata (titles and author lists as listed on arXiv, 2026-11-24); venues as stated in section 2. Keys: authorYYYYword.

```bibtex
@misc{xu2026beyond,
  title = {{Understanding MoE Decisions Beyond Gradients}},
  author = {Zhen Xu and Zitao Zhang and Kevin Zhao and Xuefeng Liu},
  year = {2026},
  eprint = {2611.26075},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.26075}
}
@inproceedings{shabalin2026neurons,
  title = {{Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise}},
  author = {Stepan Shabalin and Mateusz Piotrowski},
  year = {2026},
  booktitle = {NeurIPS 2026 Workshop: Interpretability as a Science},
  eprint = {2610.24521},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2610.24521}
}
@misc{nguyen2026attribution,
  title = {{The Attribution Contract for Generative Language Models}},
  author = {Giang Nguyen},
  year = {2026},
  eprint = {2605.23080},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2605.23080}
}
@inproceedings{engmann2026observation,
  title = {{From Observation to Intervention: A Causal Audit of Expert Importance in Mixture-of-Experts Models}},
  author = {Leonard Engmann and Christian Medeiros Adriano and Holger Giese},
  year = {2026},
  booktitle = {ICML 2026 Workshop on Philosophy of Science Meets Machine Learning (non-archival)},
  eprint = {2606.10703},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2606.10703}
}
@inproceedings{herbst2026expert,
  title = {{The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level}},
  author = {Jeremy Herbst and Stefan Wermter and Jae Hee Lee},
  year = {2026},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  eprint = {2604.02178},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2604.02178}
}
@inproceedings{lu2026expert,
  title = {{Expert-Aware Causal Tracing of Factual Recall in Sparse MoE Language Models}},
  author = {Yuetian Lu and Ali Modarressi and Yihong Liu and Hinrich Schütze},
  year = {2026},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  eprint = {2606.03780},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2606.03780}
}
@misc{du2026routeverify,
  title = {{RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models}},
  author = {Yucheng Du and Ryan A. Rossi and Xiyang Hu},
  year = {2026},
  eprint = {2611.25780},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.25780}
}
@inproceedings{li2025decoding,
  title = {{Decoding Knowledge Attribution in Mixture-of-Experts: A Framework of Basic-Refinement Collaboration and Efficiency Analysis}},
  author = {Junzhuo Li and Bo Wang and Xiuze Zhou and Peijie Jiang and Jia Liu and Xuming Hu},
  year = {2025},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)},
  eprint = {2505.24593},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2505.24593}
}
@misc{bistras2026router,
  title = {{The Router Already Knows}},
  author = {Andrew Bistras and Marty Johnson},
  year = {2026},
  eprint = {2610.27421},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2610.27421}
}
@misc{islam2026explaining,
  title = {{Explaining the Roles of Experts in Mixture-of-Experts LLMs for Personalization}},
  author = {Sekh Mainul Islam and Pepa Atanasova and Isabelle Augenstein},
  year = {2026},
  eprint = {2610.22127},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2610.22127}
}
@misc{siddiky2026safety,
  title = {{Safety-Oriented Routing Analysis of Mixtral MoE Under Benign and Harmful Prompts}},
  author = {Md Nurul Absar Siddiky},
  year = {2026},
  eprint = {2605.24270},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2605.24270}
}
@misc{javat2026persistent,
  title = {{A Persistent State for Auditable Mixture-of-Experts Routing}},
  author = {Abdurrahman Javat and Allan Kazakov},
  year = {2026},
  eprint = {2609.34634},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2609.34634}
}
@inproceedings{chaudhari2026moelens,
  title = {{MoE Lens -- An Expert Is All You Need}},
  author = {Marmik Chaudhari and Idhant Gulati and Nishkal Hundia and Pranav Karra and Shivam Raval},
  year = {2026},
  booktitle = {ICLR 2025 Workshop on Sparsity in LLMs},
  eprint = {2603.05806},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2603.05806}
}
@misc{kompella2026decided,
  title = {{Decided Upstream, Written Late: Locating and Pricing the Cross-Lingual Refusal Circuit of a Multilingual MoE}},
  author = {Ramakrishna P. Kompella and Aadit Mahajan},
  year = {2026},
  eprint = {2608.08032},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2608.08032}
}
@misc{ye2026polysemantic,
  title = {{Polysemantic Experts, Monosemantic Paths: Routing as Control in MoEs}},
  author = {Charles Ye and Bo Yuan and Lee Sharkey},
  year = {2026},
  eprint = {2604.17837},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2604.17837}
}
@misc{salomone2026modular,
  title = {{How Modular Is a Frontier Mixture-of-Experts? A Pre-registered Causal Test in Which Apparent Expert Modularity Mostly Dissolves}},
  author = {Tony Salomone and Deep Gandhi and Ali Asaria},
  year = {2026},
  eprint = {2606.25092},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2606.25092}
}
@misc{zhuo2026sae,
  title = {{SAE Interprets MoE: Sparse AutoEncoders Reveal That MoE Experts Exhibit Human-Interpretable Fine-Grained Specialization}},
  author = {Anyuan Zhuo and Shaohua Zhang and Yuan Lin and Pinyan Lu},
  year = {2026},
  eprint = {2611.08089},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.08089}
}
@inproceedings{bandarkar2026knowledge,
  title = {{Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency}},
  author = {Lucas Bandarkar and Alan Ansell and Trevor Cohn},
  year = {2026},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  eprint = {2603.17102},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2603.17102}
}
@misc{hu2026awakening,
  title = {{Awakening Dormant Experts:Counterfactual Routing to Mitigate MoE Hallucinations}},
  author = {Wentao Hu and Yanbo Zhai and Xiaohui Hu and Mingkuan Zhao and Shanhong yu and Xue Liu and Kaidong Yu and Shuangyong Song and Xuelong Li},
  year = {2026},
  eprint = {2604.14246},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2604.14246}
}
@misc{gu2026routeflip,
  title = {{Detecting a Route Flip Is Easier Than Knowing Whether to Fix It: Causal Route-Mediated Damage in Quantized Mixture-of-Experts}},
  author = {Parvel Gu},
  year = {2026},
  eprint = {2608.11212},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2608.11212}
}
@misc{caruzzo2026routing,
  title = {{Routing Divergence Is Not Evidence of Behavioral Influence in Same-Weight MoE Self-Distillation}},
  author = {Cedric Caruzzo and Donggeun Yoo and Tae Soo Kim},
  year = {2026},
  eprint = {2608.15787},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2608.15787}
}
@misc{wang2026drift,
  title = {{Routing Drift Alone Does Not Diagnose Failure in Merged MoE LLMs}},
  author = {Yuanyi Wang and Yanggan Gu and Su Lu and Guanghao Zhu and Pengkai Wang and Yifan Yang and Congkai Xie and Zhaoyi Yan and Jianmin Wu and Hongxia Yang},
  year = {2026},
  eprint = {2609.32821},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2609.32821}
}
@misc{yoon2026misrouted,
  title = {{When Are Experts Misrouted? Counterfactual Routing Analysis in Mixture-of-Experts Language Models}},
  author = {Youngsik Yoon and Siwei Wang and Wei Chen and Jungseul Ok},
  year = {2026},
  eprint = {2605.07260},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2605.07260}
}
@misc{hu2026activated,
  title = {{What Gets Activated: Uncovering Domain and Driver Experts in MoE Language Models}},
  author = {Guimin Hu and Meng Li and Qiwei Peng and Lijie Hu and Boyan Xu and Ruichu Cai},
  year = {2026},
  eprint = {2601.10159},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2601.10159}
}
@inproceedings{wang2026deconstructing,
  title = {{Deconstructing Pre-training: Knowledge Attribution Analysis in MoE and Dense Models}},
  author = {Bo Wang and Junzhuo Li and Hong Chen and Yuanlin Chu and Yuxuan Fan and Xuming Hu},
  year = {2026},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  eprint = {2601.08383},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2601.08383}
}
@misc{chaudhari2026crosscoders,
  title = {{Sparse Crosscoders for diffing MoEs and Dense models}},
  author = {Marmik Chaudhari and Nishkal Hundia and Idhant Gulati},
  year = {2026},
  eprint = {2603.05805},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2603.05805}
}
@misc{chaudhari2025sparsity,
  title = {{Sparsity and Superposition in Mixture of Experts}},
  author = {Marmik Chaudhari and Jeremi Nuer and Rome Thorstenson},
  year = {2025},
  eprint = {2510.23671},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2510.23671}
}
@misc{xu2026pattern,
  title = {{Pattern Selectivity is Not Task-Causal Structure: A Cross-Architecture Mechanistic Study of Composed-Task Circuits in 1B-Class Language Models}},
  author = {Yongzhong Xu},
  year = {2026},
  eprint = {2606.05378},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2606.05378}
}
@misc{pandey2026sycophancy,
  title = {{LLMs Know They're Wrong and Agree Anyway: The Shared Sycophancy-Lying Circuit}},
  author = {Manav Pandey},
  year = {2026},
  eprint = {2604.19117},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2604.19117}
}
@inproceedings{achtibat2024attnlrp,
  title = {{AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers}},
  author = {Reduan Achtibat and Sayed Mohammad Vakilzadeh Hatefi and Maximilian Dreyer and Aakriti Jain and Thomas Wiegand and Sebastian Lapuschkin and Wojciech Samek},
  year = {2024},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  eprint = {2402.05602},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2402.05602}
}
@misc{schug2026sparsely,
  title = {{Sparsely gated tiny linear experts}},
  author = {Simon Schug},
  year = {2026},
  eprint = {2606.07414},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2606.07414}
}
@misc{yap2026behavioral,
  title = {{Behavioral Steering in a 35B MoE Language Model via SAE-Decoded Probe Vectors: One Agency Axis, Not Five Traits}},
  author = {Jia Qing Yap},
  year = {2026},
  eprint = {2603.16335},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2603.16335}
}
@misc{deng2026qwenscope,
  title = {{Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models}},
  author = {Boyi Deng and Xu Wang and Yaoning Wang and Yu Wan and Yubo Ma and Baosong Yang and Haoran Wei and Jialong Tang and Huan Lin and Ruize Gao and Tianhao Li and Qian Cao and Xuancheng Ren and Xiaodong Deng and An Yang and Fei Huang and Dayiheng Liu and Jingren Zhou},
  year = {2026},
  eprint = {2605.11887},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2605.11887}
}
@misc{sathyanarayanan2026bypassing,
  title = {{Bypassing the Rationale: Causal Auditing of Implicit Reasoning in Language Models}},
  author = {Anish Sathyanarayanan and Aditya Nagarsekar and Aarush Rathore},
  year = {2026},
  eprint = {2602.03994},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2602.03994}
}
@inproceedings{fayyaz2026steering,
  title = {{Steering MoE LLMs via Expert (De)Activation}},
  author = {Mohsen Fayyaz and Ali Modarressi and Hanieh Deilamsalehy and Franck Dernoncourt and Ryan Rossi and Trung Bui and Hinrich Schütze and Nanyun Peng},
  year = {2026},
  booktitle = {International Conference on Learning Representations (ICLR)},
  eprint = {2509.09660},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2509.09660}
}
@inproceedings{bandarkar2026multilingual,
  title = {{Multilingual Routing in Mixture-of-Experts}},
  author = {Lucas Bandarkar and Chenyuan Yang and Mohsen Fayyaz and Junlin Hu and Nanyun Peng},
  year = {2026},
  booktitle = {International Conference on Learning Representations (ICLR)},
  eprint = {2510.04694},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2510.04694}
}
@inproceedings{lasy2026routerinterp,
  title = {{RouterInterp: Understanding Superposed Specialisation in Mixture of Experts Routing}},
  author = {Ilya Lasy and Nora Yinuo Cai and Kola Ayonrinde},
  year = {2026},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  eprint = {2610.11775},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2610.11775}
}
@inproceedings{su2026super,
  title = {{Unveiling Super Experts in Mixture-of-Experts Large Language Models}},
  author = {Zunhai Su and Qingyuan Li and Hao Zhang and Weihao Ye and Qibo Xue and YuLei Qian and Yuchen Xie and Ngai Wong and Kehong Yuan},
  year = {2026},
  booktitle = {International Conference on Learning Representations (ICLR)},
  eprint = {2507.23279},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2507.23279}
}
@misc{athmaram2026routing,
  title = {{What MoE Routing Controls: Causal Interventions on Expert Trajectories}},
  author = {Mukund Athmaram and Manoj Rao and Liang Ma},
  year = {2026},
  eprint = {2611.22120},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.22120}
}
@misc{wang2026myth,
  title = {{The Myth of Expert Specialization in MoEs: Why Routing Reflects Geometry, Not Necessarily Domain Expertise}},
  author = {Xi Wang and Soufiane Hayou and Eric Nalisnick},
  year = {2026},
  eprint = {2604.09780},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2604.09780}
}
@misc{zhou2026ramp,
  title = {{Understanding Mixture-of-Experts Language Models Beyond Expert Boundaries}},
  author = {Zhenhong Zhou and Mao Zheng and Mingyang Song and Qiankun Li and Kun Wang and Junfeng Fang},
  year = {2026},
  eprint = {2611.13975},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2611.13975}
}
@misc{ternovtsii2026geometric,
  title = {{Geometric Routing Enables Causal Expert Control in Mixture of Experts}},
  author = {Ivan Ternovtsii and Yurii Bilak},
  year = {2026},
  eprint = {2604.14434},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2604.14434}
}
@inproceedings{gu2026moeedit,
  title = {{MoEEdit: Efficient and Routing-Stable Knowledge Editing for Mixture-of-Experts LLMs}},
  author = {Yupu Gu and Rongzhe Wei and Andy Zhu and Pan Li},
  year = {2026},
  booktitle = {International Conference on Learning Representations (ICLR)},
  eprint = {2602.10965},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2602.10965}
}
@misc{jiang2024mixtral,
  title = {{Mixtral of Experts}},
  author = {Albert Q. Jiang and Alexandre Sablayrolles and Antoine Roux and Arthur Mensch and Blanche Savary and Chris Bamford and Devendra Singh Chaplot and Diego de las Casas and Emma Bou Hanna and Florian Bressand and Gianna Lengyel and Guillaume Bour and Guillaume Lample and Lélio Renard Lavaud and Lucile Saulnier and Marie-Anne Lachaux and Pierre Stock and Sandeep Subramanian and Sophia Yang and Szymon Antoniak and Teven Le Scao and Théophile Gervet and Thibaut Lavril and Thomas Wang and Timothée Lacroix and William El Sayed},
  year = {2024},
  eprint = {2401.04088},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2401.04088}
}
@misc{xue2024openmoe,
  title = {{OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models}},
  author = {Fuzhao Xue and Zian Zheng and Yao Fu and Jinjie Ni and Zangwei Zheng and Wangchunshu Zhou and Yang You},
  year = {2024},
  eprint = {2402.01739},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2402.01739}
}
@misc{muennighoff2025olmoe,
  title = {{OLMoE: Open Mixture-of-Experts Language Models}},
  author = {Niklas Muennighoff and Luca Soldaini and Dirk Groeneveld and Kyle Lo and Jacob Morrison and Sewon Min and Weijia Shi and Pete Walsh and Oyvind Tafjord and Nathan Lambert and Yuling Gu and Shane Arora and Akshita Bhagia and Dustin Schwenk and David Wadden and Alexander Wettig and Binyuan Hui and Tim Dettmers and Douwe Kiela and Ali Farhadi and Noah A. Smith and Pang Wei Koh and Amanpreet Singh and Hannaneh Hajishirzi},
  year = {2025},
  eprint = {2409.02060},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2409.02060}
}
@inproceedings{olson2025probing,
  title = {{Probing Semantic Routing in Large Mixture-of-Expert Models}},
  author = {Matthew Lyle Olson and Neale Ratzlaff and Musashi Hinck and Man Luo and Sungduk Yu and Chendi Xue and Vasudev Lal},
  year = {2025},
  booktitle = {Findings of the Association for Computational Linguistics},
  eprint = {2502.10928},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2502.10928}
}
@inproceedings{zhang2026locate,
  title = {{Locate, Steer, and Improve: A Practical Survey of Actionable Mechanistic Interpretability in Large Language Models}},
  author = {Hengyuan Zhang and Zhihao Zhang and Mingyang Wang and Zunhai Su and Yiwei Wang and Qianli Wang and Shuzhou Yuan and Ercong Nie and Xufeng Duan and Feijiang Han and Qibo Xue and Zeping Yu and Chenming Shang and Xiao Liang and Jing Xiong and Hui Shen and Chaofan Tao and Zhengwu Liu and Senjie Jin and Zhiheng Xi and Dongdong Zhang and Sophia Ananiadou and Tao Gui and Ruobing Xie and Hayden Kwok-Hay So and Hinrich Schütze and Xuanjing Huang and Qi Zhang and Ngai Wong},
  year = {2026},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  eprint = {2601.14004},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2601.14004}
}
@inproceedings{marks2025sparse,
  title = {{Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models}},
  author = {Samuel Marks and Can Rager and Eric J. Michaud and Yonatan Belinkov and David Bau and Aaron Mueller},
  year = {2025},
  booktitle = {International Conference on Learning Representations (ICLR)},
  eprint = {2403.19647},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2403.19647}
}
@misc{zhang2026lies,
  title = {{When Attribution Patching Lies: Diagnosis and a Second-Order Correction}},
  author = {Luyang Zhang and Jialu Wang},
  year = {2026},
  eprint = {2606.09899},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2606.09899}
}
@misc{zhang2026guided,
  title = {{Correcting Attribution Patching with a Few Exact Measurements}},
  author = {Luyang Zhang and Minxing Zheng and Jialu Wang},
  year = {2026},
  eprint = {2610.27393},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2610.27393}
}
@inproceedings{mueller2025mib,
  title = {{MIB: A Mechanistic Interpretability Benchmark}},
  author = {Aaron Mueller and Atticus Geiger and Sarah Wiegreffe and Dana Arad and Iván Arcuschin and Adam Belfki and Yik Siu Chan and Jaden Fiotto-Kaufman and Tal Haklay and Michael Hanna and Jing Huang and Rohan Gupta and Yaniv Nikankin and Hadas Orgad and Nikhil Prakash and Anja Reusch and Aruna Sankaranarayanan and Shun Shao and Alessandro Stolfo and Martin Tutek and Amir Zur and David Bau and Yonatan Belinkov},
  year = {2025},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  eprint = {2504.13151},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2504.13151}
}
@inproceedings{hanna2024faith,
  title = {{Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms}},
  author = {Michael Hanna and Sandro Pezzelle and Yonatan Belinkov},
  year = {2024},
  booktitle = {Conference on Language Modeling (COLM)},
  eprint = {2403.17806},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2403.17806}
}
@misc{kramar2024atp,
  title = {{AtP*: An efficient and scalable method for localizing LLM behaviour to components}},
  author = {János Kramár and Tom Lieberum and Rohin Shah and Neel Nanda},
  year = {2024},
  eprint = {2403.00745},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2403.00745}
}
@misc{jafari2025relp,
  title = {{RelP: Faithful and Efficient Circuit Discovery in Language Models via Relevance Patching}},
  author = {Farnoush Rezaei Jafari and Oliver Eberle and Ashkan Khakzar and Neel Nanda},
  year = {2025},
  eprint = {2508.21258},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2508.21258}
}
@misc{arora2026sparse,
  title = {{Language Model Circuits Are Sparse in the Neuron Basis}},
  author = {Aryaman Arora and Zhengxuan Wu and Jacob Steinhardt and Sarah Schwettmann},
  year = {2026},
  eprint = {2601.22594},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2601.22594}
}
@misc{heimersheim2024patching,
  title = {{How to use and interpret activation patching}},
  author = {Stefan Heimersheim and Neel Nanda},
  year = {2024},
  eprint = {2404.15255},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2404.15255}
}
@inproceedings{wang2023ioi,
  title = {{Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small}},
  author = {Kevin Wang and Alexandre Variengien and Arthur Conmy and Buck Shlegeris and Jacob Steinhardt},
  year = {2023},
  booktitle = {International Conference on Learning Representations (ICLR)},
  eprint = {2211.00593},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2211.00593}
}
@misc{mcdougall2023copy,
  title = {{Copy Suppression: Comprehensively Understanding an Attention Head}},
  author = {Callum McDougall and Arthur Conmy and Cody Rushing and Thomas McGrath and Neel Nanda},
  year = {2023},
  eprint = {2310.04625},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2310.04625}
}
@inproceedings{meng2022locating,
  title = {{Locating and Editing Factual Associations in GPT}},
  author = {Kevin Meng and David Bau and Alex Andonian and Yonatan Belinkov},
  year = {2022},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  eprint = {2202.05262},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2202.05262}
}
@misc{tigges2026neurons,
  title = {{Neurons as an Interpretable Basis}},
  author = {Tigges, Curt and Kowal, Matthew and McGrath, Thomas and Lewis, Owen and Cammarata, Nick},
  year = {2026},
  publisher = {Goodfire},
  note = {Research report, 2026-11-10},
  url = {https://www.goodfire.com/research/neurons-as-an-interpretable-basis}
}
@inproceedings{li2026crosslayer,
  title = {{Understanding Cross-Layer Contributions to Mixture-of-Experts Routing in LLMs}},
  author = {Li, Wengang and Zhang, Lingqi and Endo, Toshio and Wahib, Mohamed},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2026},
  url = {https://openreview.net/forum?id=BqyPLOkxFY}
}
@inproceedings{syed2024attribution,
  title = {{Attribution Patching Outperforms Automated Circuit Discovery}},
  author = {Syed, Aaquib and Rager, Can and Conmy, Arthur},
  booktitle = {Proceedings of the 7th BlackboxNLP Workshop: Analyzing and Interpreting Neural Networks for NLP},
  pages = {407--416},
  year = {2024}
}
@misc{c4554ndr42026moecircuit,
  title = {{moe-circuit-discovery}},
  author = {{c4554ndr4}},
  year = {2026},
  note = {GitHub repository (handle only)},
  url = {https://github.com/c4554ndr4/moe-circuit-discovery}
}
@misc{simeonc2022mixture,
  title = {{Are Mixture-of-Experts Transformers More Interpretable Than Dense Transformers?}},
  author = {{simeon\_c}},
  year = {2022},
  note = {LessWrong post, 2022-12-31},
  url = {https://www.lesswrong.com/posts/umkzHoeH2SJ2EcH6K/are-mixture-of-experts-transformers-more-interpretable-than}
}
```

---

## 5. Gaps (what this scan could not do or did not settle)

1. **ICLR 2026 cross-layer routing paper (Li, Zhang, Endo, Wahib) read at abstract level only.** OpenReview returned a bot challenge
   (HTTP 403) for the PDF and the API; no arXiv version was found. Needed: whether it validates its routing attribution against
   interventions on the OUTPUT (Javat and Kazakov report only router-margin correlations for it), and its four models.
2. **ICLR 2027 submissions not searchable.** OpenReview was blocked; web search found no ICLR 2027 submission on MoE circuit discovery,
   but the submissions (due about early October 2026) are public on OpenReview and should be checked by hand (keywords: mixture of experts,
   routing, attribution patching, circuit, relevance). Same for COLM 2026 and NeurIPS 2026 main-track accepted papers (only workshop
   listings and arXiv comments were seen).
3. **Semantic Scholar lags.** Its citation lists miss Shabalin and Piotrowski (cites Arora et al. and RelP) and the Goodfire report; a
   paper citing Xu et al. (2611.26075) or Shabalin and Piotrowski would not be indexed yet. Recheck citations of Xu et al., Nguyen,
   Shabalin and Piotrowski and Lu et al. before submission (Google Scholar "cited by" pages were not accessible to this agent).
4. **Abstract-only entries** (status [abstract]) were not read in full: Salomone et al., Zhuo et al., Bandarkar, Ansell and Cohn, Gu,
   Caruzzo et al., Wang et al. (merged MoE), Yoon et al., Wang et al. (AAAI 2026), Chaudhari et al. (crosscoders, sparsity), Su et al.
   (super experts), RouterInterp, SteerMoE, Multilingual Routing. None of their abstracts suggests an attribution-method comparison, but
   Zhuo et al. (exact per-expert decomposition of SAE latents on Qwen3-30B-A3B) and Bandarkar, Ansell and Cohn (knockout of ~20 experts on
   Qwen3-30B-A3B) touch claim (f) and should be read before writing the task-map section.
5. **Goodfire's RelP "modifications" appendix was not found** in the fetched HTML; whether they freeze routing in RelP (and how they treat
   the routing weight x expert-output product) matters for comparing their neuron counts with ours.
6. **Xu et al. is four days old** (2026-11-19) and may change; their BF16 results are a one-paragraph note. If a v2 adds early layers or
   circuits, claim (c) shrinks further.
7. **EXACT** (expert attribution via causal tracing for unlearning in MoE LMs, International Conference on Intelligent Computing 2026) is
   known only from a ResearchGate snippet; authors, models and method are unverified.
8. **Dense precedents for negative writers** (negative name movers, copy suppression, suppression neurons) were not re-read here; the
   early-experts and specialisation reviews (`docs/lit/early_experts.md`, `docs/lit/moe_specialisation.md`) should confirm the exact
   wording before the paper cites them for claim (f).
9. **Non-English and non-arXiv venues** (e.g. Chinese-language venues, AAAI / IJCAI papers without arXiv versions) were covered only
   through Semantic Scholar keyword search; papers indexed without abstracts could not be screened.
10. **No contact with authors**: whether Xu et al. or the Goodfire team ran RelP vs exhaustive patching comparisons internally is unknown.
