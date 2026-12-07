# Literature review for the Phase 10 paper: attribution methods on mixture-of-experts language models

Synthesis by the coordinator (2026-11-24) of six deep-research reviews run in parallel on 2026-11-23/24, one per topic, plus a model-choice
note. Every number and quote below is taken from a topic file, where it carries its source and a status mark ([read in full] /
[abstract] / [unverified]); check the topic file before citing. BibTeX for all 281 cited works (deduplicated by key and arXiv id):
`docs/lit/references.bib`.

| topic file | question | size |
|---|---|---|
| `docs/lit/moe_attribution_novelty.md` | what has been done on MoE LMs; claim-by-claim novelty; draft related work | 65 annotated entries |
| `docs/lit/ig_methods.md` | IG variants and other gradient / path methods for internals; best practice; theory; cost | ~55 entries |
| `docs/lit/relp_rules.md` | LRP / AttnLRP / RelP rules, the half rule, gates and routing, failure analyses | ~65 entries |
| `docs/lit/circuit_evaluation.md` | circuit tests (faithfulness, completeness, swap vs mean), combined scores, size axes, unpaired evaluation | ~1,300 lines; 910 citing papers screened |
| `docs/lit/moe_specialisation.md` | expert specialisation and routing 2021-2026; observational vs causal; behaviours to test | ~100 papers, 151 BibTeX |
| `docs/lit/early_experts.md` | early-layer / token-identity experts, super experts, the Mixtral layer-0 finding, top-k | ~60 entries, 69 full texts searched |
| `docs/lit/llama_moe_candidates.md` | which MoE is closest to Llama-3.1-8B (model choice, not a review) | 269 lines |

Limits common to all files: most 2026 preprints were read at abstract or section level (marked per entry); OpenReview blocked automated
access, so the ICLR 2026 paper on cross-layer contributions to MoE routing (Li, Zhang, Endo, Wahib) and ICLR 2027 submissions were not
read in full; a manual pass over OpenReview is still owed before submission.

## 1. Position of the paper

**Novel:** no published work compares several attribution methods against exhaustive expert patching on pretrained MoE language models,
with dense siblings and the circuit tests (`moe_attribution_novelty.md` 1.2, 3). Lu et al. (2606.03780, EMNLP 2026), whose protocol we
reproduced, name the missing "direct numerical benchmark against MoE attribution methods" in their own limitations. Every narrower claim of
ours has published neighbours and must be stated as an increment:

| our claim | closest published work | what we add |
|---|---|---|
| (a) late final-position experts are found by every method | Lu et al.; Kompella and Mahajan 2608.08032; Shabalin and Piotrowski 2610.24521 App. N; Herbst et al. 2604.02178 | agreement across methods, measured against exhaustive patching |
| (b) single-point methods miss early large-write sites | Marks et al. (Sparse Feature Circuits) App. H: attribution patching underestimates the layer-0 MLP and early residual in dense models, IG fixes it; Zhang and Wang 2606.09899 | the same miss for RelP, in MoE and dense models, with sizes |
| (c) a frozen router hides effects carried by later routing | Xu et al. 2611.26075 (2026-11-19): an expert replacement switches later expert choices; with later identities fixed the derivative error falls 0.0553 -> 0.000249 while 91.2 % of the effect remains (fp32, 1-3 mid layers, Qwen3.6 / Gemma 4); Nguyen 2605.23080: recomputed top-k breaks IG completeness on OLMoE, freezing helps | the channel located and sized at the sites where RelP fails, per model and task; shown to be the only MoE-specific part of the early miss |
| (d) IG over the inputs is the best selector | MIB (dense edges, EAP-IG-inputs best on average); Matryoshka attribution 2609.25518 (dense, MIB: IG-inputs ahead of RelP for heads and MLP blocks) | first test on MoE experts and neurons, and against RelP at node level |
| (e) exhaustive single patches are a weak reference | MIB ("exact patching does not always perform best"); route flips under numerics (Gu 2608.11212); fp32 vs bf16 sensitivity (Xu et al.); theory: Ancona et al. 2018 Prop. 4, Dhamdhere et al. 2019 | the measured bf16 noise floor amplified by routing near-ties; distributed early effects in Mixtral-8x22B |
| (f) expert task map, writing-against experts, layer-0 token-type expert | observational only (Herbst et al.; Zhuo et al.; Bandarkar et al.; OpenMoE) | a patching-validated map over 16 tasks; experts that write against the answer and a single layer-0 expert carrying a behaviour are reported nowhere |
| (g) MoE circuits need more, but more task-specific, neurons | specificity: Herbst et al., Shabalin and Piotrowski; neuron counts without a dense comparison: Tigges et al. (Goodfire, "Neurons as an Interpretable Basis", 2026-11-10: 0.2-0.8 % of active routed neurons recover 90 % of the margin in Qwen3.6-35B-A3B) | the matched MoE-vs-dense causal comparison |

Papers to engage most: Xu et al. 2611.26075; Shabalin and Piotrowski 2610.24521 ("Comparing Sparsified MLPs and Transcoders: Many Transcoder
Features Are Neurons in Disguise", NeurIPS 2026 workshop; RelP graphs on Gemma 4 26B-A4B in App. N, router treatment not stated) together
with Tigges et al. (Goodfire); Nguyen 2605.23080; Marks et al.; Herbst et al. 2604.02178 (ICML 2026); Engmann et al. 2606.10703. A draft
related-work paragraph (~250 words) and positioning statement (~100 words) are in `moe_attribution_novelty.md` 1.4. Speed matters: two of
the closest papers appeared in the five weeks before this review.

## 2. Question 1: do the dense-model attribution methods transfer to MoE units?

**Names and definitions** (`ig_methods.md` Q1).
- IG over the INPUTS for internal units = EAP-IG (Hanna, Pezzelle, Belinkov 2024, COLM; m = 5 steps, "even m = 3 would suffice").
- IG over each node's own ACTIVATION = Marks et al. (Sparse Feature Circuits, eq. 4, N = 10; reason: attribution patching underestimates
  the layer-0 MLP and early residual).
- The names "EAP-IG-inputs / -activations" and their costs O(Z) / O(Z x L) are MIB's (Mueller et al. 2025, ICML).
- **Our path-integral form is exactly conductance** (Dhamdhere, Sundararajan, Yan, ICLR 2019; cheap computation Shrikumar et al. 2018
  eq. 7); **our standard form is node-level EAP-IG-inputs.** Quadratures differ (ours trapezoid, theirs right-point). The paper must state the
  quadrature, both endpoints, and that top-k is recomputed at every path point but never differentiated.
- Endpoint conventions are inconsistent in the literature itself (Marks et al.'s eq. 4 vs their code, which Arora et al. copied; Hanna et
  al.'s library vs their eq. 3).

**Which IG is best practice.** Hanna et al. App. D: the activation variant performs similarly but is slower. MIB: EAP-IG-inputs is best on
average on both of its scores (exception: AUROC on the InterpBench ground-truth model); counterfactual ablations beat mean / optimal ones;
all MIB models are dense. No paper explains why input interpolation selects better (`ig_methods.md` Q2). Matryoshka attribution reports
that the standard and conductance forms "seem to strongly agree on MIB"; ours disagree at the early site (early-site share 0.78 vs 1.53 in
Qwen3; top-20 overlap with exhaustive patches 0.56 vs 0.34), which we can report as a finding with their own stated condition (small
activation steps along the path) as the reason it fails here.

**Why Arora et al. used IG over the activations.** No reason in v1 or v2; their code inherits Marks et al.'s implementation (docstring
"Implementation of sparse feature circuit"); node-level IG over the inputs is implemented and plotted as "IG-inputs (acts.)" but its run is
commented out; conductance is a stub (`ig_methods.md` Q3). IG over the inputs appears in the paper only for EDGES (MIB appendix). So Phase
9's "IG over the inputs beats RelP" does not contradict their text. Our cross-check (`docs/relp_transluce_check.md` 2d) adds that their IG
baseline does not interpolate as released; corrected, it beats RelP on their own faithfulness test on Qwen3-4B (Llama-3.1-8B, their model,
is being run in Phase 10).

**Why single patches are not ground truth** (`ig_methods.md` Q1). Ancona et al. 2018 Prop. 4: no additive attribution can match both
single-unit and whole-set effects unless the model is linear. Dhamdhere et al.: one-at-a-time ablations "artifactually favor gradient *
activation" (Pearson 0.92 / 0.99 vs conductance 0.79 / 0.88), which is exactly our pattern (single-patch lists agree best with RelP, IG
selects the best sets). Vaidyanathan et al. 2026: an interaction term in every patch, growing with patch size. Under the IG rule of
Lundstrom and Razaviyayn 2023, IG splits an AND or OR term equally among its members, as Shapley does (agent's derivation); single denoising
or noising patches give the two extremes. The only empirical IG-vs-Shapley comparison on components is Neuron Shapley (image filters):
our planned Shapley reference at the early site (X8) would be the first on transformer or MoE components.

**Cost.** No paper puts RelP, attribution patching, both IG variants and exhaustive patching on one cost axis, on any model; MIB's cost
classes are the closest. In our layer-streamed engine exhaustive patching is cheaper than 8-step IG on the two Mixtrals (330 s vs 623 s;
1,874 s vs 4,528 s per task), which the cost section must say.

## 3. Question 2: what does the router do to attribution?

**Our routing treatment has a name.** Freezing the routing weight and giving all relevance of the weight x expert-output product to the
expert output is "LRP-all" for that product (Arras et al. 2019's definition; Ali et al.'s "gating terms"; AttnLRP's CP-LRP handling of
Mixtral routing) (`relp_rules.md` 3.7, with suggested wording). Top-k selection is frozen in every LRP-type method; LRP-all does not cover
it and the paper must say so separately. The only router rule in the literature is AttnLRP / LXT's (1/2 of the relevance to the router,
1/2 to the expert, then the softmax rule), derived only for a zero baseline and evaluated only for input attribution on a 4-bit Mixtral
(top-1 0.78 -> 0.96); it violates implementation invariance and still freezes top-k. No better-founded rule exists for our purpose.

**The half rule** (`relp_rules.md` Q1, Q5). It first appears in RUDDER (arXiv 1806.07857, App. A9.4.2, "Alternative 1", not the authors'
preferred choice) and was named "LRP-half" by Arras et al. 2019. Every derivation (Shapley with a zero baseline, AttnLRP's Taylor argument,
Euler / Hesse) splits a product relative to ZERO; none covers the counterfactual difference RelP scores. Comparisons of gate rules disagree
(LSTM: signal-take-all beats half, toy 99.995 vs 29.0; Mamba: half wins 1.978 vs 1.577) and none compares rules against activation
patching. Consequences for the paper: do not call the half rule theoretically calibrated (our neuron-level calibration is a cancellation of
errors from the frozen quantities); Arora et al.'s completeness property holds relative to zero only, not for counterfactual effects. For a
counterfactual difference the exact split of a product is Δa·(b+b')/2 + Δb·(a+a')/2 (agent's derivation, not found published); a
single-pass "RelP-cf" with this rule is being tested (X10 in `docs/relp_moe_phase10_plan.md`).

**RelP itself.** Jafari, Eberle, Khakzar, Nanda 2025 (arXiv 2508.21258) is a NeurIPS 2025 Mechanistic Interpretability WORKSHOP paper;
half rule used for Qwen2 and Gemma-2 only; no attention rule; lowest agreement on Qwen2-7B (0.55-0.62); it claims to fix MLP0 in GPT-2,
which our gated models contradict. No published failure analysis of RelP exists; Sparse Feature Circuits App. H is the dense precedent for
the early-site miss. Arora et al.'s "Stop grad + RelP grad + IG" is IG over the activations with RelP rules at each point; no numbers are
reported and, through the same code path, it probably reduces to plain RelP as released (inferred from code, not run).

**The routing channel.** Xu et al. and Nguyen independently find that later expert switches cause most of the derivative error; Xu et al.
add that 20 path steps do no better than 5 for the jump caused by switches. Neither measures selection quality, uses counterfactual pairs,
compares with exhaustive expert patching, or covers top-2 models: that is our niche (`ig_methods.md` Q5, `moe_attribution_novelty.md` 1.1).

## 4. Question 3: why do the evaluation tests disagree, and what to report

**Taxonomy** (`circuit_evaluation.md` answers in brief, 1-2).
- Rescue (denoising swap from the twin) tests sufficiency for the pair-specific signal; it rewards the cheapest cut point in the
  information path, because everything outside the set recomputes from the pasted value (Heimersheim and Nanda 2404.15255; Miller et al.).
- Keep (faithfulness, rest mean-ablated) asks whether the set alone carries the decision; it fails unless the whole chain to the output is
  kept, early units and late writers together (Chen et al. 2505.10039, Cor. 1: faithfulness needs all AND and ADDER edges plus one per OR).
- Remove (completeness) tests necessity; a unit with a second route (backup heads, the embedding path, redundant experts) barely registers
  (IOI's backups; Chen et al.).
- Swap vs mean: a swap inserts a conflicting value, a mean only silences the unit (Li and Janson's deletion vs spoofing; mean ablation can
  take the model off-distribution, Chan et al.; Gao et al. 2511.13653 App. E: mean ablation yields more complete circuits than patching).
- When the pair set contains both directions of every pair, rescue and disruption are the same experiment (agent's derivation; our data:
  r >= 0.997). So we have three tests, and with the missing cell "rest replaced by the twin" (MIB's counterfactual faithfulness; being run
  as keep_cf) a 2 x 2 of reference (twin vs mean) x side replaced (set vs rest).
- These explain our observations: the dense layer-0 unit is dominant but redundant; IG wins the swap test because it finds the early cut
  point; RelP + interpolation wins keep because keep needs the late writers. Mixtral-8x22B's keep collapse (0.01-0.03 at K = 20) is most
  likely the large share of a 56-layer model held at the mean plus the spread-out early site; router switching under the mean is untested
  (being logged now).

**What the code does that the papers do not say** (`circuit_evaluation.md` 1). MIB's released code integrates over a LINEAR size axis
(circuits of 20-100 % of edges carry 0.8 of the weight), computes CPR and CMD on differently ranked circuits, and always evaluates with
counterfactual patching whatever its `--ablation` flag. Arora et al.'s mean is a per-position mean over the test pairs' counterfactual
prompts; their unpaired run uses a zero baseline and an absolute-logit metric for attribution only, is evaluated with zero ablation, and
still reads the counterfactual answer token.

**Combined score.** No circuit paper defines one. Recommended (to be computed next to our candidates, `relp_moe_p10_metrics.md`):
headline G = area between the capped keep and remove curves, log-K weighted, corrected against matched random sets (the circuit form of
Blücher et al.'s symmetric relevance gain with Vaidyanathan et al.'s size weighting); overall H = harmonic mean of the rescue, keep and
1 - remove areas (precedents: Canby et al.'s harmonic "reliability", Vaidyanathan et al.'s soft minimum); always show the three areas with
bootstrap CIs and random baselines, and H as undefined where keep fails at every K. Formal tests against random circuits: Shi et al.
2410.13032.

**Size axis.** Counts on a log scale as primary; the share of ACTIVE units (routed expert-positions; neurons of routed experts) as
secondary; never the share of all units, which makes an MoE look E / k times sparser (x16 Qwen3-30B, x8 OLMoE, x4 Mixtral). No precedent
for an active-unit denominator exists; MIB uses fractions of all edges, Arora et al. and Marks et al. use counts.

**Without counterfactuals** (`circuit_evaluation.md` 5). Zero / mean / resample baselines measure deletion plus spoofing (Li and Janson:
rank correlation with counterfactual ablation zero 0.59, mean 0.83, resample 0.83, optimal 0.91). Our own unpaired RelP run (Phase 10
X7a) shows what is lost: in Qwen3 the top units become Su et al.'s first-token super experts, and held-out rescue drops 0.78 -> 0.54.

## 5. Question 4: do causal findings agree with what is known about MoEs?

**What routing studies find** (`moe_specialisation.md` Q1). Early and last layers route by token identity and surface form (OpenMoE, the
Mixtral paper, ST-MoE, a part-of-speech study); middle layers by context, word sense and language-independent function (Olson et al.);
late layers carry output-vocabulary experts. Domain specialisation is weak in Mixtral and stronger in fine-grained MoEs trained from
scratch; three 2026 papers argue it is largely a domain-invariant "standing committee", hidden-state geometry or superposed features. Many
model reports (Qwen3, gpt-oss, Gemma 4, Jamba, Kimi, DeepSeek-V2) contain no routing analysis.

**Causal vs observational** (`moe_specialisation.md` Q2-Q4). Causal evidence exists for language, safety / refusal, reasoning effort,
faithfulness, factual knowledge, output format and the super experts; token identity, part of speech, syntax, word sense and position have
routing statistics only. **Routing frequency does not predict causal importance** (Engmann et al.: none of 60 metric-by-layer tests
significant; frequency is the worst pruning criterion in Mixtral, below random; gradient-based selection beats frequency for safety
experts in 24 of 25 conditions); contrastive frequency works for steering (SteerMoE) and gate value x output norm for pruning (REAP).
Single-expert knockouts cost little in every family (fits our 1-4 % margin losses); the exceptions are super experts, language-exclusive
experts, Mixtral layer-1 / 2 experts and OLMoE's last layer. Li et al.'s abstract figure "76 % drop" matches no value in their tables.

**Agreement with our experts.** Herbst et al. label Qwen3 L44-E69 geographic and L44-E116 a predictor of list nouns (ours: the facts
expert L44E069 and the retrieval generalist L44E116); Li et al.'s top experts include Mixtral L19E2, L18E1 and OLMoE L13E56, L12E40 (our
base-reproduction experts). "Experts route broadly but write task-specifically" (our Phase 4) reconciles our task map with the "Mixtral is
unspecialised" literature.

**The Mixtral layer-0 expert** (`early_experts.md`). Not reported anywhere; no paper studies subject-verb agreement inside an MoE. The
literature's dominant Mixtral expert is layer 1 expert 3, a super expert at the first token that creates the attention sink (Su et al.
2507.23279; Cui and Yao 2403.01851; Zhang et al. 2407.09590); Mixtral's massive activations sit at the start token, delimiters, "and" and
"of", never at content nouns (Sun et al.). Early token-class routing in Mixtral is supported and disputed from routing statistics only
(Lo et al. and Zhang et al.: layer-0 experts similar; Zhou et al.: "highly distinct"). The closest causal analogue is a 76-84M toy MoE
(Ternovtsii and Bilak 2604.14434). Dense analogues fit (the first MLP as extended / effective embedding, McDougall et al. 2310.04625;
number written at the subject in the first layer), but no paper gives the layer-0 MLP's share of a subject effect, so our Qwen3-4B (10.4 of
10.5 logits) and Mistral-7B numbers are new. No paper varies k and measures how concentrated a patching effect is; Mixtral-8x22B (also
top-2 of 8, effect split by a number-dependent second slot) argues against "top-2 causes it". Phase 10 checks so far: replicated outside
our engines (Pearson 0.999 per pair); sufficient but not necessary (knockout leaves 0.99-1.01 of the difference); all eight layer-0 experts
are Mistral-7B MLP0 copies neuron for neuron, E002 the most drifted, its singular-plural write aligned with Mistral MLP0's and 10x larger.

**Upcycling.** The only prior Mixtral-Mistral evidence is ~0.6 cosine to Mistral and a shared neuron order between experts (Kendall tau
0.75); Mistral AI never confirmed upcycling. Our neuron-for-neuron match (Phase 6, and layer 0 in Phase 10) appears new. Shared experts
dominate causal share in DeepSeekMoE, Qwen1.5-MoE and Gemma 4 (cf. our Qwen2-57B shared expert, 0.43-0.77 of the MoE rescue).

**Behaviours to test causally** (`moe_specialisation.md` 1.2): B1 token type / morphology at layers 0-3 (BLiMP, MultiBLiMP, Marks et al.
templates), B2 language (MUSE, FLORES+, Belebele), B3 arithmetic (synthetic, GSM8K check), B4 word sense (WiC, SWORDS, WordNet), B5
programming language (HumanEval, MBPP, MultiPL-E; licence to check). Phase 10 runs B5 and B2 without pairs, paired B2 / B3, and B1 through
the noun-breadth study of the layer-0 expert.

## 6. Corrections to earlier statements (plan, chat, seed scan)

- arXiv 2609.35890 is an appendix pilot warning of a possible bug, not an EAP-GP non-replication; no real replication of EAP-GP exists.
- The BlackboxNLP 2025 shared-task findings paper is arXiv 2511.18409 (2611.18409 is unrelated).
- arXiv 2504.05586 is by Jaiswal et al., not Chowdhury et al.
- arXiv 2610.24521's title is "Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise"; the RelP
  graphs on Gemma 4 are its Appendix N.
- RelP (2508.21258) is a workshop paper; Lu et al. (2606.03780) is EMNLP 2026 per the ACL Anthology listing.
- The "Llama 4 Herd" note (2601.11659) was withdrawn.

## 7. What the review changed in the Phase 10 plan

- X3b (p10-mech): noun-breadth study of the layer-0 expert (our SVA pairs use only 16 noun lemmas), knockout, k varied at layer 0, forced
  routing to each layer-0 expert, Mistral-7B neuron match, no-BOS run.
- X10 (p10-methods): single-pass RelP-cf (exact counterfactual product split) on the gate x up and routing products; the authors'
  gate-detached variant; the LXT router split.
- p10-x1: the missing 2 x 2 cell keep_cf / remove_cf (MIB-comparable), and route-switch logging under mean ablation (8x22B keep collapse).
- p10-metrics: score G next to H_3 / CMD, Shi et al.'s tests against random circuits, final size axis.
- X7 (p10-gran): behaviours B2 / B5 without pairs, paired B2 / B3.

## 8. Still to do on the literature

- Manual OpenReview pass: the ICLR 2026 cross-layer routing paper (Li, Zhang, Endo, Wahib), ICLR 2027 submissions on MoE interpretability,
  Arora et al.'s reviews (if public).
- Full reads of the abstract-only 2026 items that end up cited in the paper.
- Re-check right before submission for new MoE attribution preprints (the field moved monthly in autumn 2026).
