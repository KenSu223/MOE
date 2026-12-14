# How MoE models work: aligning and contrasting our findings with prior MoE work

Phase 11, literature task L4 (`docs/relp_moe_phase11_plan.md` section 6), agent p11-lit-moe, written 2026-12-13.
Purpose: the team asked that the paper "say something about how MoE works -> what this tells us about MoE models -> either align or
contrast with prior works on MoEs" and say what is good / not good about MoEs. This file extends `docs/lit/moe_specialisation.md`
(routing and specialisation, ~100 papers), `docs/lit/early_experts.md` (early experts, super experts, Mixtral layer 0),
`docs/lit/moe_attribution_novelty.md` and `docs/lit/llama_moe_candidates.md`. It does not repeat their annotated entries; where a row
below rests on a paper reviewed there, the row says "via <file>" and keeps that file's status mark. Dense-model counterparts belong to
L5 (`docs/lit/dense_mechanisms_align.md`); they are mentioned here only where a row needs them.

**Status:** complete (2026-12-13).

**Status marks.** **[read in full]** main text read; **[read in part]** the named sections read; **[abstract]** abstract / arXiv
metadata only; **[unverified]** known only from a search snippet, a secondary source or a listing. Full texts were reached through arXiv
HTML / ar5iv pages, the ACL Anthology, and one ICLR proceedings PDF converted locally. Quotes come from the pages as fetched. Where the
fetch went through a summarising tool, a quote may be lightly normalised: check it against the PDF before quoting it verbatim in the paper.
OpenReview (ICLR 2027 submissions) was not indexed by search and was not reachable for automated reading. The manual pass owed since
Phase 10 is still open.

**Search record.** About 35 web searches (standard and extended), two arXiv API listings sorted by submission date (all MoE
interpretability / attribution / causal abstracts, and all cs.CL MoE routing abstracts, from 2026-11-18 to 2026-12-13), 30 abstract
pages and 8 full-text reads. Hugging Face configs were read for the Mixtral-8x22B / dense-22B shape check in 4.7.

---

## 0. Summary

- **Six of the nine findings agree in kind with prior MoE work and add the causal measurement it lacks.** These are findings 1, 3, 4,
  5, 6 and 7. The routing literature saw token-type routing at layer 0, inferred that Mixtral was upcycled, saw routing statistics fail
  as importance measures, labelled late experts and found super experts. It also saw route flips under numerics. Our new contribution
  is the causal size of each, measured on counterfactual pairs with matched dense models.
- **Two findings are new mechanisms with only design-level precedents.** Finding 2: how the parent MLP was cut decides whether an
  early feature is one unit or a coalition. He et al.'s "virtual group" upcycling builds this AND into a partitioned MLP. MoEfication
  shows that a random neuron partition cuts co-activating neurons apart. No paper measures the causal split. Finding 8: neuron
  counts follow the neuron pool, not routing. This contrasts with the "MoE = fewer, cleaner units" reading.
- **Finding 3 (routing channel) now has two direct precedents.** Xu et al. (2611.26075, 2026-11-19) is one. The other is new since
  the last review: Ahmed and Bandarkar (2612.12529, 2026-12-08). Freezing downstream routers removes 31-44 % of the damage of an
  early misroute in OLMoE / Qwen1.5-MoE / DeepSeek-V2-Lite, 5-9 % of a late one. Our share is the same order. We add that the
  share depends on the task and the model (1-91 %) and vanishes in a partitioned top-2 MoE (LLaMA-MoE <= 2 %).
- **Finding 7 (noise) now has strong support.** Four sources: BF16 routing-flip rates under reduction-order changes are 40.4 % (OLMoE),
  59.7 % (DeepSeek-V2-Lite) and 95.8 % (Qwen3-30B-A3B-Base) (2612.02954, 2026-12-02; abstract only). Near-ties grow from 2.7 % to 23 % as experts go
  from 8 to 64 (2611.15271). Dense models shrink size-matched perturbations more than MoEs (2612.12529). Train / inference routing
  mismatch collapses MoE RL (R3, ICML 2026).
- **Finding 9 (pairwise) is pending.** The literature separates two things. Co-routing within a layer is weak (OLMoE). Co-routing
  across layers is strong (ExFlow, MoETuner, routing-history and routing-geometry papers; ~90 % of next-token expert choice is
  predictable). Expert interactions matter for pruning (HOPE, SHAPE, Shapley-MoE). Nobody relates co-routing to causal synergy. Our
  prediction for A3 is that they coincide only where experts are shards of one function.
- **Good / not good for interpretability (section 2):** the evidence is two-sided and mostly comes from different measurements.
  The "good" claims are polysemanticity probes, steering and design proposals. The "bad" claims are causal audits, numerics and
  cascades. Our data place both on the same models.

---

## 1. Align / contrast table (our findings 1-9)

Verdict key: **agree** = prior work says the same thing (often observationally) and we confirm it causally. **contrast** = prior work
says or implies the opposite, or the opposite at another site. **new** = no prior statement found. Findings are as stated by the
coordinator. Our numbers come from `results/sections/relp_moe_p10*.md`, `relp_moe_p9.md` and `relp_moe_p8.md`.

| # | our finding (short) | prior MoE work says (citation, status) | verdict |
|---|---|---|---|
| 1a | Mixtral-8x7B L0E002 receives both forms of every subject noun; one expert carries >= 90 % of the number difference for 97.7 % of 302 nouns | Early layers route by token identity / class: Mixtral paper (layer-0 assignments have no context locality), OpenMoE ("context-independent" token-ID routing), ST-MoE, Herbst et al. ("early experts bind morphology") (via moe_specialisation / early_experts; Herbst [read in full]). Surface features re-enter routing "only at the earliest and final layers" (Ye et al. 2604.17837, via moe_specialisation [read in full]). Routing contributions of tokens cluster by part of speech; function words form isolated clusters (Li, Zhang, Endo, Wahib, ICLR 2026, section 5.2 [read in part]). Routing paths add nothing over token identity for POS (Antoine et al., via). | **agree** (routing by token type); **new** (one early expert carries a whole behaviour: no report found, see early_experts) |
| 1b | All eight Mixtral layer-0 experts are neuron-for-neuron copies of Mistral-7B's first MLP (upcycling); the router sends nouns to E002 | Mixtral "likely" upcycled: OLMoE ("We hypothesize that this is due to Mixtral being upcycled from Mistral", section 5.3 [read in part]); Lo et al. (expert-to-Mistral cosine ~0.6, shared neuron order between experts, Kendall tau 0.75) and Sun et al. (shared massive-activation dimension 2070) (via). Sparse upcycling copies the dense FFN into every expert (Komatsuzaki et al. [abstract]; recipe via early_experts). Mistral AI never confirmed it. | **agree**, turned from inference into a measured fact (**new** at neuron level, layers 0 and 20) |
| 1c | E002 is sufficient, not necessary (knockout leaves 0.99-1.01 of the difference) | Single-expert and layer-0 knockouts cost little: dropping any layer-0 expert pair keeps Mixtral MMLU at 65.84-67.30 (Zhang et al. 2407.09590); layers 0-9 of OLMoE tolerate removing 7 of 8 active experts (Engmann et al.) (via). OLMoE layer-0 routing "saturat[es] significantly more slowly than other layers" (section 5.1 [read in part]). DeepSeekMoE keeps layer 0 dense because its load balance converges slower (section 5.1.2 [read in part]). | **agree**; our explanation (every upcycled copy can compute the same function after re-routing) is **new** |
| 1d | Not caused by top-2 (k = 1-4 at layer 0 keeps it) | No paper varies k and measures how concentrated a causal effect is (early_experts Q2). Design argument: few, large experts hold "hybrid" knowledge (DeepSeekMoE, section 1 [read in part]). | **new** |
| 2a | How the MLP was cut decides one unit vs coalition: upcycled full copies keep one unit (Mixtral); partitioned experts split it (LLaMA-MoE v2 top-2: 0.17 / 0.11 / 0.22 vs whole layer 0.70; parent MLP0 0.93) | A sharded dense MLP equals its parent only if "the router needs to select exactly one replica from each segment"; "virtual group initialization ensures that there is exactly one copy of every MLP shard within the router topK" (He et al. 2410.07524, section 2.3 [read in part]). This is an AND over shards by construction. A random neuron partition is far worse than a co-activation partition (T5-Large, 20 % of neurons, random selection: 65.9 / 36.3 / 29.2 vs 85.3 / 68.5 / 54.7 on SST-2 / MNLI / RACE; MoEfication Table 2, section 4.4 [read in part]): a feature's neurons are spread and a random cut splits them. LLaMA-MoE v1 found random partition best ("IndependentRandom ... achieves the best average score", section 5.5 [read in part]); in the released v2 8top2 weights each expert holds interleaved, disjoint parent neurons (split method not checked), and v2 adds only ~7-8 B SFT tokens (llama_moe_candidates). No head-to-head copy-vs-partition study at LLM scale found (search, 2026-12-13). | **agree** with the construction logic; **new** as a causal measurement |
| 2b | Fine-grained Qwen3-30B-A3B: the early site is a near-pure AND of ~8 experts (dense Qwen3-4B: one unit) | DeepSeekMoE argues knowledge is decomposed "more accurately" over flexible combinations: C(64,8) = 4,426,165,368 vs 120 for top-2 of 16 (section 3.1 [read in part]); granularity lowers loss (Krajewski et al. [abstract]); no causal test of the argument found. Against "spread over many": the top-weighted expert approximates the ensemble (MoE Lens), the top expert takes most routed influence (Gemma 4, Gini 0.92), and one expert dominates 57-62 % of SAE latents (Zhuo et al.). All three are mid / late layers (via). | **agree** with the combinatorial design argument at the early site; **contrast** with "one dominant expert" (which matches our late site) |
| 3 | Routing is a computational channel: share of RelP's early-site error carried by later routing Qwen3 SVA 91 % / CounterFact 61 % / two-hop 36 %; Mixtral 1 / 20 / 46 %; LLaMA-MoE <= 2 % | An early misroute's damage is cut by freezing downstream routers: 44 / 31 / 34 % (OLMoE / Qwen1.5-MoE / DeepSeek-V2-Lite, early layers), 27 / 21 / 17 % (middle), 9 / 8 / 5 % (late) (Ahmed and Bandarkar 2612.12529, Finding 3 [read in part]). An expert replacement switches later routing in 91.5 % / 83.5 % of conditions; fixing later routes cuts the derivative error 0.0553 -> 0.000249 (Xu et al. 2611.26075, via [read in full]). Routing decomposes into contributions of earlier components; MoE outputs contribute more than attention; "long-range cross-layer entanglements" (Li et al. ICLR 2026 [read in part]). About a third of 4-bit damage is routing-mediated (Gu 2608.11212 [abstract]). Steering and editing cause routing drift; keeping routing clean "substantially recovers steering performance" (RARE 2608.21236 [abstract]; MoEEdit, via). | **agree** (the channel exists, early > late, similar size); **new**: it is task- and model-dependent (1-91 %) and absent in a partitioned top-2 MoE |
| 4 | Routing statistics do not rank causal importance (top-20 overlap with exhaustive patching 0.01-0.34 vs RelP 0.86-0.96); routing / SAE-labelled experts (Qwen3 L30E076 "arithmetic", L30E113 "Python") have no causal effect on our arithmetic / code tasks | 0 of 60 metric-layer cells significant (Engmann et al.); "routing mass predicts neither causal importance nor selectivity" (Salomone et al.); frequency is the worst pruning criterion (Lu et al. 2024, Liu et al., Tseng et al.) (via, [read in full]). SHAPE: experts "essential for high-utility collaborations rather than merely frequent" (2606.09886 [abstract]). Financial-MoE audit: the standard routing statistic "mostly measures how much the experts' outputs differ in size"; the usual whole-network control reverses its sign (Lin et al. 2612.08821 [abstract]). Labels: Zhuo et al. name L30 E76 arithmetic, E113 Python (via [read in full]). Counter-evidence: contrastive frequency steers (SteerMoE); gate x norm prunes well (REAP) (via). | **agree** (and extend to counterfactual pairs, rankings, Qwen3 / Mixtral); **contrast** with the SAE labels' implied causal role |
| 5 | Late experts are task-specific writers ("route broadly, write specifically"): Qwen3 L44E069 facts / geography, L44E116 list nouns; a family of experts writes against the answer in retrieval tasks | Labels agree: Herbst et al. L44-E69 "geographical sub-regions", L44-E116 "nouns ... within descriptive lists" (via [read in full]); Li et al. 2505.24593 top experts Mixtral L19E2, L18E1, OLMoE L13E56 (via). Routing vs write: "routing weights only reveal which prompts an expert receives, not how it evaluates responses" (contribution contrast 2608.06400, via relp_rules); experts polysemantic, paths monosemantic (Ye et al.); superposed specialisation (RouterInterp); expert use measured by contribution tracks function (48 %) more than domain (37 %) (Blanchard 2612.00738 [abstract]). "Mixtral unspecialised" (Mixtral paper, OpenMoE, OLMoE: "close to the uniform routing baseline", section 5.3 [read in part]). | **agree** (labels, routing vs write); **contrast** resolved: "unspecialised" is a routing-level statement; **new**: experts writing against the answer (Li et al. ICLR 2026 find long-range *inhibition of routing*, not negative writes) |
| 6 | Zero-baseline (unpaired) attribution ranks first-token super experts first in 4 / 6 models (Qwen3 L1E068 / L2E092 / L3E082; held-out rescue 0.78 -> 0.54); Mixtral L1E3 takes `<s>` and builds the massive activation; a routing-specificity set names it "English-specific" | Super experts Qwen3 L1E68, L2E92, L3E82, Mixtral L1E3; pruning three of them: Qwen3 average 70.22 -> 55.00; sinks collapse (Su et al., ICLR 2026, via [read in full]). Super experts are among the strongest influences on later routing (Qwen M1E68 rank 1 at layer 1, M2E92 highest impact on all later layers; Li et al. ICLR 2026 section 7.1 [read in part]). Dense analogue: massive activations / super weights (Sun et al.; Yu et al., via). | **agree** (largest effect against zero); **new**: under counterfactual baselines they vanish, so the baseline decides what attribution finds |
| 7 | Exhaustive single-expert patching is noisier in MoEs (bf16 noise floor 3x the dense sibling; routing near-ties) | Reduction-order perturbations give BF16 routing-flip rates of 40.4 % (OLMoE), 59.7 % (DeepSeek-V2-Lite), 95.8 % (Qwen3-30B-A3B-Base); unit of the rate not stated in the abstract (Zhang 2612.02954 [abstract]). Near-ties 2.7 % with 8 experts vs 23 % with 64; flipped decisions sit where two experts were nearly tied (AUC 0.97-1.00); a dense model reaches 0.12x the seed-level variation in fp32, the MoE ~0.8x (Xin 2611.15271, 25-117 M toy models [abstract]). "dense models shrink similar-size noise more than MoE models" (retention gaps +0.05 to +0.12, Ahmed and Bandarkar [read in part]). Routing "can yield divergent expert selections across repeated forward passes" and destabilises RL (Ma et al., ICML 2026 [abstract]). MoE probes collapse under 4.2x less noise (Reblitz-Richardson et al., via). | **agree**; **new**: the consequence for exhaustive patching as a ground truth |
| 8 | Neuron counts: Mixtral needs 2.4-3.6x Mistral-7B's neurons; LLaMA-MoE about its parent's; MoE top neurons more task-specific | Expert neurons less polysemantic, gap grows with sparser routing (Herbst et al.); "The greater the number of experts, the less superposition" (Chaudhari et al. 2510.23671) (via [read in full]). Sparse circuits in an MoE: "a few thousand neurons, 0.2 to 0.8 % of the active routed units, recover 90 % of the margin" (Goodfire, Tigges et al., via moe_attribution_novelty [read in part]). Top ~1 % of OLMoE neurons capture > 45 % of positive updates (2601.08383, via [abstract]). No matched MoE-vs-dense neuron count exists. | **contrast** in raw count with "MoE = fewer, cleaner units"; **agree** on specificity; **new**: the variable is the neuron pool per layer (8x in Mixtral, 1x in LLaMA-MoE) |
| 9 | (pending) co-routing mutual information vs causal interactions between experts | Within-layer co-activation weak in OLMoE ("no strong co-activation among experts in one layer, with only few exceptions"; layers 7 and 15 have groups of 2-3; section 5.2 [read in part]). Across layers strong: ExFlow ("strong inter-layer expert affinity", acquired early [abstract]), MoETuner ("tokens routed to a specific expert in one layer are likely to be routed to a limited set of experts" [abstract]), routing history (OLMoE R^2 0.599 -> 0.665, via), shared routing geometry (R^2 0.39-0.71, via), ~90 % of next-token expert activation predictable (Dong et al. 2612.13265 [abstract]), "MoE entanglement" (Li et al. ICLR 2026 [read in part]); cross-layer collaboration groups (Tang et al., EACL 2026 [abstract]; arXiv version via [read in full]). Interactions matter for pruning: a second-order objective beats first-order REAP, "interaction terms are ignored" in REAP (HOPE 2609.18916 [abstract]); Shapley pruning (Shapley-MoE NeurIPS 2025; SHAPE) [abstract]. Our earlier data: late-site pairwise interactions ~0 (Phase 2), early-site AND (X8). | **new** question; prediction below |

### 1.1 Paragraph drafts (usable in the paper; numbers to be re-checked against the final tables)

**Finding 1 (one early expert carries a behaviour, because the expert is a copy of the parent's first MLP).** Routing studies agree that
the first MoE layers sort tokens by identity and word class: the Mixtral report finds no context locality at layer 0, OpenMoE calls
its routing "context-independent", and later analyses see token-class or part-of-speech structure in early routers (Herbst et al.;
Ye et al.; Li et al. 2026). None of these studies measures what the receiving expert does. We find that in Mixtral-8x7B a single
layer-0 expert, E002, receives both number forms of nearly every subject noun and alone carries the singular / plural difference
(>= 90 % for 97.7 % of 302 nouns). The literature's suspicion that Mixtral was upcycled from Mistral-7B (OLMoE; Lo et al.; Sun et al.)
explains why. All eight layer-0 experts are neuron-for-neuron copies of Mistral-7B's first MLP, and sparse upcycling copies the full
dense MLP into each expert (Komatsuzaki et al.). So each copy is a complete "extended embedding", and the router decides which copy
writes it for nouns. The same fact explains why E002 is sufficient but not necessary. After a knockout another copy can compute the
function, which matches the small knockout effects reported for early Mixtral and OLMoE experts (Zhang et al. 2407.09590; Engmann et
al.). Varying k at layer 0 (1-4) leaves the effect in place, so top-2 routing is not the cause.

**Finding 2 (how the MLP was cut decides whether an early feature is one unit or a coalition).** Prior work builds this into the
construction of MoEs without measuring it. When NVIDIA upcycles a dense MLP into fine-grained experts by sharding it, the MoE
reproduces the parent only if "the router needs to select exactly one replica from each segment" (He et al. 2024). The parent's
function then exists only as an AND over shards. MoEfication shows that neurons that fire together are spread across an FFN: grouping
them by co-activation beats a random split by 19-32 points when experts are then picked at random, although a learned selector closes
most of that gap (Zhang et al. 2022, Table 2). LLaMA-MoE found a random partition best after long continual pretraining (Zhu et al.
2024); its v2 checkpoints, partitioned into interleaved neuron sets, receive only a short SFT (Qu et al. 2024). DeepSeekMoE motivates fine-grained
experts by "combinatorial flexibility" (Dai et al. 2024). We measure the consequences at the early site of agreement. The dense parent
of LLaMA-MoE v2 writes the number feature with one unit (its layer-0 MLP, 0.93 of the difference), and the partitioned top-2 child
needs a coalition: no member exceeds 0.22, the layer together 0.70. Qwen3-30B-A3B, fine-grained (its report does not say whether it was initialised from a dense
model), behaves as an almost pure AND of about eight experts, while its dense sibling Qwen3-4B uses one MLP. Mixtral keeps one unit because its experts are
full copies. Observations that one expert dominates a token's routed output (MoE Lens; Shabalin and Piotrowski; Zhuo et al.) hold for
our late sites. They do not hold at the early site, which suggests early features resist being cut into experts. DeepSeekMoE's and
OLMoE's layer-0 difficulties (dense first layer; slowest router saturation) point the same way. A matched-parent test (X3) will
decide whether cutting creates the coalition or inherits it.

**Finding 3 (routing as a computational channel).** Two recent studies show that perturbing one MoE layer changes what later routers
select, and that this change carries part of the effect. In Qwen3.6 and Gemma 4, Xu et al. (2026) find that replacing one expert
switches later expert choices in most conditions. Ahmed and Bandarkar (2026) misroute a token in OLMoE, Qwen1.5-MoE and DeepSeek-V2-Lite.
Freezing the downstream routers removes 31-44 % of the damage when the misroute is early and 5-9 % when it is late. Li et al. (2026)
decompose router inputs and find that earlier MoE outputs shape later routing more than attention does, sometimes over long ranges. We
locate and size this channel at the sites where frozen-router attribution fails. The share of RelP's early-site error that later
routing carries is 91 % / 61 % / 36 % in Qwen3 (agreement / CounterFact / two-hop), 1 % / 20 % / 46 % in Mixtral and at most 2 % in
LLaMA-MoE. Our numbers match the size reported for early perturbations, but the channel is not a fixed property of MoEs. It depends on
the task, the model and how the experts were made. That routing *contains* task information is well documented: routing weights work
as sentence embeddings (Li and Zhou 2025), and router logits encode the correctness of reasoning steps (Du et al. 2026). Containing
information is not the same as carrying the effect, though. Du et al. find that swapping router logits between correct and erroneous
steps does not transfer correctness. Analysis A4 tests whether label information in downstream routing predicts the channel's size.

**Finding 4 (routing statistics are not attributions).** Engmann et al. (2026) found that no population routing statistic predicts the
loss effect of ablating an expert in three high-redundancy MoEs, and left Mixtral-type models open. Pruning studies agree that
selection frequency is the worst criterion (Lu et al. 2024; Liu et al. 2026; Tseng et al. 2026), and a recent audit shows that a
routing-based specialisation statistic can track output norms rather than function (Lin et al. 2026). We extend this to counterfactual
pairs, to Qwen3-30B-A3B and Mixtral, and to rankings. The top-20 experts by routing frequency or routing contrast overlap the top 20
by exhaustive patching by 0.01-0.34, while RelP's lists overlap by 0.86-0.96. Experts that SAE-based studies label "arithmetic" and
"Python" (Zhuo et al. 2026) have no measurable effect on our arithmetic and code pairs, although the Python expert is in the routing
top 20. Routing statistics remain useful where the selection is contrastive and the target is steering (SteerMoE), or where gate value
is multiplied by output norm (REAP). In our data they serve as a cheap pre-filter, never as a ranking.

**Finding 5 (late experts route broadly but write specifically).** Our patching-validated task map agrees with independent
observational labels on the same experts. Herbst et al. (2026) describe Qwen3 L44-E69 as predicting geographic sub-regions and L44-E116
as predicting list nouns, and these are our facts expert and our retrieval generalist. Li et al. (2025) rank Mixtral L19E2 / L18E1 and
OLMoE L13E56 top for relations, and these are our CounterFact experts. Routing-level studies call Mixtral unspecialised (Jiang et al.;
Xue et al.; Muennighoff et al.). The two views measure different things. Experts route by local token slot (copulas, "a name follows")
but write task-specific content, as several 2026 analyses observe from the other side (polysemantic experts but monosemantic paths, Ye
et al.; contribution vs gating, Zhuo et al.; routing weights reveal only which inputs an expert receives, 2608.06400). New in our data
is a family of late experts that write *against* the answer in retrieval tasks. SAE decompositions cannot see such experts by
construction. Li et al. (2026) report long-range inhibition of later *routing*, which is a different object.

**Finding 6 (the baseline decides what attribution finds).** Without counterfactual pairs, a zero baseline ranks the first-token
"super experts" first in four of six models (in Qwen3 exactly Su et al.'s L1E068, L2E092 and L3E082), and its held-out rescue falls
(Qwen3 0.78 -> 0.54). Su et al. (2026) identify these experts as the source of massive activations and the attention sink, whose
pruning collapses the model. Li et al. (2026) find the Qwen3 ones among the strongest drivers of later routing. In Mixtral the
corresponding unit, L1E003, takes `<s>` and builds the massive activation, and a routing-specificity statistic labels it
"English-specific". Our observation agrees that these units have the largest effect *relative to zero*. It adds that under a
counterfactual baseline they drop out, because both sentences share the sink, and that a dataset-mean baseline drops most of them too.
An unpaired attribution of an MoE therefore mostly recovers the sink circuitry, a point no MoE attribution study states.

**Finding 7 (exhaustive patching is noisier in MoEs).** Discrete top-k selection turns small numerical differences into different
computations. In BF16, changing only the order of reductions gives routing-flip rates of 40-96 % across OLMoE, DeepSeek-V2-Lite and
Qwen3-30B-A3B-Base, highest in Qwen3 (Zhang 2026; abstract only, the unit of the rate to be checked in the paper). Near-ties become more frequent with more, smaller experts (2.7 % with 8 vs 23 % with 64; Xin 2026),
and MoEs retain size-matched perturbations more than dense models do (Ahmed and Bandarkar 2026). The same effect forced routing replay
in MoE reinforcement learning (Ma et al. 2026). We measure the consequence for a common reference: repeat runs of exhaustive
single-expert patches in Qwen3-30B-A3B have a bf16 noise floor of 0.20 logits, three times its dense sibling's, and fp32 OLMoE lowers
it by about 30,000x. Per-unit agreement between methods is therefore bounded by the reference's reliability, most for weak early units.

**Finding 8 (circuit size follows the neuron pool).** The claim that MoE units are cleaner rests on probing (Herbst et al.), toy models
(Chaudhari et al.) and sparse MoE circuits (Goodfire). We find a different picture in raw counts. Mixtral needs 2.4-3.6x as many
neurons as Mistral-7B for 80 % of the agreement difference, while LLaMA-MoE needs about as many as its parent. Mixtral has eight full
MLPs per layer (8x the parent's neurons) and LLaMA-MoE partitions one (1x). The count therefore follows the pool of neurons available,
not routing as such. The specificity result does hold: MoE top neurons are shared less across tasks. Both observations fit the toy
result that more experts reduce superposition: with a larger pool, a feature is spread over more neurons, each less polysemantic
(hypothesis). Circuit size in an MoE must be reported relative to the active or total pool, a point the "few neurons" claims leave open.

**Finding 9 (pending; prediction).** MoE routing is strongly predictable across layers (ExFlow; MoETuner; Labzin et al.; Dong et al.:
~90 % of next-token expert choice) but co-activation within a layer is weak (OLMoE). Pruning work shows that experts' contributions
interact (HOPE; SHAPE; Shapley-MoE). No study relates co-routing to causal synergy. Our prediction is that co-routing statistics
reflect routing geometry and token identity, while causal synergy reflects shared function, and that the two coincide only where
experts are shards of one function: partitioned or fine-grained experts at the early site (He et al.'s construction). They should
not coincide for upcycled copies (Mixtral layer 0) or late writers, where Phase 2 found pairwise interactions near 0.

---

## 2. MoE: what is good / not good for interpretability

Two-sided evidence table. "Measure" says what kind of evidence the claim rests on. Our evidence is in the right column and links to the
W4 draft in `docs/relp_moe_phase11_plan.md` section 9.

### 2.1 Good

| claim | prior work (status) | measure | our evidence |
|---|---|---|---|
| Experts are natural, discrete units; expert neurons are less polysemantic | Herbst et al. ICML 2026 ("Experts as sub-circuits"; gap grows with sparser routing) [read in full, via]; Chaudhari et al. 2510.23671 (toy: more experts, less superposition) [read in full, via]; Bandarkar et al. ("convenient modular units") [via search snippet: unverified wording] | probing, toy models | exact all-subset (Shapley) references are tractable at real sites (6-9 players per pair, X8); one expert can carry a behaviour (Mixtral L0E002) |
| MoEs can be built to be interpretable | Monet (262,144 experts per layer; "knowledge manipulation over domains, languages, and toxicity mitigation without degrading general performance"; ICLR 2025) [abstract]; MoE-X ("an equivalent sparse, large MLP"; sparsity-aware routing) [abstract] | new architectures, not analyses of deployed MoEs | none (we study deployed MoEs) |
| Behaviours localise in few experts and can be steered through routing | SteerMoE (risk-difference selection, router-logit steering), knowledge localisation (Bandarkar et al.), Lu et al. expert-aware tracing (via, [read in full]); format paths steer generated text (Athmaram et al., via) | interventions | late task-specific writers; task map (Phase 9) |
| A dense parent often exists, giving a controlled comparison | sparse upcycling [abstract]; LLaMA-MoE / v2 (partitioned from LLaMA) [read in part / abstract]; Qwen1.5-MoE / Qwen2-57B (via) | construction reports | Mistral-7B / Mixtral neuron-for-neuron; Llama-3-8B-Instruct / LLaMA-MoE v2; matched dense controls in every claim |
| Routing is a cheap, readable signal | routing weights as embeddings (MoEE, ICLR 2025) [abstract]; router logits encode step correctness (RouteVerify, via); router-visible subspace predicts the top-1 expert (Ye et al., via) | correlation | routing top-20 as a pre-filter (never as a ranking) |
| Top units are more task-specific | Herbst et al.; RAMP domain neuron sets (via) | probing, neuron-set ablation | cross-task Jaccard of top-1,000 neurons 0.010-0.017 (MoE) vs 0.027-0.041 (dense) |

### 2.2 Not good

| claim | prior work (status) | measure | our evidence |
|---|---|---|---|
| Routing statistics are not explanations | Engmann et al.; Salomone et al.; RouterInterp (expert-label F1 vs a trivial classifier 0.67); pruning by frequency worst (via, [read in full]); Lin et al. 2612.08821 (statistic tracks output size; five ways probes report absent specialisation) [abstract] | causal audits | top-20 overlap 0.01-0.34; SAE-labelled experts null on our arithmetic / code pairs |
| Specialisation claims are contested | Mixtral "no obvious patterns ... based on the topic" (via); domain-invariant "standing committee" (Wang et al., ACL 2026, via); routing as hidden-state geometry (Wang et al. 2604.09780, via); polysemantic experts (Ye et al., via) | routing statistics | routing-level vs write-level specialisation separate (finding 5) |
| Interventions change downstream routing (cascades), so frozen-router methods miss effects and ablation results depend on whether routing is recomputed | Xu et al. 2611.26075 (via [read in full]); Ahmed and Bandarkar 2612.12529 [read in part]; Li et al. ICLR 2026 [read in part]; RARE [abstract]; MoEEdit (via); Nguyen 2605.23080 (IG completeness breaks with recomputed top-k, via) | interventions | routing share of RelP's early-site error 1-91 % by task and model |
| Numerically fragile: route flips at near-ties; MoEs retain perturbations | Zhang 2612.02954 (BF16 flip rates 40-96 %) [abstract]; Xin 2611.15271 [abstract]; Ma et al. R3, ICML 2026 [abstract]; Gu 2608.11212 [abstract]; Reblitz-Richardson et al. (via); Ahmed and Bandarkar [read in part] | interventions, reproducibility | bf16 noise floor 3x the dense sibling; Qwen2-57B unusable in bf16 (routing agreement with fp32 0.08) |
| Redundancy and re-routing hide necessity | knockouts of single experts cost little (Engmann et al.; Chen et al. "two-thirds"; Zhang et al. 2407.09590, via); "no sign that MoE models repair routing errors" (Ahmed and Bandarkar): damage persists but is diluted, not repaired | ablation | sufficient vs necessary gap (L0E002; Phase 4 knockouts 0.004-0.036) |
| Features can be cut into coalitions of experts | by construction in sharded upcycling (He et al. [read in part]); combinatorial argument (DeepSeekMoE [read in part]); interaction-aware pruning (HOPE, SHAPE, Shapley-MoE) [abstract] | construction, pruning | Qwen3 early site = AND of ~8 experts; LLaMA-MoE split; single-unit methods miss them |
| Super experts and sinks dominate unpaired attribution | Su et al. (via [read in full]); Li et al. ICLR 2026 [read in part] | ablation, decomposition | zero-baseline lists rank the super experts first in 4 / 6 models; a routing-specificity set calls Mixtral's L1E003 "English-specific" (finding 6) |
| Sizes and unit choices mislead if read as in dense models | "few neurons" (Goodfire) vs pool-relative counts; expert counts vs active slots (via moe_specialisation Q4: Mixtral vs fine-grained robustness is a unit mismatch) | | Mixtral 2.4-3.6x Mistral neurons, LLaMA-MoE 1x (finding 8) |

### 2.3 Common drawbacks: what is MoE-specific (one-line reading)

Drawbacks present in dense models too, so not MoE-specific: the early-site miss of single-point attribution (Marks et al. App. H; our
Qwen3-4B / Mistral-7B / Llama-3.1-8B), self-repair, and sink-dominated zero-baseline attributions (massive activations exist in dense
models: Sun et al.). MoE-specific: the routing channel (zero by construction in dense models); route-flip noise at near-ties (dense
models have no discrete selection: Xin; Ahmed and Bandarkar); routing statistics as a tempting but invalid shortcut; and unit-cutting
(whether a feature is one unit or a coalition depends on how the MLP was cut into experts).

---

## 3. Refresh: new papers since 2026-11-20

Method: two arXiv API listings sorted by submission date (MoE + interpretability / mechanistic / attribution / causal; MoE + expert +
routing in cs.CL), extended web searches, Goodfire / Transluce / EleutherAI / Anthropic searches (no new MoE posts found after Goodfire's
2026-11-10 report, already in `moe_attribution_novelty.md`), OpenReview (ICLR 2027 not indexed, not reachable). Items dated before
2026-11-20 are included when the earlier files did not cover them.

| date | paper | relevance | status |
|---|---|---|---|
| 2026-12-08 | Ahmed, Bandarkar. "Do Mixture-of-Experts Transformers Repair Routing Errors?" arXiv 2612.12529 | **finding 3 and 7**: no repair; cascade share early 31-44 %, late 5-9 %; dense controls shrink noise more; shared experts absorb 45-61 % of early damage | [read in part] |
| 2026-12-08 | Dong et al. "How Predictable Is Expert Routing in MoE Models?" arXiv 2612.13265 | finding 9: ~90 % of next-token expert activation predictable, ~18 % after 64 steps; 16 MoEs | [abstract] |
| 2026-12-08 | Ebing, Glavaš. "Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs" arXiv 2612.13386 (EMNLP 2026) | patch semantics: renormalising surviving routing weights "inflates the MoE contribution to the residual stream"; relevant to our renormalised vs swap semantics (Phase 8 2.1b) | [abstract] |
| 2026-12-05 | Lin, Yeh, Kao. "Scale, Timing, and Structure Outside the Experts: Auditing Expert Specialisation in a Financial Mixture-of-Experts" arXiv 2612.08821 | finding 4 / good-bad: routing statistic tracks output size; whole-network re-initialisation control reverses it; five failure modes of specialisation probes (not a language model) | [abstract] |
| 2026-12-05 | Athmaram, Rao, Ma. arXiv 2611.22120 v2 (revision; covered as [athmaram2026routing]) | finding 4/5: format paths steer text; concept paths shift probabilities, not text | [abstract] |
| 2026-12-02 | Zhang. "Beyond Routing Flips: Asymmetric Silencing, Entropy Divergence, and Bitwise-Exact Diagnosis of MoE Reinforcement Learning" arXiv 2612.02954 | **finding 7**: BF16 routing flips 40.4 % / 59.7 % / 95.8 % (OLMoE / DeepSeek-V2-Lite / Qwen3-30B-A3B-Base) under reduction-order perturbations, removed by Ozaki reduction; replaying only the current position's routing restores no silenced token, causal-prefix replay 93.48 % (routing state of the prefix matters) | [abstract] |
| 2026-12-02 | Kariyama, Koyama. "Specialization Before Routing" arXiv 2612.03136 | routed experts are often not the best predictor for their inputs (router-free training) | [unverified] (search summary) |
| 2026-12-01 | Blanchard. "Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in MoE LMs" arXiv 2612.00738 | finding 5: Qwen3-30B-A3B expert use measured by contribution: function 48 % of variance, domain 37 %; no causal test | [abstract] |
| 2026-12-01 | Raman et al. "Laying Off Experts: Domain-Conditioned Pruning of MoE Models" arXiv 2612.01722 | knockout robustness (OLMoE) | [unverified] (API listing summary) |
| 2026-11-26 | Raman et al. "MoEXViz" arXiv 2611.35407 | routing visualisation tool | [unverified] (listing) |
| 2026-11-19 | Xu et al. arXiv 2611.26075 (already covered as [xu2026understanding]) | finding 3 | via |
| 2026-11-11 | Xin. "MoE Pretraining: Parallelism Layout Changes the Model, Not Quality" arXiv 2611.15271 | **finding 7**: near-ties 2.7 % (8 experts) vs 23 % (64); flips at near-ties (AUC 0.97-1.00); dense more stable (0.12x vs ~0.8x seed variation in fp32); toy scale | [abstract] |

Not new but not covered before, read for this file: Li, Zhang, Endo, Wahib (ICLR 2026) cross-layer routing contributions [read in
part]; He et al. (2410.07524) virtual-group upcycling [read in part]; MoEfication split comparison [read in part]; OLMoE sections 5.1-5.3
[read in part]; DeepSeekMoE sections 3.1, 3.2, 4.5, 5.1.2 [read in part]; LLaMA-MoE sections 4.1, 5.5, 5.9 [read in part]; R3 (Ma et
al., ICML 2026), HOPE (2609.18916; the earlier files cite it only for frequency), SHAPE (2606.09886), Shapley-MoE (NeurIPS 2025),
MC-SMoE (ICLR 2024), MoETuner (2502.06643), EMoE (NAACL 2024), RARE (COLM 2026 workshop), Monet, MoE-X, Drop-Upcycling, LLaMA-MoE v2
[abstract each].

---

## 4. Annotated entries by topic

Only entries that are new to the Phase 10-11 literature files, or that were re-read here for a new statement, are annotated. Others are
named with their key from `docs/lit/references.bib` and the file that annotates them.

### 4.1 Routing carries information

- **Li, Z. and Zhou, T. (2025). "Your Mixture-of-Experts LLM Is Secretly an Embedding Model For Free." ICLR 2025 (oral; iclr.cc
  listing); arXiv 2410.10814.** [abstract] "Our study shows that the expert routers in MoE LLMs can serve as an off-the-shelf embedding
  model". Routing weights complement the hidden state, are more robust to prompt choice and capture high-level semantics; MoEE combines
  both (MTEB, 20 datasets). Key [li2024embedding]. -> Routing contains semantic information (finding 3, A4), but this shows
  correlation, not that routing carries effects.
- **Ye et al. 2604.17837** [ye2026paths], **Bistras 2610.27421** ("The Router Already Knows") [bistras2026router], **Labzin et al.
  2609.02404** [labzin2026geometry], **Du et al. 2611.25780** (RouteVerify) [du2026routeverify]: see moe_specialisation. RouteVerify's
  null swap (router logits encode correctness, but swapping them does not transfer it) is the cleanest precedent for "information in
  routing is not a channel".

### 4.2 Routing changes caused by upstream perturbations (cascades, the routing channel)

- **Ahmed, A. H. and Bandarkar, L. (2026). "Do Mixture-of-Experts Transformers Repair Routing Errors?" arXiv 2612.12529 (2026-12-08).**
  [read in part: abstract, sections 1, 3, 4.1-4.2, 5, 6, Appendix D quotes] OLMoE-1B-7B (64 experts top-8), Qwen1.5-MoE-A2.7B (60 + 4
  shared, top-4), DeepSeek-V2-Lite (64 + 2 shared, top-6); dense controls OLMo-1B and Qwen1.5-1.8B; bf16, WikiText-2, base models; ~810K
  core interventions (11M with quantisation). Misroutes swap the top two gate weights or replace the top expert by an unchosen one;
  matched nulls are random directions scaled to the misroute's deviation. Abstract: "misroutes end with slightly _more_ damage than the
  noise"; "We find no evidence of repair, and dense models shrink similar-size noise more than MoE models"; "Routing adds damage: where
  later routers change their choices after an early misroute, freezing them removes 31–44% of it"; "Late misroutes leave the most
  damage"; shared experts cut output damage "by 26–61%". Finding 3: freezing downstream routers removes 44 / 31 / 34 % (early), 27 / 21 /
  17 % (middle), 9 / 8 / 5 % (late) of the damage (OLMoE / Qwen / DeepSeek). Random noise of the same size changes at least one
  downstream router in 47-97 % of cases, "so flip rates mostly reflect perturbation size". Dense retention gaps (Appendix D): OLMoE vs
  OLMo-1B +0.12 / +0.07 / +0.11 (early / mid / late), Qwen pair +0.045 / +0.072 / +0.062. A single misroute damages its own token 88-288x
  more than any later token. Limitations: "The contrast between dense and MoE models rests on two pairs"; the MoEs have 6-8x more total
  parameters; all three are fine-grained ("is open" for coarse models). Recommendations: compare router changes with same-size noise
  "rather than counting them"; per-token metrics.
  -> **Closest precedent for finding 3** (independent, same method family: freeze downstream routing and measure the effect removed).
  It complements ours. Theirs: misroutes, loss / lens KL on WikiText, fine-grained models only. Ours: counterfactual pairs, attribution
  error, top-2 and top-8 models, task dependence (1-91 %). Also supports finding 7 (MoEs retain perturbations more) and the "no
  repair" reading of our knockouts (re-routing dilutes rather than repairs).
- **Li, W., Zhang, L., Endo, T., Wahib, M. (2026). "Understanding Cross-Layer Contributions to Mixture-of-Experts Routing in LLMs."
  ICLR 2026; code github.com/wengangli/routing-contribution.** [read in part: abstract, section 1, 5.2, 7, 8, via the proceedings PDF]
  Recursive decomposition of router inputs into tokens, attention layers / heads, MoE layers and single experts; OLMoE (main), DeepSeek-
  V2-Lite, Qwen3-30B-A3B, Mixtral-8x7B (appendices). Findings: "MoE layer outputs usually contribute more than attention layer outputs to
  the routing decisions of subsequent layers"; "Routing is shaped not just by local computations, but also by long-range cross-layer
  entanglements"; promotion acts locally, "inhibition effects are more global"; token-level scores cluster by part of speech, function
  words "into isolated lumps", content words "entangled"; a few experts dominate routing influence (OLMoE M1E9, M4E14; Qwen M1E68 strong
  but local, M2E92 "consistently maintains the highest impact across all subsequent layers"), some of them Su et al.'s super experts but
  "not all previously identified 'Super Experts' exhibit strong influence"; zeroing M1E9's contribution changes top-K ranks in layers
  5 / 10 / 15 (the only causal check). Index base of "M<l>" not verified against Su et al. Reviewer criticism noted in
  `paper_reviewer_expectations.md`: no comparison with gradient-based or causal methods. -> finding 3 (the channel's anatomy, decomposed
  without causal sizing), finding 6 (super experts drive later routing), finding 1 (POS structure in early routing contributions).
- **Zhang, Z., Ouyang, Z., Shi, L., Wang, K. (2026). "RARE: Decoupling Representation Steering from Expert Routing in MoE Language
  Models." arXiv 2608.21236; Actionable Interpretability Workshop, COLM 2026.** [abstract] Steering hidden states in six MoEs creates a
  routing mismatch; preserving clean routing "substantially recovers steering performance"; RARE projects perturbations onto the null
  space of the router matrix and "corrects routing drift propagated to selected downstream layers" (CounterFact efficacy 16.8 -> 96.3 %).
  -> The routing channel can *oppose* an intervention, the analogue of X6 (keep / remove with routing held).
- **Xu et al. 2611.26075** [xu2026understanding], **Gu 2608.11212** [gu2026routeflip], **Nguyen 2605.23080** [nguyen2026attribution],
  **MoEEdit 2602.10965** [gu2026moeedit], **Yoon et al. 2605.07260** [yoon2026misrouted]: see moe_specialisation / relp_rules / ig_methods.

### 4.3 Expert co-activation, collaboration, combinatorial flexibility, merging and pruning by interactions

- **Muennighoff et al. (2025), OLMoE, arXiv 2409.02060, ICLR 2025** [muennighoff2025olmoe] — re-read sections 5.1-5.3 [read in part].
  Router saturation: "up to ∼60% of routing to the top-8 activated experts has already saturated" after 1 % of pretraining, ~80 % at 40 %;
  "Layer 0 is an outlier saturating significantly more slowly than other layers". Co-activation (5.2): "there is no strong co-activation
  among experts in one layer, with only few exceptions", read as "little redundancy across different experts"; layers 7 and 15 "show
  similar co-activation patterns with several groups of 3 or 2 experts"; "If multiple expert pairs have high co-activation, it may
  suggest that these experts could be merged." Mixtral (5.3): "Experts are activated close to the uniform routing baseline for all
  layers and domains"; "We hypothesize that this is due to Mixtral being upcycled from Mistral".
- **Dai et al. (2024), DeepSeekMoE, ACL 2024, arXiv 2401.06066** [dai2024deepseekmoe] — re-read sections 1, 3.1, 3.2, 4.5, 5.1.2 [read
  in part]. Combinatorial flexibility (3.1): with N = 16, top-2 routing gives 120 combinations, 64 fine-grained experts with 8 active
  give 4,426,165,368. Knowledge hybridity and redundancy (section 1); shared experts get every token "Regardless of the router module"
  (3.2); more sensitive to disabling top routed experts than GShard x1.5; removing the shared expert raises Pile loss 1.808 -> 2.414
  (4.5); first layer kept dense because its load balance converges slowly (5.1.2). The combinatorial argument is a design argument: no
  experiment isolates it (search, 2026-12-13). Granularity scaling shows diminishing returns and in later work an optimum (Krajewski et
  al. [krajewski2024scaling]: "mirror the feed-forward layer is not optimal at almost any computational budget" [abstract]; follow-ups
  2509.23678, 2507.17702 [unverified]).
- **Tang, Y. et al. (2026). "Specialization through Collaboration: Understanding Expert Interaction in Mixture-of-Expert Large
  Language Models." EACL 2026 (Long), pp. 2326-2339.** [abstract; ACL Anthology page] Dictionary learning over co-activation; experts
  form hierarchical, semantically coherent groups (mathematical reasoning, syntactic processing); "specialization emerges from joint
  activation of experts across all layers"; up to 50 % expert reduction. Very likely the published version of arXiv 2504.12359
  [tang2025collaboration] (read in full in moe_specialisation: Phi-MoE, DeepSeek-MoE-16B; pruning at 25 % average 0.612 vs random
  0.500, no unpruned baseline); the author lists differ slightly (link [unverified]).
- **Yao et al. (2024), ExFlow, arXiv 2401.08383** [yao2024exflow] [abstract]: "pre-trained GPT MoE models implicitly exhibit a strong
  inter-layer expert affinity", acquired "at the very early training stage"; 8-64 experts. **Go and Mahajan (2025), MoETuner, arXiv
  2502.06643** [abstract]: "there is a token routing dependency across layers": "tokens routed to a specific expert in one layer are
  likely to be routed to a limited set of experts" in the next (models not named in the abstract; Mixtral per search snippet
  [unverified]). **Dong et al. 2612.13265** (section 3). -> co-routing across layers is strong and systems papers exploit it; none asks
  whether co-routed experts interact causally (finding 9).
- **Tseng, Kaul, Zancato, Xia, Soatto (2026). "Higher-order pruning of experts in MoE language models." arXiv 2609.18916 (v3
  2026-09-29)** [tseng2026hope] [abstract]: "expert usage in MoEs is inherently cooperative"; existing methods "make pruning decisions for
  each expert independently"; REAP is HOPE with "interaction terms ... ignored"; at 50 % pruning HOPE's average rank 1.58 of 5 vs REAP
  2.42; models up to 122B. -> second-order (pairwise) expert interactions matter for function at the pruning scale.
- **Zhang, Y. (2026). "SHAPE: Coalition-Aware Expert Pruning for Sparse MoE LLMs." arXiv 2606.09886** [abstract]: routing traces as a
  cooperative game; Shapley-style values over observed top-k groups; "identification of experts that are essential for high-utility
  collaborations rather than merely frequent"; Qwen3-30B-A3B, GPT-OSS-20B, DeepSeek-V2-Lite. **Huang et al. (2025). "Discovering
  Important Experts for Mixture-of-Experts Models Pruning Through a Theoretical Perspective" (Shapley-MoE). NeurIPS 2025** [abstract]:
  Monte Carlo Shapley with early truncation and router-guided sampling; Qwen2-57B-A14B "reduces the number of experts by 25% with only a
  0.92 increase in perplexity". -> precedents for Shapley over experts (as a pruning score, on loss, with routing recomputed). Our X8
  Shapley reference is per pair at one site, against exhaustive subsets.
- **Li, P. et al. (2024). "Merge, Then Compress: Demystify Efficient SMoE with Hints from Its Routing Policy" (MC-SMoE). ICLR 2024; arXiv
  2310.01334** [abstract]: routing statistics guide merging ("utilizing each expert's activation frequency as their weight for
  merging"), after neuron-permutation alignment across experts; up to 80 % memory reduction. Merging by routing statistics works for
  compression, so routing statistics carry information about *redundancy*. Whether that tracks causal synergy is untested (A3).
  Merging vs pruning for generation: REAP / Rasymas et al. (via moe_specialisation 1.5).

### 4.4 MoEfication and emergent modularity in dense FFNs

- **Zhang, Z. et al. (2022). "MoEfication: Transformer Feed-forward Layers are Mixtures of Experts." Findings of ACL 2022; arXiv
  2110.01786** [zhang2022moefication] [read in part: sections 1, 3.2, 4.4, Table 2, Appendices A and C via ar5iv]. "most inputs only
  activate a tiny ratio of neurons of FFNs"; MoEfied models "conditionally use 10% to 30% of FFN parameters" and keep > 95 % of
  performance. Three splits (3.2): random; parameter clustering ("neurons with similar vectors will be activated simultaneously"); a
  co-activation graph partition, in which "the neurons splitted into the same group are often activated simultaneously". "Co-activation
  Graph Split is the best method according to the overall performance" (4.4). Table 2 (T5-Large, 20 % of neurons; row assignment read
  from extracted text, check the PDF): with random expert selection, random split 65.9 / 36.3 / 29.2, clustering 70.6 / 36.4 / 41.8,
  co-activation 85.3 / 68.5 / 54.7 (SST-2 / MNLI / RACE); with a learned (MLP) selector the splits converge (95.4 / 87.5 / 79.0 vs 95.9 /
  87.5 / 78.7). -> A random neuron partition cuts groups of co-firing neurons apart, and a learned router compensates only by selecting
  several pieces together. This is the coalition we see in LLaMA-MoE (finding 2).
- **Zhang, Z. et al. (2023). "Emergent Modularity in Pre-trained Transformers." Findings of ACL 2023; arXiv 2305.18390**
  [zhang2023modularity] [abstract here; read in full in moe_specialisation]: neurons are functionally specialised; "perturbing the
  activations of functional experts significantly affects the corresponding function"; "the modular structure is stabilized at the
  early stage, which is faster than neuron stabilization". -> If dense modules exist, a partition along them would keep features whole.
  X3 (matched-parent Shapley with the experts' own neuron groups) tells inherited coalitions from cut-induced ones.
- **Qiu, Z., Huang, Z., Fu, J. (2024). "Unlocking Emergent Modularity in Large Language Models" (EMoE). NAACL 2024; arXiv 2310.10908**
  [abstract]: modular structures "spontaneously exhibit during the early pre-training phase"; standard LMs "could be fine-tuned as their
  Mixture-of-Expert (MoEs) counterparts without introducing any extra parameters"; better in- and out-of-domain generalisation
  (Llama2-7B, Llama-30B).

### 4.5 Upcycling and partitioning

- **Komatsuzaki et al. (2023). "Sparse Upcycling." arXiv 2212.05055 (ICLR 2023 per common citation; the arXiv page lists no venue)**
  [komatsuzaki2022upcycling] [abstract]: "initializing a sparsely activated Mixture-of-Experts model from a dense checkpoint"; ~50 % of
  the dense pretraining cost. Every expert starts as a copy of the dense MLP (recipe via early_experts / moe_specialisation).
- **He, E. et al. (2024). "Upcycling Large Language Models into Mixture of Experts." arXiv 2410.07524 (NVIDIA)** [he2024upcycling]
  [read in part: 2.1.2, 2.3, 3.4, 3.5, 3.6, 6]. Fine-grained upcycling shards the dense MLP. Naive shard-and-copy gave high loss that
  never converged, because "the router needs to select exactly one replica from each segment in order to function the same as a dense
  MLP layer". The fix: "Virtual group initialization ensures that there is exactly one copy of every MLP shard within the router topK",
  so the "MoE output is the same as the dense model at the start of training" (2.3, Figure 3). Granularity "improves loss when training
  with small token counts", while "both granular and non-granular runs converged to similar loss values" with more tokens (3.6);
  "softmax-then-topK works better than topK-then-softmax for upcycling" (3.4). -> **Design-level precedent for finding 2**: a
  partitioned parent function is an AND over its shards. Training can loosen this; LLaMA-MoE v2's short SFT probably does not.
- **Zhu, T. et al. (2024). "LLaMA-MoE: Building Mixture-of-Experts from LLaMA with Continual Pre-training." EMNLP 2024; arXiv
  2406.16554** [zhu2024llamamoe] [read in part: 4.1, 5.5, 5.9]. Partitions of the FFN's neurons: Random ("We randomly partition U into
  n equal-sized subsets"), Clustering (balanced k-means on W_up rows), and neuron-sharing Inner / Inter (shared neurons as residual
  blocks). "IndependentRandom ... achieves the best average score within the token budget", reason given: "Since gates and experts are
  trained simultaneously, other partition methods may bring bias when construction" (5.5). "deep layers have more routing preferences
  than shallow layers"; imbalance in the first two layers, where some experts are seldom selected (5.9).
- **Qu, X. et al. (2024). "LLaMA-MoE v2: Exploring Sparsity of LLaMA from Perspective of Mixture-of-Experts with Post-Training." arXiv
  2411.15708** [abstract; construction details and measured lineage in `llama_moe_candidates.md` 2.1]: MLP MoE and attention MoE from
  instructed Llama-3; "a two-stage post-training strategy" to "counteract the performance degradation resulting from increased
  sparsity". Our row matching found each expert row matches exactly one parent neuron (cos 0.94-0.98), so **the partition is
  recoverable** from the weights. That makes X3 possible.
- **Nakamura et al. (2025). "Drop-Upcycling." ICLR 2025; arXiv 2502.19261** [nakamura2025drop] [abstract]: "While upcycling leads to
  initial performance gains, the training progresses slower than when trained from scratch"; partial re-initialisation "strategically
  promotes expert specialization". -> Copies need perturbation to diverge. Mixtral's E002 is the most drifted of its eight layer-0
  copies (Phase 10), which fits: the router's noun assignment and the copy's drift go together.
- **Copy vs partition, head to head:** not found at LLM scale. Search (2026-12-13) found only small single-run write-ups and
  initialisation proposals (Cluster-Aware Upcycling [chu2026cluster]; SPRI 2606.16456; MASKerade 2610.07809 [unverified, search
  summaries]). Our Mixtral vs LLaMA-MoE contrast is the first causal comparison of the two constructions (two different parents: a
  caveat).

### 4.6 Fine-grained vs coarse experts; shared experts

- Fine-grained design arguments: DeepSeekMoE (4.3), Krajewski et al. (4.3), Qwen1.5-MoE partitioned from Qwen-1.8B and Qwen2-57B with
  shuffled and 50 % re-initialised experts (via moe_specialisation 1.5).
- Concentration observations at mid / late layers: MoE Lens [chaudhari2025moelens]; Shabalin and Piotrowski App. N [shabalin2026comparing];
  Zhuo et al. [zhuo2026sae] (via). **Contrast with our early site** (Qwen3 AND of ~8), **agreement with our late site**.
- Shared experts absorb early damage: in early layers "shared experts absorb 45–61%" of functional damage (Ahmed and Bandarkar,
  Finding 5 [read in part]); shared-expert dominance in DeepSeekMoE, Qwen1.5-MoE, Gemma 4 (via). Ours: Qwen2-57B shared expert 0.43-0.77
  of the MoE rescue; LLaMA-MoE v2 residual (always-on) MLP carries the early site (L0E7 0.62 of 0.80). -> **agree**: an always-on unit
  restores the single-unit picture.

### 4.7 Mixtral and Mistral (and a possible 8x22B check)

- Mixtral-8x7B vs Mistral-7B: Lo et al. [lo2025closer], Sun et al. [sun2024massive], OLMoE 5.3, Li et al. 2505.24593 [li2025decoding]
  (via). Our neuron-for-neuron match at layers 0 and 20 is new.
- **Mixtral-8x22B and the dense 22B models (config check, 2026-12-13, public `config.json` of each repo; weights gated, not read):**
  Mixtral-8x22B-v0.1 (hidden 6144, intermediate 16384, 56 layers, 48 heads / 8 KV, rope theta 1e6, vocabulary 32000) has exactly the
  per-expert shape of the dense Codestral-22B-v0.1 and Mistral-Small-Instruct-2409 (same numbers, vocabulary 32768). Mistral AI has
  published no lineage. Whether the three share a parent is **untested**. A row-matching test as for LLaMA-MoE (range requests on single
  tensors) would need gated access. If 8x22B's layer-0 experts were copies of a dense 22B MLP, its split layer-0 effect (best single
  expert <= 1.35 of 4.7-9.1 logits; number-dependent second slot) would show that copying alone does not guarantee one unit, and that
  routing stability with number is also needed.

### 4.8 Super experts and massive activations

- Su et al. [su2026superexperts], Sun et al. [sun2024massive] (via early_experts). New here: Li et al. ICLR 2026 (4.2) show super experts
  among the strongest drivers of later routing in Qwen3, but not in DeepSeek-V2-Lite. An attention-sink survey (arXiv 2604.10098)
  states that sink tokens attain high router scores on super experts [unverified, search summary].

### 4.9 Numerics and route flips

- **Zhang, Z. (2026). arXiv 2612.02954** (section 3) [abstract]. BF16 flips 40.4 / 59.7 / 95.8 % (OLMoE A100 / DeepSeek-V2-Lite H100 /
  Qwen3-30B-A3B-Base H100) under reduction-order perturbations; "row-scaled Ozaki" reduction removes them with <= 0.04 % perplexity
  change. "Replaying only that position restored none"; causal-prefix replay restored 93.48 % of silenced tokens. -> Route flips depend
  on the prefix's routing state, so the per-position freezing used in attribution is not enough to reproduce a run (relevant to how we
  freeze routing in X6).
- **Xin, E. (2026). arXiv 2611.15271 (cs.DC)** [abstract]: 25-117M MoEs, 80 runs, 9 parallel layouts; "The layout does not change model
  quality, but it does change the model"; > 90 % of routing decisions differ; flips at near-ties (AUC 0.97-1.00); "More, smaller experts
  create more near-ties (2.7% with 8 experts, 23% with 64)"; dense 0.12x (fp32) / 0.58x (fp16) of seed-level variation vs MoE ~0.8x.
- **Ma, W. et al. (2026). "Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers" (R3). ICML 2026 (PMLR 306:
  85320-85343); arXiv 2510.11370** [abstract]: "a notable discrepancy in routing behaviors between the two phases"; "the routing
  framework can yield divergent expert selections across repeated forward passes"; routing replay prevents collapse.
- Engineering reports of bf16 ties at the top-k boundary choosing a different expert (vLLM / Triton / ROCm GitHub issues) [unverified;
  issue threads, not papers]. Gu 2608.11212 [gu2026routeflip]; Reblitz-Richardson et al. [reblitzrichardson2026dilution] (via).
- **Ebing, B. and Glavaš, G. (2026). "Watch Your Norms." arXiv 2612.13386, EMNLP 2026** [abstract]: "the renormalization over the
  surviving expert weights inflates the MoE contribution to the residual stream", harming low-resource languages "due to their smaller
  residual norms". -> Renormalisation is not a neutral choice in expert interventions (our Phase 8 patch-semantics check found renorm ≈
  full swap at <= 0.008 on SVA; their effect is for top-k *reduction*).

### 4.10 Interpretable-by-design MoEs

- **Park et al. Monet, arXiv 2412.04139, ICLR 2025** [park2025monet] [abstract]: experts scaled "to 262,144 per layer"; mutual
  exclusivity of knowledge across experts; "knowledge manipulation over domains, languages, and toxicity mitigation without degrading
  general performance". Reviewers asked for comparison "with standard MoEs" and ordinary MLP neurons (`paper_reviewer_expectations.md`).
- **Yang et al. MoE-X, arXiv 2503.07639** [yang2025moex] [abstract; venue not listed on arXiv, ICML 2025 per common citation:
  unverified]: "wider networks with sparse activations are more likely to capture interpretable factors"; MoE layer rewritten "as an
  equivalent sparse, large MLP"; routing redesigned "to prioritize experts with the highest activation sparsity"; claims better
  interpretability than SAE-based approaches on chess and language.
- PEER ("Mixture of A Million Experts", He 2024, arXiv 2407.04202) [unverified, not opened]. MxD ("Mixture of Decoders", arXiv
  2505.21364) proposes a layer decomposition rather than an MoE LM [unverified, search summary].
- -> These are claims about purpose-built architectures. Deployed MoEs (Mixtral, Qwen3, OLMoE, DeepSeek) were not trained for
  monosemanticity, and the probing evidence for them is Herbst et al. (finding 8).

---

## 5. BibTeX (new keys only; existing keys are in `docs/lit/references.bib`)

Keys reused from `references.bib` in this file: li2024embedding, ye2026paths, bistras2026router, labzin2026geometry, du2026routeverify,
xu2026understanding, gu2026routeflip, nguyen2026attribution, gu2026moeedit, yoon2026misrouted, muennighoff2025olmoe, dai2024deepseekmoe,
krajewski2024scaling, tang2025collaboration, yao2024exflow, tseng2026hope, zhang2022moefication, zhang2023modularity,
komatsuzaki2022upcycling, he2024upcycling, zhu2024llamamoe, nakamura2025drop, chu2026cluster, chaudhari2025moelens,
shabalin2026comparing, zhuo2026sae, lo2025closer, sun2024massive, li2025decoding, su2026superexperts, reblitzrichardson2026dilution,
park2025monet, yang2025moex, herbst2026expert, chaudhari2025sparsity, tigges2026neurons, engmann2026causal, salomone2026modular,
lasy2026routerinterp, fayyaz2026steermoe, lasby2025reap, athmaram2026routing, jiang2024mixtral, xue2024openmoe, lu2026expertaware,
lu2024notall, liu2026score, wang2026committee, wang2026myth, bandarkar2026knowledge, antoine2025pos, wang2026deconstructing.

```bibtex
% from: moe_mechanisms_align (Phase 11, L4)
@misc{ahmed2026repair,
  author = {Ahmed Haj Ahmed and Lucas Bandarkar},
  title = {{Do Mixture-of-Experts Transformers Repair Routing Errors?}},
  year = {2026},
  eprint = {2612.12529},
  archivePrefix = {arXiv},
  note = {arXiv:2612.12529 (2026-12-08)}
}

@inproceedings{li2026crosslayer,
  author = {Wengang Li and Lingqi Zhang and Toshio Endo and Mohamed Wahib},
  title = {{Understanding Cross-Layer Contributions to Mixture-of-Experts Routing in LLMs}},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2026},
  url = {https://proceedings.iclr.cc/paper_files/paper/2026/file/3efdd3cd3d70da09ec6ed3b3d17d2fd5-Paper-Conference.pdf}
}

@misc{zhang2026beyondflips,
  author = {Zhiyuan Zhang},
  title = {{Beyond Routing Flips: Asymmetric Silencing, Entropy Divergence, and Bitwise-Exact Diagnosis of MoE Reinforcement Learning}},
  year = {2026},
  eprint = {2612.02954},
  archivePrefix = {arXiv},
  note = {arXiv:2612.02954}
}

@misc{xin2026layout,
  author = {Esther Xin},
  title = {{MoE Pretraining: Parallelism Layout Changes the Model, Not Quality}},
  year = {2026},
  eprint = {2611.15271},
  archivePrefix = {arXiv},
  note = {arXiv:2611.15271}
}

@inproceedings{ma2026r3,
  author = {Wenhan Ma and Hailin Zhang and Liang Zhao and Yifan Song and Yudong Wang and Zhifang Sui and Fuli Luo},
  title = {{Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers}},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series = {PMLR},
  volume = {306},
  pages = {85320--85343},
  year = {2026},
  eprint = {2510.11370},
  archivePrefix = {arXiv}
}

@misc{dong2026predictable,
  author = {Daize Dong and Ximeng Sun and Shwai He and Huanwei Di and Ang Li and Hongyi Wang and Jiang Liu},
  title = {{How Predictable Is Expert Routing in MoE Models?}},
  year = {2026},
  eprint = {2612.13265},
  archivePrefix = {arXiv},
  note = {arXiv:2612.13265}
}

@misc{blanchard2026chunking,
  author = {Jei Blanchard},
  title = {{Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in Mixture of Experts Language Models (Preliminary Report)}},
  year = {2026},
  eprint = {2612.00738},
  archivePrefix = {arXiv},
  note = {arXiv:2612.00738}
}

@misc{lin2026auditing,
  author = {Shun-Wen Lin and Mi-Yen Yeh and Wei-Pang Kao},
  title = {{Scale, Timing, and Structure Outside the Experts: Auditing Expert Specialisation in a Financial Mixture-of-Experts}},
  year = {2026},
  eprint = {2612.08821},
  archivePrefix = {arXiv},
  note = {arXiv:2612.08821}
}

@inproceedings{ebing2026norms,
  author = {Benedikt Ebing and Goran Glava{\v{s}}},
  title = {{Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs}},
  booktitle = {Proceedings of EMNLP 2026},
  year = {2026},
  eprint = {2612.13386},
  archivePrefix = {arXiv},
  note = {Venue per arXiv comment}
}

@inproceedings{li2024mcsmoe,
  author = {Pingzhi Li and Zhenyu Zhang and Prateek Yadav and Yi-Lin Sung and Yu Cheng and Mohit Bansal and Tianlong Chen},
  title = {{Merge, Then Compress: Demystify Efficient SMoE with Hints from Its Routing Policy}},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2024},
  eprint = {2310.01334},
  archivePrefix = {arXiv}
}

@misc{go2025moetuner,
  author = {Seokjin Go and Divya Mahajan},
  title = {{MoETuner: Optimized Mixture of Expert Serving with Balanced Expert Placement and Token Routing}},
  year = {2025},
  eprint = {2502.06643},
  archivePrefix = {arXiv},
  note = {arXiv:2502.06643}
}

@misc{zhang2026shape,
  author = {Yuhao Zhang},
  title = {{SHAPE: Coalition-Aware Expert Pruning for Sparse Mixture-of-Experts LLMs}},
  year = {2026},
  eprint = {2606.09886},
  archivePrefix = {arXiv},
  note = {arXiv:2606.09886}
}

@inproceedings{huang2025shapleymoe,
  author = {Weizhong Huang and Yuxin Zhang and Xiawu Zheng and Fei Chao and Rongrong Ji and Liujuan Cao},
  title = {{Discovering Important Experts for Mixture-of-Experts Models Pruning Through a Theoretical Perspective}},
  booktitle = {Advances in Neural Information Processing Systems 38 (NeurIPS)},
  year = {2025},
  doi = {10.52202/085713-4538}
}

@inproceedings{qiu2024emoe,
  author = {Zihan Qiu and Zeyu Huang and Jie Fu},
  title = {{Unlocking Emergent Modularity in Large Language Models}},
  booktitle = {Proceedings of NAACL 2024},
  year = {2024},
  eprint = {2310.10908},
  archivePrefix = {arXiv}
}

@misc{zhang2026rare,
  author = {Zhibo Zhang and Zhen Ouyang and Ling Shi and Kailong Wang},
  title = {{RARE: Decoupling Representation Steering from Expert Routing in Mixture-of-Experts Language Models}},
  year = {2026},
  eprint = {2608.21236},
  archivePrefix = {arXiv},
  note = {Actionable Interpretability Workshop, COLM 2026}
}

@misc{qu2024llamamoev2,
  author = {Xiaoye Qu and Daize Dong and Xuyang Hu and Tong Zhu and Weigao Sun and Yu Cheng},
  title = {{LLaMA-MoE v2: Exploring Sparsity of LLaMA from Perspective of Mixture-of-Experts with Post-Training}},
  year = {2024},
  eprint = {2411.15708},
  archivePrefix = {arXiv},
  note = {arXiv:2411.15708}
}

@inproceedings{tang2026collaboration,
  author = {Yuanbo Tang and Naifan Zhang and Yan Tang and Meixuan Chen and Shuhan Huang and Tingyu Cao and Yang Li},
  title = {{Specialization through Collaboration: Understanding Expert Interaction in Mixture-of-Expert Large Language Models}},
  booktitle = {Proceedings of EACL 2026 (Volume 1: Long Papers)},
  pages = {2326--2339},
  year = {2026},
  url = {https://aclanthology.org/2026.eacl-long.104/},
  note = {Probably the published version of arXiv:2504.12359 (tang2025collaboration)}
}

@misc{kariyama2026spar,
  author = {Kariyama and Koyama},
  title = {{Specialization Before Routing: Router-Free Competition Unlocks High Hindsight Performance in Mixture-of-Experts}},
  year = {2026},
  eprint = {2612.03136},
  archivePrefix = {arXiv},
  note = {Not opened; author first names not checked}
}
```
