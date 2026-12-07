# Early-layer experts and the Mixtral layer-0 finding: literature review

Topic L4 of `docs/relp_moe_phase10_plan.md` (items N8, N11; extends and checks the seed scan in section 5.1(c) there).
Written 2026-11-23/24. Scope: is our Mixtral-8x7B layer-0 expert 2 (L0E002) result reported, replicated or contradicted
elsewhere; how top-k and expert granularity relate to specialisation and to the concentration of causal effects; super
experts, massive activations and attention sinks in MoE models; dense analogues in early MLPs; why the effect happens and
which checks and models would test the explanation.

Search record. arXiv full text (PDFs read with a local converter), arXiv / Google-indexed web search, the Semantic Scholar
citation graph (papers citing Su et al. 2507.23279, Herbst et al. 2604.02178, Lo et al. 2406.18219, OpenMoE 2402.01739; the
API rate-limited two further queries), ACL Anthology / OpenReview / ICLR / ICML pages reached through search, Alignment Forum
(Nanda et al. "Fact Finding"), Hugging Face model cards and the Hub API (model sizes and routing configs). 69 papers were
downloaded and searched in full text (plus the Alignment Forum post and the model cards); the key ones were read in full
(marked below). Every number in this file was seen in the source named next to
it; "[U]" marks a statement I could not verify in a primary source.

Layer and expert indices: we use 0-based indices (L0E002 = first decoder layer, expert index 2). Su et al., Zhang et al.
(2407.09590) and Cui & Yao also use 0-based layer indices (their figures run 0..31 / 0..47), so their "layer 1 expert 3" is
our L1E003, a different unit from L0E002.

Our evidence (summarised from `results/sections/relp_moe_sva.md` sections 3-5 and `results/sections/relp_moe_p9.md` 1.2,
3.3, 3.4, 4.5; the outside-engine replication as reported by the coordinator on 2026-11-24):
- Mixtral-8x7B, SVA (simple / nounpp / rc / within_rc): swapping L0E002's output at the subject token restores 9.9 / 7.6 /
  5.8 / 7.5 logits (98 % and 95 % of the difference in simple and within_rc); E002 is routed in both runs in 100 % of
  pairs; its write differs between "parents" and "parent" by 41 % of the residual norm; freezing later routing and
  attention leaves 5.2-9.4 of the 5.8-9.9 logits; RelP gives 1-2 % of it. Replicated outside our engines (independent
  transformers 4.57.3 stack: per-pair Pearson 0.999 with our engine; the E002 swap restores 0.90-0.98; the co-routed
  expert, layer-0 attention and the token embedding contribute <= 0.03 each). It is not a bug.
- The SVA pairs use few nouns: 13 singular / plural lemma pairs in simple, nounpp and rc (boy, doctor, farmer, friend,
  girl, guy, kid, lawyer, man, mother, teacher, victim, ...) and 3 in within_rc (driver, guard, parent); every form is one
  token (`data/relp_sva/mixtral_paper_v1/*`, checked 2026-11-23).
- CounterFact / two-hop: subject tokens (names, city pieces) are spread over layer-0 experts (E002 routed in 48 % / 73 % of
  pairs; exact 0.41 / 1.14 logits), although layers 0-2 at the last subject token still carry 8.4 / 15.3 logits.
- Mixtral-8x22B: whole layer-0 MoE output 9.1 / 6.1 / 6.0 / 4.7 logits, best single expert 1.35 / 0.88 / 0.98 / 0.07; E7
  takes the noun in both sentences, the second top-2 slot changes with number (one-sided in 30-53 % of pairs).
- Dense: Qwen3-4B layer-0 MLP carries 10.4 of 10.5 logits; Mistral-7B layer-0 MLP 0.6-4.6 of 6.3-10.0.
- Qwen3-30B-A3B: the layer-0 effect (4.0-6.6 logits) is spread over its 8 routed experts and 85-90 % of it disappears
  when later routing is frozen. OLMoE-1B-7B: no early site.

---

## 1. Answers

### Q1. Is the finding, or anything like it, reported, replicated or contradicted?

**Short answer: no. No paper or post found reports that a single first-layer expert of Mixtral (or of any MoE) carries a
token-level counterfactual effect, and no one has replicated or contradicted the L0E002 result.** No paper studies
subject-verb agreement (SVA) mechanistically in an MoE model at all. The pieces around it are reported separately, and
none of them is a causal, per-expert measurement at layer 0 and a content token:

1. *The famous Mixtral expert is a different unit.* Three independent groups single out Mixtral-8x7B **layer 1, expert 3**
   (0-based): Su et al. 2026 (ICLR; arXiv 2507.23279) call it the model's only "super expert" (max down_proj output 5600.0,
   the source of the massive activations at the first token that make it an attention sink; pruning it takes WikiText-2
   perplexity from 3.84 to 6.23 and average accuracy down 27.21 %); Cui & Yao 2024 (arXiv 2403.01851) find it the most
   important single expert of Chinese-Mixtral (C-Eval and perplexity ablations) although it is not the expert with the most
   tokens; Zhang et al. 2025 (arXiv 2407.09590, appendix) find that dropping any pair of experts that includes it takes
   MMLU to 40.14-43.04, while dropping any pair of layer-0 experts leaves MMLU at 65.84-67.30. L1E003 acts at the first /
   sink token; L0E002 acts at content nouns. Our protocol keeps `<s>`, so the sink is the BOS position, not the subject.
2. *Massive activations in Mixtral are at the start token, delimiters and some function words* ("and", "of"), in feature
   dimensions 2070 and 3398, without BOS (Sun et al. 2024, arXiv 2402.17762). None is at a content noun.
3. *Token-identity / token-class routing in early layers* is reported from routing statistics only: the Mixtral paper
   (first-layer hidden states "very correlated" to the input embeddings; consecutive-token expert repetition at layer 0
   close to random, 13.6-14.9 % first choice vs 12.5 % random), ST-MoE encoder experts for punctuation, articles, verbs,
   proper names, numbers (Zoph et al. 2022), OpenMoE's "context-independent specialization" (Xue et al. 2024), the
   part-of-speech sensitivity of routers in six models including Mixtral (Antoine et al. 2025), "morphological" early
   experts and plural-ending experts in OLMoE / ERNIE (Herbst et al. 2026), Phi-3.5-MoE routing all languages to the same
   few experts in its first layer (Bandarkar et al. 2026). None patches an expert.
4. *Contradicting signals on Mixtral routing*, all observational: OpenMoE reports that Mixtral, unlike OpenMoE and
   DeepSeek-MoE, does **not** show token-ID ("context-independent") specialisation (in the layer they visualise; their
   default is "the third MoE layer"), and attributes this to Mixtral probably being upcycled from Mistral-7B; OLMoE
   (Muennighoff et al. 2025) finds little domain specialisation in Mixtral and weaker vocabulary specialisation than
   OLMoE, and finds vocabulary specialisation *higher in later layers* in OLMoE. Our layer-0 SVA routing (both number
   forms of all 16 nouns to E002) is not in conflict: these papers average over the whole vocabulary or look at other
   layers.
5. *Early layer-0 experts are dispensable for aggregate metrics*: Zhang et al. (MMLU 65.84-67.30 after dropping any pair
   of layer-0 experts in Mixtral-8x7B), Engmann et al. 2026 (OLMoE: removing one layer-0 expert moves the residual stream
   by 0.0041 on average vs 0.1697 at layer 15; "early-layer redundancy renders most selection criteria interchangeable").
   This concerns necessity under re-routing, not sufficiency under a swap, so it does not contradict L0E002 (see Q5).
6. *Dense analogues are well documented* (Q4): the first MLP as an "effective" / "extended" embedding (McDougall et al.
   2023; Lad et al. 2024), large MLP0 patching effects in GPT-2 (Wang et al. 2023; Zhang & Nanda 2024), grammatical
   number encoded at the subject position at the first layer (Hao & Linzen 2023 for BERT), SVA neuron effects peaking at
   layer 0 for separated structures (Finlayson et al. 2021), noun-number detectors in the embeddings and layer-0-4 MLPs
   (Marks et al. 2025). Our dense results (Qwen3-4B MLP0 = 10.4 of 10.5 logits) fit these.
7. *Closest causal analogue in an MoE*: Ternovtsii & Bilak 2026 knock out single experts in a 76-84M cosine-routed toy MoE
   (1024 rank-1 experts per layer, top-4): layer 0 is among the most damaging layers (average KL 0.232; L6 0.162) and
   holds 77 grammar-specialist experts. Not a production model and not a counterfactual swap.

SVA mechanistic studies checked (none MoE): Lakretz et al. 2019 (LSTM number units), Finlayson et al. 2021, Mueller et al.
2022, Lasri et al. 2022, Hao & Linzen 2023, Ferrando & Costa-jussà 2024, Marks et al. 2025, Brinkmann et al. 2025, Africa
2025 (GPT-2 verb-conjugation circuit), Arora et al. 2026. Expert-level Mixtral analyses checked for any mention of layer 0
expert 2: Jiang et al. 2024, Lo et al. 2025, Cui & Yao 2024, Zhang et al. 2025, Jaiswal et al. 2025, Zhou et al. 2025,
Su et al. 2026, Antoine et al. 2025, Olson et al. 2025, Li et al. 2025, Herbst et al. 2026 (Mixtral probed only, 8-bit).
None mentions it.

Note on a citation in the brief: arXiv 2504.05586 is Jaiswal, Wang, Li, Li, Chen, Wang, Wang, Pang, Du 2025 ("Finding
Fantastic Experts in MoEs"), not "Chowdhury et al."; a Chowdhury et al. 2024 paper on pruning experts is arXiv 2405.16646
(cited by Su et al.; not read).

### Q2. Top-k, expert granularity, specialisation and the concentration of causal effects

**What is reported.**
- *Sparser routing goes with more monosemantic units (observational).* Herbst et al. 2026 (read in full) compare 6 MoE and 6
  dense models with k-sparse probes and find expert neurons less polysemantic than dense FFN neurons, "with the gap widening
  as routing becomes sparser". Mixtral-8x7B (8 experts, 2 active, NA/N = 0.25) is the densest MoE in their set and scores
  noticeably lower than Qwen3-30B-A3B (NA/N about 0.06). Chaudhari, Nuer, Thorstenson 2025 (toy models): "network sparsity
  (the ratio of active to total experts)" governs superposition; greater sparsity, greater monosemanticity.
- *Fine-grained experts and shared experts (design argument).* DeepSeekMoE (Dai et al. 2024) argues that with few experts
  (8 or 16) each expert must hold "vastly different types of knowledge" (knowledge hybridity) and experts duplicate common
  knowledge (redundancy); fine-grained segmentation plus always-on shared experts is meant to fix both. Evidence: masking
  the top routed experts hurts DeepSeekMoE more than a GShard×1.5 baseline ("lower redundancy"), and disabling the shared
  expert raises Pile loss from 1.808 to 2.414. DeepSeekMoE 16B keeps the **first layer dense** "since we observe that the
  load balance status converges especially slower for the first layer"; OLMoE finds layer 0 the slowest layer to reach
  router saturation and links the two. Krajewski et al. 2024 (scaling laws) and OLMoE's ablation show finer experts lower
  loss; neither measures specialisation causally.
- *Small-scale ablations of N and K.* Fan, Messmer, Jaggi 2024: token-level routing benefits more from more experts N,
  sequence-level from more active experts K; a router frozen at initialisation performs almost like a learned one
  (embedding layers adapt to it). Hash routing by token ID is competitive with learned routing (Roller et al. 2021).
- *Concentration of influence in one expert even with k = 6-8.* MoE Lens (Chaudhari et al. 2025): in DeepSeekMoE (6 of 64
  active) the top-weighted expert's output approximates the ensemble (cosine up to 0.95; perplexity +5 % when only one
  expert is used). Shabalin & Piotrowski 2026 (appendix N): in RelP graphs on Gemma 4 26B-A4B (8 of 128 + shared) the
  within-layer Gini of per-expert influence is 0.92 (0.62 if influence were spread evenly over the 8 active experts); the
  top expert always takes the majority of routed influence. Lo et al. 2025 (Mixtral-8x7B and DeepSeekMoE): "The router
  of MoE usually selects experts with larger output norms".

**What is not reported.** No paper varies k (or granularity) and measures how concentrated a *causal patching effect* is in
one expert, and none looks at layer 0. The literature therefore does not support "top-2 causes single-expert effects" (the
seed scan's statement stands). Our own models argue against a simple top-k story: Mixtral-8x22B is also top-2 of 8 and
splits the layer-0 effect (E7 shared, number-dependent second slot); Qwen3-30B-A3B (top-8 of 128) carries it through later
routing; OLMoE (top-8 of 64) has none. What distinguishes Mixtral-8x7B in our data is that the routing of the subject token
does not change with number and the shared expert's content carries the difference (Q5).

**Do early MoE layers route by token identity more than later layers?** Mixed evidence, all observational:
- *For:* Mixtral paper (first layer close to the input embeddings; layer-0 consecutive repetition near random, i.e. no
  context locality: 13.6-14.9 % first choice vs 23.6-28.4 % at layer 15); Antoine et al. 2025 (removing the first layers'
  routing information hurts part-of-speech prediction more than removing the last layers' for dbrx-base, deepseek-moe-16b
  and Phi-3.5-MoE; Mixtral not singled out); Herbst et al. 2026 (early experts "bind morphology", routing specialisation
  has an early phase); ST-MoE (encoder token-class experts at layers 0-6); Ternovtsii & Bilak 2026 (76-84M rank-1
  cosine-routed model: early layers route selectively, L0 Gini 0.56; 77 "grammar-specialist" experts at L0); Bandarkar et
  al. 2026 (Phi-3.5-MoE first layer).
- *Against or qualifying:* OLMoE (input-token vocabulary specialisation *higher in later layers*; layer 0 routing saturates
  slowest); OpenMoE (token-ID routing throughout, "no significant differences across layers", and absent in Mixtral);
  RouterInterp (Lasy, Cai, Ayonrinde 2026: unigram-lookup explanations of gpt-oss-20b experts score 0.278-0.315 F1 at
  layers 4-20, flat with depth); Ternovtsii & Bilak (syntax rather than frequency organises routing at every layer, more so
  with depth; the same token "bank" takes 86 % different experts in two contexts at layer 7).
- *Expert similarity at layer 0 in Mixtral is itself disputed:* Lo et al. (weights: similarity between experts decreases
  with depth; Mixtral experts about 0.6 cosine to the Mistral FFN), Zhang et al. (CKA of outputs: "in the first layer,
  experts 2 through 5 consistently show similarity scores above 0.7"; first and last layers most redundant) vs Zhou et al.
  2025 (Mixtral-8x7B-Instruct weights: "In early layers (e.g., Layer 0), experts are highly distinct").

### Q3. Super experts, massive activations and attention sinks in MoE

| paper | model(s), base / instruct | unit, layer, position | at layer 0? at content tokens? |
|---|---|---|---|
| Su et al. 2026 (2507.23279) [read in full] | Qwen3-30B-A3B (+Base, Instruct-2507, Thinking-2507), DeepSeek-V2-Lite(-Chat), DeepSeek-R1, Mixtral-8x7B-v0.1 and -Instruct | experts with extreme down_proj outputs: Qwen3 L1E68, L2E92, L3E82; DeepSeek-V2-Lite L3E54, L4E38; Mixtral **L1E3**; router scores for them are "exceptionally large" for the first (sink) token; same SEs in base and post-trained models | no: layers 1-4, first token |
| Sun et al. 2024 (2402.17762) [abstract + sections 2, A] | Mixtral-8x7B (no BOS by default), Mistral-7B, LLaMA2/3, Phi-2, ... | residual-stream activations; Mixtral dims 2070 and 3398, up to about 7,000 vs median about 0.3; at the start token, delimiters and "and" / "of"; Mistral-7B shares dim 2070; with `<s>` prepended some move to `<s>` | not tied to layer 0 (they "emerge in the initial layers"; formed in the output of layer 2 in LLaMA2-7B and Mistral-7B); content positions only function words |
| Cui & Yao 2024 (2403.01851) [abstract + section 6] | Chinese-Mixtral (continued pre-training of Mixtral-8x7B-v0.1), Instruct similar | single-expert disabling; lower layers most important; **L1E3** most important in C-Eval and perplexity; not the highest-throughput expert of layer 1 | no; positions not analysed |
| Zhang et al. 2025 (2407.09590) [abstract + sections 3, B-D] | Mixtral-8x7B, Mixtral-8x22B (CKA); Mixtral-8x7B pair-dropping on MMLU | pairs containing **L1E3** -> MMLU 40.14-43.04; any layer-0 pair 65.84-67.30; first layer experts 2-5 CKA > 0.7 | layer 0 experts redundant for MMLU |
| Jaiswal et al. 2025 (2504.05586) [abstract + figures] | Mixtral-8x7B Base / Instruct | single-expert dropping (Fig. 2); "two experts in Layer 1 and 2" with high gradient entropy whose removal causes an abrupt drop | indices not given in the text |
| Lo et al. 2025 (2406.18219) [abstract + section 4] | Mixtral-8x7B, Mixtral-8x22B, DeepSeekMoE, Grok-1 | weight similarity; "dark cross" outlier "most frequently in Expert 3 for Mixtral" | layer not singled out |
| Yu et al. 2024 (2411.07191) [abstract; checked for MoE] | dense LLMs | "super weight" in an early MLP down_proj | no MoE model |
| An et al. 2025 (2502.06415) [checked for MoE] | dense LLMs | systematic outliers | no MoE model |

None of these is at layer 0 and at a content token. Su et al. state that in MoE models the outlier formation "typically
occurs in a single layer (e.g., Mixtral) or in just a few layers (e.g., Qwen3-30B-A3B) starting from the initial decoder
layers". For our setting the relevant consequence is that the BOS sink is built by L1E3 at position 0; the subject noun is
handled by L0E002. Our Direction 3 found Mixtral without BOS lets content tokens become sink states (63/256 final tokens);
with BOS kept (the SVA protocol) this does not apply to the subject.

### Q4. Dense analogues in early MLPs

- **The first MLP as part of the embedding.** McDougall et al. 2023 (copy suppression, GPT-2 Small) define the "effective
  embedding" MLP0(W_E): removing W_E from the residual stream after MLP0 is added changes the loss from 3.047 to 3.044;
  "the output of MLP0 is often more important for token predictions than the model's embedding layer" (citing Wang et al.
  2023 and Hanna et al. 2023). GPT-2 Small ties its embedding and unembedding, which they suggest "may change how it learns".
  Lad et al. 2024: dropping or swapping the first layer is "catastrophic" in every model (Pythia, GPT-2, Qwen2.5, LLaMA 3.2,
  Phi; 124M-6.9B) and "the first layer is not a normal layer, but rather an extension of the embedding". Nanda et al. 2023
  (Fact Finding, Pythia 2.8B): early MLPs act as a "multi-token embedding"; MLPs 2-6 do the athlete lookup, MLP 1 can be
  ablated. Gurnee et al. 2024: unigram neurons appear "predominately in the first two layers" (GPT-2 medium). Gurnee et al.
  2023: early layers use sparse combinations of neurons in superposition for detokenisation (e.g. compound words).
  Kaplan et al. 2025 and Feucht et al. 2024: detokenisation of multi-token words in early (and middle) layers.
- **Large MLP0 patching effects.** Wang et al. 2023 (IOI, GPT-2 Small): knocking out MLP0 reverses the sign of the logit
  difference; knocking out all MLPs except MLP0 gives -1.1, "a similar effect to the knockout of MLP0 alone". Hanna et al.
  2023 (greater-than): MLP 0 "depends primarily on the token embeddings". Zhang & Nanda 2024 (GPT-2 XL factual recall under
  STR): "The effects on the first 3 layers are large simply because MLP0 has significant influence on the model's outputs
  in GPT-2, regardless of the task". Poonia & Jain 2025 (Llama 3.2 1B Instruct): patching the identity token in the first
  MLP gives an effect "nearly equivalent to patching all token positions". Arora et al. 2026: the Llama-3.1-8B "Texas"
  circuit includes layer-0 neurons (L0/N9296, L0/N12136).
- **Grammatical number at the subject in early layers.** Hao & Linzen 2023 (BERT): a linear subject-number encoding "found in
  the subject position at the first layer and the verb position at the last layer". Finlayson et al. 2021 (GPT-2 family):
  neuron indirect effects "peak at layer 0 and (more notably) in the upper-middle layers" when subject and verb are
  separated; they increase with depth for simple and within-RC agreement. Marks et al. 2025 (Pythia-70M): noun-number
  detection features sit in "Embeddings, layer 0-4 MLP, resid"; Gemma-2-2B in "Layer 0-22 MLP, resid"; attribution
  patching "underestimates the true IE" for the layer 0 MLP and early residual stream, integrated gradients fixes it.
  Ferrando & Costa-jussà 2024 (Gemma 2B): patching the residual at the subject noun "in early layers causes the verb
  prediction to aggressively change to match its number"; the signal is moved by head L13H7 to the last position.
  Lasri et al. 2022 (BERT): a linear number encoding that the model uses, separate for nouns and verbs. Africa 2025 (GPT-2
  Small verb-conjugation circuit): layer 0 heads 4 and 8 are consistently involved.
- **Share of subject effects in layer-0 MLPs, where reported.** No paper reports the fraction of an SVA or factual-recall
  difference carried by MLP0 alone. ROME (Meng et al. 2022, GPT-2 XL, Gaussian noise) reports MLP indirect effects at the
  last subject token peaking at AIE 6.6 % in middle layers (attention 1.6 %), not at layer 0; Geva et al. 2023 report that
  zeroing early MLP updates at the last subject position (10-layer windows) lowers the attribute rate by about 88 %. The
  closest quantitative statements are qualitative-to-ordinal (Wang et al.; Zhang & Nanda's footnote; Poonia & Jain). Our
  Qwen3-4B (10.4 of 10.5 logits) and Mistral-7B (0.6-4.6 of 6.3-10.0) numbers are new.

### Q5. Why it happens (what the literature supports), what would test it, and which models to use

The result is not a bug (replicated outside our engines; see the header). Read against the literature, the five parts
(a)-(e) below explain the observations, and (f) explains why first-order attribution misses the site; each part comes with
the source that supports it and the check that would falsify it.
Checks marked (CPU) need no GPU; the rest are small patching runs on existing machinery.

**(a) The layer-0 FFN is the model's working embedding, and here it is one expert.** In GPT-2 Small later layers read token identity
mainly from the first MLP's output rather than from the raw embedding (McDougall et al.: loss 3.047 -> 3.044 when W_E is
removed after MLP0; Wang et al., Hanna et al., Zhang & Nanda: large MLP0 effects in GPT-2), and Lad et al. describe the
first layer of five dense families as "an extension of the embedding". The replication's decomposition says the same of Mixtral: the token embedding contributes <= 0.03 of the
difference, E002's write carries 0.90-0.98. In an MoE the "first MLP" at a token is the routed pair, so if one member of
the pair carries the token-specific part, one expert carries the extended embedding.
- Check (CPU): norms at the subject position of the raw embedding, the E002 write, the co-routed expert's write and their
  singular-plural differences, next to the same quantities for Mistral-7B MLP0 and Qwen3-4B MLP0 (our dense contrasts).

**(b) Layer-0 routing is by token class, and grammatical number is an early lexical feature.** Early routers sort tokens by
identity or class (Mixtral paper: layer-0 assignments have no context locality; ST-MoE; Antoine et al.; Herbst et al.;
Phi-3.5-MoE's first layer). Number is written at the subject position at the first layer in dense models (Hao & Linzen;
Marks et al.'s noun-number detectors in embeddings / MLP 0-4; Finlayson et al.'s layer-0 peak). If every common
human-noun type and both its number forms go to E002, E002 is where number enters. CounterFact and two-hop subjects
(names, city pieces) are spread over experts, so there the early site is shared — as we observe. Caveat from our data:
the SVA evidence rests on 16 lemmas.
- Check (vocabulary breadth): layer-0 routing and the E002 swap on several hundred singular/plural noun pairs (e.g. the
  Linzen et al. 2016 agreement nouns or BLiMP agreement items), including irregular plurals, mass
  nouns, multi-token nouns and pronouns. Prediction: a single-expert effect wherever both forms share the expert that
  writes the difference; a split effect wherever routing changes with number (as in Mixtral-8x22B).

**(c) With top-2 routing the second slot can be silent.** The router favours experts with larger output norms (Lo et al.),
and the replication finds the co-routed expert's contribution <= 0.03. Fine-grained, higher-k designs are argued to spread
knowledge over several experts (DeepSeekMoE) and come with more monosemantic but more numerous units (Herbst et al.;
Chaudhari et al.), which matches Qwen3-30B-A3B spreading the layer-0 effect over its 8 routed experts. But top-2 alone is
not sufficient: Mixtral-8x22B (top-2 of 8) splits the effect because its second slot depends on number. This is the
"only 2 experts active" confound in its testable form.
- Check (top-k at layer 0 only): rerun the swap with layer-0 k set to 1, 2, 3, 4 (renormalised weights), other layers
  unchanged; record E002's routing weight on the 32 noun types. If concentration is a top-2 artefact, raising k should
  move part of the number write to other experts while the model's agreement margin stays.
- Check (forced routing): route the subject to each other layer-0 expert e in both runs (route mask) and swap e's output.
  If several experts write a comparable number difference, E002's role is a routing fact (who receives nouns), not a
  unique capability.

**(d) Mixtral is very probably upcycled, so each layer-0 expert started as a full copy of Mistral-7B's MLP0.** Evidence:
Mixtral experts about 0.6 cosine to the Mistral FFN, lower in deeper layers (Lo et al.); Mistral-7B and Mixtral share the
massive-activation feature dimension 2070, "implying that the latter model may have been fine-tuned from the former" (Sun
et al.); OLMoE and OpenMoE attribute Mixtral's weak specialisation to upcycling; our Phase 6 found every Mixtral L20
expert's neuron i matching Mistral-7B L20 MLP neuron i (`results/sections/ext14_circuit.md`). Upcycling starts all experts
as the dense MLP (Komatsuzaki et al. 2023), so one expert can hold a complete layer-0 "embedding" function for the token
class the router sends it. This also predicts why Mixtral-8x22B (no public dense parent; its routing depends on number)
and from-scratch fine-grained models (OLMoE, Qwen3-30B-A3B) behave differently. A puzzle remains: Mistral-7B's own MLP0
carries only 0.6-4.6 of 6.3-10.0 logits, so E002 must have diverged from MLP0 or the downstream readers differ.
- Check (CPU): neuron matching of the eight layer-0 experts against Mistral-7B MLP0 (as at L20) and their pairwise output
  similarity on the SVA nouns. This also settles the conflicting literature on layer-0 expert similarity in Mixtral (Lo et
  al. and Zhang et al. vs Zhou et al.).
- Check: compare E002's and Mistral MLP0's singular-plural output difference projected on the direction the later layers
  read (e.g. the gradient of the logit difference at layer 1, or a linear number probe trained at layer 1).

**(e) Sufficient is not necessary.** Pruning literature finds layer-0 experts redundant for aggregate metrics (Zhang et al.:
MMLU 65.84-67.30 after dropping any layer-0 pair; Engmann et al.: layer-0 single-expert ablation barely moves the residual
in OLMoE). Under a swap E002 carries the difference (sufficiency for the pair-specific signal); under knockout the router
re-assigns the token and another expert may write number (an OR structure in Heimersheim & Nanda's sense).
- Check: knock out E002 at the subject (re-route and zero) in clean runs of all four SVA tasks and in a long-text
  perplexity sample; report agreement margin and accuracy. Prediction from the literature: small necessity.

**(f) Why first-order attribution misses it.** Attribution patching underestimates the layer-0 MLP and early residual stream
in dense models too (Marks et al. Appendix H; integrated gradients repairs it), consistent with our Phase 8 decomposition
(expert nonlinearity 52-69 %, half rule 15-27 %). Nothing in the literature is MoE-specific here.

**Robustness items suggested by the sink literature.** (i) Confirm the subject position carries no massive activation
(residual-norm profile at layers 1-3); Sun et al. place Mixtral's massive activations at the start token, delimiters and
"and" / "of", and nounpp contains "of" after the subject. (ii) Repeat the swap without BOS: L1E3 then has no `<s>` to act on,
massive activations move to the first token / "of", and Direction 3 showed content tokens can become sink states.

**Other open MoE models to test the explanation** (sizes and routing from the Hugging Face Hub API / config / model card,
queried 2026-11-23; "bin" = PyTorch .bin shards, size on disk):

| repo id | size | experts / active | relevance |
|---|---|---|---|
| `microsoft/Phi-3.5-MoE-instruct` | 41.87 B params (BF16) | 16 / 2, 32 layers | top-2, from-scratch [U]; first layer routes all languages to the same few experts (Bandarkar et al.); instruct only |
| `microsoft/GRIN-MoE` | 41.87 B params (BF16) | 16 / 2, 32 layers | same architecture, different router training (card: "16x3.8B") |
| `jetmoe/jetmoe-8b` | 8.52 B params (BF16) | 8 / 2 (`moe_top_k` 2), 24 layers | small top-2 base model, tied embeddings; 2.2 B active (card) |
| `llama-moe/LLaMA-MoE-v1-3_5B-2_8` | 13.5 GB bin | 8 / 2 (`num_selects` 2), 32 layers | "based on LLaMA-2" (card; experts carved from LLaMA-2-7B's FFN [U]): a second dense-parent / MoE-child top-2 pair like Mistral-7B / Mixtral |
| `openbmb/MiniCPM-MoE-8x2B` | 27.7 GB bin | 8 / 2, 40 layers | top-2; origin not checked [U] |
| `OrionZheng/openmoe-8b` | 47.4 GB bin (fp32 config) | 32 / 2 (`router_topk` 2), `moe_layer_interval` 6 | the model where token-ID routing was reported; which layer is the first MoE layer not checked |
| `ai21labs/Jamba-v0.1` | 51.57 B params | 16 / 2, MoE in odd layers (`expert_layer_offset` 1) | top-2 hybrid with no layer-0 MoE: a control |
| `IEITYuan/Yuan2-M32-hf` | 79.9 GB bin | 32 / 2 (`moe_top_k` 2), 24 layers | top-2 with an attention router |
| `mistralai/Mixtral-8x22B-v0.1` | 140.62 B params | 8 / 2, 56 layers | already run: split layer-0 effect |
| `meta-llama/Llama-4-Scout-17B-16E` | 108.64 B params (BF16) | gated; config not readable here | top-1 routed + shared expert per Meta [U]; the only current top-1 decoder family |
| `google/switch-base-8` | 1.2 GB bin | 8 / 1, encoder-decoder, MoE every 2nd layer | top-1 but T5-style; a toy check only |
| `deepseek-ai/DeepSeek-V2-Lite` | 15.71 B params | 64 / 6 + 2 shared, `first_k_dense_replace` 1 | dense layer 0: control for "no layer-0 experts" |
| `Qwen/Qwen1.5-MoE-A2.7B` | 14.32 B params | 60 / 4 + shared | upcycled from Qwen-1.8B (card), fine-grained: separates upcycling from top-2 |
| `ibm-granite/granite-3.0-1b-a400m-base` | 1.38 B params (F32) | 32 / 8 | tiny top-8 base, tied embeddings: cheap fp32 control |

Too large for this machine's 24 GB GPU / disk without major effort: `Snowflake/snowflake-arctic-base` (481.67 B, 128 / 2),
`Skywork/Skywork-MoE-Base` (292.7 GB bin, 16 experts, top-k not in config [U]), `xai-org/grok-1` (318.2 GB checkpoint,
routing not checked [U]). Our engine supports the Mixtral, Qwen3-MoE, OLMoE and qwen2_moe families; Phi-3.5-MoE / GRIN
(`phimoe`, `grinmoe`), JetMoE, LLaMA-MoE and Jamba need new architecture code. Best value per effort: LLaMA-MoE-3.5B (2/8)
with its LLaMA-2-7B parent (a second dense-parent / top-2 child pair), Phi-3.5-MoE (from-scratch top-2 with a known first-layer
routing collapse), DeepSeek-V2-Lite (no layer-0 experts) and Qwen1.5-MoE (upcycled but fine-grained).

---

## 2. Annotated bibliography

Status: [read in full] = whole text read; [abstract] = abstract plus the named sections (located by full-text search of the
PDF and read); [unverified] = not opened by me (cited from another paper or from the plan's seed scan). Venues come from
the PDF header, a reference list of a paper read here or the publisher page; "[U]" after a venue = from memory, unchecked.

### 2.1 Mixtral and MoE expert-level analyses, routing specialisation

- **Herbst, Wermter, Lee 2026.** "The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert
  Level". ICML 2026; arXiv 2604.02178. Models: 6 MoE (OLMoE-1B-7B, ERNIE-4.5-21B-A3B, Qwen3-30B-A3B, gpt-oss-20b,
  GLM-4.7-Flash, Mixtral-8x7B-v0.1 in 8-bit) vs 6 dense. Method: k-sparse probing on 58 concepts; LLM auto-labels of experts
  (8 OLMoE layers 1-15, 3 ERNIE and 3 Qwen3 layers; layer 0 never labelled); DLA trigger-target test (OLMoE layers 4, 9,
  14; 10 experts, 20 cases each; in 80 % of control prompts the expert was not even routed); JSD specialisation scores.
  Findings: expert neurons less polysemantic than dense neurons, more so with sparser routing (Mixtral, NA/N = 0.25, scores
  "noticeably lower" than sparser models such as Qwen3-30B-A3B, NA/N about 0.06, whose auto-labels score highest); "early experts bind morphology, mid-layer experts stabilize syntax, deeper
  experts retrieve domain knowledge"; plural experts exist (OLMoE-L1-E45 "plural endings", L7-E16 "plural nouns";
  ERNIE-L4-E47). Causal evidence is DLA only. Relevance: closest observational support for token-class early experts; no
  layer 0, no patching. [read in full]
- **Jiang et al. 2024.** "Mixtral of Experts". arXiv 2401.04088. Section 5: expert assignment by Pile domain at layers 0,
  15, 31 shows no topic specialisation; "structured syntactic behavior"; first / last layers' hidden states "very
  correlated to the input and output embeddings"; same-expert repetition for consecutive tokens at layer 0 is 13.6-14.9 %
  (first choice; random 12.5 %) vs 23.6-28.4 % at layer 15. Relevance: layer-0 routing without context locality = token-
  level routing. [abstract] (section 5 and Table 5 read)
- **Lo, Huang, Qiu, Wang, Fu 2025.** "A Closer Look into Mixture-of-Experts in Large Language Models". Findings of NAACL
  2025; arXiv 2406.18219. Models: Mixtral-8x7B, Mixtral-8x22B, DeepSeekMoE, Grok-1. Weight and output similarity:
  Mixtral experts 0.2-0.4 cosine to each other, about 0.6 to the Mistral FFN, lower in deeper layers; Expert 3 most often
  the outlier ("dark cross"); routers pick experts with larger output norms; expert diversity grows with depth except the
  last layer. Relevance: upcycling evidence; early layers' experts more similar. [abstract] (sections 1, 4.1 read)
- **Xue, Zheng, Fu, Ni, Zheng, Zhou, You 2024.** "OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models".
  ICML 2024; arXiv 2402.01739. Context-independent (token-ID) routing, fixed early in training, same tokens to the same
  few experts; default visualisation at the third MoE layer, "no significant differences across layers"; Mixtral does not
  show it, DeepSeek-MoE does; attributed to Mixtral's probable upcycling. Relevance: the strongest token-ID routing claim,
  and a claimed exception for Mixtral (not at layer 0). [abstract] (section 4 read)
- **Muennighoff et al. 2025.** "OLMoE: Open Mixture-of-Experts Language Models". ICLR 2025; arXiv 2409.02060. Router
  saturation: layer 0 saturates "significantly more slowly" than other layers; vocabulary specialisation higher in later
  layers and more on predicted than input tokens; Mixtral shows little domain specialisation, attributed to upcycling;
  OLMoE more vocabulary-specialised than Mixtral; granular experts improve loss. Relevance: qualifies "early = token
  identity"; upcycling hypothesis. [abstract] (sections 4.1.2, 4.1.5, 5.1, 5.3, 5.4, G read)
- **Zoph et al. 2022.** "ST-MoE: Designing Stable and Transferable Sparse Expert Models". arXiv 2202.08906. Encoder
  experts specialise in sentinel tokens, punctuation, conjunctions and articles, verbs, proper names, numbers ("visual
  descriptions" at layer 0); decoder experts lack specialisation. Relevance: token-class experts, encoder-decoder.
  [abstract] (section 7 read)
- **Antoine, Béchet, Langlais 2025.** "Part-Of-Speech Sensitivity of Routers in Mixture of Experts Models". COLING 2025;
  arXiv 2412.16971. Six models in fp8 (dbrx-base, Mixtral-8x7B-v0.1, Phi-3.5-MoE-instruct, deepseek-moe-16b-base,
  Qwen1.5-MoE-A2.7B, OLMoE-1B-7B). Mixtral POS specialisation 50.21 vs uniform 25.0; routing paths predict POS (Mixtral
  MLP accuracy 0.84); removing the first layers' routing hurts POS prediction more than the last layers' for dbrx,
  deepseek-moe and Phi-3.5-MoE. Relevance: token-class routing incl. Mixtral; observational. [abstract] (sections 3-5 read)
- **Bandarkar, Yang, Fayyaz, Hu, Peng 2026.** "Multilingual Routing in Mixture-of-Experts". ICLR 2026; arXiv 2510.04694.
  U-shaped cross-language routing divergence over depth; Phi-3.5-MoE "perplexingly activates the same few experts in the
  first layer for all languages". Relevance: a top-2 model whose first layer routes nearly everything to few experts.
  [abstract] (section 3 and appendix A read)
- **Ternovtsii, Bilak 2026.** "Geometric Routing Enables Causal Expert Control in Mixture of Experts". arXiv 2604.14434.
  76-84M models (8 layers, 1024 rank-1 experts, top-4, cosine routing, WikiText-103). Early layers route selectively (L0
  Gini 0.56, max routing probability 0.29; L7 Gini 0.29); syntax beats frequency as the routing organiser at every layer;
  77 grammar-specialist experts at L0 (e.g. plural auxiliaries "were", "are", "both"); single-expert knockouts: L0 is the
  most causally important layer (average KL 0.232). Relevance: causal single-expert effects at layer 0, but in a toy
  architecture. [read in full]
- **Lasy, Cai, Ayonrinde 2026.** "RouterInterp: Understanding Superposed Specialisation in Mixture of Experts Routing".
  ICML 2026; arXiv 2610.11775. gpt-oss-20b, OLMoE: experts specialise in disjoint unions of fine-grained SAE features;
  unigram-lookup explanation F1 0.278-0.315 across layers 4-20 (gpt-oss-20b). Relevance: no strong depth trend in
  token-identity explainability. [abstract] (sections 4-5 read)
- **Olson et al. 2025.** "Probing Semantic Routing in Large Mixture-of-Expert Models". Findings of EMNLP 2025; arXiv
  2502.10928. Large MoEs incl. Mixtral-8x7B / 8x22B: routing depends on word sense and semantic substitutions.
  Relevance: context dependence beyond token identity (middle layers). [abstract]
- **Zhou et al. 2026.** "Understanding Mixture-of-Experts Language Models Beyond Expert Boundaries". arXiv 2611.13975.
  Neuron-level domain sets; token identity explains part of cross-domain overlap (OLMoE cross-domain overlap 23.68 % ->
  48.24 % on shared token types). Relevance: token identity vs context at neuron level. [abstract] (appendix A.10 read)
- **Wang et al. 2026.** "The Illusion of Specialization: Unveiling the Domain-Invariant 'Standing Committee' in
  Mixture-of-Experts Models". arXiv 2601.03425. OLMoE, Qwen3-30B-A3B, DeepSeek-V2-Lite: a small expert coalition takes
  much routing mass, already in shallow layers (often 20-40 %). Relevance: early concentration of routing. [abstract]
- **Fan, Messmer, Jaggi 2024.** "Towards an Empirical Understanding of MoE Design Choices". arXiv 2402.13089 (ICLR 2024
  workshop [U]). Small models: token-level routing gains from more experts N, sequence-level from more active K; frozen
  routers about as good as learned. Relevance: the only controlled N / K ablation found; about loss, not specialisation. [read in full] (short paper)
- **Dai et al. 2024.** "DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models". ACL
  2024; arXiv 2401.06066. Knowledge hybridity / redundancy argument; fine-grained segmentation + shared experts; lower
  redundancy when top experts are masked; shared expert disabled: Pile loss 1.808 -> 2.414; first layer kept dense
  (slow load-balance convergence). Relevance: the design argument that few, coarse experts mix and duplicate knowledge; first-layer-dense design. [abstract] (sections 1, 4.5, 5.1.2 read)
- **Krajewski et al. 2024.** "Scaling Laws for Fine-Grained Mixture of Experts". arXiv 2402.07871 (ICML 2024 [U]).
  Granularity as a scaling variable. Relevance: granularity is a performance variable; no specialisation measure. [abstract]
- **Roller, Sukhbaatar, Szlam, Weston 2021.** "Hash Layers For Large Sparse Models". NeurIPS 2021 [U]; arXiv 2106.04426.
  Routing by a hash of the current token is competitive with learned routing. Relevance: token-identity routing is a sufficient design, so learned routers may settle near it. [abstract]
- **Komatsuzaki et al. 2023.** "Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints". ICLR 2023; arXiv
  2212.05055. Experts initialised as copies of the dense MLP. Relevance: why an upcycled layer-0 expert can hold the whole dense MLP0 function. [abstract]
- **Chaudhari, Nuer, Thorstenson 2025.** "Sparsity and Superposition in Mixture of Experts". NeurIPS 2025 Mechanistic
  Interpretability Workshop; arXiv 2510.23671. Toy MoEs: network sparsity governs superposition. Relevance: theory-side link between active / total ratio and monosemanticity. [abstract]
- **Chaudhari, Gulati, Hundia, Karra, Raval 2025.** "MoE Lens - An Expert Is All You Need". ICLR 2025 Workshop on Sparsity
  in LLMs; arXiv 2603.05806. DeepSeekMoE: the top-weighted expert approximates the 6-expert ensemble (cosine up to 0.95,
  perplexity +5 %). Relevance: one expert dominating a layer's output is common even at k = 6. [abstract]
- **Shabalin, Piotrowski 2026.** "Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in
  Disguise". arXiv 2610.24521. Appendix N: RelP graphs on Gemma 4 26B-A4B, 23 prompts: within-layer expert-influence Gini
  0.92 (0.62 if spread evenly), top routed expert always the majority of routed influence; shared expert large. Relevance: one expert per layer dominates RelP influence in a top-8 model (late layers, not layer 0). [abstract]
  (appendix N read)
- **Engmann, Medeiros Adriano, Giese 2026.** "From Observation to Intervention: A Causal Audit of Expert Importance in
  Mixture-of-Experts Models". arXiv 2606.10703. OLMoE-1B-7B-0924, Qwen1.5-MoE-A2.7B, DeepSeek-V2-Lite: no routing statistic
  predicts causal importance (Cohen's d < 0.23 over 60 metric-layer cells); early-layer redundancy; OLMoE residual
  displacement 0.0041 (layer 0) vs 0.1697 (layer 15) under single-expert ablation; Mixtral "remains open". Relevance: early-layer expert ablations are small (necessity), the counterpart to our swap (sufficiency). [abstract]
  (sections 3-4, appendix read)
- **Zhang, Liu, Cheng, Xu, Gao 2025.** "Diversifying the Expert Knowledge for Task-Agnostic Pruning in Sparse
  Mixture-of-Experts". arXiv 2407.09590 (Findings of ACL 2025 [U]). CKA of Mixtral-8x7B / 8x22B experts: first and last
  layers most redundant, first-layer experts 2-5 above 0.7; dropping expert pairs (MMLU): layer 0 65.84-67.30, layer-1
  pairs with expert 3 40.14-43.04. Relevance: layer-0 Mixtral experts dispensable for MMLU; L1E3 not. [abstract] (sections 3.3, B, C read)
- **Jaiswal et al. 2025.** "Finding Fantastic Experts in MoEs: A Unified Study for Expert Dropping Strategies and
  Observations". arXiv 2504.05586. Mixtral-8x7B: some single experts' removal has "an abrupt impact"; two experts in
  layers 1 and 2 with high gradient entropy. Relevance: further single-expert importance outliers in early Mixtral layers. [abstract] (section 2 and appendix figures read)
- **Zhou et al. 2025.** "Dropping Experts, Recombining Neurons: Retraining-Free Pruning for Sparse Mixture-of-Experts
  LLMs". arXiv 2509.10377. Mixtral-8x7B-Instruct: "In early layers (e.g., Layer 0), experts are highly distinct".
  Relevance: contradicts the similarity of Mixtral's layer-0 experts reported by Lo et al. and Zhang et al. [abstract] (appendix C.1 read)
- **Cui, Yao 2024.** "Rethinking LLM Language Adaptation: A Case Study on Chinese Mixtral". arXiv 2403.01851. Single-
  expert disabling in Chinese-Mixtral: lower-layer experts most important; L1E3 most important. Relevance: independent identification of L1E3, not L0E002. [abstract] (section 6 read)
- **Li, Wang, Zhou, Jiang, Liu, Hu 2025.** "Decoding Knowledge Attribution in Mixture-of-Experts: A Framework of
  Basic-Refinement Collaboration and Efficiency Analysis". ACL 2025 [U]; arXiv 2505.24593. Qwen1.5-MoE, OLMoE, Mixtral vs
  dense; "early layers screen experts"; Mixtral's layer-gain curve parallels Mistral's. Relevance: Mixtral behaves like its dense parent Mistral-7B (upcycling). [abstract]
- **Xu, Zhang, Zhao, Liu 2026.** "Understanding MoE Decisions Beyond Gradients". arXiv 2611.26075. Replacing one expert
  switches later selections that derivatives miss (Qwen3.6, Gemma 4). Relevance: routing channel (Qwen3's early site).
  [abstract]
- **Athmaram, Rao, Ma 2026.** "What MoE Routing Controls: Causal Interventions on Expert Trajectories". arXiv 2611.22120.
  Qwen3-30B-A3B path steering; concept effects concentrated in middle layers. Relevance: causal routing interventions, none at layer 0. [abstract]
- **Salomone, Gandhi, Asaria 2026.** "How Modular Is a Frontier Mixture-of-Experts? ...". arXiv 2606.25092. Command A+:
  pre-registered family ablations; 1/6 families a clean module. Relevance: expert modularity mostly dissolves under causal tests. [abstract]

### 2.2 Super experts, massive activations, sinks

- **Su et al. 2026.** "Unveiling Super Experts in Mixture-of-Experts Large Language Models". ICLR 2026; arXiv 2507.23279.
  Profiling by max down_proj output (P99.5 and > 0.1 x max): Qwen3-30B-A3B 3 of 6144 experts (L1E68, L2E92, L3E82), DeepSeek-
  V2-Lite L3E54 / L4E38, Mixtral-8x7B L1E3 (5600.0); pruning them: Qwen3 PPL 8.70 -> 59.86, Mixtral 3.84 -> 6.23, average
  accuracy -27.21 % (Mixtral), GSM8K 57.32 -> 24.34; random pruning ~0; same SEs in base and post-trained checkpoints and
  across domains; sink-token router scores concentrate on SEs; pruning removes the attention sinks (Dsink about 90 %).
  Relevance: the known special Mixtral expert (L1E3, first token), to be distinguished from L0E002. [read in full]
- **Sun, Chen, Kolter, Liu 2024.** "Massive Activations in Large Language Models". COLM 2024; arXiv 2402.17762.
  Mixtral-8x7B: dims 2070, 3398, up to about 7,000 (median about 0.3), at the start token, delimiters, "and", "of";
  Mistral-7B shares dim 2070; Mixtral-Instruct loses the "\n" massive activation; with `<s>` some move to `<s>`.
  Relevance: where Mixtral's massive activations sit (not at content nouns); Mixtral / Mistral shared dimension. [abstract] (sections 2, A read)
- **Yu, Wang, Shan, Reed, Wan 2024.** "The Super Weight in Large Language Models". arXiv 2411.07191. Dense models only.
  Relevance: dense counterpart of super experts; not MoE. [abstract]
- **An, Zhao, Yu, Tang, Wang 2025.** "Systematic Outliers in Large Language Models". ICLR 2025; arXiv 2502.06415. Dense
  models only. Relevance: dense outlier mechanism used by Su et al.; not MoE. [abstract]

### 2.3 Dense early MLPs, detokenisation, factual recall

- **McDougall, Conmy, Rushing, McGrath, Nanda 2023.** "Copy Suppression: Comprehensively Understanding an Attention Head".
  arXiv 2310.04625. Effective embedding MLP0(W_E) in GPT-2 Small; loss 3.047 vs 3.044 without W_E. Relevance: the extended-embedding reading of layer 0. [abstract] (appendix I
  read)
- **Lad, Lee, Gurnee, Tegmark 2024.** "The Remarkable Robustness of LLMs: Stages of Inference?". arXiv 2406.19384.
  First-layer deletion / swap catastrophic; first layer = extension of the embedding; models retain 72-95 % of top-1
  accuracy under layer deletions and swaps in general. Relevance: first layer = extension of the embedding across model families. [abstract] (sections 3-4.1 read)
- **Kaplan, Oren, Reif, Schwartz 2025.** "From Tokens to Words: On the Inner Lexicon of LLMs". ICLR 2025; arXiv
  2410.05864. Detokenisation "primarily takes place within the early and middle layers"; FFNs retrieve whole words.
  Relevance: early-layer detokenisation; our nouns are single tokens, so only the lexical part applies. [abstract]
- **Gurnee et al. 2023.** "Finding Neurons in a Haystack: Case Studies with Sparse Probing". TMLR 2023; arXiv 2305.01610.
  Early layers use sparse combinations of neurons (superposition) for detokenisation, e.g. compound words. Relevance: early-layer token-feature neurons in superposition. [abstract]
- **Gurnee et al. 2024.** "Universal Neurons in GPT2 Language Models". arXiv 2401.12181 (TMLR 2024 [U]). Unigram neurons
  mostly in the first two layers. Relevance: token-identity units concentrate in the first layers. [abstract] (section 4 read)
- **Feucht, Atkinson, Wallace, Bau 2024.** "Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs". arXiv
  2406.20086 (EMNLP 2024 [U]). Early-layer erasure at the last token of multi-token words (Llama-2-7b, Llama-3-8b).
  Relevance: early layers rewrite token identity into word identity. [abstract]
- **Nanda, Rajamanoharan, Kramár, Shah 2023.** "Fact Finding: Attempting to Reverse-Engineer Factual Recall on the Neuron
  Level (Post 1)". AI Alignment Forum, 23 Dec 2023. Pythia 2.8B: attention layers 0-1 assemble name tokens, MLPs 2-6 look
  up the sport, MLP 1 ablatable; early MLPs as a "multi-token embedding"; detokenisation in superposition. Relevance: early MLPs as multi-token embeddings in factual recall. [abstract]
  (post 1 read through a fetch summary with verbatim quotes)
- **Wang, Variengien, Conmy, Shlegeris, Steinhardt 2023.** "Interpretability in the Wild: a Circuit for Indirect Object
  Identification in GPT-2 Small". ICLR 2023 [U]; arXiv 2211.00593. Appendix J: MLP0 knockout reverses the logit difference.
  Relevance: MLP0 is necessary in a dense circuit. [abstract] (appendix J read)
- **Hanna, Liu, Variengien 2023.** "How does GPT-2 compute greater-than?". NeurIPS 2023; arXiv 2305.00586. MLP 0
  depends primarily on token embeddings. Relevance: MLP0 as a function of the token embedding. [abstract] (appendix B read)
- **Zhang, Nanda 2024.** "Towards Best Practices of Activation Patching in Language Models: Metrics and Methods". ICLR
  2024 [U]; arXiv 2309.16042. Footnote 1: MLP0's large effects in GPT-2 "regardless of the task". Relevance: large early-layer patching effects are expected and are about token identity. [abstract] (section 3 read)
- **Poonia, Jain 2025.** "Dissecting Persona-Driven Reasoning in Language Models via Activation Patching". arXiv
  2507.20936. Llama 3.2 1B Instruct: first-MLP patch at the identity token ≈ all positions. Relevance: a first-MLP patch at one token carrying a whole counterfactual in a dense model. [abstract] (section 4 read)
- **Meng, Bau, Andonian, Belinkov 2022.** "Locating and Editing Factual Associations in GPT". NeurIPS 2022 [U]; arXiv
  2202.05262. Early site at the last subject token; MLP AIE peak 6.6 %, attention 1.6 %, states 8.7 % at layer 15 (GPT-2
  XL). Relevance: the classic subject-token early site (mid-layer MLPs, not layer 0). [abstract] (section 2 read)
- **Geva, Bastings, Filippova, Globerson 2023.** "Dissecting Recall of Factual Associations in Auto-Regressive Language
  Models". EMNLP 2023 [U]; arXiv 2304.14767. Early MLP sublayers enrich the subject; zeroing them cuts attribute rate about
  88 % (MHSA < 30 %). Relevance: early MLPs enrich the subject representation. [abstract] (section 6.3 read)
- **Hase, Bansal, Kim, Ghandeharioun 2023.** "Does Localization Inform Editing?". NeurIPS 2023; arXiv 2301.04213.
  Cited by Zhang & Nanda for MLP0's influence; no explicit MLP0 statement found in the text. Relevance: localisation by patching need not predict editability. [abstract]

### 2.4 Subject-verb agreement and grammatical number

- **Lakretz et al. 2019.** "The emergence of number and syntax units in LSTM language models". NAACL 2019 [U]; arXiv
  1903.07435. Number units in an LSTM. Relevance: number is carried by very few units in an LSTM. [abstract]
- **Finlayson, Mueller, Gehrmann, Shieber, Linzen, Belinkov 2021.** "Causal Analysis of Syntactic Agreement Mechanisms in
  Neural Language Models". ACL-IJCNLP 2021 [U]; arXiv 2106.06087. GPT-2 family etc.: neuron indirect effects peak at layer 0 and in
  upper-middle layers for separated structures, rise with depth for simple / within-RC. Relevance: layer-0 number effects in dense SVA. [abstract] (sections 4-6 read)
- **Mueller, Xia, Linzen 2022.** "Causal Analysis of Syntactic Agreement Neurons in Multilingual Language Models". CoNLL
  2022 [U]; arXiv 2210.14328. XGLM, mBERT: two layer-wise effect patterns (separated vs adjacent). Relevance: SVA mechanisms differ between adjacent and separated subject-verb pairs. [abstract]
- **Lasri, Pimentel, Lenci, Poibeau, Cotterell 2022.** "Probing for the Usage of Grammatical Number". ACL 2022 [U]; arXiv
  2204.08831. BERT uses a linear number encoding, separate for nouns and verbs. Relevance: number in nouns is a used, linear feature. [abstract]
- **Hao, Linzen 2023.** "Verb Conjugation in Transformers Is Determined by Linear Encodings of Subject Number". Findings
  of EMNLP 2023 [U]; arXiv 2310.15151. BERT: number encoded at the subject position at the first layer. Relevance: number at the subject position at the first layer. [abstract]
- **Ferrando, Costa-jussà 2024.** "On the Similarity of Circuits across Languages: a Case Study on the Subject-verb
  Agreement Task". Findings of EMNLP 2024 [U]; arXiv 2410.06496. Gemma 2B: early-layer residual at the subject flips the
  verb; L13H7 moves number; MLP13 neurons read it. Relevance: the dense analogue of our two SVA sites (early subject, late reader). [abstract] (sections 3-4 read)
- **Marks, Rager, Michaud, Belinkov, Bau, Mueller 2025.** "Sparse Feature Circuits: Discovering and Editing Interpretable
  Causal Graphs in Language Models". ICLR 2025; arXiv 2403.19647. Pythia-70M / Gemma-2-2B SVA circuits: noun-number
  detectors in embeddings and early MLPs; attribution patching underestimates the layer-0 MLP (Appendix H). Relevance: noun-number detectors in layer 0 and AtP's underestimate there. [abstract]
  (sections 2-3, C.1, H read)
- **Arora, Wu, Steinhardt, Schwettmann 2026.** "Language Model Circuits Are Sparse in the Neuron Basis". arXiv 2601.22594
  (ICML 2026 [U]). Llama-3.1-8B SVA and capital circuits; layer-0 neurons in the Texas circuit. Relevance: the RelP paper; layer-0 neurons appear in its circuits. [abstract] (sections 4-5,
  H read)
- **Brinkmann, Wendler, Bartelt, Mueller 2025.** "Large Language Models Share Representations of Latent Grammatical
  Concepts Across Typologically Diverse Languages". arXiv 2501.06346 (NAACL 2025 [U]). Number features shared across
  languages (Llama-3-8B, Aya-23-8B SAEs). Relevance: grammatical number is a shared abstract feature. [abstract]
- **Africa 2025.** "Identifying a Circuit for Verb Conjugation in GPT-2". arXiv 2506.22105. GPT-2 Small; layer 0 heads 4
  and 8 involved. Relevance: layer-0 components in a dense agreement circuit. [abstract]

### 2.5 Cited without being opened

- Heimersheim, Nanda 2024, "How to use and interpret activation patching", arXiv 2404.15255 (AND / OR structures,
  sufficiency vs necessity) [unverified; from the plan's seed scan, marked [V] there].
- Linzen, Dupoux, Goldberg 2016, "Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies", TACL; Warstadt et
  al. 2020, "BLiMP", TACL (candidate noun sources for check (b)) [unverified].

---

## 3. What our results add to, or contradict in, this literature

Adds:
1. **First causal, per-expert evidence at layer 0 of a production MoE.** Prior claims about early experts are routing
   statistics (Mixtral paper, OpenMoE, Antoine et al., Herbst et al., Bandarkar et al.) or ablations scored on aggregate
   metrics (Zhang et al., Cui & Yao, Engmann et al.); the only per-expert causal evidence at layer 0 is in a 76-84M toy
   model (Ternovtsii & Bilak). Our swap shows one layer-0 expert carrying >= 90 % of a token-level
   counterfactual (Mixtral-8x7B L0E002 on SVA), replicated outside our engines, with the embedding, layer-0 attention and
   the co-routed expert each <= 0.03.
2. **A second Mixtral expert of special status, distinct from the known one.** The literature's dominant Mixtral expert is
   L1E3 at the first / sink token (Su et al., Cui & Yao, Zhang et al.). L0E002 works at content nouns. The two should be
   reported side by side to avoid confusion.
3. **The extended-embedding view carried over to MoEs, with a twist.** Dense papers say the first MLP acts as an extended
   embedding (McDougall et al., Lad et al.); we show that in Mixtral this function for a token class can live in a single
   routed expert, while the raw embedding contributes almost nothing to the number difference.
4. **The concentration depends on whether routing changes with the feature, not on top-k alone.** Same top-2 of 8 in
   Mixtral-8x22B gives a split effect because the second slot follows number; Qwen3-30B-A3B (top-8 of 128) carries the
   early site through later routing; OLMoE has none. No paper relates routing invariance under a counterfactual to the
   concentration of its effect.
5. **A quantitative dense baseline** for the share of an SVA difference carried by MLP0 (Qwen3-4B 10.4 of 10.5 logits;
   Mistral-7B 0.6-4.6 of 6.3-10.0), which the dense literature only states qualitatively.
6. **A cost for first-order attribution in MoEs at a site the dense literature already flags** (Marks et al. Appendix H):
   RelP gives 1-2 % of the L0E002 effect; IG over the inputs recovers it (Phase 9).

Sits in tension with (none is a direct contradiction):
- OpenMoE's statement that Mixtral lacks token-ID specialisation, and OLMoE's finding that vocabulary specialisation is
  higher in later layers: our layer-0 SVA routing is token-class-like. The papers average over all tokens or study other
  layers; a layer-0 vocabulary-specialisation curve for Mixtral (OLMoE Fig. 31 has one; values not readable from the PDF
  text) would settle it.
- Pruning results that find Mixtral's layer-0 experts dispensable (Zhang et al.) or redundant (Lo et al.; Zhang et al.'s
  CKA) vs Zhou et al.'s "highly distinct" layer-0 experts: our swap is about sufficiency; necessity is untested (check e).
- Herbst et al.'s view that Mixtral (NA/N = 0.25) is the least monosemantic MoE: a single Mixtral expert being the sole
  carrier of number at layer 0 is a crisp, modular role in the least sparse model.

---

## 4. BibTeX

```bibtex
@inproceedings{herbst2026expert,
  title     = {The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level},
  author    = {Herbst, Jeremy and Wermter, Stefan and Lee, Jae Hee},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2604.02178},
  archivePrefix = {arXiv}
}
@article{jiang2024mixtral,
  title   = {Mixtral of Experts},
  author  = {Jiang, Albert Q. and Sablayrolles, Alexandre and Roux, Antoine and Mensch, Arthur and Savary, Blanche and Bamford, Chris and Chaplot, Devendra Singh and de las Casas, Diego and Hanna, Emma Bou and Bressand, Florian and others},
  journal = {arXiv preprint arXiv:2401.04088},
  year    = {2024}
}
@inproceedings{lo2025closer,
  title     = {A Closer Look into Mixture-of-Experts in Large Language Models},
  author    = {Lo, Ka Man and Huang, Zeyu and Qiu, Zihan and Wang, Zili and Fu, Jie},
  booktitle = {Findings of the Association for Computational Linguistics: NAACL 2025},
  year      = {2025},
  eprint    = {2406.18219},
  archivePrefix = {arXiv}
}
@inproceedings{xue2024openmoe,
  title     = {OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models},
  author    = {Xue, Fuzhao and Zheng, Zian and Fu, Yao and Ni, Jinjie and Zheng, Zangwei and Zhou, Wangchunshu and You, Yang},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2024},
  eprint    = {2402.01739},
  archivePrefix = {arXiv}
}
@inproceedings{muennighoff2025olmoe,
  title     = {OLMoE: Open Mixture-of-Experts Language Models},
  author    = {Muennighoff, Niklas and Soldaini, Luca and Groeneveld, Dirk and Lo, Kyle and Morrison, Jacob and Min, Sewon and Shi, Weijia and Walsh, Pete and Tafjord, Oyvind and Lambert, Nathan and others},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2409.02060},
  archivePrefix = {arXiv}
}
@article{zoph2022stmoe,
  title   = {ST-MoE: Designing Stable and Transferable Sparse Expert Models},
  author  = {Zoph, Barret and Bello, Irwan and Kumar, Sameer and Du, Nan and Huang, Yanping and Dean, Jeff and others},
  journal = {arXiv preprint arXiv:2202.08906},
  year    = {2022}
}
@inproceedings{antoine2025pos,
  title     = {Part-Of-Speech Sensitivity of Routers in Mixture of Experts Models},
  author    = {Antoine, Elie and B{\'e}chet, Fr{\'e}d{\'e}ric and Langlais, Philippe},
  booktitle = {Proceedings of the 31st International Conference on Computational Linguistics (COLING)},
  pages     = {6467--6474},
  year      = {2025},
  eprint    = {2412.16971},
  archivePrefix = {arXiv}
}
@inproceedings{bandarkar2026multilingual,
  title     = {Multilingual Routing in Mixture-of-Experts},
  author    = {Bandarkar, Lucas and Yang, Chenyuan and Fayyaz, Mohsen and Hu, Junlin and Peng, Nanyun},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2510.04694},
  archivePrefix = {arXiv}
}
@article{ternovtsii2026geometric,
  title   = {Geometric Routing Enables Causal Expert Control in Mixture of Experts},
  author  = {Ternovtsii, Ivan and Bilak, Yurii},
  journal = {arXiv preprint arXiv:2604.14434},
  year    = {2026}
}
@inproceedings{lasy2026routerinterp,
  title     = {RouterInterp: Understanding Superposed Specialisation in Mixture of Experts Routing},
  author    = {Lasy, Ilya and Cai, Nora Yinuo and Ayonrinde, Kola},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
  eprint    = {2610.11775},
  archivePrefix = {arXiv}
}
@inproceedings{olson2025semantic,
  title     = {Probing Semantic Routing in Large Mixture-of-Expert Models},
  author    = {Olson, Matthew Lyle and Ratzlaff, Neale and Hinck, Musashi and Luo, Man and Yu, Sungduk and Xue, Chendi and Lal, Vasudev},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2025},
  year      = {2025},
  eprint    = {2502.10928},
  archivePrefix = {arXiv}
}
@article{zhou2026beyond,
  title   = {Understanding Mixture-of-Experts Language Models Beyond Expert Boundaries},
  author  = {Zhou, Zhenhong and Zheng, Mao and Song, Mingyang and Li, Qiankun and Wang, Kun and Fang, Junfeng},
  journal = {arXiv preprint arXiv:2611.13975},
  year    = {2026}
}
@article{wang2026illusion,
  title   = {The Illusion of Specialization: Unveiling the Domain-Invariant ``Standing Committee'' in Mixture-of-Experts Models},
  author  = {Wang, Yan and Xu, Yitao and Shen, Nanhan and Su, Jinyan and Huang, Jimin and Zhu, Zining},
  journal = {arXiv preprint arXiv:2601.03425},
  year    = {2026}
}
@article{fan2024empirical,
  title   = {Towards an Empirical Understanding of MoE Design Choices},
  author  = {Fan, Dongyang and Messmer, Bettina and Jaggi, Martin},
  journal = {arXiv preprint arXiv:2402.13089},
  year    = {2024}
}
@inproceedings{dai2024deepseekmoe,
  title     = {DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models},
  author    = {Dai, Damai and Deng, Chengqi and Zhao, Chenggang and Xu, R. X. and Gao, Huazuo and Chen, Deli and Li, Jiashi and Zeng, Wangding and Yu, Xingkai and Wu, Y. and others},
  booktitle = {Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages     = {1280--1297},
  year      = {2024},
  eprint    = {2401.06066},
  archivePrefix = {arXiv}
}
@article{krajewski2024scaling,
  title   = {Scaling Laws for Fine-Grained Mixture of Experts},
  author  = {Krajewski, Jakub and Ludziejewski, Jan and Adamczewski, Kamil and Pi{\'o}ro, Maciej and Krutul, Micha{\l} and Antoniak, Szymon and Ciebiera, Kamil and Kr{\'o}l, Krystian and Odrzyg{\'o}{\'z}d{\'z}, Tomasz and Sankowski, Piotr and Cygan, Marek and Jaszczur, Sebastian},
  journal = {arXiv preprint arXiv:2402.07871},
  year    = {2024}
}
@article{roller2021hash,
  title   = {Hash Layers For Large Sparse Models},
  author  = {Roller, Stephen and Sukhbaatar, Sainbayar and Szlam, Arthur and Weston, Jason},
  journal = {arXiv preprint arXiv:2106.04426},
  year    = {2021}
}
@inproceedings{komatsuzaki2023upcycling,
  title     = {Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints},
  author    = {Komatsuzaki, Aran and Puigcerver, Joan and Lee-Thorp, James and Riquelme, Carlos and Mustafa, Basil and Ainslie, Joshua and Tay, Yi and Dehghani, Mostafa and Houlsby, Neil},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  eprint    = {2212.05055},
  archivePrefix = {arXiv}
}
@inproceedings{chaudhari2025superposition,
  title     = {Sparsity and Superposition in Mixture of Experts},
  author    = {Chaudhari, Marmik and Nuer, Jeremi and Thorstenson, Rome},
  booktitle = {Mechanistic Interpretability Workshop at NeurIPS},
  year      = {2025},
  eprint    = {2510.23671},
  archivePrefix = {arXiv}
}
@inproceedings{chaudhari2025moelens,
  title     = {MoE Lens -- An Expert Is All You Need},
  author    = {Chaudhari, Marmik and Gulati, Idhant and Hundia, Nishkal and Karra, Pranav and Raval, Shivam},
  booktitle = {ICLR 2025 Workshop on Sparsity in LLMs (SLLM)},
  year      = {2025},
  eprint    = {2603.05806},
  archivePrefix = {arXiv}
}
@article{shabalin2026sparsified,
  title   = {Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise},
  author  = {Shabalin, Stepan and Piotrowski, Mateusz},
  journal = {arXiv preprint arXiv:2610.24521},
  year    = {2026}
}
@article{engmann2026observation,
  title   = {From Observation to Intervention: A Causal Audit of Expert Importance in Mixture-of-Experts Models},
  author  = {Engmann, Leonard and Medeiros Adriano, Christian and Giese, Holger},
  journal = {arXiv preprint arXiv:2606.10703},
  year    = {2026}
}
@article{zhang2025diversifying,
  title   = {Diversifying the Expert Knowledge for Task-Agnostic Pruning in Sparse Mixture-of-Experts},
  author  = {Zhang, Zeliang and Liu, Xiaodong and Cheng, Hao and Xu, Chenliang and Gao, Jianfeng},
  journal = {arXiv preprint arXiv:2407.09590},
  year    = {2025}
}
@article{jaiswal2025fantastic,
  title   = {Finding Fantastic Experts in MoEs: A Unified Study for Expert Dropping Strategies and Observations},
  author  = {Jaiswal, Ajay and Wang, Jianyu and Li, Yixiao and Li, Pingzhi and Chen, Tianlong and Wang, Zhangyang and Wang, Chong and Pang, Ruoming and Du, Xianzhi},
  journal = {arXiv preprint arXiv:2504.05586},
  year    = {2025}
}
@article{zhou2025dropping,
  title   = {Dropping Experts, Recombining Neurons: Retraining-Free Pruning for Sparse Mixture-of-Experts LLMs},
  author  = {Zhou, Yixiao and Zhao, Ziyu and Cheng, Dongzhou and Wu, Zhiliang and Gui, Jie and Yang, Yi and Wu, Fei and Cheng, Yu and Fan, Hehe},
  journal = {arXiv preprint arXiv:2509.10377},
  year    = {2025}
}
@article{cui2024chinesemixtral,
  title   = {Rethinking LLM Language Adaptation: A Case Study on Chinese Mixtral},
  author  = {Cui, Yiming and Yao, Xin},
  journal = {arXiv preprint arXiv:2403.01851},
  year    = {2024}
}
@article{li2025decoding,
  title   = {Decoding Knowledge Attribution in Mixture-of-Experts: A Framework of Basic-Refinement Collaboration and Efficiency Analysis},
  author  = {Li, Junzhuo and Wang, Bo and Zhou, Xiuze and Jiang, Peijie and Liu, Jia and Hu, Xuming},
  journal = {arXiv preprint arXiv:2505.24593},
  year    = {2025}
}
@article{xu2026beyond,
  title   = {Understanding MoE Decisions Beyond Gradients},
  author  = {Xu, Zhen and Zhang, Zitao and Zhao, Kevin and Liu, Xuefeng},
  journal = {arXiv preprint arXiv:2611.26075},
  year    = {2026}
}
@article{athmaram2026routing,
  title   = {What MoE Routing Controls: Causal Interventions on Expert Trajectories},
  author  = {Athmaram, Mukund and Rao, Manoj and Ma, Liang},
  journal = {arXiv preprint arXiv:2611.22120},
  year    = {2026}
}
@article{salomone2026modular,
  title   = {How Modular Is a Frontier Mixture-of-Experts? A Pre-registered Causal Test in Which Apparent Expert Modularity Mostly Dissolves},
  author  = {Salomone, Tony and Gandhi, Deep and Asaria, Ali},
  journal = {arXiv preprint arXiv:2606.25092},
  year    = {2026}
}
@inproceedings{su2026superexperts,
  title     = {Unveiling Super Experts in Mixture-of-Experts Large Language Models},
  author    = {Su, Zunhai and Li, Qingyuan and Zhang, Hao and Ye, Weihao and Xue, Qibo and Qian, Yulei and Xie, Yuchen and Wong, Ngai and Yuan, Kehong},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2507.23279},
  archivePrefix = {arXiv}
}
@inproceedings{sun2024massive,
  title     = {Massive Activations in Large Language Models},
  author    = {Sun, Mingjie and Chen, Xinlei and Kolter, J. Zico and Liu, Zhuang},
  booktitle = {Conference on Language Modeling (COLM)},
  year      = {2024},
  eprint    = {2402.17762},
  archivePrefix = {arXiv}
}
@article{yu2024superweight,
  title   = {The Super Weight in Large Language Models},
  author  = {Yu, Mengxia and Wang, De and Shan, Qi and Reed, Colorado J. and Wan, Alvin},
  journal = {arXiv preprint arXiv:2411.07191},
  year    = {2024}
}
@inproceedings{an2025systematic,
  title     = {Systematic Outliers in Large Language Models},
  author    = {An, Yongqi and Zhao, Xu and Yu, Tao and Tang, Ming and Wang, Jinqiao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2502.06415},
  archivePrefix = {arXiv}
}
@article{mcdougall2023copy,
  title   = {Copy Suppression: Comprehensively Understanding an Attention Head},
  author  = {McDougall, Callum and Conmy, Arthur and Rushing, Cody and McGrath, Thomas and Nanda, Neel},
  journal = {arXiv preprint arXiv:2310.04625},
  year    = {2023}
}
@article{lad2024stages,
  title   = {The Remarkable Robustness of LLMs: Stages of Inference?},
  author  = {Lad, Vedang and Lee, Jin Hwa and Gurnee, Wes and Tegmark, Max},
  journal = {arXiv preprint arXiv:2406.19384},
  year    = {2024}
}
@inproceedings{kaplan2025tokens,
  title     = {From Tokens to Words: On the Inner Lexicon of LLMs},
  author    = {Kaplan, Guy and Oren, Matanel and Reif, Yuval and Schwartz, Roy},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2410.05864},
  archivePrefix = {arXiv}
}
@article{gurnee2023haystack,
  title   = {Finding Neurons in a Haystack: Case Studies with Sparse Probing},
  author  = {Gurnee, Wes and Nanda, Neel and Pauly, Matthew and Harvey, Katherine and Troitskii, Dmitrii and Bertsimas, Dimitris},
  journal = {Transactions on Machine Learning Research},
  year    = {2023},
  eprint  = {2305.01610},
  archivePrefix = {arXiv}
}
@article{gurnee2024universal,
  title   = {Universal Neurons in GPT2 Language Models},
  author  = {Gurnee, Wes and Horsley, Theo and Guo, Zifan Carl and Kheirkhah, Tara Rezaei and Sun, Qinyi and Hathaway, Will and Nanda, Neel and Bertsimas, Dimitris},
  journal = {arXiv preprint arXiv:2401.12181},
  year    = {2024}
}
@article{feucht2024erasure,
  title   = {Token Erasure as a Footprint of Implicit Vocabulary Items in LLMs},
  author  = {Feucht, Sheridan and Atkinson, David and Wallace, Byron C. and Bau, David},
  journal = {arXiv preprint arXiv:2406.20086},
  year    = {2024}
}
@misc{nanda2023factfinding,
  title        = {Fact Finding: Attempting to Reverse-Engineer Factual Recall on the Neuron Level (Post 1)},
  author       = {Nanda, Neel and Rajamanoharan, Senthooran and Kram{\'a}r, J{\'a}nos and Shah, Rohin},
  howpublished = {AI Alignment Forum, \url{https://www.alignmentforum.org/posts/iGuwZTHWb6DFY3sKB}},
  year         = {2023}
}
@inproceedings{wang2023ioi,
  title     = {Interpretability in the Wild: a Circuit for Indirect Object Identification in {GPT}-2 Small},
  author    = {Wang, Kevin and Variengien, Alexandre and Conmy, Arthur and Shlegeris, Buck and Steinhardt, Jacob},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  eprint    = {2211.00593},
  archivePrefix = {arXiv}
}
@inproceedings{hanna2023greaterthan,
  title     = {How does {GPT}-2 compute greater-than?: Interpreting mathematical abilities in a pre-trained language model},
  author    = {Hanna, Michael and Liu, Ollie and Variengien, Alexandre},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023},
  eprint    = {2305.00586},
  archivePrefix = {arXiv}
}
@inproceedings{zhang2024patching,
  title     = {Towards Best Practices of Activation Patching in Language Models: Metrics and Methods},
  author    = {Zhang, Fred and Nanda, Neel},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2024},
  eprint    = {2309.16042},
  archivePrefix = {arXiv}
}
@article{poonia2025persona,
  title   = {Dissecting Persona-Driven Reasoning in Language Models via Activation Patching},
  author  = {Poonia, Ansh and Jain, Maeghal},
  journal = {arXiv preprint arXiv:2507.20936},
  year    = {2025}
}
@inproceedings{meng2022rome,
  title     = {Locating and Editing Factual Associations in {GPT}},
  author    = {Meng, Kevin and Bau, David and Andonian, Alex and Belinkov, Yonatan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2022},
  eprint    = {2202.05262},
  archivePrefix = {arXiv}
}
@inproceedings{geva2023dissecting,
  title     = {Dissecting Recall of Factual Associations in Auto-Regressive Language Models},
  author    = {Geva, Mor and Bastings, Jasmijn and Filippova, Katja and Globerson, Amir},
  booktitle = {Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  year      = {2023},
  eprint    = {2304.14767},
  archivePrefix = {arXiv}
}
@inproceedings{hase2023localization,
  title     = {Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models},
  author    = {Hase, Peter and Bansal, Mohit and Kim, Been and Ghandeharioun, Asma},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2023},
  eprint    = {2301.04213},
  archivePrefix = {arXiv}
}
@inproceedings{lakretz2019number,
  title     = {The emergence of number and syntax units in {LSTM} language models},
  author    = {Lakretz, Yair and Kruszewski, German and Desbordes, Theo and Hupkes, Dieuwke and Dehaene, Stanislas and Baroni, Marco},
  booktitle = {Proceedings of NAACL-HLT},
  year      = {2019},
  eprint    = {1903.07435},
  archivePrefix = {arXiv}
}
@inproceedings{finlayson2021causal,
  title     = {Causal Analysis of Syntactic Agreement Mechanisms in Neural Language Models},
  author    = {Finlayson, Matthew and Mueller, Aaron and Gehrmann, Sebastian and Shieber, Stuart and Linzen, Tal and Belinkov, Yonatan},
  booktitle = {Proceedings of ACL-IJCNLP},
  year      = {2021},
  eprint    = {2106.06087},
  archivePrefix = {arXiv}
}
@inproceedings{mueller2022multilingual,
  title     = {Causal Analysis of Syntactic Agreement Neurons in Multilingual Language Models},
  author    = {Mueller, Aaron and Xia, Yu and Linzen, Tal},
  booktitle = {Proceedings of CoNLL},
  year      = {2022},
  eprint    = {2210.14328},
  archivePrefix = {arXiv}
}
@inproceedings{lasri2022probing,
  title     = {Probing for the Usage of Grammatical Number},
  author    = {Lasri, Karim and Pimentel, Tiago and Lenci, Alessandro and Poibeau, Thierry and Cotterell, Ryan},
  booktitle = {Proceedings of ACL},
  year      = {2022},
  eprint    = {2204.08831},
  archivePrefix = {arXiv}
}
@inproceedings{hao2023verb,
  title     = {Verb Conjugation in Transformers Is Determined by Linear Encodings of Subject Number},
  author    = {Hao, Sophie and Linzen, Tal},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2023},
  year      = {2023},
  eprint    = {2310.15151},
  archivePrefix = {arXiv}
}
@inproceedings{ferrando2024similarity,
  title     = {On the Similarity of Circuits across Languages: a Case Study on the Subject-verb Agreement Task},
  author    = {Ferrando, Javier and Costa-juss{\`a}, Marta R.},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2024},
  year      = {2024},
  eprint    = {2410.06496},
  archivePrefix = {arXiv}
}
@inproceedings{marks2025sparse,
  title     = {Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models},
  author    = {Marks, Samuel and Rager, Can and Michaud, Eric J. and Belinkov, Yonatan and Bau, David and Mueller, Aaron},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2403.19647},
  archivePrefix = {arXiv}
}
@article{arora2026neuron,
  title   = {Language Model Circuits Are Sparse in the Neuron Basis},
  author  = {Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  journal = {arXiv preprint arXiv:2601.22594},
  year    = {2026}
}
@article{brinkmann2025grammatical,
  title   = {Large Language Models Share Representations of Latent Grammatical Concepts Across Typologically Diverse Languages},
  author  = {Brinkmann, Jannik and Wendler, Chris and Bartelt, Christian and Mueller, Aaron},
  journal = {arXiv preprint arXiv:2501.06346},
  year    = {2025}
}
@article{africa2025verb,
  title   = {Identifying a Circuit for Verb Conjugation in {GPT}-2},
  author  = {Africa, David Demitri},
  journal = {arXiv preprint arXiv:2506.22105},
  year    = {2025}
}
@article{heimersheim2024patching,
  title   = {How to use and interpret activation patching},
  author  = {Heimersheim, Stefan and Nanda, Neel},
  journal = {arXiv preprint arXiv:2404.15255},
  year    = {2024}
}
@article{linzen2016assessing,
  title   = {Assessing the Ability of {LSTMs} to Learn Syntax-Sensitive Dependencies},
  author  = {Linzen, Tal and Dupoux, Emmanuel and Goldberg, Yoav},
  journal = {Transactions of the Association for Computational Linguistics},
  year    = {2016}
}
@article{chowdhury2024provably,
  title   = {A Provably Effective Method for Pruning Experts in Fine-tuned Sparse Mixture-of-Experts},
  author  = {Chowdhury, Mohammed Nowaz Rabbani and Wang, Meng and El Maghraoui, Kaoutar and Wang, Naigang and Chen, Pin-Yu and Carothers, Christopher},
  journal = {arXiv preprint arXiv:2405.16646},
  year    = {2024}
}
@article{warstadt2020blimp,
  title   = {{BLiMP}: The Benchmark of Linguistic Minimal Pairs for English},
  author  = {Warstadt, Alex and Parrish, Alicia and Liu, Haokun and Mohananey, Anhad and Peng, Wei and Wang, Sheng-Fu and Bowman, Samuel R.},
  journal = {Transactions of the Association for Computational Linguistics},
  year    = {2020}
}
```

---

## 5. Gaps

In the literature:
- No causal, per-expert study of layer-0 (or any first-layer) experts in a production MoE; no SVA or other morphosyntactic
  circuit study in any MoE model.
- No paper varies top-k or granularity and measures how concentrated a patching effect is in one expert; the top-k /
  specialisation link is observational (probes, routing statistics) or from toy models.
- The upcycling of Mixtral from Mistral-7B is inferred (weight similarity, shared massive-activation dimension, our L20
  neuron match), never confirmed by Mistral AI; no one has compared Mixtral's layer-0 experts with Mistral-7B's MLP0.
- Conflicting observational claims on Mixtral's layer-0 experts (redundant / similar vs highly distinct) and on whether
  early layers are more token-identity-driven (Mixtral paper, Antoine et al. vs OLMoE, OpenMoE, RouterInterp).
- No reported fraction of an SVA or factual-recall difference carried by a dense model's MLP0 alone.

In this review:
- Read in full: Herbst et al., Su et al., Ternovtsii & Bilak, Fan et al.; the rest from targeted sections (marked). Not
  opened: Heimersheim & Nanda, Linzen et al., BLiMP, the attention-sink survey arXiv 2604.10098 (download failed),
  Lu et al. 2402.14800 and Huang et al. 2403.07652 (top-p routing), Chowdhury et al. 2405.16646, Phi-3.5-MoE / GRIN-MoE
  technical reports (training origin, router).
- OLMoE's Mixtral vocabulary-specialisation-by-layer figure (Fig. 31) could not be read numerically from the PDF text.
- Semantic Scholar forward citations were checked for Su et al., Herbst et al., Lo et al. and OpenMoE only (rate limit);
  citations of Antoine et al. and Ternovtsii & Bilak were not checked.
- Llama 4 routing details (top-1 + shared) and several model origins (Phi-3.5-MoE from scratch, MiniCPM-MoE) are [U].
