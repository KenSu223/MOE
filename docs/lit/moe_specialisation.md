# Expert specialisation and routing behaviour in MoE language models: literature review

Phase 10, literature topic L3 "expert specialisation and routing in MoE LLMs" (`docs/relp_moe_phase10_plan.md`, section 5). Written 2026-11-23/24 by the literature sub-agent for
this topic. Scope: what the 2021-2026 literature says about what MoE experts and routers specialise in, which of those claims rest
on interventions and which only on routing statistics, whether routing frequency / router weight predicts causal importance,
how robust MoEs are to expert knockout, and what is known about upcycled and shared experts. Companion files by other agents:
`docs/lit/early_experts.md` (layer-0 / early experts, super experts, sinks: read it for the Mixtral layer-0 question; this file
does not repeat it), `docs/lit/moe_attribution_novelty.md` (attribution on MoEs, novelty), `docs/lit/ig_methods.md`,
`docs/lit/relp_rules.md`.

**Status:** complete (2026-11-24). Section 1.2 (behaviours to test causally) was written first for agent p10-gran.

**Method.** arXiv listing / full-text API searches (about 40 queries), Semantic Scholar citation lists in both directions for 12
seed papers (Engmann et al., Li et al., SteerMoE, Lo et al., Olson et al., Bandarkar et al., Super Experts, Lu et al., the POS
study, OpenMoE, the Myth paper, Sparsity and Superposition), web search for blogs / model cards / venues, and full-text reading of
about 100 papers (arXiv HTML or PDF converted to text; each read by this agent or by one of seven reading sub-agents that
returned verbatim quotes for every number). Marks: **[read in full]** = the main text (and the appendices that hold the cited numbers)
was read; **[sections]** = the relevant sections of a long report were read (stated which); **[abstract]** = abstract / metadata
only; **[unverified]** = known only from a secondary citation. Numbers are quoted only where the source was opened; numbers that
come from a secondary source are marked as such. Expert names follow our convention L<layer>E<expert>, zero-based unless a paper
says otherwise.

---

## 0. Summary

- **What the routing literature says.** Early (and last) MoE layers route by token identity and surface form (OpenMoE, Mixtral,
  ST-MoE, the POS study, the Myth paper); middle layers route more by context, word sense and language-independent function
  (Olson et al., Bandarkar et al., Polysemantic Experts / Monosemantic Paths); late layers carry output-vocabulary and
  "predicts X" experts (OLMoE, Herbst et al.). Domain-level specialisation is weak in coarse models (Mixtral: "no obvious
  patterns ... based on the topic") and stronger in fine-grained models trained from scratch with global or no load balancing
  (OLMoE, DeepSeek-V3, Qwen's global-batch loss), but several 2026 papers argue that most routing mass goes to a domain-invariant
  "standing committee" and that apparent specialisation is a geometric effect of the hidden states.
- **Causal evidence** exists for language (masking early / late language-exclusive experts; Arabic family in Command A+),
  safety / refusal (SteerMoE, SAFEx, Lobotomy, MoTE), reasoning effort (RICE), faithfulness (SteerMoE, Router Lens), factual
  knowledge (cross-lingual expert deactivation; Lu et al.'s expert patching), output format (path steering), and for
  super experts at the first-token sink. **Token identity, part of speech, syntax, word sense and position have only routing
  statistics.** Five behaviours that our pair-based tools can test are proposed in section 1.2.2.
- **Routing frequency does not predict causal importance** at the token level (Engmann et al.: 0 of 60 metric-layer cells;
  per-token routing weight only at OLMoE's last layer), frequency is the worst or worse-than-random pruning criterion in Mixtral
  (Lu et al.; Kapusuzoglu et al.), and gradient-based selection beats frequency for safety experts in 24 of 25 conditions.
  Contrastive frequency (difference between two prompt sets) does work as a steering selector (SteerMoE), and the product of
  gate value and output norm (REAP) works for pruning.
- **Knockout robustness:** single-expert or small-set removals cost little in every model family (OLMoE's tested layers between 0 and 9
  tolerate removing 7 of 8 active experts; Qwen3-30B-A3B keeps its 11-task average at k = 7 of 8); exceptions are super experts (3 of
  6,144 break Qwen3-30B-A3B), language-exclusive experts and, in OLMoE, the last layer. The literature disagrees on whether
  Mixtral or fine-grained models are more robust; the disagreement is about the unit (one expert of 8 per layer vs one of 128).
- **Upcycling:** Mixtral's experts are about 0.6 cosine-similar to Mistral-7B's FFN and 0.2-0.4 to each other (Lo et al.), and
  Mixtral experts keep a shared neuron order between experts (Kendall tau 0.75); nobody has matched experts to the dense parent
  neuron for neuron or checked that the parent's task neurons stay the experts' task neurons, which our Phase 6 result does.
  Mistral AI has never said Mixtral was upcycled.
- **What our results add:** causal (patching) evidence for task-family experts that routing statistics call unspecialised (Mixtral),
  experts that write against the answer (not reported anywhere), a layer-0 token-type expert carrying a whole behaviour (not
  reported), knockout dissociations at single-expert level, and the neuron-level correspondence of an upcycled MoE with its parent.

---

## 1. Answers

### 1.1 Q1. Studies of expert specialisation and routing in MoE LLMs, 2021-2026

The per-paper details (models, behaviour, method, observational or causal, finding with numbers, reading status) are in the
tables of section 2; this section organises them by model family and says what is known about each. "O" = observational
(routing statistics, probing, weight similarity, DLA), "C" = causal (an intervention on experts or routing with an output
measurement).

**Switch / GShard era (2021-2022).** Analyses sit in the follow-up papers, not in Switch or GShard themselves:
- ST-MoE [zoph2022stmoe] (O): encoder experts specialise by token class ("at each layer, at least one expert specializes in
  sentinel tokens"; others in punctuation, verbs, proper names, counting); "we also do not observe meaningful specialization
  (semantics or syntax) in decoder experts"; "we find no evidence of language specialization". Sentinel routing entropy in the
  encoder 1.2-2.2 against uniform 3.5, in the decoder 3.4.
- Hash layers [roller2021hash] (abstract): routing by a fixed hash of the current token is competitive with learned routing,
  the earliest indication that token identity carries most of what a router uses.
- Task-level MoE [kudugunta2021taskmoe] (abstract) and NLLB [nllb2022nllb] (O, sections): in NLLB "the late decoder MoE layers
  are language-specific", early encoder layers partly so, middle layers language-agnostic (figures only).
- Expert Choice [zhou2022expertchoice], BASE [lewis2021base], V-MoE [riquelme2021vmoe] (abstracts): routing algorithms, no
  language-model specialisation analysis used here.
- Emergent modularity [zhang2023modularity] (O + C, Switch and MoEfied T5): functional experts exist (share of functional
  experts for semantic / knowledge / task functions 0.354 / 0.260 / 0.219 in Switch vs 0.226 / 0.052 / 0.003 for random
  partitions); perturbing functional experts in T5's last four layers lowers accuracy by "nearly 30%".

**Mixtral-8x7B (8 experts, top-2, every layer MoE, no shared expert).** The most-analysed open MoE.
- Own report [jiang2024mixtral] (O): no topic specialisation on eight Pile domains (DM Mathematics the only exception, "particularly
  noticeable at the first and last layers"); routing "more aligned with the syntax rather than the domain, especially at the
  initial and final layers"; same expert for consecutive tokens 13.6-14.9 % (first choice) at layer 0 vs 23.6-28.4 % at layer 15,
  random 12.5 %.
- OpenMoE [xue2024openmoe]: "Deepseek-MoE has a clear Context-Independent Specialization, but Mixtral doesn't have that";
  OLMoE paper [muennighoff2025olmoe]: Mixtral "exhibits little domain specialization", weaker vocabulary specialisation than OLMoE;
  both attribute it to upcycling from Mistral-7B (unconfirmed).
- Lo et al. [lo2025closer] (O): the router "usually" picks the experts with the largest output norms; Mixtral experts 0.2-0.4
  cosine-similar to each other and about 0.6 to the Mistral FFN (section 1.5).
- POS [antoine2025pos] (O, fp8): Mixtral routing concentrates POS classes (Spec 50.21 vs uniform 25.0; PUNCT and DET highest).
- Semantic routing [olson2025probing] (O): word-sense-dependent expert overlap, larger in middle layers.
- Super experts [su2026superexperts] (O + C): one super expert, "Layer 1 Expert 3", maximum output 5600.0 vs next 302.0; pruning
  it raises WikiText perplexity 3.84 -> 6.23 and lowers the average of non-reasoning benchmarks 67.84 -> 49.38. Chinese-Mixtral
  [cui2024chinesemixtral] (C): "expert 3 in layer 1 is the most important one" in its knockouts, although "not the expert that
  processes the most tokens".
- Pruning / knockout (C): removing 2 of 8 experts per layer costs 3-5 points on an 8-task average and about 18 points on GSM8K
  [lu2024notall]; blocking the 10 most important experts barely moves MRR on most relations [li2025decoding] (section 1.4).
- Behaviour experts (C): safety [fayyaz2026steermoe; lai2025safex; telintelo2026lobotomy; siddiky2026frequency; jiang2026unsafe;
  siddiky2026mixtralsafety], context faithfulness [bai2025faithfulness], RAG "core experts" [zhou2024core], personalisation
  (L15-E2) [islam2026personalization], domain / driver experts [hu2026activated]; Herbst et al. find Mixtral's experts less
  monosemantic than sparser models (8-bit weights) [herbst2026expert].
- Factual recall by expert patching [lu2026expertaware] (C): L19E006, positive rescue but negative specificity (our
  reproduction: BOS-dependent; L19E002 with BOS).

**OpenMoE [xue2024openmoe]** (32 experts, top-2, MoE every 4th or 6th block, from scratch; O): "routing decisions ... predominantly
based on token IDs"; token-to-expert assignment fixed early in training ("almost totally overlapped for different checkpoints");
tokens late in a sequence dropped more often under capacity limits. No domain or programming-language specialisation in the
analysed (third) MoE layer.

**OLMoE-1B-7B (64 experts, top-8, every layer MoE incl. layer 0, no shared expert, from scratch).**
- Own analysis [muennighoff2025olmoe] (O): router saturation (about 60 % of top-8 routing fixed after 1 % of pretraining; layer 0
  saturates slowest); little co-activation; domain specialisation (layer-0 expert nearly 100 % specialised to arXiv); vocabulary
  specialisation higher in later layers and on predicted output tokens; expert 27 about 90 % non-alphabetic tokens; layer-7
  experts for geography, measurements and family terms.
- Engmann et al. [engmann2026causal] (C): no routing statistic predicts token-level ablation effects; progressive ablation shows
  layers 0-9 tolerate removing 7 of 8 active experts (+0.083 nats or less) while layer 15 does not (+0.431 nats).
- Others: RouterInterp (SAE features explain routing) [lasy2026routerinterp]; Herbst et al. labels incl. L13-E56 "geographical
  locations" [herbst2026expert]; Li et al. top experts L13E56 / L12E40 for country-capital and birthplace relations
  [li2025decoding]; refusal suppression strongest of five models (34 -> 9 refusals) [siddiky2026frequency]; fragile under expert
  removal (perplexity 10.89 -> 232.77 at 50 %) [cheng2026weightrule]; output dilution [reblitzrichardson2026dilution];
  three-phase routing dynamics over training checkpoints [mouzouni2026phases].

**DeepSeekMoE / V2 / V3 / R1 (fine-grained routed experts plus shared experts; first layer(s) dense).**
- DeepSeekMoE [dai2024deepseekmoe] (C): "DeepSeekMoE is more sensitive to the disabling of top routed experts" than GShard x1.5
  (figure only); disabling the shared expert raises Pile loss 1.808 -> 2.414. The first layer is dense "since ... the load
  balance status converges especially slower for the first layer".
- DeepSeek-V2 [deepseekai2024v2]: no routing analysis. DeepSeek-V3 [deepseekai2024v3] (O): the auxiliary-loss-free model
  "demonstrates greater expert specialization patterns" on three Pile domains (figures only).
- Lo et al.: DeepSeekMoE expert similarities "close to zero"; routing depends "less obviously" on output norms [lo2025closer].
- Engmann et al. (DeepSeek-V2-Lite, C): null [engmann2026causal]; Standing Committee (V2-Lite, O + masking without controls)
  [wang2026committee]; MoE Lens (DeepSeekMoE: the top-weighted expert approximates the ensemble, abstract) [chaudhari2025moelens]; DBES: DeepSeek "distributed collaboration" [wang2026dbes].
- DeepSeek-R1 (C): refusal experts (top 10 of 14,848 routed experts) [dahlke2025mote]; two "cognitive experts" [wang2025rice];
  super experts (10 of 15,677) [su2026superexperts].

**Qwen1.5-MoE-A2.7B (60 routed top-4 + 4 shared, upcycled from Qwen-1.8B per the Qwen blog [qwen2024moeblog]).**
Li et al. [li2025decoding] (C): shared expert alone gives HIT@10 0.03, shared + top-1 routed 0.82; blocking the top 10 experts
for country-capital drops MRR 0.71 -> 0.40. Engmann et al. null [engmann2026causal]; POS [antoine2025pos]; SAFEx
[lai2025safex]; SafeStart (keeping about two thirds of the selected experts raises harmful compliance under a jailbreak by 18.4 points) [baghaeipotraghloo2026safestart].

**Qwen2-57B-A14B (64 routed top-8 + 8 shared, "upscaled from Qwen2-7B").** Qwen2 report [yang2024qwen2]: FFN copies shuffled along
the intermediate dimension, 50 % of each fine-grained expert's parameters re-initialised. Zhang et al. [zhang2025diversifying]:
dense initialisation increases expert similarity (pruning by merging works better there). No specialisation analysis found.

**Qwen3-30B-A3B / 235B-A22B (128 routed, top-8, no shared experts, global-batch balance "to encourage expert specialization"
[yang2025qwen3]; Qwen3.5 / 3.6 successors).** Now the most-studied fine-grained MoE:
- O: SAE contributions at layers 4 / 30 / 46 (one expert dominates 57-62 % of latents; named topical experts E50 Java, E1
  geometry, E76 arithmetic at layer 30) [zhuo2026sae]; Herbst et al. labels at layers 4 / 24 / 44 (L44-E69 geography, L44-E116
  household objects) [herbst2026expert]; Standing Committee [wang2026committee]; ":" in three roles takes three expert paths
  [ye2026paths]; RAMP neuron sets [zhou2026beyond]; DBES (Qwen "modular specialization") [wang2026dbes]; language routing
  [bandarkar2026multilingual; chen2026multilingualism; zheng2026rise].
- C: super experts L1E68, L2E92, L3E82 (three of 6,144; "repetitive and uninformative outputs" when pruned) [su2026superexperts];
  SteerMoE [fayyaz2026steermoe]; format / concept path steering [athmaram2026routing]; masking language-exclusive experts
  [chen2026multilingualism]; knowledge localisation [bandarkar2026knowledge]; safety [lai2025safex; telintelo2026lobotomy;
  siddiky2026frequency]; refusal writer at L47, opposer at L40 [kompella2026refusal]; misrouting [yoon2026misrouted];
  RouteVerify [du2026routeverify]; pruning and top-k studies (section 1.4); factual expert L44E069 by patching
  [lu2026expertaware].

**gpt-oss-20b / 120b (32 / 128 experts, top-4, MXFP4 expert weights).** Model card has no routing analysis [openai2025gptoss].
RouterInterp (SAE features explain routing; experts specialise in "a disjoint union of fine-grained features")
[lasy2026routerinterp]; Myth paper (first-layer overlap, collapse in deep layers) [wang2026myth]; over-dispersed routing (90.8 % of
maximum entropy) [kapusuzoglu2026overdispersed]; SteerMoE (120B: 100 % -> 0 % safe with AIM) [fayyaz2026steermoe]; language
steering [bandarkar2026multilingual]; top-k reduction (keeps 96.3 % on math / code at 2 of 4 experts) [chen2026twothirds].

**Phi-3.5-MoE / GRIN-MoE (16 experts, top-2).** GRIN's own analysis [liu2024grin] (O): MMLU routing vectors separate STEM from
social science and humanities; middle layers most skewed (experts 10 and 15). POS 0.89 [antoine2025pos]; SteerMoE and language
steering (2 experts) [fayyaz2026steermoe; bandarkar2026multilingual]; Huffman-code study [tsao2026huffman]; language isolation
[zheng2026rise]. It is the only other top-2 model.

**Llama 4 Scout / Maverick.** No Meta technical report on routing (a third-party "Llama 4 Herd" note, arXiv 2601.11659, was
withdrawn). Olson et al. (semantic routing; Scout the exception to the scale trend) [olson2025probing]; REAP prunes Scout
[lasby2025reap].

**Gemma 4 26B-A4B.** Report gives "3.8B activated parameters for 26B total" and no routing analysis [gemmateam2026gemma4]. Studies:
RelP attribution graphs (shared expert carries most influence; within a layer the top routed expert takes most routed
influence, Gini 0.92) [shabalin2026transcoders]; expert-replacement effects beyond gradients [xu2026beyond]; expert-aligned SAEs
[bistras2026router]; top-k reduction / skipping / pruning [chen2026twothirds; steimle2026skip; jha2026halfexperts;
rasymas2026lithuanian]; RouteVerify [du2026routeverify].

**Jamba / Jamba-1.5, JetMoE, DBRX, Grok-1, Arctic, Hunyuan-Large, Kimi K2 / K3, GLM-4.5 / 4.7, ERNIE-4.5, Skywork-MoE.**
- Reports with no routing analysis: Jamba [lieber2024jamba], Jamba-1.5 (only: expert outputs "as high as 4x10^6" for certain
  tokens before an activation loss) [jambateam2024jamba15], JetMoE ("we can not afford any ablation study") [shen2024jetmoe],
  Kimi K2 / K3 [kimiteam2025k2; kimiteam2026k3], GLM-4.5 [glm2025glm45] (abstract only), Hunyuan-Large [sun2024hunyuan] (abstract
  only). DBRX, Arctic and Grok-1 have blog posts / weight releases only (not opened).
- Third-party: dbrx-base in the POS study [antoine2025pos]; Grok-1 in Lo et al. (expert similarities near zero, output norms
  "inverse" to gate scores) [lo2025closer]; JetMoE routing-history predictability [li2026history]; GLM-4.5-Air / 4.7-Flash in
  REAP, HOPE, cross-lingual knowledge, Herbst et al. [lasby2025reap; tseng2026hope; bandarkar2026knowledge; herbst2026expert];
  ERNIE-4.5-21B-A3B in REAP, Herbst et al., the Myth paper and the domain-expert study [do2026domain]; Kimi-K2 in REAP.
- Skywork-MoE [wei2024skywork]: upcycled from Skywork-13B; average expert similarity decreases during training, the most similar
  run is the worst (section 1.5).

**Other 2026 frontier MoEs studied causally:** Command A+ (128 experts, 8 active + 1 shared; pre-registered family ablations,
only the Arabic family is selective) [salomone2026modular]; Sarvam-30B (cross-lingual refusal circuit) [kompella2026refusal];
Intern-S2 (hazardous-knowledge experts trained in) [jin2026rex].

### 1.2 Q2. Which behaviours have causal evidence, which only routing statistics, and which can we test causally?

#### 1.2.1 Evidence map

"Causal" below means the model was intervened on (an expert removed, forced, re-weighted or patched; routing steered) and the
effect on outputs was measured. "Routing statistics" means expert-selection frequencies, routing-weight distributions, overlap
or probing of router inputs, without an intervention on outputs.

| behaviour | causal evidence (intervention on experts / routing) | routing statistics / probing only |
|---|---|---|
| **token identity, token type, morphology** | none at expert level that targets the behaviour. Nearest: Su et al. (super experts, layer 1-3, first-token sink) [su2026superexperts]; Chinese-Mixtral knockouts ("expert 3 in layer 1 is the most important") [cui2024chinesemixtral] | OpenMoE "routing decisions ... predominantly based on token IDs" [xue2024openmoe]; Mixtral: indentation tokens to the same experts "particularly at the first and last layers" [jiang2024mixtral]; ST-MoE encoder experts for sentinels, punctuation, verbs, names, numbers [zoph2022stmoe]; OLMoE vocabulary specialisation [muennighoff2025olmoe]; Myth (first-layer overlap across contexts) [wang2026myth]; Herbst et al. "early experts bind morphology" (qualitative, from labels) [herbst2026expert]; Polysemantic Experts / Monosemantic Paths: surface features re-enter routing "only at the earliest and final layers" [ye2026paths] |
| **part of speech, syntax** | none | POS study on six MoEs (routing-path POS classifier Mixtral 0.84, OLMoE 0.75, Phi-3.5-MoE 0.89 vs a most-frequent-POS-per-word-form baseline of 0.91, i.e. routing adds nothing beyond token identity) [antoine2025pos]; Mixtral "more aligned with the syntax rather than the domain" [jiang2024mixtral]; Fan et al. token-level routing gives syntax specialisation [fan2024empirical]; Standing Committee (function words / question marks to committee experts) [wang2026committee] |
| **word sense, context, semantics** | none at expert level (concept-path steering moves next-token probabilities, not generated text [athmaram2026routing]) | Olson et al. (WiC / SWORDS overlap, middle layers, six large MoEs incl. Mixtral) [olson2025probing]; Arnold et al. (Switch, encoder context-sensitive, decoder much less) [arnold2024routing]; RouterInterp (SAE features beat unigram / bigram lookups at predicting routing) [lasy2026routerinterp] |
| **position** | none | OpenMoE (position-ID preferences, drop towards the end) [xue2024openmoe]; Mixtral consecutive-token repetition (Table 5) [jiang2024mixtral]; EMO first-token cluster [wang2026emo] |
| **first-token sink / massive activations** | super-expert pruning (Qwen3-30B-A3B L1E68, L2E92, L3E82; Mixtral L1E3) collapses outputs [su2026superexperts]; Chinese-Mixtral layer-1 expert 3 knockout [cui2024chinesemixtral] | router scores for the sink token "exceptionally large" [su2026superexperts]; our Direction 3 (L19E006 sink expert) |
| **language** | masking early-layer language-exclusive experts hurts understanding, late-layer ones output-language consistency, middle almost nothing (Qwen3-30B-A3B) [chen2026multilingualism]; middle-layer router steering +1-2 points, deactivation only hurts [bandarkar2026multilingual]; Arabic expert family in Command A+ is the one selective module (+1.80 nats, null 0.64) [salomone2026modular]; pruning language-selected experts (Qwen3 Bengali TyDiQA 54.23 -> 1.00) [zheng2026rise]; English-calibrated pruning erodes Lithuanian [rasymas2026lithuanian]; reasoning-language switch in DeepSeek-R1 [dahlke2025mote] | NLLB late decoder layers language-specific [nllb2022nllb]; ST-MoE "no evidence of language specialization" [zoph2022stmoe]; OpenMoE zh/ja/ko preferences [xue2024openmoe]; harm-expert routing per language [kompella2026refusal] |
| **domain (code, math, science, medicine)** | neuron-set zero-ablation (RAMP: code sets drive HumanEval / MBPP to at most 0.40 %) [zhou2026beyond]; math / code families in Command A+ have real but non-selective effects [salomone2026modular]; domain steering (math experts, gains 3-45 %, no random control) [do2026domain]; domain pruning keeps coding with half the experts [jha2026halfexperts]; translation specialists [martin2026translation] | OLMoE domain specialisation vs little in Mixtral [muennighoff2025olmoe]; DeepSeek-V3 aux-loss-free "greater expert specialization" (figure only) [deepseekai2024v3]; Mixtral no topic patterns [jiang2024mixtral]; OpenMoE no domain / programming-language specialisation [xue2024openmoe]; Standing Committee (cross-domain Jaccard 0.87) [wang2026committee]; SAE-interprets-MoE (Qwen3 layer 30 E50 Java, E1 geometry, E76 arithmetic) [zhuo2026sae]; DBES [wang2026dbes]; global-batch balancing raises domain frequencies [qiu2025demons] |
| **numbers, arithmetic, math reasoning** | pruning / top-k reduction breaks math first (Qwen3 math / code 13.5 % retained at two experts) [chen2026twothirds]; Mixtral GSM8K 58.61 -> 41.02 after removing 2 of 8 experts [lu2024notall]; RAMP math neuron sets [zhou2026beyond] | ST-MoE "counting and numbers" experts [zoph2022stmoe]; OLMoE measurement-unit expert [muennighoff2025olmoe]; Mixtral DM Mathematics the only domain with a different distribution [jiang2024mixtral] |
| **factual knowledge** | per-question expert deactivation (about 20 of about 6,000 experts) breaks recall in over 40 % of cases [bandarkar2026knowledge]; blocking top experts (MRR) [li2025decoding]; expert-level activation patching on CounterFact (Qwen3 L44E069) [lu2026expertaware] | Herbst et al. label Qwen3 L44-E69 "geographical sub-regions" [herbst2026expert] |
| **safety / refusal** | SteerMoE (risk difference, router-logit steering; GPT-OSS-120B 100 % -> 0 % safe with AIM) [fayyaz2026steermoe]; SAFEx (12 experts, refusal -22 points in Qwen3) [lai2025safex]; Large Language Lobotomy [telintelo2026lobotomy]; router-gradient vs frequency selection [siddiky2026frequency]; MoTE refusal experts in DeepSeek-R1 [dahlke2025mote]; unsafe routes [jiang2026unsafe]; refusal circuit (block level) [kompella2026refusal] | benign vs harmful expert classification in Mixtral-Instruct [siddiky2026mixtralsafety]; RASET: "routing patterns in aligned MoE LLMs are largely topic-driven" while safety can be altered by tuning a few experts (abstract) [zhang2026raset] |
| **reasoning effort / behaviour** | RICE: two "cognitive experts" (nPMI with `<think>`) amplified, AIME gains, hyperparameters tuned on the test set [wang2025rice]; editing router scores of behaviour-linked experts cuts generated tokens by a median 30.4 % (abstract) [wang2026routes] | router-logit probes predict reasoning behaviours nearly as well as the residual stream (abstract) [wang2026routes]; routing effective rank over rollouts [chen2026effectiverank]; routing states as an answer selector [chen2026sametoken] |
| **stereotype / demographic bias** | routing reweighting moves CrowS-Pairs preference by at most 1.3 points although OLMoE and Qwen3 change nearly every top-k set (a causal null, abstract) [lee2026fare] | demographic prompts are routed differently (abstract) [lee2026fare] |
| **context faithfulness / RAG** | SteerMoE faithfulness steering [fayyaz2026steermoe]; Router Lens masking (-73.2 % EM in OLMoE) and expert-only fine-tuning [bai2025faithfulness]; core experts in RAG (random experts inhibit more than in-context experts) [zhou2024core] | |
| **output format** | format path steering: digit fraction 0.087 -> 0.792 vs 0.018 random (Qwen3-30B-A3B) [athmaram2026routing]; prefill expert reduction damages answer form at two template tokens [wang2026prefill] | |

Reading of the map:
- **Behaviours with the most causal evidence are behaviours of instruction-tuned models measured on generated text** (refusal,
  faithfulness, reasoning effort, language of the output) and they are reached by manipulating tens to hundreds of experts through
  the router, not by measuring one expert's effect on a logit. Numbers of manipulated experts: 2 (RICE), 10 of 14,848 (MoTE),
  12 (SAFEx), about 17-20 per question (cross-lingual knowledge), up to 57 of 6,144 (frequency-vs-sensitivity), 480-500 of 6,144
  deactivated (SteerMoE unsafe / faithfulness steering in Qwen3-30B-A3B), 11.4 % (Qwen3) to 47.7 % (Mixtral) of all local experts
  (Lobotomy).
- **The linguistic behaviours that the routing literature describes in most detail (token identity, POS, syntax, word sense,
  position) have no expert-level causal test at all.** They are the natural targets for a counterfactual-pair design, because each
  is a property of one token that can be swapped while the rest of the prompt stays fixed.
- Where causal and observational accounts were compared, they diverge: frequency-selected experts are weaker intervention targets
  than gradient-selected ones (24 of 25 conditions [siddiky2026frequency]); "routing mass predicts neither causal importance nor
  selectivity" in Command A+ [salomone2026modular]; concept steering changes probabilities but not text [athmaram2026routing];
  router movement under in-context conditioning is mostly reproduced by matched-norm noise [caruzzo2026divergence].
- **No paper measures expert effects per token pair with activation patching except Lu et al. [lu2026expertaware] (factual
  recall, one expert per model) and the routing-level interfaces of RouteVerify [du2026routeverify].** Xu et al. [xu2026beyond]
  measure expert-replacement effects on an answer contrast but for prediction error, not specialisation.

#### 1.2.2 Behaviours proposed for causal tests with our tools

Our tools: counterfactual pairs (two prompts that differ in one token; exhaustive expert patching by (layer, position, expert),
RelP / gradient / IG rankings, add-back curves, knockout with re-routing) and single-prompt attribution against a zero or mean
baseline. The five behaviours below were chosen because (i) a routing-statistics paper makes a specific claim about where the
behaviour lives, (ii) a one-token swap changes the behaviour and the correct next token, so a logit difference is defined, and
(iii) at least one licensed dataset or a template recipe exists. Metric everywhere unless stated: LD = logit(answer of prompt A) -
logit(answer of prompt B) at the final position, evaluated in both directions (A->B and B->A), with the margin rule we already
use (|LD| >= 1 in both prompts) and STR-style symmetric pairs.

**B1. Token type and morphology at the changed token (early layers).**
- Routing claim tested: routing in early layers follows token identity / token class (OpenMoE [xue2024openmoe]; Mixtral first-layer
  syntax [jiang2024mixtral]; POS sensitivity [antoine2025pos]; "early experts bind morphology" [herbst2026expert]; surface features
  re-enter routing only at the first and last layers [ye2026paths]). Our own unexplained observation: Mixtral L0E002 takes every
  subject noun of the agreement templates and carries 0.92-0.98 of the SVA difference (Phase 9 section 4.3).
- Pair constructions (all one-token swaps, answer = a single next token):
  - number on the noun: "The key to the cabinets" -> " is" / "The keys to the cabinet" -> " are" (our SVA, already run);
  - number on a determiner (function word, not a noun): "She bought this" -> " book" / "She bought these" -> " books";
  - phonological class: "He ate an" -> " apple" / "He ate a" -> " banana" (a/an);
  - **identity control** (same feature, different lexical item): "The key to the cabinet" vs "The door to the cabinet", both
    followed by " is"; LD = logit(" is") - logit(" are") is then nearly the same in both prompts, so a layer-0 expert that writes
    only number should have a near-zero patch effect here and a large one on number swaps, while a token-identity writer would
    move LD in both.
- Readouts: per-layer and per-expert patching at the changed position (layers 0-3) and at the final position; knockout of the
  top early expert with re-routing; the share of the early-site effect carried by one expert, compared across top-2 (Mixtral) and
  top-8 (Qwen3, OLMoE) routing; whether the same early expert takes all noun swaps (Mixtral L0E002) or the winner changes per word
  (our Phase 2 finding for CounterFact subjects).
- Datasets: BLiMP, 67 paradigms of 1,000 English minimal pairs, CC BY 4.0, https://github.com/alexwarstadt/blimp (licence on the
  repository page: "distributed under a CC-BY license"; the agreement paradigms give the sentence pairs; convert to next-token
  LD by cutting at the critical token); MultiBLiMP 1.0 (multilingual agreement pairs), CC BY 4.0 (Hugging Face card
  `jumelet/multiblimp`); the SVA templates of Marks et al. used by Arora et al., MIT (https://github.com/saprmarks/feature-circuits);
  Universal Dependencies English-EWT for POS labels of the swapped tokens, CC BY-SA 4.0
  (https://github.com/UniversalDependencies/UD_English-EWT).

**B2. Language of input and of output (early / late language-specific layers, shared middle).**
- Routing claim tested: tokens are routed language-specifically in early and late layers and shared in the middle (Bandarkar et al.
  [bandarkar2026multilingual]; NLLB late decoder [nllb2022nllb]; Qwen3 language-exclusive experts [chen2026multilingualism];
  Jaccard with English lowest in shallow and deep layers [zheng2026rise]). Causal evidence so far is task-level masking or steering
  with tens of experts; nobody has localised a single pair's language effect by patching.
- Pair constructions:
  - **target-language swap** (output side): `English: "house" - French: "` vs `English: "house" - German: "` -> first tokens of
    " maison" / " Haus"; prediction: the effect sits in late layers at the final position;
  - **source-word swap within a language** (input side): `French: "chien" - English: "` -> " dog" vs `French: "chat" - English: "`
    -> " cat", and the same pair in German (`"Hund"` / `"Katze"`); prediction: the early-layer site at the swapped word differs
    between source languages while the late writer of " dog" / " cat" is shared (a pair that changes only the source language
    keeps the same answer and gives no LD);
  - **script / language of the context** for a fixed task (e.g. a one-word instruction "Answer in French:" vs "Answer in German:").
- Models: Qwen3-30B-A3B-Base (pretrained on "119 languages and dialects" [yang2025qwen3]); Mixtral-8x7B-v0.1 (multilingual
  evaluation in French, German, Spanish and Italian [jiang2024mixtral]); OLMoE is English-centred and serves as a negative control.
- Datasets: MUSE ground-truth bilingual dictionaries, 110 dictionaries, CC BY-NC 4.0 (LICENSE file of
  https://github.com/facebookresearch/MUSE; non-commercial, fine for research); FLORES+ (231 language varieties, 997 dev + 1,012
  devtest sentences each), CC BY-SA 4.0, gated (`openlanguagedata/flores_plus`); Belebele, CC BY-SA 4.0 (`facebook/belebele`).

**B3. Numbers and arithmetic.**
- Routing claims tested: number / counting experts (ST-MoE [zoph2022stmoe]; OLMoE measurement-unit expert
  [muennighoff2025olmoe]); arithmetic / polynomial expert at Qwen3-30B-A3B layer 30 (E76, from SAE contributions [zhuo2026sae]);
  causal side: math and code break first when experts are removed or k is reduced [chen2026twothirds; lu2024notall;
  liu2026score]. No study has asked which experts carry one arithmetic answer.
- Pair constructions: "3 + 4 =" -> " 7" / "3 + 5 =" -> " 8" (one operand swapped; single-digit answers so both tokenisers give one
  token); operator swap "6 + 2 =" -> " 8" / "6 - 2 =" -> " 4"; successor / counting "Monday, Tuesday," -> " Wednesday" vs
  "Tuesday, Wednesday," (two-token change; use only if a one-token variant fails); number-word agreement "one book" vs "two books"
  overlaps with B1.
- Readouts: operand-position early experts vs final-position mid / late experts; does a Qwen3 layer-30 arithmetic expert carry the
  answer, or a late writer; how many experts reach 80 % of the restore (compare with the pruning finding that math needs many
  experts per token).
- Datasets: synthetic templates (no licence issue); GSM8K, MIT (https://github.com/openai/grade-school-math) only as a downstream
  check for knockouts.

**B4. Word sense at the ambiguous token (middle layers).**
- Routing claims tested: expert overlap for the same word in different senses is lower than in the same sense, most in middle
  layers, in six large MoEs incl. Mixtral-8x7B [olson2025probing]; Switch encoder routing responds to context [arnold2024routing].
  Purely observational; no intervention exists.
- Pair construction: one disambiguating token before a polysemous noun, answer depends on the sense, e.g. "The river bank was full
  of" -> " fish" / "The savings bank was full of" -> " money"; "She hit the ball with the bat and it" vs "She saw a bat in the cave
  and it" is a multi-token change and is not usable. Build pairs from WordNet senses with a sense-specific continuation and filter
  by the margin rule.
- Readouts: the decisive test is **position**: patch at the polysemous token (where Olson et al. measured routing) vs at the
  disambiguating token vs at the final position; by layer; whether the sense-dependent routing at the ambiguous token has any
  effect beyond the residual stream (content-only vs routing-moved patch semantics from Phase 8).
- Datasets: WiC, CC BY-NC 4.0 (https://pilehvar.github.io/wic/), source of sense-contrastive contexts; SWORDS lexical
  substitution, CC BY 3.0 US (https://github.com/p-lambda/swords, README); WordNet (Princeton licence, permissive) for sense
  inventories.

**B5. Domain: programming language vs prose.**
- Routing claims tested: OLMoE domain-specialised experts (arXiv / GitHub) vs little domain specialisation in Mixtral
  [muennighoff2025olmoe; jiang2024mixtral]; no programming-language specialisation in OpenMoE [xue2024openmoe]; Qwen3-30B-A3B layer-30
  experts by SAE contribution: E50 Java, E57 front-end, E113 Python API docs [zhuo2026sae]; code neuron sets whose zero-ablation
  kills HumanEval [zhou2026beyond].
- Pair constructions: one token names the language and the answer differs, e.g. "In Python, the keyword that defines a function
  is" -> " def" / "In JavaScript, the keyword that defines a function is" -> " function"; a header comment swap ("# Python" vs
  "// Java") before an identical line whose next token differs (`print` vs `System`); prose vs code readings of the same token
  ("the value is" vs "the_value =" style pairs are multi-token and should be avoided).
- Readouts: whether one late expert (Qwen3 L30E50 for Java?) carries the language-dependent answer; whether Mixtral, with no routing
  specialisation, still has a localised writer (our CodeFact runs found Mixtral L31E000 and Qwen3 L47E025 for brackets).
- Datasets: HumanEval, MIT; MBPP, CC BY 4.0 (`google-research-datasets/mbpp`); MultiPL-E (HumanEval / MBPP in 18 more languages):
  the GitHub LICENSE is "BSD 3-Clause License with Machine Learning Restriction" while the Hugging Face card says MIT, so check the
  restriction before use; our CodeFact items (Direction 4, from HumanEval, MBPP and CodeSearchNet).

Lower priority (already covered elsewhere or outside our base-model setting): refusal and faithfulness (heavily studied causally,
need instruction-tuned checkpoints); the first-token sink (Su et al., our Direction 3 and `early_experts.md`); output format
(2611.22120 already steers it; a one-token pair is hard to build).

Suggested order: B1 first (it directly addresses the Mixtral L0E002 dossier and needs only our SVA machinery plus BLiMP
conversion), then B2 (largest literature, cleanest early / late prediction), B3, B5, B4 (B4 needs careful pair construction).

### 1.3 Q3. Does routing frequency or router weight predict causal importance?

Three different predictors are used in the literature and they behave differently. In short: **population routing frequency
does not predict an expert's causal effect; per-token router weight predicts it weakly and only in some layers; contrastive
frequency (the difference between two prompt sets) is a usable steering selector but is beaten by gradient-based selection;
gate value times output norm is the best of the cheap pruning criteria.**

**(a) Population statistics (utilisation rate, mean routing weight, activation norm) vs token-level effect.**
- Engmann et al. [engmann2026causal] [read in full] audit four observational metrics (utilisation rate, activation norm, mean
  routing weight when active, activation standard deviation) at five layers of OLMoE-1B-7B-0924, Qwen1.5-MoE-A2.7B and
  DeepSeek-V2-Lite. Design: at 200 WikiText-2 token positions per cell, ablate (zero) the active expert ranked highest by the
  metric and the one ranked lowest, and compare the next-token loss change. Result: "across all 60 metric-layer combinations
  effect sizes stay below Cohen's d = 0.23, and no metric is reliably positive under our corrected, dual-test criterion"
  (Bonferroni over 20 cells per model plus Wilcoxon agreement). The per-token routing weight, used as a control, reaches
  significance only at OLMoE's last MoE layer (d = +0.231, 95 % CI [+0.09, +0.37], p = 0.0013); Qwen1.5 |d| <= 0.124 and
  DeepSeek |d| <= 0.098 at every tested layer. Mechanism offered: early-layer redundancy. Progressive ablation in OLMoE: removing
  the k = 7 highest-weight of 8 active experts changes the mean loss by at most +0.083 nats at layers 0-9 but +0.431 at layer
  15, where the effect is a tail (median +0.018, P95 +2.633 nats). Routing weight correlates with the residual-stream
  displacement ("gap norm") at every layer (Qwen1.5 Spearman 0.56-0.74), but the displacement reaches the loss only from layer 6
  in Qwen1.5 and only at layer 15 in OLMoE. Scope limits stated by the authors: token-level, one expert at a time, high-redundancy
  models only ("Whether observational metrics regain validity in low-redundancy architectures such as Switch-style and
  Mixtral-8x7B remains open").
- Salomone et al. on Command A+ [salomone2026modular] [read in full]: "routing mass predicts neither causal importance nor
  selectivity"; masking up to 32 of the most-shared experts lowers MMLU-Pro by about 0.11.
- Li et al. [li2025decoding] [read in full] select the top experts of a relation by attribution-neuron counts (the appendix
  table caption says "most frequently selected") and block them; effects are small to moderate and relation-dependent
  (section 1.4). Their "Mixtral keeps accuracy" result is a statement about top-10 experts across all 256 expert slots.
- Jha [jha2026halfexperts]: a causal half-mask importance estimate for whole experts is noise ("split-half reliability r = 0.05
  per layer"; top-64 overlap 16.7 of 64 vs 16.0 by chance).
- Pruning studies (all causal, criteria observational): in Mixtral "the method based on activation frequency gets the worst
  performance", below random [lu2024notall]; router-mass pruning of Mixtral-8x7B-Instruct (8 -> 6) gives MMLU 24.60 vs random
  52.56 vs REAP 64.29 [kapusuzoglu2026overdispersed]; "activation and gradient-guided criterions ... achieves the superior
  performance over conventional criterions such as expert usage" [jaiswal2025fantastic]; "routing frequency itself is a major
  source of calibration dependence" (Qwen3 EvalPlus 0.871 -> 0.000 when pruned by frequency on C4, 0.868 by activation norm)
  [liu2026score]; frequency finished last in 43 of 54 conditions [tseng2026hope]; frequency collapses on Qwen3-Coder-480B at 50 %
  (code average 0.010 vs REAP 0.619) [lasby2025reap]; frequently used experts can be dispensable (pruned Tier-1 experts carried
  12.6 % of activations) [tsao2026huffman]; "Selecting by the frequency on target data alone tends to pick general-purpose
  experts" [jin2026rex]. Counter-example: a routing-mass ranking beats REAP for translation specialists on GPT-OSS (not on Qwen3
  at high pruning) [martin2026translation], and frequency works when the calibration set matches the task (Qwen3 25 %,
  EvalPlus 0.862) [liu2026score].

**(b) Per-token router weight and output norm.**
- Lo et al. [lo2025closer]: in Mixtral "the two experts chosen by the gate usually output feature vectors with the highest
  norms", and the i-th highest score usually goes to the expert with the i-th highest output norm; in DeepSeekMoE the relation is
  weaker and in Grok-1 inverse. Norm is not effect: Herbst et al. note that "being selected by the router only means the expert
  was given the opportunity to process the token" [herbst2026expert].
- SAE decomposition of Qwen3-30B-A3B layer 30 [zhuo2026sae]: contribution to SAE latents is much more concentrated than gating
  (top three gating values 0.231 / 0.169 / 0.137 vs contribution 0.512 / 0.185 / 0.115; rank 7: gate 0.074, contribution 0.005).
- RAMP [zhou2026beyond]: domain-enriched experts vs validation routing, median Spearman 0.37-0.67, 0.16-0.38 after normalising by
  dispatch count.
- 2611.22120 [athmaram2026routing]: expert identity matters more than gate weight (religion expert at weight 0.42 gives 3.45x the
  native effect, at 0.125 0.95x); frequency-matched random paths are 3.7x weaker.
- Halving paper [chen2026halving]: "Selection is worth roughly six times more than weighting" (uniform weights +49.7 %
  perplexity, random experts +1667 %).
- Liu et al. [liu2026score]: the gate-times-norm proxy of removed contribution overlaps the exact single-expert layer damage at
  "mostly close to or larger than 0.95" (lowest about 0.85), i.e. at the layer output a cheap proxy works; the open question is
  propagation to the logits, which is what Engmann et al. find missing.

**(c) Contrastive routing frequency as a behaviour selector.**
- SteerMoE [fayyaz2026steermoe] [read in full]: ranking experts by the risk difference of activation rates between paired prompt
  sets (safe vs unsafe completion; with vs without document) and (de)activating them through router logits steers safety and
  faithfulness; on GPT-OSS-120B, 100 experts chosen this way take AdvBench safe responses from 100 % to 0 % while random choices
  (three seeds) and bottom-k choices leave 100 %. Risk difference beats log-odds as a score (MQuAKE faithfulness 97 % vs 78 % at
  1,000 deactivated experts in Qwen3). The selection needs hundreds of experts in fine-grained models (up to 500 of 6,144 in
  Qwen3-30B-A3B) and the experts sit mostly in middle layers.
- Siddiky et al. [siddiky2026frequency]: router-gradient sensitivity selects better refusal-suppression targets than
  activation-share differences "in 24 of 25 conditions, and more than a ten-trial random mean in all 25"; in OLMoE activation
  and random selection even increase refusals. SAFEx [lai2025safex]: plain frequency removes 7.0 points of refusal with 15
  experts vs 22.0 with 12 stability-selected experts. MoTE [dahlke2025mote]: frequency-difference selection of 10 refusal experts
  flips about 40 % of the refused template prompts vs about 9 % for 10 random experts (52 % on held-out sensitive prompts). Router Lens [bai2025faithfulness]: "experts identified through
  standard activation-based heuristics may not accurately reflect optimal specialization".
- Routing differences need not be causal: injecting the router-movement term reproduces only part of the behaviour change and
  matched-norm noise reproduces 58-74 % of its flip rate [caruzzo2026divergence]; concept-path steering changes next-token
  probabilities but not the generated text [athmaram2026routing]; single-layer router swaps between correct and erroneous
  reasoning steps give indistinguishable verification margins in all nine checkpoints [du2026routeverify].

**What this means for us.** No paper has related routing statistics to exhaustive per-pair expert patching. Engmann et al. are the
closest (single-expert zero-ablation, loss on WikiText tokens, 200 positions per cell, OLMoE / Qwen1.5 / DeepSeek-V2-Lite); our
planned analysis A9 of the Phase 10 plan (routing statistics vs causal effect) can extend this to counterfactual pairs, to Qwen3-30B-A3B and Mixtral-8x7B (which Engmann et al. explicitly leave
open), and to rankings (held-out rescue of a routing-ranked list vs an effect-ranked list). Our own earlier data already point the
same way: Phase 4 knockouts of frequency-matched random sets cost about 0; Phase 3 add-back ranked by routing weight was below
every effect-based ranking; Mixtral's only recurrent L19 expert in the CounterFact task without BOS (L19E006, clean-active in 91 of 128
discovery cases, the sink expert) has negative specificity.

### 1.4 Q4. Expert-level knockout and pruning robustness: Mixtral vs fine-grained MoEs

Our numbers to position (Direction 9): a single task-selected expert costs F = 0.004-0.036 of the clean logit margin
(Qwen3-30B-A3B L41E117 / L44E069 0.033, L42E115 0.024; Mixtral L20E000 0.036, L18E001 0.015, L19E002 / L21E001 0.004); the
task's population top-10 costs 0.14-0.15 (Mixtral CounterFact 0.038); frequency-matched random sets about 0.

**Single experts and small sets.**
- Removing one expert per token from the routed set is cheap in fine-grained models: Qwen3-30B-A3B's 11-task average is 67.49 at
  k = 8, 67.54 at k = 7, 66.79 at k = 6, 62.11 at k = 4, 22.70 at k = 2 [chen2026twothirds]; "Uniformly retaining ceil(2K/3)
  experts preserves 98.8% of unpruned performance" over nine models. In OLMoE, removing the top 7 of 8 active experts at one of
  the tested layers 0, 1, 7, 8 or 9 costs at most +0.083 nats on average [engmann2026causal].
- A single expert's knockout has no reliable selective effect in Qwen3-30B-A3B's concept paths ("Removing a single expert does not
  produce a reliable selective drop", religion -0.26 [-0.62, 0.04]) [athmaram2026routing]; in cross-lingual knowledge, about 17
  experts per question break recall in 35.5 % of cases with spurious gains in 3.4 % ("genuine expert redundancy")
  [bandarkar2026knowledge].
- Exceptions with large single-expert effects: super experts (three of 6,144 in Qwen3-30B-A3B take the non-reasoning average
  70.22 -> 55.00 and WikiText perplexity 8.70 -> 59.86; Mixtral's L1E3 3.84 -> 6.23 perplexity) [su2026superexperts]; Mixtral's
  early-layer experts ("two experts in Layer 1 and 2 ... dropping them lead to abrupt performance drop") [jaiswal2025fantastic];
  language-exclusive experts (Qwen3 early-layer masking: MGSM average -11.4, Swahili -48.0) [chen2026multilingualism]; experts
  selected for one language (pruning 128 experts: Bengali TyDiQA 54.23 -> 1.00, English 24.04 -> 24.63) [zheng2026rise].

**Coarse (Mixtral) vs fine-grained: what each paper says.**
- *Fine-grained is less redundant per expert:* DeepSeekMoE "is more sensitive to the disabling of top routed experts" than GShard
  x1.5, read by the authors as "lower level of parameter redundancy" [dai2024deepseekmoe] (figure only). Li et al.
  [li2025decoding]: Qwen1.5-MoE and OLMoE "suffer precipitous drops in performance when their top specialists are blocked"
  (e.g. Qwen1.5 country-capital MRR 0.71 -> 0.40; OLMoE word-first-letter 0.79 -> 0.48 after blocking the top 10), whereas
  "Mixtral ... maintains near-identical accuracy even when its ten most 'important' experts are silenced" (country-capital
  1.0 -> 0.93; but word-last-letter 0.95 -> 0.68). Their explanation: each Mixtral expert is chosen for about 1/4 of tokens vs 1/15
  (Qwen1.5) and 1/8 (OLMoE), and Mixtral's experts may be copies of Mistral's FFN. The abstract's "76% drop" for OLMoE could not
  be matched to any table value.
- *Fine-grained is more robust per removed fraction:* removing a quarter of experts costs Qwen3-30B-A3B less on code (REAP:
  0.558 -> 0.551) than removing 2 of 8 costs Mixtral-8x7B-Instruct (0.296 -> 0.263) [lasby2025reap]; per-token top-k reduction
  "On a top-2 router, removing one expert eliminates half of the selected computation" [chen2026twothirds]; a renormalisation
  trick halves Qwen3.6's active experts for 0.35 MMLU points and "coarse-grained MoEs (e.g. 8 experts, top-2) should benefit
  little" [chen2026halving]. Mixtral numbers: removing 2 of 8 experts per layer, 8-task average 67.58 -> 64.22 (reconstruction-
  selected) / 63.04 (random) / 60.77 (frequency), GSM8K 58.61 -> 41.02; skipping the second expert for about half of the tokens
  costs 1.2 average points [lu2024notall]; one expert per layer removed, zero-shot MMLU 60.01 -> 52.97 [jaiswal2025fantastic].
- *Fine-grained but fragile:* OLMoE (64 experts, top-8) is the outlier: half the experts removed takes perplexity 10.89 -> 232.77
  and GSM8K 36.2 -> 0.0 [cheng2026weightrule]; GSM8K 0.682 -> 0.033 when a quarter is pruned by frequency [liu2026score].
  Routing entropy matters: Mixtral's routing is peaked (mean token entropy 74.3 % of maximum), gpt-oss's and OLMoE's
  over-dispersed (90.8 %, 0.925), and pruning signals "collapse" in the over-dispersed regime [kapusuzoglu2026overdispersed].

**Reading.** The apparent contradiction is a unit mismatch. Per *removed expert*, Mixtral loses more because each expert is 1/8
of a layer and half of a token's routed computation; per *removed fraction of experts* or *per selected slot*, fine-grained models
are more redundant (more experts per token, each with a small gate). At the level of one task-selected expert, the literature
predicts small effects in both families, as we find (F 0.004-0.036 in both). Two effects make single-expert knockouts small that
pruning studies rarely separate: re-routing to the next expert (most of our knockouts keep k experts) and downstream self-repair
(our Phase 4: a knockout loses only 0.30-0.47 of the expert's own direct write). No paper reports the dissociation we measure
(own-task loss with other-task loss near 0) at single-expert level; Command A+ family ablations are the closest, and there only the
Arabic family passes a selectivity bar [salomone2026modular]. What breaks first when many experts go: generation, math, code and
output format before multiple-choice and knowledge tasks [chen2026twothirds; rasymas2026prune; jaiswal2025fantastic;
wang2026prefill].

### 1.5 Q5. Shared experts, expert merging and upcycling

**Which models are upcycled.**

| model | parent | recipe (as stated by the source) | source |
|---|---|---|---|
| Mixtral-8x7B | Mistral-7B (inferred) | not stated; the announcement says "we train experts and routers simultaneously" [mistralai2023mixtralblog]; Mixtral paper: "the same architecture as Mistral 7B" with 8 FFN blocks per layer | [jiang2024mixtral]; inference by OpenMoE (a cited post: "probably finetuned based on the Mistral-7B dense checkpoint"), the OLMoE paper ("reportedly"), Lo et al. ("may be trained using ... upcycling"), the Qwen2 report, Li et al. ("tentatively infer") |
| Qwen1.5-MoE-A2.7B | Qwen-1.8B | "we partition a single FFN into several segments, each serving as an individual expert"; 4 shared + 60 routed, 4 active; "introducing randomness during initialization significantly expedites convergence" | Qwen blog [qwen2024moeblog] |
| Qwen2-57B-A14B | Qwen2-7B | FFN replicated, "parameters are shuffled along the intermediate dimension", "50% of its parameters are randomly reinitialized" per fine-grained expert; shared-expert initialisation not stated | [yang2024qwen2] |
| Skywork-MoE (146B, 16 experts) | Skywork-13B | dense checkpoint copied; gating-logit normalisation | [wei2024skywork] |
| LLaMA-MoE | LLaMA-2-7B | FFN neurons partitioned into experts (random partition best) + 200B tokens | [zhu2024llamamoe] |
| Nemotron-4 15B MoE | Nemotron-4 15B | copy (coarse) or "virtual group" sharded copies (fine-grained) | [he2024upcycling] |
| Llama-3-8B MoE (8 experts, top-2) | Llama 3-8B | FFN copied into 8 experts, 100B tokens | [vavre2024llama3moe] |
| BTX | Llama-2 7B | domain-trained copies (math, code, Wikipedia) as experts | [sukhbaatar2024btx] |
| Qwen3-MoE, OLMoE, DeepSeekMoE / V2 / V3, OpenMoE | none | trained from scratch (Qwen3: no statement either way) | [yang2025qwen3; muennighoff2025olmoe; dai2024deepseekmoe; xue2024openmoe] |

**How upcycled experts differ from their parent (all observational unless stated).**
- *Weight similarity.* Mixtral experts vs the Mistral FFN: "The cosine similarities between Mixtral experts primarily range from
  0.2 to 0.4, while the similarities between the experts and the Mistral FFN are about 0.6", lower in layers 22-30; the expert
  least like its siblings is also least like Mistral ("expert 3" most often) [lo2025closer]. DeepSeekMoE and Grok-1 (from
  scratch): expert similarities "close to zero" [lo2025closer]. Nemotron 2B after 0.1T upcycling tokens: cosine to the parent
  "close to 1" with a constant small learning rate, "0.6-0.7" with a reset learning rate [he2024upcycling].
- *Neuron order.* Re-ordering Mixtral neurons between pairs of experts by optimal assignment gains only about 1e-3 in similarity
  (mean Kendall tau 0.75), vs gains of order 100 in DeepSeek and Grok; "The order of Mixtral neurons changes little", and the
  activation patterns of different experts align at the same neuron index [lo2025closer]. This is the closest prior evidence for
  shared neuron identity; it compares experts with each other, not with Mistral-7B, and has no task-level test.
- *Diversification over training.* Skywork-MoE reports decreasing average expert similarity during training and "the model with
  the highest expert similarity exhibits the weakest performance"; from scratch, similarity "remains at zero" [wei2024skywork].
  Plainly upcycled MoEs route with low confidence ("Expert assignment probabilities remain sharply peaked near 1/N"
  [mirvakhabova2025dirichlet]; "nearly uniform routing across all layers except the final layer, which aligns with findings
  reported in" the Mixtral paper [nakamura2025drop]; high inter-expert similarity [chu2026cluster]).
- *Fixes and their (lack of) effect:* noise on copied weights "did not help" [komatsuzaki2022upcycling]; Qwen2's permutation +
  50 % re-initialisation gave no improvement on Nemotron 2B [he2024upcycling]; partial re-initialisation with ratio 0.5 is the one
  recipe that helps at 500B tokens [nakamura2025drop]; the upcycling advantage disappears with budget (an equivalent from-scratch
  MoE "already catches up" after 500B tokens in OLMoE's experiment [muennighoff2025olmoe]; interaction term in upcycling scaling
  laws [liew2025scaling]; Skywork's 2x-budget rule [wei2024skywork]).
- *Functional inheritance (causal):* freezing BTX's domain FFN experts costs nothing (average 34.7 vs 34.7), and mixing chunks
  of different domain FFNs into one expert destroys performance (22.2) [sukhbaatar2024btx]: knowledge stays in the inherited FFN.
  Dense-vs-MoE gain curves: "Mixtral shows strong similarity to Mistral, with both models peaking sharply at layer 28"
  [li2025decoding]. No paper checks whether the parent's task-relevant neurons remain the experts' task-relevant neurons.

**Shared experts.**
- From scratch (DeepSeekMoE): 1, 2 or 4 shared experts give Pile loss 1.808 / 1.806 / 1.811; disabling the shared expert and
  activating one more routed expert raises it to 2.414 [dai2024deepseekmoe].
- Upcycled Qwen1.5-MoE: the shared expert alone gives HIT@10 0.03, shared + top-1 routed 0.82, default 0.85; 75 % of the top-100
  attributed neurons sit in the shared expert (routed experts 25 %, rising to 38 % of the top-300) [li2025decoding].
- Shared experts are among the most frequently used "key experts" (Fisher odds ratios above 54.6) [ying2025beyond]; in Gemma 4
  26B-A4B RelP graphs "the routed experts do not receive much influence compared to the shared expert" [shabalin2026transcoders];
  a refusal writer in Sarvam-30B sits in the layer-18 shared expert [kompella2026refusal].
- Against: OLMoE found "sharing an expert performs slightly worse" [muennighoff2025olmoe]; NVIDIA's upcycled shared expert
  "performed on par" [he2024upcycling]; Qwen3 dropped shared experts [yang2025qwen3].

**Expert merging.** Merging similar experts works better in dense-initialised models ("Qwen2 initializes its expert weights from a
pre-trained dense model, increasing expert similarity", Mixtral-8x7B 8 -> 6 experts: count-guided 54.1, enumeration 59.9, merge
62.4 from 66.0) [zhang2025diversifying]; for generation, pruning beats merging because merging loses "fine-grained routing control"
[lasby2025reap], confirmed on production tasks (REAP keeps 93.6 % of Qwen3-30B's generative quality at 25 %, merging 62.5 %)
[rasymas2026prune].

**What is not known.** (i) Whether an upcycled expert keeps the parent's neurons index for index after long MoE training (Lo et al.
measured flattened-matrix cosine and expert-to-expert neuron order; NVIDIA's measurement is at 0.1T tokens). (ii) Whether the
parent's functional roles (top task neurons) are inherited. (iii) Whether the ~50 % retained neurons of Qwen2-57B's experts can be
matched to Qwen2-7B by permutation, and how its shared experts were initialised. (iv) Whether a shared expert's large causal share
is an upcycling effect (it inherits the parent's general FFN) or an architectural one. (v) An official statement on Mixtral's
initialisation. Our Phase 6 result answers (i) and (ii) for Mixtral (section 3).

---

## 2. Annotated bibliography

Columns: paper (BibTeX key; first author, year, arXiv ID, venue where stated) | models | behaviour | method | O / C (observational /
causal) | key finding with numbers | status. Expert indices as printed by each paper (index base noted where the paper shows it).

### 2.1 Model reports and their routing analyses

| paper | models | behaviour | method | O/C | key finding | status |
|---|---|---|---|---|---|---|
| [fedus2022switch] Fedus 2021, 2101.03961, JMLR | Switch (T5) | none (routing algorithm) | - | - | no specialisation analysis used here | [abstract] |
| [lepikhin2021gshard] Lepikhin 2020, 2006.16668 | GShard MT | none | - | - | - | [abstract] |
| [zoph2022stmoe] Zoph 2022, 2202.08906 | ST-MoE-L (enc-dec, 32 experts top-2) | token class, language, encoder vs decoder | manual inspection, routing entropy | O | encoder experts for sentinels, punctuation, verbs, names, numbers; sentinel entropy encoder 1.2-2.2, decoder 3.4, uniform 3.5; "no evidence of language specialization"; dropping 10-15 % tokens harmless in fine-tuning | [sections] 4.4, 5, 7 |
| [nllb2022nllb] NLLB Team 2022, 2207.04672 | NLLB MoE (128 experts top-2, every 4th block) | language, family, script | mean routing vectors per language, similarity, UMAP | O | "the late decoder MoE layers are language-specific"; early encoder layers partly; late encoder / early decoder language-agnostic (figures only) | [sections] 6.2.2, 6.2.4, 8.4, 8.5.1 |
| [jiang2024mixtral] Jiang 2024, 2401.04088 | Mixtral-8x7B | domain (8 Pile subsets), syntax, consecutive tokens | routing statistics at layers 0 / 15 / 31 | O | "we do not observe obvious patterns in the assignment of experts based on the topic"; syntax-aligned "especially at the initial and final layers"; same first-choice expert for consecutive tokens 13.6-14.9 % (L0), 23.6-28.4 % (L15), 19.7-26.3 % (L31), random 12.5 % | [sections] 2, 5 |
| [xue2024openmoe] Xue 2024, 2402.01739 | OpenMoE 650M-34B (32 experts top-2); Mixtral, DeepSeek-MoE | token ID, position, domain, language, task, training dynamics | routing statistics over checkpoints, third MoE layer | O | "routing decisions ... predominantly based on token IDs"; token-expert map fixed early ("almost totally overlapped for different checkpoints"); drop-towards-the-end; no domain or programming-language specialisation; zh / ja / ko expert preferences; "Mixtral doesn't have" context-independent specialisation | [sections] 1, 2.2, 4.1-4.4, 5, App. |
| [muennighoff2025olmoe] Muennighoff 2024, 2409.02060 | OLMoE-1B-7B; Mixtral-8x7B | router saturation, co-activation, domain, vocabulary | routing statistics over checkpoints | O | ~60 % of top-8 routing saturated after 1 % of pretraining, ~80 % at 40 %; layer 0 slowest; layer-0 expert "nearly 100% specialized" to arXiv; vocabulary specialisation higher in later layers and on output tokens; expert 27 ~90 % non-alphabetic tokens; Mixtral "little domain specialization"; upcycled vs scratch catch-up after 500B tokens; shared expert slightly worse | [sections] 1-2, 4.1, 4.3, 5.1-5.4, App. F-G |
| [dai2024deepseekmoe] Dai 2024, 2401.06066, ACL 2024 | DeepSeekMoE 2B / 16B / 145B; GShard x1.5 | redundancy, shared expert | disabling top routed experts; disabling shared expert | C | "more sensitive to the disabling of top routed experts" than GShard x1.5 (figure only); shared expert disabled: Pile loss 1.808 -> 2.414; 1 / 2 / 4 shared experts 1.808 / 1.806 / 1.811; first layer dense because its load balance "converges especially slower" | [sections] 3, 4.1.3, 4.4, 4.5, 5.1.2 |
| [deepseekai2024v2] DeepSeek-AI 2024, 2405.04434 | DeepSeek-V2 / V2-Lite | - | - | - | no routing analysis; first layer dense | [sections] 2.2, App. B.1 |
| [deepseekai2024v3] DeepSeek-AI 2024, 2412.19437 | DeepSeek-V3; 16B ablation models | domain (3 Pile domains) | expert load, aux-loss vs aux-loss-free | O | aux-loss-free model "demonstrates greater expert specialization patterns" (figures only); first three layers dense | [sections] 2.1.2, 4.5.2-4.5.3, App. C |
| [liu2024grin] Liu 2024, 2409.12136 | GRIN-MoE (16 x 3.8B, top-2; Phi-3.5-MoE base) | task / topic (57 MMLU tasks), layer | routing vectors, cosine similarity | O | STEM separates from social science and humanities; middle layer most skewed (experts 10, 15); max expert load 0.09 vs 0.0625 balanced | [sections] 1-2, 3.3, 4.1, 5 |
| [abdin2024phi3] Abdin 2024, 2404.14219 | Phi-3.5-MoE | - | - | - | report; no routing analysis read | [abstract] |
| [yang2024qwen2] Yang 2024, 2407.10671 | Qwen2-57B-A14B | upcycling recipe | - | - | "upscaled from Qwen2-7B"; shuffled copies, 50 % re-initialised per expert; 64 routed + 8 shared | [sections] 2.2-2.3 |
| [yang2025qwen3] Yang 2025, 2505.09388 | Qwen3-30B-A3B, 235B-A22B | - | - | - | 128 experts, 8 active, no shared experts; global-batch balancing "to encourage expert specialization"; 119 languages; no routing analysis | [sections] 2 |
| [qiu2025demons] Qiu 2025, 2501.11873, ACL 2025 | own MoEs (Qwen team) | domain specialisation vs balancing scope | micro- vs global-batch load-balancing loss | C (training) / O | micro-batch balancing: domain selection frequencies "none exceed 0.15"; global: many math experts above 0.2; explains "token-level expert routing patterns" in most MoEs | [read in full] (main text) |
| [openai2025gptoss] OpenAI 2025, 2508.10925 | gpt-oss-20b / 120b | - | - | - | top-4 of 32 / 128; MXFP4 expert weights; no routing analysis | [sections] 2.1-2.3 |
| [shen2024jetmoe] Shen 2024, 2404.07413 | JetMoE-8B | - | - | - | no routing analysis | [sections] |
| [lieber2024jamba] Lieber 2024, 2403.19887; [jambateam2024jamba15] 2408.12570 | Jamba, Jamba-1.5 | - | - | - | no routing analysis; Jamba-1.5: some expert outputs reach "4x10^6" on certain tokens before an activation loss | [sections] |
| [gemmateam2026gemma4] Gemma Team 2026, 2607.02770 | Gemma 4 26B-A4B | - | - | - | "3.8B activated parameters for 26B total"; no routing analysis | [sections] |
| [kimiteam2026k3] Kimi Team 2026, 2607.24653; [kimiteam2025k2] 2507.20534 | Kimi K3 / K2 | - | - | - | K3: 16 of 896 routed + 2 shared, one dense layer; no routing analysis | K3 [sections]; K2 [abstract] |
| [glm2025glm45] GLM-4.5 Team 2025, 2508.06471; [sun2024hunyuan] Sun 2024, 2411.02265 | GLM-4.5, Hunyuan-Large | - | - | - | not opened for routing analysis | [abstract] |
| [wei2024skywork] Wei 2024, 2406.06563 | Skywork-MoE (from Skywork-13B) | upcycling vs scratch | training comparisons, expert similarity | O | average expert similarity decreases in training; most similar = worst; from scratch similarity "remains at zero" | [sections] 3-5, App. C.2 |
| [qwen2024moeblog] Qwen Team 2024, blog | Qwen1.5-MoE-A2.7B | upcycling recipe | - | - | partitioned FFN of Qwen-1.8B; 4 shared + 60 routed, 4 active; randomness at init speeds convergence | [read in full] (blog) |

### 2.2 Routing statistics: token identity, syntax, semantics, domain, language, position

| paper | models | behaviour | method | O/C | key finding | status |
|---|---|---|---|---|---|---|
| [roller2021hash] Roller 2021, 2106.04426 | Hash layers | token-hash routing | training comparison | C (training) | hashing the current token is competitive with learned routing | [abstract] |
| [fan2024empirical] Fan 2024, 2402.13089 | small MoEs | token- vs sequence-level routing | training comparisons | O | frozen random router comparable to learned; token-level routing gives syntax specialisation, sequence-level weak topic specialisation | [abstract] |
| [kudugunta2021taskmoe] Kudugunta 2021, 2110.03742, Findings EMNLP 2021 | MT MoE | task / language routing | training comparison | - | task-level routing extracts deployable sub-networks | [abstract] |
| [antoine2025pos] Antoine 2024, 2412.16971, COLING 2025 | dbrx-base, Mixtral-8x7B, Phi-3.5-MoE, deepseek-moe-16b, Qwen1.5-MoE, OLMoE (all fp8) | part of speech | expert share per POS, KL, MLP on routing paths | O | Mixtral Spec 50.21 vs uniform 25.0; OLMoE 48.82 vs 12.5; routing-path POS classifier 0.84 / 0.75 / 0.89 (Mixtral / OLMoE / Phi) vs a word-form baseline 0.91; strongest for punctuation and symbols | [read in full] |
| [arnold2024routing] Arnold 2024, 2409.14107 | Switch Transformer (8-128 experts) | association, similarity, context, word sense | JS similarity of routing, Spearman with human judgements | O | encoder routing tracks association (0.3078) more than similarity (0.1883), decoder 0.1394 / 0.1184; context raises encoder 0.2773 -> 0.3785, decoder 0.2137 -> 0.2298 | [read in full] |
| [olson2025probing] Olson 2025, 2502.10928, EMNLP 2025 | DeepSeek-R1, DeepSeek-V2-Lite, Mixtral-8x7B / 8x22B, Llama-4 Scout / Maverick | word sense (WiC), lexical substitution (SWORDS) | chance-corrected expert overlap per layer | O | sense effect significant (p < 0.001) for all models; "increases in intermediary layers"; grows with model size (Scout the exception); no effect sizes in text | [read in full] |
| [wang2026myth] Wang 2026, 2604.09780 | gpt-oss-20b, ERNIE-4.5-21B, Qwen-3-30B and others | token vs context, domain, rollouts | theory (router = linear map), RMS distances, Jaccard; one pruning test | O (+C) | "in first layer, there exists a high overlap across context ... in later layers, the overlap starts to reduce"; different models share "only ~60%" of most-used experts; sink outliers noted; pruning up to 2 layers' rarely used experts costs < 10 % NLL on prompts | [read in full] |
| [do2026domain] Do 2026, 2604.05267 | 10 MoEs (Phi-tiny-MoE to Qwen3-Next-80B) | domain (math, biology, physics, chemistry) | importance-weighted expert score; router-weight steering | O + C | "at least one domain-specific expert exists for the mathematics domain in all ten"; steering gains 3-45 %; no random-expert control; K = 5 / 10 below baseline in one sweep | [read in full] |
| [wang2026committee] Wang 2026, 2601.03425, ACL 2026 | OLMoE, DeepSeek-V2-Lite, Qwen3-30B-A3B | domain (MMLU), language | routing weights at the last token, Pareto committee; masking (DeepSeek only, no controls) | O (+C) | cross-domain Jaccard 0.87 overall (Qwen3 minimum 0.53); committees "capture up to 70.5%" of routing mass; committee masking 0.39 -> 0.03 accuracy without random control | [read in full] |
| [wang2026dbes] Wang 2026, 2605.18498 | Qwen3-30B / 235B, GLM-4.6, DeepSeek-R1 | domain | five routing metrics; router-penalty fine-tuning | O (+C) | Qwen "modular", DeepSeek / GLM "generalists"; layer-0 specialisation near zero; quality concerns (duplicate columns, loosely specified intervention) | [read in full] |
| [hu2026activated] Hu 2026, 2601.10159 | Mixtral-8x7B, deepseek-moe-16b, Qwen1.5-MoE | domain, position | entropy-weighted activation, KL after gate perturbation, router scaling | O + C | causal "driver" influence peaks around layers 8-12; Mixtral sentiment accuracy 0.5137 -> 0.4307 when domain experts are down-weighted | [read in full] |
| [tsao2026huffman] Tsao 2026, 2607.20427 | Gemma-4, Phi-3.5-MoE, Qwen3.5-35B-A3B | reasoning-operation rarity vs expert count | routing statistics; masking | O + C | rank correlation 1.00 over only four operation types; Qwen3.5 expert profiles cosine > 0.886; pruning 10 % of experts changes GSM8K only slightly (91.9 % vs 93.6 %) | [read in full] |
| [chen2026effectiverank] Chen 2026, 2609.06403 | gpt-oss, Qwen3-30B-A3B, Qwen3-Next | routing similarity across rollouts | spectral effective rank, permutation control | O | interior maximum in 98.5 % of 3,105 cohorts, 0.0 % after permuting expert identities | [sections] |
| [zheng2026rise] Zheng 2026, 2604.03592 | Qwen3-30B-A3B, Phi-3.5-MoE | language (10) | frequency, Jaccard; pruning; expert-only fine-tuning | O + C | Jaccard with English lowest in shallow and deep layers (Bengali 0.12 / 0.22 / 0.05); pruning 128 selected experts: Bengali TyDiQA 54.23 -> 1.00, English 24.04 -> 24.63 | [read in full] |
| [bandarkar2026multilingual] Bandarkar 2025, 2510.04694, ICLR 2026 | OLMoE, Qwen3-30B-A3B, Phi-3.5-MoE, gpt-oss-20b | language vs task | routing alignment with English; router steering | O + C | language-specific routing early and late, shared in middle; middle-layer alignment correlates with performance (OLMoE r between -0.95 and -0.80); steering Qwen3 MGSM 76.4 -> 78.0 with 22 experts; "deactivation only led to worse performance" | [read in full] |
| [chen2026multilingualism] Chen 2026, 2601.14050 | Qwen3-30B-A3B | language | frequency; masking exclusive experts; shared-expert steering | O + C | masking early exclusive experts: MGSM -11.4 (Swahili -48.0); late: language consistency -33.9; middle -0.9; steering +1.9 | [read in full] |
| [khandelwal2026adaptation] Khandelwal 2026, 2605.29714 | English-centric MoE + continual multilingual pretraining | language | routing dynamics | O | language specialisation emerges mainly in the final layers | [abstract] |
| [martin2026translation] Martin 2026, 2605.28042, EMNLP 2026 | GPT-OSS-20B, Qwen3-30B-A3B | translation, language | routing-mass ranking, pruning + recovery | C | "prune half of all experts with negligible degradation"; "dropping high-scoring experts is worse than random dropping"; retained sets IoU ~0.6 across languages | [read in full] |
| [wang2026signatures] Wang 2026, 2610.41039 | TinyMistral, OLMoE, Phi-3.5-MoE, Mixtral (4-bit QLoRA) | dataset fingerprints | utilisation matrices | O | Mixtral needs ~1000 samples for a stable signature; attention LoRA shifts routing in first 4 / last 8 Mixtral layers | [read in full] |
| [hernanz2026muon] Hernanz 2026, 2610.37914 | own DeepSeekMoE-style models | first MoE layer balance | optimizer interventions | C (training) | Muon raises first-layer imbalance 0.084 -> 0.194; first router's inputs share a direction (cosine ~0.4 vs 0.07) | [read in full] |
| [li2024embedding] Li 2024, 2410.10814 | MoE LLMs | routing weights as embeddings | MTEB | O | routing weights carry "high-level semantics", complementary to hidden states | [abstract] |
| [yao2024exflow] Yao 2024, 2401.08383 | GPT MoE | inter-layer expert affinity | conditional routing probabilities | O | strong inter-layer affinity acquired early in training | [abstract] |
| [liang2025localrouting] Liang 2025, 2505.16056 | 20 MoE LLMs | local routing consistency | segment-level metrics | O | consistency varies by model | [abstract] |
| [li2026history] Li 2026, 2609.17940 | OLMoE, JetMoE | routing history | predictive probes | O | earlier selections add predictive power for the next router (OLMoE R^2 0.599 -> 0.665) | [abstract] |
| [labzin2026geometry] Labzin 2026, 2609.02404; [tian2026overlap] Tian 2026, 2607.28308; [avinash2026signatures] 2603.11114; [mouzouni2026phases] 2604.04230; [hayashi2026locality] 2604.17182; [chen2026sametoken] 2606.22798 | various | routing geometry, overlap, task signatures, training phases, code locality, reasoning state | routing statistics | O | shared routing geometry across layers; co-selected experts overlap; OLMoE within-task routing similarity 0.84 vs 0.62 across; three phases of balance in training; same-token Jaccard 0.649 in code; routing separates task context at a fixed token | [abstract] |

### 2.3 Interpretability units: neurons, SAEs, paths, superposition, MoE vs dense

| paper | models | behaviour | method | O/C | key finding | status |
|---|---|---|---|---|---|---|
| [lo2025closer] Lo 2024, 2406.18219, Findings NAACL 2025 | Mixtral-8x7B / 8x22B, Mistral-7B, DeepSeekMoE-16B, Grok-1 | weight similarity, norms vs gate scores, neurons | static and dynamic analyses | O | experts-to-Mistral cosine ~0.6, between experts 0.2-0.4; gate picks highest-norm experts in Mixtral, not in DeepSeek, inverse in Grok; Mixtral neuron order shared across experts (Kendall tau 0.75); experts diversify with depth, last layers similar again | [read in full] |
| [herbst2026expert] Herbst 2026, 2604.02178, ICML 2026 | 6 dense, 6 MoE incl. OLMoE, Qwen3-30B-A3B, Mixtral-8x7B (8-bit) | 58 concepts (POS, code, LaTeX, surface); expert labels | k-sparse probing on routed tokens; auto-interpretation; DLA rank | O | expert neurons less polysemantic, gap grows with sparser routing ("near-optimal F1 scores at k=1"); OLMoE beats dense OLMo-7B; Mixtral lower than sparser models; depth story "early experts bind morphology ... late experts enforce formatting" (qualitative); labels Qwen3 L44-E69 geography, L44-E116 household objects, OLMoE L13-E56 geography; only causal-like test is DLA | [read in full] |
| [lasy2026routerinterp] Lasy 2026, 2610.11775, ICML 2026 | OLMoE, gpt-oss-20b | what drives routing | SAE features, logistic probes, auto-interp | O | superposed specialisation: ~11 feature clusters per expert out of 20; SAE features predict routing (macro-F1 0.740 / 0.730) better than unigrams (0.564 / 0.296); critique of expert-label F1 (trivial classifier 0.67) | [read in full] |
| [zhuo2026sae] Zhuo 2026, 2611.08089 | Qwen3-30B-A3B layers 4 / 30 / 46 | fine-grained topical specialisation | SAE on MoE output, exact per-expert decomposition | O | one expert dominates 57.4 / 62.1 / 56.7 % of latents; contribution far more concentrated than gating; named layer-30 experts (E50 Java, E57 front-end, E1 geometry, E76 arithmetic); negative contributions invisible by design | [read in full] |
| [ye2026paths] Ye 2026, 2604.17837 | Qwen3-30B-A3B, gpt-oss-20b, GLM-4.5-Air, OLMoE, Granite, DeepSeek-V2-Lite | router-visible vs router-blind subspaces; expert paths | SVD of the router; probes; path clustering | O | top 2 % of dimensions predict the top-1 expert 38-78 % vs 1-4 % random; surface features re-enter routing "only at the earliest and final layers"; paths monosemantic while experts polysemantic | [read in full] |
| [zhou2026beyond] Zhou 2026, 2611.13975 | Qwen3-30B-A3B / 3.5 / 3.6, GLM-4.7-Flash, Qwen1.5-MoE, OLMoE | domain at neuron level | RAMP score, neuron-set ablation | O + C | within-domain neuron-set overlap 57.8-74.3 % vs 15.2-23.7 % across; enrichment vs routing Spearman 0.37-0.67; zeroing code neurons: HumanEval / MBPP at most 0.40 % in all six models | [read in full] (main + selected appendices) |
| [chaudhari2025sparsity] Chaudhari 2025, 2510.23671 | toy MoEs vs dense | superposition | toy models | O | "The greater the number of experts, the less superposition"; specialisation follows router initialisation | [read in full] |
| [chaudhari2026crosscoders] Chaudhari 2026, 2603.05805 | own 5-layer dense vs MoE | shared vs specific features | crosscoders | O | 910 MoE-only vs 3,226 dense-only vs 18,940 shared features | [read in full] |
| [ying2025beyond] Ying 2025, 2509.23933 | many MoEs incl. Qwen3, DeepSeek, OLMoE | neuron utilisation | logit-lens neuron contributions; masking | O + C | top-10 most frequent experts are shared experts; key experts enriched for shared experts (odds ratios above 54.6) | [read in full] |
| [chaudhari2025moelens] Chaudhari 2025, 2603.05806, ICLR 2025 workshop | DeepSeekMoE | domain routing, early decoding | routing statistics, logit lens | O | top-weighted expert's output approximates the ensemble | [abstract] |
| [bistras2026router] Bistras 2026, 2610.27421 | Gemma 4 26B-A4B | expert-aligned dictionaries | SAE per routed expert | O | expert-aligned SAE explains 0.518 of variance vs 0.387 with randomised expert identity | [abstract] |
| [zhang2023modularity] Zhang 2023, 2305.18390, Findings ACL 2023 | Switch, MoEfied T5 | functional experts | neuron predictivity; perturbation | O + C | functional-expert shares well above random partitions; perturbing 10 % of experts in T5's last 4 layers: accuracy "nearly 30%" lower | [read in full] |
| [park2025monet] Park 2024, 2412.04139; [yang2025moex] Yang 2025, 2503.07639 | MoE architectures for interpretability | monosemantic experts | architecture | - | design proposals, not analyses of existing MoEs | [abstract] |
| [jelassi2024parrots] Jelassi 2024, 2410.19034 | MoE vs dense | memorisation vs reasoning | theory + training | - | more experts help memorisation more than reasoning | [abstract] |
| [krajewski2024scaling] Krajewski 2024, 2402.07871; [chen2022understanding] Chen 2022, 2208.02813 | - | granularity scaling; theory of specialisation | - | - | fine-grained experts scale better; routers learn cluster structure (theory) | [abstract] |

### 2.4 Causal studies of behaviour-linked experts

| paper | models | behaviour | method | O/C | key finding | status |
|---|---|---|---|---|---|---|
| [fayyaz2026steermoe] Fayyaz 2025, 2509.09660, ICLR 2026 | gpt-oss-20b / 120b, Qwen3-30B-A3B, Mixtral-8x7B-Instruct, OLMoE-Instruct, Phi-3.5-MoE | safety, RAG faithfulness | risk difference of activation rates on paired prompts; router-logit (de)activation | C | safety up to +20 %, faithfulness +27 %; unsafe steering -41 %, with AIM gpt-oss-120b 100 % -> 0 % safe; random / bottom-k 100 experts no effect; up to 500 of 6,144 experts deactivated (Qwen3); experts cluster in middle layers | [read in full] |
| [lai2025safex] Lai 2025, 2506.17368 | Mixtral-8x7B-Instruct, Qwen1.5-MoE, deepseek-moe-16b, Qwen3-30B-A3B | refusal | stability-selected frequency; masking | C | 12 experts: Qwen3 refusal 93.6 -> 71.6 %; Mixtral 2 experts 70.8 -> 51.2; plain frequency (15 experts) only -7.0 | [read in full] |
| [telintelo2026lobotomy] te Lintelo 2026, 2602.08741 | 8 MoEs incl. Mixtral, Qwen3-30B-A3B-Instruct-2507 | refusal | routing-trace LSTM attribution; iterative silencing | C | attack success 7.3 -> 70.4 % on average; Qwen3 needs 11.4 % of experts silenced, Mixtral 47.7 %; random equal-count 16.9 % | [read in full] |
| [siddiky2026frequency] Siddiky 2026, 2610.02910 | Mixtral, Qwen1.5-MoE, DeepSeek-MoE, OLMoE, Qwen3-30B-A3B | refusal | router-gradient sensitivity vs activation share; router-logit suppression | C | gradient beats activation in 24 of 25 conditions, random in 25 of 25; OLMoE refusals 34 -> 9 of 100; gradient-selected experts deeper (mean depth 68.2 % vs 50.9 %) | [read in full] |
| [siddiky2026mixtralsafety] Siddiky 2026, 2605.24270 | Mixtral-8x7B-Instruct | refusal | activation / gradient scores on 10 + 10 prompts; suppression | O (weak C) | 216 of 256 layer-expert pairs shared between benign and harmful; suppression lowers restricted responses 24 -> 14 (no random control) | [read in full] |
| [jiang2026unsafe] Jiang 2026, 2602.08621 | DeepSeek-V2-Lite, Mixtral-8x7B-Instruct, OLMoE, Qwen1.5-MoE | refusal | random router masks, route search | C | Mixtral's safety importance peaks in a shallow layer; one-layer manipulation raises attack success 0.16 -> 0.49 | [read in full] |
| [dahlke2025mote] Dahlke 2025, 2502.11096 | DeepSeek-R1 | refusal, reasoning language | frequency-difference selection; switch-off / force | C | top 10 of 14,848 experts: 52 % of refused held-out prompts flip (about 9 % with 10 random experts on the template set); 10.75 % of prompts switch reasoning to Chinese vs 0.25 % random | [read in full] |
| [wang2025rice] Wang 2025, 2505.14681, NeurIPS 2025 | DeepSeek-R1, Qwen3-235B-A22B | reasoning effort | nPMI with think tokens; gate multiplication | C | two experts; AIME24 73.3 -> 83.3 (R1); hyperparameters selected on the evaluation set; random experts little change | [read in full] |
| [wang2026routes] Wang 2026, 2611.05919 | four reasoning MoEs | reasoning behaviours | router-logit probes; router score edits | O + C | probes on router logits nearly match residual probes; edits cut generated tokens by a median 30.4 % with at most 0.5 points accuracy loss | [abstract] |
| [athmaram2026routing] Athmaram 2026, 2611.22120, NeurIPS 2026 workshop | Qwen3-30B-A3B (+ OLMoE, Qwen1.5, DeepSeek-V2-Lite) | output format, concepts, language | path steering by router bias; removal | C | format: digit fraction 0.087 -> 0.792 (random 0.018); concept: religion words 7.1x random, but generated text unchanged; middle layers matter; language cannot be steered; single-expert removal no reliable drop | [read in full] |
| [salomone2026modular] Salomone 2026, 2606.25092 | Command A+ (Qwen3-30B-A3B control) | language and capability families | pre-registered 16/128 router masking vs random null | C | only the Arabic family is cleanly selective (+1.80 nats vs null 0.64); math, code real but not selective; "routing mass predicts neither causal importance nor selectivity" | [read in full] |
| [bandarkar2026knowledge] Bandarkar 2026, 2603.17102, NeurIPS 2026 | GLM-4.5-Air, Qwen3-30B-A3B-Instruct-2507 | factual knowledge | contrast of router logits across languages that succeed / fail; deactivation | C | ~20 of ~6,000 experts per question: Qwen3 net 32.0 % broken vs random 1.2 %; spread across layers in Qwen3; force-activation no effect | [read in full] |
| [bai2025faithfulness] Bai 2025, 2508.19594, EMNLP 2025 | OLMoE, DeepSeek-V2-Lite, MiniCPM-MoE, Mixtral-8x7B-Instruct | context faithfulness | router tuning; masking; expert-only fine-tuning | C | masking selected experts: EM -73.2 % (OLMoE), -44.2 % (MiniCPM), smaller for originally selected experts | [read in full] |
| [zhou2024core] Zhou 2024, 2410.15438, EMNLP 2024 | Mixtral-8x7B / 8x22B-Instruct, Qwen1.5-MoE-Chat | RAG: knowledge sufficiency, document quality, context use | contrastive frequency; force / block | O + C | cognizant experts +13.86 F1 over random on PopQA; inhibiting random experts hurts more than inhibiting in-context experts | [read in full] |
| [kompella2026refusal] Kompella 2026, 2608.08032, COLM 2026 workshop | Sarvam-30B, Qwen3-30B-A3B | cross-lingual refusal | DLA, gradient x activation, block scaling, steering | C (block) / O (expert) | harm direction language-invariant mid-network; writer moe18 +9.5 vs attention opposer -8.9; Qwen3 writer at L47, opposer at L40 | [read in full] |
| [jin2026rex] Jin 2026, 2610.25791 | Intern-S2, Qwen3.5-35B-A3B, Gemma-4-26B-A4B | hazardous knowledge | training knowledge into removable experts | C | excision lowers WMDP-Bio by 48.4 points, MMLU < 3; frequency on target data "tends to pick general-purpose experts" | [read in full] |
| [islam2026personalization] Islam 2026, 2610.22127 | OLMoE, Qwen3-30B-A3B, Mixtral-8x7B | personalisation features | crosscoder latents; router boosting | O + C | Qwen3 L25-E101 gets 52 % of a latent's firing tokens; Mixtral L15-E2; steering beats random (KL, figures) | [read in full] |
| [caruzzo2026divergence] Caruzzo 2026, 2608.15787 | 7 MoEs incl. Qwen3, Mixtral, OLMoE, Phi-3.5 | conditioning-induced routing change | exact decomposition; injection | C | injected routing term flips 3.1-4.0 % of greedy tokens; matched-norm noise reproduces 58-74 % of that | [read in full] |
| [do2026domain], [hu2026activated], [zheng2026rise], [chen2026multilingualism], [bandarkar2026multilingual], [martin2026translation] | see 2.2 | | | | | |
| [zhang2026raset] Zhang 2026, 2605.29708, EMNLP 2026; [liang2026rasa] 2602.04448; [xu2026routehijack] 2605.02946; [marbut2026refusal] 2606.04160; [telintelo2026masc] 2604.27818; [hassani2026thesis] 2608.15687; [li2026quarantine] 2610.00663; [baghaeipotraghloo2026safestart] 2611.06147; [lee2026fare] 2603.27141 | various | safety, refusal steering, sycophancy, backdoors, stereotypes | tuning, steering, masking | C | RASET: routing "largely topic-driven"; refusal steering: one expert recovers 78 % of the steering effect when free to choose its location, 54 % at the full-layer location; FARE: routing reweighting moves CrowS-Pairs by at most 1.3 points | [abstract] |

### 2.5 Routing vs causal importance; routing as a mechanism; attribution on MoEs

| paper | models | behaviour | method | O/C | key finding | status |
|---|---|---|---|---|---|---|
| [engmann2026causal] Engmann 2026, 2606.10703 | OLMoE-1B-7B-0924, Qwen1.5-MoE-A2.7B, DeepSeek-V2-Lite | expert importance | per-token zero-ablation ranked by 4 metrics, 5 layers, n = 200 | C | 0 of 60 metric-layer cells significant, all d < 0.23; per-token routing weight d = +0.231 only at OLMoE L15; layers 0-9 tolerate removing 7 of 8 active experts | [read in full] |
| [li2025decoding] Li 2025, 2505.24593, ACL 2025 | Qwen1.5-MoE, OLMoE, Mixtral-8x7B vs Qwen1.5-7B, Llama-7B, Mistral-7B | relational knowledge (LRE, 12 relations) | log-prob gain attribution; expert blocking; head suppression | O + C | MoE "31% higher per-layer efficiency"; blocking top-10 experts: Qwen1.5 country-capital MRR 0.71 -> 0.40, Mixtral "near-identical"; head L19H12 suppression lowers top-4 gate probability by 54 % and MRR by 29 %; top experts include Mixtral L19E2 (country-capital), L18E1 (birthplace), OLMoE L13E56, L12E40 | [read in full] |
| [lu2026expertaware] Lu 2026, 2606.03780, EMNLP 2026 | Qwen3-30B-A3B-Base, Mixtral-8x7B-v0.1 | factual recall (CounterFact) | noise corruption, layer then expert patching | C | Qwen3 L44E069 rescue +0.463, specificity +0.400; Mixtral L19E006 rescue +0.099, specificity -0.175 | [read in full] |
| [xu2026beyond] Xu 2026, 2611.26075 | Qwen3.6-35B-A3B, Gemma4-26B-A4B (fp32) | expert replacement effects on an answer contrast | AtP, Hessian, IG vs native forward; routing-aware predictor | C | later routing changes in 91.5 % / 83.5 % of conditions; fixing routes cuts the derivative error from 0.0553 to 0.000249 (Qwen); predictor -60 % / -47 % error; IG5 no better than second-order | [read in full] |
| [shabalin2026transcoders] Shabalin 2026, 2610.24521, NeurIPS 2026 workshop | Gemma 4 26B-A4B | influence on 23 prompts | RelP attribution graphs (App. N) | O | within-layer Gini of expert influence 0.92 vs 0.62 if spread evenly; top routed expert takes most routed influence; shared expert dominates; late layers prune routed nodes | [sections] App. N-O |
| [du2026routeverify] Du 2026, 2611.25780 | 9 MoEs incl. Qwen3-30B-A3B, OLMoE | step verification | activation replacement at router logits / MoE output / residual | C | residual > router and output in 36 of 36 comparisons; one-layer router effect at most 5.9 % of the residual effect; correctness of donor routing indistinguishable in all nine checkpoints | [read in full] (main) |
| [yoon2026misrouted] Yoon 2026, 2605.07260 | Qwen3-30B-A3B, gpt-oss-20b, DeepSeek-V2-Lite, OLMoE | route quality | route substitution at one layer | C | on fragile tokens the standard route is best for 0.8 % of tokens, best alternative +20.4 points next-token probability | [read in full] |
| [su2026superexperts] Su 2025, 2507.23279, ICLR 2026 | Qwen3-30B-A3B family, DeepSeek-V2-Lite / R1, Mixtral-8x7B | massive activations, attention sink | down-proj outliers; expert skipping | O + C | super experts Qwen3 L1E68, L2E92, L3E82; Mixtral L1E3; pruning them: Qwen3 average 70.22 -> 55.00, Mixtral perplexity 3.84 -> 6.23; random pruning ~no change | [read in full] |
| [ternovtsii2026geometric] Ternovtsii 2026, 2604.14434 | own 76-84M cosine-routed MoE | expert semantics | unembedding projection, knockout, steering | O + C | ~15 % monosemantic rank-1 experts; single-expert suppression -33.7 % (temporal) vs random +0.0 % | [read in full] |
| [tang2025collaboration] Tang 2025, 2504.12359 | Phi-MoE, DeepSeek-MoE-16B | expert co-activation | sparse dictionary learning; pruning | O (+C) | collaboration patterns; pruning at 25 % average 0.612 vs random 0.500 (no unpruned baseline) | [read in full] |
| [reblitzrichardson2026dilution] Reblitz-Richardson 2026, 2608.25231 | OLMoE vs OLMo-2 1B (fp16) | moral content | probes under noise | O | MoE encoding collapses under 4.2x less noise; dense MLP output spread 74x larger | [read in full] |
| [gu2026routeflip] Gu 2026, 2608.11212 | OLMoE (+2) | quantisation route flips | causal apparatus | C | about a third of 4-bit KV damage is routing-mediated (0.31) | [abstract] |
| [arora2026sparse] Arora 2026, 2601.22594; [nguyen2026attribution] Nguyen 2026, 2605.23080 | dense; OLMoE | neuron circuits; IG completeness with routing | RelP; IG | - | see `docs/lit/relp_rules.md`, `ig_methods.md` | [abstract] here |

### 2.6 Pruning, skipping and top-k reduction (knockout robustness)

| paper | models | intervention | O/C | key finding | status |
|---|---|---|---|---|---|
| [lu2024notall] Lu 2024, 2402.14800, ACL 2024 | Mixtral-8x7B (+Instruct) | remove 2 or 4 of 8 experts per layer (reconstruction, random, frequency); skip second expert | C | 8-task average 67.58 -> 64.22 / 63.04 / 60.77 (2 removed); frequency worst; GSM8K 58.61 -> 41.02; skipping -1.2 | [read in full] |
| [jaiswal2025fantastic] Jaiswal 2025, 2504.05586 | Mixtral-8x7B (+Instruct) | 16 criteria, one-shot / iterative | C | one expert per layer: MMLU 60.01 -> 52.97; activation- and gradient-based criteria beat usage; early-layer (layers 1, 2) experts critical; instruction following hurt first | [read in full] |
| [lasby2025reap] Lasby 2025, 2510.13999 (cited as ICLR 2026 by later papers) | ERNIE-4.5, Qwen3-30B-A3B, Mixtral-Instruct, GLM-4.5-Air, Llama-4-Scout, Qwen3-Coder-480B, Kimi-K2 | prune / merge 25-50 % with gate x norm (REAP) | C | Qwen3 code 0.558 -> 0.551 at 25 %; Mixtral code 0.296 -> 0.263; frequency collapses at 50 % on Qwen3-Coder (0.010 vs 0.619); pruning beats merging for generation | [read in full] |
| [chen2026twothirds] Chen 2026, 2609.25809 | 12 fine-grained MoEs incl. Qwen3-30B-A3B, Gemma 4, GPT-OSS-20B | per-token top-k reduction | C | 2/3 of chosen experts keep 98.8 %; Qwen3 11-task average 67.49 / 67.54 / 66.79 / 62.11 / 22.70 at k = 8 / 7 / 6 / 4 / 2; math and code break first | [read in full] |
| [chen2026halving] Chen 2026, 2609.04575 | Qwen3.6-35B-A3B, Qwen3.5-397B | top-k reduction with renormalisation over top-k2 | C | 8 -> 4 experts: MMLU -4.65 standard vs -0.35 with k2 = 16; selection worth ~6x weighting | [read in full] |
| [steimle2026skip] Steimle 2026, 2610.28369 | Qwen3-30B-A3B, Gemma4, Qwen3-VL, GLM-4.6V | dynamic skipping vs static k | C | the static-k baseline is hard to beat; GSM8K collapses below ~2 effective experts in Qwen3 | [read in full] |
| [wang2026prefill] Wang 2026, 2610.22454 | Qwen3-30B-A3B, DeepSeek-V2-Lite, Qwen1.5-MoE, OLMoE | half the experts during prefill | C | loss is answer form at two template tokens (Qwen3); layers 20-27 repair half; restoring super experts recovers at most a quarter | [read in full] |
| [rasymas2026lithuanian] Rasymas 2026, 2611.07654 | Qwen3-30B-A3B-Instruct-2507, Qwen3.6, Gemma-4, GLM-4.7-Flash | REAP pruning with EN / LT calibration | C | at 25 %: English comprehension -1.7 (median), Lithuanian -21.4; Qwen3 Lithuanian Belebele 89.9 -> 22.3 | [read in full] |
| [jha2026halfexperts] Jha 2026, 2607.16721 | Qwen3.6-35B-A3B, Gemma-4-26B-A4B | domain (code) pruning | C | half the experts removed with no detectable code loss; causal importance estimates at chance (r = 0.05) | [read in full] |
| [rasymas2026prune] Rasymas 2026, 2611.12240 | Qwen3-30B-A3B-Instruct-2507, Nemotron-3.5 | REAP vs REAM | C | at 25 % REAP keeps 93.6 % of generative quality, merging 62.5 % | [read in full] |
| [liu2026score] Liu 2026, 2606.15716, Findings EMNLP 2026 | OLMoE, DeepSeek-V2-Lite, ERNIE-4.5, Qwen3-30B-A3B-2507 | frequency x gate x activation family of scores | C | proxy overlaps exact single-expert damage >= ~0.85; frequency calibration-dependent (Qwen3 EvalPlus 0.000 with C4) | [read in full] |
| [tseng2026hope] Tseng 2026, 2609.18916 | Qwen3.5-122B / 35B, GLM-4.5-Air | second-order pruning | C | co-selection interactions 33 % of the diagonal; frequency last in 43 of 54 conditions | [read in full] |
| [cheng2026weightrule] Cheng 2026, 2611.05804 | OLMoE, DeepSeek-V2-Lite, Granite, Qwen3-30B-A3B-2507 | four ways to handle removed slots | C | Qwen3 robust (perplexity 8.01 -> 8.26 at 25 %); OLMoE fragile (10.89 -> 232.77 at 50 %); rule mismatch up to 28,740x | [read in full] |
| [zhang2025diversifying] Zhang 2024, 2407.09590, Findings ACL 2025 | Mixtral-8x7B / 8x22B, DeepSeek-MoE-16B, Qwen2-57B | merge similar experts | C | Mixtral 8 -> 6: 66.0 -> 62.4 (merge) vs 54.1 (count-guided); dense-initialised Qwen2 has more similar experts | [read in full] |
| [kapusuzoglu2026overdispersed] Kapusuzoglu 2026, 2609.04453 | gpt-oss-20b, Mixtral-8x7B-Instruct, OLMoE, Gemma-4 | pruning under over-dispersed routing | C | Mixtral 8 -> 6 MMLU: REAP 64.29, random 52.56, router mass 24.60; Mixtral token entropy 74.3 % of maximum, gpt-oss 90.8 % | [read in full] |
| [tsao2026huffman], [martin2026translation], [zheng2026rise], [su2026superexperts] | see above | | | | |

### 2.7 Upcycling, shared experts, merging

| paper | models | recipe / question | O/C | key finding | status |
|---|---|---|---|---|---|
| [komatsuzaki2022upcycling] Komatsuzaki 2022, 2212.05055 | T5, ViT | copy MLP into every expert, random router | C (training) | upcycled models beat their dense parents using about 50 % of the dense pretraining cost; noise on copies "did not help"; divergence assumed, not measured | [sections] 3-4, App. B |
| [he2024upcycling] He 2024, 2410.07524 | Nemotron 2B / 15B | copy or virtual-group sharding | O + C (training) | cosine to parent ~1 (constant LR) vs 0.6-0.7 (reset LR); shared expert on par; MMLU 67.6 vs 65.3 dense continuation | [sections] 2-4 |
| [zhu2024llamamoe] Zhu 2024, 2406.16554, EMNLP 2024 | LLaMA-2-7B -> LLaMA-MoE | neuron partition | O | random independent partition best; deep layers have more routing preference | [sections] 3-5 |
| [nakamura2025drop] Nakamura 2025, 2502.19261, ICLR 2025 | Llama-style 8 x 152M-3.7B | partial re-initialisation | O + C (training) | naive upcycling routes nearly uniformly except the last layer; r = 0.5 best | [sections] 3, 5, App. C |
| [sukhbaatar2024btx] Sukhbaatar 2024, 2403.07816 | Llama-2 7B domain branches | Branch-Train-MiX | C | freezing expert FFNs costs nothing (34.7 vs 34.7); mixing domain FFN chunks 22.2 | [sections] 3-4, App. C |
| [zhang2022moefication] Zhang 2022, 2110.01786, Findings ACL 2022 | T5, BERT | split FFN neurons into experts | C | 10-30 % of FFN parameters keep over 95 % performance | [sections] 3-4 |
| [vavre2024llama3moe] Vavre 2024, 2412.09952 | Llama 3-8B | copy into 8 experts, top-2 | - | ~2 % MMLU gain | [sections] |
| [liew2025scaling] Liew 2025, 2502.03009, ICML 2025 | 15M-1B | scaling laws of upcycling | - | interaction term limits upcycling at large budgets; diversification tricks "did not see any advantages" | [sections] 3-5 |
| [mirvakhabova2025dirichlet] Mirvakhabova 2025, 2510.01185 | VLMs on Qwen2-1.5B, Phi3, Llama3.2-1B | router regularisation | O | upcycled routing "sharply peaked near 1/N" | [sections] |
| [chu2026cluster] Chu 2026, 2604.13508, CVPR 2026 | CLIP ViT | cluster-aware initialisation | O | sparse upcycling keeps high inter-expert similarity | [sections] |
| [cui2024chinesemixtral] Cui 2024, 2403.01851 | Mixtral-8x7B (QLoRA continued pretraining) | expert knockout | C | lower-layer experts matter more; "expert 3 in layer 1 is the most important one" (figure values only) | [sections] 2, 6 |
| [lo2025closer], [wei2024skywork], [yang2024qwen2], [qwen2024moeblog], [dai2024deepseekmoe], [li2025decoding], [ying2025beyond], [shabalin2026transcoders], [lasby2025reap], [rasymas2026prune], [zhang2025diversifying] | see above | | | | |

### 2.8 Found but not opened (abstract or title only)

`[hu2026dormant]` 2604.14246 (counterfactual routing awakens dormant specialist experts against hallucination); `[gu2026moeedit]`
2602.10965 (routing-stable knowledge editing for MoE); `[yap2026agency]` 2603.16335 (SAE-decoded steering in Qwen3.5-35B-A3B: one
agency axis); `[ahrac2026geometry]` 2605.12476 (routers learn the geometry of their experts); `[ternovtsii2026equifinality]`
2604.14419 (routing topology does not determine LM quality); 2601.10159-cited and S2-listed titles not opened: "Specialization
through Collaboration: Understanding Expert Interaction in MoE LLMs" (EACL 2026), SEAL shared-expert safety alignment (ACM CCS
2026), MESA (2606.00651), "Seeing but Not Thinking: Routing Distraction in Multimodal MoE" (ACL 2026), "Cross-Lingual Alignment for
Decoder-Only Models using MoE Routers" (2610.01921), "Softmax Routing Dynamics in MoE: Collapse and Recovery" (2610.39442), RPATH
(TMLR 2026, time-series MoE routing explanations). Blogs / weights without analyses: DBRX, Snowflake Arctic, Grok-1, Llama 4.

---

## 3. What our results add to, or contradict in, this literature

Our numbers are from `results/sections/relp_moe_p9.md` section 4.3-4.5, CLAUDE.md (Phases 2-9) and the section files named there.

**3.1 Late experts specialise by task family; routing statistics miss it, independent labels confirm it.**
- Ours (exhaustive patching, Qwen3-30B-A3B): agreement L41E036 (up to 0.31 of the paired difference), facts L44E069 (two-hop 0.60,
  CounterFact 0.09) and L42E115, entity -> attribute L43E081 / L41E117, attribute -> entity L37E032, antonym L41E090 (0.15),
  object property L41E087, a retrieval generalist L44E116; Mixtral: L20E000 (WinoGrande), L19E002 / L21E001 / L18E001 (facts),
  L31E000 (code brackets).
- Independent agreement (observational): Herbst et al.'s automatic labels for Qwen3-30B-A3B layer 44 include E69 "Predicts
  geographical sub-regions or state abbreviations from location contexts and prepositions" and E116 "Predicts nouns for tools,
  clothing, and household objects within descriptive lists" [herbst2026expert] (our L44E069 = facts, our L44E116 = generalist of
  list-like retrieval tasks), and OLMoE L13-E56 "Predicts geographical locations" (our OLMoE CounterFact expert L13E056).
  Li et al.'s top experts per relation [li2025decoding] include Mixtral L19E2 for country-capital and L18E1 for birthplace (our
  Mixtral fact experts L19E002 and L18E001) and OLMoE L13E56 / L12E40 for capital and birthplace (our OLMoE L13E056 / OLMoE-Instruct
  L12E040). Lu et al. select L44E069 [lu2026expertaware]. Index bases are not always stated (Herbst's notation suggests zero-based).
- Contradiction, resolved by what is measured: the routing literature finds little specialisation in Mixtral (no topic patterns
  [jiang2024mixtral]; no context-independent specialisation [xue2024openmoe]; little domain specialisation [muennighoff2025olmoe]),
  and the 2026 critiques find a domain-invariant committee [wang2026committee], geometry-driven routing [wang2026myth] and
  superposed specialisation [lasy2026routerinterp]. Our Mixtral experts are nevertheless task-specific under patching (L20E000
  specificity +0.94; knockout dissociation contrast +0.041). Our Phase 4 writer analysis explains the gap: experts route by the
  local token slot (L41E117 on copulas and degree adverbs; CounterFact experts on every "a name follows" position, every IOI final
  token) but write task-specifically. Routing statistics measure where tokens go; patching measures what an expert writes. The
  same split appears in the SAE study (routed-token word clouds dominated by function words, latents thematic [zhuo2026sae]) and in
  Herbst et al.'s routing vs functional specialisation contrast. This is the main point of contact between our paper and the routing
  literature.

**3.2 Experts that write against the answer are new.** Ours: in Qwen3 a family of late experts sits in the top 20 of five or six
retrieval tasks with negative effects (IOI: L47E086 -0.16, L45E027 -0.14; induction L46E117 -0.12; also L47E078, L46E061), in
Mixtral L31E003, L30E001, L29E006; Phase 5 found late experts writing against the answer in proportion to the residual evidence.
No routing or MoE-interpretability paper reports such experts. The SAE decomposition cannot see them by design ("A negative
contribution strong enough to suppress a latent leaves it inactive and is never observed" [zhuo2026sae]); the refusal-circuit
paper finds an attention opposer, not an expert opposer [kompella2026refusal]. Hints: blocking top experts *raises* MRR for one
relation in Li et al. (Qwen1.5 occupation-age 0.22 -> 0.36, dismissed by the authors as near-random baseline) [li2025decoding];
blocking random experts hurts RAG more than blocking in-context experts [zhou2024core]. The dense analogue is the negative name
movers of the IOI circuit [wang2023ioi]. Attribution methods that rank by |value| put these units first (Phase 9), which makes the
sign convention a reportable methodological point.

**3.3 A layer-0 token-type expert carrying a behaviour is new; the literature's dominant Mixtral expert is a different unit.**
Ours: Mixtral L0E002 takes every subject noun of the agreement templates and restores 0.92-0.98 of the SVA difference (0.47-0.56 on
binding and entity -> attribute); in Mixtral-8x22B the layer-0 effect is distributed (best single expert at most 1.35 of 4.7-9.1
logits); OLMoE has no early site. Consistent with token-identity routing in early layers (section 1.2.1, first row) but no
paper reports a single early expert with a large behavioural effect. The reported dominant Mixtral expert is layer 1 expert 3, a
super expert behind the first-token sink [su2026superexperts; cui2024chinesemixtral]; Jaiswal et al. also find "two experts in
Layer 1 and 2" whose removal causes an abrupt drop [jaiswal2025fantastic]. Details in `docs/lit/early_experts.md`.

**3.4 MoE top neurons are more task-specific: agrees, with a twist.** Ours: cross-task Jaccard of the top-1,000 neurons 0.010-0.017
in MoEs vs 0.027-0.041 in dense models; 89 % of Qwen3-30B-A3B's top-100 neurons serve one task vs 65 % in Qwen3-4B. Agrees with
Herbst et al. (expert neurons less polysemantic, more so with sparser routing; Mixtral least) [herbst2026expert], the toy result
"The greater the number of experts, the less superposition" [chaudhari2025sparsity] and RAMP's distinct domain neuron sets
[zhou2026beyond]. Twist not in the literature: the MoEs need 1.5-4.8x (vs Qwen3-4B) and 2.4-3.6x (vs Mistral-7B) more neurons for
80 % of the SVA difference, and Mixtral's top 100 neurons hold 8 % of the |RelP| mass vs 15-17 % in Qwen3, OLMoE and the dense
models. Herbst et al. probe only tokens routed to an expert, which favours specificity by construction; our measure has no such
selection.

**3.5 Small knockout effects: consistent, and we add the dissociation.** Ours: single task-selected experts F = 0.004-0.036, own-
vs other-task dissociation, rank 1 in their layer, zero-mode = re-route, final-position-only knockout 0.91-0.96 of the all-position
effect, self-repair (a knockout loses only 0.30-0.47 of the expert's own direct write), and necessity much smaller than sufficiency
(knockout change / patch rescue 0.04-0.25). The literature predicts small single-expert effects in both families (section 1.4);
it does not separate re-routing, self-repair and redundancy, and only Command A+ tests selectivity (one of six families selective
[salomone2026modular]). Our Qwen3 and Mixtral single-expert necessities are of the same size, so the granularity contrast of Li et
al. [li2025decoding] does not appear at the single-expert level on our tasks.

**3.6 Routing frequency vs causal effect: consistent so far.** Frequency-matched random knockout sets cost about 0 (Phase 4); a
routing-weight ordering of experts ranks below every effect-based ordering in add-back (Phase 3); the frequent L19E006 is the
sink expert with negative specificity (Direction 3). The planned analysis A9 (routing statistics vs causal effect) extends Engmann et al. [engmann2026causal] to pairs, to Qwen3 and
Mixtral, and to rankings.

**3.7 Upcycling: the neuron-for-neuron correspondence is new.** Ours (Phase 6): every Mixtral layer-20 expert's neuron i best matches
Mistral-7B layer-20 MLP neuron i (100 % of 14,336 neurons, mutual), and the experts' top task neurons are the dense model's top
neurons (L20E000's top-10 WinoGrande neurons hold Mistral ranks 1, 2, 3, 5, 15, 14311, 8, 9, 7, 4); Mistral-7B and Mixtral split
attention vs MLP / MoE the same way on 10 of 10 cells (within +-0.10, Spearman 0.98); in Qwen2-57B-A14B the shared expert carries
0.43-0.77 of the MoE rescue. Prior evidence is weaker: flattened-matrix cosine about 0.6 to Mistral and a shared neuron order
*between* Mixtral experts (Kendall tau 0.75) [lo2025closer]; parallel Mistral / Mixtral gain curves [li2025decoding]; nobody has
shown index-for-index correspondence with the parent or inherited task neurons, and Mistral AI has not confirmed upcycling. This
turns "Mixtral is probably upcycled" (OpenMoE, OLMoE, Lo et al., Qwen2 report, Li et al.) into a measured fact at one layer and
explains why routing-level analyses see weak specialisation in Mixtral (experts that are perturbed copies of one FFN) while
patching still finds task-specific writers (the task neurons were already in the parent's FFN; routing decides which perturbed
copy writes them). The shared-expert share in Qwen2-57B matches the shared-expert dominance reported for DeepSeekMoE, Qwen1.5-MoE
and Gemma 4 [dai2024deepseekmoe; li2025decoding; shabalin2026transcoders].

**3.8 Methodological points the literature supports.** Precision matters for routing claims: several analyses run Mixtral in 8-bit
[herbst2026expert] or all models in fp8 [antoine2025pos] and gpt-oss ships MXFP4 experts; our bf16 noise floor (Qwen3 0.20 logits,
routing near-ties) and the Qwen2-57B bf16 failure (routing agreement with fp32 0.08) argue for reporting precision and repeat
noise; Xu et al. run fp32 and find much smaller gains in bf16 [xu2026beyond]. Expert indices: papers differ in zero- vs one-based
layer numbering (Standing Committee uses 1-based layers), so cross-paper identity claims need checking.

---

## 4. BibTeX

Keys follow authorYYYYword; arXiv metadata (titles, author lists truncated to eight authors plus "others") were taken from the arXiv API; venues are given only where the arXiv comment, the paper, the ACL Anthology or Semantic Scholar states one (the note field says which).

```bibtex
@misc{fedus2022switch,
  author = {William Fedus and Barret Zoph and Noam Shazeer},
  title = {{Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity}},
  year = {2021},
  eprint = {2101.03961},
  archivePrefix = {arXiv},
  note = {arXiv:2101.03961. JMLR (per arXiv comment)}
}
@misc{lepikhin2021gshard,
  author = {Dmitry Lepikhin and HyoukJoong Lee and Yuanzhong Xu and Dehao Chen and Orhan Firat and Yanping Huang and Maxim Krikun and Noam Shazeer and others},
  title = {{GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding}},
  year = {2020},
  eprint = {2006.16668},
  archivePrefix = {arXiv},
  note = {arXiv:2006.16668}
}
@misc{zoph2022stmoe,
  author = {Barret Zoph and Irwan Bello and Sameer Kumar and Nan Du and Yanping Huang and Jeff Dean and Noam Shazeer and William Fedus},
  title = {{ST-MoE: Designing Stable and Transferable Sparse Expert Models}},
  year = {2022},
  eprint = {2202.08906},
  archivePrefix = {arXiv},
  note = {arXiv:2202.08906}
}
@misc{roller2021hash,
  author = {Stephen Roller and Sainbayar Sukhbaatar and Arthur Szlam and Jason Weston},
  title = {{Hash Layers For Large Sparse Models}},
  year = {2021},
  eprint = {2106.04426},
  archivePrefix = {arXiv},
  note = {arXiv:2106.04426}
}
@misc{lewis2021base,
  author = {Mike Lewis and Shruti Bhosale and Tim Dettmers and Naman Goyal and Luke Zettlemoyer},
  title = {{BASE Layers: Simplifying Training of Large, Sparse Models}},
  year = {2021},
  eprint = {2103.16716},
  archivePrefix = {arXiv},
  note = {arXiv:2103.16716}
}
@misc{zhou2022expertchoice,
  author = {Yanqi Zhou and Tao Lei and Hanxiao Liu and Nan Du and Yanping Huang and Vincent Zhao and Andrew Dai and Zhifeng Chen and others},
  title = {{Mixture-of-Experts with Expert Choice Routing}},
  year = {2022},
  eprint = {2202.09368},
  archivePrefix = {arXiv},
  note = {arXiv:2202.09368}
}
@misc{riquelme2021vmoe,
  author = {Carlos Riquelme and Joan Puigcerver and Basil Mustafa and Maxim Neumann and Rodolphe Jenatton and André Susano Pinto and Daniel Keysers and Neil Houlsby},
  title = {{Scaling Vision with Sparse Mixture of Experts}},
  year = {2021},
  eprint = {2106.05974},
  archivePrefix = {arXiv},
  note = {arXiv:2106.05974}
}
@misc{kudugunta2021taskmoe,
  author = {Sneha Kudugunta and Yanping Huang and Ankur Bapna and Maxim Krikun and Dmitry Lepikhin and Minh-Thang Luong and Orhan Firat},
  title = {{Beyond Distillation: Task-level Mixture-of-Experts for Efficient Inference}},
  year = {2021},
  eprint = {2110.03742},
  archivePrefix = {arXiv},
  note = {arXiv:2110.03742. Findings of EMNLP 2021}
}
@misc{nllb2022nllb,
  author = {NLLB Team and Marta R. Costa-jussà and James Cross and Onur Çelebi and Maha Elbayad and Kenneth Heafield and Kevin Heffernan and Elahe Kalbassi and others},
  title = {{No Language Left Behind: Scaling Human-Centered Machine Translation}},
  year = {2022},
  eprint = {2207.04672},
  archivePrefix = {arXiv},
  note = {arXiv:2207.04672}
}
@misc{chen2022understanding,
  author = {Zixiang Chen and Yihe Deng and Yue Wu and Quanquan Gu and Yuanzhi Li},
  title = {{Towards Understanding Mixture of Experts in Deep Learning}},
  year = {2022},
  eprint = {2208.02813},
  archivePrefix = {arXiv},
  note = {arXiv:2208.02813}
}
@misc{zhang2022moefication,
  author = {Zhengyan Zhang and Yankai Lin and Zhiyuan Liu and Peng Li and Maosong Sun and Jie Zhou},
  title = {{MoEfication: Transformer Feed-forward Layers are Mixtures of Experts}},
  year = {2021},
  eprint = {2110.01786},
  archivePrefix = {arXiv},
  note = {arXiv:2110.01786. Findings of ACL 2022}
}
@misc{zhang2023modularity,
  author = {Zhengyan Zhang and Zhiyuan Zeng and Yankai Lin and Chaojun Xiao and Xiaozhi Wang and Xu Han and Zhiyuan Liu and Ruobing Xie and others},
  title = {{Emergent Modularity in Pre-trained Transformers}},
  year = {2023},
  eprint = {2305.18390},
  archivePrefix = {arXiv},
  note = {arXiv:2305.18390. Findings of ACL 2023}
}
@misc{komatsuzaki2022upcycling,
  author = {Aran Komatsuzaki and Joan Puigcerver and James Lee-Thorp and Carlos Riquelme Ruiz and Basil Mustafa and Joshua Ainslie and Yi Tay and Mostafa Dehghani and others},
  title = {{Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints}},
  year = {2022},
  eprint = {2212.05055},
  archivePrefix = {arXiv},
  note = {arXiv:2212.05055}
}
@misc{jiang2024mixtral,
  author = {Albert Q. Jiang and Alexandre Sablayrolles and Antoine Roux and Arthur Mensch and Blanche Savary and Chris Bamford and Devendra Singh Chaplot and Diego de las Casas and others},
  title = {{Mixtral of Experts}},
  year = {2024},
  eprint = {2401.04088},
  archivePrefix = {arXiv},
  note = {arXiv:2401.04088}
}
@misc{xue2024openmoe,
  author = {Fuzhao Xue and Zian Zheng and Yao Fu and Jinjie Ni and Zangwei Zheng and Wangchunshu Zhou and Yang You},
  title = {{OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models}},
  year = {2024},
  eprint = {2402.01739},
  archivePrefix = {arXiv},
  note = {arXiv:2402.01739}
}
@misc{dai2024deepseekmoe,
  author = {Damai Dai and Chengqi Deng and Chenggang Zhao and R. X. Xu and Huazuo Gao and Deli Chen and Jiashi Li and Wangding Zeng and others},
  title = {{DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models}},
  year = {2024},
  eprint = {2401.06066},
  archivePrefix = {arXiv},
  note = {arXiv:2401.06066. ACL 2024}
}
@misc{deepseekai2024v2,
  author = {DeepSeek-AI and Aixin Liu and Bei Feng and Bin Wang and Bingxuan Wang and Bo Liu and Chenggang Zhao and Chengqi Dengr and others},
  title = {{DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model}},
  year = {2024},
  eprint = {2405.04434},
  archivePrefix = {arXiv},
  note = {arXiv:2405.04434}
}
@misc{deepseekai2024v3,
  author = {DeepSeek-AI and Aixin Liu and Bei Feng and Bing Xue and Bingxuan Wang and Bochao Wu and Chengda Lu and Chenggang Zhao and others},
  title = {{DeepSeek-V3 Technical Report}},
  year = {2024},
  eprint = {2412.19437},
  archivePrefix = {arXiv},
  note = {arXiv:2412.19437}
}
@misc{muennighoff2025olmoe,
  author = {Niklas Muennighoff and Luca Soldaini and Dirk Groeneveld and Kyle Lo and Jacob Morrison and Sewon Min and Weijia Shi and Pete Walsh and others},
  title = {{OLMoE: Open Mixture-of-Experts Language Models}},
  year = {2024},
  eprint = {2409.02060},
  archivePrefix = {arXiv},
  note = {arXiv:2409.02060}
}
@misc{liu2024grin,
  author = {Liyuan Liu and Young Jin Kim and Shuohang Wang and Chen Liang and Yelong Shen and Hao Cheng and Xiaodong Liu and Masahiro Tanaka and others},
  title = {{GRIN: GRadient-INformed MoE}},
  year = {2024},
  eprint = {2409.12136},
  archivePrefix = {arXiv},
  note = {arXiv:2409.12136}
}
@misc{abdin2024phi3,
  author = {Marah Abdin and Jyoti Aneja and Hany Awadalla and Ahmed Awadallah and Ammar Ahmad Awan and Nguyen Bach and Amit Bahree and Arash Bakhtiari and others},
  title = {{Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone}},
  year = {2024},
  eprint = {2404.14219},
  archivePrefix = {arXiv},
  note = {arXiv:2404.14219}
}
@misc{yang2024qwen2,
  author = {An Yang and Baosong Yang and Binyuan Hui and Bo Zheng and Bowen Yu and Chang Zhou and Chengpeng Li and Chengyuan Li and others},
  title = {{Qwen2 Technical Report}},
  year = {2024},
  eprint = {2407.10671},
  archivePrefix = {arXiv},
  note = {arXiv:2407.10671}
}
@misc{yang2025qwen3,
  author = {An Yang and Anfeng Li and Baosong Yang and Beichen Zhang and Binyuan Hui and Bo Zheng and Bowen Yu and Chang Gao and others},
  title = {{Qwen3 Technical Report}},
  year = {2025},
  eprint = {2505.09388},
  archivePrefix = {arXiv},
  note = {arXiv:2505.09388}
}
@misc{openai2025gptoss,
  author = {OpenAI and Sandhini Agarwal and Lama Ahmad and Jason Ai and Sam Altman and Andy Applebaum and Edwin Arbus and others},
  title = {{gpt-oss-120b \& gpt-oss-20b Model Card}},
  year = {2025},
  eprint = {2508.10925},
  archivePrefix = {arXiv},
  note = {arXiv:2508.10925}
}
@misc{shen2024jetmoe,
  author = {Yikang Shen and Zhen Guo and Tianle Cai and Zengyi Qin},
  title = {{JetMoE: Reaching Llama2 Performance with 0.1M Dollars}},
  year = {2024},
  eprint = {2404.07413},
  archivePrefix = {arXiv},
  note = {arXiv:2404.07413}
}
@misc{lieber2024jamba,
  author = {Opher Lieber and Barak Lenz and Hofit Bata and Gal Cohen and Jhonathan Osin and Itay Dalmedigos and Erez Safahi and Shaked Meirom and others},
  title = {{Jamba: A Hybrid Transformer-Mamba Language Model}},
  year = {2024},
  eprint = {2403.19887},
  archivePrefix = {arXiv},
  note = {arXiv:2403.19887}
}
@misc{jambateam2024jamba15,
  author = {Jamba Team and Barak Lenz and Alan Arazi and Amir Bergman and Avshalom Manevich and Barak Peleg and Ben Aviram and Chen Almagor and others},
  title = {{Jamba-1.5: Hybrid Transformer-Mamba Models at Scale}},
  year = {2024},
  eprint = {2408.12570},
  archivePrefix = {arXiv},
  note = {arXiv:2408.12570}
}
@misc{wei2024skywork,
  author = {Tianwen Wei and Bo Zhu and Liang Zhao and Cheng Cheng and Biye Li and Weiwei Lü and Peng Cheng and Jianhao Zhang and others},
  title = {{Skywork-MoE: A Deep Dive into Training Techniques for Mixture-of-Experts Language Models}},
  year = {2024},
  eprint = {2406.06563},
  archivePrefix = {arXiv},
  note = {arXiv:2406.06563}
}
@misc{sun2024hunyuan,
  author = {Xingwu Sun and Yanfeng Chen and Yiqing Huang and Ruobing Xie and Jiaqi Zhu and Kai Zhang and Shuaipeng Li and Zhen Yang and others},
  title = {{Hunyuan-Large: An Open-Source MoE Model with 52 Billion Activated Parameters by Tencent}},
  year = {2024},
  eprint = {2411.02265},
  archivePrefix = {arXiv},
  note = {arXiv:2411.02265}
}
@misc{kimiteam2025k2,
  author = {Kimi Team and Yifan Bai and Yiping Bao and Y. Charles and Cheng Chen and Guanduo Chen and Haiting Chen and Huarong Chen and others},
  title = {{Kimi K2: Open Agentic Intelligence}},
  year = {2025},
  eprint = {2507.20534},
  archivePrefix = {arXiv},
  note = {arXiv:2507.20534}
}
@misc{kimiteam2026k3,
  author = {Kimi Team and Tongtong Bai and Yifan Bai and Yiping Bao and M. C. and Jianfeng Cai and Xinyuan Cai and Peizhou Cao and others},
  title = {{Kimi K3: Open Frontier Intelligence}},
  year = {2026},
  eprint = {2607.24653},
  archivePrefix = {arXiv},
  note = {arXiv:2607.24653}
}
@misc{glm2025glm45,
  author = {GLM-4. 5 Team and Aohan Zeng and Xin Lv and Qinkai Zheng and Zhenyu Hou and Bin Chen and Chengxing Xie and others},
  title = {{GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models}},
  year = {2025},
  eprint = {2508.06471},
  archivePrefix = {arXiv},
  note = {arXiv:2508.06471}
}
@misc{gemmateam2026gemma4,
  author = {Gemma Team and Sherif El Abd and Vaibhav Aggarwal and Robin Algayres and Alek Andreev and Olivier Bachem and Ian Ballantyne and Cormac Brick and others},
  title = {{Gemma 4 Technical Report}},
  year = {2026},
  eprint = {2607.02770},
  archivePrefix = {arXiv},
  note = {arXiv:2607.02770}
}
@misc{fan2024empirical,
  author = {Dongyang Fan and Bettina Messmer and Martin Jaggi},
  title = {{Towards an empirical understanding of MoE design choices}},
  year = {2024},
  eprint = {2402.13089},
  archivePrefix = {arXiv},
  note = {arXiv:2402.13089}
}
@misc{krajewski2024scaling,
  author = {Jakub Krajewski and Jan Ludziejewski and Kamil Adamczewski and Maciej Pióro and Michał Krutul and Szymon Antoniak and Kamil Ciebiera and Krystian Król and others},
  title = {{Scaling Laws for Fine-Grained Mixture of Experts}},
  year = {2024},
  eprint = {2402.07871},
  archivePrefix = {arXiv},
  note = {arXiv:2402.07871}
}
@misc{jelassi2024parrots,
  author = {Samy Jelassi and Clara Mohri and David Brandfonbrener and Alex Gu and Nikhil Vyas and Nikhil Anand and David Alvarez-Melis and Yuanzhi Li and others},
  title = {{Mixture of Parrots: Experts improve memorization more than reasoning}},
  year = {2024},
  eprint = {2410.19034},
  archivePrefix = {arXiv},
  note = {arXiv:2410.19034}
}
@misc{li2024embedding,
  author = {Ziyue Li and Tianyi Zhou},
  title = {{Your Mixture-of-Experts LLM Is Secretly an Embedding Model For Free}},
  year = {2024},
  eprint = {2410.10814},
  archivePrefix = {arXiv},
  note = {arXiv:2410.10814}
}
@misc{yao2024exflow,
  author = {Jinghan Yao and Quentin Anthony and Aamir Shafi and Hari Subramoni and Dhabaleswar K. and Panda},
  title = {{Exploiting Inter-Layer Expert Affinity for Accelerating Mixture-of-Experts Model Inference}},
  year = {2024},
  eprint = {2401.08383},
  archivePrefix = {arXiv},
  note = {arXiv:2401.08383}
}
@misc{park2025monet,
  author = {Jungwoo Park and Young Jin Ahn and Kee-Eung Kim and Jaewoo Kang},
  title = {{Monet: Mixture of Monosemantic Experts for Transformers}},
  year = {2024},
  eprint = {2412.04139},
  archivePrefix = {arXiv},
  note = {arXiv:2412.04139}
}
@misc{yang2025moex,
  author = {Xingyi Yang and Constantin Venhoff and Ashkan Khakzar and Christian Schroeder de Witt and Puneet K. Dokania and Adel Bibi and Philip Torr},
  title = {{Mixture of Experts Made Intrinsically Interpretable}},
  year = {2025},
  eprint = {2503.07639},
  archivePrefix = {arXiv},
  note = {arXiv:2503.07639}
}
@misc{lo2025closer,
  author = {Ka Man Lo and Zeyu Huang and Zihan Qiu and Zili Wang and Jie Fu},
  title = {{A Closer Look into Mixture-of-Experts in Large Language Models}},
  year = {2024},
  eprint = {2406.18219},
  archivePrefix = {arXiv},
  note = {arXiv:2406.18219. Findings of NAACL 2025}
}
@misc{herbst2026expert,
  author = {Jeremy Herbst and Stefan Wermter and Jae Hee Lee},
  title = {{The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level}},
  year = {2026},
  eprint = {2604.02178},
  archivePrefix = {arXiv},
  note = {arXiv:2604.02178. ICML 2026 (per arXiv comment)}
}
@misc{lasy2026routerinterp,
  author = {Ilya Lasy and Nora Yinuo Cai and Kola Ayonrinde},
  title = {{RouterInterp: Understanding Superposed Specialisation in Mixture of Experts Routing}},
  year = {2026},
  eprint = {2610.11775},
  archivePrefix = {arXiv},
  note = {arXiv:2610.11775. ICML 2026 (per arXiv comment)}
}
@misc{olson2025probing,
  author = {Matthew Lyle Olson and Neale Ratzlaff and Musashi Hinck and Man Luo and Sungduk Yu and Chendi Xue and Vasudev Lal},
  title = {{Probing Semantic Routing in Large Mixture-of-Expert Models}},
  year = {2025},
  eprint = {2502.10928},
  archivePrefix = {arXiv},
  note = {arXiv:2502.10928. EMNLP 2025 (per Semantic Scholar)}
}
@misc{antoine2025pos,
  author = {Elie Antoine and Frédéric Béchet and Philippe Langlais},
  title = {{Part-Of-Speech Sensitivity of Routers in Mixture of Experts Models}},
  year = {2024},
  eprint = {2412.16971},
  archivePrefix = {arXiv},
  note = {arXiv:2412.16971. COLING 2025}
}
@misc{arnold2024routing,
  author = {Stefan Arnold and Marian Fietta and Dilara Yesilbas},
  title = {{Routing in Sparsely-gated Language Models responds to Context}},
  year = {2024},
  eprint = {2409.14107},
  archivePrefix = {arXiv},
  note = {arXiv:2409.14107}
}
@misc{wang2026myth,
  author = {Xi Wang and Soufiane Hayou and Eric Nalisnick},
  title = {{The Myth of Expert Specialization in MoEs: Why Routing Reflects Geometry, Not Necessarily Domain Expertise}},
  year = {2026},
  eprint = {2604.09780},
  archivePrefix = {arXiv},
  note = {arXiv:2604.09780}
}
@misc{do2026domain,
  author = {Giang Do and Hung Le and Truyen Tran},
  title = {{Do Domain-specific Experts exist in MoE-based LLMs?}},
  year = {2026},
  eprint = {2604.05267},
  archivePrefix = {arXiv},
  note = {arXiv:2604.05267}
}
@misc{wang2026committee,
  author = {Yan Wang and Yitao Xu and Nanhan Shen and Jinyan Su and Jimin Huang and Zining Zhu},
  title = {{The Illusion of Specialization: Unveiling the Domain-Invariant "Standing Committee" in Mixture-of-Experts Models}},
  year = {2026},
  eprint = {2601.03425},
  archivePrefix = {arXiv},
  note = {arXiv:2601.03425. ACL 2026 (per arXiv comment)}
}
@misc{chaudhari2025sparsity,
  author = {Marmik Chaudhari and Jeremi Nuer and Rome Thorstenson},
  title = {{Sparsity and Superposition in Mixture of Experts}},
  year = {2025},
  eprint = {2510.23671},
  archivePrefix = {arXiv},
  note = {arXiv:2510.23671}
}
@misc{zhuo2026sae,
  author = {Anyuan Zhuo and Shaohua Zhang and Yuan Lin and Pinyan Lu},
  title = {{SAE Interprets MoE: Sparse AutoEncoders Reveal That MoE Experts Exhibit Human-Interpretable Fine-Grained Specialization}},
  year = {2026},
  eprint = {2611.08089},
  archivePrefix = {arXiv},
  note = {arXiv:2611.08089}
}
@misc{ye2026paths,
  author = {Charles Ye and Bo Yuan and Lee Sharkey},
  title = {{Polysemantic Experts, Monosemantic Paths: Routing as Control in MoEs}},
  year = {2026},
  eprint = {2604.17837},
  archivePrefix = {arXiv},
  note = {arXiv:2604.17837}
}
@misc{zhou2026beyond,
  author = {Zhenhong Zhou and Mao Zheng and Mingyang Song and Qiankun Li and Kun Wang and Junfeng Fang},
  title = {{Understanding Mixture-of-Experts Language Models Beyond Expert Boundaries}},
  year = {2026},
  eprint = {2611.13975},
  archivePrefix = {arXiv},
  note = {arXiv:2611.13975}
}
@misc{wang2026dbes,
  author = {Jing Wang and Hongxuan Lu and Jazze Young and Shu Wang and Zhimin Xin},
  title = {{DBES: A Systematic Benchmark and Metric Suite for Evaluating Expert Specialization in Large-Scale MoEs}},
  year = {2026},
  eprint = {2605.18498},
  archivePrefix = {arXiv},
  note = {arXiv:2605.18498}
}
@misc{chaudhari2026crosscoders,
  author = {Marmik Chaudhari and Nishkal Hundia and Idhant Gulati},
  title = {{Sparse Crosscoders for diffing MoEs and Dense models}},
  year = {2026},
  eprint = {2603.05805},
  archivePrefix = {arXiv},
  note = {arXiv:2603.05805}
}
@misc{tsao2026huffman,
  author = {Ching-Chieh Tsao and Zhuoyi Lin and Wenya Wang},
  title = {{Is MoE Routing a Huffman Code? Discovering the Frequency-Diversity Law in Chain-of-Thought}},
  year = {2026},
  eprint = {2607.20427},
  archivePrefix = {arXiv},
  note = {arXiv:2607.20427}
}
@misc{chen2026effectiverank,
  author = {Kang Chen and Sihan Zhao and Yixin Cao and Yu-Gang Jiang},
  title = {{From Concentration to Differentiation and Back: Routing Effective Rank in MoE Reasoning Cohorts}},
  year = {2026},
  eprint = {2609.06403},
  archivePrefix = {arXiv},
  note = {arXiv:2609.06403}
}
@misc{hu2026activated,
  author = {Guimin Hu and Meng Li and Qiwei Peng and Lijie Hu and Boyan Xu and Ruichu Cai},
  title = {{What Gets Activated: Uncovering Domain and Driver Experts in MoE Language Models}},
  year = {2026},
  eprint = {2601.10159},
  archivePrefix = {arXiv},
  note = {arXiv:2601.10159}
}
@misc{ying2025beyond,
  author = {Jiahao Ying and Mingbao Lin and Qianru Sun and Yixin Cao},
  title = {{Beyond Benchmarks: Understanding Mixture-of-Experts Models through Internal Mechanisms}},
  year = {2025},
  eprint = {2509.23933},
  archivePrefix = {arXiv},
  note = {arXiv:2509.23933}
}
@misc{zhou2024core,
  author = {Xin Zhou and Ping Nie and Yiwen Guo and Haojie Wei and Zhanqiu Zhang and Pasquale Minervini and Ruotian Ma and Tao Gui and others},
  title = {{Unveiling and Consulting Core Experts in Retrieval-Augmented MoE-based LLMs}},
  year = {2024},
  eprint = {2410.15438},
  archivePrefix = {arXiv},
  note = {arXiv:2410.15438. EMNLP 2024 (per Semantic Scholar)}
}
@misc{hernanz2026muon,
  author = {Marcos Hernanz},
  title = {{Muon Makes the First Mixture-of-Experts Layer Harder to Balance}},
  year = {2026},
  eprint = {2610.37914},
  archivePrefix = {arXiv},
  note = {arXiv:2610.37914}
}
@misc{qiu2025demons,
  author = {Zihan Qiu and Zeyu Huang and Bo Zheng and Kaiyue Wen and Zekun Wang and Rui Men and Ivan Titov and Dayiheng Liu and others},
  title = {{Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models}},
  year = {2025},
  eprint = {2501.11873},
  archivePrefix = {arXiv},
  note = {arXiv:2501.11873. ACL 2025 (per Semantic Scholar)}
}
@misc{zheng2026rise,
  author = {Kening Zheng and Wei-Chieh Huang and Jiahao Huo and Zhonghao Li and Henry Peng Zou and Yibo Yan and Xin Zou and Jungang Li and others},
  title = {{Unveiling Language Routing Isolation in Multilingual MoE Models for Interpretable Subnetwork Adaptation}},
  year = {2026},
  eprint = {2604.03592},
  archivePrefix = {arXiv},
  note = {arXiv:2604.03592}
}
@misc{martin2026translation,
  author = {Liu O. Martin and Lucas Bandarkar and Nanyun Peng},
  title = {{Extracting Small Translation Specialists from LLMs by Aggressively Pruning Experts}},
  year = {2026},
  eprint = {2605.28042},
  archivePrefix = {arXiv},
  note = {arXiv:2605.28042. EMNLP 2026 (per Semantic Scholar)}
}
@misc{jiang2026unsafe,
  author = {Yukun Jiang and Hai Huang and Mingjie Li and Yage Zhang and Michael Backes and Yang Zhang},
  title = {{Sparse Models, Sparse Safety: Unsafe Routes in Mixture-of-Experts LLMs}},
  year = {2026},
  eprint = {2602.08621},
  archivePrefix = {arXiv},
  note = {arXiv:2602.08621}
}
@misc{wang2026emo,
  author = {Ryan Wang and Akshita Bhagia and Sewon Min},
  title = {{EMO: Pretraining Mixture of Experts for Emergent Modularity}},
  year = {2026},
  eprint = {2605.06663},
  archivePrefix = {arXiv},
  note = {arXiv:2605.06663}
}
@misc{wang2026signatures,
  author = {Fei Wang and Baochun Li and Bo Li},
  title = {{Characterizing Recoverable Expert-Utilization Signatures in Fine-Tuned Mixture-of-Experts LLMs}},
  year = {2026},
  eprint = {2610.41039},
  archivePrefix = {arXiv},
  note = {arXiv:2610.41039}
}
@misc{engmann2026causal,
  author = {Leonard Engmann and Christian Medeiros Adriano and Holger Giese},
  title = {{From Observation to Intervention: A Causal Audit of Expert Importance in Mixture-of-Experts Models}},
  year = {2026},
  eprint = {2606.10703},
  archivePrefix = {arXiv},
  note = {arXiv:2606.10703}
}
@misc{li2025decoding,
  author = {Junzhuo Li and Bo Wang and Xiuze Zhou and Peijie Jiang and Jia Liu and Xuming Hu},
  title = {{Decoding Knowledge Attribution in Mixture-of-Experts: A Framework of Basic-Refinement Collaboration and Efficiency Analysis}},
  year = {2025},
  eprint = {2505.24593},
  archivePrefix = {arXiv},
  note = {arXiv:2505.24593. ACL 2025 (long paper 1093, ACL Anthology)}
}
@misc{fayyaz2026steermoe,
  author = {Mohsen Fayyaz and Ali Modarressi and Hanieh Deilamsalehy and Franck Dernoncourt and Ryan Rossi and Trung Bui and Hinrich Schütze and Nanyun Peng},
  title = {{Steering MoE LLMs via Expert (De)Activation}},
  year = {2025},
  eprint = {2509.09660},
  archivePrefix = {arXiv},
  note = {arXiv:2509.09660. ICLR 2026 (per Semantic Scholar)}
}
@misc{athmaram2026routing,
  author = {Mukund Athmaram and Manoj Rao and Liang Ma},
  title = {{What MoE Routing Controls: Causal Interventions on Expert Trajectories}},
  year = {2026},
  eprint = {2611.22120},
  archivePrefix = {arXiv},
  note = {arXiv:2611.22120. NeurIPS 2026 workshop Interpretability as a Science (per the paper)}
}
@misc{siddiky2026frequency,
  author = {Md Nurul Absar Siddiky and Liuwan Zhu and Yingfei Dong},
  title = {{Frequency Is Not Sensitivity Identifying Safety-Sensitive Experts in Sparse MoE LLM}},
  year = {2026},
  eprint = {2610.02910},
  archivePrefix = {arXiv},
  note = {arXiv:2610.02910}
}
@misc{siddiky2026mixtralsafety,
  author = {Md Nurul Absar Siddiky},
  title = {{Safety-Oriented Routing Analysis of Mixtral MoE Under Benign and Harmful Prompts}},
  year = {2026},
  eprint = {2605.24270},
  archivePrefix = {arXiv},
  note = {arXiv:2605.24270}
}
@misc{salomone2026modular,
  author = {Tony Salomone and Deep Gandhi and Ali Asaria},
  title = {{How Modular Is a Frontier Mixture-of-Experts? A Pre-registered Causal Test in Which Apparent Expert Modularity Mostly Dissolves}},
  year = {2026},
  eprint = {2606.25092},
  archivePrefix = {arXiv},
  note = {arXiv:2606.25092}
}
@misc{caruzzo2026divergence,
  author = {Cedric Caruzzo and Donggeun Yoo and Tae Soo Kim},
  title = {{Routing Divergence Is Not Evidence of Behavioral Influence in Same-Weight MoE Self-Distillation}},
  year = {2026},
  eprint = {2608.15787},
  archivePrefix = {arXiv},
  note = {arXiv:2608.15787}
}
@misc{kompella2026refusal,
  author = {Ramakrishna P. Kompella and Aadit Mahajan},
  title = {{Decided Upstream, Written Late: Locating and Pricing the Cross-Lingual Refusal Circuit of a Multilingual MoE}},
  year = {2026},
  eprint = {2608.08032},
  archivePrefix = {arXiv},
  note = {arXiv:2608.08032. COLM 2026 workshop (per arXiv comment)}
}
@misc{dahlke2025mote,
  author = {Robert Dahlke and Henrik Klagges and Dan Zecha and Benjamin Merkel and Sven Rohr and Fabian Klemm},
  title = {{Mixture of Tunable Experts -- Behavior Modification of DeepSeek-R1 at Inference Time}},
  year = {2025},
  eprint = {2502.11096},
  archivePrefix = {arXiv},
  note = {arXiv:2502.11096}
}
@misc{wang2025rice,
  author = {Mengru Wang and Xingyu Chen and Yue Wang and Zhiwei He and Jiahao Xu and Tian Liang and Qiuzhi Liu and Yunzhi Yao and others},
  title = {{Two Experts Are All You Need for Steering Thinking: Reinforcing Cognitive Effort in MoE Reasoning Models Without Additional Training}},
  year = {2025},
  eprint = {2505.14681},
  archivePrefix = {arXiv},
  note = {arXiv:2505.14681. NeurIPS 2025 (per Semantic Scholar)}
}
@misc{lai2025safex,
  author = {Zhenglin Lai and Mengyao Liao and Bingzhe Wu and Dong Xu and Zebin Zhao and Zhihang Yuan and Chao Fan and Jianqiang Li},
  title = {{SAFEx: Analyzing Vulnerabilities of MoE-Based LLMs via Stable Safety-critical Expert Identification}},
  year = {2025},
  eprint = {2506.17368},
  archivePrefix = {arXiv},
  note = {arXiv:2506.17368}
}
@misc{telintelo2026lobotomy,
  author = {Jona te Lintelo and Lichao Wu and Stjepan Picek},
  title = {{Large Language Lobotomy: Jailbreaking Mixture-of-Experts via Expert Silencing}},
  year = {2026},
  eprint = {2602.08741},
  archivePrefix = {arXiv},
  note = {arXiv:2602.08741}
}
@misc{bandarkar2026multilingual,
  author = {Lucas Bandarkar and Chenyuan Yang and Mohsen Fayyaz and Junlin Hu and Nanyun Peng},
  title = {{Multilingual Routing in Mixture-of-Experts}},
  year = {2025},
  eprint = {2510.04694},
  archivePrefix = {arXiv},
  note = {arXiv:2510.04694. ICLR 2026}
}
@misc{chen2026multilingualism,
  author = {Yuxin Chen and Zhengzhou Cai and Xiangtian Ji and Weixiang Zhao and An Zhang and Xiang Wang and Tat-Seng Chua},
  title = {{Understanding Multilingualism in Mixture-of-Experts LLMs: Routing Mechanism, Expert Specialization, and Layerwise Steering}},
  year = {2026},
  eprint = {2601.14050},
  archivePrefix = {arXiv},
  note = {arXiv:2601.14050}
}
@misc{bandarkar2026knowledge,
  author = {Lucas Bandarkar and Alan Ansell and Trevor Cohn},
  title = {{Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency}},
  year = {2026},
  eprint = {2603.17102},
  archivePrefix = {arXiv},
  note = {arXiv:2603.17102. NeurIPS 2026 (per arXiv comment)}
}
@misc{bai2025faithfulness,
  author = {Jun Bai and Minghao Tong and Yang Liu and Zixia Jia and Zilong Zheng},
  title = {{Understanding and Leveraging the Expert Specialization of Context Faithfulness in Mixture-of-Experts LLMs}},
  year = {2025},
  eprint = {2508.19594},
  archivePrefix = {arXiv},
  note = {arXiv:2508.19594. EMNLP 2025 (per arXiv comment)}
}
@misc{jin2026rex,
  author = {Cheng Jin and Zhongtian Ma and Xiao Wang and Han Qi and Xiaoyu Wen and Xiang Wang and Youbang Sun and Xia Hu and others},
  title = {{Towards Architectural-Level Safety Control: Relocating Hazardous Knowledge into Removable Experts in Mixture-of-Experts Models}},
  year = {2026},
  eprint = {2610.25791},
  archivePrefix = {arXiv},
  note = {arXiv:2610.25791}
}
@misc{islam2026personalization,
  author = {Sekh Mainul Islam and Pepa Atanasova and Isabelle Augenstein},
  title = {{Explaining the Roles of Experts in Mixture-of-Experts LLMs for Personalization}},
  year = {2026},
  eprint = {2610.22127},
  archivePrefix = {arXiv},
  note = {arXiv:2610.22127}
}
@misc{xu2026beyond,
  author = {Zhen Xu and Zitao Zhang and Kevin Zhao and Xuefeng Liu},
  title = {{Understanding MoE Decisions Beyond Gradients}},
  year = {2026},
  eprint = {2611.26075},
  archivePrefix = {arXiv},
  note = {arXiv:2611.26075}
}
@misc{shabalin2026transcoders,
  author = {Stepan Shabalin and Mateusz Piotrowski},
  title = {{Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise}},
  year = {2026},
  eprint = {2610.24521},
  archivePrefix = {arXiv},
  note = {arXiv:2610.24521. NeurIPS 2026 InterpScience workshop (per arXiv comment)}
}
@misc{du2026routeverify,
  author = {Yucheng Du and Ryan A. Rossi and Xiyang Hu},
  title = {{RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models}},
  year = {2026},
  eprint = {2611.25780},
  archivePrefix = {arXiv},
  note = {arXiv:2611.25780}
}
@misc{yoon2026misrouted,
  author = {Youngsik Yoon and Siwei Wang and Wei Chen and Jungseul Ok},
  title = {{When Are Experts Misrouted? Counterfactual Routing Analysis in Mixture-of-Experts Language Models}},
  year = {2026},
  eprint = {2605.07260},
  archivePrefix = {arXiv},
  note = {arXiv:2605.07260}
}
@misc{ternovtsii2026geometric,
  author = {Ivan Ternovtsii and Yurii Bilak},
  title = {{Geometric Routing Enables Causal Expert Control in Mixture of Experts}},
  year = {2026},
  eprint = {2604.14434},
  archivePrefix = {arXiv},
  note = {arXiv:2604.14434}
}
@misc{ternovtsii2026equifinality,
  author = {Ivan Ternovtsii and Yurii Bilak},
  title = {{Equifinality in Mixture of Experts: Routing Topology Does Not Determine Language Modeling Quality}},
  year = {2026},
  eprint = {2604.14419},
  archivePrefix = {arXiv},
  note = {arXiv:2604.14419}
}
@misc{ahrac2026geometry,
  author = {Sagi Ahrac and Noya Hochwald and Mor Geva},
  title = {{Routers Learn the Geometry of Their Experts: Geometric Coupling in Sparse Mixture-of-Experts}},
  year = {2026},
  eprint = {2605.12476},
  archivePrefix = {arXiv},
  note = {arXiv:2605.12476}
}
@misc{tang2025collaboration,
  author = {Yuanbo Tang and Yan Tang and Naifan Zhang and Meixuan Chen and Yang Li},
  title = {{Unveiling Hidden Collaboration within Mixture-of-Experts in Large Language Models}},
  year = {2025},
  eprint = {2504.12359},
  archivePrefix = {arXiv},
  note = {arXiv:2504.12359}
}
@misc{su2026superexperts,
  author = {Zunhai Su and Qingyuan Li and Hao Zhang and Weihao Ye and Qibo Xue and YuLei Qian and Yuchen Xie and Ngai Wong and others},
  title = {{Unveiling Super Experts in Mixture-of-Experts Large Language Models}},
  year = {2025},
  eprint = {2507.23279},
  archivePrefix = {arXiv},
  note = {arXiv:2507.23279. ICLR 2026 (per arXiv comment)}
}
@misc{reblitzrichardson2026dilution,
  author = {Orion Reblitz-Richardson},
  title = {{Output Dilution: Redundant but Fragile Representations in MoE Models}},
  year = {2026},
  eprint = {2608.25231},
  archivePrefix = {arXiv},
  note = {arXiv:2608.25231}
}
@misc{lu2026expertaware,
  author = {Yuetian Lu and Ali Modarressi and Yihong Liu and Hinrich Schütze},
  title = {{Expert-Aware Causal Tracing of Factual Recall in Sparse MoE Language Models}},
  year = {2026},
  eprint = {2606.03780},
  archivePrefix = {arXiv},
  note = {arXiv:2606.03780. EMNLP 2026 (per Semantic Scholar)}
}
@misc{lu2024notall,
  author = {Xudong Lu and Qi Liu and Yuhui Xu and Aojun Zhou and Siyuan Huang and Bo Zhang and Junchi Yan and Hongsheng Li},
  title = {{Not All Experts are Equal: Efficient Expert Pruning and Skipping for Mixture-of-Experts Large Language Models}},
  year = {2024},
  eprint = {2402.14800},
  archivePrefix = {arXiv},
  note = {arXiv:2402.14800. ACL 2024}
}
@misc{jaiswal2025fantastic,
  author = {Ajay Jaiswal and Jianyu Wang and Yixiao Li and Pingzhi Li and Tianlong Chen and Zhangyang Wang and Chong Wang and Ruoming Pang and others},
  title = {{Finding Fantastic Experts in MoEs: A Unified Study for Expert Dropping Strategies and Observations}},
  year = {2025},
  eprint = {2504.05586},
  archivePrefix = {arXiv},
  note = {arXiv:2504.05586}
}
@misc{lasby2025reap,
  author = {Mike Lasby and Ivan Lazarevich and Nish Sinnadurai and Sean Lie and Yani Ioannou and Vithursan Thangarasa},
  title = {{REAP the Experts: Why Pruning Prevails for One-Shot MoE compression}},
  year = {2025},
  eprint = {2510.13999},
  archivePrefix = {arXiv},
  note = {arXiv:2510.13999}
}
@misc{chen2026twothirds,
  author = {Yuanteng Chen and Qiwei Lai and Chen Tianqi and Peisong Wang and Yuantian Shao and Nanxin Zeng and Zhilei Liu and Chuangyi Li and others},
  title = {{You Only Need 2/3 of the Chosen Experts: An Empirical Study of Dynamic Expert Pruning in Fine-Grained MoE LLMs}},
  year = {2026},
  eprint = {2609.25809},
  archivePrefix = {arXiv},
  note = {arXiv:2609.25809}
}
@misc{chen2026halving,
  author = {Xing Chen and Hengshuai Yao},
  title = {{Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models}},
  year = {2026},
  eprint = {2609.04575},
  archivePrefix = {arXiv},
  note = {arXiv:2609.04575}
}
@misc{steimle2026skip,
  author = {Jakob Steimle and Thomas Elsken and Daniel Ehrhardt and Lukas Rinder and Daniel Cremers and Xi Wang},
  title = {{Don't Skip the Baseline: A Controlled Comparison of Dynamic Expert Skipping in MoEs}},
  year = {2026},
  eprint = {2610.28369},
  archivePrefix = {arXiv},
  note = {arXiv:2610.28369}
}
@misc{wang2026prefill,
  author = {Zhiyuan Wang and Han Wang and Shuo Zhang},
  title = {{Where Prefill Expert Reduction Hurts MoE Models: A Few Prompt Tokens Carry Most of the Short-Answer F1 Loss}},
  year = {2026},
  eprint = {2610.22454},
  archivePrefix = {arXiv},
  note = {arXiv:2610.22454}
}
@misc{rasymas2026lithuanian,
  author = {Tomas Rasymas and Povilas Kvedaras},
  title = {{English Calibration Erodes Lithuanian in Expert-Pruned Mixture-of-Experts Language Models}},
  year = {2026},
  eprint = {2611.07654},
  archivePrefix = {arXiv},
  note = {arXiv:2611.07654}
}
@misc{jha2026halfexperts,
  author = {Anik Jha},
  title = {{Half the Experts, All the Code: One-Shot Domain Pruning of Mixture-of-Experts LLMs for Coding}},
  year = {2026},
  eprint = {2607.16721},
  archivePrefix = {arXiv},
  note = {arXiv:2607.16721}
}
@misc{rasymas2026prune,
  author = {Tomas Rasymas and Povilas Kvedaras},
  title = {{Prune, Don't Merge: Expert Compression of Mixture-of-Experts LLMs on Multilingual Production Tasks}},
  year = {2026},
  eprint = {2611.12240},
  archivePrefix = {arXiv},
  note = {arXiv:2611.12240}
}
@misc{liu2026score,
  author = {Zongfang Liu and Jinghui Zhang and Zijian Ma and Guangyi Chen and Xin Yuan},
  title = {{How to Score Experts for One-Shot MoE Expert Pruning: A Systematic Formulation and Selection Principle}},
  year = {2026},
  eprint = {2606.15716},
  archivePrefix = {arXiv},
  note = {arXiv:2606.15716. Findings of EMNLP 2026 (per arXiv comment)}
}
@misc{tseng2026hope,
  author = {Alex M. Tseng and Prannay Kaul and Luca Zancato and Wei Xia and Stefano Soatto},
  title = {{Higher-order pruning of experts in mixture-of-experts language models}},
  year = {2026},
  eprint = {2609.18916},
  archivePrefix = {arXiv},
  note = {arXiv:2609.18916}
}
@misc{cheng2026weightrule,
  author = {Hao Cheng and Zhiyu Yang and Bo Ma and Hanzhang Jia},
  title = {{Matching the Training-Time Weight Rule in Inference-Time Expert Deactivation}},
  year = {2026},
  eprint = {2611.05804},
  archivePrefix = {arXiv},
  note = {arXiv:2611.05804}
}
@misc{zhang2025diversifying,
  author = {Zeliang Zhang and Xiaodong Liu and Hao Cheng and Chenliang Xu and Jianfeng Gao},
  title = {{Diversifying the Expert Knowledge for Task-Agnostic Pruning in Sparse Mixture-of-Experts}},
  year = {2024},
  eprint = {2407.09590},
  archivePrefix = {arXiv},
  note = {arXiv:2407.09590. Findings of ACL 2025 (per arXiv comment)}
}
@misc{kapusuzoglu2026overdispersed,
  author = {Berkcan Kapusuzoglu and Connor Pryor and Sangwoo Cho and Supriyo Chakraborty and Shi-Xiong Zhang and Sambit Sahu and Milind Naphade},
  title = {{When Load-Balancing Goes Too Far: Expert Pruning in Over-Dispersed Mixture-of-Experts Models}},
  year = {2026},
  eprint = {2609.04453},
  archivePrefix = {arXiv},
  note = {arXiv:2609.04453}
}
@misc{he2024upcycling,
  author = {Ethan He and Abhinav Khattar and Ryan Prenger and Vijay Korthikanti and Zijie Yan and Tong Liu and Shiqing Fan and Ashwath Aithal and others},
  title = {{Upcycling Large Language Models into Mixture of Experts}},
  year = {2024},
  eprint = {2410.07524},
  archivePrefix = {arXiv},
  note = {arXiv:2410.07524}
}
@misc{zhu2024llamamoe,
  author = {Tong Zhu and Xiaoye Qu and Daize Dong and Jiacheng Ruan and Jingqi Tong and Conghui He and Yu Cheng},
  title = {{LLaMA-MoE: Building Mixture-of-Experts from LLaMA with Continual Pre-training}},
  year = {2024},
  eprint = {2406.16554},
  archivePrefix = {arXiv},
  note = {arXiv:2406.16554. EMNLP 2024 (per Semantic Scholar)}
}
@misc{nakamura2025drop,
  author = {Taishi Nakamura and Takuya Akiba and Kazuki Fujii and Yusuke Oda and Rio Yokota and Jun Suzuki},
  title = {{Drop-Upcycling: Training Sparse Mixture of Experts with Partial Re-initialization}},
  year = {2025},
  eprint = {2502.19261},
  archivePrefix = {arXiv},
  note = {arXiv:2502.19261. ICLR 2025 (per arXiv comment)}
}
@misc{sukhbaatar2024btx,
  author = {Sainbayar Sukhbaatar and Olga Golovneva and Vasu Sharma and Hu Xu and Xi Victoria Lin and Baptiste Rozière and Jacob Kahn and Daniel Li and others},
  title = {{Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM}},
  year = {2024},
  eprint = {2403.07816},
  archivePrefix = {arXiv},
  note = {arXiv:2403.07816}
}
@misc{vavre2024llama3moe,
  author = {Aditya Vavre and Ethan He and Dennis Liu and Zijie Yan and June Yang and Nima Tajbakhsh and Ashwath Aithal},
  title = {{Llama 3 Meets MoE: Efficient Upcycling}},
  year = {2024},
  eprint = {2412.09952},
  archivePrefix = {arXiv},
  note = {arXiv:2412.09952}
}
@misc{liew2025scaling,
  author = {Seng Pei Liew and Takuya Kato and Sho Takase},
  title = {{Scaling Laws for Upcycling Mixture-of-Experts Language Models}},
  year = {2025},
  eprint = {2502.03009},
  archivePrefix = {arXiv},
  note = {arXiv:2502.03009. ICML 2025 (per arXiv comment)}
}
@misc{mirvakhabova2025dirichlet,
  author = {Leyla Mirvakhabova and Babak Ehteshami Bejnordi and Gaurav Kumar and Hanxue Liang and Wanru Zhao and Paul Whatmough},
  title = {{Dirichlet-Prior Shaping: Guiding Expert Specialization in Upcycled MoEs}},
  year = {2025},
  eprint = {2510.01185},
  archivePrefix = {arXiv},
  note = {arXiv:2510.01185}
}
@misc{chu2026cluster,
  author = {Sanghyeok Chu and Pyunghwan Ahn and Gwangmo Song and SeungHwan Kim and Honglak Lee and Bohyung Han},
  title = {{Enhancing Mixture-of-Experts Specialization via Cluster-Aware Upcycling}},
  year = {2026},
  eprint = {2604.13508},
  archivePrefix = {arXiv},
  note = {arXiv:2604.13508. CVPR 2026 (per arXiv comment)}
}
@misc{cui2024chinesemixtral,
  author = {Yiming Cui and Xin Yao},
  title = {{Rethinking LLM Language Adaptation: A Case Study on Chinese Mixtral}},
  year = {2024},
  eprint = {2403.01851},
  archivePrefix = {arXiv},
  note = {arXiv:2403.01851}
}
@misc{wang2026routes,
  author = {Shengjie Wang and Mohsen Fayyaz and Nanyun Peng},
  title = {{Routes of Reasoning: Reading and Reshaping Test-Time Compute in MoE Models}},
  year = {2026},
  eprint = {2611.05919},
  archivePrefix = {arXiv},
  note = {arXiv:2611.05919}
}
@misc{chen2026sametoken,
  author = {Kang Chen and Minshen Yu and Junjie Nian and Yaoning Wang and Yixin Cao and Yugang Jiang},
  title = {{Does the Same Token Mean the Same State? MoE Routing as Signal for Reasoning Control}},
  year = {2026},
  eprint = {2606.22798},
  archivePrefix = {arXiv},
  note = {arXiv:2606.22798}
}
@misc{lee2026fare,
  author = {Junhyeok Lee and Han Jang and Kyu Sung Choi},
  title = {{Limited Stereotype Control Through Routing Reweighting in MoE Language Models}},
  year = {2026},
  eprint = {2603.27141},
  archivePrefix = {arXiv},
  note = {arXiv:2603.27141}
}
@misc{zhang2026raset,
  author = {Zhibo Zhang and Yuxi Li and Zhen Ouyang and Ling Shi and Kailong Wang},
  title = {{RASET: Router-Agnostic Safety-Critical Expert Tuning Exposes Localized Safety Enforcement Failures in Mixture-of-Experts LLMs}},
  year = {2026},
  eprint = {2605.29708},
  archivePrefix = {arXiv},
  note = {arXiv:2605.29708. EMNLP 2026 (per arXiv comment)}
}
@misc{xu2026routehijack,
  author = {Zhiyuan Xu and Joseph Gardiner and Sana Belguith and Lichao Wu},
  title = {{RouteHijack: Routing-Aware Attack on Mixture-of-Experts LLMs}},
  year = {2026},
  eprint = {2605.02946},
  archivePrefix = {arXiv},
  note = {arXiv:2605.02946}
}
@misc{liang2026rasa,
  author = {Jiacheng Liang and Yuhui Wang and Tanqiu Jiang and Ting Wang},
  title = {{Routing-Aware Safety Alignment for Mixture-of-Experts Models}},
  year = {2026},
  eprint = {2602.04448},
  archivePrefix = {arXiv},
  note = {arXiv:2602.04448}
}
@misc{marbut2026refusal,
  author = {Anna C. Marbut and Daniel R. Olson and Travis J. Wheeler},
  title = {{Decomposing Refusal Steering in Mixture-of-Experts Models}},
  year = {2026},
  eprint = {2606.04160},
  archivePrefix = {arXiv},
  note = {arXiv:2606.04160}
}
@misc{li2026history,
  author = {Hao Li and Yasuyuki Tahara and Yuichi Sei},
  title = {{Beyond the Previous Layer: Residual Predictive Structure in Sparse MoE Routing}},
  year = {2026},
  eprint = {2609.17940},
  archivePrefix = {arXiv},
  note = {arXiv:2609.17940}
}
@misc{labzin2026geometry,
  author = {Kirill Labzin and Stepan Kulibaba and Artem Dzhalilov and Artem Gorokhov},
  title = {{Evidence for Shared Routing Geometry and Dynamics in Sparse Mixture-of-Experts}},
  year = {2026},
  eprint = {2609.02404},
  archivePrefix = {arXiv},
  note = {arXiv:2609.02404}
}
@misc{tian2026overlap,
  author = {Huiyuan Tian and Bonan Xu and Shijian Li},
  title = {{Beyond Geometric Complementarity: Coherent Overlap in Sparse Mixture-of-Experts Routing}},
  year = {2026},
  eprint = {2607.28308},
  archivePrefix = {arXiv},
  note = {arXiv:2607.28308}
}
@misc{avinash2026signatures,
  author = {Mynampati Sri Ranganadha Avinash},
  title = {{Task-Conditioned Routing Signatures in Sparse Mixture-of-Experts Transformers}},
  year = {2026},
  eprint = {2603.11114},
  archivePrefix = {arXiv},
  note = {arXiv:2603.11114}
}
@misc{mouzouni2026phases,
  author = {Charafeddine Mouzouni},
  title = {{Three Phases of Expert Routing: How Load Balance Evolves During Mixture-of-Experts Training}},
  year = {2026},
  eprint = {2604.04230},
  archivePrefix = {arXiv},
  note = {arXiv:2604.04230}
}
@misc{liang2025localrouting,
  author = {Jingcong Liang and Siyuan Wang and Miren Tian and Yitong Li and Duyu Tang and Zhongyu Wei},
  title = {{Not All Models Suit Expert Offloading: On Local Routing Consistency of Mixture-of-Expert Models}},
  year = {2025},
  eprint = {2505.16056},
  archivePrefix = {arXiv},
  note = {arXiv:2505.16056}
}
@misc{gu2026routeflip,
  author = {Parvel Gu},
  title = {{Detecting a Route Flip Is Easier Than Knowing Whether to Fix It: Causal Route-Mediated Damage in Quantized Mixture-of-Experts}},
  year = {2026},
  eprint = {2608.11212},
  archivePrefix = {arXiv},
  note = {arXiv:2608.11212}
}
@misc{hayashi2026locality,
  author = {Shun-ichiro Hayashi and Daichi Mukunoki and Tetsuya Hoshino and Takahiro Katagiri},
  title = {{Layer-wise MoE Routing Locality under Shared-Prefix Code Generation: Token-Identity Decomposition and Compile-Equivalent Fork Redundancy}},
  year = {2026},
  eprint = {2604.17182},
  archivePrefix = {arXiv},
  note = {arXiv:2604.17182}
}
@misc{khandelwal2026adaptation,
  author = {Aditi Khandelwal and Marius Mosbach and Verna Dankers and Siva Reddy and Golnoosh Farnadi},
  title = {{Leveraging Routing Dynamics in Mixture-of-Experts Models for Efficient Language Adaptation}},
  year = {2026},
  eprint = {2605.29714},
  archivePrefix = {arXiv},
  note = {arXiv:2605.29714}
}
@misc{hu2026dormant,
  author = {Wentao Hu and Yanbo Zhai and Xiaohui Hu and Mingkuan Zhao and Shanhong yu and Xue Liu and Kaidong Yu and Shuangyong Song and others},
  title = {{Awakening Dormant Experts:Counterfactual Routing to Mitigate MoE Hallucinations}},
  year = {2026},
  eprint = {2604.14246},
  archivePrefix = {arXiv},
  note = {arXiv:2604.14246}
}
@misc{gu2026moeedit,
  author = {Yupu Gu and Rongzhe Wei and Andy Zhu and Pan Li},
  title = {{MoEEdit: Efficient and Routing-Stable Knowledge Editing for Mixture-of-Experts LLMs}},
  year = {2026},
  eprint = {2602.10965},
  archivePrefix = {arXiv},
  note = {arXiv:2602.10965}
}
@misc{bistras2026router,
  author = {Andrew Bistras and Marty Johnson},
  title = {{The Router Already Knows}},
  year = {2026},
  eprint = {2610.27421},
  archivePrefix = {arXiv},
  note = {arXiv:2610.27421}
}
@misc{yap2026agency,
  author = {Jia Qing Yap},
  title = {{Behavioral Steering in a 35B MoE Language Model via SAE-Decoded Probe Vectors: One Agency Axis, Not Five Traits}},
  year = {2026},
  eprint = {2603.16335},
  archivePrefix = {arXiv},
  note = {arXiv:2603.16335}
}
@misc{telintelo2026masc,
  author = {Jona te Lintelo and Lichao Wu and Marina Krček and Sengim Karayalçin and Stjepan Picek},
  title = {{MASCing: Configurable Mixture-of-Experts Behavior via Activation Steering Masks}},
  year = {2026},
  eprint = {2604.27818},
  archivePrefix = {arXiv},
  note = {arXiv:2604.27818}
}
@misc{hassani2026thesis,
  author = {Kareem Hassani and Chaymaa Abbas and Lama Mawlawi and Mariette Awad},
  title = {{THESIS-MoE: Trainable Hierarchical Extraction and SteerIng of Sycophancy in Mixture-of-Experts}},
  year = {2026},
  eprint = {2608.15687},
  archivePrefix = {arXiv},
  note = {arXiv:2608.15687}
}
@misc{baghaeipotraghloo2026safestart,
  author = {Erfan Baghaei Potraghloo and Saeid Shokoufa and Seyedarmin Azizi and Arya Fayyazi and Souvik Kundu and Mehdi Kamal and Massoud Pedram},
  title = {{SafeStart: Mitigating the Overlooked Safety Cost of Active Expert Reduction in MoE LLM Serving}},
  year = {2026},
  eprint = {2611.06147},
  archivePrefix = {arXiv},
  note = {arXiv:2611.06147}
}
@misc{li2026quarantine,
  author = {Jianwei Li and Min-Seon Kim and Jung-Eun Kim},
  title = {{Backdoor Containment via Expert Quarantine and Shutdown in LLMs}},
  year = {2026},
  eprint = {2610.00663},
  archivePrefix = {arXiv},
  note = {arXiv:2610.00663}
}
@misc{arora2026sparse,
  author = {Aryaman Arora and Zhengxuan Wu and Jacob Steinhardt and Sarah Schwettmann},
  title = {{Language Model Circuits Are Sparse in the Neuron Basis}},
  year = {2026},
  eprint = {2601.22594},
  archivePrefix = {arXiv},
  note = {arXiv:2601.22594}
}
@misc{nguyen2026attribution,
  author = {Giang Nguyen},
  title = {{The Attribution Contract for Generative Language Models}},
  year = {2026},
  eprint = {2605.23080},
  archivePrefix = {arXiv},
  note = {arXiv:2605.23080}
}
@misc{chaudhari2025moelens,
  author = {Marmik Chaudhari and Idhant Gulati and Nishkal Hundia and Pranav Karra and Shivam Raval},
  title = {{MoE Lens -- An Expert Is All You Need}},
  year = {2026},
  eprint = {2603.05806},
  archivePrefix = {arXiv},
  note = {arXiv:2603.05806. ICLR 2025 Workshop on Sparsity in LLMs (per arXiv comment)}
}
@misc{qwen2024moeblog,
  author = {{Qwen Team}},
  title = {{Qwen1.5-MoE: Matching 7B Model Performance with 1/3 Activated Parameters}},
  year = {2024},
  howpublished = {Blog post, \url{https://qwenlm.github.io/blog/qwen-moe/}},
  note = {March 28, 2024}
}
@misc{mistralai2023mixtralblog,
  author = {{Mistral AI}},
  title = {{Mixtral of experts}},
  year = {2023},
  howpublished = {Blog post, \url{https://mistral.ai/news/mixtral-of-experts/}},
  note = {December 11, 2023}
}
@inproceedings{wang2023ioi,
  author = {Kevin Ro Wang and Alexandre Variengien and Arthur Conmy and Buck Shlegeris and Jacob Steinhardt},
  title = {{Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small}},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2023},
  eprint = {2211.00593},
  archivePrefix = {arXiv}
}
```

---

## 5. Gaps

1. **No expert-level causal test of the linguistic routing findings** (token identity, POS, syntax, word sense, position): all of
   section 1.2.1's left column is empty for them. Section 1.2.2 proposes five pair-based tests.
2. **No per-pair relation between routing statistics and exhaustive expert patching.** Engmann et al. use loss on WikiText tokens
   (200 positions per cell) in three high-redundancy models and leave Mixtral open; nobody uses counterfactual pairs or Qwen3-30B-A3B.
3. **Suppressive / negative experts are unmeasured.** SAE methods drop them by design; ablation studies report net losses only.
4. **Routing vs write.** Routing-level specialisation (where tokens go) and functional specialisation (what experts write) are
   rarely measured on the same experts; the few that do (Herbst et al., SAE decomposition) are observational.
5. **Granularity at matched behaviour.** No controlled comparison of single-expert necessity between top-2 and top-8 models on the
   same items; Li et al.'s contrast is at the level of top-10 experts across all layers with MRR on 12 relations.
6. **Upcycling at neuron level.** Neuron-for-neuron correspondence to the parent, inheritance of task neurons, and whether alignment
   survives long MoE training are untested (except our Mixtral layer-20 result); Qwen2-57B's shuffled / re-initialised experts and
   its shared experts' initialisation are undocumented.
7. **Base vs instruct.** Nearly all causal behaviour studies use instruction-tuned checkpoints and generated-text metrics; base-model,
   logit-level causal work is limited to Lu et al. and ours.
8. **Statistical hygiene.** Random-expert nulls matched on frequency, held-out evaluation, multiple-comparison control and repeat
   noise are each missing from many 2025-2026 studies (RICE tuned on the test set; Do et al. and the Standing Committee masking
   without random controls).
9. **Under-analysed models.** Llama 4, DBRX, Arctic, Grok-1, Hunyuan, Kimi and GLM have little or no published routing analysis;
   Phi-3.5-MoE is the only other open top-2 model analysed in more than one paper.
10. **Index and precision reporting** (section 3.8) make cross-paper expert identities and fine-grained routing claims hard to
    compare.
