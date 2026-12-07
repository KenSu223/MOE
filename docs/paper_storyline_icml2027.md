# Paper plan for ICML 2027: storyline options, recommended outline, figures, and what we borrow from published papers

Written 2026-12-07 (coordinator session). Inputs: commits 1fd31f7 ... cd2bb66 (Phases 7-10), `results/sections/relp_moe_p10.md` and its
component sections, `docs/relp_moe_phase10_plan.md` (meeting notes, Sarah's storyline, Q1-Q4), `docs/relp_moe_literature_review.md`,
and five exemplar / reviewer studies run today by research agents (files in section 7). Nothing here changes a result; it decides how the
results are told. Decisions for the team are collected in section 9.

## 0. Summary

- **Keep Sarah's storyline as the frame** (test the state-of-the-art attribution methods on MoE units; what the router and expert
  specialisation do; why the three tests disagree; whether causal findings match what routing studies say). Our data answer all of its
  questions, and the comparison itself is the part no one has published.
- **Give it one spine.** Told as four parallel research questions, the paper reads like our phase reports: each answer is a careful "mostly,
  except". The results already contain one explanation that ties the answers together. Methods agree on the late experts that write the
  answer and disagree at **early sites, where a layer writes a difference that later layers read through a threshold**. A threshold defeats
  every method that looks at one corner of it: methods that linearise at one point (RelP, attribution patching) give such sites 2-8 % of
  their effect wherever they exist, even when one unit carries the site; patching one unit at a time is exact when one unit carries it but
  recovers 2-19 % when the threshold needs a **coalition** of units (3 of the 7 models with all-subset references; 3 others have a
  one-unit site, OLMoE none). Input-path IG moves along the whole
  path through the threshold and approximates each unit's Shapley share (Owen's multilinear extension). The router adds one channel but is
  not the main obstacle, and the same AND / OR structure explains why the tests disagree. A short name for the failure: **corner bias**.
  Working title: **"Thresholds, Not Routers: What Attribution Methods Miss in Mixture-of-Experts Language Models"** (alternatives in
  section 3.3; "Coalitions, Not Routers" if the paper leads with the Shapley part).
- **Use the MoE as a testbed, not as the villain.** "MoE breaks attribution" is not what the data say (the early-site miss happens in dense
  models too; on SVA the router plays no part in RelP's miss in Mixtral and LLaMA-MoE). What the MoE gives us is a unit that is discrete, routed
  and sparse per token, so exhaustive single-expert patching and exact all-subset (Shapley) references are tractable; that is what makes
  the evaluation possible, and the MoE-specific findings (routing channel, routing statistics vs causal effect, upcycled experts, super
  experts under a zero baseline) become results of the evaluation rather than its premise.
- **Cut hard.** Main text: 6 figures + 2 tables, 4 findings. The RelP-paper reproduction, LLaMA-MoE details, position-free units,
  neurons, IG over the activations, unpaired behaviours and most of the Mixtral layer-0 dossier go to the appendix with one sentence each in
  the main text.
- **The published papers agree.** Four exemplar studies (51 papers dissected, section 7) independently recommend the same shape: Sarah's
  questions as the section skeleton, ONE named thesis carrying the title, abstract and Figure 1, the test disagreement as one section.
  Accepted method comparisons that read best put a "why" section after the scoreboard (Hanna et al.'s "Why does EAP-IG work?", AxBench,
  Pando); accepted MoE papers sell the MoE as a lens or instrument and correct folklore, and none frames the MoE as "breaking" a method;
  a list of observations without a thesis (Lo et al.) ended in Findings of NAACL.

## 1. Where we stand (what the paper can claim)

Evidence base after Phase 10 (numbers from `results/sections/relp_moe_p10.md`): 10 models (MoE: Qwen3-30B-A3B, Mixtral-8x7B,
Mixtral-8x22B, OLMoE-1B-7B, LLaMA-MoE-v2 top-2 and top-1 + shared; dense: Qwen3-4B, Mistral-7B, Llama-3.1-8B, Llama-3-8B-Instruct), 16
tasks, ~9 attribution methods incl. repairs, three unit granularities, held-out evaluation under rescue / disruption / faithfulness /
completeness (+ the twin-reference cell), exhaustive single-unit patch grids, all-subset Shapley references at the early site; every engine
bit-identical to the reference implementations; ~66 GPU-h in Phase 10 alone.

| # | claim | strength | main evidence |
|---|---|---|---|
| C1 | Every method finds the late final-position experts that write the answer | strong | last-8-layer Pearson 0.96-0.997 between methods and exhaustive patching (Phases 7-9) |
| C2 | Single-point methods (RelP, gradient) miss early sites; IG over the inputs is the best selector | strong | 31 MoE non-SVA cells: best on rescue 26, faithfulness 25, H 25, completeness 14; SVA K = 20 rescue 0.94-0.99 in every MoE; dense 14-16 / 18 |
| C3 | Early sites are read through a threshold; single-point methods miss every early site, single patches miss the coalition ones; single patches are not a gold standard | strong, novel, with a stated prevalence | all-subset patching at layers 0-2 of the changed token: **additive, one unit** in Mixtral-8x7B (L0E002 0.95-0.99 of the joint effect), Qwen3-4B, Llama-3.1-8B (single patches = Shapley, r 1.00); **threshold / AND** in Mixtral-8x22B (singles sum 0.02-0.19), Mistral-7B (0.14-0.50), Qwen3-30B-A3B (near-pure AND of ~8 experts, singles 0.02-0.04); **none** in OLMoE. RelP's summed scores are 0.02-0.08 of the joint effect at every early site, additive ones included (linearisation through the step; Phase 9 path check: 81-92 % of the margin changes in the steepest 1/8 of the input path). Shapley agreement EAP-IG 0.93 vs single patches 0.38, RelP 0.19-0.35 (8x22B); what predicts the class: the share of the residual A-B difference one unit writes (E002 0.53-0.66, 8x22B <= 0.36); bf16 noise floor amplified by routing near-ties |
| C4 | The router adds one channel, not the failure itself; its size depends on the task | medium-strong | share of RelP's early-site error carried by later routing (set switches + weights; Phase 8 freeze decomposition): Qwen3 SVA 91 %, CounterFact 61 %, two-hop 36 %; Mixtral SVA 1 %, CounterFact 20 %, two-hop 46 %; LLaMA-MoE SVA <= 2 %; the rest is linearisation (Mixtral / LLaMA-MoE SVA: expert nonlinearity + norms 72-80 %; dense: 71-72 % half rule); Llama-3.1-8B: RelP ranks the decisive layer-0 MLP 11.5th; neuron level: RelP's top 50 hold no subject-token neuron in 5 / 5 models (IG 33-48) |
| C5 | The tests are three experiments in a 2 x 2 and disagree by design; small-set faithfulness is low because the rest is frozen | strong | rescue = disruption (r >= 0.997); interaction 1 - F - C 0.08-0.69 (AND); units for 50 %: rescue 1-7.5, completeness 2-17, faithfulness 14-72; rescue > keep_cf in 72 / 77 cells; routing switches do not explain the collapse |
| C6 | Routing statistics do not rank causal importance; routing-labelled experts can be causally inert | medium (agrees with Engmann et al.) | routing top-20 overlap with exhaustive patching 0.01-0.34 (RelP 0.86-0.96); routing-chosen sets restore 0.02-0.36; Qwen3 L30E076 "arithmetic", L30E113 "Python" no effect |
| C7 | One Mixtral layer-0 expert carries noun number: real, sufficient not necessary, from upcycling, not from top-2 | strong but single-model | replicated outside our engines (r 0.999), 302 nouns, k = 1-4, forced routing, Mistral-7B neuron match, LLaMA-MoE control |
| C8 | Cheap repairs: 2-step input IG (~3x RelP cost) within 0.05 of the best in 22 / 23 cells; RelP-cf (exact counterfactual product split) partial | medium | X10, 123 runs |
| C9 | Arora et al.'s neuron-sparsity result reproduces on Llama-3.1-8B; "RelP > IG" is model-dependent; released IG baseline did not interpolate | strong but sensitive | `relp_moe_p10_llama.md`; tone matters (appendix, neutral) |
| C10 | Reporting: H on log K; circuit size as a share of ACTIVE units (all-unit shares make MoEs look E / k times sparser) | medium (a recommendation) | `relp_moe_p10_metrics.md` 4.3 |

Known gaps (none blocks the storyline): signed RelP + input interpolation and plain gradient on the non-SVA tasks (|value| order only);
keep with routing held at the unablated run (the direct test of the router under ablation); binding's resistance to every RelP variant
explained by elimination only; LLaMA-MoE has SFT checkpoints only; Mixtral-8x22B has SVA only and is deleted.

## 2. Sarah's storyline, assessed

Sarah's storyline (meeting of the week of 2026-11-23): test SOTA attribution methods on MoEs (some cannot apply at this granularity); what
happens when they are applied - router, expert specialisation; why we care about rescue / faithfulness / completeness; whether the findings
agree with what is known about MoEs; a zero baseline without counterfactuals (as Arora et al.); behaviours from routing papers -> causal
effects.

**What it gets right.**
- It puts the contribution where the novelty is: no published work compares several attribution methods against exhaustive expert patching
  on pretrained MoE LMs with dense siblings and the circuit tests (literature review section 1, claim h). Every narrower finding has a
  neighbour (Xu et al. 2611.26075, Shabalin & Piotrowski 2610.24521, Nguyen 2605.23080, Engmann et al. 2606.10703, Herbst et al. 2604.02178,
  Marks et al. App. H), so a frame built on any single finding would be an increment; the comparison is not.
- Every element has data behind it: Q1 = C1-C2, C8; router = C4; tests = C5, C10; MoE knowledge = C6-C7; zero baseline = X7a (super
  experts first; Qwen3 held-out rescue 0.78 -> 0.54); routing-paper behaviours = X7b / X7c (German, arithmetic, code).
- The applicability point is concrete: `results/tables/relp_moe_p10_tradeoff.md` section 3 lists which methods are defined at expert,
  expert-position, neuron and edge level (transcoder attribution graphs and SAE circuits need dictionaries that do not exist for these
  checkpoints and would absorb the router's choice; ACDC is infeasible at 10^5-10^6 expert-position edges). This becomes Table 1.

**Where it is weak.**
1. *No thesis.* Six parallel elements give six "mostly, except" answers. ICML reviewers ask "what is the take-away?" of exactly this kind of
   paper (section 7 summarises the reviews the agents found).
2. *The MoE question answers against the motivation.* If the paper promises "what the router does to attribution", the honest answer is
   "less than expected; the main failure is general". Stated as a disappointment that sinks the paper; stated as the finding ("thresholds,
   not routers") it is its most quotable result.
3. *The MoE-knowledge part is a grab bag* (layer-0 expert, super experts, labelled experts, German experts, task map). Each item is
   interesting; together they compete with the method story for space.
4. *Too much for 8 pages.* Phase 10 alone has 29 figures and seven component reports.

## 3. Storyline options

### 3.1 The options

| option | thesis | for | against |
|---|---|---|---|
| **S** Sarah's, as is | "We test SOTA attribution methods on MoEs and report what transfers, what the router does, why the tests differ, and what matches MoE folklore" | team choice; novelty sits in the comparison; covers every meeting question | no single take-away; MoE answer undercuts the motivation; space |
| **S+B** (recommended) Sarah's frame with a threshold / coalition spine and the MoE-as-testbed argument | "Attribution methods agree on the experts that write the answer and disagree at early sites that later layers read through a threshold: single-point methods miss all of them, one-at-a-time patches the coalition ones; the router adds a channel but is not the main obstacle. Input-path IG integrates through the threshold and approximates Shapley shares." | one explanation ties Q1-Q3 together (C2, C3, C5); turns the MoE "non-result" into a finding; uses what only MoEs give (discrete sparse units -> exact references); keeps every Sarah element | the Shapley evidence is SVA / early site only; coalitions in 3 of 7 models (must be reported as a prevalence, not as universal); must avoid sounding like "IG beats gradients, known" |
| **B** insight-first, MoE as instrument | "Single-point attribution misses coalitions; MoE experts make the coalition game exactly computable" | strongest conceptual hook; general relevance beyond MoE | MoE becomes incidental, against the team's choice; a general claim invites "show it on many dense models / edges", which we have only partly |
| **C** evaluation methodology | "Rescue, faithfulness and completeness are three experiments in a 2 x 2; small-circuit faithfulness is low because the rest is frozen" | clean, useful | closest prior work is dense and recent (MIB, Miller et al., Chen et al. NeurIPS 2025); MoE incidental; increment |
| **R** RelP-centric / methods paper with RelP-cf as the main contribution (storyline 1 of the meeting; asked again 2026-12-07) | "RelP's half rule fails on MoE; our fix matches IG" | simple; RelP-cf is single-pass and closes the whole RelP-to-IG gap in some cells | dominated by 2-step IG on quality, ties "no half rule" on average, fails on binding, uncalibrated, thin novelty, not MoE-specific (section 3.6) |
| **K** MoE mechanisms via causal attribution | "Routing statistics mislead; experts are upcycled copies; super experts dominate unpaired attribution" | vivid findings | methods become a tool; overlaps Herbst / Engmann / Su; layer-0 story is one model |

### 3.2 Recommendation: S+B

Keep Sarah's order of questions, but insert the explanation right after the transfer result and let it carry the rest:

1. **Transfer** (Sarah's first element): methods agree on late writers, diverge at early sites; IG over the inputs is the best selector;
   single patches are a weak reference.
2. **Why** (the spine): early sites are read through a threshold; two faces of corner bias (linearising at one point misses every
   early site; patching one unit at a time misses the coalition sites); the taxonomy of early sites across models (additive / threshold /
   AND / none) and what predicts it; Shapley = path integral along the diagonal; who tracks it and who does not.
3. **The router** (Sarah's second element): one channel (later routing switches), hidden by a frozen router; it carries 20-91 % of RelP's
   early-site error in five of the six Qwen3 / Mixtral task cells measured and 1-2 % on SVA in Mixtral and LLaMA-MoE, so it depends on the
   task, not on the model; and routing statistics are not attributions (C6; Sarah's "routing-paper behaviours" and "zero baseline" fold in
   here: unpaired attribution ranks the first-token super experts).
4. **The tests** (Sarah's third element): three experiments in a 2 x 2; the AND / OR reading follows from the same coalition structure;
   what to report.
5. **What it means for MoE interpretability** (Sarah's fourth element, short): a box with the Mixtral layer-0 expert (a one-unit early site,
   made by upcycling), task-family experts matching Herbst et al., and a practitioner checklist (which method at which cost, which test for
   which claim, which size axis).

Three framing devices from the exemplar studies (section 7) make S+B concrete:

- **Name the folklore and its alternative** (RouterInterp, ICML 2026, boxes its hypotheses). In the introduction, one box:
  *Router hypothesis*: attribution fails on MoEs because top-k routing is discrete and frozen in the backward pass.
  *Threshold hypothesis*: attribution fails where later layers read an early write through a threshold - one unit's large write, or a
  coalition of units that matter only together - in any architecture.
  The data separate them: dense siblings fail at the same early sites, and the linearisation part of the miss is the same in both; later
  routing carries 20-91 % of RelP's early-site error in five of six Qwen3 / Mixtral task cells and 1-2 % in the others (Mixtral and
  LLaMA-MoE on SVA). So the router hypothesis is right where it applies and is not the main
  obstacle.
- **Dense siblings as the skyline** (Wang et al., ICLR 2025, report cross-architecture numbers between a floor and a within-architecture
  ceiling). Random sets are the floor, the exhaustive / Shapley references the target, the dense sibling the skyline; the MoE-specific part
  is the gap to the sibling. Our pairs are literal parents (Mistral-7B -> Mixtral; Llama-3-8B-Instruct -> LLaMA-MoE v2), which is stronger
  than the active-parameter matching accepted MoE papers used; put them in one table in § 2.
- **Name the phenomenon once** (Sun et al. "massive activations", Su et al. "super experts", Makelov et al. "illusion"): e.g. *corner
  bias* for evaluating at a corner of the path from the corrupted to the clean run - the derivative at the corrupted end (attribution
  patching, RelP) or one unit's edge from that end (a single patch) - instead of along it; then use the two words in every section title.

Order of § 3 and § 4. Two orders work. Results first (scoreboard, then "why"; Hanna, AxBench, Pando) keeps Sarah's frame visible and is
recommended. Theory first (lens, ground truth, scoreboard as a consequence; Vaidyanathan et al. NeurIPS 2026, Li & Janson NeurIPS 2024)
makes B the frame. Either way, define the site game in § 2 so that every method and test is described in its terms from the start (which
corner or path of the game each method samples), and the § 4 proposition only has to be stated.

### 3.3 Title candidates

- **Thresholds, Not Routers: What Attribution Methods Miss in Mixture-of-Experts Language Models** (claim title; recommended if the team
  accepts the spine: "threshold" covers both faces of corner bias, the one-unit step and the coalition)
- Coalitions, Not Routers: What Attribution Methods Miss in Mixture-of-Experts Language Models (if the paper leads with the Shapley part;
  less accurate, since three of the six early-site models are additive)
- Do Circuit-Discovery Methods Transfer to Mixture-of-Experts Language Models? (question title; safest match to Sarah's frame)
- Attributing to Experts: A Causal Evaluation of Circuit Discovery in Mixture-of-Experts LLMs
- Sparse Experts, Joint Effects: Evaluating Attribution Methods on Mixture-of-Experts Language Models
- Experts as Ground Truth: Evaluating Circuit Discovery on Mixture-of-Experts Language Models (testbed framing in the title)
- Do Attribution Methods Transfer to Mixture-of-Experts LLMs? Yes for Experts that Write, No for Experts that Act Together (question plus
  answer, the AxBench pattern)

Every accepted comparison paper in the exemplar set carries one verdict in its title or in the first results sentence of its abstract
("Even Simple Baselines Outperform Sparse Autoencoders"); a light title is accepted at ICML if the abstract is precise ("The Expert Strikes
Back", ICML 2026).

### 3.4 Draft abstract (S+B, ~190 words)

> Attribution methods for finding circuits in language models were designed and validated on dense transformers, yet frontier models
> increasingly route each token through a few of many experts. We evaluate the main families - activation patching, attribution
> patching, relevance patching (RelP) and integrated gradients (IG) - on six mixture-of-experts (MoE) models and four dense counterparts,
> 16 tasks, and three unit granularities (experts, experts at a position, neurons), measuring every selected set by held-out patching under
> three circuit tests. Expert sparsity lets us compute references that are out of reach in dense models: exhaustive single-expert patches
> and exact all-subset Shapley values. All methods agree on the late experts that write the answer. They disagree at early sites, where a
> layer writes a difference that later layers read through a threshold. Methods that linearise at one point credit such sites with 2-8 %
> of their effect; patching one unit at a time is exact where a single unit carries the site but recovers only 2-19 % where the threshold
> needs a coalition of units. Input-path IG integrates through the threshold, tracks the Shapley values, and is the best selector in 25 of
> 31 MoE settings. The router adds one channel - effects carried by later expert switches, from negligible to most of the early-site error
> depending on the task - but the threshold failure appears in dense models too. The same structure explains why the circuit tests disagree. We give practical
> recommendations, including a two-step IG that costs three RelP passes.

(Numbers to be re-derived from the frozen paper tables before submission; section 8.)

### 3.5 Contributions (draft bullets for the introduction)

1. The first causal evaluation of attribution methods on MoE LMs: 6 MoE + 4 dense models, 16 tasks, three granularities, three tests plus
   the twin-reference cell, with exhaustive single-expert patching and all-subset references as ground truth.
2. Methods transfer for late answer-writing experts; single-point methods (RelP, attribution patching) miss early sites; input-path IG is
   the best selector, and two steps suffice.
3. An explanation: early sites are read through a threshold. Linearising at one point misses every such site; patching one unit at a
   time misses the sites where the threshold needs a coalition (additive in 3 of our 6 early-site models, threshold / AND in 3, predicted by
   the share of the difference one unit writes). By Owen's multilinear extension the Shapley value is the gradient integrated along the
   joint path that input interpolation samples; single patches measure the empty-coalition corner, so exhaustive single patching is not a
   gold standard.
4. The router's share: one MoE-specific channel (effects through later routing changes) that frozen-router methods hide; routing
   statistics do not rank causal importance.
5. Why rescue, faithfulness and completeness disagree, and how to report them (2 x 2, H on log K, size as a share of active units).

### 3.6 A methods paper with RelP-cf as the main contribution? (assessed 2026-12-07)

Not for ICML 2027, on the data we have (`results/sections/relp_moe_p10_methods.md` 4, `results/tables/relp_moe_p10_repair.md`; 23 model x
task-group cells, held-out rescue, signed rankings):

| ranking | cost (RelP passes) | rescue K = 5 / 20 | cells within 0.05 of the best, K = 5 / 20 |
|---|---|---|---|
| RelP | 1 | 0.39 / 0.74 | 8 / 9 |
| no half rule (control) | 1 | 0.54 / 0.78 | 12 / 14 |
| **RelP-cf** | 1 | 0.54 / 0.77 | 13 / 15 |
| exact single patches | 90-1,300 FE | 0.65 / 0.80 | 15 / 15 |
| IG over the inputs, 2 steps | ~3 | 0.70 / 0.88 | 19 / 22 |

1. **It is not the best method at any cost but one pass.** 2-step IG beats it by 0.16 / 0.11 at three times RelP's cost; the first reviewer
   question of a methods paper ("why not 2-step IG?") has only the factor 3 as an answer.
2. **On average it equals simply dropping the half rule.** It beats "no half rule" clearly only in the Qwen family (Qwen3 SVA K = 20: gap
   closed 1.07 vs 0.08; Qwen3-4B: no half rule closes 0.20); in Mixtral, Mistral-7B and Llama dropping the half rule does most of the work.
3. **Failure cells:** binding closes 0.00 of the gap in 5 / 5 models (the loss sits in frozen attention / normalisation, not in the gate
   product); OLMoE l_ioi K = 20 is worse than RelP (-0.79 of the gap); Qwen3 SVA K = 5 rescue 0.39 vs RelP 0.45 and worse completeness.
4. **Uncalibrated:** summed layer-0 scores 1.3-15.4x the exact effect, so it gives up RelP's conservation property, the reason to use an
   LRP-type method at all; it is a ranking only.
5. **Thin novelty:** the split is the two-player Shapley value, i.e. IG on a bilinear term, exact for any quadratic map (classical; the same
   midpoint weighting is the Bennet indicator of index-number theory, from memory, to be checked before citing); Hanna et al. 2024 App. D
   report that averaging the clean and corrupted endpoint gradients is "quite strong"; GIM (Edin et al.) corrects products by a factor and
   names the factor "too coarse". DeepLIFT's main text has no product rule (checked 2026-12-07; its supplement not read). What is new is using
   the split inside RelP for a counterfactual difference: a rule change.
6. **Not MoE-specific**, so a methods paper would be judged on dense benchmarks (MIB) against recent corrections of attribution patching
   (Zhang & Wang's second-order correction, NeurIPS 2026; Guided-AP 2610.27393; EAP-GP; AtP*), none of which we have run; and RelP itself is
   a workshop paper.

**Where RelP-cf belongs instead:** one contribution bullet of S+B (§ 7, Remark 3), framed as a prediction of the lens that holds and fails
where the lens says: the counterfactual split is exact for the bilinear gate, so it repairs sites lost in the gate product (Qwen family SVA,
Mixtral IOI) and cannot repair sites lost in attention or normalisation (binding). Best keep at K = 20 on SVA in Qwen3 (0.47) and
Mixtral-8x7B (0.20) is a second point in its favour.

**What a real methods paper would need** (a later venue, e.g. NeurIPS 2027): counterfactual (two-endpoint) rules for every nonlinear
operation, not only the gate product - secant factors for elementwise nonlinearities (DeepLIFT Rescale), midpoint splits for the QK and
attention x V products and for the normalisation - so that a single pass is exact for every quadratic piece and calibrated in sum; then
binding is the test (attention / norms are the suspected loss), and the comparison is against 2-step IG, Zhang & Wang, Guided-AP, EAP-GP
and AtP* on MIB and our MoE cells. A pilot (attention-product split on binding, Qwen3 and Mixtral) costs a few GPU-h and would also
strengthen § 7 of the ICML paper if it works.

### 3.7 Which findings are MoE-specific? (assessed 2026-12-07, after the user asked)

Most of the method findings hold in the dense siblings too. Sorted honestly:

| kind | finding | evidence | MoE-specific? |
|---|---|---|---|
| general | every method finds the late answer-writing units | dense and MoE alike | no |
| general | single-point methods miss early sites; IG over the inputs is the best selector | RelP gives the layer-0 site 3 % in Qwen3-4B, ranks Llama-3.1-8B's layer-0 MLP 11.5th; IG best in 14-16 / 18 dense cells; binding at neuron level in MoE and dense | no |
| general | early sites are threshold games; coalitions defeat single patches | Mistral-7B (dense) is a threshold game | no |
| general | the tests disagree by design (AND / OR, freezing) | dense and MoE alike | no |
| general | MoE circuits need more but more specific neurons | holds for Mixtral vs Mistral only; LLaMA-MoE = its parent | no (Phase 9 claim withdrawn) |
| **MoE-only** | **routing channel**: effects carried by later expert switches, invisible to any frozen-router method | 20-91 % of RelP's early-site error in 5 of 6 Qwen3 / Mixtral task cells (Qwen3 SVA 91 %, CounterFact 61 %, two-hop 36 %; Mixtral CounterFact 20 %, two-hop 46 %), 1-2 % on SVA in Mixtral and LLaMA-MoE | yes |
| **MoE-amplified** | **exhaustive single-expert patching is a weaker reference in MoEs** | bf16 noise floor 3x the dense sibling's (Qwen3 0.20 logits; routing near-ties; fp32 removes it); exact single patches trail IG by >= 0.05 held-out rescue (SVA, K = 5 or 20) in 5 of 6 MoEs (Qwen3, 8x22B, OLMoE, LLaMA-MoE x2) vs 1 of 4 dense (Mistral-7B) | yes in degree; the mechanism (fragmentation of one dense unit into several experts) is a hypothesis to test (below) |
| **MoE-amplified** | **how the MLP was cut into experts decides whether an early site is one unit or a coalition** | upcycled full copies keep one unit (Mixtral-8x7B L0E002 0.95-0.99, a copy of Mistral's MLP0); partitioned experts split it (LLaMA-MoE top-2: 0.17 / 0.11 / 0.22 vs whole layer 0.70, while its parent's layer-0 MLP carries 0.93); fine-grained Qwen3-30B-A3B is a near-pure AND of ~8 experts vs one unit in dense Qwen3-4B | yes; needs the matched-parent Shapley check below |
| **MoE-only practice** | routing statistics are not attributions; routing- / SAE-labelled experts can be causally inert | top-20 overlap with exhaustive patching 0.01-0.34 vs RelP 0.86-0.96; Qwen3 L30E076 "arithmetic", L30E113 "Python" no effect | yes (only MoEs have routing statistics) |
| **MoE-only practice** | reporting pitfalls: circuit size as a share of all units makes MoEs look E / k times sparser; the swap at an MoE site has five semantics; expert-at-position vs position-free units | E / k = 16 / 8 / 4 (Qwen3 / OLMoE / Mixtral); semantics change no ranking; position-free units fix multi-token subjects (Mixtral CounterFact K = 20 exact 0.60 -> 0.95) | yes |
| **MoE-enabled** | exact set-level references are tractable | few discrete units per token at the early site, all 2^n subsets patched (6-9 players in the Mixtrals) | the measurement is |

**How to tell it.** The question is MoE-specific even where the answer is "as in dense": practitioners now attribute at expert
granularity, treat exhaustive expert patching as ground truth and read routing statistics as attributions; we test whether that is safe.
The dense siblings are the control that separates what transfers from what the MoE adds, which no earlier MoE-attribution paper could do
(the "skyline" device of Wang et al., ICLR 2025, and the "qualified yes" of the Mamba transfer paper, section 7.1). Concretely:
- Abstract and introduction say plainly that the main failure is general, then name the three things the MoE changes: (1) a routing
  channel no frozen-router method can see, task-dependent and sometimes most of the error; (2) a weaker exhaustive reference (noise from
  routing near-ties; early writes split over experts); (3) routing statistics, sizes and units that mislead if read as in dense models.
- Every figure carries a dense column; each MoE-specific claim is stated as a difference to the dense sibling, not in isolation.
- Title: a question with the answer ("Do Attribution Methods Transfer to Mixture-of-Experts LLMs? Mostly - Except Where Effects Travel
  Through the Router or Split Across Experts") fits this framing better than "Thresholds, Not Routers", which advertises the general part.
  If the team prefers the general claim as the headline, option B (MoE as testbed, title without MoE in the claim) is the honest
  alternative, at the price of the dense benchmarks a general claim invites (MIB, more dense families).

**Cheap checks that would firm up the MoE-amplified rows** (CPU or <= 2 GPU-h each):
1. All-subset Shapley at the early site of LLaMA-MoE top-2 and top-1 + shared next to their dense parent (X8 code as is): the matched-parent
   test of "partitioning a dense unit into experts turns a one-unit site into a coalition".
2. The routing-channel decomposition on LLaMA-MoE's other tasks (only SVA exists) and on OLMoE (no early site on SVA; other tasks unknown).
3. The noise floor of single patches in every MoE vs its dense sibling (exists for Qwen3 vs Qwen3-4B and OLMoE fp32 vs bf16).

## 4. Recommended main-text outline (8 pages)

| § | content | pages | figures / tables | source |
|---|---|---|---|---|
| 1 | Introduction: MoEs are where models are going; attribution validated on dense only; the obvious worry (a discrete router breaks gradient-based attribution) and what we find instead; testbed argument; contributions | 1.0 | Fig. 1 | this file 3.4-3.5 |
| 2 | Setup: units (expert, expert-position, neuron; one word "unit" for an expert or a dense MLP, Herbst-style); **Definition 1, the site game** v(S); methods as selectors, each described by the corner or path of the game it samples; tests as the same game seen from different corners (2 x 2); models with the MoE <-> dense-parent table; tasks; held-out protocol; numerics (bit-exact engines, bf16 noise floor, no quantisation, unlike Herbst et al.'s 8-bit Mixtral); one sentence on the representative-model policy | 1.25 | Table 1 (method x what it samples x frozen vs recomputed x router treatment x granularity x cost), small 2 x 2 inset | `relp_moe_p10_tradeoff.md` 3, `relp_moe_p10_metrics.md` 1 |
| 3 | Finding 1 - methods agree on writers, diverge at early sites; IG over the inputs best; single patches weak | 1.25 | Fig. 2 scoreboard (aggregated over tasks, MoE vs dense), Fig. 3 where the effect sits (layer profile: exact vs RelP vs IG) | `relp_moe_p9_cmp_*`, `relp_moe_p10_tests_nonsva.md` |
| 4 | Finding 2 - early sites are read through a threshold (the spine): first face, one unit (single-point methods credit 2-8 % even where one unit carries the site, while single patches are exact; the path-step check); second face, coalitions (below); the taxonomy additive / threshold / AND / none with its predictor (share of the residual difference one unit writes); **Proposition 1** (labelled classical: Owen 1972; Shapley = gradient of the multilinear extension integrated along the diagonal; a single patch integrates along one axis from the empty corner, an endpoint gradient is the derivative at that corner) + **Corollary** (threshold / unanimity games: single patch and endpoint gradient give 0 to every member, Shapley 1/n); predictions P1-P5 stated before the data; the measured games (additive / threshold / near-pure AND / none) with the additive sites as the negative control the lens predicts; agreement with Shapley; top-3 sets; a short "why the all-subset reference is a ground truth" paragraph (few routed experts per token, every subset patched, replicated outside our engines); dense models show the same, so the cause is the threshold, not the router | 1.25 | Fig. 4 (a) threshold profile, (b) Shapley vs method scores, (c) top-3 set value | `relp_moe_p10_methods.md` 1, 1b |
| 5 | Finding 3 - what the router adds: decomposition of RelP's early-site error (routing channel vs linearisation) across Qwen3, Mixtral, LLaMA-MoE, dense; routing statistics vs causal effect; zero baseline -> super experts | 1.0 | Fig. 5 (a) error decomposition bars, (b) routing-frequency vs exact effect | `relp_moe_p8.md` 2.8, `relp_moe_p10_mech.md` 5-6, `relp_moe_p10_gran.md` 3-4 |
| 6 | Finding 4 - the tests disagree by design: **Observation 2** (labelled as a restatement of Chen et al. 2025 Cor. 1 in the Harsanyi form of v: an AND term counts toward rescue / keep only when all its members are in the set and toward removal as soon as one is, an OR term the other way round) plus our freezing term (keep_cf < rescue in 72 / 77 cells); one worked example scored by every test; units needed per test; recommendations (H, active-unit size) | 1.0 | Fig. 6 (a) single-unit anatomy (swap vs mean ablation), (b) units for 50 % per test, (c) rescue vs keep_cf | `relp_moe_p10_metrics.md` 2, 6.2; `relp_moe_p10_x1.md` 5 |
| 7 | Implications: practitioner checklist (method by cost, test by claim, size axis); cheap options: 2-step IG, and **Remark 3**: RelP-cf's split Δa·(b+b')/2 + Δb·(a+a')/2 is exactly the two-player Shapley split of the gate x up product (checked algebraically 2026-12-07), so the repair is the same lens applied locally: exact for the bilinear gate, partial because the rest of the network is not bilinear; box: the Mixtral layer-0 expert (a one-unit early site, made by upcycling; Super-Experts-style named object tied to a dense mechanism) | 0.5 | Table 2 (cost vs quality of the cheap options) | `relp_moe_p10_methods.md` 4, `relp_moe_p10_mech.md` 1-2 |
| 8 | Related work (compact; extended version in the appendix) + limitations + conclusion | 0.75 | - | `docs/lit/moe_attribution_novelty.md` 1.4 |

Writing conventions for every section (from the exemplars, section 7):
- section titles state the finding (Arditi et al.); a bold one-sentence takeaway opens each results subsection (SAEBench) or a two-line
  takeaway box closes it (Gu et al.);
- caption titles state the finding; every formal statement is followed within half a page by the figure or number that checks it
  (Vaidyanathan et al.);
- contributions are bold findings with section pointers, "(§ 4)" (Herbst et al., Tigges et al.); the introduction ends with "Findings" and
  "Recommendations for practice" paragraphs, mirrored by § 7 (Zhang & Nanda);
- breadth: aggregate over all 10 models in the figure, depth on one MoE <-> dense pair in the text, the grid in the appendix, with one
  sentence saying so (Stolfo et al.'s footnote, Arditi et al.'s "largest model per family");
- every layer profile on a relative-depth axis with layer 0 as its own tick (Skean et al.; our models have 16-56 layers);
- scoreboards: methods as rows plus Random and routing-statistics rows, MoE | dense column groups, bold = best, underline = not significantly
  worse than the best, "-" for intractable cells, a wins / cells column (MIB, AxBench);
- exhaustive single patching is one contestant, not the referee, with the reason it can lose (MIB 3.3), and the moral in one line, in the
  form of Hanna et al.'s "overlap is no substitute for faithfulness": *agreeing with single patches is no substitute for recovering the
  joint effect*;
- reconcile with Arora et al. in a "why the conclusions differ" paragraph in a non-polemical register (Kantamneni et al., ICML 2025);
- related work late and short (0.5 page), organised by debates ("Does the router break attribution?", "Are routing statistics
  attributions?", "What counts as ground truth?"; Herbst et al.), extended version in the appendix.

Appendix plan: A engines and verification (bit-exact checks, bf16 noise floor, patch semantics at an MoE site); B tasks, pairs, competence
filters; C method details (quadrature, endpoints, router treatment along the path, RelP rules, the RelP-cf derivation); D full scoreboards
per model x task x test with CIs and matched-random rows; E neurons; F granularity (position-free experts); G Shapley details per model
(Qwen3 sampled game, interaction indices); H routing-channel decomposition per task; I tests (definitions, the twin-reference cell, G / H /
CMD, tests against random sets, size axes); J Mixtral layer-0 dossier; K unpaired attribution and routing-literature behaviours; L
LLaMA-MoE v2 and its parent; M reproduction of Arora et al. on Llama-3.1-8B (neutral tone: "with the interpolation applied ..."); N Lu
et al.'s layer-first order; O compute and licences.

## 5. Figure plan

Existing figures are analysis figures (dense heatmaps, 4-6 panels, internal labels); every main-text figure needs a redesign from the
parquet sources (one script per figure under `paper/figures/`, sharing a style file). Candidate sources:

| fig | message (one sentence = caption title) | redesign from |
|---|---|---|
| 1 | "Methods agree on the experts that write the answer and disagree where later layers read an early write through a threshold". Recommended: concept + result side by side (Hanna et al., Makelov et al.): (a0) the margin along the path from the corrupted to the clean run as a step, with the tangent at the corrupted end (single-point methods; the one-unit face); (a) a two-unit smooth threshold game on [0,1]^2 as a heatmap with the two axis paths (single patches, nearly flat), the endpoint-gradient arrows (nearly zero) and the diagonal (Shapley / input IG, crosses the steep band); (b) the same per-method bars for one real all-subset site (Mixtral-8x22B threshold game: singles 2-19 % of the joint effect, Shapley, EAP-IG, RelP); optional strip of all 10 models (best method per model). Alternative (Herbst et al., OLMoE): the headline result itself, the error decomposition MoE vs dense, plus the scoreboard | new; numbers from Fig. 2 / 4 |
| 2 | "Input-path IG is the best selector across 10 models and 16 tasks" - dots per method per model (area over log K) for rescue / faithfulness / completeness, MoE vs dense panels, random baseline line | `relp_moe_p9_cmp_scoreboard.png`, `relp_moe_p10_tests_nonsva.md` |
| 3 | "Single-point methods miss early sites" - share of the effect by layer: exact vs RelP vs IG, three models | `relp_moe_p9_cmp_early_site.png`, `relp_moe_p9_cmp_early_rank.png` |
| 4 | "Early sites are read through a threshold: by one unit or by a coalition" - the taxonomy across models, threshold profiles (dense, Mixtral-8x7B, 8x22B, Qwen3), agreement with Shapley, top-3 sets | `relp_moe_p10_shapley_{profile,scatter,sets}.png`, `..._qwen3sub8_*` |
| 5 | "The router adds one channel" - decomposition of RelP's early-site error by model; routing statistics vs exact effect | `relp_moe_p10_rules.png`, Phase 8 decomposition table, `relp_moe_p10_routing.png` |
| 6 | "The tests reward different units" - single-unit anatomy, units for 50 %, rescue vs keep_cf | `relp_moe_p10_tests_{anatomy,interaction,curves}.png` |

## 6. What goes where (cut list)

| result | main text | appendix |
|---|---|---|
| RelP-paper reproduction (C9) | one sentence in § 2 or § 8 ("our RelP equals the authors' on their model; ...") | M, full |
| LLaMA-MoE (top-2 vs top-1 + shared) | as a control in § 5 and § 6 (router plays no part on SVA; top-2 does not make keep hard) | L |
| neurons | one panel or sentence in § 3 (same order at neuron level; binding: RelP's top 50 hold no subject-token neuron) | E |
| position-free experts | one sentence in § 2 (unit choice) | F |
| IG over the activations | one sentence in § 3 (same quality at 10-27x the cost) | C / D |
| unpaired / zero baseline, routing-literature behaviours | two sentences in § 5 | K |
| Mixtral layer-0 dossier | box in § 7 | J |
| Lu et al.'s layer-first order | one row in Fig. 2 | N |
| patch semantics, noise floor, numerics | one paragraph in § 2 | A |
| task map, writing-against experts | omitted or one sentence | (Phase 9 report) |

## 7. What published papers teach (exemplar and reviewer studies)

Five research agents, 2026-12-07. Full reports (per paper: citation, read status, thesis and title framing, section list with page
budget, figure / table counts, what Figure 1 shows, breadth handling, borrowable devices):

| report | slice | papers |
|---|---|---|
| `docs/lit/paper_exemplars_benchmarks.md` | method comparisons and benchmarks for interpretability methods | 18 |
| `docs/lit/paper_exemplars_moe.md` | MoE interpretability and routing analysis | 14 + 4 for positioning |
| `docs/lit/paper_exemplars_theory.md` | a theoretical lens plus an empirical evaluation (patching, ablation, Shapley, circuit tests) | 12 + 10 short |
| `docs/lit/paper_exemplars_findings.md` | multi-model findings papers; "does a dense technique transfer to a new architecture" | 12 + 4 short |
| `docs/lit/paper_reviewer_expectations.md` | ICML 2027 rules; public reviews of analogous papers | (section 7.4) |

Limits: no paper was read end to end (arXiv HTML: abstract, introduction, headings, captions, key sections; three ICML 2026 / 2025 papers
in full from the PMLR camera-ready); OpenReview answered the exemplar agents with a bot check, so the four exemplar reports contain venues
and presentation types but no review scores. Every entry carries its read status; check it there before quoting.

### 7.1 The exemplars to keep open while writing

| paper | venue | why we copy it |
|---|---|---|
| Hanna, Pezzelle, Belinkov, "Have Faith in Faithfulness" (EAP-IG) | COLM 2024 | the closest shape to S+B: Figure 1 = concept (flat gradient at the point, IG along the path) + headline result; a "Why does EAP-IG work?" section; a one-line moral in the abstract |
| Mueller et al., MIB | ICML 2025 | scoreboard conventions (Random row, "-" for intractable); exact patching as a contestant that can lose, with the reason |
| Wu et al., AxBench | ICML 2025 spotlight | question-plus-answer title answered in the conclusion's first sentence; page-1 figure with every method on two axes; underline = not significantly worse than the best |
| Herbst, Wermter, Lee, "The Expert Strikes Back" | ICML 2026 | the closest MoE analogue: expert as the unit of analysis, an introduction that resolves a named debate, MoE background in one paragraph, contribution bullets ending "(cf. Section N)", MoE vs dense colour-coded headline figure, routing sparsity as a cross-model axis, breadth for cheap measures and depth for causal ones |
| Lasy, Cai, Ayonrinde, RouterInterp | ICML 2026 | boxed, named hypotheses (folklore vs replacement); "A common objection to this picture is ..." paragraph; lean main text (3 figures, 2 tables) |
| Vaidyanathan et al., "The Curse of Multiple Mediators" | NeurIPS 2026 | nearest theory + evaluation paper and most likely "this is known" citation (interaction terms in patching); model for how much theory fits (2 definitions, 2 propositions, 1 theorem, each checked at once), findings (a)-(e) with pointers, a ground-truth defence subsection; it calls exact control of interactions intractable and uses exact patching only, which is the gap our tractable MoE sites and cheap selectors fill |
| Chen, Zhu, Yang, Wang, AND / OR / ADDER gates | NeurIPS 2025 | one definition, one corollary, a toy schematic and a ✓ / ○ / × table classifying method families before any experiment |
| Sen Sharma, Atkinson, Bau, "Locating and Editing Factual Associations in Mamba" | COLM 2024 | the transfer template: a field-level question answered "a qualified yes", one section per transferred tool, the half-failing tool gets a question title ("Attention Knock-out in Mamba?"), the cause moved from the architecture to the task |
| Arditi et al., "Refusal ... Single Direction" | NeurIPS 2024 | claim title; Figure 1 covers all 13 models; findings as section titles; "largest model per family" in tables |
| Skean et al., "Layer by Layer" / Gu et al., "When Attention Sink Emerges" | ICML 2025 oral / ICLR 2025 spotlight | ICML two-column density (6 figures, no tables); takeaway boxes; relative-depth axis; related work in the appendix |
| Su et al., "Super Experts" | ICLR 2026 | a named MoE object with one vivid number and a matched-random control, tied to a dense mechanism: the model for the Mixtral layer-0 box |

### 7.2 Positioning sentences the exemplar studies propose

- *Vaidyanathan et al. (NeurIPS 2026)*: agree and cite; they prove that patching contains interaction terms and study exact patching only,
  calling full control intractable; we give a setting where the full game is computable and show which cheap selector recovers the
  interaction-aware allocation.
- *Owen / Sundararajan & Najmi / Lundstrom & Razaviyayn*: the identity is classical; say so in the proposition header. Ours: the
  consequence for unit selection, the boundary condition, the 10-model test.
- *Hanna et al., AtP\* (gradient saturation)*: separate coalition blindness from saturation. Saturation is a flat region in ONE unit's
  response, cured by interpolating that unit; coalition blindness is a property of several units together: the exact single patch, with no
  gradient involved, is blind too, and a per-unit path with the others held fixed converges to the single patch.
- *Chen et al. (NeurIPS 2025), Heimersheim & Nanda*: present the AND / OR account of the tests as a restatement ("Observation") and claim
  only the freezing term and the evidence.
- *Zhang & Wang, "When Attribution Patching Lies" (NeurIPS 2026, arXiv 2606.09899)*: dense, five families, attribution-patching error from
  the downstream network, largest at layer 0; ours extends the miss to RelP's rules and to MoEs, sizes it, and explains it as a coalition
  effect that exact single patches share.
- *Xu et al. 2611.26075*: concurrent; the routing channel is theirs as a mechanism; we locate and size it at the sites where attribution
  fails, across four MoE families, and show it is not the main source of error.
- *Herbst et al. (ICML 2026)*: they take the expert as the unit and support labels with direct logit attribution; we ask which attribution
  methods find the experts that causally carry a behaviour under held-out patching.
- *Engmann et al. 2606.10703* (non-archival workshop paper): confirm "routing statistics do not predict causal importance" for paired
  counterfactuals, and add that attribution methods recover the causally important experts where routing statistics do not (top-20 overlap
  0.86-0.96 vs 0.01-0.34).

### 7.3 New analyses the studies suggest (CPU, on data already on disk)

1. **Boundary of Proposition 1.** Input interpolation moves a site's units along a network-determined path, not exactly the diagonal; if
   units switch on at different points of the path, IG favours early switchers. Prediction: agreement of input IG with Shapley falls as the
   spread of switching points grows. Would explain 8x22B (EAP-IG vs Shapley r 0.93) vs Qwen3's AND game (0.56) and turn a weakness into a
   tested boundary (the Vaidyanathan et al. Prop. 3.2 -> Fig. 2 move).
2. **Which units each IG variant moves jointly.** IG over the activations interpolates one layer at a time; the early coalitions span layers
   0-2 (8x22B: layer-1/2 relays with single patches of ~0). If per-layer interpolation captures within-layer coalitions only, that explains
   why it trails input IG and recovers 0.08-0.10 of the layer-0 effect in the hybrid. Check before writing the saturation-vs-coalition
   paragraph.
3. **Routing channel vs an MoE design axis** (Herbst et al.'s N_A / N): the routing-channel share of RelP's early-site error against routing
   sparsity (Mixtral 0.25, LLaMA-MoE 0.25 / top-1 + shared, OLMoE 0.125, Qwen3 0.0625) and upcycled vs from scratch. A predictor would be a
   stronger statement than "small in some models"; no predictor is a result too.
4. **A capability matrix** (Chen et al.): method family x site type (additive / threshold-AND / OR / routing channel) x test, filled from
   the lens, then checked against our data.
5. **"Everyone evaluates differently"** (Miller et al. Table 2): how prior MoE-attribution and circuit papers chose unit, direction,
   reference, frozen rest and test; motivates our 2 x 2.

### 7.4 Reviewer expectations and venue rules (`docs/lit/paper_reviewer_expectations.md`)

**ICML 2027 rules** (read on icml.cc by the agent, 2026-12-07; re-check after **2026-12-15**, when the call says submission-process updates
will be announced):
- abstract 2027-01-14, paper 2027-01-22, both 23:59 AoE, strict; the author list is fixed at the abstract deadline; first-stage rejections
  by 02-23, decisions 05-03;
- 8 pages; references, impact statement and appendix unlimited; camera-ready 9 pages; **Impact Statement and a mandatory AI Disclosure
  Statement** (how AI was used and how results were checked: this project used agents for code, analyses, literature and drafting, so
  state the verification - bit-identical engines, the outside-engine replication, the cross-check with the authors' code, the noise floor);
- arXiv allowed; code as an anonymised zip or a frozen anonymous branch, never a link to the project repository; reproducibility "will be
  taken into account";
- **rebuttal: three rounds of at most 5,000 characters, no revised PDF** -> every control a reviewer may ask for must be in the submitted
  appendix;
- work public less than two months before 01-22 (after about 2026-11-22) is concurrent and need not be discussed; Xu et al. 2611.26075
  (2026-11-19 per the literature review), Tigges et al. (Goodfire, 2026-11-10), Shabalin & Piotrowski 2610.24521 and Nguyen 2605.23080 are
  older and must be discussed;
- reviews of accepted papers become public (tone of the Arora et al. part matters beyond the decision);
- **contribution types (new):** authors choose General, Theory, Application-driven, Concept and Feasibility, Negative Results, **Datasets,
  Evaluations and Benchmarks (DEB)** or Position. DEB covers "auditing or stress testing machine learning systems", "identifying ...
  failure modes in widely used benchmarks or evaluations" and "evaluation focused empirical analyses that lead to new scientific
  understanding", needs no new method, and asks authors to "clearly state what scientific claims the ... evaluation supports and explain
  the assumptions and limitations". Reviewers are told not to ask for evidence that would turn a paper into another type. **S+B fits DEB:**
  the comparison is the evaluation, the threshold explanation is the "new scientific understanding", the 2 x 2 of tests and the failure of
  single-patch references are "failure modes of evaluations". It removes the objection that hurt evaluation papers most ("no new method",
  "workshop paper"). B alone would be General.
- COLM 2027 and NeurIPS 2027 dates not announced; ICML and COLM in parallel break the dual-submission rule; a first-stage ICML rejection
  (02-23) still leaves COLM; ICML -> NeurIPS is the natural chain. Do not split the work into two ICML submissions.

**Objections to expect** (15 digests of public reviews from Hugging Face mirrors of OpenReview with papercopilot scores; ranked for S+B):

| # | objection (where it recurs) | covered? | pre-emption |
|---|---|---|---|
| O1 | "The MoE framing is incidental; the findings mirror dense models" (SAFEx: "whether the MoE-specific framing is essential or incidental"; Monet; cross-layer routing) - our own dense result feeds it | partly | pose the question in the paper and answer it: practitioners attribute at expert level and read routing statistics as attributions; we test whether that is safe. Dense-vs-MoE column in the main table; say which findings are general and which MoE-specific (routing channel, routing statistics, expert units, E / k size illusion) |
| O2 | "A leaderboard without insight" (EAP-GP) | yes | the threshold / coalition section in the main text, not the appendix |
| O3 | "Too much; fragmented; the main contribution is hard to find" (Optimal ablation: "trying to do so much in nine pages"; cross-layer routing: "Fragmented Narrative"; Scaling SFC) | partly | one thesis, 3-4 claims, one figure each, fixed vocabulary; main text on 4 MoE + 3 dense models |
| O4 | missing baselines (AtP*, learned masks, MIB, random / bottom-K rows) | partly | AtP* reduces to AtP + GradDrop for expert / neuron units (its QK fix concerns attention nodes): run GradDrop or argue it in the methods table; add bottom-K and random rows; position against MIB |
| O5 | "No ground truth; your reference is unreliable" (Optimal ablation: "Importance is not well-defined"; Have Faith) | yes | define the estimand (held-out effect of the top-K set under three interventions) in § 2; say in one paragraph why single-patch agreement is not the criterion (noise floor figure, coalitions); avoid the word "importance" |
| O6 | metric validity; novelty vs MIB / Zhang & Nanda / Miller et al. | partly | formal definitions; **prove the AND / OR statements ourselves**: reviewers of Chen et al. (NeurIPS 2025, scores 2-5) called its corollaries "not quite rigorous", so do not lean on its Cor. 1; map our names to MIB's (CPR / CMD); novelty table |
| O7 | generality: does the coalition structure generalise? (it holds in 3 of 7 models); SVA-only Shapley; top-2 confound | partly | report the prevalence (additive / threshold / AND / none) and its predictor as the finding; routing-design table; state the single-token-task limit |
| O8 | Shapley design choices (player set = units at the changed token in layers 0-2; denoising game) | partly | sensitivity of the class to the player set and the game direction (CPU from the all-subset data where possible) |
| O9 | tone of the Arora et al. reproduction (ICML 2026 spotlight; its authors are a likely reviewer pool) | yes | lead with what reproduces; "as released"; no "bug" in the abstract; an upstream bug report under a personal account during review could de-anonymise us (D6) |
| O10 | statistics and cost | yes | CIs, significance-aware cell counts ("best or not significantly worse"), cost in forward-equivalents with the implementation caveat (in our streamed engine exhaustive patching is cheaper than 8-step IG on Mixtral) |
| O11 | reusability (a DEB presentation criterion) | partly | release the harness: tasks, pairs, unit definitions, scripts, per-cell results, the all-subset values |

Also inferred by the exemplar studies from what accepted papers pre-empt: several MoE families plus a sentence on scale; matched-random
rows in every causal claim; a practical pay-off; no quantised weights; Shapley baselines (Vaidyanathan et al.'s "Slaying the Hydra" v2 was
revised after review to add sampled Shapley values).

## 8. Before writing: logistics

- **Freeze the numbers.** One script that regenerates every number and table the paper cites from the parquet sources into
  `paper/numbers.json` (the Phase 10 loader bug changed two counts after they had been reported). The paper cites only that file.
- **Decide the units and tests first** (D3, D4 below): every figure depends on them.
- **Optional gap runs** (each 1-3 GPU-h, only if the outline uses them): signed RelP + input interpolation and gradient on the non-SVA tasks;
  keep with routing held at the unablated run (would make § 5's "routing switches do not explain the keep collapse" a direct test).
- **Controls reviewers will ask for, frozen in the appendix before 01-22** (no revised PDF in the rebuttal; section 7.4): AtP* for
  expert / neuron units (= AtP + GradDrop; run it, ~1-2 GPU-h, or argue it in Table 1); bottom-K rows next to the matched-random rows;
  bootstrap CIs and "best or not significantly worse" cell counts; sensitivity of the early-site class and of the Shapley agreement to
  the player set and the game direction (CPU where the all-subset data allow); method orders under H, G, CMD and the per-test areas; a
  routing-design table (experts, k, shared experts, upcycled or not, per model); cost in forward-equivalents with the implementation
  caveat.
- **Proofs.** State and prove the game-form statements ourselves (Proposition 1 with its corollary, Observation 2), proofs in the appendix;
  reviewers called Chen et al.'s corollaries informal.
- **Double-blind:** the GitHub repository KenSu223/MOE is public, contains these results and notes, and a web search for Lu et al. already
  returns it. The submission must not link to it; code goes in as an anonymised zip or a frozen anonymous branch. Whether to make the
  repository private before submission is the user's decision. An upstream bug report to the RelP authors under a personal account would
  also reveal us (D6).
- **AI disclosure** (mandatory): draft it early, with the verification chain.
- **Timeline to ICML 2027** (abstract 2027-01-14, paper 2027-01-22; re-check icml.cc after 12-15): storyline, contribution type and outline
  frozen by 12-11; paper figures, `numbers.json` and the reviewer controls by 12-18; draft v0 of §§ 2-7 by 12-24; introduction, related
  work, appendix, proofs, impact and AI statements by 01-05; internal review 01-05 to 01-12; abstract 01-14; submission 01-22.

## 9. Decisions for the team

1. Storyline: S+B (recommended), S as is, or another option of section 3.1; within S+B, results first (scoreboard, then "why";
   recommended) or theory first.
2. Title shape: claim ("Thresholds, Not Routers ..." / "Coalitions, Not Routers ..."), testbed ("Experts as Ground Truth ..."), or question
   with the answer ("Do Attribution Methods Transfer to Mixture-of-Experts LLMs? Mostly - ..."; fits the MoE-specific framing of section 3.7
   best).
2a. ICML contribution type: Datasets, Evaluations and Benchmarks (recommended for S+B, section 7.4) or General.
2b. Figure 1: concept + real site (recommended) or the headline result (error decomposition MoE vs dense + scoreboard).
2c. Whether to run the five CPU analyses of section 7.3 (all on disk; 7.3.1 and 7.3.2 matter most, because they decide how strongly § 4 can
   state the boundary of the IG-Shapley link).
3. D3 (tests and summary score) and D4 (headline unit) from the Phase 10 report section 10.
4. Venue: ICML 2027 vs COLM 2027 (the 2026-12-14 checkpoint in the Phase 10 plan).
5. Whether to run the two optional gap experiments, the reviewer controls of section 8 (AtP* / GradDrop, bottom-K rows), and the three
   checks of section 3.7 (matched-parent Shapley on LLaMA-MoE first).
6. Repository visibility before submission / anonymised code release; no upstream bug report during review (D6).
