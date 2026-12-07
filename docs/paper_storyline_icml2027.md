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
  except". The results already contain one explanation that ties the answers together: methods agree on the late experts that write the
  answer and disagree where an effect needs a **coalition** of units (early sites); single patches, RelP and the plain gradient see one
  corner of the coalition game, input-path IG integrates along it (Shapley via Owen's multilinear extension); the router adds one channel
  but is not the main obstacle; and the same AND / OR structure explains why the tests disagree. Working title: **"Coalitions, Not Routers:
  What Attribution Methods Miss in Mixture-of-Experts Language Models"** (alternatives in section 3.3).
- **Use the MoE as a testbed, not as the villain.** "MoE breaks attribution" is not what the data say (the early-site miss happens in dense
  models too; in Mixtral and LLaMA-MoE the router plays no part in RelP's miss). What the MoE gives us is a unit that is discrete, routed
  and sparse per token, so exhaustive single-expert patching and exact all-subset (Shapley) references are tractable; that is what makes
  the evaluation possible, and the MoE-specific findings (routing channel, routing statistics vs causal effect, upcycled experts, super
  experts under a zero baseline) become results of the evaluation rather than its premise.
- **Cut hard.** Main text: 6 figures + 2 tables, 4 findings. The RelP-paper reproduction, LLaMA-MoE details, position-free units,
  neurons, IG over the activations, unpaired behaviours and most of the Mixtral layer-0 dossier go to the appendix with one sentence each in
  the main text.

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
| C3 | Early sites are coalition / threshold games; single patches are not a gold standard | strong, novel | all-subset patching: singles sum to 0.02-0.19 of the joint effect (8x22B), near-pure AND in Qwen3 (singles 0.02-0.04); Shapley agreement EAP-IG 0.93 vs single patches 0.38, RelP 0.19-0.35; Owen's multilinear extension; bf16 noise floor amplified by routing near-ties |
| C4 | The router adds one channel, not the failure itself | medium-strong | Qwen3 early site: later top-k switches 60-87 % + weights 7-28 % of RelP's error; Mixtral / LLaMA-MoE: linearisation (72-80 %), dense: 71-72 % half rule; Llama-3.1-8B: RelP ranks the decisive layer-0 MLP 11.5th; neuron level: RelP's top 50 hold no subject-token neuron in 5 / 5 models (IG 33-48) |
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
   "less than expected; the main failure is general". Stated as a disappointment that sinks the paper; stated as the finding ("coalitions,
   not routers") it is its most quotable result.
3. *The MoE-knowledge part is a grab bag* (layer-0 expert, super experts, labelled experts, German experts, task map). Each item is
   interesting; together they compete with the method story for space.
4. *Too much for 8 pages.* Phase 10 alone has 29 figures and seven component reports.

## 3. Storyline options

### 3.1 The options

| option | thesis | for | against |
|---|---|---|---|
| **S** Sarah's, as is | "We test SOTA attribution methods on MoEs and report what transfers, what the router does, why the tests differ, and what matches MoE folklore" | team choice; novelty sits in the comparison; covers every meeting question | no single take-away; MoE answer undercuts the motivation; space |
| **S+B** (recommended) Sarah's frame with a coalition spine and the MoE-as-testbed argument | "Attribution methods agree on the experts that write the answer and disagree where effects need coalitions of experts; the router adds a channel but is not the main obstacle. Input-path IG approximates coalition shares; single patches and single-point methods cannot." | one explanation ties Q1-Q3 together (C2, C3, C5); turns the MoE "non-result" into a finding; uses what only MoEs give (discrete sparse units -> exact references); keeps every Sarah element | the coalition evidence (Shapley) is SVA / early site only; must avoid sounding like "IG beats gradients, known" |
| **B** insight-first, MoE as instrument | "Single-point attribution misses coalitions; MoE experts make the coalition game exactly computable" | strongest conceptual hook; general relevance beyond MoE | MoE becomes incidental, against the team's choice; a general claim invites "show it on many dense models / edges", which we have only partly |
| **C** evaluation methodology | "Rescue, faithfulness and completeness are three experiments in a 2 x 2; small-circuit faithfulness is low because the rest is frozen" | clean, useful | closest prior work is dense and recent (MIB, Miller et al., Chen et al. NeurIPS 2025); MoE incidental; increment |
| **R** RelP-centric (storyline 1 of the meeting) | "RelP's half rule fails on MoE; our fix matches IG" | simple | the failure is not MoE-specific and not mainly the half rule; RelP-cf is partial and 2-step IG is better (plan 4.3) |
| **K** MoE mechanisms via causal attribution | "Routing statistics mislead; experts are upcycled copies; super experts dominate unpaired attribution" | vivid findings | methods become a tool; overlaps Herbst / Engmann / Su; layer-0 story is one model |

### 3.2 Recommendation: S+B

Keep Sarah's order of questions, but insert the explanation right after the transfer result and let it carry the rest:

1. **Transfer** (Sarah's first element): methods agree on late writers, diverge at early sites; IG over the inputs is the best selector;
   single patches are a weak reference.
2. **Why** (the spine): early sites are coalition games; Shapley = path integral along the diagonal; who tracks it and who does not.
3. **The router** (Sarah's second element): one channel (later routing switches), hidden by a frozen router; present in Qwen3, absent in
   Mixtral / LLaMA-MoE; and routing statistics are not attributions (C6; Sarah's "routing-paper behaviours" and "zero baseline" fold in
   here: unpaired attribution ranks the first-token super experts).
4. **The tests** (Sarah's third element): three experiments in a 2 x 2; the AND / OR reading follows from the same coalition structure;
   what to report.
5. **What it means for MoE interpretability** (Sarah's fourth element, short): a box with the Mixtral layer-0 expert (a coalition of one,
   made by upcycling), task-family experts matching Herbst et al., and a practitioner checklist (which method at which cost, which test for
   which claim, which size axis).

### 3.3 Title candidates

- **Coalitions, Not Routers: What Attribution Methods Miss in Mixture-of-Experts Language Models** (claim title; recommended if the team
  accepts the spine)
- Do Circuit-Discovery Methods Transfer to Mixture-of-Experts Language Models? (question title; safest match to Sarah's frame)
- Attributing to Experts: A Causal Evaluation of Circuit Discovery in Mixture-of-Experts LLMs
- Sparse Experts, Joint Effects: Evaluating Attribution Methods on Mixture-of-Experts Language Models

### 3.4 Draft abstract (S+B, ~190 words)

> Attribution methods for finding circuits in language models were designed and validated on dense transformers, yet frontier models
> increasingly route each token through a few of many experts. We evaluate the main families - activation patching, attribution
> patching, relevance patching (RelP) and integrated gradients (IG) - on six mixture-of-experts (MoE) models and four dense counterparts,
> 16 tasks, and three unit granularities (experts, experts at a position, neurons), measuring every selected set by held-out patching under
> three circuit tests. Expert sparsity lets us compute references that are out of reach in dense models: exhaustive single-expert patches
> and exact all-subset Shapley values. All methods agree on the late experts that write the answer. They disagree at early sites, where
> the effect is a coalition game: single patches recover 2-19 % of the joint effect, and single-point methods inherit this blind spot,
> while input-path IG tracks the Shapley values (r = 0.93) and is the best selector in 25 of 31 MoE settings. The router adds one
> channel - effects carried by later expert switches - but the coalition failure appears in dense models too. The same structure explains
> why the circuit tests disagree. We give practical recommendations and a two-step IG that costs three RelP passes.

(Numbers to be re-derived from the frozen paper tables before submission; section 8.)

### 3.5 Contributions (draft bullets for the introduction)

1. The first causal evaluation of attribution methods on MoE LMs: 6 MoE + 4 dense models, 16 tasks, three granularities, three tests plus
   the twin-reference cell, with exhaustive single-expert patching and all-subset references as ground truth.
2. Methods transfer for late answer-writing experts; single-point methods (RelP, attribution patching) miss early sites; input-path IG is
   the best selector, and two steps suffice.
3. An explanation: early sites are coalition (threshold / AND) games; by Owen's multilinear extension the Shapley value is the gradient
   integrated along the joint path that input interpolation samples; single patches measure the empty-coalition corner, so exhaustive
   single patching is not a gold standard.
4. The router's share: one MoE-specific channel (effects through later routing changes) that frozen-router methods hide; routing
   statistics do not rank causal importance.
5. Why rescue, faithfulness and completeness disagree, and how to report them (2 x 2, H on log K, size as a share of active units).

## 4. Recommended main-text outline (8 pages)

| § | content | pages | figures / tables | source |
|---|---|---|---|---|
| 1 | Introduction: MoEs are where models are going; attribution validated on dense only; the obvious worry (a discrete router breaks gradient-based attribution) and what we find instead; testbed argument; contributions | 1.0 | Fig. 1 | this file 3.4-3.5 |
| 2 | Setup: units (expert, expert-position, neuron); methods as selectors; the methods (router treatment, cost); tests as a 2 x 2; models, tasks, held-out protocol, numerics (bit-exact engines, bf16 noise floor) | 1.25 | Table 1 (methods x granularity x cost x router treatment), small 2 x 2 inset | `relp_moe_p10_tradeoff.md` 3, `relp_moe_p10_metrics.md` 1 |
| 3 | Finding 1 - methods agree on writers, diverge at early sites; IG over the inputs best; single patches weak | 1.25 | Fig. 2 scoreboard (aggregated over tasks, MoE vs dense), Fig. 3 where the effect sits (layer profile: exact vs RelP vs IG) | `relp_moe_p9_cmp_*`, `relp_moe_p10_tests_nonsva.md` |
| 4 | Finding 2 - early sites are coalition games (the spine): definitions (game v(S), Shapley, Banzhaf), Proposition (Owen: Shapley = diagonal path integral; single patch = empty-coalition marginal), measured threshold profiles in three model kinds, agreement with Shapley, top-3 sets | 1.25 | Fig. 4 (a) threshold profile, (b) Shapley vs method scores, (c) top-3 set value | `relp_moe_p10_methods.md` 1, 1b |
| 5 | Finding 3 - what the router adds: decomposition of RelP's early-site error (routing channel vs linearisation) across Qwen3, Mixtral, LLaMA-MoE, dense; routing statistics vs causal effect; zero baseline -> super experts | 1.0 | Fig. 5 (a) error decomposition bars, (b) routing-frequency vs exact effect | `relp_moe_p8.md` 2.8, `relp_moe_p10_mech.md` 5-6, `relp_moe_p10_gran.md` 3-4 |
| 6 | Finding 4 - the tests disagree by design: 2 x 2, AND / OR, freezing; units needed per test; recommendations (H, active-unit size) | 1.0 | Fig. 6 (a) single-unit anatomy (swap vs mean ablation), (b) units for 50 % per test, (c) rescue vs keep_cf | `relp_moe_p10_metrics.md` 2, 6.2; `relp_moe_p10_x1.md` 5 |
| 7 | Implications: practitioner checklist; cheap options (2-step IG, RelP-cf); box: the Mixtral layer-0 expert (coalition of one, upcycling) | 0.5 | Table 2 (cost vs quality of the cheap options) | `relp_moe_p10_methods.md` 4, `relp_moe_p10_mech.md` 1-2 |
| 8 | Related work (compact; extended version in the appendix) + limitations + conclusion | 0.75 | - | `docs/lit/moe_attribution_novelty.md` 1.4 |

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
| 1 | "Methods agree on the experts that write the answer and disagree where effects need coalitions" - left: an MoE layer with the unit types; middle: late writer (all methods agree) vs early coalition (threshold curve); right: one-line scoreboard | new schematic + numbers from Fig. 2 / 4 |
| 2 | "Input-path IG is the best selector across 10 models and 16 tasks" - dots per method per model (area over log K) for rescue / faithfulness / completeness, MoE vs dense panels, random baseline line | `relp_moe_p9_cmp_scoreboard.png`, `relp_moe_p10_tests_nonsva.md` |
| 3 | "Single-point methods miss early sites" - share of the effect by layer: exact vs RelP vs IG, three models | `relp_moe_p9_cmp_early_site.png`, `relp_moe_p9_cmp_early_rank.png` |
| 4 | "Early sites are coalition games" - threshold profiles (dense, Mixtral-8x7B, 8x22B, Qwen3), agreement with Shapley, top-3 sets | `relp_moe_p10_shapley_{profile,scatter,sets}.png`, `..._qwen3sub8_*` |
| 5 | "The router adds one channel" - decomposition of RelP's early-site error by model; routing statistics vs exact effect | `relp_moe_p10_rules.png`, Phase 8 decomposition table, `relp_moe_p10_routing.png` |
| 6 | "The tests reward different units" - single-unit anatomy, units for 50 %, rescue vs keep_cf | `relp_moe_p10_tests_{anatomy,interaction,curves}.png` |

## 6. What goes where (cut list)

| result | main text | appendix |
|---|---|---|
| RelP-paper reproduction (C9) | one sentence in § 2 or § 8 ("our RelP equals the authors' on their model; ...") | M, full |
| LLaMA-MoE (top-2 vs top-1 + shared) | as a control in § 5 and § 6 (router plays no part; top-2 does not make keep hard) | L |
| neurons | one panel or sentence in § 3 (same order at neuron level; binding: RelP's top 50 hold no subject-token neuron) | E |
| position-free experts | one sentence in § 2 (unit choice) | F |
| IG over the activations | one sentence in § 3 (same quality at 10-27x the cost) | C / D |
| unpaired / zero baseline, routing-literature behaviours | two sentences in § 5 | K |
| Mixtral layer-0 dossier | box in § 7 | J |
| Lu et al.'s layer-first order | one row in Fig. 2 | N |
| patch semantics, noise floor, numerics | one paragraph in § 2 | A |
| task map, writing-against experts | omitted or one sentence | (Phase 9 report) |

## 7. What published papers teach (exemplar and reviewer studies)

_To be filled from the five agent reports:_ `docs/lit/paper_exemplars_benchmarks.md`, `docs/lit/paper_exemplars_moe.md`,
`docs/lit/paper_exemplars_theory.md`, `docs/lit/paper_exemplars_findings.md`, `docs/lit/paper_reviewer_expectations.md`.

## 8. Before writing: logistics

- **Freeze the numbers.** One script that regenerates every number and table the paper cites from the parquet sources into
  `paper/numbers.json` (the Phase 10 loader bug changed two counts after they had been reported). The paper cites only that file.
- **Decide the units and tests first** (D3, D4 below): every figure depends on them.
- **Optional gap runs** (each 1-3 GPU-h, only if the outline uses them): signed RelP + input interpolation and gradient on the non-SVA tasks;
  keep with routing held at the unablated run (would make § 5's "routing switches do not explain the keep collapse" a direct test).
- **Double-blind:** the GitHub repository KenSu223/MOE is public and contains these results and notes; the submission must not link to it,
  and the team may want to make it private or prepare an anonymised code release (decision for the user).
- **Timeline to ICML 2027** (abstract 2027-01-14, paper 2027-01-22; re-check the call): storyline and outline frozen by 12-11; paper
  figures and `numbers.json` by 12-18; draft v0 of §§ 2-7 by 12-24; introduction, related work, appendix by 01-05; internal review 01-05 to
  01-12; abstract 01-14; submission 01-22.

## 9. Decisions for the team

1. Storyline: S+B (recommended), S as is, or another option of section 3.1.
2. Title shape: claim ("Coalitions, Not Routers ...") or question ("Do circuit-discovery methods transfer ...").
3. D3 (tests and summary score) and D4 (headline unit) from the Phase 10 report section 10.
4. Venue: ICML 2027 vs COLM 2027 (the 2026-12-14 checkpoint in the Phase 10 plan).
5. Whether to run the two optional gap experiments.
6. Repository visibility / anonymised code release.
