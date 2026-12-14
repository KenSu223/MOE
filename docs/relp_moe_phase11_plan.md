# Phase 11 plan: the team meeting of the week of 2026-12-07 (after the paper plan)

Written 2026-12-13 (coordinator session) from the user's meeting notes. Inputs: `docs/paper_storyline_icml2027.md` (paper plan, sections
3.6 RelP-cf and 3.7 MoE-specific findings), `results/sections/relp_moe_p10.md` and its component sections, `docs/relp_moe_literature_review.md`
and `docs/lit/*.md`, `results/tables/relp_moe_p10_repair.md`. Nothing has been run for this plan; section 4 reads numbers already on disk.
GPU work waits for the user's approval (section 10).

## 0. Summary

- The notes ask for three things. (1) **Make the RelP finding defensible**: are we the first, is it true, and what is the formal
  statement of the coalition effect, with its literature and the pros and cons of IG / Shapley. (2) **Say something about how MoEs work**,
  not only which method wins, and place each finding against prior MoE work and prior dense work. (3) **A second path**: what in RelP has
  to change, and whether RelP-cf (our single-pass repair) gives more, in particular on Arora et al.'s own models and tests.
- Path 1 = the current paper plan (Sarah's storyline with the threshold / coalition spine) with a real MoE-mechanism section. Path 2 = a
  RelP-centred methods paper. Most work items serve both; the ones that do not are marked. Recommendation: run the shared items now
  (literature, CPU analyses, about 15-20 GPU-h), decide the path around 2026-12-18 when RelP-cf has been tested on Arora et al.'s models.
- Already on disk (section 4): RelP-cf raises faithfulness on SVA in 5 of 6 models and is the best ranking on it at K = 20 in Qwen3 and
  Mixtral; completeness is mixed and worse at K = 5 in 4 of 6 (it now ranks the early units, which are sufficient but redundant; IG shows
  the same trade-off). The literature review of 2026-11-24 found no published failure analysis of RelP; it needs a refresh.
- New ideas this plan adds: (a) a matched-parent test of "cutting an MLP into experts turns a one-unit early feature into a coalition"
  (LLaMA-MoE vs its parent with the parent's neurons grouped by the same partition); (b) predicting the size of the routing channel from
  how much later routing decisions carry the label (mutual information); (c) pairwise expert statistics on three levels (co-routing,
  information about the label, causal interaction) and whether the cheap ones predict the causal one; (d) RelP-cf in the authors' code
  on Llama-3.1-8B and Gemma-2, and on the original RelP paper's benchmark, where RelP claimed to handle the layer-0 MLP.

## 1. Meeting notes (verbatim, from the user, 2026-12-13)

First block:

> Are we the first to find the drawback of RelP? Is it true?
> Coalition effect literatures - formalize our finding / if other people have talked about this
> Pros and cons of using IG/shapley values over input interpolation
> We have results, provide hypothesis in discussion?
> Calculate statistics for pairs of experts like mutual information

Line typed by the user between the blocks:

> Does RelP-cf work in improving completeness/faithfulness?

Second block:

> Comparison is not enough for a paper - say something about how MOE works -> what this tells us about MOE models -> either align or
> contrast with prior works on MOEs
> -> either align or contrast with prior works on Dense models?
> Second path: details of RelP -> what needs to change -> results across dense/MOE
> !! Does RelP cf give us more interesting stuff -> results on Arora's models
> MOE -> what is good / not
> Common drawbacks across MOE/Dense

## 2. The notes in six themes

| theme | notes | what is asked |
|---|---|---|
| A. Validity and novelty of the RelP drawback | "first to find the drawback", "Is it true?" | a literature answer, and evidence that the drawback is not an artefact of our port, metric or reference |
| B. Coalitions, formally | "coalition effect literatures - formalize", "pros and cons of IG / Shapley over input interpolation" | a formal statement (game, interaction terms, when IG = Shapley) placed in the literature on interactions; a balanced comparison of IG and Shapley as tools |
| C. Discussion | "provide hypothesis in discussion" | for each result without a tested explanation, a stated hypothesis and, where cheap, a test |
| D. Pairs of experts | "statistics for pairs of experts like mutual information" | pairwise statistics (co-routing MI and others) and what they say about coalitions |
| E. Path 2: RelP | "RelP-cf ... completeness / faithfulness", "details of RelP -> what needs to change -> results across dense / MoE", "!! RelP-cf ... Arora's models" | RelP-cf on all three tests; RelP-cf on Arora et al.'s models and tests; which rules must change and whether a fuller repair works |
| F. Path 1: what the paper says about MoEs | "comparison is not enough", "align or contrast with prior works on MoEs / dense", "MoE -> what is good / not", "common drawbacks across MoE / dense" | mechanism findings about MoEs, each placed against MoE and dense literature; a good / bad list for MoE interpretability; drawbacks shared with dense models vs MoE-specific |

Reading of "Arora's models": Arora, Wu, Steinhardt, Schwettmann 2026 (arXiv 2601.22594, ICML 2026) use Llama-3.1-8B (base and Instruct)
and Gemma-2 2B / 9B (`docs/lit/relp_rules.md` Q2). The original RelP paper (Jafari, Eberle, Khakzar, Nanda 2025, arXiv 2508.21258) uses
GPT-2 small / medium / large, Pythia-70M / 410M, Qwen2-0.5B / 7B and Gemma2-2B. Both sets are covered below (decision D2).

Reading of "statistics for pairs of experts like mutual information": not fixed by the notes. Three levels are proposed (A3) and the
user is asked to confirm (D3).

## 3. Each note: what we have, what is missing, which work item

| note | what we already have | missing | items |
|---|---|---|---|
| first to find RelP's drawback? | literature review 2026-11-24: no published failure analysis of RelP; dense precedent for attribution patching (Marks et al. App. H; Zhang & Wang 2606.09899); RelP's own paper claims it FIXES the layer-0 MLP in GPT-2 (non-gated; half rule not used) and has its lowest agreement on its only large gated model, Qwen2-7B (0.55-0.62); Li & Subramani 2605.08348: EAP-IG and RelP disagree (Spearman 0.36) without saying which is right | a refresh (3 weeks old; the field moved monthly); Arora et al.'s public ICML 2026 reviews; a precise statement of WHAT the drawback is | L1, V-statement in A1 |
| is it true? | exact single-patch grids and all-subset Shapley references; held-out evaluation; 10 models; the authors' code gives our RelP scores (Pearson 1.000 once the causal mask is restored); the miss also occurs in dense models (so not a routing artefact); the miss is linearisation (Phase 8 / 10 decompositions) | (a) the drawback shows under rescue and small K and is hidden under Arora et al.'s ~200-neuron mean-ablation test, so the claim must name the test; (b) RelP's own claim on GPT-2's layer-0 MLP is unreconciled; (c) no fp32 check of RelP's early-site score; (d) Shapley reference only on SVA | A1, X2, V1 |
| coalition literature, formalise | Proposition 1 (Owen's multilinear extension) + corollary and Observation 2 (tests in Harsanyi form) planned in the paper plan § 4 / § 6; interaction indices computed in X8 (`x8_interactions.parquet`, 7 models); literature on interactions covered only thinly (Harsanyi 4 mentions, Quanshi Zhang's AND-OR interactions 1, no Grabisch-Roubens, no SHAP-IQ, no mutual-information / synergy literature) | a dedicated review; the Harsanyi spectrum of each measured site; proofs; the boundary of the IG = Shapley link | L2, A2, A5 / X5, W1 |
| pros and cons of IG / Shapley | `docs/lit/ig_methods.md`; X8 agreement numbers (EAP-IG vs Shapley 0.93 in Mixtral-8x22B, 0.56 in Qwen3's AND game where Banzhaf reaches 0.97); step convergence (2 steps = 8); IG over the activations vs inputs; frozen vs live router on the path | a balanced table (axioms, path, baseline, cost, off-distribution points, AND / OR games, selection vs credit) with our evidence per row; the two checks of paper plan 7.3.1 / 7.3.2 | L3, A5, A6, W2 |
| hypotheses in the discussion | several results explained by elimination only (binding, OLMoE without an early site, task dependence of the routing channel, RelP-cf overshoot, keep collapse in deep models) | an inventory with one hypothesis and one test each; the cheap tests run | A7, W3 (+ X3, X6, X7) |
| pairs of experts, mutual information | causal pairwise interactions at the early site (X8, 7 models) and at the late site (Phase 2 exact subsets, Qwen3 L42 / L44, Mixtral L18 / L19: pairwise interactions ~0); routing records for every task (`patch_full/routes.pt`, step-4 `routes_T*.pt`) | co-routing MI, label MI and synergy of pairs; their relation to the causal interactions | A3, A4, X8 |
| RelP-cf on completeness / faithfulness | X10: keep and remove at K = 5 / 20 / 50 for 23 cells (section 4) | log-K areas, H, wins per cell with CIs; twin-reference keep (keep_cf) for RelP-cf (the mean-reference keep is ~0 at K <= 20 on most non-SVA cells, so uninformative there); neuron level | A1, X9 |
| path 2: what in RelP must change | rule table (7 models), freeze decompositions, RelP-cf / no half rule / gate detached / LXT router split; binding defeats every variant; RelP-cf scores overshoot 1.3-15x | counterfactual rules for the other nonlinear pieces (SiLU / GELU secant, QK and attention x V products, normalisation); which frozen quantity loses binding | X7 |
| RelP-cf on Arora's models | RelP-cf on Llama-3.1-8B in our pipeline (SVA K = 5 rescue 0.97 vs RelP 0.67; keep K = 20 0.44 vs 0.43) | RelP-cf in the authors' code, with their pairs and tests, at neuron level; Llama-3.1-8B-Instruct, Gemma-2 2B / 9B; the original RelP benchmark (component-level agreement with activation patching on IOI) | X1, X2 |
| how MoEs work; align / contrast with MoE and dense work | paper plan 3.7 (which findings are MoE-specific); MoE findings C4, C6, C7 and the task map; literature files on specialisation and early experts | mechanism claims framed as findings about MoEs, each with a tested cause where possible; an align / contrast table against MoE AND dense literature | A8, A9, L4, L5, X3, X4, X6 |
| MoE: what is good / not; common drawbacks | paper plan 3.7 table | a two-sided table (good / bad for interpretability; shared with dense / MoE-only) | A8, W4 |

## 4. What the data on disk already say (preliminary; numbers from `results/tables/relp_moe_p10_repair.md`)

**Does RelP-cf improve faithfulness / completeness?** Held-out, signed rankings, whole units; keep = faithfulness with the mean
reference (higher better); remaining after removal = completeness (lower better).

| SVA, K = 20 | Qwen3-30B-A3B | Mixtral-8x7B | OLMoE | Qwen3-4B | Mistral-7B | Llama-3.1-8B |
|---|---|---|---|---|---|---|
| keep: RelP -> RelP-cf (IG 2 steps) | 0.27 -> **0.47** (0.31) | 0.05 -> **0.20** (0.07) | 0.62 -> 0.68 (0.68) | 0.77 -> 1.02 (0.95) | 0.31 -> 0.51 (0.57) | 0.43 -> 0.44 (0.63) |
| remaining after removal: RelP -> RelP-cf (IG 2 steps) | 0.27 -> 0.45 (0.44) | 0.34 -> 0.22 (0.18) | 0.18 -> 0.25 (0.22) | 0.04 -> 0.00 (0.01) | 0.15 -> 0.08 (0.08) | 0.03 -> 0.03 (0.01) |
| remaining after removal at K = 5 | 0.57 -> 0.77 (0.86) | 0.63 -> 0.79 (0.82) | 0.43 -> 0.58 (0.57) | 0.37 -> 0.29 (0.33) | 0.52 -> 0.67 (0.71) | 0.39 -> 0.22 (0.19) |

- Faithfulness: better in 5 of 6 models at K = 20; in Qwen3 and Mixtral-8x7B RelP-cf has the best keep of every ranking (above 2-step IG
  and exhaustive patching).
- Completeness: better at K = 20 in Mixtral, Qwen3-4B and Mistral-7B, worse in Qwen3 and OLMoE; worse at K = 5 in 4 of 6. 2-step IG has
  the same pattern. Reading: RelP-cf moves RelP toward IG on all three tests, because it now ranks the early units, which are sufficient
  (rescue, keep) but redundant (removing them leaves 0.62-0.99 of the difference; Phase 10 anatomy).
- Other tasks: the mean-reference keep is about 0 at K <= 20 for whole experts in most non-SVA cells, so it cannot separate rankings
  there; removal is mixed (Mixtral IOI 0.52 -> 0.06 and CounterFact 0.77 -> 0.62 better; OLMoE IOI 0.39 -> 0.52 and Mistral-7B binding
  0.11 -> 0.52 worse). A proper answer needs the log-K areas and the twin-reference keep (A1, X9).

**Are we the first?** Probably for RelP, with care: no failure analysis of RelP was found on 2026-11-24 (the field produced two of the
closest papers in the five weeks before that); the dense miss of attribution patching at the layer-0 MLP is published (Marks et al.),
and RelP's authors claim the opposite for GPT-2. So the defensible claim is narrower than "RelP fails": "a one-point linearisation, RelP
included, under-ranks early units whose effect later layers read through a threshold; this shows in small-K rescue and in disagreement
with Shapley references, and is hidden by large-circuit mean-ablation tests". L1 refreshes the search and X2 tests the GPT-2 claim.

## 5. The two paths and how this plan serves both

| | Path 1: comparison + how MoEs work (current paper plan, S+B) | Path 2: RelP methods paper |
|---|---|---|
| thesis | methods agree on writers, fail at threshold sites; the MoE changes three things (routing channel, weaker exhaustive reference, features cut into coalitions of experts) | RelP's one-point rules lose early, thresholded effects; counterfactual rules repair them at one pass; results across dense and MoE, including the authors' own models |
| needs | theme F with tested causes (X3, X4, X6, A3, A4); B formal section; A / C | X1, X2, X7, X9; A1; B as the theory of the repair |
| risk | the MoE section stays descriptive | RelP-cf is dominated by 2-step IG and fails on binding (paper plan 3.6); unless X7 calibrates it and fixes binding, novelty is thin |
| fits | ICML 2027 (Datasets, Evaluations and Benchmarks track) | ICML 2027 only if X1 + X7 are strong; otherwise NeurIPS 2027 |

Shared by both: L1-L3, A1, A2, A5-A7, X1, X2, X5, X9. Path 1 only: L4-L5, A3-A4, A8-A9, X3, X4, X6, X8. Path 2 only: X7.
Recommendation: start the shared items and the cheap path-1 items now; decide on 2026-12-18 with A1, X1 and X2 in hand. My expectation,
to be revised by the data: path 1 for ICML with RelP-cf as one section ("the lens predicts where the repair works"), path 2 later.

## 6. Literature (L; one deep-research sub-agent per topic, as before; output `docs/lit/<topic>.md`, BibTeX merged into `docs/lit/references.bib`)

Each agent gets our results, the questions, and the existing topic files to extend rather than redo; it marks read status per entry.

- **L1 RelP drawback, novelty refresh (since 2026-11-24).** Failure analyses of RelP / LRP-type rules on LLMs; RelP versions and
  follow-ups (Jafari et al., Arora et al., ADAG, Li & Subramani, Shabalin & Piotrowski); Arora et al.'s ICML 2026 reviews (public for
  accepted papers; try OpenReview by hand if the bot check blocks); any comparison of RelP with IG over the inputs; the conditions of
  RelP's GPT-2 "MLP0" claim (their Figure 2). Answer: are we first, and what exactly may we claim. Output `docs/lit/relp_drawback_novelty.md`.
- **L2 Coalitions and interactions.** Cooperative game theory (Harsanyi dividends, Shapley interaction index of Grabisch and Roubens,
  Banzhaf, Owen's multilinear extension); ML interaction attribution (Shapley-Taylor, Faith-Shap, Integrated Hessians, Archipelago,
  SHAP-IQ / shapiq, Neuron Shapley); the AND-OR interaction line of Quanshi Zhang's group (sparse interaction primitives); mechanistic
  interpretability (Vaidyanathan et al. "Curse of Multiple Mediators", Chen et al. AND / OR / ADDER, hydra effect and self-repair, backup
  heads, OR circuits); distributed early features (superposition, Gurnee et al. "Finding Neurons in a Haystack", detokenisation);
  information-theoretic synergy (interaction information, partial information decomposition, recent "synergy in LLMs" work, to verify).
  Answer: has anyone shown that single-unit and single-point attributions miss threshold / AND sites in transformers, and what is the
  standard formal language. Output `docs/lit/coalitions_interactions.md`.
- **L3 IG vs Shapley as tools.** Aumann-Shapley and path methods (Friedman; Sundararajan & Najmi "Many Shapley Values"; Lundstrom &
  Razaviyayn), baselines and off-distribution points (Sturmfels et al.; Kapishnikov et al. Guided IG; Erion et al. expected gradients;
  Frye et al. on-manifold Shapley), removal-based explanations (Covert, Lundberg, Lee), problems with Shapley explanations (Kumar et al.;
  "true to the model or to the data"), impossibility (Bilodeau et al.), cost and sampling (KernelSHAP, permutation sampling), use in
  circuit discovery (EAP-IG, MIB). Extends `docs/lit/ig_methods.md`. Output `docs/lit/ig_vs_shapley.md`.
- **L4 MoE mechanisms to align / contrast with (refresh + targeted).** Routing carries information (routing weights as embeddings),
  expert co-activation and collaboration (OLMoE co-activation analysis, DeepSeekMoE's combinatorial argument for fine-grained experts,
  merging and pruning by co-activation), MoEfication and emergent modularity (dense FFNs split into experts by co-activation), upcycling
  (sparse upcycling, drop-upcycling, LLaMA-MoE construction), fine-grained vs coarse experts, shared experts. Extends
  `docs/lit/moe_specialisation.md` / `early_experts.md`. Output `docs/lit/moe_mechanisms_align.md`.
- **L5 Dense findings to align / contrast with.** Subject-verb agreement mechanisms (Lakretz et al. number units, Finlayson et al.,
  Mueller et al., Marks et al., Ferrando & Costa-jussà), the first MLP as extended embedding / detokeniser (McDougall et al., Nanda et
  al., Gurnee et al.), stages of inference, factual recall sites (Meng et al., Geva et al.), self-repair, attribution failures in dense
  models (Marks App. H, AtP*, Zhang & Wang). Output `docs/lit/dense_mechanisms_align.md`.

## 7. Analyses of results on disk (A; CPU)

- **A1 RelP-cf on the three tests.** Capped log-K areas (rescue, keep with the mean reference, 1 - remove), H, wins / cells with
  bootstrap CIs, for RelP, RelP-cf, no half rule, RelP + 2-step interpolation, 2-step IG, exact, random; 23 cells; plus the statement of
  the drawback by test (where RelP's miss shows and where it is hidden). Source: `results/relp_p10/repair/addback.parquet`.
- **A2 Harsanyi spectrum of each early site.** From the exhaustive X8 subsets (Mixtral-8x7B, Mixtral-8x22B, Mistral-7B, Qwen3-4B,
  Llama-3.1-8B; Qwen3 sub-game): share of the joint effect in order-1, order-2 and higher dividends; a coalition index per pair and model;
  relation to the one-unit predictor (share of the residual difference one unit writes). Formalises "additive / threshold / AND / none".
- **A3 Pairwise expert statistics, three levels.** (a) Co-routing: pointwise and normalised MI of the routing indicators of expert pairs,
  within a layer and between adjacent layers, on the task prompts and on a generic corpus (X8); (b) information about the label: MI of each
  expert's routing with the pair label (A vs B) and the interaction information of pairs (synergy vs redundancy); (c) causal interaction:
  Shapley interaction index / synergy at the early site (X8) and at the late site (Phase 2 subsets). Question: do the cheap statistics (a,
  b) predict the causal one (c)? Extends "routing statistics are not attributions" from units to pairs.
- **A4 Does label information in later routing predict the routing channel?** Per cell, MI between the later layers' routing decisions
  (positions from the changed token on) and the label, against the measured routing share of RelP's early-site error (Qwen3 SVA 91 %,
  CounterFact 61 %, two-hop 36 %; Mixtral 1 % / 20 % / 46 %; LLaMA-MoE <= 2 %; OLMoE). Prediction: high routing MI downstream <-> large
  channel. If it holds, the channel becomes a measurable property of a model and task, not an anecdote.
- **A5 Boundary of the IG = Shapley link (paper plan 7.3.1).** Input interpolation moves the site's units along a network-made path, not
  the diagonal; prediction: IG-Shapley agreement falls as the spread of the units' switching points along the path grows (would explain
  0.93 in Mixtral-8x22B vs 0.56 in Qwen3). Needs per-step unit states at layers 0-2 (X5, tiny).
- **A6 Which units each IG moves together (paper plan 7.3.2).** From `x8_units.parquet` (columns `igact`, `ig_std`, `ig_path`,
  `shapley`): does IG over the activations track Shapley within a layer and fail for coalitions spanning layers 0-2?
- **A7 Discussion hypotheses with cheap checks** (W3): OLMoE without an early site (embedding vs layer-0 share of the residual difference),
  neuron counts vs neuron-pool size across the 10 models, IG's failure on Qwen3 e3_e2a at K = 5 (sign changes of the margin along the path,
  `deltas` in the path files), RelP-cf overshoot vs depth.
- **A8 MoE good / bad and common drawbacks** (draft in section 9 W4), every row with its evidence and its dense control.
- **A9 Align / contrast table** (after L4 / L5): each finding x prior MoE work x prior dense work -> agrees / contrasts / new.

## 8. Experiments (X; GPU through `scripts/gpu_queue.sh`; estimates from Phase 10 timings)

| id | what | why (note) | models | est. GPU-h | path |
|---|---|---|---|---|---|
| X1 | RelP-cf in the authors' code (rule in their gated-MLP product, needs the patch run's gate / up activations), verified against our RelP-cf on Llama; their pairs and ours; their faithfulness / completeness curves at neuron level plus our rescue; rankings RelP (mask fixed), RelP-cf, no half rule, IG over the activations (interpolation fixed), 2-step IG over the inputs | "!! RelP-cf on Arora's models", "is it true" | Llama-3.1-8B (on disk), Llama-3.1-8B-Instruct, Gemma-2-2B, Gemma-2-9B (gated: byte-identical mirrors to find, as for Llama) | 6-8 | both |
| X2 | The original RelP benchmark: component-level agreement with activation patching on IOI (their Table 5) with RelP and RelP-cf; plus our SVA early-site test (exact layer-0 MLP vs RelP rank) on the non-gated models | reconcile with RelP's GPT-2 MLP0 claim; is the miss specific to gated MLPs / large writes | GPT-2 small, Pythia-410M (non-gated controls), Qwen2-0.5B, Qwen2-7B, Gemma2-2B | 2-3 | both |
| X3 | Matched-parent Shapley: all-subset game at the early site of LLaMA-MoE top-2 and top-1 + shared, and of the parent Llama-3-8B-Instruct with its layer-0 MLP split into the SAME neuron groups as the experts (mapping recovered by weight-row matching, to verify) | how MoEs work: does cutting an MLP into experts create the coalition, or inherit it | LLaMA-MoE v2 x2 + parent | 1-2 | 1 |
| X4 | Neuron-level coalitions inside a dense layer-0 MLP: sampled Shapley and interactions over the top ~16 neurons (or neuron groups) | the dense side of X3; superposition reading | Qwen3-4B, Llama-3.1-8B, Mistral-7B | 1-2 | 1 |
| X5 | Per-step unit states at layers 0-2 along the input path (16 steps) for the X8 pairs | A5 | the 7 X8 models | < 1 | both |
| X6 | Keep / remove with routing held at the unablated run (the direct test of the router under ablation; open since Phase 10) | how MoEs work: routing channel under ablation | Qwen3, Mixtral-8x7B, OLMoE; SVA + 2 other tasks | 2-3 | 1 |
| X7 | RelP-cf-full: counterfactual rules for every nonlinear piece (secant factors for SiLU / GELU, midpoint splits for QK and attention x V, normalisation), single pass; freeze decomposition of binding (attention pattern / norm / SiLU) | "details of RelP -> what needs to change"; binding; RelP-cf calibration | Qwen3, Mixtral-8x7B, Qwen3-4B, Mistral-7B; binding + SVA | 4-6 (+ 1-2 days code) | 2 |
| X8 | Routing-only pass on a generic corpus (1-2k sequences) | co-routing baselines for A3 | every MoE on disk | < 1 | 1 |
| X9 | Twin-reference keep (keep_cf) and neuron-level scores for RelP-cf | A1 on the non-SVA cells; RelP-cf at Arora et al.'s granularity in our pipeline | 6 SVA models + non-SVA cells | 3-4 | both |
| V1 | fp32 RelP early-site score on one dense model | is the miss numerics? (expected: no) | Qwen3-4B | < 0.5 | both |

Core set (X1-X6, X8, X9, V1): about 17-24 GPU-h. With X7: about 22-30 GPU-h. Phase 10 used about 66.

## 9. Writing (W)

- **W1 Formal section** (paper § 4 / § 6): Definition (site game v(S) on the units at the changed token, denoising direction), Harsanyi
  decomposition, Proposition 1 (classical, Owen 1972: Shapley = gradient of the multilinear extension along the diagonal; single patch =
  one axis from the empty corner; endpoint gradient = derivative at that corner), corollary (unanimity / threshold games), Proposition 2
  (new, our boundary: IG along a network path equals Shapley when the units switch together; bias toward early switchers otherwise; A5
  checks it), Observation 2 (tests in Harsanyi form, plus the freezing term). Proofs in the appendix, written by us (reviewers called Chen
  et al.'s corollaries informal).
- **W2 IG vs Shapley, pros and cons** (one subsection + appendix table). Rows: axioms (efficiency, symmetry, dummy, linearity,
  implementation invariance), path dependence, baseline / endpoint dependence, off-distribution intermediate points, router switches
  along the path, cost (2-step IG ~3 RelP passes; exact Shapley 2^n patches, n = 6-9 at our sites, sampling beyond), credit vs selection
  (Shapley splits an AND term 1/n each, so top-K by Shapley needs every member; our top-3 sets: optimum 0.82-0.95, Shapley 0.77-0.94,
  EAP-IG 0.70-0.90), Banzhaf vs Shapley in the AND game, noise. Each row: what theory says (L3), what our data show.
- **W3 Discussion hypotheses** (each: result, hypothesis, test, status):
  1. early site one unit vs coalition: decided by how the dense MLP was cut into experts (copies keep one unit, partitions and
     fine-grained experts split it) -> X3, X4, A2;
  2. routing channel depends on the task: large when later routing carries the label -> A4, X6;
  3. binding defeats every RelP variant: the loss is in the frozen attention pattern -> X7;
  4. OLMoE has no early site: the difference is written by the embedding / attention path, not through a threshold -> A7;
  5. Mixtral needs more neurons than Mistral, LLaMA-MoE as many as its parent: neuron pool per layer -> A7;
  6. keep collapses in deep models: the share of the network frozen at the mean -> X6 and the 2 x 2 of Phase 10;
  7. RelP-cf overshoots: exact per gate product but the rest of the backward is linearised at one end, so errors compound -> X7;
  8. IG fails on Qwen3 e3_e2a at K = 5: non-monotone path -> A7.
- **W4 MoE good / bad and common drawbacks** (draft, to be checked against A8 / L4 / L5):

  | | for interpretability, MoE is ... | evidence |
  |---|---|---|
  | good | discrete, sparse units: exact all-subset references are tractable at real sites | X8 (6-9 players per pair in the Mixtrals) |
  | good | a dense parent often exists (upcycled or partitioned): a controlled comparison | Mistral-7B / Mixtral, Llama-3-8B-Instruct / LLaMA-MoE |
  | good | one expert can carry a behaviour (crisp object) | Mixtral L0E002 |
  | good | late experts are task-specific; routing statistics are a cheap screen | Phase 9 map; routing top-20 as pre-filter |
  | bad | a routing channel no frozen-router method sees | Qwen3 20-91 % of RelP's early-site error by task |
  | bad | exhaustive single-expert patching is noisier (routing near-ties) | bf16 floor 3x the dense sibling |
  | bad | features can be cut into coalitions of experts | Qwen3 AND of ~8 experts; LLaMA-MoE split |
  | bad | routing statistics, sizes and unit choices mislead if read as in dense models | top-20 overlap 0.01-0.34; E / k size illusion |

  | drawback | dense | MoE |
  |---|---|---|
  | one-point linearisation (RelP, attribution patching) misses thresholded early sites | yes | yes |
  | single-unit patches miss coalitions | yes (Mistral-7B) | yes, more often |
  | tests disagree by design (AND / OR, frozen rest) | yes | yes |
  | RelP fails on binding | yes | yes |
  | zero baseline ranks massive-activation units first | (super experts are the MoE form) | yes |
  | routing channel; routing near-tie noise; routing statistics as attributions | no | yes |

- **W5 Align / contrast paragraph per finding** (from A9), for the paper's MoE section and related work.

## 10. Decisions for the user (D)

- **D1 Path.** Run the shared items now and decide path 1 vs path 2 around 2026-12-18 (recommended), or fix a path now.
- **D2 "Arora's models".** Arora et al.'s Llama-3.1-8B (base, Instruct) and Gemma-2 2B / 9B in their code (X1), plus the original RelP
  paper's benchmark (X2)? Gemma-2 and Llama-3.1-8B-Instruct are gated: may we use byte-identical public mirrors, checked as for Llama?
- **D3 Pairwise statistics.** Which was meant: co-routing MI, MI with the label / synergy, causal interaction, or all three (A3, recommended)?
- **D4 GPU.** Approve the core set (X1-X6, X8, X9, V1; about 17-24 GPU-h) now; X7 (path 2) after D1.
- **D5 Venue.** Keep ICML 2027 (abstract 2027-01-14, paper 2027-01-22)? The paper plan's timeline slips about one week with this phase.

## 11. Order and timeline (if D4 is approved on 2026-12-14)

- 12-14: launch L1-L5 (parallel agents); CPU A1, A2, A6, A3 part (c), A7; code for X1 (rule in the authors' code) and X5; mirror checks and
  downloads (one at a time, hashes verified).
- 12-15 to 12-18: GPU X1, X2, X5, X9, V1, then X3, X4, X6, X8; A3-A5 as data arrive.
- 12-18: decision point D1 with A1, X1, X2; X7 only if path 2 is chosen or binding matters for path 1.
- 12-19 to 12-27: W1-W5; paper figures and `paper/numbers.json` (paper plan § 8); X7 if chosen.
- 12-28 to 01-10: draft; 01-10 to 01-13 internal review; 01-14 abstract; 01-22 paper.

## 12. Execution (user decisions 2026-12-13, paraphrased from Chinese)

- D1: no path decision now; do the work, decide from the results.
- D2: "Arora's models" = Llama-3.1-8B (base and Instruct) and Gemma-2 2B / 9B. **X1 runs first on the GPU**: does RelP-cf beat the
  performance Arora et al. get with RelP, on their models, with their code and tests. Gated checkpoints: byte-identical public mirrors,
  checked against the gated repo's LFS hashes / blob ids as for Llama (2026-11-23); if no identical mirror exists, ask the user.
- D3: not specified; all three levels of pairwise statistics (A3).
- D4: launch now: the five literature agents, the CPU analyses and the core GPU set (X1-X6, X8, X9, V1); X7 waits for the path decision.
- The coordinator supervises the phase end to end and keeps monitoring.

Agents (each owns its files; GPU only through `scripts/gpu_queue.sh`; PROGRESS tags `[p11-<agent>]`, coordinator `[relp-p11]`):

| agent | items | GPU job names | owned files |
|---|---|---|---|
| p11-arora | X1, then X2 | `p11-arora-*`, `p11-bench-*` (high priority) | `scripts/relp_p11_arora*`, `scripts/relp_p11_bench*`, `results/relp_p11/arora/`, `results/relp_p11/bench/`, `results/sections/relp_moe_p11_arora.md`, `results/tables/relp_moe_p11_arora*.md`, `results/tables/relp_moe_p11_bench*.md`, `results/figures/relp_moe_p11_arora*` / `_bench*` |
| p11-tests | A1, X9, V1 | `p11lo-tests-*` | `scripts/relp_p11_tests*`, `results/relp_p11/tests/`, `results/sections/relp_moe_p11_tests.md`, tables / figures `relp_moe_p11_tests*` |
| p11-moe | X3, X4, X6, X8, A3, A4 | `p11lo-moe-*` | `scripts/relp_p11_moe*`, `results/relp_p11/moe/`, `results/sections/relp_moe_p11_moe.md`, tables / figures `relp_moe_p11_moe*` |
| p11-theory | A2, X5 + A5, A6, A7 | `p11lo-theory-*` | `scripts/relp_p11_theory*`, `results/relp_p11/theory/`, `results/sections/relp_moe_p11_theory.md`, tables / figures `relp_moe_p11_theory*` |
| p11-lit-{relp,coal,igshap,moe,dense} | L1-L5 | none | `docs/lit/{relp_drawback_novelty,coalitions_interactions,ig_vs_shapley,moe_mechanisms_align,dense_mechanisms_align}.md` |

Coordinator: this plan, `docs/lit/references.bib` merge, synthesis `results/sections/relp_moe_p11.md`, A8 / A9 / W-items, CLAUDE.md, memory.
Low-priority GPU names `^p11lo-` were added to `logs/gpu_queue_lowprio.txt`; low-priority jobs should stay under ~45 min each.
Shared modules (`moetrace/*.py`, existing engines) are not edited; new code goes into new files.

## 13. Live status

- 2026-12-13: plan written. User approved execution the same day (section 12); agents launched.
- 2026-12-13 ~21:15Z: L1-L5 complete; BibTeX merged (+150, 431 entries). Novelty verdict (L1): partly first - Li & Subramani 2605.08348 already report RelP later in depth and less aligned with activation patching than EAP-IG; nobody localises, sizes or explains the miss. Preliminary A1 (RelP-cf vs RelP, 23 cells): rescue +0.08, faithfulness (mean reference) +0.015 (SVA +0.05 in 6 / 6), completeness mixed; no half rule matches RelP-cf on rescue / faithfulness with less completeness cost. A2 / A6 / A7 done (p11-theory). X1 (Arora models) in preparation: all four mirrors byte-identical and downloaded.
- 2026-12-14 ~04:00Z: X1 COMPLETE (6.2 GPU-h with X2). RelP-cf vs Arora et al.'s RelP (mask restored), their pipeline, F@100 mean of 4 SVA tasks: Llama-3.1-8B -0.21, Llama-3.1-8B-Instruct -0.31, Gemma-2-2B +0.29, Gemma-2-9B +0.14; completeness ~unchanged; on Llama the authors' unreported "no half rule" variant is best. Diagnosis (correlational): RelP-cf overshoot grows with distance from the output and amplifies Llama's strong early site (top 100 keeps 2.5-4 late writers vs ~44 for RelP); with SIGNED selection (helps every method) most of the Gemma win disappears (left at K = 50 only). X2 COMPLETE: RelP paper Table 5 reproduces only with the Identity rule switched on (README usage drops it); RelP-cf lifts Qwen2-7B 0.60/0.57/0.54 -> 0.89/0.73/0.67; SVA early-site miss also in non-gated GPT-2 / Pythia. V1 COMPLETE: the miss is not numerics (fp32 = bf16 in Qwen3-4B and Mistral-7B). p11-theory complete except the A7 (i) necessity check (queued). Remaining GPU: p11-tests X9, p11-moe X3 / X4 / X6 / X8.
- 2026-12-14 09:03Z: ALL GPU WORK DONE (11.5 GPU-h; every first-attempt failure re-run successfully). p11-moe complete (X3: coalition inherited from the dense MLP, not created by the cut; X4: dense layer-0 MLPs = threshold coalitions of tens of neurons; X6: routing held moves keep / remove <= 0.13; A3: pair statistics do not predict causal pair interactions; A4: channel tracks label information in later routing, r 0.93). p11-tests complete (X9a twin-reference keep; X9b neuron level: RelP-cf helps K <= 50, hurts K >= 200 faithfulness, Llama worse at every K). The session ended before p11-tests wrote its neuron-level paragraph; the coordinator wrote it from the refreshed table (2026-12-14 ~17:05Z).
- 2026-12-14 ~17:05Z: PHASE 11 COMPLETE. Synthesis `results/sections/relp_moe_p11.md`, Chinese summary `docs/relp_moe_phase11_summary.md`. Not committed. Open: path decision (data favour path 1), X7 only if path 2, commit.

- 2026-12-14: committed and pushed as ca9fd21 (216 MB; 1.9 GB of regenerable node-score tensors, corpus routing records and cache aliases gitignored, Phase 11 block in .gitignore).
