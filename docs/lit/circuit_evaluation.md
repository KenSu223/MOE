# Circuit evaluation: tests, baselines, combined scores and circuit size (literature review, item L5)

Status: COMPLETE (2026-11-24). Agent: literature review for circuit evaluation (Phase 10, item L5).
Scope: Phase 10 plan (`docs/relp_moe_phase10_plan.md`) item L5 and notes N1 / N6 / N14 / N18; extends and checks the seed
scan in section 5.1(d) of that plan. Status marks in the bibliography: [read in full] = full text (and, where named, code)
read by this review; [abstract] = abstract only; [unverified] = not opened.

Our four tests (results/sections/relp_moe_p8.md 2.1; results/tables/relp_moe_p9_cmp.md; docs/relp_transluce_check.md 2c-2d).
A method ranks units (an MoE expert at a token position, or a neuron); the top K form the set C.
- **Rescue** (swap, denoising): run B, paste C's values from A; share of the A-B logit difference restored.
- **Disruption** (swap, noising): run A, paste C's values from B; share of the difference lost.
- **Faithfulness** (keep, mean baseline): run A, keep C, set every other unit of the pool to a calibration mean;
  (m(C) - m(empty)) / (m(A) - m(empty)).
- **Completeness** (remove, mean baseline): run A, mean-ablate only C; same normalisation (share left; ideal 0).

**Answers in brief** (details and sources in the sections named).
- Why the tests differ (2.1-2.4): rescue = pair-specific sufficiency that rewards a cross-section (denoising / PIE; the rest of the
  model recomputes from the pasted unit); faithfulness = task-general sufficiency that needs every AND member of the chain;
  completeness = task-general necessity that is blind to OR-redundancy and backups; disruption equals rescue on symmetric pair
  sets. The early layer-0 unit is a dominant-but-redundant cut point: high rescue, high completeness (little lost), near-zero
  keep alone. Mixtral-8x22B's low keep at small K fits "more of the model held at the mean" plus a distributed early site.
- Combined score (3): none is published for circuits. Recommended: (1) G = log-K area between the capped keep and remove curves
  (SRG analogue, Bluecher et al.; CRS weights, Vaidyanathan et al.), chance-corrected; (2) H = harmonic mean of the log-K areas of
  rescue, keep and 1 - remove (Canby et al.'s harmonic reliability; bottleneck score). Always show the three areas too.
- Size (4): primary axis K on a log scale; secondary axis K as a fraction of ACTIVE units (routed expert-positions; neurons of
  routed experts), since a fraction of ALL units flatters MoEs by E/k (x16 Qwen3-30B-A3B, x8 OLMoE, x4 Mixtral); log-weighted
  areas, not MIB's linear area; K at 80 % as a scalar.
- No counterfactuals (5): Arora et al.'s unpaired run removes the pair from attribution only (zero baseline, absolute logit) and
  is evaluated with zero ablation in their code; the contrast is lost, task-frame units enter; evaluate it with the paired tests
  and with mean (not zero) keep / remove.

## 1. Definitions of the circuit evaluation tests in use

### 1.1 MIB circuit track: CPR and CMD (paper + released code, checked 2026-11-24)

Source: Mueller et al. 2025 (arXiv 2504.13151, ICML 2025), section 3.1 and Appendices B / E; code
github.com/hannamw/MIB-circuit-track at b759df3 (2025-06-30), `MIB_circuit_track/evaluation.py`, `run_evaluation.py`,
`print_results.py`; EAP-IG library github.com/hannamw/EAP-IG (pinned submodule 7af394a; read at e24bafd), `graph.py`.

- **Faithfulness**: f(C, N; m) = (m(C) - m(empty)) / (m(N) - m(empty)), "the formulation of Marks et al. (2025)"; empty =
  "the model with _all_ components ablated (the empty circuit)"; m = logit difference between the original input's answer
  and the counterfactual input's answer.
- **Ablation for evaluation = counterfactual (interchange) patching**: "For both MIB tracks, counterfactual interventions on
  model components provide the basis for all evaluations" (section 2.2), because "components are only ever fixed to values
  that they would actually realize". So MIB's faithfulness is a KEEP test whose "rest of the model" is set to the
  counterfactual run: it is our rescue test read in the opposite direction (run A, everything outside C from B), i.e. the
  complement of our disruption swap, not a mean-baseline test.
  - Code: `run_evaluation.py` passes `--ablation` only into the circuit FILE NAME; `evaluate_area_under_curve` is called
    without `intervention=`, so its default `'patching'` is used for every evaluation, whatever ablation was used to FIND the
    circuit. The library supports `'zero'`, `'mean'`, `'mean-positional'` (per-position mean over a given dataset) and
    `'optimal'`, but the released leaderboard path does not use them.
- **CPR / CMD**: "For all proportions of components k in {.001, .002, ..., 1}, discover a circuit C_k such that |C_k| / |N|
  <= k. Compute the faithfulness f for all C_k. Compute the area under f (CPR) and the area between f and 1 (CMD) using the
  trapezoidal rule." CPR "prioritizes methods that locate components with a positive effect on model performance" (higher is
  better); CMD "prioritizes methods that locate components with any strong effect ... including negative effects" (lower is
  better). The paper calls this "Pareto optimality with respect to two criteria" and says it "has the benefit of capturing
  minimality and faithfulness simultaneously"; the threshold should not "affect comparisons between circuit localization
  methods".
- **What the code integrates** (`evaluation.py`):
  - grid `percentages = (.001, .002, .005, .01, .02, .05, .1, .2, .5, 1)`; circuit at each point = top `int(pct * n_items)`
    units (`apply_topn`).
  - `log_scale=False` by default and `run_evaluation.py` does not set it, so the area is taken over the LINEAR proportion
    from 0.001 to 1 (trapezoids). The interval widths are 0.001, 0.003, 0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5: the last two
    trapezoids (circuits of 20-100 % of all edges) carry 0.8 of the x-range, and everything below 10 % carries 0.099.
    Sparse circuits therefore barely move CPR / CMD; the score is dominated by large circuits. A `log_scale=True` option
    exists (natural log of the proportion) but is unused.
  - CPR = sum of trapezoids of f; CMD = sum of trapezoids of |1 - f|. Neither is divided by the x-range (0.999), so both are
    "areas", not means; CPR > 1 is possible because f is unbounded (Appendix E: "Faithfulness is a fuzzy and unbound metric";
    leaderboard values above 2 appear, e.g. 2.30 for edge activation patching on IOI / GPT-2 in Table 14).
  - **CPR and CMD are computed on different circuits.** `print_results.py` takes CPR from the run with `abs-False` (units
    ranked by SIGNED score, so negative units come last) when it exists, and CMD from the run with `abs-True` (ranked by
    |score|). The paper's wording matches this: CPR rewards positive components, CMD any strong component.
  - Normalisation per point: (ablated - corrupted) / (baseline - corrupted), with `corrupted` = all edges removed (every
    edge on the counterfactual run) and `baseline` = the clean model; means over the batch are taken before the ratio
    (ratio of means).
  - Size: `weighted_edge_count()` counts edges; with neurons, each edge is weighted by the share of its upstream node's
    d_model neurons in the circuit (paper: "the number of edges from a submodule weighted by the proportion of neurons ...
    We then normalize this count by the number of possible edges to obtain a percentage").
- **Completeness is dropped.** Appendix B: completeness is unreliable "as it is easy to reduce performance even without
  ablating the full circuit", and "metrics such as completeness that cannot be tractably computed without access to the
  ground-truth set"; the InterpBench model (known circuit) is scored by AUROC, which "includes completeness".
- **Results relevant to us** (section 3.3): "EAP-IG-inputs with CF ablations generally performs best"; "edge activation
  patching (EActP) does not always perform best ... it dominates for IOI on GPT-2, but not Qwen-2.5 or InterpBench";
  "Circuits found with CF ablations outperform those found with mean or optimal ablations", "the latter two score similarly"
  ("expected, as the setting in which CF circuits are found more closely resembles the evaluation setting"); "node-level
  circuits do poorly ... such circuits simply cannot be as sparse as edge circuits". IOI / GPT-2 CPR (Table 14): random
  0.25, EAP (CF) 1.20, EAP (mean) 0.29, EAP-IG-inputs (CF) 1.85, EAP-IG-activations (CF) 1.82, EActP (CF) 2.30, NAP (CF)
  0.28. All MIB models are dense.

### 1.2 Arora et al. 2026 (RelP neuron circuits): faithfulness / completeness and the exact baseline (paper + code)

Source: Arora, Wu, Steinhardt, Schwettmann, arXiv 2601.22594 v2 (eqs. 3-4, sections 3.2, 5.3, Appendix D); local clone
`/home/ubuntu/ext/TransluceAI_circuits` (HEAD 2d215d4): `circuits/evals/base.py` (`ablation_fn`, `run_with_ablations`,
`inference_faithfulness_and_completeness_with_nodes`), `circuits/evals/nap.py`, `sweep/fc_evaluation/sva_*.yaml`,
`scripts/fc_evals/pair_combined.sh`.

- **Formulas** (eqs. 3-4): Faithfulness(C) = E[m(C, x) - m(empty, x)] / E[m(M, x) - m(empty, x)]; Completeness(C) =
  E[m(C-bar, x) - m(empty, x)] / E[m(M, x) - m(empty, x)]; "A perfect circuit thus has faithfulness 1 and completeness 0."
  Code: `"faithfulness": (fc - fempty) / (fm - fempty)` with each term a batch mean (ratio of means; base.py:705-708).
- **Metric**: logit of the original verb minus logit of the counterfactual verb at the last position (Eq. 5); in code
  `logit_difference_metric_fn` with the answers swapped "to keep consistent with the original implementation".
- **Mean ablation, exactly**: `ablation_fn(x, "mean") = x.mean(dim=0).expand_as(x)` applied to activations recorded on the
  PATCH (counterfactual) prompts of the evaluated batch (`with model.trace(patch ...)`, base.py:78-85). The mean is over the
  batch dimension only, so it is **per token position** (SVA prompts are left-padded to one length; positions align) and
  per neuron, over the **counterfactual inputs of the test examples themselves** (40 test pairs in the SVA config), not over
  a separate calibration set and not over clean inputs. The paper text says only "mean of their activations over a dataset".
- **What "the rest of the model" is**: the node set is one submodule type (SVA config `submodule_types: ["mlp"]`: the input
  of `down_proj`, i.e. MLP neurons, every layer and position). m(empty) = every MLP neuron at its mean; attention outputs,
  embeddings and the residual stream run naturally on the clean input. So "keep only C" = all OTHER MLP neurons at the
  per-position counterfactual mean while attention keeps carrying the clean prompt's information.
- **Circuit size**: thresholds on |mean attribution|; reported as node counts (k); the code also records `p` = n_nodes /
  total_nodes (fraction of all neuron-positions) but the paper plots counts. Paper: "a circuit of ~10^2 MLP neurons is enough
  to control model behaviour"; "near-perfect faithfulness and completeness with only ~200 neurons" (paired, MLP activations,
  RelP); edges: "over 80% faithfulness while maintaining high completeness with only ~10^5 edges (10% of the candidate edges)".
- **Unpaired variant** (section 5.3, Appendix D; code `nopair`):
  - Attribution: zero baseline (eqs. 12-13). Code (`nap.py:patching_effect_ig`): `patch is None` -> patch state = zeros, so
    the score is grad . (0 - clean) (activation x gradient with the sign flipped); the metric becomes the ABSOLUTE logit of
    the clean answer (`absolute_logit_metric_fn`), not a difference.
  - Evaluation: the paper keeps it "identical to the paired setting" ("we still compute the difference between original and
    counterfactual logits as the metric"); Appendix D: "The overall results hold in the unpaired setting when using zero
    ablation" (Figure 8: "SVA unpaired with zero-ablation"). Code: `sva_nopair.yaml` sets `auc_test_ablation_type: "zero"`
    (keep / remove against ZERO on the clean input), `sva_nopair_mean.yaml` keeps the patch-batch mean; the evaluation still
    reads the counterfactual answer token, because the SVA files are pairs (`# if not self.nopair ... -> eval always uses
    patch_inputs`). So "unpaired" removes the counterfactual from ATTRIBUTION only; the test metric is still paired.
  - Paper on zero ablation: "simpler but may result in out-of-distribution activations" (citing Li and Janson 2024).
- Our implementation differs only in the mean: calibration-split CLEAN mean per (layer, position, expert), applied where the
  expert is routed (`docs/relp_transluce_check.md` section 1); measured effect up to ~0.1 on faithfulness at K = 100-200 and
  <= 0.01 on completeness (section 2c there).

### 1.3 Wang et al. 2023 (IOI): faithfulness, completeness, minimality [read in full, sections 2.1, 3.4, 4]

- F(C) = E_{X ~ p_IOI}[f(C(X); X)], f = logit difference IO - S, where C(X) = the model with every node OUTSIDE C knocked out.
- **Knockout = mean ablation over a reference distribution p_ABC** (same templates, three unrelated names), mean taken "across
  samples of the same template" (so per position within a template). Reasons given: zero ablation "is an arbitrary value, and
  subsequent nodes might rely on the average activation value as an implicit bias term ... we find zero ablation to lead to
  noisy results"; "Mean-ablations remove the information that varies in the reference distribution ... but will preserve
  constant information"; p_ABC rather than p_IOI because "using p_IOI would not remove enough information helpful for the task"
  (e.g. that a name is duplicated). This is a CONTRAST mean: it removes exactly the task variable, unlike a mean over the
  task's own prompts.
- **Faithfulness** = |F(M) - F(C)| small: 0.46, "or only 13% of F(M) = 3.56" (C achieves 87 %). Direction: clean input, keep C,
  ablate the complement.
- **"Faithfulness alone is not enough"**: knocking out all Name Mover heads costs "only 5% drop in logit difference" because
  Backup Name Mover heads take over (section 3.4). Running example: two identical disjoint serial circuits C1, C2 combined by
  OR; "Identifying only one of the circuits is enough to achieve faithfulness".
- **Completeness**: "for every subset K of C, the incompleteness score |F(C \ K) - F(M \ K)| should be small. In other words,
  C and M should not just be similar, but remain similar under knockouts." Searched by random K, K = a head class, and greedy
  K; the greedy search found K "that had high incompleteness score: up to 3.09 (87% of the original logit difference)".
  Note: Marks et al.'s completeness (1.4) is the special case K = C of this family, compared with F(empty) instead of with
  F(C \ C).
- **Minimality**: for every v in C there should exist K in C \ {v} with high |F(C \ (K u {v})) - F(C \ K)| (each node matters
  in SOME context; this handles OR-redundancy explicitly).
- A naive circuit (no backup / negative heads) has a similar faithfulness score but is "more easily proven incomplete".

### 1.4 Marks et al. 2025 (sparse feature circuits) [read: section 3 via the arXiv HTML]

- Faithfulness = (m(C) - m(empty)) / (m(M) - m(empty)), where m(C) is "the average value of m over inputs from D when running
  our model with all nodes outside of C mean-ablated, i.e., set to their average value over data from D"; footnote: "we ablate
  features by setting them to their mean position-specific values" (credited to Wang et al.). Rationale: the metric "captures
  the proportion of the model's performance our circuit explains, relative to mean ablating the full model"; mean ablation
  gives the model's "prior" performance "when it is given information about the task, but not about specific inputs".
- Completeness = "the faithfulness of the circuit's complement M \ C"; "The ideal faithfulness for circuits is 1, while the
  ideal completeness is 0" (Figure 3 caption).
- Circuits by thresholds on |indirect effect|; size reported as node counts: "the majority of performance in Pythia-70M, resp.
  Gemma-2-2B is explained by only 100, resp. 500 nodes"; "around 1500, resp. 50000 neurons are required to explain half the
  performance"; case-study circuits "86 nodes and faithfulness 0.21" (Pythia) and "223 nodes and faithfulness 0.21" (Gemma).
- This is the definition Arora et al. and MIB adopt. Two details matter for us: (i) the baseline m(empty) is "everything in
  the node set at the mean", not a model with no computation; (ii) the mean is over the task distribution D (both agreement
  directions in SVA), so it removes input-specific information but keeps the task frame.

### 1.5 Methodological papers on what a test measures

**Heimersheim & Nanda 2024 (arXiv 2404.15255) [read in full].**
- Denoising (clean -> corrupt) asks "patching which activations were sufficient to restore the behaviour"; noising (corrupt ->
  clean) "patching which activations were necessary to maintain for the behaviour"; "these two directions can be very
  different, and are not just symmetric mirrors of each other"; "These two are usually not complements of each other, nor does
  one imply the other."
- AND gate C = A AND B: denoising A or B alone does nothing, noising either breaks it ("Noising works better in this case").
  OR gate: the reverse ("Denoising works better"). "These AND and OR structures can appear in real-world transformers as
  serial-dependent components (e.g. a later attention head depending on an earlier one) or parallel components (such as
  redundant backup attention heads)."
- **Cross-section**: "Denoising ... shows whether the patched activations were sufficient to restore the model behaviour. This
  implies the components make up a cross-section of the circuit." "If you patch component A in layer N, it has seen clean
  versions of every component in layers 0 to N-1 ... the model can be restored without denoising B." In the toy "Nobel Peace
  Prize" circuit, denoising finds only the last neuron, noising finds all three components; "denoising only required restoring
  two paths (restoring a cross-section of the circuit) while noising required leaving 3 paths clean (the full circuit)".
- Backups as OR gates: "Despite the name mover heads being important, if we ablate them then, due to backup heads
  compensating, the name movers look less important"; backup is lossy (the Hydra paper found ~0.7 X compensation).
- Ablations: zero and mean ablation "can be seen as patching techniques" on a single prompt; mean ablation is "slightly more
  principled than zero ablating since there is no special meaning to activations being zero". Contrastive patching finds
  components that deal with the clean-vs-corrupt difference "but not components that would be indifferent to this change,
  such as the 'answer is a country circuit'"; patching also brings "the model less out-of-distribution than ablation".
- "No minimality: ... We typically make no claims that we have found the smallest such collection of components, we only test
  that this collection is sufficient."

**Miller, Chughtai, Saunders 2024 (arXiv 2407.08734, COLM 2024) [read in full].**
- Five choices define a faithfulness test: granularity, component (node / edge / path), ablation value (zero / mean / resample),
  token positions, direction and set. Their Table 3, "the four methodologies for directional patching for circuit evaluation":

  | model input | direction | set | faithfulness target |
  |---|---|---|---|
  | clean | ablate | circuit | destroy performance |
  | corrupt | restore clean | circuit | restore performance |
  | clean | ablate | complement | maintain performance |
  | corrupt | restore clean | complement | maintain inefficacy |

- On rows 2 vs 3: "Resample Ablating clean activations for the circuit components while passing a corrupt input allows the
  signal from the clean input to flow through edges not included in the circuit. Whereas ablating with corrupt activations on
  the complement of the circuit with a clean input ensures that the signal from the input only flows through the circuit."
  (This is the formal reason our rescue test rewards an early cut point: downstream units that are NOT in C carry the pasted
  signal.)
- IOI case study (Wang et al.'s mean is per position over p_ABC, "around seven examples per template"): edge-level ablation
  gives "substantially higher" faithfulness than node-level; resample ablation from ABC gives "systematically lower
  faithfulness as compared with mean ablations"; ablating every token position "consistently results in lower faithfulness";
  the edge-level circuit at specific positions has "a median score well over 100%".
- Conclusion: "the optimality of a circuit cannot be defined with respect to a set of prompts without a precise evaluation
  methodology"; "Do you want your IOI circuit to include the mechanism that decides it needs to output a name? Then use zero
  ablations. Or do you want to find the circuit that, given the context of outputting a name, completes the IOI task? Then use
  mean ablations. The task cannot be separated from the ablation methodology."

**Li & Janson 2024 (arXiv 2409.09951, NeurIPS 2024) "Optimal ablation for interpretability" [read in full, sections 1-3, App. E].**
- An ablation degrades performance by **deletion** (losing x-specific information) and **spoofing** (the replacement "inserting
  information about the input" that makes the model treat x like another input x', or "in a way that it never treated any
  training input" -> incoherent later activations). Zero, mean and (marginal) resample ablation are "total ablation methods";
  Gaussian noise and counterfactual ablation (CF, replacing A(x) with A(pi(x)) for a neutral pi(x)) are "partial ablation"
  methods; Wang et al.'s variant is "counterfactual mean ablation".
- Optimal ablation (OA): replace with the constant a* that minimises the loss gap; minimises spoofing.
- IOI, single attention heads / MLP blocks (Table 1): rank correlation with CF: zero 0.590, mean 0.825, resample 0.828, CF-mean
  0.833, optimal 0.907; for the median component the OA gap is 11.1 % of the zero gap, 33.0 % of the mean gap, 17.7 % of the
  resample gap. OA circuit discovery "produces smaller and lower-loss circuits than previous ablation methods" (e.g. "a circuit
  with 385 edges that achieves Delta_CF = 0.220 ... 52% fewer edges than" the manual circuit).
- Relevance: a mean-ablation completeness test measures deletion PLUS whatever spoofing the mean causes; a swap measures the
  pair-specific (partial) deletion plus spoofing by B's value.

**Causal scrubbing: Chan, Garriga-Alonso, Goldowsky-Dill, Greenblatt, Nitishinskaya, Radhakrishnan, Shlegeris, Thomas 2022
(Redwood Research, Alignment Forum / LessWrong, 3 Dec 2022) [read in full, main post].**
- A hypothesis maps the model's computational graph to an interpretation; it is tested by resampling activations "from other
  inputs" that the hypothesis says are equivalent ("unlike the standard zero and mean ablations, we ablate modules by
  resampling activations from other inputs"); the score is the fraction of loss recovered (paren-balance example: 100 % = the
  normal model's loss, 0 % = "the loss when randomly permuting the labels"; claims recovered 72-93 %).
- Against zero / mean ablation: the claim to evaluate "is that the information in the output of this component doesn't matter
  for our current model, not the claim that deleting the component would have no effect on behavior"; "Zero and mean ablations
  take your model off distribution in an unprincipled manner", "can have unpredictable effects on measured performance", and
  "remove variation and thus present an inaccurate view of what's happening".
- Limitations stated by the authors: it "does not guarantee that it will reject a hypothesis that is importantly false or
  incomplete" (ignoring inhibitory circuits such as negative name movers can overestimate a heuristic; resampling correlated
  terms independently can make a hypothesis look "more accurate"). It is a sufficiency-type test of a whole hypothesis.

**Zhang & Nanda 2024 (arXiv 2309.16042, ICLR 2024) [read in full; basis of our Direction 6].** Recommend symmetric token
replacement (in-distribution counterfactual prompts) over Gaussian noise ("we recommend STR whenever possible"), logit
difference over probability ("probability ... may fail to detect negative model components"), and single-layer patching before
sliding windows (windows capture joint effects "which no individual layer can single-handedly achieve"); the normalised
patching effect lies "typically ... in [0, 1]". Not a circuit-evaluation paper, but it fixes the metric and corruption we use
for rescue / disruption.

**Chen, Zhu, Yang, Wang 2025 (arXiv 2505.10039, NeurIPS 2025) "Rethinking circuit completeness: AND, OR, and ADDER gates"
[read in full, sections 1-3].**
- Evaluation = faithfulness D(G || C) (KL and task accuracy; the circuit run with the complement ablated), completeness =
  "assessing the performance after the circuit's removal ... D(G \ C || G)" (the K = C special case, because "insufficient
  sampling of K may lead to unreliable approximations"), and sparsity: "many works ... recommend measuring sparsity using the
  ratio |C|/|G|, which represents the proportion of edges in the circuit relative to those in the computational graph".
- Gates: AND (all senders needed), OR (any sender suffices), ADDER (B = A1 + A2 + ...; each sender adds). Noising-based
  discovery (Ns) recovers AND and ADDER gates but not complete OR gates; denoising-based (Dn) recovers OR and ADDER but not
  complete AND gates. AND edges = in C_Ns not C_Dn; OR = in C_Dn not C_Ns; ADDER = in both.
- **Corollary 1**: "The minimal edge subset that satisfies optimal faithfulness consists of all edges from the AND gates, all
  edges from the ADDER gates, and any one edge from each OR gate. The minimal edge subset that satisfies optimal completeness
  consists of all edges from the OR gates, all edges from the ADDER gates, and any one edge from each AND gate." So the two
  tests have DIFFERENT minimal sets whenever the circuit has AND or OR gates; a set optimal for both needs all AND, OR and ADDER
  edges. Their framework unites Ns and Dn circuits to restore both properties.

**Shi, Beltran-Velez, Nazaret, Zheng, Garriga-Alonso, Jesson, Makar, Blei 2024 (arXiv 2410.13032, NeurIPS 2024) "Hypothesis
testing the circuit hypothesis in LLMs" [read in full, sections 2-4].**
- Three idealised criteria: mechanism preservation, mechanism localisation ("Removing the circuit should eliminate the model's
  ability to perform the associated task"), minimality ("A circuit should not contain any redundant edges"). Tests:
  Equivalence (circuit and model indistinguishable), Independence (after knocking out C, the output is independent of the
  complement's output, HSIC permutation test), Minimality (each edge matters versus knocking out edges of randomly inflated
  circuits).
- Two flexible tests against RANDOM circuits: **Sufficiency** "The probability that C* is more faithful to M than C_r is at
  least q*"; **Partial necessity** "The probability that knocking out C* damages the faithfulness to M more than knocking out
  a random reference circuit is at least q*"; binomial tests. The reference distribution (random circuits of a chosen size,
  built by random walks) sets the stringency.
- Results: synthetic circuits pass; among discovered circuits, induction passes two of the three idealised tests, Docstring
  passes minimality; "The IOI and G-T circuits are significantly more faithful than random circuits at 90% of the original
  model's size, while the DS and Induction circuits outperform random circuits at 30% size"; for two circuits, "removing 20% of
  the edges had little impact".
- Relevance: a random-set reference is the natural calibration for our keep / remove numbers (we already report matched
  random sets); their "size relative to the original model" axis is a fraction.

**Gao et al. 2025 (arXiv 2511.13653, OpenAI) "Weight-sparse transformers have interpretable circuits", Appendix E [read: sections
2-3, Appendix E].**
- Circuits = smallest node set that reaches a target task loss (0.15); "Deleted nodes are mean-ablated -- that is, their
  activation is frozen at the mean activation over the pretraining distribution"; size reported at fixed loss ("roughly
  16-fold smaller circuits" than in dense models of comparable pretraining loss).
- Appendix E: mean ablation is "a strictly weaker version" of causal scrubbing's condition 2 (irrelevant nodes "substitutable
  with any value of the node drawn from the distribution of values observed during pretraining"); they also "verify that
  ablating parts of the network that we claim to be relevant does indeed destroy performance". Key sentence: "mean ablations
  leads to much more complete circuits than activation patching (Heimersheim & Nanda, 2024). If there are parts of the circuit
  that are critical for performing the task, but for which activations differ across prompt pairs rather than within each
  pair, then activation patching will fail to notice it ... activation patching was substantially easier to get good scores
  on, but led to circuits which were qualitatively unsatisfying."

**Hanna, Pezzelle, Belinkov 2024 (arXiv 2403.17806, COLM 2024) "Have faith in faithfulness" [read: sections 1-5].**
- "A circuit is faithful if all model edges outside the circuit can be ablated without changing the model's behavior on the
  task"; ablation = counterfactual (corrupted) activations; normalised faithfulness (m - b') / (b - b') with b, b' the model on
  clean and corrupted inputs. Target: circuits "small (containing 1-2% of edges) and faithful (recovering >=85% of model
  performance)" (a size FRACTION threshold). Footnote: selecting by signed score "would yield a better-performing circuit, but
  it would also discard components that are significant due to their negative effect".
- Conclusion: "when comparing circuits, measuring overlap is no substitute for measuring faithfulness."

**Mueller 2024 (arXiv 2407.04690) "Missed causes and ambiguous effects" [read: sections 1-5].**
- Counterfactual interventions systematically miss overdetermined causes ("multiple simultaneous and similar causes of the same
  effect will be systematically missed") and counterfactual dependence is not transitive. Recommendation: "using both positive
  and negative counterfactuals ... do not just ablate a component when it is active, but also inject high activations into a
  component when it is not active", i.e. include a node if removing it hurts OR injecting it produces the behaviour (the union
  of a necessity and a sufficiency criterion).

### 1.6 Newer work (2025-2026)

Found by forward-citation search (Semantic Scholar citations of 11 seed papers, 910 citing papers screened by title, ~40 arXiv
keyword searches; a discovery sub-agent opened every abstract through the arXiv API on 2026-11-24) plus this review's own reads.

- **Vaidyanathan, Urbaniak, Bunnapradist, Naim, Waxman 2026 (arXiv 2610.04017) "Slaying the Hydra" [read: sections 1-4].**
  - Names the two patching directions as mediation estimands: NIE_M(a, a') = Y(a, M(a)) - Y(a, M(a')) "measures necessity"
    and PIE_M(a, a') = Y(a', M(a)) - Y(a', M(a')) "sufficiency"; "Interpretability calls them the noising and denoising
    directions". Our disruption = a set NIE, our rescue = a set PIE.
  - **Bottleneck score** (a published sufficiency-necessity combination, used as a discovery objective): soft minimum
    -tau log(exp(-NIE/tau) + exp(-PIE/tau)); "As tau -> 0 it approaches min(NIE, PIE)".
  - New evaluation metrics: Faithfulness(l) = (E[Y_{C \ C_l}] - E[Y_C]) / (E[Y_empty] - E[Y_C]) and **Kill**(l) =
    (E[Y_empty] - E[Y_{C_l}]) / (E[Y_empty] - E[Y_C]) (necessity of the top-l set, normalised by patching the whole pool);
    **Net** = min{1, Kill} minus the mean collateral Kill on the model's other tasks (task specificity).
  - **Circuit recognition score (CRS)**: CRS(h) = sum_j w_j min{1, h(l_j)} / sum_j w_j, with w_j the local spacings of log l_j;
    reason: CPR / CMD "integrate over circuit size on a linear scale, so performance at circuit sizes of 1-2% of the candidate
    pool receives the same weight as performance at sizes of 50-51%". Example (Qwen3-1.7B-Base, SVA): CPR and 1 - CMD rank a
    late, overshooting curve higher (1.01 and 0.95 vs 0.94 and 0.94), CRS ranks the early one higher (0.76 vs 0.59). Capping
    at 1 gives "no additional credit or penalty for exceeding their reference outcomes". Models: GPT-2 small, Qwen3-1.7B,
    Llama-3.1-8B; five tasks incl. SVA.
- **Geng, Zhang, Ye, Zhang, Zhang, Si 2026 (arXiv 2610.02098) "Are we recovering mechanisms?" [abstract].** "Context
  distortion": evaluation that replaces signals outside a circuit changes the environment of the kept components;
  "intervention-based faithfulness can prefer an equally sized circuit that reproduces the model's behavior less well"; KL
  faithfulness under resampling "prefers the behaviorally worse candidate in 13.2%-24.4% of candidate pairs" (EAP, EAP-IG,
  ACDC, Edge-SP). Directly about our keep test: a mean-baseline keep score rewards compatibility with the mean context.
- **Vaidyanathan, Arbour, Mueller et al. 2026 (arXiv 2606.27510) "The curse of multiple mediators" [abstract + introduction].**
  An interaction term INT in every multi-component patching estimand; components whose importance is conditional "are either
  invisible or artificially inflated"; "INT variance explains the previously documented instability of faithfulness scores";
  "INT scales with the distance between clean and patched component activations, is negligible when the model is locally
  affine". Predicts larger single-vs-set discrepancies when the patched values are far apart (our layer-0 site; MoE routing).
- **Gong, Lu, Wang et al. 2026 (arXiv 2607.01940) "Conditional co-ablation" [abstract].** Self-repair "creates a blind spot:
  ablating a primary component can activate a dormant backup, so a circuit that explains behavior in the intact model can
  become incomplete under the intervention used to test it"; "a perfectly dormant backup can be indistinguishable from an
  irrelevant component to per-unit intact-state scores"; on GPT-2 IOI their backups "reduce incompleteness from 0.75 to 0.21".
- **Zhang, Geng, Zhang et al. 2026 (arXiv 2609.35686) "Do circuits explain model errors?" [abstract].** Circuits validated by
  ablation agree with GPT-2 on "97.3-99.5% of prompts it answers correctly but only 11.4-41.7% of errors" (IOI, mean
  ablation); proposes exact error reproduction "as a necessary, but not sufficient, test".
- **Li & Subramani 2026 (arXiv 2605.08348) "How much do circuits tell us?" [abstract].** Necessity / sufficiency "say little
  about whether a circuit consistently captures how a model performs a task, or if it is specific to that task";
  component-level circuits are consistent but not specific ("ablating its own circuit drops accuracy by about as much as
  ablating another task's circuit"); neuron-level circuits are more specific, less consistent. (Matches our Phase 9 finding
  that MoE top neurons are task-specific.)
- **Bayat Makou, Niu, Dutta, Gurevych 2026 (arXiv 2606.06267, TMLR 2026) "Many circuits, one mechanism" [abstract + section
  grep].** "Source-level" (node-level) evaluation, which keeps all outgoing edges of circuit nodes, "inflates apparent circuit
  accuracy by up to 85 percentage points relative to" edge-level evaluation; discovery samples "from an equivalence class of
  valid subgraphs". Our tests are node-level (unit-level), so the inflation warning applies.
- Also relevant (abstracts, via the discovery search): Chen et al. 2026 (arXiv 2605.12671, ICML 2026) several structurally
  distinct circuits "simultaneously faithful, sparse, and complete"; Sheng & Fu 2026 (arXiv 2607.18921) "preserving behavior
  does not single out one circuit"; Mahale 2026 (arXiv 2608.13754, pre-registered) standardising the evaluation metric still
  leaves a 59.4 % flip rate of circuit claims, holding circuit size fixed 27.1 %; Wu, Tonin, Cevher 2026 (arXiv 2606.16920)
  extreme per-sample unfaithfulness "often stem[s] from how unfaithfulness is defined" (small denominators); Elimadi 2026
  (arXiv 2609.35890) size comparisons reverse with the faithfulness level used; Ahmad, Seth, Sankarapu 2026 (arXiv 2610.02173)
  zero / mean / counterfactual ablations as "uncalibrated points" on one dose axis; Yavuz 2026 (arXiv 2611.13885) zero-ablating
  12 neurons lowers a margin by 27 % while replacing them with other questions' values "barely changes it"; Guo, Du, Chen 2026
  (arXiv 2606.20678) "replacement and deletion are not interchangeable controls"; Dhawan 2026 (arXiv 2610.13018) an attribution
  baseline that does not match the evaluation baseline loses rank agreement (Spearman 0.872 vs 0.126); uit de Bos & Garriga-
  Alonso 2024 (arXiv 2407.15166) worst-case (adversarial) faithfulness; Long 2025 (arXiv 2512.24842) "triangulation", an
  acceptance rule requiring necessity AND sufficiency AND invariance; Canby et al. 2024 (arXiv 2408.15510, IJCNLP-AACL 2025)
  "reliability" = harmonic mean of completeness and selectivity for causal probing; Arad, Belinkov, Chen et al. 2025 (arXiv
  2511.18409) BlackboxNLP 2025 shared task on MIB.

### 1.7 Taxonomy

"Reference" = what replaces the units that are switched off; "rest" = what the untouched part of the model runs on.

| test | capability | input run | units changed | value given | the rest of the model | reference (0 point) | pair-specific or task-general |
|---|---|---|---|---|---|---|---|
| IOI faithfulness (Wang) | sufficiency | clean | complement of C | per-template mean over p_ABC | C natural | F(empty) implicit | task-general (contrast mean) |
| IOI completeness (Wang) | sufficiency under knockouts (family of K) | clean | complement of C and K, resp. complement of K | same | natural | compares C \ K with M \ K | task-general |
| IOI minimality (Wang) | each unit needed in some context | clean | K and v | same | natural | C \ K | task-general |
| Marks / Arora faithfulness | sufficiency | clean | all node-set units outside C | per-position mean (Marks: over D; Arora code: over the test pairs' counterfactual prompts) | attention, embeddings natural (Arora: only MLP neurons are nodes) | all nodes at mean | task-general |
| Marks / Arora completeness | necessity | clean | C | same mean | natural | all nodes at mean | task-general |
| MIB faithfulness, CPR / CMD | sufficiency | clean | all edges outside C | counterfactual (B) activations | C natural | all edges from B | pair-specific |
| denoising / rescue / PIE | sufficiency (finds cross-sections) | corrupt B | C | A's values | runs on B, receives the pasted signal | B | pair-specific |
| noising / disruption / NIE / Kill | necessity (finds all AND members) | clean A | C | B's values | runs on A | A (share lost) | pair-specific |
| zero ablation (Arora unpaired eval) | necessity / sufficiency | clean | C or complement | 0 | natural | all nodes at 0 | task-general plus "is there a signal at all" (Miller) |
| resample ablation / causal scrubbing | sufficiency of a hypothesis | clean | units the hypothesis calls irrelevant / equivalent | values from equivalent inputs | natural | random-label loss | hypothesis-specific |
| optimal ablation (Li & Janson) | necessity (deletion only) | clean | C | loss-minimising constant | natural | - | task-general |
| Shi et al. sufficiency / partial necessity | sufficiency / necessity relative to chance | clean | complement / C | the circuit's ablation | natural | random circuits of a set size | either |
| CRS / Net (Vaidyanathan) | summary over sizes; specificity | - | - | - | - | capped at 1, log-size weights | task-general |
| attribution-graph scores (Ameisen) | how much of a single prompt's graph runs through features, not errors | one prompt | none (graph statistic) | - | - | error nodes | prompt-specific |

## 2. Our four tests in that taxonomy, and predicted disagreements

### 2.1 Mapping

| our test | Miller et al. Table 3 row | H&N direction / mediation estimand | capability | reference state of the switched-off units | the rest of the model | closest published test |
|---|---|---|---|---|---|---|
| rescue | corrupt input, restore clean, circuit -> restore performance | denoising / set PIE | sufficiency of C as a CROSS-SECTION, given everything else (on B) | B (natural, conflicting) | runs on B and recomputes from the pasted signal | denoising curves (causal tracing); MIB has no direct analogue |
| disruption | clean input, ablate circuit (with corrupt values) -> destroy performance | noising / set NIE (= Kill of Vaidyanathan et al.) | necessity of C against a conflicting value | B | runs on A | noising; Kill |
| faithfulness (keep, mean) | clean input, ablate complement -> maintain performance | mean-ablation keep | sufficiency of C ALONE as the only carrier of input-specific information in the node set | calibration mean (task frame, no input information) | MoE / MLP units outside C at the mean; attention, embeddings, norms natural | Marks / Arora faithfulness |
| completeness (remove, mean) | clean input, ablate circuit -> destroy performance | mean-ablation removal (deletion with little spoofing) | necessity of C against a NEUTRAL value; low only if nothing else can supply C's information | calibration mean | everything outside C natural | Marks / Arora completeness |

Notes:
- **Rescue and disruption are one experiment when the pair set is symmetric.** Disruption on the ordered pair (A, B) runs A with
  C's values from B and reports (LD_A - LD_patched) / (LD_A - LD_B); rescue on (B, A) runs A as the corrupted input with C's
  values from B (the clean input of that direction) and reports the same quantity with the sign of LD flipped. So when the
  data contain both directions of every pair (Phase 7: "SVA contains both directions of each pair") and both curves use the
  same ratio-of-means normalisation, mean rescue and mean disruption coincide; the AND / OR asymmetry of Heimersheim & Nanda
  shows up only per direction. This is our derivation from the definitions, not a published statement; A1 should confirm it
  on the stored curves. The informative contrasts are therefore swap vs mean (pair-specific vs task-general reference) and
  keep vs remove (sufficiency vs necessity): a 2 x 2 with three distinct cells in our data (rescue, faithfulness,
  completeness).
- **MIB's faithfulness is not our rescue.** MIB keeps C on the clean input and gives every other edge its counterfactual value
  (Miller row 3 with counterfactual values); our rescue runs the counterfactual input and pastes C (row 2). Miller et al.: in
  row 2 "the signal from the clean input [can] flow through edges not included in the circuit", in row 3 it "only flows through
  the circuit". The swap analogue of MIB faithfulness would be "run A, set every unit outside C to its B value" = 1 minus the
  disruption of the complement; we do not compute it (gap, section 9).
- **What "the rest of the model" is in our MoE tests.** The unit pool is (layer, position, expert) triples (or neurons inside
  routed experts). Experts that are not routed at a position contribute exactly 0 in every test, so they cannot be in or out of
  a circuit in any meaningful sense (relevant to the size axis, section 4). Attention, embeddings and norms are never ablated
  (same as Arora et al., whose nodes are MLP neurons only). Whether the router recomputes its top-k choice after the
  mean-ablation of most experts (the keep test) is an implementation question with no literature answer; the TopK analogue
  (Li 2026, arXiv 2611.00606: "zeroing one feature changes the active set of the next layer's SAE in 74% to 89% of cases") and
  Xu et al. 2026 (arXiv 2611.26075) say route switches are the rule, not the exception, once activations move far.

### 2.2 When the tests should disagree (predictions from the literature)

1. **AND structure (serial dependence: an early unit AND a late writer).** Keep needs every AND member (Chen et al. Corollary 1:
   optimal faithfulness needs "all edges from the AND gates"), so a set holding only one member of a chain keeps ~nothing. Remove
   needs only one member per AND gate. Rescue needs only a cross-section: "If you patch component A in layer N, it has seen clean
   versions of every component in layers 0 to N-1 ... the model can be restored without denoising B" (Heimersheim & Nanda).
   Prediction: a unit that is a full cross-section of the information path scores high on rescue, low on keep alone, and
   moderately on remove.
2. **OR structure / redundancy (parallel paths, backups).** Remove misses OR members: knocking out one leaves the other ("Noising
   either A or B has no effect"; IOI: removing all name movers costs 5 %); keep needs only one per OR gate. Self-repair makes
   removal effects smaller than direct effects (Hydra effect; Rushing & Nanda: "the original direct effect of the head is not
   fully restored"; H&N: backups compensate ~0.7 X); dormant backups are invisible to intact-state scores (Gong et al. 2026).
   Prediction: completeness stays high (much of the margin left) for sets that remove one of several redundant carriers, even
   when those carriers are individually dominant.
3. **ADDER structure (many small additive contributions).** Every member is needed for the full effect under both keep and
   remove (Chen et al.); single-unit scores are small; set sizes needed are large. Prediction: when an effect is spread over many
   units (distributed early sites, many weak late writers) all tests need large K, and keep needs the largest K because every
   missing adder lowers it.
4. **Conflict vs absence (spoofing).** A swap inserts the OTHER sentence's value: deletion plus spoofing of type (a), "causes the
   model to treat x like a different input x'" (Li & Janson). A mean removes the input-specific information without asserting
   the opposite (approximately deletion only; the mean is the task "prior", Marks et al.). Prediction: a unit can be decisive when
   it conflicts with the rest (rescue / disruption high) yet unnecessary when it merely goes silent (completeness high), if other
   paths still carry the same information.
5. **Off-distribution means and context distortion.** Mean / zero ablation "take your model off distribution in an unprincipled
   manner" (causal scrubbing); faithfulness can misrank circuits because the kept units operate in a changed context (Geng et
   al. 2026: 13.2-24.4 % of candidate pairs); Miller et al.: mean vs resample, node vs edge and which positions are ablated each
   move faithfulness. Prediction: keep is the test most sensitive to the baseline and to how many units are replaced.
6. **Number of components outside the circuit.** In keep, everything outside C is replaced; in remove and in the swaps, only C is
   touched. Miller et al. find that ablating more positions "consistently results in lower faithfulness". Prediction: at a fixed
   K, keep falls as the pool grows (more layers, more experts, more positions), while rescue and remove are much less affected.
   Distance-dependent interactions grow with the size of the replaced set (Vaidyanathan et al. 2026: INT "scales with the
   distance between clean and patched component activations").
7. **Pair-specific vs task-general information.** Patching only sees what differs within a pair: "Patching will find components
   that deal with Angela Merkel vs Joe Biden, but not components that would be indifferent to this change" (H&N); "mean ablations
   leads to much more complete circuits than activation patching ... activation patching will completely ignore the part of the
   circuit that copies the name of the variable" when it is constant within a pair (Gao et al., Appendix E). Prediction: swap
   tests can be satisfied by a smaller set than mean tests, because the mean tests also require the task-general machinery that
   is identical in A and B (e.g. "the next token is a verb").
8. **Node-level vs edge-level evaluation.** Node-level ("source-level") evaluation keeps all outgoing edges of kept nodes and
   "inflates apparent circuit accuracy by up to 85 percentage points" relative to edge level (Bayat Makou et al. 2026); MIB:
   node circuits "cannot be as sparse as edge circuits". All our tests are unit-level, so absolute keep values are not comparable
   with edge-level numbers in MIB.

### 2.3 Our observations explained in these terms

**(i) The dense layer-0 unit (Qwen3-4B; whole MLP output at the changed token): rescue 0.97-0.99, completeness 0.62-0.95 left,
keep alone 0.01-0.04** (`docs/relp_transluce_check.md` 2d item 3).
- Rescue: the unit is a cross-section. Pasting it into B makes every later unit, which is outside C and runs freely, recompute
  A's number (Miller row 2; H&N "cross-section"). It is dominant under conflict: its A value overrides B's embedding, which still
  sits in the residual stream (spoofing in reverse: the pasted value makes the model treat B like A).
- Completeness: the same information still reaches later layers through the embedding and attention (an OR / redundancy
  structure, prediction 2), and the mean only silences the unit instead of asserting the opposite number (prediction 4). Removing
  one OR input is the textbook case where noising-type tests see little. Per-row medians 0.80-0.96 left (the same document) fit
  "dominant but redundant".
- Keep alone: with every other MLP at the mean, the late writers that turn the number into the verb logit are gone, so the early
  unit has no AND partner (prediction 1); attention alone does not carry the decision. The amendment in 2d item 5 (early units
  help in combination: IG over the activations' top 200 = ~40 early + ~160 late beats RelP's late-only set) is exactly the AND
  reading: the early unit counts under keep only together with its late partners.
- So the three numbers are not contradictory; they are the three faces of one unit in an AND-with-late-writers, OR-with-embedding
  structure. No single published paper reports this exact profile; the prediction follows from Heimersheim & Nanda, Chen et al.
  and Li & Janson together.

**(ii) IG over the inputs wins the swap test, RelP with interpolation wins the keep test, the remove test orders methods
differently** (`results/tables/relp_moe_p9_cmp.md`).
- The swap test rewards the cheapest cross-section. IG's interpolation recovers the early site (summed early-site scores 0.75-1.53 of the
  exact layer 0-2 whole-layer effect for the two input-IG forms in the MoE models and Qwen3-4B, 2.3-4.1 in Mistral-7B, vs 0.03-0.15
  for one-point RelP, same table), so IG's top-K contains the cut
  point and reaches high rescue at small K.
- The keep test rewards a complete chain to the output (AND members) and penalises cross-sections without their partners; the
  late writers dominate, which RelP ranks well, and interpolation adds the early units that matter in combination (2d item 5).
- The remove test rewards sets whose members have no backups. Units with OR-partners (layer-0 site with the embedding path) are
  "wasted" at small K; IG over the activations is worse on completeness at K = 5-10 for this reason (2d item 5: "its top units
  include redundant layer-0 neurons"). Which method wins then depends on how redundant each model's top units are (the table:
  exact / RelP best in Qwen3-30B and OLMoE at K = 20, RelP in Mixtral-8x22B, IG in Mixtral-8x7B and Mistral-7B, the 8-step
  gradient path and IG in Qwen3-4B).
- Literature support for "different tests, different winners": MIB finds EAP-IG-inputs best on its pair-specific keep test but
  "EAP-IG-activations and UGS are competitive ... w.r.t. CMD"; Chen et al. show that noising- and denoising-built circuits
  differ systematically; Vaidyanathan et al. show that the summary (CPR vs CRS) alone can reverse a verdict. For input
  attributions, MIF and LIF orderings "lead to disagreeing rankings" and the disagreement is complementary (Blücher et al.).

**(iii) Mixtral-8x22B keep at K = 20 is only 0.006-0.031** (rescue at K = 20 is 0.64-0.99 for the attribution rankings in the same table).
- Prediction 6: 8x22B has 56 layers (8x7B: 32; config.json), so the same K is a smaller fraction of the pool and more of the model
  is held at the mean. Keep at K = 50 is already 0.05-0.41 for the attribution rankings (same table): the curve is not flat, it is late.
- Prediction 3: Phase 9 found the 8x22B early site distributed (layer 0 carries 4.7-9.1 logits, best single expert <= 1.35, an
  E7 plus a number-dependent second slot): an ADDER-like site needs many members under keep.
- Prediction 5: holding most of a deep model at a mean drifts the residual stream far from anything seen in training (context
  distortion; INT grows with distance), and the router may then switch experts; this is the least-tested cause and should be
  checked by logging route switches in the keep runs (section 9).
- The swap test does not suffer from any of these because the rest of the model runs on a real sentence.

### 2.4 Answer to the team: "they measure different capabilities"

Yes, and the literature names them. Rescue measures pair-specific sufficiency of a cross-section with the rest of the model
running on the other sentence (denoising / PIE); disruption is pair-specific necessity (noising / NIE) and equals rescue on a
symmetric pair set; faithfulness (keep, mean) measures whether C alone, among the node set, carries all input-specific
information to the output (task-general sufficiency; needs complete AND chains); completeness (remove, mean) measures whether
C's information can be supplied by anything else (task-general necessity; blind to OR-redundancy and backups). Heimersheim &
Nanda: the directions "are usually not complements of each other, nor does one imply the other"; Miller et al.: "The task cannot
be separated from the ablation methodology"; Chen et al.: the minimal sets for faithfulness and completeness differ by gate type.

## 3. Combined scores

### 3.1 What has been published

No circuit paper found defines an F-score or harmonic mean of faithfulness and completeness (forward-citation search of 11
seed papers, 910 citing papers screened). The closest proposals:

| proposal | what it combines | form | source |
|---|---|---|---|
| CPR / CMD | one keep curve (counterfactual) over circuit sizes | area under f / area between f and 1, trapezoids over LINEAR proportion 0.001-1; CPR on signed-ranked circuits, CMD on |score|-ranked circuits | MIB (paper + code, 1.1) |
| CRS | any curve over sizes | log-size-weighted mean of min{1, h}; rewards early success | Vaidyanathan et al. 2026 |
| bottleneck score | necessity (NIE) and sufficiency (PIE) of a set | soft minimum -tau log(e^{-NIE/tau} + e^{-PIE/tau}) -> min(NIE, PIE) | Vaidyanathan et al. 2026 (discovery objective) |
| Net | necessity on the target task minus collateral necessity on other tasks | min{1, Kill} - mean_j max{0, Kill_j} | Vaidyanathan et al. 2026 |
| reliability | completeness and selectivity of a causal-probing intervention | harmonic mean ("an inherent tradeoff between the two") | Canby et al. 2024 |
| symmetric relevance gain (SRG) | remove-most-important-first (MIF) and remove-least-important-first (LIF) curves = remove and keep | SRG = LIF - MIF = area between the two curves; 0 for a random ranking, optimum 1; rankings consistent across 40 occlusion strategies | Blücher et al. 2024 |
| comprehensiveness / sufficiency AOPC | remove and keep tests for rationales | each averaged over bins of the top 1, 5, 10, 20, 50 % of tokens; reported side by side, not combined | DeYoung et al. 2020 (ERASER) |
| normalised AOPC | one AOPC curve | rescaled by the model-specific lower and upper limits | Edin et al. 2024 (arXiv 2408.08137) [abstract] |
| insertion / deletion AUC theory | keep and remove orderings | AUC formulas "in terms of certain main effects and interactions"; both measures share the optimum for an additive model (as cited by Blücher et al.) | Hama, Mase, Owen 2022/2023 [abstract] |
| balanced utility causal selection | removal effect and restoration effect of head sets | one selection objective | Li, Khargonekar, Shen 2026 (arXiv 2610.36524) [abstract] |
| triangulation | necessity, sufficiency, invariance | conjunctive acceptance rule (all three must hold) | Long 2025 (arXiv 2512.24842) [abstract] |
| minimal sufficient-and-necessary set | faithfulness and completeness | the union of all AND, OR and ADDER edges (Chen et al. Corollary 1); finding minimal sufficient circuits is intractable in general (Adolfi et al. 2024) | Chen et al. 2025; Adolfi et al. 2024 [abstract] |
| Pareto front | localisation vs faithfulness; capability vs interpretability | curves over size; "Pareto optimality with respect to two criteria" | MIB; Gao et al. 2025 |

### 3.2 For and against one combined score

For:
- Reviewers and leaderboards want one number; MIB, CRS and SRG show that areas over sizes are accepted practice.
- The tests fail in complementary ways (OR-blindness of remove, AND-hunger of keep, cross-section bias of rescue; section 2.2),
  so a method that is good on all of them is better in a well-defined sense: Chen et al. show that only a set holding all AND,
  OR and ADDER members is optimal for both faithfulness and completeness, and Mueller recommends admitting a node when either
  removal hurts or injection produces the behaviour.
- SRG's combination of the two orderings removed the dependence of method rankings on the occlusion baseline for input
  attributions (Blücher et al.: consistent across 40 strategies). Our keep / remove tests share their baseline problem (Miller
  et al.), so the same cancellation is plausible but untested for circuits.

Against:
- The tests answer different questions (section 2.4); averaging hides which capability a method has. A harmonic mean or minimum
  is dominated by the hardest test (in Mixtral-8x22B, keep at K <= 20 is <= 0.03 for every method, so a min-type score would not
  separate methods there).
- Scales differ: faithfulness is "fuzzy and unbound" (MIB) and overshoots (ours: 1.33-1.35 at K = 500 in Qwen3-4B, transluce
  check 2c), completeness can be negative (ours: -0.010 to -0.015 in Qwen3-4B at K = 50); per-sample normalised scores explode
  for small denominators (Wu, Tonin, Cevher 2026). Capping (CRS) and ratio-of-means normalisation are needed before combining.
- Summaries can reverse verdicts by themselves (CPR vs CRS example in Vaidyanathan et al.); metric choice is the largest single
  driver of flipped circuit claims (Mahale 2026: 59.4 % flip rate after standardising everything else). A combined score adds
  one more such choice.
- Counterfactual-swap scores and mean-baseline scores are not on a common reference (pair vs task frame); adding them mixes
  reference states.

### 3.3 Recommendation for our paper

Report the profile first, then at most two combined numbers.

Common building blocks (per model, task, method; held-out pairs; ratio of means as now):
- Budgets on a log grid, K_j in {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000} (or the subset measured).
- Capped curves: R(K) = clip(rescue(K), 0, 1); F(K) = clip(faithfulness(K), 0, 1); N(K) = clip(1 - completeness(K), 0, 1).
- Log-area (CRS form, Vaidyanathan et al.): A_h = sum_j w_j h(K_j) / sum_j w_j, with w_j the local spacing of log K_j (central
  differences inside, one-sided at the ends). A_h is in [0, 1].
- Chance correction (Shi et al.'s random reference): A_h^rand from the matched random sets we already evaluate; report
  A_h - A_h^rand or the ratio (A_h - A_h^rand) / (1 - A_h^rand).

**Candidate 1 (headline for the mean-baseline pair; the RelP paper's tests): log-area between the keep and remove curves**

    G = sum_j w_j [ F(K_j) - clip(completeness(K_j), 0, 1) ] / sum_j w_j = A_F + A_N - 1

- Interpretation: +1 = perfect at every budget (keeps everything alone, leaves nothing when removed); 0 = keep and remove curves
  coincide; < 0 = the set is neither sufficient nor necessary. This is SRG (LIF - MIF, "the area between the PF curves")
  transferred to circuits, with CRS log weights so small circuits count.
- Caveat: SRG is 0 for random rankings only on the full linear range; on a log grid report G - G^rand.
- Why it fits our data: it rewards methods that find sets that are both kept-sufficient (late writers plus their early partners)
  and removal-necessary (non-redundant units), and it does not mix in the swap reference.

**Candidate 2 (overall "sufficient and necessary" score across reference states): harmonic mean of the three distinct cells**

    H = 3 / (1/A_R + 1/A_F + 1/A_N)

- Interpretation: high only if a method's sets restore the pair difference (pair-specific sufficiency), carry the decision alone
  (task-general sufficiency) and are not replaceable (task-general necessity). Precedents: Canby et al.'s harmonic-mean
  reliability for two trade-off criteria; Vaidyanathan et al.'s bottleneck (soft minimum) of NIE and PIE; Chen et al.'s result
  that both properties together need every gate type. Disruption is left out because it equals rescue on our symmetric pair
  sets (2.1); if a task is not symmetric, use the four-cell version.
- Use H to rank methods only where every A is clearly above its random baseline; otherwise report "H undefined, keep fails at
  all K" rather than a near-zero number (Mixtral-8x22B small-K regime).

How to report:
- Main table: per model (rows) x method (columns): A_R, A_F, A_N with 95 % bootstrap CIs over held-out pairs (resample pairs,
  recompute every curve), random-set rows, then G and H. Mark the winner per column; say explicitly when the winners differ.
- Figure: the three curves on a log-K axis (one panel per test) plus a Pareto plot of cost (forward-equivalent passes) against
  H, as in the existing frontier figures.
- Rank agreement: Kendall tau of the method orderings under A_R, A_F, A_N, G, H across models (plan item A3).
- Always state the baseline (calibration clean mean, routed-conditioned; the authors' patch-batch mean differs by up to ~0.1 on
  faithfulness) and whether faithfulness was capped.

## 4. Circuit-size reporting

### 4.1 Precedents

| practice | examples |
|---|---|
| raw counts | Marks et al. ("only 100, resp. 500 nodes"); Arora et al. ("~10^2 MLP neurons", "~200 neurons"); Conmy et al. 2023 ACDC ("68 of the 32,000 edges in GPT-2 Small"); Vaidyanathan et al. (top 1-25 heads for Kill / Net) |
| fraction of all components | MIB (percentage of possible edges, grid 0.1 %-100 %; a neuron counts as 1 / d_model of its node's edges); Hanna et al. ("small (containing 1-2% of edges)"); Bhaskar et al. 2024 ("more than 99.96% sparsity"); Chen et al. ("many works ... recommend measuring sparsity using the ratio |C|/|G|"); Shi et al. (random circuits at "90%" / "30%" of the original model's size); Wu & Barez 2025 ("a circuit covering only 1.3% of model connections can recover about 60% of performance", abstract); ERASER (bins of the top 1, 5, 10, 20, 50 % of tokens) |
| size at a fixed quality | Gao et al. (smallest circuit reaching task loss 0.15; "roughly 16-fold smaller" in weight-sparse models); Hanna et al. (>= 85 % faithfulness); Elimadi 2026 (arXiv 2609.35890): which model needs fewer edges reverses between 85 % and 90-95 % faithfulness |
| threshold on cumulative influence | Ameisen et al. 2025 (pruning threshold, default 0.8; "reduce the number of nodes by an order of magnitude while reducing completeness by only 20%") |
| weighting of sizes in summaries | MIB: log-spaced grid, LINEAR area (code); CRS: log-spaced grid, LOG area (Vaidyanathan et al.) |
| both counts and fraction stored | Arora et al.'s code records `n_nodes` and `p = n_nodes / total_nodes` per threshold; the paper plots counts |

No paper found reports circuit size as a fraction of ACTIVE components in an MoE (the discovery search's MoE group, 15 papers,
has none), and none compares dense and MoE circuit sizes on a common denominator. Herbst et al. 2026 (arXiv 2604.02178) compare
experts and dense FFNs by k-sparse probing, not by circuit size; Arora et al. show that the basis changes the count by "a factor
of 100x" (MLP activations vs outputs), a reminder that counts are basis-dependent.

### 4.2 Denominators for our models (from the local config.json files)

| model | layers | experts / routed per token | expert FFN width | expert-positions per token: routed / total | FFN neurons per token and layer: routed / total |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 48 | 128 / 8 | 768 | 48 x 8 = 384 / 48 x 128 = 6,144 | 6,144 / 98,304 |
| Mixtral-8x7B | 32 | 8 / 2 | 14,336 | 64 / 256 | 28,672 / 114,688 |
| Mixtral-8x22B | 56 | 8 / 2 | 16,384 | 112 / 448 | 32,768 / 131,072 |
| OLMoE-1B-7B | 16 | 64 / 8 | 1,024 | 128 / 1,024 | 8,192 / 65,536 |
| Qwen3-4B (dense) | 36 | 1 / 1 | 9,728 | 36 / 36 | 9,728 / 9,728 |
| Mistral-7B (dense) | 32 | 1 / 1 | 14,336 | 32 / 32 | 14,336 / 14,336 |

Multiply by the number of token positions T for a prompt. A fraction of ALL units makes an MoE circuit look E/k times sparser
than the same circuit measured against what the forward pass computes (x16 Qwen3-30B, x8 OLMoE, x4 Mixtral), because unrouted
experts output exactly 0 and can never matter; this would bias any dense-vs-MoE sparsity comparison in favour of the MoE.

### 4.3 Recommendation

- **Primary axis: the count K on a log scale** (what was ranked and kept), as Marks / Arora do; it is what the methods output and
  what the cost of verification scales with.
- **Secondary axis: K as a fraction of ACTIVE units** in the evaluated prompts: routed (layer, position, expert) triples, averaged
  over the two sentences of a pair (or their union), and at neuron level the neurons of routed experts. For dense models active =
  total, so this axis puts dense and MoE models on one scale. Give the fraction of ALL units only as a third, labelled number,
  with the E/k factor stated.
- **Summaries over sizes use log weights** (CRS form, 3.3), never the linear area of MIB's released code, which gives the
  20-100 % circuits 0.8 of the weight.
- **Size at a fixed quality** as a scalar companion: K needed for 80 % (or 90 %) of each test, with the reached-or-not flag
  (Gao et al., Hanna et al.), reported at two levels because rankings can flip between levels (Elimadi 2026).
- Positions: units at different positions are different units in all our counts (as in Arora et al.'s per-position nodes);
  position-free whole experts (plan item A8) need their own denominator (layers x experts).

## 5. Evaluation without counterfactual pairs

### 5.1 Options in the literature

| option | attribution baseline | evaluation reference | used by | known problems |
|---|---|---|---|---|
| zero baseline | grad . (0 - a) (activation x gradient) | zero ablation | Arora et al. unpaired (attribution and, in `sva_nopair.yaml`, evaluation); Geva et al. and others (Li & Janson's list) | "0 is an arbitrary value ... zero ablation to lead to noisy results" (Wang et al.); "may result in out-of-distribution activations" (Arora et al.); lowest rank correlation with counterfactual ablation, 0.590 (Li & Janson); measures "the mechanism that decides it needs to output a name" too (Miller et al.); overstates content dependence (Parodi et al. 2026, arXiv 2604.14433, vision) |
| mean baseline | grad . (mean - a) | mean ablation over the task data, per position | Marks et al., Arora et al. (evaluation), Gao et al. (pretraining mean), Wang et al. (contrast-distribution mean) | removes variation (causal scrubbing); off-distribution combinations when many units are replaced (context distortion); depends on which data the mean is taken over (Miller et al.; ours vs the authors': up to ~0.1) |
| resample | values from other inputs | resample ablation / causal scrubbing | Chan et al. 2022; ACDC | needs a hypothesis about equivalent inputs; lower faithfulness than mean on IOI (Miller et al.) |
| optimal constant | loss-minimising constant | optimal ablation | Li & Janson 2024 | needs optimisation per component; MIB: circuits found with optimal ablation score like mean-ablation circuits |
| single prompt, no baseline | attribution graph on one prompt (transcoder features, error nodes) | graph replacement / completeness scores; perturbation of features inside the same prompt | Ameisen et al. 2025 | "focusing on attribution graphs for individual prompts, rather than identifying circuits underlying the model's performance of an entire task"; feature-level graphs break under TopK switching (Li 2026) |

### 5.2 What is lost and what is gained

Lost:
- **The contrast.** Paired patching isolates what differs between A and B and ignores "components that would be indifferent to
  this change" (H&N). An unpaired circuit for "is" vs "are" also contains the machinery for "a verb comes next" and "a copula
  comes next". The metric matters as well: Arora et al.'s unpaired ATTRIBUTION uses the absolute logit of the answer, which
  credits components that raise every verb form; Zhang & Nanda's argument for logit differences ("controls for such components")
  applies.
- **In-distribution replacement.** Zero (and to a lesser degree mean) values are states the model never sees for a dense neuron
  (causal scrubbing; Li & Janson's spoofing type b). MoE caveat in our favour: a ZERO output for a whole expert-position is the
  state of every unrouted expert, and our Phase 4 knockouts found zero ~ reroute; for neurons inside an expert, zero is as
  unnatural as in a dense MLP.
- **Comparability with our rescue / disruption** (they need pairs by definition) and with MIB (counterfactual evaluation).

Gained:
- **Tasks without minimal pairs** (most of the routing-literature behaviours in plan item X7; free text).
- **Task-general machinery.** Gao et al.: "mean ablations leads to much more complete circuits than activation patching" because
  pair-constant information is invisible to patching; Miller et al.: zero ablation answers a different, broader question.
- **A link to attribution-graph practice** (single prompts), which is where MoE interpretability tooling is going (RelP neuron
  graphs and transcoders on MoEs, 1.6 / bibliography).

### 5.3 Recommended practice for us

1. Keep paired tests primary (rescue; keep / remove with the calibration mean) for every claim about the agreement decision.
2. Run the unpaired variant as Arora et al. define it (zero-baseline attribution, absolute-logit metric) but EVALUATE it twice:
   with the paired tests (does a task-general ranking still find the pair-specific units?) and with mean-baseline keep / remove
   (not zero: zero ablation has the weakest agreement with counterfactual ablation in Li & Janson's comparison). Arora et al.'s
   code evaluates the unpaired run with zero ablation (`sva_nopair.yaml`) and also ships a mean variant (`sva_nopair_mean.yaml`);
   state which one is matched.
3. Report list overlap between paired and unpaired rankings (plan item A10) and where they differ by unit class: expect the
   unpaired list to add task-frame units (verb / copula writers, position-generic units) and to rank the early subject site
   differently, since activation x gradient at a zero baseline weights units by their activation norm.
4. For MoE expert-positions, add a "drop" baseline (zero = not routed) as the MoE-natural absence and say that it differs from
   zero at neuron level.
5. Do not call the unpaired result "zero baseline without counterfactuals" unless the evaluation is also unpaired: in Arora et
   al.'s code the evaluation metric still reads the counterfactual answer token.

## 6. Annotated bibliography

Status marks: [read in full] = full text obtained (arXiv PDF text or HTML) and the cited sections read, sections named where the
read was limited; [abstract] = abstract only (opened by this review or by its discovery sub-agent through the arXiv API on
2026-11-24); [unverified] = not opened. Venues are those printed on the paper or its arXiv comment / journal-ref; "(venue not on
arXiv)" marks a venue known only from citation practice.

### 6.1 Circuit-evaluation definitions and benchmarks

- **Wang, Variengien, Conmy, Shlegeris, Steinhardt (2023).** Interpretability in the Wild: a Circuit for Indirect Object
  Identification in GPT-2 small. ICLR 2023 (venue not on arXiv). arXiv 2211.00593.
  GPT-2 small, IOI; path patching to discover, per-template mean ablation over p_ABC to evaluate; faithfulness |F(M) - F(C)| =
  0.46 (13 % of F(M) = 3.56); knocking out all name movers costs 5 % (backups); greedy completeness search finds incompleteness
  up to 3.09 (87 %); minimality defined per node. Relevance: origin of the three criteria and of "faithfulness alone is not
  enough". [read in full]
- **Marks, Rager, Michaud, Belinkov, Bau, Mueller (2025).** Sparse Feature Circuits: Discovering and Editing Interpretable Causal
  Graphs in Language Models. ICLR 2025. arXiv 2403.19647.
  Pythia-70M, Gemma-2-2B; SAE features and neurons; normalised faithfulness / completeness with position-specific mean ablation;
  "only 100, resp. 500 nodes" explain most performance vs "around 1500, resp. 50000 neurons" for half; case-study circuits 86 and
  223 nodes at faithfulness 0.21; IG over node activations. Relevance: the definition Arora et al. and MIB inherit. [read in
  full: section 3]
- **Arora, Wu, Steinhardt, Schwettmann (2026).** Language Model Circuits Are Sparse in the Neuron Basis. ICML 2026 spotlight
  (arXiv comment). arXiv 2601.22594; code github.com/TransluceAI/circuits.
  Llama-3.1-8B (SVA simple / rc / within_rc / nounpp; Instruct multi-hop), Gemma-2 2B / 9B; RelP neuron attribution;
  "~10^2 MLP neurons", "near-perfect faithfulness and completeness with only ~200 neurons"; edges "over 80% faithfulness ...
  with only ~10^5 edges (10% of the candidate edges)"; MIB CMD average RelP 0.08, EAP (CF) 0.08, EAP-IG-inputs 0.10,
  EAP-IG-activations 0.16, EAP (mean) 0.15; unpaired variant with a zero baseline. Code: mean = per-position batch mean over the
  test pairs' counterfactual prompts; unpaired evaluation uses zero ablation. Relevance: our keep / remove tests and the
  unpaired variant are theirs. [read in full: sections 3-5, App. C-D; code read]
- **Mueller, Geiger, Wiegreffe, Arad, Arcuschin, Belfki, Chan, Fiotto-Kaufman, Haklay, Hanna, Huang, Gupta, Nikankin, Orgad,
  Prakash, Reusch, Sankaranarayanan, Shao, Stolfo, Tutek, Zur, Bau, Belinkov (2025).** MIB: A Mechanistic Interpretability
  Benchmark. ICML 2025. arXiv 2504.13151; code github.com/hannamw/MIB-circuit-track.
  GPT-2 Small, Qwen-2.5 0.5B, Gemma-2 2B, Llama-3.1 8B (+ InterpBench); IOI, MCQA, Arithmetic, ARC; CPR / CMD over sizes
  0.1 %-100 % with counterfactual evaluation; IOI / GPT-2 CPR: random 0.25, EAP (CF) 1.20, EAP (mean) 0.29, EAP-IG-inputs 1.85,
  EAP-IG-activations 1.82, EActP 2.30, NAP 0.28; "EAP-IG-inputs achieves the highest performance on average on both CMD and CPR";
  completeness dropped (Appendix B). Code: linear-area trapezoids; CPR from signed-ranked, CMD from |score|-ranked circuits; the
  evaluation always uses patching. Relevance: the benchmark reviewers expect; dense models only. [read in full: sections 2-3,
  App. B, E; code read]
- **Hanna, Pezzelle, Belinkov (2024).** Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms.
  COLM 2024. arXiv 2403.17806.
  GPT-2 small tasks; EAP-IG (interpolating the inputs); normalised faithfulness (m - b') / (b - b'); targets "1-2% of edges" and
  ">=85%" faithfulness; overlap "is no substitute for measuring faithfulness". Relevance: origin of IG over the inputs and of
  size as a fraction. [read in full: sections 1-5]
- **Conmy, Mavor-Parker, Lynch, Heimersheim, Garriga-Alonso (2023).** Towards Automated Circuit Discovery for Mechanistic
  Interpretability. NeurIPS 2023 spotlight. arXiv 2304.14997. ACDC; "68 of the 32,000 edges in GPT-2 Small" for Greater-Than.
  Relevance: count-based size reporting; KL-based faithfulness. [abstract]
- **Syed, Rager, Conmy (2023).** Attribution Patching Outperforms Automated Circuit Discovery. NeurIPS 2023 ATTRIB workshop.
  arXiv 2310.10348. Edge attribution patching evaluated by AUC of circuit recovery. Relevance: ground-truth-overlap evaluation
  that later work (Hanna et al.) argues against. [abstract]
- **Shi, Beltran-Velez, Nazaret, Zheng, Garriga-Alonso, Jesson, Makar, Blei (2024).** Hypothesis Testing the Circuit Hypothesis
  in LLMs. NeurIPS 2024. arXiv 2410.13032.
  Six circuits (two synthetic); equivalence, independence (HSIC), minimality; flexible sufficiency and partial-necessity tests
  against random circuits; IOI and Greater-Than beat random circuits "at 90% of the original model's size", Docstring and
  induction at 30 %. Relevance: random-set reference and binomial tests for our keep / remove numbers. [read in full: sections
  2-4]
- **Chan, Garriga-Alonso, Goldowsky-Dill, Greenblatt, Nitishinskaya, Radhakrishnan, Shlegeris, Thomas (2022).** Causal
  Scrubbing: a method for rigorously testing interpretability hypotheses. Alignment Forum / LessWrong, 3 Dec 2022.
  Resampling ablation over hypothesis-equivalent inputs; loss recovered (paren checker 72-93 %); three objections to zero / mean
  ablation; may accept incomplete hypotheses. Relevance: the principled alternative to mean ablation. [read in full: main post]
- **Vaidyanathan, Urbaniak, Bunnapradist, Naim, Waxman (2026).** Slaying the Hydra: Interaction-Aware Circuit Discovery in
  Language Models. arXiv 2610.04017.
  GPT-2 small, Qwen3-1.7B, Llama-3.1-8B; five tasks incl. SVA; NIE = necessity, PIE = sufficiency; bottleneck score
  (soft-min); Kill, Net; CRS (log-weighted, capped). Relevance: the closest published template for our combined score and size
  weighting. [read in full: sections 1-4]
- **Bhaskar, Wettig, Friedman, Chen (2024).** Finding Transformer Circuits with Edge Pruning. NeurIPS 2024 spotlight. arXiv
  2406.16778. Circuits with "less than half the number of edges" at equal faithfulness; CodeLlama-13B circuits "with more than
  99.96% sparsity". Relevance: sparsity as a percentage. [abstract]
- **Gao, Rajaram, Coxon, Govande, Baker, Mossing (2025).** Weight-sparse transformers have interpretable circuits. arXiv
  2511.13653. Smallest node circuits reaching task loss 0.15 with mean ablation over the pretraining distribution; "roughly
  16-fold smaller circuits" than dense; Appendix E on mean ablation vs patching. Relevance: size at fixed quality; why mean
  tests demand more than swaps. [read in full: sections 2-3, App. E]
- **Ameisen, Lindsey, Pearce, Gurnee, Turner, Chen, Citro, et al. (2025).** Circuit Tracing: Revealing Computational Graphs in
  Language Models. Transformer Circuits Thread, 27 Mar 2025.
  Single-prompt attribution graphs over transcoder features; graph completeness and replacement scores; pruning (default
  threshold 0.8) "reduce the number of nodes by an order of magnitude while reducing completeness by only 20%"; validation by
  in-prompt perturbation. Relevance: the no-counterfactual evaluation practice. [read in full: methods page, sections on graph
  evaluation; appendix not read]
- **Adolfi, Vilas, Wareham (2025).** The Computational Complexity of Circuit Discovery for Inner Interpretability. ICLR 2025
  spotlight. arXiv 2410.08025. Many circuit queries (incl. minimal sufficient circuits) are intractable and inapproximable.
  Relevance: why minimal sufficient-and-necessary sets are not a practical score. [abstract]
- **Haklay, Orgad, Bau, Mueller, Belinkov (2025).** Position-aware Automatic Circuit Discovery. arXiv 2502.04577. Positions as
  part of the unit; "better trade-offs between circuit size and faithfulness". Relevance: our units are position-specific.
  [abstract]

### 6.2 Direction, metric and methodology of patching

- **Heimersheim, Nanda (2024).** How to use and interpret activation patching. arXiv 2404.15255.
  Denoising = sufficiency (cross-sections), noising = necessity (all members); AND / OR toy circuits; backups lossy (~0.7 X);
  recommends patching over ablation. Relevance: the core explanation of rescue vs remove. [read in full]
- **Zhang, Nanda (2024).** Towards Best Practices of Activation Patching in Language Models: Metrics and Methods. ICLR 2024.
  arXiv 2309.16042. GPT-2 family, IOI / factual recall; STR over Gaussian noise; logit difference over probability; single
  layers before windows. Relevance: fixes our corruption and metric. [read in full]
- **Miller, Chughtai, Saunders (2024).** Transformer Circuit Faithfulness Metrics Are Not Robust. COLM 2024. arXiv 2407.08734.
  IOI and other circuits; the four directional methodologies (Table 3); edge > node faithfulness, mean > resample, all-position
  ablation lower; "The task cannot be separated from the ablation methodology". Relevance: places our four tests in one table.
  [read in full]
- **Mueller (2024).** Missed Causes and Ambiguous Effects: Counterfactuals Pose Challenges for Interpreting Neural Networks.
  arXiv 2407.04690. Overdetermination and non-transitivity; recommends positive and negative counterfactuals. Relevance: why
  removal misses OR members. [read in full]
- **Kramar, Lieberum, Shah, Nanda (2024).** AtP*: An efficient and scalable method for localizing LLM behaviour to components.
  arXiv 2403.00745. Two classes of attribution-patching false negatives and a fix (AtP*). Relevance: cost /
  quality baseline. [abstract]
- **Makelov, Lange, Nanda (2023).** Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace
  Activation Patching. NeurIPS 2023 ATTRIB workshop. arXiv 2311.17030. A patch can work by "activating a dormant parallel
  pathway". Relevance: a swap can succeed through pathways the model does not use naturally. [abstract]

### 6.3 Ablation baselines

- **Li, Janson (2024).** Optimal ablation for interpretability. NeurIPS 2024 (venue not on arXiv). arXiv 2409.09951.
  GPT-2 small IOI; deletion vs spoofing; total vs partial ablation; rank correlation with counterfactual ablation: zero 0.590,
  mean 0.825, resample 0.828, CF-mean 0.833, optimal 0.907; OA circuits smaller (385 edges, 52 % fewer than the manual
  circuit). Relevance: vocabulary for why swap and mean tests differ. [read in full: sections 1-3, App. E]
- **Geng, Zhang, Ye, Zhang, Zhang, Si (2026).** Are We Recovering Mechanisms? Objective-Level Recovery Gaps in Mechanistic
  Interpretability. arXiv 2610.02098. Context distortion; KL faithfulness misranks equally sized candidates in 13.2-24.4 % of
  pairs. Relevance: keep test bias. [abstract]
- **Ahmad, Seth, Sankarapu (2026).** Every Ablation Is a Dose: Counterweights and the Semblance of Self-Repair. arXiv
  2610.02173. Ablations as points on a signed dose axis. Relevance: swap vs mean as two doses. [abstract]
- **Yavuz (2026).** Are Causal Neuron Circuits Unique and Transferable? arXiv 2611.13885. Qwen3-0.6B; zero-ablating 12 neurons
  lowers the margin by 27 %, counterfactual replacement barely changes it; disjoint sufficient subsets. Relevance: baseline
  reverses verdicts at neuron level. [abstract]
- **Guo, Du, Chen (2026).** Beyond Importance: Interchange-Sobol Sensitivity Reveals Task-Specific Content Channels in
  Transformer Components. arXiv 2606.20678. "replacement and deletion are not interchangeable controls". [abstract]
- **Dhawan (2026).** FlyHack: Stress-Testing Mechanistic Claims in a Connectome-Constrained Visual Model. arXiv 2610.13018.
  Matching the attribution baseline to the evaluation baseline: Spearman 0.872 vs 0.126. Relevance: our attribution (pair) vs
  keep / remove (mean) mismatch. [abstract]
- **Parodi, Matelsky, Segado (2026).** Zero-Ablation Overstates Register Content Dependence in DINO Vision Transformers. CVPR
  2026 HOW workshop. arXiv 2604.14433. [abstract]

### 6.4 Redundancy, self-repair, gates, interactions

- **McGrath, Rahtz, Kramar, Mikulik, Legg (2023).** The Hydra Effect: Emergent Self-repair in Language Model Computations. arXiv
  2307.15771. Ablating one attention layer makes another compensate; late MLPs downregulate the top token. [abstract]
- **Rushing, Nanda (2024).** Explorations of Self-Repair in Language Models. ICML 2024. arXiv 2402.15390. Self-repair across
  families, "imperfect" and "noisy"; LayerNorm scaling and anti-erasure neurons. [abstract]
- **Chen, Zhu, Yang, Wang (2025).** Rethinking Circuit Completeness in Language Models: AND, OR, and ADDER Gates. NeurIPS 2025.
  arXiv 2505.10039. GPT-2 small IOI and others; Corollary 1 (different minimal sets for faithfulness and completeness); noising
  finds AND / ADDER, denoising OR / ADDER. Relevance: the formal account of our three-way disagreement. [read in full: sections
  1-3]
- **Gong, Lu, Wang, Zhang, Wang, Zeng, Xiao, Yuen, et al. (2026).** Conditional Co-Ablation: Recovering Self-Repair Backups in
  Transformer Circuits. arXiv 2607.01940. Backups recovered at 0.941 ROC-AUC on GPT-2 IOI; incompleteness 0.75 -> 0.21.
  [abstract]
- **Vaidyanathan, Arbour, Mueller, Niekum, Jensen (2026).** The Curse of Multiple Mediators: Hidden Interaction Effects in
  Activation Patching. arXiv 2606.27510. INT term; explains faithfulness instability; scales with patch distance. [abstract +
  introduction]
- **Edin, Christensen, Csordas, Ruotsalo, Wu, Maistro, Huang, Maaloe (2025).** Correcting Gradient-Based Circuit Localization
  via Interaction-Aware Backpropagation. arXiv 2505.17630. Attention self-repair makes gradients vanish. [abstract]

### 6.5 Newer critiques of what circuit tests establish

- **Zhang, Geng, Zhang, Yang, Zhang, Ye, Si (2026).** Rethinking Circuit Evaluation: Do Circuits Explain Model Errors? arXiv
  2609.35686. 97.3-99.5 % agreement on correct answers vs 11.4-41.7 % on errors (GPT-2 IOI, mean ablation). [abstract]
- **Li, Subramani (2026).** How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits.
  arXiv 2605.08348. Six tasks, five models; component circuits consistent but not specific; neuron circuits specific.
  [abstract]
- **Bayat Makou, Niu, Dutta, Gurevych (2026).** Many Circuits, One Mechanism: Input Variation and Evaluation Granularity in
  Circuit Discovery. TMLR 2026. arXiv 2606.06267. Pythia 70M-1.4B; source-level evaluation inflates accuracy by up to 85
  points. [abstract; section text searched]
- **Chen, Jin, Niu, et al. (2026).** All Circuits Lead to Rome: Rethinking Functional Anisotropy in Circuit and Sheaf Discovery
  for LLMs. ICML 2026. arXiv 2605.12671. Several distinct circuits simultaneously faithful, sparse and complete. [abstract]
- **Sheng, Fu (2026).** Circuit Claims Depend on What Is Extracted and How It Is Compared. NeurIPS 2026. arXiv 2607.18921.
  [abstract]
- **Mahale (2026).** Explanation Multiplicity: Circuit-Level Interpretability Evidence Does Not Survive Defensible Analytic
  Variation. arXiv 2608.13754. Pre-registered multiverse; 59.4 % / 27.1 % flip rates. [abstract]
- **Wu, Tonin, Cevher (2026).** Demystifying Variance in Circuit Discovery of LLMs. arXiv 2606.16920. [abstract]
- **Meloux, Maniu, Portet, Peyrard (2025).** Everything, Everywhere, All at Once: Is Mechanistic Interpretability Identifiable?
  ICLR 2025. arXiv 2502.20914. Multiple circuits replicate behaviour. [abstract]
- **Meloux, Portet, Peyrard (2025).** Mechanistic Interpretability as Statistical Estimation: A Variance Analysis. arXiv
  2510.00845. Single-input causal-mediation scores have high variance. [abstract]
- **uit de Bos, Garriga-Alonso (2024).** Adversarial Circuit Evaluation. arXiv 2407.15166. Worst-case KL under resample
  ablation. [abstract]
- **Elimadi (2026).** Representational Simplicity and Circuit Size Dissociate in a Threshold-Dependent Way. arXiv 2609.35890.
  Size rankings flip with the faithfulness level. [abstract]
- **Wu, Barez (2025).** Query Circuits: Explaining How Language Models Answer User Prompts. ICML 2026 (arXiv comment). arXiv
  2509.24808. Per-prompt "Normalized Deviation Faithfulness"; size as a percentage of connections. [abstract]
- **Arad, Belinkov, Chen, et al. (2025).** Findings of the BlackboxNLP 2025 Shared Task: Localizing Circuits and Causal
  Variables in Language Models. arXiv 2511.18409. Plus submissions Nikankin et al. (arXiv 2510.25786: ratio-based edge
  selection, integer linear programming) and Mondorf et al. (arXiv 2510.06811: ensembles). Relevance: selection rules change
  MIB faithfulness. [abstract; the findings paper's ID was corrected by this review: the sub-agent's 2611.18409 is a different
  paper]

### 6.6 Combined scores; keep / remove precedents from input attribution

- **DeYoung, Jain, Rajani, Lehman, Xiong, Socher, Wallace (2020).** ERASER: A Benchmark to Evaluate Rationalized NLP Models. ACL
  2020. arXiv 1911.03429. Comprehensiveness m(x) - m(x \ r) and sufficiency m(x) - m(r); AOPC over the top 1, 5, 10, 20, 50 %.
  Relevance: remove / keep pair with percentage bins. [read in full: section 4]
- **Samek, Binder, Montavon, Bach, Mueller (2017).** Evaluating the visualization of what a Deep Neural Network has learned.
  IEEE TNNLS (venue not on arXiv). arXiv 1509.06321. Region perturbation, most-relevant-first, AOPC. [abstract]
- **Petsiuk, Das, Saenko (2018).** RISE: Randomized Input Sampling for Explanation of Black-box Models. BMVC 2018 (venue not on
  arXiv). arXiv 1806.07421. Insertion / deletion metrics. [abstract]
- **Bluecher, Vielhaben, Strodthoff (2024).** Decoupling Pixel Flipping and Occlusion Strategy for Consistent XAI Benchmarks. TMLR
  2024. arXiv 2401.06654. MIF / LIF disagree complementarily; SRG = LIF - MIF, zero for random, optimum 1; consistent rankings
  over 40 occlusion strategies; MIF-spread vs R-OMS Pearson 0.88, LIF -0.92. Relevance: precedent for candidate 1. [read in
  full: sections 1-2, 4]
- **Hama, Mase, Owen (2023).** Deletion and Insertion Tests in Regression Models. JMLR (venue not on arXiv). arXiv 2205.12423.
  AUC in terms of main effects and interactions; Shapley ordering not always optimal. [abstract]
- **Tomsett, Harborne, Chakraborty, Gurram, Preece (2020).** Sanity Checks for Saliency Metrics. AAAI 2020. arXiv 1912.01451.
  Metric inconsistencies change measured fidelity. [abstract]
- **Rong, Leemann, Borisov, Kasneci, Kasneci (2022).** A Consistent and Efficient Evaluation Strategy for Attribution Methods.
  ICML 2022. arXiv 2202.00449. Removal leaks information (ROAD). [abstract]
- **Edin, Motzfeldt, Christensen, Ruotsalo, Maaloe, Maistro (2025).** Normalized AOPC. ACL 2025. arXiv 2408.08137. [abstract]
- **Chan, Kong, Liang (2022).** A Comparative Study of Faithfulness Metrics for Model Interpretability Methods. ACL 2022. arXiv
  2204.05514. Sufficiency / comprehensiveness have the highest diagnosticity. [abstract]
- **Carton, Rathore, Tan (2020).** Evaluating and Characterizing Human Rationales. EMNLP 2020. arXiv 2010.04736. Normalised
  sufficiency / comprehensiveness; fidelity curves reveal redundancy. [abstract]
- **Canby, Davies, Rastogi, Hockenmaier (2025).** How Reliable are Causal Probing Interventions? IJCNLP-AACL 2025. arXiv
  2408.15510. Reliability = harmonic mean of completeness and selectivity. Relevance: precedent for candidate 2. [abstract;
  definition passage checked in the PDF]
- **Long (2025).** Triangulation as an Acceptance Rule for Multilingual Mechanistic Interpretability. NeurIPS 2025 workshop.
  arXiv 2512.24842. [abstract]
- **Li, Khargonekar, Shen (2026).** Causal Localization of Evidence Effects in Transformers. arXiv 2610.36524. Joint removal and
  restoration objective (BUC). [abstract]

### 6.7 MoE-specific evaluation

- **Xu, Zhang, Zhao, Liu (2026).** Understanding MoE Decisions Beyond Gradients. arXiv 2611.26075. Replacing an expert changes
  later expert selection; derivatives miss it. [abstract]
- **Nguyen (2026).** The Attribution Contract for Generative Language Models. arXiv 2605.23080. On an MoE, IG completeness fails
  when routing is recomputed along the path, better with fixed routing. [abstract]
- **Engmann, Medeiros Adriano, Giese (2026).** From Observation to Intervention: A Causal Audit of Expert Importance in
  Mixture-of-Experts Models. ICML 2026 PhilML workshop. arXiv 2606.10703. OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite: no observational
  metric predicts causal expert importance. [abstract]
- **Li (2026).** Sparse Autoencoder Attribution Graphs Are Decided at the Margin. arXiv 2611.00606. TopK set switches in 74-89 %
  of single-feature ablations. Relevance: discrete selection breaks first-order graphs (routing analogue). [abstract]
- **Herbst, Wermter, Lee (2026).** The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level.
  ICML 2026. arXiv 2604.02178. Expert neurons less polysemantic as routing gets sparser. [abstract]
- **Salomone, Gandhi, Asaria (2026).** How Modular Is a Frontier Mixture-of-Experts? arXiv 2606.25092. Size-matched random-expert
  nulls; positive control on Qwen3-30B-A3B. [abstract]
- **Li, Wang, Zhou, Jiang, Liu, Hu (2025).** Decoding Knowledge Attribution in Mixture-of-Experts. ACL 2025. arXiv 2505.24593.
  Blocking top-10 experts: 43 % MRR drop (Qwen1.5-MoE) vs 76 % (OLMoE). [abstract]

## 7. What our results add or contradict

Adds:
- **The first side-by-side of swap, keep and remove tests on MoE models at expert-position and neuron level** (six models, two of
  them dense controls). The literature compares methods under one test at a time (MIB: counterfactual keep; Arora et al.: mean
  keep / remove; most patching papers: denoising); none on an MoE (6.7 has no circuit-evaluation paper).
- **A concrete unit with the full predicted profile.** The layer-0 site at the changed token restores 0.97-0.99 when swapped,
  leaves 0.62-0.95 when mean-removed, gives 0.01-0.04 when kept alone (Qwen3-4B), and Mixtral-8x7B's L0E002 restores 0.96 at
  K = 1 (relp_moe_p8.md 2.1). This is an empirical instance, in production-scale models, of three separate predictions:
  denoising finds cross-sections (Heimersheim & Nanda), removal misses OR members (Chen et al.; Wang et al.'s backups), keep
  needs every AND member (Chen et al.). No paper we found reports one unit showing all three at once.
- **Method rankings depend on the test.** IG over the inputs leads under rescue (K = 20: 0.94-0.99 in the four MoE models),
  RelP with 8-step interpolation leads under keep at K = 50 in all six models (Qwen3-30B 0.827 vs IG 0.767; Mixtral-8x7B 0.826
  vs 0.713; Mixtral-8x22B 0.413 vs 0.343), and the remove test picks yet other winners per model (relp_moe_p9_cmp.md). MIB
  reports one test and one winner (EAP-IG-inputs on both CPR and CMD); our data show that conclusion is test-specific.
- **Implementation facts not in the papers' text**: MIB's released evaluation integrates over the linear proportion (0.8 of the
  weight on circuits of 20-100 % of edges), takes CPR and CMD from differently ranked circuits, and always evaluates with
  patching; Arora et al.'s mean is a per-position mean over the test pairs' counterfactual prompts, and their unpaired run is
  evaluated with zero ablation while still reading the counterfactual answer token.
- **Rescue and disruption coincide on symmetric pair sets** (derivation in 2.1), so the H&N asymmetry is a per-direction, not a
  per-dataset, phenomenon for SVA-style data.

Contradicts or qualifies:
- **Arora et al.'s "RelP outperforms IG" at node level** rests on an IG baseline that, in their locked environment, does not
  interpolate (it equals the plain gradient); with the interpolation applied, IG over the activations beats RelP on their own
  faithfulness test at K = 50 / 100 / 200 (0.26 / 0.53 / 0.98 vs 0.07 / 0.14 / 0.69, Qwen3-4B, our cross-check; not yet on
  their Llama-3.1-8B). Their paper also never tests IG over the inputs for neuron selection.
- **MIB's "EAP-IG-inputs best on both metrics"** extends to our swap test (IG over the inputs best at K = 20 rescue) but not to
  the mean-baseline keep test at K = 50, where RelP plus interpolation is ahead in 6 / 6 models. MIB's CF-keep test is closer to
  our rescue than to our faithfulness, which is consistent with that split.
- **Gao et al.'s claim that mean ablation demands more complete circuits than patching** is borne out: one unit passes the swap
  test (Mixtral L0E002, 0.96 at K = 1), while keep needs 50-100 units (Mixtral-8x7B, exact ranking: keep 0.13 at K = 20, 0.51
  at K = 50, 0.75 at K = 100; relp_moe_p8.md 2.1).
- **Self-repair magnitude.** H&N cite ~0.7 X compensation; our Phase 4 knockouts lost only 0.30-0.47 (Qwen3, Mixtral L20E000) and
  0.05-0.19 (Mixtral L21E001, L19E002) of an expert's own direct write, i.e. stronger compensation for some Mixtral experts than
  the dense-model figure (CLAUDE.md, Phase 4).
- **Zero ablation in MoEs.** Li & Janson find zero ablation the least faithful proxy of counterfactual ablation (rank
  correlation 0.590); for whole expert-positions zero is the natural "not routed" state and our Phase 4 knockouts found zero ~
  reroute. The literature's warnings about zero baselines apply to neurons, less to whole experts (our inference; untested
  against counterfactual ablation at expert level).

## 8. BibTeX

```bibtex
@inproceedings{wang2023interpretability,
  title={Interpretability in the Wild: a Circuit for Indirect Object Identification in {GPT}-2 small},
  author={Wang, Kevin and Variengien, Alexandre and Conmy, Arthur and Shlegeris, Buck and Steinhardt, Jacob},
  booktitle={International Conference on Learning Representations}, year={2023}, eprint={2211.00593}, archivePrefix={arXiv}}
@inproceedings{marks2025sparse,
  title={Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models},
  author={Marks, Samuel and Rager, Can and Michaud, Eric J. and Belinkov, Yonatan and Bau, David and Mueller, Aaron},
  booktitle={International Conference on Learning Representations}, year={2025}, eprint={2403.19647}, archivePrefix={arXiv}}
@inproceedings{arora2026language,
  title={Language Model Circuits Are Sparse in the Neuron Basis},
  author={Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  booktitle={International Conference on Machine Learning}, year={2026}, eprint={2601.22594}, archivePrefix={arXiv}}
@inproceedings{mueller2025mib,
  title={{MIB}: A Mechanistic Interpretability Benchmark},
  author={Mueller, Aaron and Geiger, Atticus and Wiegreffe, Sarah and Arad, Dana and Arcuschin, Iv{\'a}n and Belfki, Adam and Chan, Yik Siu and Fiotto-Kaufman, Jaden and Haklay, Tal and Hanna, Michael and Huang, Jing and Gupta, Rohan and Nikankin, Yaniv and Orgad, Hadas and Prakash, Nikhil and Reusch, Anja and Sankaranarayanan, Aruna and Shao, Shun and Stolfo, Alessandro and Tutek, Martin and Zur, Amir and Bau, David and Belinkov, Yonatan},
  booktitle={International Conference on Machine Learning}, year={2025}, eprint={2504.13151}, archivePrefix={arXiv}}
@inproceedings{hanna2024faith,
  title={Have Faith in Faithfulness: Going Beyond Circuit Overlap When Finding Model Mechanisms},
  author={Hanna, Michael and Pezzelle, Sandro and Belinkov, Yonatan},
  booktitle={Conference on Language Modeling}, year={2024}, eprint={2403.17806}, archivePrefix={arXiv}}
@inproceedings{conmy2023towards,
  title={Towards Automated Circuit Discovery for Mechanistic Interpretability},
  author={Conmy, Arthur and Mavor-Parker, Augustine N. and Lynch, Aengus and Heimersheim, Stefan and Garriga-Alonso, Adri{\`a}},
  booktitle={Advances in Neural Information Processing Systems}, year={2023}, eprint={2304.14997}, archivePrefix={arXiv}}
@misc{syed2023attribution,
  title={Attribution Patching Outperforms Automated Circuit Discovery},
  author={Syed, Aaquib and Rager, Can and Conmy, Arthur},
  note={NeurIPS 2023 ATTRIB Workshop}, year={2023}, eprint={2310.10348}, archivePrefix={arXiv}}
@inproceedings{shi2024hypothesis,
  title={Hypothesis Testing the Circuit Hypothesis in {LLMs}},
  author={Shi, Claudia and Beltran-Velez, Nicolas and Nazaret, Achille and Zheng, Carolina and Garriga-Alonso, Adri{\`a} and Jesson, Andrew and Makar, Maggie and Blei, David M.},
  booktitle={Advances in Neural Information Processing Systems}, year={2024}, eprint={2410.13032}, archivePrefix={arXiv}}
@misc{chan2022causal,
  title={Causal Scrubbing: a method for rigorously testing interpretability hypotheses},
  author={Chan, Lawrence and Garriga-Alonso, Adri{\`a} and Goldowsky-Dill, Nicholas and Greenblatt, Ryan and Nitishinskaya, Jenny and Radhakrishnan, Ansh and Shlegeris, Buck and Thomas, Nate},
  howpublished={AI Alignment Forum}, year={2022}, url={https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN}}
@misc{vaidyanathan2026slaying,
  title={Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models},
  author={Vaidyanathan, Sankaran and Urbaniak, Rafal and Bunnapradist, Emily and Naim, Michelangelo and Waxman, Daniel},
  year={2026}, eprint={2610.04017}, archivePrefix={arXiv}}
@inproceedings{bhaskar2024finding,
  title={Finding Transformer Circuits with Edge Pruning},
  author={Bhaskar, Adithya and Wettig, Alexander and Friedman, Dan and Chen, Danqi},
  booktitle={Advances in Neural Information Processing Systems}, year={2024}, eprint={2406.16778}, archivePrefix={arXiv}}
@misc{gao2025weight,
  title={Weight-sparse transformers have interpretable circuits},
  author={Gao, Leo and Rajaram, Achyuta and Coxon, Jacob and Govande, Soham V. and Baker, Bowen and Mossing, Dan},
  year={2025}, eprint={2511.13653}, archivePrefix={arXiv}}
@article{ameisen2025circuit,
  title={Circuit Tracing: Revealing Computational Graphs in Language Models},
  author={Ameisen, Emmanuel and Lindsey, Jack and Pearce, Adam and Gurnee, Wes and Turner, Nicholas L. and Chen, Brian and Citro, Craig and others},
  journal={Transformer Circuits Thread}, year={2025}, url={https://transformer-circuits.pub/2025/attribution-graphs/methods.html}}
@inproceedings{adolfi2025computational,
  title={The Computational Complexity of Circuit Discovery for Inner Interpretability},
  author={Adolfi, Federico and Vilas, Martina G. and Wareham, Todd},
  booktitle={International Conference on Learning Representations}, year={2025}, eprint={2410.08025}, archivePrefix={arXiv}}
@misc{haklay2025position,
  title={Position-aware Automatic Circuit Discovery},
  author={Haklay, Tal and Orgad, Hadas and Bau, David and Mueller, Aaron and Belinkov, Yonatan},
  year={2025}, eprint={2502.04577}, archivePrefix={arXiv}}
@misc{heimersheim2024how,
  title={How to use and interpret activation patching},
  author={Heimersheim, Stefan and Nanda, Neel},
  year={2024}, eprint={2404.15255}, archivePrefix={arXiv}}
@inproceedings{zhang2024towards,
  title={Towards Best Practices of Activation Patching in Language Models: Metrics and Methods},
  author={Zhang, Fred and Nanda, Neel},
  booktitle={International Conference on Learning Representations}, year={2024}, eprint={2309.16042}, archivePrefix={arXiv}}
@inproceedings{miller2024transformer,
  title={Transformer Circuit Faithfulness Metrics Are Not Robust},
  author={Miller, Joseph and Chughtai, Bilal and Saunders, William},
  booktitle={Conference on Language Modeling}, year={2024}, eprint={2407.08734}, archivePrefix={arXiv}}
@misc{mueller2024missed,
  title={Missed Causes and Ambiguous Effects: Counterfactuals Pose Challenges for Interpreting Neural Networks},
  author={Mueller, Aaron}, year={2024}, eprint={2407.04690}, archivePrefix={arXiv}}
@misc{kramar2024atp,
  title={{AtP*}: An efficient and scalable method for localizing {LLM} behaviour to components},
  author={Kram{\'a}r, J{\'a}nos and Lieberum, Tom and Shah, Rohin and Nanda, Neel},
  year={2024}, eprint={2403.00745}, archivePrefix={arXiv}}
@misc{makelov2023subspace,
  title={Is This the Subspace You Are Looking for? An Interpretability Illusion for Subspace Activation Patching},
  author={Makelov, Aleksandar and Lange, Georg and Nanda, Neel},
  note={NeurIPS 2023 Workshop on Attributing Model Behavior at Scale}, year={2023}, eprint={2311.17030}, archivePrefix={arXiv}}
@inproceedings{li2024optimal,
  title={Optimal ablation for interpretability},
  author={Li, Maximilian and Janson, Lucas},
  booktitle={Advances in Neural Information Processing Systems}, year={2024}, eprint={2409.09951}, archivePrefix={arXiv},
  note={venue not stated on arXiv}}
@misc{geng2026recovering,
  title={Are We Recovering Mechanisms? Objective-Level Recovery Gaps in Mechanistic Interpretability},
  author={Geng, Chuqin and Zhang, Li and Ye, Haolin and Zhang, Mark and Zhang, Luke and Si, Xujie},
  year={2026}, eprint={2610.02098}, archivePrefix={arXiv}}
@misc{ahmad2026dose,
  title={Every Ablation Is a Dose: Counterweights and the Semblance of Self-Repair},
  author={Ahmad, Areeb and Seth, Pratinav and Sankarapu, Vinay Kumar},
  year={2026}, eprint={2610.02173}, archivePrefix={arXiv}}
@misc{yavuz2026causal,
  title={Are Causal Neuron Circuits Unique and Transferable?},
  author={Yavuz, {\"O}mer Tekin}, year={2026}, eprint={2611.13885}, archivePrefix={arXiv}}
@misc{guo2026beyond,
  title={Beyond Importance: Interchange-Sobol Sensitivity Reveals Task-Specific Content Channels in Transformer Components},
  author={Guo, Yifeng and Du, Jin-Hong and Chen, Xiang}, year={2026}, eprint={2606.20678}, archivePrefix={arXiv}}
@misc{dhawan2026flyhack,
  title={{FlyHack}: Stress-Testing Mechanistic Claims in a Connectome-Constrained Visual Model},
  author={Dhawan, Aashish}, year={2026}, eprint={2610.13018}, archivePrefix={arXiv}}
@misc{parodi2026zero,
  title={Zero-Ablation Overstates Register Content Dependence in {DINO} Vision Transformers},
  author={Parodi, Felipe and Matelsky, Jordan and Segado, Melanie},
  note={CVPR 2026 HOW Workshop}, year={2026}, eprint={2604.14433}, archivePrefix={arXiv}}
@misc{mcgrath2023hydra,
  title={The Hydra Effect: Emergent Self-repair in Language Model Computations},
  author={McGrath, Thomas and Rahtz, Matthew and Kramar, Janos and Mikulik, Vladimir and Legg, Shane},
  year={2023}, eprint={2307.15771}, archivePrefix={arXiv}}
@inproceedings{rushing2024explorations,
  title={Explorations of Self-Repair in Language Models},
  author={Rushing, Cody and Nanda, Neel},
  booktitle={International Conference on Machine Learning}, year={2024}, eprint={2402.15390}, archivePrefix={arXiv}}
@inproceedings{chen2025rethinking,
  title={Rethinking Circuit Completeness in Language Models: {AND}, {OR}, and {ADDER} Gates},
  author={Chen, Hang and Zhu, Jiaying and Yang, Xinyu and Wang, Wenya},
  booktitle={Advances in Neural Information Processing Systems}, year={2025}, eprint={2505.10039}, archivePrefix={arXiv}}
@misc{gong2026conditional,
  title={Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits},
  author={Gong, Zhiren and Lu, He and Wang, Tiantong and Zhang, Yichi and Wang, Yixin and Zeng, Zihao and Xiao, Ming and Yuen, Chau and others},
  year={2026}, eprint={2607.01940}, archivePrefix={arXiv}}
@misc{vaidyanathan2026curse,
  title={The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching},
  author={Vaidyanathan, Sankaran and Arbour, David and Mueller, Aaron and Niekum, Scott and Jensen, David},
  year={2026}, eprint={2606.27510}, archivePrefix={arXiv}}
@misc{edin2025correcting,
  title={Correcting Gradient-Based Circuit Localization via Interaction-Aware Backpropagation},
  author={Edin, Joakim and Christensen, Casper L. and Csord{\'a}s, R{\'o}bert and Ruotsalo, Tuukka and Wu, Zhengxuan and Maistro, Maria and Huang, Jing and Maal{\o}e, Lars},
  year={2025}, eprint={2505.17630}, archivePrefix={arXiv}}
@misc{zhang2026rethinking,
  title={Rethinking Circuit Evaluation: Do Circuits Explain Model Errors?},
  author={Zhang, Li and Geng, Chuqin and Zhang, Mark and Yang, Chen and Zhang, Luke and Ye, Haolin and Si, Xujie},
  year={2026}, eprint={2609.35686}, archivePrefix={arXiv}}
@misc{li2026how,
  title={How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits},
  author={Li, Michael and Subramani, Nishant}, year={2026}, eprint={2605.08348}, archivePrefix={arXiv}}
@article{bayatmakou2026many,
  title={Many Circuits, One Mechanism: Input Variation and Evaluation Granularity in Circuit Discovery},
  author={Bayat Makou, Alireza and Niu, Jingcheng and Dutta, Subhabrata and Gurevych, Iryna},
  journal={Transactions on Machine Learning Research}, year={2026}, eprint={2606.06267}, archivePrefix={arXiv}}
@inproceedings{chen2026all,
  title={All Circuits Lead to Rome: Rethinking Functional Anisotropy in Circuit and Sheaf Discovery for {LLMs}},
  author={Chen, Xi and Jin, Mingyu and Niu, Jingcheng and Yin, Yutong and Zhao, Jinman and Guo, Bangwei and Metaxas, Dimitris N. and Wang, Zhaoran and others},
  booktitle={International Conference on Machine Learning}, year={2026}, eprint={2605.12671}, archivePrefix={arXiv}}
@inproceedings{sheng2026circuit,
  title={Circuit Claims Depend on What Is Extracted and How It Is Compared},
  author={Sheng, Yang and Fu, Jie},
  booktitle={Advances in Neural Information Processing Systems}, year={2026}, eprint={2607.18921}, archivePrefix={arXiv}}
@misc{mahale2026explanation,
  title={Explanation Multiplicity: Circuit-Level Interpretability Evidence Does Not Survive Defensible Analytic Variation},
  author={Mahale, Ajay Pravin}, year={2026}, eprint={2608.13754}, archivePrefix={arXiv}}
@misc{wu2026demystifying,
  title={Demystifying Variance in Circuit Discovery of {LLMs}},
  author={Wu, Frank Zhengqing and Tonin, Francesco and Cevher, Volkan}, year={2026}, eprint={2606.16920}, archivePrefix={arXiv}}
@inproceedings{meloux2025everything,
  title={Everything, Everywhere, All at Once: Is Mechanistic Interpretability Identifiable?},
  author={M{\'e}loux, Maxime and Maniu, Silviu and Portet, Fran{\c{c}}ois and Peyrard, Maxime},
  booktitle={International Conference on Learning Representations}, year={2025}, eprint={2502.20914}, archivePrefix={arXiv}}
@misc{meloux2025mechanistic,
  title={Mechanistic Interpretability as Statistical Estimation: A Variance Analysis},
  author={M{\'e}loux, Maxime and Portet, Fran{\c{c}}ois and Peyrard, Maxime}, year={2025}, eprint={2510.00845}, archivePrefix={arXiv}}
@misc{uitdebos2024adversarial,
  title={Adversarial Circuit Evaluation},
  author={uit de Bos, Niels and Garriga-Alonso, Adri{\`a}}, year={2024}, eprint={2407.15166}, archivePrefix={arXiv}}
@misc{elimadi2026representational,
  title={Representational Simplicity and Circuit Size Dissociate in a Threshold-Dependent Way: A Controlled Test via Adversarial Training},
  author={Elimadi, Adam}, year={2026}, eprint={2609.35890}, archivePrefix={arXiv}}
@inproceedings{wu2026query,
  title={Query Circuits: Explaining How Language Models Answer User Prompts},
  author={Wu, Tung-Yu and Barez, Fazl},
  booktitle={International Conference on Machine Learning}, year={2026}, eprint={2509.24808}, archivePrefix={arXiv}}
@misc{arad2025findings,
  title={Findings of the {BlackboxNLP} 2025 Shared Task: Localizing Circuits and Causal Variables in Language Models},
  author={Arad, Dana and Belinkov, Yonatan and Chen, Hanjie and others}, year={2025}, eprint={2511.18409}, archivePrefix={arXiv}}
@misc{nikankin2025blackboxnlp,
  title={{BlackboxNLP}-2025 {MIB} Shared Task: Improving Circuit Faithfulness via Better Edge Selection},
  author={Nikankin, Yaniv and Arad, Dana and Itzhak, Itay and Reusch, Anja and Simhi, Adi and Kesten-Pomeranz, Gal and others},
  year={2025}, eprint={2510.25786}, archivePrefix={arXiv}}
@misc{mondorf2025blackboxnlp,
  title={{BlackboxNLP}-2025 {MIB} Shared Task: Exploring Ensemble Strategies for Circuit Localization Methods},
  author={Mondorf, Philipp and Wang, Mingyang and Gerstner, Sebastian and Hakimi, Ahmad Dawar and Liu, Yihong and Veloso, Leonor and others},
  year={2025}, eprint={2510.06811}, archivePrefix={arXiv}}
@inproceedings{deyoung2020eraser,
  title={{ERASER}: A Benchmark to Evaluate Rationalized {NLP} Models},
  author={DeYoung, Jay and Jain, Sarthak and Rajani, Nazneen Fatema and Lehman, Eric and Xiong, Caiming and Socher, Richard and Wallace, Byron C.},
  booktitle={Proceedings of the Annual Meeting of the Association for Computational Linguistics}, year={2020}, eprint={1911.03429}, archivePrefix={arXiv}}
@article{samek2017evaluating,
  title={Evaluating the visualization of what a Deep Neural Network has learned},
  author={Samek, Wojciech and Binder, Alexander and Montavon, Gr{\'e}goire and Bach, Sebastian and M{\"u}ller, Klaus-Robert},
  journal={IEEE Transactions on Neural Networks and Learning Systems}, year={2017}, eprint={1509.06321}, archivePrefix={arXiv},
  note={venue not stated on arXiv}}
@inproceedings{petsiuk2018rise,
  title={{RISE}: Randomized Input Sampling for Explanation of Black-box Models},
  author={Petsiuk, Vitali and Das, Abir and Saenko, Kate},
  booktitle={British Machine Vision Conference}, year={2018}, eprint={1806.07421}, archivePrefix={arXiv}, note={venue not stated on arXiv}}
@article{bluecher2024decoupling,
  title={Decoupling Pixel Flipping and Occlusion Strategy for Consistent {XAI} Benchmarks},
  author={Bl{\"u}cher, Stefan and Vielhaben, Johanna and Strodthoff, Nils},
  journal={Transactions on Machine Learning Research}, year={2024}, eprint={2401.06654}, archivePrefix={arXiv}}
@article{hama2023deletion,
  title={Deletion and Insertion Tests in Regression Models},
  author={Hama, Naofumi and Mase, Masayoshi and Owen, Art B.},
  journal={Journal of Machine Learning Research}, year={2023}, eprint={2205.12423}, archivePrefix={arXiv}, note={venue not stated on arXiv}}
@inproceedings{tomsett2020sanity,
  title={Sanity Checks for Saliency Metrics},
  author={Tomsett, Richard and Harborne, Dan and Chakraborty, Supriyo and Gurram, Prudhvi and Preece, Alun},
  booktitle={AAAI Conference on Artificial Intelligence}, year={2020}, eprint={1912.01451}, archivePrefix={arXiv}}
@inproceedings{rong2022consistent,
  title={A Consistent and Efficient Evaluation Strategy for Attribution Methods},
  author={Rong, Yao and Leemann, Tobias and Borisov, Vadim and Kasneci, Gjergji and Kasneci, Enkelejda},
  booktitle={International Conference on Machine Learning}, year={2022}, eprint={2202.00449}, archivePrefix={arXiv}}
@inproceedings{edin2025normalized,
  title={Normalized {AOPC}: Fixing Misleading Faithfulness Metrics for Feature Attribution Explainability},
  author={Edin, Joakim and Motzfeldt, Andreas Geert and Christensen, Casper L. and Ruotsalo, Tuukka and Maal{\o}e, Lars and Maistro, Maria},
  booktitle={Proceedings of the Annual Meeting of the Association for Computational Linguistics}, year={2025}, eprint={2408.08137}, archivePrefix={arXiv}}
@inproceedings{chan2022comparative,
  title={A Comparative Study of Faithfulness Metrics for Model Interpretability Methods},
  author={Chan, Chun Sik and Kong, Huanqi and Liang, Guanqing},
  booktitle={Proceedings of the Annual Meeting of the Association for Computational Linguistics}, year={2022}, eprint={2204.05514}, archivePrefix={arXiv}}
@inproceedings{carton2020evaluating,
  title={Evaluating and Characterizing Human Rationales},
  author={Carton, Samuel and Rathore, Anirudh and Tan, Chenhao},
  booktitle={Conference on Empirical Methods in Natural Language Processing}, year={2020}, eprint={2010.04736}, archivePrefix={arXiv}}
@inproceedings{canby2025reliable,
  title={How Reliable are Causal Probing Interventions?},
  author={Canby, Marc and Davies, Adam and Rastogi, Chirag and Hockenmaier, Julia},
  booktitle={Proceedings of IJCNLP-AACL}, year={2025}, eprint={2408.15510}, archivePrefix={arXiv}}
@misc{long2025triangulation,
  title={Triangulation as an Acceptance Rule for Multilingual Mechanistic Interpretability},
  author={Long, Yanan}, note={NeurIPS 2025 Workshop}, year={2025}, eprint={2512.24842}, archivePrefix={arXiv}}
@misc{li2026causal,
  title={Causal Localization of Evidence Effects in Transformers},
  author={Li, Jipeng and Khargonekar, Pramod and Shen, Yanning}, year={2026}, eprint={2610.36524}, archivePrefix={arXiv}}
@misc{xu2026understanding,
  title={Understanding {MoE} Decisions Beyond Gradients},
  author={Xu, Zhen and Zhang, Zitao and Zhao, Kevin and Liu, Xuefeng}, year={2026}, eprint={2611.26075}, archivePrefix={arXiv}}
@misc{nguyen2026attribution,
  title={The Attribution Contract for Generative Language Models},
  author={Nguyen, Giang}, year={2026}, eprint={2605.23080}, archivePrefix={arXiv}}
@misc{engmann2026observation,
  title={From Observation to Intervention: A Causal Audit of Expert Importance in Mixture-of-Experts Models},
  author={Engmann, Leonard and Medeiros Adriano, Christian and Giese, Holger},
  note={ICML 2026 Workshop on Philosophy of Science Meets Machine Learning}, year={2026}, eprint={2606.10703}, archivePrefix={arXiv}}
@misc{li2026sparse,
  title={Sparse Autoencoder Attribution Graphs Are Decided at the Margin},
  author={Li, Karl}, year={2026}, eprint={2611.00606}, archivePrefix={arXiv}}
@inproceedings{herbst2026expert,
  title={The Expert Strikes Back: Interpreting Mixture-of-Experts Language Models at Expert Level},
  author={Herbst, Jeremy and Wermter, Stefan and Lee, Jae Hee},
  booktitle={International Conference on Machine Learning}, year={2026}, eprint={2604.02178}, archivePrefix={arXiv}}
@misc{salomone2026modular,
  title={How Modular Is a Frontier Mixture-of-Experts? A Pre-registered Causal Test in Which Apparent Expert Modularity Mostly Dissolves},
  author={Salomone, Tony and Gandhi, Deep and Asaria, Ali}, year={2026}, eprint={2606.25092}, archivePrefix={arXiv}}
@inproceedings{li2025decoding,
  title={Decoding Knowledge Attribution in Mixture-of-Experts: A Framework of Basic-Refinement Collaboration and Efficiency Analysis},
  author={Li, Junzhuo and Wang, Bo and Zhou, Xiuze and Jiang, Peijie and Liu, Jia and Hu, Xuming},
  booktitle={Proceedings of the Annual Meeting of the Association for Computational Linguistics}, year={2025}, eprint={2505.24593}, archivePrefix={arXiv}}
```

## 9. Gaps

In the literature (open questions our paper can address):
- No circuit-evaluation study on any MoE model; no treatment of what "the rest of the model" means when most experts are not
  routed, of routing changes under mean ablation, or of an MoE size denominator (sections 2.1, 4).
- No validated combined circuit score: SRG's robustness to the occlusion baseline (Bluecher et al.) and the harmonic-mean
  reliability (Canby et al.) come from other fields; the bottleneck score (Vaidyanathan et al.) is a discovery objective, not an
  evaluation. Whether a keep-remove gap is more stable across mean / zero / resample baselines for circuits is untested.
- No paper reports one unit's swap / keep / remove profile; the "dominant but redundant cut point" is predicted (H&N, Chen et
  al., Li & Janson) but not shown elsewhere.

In our own evaluation (checks before the paper; CPU unless noted):
- Confirm rescue = disruption on the symmetric SVA pair sets from the stored curves (plan A1); if they differ, find out why
  (pairs not fully symmetric, per-direction normalisation).
- Log route switches during the keep runs (how often the router changes its top-k when most experts sit at the mean), the
  likeliest untested cause of the Mixtral-8x22B keep collapse (GPU, small).
- MIB-comparable swap-keep test ("run A, every unit outside C from B" = complement disruption) at a few K (GPU, small), so our
  numbers can be set next to MIB's CPR / CMD.
- Random-set reference as a formal test (Shi et al.'s binomial sufficiency / partial-necessity tests) on the existing matched
  random sets.
- Per-pair vs ratio-of-means normalisation and capping: state both, check that method rankings do not change (Wu, Tonin, Cevher
  2026 on small denominators).
- Task specificity (Net-style) is computable from the 16-task expert map without new GPU work.
- Edge-level evaluation is absent; node-level keep numbers may be inflated relative to edge level (Bayat Makou et al.).
- Error reproduction (agreement on the pairs the model gets wrong; Zhang et al. 2026) is untested.

Unverified items in this review:
- Causal scrubbing appendix post (the detailed argument against mean ablation) and the attribution-graph paper's pruning
  appendix were not read.
- MIB main-text Table 2 (CMD) could not be mapped to columns from the HTML extraction; only Table 14 IOI / GPT-2 numbers are used.
- Venues not printed on arXiv: Wang et al. (ICLR 2023), Li & Janson (NeurIPS 2024), Samek et al. (TNNLS), Petsiuk et al. (BMVC
  2018), Hama et al. (JMLR).
- Most 2026 entries are [abstract] only; numbers quoted from them are abstract numbers.
- Leads listed by the discovery search but not opened (no arXiv ID found): "Float32-Induced Distortion in Activation Patching:
  Precision Floors and Displacement-Dependent Endpoint-Curvature Error" (possibly relevant to our bf16 noise floors), "IPE:
  Isolating Path Effects for Improving Latent Circuit Identification", "Causal Promises but Correlational Delivers", "Ablation-
  Reversible Heads Don't Transfer", "The Trace Is Not the State". Raw citing-paper lists:
  `/tmp/claude-1000/-home-ubuntu-MOE/61769e71-ece8-4768-95a4-78ce5a685d2a/scratchpad/lit/all_citing.json` (scratchpad, may be cleared).
- Correction to the Phase 10 seed scan found by the discovery search: arXiv 2610.24521 is "Comparing Sparsified MLPs and
  Transcoders: Many Transcoder Features Are Neurons in Disguise" (Shabalin and Piotrowski); the seed scan's description of it as
  RelP neuron graphs on Gemma 4 should be re-checked by the owner of that topic (only the abstract was seen here).
