# Phase 10 plan: from the team meeting of the week of 2026-11-23 to a paper (attribution methods on MoE language models)

**Status: PLAN ONLY (written 2026-11-23). Nothing run, nothing committed. No GPU job starts before the user approves a tier of
section 8.** Builds on Phase 7 (`results/sections/relp_moe_sva.md`), Phase 8 (`results/sections/relp_moe_p8.md`), Phase 9
(`results/sections/relp_moe_p9.md`), the method-comparison figures of 2026-11-23 (`results/tables/relp_moe_p9_cmp.md`,
`results/figures/relp_moe_p9_cmp_*.png`) and the cross-check against the authors' code (`docs/relp_transluce_check.md`).
Log tag `[relp-p10]`. Status legend: [ ] not started, [~] running, [x] done.

**Decisions recorded (user, 2026-11-23):** the team inclines to follow **Sarah's storyline** for the paper; target venues
**ICML / COLM** (dates in section 9).

Work-item prefixes used below: **L** = literature research, **A** = analysis of results already on disk (CPU only),
**X** = new experiment (GPU), **D** = decision for the user.

## 1. Meeting notes (verbatim, from the user)

- Explanation for why rescue / faithfulness n completeness are very different
- Why IG models the joint effect better than activation patching? What is the take away from this
- Quantify trade offs between methods on MOEs - same trends as on dense or not - half rule does/doesnt make sense for MOE
- More tasks other than SVA
- Granularity - average across tokens or not
- Circuit sparsity perspective: having the x axis showing a percentage of all instead of count
- Add llama to our experiment
- Do the experiment on other than SVA tasks - rule out the possibilities that there a bug in our experiment, especially on that
  expert in Mistral that alone restore >90% anomaly
- Interpolating the input / interpolating the activation at a position - what is the best practice for IG? What do other works do?
  Are they proposed by different papers? EAP-IG?
- Look into why Arora picked interpolating the activations at different positions instead of input
- If the results on finding the strong early expert in mixtral which strangely restore >90% on its own were replicated by others? -
  need to do comprehensive literature research on this
- Confounder: the Mixtral 8x7B has only two experts activated in each layer (partially ruled out by the scaled up 22B but needs more
  experiments)

Paper storyline:
Applying RelP to MOE -> half rule sth doesn't work on MOE (for specific reasons) -> counter those case by providing methods to
mitigate the issue in different scenarios

- If we apply RelP to MOE: people would assume it would do great on MOE
- We look at more metrics/tasks/model families than other people have looked into
- Efficiency advantage with RelP
- Can we tell the exact reason why RelP doesn't work on MOE in some cases
- A fix to RelP to solve this -> our fix is doing as good as IG / other methods

Difference in metrics (rescue/completeness/faithfulness)
- come up with a combined metric of the three
- why different methods see different results on them
- Is the circuit we are discovering doing xxx
- They are measuring different capabilities

Sarah's storyline:
Test SOTA on MOEs (some methods cannot apply at this granularity), what happens when they are applied to MOEs - router expert
specialization - why we care about rescue/completeness/faithfulness
- If our findings align with what we know about MOEs
- On zero baseline without counterfactuals? -> like Arora paper
- Check expert routing papers on what behaviors they are studying -> causal effects

## 2. The notes in six themes

1. **Metrics.** Why rescue, faithfulness and completeness disagree; what each one measures ("different capabilities"); whether one
   combined number is possible; circuit size as a percentage (sparsity) instead of a count.
2. **Methods.** Why IG beats one-at-a-time activation patching at selecting sets ("joint effect") and what follows from it; IG over the
   inputs vs IG over the activations (who proposed which, best practice, why Arora et al. chose the activations); cost-quality
   trade-offs on MoE vs dense; whether RelP's half rule makes sense for an MoE; a fix for RelP that matches IG.
3. **Scope.** More tasks than SVA (with all metrics), more model families (Llama; another MoE), a zero baseline without counterfactual
   pairs as in Arora et al.
4. **Validity.** Rule out a bug behind the single Mixtral-8x7B layer-0 expert that restores > 90 % alone ("Mistral" in the notes =
   Mixtral, as in Phase 7); check whether others have reported it; the top-2 confounder.
5. **Granularity.** What the unit of a MoE circuit is: expert at one token position, expert over all positions, neuron (and whether
   scores are averaged over tokens). Reading to confirm with the team: the note may also mean averaging scores over examples per
   position, as the authors' code does.
6. **Storyline.** Two candidates. First: RelP on MoE -> where a rule fails and why -> a fix as good as IG. Sarah's (chosen): test the
   state-of-the-art attribution methods on MoEs, show what the router and expert specialisation do to them, explain why the three
   metrics matter, and check the findings against what the MoE literature knows from routing statistics.

## 3. Each note: what we already have, what is missing, which work item

| # | note | already on disk | missing | items |
|---|---|---|---|---|
| N1 | why rescue vs faithfulness / completeness differ | SVA held-out add-back has all four interventions for every ranking and all six models (`p9_addback`: denoise = rescue, noise = disruption, keep = faithfulness, remove = completeness). Example K = 20, Qwen3: IG rescue 0.96, faithfulness 0.36-0.46. Dense Qwen3-4B, exact top-1 unit (layer-0 MLP at the changed word): restores 0.97-0.99 when swapped in, but mean-ablating it leaves 0.62-0.95 and keeping it alone gives 0.01-0.04 (`relp_transluce_check.md` 2d.3); kept together with the late writers the early units do raise faithfulness (2d.5: about 40 early + 160 late neurons beat 200 late ones) | the same single-unit anatomy for the MoE models; a statement of what differs (reference state: twin sentence vs mean; direction: keep vs remove; what counts as "everything else"); why MoE faithfulness at K = 20 is so low (Mixtral-8x22B 0.01-0.03); keep / remove do not exist for any task other than SVA | A1, A3, X1, L5 |
| N2 | why IG captures joint effects better than single patches; take-away | Mixtral-8x22B: whole layer 0 = 4.7-9.1 logits, best single expert <= 1.35; Qwen3: best single early expert = 1 % of the whole layer; IG ranks an early unit 1st-2nd, exact and RelP 26th-31st; held-out rescue K = 20 IG 0.96 / 0.99 vs exact 0.79 / 0.66 (Qwen3 / 8x22B). The margin is a step along the input path (81-92 % of the change in the steepest 1/8), so endpoint gradients are near 0 (path-step check) | a direct test: IG scores vs a set-level reference (Shapley values or all subsets) at the early site; a precise statement that IG approximates a share of the joint move from B to A while a single patch measures one corner | X8, A1, L1 |
| N3 | trade-offs on MoE vs dense; half rule on MoE | cost and quality for nine methods x six models on SVA (seconds per task, rescue / faithfulness / completeness at K = 5 / 20 / 50, frontier figures); rule ablations (`p8_rules`: no half rule, no norm / attention / gate rule, plain gradient, three router treatments) for all six models x four SVA tasks and for the step-4 cells; Phase 8 2.5 / 2.9: half rule calibrated for small perturbations, underestimates large writes; single-pass router-aware rules change nothing | one table "rule x model" on selection quality for MoE vs dense; cost in forward-equivalents instead of seconds; method comparison at the neuron level in MoE (only RelP has neuron scores; Arora et al.'s claims are neuron-level) | A4, A5, X6, L2 |
| N4 | more tasks than SVA | 16 tasks x Qwen3 / Mixtral-8x7B / OLMoE (11) / two dense models: RelP, gradient, IG (inputs), exact grid at two role positions, held-out rescue and disruption | faithfulness / completeness on the 12 non-SVA tasks; IG over the activations beyond SVA simple / nounpp | X1, X2 |
| N5 | granularity | units are expert-positions (SVA) or two role positions (other tasks); neurons for RelP | position-free (layer, expert) units: rankings and add-back; decision on the paper's headline unit | A8, X9, D4 |
| N6 | sparsity: x axis in % | counts only (K = 1 ... 1000); Phase 9 4.5 has neuron counts for 50 / 80 % | curves and areas over the fraction of units, with two denominators (all units, active units) | A2 |
| N7 | add Llama | authors' code runs on Llama-3.1-8B (gated; no token on this machine); dense engine supports Qwen3 dense and Mistral; Llama-3.1-8B is the RelP paper's SVA model and an MIB model (5.1a) | which Llama (dense 3.1-8B, or the MoE Llama-4 Scout: 109B, one routed expert + a shared one); access; engine family | D1, X5 |
| N8 | rule out a bug behind Mixtral L0E002 (> 90 % alone) | forward bit-identical to HF; the older engine agrees on CounterFact at the final position (whole-layer rescues r 1.000, Phase 8 3.1; this does not cover the layer-0 site); five patch semantics (Phase 8 2.1b); L0E002 is routed for both nouns in 100 % of SVA pairs and its write differs between the two nouns by 41 % of the residual norm (Phase 7); other tasks: CounterFact 0.41 logits (48 % of pairs), two-hop 1.14, binding / entity -> attribute 0.47-0.56 of the difference; dense analogue: Qwen3-4B layer-0 MLP restores 10.4 of 10.5 logits | a replication of the single-expert patch outside our engines (plain transformers hooks); E002's share of the layer-0 A-B difference next to the embedding, attention and the co-routed expert; generality over other token swaps; corpus routing of E002 by token type | X3, A6, A7, L4 |
| N9 | IG inputs vs activations: best practice, provenance | Phase 9 plan section 4 (Marks et al. = activations, 10 steps; Hanna et al. = inputs; MIB compares both, inputs best); our runs: inputs on everything, activations on SVA simple / nounpp with 5 steps (Qwen3, Mixtral) and four tasks in OLMoE | a sourced literature answer; IG over the activations on rc / within_rc, a step-convergence check, and the dense models | L1, X2 |
| N10 | why Arora et al. chose the activations | their paper section 4 says "IG-activations"; their inputs implementation exists but the SVA run is commented out; in their locked environment the IG baseline does not interpolate (= plain gradient; `relp_transluce_check.md` 2d.1). With the interpolation applied (Qwen3-4B, their evaluation code, 2026-11-23, 2d.5) their IG over the activations beats RelP on their own faithfulness test at K = 50 / 100 / 200 (0.26 / 0.53 / 0.98 vs 0.07 / 0.14 / 0.69, 4 / 4 tasks), ties from K = 500, and is worse on completeness only at K = 5-10 | their stated reason, if any; a test of their inputs function; the same check on their own model (Llama-3.1-8B) before anything is claimed about the paper's "RelP > IG" | L1, X5, D6 |
| N11 | was the strong early Mixtral expert reported by others | seed scan (5.1c): no report of it; the literature's dominant Mixtral expert is layer 1 expert 3 (first-token sink), a different site; token-identity routing in early layers is reported from routing statistics only | the full search; whether layer 1 expert 3 shows in our data (BOS position, Direction 3 runs) | L4, A7 |
| N12 | top-2 confounder | Mixtral-8x22B (also 8 experts, top-2) spreads the early site over a fixed expert plus a number-dependent second slot, so top-2 alone does not produce a single dominant expert; OLMoE (top-8 of 64) has no early site; Qwen3 (top-8 of 128) has one, carried by routing | a statistic that separates "few active experts" from "same routing in both sentences"; a third top-2 (or top-1 / top-4) model of another family | A6, X4, D2 |
| N13 | storyline 1: exact reason RelP fails, a fix as good as IG | Phase 8 2.8 decomposition (Qwen3: later routing; Mixtral: expert nonlinearity + half rule), Phase 9 2.1 (the miss is not MoE-specific: dense Qwen3-4B 3 %); RelP rules + input interpolation ("RelP, 8-step path") is the best ranking on faithfulness in four of six models at K = 20 (Mixtral-8x7B 0.15, OLMoE 0.75, Qwen3-4B 0.82, Mistral-7B 0.73) and best or within 0.01 of the best at K = 50 in the four MoE models | fewer steps (2 / 4), cost frontier, non-SVA tasks for the hybrid | A4, X10 |
| N14 | combined metric | areas under the rescue curve (Phase 9 1.4) | candidates computed on all four interventions; choice | A3, L5, D3 |
| N15 | "is the circuit doing xxx" / different capabilities | expert map with task families, negative writers, token-type layer-0 experts (Phase 9 4.3) | per-metric reading of what a selected set does (carries the contrast vs carries the behaviour vs is irreplaceable) | A1 |
| N16 | Sarah: test SOTA on MoEs; some methods do not apply at this granularity | activation patching, Lu's order, attribution patching (plain gradient), RelP, IG inputs (two forms), IG activations, RelP + interpolation, nominate-then-patch | the method list a reviewer expects (AtP*, edge-level EAP / EAP-IG, dictionary-based attribution graphs) and a table of which apply at expert / neuron level and why not | L7, A4 |
| N17 | Sarah: do findings agree with what is known about MoEs | seed list in 5.1c (token-ID / syntactic routing in early layers, domain and vocabulary specialisation, sparser routing -> more specific neurons, Mixtral robust to blocking experts); our matching results: layer-0 token-type experts, more task-specific MoE neurons, small knockout effects in Mixtral | literature table (behaviour studied, observational or causal) and tests against our data: does routing frequency predict causal effect | L3, A9 |
| N18 | Sarah: zero baseline without counterfactuals, as in Arora et al. | Phase 7 protocol runs with zero and mean baselines exist for all six models on SVA (`score_zero`, `score_mean`, held-out validation / test) | the comparison with the paired results; single-prompt attribution on behaviours that have no natural twin | A10, X7 |
| N19 | Sarah: behaviours studied by routing papers -> causal effects | CodeFact (Direction 4), corpus routing statistics for Mixtral (Direction 3) | behaviours chosen from the literature (domain, language, token type, syntax) run with our tools | L3, X7 |

## 4. The paper under Sarah's storyline

### 4.1 Pitch (draft)

Circuit-discovery methods were developed and benchmarked on dense transformers. Sparse MoE models add a router: a discrete, input-dependent
choice of which MLPs run. We test the current attribution methods at the granularity an MoE offers (expert, expert at a position,
neuron inside an expert) on four MoE models of three families and their dense relatives, on up to 16 tasks, under three evaluation
tests. We report where the dense-model ranking of methods carries over, where the router breaks an assumption, why the evaluation
tests disagree, and whether the causally important experts are the ones routing statistics would name.

### 4.2 Research questions, evidence, gaps

| question | claims we can already support | what the paper still needs |
|---|---|---|
| **Q1 Transfer.** Do the methods select causally important MoE units, at what cost, and do the trends match dense models? | late final-token experts: every method agrees with exhaustive patching (last-8-layer Pearson 0.96-0.997); RelP = cheapest; IG over the inputs = best selector on rescue in every model (SVA, K = 20: 0.94-0.99) and ahead of RelP in 24 of 31 non-SVA cells (behind in 3); Lu's layer-first order is the weakest effect-based ranking; exhaustive single patches are not a gold standard (bf16 noise floor, distributed early effects) | all three tests on all tasks (X1); IG over the activations with full coverage (X2); neuron-level comparison in MoE (X6); Llama (X5); cost in forward-equivalents and the applicability table (A4, L7) |
| **Q2 The router.** What does routing do to attribution? | freezing the router hides effects that travel through later expert choice (Qwen3 early site: later top-k switches 60-87 % + weights 7-28 %; CounterFact 61 %, two-hop 36 %); the swap at a MoE site is ambiguous (five semantics, conclusions stable); routing near-ties triple the bf16 noise of single patches (fp32: gone); the early miss itself is shared with dense models (linearisation), so only the routing channel is MoE-specific | rule table incl. the half rule per model family (A5); routing agreement at the early site vs concentration across models (A6); another family for the top-k axis (X4); corrected route-switch statistic (A11) |
| **Q3 The tests.** Why do rescue, faithfulness and completeness disagree, and which supports which claim? | SVA, six models: IG wins rescue; RelP rules + interpolation is the best ranking on faithfulness in four of six at K = 20; completeness orders the methods differently again (Qwen3: single-point RelP / exact leave 0.27, IG 0.33-0.45; Mixtral-8x7B and the dense models: the path methods leave less); dense single-unit anatomy: an early unit can be dominant in the swap and redundant under mean ablation | anatomy for MoE units and the 2 x 2 reading (A1); sparsity axis (A2); combined score (A3); non-SVA tasks (X1); joint-effect reference (X8); literature on sufficiency / necessity and baselines (L5) |
| **Q4 MoE knowledge.** Do causal findings match what routing statistics suggest? | layer-0 experts specialise by token type (Mixtral L0E002 = the SVA subject nouns; 8x22B E7 + a number-dependent slot); late experts by task family; a family of late experts writes against the answer in retrieval tasks; MoE circuits use more neurons than dense ones but more task-specific ones (Jaccard 0.010-0.017 vs 0.027-0.041) | literature table (L3, L4); routing frequency vs causal effect (A9); L0E002 replication and dossier (X3, A7); position-free experts (A8, X9); behaviours from the routing literature without counterfactuals (X7) |

### 4.3 Where the first storyline goes

It becomes one section of Q2 / Q3 rather than the frame: "what RelP misses and what repairs it". Two facts limit it as a frame.
(1) The early-site miss is not MoE-specific (dense Qwen3-4B: RelP gives the layer-0 site 3 %), and Phase 8 found single-pass
router-aware rules change nothing, so "the half rule fails on MoE" is not what the data say; the MoE-specific part is the routing
channel. (2) The repair is interpolation, i.e. IG over the inputs (Hanna et al.'s method), or RelP's rules on the same path; neither
is a new method. What can be claimed: RelP + interpolation is the best ranking under the mean-ablation tests in most models, IG over
the inputs under the swap test, and the cost of both.

### 4.4 Risks to settle early

- Novelty: the seed scan (5.1c) found two preprints from the last five weeks close to single findings of ours (Xu et al.: expert
  replacement switches later routing, which gradients miss; Shabalin and Piotrowski: RelP neuron graphs on an MoE) and earlier ones on
  IG with frozen routing (Nguyen), routing statistics vs causal importance (Engmann et al.) and neuron specificity in MoEs (Herbst et
  al.). None compares attribution methods against exhaustive expert patching across models, tasks and tests. This favours Sarah's
  storyline (the comparison is the contribution; the routing channel becomes one finding that must be positioned against Xu et al.) and
  it favours speed. Reading these five in full is the first literature task.
- "Bug or finding" for Mixtral L0E002: needs the outside-engine replication (X3) before it appears in a figure.
- The authors' released code has two defects we found (no causal mask in the RelP replacement model; an IG baseline that does not
  interpolate). On Qwen3-4B the corrected IG over the activations beats RelP on the authors' own faithfulness test, so the RelP paper's
  node-level "RelP > IG" may not hold. This is so far one dense model that is not theirs, in their locked environment: it needs
  Llama-3.1-8B (X5) and the transformers / nnsight versions their published numbers used before it is stated anywhere. Any comparison
  with their numbers must say which version is compared (D6).
- Three tests on 16 tasks need a mean baseline for variable-length prompts; its definition changes faithfulness (design in X1).

## 5. Literature research (L)

Deliverable: `docs/relp_moe_literature_review.md` (scan -> review, as in Phase 6), every claim checked against the source, with a
related-work table and BibTeX keys. A seed scan was run on 2026-11-23; its findings are in section 5.1 and are marked as checked or
unchecked there.

| item | question | used by |
|---|---|---|
| L1 | IG variants in circuit discovery: who proposed interpolating the inputs, who the activations, what MIB and later work conclude, step counts, baselines; Arora et al.'s stated reason for IG over the activations; clean vs corrupted endpoint conventions | N2, N9, N10 |
| L2 | RelP and LRP rules: origin of the half rule, rules for products and gates, any treatment of routing / discrete selection, published failure analyses | N3, N13 |
| L3 | Expert specialisation and routing in MoE LLMs: per paper the model, the behaviour, observational or causal evidence; behaviours we can test causally | N17, N19 |
| L4 | Early-layer experts keyed to token identity; any report of one dominant Mixtral expert; dense analogue (first MLP as extended embedding / detokenisation) | N8, N11 |
| L5 | Evaluation of circuits: faithfulness / completeness / minimality, sufficiency vs necessity, denoising vs noising, ablation baselines, MIB's integrated scores, proposals for a combined score; how circuit size is reported | N1, N6, N14 |
| L6 | Novelty check: attribution, circuit discovery, attribution graphs or dictionaries on MoE LLMs; work citing Lu et al. 2606.03780 | 4.4 |
| L7 | Method benchmarks with cost (attribution patching, AtP*, EAP, EAP-IG, RelP, newer); which methods a reviewer expects | N16 |
| L8 | Venue rules: deadlines, page limits, reproducibility and LLM-use policies | section 9 |

### 5.1 Seed scan (2026-11-23)

Three background scans (web search by sub-agents). [V] = the scan opened the source; [U] = from memory or a search snippet only.
Everything here is to be re-checked against the papers in the full review before it is cited.

**(a) IG variants (answers N9, N10; items L1, L7)**

- **Two different papers, named by a third.** Interpolating the INPUT embeddings = EAP-IG, Hanna, Pezzelle, Belinkov 2024 (arXiv
  2403.17806, COLM 2024): m = 5 steps ("even m = 3 would suffice"), cost about 5x one attribution pass, motivated by the zero gradient at
  the clean input [V]. Interpolating a node's OWN activation = Marks et al., Sparse Feature Circuits (arXiv 2403.19647, ICLR 2025), eq. 4,
  N = 10, cost linear in N and in depth; their stated reason (Appendix H): attribution patching underestimates the layer-0 MLP and the
  early residual stream, and IG improves this [V]. The names "EAP-IG-inputs" (O(Z) passes) and "EAP-IG-activations" (O(Z x L)), Z = 5,
  come from MIB, Mueller et al. 2025 (arXiv 2504.13151, ICML 2025) [V].
- **Which is better.** Hanna et al. Appendix D: the activations variant "achieves performance similar" but is slower [V]. MIB:
  EAP-IG-inputs is best on average on both of its scores; exception: on the ground-truth InterpBench model the activations variant has
  AUROC 0.81 vs 0.71; exact activation patching "does not always perform best"; counterfactual ablations beat mean and optimal ablations;
  node circuits do worse than edge circuits; all MIB models are dense (GPT-2 Small, Qwen-2.5 0.5B, Gemma-2 2B, Llama-3.1 8B) [V]. No
  2025-2026 paper was found that explains WHY input interpolation selects better; our account (the path moves every unit jointly, see N2)
  is not in the literature the scan found.
- **Why Arora et al. used the activations.** "Language Model Circuits Are Sparse in the Neuron Basis" (Arora, Wu, Steinhardt,
  Schwettmann; arXiv 2601.22594 v2; ICML spotlight) says "We specifically use IG-activations, proposed in Marks et al." with 10 backward
  passes, and gives no further reason; the SVA benchmark, the metrics and the SAE baseline are all taken from Marks et al. (the scan's
  inference). IG over the inputs appears there only for EDGES (section 5.4; Appendix C on MIB with Llama-3.1: average distance RelP
  0.08, EAP 0.08, EAP-IG-inputs 0.10, EAP-IG-activations ~0.16; mixed per task). **The paper never tests IG over the inputs for neuron
  selection**, so Phase 9's "IG over the inputs beats RelP" does not contradict its text [V].
- **Naming for our two forms.** Arora et al. Appendix A: conductance (Dhamdhere, Sundararajan, Yan 2018, arXiv 1805.12233) is "arguably
  the most principled application of IG to internals"; EAP-IG-inputs is "nearly identical" with the gradient averaged first and
  multiplied by the total difference [V]. So our "path-integral form" (increments times the gradient along the path) is conductance and
  our "standard form" is EAP-IG-inputs. Use these names in the paper.
- **Their models and tasks:** Llama-3.1-8B base (SVA: simple / rc / within_rc / nounpp, 300 train + 40 held-out pairs), Llama-3.1-8B
  Instruct (state-capital case study, 50 questions), Gemma-2 2B / 9B (appendix); faithfulness = E[m(C) - m(empty)] / E[m(M) - m(empty)]
  with mean ablation; circuit size as a count of nodes set by an attribution threshold [V]. -> "add Llama" most plausibly means
  Llama-3.1-8B (also an MIB model).
- **Other methods a reviewer may expect:** AtP* (Kramar, Lieberum, Shah, Nanda 2024, arXiv 2403.00745: a fix for attention saturation
  plus GradDrop, Pythia up to 12B) [V]; EAP-GP (arXiv 2502.06852, adaptive path) [V abstract]; "Correcting Attribution Patching with a
  Few Exact Measurements" (arXiv 2610.27393) [V abstract], close to our nominate-then-patch; Meloux, Portet, Peyrard 2025 (arXiv
  2510.00845): the EAP variants "are not converging on the same circuit" [V].
- **Closest prior work on IG in an MoE:** Nguyen, "The Attribution Contract for Generative Language Models" (arXiv 2605.23080): on OLMoE
  IG's completeness fails when top-k routing is recomputed along the path (median residual 56 % / 121 % / 47 % at 20 / 50 / 200 steps)
  and improves with frozen routing (37 % at 50 steps, 17 % at 200) [V]. Relevant to our frozen-router path; read first in L1.

**(b) RelP and the half rule (items L2; N3, N13)**

- RelP: Jafari, Eberle, Khakzar, Nanda 2025 (arXiv 2508.21258): LN rule (denominator constant), identity rule for GELU / SiLU, half
  rule for multiplicative gates (used for Qwen2 and Gemma-2 only), attention rule listed but not used; 2 forward + 1 backward; stated
  limits: model-specific rule choice, weaker on attention outputs, lowest agreement on Qwen2-7B [V]. Arora et al.'s version freezes the
  RMSNorm denominator, the SiLU sigmoid and the attention pattern and halves the gradient through the gated-MLP product; their
  completeness axiom holds only with the half rule [V].
- **Origin of the half rule:** "LRP-half" (equal split between gate and signal), credited to Arjona-Medina et al. 2018 in Arras et al.
  2019 (arXiv 1904.11829); AttnLRP (Achtibat et al. 2024, arXiv 2402.05602) derives the same 1 / N split for an N-factor product as its
  "uniform rule" [V]. **Published evidence against it for gates:** Arras et al. 2019 find LRP-half far worse than "LRP-all" (all
  relevance to the signal, none to the gate) on LSTM gates (toy addition: correlation 29-51 % vs 99.9 %) [V]. Our MoE port already
  treats the routing weight x expert output product as "all to the signal" (frozen routing weights) and uses the half rule only inside
  the expert's gate x up product; A5 should report both products in these terms.
- **MoE:** AttnLRP names MoE routing as a challenge and evaluates Mixtral-8x7B (input-token attribution, 4-bit weights) without a
  router-specific rule or a treatment of top-k [V]. No published failure analysis of RelP was found. Unchecked leads: "RouterInterp"
  (arXiv 2610.11775) [U]; "Understanding Cross-layer Contributions to MoE Routing" (ICLR 2026) [U].
- **Cost benchmarks:** MIB is the only benchmark with cost classes (EAP O(1), EAP-IG-inputs O(Z), EAP-IG-activations O(Z x L), exact
  patching O(edges)) and has no MoE model; no leaderboard puts RelP, AtP*, EAP-IG and exact patching on one cost axis [V for MIB].

**(c) MoE interpretability (items L3, L4, L6; N8, N11, N12, N17, N19)**

Marks here: [V] = the scan read the paper's HTML, [abs] = abstract page only, [U] = snippet or memory. Many items are 2026 preprints
that none of us has read; the full review opens each one.

- **Novelty (L6): the systematic comparison is still open, but single findings of ours now have neighbours.** The scan found no
  attribution patching, EAP / EAP-IG or path patching at expert level on any MoE, and no comparison of a gradient method with exhaustive
  expert patching. Closest work, to be read in full FIRST:
  - Xu et al., 2026-11-19, "Understanding MoE Decisions Beyond Gradients" (arXiv 2611.26075) [abs]: Qwen3.6, Gemma 4; replacing one expert
    switches later expert selections, which derivatives miss; a routing-aware predictor. **Overlaps our later-routing result (Phase 8
    2.8-2.9).**
  - Shabalin and Piotrowski, 2026-10 (arXiv 2610.24521, Appendix N) [V]: RelP neuron attribution graphs on Gemma 4 26B-A4B (23 prompts);
    the top routed expert takes most of a layer's routed influence; called preliminary by its authors. **RelP on an MoE exists.**
  - Nguyen 2026 (arXiv 2605.23080) [V]: IG over the inputs on OLMoE, frozen vs recomputed top-k (section a). **Overlaps our frozen-router path.**
  - Engmann et al. 2026 (arXiv 2606.10703) [abs]: OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite: no routing statistic predicts causal expert
    importance. **Overlaps A9.**
  - Herbst, Wermter, Lee 2026 (ICML; "The Expert Strikes Back", arXiv 2604.02178) [V]: six MoE models incl. Qwen3-30B-A3B, OLMoE,
    Mixtral-8x7B (8-bit): neurons get less polysemantic as routing gets sparser; early-layer experts are morphological; causal evidence =
    direct logit attribution only. **Agrees with Phase 9 4.5 (MoE top neurons more task-specific).**
  - Lu et al. 2606.03780 is now an EMNLP 2026 paper; one citing paper, "RouteVerify" (Du et al., arXiv 2611.25780) [abs].
- **What the routing literature studies (L3), mostly from routing statistics:** Mixtral paper (arXiv 2401.04088): no topic
  specialisation, "structured syntactic behavior", first- / last-layer states "very correlated" with the input / output embeddings [V];
  OpenMoE (arXiv 2402.01739): routing follows token ID ("context-independent specialization"), fixed early in training [V]; OLMoE (arXiv
  2409.02060): router saturation, domain and vocabulary specialisation [V]; Lo et al. 2024 (arXiv 2406.18219): Mixtral's chosen experts
  have the highest output norms [V]; Olson et al. 2025 (arXiv 2502.10928): word-sense routing, middle layers [V]; RouterInterp (arXiv
  2610.11775): SAE features explain routing better than token lookups [V]; language-specific routing (arXiv 2510.04694) [abs]. Causal
  work: SteerMoE (Fayyaz et al., ICLR 2026, arXiv 2509.09660; (de)activating experts through router scores; six models incl. Qwen3-30B-A3B,
  OLMoE, Phi-3.5-MoE) [V]; Li et al. 2025 (ACL, arXiv 2505.24593): Mixtral keeps accuracy with its top-10 experts blocked, OLMoE loses
  76 % [V] (compare our knockout results, Direction 9); expert-ablation studies (arXiv 2606.25092, 2603.17102) [abs]. Behaviours to test
  causally in X7: token identity / morphology (early layers), syntax class, domain (code vs prose), language.
- **The Mixtral layer-0 expert (L4): not reported by anyone the scan found.** The dominant Mixtral expert in the literature is a
  different unit: **layer 1, expert 3**, a "super expert" whose output creates the massive activations behind the first-token attention
  sink (Su et al. 2025, arXiv 2507.23279: pruning it takes perplexity 3.84 -> 6.23; also Cui and Yao 2024, arXiv 2403.01851; Zhang et al.
  2024, arXiv 2407.09590) [V]. That is our Direction 3 topic (the `<s>` sink), not the subject-token site. Indirect support for a
  token-identity reading of layer 0: the Mixtral paper and OpenMoE above; Herbst et al. (early experts morphological); dense models: the
  first MLP as an "effective embedding" (McDougall et al. 2023, arXiv 2310.04625) and detokenisation in the first layers (Gurnee et al.
  2023, arXiv 2305.01610 [abs]; others [U]). No paper claims top-2 routing causes large single-expert effects.
- **Open MoE models used by interpretability papers (for D1, D2):**

  | model | total parameters | routed experts / active | note |
  |---|---|---|---|
  | Phi-3.5-MoE | 42B [U] | 16 / 2 | **the only other top-2 model**; used by SteerMoE |
  | gpt-oss-20b / 120b | 21B / 117B [U] | 32 / 4, 128 / 4 | MoE weights reportedly ship quantised (MXFP4) [U]: conflicts with our no-quantisation rule |
  | DeepSeek-V2-Lite | 15.7B | 64 / 6 + 2 shared | no MoE in its first layer (per the OLMoE paper), so no layer-0 experts |
  | Qwen1.5-MoE-A2.7B | 14.3B [U] | 60 / 4 + shared | |
  | Gemma 4 26B-A4B | 26B | 128 / 8 + shared | the model of the two closest preprints |
  | Qwen3.5-35B-A3B | 35B | 256 / 8 + shared | |
  | Llama-4 Scout / Maverick | 109B / 400B | 16 or 128 / 1 + shared | the MoE reading of "add Llama"; top-1 |
  | ERNIE-4.5-21B-A3B, GLM-4.7-Flash | 21B, ~30B [U] | 64 / 6 + 2 shared, 64 / 4 + 1 shared | |

**(d) Evaluation tests and circuit size (item L5; N1, N6, N14, N18)**

- **The three tests are three experiments, and the literature expects them to disagree.** Heimersheim and Nanda 2024 (arXiv
  2404.15255): denoising tests sufficiency, noising tests necessity, they "are not just symmetric mirrors"; in an AND structure noising
  finds every component, in an OR structure denoising does; backups act as OR gates [V]. Chen, Zhu, Yang, Wang 2025 (arXiv 2505.10039,
  NeurIPS 2025): AND / OR / ADDER gates; faithfulness needs all AND and ADDER edges plus one per OR gate, completeness all OR and ADDER
  edges plus one per AND gate [V]. Wang et al. 2023 (IOI, arXiv 2211.00593): "faithfulness alone is not enough"; knocking out the three
  name movers costs 5 % because backups take over [V]. This is the vocabulary for A1: our early site is dominant under the swap and
  redundant (OR-like) under mean ablation.
- **The baseline defines what is tested.** Li and Janson 2024 (arXiv 2409.09951): an ablation effect = deletion + spoofing; counterfactual
  ablation is "only a partial ablation"; rank correlation with it: zero 0.59, mean 0.83, resample 0.83 [V]. Gao et al. 2025 (arXiv
  2511.13653, Appendix E): "mean ablations leads to much more complete circuits than activation patching"; patching misses parts whose
  activations differ across pairs but not within a pair [V]. Miller, Chughtai, Saunders 2024 (arXiv 2407.08734): faithfulness moves with
  mean vs resample ablation, node vs edge, token positions and the order of averaging [V]. Zhang and Nanda 2024 (already our Direction 6).
  So: rescue = sufficiency for the pair-specific signal with the rest of the model running on the twin; mean-baseline faithfulness =
  sufficiency after the task-general machinery is removed too; completeness = necessity, weakened by redundancy. (The scan's synthesis;
  no paper states it for exactly these three.)
- **Definitions used by Arora et al.** Marks et al.'s formulas, mean ablation over a dataset, curves against the node count k, no
  scalar summary; attribution uses the pair, evaluation the mean; **their unpaired variant uses a zero baseline for attribution only**
  (this is the note "zero baseline without counterfactuals") [V].
- **Combined score: none published.** No harmonic-mean or F1-style score of faithfulness and completeness was found. Closest: MIB's two
  areas from one faithfulness curve under counterfactual ablation, CPR = integral of f over k and CMD = integral of |1 - f| over k, with
  k the PROPORTION of edges on the grid 0.001 ... 1 [V]. MIB's Appendix B drops completeness as unreliable ("it is easy to reduce
  performance even without ablating the full circuit") and calls faithfulness "fuzzy and unbound" (CPR values above 2 occur) [V]. Its
  released code integrates over linear k by default, so large circuits dominate the area (the scan's reading of `evaluation.py`).
  Shi et al. 2024 (arXiv 2410.13032) test sufficiency and necessity against random circuits instead [V]. Newer leads: Li and Subramani
  2026 (arXiv 2605.08348, consistency and specificity), Gong et al. 2026 (arXiv 2607.01940, dormant backups), Zhang et al. 2026 (arXiv
  2609.35686), Makou et al. 2026 (arXiv 2606.06267) [V, abstracts only].
- **Circuit size.** MIB normalises by the number of possible edges (a percentage, log-spaced grid from 0.1 % to 100 %; a neuron counts as
  1 / d_model of its node) [V]; Arora et al. and Marks et al. report counts (about 100-200 neurons; edges once as "10 % of the candidate
  edges") [V]; Gao et al. report the size needed for a fixed loss [V]. No paper was found that argues for percentage over count; MIB is
  the precedent for A2.

**(e) Venues (item L8; checked 2026-11-23, recheck before relying on them)**

- **ICML 2027:** abstract 2027-01-14, full paper 2027-01-22 (AoE, no extensions); first-stage rejections 02-23, decisions 05-03; 8 pages
  + unlimited references / appendix; AI disclosure statement; no dual submission [V, icml.cc dates and call pages; the landing page still
  says the call "will be posted soon"].
- **COLM 2027:** not announced. 2026 pattern: abstract 03-26, full paper 03-31, decisions 07-08, 9 pages, no concurrent conference
  review [V].
- Others: ACL 2027 via ARR 2027-01-04 [V]; EMNLP 2027 via ARR about late May (tentative) [U]; NeurIPS 2027 not announced (2026: early
  May) [V for 2026]; TMLR rolling [V].

## 6. Analyses of results already on disk (A, CPU only)

| item | what | inputs | output |
|---|---|---|---|
| A1 | **Anatomy of the three tests.** For every model and ranking, the four curves (rescue, disruption, faithfulness, completeness) side by side; for the top units of each ranking the single-unit value under each test (budget-1 rows); classes: early cut-point units (high rescue, low under mean ablation), late writers (high everywhere), negative writers; the written explanation: reference state (twin vs mean), direction (keep vs remove), what "everything else" contains (all experts incl. unrouted ones, attention untouched), and how many units sit outside a K-unit set in an MoE vs a dense model | `p9_addback/interventions.parquet` (six models x four SVA tasks) | table + figure + report section |
| A2 | **Sparsity axis.** Every add-back curve over the fraction of units instead of K; two denominators: all (layer, position, expert) units and the units routed in the pair; neuron level likewise (all neurons vs neurons of routed experts); MoE vs dense on the same axis; areas over log fraction | same + neuron-level `validation` / `test` | figures `relp_moe_p10_sparsity_*`, table |
| A3 | **Combined score candidates** on the existing SVA curves: (i) area under the keep curve and area between the remove curve and 0, MIB style, per baseline; (ii) harmonic mean of the keep and remove areas; (iii) the 2 x 2 profile as four numbers. Report the rank correlation of methods under each candidate across models; pick one after L5 | A1 / A2 outputs | table, recommendation for D3 |
| A4 | **Trade-off table.** Cost in forward-equivalent passes (and seconds) vs each test's area, MoE vs dense, plus the applicability table (method x granularity: applies / needs what / why not) | `cmp_cost.parquet`, A3 | table + frontier figures redrawn |
| A5 | **Rules.** One table rule x model (six models, four tasks): selection quality (top-K overlap with exact, held-out curves where they exist) without the half rule, without each other rule, plain gradient, three router treatments; answer "does the half rule make sense in an MoE" separately for the SiLU gate product inside an expert and for the routing weight x expert product | `p8_rules` (all six models; step-4 cells `rules`) | table + paragraph |
| A6 | **Early-site concentration vs routing.** Per MoE model and task at the changed token, layers 0-2: share of pairs with the same top-k set in both sentences, effective number of experts (participation ratio of single-expert effects), each expert's share of the layer output and of its A-B difference, vs the number of experts and k. Tests the top-2 confounder with what is on disk | `patch_full`, `routes.pt`, step-4 `patch` | table + figure |
| A7 | **Mixtral L0E002 dossier.** All evidence in one place (verification, old-engine agreement, patch semantics, per-task routing and effects, dense analogues, 8x22B) + what the outside-engine replication (X3) must show; relation to the literature's "super expert" (layer 1 expert 3 at the first token): does it appear in the Direction 3 diagnostics | Phases 7-9, Direction 3 | report section |
| A8 | **Position-free experts.** Re-aggregate every ranking to (layer, expert) by summing over positions; overlap with the expert-position lists; cross-task consistency at both granularities | score files | table |
| A9 | **Routing statistics vs causal effect.** Per model and task: correlation of an expert's routing frequency / mean weight at the role positions with its exact effect; how a routing-only ranking would do (held-out rescue from existing grids, simulated). Position against Engmann et al. (5.1c), who report that no routing statistic predicts causal importance | `routes`, `patch` grids | table + scatter |
| A10 | **No counterfactual.** Compare the zero- and mean-baseline protocol results (Phase 7) with the paired results: list overlap, held-out curves | `score_zero`, `score_mean`, `validation`, `test` | table |
| A11 | **Report hygiene.** Apply the two caveats logged on 2026-11-23 to the Phase 9 report (the early-site share mixes layers: use per-layer / per-unit ratios; the route-switch count includes positions before the patch); then commit Phase 9 and the cross-check if the user agrees (D5) | - | edits |

## 7. New experiments (X, GPU; estimates from Phase 9 timings)

| item | what | cost | tier |
|---|---|---|---|
| X3 | **Outside-engine replication of the Mixtral L0E002 patch.** Plain transformers with hooks (disk offload, as the base reproduction's reference check) on ~20 SVA simple pairs: swap only expert 2's output at layer 0 at the subject token; controls: the co-routed expert, the whole layer-0 MoE output, layer-0 attention, the embedding. Then with our engine: other token swaps (different noun same number, verbs, adjectives, names) to see whether one layer-0 expert is sufficient whenever both tokens share it | ~1 GPU-h + 1-2 h offload wall time | 0 |
| X1 | **All tests on all tasks.** Mean-baseline keep / remove (faithfulness / completeness) on the 12 non-SVA tasks for Qwen3, Mixtral-8x7B, OLMoE and the dense models, every ranking. Needs a mean baseline for prompts of varying length: per role position (last changed token, final token) plus a pooled mean for the other positions; also run the authors' variant (mean over the evaluated patch inputs) on two tasks to size the difference | 8-12 GPU-h | 1 |
| X2 | **IG over the activations, full coverage.** rc and within_rc at 5 steps (Qwen3, Mixtral-8x7B), a 10-step convergence check on simple, the two dense models, and the authors' hybrid (RelP rules + interpolation of the node's own activation) | ~7 GPU-h | 1 |
| X6 | **Neuron-level method comparison in MoE.** Gradient, IG over the inputs and RelP + interpolation at neuron level next to RelP; held-out neuron add-back under all tests; SVA + CounterFact + one retrieval task; Qwen3, Mixtral-8x7B, OLMoE, dense | ~5-6 GPU-h | 1 |
| X8 | **Joint-effect reference at the early site.** For the units routed at the changed token in layers 0-2: all subsets where few (Mixtral-8x7B, 8x22B), sampled Shapley permutations otherwise (Qwen3); compare single patch, RelP, IG inputs, IG activations with the Shapley value and with greedy sets | ~3 GPU-h | 1 |
| X5 | **Llama.** (a) Llama-3.1-8B (dense; the RelP paper's model): dense-engine family entry + verify, SVA pipeline, and the authors' code on their own model with and without the two defects. Needs the user's Hugging Face access (D1). (b) an MoE Llama only if D1 says so | (a) ~2-3 GPU-h | 1 |
| X4 | **Another MoE family for the top-k axis** (D2): candidates and sizes in section 5.1; needs an engine family (key templates, router form, verification) and disk | 5-15 GPU-h | 2 |
| X7 | **Behaviours from the routing literature, without counterfactuals.** Two or three behaviours chosen in L3 (e.g. domain, language, token class): single-prompt attribution against a zero / mean baseline, mean-ablation tests, comparison with routing statistics | 5-8 GPU-h | 2 |
| X9 | **Add-back with position-free experts** (patch an expert wherever it is routed) on SVA + three tasks | 2-3 GPU-h | 2 |
| X10 | **Cheap repair for RelP.** RelP rules + input interpolation with 2 / 4 steps, both endpoints, on SVA + four tasks; cost frontier | ~2 GPU-h | 2 |

Totals: tier 0 ~1 GPU-h; tier 1 ~25-31 GPU-h; tier 2 ~14-28 GPU-h. Disk: the NVMe has 28 GB free (494 of 549 GB used; Mixtral-8x22B
alone is 281 GB). Llama-3.1-8B (~16 GB) fits; any larger model needs Mixtral-8x22B deleted first (ask the user; its open items are
listed in the Phase 9 report section 7).

## 8. Decisions for the user (D)

| # | decision | options / recommendation |
|---|---|---|
| D1 | Which Llama | Recommended: Llama-3.1-8B (dense) first: it is the RelP paper's own model and an MIB model, so it anchors "our RelP = theirs on their model", the check of their IG baseline, and the dense side of "same trends as dense". It is gated: the user's Hugging Face token is needed on this machine. The MoE reading is Llama-4 Scout (109B, 16 experts, one routed expert + a shared one per token): ~220 GB in bf16, a new engine family, also gated |
| D2 | Another MoE family for the top-2 confounder | Phi-3.5-MoE is the only other top-2 model (16 experts; ~84 GB in bf16; new engine family). Gemma 4 26B-A4B is the model of the two closest preprints. gpt-oss conflicts with the no-quantisation rule if its weights ship quantised. Any of these needs Mixtral-8x22B (281 GB) deleted first. Decide after A6 |
| D3 | The paper's tests and the combined score | recommended: report the 2 x 2 (twin vs mean baseline) x (keep vs remove) with areas over the fraction of units; one combined number only as a summary; choose after A3 / L5 |
| D4 | Headline unit | recommended: expert at a position for the method comparison (the unit the methods score), position-free experts for the MoE-knowledge part, neurons for the dense comparison |
| D5 | Commit Phase 9 + the cross-check + this plan | uncommitted since 2026-11-20 |
| D6 | The two defects in the authors' released code | report upstream or not (outward-facing; the user's call); the paper must state which version is compared in any case |
| D7 | Venue | ICML first with COLM as the fallback, or COLM directly (dates in section 9) |
| D8 | GPU tiers | tier 0 now; tier 1 after A1-A3 fix the test definitions; tier 2 after the literature review |

## 9. Order and timeline

Dates (section 5.1e): ICML 2027 abstract 2027-01-14, paper 2027-01-22; COLM 2027 unannounced, expected about 2027-03-31.
**The two are alternatives within one cycle, not a sequence:** ICML decisions come on 2027-05-03, after COLM's expected deadline, and
both forbid concurrent review; only an ICML first-stage rejection (02-23) leaves time for COLM. From today ICML is 8.5 weeks away, COLM
about 18.

Order (independent of the venue; CPU and literature first, because they fix the test definitions the GPU runs need):

| when | work | gate |
|---|---|---|
| week of 11-23 | L6 novelty check and L4 first, then L1-L5, L7 into `docs/relp_moe_literature_review.md`; A1-A3 (tests, sparsity axis, combined score), A5 (rules), A6-A7 (top-2 confounder, L0E002 dossier); X3 (tier 0) once approved | D1, D5, D8 (tier 0) |
| 11-30 to 12-13 | tier 1 on the GPU (X1, X2, X6, X8, X5; ~25-31 GPU-h, about a week of queue time with re-runs); A4, A8-A10; figure list and paper outline | D3, D4 before X1 / X6; D1 before X5 |
| 12-14 | **checkpoint: ICML or COLM.** ICML needs by this date: no blocking prior work (L6), L0E002 replicated (X3), the three tests on all tasks (X1), a clear answer to Q1-Q3 | D7 |
| ICML path: 12-14 to 01-22 | draft v0 by 12-23, full draft 01-04, internal review, abstract 01-14, paper 01-22; tier 2 only where a reviewer would ask (X10; X7 small) | |
| COLM path: 12-14 to end of March | tier 2 in full (X4 another MoE family, X7 behaviours from the routing literature, X9), draft in February, internal review in March | D2 |

Recommendation: work toward ICML until the 12-14 checkpoint, since tiers 0-1 and the CPU analyses are needed for either venue; decide
there. The evidence already on disk covers most of Q1-Q3 on SVA; the main risk for ICML is time for tier 1 plus writing over the
holidays, not missing results. Related preprints are appearing monthly (5.1c), which argues for the earlier date or an early preprint.

## 10. Live status

- [x] plan written, meeting notes recorded, seed literature scan (section 5.1), venue dates (2026-11-23)
- [ ] L1-L8 literature review -> `docs/relp_moe_literature_review.md`; first: the five closest papers of 5.1c in full
- [ ] A1 anatomy of the tests   - [ ] A2 sparsity axis   - [ ] A3 combined score   - [ ] A4 trade-off table   - [ ] A5 rules
- [ ] A6 early-site concentration   - [ ] A7 L0E002 dossier   - [ ] A8 position-free experts   - [ ] A9 routing vs effect
- [ ] A10 no counterfactual   - [ ] A11 report hygiene
- [ ] X3 (tier 0)   - [ ] X1, X2, X5, X6, X8 (tier 1)   - [ ] X4, X7, X9, X10 (tier 2)
