# Phase 10: attribution methods on mixture-of-experts language models (synthesis)

Plan, decisions, agents and live status: `docs/relp_moe_phase10_plan.md`. Literature: `docs/relp_moe_literature_review.md`.
Runs 2026-11-23 to 2026-11-26, write-ups 2026-11-29; about 66 GPU-h in total (sum of the agents' reports); committed and pushed 2026-12-07 as b8ef937.
Builds on Phases 7-9 (`results/sections/relp_moe_sva.md`, `relp_moe_p8.md`, `relp_moe_p9.md`).

This report follows the storyline the team chose on 2026-11-23 (Sarah's): test the state-of-the-art attribution methods on MoE models at
expert, expert-position and neuron granularity; show what the router and expert specialisation do to them; explain why the evaluation
tests disagree; check the causal findings against what the MoE literature reports from routing statistics. Methods are judged as
selectors of units; the effect of the selected units is always measured by activation patching on held-out pairs.

Component sections (each with its own tables, figures and caveats):

| section | content | agent |
|---|---|---|
| `relp_moe_p10_metrics.md` | anatomy of the tests, combined score, size axis, cost | p10-metrics |
| `relp_moe_p10_mech.md` | Mixtral layer-0 expert dossier, rules table, early-site concentration, routing statistics vs effect | p10-mech |
| `relp_moe_p10_methods.md` | Shapley reference (X8), IG over the activations (X2), neuron-level comparison (X6), cheap repairs (X10) | p10-methods / p10-methods2 |
| `relp_moe_p10_x1.md` | faithfulness / completeness on 12 non-SVA tasks, the twin-reference cell, routing diagnostics | p10-x1 |
| `relp_moe_p10_gran.md` | position-free experts, attribution without counterfactual pairs, behaviours from the routing literature | p10-gran |
| `relp_moe_p10_llama.md` | Llama-3.1-8B in our pipeline, reproduction of Arora et al. with their code | p10-llama |
| `relp_moe_p10_llamamoe.md` | LLaMA-MoE v2 (top-2, top-1 + shared) and its dense parent | p10-llamamoe |

## Summary

1. **Methods transfer, with one systematic failure.** On 10 models (Qwen3-30B-A3B, Mixtral-8x7B, Mixtral-8x22B, OLMoE, LLaMA-MoE v2
   top-2 and top-1 + shared; dense Qwen3-4B, Mistral-7B, Llama-3.1-8B, Llama-3-8B-Instruct) and 16 tasks, every method finds the late
   final-position experts. Single-point methods (RelP, attribution patching) miss early sites where a layer writes a large difference that
   later layers read as a step. **IG over the inputs** (EAP-IG, either form) is the best selector: across the 31 MoE non-SVA cells (whole
   experts) it is the best ranking on rescue in 26, on faithfulness in 25, on the combined score H in 25, on completeness in 14 (RelP 9,
   exhaustive patching 6); dense cells 14-16 / 18.
2. **Why IG wins: the early site is a coalition game.** All-subset patching at the early site (Shapley reference) shows threshold or AND
   structure in Mixtral-8x22B, Mistral-7B and Qwen3-30B-A3B (single patches sum to 0.02-0.19 of the joint effect). EAP-IG tracks the Shapley
   values best (per-pair Pearson 0.93 in 8x22B; single patches 0.38, RelP 0.19-0.35). By Owen's multilinear extension the Shapley value is
   the gradient integrated along the path on which all units switch on together, which is what input interpolation samples.
3. **What the router adds is one channel, not the failure itself.** The early-site miss occurs in dense models too (Llama-3.1-8B: RelP
   ranks the decisive layer-0 MLP 11.5th; at neuron level, on the binding task in five MoE and dense models, RelP's top 50 contain no
   subject-token neuron where IG's contain 33-48). The
   MoE-specific part is effects carried by later routing changes (Qwen3), which a frozen router hides. Within the LLaMA-MoE family the
   router plays no part in RelP's miss.
4. **A cheap repair exists but is partial.** Replacing RelP's half rule inside experts by the exact counterfactual split of the gate x up
   product (RelP-cf, single pass) lifts held-out rescue at K = 5 from 0.39 to 0.54 (IG 0.70) and closes the gap in several cells (Qwen3
   SVA K = 20 0.97 vs 0.78; Mixtral IOI 0.94 vs 0.11). IG over the inputs with only 2 steps (~3x RelP's cost) is within 0.05 of the best
   ranking in 22 of 23 cells. IG over the activations (the RelP paper's baseline) is not the better IG: same quality as input IG at
   10-27x the cost.
5. **The tests measure different things, and the low faithfulness of small sets comes from freezing the rest of the model.** Rescue =
   disruption (exact when both directions are present); faithfulness needs the whole chain from early to late units (AND), completeness
   misses units with a second route (OR). Recomputing the rest (rescue) beats freezing it at the twin's values (keep_cf) in 72 / 77 cells;
   routing switches under ablation do not explain the collapse. Recommended report: three areas over log K with random baselines, H
   (harmonic mean) as the single number, faithfulness also as CMD; circuit size as a count, and as a share of ACTIVE units across models.
6. **MoE knowledge, checked causally.** Mixtral's layer-0 expert 2 (one expert carries the subject's number) is real (replicated outside
   our engines, 302 nouns), sufficient but not necessary, not caused by top-2 routing (k = 1-4 at layer 0, forced routing, LLaMA-MoE), and
   explained by upcycling: Mixtral's layer-0 experts are full copies of Mistral-7B's first MLP and the router sends nouns to expert 2.
   Routing statistics do not rank causal importance (top-20 overlap with exhaustive patching 0.01-0.34; RelP 0.86-0.96), consistent with
   Engmann et al.; experts labelled by routing / SAE studies (Qwen3 L30E076 "arithmetic", L30E113 "Python") have no causal effect on our
   tasks, while dataset-mean attribution finds specific German experts.
7. **The RelP paper reproduces on its own model, with caveats.** With the authors' code on Llama-3.1-8B, RelP reaches the stated "near-
   perfect faithfulness and completeness with ~200 neurons" (released and fixed code). Its node-level "RelP > IG" holds narrowly on Llama
   but reverses on Qwen3-4B once their IG baseline actually interpolates (it does not, as released).

## 1. What was run

- **Models (10):** MoE - Qwen3-30B-A3B-Base, Mixtral-8x7B-v0.1, Mixtral-8x22B-v0.1 (SVA only; deleted after its runs), OLMoE-1B-7B-0125,
  LLaMA-MoE-v2-3.8B top-2 and top-1 + residual (SFT); dense - Qwen3-4B-Base, Mistral-7B-v0.1, Llama-3.1-8B, Llama-3-8B-Instruct.
  All bf16; every new engine bit-identical to the reference implementation.
- **Tasks (16 + behaviours):** SVA simple / nounpp / rc / within_rc; CounterFact, two-hop capitals, IOI, binding, antonym, property, induction,
  five WinoGrande cells; plus paired language and arithmetic tasks and unpaired code / German corpora from the routing literature.
- **Methods:** exhaustive single patches, Lu et al.'s layer-first order, attribution patching (plain gradient), RelP, RelP rule variants
  (no half rule, RelP-cf, gate detached, LXT router split), IG over the inputs (standard EAP-IG and path-integral = conductance; 2 / 4 / 8
  steps), IG over the activations (Marks et al.; both endpoints), RelP + input / activation interpolation, routing statistics.
- **Tests:** rescue (denoising swap), disruption (noising swap), faithfulness (keep, rest at the mean), completeness (remove), the
  twin-reference keep (keep_cf), all on held-out pairs with signed rankings; Shapley / all-subset references at the early site.
- **GPU (approx.):** methods 34 h (X10 19, X6 8.4, X2 4.5, X8 2.2), keep / remove 13.3 h, granularity / unpaired 9.6 h, LLaMA-MoE 6.7 h,
  Llama-3.1-8B 3.0 h, Mixtral layer-0 checks 0.2 h.

## 2. Q1 - Do the methods transfer to MoE units?

- **Late writers agree under every method** (Phases 7-9; unchanged).
- **Selection quality** (held-out, signed rankings):
  - SVA, K = 20 rescue: IG over the inputs 0.94-0.99 in every MoE model; RelP 0.64-0.94 (Phase 9). LLaMA-MoE K = 5 (IG / exact / RelP):
    top-2 0.92 / 0.87 / 0.53, top-1 + shared 0.94 / 0.85 / 0.67, parent 0.99 / 0.98 / 0.77. Llama-3.1-8B K = 5: exact 0.98, RelP 0.67,
    IG 0.97-0.99.
  - 12 non-SVA tasks, best ranking per cell by area over log K, whole experts (an expert at every position; comparable with the SVA units):
    MoE (31 cells) rescue IG-cond 26, faithfulness 25, H 25, completeness IG-cond 14 / RelP 9 / exact 6; dense (18) rescue 14, faithfulness
    14, H 16 (`relp_moe_p10_tests_nonsva.md`). A loader bug (role units and whole experts stored under the same ranking names) had mixed the
    two unit types in the first non-SVA tables; fixed 2026-11-29, SVA tables unchanged.
  - Neurons (SVA, CounterFact, binding): the same order. SVA K = 50 neurons: input-path IGs rescue 0.15-0.32 more than RelP in the MoEs;
    50 % rescue needs 10-20 neurons with IG vs ~50 with RelP. Binding (5 models), K = 50: IG 0.35-0.84, gradient 0.25-0.57, RelP 0.06-0.12;
    RelP never reaches 50 %, even with 2,000 neurons.
- **IG over the activations** (Marks et al.; the RelP paper's baseline) on 24 SVA cells: converged, endpoint-insensitive, but below the
  input-path IGs (Qwen3 K = 20 rescue 0.85-0.89 vs 0.94-0.96) at 10-27x their cost. The authors' hybrid (RelP + activation interpolation)
  recovers only 0.08-0.10 of the layer-0 effect in the MoEs.
- **Cost** (forward-equivalent passes per pair): RelP / gradient 4, input-path methods 27, exhaustive patching 90-1,296, IG over the
  activations 257-737. In our layer-streamed engine exhaustive patching is cheaper than 8-step IG on the two Mixtrals (wall clock).
- **Exhaustive single patches are a weak reference:** bf16 noise amplified by routing near-ties (Phase 9), and blind to coalitions (section 3).
- **Reproduction of Arora et al. on Llama-3.1-8B** with their own code (`relp_moe_p10_llama.md`): RelP faithfulness 1.01-1.32 and
  completeness <= 0.07 at 200 neurons in every SVA task (>= 0.8 from 120-183 neurons) = the paper's "~200 neurons"; their mask-restored
  RelP equals ours (Pearson 1.000). The corrected IG over the activations trails RelP by 0.06-0.09 at K = 50-200 on Llama but beats it on
  Qwen3-4B; as released, their "IG" is the plain gradient. Three defects in their release: no causal mask in the RelP replacement model,
  an IG that does not interpolate, an eval script that cannot load its own training output under the locked torch.

## 3. Why IG captures the joint effect

- All-subset patching of the units at the changed token in layers 0-2 (`relp_moe_p10_methods.md` 1, 1b):
  - additive, one unit: Mixtral-8x7B (L0E002 0.95-0.99 of the joint effect), Qwen3-4B, Llama-3.1-8B;
  - threshold game: Mixtral-8x22B (early site 0.97-0.99 of the difference, single patches sum to 0.07-0.19), Mistral-7B (singles
    0.14-0.50, synergy +3.8 to +6.3 logits);
  - near-pure AND: Qwen3-30B-A3B (8 units carry 0.89-0.96, singles 0.02-0.04, leave-one-out 0.79-1.02);
  - none: OLMoE.
- Agreement with the Shapley value per pair: 8x22B EAP-IG 0.93, conductance 0.82, single patches 0.38, RelP 0.19-0.35. Top-3 sets: optimum
  0.82-0.95, Shapley 0.77-0.94, EAP-IG 0.70-0.90, greedy 0.57-0.79, single patches 0.35-0.56, RelP 0.19-0.33. In Qwen3's AND game no
  method tracks Shapley within a pair well (Banzhaf 0.97, conductance 0.58, EAP-IG 0.56, RelP 0.35-0.41, single patches 0.15).
- Explanation: Owen's multilinear extension writes the Shapley value as the gradient integrated along the diagonal where all units switch
  on together; input interpolation moves all units jointly and samples the steep middle of the threshold; a single patch or an endpoint
  gradient samples its flat start (theory: Ancona et al. 2018 Prop. 4; Dhamdhere et al. 2019).

## 4. Q2 - What does the router do to attribution?

- **The routing channel is real but local.** Qwen3's early site is carried by later routing changes (Phase 8); Xu et al. (2611.26075)
  report the same mechanism for expert replacements. In Mixtral, LLaMA-MoE and the dense models RelP's early miss is linearisation (half
  rule in dense MLPs / always-on MLPs 71-72 %; expert nonlinearity and norms in top-2 experts 72-80 %); the router plays no part there.
- **Rules** (`relp_moe_p10_mech.md`, 7 models): the half rule inside experts helps ranking (without it top-20 overlap with exhaustive
  patching drops 0.91 -> 0.76 in MoEs) at the cost of a ~10 % underestimate of late writers; for the routing-weight product, frozen weights
  ("LRP-all"), the exact product split, a uniform split and soft top-k tie at one point. The literature justifies "LRP-all" for the router
  product; every derivation of the half rule splits relative to zero, none covers RelP's counterfactual difference.
- **Repair (X10):** RelP-cf (exact counterfactual split Δa·(b+b')/2 + Δb·(a+a')/2 of the gate x up product; derived by the literature
  agent, not found published) is the only single-pass rule that helps: mean of 23 cells rescue K = 5 / 20: RelP 0.39 / 0.74, RelP-cf
  0.54 / 0.77, RelP + 2-step interpolation 0.46 / 0.76, IG 2 steps 0.70 / 0.88. Rank agreement with conductance 0.82-0.94 (RelP
  0.10-0.70); its scores overshoot (ranking only). Binding defeats every RelP variant (0.16-0.28 vs IG 1.00).
- **Routing statistics are not attributions:** routing-frequency / weight top-20 lists share 0.01-0.34 of units with exhaustive patching;
  a routing-chosen top-20 restores 0.02-0.36 held-out.

## 5. Q3 - Why do the tests disagree?

- **Three experiments, not four:** rescue = disruption whenever both directions of each pair are present (exact on OLMoE IOI; r >= 0.997
  on SVA). With the twin-reference keep the tests form a 2 x 2 (reference: twin vs mean) x (side replaced: set vs rest).
- **What each measures** (literature mapping in `docs/lit/circuit_evaluation.md`): rescue = sufficiency for the pair-specific signal with
  the rest recomputed, rewarding the cheapest cut point; faithfulness = the set alone carries the decision with the rest frozen (needs all
  AND units plus one per OR, Chen et al. Cor. 1); completeness = necessity, blind to redundant routes (one per AND). Units needed for 50 %
  (SVA): rescue 1-7.5, completeness 2-17, faithfulness 14-72. Interaction 1 - F - C = 0.08-0.69 at K = 20 in MoEs.
- **Early units are dominant but redundant:** the dense layer-0 unit restores 0.97-0.99 under the swap but mean-ablating it leaves
  0.62-0.95; Mixtral L0E002 likewise (knockout leaves 0.99-1.01). Llama-3.1-8B's layer-0 MLP is also necessary.
- **Why faithfulness is low for small sets:** freezing everything outside the set. Rescue (rest recomputed on B) beats keep_cf (rest
  frozen at B) in 72 / 77 cells. The twin reference lowers faithfulness on SVA in every model and ranking (log-K area 0.02-0.48 vs
  0.16-0.54: the rest, frozen at the other sentence's values, pushes the margin the wrong way); on non-SVA whole experts it is about equal
  (+0.05); for role units it is higher (+0.21), because the mean reference also ablates every position the role units do not cover (the
  shared prefix; prefix share predicts the difference, Spearman 0.60). For role units the mean reference fails outright (keeping every role
  unit recovers only -0.02 to 0.33; method order W 0.15), while the twin reference recovers 0.83-0.95 and orders methods consistently
  (W 0.75). IG-cond is the best ranking on twin-reference faithfulness in 28 / 28 SVA and 49 / 49 non-SVA cells. Routing switches do not
  explain the collapse (Qwen3 switches 73 % of top-k sets yet keeps most; per-row r -0.24 to -0.49). Units for 50 % faithfulness:
  LLaMA-MoE top-2 K ~ 17 vs its parent 17.5; Mixtral-8x7B 36 vs Mistral-7B 19 - so top-2 routing alone does not make faithfulness hard;
  what differs is how many (layer, position) slots a set reaches and how many experts each slot needs.
- **Baselines:** our calibration mean and the RelP authors' patch-batch mean differ by 0.00-0.02 on average; a zero baseline makes keep
  ~0 everywhere (unusable).
- **Recommendation (decision D3; final version of `relp_moe_p10_metrics.md`, 2026-11-29):**
  - Tests: three experiments - the swap (rescue; disruption once as a consistency check), faithfulness with BOTH the mean and the twin
    reference, and completeness; capped log-K areas with bootstrap intervals and matched-random rows. When the units do not cover every
    position, use the twin reference for faithfulness or restrict the mean replacement to the units' positions. Never a zero baseline.
  - One number: H (harmonic mean of the rescue, keep and 1 - remove areas) on log K; Kendall W of method orders 0.67 over the seven
    signed models, 0.68 over all ten, 0.75 across the non-SVA cells; printed as undefined where keep never beats random (13-15 of 36
    Mixtral-8x22B cells at K <= 20). Companions: G (area between keep and remove curves, random-corrected) and CMD for faithfulness.
    Completeness is the least consistent test across models but never to be averaged away.
  - Size: log K for scores and method comparisons; share of ACTIVE (routed) units for size claims across models; the share of all units only
    with the E / k factor stated (MoEs look E / k times sparser).
  - Our calibration mean vs the RelP authors' patch-batch mean: method orders unchanged (Spearman 0.96).

## 6. Q4 - Do the causal findings agree with what is known about MoEs?

- **Token-type routing in early layers - now causal.** Mixtral-8x7B's layer-0 expert 2 receives both forms of every competent subject noun
  (302 / 302) and carries >= 90 % of the number difference for 97.7 % of nouns; replicated outside our engines (Pearson 0.999); survives
  no-BOS; not reported anywhere in the literature (which knows Mixtral's layer-1 expert 3, the first-token super expert, a different
  site). Forced routing shows any layer-0 expert can carry it in proportion to its similarity to Mistral-7B's first MLP (all eight are
  neuron-for-neuron copies); the router sends nouns to expert 2. It is sufficient, not necessary. Top-k is not the cause: k = 1-4 at layer
  0 keeps the whole-layer effect (0.97-0.98) with expert 2's share 0.98 / 0.96 / 0.87 / 0.70; LLaMA-MoE's partitioned experts (top-2 or
  top-1 + shared) never concentrate it in one routed expert. What decides concentration is the share of the residual difference one
  expert writes (E002 0.53-0.66; 8x22B <= 0.36, where the embedding writes 0.50).
- **Super experts:** Mixtral L1E3 takes `<s>` (p 0.90) and builds the massive activation; zeroing it costs 4-16 % of the SVA difference,
  re-routing `<s>` collapses the decision. Attribution without counterfactual pairs (zero baseline) ranks exactly these first-token super
  experts first in 4 / 6 models (Qwen3 L1E068 / L2E092 / L3E082, as in Su et al.), and held-out rescue drops (Qwen3 0.78 -> 0.54).
- **Routing statistics vs causal importance:** consistent with Engmann et al. - routing frequency screens but does not rank. Experts
  labelled in the literature by routing or SAEs (Qwen3 L30E076 "arithmetic", L30E113 "Python") have no causal effect here; late
  final-token experts write language and arithmetic decisions (Qwen3 L43E066 alone 0.51 of the arithmetic difference). With a
  dataset-mean baseline, unpaired attribution finds specific German experts that match the paired test (OLMoE top 3 identical).
- **Task specialisation** (Phase 9, unchanged): late experts by task family, a family writing against the answer in retrieval tasks; others
  independently label Qwen3 L44E069 geographic and L44E116 a list-noun predictor (Herbst et al.).
- **MoE vs dense neurons - Phase 9's contrast does not generalise.** Mixtral needs 2.4-3.6x Mistral's neurons and shares them less across
  tasks; LLaMA-MoE needs about as many as its parent (80 %: 27-53 vs 32-40) and shares slightly more (Jaccard 0.068-0.071 vs 0.059). The
  likely factor is neuron-pool size (Mixtral 8x Mistral's neurons per layer; LLaMA-MoE = its parent's).

## 7. Position in the literature

No published work compares several attribution methods against exhaustive expert patching on pretrained MoE models with dense siblings and
the circuit tests (claim h, novel). Every narrower claim has neighbours and must be stated as an increment: the routing channel (Xu et al.
2611.26075, fp32, expert replacements, no RelP / neurons), RelP on MoE without ground truth (Shabalin & Piotrowski 2610.24521 App. N;
Tigges et al., Goodfire), frozen routing on the IG path (Nguyen 2605.23080), routing statistics vs causal importance (Engmann et al.),
neuron specificity in MoEs (Herbst et al.), the dense early-site miss (Marks et al. App. H). Details: `docs/relp_moe_literature_review.md`.

## 8. Corrections to earlier statements

- Phase 9's explanation of Mixtral-8x22B's distributed early site ("number carried by the varying second slot") is incomplete: concentration
  is decided by how much of the residual difference one expert writes (section 6).
- Phase 9's "MoE circuits need more, but more task-specific, neurons" holds for Mixtral vs Mistral only (section 6).
- The first reading of the twin-reference cell (it lowers faithfulness) holds on SVA only (section 5).
- The first non-SVA test tables (2026-11-25) mixed role units and whole experts (loader bug); the corrected counts differ by at most two
  cells (faithfulness IG-cond 27 -> 25 of 31).
- Phase 9's early-site share mixed layers and its route-switch counts included positions before the patch; both are now marked in
  `relp_moe_p9.md` and `relp_moe_p8.md`.
- Earlier chat statements corrected in the literature review (section 6 there): arXiv 2609.35890 is not an EAP-GP non-replication; the
  BlackboxNLP 2025 findings paper is 2511.18409; RelP is a NeurIPS 2025 workshop paper.

## 9. Caveats and open items

- LLaMA-MoE: one family, SFT checkpoints only; e3_e2a missing for its MoEs and l_ind for its parent; keep / remove on its step-4 tasks and
  IG over the activations not run.
- Mixtral-8x22B: SVA only; deleted (re-download at the pinned revision).
- Word sense (behaviour B4) untested; keep with routing held at the unablated run (a direct test of the routing channel under ablation)
  not run; binding's resistance to every RelP variant attributed to frozen attention / norms by elimination only.
- On the non-SVA tasks RelP + input interpolation and the plain gradient exist only in |value| order.
- Literature: a manual OpenReview pass (ICLR 2026 cross-layer routing paper, ICLR 2027 submissions) is still owed.
- Large regenerable files (unpaired-RelP aggregates, routing records, chunks, six X10 path-score files) are kept on the root disk only (.gitignore).

## 10. Decisions for the user

1. The paper's tests and summary score (D3): adopt the recommendation of section 5?
2. Headline unit (D4): expert at a position for the method comparison, position-free experts for cross-task statements, neurons for the
   dense comparison?
3. Venue (D7): ICML 2027 (paper 2027-01-22) or COLM 2027 (expected ~2027-03-31).
4. Whether to fill the open items of section 9 (each 1-3 GPU-h).
