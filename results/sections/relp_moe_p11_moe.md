# Phase 11, how the MoE works at the early site: matched-parent games, neuron coalitions, the router under ablation, pairs of experts

Agent p11-moe. Plan: `docs/relp_moe_phase11_plan.md`, items X3, X4, X6, X8, A3, A4 (sections 7-8, 12). The team's request: "comparison
is not enough for a paper - say something about how MoE works", and "statistics for pairs of experts like mutual information".
Status: complete (2026-12-14). GPU 2.7 h in 70 low-priority queue jobs (incl. 4 failed first attempts (key clash, out of memory, a missing command entry, one run stopped by me), all re-run; logs/relp_p11_moe_jobs.log); the chain waited ~6.5 h behind the X1 runs.

Vocabulary (as in Phases 7-10): SVA pairs (A = clean sentence, B = its twin with the other grammatical number); F = logit(target) -
logit(foil) at the final token; D = F_A - F_B; the early site = the units at the changed noun in layers 0-2; v(S) = F(B with the units in
S set to their values in run A) - F(B) (denoise, everything downstream recomputed incl. routing); v(N) = all players patched.

## Code and data (all new files; no shared module edited)

- `scripts/relp_p11_moe_map.py` (CPU): neuron -> expert partition of LLaMA-MoE v2 relative to Llama-3-8B-Instruct, by weight matching.
- `scripts/relp_p11_moe_games.py` (GPU): X3 / X4 games. Expert players use Phase 10's `SetOverride`; neuron-group players use a new
  `GroupOverride` (selected neurons' down-projection inputs := run A's, output := W_down q, the engine's partial-replacement semantics).
- `scripts/relp_p11_moe_corpus.py` (GPU): X8 routing-only pass.
- `scripts/relp_p11_moe_x6.py` (GPU): X6 keep / remove with routing held (`RouteHold`), and the A4 route-swap test.
- `scripts/relp_p11_moe_{pairs,channel,games_analyze,x6_analyze}.py` (CPU): A3, A4 and the analyses of X3 / X4 / X6.
- Chains `scripts/relp_p11_moe_chain{,2}.sh` (detached, resumable; GPU only through `scripts/gpu_queue.sh`, job names `p11lo-moe-*`).
- Outputs `results/relp_p11/moe/`; tables `results/tables/relp_moe_p11_moe_{pairs,channel,x3x4,x6}.md`; figures
  `results/figures/relp_moe_p11_moe_{pairs,channel,x3x4,x6}.png`.

## Verification

- **Neuron-group patch** (`results/relp_p11/moe/x3/verify/verify_llama3_8b_instruct_nounpp.json`, 12 pairs): `GroupOverride` equals the
  engine's own `Override(value='source')` with a neuron-level selection **bit for bit** (random group subsets at layers 0-2); with every
  neuron selected it equals the whole-MLP `SetOverride` patch to 0.05 logits (mean effect 2.25; bf16 batch-shape noise); with nothing
  selected it equals F(B) of the same batch.
- **Partition recovery** (`results/relp_p11/moe/x3/map_summary.json`): see X3.
- **Expert games on LLaMA-MoE** (Phase 10's `SetOverride` on the LLaMA-MoE engine; the engine's `layer()` is inherited, so the set patch
  applies unchanged): the single-expert values of the X3 games against Phase 10's exhaustive single patches (`patch_full`, same pairs,
  same experts, the changed position): Pearson 0.965 / 0.967 (top-2 / top-1 + residual, 1,172 / 1,025 values), 0.985 / 0.980 after
  removing each pair's mean. The rest are per-pair offsets: `patch_full` measures against F(B) of another batch, the games against the
  empty set of the same batch, and 15 / 29 of 160 pairs differ by > 0.5 logit, the bf16 / routing near-tie noise of single patches in
  MoEs (Phases 8-9). Game values are differences within one batch and do not carry these offsets.
- **RouteHold** (`results/relp_p11/moe/x6/check_qwen3_simple.json`): holding the routes (sets and weights, or sets only) of an identical
  unablated group reproduces it bit for bit (Qwen3, 40 rows).

## A3. Pairs of experts on three levels: co-routing, information about the label, causal interaction

**Question.** The team asked for "statistics for pairs of experts like mutual information". Three levels: (a) co-routing (do two
experts tend to be chosen together, within a layer or in consecutive layers?); (b) information about the label (does an expert's
routing tell whether the subject is singular or plural, and do two experts tell more together than apart?); (c) causal interaction
(does patching two experts together restore more, or less, than the two single patches?). Do the cheap observational statistics (a, b)
predict the causal one (c)? Phase 10 found that routing statistics do not rank single experts by causal effect (top-20 overlap with
exhaustive patching 0.01-0.34); this extends the test from units to pairs.

**What ran** (`scripts/relp_p11_moe_pairs.py`, CPU; tables `results/tables/relp_moe_p11_moe_pairs.md`, rows `results/relp_p11/moe/a3/`):
- (a) Routing indicators X_e = 1[e in the top-k set of a token]. Per expert pair: PMI, MI of the two indicators, NMI = MI / sqrt(H_e H_f).
  Within a layer the indicators are dependent by construction (exactly k experts per token), so the null is a top-k-constrained
  Plackett-Luce sampler with per-expert weights fitted to the observed inclusion frequencies. Between consecutive layers the null is a
  token permutation of layer l+1 (marginals and within-layer structure kept). Data: the generic corpus (X8: CPython code, WMT14 English
  and German, 3,000 windows of 24 tokens = 72,000 tokens per model) and the SVA prompts (routing records of runs A and B, all positions).
- (b) SVA, at the changed noun and at the final token, every layer: I(X_e; number) in bits (Miller-Madow corrected, label-shuffle null);
  for expert pairs at the changed token in layers 0-2 the interaction information II = I(X_e, X_f; Y) - I(X_e; Y) - I(X_f; Y) (> 0
  synergy, < 0 redundancy, the McGill / co-information sign; it confounds synergy and redundancy, Williams and Beer 2010). The within-twin
  flip rate P(X_e(A) != X_e(B)) is the conditional MI I(X_e; Y | pair) in bits, because a pair's two runs differ only by the label.
- (c) The Phase 10 X8 early-site games (players = experts routed at the changed noun in A or B, layers 0-2): Shapley interaction index
  (exhaustive games: Mixtral-8x7B, Mixtral-8x22B, the exact 8-unit Qwen3 sub-games), synergy at the empty set v(ab) - v(a) - v(b) and at
  the full set (all games, incl. the sampled Qwen3 / OLMoE plans); X3's LLaMA-MoE games when they finish; the Phase 2 late-site exact
  subsets (CounterFact, Gaussian noise, final token; Qwen3 L42 / L44, Mixtral without BOS L18 / L19). Because a pairwise interaction index
  is blind to symmetric threshold games (a symmetric k-out-of-n game with 2 <= k <= n - 1 has pairwise Shapley interaction exactly 0;
  docs/lit/coalitions_interactions.md 1.3), the per-size marginal profile of each site (all that any semivalue can see, Fried 2026) is
  reported alongside; the Harsanyi spectra are agent p11-theory's A2 (`results/relp_p11/theory/a2_pairs.parquet`).
- Join: per unit pair of a sentence pair ("instance") and per expert pair averaged over sentence pairs (>= 3), Spearman correlations of
  the causal interaction (divided by v(N)) with the co-routing statistics (task prompts at the changed noun; corpus), the label
  statistics, and whether the two experts share a run.

**Results (a): co-routing.** (Corpus = 72,000-75,000 tokens per model.)
- *Within a layer*, beyond the top-k constraint, pairs of experts co-route only weakly on the generic corpus: mean NMI 0.010-0.013 in
  Qwen3 and 0.010-0.027 in OLMoE (null 0.0002-0.0004), 0.028-0.042 in Mixtral-8x7B (null 0.020, which the top-2-of-8 constraint alone
  produces). Many pairs differ significantly from the null (72,000 tokens give power), in both directions (22-36 % above, 39-58 %
  below), but the effect sizes are small, as the OLMoE paper found with its conditional co-activation score.
- *Between consecutive layers* routing is chained in the fine-grained models and nearly independent in Mixtral: the expert chosen at
  layer l+1 is predicted by one expert at layer l with NMI 0.12-0.27 (Qwen3 0.17 / 0.24 for layers 0-2 / later, OLMoE 0.12 / 0.27;
  permutation null <= 0.002), as well as in both LLaMA-MoE checkpoints (0.28 top-2, 0.36 top-1 + residual), but only 0.01-0.05 in
  Mixtral-8x7B (0.15 in its last layers). This agrees with the strong cross-layer co-routing reported for fine-grained MoEs (ExFlow;
  MoETuner; Dong 2612.13265); it is not a matter of granularity (LLaMA-MoE has 8 experts and top-2, like Mixtral) but Mixtral's routers
  choose nearly independently from layer to layer.
- On the SVA prompts (few distinct tokens) all co-routing statistics are an order of magnitude larger (NMI 0.10-0.33), so co-routing
  measured on a task's prompts mostly reflects the task's vocabulary.

**Results (b): routing carries the label.** I(routing of expert e at the changed noun; number), bits (1 bit = perfect):
- **Qwen3-30B-A3B: L2E115 is a plural expert.** At the changed noun it is routed if and only if the noun is plural, in all 300
  discovery + 80 held-out pairs of all four tasks (I = 1.000 bit, flip rate 1.00). The summed label information of layer-2 routing is
  1.68 bits; layers >= 3 at the noun carry 0.8-1.5 bits. L2E115 is also the largest Shapley carrier of Qwen3's early site
  (Phase 10: 1.5-2.3 logits, single patch <= 0.05): the number is written into WHICH expert is chosen.
- The other models code number in routing less cleanly: Mixtral-8x7B L0E3 (the number-dependent second top-2 slot; 0.28-0.30 bits,
  routed for 76 % of nouns) and L1E5 (0.37 bits in within_rc); Mixtral-8x22B L2E1 (0.30-0.41); OLMoE L1E45 (0.32-0.62), although OLMoE has
  no early causal site; LLaMA-MoE top-2 L2E6 (0.09-0.12) and top-1 + residual L2E0 / L2E1 (0.07). Summed over experts, layers >= 3 at the
  noun: Qwen3 1.28, OLMoE 0.99, Mixtral-8x22B 0.36, Mixtral-8x7B 0.32, LLaMA-MoE top-2 / top-1 + residual 0.03 / 0.08 bits (means over tasks).
- *Pairs*: interaction information about the number is small for most expert pairs at the noun (|II| < 0.01 bit for 71-81 % of pairs in
  the fine-grained models, 42-60 % in the top-2 Mixtrals; extremes -0.30 to +0.34 bits). Weak synergy (II > 0.01) is more common than redundancy in the fine-grained models (Qwen3 14 % vs
  5 %, OLMoE 25 % vs 4 %, LLaMA-MoE top-2 20 % vs 7 %); the top-2 Mixtrals have both (Mixtral-8x7B 13 % / 27 %, 8x22B 27 % / 31 %).

**Results (c): causal interactions at the early site** (X8 games; per unit pair, divided by v(N)).
- Pairwise causal interactions are small on average and change sign with the coalition context: Shapley interaction index -0.011
  (Mixtral-8x7B), +0.010 (8x22B), +0.018 (Qwen3 8-unit sub-games); synergy at the empty set +0.005 / +0.040 / -0.001; at the full set
  -0.071 / -0.094 / -0.131 (redundant at the top). Same-layer pairs interact more than cross-layer pairs (Shapley interaction 8x22B +0.050
  vs -0.004; Qwen3 sub-games +0.029 vs +0.012).
- The per-size marginal profiles show where the structure is (sum of mean marginals / v(N) at coalition sizes 0, 1/4, 1/2, 3/4, 1 of
  n - 1): Mixtral-8x7B 0.99 / 1.04 / 1.16 / 1.09 / 0.54 (additive with a redundant top: one carrier, L0E002); Mixtral-8x22B 0.10 / 0.63 /
  1.61 / 1.55 / 0.61 (threshold: complementary first, redundant last); Qwen3 sub-game 0.03 / 0.08 / 1.05 / 2.39 / 0.92 (near-unanimity:
  nothing until most units are present). In p11-theory's A2 Harsanyi spectra the joint effect sits in order-2 dividends in Mixtral-8x22B
  (s2 = 1.01 of v(N)) and in order >= 3 dividends in the Qwen3 sub-game (s3p = 0.99): **in Qwen3 a pairwise statistic, observational or
  causal, cannot see the coalition at all**; in Mixtral-8x22B (and the dense Mistral-7B, s2 = 1.51) and in both LLaMA-MoE checkpoints
  (X3: order-2 dividends +0.73 / +0.86 of v(N), order >= 3 -0.34 / -0.56) the pair is the right unit.
- Late site (Phase 2 exact subsets, CounterFact): pairwise interactions are near zero (mean |interaction| 0.07 / 0.07 logits at Qwen3
  L42 / L44, 0.09 / 0.12 at Mixtral L18 / L19, about one bf16 step of the Gaussian-noise metric).

**Do (a) or (b) predict (c)?** Mostly not.
- Fine-grained models (Qwen3, OLMoE; sampled games, 59,000-62,000 unit pairs): |Spearman| <= 0.08 between causal synergy (empty or full
  set) and any co-routing or label statistic, at the instance and the expert-pair level. Qwen3's exact sub-games: corpus NMI vs synergy at
  the full set 0.21 (expert pairs, n = 168); label interaction information vs Shapley interaction -0.69 (n = 14 expert pairs only).
- Top-2 Mixtrals: the moderate correlations are with the MAGNITUDE of the causal interaction and are negative: expert pairs that co-route
  strongly on the task prompts or jointly carry the label interact LESS (Mixtral-8x7B: |Shapley interaction| vs task NMI -0.39, vs joint
  label information -0.48; 8x22B: |synergy at the full set| vs joint label information -0.46). The label-coding experts (the
  number-dependent second slot, routed in one run only) are not where the causal coalition lives; the large interactions involve the
  expert routed in both runs (L0E002 in 8x7B, L0E7 in 8x22B).
- Late site: corpus co-routing vs exact pairwise interaction: Spearman -0.01 to 0.04 in Qwen3 (272 / 305 expert pairs with >= 5 cases).
- **Observational vs causal synergy disagree.** The informational view calls the label code of the early layers mostly independent or
  weakly synergistic across experts and, in the only published expert-pair PID (Urbina-Rodriguez et al. 2026, DeepSeek-V2-Lite), early
  layers redundant; the interventional games find AND / threshold coalitions at exactly these sites (Qwen3, Mixtral-8x22B), and the
  experts that carry the label in their routing (L2E115 aside) are not the ones that interact causally. This is a concrete instance of
  "observational synergy != interventional synergy" (Riedl and Rosas 2026; Jansma 2025). It also contradicts the assumption in
  co-selection-weighted pruning scores (HOPE's pairwise term) that co-routing magnitude measures a pairwise interaction.
- **Shards of one function do not change this.** The MoE literature agent predicted (`docs/lit/moe_mechanisms_align.md`, finding 9; cf.
  He et al. 2410.07524) that co-routing and causal synergy coincide where experts are shards of one function. LLaMA-MoE v2's experts are
  exactly that (X3: disjoint neuron sets of the parent's MLP), and its exhaustive expert games (X3, 160 pairs x 2 checkpoints) do show
  the parent's pairwise synergy. Yet co-routing still does not predict it: expert-pair level |Spearman| <= 0.09 for corpus PMI / NMI and
  <= 0.10 for task-prompt NMI with the Shapley interaction or the synergies (top-2, 227-271 expert pairs); at the instance level corpus PMI
  tracks only the magnitude, weakly (|Shapley interaction| 0.16, |synergy at the full set| 0.20). As in the Mixtrals, pairs that jointly
  carry the label interact less (|Shapley interaction| vs joint label information -0.35 at the expert-pair level, n = 101). In the top-1
  + residual model 19 expert pairs with label statistics give +0.50 to +0.57 (label interaction information vs Shapley interaction and
  synergy) - too few to carry weight.

## A4. Does label information in later routing predict the routing channel?

**Question.** Phase 8 found that the share of RelP's early-site error carried by later routing (the "routing channel") depends on the
task: Qwen3 SVA 91 %, CounterFact 61 %, two-hop 36 %; Mixtral-8x7B 1 %, 20 %, 46 %; LLaMA-MoE <= 2 % on SVA. The plan's prediction: the
channel is large where the later routing decisions carry the label (A vs B). If so, the channel is a measurable property of a model and
task, not an anecdote.

**What ran** (`scripts/relp_p11_moe_channel.py`, CPU; `results/tables/relp_moe_p11_moe_channel.md`, rows `results/relp_p11/moe/a4/`):
- Channel per cell from the freeze decompositions: early site = whole MoE output at the changed (last subject) token, layers 0-2 (layer
  0 alone as secondary); routing = exact effect minus the same patch with later top-k sets and weights frozen; share_gap = routing / (exact
  - RelP) (the paper plan's number), share_exact = routing / exact. Sources: Phase 8 (Qwen3 / Mixtral SVA, CounterFact, two-hop), Phase 9
  (OLMoE SVA: no early site, exact 0.004-0.39 logits), Phase 10 (LLaMA-MoE, layer 0), Mixtral-8x22B SVA computed here from its
  `p8_freeze` rows, and new freeze runs on step-4 cells (below).
- Label information in later routing, from the natural runs A and B of every pair (routing records of the patch grids): the share of
  routing slots that flip between the twins, |S_A xor S_B| / (2k) (= the conditional MI of the routing indicators with the label given the
  pair, per slot), averaged over layers >= 3 from the first changed token on ("later"), at the final token ("final"), at the changed token
  ("subject"), and over layers 0-2 at the changed token ("early"); for SVA also the unconditional MI with the changed noun's number (sum
  over experts, bits).

- Route swap (GPU, `scripts/relp_p11_moe_x6.py routeswap`): input B, but at layers >= 3 (also >= 0) the top-k sets (and weights; or
  only the sets) are those of the twin run A at the same positions, all experts computing on B's own residual stream; rescue = (F - F_B) /
  (F_A - F_B) over the first 100 discovery pairs. This measures how much of the paired difference the later ROUTING DECISIONS carry on
  their own. 32 cells: SVA (4 tasks x 6 MoEs; Mixtral-8x22B without route swap, its checkpoint is deleted), CounterFact and two-hop
  (Qwen3, Mixtral), and new freeze decompositions of step-4 cells with an early site (LLaMA-MoE top-2 / top-1 + residual l_ioi, l_prop;
  Qwen3 l_ant, l_prop; Mixtral l_ioi, l_prop; `scripts/relp_moe_p8_run3.py freeze` through the existing runners, output under
  `results/relp_p11/moe/a4/freeze/`). OLMoE has no early site in any task (whole layers 0-2 at the subject <= 0.13 of D in the step-4
  grids), so its channel is undefined.

**Results** (GPU: route swap 0.4 h, freeze 0.6 h):

| cell | channel: share of RelP's early-site gap | twin flip share, later / at the noun | I(routing; number), noun, layers >= 3 (bits) | route swap rescue (layers >= 3, sets + weights) |
|---|---|---|---|---|
| Qwen3 SVA (4 tasks) | 0.87-0.95 | 0.22-0.33 / 0.24-0.33 | 0.82-1.46 | 0.06-0.19 |
| Qwen3 CounterFact / two-hop | 0.61 / 0.36 | 0.33 / 0.19 | - | 0.27 / 0.05 |
| Qwen3 l_ant / l_prop | 0.49 / 0.81 | 0.18 / 0.27 | - | 0.01 / 0.10 |
| Mixtral-8x7B SVA | 0.01-0.03 | 0.15-0.27 / 0.26 | 0.31-0.35 | 0.01 |
| Mixtral-8x7B CounterFact / two-hop | 0.20 / 0.46 | 0.38 / 0.32 | - | 0.16 / 0.03 (layers >= 0: 0.29 / 0.24) |
| Mixtral-8x7B l_ioi / l_prop | 0.06 / 0.34 | 0.07 / 0.24 | - | 0.00 / 0.03 |
| Mixtral-8x22B SVA | 0.04-0.14 | 0.19-0.28 / 0.25-0.29 | 0.30-0.38 | (not run) |
| LLaMA-MoE top-2 SVA / l_ioi / l_prop | -0.06-0.03 / -0.03 / -0.05 | 0.03-0.06 / 0.03 / 0.06 | 0.02-0.04 | -0.02-0.00 |
| LLaMA-MoE top-1 + residual SVA / l_ioi / l_prop | -0.04-0.05 / -0.05 / 0.09 | 0.17-0.22 / 0.14 / 0.25 | 0.06-0.10 | -0.05-0.01 |
| OLMoE SVA (no early site) | undefined | 0.15-0.22 | 0.95-1.02 | 0.07-0.13 |

(Per-cell numbers: `results/tables/relp_moe_p11_moe_channel.md`, `results/tables/relp_moe_p11_moe_x6.md`, figure `results/figures/relp_moe_p11_moe_channel.png`.)
- **Prediction confirmed in rank, with a sharper version.** Over the 32 cells with an early site, the channel rises with the twin flip
  share of later routing (Spearman 0.66; at the noun 0.70) and with the route-swap rescue (0.78 over 28 cells). The strongest predictor
  is whether routing ENCODES the label consistently across pairs rather than merely differing between twins: over the 20 SVA cells the
  channel tracks I(routing; number) at the noun, layers >= 3 (Pearson 0.93, Spearman 0.76) and at layers 0-2 (0.88 / 0.78). Mixtral-8x7B /
  8x22B flip as often as Qwen3 (0.15-0.29 vs 0.22-0.33) but encode the number in routing four times less (0.30-0.38 vs 0.82-1.46 bits)
  and have a 1-14 % channel against 87-95 %.
- **The channel is an interaction between content and routing, not routing alone.** Even in Qwen3, A's routing decisions on B's residual
  stream restore only 0.06-0.19 of the SVA difference (0.01-0.27 elsewhere), while freezing later routing removes 87-95 % of RelP's
  early-site gap: the early write matters only if later layers both receive it AND switch experts (a routing x content AND, the same
  threshold structure as the early site itself). Holding the top-k sets but recomputing the weights (hset) restores less than holding
  both (Qwen3 SVA simple 0.10 vs -0.01): part of the label rides on routing weights.
- **Model and task both matter.** LLaMA-MoE has no channel in any cell (top-2: routing barely flips; top-1 + residual: routing flips 17-25 %
  of slots but encodes almost no label, 0.06-0.10 bits, and swapping it does nothing); Mixtral-8x7B has none on SVA and l_ioi but 0.20-0.46
  on CounterFact, two-hop and l_prop; Qwen3 has a channel everywhere (0.36-0.95). OLMoE encodes the number in routing about as much as
  Qwen3 (0.99 bits) and its routing decisions alone carry 0.07-0.13 of the SVA difference, but it has no early causal site: a label code in
  routing is not sufficient for a channel at the early site.
- Prior work. Two concurrent precedents for the channel: Xu et al. (arXiv 2611.26075: replacing an expert switches later routing) and
  Ahmed and Bandarkar (arXiv 2612.12529, 2026-12-08: freezing downstream routers removes 31-44 % of an early misroute's damage in OLMoE /
  Qwen1.5-MoE / DeepSeek-V2-Lite, 5-9 % of a late one), the same order as our shares. What this item adds is a measurable predictor (how
  much the routing encodes the label) and the content x routing interaction.
- Caveats: cross-cell correlations are carried mostly by model contrasts (Qwen3 vs the rest); within a model the predictors track the
  channel only roughly (Spearman of the flip share with the channel: Qwen3 0.45, Mixtral-8x7B 0.29 over 8 cells each); the number label
  exists only for SVA; LLaMA-MoE's freeze unit is layer 0 on SVA (Phase 10) but layers 0-2 on l_ioi / l_prop (this item).

## X3. Matched-parent games: does cutting a dense MLP into experts create the early-site coalition, or inherit it?

**Question.** Phase 10: the dense parent Llama-3-8B-Instruct's layer-0 MLP at the changed noun carries 0.93 of the SVA difference as one
unit; LLaMA-MoE v2 top-2 (the same 14,336 neurons cut into 8 experts of 1,792) has no single carrier (L0E5 0.17, L0E4 0.11, L1E3 0.22,
whole layer 0 0.70, non-additive), and the top-1 + residual model moves the site into the always-on residual MLP (0.62). Is the
non-additivity created by the cut (routing, the x4 output scale, SFT), or does the same coalition already exist among the same neurons
inside the parent's MLP, hidden because the parent's MLP is patched as one unit?

**Partition recovery** (`scripts/relp_p11_moe_map.py`, CPU). For every MoE neuron at layers 0-2 the parent neuron with the largest
gate-row cosine; checked against the up rows and the down columns. Both checkpoints: a perfect bijection at every layer (every parent
neuron matched exactly once), gate-row cosine median 0.989-0.994 (minimum 0.94), runner-up median 0.09-0.21 (maximum 0.82), and the
gate / up / down argmaxes agree for 100 % of neurons. So each expert is a recovered set of parent neurons despite SFT. The two
checkpoints use different partitions (a top-2 group shares 36-79 % of its neurons with its best-matching group of the residual model; the
residual MLP's 1,792 neurons come from all eight top-2 groups).

**What ran** (`scripts/relp_p11_moe_games.py`; 4 SVA tasks x the first 40 discovery pairs, as Phase 10 X8):
- `moe`: LLaMA-MoE top-2 and top-1 + residual; players = experts routed at the changed noun in A or B at layers 0-2 (the residual MLP is a
  player at every layer); all 2^n subsets when n <= 12.
- `parent`, game `routed`: the parent with exactly the neuron groups of the MoE game's players (same pair, same layers).
- `parent`, game `all`: the parent's 8 groups of layer 0 (each partition) + the whole layer-1 MLP + the whole layer-2 MLP (10 players,
  exhaustive); the layer-0 groups together = the whole layer-0 MLP.

**Results** (`results/tables/relp_moe_p11_moe_x3x4.md`; ratios of sums over 160 pairs; Harsanyi shares of v(N); GPU 0.2 h):

| game | v(N) / D | sum of singles | largest single | order-2 dividends | order >= 3 | profile (size 0 / 1/2 / 1) | best 3 units |
|---|---|---|---|---|---|---|---|
| LLaMA-MoE top-2, experts | 0.92 | 0.62 | 0.47 | +0.73 | -0.34 | 0.65 / 1.20 / 0.92 | 1.05 |
| parent, the same neuron groups (top-2 partition) | 0.65 | 0.61 | 0.56 | +0.74 | -0.35 | 0.63 / 1.15 / 1.04 | 0.99 |
| parent, all 8 layer-0 groups + whole L1 + L2 MLPs (top-2 partition) | 0.97 | 0.50 | 0.45 | +1.29 | -0.79 | 0.64 / 1.38 / 0.64 | 0.97 |
| LLaMA-MoE top-1 + residual, experts | 0.98 | 0.71 | 0.70 | +0.86 | -0.56 | 0.71 / 1.28 / 0.65 | 1.09 |
| parent, the same neuron groups (residual partition) | 0.79 | 0.22 | 0.19 | +0.83 | -0.05 | 0.22 / 1.08 / 1.54 | 0.91 |
| parent, all 8 layer-0 groups + whole L1 + L2 MLPs (residual partition) | 0.97 | 0.21 | 0.16 | +1.78 | -0.99 | 0.41 / 1.59 / 0.51 | 0.96 |

- **The parent's one-unit layer-0 MLP is itself a coalition of neuron groups.** Patched whole it carries 0.93 of D (Phase 10); split into
  the 8 groups of either partition, the groups' single patches sum to only 0.21-0.50 of the joint value, the pairwise Harsanyi dividends
  carry +1.29 / +1.78 of v(N) and the higher orders -0.79 / -0.99 (complementary pairs, redundant at the top: a threshold game). The
  per-size profile rises from 0.41-0.64 to 1.38-1.59 and falls to 0.51-0.64, the Mixtral-8x22B pattern of Phase 10. So the "one unit" of
  a dense model is a unit only because it is patched as one.
- **The top-2 MoE inherits this structure; the cut does not create it.** Played over the same neuron groups, the parent's game and the
  MoE's expert game have the same Harsanyi structure (singles 0.61 vs 0.62 of v(N), order-2 +0.74 vs +0.73, order >= 3 -0.35 vs -0.34,
  near-identical profiles), and the same neuron set carries most of it: parent group G5 (Shapley 5.2 logits in the all-groups game,
  single patch 3.5) is MoE expert E5 (Shapley 3.0, single 2.3). What the cut changes is who is present for a given token and how much each
  present group writes: E5 is routed for only part of the nouns (a player in 103 of 160 pairs), E4 always; the routed experts carry 0.92
  of D (their parent groups 0.65, because the parent also runs the other six groups); and part of the effect moves to layer 1 (E3:
  Shapley 2.0, single 1.6; the parent's whole layer-1 MLP 1.0 / 0.2).
- **The top-1 + residual MoE re-concentrates it.** The always-on residual MLP alone restores 5.5 logits (single patch; Shapley 5.8, 0.70
  of v(N)); the same 1,792 neurons inside the parent restore 1.2 alone (Shapley 3.7). Training with an always-on shared expert (SFT; the
  routed experts' output is a fixed 4 x E(x) of one expert) turned a member of a coalition into a near-single carrier.
- Answer: cutting a dense MLP into experts does not create the early-site coalition; it is present among the parent's neurons and
  inherited by partitioned top-2 experts, which only expose it (single expert patches then miss it, as in the parent's neuron groups).
  An always-on shared expert can absorb it into one unit. Mixtral-8x7B's single carrier L0E002 (a full copy of Mistral-7B's MLP0) is
  the copy case: a copied MLP keeps the parent's whole unit, so no coalition is exposed.
- Caveats: one family, SFT-only checkpoints (no pre-SFT LLaMA-MoE); the parent games use the parent's own residual stream, so the
  routed-group game is not the MoE's forward pass with the other groups removed; 40 pairs per task.

## X4. Neuron coalitions inside a dense layer-0 MLP

**Question.** In Qwen3-4B and Llama-3.1-8B the layer-0 MLP at the changed noun carries 0.90-1.00 of the early effect as one unit (Mistral-7B
0.33, with layers 1-2 completing a threshold game). Inside that unit, is the effect an additive bundle of a few neurons, or a threshold /
AND coalition of many (as superposition and distributed early features predict)?

**What ran** (`scripts/relp_p11_moe_games.py neurons`; 4 SVA tasks x 40 pairs): (1) exact single-neuron patches of a candidate pool (the
top 64 layer-0 neurons at the noun by |IG over the inputs| in both forms and by |RelP|, Phase 10 `p10_neurons`); (2) a game with players
= the top 8 neurons by mean exact effect + the top 8 by signed IG (union) + "the rest of the layer-0 MLP" as one player (sampled plan:
singles, leave-one-out, all pairs and leave-two-out sets, 100 antithetic permutations); (3) an exact sub-game of the top 10 neurons (all
1,024 subsets, 20 pairs per task); (4) budget curves: the value of the top-k neurons (k = 1 ... all) by exact or IG ranking.

**Results** (`results/tables/relp_moe_p11_moe_x3x4.md`; 4 tasks x 40 pairs; GPU 0.4 h):

| | Qwen3-4B | Llama-3.1-8B | Mistral-7B |
|---|---|---|---|
| whole layer-0 MLP / D (v(N) of the game) | 0.99 | 0.91 | 0.33 |
| largest exact single-neuron patch (logits; D = 5.8-9.9) | 0.01-0.04 | 0.06-0.17 | 0.02-0.03 |
| sum of all positive single-neuron effects in the ~80-100 candidates (logits) | 0.07-0.24 | 0.12-0.26 | 0.08-0.42 |
| game (13-14 named neurons + rest): sum of singles / v(N) | 0.11 | 0.04 | 0.05 |
| ... Shapley share of the named neurons / of the rest | 0.58 / 0.42 | 0.28 / 0.72 | 0.29 / 0.71 |
| top-k by IG over the inputs, share of the MLP's effect, k = 8 / 16 / 32 / 64 | 0.20 / 0.55 / 0.83 / 0.92 | 0.47 / 0.67 / 0.85 / 0.98 | 0.05 / 0.08 / 0.18 / 0.31 |
| neurons for 50 % / 80 % (IG order) | 16 / 32 | 16 / 32 | 128 / 256 |
| same, ordered by exact single-neuron effect | 64 / 128 | 64 / 64 | 256 / 512 |
| exact sub-game of the 10 best single neurons: joint value / D; order >= 3 share of the dividend mass | 0.04; 0.98 | 0.21; 0.97 | 0.01; 0.98 |

- **The dense one-unit site is a threshold coalition of tens of neurons.** No neuron does anything alone: the best single neuron moves
  F by at most 0.2-2 % of D, and all positive single effects of the ~90 candidates add up to 1-5 % of D. Yet 16 neurons chosen by IG over
  the inputs restore 55-67 % of the layer-0 MLP's effect and 32 restore 83-85 % (Qwen3-4B, Llama-3.1-8B). Ranked by their own single
  patches the same budget restores almost nothing (Qwen3-4B, top 32: 0.07), and the ten best single neurons jointly restore 0.01-0.21
  of D, with 97-98 % of their Harsanyi dividend mass at order >= 3. This is the coalition structure of the expert-level sites, one level
  down, and the reason why a neuron ranking from single patches fails where a path method (which moves all neurons together) works.
- Mistral-7B's layer-0 MLP (0.33 of D, the start of its layer 0-2 threshold game) is spread over more neurons (128 / 256 for 50 / 80 %)
  and contains opposing writers: the helpful top 512-8192 neurons overshoot the whole MLP 1.4-2.5x, so the whole-MLP value is a net of
  helpful and harmful neurons.
- Reading for the MoE results: the early feature is distributed over tens of neurons in every dense parent we looked at; whether an MoE
  shows one carrying expert or a coalition of experts then depends on whether those neurons land in one expert (Mixtral's E002 = a full
  copy of Mistral's MLP0; LLaMA-MoE's residual MLP after training) or are split over several (LLaMA-MoE top-2; Qwen3-30B-A3B's
  fine-grained experts). This is consistent with superposition and distributed early features (Gurnee et al. 2023: early layers use sparse
  combinations of neurons; Fact Finding: the early-MLP lookup is "not localisable to specific neurons").
- Caveats: the candidate pool is the top 64 neurons of three attribution scores, so a neuron outside it is only in "the rest"; single
  neuron effects of a few hundredths of a logit are close to the bf16 resolution of a single patch, which strengthens, not weakens, the
  "nothing alone" reading.

## X6. Keep / remove with the routing held at the unablated run

**Question.** Phase 10's faithfulness tests (keep: everything but the selected units at the mean; remove: the selected units at the mean)
recompute the routing after the ablation. Mean-ablating many units changes the residual stream and therefore which experts later
layers choose. Is the router part of what these tests measure? The direct test holds the routing at the unablated run.

**What ran** (`scripts/relp_p11_moe_x6.py`): Qwen3-30B-A3B, Mixtral-8x7B, OLMoE; SVA (4 tasks; Phase 9 labels and per-position means) and
l_ioi, e3_e2a (role units, calibration class means; Phase 10 X1 labels); rankings RelP (|value| and signed), exact (signed), IG over
the inputs (8-step path-integral form, signed; SVA also the standard form) and matched random sets; K = 5 / 20 / 50. Routing variants:
live (recomputed), hold (top-k sets and weights of the unablated run A at every layer and position), hset (A's sets, weights
recomputed on them). Each variant is normalised by its own all-ablated reference. RouteHold check: holding the routes of an identical
unablated run reproduces it bit for bit (`results/relp_p11/moe/x6/check_qwen3_simple.json`).

**Results** (`results/tables/relp_moe_p11_moe_x6.md`; normalised keep / remaining share after removal, mean over the four non-random
rankings; SVA = mean of 4 tasks; l_ioi / e3_e2a role units; GPU ~1.5 h incl. re-runs):

| model, task | keep K = 5 / 20 / 50: live -> hold | remove (remaining) K = 5 / 20 / 50: live -> hold | top-k sets switched under live keep / remove |
|---|---|---|---|
| Qwen3 SVA | 0.13 / 0.31 / 0.70 -> 0.21 / 0.43 / 0.73 | 0.64 / 0.34 / 0.16 -> 0.61 / 0.33 / 0.14 | 168 / 71 |
| Qwen3 l_ioi | 0.08 / 0.23 / 0.27 -> 0.09 / 0.29 / 0.34 | 1.13 / 0.94 / 0.84 -> 1.18 / 0.95 / 0.83 | 695 / 136 |
| Qwen3 e3_e2a | 0.00 / 0.01 / 0.01 -> 0.00 / 0.01 / 0.03 | 0.75 / 0.58 / 0.43 -> 0.75 / 0.57 / 0.43 | 814 / 143 |
| Mixtral-8x7B SVA | 0.01 / 0.08 / 0.58 -> 0.06 / 0.19 / 0.60 | 0.64 / 0.30 / 0.09 -> 0.68 / 0.32 / 0.11 | 44 / 17 |
| Mixtral-8x7B l_ioi | 0.00 / -0.01 / -0.41 -> 0.00 / -0.01 / -0.40 | 0.85 / 0.54 / 0.14 -> 0.87 / 0.56 / 0.17 | 385 / 18 |
| Mixtral-8x7B e3_e2a | 0.00 / 0.00 / 0.01 -> 0.00 / 0.00 / 0.01 | 0.71 / 0.40 / 0.17 -> 0.71 / 0.46 / 0.20 | 468 / 15 |
| OLMoE SVA | 0.17 / 0.65 / 0.99 -> 0.22 / 0.62 / 0.95 | 0.49 / 0.20 / 0.05 -> 0.44 / 0.16 / 0.04 | 43 / 13 |
| OLMoE l_ioi | 0.31 / 0.57 / 0.71 -> 0.26 / 0.53 / 0.66 | 0.69 / 0.45 / 0.34 -> 0.69 / 0.46 / 0.35 | 214 / 21 |
| OLMoE e3_e2a | 0.01 / 0.02 / 0.06 -> 0.01 / 0.02 / 0.07 | 0.60 / 0.32 / 0.17 -> 0.59 / 0.32 / 0.17 | 251 / 19 |

(Matched random sets change by <= 0.03 under hold. Switch counts = top-k sets per row that differ from the unablated run, live routing.)
- **The router re-routes heavily under mean ablation** (Qwen3: 168 switched top-k sets per SVA row under keep, 700-800 on the longer
  non-SVA prompts), but **holding the routing at the unablated run changes the tests only a little**: keep (faithfulness) rises by
  +0.05 to +0.13 at K = 5-20 on SVA in Qwen3 and Mixtral-8x7B and by <= +0.07 elsewhere; the remaining share after removal moves by
  <= 0.06 in every cell. Holding only the top-k sets (hset) gives the same numbers as holding sets and weights (|difference| <= 0.03,
  0.06 once in OLMoE): what matters is which experts are chosen, not their weights.
- **The low faithfulness of small circuits is not a routing effect.** Where keep collapses (Mixtral-8x7B SVA 0.01-0.08 at K <= 20;
  every e3_e2a cell <= 0.03; Mixtral l_ioi <= 0), it stays collapsed with the routing held (0.06-0.19; <= 0.07; <= 0). This is the direct
  test of Phase 10's indirect conclusion ("routing switches do not explain the keep collapse"; freezing the rest at the mean does).
- **The direction of the router's effect depends on the model.** In Qwen3 and Mixtral re-routing after ablation hurts the kept circuit
  (holding helps keep and, in Qwen3, completeness); in OLMoE it helps (holding lowers keep by 0.03-0.06 on SVA K >= 20 and on l_ioi, and
  lowers the remaining share after removal by 0.01-0.05 on SVA): OLMoE's later routing partly compensates for the ablation, a
  self-repair through the router.
- **But the router does enter the method comparison on SVA faithfulness.** Holding the routing helps the sets chosen by RelP and by
  exact single patches far more than IG's (keep at K = 5 / 20, live -> hold: Qwen3 RelP 0.14 / 0.27 -> 0.24 / 0.48, exact 0.13 / 0.27 ->
  0.24 / 0.48, IG over the inputs 0.13 / 0.36 -> 0.15 / 0.36; Mixtral-8x7B RelP 0.00 / 0.05 -> 0.08 / 0.20, IG 0.01 / 0.09 -> 0.04 / 0.16),
  so in Qwen3 at K = 20 the order flips (live: IG ahead by 0.09; held: RelP / exact ahead by 0.12). A plausible reading (not tested): RelP's and exact patching's
  small sets are late writers whose own top-k choice the mean-ablated rest disturbs; IG's sets include early units that act by steering
  later routing, which a held router makes useless in both conditions. Elsewhere the best ranking is the same under live and held
  routing in 40 of 48 (model, task, test, K) cells, and the exceptions are cells where every ranking is near 0. So a faithfulness
  comparison on an MoE should state whether the router is live; Phase 10's conclusions (live router) stand as stated for that setting.
- Concurrent work: Ahmed and Bandarkar (arXiv 2612.12529) freeze downstream routers after an early misroute and remove 31-44 % of its
  damage; under mean ablation of most units the comparable share here is small (keep +0.05-0.13 of the paired difference at most).

## X8. Routing-only pass on a generic corpus

`scripts/relp_p11_moe_corpus.py`: the Phase 10 X7b windows (CPython code, WMT14 English / German; 1,000 windows of 24 tokens per corpus,
BOS where the model's manifests use it), cut with each model's tokenizer; top-k ids and routing probabilities at every layer and token for
Qwen3-30B-A3B, Mixtral-8x7B, OLMoE and both LLaMA-MoE v2 checkpoints (`results/relp_p11/moe/corpus/<model>/routes.pt`). Used in A3 (a).

Result: 5 models x 3,000 windows, every layer and token, top-k ids and probabilities; 16-112 s per model (GPU 0.1 h). The X7b scan
already held the ids for Qwen3 / Mixtral / OLMoE; the new runs add the weights and the two LLaMA-MoE checkpoints. Statistics: A3 (a).

## What this says about how MoEs work

1. **Where an early feature lives.** In every dense model examined the early feature at the changed noun is written by the first MLP as
   a threshold coalition of tens of neurons: no neuron matters alone (<= 2 % of D), 16-32 together restore 55-85 % (X4). Patched whole,
   that MLP looks like one unit. An MoE inherits this coalition and does not create it: cut into partitioned experts (LLaMA-MoE top-2) the
   same neuron groups have the same Harsanyi structure as experts as they had inside the parent (X3), so single-expert patches miss
   it exactly as single neuron-group patches miss it in the parent. What decides "one expert or a coalition" is where the coalition's
   neurons end up: in one copied MLP (Mixtral-8x7B L0E002, a copy of Mistral's MLP0) or an always-on shared expert after training
   (LLaMA-MoE's residual MLP: 5.5 logits alone, vs 1.2 for the same neurons in the parent) they form one unit; split over partitioned or
   fine-grained experts (LLaMA-MoE top-2, Qwen3-30B-A3B) they form a coalition of experts.
2. **Routing as a channel, and what predicts its size.** Some MoEs write the label into the routing decision itself (Qwen3: L2E115 is
   routed at the noun iff it is plural; 0.8-1.5 bits of number information in later routing), and there the early effect travels
   through later expert choice (87-95 % of RelP's early-site gap on SVA). Others re-route between the twins without encoding the label
   (Mixtral-8x7B / 8x22B, LLaMA-MoE: 0.02-0.38 bits) and have little or no channel. Across 32 cells the channel's size tracks how much the
   routing encodes the label (Pearson 0.93 on SVA) and how much the routing decisions alone restore (Spearman 0.78), but routing alone
   restores at most 0.27 of the difference: the channel is an AND of the early write and the later switch (A4).
3. **The router under ablation.** Mean-ablating most units makes the router re-route hundreds of top-k sets, yet holding the routing
   changes faithfulness / completeness by <= 0.13; the collapse of small-circuit faithfulness is not a routing effect (X6). The direction
   is model-specific (Qwen3 / Mixtral: re-routing hurts the kept circuit; OLMoE: it partly repairs the ablation), and a held router
   favours late-writer selections (RelP, exact) over IG's on SVA faithfulness, so faithfulness comparisons on MoEs must state whether the
   router is live.
4. **Pairs of experts.** Observational pair statistics do not predict causal pair interactions: co-routing (within a layer weak; across
   layers strong in Qwen3, OLMoE and LLaMA-MoE, nearly absent in Mixtral) and label synergy correlate with causal synergy at |Spearman| <=
   0.1 in the fine-grained models and only with its magnitude, negatively, in the top-2 models; even for shards of one MLP (LLaMA-MoE) the
   relation stays weak. Where the early site is an order >= 3 coalition (Qwen3) no pairwise statistic can see it (A3).
5. **Good / bad for interpretability, from these items.** Good: discrete experts make exact games tractable, and a matched dense parent
   with a recoverable partition (bijection, cos 0.99) allows a controlled inherited-vs-created test. Bad: a feature can be split over
   experts so that no expert matters alone; the router adds a content x routing interaction that frozen-router attribution cannot see and
   that pairwise routing statistics do not reveal; and a live router changes faithfulness comparisons between methods.
