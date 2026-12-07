# Phase 10, mechanisms (agent p10-mech): the Mixtral L0E002 replication and follow-ups, rules, the early site, routing statistics

Items X3 / X3b, A5, A6, A7, A9 and A11 of `docs/relp_moe_phase10_plan.md` (sections 6-7, coordinator additions 2026-11-24).
Written 2026-11-24. All GPU code of this section runs **outside our engines**: plain transformers module classes in the
authors'-code environment (`/home/ubuntu/ext/TransluceAI_circuits/.venv`: transformers 4.57.3, torch 2.9.0), one decoder layer on
the GPU at a time from the safetensors, bf16, eager attention, forward hooks; no import of `moetrace` (checked at run time, stored
in every `run_meta.json`). GPU used: about 10 minutes in short `p10-mech-*` jobs (`logs/gpu_queue.log`). Everything else is CPU
analysis of results already on disk.

## Summary

1. **X3 verdict: the Mixtral-8x7B L0E002 effect is real, not an engine bug.** Re-implemented from scratch with transformers hooks,
   swapping expert 2's layer-0 contribution at the changed token restores 0.90-0.98 of the paired difference (9.75 / 8.08 / 6.20 /
   7.60 logits on simple / nounpp / rc / within_rc), per pair Pearson 0.999 against our engine (mean difference <= 0.03 logits). The
   co-routed expert, the whole layer-0 MoE output without E002, layer-0 attention and the embedding's skip path each restore <= 0.03.
2. **X3b: what it is.** E002 is Mixtral's layer-0 expert for common nouns: it takes both forms of all 300 competent nouns of a
   302-noun test and carries >= 90 % of the difference for 97.7 % of them. It is **sufficient but not necessary** (knocking it out,
   zero or re-route, leaves the difference at 1.00). It is **not uniquely capable**: forced onto another layer-0 expert, the noun's
   number is carried by that expert (0.16-0.88, in the order of each expert's remaining similarity to Mistral-7B's MLP0, Spearman 0.98),
   and the model still agrees. All eight layer-0 experts are Mistral-7B's MLP0 neuron for neuron; E002 is the least drifted. Raising
   layer-0 k from 2 to 4 lowers E002's share from 0.96 to 0.70 without changing the model; without `<s>` the effect stays (0.86-0.98)
   and the noun never carries a massive activation.
3. **A6: concentration is decided by how the number difference is divided among the routed experts, not by top-2 or by routing
   agreement.** Mixtral-8x7B: same top-2 set in only 39-55 % of SVA pairs, E002 carries 0.98 of the layer in both classes and writes
   0.53-0.66 of the residual difference. Mixtral-8x22B (also top-2 of 8): no expert carries it even with identical sets (best single a
   median 0.01-0.03 of the layer); the write is split between the fixed slot E7 (0.19), the second slot (about 0.3) and the embedding
   (0.50). Because the decision is a step function of the early signal, a part below the step restores almost nothing.
4. **A5: the half rule makes sense inside an expert exactly as in a dense MLP; for the routing product, frozen weights ("LRP-all")
   are as good as any alternative at one point.** Without the half rule on SiLU(g) * u the top-20 overlap with exact patching falls in
   all seven models (MoE mean 0.91 -> 0.76, dense 0.91 -> 0.85, Llama-3.1-8B 0.90 -> 0.86) while late writers become calibrated (slope
   1.11 -> 1.00). The product rule through the routing weights, a uniform three-way split and a soft top-k boundary change nothing at
   one point (top-20 0.89-0.91); on the 8-step path the gradient through the weights helps only Qwen3 (held-out rescue at K = 20 0.96
   vs 0.89). On the ten step-4 tasks the plain gradient ranks better than RelP (top-20 0.79-0.89 vs 0.64-0.76).
5. **A9: routing statistics do not select causally important units.** Routing frequency and mean weight correlate with |exact effect|
   only through screening (Spearman 0.6-0.7, Pearson 0.2-0.3); their top-20 lists share 0.01-0.34 of their units with exhaustive
   patching on SVA (RelP 0.86-0.96), and a top-20 chosen by weight would restore 0.02-0.36 of the held-out difference in Qwen3,
   Mixtral-8x22B and OLMoE vs 0.59-1.12 for exact / RelP lists (additive estimate). Exception: Mixtral-8x7B, where L0E002 is also the
   most heavily weighted expert. Consistent with Engmann et al. (arXiv 2606.10703).
6. **A7: L0E002 is distinct from the literature's Mixtral "super expert".** Layer 1 expert 3 takes `<s>` in every prompt (probability
   0.90) and builds the massive activation there (residual norm 35 -> 2,995). Zeroing it removes the activation and lowers the SVA
   difference only to 0.93; re-routing `<s>` to other experts collapses it (0.02, accuracy 0.18). Paired methods give it zero by
   construction; unpaired RelP ranks Qwen3's super experts first (agent p10-gran). The dossier (section 4) collects all evidence.
7. **A11:** marked caveat notes in the Phase 9 report (the early-site share mixes layers, with per-layer ratios; route-switch counts
   include positions before the patch) and one note plus five pointers in the Phase 8 report.

## 1. X3: the L0E002 swap replicated outside our engines

`scripts/relp_moe_p10_l0e002_hf.py` -> `results/relp_p10/l0e002/hf/`; comparison `scripts/relp_moe_p10_l0e002_compare.py` ->
`results/tables/relp_moe_p10_l0e002_hf.md`, `results/figures/relp_moe_p10_l0e002_hf_scatter.png`.

**Set-up.** First 40 discovery pairs of each SVA task (`data/relp_sva/mixtral_paper_v1`, `<s>` kept as in Phase 7); A = input_ids,
B = reference_ids, F = logit(A's verb) - logit(B's verb) at the last position (fp32 readout as the engine). Every swap is at layer 0
at the changed token t; later layers run naturally. Denoise (input B, source A; rescue = F(B <- A) - F_B) and noise (input A,
source B; disruption = F_A - F(A <- B)). Per-slot contributions c_e = w_e E_e(x) are captured with hooks on the expert modules and
mapped back to tokens with the block's own routing; recomposing them in the HF loop's order reproduces the block output bitwise
(max |diff| 0 in all four tasks), and embedding + attention + MoE = layer-0 output bitwise.

**Semantic choices** (documented in the script header):
- *E002 swap, engine semantics*: the MoE output at t rebuilt from zeros in ascending expert order with E002's contribution taken
  from the source run (0 if not routed there; added if routed in the source only), the others live. *E002, add-difference*:
  output + (c_2^src - c_2^live) in fp32. The two agree to 0.001-0.003 of the difference.
- *Co-routed expert*: every other expert routed at t in A or B, swapped the same way (the table reports the larger one per pair).
- *Whole layer-0 MoE output* at t from the source; *whole MoE except E002*: every routed expert from the source but E002 live.
- *Attention component*: residual after layer 0 at t += attn_src - attn_live (MoE untouched); *attention natural*: attention output
  swapped and the layer-0 MoE recomputed on the new residual. *Embedding component*: residual after layer 0 += emb_src - emb_live
  (the skip path only; layer 0 itself sees the live token). *Input swap*: the token itself (= the source run; sanity check).

**Result** (share of F_A - F_B; denoise / noise):

| condition | simple | nounpp | rc | within_rc |
|---|---|---|---|---|
| E002 swapped (engine semantics) | 0.982 / 0.985 | 0.975 / 0.983 | 0.904 / 0.912 | 0.960 / 0.937 |
| E002, add-difference | 0.983 / 0.985 | 0.975 / 0.982 | 0.904 / 0.914 | 0.961 / 0.940 |
| co-routed expert (larger one) | 0.004 / 0.003 | 0.004 / 0.004 | -0.000 / 0.007 | 0.002 / 0.001 |
| whole layer-0 MoE except E002 | 0.004 / 0.003 | 0.000 / 0.001 | -0.000 / 0.006 | 0.001 / -0.000 |
| whole layer-0 MoE | 0.985 / 0.987 | 0.987 / 0.996 | 0.937 / 0.946 | 0.980 / 0.969 |
| layer-0 attention, component | 0.001 / 0.001 | -0.000 / -0.000 | -0.000 / 0.003 | 0.001 / -0.001 |
| layer-0 attention, natural | 0.003 / 0.002 | 0.002 / 0.001 | -0.001 / -0.002 | -0.003 / -0.001 |
| embedding, skip path only | 0.011 / 0.014 | -0.002 / 0.000 | 0.014 / 0.014 | 0.027 / 0.018 |
| whole residual after layer 0 | 0.998 / 0.998 | 0.995 / 1.003 | 0.977 / 0.975 | 1.000 / 1.000 |
| input token (sanity) | 0.999 / 0.998 | 1.002 / 1.000 | 0.995 / 1.000 | 1.000 / 1.001 |

**Agreement with our engine, pair by pair** (same pairs, `patch_full`):

| unit | pair x direction | Pearson | mean difference (HF - engine) | SD of the difference |
|---|---|---|---|---|
| E002 | 320 | 0.9991 | -0.000 | 0.097 |
| whole layer-0 MoE | 320 | 0.9993 | -0.002 | 0.090 |
| co-routed experts | 480 | 0.26 (effects ~0, noise only) | +0.012 | 0.087 |
| all matched units pooled | 1,120 | 0.9998 | | |

Base margins agree at Pearson 0.998-1.000 (max |difference| 0.04-0.55, the bf16 batch-shape noise floor; the input-token swap
reproduces the source run's F to within 0.15-0.57 for the same reason).

**What layer 0 writes at the noun** (projection shares of each component on the residual difference after layer 0, Delta h1 =
Delta emb + Delta attn + sum_e Delta c_e, exact in bf16): E002 0.64-0.66 (within_rc 0.53), embedding 0.29-0.43, attention <= 0.01,
each other expert <= 0.04. ||Delta c_2|| / ||h1_B|| = 0.39-0.41 (within_rc 0.33): Phase 7's "41 % of the residual norm" reproduces.
The embedding difference is a third of Delta h1 by projection, yet putting it in alone restores <= 0.03: later layers read the
E002 write, not the token embedding.

**Verdict: real, not a bug.** Independent code, an older transformers / torch, different kernels, the same numbers per pair.

## 2. X3b: what the L0E002 result means

Coordinator additions of 2026-11-24 (from `docs/lit/early_experts.md` section Q5). GPU parts outside our engines:
`scripts/relp_moe_p10_l0e002_x3b.py` (breadth, top-k, forced routing, no BOS; one 140-s pass), `scripts/relp_moe_p10_l0e002_superexpert.py`
(knockouts; 119 s); CPU: `scripts/relp_moe_p10_l0e002_nouns.py`, `scripts/relp_moe_p10_l0e002_upcycle.py`. Tables
`results/tables/relp_moe_p10_l0e002_x3b.md`, figure `results/figures/relp_moe_p10_l0e002_breadth.png`, data `results/relp_p10/l0e002/{x3b,superexpert,upcycle,nouns}/`.

**Part 1, vocabulary breadth: E002 is the layer-0 expert for common nouns, not for 16 lemmas.** 484 common countable English nouns
(hand list; plurals by rule and an irregular table), 302 of them single tokens in both forms under the Mixtral tokenizer, in the
simple-SVA template `<s> The {noun}` with three verb pairs (is / are, was / were, has / have), both orders. Competent (margin >= 1 both
ways): 300 / 302 / 301 nouns.

| | is / are | was / were | has / have |
|---|---|---|---|
| E002 routed for both forms | 1.000 | 1.000 | 1.000 |
| same top-2 set for both forms / partly shared / disjoint | 0.66 / 0.34 / 0 | 0.66 / 0.34 / 0 | 0.66 / 0.34 / 0 |
| whole layer-0 swap (share of the difference) | 0.99 | 0.99 | 0.99 |
| best single-expert swap | 0.98 | 0.98 | 0.98 |
| nouns where one expert carries >= 90 % | 97.7 % | 97.7 % | 97.7 % |
| the best expert is E002 | 100 % | 100 % | 100 % |

- Same-set and partly-shared nouns do not differ (best single 0.97 / 0.98). The seven nouns below 0.9 (coach, attack, board, sock,
  office, lady, family) still have E002 at 0.50-0.68 and the whole layer at 0.98-1.00.
- The test holds the context fixed (`The` before the noun); the SVA tasks put nouns after `that the` (within_rc, position 5) and the
  same routing holds there, while CounterFact subjects (names) spread over experts (A6). So the routing key is the token class
  (common noun), not the position.

**Part 2, necessity: E002 is sufficient but not necessary.** Knockouts at the noun in both sentences (40 pairs x 4 tasks; difference
D = F_A - F_B relative to the unablated one): zeroing E002's contribution 1.00 (lowest pair 0.80); re-routing it (router logit -inf, the
next expert takes the slot) 1.00; zeroing it at every position 0.99; the same for its co-routed partner (1.00 / 1.00). Under knockout
the number reaches the agreement circuit another way (the embedding, which is a third of the layer-0 difference, and later layers): an
OR structure in Heimersheim and Nanda's sense. Under the swap, E002's write from the other sentence overrides it. The swap measures
sufficiency for the pair's difference; a mean- or zero-ablation test (faithfulness / completeness) will rate E002 low.

**Part 3a, top-k at layer 0 only.** Setting layer 0 to k = 1 / 2 / 3 / 4 (weights renormalised as the block does) leaves the model as
it was (D 8.15-8.27, accuracy 0.96-0.97) and the whole-layer swap at 0.97-0.98, while E002's share falls with k: 0.98 / 0.96 / 0.87 /
0.70 (one expert >= 90 % in 93 / 81 / 69 / 46 % of pairs). E002 stays the best expert at every k. So "only two active experts" does
concentrate the effect somewhat (more slots, more experts share the write), but the dominance of one expert survives k = 4.

**Part 3b, forced routing: E002 is not uniquely capable.** At the noun token the router logits of E002 and expert e are exchanged in
both sentences, so e takes E002's slot and weight (0.87). The model still agrees (accuracy 0.96-0.98, D unchanged at 8.2), and the
forced expert's swap restores:

| forced expert | E1 | E3 | E4 | E5 | E7 | E6 | E0 | (natural: E002) |
|---|---|---|---|---|---|---|---|---|
| its swap (share of the difference) | 0.88 | 0.83 | 0.75 | 0.74 | 0.62 | 0.30 | 0.16 | 0.96 |
| whole layer-0 swap | 0.97 | 0.96 | 0.95 | 0.95 | 0.92 | 0.68 | 0.64 | 0.97 |
| matched cosine with Mistral-7B MLP0 (part 4) | 0.35 | 0.39 | 0.34 | 0.32 | 0.31 | 0.28 | 0.26 | 0.42 |

Five of the seven other experts carry most of the number when the router sends the noun to them; the share follows how close each
expert still is to Mistral-7B's MLP0 (Spearman 0.98 over the eight experts). E002's role is a routing fact (the router assigns common
nouns to it) on top of a capability that every lightly-drifted copy of the parent's MLP0 shares.

**Part 4, upcycling: the eight layer-0 experts are Mistral-7B's MLP0, neuron for neuron.** For every expert the best-matching Mistral
neuron of every expert neuron has the same index (0.997-0.999; mutual 0.993-0.997; matched cosine 0.26-0.42 vs 0.12-0.17 for shuffled
weights), as Phase 6 found at layer 20. E002 is the least drifted (0.42; frac of gate rows with cosine > 0.5: 0.25 vs 0.03-0.18).
What they write at the noun (SVA pairs, CPU fp32 forward of layer 0 in both models): E002's singular-plural difference points like
Mistral MLP0's (cosine 0.46-0.48, within_rc 0.37; the other experts' unweighted writes 0.13-0.33; the token embedding's difference 0.14-0.21) and is
about ten times larger in absolute norm (1.18-1.23 vs 0.12), similar relative to the residual (0.40 vs 0.35). Mistral-7B's MLP0 nevertheless
restores only 0.33 of its difference when patched alone (its early site is spread over the embedding and the MLPs of layers 0-2;
Phase 9 / 2026-11-23 18:43Z check), so the upcycled model concentrated in E002 what its parent spreads. The direction later layers
read was not computed separately: the one-point gradient is ~0 at the early site (Phase 8: the decision is a step along the input
path), and the path-integrated attribution is already in Phase 9 (IG over the inputs credits L0E002 with 4.60 logits).

**Part 5, without `<s>`.** Reading the same pairs without the BOS token (add_special_tokens=False): E002 is routed for both nouns in
every pair and its swap restores 0.98 / 0.98 / 0.98 / 0.86 (simple / nounpp / rc / within_rc; with `<s>` 0.98 / 0.97 / 0.91 / 0.96).
Massive activations (largest |coordinate| of the residual after layers 0-3, sentence A): with `<s>` only `<s>` itself (2,976); without
it the first token `The` (832) and, in rc / within_rc, `that` (5,170: a function word, as Sun et al. report for Mixtral). The subject
noun never carries one (largest coordinate <= 15 in either reading), nor do the nounpp prepositions. The L0E002 effect does not
depend on the sink.

## 3. A6: early-site concentration vs routing (the top-2 confounder)

`scripts/relp_moe_p10_early.py` (grids, CPU) and `scripts/relp_moe_p10_early_probe.py` (what each expert writes; GPU, outside our
engines) -> `results/tables/relp_moe_p10_early.md`, `results/figures/relp_moe_p10_early_{classes,share}.png`, `results/relp_p10/early/`.
At the changed token, layers 0-2, discovery pairs, exact single patches (denoise). Routing class: same = the two sentences' top-k sets
at that token are equal; partly; disjoint. W = whole-MoE patch; best = the largest single-expert patch; PR = participation ratio of the
single-expert effects (effective number of experts carrying them).

**Layer 0, SVA (4 tasks pooled):**

| | Mixtral-8x7B (8 / top-2) | Mixtral-8x22B (8 / top-2) | Qwen3-30B-A3B (128 / top-8) | OLMoE (64 / top-8) |
|---|---|---|---|---|
| same top-k set in both sentences | 0.39-0.55 | 0.44-0.88 | 0.09-0.33 | 0.15-0.22 |
| whole layer-0 patch / paired difference | 0.96-0.99 | 0.57-0.87 | 0.56-0.64 | 0.00-0.01 (no site) |
| best single expert / whole layer, same-set pairs | 0.98 | 0.15 (median 0.01) | 0.02 | - |
| best single expert / whole layer, partly shared | 0.98 | 0.12 (median 0.02) | 0.03 | - |
| participation ratio of single-expert effects (median) | 1.01 | 1.5-2.2 | 5.7-6.5 | 5-6 |
| the same expert is the best in | 100 % (E002) | 42-48 % (E7) | 15-19 % | - |
| **what layer 0 writes at the noun** (GPU probe; projection shares of the residual difference after layer 0) | | | | |
| MoE output (all routed experts) | 0.57-0.70 | 0.30-0.49 | 0.25-0.30 | -0.08-0.20 |
| incoming residual (embedding + attention) | 0.29-0.43 | 0.50-0.69 | 0.68-0.74 | 0.81-1.11 |
| the largest single expert | 0.53-0.66 (E002) | 0.19-0.36 | 0.07-0.10 | 0.16-0.17 |
| largest single expert's share of the MoE difference; participation ratio | 0.94; 1.1 | 0.65-0.75; 1.8-1.9 | 0.30-0.35; 4.9-5.4 | 0.42-0.47; 3.5-3.9 |

- **Routing agreement does not decide concentration.** In Mixtral-8x7B the second top-2 slot changes with the noun's number in about
  half of the pairs (E3 / E6 / E7, or E3 / E5 in within_rc), yet E002 carries 0.98 of the layer in both classes. In Mixtral-8x22B no
  expert carries it even when the two sentences use the identical pair of experts: in same-set simple pairs E7 (routed in both) swaps
  1.6 logits and its partner 0.2, while the whole layer swaps about 8. So the Phase 9 reading of 8x22B ("number is partly carried by
  which second expert is chosen", report 3.3) is incomplete: the one-sided second slot occurs, but it is not what spreads the effect.
- **Top-k alone does not decide it either** (same 8 experts and top-2 in 8x7B and 8x22B; the layer-0 top-k experiment of X3b part 3
  changes k inside 8x7B directly).
- **What decides it is how much of the read difference one expert writes.** In Mixtral-8x7B one expert writes two thirds of the residual difference after layer 0 (E002: 0.53-0.66; the whole MoE
  0.57-0.70, the embedding the rest), and its swap restores 0.90-0.98. In Mixtral-8x22B the MoE writes only half of it (0.30-0.49),
  split between the fixed slot E7 (0.19 of the residual difference in pairs where the sets are identical; ||Delta c|| / ||h|| 0.13)
  and the second slot (E3 or E5, 0.30-0.31 in the same pairs); no expert writes more than about a third, and the best single swap restores a median
  0.01-0.03 of the layer's effect. The two top-2 models therefore differ in how the number difference is divided among the routed experts
  and the embedding, not in k or in whether the sets coincide. In the top-8 models the write is spread further (participation ratio
  of the experts' shares of the MoE difference 3.5-5.4 vs 1.1 in 8x7B).
- **Why a part does nothing on its own.** The decision is close to a step function of the early signal (Phase 8: 84-92 % of the change
  of F happens within one eighth of the straight path from B to A). A patch that moves the residual only part of the way stays below
  the step and restores almost nothing; a patch that carries most of the read difference crosses it. Joint effects at the early site
  are therefore strongly super-additive whenever the write is split (8x22B: best single 0.02 median, whole layer 0.6-0.9), which is
  also why IG (which moves all units together) finds these units and single patches do not (Phase 9 2.4). The Shapley / all-subset
  reference at the early site (X8, agent p10-methods) will quantify the interaction.
- **Other tasks (Mixtral-8x7B):** the layer-0 site is shared. One expert carries >= 90 % of the layer in 14-17 % of pairs (SVA 97 %);
  E002 stays the best expert on binding (96 % of pairs) and entity -> attribute (83-91 %), E6 on attribute -> entity, E7 on antonyms,
  E1 / E2 on CounterFact and two-hop, where the two sentences share their top-2 set in only 7-21 % of pairs (names and city pieces).
- **Qwen3 and OLMoE.** Qwen3's layer-0 site is spread over its 8 routed experts and carried by later routing (Phase 8); its MoE writes
  only 0.25-0.30 of the residual difference after layer 0 (the embedding 0.68-0.74), the largest expert 0.30-0.35 of the MoE difference.
  OLMoE's MoE writes 0.19 of it (embedding 0.82) and the later layers read the embedding, so the layer-0 patch does nothing (0.01).
- **Dense analogues** (whole layer-0 MLP patch at the noun / paired difference): Qwen3-4B 0.99, Llama-3.1-8B 0.92, Mistral-7B 0.33
  (layers 1-3 add <= 0.04 each everywhere). A large layer-0 FFN site is common in dense models; what is MoE-specific is whether one
  expert or several write it.

## 4. A7: the L0E002 dossier

All evidence on Mixtral-8x7B's layer-0 expert 2 in one place (0-based indices; literature in `docs/lit/early_experts.md`).

| # | evidence | source | what it shows |
|---|---|---|---|
| 1 | Our streamed engine's forward is bit-identical to native transformers for the same batch; every SVA verify gate passes | Phase 7 (`relp_moe_sva.md`, `docs/relp_moe_stream_notes.md`) | the base runs are right |
| 2 | L0E002 is routed for the noun in both sentences of 100 % of SVA pairs; its single swap restores 9.9 / 7.6 / 5.8 / 7.5 logits (0.92-0.98 of the difference); its write differs between the two numbers by ~41 % of the residual norm | Phase 7 section 5; Phase 9 1.2 (`relp_moe_p9_l0.md`) | one expert, one token, the whole SVA difference |
| 3 | With later routing and attention patterns frozen the effect stays (9.13 / 6.78 / 5.19 / 5.46 logits) | Phase 7 diagnostics | not a routing cascade |
| 4 | RelP gives it 1-2 % of the exact effect; the gap is the expert's own nonlinearity and higher-order terms 52-69 %, the half rule 15-27 %, attention 5-20 %, routing ~1 % | Phase 8 2.8 | why first-order attribution misses it |
| 5 | Five patch semantics at the patched site (full swap, renormalised, content only both-routed / all-live, routing moved) give the same Mixtral curves (within 0.015): E002 is routed in both runs, so its effect is content | Phase 8 2.1b | not an artefact of how the swap is defined |
| 6 | The older Phase-1-6 engine agrees with the new one on CounterFact (whole-layer rescues r 1.000; experts with >= 30 pairs r 0.977 / 0.994) | Phase 8 3.6 | engines agree, but only at the final position, not at layer 0 |
| 7 | Other tasks: L0E002 restores 0.47-0.56 on binding / entity -> attribute; 0.41 logits on CounterFact (routed in 48 % of pairs), 1.14 on two-hop; there the early site is shared by several layer-0 experts | Phase 9 1.2, 4.3; A6 here | a token-type expert, not an agreement expert |
| 8 | IG over the activations finds it (1.25 of the layer 0-2 site), IG over the inputs gives it 4.60 of its 7.68 logits; single-point methods 0.00-0.02 | Phase 9 2.1; A11 note | interpolation recovers it |
| 9 | Mixtral-8x22B (also 8 experts, top-2) has the site (whole layer 0.57-0.87 of the difference) but no single expert carries it, even in pairs whose two top-2 sets are identical | Phase 9 3.3; A6 here | top-2 alone does not make one expert carry it |
| 10 | Dense analogues: the whole layer-0 MLP at the noun restores 0.99 (Qwen3-4B), 0.92 (Llama-3.1-8B), 0.33 (Mistral-7B, Mixtral's dense parent) of the difference | Phase 9 4.5; this section (`results/relp_p10/early/layer_sites.parquet`) | the first FFN as "extended embedding" is common in dense models; Mistral-7B spreads it |
| 11 | **Outside-engine replication**: E002 swap 0.90-0.98, per-pair Pearson 0.999 with the engine, mean difference <= 0.03 logits; co-routed expert, layer-0 attention, embedding skip path <= 0.03 each | X3, section 1 | **not a bug** |
| 12 | **Not necessary**: knocking E002 out at the noun (zero, or re-route to the next expert) leaves the paired difference at 1.00 of base (min 0.80 over pairs); at every position 0.99; the co-routed partner the same | X3b part 2, section 2 | sufficient under the swap, redundant under knockout (an OR structure) |
| 13 | **Upcycled**: all eight layer-0 experts are Mistral-7B MLP0 neuron for neuron (best match = same index 0.997-0.999); E002 is the least drifted (matched cosine 0.42 vs 0.26-0.39); its number write points like Mistral MLP0's (cosine 0.46-0.48; other experts 0.13-0.33) and is ten times larger in norm | X3b part 4 | E002 is the parent's MLP0 for this token class |
| 14 | **Vocabulary breadth**: E002 takes both forms of every one of 300 competent common nouns; one expert (E002) carries >= 90 % of the difference for 97.7 % of them, regardless of whether the second slot changes with number | X3b part 1 | a token-class expert for common nouns |
| 15 | **Top-k and forced routing**: with layer-0 k = 1-4 E002's share is 0.98 / 0.96 / 0.87 / 0.70 (model unchanged); forced onto another expert, the noun's number is carried by that expert (0.16-0.88, ordered by its similarity to Mistral MLP0, Spearman 0.98) and the model still agrees | X3b part 3 | top-2 sharpens the concentration but does not create it; E002's role is where the router sends nouns |
| 16 | **Without `<s>`**: E002 still carries 0.86-0.98; no massive activation at the noun with or without `<s>` (massive activations sit at `<s>`, or without it at `The` and `that`) | X3b part 5 | independent of the attention sink |
| 17 | Literature: no report of a single layer-0 expert carrying a token-level counterfactual in any MoE; no mechanistic SVA study of an MoE; the known special Mixtral expert is layer 1 expert 3 at the first token (Su et al. 2026, arXiv 2507.23279; Cui & Yao 2024; Zhang et al. 2025) | `docs/lit/early_experts.md` (agent lit-early) | the finding is new; it must be kept apart from the "super expert" |

**The super expert in our data** (`scripts/relp_moe_p10_l0e002_superexpert.py`, 40 pairs x 4 tasks, both sentences ablated the same way):
- Routing: in every SVA prompt layer 1 sends `<s>` to {E3, E4} with E3's softmax probability 0.90 (Phase 7 routes and gate probe);
  in Mixtral-8x22B layer 1 sends `<s>` to {E2, E4} with a flat router (no expert above 0.19).
- The massive activation: the residual norm at `<s>` jumps from 35 after layer 0 to 2,995 after layer 1 (Direction 3 diagnostics;
  largest coordinate 2,976 in our run).
- Paired methods cannot see it: `<s>` is identical in both sentences, so its swap, RelP score and IG-over-the-inputs score are 0 by
  construction.
- Knockout: zeroing L1E3 at `<s>` removes the massive activation (norm 2,995 -> 37) but lowers the SVA difference only to 0.93 of
  base on average (0.56 at worst; accuracy unchanged, 0.97-0.98). Re-routing `<s>` away from E3 (router logit -inf, so E4 and the
  next expert take renormalised weights) collapses it: difference 0.02 of base, accuracy 0.18, residual norm at `<s>` 275 with a
  largest coordinate of 166. Zeroing E3 at every position is the same as at `<s>` (0.92). Zeroing the co-routed L1E4 at `<s>`: 0.98.
- Reading: the super expert matters for SVA only as infrastructure (what the `<s>` position looks like to attention); removing its
  output is tolerated, putting other experts' renormalised output at `<s>` is not, which is how pruning acts (Su et al. prune the
  expert, so the router re-assigns `<s>`). It is a different unit at a different position from L0E002 and plays no part in the
  number signal.
- The same experts surface without a counterfactual. Agent p10-gran's unpaired RelP (zero baseline on the clean sentence, Arora et
  al.'s unpaired variant; `results/sections/relp_moe_p10_gran.md`, `results/tables/relp_moe_p10_nocf_a10.md`) ranks Su et al.'s three
  Qwen3-30B-A3B super experts at the first token at the top in all four SVA tasks (L1E068 rank 1, L2E092 rank 2, L3E082 rank 4-5);
  OLMoE's unpaired top three are first-token units too. They carry nothing pair-specific (held-out rescue at K = 20: Qwen3 0.54
  unpaired vs 0.78 paired; at K = 5 0.15 vs 0.45). Mixtral's `<s>` is not scored by the protocol, so L1E3 cannot appear there; its
  unpaired list puts L0E002 in the top 5 (restoring 0.85 at K = 5), because q_A . beta credits E002's full write.
- Together: super experts are what every prediction depends on (zero-ablation tolerable here, re-routing fatal; unpaired attribution
  ranks them first), L0E002 is what carries the pair's difference (sufficient under the swap, not necessary under knockout). Paired
  methods see only the second kind; unpaired ones see the first kind first.

## 5. A5: backward rules, MoE vs dense, and the half rule

`scripts/relp_moe_p10_rules.py` -> `results/tables/relp_moe_p10_rules.md`, `results/figures/relp_moe_p10_rules.png`,
`results/relp_p10/rules/`. SVA, discovery means at endpoint B vs exact single patches (`patch_full`), seven models (four MoE, three
dense incl. Llama-3.1-8B); held-out curves from `p9_addback` / Phase 8; the ten step-4 tasks at the role positions.

| mean over 4 SVA tasks | Qwen3-30B-A3B | Mixtral-8x7B | Mixtral-8x22B | OLMoE | Qwen3-4B | Mistral-7B | Llama-3.1-8B |
|---|---|---|---|---|---|---|---|
| top-20 overlap with exact: RelP | 0.96 | 0.89 | 0.86 | 0.93 | 0.94 | 0.89 | 0.90 |
| ... RelP without the half rule | 0.85 | 0.75 | 0.59 | 0.86 | 0.91 | 0.79 | 0.86 |
| ... plain gradient | 0.90 | 0.90 | 0.94 | 0.95 | 0.91 | 0.85 | 0.90 |
| ... RelP + gradient through routing weights | 0.95 | 0.89 | 0.85 | 0.88 | - | - | - |
| ... RelP, w * s * u split in three | 0.96 | 0.86 | 0.86 | 0.93 | - | - | - |
| slope exact on score, last 8 layers: RelP | 1.19 | 1.05 | 1.04 | 1.15 | 1.16 | 1.02 | 1.09 |
| ... RelP without the half rule | 1.02 | 0.98 | 0.99 | 1.01 | 1.07 | 0.90 | 0.91 |
| layer 0 at the changed token, score / exact: RelP | 0.03 | 0.02 | 0.02 | (no site) | 0.02 | 0.05 | 0.05 |
| ... RelP without the half rule | 0.11 | 0.25 | 0.26 | (no site) | 0.06 | 0.78 | 0.60 |

**The half rule inside an expert (SiLU(g) * u).**
- It is the same SwiGLU product as in a dense MLP, and it behaves the same way: without it the top-20 overlap with exact patching
  falls in every model (MoE mean 0.91 -> 0.76, dense 0.91 -> 0.85), the late writers become calibrated (slope 1.11 -> 1.00 MoE,
  1.09 -> 0.96 dense) and the layer-0 site gets more score (still 0.11-0.26 of exact in the MoE models). The ranking loss is larger
  in the MoE models (largest in Mixtral-8x22B, 0.86 -> 0.59), because without the rule the many weak early and middle experts are
  overestimated (single neurons: slope 0.47-0.88 in Phase 8) and fill the top of the list.
- So the half rule "makes sense" for selection in an MoE as in a dense model (it trades a ~10 % underestimate of large late writes
  for a cleaner ranking); it does not make sense for magnitudes of large writes, and no single-point rule rescues the early site.
- On the step-4 tasks the advantage of RelP's rules over the plain gradient does not carry over: top-20 overlap with the role-unit
  exact grid, RelP vs plain gradient, Qwen3 0.76 vs 0.87, Mixtral 0.64 vs 0.83, OLMoE 0.75 vs 0.89, Qwen3-4B 0.76 vs 0.84, Mistral-7B
  0.76 vs 0.79; without the half rule 0.72 / 0.72 / 0.74 / 0.75 / 0.81. (These grids rank by |value| and contain negative writers.)

**The routing-weight x expert-output product (w_e * E_e(x)).** Our port freezes the weights, i.e. gives all relevance to the expert
output and none to the router ("LRP-all" in Arras et al. 2019's terms, which they found far better than the equal split for LSTM
gates). At one point every alternative ties: product rule (gradient also through the weights) top-20 0.89 vs 0.91, uniform split of
w * s * u ("half rule" extended to the router) 0.90, soft top-k boundary 0.89; calibration and the early site unchanged (MoE means;
the held-out rescue of the soft variant equals RelP's within 0.02). On the 8-step input path, letting the gradient through the
weights helps only where the routing channel carries the early site: Qwen3 held-out rescue at K = 20 0.96 (IG over the inputs) vs
0.89 (same path, router frozen), RelP rules on the path 0.86 vs 0.79; Mixtral-8x7B / 8x22B / OLMoE within 0.01. The uniform split
never helps. Answer: for the router product, LRP-all (frozen weights) is the right single-point choice; on a path the full product
rule is better in Qwen3; the equal split is never better.

## 6. A9: routing statistics vs causal effect

`scripts/relp_moe_p10_routing.py` -> `results/tables/relp_moe_p10_routing.md`, `results/figures/relp_moe_p10_routing.png`,
`results/relp_p10/routing/`. Unit = (layer, position, expert); effect = exact single swap (discovery mean, 0 where never routed);
routing statistics on the same discovery pairs: frequency in B / in A or B, mean routing weight (SVA, from the gate probe's router
logits; frequencies agree with the grids' routed flags to within 0.00-0.08, Qwen3 rc 0.25 from near-ties), mean |w_A - w_B|, share
of pairs routed in one run only.

| over the units routed at least once | Qwen3 | Mixtral-8x7B | Mixtral-8x22B | OLMoE |
|---|---|---|---|---|
| SVA, all units: Spearman / Pearson with \|exact\|, routing weight w_B | 0.62 / 0.23 | 0.69 / 0.28 | 0.70 / 0.31 | 0.66 / 0.30 |
| SVA, all units: top-20 overlap with the exact list, w_B / RelP | 0.01 / 0.96 | 0.34 / 0.89 | 0.25 / 0.86 | 0.20 / 0.92 |
| SVA, final token, last 8 layers: top-20 overlap, w_B / RelP | 0.49 / 0.98 | 0.75 / 0.95 | 0.80 / 0.92 | 0.48 / 0.92 |
| other tasks, all units: top-20 overlap, routing frequency | 0.03 | 0.21 | - | 0.18 |
| SVA held-out, top-20 add-back (additive estimate): w_B / exact / RelP / random | 0.02 / 0.80 / 0.80 / 0.01 | 1.41 / 1.75 / 1.26 / 0.18 | 0.26 / 0.70 / 0.59 / 0.05 | 0.36 / 1.12 / 1.12 / 0.05 |

- **Routing statistics screen, they do not rank.** The Spearman of 0.6-0.7 comes from units that are rarely routed and therefore
  have small mean effects; among routed units the weight or frequency barely orders the effects (Pearson 0.2-0.3; the routing
  difference between the twins |w_A - w_B| and the one-sided share are worse: Pearson -0.06 to 0.17).
- **A routing-only ranking selects poorly.** Its top 20 units would restore 0.02-0.36 of the held-out difference in Qwen3, 8x22B and
  OLMoE, against 0.70-1.12 for the exact / RelP lists (additive estimate from held-out single swaps; it overshoots the measured joint
  add-back, e.g. Mixtral exact 1.75 vs 0.98 measured, because single effects of a chain of units do not add, but it orders the
  rankings correctly). On the other tasks (group-wise split halves) routing frequency reaches 0.01-0.33 vs 0.56-0.98 for the signed
  exact list.
- **Exception: Mixtral-8x7B.** Its causal unit L0E002 is also the most heavily weighted expert at the noun (routing weight 0.86-0.87 after the top-2 renormalisation), so a weight
  ranking finds it (1.41). In the late layers routing statistics are more informative in the top-2 models (top-20 0.75-0.80) than in
  the fine-grained ones (0.48-0.49).
- **Against Engmann et al. (arXiv 2606.10703; abstract read only):** they report on OLMoE, Qwen1.5-MoE and DeepSeek-V2-Lite that no
  routing statistic predicts causal expert importance. Our paired measurements agree for Qwen3-30B-A3B, Mixtral-8x22B and OLMoE, and
  add the qualification that routing statistics do identify the candidates (units never routed have no effect) and, in Mixtral-8x7B,
  the dominant early unit.

## 7. A11: report hygiene

- `results/sections/relp_moe_p9.md` section 2.1: marked note that the early-site share divides scores summed over layers 0-2 by the
  sum of whole-layer patches, which mixes layers (layers 1-2 carry 0.07-0.70 logits by patching but 1.6-7.2 logits of the path
  methods' scores), with the per-layer table: layer-0 score / exact whole-layer patch, IG over the inputs (path-integral form)
  Qwen3 0.72, Mixtral-8x7B 0.65, Mixtral-8x22B 0.54, Qwen3-4B 0.92, Mistral-7B 1.82 (standard form 0.47-0.77, Mistral 1.40; frozen-router
  path 0.29-0.92; RelP 0.02-0.05), and the per-unit comparison (L0E002 IG 4.60 vs 7.68; Qwen3 L2E115 1.95 vs 0.06).
- `relp_moe_p9.md` section 7: route-switch counts include positions before the patched one (numerical flips at near-ties); the
  freeze-based numbers that report cites stand.
- `results/sections/relp_moe_p8.md` section 2.8: the same note after the S1.6 table, and pointers at the five places where the count
  is used as evidence (summary item 5, 2.4, the usable rule in 2.8, 3.6, section 5).
- The outside-engine X3 run shows the artefact in plain transformers: 0-2.1 route flips per patched row at positions before the
  patch (identical inputs; base and patched rows ran layer 0 in different batch shapes) against 13-35 at and after it for the E002 swap.

## 8. Files

- GPU (outside our engines): `scripts/relp_moe_p10_l0e002_hf.py` (X3), `scripts/relp_moe_p10_l0e002_superexpert.py` (knockouts,
  super expert), `scripts/relp_moe_p10_l0e002_x3b.py` (breadth, top-k, forced routing, no BOS), `scripts/relp_moe_p10_early_probe.py`
  (+ chain `scripts/relp_moe_p10_early_probe_chain.sh`; layer 0-2 writes of four MoE models).
- CPU: `scripts/relp_moe_p10_l0e002_compare.py`, `scripts/relp_moe_p10_l0e002_nouns.py`, `scripts/relp_moe_p10_l0e002_upcycle.py`,
  `scripts/relp_moe_p10_l0e002_x3b_analyze.py`, `scripts/relp_moe_p10_early.py`, `scripts/relp_moe_p10_rules.py`,
  `scripts/relp_moe_p10_routing.py`.
- Outputs: `results/relp_p10/{l0e002,early,rules,routing}/`; tables `results/tables/relp_moe_p10_{l0e002_hf,l0e002_x3b,early,rules,routing}.md`;
  figures `results/figures/relp_moe_p10_{l0e002_hf_scatter,l0e002_breadth,early_classes,early_share,rules,routing}.png`.
- Logs: `logs/relp_p10_l0e002_hf.log`, `logs/relp_p10_l0e002_superexpert.log`, `logs/relp_p10_early_probe_chain.log`,
  `logs/relp_p10_l0e002_x3b.log`, `logs/relp_p10_l0e002_upcycle.log`.
