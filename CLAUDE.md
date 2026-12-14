# CLAUDE.md — project memory for agents working in /home/ubuntu/MOE

Read this first. It is the entry point for any new agent session in this repository: what the project is, what has
already been done and with what result, how the codebase is used, and the rules that keep work here consistent.
Details live in the documents listed in section 8; this file is the map. Last full refresh: 2026-09-20; Phase 2 wave 1 added 2026-09-21;
Direction 6 (STR best-practices check) and 6b (STR layer × position grid) added 2026-09-28; Phase 3 2026-10-04; Phase 4 2026-10-05; Phase 5 2026-10-12; Phase 6 2026-10-17.

## 1. What this project is

A full-scale, independent reproduction of **Lu, Modarressi, Liu, Schütze (2026), "Expert-Aware Causal Tracing of
Factual Recall in Sparse MoE Language Models"** (arXiv:2606.03780), followed by four extension studies. The paper
released no code. We re-implemented the protocol from the text and re-ran every table and Figure 1 on the paper's exact
models, Qwen3-30B-A3B-Base and Mixtral-8x7B-v0.1, in bf16, on this machine's single 24 GB A10G.

**Status.** Base reproduction COMPLETE (2026-09-03, marker `results/DONE`, deliverable `results/REPORT.md`).
Extensions COMPLETE (2026-09-14, deliverable `results/EXTENSIONS_REPORT.md`, plan `RESEARCH_PLAN.md`).
**Phase 2 wave 1 COMPLETE (2026-09-21: F4 subject-token patching, F1 rankings/minimal sets, F2 attention heads,
F5 probability metrics; sections `results/sections/ext5_*.md`, assembled into `EXTENSIONS_REPORT.md` as Directions
5-F4/5-F1/5-F2/5-F5).** Wave 2 (F3 gradient attribution, F1.4 multi-layer sets) NOT started.
**Direction 6 COMPLETE (2026-09-28): symmetric token replacement (STR) instead of Gaussian noise, the corruption recommended
by Zhang & Nanda 2024 (arXiv:2309.16042, PDF gitignored at repo root); section `results/sections/ext6_str.md`.**
**Direction 6b COMPLETE for Qwen3 and Mixtral BOS (2026-09-28): STR layer × position grid, section
`results/sections/ext6_str_grid.md`; Mixtral without BOS awaits the user's decision.** Everything, including Direction 6b,
is committed and pushed to github.com/KenSu223/MOE (branch `main`). Open items are in section 3.
**Phase 3 COMPLETE (2026-10-04, committed and pushed 2026-10-05; plan, decisions, agent split in RESEARCH_PLAN.md "Phase 3"; sections
`results/sections/ext7_synthesis.md`, `ext7_wino.md`, `ext7_controls.md`, `ext8_addback.md`, assembled into EXTENSIONS_REPORT.md
as Directions 7-8 / 7 / 7b / 8): expert add-back curves (ext8) and WinoGrande / IOI under STR (ext7). STR only (no GN); Mixtral =
BOS for Phase 3. Headlines in section 2b.**
**Phase 4 COMPLETE (2026-10-05, committed and pushed 2026-10-06; plan in RESEARCH_PLAN.md "Phase 4"; sections `results/sections/ext9_synthesis.md`,
`ext9_knockout.md`, `ext10_circuit.md`, `ext11_writer.md`, `ext12_complete.md`, assembled as Directions 9-12 / 9 / 10 / 11 / 12):
expert knockout (necessity), head + expert add-back to full repair, writer vs computer experts, completeness checks (replication,
role vs option swap on identical items, Mixtral no BOS on WinoGrande). Engine E4 (route masks, head steps in `multi`,
contribution vectors). Headlines in section 2b.**
**Phase 5 COMPLETE (2026-10-12, committed and pushed 2026-10-12; plan in RESEARCH_PLAN.md "Phase 5" … "Phase 5 execution plan"; synthesis
`results/sections/ext13_synthesis.md`, sections `ext13_{base,addback,circuit,knockout,writer,ladder,curves,atp}.md`, assembled as
Directions 13 / 13a–13h; team page `docs/team_brief_phase5.md`): the team meeting's critique of the WinoGrande option swap —
WinoGrande in its original attribute → entity direction, association-neutral sets, verb and memorisation controls, copy vs
generate, the task ladder, why the add-back curves differ, attribution-patching pilot (OLMoE). ≈ 25 GPU-h. Headlines in 2b.**
**Phase 6 Stage R COMPLETE (2026-10-16/17, committed and pushed 2026-10-18 as b538f59; plan RESEARCH_PLAN.md "Phase 6" + "Scope cut"; synthesis
`results/sections/ext14_synthesis.md`, sections `ext14_{ladder,dial,dense,scale,circuit}.md`, assembled as Directions 14 / 14a–14e;
pre-registration `data/dial/preregistration.md` (committed 4143e09) + check `results/tables/ext14_prereg_check.md`; team page
`docs/pages/team_brief_phase6/index.html` / `docs/team_brief_phase6.md`, artifact 3KKhAYJxcBw2M21VKoL1FE): one dial on the same WinoGrande twins (E1 stated / E1p / E2 /
E3 event / E0 × direction; associativity; statement vs event), ladder v2 of different tasks graded in advance, dense twins
(Mistral-7B ↔ Mixtral-8x7B, Qwen2-7B ↔ Qwen2-57B-A14B, both Qwen2 in fp32), Qwen3 4B/8B/14B series, circuits (C1 neurons, C2 RelP
pilot, C3 concept circuits). 8 models, 102 analysed cells. Stage 3 (Mixtral-8x22B) and F3 await the user's decision (DP6, DP3).
Agents p6-data / p6-engine / p6-analysis / p6-circuit; prefix ext14. Headlines in 2b.**
**Phase 7 COMPLETE, committed and pushed 2026-11-15 (2026-11-07/08 runs, post-hoc 2026-11-08/09; plan + status `docs/relp_moe_plan.md`, report `results/sections/relp_moe_sva.md`): RelP
(Arora et al. 2026) -> MoE on SVA for Qwen3-30B-A3B-Base and Mixtral-8x7B-v0.1 (BOS kept), following docs/relp_moe_implementation_guide.md +
docs/relp_sva_experiment_protocol.md (user commit 6706c13) exactly, then Lu-style STR activation patching on the same pairs and a
RelP-vs-patching expert comparison with diagnostics. New layer-streamed engine `moetrace/relp_moe_stream.py` (HF-bit-exact forward,
reverse-streamed RelP backward), patching `moetrace/relp_moe_patch.py`; runners `scripts/relp_sva_moe_run.py`, `scripts/relp_moe_compare_run.py`;
chains `scripts/relp_moe_{chain,patch_chain,diag_chain}.sh`; post-hoc `scripts/relp_moe_posthoc.py`; outputs `results/relp_sva_moe/`; envs `.venv-relp` (experiments; `.venv` -> it)
and `.venv-analysis` (CPU analysis / figures); evidence and deviations `docs/relp_moe_stream_notes.md`. ~7.7 GPU-h, 0 failed jobs. Headlines in 2b.**
**Phase 8 stages 1-3 COMPLETE 2026-11-15, committed and pushed 2026-11-15 as 6af6da3 (plan + status `docs/relp_moe_phase8_plan.md`, report `results/sections/relp_moe_p8.md`;
stage 3 = CounterFact and two-hop state capitals, WinoGrande / IOI not run by the user's decision; stage 4 (larger models) awaits a decision):
follow-ups from the team meeting on Phase 7 -
add-back curves under RelP's and exact patching's rankings, layer distribution and rank-rank scatter, where RelP's frozen router /
nonlinearities fail (routing classes, route switches, gate probe, frozen-quantity decomposition), plain gradient vs RelP rules,
router-aware attribution, neuron-level patching (~4.0 GPU-h), then the same comparison on CounterFact and two-hop capitals (~4.0 GPU-h).
Code: `moetrace/relp_moe_p8.py` (rule-switchable RelP, multi-variant backward, path, probe, freeze / neuron patches, `lockstep` for
varying prompt lengths, `evaluate_roles`), runners `scripts/relp_moe_p8_run.py` (SVA) / `relp_moe_p8_run3.py` (other tasks), manifests
`scripts/relp_moe_p8_prepare.py` -> `data/relp_p8/`, analysis `scripts/relp_moe_p8_{analyze,analyze3,figures,figures3}.py`, chains
`scripts/relp_moe_p8_chain_{noise,a,b}.sh`, tests `tests/test_relp_moe_p8.py` (30); outputs `results/relp_sva_moe/**/p8_*`, `results/relp_p8/`.
Deferred: larger models (Mixtral-8x22B, gpt-oss). Log tag `[relp-p8]`. Naming (user, 2026-11-16): rescue / disruption = swap with
the other sentence (denoise: share restored; noise: share lost); faithfulness / completeness = ONLY the RelP paper's keep / remove (mean baseline).
Follow-up 2026-11-16 (committed 2026-11-18): five patch semantics at the patched MoE site (`MIX_MODES`, `evaluate_mix` in relp_moe_p8.py; runner
`scripts/relp_moe_p8_mix.py`, chain `relp_moe_p8_chain_mix.sh`, analysis `relp_moe_p8_mix_analyze.py`; report section 2.1b).**

**Phase 9 COMPLETE 2026-11-20, committed and pushed 2026-11-23 as c62a401 (plan + status + incidents `docs/relp_moe_phase9_plan.md`, report `results/sections/relp_moe_p9.md`;
54.3 GPU-h): the team's feedback on Phase 8 - IG as a baseline (IG over the inputs, standard and path-integral forms, frozen-router path,
8/16/32 steps, IG over the activations after Marks et al.), OLMoE (bf16 + fp32 noise test), Mixtral-8x22B (downloaded, SVA), a 16-task expert
map (step-4 tasks from Phase 3/6 pair files: IOI, binding, antonym, property, induction, five WinoGrande cells) for Qwen3 / Mixtral / OLMoE,
neurons, dense Qwen3-4B / Mistral-7B. User decisions 2026-11-18: run all four steps; main line and the criterion (grouped held-out rescue)
provisional. Code: `moetrace/relp_moe_p9.py`, `moetrace/relp_dense_stream.py` (+ adapter `scripts/relp_dense_verify.py`),
`scripts/relp_moe_p9_{run,run4,prepare,lock,step1,auc,ig_analyze,addback_analyze,map,step4_analyze,figures}.py`, chains
`scripts/relp_moe_p9_chain_{a..g}.sh`; options added to relp_moe_p8_run.py / relp_moe_p8_run3.py (see plan); tests
`tests/test_relp_moe_p9{,_prepare}.py`, `tests/test_relp_dense_stream.py`. Outputs `results/relp_p9/`, `results/relp_sva_moe/{olmoe,olmoe_fp32,
mixtral22,qwen3_4b,mistral7b}/`, `results/relp_sva_moe/*/paper/*/p9_*`. Log tag `[relp-p9]`. NVMe now also holds Mixtral-8x22B (281 GB),
Qwen3-4B-Base, Mistral-7B-v0.1 (pinned in data/relp_sva/models.lock.json).
Method-comparison figures (2026-11-23, CPU, user request): `scripts/relp_moe_p9_cmp_{data,figures}.py` -> `results/figures/relp_moe_p9_cmp_*.png`
(add-back curves for rescue / faithfulness / completeness, scoreboard, cost bars, cost-vs-quality frontiers, early-site share and ranks, unit scatter,
margin along the input path, two IG kinds) + `results/tables/relp_moe_p9_cmp.md`.
Path-step check (2026-11-23, CPU fp32, dense Qwen3-4B / Mistral-7B, `scripts/relp_moe_p9_pathstep_{cpu,figure}.py` -> `results/relp_p9/analysis/pathstep_*.parquet`,
`results/figures/relp_moe_p9_pathstep.png`): the step of F along the input path builds up gradually over depth (no single layer; layer-0 MLP still linear); its position is set in the first ~4 layers.**
Chinese results summary for the user (2026-11-23, user request): `docs/relp_moe_phase9_summary.md` (one-page conclusions, glossary, every experiment with result / claim / table / figure, the 14 team questions answered, all 20 figures embedded, table list, caveats, pending decisions, corrections to earlier chat answers).

**Authors' code cross-check (2026-11-22, user request; `docs/relp_transluce_check.md`, table `results/tables/relp_xcheck_transluce.md`, log tag
`[relp-xcheck]`, committed and pushed with Phase 9 2026-11-23):** github.com/TransluceAI/circuits (HEAD 2d215d4 = our SVA data commit) cloned to `/home/ubuntu/ext/TransluceAI_circuits`
(outside the repo) with its locked env in `.venv` there (uv sync --frozen, vllm skipped). Before this only its SVA data were used. Code reading:
RelP rules, node (down_proj input), score and sign, aggregation, ranking identical to ours; differences = faithfulness mean baseline (theirs: mean
of the PATCH inputs of the evaluated batch; ours: calibration CLEAN mean, routed-conditioned) and the paper's node-level "IG" = IG over the
ACTIVATIONS (Phase 9's winning IG is over the INPUTS). Found: under their locked transformers 4.57.3 their RelP replacement model has NO causal
mask (custom attention "noqk" not registered for mask creation). Numerical check on Qwen3-4B-Base, our 300 discovery pairs per SVA task
(`scripts/relp_xcheck_{transluce,compare}.py`, `relp_xcheck_chain.sh`, outputs `results/relp_xcheck/qwen3_4b/`): with the mask restored their
RelP = ours (Pearson 1.000, top-100 overlap 0.99-1.00, faithfulness / completeness within ~0.1 / 0.01 = the baseline difference); as released Pearson 0.63-0.80 and worse circuits. Step 2 DONE 22:02Z (~1 GPU-h). Second bug (2026-11-23): their IG baseline puts the alphas in multiple nnsight invokes, which ignore set_activation under nnsight 0.3.7 -> it is the plain gradient (that is why it looked less faithful than RelP). With the interpolation applied (`--method ig_fixed`, `scripts/relp_xcheck_chain2.sh`, ~2.9 GPU-h) IG over the activations BEATS RelP on their own faithfulness test (mean of 4 tasks, K = 50 / 100 / 200: 0.26 / 0.53 / 0.98 vs 0.07 / 0.14 / 0.69; tie from K = 500; completeness worse at K = 5-10), top-1 = a layer-0 subject neuron. The layer-0 subject MLP is useless alone under keep (0.01-0.04) but helps together with the late writers.

**Phase 10 COMPLETE 2026-11-29, committed and pushed 2026-12-07 as b8ef937 (large regenerable files kept on the root disk only, see the Phase 10 block in .gitignore; synthesis `results/sections/relp_moe_p10.md`, Chinese summary `docs/relp_moe_phase10_summary.md`, component sections `results/sections/relp_moe_p10_{metrics,mech,methods,x1,gran,llama,llamamoe}.md`; ~66 GPU-h; headline: IG over the inputs is the best selector on 10 models x 16 tasks; the early site is a coalition game that single patches and single-point methods miss (Shapley reference); RelP-cf = partial single-pass repair, 2-step IG within 0.05 of the best; low small-K faithfulness comes from freezing the rest; Mixtral L0E002 real, sufficient not necessary, not caused by top-2 (upcycled full-MLP copies); routing statistics do not rank causal importance; Arora et al. reproduce on Llama-3.1-8B. Earlier status line follows.) **Phase 10 = EXECUTING since 2026-11-23 ~22:45Z (`docs/relp_moe_phase10_plan.md`, section 11 = user decisions, agents, file ownership, GPU order; log tags `[relp-p10]` coordinator, `[p10-<agent>]` agents; GPU job names `p10-*` / low-priority `p10lo-*`; literature per topic in `docs/lit/`; Llama-3.1-8B from NousResearch/Meta-Llama-3.1-8B@1f47e50 = byte-identical to the gated repo; Mixtral-8x22B DELETED 2026-11-24 21:2xZ (user-approved; re-download at the pinned revision if needed); the HF cache keeps blobs in a shared store hub/blobs/ (model dirs = symlinks); LLaMA-MoE v2 top-2 / residual + Llama-3-8B-Instruct being added (plan 11.6). On resume: tail logs/PROGRESS.md for `[p10-` lines, logs/gpu_queue.log, `pgrep -af relp_moe_p10`, then section 10 of the plan):** the team
meeting of the week of 2026-11-23 on Phase 9 and the method-comparison figures. User: the team inclines to **Sarah's storyline** for the
paper (test the state-of-the-art attribution methods on MoEs at expert / neuron granularity; what the router and expert specialisation do
to them; why rescue / faithfulness / completeness differ; whether the findings match what routing papers know; a zero baseline without
counterfactuals), target **ICML / COLM**. The plan holds the notes verbatim, a note -> evidence -> gap table, the paper's four questions,
and three kinds of work items: L1-L8 literature (seed scan in its section 5.1), A1-A11 CPU analyses of results on disk (anatomy of the
three tests, sparsity axis in %, combined score, rule table incl. the half rule, early-site concentration vs routing = the top-2
confounder, Mixtral L0E002 dossier, position-free experts, routing statistics vs causal effect, zero-baseline runs, report hygiene),
X1-X10 GPU experiments in tiers (tier 0: replication of the L0E002 patch outside our engines; tier 1 ~25-31 GPU-h: keep / remove on the
12 non-SVA tasks, IG over the activations completed, neuron-level method comparison, a Shapley reference at the early site,
Llama-3.1-8B; tier 2: another MoE family, behaviours from the routing literature, position-free add-back, a cheap repair for RelP), and
the user's open decisions D1-D8 (which Llama, extra MoE family, tests / combined score, headline unit, commit, upstream bug report, venue,
GPU tiers). Seed scan (sub-agents, 2026 preprints not yet read in full): ICML 2027 abstract 2027-01-14 / paper 2027-01-22, COLM 2027
unannounced (2026: 03-31), the two are alternatives in one cycle; IG over inputs = Hanna et al. (EAP-IG), over activations = Marks et al.,
names from MIB, our path-integral form = conductance; Arora et al. give no reason for IG over the activations and never test IG over the
inputs for neuron selection; no systematic method comparison on MoE exists, closest preprints arXiv 2611.26075 (expert replacement
switches later routing), 2610.24521 (RelP neuron graphs on Gemma 4), 2605.23080 (IG on OLMoE, frozen routing), 2606.10703 (routing
statistics vs causal importance), 2604.02178 (neuron specificity in MoEs); Mixtral L0E002 not reported by others (the literature's
"super expert" is layer 1 expert 3 at the first token); Phi-3.5-MoE is the only other top-2 model.

## 2. Results in one screen (base reproduction)

| Model | Run | Layer | Layer rescue (val) | Expert | Expert rescue | Specificity |
|---|---|---|---|---|---|---|
| Qwen3 | paper | L44 | +0.901 [+0.752, +1.053] | L44E069 | +0.463 | +0.400 |
| Qwen3 | ours (tokenizer defaults) | L44 | +0.941 | L44E069 | +0.503 | +0.450 |
| Mixtral | paper | L19 | +0.457 [+0.331, +0.579] | L19E006 | +0.099 | −0.175 |
| Mixtral | ours, BOS (tokenizer default) | L19 | +0.571 | **L19E002** | +0.352 | **+0.205** |
| Mixtral | ours, **no BOS** | L19 | +0.446 | L19E006 | +0.073 | −0.171 |

- **Qwen3 reproduces on every table** with tokenizer defaults; all validation means inside the paper's 95% CIs;
  Appendix D stability 25/25 and 5/5 relation folds as in the paper.
- **Mixtral reproduces only when prompts are tokenised WITHOUT the BOS token** (`add_special_tokens=False`). Then
  L19E006 is the sole recurrent candidate, its clean-active counts (91/128 discovery, 83/128 validation) equal the
  paper's exactly, specificity is negative, coalitions recover the layer effect (Tables 5, 6, 11, 16 all match). With
  BOS, routing at the final position shifts: E002 becomes recurrent (76/128) and positively specific and gets selected.
  Conclusion: the paper's Mixtral protocol omitted BOS (not stated in the paper). Qwen3's tokenizer adds no BOS, so
  Qwen3 is unaffected.
- Second under-specified detail: the paper most likely resolved object tokens as `tok(obj)` when that is a single
  token, else the leading-space token (`--token-rule paper_like`; 95% agreement with the paper's Qwen3 case funnel vs
  77% for our default). It does not change any conclusion; reported as a secondary run.
- Numerics: our engine's deviation from transformers equals transformers' own bf16 noise (fp32 CPU reference on
  OLMoE); big-model checks vs transformers-with-offload on 5 prompts each: max |ΔΔ| 0.25 (Qwen3), 0.06 (Mixtral).

Vocabulary used everywhere: Δ = logit(true) − logit(foil) at the final position; drop = Δ_clean − Δ_noised;
rescue = Δ_patched − Δ_noised (all in logits, validation-set means of 128 cases unless stated); Spec = rescue of the
selected expert minus the mean rescue of other clean-active experts of the same prompt and layer; "clean-active" =
routed to in the clean run at the final position; recurrence gate = clean-active in ≥ 64 of 128 discovery cases.

## 2b. Extensions (RESEARCH_PLAN.md; results in results/EXTENSIONS_REPORT.md, sections in results/sections/)

Both waves done 2026-09-14 (wave 1: Directions 1 and 3; wave 2: Directions 2, 2b and 4). GPU total for the extensions ≈ 4 h.
- **Direction 1 (joint layer×expert search, all-layer expert passes in `results/*_alllayers`)**: the two-stage
  procedure does not miss a *better* expert in Qwen3 (L44E069 is the joint argmax) but misses a *second locus*:
  L42E115 (126/128 recurrent, val +0.447 [0.363, 0.537], Spec +0.423) wins the discovery argmax on the strict and
  relaxed sets and in 30/75 grid cells. Mixtral under the paper protocol (no BOS): the joint winner is **L18E001**
  (Spec +0.098 [0.040, 0.162]) while the paper's L19E006 has Spec −0.159; E001 is the strongest expert of L17/18/21/22
  under both protocols; L19E002 is the strongest L19 expert without BOS too but fails the 64/128 recurrence gate.
- **Direction 3 (BOS mechanism)**: `<s>` is a prompt-independent attention sink whose per-layer K/V alone reproduce
  the BOS run when transplanted into no-BOS prompts (routing agreement 0.99); a key-only sink breaks the model.
  Without BOS, Mixtral forms no position-0 sink; in 63/256 prompts the final token itself becomes the sink state and
  is routed to E006 (63/63), which is the L19 "sink expert" (P(E006|`<s>`)=1.00) but an ordinary content expert on
  corpus text. Any position-0 token that forms a sink (`\n`, `,`, `:`, attached `.`, `▁`) restores the BOS-run routing;
  `the`, `▁.`, rare words do not. RoPE shift is a no-op (relative positions). Qwen3's L44E069 survives a prepended
  `<|endoftext|>`. Consequence: the paper's negative Mixtral specificity is expected once a quarter of its prompts
  route the final token like a sink. Engine gained optional diagnostics (`DiagSpec`), `PrefillSpec.pos_offset`,
  sink transplant (`sink_donor`), `prefix_ids` in `prepare_case`; verify_olmoe unchanged.
- Literature: docs/ext3_literature_review.md (Mistral is the documented exception: BOS is its sole sink driver).
- **Direction 2b (attention vs MoE patching; engine kinds `attn_layer`, `block`, `resid`, `block_diff`, runs
  `results/*_attnsweep`)**: the paper's MoE-only patch misses the largest single-sublayer locus. Qwen3: attention
  output at **L40 +1.59 [1.41, 1.79]** (block L40 +1.95) vs MoE L44 +0.93; L44 is a pure-MoE layer (attention share
  2%) but overall attention carries 51% of the positive rescue. Mixtral: attention L18 +0.99, MoE L19 +0.56, block L19
  +1.37; at L19 attention carries 62% [58, 66]. block = attn + MoE to bf16 noise (r 0.96-0.99), slight sub-additivity
  only at shared peaks. Reading: attention moves the information in a few discrete steps (Qwen3 L40/L43, Mixtral
  L15/L18/L19), MoE of the same and following layers transforms it. Verified vs transformers hooks on OLMoE.
- **Direction 2 (model zoo; runs `results/{qwen3_instruct,qwen3_coder,mixtral_instruct,olmoe,olmoe_instruct}_
  {default,nobos,chat}`, usage specs in `data/model_usage/`)**: all five new checkpoints show **pattern A** (one
  layer, one positive specific expert) under their intended protocol: Qwen3-Instruct-2507 and Qwen3-Coder keep
  **L44E069** (and L42E115 as the second locus) under raw and chat protocols with rescue/Spec at or above the base;
  Mixtral-Instruct with BOS = base (L19E002, 86% identical L19 routing); OLMoE base L13E056, OLMoE-Instruct
  L12E040/L13E056. **Pattern B** (selected expert not specific) occurs only for Mixtral base and Instruct under the
  paper's no-BOS protocol (identical 91/83 E006 activity in both; joint winner L18E001); pattern C never. Post-training
  moves neither layer nor expert. Chat wrapping raises margins and absolute rescues but not the drop-normalised layer
  share; one exception: Mixtral-Instruct chat's argmax jumps to the last layer L31 (+1.79) while the L19-L21 band
  stays. Sink-carrying final tokens: 24% of prompts in both Mixtrals without BOS, 0% in every other run.
- **Direction 4 (CodeFact; `data/codefact/items.jsonl`, 6,795 Python next-token counterfactuals in six categories from
  HumanEval, MBPP and CodeSearchNet; runs `results/codefact_{qwen3_raw,mixtral_nobos,qwen3_coder_raw,qwen3_coder_chat}`)**:
  pass rates under the paper's thresholds separate categories by how the answer is determined: S1 closing bracket 90%
  (read from the opener like a fact, drop +4.4), R1 variable recall 79%, R2/R3 57-59%, S2/S3 keywords 33-36% (redundantly
  determined, median drop +0.25/+0.12). On code the last MoE block acts as a read-out (L47/L31 selected almost
  everywhere), so an interior-layer variant (≤ L−5) is reported alongside. Localised single experts: S1 (Qwen3
  L47E025 Spec +0.97, interior L42E048 +0.87; Mixtral L31E000 +1.44), R1 in Qwen3 (L43E126 +0.32, CounterFact-like),
  S2 (Qwen3 L41E041 +0.55, Mixtral L17E003 +0.32); S3/R2/R3 weak. Categories are near-disjoint in their top experts
  (mean Jaccard 0.05); the factual experts L44E069/L42E115 rescue nothing on code; Mixtral E006 is negatively specific
  again (R1). Qwen3-Coder keeps the same code experts as the base (L47E025, L43E126, L41E041) and adds an S3 expert
  L47E014. Code prompts are 36-84 tokens median (CounterFact: 8) with a single-token "subject"; the axis that matters
  is single-token vs distributed determination, not syntax vs recall.
- **Phase 2 wave 1 (2026-09-21, ≈ 45 GPU min; plan in RESEARCH_PLAN.md "Phase 2 execution plan")**:
  - *F4 subject-token patching* (`moetrace/ext5_subject.py`, suffix wavefront rows from the last subject token p;
    runs `results/{qwen3_bos,mixtral_nobos,mixtral_bos}_subject`; verified vs transformers hooks on OLMoE, bit-identical
    to `Engine.run` at p = T−1): the MoE-output patch at p peaks in the **first ten layers** — Qwen3 **L4 +0.93**
    [0.65, 1.25] (= the final-token L44 peak +0.93), Mixtral no-BOS L6 +1.20, Mixtral BOS **L4 +2.31** (4× the L19
    peak); ≈ 0 from L9 on and at L42/L44/L18/L19. **No shared early-site expert**: recurrent candidates rescue
    ≤ +0.07 with Spec ≈ 0, the clean top-k coalition recovers the layer effect, and the per-case best expert (88–99% of
    the coalition) differs across prompts (36–38 distinct winners/128 in Qwen3). L44E069/L42E115/L19E002 patched at p
    rescue nothing. Noise on the last subject token alone = 0.47–0.52 of the whole-span drop. Reading: expert-level
    localisation is a property of the shared late read-out, not of the early subject-enrichment site.
  - *F1 rankings / minimal sets* (`moetrace/ext5_rank.py`, existing `*_alllayers` passes + exhaustive subset passes
    `results/{qwen3,mixtral_nobos}_subsets`, engine kind `coalition_set`): rankings by all-case rescue, active-only
    rescue, Spec and the discovery statistic agree wherever the effect is clear (τ 0.94–0.97 rescue vs active-only;
    L44E069 rank 1/1/1, L42E115 2/2/2, L19E002 1/1/1); disagreements are systematic: "junior partners" (rescue > 0,
    Spec < 0: Mixtral L19E006, Qwen3 L43E046) and Spec-without-rescue in layers whose block hurts. Minimal sets for
    50/80/90 % of the block rescue: Qwen3 L44 1/6/9 experts (E069 alone 53 %), L42 1/2/6 (E115 72 %); Mixtral BOS
    L19 1/3/4 (E002 63 %), L18 1/2/2 (E001 77 %). Exact subsets: one expert reaches 80 % of a case's own block in
    59–60 % of Qwen3 cases (≤ 2 in 87–88 %); pairwise interactions ≈ 0 (bf16 ulp), redundancy only between strong
    pairs; the additive approximation predicts the exact minimal size in 91–97 % of cases. Cross-layer sums over-count
    (F1.4 open).
  - *F2 attention heads* (engine kind `attn_head`, runs `results/{qwen3,mixtral_nobos,mixtral_bos}_heads`): the
    attention rescue is carried by a few **mover heads reading the last subject token**: Qwen3 L40 **head 13 +0.95**
    [0.81, 1.09] (60 % of +1.58, Spec +0.93; two heads for 80 %), L43 distributed (4 heads), L44 null; Mixtral L18
    **head 4** +0.61/+0.79 (no BOS/BOS, 76–80 %), L24 head 22 (82–86 %), L19 heads 29–31 (one GQA group), L15 heads
    1/3; identical heads under both protocols. Mover heads put 0.4–0.5 of clean attention on the last subject token,
    noise halves it (→ relation tokens without BOS, → the position-0 sink with BOS). Σ heads = attention rescue on the
    mean; per-case r 0.3–0.7, so minimal head sets are additive estimates.
  - *F5 probability metrics* (engine `--metrics`: `logp_true, logp_foil, p_true, p_foil, rank_true, kl_to_clean`;
    runs `results/{qwen3,mixtral_nobos,mixtral_bos}_metrics`): Δ = log p(true) − log p(foil) exactly (log-odds; checked
    to one bf16 ulp). Qwen3 and Mixtral-BOS selections are metric-independent (L44E069, L19E002 under all six).
    Mixtral no-BOS: Δp and rank select **L18E001** (Spec > 0) instead of L19E006 (Spec < 0 under every metric); Δlog p
    and KL pick L0, a heavy-tail artefact of the 26 most-disrupted (sink-state) cases. Dataset descriptor: the true
    object is the clean top-1 in only 29–32 % of paper cases (median clean p(true) 0.02–0.04). Recommendation adopted
    in the section: keep Δ primary, report normalised rescue, rank recovery and clean top-1 rate alongside; Δp
    descriptive only; KL/Δlog p as protocol diagnostics.
  - Incident: `run_sweep.py` crashed after a complete pass when writing `run_meta.json` (variable `meta` reused for a
    DataFrame); fixed with JSON sanitising in `run_sweep.py`/`run_expert.py`; no GPU work lost.
- **Direction 6 (2026-09-28, ≈ 58 GPU min; `moetrace/ext6_str.py`, `scripts/ext6_str_*.py`, runs
  `results/{qwen3_str,mixtral_nobos_str,mixtral_bos_str}`)**: best-practices check against Zhang & Nanda (STR over GN,
  normalised logit difference, single-layer patching, several corruption sites; the paper follows all but STR and
  normalisation). STR donor = another CounterFact subject of the same relation whose true object is the case's foil,
  same template and token positions, known by the model (logit(foil) − logit(true) ≥ 1 on the donor prompt); up to 5
  donors per case in `random.Random(2000 + case_id)` order, donor mean primary, first donor as sensitivity; paper IDs and
  split restricted to 215 / 212 / 213 cases (Qwen3 / Mixtral no BOS / BOS), recurrence = half the retained discovery.
  The paper's Δ becomes LD(r, r′). Verified vs transformers hooks on OLMoE (layer r 0.994, expert r 0.992). Results:
  **every selection of the paper survives** — Qwen3 L44 / L44E069 (Spec +0.95, per unit drop 0.082 vs GN 0.075; now
  also the all-layer joint top-1, where GN had L42E115/E069 tied), Mixtral no BOS L19 / L19E006 (Spec −0.29, coalition
  +0.80 ≈ block +0.82), L18E001 positive. STR drop ≈ 2× GN (Δ_corrupt ≈ −5 to −6.4); drop-normalised block rescue
  0.177 / 0.077 / 0.085 vs GN 0.167 / 0.089 / 0.113 (no GN inflation in Qwen3, 13–25 % in Mixtral); curves r 0.94–0.99.
  Changes: Mixtral BOS L19–L21 tie now resolves to L21E001 (two-stage and joint; first donor still L19E002); at equal
  norm Mixtral L19 experts (E006 and E002) no longer differ from their co-active partner under STR (GN: E002 +0.07–0.11).
  Mixtral no-BOS joint top-1 L21E001 on the reduced set only (59/128 < 64 on the full set).
- **Direction 6b (2026-09-28, ≈ 40 GPU min; `scripts/ext6_str_grid*.py`, rows `results/{qwen3,mixtral_bos}_str/str_grid_w{1,5}_*`)**:
  Zhang & Nanda Section 4.1 / Figure 4 for the paper's MoE-output patch under STR: every position from the first subject
  token × every layer, all donors, single layer and 5-layer centred window, Δ/drop and Δp(true). Executor additions in
  `ext5_subject.py` (`SubjectSpawn.window`, `run_subject(metrics=True)`), F4 verification unchanged (70/70 fields), new
  OLMoE check `results/verify_ext6_str_grid_olmoe.json` (r 0.991 / 0.998). Two sites: last subject token at L0–L8 (peak
  L0: Qwen3 +0.187, Mixtral BOS +0.304 of the drop) and the final position at the paper's band (Qwen3 L44 +0.176,
  Mixtral L19–L21 +0.086); positions in between ≤ 0.007. Last/middle subject-token ratio agrees across metrics with
  single layers (LD 2.9× / 4.8×, p 2.7× / 6.5×); with window 5 probability over-weights it (LD 3.2× / 5.0×, p 4.0× /
  14.9×) and windows are additive or sub-additive in LD (0.60–1.09) but super-additive in Δp (2.8–6.1): Zhang & Nanda's
  GPT-2 XL effects come from the softmax once windows are used. GN vs STR at the last subject token (F4 runs, same
  cases, normalised): GN peaks at L4 not L0; layer sum 1.06× STR (Qwen3), 1.77× (Mixtral BOS) = GN inflation at the
  early site, not at the paper's final-position site.
- **Phase 3 (2026-10-04, ≈ 3.9 GPU-h; Qwen3 and Mixtral BOS; STR only)**:
  - *WinoGrande as STR pairs* (`moetrace/ext7_wino.py`, `data/wino_str/`): fill the blank with each twin's answer and predict the
    sentence-final single-token trigger ("… but the bag was too" → " small" / "… the body was too" → " large"); rules W1–W6
    (trigger = only and last word, single token, token symmetry, option not final, dedup) + margin ≥ 1 both ways: Qwen3 2,099,
    Mixtral BOS 1,151 pairs; case set = 776 pairs shared by Qwen3 / Mixtral BOS / no BOS → 128/128 + 128/128 replication
    (`data/wino_str/case_sets.json`). GN on the option token is ineffective in Qwen3 (binary in-context choice survives noise).
  - *Attention vs MoE* (W2 single layers, all-MoE patch, direct-path split): IOI ≫ CounterFact > WinoGrande (name items >
    object items). Attention share of the positive rescue IOI 0.92 / 0.80, CounterFact 0.54 / 0.58, WinoGrande role 0.32 / 0.39,
    option 0.16 / 0.34 (Qwen3 / Mixtral; role swap = name items only — on identical items role = option swap, Direction 12 4b); direct-path MoE share WinoGrande 0.95 / 0.71. WinoGrande is NOT IOI-like at the final
    position; one late specific expert per model (Qwen3 **L41E117** Spec +0.90, Mixtral **L20E000** Spec +0.94; pattern A,
    replicated; not the CounterFact experts); attention moves the option identity gradually (Qwen3 L19–L41, heads of one KV group
    cancel within a layer) or in one step (Mixtral L13, coreference-like heads). IOI heads recovered (S2 reader Qwen3 L42H11,
    name-mover-like L42H10 / Mixtral L19H8, negative movers).
  - *Joint all-attention patch at a shared final token is degenerate* (A = 1: the MoE is per-token), so W4 = all-MoE M +
    direct-path split; for symmetric pairs noising(d) = denoising(1 − d).
  - *Add-back curves* (`moetrace/ext8_addback.py`, engine `multi` with `attn_layer` / `block` steps and noising direction):
    all-MoE ceiling CounterFact 0.53 / 0.41 of the drop (answer restored in 44 % / 37 %), WinoGrande 0.84 / 0.79 (95 % / 89 %);
    80 % of the ceiling with 4–6 experts (CounterFact) / 7–10 (WinoGrande) by adaptive greedy (random 48–320); greedy ≈ optimal
    (beam, exact top-10 optimum ≤ 0.016 better); subsets overshoot the all-MoE ceiling; patch-free DLA ranking ≈ oracle; the
    paper's layer-first order is below every effect-based ranking (oracle/DLA/pop) but above routing weight / random
    (k ≤ 15 AUC incl. greedy: `results/tables/ext8_a1_partial_auc_k15.md`). Gradient rankings need F3 (not built).
  - Fixed: `ext5_subject.py` turned `attn_layer` rows into `block` when a pass also had window > 1 rows (no result affected;
    regression identical).
- **Phase 4 (2026-10-05, ≈ 4.4 GPU-h; Qwen3 and Mixtral BOS; STR; agents ext9-knockout, ext10-circuit, ext11-writer, ext12-complete)**:
  - *Engine E4* (ext9, additive; verified `results/verify_ext9_engine_olmoe.json`, regression identical): `PrefillSpec.route_mask`
    ((layer, expert), ...) with `route_mask_pos` all|final and `route_mask_mode` reroute (router logit −inf before softmax) | zero;
    `multi` steps `(l, "attn_head", heads)` and `(l, "heads_experts", (heads, experts))`; `DiagSpec.contrib_final_vectors`.
    API: `logs/ext9_engine_api.md`.
  - *Knockout (Direction 9)*: selected experts are necessary and task-specific but small: F (fraction of clean margin lost)
    Qwen3 L41E117 0.033 on WinoGrande / −0.001 on CounterFact, L44E069 0.033 / 0.001, L42E115 0.024; Mixtral L20E000 0.036,
    L18E001 0.015, L19E002 / L21E001 0.004 (barely necessary); rank 1 in their layer; dissociation contrast +0.065 / +0.041;
    population top-10 sets 0.14–0.15 (Mixtral CounterFact top-10 0.038, contains WinoGrande / BOS-sink expert L19E006);
    random matched sets ≈ 0; zero ≈ reroute; final-position-only knockout = 0.91–0.96 of all-position. Self-repair
    (`scripts/ext9_synthesis_selfrepair.py`): a knockout loses only 0.30–0.47 (Qwen3, Mixtral L20E000) / 0.05–0.19 (Mixtral
    L21E001, L19E002) of the expert's own direct write on the same prompts; the indirect expert L18E001 is not compensated.
  - *Head + expert add-back (Direction 10)*: greedy over heads ∪ experts restores r(20) 0.97 / 1.00 (CounterFact) and 0.93 / 0.94
    (WinoGrande) of the drop (experts alone ≤ the all-MoE ceiling 0.41–0.84); 80 % with 8–10 components; heads among the first
    10 picks CounterFact 6.2 / 6.4, WinoGrande 3.6 / 2.8, IOI (Qwen3) 9.9; CounterFact picks mover heads first (Qwen3 L40H13,
    Mixtral L18H4 / L24H22), WinoGrande its experts first. Head DLA ≈ oracle on CounterFact, poor on WinoGrande (early heads act
    indirectly).
  - *Writers (Direction 11)*: direct (DLA) share of single-expert patch effects: Qwen3 L41E117 1.04, L42E115 0.96, L44E069 1.32
    (later layers undo 0.39 of its 1.59-logit write); Mixtral 0.54–0.87; share rises with depth (first-half experts ≤ 0.03 of
    the drop, indirect). Routing follows the local slot (L41E117: copulas / degree adverbs, context-free "The bag was too"
    prompts), the write needs the full context (DLA +0.54 vs +0.08); CounterFact experts route broadly ("a name follows",
    every IOI final token) but write relation-specifically. Vocabulary: L41E117 δ_e puts the right trigger at median rank 98;
    Mixtral L20E000 c_e at 10. Frozen-norm DLA error ≤ 1 %.
  - *Completeness (Direction 12)*: add-back replicates on the WinoGrande replication split and a CounterFact fold swap (all
    differences' CIs contain 0); Mixtral without BOS re-selects L20E000 (Spec +0.95) with unchanged attention/MoE balance;
    **revised Phase-3 claim**: on identical name items role swap = option swap (attention share Qwen3 0.304 vs 0.306); the
    Phase-3 role > option gap was names vs objects (role-swapped prompt = option-swapped prompt with names exchanged).
- **Phase 5 (2026-10-12, ≈ 25 GPU-h; Qwen3 and Mixtral BOS; STR; 11 conditions × 2 models, full Phase-3/4 output set;
  agents p5-data / p5-addback / p5-circuit / p5-expert / p5-synth / p5-atp; condition registry `data/wino_ref/p5_conditions.json`)**:
  - *Direction decides the split*: on identical twins, attribute → entity (fill-in-the-blank) vs the Phase-3 option swap raises the
    attention share +0.52 / +0.18 (0.71 vs 0.19, 0.52 vs 0.35), direct attention +1.03 / +0.55, lowers all-MoE M −0.70 / −0.35,
    heads among the first 10 head+expert picks +4.6 / +3.3. f2e (no wrapper) 0.69 / 0.65 → the wrapper is not the cause.
  - *Copyability and verbs matter little*: `Options: t1, t2.` prefix +0.07 / +0.04 (natural twins), ≈ 0 (templates); neutral verb
    +0.01; unrelated verb kills the effect (models read the verb); original names = new names (no memorisation). A first
    "Of X and Y, one … the other …" prefix allowed positional mapping (Mixtral 0.43 vs 0.00 with an unrelated verb) — replaced.
  - *Ladder = two blocks*: entity → attribute 0.16–0.31 / 0.34–0.42 < CounterFact 0.54 / 0.58 < attribute → entity 0.69–0.79 /
    0.52–0.65 < IOI 0.92 / 0.80 (Spearman 0.90 between models); names +0.08–0.16 within levels; association strata ≤ 0.11.
  - *Experts*: Qwen3 L37E032 = attribute → entity expert (f1 Spec +0.47, replicated; knockout F 0.042; also selected on the name
    templates), indirect (direct share 0.01) → computes, heads L40H2 / L42H10 move the entity. Phase-3 WinoGrande experts necessary
    only for entity → attribute on object items (also with the copy prefix: L41E117 0.027, L20E000 0.045); unused on attribute →
    entity and on name templates (Mixtral uses L19E006 there).
  - *Add-back curve shapes*: overshoot = late-MoE term M(≤L−5) − M (r 0.98, 23 conditions); late experts write against the answer in
    proportion to the residual evidence; expert-only add-back lacks attention-written evidence → overshoot when attention writes
    the answer (f1 +0.28 / +0.40; option swap 0.00). GPU check Qwen3 f1: all but the negative experts 0.49 vs M 0.24.
  - *AtP pilot (OLMoE)*: experts / MoE layers r 0.96–0.99 (= noise ceiling), heads 0.83 / 0.95, early components underestimated,
    ~1/3 of expert patches switch downstream routing; no reverse layer streaming needed for final-position work.
  - Behaviour: base models mostly fail attribute → entity on the name templates (3.7 % / 0.1 % margin) and the restated format (9 %).
  - Fixes during the run: `scripts/ext13_p5_analyze.py` copy_attention indexing (coordinator); two Mixtral OOMs (smaller row budgets).
  - *Post-hoc (2026-10-13/14, `scripts/ext13_posthoc.py`, tables `ext13_posthoc_*`, synthesis section "Post-hoc analyses")*: by
    position, the swapped word is read by the MoE at L0–L2 in every condition; hand-off to the final token Qwen3 L28→L29 (attribute) /
    L34→L36 (entity), Mixtral L12→L13 / L14→L16; on name templates attention AT THE NAME (Qwen3 L6 0.18–0.32, Mixtral L7–L9 0.36–0.46)
    exceeds any final-token attention layer (role look-up; objects ≤ 0.05) → the final-token share understates attention on names.
    Entity question competence: names 10 % / 1 %, templates 4 % / 0 % (chance-level, same name in both twins 68–69 %); traced passing
    name items are attention-dominated (0.78–0.79 / 0.68). Template outcomes are set by the sentence (89–91 % of drop variance between
    templates). Margin rule = logit(answer) − logit(contrast) ≥ 1 (log-odds, not top-1).
- **Phase 6 (2026-10-16/17, Stage R; 8 models; STR; 45 pre-registered predictions: 21 held, 1 held partly (N3), 15 failed, 8 untestable)**:
  - *Answer type sets the split, stating the binding moves it*: attribute → entity (answer = entity) attention-heavy at every evidence
    level (0.48–0.83, even prior-only E0 0.73 in Qwen3); entity → attribute FFN-heavy when inferred (E3 0.18–0.34); stating the attribute
    (E1) raises e→a toward attention in 7 of 8 models (Qwen3-4B 0.31 → 0.58, 8B 0.28 → 0.55, 14B 0.21 → 0.46, Qwen2 0.21 → 0.37/0.38,
    Mistral 0.31 → 0.49, Mixtral 0.34 → 0.50); Qwen3-30B-A3B does not (0.18 → 0.22, gap +0.59: H-type). Paraphrase = verbatim (≤ 0.07);
    negation (E2) fails in every model (copy trap). Frame artefact: `…, so the _ was X` at chance; P3 `{A} and {B}. Fill in the blank:
    The _ was X.` 0.99 / 0.80.
  - *Dense parent vs MoE child = no difference*: Mistral-7B ↔ Mixtral 10/10 cells within ±0.10 (Spearman 0.98), Qwen2-7B ↔ 57B 6/7
    (antonym −0.11); Qwen2-57B shared expert carries 0.43–0.77 of the MoE rescue; Mixtral experts = Mistral-7B MLP neuron for neuron.
    Qwen3 dense 4B → 14B flat; Qwen3-30B-A3B departs (copy cells higher, IOI 0.92 vs 0.73). Qwen2-57B unusable in bf16 (flat routers;
    bf16 vs fp32 routing agreement 0.08) → fp32.
  - *Ladder v2*: top holds (IOI 0.71–0.92, induction 0.67–0.77, binding 0.65–0.79), antonyms 0.35–0.59 (not low); Spearman 0.55–0.87.
    Associativity weak (Qwen3 a→e 0.73–0.83; MoE writes the prior −0.30 in conflict). Statement beats event in 8/9 models.
  - *Circuits*: a handful of neurons carry 80 % of an expert (pooled: Qwen3 2.1–4.3 of 768, Mixtral 3.8–17 of 14,336; per-case medians
    Qwen3 2.1–5.5, Mixtral 4.0–23; case-specific;
    indirect L37E032 needs magnitude ranking 33); RelP ported to MoE (frozen routing) ≈ forward DLA at the final token, value at
    non-final positions (DP3: no F3 recommended); C3 concept circuits (size / state, country, person role) remove
    own / other Qwen3 0.43 / 0.09, 0.70 / 0.16, 0.21 / 0.04, Mixtral 0.32 / 0.11, 0.69 / 0.25, 0.39 / 0.02; experts more specific than heads
    in 3 of 6 (both size / state, Qwen3 person role; not country, not Mixtral person role).
  - *Robustness*: metric-invariant (Spearman ≥ 0.97); top-3 head / expert knockouts lower their repair 21–31 % beyond random, share moves
    0.02–0.07. Tier 2 E1 a→e: Qwen3 re-selects L37E032, Mixtral L17E007. Logistics: GPU queue priorities
    (`logs/gpu_queue_lowprio.txt`), one GPU job per cell, pooled / behaviour-only rule, three usage limits survived.
- **Phase 7 (2026-11-07/08, RelP on SVA + RelP vs Lu-style patching; report `results/sections/relp_moe_sva.md`)**:
  - *Verification*: every task's protocol `verify` passes at atol 1e-4 / rtol 1e-3 / rel-L2 1e-3 (20/20 runs; forward bit-identical to native HF
    for the same batch); on real OLMoE fp32 the engine reproduces the guide's FModel (scores rel-L2 9e-7, 192 interventions <= 7e-6).
  - *RelP*: a few late final-position experts carry the agreement decision (Qwen3 L41E036 / L46E030 / L47E111; Mixtral L30E002 / L31E000 /
    L27E002), shared across the 4 tasks; held-out test (paper, macro): top-20 expert-positions recover 0.78 / 0.94 of the paired difference
    (matched random 0.12 / 0.31), top-1000 neurons 0.97 / 0.99 (random 0.00); grouped (content-disjoint) the same; rankings stable to batch
    composition (top-1 and top-10 identical in 8/8 tasks); endpoint A and B means nearly coincide (SVA contains both directions of each pair).
  - *Patching (STR, Lu's rule)*: two sites, the subject token at layer 0 (4-10 logits) and the final token in late layers. Lu's final-position
    rule ends at Qwen3 L41E036 / Mixtral L30E002 or L31E000 when the subject is not the final word; when it is, it picks layer 0 (Mixtral: ONE
    expert L0E002 restores the whole difference; Qwen3: no single L0 expert matters).
  - *Comparison*: late direct-writing experts agree (same top-1 wherever Lu's rule ends late; Qwen3's best expert anywhere = RelP top-1 in 7/8,
    8/8 at endpoint B; Pearson 0.94-0.99); RelP underestimates the strongest experts (slope up to 1.5). All large disagreements are the layer-0
    subject site (RelP ~0.15 vs exact 4-10): Qwen3 routing-mediated (frozen later routing leaves 0.35-0.72; RelP freezes the router), Mixtral
    linearisation (L0E002 writes 41 % of the residual norm; effect survives frozen routing + attention).
  - *Post-hoc (2026-11-08/09, report section 7)*: exact patching's top experts are as consistent across tasks as RelP's (top-10
    Jaccard 0.57 / 0.57 Qwen3, 0.40 / 0.36 Mixtral); the inconsistency is Lu's final-position rule, which in subject-final tasks
    patches the subject's own layer-0 output (token identity). With layer 0 excluded the rule matches RelP in Mixtral and picks
    RelP rank 2 / 5 in Qwen3. RelP paper (arXiv 2601.22594): agreement circuits = MLP neurons only, attention never ablated.
- **Phase 8 (2026-11-15, stages 1-2; report `results/sections/relp_moe_p8.md`)**:
  - *Add-back (held-out)*: Qwen3 RelP ranking = exact up to K = 20, better from K = 50 (rescue 0.96 vs 0.88; RelP-paper faithfulness = keep 0.71 vs 0.45); Lu's
    layer-first order worst; Mixtral exact wins only via L0E002 (0.96 at K = 1), RelP 0.94 at K = 20.
  - *Noise reversed*: exact single patches have a bf16 / routing-near-tie noise floor (Qwen3 L0-23 experts SD 0.16-0.23 vs mean |effect| ~0.1,
    repeat r ~0); RelP's lists are more reproducible below rank ~30; method agreement is bounded by exact patching's reliability. Patched rows also
    share a per-(pair, layer) offset -> sums over many weak exact units are unreliable.
  - *Decomposition of RelP's error* (patches re-run with later quantities frozen): Qwen3 early subject site = later top-k set switches 60-87 % +
    routing weights 7-28 % (routing channel); Mixtral L0E002 = expert nonlinearity 52-69 %, half rule 15-27 %, attention 5-20 %, routing ~1 %;
    late experts = half rule. Frozen-norm patches diverge for early units. Per unit, later route switches predict agreement (r 0.85-0.91 -> 0.06-0.26);
    forward-only gate differences do not separate reliable pairs (reliability is unit-level).
  - *Rules*: RelP ranks slightly better than the plain gradient (top-20 0.96 vs 0.90); half rule calibrated for small perturbations (single neurons:
    RelP slope ~1, true gradient 1.0-1.1, no-half 0.5-0.9) but underestimates large late writes. Single-pass router-aware rules change nothing;
    an 8-step path gradient through routing weights recovers 83 % / 64 % of the layer-0 effect and the best small-K add-back (exploratory, 2 tasks).
  - *Neurons*: RelP top 100 vs exact single-neuron patches Pearson 0.93-1.00, slope ~1; ranks 301-1000 31-80 % above the noise floor.
  - *Patch semantics (2026-11-16)*: the swap (rescue / disruption, every single-expert patch) does not renormalise the routing weights at the
    patched site (sum off at 67-70 % of sites; Mixtral 0.38-1.66). Under renormalised / content-only (guide section 8, both-routed or all
    live-routed) / routing-moved semantics no ranking comparison changes; renorm = full (<= 0.008); content-only lowers Qwen3 by up to 0.15
    (routing-carried part), Mixtral unchanged (L0E002 is routed in both runs); moving the routing decision lifts Qwen3's random sets
    (K = 500: 0.89 vs 0.61).
  - *Other tasks (stage 3; CounterFact STR pairs, two-hop `Fact: the capital of the state containing {city} is`; units at two roles = last
    subject token, final token)*: same top unit under RelP and exact patching in 4 / 4 cells; final-token last-8 experts Pearson 0.96-1.00.
    CounterFact top units = the base reproduction's experts (Qwen3 L44E069, L42E115; Mixtral L21E001, L19E002); Qwen3 L44E069 is also the
    two-hop top unit (exact 11.7 of 19.6 logits; restores 0.59 alone on held-out states); Mixtral L19E002 / L21E001 are 4th / 5th on two-hop
    (top L24E007). Early subject site in every cell: exact 5.6-15.3 logits at layers 0-2, RelP 8-22 %, plain gradient ~0; cause = later
    routing 61 % / 36 % (Qwen3 CounterFact / two-hop), 20 % / 46 % (Mixtral), rest linearisation -> SVA's split (Qwen3 91 % routing, Mixtral
    1 %) was the extreme case, not a model property. Two-hop early-middle city-token experts in Qwen3 (L8E032 4.6, L2E104 3.6): RelP finds
    L8E032 but underestimates 5x. Held-out rescue at K = 20 (RelP / exact / 8-step path gradient / Lu): CounterFact 0.32 / 0.32 / 0.32 / 0.17
    (Qwen3), 0.43 / 0.55 / 0.57 / 0.26 (Mixtral); two-hop 0.97 / 0.98 / 0.99 / 0.73, 0.85 / 0.86 / 0.92 / 0.71. Old-engine cross-check
    (Direction 6 run): whole-layer rescues r 1.000, experts with >= 30 pairs r 0.977 / 0.994.
- **Phase 9 (2026-11-18/20; report `results/sections/relp_moe_p9.md`)**:
  - *IG is the best selector*: held-out rescue at K = 20 (SVA mean) IG over the inputs 0.96 / 0.99 / 0.99 / 0.94 vs RelP 0.79 / 0.94 / 0.64 / 0.89
    (Qwen3 / Mixtral-8x7B / Mixtral-8x22B / OLMoE); on 31 other-task cells IG beats RelP in 24, loses in 3. The interpolation recovers the
    early site (frozen-router path 0.68-1.50 of the exact layer 0-2 effect; RelP 3-6 %, also in dense Qwen3-4B); RelP's rules damp it.
  - *Exhaustive single patches are a weak reference*: bf16 noise floor (Qwen3 0.20 logits, 3x its dense sibling; fp32 OLMoE x30,000 lower),
    miss distributed early effects (Mixtral-8x22B layer 0 carries 4.7-9.1 logits, best single expert <= 1.35: E7 + a number-dependent second
    slot); nominate-then-patch adds nothing. Rank by sign: |value| order puts negative writers first (RelP below 0 in 11 cells).
  - *Models*: OLMoE has no early site (RelP = exact = IG); 8x22B late experts agree (last-8 Pearson 0.996).
  - *Map*: RelP's task map = exact (r 0.992 Qwen3, 0.995 OLMoE; Mixtral 0.44, L0E002 token-type expert); Qwen3 experts by family (SVA
    L41E036, facts L44E069, e->a L43E081 / L41E117, a->e L37E032, antonym L41E090, generalist L44E116) plus a family of experts writing
    against the answer in retrieval tasks (L46E117, L47E086, L45E027, ...).
  - *Dense vs MoE*: MoE needs more neurons per task (1.5-4.8x Qwen3-4B, 2.4-3.6x Mistral-7B on SVA) but its top neurons are more
    task-specific (cross-task Jaccard 0.010-0.017 vs 0.027-0.041). Predictions: P2 partly, P3 / P5 held, P1 / D2 failed, D1 split, P4 untestable.
- Open method questions raised by the agents, **not yet decided by the user**: (a) how strongly to state that the
  paper's Mixtral expert claim is a search-scope artefact (L18E001); (b) last-layer read-out vs localisation
  (interior-layer rule for code / chat?); (c) select layers by block (attention + MoE) rescue rather than MoE rescue?;
  (d) flag sink-carrying prompts and the object-token rule as protocol checks; (e) recurrence threshold relative to top-k.

## 3. What is NOT done / known gaps

Base reproduction:
- Mixtral **relaxed-filter set (Tables 14, 15)** was run only under the BOS default. A no-BOS filter scan → sweep →
  expert pass (about 4 passes, 7 min GPU) would complete it: `run_filter.py mixtral --out mixtral_nobos_relaxed
  --no-special-tokens`, then `run_sweep.py` / `run_expert.py` with the same flags.
- The paper's relaxed 512-case set used a different record order (only 15 overlaps with its strict set); its IDs are
  unpublished, so Table 15 subset sizes cannot match.
- Zero-row definition (Table 3), fold assignment (Table 12), split function (Appendix D), active-random draws and the
  exact noise samples are unrecoverable; only selections and CI-level agreement are comparable.

Extensions:
- Phase 3 not done (see ext7_synthesis.md caveats): gradient rankings for add-back (needs F3); head patches at positions
  other than the final one. Done in Phase 4: Mixtral no BOS on WinoGrande, add-back replication, role vs option on identical
  items. Phase-3 results committed 2026-10-05 (≈ 300 MB).
- Phase 4 not done (ext9_synthesis.md caveats): path patching (split "indirect" into later attention vs MoE); Mixtral IOI circuit
  run (≈ 25 GPU-min); a route mask that spares position 0 (BOS-sink confound for Mixtral sets with L19E006); a second WinoGrande
  corruption site on object items; two-site add-back (subject + final position). Phase-4 results committed 2026-10-06.
- Phase 5 not done (ext13_synthesis.md caveats): letter A/B format and synonym averaging (user decision); scale series and MIB
  (discussion only); restated-format tracing (38 / 16 pairs) and Mixtral template attribute → entity (margin failure); curve-shape
  GPU check on Mixtral; small samples in f2e (32 / 18 pairs) and vt_a2e_orig (5 validation templates); expert- / head-level patches at
  non-final positions (trigger, blank, mentions) for the attribute → entity conditions (only the layer-level grid exists). Proposed
  follow-ups (post-hoc): head patches at the swapped name (Qwen3 L4–L9, Mixtral L5–L10), expert patches at the swapped word (L0–L2), DLA
  of the name preference on failing name items; team page section 3 table: split paired vs within-condition rows, add A_direct / M. Phase-5 results
  committed 2026-10-12 (≈ 1.4 GB).
- Phase 6 not done (ext14_synthesis.md caveats): Stage 3 Mixtral-8x22B (DP6, user) and F3 (DP3, user); Mixtral Dial A / E0 (too few
  strong-prior items, behaviour only); E2 traced nowhere (behaviour only); Qwen2-57B trimmed to 10 cells; Mistral E1 cells only on all
  association strata; readouts at the final token only (no grids / heads except e1_a2e, e1_e2a, e3_e2a and C3 cells after the scope cut).
- Phase 8 not done (relp_moe_p8.md sections 6-7): stage 4 larger models (user decision); WinoGrande / IOI under the Phase-8 tools (user
  dropped them); path gradient as an add-back ranking on all four SVA tasks (two so far) and with more than 8 steps; roles for the earlier
  subject tokens in CounterFact; neuron-level scores and mean-baseline keep / remove on the stage-3 tasks; vocabulary projection of what
  L44E069 writes on two-hop. Phase-8 results committed 2026-11-15 (~451 MB);
  gitignored and kept on the root disk only (~506 MB): resumable `*_part_NNN.npz` chunks (merged row for row into the parquet beside them), `p8_probe/router_logits.npy`, stage-3 `routes_T*.pt`.
- Phase 9 not done (relp_moe_p9.md section 7): Mixtral-8x22B neuron patches, IG over the activations and protocol neuron-level validation /
  test for nounpp / rc / within_rc (OOM on 24 GB); IG over the activations on Qwen3 / Mixtral only for SVA simple / nounpp (5 steps); step-4
  neuron add-back curves (only SVA has neuron-level held-out curves); main line and criterion await the user's confirmation. Phase-9 results (incl. the authors'-code cross-check and the 11-23 figures / summary)
  committed 2026-11-23 (~1.07 GB); gitignored and kept on the root disk only (~1.08 GB): step-4 `routes_T*.pt`, `*_part_NNN.npz` chunks (merged
  into the parquet beside them), superseded `*_incomplete_<time>` runs, dense dev aggregates / interventions, cross-check `nodes_*.pt`.
- Phase 10 (paper plan, 2026-11-23): everything; `docs/relp_moe_phase10_plan.md` sections 5-8 list the literature review, the CPU
  analyses, the GPU experiments by tier and the user's decisions; section 10 there is the live status.
- Phase 7 not done (relp_moe_sva.md caveats, docs/relp_moe_plan.md "Open follow-ups"): add-back curve ranked by exact patching
  (~1 h GPU); neuron-to-neuron edges; the RelP paper's ablation type for paired SVA (mean vs counterfactual; check its code);
  neuron-level patching (comparison is at expert level); OLMoE formal SVA run (the guide's
  original target; OLMoE used only for the FModel cross-check); Mixtral without BOS; dense Mistral-7B; GN version of Lu's protocol; router-decision
  attribution (outside RelP's scope by the guide). Phase-7 results committed 2026-11-15 (~181 MB); gitignored and kept on the root disk only: aggregate*.pt (15.3 GB full
  neuron-level means), per_row_expert_scores.pt, routes.pt, interventions.jsonl (= parquet), dev *.pt.
- **Phase 2 wave 2 NOT started**: F3 gradient / attribution patching (reverse layer streaming), F1.4 multi-layer
  minimal sets (engine kind `multi` exists and is verified), optional F2 on Qwen3-Instruct, F4 full position × layer
  grid (the executor supports any p per row). Wave-1 loose ends: exact `attn_head_set` kind (minimal head sets are
  additive estimates); MoE-side cross-check of mover heads (patch L40 heads, read E069 routing at L44) needs wavefront
  routing; consolidate `ext5_subject._build_v_at` into `engine.py`; join ext3 per-case sink flags to the F5 L0 KL tail;
  early-site expert statistic stratified by subject token / relation instead of recurrence.
- The five open method questions in 2b (user decisions pending); the final wording of EXTENSIONS_REPORT.md follows them.
- Direction 6 (STR) not done: Qwen3 gate-matched / equal-norm control (needs `--pairs` at L44), relaxed and own strict
  sets, the zoo models, CodeFact, attention/head and residual (`resid`) patches under STR, the reverse (noising) direction.
  Direction 6b: Mixtral no BOS grid (user decision pending; `python scripts/ext6_str_grid.py mixtral --out mixtral_nobos_str
  --no-special-tokens --window 1|5`, ≈ 11 min each), expert-level analysis at the early site under STR.
- CodeFact: Mixtral S3 is partial (241 passing items → 120/121 split); The Stack was not used (gated; CodeSearchNet
  instead); R3 has a single-digit sub-category that may deserve exclusion; no HF-hook verification of the code runs
  beyond the shared engine.
- Model zoo: Qwen3-Coder has no public Base checkpoint (Instruct only); OLMoE-Instruct's strict/relaxed sets pick
  L13E056 vs L12E040 (no shared case set); Mixtral-Instruct chat's last-layer argmax is unresolved (question b).
- Direction 2b: no per-head decomposition of the attention patches (natural follow-up: mover heads at Qwen3 L40/L43,
  Mixtral L15/L18/L19/L24).
- Raw diagnostics (`/opt/dlami/nvme/moe_ext2`, `moe_ext3`, 3 GB) and all checkpoints sit on the ephemeral NVMe.

## 4. Machine and environment (verify before relying on it)

- AWS g5.4xlarge: 1× A10G 24 GB, 16 vCPU, 62 GB RAM. An unrelated user process (`repo-world-model`) holds ~9 GB RAM;
  do not kill processes you did not start.
- **Fresh instance since 2026-11-07** (the previous NVMe and `.venv` were gone). Python envs: `.venv-relp` (Python 3.13, exact pins of
  `requirements-relp-sva.txt`: torch 2.15.0+cu132, transformers 5.22.2, tokenizers 0.23.3, numpy 2.3.5, pandas 2.2.3, pyarrow 26.0.1;
  no scipy / matplotlib) with `.venv` -> `.venv-relp` (so `gpu_queue.sh` works); `.venv-analysis` (CPU torch 2.15.0 + scipy,
  matplotlib) for analysis / figures. The older pipeline (Phases 1-6) was validated with Python 3.14 / torch 2.14 / transformers
  5.16.1. `gh` is `/usr/bin/gh` (configured; push works). The NVMe now holds only OLMoE-1B-7B-0125, Qwen3-30B-A3B-Base and
  Mixtral-8x7B-v0.1 at pinned revisions (`scripts/relp_moe_download.sh`); other checkpoints need re-downloading. Do not run
  three `hf download` with HF_XET_HIGH_PERFORMANCE in parallel (OOM on 62 GB RAM).
- **Always `export HF_HOME=/opt/dlami/nvme/hf`** before any script (`scripts/gpu_queue.sh` does it for you).
  Since 2026-10-16 (Phase 6) the NVMe holds Qwen3-30B-A3B-Base, Mixtral-8x7B, OLMoE (+Instruct), Mistral-7B, Qwen2-7B, Qwen2-57B-A14B,
  Qwen3-1.7B/4B/8B/14B-Base (≈ 404 GB used, 117 GB free); the zoo Instruct / Coder checkpoints and the offload scratch were deleted
  (user-approved). Before Phase 6: seven checkpoints (≈ 407 GiB): Qwen3-30B-A3B-Base 61 G, Qwen3-30B-A3B-Instruct-2507 57 G,
  Qwen3-Coder-30B-A3B-Instruct 57 G, Mixtral-8x7B-v0.1 93 G, Mixtral-8x7B-Instruct-v0.1 87 G, OLMoE-1B-7B-0125 39 G
  (fp32 shards), OLMoE-1B-7B-0125-Instruct 13 G. NVMe free ≈ 49 GB; `/opt/dlami/nvme/offload` (65 GB, transformers
  offload scratch from the reference checks) is reclaimable. The NVMe is **ephemeral**: an instance stop wipes it;
  re-download with `scripts/download_models.sh` (base three) and `scripts/ext2_zoo_download.sh` (zoo four).
- Root disk holds code and results: `results/` is 2.4 GB on disk (2026-10-12; was 380 MB before Phases 3–5) (gitignored: `codefact_*/
  scan_routing.parquet`, `codefact_*/expert_parts/`, `codefact_smoke/`); `.git` is ≈ 2.0 GB (2026-10-12). Never write weights or
  offload folders to the root disk.
- Before launching GPU work: `pgrep -af "run_sweep|run_expert|run_filter|hf_reference|chain|ext[1-4]_|gpu_queue"`
  and `nvidia-smi`. Submit every GPU job through `bash scripts/gpu_queue.sh <job-name> -- python ...` (flock lock,
  `logs/gpu_queue.log`), even when you believe you are alone.

## 5. Codebase map and how to use it

Engine idea: one decoder layer resident on the GPU at a time (streamed from safetensors with prefetch); all runs of a
pass advance layer by layer. *Prefill rows* = full clean/noised prompts (record final-position MoE in/out, routing,
per-expert contributions c_e = w_e·E_e(x), optionally attention outputs and diagnostics). *Wavefront rows* = single
tokens implementing interventions from layer l upward, attending to the parent noised run's K/V. One pass = one read
of the checkpoint (Qwen3 ~60 s, Mixtral ~95 s, OLMoE ~4 s) regardless of how many interventions are batched; the only
limit is wavefront rows × prompt length (about 45k rows at T ≈ 15, far fewer at code lengths T ≈ 40-140: chunk by
layers and cases, see `run_expert.py --layer-chunks` and `scripts/ext4_scan.py`).

`moetrace/` (base)
- `arch.py` ArchSpec from config.json (Qwen3-MoE, Mixtral, OLMoE key templates, q/k-norm variant, top-k renorm).
- `weights.py` CheckpointStore + LayerStreamer (mmap safetensors, per-layer expert stacking, pinned double buffer).
- `engine.py` `Engine(repo)`; `PrefillSpec(ids, true_id, foil_id, noise_pos=None, noise_eps=None, pos_offset=0,
  sink_donor=-1, sink_vscale=1.0)`; `SpawnSpec(layer, parent, clean, kind, expert=-1, partner=-1)`; `DiagSpec(...)`
  (per-layer attention mass, residual norms, router logits, residuals, token log-probs, all-token routing, attention
  outputs); kinds = `zero`, `layer` (MoE output), `expert`, `expert_scaled`, `coalition_clean`, `coalition_union`,
  `attn_layer`, `block` (attention + MoE), `resid` (whole residual after the layer), `block_diff` (numerics check).
  `eng.run(prefill, spawns, record_routing=True, diag=None)` → `PassResult` (delta, logits, sp_delta, sp_vnorm,
  route_idx/route_w/route_cnorm [L, B, k], extra["diag"]).
- `data.py` CounterFact loading, seed-0 shuffle, `prepare_case(rec, tok, token_rule="space"|"paper_like",
  special_tokens=True|False, prefix_ids=None)`, filters (STRICT 1.0/0.5, RELAXED 0.5/0.25), splits.
- `noise.py` σ = mult × embed std; per-case `torch.Generator(0 + case_id)`.
- `protocol.py` `cases_by_id(model, ids, token_rule, special_tokens, prefix_ids)`, `load_case_sets`,
  `active_controls` (random.Random(1000 + case_id)).
- `stats.py` `summarize` (mean, 5,000-resample percentile bootstrap CI, positive fraction, 10,000 sign-flip p), `fmt`.
- `analysis.py` post-processing on a run dir: `load_model(run)`, `layer_analysis`, `expert_table`, `select_expert`
  (recurrence-first), `evaluate_expert`, `gate_matched_control`, `all_active_rank`, `active_pair_equal_norm`,
  `coalitions`, `stability_grid`, `relation_heldout`, `noise_table`, `funnel_check`.
- `report.py` `build()` → Tables 1–16 (md+csv) + `figure1()`; `alt_summary(suffix=...)` for secondary runs;
  `write_report.py` `write(...)` → `results/REPORT.md`.
- `models.py` `MODELS` registry: `qwen3`, `mixtral`, `olmoe`, `olmoe_instruct`, `qwen3_instruct`, `qwen3_coder`, Phase 6: `mistral7b`, `qwen2_7b`, `qwen2_57b` (fp32), `qwen3_1p7b`, `qwen3_4b`, `qwen3_8b`, `qwen3_14b`, `mixtral22` (entry only),
  `mixtral_instruct` → repo, label, n_controls (3 for top-8, 1 for top-2), paper_layer, paper_expert.

`moetrace/` (extensions, one module per direction, none edits the base modules)
- `ext1_analysis.py` per-layer best expert, joint (layer, expert) search, concentration, grid robustness.
- `ext2_attn.py` attention / MoE / block curves, peaks, shares, additivity.
- `ext2_zoo.py` chat-template prefixes, usage specs, cross-model summaries, sink fractions.
- `ext3_variants.py` position-0 substitutions, sink transplant, corpus routing helpers.
- `ext4_data.py` CodeFact item → `data.Case` (categories S1-S3, R1-R3; single-token continuation with boundary back-off).
- Phase 2 (ext5): `ext5_subject.py` (`SubjectEngine.run_subject`, `SubjectPrefill(rec_pos)`, `SubjectSpawn(pos)`: suffix
  wavefront rows patched at position p; copies engine's `_build_v` as `_build_v_at`), `ext5_rank.py` (full (layer,
  expert) rankings, Kendall τ, greedy/coverage minimal sets, exact-subset analysis), `ext5_metrics.py` (F5 metric
  columns, rescue swap so `analysis.py`/`ext1_analysis.py` run under Δp/Δlog p/rank/KL), `ext5_heads.py` +
  `ext5_heads_section.py` (per-head rankings, Spec, additivity, attention-mass classes, section writer).
  Engine additions by ext5-engine (in `engine.py`, backward compatible): `Engine.run(..., metrics=True)` →
  `PassResult.metrics_prefill/.metrics_spawn`; `PrefillSpec.clean_ref`; kinds `attn_head` (`SpawnSpec.expert` = head),
  `coalition_set` (`SpawnSpec.experts`), `multi` (`SpawnSpec.steps`); `DiagSpec.attn_heads_final`, `spawn_vectors`;
  `run_sweep.py`/`run_expert.py` flags `--metrics`, `--agent`. Verification: `results/verify_ext5_engine_olmoe.json`,
  `results/verify_ext5_subject_olmoe.json`; `verify_olmoe.json` unchanged vs `verify_olmoe_before_ext5.json`.
- Phase 3: `ext7_wino.py` (WinoGrande twins → STR pairs, rules W1–W6), `ext7_pairs.py` (generic STR-pair runner: directed cases
  2·pair_idx + d, analysis adapter), `ext7_controls.py` (role swap, IOI builder, three-task table, `direct_split_pairs`),
  `ext8_addback.py` (add-back orderings, greedy / beam / exact, curves). Engine (ext8, additive): `multi` steps `attn_layer` /
  `block`, every kind in the noising direction (parent = clean row, source = corrupted row), `SpawnSpec.kl_ref`,
  `DiagSpec.contrib_dla`; verified `results/verify_ext8_engine_olmoe.json`.
- Phase 4: `ext9_knockout.py` (items, conditions, controls, planner), `ext10_circuit.py` (head singles, mixed greedy / static
  orderings), `ext11_writer.py` (direct / indirect split, routing contexts, vocabulary projections), `ext12_complete.py` (task
  registry for the multi-task add-back driver). Engine E4 (ext9, additive): `PrefillSpec.route_mask` / `route_mask_pos` /
  `route_mask_mode`, `multi` steps `attn_head` / `heads_experts`, `DiagSpec.contrib_final_vectors` (`logs/ext9_engine_api.md`).
- Phase 5: `ext13_wino_ref.py` (attribute → entity pair builders F1 / F2 / F2R, probes), `ext13_templates.py` (verb templates ×
  IOI names), `ext13_p5.py` (p5-data: builds, copy prefixes, case sets), `ext13ab.py` (add-back registry), `ext13ci.py` (heads +
  experts), `ext13ko.py` / `ext13wr.py` (knockout, writers), `ext13syn.py` / `ext13syn_curves.py` (ladder, curve shapes),
  `ext13atp.py` / `ext13atp_analysis.py` (AtP pilot, transformers autograd on OLMoE). No engine change.
- Phase 6: `ext14_data.py` (dial / ladder / Dial A / Set C builders, frames P3 / I2, PP-blank exclusion, reconstruction checks), `ext14_analysis.py` (cross-cell analysis, prediction checks), `ext14_plotutil.py` (random-equivalent marks for add-back plots), `ext14_circuit.py` / `ext14_circuit_an.py` / `ext14_circuit_relp.py` / `ext14_circuit_c3.py` (C1 neurons, C2 RelP functional forward with frozen routing, C3 concept circuits). Engine (p6-engine, additive; `logs/ext14_engine_api.md`): dense families (MLP = expert 0; Mistral, Qwen2 with q/k/v bias, Qwen3 dense), `qwen2_moe` (shared expert = index 64, zero-mode knockout), `PrefillSpec.head_mask` (zero | mean, inherited by spawns), `route_mask_inherit`, `DiagSpec.expert_neurons` + kind `expert_neurons`, models.py protocol flags `act_dtype` / `router_fp32` applied by `Engine(repo)`; verification `results/verify_ext14_*.json`.
- Direction 6: `ext6_str.py` (STR donors: `donor_index`, `candidates` = same relation, true object == case foil, same template,
  identical token positions and continuation ids; `select` (margin 1.0, K = 5, `random.Random(2000 + case_id)`);
  `model_data(run, donors='mean'|'first')` → `analysis.ModelData` with donor-aggregated rows so every `analysis.py`
  function runs unchanged; `normalised` = mean rescue / mean drop). No engine change: the corrupted run is a plain
  prefill row, spawns use parent = donor row.

`scripts/` — base CLIs take a model key; `--out <run>` selects `results/<run>/`; `--token-rule space|paper_like`;
`--no-special-tokens` = no BOS; `--layer-chunks N` bounds wavefront rows.
- Base: `run_filter.py`, `run_sweep.py [--sets paper,strict,relaxed]`, `run_expert.py --layers ... [--no-pairs]`,
  `auto_expert.sh`, `run_noise.py`, `hf_reference_check.py`, `verify_olmoe.py`, `verify_olmoe_fp32.py`,
  `mixtral_compare.py`, `mixtral_run_section.py`, `build_final_report.py [--done]`, `chain1/2/3.sh`.
- Infrastructure: `gpu_queue.sh` (mandatory lock for GPU jobs), `build_extensions_report.py` (assembles
  `results/sections/ext*.md` into `results/EXTENSIONS_REPORT.md`), `run_agent.sh` (headless supervisor, section 7),
  `download_models.sh`, `ext2_zoo_download.sh`, `setup_env.sh`.
- Direction 1: `ext1_analyze.py` (reads `results/<run>_alllayers`), `ext1_chain*.sh`.
- Direction 2b: `ext2_attn_sweep.py <model> --out <run> --sets paper [--no-special-tokens]`, `ext2_attn_verify.py`,
  `ext2_attn_gate.py`, `ext2_attn_analyze.py`, `ext2_attn_chain.sh`.
- Direction 2: `ext2_zoo_usage.py` (writes `data/model_usage/<key>.json`), `ext2_zoo_filter.py <key> --protocol
  default|nobos|chat`, `ext2_zoo_sweep.py`, `ext2_zoo_expert.py [--resume]`, `ext2_zoo_attn.py`, `ext2_zoo_analyze.py`,
  `ext2_zoo_chain.sh <key>`.
- Direction 3: `ext3_run_variants.py <model> --variants bos,nobos,nl,dot,...,sinkfull,sinkkey`, `ext3_corpus_routing.py
  <model> --corpus wiki|code`, `ext3_verify_diag.py`, `ext3_gate.py`, `ext3_analyze.py`, `ext3_chain*.sh`.
- Direction 4: `ext4_build_codefact.py` → `data/codefact/items.jsonl`; `ext4_scan.py <model> --out <run> --protocol
  raw|nobos|chat` (calibration scan + layer patches, token-budget chunking); `ext4_select.py`; `ext4_run_expert.py
  --no-pairs`; `ext4_analyze.py`; `ext4_chain*.sh`.
- Phase 2: `ext5_subject_{verify,gate,sweep,select,expert,analyze}.py`, `ext5_subject_chain.sh` (F4);
  `ext5_engine_verify.py`, `ext5_engine_chain.sh`, `ext5_heads_sweep.py <model> --out <run> --layers ... --base-run
  <run>`, `ext5_heads_analyze.py`, `ext5_subsets_run.py <model> --out <run> --layers ... --base-run <metrics-run>`
  (F2, F1.3, F5 runs); `ext5_rank_analyze.py`, `ext5_rank_subsets.py`, `ext5_rank_text.py`, `ext5_metrics_analyze.py`,
  `ext5_metrics_text.py` (F1, F5 analysis; CPU only).
- Direction 6: `ext6_str_filter.py <model> --out <run> [--no-special-tokens]` (all symmetric candidates → Δ_donor →
  selection, case_sets.json), `ext6_str_sweep.py` (layer patch per donor row, routing), `ext6_str_expert.py --layers ...
  [--pairs] [--max-spawn N]`, `ext6_str_verify.py` (OLMoE vs transformers hooks → `results/verify_ext6_str_olmoe.json`),
  `ext6_str_analyze.py` (STR vs GN on the same cases; tables, figure, `results/ext6_str_summary.json`), `ext6_str_text.py`
  (section), `ext6_str_chain.sh`.
- Phase 3: `ext7_wino_{build,scan,funnel,casesets}.py` (pairs, competence scan, funnel, case set); generic runners
  `ext7_wino_{sweep,expert,grid,heads,joint,dla}.py --model --pairs --case-sets --out` (any STR pair parquet: pair_id, ids_a,
  ids_b, str_pos, trig_a, trig_b), `ext7_wino_{verify,analyze,text}.py`; `ext7_{cf,role,ioi}_*.py` (CounterFact STR attention
  sweep, role swap, IOI), `python -m moetrace.ext7_controls direct|section`; `ext8_{engine_verify,regress_compare,addback_run,
  addback_analyze,addback_text}.py`.
- Phase 4: `ext9_{engine_verify,merge_regress,regress_compare,knockout_run,knockout_analyze,knockout_text}.py`, `ext9_chain.sh`,
  `ext9_synthesis_selfrepair.py`; `ext10_{heads_run,heads_analyze,circuit_run,circuit_analyze,circuit_text}.py`;
  `ext11_writer_{partA,routing,routing_analyze,vocab,vocab_analyze,text}.py`; `ext12_{addback_run (multi-task ext8 driver),
  roleitems_casesets,sink_flags,analyze,complete_text}.py`; `ext8_partial_auc.py` (k ≤ 15 AUC incl. greedy);
  `ext8_plot_simple.py` (add-back figure with greedy / oracle / random only, deletion figure with oracle / random:
  `results/figures/ext8_a{1,3}_curves_simple.png`); `ext7_wg_cf_routing_overlap.py` (final-position routing overlap
  WinoGrande vs CounterFact → `results/tables/ext7_wg_cf_routing_overlap.md`). Team one-pager: `docs/team_brief_winogrande_str.md`.
- Phase 5: `ext13_p5_{build,scan,casesets,jobs,analyze,behaviour,text}.py` + `ext13_p5_chain_{scan,base,resume}.sh`
  (data, base runners via the Phase-3 generic runners, per-condition analysis); `ext13_p5_fix_cpnat_mixtral.sh` (OOM rerun);
  `ext13ab_{run,analyze,plot,ready}.py` + `ext13ab_chain.sh`; `ext13ci_{heads_run,circuit_run,analyze,text}.py` + `ext13ci_chain.py`;
  `ext13ko_run.py`, `ext13wr_*` + `ext13ko_chain.sh`; `ext13syn_all.py` (ladder + curves, re-runnable); `ext13atp_*`.
  Earlier Phase-5 tools: `ext13_{build,scan,casesets,positions,verbs}.py`.
- Phase 6: `ext14_build_*` / `ext14_scan*` / `ext14_casesets.py` / `ext14_jobs.py` / `ext14_chain_base*.sh` / `ext14_chain_base_cell.sh` (one GPU job per cell) / `ext14_base_analyze.py` (p6-data); `ext14_engine_{verify,gate,merge*}` (p6-engine); `ext14_t2_*`, `ext14_causal_{run,analyze}.py`, `ext14_all.py` (re-runs every ext14 table / figure / section), `ext14_analyze_chain.py` (p6-analysis); `ext14ci_*` + `ext14ci_all.py` (p6-circuit); `ext14_synth.py` (coordinator: synthesis figure, `ext14_prereg_check.md`); `ext14_download.sh`; `chain_watch.py --persist --err-files` (Phase-6 options). `gpu_queue.sh` has priorities: names matching `logs/gpu_queue_lowprio.txt` yield while a high-priority job waits.
- Direction 6b: `ext6_str_grid.py <model> --out <str run> [--window 1|5] [--no-special-tokens]` (layer × position grid,
  units packed by suffix length), `ext6_str_grid_verify.py`, `ext6_str_grid_analyze.py` (heatmaps, peaks, last/middle
  ratio, sliding vs adding, GN comparison with the F4 `*_subject` runs), `ext6_str_grid_text.py`, `ext6_str_grid_chain.sh`.

`results/` run directories (each has `run_meta.json`; row-level Parquet: `sweep_rows`, `sweep_routing`,
`sweep_cases`, `expert_rows`, `expert_prefill_*`; extension runs add `zoo_summary.json`, `sink_diag.json`, ...):
- base: `qwen3`, `mixtral` (tokenizer defaults, three case sets), `mixtral_nobos` (paper set, no BOS), `qwen3_alt`,
  `mixtral_alt` (paper_like token rule), `olmoe` (pilot);
- Direction 1: `{qwen3_bos,mixtral_bos,mixtral_nobos}_alllayers`;
- Direction 3: `mixtral_{bos,nobos}_diag`, `mixtral_nobos_prefix_<tok>`, `mixtral_nobos_shift1`,
  `mixtral_nobos_sink_{full,keyonly}`, `mixtral_bos_prefix_bos`, `mixtral_{bos,nobos}_corpus_{wiki,code}`,
  `qwen3_nobos_diag`, `qwen3_bos_prefix_eot`;
- Direction 2b: `{qwen3_bos,mixtral_bos,mixtral_nobos,olmoe}_attnsweep`;
- Direction 2: `<key>_{default,nobos,chat}` for the five zoo models (+ `_attnsweep`), `olmoe_default`;
- Direction 4: `codefact_{qwen3_raw,mixtral_nobos,qwen3_coder_raw,qwen3_coder_chat}`;
- Phase 2: `{qwen3_bos,mixtral_nobos,mixtral_bos}_subject` (F4; `sweep_rows` has `pos`, prefill kinds clean/noised/
  noised_lastonly/noised_exceptlast, expert kinds incl. `expert_fixed`), `{qwen3,mixtral_nobos,mixtral_bos}_metrics`
  (F5; six metric columns), `{qwen3,mixtral_nobos,mixtral_bos,olmoe}_heads` (`head_rows.parquet`, `head_attn_final.npz`),
  `{qwen3,mixtral_nobos}_subsets` (`subset_rows.parquet`, all 2^k−1 clean-active subsets + same-pass reference rows).
- Direction 6: `{qwen3,mixtral_nobos,mixtral_bos}_str` (`str_candidates.parquet` every symmetric candidate + Δ_donor +
  slot; donor-level `str_sweep_rows` (kinds clean/corrupt/layer, `slot`), `str_sweep_routing` (slot −1 = clean),
  `str_expert_rows` (all layers; Mixtral L18–21 with `expert_scaled` pairs), `sweep_cases` (delta_corrupt = donor mean));
  GN baselines = the Direction-1 `*_alllayers` runs restricted to the same cases. Direction 6b adds
  `str_grid_w{1,5}_rows.parquet` (donor level: case, pos, token group, layer, window bounds, Δ, rescue, p(true), rank) and
  `str_grid_w{1,5}_prefill.parquet` to `qwen3_str` and `mixtral_bos_str`.
- Phase 3: `wino_<qwen3|mixtral_bos|mixtral_nobos|olmoe>` (competence scans), `wino_{qwen3,mixtral_bos}_str` (W2–W6, W4, grids,
  heads), `wino_role_*`, `ioi_*`, `{qwen3,mixtral_bos}_str_attnsweep`, `*_addback` (add-back curves).
- Phase 4: `{qwen3,mixtral_bos}_knockout` (items, ko_rows_<phase>_*.parquet with condition `sig` = experts|pos|mode, controls,
  plans), `{qwen3_str,mixtral_bos_str,wino_qwen3_str,wino_mixtral_bos_str,ioi_qwen3_s2io}_circuit` (head singles, head DLA),
  `{qwen3,mixtral}_circuit` (mixed greedy / static rows), `{qwen3,mixtral_bos}_writer_{routing,vocab}`,
  `wino_*_str_addback_rep`, `*_str_addback_fold_rep`, `wino_mixtral_nobos_str[_addback]`, `wino_roleitems_*`.
- Phase 5: `p5_<cond>_<proto>` (base runs), `p5_<cond>_<proto>[_rep]_ab` (add-back), `p5_<cond>_<proto>_ci` / `p5_<proto>_ci`
  (heads + experts), `p5_<proto>_ko*` / `p5_<proto>_wr*` (knockout, writers), `p5_atp_*`, `ext13syn_gpucheck`, `wino_ref_<proto>`
  (scans), `wino_ref_F1_<proto>` (pre-neutral record). Data in `data/wino_ref/`.
Tables: `results/tables/table_01..16` (base), `ext{1,2,2_attn,2_zoo,3,4}_*`, `ext5_{subject,rank,heads,metrics}_*`, `ext6_str_*`, `ext7_*`, `ext8_*`, `ext9_*`–`ext12_*`, `ext13*`;
figures likewise; sections in `results/sections/`; analysed numbers in `results/{summary,ext1_summary,
ext2_attn_summary,ext2_zoo_summary,ext3_numbers,ext4_summary,mixtral_compare,ext5_subject_summary,ext5_rank_summary,
ext5_subsets_summary,ext5_heads_summary,ext5_metrics_summary,ext6_str_summary,ext6_str_grid_summary,ext7_wino_summary,
ext7_controls_summary,ext8_addback_summary,ext9_knockout_summary,ext10_circuit_summary,ext11_writer_summary,
ext12_complete_summary,ext13base_summary,ext13ab_summary,ext13ci_summary,ext13ko_summary,ext13syn_summary,ext13atp_summary}.json`.

Recipes:
- Phase 6: `p6_<cell>_<proto>` (tier 1; protos qwen3, mixtral_bos, mistral7b_bos, qwen2_7b, qwen2_57b, qwen3_{4b,8b,14b}), `_t2` (tier 2, e1_a2e), `p6_causal_*`, `p6ci_*` (C1 / C2 / C3), `dial_scan_<proto>` (competence scans), `<proto>_str` (CounterFact filters for the new models). Data in `data/dial/` (registry `p6_conditions.json`, pre-registration, QA, build report).
- *Paper protocol on a new MoE model*: add a `MODELS` entry (family must be Qwen3-MoE, Mixtral or OLMoE; other
  families need `arch.py` key templates and possibly engine work), write `data/model_usage/<key>.json` with
  `ext2_zoo_usage.py`, then `ext2_zoo_filter.py` → `ext2_zoo_sweep.py` → `ext2_zoo_expert.py` → `ext2_zoo_analyze.py`.
- *New intervention*: add a kind to `KINDS` and its vector in the engine's spawn-vector builder; verify on OLMoE
  against transformers hooks as `ext2_attn_verify.py` does; re-run `verify_olmoe.py` and confirm identity with the
  previous `results/verify_olmoe*.json`.
- *New counterfactual dataset*: produce `data.Case`-compatible objects (ids, subject_pos, true_id, foil_id) as
  `ext4_data.py` does, then reuse `ext4_scan.py` / `ext4_run_expert.py` / `ext4_analyze.py`.
- *Rebuild deliverables*: `python scripts/build_final_report.py` (base) and `python scripts/build_extensions_report.py`.

## 6. Conventions and rules for work here

- The paper's Table 8 case IDs (`data/paper_case_ids.json`) are the PRIMARY case set; our own strict/relaxed sets are
  secondary. Keep the discovery/validation assignment from the paper. Instruct variants are evaluated on their base
  model's paper case set for comparability, plus their own strict set.
- Protocol labels: `default` = tokenizer defaults, raw cloze; `nobos` = no special tokens (the paper's protocol; for
  Qwen3 and OLMoE `default` ≡ `nobos`); `chat` = chat template with the cloze prompt inside the assistant turn. Keep the
  main tables on the documented default and report variants as labelled runs. For any Mixtral experiment meant to
  match the paper, use `--no-special-tokens`.
- Prefer counts and set membership (activity counts, funnel pass counts, selections) as "fingerprints" when comparing
  with the paper; means carry bf16 noise (per-case rescue ±0.1–0.6, 128-case means ±0.02–0.05).
- No quantization, ever: bf16 weights and activations are the object of study.
- Every run dir gets a `run_meta.json` (model, flags, case sets, chunking, command). Save row-level Parquet after
  every pass. Log every milestone to `logs/PROGRESS.md` (append-only, UTC timestamps).
- Parallel agents own disjoint files (base modules vs `ext*` modules, one script prefix per direction) and share the
  GPU only through `gpu_queue.sh`; never stop a running chain to edit it, append a new chain.
- Commits: trailer `Co-Authored-By: Claude <model of the session> <noreply@anthropic.com>` (Fable 5.1 through Phase 6, Opus 5.5 for
  Phase 7, Fable 5.2 for Phase 8, Opus 5.5 for Phase 9 and Phase 10). Pushing works from this shell (the
  user's GitHub credentials are configured); commit sub-agent outputs selectively with `git add <paths>`.

## 7. Unattended / headless workflow (see PLAYBOOK.md)

Three patterns were used and are documented in PLAYBOOK.md:
- *Headless agent* (2026-09-03): an interactive session wrote `HANDOFF.md`, the **user** started
  `scripts/run_agent.sh` in tmux (the permission classifier blocks an agent from launching another Claude process),
  the agent executed until `results/DONE`; the supervisor now parses usage-limit reset times and sleeps until then.
- *Coordinator + sub-agents* (2026-09-14): one session planned (`RESEARCH_PLAN.md`), launched one sub-agent per
  direction with a brief (goal, owned files, deliverable section, PROGRESS entries, final-report format), serialised
  the GPU with `gpu_queue.sh`, reviewed sections and committed. Sub-agents die at the account usage limit; GPU chains
  run detached and finish anyway; on reset, resume the agent with "resume from disk, do not redo GPU work".
- *Coordinator + sub-agents with detached chains and a handshake* (Phase 5, 2026-10-11/12; PLAYBOOK.md section 7): a data agent
  writes a condition registry (`data/wino_ref/p5_conditions.json`) and exact PROGRESS lines (`[p5-data] BASE READY <cond>/<proto>`);
  downstream agents' detached chains wait on those lines, run their GPU stages through `gpu_queue.sh` and refresh analyses / sections
  automatically, so no agent has to stay alive. The coordinator keeps `scripts/chain_watch.py` armed under the Monitor tool (failed
  jobs, tracebacks, chain exits, GPU idle with chains alive, long jobs, stage completions) and re-arms it every 30 min. Lessons:
  a usage limit kills every sub-agent at once (chains survive; resume each agent from disk); an analysis crash inside a chain can
  silently block downstream stages (watch analysis logs, not only GPU return codes); long-prompt conditions OOM at the default row
  budgets (rerun with smaller budgets via `.done_<stage>` markers).
- On any resume: read `logs/PROGRESS.md` (tail), `logs/gpu_queue.log`, `logs/chain*.log`, `logs/agent_status.txt`
  if present, then the run dirs' `run_meta.json`, to find the first unexecuted step.

## 8. Document map

- `README.md` public overview, headline table, how to reproduce, extension summary.
- `PLAN.md` feasibility analysis (why layer streaming), full implementation checklist, assumptions.
- `RESEARCH_PLAN.md` the four extension directions, experiments, agent assignment, user decisions.
- `HANDOFF.md` the operational brief the headless agent executed for the base reproduction.
- `PLAYBOOK.md` the unattended-run process, timelines, problems and fixes (all three patterns).
- `docs/team_brief_winogrande_str.md` (Phase 3/4) and `docs/team_brief_phase5.md` (Phase 5) team one-pagers; the published Phase-5
  page's HTML source is `docs/pages/team_brief_phase5/index.html` (figures from `results/figures/`; artifact JQ9nWn4wno8CuJ8Gte3qZw).
- `docs/team_brief_phase6.md` and `docs/pages/team_brief_phase6/index.html` (Phase 6 team page, artifact 3KKhAYJxcBw2M21VKoL1FE; figures from
  `results/figures/`); `docs/phase6_literature_scan.md` / `docs/phase6_literature_review.md`; `data/dial/preregistration.md` (Phase 6 predictions).
- Phase 7: `docs/relp_moe_implementation_guide.md`, `docs/relp_sva_experiment_protocol.md` (user's RelP guide / protocol), `docs/relp_moe_plan.md`
  (plan + live status), `docs/relp_moe_stream_notes.md` (engine evidence, deviations), `results/sections/relp_moe_sva.md` (report).
- Phase 8: `docs/relp_moe_phase8_plan.md` (meeting notes verbatim, work items, live status, analysis decisions), `results/sections/relp_moe_p8.md` (report, stages 1-2).
- Authors' code cross-check: `docs/relp_transluce_check.md` (comparison table, the causal-mask finding, step-2 results).
- Phase 9: `docs/relp_moe_phase9_plan.md` (feedback mapping, plan, live status, incidents and analysis decisions in section 10), `results/sections/relp_moe_p9.md` (report), `docs/relp_moe_phase9_summary.md` (Chinese results summary).
- Phase 10 literature: `docs/relp_moe_literature_review.md` (synthesis by paper question, novelty table, corrections), topic reviews
  `docs/lit/{moe_attribution_novelty,ig_methods,relp_rules,circuit_evaluation,moe_specialisation,early_experts,llama_moe_candidates}.md`,
  merged BibTeX `docs/lit/references.bib`.
- Paper plan for ICML 2027 (2026-12-07): `docs/paper_storyline_icml2027.md` (storyline options, recommended S+B outline, figures, cut list,
  positioning, reviewer controls, ICML 2027 rules, decisions); exemplar / reviewer studies `docs/lit/paper_exemplars_{benchmarks,moe,theory,findings}.md`,
  `docs/lit/paper_reviewer_expectations.md`.
- Phase 11 (2026-12-13/14, meeting of the week of 2026-12-07; COMPLETE, committed and pushed 2026-12-14 as ca9fd21; 11.5 GPU-h; large node-score tensors / corpus routes / cache aliases kept on the root disk only, see the Phase 11 block in .gitignore): plan + execution + status `docs/relp_moe_phase11_plan.md`; synthesis `results/sections/relp_moe_p11.md`; component sections `results/sections/relp_moe_p11_{arora,tests,moe,theory}.md`; Chinese summary `docs/relp_moe_phase11_summary.md`; literature `docs/lit/{relp_drawback_novelty,coalitions_interactions,ig_vs_shapley,moe_mechanisms_align,dense_mechanisms_align}.md`; scripts `scripts/relp_p11_*`; outputs `results/relp_p11/`; log tags `[relp-p11]`, `[p11-<agent>]`. Headlines: RelP drawback real and general (not numerics, not gating; partly first, Li & Subramani precede); RelP-cf beats Arora et al.'s RelP on Gemma-2 but not on Llama-3.1-8B in their pipeline (signed selection helps every method); early-site coalitions are inherited from dense MLP neurons; the routing channel tracks label information in later routing.
- Phase 10 (paper plan): `docs/relp_moe_phase10_plan.md` (meeting notes of the week of 2026-11-23 verbatim, note -> evidence -> gap
  table, paper outline under Sarah's storyline, literature seed scan, work items L / A / X, decisions, timeline, live status).
- `results/REPORT.md` base deliverable: sections 1–8 plus 6b (Mixtral without BOS).
- `results/EXTENSIONS_REPORT.md` extension deliverable, assembled from `results/sections/ext*.md`.
- `docs/ext3_literature_review.md` attention sinks, BOS, MoE routing, tokenisation conventions (30 references).
- `data/codefact/build_stats.md`, `data/codefact/samples.md` CodeFact construction and eyeballed examples;
  `data/model_usage/*.json` per-model tokenisation / template specs.
- `logs/PROGRESS.md` timestamped log of everything that happened, including handovers and incidents.
- Paper PDF / LaTeX are gitignored (`2606.03780.pdf`, `paper.txt`, `paper_src/`); present locally on this machine.
  Also gitignored: `2309.16042.pdf` (Zhang & Nanda 2024, activation-patching best practices; basis of Direction 6).
