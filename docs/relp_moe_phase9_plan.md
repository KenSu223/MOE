# Phase 9: IG as a baseline, two more MoE models, an expert specialization map, and dense vs sparse circuits

**Status: COMPLETE 2026-11-20 (54.3 GPU-h; report `results/sections/relp_moe_p9.md`). Nothing committed.** Approved by the user on 2026-11-18, after the team's feedback on Phase 8,
without a further approval round: "1, 2, 3, 4 all directly; OLMoE yes; download and run Mixtral-8x22B; step 4 with the largest task
range, including WinoGrande and IOI". Provisional (to be revisited after the results): the main line in section 2 and the primary
criterion = grouped held-out rescue (each method's top-K set patched on held-out pairs), list overlap with exhaustive patching secondary.

Builds on Phase 7 (`docs/relp_moe_plan.md`, `results/sections/relp_moe_sva.md`) and Phase 8 (`docs/relp_moe_phase8_plan.md`,
`results/sections/relp_moe_p8.md`). Log tag `[relp-p9]`. Report: `results/sections/relp_moe_p9.md`.

## 1. The team's feedback (2026-11-16/17) and where each point is answered

| # | feedback (paraphrased) | answered in |
|---|---|---|
| F1 | why rc looks noisier (more scattered, more grey) in the four-task SVA plot | step 1a |
| F2 | overall goal; is activation patching the ground truth; RelP misses early experts -> does it fail in some settings | section 2, steps 2-3 |
| F3 | contribution: why RelP works in our setting; how it transfers from dense to sparse | section 2, step 4d |
| F4 | add IG as a baseline vs patching / RelP | step 2 |
| F5 | critical difference IG vs RelP: is it the interpolation | step 2b, 2c |
| F6 | 8-step RelP vs IG; where IG sits in the comparison plot; is 8-step RelP basically IG | steps 1c, 2a |
| F7 | cool tasks unlocked by RelP's efficiency | step 4 (map of 16 tasks; nominate-then-patch) |
| F8 | circuits per task -> expert roles -> neuron level; MoE circuits sparser than dense; less superposition in MoE | step 4b-4d |
| F9 | one expert routed in both runs: RelP ~ patching; one-sided: larger differences (restates Phase 8 section 2.7) | report, kept |
| F10 | shortcomings of RelP; what we learn about MoE | section 2, report |
| F11 | a fix for RelP's miss of early-layer experts | steps 2a-2d |
| F12 | other model families (expert count / size); replicate on a model similar to Mixtral | step 3 |
| F13 | another evaluation besides faithfulness / completeness and patching | step 1d (area under curves), 2d, 4b (cross-task patching) |
| F14 | why Mixtral L0E002 (96 % rescue on SVA) is unimportant on CounterFact / two-hop | step 1b |

## 2. Main line (provisional)

1. **It works:** RelP ported to MoE with a frozen router selects the same late experts as exhaustive patching, at a fraction of the cost.
2. **Where it fails and how to fix it:** early-layer information travels through which experts later layers choose (MoE-specific) and
   through large single-expert writes; a frozen-router, single-point method cannot see it. Interpolation (IG) recovers it.
3. **What it teaches about MoE:** with the cheap method (plus patching verification of its nominees) we map which experts serve which of
   16 tasks, go down to neurons, and compare MoE with dense models of the same family.

Ground truth: single exact patches have a bf16 / routing noise floor (Phase 8 section 2.4), so the reference is the effect of SETS measured
by patching on held-out pairs (rescue curves), not the order of single exhaustive patches.

## 3. Step 1 (CPU only): write-up, IG naming, area under the curves

- 1a. rc vs other SVA tasks (F1): unit counts per task (positions from the changed word to the final token), share of units whose exact
  mean is within 2 SE of zero, paired difference, top-K overlap. Table + one paragraph (report section 1).
- 1b. Mixtral L0E002 across tasks (F14): layer-0 subject-token routing shares and effects per task (SVA: 100 % of pairs, 5.8-9.9;
  CounterFact: spread over E1 / E4 / E7 / E2 / E3, 0.2-0.6 each; two-hop: E2 1.1 of 15.3) -> layer-0 experts specialise by token type,
  not task.
- 1c. Names (F6): the 8-step path variant "plain gradient through the routing weights" is IG over the inputs (Hanna et al. 2024's
  EAP-IG-inputs, but integrated along the realised activation path; MIB's "AP-IG-inputs"). Label it "IG (inputs)" in every table / figure /
  report from Phase 9 on; "8-step RelP" = RelP rules + interpolation. Regenerate the Phase-8 figures with IG drawn in every comparison
  (rank scatter, add-back, sites).
- 1d. Area under the rescue curve (F13), MIB-style: normalised area over log K in [1, 200] (expert-positions) for every ranking x cell,
  SVA and stage 3; one summary table (`results/tables/relp_moe_p9_auc.md`).
- 1e. Report skeleton `results/sections/relp_moe_p9.md` with the main line of section 2 and the answers to F1-F14.

## 4. Step 2 (IG baseline; ~3-4 GPU-h)

Literature (checked 2026-11-18): Marks et al. 2024 (Sparse Feature Circuits, eq. 4) interpolate the node's OWN activation
(alpha * a_clean + (1 - alpha) * a_patch, N = 10, alpha = 0 .. 0.9), nodes of one layer in parallel; they report that attribution
patching underestimates layer-0 MLP and early residual nodes and that IG fixes it. MIB (Mueller et al. 2025) compares AP-IG-inputs
(Hanna et al. 2024, interpolate the input embeddings, Z = 5) with AP-IG-activations (Marks et al., cost O(Z * L)); IG-inputs with
counterfactual ablations is best overall.

- 2a. IG (inputs) on all four SVA tasks x two models: path variants relp, relp_rw, grad_rw (= IG), and grad (new: frozen-router path,
  the missing cell of the Phase-8 table) with 8 steps (rc and within_rc are new; simple / nounpp rerun with the extra variant).
  Also the "standard" EAP-IG-inputs form (total difference q_A - q_B times the mean gradient along the path) next to our path-integral
  form (sum of increments times the trapezoid gradient), from the same pass.
- 2b. Step convergence: 16 and 32 steps on simple and nounpp (both models): unit-level r with 8 steps, top-K overlap, early-site recovery.
- 2c. IG (activations), Marks et al. definition: for each layer l and alpha in {0, 0.1, ..., 0.9}, run the corrupted input, set the
  layer-l MoE output at every position to alpha * A + (1 - alpha) * B, later layers natural (their own routing), gradient of the metric
  through later layers (true gradient incl. routing weights), score of expert e at (l, t) = mean_alpha lambda_l(t) . (c_e^A - c_e^B).
  New code `moetrace/relp_moe_p9.py` (imports the engine, edits nothing) with a test against brute-force autograd on tiny checkpoints.
  Scope: simple and nounpp, 60 discovery pairs, both models (rows = pairs x L x 10, rows join at their layer).
- 2d. Nominate-then-patch (F7, F11): RelP / IG / union nominate their top N (20, 50, 100, 200); only the nominees are patched; the list is
  re-ranked by the patch effect. CPU simulation on the existing exhaustive grids (discovery), then held-out rescue curves for the re-ranked
  lists (GPU, add-back runner, SVA + stage 3). Report the patching cost (rows) vs exhaustive.
- 2e. Held-out rescue curves of IG (activations) and of the frozen-router path cell next to RelP / IG (inputs) / exact / Lu.

## 5. Step 3 (two more MoE models)

- 3a. **OLMoE-1B-7B-0125** (16 layers, 64 experts, top-8; manifests `data/relp_sva/olmoe_paper_v1`, pinned in sources.lock.json): the full
  Phase 7 + 8 SVA pipeline, paper profile, bf16: verify, RelP scores (zero / mean_q_routed), validation / test, endpointB, exhaustive grid
  (patch_full), noise repeats, probe, rules, IG paths (step 2 variants), freeze, neurons, add-back (+ nominate-then-patch).
- 3b. **OLMoE in fp32** (F2, noise floor): exhaustive grid + noise repeats + rules in fp32 on two tasks. Prediction: the repeat SD of single
  patches drops by >= 10x and per-unit RelP-exact agreement in early layers rises (the floor is bf16 rounding x routing near-ties).
- 3c. **Mixtral-8x22B-v0.1** (56 layers, 8 experts, top-2, `<s>` kept; revision e1cd34ff, 281 GB; F12): SVA manifests with its tokenizer
  (`scripts/relp_sva_prepare.py --model mixtral22`, lock entry added), verify gate, then the pipeline of 3a without neurons and the grouped
  profile; freeze only for the top early unit(s) and the late top-20. Smoke first for memory (5 GB per layer).
- Predictions (written before the runs): P1 in subject-final SVA tasks one layer-0 subject expert of Mixtral-8x22B carries most of the paired
  difference, as L0E002 in Mixtral-8x7B; P2 late final-position experts agree (same top-1 in >= 3 / 4 tasks, last-8 Pearson >= 0.9) in both
  new models; P3 RelP misses the early site, IG (inputs) recovers >= 50 % of it; P4 OLMoE (64 experts, top-8) behaves like Qwen3 (no single
  early expert; later-routing share of the early gap >= 50 %); P5 = the fp32 prediction of 3b.

## 6. Step 4 (largest task range; specialization map, neurons, dense)

- 4a. **Tasks** (16; existing pair files, competence-filtered): SVA simple / nounpp / rc / within_rc (`data/relp_sva`), CounterFact and two-hop
  (`data/relp_p8`), IOI S2 -> IO (`l_ioi`), ladder binding / antonym / property / induction (`l_bind`, `l_ant`, `l_prop`, `l_ind`), WinoGrande
  original sentence entity -> attribute (`e3_e2a`, = the Phase-3 option swap) and attribute -> entity (`e3_a2e`), stated (`e1_e2a`, `e1_a2e`),
  P3 frame (`e3p3_a2e`) (Phase-6 registry `data/dial/p6_conditions.json`). Models: Qwen3, Mixtral-8x7B (BOS), OLMoE where its competence
  allows (pairs re-tokenised and re-scanned), dense Qwen3-4B / Mistral-7B for 4d.
  Adapter: Phase-6 / Phase-3 pair files -> `data/relp_p9/<model>_<task>_v1/` in the stage-3 manifest format (clean / reference ids, target /
  foil, changed positions, roles: last changed token and final token; calibration / discovery / validation / test). Runner: the stage-3
  runner generalised to any manifest task.
- 4b. **Per task x model:** verify gate, RelP + plain gradient + IG (inputs) scores, nominate-then-patch (union of top-100 per method, both
  roles), held-out rescue curves (RelP, IG, verified union, random, Lu-style). Exhaustive grids only where they already exist.
  **Map:** the union of every task's verified top-20 patched on EVERY task (cross-task patching, so off-diagonal entries are measured):
  expert x task effect matrix; per expert a specialisation index; task clustering by shared experts; generalists vs specialists; early
  (token-type) vs late (task) experts; relation to the attention share of the Phase-5/6 ladder.
- 4c. **Neurons:** RelP neuron scores per task; top-100 verified by single-neuron patches; neurons needed for 80 % of the expert-level rescue
  (held-out neuron add-back); neuron overlap across tasks (how many tasks a neuron serves; a proxy for polysemanticity, not a measure of
  superposition itself).
- 4d. **Dense vs MoE (F3, F8):** a dense RelP stream module (`moetrace/relp_dense_stream.py`: dense MLP = one always-routed expert of weight 1;
  forward checked against transformers, RelP rules = the RelP paper's dense rules; tests on tiny random checkpoints) so that all Phase-8
  tools run unchanged. Pairs: Qwen3-30B-A3B vs Qwen3-4B (active-parameter match; Qwen3-8B / 14B only if disk allows), Mixtral-8x7B vs
  Mistral-7B (control: Mixtral's experts are Mistral-7B's MLP neuron for neuron, Phase 6). Measures per task: neurons for 50 / 80 % of the
  rescue (absolute and as a share of the active MLP neurons per token), concentration of neuron scores, cross-task neuron overlap.
  Predictions: D1 Qwen3-30B-A3B needs fewer neurons than Qwen3-4B for the same rescue and its neurons serve fewer tasks; D2 Mixtral ~
  Mistral-7B on both measures (upcycled model).
- Disk: the NVMe has ~30 GB free after Mixtral-8x22B; Qwen3-4B (8.0 GB) + Mistral-7B (14.5 GB) fit; larger dense models need Mixtral-8x22B
  deleted first (ask the user then).

## 7. Execution, agents, budget

- Coordinator (this session): steps 1, 2, 3 and the step-4 runs / analysis; chains under `scripts/gpu_queue.sh`; `chain_watch.py` under
  Monitor.
- Sub-agent **p9-data** (owns `scripts/relp_moe_p9_prepare.py`, `data/relp_p9/**`): the step-4 adapter and manifests (+ OLMoE re-tokenisation
  and competence scans), PROGRESS lines `[p9-data] READY <model>/<task>`.
- Sub-agent **p9-dense** (owns `moetrace/relp_dense_stream.py`, `tests/test_relp_dense_stream.py`, `scripts/relp_dense_verify.py`): the dense
  module and its verification; downloads Qwen3-4B-Base and Mistral-7B-v0.1 at pinned revisions after the Mixtral-8x22B download.
- GPU order: OLMoE pipeline (~1.5 h) and step 2a / 2b (~1.5 h) -> Mixtral-8x22B smoke and pipeline (~12-15 h) -> step 2c / 2d (~2 h) ->
  step 4 (~15-20 h) -> dense (~4-6 h). Total ~40-45 GPU-h.
- Engine files stay untouched (`relp_moe_stream.py`, `relp_sva.py`, `weights.py`, `arch.py`); new code in new modules.

## 8. Deliverables

`results/sections/relp_moe_p9.md` (steps 1-4), tables `results/tables/relp_moe_p9_*`, figures `results/figures/relp_moe_p9_*`, outputs
`results/relp_p9/`, `results/relp_sva_moe/{olmoe,olmoe_fp32,mixtral22}/`; CLAUDE.md and this file updated at every step end; nothing
committed unless the user asks.

## 9. Live status

- [x] 1a-1e write-up, IG naming, AUC (2026-11-18 07:45Z; `scripts/relp_moe_p9_{step1,auc}.py`, tables `relp_moe_p9_{rc,l0,auc}.md`,
  report `results/sections/relp_moe_p9.md` section 1). The Phase-9 figures with IG in every comparison follow after chain C.
- [x] 2a-2b IG (inputs) all SVA tasks, frozen-router path cell, standard form, 16 / 32 steps: chain A DONE 2026-11-19 12:15Z (0 failures) (`scripts/relp_moe_p9_chain_a.sh`,
  started 07:39Z). Code: `moetrace/relp_moe_p9.py` `standard_triples`; `scripts/relp_moe_p8_run.py` gained `--path-form` and `--dtype`.
- [x] 2c IG (activations) (chain C, done 2026-11-19 14:42Z): `moetrace/relp_moe_p9.ig_activations` (tested against transformers autograd on tiny checkpoints of the 3
  families, `tests/test_relp_moe_p9.py`, 6 / 6 pass; OLMoE smoke: completeness r 0.99 with 4 steps), runner `scripts/relp_moe_p9_run.py igact`;
  chain C (`scripts/relp_moe_p9_chain_c.sh`, waits for chain A). Qwen3 / Mixtral: 60 pairs, N = 5 (MIB); OLMoE: 100 pairs, N = 10 and 5.
- [x] 2d-2e nominate-then-patch + Phase-9 add-back (`scripts/relp_moe_p9_run.py addback`): chain C DONE 2026-11-19 19:05Z (0 failures);
  Mixtral-8x22B add-back in chain B.
- [x] 3a OLMoE pipeline (chain A, done 2026-11-18 18:09Z)   - [x] 3b OLMoE fp32 (done 23:32Z; repeat SD 2e-6 vs bf16 0.05-0.08)
- [x] 3c Mixtral-8x22B (chain B done 2026-11-19 11:34Z; protocol validation / test for simple only, see section 10): downloaded 08:04Z (281 GB), pinned `mixtral22`, SVA manifests = Mixtral-8x7B's token for token, verify PASS
  (2,500 checks, 9 min); chain B (`scripts/relp_moe_p9_chain_b.sh`) running.
- [x] 4a manifests: agent p9-data DONE (45 manifests in `data/relp_p9/`, skips in `skips.json`, `README.md`; group_id = the item, so
  orders / templates of one item stay in one split; dense manifests checked against the pinned dense tokenizers, 18 / 18).
- [x] 4b map (chains D, D2, D3, G; done 2026-11-20): chain D (`scripts/relp_moe_p9_chain_d.sh`; run3 with `--patch-splits discovery --patch-positions roles --directions denoise`,
  add-back `--nominate`), analysis `scripts/relp_moe_p9_map.py`; first cell qwen3/l_ioi done 09:56Z.
- [x] 4c neurons (chain E + G; done 2026-11-20): chain E (`scripts/relp_moe_p9_chain_e.sh`, low priority; `scripts/relp_moe_p9_run4.py neurons / neuronpatch`;
  `multi_backward(agg_positions=...)` added, tested; smoke: top-20 neurons Pearson 0.997 with RelP, random 30x smaller).
- [x] 4d dense (chains F, F2, G; done 2026-11-20): agent p9-dense DONE (`moetrace/relp_dense_stream.py`, tests 28 / 28, adapter `scripts/relp_dense_verify.py`, verify 8 / 8
  bit-exact); chain F (`scripts/relp_moe_p9_chain_f.sh`) running.
- Analysis: `scripts/relp_moe_p9_ig_analyze.py` (methods vs exact, early-site recovery with whole-layer denominators); the Phase-8
  analysis / figure scripts accept `P8_OUT` / `P8_TAG` / `P8_MODELS` so OLMoE and Mixtral-8x22B get their own tables.

- [x] Chinese results summary (2026-11-23, user request): `docs/relp_moe_phase9_summary.md` (includes the 11-22/23 CPU checks and the authors' code cross-check).
- [x] Committed and pushed 2026-11-23 as c62a401 (user request; ~1.07 GB; large regenerable files gitignored, see .gitignore "Phase 9").

## 10. Analysis decisions during the run

- 2026-11-18 10:00Z, first step-4 cell (Qwen3 IOI): the three units with the largest |exact| effect are negative writers (L47E086 -1.9,
  L45E027 -1.7, L46E097 -0.8; the answer's support is spread over many units of ~0.1). The protocol ranks by |value| (relp_sva.rank_indices),
  so the exact list adds the negative units first and its held-out rescue is negative up to K = 100 (RelP 0.75 / IG 0.85 at K = 50).
  Added signed rankings (helpful units first) next to the |value| ones: `exact_signed`, `relp_signed`, `ig_signed` in
  `scripts/relp_moe_p8_run3.py` addback (with `--nominate`) and `scripts/relp_moe_p9_run.py` addback. Every later add-back run has them;
  qwen3/l_ioi/addback (run before the change) is re-run at the end of chain D (moved aside as addback_v1).
- 2026-11-18 10:45Z, p9-dense report: (1) for dense models the matched-random control at MLP level equals the RelP set (one unit per
  layer and position), so random curves are reported for neurons only; (2) patch_p8's internal fused gate_up GEMM differs from the dense
  engine forward by about 1 bf16 ulp (margins up to 0.067 logits; self-consistent within a call) - kept, stated as a caveat; (3) whole-MLP
  budgets <= L at score time (chain F passes --expert-budgets 1 2 5 10 20); (4) smoke evidence: in both dense models the largest exact
  MLP-position unit is layer 0 at the subject token and RelP's per-unit Pearson is 0.41-0.47 (Mistral simple 0.95) -> the early-site
  underestimate may not be MoE-specific; the full dense runs decide how the main line's point 2 is worded (routing = an extra channel in
  MoE on top of the linearisation failure that dense models share).
- 2026-11-19 12:20Z, incidents: (1) Mixtral-8x22B protocol validation / test (relp_sva_moe_run evaluate-multi) OOM for nounpp / rc /
  within_rc also with --eval-chunk 260: evaluate() keeps every label's per-layer q records (8x22B: I = 16,384, 56 layers), so the
  total, not the chunk, sets the memory. Chain B2 stopped; kept for simple. The Phase-9 add-back (label passes sized to memory) gives
  held-out rescue / disruption / keep / remove on all 4 tasks; neuron-level protocol curves for 8x22B exist for simple only.
  (2) Chain C waited 8 min after chain A ended: its wait `pgrep -f relp_moe_p9_chain_a.sh` matched the (still alive) Claude launcher shell
  whose command line contained chain C's own text. Stale launcher shells killed; chain D3 waits on `ps -eo args= | grep ^bash scripts/...`.
  Lesson for detached chains: never wait on a pattern that appears in the launcher's command text.
  (3) Mixtral step-4 path (l_ioi) OOM at --chunk 30 -> chain D2 (chunk 15, --buf-gb 3) re-runs it; chain D3 then re-runs every add-back that
  was computed without IG scores (kept as addback_noig).
  - 13:20Z: run3 addback --nominate refuses when path is incomplete (saves ~30 min per Mixtral cell; D2 runs path + add-back).
