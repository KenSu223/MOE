# Progress log (append-only, UTC timestamps)

## 2026-09-03 02:25 — handoff state
- Plan: PLAN.md. Operational brief for the unattended agent: HANDOFF.md.
- Environment ready: /home/ubuntu/MOE/.venv (torch 2.14 CUDA verified, transformers 5.16.1, safetensors 0.8, pandas, pyarrow, scipy, matplotlib).
- Checkpoints fully downloaded to /opt/dlami/nvme/hf (HF_HOME): Qwen3-30B-A3B-Base (61 GB), Mixtral-8x7B-v0.1 (93 GB), OLMoE-1B-7B-0125 (fp32 shards).
- Data ready: data/counterfact.json, data/paper_case_ids.json.
- Code: nothing under moetrace/ yet. Next milestone: moetrace/weights.py + engine.py verified against transformers on OLMoE.
- Supervisor for the headless agent: scripts/run_agent.sh (launch from tmux; see HANDOFF.md section 0). The interactive VSCode
  session could not launch it itself (blocked by the permission classifier), so the user launches it manually.

## 2026-09-03 02:30 — headless agent running (run 1 started 02:24:30 UTC)
- Note for the agent: moetrace/__init__.py, arch.py, weights.py (timestamps 02:04) were written by a parallel interactive
  VSCode session before you started, not by you. They are unverified drafts: review them and keep, fix or replace as you see fit.
- The interactive sessions will stop editing code from now on and only monitor logs.
- 02:32 user update: the agent MAY use the internet freely (docs, transformers source, ROME reference code, web search).
  HANDOFF.md section 6 has been updated accordingly.

## 2026-09-03 02:40 — headless agent started (run 1, session 353b3fa2)
- Read HANDOFF.md, PLAN.md, TeX source (method, all appendix tables), HF modeling files for qwen3_moe/mixtral/olmoe (v5.16.1),
  model configs and safetensors key layouts. All match HANDOFF section 1.
- Found existing moetrace/arch.py and moetrace/weights.py (layer streamer with pinned double-buffer prefetch). Keeping them.
- Numerics decisions (from HF 5.16.1 source): RMSNorm fp32 -> cast -> *weight; RoPE cos/sin fp32 -> bf16; router logits bf16,
  softmax fp32, top-k, renorm if norm_topk; Qwen3/OLMoE cast routing weights to bf16, Mixtral keeps fp32 (5.16 behaviour);
  per-expert down-proj output (bf16) * weight -> fp32 contribution c_e; block output = fp32 sum of c_e cast to bf16; residual
  stream bf16. Delta for ALL rows computed via the same bf16 bmm on the (true, foil) lm_head rows so that null interventions
  give exactly zero rescue; full-vocab logits recorded for prefill rows as a cross-check and for the top-1 token.
- Next: moetrace/engine.py (two row types, wavefront spawns), verify vs HF on OLMoE.

## 2026-09-03 02:45 — engine written and verified on OLMoE (pilot)
- Code: moetrace/engine.py (streaming executor, prefill + wavefront rows, in-pass intervention vectors for kinds
  zero/layer/expert/expert_scaled/coalition_clean/coalition_union), data.py, noise.py, stats.py, models.py, verify.py;
  scripts/verify_olmoe.py, verify_olmoe_fp32.py, run_filter.py.
- Verification vs transformers 5.16.1 on OLMoE (results/verify_olmoe.json, 50 cases): embed std identical; routing sets
  agree 38/40 (2 flips at near-tied experts); top-1 agreement 98%; Delta_clean max |diff| 0.38 (72% within 0.1);
  Delta_noised max 0.61; layer patches vs HF hooks max 0.58 (58% within 0.1); union coalition == layer patch exactly;
  bmm-vs-full-matmul logits identical (100%).
- These differences looked large, so a noise-floor test was run (results/verify_olmoe_fp32.json, 12 cases, HF fp32 on
  CPU as ground truth): engine-bf16 error vs fp32 (clean mean 0.057/max 0.11; noised 0.146/0.55; L12 rescue 0.15/0.29)
  is the SAME size as HF-bf16's own error (eager: 0.041/0.11; 0.213/0.47; 0.175/0.62; sdpa similar), and HF eager vs
  HF sdpa differ by up to 0.47 on noised prompts. Conclusion: the engine is at the inherent bf16 noise floor; per-case
  rescue carries ~0.2-0.6 bf16 noise on noised prompts (means over 128 cases: ~0.02-0.05). Accepting.
- Zero-intervention wavefront rows reproduce prefill logits to within this same floor (not bit-exact: different matmul
  shapes -> different fp32 accumulation order -> occasional bf16 ulp flips). Documented as a tolerance, not a bug.
- Qwen3 per-layer load 0.65 s cold from NVMe (1.9 GB/s, disk-bound); no loader optimisation needed.
- OLMoE filter dry run (512 tokenizable records): 75% pass strict, 77% relaxed. Very high pass rates -> the paper's 256
  cases are probably the first ~350 tokenizable shuffled records if shuffles match. Checked when Qwen3 scan finishes.
- Launched: Qwen3 filter scan (logs/filter_qwen3.log). Next: sweep pass script.

## 2026-09-03 02:50 — Qwen3 filter scan + layer sweep done
- Filter scan (results/qwen3/filter_scan.parquet, 65 s, one chunk of 1,024 tokenizable records = first 1,048 shuffled
  records): 80% pass strict, 83% relaxed. Only 24 records rejected by the single-token rule.
- Funnel vs paper (case_sets.json -> paper_check): all 256 Table-8 IDs lie within the first 390 records of OUR seed-0
  shuffle (median rank 196) -> the paper's record order is random.Random(0).shuffle of the record list, same as ours.
  235/256 paper IDs pass our strict filter, 240 relaxed; overlap paper-vs-our-first-256-strict = 195. In the same
  390-record prefix, 66 non-paper records pass our strict filter and 21 paper records fail it (some with clean margin
  as low as -4.5, far beyond bf16 noise) -> the paper's Delta values differ from ours for a minority of cases
  (protocol difference, e.g. BOS handling or object tokenisation, not noise). Testing alternatives (BOS prepended;
  object token without leading space) in scripts/funnel_hypotheses.py; results reported either way. PRIMARY case set
  remains the paper's IDs as instructed.
- Layer sweep (results/qwen3/sweep_rows.parquet, 528 unique cases, 25,344 layer-patch rows, 62 s):
  paper set: L*=44 (discovery +0.973), validation +0.941 (paper +0.901 [0.752, 1.053]); next-best L42 +0.625 / L43 +0.620
  (paper L42 +0.592). Our strict 256: L*=44, val +0.921. Relaxed 512: L*=44, val +0.791 (paper +0.846).
- Launched: funnel hypotheses pass, then expert pass at L44 (all Qwen3 sets).

## 2026-09-03 02:58 — Qwen3 expert pass (L44) done; Mixtral chain launched
- Expert pass (results/qwen3/expert_rows.parquet, 528 cases, 36,847 spawn rows at L44, 56 s): expert patches for every
  clean-active expert (+ noised-only-active experts, tagged), all 56 ordered equal-norm pairs per case, coalitions, layer.
- Paper case set, recurrence >= 64/128: 5 candidates; L44E069 selected (all-case discovery mean +0.468; next E027 +0.029).
  Discovery active 114/128 (paper 112), validation active 116/128 (paper 116).
  Validation: expert rescue +0.503 [+0.362, +0.661] (paper +0.463 [+0.344, +0.590]); Spec +0.450 [+0.310, +0.608]
  (paper +0.400 [+0.276, +0.533]); active-random control mean +0.053. Sign-flip p < 1e-4.
  Gate-matched (n=116, paper 116): raw sel +0.555 / ctrl +0.054 / spec +0.501 (paper +0.513 / +0.054 / +0.459);
  equal-norm sel +0.247 / ctrl +0.046 / spec +0.202 (paper +0.239 / +0.051 / +0.188).
  All-active rank (n=116): top-1 61, top-2 82, mean rank 2.47, percentile 0.79, sel-minus-others +0.491 (paper 53/74/2.90/0.73/+0.441).
  Coalitions (extra for Qwen3): clean top-8 +0.916, union +0.932 (= layer patch +0.932 in the same pass; sweep-pass layer +0.941).
  Ratios: expert/layer 0.534 [0.428, 0.633] (paper 0.515), spec/layer 0.478 (paper 0.444).
  Relation-wise validation n's match the paper exactly (P103 12, P27 9, P136 7, ...), confirming the same split.
- Our strict 256 set gives the same selections (L44, E069, val rescue +0.475, spec +0.420).
- Funnel hypothesis round 1 (results/qwen3/funnel_hypotheses.json): BOS makes no difference. Object tokenised WITHOUT a
  leading space: on the 96 prefix cases where both no-space objects are single tokens, 74/75 paper cases pass strict vs
  2/21 non-paper -> the paper likely used tok(obj) (no leading space) for the object token. Round 2 (first-token variants
  over all 380 prefix cases) running in chain1. DEFAULT KEPT: leading-space continuation token (HANDOFF section 3);
  alternative reported.
- chain1 (logs/chain1.log): funnel round 2 -> Qwen3 noise pass (L44/E069, sigma 1,2,4) -> Mixtral filter -> sweep -> expert.

## 2026-09-03 02:56 — monitor note (interactive session, read-only observer)
- Qwen3 main results land inside the paper's CIs; good. Suggestion for the object-token finding: if funnel round 2
  confirms the paper used tok(obj) without a leading space, also run the Qwen3 sweep + L44 expert pass under that
  variant on the paper case set (2 passes, ~2 min) and report it as a "paper-tokenisation" column next to the default,
  since the target token id changes Delta itself, not just the funnel. Same for Mixtral if cheap. Default stays as is.

## 2026-09-03 03:05 — funnel round 2, Qwen3 noise pass, Mixtral filter done; report generator working
- Funnel round 2 (results/qwen3/funnel_hypotheses2.json, all 390 records of the paper prefix): agreement with paper
  membership (paper cases pass & non-paper fail): ours (leading-space continuation token) 0.774; first token of ' '+obj
  0.754; first token of obj 0.726; **no-space token if obj is a single token else leading-space token: 0.949**
  (252/256 paper pass, 16/134 non-paper pass, first-256 overlap 241). Conclusion: the paper most likely resolved object
  tokens with tok(obj) first and fell back to ' '+obj. Kept the HANDOFF default for all main results; added
  --token-rule paper_like to the pass scripts and queued a secondary run on the paper case set (results/*_alt) in chain2.
- Qwen3 noise pass (results/qwen3/noise_rows.parquet): Table 13 reproduces: sigma 1/2/3/4 -> rescue +0.095/+0.439/+0.503/+0.507
  (paper +0.098/+0.406/+0.459/+0.478), drop +1.36/+4.81/+5.62/+5.96 (paper +1.26/+4.91/+5.70/+6.00).
- Appendix D (post-processing): L44E069 selected in 25/25 (seed x threshold) settings, mean val rescue +0.491, spec +0.439
  (paper 25/25, +0.398, +0.344). Relation-held-out: E069 in 5/5 folds, active 230/256, rescue +0.485 [0.389, 0.593],
  spec +0.434 (paper 229/256, +0.443, +0.388).
- Mixtral filter (98 s pass): 2,034 records scanned, 1,010 rejected (32k vocab -> many multi-token objects), 86% strict
  pass; paper IDs within first 580 records; 233/256 pass our strict filter; overlap with our first-256 = 230.
- moetrace/analysis.py + report.py: Tables 1-16 (md + csv), Figure 1, results/summary.json; tested on Qwen3.
- Running: chain1 (Mixtral sweep -> expert). Queued: chain2 (paper_like token-rule runs; HF reference checks with offload).

## 2026-09-03 16:25 — interactive session took over (headless agent hit the account usage limit at 03:02 UTC)
- The agent's run 1 ended with "You've hit your session limit · resets 6:10am (UTC)"; runs 2-20 of the supervisor failed instantly for the same
  reason and the supervisor exited at 03:12. Everything up to the report generator was already done; chain1 finished (Mixtral sweep + expert);
  chain2 finished only the qwen3_alt sweep before the agent stopped it to add a no-BOS option (that edit never executed).
- Resumed at 16:07: implemented `--no-special-tokens` (data.py, protocol.py, run_sweep.py, run_expert.py); launched scripts/chain3.sh:
  Mixtral no-BOS sweep + expert (paper set), Mixtral paper_like token-rule sweep + expert, HF reference checks for both big models.
- KEY FINDING (results/mixtral_nobos, results/mixtral_compare.json): tokenising Mixtral WITHOUT BOS reproduces the paper exactly where the
  default run did not. L19 val rescue +0.446 (paper +0.457); 249/256 paper IDs pass the strict filter (233 with BOS); L19E006 is the sole
  recurrent candidate and is selected (paper E006), clean-active 91/128 disc and 83/128 val (paper 91/83, identical); E006 rescue +0.073
  [+0.007, +0.140] (paper +0.099), Spec -0.171 [-0.262, -0.082] (paper -0.175); active-pair equal-norm check and coalitions (+0.431/+0.454 vs
  +0.461/+0.490) inside the paper's CIs; validation top layer L21 then L19 as in the paper's Table 6. With BOS, routing shifts and E002 becomes
  recurrent (76/128) and specific (+0.205), which is why the default run selected E002.
- Report: scripts/build_final_report.py rebuilds everything and adds section 6b (no-BOS Mixtral) plus figures/fig1_mixtral_nobos.png.
  results/DONE is written once the HF reference checks finish.

## 2026-09-03 16:36 — COMPLETE
- HF reference checks (transformers 5.16.1, device_map=auto with CPU/disk offload, 5 validation prompts each): Qwen3 max |Delta diff| 0.25,
  mean 0.14, top-1 5/5; Mixtral max 0.0625, mean 0.0125, top-1 5/5. Within the bf16 noise floor measured on OLMoE.
- Final REPORT.md rebuilt (sections 1-8 + 6b Mixtral no-BOS); results/DONE written. All paper tables (1-16), Figure 1 (default and no-BOS
  Mixtral variants), row-level parquet for every pass, and the comparison JSONs are under results/.

## 2026-09-14 — extensions phase started (RESEARCH_PLAN.md)
- Four directions planned: (1) joint layer×expert search vs the paper's two-stage selection; (2) generalisation to
  Qwen3-Instruct-2507, Qwen3-Coder-Instruct, Mixtral-Instruct, OLMoE base/Instruct + attention-vs-MoE attribution
  (new spawn kinds attn_layer/block); (3) mechanism of the BOS effect on Mixtral routing (H1 sink relocation,
  H2 BOS semantics, H3 position shift, H4 default expert); (4) CodeFact: CounterFact-style code counterfactuals
  (S1-S3 syntax, R1-R3 recall) on Python.
- User decisions: core model set only; instruct models under both raw and chat-template protocols; Python,
  HumanEval+MBPP+The Stack, paper's absolute thresholds primary; two waves (1+3 first, then 2+4).
- Infrastructure: scripts/gpu_queue.sh (flock-serialised GPU jobs; all agents must use it). Report target:
  results/EXTENSIONS_REPORT.md. Run dirs: results/<model>_<bos|nobos>_<experiment>/ with run_meta.json.
- Wave 1 agents launching: ext1-joint-search, ext3-bos-mechanism, ext3-literature.

## 2026-09-14 00:59 — ext3-literature
- Wrote docs/ext3_literature_review.md (Direction 3 desk research, no GPU): attention sinks / massive activations and BOS
  removal, first-token effects on MoE routing, ROME/MEMIT/EasyEdit tokenisation conventions, patching-robustness tooling
  (TransformerLens prepend_bos, PR #1773), Mistral/Mixtral BOS documentation; H1-H4 evidence table; 9 cheap engine
  experiments; unverified items listed. 30 references, all opened this session.
- Decision-relevant findings: (1) Peng et al. 2026 (arXiv 2603.06591): for Mistral-7B "[BOS] is the sole driver of the
  sink", unlike Llama where a position-0 sink re-forms without BOS; Oh et al. 2025 (arXiv 2410.01866): Mistral/Mixtral
  without BOS put massive activations on the first delimiter, and BOS at position 0 takes them over; Sun et al. 2024 App.
  A.3: Mixtral massive activations partly shift to <s> when BOS is prepended. (2) RoPE is relative (RoFormer), so H3
  cannot act alone; the shifted-position control should equal the no-BOS run up to bf16 noise. (3) ROME/MEMIT/EasyEdit
  rely on tokenizer defaults (no BOS for GPT-2/GPT-J, BOS for Llama/Mistral); the paper's Appendix A never mentions
  special tokens, consistent with a Qwen3-first pipeline that disables them. Literature favours H1 in a Mistral-specific
  form entangled with H2; H4 has only indirect support.

## 2026-09-14 01:10 UTC — ext3-bos-mechanism: engine diagnostics built and verified; GPU chain launched
- Engine (backward compatible, all behind new optional arguments): `PrefillSpec.pos_offset` (RoPE position of the first
  token), `PrefillSpec.sink_donor/sink_vscale` (an extra attendable key/value slot copied from another row's position 0,
  value optionally scaled to 0 = key-only absorber), `DiagSpec` passed to `Engine.run(diag=...)` recording per layer the
  final position's attention distribution per head, every position's residual norm, final-position router logits and
  residual, next-token log-probs, and (optionally) the routing of every token at chosen layers; `moe_forward(...,
  return_logits)`; row-chunked prefill attention (memory bound, identical numerics); chunked `_build_v`.
  `prepare_case(..., prefix_ids)` / `cases_by_id(..., prefix_ids)` prepend arbitrary tokens after object resolution.
- Verified on OLMoE vs transformers 5.16 (results/verify_ext3_diag_olmoe.json): attention probs mean max-diff 0.014,
  hidden norms (hidden_states[l+1] = output of layer l) <= 1.5 % rel., router logits mean max-diff 0.025, all-token
  routing 143/150, token log-probs max-diff 0.17, pos_offset vs HF position_ids max 0.19 (HF's own Delta moves 0.10 on
  average under a +1 shift = bf16 floor). Pilot check re-run and gate (scripts/ext3_gate.py) precede every experiment pass.
- Design changes after the literature review (docs/ext3_literature_review.md): H3 is degenerate (RoPE is relative), so
  `shift1` is only an identity check; the literal "sink transplant" (BOS K/V at every layer) equals the BOS run by
  construction and is used as an identity check of the mechanism (`sinkfull`), the informative variant is the key-only
  sink (`sinkkey`, value = 0); added ',' at position 0; diagnostics record every position for the sink-location analysis.
- Chain scripts/ext3_chain.sh (logs/ext3_chain.log): verify -> gate -> Mixtral passes A (bos, nobos, shift1, eos, bosbos),
  B (nl, dot, comma, the, rare), C (sinkfull, sinkkey) -> Qwen3 (default, eot) -> corpus wiki, code. 8 GPU jobs.

## 2026-09-14 01:12 UTC — ext3-bos-mechanism: gate passed, experiment passes running
- Pilot verification re-run after the engine changes (results/verify_olmoe.json vs verify_olmoe_before_ext3.json): every
  metric identical to the backup (all diffs 0.0000, routing 38/40, rescue curve max |diff| 0.0000): the default engine
  path is byte-identical. Sink-transplant identity check on OLMoE: transplanted-K/V rows reproduce the donor rows
  exactly (Delta max diff 0.0, routing 100 %, layer-patch rescues identical, sink-slot mass identical); shift-by-one
  rows differ from the unshifted ones by <= 0.36 in Delta (bf16 noise; HF itself moves 0.10 on average).
- GPU chain continues: Mixtral pass A started 01:08:54 (5 variants, 2,560 prefill rows, 55,040 spawn rows).

## 2026-09-14 01:15 UTC — ext3-bos-mechanism: Mixtral pass A done (bos, nobos, shift1, eos, bosbos; 88 s)
- bos reproduces the main run (L19 E002 77/84, E006 71/67, strict 233/256), nobos reproduces mixtral_nobos (E006 91/84,
  E002 59/70, strict 249/256). shift1 = nobos to bf16 noise (E006 90/83): RoPE relativity confirmed numerically.
- Final position's attention on position 0 at layer 1: 0.83 with <s>, 0.09 without any token (no position-0 sink
  re-forms in Mixtral without BOS), 0.19 with </s>, 0.45 with <s><s>. </s> at position 0 is destructive (strict pass
  154/256, L* moves to L21, E006 95/86) - not a BOS substitute. <s><s> behaves like <s> (E002 78/86, E006 67/66).

## 2026-09-14 01:20 UTC — ext3-bos-mechanism: Mixtral pass B done (nl, dot, comma, the, rare; 106 s)
- Routing follows the sink, not the token: '\n' (final-position attention on pos 0 at L1: 0.77) and ',' (0.81) reproduce
  the BOS run (E002 73-74/128 disc, E006 68-77, L19 selected, strict 237-239/256); '▁.' (0.08), '▁the' (0.15),
  '▁workspace' (0.06) behave like no token (E006 88-92/128, val argmax L21). H2 (BOS-specific semantics) rejected in its
  strict form; sink formation is token-selective (Mistral: <s> and some delimiters), consistent with Oh et al. 2025.
- Queued one extra batched pass (chain2): attached '.' (28723), ':', '▁of', lone '▁', <unk>.

## 2026-09-14 01:25 UTC — ext3-bos-mechanism: Mixtral pass C done (sink transplant)
- sinkfull (no token; <s> key+value from the BOS run as an extra attendable slot at every layer) = BOS run: L19 routing
  agreement 0.99, E002 77/84, E006 71/68, E002 selected with spec +0.189 - the whole BOS effect is carried by position
  0's K/V (as the causal-attention argument predicts). sinkkey (key only, value 0): attention parks on the slot
  (~0.75 mass) but the model breaks (strict 172/256, Delta_clean +2.9, agreement 0.37 with BOS / 0.29 with no-BOS):
  the sink is an absorber AND a constant value bias; pure mass absorption is not the mechanism.
- Strata (passes A+B): prompts whose final position carries the maximal residual norm without BOS (63/256) have L19
  routing agreement 0.06 (0.75 elsewhere), E006 active 31 -> 63, E002 44 -> 15; subject-at-position-0 prompts 0.51
  vs 0.88 when the subject comes later; E006's contribution norm at L19 is 61 without BOS vs 24 with BOS.

## 2026-09-14 01:18 UTC — ext1-joint-search
- GPU (all through scripts/gpu_queue.sh): expert pass at EVERY layer, `--no-pairs`, layer-chunked to bound wavefront rows (one Qwen3 pass
  at 86k rows used 16 GB, so 4 chunks per run): `results/qwen3_bos_alllayers` (48 layers, 350,056 rows, 4 x ~50 s), `results/mixtral_bos_alllayers`
  (32 layers, 91,142 rows, 4 x ~80 s), `results/mixtral_nobos_alllayers` (paper set, `--no-special-tokens`, 46,560 rows, 4 x ~78 s); ~14 min GPU.
  `scripts/run_expert.py` gained `--layer-chunks N` and `--dry-run`; per-chunk parquet merge; `run_meta.json` in each run dir.
- Analysis (`moetrace/ext1_analysis.py`, `scripts/ext1_analyze.py`): per-layer recurrence-first best expert (curves + Spec), joint argmax over
  all recurrent (layer, expert) pairs on discovery evaluated on validation, concentration Rescue(e*)/Rescue(block), Appendix-D grid for the joint
  search, exhaustive scan of L42/43/45 (Qwen3) and L20/21 (Mixtral), paired winner-vs-two-stage tests. Fast path verified identical to
  analysis.evaluate_expert. bf16 fingerprints vs the base passes: L44E069 +0.499 vs +0.503, L19E002 +0.363 vs +0.352, L19E006 +0.063 vs +0.073.
- Qwen3 (paper set): joint winner = two-stage winner L44E069 (val +0.499 [+0.357, +0.659], Spec +0.443). BUT L42E115 (active 126/128 disc,
  123/128 val) is a second near-equivalent expert: val +0.447 [+0.363, +0.537], Spec +0.423 [+0.339, +0.510]; joint discovery argmax on the
  strict and relaxed sets and in 30/75 grid cells (5/10/15); L42 concentrates 72% of its block rescue in E115 vs 53% at L44; per-case
  correlation with E069 r = 0.27, union rescues 89% of val cases (per-case max +0.75 vs L44 block +0.94). No expert of L43/L45 comes close.
- Mixtral BOS: joint = two-stage L19E002 in all sets, 17/25 grid cells; the 8 others are threshold 80/96 cells where L19 has no recurrent
  expert at all (two-stage returns nothing) and the joint search falls back to L21E001 (+0.27) / L18E001 (+0.24).
- Mixtral no-BOS (paper protocol): joint winner L18E001 (rank 1 disc.; val +0.139 [+0.081, +0.205], Spec +0.098 [+0.040, +0.162]) vs two-stage
  L19E006 (rank 4; +0.063 [-0.009, +0.134], Spec -0.159). Paired: rescue +0.077 (p = 0.08), Spec +0.257 (p < 1e-4). L19E006 never wins in
  25 grid cells (winners L21E001 x12 at thresholds 32-48, L22E001 x8, L18E001 x2); the per-split two-stage layer flips to L21 in 4/5 seeds
  where nothing is recurrent at >= 64. L21E001 has the best validation rescue of anything evaluated (+0.29) but is active in only 59/128.
  E001 is the strongest expert of L17/L18/L21/L22 under BOTH protocols (not a BOS artefact); L19E002 is the strongest L19 expert even
  without BOS (+0.22) but fails recurrence there.
- Outputs: results/sections/ext1_joint_search.md, results/ext1_summary.json, results/figures/ext1_curves_{qwen3_bos,mixtral_bos,mixtral_nobos}.{png,pdf},
  results/tables/ext1_{top10,stability,neighbours,concentration,best_expert_by_layer}_<run>.{md,csv}, ext1_layer_curve_*.csv,
  ext1_all_candidates_*.csv, ext1_neighbours_all_*.csv, ext1_mixtral_E001_by_layer.{md,csv}, ext1_summary.{md,csv}.

## 2026-09-14 05:15 UTC — ext3-bos-mechanism: all passes done, section written (agent resumed after the usage-limit reset)
- Passes D (dot2, colon, of, space, unk), Qwen3 (default, eot) and the two corpus passes (wiki, code; 400 x 127 tokens
  x 2 protocols each) finished 01:15-01:22 UTC (10 ext3 GPU jobs in total, ~16 GPU minutes). scripts/ext3_analyze.py
  rebuilt every table/figure (results/tables/ext3_*, results/figures/ext3_*) and results/sections/ext3_bos_mechanism.md
  (verdict in results/sections/ext3_conclusion.md, appended by the script).
- Verdict: H1 in a Mistral-specific form. <s>'s only channel is its prompt-independent per-layer K/V (sinkfull = BOS run,
  agreement 0.99); Mixtral forms no position-0 sink without it; the massive-norm state forms on the first delimiter /
  function word and, in 63/256 prompts (58 without any delimiter), on the FINAL preposition of the cloze. Those 63 are
  the whole L19 effect: their final residual is the sink state (router logits identical to <s>'s, sd 0.008), routed to
  E006 in 63/63 (31/63 with BOS; agreement 0.06 vs 0.75 elsewhere). E006 is the L19 sink expert (P(E006|<s>) = 1.00,
  P(E006|1st content token) = 0.67 vs base 0.25) and otherwise an ordinary expert (corpus usage 0.24-0.25, position
  entropy 0.997, protocol Delta < 0.01). H2 rejected in strict form: '\n', ',', ':', attached '.', lone space and 'of' at
  position 0 restore BOS-run routing (agreement 0.76-0.80, E002 selected, spec +0.09..+0.15); '▁.', 'the', 'workspace'
  do not; </s> and <unk> are destructive. Key-only sink (value 0) breaks the model: absorber AND value bias both needed.
  H3 degenerate (RoPE relative; shift1 = nobos to bf16 noise). Qwen3: L44E069 survives <|endoftext|> (rescue +0.46,
  spec +0.40; no position-0 sink in Qwen3 either way). OOD: prompts 0.16 nats/token less likely without BOS, weakly
  related to the routing change (AUC 0.585); norm ratio of the final position predicts it (r = 0.59).
- Engine changes verified: verify_olmoe.json identical to verify_olmoe_before_ext3.json on every metric (gate output in
  logs/ext3_chain.log). Files owned: moetrace/engine.py, data.py, protocol.py, moetrace/ext3_variants.py,
  scripts/ext3_{run_variants,corpus_routing,analyze,verify_diag,gate,chain,chain2}.{py,sh}. Not committed (coordinator).

## 2026-09-14 05:15 — coordinator: wave 1 complete (Directions 1 and 3)
- ext1-joint-search, ext3-bos-mechanism, ext3-literature all delivered; sections in results/sections/, assembled into
  results/EXTENSIONS_REPORT.md by scripts/build_extensions_report.py. Key findings recorded in CLAUDE.md section 2b.
- ext3-bos-mechanism was killed once by the account usage limit (01:2x UTC, reset 05:00) after all its GPU passes had
  finished; resumed at 05:02 from disk, no GPU work repeated. Engine diagnostics verified (verify_olmoe identical).
- Wave-1 GPU total: ext1 ~14 min, ext3 ~16 min.
- Next: wave 2 (ext2-model-zoo, ext2-attn-patch, ext4-codefact-data) with two brief changes from wave 1: model-zoo
  runs the all-layer expert pass (joint search) as standard, and every run reports the fraction of prompts whose
  final token carries the sink state (final-position norm ratio / attention-on-self) as a protocol diagnostic.

## 2026-09-14 05:26 UTC — ext2-model-zoo
- Setup: registry entries for `olmoe_instruct`, `qwen3_instruct`, `qwen3_coder`, `mixtral_instruct` in moetrace/models.py (+ family/base/instruct
  fields on all models); `moetrace/ext2_zoo.py` (protocols default/nobos/chat, chat-prefix rendering, run_meta, sink diagnostic, pattern label);
  scripts `ext2_zoo_usage.py` (data/model_usage/<key>.json from tokenizer_config/generation_config/config/chat template/model card + empirical
  tokenizer probe), `ext2_zoo_filter.py` (run_filter with --protocol/--out, prefix_ids, base model's paper set), `ext2_zoo_sweep.py` /
  `ext2_zoo_expert.py` (wrappers around run_sweep/run_expert: prefix_ids bound into cases_by_id, DiagSpec(attn_final, resid_norms) ->
  sink_diag.json, automatic layer chunking at <= 90k rows), `ext2_zoo_chain.sh` (filter -> sweep -> all-layer expert per protocol via gpu_queue),
  `ext2_zoo_download.sh` (sequential downloads with a 15 GB floor).
- Downloads (NVMe, HF cache): OLMoE-Instruct 13.8 GB (34 s), Qwen3-Instruct-2507 61 GB (127 s), Qwen3-Coder 61 GB (132 s) done; Mixtral-Instruct
  93 GB in progress. Model cards (README.md) fetched for all 7 repos. Free space after all four: ~42 GB (the 65 GB `/opt/dlami/nvme/offload`
  folder from hf_reference_check and 11 GB of `.incomplete` blobs in the OLMoE base cache are not mine and were left alone).
- Usage specs: OLMoE base/Instruct and Qwen3 family add no special tokens (`default` == `nobos`, run once). OLMoE-Instruct quirk: its tokenizer
  names id 50279 `|||IP_ADDRESS|||` (bos = eos) while the model card writes `<|endoftext|>`; the rendered template starts with id 50279 either
  way. Qwen3-Instruct-2507 / Coder: non-thinking templates, prefix `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n` (19 tokens).
- OLMoE-1B-7B-0125 (base), `results/olmoe_default`: filter 1 pass (1249 records scanned, 1024 tokenizable, strict pass rate 0.74), sweep
  (512 cases, L*=13 strict / L*=12 relaxed, val +1.42 / +1.29), all-layer expert pass (16 layers, 114,660 rows, 2 chunks); sink diagnostic:
  position 0 is the max-norm position in 100% of prompts from layer 2, the final position never (0/512). GPU total ~1.5 min.
- Chains for qwen3_instruct, qwen3_coder (default + chat) and olmoe_instruct launched behind the GPU queue.

## 2026-09-14 05:30 UTC — ext2-attn-patch: engine extension verified, sweeps queued
- Engine (`moetrace/engine.py`, backward compatible): new SpawnSpec kinds `attn_layer` (spawn BEFORE the MoE of layer l as
  h_pre_noised + Attn_l^clean at the final position; that layer's MoE then recomputes on the patched residual), `block`
  ((h_pre_noised + Attn^clean) + MoE^clean, both sublayer outputs patched together), `resid` (clean residual after layer l,
  classic hidden-state restoration = block + upstream difference) and `block_diff` (numerics check: both sublayer
  differences added to the noised residual). `DiagSpec.attn_out_final` records the final-position attention-sublayer
  output per layer (bf16 [L, B, H]). `PassResult.sp_vnorm` carries |dAttn|, |dAttn + dMoE|, |dResid| for the new kinds.
- Identity gate: `results/verify_olmoe.json` after the change is bit-identical to `results/verify_olmoe_before_ext2.json`
  on all 23 non-timing metrics (only the cold-page-cache load-wait differs).
- New-kinds verification vs transformers hooks on OLMoE (20 cases x 16 layers, `scripts/ext2_attn_verify.py`,
  `results/verify_ext2_attn_olmoe.json`): mean |dDelta| vs HF 0.187 / 0.180 / 0.131 (attn_layer / block / resid) against
  0.150 for the already-verified `layer` kind on the same rows (max 1.61 / 1.19 / 0.95 vs 1.12); rescue correlation with
  HF 0.990 / 0.994 / 0.998 (layer 0.983); 20-case mean curves within 0.081 / 0.072 / 0.069 (layer 0.099). Invariants:
  identity on the clean run max 0.094 (mean 0.015); block vs block_diff mean |d| 0.042, 90% within 0.1, max 0.56
  (bf16 rounding of the residual; signed mean on the OLMoE smoke sweep ~0); vnorms match HF norms within 0.3% (means).
- OLMoE smoke sweep `results/olmoe_attnsweep` (strict set 16/16, 5 kinds, 8.5 s): attention output rescue +2.9 at L12
  vs MoE +1.4 at L13, block +4.0 at L12, block vs attn+moe gap -0.21 (r 0.97). Analysis code `moetrace/ext2_attn.py`,
  `scripts/ext2_attn_analyze.py` tested on it (figures/tables/section generated).
- GPU chain `scripts/ext2_attn_chain.sh` (gate -> Qwen3 tokenizer defaults -> Mixtral BOS -> Mixtral no-BOS, paper set,
  4 kinds x every layer, one pass each) launched through gpu_queue.sh; waits behind the model-zoo agent's jobs.

## 2026-09-14 05:36 UTC — ext4-codefact: Phase A (dataset) done
- Sources: HumanEval (164, MIT) + MBPP full (974, CC-BY-4.0) + CodeSearchNet Python test split (seed-0 sample of 6,000 functions <= 1,500 chars,
  ASCII; +16,000 validation-split functions used for R3 only). The Stack is gated on the Hub (no token here) -> CodeSearchNet fallback as
  documented; per-function repo + URL recorded (data/codefact/csn_sample_repos.csv). Docstrings removed, CRLF normalised, units must parse.
- Builder scripts/ext4_build_codefact.py (ast/tokenize extractors for S1 closer, S2 block keyword, S3 for-in / if-colon / from-import,
  R1 variable recall (name bound earlier, <= 2 prior occurrences, foil = most recently bound other name), R2 attribute of a literal-typed local
  or imported module (foil = same-type attribute), R3 str / single-digit literal reuse). Case construction moetrace/ext4_data.py: true and foil
  must be single-token continuations of the prefix; boundary back-off <= 4 punctuation/whitespace chars when the tokenizer merges (Qwen
  ` else`, `.append`); copy exclusion (true token in last 3 prefix tokens); prefix <= 160 tokens. CodeCase subclasses data.Case (category,
  source, item_id) so engine/noise/analysis code is reused unchanged.
- data/codefact/items.jsonl: 6,795 items; Qwen3-valid per category S1 964, S2 1200, S3 1195, R1 1132, R2 794, R3 1163; Mixtral-valid
  S1 1127, S2 1070, S3 1124, R1 955, R2 671, R3 824 (build_stats.md has raw -> capped -> written yields and reject reasons; samples.md 20
  random items per category). Qwen3-Coder tokenizer identical to Qwen3-Base on the items (2,000/2,000 identical ids); Coder snapshot complete.
- GPU scripts written (not yet run): scripts/ext4_scan.py (clean + noised + every-layer block patch + routing + resid-norm sink diagnostic per
  chunk of <= 1,024 items = filter and sweep in one job), ext4_select.py (case sets 256 -> 128/128 per category + mixed `all`, calibration
  tables/figure, sweep_* files for analysis.load_model), ext4_run_expert.py (all-layer expert pass, --no-pairs, layer-chunked; reuses
  run_expert.build_spawns/rows_from_result/merge_rows), ext4_analyze.py (per-category two-stage + joint search via ext1_analysis, Jaccard
  overlaps, factual-expert check, figures, section). Smoke test queued as ext4-smoke behind the ext2 chains.

## 2026-09-14 05:52 UTC — ext2-model-zoo: raw-protocol runs of the Qwen3 family and OLMoE-Instruct done
- `results/qwen3_instruct_default` (Qwen3-30B-A3B-Instruct-2507, tokenizer defaults = no special tokens): filter 1 pass (strict pass rate 0.82;
  234/256 of the base's paper IDs pass strict, exactly as for the base), sweep L*=44 on paper/strict/relaxed (paper val +1.065 vs base +0.941),
  all-layer expert pass (351,304 rows, 4 chunks, 18.5 GB peak). Two-stage and joint search both select **L44E069** (active 110/128 disc, 115/128 val;
  rescue +0.549 [+0.422, +0.690], Spec +0.464 [+0.333, +0.609]); L42E115 remains the second locus (124/123 active, +0.520 / Spec +0.490). Pattern A.
- `results/qwen3_coder_default` (Qwen3-Coder-30B-A3B-Instruct, raw): 218/256 paper IDs pass strict; L*=44 (paper val +0.962); **L44E069** selected
  (111/110 active, rescue +0.615 [+0.479, +0.763], Spec +0.551 [+0.413, +0.699]); L42E115 118/113 active (+0.514 / +0.490). Pattern A. Expert pass
  369,040 rows in 5 chunks (row cap lowered to 80k after the 18.5 GB reading).
- Final-position top-8 routing agreement with the base at L44 (paper prompts): Jaccard 0.80 (Instruct), 0.71 (Coder); identical sets in 27% / 13%.
- `results/olmoe_instruct_default`: filter (strict pass rate 0.72), sweep L*=13 (strict val +1.18), all-layer expert pass done. `results/olmoe_default_attnsweep`
  (kinds attn_layer, layer, block; strict set): L13 attention-output rescue +2.93, MoE-output +1.42, whole-layer +3.87 (val).
- Sink diagnostic: final position is never the max-norm position in any Qwen3/OLMoE run so far (0/512-1024 prompts); position 0 is the sink in 100%.
- Chat-protocol scans running (Qwen3-Instruct chat: T=37, strict pass rate 0.84, mean Delta_clean +7.6 vs +6.1 raw, 236/256 paper IDs pass strict).
  Mixtral-Instruct BOS filter done (236/256 paper IDs pass strict). Analysis driver `scripts/ext2_zoo_analyze.py` written; incremental tables in
  results/tables/ext2_zoo_*.md, section draft results/sections/ext2_model_zoo.md.

## 2026-09-14 05:55 UTC — ext2-attn-patch: sweeps done, analysis and section written
- GPU (gpu_queue.sh, chain scripts/ext2_attn_chain.sh after the gate passed): `results/qwen3_bos_attnsweep` (paper set, 256 cases,
  4 kinds x 48 layers = 49,152 rows, 61 s), `results/mixtral_bos_attnsweep` (32,768 rows, 98 s), `results/mixtral_nobos_attnsweep`
  (`--no-special-tokens`, 32,768 rows, 98 s); ~4.5 min GPU plus ~5 min of OLMoE verification/smoke runs. run_meta.json in each.
- Analysis `scripts/ext2_attn_analyze.py` -> results/tables/ext2_attn_{peaks,share,additivity,layer_curves}_<run>.*,
  ext2_attn_{summary,shares,protocol_mixtral}.*, results/figures/ext2_attn_curves_{qwen3_bos,mixtral_bos,mixtral_nobos,olmoe,
  mixtral_bos_vs_nobos}.{png,pdf}, results/ext2_attn_summary.json, results/sections/ext2_attn_patch.md (+ ext2_attn_interpretation.md).
- Qwen3 (validation, paper set): attention-output rescue peaks L40 +1.594 [+1.410, +1.791] (96% of cases positive) and L43 +1.10;
  MoE-output L44 +0.925 [+0.774, +1.096] (paper's layer), L42 +0.62; block L40 +1.946 [+1.734, +2.169]. Attention share at L44 = 2%
  [-2%, 6%] (pure MoE layer), overall (AUC+) 51% [48%, 55%]. Additivity: block = attn + moe to bf16 noise (per-case r 0.96-0.99),
  slight sub-additivity only at L40 (-0.08 [-0.12, -0.03]) and L43 (-0.10). Hidden-state restoration: half of the drop present by
  L33, largest increments +1.48 at L40, +0.36 at L43.
- Mixtral BOS: attention L18 +0.988 [+0.820, +1.164], L19 +0.92, L24 +0.84, L15 +0.44; MoE L19 +0.561 [+0.451, +0.683], L20/21
  +0.49/+0.48; block L19 +1.374 [+1.180, +1.577]. Attention share at L19 = 62% [58%, 66%]; overall 56%. Gap at L19 -0.11 [-0.18, -0.05],
  r 0.97. No BOS: same curves (layer correlation 0.96-0.98), block argmax L19 +1.18, attention argmax L24 +0.93 (L18 +0.80 within CI),
  MoE argmax L21 +0.53 (L19 +0.46 within CI); attention share at L19 64%, overall 60% [54%, 65%]. BOS run stronger at the L18
  attention step by +0.19 [+0.02, +0.36] (paired).
- Reading: information arrives at the final position in a few attention steps (Qwen3 L40/L43, Mixtral L15/L18/L19/L24) and is
  transformed by the MoE of the same and following layers; the paper's MoE-only patch sees the transformation channel only
  (right object for Qwen3 L44, minority share of the layer effect at Mixtral L19; misses the largest single-sublayer locus,
  Qwen3 L40 attention). Suggested follow-up: per-head attn_layer patch at those layers.
- Deviations: added `resid` (clean residual after layer l, the coordinator's "= h_clean_after_layer_l" reading) as a 4th kind next to
  `block` (both sublayer outputs of layer l, the reading consistent with the additivity invariant), and `block_diff` as a permanent
  numerics-check kind; gate threshold for block vs block_diff max |d| set to 0.7 (same as the HF maxdiff floors) after the first
  gate run failed at 0.557 (mean |d| 0.042, signed mean +0.002: bf16 rounding, no bias). Not committed (coordinator).

## 2026-09-14 05:58 UTC — ext4-codefact: GPU incident and fix
- ext4-scan-codefact_qwen3_raw (chunk 1024 items, sweep rows for 48 layers) OOMed at chunk 4/7 (T=71) in engine.attn_wavefront: the broadcast
  matmul expands the gathered K over the head-repeat factor, so the operand is [wf_chunk, n_heads, D, T] = 4.5 GiB at wf_chunk 8192, T 71
  (fine for CounterFact's T ~ 20). The Mixtral scan that started next would have failed the same way and was stopped (my own job, 1 chunk lost).
- Fix without touching engine.py: pass the engine's existing `wf_chunk` argument from my scripts (wf_chunk = 160,000 // T, i.e. 1,000 rows at
  T = 160), bound item chunks by items x T <= 80,000 (so 1,024 items at T <= 78, ~500 at T = 160) and set PYTORCH_CUDA_ALLOC_CONF=expandable_segments.
  Same in ext4_run_expert.py. Both chains re-queued at 05:55 UTC (ext4-scan-codefact_qwen3_raw, ext4-scan-codefact_mixtral_nobos). If a chunk still
  fails, fallback = the coordinator's plan (prefill-only calibration scan; sweep only the <= 256 filtered items per category with chunk <= 256).
- Smoke test (48 items): scan 61 s / 3.6 GB, expert pass 2 x ~55 s / 3.9 GB, ext4_select + ext4_run_expert + ext4_analyze verified end to end.

## 2026-09-14 10:15 UTC — ext4-codefact: resumed after the usage-limit reset; scans + selection done, expert passes re-planned
- Scans (filter + every-layer block patch in one job): codefact_qwen3_raw 6,448 items in 8 length-sorted chunks (466 s GPU, peak 13.3 GB);
  codefact_mixtral_nobos 4,671 items (<= 800 per category, --no-special-tokens) in 7 chunks (635 s, peak 16.3 GB). Selection (ext4_select.py):
  Qwen3 all six categories reach 256 (pass counts S1 871/964, S2 399/1200, S3 430/1195, R1 896/1132, R2 451/794, R3 690/1163), union 1,536;
  Mixtral S3 partial (241 pass -> 120/121), the rest 256 (S1 690/800, S2 316, R1 379, R2 321, R3 318), union 1,521. Mixed `all` set = 256
  stratified (43/43/43/43/42/42). Calibration tables results/tables/ext4_calibration_*.md, figure results/figures/ext4_calibration.png.
- Calibration finding (Qwen3): S1 passes 90 % (median Δ_clean +13.6, drop +4.4: noising the opener DOES move the closer), S2 33 % and S3 36 %
  (median drop +0.25 / +0.12: block keywords and `in`/`:` are redundantly determined), R1 79 %, R2 57 %, R3 59 %. Relative rule (25 %): 62/15/20/50/24/29 %.
  Top-1 = true: S1 18 % exact but 87 % "starts with true" (the model prefers merged tokens like `):`), S3 38 % / 96 %, R1 89 %, R2 90 %.
  No prompt has its final token as the max-norm (sink) position at L5 in either model (0.0 %).
- Layer sweeps: on code the LAST MoE block dominates the curve in both models (Qwen3 L47 selected for S1/S2/S3/R2/R3/all, R1 -> L43; Mixtral
  L31 for all but S2 -> L17), whereas CounterFact's last layer rescues nothing (-0.13 / -0.08). Interior maxima sit in a shared band: Qwen3
  L41-43 (S1 +1.26 at L42, R1 +0.39 at L43), Mixtral L17-22 (the ext1 E001 band). Analysis extended with an "interior" selection (layers <= L-5).
- Expert passes OOMed at 06:31 (prefill rmsnorm on 3,072 rows x T=160, not the wavefront). Rewritten ext4_run_expert.py: cases sorted by length
  and grouped so that 2 x cases x T <= 160k (Qwen3) / 110k (Mixtral) row-tokens, layers grouped so that wavefront rows <= 45k / 24k, engine
  wf_chunk = 160k // T, resumable per-pass part files. Plans: Qwen3 2 case chunks x 23 passes (925k spawn rows), Mixtral 3 x 13 passes (256k).
  Chain scripts/ext4_chain2.sh (detached) runs: Qwen3 expert -> Mixtral expert -> Coder raw scan/select/expert -> Coder chat scan/select/expert.

## 2026-09-14 10:40 UTC — ext2-model-zoo: all runs done, section written (agent resumed 10:03 after the usage-limit reset; no GPU work redone)
- GPU: 10 run configurations x (filter 1 pass, sweep 1 pass, all-layer expert pass 2-5 chunks) + 5 attention/MoE/block sweeps = 46 ext2zoo jobs,
  all rc=0 by 06:57 UTC (queue log), about 55 GPU-minutes; every run dir carries run_meta.json (rendered chat prefix, protocol, chunking, row
  counts) and sink_diag.json; raw diagnostics on /opt/dlami/nvme/moe_ext2/<run>/sweep_diag.npz.
- Runs: olmoe_default; olmoe_instruct_{default,chat}; qwen3_instruct_{default,chat}; qwen3_coder_{default,chat}; mixtral_instruct_{default,nobos,chat};
  attention sweeps {olmoe_default,olmoe_instruct_chat,qwen3_instruct_chat,qwen3_coder_chat,mixtral_instruct_chat}_attnsweep (kinds attn_layer,
  layer, block on the intended case set) plus the ext2-attn-patch agent's qwen3_bos/mixtral_bos/mixtral_nobos sweeps used for the base rows.
- Analysis (`scripts/ext2_zoo_analyze.py`, cached per run in results/<run>/zoo_summary.json): two-stage selection, evaluate_expert, coalitions,
  all-active rank, Appendix-D grid, joint search + per-layer best-expert curves (ext1 functions), base experts as fixed hypotheses, routing
  agreement with the base runs, sink fractions (+ sink position/token), drop-normalised rescue shares, attention/MoE/block peaks and additivity.
  Outputs: results/tables/ext2_zoo_{summary,usage,sink,reference_experts,base_vs_instruct,routing_agreement,attn}.{md,csv}, ext2_zoo_run_<run>.*,
  ext2_zoo_layer_curve_<run>_<set>.csv; figures ext2_zoo_{curves,expert_curves,attn_curves}.{png,pdf}; results/ext2_zoo_summary.json;
  results/sections/ext2_model_zoo.md (assembled into results/EXTENSIONS_REPORT.md).
- Headline: every model is pattern A under its intended protocol (OLMoE L13E056 Spec +0.87; OLMoE-Instruct chat L12E040 / L13E056; Qwen3-Instruct
  chat L44E069 +0.72 / Spec +0.62; Coder chat L44E069 +0.66 / +0.59; Mixtral-Instruct chat L31E002 +1.19 / +0.71 with the L19-L21 band still
  present). Pattern B only for Mixtral base/Instruct without BOS (E006 91/83 active in both, Spec -0.16 / -0.22, joint L18E001, final-token sink
  in 24-25% of prompts); pattern C never. Post-training keeps L44E069 and L42E115 in Qwen3-Instruct and Coder (rescue/Spec equal or higher than
  the base) although the L44 top-8 set matches the base in only 27% / 13% of prompts; Mixtral-Instruct with BOS = base (L19E002, 86% identical
  L19 routing). Chat wrapping raises margins, drops and absolute rescues but not the drop-normalised share (Qwen3 15-17%) and does not move the
  Qwen3/OLMoE loci; for Mixtral-Instruct it moves the argmax to the final layer L31. Attention-output patches peak earlier and higher than
  MoE-output patches in every model; block = attn + MoE within 0.01-0.11.

## 2026-09-14 16:05 UTC — ext4-codefact: Phases B and C complete, section written
- GPU (all via scripts/gpu_queue.sh, 14 jobs, 134 min total = 128 min of successful work + 6 min of failed attempts): scans 4 x 7-10 min
  (qwen3_raw 466 s, mixtral_nobos 635 s, qwen3_coder_raw 473 s, qwen3_coder_chat 521 s), memory-bounded all-layer expert passes
  (qwen3_raw 23 passes / 1,416 s, mixtral_nobos 13 / 1,057 s, coder_raw 23 / 1,377 s, coder_chat 25 / 1,492 s; peak 13.4-13.5 GB), smoke 221 s.
  OOM fix (no engine change): the 06:31 failures were the prefill rmsnorm on 3,072 rows x T=160; ext4_run_expert.py now sorts cases by length
  and groups them so that 2 x cases x T <= 160k row-tokens (Qwen3) / 110k (Mixtral), groups layers so that wavefront rows <= 45k / 24k, passes
  the engine's wf_chunk = 160k // T, writes resumable per-pass part files (results/<run>/expert_parts/) and concatenates them into
  expert_rows.parquet. The earlier 05:53 scan OOM (attn_wavefront at wf_chunk 8192, T 71) was fixed the same way (wf_chunk from T, item
  chunks bounded by items x T <= 80k). Coder tokenizer identical to Base on the items; chat protocol = user turn "Complete the following
  Python code." + open assistant turn + ```python fence (17 tokens), analogous to ext2's convention.
- Analysis (scripts/ext4_analyze.py, moetrace.analysis + ext1_analysis APIs; per-run pickle cache): per category two-stage selection at the
  paper's L*, the same restricted to interior layers (<= L-5), joint search over all recurrent pairs, coalitions, rank among active experts,
  factual-expert check, Jaccard overlaps (recurrent sets, top-10 pairs, interior variants), Coder-vs-Base on shared items. 172 tables
  results/tables/ext4_*, figures ext4_calibration*.png, ext4_curves_{qwen3,mixtral,coder_raw,coder_chat}.png, ext4_overlap_*.png,
  results/ext4_summary.json, section results/sections/ext4_codefact.md (+ ext4_codefact_narrative.md, embedded).
- Findings: (1) paper filter pass rates (Qwen3) S1 90 %, S2 33 %, S3 36 %, R1 79 %, R2 57 %, R3 59 % (Mixtral 86/40/30/47/48/40): block
  keywords and `in`/`:` are redundantly determined (median drop +0.25/+0.12), closing brackets are read from the opener like a fact from its
  subject (drop +4.4). (2) On code the LAST MoE block is a read-out: L47/L31 selected for nearly every category (CounterFact: -0.13/-0.08 there);
  interior peaks in a shared band L41-43 (Qwen3) / L17-22 (Mixtral); final-layer experts follow the final token's class (identifier vs
  indentation vs quote), so the mixed set has no recurrent expert at L47/L31 in any run. (3) S1 localises like a fact in both models
  (Qwen3 L47E025 rescue +1.15, Spec +0.97; Mixtral L31E000 +1.66 / +1.44, active 128/128; Qwen3 interior L42E048 +0.92 / +0.87); R1 in Qwen3 is
  the CounterFact-like case (L43E126 +0.33 / +0.32, 83 % of the block, rank-1 in 87/118); S2 Qwen3 interior L41E041 +0.55 / +0.55, Mixtral
  L17E003 +0.36 / +0.32; S3, R2, R3 weak (Spec <= 0.26) except Mixtral R2 L31E005 (Spec +0.50 on 70/128 active); Mixtral R1 -> L31E006 with
  Spec -0.24 (E006 negatively specific again, coalition +0.30). (4) Top-10 joint pairs almost disjoint across categories (mean Jaccard 0.05 /
  0.04); recurrent-set overlap 0.08-0.47 through always-on experts that rescue nothing; S1 is as close to R1/R2 as to S3 -> the S/R split is
  not the axis, single-token vs distributed determination is. (5) L44E069 / L42E115 clean-active in <= 4 / <= 17 of 128 and rescue nothing on
  every code category; L18E001 inactive; L19E002 / L19E006 recurrent only on Mixtral S2 (E002 +0.32, E006 Spec -0.27). (6) Coder-Instruct:
  same items pass (r(Δ_clean) 0.83-0.92), same experts for S1 (L47E025 in all three runs), R1 (L43E126) and R2/R3 (chat), S2's joint winner
  L41E041 in all runs; Coder adds a strong S3 expert L47E014 (+0.77/+0.99, Spec +0.70/+0.78); chat template raises block rescue, not experts.
- Storage note: results/codefact_* are 19-83 MB each, dominated by scan_routing.parquet (34 MB per Qwen3 run: routing of ALL 6,448 scanned
  items at every layer); it is only an intermediate for ext4_select.py (sweep_routing.parquet, 8 MB, is the subset the expert pass and the
  analysis use) and expert_rows.parquet (16-17 MB). scan_routing can be dropped from the commit; scan_cases/scan_rows (2.7 + 1.4 MB) hold
  every calibration statistic. expert_parts/ duplicates expert_rows.parquet (resume files) and can be deleted.

## 2026-09-14 16:20 — coordinator: wave 2 complete (Directions 2, 2b, 4); all four extension directions delivered
- ext2-attn-patch, ext2-model-zoo, ext4-codefact all delivered sections; assembled into results/EXTENSIONS_REPORT.md.
  CLAUDE.md section 2b summarises every direction and the open method questions.
- Usage-limit incidents: three wave-2 agents killed at ~06:30 (reset 10:00) and ext4 again at ~11:5x (reset 15:00);
  all GPU chains ran to completion detached; agents resumed from disk without repeating GPU work.
- Storage: results/codefact_*/scan_routing.parquet (34 MB each) and expert_parts/ are gitignored as regenerable
  intermediates; raw diagnostics live on the ephemeral NVMe (/opt/dlami/nvme/moe_ext2, moe_ext3).
- GPU minutes: wave 1 ≈ 30, wave 2 ≈ 10 (attn) + 55 (zoo) + 134 (codefact) → extensions total ≈ 3.8 h.

## 2026-09-21 — coordinator: Phase 2 wave 1 launched (F1, F2, F5 via ext5-engine + ext5-analysis; F4 via ext5-subject)
- User decisions: F4 before F3; F4 = subject-last-token column only; F5 metrics alongside Δ. Plan: RESEARCH_PLAN.md
  "Phase 2 execution plan". Engine ownership: ext5-engine only; ext5-subject implements suffix rows in a separate module.
- Pre-launch state: GPU idle, no queue waiters, git clean at 2a27fbc+, NVMe 49 GB free (new runs are small).

## 2026-09-21 01:55 UTC — ext5-subject: verification of the suffix-row executor done (F4, last-subject-token patching)
- New executor `moetrace/ext5_subject.py` (`SubjectEngine.run_subject`; engine.py untouched, helpers reused): suffix wavefront rows
  spawned at (layer l, position p) carry positions p..T-1, attend to the parent noised run's K/V for < p and their own for >= p;
  kinds zero/layer/expert/coalition_*/attn_layer/block/resid at p. Scripts `scripts/ext5_subject_{verify,gate,sweep,select,expert,analyze}.py`,
  chain `scripts/ext5_subject_chain.sh`.
- OLMoE verification (20 cases x 16 layers, `results/verify_ext5_subject_olmoe.json`, 93 s): vs transformers hooks replacing the
  self_attn / MoE / decoder-layer output at p: mean |dDelta| 0.139 / 0.150 / 0.168 (max 0.62 / 0.80 / 1.13) for attn_layer / layer /
  resid = ext2's final-token floor (0.19 / 0.15 / 0.13); 20-case mean-curve max dev 0.078 / 0.106 / 0.143; rescue corr 0.92 / 0.95 / 1.00
  (attention rescue at p is small in OLMoE, HF std 0.54, so its correlation is floor-limited). Null (zero vector at p = noised run) max
  0.49 mean 0.047; identity (clean donor on clean run) max 0.11. Consistency: the same prefill batch through run_subject at p = T-1 and
  through Engine.run is BIT-IDENTICAL (960/960 rows, prefill, vnorm); vs the stored olmoe_attnsweep rows (different batch) mean |dDelta|
  0.13-0.17, rescue corr 0.98-1.00, mean-curve max dev <= 0.094. Patched-vector norms vs HF within 2-10 %.
- Noise reference on these 20 cases: whole-span drop 7.12, last-subject-token-only 4.25, rest-of-span 5.68.
- Gate rule for the per-case correlation made noise-aware (corr >= min(0.95, r_exp - 0.03), r_exp = 1 - s_diff^2 / 2 s_HF^2); chain launched
  detached (re-runs verify with the extra field, gate, then 3 sweeps + 3 expert passes through gpu_queue.sh).

## 2026-09-21 01:55 UTC — ext5-analysis: F1.1 rankings and F1.2 population-level minimal sets done (zero GPU); F1.3 / F5 code ready, waiting for data
- Code (new files only): moetrace/ext5_rank.py (full ranking of every (layer, expert) pair with vectorised seed-0 bootstrap CIs identical to
  stats.summarize, all-case Spec matrix via protocol.active_controls, Kendall tau, additive greedy + per-case coverage greedy, cross-layer
  sum/max curves, F1.3 per-case minimal sets / interaction matrix / non-additivity decomposition), moetrace/ext5_metrics.py (F5: metric
  columns, rescue swap so analysis.py / ext1_analysis.py run unchanged under Δp, Δlog p, rank, KL, per-case ratio; funnel alternative),
  scripts/ext5_rank_analyze.py (+ ext5_rank_text.py), scripts/ext5_rank_subsets.py, scripts/ext5_metrics_analyze.py (+ ext5_metrics_text.py).
  Outputs: results/tables/ext5_rank_* (92 files), results/figures/ext5_rank_minimal_{qwen3_bos,mixtral_bos,mixtral_nobos}.png,
  results/ext5_rank_summary.json, results/sections/ext5_f1_rankings.md (F1.3 part pending), results/sections/ext5_f5_metrics.md (method + pending).
- Documented defaults: block = MoE-block patch (kind layer, same pass); orderings on discovery, evaluation on validation; block share defined
  only where the block CI excludes zero; recurrence 64/128. Observation: under additivity the greedy objective is linear in S, so greedy
  forward selection = descending all-case discovery rescue and the curve = its cumulative sum; a non-linear per-case coverage greedy was added.
- F1.1 headline: rankings agree wherever the effect is clear. Same 2-3 pairs lead under all-case rescue, active-only rescue, Spec and the
  discovery statistic in all three runs (tau rescue vs active-only 0.94-0.97; rescue vs Spec 0.53/0.35/0.43 among pairs with rescue CI > 0,
  0.64-0.73 within L*; over ALL recurrent pairs rescue vs Spec 0.38 Qwen3, 0.01-0.03 Mixtral = noise of near-zero pairs). Systematic
  disagreements: (a) junior partners (rescue > 0, Spec < 0: Qwen3 L43E046/E104; Mixtral L19E006, L20E005, L21E000, L20E000, L18E006),
  (b) Spec without rescue in layers whose block hurts (Qwen3 L47E032/E034, Mixtral L29-L31), (c) share/percentile reward weak layers.
  L44E069 rank 1/1/1/7/11/1, L42E115 2/2/2/2/1/2 (rescue, active-only, Spec, share, percentile, disc); Mixtral no-BOS L19E006 4/4/28/6/29/4.
- F1.2 headline (|S| for 50/80/90 % of the validation block rescue, discovery order): Qwen3 L44 1/6/9 (E069 alone 53 %), L42 1/2/6 (E115
  72 %), L43 3/7/8, L40 2/6/10; Mixtral BOS L19 1/3/4 (E002 63 %), L18 1/2/2 (E001 77 %), L21 1/3/5; no-BOS L19 1/4/5 (E002 51 %, fails
  recurrence), L18 1/3/3, L21 1/3/6. Additive end point vs exact coalition: equal on average at every layer (Qwen3 L44 sum +0.935 /
  coalition +0.916 / block +0.941, r 0.93, mean |diff| 0.36, 50 % of cases within 0.25; Mixtral 92-99 % within 0.25, r 0.90-0.98).
  Coverage (case reaches 80 % of own block): max 60-72 % Qwen3, 62-86 % Mixtral even with all active experts. Cross-layer: E069+E115 =
  80 % (per-case max) to 101 % (sum) of the L44 block; the sum over layers is an over-count (3.4x block at 59 pairs) -> F1.4.
- F1.3 driver tested on a synthetic subset_rows fixture (schema case_id, layer, experts, n_experts, rescue) for Qwen3 L44 (255 subsets x
  528 cases) and Mixtral L19; F5 driver tested on synthetic metric columns fabricated onto results/qwen3 and results/mixtral_nobos
  (identity Δ = logp_true - logp_foil exact by construction). Both write to a scratch dir in test mode. Waiting for results/*_subsets and
  results/*_metrics from ext5-engine.

## 2026-09-21 02:02 UTC — ext5-subject: Qwen3 subject-site sweep + expert pass done (Mixtral no-BOS/BOS queued)
- Gate passed 01:54 (noise-aware correlation rule). `results/qwen3_bos_subject`: 2 chunked passes (61 s + 49 s; 18,432 suffix rows /
  76k suffix tokens each, Smax 8, T 16), expert pass at L2,4,5 (+ fixed L42/L44) 76 s.
- Early site found: MoE-output patch at the last subject token peaks at **L4 +0.927 [0.647, 1.252]** (val; disc. argmax L4 +0.912), as large as
  the final-token L44 peak (+0.925); the curve is confined to L0-L9 (centre of mass 8.9 vs 38.6) and is ~0 at L42/L44. Attention output at p
  small (L1 +0.30); `resid` at p rises to +3.8 at L9-L11 (0.67 of the drop) then decays to 0 by L44 as the information leaves the token.
- No shared early-site expert: recurrent candidates exist (L4 E060 120/128, E046 96/128) but the best rescues +0.02-0.07 with Spec ~0; the clean
  top-8 coalition recovers the layer effect (+0.75 vs +0.88 at L4). Per case the best single expert gives ~90 % of the coalition, but it is a
  different expert per prompt (36-38 distinct winners / 128, most common in <= 19). L44E069 / L42E115 patched at p: rescue ~0.
- Noise on the last subject token alone causes 0.52 [0.46, 0.57] of the whole-span drop (5.95 -> 3.07); the rest of the span 0.87; strongly
  sub-additive. Clean/noised routing overlap at p only 0.33 (0.19-0.47) vs 0.65 at the final token.
- Analyzer `scripts/ext5_subject_analyze.py` produces tables ext5_subject_{peaks,experts,concentration,fixed}_<short>, noise_attribution,
  figure ext5_subject_curves_<short>.png, section results/sections/ext5_f4_subject.md (auto-filled).

## 2026-09-21 02:06 UTC — ext5-engine: engine extensions verified (F5 metrics, F2 attn_head, F1 coalition_set/multi); GPU chain launched
- Engine API (`moetrace/engine.py`, all backward compatible; `results/verify_olmoe.json` bit-identical to
  `results/verify_olmoe_before_ext5.json` on all 23 non-timing metrics, re-checked after the last edit):
  * `Engine.run(..., metrics=False, metrics_chunk=512)` -> `PassResult.metrics_prefill` / `.metrics_spawn` (dicts, keys
    `logp_true, logp_foil, p_true, p_foil` fp32, `rank_true` int32 (1 + #vocab logits strictly greater), `kl_to_clean` fp32 =
    KL(softmax(row) || softmax(clean prefill row of the same case)); arrays [B] and [S]). Clean reference of a prefill row:
    `PrefillSpec.clean_ref` (new, default -1 = inferred from spawns parent->clean, else itself -> KL = 0 exactly).
    Full log-softmax of the bf16 logits in fp32, row chunks; cost 0.03 s for 1.4k rows on OLMoE.
  * kind `attn_head` (`SpawnSpec.expert` = head index): v_h = W_o[:, h](H_h_clean - H_h_noised) in fp32, row starts before the
    MoE of layer l as h_pre_noised + bf16(Attn_noised + v_h); `DiagSpec.attn_heads_final=(layers)` records the pre-o_proj
    per-head outputs [B, nH, D] bf16; `DiagSpec.spawn_vectors=True` stores every spawn's fp32 vector (verification only).
  * kind `coalition_set` (`SpawnSpec.experts` = tuple): v = sum_{e in S} c_e_clean - c_e_noised (c_e = 0 if not routed).
  * kind `multi` (`SpawnSpec.steps` = ((layer, kind, experts), ...), increasing layers, kinds layer/expert/coalition_set/
    coalition_clean/zero): later steps replace the live row's OWN component by the clean one (v = clean - own).
  * `scripts/run_sweep.py` / `run_expert.py`: new flags `--metrics`, `--agent` (defaults unchanged; run_meta.json written when either is given).
- Verification `scripts/ext5_engine_verify.py` -> `results/verify_ext5_engine_olmoe.json` (OLMoE, 20 cases, 2 passes + HF):
  metrics: delta == logp_true - logp_foil to 9.5e-7 (prefill) / 1.5e-5 (spawn rows); KL(clean||clean) = 0 exactly, min KL 0;
  p_true + p_foil <= 1 on all 1400 rows; logp_true vs HF log-softmax max 0.33/0.54 (= the delta noise floor vs HF, 0.44/0.53);
  KL(noised||clean) 4.47 engine vs 4.49 HF; rank_true agrees with HF for 9/10 rows with HF rank <= 10 (max off by 2; tail ranks
  are bf16-sensitive). attn_head: sum_h v_h = W_o(H_clean - H_noised) to 6e-8 (fp32), = attn_layer vector to 0.2% rel. norm
  (bf16); vs HF hooks (o_proj input slice replaced) mean |dDelta| 0.147, 79% within 0.25, same floor as the whole-attention
  replace (0.147) and `layer` in verify_olmoe; identity on the clean run max 0.11. coalition_set/multi (on the 31/40 (case,
  layer) pairs whose in-pass routing equals pass 1's; the others are the known cross-pass bf16 routing flips): S = clean set ==
  coalition_clean EXACT (vector and delta), S = clean u noised == layer (vec 2e-7, delta exact), S = all == layer (exact delta),
  {e} == expert EXACT (248/248), single-step multi == single kind EXACT, multi (layer, coalition_set S=all) == multi (layer,
  layer) exact; multi (layer, layer) at 3 pairs + 1 triple vs HF double/triple replace hooks: mean |dDelta| 0.119, 91% within
  0.25, rescue r 0.99.
- Chain launched 02:05 UTC: `setsid nohup bash scripts/ext5_engine_chain.sh > logs/ext5_engine_chain.log 2>&1 &` (idempotent:
  steps with existing outputs are skipped). 12 gpu_queue jobs in order: ext5eng-sweep-qwen3_metrics, ext5eng-expert-qwen3_metrics,
  ext5eng-sweep-mixtral_nobos_metrics, ext5eng-expert-mixtral_nobos_metrics, ext5eng-sweep-mixtral_bos_metrics,
  ext5eng-expert-mixtral_bos_metrics, ext5eng-heads-qwen3 (L40,43,44), ext5eng-heads-mixtral_nobos (L15,18,19,24),
  ext5eng-heads-mixtral_bos (L15,18,19,24), ext5eng-subsets-qwen3-L44, ext5eng-subsets-qwen3-L42, ext5eng-subsets-mixtral_nobos
  (L18,19). ~16 min GPU; interleaves with ext5subj-* jobs.
- Output paths / schemas for ext5-analysis (all paper set, 128/128, Qwen3 defaults, Mixtral no-BOS and BOS):
  * F5 `results/{qwen3,mixtral_nobos,mixtral_bos}_metrics/`: `case_sets.json` (copied from base), `sweep_rows.parquet`
    (run_sweep schema + `logp_true, logp_foil, p_true, p_foil, rank_true, kl_to_clean` on clean/noised/layer rows; clean rows have
    kl_to_clean = 0), `sweep_routing.parquet`, `sweep_cases.parquet`, `sweep_summary.json`, `expert_rows.parquet` (layers 42,44 /
    18,19, `--no-pairs`: kinds layer, coalition_clean, coalition_union, expert, expert_noised_only; run_expert schema + the six
    metric columns of the patched row + `p_true_noised`, `logp_true_noised` of the same pass), `expert_prefill_L42_44.parquet` /
    `expert_prefill_L18_19.parquet` (case_id, delta_clean, delta_noised, `<metric>_clean`, `<metric>_noised` for all six),
    `run_meta.json` (keys `sweep`, `expert`).
  * F1.3 `results/{qwen3_subsets,mixtral_nobos_subsets}/subset_rows.parquet`: case_id, layer, kind (`coalition_set` | `layer` |
    `coalition_clean` | `block` reference rows of the SAME pass), experts (sorted comma-joined, '' for reference kinds), n_experts
    (0 for reference kinds), logit_true, logit_foil, delta, rescue, vnorm, delta_clean, delta_noised, n_clean_active, sigma_mult;
    `subset_prefill_L<l>.parquet`; inputs copied from the `_metrics` run (case_sets.json, sweep_cases, sweep_routing; the clean
    sets come from that routing, in-pass agreement logged in run_meta.json). Qwen3 L44 and L42 (255 subsets x 256 cases each),
    Mixtral no-BOS L18, L19 (3 subsets). Run names are in ext5-analysis' auto-detect list.
  * F2 `results/{qwen3,mixtral_nobos,mixtral_bos}_heads/head_rows.parquet`: case_id, layer, head (-1 for reference kinds), kind
    (`attn_head` | `attn_layer` | `layer` | `block`), logit_true, logit_foil, delta, rescue, vnorm, delta_clean, delta_noised,
    sigma_mult; `head_prefill.parquet`, `sweep_cases.parquet`, `sweep_routing.parquet`, `head_attn_final.npz` (attn [n_layers, 2n,
    nH, T] fp16, rows clean 0..n-1 then noised), `head_summary.json`, `run_meta.json`. Pilot `results/olmoe_heads` (strict+relaxed,
    L8,10,12,13) already written.

## 2026-09-21 02:13 UTC — ext5-engine: run_sweep.py meta crash fixed (pass outputs unaffected)
- `ext5eng-sweep-qwen3_metrics` (02:07-02:08) wrote all outputs (sweep_rows/routing/cases.parquet, sweep_summary.json; L*=44,
  val +0.952, 25,344 layer rows + 512 prefill rows with the six metric columns; clean-row KL = 0, Δ ≡ logp_true − logp_foil) and
  then crashed (rc=1) in `_write_meta`: the script's case-table code reuses the name `meta` for a DataFrame, which clobbered the
  new run-meta dict. Fix: dict renamed `run_meta` in run_sweep.py; `_write_meta` in run_sweep.py and run_expert.py now sanitises
  values to JSON-native types (`_json_safe`, numpy → python, other objects dropped), tolerates a corrupt existing run_meta.json
  (starts from {}) and dumps with `default=str`. `results/qwen3_metrics/run_meta.json` rebuilt on CPU from the summary/parquet.
  The chain skips the completed sweep (done-file present); the queued expert step picks up the fixed run_expert.py.

## 2026-09-21 02:25 UTC — ext5-subject: all runs done (chain "chain done" 02:15:07, six ext5subj-* jobs rc=0); section written
- Runs: `results/qwen3_bos_subject` (sweep 61+49 s, expert L2/4/5 + fixed 42/44, 76 s), `results/mixtral_nobos_subject` (sweep 97+93 s,
  expert L1/4/6 + fixed 18/19, 113 s), `results/mixtral_bos_subject` (sweep 2 passes, expert L3/4/6 + fixed 18/19). GPU total ≈ 15 min
  incl. two verification runs. All row-level Parquet + run_meta.json / expert_meta.json / expert_layers.json saved.
- Early site in all three runs (MoE-output patch at the last subject token, validation): Qwen3 L4 +0.927 [0.647, 1.252] (= final-token L44
  +0.925; both 0.16 of the drop); Mixtral no-BOS L6 +1.197 [0.940, 1.469] (val argmax L4 +1.349) vs final L21 +0.531 (0.24 vs 0.11 of the
  drop); Mixtral BOS L4 +2.312 [1.870, 2.779] vs final L19 +0.561 (0.47 vs 0.11). Bands disjoint (L0-L9 vs L40-L44 / L18-L24; curve
  correlation -0.16 to -0.28). Attention output at p only at L1 (+0.30 / +0.73 / +0.78). `resid` at p plateaus at 0.58-0.76 of the drop
  (L4-L11) then decays to 0 by the last layer.
- Noise attribution: last subject token alone = 0.52 / 0.47 / 0.51 of the whole-span drop; rest of span 0.87 / 0.94 / 0.93; sub-additive.
- No shared early-site expert: Qwen3 recurrent candidates at L2/4/5 rescue +0.02-0.07, Spec ~0 (L4 E046 -0.04); Mixtral has no expert above
  64/128 at L1/4/6 (max 38-60); per case the best single expert carries 88-99 % of the coalition but differs across prompts (Qwen3 36-38
  distinct winners /128; Mixtral all 8). Final-token experts at p: L44E069 -0.005 (active 70/128), L42E115 -0.005, L19E002 +0.01-0.02
  (Spec < 0), L19E006 / L18E001 active <= 6/128. Late layers at p: MoE patch -0.003 to +0.07.
- Mixtral BOS vs no BOS at p: curves r 0.94-0.96; MoE peak L4 under both, BOS larger (+0.96 [0.60, 1.35] paired at L4); attention identical.
- Outputs: tables `results/tables/ext5_subject_{peaks,experts,concentration,fixed}_{qwen3_bos,mixtral_nobos,mixtral_bos}`,
  `ext5_subject_noise_attribution`, `ext5_subject_protocol_mixtral`, `ext5_subject_comparison`; figures `results/figures/
  ext5_subject_curves_<short>.{png,pdf}`, `ext5_subject_mixtral_protocols`; `results/ext5_subject_summary.json`; section
  `results/sections/ext5_f4_subject.md` (auto-filled by `scripts/ext5_subject_analyze.py`, summary from `ext5_f4_subject_summary.md`,
  reading from `ext5_f4_subject_interpretation.md`). To append to EXTENSIONS_REPORT.md: add `ext5_f4_subject.md` to build_extensions_report.py.

## 2026-09-21 02:40 UTC — ext5-engine: F5 metrics runs, F2 head sweeps and F1.3 subset passes DONE (chain finished 02:33:23 UTC, 12/12 rc=0 after the meta fix)
- F5 `results/{qwen3,mixtral_nobos,mixtral_bos}_metrics/`: sweep_rows 12,800 / 8,704 / 8,704 rows (kinds clean, noised, layer; 16 columns incl.
  logp_true, logp_foil, p_true, p_foil, rank_true, kl_to_clean), expert_rows 6,883 / 2,848 / 2,732 rows (layers 42,44 / 18,19 / 18,19; kinds
  layer, coalition_clean, coalition_union, expert, expert_noised_only; 29 columns incl. the six metrics + p_true_noised, logp_true_noised),
  expert_prefill_L42_44 / L18_19.parquet (delta_clean, delta_noised, <metric>_clean, <metric>_noised), sweep_routing, sweep_cases,
  sweep_summary.json, run_meta.json (keys sweep, expert). Sanity on all three: clean-row KL = 0 exactly, p_true + p_foil <= 1 on every row,
  max |Δ − (logp_true − logp_foil)| = 0.125 (one bf16 ulp of a logit in [16, 32); Δ uses the bf16 pair dot product, logp the full-vocabulary
  GEMM). Selections unchanged: Qwen3 L44 E069 (114/128 active, all-case +0.483), L42 E115 (125/128, +0.477); Mixtral no-BOS L19 E006 (91/128,
  +0.074), L18 E001 (76/128, +0.162); Mixtral BOS L19 E002 (76/128, +0.378). Metrics cost 0.1 s per pass.
- F2 `results/{qwen3,mixtral_nobos,mixtral_bos}_heads/`: head_rows 26,880 / 35,840 / 35,840 rows (attn_head 32 heads x 3 or 4 layers x 256 cases +
  attn_layer, layer, block reference rows; layers 40,43,44 / 15,18,19,24), head_prefill, sweep_cases, sweep_routing, head_attn_final.npz,
  head_summary.json, run_meta.json. Pilot results/olmoe_heads (strict+relaxed, L8,10,12,13).
- F1.3 `results/qwen3_subsets/subset_rows.parquet` 132,096 rows (L44 and L42: 255 coalition_set subsets x 256 cases + layer, coalition_clean,
  block reference rows per case and layer, same pass) and `results/mixtral_nobos_subsets/subset_rows.parquet` 3,072 rows (L18, L19: 3 subsets);
  subset_prefill_L<l>.parquet; run_meta.json with per-pass routing agreement with the `_metrics` base routing (Qwen3 223/256 at L44, 228/256
  at L42; Mixtral 252/256) — for the non-matching cases the enumerated clean set is the base run's, so the in-pass clean set may differ by one
  expert (known cross-pass bf16 routing flips). Quick look (validation): Qwen3 L44 block +0.973, layer +0.950, coalition_clean +0.931, best
  single expert +0.821, best single >= 80% of block in 74/128 cases; L42 block +0.652 / best single +0.551 / 78/128; Mixtral no-BOS L18 block
  +1.003 vs layer +0.199 (34/128), L19 block +1.201 vs layer +0.450 (26/128).
- GPU: chain 12 jobs 1,259 s (21.0 min) incl. the 82 s crashed-then-complete sweep; verifications + OLMoE pilot 322 s (5.4 min); total 26.4 min.

## 2026-09-21 02:40 UTC — ext5-engine: F2 analysis done, section written
- `python scripts/ext5_heads_analyze.py` (moetrace/ext5_heads.py, ext5_heads_section.py) on qwen3_heads, mixtral_nobos_heads, mixtral_bos_heads
  (+ pilot olmoe_heads): tables results/tables/ext5_heads_{ranking_<run>_L<l>,ranking_<run>_all,additivity,minimal,attention}_*.{csv,md},
  figures results/figures/ext5_heads_{qwen3,mixtral_nobos,mixtral_bos,olmoe}.{png,pdf}, results/ext5_heads_summary.json, section
  results/sections/ext5_f2_heads.md (summary ≤ 250 words on top; method; OLMoE verification; per-run per-layer bullets; figures; tables;
  cross-run reading; caveats).
- Headline: mover heads carry the attention rescue — Qwen3 L40 h13 +0.95 [0.81, 1.09] (60% of +1.58, Spec +0.93; h15 +0.46, h14 +0.41; 2 heads
  for 80%), L43 distributed (h11/h15/h28, 4 heads), L44 null (attention +0.04, best head +0.014); Mixtral L18 h4 +0.61 / +0.79 (no BOS / BOS;
  76% / 80%, alone sufficient in 57% / 55% of cases), L24 h22 +0.78 / +0.70 (86% / 82%), L19 h29-31 (h29 +0.34 / +0.41; 4-5 heads for 80%),
  L15 h1/h3; identical heads under both Mixtral protocols. Mover heads read the last subject token (clean mass 0.4-0.5, halved by the noise,
  mass moves to relation tokens without BOS and to the position-0 sink with BOS). Σ heads = attention rescue on the mean at every layer (gaps
  within [-0.20, +0.06], CIs cover 0), per-case r 0.3-0.7 (bf16 noise x 32 rows) — minimal sets are additive estimates.

## 2026-09-21 02:38 UTC — ext5-analysis: F5 probability-scale metrics analysed (results/{qwen3,mixtral_nobos,mixtral_bos}_metrics), section written
- Code: moetrace/ext5_metrics.py (metric columns, same-pass references for expert rows from expert_prefill_L*.parquet, rescue-column swap so
  analysis.py / ext1_analysis.py run unchanged under Δp, Δlog p, rank, KL, per-case Δ/drop; funnel alternative; clean top-1 decoding; tail
  concentration), scripts/ext5_metrics_analyze.py (+ ext5_metrics_text.py). Outputs: results/tables/ext5_metrics_{layers,experts,fixed,joint,
  normalised,tail,funnel,funnel_sets,layer_curves,percase_*}_<run>.{md,csv}, results/figures/ext5_metrics_{curves,percase}_<run>.{png,pdf},
  results/ext5_metrics_summary.json, results/sections/ext5_f5_metrics.md.
- Identity: max |Δ − (log p_true − log p_foil)| = 0.125 in every run = one bf16 ulp of the stored Δ (holds to rounding). Expert rows must use
  their own pass's noised reference: cross-pass Δ_noised differs by up to 1.375 in 79 % of expert rows.
- Findings: (1) the clean p(true) is small (median 0.024-0.044); the true object is the clean top-1 in only 29-32 % of paper cases and otherwise
  the top-1 is ' the' / ' a' / ' of' / whitespace in 84-90 % of them; p_clean >= 0.5 would keep 26-45 of 256 paper cases (Jaccard 0.10-0.19
  with the Δ funnel). (2) Qwen3 and Mixtral-BOS: layer (L44 / L19) and expert (E069 / E002) identical under all six metrics; Spec positive under
  five (Δp underpowered: every Spec CI includes 0). L42E115 is joint top-1 under Δlog p and rank (Qwen3), L18E001 under Δp (BOS). (3) Mixtral
  no-BOS: Δ and Δ/drop -> L19E006 (Spec < 0 under all six metrics); Δp and rank -> L18E001 (Spec > 0); Δlog p and KL -> L0, a heavy-tail
  artefact (66 % of the L0 KL rescue from the 26 most disrupted noised cases, KL(noised||clean) >= 4.2, rank in the 100s-16,000s; r 0.87; with
  BOS the L0 KL rescue is 0.001) = the no-BOS sink-state prompts of ext3 that Δ cannot see. (4) Normalised rescue: 17 % (Qwen3 L44), 11 % / 9 %
  (Mixtral L19 BOS / no-BOS) of the lost log-odds vs 2.6-4.7 % of the lost probability mass; the 24-28 % top-1-flipped cases carry 52-83 % of
  the Δp rescue vs 24-41 % of the Δ rescue; per-case r(Δ, Δp) 0.08-0.21, r(Δ, rank) 0.42-0.87, r(Δ, Δlog p) 0.48-0.84.
- Recommendation (section): alongside Δ report normalised rescue, rank recovery (+ top-1 recovery), clean top-1 rate / median p_clean; Δp only
  descriptively; KL / Δlog p as protocol diagnostics; keep the Δ funnel.

## 2026-09-21 02:40 UTC — ext5-analysis: F1.3 per-case minimal sets analysed (results/{qwen3,mixtral_nobos}_subsets), F1 section complete
- scripts/ext5_rank_subsets.py on the delivered schema (kind column; same-pass layer / coalition_clean / block reference rows). Outputs:
  results/tables/ext5_rank_subsets_{overview,sizes,singletons,interactions,decomposition}_<short>.{md,csv}, per-layer percase / interaction
  matrix / counts / pairs / decomposition CSVs, results/figures/ext5_rank_subsets_{qwen3,mixtral_nobos}.{png,pdf}, results/ext5_subsets_summary.json,
  fragment results/tables/ext5_rank_subsets_section.md embedded in results/sections/ext5_f1_rankings.md (<= 250-word summary added at the top).
- Checks: exhaustive (255 x 256 per Qwen3 layer, 130,560 rows; 3 subsets Mixtral); full clean set = same-pass coalition_clean to 0.004; full
  set = 94-98 % of the block.
- Findings: per-case minimal set for 80 % of the case's own block: one expert in 59-60 % of eligible Qwen3 cases, <= 2 in 87-88 % (median 1;
  2 cases never); Mixtral one of two in 53-54 %. {E115} alone suffices (80 %) in 52 % of its active cases and is the size-1 set in 81 % of
  them; {E069} in 32 % / 48 %; {L18E001} 46 %, {L19E002} 43 %, {L19E006} 31 %. Additive prediction = exact minimal size in 97 % (L44) / 91 %
  (L42) of cases, same set in 90 % / 84 %, reaches the target when patched exactly in 95 % / 90 % (Mixtral 100 % / 97 %). Mean pairwise
  interaction +0.004 / +0.007 (CI > 0; 26-28 % negative; quantised at the bf16 ulp 0.125); E069 / E115 additive with partners (+0.005 / +0.003);
  redundancy only between strong pairs (L44 E060+E069 -0.10; L19 E002+E006 -0.034, E002+E004 -0.26); L18 E001+E006 synergistic +0.029
  [+0.007, +0.052]. Higher-order decomposition not resolvable at bf16 precision (pairwise sum overshoots, remainder cancels).

## 2026-09-21 02:50 UTC — coordinator: Phase 2 wave 1 complete (F4, F1, F2, F5)
- Agents ext5-subject, ext5-engine, ext5-analysis all delivered final reports. GPU: subject chain 6 jobs ≈ 15 min
  (01:52–02:15), engine chain 12 jobs 21 min + verifications/pilot 5.4 min (01:51–02:33); GPU idle since 02:33.
- Incidents: all three agents killed by the account usage limit at ~00:49 UTC (reset 01:50), resumed from disk at
  01:51 with no GPU work lost; `run_sweep.py` meta write crashed after a complete pass (variable name clash), fixed by
  ext5-engine within 2 min, before the queued expert job started; the subject agent's Monitor woke it on every queue
  event (stopped to save tokens).
- Deliverables: results/sections/ext5_{f4_subject,f1_rankings,f2_heads,f5_metrics}.md assembled into
  results/EXTENSIONS_REPORT.md (Directions 5-F4/5-F1/5-F2/5-F5 registered in scripts/build_extensions_report.py);
  CLAUDE.md sections 1/2b/3/5, README, RESEARCH_PLAN.md updated. Wave 2 (F3, F1.4, optional F2 Qwen3-Instruct, F4 grid)
  awaits the user's go-ahead.

## 2026-09-28 02:15 UTC — ext6-str: symmetric token replacement (Zhang & Nanda 2024) started
- Motivation: best-practices comparison with arXiv:2309.16042 (PDF gitignored at repo root): the paper's corruption (GN) is the method
  that paper recommends against; STR on CounterFact is feasible on the paper set.
- User decisions (2026-09-28): (1) case set = paper IDs + split restricted to cases with a symmetric donor, recurrence = half of the
  retained discovery cases; (2) up to 5 donors per case, uniformly random among qualifying (random.Random(2000 + case_id) order),
  per-case = donor mean, single-donor (slot 0) as sensitivity; (3) donor qualifies when logit(foil) - logit(true) >= 1.0 on the donor
  prompt (foil = target_new = the donor subject's true object); (4) runs: Qwen3, Mixtral no-BOS, Mixtral BOS.
- Donor = same relation, true object == case foil, same template, identical token positions and template tokens, same continuation ids.
  Candidates: Qwen3 3883 over 221/256 cases, Mixtral 3397 over 218/256 (quartiles 2/6/18 per case).
- Code: moetrace/ext6_str.py, scripts/ext6_str_{filter,sweep,expert,verify}.py (no engine change; corrupted run = plain prefill row).
- 02:11 UTC verification on OLMoE vs transformers hooks (results/verify_ext6_str_olmoe.json, 12 case/donor pairs): prefill Δ max diff 0.125
  (one ulp); layer patch max 0.31, mean |diff| 0.05, 98% within 0.25, rescue r 0.994; expert patch (111 rows) max 0.19, r 0.992; identity
  0.125. GN calibration (verify_ext2_attn_olmoe.json, layer kind): max 1.12, r 0.983. STR adds no new numerics.
- 02:18 UTC chain scripts/ext6_str_chain.sh launched (log logs/ext6_str_chain.log): phase A filter -> sweep -> key-layer expert for
  qwen3_str, mixtral_nobos_str, mixtral_bos_str; phase B remaining layers; analysis scripts/ext6_str_analyze.py.

## 2026-09-28 03:05 UTC — codewino design (interactive session): WinoGrande-style single-token twin benchmark on code
- User request: study WinoGrande in depth and design a code benchmark where one swapped token keeps the code valid and
  in-distribution but changes the expected next token, following Zhang & Nanda 2024 (STR, logit difference).
- Deliverable: docs/codewino_design.md (WinoGrande dossier summary, Z&N requirements, twin definition C1-C8, trigger-answer
  relations T1-T4, families BRK/CONT/NEG/COMPL/EXEC/GEN/NULL, build pipeline, tracing protocol incl. GN-vs-STR control,
  risks, 7 user decisions). No repo code written, no GPU used.
- CPU probe (scratchpad only) on the 36,996 CodeFact functions, both tokenizers aligned: BRK 6,742 (~1,657 tuple<->list in
  runtime-safe contexts; 2,770 in invalid contexts such as `except [A, B`), CONT 1,939, NEG 253 (45 True/False), COMPL 173;
  MBPP seed asserts for EXEC 474. NEG needs the CSN train split (412k functions).
- Verified from the official WinoGrande v1.1 zip: XL train = 40,398 lines (paper says 40,938); dev qID suffix equals the
  gold label in 1,267/1,267 items and test.jsonl keeps the suffixes.
- 02:14-03:10 UTC chain complete, all jobs rc=0 (GPU ≈ 58 min: filters 2+3.5+2.8 min, sweeps 2+3+3 min, key-layer expert passes
  2+3+3 min, remaining-layer passes 17+8.5+8 min). Retained cases 215 / 212 / 213 (disc 107/106/107, val 108/106/106), donor rows
  852 / 848 / 858 (4.0 per case), qualify rate 0.86-0.89; mean Δ_clean +5.8 / +5.4 / +6.6, Δ_corrupt -6.4 / -5.1 / -6.3.
- Results (results/sections/ext6_str.md, tables results/tables/ext6_str_*, results/ext6_str_summary.json): Qwen3 L44 (val +2.06) and
  L44E069 (Spec +0.95; per unit drop 0.082 vs GN 0.075), L42E115 second; all-layer joint top-1 L44E069 (GN same cases: L42E115/E069
  tie). Mixtral no BOS L19, E006 only recurrent candidate, Spec -0.29, top-2 coalition +0.80 = block +0.82, L18E001 +0.15. Mixtral BOS
  discovery L21 ≈ L20 ≈ L19 (+1.11/+1.07/+1.07) → L21E001 (Spec +0.40); L19E002 Spec +0.30; first donor picks L19E002. Normalised
  block rescue 0.177/0.077/0.085 vs GN 0.167/0.089/0.113; STR-GN curve r 0.99/0.94/0.94. Equal-norm active pair at L19 under STR ≈ 0
  for E006 and E002 (GN: E002 +0.07-0.11, E006 -0.07). Donor dispersion at the paper layer: median SD 0.34-0.42, sign agreement 0.89-0.95.
- Docs: section registered as Direction 6 in scripts/build_extensions_report.py, EXTENSIONS_REPORT.md rebuilt; CLAUDE.md, README updated.
  Not committed (awaiting the user).

## 2026-09-28 17:00 UTC — ext6-str grid: layer x position heatmap under STR (Zhang & Nanda Section 4.1 / Figure 4)
- User request: extend the STR run to the layer x position MoE-output patch grid; Qwen3 and Mixtral with BOS first, Mixtral without
  BOS only after the user has seen those two.
- Executor: moetrace/ext5_subject.py gained two backward-compatible options: SubjectSpawn.window (joint restoration of the MoE output
  at p over consecutive layers, kind 'layer') and run_subject(metrics=True) (full-softmax logp/p/rank of true and foil at the final
  position, no KL). Regression: scripts/ext5_subject_verify.py re-run, results/verify_ext5_subject_olmoe.json identical to the saved
  copy verify_ext5_subject_olmoe_before_ext6.json in all 70 non-timing fields.
- Verification (scripts/ext6_str_grid_verify.py -> results/verify_ext6_str_grid_olmoe.json; OLMoE, 8 STR pairs, 50 (case, position)
  units from the first subject token, 16 layers): window 1 max |ΔΔ| 0.59, mean 0.077, 93% within 0.25, rescue r 0.991; window 5 max
  0.50, mean 0.072, r 0.998; p(true) mean |diff| 0.0002 / 0.0005; zero-kind null invariant 0.125. GN calibration at p (F4): max 0.80,
  r 0.952.
- Grid: scripts/ext6_str_grid.py (units = case x position from the first subject token; prefix positions are exactly 0 under STR),
  all selected donors, packing by suffix length (<= 150k padded suffix tokens, <= 40k rows per pass): Qwen3 1518 units / 11 passes,
  Mixtral BOS 1584 units / 8 passes per window. Chain scripts/ext6_str_grid_chain.sh (w1 both, analysis, w5 both, analysis).
- 17:00-17:40 UTC grid chain complete, all rc=0 (GPU ≈ 40 min: Qwen3 w1 517 s, Mixtral BOS w1 651 s, Qwen3 w5 541 s, Mixtral BOS w5
  678 s; transient CUDA allocator retry warnings in the log, no failed allocation). Rows complete: Qwen3 284,832 per window, Mixtral
  BOS 198,304 per window, no NaN. Last-token column = final-position STR sweep (curve r 0.9999, per-case r 0.985 / 0.992).
- Results (results/sections/ext6_str_grid.md = Direction 6b, tables results/tables/ext6_str_grid_*, figures ext6_str_grid_*,
  numbers results/ext6_str_grid_summary.json): two sites as in Meng et al. Last subject token peaks at L0 (Qwen3 +0.187, Mixtral BOS
  +0.304 of the drop), layer sum 1.27 / 1.60 drops; final position peaks at the paper's band (Qwen3 L44 +0.176, Mixtral L19-L21
  +0.086); first subsequent / further tokens <= 0.007. Last / middle subject-token ratio, single layer: LD 2.87x / 4.79x, probability
  2.65x / 6.54x (agree); window 5: LD 3.18x / 5.04x, probability 3.99x / 14.9x. Sliding / summed single layers: LD 0.83-0.97 (Qwen3),
  0.60-1.09 (Mixtral); Δp 3.5-3.7 / 2.8-6.1 (softmax non-linearity). GN (F4 runs) vs STR at the last subject token, same cases,
  normalised: Qwen3 GN peak L4 +0.160 vs STR L0 +0.187, sums 1.34 vs 1.27 (1.06x); Mixtral BOS GN L4 +0.487 vs STR L0 +0.304, sums
  2.83 vs 1.60 (1.77x) - Zhang & Nanda's GN inflation at the early site.
- Mixtral without BOS not run (awaiting the user's decision). Not committed.

## 2026-10-04T06:07Z ext7 WinoGrande STR scan (interactive session)
- Built token-symmetric WinoGrande STR pairs (fill the blank with each twin answer, predict the sentence-final single-token trigger; rules W1-W6 in moetrace/ext7_wino.py; scripts/ext7_wino_build.py -> data/wino_str/): train_xl 20,199 twins -> 6,737 with a single sentence-final trigger word -> kept Qwen3 4,514, Mixtral 2,421 (no BOS = BOS), OLMoE 3,809. Raw WinoGrande 1.1 copied to data/winogrande_1.1 (gitignored).
- Launched scripts/ext7_wino_scan_chain.sh (competence scan, 6 prefill rows per pair: clean/GN/local x A/B), logs/ext7_wino_scan_chain.log.
- 2026-10-04T06:17Z User decision: Phase 3 uses STR only (no GN filter, no GN control). Primary WinoGrande pair set = margin both ways (Delta_A >= 1, Delta_B <= -1). The GN columns of the running scans are unused; GN rows to be removed from scripts/ext7_wino_scan.py after the chain ends. RESEARCH_PLAN.md Phase 3 updated.
- 2026-10-04T06:26Z ext7 scans complete (logs/ext7_wino_scan_chain.log, all rc=0; GPU ~17 min). STR-only funnel (results/tables/ext7_wino_funnel.md): margin pairs Qwen3 2,099 / Mixtral no BOS 1,109 / BOS 1,151 / OLMoE 1,325; shared by all three protocols 776; dev twins Qwen3 27/68, Mixtral 11/42. scripts/ext7_wino_scan.py now STR only (GN rows removed after the chain; smoke-tested on OLMoE). Phase 3 plan in RESEARCH_PLAN.md.
- 2026-10-04T07:04Z [ext8-addback] started; step E (engine extension: attn_layer/block steps in multi, noising direction, all-layer multi) in moetrace/engine_ext8_dev.py

## 2026-10-04T07:05Z [ext7-controls] start (sub-agent ext7-controls: CounterFact STR attention sweep, W7 role swap, W8 IOI, three-task table)
- [ext7-controls] Read CLAUDE.md, RESEARCH_PLAN.md Phase 3, ext6/ext2b code. GPU idle at start. Plan: task 1 (OLMoE check of attn_layer/block on STR donor pairs, then results/{qwen3,mixtral_bos}_str_attnsweep), data builders for data/wino_role/ and data/ioi/ (CPU), competence scans, then runs with ext7-wino's runner after EXT7 RUNNER READY.
- 2026-10-04T07:07:14Z [ext7-wino] started (agent ext7-wino): W1-W6 + W4 on WinoGrande STR pairs; status in logs/agent_status_ext7-wino.md
- 2026-10-04T07:20:20Z [ext7-wino] W1 verification (OLMoE, 20 WinoGrande margin pairs, 40 directed cases, vs transformers hooks): final-position layer/attn_layer/block/resid r 0.995/0.989/0.997/0.999, mean |diff| 0.068-0.071, attn_head r 0.905 (small effects, SD 0.15); STR-position grid layer/block/resid r 0.991/0.996/0.999, window 5 r 0.998. Found: SubjectEngine.run_subject (ext5_subject.py, not mine) turns attn_layer rows into block rows when the SAME pass contains a window>1 row (wf_winend = spawn layer for window-1 pre-MoE rows); ext6 grid and ext7 production passes never mix them; re-running the check with separate passes. Chain scripts/ext7_wino_chain1.sh started (logs/ext7_wino_chain1.log).
- 2026-10-04T07:25Z [ext7-controls] task 1 done (GPU ≈ 9 min): OLMoE check results/verify_ext7_controls_cf_olmoe.json (12 STR donor pairs x 16 layers vs HF hooks: rescue r attn_layer 0.996 / block 0.998 / layer 0.993, max |ΔΔ| 0.47; identity 0.25). Sweeps results/{qwen3,mixtral_bos}_str_attnsweep (scripts/ext7_cf_attnsweep.py, donor level, kinds attn_layer/layer/block at every layer; 852 / 858 donor rows). Validation (donor mean): Qwen3 attention L40 +3.96 (0.339 of the drop; GN same cases 0.284), MoE L44 +2.08 (0.178; GN 0.163), block L40 +4.74; Mixtral BOS attention L18 +2.33 (0.180; GN 0.192), MoE L21 +1.10 (0.085; GN L19 0.113), block L19 +3.47. Attention share of the positive rescue (AUC+) 0.544 [0.511, 0.572] / 0.578 [0.552, 0.604] (GN same cases 0.504 / 0.563). Tables results/tables/ext7_controls_cf_*, figure results/figures/ext7_controls_cf_curves.png.
- 2026-10-04T07:25Z [ext7-controls] W7 / W8 data: data/wino_role/pairs_{qwen3,mixtral_bos}.parquet (632 / 294 role pairs from 316 / 147 name twins of the margin pools; 213 Qwen3 twins fail token symmetry because a sentence-initial name tokenises differently); data/ioi/ (1,600 items from the Easy-Transformer ioi_dataset.py templates, 65 of 99 names + 8 places + 6 of 8 objects single-token under both tokenizers; corruptions s2io and s1io). Competence scans queued (scripts/ext7_role_ioi_scan_chain.sh).
- 2026-10-04T07:33:27Z [ext7-wino] EXT7 RUNNER READY (final-position sweep). Generic STR-pair runner, verified on OLMoE (final-position kinds vs transformers hooks, results/verify_ext7_wino_olmoe.json) and run on Qwen3 WinoGrande (results/wino_qwen3_str, 1384 directed cases, 4 passes, 235 s).
  Inputs: pair parquet with pair_id, ids_a, ids_b (JSON, equal length, tokenizer defaults), str_pos (JSON positions where A and B differ; fallback opt_pos), trig_a, trig_b (+ optional stratum_* columns, copied to sweep_cases); case-set JSON in the format of data/wino_str/case_sets.json ("pair_idx_of" {pair_id: idx}, "directed" {split: [2*idx+d]}, optional "own_pool_directed"). Splits discovery/validation -> family main, rep_<s> -> family rep, any other key k -> family k (split "all"). d=0: clean A / corrupted B / true trig_a; d=1 the reverse.
  Usage: python scripts/ext7_wino_sweep.py --model qwen3|mixtral --pairs <parquet> --case-sets <json> --out <run> [--splits k1,k2] [--own-pool <proto>] [--kinds layer,attn_layer,block(,resid)] [--max-rows 60000 (Mixtral 50000)] [--dry-run]  (submit via scripts/gpu_queue.sh) -> results/<run>/str_sweep_rows.parquet (kinds clean/corrupt/<kinds>, rescue = Delta_patched - Delta_corrupt), str_sweep_routing.parquet, sweep_cases.parquet (delta_clean, delta_corrupt, drop), case_sets.json (families), run_meta.json
  Analysis helpers (CPU): moetrace/ext7_pairs.py PairRun(run), sweep_curves, sweep_peaks, attention_share (Direction-2b AUC+ share, pair bootstrap), additivity, summ / ratio (pair-level bootstrap), model_data(run) -> analysis.ModelData. Expert / grid / heads / W4 runners announced separately.
- 2026-10-04T07:36Z [ext8-addback] engine.py replaced by the verified dev copy (additive: attn_layer/block steps in multi, SpawnSpec.kl_ref, DiagSpec.contrib_dla, row-chunked multi later steps); backups results/verify_olmoe_before_ext8.json, results/verify_ext5_engine_olmoe_before_ext8.json; regression runs queued
- 2026-10-04T07:43:27Z [ext7-wino] EXT7 RUNNER READY (expert, grid, heads; smoke-tested end to end on OLMoE WinoGrande pairs, grid executor verified vs transformers hooks; same common args as the sweep: --model --pairs --case-sets --out [--splits] [--own-pool]; all need the run's final-position sweep first, and the same --out):
  W6 experts: python scripts/ext7_wino_expert.py <common> [--families main] [--layers all|a-b|l1,l2] [--pairs-layers auto|l1,l2 (equal-norm expert_scaled rows; auto = discovery MoE argmax)] [--only-scaled] [--max-spawn 60000 (Mixtral 40000)] -> str_expert_rows.parquet (ext6 schema, case_id = directed id, slot 0)
  W3 grid: python scripts/ext7_wino_grid.py <common> [--families main] --kinds layer,attn_layer,resid(,block) --window 1  |  --kinds layer --window 5   (positions from min(str_pos) to T-1; NEVER mix window>1 and attn_layer rows in one pass: ext5_subject.run_subject then turns attn_layer into block) [--max-rows 60000 --token-budget 200000] -> str_grid_w<W>_rows.parquet (pos, cat = token group incl. 'between STR tokens' for non-contiguous sites, kind, layer, rescue, dp, p_true ...)
  W5 heads: python scripts/ext7_wino_heads.py <common> [--families main] --layers auto|l1,l2 (auto = top-4 discovery attn_layer layers + 1 null layer) -> head_rows.parquet, head_attn_final.npz, head_positions.parquet (classes str / ment_filled / ment_other from pair columns mention_a_pos / mention_b_pos JSON if present)
  Memory: set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; --wf-chunk 2048 is the default in sweep/expert/heads/joint (a Mixtral sweep with 2632 prefill rows and 50k spawn rows OOMed at wf_chunk 8192).
- 2026-10-04T07:48Z [ext7-controls] competence scans done (GPU ≈ 5 min, results/wino_role_{qwen3,mixtral_bos}, results/ioi_{qwen3,mixtral_bos}). Role swap, margin both ways: Qwen3 558 / 632 role pairs (306 twins), Mixtral BOS 270 / 294 (146 twins), mean drop 7.46 / 6.54; case sets data/wino_role/case_sets_<proto>.json (seed 0 over twins): Qwen3 128/128 + replication 128/128, Mixtral 128/128 (no replication). IOI: margin both ways for S2 -> IO in 1,593 / 1,597 of 1,600 items (Qwen3 / Mixtral BOS), clean margin 1,597 / 1,599; Δ clean +6.27 / +5.55, Δ s2io −6.26 / −5.54, Δ s1io −1.65 / −1.68; 1,590 items pass both models -> data/ioi/case_sets_{s2io,s1io}.json (same 128/128 + 128/128 items for both corruptions and both models; s1io d = 0 only) and *_grid.json (first 64 validation items / pairs for W3).

## 2026-10-04T08:00Z [ext8-addback] ENGINE READY (ext8)
- moetrace/engine.py now = verified dev copy (md5 1603112687e707a0d68caf93b6736f1c). Regression: results/verify_olmoe.json and
  results/verify_ext5_engine_olmoe.json re-run, identical to *_before_ext8.json in all non-timing fields (23 / 225; scripts/ext8_regress_compare.py).
- New `multi` step kinds (SpawnSpec(kind="multi", steps=((layer, kind, experts), ...)), layers strictly increasing, layer == steps[0][0]):
    (l, "attn_layer", None)  later step: live row's final-position attention output := source's (h_mid = h_in_own + Attn_src), own MoE runs on h_mid
    (l, "block", None)       later step: attention AND MoE output := source's (h_out = h_mid + MoE_src); as first step = single-layer kind
    e.g. all attention:  SpawnSpec(0, parent, src, "multi", steps=tuple((l, "attn_layer", None) for l in range(L)))
         all MoE:        steps=tuple((l, "layer", None) for l in range(L));  both: steps=tuple((l, "block", None) for l in range(L))
         expert set S:   steps=tuple((l, "coalition_set", tuple(S_l)) for l in sorted layers of S)
- Noising direction = parent: clean prefill row, clean (=source) field: corrupted row (works for layer / attn_layer / block / coalition_set / multi);
  set PrefillSpec.clean_ref on prefill rows and the new SpawnSpec.kl_ref (default -1 = SpawnSpec.clean) for metrics in that direction.
- New DiagSpec.contrib_dla: per-expert DLA of prefill rows' final-position contributions [L, B, k] + final_rms [B].
- Verification results/verify_ext8_engine_olmoe.json (12 STR units: 6 CounterFact donors + 3 WinoGrande pairs both ways; 21 configs x 2 directions
  vs transformers hooks): |dDelta| max 1.05 (single-layer kinds) / 0.63 (multi-step kinds), mean 0.085, 92% within 0.25, effect r 0.9994;
  all-layer block == source Delta bit for bit (both directions, engine and HF); single-step multi attn_layer/block == single kinds exactly;
  stress 20k all-layer multi rows in one pass, 7.1 GB peak on OLMoE.
- STRUCTURAL NOTE for W4: at the final position the MoE is a per-token function, so attn_layer at EVERY layer restores the source run's final residual
  exactly when the final token is shared (CounterFact STR, WinoGrande, IOI): A = 1 by construction (all-attention == all-block, verified), hence the
  two-player Shapley split degenerates to phi_MoE = M/2, phi_attn = 1 - M/2, redundancy = M. Only M (all MoE outputs) is informative. A non-degenerate
  attention/MoE split of the final residual difference is the direct-path split: Delta(h_corrupt + sum_l dAttn_l) vs Delta(h_clean - sum_l dAttn_l)
  (exact final norm, from DiagSpec(attn_out_final=True, resid_final=True); code: direct_split() in scripts/ext8_addback_run.py).
- 2026-10-04T08:23Z [ext8-addback] OLMoE smoke of the add-back driver complete (results/olmoe_addback_src, results/olmoe_addback_smoke: 14 passes, 30k rows/pass, 6.9 GB peak); finding: subsets of experts overshoot the all-MoE ceiling (oracle max 0.48 vs ceiling 0.29 of the drop), so the greedy 95%-ceiling stop is off (15 steps, k@95% reported). Launched scripts/ext8_addback_chain.sh cf (logs/ext8_addback_chain_cf.log): Qwen3 then Mixtral BOS CounterFact STR, 5 passes per queue job
- 2026-10-04T08:25Z [ext7-controls] chains queued (all via gpu_queue.sh): scripts/ext7_role_ioi_chain.sh (W2 sweeps wino_role_<proto>_str, ioi_<proto>_{s2io,s1io}; W5 heads on IOI; W3 grids at named positions with the new scripts/ext7_{role,ioi}_grid.py = ext7-wino's grid executor restricted to mention / filled-option / S1 / IO / S2+ positions), scripts/ext7_role_ioi_w4_chain.sh (W4 joint, scripts/ext7_wino_joint.py), scripts/ext7_role_ioi_direct_chain.sh (direct-path split, python -m moetrace.ext7_controls direct; OLMoE smoke: fp32 vs engine Δ max 0.056). IOI attention (results/ioi_<proto>/attn_names.npz): name-mover-like heads with clean attention to IO that moves to S1 under S2 -> IO: Qwen3 L42H10 (0.86 -> S1 0.87), L44H15 (0.58), Mixtral L28H0 (0.73), L19H8 (0.67).
- 2026-10-04T08:25Z [ext7-controls] W7 Qwen3 role swap W2 (results/wino_role_qwen3_str, 128/128 pairs + replication): MoE L42 +1.22 [1.06, 1.37] (0.175 of the drop), attention L38 +0.91 [0.73, 1.09] (0.131), block L42 (0.217); attention share of the positive rescue 0.32 [0.29, 0.35] (replication 0.30) vs option swap 0.16 [0.13, 0.20] (ext7-wino run) and CounterFact 0.54.
- 2026-10-04T08:26:01Z [ext7-wino] EXT7 RUNNER READY (W4; smoke-tested on OLMoE with the ext8 engine): same common args as the sweep, needs the run's sweep (case_sets.json) only.
  W4 joint: python scripts/ext7_wino_joint.py <common> [--families main,rep] [--max-rows 30000] [--tail-layers K] -> joint_rows.parquet (direction denoise|noise, kind all_moe|all_attn|all_block, span, effect = restored (denoise) / destroyed (noise) Delta, drop). Checks on OLMoE: all_block and all_attn effect/drop = 1 exactly (structural, see ext8 note).
  W4 direct split: python scripts/ext7_wino_dla.py <common> [--families main,rep] [--chunk 512] (prefill-only pass, DiagSpec attn_out_final + resid_final) -> dla_rows.parquet (per layer DLA of attention / MoE outputs, clean and corrupted), dla_cases.parquet (den_attn = Delta(h_corrupt + sum dAttn) - Delta(h_corrupt), den_moe, noi_attn, noi_moe with the exact final norm; recon check 0).
  NOTE for pair data used both ways: the noising effect of direction d equals the denoising effect of direction 1-d EXACTLY (same intervention on the same prompt, metric sign-flipped), so pair means of noising and denoising coincide; report one.
- 2026-10-04T08:29:59Z [ext7-wino] EXPERT ROWS READY (ext7-wino): results/wino_qwen3_str/str_expert_rows.parquet, results/wino_mixtral_bos_str/str_expert_rows.parquet (schema of results/qwen3_str/str_expert_rows.parquet; case_id = directed id 2*pair_idx+d, slot 0; families in <run>/case_sets.json: main = 128/128 pairs, rep = 128/128 pairs; sweep_cases.parquet has delta_clean/delta_corrupt/drop; routing in str_sweep_routing.parquet)
- 2026-10-04T08:31:33Z [ext7-wino] W2 + W6 done (results/wino_qwen3_str, results/wino_mixtral_bos_str; main = 128/128 pairs, rep 128/128, own pool 128/128; directed cases both ways). Final-position single-layer patches, validation pairs, rescue / drop: Qwen3 MoE L41 0.218 [0.200, 0.238], attention max L38 0.009 (val argmax L42 0.03), block L41 0.238; attention share of the positive rescue (AUC+) 0.16 [0.13, 0.20] (rep 0.19, own pool 0.23; CounterFact STR from ext7-controls' run, same definition: 0.54). Mixtral BOS MoE L20 0.172 [0.162, 0.183], attention L13 0.141 and L19 0.114, block L19 0.251; share 0.34 (rep 0.35, own 0.37; CounterFact 0.58). Experts (two-stage, recurrence gate 128/256 directed): Qwen3 L41E117 val rescue +1.00 [0.84, 1.17], Spec +0.90 [0.74, 1.07], gate-matched equal-norm Spec +0.45 [0.37, 0.53], top-1 among active in 178/223, replicated on rep (L41E117, Spec +0.69); second locus L43E081 (Spec +0.61). Mixtral L20E000 rescue +1.11, Spec +0.94 [0.84, 1.04], equal-norm Spec +0.16 [0.13, 0.19], replicated; L19E006 Spec +0.84. Pattern A in both. CounterFact experts (L44E069, L42E115; L19E002, L21E001, L18E001) almost never routed at the WinoGrande final position (3-12 of 256 directed cases) and rescue ~0. Person-name pairs (23 of 256) are not carried by these experts (Qwen3 E117 Spec -0.06, Mixtral E000 +0.19). Remaining: W3 grid, W5 heads, W4 joint + direct split (chains 2, 3 running).
- 2026-10-04T08:38Z [ext8-addback] CounterFact Qwen3 add-back running (pass 0: 45k rows, 59 s, 7.3 GB peak; mean all-MoE rescue +6.2 vs drop ~12.2). EXPERT ROWS READY seen: launched scripts/ext8_addback_chain.sh wino (logs/ext8_addback_chain_wino.log; Qwen3 then Mixtral BOS; validation = main family 128 pairs / 256 directed cases; exact / noising singles / Shapley on subsets: Qwen3 128 / 128 / 64 rows, Mixtral 128 / 128 / 128; beam Qwen3 128, Mixtral 64)
- 2026-10-04T09:03Z [ext8-addback] preliminary A0 (pass 0 final; validation, ratio of means): Qwen3 CounterFact STR all-MoE M = 0.531 [0.489, 0.570] of the drop, direct-path split attention 0.50 / MoE 0.51; Qwen3 WinoGrande STR M = 0.843 [0.827, 0.859], direct split attention 0.045 / MoE 0.956 (all-attention = 1 by construction in both). Expert curves (partial): CounterFact oracle k80%-of-ceiling = 6 experts, WinoGrande 48 (more distributed, higher ceiling).
- 2026-10-04T09:15Z [ext7-controls] W2 / W4 so far (validation; attention share of the positive rescue, AUC+): IOI (i) S2 -> IO Qwen3 0.92 [0.90, 0.94] (attention L45 0.329 of the drop, MoE peak 0.017; the L45 MoE patch is -1.93), Mixtral BOS 0.80 [0.79, 0.81] (attention L19 0.204, MoE L17 0.047); IOI (ii) Qwen3 0.89 (attention L45 0.606); WinoGrande role swap Qwen3 0.32 / Mixtral 0.39 vs option swap (ext7-wino runs) 0.16 / 0.34; CounterFact STR 0.54 / 0.58. W4 joint at the final position is degenerate (all-attention A = 1.00 because the final token is shared and the MoE is per-token; M informative): all-MoE M role Qwen3 +0.77, Mixtral +0.70; IOI (i) Qwen3 -0.27, (ii) -0.24 (clean MoE writes at the final position push toward S). Direct-path split (exact norm, prefill): role A_dir / M_dir Qwen3 0.19 / 0.81, Mixtral 0.38 / 0.62. Remaining queued: Mixtral IOI (ii) W2, W5 heads x4, W3 grids x6, W4 x2, direct x4.
- 2026-10-04T09:14Z [coordinator] W4 redefined (joint all-attention patch at the final position is degenerate, A = 1): report A as sanity, M denoise/noise, direct-path split (ext7_controls.direct_split_pairs); relayed to ext7-wino. RESEARCH_PLAN.md W4 updated.
- 2026-10-04T09:14Z [ext8-addback] launched scripts/ext8_addback_chain_mixtral.sh (logs/ext8_addback_chain_mixtral.log): Mixtral BOS CounterFact then WinoGrande add-back in parallel with the cf / wino chains (jobs serialised by the GPU lock; state reloaded per job)
- 2026-10-04T09:18:48Z [ext7-wino] W4 switched to the revised form (coordinator): A only as sanity, M denoise + M noise / drop, direct split via moetrace/ext7_controls.direct_split_pairs (read-only, CLI 'python -m moetrace.ext7_controls direct', chain scripts/ext7_wino_chain4.sh -> results/wino_{qwen3,mixtral_bos}_str/direct_split.parquet, families main + rep), DLA shares; written under key 'w4' of results/ext7_wino_summary.json (main_validation, rep_validation, main_all, rep_all, strata). Joint rows done for both models (results/wino_*_str/joint_rows.parquet): Qwen3 M = 0.835 of the drop (main+rep), all-attention 0.994-0.998 (sanity), all-block 1.000. Note: for symmetric pairs used both ways noise(d) == denoise(1-d) exactly, so the pair-level M_noise equals M_denoise.
- 2026-10-04T10:10Z [ext7-controls] W5 IOI (i) Qwen3 heads (results/ioi_qwen3_s2io/head_rows.parquet; layers auto = 32, 39, 42, 43, 45): ≥ 2 SD on validation and discovery: L42H11 +2.25 (67 % of the L42 attention patch; attends S2 0.75 = reads the duplicated name, S-inhibition-like), L43H24 +1.27 (pos0 / other), L42H10 +0.87 (name mover: IO 0.87 clean -> S1 0.86 after S2 -> IO), L43H29 +0.80 (attends the final token 0.88), L43H28 +0.63; negative L42H14 -0.52 (IO 0.21 -> S1 0.21: negative name mover), L43H27 -0.47. L45 (the attention-peak layer) is distributed (13 heads for 80 %). W4 / direct: Qwen3 option swap direct A_dir / M_dir 0.05 / 0.95 (ext7-wino ran the direct split on wino_qwen3_str with this module), role 0.19 / 0.81, IOI (i) 1.40 / -0.40.
- 2026-10-04T10:26:56Z [ext7-wino] correction to my 08:23Z note: noise(d) == denoise(1-d) holds in exact arithmetic (identical on OLMoE), but on Qwen3 / Mixtral the per-directed-case values differ by bf16 recomputation noise amplified by routing flips (max 1.9 / 0.5 logits); the pair-level population ratios agree to <= 0.002. W4 shared direct split done: Qwen3 A_direct 0.047 [0.018, 0.075] / M_direct 0.953, Mixtral 0.288 [0.265, 0.313] / 0.712 (main validation); M (all MoE, denoise) 0.845 / 0.788; all-attention sanity 0.992 / 1.000; numbers under key 'w4' of results/ext7_wino_summary.json; direct_split.parquet in results/wino_{qwen3,mixtral_bos}_str/.
- 2026-10-04T10:39:52Z [ext7-wino] W3 (window 1) + W5 done. W3: the option's identity leaves the option token and reaches the final token directly (first subsequent token <= 0.12 of the drop): final-position residual restoration crosses 0.1/0.5/0.9 at L19/L30/L41 (Qwen3, gradual) and L10/L13/L23 (Mixtral BOS, a discrete step at L13); MoE at the option token = token identity at L0 (Z9). W5 (top-4 W2 attention layers + null layer, 32 heads each): Qwen3 heads L38H18 +0.34, L38H21 +0.29 vs L38H16 -0.55 (same GQA group 16-23) cancel within L38 (layer +0.10); Mixtral L25H9 +0.55, L19H13 +0.36, L13H18/H11/H4 ~+0.19; the Mixtral heads attend 0.2-0.5 to the option and shift attention to the first mention of the candidate the option names (L19H13 0.12 vs 0.03) - coreference-like; head patches are not additive (per-pair r 0.16-0.55). Only the Mixtral window-5 grid is still queued. Section draft results/sections/ext7_wino.md (scripts/ext7_wino_text.py).

## 2026-10-04T11:15Z [ext8-addback] A0-A3 COMPLETE (CounterFact STR + WinoGrande STR; Qwen3, Mixtral BOS)
- Runs (all complete): results/qwen3_str_addback (15 passes), mixtral_bos_str_addback (14), wino_qwen3_str_addback (14),
  wino_mixtral_bos_str_addback (14). GPU for all ext8 jobs ~82 min (add-back 71, verification/regression 7, OLMoE smoke 4).
- A0 (validation, fraction of drop): all-MoE M = CF Qwen3 0.531 [0.489,0.570], CF Mixtral 0.409 [0.367,0.451], Wino Qwen3 0.843
  [0.827,0.859], Wino Mixtral 0.787 [0.764,0.809]; all-attention = 1 by construction; direct-path split attn/MoE 0.50/0.51, 0.63/0.36,
  0.04/0.96, 0.29/0.71 (W4 keys w4_counterfact / w4_winogrande in results/ext8_addback_summary.json).
- A1: k for 80 % of the ceiling (oracle / greedy / pop / layerwise / random): CF Qwen3 6/5/24/48/320 of 384; CF Mixtral 5/4/8/9/64 of 64;
  Wino Qwen3 48/10/48/64/320; Wino Mixtral 8/7/12/16/48. Curves overshoot the ceiling (oracle max 0.61/0.52/0.85/0.81) -> greedy
  95%-ceiling stop not used. DLA ordering (patch-free) best or within 0.03 of the oracle (AUC log k 0.51/0.37/0.65/0.55).
- A2: beam - greedy <= 0.016 of drop, exact top-10 optimum - greedy10 <= 0.011 (noise level); greedy beats static oracle by +0.04..+0.12 at k=10.
- A3 deletion mirrors add-back. Section results/sections/ext8_addback.md; tables results/tables/ext8_*; figures results/figures/ext8_*.
- Note: run dirs hold ~100 MB of row parquet (addback_rows_p*.parquet); smoke dirs results/olmoe_addback_{src,smoke} (15 MB) are testing only.
- scripts/ext8_addback_chain_mixtral.sh still has one queued no-op job (state complete; it exits immediately when it gets the lock).
## 2026-10-04T11:08:42Z [ext7-wino] DONE (W1-W6, W4 revised form, strata)
- Section results/sections/ext7_wino.md (scripts/ext7_wino_text.py), tables results/tables/ext7_wino_* (17), figures results/figures/ext7_wino_{w2_curves,w3_grid_*,w4_dla,w5_heads}, numbers results/ext7_wino_summary.json (key "w4" in the revised form). GPU: ~55 min big-model passes + ~15 min OLMoE verification/smoke.
- Headlines (validation pairs): final-position MoE peak Qwen3 L41 0.218 of the drop, Mixtral BOS L20 0.172 (CounterFact STR 0.177 / 0.086); attention share (AUC+) 0.16 / 0.34 (CounterFact 0.54 / 0.58); all-MoE M 0.845 / 0.788; direct paths MoE 0.953 / 0.712, attention 0.047 / 0.288; experts L41E117 (Spec +0.90, equal-norm +0.45) and L20E000 (Spec +0.94, equal-norm +0.16), pattern A, replicated; CounterFact selections idle on WinoGrande. W3 hand-off: final residual 0.5 at L30 (Qwen3, gradual) / L13 (Mixtral, discrete step). W5: Qwen3 L38 heads cancel (H18/H21 vs H16, one GQA group); Mixtral L25H9, L19H13, L13 heads with coreference-like attention shift to the antecedent named by the option. Name pairs are the attention-leaning stratum.
- Open: Mixtral without BOS not run (decision (e)); ext5_subject.run_subject window/attn_layer mixing bug reported (not fixed, file not mine).
- 2026-10-04T11:20Z [ext7-controls] DONE. All GPU work finished (≈ 83 GPU-min in ext7c-* jobs: task-1 sweeps 9, scans + IOI attention 11, W2 15, W5 9, W3 grids 21, W4 9, direct split 9). Section results/sections/ext7_controls.md (python -m moetrace.ext7_controls section), tables results/tables/ext7_controls_* (incl. three_task), figures results/figures/ext7_controls_*, numbers results/ext7_controls_summary.json. Three-task result (validation, Qwen3 / Mixtral BOS): attention share of the positive final-position rescue IOI (i) 0.92 / 0.80, IOI (ii) 0.89 / 0.82, CounterFact STR 0.54 / 0.58, WinoGrande role swap 0.32 / 0.39, option swap 0.16 / 0.34; W4 all-MoE M IOI -0.27 / -0.02, CounterFact 0.53 / 0.41 (ext8), role 0.77 / 0.70, option 0.84 / 0.79 (A = 1 by construction at the final position); direct-path attention share 1.40 / 1.17, 0.50 / 0.63, 0.19 / 0.38, 0.05 / 0.29. WinoGrande is the most MoE-heavy task, IOI attention-driven (S2-reader heads Qwen3 L42H11 / Mixtral L21H6 under S2 -> IO, name movers Qwen3 L42H10 + L45 heads / Mixtral L19H8, L30H2 under S1, IO -> names). Remaining: scripts/ext7_role_ioi_chain.sh still steps through its six grid jobs, which are no-ops now (grids done by the single job ext7c-w3-all).
- 2026-10-04T11:15Z [coordinator] Phase 3 COMPLETE. Reviewed ext8-addback, ext7-wino, ext7-controls reports and sections; fixed ext5_subject window/attn_layer bug (regression identical: verify_ext5_subject_olmoe.json, verify_ext6_str_grid_olmoe.json vs *_before_ext7fix.json); wrote results/sections/ext7_synthesis.md; build_extensions_report.py + EXTENSIONS_REPORT.md rebuilt (Directions 7-8, 7, 7b, 8); CLAUDE.md and RESEARCH_PLAN.md updated. Nothing committed.
- 2026-10-05T05:58Z [coordinator] Phase 3 committed and pushed (81377e4; wording fix: layer-first ordering below every effect-based ranking; k ≤ 15 partial AUC table scripts/ext8_partial_auc.py). Phase 4 planned (RESEARCH_PLAN.md "Phase 4": items 1-4 = Directions 9 knockout, 10 head+expert circuits, 11 writer experts, 12 completeness); launching ext9-knockout, ext10-circuit, ext11-writer, ext12-complete.
- 2026-10-05T06:04Z [ext11-writer] started Direction 11 (writer vs computer experts): Part A (CPU, ext8 add-back DLA vs ext6/ext7 single-expert patches) first, then Part C routing diagnostics (GPU, existing DiagSpec), Part B after ENGINE READY (ext9)
- 2026-10-05T06:10Z [ext10-circuit] started (Phase 4 Direction 10, head + expert add-back to full repair). Step 1 = single-head patches at every (layer, head) on the ext8 validation rows + patch-free head DLA; Step 2 (greedy over heads + experts) after the ext9 engine. Status file logs/agent_status_ext10-circuit.md.
- 2026-10-05T06:06:47Z [ext12-complete] started Phase 4 item 4 (Direction 12: 4a add-back replication / CF fold swap, 4b role vs option swap on identical items, 4c Mixtral no BOS on WinoGrande); status logs/agent_status_ext12-complete.md
- 2026-10-05T06:13Z [ext11-writer] Part A done (CPU; results/ext11_writer_summary.json key A, tables ext11_A_*, figures ext11_A_*). Launched scripts/ext11_chain_routing.sh (logs/ext11_chain_routing.log): Part C prefill-only routing diagnostics, 3 passes per model via gpu_queue (results/{qwen3,mixtral_bos}_writer_routing, raw /opt/dlami/nvme/moe_ext11)
- 2026-10-05T06:20Z [ext10-circuit] Step 1 chain launched (scripts/ext10_chain1.sh, logs/ext10_chain1.log; gpu_queue jobs ext10-heads-<run>): single-head attn_head patches at every (layer, head) + attn_layer reference per layer on the ext8 validation rows (cf_qwen3 432 rows / 3 passes, wino_qwen3 256 / 2, cf_mixtral 436 / 4, wino_mixtral 256 / 2), prefill diag attn_heads_final (all layers) + contrib_dla -> head DLA / expert DLA; outputs results/{qwen3_str,wino_qwen3_str,mixtral_bos_str,wino_mixtral_bos_str}_circuit/. Smoke (6 rows Qwen3) ran 61 s; the analysis path was tested offline.
- 2026-10-05T06:20:35Z [ext12-complete] chains launched (all GPU via gpu_queue.sh): scripts/ext12_chain_inputs.sh (logs/ext12_chain_inputs.log: 4c Mixtral no-BOS WinoGrande sweep/expert/joint/direct/sink flags -> results/wino_mixtral_nobos_str; 4b option swap on the role-swap items -> results/wino_roleitems_{qwen3,mixtral_bos}_str, case sets results/wino_roleitems_inputs/ from scripts/ext12_roleitems_casesets.py), scripts/ext12_chain_addback.sh (logs/ext12_chain_addback.log: multi-task add-back driver scripts/ext12_addback_run.py, one engine pass serves several tasks of one model; Qwen3 = WinoGrande rep split + CounterFact fold swap, Mixtral = WinoGrande rep BOS + CounterFact fold swap BOS + WinoGrande no BOS). No edits to ext7/ext8 scripts or read-only modules: ext8_addback_run.dla_table/direct_split and ext8_addback_analyze.analyse are imported unchanged. 4c W2 (no BOS, main validation): MoE L20 0.179 of the drop, attention L13 0.145, block L19 0.253, attention share 0.349 vs BOS 0.344 (paired diff +0.005 [-0.002, +0.013]).
- 2026-10-05T06:26Z [ext11-writer] Part C Qwen3 pass done (3 chunks, 176 s GPU; results/qwen3_writer_routing). L41E117 routed at the final position of 84 % of WinoGrande prompts and 86 % of the context-free local prompts (DLA there +0.08 vs +0.54 logits), 0 % of IOI, 11 % of CounterFact; in wikitext 7 % of tokens, 66 % of copulas, 59 % of degree adverbs, 77 % of copula/degree tokens followed by a WinoGrande trigger word. L44E069 / L42E115: broad experts (45 % / 40 % of wikitext tokens), 94-95 % before CounterFact place names, 100 % at ' in' + place; DLA largest on place relations (E069 +1.08). Mixtral pass queued.
- 2026-10-05T06:43:41Z [ext12-complete] 4c W6 (Mixtral no BOS, WinoGrande 776-pair set, main): two-stage selection L20 -> L20E000 again (val rescue +1.12 [1.02, 1.23], Spec +0.95 [0.84, 1.06], equal-norm Spec +0.154 [0.130, 0.178]; BOS: +1.11 / +0.94 / +0.160), pattern A, re-selected on rep; joint top-3 L20E000, L19E006, L21E006 as with BOS. 4b (Qwen3, W2 only so far): on the 282 identical twins the option swap's attention share equals the role swap's (0.306 vs 0.304, paired diff -0.002 [-0.015, +0.009]): the Phase-3 gap (0.32 vs 0.16) was an item confound (name items). Joint / direct pending.
- 2026-10-05T06:52Z [ext11-writer] Parts A and C DONE (GPU 8.0 min: Qwen3 176 s, Mixtral BOS 303 s). Section draft results/sections/ext11_writer.md (scripts/ext11_writer_text.py), numbers results/ext11_writer_summary.json keys A, C, tables results/tables/ext11_{A,C}_*, figures results/figures/ext11_A_*. Direct share (validation, sum DLA / sum single-patch rescue where routed): Qwen3 L41E117 1.04 [0.99, 1.10], L42E115 0.96 [0.88, 1.06], L44E069 1.32 [1.20, 1.43]; Mixtral L20E000 0.56 [0.52, 0.62], L19E002 0.71, L21E001 0.87, L18E001 0.54; share rises with depth (crossover Qwen3 L41/L42, Mixtral WG L22). Routing is local (L41E117 at 86 % of context-free local prompts, 66 % of wikitext copulas), the write is contextual (DLA +0.58 full vs +0.09 local). Part B (vocabulary projections) scripted (scripts/ext11_writer_vocab.py, ..._vocab_analyze.py), waiting for the ext9 engine (E4c).
- 2026-10-05T06:58:29Z [ext9-knockout] ENGINE READY (ext9): moetrace/engine.py (md5 0f236b89) = E4a PrefillSpec.route_mask=((layer, expert), ...) + route_mask_pos "all"|"final" + route_mask_mode "reroute"|"zero" (expert knockout on prefill rows; recorded routing = masked routing; spawns on masked parents raise), E4b multi steps (layer, "attn_head", heads) / (layer, "heads_experts", (heads, experts)) as first and later steps in both directions (one-head step == attn_head kind bit for bit), E4c DiagSpec.contrib_final_vectors=(layers) -> extra["diag"]["contrib_final_vectors"][l] fp32 [B, k, H] + ["moe_out_final_fp32"][l]. Regression after the merge: verify_olmoe (23 fields) / verify_ext5_engine (225) / verify_ext8_engine (496) identical to *_before_ext9.json in every result field (scripts/ext9_regress_compare.py; only the GPU peak-memory fields of verify_ext8 differ by <1 MB, which is run-to-run nondeterministic with an unchanged engine: two 2026-10-04 runs with byte-identical code gave 2.010271 vs 2.010057 GB). OLMoE vs HF hooks (dev smoke): route masks |dDelta| mean 0.079 (baseline 0.063), all invariants 1.0; mixed head/expert steps vs HF mean 0.071, effect r 0.9993. API: logs/ext9_engine_api.md; full verification -> results/verify_ext9_engine_olmoe.json (queued).
- 2026-10-05T07:00Z [ext11-writer] after the ext9 engine (md5 0f236b89): launched scripts/ext11_chain_vocab.sh (logs/ext11_chain_vocab.log), Part B vocabulary projections, one prefill pass per model via gpu_queue (results/{qwen3,mixtral_bos}_writer_vocab)
- 2026-10-05T07:05Z [ext10-circuit] Step 1 Qwen3 done (cf_qwen3 3 passes, wino_qwen3 2 passes; peak 17-19 GB at 203-233k spawn rows); Mixtral running. First numbers (validation, rescue / drop): CounterFact STR top head L40H13 +0.192 [0.169, 0.216] (z +28.6; = the F2 GN mover, GN 0.171), then L40H15, L40H14, L43H11; WinoGrande STR L46H24 +0.101 vs L46H25 -0.105 (cancelling pair, layer not scanned in W5), L41H27 +0.065, W5 heads L38H18 / L38H21 / L38H16(-) recovered (row-level r 0.64 vs W5 rows, median |diff| 0.125 = 1 bf16 step). Sum of head DLA = ext8 attention DLA (ratio 0.999 / 1.03). Step-2 smoke (Qwen3, 4 rows per task, 2 passes) queued with the ext9 engine.
- 2026-10-05T07:11:33Z [ext9-knockout] E4 full verification on the merged engine: results/verify_ext9_engine_olmoe.json (route masks vs masked HF router mean |dDelta| 0.079 vs unmasked baseline 0.063, effect r 0.95-0.98, all invariants 1.0; head steps exact identities, mixed head/expert configurations vs HF mean 0.079, effect r 0.9992; contrib vectors = fp32 MoE output to 8e-8). Knockout chain scripts/ext9_chain.sh running (logs/ext9_chain.log).
- 2026-10-05T07:12:32Z [ext12-complete] 4a Qwen3 DONE (results/wino_qwen3_str_addback_rep, results/qwen3_str_addback_fold_rep; 14 shared passes): WinoGrande rep_validation ceiling 0.833 [0.815, 0.850] (main 0.843), greedy k80 12 [10, 14] (main 10), oracle 48 (48), random 320 (320), AUC log k oracle 0.581 / DLA 0.629 (main 0.591 / 0.647), greedy - static oracle at k=10 +0.104 [0.090, 0.117] (main +0.124), DLA - oracle AUC +0.048 (main +0.057); CounterFact fold swap ceiling 0.524 [0.494, 0.555] (main 0.531), k80 oracle / greedy 7 / 5 (6 / 5), DLA - oracle AUC +0.033 (+0.034), greedy - oracle r(10) +0.056 (+0.057); every difference CI contains 0. 4b Qwen3 complete: on 282 identical twins role vs option attention share 0.304 vs 0.306 (diff -0.002 [-0.015, +0.009]), A_dir 0.181 vs 0.183, all-MoE M 0.776 vs 0.778. Structural reason: for every role item the role-swapped corrupted prompt IS the option-swapped corrupted prompt with the two names exchanged (text check 512/512), so W7 on name items is the option swap up to a renaming; the Phase-3 role/option gap (0.32 vs 0.16) is the name-vs-object item difference (names stratum of the 776 set: option share 0.30).
- 2026-10-05T07:20Z [ext10-circuit] Step-2 smoke OK (results/qwen3_circuit_smoke, Qwen3, 4 rows per task, 2 passes, ext9 engine): all heads at all layers vs clean Delta |dev| max 0.31 (mean 0.00; o_proj bf16 rounding), all heads of one layer vs attn_layer median 0, max 0.375, r 0.995-0.999; greedy update logic and analysis tested. Launched scripts/ext10_chain2.sh (logs/ext10_chain2.log): IOI (i) S2->IO Qwen3 step 1 (attention-pole reference), then step 2 Qwen3 (CounterFact + WinoGrande + IOI rows in every pass, budget 100k rows), then step 2 Mixtral (CounterFact + WinoGrande), 5 passes per gpu_queue job; then analyses + section.
- 2026-10-05T07:31Z [ext10-circuit] Step 1 COMPLETE for the four main runs (GPU ~17 min: Qwen3 CF 3 passes / WG 2, Mixtral CF 4 / WG 3). Single-head rescue / drop, top head: Qwen3 CF L40H13 +0.19 [0.17, 0.22] (F2 GN mover), Mixtral CF L18H4 +0.15 [0.13, 0.18] and L24H22 +0.15 (F2 GN heads), Qwen3 WG L46H24 +0.10 (with L46H25 -0.10), Mixtral WG L25H9 +0.07 and L22H20 +0.07 (W5 heads all >= 2 SD); Z8 detects 12-18 positive / 5-12 negative heads per run; best single head vs best single expert per row (median) CF 0.19 / 0.19 (Qwen3), 0.21 / 0.12 (Mixtral), WG 0.15 / 0.20, 0.11 / 0.19; head DLA vs single-head patch: population r 0.96 / 0.92 / 0.87 / 0.79, top-1 agreement 0.71 / 0.44 / 0.41 / 0.47; sum of head DLA = ext8 attention DLA (ratio 0.999-1.03). Tables results/tables/ext10_heads_*, numbers results/ext10_circuit_summary.json (step1).
- 2026-10-05T07:43Z [ext10-circuit] chain2 restarted before any of its GPU work ran (it was waiting for the lock): step-2 jobs now carry 10 passes each (fewer lock waits under 4-agent contention; Qwen3 ~9 min, Mixtral ~17 min per job). logs/ext10_chain2.log.
- 2026-10-05T07:41:13Z [ext12-complete] Mixtral add-back group running (3 tasks share each pass: ~60k spawn rows; pass 0 78.6k incl. forced A0 rows, peak 19.4 GB, allocator 'expandable_segments ... OOM' warnings but passes complete; pass ~95-108 s). Engine: ext9 merge at 06:58Z; my jobs before that (4c sweep/expert, Qwen3 4b sweep/joint, Qwen3 add-back jobs 1-2) ran on the ext8 engine, later ones on the ext9 engine (regression identical per ext9).
- 2026-10-05T07:48:52Z [ext12-complete] 4b Mixtral BOS W2 on the 139 identical twins: attention share role 0.406 vs option 0.414 (paired diff -0.008 [-0.014, -0.001]); renaming identity 256/256; per-case agreement of the two corruptions r 0.96 (MoE) / 0.90 (attention), drops r 0.97. Same conclusion as Qwen3: on identical (name) items the role and option swaps give the same decomposition.
- 2026-10-05T07:54Z [ext11-writer] DONE (Parts A, B, C). Section results/sections/ext11_writer.md (scripts/ext11_writer_text.py), numbers results/ext11_writer_summary.json (keys A, C, B), tables results/tables/ext11_{A,B,C}_*, figures results/figures/ext11_A_*, runs results/{qwen3,mixtral_bos}_writer_{routing,vocab}. GPU 12.0 min total (C 8.0, B 4.0). Part B: L41E117 delta_e ranks the right trigger at median 98 of 151,936 (top-100 in 50 %), L44E069 5,758, L42E115 1,287; Mixtral L20E000 c_e at median 10 of 32,000 (top-10 in 51 %), L21E001 c_e 7; single-expert exact-norm direct effect = 0.996-0.999 x frozen DLA (mean |diff| <= 0.013 logits); delta DLA reproduces ext8's DLA (r >= 0.992). E4c verification (results/verify_ext9_engine_olmoe.json contrib_final_vectors): sum vs MoE 6e-08, vs HF median rel 0.022.
- 2026-10-05T08:07Z [ext10-circuit] IOI (i) S2->IO Qwen3 step 1 done (results/ioi_qwen3_s2io_circuit, 256 validation directed cases, 2 passes): top single heads L42H11 +0.178 [0.171, 0.184] of the drop (W5 S2 reader), L43H24 +0.100, L40H2 +0.071, L42H10 +0.069 (name mover), negative L44H15 -0.122, L47H29 -0.088; 29 positive / 14 negative heads >= 2 SD; best single expert by DLA only 0.015 of the drop per row (no single-expert patch table for IOI). Qwen3 step 2 (CF + WG + IOI rows per pass) waiting for the GPU lock.
- 2026-10-05T08:38Z [ext10-circuit] Qwen3 step 2: 10 of 20 greedy passes done (results/qwen3_circuit; ~50-65 s per pass, peak 12.5 GB at 100k rows). Preliminary (validation, population r = rescue / drop): mixed heads+experts greedy r(10) CounterFact 0.88 / WinoGrande 0.80 / IOI 0.78 vs ext8 expert-only greedy r(10) 0.52 / 0.68 (all-MoE ceiling 0.53 / 0.86); 80 % of the drop at k = 8 / 10 / 11. Static mixed DLA ordering reaches 80 % at k = 12 / 24 / 16 (oracle 16 / 48 / 16). In-pass sanity: all heads at all layers / clean Delta ratio 0.999-1.006 (row max |dev| 1.9-2.6 logits, median 0.125 = bf16 batch noise, same as all-attention 1.5), all heads of a layer vs attn_layer r 0.996-0.999.
- 2026-10-05T08:54:50Z [ext12-complete] 4a / 4c add-back COMPLETE (Mixtral group 15 shared passes: results/wino_mixtral_bos_str_addback_rep, results/mixtral_bos_str_addback_fold_rep, results/wino_mixtral_nobos_str_addback). Mixtral WinoGrande rep_validation ceiling 0.765 [0.744, 0.784] (main 0.787), k80 oracle / greedy / random 8 / 7 / 48 (8 / 7 / 48), DLA - oracle AUC -0.023 (-0.027); Mixtral CounterFact fold swap ceiling 0.435 [0.397, 0.470] (0.409), k80 5 / 4 / 64 (5 / 4 / 64), greedy - oracle r(10) +0.089 (+0.078); all independent-sample differences to Phase 3 contain 0. No BOS vs BOS (paired, identical pairs): ceiling 0.795 vs 0.787 (+0.008 [+0.002, +0.014]), greedy k80 7 vs 7, oracle AUC +0.005. Tables results/tables/ext12_4a_*.
- 2026-10-05T09:10Z [ext10-circuit] Qwen3 step 2 COMPLETE (results/qwen3_circuit, 19 passes, ~19 GPU-min; CF + WG + IOI rows in every pass). Validation, population r(k) = rescue / drop, mixed heads+experts greedy: CounterFact r(20) 0.97 [0.95, 1.00] (k for 50/80/90 % of the drop 3/8/12; experts alone cap at the all-MoE ceiling 0.53, ext8 greedy r(15) 0.55), WinoGrande 0.93 [0.91, 0.96] (4/10/17; all-MoE 0.86, ext8 0.72), IOI 0.94 [0.93, 0.96] (5/11/16; all-MoE -0.27); head-only greedy r(20) 0.86 / 0.58 / 0.94. Heads among the first 20 mixed picks 10.4 / 7.7 / 19.0; first picks L40H13/L40H15/L40H14 (CF), L41E117/L46H24/L43E081 (WG), L42H11/L43H24/L42H10 (IOI). Answer restored at k = 20 in 0.94 / 0.96 / 1.00 of cases. Mixtral step 2 queued.
- 2026-10-05T10:05:09Z [ext12-complete] 4b both models complete (direct split / all-MoE on the role items): Qwen3 A_dir role 0.181 vs option 0.183, M 0.776 vs 0.778; Mixtral A_dir 0.411 vs 0.410, M 0.668 vs 0.669 (all paired diffs <= 0.003). 4c W4 (no BOS vs BOS, identical main validation pairs): all-MoE M 0.795 vs 0.788 (+0.007 [+0.001, +0.013]), direct-path attention 0.288 vs 0.288 (-0.001 [-0.007, +0.006]). Only the sink-flag pass is left.
## 2026-10-05T10:25Z [ext10-circuit] Direction 10 COMPLETE (Step 1 + Step 2; head + expert add-back to full repair at the final position)
- Runs: step 1 results/{qwen3_str,mixtral_bos_str,wino_qwen3_str,wino_mixtral_bos_str,ioi_qwen3_s2io}_circuit (single heads at every (layer, head) + attn_layer refs + head / expert DLA); step 2 results/{qwen3,mixtral}_circuit (19 passes each; mixed greedy over top-32 heads U ext8 expert pool, head-only greedy, static mixed oracle / DLA orderings to k = 128, in-pass ceilings + sanity rows). GPU ~79 min (all ext10 queue jobs incl. smokes).
- Mixed heads+experts greedy, validation, r(20) of the drop: Qwen3 CF 0.97 [0.95, 1.00], Mixtral CF 1.00 [0.98, 1.03], Qwen3 WG 0.93 [0.91, 0.96], Mixtral WG 0.94 [0.93, 0.95], Qwen3 IOI 0.94 [0.93, 0.96]; k for 50/80/90 % of the drop 3/8/12, 4/9/13, 4/10/17, 4/10/16, IOI 5/11/16 (experts alone: ext8 greedy r(15) 0.55 / 0.56 / 0.72 / 0.79, all-MoE ceilings 0.53 / 0.41 / 0.86 / 0.79; heads alone r(20) 0.86 / 0.87 / 0.58 / 0.65 / 0.94). Answer restored at k = 20 in 0.94 / 0.99 / 0.96 / 1.00 / 1.00 of cases. Heads among the first 10 picks 6.2 / 6.4 / 3.6 / 2.8 / 9.9 (CF starts with mover heads L40H13 / L18H4 / L24H22, WG with the W6 experts L41E117 / L20E000 + L19E006, IOI heads only L42H11 / L43H24 / L42H10). AUC log k (1..20) greedy / static mixed oracle / static mixed DLA 0.64/0.57/0.57, 0.61/0.53/0.52, 0.59/0.50/0.50, 0.58/0.54/0.49.
- Section results/sections/ext10_circuit.md (scripts/ext10_circuit_text.py), tables results/tables/ext10_{heads,circuit}_*, figures results/figures/ext10_{heads,circuit}_*, numbers results/ext10_circuit_summary.json (step1, step2, step2_runs). Not done: Mixtral IOI (budget).
## 2026-10-05T10:37:07Z [ext12-complete] DONE (Phase 4 item 4 / Direction 12: completeness checks)
- Section results/sections/ext12_complete.md (scripts/ext12_complete_text.py from results/ext12_complete_summary.json, scripts/ext12_analyze.py); tables results/tables/ext12_*; figures results/figures/ext12_{4a_curves,4b_role_vs_option,4c_w2_nobos_vs_bos}. GPU ≈ 70 min in 19 ext12 jobs (add-back 41, 4c inputs 15, 4b 10, smoke 3).
- 4a: add-back replicates on the WinoGrande replication split and the CounterFact fold swap (ceilings Qwen3 0.833 / 0.524, Mixtral 0.765 / 0.435 vs Phase 3 0.843 / 0.531 / 0.787 / 0.409, all difference CIs contain 0; greedy k80 12 / 5 / 7 / 4 vs 10 / 5 / 7 / 4; DLA vs oracle, greedy > static, CF overshoot, greedy's first picks all as in Phase 3; layer-first < pop except Mixtral CF fold swap, tied).
- 4b: Phase-3 role-vs-option gap withdrawn: on identical twins attention share role vs option Qwen3 0.304 vs 0.306 (diff -0.002 [-0.015, +0.009]), Mixtral 0.406 vs 0.414 (-0.008 [-0.014, -0.001]); A_dir and M identical to <= 0.003. The role-swapped prompt equals the option-swapped prompt with the two names exchanged (all items), so W7 on name items is a renamed option swap.
- 4c: Mixtral without BOS on WinoGrande = BOS: L20E000 selected again (Spec +0.95 [0.84, 1.06], equal-norm +0.154), replicated; attention share 0.349 vs 0.344, direct-path attention 0.288 vs 0.288, all-MoE M 0.795 vs 0.788, add-back curves within 0.01; sink state at the final token in 2 / 1024 prompts (CounterFact: 63 / 256); L19E006 routed in 256/256 and positively specific (+0.86).
- 2026-10-05T10:37:12Z [ext12-complete] correction to the DONE line: GPU split = add-back 41, 4c inputs 17, 4b 10, smoke 3 min (total ≈ 70).
## 2026-10-05T10:38:43Z [ext9-knockout] DONE (Item 1 / Direction 9: expert knockout; engine E4)
- Engine E4 merged 06:58Z (ENGINE READY line above); results/verify_ext9_engine_olmoe.json; regression identical in every result field (scripts/ext9_regress_compare.py; ext8's peak-memory fields nondeterministic).
- Knockout (route mask, all positions, reroute; clean prompts; F = fraction of the clean margin lost, full scope): Qwen3 L41E117 WG +0.033 [0.028, 0.037] / CF -0.001; L44E069 CF +0.033 [0.026, 0.039] / WG +0.001; L42E115 CF +0.024 / WG -0.001; Mixtral BOS L20E000 WG +0.036 [0.033, 0.040] / CF -0.001; L18E001 CF +0.015; L19E002 / L21E001 CF +0.004 (barely necessary). Rank among same-layer experts on the own task: Qwen3 1/17 (all three targets), Mixtral L20E000 1/8, L18E001 1/8, L19E002 2/8, L21E001 3/8. Dissociation contrast L41E117 vs L44E069 +0.065 [0.057, 0.073]; L20E000 vs L21E001 +0.041 [0.036, 0.047]; top-10 sets +0.296 (Qwen3) / +0.133 (Mixtral).
- Population top-10 sets: Qwen3 WG 0.148 (pair acc 0.997 -> 0.944) / CF 0.144 on the own task, cross-task <= 0.004, frequency-matched random 10-sets ~0; Mixtral WG top-10 0.154 / CF top-10 0.038 (CF top-10 contains WG experts L19E006, L22E005 and costs WG 0.047). Wikitext NLL change single experts <= 0.008 nats/token; sets up to 0.065 (Mixtral WG top-10).
- Sufficiency vs necessity: knockout dDelta = 0.04-0.25 of the STR patch rescue in logits; zero mode ~ reroute; final-position-only knockout reproduces 0.91-0.96 of the all-position effect; damage confined to prompts whose final position routes to the expert. Noise floor (null, baseline in other passes): Qwen3 WG +0.008 / CF -0.003, Mixtral +0.001 / +0.000.
- Section results/sections/ext9_knockout.md (scripts/ext9_knockout_text.py), numbers results/ext9_knockout_summary.json, tables results/tables/ext9_knockout_*, figures results/figures/ext9_knockout_*; runs results/qwen3_knockout (70 MB), results/mixtral_bos_knockout (34 MB), smoke results/olmoe_knockout_smoke (testing only). GPU 105 min (engine 9, knockout 96: Qwen3 38, Mixtral 58).
- 2026-10-05T10:38Z [coordinator] Reviewed ext10-circuit, ext11-writer, ext12-complete reports and sections (spot checks vs summary JSONs OK). Direction 12 4b overturns the Phase-3 reading "role swap moves the balance towards attention": on identical name items role = option swap (Qwen3 0.304 vs 0.306); revised moetrace/ext7_controls.py reading/caveat text (section regenerated, only those lines changed), results/sections/ext7_synthesis.md, CLAUDE.md. Waiting for ext9-knockout.
- 2026-10-05T10:44Z [coordinator] Phase 4 COMPLETE. Reviewed ext9-knockout (engine E4 + knockout), ext10-circuit, ext11-writer, ext12-complete; added scripts/ext9_synthesis_selfrepair.py (knockout vs direct write on the same prompts: Qwen3 / Mixtral L20E000 lose 0.30-0.47 of the direct write, Mixtral L21E001 / L19E002 0.05-0.19; indirect L18E001 not compensated); wrote results/sections/ext9_synthesis.md; build_extensions_report.py SECTIONS 9-12; EXTENSIONS_REPORT.md rebuilt; CLAUDE.md, README.md, RESEARCH_PLAN.md updated. GPU ≈ 4.4 h. NOT committed.
- 2026-10-06T04:33Z [coordinator] Post-Phase-4 additions: simplified add-back / deletion figures (scripts/ext8_plot_simple.py → results/figures/ext8_a{1,3}_curves_simple.png; greedy/oracle/random and oracle/random), WinoGrande vs CounterFact final-position routing overlap (scripts/ext7_wg_cf_routing_overlap.py → results/tables/ext7_wg_cf_routing_overlap.md: cross-task shared-expert fraction Qwen3 0.10-0.15 vs within-task 0.36-0.59, chance 0.06; Mixtral 0.25-0.34 vs 0.40-0.67, chance 0.25), team brief docs/team_brief_winogrande_str.md. Committing Phase 4.
- 2026-10-11T02:05Z [coordinator] Phase 5 started (RESEARCH_PLAN.md "Phase 5" + decisions). Built attribute -> entity WinoGrande pairs (moetrace/ext13_wino_ref.py, scripts/ext13_build.py -> data/wino_ref/): F2 main Qwen3 797 (names 459) / Mixtral BOS 405 (213), connective stratum 43 / 21; F1 main 10,236 / 4,883; association probes attached. Installed nltk 3.9.1 (+ WordNet data in ~/nltk_data) and lemminflect into .venv for the verb swaps. Verb-swap candidates (scripts/ext13_verbs.py suggest): only ~128 loosely interpersonal name items (26 attr2ent, 102 ent2attr), many not genuinely "X verb Y" -> design question to the user. GPU scan (scripts/ext13_scan.py) BLOCKED: a user vLLM server (Qwen3-8B, PID 2641888, gpu-memory-utilization 0.90) holds ~20 GB of the A10G; not touched.
- 2026-10-11 02:16 UTC [phase5] User authorised stopping their vLLM server permanently (no restart). Stopped Qwen3-8B vLLM (wrapper 2641883, server 2641888, EngineCore 2641999; restart supervisor run_aris.sh was not running). GPU 0 MiB used. Verb-swap decision: option 2 (curated seed templates x IOI name pairs, semi-synthetic); same-token-count = flag only.
- 2026-10-11T02:30Z [phase5] Qwen3 competence scan done (scripts/ext13_scan.py, results/wino_ref_qwen3, 5 min GPU): F2 main 797 -> margin 182 (names 34 / objects 148; names correct-both 17 %, margin 7 %: the base model mostly prefers the first-mentioned name), balanced 178, hard 136, associative 4; F1 sample 3,000 main -> margin 410 (names 143 / objects 267), balanced 398. Probe: names carry no trigger signal (|trigger effect| 0.15 vs first-listed bias 0.6-0.8), objects weak (17-21 % right by >= 0.5). Verb swaps (option 2) built: moetrace/ext13_templates.py, scripts/ext13_verbs.py seeds|expand; 550 interpersonal name twins -> 205 eligible under both tokenizers -> 68 curated seeds (55 ent2attr role verbs, 13 attr2ent, 11 of them comparatives) in data/wino_ref/verb_templates.json, manual review of one filled example per seed x variant (5 edits revised); x 48 IOI name pairs (same-gender, single-token in both models) x {orig, neutral, unrelated} = 7,920 + 1,872 pairs per model, all pass the builders. Verb scans queued (scripts/ext13_verbs_chain.sh).
- 2026-10-11T02:59Z [phase5] CORRECTION (raised by the user): F2 'natural truncation' cuts the sentence at the blank and drops everything after it; in 69 % of Qwen3 F2 main pairs (551/797; names 94 %, objects 35 %) the words after the blank decide the answer (e.g. 'Natalie was more tired than Betty because _ had been running on the treadmill all day'), so those prompts are underdetermined. With the blank at the sentence end (complete information) names and objects pass the margin equally (Qwen3 0.44 / 0.51, Mixtral 0.50 / 0.50); with words after the blank 0.05 / 0.31. The earlier reading 'names fail, the model prefers the first-mentioned name' is WITHDRAWN (truncation artefact). Audit: F1 unaffected (10,682/10,682 prompts contain the full sentence); Phase 3/4 WinoGrande pairs unaffected (prompt + trigger = original sentence for 4,514/4,514); association probe unaffected (context-free); verb swaps: the 55 ent2attr seeds unaffected, all 13 attr2ent seeds affected (F2 builder) -> verbswap_attr2ent_* and its scan rows are void. Proposed fix pending the user: 'restate' format (blank -> 'one of them', then 'The one who <post-blank predicate> was' -> entity), F2 kept only for blank-at-end pairs.
- 2026-10-11T03:15Z [phase5] User decisions: F2 primary = F2R (restate: blank -> 'one of them', words after the blank restated, entity last), F2E (F2 pairs with the blank at the sentence end) run alongside as comparison; F1 comparison; start with F1. Built F2R (moetrace/ext13_wino_ref.restate_prompts, rule R7; manual sample review fixed tense, PP blanks, plural blanks): Qwen3 main 405 (names 371), Mixtral 181 (160). Completeness audit of every Phase-5 item written to RESEARCH_PLAN.md ('Phase 5 revision'): only F2 (cut) and the 13 attr2ent verb seeds were affected; attr2ent verb pairs rebuilt as F2R (old files data/wino_ref/void_F2cut/, scans renamed VOID_F2cut_*). Full F1 scan Qwen3: balanced 1,397 (names 520); case sets data/wino_ref/case_sets_F1_qwen3.json (128/128 + rep 128/128); mention/blank positions added (scripts/ext13_positions.py). Verb swaps entity -> attribute (valid direction): margin orig / neutral / unrelated = Qwen3 1,025 / 715 / 119 of 2,640 (mean drop 4.97 / 4.25 / 0.22), Mixtral 858 / 542 / 46 (4.71 / 3.91 / 0.00): unrelated verbs collapse the effect, i.e. the models read the verb. GPU chains: scripts/ext13_p1_chain.sh (F2R + verb attr2ent scans, Qwen3 F1 W2/W4/DLA/direct/W6/W5/W3), scripts/ext13_p1_chain_mixtral.sh (Mixtral F1 case sets + same analyses).
- 2026-10-11T05:05Z [phase5-review] Reviewed the Phase 5 plan and code against the team meeting notes (second session; no code or data changed, no GPU). Appended RESEARCH_PLAN.md 'Phase 5 review' (coverage table, 10 setup issues) and 'P5-8 copy vs generate control' (user request). Key issues: F2R balanced only 38 / 16 pairs and verb attr2ent 16 / 8 -> propose F1 primary + F1 on the verb templates (660/660 test fills pass); F1 names Qwen3 50/128 vs Mixtral 6/128 (stratify); prelim. identical-item direction effect (F1 vs option swap attention share 0.70 vs 0.21 Qwen3, 0.51 vs 0.34 Mixtral). P5-8 prefix 'Of X and Y, one ... and the other ...' passes 440/440 under both tokenizers.
- 2026-10-11T05:50Z [phase5-review] User decision: full Phase 3/4 output set for every Phase-5 task (RESEARCH_PLAN.md 'Phase 5 task list and output standard'). Re-checked information completeness (natural-sentence pairs: only '.' after the blank, prompt = sentence up to the blank 514/514 + 288/288; fill-in-the-blank 10,682/10,682 + 5,070/5,070). Probe check: Mixtral probe SD 0.43 vs Qwen3 0.94 on the same 2,739 pairs, r 0.18-0.23 between models -> validate probe before the 'both neutral' main set. Execution owner (this session vs the session that built Phase 5) pending the user; nothing launched.
- 2026-10-11T05:57Z [coordinator] Phase 5 execution handed to this session by the user (the other Phase-5 session will not be answered). Plan RESEARCH_PLAN.md 'Phase 5 execution plan': 12 conditions x 2 models, full Phase-3/4 output set, agents p5-data, p5-addback, p5-circuit, p5-expert; est. 25-30 GPU-h. Launching agents.
- 2026-10-11T06:01:58Z [p5-circuit] started: generalising ext10 (moetrace/ext13ci.py, scripts/ext13ci_*); smoke on results/wino_ref_F1_qwen3 next, then chains waiting for [p5-data] BASE READY lines. Status logs/agent_status_p5-circuit.md.
- 2026-10-11T06:02:11Z [p5-addback] started (agent p5-addback: expert add-back / deletion curves for every Phase-5 condition; owns moetrace/ext13ab*.py, scripts/ext13ab_*, results/p5_*_ab/, ext13ab_* tables/figures, section ext13_addback.md).
- 2026-10-11T06:10Z [p5-data] Started (agent p5-data; spec RESEARCH_PLAN.md "Phase 5 execution plan"). PRE-REGISTERED probe rule (written before any v2 outcome): v1 = "Word: X. Which fits better, A or B? Answer:( the)"; v2 = 'Fill in the blank: Between the A and the B, the _ goes with "X".\nAnswer: the' (names: 'Between A and B, _ goes with "X".\nAnswer:'); per trigger, probe = mean over both candidate orders of logit(own-twin answer side) as Delta = logit(ans_a) - logit(ans_b); entity ids resolved on the probe prompt. A probe RESPONDS in a model if >= 10 % of the trigger probes (probe_a and probe_b of every margin pair, unique twins, valid formats F1 / F2E / F2R pooled) have |probe| >= 1. R = responding probes (if none responds: R = {v1, v2}, flagged). Per pair: neutral = |probe| < 1 for both triggers under every probe in R; reverse = some trigger points to the other candidate by >= 1 under some probe in R (probe_a <= -1 or probe_b >= +1); associative = not reverse and both triggers point to their own answers by >= 1 (each under some probe in R); one-sided = the rest (exactly one does). Main sets of f1 / f2e = margin & content swap & neutral. Rule fixed; outcomes not yet seen.
- 2026-10-11T06:14:37Z [p5-addback] Smoke OK (1 queued job, 5 GPU-min): scripts/ext13ab_run.py on results/wino_ref_F1_{qwen3,mixtral_bos} (16+16 directed cases, greedy 3/2 steps) -> results/p5_F1pre_{qwen3,mixtral_bos}_ab_smoke; analysis (scripts/ext13ab_analyze.py) reproduces the Phase-3 references exactly (WG ceiling 0.843 / 0.787, greedy k80 10 / 7; CF 0.531 / 0.409, 5 / 4). Pre-neutral F1 hint: Qwen3 all-MoE ceiling ~0 (-0.11, 8 pairs; direct MoE share negative), so k80-of-ceiling is reported as n/a when M <= 0.1 and k80 of each curve's own maximum is added. Detached chains scripts/ext13ab_chain.sh qwen3|mixtral started (wait for '[p5-data] BASE READY <cond>/<proto>' + p5_conditions.json status.base; Qwen3 budget 45k / 25 passes / 3 tasks per job, Mixtral 50k / 13 passes / 2 tasks; analysis + figures refreshed after every job). Log logs/ext13ab_chain.log.
- 2026-10-11T06:16:35Z [p5-circuit] smoke OK (results/p5_F1pre_qwen3_ci_smoke + results/p5_qwen3_ci_smoke/gsmoke; Qwen3, pre-neutral F1 run wino_ref_F1_qwen3, 6 rows; step 1 1 pass 61 s, peak 3.8 GB; step 2 2 passes): in-pass sanity all heads at all layers / clean Delta 1.017 (max |dev| 0.25), all heads of a layer vs attn_layer median |ddelta| 0.125, max 0.50, r 0.993; attention rows sum to 1 (+-4e-4); analysis / figures / section writer tested (scripts/ext13ci_analyze.py, ext13ci_text.py). Next: detached chains scripts/ext13ci_chain.py qwen3|mixtral_bos waiting for [p5-data] BASE READY lines.
- 2026-10-11T06:17:22Z [p5-circuit] chains launched (detached): scripts/ext13ci_chain.py qwen3 / mixtral_bos (logs/ext13ci_chain_<proto>.log); they wait for '[p5-data] BASE READY <cond>/<proto>', run step 1 per condition (gpu_queue jobs ext13ci-s1-<cond>-<proto>, <= 6 / 4 passes per job) and step 2 per group g1 f1+dir_f1+dir_opt, g2 cp_*, g3 vt_*, g4 f2e (jobs ext13ci-s2-<group>-<proto>, <= 12 / 10 passes per job; groups split by row budget).
- 2026-10-11T06:19:14Z [p5-expert] Started (agent p5-expert: Direction-9 knockout + Direction-11 writer per Phase-5 condition). Code moetrace/ext13ko.py, moetrace/ext13wr.py, scripts/ext13ko_{run,analyze,status,progress_line,chain}.py|sh, scripts/ext13wr_analyze.py. Smoke OK on the pre-neutral F1 run (results/p5_qwen3_ko_smoke, p5_qwen3_wr_smoke; 4 pairs/split, 66 interventions, 3 passes, 2.9 GPU-min): knockout rows, null pass, self-repair DLA, writer pass (contrib_dla + contrib_final_vectors) and vocabulary projections all produced; analyses run. Plan for the real F1-size condition: ~20k rows / 5 passes Qwen3 (~6 min with the writer pass), Mixtral ~13 min. Detached chains scripts/ext13ko_chain.sh qwen3|mixtral_bos (logs/ext13ko_chain_<proto>.log) wait for '[p5-data] BASE READY <cond>/<proto>'; jobs <= 22 min via gpu_queue.
- 2026-10-11T06:27Z [p5-data] CASES READY f1/qwen3
- 2026-10-11T06:27Z [p5-data] CASES READY dir_f1/qwen3
- 2026-10-11T06:27Z [p5-data] CASES READY dir_opt/qwen3
- 2026-10-11T06:27Z [p5-data] CASES READY f2e/qwen3
- 2026-10-11T06:27Z [p5-data] CASES READY vt_e2a_orig/qwen3
- 2026-10-11T06:27Z [p5-data] CASES READY vt_e2a_neu/qwen3
- 2026-10-11T06:43Z [p5-data] CASES READY vt_a2e_orig/qwen3
- 2026-10-11T06:43Z [p5-data] CASES READY cp_vt_orig/qwen3
- 2026-10-11T06:43Z [p5-data] CASES READY cp_vt_neu/qwen3
- 2026-10-11T06:43Z [p5-data] CASES READY cp_nat/qwen3
- 2026-10-11T07:05Z [p5-data] CASES READY f1/mixtral_bos
- 2026-10-11T07:05Z [p5-data] CASES READY dir_f1/mixtral_bos
- 2026-10-11T07:05Z [p5-data] CASES READY dir_opt/mixtral_bos
- 2026-10-11T07:05Z [p5-data] CASES READY f2e/mixtral_bos
- 2026-10-11T07:05Z [p5-data] CASES READY vt_e2a_orig/mixtral_bos
- 2026-10-11T07:05Z [p5-data] CASES READY vt_e2a_neu/mixtral_bos
- 2026-10-11T07:20Z [p5-data] CASES READY cp_vt_orig/mixtral_bos
- 2026-10-11T07:20Z [p5-data] CASES READY cp_vt_neu/mixtral_bos
- 2026-10-11T07:20Z [p5-data] CASES READY cp_nat/mixtral_bos
- 2026-10-11T07:23Z [p5-data] Probe outcome (pre-registered rule): qwen3: share |probe|>=1 v1 0.230 / v2 0.227 (templates, random names: 0.072 / 0.093), r(v1,v2) 0.51, R = ['v1', 'v2']; margin pairs 1569 assoc/one-sided/reverse/neutral = 86/299/394/790 (names 0/57/133/407, objects 86/242/261/383). Conditions (disc/val pairs): f1 128/128 + rep 128/128 (val names 70 / objects 58; a/o/r/n 0/0/0/128); dir_f1 90/90 (val names 6 / objects 84; a/o/r/n 4/16/20/50); dir_opt 90/90 (val names 6 / objects 84; a/o/r/n 4/16/20/50); f2e 32/32 (val names 6 / objects 26; a/o/r/n 0/0/0/32); vt_e2a_orig 128/128 (val names 128 / objects 0; a/o/r/n 0/7/12/109; seeds 17); vt_e2a_neu 128/128 (val names 128 / objects 0; a/o/r/n 0/10/18/100; seeds 12); vt_a2e_orig 60/37 (val names 37 / objects 0; a/o/r/n 0/4/7/26; seeds 5); vt_a2e_neu 45/5 (val names 5 / objects 0; a/o/r/n 0/1/2/2; seeds 3) BEHAVIOUR ONLY; cp_vt_orig 128/116 (val names 116 / objects 0; a/o/r/n 0/12/14/90; seeds 8); cp_vt_neu 76/128 (val names 128 / objects 0; a/o/r/n 0/8/14/106; seeds 6); cp_nat 140/124 + rep 148/136 (val names 12 / objects 112; a/o/r/n 12/14/34/62). || mixtral_bos: share |probe|>=1 v1 0.020 / v2 0.373 (templates, random names: 0.008 / 0.056), r(v1,v2) 0.28, R = ['v2']; margin pairs 493 assoc/one-sided/reverse/neutral = 12/111/135/235 (names 1/3/3/39, objects 11/108/132/196). Conditions (disc/val pairs): f1 101/101 (val names 12 / objects 89; a/o/r/n 0/0/0/101); dir_f1 94/94 (val names 1 / objects 93; a/o/r/n 2/20/27/45); dir_opt 94/94 (val names 1 / objects 93; a/o/r/n 2/20/27/45); f2e 18/18 (val names 2 / objects 16; a/o/r/n 0/0/0/18); vt_e2a_orig 128/128 (val names 128 / objects 0; a/o/r/n 0/4/7/117; seeds 18); vt_e2a_neu 128/128 (val names 128 / objects 0; a/o/r/n 0/9/8/111; seeds 12); vt_a2e_orig 0/2 (val names 2 / objects 0; a/o/r/n 0/0/0/2; seeds 1) BEHAVIOUR ONLY; vt_a2e_neu 2/2 (val names 2 / objects 0; a/o/r/n 0/0/0/2; seeds 2) BEHAVIOUR ONLY; cp_vt_orig 128/128 (val names 128 / objects 0; a/o/r/n 0/8/2/118; seeds 7); cp_vt_neu 26/116 (val names 116 / objects 0; a/o/r/n 0/6/12/98; seeds 4); cp_nat 130/108 + rep 130/126 (val names 10 / objects 98; a/o/r/n 4/20/36/40). Tables results/tables/ext13base_probe*.md, ext13base_conditions.md.
- 2026-10-11T07:23Z [p5-data] CASES REVISED cp_vt_orig, cp_vt_neu, cp_nat (both models; files rewritten in place, no base run had started): twin A's answer is option 1 (X) in EVERY template and natural item, so attribute order 1 of the copy prefix 'Of X and Y, one .. t1 and the other .. t2' is always 'respectively'-congruent (X <-> t1 answers both twins without the sentence). Congruent pairs pass the margin far more often (cp_vt orig margin congruent / incongruent: Qwen3 0.43 / 0.10, Mixtral 0.67 / 0.12; unrelated verb Mixtral 0.43 / 0.00; cp_nat 0.90 / 0.63 and 0.98 / 0.57), so the margin filter had left the sets 86-96 % congruent (a binding-copy task, not 'copy available, decision needed'). Fix within the plan's 'both orders averaged': an item enters only if BOTH orders pass the margin -> exact counterbalancing (column congruent / stratum_congruent; analysis strata). New sizes (disc/val pairs): Qwen3 cp_vt_orig 128/116 (5/8 seeds), cp_vt_neu 76/128 (4/6 seeds), cp_nat 140/124 + rep 148/136 (420 twins); Mixtral cp_vt_orig 128/128 (7/7 seeds), cp_vt_neu 26/116 (3/4 seeds), cp_nat 130/108 + rep 130/126 (393 twins). COORDINATOR DECISION REQUESTED before the cp_* base runs start (after dir_opt in the queue, ~3 h): keep these sets, or change the prefix to one without a positional name <-> attribute mapping (e.g. 'Of the two, one was tired and the other was grateful.'), which would need a rebuild + rescan (~25 GPU-min).
- 2026-10-11T07:23Z [p5-data] Fill-in-the-blank on the verb templates (vt_a2e, task 5) mostly fails the margin: Qwen3 orig / neutral 3.7 % / 1.9 % (correct in both twins 0.27 / 0.22), Mixtral 0.1 % / 0.2 % (0.23 / 0.20) vs the same items entity -> attribute (vt_e2a) 39 % / 27 % and 33 % / 21 %. vt_a2e_orig Qwen3 runs with 60/37 pairs (8/5 seeds); vt_a2e_neu Qwen3 and both vt_a2e Mixtral are BEHAVIOUR ONLY (< 16 pairs in a split). Natural F1 names pass (Qwen3 balanced names 520): the IOI-name templates are much harder in this format. Memorisation (task 7, original names vs IOI names on the same seeds): no difference (Qwen3 orig margin 0.31 vs 0.38, unrelated 0.04 vs 0.05; Mixtral 0.31 vs 0.29, 0.03 vs 0.02).
- 2026-10-11T07:56Z [p5-data] BASE READY f1/qwen3
- 2026-10-11T08:15:15Z [p5-circuit] step 1 done f1/qwen3 (256 rows, 2 passes, 2.2 GPU-min); top heads L40H2 +0.257, L42H10 +0.212, L41H20 +0.134; Z8 +30/-26
- 2026-10-11T08:15:53Z [p5-addback] f1/qwen3 add-back COMPLETE (job ext13ab-qwen3-1, 14 GPU-min, 15 shared passes, peak 12.7 GB; results/p5_f1_qwen3_ab + p5_f1_qwen3_rep_ab). Validation: all-MoE ceiling M 0.236 [0.174, 0.295] (rep 0.170) vs Phase-3 option swap 0.843; MoE <= L-5 0.467 (> M); direct attention / MoE 1.20 / -0.20; oracle overshoot +0.28 (greedy r(15) 0.32 > M): subsets of experts restore more than all MoE outputs, late MoE writes oppose the answer. k80 of M greedy / oracle / random 2 / 5 / 384.
- 2026-10-11T08:21:17Z [p5-expert] KO+WR DONE f1/qwen3: f1/qwen3 knockout (384 eval pairs, pair acc 1.000, GPU 4.1 min): L37E032(selected) F +0.042 [+0.029, +0.055]; L41E117(wg) F -0.004 [-0.009, +0.002]; L44E069(cf) F +0.000 [-0.007, +0.007]; L42E115(cf) F -0.009 [-0.016, -0.002]; top-10 F +0.189 (sub +0.195 vs random +0.007, max +0.035); null -0.004; writer L37E032 D/drop +0.001, D/T 0.01; writer L41E117 D/drop +0.004, D/T 1.14; L37E032 delta median rank of r 74082; L41E117 delta median rank of r 57729
- 2026-10-11T08:47Z [p5-data] BASE READY f1/mixtral_bos
- 2026-10-11T08:55Z [p5-data] f1 base done both models (BASE READY f1/qwen3 07:56Z, f1/mixtral_bos 08:47Z). Validation (cluster bootstrap): attention share Qwen3 0.76 [0.73, 0.77] / Mixtral 0.56 [0.53, 0.59]; A_direct 1.20 / 1.01, M_direct -0.20 / -0.01; all-MoE M 0.24 / 0.23; MoE peak L37 0.137 / L20 0.128, attention peak L39 0.292 / L16 0.287. Experts: Qwen3 L37E032 Spec +0.47 [+0.39, +0.56], pattern A, equal-norm +0.17, replicated (rep Spec +0.45); Mixtral L20E001 pattern B (Spec -0.01); Phase-3 WinoGrande experts idle (L41E117 disc-active 1/256; L20E000 Spec -0.23). Top heads Qwen3 L42H10 +0.97 (0.92 of L42 attention), Mixtral L21H11 +0.31. Base chain (scripts/ext13_p5_chain_base.sh via ext13_p5_chain_resume.sh) continues detached in plan order (dir_f1, dir_opt, cp_nat, cp_vt_*, vt_e2a_*, vt_a2e_orig/qwen3, f2e); each analysis writes BASE READY, refreshes ext13base_* tables, behaviour tables and results/sections/ext13_base.md (narrative notes scripts/ext13_p5_notes.json).
- 2026-10-11T08:56:22Z [p5-expert] KO+WR DONE f1/mixtral_bos: f1/mixtral_bos knockout (101 eval pairs, pair acc 1.000, GPU 4.8 min): L20E001(selected) F +0.008 [-0.006, +0.022]; L20E000(wg) F +0.005 [-0.002, +0.012]; L19E002(cf) F +0.003 [-0.004, +0.010]; L21E001(cf) F +0.008 [+0.002, +0.015]; L18E001(cf) F +0.003 [-0.005, +0.011]; top-10 F +0.229 (sub +0.229 vs random -0.002, max +0.027); null +0.001; writer L20E001 D/drop +0.060, D/T 0.86; writer L20E000 D/drop +0.023, D/T 0.70; L20E001 delta median rank of r 1906; L20E000 delta median rank of r 3412
- 2026-10-11T09:21:11Z [p5-circuit] step 1 done f1/mixtral_bos (202 rows, 2 passes, 3.2 GPU-min); top heads L18H10 +0.092, L20H21 +0.083, L20H27 +0.081; Z8 +27/-24
- 2026-10-11T09:43Z [p5-data] CASES READY cp_nat/qwen3 (options prefix)
- 2026-10-11T09:43Z [p5-data] CASES READY cp_vt_orig/qwen3 (options prefix)
- 2026-10-11T09:43Z [p5-data] CASES READY cp_vt_neu/qwen3 (options prefix)
- 2026-10-11T09:43Z [p5-data] CASES READY cp_nat/mixtral_bos (options prefix)
- 2026-10-11T09:43Z [p5-data] CASES READY cp_vt_orig/mixtral_bos (options prefix)
- 2026-10-11T09:43Z [p5-data] CASES READY cp_vt_neu/mixtral_bos (options prefix)
- 2026-10-11T09:56Z [p5-data] BASE READY dir_f1/qwen3
- 2026-10-11T10:01:07Z [p5-circuit] step 1 done dir_f1/qwen3 (180 rows, 2 passes, 2.0 GPU-min); top heads L40H2 +0.210, L36H23 +0.108, L42H10 +0.101; Z8 +42/-30
- 2026-10-11T10:18:53Z [p5-expert] KO+WR DONE dir_f1/qwen3: dir_f1/qwen3 knockout (90 eval pairs, pair acc 1.000, GPU 3.1 min): L44E116(selected) F +0.021 [+0.007, +0.036]; L41E117(wg) F +0.001 [-0.008, +0.011]; L44E069(cf) F -0.001 [-0.012, +0.010]; L42E115(cf) F -0.006 [-0.018, +0.005]; top-10 F +0.182 (sub +0.182 vs random -0.022, max +0.017); null -0.012; writer L44E116 D/drop +0.110, D/T 2.25; L44E116 delta median rank of r 6096
- 2026-10-11T10:42Z [p5-data] BASE READY dir_f1/mixtral_bos
- 2026-10-11T10:47:57Z [p5-circuit] step 1 done dir_f1/mixtral_bos (188 rows, 2 passes, 3.2 GPU-min); top heads L20H27 +0.121, L21H11 +0.106, L12H21 +0.100; Z8 +20/-20
- 2026-10-11T10:56:15Z [p5-expert] KO+WR DONE dir_f1/mixtral_bos: dir_f1/mixtral_bos knockout (94 eval pairs, pair acc 1.000, GPU 4.5 min): L20E001(selected) F -0.005 [-0.021, +0.011]; L20E000(wg) F +0.002 [-0.004, +0.008]; L19E002(cf) F +0.001 [-0.005, +0.007]; L21E001(cf) F -0.001 [-0.011, +0.008]; L18E001(cf) F +0.000 [-0.007, +0.007]; top-10 F +0.243 (sub +0.243 vs random -0.027, max -0.001); null -0.007; writer L20E001 D/drop +0.082, D/T 0.84; writer L20E000 D/drop +0.019, D/T 0.48; L20E001 delta median rank of r 889; L20E000 delta median rank of r 43
- 2026-10-11T11:29Z [p5-data] BASE READY dir_opt/qwen3
- 2026-10-11T11:36:57Z [p5-expert] KO+WR DONE dir_opt/qwen3: dir_opt/qwen3 knockout (90 eval pairs, pair acc 1.000, GPU 2.8 min): L41E117(selected+wg) F +0.025 [+0.011, +0.041]; L44E069(cf) F -0.003 [-0.009, +0.004]; L42E115(cf) F +0.001 [-0.007, +0.008]; top-10 F +0.185 (sub +0.185 vs random -0.006, max +0.019); null +0.011; writer L41E117 D/drop +0.086, D/T 0.99; L41E117 delta median rank of r 2532; L41E117 delta median rank of r 2532
- 2026-10-11T11:38:20Z [p5-circuit] step 1 done dir_opt/qwen3 (180 rows, 2 passes, 1.8 GPU-min); top heads L46H24 +0.074, L41H27 +0.056, L38H18 +0.052; Z8 +21/-13
- 2026-10-11T12:18:24Z [p5-circuit] step 2 done qwen3/g1 (f1,dir_f1,dir_opt; 19 passes, 18.2 GPU-min); f1 r(20) 0.97, heads in first 10 8.1, k80 7; dir_f1 r(20) 0.87, heads in first 10 8.2, k80 13; dir_opt r(20) 0.88, heads in first 10 3.6, k80 13
- 2026-10-11T12:31Z [p5-data] BASE READY dir_opt/mixtral_bos
- 2026-10-11T12:35:31Z [p5-circuit] step 1 done dir_opt/mixtral_bos (188 rows, 2 passes, 3.1 GPU-min); top heads L25H9 +0.064, L22H20 +0.056, L19H13 +0.043; Z8 +21/-6
- 2026-10-11T13:07:05Z [p5-expert] KO+WR DONE dir_opt/mixtral_bos: dir_opt/mixtral_bos knockout (94 eval pairs, pair acc 1.000, GPU 4.5 min): L20E000(selected+wg) F +0.025 [+0.016, +0.034]; L19E002(cf) F -0.001 [-0.004, +0.002]; L21E001(cf) F +0.000 [-0.002, +0.003]; L18E001(cf) F -0.000 [-0.003, +0.003]; top-10 F +0.171 (sub +0.171 vs random -0.000, max +0.009); null -0.000; writer L20E000 D/drop +0.087, D/T 0.74; L20E000 delta median rank of r 114; L20E000 delta median rank of r 114
- 2026-10-11T13:45:06Z [p5-circuit] step 2 done mixtral_bos/g1 (f1,dir_f1,dir_opt; 19 passes, 29.3 GPU-min); f1 r(20) 1.03, heads in first 10 6.4, k80 8; dir_f1 r(20) 1.00, heads in first 10 5.9, k80 9; dir_opt r(20) 0.89, heads in first 10 2.6, k80 14
- 2026-10-11T13:49:17Z [p5-circuit] analysis / figures / section complete for g1 (f1, dir_f1, dir_opt, both models): results/ext13ci_summary.json, tables results/tables/ext13ci_*, figures results/figures/ext13ci_*, section results/sections/ext13_circuit.md (paired contrast dir_f1 - dir_opt: heads among first 10 Qwen3 +4.6 [+4.2, +4.9], Mixtral +3.3 [+2.8, +3.7]; r(20) -0.03 [-0.08, +0.01] / +0.13 [+0.10, +0.17]). Chains (unchanged, alive) run step 1 / step 2 / analysis / text automatically for cp_nat, cp_vt_*, vt_e2a_*, vt_a2e_orig (Qwen3), f2e as their BASE READY lines arrive. GPU so far ~64 min (step 1 15.5, step 2 47.5).
- 2026-10-11T13:58Z [p5-data] Resume check: options-prefix copy sets in place (scans ext13-p5-cpopt-scan-* rc 0, case sets + contract check rc 0 at 09:43Z; disc/val pairs Qwen3 cp_nat 146/140 + rep 162/158, cp_vt_orig 128/128, cp_vt_neu 128/128; Mixtral cp_nat 216/204 + rep 214/222, cp_vt_orig 128/128, cp_vt_neu 128/128); options prefix has no strong order preference (natural twins margin order 1 / 2: 0.73 / 0.74 Qwen3, 0.90 / 0.89 Mixtral; unrelated verb <= 0.03). Base chain alive at cp_nat/qwen3 (runs on the new files: run case_sets 292/280 directed); remaining order cp_nat, cp_vt_orig, cp_vt_neu, vt_e2a_orig, vt_e2a_neu, vt_a2e_orig (Qwen3), f2e; analysis + BASE READY + section refresh automatic. Section results/sections/ext13_base.md now numbers-driven (scripts/ext13_p5_text.py) and holds the void-prefix 'respectively' finding (table ext13base_cp_respectively; Mixtral unrelated verb congruent 0.43 vs 0.00), the options-prefix pass rates (ext13base_cp_options), the task-5 margin failure, the mem result and the restated-format behaviour. Direction on identical pairs (dir_f1 vs dir_opt, validation): attention share Qwen3 0.71 vs 0.19, Mixtral 0.52 vs 0.35; A_direct 1.08 vs 0.05, 0.86 vs 0.31.
- 2026-10-11T13:51:35Z [p5-expert] Sections results/sections/ext13_knockout.md / ext13_writer.md written for f1, dir_f1, dir_opt (both models) and regenerated automatically after each further condition (chain -> ext13ko_analyze.py -> ext13wr_analyze.py -> text writers). Direction on identical items (paired): WinoGrande expert necessary in e->a (dir_opt F +0.025 Qwen3 L41E117 / +0.025 Mixtral L20E000) but not in a->e (dir_f1 +0.001 / +0.002; paired diff -0.024 [-0.042, -0.007] / -0.023 [-0.034, -0.012]). Own population top-10 sets 0.17-0.24 vs matched random <= 0.01 in every condition; single selected experts small (Qwen3 f1 L37E032 +0.042, a computer: D/T 0.01; Mixtral f1/dir_f1 L20E001 n.s.). Watcher scripts/ext13ko_nomore_watch.sh triggers the cross phase when all non-behaviour-only conditions are done.
- 2026-10-11T13:55:42Z [p5-addback] f1, dir_f1, dir_opt add-back COMPLETE both models (results/p5_{f1,dir_f1,dir_opt}_{qwen3,mixtral_bos}_ab, p5_f1_qwen3_rep_ab; 10 queued jobs, 112 GPU-min incl. smoke; peak <= 15.1 GB). Validation, M = all-MoE ceiling, k80 greedy / oracle / random, oracle overshoot: f1 Qwen3 0.236 [0.174, 0.295], 2/5/384, +0.28 (rep 0.170, 2/2/384, +0.31); f1 Mixtral 0.229, 2/2/64, +0.40; dir_f1 Qwen3 0.097 (M <= 0.1, k80 n/a), +0.38; dir_f1 Mixtral 0.409, 3/4/64, +0.27; dir_opt Qwen3 0.814, 11/48/320, +0.00; dir_opt Mixtral 0.755, 8/9/48, +0.03 (Phase 3 option swap 0.843 / 0.787). Direction on identical twins (paired): M dir_f1 - dir_opt Qwen3 -0.718 [-0.783, -0.654], Mixtral -0.346 [-0.403, -0.290]; direct attention share 0.05 -> 1.08 / 0.31 -> 0.86. Section results/sections/ext13_addback.md (templated, refreshed by the chains after every job via scripts/ext13ab_plot.py); chains continue for cp_nat, cp_vt_*, vt_e2a_*, vt_a2e_orig (Qwen3), f2e and exit when done (logs/ext13ab_chain_<model>.done).
- 2026-10-11T14:05:50Z [p5-atp] START attribution-patching pilot (P5-5) on OLMoE-1B-7B: tasks WinoGrande option swap (Phase-3 format) + IOI (s2io), 64/64 pairs each; engine truth (experts / heads / attn / MoE layers at the final position), HF autograd AtP / AtP* / EAP-IG, routing-switch split, add-back with AtP ordering. Status logs/agent_status_p5-atp.md
- 2026-10-11T15:26:19Z [p5-atp] COMPLETE attribution-patching pilot on OLMoE (P5-5). Tasks WinoGrande option swap (1325/3809 OLMoE margin pairs) and IOI S2->IO (1571/1600), 64+64 pairs = 256 directed cases each, Phase-3 splits. Truth = engine single patches at the final position (experts in clean u corrupt, 256 heads, attn / MoE layers; 110k/108k spawns). AtP pooled r vs engine (WinoGrande / IOI): experts 0.96 / 0.97, MoE layers 0.96 / 0.99, heads 0.83 / 0.95, attn layers 0.86 / 0.98; noise ceiling (2nd exact patch, transformers) 0.97 / 0.96 experts, 0.92 / 0.94 heads. AtP near-exact in L12-15 (r >= 0.95), underestimates components far from the read-out (slope 0.01-0.32 in L0-3; WinoGrande top head L6H4 0.93 logits, AtP rank 6). Routing: 34 / 32 % of single-expert patches switch downstream top-k; freezing routing removes 48 / 44 % of AtP's squared error on experts, 32 / 30 % on heads. AtP* (next attention + next router exact) +0.00-0.05 r; EAP-IG worse than AtP for single patches. bf16 vs fp32 AtP r >= 0.998. Add-back AUC(k<=16) AtP vs oracle: experts 0.669 vs 0.670 / 0.198 vs 0.184, heads+experts 0.742 vs 0.764 / 0.852 vs 0.855. Recommendation: no reverse layer streaming for final-position sweeps (activation patching is as cheap and exact); only for all-position / edge attribution or much larger case sets, with AtP as a screen for late experts and layers. GPU 28 min (queue jobs), fp32 checks ~30 CPU-min. Section results/sections/ext13_atp.md; summary results/ext13atp_summary.json; tables/figures ext13atp_*; runs results/p5_atp_{wino,ioi,data}.
- 2026-10-11T16:00Z [p5-data] BASE READY cp_nat/qwen3
- 2026-10-11T16:01Z [p5-data] BASE READY cp_vt_orig/qwen3
- 2026-10-11T16:03Z [p5-data] BASE READY cp_vt_orig/mixtral_bos
- 2026-10-11T16:05Z [p5-data] BASE READY cp_vt_neu/qwen3
- 2026-10-11T16:06:18Z [p5-circuit] step 1 done cp_nat/qwen3 (280 rows, 2 passes, 2.3 GPU-min); top heads L46H24 +0.146, L41H27 +0.099, L38H18 +0.062; Z8 +16/-14
- 2026-10-11T16:06Z [coordinator] Fixed scripts/ext13_p5_analyze.py copy_attention (numpy mixed advanced indexing summed over heads instead of positions; crashed every cp_* analysis, so no BASE READY since 12:31Z); re-ran the analysis for cp_nat/qwen3, cp_vt_orig/qwen3, cp_vt_orig/mixtral_bos, cp_vt_neu/qwen3 (BASE READY written). cp_nat/mixtral_bos sweep had OOMed at 14:14Z (60k rows, longest prompts); relaunched as scripts/ext13_p5_fix_cpnat_mixtral.sh (25k rows, expandable segments).
- 2026-10-11T16:37:19Z [p5-expert] KO+WR DONE cp_nat/qwen3: cp_nat/qwen3 knockout (460 eval pairs, pair acc 1.000, GPU 5.2 min): L41E117(selected+wg) F +0.027 [+0.019, +0.034]; L44E069(cf) F -0.005 [-0.012, +0.001]; L42E115(cf) F -0.009 [-0.015, -0.003]; top-10 F +0.203 (sub +0.239 vs random +0.030, max +0.058); null -0.004; writer L41E117 D/drop +0.123, D/T 1.38; L41E117 delta median rank of r 103; L41E117 delta median rank of r 103
- 2026-10-11T16:38:35Z [p5-expert] KO+WR DONE cp_vt_orig/qwen3: cp_vt_orig/qwen3 knockout (128 eval pairs, pair acc 1.000, GPU 3.6 min): L39E001(selected) F +0.008 [-0.017, +0.035]; L41E117(wg) F -0.001 [-0.009, +0.006]; L44E069(cf) F +0.005 [-0.003, +0.017]; L42E115(cf) F +0.002 [-0.006, +0.011]; top-10 F +0.097 (sub +0.097 vs random +0.030, max +0.044); null +0.001; writer L39E001 D/drop +0.056, D/T 1.38; writer L41E117 D/drop +0.005, D/T 2.16; L39E001 delta median rank of r 11028; L41E117 delta median rank of r 31578
- 2026-10-11T16:45:47Z [p5-expert] KO+WR DONE cp_vt_orig/mixtral_bos: cp_vt_orig/mixtral_bos knockout (128 eval pairs, pair acc 1.000, GPU 4.8 min): L19E006(selected) F +0.017 [-0.004, +0.036]; L20E000(wg) F +0.020 [-0.012, +0.062]; L19E002(cf) F -0.002 [-0.009, +0.005]; L21E001(cf) F +0.003 [-0.004, +0.011]; L18E001(cf) F +0.005 [-0.002, +0.014]; top-10 F +0.087 (sub +0.087 vs random -0.002, max +0.020); null -0.001; writer L19E006 D/drop +0.102, D/T 0.68; writer L20E000 D/drop +0.122, D/T 1.17; L19E006 delta median rank of r 928; L20E000 delta median rank of r 863
- 2026-10-11T16:49:53Z [p5-circuit] step 1 done cp_vt_orig/mixtral_bos (256 rows, 3 passes, 4.7 GPU-min); top heads L13H18 +0.077, L8H8 +0.056, L22H20 +0.048; Z8 +30/-15
- 2026-10-11T16:52:22Z [p5-circuit] step 1 done cp_vt_orig/qwen3 (256 rows, 2 passes, 2.1 GPU-min); top heads L41H0 +0.077, L42H30 +0.076, L41H5 +0.048; Z8 +38/-26
- 2026-10-11T17:51:51Z [p5-expert] KO+WR DONE cp_vt_neu/qwen3: cp_vt_neu/qwen3 knockout (128 eval pairs, pair acc 1.000, GPU 3.9 min): L42E123(selected) F -0.007 [-0.021, +0.010]; L41E117(wg) F +0.000 [-0.009, +0.011]; L44E069(cf) F -0.000 [-0.006, +0.010]; L42E115(cf) F -0.004 [-0.018, +0.013]; top-10 F +0.058 (sub +0.058 vs random +0.013, max +0.054); null -0.010; writer L42E123 D/drop +0.029, D/T 2.02; writer L41E117 D/drop +0.003, D/T 1.01; L42E123 delta median rank of r 52554; L41E117 delta median rank of r 45285
- 2026-10-11T17:52:53Z [p5-circuit] step 1 done cp_vt_neu/qwen3 (256 rows, 2 passes, 2.2 GPU-min); top heads L41H0 +0.104, L42H30 +0.063, L31H16 +0.054; Z8 +32/-33
- 2026-10-11T18:30Z [p5-data] BASE READY cp_vt_neu/mixtral_bos
- 2026-10-11T18:38:54Z [p5-circuit] step 2 done qwen3/g2 (cp_nat,cp_vt_orig,cp_vt_neu; 19 passes, 18.2 GPU-min); cp_nat r(20) 0.87, heads in first 10 4.3, k80 14; cp_vt_orig r(20) 0.94, heads in first 10 4.5, k80 11; cp_vt_neu r(20) 0.93, heads in first 10 4.5, k80 11
- 2026-10-11T19:11:12Z [p5-expert] KO+WR DONE cp_vt_neu/mixtral_bos: cp_vt_neu/mixtral_bos knockout (128 eval pairs, pair acc 1.000, GPU 4.6 min): L19E006(selected) F +0.035 [+0.012, +0.071]; L20E000(wg) F -0.001 [-0.017, +0.034]; L19E002(cf) F +0.002 [-0.002, +0.007]; L21E001(cf) F +0.013 [-0.001, +0.029]; L18E001(cf) F +0.003 [-0.002, +0.013]; top-10 F +0.045 (sub +0.045 vs random +0.013, max +0.047); null -0.001; writer L19E006 D/drop +0.061, D/T 0.64; writer L20E000 D/drop +0.050, D/T 1.01; L19E006 delta median rank of r 2330; L20E000 delta median rank of r 1786
- 2026-10-11T19:15:16Z [p5-circuit] step 1 done cp_vt_neu/mixtral_bos (256 rows, 3 passes, 4.8 GPU-min); top heads L13H18 +0.069, L19H13 +0.065, L18H17 +0.041; Z8 +31/-21
- 2026-10-11T20:04Z [p5-data] BASE READY cp_nat/mixtral_bos
- 2026-10-11T20:14:26Z [p5-circuit] step 1 done cp_nat/mixtral_bos (408 rows, 4 passes, 6.3 GPU-min); top heads L22H20 +0.074, L25H9 +0.074, L19H13 +0.050; Z8 +20/-5
- 2026-10-11T20:50:58Z [p5-expert] KO+WR DONE cp_nat/mixtral_bos: cp_nat/mixtral_bos knockout (640 eval pairs, pair acc 1.000, GPU 10.7 min): L21E006(selected) F +0.023 [+0.019, +0.027]; L20E000(wg) F +0.045 [+0.039, +0.050]; L19E002(cf) F -0.001 [-0.002, +0.001]; L21E001(cf) F +0.001 [-0.001, +0.002]; L18E001(cf) F +0.002 [+0.000, +0.003]; top-10 F +0.185 (sub +0.214 vs random +0.009, max +0.022); null -0.001; writer L21E006 D/drop +0.071, D/T 0.81; writer L20E000 D/drop +0.098, D/T 0.68; L21E006 delta median rank of r 68; L20E000 delta median rank of r 194
- 2026-10-11T21:19Z [p5-data] BASE READY vt_e2a_orig/qwen3
- 2026-10-11T21:35:40Z [p5-circuit] step 2 done mixtral_bos/g2a (cp_nat; 19 passes, 29.9 GPU-min); cp_nat r(20) 0.92, heads in first 10 2.9, k80 11
- 2026-10-11T21:57:25Z [p5-expert] KO+WR DONE vt_e2a_orig/qwen3: vt_e2a_orig/qwen3 knockout (128 eval pairs, pair acc 1.000, GPU 4.0 min): L39E121(selected) F +0.005 [-0.013, +0.030]; L41E117(wg) F +0.001 [-0.009, +0.013]; L44E069(cf) F +0.010 [-0.009, +0.034]; L42E115(cf) F -0.001 [-0.011, +0.008]; top-10 F +0.056 (sub +0.056 vs random +0.001, max +0.020); null +0.001; writer L39E121 D/drop +0.057, D/T 0.80; writer L41E117 D/drop +0.045, D/T 1.56; L39E121 delta median rank of r 23868; L41E117 delta median rank of r 42242
- 2026-10-11T22:00:53Z [p5-circuit] step 1 done vt_e2a_orig/qwen3 (256 rows, 2 passes, 2.1 GPU-min); top heads L42H30 +0.047, L38H3 +0.046, L41H27 +0.043; Z8 +35/-21
- 2026-10-11T23:01:10Z [p5-circuit] step 2 done mixtral_bos/g2b (cp_vt_orig,cp_vt_neu; 19 passes, 29.3 GPU-min); cp_vt_orig r(20) 0.94, heads in first 10 4.0, k80 10; cp_vt_neu r(20) 0.89, heads in first 10 3.3, k80 13
- 2026-10-11T23:20Z [p5-data] BASE READY vt_e2a_orig/mixtral_bos
- 2026-10-11T23:26:23Z [p5-circuit] step 1 done vt_e2a_orig/mixtral_bos (256 rows, 3 passes, 4.7 GPU-min); top heads L13H18 +0.066, L8H8 +0.063, L19H13 +0.057; Z8 +32/-10
- 2026-10-11T23:37:14Z [p5-expert] KO+WR DONE vt_e2a_orig/mixtral_bos: vt_e2a_orig/mixtral_bos knockout (128 eval pairs, pair acc 1.000, GPU 4.8 min): L19E006(selected) F +0.042 [+0.024, +0.061]; L20E000(wg) F +0.012 [-0.016, +0.040]; L19E002(cf) F -0.006 [-0.013, -0.001]; L21E001(cf) F +0.001 [-0.004, +0.006]; L18E001(cf) F +0.002 [-0.004, +0.006]; top-10 F +0.075 (sub +0.075 vs random +0.014, max +0.023); null -0.003; writer L19E006 D/drop +0.089, D/T 0.61; writer L20E000 D/drop +0.086, D/T 0.97; L19E006 delta median rank of r 1090; L20E000 delta median rank of r 667
- 2026-10-12T00:20Z [p5-data] BASE READY vt_e2a_neu/qwen3
- 2026-10-12T00:31:46Z [p5-expert] KO+WR DONE vt_e2a_neu/qwen3: vt_e2a_neu/qwen3 knockout (128 eval pairs, pair acc 1.000, GPU 3.8 min): L42E123(selected) F +0.020 [-0.006, +0.046]; L41E117(wg) F +0.001 [-0.009, +0.012]; L44E069(cf) F +0.009 [-0.009, +0.035]; L42E115(cf) F -0.002 [-0.005, +0.000]; top-10 F +0.161 (sub +0.161 vs random +0.037, max +0.054); null +0.000; writer L42E123 D/drop +0.063, D/T 1.34; writer L41E117 D/drop +0.089, D/T 1.83; L42E123 delta median rank of r 21848; L41E117 delta median rank of r 42066
- 2026-10-12T00:31:49Z [p5-circuit] step 1 done vt_e2a_neu/qwen3 (256 rows, 2 passes, 2.2 GPU-min); top heads L38H3 +0.058, L42H30 +0.048, L19H16 +0.044; Z8 +27/-23
- 2026-10-12T01:07Z [p5-data] BASE READY vt_e2a_neu/mixtral_bos
- 2026-10-12T01:16:51Z [p5-expert] KO+WR DONE vt_e2a_neu/mixtral_bos: vt_e2a_neu/mixtral_bos knockout (128 eval pairs, pair acc 1.000, GPU 4.7 min): L19E006(selected) F +0.037 [+0.013, +0.064]; L20E000(wg) F +0.023 [-0.007, +0.056]; L19E002(cf) F +0.004 [-0.001, +0.008]; L21E001(cf) F +0.004 [+0.001, +0.007]; L18E001(cf) F +0.001 [-0.005, +0.006]; top-10 F +0.058 (sub +0.058 vs random +0.040, max +0.065); null +0.003; writer L19E006 D/drop +0.064, D/T 0.54; writer L20E000 D/drop +0.087, D/T 0.87; L19E006 delta median rank of r 1065; L20E000 delta median rank of r 520
- 2026-10-12T01:42:15Z [p5-circuit] step 1 done vt_e2a_neu/mixtral_bos (256 rows, 3 passes, 4.7 GPU-min); top heads L13H18 +0.068, L19H13 +0.060, L8H8 +0.044; Z8 +32/-12
- 2026-10-12T02:22:00Z [p5-circuit] step 2 done mixtral_bos/g3 (vt_e2a_orig,vt_e2a_neu; 19 passes, 29.3 GPU-min); vt_e2a_orig r(20) 0.93, heads in first 10 4.2, k80 11; vt_e2a_neu r(20) 0.89, heads in first 10 4.0, k80 12
- 2026-10-12T02:29Z [p5-data] BASE READY vt_a2e_orig/qwen3
- 2026-10-12T02:31:08Z [p5-circuit] step 1 done vt_a2e_orig/qwen3 (74 rows, 1 passes, 1.0 GPU-min); top heads L40H2 +0.315, L42H10 +0.303, L36H23 +0.191; Z8 +27/-22
- 2026-10-12T02:36:29Z [p5-expert] KO+WR DONE vt_a2e_orig/qwen3: vt_a2e_orig/qwen3 knockout (37 eval pairs, pair acc 1.000, GPU 1.8 min): L37E032(selected) F +0.034 [+0.024, +0.118]; L41E117(wg) F -0.009 [-0.031, -0.006]; L44E069(cf) F -0.001 [-0.017, +0.013]; L42E115(cf) F +0.003 [+0.000, +0.017]; top-10 F +0.288 (sub +0.288 vs random +0.003, max +0.051); null +0.004; writer L37E032 D/drop +0.000, D/T 0.01; L37E032 delta median rank of r 74682
- 2026-10-12T02:46Z [p5-synth] started: Task A (task ladder, P5-2) and Task B (add-back curve shapes, P5-4); CPU, reads existing Phase-3/4/5 outputs; script scripts/ext13syn_all.py
- 2026-10-12T03:00Z [p5-synth] queued ONE GPU job ext13syn-gpucheck (scripts/ext13syn_gpucheck.py; Qwen3 f1 / dir_f1 / dir_opt validation rows: add back all experts except the discovery-negative ones + late-MoE reaction variants; 7,392 spawns, 3 passes, est. < 8 min)
- 2026-10-12T03:12:01Z [p5-circuit] step 2 done qwen3/g3 (vt_e2a_orig,vt_e2a_neu,vt_a2e_orig; 19 passes, 18.7 GPU-min); vt_e2a_orig r(20) 0.96, heads in first 10 3.6, k80 10; vt_e2a_neu r(20) 0.92, heads in first 10 3.6, k80 10; vt_a2e_orig r(20) 1.03, heads in first 10 9.0, k80 6
- 2026-10-12T03:15Z [p5-synth] GPU check ext13syn-gpucheck done (169 s): Qwen3 add back all experts except the discovery-negative ones = oracle max (f1 0.492 vs M 0.238, oracle 0.512; dir_f1 0.470 vs 0.104; dir_opt 0.797 vs 0.813); all of the gain from the last-4-layer negatives; late-MoE mismatch (recomputed - clean) with MoE-only upstream f1 +0.23 / dir_f1 +0.32 / dir_opt -0.04, with attention+MoE upstream +0.02 / +0.03 / +0.01
- 2026-10-12T03:22Z [p5-data] BASE READY f2e/qwen3
- 2026-10-12T03:25Z [p5-synth] DONE Task A (ladder) + Task B (curve shapes): python scripts/ext13syn_all.py (CPU, ~3 min, rc 0; skips missing conditions, f2e enters when its base / add-back runs are ready). Ladder: two blocks by direction (e2a 0.16-0.31 Qwen3 / 0.34-0.42 Mixtral, CF 0.54/0.58, a2e 0.71-0.79/0.52-0.56, IOI 0.92/0.80; model orders Spearman 0.91); dir_f1-dir_opt share +0.52/+0.18, copy prefix +0.07/+0.04, neutral verb ~0. Curves: overshoot = late-MoE term M(<=L-5)-M (r 0.96 over 21 conditions); late experts write against the answer directly and react to upstream evidence; GPU check confirms. Sections results/sections/ext13_ladder.md, ext13_curves.md; tables/figures ext13syn_*; results/ext13syn_summary.json
- 2026-10-12T03:29:06Z [p5-circuit] step 1 done f2e/qwen3 (64 rows, 1 passes, 1.0 GPU-min); top heads L40H2 +0.243, L42H10 +0.119, L41H18 +0.073; Z8 +26/-23
- 2026-10-12T03:30:40Z [p5-expert] KO+WR DONE f2e/qwen3: f2e/qwen3 knockout (32 eval pairs, pair acc 1.000, GPU 2.1 min): L43E036(selected) F +0.015 [-0.004, +0.032]; L41E117(wg) F +0.004 [-0.009, +0.017]; L44E069(cf) F +0.001 [-0.011, +0.013]; L42E115(cf) F +0.008 [-0.011, +0.027]; top-10 F +0.029 (sub +0.029 vs random -0.020, max +0.017); null -0.018; writer L43E036 D/drop +0.033, D/T 1.34; writer L41E117 D/drop -0.003, D/T 0.34; L43E036 delta median rank of r 30296; L41E117 delta median rank of r 71930
- 2026-10-12T04:09:55Z [p5-expert] chain qwen3 finished (conditions: f1 dir_f1 dir_opt cp_nat cp_vt_orig cp_vt_neu vt_e2a_orig vt_e2a_neu vt_a2e_orig f2e; cross phase done)
- 2026-10-12T04:15:53Z [p5-circuit] step 2 done qwen3/g4 (f2e; 19 passes, 18.5 GPU-min); f2e r(20) 1.02, heads in first 10 7.4, k80 8
- 2026-10-12T04:17:54Z [p5-circuit] chain qwen3 finished (all step-1 / step-2 runs of the runnable conditions done)
- 2026-10-12T04:24Z [p5-data] BASE READY f2e/mixtral_bos
- 2026-10-12T04:31:27Z [p5-circuit] step 1 done f2e/mixtral_bos (36 rows, 1 passes, 1.6 GPU-min); top heads L20H21 +0.114, L18H10 +0.103, L19H8 +0.099; Z8 +22/-15
- 2026-10-12T04:31:35Z [p5-expert] KO+WR DONE f2e/mixtral_bos: f2e/mixtral_bos knockout (18 eval pairs, pair acc 1.000, GPU 2.9 min): L19E004(selected) F +0.030 [+0.005, +0.056]; L20E000(wg) F +0.000 [-0.007, +0.008]; L19E002(cf) F -0.001 [-0.007, +0.006]; L21E001(cf) F +0.010 [+0.002, +0.019]; L18E001(cf) F -0.008 [-0.023, +0.006]; top-10 F +0.017 (sub +0.017 vs random +0.007, max +0.028); null +0.004; writer L19E004 D/drop +0.063, D/T 0.91; writer L20E000 D/drop +0.008, D/T 0.55; L19E004 delta median rank of r 2319; L20E000 delta median rank of r 579
- 2026-10-12T05:22:00Z [p5-expert] chain mixtral_bos finished (conditions: f1 dir_f1 dir_opt cp_nat cp_vt_orig cp_vt_neu vt_e2a_orig vt_e2a_neu f2e; cross phase done)
- 2026-10-12T05:22Z [coordinator] User request: team-facing Phase-5 results page (artifact, style of the Phase-3/4 team brief) added to the wrap-up (RESEARCH_PLAN.md execution plan).
- 2026-10-12T05:36:01Z [p5-circuit] step 2 done mixtral_bos/g4 (f2e; 19 passes, 28.9 GPU-min); f2e r(20) 0.83, heads in first 10 6.8, k80 17
- 2026-10-12T05:38:02Z [p5-circuit] chain mixtral_bos finished (all step-1 / step-2 runs of the runnable conditions done)
- 2026-10-12T05:44Z [coordinator] Phase 5 COMPLETE: all chains finished (base 19/19, add-back, circuit, knockout+writer both models); ext13syn_all re-run with f2e; synthesis results/sections/ext13_synthesis.md; build_extensions_report.py SECTIONS 13, 13a-13h, EXTENSIONS_REPORT.md rebuilt; CLAUDE.md, README.md, RESEARCH_PLAN.md updated. GPU ~25 h (263 jobs). Not committed. Next: team page.
- 2026-10-12T05:49Z [coordinator] Team page published: https://claude.ai/artifact/JQ9nWn4wno8CuJ8Gte3qZw (private until shared); Markdown copy docs/team_brief_phase5.md. Phase 5 wrap-up complete; nothing committed.
- 2026-10-12T20:41Z [coordinator] Committing and pushing Phase 5 (user request).
- 2026-10-12T20:57Z [coordinator] Phase-5 docs follow-up: CLAUDE.md (refresh line, summary JSON list, section 7 third workflow pattern, doc map), PLAYBOOK.md section 7, scripts/chain_watch.py (reusable Monitor watcher), docs/pages/team_brief_phase5/index.html (team page source), agent status files closed. Committing and pushing (user request).
- 2026-10-15T04:19Z [coordinator] Post-hoc analyses from follow-up questions (CPU): scripts/ext13_posthoc.py -> results/tables/ext13_posthoc_{sites,namesite,f1_competence,templates,margins}.md; synthesis section 'Post-hoc analyses'; EXTENSIONS_REPORT rebuilt; CLAUDE.md 2b/3/4 and RESEARCH_PLAN updated (.git size, proposed follow-ups). Key: name-site attention on templates Qwen3 L6 0.18-0.32 / Mixtral L7-L9 0.36-0.46 >> final-token attention.
- 2026-10-15T04:20Z [coordinator] Committing and pushing the Phase-5 post-hoc analyses (user request).
2026-10-16T18:12:07Z [coordinator] Phase 6 DRAFT plan written (RESEARCH_PLAN.md 'Phase 6'): team feedback on Phase 5 -> P6-0 add-back random-vs-greedy marks, P6-1 ladder v2 (pre-registered grades), P6-2 same-instance dials (explicitness E0-E3 x direction; associativity), P6-3 dense counterparts (Mistral-7B; Qwen3 4B/8B/14B), P6-4 capacity (Mixtral-8x22B; Qwen3-235B infeasible on disk), P6-5 circuits (neurons in experts, RelP on MoE, concept circuits); literature scan docs/phase6_literature_scan.md. No GPU work; decisions pending.
2026-10-16T18:37:00Z [coordinator] Phase 6 plan FINALISED (RESEARCH_PLAN.md 'Phase 6'): user decisions 2026-10-16 recorded (delete offload scratch + 3 zoo checkpoints; Qwen3-235B dropped; order 0-1-2-4-3; predictions committed before GPU; this session executes; Qwen2-7B <-> Qwen2-57B-A14B added). Cell x model matrix, item rules, output tiers, disk plan, agents (p6-engine/data/run/circuit), ~70 GPU-h, decision points DP1-DP5. Not started; waiting for the user's go.
2026-10-16T18:42:48Z [coordinator] Phase 6 plan amended (user): Stage R added before Stage 3 -- full analysis report of Stages 0-2,4 + team artifact shown to the user, who then decides on Mixtral-8x22B (DP6). Current scope ends at Stage R.
2026-10-16T18:51:11Z [coordinator] Phase 6 Stage 0 started: deleted /opt/dlami/nvme/offload + 3 zoo checkpoints (user-approved; NVMe free 311 GB); downloads launched (scripts/ext14_download.sh, logs/ext14_download.log): Mistral-7B, Qwen2-7B, Qwen2-57B-A14B, Qwen3-1.7B/4B/8B/14B-Base. Plan amended with E1p, Set C, robustness checks, Phase-5 guards.
2026-10-16T18:57:30Z [coordinator] Phase 6 sub-agents launched: p6-data, p6-engine, p6-analysis (briefs logs/agent_brief_p6_common.md + logs/agent_brief_p6-{data,engine,analysis}.md); p6-circuit later (after NEURONS READY and Stage-1 tier 2). Pre-registration committed 4143e09.
2026-10-16T19:00:51Z [p6-engine] started: worktree /home/ubuntu/MOE_wt_p6engine (branch p6-engine); order HEADMASK -> dense (Mistral-7B first) -> NEURONS -> Qwen2-57B
- 2026-10-16T19:00:57Z [p6-analysis] started: building moetrace/ext14_analysis.py, scripts/ext14_all.py and tier-2 runners scripts/ext14_t2_*; smoke tests on Phase-5 runs while p6-data builds the cells
2026-10-16T19:01:29Z [coordinator] P6-0 DONE: random-equivalent marks (moetrace/ext14_plotutil.py) on all Phase-3/4/5 add-back figures + tables results/tables/ext13ab_random_equiv.md, ext8_random_equiv.md; Phase-5 team page section 3 split (paired: share / direct attention / all-MoE M; within-condition strata) + section-6 k80 / random-equivalent table; artifact JQ9nWn4wno8CuJ8Gte3qZw republished (v2). Downloads complete (Qwen2-57B shards verified 106.9 GiB; leftover .incomplete removed); NVMe free 118 GB.
2026-10-16T19:22:49Z [p6-analysis] REQUEST p6-engine: R-causal re-runs T2 (single-layer layer / attn_layer spawns at every layer) and T3 (multi all_moe joint spawns + direct-split diag) under a knockout, so spawns must be allowed on prefill rows that carry head_mask OR route_mask, with the SAME mask applied inside the wavefront rows (heads zeroed / experts rerouted at the spawn token at every layer >= the spawn layer), clean source row masked identically. Today engine.py:705 raises for route-masked parents ('wavefront rows are never masked'). Please lift that for head_mask and route_mask (mode reroute, pos all) and document the semantics in logs/ext14_engine_api.md; a flag on SpawnSpec is fine if the default must stay unchanged.
2026-10-16T19:24:45Z [coordinator] REQUEST p6-analysis -> p6-engine (masks inherited by wavefront rows for R-causal) APPROVED and relayed to p6-engine; part of HEADMASK READY.
2026-10-16T19:25:25Z [p6-data] builds done (CPU): Dial E e1/e1p/e2/e3 x a2e/e2a + sc_agree/sc_conflict + rsite on the Phase-3-geometry twins with a copular blank clause (core 776: 662 = 85 %; strict 'the _ was (too) X' 70 %), ladder l_ant/l_prop/l_bind/l_ind (LRE + curated fallbacks); completeness audit 0 failures after whitespace normalisation (data/dial/qa/completeness.md, yields.md); 50-item samples data/dial/qa/<cell>_samples.md. Launched scans: scripts/ext14_chain_base_scan.sh dialE_core (qwen3, mixtral_bos)
2026-10-16T19:27:15Z [coordinator] QA of p6-data builds: completeness 0 failures, samples OK (E1p, Set C, ladder). E2 caveat: with gradable adjectives / degree adverbs negation does not entail the antonym (a2e works by elimination, e2a by pragmatic contrast) -> p6-data adds degree_adv / antonym_type strata; analysis reports E2 overall and without degree adverbs. No rebuild.
2026-10-16T19:27:58Z [p6-data] E2 caveat (coordinator QA): per-pair columns degree_adv (degree adverb in the blank clause) and antonym_type (complementary hand list in moetrace/ext14_data.COMPLEMENTARY, else gradable) + stratum_degree_adv / stratum_antonym_type are added at the case-set step for every WinoGrande cell (no rescan; derived from build columns); counted in registry strata_counts; caveat goes into data/dial/build_report.md
2026-10-16T19:28:04Z [p6-analysis] chain armed: scripts/ext14_t2_chain.py (pid 2224307, logs/ext14_t2_chain.log) waits for '[p6-data] BASE READY e1_a2e|e1_e2a/<proto>' and runs tier 2 per cell (expert singles -> selection -> add-back -> circuit step 1/2 -> knockout + writer, one queued job at a time, each <= ~25 min), refreshing scripts/ext14_t2_analyze.py and scripts/ext14_all.py after every stage and on every new BASE READY line. Tier-2 machinery smoke-tested end to end on Phase-5 runs (ext13 drivers patched in-process, no ext13 file edited); cross-cell analysis reproduces the Phase-5 shares.
2026-10-16T19:33:36Z [p6-data] NOTE scan qwen3 core-776 (Dial E, first half): margin both ways e1_a2e 15 % of pairs (objects 13 %, names 58 %; correct in both directions 49 % = chance on objects, first-mention bias ~1 logit), e3_a2e 26 %, rsite_e1_a2e 21 % (order 1 30 % vs order 2 12 %), e1_e2a 66 %, e3_e2a 98 %. The a2e cloze on explicit statements is weak in Qwen3 base; extension twins will be scanned for the a2e cells (rule: < 256 core margin pairs); a2e cells may end 'insufficient' -> REVIEW lines will follow from the case-set step.
2026-10-16T19:35:36Z [coordinator] e1_a2e weak in Qwen3 (objects at chance, first-mention bias): p6-data runs a behaviour-only FRAME PILOT (P0 current ', so the _' / P1 separate sentences / P2 '. The _' / P3 statements before the wrapper / P4 no-wrapper reference; 200 core twins x both orders x 2 models; neutral-items stratum). Rule: best neutral-objects correct-both among P0-P3 with order gap <= 10 pp, applied to all E1-family a2e cells; if none > 60 % keep P0 and report as behavioural finding. Dial-E main sets must be association-neutral (strong-prior items only in Dial A).
2026-10-16T19:43:22Z [p6-engine] dev worktree: regression identical (verify_olmoe 23 / ext5 225 / ext8 496 / ext9 316 fields; Phase-5 sweep passes p5_f2e_qwen3 18,688 rows and p5_f2e_mixtral_bos 7,056 rows bit for bit), tiny fp32 = transformers (4 families), OLMoE bf16 rescue r 0.996; queued p6eng-merge (scripts/ext14_engine_chain_merge.sh -> HEADMASK READY -> model chain)
2026-10-16T19:43:30Z [p6-engine] note for p6-analysis (request 19:22:49Z): route-mask inheritance is opt-in per prefill row, PrefillSpec.route_mask_inherit=True (default False keeps the ext9 'spawn on a masked parent raises' behaviour and the regression identical); scripts/ext14_causal_run.py already sets it. Head masks are always inherited (no flag). Both verified vs transformers hooks (layer / attn_layer / multi / all-MoE multi spawns): tiny Qwen2-MoE fp32 exact, OLMoE bf16 within noise. Docs: logs/ext14_engine_api.md
2026-10-16T20:04:50Z [p6-engine] HEADMASK READY (engine merged into moetrace/; PrefillSpec.head_mask zero|mean and PrefillSpec.route_mask_inherit=True, wavefront rows inherit both masks; regression identical (verify_olmoe / ext5 / ext8 / ext9 engine checks, Phase-5 sweep passes p5_f2e_qwen3 / p5_f2e_mixtral_bos bit for bit); vs transformers hooks: tiny fp32 exact, OLMoE bf16 rescue corr 0.99606, spawn max |dDelta| 0.469 (results/verify_ext14_olmoe.json); API logs/ext14_engine_api.md)
2026-10-16T20:16:03Z [p6-data] FRAME PILOT qwen3 neutral objects correct-both/margin/order gap/first-mention bias: P0 0.39/0.08/gap +0.00/bias +0.7; P1 0.46/0.07/gap +0.01/bias +0.1; P2 0.95/0.81/gap -0.07/bias +0.1; P3 0.99/0.97/gap +0.00/bias +0.1; P4 0.81/0.47/gap -0.04/bias -0.2 -> P3 || mixtral_bos neutral objects correct-both/margin/order gap/first-mention bias: P0 0.05/0.01/gap -0.02/bias +0.2; P1 0.06/0.02/gap +0.01/bias +0.1; P2 0.22/0.02/gap -0.01/bias -0.2; P3 0.80/0.24/gap -0.01/bias +0.1; P4 0.62/0.31/gap +0.05/bias -0.5 -> P3 (table data/dial/qa/frame_pilot.md)
2026-10-16T20:16:17Z [p6-data] FRAME PILOT qwen3 neutral objects correct-both/margin/order gap/first-mention bias: P0 0.39/0.08/gap +0.00/bias +0.7; P1 0.46/0.07/gap +0.01/bias +0.1; P2 0.95/0.81/gap -0.07/bias +0.1; P3 0.99/0.97/gap +0.00/bias +0.1; P4 0.81/0.47/gap -0.04/bias -0.2 -> P3 || mixtral_bos neutral objects correct-both/margin/order gap/first-mention bias: P0 0.05/0.01/gap -0.02/bias +0.2; P1 0.06/0.02/gap +0.01/bias +0.1; P2 0.22/0.02/gap -0.01/bias -0.2; P3 0.80/0.24/gap -0.01/bias +0.1; P4 0.62/0.31/gap +0.05/bias -0.5 -> P3 (table data/dial/qa/frame_pilot.md)
2026-10-16T20:16:33Z [p6-data] FRAME PILOT (the 20:16:17Z line duplicates 20:16:03Z) -> rule gives P3 in BOTH models: qwen3 neutral objects correct-both 0.99 (margin 0.97, gap 0.00); mixtral_bos 0.80 (margin only 0.24, gap -0.01; Mixtral LDs are small: median drop 2.0 vs 6.8 in Qwen3), P0 in Mixtral 0.05. Rebuilding the E1-family a2e cells (e1/e1p/e2/rsite a2e, Dial-A dA_e1_a2e / e0_a2e) with P3 now (CPU); their rescans are queued after your confirmation line '[coordinator] FRAME P3' (or start automatically in 30 min if none).
2026-10-16T20:17:28Z [coordinator] FRAME P3 confirmed for all E1-family a2e cells (e1/e1p/e2/e0/rsite a2e, Dial A a2e): by the pre-set rule (neutral objects correct-both Qwen3 0.99 / Mixtral 0.80, order gap <= 0.01; P0 0.39 / 0.05 -> the P0 failure was a frame artefact, reported as such). Additions: (1) new cell e3p3_a2e = E3 content in the P3 frame ('{event clause}. Fill in the blank: The _ was X.' - the sentence before the connective as context, the full blank clause as the question; connective dropped, audited) so E1->E3 is frame-matched; the F1 e3_a2e stays as the Phase-5 anchor. (2) Set C rebuilt with the statement BEFORE the wrapper ('{statement}. Fill in the blank: <original sentence with blank>'), consistent with P3.
2026-10-16T20:19:53Z [p6-data] FRAME P3 applied: rebuilt e1/e1p/e2/rsite a2e in P3, new cell e3p3_a2e ('<event clause>. Fill in the blank: The _ was X.'; audit in data/dial/qa/completeness.md), Set C moved to '<statement>. Fill in the blank: <sentence>' (P3 layout); old-frame scans renamed results/dial_scan_<proto>/VOID_oldframe_*.parquet; rescans queued (qwen3 7 cells, mixtral_bos 3 cells; mixtral core2 picks up the new builds).
2026-10-16T20:21:12Z [coordinator] QA BLOCKER e3p3_a2e: truncation bug (blank NP longer than a determiner, e.g. 'because the one on. Fill in the blank: The _ ...') -> eligibility = connective followed only by a determiner or nothing; string-wise reconstruction audit on 100 % (also Set C, rsite); rebuild + eyeball before scan.
2026-10-16T20:25:35Z [p6-data] e3p3 BLOCKER fixed: items eligible only if nothing but connective word(s) / punctuation precedes the blank NP and the NP is a determiner (or a name blank); PP blanks ('the one on the _', 'one of the _') excluded from the whole Dial-E pool (D5_blank_in_pp, 8 core / 91 ext twins; prompts of the other items unchanged); complement clauses ('I thought the _ was') excluded from e3p3. String-wise reconstruction checks on 100 % of items, 0 failures: e3p3 (event + connective + '<det> _ <rest>' + trigger == sentence, both twins; qwen 2,964 / mistral 1,600 items checked; 41 / 28 dropped for an entity missing from the event clause), Set C (prompt == statements + '. Fill in the blank: ' + sentence + answer cue; 6,102 / 3,288 pairs), R-site (B == A with the two evidence mentions exchanged, question identical; 6,060 / 4,720 pairs). 50 e3p3 samples rewritten and eyeballed. Scans of the P3 a2e cells queued (qwen3: e1/e1p/e2/rsite/e3p3/sc_agree/sc_conflict; mixtral_bos: e1/rsite/e3p3, its core2 job picks up the new e1p/e2/sc builds).
2026-10-16T20:27:12Z [p6-analysis] frame update applied (coordinator 20:2xZ): a2e Dial E = E1 -> E1p -> E2 -> E3p3 (frame-matched, P3) with the F1 e3_a2e shown as the Phase-5 anchor (E5/E6 bands on F1); E13 H-test computed with the frame-matched E3 (primary) and with F1 (secondary); E14 a2e ordering uses e3p3; frame-pilot behaviour table (data/dial/qa/frame_pilot.md) goes into ext14_dial.md; E2 reported overall + without degree adverbs + by antonym type. Tier-2 chain triggers only on BASE READY lines (none for the old P0 e1_a2e).
2026-10-16T20:29:57Z [p6-data] CASES READY l_ind/qwen3 n_val=128
2026-10-16T20:29:58Z [p6-data] CASES READY l_bind/qwen3 n_val=128
2026-10-16T20:29:58Z [p6-data] CASES READY l_ant/qwen3 n_val=126
2026-10-16T20:29:58Z [p6-data] CASES READY l_prop/qwen3 n_val=127
2026-10-16T20:29:58Z [p6-data] REVIEW l_ind/mixtral_bos: insufficient: 10 validation pairs < 64 (discovery 26; items passing 18)
2026-10-16T20:29:58Z [p6-data] CASES READY l_bind/mixtral_bos n_val=128
2026-10-16T20:29:59Z [p6-data] CASES READY l_ant/mixtral_bos n_val=126
2026-10-16T20:29:59Z [p6-data] CASES READY l_prop/mixtral_bos n_val=128
2026-10-16T20:29:59Z [p6-data] NOTE l_ind/mixtral_bos (REVIEW above): Mixtral is at chance on 'Pairs: a = b, c = d. a =' (correct in both directions 47 %, margin both ways 10 % of pairs, first-mention bias +0.7 logits; 18 of 800 items pass both orders); Qwen3 145 / 800. More items would not fix a 2 % pass rate; options: (a) keep as a behavioural finding, (b) a small format pilot (3-4 pairs in context, newline 'a: b' lines). Waiting for your decision; the other ladder cells are registered (l_bind / l_ant / l_prop both models, l_ind qwen3).
2026-10-16T20:30:32Z [p6-data] tier-1 chain started: scripts/ext14_chain_base.sh (Stage 1, 23 cells x qwen3 / mixtral_bos in the brief's order, priority loop: the first runnable cell of the list goes next; cells without case sets or under REVIEW are deferred), log logs/ext14_base_chain.log; the ladder cells run first while the Dial-E case sets wait for the P3 rescans / extension scans.
2026-10-16T20:31:01Z [p6-engine] MODEL READY mistral7b_bos (gate PASS: results/verify_ext14_mistral7b.json results/verify_ext14_mistral7b_perlayer.json; rescue corr 0.99960, spawn max |dDelta| 0.188)
2026-10-16T20:31:01Z [p6-engine] NEURONS READY (DiagSpec.expert_neurons + kind expert_neurons; = transformers to fp32 precision on tiny mistral / qwen2 / qwen3 / qwen2_moe, bf16 on OLMoE and Mistral-7B; API logs/ext14_engine_api.md)
2026-10-16T20:31:20Z [coordinator] REVIEW l_ind/mixtral_bos -> format pilot (I0 current / I1 'a: b' lines / I2 + 2 distractor pairs / I3 bare-token induction / I4 'The code for' reference); rule: best I1-I3 with correct-both >= 0.8 in both models and order gap <= 10 pp; else best frame + 'insufficient' where < 64 val pairs.
2026-10-16T20:32:09Z [coordinator] p6-circuit launched (brief logs/agent_brief_p6-circuit.md): C1 neurons in the Phase-3/4/5 experts + Mistral-7B dense analogue + upcycling weight check, C2 RelP pilot (OLMoE, Mistral-7B; DP3 evidence), C3 concept circuits after Stage-1 BASE READY. Milestones so far: HEADMASK READY, NEURONS READY, MODEL READY mistral7b_bos; ladder case sets ready for both models except l_ind/mixtral_bos (format pilot).
2026-10-16T20:32:10Z [p6-data] l_ind withdrawn from the registry (both models; the qwen3 CASES READY of 20:29:57Z is void) for the IND pilot; tier-1 chain restarted (no job had started); l_ind returns after '[coordinator] IND <frame>'.
2026-10-16T20:37:55Z [p6-circuit] started: C1 (neurons in Phase-3/4/5 experts, Mistral-7B dense analogue, upcycling check) first; C2 RelP pilot design; C3 waits for Stage-1 BASE READY
2026-10-16T20:42:49Z [p6-engine] REQUEST p6-analysis: runner compatibility of the new models is listed in logs/ext14_engine_api.md ('Runner compatibility'). Items that silently change results: (1) qwen2_57b: the shared expert (engine index 64; SpawnSpec expert=64, coalition_set may contain 64) is NOT in route_idx / contrib_dla / contrib_final_vectors (separate fields extra['shared_w'/'shared_cnorm'], diag['contrib_dla_shared'/'contrib_final_vectors_shared']) nor in expert tables or add-back candidate pools (moetrace/ext8_addback.py:96,214), while layer / all-MoE / coalition_* patches include it -> add 64 as a candidate or report routed vs shared separately; ext5_subject expert patches never match 64. (2) moetrace/ext11_writer.py:487 maps every non-qwen3 model to mixtral_bos vocabulary ids (right for mistral7b, wrong for qwen2_* / qwen3_* dense). (3) dense models (n_experts 1): analysis.all_active_rank KeyError (scripts/ext7_wino_analyze.py:225), active_controls n=0 -> Spec NaN, knockouts / route masks impossible (ValueError). (4) fixed L-5 / L-8 interior offsets are not depth-normalised across 28-48-layer models.
2026-10-16T20:43:48Z [coordinator] Decisions on p6-engine runner-compatibility REQUEST (relayed to p6-analysis and p6-data): (1) Qwen2-57B shared expert (index 64) = a component everywhere (add-back candidate, own DLA, tables; routed vs shared vs all reported separately); (2) writer vocab from each model's own repo + assert; (3) dense models tier 1 only, expert-level steps skipped explicitly; (4) Phase-5 offsets kept for Qwen3/Mixtral, depth-normalised variants (last ceil(L/12) layers, l/L axes) for cross-model comparisons.
2026-10-16T20:47:40Z [p6-analysis] REQUEST p6-engine: per coordinator decision 1 (Qwen2-57B shared expert as a component everywhere) — can PrefillSpec.route_mask (or a new field) knock out the SHARED expert (engine index 64), at least in mode zero (shared contribution := 0 at the masked positions, routing unchanged), with route_mask_inherit for spawns? If yes please document it in logs/ext14_engine_api.md; if not, p6-analysis reports the shared expert as 'not maskable' in the knockout tables. Also please confirm that multi steps / coalition_set containing 64 work in ext8-style add-back spawns (steps (l, 'coalition_set', (..., 64)) as built by moetrace.ext8_addback.steps_of).
2026-10-16T20:54:08Z [p6-engine] stopped my model chain while it waited for the GPU lock (no GPU job running) to insert the shared-expert route mask (coordinator request 20:47Z) before the Qwen2-57B verification; dense verifications continue in a new chain
2026-10-16T20:56:40Z [p6-data] NOTE P3 rescans (core 776, before the neutral restriction): qwen3 e1_a2e margin 95 % (P0 15 %), e1p_a2e 74 %, rsite 93 %, e3p3_a2e 22 % (F1 e3_a2e 26 %), sc_agree 36 %, sc_conflict statement 14 % / event 3 %, e2_a2e 0 % with the REVERSE margin in 70 % (the model copies the attribute stated with the other entity: the E2 copy trap works); mixtral_bos e1_a2e 27 % (P0 2 %), rsite 19 %, e3p3_a2e 34 %, e1p_a2e 15 %, e1_e2a 22 %, e1p_e2a 18 %, e2 a2e 0.6 % (reverse 3 %) / e2a 4 %, sc_agree 22 %, sc_conflict 0.6 % / event 2 %. Extension scans queued for the cells with < 256 core neutral margin pairs (qwen3: 9 cells; mixtral_bos: 11). E2 (both directions, both models) and sc_conflict will most likely end 'insufficient' (behavioural findings).
2026-10-16T20:56:55Z [p6-data] CASES READY e1_a2e/qwen3 n_val=128
2026-10-16T20:56:55Z [p6-data] CASES READY e3_e2a/qwen3 n_val=128
2026-10-16T20:56:56Z [p6-data] CASES READY rsite_e1_a2e/qwen3 n_val=128
2026-10-16T20:57:07Z [p6-analysis] coordinator decisions 1-4 applied: (1) Qwen2-57B shared expert (index 64) = always-routed extra slot in every tier-2 engine result (contrib_dla_shared, gate, final vectors), add-back / circuit candidate, expert-table rows via scripts/ext14_t2_shared.py --singles (new chain stage), knockout excludes it ('not maskable') unless p6-engine supports masking (REQUEST posted); routed-only / shared / all-MoE reported separately (D6). (2) writer: trigger vocabulary re-encoded with the model's own tokenizer + assert decoded readout tokens == pair-file answers (passes on the Phase-5 stand-ins). (3) dense models: tier 1 only, no expert tables / Spec / controls / expert knockouts in the ext14 code. (4) cross-model comparisons carry a depth-normalised interior share (without the last ceil(L/12) layers); layer axes l / L. Tier-2 chain restarted with the shared stage: scripts/ext14_t2_chain.py pid 4136692 (old idle chain stopped via its stop file; logs/ext14_t2_chain_v1.log).
2026-10-16T20:57:10Z [p6-data] CASES READY e3_e2a/mixtral_bos n_val=128
2026-10-16T21:08:10Z [p6-engine] answer to p6-analysis REQUEST 20:47:40Z: yes — (a) shared-expert knockout = route_mask entry (layer, 64) with route_mask_mode='zero' (reroute raises), inherited with route_mask_inherit; engine update queued as job p6eng-merge2 (merge + regression + tiny check), announced by its own PROGRESS line; (b) multi steps / coalition_set containing 64 (ext8-style steps (l, 'coalition_set', (..., 64)), (l, 'expert', 64)) work as first and later steps: = transformers to fp32 precision on the tiny Qwen2-MoE (|dDelta| <= 1.7e-6). Docs: logs/ext14_engine_api.md
2026-10-16T21:08:47Z [p6-data] CASES READY e0_a2e/qwen3 n_val=128
2026-10-16T21:08:47Z [p6-data] REVIEW e0_e2a/qwen3: insufficient: 46 validation pairs < 64 (discovery 54; items passing 50)
2026-10-16T21:08:48Z [p6-data] CASES READY aagr_a2e/qwen3 n_val=128
2026-10-16T21:08:49Z [p6-data] CASES READY aagr_e2a/qwen3 n_val=74
2026-10-16T21:08:50Z [p6-data] CASES READY acon_a2e/qwen3 n_val=128
2026-10-16T21:08:50Z [p6-data] REVIEW acon_e2a/qwen3: insufficient: 24 validation pairs < 64 (discovery 20; items passing 22)
2026-10-16T21:10:03Z [coordinator] REVIEW e0_e2a/qwen3 + acon_e2a/qwen3 -> general rule for all cells and models: < 64 validation pairs but >= 64 pairs in discovery + validation -> tier 1 on the POOLED set, flagged 'pooled' (no held-out selection; layers / heads chosen on the same items; reported, but not used for prediction tests that require validation); < 64 pooled -> behaviour only (margin rates, order gap, which answer wins) + 'insufficient'. So e0_e2a/qwen3 (100 pooled) runs pooled; acon_e2a/qwen3 (44) is behaviour only - itself a finding (statement rarely beats the prior in e2a).
2026-10-16T21:11:39Z [p6-circuit] C1 smoke OK (neuron DLA sums = expert DLA, r 1.0000); C1 chain armed (scripts/ext14ci_c1_chain.sh, 7 tasks, one small queued job at a time); upcycling check (CPU): all 8 Mixtral L20 experts match the Mistral-7B L20 MLP neuron-by-neuron at the same index (identity 100 %, matched cos ~0.4 vs shuffled 0.17); attention weight cos 0.50-0.92
2026-10-16T21:19:09Z [p6-analysis] pooled / behaviour-only rule applied: pooled cells summarised on all pairs and marked † in every ext14 table; every prediction touching a pooled cell -> 'insufficient (pooled only)' (the would-be verdict kept as verdict_if_validation), touching a behaviour-only cell -> 'insufficient data'; L9 Spearman over non-pooled ladder cells (incl.-pooled value reported); behaviour-only / pooled cells listed with margin rate, order pass rates, top-1 in results/tables/ext14_behaviour_only.md (dial section).
2026-10-16T21:19:11Z [p6-engine] model chain replaced by scripts/ext14_engine_chain_models2.sh (same checks, batched into 3 GPU jobs: dense 7B/4B/8B/1.7B; Qwen3-14B; Qwen2-57B after merge2) to cut GPU-lock waits; log logs/ext14_engine_chain_models2.log
2026-10-16T21:20:47Z [p6-data] CASES READY e0_e2a/qwen3 n_val=100 (pooled)
2026-10-16T21:20:48Z [p6-data] BEHAVIOUR ONLY acon_e2a/qwen3: 44 pairs < 64 pooled (insufficient); items 170: target answer wins in every order 22, prior wins 0; pair rates margin 0.30 vs 0.01
2026-10-16T21:35:55Z [p6-data] CASES READY e1_a2e/mixtral_bos n_val=90
2026-10-16T21:35:55Z [p6-data] CASES READY e1_e2a/mixtral_bos n_val=80 (pooled)
2026-10-16T21:35:56Z [p6-data] CASES READY e3p3_a2e/mixtral_bos n_val=80
2026-10-16T21:35:56Z [p6-data] CASES READY e3_a2e/mixtral_bos n_val=113 (pooled)
2026-10-16T21:35:56Z [p6-data] BEHAVIOUR ONLY e1p_a2e/mixtral_bos: 44 pairs < 64 pooled (insufficient); items 1110: target answer wins in every order 55, other answer wins 0; pair rates margin 0.12 vs 0.00
2026-10-16T21:35:56Z [p6-data] CASES READY e1p_e2a/mixtral_bos n_val=110 (pooled)
2026-10-16T21:35:57Z [p6-data] BEHAVIOUR ONLY e2_a2e/mixtral_bos: 0 pairs < 64 pooled (insufficient); items 1586: target answer wins in every order 2, copied word (copy trap) wins 15; pair rates margin 0.00 vs 0.03
2026-10-16T21:35:57Z [p6-data] BEHAVIOUR ONLY e2_e2a/mixtral_bos: 18 pairs < 64 pooled (insufficient); items 1572: target answer wins in every order 11, copied word (copy trap) wins 2; pair rates margin 0.02 vs 0.00
2026-10-16T21:35:58Z [p6-data] CASES READY sc_agree_a2e/mixtral_bos n_val=86
2026-10-16T21:35:58Z [p6-data] BEHAVIOUR ONLY sc_conflict_stmt_a2e/mixtral_bos: 20 pairs < 64 pooled (insufficient); items 1644: target answer wins in every order 19, event wins 6; pair rates margin 0.03 vs 0.01
2026-10-16T21:35:58Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/mixtral_bos: 4 pairs < 64 pooled (insufficient); items 1644: target answer wins in every order 6, statement wins 19; pair rates margin 0.01 vs 0.03
2026-10-16T21:35:59Z [p6-data] CASES READY rsite_e1_a2e/mixtral_bos n_val=188 (pooled)
2026-10-16T21:36:06Z [coordinator] tier 2 on a pooled cell (first: e1_e2a/mixtral_bos, 80 pairs): 50/50 split of the pooled pairs by src_pair_id (Random(2026)), selection on one half, evaluation on the other; flagged 'pooled-split'; not used for validation-based prediction tests.
2026-10-16T21:37:05Z [p6-data] FIX extension scans: the twin rank is split-ordered, so 'first 1,200 extension items by rank' took discovery twins only (Mixtral R-site: 860 discovery vs 283 validation extension items scanned). Selection now interleaves discovery / validation and skips scanned items (scripts/ext14_scan.py select_subset; files scan_<cell>_ext<k>). Withdrawn and rescanning mixtral_bos e1_e2a, e3_a2e, e1p_a2e, e1p_e2a, rsite_e1_a2e (their CASES READY / BEHAVIOUR lines of 21:35Z are void; they are re-registered after the scan); the qwen3 extension scans had not started and use the fixed selection. Unaffected registrations: mixtral_bos e1_a2e (val 90), e3p3_a2e (80), sc_agree (86), e2_* / sc_conflict_* (behaviour only).
2026-10-16T21:44:52Z [p6-engine] engine update merged: PrefillSpec.route_mask may knock out the Qwen2-57B shared expert (expert 64, route_mask_mode zero; reroute raises ValueError; inherited by spawns with route_mask_inherit); = transformers (hook zeroing mlp.shared_expert) to fp32 precision on the tiny Qwen2-MoE; regression identical. MODEL READY qwen2_57b follows its verification.
2026-10-16T21:56:38Z [p6-data] CASES READY e1_e2a/qwen3 n_val=128
2026-10-16T21:56:39Z [p6-data] CASES READY e3p3_a2e/qwen3 n_val=70
2026-10-16T21:56:40Z [p6-data] CASES READY e3_a2e/qwen3 n_val=84
2026-10-16T21:56:40Z [p6-data] CASES READY e1p_a2e/qwen3 n_val=128
2026-10-16T21:56:42Z [p6-data] CASES READY e1p_e2a/qwen3 n_val=128
2026-10-16T21:56:42Z [p6-data] BEHAVIOUR ONLY e2_a2e/qwen3: 0 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 0, copied word (copy trap) wins 827; pair rates margin 0.00 vs 0.59
2026-10-16T21:56:43Z [p6-data] BEHAVIOUR ONLY e2_e2a/qwen3: 6 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 12, copied word (copy trap) wins 9; pair rates margin 0.03 vs 0.02
2026-10-16T21:56:44Z [p6-data] CASES READY sc_agree_a2e/qwen3 n_val=128
2026-10-16T21:56:44Z [p6-data] CASES READY sc_conflict_stmt_a2e/qwen3 n_val=72
2026-10-16T21:56:48Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/qwen3: 12 pairs < 64 pooled (insufficient); items 1843: target answer wins in every order 10, statement wins 167; pair rates margin 0.01 vs 0.20
2026-10-16T22:03:02Z [p6-data] BEHAVIOUR ONLY e0_a2e/mixtral_bos: 10 pairs < 64 pooled (insufficient); items 32: target answer wins in every order 5, other answer wins 0; pair rates margin 0.30 vs 0.00
2026-10-16T22:03:02Z [p6-data] BEHAVIOUR ONLY e0_e2a/mixtral_bos: 8 pairs < 64 pooled (insufficient); items 31: target answer wins in every order 4, other answer wins 0; pair rates margin 0.18 vs 0.00
2026-10-16T22:03:02Z [p6-data] BEHAVIOUR ONLY aagr_a2e/mixtral_bos: 20 pairs < 64 pooled (insufficient); items 31: target answer wins in every order 10, other answer wins 0; pair rates margin 0.44 vs 0.02
2026-10-16T22:03:02Z [p6-data] REVIEW aagr_e2a/mixtral_bos: order gap 0.23 > 0.10 (pass rates by order {1: 0.2, 2: 0.4333})
2026-10-16T22:03:02Z [p6-data] BEHAVIOUR ONLY aagr_e2a/mixtral_bos: 12 pairs < 64 pooled (insufficient); items 30: target answer wins in every order 6, other answer wins 0; pair rates margin 0.32 vs 0.00
2026-10-16T22:03:03Z [p6-data] BEHAVIOUR ONLY acon_a2e/mixtral_bos: 0 pairs < 64 pooled (insufficient); items 12: target answer wins in every order 0, prior wins 0; pair rates margin 0.00 vs 0.00
2026-10-16T22:03:03Z [p6-data] BEHAVIOUR ONLY acon_e2a/mixtral_bos: 0 pairs < 64 pooled (insufficient); items 12: target answer wins in every order 0, prior wins 0; pair rates margin 0.04 vs 0.00
2026-10-16T22:05:54Z [p6-data] IND PILOT qwen3 correct-both/margin/gap: I0 0.77/0.35/+0.03; I1 0.18/0.03/+0.00; I2 0.47/0.12/-0.00; I3 0.69/0.34/-0.03; I4 0.05/0.00/+0.00 || mixtral_bos correct-both/margin/gap: I0 0.43/0.10/-0.01; I1 0.77/0.35/-0.03; I2 0.77/0.34/-0.02; I3 0.68/0.33/+0.02; I4 0.86/0.55/-0.06 -> rule gives I2 (data/dial/qa/ind_pilot.md); l_ind is rebuilt in it after '[coordinator] IND <frame>' or in 30 min
2026-10-16T22:20:55Z [p6-engine] qwen2_7b verification FAILED (gate): see logs/ext14_engine_gate_qwen2_7b.log
2026-10-16T22:20:55Z [p6-engine] MODEL READY qwen3_4b (gate PASS: results/verify_ext14_qwen3_4b.json results/verify_ext14_qwen3_4b_perlayer.json; rescue corr 0.99306, spawn max |dDelta| 0.375)
2026-10-16T22:20:55Z [p6-engine] MODEL READY qwen3_8b (gate PASS: results/verify_ext14_qwen3_8b.json results/verify_ext14_qwen3_8b_perlayer.json; rescue corr 0.99023, spawn max |dDelta| 0.375)
2026-10-16T22:20:55Z [p6-engine] qwen3_1p7b verification FAILED (gate): see logs/ext14_engine_gate_qwen3_1p7b.log
2026-10-16T22:23:02Z [p6-data] CASES READY e1_e2a/mixtral_bos n_val=80 (pooled)
2026-10-16T22:23:03Z [p6-data] CASES READY e3_a2e/mixtral_bos n_val=113 (pooled)
2026-10-16T22:23:03Z [p6-data] BEHAVIOUR ONLY e1p_a2e/mixtral_bos: 44 pairs < 64 pooled (insufficient); items 1110: target answer wins in every order 55, other answer wins 0; pair rates margin 0.12 vs 0.00
2026-10-16T22:23:03Z [p6-data] CASES READY e1p_e2a/mixtral_bos n_val=110 (pooled)
2026-10-16T22:23:04Z [p6-data] CASES READY rsite_e1_a2e/mixtral_bos n_val=128
2026-10-16T22:32:12Z [p6-engine] qwen3_14b verification FAILED (no fresh results/verify_ext14_qwen3_14b.json): see logs/ext14_engine_verify_qwen3_14b.log
2026-10-16T22:41:12Z [p6-engine] qwen2_57b verification FAILED (gate): see logs/ext14_engine_gate_qwen2_57b.log
2026-10-16T22:49:41Z [p6-data] CASES READY l_ind/qwen3 n_val=66 (pooled)
2026-10-16T22:52:44Z [p6-data] BASE READY l_bind/qwen3
2026-10-16T22:55:18Z [p6-data] CASES READY l_ind/mixtral_bos n_val=128
2026-10-16T23:19:25Z [p6-data] BASE READY e1_a2e/qwen3
2026-10-16T23:29:41Z [p6-analysis] T2 expert done e1_a2e/qwen3: selected L37E032 (pattern A, Spec +0.21 [+0.16, +0.27]); pop top-3 ['L37E032', 'L44E116', 'L43E070']
2026-10-16T23:45:39Z [p6-analysis] T2 ab done e1_a2e/qwen3: all-MoE ceiling -0.17 [-0.21, -0.14]; k80 greedy / oracle / random 1.0/1.0/1.0
2026-10-16T23:53:30Z [p6-analysis] T2 ci1 done e1_a2e/qwen3: top heads L40H2 +0.288, L42H10 +0.243, L39H27 +0.125
2026-10-17T00:25:33Z [p6-analysis] T2 ci2 done e1_a2e/qwen3: mixed greedy r(20) 0.93, heads in first 10 9.6
2026-10-17T00:28:43Z [p6-data] BASE READY e1_a2e/mixtral_bos
2026-10-17T00:34:18Z [p6-analysis] T2 ko done e1_a2e/qwen3: knockout F selected L37E032 +0.06 [+0.05, +0.08]; top-10 0.1449 vs random 0.0079
2026-10-17T00:39:00Z [p6-analysis] T2 expert done e1_a2e/mixtral_bos: selected L17E007 (pattern A, Spec +0.21 [+0.13, +0.28]); pop top-3 ['L17E007', 'L15E006', 'L14E005']
2026-10-17T01:03:35Z [p6-analysis] T2 ab done e1_a2e/mixtral_bos: all-MoE ceiling +0.33 [+0.28, +0.39]; k80 greedy / oracle / random 2.0/3.0/48.0
2026-10-17T01:09:03Z [p6-analysis] T2 ci1 done e1_a2e/mixtral_bos: top heads L13H11 +0.198, L19H8 +0.176, L16H1 +0.143
2026-10-17T01:31:10Z [p6-data] BASE READY e1_e2a/qwen3
2026-10-17T01:47:28Z [p6-analysis] T2 ci2 done e1_a2e/mixtral_bos: mixed greedy r(20) 1.17, heads in first 10 7.1
2026-10-17T01:48:23Z [coordinator] RESUME after session limit (~21:45Z-01:45Z; all four agents died, detached chains survived: Stage-1 tier-1 chain, tier-2 chain, C1 chain (done)). Resumed p6-engine (failed gates qwen2_57b routing 0.08/0.14, qwen2_7b rescue r 0.983, qwen3_14b no JSON, qwen3_1p7b r 0.989), p6-analysis (ext14_all.py None-format crash 01:47Z), p6-data (Stage-2 mistral7b chain gone -> restart; qwen3_4b/8b Stage 2; Mixtral Dial A pool tiny), p6-circuit (C1 done -> analysis; C2 smoke fix; C3). IND I2 confirmed post hoc (I3 excluded: STR = final token).
2026-10-17T01:48:51Z [p6-circuit] C1 DONE (results/tables/ext14ci_c1_neurons.md, ext14ci_c1_agreement.md, figures/ext14ci_c1_curves.png; summary key c1): neurons whose joint patch restores 50 / 80 % of the expert's own patch (per-case neuron DLA ranking, validation): Qwen3 L44E069 1.0 / 2.1, L42E115 1.3 / 4.3, L41E117 1.1 / 2.7, L37E032 (indirect, direct share 0.01) 25 / 511 by DLA but 2.3 / 33 by magnitude; Mixtral BOS L19E002 1.6 / 6.7, L21E001 1.2 / 3.8, L18E001 3.2 / 9.9, L20E000 4.1 / 17 (random order: ~590 / ~10,300) -> N1 holds (<= 50 of 768; L37E032 only with the magnitude score), N2 holds (<= 200 of 14,336). Top neurons are case-specific (top-10 Jaccard across cases 0.01-0.14; a fixed discovery set needs 8-6,145 neurons). Mistral-7B dense analogue (MLP L18-L21 on the Mixtral items, margin-passing rows): 80 % of the MLP-layer rescue with 1.2-3.4 neurons (CounterFact), 7-19 (WinoGrande); MLP sweep argmax L21 for both. Upcycling: Mixtral L20E000's top-10 WinoGrande neurons are Mistral L20 MLP ranks 1,2,3,5,15,…,8,9,7,4 under the identity map (8/10 shared, chance 0.01); CounterFact experts 5-7/10; per-neuron population DLA r 0.71-0.84. Exact single-neuron oracle for the Qwen3 experts runs in the C2 chain.
2026-10-17T01:50:01Z [p6-analysis] resumed after the session limit. FIX ext14_all.py crash (01:03-01:47, TypeError formatting None): every optional number now formatted None/NaN-safe (moetrace.ext14_analysis.fnum), every table block / section runs guarded (a failing block is logged, the others are written), CounterFact anchors read from registry anchor_runs.sweep_attention (the donor-level run_dir failed to load). Re-run OK: 8 cells, all tables / figures / sections written.
2026-10-17T01:50:32Z [p6-data] RESUMED from disk (no GPU work redone). (1) Mistral-7B Stage-2 scans had completed before the stop (probes 21:05, Set-A + Set-C cells 22:11, l_cf 22:21; the chain logs to logs/ext14_base_chain.log, so its .out is empty by design); now queued: its l_ind (I2) scan and extension scans (11 WinoGrande cells). Mistral-7B is weak at attribute -> entity in P3: E1-a2e 20 % margin pairs, 23 of 571 core items pass both orders (6 association-neutral; v2 responds in 43 % of triggers, so neutral = 42 % of items) -> E1-a2e will likely be behaviour only (or pooled after extension). (2) qwen3_4b / qwen3_8b Stage-2 scans started (scripts/ext14_chain_base_stage2b.sh: probes -> 16 cells -> CounterFact STR filter -> l_cf), nohup setsid. (3) Mixtral Dial A: behaviour only, reasons in data/dial/build_report.md (36 % of controlled items multi-token in the 32k vocab; Mixtral's v2 priors weak / incoherent: 12 of 243 items with strength >= 1 vs Qwen3 165 of 328; the in-frame E0 prior agrees: 20 items >= 1, 8 pass E0 both orders; WinoGrande adds < 20); a threshold of 0.5 (33 items) would no longer be a strong-prior set. (4) IND I2 applied (l_ind registered 22:49-22:55).
2026-10-17T01:51:45Z [p6-data] Stage-2 orchestrators armed (nohup setsid; scripts/ext14_chain_base_s2.sh <proto>; pids 2026916-8) for mistral7b_bos, qwen3_4b, qwen3_8b: wait for the model's scans -> extension scans -> case sets (Set A 15 cells incl. e3p3_a2e, l_cf / l_ioi of the model; Set C behaviour only by design; twin preference for the Stage-1 counterpart's items) -> smoke tier 1 on the first registered cell (base analysis T1-T5 must write BASE READY; minutes per stage posted as '[p6-data] SMOKE <proto> ...') -> full tier-1 chain. qwen2_7b / qwen2_57b / qwen3_14b / qwen3_1p7b wait for MODEL READY.
2026-10-17T01:55:35Z [p6-analysis] T2 ko done e1_a2e/mixtral_bos: knockout F selected L17E007 -0.01 [-0.03, +0.01]; top-10 0.1917 vs random -0.0044
2026-10-17T01:56:00Z [p6-analysis] tier-2 chain v3 started (pid 2117872; v2 stopped at its idle point after T2 ko e1_a2e/mixtral_bos, log logs/ext14_t2_chain_v2.log): pooled tier-2 cells (e1_e2a/mixtral_bos) get the 50 / 50 split by src_pair_id (random.Random(2026); selection half = discovery, evaluation half = validation; mirror case_sets.json + case_sets_t2.json), every tier-2 number of such a cell flagged 'pooled-split, n = <eval pairs>'. E2 reported as a behavioural level (results/tables/ext14_behaviour_rates.md: target vs copy-trap rates per direction and degree_adv / antonym_type / names / order stratum; Qwen3 a2e copy trap 0.59 [0.57, 0.61] by the margin rule). Now running: tier 2 e1_e2a/qwen3 (expert singles).
2026-10-17T01:57:31Z [p6-engine] resumed after the session limit. Diagnosis so far: qwen2_57b MoE block = transformers to fp32 precision on real layer-1 weights (CPU fp32: same routed sets on all tokens, output relerr 4e-9); its routers are very flat (top-8 hold ~13 % of the mass, p8 - p9 gap ~1e-5 on random inputs), so bf16 routing ties are expected -> the per-layer routing check moves to a transformers bf16-vs-fp32 noise floor. qwen3_14b: light plan had non-increasing multi layers (fixed). New checks (scripts/ext14_engine_chain_models3.sh, log logs/ext14_engine_chain_models3.log): chain mode (transformers layers chained one at a time in bf16 and fp32 vs engine bf16 / fp32; no full-model load), fp32 reference layer in the per-layer mode, full mode in fp32 for qwen2_7b (offloaded) and qwen3_1p7b; order qwen2_57b, qwen2_7b, qwen3_14b, qwen3_1p7b
2026-10-17T02:07:09Z [coordinator] SCOPE CUT (user): default tier 1 = scan + sweep + joint + direct (no grid / heads); heads only for R-causal (e3_e2a) and <= 2 C3 cells per model; tier 2 only the finished e1_a2e cells (cancelled for e1_e2a and Qwen2-57B; D6 via T3 routed-only / shared-only joint patches); R-causal minimal. Plan updated (RESEARCH_PLAN 'Scope cut'); relayed to p6-data / p6-analysis / p6-circuit.
2026-10-17T02:08:35Z [p6-data] BEHAVIOUR ONLY e1_a2e/mistral7b_bos: 38 pairs < 64 pooled (insufficient); items 1586: target answer wins in every order 47, other answer wins 0; pair rates margin 0.17 vs 0.00
2026-10-17T02:08:35Z [p6-data] BEHAVIOUR ONLY e1_e2a/mistral7b_bos: 34 pairs < 64 pooled (insufficient); items 1572: target answer wins in every order 52, other answer wins 10; pair rates margin 0.09 vs 0.03
2026-10-17T02:08:35Z [p6-data] CASES READY e3p3_a2e/mistral7b_bos n_val=106 (pooled)
2026-10-17T02:08:36Z [p6-data] CASES READY e3_a2e/mistral7b_bos n_val=111 (pooled)
2026-10-17T02:08:36Z [p6-data] CASES READY e3_e2a/mistral7b_bos n_val=128
2026-10-17T02:08:36Z [p6-data] BEHAVIOUR ONLY e1p_a2e/mistral7b_bos: 4 pairs < 64 pooled (insufficient); items 1110: target answer wins in every order 5, other answer wins 0; pair rates margin 0.08 vs 0.00
2026-10-17T02:08:36Z [p6-data] BEHAVIOUR ONLY e1p_e2a/mistral7b_bos: 50 pairs < 64 pooled (insufficient); items 1108: target answer wins in every order 58, other answer wins 1; pair rates margin 0.09 vs 0.00
2026-10-17T02:08:37Z [p6-data] BEHAVIOUR ONLY e2_a2e/mistral7b_bos: 0 pairs < 64 pooled (insufficient); items 1586: target answer wins in every order 0, copied word (copy trap) wins 3; pair rates margin 0.00 vs 0.02
2026-10-17T02:08:37Z [p6-data] BEHAVIOUR ONLY e2_e2a/mistral7b_bos: 20 pairs < 64 pooled (insufficient); items 1572: target answer wins in every order 25, copied word (copy trap) wins 1; pair rates margin 0.04 vs 0.00
2026-10-17T02:08:37Z [p6-data] CASES READY l_ind/mistral7b_bos n_val=128
2026-10-17T02:08:37Z [p6-data] CASES READY l_bind/mistral7b_bos n_val=128
2026-10-17T02:08:37Z [p6-data] CASES READY l_ant/mistral7b_bos n_val=126
2026-10-17T02:08:37Z [p6-data] CASES READY l_prop/mistral7b_bos n_val=128
2026-10-17T02:08:37Z [p6-data] CASES READY l_cf/mistral7b_bos n_val=98
2026-10-17T02:08:38Z [p6-data] CASES READY l_ioi/mistral7b_bos n_val=128
2026-10-17T02:08:39Z [p6-data] BEHAVIOUR ONLY sc_agree_a2e/mistral7b_bos (by design, Stage-2 Set C): items 1644: target answer wins in every order 69, other wins 0; pair rates margin 0.11 vs 0.00
2026-10-17T02:08:39Z [p6-data] BEHAVIOUR ONLY sc_conflict_stmt_a2e/mistral7b_bos (by design, Stage-2 Set C): items 1644: target answer wins in every order 4, event wins 3; pair rates margin 0.02 vs 0.01
2026-10-17T02:08:39Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/mistral7b_bos (by design, Stage-2 Set C): items 1644: target answer wins in every order 3, statement wins 4; pair rates margin 0.01 vs 0.02
2026-10-17T02:08:48Z [p6-circuit] C3 scope cut acknowledged: stopped my C3 chain (it was about to run new sweeps / expert / head singles on 10 tasks per model; the running CounterFact relation-build job p6ci-c3-cfbuild-qwen3 was killed, nothing used). C3 now built from existing rows only (Phase-3/4/5 CF / IOI / WinoGrande heads + experts, Phase-6 e1_a2e tier-2, e1_e2a heads, per-expert DLA of tier-1 cells); NEED HEADS requests only if unavoidable.
2026-10-17T02:09:02Z [p6-data] SCOPE CUT applied: per-cell tier 1 = sweep (metrics) -> joint (all-MoE / all-MLP M) -> DLA -> direct split; heads only for e1_a2e (done) and e3_e2a in qwen3 / mixtral_bos and any '[p6-circuit] NEED HEADS <cell>/<proto>' line (scripts/ext14_jobs.py reads them); no new grids (kept: e1_a2e both, e1_e2a qwen3, l_bind qwen3); qwen2_57b adds joint_shared (scripts/ext14_scan_joint_shared.py: routed-only = coalition_set of experts 0..63 at every layer, shared-only = expert 64 at every layer, next to all-MoE, both directions; summarised as w4_shared in base_summary.json). BASE READY now needs W2 + W4 only. The Stage-1 chain was stopped while its next job was still queued (nothing killed mid-run) and restarted (scripts/ext14_chain_base.sh, nohup setsid); Stage-2 orchestrators pick up the new job list. Measured GPU minutes per cell (sweep / joint / DLA / direct, from logs/gpu_queue.log): Qwen3 2.0 / 1.2 / 1.3 / 1.2 = 5.7 min, Mixtral 3.4 / 1.9 / 1.9 / 1.8 = 9 min (+ heads 2.8 / 3.5 where needed); dense 7-8B expected ~2-3 min, Qwen3-4B ~1.5 min (calibrated by each model's smoke cell). Remaining Stage-1 tier-1 cells: qwen3 16, mixtral_bos 11 -> ~1.6 + 1.7 GPU-h.
2026-10-17T02:09:31Z [p6-analysis] SCOPE CUT applied: tier-2 chain v3 stops after the running p6an-expert-e1_e2a-qwen3 (stop file; expert singles kept for C3, no selection / add-back / circuit / knockout / writer on e1_e2a or qwen2_57b); a successor chain (scripts/ext14_t2_chain.py --no-t2) runs only R-causal + the analysis refresh. R-causal minimal: cells e1_a2e / e3_e2a x qwen3 / mixtral_bos; top-3 heads by discovery single-head rescue (e3_e2a heads from p6-data's base run), top-3 experts (e1_a2e: tier-2 singles; e3_e2a: Phase-5 p5_dir_opt_* expert rows); zero-mode knockouts (heads and experts), 3 matched random draws each; only the T2 sweep + T3 joint re-run. D6 will come from p6-data's T3 joint patches (all-MoE / routed-only / shared-only) + DLA, no Qwen2-57B add-back (scripts/ext14_t2_s2_chain.py not armed).
2026-10-17T02:11:37Z [p6-circuit] NEED HEADS e1_e2a/mixtral_bos (the second SIZE/STATE task for Mixtral: the only cell with the size / state attribute stated; Qwen3 has e1_e2a heads, Mixtral has none). No other head or expert requests: C3 uses the existing Phase-3/4/5 CF / IOI / WinoGrande rows, Phase-6 e1_a2e tier 2 and e1_e2a (Qwen3) heads; GPU only for the C3 validation (prefill knockouts, add-back, edges).
2026-10-17T02:14:44Z [p6-analysis] chain v4 started: scripts/ext14_t2_chain.py --no-t2 (pid 2526571; R-causal + analysis refresh only; v3 log logs/ext14_t2_chain_v3.log). R-causal started with e1_a2e/qwen3 (plan results/p6_causal_e1_a2e_qwen3/plan.json).
2026-10-17T02:15:27Z [p6-circuit] NEED HEADS cf_country/qwen3 and cf_country/mixtral_bos (COUNTRY has only 6 + 12 CounterFact validation cases with head singles in the existing rows (P17 / P27+P495), too few for a second task; I build CounterFact STR pair sets for P17, P27+P495 and the control P103 (prefill-only margin pass), run head singles at the 5 top CounterFact attention layers on the selection half only, and score experts by per-expert DLA from one prefill pass, no expert singles; ~10 GPU-min Qwen3, ~15 Mixtral, small jobs). With e1_e2a/mixtral_bos this is 1 request for Qwen3 and 2 for Mixtral.
2026-10-17T02:36:06Z [p6-engine] MODEL READY qwen2_57b (gate PASS: results/verify_ext14_qwen2_57b_chain.json results/verify_ext14_qwen2_57b_perlayer.json results/verify_ext14_tiny_qwen2_moe.json results/verify_ext14_tiny_qwen2_moe_perlayer.json; chain eng_bf16__hf_fp32: |dDelta| mean 3.99 max 6.95, rank equal 0.36, routing agreement mean 0.076 min 0.000)
2026-10-17T02:36:32Z [p6-engine] WARNING qwen2_57b (read before using it): the engine is exact (engine fp32 = transformers fp32 on real weights: |dDelta| <= 7e-5, routing identical at all 28 layers, sanity 5/5 rank 1) and engine bf16 = transformers bf16 within transformers' own bf16 noise (gate PASS above). BUT Qwen2-57B-A14B itself is numerically fragile in bf16: its routers are extremely flat (top-8 of 64 hold ~13 % of the mass, near-ties everywhere), so bf16 rounding changes the routed sets almost everywhere. transformers bf16 vs transformers fp32 on the same prompts: routed-set agreement 0.08 (mean over layers and positions), |dDelta| mean 3.9 (max 7.0), sanity answers rank [1, 1, 47, 1, 40874] in transformers bf16 (engine bf16 [1, 1, 50, 1, 86]) vs all rank 1 in fp32. Phase-6 Qwen2-57B results in bf16 would describe bf16 rounding artefacts as much as the model. Testing now whether fp32 router logits (rest bf16) restore fp32 behaviour; the coordinator should decide the Qwen2-57B protocol (bf16 as the rule says, fp32 router, or full fp32 — the engine runs 57B in fp32 on the GPU, ~1.2x the bf16 pass time for small batches, tight memory). Details: results/verify_ext14_qwen2_57b_chain.json, logs/ext14_engine_gate3_qwen2_57b.log
2026-10-17T02:37:10Z [coordinator] Qwen2-57B precision decision rule: the engine is exact (fp32 = transformers fp32); the model is bf16-fragile (flat routers; transformers bf16 vs fp32 routing agreement 0.08, sanity ranks 47 / 40874). Preferred protocol = fp32 router logits only (adopt if routed-set agreement vs full fp32 >= 0.9, sanity 5/5 rank 1, rescue corr >= 0.99), else full fp32 activations; documented as a model-specific protocol (raises precision, no quantization); models.py flag; p6-data holds Qwen2-57B tier 1 until '[p6-engine] PROTOCOL qwen2_57b'.
2026-10-17T02:37:52Z [p6-data] Qwen2-57B held: the MODEL READY watcher was replaced before it reacted to 02:36Z (nothing started for qwen2_57b); the new watcher (scripts/ext14_chain_base_ready2.sh, nohup setsid) starts qwen2_57b only on '[p6-engine] PROTOCOL qwen2_57b ...', the others on MODEL READY; runners take precision flags from moetrace/models.py at run time.
2026-10-17T02:38:11Z [p6-engine] stopped chain3 while its qwen2_7b job waited for the GPU lock (coordinator decision 02:4xZ); queued p6eng-q57-router (transformers chain: fp32 vs bf16 vs bf16 + fp32 router logits on Qwen2-57B). Next: engine protocol option router_fp32 (models.py flag), merge + regression, then the qwen2_57b protocol check and a new chain for qwen2_7b / qwen3_14b / qwen3_1p7b
2026-10-17T02:49:35Z [p6-data] CORRECTION to 02:37:52Z: the v2 watcher DID start Qwen2-57B at 02:37:51Z, because its pattern '[p6-engine] PROTOCOL qwen2_57b' also matched the quoted text in the coordinator's 02:37:10Z line (and in mine). Cancelled before any GPU work: the stage2b / s2 chains and the waiting gpu_queue job ext14-scan-qwen2_57b-probes were killed (no START line in logs/gpu_queue.log; no results/dial_scan_qwen2_57b files), nothing to mark VOID_bf16. New watcher scripts/ext14_chain_base_ready3.sh (nohup setsid) counts only lines that START with '<UTC> [p6-engine] PROTOCOL qwen2_57b' / '<UTC> [p6-engine] MODEL READY <proto>' (checked: qwen3_4b ready, qwen2_57b / qwen2_7b / qwen3_14b not ready).
2026-10-17T03:00:52Z [p6-engine] qwen2_57b: fp32 router logits alone do NOT restore fp32 behaviour (transformers chain, 6 unit + 5 sanity prompts: routed-set agreement with fp32 0.19 (plain bf16: 0.08), |dDelta| vs fp32 mean 3.9, sanity ranks [1, 1, 42, 1, 124639] vs fp32 all rank 1; results/verify_ext14_qwen2_57b_router.json). Per-layer evidence: given the SAME input, one bf16 layer's routed sets differ from the fp32 layer's at ~98 % of positions at layer 1 although its update differs by only 1 %: the routers are nearly uniform, so any bf16 rounding upstream of the router flips them. By the coordinator's rule this points to full fp32 activations; measuring now (job p6eng-v4-qwen2_57b): engine bf16 and bf16 + fp32 router vs engine fp32 on a T2-like plan (rescue r, attention share) + fp32 pass time and peak memory. PROTOCOL line follows.
2026-10-17T03:01:21Z [coordinator] Qwen2 twins precision: fp32 router alone fails for Qwen2-57B (routing agreement 0.19, sanity rank 124639) -> by the rule full fp32 activations for Qwen2-57B; Qwen2-7B also fp32 so precision is not a twin confound; precision effect quantified once on one cell (bf16 vs fp32, both twins); models.py dtype flags; engine to post one protocol line per model (watchers match only lines starting with the engine tag).
2026-10-17T03:10:13Z [p6-engine] NOTE p6-data / p6-analysis: models.py now carries a numerics protocol for the Qwen2 twins ('act_dtype': 'fp32' for qwen2_7b and qwen2_57b, coordinator decision 03:1xZ); Engine(repo) applies it automatically (fp32 weights upcast from the bf16 checkpoint + fp32 activations; PassResult.extra['engine_protocol'] records it; explicit Engine(..., dtype=) overrides). Do not start Qwen2 runs before the '[p6-engine] PROTOCOL <proto> fp32' lines. Known bf16 hard-codes in runners: scripts/ext7_wino_dla.py:89 casts the residual to bf16 before the final norm (DLA readout only, small precision loss in fp32 runs); moetrace/ext5_subject.py (T4 grid) allocates bf16 wavefront rows (would crash with an fp32 engine; grids are out of scope now). Row budgets for Qwen2-57B fp32 must shrink (~20 GB of fp32 weights resident on the GPU); measured budgets follow with the PROTOCOL line.
2026-10-17T03:11:23Z [p6-data] BASE READY e1_e2a/mixtral_bos
2026-10-17T03:12:06Z [p6-data] NOTE / decision point for the dense twin (no action taken): Mistral-7B passes few E1-family items, and the association-neutral rule removes most of them: items passing both orders (all strata / own-neutral / Mixtral-neutral / either) e1_a2e 47 / 19 / 20 / 28, e1_e2a 52 / 17 / 20 / 30, e1p_e2a 58 / 25 / 30 / 41 (core + extension scanned). Under the current rule these cells are behaviour only (< 32 items = < 64 pooled pairs). Option: for Stage-2 models, run E1 cells on ALL strata (pooled 94-116 pairs) with the association stratum as a covariate. Your call; Mixtral / Qwen3 sets stay neutral. Mistral-7B tier 1 meanwhile runs on e3p3_a2e / e3_a2e (pooled), e3_e2a, the ladder and l_cf / l_ioi.
2026-10-17T03:19:29Z [coordinator] Decision (dense-twin E1 items): Stage-2 E1-family cells run on all association strata (<cell>_all, association class as stratum) when the neutral set is insufficient; matching e1_a2e_all / e1_e2a_all added for mixtral_bos and qwen3 (twin / series comparisons on comparable items, minimal tier 1, ~30 GPU-min); neutral Stage-1 cells stay primary for the dial predictions.
2026-10-17T03:20:32Z [p6-data] CASES READY e1_a2e_all/mixtral_bos n_val=128
2026-10-17T03:20:38Z [p6-data] CASES READY e1_e2a_all/mixtral_bos n_val=110
2026-10-17T03:21:00Z [p6-data] CASES READY e1_a2e_all/qwen3 n_val=128
2026-10-17T03:21:01Z [p6-data] CASES READY e1_e2a_all/qwen3 n_val=128
2026-10-17T03:21:55Z [p6-data] CASES READY e1_a2e_all/mixtral_bos n_val=128
2026-10-17T03:21:56Z [p6-data] CASES READY e1_e2a_all/mixtral_bos n_val=110
2026-10-17T03:21:59Z [p6-data] CASES READY e1_a2e_all/qwen3 n_val=128
2026-10-17T03:22:01Z [p6-data] CASES READY e1_e2a_all/qwen3 n_val=128
2026-10-17T03:22:38Z [p6-data] CASES READY e1_a2e_all/mistral7b_bos n_val=94 (pooled)
2026-10-17T03:22:38Z [p6-data] CASES READY e1_e2a_all/mistral7b_bos n_val=104 (pooled)
2026-10-17T03:22:38Z [p6-data] BEHAVIOUR ONLY e1p_a2e_all/mistral7b_bos: 10 pairs < 64 pooled (insufficient); items 1110: target answer wins in every order 5, other answer wins 0; pair rates margin 0.08 vs 0.00
2026-10-17T03:22:39Z [p6-data] CASES READY e1p_e2a_all/mistral7b_bos n_val=116 (pooled)
2026-10-17T03:23:18Z [p6-data] ALL-STRATA cells done per your 03:15Z decision: Stage-1 e1_a2e_all / e1_e2a_all registered for mixtral_bos (128 / 110 val pairs; 27 items shared with Mistral-7B, i.e. every item passing in both) and qwen3 (128 / 128; all selected items also pass in Qwen3-4B / 8B), chain started (minimal tier 1); mistral7b_bos e1_a2e_all 94 (pooled), e1_e2a_all 104 (pooled), e1p_e2a_all 116 (pooled), e1p_a2e_all behaviour only (10 pairs); chain started. Watchers (scripts/ext14_chain_base_all.sh, nohup setsid) add the _all cells of qwen3_4b / qwen3_8b / qwen2_7b / qwen2_57b / qwen3_14b after their Set-A case sets when the neutral set is insufficient. Pairs carry assoc_own / assoc_counterpart (+ stratum_neutral_* flags, also as strata in base_summary.json). Twin-preferred items now come before core items for _all and Stage-2 cells (mistral7b Set A of 02:08Z kept core-first). Build report updated.
2026-10-17T03:36:44Z [p6-engine] qwen2_57b fp32-router protocol check finished: logs/ext14_engine_gate4_qwen2_57b.log (decision follows)
2026-10-17T03:37:19Z [p6-engine] qwen2_57b precision effect (T2-like plan: layer / attn_layer / shared expert at all 28 layers + block, 6 WinoGrande STR units; results/verify_ext14_qwen2_57b_vsfp32.json, _r32_vsfp32.json): single-layer rescues of the bf16 engine vs the fp32 engine (= transformers fp32) correlate at r 0.10 (bf16 + fp32 router: 0.26), mean |d rescue| 0.66 vs mean |fp32 rescue| 0.32 (attn) / 0.72 (MoE); final-position routed sets agree in 0.6 % of (layer, row); per-unit attention shares bf16 vs fp32 e.g. 0.37 / 0.25, 0.07 / 0.16. => bf16 Qwen2-57B measurements are not usable; fp32 confirmed. fp32 cost: pass 168 s vs 132 s bf16 (6 units, 2x12 prefill rows, ~520 spawn rows), peak GPU memory 19.1 GB vs 9.6 GB (fp32 weights of two layers + embeddings resident). Per-row memory from the 64-unit e1_a2e precision run (queued) -> row budgets + PROTOCOL lines.
2026-10-17T04:03:04Z [p6-engine] MODEL READY qwen2_7b (gate PASS: results/verify_ext14_qwen2_7b_fp32.json results/verify_ext14_qwen2_7b_noise.json results/verify_ext14_qwen2_7b_chain.json results/verify_ext14_qwen2_7b_perlayer.json results/verify_ext14_qwen2_7b_vsfp32.json ; log logs/ext14_engine_gate4_qwen2_7b.log)
2026-10-17T04:06:37Z [p6-data] CASES READY e1_a2e/qwen3_4b n_val=128
2026-10-17T04:06:38Z [p6-data] CASES READY e1_e2a/qwen3_4b n_val=128
2026-10-17T04:06:38Z [p6-data] CASES READY e3p3_a2e/qwen3_4b n_val=76
2026-10-17T04:06:38Z [p6-data] CASES READY e3_a2e/qwen3_4b n_val=78
2026-10-17T04:06:38Z [p6-data] CASES READY e3_e2a/qwen3_4b n_val=128
2026-10-17T04:06:39Z [p6-data] CASES READY e1p_a2e/qwen3_4b n_val=128
2026-10-17T04:06:39Z [p6-data] CASES READY e1p_e2a/qwen3_4b n_val=120
2026-10-17T04:06:39Z [p6-data] BEHAVIOUR ONLY e2_a2e/qwen3_4b: 0 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 0, copied word (copy trap) wins 785; pair rates margin 0.00 vs 0.60
2026-10-17T04:06:39Z [p6-data] BEHAVIOUR ONLY e2_e2a/qwen3_4b: 2 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 4, copied word (copy trap) wins 12; pair rates margin 0.01 vs 0.02
2026-10-17T04:06:39Z [p6-data] CASES READY l_ind/qwen3_4b n_val=128
2026-10-17T04:06:40Z [p6-data] CASES READY l_bind/qwen3_4b n_val=128
2026-10-17T04:06:40Z [p6-data] CASES READY l_ant/qwen3_4b n_val=126
2026-10-17T04:06:40Z [p6-data] CASES READY l_prop/qwen3_4b n_val=128
2026-10-17T04:06:40Z [p6-data] CASES READY l_cf/qwen3_4b n_val=83
2026-10-17T04:06:40Z [p6-data] CASES READY l_ioi/qwen3_4b n_val=128
2026-10-17T04:06:41Z [p6-data] BEHAVIOUR ONLY sc_agree_a2e/qwen3_4b (by design, Stage-2 Set C): items 1843: target answer wins in every order 784, other wins 0; pair rates margin 0.57 vs 0.00
2026-10-17T04:06:42Z [p6-data] BEHAVIOUR ONLY sc_conflict_stmt_a2e/qwen3_4b (by design, Stage-2 Set C): items 1843: target answer wins in every order 350, event wins 1; pair rates margin 0.32 vs 0.00
2026-10-17T04:06:42Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/qwen3_4b (by design, Stage-2 Set C): items 1843: target answer wins in every order 1, statement wins 350; pair rates margin 0.00 vs 0.32
2026-10-17T04:13:11Z [p6-data] CASES READY e1_a2e/qwen3_8b n_val=128
2026-10-17T04:13:12Z [p6-data] CASES READY e1_e2a/qwen3_8b n_val=118
2026-10-17T04:13:12Z [p6-data] CASES READY e3p3_a2e/qwen3_8b n_val=110
2026-10-17T04:13:12Z [p6-data] CASES READY e3_a2e/qwen3_8b n_val=128
2026-10-17T04:13:12Z [p6-data] CASES READY e3_e2a/qwen3_8b n_val=128
2026-10-17T04:13:13Z [p6-data] CASES READY e1p_a2e/qwen3_8b n_val=128
2026-10-17T04:13:13Z [p6-data] CASES READY e1p_e2a/qwen3_8b n_val=120
2026-10-17T04:13:13Z [p6-data] BEHAVIOUR ONLY e2_a2e/qwen3_8b: 0 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 0, copied word (copy trap) wins 526; pair rates margin 0.00 vs 0.41
2026-10-17T04:13:14Z [p6-data] BEHAVIOUR ONLY e2_e2a/qwen3_8b: 8 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 6, copied word (copy trap) wins 5; pair rates margin 0.03 vs 0.01
2026-10-17T04:13:14Z [p6-data] BEHAVIOUR ONLY l_ind/qwen3_8b: 18 pairs < 64 pooled (insufficient); items 800: target answer wins in every order 9, other answer wins 0; pair rates margin 0.05 vs 0.00
2026-10-17T04:13:14Z [p6-data] CASES READY l_bind/qwen3_8b n_val=80 (pooled)
2026-10-17T04:13:14Z [p6-data] CASES READY l_ant/qwen3_8b n_val=126
2026-10-17T04:13:14Z [p6-data] CASES READY l_prop/qwen3_8b n_val=128
2026-10-17T04:13:14Z [p6-data] CASES READY l_cf/qwen3_8b n_val=95
2026-10-17T04:13:15Z [p6-data] CASES READY l_ioi/qwen3_8b n_val=128
2026-10-17T04:13:16Z [p6-data] BEHAVIOUR ONLY sc_agree_a2e/qwen3_8b (by design, Stage-2 Set C): items 1843: target answer wins in every order 927, other wins 0; pair rates margin 0.63 vs 0.00
2026-10-17T04:13:17Z [p6-data] BEHAVIOUR ONLY sc_conflict_stmt_a2e/qwen3_8b (by design, Stage-2 Set C): items 1843: target answer wins in every order 306, event wins 28; pair rates margin 0.29 vs 0.03
2026-10-17T04:13:18Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/qwen3_8b (by design, Stage-2 Set C): items 1843: target answer wins in every order 28, statement wins 306; pair rates margin 0.03 vs 0.29
2026-10-17T04:13:33Z [p6-data] BASE READY e3p3_a2e/mistral7b_bos
2026-10-17T04:13:34Z [p6-data] SMOKE mistral7b_bos tier 1 on e3p3_a2e OK (BASE READY written): minutes per stage sweep 0.3, joint 0.3, dla 0.3, direct 0.3 | total 1.2
2026-10-17T04:50:23Z [p6-engine] MODEL READY qwen3_14b (gate PASS: results/verify_ext14_qwen3_14b.json results/verify_ext14_qwen3_14b_chain.json results/verify_ext14_qwen3_14b_perlayer.json results/verify_ext14_qwen3_14b_chain.json ; log logs/ext14_engine_gate4_qwen3_14b.log)
2026-10-17T05:24:06Z [p6-engine] MODEL READY qwen3_1p7b (gate PASS: results/verify_ext14_qwen3_1p7b.json results/verify_ext14_qwen3_1p7b_fp32.json results/verify_ext14_qwen3_1p7b_noise.json results/verify_ext14_qwen3_1p7b_chain.json results/verify_ext14_qwen3_1p7b_vsfp32.json results/verify_ext14_qwen3_1p7b_perlayer.json results/verify_ext14_qwen3_1p7b_chain.json ; log logs/ext14_engine_gate4_qwen3_1p7b.log)
2026-10-17T05:46:37Z [p6-data] BASE READY e3p3_a2e/qwen3
2026-10-17T05:52:48Z [p6-data] BASE READY e1_a2e_all/mixtral_bos
2026-10-17T05:53:07Z [p6-data] BASE READY e1_a2e_all/mistral7b_bos
2026-10-17T06:25:32Z [p6-data] BASE READY e1_a2e/qwen3_4b
2026-10-17T06:25:32Z [p6-data] SMOKE qwen3_4b tier 1 on e1_a2e OK (BASE READY written): minutes per stage sweep 0.5, joint 0.2, dla 0.2, direct 0.2 | total 1.1
2026-10-17T06:25:50Z [p6-data] BASE READY e1_a2e/qwen3_8b
2026-10-17T06:25:50Z [p6-data] SMOKE qwen3_8b tier 1 on e1_a2e OK (BASE READY written): minutes per stage sweep 0.7, joint 0.3, dla 0.4, direct 0.3 | total 1.7
2026-10-17T06:26:05Z [p6-data] BASE READY e3_a2e/mistral7b_bos
2026-10-17T06:45:30Z [coordinator] RESUME after second session limit (~04:00Z-06:40Z): all four agents resumed from disk; detached chains survived (GPU 100 %, 0 failed jobs since 03:50Z, no duplicate chains). Open: Qwen2-57B fp32 protocol line (p6-engine), E2 behavioural analysis + R-causal (p6-analysis), C2 pilot / C3 (p6-circuit).
2026-10-17T06:46:02Z [p6-engine] PROTOCOL qwen2_57b fp32 (models.py act_dtype='fp32', applied automatically by Engine(repo): fp32 weights upcast from the bf16 checkpoint + fp32 activations). Evidence: engine fp32 = transformers fp32 on real weights (chain mode, 6 STR + 5 sanity prompts: |dDelta| <= 7e-5, routed sets identical at all 28 layers, sanity 5/5 rank 1; results/verify_ext14_qwen2_57b_chain.json; every kind exact on the tiny Qwen2-MoE, results/verify_ext14_tiny_qwen2_moe*.json). bf16 is unusable for this model (transformers too): routed-set agreement with fp32 0.08 (fp32 router logits only: 0.19), sanity rank of ' Thursday' 40874 in transformers bf16 (_chain.json, _router.json). Precision effect on one cell (e1_a2e, 32 pairs = 64 units, T2-like plan; results/verify_ext14_qwen2_57b_vsfp32_e1a2e.json): bf16 vs fp32 single-layer rescue r -0.04, attention share (mean curves) 0.678 bf16 vs 0.582 fp32, per-unit share |diff| 0.18, final routed sets equal 0.000. Cost: pass 143 s fp32 vs 126 s bf16 (64 units; 168 vs 132 s with 6 units), peak GPU memory 19.5 GB fp32 vs 9.9 GB bf16 (128 prefill rows at T <= 26 + 5,568 spawn rows; 19.1 GB with 12 + 520): ~20 GB are resident fp32 weights (two layers + embeddings), ~0.1 MB per extra spawn row at T ~ 26. Budgets: <= 12,000 spawn rows and <= 256 prefill rows per pass at T <= 32 (scale rows ~ 32 / T for longer prompts), PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, retry at 3/4 on OOM; calibrate on the first cell.
2026-10-17T06:46:02Z [p6-engine] PROTOCOL qwen2_7b fp32 (models.py act_dtype='fp32'; twin comparability, coordinator decision). Evidence: engine fp32 = transformers fp32 on the full spawn plan (light, 2 pairs, transformers offloaded to CPU RAM; 168 spawns: rescue r 1.0000000, max |dDelta| 3e-5; results/verify_ext14_qwen2_7b_fp32.json); in bf16 the engine deviates from fp32 exactly as transformers bf16 does (rescue r vs fp32: engine 0.979, transformers 0.970; mean |d rescue| 0.19 / 0.21; results/verify_ext14_qwen2_7b_noise.json). Precision effect on e1_a2e (64 units; results/verify_ext14_qwen2_7b_vsfp32_e1a2e.json): bf16 vs fp32 rescue r 0.91, attention share 0.580 bf16 vs 0.577 fp32, per-unit |diff| 0.05. Cost: fp32 pass 10 s (64 units), peak 7.6 GB; usual budgets.
2026-10-17T06:46:42Z [coordinator] GPU QUEUE PRIORITY: last 5 h the core tier-1 jobs got only 13 % of GPU time (scans 25 %, engine 22 %, circuit 15 %, R-causal 14 %, analysis 10 %). scripts/gpu_queue.sh now has two classes (installed by atomic rename; running instances unaffected): names matching logs/gpu_queue_lowprio.txt (now '^p6ci-|^p6an-causal') run only while no high-priority job waits (markers logs/gpu_wait/<pid>.hi). Tested in a sandbox. Tier 1, scans and engine verification go first; circuits and R-causal fill the gaps.
2026-10-17T06:47:05Z [p6-circuit] C2 PILOT DONE (DP3 evidence in results/sections/ext14_circuit.md, C2 'Reading and DP3 evidence'; tables results/tables/ext14ci_relp_{validation,circuits,positions}.md; runs results/p6ci_relp_{olmoe,mistral7b}_{wino,cf}): RelP port (frozen norms / attention / SiLU gate, half rule, frozen top-k + routing weights) = HF forward; vs exact sublayer patches r 0.88-0.93 at the final position, 0.17-0.65 elsewhere; OLMoE routing switches in 54-56 % of patches. Final position: RelP ~ forward DLA for neuron ranking (k80 1-8 vs 1-19), better only for indirect MLPs (Mistral WinoGrande subset r 0.95 vs 0.61-0.78); for the indirect Qwen3 L37E032 even the exact single-neuron oracle does not beat magnitude (k80 36 vs 17; singles non-additive). Non-final positions: CounterFact keeps ~3/4 of the exact MLP/MoE effect at subject/relation positions; final(+swap)-only neuron circuits cap at 0.23 (OLMoE) / 0.50 (Mistral) of the drop vs 80 % with 997 / 478 all-position nodes; WinoGrande is final-position dominated (final-only 0.80-0.87). Mean-ablation faithfulness needs 155k-382k nodes. DP3 recommendation: F3 only if gradient-ranked all-position circuits at scale are wanted; a forward extension (neuron patches at non-final positions in the position executor) answers the current questions exactly and cheaper.
2026-10-17T06:47:10Z [p6-data] STATUS after the second resume (no GPU work redone; no failures). BASE READY / pending tier 1 / behaviour only: qwen3 4 / 17 / 4 (+2 anchors), mixtral_bos 3 / 11 / 11 (+2 anchors), mistral7b_bos 3 / 9 / 10, qwen3_4b 1 / 12 / 5, qwen3_8b 1 / 11 / 6; qwen2_7b (scans done 06:25) and qwen3_14b (06:33): orchestrators now in extension scans -> case sets -> smoke; qwen3_1p7b: scans running, then behaviour-only registration; qwen2_57b held for '[p6-engine] PROTOCOL qwen2_57b' (watcher ready3). qwen2_7b runs fp32: Engine applies the models.py protocol by repo (model_protocol('Qwen/Qwen2-7B') = act_dtype fp32; models.py dated 03:08Z < its scans 05:29Z; 2.1 s per layer pass vs 0.5 s for Mistral-7B bf16); scans now also store engine_protocol in run_meta.json. Measured GPU minutes per cell (sweep + joint + DLA + direct): Mistral-7B 1.3, Qwen3-4B 1.1, Qwen3-8B 1.8 (Qwen3-30B 5.7, Mixtral 9). Remaining ext14 tier-1 GPU ~ 3.5 h Stage 1 + ~2 h Stage 2; the GPU is 100 % busy (last 6 h: ext14 128 min, p6-analysis 117, p6-engine 67, p6-circuit 49), so ~10-12 h wall at the current share.
2026-10-17T06:47:19Z [coordinator] scripts/ext7_wino_dla.py:89 now uses the engine's activation dtype (eng.dtype) for the direct-split final norm instead of hard-coded bf16 (identical for bf16 models; correct for the fp32 Qwen2 twins). p6-engine finished (all handshakes; Qwen2 precision effect on e1_a2e: 57B share bf16 0.678 vs fp32 0.582, rescue r -0.04; 7B 0.580 vs 0.577, r 0.91).
2026-10-17T06:48:12Z [p6-data] Qwen2-57B Stage 2 started by the anchored watcher at 06:47:36Z, after '[p6-engine] PROTOCOL qwen2_57b fp32' (06:46:02Z): scans (probes -> 16 cells -> CounterFact filter -> l_cf), orchestrator (extension -> case sets -> smoke -> tier 1 with joint_shared), _all watcher. fp32 protocol applied by Engine(repo); scan prefill batches capped at 50k tokens (fp32 + 64 / shared experts), tier-1 row budgets start at 0.5x with the chain's OOM retry.
2026-10-17T06:48:23Z [p6-analysis] resumed (second session limit): ext14_all.py runs clean (no failures since 01:55Z); Stage-2 cells enter the cells table as they reach BASE READY; twin / series comparisons use the all-strata <cell>_all variant when it is ready for the compared models (coordinator 03:19Z), else the plain cell; pooled cells marked †. Noted: p6an-causal* jobs are low priority in the queue (no renaming).
2026-10-17T06:53:05Z [p6-data] CASES READY e1_a2e/qwen2_7b n_val=128
2026-10-17T06:53:06Z [p6-data] CASES READY e1_e2a/qwen2_7b n_val=128
2026-10-17T06:53:06Z [p6-data] CASES READY e3p3_a2e/qwen2_7b n_val=96
2026-10-17T06:53:06Z [p6-data] CASES READY e3_a2e/qwen2_7b n_val=68
2026-10-17T06:53:06Z [p6-data] CASES READY e3_e2a/qwen2_7b n_val=128
2026-10-17T06:53:07Z [p6-data] CASES READY e1p_a2e/qwen2_7b n_val=128
2026-10-17T06:53:07Z [p6-data] CASES READY e1p_e2a/qwen2_7b n_val=128
2026-10-17T06:53:07Z [p6-data] BEHAVIOUR ONLY e2_a2e/qwen2_7b: 0 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 1, copied word (copy trap) wins 15; pair rates margin 0.00 vs 0.03
2026-10-17T06:53:08Z [p6-data] BEHAVIOUR ONLY e2_e2a/qwen2_7b: 22 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 13, copied word (copy trap) wins 1; pair rates margin 0.05 vs 0.00
2026-10-17T06:53:08Z [p6-data] CASES READY l_ind/qwen2_7b n_val=92 (pooled)
2026-10-17T06:53:08Z [p6-data] BEHAVIOUR ONLY l_bind/qwen2_7b: 62 pairs < 64 pooled (insufficient); items 1600: target answer wins in every order 31, other answer wins 0; pair rates margin 0.12 vs 0.00
2026-10-17T06:53:08Z [p6-data] CASES READY l_ant/qwen2_7b n_val=126
2026-10-17T06:53:08Z [p6-data] CASES READY l_prop/qwen2_7b n_val=128
2026-10-17T06:53:08Z [p6-data] CASES READY l_cf/qwen2_7b n_val=88
2026-10-17T06:53:08Z [p6-data] CASES READY l_ioi/qwen2_7b n_val=128
2026-10-17T06:53:09Z [p6-data] BEHAVIOUR ONLY sc_agree_a2e/qwen2_7b (by design, Stage-2 Set C): items 1843: target answer wins in every order 24, other wins 0; pair rates margin 0.04 vs 0.00
2026-10-17T06:53:10Z [p6-data] BEHAVIOUR ONLY sc_conflict_stmt_a2e/qwen2_7b (by design, Stage-2 Set C): items 1843: target answer wins in every order 3, event wins 0; pair rates margin 0.01 vs 0.00
2026-10-17T06:53:11Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/qwen2_7b (by design, Stage-2 Set C): items 1843: target answer wins in every order 0, statement wins 3; pair rates margin 0.00 vs 0.01
2026-10-17T07:02:19Z [p6-data] BEHAVIOUR ONLY e1_a2e/qwen3_1p7b (by design, Stage-2 Set C): items 589: target answer wins in every order 53, other answer wins 0; pair rates margin 0.16 vs 0.00
2026-10-17T07:02:20Z [p6-data] BEHAVIOUR ONLY e1_e2a/qwen3_1p7b (by design, Stage-2 Set C): items 589: target answer wins in every order 85, other answer wins 0; pair rates margin 0.24 vs 0.00
2026-10-17T07:02:20Z [p6-data] BEHAVIOUR ONLY e3p3_a2e/qwen3_1p7b (by design, Stage-2 Set C): items 624: target answer wins in every order 32, other answer wins 0; pair rates margin 0.05 vs 0.00
2026-10-17T07:02:20Z [p6-data] BEHAVIOUR ONLY e3_a2e/qwen3_1p7b (by design, Stage-2 Set C): items 643: target answer wins in every order 30, other answer wins 0; pair rates margin 0.05 vs 0.00
2026-10-17T07:02:20Z [p6-data] BEHAVIOUR ONLY e3_e2a/qwen3_1p7b (by design, Stage-2 Set C): items 648: target answer wins in every order 474, other answer wins 0; pair rates margin 0.73 vs 0.00
2026-10-17T07:02:20Z [p6-data] BEHAVIOUR ONLY e1p_a2e/qwen3_1p7b (by design, Stage-2 Set C): items 485: target answer wins in every order 25, other answer wins 0; pair rates margin 0.11 vs 0.00
2026-10-17T07:02:21Z [p6-data] BEHAVIOUR ONLY e1p_e2a/qwen3_1p7b (by design, Stage-2 Set C): items 485: target answer wins in every order 69, other answer wins 0; pair rates margin 0.22 vs 0.00
2026-10-17T07:02:21Z [p6-data] BEHAVIOUR ONLY e2_a2e/qwen3_1p7b (by design, Stage-2 Set C): items 589: target answer wins in every order 0, copied word (copy trap) wins 8; pair rates margin 0.00 vs 0.04
2026-10-17T07:02:21Z [p6-data] BEHAVIOUR ONLY e2_e2a/qwen3_1p7b (by design, Stage-2 Set C): items 589: target answer wins in every order 15, copied word (copy trap) wins 0; pair rates margin 0.09 vs 0.00
2026-10-17T07:02:21Z [p6-data] BEHAVIOUR ONLY sc_agree_a2e/qwen3_1p7b (by design, Stage-2 Set C): items 643: target answer wins in every order 4, other wins 0; pair rates margin 0.02 vs 0.00
2026-10-17T07:02:21Z [p6-data] BEHAVIOUR ONLY sc_conflict_stmt_a2e/qwen3_1p7b (by design, Stage-2 Set C): items 643: target answer wins in every order 1, event wins 0; pair rates margin 0.00 vs 0.00
2026-10-17T07:02:22Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/qwen3_1p7b (by design, Stage-2 Set C): items 643: target answer wins in every order 0, statement wins 1; pair rates margin 0.00 vs 0.00
2026-10-17T07:02:22Z [p6-data] BEHAVIOUR ONLY l_ind/qwen3_1p7b (by design, Stage-2 Set C): items 800: target answer wins in every order 88, other answer wins 0; pair rates margin 0.22 vs 0.00
2026-10-17T07:02:22Z [p6-data] BEHAVIOUR ONLY l_bind/qwen3_1p7b (by design, Stage-2 Set C): items 1600: target answer wins in every order 75, other answer wins 0; pair rates margin 0.28 vs 0.00
2026-10-17T07:02:22Z [p6-data] BEHAVIOUR ONLY l_ant/qwen3_1p7b (by design, Stage-2 Set C): items 210: target answer wins in every order 164, other answer wins 0; pair rates margin 0.86 vs 0.01
2026-10-17T07:02:22Z [p6-data] BEHAVIOUR ONLY l_prop/qwen3_1p7b (by design, Stage-2 Set C): items 723: target answer wins in every order 496, other answer wins 0; pair rates margin 0.70 vs 0.00
2026-10-17T07:02:22Z [p6-data] BEHAVIOUR ONLY l_cf/qwen3_1p7b (by design, Stage-2 Set C): items 198: target answer wins in every order 146, other answer wins 0; pair rates margin 0.74 vs 0.00
2026-10-17T07:02:23Z [p6-data] BEHAVIOUR ONLY l_ioi/qwen3_1p7b (by design, Stage-2 Set C): items 1600: target answer wins in every order 1587, other answer wins 0; pair rates margin 0.99 vs 0.00
2026-10-17T07:09:17Z [p6-data] CASES READY e1_a2e/qwen3_14b n_val=128
2026-10-17T07:09:18Z [p6-data] CASES READY e1_e2a/qwen3_14b n_val=128
2026-10-17T07:09:18Z [p6-data] CASES READY e3p3_a2e/qwen3_14b n_val=128
2026-10-17T07:09:18Z [p6-data] CASES READY e3_a2e/qwen3_14b n_val=128
2026-10-17T07:09:18Z [p6-data] CASES READY e3_e2a/qwen3_14b n_val=128
2026-10-17T07:09:18Z [p6-data] CASES READY e1p_a2e/qwen3_14b n_val=128
2026-10-17T07:09:19Z [p6-data] CASES READY e1p_e2a/qwen3_14b n_val=128
2026-10-17T07:09:19Z [p6-data] BEHAVIOUR ONLY e2_a2e/qwen3_14b: 2 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 2, copied word (copy trap) wins 714; pair rates margin 0.00 vs 0.56
2026-10-17T07:09:19Z [p6-data] BEHAVIOUR ONLY e2_e2a/qwen3_14b: 12 pairs < 64 pooled (insufficient); items 1789: target answer wins in every order 19, copied word (copy trap) wins 2; pair rates margin 0.06 vs 0.01
2026-10-17T07:09:19Z [p6-data] CASES READY l_ind/qwen3_14b n_val=64 (pooled)
2026-10-17T07:09:20Z [p6-data] CASES READY l_bind/qwen3_14b n_val=128
2026-10-17T07:09:20Z [p6-data] CASES READY l_ant/qwen3_14b n_val=126
2026-10-17T07:09:20Z [p6-data] CASES READY l_prop/qwen3_14b n_val=128
2026-10-17T07:09:20Z [p6-data] CASES READY l_cf/qwen3_14b n_val=88
2026-10-17T07:09:20Z [p6-data] CASES READY l_ioi/qwen3_14b n_val=128
2026-10-17T07:09:21Z [p6-data] BEHAVIOUR ONLY sc_agree_a2e/qwen3_14b (by design, Stage-2 Set C): items 643: target answer wins in every order 512, other wins 0; pair rates margin 0.86 vs 0.00
2026-10-17T07:09:21Z [p6-data] BEHAVIOUR ONLY sc_conflict_stmt_a2e/qwen3_14b (by design, Stage-2 Set C): items 1843: target answer wins in every order 768, event wins 88; pair rates margin 0.53 vs 0.05
2026-10-17T07:09:22Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/qwen3_14b (by design, Stage-2 Set C): items 1843: target answer wins in every order 88, statement wins 768; pair rates margin 0.05 vs 0.53
2026-10-17T07:15:58Z [coordinator] THROUGHPUT: ~15 chains x 1 queued job each -> every job waits a full rotation (~25-27 min); a cell's 4 tier-1 stages took ~100 min wall for a few GPU-min (last 30 min: tier 1 5 GPU-min, scans 27). p6-data to bundle tier-1 stages into one GPU job per cell (Stage 1: 2 cells per job) and scans per model; new submissions only.
2026-10-17T07:17:50Z [p6-analysis] E2 behavioural level done (results/tables/ext14_behaviour_rates.md, ext14_dial.md 'E2 (negation) as a behavioural level'): copy trap vs target by the margin rule — e2_a2e/mistral7b_bos: trap 0.02 [0.02, 0.03] vs target 0.00 [0.00, 0.00] (no degree adv: trap 0.02 [0.01, 0.03]); e2_a2e/mixtral_bos: trap 0.03 [0.02, 0.04] vs target 0.00 [0.00, 0.01] (no degree adv: trap 0.02 [0.01, 0.03]); e2_a2e/qwen3: trap 0.59 [0.57, 0.61] vs target 0.00 [0.00, 0.00] (no degree adv: trap 0.45 [0.43, 0.48]); e2_a2e/qwen3_4b: trap 0.60 [0.58, 0.62] vs target 0.00 [0.00, 0.00] (no degree adv: trap 0.50 [0.48, 0.53]); e2_a2e/qwen3_8b: trap 0.41 [0.39, 0.43] vs target 0.00 [0.00, 0.00] (no degree adv: trap 0.18 [0.16, 0.20]); e2_e2a/mistral7b_bos: trap 0.00 [0.00, 0.00] vs target 0.04 [0.03, 0.05] (no degree adv: trap 0.00 [0.00, 0.01]); e2_e2a/mixtral_bos: trap 0.00 [0.00, 0.01] vs target 0.02 [0.02, 0.03] (no degree adv: trap 0.00 [0.00, 0.01]); e2_e2a/qwen3: trap 0.02 [0.02, 0.03] vs target 0.03 [0.03, 0.04] (no degree adv: trap 0.01 [0.01, 0.02]); e2_e2a/qwen3_4b: trap 0.02 [0.02, 0.03] vs target 0.01 [0.01, 0.02] (no degree adv: trap 0.02 [0.01, 0.02]); e2_e2a/qwen3_8b: trap 0.01 [0.01, 0.01] vs target 0.03 [0.02, 0.03] (no degree adv: trap 0.01 [0.00, 0.01]). R-causal e1_a2e done (results/tables/ext14_r_causal.md, figure ext14_r_causal.png): top-3 head KO vs matched random — attention AUC+ Qwen3 -0.23 [-0.27, -0.18], Mixtral -0.31 [-0.38, -0.25]; share -0.02 [-0.04, -0.00] / -0.07 [-0.08, -0.06] (R3 failed in Qwen3 on the share criterion, held in Mixtral); top-3 expert KO: MoE AUC+ -0.21 [-0.32, -0.07] / -0.27 [-0.34, -0.18] (R4 held in both), share +0.02 / +0.02. e3_e2a R-causal waits for its BASE READY + p6-data head singles.
2026-10-17T07:17:56Z [p6-data] THROUGHPUT FIX applied (new submissions only; nothing killed): scripts/ext14_jobs.py now hands every chain ONE GPU job per call, ext14-<cell>-<proto>-t1 = scripts/ext14_chain_base_cell.sh <scale> <proto> <cells...>, which runs the pending stages (sweep -> joint (-> joint_shared) -> dla -> direct (-> heads)) of each cell back-to-back inside the job, keeps the per-stage .done markers (a failure resumes at the failed stage; the chain's 3/4-budget retry still applies to the first cell) and a per-cell PID lock. Bundles: the next pending registered cells of the same model and kind (_all or not) in the Stage order: 2 cells per job for qwen3 / mixtral_bos, 4 for the dense Stage-2 models (1-2 GPU-min each), 1 for qwen2_57b. The running chains switch at their next cell (they re-ask ext14_jobs.py per cell; the stages of the cell they are on now are still submitted one by one); base analysis stays outside the GPU job. Scans were already one job per model and phase.
2026-10-17T07:33:48Z [p6-data] Qwen2-57B (fp32) probes done: 24 min for 12 passes (~2 min per 50k-token pass, ~4x Qwen3-30B bf16). Its Set-A + Set-C competence scan is ONE queued job of ~38k prefill rows ≈ 19 passes ≈ 40 GPU-min (longer than the 25-min guideline; kept as one job per the scan-batching rule). Then extension scans, case sets, smoke. Tier 1 at fp32 will be ~4x Qwen3-30B per cell (estimate 20-25 GPU-min per cell incl. joint_shared); bundle size 1.
2026-10-17T07:34:17Z [coordinator] Qwen2-57B fp32 ~4x Qwen3-30B per pass (~23 GPU-min per tier-1 cell): its tier 1 trimmed to the 10 cells the twin comparison needs (l_ant, l_prop, l_cf, l_ioi, l_bind, l_ind, e1_a2e, e1_e2a, e3p3_a2e, e3_e2a; _all variants of e1 only if neutral sets are insufficient); behaviour from the scan for all cells. Qwen2-7B keeps full Set A.
2026-10-17T07:34:36Z [p6-data] Qwen2-57B tier-1 list TRIMMED (coordinator): run 10 cells l_ant, l_prop, l_cf, l_ioi, l_bind, l_ind, e1_a2e, e1_e2a, e3p3_a2e, e3_e2a (e1_*_all instead of e1_* only if the neutral sets are insufficient, as for the dense models); no tier 1 for e1p_*, e3_a2e, e2_*, Set C (registered behaviour only from the competence scan, flag tier1_trimmed). Enforced in scripts/ext14_jobs.py (TIER1_ONLY: the orchestrator / _all chains SKIP the rest) and scripts/ext14_casesets.py. Qwen2-7B keeps the full Set A.
2026-10-17T07:37:18Z [p6-data] BASE READY e3p3_a2e/mixtral_bos
2026-10-17T07:38:41Z [p6-data] BASE READY e1_a2e_all/qwen3
2026-10-17T07:38:55Z [p6-data] BASE READY e1_e2a_all/mistral7b_bos
2026-10-17T08:33:17Z [p6-circuit] C3 status: Qwen3 6/8 validation tasks done (knockout matrix so far: COUNTRY circuit (8 heads + 7 experts) removes 0.66-0.74 of the clean margin on its CounterFact country tasks vs <= 0.09 elsewhere; SIZE/STATE (3 heads + 8 experts) 0.37-0.49 vs <= 0.02 except F1 names 0.23 (via its heads); PERSON-ROLE (4 heads + 3 experts) 0.33 on F1 names, ~0 on IOI; selectivity experts vs heads 0.99/0.64 SIZE, 0.88/0.93 COUNTRY, 0.91/0.79 PERSON). Remaining C3 jobs are queued (low priority); scripts/ext14ci_finalize.sh rebuilds the section and posts C3 DONE automatically when both C3 chains end. Mixtral E1-e2a has no expert singles (tier 2 cancelled): queued one prefill job for per-expert DLA instead.
2026-10-17T08:54:03Z [p6-data] BASE READY e3_a2e/qwen3
2026-10-17T08:54:27Z [p6-data] first bundled job verified: ext14-e3_a2e-qwen3-t1 ran e3_a2e (sweep / joint / dla / direct) + e3_e2a (+ heads, needed for R-causal) back-to-back in one queue slot, 13.6 GPU-min, all rc=0, .done markers written; analysis e3_a2e done, e3_e2a analysed when its chain reaches it.
2026-10-17T09:01:15Z [p6-data] BASE READY e1_e2a_all/mixtral_bos
2026-10-17T09:02:05Z [p6-data] BASE READY e1p_e2a_all/mistral7b_bos
2026-10-17T09:02:22Z [p6-data] BASE READY e1_e2a/qwen3_4b
2026-10-17T09:09:08Z [p6-data] BASE READY e1_e2a/qwen3_8b
2026-10-17T09:09:28Z [p6-data] BASE READY e3_e2a/mistral7b_bos
2026-10-17T09:31:08Z [p6-data] BASE READY e3_a2e/mixtral_bos
2026-10-17T09:31:34Z [p6-data] BASE READY e3_e2a/qwen3
2026-10-17T09:32:13Z [p6-data] BASE READY e3_e2a/mixtral_bos
2026-10-17T09:37:06Z [p6-data] BASE READY e1_e2a_all/qwen3
2026-10-17T09:40:43Z [p6-data] BASE READY e3p3_a2e/qwen3_4b
2026-10-17T09:40:52Z [p6-data] BASE READY e3_a2e/qwen3_4b
2026-10-17T09:41:05Z [p6-data] BASE READY e3_e2a/qwen3_4b
2026-10-17T09:41:19Z [p6-data] BASE READY e1p_a2e/qwen3_4b
2026-10-17T09:44:35Z [p6-data] BASE READY e1_a2e/qwen2_7b
2026-10-17T09:44:35Z [p6-data] SMOKE qwen2_7b tier 1 on e1_a2e OK (BASE READY written): minutes per stage sweep 1.5, joint 0.7, dla 0.7, direct 0.5 | total 3.4
2026-10-17T09:50:31Z [p6-data] BASE READY e3p3_a2e/qwen3_8b
2026-10-17T09:50:44Z [p6-data] BASE READY e3_a2e/qwen3_8b
2026-10-17T09:50:55Z [p6-data] BASE READY e3_e2a/qwen3_8b
2026-10-17T09:51:05Z [p6-data] BASE READY e1p_a2e/qwen3_8b
2026-10-17T09:54:24Z [p6-data] BASE READY l_ind/mistral7b_bos
2026-10-17T09:54:38Z [p6-data] BASE READY l_bind/mistral7b_bos
2026-10-17T09:54:47Z [p6-data] BASE READY l_ant/mistral7b_bos
2026-10-17T09:55:20Z [p6-data] BASE READY l_prop/mistral7b_bos
2026-10-17T10:05:26Z [p6-data] BASE READY e1p_a2e/qwen3
2026-10-17T10:05:52Z [p6-data] BASE READY e1p_e2a/qwen3
2026-10-17T10:08:40Z [p6-data] BASE READY e1p_e2a/qwen3_4b
2026-10-17T10:08:51Z [p6-data] BASE READY l_ind/qwen3_4b
2026-10-17T10:09:02Z [p6-data] BASE READY l_bind/qwen3_4b
2026-10-17T10:09:11Z [p6-data] BASE READY l_ant/qwen3_4b
2026-10-17T10:09:11Z [p6-data] BASE READY e1_a2e/qwen3_14b
2026-10-17T10:09:12Z [p6-data] SMOKE qwen3_14b tier 1 on e1_a2e OK (BASE READY written): minutes per stage sweep 1.4, joint 0.6, dla 0.8, direct 0.6 | total 3.4
2026-10-17T10:20:13Z [p6-data] BASE READY e1_e2a/qwen2_7b
2026-10-17T10:22:08Z [p6-data] BASE READY e3p3_a2e/qwen2_7b
2026-10-17T10:27:23Z [p6-data] BASE READY e3_a2e/qwen2_7b
2026-10-17T10:28:37Z [p6-data] BASE READY e3_e2a/qwen2_7b
2026-10-17T10:28:43Z [p6-data] CASES READY e1_a2e/qwen2_57b n_val=128
2026-10-17T10:28:43Z [p6-data] CASES READY e1_e2a/qwen2_57b n_val=128
2026-10-17T10:28:43Z [p6-data] CASES READY e3p3_a2e/qwen2_57b n_val=128
2026-10-17T10:28:43Z [p6-data] BEHAVIOUR ONLY e3_a2e/qwen2_57b (tier 1 trimmed for Qwen2-57B; scan-level behaviour recorded)
2026-10-17T10:28:44Z [p6-data] CASES READY e3_e2a/qwen2_57b n_val=128
2026-10-17T10:28:44Z [p6-data] BEHAVIOUR ONLY e1p_a2e/qwen2_57b (tier 1 trimmed for Qwen2-57B; scan-level behaviour recorded)
2026-10-17T10:28:44Z [p6-data] BEHAVIOUR ONLY e1p_e2a/qwen2_57b (tier 1 trimmed for Qwen2-57B; scan-level behaviour recorded)
2026-10-17T10:28:44Z [p6-data] BEHAVIOUR ONLY e2_a2e/qwen2_57b: 0 pairs < 64 pooled (insufficient); items 589: target answer wins in every order 0, copied word (copy trap) wins 14; pair rates margin 0.00 vs 0.08
2026-10-17T10:28:44Z [p6-data] BEHAVIOUR ONLY e2_e2a/qwen2_57b: 12 pairs < 64 pooled (insufficient); items 589: target answer wins in every order 13, copied word (copy trap) wins 1; pair rates margin 0.08 vs 0.01
2026-10-17T10:28:45Z [p6-data] CASES READY l_ind/qwen2_57b n_val=128
2026-10-17T10:28:45Z [p6-data] BEHAVIOUR ONLY l_bind/qwen2_57b: 10 pairs < 64 pooled (insufficient); items 1600: target answer wins in every order 5, other answer wins 0; pair rates margin 0.02 vs 0.00
2026-10-17T10:28:45Z [p6-data] CASES READY l_ant/qwen2_57b n_val=126
2026-10-17T10:28:45Z [p6-data] CASES READY l_prop/qwen2_57b n_val=128
2026-10-17T10:28:45Z [p6-data] CASES READY l_cf/qwen2_57b n_val=98
2026-10-17T10:28:45Z [p6-data] CASES READY l_ioi/qwen2_57b n_val=128
2026-10-17T10:28:46Z [p6-data] BEHAVIOUR ONLY sc_agree_a2e/qwen2_57b (tier 1 trimmed for Qwen2-57B; scan-level behaviour recorded)
2026-10-17T10:28:46Z [p6-data] BEHAVIOUR ONLY sc_conflict_stmt_a2e/qwen2_57b (by design, Stage-2 Set C): items 643: target answer wins in every order 11, event wins 7; pair rates margin 0.07 vs 0.03
2026-10-17T10:28:47Z [p6-data] BEHAVIOUR ONLY sc_conflict_event_a2e/qwen2_57b (by design, Stage-2 Set C): items 643: target answer wins in every order 7, statement wins 11; pair rates margin 0.03 vs 0.07
2026-10-17T10:29:06Z [p6-data] BEHAVIOUR ONLY e1p_a2e_all/qwen2_57b (tier 1 trimmed for Qwen2-57B; scan-level behaviour recorded)
2026-10-17T10:29:06Z [p6-data] BEHAVIOUR ONLY e1p_e2a_all/qwen2_57b (tier 1 trimmed for Qwen2-57B; scan-level behaviour recorded)
2026-10-17T10:32:35Z [p6-data] BASE READY e1p_e2a/qwen3_8b
2026-10-17T10:32:40Z [p6-data] BASE READY l_bind/qwen3_8b
2026-10-17T10:32:54Z [p6-data] BASE READY l_ant/qwen3_8b
2026-10-17T10:33:07Z [p6-data] BASE READY l_prop/qwen3_8b
2026-10-17T10:34:23Z [p6-data] BASE READY l_cf/mistral7b_bos
2026-10-17T10:34:40Z [p6-data] BASE READY l_ioi/mistral7b_bos
2026-10-17T10:49:32Z [p6-data] BASE READY e1p_e2a/mixtral_bos
2026-10-17T10:51:44Z [p6-data] BASE READY l_prop/qwen3_4b
2026-10-17T10:51:56Z [p6-data] BASE READY l_cf/qwen3_4b
2026-10-17T10:52:16Z [p6-data] BASE READY l_ioi/qwen3_4b
2026-10-17T11:02:45Z [p6-data] BASE READY e1_e2a/qwen3_14b
2026-10-17T11:03:48Z [p6-data] BASE READY e3p3_a2e/qwen3_14b
2026-10-17T11:04:02Z [p6-data] BASE READY e3_a2e/qwen3_14b
2026-10-17T11:04:15Z [p6-data] BASE READY e3_e2a/qwen3_14b
2026-10-17T11:11:18Z [p6-data] BASE READY e1p_a2e/qwen2_7b
2026-10-17T11:13:05Z [p6-data] BASE READY e1p_e2a/qwen2_7b
2026-10-17T11:13:11Z [p6-data] BASE READY l_ind/qwen2_7b
2026-10-17T11:13:19Z [p6-data] BASE READY l_ant/qwen2_7b
2026-10-17T11:15:22Z [p6-data] BASE READY l_cf/qwen3_8b
2026-10-17T11:15:39Z [p6-data] BASE READY l_ioi/qwen3_8b
2026-10-17T11:25:23Z [p6-data] BASE READY l_ind/qwen3
2026-10-17T11:25:37Z [p6-data] BASE READY l_ind/mixtral_bos
2026-10-17T11:33:54Z [p6-data] BASE READY e1p_a2e/qwen3_14b
2026-10-17T11:43:20Z [p6-data] BASE READY e1p_e2a/qwen3_14b
2026-10-17T11:43:25Z [p6-data] BASE READY l_ind/qwen3_14b
2026-10-17T11:43:34Z [p6-data] BASE READY l_bind/qwen3_14b
2026-10-17T11:58:08Z [p6-data] BASE READY e1_a2e/qwen2_57b
2026-10-17T11:58:08Z [p6-data] SMOKE qwen2_57b tier 1 on e1_a2e OK (BASE READY written): minutes per stage t1 24.7 | total 24.7
2026-10-17T12:04:15Z [p6-data] BASE READY l_prop/qwen2_7b
2026-10-17T12:04:34Z [p6-data] BASE READY l_cf/qwen2_7b
2026-10-17T12:04:48Z [p6-data] BASE READY l_ioi/qwen2_7b
2026-10-17T12:20:46Z [p6-data] BASE READY l_bind/mixtral_bos
2026-10-17T12:20:55Z [p6-data] BASE READY l_ant/qwen3
2026-10-17T12:21:12Z [p6-data] BASE READY l_ant/mixtral_bos
2026-10-17T12:27:56Z [p6-data] BASE READY l_ant/qwen3_14b
2026-10-17T12:28:25Z [p6-data] BASE READY l_prop/qwen3_14b
2026-10-17T12:29:13Z [p6-data] BASE READY l_cf/qwen3_14b
2026-10-17T12:29:52Z [p6-data] BASE READY l_ioi/qwen3_14b
2026-10-17T12:47:59Z [p6-data] BASE READY e1_e2a/qwen2_57b
2026-10-17T13:00:21Z [p6-data] BASE READY l_prop/qwen3
2026-10-17T13:20:32Z [p6-data] BASE READY e3p3_a2e/qwen2_57b
2026-10-17T13:39:01Z [p6-data] BASE READY l_prop/mixtral_bos
2026-10-17T13:41:12Z [p6-data] BASE READY e0_a2e/qwen3
2026-10-17T14:16:17Z [p6-data] BASE READY e3_e2a/qwen2_57b
2026-10-17T14:26:32Z [p6-data] BASE READY e0_e2a/qwen3
2026-10-17T14:29:47Z [p6-data] BASE READY aagr_a2e/qwen3
2026-10-17T14:46:07Z [p6-data] BASE READY l_ind/qwen2_57b
2026-10-17T14:56:41Z [p6-data] BASE READY aagr_e2a/qwen3
2026-10-17T15:01:12Z [coordinator] RESUME after third session limit (~10:30-15:00Z): chains ran on (tier 1 86 GPU-min of the last 90). BASE READY qwen3 17, mixtral_bos 12, mistral7b_bos 12, qwen2_7b 12, qwen3_4b 13, qwen3_8b 12, qwen3_14b 13, qwen2_57b 5; remaining ~10 cells (Qwen2-57B 4 ~1.5 h). Two Qwen2-57B OOMs self-healed at 0.75 budget. Resumed p6-data (finish + heads e1_e2a/mixtral_bos for C3 + final build report), p6-analysis (full cross-cell analysis + sections now; R-causal after tier 1), p6-circuit (duplicate finalizer).
2026-10-17T15:01:21Z [p6-circuit] duplicate finalizer stopped (pid 1733576, started from the earlier version of scripts/ext14ci_finalize.sh); pid 2216044 (current version, posts C3 DONE) keeps running.
2026-10-17T15:01:56Z [p6-data] RESUMED (third limit; no GPU work redone). Missed NEED HEADS e1_e2a/mixtral_bos (02:11Z): the cell's stage list had been fetched at 01:46Z, before the request, and done cells are not revisited; heads now queued as one job (ext14-e1_e2a-mixtral_bos-t1heads), base analysis re-run afterwards (BASE READY again, with W5). cf_country heads are built by p6-circuit itself (its 02:15Z line).
2026-10-17T15:03:50Z [p6-data] BASE READY acon_a2e/qwen3
2026-10-17T15:10:00Z [p6-analysis] resumed (third limit). Full cross-cell analysis run on 100 cells / 8 models (ext14_all.py clean, 493 s). New detached refresher scripts/ext14_analyze_chain.py (pid 2351975, log logs/ext14_analyze_chain.log) re-runs ext14_all.py on every BASE READY / registry / causal change — the R-causal chain only refreshed between its (low-priority, long-waiting) GPU jobs.
2026-10-17T15:16:56Z [p6-data] BASE READY l_ant/qwen2_57b
2026-10-17T15:18:59Z [p6-data] BASE READY e1_e2a/mixtral_bos
2026-10-17T15:41:07Z [p6-data] BASE READY sc_agree_a2e/qwen3
2026-10-17T15:41:17Z [p6-data] BASE READY sc_agree_a2e/mixtral_bos
2026-10-17T15:41:27Z [p6-data] BASE READY sc_conflict_stmt_a2e/qwen3
2026-10-17T15:54:36Z [p6-data] BASE READY l_prop/qwen2_57b
2026-10-17T16:01:56Z [p6-analysis] Stage-R analysis written: sections results/sections/ext14_{ladder,dial,dense,scale}.md (data-driven summaries + readings, regenerated by scripts/ext14_all.py), results/ext14_summary.json (102 cells, 8 models, predictions block with verdict and verdict-where-testable), tables results/tables/ext14_*.md, figures results/figures/ext14_*.png. Pending: R-causal e3_e2a (low-priority queue), R-site (rsite cells), N1-N3 (p6-circuit). Fixed: series comparison KeyError for all-strata variants (Mistral series now present). Detached: R-causal chain (pid 2526571) + analysis refresher (pid 2351975).
2026-10-17T16:02:23Z [p6-data] BASE READY rsite_e1_a2e/qwen3
2026-10-17T16:19:51Z [p6-data] BASE READY l_cf/qwen2_57b
2026-10-17T16:29:59Z [p6-data] BASE READY rsite_e1_a2e/mixtral_bos
2026-10-17T16:50:46Z [p6-data] BASE READY l_ioi/qwen2_57b
2026-10-17T16:51:43Z [p6-data] DONE: every Stage-1 and Stage-2 cell is BASE READY, pooled, behaviour only (with counts) or an anchor; no chain left running; no analysis tracebacks. BASE READY cells (incl. pooled): qwen3 21 (+2 anchors), mixtral_bos 14 (+2), mistral7b_bos 12, qwen2_7b 12, qwen2_57b 9 (trimmed list), qwen3_4b 13, qwen3_8b 12, qwen3_14b 13, qwen3_1p7b competence only. Heads added for e1_e2a/mixtral_bos (re-analysed). Final data/dial/build_report.md: status matrix (cell x model, n), yields, completeness, design notes (P3 / I2 frames, PP-blank exclusion, neutral main sets, pooled rule, _all cells, fp32 Qwen2, trimmed Qwen2-57B, scope cut, bundled jobs), FRAME / IND pilots, tokenizer identity, problems log.
2026-10-17T17:19:50Z [p6-circuit] C3 Qwen3 complete (8/8 tasks validated; results/tables/ext14ci_c3_qwen3.md). C3 Mixtral restarted: its circuits were built at 15:21Z before the E1-e2a expert-DLA job ran (17:15Z), so the SIZE/STATE circuit had no experts and N3 was untestable there; circuits rebuilt (SIZE/STATE now 4 heads + 6 experts), the 4 validation files of the old circuits moved to results/p6ci_c3_data/superseded_mixtral_bos_noSSexperts/, chain3 relaunched (2 low-priority validation jobs, ~10 GPU-min each). The finalizer (pid 2216044) posts C3 DONE afterwards.
2026-10-17T17:20:34Z [p6-circuit] C3 Qwen3 headline: COUNTRY circuit (L40/L28/L43 mover heads + CounterFact late experts) removes 0.73 of the margin on the CounterFact LANGUAGE control too (own 0.70) -> it is a CounterFact-recall circuit, not a country circuit; SIZE/STATE (control 0.05) and PERSON-ROLE (control 0.04) are specific; N3 (selectivity experts vs heads): SIZE 0.98 vs 0.56, PERSON 0.95 vs 0.82, COUNTRY 0.71 vs 0.82.
2026-10-17T18:18:22Z [p6-circuit] C3 DONE (auto-finalised; ext14ci_all rc=0; section results/sections/ext14_circuit.md, tables results/tables/ext14ci_c3_{qwen3,mixtral_bos}.md, summary key c3): qwen3: SIZE_STATE 3H+8E knockout F own 0.43 / other 0.09, selectivity experts 0.98 vs heads 0.56; COUNTRY 8H+7E knockout F own 0.70 / other 0.16, selectivity experts 0.71 vs heads 0.82; PERSON_ROLE 4H+3E knockout F own 0.21 / other 0.04, selectivity experts 0.95 vs heads 0.82 | mixtral_bos: SIZE_STATE 4H+6E knockout F own 0.32 / other 0.11, selectivity experts 0.93 vs heads 0.69; COUNTRY 10H+6E knockout F own 0.69 / other 0.25, selectivity experts -0.35 vs heads 0.74; PERSON_ROLE 3H+7E knockout F own 0.39 / other 0.02, selectivity experts 0.82 vs heads 0.88
2026-10-18T00:12:38Z [coordinator] Phase 6 Stage R COMPLETE: all GPU work done 2026-10-17 18:41Z (0 failed jobs after retries); final synthesis results/sections/ext14_synthesis.md, prereg check results/tables/ext14_prereg_check.md (21 held, 15 failed, 1 partly, 8 untestable of 45), EXTENSIONS_REPORT rebuilt (Directions 14-14e), team page published (artifact 3KKhAYJxcBw2M21VKoL1FE), CLAUDE.md / README / PLAYBOOK / memory updated. Idle analysis chains stopped. Not committed. Awaiting user decisions DP6 (Mixtral-8x22B) and DP3 (F3).
2026-10-18T00:15:12Z [coordinator] Phase 6 Stage R committed and pushed (user request).
2026-11-07T21:36:18Z [relp-sva] Completed local SVA handoff: pinned official data/tokenizer, paper/grouped/smoke manifests with overlap audits, signed neuron/expert aggregation, native-forward acceptance gate, q interventions and matched random controls. Added protocol/runner/tests and updated implementation guide. 11 CPU tiny-HF-OLMoE tests passed; all three JSONL profiles rebuilt identically. Full 7B/GPU acceptance and experiments not run; no model weights downloaded. Evidence: data/relp_sva/validation_report.json. No commit or push.
2026-11-07T23:29:13Z [relp-moe] Preparation complete (no formal run yet): fresh instance rebuilt (.venv-relp = exact requirements-relp-sva pins on Python 3.13, .venv -> .venv-relp; OLMoE / Qwen3-30B-A3B-Base / Mixtral-8x7B-v0.1 at pinned revisions on NVMe, 41 shards sha256-verified); SVA data fetched; tokenizer-aligned manifests qwen3_{smoke,paper,grouped}_v1 and mixtral_{smoke,paper,grouped}_v1 (Mixtral paper/simple discovery 236 via --short-discovery; OLMoE rebuild byte-identical). New layer-streamed RelP engine moetrace/relp_moe_stream.py + scripts/relp_sva_moe_run.py (verify/score/evaluate/evaluate-multi): 33/33 tests; real OLMoE fp32 vs FModel scores rel L2 9e-7, 192 interventions <= 7e-6; real-checkpoint verify at protocol tolerances Qwen3 2148/2148, Mixtral 1444/1444 (dev, results/relp_moe_dev/). Chain scripts/relp_moe_chain.sh ready; awaiting user go-ahead. Notes: docs/relp_moe_stream_notes.md
2026-11-07T23:57:52Z [relp-moe] chain start (scripts/relp_moe_chain.sh): models=[qwen3 mixtral] profiles=[smoke paper grouped]
2026-11-07T23:59:00Z [relp-moe] User go-ahead received; S1 RelP chain launched 2026-11-07T23:57:52Z (scripts/relp_moe_chain.sh: smoke -> paper -> grouped, qwen3 + mixtral). Plan/status: docs/relp_moe_plan.md (S2 stability, S3 endpoint B, S4 Lu-style patching + comparison, S5/S6 analysis + report). Watcher armed.
2026-11-08T00:05:39Z [relp-moe] PROFILE DONE qwen3/smoke
2026-11-08T00:15:02Z [relp-moe] chain2 (scripts/relp_moe_patch_chain.sh) launched, waiting for the RelP chain to end; patch grid dev run on real Qwen3 OK (82,622 units, 1 pass 70 s; denoise top units: L0 subject position, L41 final position; top expert L41E036 final).
2026-11-08T00:23:03Z [relp-moe] PROFILE DONE mixtral/smoke
2026-11-08T00:59:28Z [relp-moe] PROFILE DONE qwen3/paper
2026-11-08T01:49:48Z [relp-moe] PROFILE DONE mixtral/paper
2026-11-08T02:26:10Z [relp-moe] PROFILE DONE qwen3/grouped
2026-11-08T02:53:56Z [relp-moe] coordinator back after a usage-limit pause (~01:00-02:53Z); chains ran unattended without failures: mixtral/paper and qwen3/grouped complete, mixtral/grouped in progress; chain2 waiting.
2026-11-08T03:15:43Z [relp-moe] PROFILE DONE mixtral/grouped
2026-11-08T03:15:43Z [relp-moe] chain end
2026-11-08T03:16:13Z [relp-moe] chain2 start: S3 endpoint B -> S2 stability -> S4 patching grids (scripts/relp_moe_patch_chain.sh)
2026-11-08T03:16:48Z [relp-moe] S1 RelP main experiment COMPLETE (03:15Z, 3 h 18 min): 20/20 model/profile/task runs, all verifications passed at protocol tolerances, all validation/test evaluations present. chain2 (S3 -> S2 -> S4) taking over.
2026-11-08T04:03:48Z [relp-moe] S3 endpoint B DONE (paper + grouped)
2026-11-08T04:41:11Z [relp-moe] S2 stability re-score DONE (paper)
2026-11-08T05:03:32Z [relp-moe] chain3 (scripts/relp_moe_diag_chain.sh, S4f diagnostics) launched, waits for chain2. Dev diagnose (qwen3/grouped/simple): the L0 subject-position MoE-output effect (6.7) is routing-mediated (frozen downstream routing 0.38; frozen attention 6.8); late units are direct writers.
2026-11-08T05:38:42Z [relp-moe] S4c/S4e grouped patching DONE
2026-11-08T06:53:05Z [relp-moe] S4d paper full patching grids DONE
2026-11-08T06:53:05Z [relp-moe] chain2 end
2026-11-08T06:55:29Z [relp-moe] S4 patching grids COMPLETE (chain2 end 06:53Z; S4d 1 h 15 min, well under the 6 h ceiling). chain3 (S4f diagnostics) running.
2026-11-08T07:38:07Z [relp-moe] S4f diagnostics DONE
2026-11-08T07:40:44Z [relp-moe] chain3 end: diagnostics, analysis and figures refreshed; ready for the final report
2026-11-08T07:41:42Z [relp-moe] Phase 7 COMPLETE: all GPU work done 07:40Z (S1-S4f, ~7.7 GPU-h, 0 failed jobs); final analysis, figures and report results/sections/relp_moe_sva.md written; CLAUDE.md / plan updated. Not committed.
2026-11-15T00:36:58Z [relp-moe] Post-hoc analyses written (scripts/relp_moe_posthoc.py, report section 7, tables relp_moe_posthoc_*): first-pick rescues, Lu rule without layer 0 (large disagreements vanish), cross-task consistency (exact = RelP), grid coverage, top-20 routing status; RelP paper check (MLP-neuron circuits, attention never ablated). Docs (report, plan, CLAUDE.md incl. fresh-instance env) updated; .gitignore keeps 16 GB of .pt / duplicate jsonl local. Not yet committed.
2026-11-15T01:16:38Z [relp-moe] Phase 7 committed and pushed (user request): 1fd31f7 on main (1,518 files, ~181 MB; 16 GB of .pt and duplicate jsonl gitignored, kept on the root disk).
2026-11-15T01:59:49Z [relp-moe] Phase 8 PLANNED (not started): team-meeting follow-ups written to docs/relp_moe_phase8_plan.md (meeting notes verbatim; stage 1 existing-data analyses, stage 2 GPU on SVA ~4-5 h, stage 3 other tasks, stage 4 larger models; 5 user decisions). CPU preview only (routing classes / route switches, nounpp); no GPU job run.
2026-11-15T02:28:28Z [relp-p8] plan v2 written (docs/relp_moe_phase8_plan.md): scope fixed by the user (stages 1-3 incl. router-aware attribution S2.6 and neuron-level check S2.7; stage 4 deferred); every item specified to command / output level after re-reading the guide, protocol, engine, patch module and runners; stage-3 data inventoried (CounterFact STR 403/404 pairs, WinoGrande and IOI pair sets, two-hop tokenizer check); ~12 GPU-h planned. Awaiting the user's approval; no GPU job run.
2026-11-15T02:34:00Z [relp-p8] USER DECISION: run stage 1 + stage 2 (incl. S2.6 router-aware, S2.7 neurons), then a detailed analysis; stage 3 and stage 4 deferred until the user decides after the analysis. Plan v3; execution START.
2026-11-15T03:00:13Z [relp-p8] S2.5 noise repeats DONE (8/8 paper tasks, 40 discovery pairs each)
2026-11-15T03:12:15Z [relp-p8] code + tests done (moetrace/relp_moe_p8.py, scripts/relp_moe_p8_{run,data,select,analyze,figures}.py, tests/test_relp_moe_p8.py 21/21); smoke on qwen3/nounpp 8 rows: all 6 commands rc=0 (fixed: tracked-neuron accumulation, add-back dtype); S2.5 noise repeats DONE 8/8; chain A (stage 2 GPU) START
2026-11-15T03:28:13Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for qwen3/nounpp
2026-11-15T03:38:05Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for qwen3/simple
2026-11-15T03:52:21Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for qwen3/rc
2026-11-15T04:02:12Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for qwen3/within_rc
2026-11-15T04:05:02Z [relp-p8] chain A: Qwen3 probe/rules/path/freeze/neuron complete 4/4 (D1 bit-identical, D3 unit-mean r >= 0.998); Mixtral started 04:02Z; stage-1 analysis + figures done; interim stage-2 analysis on Qwen3 done
2026-11-15T04:34:32Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for mixtral/nounpp
2026-11-15T04:55:56Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for mixtral/simple
2026-11-15T05:24:50Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for mixtral/rc
2026-11-15T05:46:45Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for mixtral/within_rc
2026-11-15T06:04:28Z [relp-p8] FAIL mixtral/nounpp/addback rc=1 (logs/relp_moe_p8_jobs_mixtral.log)
2026-11-15T06:07:59Z [relp-p8] mixtral/nounpp/addback OOM (evaluate() keeps every group's per-layer pair records; Mixtral I=14336): runner now splits labels into memory-sized passes (from mixtral rc on); nounpp to be rerun after chain A ends
2026-11-15T06:26:08Z [relp-p8] chain A ended with failures (see logs/relp_moe_p8_chain.log)
2026-11-15T06:26:23Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for qwen3/nounpp
2026-11-15T06:26:23Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for qwen3/simple
2026-11-15T06:26:23Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for qwen3/rc
2026-11-15T06:26:23Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for qwen3/within_rc
2026-11-15T06:26:23Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for mixtral/nounpp
2026-11-15T06:26:23Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for mixtral/simple
2026-11-15T06:26:23Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for mixtral/rc
2026-11-15T06:26:23Z [relp-p8] stage 2 GPU (probe/rules/path/freeze/neuron) done for mixtral/within_rc
2026-11-15T06:36:40Z [relp-p8] chain A DONE: stage 2 complete for 2 models x 4 tasks
2026-11-15T06:38:00Z [relp-p8] chain A COMPLETE: stage 2 GPU done for 2 models x 4 tasks (probe, rules, path x2, freeze, neuron, addback; mixtral/nounpp/addback rerun after the OOM fix). Final analysis + figures refreshed.
2026-11-15T06:45:47Z [relp-p8] stages 1-2 COMPLETE: report results/sections/relp_moe_p8.md (+ tables relp_moe_p8_*.md, figures relp_moe_p8_*.png); plan / CLAUDE.md updated; nothing committed; stages 3-4 await the user's decision
2026-11-15T07:00:21Z [relp-p8] USER DECISION: run stage 3 with CounterFact first, then two-hop capitals; WinoGrande and IOI not run. Stage 3 START (design in docs/relp_moe_phase8_plan.md section 8d).
2026-11-15T07:21:58Z [relp-p8] stage 3 code done: lockstep scheduler + evaluate_roles (tests 27/27), scripts/relp_moe_p8_{prepare,run3,analyze3,smoke3}.py, chain scripts/relp_moe_p8_chain_b.sh; CounterFact manifests built (qwen3 200/28/85/90, mixtral 201/27/86/90 rows; ids = pinned tokenizer); smoke qwen3/counterfact 6 rows: 8/8 commands rc=0 (verify 2148/2148; exact and RelP top-2 = L44E069, L42E115 @ final); chain B START
2026-11-15T08:40:09Z [relp-p8] stage 3 GPU done for qwen3/counterfact
2026-11-15T08:40:59Z [relp-p8] stage 3 qwen3/counterfact DONE 8/8 (07:22-08:40Z; patch grid 2.94 M units 47 min). First read: exact and RelP top-5 role units identical (L44E069, L42E115, L47E086, L43E046, L43E005 @ final); final-role last-8 Pearson 0.996; add-back RelP = exact (K=20 0.32 / 0.32, K=200 0.74 / 0.73), Lu order 0.17; subject site L0 RelP 14 % of exact, routing ~58 % of the gap; old-engine cross-check unit means r 0.974 (>= 30 pairs), whole-layer r 1.000. two-hop scans: qwen3 108/128, mixtral 123/128 cities pass; manifests 300/40/40/40 both.
2026-11-15T09:46:39Z [relp-p8] stage 3 GPU done for mixtral/counterfact
2026-11-15T09:47:01Z [relp-p8] stage 3 CounterFact DONE for both models (mixtral 08:40-09:46Z, patch grid 0.67 M units); two-hop started (qwen3 first)
2026-11-15T10:14:41Z [relp-p8] stage 3 GPU done for qwen3/twohop
2026-11-15T10:25:32Z [relp-p8] FAIL stage 3 mixtral/twohop/path rc=1 (logs/relp_moe_p8_jobs_mixtral.log)
2026-11-15T10:26:22Z [relp-p8] mixtral/twohop/path OOM (whole bucket of up to 156 pairs x 9 path points at once): run3 path now chunks pairs inside a bucket (--chunk); rerun queued with --chunk 40
2026-11-15T11:05:55Z [relp-p8] stage 3 GPU done for mixtral/twohop
2026-11-15T11:05:55Z [relp-p8] chain B ended with failures (see logs/relp_moe_p8_chain.log)
2026-11-15T11:11:42Z [relp-p8] stage 3 COMPLETE: chain B done (32/32 runs complete incl. the mixtral/twohop/path rerun with --chunk 40; ~4.0 GPU-h); final analysis (scripts/relp_moe_p8_analyze3.py, figures3) and report section 3 of results/sections/relp_moe_p8.md written; plan / CLAUDE.md updated; nothing committed; stage 4 awaits the user's decision
2026-11-15T16:43:24Z [relp-p8] Phase 8 stages 1-3 committed and pushed (user request): 6af6da3 on main (461 files, ~451 MB, largest file 31 MB). Gitignored and kept on the root disk (~506 MB): resumable *_part_NNN.npz chunks (row counts equal the merged parquet in 28/28 directories), p8_probe/router_logits.npy, stage-3 routes_T*.pt. Stage 4 (larger models) awaits the user's decision.
2026-11-16T17:40:18Z [relp-p8] Renamed the add-back measures (user decision): rescue = denoise share restored, disruption = noise share lost (was plotted as 1 - disruption = "completeness"); faithfulness / completeness now only the RelP paper's keep / remove (mean baseline). Updated scripts/relp_moe_p8_{figures,figures3,analyze,analyze3}.py, regenerated tables relp_moe_p8_{addback,probe}.md, relp_moe_p8s3_{addback,tasks}.md and the six add-back figures (CPU only; all other numbers unchanged, checked against a backup), report / plan / CLAUDE.md wording.
2026-11-16T17:41:51Z [relp-p8] patch-semantics follow-up (user request 2026-11-16): MIX_MODES full / content_both / content_all / renorm / route added to moetrace/relp_moe_p8.py (engine untouched; tests 30/30 incl. a hand-built reference per mode; a 1 % mutation is caught); smoke OK (full = S2.1 add-back r >= 0.997); chain scripts/relp_moe_p8_chain_mix.sh launched (2 models x 4 SVA tasks).
2026-11-16T18:04:39Z [relp-p8] chain mix DONE: SVA add-back under five patch semantics, 2 models x 4 tasks
2026-11-16T18:08:10Z [relp-p8] patch-semantics follow-up analysed: scripts/relp_moe_p8_mix_analyze.py (rescue / disruption naming), table results/tables/relp_moe_p8mix.md, figures relp_moe_p8mix_{modes,rankings}_{qwen3,mixtral}.png, report section 2.1b (+ summary item 1, caveat, files), plan 8c, CLAUDE.md. No ranking comparison changes under any semantics; renorm = full; content-only lowers Qwen3 up to 0.15, Mixtral unchanged. Not committed.
2026-11-18T07:27:23Z [relp-p8] 2026-11-16 follow-ups (rescue / disruption naming; five patch semantics, report section 2.1b) committed and pushed (user request).
2026-11-18T07:28:23Z [relp-p9] Phase 9 approved by the user (steps 1-4: write-up, IG baseline, OLMoE + Mixtral-8x22B, specialization map incl. WinoGrande / IOI + neurons + dense); download of Mixtral-8x22B-v0.1@e1cd34f (281 GB) started (scripts/relp_moe_p9_download.sh).
2026-11-18T07:39:05Z [relp-p9] chain A start (scripts/relp_moe_p9_chain_a.sh): OLMoE bf16 pipeline, OLMoE fp32 noise test, IG over the inputs for Qwen3 / Mixtral
2026-11-18T07:45:30Z [relp-p9] 3a OLMoE bf16 pipeline done for simple
2026-11-18T07:50:32Z [p9-dense] START: dense RelP stream module moetrace/relp_dense_stream.py (dense MLP = one always-routed expert of weight 1; DenseStreamRelP / DenseRuleRelP / load_engine), tests tests/test_relp_dense_stream.py, runner adapter scripts/relp_dense_verify.py; downloads of Qwen3-4B-Base / Mistral-7B-v0.1 wait for the Mixtral-8x22B DONE line
2026-11-18T07:56:32Z [p9-data] READY qwen3/l_ioi rows d/c/v/t = 256/30/112/114
2026-11-18T07:56:32Z [p9-data] READY qwen3/l_bind rows d/c/v/t = 256/32/112/112
2026-11-18T07:56:32Z [p9-data] READY qwen3/l_ant rows d/c/v/t = 252/30/108/114
2026-11-18T07:56:33Z [p9-data] READY qwen3/l_prop rows d/c/v/t = 256/30/110/114
2026-11-18T07:56:33Z [p9-data] READY qwen3/l_ind rows d/c/v/t = 72/16/20/24
2026-11-18T07:56:33Z [p9-data] READY qwen3/e3_e2a rows d/c/v/t = 256/30/112/114
2026-11-18T07:56:33Z [p9-data] READY qwen3/e3_a2e rows d/c/v/t = 148/30/68/70
2026-11-18T07:56:34Z [p9-data] READY qwen3/e1_e2a rows d/c/v/t = 256/32/112/112
2026-11-18T07:56:34Z [p9-data] READY qwen3/e1_a2e rows d/c/v/t = 256/32/112/112
2026-11-18T07:56:34Z [p9-data] READY qwen3/e3p3_a2e rows d/c/v/t = 116/30/54/56
2026-11-18T07:56:34Z [p9-data] READY mixtral/l_ioi rows d/c/v/t = 256/30/112/114
2026-11-18T07:56:35Z [p9-data] READY mixtral/l_bind rows d/c/v/t = 256/32/112/112
2026-11-18T07:56:35Z [p9-data] READY mixtral/l_ant rows d/c/v/t = 252/30/108/114
2026-11-18T07:56:35Z [p9-data] READY mixtral/l_prop rows d/c/v/t = 244/30/106/120
2026-11-18T07:56:35Z [p9-data] READY mixtral/l_ind rows d/c/v/t = 256/32/112/112
2026-11-18T07:56:36Z [p9-data] READY mixtral/e3_e2a rows d/c/v/t = 256/30/112/114
2026-11-18T07:56:36Z [p9-data] READY mixtral/e3_a2e rows d/c/v/t = 126/24/38/38
2026-11-18T07:56:36Z [p9-data] READY mixtral/e1_e2a rows d/c/v/t = 80/20/28/32
2026-11-18T07:56:36Z [p9-data] READY mixtral/e1_a2e rows d/c/v/t = 212/32/72/76
2026-11-18T07:56:36Z [p9-data] READY mixtral/e3p3_a2e rows d/c/v/t = 160/30/64/66
2026-11-18T07:56:37Z [p9-data] READY olmoe/l_ioi rows d/c/v/t = 256/30/112/114
2026-11-18T07:56:37Z [p9-data] READY olmoe/l_bind rows d/c/v/t = 240/32/112/112
2026-11-18T07:56:37Z [p9-data] READY olmoe/l_ant rows d/c/v/t = 252/30/108/114
2026-11-18T07:56:38Z [p9-data] READY olmoe/l_prop rows d/c/v/t = 256/30/116/110
2026-11-18T07:56:38Z [p9-data] READY olmoe/l_ind rows d/c/v/t = 84/16/24/24
2026-11-18T07:56:38Z [p9-data] READY olmoe/e3_e2a rows d/c/v/t = 244/30/104/106
2026-11-18T07:56:38Z [p9-data] READY olmoe/e1_e2a rows d/c/v/t = 172/32/52/56
2026-11-18T07:58:41Z [relp-p9] step 1 written (tables relp_moe_p9_{rc,l0,auc}.md, report section 1); IG (activations) implemented and tested (6/6); chains A (OLMoE + IG paths) and C (IG activations + Phase-9 add-back) launched; agents p9-data and p9-dense running.
2026-11-18T08:01:32Z [p9-data] NOTE 45 manifests in data/relp_p9 (qwen3 10, mixtral 10, olmoe 7, qwen3_4b 10, mistral7b 8); skips in data/relp_p9/skips.json; dense READY lines pending: run scripts/relp_moe_p9_prepare.py check-dense --progress once Qwen3-4B-Base / Mistral-7B-v0.1 are on disk
2026-11-18T08:01:32Z [p9-data] DONE
2026-11-18T08:05:14Z [p9-dense] tests 28/28 pass on tiny Qwen3 / Mistral dense checkpoints (results/relp_dense_dev/pytest_run2.log); mutation check (fused gate_up GEMM, no q/k norm, no MLP rules, q x1.01, native q x1.001, attention rule off): all caught except the fused GEMM, which is bit-identical at tiny shapes; Mixtral-8x22B DONE seen -> downloading Qwen3-4B-Base@906bfd4 then Mistral-7B-v0.1@27d67f1 (logs/relp_dense_download.log)
2026-11-18T08:06:48Z [p9-dense] Qwen3-4B-Base and Mistral-7B-v0.1 downloaded at the pinned revisions (19 s / 33 s, rc=0, no retries; NVMe 28 GB free), pinned in data/relp_sva/models.lock.json (scripts/relp_moe_p9_lock.py); manifests data/relp_sva/qwen3_4b_paper_v1 (no --short-discovery; split files identical to qwen3_paper_v1) and data/relp_sva/mistral7b_paper_v1 (--short-discovery needed: simple has 316 aligned train rows -> discovery 236, as Mixtral; split files identical to mixtral_paper_v1)
2026-11-18T08:09:17Z [relp-p9] 3a OLMoE bf16 pipeline done for nounpp
2026-11-18T08:11:07Z [relp-p9] chain B start (scripts/relp_moe_p9_chain_b.sh): Mixtral-8x22B on SVA (simple nounpp rc within_rc)
2026-11-18T08:11:10Z [relp-p9] Mixtral-8x22B downloaded (281 GB, 36 min), pinned as mixtral22 (models.lock.json), SVA manifests data/relp_sva/mixtral22_paper_v1 = Mixtral-8x7B's token for token (same pairs); chain B launched.
2026-11-18T08:25:54Z [relp-p9] chain D start (scripts/relp_moe_p9_chain_d.sh): step-4 tasks for [qwen3 mixtral olmoe]
2026-11-18T08:32:45Z [p9-dense] verify gate (scripts/relp_sva_moe_run.py verify through scripts/relp_dense_verify.py, bf16, 4 calibration pairs): qwen3_4b simple/rc/within_rc/nounpp PASS (1620 checks each), mistral7b simple/rc/within_rc PASS (1444 checks each), every functional-vs-native HF check max_abs 0.0 (bit-exact, per sequence and batched), RelP forward = plain forward exactly; outputs results/relp_dense_dev/<key>/paper/<task>/verify (bound to relp_dense_stream.py sha256 a1ba8c1d...). mistral7b nounpp and smokes queued behind relp-p9-mixtral22 jobs
2026-11-18T08:41:11Z [relp-p9] chain E start (scripts/relp_moe_p9_chain_e.sh): neuron-level RelP + single-neuron checks for the stage-3 / step-4 cells
2026-11-18T09:24:52Z [p9-dense] mistral7b nounpp verify PASS (1444 checks, HF max_abs 0.0) -> 8/8 gates pass. Smokes (--smoke, 8 discovery rows; results/relp_dense_dev/<key>/paper/{simple,nounpp}/smoke/summary.json): all tools run on both real checkpoints (multi_backward relp/grad/grad_rw, patch_p8 positions + neurons, evaluate_roles, lockstep = alone bit for bit; peak GPU <= 1.7 GB, 23-40 s); exact single-neuron patches vs RelP Pearson 0.94 / 0.94 (qwen3_4b), 0.96 (mistral7b simple); patch_p8's own fused gate_up GEMM vs engine forward: up to 0.067 logit on margins (bf16 ulp, shape-dependent)
2026-11-18T09:56:27Z [relp-p9] step 4 cell done: qwen3/l_ioi
2026-11-18T09:57:47Z [relp-p9] first step-4 cell (qwen3/l_ioi): top-|exact| units are negative writers; signed rankings added to the add-back runners (plan section 10).
2026-11-18T10:24:57Z [p9-dense] runner-level smoke on the full simple task through the adapter (results/relp_dense_dev/<key>/paper/simple/): relp_sva_moe_run score (zero; 300 / 236 discovery rows, 17 / 21 s), evaluate-multi validation (neuron, expert_position; RelP neuron denoise rescue K=50 0.80 / 0.77, K=200 0.98 / 0.99, random 0.00), relp_moe_compare_run endpointB and patch (--max-rows 4) all rc=0. Protocol notes for dense: expert_all_positions (= whole MLP layer, L units) needs --expert-budgets <= L (default 50 > 36 / 32 fails 'Budget exceeds eligible units'); random_matched matches counts per (layer, position), so for MLP units (one per slot) the matched-random control equals the RelP set (uninformative; neurons fine)
2026-11-18T10:24:57Z [p9-dense] DONE: moetrace/relp_dense_stream.py (DenseStreamRelP / DenseRuleRelP / load_engine / gate_probe / identity_extra), tests/test_relp_dense_stream.py 28/28, scripts/relp_dense_verify.py (runner adapter + --smoke), manifests data/relp_sva/{qwen3_4b,mistral7b}_paper_v1, verify gate 8/8 PASS bit-exact; minimal changes for files owned by others in the p9-dense report; nothing committed
2026-11-18T10:27:38Z [p9-data] READY qwen3_4b/l_ioi rows d/c/v/t = 256/30/112/114
2026-11-18T10:27:38Z [p9-data] READY qwen3_4b/l_bind rows d/c/v/t = 256/32/112/112
2026-11-18T10:27:38Z [p9-data] READY qwen3_4b/l_ant rows d/c/v/t = 252/30/108/114
2026-11-18T10:27:38Z [p9-data] READY qwen3_4b/l_prop rows d/c/v/t = 256/30/110/116
2026-11-18T10:27:38Z [p9-data] READY qwen3_4b/l_ind rows d/c/v/t = 248/32/112/112
2026-11-18T10:27:38Z [p9-data] READY qwen3_4b/e3_e2a rows d/c/v/t = 256/30/112/114
2026-11-18T10:27:39Z [p9-data] READY qwen3_4b/e3_a2e rows d/c/v/t = 180/30/62/64
2026-11-18T10:27:39Z [p9-data] READY qwen3_4b/e1_e2a rows d/c/v/t = 220/32/112/112
2026-11-18T10:27:39Z [p9-data] READY qwen3_4b/e1_a2e rows d/c/v/t = 256/32/112/112
2026-11-18T10:27:39Z [p9-data] READY qwen3_4b/e3p3_a2e rows d/c/v/t = 166/30/60/62
2026-11-18T10:27:39Z [p9-data] READY mistral7b/l_ioi rows d/c/v/t = 256/30/112/114
2026-11-18T10:27:39Z [p9-data] READY mistral7b/l_bind rows d/c/v/t = 256/32/112/112
2026-11-18T10:27:39Z [p9-data] READY mistral7b/l_ant rows d/c/v/t = 252/30/108/114
2026-11-18T10:27:39Z [p9-data] READY mistral7b/l_prop rows d/c/v/t = 246/30/114/112
2026-11-18T10:27:40Z [p9-data] READY mistral7b/l_ind rows d/c/v/t = 256/32/112/112
2026-11-18T10:27:40Z [p9-data] READY mistral7b/e3_e2a rows d/c/v/t = 256/30/112/114
2026-11-18T10:27:40Z [p9-data] READY mistral7b/e3_a2e rows d/c/v/t = 136/20/32/34
2026-11-18T10:27:40Z [p9-data] READY mistral7b/e3p3_a2e rows d/c/v/t = 104/26/40/42
2026-11-18T10:28:23Z [relp-p9] chain F start (scripts/relp_moe_p9_chain_f.sh): dense Qwen3-4B / Mistral-7B, SVA + step-4 tasks
2026-11-18T10:28:26Z [relp-p9] dense step-4 manifests checked against the pinned dense tokenizers (18/18, 0 mismatches); dense adapter accepts the Phase-9 runners; chain F (dense Qwen3-4B / Mistral-7B) launched.
2026-11-18T10:44:51Z [p9-dense] re-ran tests/test_relp_dense_stream.py against the coordinator's updated relp_moe_p8.py (agg_positions, 08:13Z): 28/28 pass (results/relp_dense_dev/pytest_run3.log)
2026-11-18T10:45:51Z [relp-p9] p9-dense report received (engine, adapter, verify 8/8); caveats recorded in plan section 10.
2026-11-18T11:06:19Z [relp-p9] 3a OLMoE bf16 pipeline done for rc
2026-11-18T12:56:52Z [relp-p9] step 4 cell done: qwen3/e3_e2a
2026-11-18T13:29:47Z [relp-p9] 3c Mixtral-8x22B done for simple
2026-11-18T14:21:04Z [relp-p9] step 4 cell done: qwen3/l_ant
2026-11-18T14:22:30Z [relp-p9] FAIL mixtral22-nounpp-validation rc=1 (logs/relp_moe_p9_jobs_mixtral22.log)
2026-11-18T14:24:20Z [relp-p9] mixtral22/nounpp/validation OOM (evaluate with 1,040 rows per group); chain B2 (scripts/relp_moe_p9_chain_b2.sh) re-runs chain B's failed steps with --eval-chunk 260 after chain B exits.
2026-11-18T14:26:13Z [relp-p9] FAIL mixtral22-nounpp-test rc=1 (logs/relp_moe_p9_jobs_mixtral22.log)
2026-11-18T15:50:32Z [relp-p9] 4d dense SVA done: qwen3_4b/simple
2026-11-18T16:21:32Z [relp-p9] step 4 cell done: qwen3/l_prop
2026-11-18T18:09:46Z [relp-p9] 3a OLMoE bf16 pipeline done for within_rc
2026-11-18T19:41:31Z [relp-p9] 3c Mixtral-8x22B done for nounpp
2026-11-18T20:02:07Z [relp-p9] step 4 cell done: qwen3/l_bind
2026-11-18T20:39:57Z [relp-p9] FAIL mixtral22-rc-validation rc=1 (logs/relp_moe_p9_jobs_mixtral22.log)
2026-11-18T20:40:59Z [relp-p9] 3b OLMoE fp32 done for simple
2026-11-18T20:46:24Z [relp-p9] FAIL mixtral22-rc-test rc=1 (logs/relp_moe_p9_jobs_mixtral22.log)
2026-11-18T20:52:08Z [relp-p9] step 4 cell done: qwen3/l_ind
2026-11-18T21:09:05Z [relp-p9] 4d dense SVA done: qwen3_4b/nounpp
2026-11-18T23:32:38Z [relp-p9] 3b OLMoE fp32 done for nounpp
2026-11-18T23:52:32Z [relp-p9] step 4 cell done: qwen3/e1_e2a
2026-11-19T03:02:24Z [relp-p9] 3c Mixtral-8x22B done for rc
2026-11-19T04:30:09Z [relp-p9] step 4 cell done: qwen3/e1_a2e
2026-11-19T04:55:16Z [relp-p9] FAIL mixtral22-within_rc-validation rc=1 (logs/relp_moe_p9_jobs_mixtral22.log)
2026-11-19T05:19:41Z [relp-p9] FAIL mixtral22-within_rc-test rc=1 (logs/relp_moe_p9_jobs_mixtral22.log)
2026-11-19T05:36:11Z [relp-p9] 2a / 2b IG paths done for qwen3
2026-11-19T05:38:38Z [relp-p9] 4d dense SVA done: qwen3_4b/rc
2026-11-19T06:12:02Z [relp-p9] FAIL qwen3/e3_a2e/patch rc=1 (logs/relp_moe_p9_jobs_qwen3.log)
2026-11-19T06:13:04Z [relp-p9] qwen3/e3_a2e/patch OOM (long WinoGrande prompts, many length buckets); chain D2 (scripts/relp_moe_p9_chain_d2.sh) re-runs chain D's failed steps with --buf-gb 3 and half the sub-rows after chain D exits.
2026-11-19T08:13:39Z [relp-p9] FAIL qwen3/e3p3_a2e/patch rc=1 (logs/relp_moe_p9_jobs_qwen3.log)
2026-11-19T11:34:34Z [relp-p9] 3c Mixtral-8x22B done for within_rc
2026-11-19T11:34:34Z [relp-p9] chain B ended with failures (see logs/relp_moe_p9_chain.log)
2026-11-19T11:34:53Z [relp-p9] chain B2 start (scripts/relp_moe_p9_chain_b2.sh; re-runs failed steps of chain B with --eval-chunk 260): Mixtral-8x22B on SVA (simple nounpp rc within_rc)
2026-11-19T11:34:53Z [relp-p9] 3c Mixtral-8x22B done for simple
2026-11-19T12:15:27Z [relp-p9] 2a / 2b IG paths done for mixtral
2026-11-19T12:15:27Z [relp-p9] chain A DONE
2026-11-19T12:17:24Z [relp-p9] FAIL mixtral/l_ioi/path rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T12:18:35Z [relp-p9] FAIL mixtral22-nounpp-validation rc=1 (logs/relp_moe_p9_jobs_mixtral22.log)
2026-11-19T12:23:00Z [relp-p9] chain B2 stopped: relp_sva_moe_run evaluate keeps every label's per-layer records, so --eval-chunk does not bound memory and Mixtral-8x22B validation / test (protocol neuron / expert keep-remove) cannot run for nounpp / rc / within_rc on 24 GB; kept for simple; the Phase-9 add-back (rescue / disruption / keep / remove, label passes sized to memory) covers all 4 tasks. Stale launcher shells killed: their command lines contained the chain scripts' text and made chain C's wait loop (pgrep -f relp_moe_p9_chain_a.sh) wait forever.
2026-11-19T12:23:28Z [relp-p9] chain C start (scripts/relp_moe_p9_chain_c.sh): IG (activations) and Phase-9 add-back
2026-11-19T12:57:02Z [relp-p9] step 4 cell done: mixtral/l_ioi
2026-11-19T13:04:38Z [relp-p9] 4d dense SVA done: qwen3_4b/within_rc
2026-11-19T13:14:48Z [relp-p9] FAIL mixtral/e3_e2a/path rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T13:16:46Z [relp-p9] Mixtral step-4 path OOMs at --chunk 30 (l_ioi, e3_e2a); run3 addback --nominate now refuses (in seconds, before loading the model) when the cell's path is not complete, so chain D skips those add-backs and chain D2 runs path (chunk 15) + add-back; chain D3 re-runs the one add-back already computed without IG (mixtral/l_ioi).
2026-11-19T13:24:51Z [relp-p9] FAIL qwen3_4b-l_ioi-path rc=1 (logs/relp_moe_p9_jobs_qwen3_4b.log)
2026-11-19T13:26:11Z [relp-p9] FAIL mixtral/e3_e2a/addback rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T13:26:11Z [relp-p9] step 4 cell done: mixtral/e3_e2a
2026-11-19T13:26:53Z [relp-p9] dense step-4 path OOM at --chunk 100 (length buckets run concurrently); chain F skips the rest of such cells; chain F2 (scripts/relp_moe_p9_chain_f2.sh) completes them with --chunk 25 after chain F exits.
2026-11-19T13:49:56Z [relp-p9] FAIL qwen3_4b-e3_e2a-path rc=1 (logs/relp_moe_p9_jobs_qwen3_4b.log)
2026-11-19T14:42:23Z [relp-p9] 2c IG (activations) done
2026-11-19T15:11:26Z [relp-p9] step 4 cell done: mixtral/l_ant
2026-11-19T15:51:17Z [relp-p9] 4d dense step-4 cell done: qwen3_4b/l_ant
2026-11-19T16:25:24Z [relp-p9] step 4 cell done: mixtral/l_prop
2026-11-19T18:53:46Z [relp-p9] step 4 cell done: mixtral/l_bind
2026-11-19T19:05:24Z [relp-p9] 2d / 2e Phase-9 add-back done
2026-11-19T19:05:24Z [relp-p9] chain C DONE
2026-11-19T19:09:04Z [relp-p9] 4d dense step-4 cell done: qwen3_4b/l_prop
2026-11-19T20:33:41Z [relp-p9] step 4 cell done: mixtral/l_ind
2026-11-19T20:54:38Z [relp-p9] 4d dense step-4 cell done: qwen3_4b/l_bind
2026-11-19T21:09:59Z [relp-p9] step 4 cell done: mixtral/e1_e2a
2026-11-19T21:22:47Z [relp-p9] FAIL mixtral/e1_a2e/path rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T21:36:28Z [relp-p9] FAIL mixtral/e1_a2e/addback rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T21:36:28Z [relp-p9] step 4 cell done: mixtral/e1_a2e
2026-11-19T21:36:44Z [relp-p9] 4d dense step-4 cell done: qwen3_4b/l_ind
2026-11-19T21:47:23Z [relp-p9] FAIL mixtral/e3_a2e/path rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T21:48:22Z [relp-p9] FAIL qwen3_4b-e1_e2a-path rc=1 (logs/relp_moe_p9_jobs_qwen3_4b.log)
2026-11-19T21:51:14Z [relp-p9] FAIL mixtral/e3_a2e/patch rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T22:01:36Z [relp-p9] FAIL qwen3_4b-e1_a2e-path rc=1 (logs/relp_moe_p9_jobs_qwen3_4b.log)
2026-11-19T22:03:02Z [relp-p9] FAIL mixtral/e3p3_a2e/path rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T22:06:00Z [relp-p9] FAIL mixtral/e3p3_a2e/patch rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-19T22:08:11Z [relp-p9] FAIL qwen3_4b-e3_a2e-path rc=1 (logs/relp_moe_p9_jobs_qwen3_4b.log)
2026-11-19T22:13:07Z [relp-p9] FAIL qwen3_4b-e3p3_a2e-path rc=1 (logs/relp_moe_p9_jobs_qwen3_4b.log)
2026-11-19T22:20:07Z [relp-p9] step 4 cell done: olmoe/l_ioi
2026-11-19T22:27:46Z [relp-p9] FAIL olmoe/e3_e2a/patch rc=1 (logs/relp_moe_p9_jobs_olmoe.log)
2026-11-19T22:35:13Z [relp-p9] step 4 cell done: olmoe/l_ant
2026-11-19T22:39:42Z [relp-p9] 4d dense SVA done: mistral7b/simple
2026-11-19T22:45:45Z [relp-p9] step 4 cell done: olmoe/l_prop
2026-11-19T23:01:20Z [relp-p9] step 4 cell done: olmoe/l_bind
2026-11-19T23:09:12Z [relp-p9] 4d dense SVA done: mistral7b/nounpp
2026-11-19T23:10:48Z [relp-p9] step 4 cell done: olmoe/l_ind
2026-11-19T23:21:15Z [relp-p9] step 4 cell done: olmoe/e1_e2a
2026-11-20T00:18:21Z [relp-p9] chain D ended with failures (see logs/relp_moe_p9_chain.log)
2026-11-20T00:19:21Z [relp-p9] chain D2 start (scripts/relp_moe_p9_chain_d2.sh; re-runs failed chain-D steps with --buf-gb 3): step-4 tasks for [qwen3 mixtral olmoe]
2026-11-20T00:40:26Z [relp-p9] step 4 cell done (D2): qwen3/l_ioi
2026-11-20T00:40:26Z [relp-p9] step 4 cell done (D2): qwen3/e3_e2a
2026-11-20T00:40:26Z [relp-p9] step 4 cell done (D2): qwen3/l_ant
2026-11-20T00:40:26Z [relp-p9] step 4 cell done (D2): qwen3/l_prop
2026-11-20T00:40:26Z [relp-p9] step 4 cell done (D2): qwen3/l_bind
2026-11-20T00:40:26Z [relp-p9] step 4 cell done (D2): qwen3/l_ind
2026-11-20T00:40:26Z [relp-p9] step 4 cell done (D2): qwen3/e1_e2a
2026-11-20T00:40:26Z [relp-p9] step 4 cell done (D2): qwen3/e1_a2e
2026-11-20T00:58:42Z [relp-p9] 4d dense SVA done: mistral7b/rc
2026-11-20T01:24:13Z [relp-p9] step 4 cell done (D2): qwen3/e3_a2e
2026-11-20T01:57:44Z [relp-p9] step 4 cell done (D2): qwen3/e3p3_a2e
2026-11-20T02:12:03Z [relp-p9] step 4 cell done (D2): mixtral/l_ioi
2026-11-20T02:15:01Z [relp-p9] FAIL mixtral/e3_e2a/path rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-20T02:16:32Z [relp-p9] FAIL mixtral/e3_e2a/addback rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-20T02:16:32Z [relp-p9] step 4 cell done (D2): mixtral/e3_e2a
2026-11-20T02:16:32Z [relp-p9] step 4 cell done (D2): mixtral/l_ant
2026-11-20T02:16:32Z [relp-p9] step 4 cell done (D2): mixtral/l_prop
2026-11-20T02:16:32Z [relp-p9] step 4 cell done (D2): mixtral/l_bind
2026-11-20T02:16:32Z [relp-p9] step 4 cell done (D2): mixtral/l_ind
2026-11-20T02:16:32Z [relp-p9] step 4 cell done (D2): mixtral/e1_e2a
2026-11-20T03:22:33Z [relp-p9] step 4 cell done (D2): mixtral/e1_a2e
2026-11-20T03:24:35Z [relp-p9] FAIL mixtral/e3_a2e/path rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-20T03:33:40Z [relp-p9] FAIL mixtral/e3_a2e/addback rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-20T03:33:40Z [relp-p9] step 4 cell done (D2): mixtral/e3_a2e
2026-11-20T03:36:44Z [relp-p9] FAIL mixtral/e3p3_a2e/path rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-20T03:39:42Z [relp-p9] 4d dense SVA done: mistral7b/within_rc
2026-11-20T03:47:58Z [relp-p9] FAIL mixtral/e3p3_a2e/addback rc=1 (logs/relp_moe_p9_jobs_mixtral.log)
2026-11-20T03:47:58Z [relp-p9] step 4 cell done (D2): mixtral/e3p3_a2e
2026-11-20T03:47:58Z [relp-p9] step 4 cell done (D2): olmoe/l_ioi
2026-11-20T03:51:35Z [relp-p9] FAIL mistral7b-l_ioi-path rc=1 (logs/relp_moe_p9_jobs_mistral7b.log)
2026-11-20T04:01:19Z [relp-p9] step 4 cell done (D2): olmoe/e3_e2a
2026-11-20T04:01:19Z [relp-p9] step 4 cell done (D2): olmoe/l_ant
2026-11-20T04:01:19Z [relp-p9] step 4 cell done (D2): olmoe/l_prop
2026-11-20T04:01:19Z [relp-p9] step 4 cell done (D2): olmoe/l_bind
2026-11-20T04:01:19Z [relp-p9] step 4 cell done (D2): olmoe/l_ind
2026-11-20T04:01:20Z [relp-p9] step 4 cell done (D2): olmoe/e1_e2a
2026-11-20T04:01:20Z [relp-p9] chain D2 ended with failures (see logs/relp_moe_p9_chain.log)
2026-11-20T04:55:03Z [relp-p9] chain D3 DONE
2026-11-20T04:55:38Z [relp-p9] FAIL mistral7b-e3_e2a-path rc=1 (logs/relp_moe_p9_jobs_mistral7b.log)
2026-11-20T05:03:19Z [relp-p9] FAIL mistral7b-l_ant-path rc=1 (logs/relp_moe_p9_jobs_mistral7b.log)
2026-11-20T05:32:56Z [relp-p9] 4d dense step-4 cell done: mistral7b/l_prop
2026-11-20T05:40:15Z [relp-p9] FAIL mistral7b-l_bind-path rc=1 (logs/relp_moe_p9_jobs_mistral7b.log)
2026-11-20T05:48:42Z [relp-p9] FAIL mistral7b-l_ind-path rc=1 (logs/relp_moe_p9_jobs_mistral7b.log)
2026-11-20T05:56:51Z [relp-p9] FAIL mistral7b-e3_a2e-path rc=1 (logs/relp_moe_p9_jobs_mistral7b.log)
2026-11-20T06:11:06Z [relp-p9] FAIL mistral7b-e3p3_a2e-path rc=1 (logs/relp_moe_p9_jobs_mistral7b.log)
2026-11-20T06:11:06Z [relp-p9] chain F ended with failures (see logs/relp_moe_p9_chain.log)
2026-11-20T06:11:20Z [relp-p9] chain F2 start (scripts/relp_moe_p9_chain_f2.sh): dense step-4 cells with path --chunk 25
2026-11-20T06:41:07Z [relp-p9] 4d dense step-4 cell done (F2): qwen3_4b/l_ioi
2026-11-20T06:46:04Z [relp-p9] FAIL qwen3_4b-e3_e2a-path rc=1 (F2)
2026-11-20T06:46:04Z [relp-p9] 4d dense step-4 cell done (F2): qwen3_4b/l_ant
2026-11-20T06:46:04Z [relp-p9] 4d dense step-4 cell done (F2): qwen3_4b/l_prop
2026-11-20T06:46:04Z [relp-p9] 4d dense step-4 cell done (F2): qwen3_4b/l_bind
2026-11-20T06:46:04Z [relp-p9] 4d dense step-4 cell done (F2): qwen3_4b/l_ind
2026-11-20T07:15:07Z [relp-p9] 4d dense step-4 cell done (F2): qwen3_4b/e1_e2a
2026-11-20T07:43:18Z [relp-p9] 4d dense step-4 cell done (F2): qwen3_4b/e1_a2e
2026-11-20T07:46:31Z [relp-p9] FAIL qwen3_4b-e3_a2e-path rc=1 (F2)
2026-11-20T07:49:24Z [relp-p9] FAIL qwen3_4b-e3p3_a2e-path rc=1 (F2)
2026-11-20T07:52:32Z [relp-p9] FAIL mistral7b-l_ioi-path rc=1 (F2)
2026-11-20T07:55:32Z [relp-p9] FAIL mistral7b-e3_e2a-path rc=1 (F2)
2026-11-20T08:30:53Z [relp-p9] 4d dense step-4 cell done (F2): mistral7b/l_ant
2026-11-20T08:30:53Z [relp-p9] 4d dense step-4 cell done (F2): mistral7b/l_prop
2026-11-20T08:52:24Z [relp-p9] 4d dense step-4 cell done (F2): mistral7b/l_bind
2026-11-20T09:10:36Z [relp-p9] 4d dense step-4 cell done (F2): mistral7b/l_ind
2026-11-20T09:11:12Z [relp-p9] FAIL mistral7b-e3_a2e-path rc=1 (F2)
2026-11-20T09:11:45Z [relp-p9] FAIL mistral7b-e3p3_a2e-path rc=1 (F2)
2026-11-20T09:11:45Z [relp-p9] chain F2 ended with failures (see logs/relp_moe_p9_chain.log)
2026-11-20T09:12:40Z [relp-p9] chain E DONE
2026-11-20T16:40:42Z [relp-p9] chain G start (scripts/relp_moe_p9_chain_g.sh): 10 step-4 cells whose IG path OOMed, path with --bucket-batch 2
2026-11-20T16:40:45Z [relp-p9] all chains A-F2 ended by 2026-11-20 09:12Z (GPU idle until now: no session alive); 10 cells left with OOM'd IG paths; run3 gained --bucket-batch (identical scores up to 1e-6); chain G launched.
2026-11-20T18:01:10Z [relp-p9] step 4 cell done (G): mixtral/e3_e2a
2026-11-20T18:49:18Z [relp-p9] step 4 cell done (G): mixtral/e3_a2e
2026-11-20T19:58:22Z [relp-p9] step 4 cell done (G): mixtral/e3p3_a2e
2026-11-20T20:09:52Z [relp-p9] step 4 cell done (G): qwen3_4b/e3_e2a
2026-11-20T20:20:25Z [relp-p9] step 4 cell done (G): qwen3_4b/e3_a2e
2026-11-20T20:30:16Z [relp-p9] step 4 cell done (G): qwen3_4b/e3p3_a2e
2026-11-20T20:45:16Z [relp-p9] step 4 cell done (G): mistral7b/l_ioi
2026-11-20T21:03:02Z [relp-p9] FAIL mistral7b/e3_e2a/neuronpatch rc=1 (G)
2026-11-20T21:03:02Z [relp-p9] step 4 cell done (G): mistral7b/e3_e2a
2026-11-20T21:13:55Z [relp-p9] FAIL mistral7b/e3_a2e/neuronpatch rc=1 (G)
2026-11-20T21:13:55Z [relp-p9] step 4 cell done (G): mistral7b/e3_a2e
2026-11-20T21:25:28Z [relp-p9] FAIL mistral7b/e3p3_a2e/neuronpatch rc=1 (G)
2026-11-20T21:25:28Z [relp-p9] step 4 cell done (G): mistral7b/e3p3_a2e
2026-11-20T21:25:28Z [relp-p9] chain G ended with failures (see logs/relp_moe_p9_chain.log)
2026-11-20T23:54:22Z [relp-p9] mistral7b e3_e2a / e3_a2e / e3p3_a2e neuronpatch re-run with --sub-rows 300 --buf-gb 2 (OOM in chain G).
2026-11-20T23:58:39Z [relp-p9] Phase 9 COMPLETE: all GPU work done (54.3 GPU-h), analyses / figures / report results/sections/relp_moe_p9.md written; plan, CLAUDE.md updated; nothing committed.
2026-11-22T20:35Z [relp-xcheck] Cloned TransluceAI/circuits (HEAD 2d215d4 = our data commit) to /home/ubuntu/ext/TransluceAI_circuits; step 1 code comparison done: RelP rules / node / score sign / aggregation / ranking identical; faithfulness baseline differs (their patch-batch mean vs our calibration clean mean); paper's node-level IG = IG over activations, not inputs. docs/relp_transluce_check.md
2026-11-22T21:07Z [relp-xcheck] Step 2 env ready (authors' uv lock, /home/ubuntu/ext/TransluceAI_circuits/.venv). FOUND: their RelP replacement model has no causal mask under their locked transformers 4.57.3 (custom attn 'noqk' not registered for mask creation -> attention_mask=None); fix = register noqk->eager_mask in our driver. Chain scripts/relp_xcheck_chain.sh launched 21:04Z (relp fixed / as released / their IG; 4 SVA tasks; Qwen3-4B). simple: fixed RelP vs ours Pearson 1.000, top-100 overlap 0.99.
2026-11-22T21:17Z [relp-xcheck] stage relp done (failures so far: 0)
2026-11-22T21:30Z [relp-xcheck] stage relp_released done (failures so far: 0)
2026-11-22T21:43Z [relp-xcheck] FAILED xcheck-ig-rc
2026-11-22T21:43Z [relp-xcheck] FAILED xcheck-fc-ig-rc
2026-11-22T21:50Z [relp-xcheck] stage ig done (failures so far: 2)
2026-11-22T21:50Z [relp-xcheck] chain done (failures: 2)
2026-11-22T22:02Z [relp-xcheck] ig rc rerun (batch 4, OOM at 10) done
2026-11-22T22:03Z [relp-xcheck] Step 2 DONE (~1 GPU-h): mask-restored authors' RelP = ours on 4 SVA tasks (Pearson 1.000, top-100 overlap 0.99-1.00); as released Pearson 0.63-0.80, worse circuits; faithfulness baseline difference <= ~0.1 (completeness <= 0.01); their IG (activations) less faithful than RelP at equal K. docs/relp_transluce_check.md section 2c.
2026-11-23T04:58Z [relp-xcheck] FOUND 2: authors' IG baseline (patching_effect_ig, 10 alphas as tracer.invoke blocks) does not interpolate under nnsight 0.3.7 (set_activation in multi-invoke traces ignored) -> = plain gradient; correct IG over activations recovers the layer-0 site (75-92% with 10 left points). Layer-0 subject MLP: rescue 0.97-0.99 alone, but mean-ablating it leaves 0.62-0.95 (redundant) -> faithfulness tests do not need it. Chain scripts/relp_xcheck_chain2.sh (ig_fixed, 4 tasks, ~2 h) started. docs/relp_transluce_check.md 2d.
- 2026-11-23T06:59Z [relp-p9] Method-comparison figures (CPU, user request): scripts/relp_moe_p9_cmp_data.py -> results/relp_p9/analysis/cmp_{units,early,cost}.parquet; scripts/relp_moe_p9_cmp_figures.py -> results/figures/relp_moe_p9_cmp_{rescue,faithfulness,completeness}_curves, scoreboard, cost, frontier_{rescue,faithfulness,completeness}, early_site, early_rank, scatter, path_margin, ig_kinds .png + results/tables/relp_moe_p9_cmp.md. Findings: IG wins rescue (swap) but not the RelP paper's mean-baseline faithfulness / completeness (path methods tie there; at K=20 completeness one-point RelP / exact beat IG in Qwen3 0.27 vs 0.45); Qwen3 early site = only the whole layer matters (best single expert 1% of it; exact and RelP rank early units 26-31, IG rank 1 with 8 of its top 20 early). Not committed.
2026-11-23T07:53Z [relp-xcheck] ig_fixed chain done (failures: 0)
- 2026-11-23T17:30Z [relp-p9] Early-site caveat (CPU check, cmp_units/cmp_early): the 'early-site share' (method score summed over layers 0-2 at the changed word / sum of the three whole-layer patches; also the report's 'frozen-router path 0.68-1.50') mixes layers: at layers 1-2 the whole-layer patch is ~0 (0.07-0.70 logits) while IG puts 2.6-7.2 logits there (relayed flow, counted again per layer). Layer 0 alone, 4-task means, IG path-integral / whole-layer patch: Qwen3 0.72, Mixtral-8x7B 0.65, 8x22B 0.54, Qwen3-4B 0.92, Mistral-7B 1.82. Strongest early unit, IG / single patch: Mixtral L0E002 0.60 (4.60 vs 7.68), Qwen3 L2E115 ~30x (1.95 vs 0.06). So 'path-integral IG overshoots the early site' is not a general result; per-layer / per-unit comparison is the clean one.
- 2026-11-23T17:52Z [relp-p9] Caveat on the route-switch count (route_changes, Phase 7 diagnose / Phase 8 freeze): it counts later (layer, position) top-k sets that differ from the unpatched run at ALL positions, including positions before the patched one, where only bf16 batch-shape differences can flip near-tied routers. Evidence: Qwen3 simple (T = 2, subject at position 1) whole-layer-0 patch median 55 switches > 47 possible at the subject position. Single layer-0 experts at the subject register 15-70 switches with effects 0.00-0.05. So the count cannot show whether a patch moves later routing toward the A run's; the freeze effects (natural vs later sets frozen: Qwen3 L0 5.84/4.90/3.82/5.38 -> 0.88/1.47/1.60/0.98; answer flips 0.56-0.65 -> 0.04-0.21; Mixtral unchanged) are unaffected.
- 2026-11-23T18:43Z [relp-p9] Dense early-site check (CPU, first 3 layers, 40 SVA pairs, scratch script, no GPU): at the changed word Qwen3-4B's layer-0 MLP writes an A-B difference 7x the embedding's (6.2 vs 0.84; residual difference after L2 cos 0.87 with it) -> one unit restores 0.97-1.00; Mistral-7B's embedding / MLP0 / MLP1 / MLP2 differences are comparable (0.17 / 0.11 / 0.17 / 0.25) -> L0 alone 0.37-0.49, L0 + L1/L2 (IG's top 2) 0.85-0.96. Caveat noted: the early-site figure's reference (sum of single-layer patches) underestimates joint multi-layer effects (Mistral ratio 4.09).
- 2026-11-23T18:49Z [relp-p9] Path-step check (CPU fp32, transformers, no GPU; scripts/relp_moe_p9_pathstep_{cpu,figure}.py -> results/relp_p9/analysis/pathstep_{qwen3_4b,mistral7b}.parquet, results/figures/relp_moe_p9_pathstep.png): 40 discovery pairs x 4 SVA tasks, 33 points on the B->A embedding line, residual / attention / MLP at the changed word and the final position. Endpoints match the bf16 engine (means within 0.01). F: 81-92 % of its change inside the steepest 1/8 of the path. Sharpness (steepest-1/8 share; straight line 0.125) of the residual at the changed word grows steadily with depth: embedding 0.13, layer 0 0.13-0.14, quarter depth ~0.25-0.35, last layer 0.74-0.79; largest single-layer rise 0.05-0.07 -> no single layer makes the step. Layer-0 MLP output is still linear (0.14). The step's position is set in the first ~4 layers (Qwen3-4B: halfway point 0.45-0.55 at layer 0 -> 0.37-0.65 at layer 4 = its final spread; corr with F's crossing 0.95 at layer 4). Stored 9-point path data: all six models flat at B (F progress at alpha = 0.25: 0.3-1.2 %, straight line 25 %), crossing at alpha 0.43-0.56 (Qwen3-4B 0.32-0.68).
- 2026-11-23T21:50Z [relp-xcheck] ig_fixed results (chain2 done 07:53Z, 0 failures, ~2.9 GPU-h; compare/explain re-run): authors' IG over activations WITH interpolation beats RelP on the authors' own faithfulness test, mean of 4 SVA tasks K=50/100/200: 0.26/0.53/0.98 vs RelP 0.07/0.14/0.69 (4/4 tasks each K), tie from K=500; completeness worse at K=5-10 (0.85/0.61 vs 0.73/0.56), equal from 50. IG fixed top-1 = layer-0 subject neuron in 4/4, 18-23% of top 200 in L0-2, early recovery 0.91-0.995. Paper's node-level 'RelP > IG' = artefact of the non-interpolating IG. Amended 2d item 3 (early site useless alone, useful together with late writers). docs/relp_transluce_check.md 2d item 5.
2026-11-23T21:48Z [relp-p10] Team meeting (week of 2026-11-23) recorded and planned: docs/relp_moe_phase10_plan.md (notes verbatim, note -> evidence -> gap table N1-N19, paper outline under Sarah's storyline (user: team inclines to it; target ICML / COLM), literature items L1-L8 with a seed scan, CPU analyses A1-A11, GPU experiments X1-X10 in tiers 0 / 1 / 2, decisions D1-D8). PLAN ONLY: nothing run, no GPU tier approved, nothing committed. CLAUDE.md sections 1 / 3 / 8 updated.
- 2026-11-23T21:50Z [relp-p9] Chinese Phase-9 results summary written (user request, CPU only): docs/relp_moe_phase9_summary.md - conclusions, glossary, methods / cost, steps 1-4 (method, result, claim, table, figure), predictions, 11-23 checks (early site by layer, dense early site, path step, route-switch count), authors' code cross-check incl. ig_fixed, the 14 team questions, 20 figures embedded, 24 table files, caveats, pending decisions, corrections to earlier chat answers. Not committed.
2026-11-23T21:50Z [relp-p10] Seed literature scan (3 sub-agents, web) folded into docs/relp_moe_phase10_plan.md section 5.1: IG variants and their provenance, RelP / half-rule origin, MoE interpretability incl. five close 2026 papers (arXiv 2611.26075, 2610.24521, 2605.23080, 2606.10703, 2604.02178), evaluation tests / circuit size, venue dates (ICML 2027 paper 2027-01-22; COLM 2027 unannounced). Timeline with a 2026-12-14 venue checkpoint in section 9. Full review = first to-do.
- 2026-11-23T22:22Z [relp-p9] Pre-commit check (user request to commit and push): tests 139 (p8 / p9 / dense) + 42 (Phase 7 RelP) passed; secret / email scan clean; .gitignore 'Phase 9' block keeps ~1.08 GB of regenerable files on the root disk only (step-4 routes_T*.pt, *_part_NNN.npz chunks merged into their parquet, superseded *_incomplete_<time> runs, dense dev aggregates / interventions, cross-check nodes_*.pt); ~1.07 GB committed (largest file 16 MB). Phase 9 + authors'-code cross-check + Phase 10 plan (plan only) committed and pushed.
2026-11-23T22:44Z [p10] Llama-3.1-8B downloaded and verified (4 shards = official sha256): /opt/dlami/nvme/hf/hub/models--NousResearch--Meta-Llama-3.1-8B/snapshots/1f47e50cdbe801ad8a5174156ec3a0655108fb9f
2026-11-23T22:44Z [relp-p10] Execution started (user decisions 2026-11-23: Llama-3.1-8B + closest Llama-family MoE with a new engine; tiers 0-2 approved, run in order with monitoring; CPU analyses and per-topic deep literature research in parallel). Llama-3.1-8B from NousResearch/Meta-Llama-3.1-8B@1f47e50 (files identical to meta-llama/Llama-3.1-8B; shard sha256 verified). Agents and ownership: docs/relp_moe_phase10_plan.md section 11.
2026-11-23T22:53:31Z [p10-llama] Llama-3.1-8B snapshot lacked its json files (the download script's --include list was parsed as file names; only *.safetensors, LICENSE, USE_POLICY.md came down). Downloaded config.json, generation_config.json, model.safetensors.index.json, special_tokens_map.json, tokenizer.json, tokenizer_config.json (9.2 MB) at the pinned revision; git blob ids = the repo tree listing (= meta-llama per plan 11.2).
2026-11-23T22:57Z [p10-gran] Started A8 (position-free experts, CPU) and A10 (no counterfactual, CPU). Finding: score_zero / score_mean are the SAME paired RelP (endpoint A); zero / mean name the keep / remove ablation baseline, not an attribution baseline; no unpaired attribution exists on disk. Finding: position-free ('all' / expert_all_positions) add-back already exists for stage-3 / step-4 cells (Phase 9 addback) and for SVA Qwen3 / Mixtral / OLMoE (p8_addback, Phase-8 rankings only).
2026-11-23T22:57Z [relp-p10] User approved deleting Mixtral-8x22B (281 GB, revision e1cd34ff) when the NVMe space is needed; to be done by the coordinator after X8 on Mixtral-8x22B finishes and no job uses it.
2026-11-23T23:01:57Z [p10-mech] X3 outside-engine replication of Mixtral L0E002 DONE (job p10-mech-l0e002-hf, 112 s GPU; scripts/relp_moe_p10_l0e002_hf.py in the authors' env, transformers 4.57.3 / torch 2.9, no moetrace import; 40 discovery pairs x 4 SVA tasks x 2 directions): E002 swap restores 0.90-0.98 of F_A - F_B (9.75 / 8.08 / 6.20 / 7.60 logits), per-pair Pearson vs our engine 0.999 (E2), 0.999 (whole layer-0 MoE), mean diff <= 0.03; co-routed expert, layer-0 attention, embedding skip path, whole MoE except E2: <= 0.03 each. Verdict: real, not an engine bug. results/tables/relp_moe_p10_l0e002_hf.md
2026-11-23T23:06:07Z [p10-llama] Llama engine: scripts/relp_p10_llama_engine.py (LlamaStreamRelP / LlamaRuleRelP subclass the dense engine; moetrace/relp_dense_stream.py left byte-identical so the Phase-9 dense verification identities stay valid; RoPE = transformers' LlamaRotaryEmbedding, llama3 scaling). tests/test_relp_dense_stream.py: llama added to every parametrised test + 2 Llama tests (tiny llama3-RoPE checkpoint): 43 / 43 pass (GPU queue p10-llama-tests, 187 s). SVA manifests data/relp_sva/llama31_8b_paper_v1 (lock entry llama31_8b; BOS <|begin_of_text|> kept = tokenizer default; 300/40/40/40 per task).
2026-11-23T23:07:35Z [p10-x1] X1 code: moetrace/relp_moe_p10_eval.py (class means, keep / remove evaluation, two baselines), run3 addback --keep-remove; tests/test_relp_moe_p10_eval.py 14/14 pass (= protocol evaluate() with fixed roles, per-row roles = single-row runs, class means = brute force, 5 families); noise / denoise add-back bit-identical after the change (olmoe/l_ind re-run: 29,568 rows equal, rankings equal).
2026-11-23T23:08:45Z [p10-gran] X9 chain start (scripts/relp_moe_p10_posfree_chain.sh): position-free SVA add-back, OLMoE smoke first
2026-11-23T23:08:47Z [p10-gran] X7a chain start (scripts/relp_moe_p10_nocf_chain.sh): unpaired RelP on SVA + held-out tests, six models
2026-11-23T23:09Z [p10-gran] Chains launched (tier 2, low priority): scripts/relp_moe_p10_posfree_chain.sh (X9, SVA position-free add-back, olmoe/qwen3/mixtral/mixtral22 x 4 tasks, est. ~2.7 GPU-h, 8x22B ~2 h of it) and scripts/relp_moe_p10_nocf_chain.sh (X7 part a: unpaired RelP = Arora et al.'s no-counterfactual variant on SVA, six models, + held-out tests; est. ~1.5 GPU-h). A8 tables written: results/tables/relp_moe_p10_posfree_a8.md.
2026-11-23T23:10Z [relp-p10] X3 verdict from p10-mech: Mixtral L0E002 replicated outside our engines (Pearson 0.999 per pair) -> real, not a bug. Llama-family MoE chosen: LLaMA-MoE v2 top-2 + residual (top-1 + shared), dense parent Llama-3-8B-Instruct (Llama-4 Scout is not an MoE version of Llama-3.1-8B; fallback if the competence scan fails). Agent p10-llamamoe started (engine on tiny checkpoints until the NVMe is freed). Plan 11.6.
2026-11-23T23:14:29Z [p10-llama] DONE X5 verify (Llama-3.1-8B, 4 SVA tasks, results/relp_sva_moe/llama31_8b/paper/*/verify)
2026-11-23T23:17:56Z [p10-gran] X9 model done: olmoe
2026-11-23T23:34:10Z [p10-gran] X9 model done: qwen3
2026-11-23T23:47:13Z [p10-llama] X5 SVA pipeline done: llama31_8b/simple
2026-11-23T23:59:48Z [p10-gran] X9 model done: mixtral
2026-11-24T01:15:48Z [p10-gran] X7a cell done: olmoe/simple
2026-11-24T01:40:15Z [p10-gran] X9 model done: mixtral22
2026-11-24T01:40:15Z [p10-gran] X9 chain done (failures: 0)
2026-11-24T01:47:53Z [p10-llama] X5 SVA pipeline done: llama31_8b/nounpp
2026-11-24T01:48:48Z [p10-gran] X7a cell done: olmoe/nounpp
2026-11-24T01:54:26Z [p10-gran] X7a cell done: olmoe/rc
2026-11-24T02:01:25Z [p10-gran] X7a cell done: olmoe/within_rc
2026-11-24T02:10:21Z [p10-llama] X5 SVA pipeline done: llama31_8b/rc
2026-11-24T02:15:06Z [p10-gran] X7a cell done: qwen3/simple
2026-11-24T02:27:03Z [p10-gran] X7a cell done: qwen3/nounpp
2026-11-24T02:38:54Z [p10-gran] X7a cell done: qwen3/rc
2026-11-24T02:45:07Z [p10-llama] X5 SVA pipeline done: llama31_8b/within_rc
2026-11-24T02:45:07Z [p10-llama] DONE X5 addback (Llama-3.1-8B held-out add-back, 4 SVA tasks, results/relp_sva_moe/llama31_8b/paper/*/p9_addback)
2026-11-24T03:01:00Z [p10-gran] X7a cell done: qwen3/within_rc
2026-11-24T03:16:49Z [p10-llama] DONE X5 neurons (single-neuron patches, 4 SVA tasks)
2026-11-24T03:16:49Z [p10-llama] DONE X5 chain (part 1, our pipeline; 0 failures)
2026-11-24T03:22:38Z [p10-gran] X7a cell done: mixtral/simple
2026-11-24T03:32:55Z [p10-gran] X7a cell done: mixtral/nounpp
2026-11-24T03:43:42Z [p10-gran] X7a cell done: mixtral/rc
2026-11-24T03:48Z [relp-p10] Usage limit (~23:15Z-03:30Z) stopped all 13 agents; detached chains survived (p10-llama part 1 finished 03:16Z, p10-gran X9 done, X7a running). All agents resumed from disk 03:50Z; monitor and the Mixtral-8x22B deletion watcher re-armed.
2026-11-24T03:52:18Z [p10-llama] X5 part 2 launched: scripts/relp_p10_llama_xcheck_chain.sh (authors' code on Llama-3.1-8B: their pipeline relp_fixed / relp_released / ig_fixed / ig_released x 4 SVA tasks + their code on our pairs; batched ig_fixed = per-alpha traces within bf16 noise, selftest results/relp_xcheck/llama31_8b/selftest_igfixed_simple.json). Part-1 table: results/tables/relp_moe_p10_llama_ours.md.
2026-11-24T03:56:13Z [p10-mech] DONE A11: marked caveat notes added - relp_moe_p9.md section 2.1 (early-site share mixes layers; per-layer table: layer-0 IG path-integral / whole-layer patch Qwen3 0.72, Mixtral-8x7B 0.65, 8x22B 0.54, Qwen3-4B 0.92, Mistral-7B 1.82; RelP 0.02-0.05) and section 7 (route-switch counts include positions before the patch); relp_moe_p8.md section 2.8 note + 5 pointers where route_changes counts are evidence. Nothing else rewritten.
2026-11-24T03:57Z [relp-p10] lit-novelty done: docs/lit/moe_attribution_novelty.md (65 entries, claim table, related-work paragraph). Method comparison vs exhaustive expert patching (claim h) novel; (a)-(g) partially pre-empted (closest: Xu et al. 2611.26075, Shabalin & Piotrowski 2610.24521, Goodfire 'Neurons as an Interpretable Basis' 2026-11-10, Nguyen 2605.23080, Marks et al., Herbst et al.).
2026-11-24T03:58Z [relp-p10] lit-relp done: docs/lit/relp_rules.md. Half rule = zero-baseline split (RUDDER / Arras 2019); exact counterfactual product split Δa·(b+b')/2 + Δb·(a+a')/2 sent to p10-methods as X10 variant 'RelP-cf' (+ routing-product version, gate-detached, LXT router split).
2026-11-24T03:58:42Z [p10-x1] X1 chain start (scripts/relp_moe_p10_x1_chain.sh): keep / remove on the non-SVA tasks, models [olmoe qwen3_4b mistral7b qwen3 mixtral]
2026-11-24T03:58:45Z [p10-x1] X1 tests 29/29 (incl. a fast mean lookup = engine mean path, fp32 / bf16); OLMoE smoke olmoe/l_ind (engine path, both baselines on every label) 223 s vs 92 s noise/denoise, kept as addback_kr_smoke_enginepath. Chain scripts/relp_moe_p10_x1_chain.sh launched detached (49 cells: olmoe 7, qwen3_4b 10, mistral7b 8, qwen3 12, mixtral 12; patch_batch baseline for signed rankings + random + all, cal_clean for every label).
2026-11-24T03:58Z [relp-p10] lit-ig and lit-early done (docs/lit/ig_methods.md, docs/lit/early_experts.md). L0E002 not reported elsewhere; robustness checks X3b (hundreds of noun pairs, knockout, k at layer 0, forced routing, Mistral neuron match, no BOS) sent to p10-mech. Correction: 2609.35890 is not an EAP-GP non-replication.
2026-11-24T04:01Z [p10-gran] DONE A8 (position-free experts, CPU): scripts/relp_moe_p10_posfree_a8.py -> results/tables/relp_moe_p10_posfree_a8.md. Within a task the position-free list = the expert-position list (top-20 overlap 0.96 SVA / 0.88-0.95 other; top 20 expert-positions hold 19-20 distinct experts); across tasks position-free units raise SVA-SVA Jaccard only where early units sit at different positions (Mixtral exact 0.46 vs 0.32, IG 0.46-0.62 vs 0.22-0.33); task families stay disjoint (SVA vs other 0.00-0.13).
2026-11-24T04:01Z [p10-gran] DONE X9 (position-free add-back): SVA 16 GPU jobs (2.1 GPU-h, 0 failures) + Phase-9 'all' units of the other tasks; scripts/relp_moe_p10_posfree_{run,x9}.py -> results/tables/relp_moe_p10_posfree_x9.md, results/figures/relp_moe_p10_posfree_x9.png. Same curves where the changed word is one token (SVA task means within 0.08); much better for multi-token subjects (Mixtral CounterFact K=20 exact 0.60 -> 0.95, IG 0.56 -> 0.98, RelP 0.51 -> 0.81); Mixtral-8x22B early site stays distributed (exact 0.66 -> 0.68).
2026-11-24T04:06Z [p10-metrics] DONE A1-A4 (SVA, 7 models incl. Llama-3.1-8B; CPU): results/sections/relp_moe_p10_metrics.md; tables results/tables/relp_moe_p10_{tests,sparsity,combined,tradeoff}.md; figures results/figures/relp_moe_p10_{tests_curves,tests_anatomy,tests_interaction,sparsity_expert,sparsity_neuron,sparsity_granularity,combined,tradeoff}.png; data results/relp_p10/metrics/. Findings: rescue = disruption (Pearson >= 0.997); every single unit keeps <= 0.11; I = 1 - faithfulness - completeness value 0.08-0.69 at K = 20 in MoE (AND along the path); keep tracks slots per layer (Spearman 0.87); Mixtral-8x22B K = 20 sets reach 0.21-0.25 slots per layer, keep 0.5 needs ~0.72 (~72 units); combined-score W 0.14 (completeness) - 0.84 (faithfulness CMD); recommendation: 3-number profile over the log share of routed units + H_3 as summary. Pending: X1 non-SVA keep / remove (chain started 03:58Z; scripts/relp_moe_p10_metrics_nonsva.py ready), p10-methods neuron curves. Re-run: scripts/relp_moe_p10_metrics_all.py
2026-11-24T04:07Z [relp-p10] p10-metrics A1-A4 (SVA, 7 models) done; follow-ups sent: signed versions of grad / path_relp / path_grad / ig_inputs_std / ig_act (p10-methods), counterfactual keep / remove cell keep_cf (p10-x1). Recommended summary: three-area profile over the routed-unit share + CMD.
2026-11-24T04:08:51Z [p10-mech] DONE X3b necessity (job p10-mech-l0e002-superexpert, 119 s, outside our engines; 40 pairs x 4 SVA tasks): knocking out L0E002 at the subject leaves the paired difference at 0.99-1.01 of base (zero and re-route alike; all positions 0.97-0.98); its co-routed partner the same; L0E002 is sufficient (swap 0.90-0.98) but not necessary. Super expert L1E3 at <s> (weight 0.90): zeroing removes the massive activation (residual norm 2995 -> 37) and lowers D only 4-16 %; re-routing <s> to the next expert collapses D to ~0 (accuracy 0.13-0.23). results/relp_p10/l0e002/superexpert/
2026-11-24T04:09:38Z [p10-methods] Code ready and tested (tests/test_relp_moe_p10_methods.py; smoke on OLMoE / Qwen3-4B): moetrace/relp_moe_p10_methods.py (set patches + Shapley for X8, IG over the activations at selected layers with both endpoint conventions and neuron totals, multi-step path triples, counterfactual product rules, neuron-level role evaluation), scripts/relp_moe_p10_methods_{run,run3,common,x8_analyze,analyze}.py, additive --extra-scores / --rankings in scripts/relp_moe_p9_run.py addback. X8 Mixtral-8x22B chain running since 03:48Z (simple done: 10,752 subset rows, units 7-9 per pair; subset patches = Phase-7 single / whole-layer patches at Pearson 0.9999; early site carries 0.99 of F_A - F_B, singles sum to 0.14 of it, Shapley spreads it over L0E007 and the number-dependent second slot). Signed add-back for 8x22B in scripts/relp_moe_p10_methods_chain_m22signed.sh; deletion trigger = the final line written by scripts/relp_moe_p10_methods_chain_m22signed.sh (announced to the coordinator).
2026-11-24T04:09Z [relp-p10] Mixtral-8x22B deletion trigger changed: all of p10-methods / gran / mech / x1 must log 'DONE mixtral22 all' or 'NO mixtral22' (methods ETA ~06:30Z).
2026-11-24T04:12:08Z [p10-gran] X7a chain start (scripts/relp_moe_p10_nocf_chain.sh): unpaired RelP on SVA + held-out tests, six models
2026-11-24T04:12Z [p10-gran] Mixtral-8x22B handling, option (a): the nocf chain (scripts/relp_moe_p10_nocf_chain.sh) was stopped between jobs (its queued mixtral/within_rc test job continues on its own) and restarted with NOCF_MODELS='qwen3_4b mistral7b' (no 8x22B); the 8x22B cells run now as normal-priority jobs p10-gran-nocf-m22-* (scripts/relp_moe_p10_nocf_m22.sh: unpaired scores x 4 tasks + simple held-out tests, ~40 GPU-min). '[p10-gran] DONE mixtral22 all' will be logged by that script when it finishes; X9's 8x22B runs finished at 01:40Z.
2026-11-24T04:12:44Z [p10-mech] DONE X3b upcycling (CPU, scripts/relp_moe_p10_l0e002_upcycle.py): all 8 Mixtral layer-0 experts are Mistral-7B MLP0 copies neuron for neuron (best match = same index 0.997-0.999, mutual 0.993-0.997); E002 the least drifted (matched cosine 0.42 vs 0.26-0.39). E002's singular-plural write at the noun points like Mistral MLP0's (cosine 0.46-0.48; other experts' unweighted writes 0.17-0.33) and is 10x larger in norm (1.18-1.23 vs 0.12; relative to the residual 0.40 vs 0.35). results/relp_p10/l0e002/upcycle/
2026-11-24T04:17:05Z [p10-x1] DONE X1 olmoe/l_ioi
2026-11-24T04:17Z [relp-p10] lit-moe-spec done: docs/lit/moe_specialisation.md (~100 papers). Routing frequency does not predict causal importance (Engmann et al.); writing-against experts and a single layer-0 behaviour expert unreported; behaviours B1-B5 proposed for X7.
2026-11-24T04:18:16Z [p10-llama] FAIL X5 xcheck theirs relp_fixed simple eval (see logs/relp_p10_llama_xcheck_jobs.log)
2026-11-24T04:18:38Z [p10-llama] X5 xcheck: their eval.py cannot load their own train.pt under their locked torch 2.9.0 (torch.load default weights_only=True vs pickled SparseAct) -> scripts/relp_p10_llama_xcheck.py sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 for 'theirs' (env only). relp_fixed/simple eval failed once (rc=1, 27 s); it is re-run by a second pass of the chain.
2026-11-24T04:19:02Z [p10-llama] X5 xcheck fix: TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 in scripts/relp_p10_llama_xcheck.py 'theirs' (trusted local train.pt; their repo untouched; the Qwen3-4B cross-check never hit it because its driver reads plain tensors with weights_only=False and never calls their eval.py). Every later theirs-*-eval job of the running chain uses the fixed driver. Fix-up chain scripts/relp_p10_llama_xcheck_fixup.sh: re-runs relp_fixed/simple eval now, then a second (resumable) pass of the chain after the first exits; the first pass's final FAIL line is superseded by the second pass's DONE / FAIL line.
2026-11-24T04:22:42Z [p10-llamamoe] Stage 0 (no weights yet): small files of the 3 repos downloaded; code read: router softmax fp32 -> top-k -> renormalised -> bf16, expert output x (w x scale_factor 4.0), residual MLP (mlp_residual, 1792) unscaled and added after the routed sum, Llama-3 RoPE theta 5e5 no scaling (cos/sin cached on the CPU at __init__), eager attention / 1/sqrt(128), native transformers Mixtral would drop scale + residual -> confirmed. Engine moetrace/relp_moe_llamamoe.py (subclasses; residual MLP = always-routed engine expert n_routed with weight 1; routing multiplier = 4 x renormalised prob), adapter scripts/relp_p10_llamamoe_engine.py, reference env .venv-llamamoe (py3.12, torch 2.15.0+cu132, transformers 4.42.4) + scripts/relp_p10_llamamoe_hfref.py, tests tests/test_relp_moe_llamamoe.py (queued: p10-llamamoe-tests). Pins llamamoe2_top2 / llamamoe2_res / llama3_8b_instruct in data/relp_sva/models.lock.json (relp_moe_p9_lock.py); SVA manifests data/relp_sva/<key>_paper_v1 = Llama-3.1-8B's row for row (ids, targets, foils, masks; 300/40/40/40). API provenance: NousResearch/Meta-Llama-3-8B-Instruct@53346005 = meta-llama file for file (blob ids, shard LFS sha256). Step-4 candidates built (data/relp_p9/<key>_scan).
2026-11-24T04:23Z [p10-gran] A10 analysed (scripts/relp_moe_p10_nocf_a10.py -> results/tables/relp_moe_p10_nocf_a10.md; section results/sections/relp_moe_p10_gran.md 3): score_zero / score_mean = one paired list (zero / mean = ablation baseline); zero vs mean ablation keep K=20 EP Qwen3 -0.01 vs 0.27, OLMoE 0.04 vs 0.62. Unpaired RelP (X7a, OLMoE / Qwen3 / Mixtral done): Qwen3 top units = Su et al.'s super experts at position 0 (L1E068, L2E092, L3E082), OLMoE position-0 units; held-out rescue K=20 Qwen3 0.54 vs 0.78 paired, OLMoE 0.74 vs 0.89; Mixtral better at K=5 (0.85 vs 0.40, L0E002). Dense + 8x22B unpaired runs still queued; rerun the script when they land. X7b (B5 code vs prose, B2 German vs English, no counterfactuals) designed in the section, data data/relp_p10/nocf/, launcher scripts/relp_moe_p10_nocf_beh_launch.sh waits for the OLMoE smoke then runs scripts/relp_moe_p10_nocf_beh_chain.sh.
2026-11-24T04:24Z [relp-p10] p10-gran report: A8 / X9 done, A10 + unpaired RelP (Qwen3 top units = first-token super experts L1E068 / L2E092 / L3E082; held-out rescue 0.54 vs 0.78 paired). Paired B2 (language) / B3 (arithmetic) approved as part of X7 (tier 2, <= 4 GPU-h).
2026-11-24T04:29:01Z [p10-gran] X7c chain start (scripts/relp_moe_p10_nocf_pairs_chain.sh): paired B2 language / B3 arithmetic, scans now, step-4 runs after the X7b chain
2026-11-24T04:29Z [p10-gran] X7 part c (coordinator: paired B2 / B3) set up: scripts/relp_moe_p10_nocf_pairs.py (templates, build done on CPU: 203 language pairs (French vs German translation of an English noun, one-shot Spanish example) and 330 arithmetic pairs (second operand of a single-digit +/- with three shots) per model, all structurally valid), chain scripts/relp_moe_p10_nocf_pairs_chain.sh (scans now, step-4 runs after the X7b chain, est. 2.5-3 GPU-h), analysis scripts/relp_moe_p10_nocf_pairs_analyze.py. B1 left to p10-mech's X3b (results/relp_p10/l0e002/).
2026-11-24T04:31Z [relp-p10] Literature review synthesised: docs/relp_moe_literature_review.md (6 topic reviews in docs/lit/, 281 BibTeX entries merged into docs/lit/references.bib). lit-eval follow-ups sent: route-switch logging under mean ablation for 8x22B (p10-x1, before deletion), score G + Shi et al. tests + size axis (p10-metrics).
2026-11-24T04:32:43Z [p10-x1] keep_cf / remove_cf (twin sentence B as frozen reference) + routing diagnostics implemented (moetrace/relp_moe_p10_eval.py evaluate_cf / evaluate_diag, scripts/relp_moe_p10_x1_kcf.py for SVA, run3 addback --kcf for non-SVA); chain scripts/relp_moe_p10_x1_kcf_chain.sh launched detached (waits for tests, OLMoE smoke, then Mixtral-8x22B SVA first).
2026-11-24T04:33Z [p10-gran] Paused (tier-1 queue saturated; low-priority X7 jobs starved). Self-running chains: relp_moe_p10_nocf_m22.sh (normal priority, logs 'DONE mixtral22 all'), relp_moe_p10_nocf_chain.sh (dense unpaired), relp_moe_p10_nocf_beh_launch.sh -> beh_chain (X7b), relp_moe_p10_nocf_pairs_chain.sh (X7c: scans now, step-4 after X7b). Resume p10-gran on '[p10-gran] X7c chain done' or any '[p10-gran] FAIL' line to fill sections 3.3 / 4.2 / 4.4 of results/sections/relp_moe_p10_gran.md (re-run scripts/relp_moe_p10_nocf_{a10,beh_analyze,pairs_analyze}.py).
2026-11-24T04:38Z [p10-metrics] A3 follow-up on docs/lit/circuit_evaluation.md (CPU, SVA): vocabulary checked (H&N cross-section, Miller et al. Table 3 rows, Chen et al. Cor. 1, Li & Janson partial vs total ablation); rescue = disruption confirmed on the means (r >= 0.997) and explained (per row mean |diff| 0.03-0.12 with opposite signs by direction, cancelled by the balanced direction mix); review scores on log K 1-200: G (capped keep-remove area) Kendall W 0.41 (MoE 0.73), H 0.55 (0.80), CMD 0.86; G < 0 for every ranking in the Mixtral family; G/H undefined on K <= 20 in 15/36 Mixtral-8x22B ranking-task cells; Shi-style tests vs matched random sets (MoE): rescue 83-99 %, completeness 73-96 %, faithfulness 74-79 % (Qwen3/OLMoE), 26 % / 6 % (Mixtral 8x7B / 8x22B) of K <= 20 cells; size axis final = log K for scores, active-unit share for size claims. scripts/relp_moe_p10_metrics_scores.py; tables relp_moe_p10_combined_scores.md, relp_moe_p10_tests_random.md; section updated.
2026-11-24T04:41Z [relp-p10] p10-metrics follow-up done: scores G / H / CMD (Kendall W MoE 0.73 / 0.80 / 0.88), Shi et al. tests vs random (faithfulness beats random in 6 % of 8x22B cells at K <= 20), size axis log K primary + active-unit share. Proposed D3: three-area profile + H.
2026-11-24T04:45:57Z [p10-x1] KCF chain start (scripts/relp_moe_p10_x1_kcf_chain.sh): keep_cf (+ routing diagnostics) on SVA (7 models, Mixtral-8x22B first) and the 49 non-SVA X1 cells
2026-11-24T04:46:12Z [p10-x1] Mixtral-8x22B keep_cf + routing diagnostics (SVA 4 tasks) queued as ONE GPU job p10-x1-kcf-olmoe-mixtral22 (tests + OLMoE smoke first), ~70 GPU-min once it holds the lock; will log '[p10-x1] DONE mixtral22 all' or a NO line. The X1 keep / remove chain uses no Mixtral-8x22B.
2026-11-24T04:49:45Z [p10-x1] X1 chain (pid 3884581) paused with SIGSTOP after its current cell so that the Mixtral-8x22B group job gets the GPU lock first; resumed (SIGCONT) once that job starts.
2026-11-24T04:55:04Z [p10-mech] early-probe chain done (failures: 0)
2026-11-24T04:55:11Z [p10-mech] DONE mixtral22 all (early-layer write probe, job p10-mech-early-probe-mixtral22; no other p10-mech job or chain uses Mixtral-8x22B; scripts/relp_moe_p10_early_probe_chain.sh has finished its last model)
2026-11-24T04:55:44Z [p10-mech] early-layer write probe complete for mixtral / olmoe / qwen3 / mixtral22 (results/relp_p10/early/probe_*; recomposition = block output bitwise in every model)
2026-11-24T04:59:47Z [p10-mech] DONE X3b breadth (job p10-mech-l0e002-x3b, 140 s, outside our engines): 302 single-token nouns x 3 verb pairs in '<s> The {noun}', 300-302 competent; E002 is routed for both forms of EVERY competent noun; one expert (always E002) carries >= 90 % of the difference for 97.7 % of nouns (mean 0.98; whole layer 0.99); same / partly shared top-2 sets 66 % / 34 %, no difference between the classes (0.97 / 0.98).
2026-11-24T04:59:47Z [p10-mech] DONE X3b topk: layer-0 k = 1 / 2 / 3 / 4 (renormalised): E002 alone 0.98 / 0.96 / 0.87 / 0.70 of the difference, whole layer 0.97-0.98 at every k, model unchanged (D 8.15-8.27, accuracy 0.96-0.97); E002 stays the best expert.
2026-11-24T04:59:47Z [p10-mech] DONE X3b force: nouns forced onto expert e at layer 0 (logits of E002 and e exchanged, both sentences): model unaffected (accuracy 0.96-0.98); the forced expert's swap restores E1 0.88, E3 0.83, E4 0.75, E5 0.74, E7 0.62, E6 0.30, E0 0.16 (E002 0.96) - in the order of how close each expert still is to Mistral-7B MLP0; E002 is not uniquely capable, the router sends nouns to it.
2026-11-24T04:59:47Z [p10-mech] DONE X3b nobos: without <s> E002 still carries 0.86-0.98 (routed for both nouns in 100 %); no massive activation at the subject (max |coord| <= 15 after layers 0-3, with or without <s>) or at nounpp prepositions; without <s> 'The' at position 0 (832) and 'that' in rc / within_rc (5,170) carry massive activations. results/relp_p10/l0e002/x3b/, results/tables/relp_moe_p10_l0e002_x3b.md
2026-11-24T05:00Z [relp-p10] X3b verdict: Mixtral L0E002 effect holds for 302 nouns (97.7 % >= 90 % by one expert), survives k = 1-4 at layer 0 (0.98-0.70) and no BOS; other layer-0 experts carry it when nouns are forced onto them -> routing choice, not top-2 and not a unique expert.
2026-11-24T05:01:26Z [p10-mech] DONE A5 (scripts/relp_moe_p10_rules.py; results/tables/relp_moe_p10_rules.md): 7 models incl. Llama-3.1-8B; half rule on SiLU(g)*u helps the ranking in every model (top-20 MoE 0.91 vs 0.76 without, dense 0.91 vs 0.85) at the cost of a ~10 % underestimate of late writers (slope 1.11 vs 1.00); routing-weight product: frozen weights (LRP-all) = product rule = uniform split = soft top-k at one point (top-20 0.89-0.91); on the 8-step path the gradient through the weights helps only Qwen3 (K=20 0.96 vs 0.89). Step-4 tasks: plain gradient ranks better than RelP (0.79-0.89 vs 0.64-0.76).
2026-11-24T05:01:26Z [p10-mech] DONE A6 (scripts/relp_moe_p10_early.py + early probe; results/tables/relp_moe_p10_early.md): routing agreement and top-2 do not decide single-expert concentration (8x7B: E002 0.98 of the layer in same- and partly-shared pairs; 8x22B: best single a median 0.01-0.03 even with identical sets); what decides it is the share of the residual difference one expert writes (E002 0.53-0.66 vs <= 0.36 in 8x22B, embedding 0.50) together with the step-like decision. Dense layer-0 MLP site: Qwen3-4B 0.99, Llama-3.1-8B 0.92, Mistral-7B 0.33.
2026-11-24T05:01:26Z [p10-mech] DONE A9 (scripts/relp_moe_p10_routing.py; results/tables/relp_moe_p10_routing.md): routing frequency / weight screen but do not rank (top-20 overlap with exact 0.01-0.34 vs RelP 0.86-0.96; routing-only top-20 restores 0.02-0.36 held-out, additive estimate, in Qwen3 / 8x22B / OLMoE vs 0.59-1.12 for exact / RelP); Mixtral-8x7B exception via L0E002.
2026-11-24T05:01:26Z [p10-mech] DONE A7 (dossier in results/sections/relp_moe_p10_mech.md section 4: 17 evidence rows incl. X3 / X3b, super expert L1E3 at <s> with knockouts, p10-gran's unpaired super-expert ranking). Section results/sections/relp_moe_p10_mech.md written.
2026-11-24T05:02Z [relp-p10] p10-mech finished (X3, X3b, A5, A6, A7, A9, A11; ~10 GPU-min): A6 corrects Phase 9's 8x22B explanation (concentration set by the share of the residual A-B difference one expert writes, not by top-2 or the second slot); A5 half rule inside experts helps ranking; step-4 tasks: plain gradient ranks better than RelP.
2026-11-24T05:09:04Z [p10-methods] Status: X8 Mixtral-8x22B subsets done for simple / nounpp / rc (within_rc + IG over the activations at layers 0-2 queued; signed add-back running: simple done). Finding (3 tasks): the early site carries 0.97-0.99 of F_A - F_B, single patches sum to 0.07-0.19 of it; threshold game (sum of marginals 0.07-0.19 at the empty coalition, 1.7-1.8 at half, 0.36-0.60 at the full set); EAP-IG tracks the Shapley values (pair r 0.93, top-1 0.93), single patches do not (0.39-0.41, 0.48-0.52), RelP 0.13-0.31. Main chain (X8 rest -> X2 -> X6) and repair chain (X10 + counterfactual product rules, after main) launched detached, waiting. Section draft results/sections/relp_moe_p10_methods.md.
2026-11-24T05:09Z [relp-p10] X8 on Mixtral-8x22B: EAP-IG matches the Shapley value of the early-site units (per-pair Pearson 0.93; single patches 0.39-0.41, RelP 0.13-0.31); threshold game explained by Owen's multilinear extension. X10 judged on held-out curves; Qwen3 exact interactions added (low priority).
2026-11-24T05:16:41Z [p10-llamamoe] Engine tests: tests/test_relp_moe_llamamoe.py 41 tests, all pass (first run 36/41: the 4.42 reference needed a flash_attn import stub and eager set on the config object - the repo's MixtralConfig defaults to flash_attention_2 and drops attn_implementation=; one finite-difference check needed eps 0.005). Engine = the repo's own classes in-process AND the full model under transformers 4.42.4 (trust_remote_code, .venv-llamamoe) bit for bit, bf16 and fp32, both variants (MoE outputs per layer, routing sets + multipliers, dense q, final residual, metric). Chains launched detached: scripts/relp_p10_llamamoe_chain.sh (waits for '[relp-p10] NVMe freed', then download -> engine check on the real checkpoints -> competence (+ Llama-3.1-8B, Llama-3-8B-Instruct) -> gate -> SVA pipeline for top-2, top-1+residual, dense parent) and scripts/relp_p10_llamamoe_chain4.sh (six step-4 tasks, p10lo-, after each model's gate).
2026-11-24T05:20:55Z [p10-x1] DONE X1 olmoe/l_bind
2026-11-24T05:20:55Z [p10-x1] X1 chain resumed (SIGCONT).
2026-11-24T05:21:10Z [p10-x1] KCF chain stopped: tests or OLMoE smoke failed (rc=2; logs/relp_moe_p10_x1_test.out, logs/relp_moe_p10_x1_kcf_jobs.log)
2026-11-24T05:21:27Z [p10-x1] KCF chain start (scripts/relp_moe_p10_x1_kcf_chain.sh): keep_cf (+ routing diagnostics) on SVA (7 models, Mixtral-8x22B first) and the 49 non-SVA X1 cells
2026-11-24T05:21:38Z [p10-x1] Mixtral-8x22B keep_cf group job: first attempt stopped at its own test step (a test-only edge case for dense E = 1, fixed; module unchanged); re-queued 05:21Z as p10-x1-kcf-olmoe-mixtral22. Expected ~70 GPU-min after it gets the lock; X1 chain paused again until then.
2026-11-24T05:28:16Z [p10-methods] X8 Mixtral-8x22B subset patches DONE for all 4 SVA tasks (within_rc: singles 0.02 of v(N), marginals rise to 0.95 at the full set); table results/tables/relp_moe_p10_shapley.md (8x22B only until the main chain re-runs it). Added x8sub (exact Qwen3 sub-games: top 8 units by sampled Shapley value, 2^8 subsets, 40 pairs, simple + nounpp; smoke OK) as the first low-priority stage of scripts/relp_moe_p10_methods_chain_repair.sh (relaunched, waits for the main chain). X10 single-pass rules to be judged on held-out curves and rank agreement; layer-0 sums are a calibration diagnostic only.
2026-11-24T05:28:23Z [p10-llama] X5 xcheck: stopped my own per-stage chain (relp_p10_llama_xcheck_chain.sh + fixup) between jobs: the GPU queue is contended (flock lottery among ~10 high-priority waiters; my last jobs waited 1,000-1,800 s each for 30-100 s of work; 52 jobs left ~ a day, and the queue's 4 h wait timeout would fail stages). Replaced by scripts/relp_p10_llama_xcheck_chain2.sh: the same stages in 6 queue jobs (bundles of <= ~30 min, scripts/relp_p10_llama_xcheck_steps.sh), done = output files. Done so far: theirs relp_fixed + relp_released simple (train + eval).
2026-11-24T05:29:18Z [p10-llama] X5 handback to coordinator: part 1 DONE; part 2 running in scripts/relp_p10_llama_xcheck_chain2.sh (ends with DONE / FAIL X5 xcheck); section results/sections/relp_moe_p10_llama.md drafted (part 1 + paper's statements), its section 4 to be filled from results/tables/relp_moe_p10_llama_xcheck.md.
2026-11-24T05:29Z [relp-p10] p10-llama part 1 recorded (Llama-3.1-8B behaves like the other dense models; RelP misses the layer-0 MLP site, rank 11.5; '~200 neurons' supported). Part 2 chain2 running (ETA 3-6 h), then section 4 (paper vs released vs fixed). Llama classes stay in their own module.
2026-11-24T05:45:05Z [p10-llamamoe] COMPETENCE llama31_8b simple pass=420/420 (manifest rows; source pool: 6/6 -> ~131 usable of 131 eligible)
2026-11-24T05:45:05Z [p10-llamamoe] COMPETENCE llama31_8b nounpp pass=365/420 (manifest rows; source pool: 1208/1379 -> ~1569 usable of 1791 eligible)
2026-11-24T05:45:05Z [p10-llamamoe] COMPETENCE llama31_8b rc pass=393/420 (manifest rows; source pool: 1866/2000 -> ~23674 usable of 25374 eligible)
2026-11-24T05:45:05Z [p10-llamamoe] COMPETENCE llama31_8b within_rc pass=393/420 (manifest rows; source pool: 1901/2000 -> ~2435 usable of 2562 eligible)
2026-11-24T05:57:26Z [p10-x1] KCF chain stopped: tests or OLMoE smoke failed (rc=2; logs/relp_moe_p10_x1_test.out, logs/relp_moe_p10_x1_kcf_jobs.log)
2026-11-24T06:58:19Z [p10-llama] X5 xcheck: RelP stages done (theirs fixed / released, ours fixed / released)
2026-11-24T07:39:54Z [p10-methods] DONE X8 mixtral22
2026-11-24T07:40:45Z [p10-methods] DONE mixtral22 all (X8 subsets + IG over the activations at layers 0-2 + signed add-back; the 8x22B weights are no longer needed by p10-methods)
2026-11-24T08:18:55Z [p10-gran] DONE mixtral22 all (nocf mixtral22: unpaired scores x 4 tasks + simple held-out tests complete; no 8x22B work of p10-gran remains)
2026-11-24T09:01:17Z [p10-llama] DONE X5 xcheck (authors' code on Llama-3.1-8B: their pairs + ours, released + fixed; 0 failures; tables results/tables/relp_moe_p10_llama_{ours,xcheck}.md)
2026-11-24T09:18:45Z [p10-methods] DONE X8 mixtral
2026-11-24T09:22:11Z [p10-gran] X7c scans + manifests done (data/relp_p10/nocf/paired/<model>_<task>_v1); waiting for the X7b chain
2026-11-24T09:25:33Z [p10-gran] FAIL X7b smoke check (logs/relp_moe_p10_nocf_beh_smoke.log); full chain not started
2026-11-24T09:27:02Z [p10-gran] X7a cell done: qwen3_4b/simple
2026-11-24T09:27:32Z [p10-methods] DONE X8 qwen3_4b
2026-11-24T09:31:37Z [p10-gran] X7a cell done: qwen3_4b/nounpp
2026-11-24T09:34:24Z [p10-methods] DONE X8 mistral7b
2026-11-24T09:37:09Z [p10-gran] X7a cell done: qwen3_4b/rc
2026-11-24T09:41:50Z [p10-gran] X7c cell done: olmoe/b3_arith
2026-11-24T09:45:45Z [p10-methods] DONE X8 llama31_8b
2026-11-24T09:57:49Z [p10-gran] X7a cell done: qwen3_4b/within_rc
2026-11-24T10:04:13Z [p10-gran] X7c cell done: olmoe/b2_lang
2026-11-24T10:26:25Z [p10-gran] X7a cell done: mistral7b/simple
2026-11-24T10:37:24Z [p10-methods] DONE X8 qwen3
2026-11-24T10:48:21Z [p10-gran] X7a cell done: mistral7b/nounpp
2026-11-24T10:53:48Z [p10-gran] X7a cell done: mistral7b/rc
2026-11-24T11:16:55Z [p10-gran] X7c cell done: qwen3/b3_arith
2026-11-24T11:19:25Z [p10-methods] DONE X8 olmoe
2026-11-24T12:23:28Z [p10-gran] X7c cell done: qwen3/b2_lang
2026-11-24T12:38:08Z [p10-methods] DONE X2 igact qwen3_4b
2026-11-24T13:06:38Z [p10-gran] X7a cell done: mistral7b/within_rc
2026-11-24T13:06:38Z [p10-gran] X7a chain done (failures: 0)
2026-11-24T13:46:30Z [p10-gran] X7c cell done: mixtral/b3_arith
2026-11-24T13:50:14Z [p10-methods] DONE X2 igact mistral7b
2026-11-24T14:27:12Z [p10-methods] DONE X2 igact llama31_8b
2026-11-24T15:00:36Z [p10-gran] X7c cell done: mixtral/b2_lang
2026-11-24T15:00:38Z [p10-gran] X7c chain done (failures: 0); tables results/tables/relp_moe_p10_nocf_pairs.md
2026-11-24T15:05:03Z [p10-methods] DONE X2 igact olmoe
2026-11-24T15:27:30Z [p10-methods] DONE X2 igact qwen3
2026-11-24T16:19:23Z [p10-methods] DONE X2 igact mixtral
2026-11-24T16:38:39Z [p10-methods] DONE X2 addback qwen3
2026-11-24T17:09:00Z [p10-methods] DONE X2 addback mixtral
2026-11-24T17:14:41Z [p10-methods] DONE X2 addback olmoe
2026-11-24T17:18:58Z [p10-methods] DONE X2 addback qwen3_4b
2026-11-24T17:25:18Z [p10-methods] DONE X2 addback mistral7b
2026-11-24T17:31:38Z [p10-methods] DONE X2 addback llama31_8b
2026-11-24T18:14:11Z [p10-methods] DONE X6 sva qwen3
2026-11-24T20:12Z [relp-p10] Second usage limit (~05:30Z-08:40Z) and no coordinator session until 20:10Z. Chains kept running (X8 all models, X2 igact + addback, X6 SVA started; X7a / X7c done; Llama xcheck done 09:01Z). Found: p10-x1 main chain hung since 05:57Z (defunct child; stdout pipe to the dead agent's shell), kcf chain stopped on a failing test -> Mixtral-8x22B not released -> LLaMA-MoE v2 blocked (chain waiting for 52 GB). Resumed p10-x1 (fix + 8x22B first), p10-llama (section 4), p10-gran (X7b smoke failure); monitor and deletion watcher re-armed.
2026-11-24T20:12:50Z [p10-x1] DONE X1 olmoe/l_ant (cell finished 2026-11-24T05:57:13Z, rc 0; logged late: the X1 chain had been paused with SIGSTOP by p10-x1 at 05:21Z to give the 8x22B job the lock and was never resumed before the usage limit; that chain was killed at 20:13Z and is relaunched)
2026-11-24T20:12:57Z [p10-x1] KCF chain start (scripts/relp_moe_p10_x1_kcf_chain.sh): keep_cf (+ routing diagnostics) on SVA (7 models, Mixtral-8x22B first) and the 49 non-SVA X1 cells
2026-11-24T20:13:01Z [p10-x1] test fix (the last assertion of test_routing_diagnostics assumed route switches, impossible in a dense model with one always-routed MLP; all brute-force checks had passed); KCF chain relaunched detached, its first GPU job = tests + OLMoE smoke + Mixtral-8x22B keep_cf / routing diagnostics (p10-x1-kcf-olmoe-mixtral22).
2026-11-24T20:13:06Z [p10-gran] X7b chain start (scripts/relp_moe_p10_nocf_beh_chain.sh): behaviours code / English / German without counterfactuals, olmoe qwen3 mixtral
2026-11-24T20:13Z [p10-gran] X7b smoke diagnosis: every stage of the OLMoE smoke ran (scan / calib / attr / eval rc 0; scores finite, F = 0 exactly at the all-zero input, 120 labels evaluated); the check failed only because the 60-candidate smoke left 0 competent English windows for the test split (15 top-1 of 60, all used by discovery / calibration). Not a code bug: the full run has 1,000 candidates per corpus. Full X7b chain launched detached (scripts/relp_moe_p10_nocf_beh_chain.sh, low priority, OLMoE / Qwen3 / Mixtral, est. ~2 GPU-h).
2026-11-24T20:13:31Z [p10-llama] X5 COMPLETE: results/sections/relp_moe_p10_llama.md section 4 filled (paper vs released vs fixed). Their RelP reproduces the paper on Llama-3.1-8B (F 1.01-1.32 / C <= 0.07 at 200 neurons; F >= 0.8 from 120-183) as released and fixed; missing causal mask moves F <= 0.1; corrected IG over the activations trails RelP slightly at K = 50-200 (mean F 0.17/0.67/1.11 vs 0.25/0.76/1.17), ties from 500 (Qwen3-4B: corrected IG won); released IG (= plain gradient) loses clearly. Part 2: 1.71 GPU-h, 0 failures after the weights_only fix.
2026-11-24T20:14Z [relp-p10] p10-llama final: Arora et al.'s SVA result reproduces on Llama-3.1-8B with their code (released and fixed); corrected IG over the activations trails RelP narrowly on Llama (wins on Qwen3-4B) -> 'RelP > IG' is model-dependent; missing causal mask barely changes their curves.
2026-11-24T20:14Z [relp-p10] CORRECTION to my 20:1xZ entry: the p10-x1 X1 chain was not blocked by a full stdout pipe; p10-x1 had paused it with SIGSTOP at 05:21Z (to give the 8x22B kcf job the lock) and the usage limit hit before it was resumed. Lesson: never SIGSTOP a chain as a scheduling tool; use queue priorities or a wait condition inside the chain.
2026-11-24T20:15Z [p10-gran] DONE X7 part a (unpaired RelP on SVA, six models, 2.6 GPU-h): first-token units top the unpaired lists in 4 of 6 models (Qwen3 = Su et al.'s super experts L1E068 / L2E092 / L3E082 at position 0; OLMoE L2E030; Qwen3-4B layer-6 MLP; Mixtral-8x22B L1E007); completeness worse in 6 / 6 (remove K=20 0.16-0.47 vs 0.06-0.34); rescue at K=5 worse where sinks are scored (Qwen3 0.15 vs 0.45, OLMoE 0.09 vs 0.60), better where one early unit carries the swap (Mixtral 0.86 vs 0.40, Qwen3-4B 0.99 vs 0.55). Section results/sections/relp_moe_p10_gran.md 3.3.
2026-11-24T20:15Z [p10-gran] DONE X7 part c (paired B2 language / B3 arithmetic, Qwen3 / Mixtral / OLMoE, 3.4 GPU-h, 0 failures): late final-token experts write both decisions (final token, last third of layers 0.60-0.94 of the positive single-expert effect; layers 0-2 <= 0.03); Qwen3 L43E066 alone 0.51 of the arithmetic difference; SAE-labelled Qwen3 L30E076 no effect; IG over the inputs best or tied at K=5 in 5 / 6 cells. Table results/tables/relp_moe_p10_nocf_pairs.md, section 4.4.
2026-11-24T20:23:40Z [p10-x1] X1 chain relaunched detached (complete cells are skipped)
2026-11-24T20:23:40Z [p10-x1] X1 chain start (scripts/relp_moe_p10_x1_chain.sh): keep / remove on the non-SVA tasks, models [olmoe qwen3_4b mistral7b qwen3 mixtral]
2026-11-24T20:30Z [p10-metrics] Loaders made robust (MergedCell per cell: Phase-9 + p10 add-backs on the same rows, clashing names suffixed @source; neuron-level runs (p10_naddback, unit=neuron) kept as neuron curves; twin-reference keep_cf / remove_cf (p10_kcf) normalised by the all-twin state); full re-run OK (logs/relp_moe_p10_metrics_all_rerun3.log). Section updated to signed rankings: dense faithfulness bias gone (signed - |value| +0.04..+0.10 at K = 20-50 dense, <= 0.02 MoE); W (log K, 7 signed, 7 models) H 0.67 (MoE 0.82), G 0.53, faithfulness 0.85, completeness 0.15; IG over the activations (10 steps, 6 models) ties the input path (H 0.55 vs 0.55-0.58 MoE, 0.66 vs 0.66-0.68 dense) at 10-27x the cost; neuron-level X6 (Qwen3, Mixtral) repeats the expert-level order; p10 re-runs replicate Phase 9 (Pearson 1.000, max 0.036); first keep_cf cell (OLMoE simple): twin-reference faithfulness lower than mean (K = 20 0.03 vs 0.60). Pending: X1 (3/49), X6 other models, keep_cf other cells.
2026-11-24T20:31Z [relp-p10] p10-metrics rerun done: signed rankings remove the dense faithfulness bias; IG over the activations not worth its cost (same H at ~10-25x the passes); first keep_cf data: freezing the rest, not the mean reference, causes low small-K faithfulness.
2026-11-24T21:18:53Z [p10-x1] DONE KCF olmoe/simple
2026-11-24T21:18:53Z [p10-x1] DONE KCF mixtral22/simple
2026-11-24T21:18:53Z [p10-x1] DONE KCF mixtral22/nounpp
2026-11-24T21:18:53Z [p10-x1] DONE KCF mixtral22/rc
2026-11-24T21:18:53Z [p10-x1] DONE KCF mixtral22/within_rc
2026-11-24T21:18:53Z [p10-x1] DONE mixtral22 all (keep_cf + routing diagnostics on the 4 SVA tasks, results/relp_sva_moe/mixtral22/paper/*/p10_kcf); the X1 keep / remove chain uses no Mixtral-8x22B (no step-4 / CounterFact / two-hop cells for it); nothing else of p10-x1 needs the 8x22B checkpoint
2026-11-24T21:20Z [relp-p10] NVMe freed: Mixtral-8x22B-v0.1 (revision e1cd34ff) deleted (user-approved 2026-11-23) after all four agents released it (mech 04:55Z, methods 07:40Z, gran 08:18Z, x1 21:18Z) and no process, open file, queued job or live chain used it. Removed its 59 exclusive blobs in the shared store (281.2 GB) and its model dir; 1 blob shared with another model kept. Re-download: pinned revision in data/relp_sva/models.lock.json (mixtral22).
2026-11-24T21:21:28Z [p10-x1] KCF chain start (scripts/relp_moe_p10_x1_kcf_chain.sh): keep_cf (+ routing diagnostics) on SVA (7 models, Mixtral-8x22B first) and the 49 non-SVA X1 cells
2026-11-24T21:21:28Z [p10-x1] X1 chain start (scripts/relp_moe_p10_x1_chain.sh): keep / remove on the non-SVA tasks, models [olmoe qwen3_4b mistral7b qwen3 mixtral]
2026-11-24T21:21:32Z [p10-x1] both chains (X1 keep / remove, keep_cf) relaunched detached with a one-retry-at-half-memory guard per cell (they were only waiting for the lock; no GPU work lost).
2026-11-24T21:26:24Z [p10-methods] DONE X6 sva mixtral
2026-11-24T21:29:19Z [p10-llamamoe] DONE download (LLaMA-MoE-v2 top-2 @4f1c13a2, residual @a7c9b55c, Llama-3-8B-Instruct @53346005 = meta-llama file for file; shard sha256 = LFS sha256; results/relp_sva_moe/<key>/provenance/)
2026-11-24T21:30:03Z [p10-x1] DONE X1 olmoe/l_prop
2026-11-24T21:30:39Z [p10-x1] DONE KCF olmoe/nounpp
2026-11-24T21:31Z [relp-p10] p10-x1 report: 8x22B keep collapse is caused by freezing the rest of the model, not by routing switches or the mean reference (keep_cf collapses too: 0.003 at K = 20). X1 / keep_cf chains detached, end ~2026-11-25 afternoon.
2026-11-24T21:32:39Z [p10-llamamoe] DONE hfcheck llamamoe2_top2 ("all_bit_identical": true)
2026-11-24T21:33:58Z [p10-x1] DONE X1 olmoe/l_ind
2026-11-24T21:34:25Z [p10-x1] DONE KCF olmoe/rc
2026-11-24T21:35:49Z [p10-llamamoe] DONE hfcheck llamamoe2_res ("all_bit_identical": true)
2026-11-24T21:41:46Z [p10-x1] DONE X1 olmoe/e3_e2a
2026-11-24T21:42:09Z [p10-x1] DONE KCF olmoe/within_rc
2026-11-24T21:43:47Z [p10-llamamoe] COMPETENCE llamamoe2_top2 simple pass=420/420 (manifest rows; source pool: 6/6 -> ~131 usable of 131 eligible)
2026-11-24T21:43:47Z [p10-llamamoe] COMPETENCE llamamoe2_top2 nounpp pass=346/420 (manifest rows; source pool: 1127/1379 -> ~1464 usable of 1791 eligible)
2026-11-24T21:43:47Z [p10-llamamoe] COMPETENCE llamamoe2_top2 rc pass=236/420 (manifest rows; source pool: 1100/2000 -> ~13956 usable of 25374 eligible)
2026-11-24T21:43:47Z [p10-llamamoe] COMPETENCE llamamoe2_top2 within_rc pass=351/420 (manifest rows; source pool: 1682/2000 -> ~2155 usable of 2562 eligible)
2026-11-24T21:43:49Z [p10-llamamoe] DONE competence llamamoe2_top2
2026-11-24T21:46:39Z [p10-x1] DONE X1 olmoe/e1_e2a
2026-11-24T21:46:55Z [p10-x1] DONE KCF qwen3_4b/simple
2026-11-24T21:48:50Z [p10-llamamoe] COMPETENCE llamamoe2_res simple pass=420/420 (manifest rows; source pool: 6/6 -> ~131 usable of 131 eligible)
2026-11-24T21:48:50Z [p10-llamamoe] COMPETENCE llamamoe2_res nounpp pass=278/420 (manifest rows; source pool: 816/1379 -> ~1060 usable of 1791 eligible)
2026-11-24T21:48:50Z [p10-llamamoe] COMPETENCE llamamoe2_res rc pass=262/420 (manifest rows; source pool: 1285/2000 -> ~16303 usable of 25374 eligible)
2026-11-24T21:48:50Z [p10-llamamoe] COMPETENCE llamamoe2_res within_rc pass=375/420 (manifest rows; source pool: 1794/2000 -> ~2298 usable of 2562 eligible)
2026-11-24T21:48:53Z [p10-llamamoe] DONE competence llamamoe2_res
2026-11-24T21:52:37Z [p10-x1] DONE X1 qwen3_4b/l_ioi
2026-11-24T21:52:54Z [p10-x1] DONE KCF qwen3_4b/nounpp
2026-11-24T21:54:49Z [p10-llamamoe] COMPETENCE llama3_8b_instruct simple pass=410/420 (manifest rows; source pool: 6/6 -> ~131 usable of 131 eligible)
2026-11-24T21:54:49Z [p10-llamamoe] COMPETENCE llama3_8b_instruct nounpp pass=373/420 (manifest rows; source pool: 1198/1379 -> ~1556 usable of 1791 eligible)
2026-11-24T21:54:49Z [p10-llamamoe] COMPETENCE llama3_8b_instruct rc pass=391/420 (manifest rows; source pool: 1870/2000 -> ~23725 usable of 25374 eligible)
2026-11-24T21:54:49Z [p10-llamamoe] COMPETENCE llama3_8b_instruct within_rc pass=404/420 (manifest rows; source pool: 1945/2000 -> ~2492 usable of 2562 eligible)
2026-11-24T21:54:51Z [p10-llamamoe] DONE competence llama3_8b_instruct
2026-11-24T21:54:51Z [p10-llamamoe] DONE competence llama31_8b
2026-11-24T21:54:51Z [p10-llamamoe] GATE llamamoe2_top2 go (passed)
2026-11-24T21:54:51Z [p10-llamamoe] GATE llamamoe2_res go (passed)
2026-11-24T21:54:51Z [p10-llamamoe] GATE llama3_8b_instruct go (passed)
2026-11-24T21:58:57Z [p10-x1] DONE X1 qwen3_4b/l_bind
2026-11-24T21:59:17Z [p10-x1] DONE KCF qwen3_4b/rc
2026-11-24T22:02:50Z [p10-x1] DONE X1 qwen3_4b/l_ant
2026-11-24T22:03:05Z [p10-x1] DONE KCF qwen3_4b/within_rc
2026-11-24T22:06:34Z [p10-x1] DONE X1 qwen3_4b/l_prop
2026-11-24T22:06:59Z [p10-x1] DONE KCF mistral7b/simple
2026-11-24T22:08:18Z [p10-methods] DONE X6 sva olmoe
2026-11-24T22:12:14Z [p10-x1] DONE X1 qwen3_4b/l_ind
2026-11-24T22:12:35Z [p10-x1] DONE KCF mistral7b/nounpp
2026-11-24T22:17:52Z [p10-x1] DONE X1 qwen3_4b/e3_e2a
2026-11-24T22:18:17Z [p10-x1] DONE KCF mistral7b/rc
2026-11-24T22:24:20Z [p10-x1] DONE X1 qwen3_4b/e3_a2e
2026-11-24T22:24:38Z [p10-x1] DONE KCF mistral7b/within_rc
2026-11-24T22:28:53Z [p10-x1] DONE X1 qwen3_4b/e1_e2a
2026-11-24T22:29:18Z [p10-x1] DONE KCF llama31_8b/simple
2026-11-24T22:36:10Z [p10-x1] DONE X1 qwen3_4b/e1_a2e
2026-11-24T22:36:32Z [p10-x1] DONE KCF llama31_8b/nounpp
2026-11-24T22:41:36Z [p10-x1] DONE X1 qwen3_4b/e3p3_a2e
2026-11-24T22:42:00Z [p10-x1] DONE KCF llama31_8b/rc
2026-11-24T22:49:32Z [p10-x1] DONE X1 mistral7b/l_ioi
2026-11-24T22:49:52Z [p10-x1] DONE KCF llama31_8b/within_rc
2026-11-24T22:57:50Z [p10-x1] DONE X1 mistral7b/l_bind
2026-11-24T22:59:41Z [p10-x1] DONE KCF qwen3/simple
2026-11-24T23:01:10Z [p10-methods] DONE X6 sva qwen3_4b
2026-11-24T23:05:27Z [p10-x1] DONE X1 mistral7b/l_ant
2026-11-24T23:07:29Z [p10-x1] DONE KCF qwen3/nounpp
2026-11-24T23:12:16Z [p10-x1] DONE X1 mistral7b/l_prop
2026-11-24T23:14:21Z [p10-x1] DONE KCF qwen3/rc
2026-11-24T23:17:20Z [p10-llamamoe] SVA pipeline done: llamamoe2_top2/simple
2026-11-24T23:23:40Z [p10-x1] DONE X1 mistral7b/l_ind
2026-11-24T23:25:38Z [p10-x1] DONE KCF qwen3/within_rc
2026-11-24T23:31:37Z [p10-x1] DONE KCF mixtral/simple
2026-11-24T23:40:36Z [p10-x1] DONE X1 mistral7b/e3_e2a
2026-11-24T23:43:32Z [p10-x1] DONE KCF mixtral/nounpp
2026-11-24T23:48:59Z [p10-x1] DONE KCF mixtral/rc
2026-11-24T23:56:35Z [p10-x1] DONE X1 mistral7b/e3_a2e
2026-11-24T23:59:22Z [p10-x1] DONE KCF mixtral/within_rc
2026-11-25T00:04:15Z [p10-x1] DONE KCF olmoe/l_ioi
2026-11-25T00:06:23Z [p10-methods] DONE X6 sva mistral7b
2026-11-25T00:11:44Z [p10-x1] DONE X1 mistral7b/e3p3_a2e
2026-11-25T00:13:02Z [p10-x1] DONE KCF olmoe/l_bind
2026-11-25T00:27:09Z [p10-x1] DONE X1 qwen3/counterfact
2026-11-25T00:28:09Z [p10-x1] DONE KCF olmoe/l_ant
2026-11-25T00:35:22Z [p10-x1] DONE X1 qwen3/twohop
2026-11-25T00:36:27Z [p10-x1] DONE KCF olmoe/l_prop
2026-11-25T00:56:13Z [p10-x1] DONE X1 qwen3/l_ioi
2026-11-25T00:57:05Z [p10-x1] DONE KCF olmoe/l_ind
2026-11-25T01:17:55Z [p10-x1] DONE X1 qwen3/l_bind
2026-11-25T01:19:57Z [p10-x1] DONE KCF olmoe/e3_e2a
2026-11-25T01:31:29Z [p10-x1] DONE X1 qwen3/l_ant
2026-11-25T01:32:29Z [p10-x1] DONE KCF olmoe/e1_e2a
2026-11-25T01:46:51Z [p10-x1] DONE X1 qwen3/l_prop
2026-11-25T01:47:53Z [p10-x1] DONE KCF qwen3_4b/l_ioi
2026-11-25T01:51:56Z [p10-llamamoe] SVA pipeline done: llamamoe2_top2/nounpp
2026-11-25T01:56:33Z [p10-x1] DONE X1 qwen3/l_ind
2026-11-25T01:57:37Z [p10-x1] DONE KCF qwen3_4b/l_bind
2026-11-25T01:59:47Z [p10-methods] DONE X6 sva llama31_8b
2026-11-25T02:23:27Z [p10-x1] DONE X1 qwen3/e3_e2a
2026-11-25T02:24:06Z [p10-x1] DONE KCF qwen3_4b/l_ant
2026-11-25T03:15:19Z [p10-x1] DONE X1 qwen3/e3_a2e
2026-11-25T03:16:07Z [p10-x1] DONE KCF qwen3_4b/l_prop
2026-11-25T03:23:00Z [p10-methods] DONE X6 qwen3/counterfact
2026-11-25T03:39:20Z [p10-x1] DONE X1 qwen3/e1_e2a
2026-11-25T03:40:18Z [p10-x1] DONE KCF qwen3_4b/l_ind
2026-11-25T05:09:44Z [p10-x1] DONE X1 qwen3/e1_a2e
2026-11-25T05:11:01Z [p10-x1] DONE KCF qwen3_4b/e3_e2a
2026-11-25T05:18Z [relp-p10] Status after session restart: X1 36/49 cells, KCF 41/77, X6 SVA done on 6 models + CounterFact qwen3 (mixtral running), LLaMA-MoE v2 competence passed (top2 / res / Llama-3-8B-Instruct; GATE go) and its SVA pipeline 2/12 tasks, X7b and X10 (low priority) not yet started (starved by tier-1 jobs). No sub-agent alive in this session; chains run on their own; monitor re-armed.
2026-11-25T05:23:06Z [p10-methods] DONE X6 mixtral/counterfact
2026-11-25T05:43:32Z [p10-x1] DONE X1 qwen3/e3p3_a2e
2026-11-25T05:44:49Z [p10-x1] DONE KCF qwen3_4b/e3_a2e
2026-11-25T06:11:30Z [p10-x1] DONE X1 mixtral/counterfact
2026-11-25T06:12:28Z [p10-x1] DONE KCF qwen3_4b/e1_e2a
2026-11-25T07:05:44Z [p10-x1] DONE X1 mixtral/twohop
2026-11-25T07:07:03Z [p10-x1] DONE KCF qwen3_4b/e1_a2e
2026-11-25T07:41:10Z [p10-x1] DONE X1 mixtral/l_ioi
2026-11-25T07:42:19Z [p10-x1] DONE KCF qwen3_4b/e3p3_a2e
2026-11-25T07:44:17Z [p10-methods] FAIL X6 qwen3/l_bind naddback
2026-11-25T07:44:17Z [p10-methods] DONE X6 qwen3/l_bind
2026-11-25T07:45Z [relp-p10] X6 qwen3/l_bind neuron add-back failed twice with CUDA OOM (both --bucket-batch 4 and 1): 6 rankings x 90 labels x 1,747,157 eligible neurons in one bucket; OOM when streaming the next layer's weights. Needs label chunking inside scripts/relp_moe_p10_methods_run3.py naddback (p10-methods' file). Plan: after the methods main chain ends, a fix-up agent adds label chunking, re-runs every failed X6 cell, and writes the methods section (X2 / X6 / X8 / X10).
2026-11-25T08:23:14Z [p10-x1] DONE X1 mixtral/l_bind
2026-11-25T08:24:42Z [p10-x1] DONE KCF mistral7b/l_ioi
2026-11-25T09:15:54Z [p10-x1] DONE X1 mixtral/l_ant
2026-11-25T09:17:26Z [p10-x1] DONE KCF mistral7b/l_bind
2026-11-25T09:39:03Z [p10-x1] DONE X1 mixtral/l_prop
2026-11-25T09:39:53Z [p10-x1] DONE KCF mistral7b/l_ant
2026-11-25T09:41:55Z [p10-methods] FAIL X6 mixtral/l_bind naddback
2026-11-25T09:41:55Z [p10-methods] DONE X6 mixtral/l_bind
2026-11-25T10:21:33Z [p10-x1] DONE X1 mixtral/l_ind
2026-11-25T10:22:33Z [p10-x1] DONE KCF mistral7b/l_prop
2026-11-25T10:28:09Z [p10-llamamoe] SVA pipeline done: llamamoe2_top2/rc
2026-11-25T11:04:08Z [p10-x1] DONE X1 mixtral/e3_e2a
2026-11-25T11:05:36Z [p10-x1] DONE KCF mistral7b/l_ind
2026-11-25T11:15:55Z [p10-methods] p10-methods2 took over from p10-methods. X6 naddback OOM fix: new runner scripts/relp_moe_p10_methods_run3b.py (memory-bounded naddback; forms run3's evaluation groups exactly and splits them over lockstep clients under --pass-gb; same output format). Fix chain scripts/relp_moe_p10_methods_chain_fix.sh launched detached: check on qwen3/counterfact vs run3 (scripts/relp_moe_p10_methods_run3b_check.py), then each l_bind cell once the main chain has passed it, then analyze.py all after the main chain ends; GPU jobs p10-methods-fix-*.
2026-11-25T11:27:55Z [p10-x1] DONE X1 mixtral/e3_a2e
2026-11-25T11:29:34Z [p10-x1] DONE KCF mistral7b/e3_e2a
2026-11-25T11:30:12Z [p10-methods] FAIL X6 olmoe/l_bind naddback
2026-11-25T11:30:12Z [p10-methods] DONE X6 olmoe/l_bind
2026-11-25T11:31:58Z [p10-methods] X6 run3b smoke: OLMoE l_bind, first 12 validation + 12 test rows, run3 naddback (unbounded) vs run3b (--pass-gb 0.15 -> 5 passes): 4,320 records, keys in the same order, margins bit-identical (max |diff| 0).
2026-11-25T11:43:35Z [p10-methods] X6 run3b check on qwen3/counterfact: rc=0 (0 = identical, 2 = keys identical, margins differ; logs/relp_moe_p10_methods_run3b_check.json)
2026-11-25T11:54:00Z [p10-x1] DONE X1 mixtral/e1_e2a
2026-11-25T11:55:05Z [p10-x1] DONE KCF mistral7b/e3_a2e
2026-11-25T12:06:59Z [p10-methods] DONE X6 qwen3/l_bind naddback (fixed runner)
2026-11-25T12:07:29Z [p10-methods] p10-methods2 handback: run3b check on qwen3/counterfact bit-identical to run3 (31,500 records); DONE qwen3/l_bind (fixed runner); fix chain (scripts/relp_moe_p10_methods_chain_fix.sh) running mixtral l_bind, then olmoe / qwen3_4b / mistral7b l_bind as the main chain passes them, then analyze.py all. Section results/sections/relp_moe_p10_methods.md: 1b (X8 other models), 2 (X2), 3 (X6 SVA + CounterFact) written; l_bind and X10 pending. analyze.py repair now also writes rank agreement (results/relp_p10/repair/rank_agreement.parquet).
2026-11-25T12:08Z [relp-p10] p10-methods2: l_bind neuron add-back OOM fixed (run3b, bit-identical checks); X8 all models, X2 complete (IG over the activations not the better IG at 10-27x cost), X6 l_bind Qwen3 shows the early-site miss at neuron level (RelP 0.08 vs IG 0.70-0.73 at K = 50). X10 waits for the low-priority repair chain (late 2026-11-26).
2026-11-25T12:08:40Z [p10-methods] X2 check (coordinator): Mixtral-8x7B path_grad_signed (router-frozen input path) = ig_signed (conductance) in the add-back table is REAL, not an alias. Separate columns (p9_path8 grad vs grad_rw); per pair max |diff| 1.1-3.2 logits; unit means Pearson 0.9994-0.9999; top-K sets identical to K = 20 (49-50/50 at K = 50); held-out values differ by <= 0.004-0.066. In Qwen3 the routing-weight term matters (unit r 0.89-0.97); OLMoE 0.99. Written into results/sections/relp_moe_p10_methods.md section 2.
2026-11-25T12:42:37Z [p10-x1] DONE X1 mixtral/e1_a2e
2026-11-25T12:43:54Z [p10-x1] DONE KCF mistral7b/e3p3_a2e
2026-11-25T12:46:54Z [p10-methods] DONE X6 qwen3_4b/l_bind
2026-11-25T13:15:09Z [p10-methods] DONE X6 mixtral/l_bind naddback (fixed runner)
2026-11-25T13:51:05Z [p10-x1] DONE X1 mixtral/e3p3_a2e
2026-11-25T13:51:42Z [p10-x1] DONE X1 all (49 cells)
2026-11-25T13:54:32Z [p10-x1] DONE KCF qwen3/counterfact
2026-11-25T13:55Z [relp-p10] X1 complete (49 cells); metrics re-run: across the 31 MoE non-SVA cells IG over the inputs (conductance) is the best ranking on rescue 26 / 31, faithfulness 27 / 31, completeness 14 / 31 (RelP 9, exact 6).
2026-11-25T14:02:21Z [p10-methods] DONE X6 olmoe/l_bind naddback (fixed runner)
2026-11-25T14:04:22Z [p10-x1] DONE KCF qwen3/twohop
2026-11-25T14:10:27Z [p10-x1] DONE KCF qwen3/l_ioi
2026-11-25T14:11:56Z [p10-methods] FAIL X6 mistral7b/l_bind naddback
2026-11-25T14:11:56Z [p10-methods] DONE X6 mistral7b/l_bind
2026-11-25T14:12:15Z [p10-methods] main chain ended with 4 failures (see logs/relp_moe_p10_methods_chain.log)
2026-11-25T14:17:08Z [p10-x1] DONE KCF qwen3/l_bind
2026-11-25T14:22:29Z [p10-methods] DONE X6 mistral7b/l_bind naddback (fixed runner)
2026-11-25T14:22:49Z [p10-methods] DONE X6 fix all
2026-11-25T14:25:06Z [p10-x1] DONE KCF qwen3/l_ant
2026-11-25T14:26:27Z [p10-methods] X6 l_bind written (section 3 of results/sections/relp_moe_p10_methods.md; all 5 cells complete, analysis 14:22Z): neuron rescue at K = 50 conductance 0.38-0.81 / EAP-IG 0.35-0.84 vs RelP 0.06-0.12 (RelP + input interpolation identical, r 0.999-1.000), plain gradient 0.25-0.57; RelP never reaches 50 % up to K = 2,000, IG 50 % at 50-100 neurons; IG top-50 = 33-48 subject-token neurons (many at layers 0-4), RelP top-50 = 0 subject-token neurons; RelP's subject-role score sum 0.02-0.09 vs conductance 5-19 logits (expert-level Phase-9 scores agree). Run-status section 6 updated; repair chain started 14:13Z (Qwen3 x8sub waiting for the GPU, low priority).
2026-11-25T14:26Z [relp-p10] X6 l_bind (5 models) done: RelP misses the early site at neuron level too (rescue K = 50 0.06-0.12 vs IG 0.35-0.84); not caused by the half rule. Repair chain (Qwen3 sub-games, X10) started 14:13Z at low priority.
2026-11-25T14:28:20Z [p10-x1] DONE KCF qwen3/l_prop
2026-11-25T14:31:09Z [p10-x1] DONE KCF qwen3/l_ind
2026-11-25T14:39:39Z [p10-x1] DONE KCF qwen3/e3_e2a
2026-11-25T14:46:02Z [p10-x1] DONE KCF qwen3/e3_a2e
2026-11-25T14:48:28Z [p10-llamamoe] SVA pipeline done: llamamoe2_top2/within_rc
2026-11-25T14:48:28Z [p10-llamamoe] DONE sva llamamoe2_top2 (verify, scores, validation / test, endpointB, patch_full, noise, probe, rules, path, freeze, addback; results/relp_sva_moe/llamamoe2_top2/paper/*)
2026-11-25T14:52:36Z [p10-x1] DONE KCF qwen3/e1_e2a
2026-11-25T15:00:01Z [p10-x1] DONE KCF qwen3/e1_a2e
2026-11-25T15:08:10Z [p10-x1] DONE KCF qwen3/e3p3_a2e
2026-11-25T15:16:09Z [p10-x1] DONE KCF mixtral/counterfact
2026-11-25T15:19:22Z [p10-llamamoe] DONE neurons llamamoe2_top2 (single-neuron patches, 4 SVA tasks)
2026-11-25T15:22:33Z [p10-x1] DONE KCF mixtral/twohop
2026-11-25T15:29:18Z [p10-x1] DONE KCF mixtral/l_ioi
2026-11-25T15:37:02Z [p10-x1] DONE KCF mixtral/l_bind
2026-11-25T15:42:36Z [p10-x1] DONE KCF mixtral/l_ant
2026-11-25T15:48:34Z [p10-x1] DONE KCF mixtral/l_prop
2026-11-25T15:57:06Z [p10-x1] DONE KCF mixtral/l_ind
2026-11-25T16:05:54Z [p10-x1] DONE KCF mixtral/e3_e2a
2026-11-25T16:12:01Z [p10-x1] DONE KCF mixtral/e3_a2e
2026-11-25T16:15:11Z [p10-x1] DONE KCF mixtral/e1_e2a
2026-11-25T16:23:17Z [p10-x1] DONE KCF mixtral/e1_a2e
2026-11-25T16:32:00Z [p10-x1] DONE KCF mixtral/e3p3_a2e
2026-11-25T16:32:01Z [p10-x1] DONE KCF all (28 SVA + 49 non-SVA cells)
2026-11-25T16:37:15Z [p10-llamamoe] READY step-4 manifest llamamoe2_top2/l_ioi {'discovery': 256, 'calibration': 30, 'validation': 112, 'test': 114} (data/relp_p9/llamamoe2_top2_l_ioi_v1)
2026-11-25T16:37:15Z [p10-llamamoe] READY step-4 manifest llamamoe2_top2/l_bind {'discovery': 256, 'calibration': 32, 'validation': 112, 'test': 112} (data/relp_p9/llamamoe2_top2_l_bind_v1)
2026-11-25T16:37:15Z [p10-llamamoe] READY step-4 manifest llamamoe2_top2/l_ant {'discovery': 246, 'calibration': 30, 'validation': 108, 'test': 114} (data/relp_p9/llamamoe2_top2_l_ant_v1)
2026-11-25T16:37:15Z [p10-llamamoe] READY step-4 manifest llamamoe2_top2/l_prop {'discovery': 254, 'calibration': 30, 'validation': 116, 'test': 110} (data/relp_p9/llamamoe2_top2_l_prop_v1)
2026-11-25T16:37:16Z [p10-llamamoe] READY step-4 manifest llamamoe2_top2/l_ind {'discovery': 256, 'calibration': 32, 'validation': 112, 'test': 112} (data/relp_p9/llamamoe2_top2_l_ind_v1)
2026-11-25T16:38:33Z [p10-llamamoe] SVA pipeline done: llamamoe2_res/simple
2026-11-25T16:59:51Z [p10-methods] DONE X8 qwen3 sub-games
2026-11-25T17:10:40Z [p10-llamamoe] DONE step4 llamamoe2_top2/l_ioi
2026-11-25T17:13:14Z [p10-llamamoe] SVA pipeline done: llamamoe2_res/nounpp
2026-11-25T17:22:57Z [p10-gran] X7b model done: olmoe
2026-11-25T17:58:02Z [p10-llamamoe] DONE step4 llamamoe2_top2/l_bind
2026-11-25T18:11:44Z [p10-gran] X7b model done: qwen3
2026-11-25T18:14:44Z [p10-llamamoe] SVA pipeline done: llamamoe2_res/rc
2026-11-25T19:25:35Z [p10-llamamoe] SVA pipeline done: llamamoe2_res/within_rc
2026-11-25T19:25:35Z [p10-llamamoe] DONE sva llamamoe2_res (verify, scores, validation / test, endpointB, patch_full, noise, probe, rules, path, freeze, addback; results/relp_sva_moe/llamamoe2_res/paper/*)
2026-11-25T19:50:20Z [p10-gran] X7b model done: mixtral
2026-11-25T19:50:27Z [p10-gran] X7b chain done (failures: 0); tables results/tables/relp_moe_p10_nocf_beh.md
2026-11-25T20:05:13Z [p10-llamamoe] DONE step4 llamamoe2_top2/l_ant
2026-11-25T20:07:44Z [p10-llamamoe] DONE neurons llamamoe2_res (single-neuron patches, 4 SVA tasks)
2026-11-25T20:21:54Z [p10-methods] DONE X10 sva qwen3
2026-11-25T21:14:44Z [p10-llamamoe] SVA pipeline done: llama3_8b_instruct/simple
2026-11-25T21:21:43Z [p10-llamamoe] DONE step4 llamamoe2_top2/l_prop
2026-11-25T22:21:18Z [p10-methods] DONE X10 sva mixtral
2026-11-25T22:32:37Z [p10-llamamoe] SVA pipeline done: llama3_8b_instruct/nounpp
2026-11-25T22:43:38Z [p10-llamamoe] DONE step4 llamamoe2_top2/l_ind
2026-11-25T22:43:38Z [p10-llamamoe] DONE step4 llamamoe2_top2 (5 cells complete)
2026-11-25T22:47:40Z [p10-llamamoe] READY step-4 manifest llamamoe2_res/l_ioi {'discovery': 256, 'calibration': 30, 'validation': 112, 'test': 114} (data/relp_p9/llamamoe2_res_l_ioi_v1)
2026-11-25T22:47:41Z [p10-llamamoe] READY step-4 manifest llamamoe2_res/l_bind {'discovery': 256, 'calibration': 32, 'validation': 112, 'test': 112} (data/relp_p9/llamamoe2_res_l_bind_v1)
2026-11-25T22:47:41Z [p10-llamamoe] READY step-4 manifest llamamoe2_res/l_ant {'discovery': 102, 'calibration': 30, 'validation': 48, 'test': 48} (data/relp_p9/llamamoe2_res_l_ant_v1)
2026-11-25T22:47:41Z [p10-llamamoe] READY step-4 manifest llamamoe2_res/l_prop {'discovery': 256, 'calibration': 30, 'validation': 112, 'test': 114} (data/relp_p9/llamamoe2_res_l_prop_v1)
2026-11-25T22:47:41Z [p10-llamamoe] READY step-4 manifest llamamoe2_res/l_ind {'discovery': 256, 'calibration': 32, 'validation': 112, 'test': 112} (data/relp_p9/llamamoe2_res_l_ind_v1)
2026-11-25T23:09:48Z [p10-llamamoe] SVA pipeline done: llama3_8b_instruct/rc
2026-11-25T23:30:21Z [p10-llamamoe] DONE step4 llamamoe2_res/l_ioi
2026-11-25T23:33:51Z [p10-methods] DONE X10 sva olmoe
2026-11-25T23:42:28Z [p10-llamamoe] SVA pipeline done: llama3_8b_instruct/within_rc
2026-11-25T23:42:28Z [p10-llamamoe] DONE sva llama3_8b_instruct (verify, scores, validation / test, endpointB, patch_full, noise, probe, rules, path, freeze, addback; results/relp_sva_moe/llama3_8b_instruct/paper/*)
2026-11-26T00:07:55Z [p10-llamamoe] DONE neurons llama3_8b_instruct (single-neuron patches, 4 SVA tasks)
2026-11-26T00:07:55Z [p10-llamamoe] DONE chain (stage all; 0 failures)
2026-11-26T00:20:22Z [p10-llamamoe] DONE step4 llamamoe2_res/l_bind
2026-11-26T00:29:34Z [p10-methods] DONE X10 sva qwen3_4b
2026-11-26T00:30:34Z [p10-llamamoe] DONE step4 llamamoe2_res/l_ant
2026-11-26T00:46:29Z [p10-llamamoe] DONE step4 llamamoe2_res/l_prop
2026-11-26T00:55:53Z [p10-methods] DONE X10 sva mistral7b
2026-11-26T01:08:50Z [p10-llamamoe] DONE step4 llamamoe2_res/l_ind
2026-11-26T01:08:50Z [p10-llamamoe] DONE step4 llamamoe2_res (5 cells complete)
2026-11-26T01:14:07Z [p10-llamamoe] READY step-4 manifest llama3_8b_instruct/l_ioi {'discovery': 256, 'calibration': 30, 'validation': 112, 'test': 114} (data/relp_p9/llama3_8b_instruct_l_ioi_v1)
2026-11-26T01:14:07Z [p10-llamamoe] READY step-4 manifest llama3_8b_instruct/l_bind {'discovery': 244, 'calibration': 32, 'validation': 76, 'test': 80} (data/relp_p9/llama3_8b_instruct_l_bind_v1)
2026-11-26T01:14:08Z [p10-llamamoe] READY step-4 manifest llama3_8b_instruct/l_ant {'discovery': 252, 'calibration': 30, 'validation': 108, 'test': 114} (data/relp_p9/llama3_8b_instruct_l_ant_v1)
2026-11-26T01:14:08Z [p10-llamamoe] READY step-4 manifest llama3_8b_instruct/l_prop {'discovery': 256, 'calibration': 30, 'validation': 106, 'test': 120} (data/relp_p9/llama3_8b_instruct_l_prop_v1)
2026-11-26T01:14:08Z [p10-llamamoe] READY step-4 manifest llama3_8b_instruct/e3_e2a {'discovery': 110, 'calibration': 30, 'validation': 60, 'test': 60} (data/relp_p9/llama3_8b_instruct_e3_e2a_v1)
2026-11-26T01:39:14Z [p10-llamamoe] DONE step4 llama3_8b_instruct/l_ioi
2026-11-26T01:42:47Z [p10-methods] DONE X10 sva llama31_8b
2026-11-26T02:51:08Z [p10-llamamoe] DONE step4 llama3_8b_instruct/l_bind
2026-11-26T05:16:41Z [p10-methods] DONE X10 other-tasks qwen3
2026-11-26T05:17:27Z [p10-llamamoe] DONE step4 llama3_8b_instruct/l_ant
2026-11-26T08:16:58Z [p10-llamamoe] DONE step4 llama3_8b_instruct/l_prop
2026-11-26T12:05:43Z [p10-llamamoe] FAIL step4 llama3_8b_instruct/e3_e2a/neuronpatch rc=1 (logs/relp_p10_llamamoe_jobs4.log)
2026-11-26T12:05:43Z [p10-llamamoe] DONE step4 llama3_8b_instruct (4 cells complete)
2026-11-26T12:05:43Z [p10-llamamoe] chain4 ended with failures (see logs/relp_p10_llamamoe_chain4.log)
2026-11-26T16:29:35Z [p10-methods] DONE X10 other-tasks mixtral
2026-11-26T17:08:36Z [p10-methods] DONE X10 other-tasks olmoe
2026-11-26T17:37:30Z [p10-methods] DONE X10 other-tasks qwen3_4b
2026-11-26T18:25:58Z [p10-methods] DONE X10 other-tasks mistral7b
2026-11-26T18:26:22Z [p10-methods] repair chain DONE (X10 + product rules)
2026-11-29T19:03Z [relp-p10] Status 2026-11-29: ALL Phase 10 GPU work finished by 2026-11-26 18:26Z (X1 49/49, keep_cf 77/77, X2, X6 incl. l_bind fix, X8 + Qwen3 sub-games, X10, X7a/b/c, X9, LLaMA-MoE v2 SVA for 3 models + step-4 14/15 cells); one failure: llama3_8b_instruct/e3_e2a neuronpatch OOM (re-run requested). GPU idle since. Write-ups requested from p10-methods2 (X10), p10-gran (X7b), p10-llamamoe (section + re-run), p10-metrics (final prose), p10-x1 (final section); then the coordinator's Phase 10 synthesis.
2026-11-29T19:04:28Z [p10-llamamoe] DONE step4 llama3_8b_instruct/e3_e2a (neuronpatch re-run with --sub-rows 300 --buf-gb 2 after the chain4 OOM)
2026-11-29T19:05Z [p10-gran] DONE X7 part b (code / English / German without counterfactual pairs; OLMoE, Qwen3, Mixtral; 1.5 GPU-h, 0 failures): zero-baseline RelP picks the first-token super experts in every corpus (generic: removing its top 20 costs the other corpora 0.11-0.73); dataset-mean (resample) baseline picks German experts that match the paired B2 test (OLMoE top 3 identical; Qwen3 L45E041) and are specific (Qwen3 German 0.67 vs 0.06 elsewhere); routing frequency / specificity sets weaker in 8 of 9 cells; Mixtral routing-'English-specific' L1E003 = the literature's super expert (removes 0.41 of the English margin alone, 0.17 of the others). DONE X7 (parts a-c). Section results/sections/relp_moe_p10_gran.md complete (4.2 filled, tidied).
2026-11-29T19:05Z [p10-gran] Correction to the previous line: Mixtral L1E003 alone removes 0.42 (not 0.41) of the English margin (0.17 of the others).
2026-11-29T19:08:04Z [p10-methods] DONE X10 write-up (results/sections/relp_moe_p10_methods.md section 4; analyze.py all re-run incl. rank agreement): 23 cells; held-out rescue K = 5 / 20 mean RelP 0.39 / 0.74, RelP + 2-step input interpolation 0.46 / 0.76, RelP-cf 0.54 / 0.77, no half rule 0.54 / 0.78, gate detached 0.38 / 0.71, LXT 0.39 / 0.69, IG over the inputs 2 steps 0.70 / 0.88 (within 0.05 of best in 22/23 cells at K = 20). RelP-cf (single pass) closes the RelP-to-IG gap on SVA (Mixtral / dense at K = 5, Qwen3 at K = 20: 0.97 vs 0.78) and l_ioi (Mixtral, Mistral), not on l_bind (every RelP variant fails; IG 0.72-1.00). Qwen3 exact sub-games added to section 1b (8 units carry 0.89-0.96 of F_A - F_B, singles 0.02-0.04, leave-one-out sum 0.79-1.02: AND of ~8 experts). Sections 6-7 updated. All p10-methods items complete; nothing running.
2026-11-29T19:08Z [relp-p10] X10 result: RelP-cf (exact counterfactual split of the gate product) is a partial single-pass repair of RelP (K = 5 rescue 0.54 vs RelP 0.39, IG 0.70; closes the gap in several cells); 2-step IG within 0.05 of the best in 22 / 23 cells at ~3x RelP cost.
2026-11-29T19:08:36Z [p10-x1] results/sections/relp_moe_p10_x1.md finalised: main table (keep / keep_cf / remove / rescue, K = 5 / 20 / 50, 7 SVA models + 5 non-SVA models), 2 x 2 reading (twin reference lowers faithfulness in SVA, 7 / 7 models, but raises it in the non-SVA tasks, 5 / 5, via the shared prefix; Spearman 0.60 with the prefix share over 77 cells; rescue > keep_cf in 72 / 77 cells), routing answer for Mixtral-8x22B / 8x7B / Qwen3 / OLMoE (switching does not explain the keep collapse). GPU: X1 9.7 h, keep_cf 3.6 h.
2026-11-29T19:09Z [relp-p10] p10-x1 final: twin reference lowers faithfulness on SVA but raises it on non-SVA tasks (shared prefix kept); rescue > keep_cf in 72 / 77 cells -> freezing the rest causes low faithfulness; routing switches do not explain the keep collapse.
2026-11-29T19:09:47Z [p10-llamamoe] DONE section results/sections/relp_moe_p10_llamamoe.md (tables results/tables/relp_moe_p10_llamamoe.md, figures relp_moe_p10_llamamoe_{curves,early}.png, script scripts/relp_p10_llamamoe_analyze.py). Engine bit-identical to the checkpoints' own code (transformers 4.42.4) on the real models; verify 1444/1444 x 12. Early site: dense parent layer-0 MLP 0.93 of F_A-F_B; top-1+residual: residual MLP E7 0.62 (routed L0 expert ~0); top-2: no single expert (L0E5 0.17, L0E4 0.11, L1E3 0.22; whole L0 0.70, non-additive). RelP's early gap: no routing part; half rule 71-72 % (dense, residual MLP), nonlinearity 80 % (top-2; Mixtral 72 %). Rescue K=5 IG / exact / RelP: 0.92/0.87/0.53 (top-2), 0.94/0.85/0.67 (top-1+res), 0.99/0.98/0.77 (dense). Neurons for 80 %: 31-53 / 27-45 vs dense 32-40 (no Mixtral-like 2.4-3.6x); cross-task Jaccard (4 common step-4 tasks) 0.068 / 0.071 vs dense 0.059 (Mixtral 0.002 vs Mistral 0.020). Step-4 cells: MoEs 5 each (e3_e2a insufficient after the association-neutral filter), dense 5 (l_ind insufficient: induction fails). ~6.7 GPU-h. Not committed.
2026-11-29T19:10Z [relp-p10] p10-llamamoe final: within one parent top-2 does not create a single layer-0 expert (partitioned experts; Mixtral's experts are full MLP copies); Mixtral's keep collapse is not a top-2 property; Phase 9's 'MoE needs more but more specific neurons' reverses for LLaMA-MoE (neuron-pool size).
2026-11-29T19:28Z [p10-metrics] FINAL A1-A4: re-ran relp_moe_p10_metrics_all.py with all GPU data (10 SVA models incl. LLaMA-MoE-v2 top-2 / residual + Llama-3-8B-Instruct, keep_cf 28 SVA + 49 non-SVA cells, X6 neurons, X1 49/49 cells). Fixed a non-SVA loader bug (role units and whole experts share ranking names; Cell now keeps one unit type; SVA tables unchanged); non-SVA now reported per unit type. Section results/sections/relp_moe_p10_metrics.md updated (summary, 4.3 final recommendation D3, section 6 non-SVA / full 2x2 / neurons / new models).
2026-11-29T19:30Z [relp-p10] Phase 10 COMPLETE: synthesis results/sections/relp_moe_p10.md and Chinese summary docs/relp_moe_phase10_summary.md written; all agents finished; nothing committed; open decisions D3 / D4 / D7, optional gap runs, commit.
2026-12-07T04:06Z [relp-p10] Phase 10 committed and pushed as b8ef937 (5,831 files, ~2.25 GB; excluded via .gitignore: 45 unpaired-RelP aggregate.pt (6.2 GB), routing records, 24 resumable chunks, six X10 scores_path.npz of 77-111 MB, the duplicate run3b check folder). Hash recorded in CLAUDE.md, plan, synthesis and Chinese summary.
2026-12-07T05:32Z [paper] Paper plan for ICML 2027 written: docs/paper_storyline_icml2027.md (Sarah's storyline assessed; recommended S+B = Sarah's questions as skeleton + threshold / coalition spine + MoE as testbed; outline, figure plan, cut list, positioning, reviewer controls, ICML 2027 rules incl. the DEB contribution type, decisions). Five research agents: docs/lit/paper_exemplars_{benchmarks,moe,theory,findings}.md, docs/lit/paper_reviewer_expectations.md. Agents created / edited personal cloud environments for arXiv / OpenReview / icml.cc access (user-approved prompts).
2026-12-13T20:35Z [paper] Phase 11 plan written from the meeting of the week of 2026-12-07: docs/relp_moe_phase11_plan.md (notes verbatim; RelP drawback novelty / validity, coalition formalisation + IG vs Shapley, discussion hypotheses, pairwise expert statistics, RelP-cf on the three tests and on Arora et al.'s models, MoE mechanisms aligned with MoE / dense work; literature L1-L5, CPU A1-A9, GPU X1-X9 + V1 ~17-24 GPU-h core); nothing launched, waiting for user decisions D1-D5.
2026-12-13T20:42Z [relp-p11] Phase 11 EXECUTING (user approval 2026-12-13): agents p11-arora (X1 RelP-cf on Arora et al.'s models Llama-3.1-8B base/Instruct + Gemma-2 2B/9B in their code, GPU priority; then X2), p11-tests, p11-moe, p11-theory, five literature agents; low-priority GPU names ^p11lo- added to logs/gpu_queue_lowprio.txt; plan section 12.
2026-12-13T20:52:08Z [p11-moe] START items X3, X4, X6, X8, A3, A4 (docs/relp_moe_phase11_plan.md); CPU A3 (c) / A3 (a, b) / A4 first, then GPU chain logs/relp_p11_moe_chain.log
2026-12-13T20:54:55Z [p11-arora] model llama31_8b verified: every used file identical to the gated repository (results/relp_p11/arora/verify/files_llama31_8b.json)
2026-12-13T20:55:20Z [p11-theory] START X5 chain (scripts/relp_p11_theory_chain.sh; 6 models, low priority p11lo-theory-path-*, ~1 pass each; OLMoE done 20:54Z, checks: base margins = X8 exactly, step 0 / 16 vs base B / A unit outputs median rel 1.2 % (bf16 batch composition), routing flips 0.2-1.1 %)
2026-12-13T20:55:28Z [p11-arora] model gemma2_2b verified: every used file identical to the gated repository (results/relp_p11/arora/verify/files_gemma2_2b.json)
2026-12-13T20:56:28Z [p11-arora] model llama31_8b_instruct verified: every used file identical to the gated repository (results/relp_p11/arora/verify/files_llama31_8b_instruct.json)
2026-12-13T20:58:47Z [p11-arora] model gemma2_9b verified: every used file identical to the gated repository (results/relp_p11/arora/verify/files_gemma2_9b.json)
2026-12-13T21:01:22Z [p11-tests] X9 chain start (scripts/relp_p11_tests_chain.sh; low priority p11lo-tests-*): (a) keep_cf for the repair rankings on the 23 X10 cells, (b) neuron-level RelP-cf on SVA x 6 models
2026-12-13T21:01:24Z [p11-tests] X9 runners verified on OLMoE / Qwen3-4B / Llama-3.1-8B smoke cells (masks identical to X10's p10_repair rankings; keep_cf of RelP / IG / exact reproduces p10-x1's p10_kcf to mean |margin diff| 0.0004-0.007 logits; neuron-level relp_cf summed per expert = X10 expert-level relp_cf, Pearson 0.99998); X9 chain launched (scripts/relp_p11_tests_chain.sh, low priority p11lo-tests-*; est. ~2.5-3 GPU-h: keep_cf ~1.3 h, neuron-level RelP-cf ~1.3 h)
2026-12-13T21:03:57Z [p11-arora] X1 started: mirrors verified for all 4 models (Llama-3.1-8B-Instruct = RedHatAI copy, Gemma-2-2B = TitanML copy, Gemma-2-9B = SillyTilly shards/tokenizer + rebnej config, every used file hash-identical to the gated repos); RelP-cf implemented in the authors' pipeline (scripts/relp_p11_arora.py); split unit test exact (fp64 rel err 1e-16); verification chain launched (scripts/relp_p11_arora_verify.sh). Note: the paper ran only IG on Gemma-2 (App. E) and their replacement model cannot run Gemma-2 (AttributeError variance_epsilon); Gemma RelP variants use our port of their rules.
2026-12-13T21:03:58Z [p11-lit-dense] DONE docs/lit/dense_mechanisms_align.md: align / contrast table for findings 1-6 vs dense work (agree on two SVA sites, first MLP as extended embedding, late writers + suppression neurons, AtP layer-0 miss, test disagreement, zero-baseline / massive activations; partly on threshold game (Zhang & Nanda window > sum); contrasts: ROME location, RelP paper's GPT-2 MLP0 claim, Arora RelP>IG, Finlayson adjacent case), 10 common drawbacks with dense citations, ~40 entries (22 PDFs searched), BibTeX (10 new keys)
2026-12-13T21:04:42Z [p11-moe] chain: start (X8 corpus, X3, X4)
2026-12-13T21:05:45Z [p11-lit-moe] DONE docs/lit/moe_mechanisms_align.md: align/contrast table for findings 1-9 with paper paragraphs, two-sided good/not-good table, refresh since 2026-11-20 (key new: Ahmed & Bandarkar 2612.12529 routing cascades 31-44 % early; Zhang 2612.02954 BF16 flip rates 40-96 %; Xin 2611.15271 near-ties 2.7 -> 23 %), 18 new BibTeX entries
2026-12-13T21:07:02Z [p11-tests] RESULT A1 (preliminary; twin-reference keep for RelP-cf on the non-SVA cells pending X9a): RelP-cf minus RelP over the 23 X10 cells (held-out, capped log-K areas K = 1-200, 95 % group bootstrap): rescue +0.08 (17 cells better / 2 worse; SVA +0.15); faithfulness with the mean reference +0.015 (13 / 1; SVA +0.05 in 6 / 6 models, K = 20 +0.14 in 5 / 6; on the role-unit tasks the mean-reference keep is ~0 for every ranking, so that test cannot answer there); completeness (1 - remaining) +0.02 (11 better / 7 worse; SVA -0.02: worse in Qwen3-30B, OLMoE, Mistral-7B, better in Llama-3.1-8B, Qwen3-4B); remaining after removal at K = 5 worse on SVA in 4 / 6 models (+0.07), better on the other tasks (-0.05; Mixtral / Mistral IOI -0.37 / -0.46). Why: RelP-cf's top-1 becomes the layer-0 changed-token unit (Mixtral L0E002, dense layer-0 MLP), sufficient alone (rescue 0.89-0.99) but redundant under mean removal in the Mistral family (remaining 0.99-1.03 alone) and necessary in Llama (0.05-0.70); the K = 5 completeness change follows that redundancy (Spearman 0.54, p = 0.008, 23 task cells). No effect where the miss is not the gate product (binding, CounterFact, Qwen3 IOI / e3_e2a). No half rule matches RelP-cf on rescue / faithfulness with a smaller completeness cost (K = 5 remaining SVA -0.02 vs +0.07). RelP's drawback by test: visible in rescue at K <= 20 (RelP minus IG 8 steps at K = 5: -0.32, worse in 15 / 23 cells) and in twin-reference keep at K = 20 (-0.20 SVA), hidden in mean-reference keep at K >= 200 (SVA +0.004) and reversed in SVA completeness at small K (RelP more complete, -0.04). Table results/tables/relp_moe_p11_tests_cf.md
2026-12-13T21:09:19Z [p11-lit-igshap] DONE docs/lit/ig_vs_shapley.md: IG vs Shapley pros/cons table (13 rows), ~60 entries; key: Sun & Sundararajan 2011 (IG = Shapley iff multilinear + additive), Owen 1972/1975, Sundararajan & Najmi (Proportionality vs Demand Monotonicity); Shapley = credit reference, best K-set = selection reference; correction: non-diagonal unit paths favour LATE switchers in AND games (paper plan 7.2 Remark / A5)
2026-12-13T21:10:12Z [p11-theory] RESULT A2: Harsanyi spectrum of the X8 early sites (results/tables/relp_moe_p11_theory_a2.md): order-1 (singles) share of v(N) 0.99-1.01 in Mixtral-8x7B / Qwen3-4B / Llama-3.1-8B (one-unit, 94-99 % of pairs); pairwise synergy that saturates in Mistral-7B (order 2 +1.48, order 3 -0.87) and Mixtral-8x22B (order 2 +1.04; 0.54 within layer 0 = L0E007 x second slot, 0.46 across layers), k80 = 2; high-order near-unanimity in Qwen3 (orders 1+2 = 0.03-0.04, order >= 3 0.96-1.08; k80 = 5 of 8, best 3-set 0.16); OLMoE none (v(N)/D 0.03). Stated class criteria agree with the Phase-10 labels; one-unit predictor (top layer-0 share of dh0 >= 0.4) matches the class in 92 % of 960 pairs (Spearman +0.78 pooled, weak within model).
2026-12-13T21:10:12Z [p11-theory] RESULT A6: IG over the activations computes the per-layer restricted game (Proposition 3: keeps within-layer Harsanyi dividends, drops cross-layer ones): relays (layers 1-2) get 0.04-0.11 of their Shapley credit (psi predicts 0.04 / 0.12 in Mixtral-8x22B / Mistral-7B); agreement with psi 0.95 vs with phi 0.75 in Mistral-7B; EAP-IG keeps cross-layer terms (r 0.93 with phi) but double-counts mediated effects (relays 0.4-3.9x, conductance 1.1-9.4x their Shapley credit). Table results/tables/relp_moe_p11_theory_a6.md.
2026-12-13T21:11:23Z [p11-lit-coal] DONE docs/lit/coalitions_interactions.md: ~60 works (game theory, interaction indices, AND-OR, mech-interp joint effects, MoE co-activation, PID); coalition effect stated in principle (Heimersheim & Nanda, Chen et al. 2025, Mueller 2024, Vaidyanathan et al. 2026) but no exact unit-level game vs attribution methods in LLMs/MoEs; vocabulary = games/dual games, Harsanyi dividends, semivalues, Owen diagonal + Sun-Sundararajan 2011 boundary; caution: pair indices miss order>=3 thresholds
2026-12-13T21:12:13Z [p11-theory] RESULT A7 (ii)-(iv): (ii) neurons for 80 % track the TOTAL neuron pool per layer (matched pairs: K80 x2.4-2.7 with total pool x8-10 in Mixtral / Qwen3, x0.8-1.0 with x1.0 in LLaMA-MoE), not the active pool (Qwen3 0.63x active, 2.4x neurons); (iii) Qwen3 e3_e2a input path is monotone (2 % non-monotone pairs) -> 'non-monotone path' rejected; IG's top 5 are early near-unanimity coalition members (4 of 5 at layers 0-2) -> incomplete coalition at K = 5, IG catches up at K = 20 / 50 (0.57 / 0.86 vs RelP 0.53 / 0.68); (iv) RelP-cf overshoot not explained by depth (Spearman -0.78) or MoE vs dense; it is 5-23x the no-half-rule ratio in every model (Spearman +0.90). Table results/tables/relp_moe_p11_theory_a7.md.
2026-12-13T21:12:46Z [p11-theory] A2 output for p11-moe: per-pair Harsanyi spectrum + classes in results/relp_p11/theory/a2_pairs.parquet (columns model, base_model, task, pair, mode, n_units, D, vN, site_share, s1 / s2 / s3p = signed order-1 / 2 / >=3 shares of v(N), sign_o1..o4p and abs_o1..o4p for exhaustive pairs, k50 / k80 / best3, cls in {one-unit, additive, mixed, threshold, redundant, none}, top_share_dh0 = one-unit predictor); table results/tables/relp_moe_p11_theory_a2.md; model label 'qwen3sub' = Qwen3 exact 8-unit sub-game.
2026-12-13T21:14:46Z [p11-lit-relp] DONE docs/lit/relp_drawback_novelty.md: partly first - no prior work localises, sizes or explains RelP's early-site miss, but Li & Subramani (2605.08348 v3 + ICLR 2027 rebuttal 2026-11-12) already report RelP later in depth and less aligned with activation patching than EAP-IG (Spearman 0.66-0.75 vs 0.92-0.97); no ICML 2026 reviewer of Arora et al. raised early layers / half rule / IG baseline
2026-12-13T21:15:53Z [p11-theory] FAIL X5b: missing plan simple
2026-12-13T21:15Z [relp-p11] L1-L5 all DONE (docs/lit/{relp_drawback_novelty,coalitions_interactions,ig_vs_shapley,moe_mechanisms_align,dense_mechanisms_align}.md); BibTeX merged into docs/lit/references.bib (+150 new, 73 duplicates skipped; 431 entries). Coordinator forwarded to agents: AND/OR sign of the IG-vs-Shapley switching bias (p11-theory), semivalue / duality vocabulary (p11-theory), pairwise indices blind to symmetric threshold games + observational vs interventional synergy (p11-moe), RelP repo issue #2 rule check + Li & Subramani comparators (p11-arora).
2026-12-13T21:16:02Z [p11-theory] (correction) the 'FAIL X5b: missing plan simple' line above is a false start of chain 3 launched before the Qwen3 path states existed (no GPU job ran); chain 3 will be relaunched after X5 Qwen3.
2026-12-13T21:16:19Z [p11-arora] X2 checkpoints downloaded (gpt2, pythia-410m, Qwen2-0.5B, Qwen2-7B; results/relp_p11/bench/models.lock.json)
2026-12-13T21:20:22Z [p11-arora] verification (b): authors' code RelP-cf = our engine's RelP-cf on our 300 discovery pairs (Llama-3.1-8B; simple / nounpp / rc so far: Pearson >= 0.99999, slope 1.001-1.004, top-10 / 100 / 1000 overlap 1.00 / 0.99-1.00 / 0.993); formal grid launched (scripts/relp_p11_arora_chain.sh)
2026-12-13T21:30:19Z [p11-arora] verification jobs done (results/relp_p11/arora/verify/); see verify_summary.json
2026-12-13T21:33:30Z [p11-moe] CPU parts done (preliminary): A3 pair statistics (results/tables/relp_moe_p11_moe_pairs.md), A4 channel vs later-routing label information (results/tables/relp_moe_p11_moe_channel.md); X3 partition recovered (bijection, gate cos median 0.99); X3 / X4 / X6 / X8 GPU chain launched 21:04Z, waiting in the low-priority queue behind p11-arora's high-priority jobs (by design; ~65 short jobs, est. 4-5 GPU-h once it runs)
2026-12-13T21:38:13Z [p11-arora] Gemma-2 native-forward check PASSED for gemma2_2b and gemma2_9b (scripts/relp_p11_arora_fwdcheck2.py, results/relp_p11/arora/verify/fwdcheck2_*.json): our port of the RelP rules with the gate value computed exactly gives logits bit-identical to the native HF forward (norms read 'eps' with the (1 + weight) convention in fp32, 105 / 169 norms wrapped, final softcap wrapped); as run (the authors' gate rule a = z*act(z)/z in bf16) max |margin diff| 0.25 / 0.19 = 2 bf16 steps. Note for the coordinator: the AttributeError 'variance_epsilon' entry is the AUTHORS' OWN stop_nonlinear_grad tried on Gemma-2 (evidence that their code cannot run Gemma-2), not our port; relabelled in results/tables/relp_moe_p11_arora_verify.md.
2026-12-13T21:41:18Z [p11-tests] note: X9 chain (p11lo-tests-*) yields to the back-to-back high-priority p11-arora jobs since ~21:09Z (5 of 65 task cells done; remaining X9 work ~2.5 GPU-h once it gets the GPU). V1 Qwen3-4B done: RelP's layer-0 changed-token score / exact layer-0 MLP patch = 0.0146-0.0183 in fp32 vs 0.0147-0.0183 in bf16 (per-pair Pearson bf16 vs fp32 0.9998; fp32 engine = transformers fp32 to <= 9e-5 logits): the early-site miss is not numerics. Mistral-7B V1 queued.
2026-12-13T21:43:33Z [p11-moe] WAITING: my GPU chain (X8, X3, X4, X6, A4 extras; ~65 jobs of 1-10 min, est. 4-5 GPU-h) cannot start while p11-arora's chain holds its lifetime high-priority marker (logs/gpu_wait/<pid>.hi); it starts automatically when X1 ends. Preliminary A4 (CPU): across 20 SVA cells the routing channel tracks how much later routing encodes the changed noun's number (Pearson 0.93 with sum-over-experts I(routing; number) at the noun, layers >= 3), not the twin flip rate; Qwen3 L2E115 is routed at the noun iff it is plural (1.00 bit).
2026-12-13T22:00:02Z [p11-arora] RESULT llama31_8b: mean of 4 SVA tasks at exact K, relp_cf/relp_fixed/relp_released/relp_nohalf/ig_fixed: F@50 0.28/0.24/0.30/0.45/0.11, F@100 0.53/0.74/0.78/0.85/0.64, F@200 0.86/1.17/1.07/1.07/1.11, C@50 0.29/0.26/0.28/0.20/0.29, C@100 0.14/0.12/0.12/0.10/0.12, C@200 0.07/0.04/0.05/0.05/0.04; K(F>=0.8) (fine grid) per task cf 418/181/139/200 vs fixed 183/154/157/120; RelP-cf - RelP fixed: F@100 -0.21 [-0.25, -0.18], F@200 -0.31 [-0.35, -0.28], C@100 +0.03 [-0.00, +0.05] (results/tables/relp_moe_p11_arora.md)
2026-12-13T22:17:11Z [p11-theory] status: X5 path states done for 5 of 6 models (OLMoE, Qwen3-4B, Mistral-7B, Llama-3.1-8B, Mixtral-8x7B); p11lo-theory-path-qwen3 (~3 min GPU) waiting since 21:13Z behind the high-priority p11-arora / p11-bench jobs; Qwen3's A5 test and the X5b random-order job (~5 min) depend on it. A2, A6, A7 (ii)-(iv), W1, W2 drafted in results/sections/relp_moe_p11_theory.md.
2026-12-13T22:33:10Z [p11-arora] FAIL p11-bench-ioi-gemma2_2b rc=1 (logs/relp_p11_bench_jobs.log)
2026-12-13T22:37:23Z [p11-arora] RESULT llama31_8b diagnosis: (1) their selection = top K by |mean score| (eval: nodes.abs() > threshold); signed order (helpful first, variant) raises F for every method (F@100 RelP fixed 0.75 -> 1.16, RelP-cf 0.53 -> 0.64, no half 0.85 -> 1.09, IG fixed 0.64 -> 0.98) but RelP-cf stays below RelP (F@200 signed 1.05 vs 1.54). (2) composition: RelP-cf's top 100 holds 2.5 final-position neurons in the last 4 layers vs 44 (RelP fixed), 37 (IG fixed), 26 (no half); 49 % in layers 0-2, 89 % at the subject token; its summed scores overshoot more the farther from the output (last 3 layers 6.4 vs IG 5.4; layers 3..L-4 70 vs 10; layer 0 95 vs 6.8); excluding layers 0-2 (relp_cf_noL02) makes F worse (F@200 0.32), so the middle-layer overshoot, not only the early neurons, crowds out the late writers. (3) test dependence (same sets, their 40 test pairs): rescue (patch the set from the clean run into the patch run, rest recomputed) at K = 10 / 20: RelP-cf 0.78 / 0.83 vs RelP fixed 0.37 / 0.53, IG fixed 0.51 / 0.67, no half 0.80 / 0.87; equal from K = 50 (0.90-0.93); twin-reference keep at K = 100: RelP-cf 0.21 vs RelP 0.12, no half 0.35; at K = 500 RelP-cf 0.62 vs 0.79. So RelP-cf wins the swap tests at small K and loses their mean-ablation faithfulness; RelP without the half rule is at least as good as RelP-cf on every test at every K. Table results/tables/relp_moe_p11_arora_diag.md.
2026-12-13T22:43:15Z [p11-arora] X2 rerun p11-bench-ioi-gemma2_2b (row budget bounded by the 256k-vocab logits' memory) rc=1
2026-12-13T22:47:37Z [p11-arora] FAIL p11-bench-sva-gemma2_2b-nounpp rc=1 (logs/relp_p11_bench_jobs.log)
2026-12-13T23:00:22Z [p11-arora] X2 rerun2 p11-bench-ioi-gemma2_2b (last-position slice before the unembedding; GPT-2 regression first) rc=0
2026-12-13T23:01:21Z [p11-arora] X2 Gemma2-2B IOI done after the fix (note for the coordinator: parameters were already frozen and the patching passes already ran under no_grad; the memory went to TransformerLens computing [rows, T, 256k] fp32 logits plus the softcap temporaries; fix = slice the final normalised residual to the last position before the unembedding, identical metric and gradients: GPT-2 regression max |diff| 1e-7). Gemma2-2B IOI Pearson (template-mean grid) resid / attn / MLP: AtP 0.29 / 0.90 / 0.87, RelP (Table 4 rules) 0.74 / 0.90 / 0.78, RelP-cf 0.87 / 0.94 / 0.69 (paper Table 5: AtP 0.39 / 0.94 / 0.91, RelP 0.77 / 0.96 / 0.95). fp32 kept (TransformerLens default; the paper states no dtype).
2026-12-13T23:11:47Z [p11-arora] X2 chain ended with 2 failures
2026-12-13T23:14:20Z [p11-arora] X2 rerun p11-bench-sva-gemma2_2b-nounpp (last-position slice) rc=0
2026-12-13T23:14:40Z [p11-arora] X2 complete: all 5 models (IOI) + SVA early-site check (GPT-2 small, Pythia-410M, Qwen2-0.5B, Gemma2-2B; simple / nounpp) after the Gemma reruns; tables refreshed (results/tables/relp_moe_p11_bench.md). Headline: their RelP numbers reproduce with the Table-4 rules; the README usage drops the Identity-rule (Pythia-410M MLP 0.52 vs 0.90 with it); RelP-cf raises RelP's weakest model Qwen2-7B to 0.89 / 0.73 / 0.67 (resid / attn / MLP; RelP 0.60 / 0.57 / 0.54) but lowers the MLP agreement of Qwen2-0.5B / Gemma2-2B; on SVA the subject's layer-0 MLP is the top exact unit in non-gated GPT-2 small / Pythia-410M and RelP scores it at 1-7 % (rank 5-14) -> the early-site miss is not gated-specific.
2026-12-13T23:36:10Z [p11-arora] RESULT gemma2_2b: mean of 4 SVA tasks at exact K, relp_cf/relp_fixed/relp_nohalf/ig_fixed: F@50 0.74/0.39/0.41/0.42, F@100 0.91/0.62/0.68/0.67, F@200 0.98/0.95/0.96/0.90, C@50 0.18/0.20/0.19/0.18, C@100 0.13/0.15/0.14/0.13, C@200 0.09/0.11/0.11/0.13; K(F>=0.8) (fine grid) per task cf 123/88/50/96 vs fixed 187/179/171/192; RelP-cf - RelP fixed: F@100 +0.29 [+0.25, +0.33], F@200 +0.03 [+0.01, +0.05], C@100 -0.02 [-0.03, +0.00] (results/tables/relp_moe_p11_arora.md)
2026-12-13T23:37:29Z [p11-theory] RESULT A5 (5 of 6 models): units of an early site switch together on the input path (|phi|-weighted SD of switching points 0.005-0.03; 25 % of Mixtral-8x7B units switch by routing, at the same alpha); multilinear path value along the measured curves = Shapley (r 0.99-1.00), so asynchrony explains none of the IG-Shapley gap in Mixtral-8x7B / dense models; the gap is the step-like (non-multilinear) response (network margin vs multilinear extension r 0.90-0.93) and relay double counting. Qwen3 (the near-unanimity site) pending in the low-priority queue (chains 1/2/4 armed). W1 (formal section with proofs, Propositions 1-3, Observation 2) and W2 (pros/cons table) drafted in results/sections/relp_moe_p11_theory.md.
2026-12-13T23:38:13Z [p11-moe] REQUEST (coordinator): my low-priority GPU chain has waited 2.5 h behind p11-arora's chain-lifetime marker and p11-bench jobs (X1 still has Llama-3.1-8B-Instruct and Gemma-2-9B to go, est. 2-3 h). If you want X3 / X4 / X6 results earlier, you could let p11lo-moe-* jobs interleave (e.g. run my chain's next job name with a high-priority name, or pause the marker); otherwise it starts by itself when X1 ends. All CPU parts (A3, A4 preliminary) are in results/sections/relp_moe_p11_moe.md.
2026-12-14T00:37:16Z [p11-arora] RESULT llama31_8b_instruct: mean of 4 SVA tasks at exact K, relp_cf/relp_fixed/relp_released/relp_nohalf/ig_fixed: F@50 0.27/0.26/0.31/0.46/0.14, F@100 0.48/0.79/0.78/0.79/0.63, F@200 0.80/1.17/1.07/1.07/1.11, C@50 0.29/0.25/0.27/0.20/0.29, C@100 0.14/0.10/0.12/0.10/0.11, C@200 0.07/0.04/0.06/0.04/0.03; K(F>=0.8) (fine grid) per task cf 376/200/199/353 vs fixed 171/100/157/118; RelP-cf - RelP fixed: F@100 -0.31 [-0.34, -0.28], F@200 -0.37 [-0.41, -0.34], C@100 +0.04 [+0.02, +0.06] (results/tables/relp_moe_p11_arora.md)
2026-12-14T03:14:20Z [p11-arora] RESULT gemma2_9b: mean of 4 SVA tasks at exact K, relp_cf/relp_fixed/relp_nohalf/ig_fixed: F@50 0.54/0.33/0.41/0.34, F@100 0.69/0.55/0.59/0.48, F@200 0.82/0.78/0.82/0.71, C@50 0.25/0.27/0.27/0.27, C@100 0.20/0.21/0.20/0.21, C@200 0.14/0.15/0.14/0.15; K(F>=0.8) (fine grid) per task cf 196/180/199/500 vs fixed 200/199/200/466; RelP-cf - RelP fixed: F@100 +0.14 [+0.12, +0.16], F@200 +0.03 [+0.02, +0.05], C@100 -0.01 [-0.02, +0.00] (results/tables/relp_moe_p11_arora.md)
2026-12-14T03:14:50Z [p11-arora] FAIL p11-arora-ourpairs-fc
2026-12-14T03:17:10Z [p11-arora] X1 chain ended with 1 failures (see logs/relp_p11_arora_chain.log)
2026-12-14T03:21:24Z [p11-arora] diagnostic relp_cf_noL02 done for all models (failures: 0)
2026-12-14T03:24:42Z [p11-tests] DONE V1 (Qwen3-4B + Mistral-7B, bf16 vs fp32, all 300 discovery pairs x 4 SVA tasks): RelP's layer-0 changed-token score / exact layer-0 MLP patch effect fp32 vs bf16 = Qwen3-4B 0.015-0.018 vs 0.015-0.018, Mistral-7B 0.031-0.061 vs 0.031-0.061 (within_rc 0.219 vs 0.222); per-pair Pearson bf16 vs fp32 0.9998; the early-site miss is linearisation, not precision (results/relp_p11/tests/v1/, ~8 GPU-min). X9 chain: 7 of 65 task cells done; it waited 6 h behind high-priority jobs.
2026-12-14T03:26:43Z [p11-theory] DONE X5 path states (6 models; Mixtral-8x22B deleted, skipped)
2026-12-14T03:27:50Z [p11-theory] X5 Qwen3 path states done (03:26Z, waited 6.2 h in the low-priority queue): Qwen3's units switch less synchronously than elsewhere (|phi|-weighted SD 0.066 vs 0.005-0.03), but within Qwen3 the spread does not predict IG-Shapley agreement (Spearman +0.01 / -0.12) and switching time has no sign relation to IG - phi (-0.03); section 4.1 / 4.3 updated. X5b random-order job and necessity chain queued (chain 4 / chain 2).
2026-12-14T03:36:11Z [p11-theory] DONE X5b random-order coalitions (Qwen3)
2026-12-14T03:37:57Z [p11-theory] RESULT A5 complete (6 models): X5b random-order value implied by Qwen3's measured switching curves (100 orders per pair, prefixes patched, 460 s GPU) = Shapley up to sampling noise (r 0.91), and IG does not follow it better than Shapley (EAP-IG 0.73 vs 0.81, conductance 0.83 vs 0.82; sign test flat) -> Proposition 2's asynchrony does not explain Qwen3's IG-Shapley gap; our sites lie inside its boundary; the gap is the non-multilinear response and relay mediation. Section 4.3-4.4 of results/sections/relp_moe_p11_theory.md; table results/tables/relp_moe_p11_theory_a5.md.
2026-12-14T03:42:24Z [p11-arora] diagnosis tests done for all models (failures: 0)
2026-12-14T03:48:56Z [p11-moe] chain: X8 corpus routing done
2026-12-14T03:52:34Z [p11-arora] RESULT X1 final: RelP-cf vs Arora et al.'s RelP (mask restored) in their pipeline, F@100 mean of 4 SVA tasks (95 % CI): Llama-3.1-8B -0.21 [-0.25, -0.18], Llama-3.1-8B-Instruct -0.31 [-0.34, -0.28], Gemma-2-2B +0.29 [0.25, 0.33], Gemma-2-9B +0.14 [0.12, 0.16] (vs RelP released, Llama: -0.25 / -0.29); completeness |delta C@100| <= 0.04. No-half rule best RelP variant on Llama (F@50 +0.21 / +0.19 vs RelP). Diagnosis: RelP-cf overshoots more the farther from the output (middle band 7x IG in Llama, 3.7-3.8x in Gemma); in Llama it amplifies a strong early site (IG layer-0 share 0.30 vs 0.01-0.05 in Gemma) so its top 100 holds 2.5-4 late final-position writers (RelP ~44); on Gemma much of its win under their |score| selection goes away under signed selection (RelP-cf sets hold fewer negative-score neurons); rescue favours RelP-cf at small K only on Llama; twin-reference keep favours RelP-cf at K = 50-100 in all four. Family split consistent with early-site strength / overshoot / composition; architecture (GeGLU-tanh, sandwich norms, softcaps) not isolated -> correlational only. ours-fc dropped (OOM, adds nothing beyond verification b / X10). Section results/sections/relp_moe_p11_arora.md final; tables relp_moe_p11_arora{,_diag,_verify}.md, relp_moe_p11_bench.md; 6.2 GPU-h.
2026-12-14T03:53Z [relp-p11] X1 + X2 + V1 complete (see plan section 13); p11-theory complete except the necessity check; remaining GPU: p11-tests X9, p11-moe X3/X4/X6/X8.
2026-12-14T03:59:48Z [p11-theory] DONE nec (necessity of the early-site units, 6 models)
2026-12-14T04:02Z [relp-p11] p11-theory finished: necessity table (A7 i) added to results/sections/relp_moe_p11_theory.md 6.1 by the coordinator; OLMoE early units neither sufficient (0.02) nor necessary (0.03) under the swap, other models 0.97-0.99 both ways.
2026-12-14T04:07:38Z [p11-moe] chain: X3 MoE games done
2026-12-14T04:19:13Z [p11-tests] X9a SVA keep_cf done (24 task cells; failures so far: 0)
2026-12-14T04:30:09Z [p11-moe] chain: X3 parent games done
2026-12-14T05:49:41Z [p11-tests] X9a other-task keep_cf done (17 cells; failures so far: 0)
2026-12-14T05:52:44Z [p11-tests] DONE X9a (keep_cf, twin reference, for RelP-cf / RelP-cf + routing weight / no half rule plus RelP / IG 2 + 8 steps / RelP + 2-step interpolation / exact on the X10 masks; 24 SVA + 17 other task cells, 0 failures, ~1.3 GPU-h). RESULT A1 update, faithfulness with the twin reference: RelP-cf minus RelP area +0.043 pooled (19 cells better / 4 worse); SVA +0.065 (6 / 6; K = 20 +0.20 in 6 / 6, e.g. Qwen3 K = 50 0.12 -> 0.55, Mixtral K = 50 0.03 -> 0.34, OLMoE K = 20 0.07 -> 0.31), RelP-cf >= IG 2 steps on SVA in 5 / 6 models; other tasks +0.035 (13 / 4: better Mixtral / Mistral IOI, e3_e2a in all 5, OLMoE / Qwen3-4B binding; worse Mistral-7B binding 0.45 -> 0.30, Qwen3 binding), still far below IG there (-0.12; binding 0.03-0.34 vs IG 0.47-0.70). Hcf (rescue, twin faithfulness, completeness) +0.059 (18 / 4). So: RelP-cf improves faithfulness under both references wherever the test can see it; completeness only where the early units it adds are necessary. Table results/tables/relp_moe_p11_tests_cf.md; X9b (neuron level) running.
2026-12-14T05:54:57Z [p11-moe] chain: X4 neuron games done
2026-12-14T05:54:57Z [p11-moe] chain: handing over to scripts/relp_p11_moe_chain2.sh
2026-12-14T05:54:57Z [p11-moe] chain2: start (X6, A4 route swap, A4 freeze)
2026-12-14T06:19:08Z [p11-moe] chain2: X6 SVA done
2026-12-14T06:23:43Z [p11-moe] FAIL p11lo-moe-x6r3-qwen3-l_ioi rc=1 (see logs/relp_p11_moe_jobs.log)
2026-12-14T06:27:21Z [p11-moe] FIXED X6 non-SVA wrapper (scripts/relp_p11_moe_x6.py: my kr_hold returned a 'budgets' key that clashed with run3's own done(budgets=...); renamed to x6_budgets; run3 untouched). The computation had finished (interventions written); only the final run_meta failed. Later x6r3 jobs start with the fixed file (the next one, mixtral l_ioi, is the check); the two Qwen3 cells (l_ioi failed, e3_e2a running on the old file) are re-run by scripts/relp_p11_moe_chain3.sh (p11lo-moe-x6r3b-*), launched after chain2's X6 stage.
2026-12-14T06:34:46Z [p11-moe] FAIL p11lo-moe-x6r3-mixtral-l_ioi rc=1 (see logs/relp_p11_moe_jobs.log)
2026-12-14T06:35:25Z [p11-moe] X6 non-SVA: Mixtral l_ioi ran out of GPU memory (all 21 masks x 3 routing variants in one pass); masks are now evaluated in passes sized from a memory budget (Mixtral --gb 3 --bucket-batch 2). chain3 (scripts/relp_p11_moe_chain3.sh) re-runs the failed cells; the fixed key clash verified by qwen3/e3_e2a (rc 0, complete).
2026-12-14T06:39:11Z [p11-moe] X6 Mixtral memory: chain3 stopped (its running qwen3/l_ioi re-run continues); scripts/relp_p11_moe_chain4.sh re-runs every incomplete x6 run3 cell after chain2's X6 stage, Mixtral with Phase 10 X1's memory profile (--gb 7 -> 4 masks x 3 routing variants per pass = X1's 12 (mask, baseline) pairs per pass at --kr-gb 7; --bucket-batch 4).
2026-12-14T06:50:16Z [p11-moe] FAIL p11lo-moe-x6r3-mixtral-e3_e2a rc=143 (see logs/relp_p11_moe_jobs.log)
2026-12-14T06:50:19Z [p11-moe] stopped my own slow Mixtral e3_e2a X6 run (2 masks per pass x 4 lockstep passes, ~1 h; chain2 will log it as FAIL); chain4 replaced by scripts/relp_p11_moe_chain5.sh: Mixtral cells with Phase 10 X1's profile (--gb 7, all length buckets per pass; X1 took 36 min on e3_e2a).
2026-12-14T06:56:36Z [p11-moe] chain2: X6 other tasks done
2026-12-14T07:06:28Z [p11-moe] FAIL p11lo-moe-rs-qwen3 rc=1 (see logs/relp_p11_moe_jobs.log)
2026-12-14T07:06:46Z [p11-moe] A4 route-swap jobs failed at once (command missing from the script's dispatch table; fixed); re-run by scripts/relp_p11_moe_chain6.sh after chain2's route-swap stage. Mixtral l_ioi X6 re-run complete (Phase 10 X1 memory profile works).
2026-12-14T07:17:47Z [p11-moe] chain5 (X6 non-SVA re-runs) ended
2026-12-14T07:20:55Z [p11-moe] route swap fixed and running: p11lo-moe-rs-mixtral works (simple, nounpp done); the failed rs-qwen3 is re-run by chain6 after chain2's route-swap stage.
2026-12-14T07:32:16Z [p11-moe] chain2: A4 route swap done
2026-12-14T07:46:09Z [p11-moe] chain6 (A4 route swap) ended
2026-12-14T08:28:27Z [p11-moe] chain2: A4 freeze done; chain2 ended, failures: 4
2026-12-14T08:28:27Z [p11-moe] chain: chain ended, failures: 0
2026-12-14T08:31:57Z [p11-moe] RESULT X3: LLaMA-MoE's early-site coalition is inherited from the dense parent, not created by the cut: partition recovered exactly (bijection, gate cos 0.99); the parent's layer-0 MLP split into the same 8 groups is a threshold game (singles 0.21-0.50 of v(N), order-2 dividends +1.3/+1.8, higher orders -0.8/-1.0); top-2 experts reproduce the parent's structure over the same neuron groups (singles 0.62 vs 0.61, order-2 +0.73 vs +0.74, >=3 -0.34 vs -0.35); the always-on residual MLP of the top-1+residual model re-concentrates it (5.5 logits alone vs 1.2 for the same neurons in the parent). GPU 0.2 h.
2026-12-14T08:31:57Z [p11-moe] RESULT X4: dense layer-0 MLPs (Qwen3-4B, Llama-3.1-8B, Mistral-7B) are threshold coalitions of tens of neurons: best single neuron <= 2 % of D; 16 / 32 IG-ranked neurons restore 0.55-0.67 / 0.83-0.85 of the MLP (Mistral 128 / 256 for 50 / 80 %, with opposing neurons); ranking by single-neuron patches fails (Qwen3-4B top-32: 0.07). GPU 0.4 h.
2026-12-14T08:31:57Z [p11-moe] RESULT X6: holding routing at the unablated run changes keep / remove by <= 0.13 (Qwen3 / Mixtral SVA keep +0.05-0.13 at K 5-20; OLMoE: holding lowers keep, re-routing repairs); small-circuit faithfulness collapse is not a routing effect; held routing favours RelP / exact sets over IG on SVA keep (Qwen3 K=20 order flips); sets matter, weights not. RouteHold bit-exact. GPU ~1.5 h incl. re-runs.
2026-12-14T08:31:57Z [p11-moe] RESULT X8: routing-only corpus pass (5 MoEs x 3,000 windows, ids + probabilities); GPU 0.1 h.
2026-12-14T08:31:57Z [p11-moe] RESULT A3: pair statistics do not predict causal pair interactions (|rho| <= 0.1 in Qwen3 / OLMoE / LLaMA-MoE expert pairs; top-2 Mixtrals: only |interaction|, negatively, with task co-routing / joint label information); cross-layer co-routing strong except Mixtral (max NMI 0.17-0.36 vs 0.01-0.05); Qwen3 L2E115 routed iff the noun is plural (1 bit); observational vs causal synergy disagree.
2026-12-14T08:31:57Z [p11-moe] RESULT A4: routing channel tracks how much later routing ENCODES the label (Pearson 0.93 on 20 SVA cells) and route-swap rescue (Spearman 0.78, 28 cells), not just twin flips; routing decisions alone restore <= 0.27 even in Qwen3 (channel = content x routing AND); 8 new freeze cells (LLaMA-MoE none, Qwen3 l_ant/l_prop 0.49/0.81, Mixtral l_ioi/l_prop 0.06/0.34); GPU 1.0 h.
2026-12-14T08:31:57Z [p11-moe] DONE all items (X3, X4, X6, X8, A3, A4); section results/sections/relp_moe_p11_moe.md; tables results/tables/relp_moe_p11_moe_{pairs,channel,x3x4,x6}.md; GPU 2.7 h; nothing committed
2026-12-14T09:02:48Z [p11-tests] X9b neuron-level RelP-cf done (24 task cells; failures so far: 0)
2026-12-14T09:03:28Z [p11-tests] X9 chain DONE (keep_cf 41 task cells, neuron-level RelP-cf 24 task cells; 0 failures)
2026-12-14T16:59Z [relp-p11] PHASE 11 COMPLETE: all GPU work done 09:03Z (11.5 GPU-h); X9b neuron-level paragraph written by the coordinator (p11-tests session ended first); synthesis results/sections/relp_moe_p11.md, Chinese summary docs/relp_moe_phase11_summary.md; not committed.
2026-12-14T17:28Z [relp-p11] Phase 11 committed and pushed as ca9fd21 (216 MB; regenerable tensors / routes / aliases gitignored).
