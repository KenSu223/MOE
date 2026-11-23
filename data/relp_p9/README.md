# Phase 9 step-4 manifests (agent p9-data)

Stage-3 manifests (format of `scripts/relp_moe_p8_prepare.py`) for ten Phase-3 / Phase-6 paired-prompt tasks. Built by
`scripts/relp_moe_p9_prepare.py` (CPU, except the OLMoE scan). Use with
`scripts/relp_moe_p8_run3.py <command> --manifest-dir data/relp_p9/<model>_<task>_v1 --task <task> ...`.

- Tasks (= Phase-6 cell names): `l_ioi`, `l_bind`, `l_ant`, `l_prop`, `l_ind`, `e3_e2a`, `e3_a2e`, `e1_e2a`, `e1_a2e`, `e3p3_a2e`.
- Models: `qwen3` (Qwen3-30B-A3B-Base), `mixtral` (Mixtral-8x7B, `<s>` kept), `olmoe` (OLMoE-1B-7B-0125), `qwen3_4b` and
  `mistral7b` (dense; `<s>` kept for Mistral).
- Tests: `tests/test_relp_moe_p9_prepare.py` (row contract as run3 reads it, both directions, disjoint groups, verify-gate
  calibration rows, tokenizer pins of the MoE models).

## Row schema

As stage 3: `input_ids` (clean), `reference_ids` (corrupted, same length), `target_id`, `foil_id`, `special_tokens_mask`,
`changed_positions` (positions where the ids differ = the Phase-6 / Phase-3 `str_pos`; one token in every row),
`subject_positions` (= `changed_positions`), `roles` = {`subject`: last changed token, `final`: last token}, `row_id`
(`<task>:<pair_id>:A>B` or `B>A`), `group_id`, `clean_prefix` / `patch_prefix`, `clean_answer` / `patch_answer`, `case` (stratum:
IOI template type, `o1` / `o2` order, `t0`-`t2` antonym template, property relation, WinoGrande `names|objects` + order).
Extra metadata: `task`, `pair_id`, `pair_idx`, `direction` (0 = A clean), `order`, `split_phase6` (the item's fixed Phase-6 split),
`scan_margin_clean` (logit(target) - logit(foil) on the clean prompt) and `scan_margin_reference` (the same on the reference prompt,
<= -1 by construction) from the Phase-3 / Phase-6 competence scans (OLMoE: our scan). Note: two-hop's `scan_margin_patch` is the
reference city's own margin, a different quantity.

Both directions of every pair are rows (B > A exchanges clean / reference and target / foil).

## Splits

- discovery = the case set's discovery pairs (`data/dial/case_sets_<cell>_<proto>.json`, Phase-3 IOI `data/ioi/case_sets_s2io.json`).
- held-out = the case set's validation pairs: groups shuffled with `random.Random(12)`; calibration = the first groups until
  >= min(15, max(2, held-out pairs // 4)) pairs AND 4 rows of one length (run3's verify gate); the rest halved into validation /
  test by group (stage-3 semantics). Calibration starts with 4 rows of its modal length.
- Discovery and held-out rows are ordered by a seed-12 shuffle of the pairs (both directions adjacent), so run3's `noise` /
  `freeze` (first 40 / 100 discovery rows) see a random subset rather than one relation or template.

## Funnel (task x model)

"source pool pairs" / "margin pairs" = Phase-6 registry `n_pool` / `n_margin` (pairs scanned / passing margin >= 1 both directions;
Phase-3 IOI: 1,600 items, 1,590 passing in both Qwen3 and Mixtral); OLMoE: Qwen3 pool re-tokenised, structurally valid, margin
pairs in our scan. "case set d / v pairs" = Phase-6 split sizes (OLMoE: our case set). Rows d / c / v / t = discovery /
calibration / validation / test rows (2 per pair); groups = items.

| task | model | source pool pairs | margin pairs | case set d / v pairs | split used | rows d / c / v / t | groups d / c / v / t |
|---|---|---|---|---|---|---|---|
| l_ioi | qwen3 | Phase-3 IOI 1600 | 1590 (both models) | 128 / 128 | case set | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| l_ioi | mixtral | Phase-3 IOI 1600 | 1590 (both models) | 128 / 128 | case set | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| l_ioi | olmoe | 1600 (structural ok 1600) | 1570 | 128 / 128 | case set | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| l_ioi | qwen3_4b | 1600 | 1599 | 128 / 128 | case set; dense tokenizer check pending | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| l_ioi | mistral7b | 1600 | 1598 | 128 / 128 | case set; dense tokenizer check pending | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| l_bind | qwen3 | 3200 | 781 | 128 / 128 | case set | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| l_bind | mixtral | 3200 | 1621 | 128 / 128 | case set | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| l_bind | olmoe | 3200 (structural ok 3200) | 842 | 120 / 128 | case set | 240 / 32 / 112 / 112 | 60 / 8 / 28 / 28 |
| l_bind | qwen3_4b | 3200 | 1113 | 128 / 128 | case set; dense tokenizer check pending | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| l_bind | mistral7b | 3200 | 885 | 128 / 128 | case set; dense tokenizer check pending | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| l_ant | qwen3 | 630 | 550 | 126 / 126 | case set | 252 / 30 / 108 / 114 | 42 / 5 / 18 / 19 |
| l_ant | mixtral | 537 | 497 | 126 / 126 | case set | 252 / 30 / 108 / 114 | 42 / 5 / 18 / 19 |
| l_ant | olmoe | 630 (structural ok 618) | 561 | 126 / 126 | case set | 252 / 30 / 108 / 114 | 42 / 5 / 18 / 19 |
| l_ant | qwen3_4b | 630 | 570 | 126 / 126 | case set; dense tokenizer check pending | 252 / 30 / 108 / 114 | 42 / 5 / 18 / 19 |
| l_ant | mistral7b | 537 | 491 | 126 / 126 | case set; dense tokenizer check pending | 252 / 30 / 108 / 114 | 42 / 5 / 18 / 19 |
| l_prop | qwen3 | 845 | 693 | 128 / 127 | case set | 256 / 30 / 110 / 114 | 114 / 14 / 47 / 47 |
| l_prop | mixtral | 382 | 312 | 122 / 128 | case set | 244 / 30 / 106 / 120 | 95 / 14 / 46 / 47 |
| l_prop | olmoe | 845 (structural ok 582) | 437 | 128 / 128 | case set | 256 / 30 / 116 / 110 | 110 / 13 / 50 / 50 |
| l_prop | qwen3_4b | 845 | 639 | 128 / 128 | case set; dense tokenizer check pending | 256 / 30 / 110 / 116 | 115 / 13 / 50 / 50 |
| l_prop | mistral7b | 382 | 302 | 123 / 128 | case set; dense tokenizer check pending | 246 / 30 / 114 / 112 | 97 / 13 / 46 / 46 |
| l_ind | qwen3 | 1600 | 194 | 66 / 66 | fixed Phase-6 split (pooled cell) | 72 / 16 / 20 / 24 | 18 / 4 / 5 / 6 |
| l_ind | mixtral | 1600 | 586 | 128 / 128 | case set | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| l_ind | olmoe | 1600 (structural ok 1468) | 226 | 42 / 32 | case set | 84 / 16 / 24 / 24 | 21 / 4 / 6 / 6 |
| l_ind | qwen3_4b | 1600 | 507 | 124 / 128 | case set; dense tokenizer check pending | 248 / 32 / 112 / 112 | 62 / 8 / 28 / 28 |
| l_ind | mistral7b | 1600 | 599 | 128 / 128 | case set; dense tokenizer check pending | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| e3_e2a | qwen3 | 648 | 636 | 128 / 128 | case set | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| e3_e2a | mixtral | 630 | 627 | 128 / 128 | case set | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| e3_e2a | olmoe | 648 (structural ok 641) | 518 | 122 / 120 | case set | 244 / 30 / 104 / 106 | 122 / 15 / 52 / 53 |
| e3_e2a | qwen3_4b | 1848 | 869 | 128 / 128 | case set; dense tokenizer check pending | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| e3_e2a | mistral7b | 1636 | 765 | 128 / 128 | case set; dense tokenizer check pending | 256 / 30 / 112 / 114 | 128 / 15 / 56 / 57 |
| e3_a2e | qwen3 | 1843 | 353 | 74 / 84 | case set | 148 / 30 / 68 / 70 | 74 / 15 / 34 / 35 |
| e3_a2e | mixtral | 1642 | 263 | 113 / 113 | fixed Phase-6 split (pooled cell) | 126 / 24 / 38 / 38 | 63 / 12 / 19 / 19 |
| e3_a2e | olmoe | 1843 (structural ok 1597) | 34 | 6 / 5 | SKIP: OLMoE insufficient: 11 pairs in discovery + validation < 64 (Phase-6 rule) | - | - |
| e3_a2e | qwen3_4b | 1843 | 426 | 90 / 78 | case set; dense tokenizer check pending | 180 / 30 / 62 / 64 | 90 / 15 / 31 / 32 |
| e3_a2e | mistral7b | 1642 | 258 | 111 / 111 | fixed Phase-6 split (pooled cell); dense tokenizer check pending | 136 / 20 / 32 / 34 | 68 / 10 / 16 / 17 |
| e1_e2a | qwen3 | 3578 | 2048 | 128 / 128 | case set | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| e1_e2a | mixtral | 3144 | 457 | 80 / 80 | fixed Phase-6 split (pooled cell) | 80 / 20 / 28 / 32 | 20 / 5 / 7 / 8 |
| e1_e2a | olmoe | 3578 (structural ok 3094) | 598 | 86 / 70 | case set | 172 / 32 / 52 / 56 | 43 / 8 / 13 / 14 |
| e1_e2a | qwen3_4b | 3578 | 1166 | 110 / 128 | case set; dense tokenizer check pending | 220 / 32 / 112 / 112 | 55 / 8 / 28 / 28 |
| e1_e2a | mistral7b | 3144 | 283 | 18 / 16 | SKIP: registry e1_e2a/mistral7b_bos: behaviour_only=True, insufficient=True (split sizes {'discovery': 18, 'validation': 16}) | - | - |
| e1_a2e | qwen3 | 1178 | 1116 | 128 / 128 | case set | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| e1_a2e | mixtral | 3172 | 791 | 106 / 90 | case set | 212 / 32 / 72 / 76 | 53 / 8 / 18 / 19 |
| e1_a2e | olmoe | 1178 (structural ok 1166) | 177 | 14 / 8 | SKIP: OLMoE insufficient: 22 pairs in discovery + validation < 64 (Phase-6 rule) | - | - |
| e1_a2e | qwen3_4b | 1178 | 1118 | 128 / 128 | case set; dense tokenizer check pending | 256 / 32 / 112 / 112 | 64 / 8 / 28 / 28 |
| e1_a2e | mistral7b | 3172 | 527 | 20 / 18 | SKIP: registry e1_a2e/mistral7b_bos: behaviour_only=True, insufficient=True (split sizes {'discovery': 20, 'validation': 18}) | - | - |
| e3p3_a2e | qwen3 | 1824 | 328 | 58 / 70 | case set | 116 / 30 / 54 / 56 | 58 / 15 / 27 / 28 |
| e3p3_a2e | mixtral | 1572 | 322 | 80 / 80 | case set | 160 / 30 / 64 / 66 | 80 / 15 / 32 / 33 |
| e3p3_a2e | olmoe | 1824 (structural ok 1584) | 72 | 11 / 10 | SKIP: OLMoE insufficient: 21 pairs in discovery + validation < 64 (Phase-6 rule) | - | - |
| e3p3_a2e | qwen3_4b | 1824 | 355 | 83 / 76 | case set; dense tokenizer check pending | 166 / 30 / 60 / 62 | 83 / 15 / 30 / 31 |
| e3p3_a2e | mistral7b | 1572 | 252 | 106 / 106 | fixed Phase-6 split (pooled cell); dense tokenizer check pending | 104 / 26 / 40 / 42 | 52 / 13 / 20 / 21 |

## Skips

| model / task | reason |
|---|---|
| mistral7b / e1_e2a | registry `behaviour_only` + `insufficient` (18 / 16 pairs); Phase 6 used `e1_e2a_all` (all association strata, pooled 104) for Mistral instead - not built here (not in the task list) |
| mistral7b / e1_a2e | registry `behaviour_only` + `insufficient` (20 / 18 pairs); `e1_a2e_all` (pooled 94) exists, not built |
| olmoe / e3_a2e | OLMoE fails attribute -> entity: 34 of 1,597 valid pairs pass the margin, 82 % of pairs prefer the same entity in both twins; 11 neutral passing items (< 64 pairs, Phase-6 rule) |
| olmoe / e1_a2e | 177 of 1,166 pairs pass; 31 items pass both orders, 11 association-neutral -> 22 pairs (< 64) |
| olmoe / e3p3_a2e | 72 of 1,584 pairs pass (77 % same-entity preference); 21 neutral pairs (< 64) |

`skips.json` holds the same list (machine-readable).

## OLMoE procedure

1. Source = the Qwen3 pools (`data/dial/pairs_<cell>_qwen3.parquet`, every pair scanned for Qwen3, all association strata; `l_ioi`:
   `data/dial/build/l_ioi_qwen.parquet` = the Phase-3 IOI items with the Phase-6 fixed split). The OLMoE tokenizer is byte-level BPE
   without BOS like Qwen's, so the Qwen-family texts are the natural source.
2. Re-tokenisation with the pinned OLMoE tokenizer through `moetrace.ext14_data.make_pair` (the Phase-6 builder rules R1 / R2:
   single-token answers after both prompts, answer id independent of the prompt, different answers, equal length, exactly one
   differing token, not the final token). Funnel per cell in `olmoe_scan/candidates_meta.json` (`R2_length_mismatch` /
   `R1_answer_multi_token` dominate the losses: l_prop 263 of 845, e1_e2a 484 of 3,578, e3_a2e / e3p3_a2e ~240 of ~1,830).
3. Competence scan (GPU job `relp-p9data-olmoe-scan`, 83 s): streamed engine (`relp_moe_stream.forward_pass`, bf16), final-position
   Delta = logit(trig_a) - logit(trig_b) on both prompts, top-1; margin = Delta_A >= 1 and Delta_B <= -1 (as `scripts/ext14_scan.py`).
   Also the Phase-5 association probes (`data/dial/build/probe_specs_full_qwen.parquet`, re-tokenised; 12,664 prompts for 1,583 keys).
   Outputs `olmoe_scan/scan_pairs.parquet`, `scan_probes.parquet`, `scan_meta.json`.
4. Case sets (`olmoe_scan/case_sets_<cell>.json`, `pairs_<cell>.parquet`): the rules of `scripts/ext14_casesets.py`: an item counts if
   every built pair passes (two-order cells: both orders built and passing); WinoGrande cells keep association-neutral items only, by
   OLMoE's own probes (Stage-2 responding rule: v1 20 %, v2 41 % of trigger probes reach |probe| >= 1 -> both respond); fixed item
   split; cap 128 pairs per split; priority = items in Qwen3's case set first (OLMoE's counterpart, as Phase 6 preferred the
   Stage-1 counterpart), then core-776 / number of WinoGrande cells passed / built in both families / rank; < 64 pairs in discovery +
   validation = insufficient (skipped).

## Assumptions

- `group_id` = the item (Phase-6 unit `src_pair_id`; Phase-3 IOI: `pair_id`), not the single pair: l_bind / l_ind / e1_* have two
  orders per item, l_ant up to three templates, l_prop several pairs per item. Item-level groups keep calibration / validation /
  test (and analyze3's split-half reliability) content-disjoint.
- Phase-6 pooled cells (qwen3 l_ind, mixtral e3_a2e / e1_e2a, mistral7b e3_a2e / e3p3_a2e: discovery = validation in the case set) are
  split by the items' fixed Phase-6 split; these cells are small (validation / test 10-21 pairs each).
- Calibration is 15 pairs where the held-out set has >= 60 pairs, fewer for smaller cells (rule above), rounded up to whole items.
- Dense models: ids are the Phase-6 pair-file ids (built with the family tokenizer); re-derived here with the pinned Qwen3-30B-A3B /
  Mixtral-8x7B tokenizer (Phase 6 found the Qwen3-4B / Mistral-7B vocabularies identical: `data/dial/qa/tokenizer_identity.md`).
  The check against the pinned dense tokenizer (Qwen3-4B-Base@906bfd4b, Mistral-7B-v0.1@27d67f1b) is PENDING until the checkpoints
  are on disk: run `python scripts/relp_moe_p9_prepare.py check-dense --progress` (fills `tokenizer_sha256`, writes the READY lines).
  Until then `tokenizer_sha256` is null and run3's `check_tokenizer_files` fails loudly.
- OLMoE: association strata from OLMoE's probes; `n_pass_dialE` counts the five WinoGrande cells built here (Phase 6: nine).
- Margins in the registry models' rows come from the Phase-3 / Phase-6 scans (old layer-streamed engine, bf16), OLMoE's from the
  streamed RelP engine.
