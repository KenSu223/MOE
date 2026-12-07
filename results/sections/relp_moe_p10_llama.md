# Phase 10 X5: Llama-3.1-8B, the RelP paper's model

Agent p10-llama, 2026-11-23/24. User request (2026-11-23): run the RelP paper's main model, Llama-3.1-8B (base), and check whether
the paper's results reproduce. Two parts: (1) our SVA pipeline (Phases 7-9) on Llama-3.1-8B; (2) the authors' own code on their own
model, as released and with the two defects of `docs/relp_transluce_check.md` fixed, on their pairs and on ours.
Tables: `results/tables/relp_moe_p10_llama_ours.md` (part 1), `results/tables/relp_moe_p10_llama_xcheck.md` (part 2).

Model: `meta-llama/Llama-3.1-8B` served from `NousResearch/Meta-Llama-3.1-8B@1f47e50` (file-identical; plan 11.2). bf16 throughout.

**Status 2026-11-24 09:01Z: complete.**
- Part 1: chain `scripts/relp_p10_llama_chain.sh`, 54 jobs, 1.26 GPU-h, 0 failures.
- Part 2: `scripts/relp_p10_llama_xcheck_chain.sh`, stopped and replaced by the bundled `..._chain2.sh` because of queue contention.
  12 queue jobs, 1.71 GPU-h, 0 failures after one fix (section 4.1).
- Short answers (section 4.4):
  - The paper's SVA claims reproduce on its own model with its own code, as released and with both fixes.
  - The missing causal mask barely moves the RelP curves on Llama.
  - The corrected IG over the activations ties RelP from ~200-500 neurons on and trails it at 50-100. So "RelP outperforms IG" holds
    on Llama, narrowly. On Qwen3-4B the corrected IG won.

## 1. Engine and verification

- **Engine**: `scripts/relp_p10_llama_engine.py`. `LlamaStreamRelP` / `LlamaRuleRelP` subclass the dense engine of Phase 9
  (`moetrace/relp_dense_stream.py`, MLP = one expert of weight 1). Llama's checkpoint keys and layer layout are Mistral's: no q / k
  norm, no biases, GQA 32 / 8 heads, untied head. RoPE comes from transformers' own `LlamaRotaryEmbedding` with `rope_type`
  "llama3" (factor 8, low / high frequency factors 1 / 4, original context 8192), so the frequency scaling is transformers' own.
  No sliding window. Guards cover other rope types, `pretraining_tp` != 1, biases and non-SiLU activations.
- **Deviation from the brief: the dense module was not edited.** Every dense verification stores sha256(`relp_dense_stream.py`)
  in its identity. Any byte change there would make every Phase-9 dense verification stale for the Phase-10 agents that re-use
  Qwen3-4B / Mistral-7B (X1 / X2 / X6). The Llama classes therefore live in their own module. A Llama verification is bound to both
  files (`dense_engine_sha256` + `llama_engine_sha256`).
  The runner adapter is `python scripts/relp_p10_llama_engine.py --runner <runner> ...`. It is `scripts/relp_dense_verify.py` plus Llama
  dispatch, and Qwen3 / Mistral / MoE checkpoints get exactly the old classes.
  Merging the module later is a few lines (see the module docstring), followed by re-verifying the dense models.
- **Tests** (`tests/test_relp_dense_stream.py`): "llama" was added to every parametrised dense test. The tiny Llama checkpoint has
  llama3 scaling with `original_max_position_embeddings` = 16, so the rotary frequencies fall in all three llama3 regimes. The tests
  cover the bit-exact forward vs the HF model (bf16 / fp32), RelP / gradient / rule variants / path scores vs autograd, patch tools,
  `evaluate_roles`, lockstep, the gate probe and the CLI through the adapter. Two new tests cover the RoPE tables (= transformers'
  llama3 tables; the forward differs without scaling) and the construction guards, dispatch and identity. Result: 43 / 43 pass, all
  existing tests unchanged.
- **Verification on the real model** (protocol gate, `results/relp_sva_moe/llama31_8b/paper/<task>/verify`): passed on all four tasks,
  with 1,444 checks per task. The 1,170 checks against native transformers `LlamaDecoderLayer` (same batch) all have max |diff| = 0:
  the forward is bit-exact.
- **Manifests**: `data/relp_sva/llama31_8b_paper_v1` (lock entry `llama31_8b` in `data/relp_sva/models.lock.json`, tokenizer
  sha256 from the snapshot). The tokenizer's default adds `<|begin_of_text|>` (BOS), and so does the authors' data loading
  (`model.tokenizer(prefix)`), so BOS is kept. It is marked special and excluded from scoring (pool `non_special`). Each task has
  300 / 40 / 40 / 40 rows (discovery / calibration / validation / test). Token lengths with BOS: simple 3, nounpp 6, rc 7, within_rc 6.
- Download fix: the snapshot lacked its json files (the download script's `--include` list was parsed as file names). The six
  json files (9.2 MB) were fetched at the pinned revision, and their git blob ids match the repository tree (PROGRESS 22:53Z).

## 2. Our pipeline on Llama-3.1-8B (Phases 7-9 SVA stages; 54 GPU jobs, 1.26 GPU-h, 0 failures; chain 23:06-03:16Z)

Stages per task, as in Phase-9 chain F for the dense models:
- verify;
- RelP scores (zero / mean baselines) with protocol validation / test;
- endpoint B;
- exhaustive grid (`patch_full`), noise repeats, probe, rule variants;
- input paths (8 steps, both sum forms);
- the Phase-9 held-out add-back (four interventions × every ranking);
- the Phase-8 single-neuron patches (`p8_neuron`).

Chain: `scripts/relp_p10_llama_chain.sh`. Numbers are held-out (validation + test, 80 pairs), means of the 4 tasks, in the format of
`results/tables/relp_moe_p9_cmp.md`. The two Phase-9 dense models are recomputed from their own files, and the values equal that table.

| test, K | Exact | RelP | Grad | RelP 8-step | Grad 8-step | IG inputs std | IG inputs path | Lu |
|---|---|---|---|---|---|---|---|---|
| rescue, 5 | 0.978 | 0.669 | 0.665 | 0.980 | 0.974 | **0.987** | 0.974 | 0.814 |
| rescue, 20 | 0.996 | 0.994 | 0.985 | 0.995 | 0.995 | 0.997 | 0.995 | 0.902 |
| faithfulness (keep), 20 | 0.478 | 0.430 | 0.253 | **0.649** | 0.627 | 0.624 | 0.627 | 0.224 |
| faithfulness (keep), 50 | 1.063 | 1.095 | 1.051 | 1.115 | 1.104 | 1.071 | 1.104 | |
| completeness (remove), 20 (lower = better) | 0.028 | 0.025 | 0.049 | 0.016 | 0.018 | **0.014** | 0.018 | 0.126 |

Units are whole MLPs at one (layer, position). RelP = endpoint B, one point. Mean baseline = calibration clean mean.

Reading:
- **Llama behaves like the other two dense models (Qwen3-4B, Mistral-7B).** The decision has two sites:
  - The changed word at layer 0. The exact top-1 unit in 4 / 4 tasks is the layer-0 MLP at the subject token, worth 5.7-9.0 logits
    (the paired difference is 6.3-9.5).
  - The final token in the last 3-4 layers. L31 / L30 / L29 rank first under RelP in every task.
- **RelP (one point) under-ranks the early site.** Its best early unit is at median rank 11.5, against rank 1 for exact patching,
  the 8-step gradient path and IG over the inputs. Its summed layer-0-2 score is 0.08 of the exact whole-layer effect; IG over the
  inputs scores 0.94 (standard form) to 1.42 (path-integral form).
- **That is why RelP loses at K = 5** on rescue: 0.67 vs 0.98-0.99 for exact patching and IG.
- **From K = 20 every method is within 0.01** on rescue.
- **Under the RelP paper's mean-ablation tests the path methods win:**
  - faithfulness at K = 20: RelP 8-step 0.65, IG 0.62-0.63, one-point RelP 0.43, plain gradient 0.25;
  - completeness at K = 20: 0.014-0.018 vs RelP 0.025.

  This is the Phase-9 pattern for the dense models. The ordering on Llama equals Mistral-7B's (Qwen3-4B: RelP 8-step 0.82, IG 0.75-0.78,
  RelP 0.61).
- **Cost** (seconds per task, 300 pairs): one-point RelP / gradient 26 s, 8-step paths 87 s, exhaustive patching 91 s. These are
  about the Mistral-7B numbers.
- **Single neurons** (`p8_neuron`, 300 discovery pairs, denoise): RelP's top 1,000 neurons vs exact single-neuron patches give
  Pearson 0.976-0.981 and slope 1.05-1.19. Without the half rule the slope is 0.25-0.46 (scores 2-4× too large); with the true
  gradient it is 1.03-1.07 (Pearson 0.986-0.995). 88-95 % of the top 1,000 are above the 95th percentile of matched random neurons.
  Inside the top unit (L31 final MLP) the summed single-neuron effects equal the whole-MLP patch: 3.07 vs 3.30 logits for simple,
  and alike for the other tasks.
- **The RelP paper's own test on our protocol** (neuron level, test split, mean baseline, RelP endpoint A):
  - keep (faithfulness) 0.23 / 0.76 / 1.07 / 1.39 at K = 50 / 100 / 200 / 500;
  - remove (completeness) 0.22 / 0.09 / 0.04 / 0.02.
  - So ~100-200 neurons suffice, as the paper says (section 3).
  - Under a ZERO baseline Llama is different from Qwen3-4B / Mistral-7B. Keep stays at ≈ 0 (−0.03 to 0) and remove turns negative
    (to −0.16) from K = 100: removing the top neurons to zero overshoots the zero-ablated model. The zero baseline is not the paper's
    and is shown only for completeness.

## 3. What the paper states about SVA on Llama-3.1-8B

Source: arXiv 2601.22594v2 (HTML, 11 Jun 2026), read 2026-11-24 by a web-fetch sub-agent. Quotes are verbatim. The main text and
Appendices A, B, G and the start of H were read verbatim; Appendices C-F only as a summary. The curves themselves are images, so no
per-K values can be read off them.

| claim | where | quote / content |
|---|---|---|
| circuit size | abstract | "a circuit of ≈10^2 MLP neurons is enough to control model behaviour" (SVA, Marks et al. 2025) |
| RelP, MLP activations, paired | section 5.2, Figure 2 | "For MLP activations, performance reaches near-perfect faithfulness and completeness with only ∼200 neurons." |
| RelP vs IG | section 5.2 | "RelP outperforms IG in almost all settings." "IG is computed with 10 backward passes in our setup, while RelP requires only one backward pass." |
| MLP activations vs outputs | section 5.1, Figure 1 (IG) | MLP activations give "significantly smaller circuits than MLP outputs (by a factor of 100×)" |
| IG variant | section 4 | "IG-activations, proposed in Marks et al. (2025)", interpolating each node's activation; no reason given; 10 steps (section 5.2) |
| data | section 4 | "a training set of 300 pairs of original and counterfactual inputs and evaluate on 40 held-out pairs"; tasks simple, rc, within_rc, nounpp |
| tests | section 3.2, Eqs. 3-4 | faithfulness = E[m(C) − m(∅)] / E[m(M) − m(∅)], completeness = E[m(C̄) − m(∅)] / E[m(M) − m(∅)], mean ablation over a dataset; "A perfect circuit thus has faithfulness 1 and completeness 0." |
| circuit size axis | section 4 | "we vary the size of the circuit by varying the attribution score threshold"; plotted against k (number of nodes); scale not stated |
| software / hardware | - | not stated (code: github.com/TransluceAI/circuits); transformers / nnsight versions only in the repository's uv.lock (4.57.3 / 0.3.7) |

So the testable claims are three:
- (a) ~200 RelP-selected MLP-activation neurons give near-perfect faithfulness (≈ 1) and completeness (≈ 0);
- (b) ~10^2 neurons suffice;
- (c) RelP beats IG over the activations "in almost all settings" at the neuron level.

## 4. Reproduction with the authors' code (paper vs released vs fixed)

### 4.1 Setup

The authors' `scripts/train.py` and `scripts/eval.py` (TransluceAI/circuits @ 2d215d4) run unchanged in their locked environment
(torch 2.9.0, transformers 4.57.3, nnsight 0.3.7). They are launched exactly as `scripts/fc_evals/pair_combined.sh` runs them
(`--config sweep/fc_evaluation/sva_pair.yaml --method nap --num_train_examples 300 --model meta-llama/Llama-3.1-8B`). Their pipeline uses:
- its own pair selection (seed 12, shortest token length; 300 train / 40 test per task). These pairs share only 19-102 of 300 with
  our discovery rows;
- its own mean ablation (the mean over the patch inputs of the 40 test pairs);
- its own thresholds (0 and logspace(-6, 0, 30)).

Driver: `scripts/relp_p10_llama_xcheck.py`, with chains `scripts/relp_p10_llama_xcheck_chain{,2}.sh` and `..._steps.sh`.

The adaptations do not change any computed number:
- the repository id resolves to the local snapshot through a symlink cache alias;
- a stub for their `env_util` package (it wants a `.env` file with API keys);
- an offline answer to transformers 4.57's online `model_info` call;
- parameters frozen to save memory (16 GB of parameter gradients would not fit on 24 GB).

**A third defect in the release:** their `eval.py` cannot read the `train.pt` that their `train.py` just wrote. Under their own locked
torch 2.9.0, `torch.load` defaults to `weights_only=True`, and the file holds pickled `SparseAct` objects. I fixed this with torch's
documented override, `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (environment only; it cost one failed eval).

Variants:
- **RelP released**: their replacement model under transformers 4.57.3, which has no causal mask (`docs/relp_transluce_check.md` 2b).
- **RelP fixed**: the same with the mask restored.
- **IG released**: their "IG baseline (MLP acts)", 10 alphas in 10 `tracer.invoke` blocks. Under nnsight 0.3.7 the interpolation is
  not applied, so it is the plain gradient (2d.1).
- **IG fixed**: their formula with the interpolation applied, all alphas stacked as one batch of one trace. This equals the per-alpha
  traces of the Qwen3-4B cross-check within bf16 batch-shape noise (relative L2 0.03 / 0.009 / 0.0008 at layers 0 / 15 / 31,
  `selftest_igfixed_simple.json`). Without the fix the layer-0 sum is 13× smaller.

The SAE baseline and the RelP + IG variants were not run (decision 2026-11-24). Table: `results/tables/relp_moe_p10_llama_xcheck.md`.

### 4.2 Their pipeline on their pairs (mean of 4 tasks; F = faithfulness, C = completeness, at K neurons, linear in log K)

| variant | F@50 | F@100 | F@200 | F@500 | C@10 | C@50 | C@100 | C@200 | K(F≥0.8) per task | K(C≤0.1) per task |
|---|---|---|---|---|---|---|---|---|---|---|
| paper (RelP, Fig. 2) | – | – | "near-perfect" at "∼200" | – | – | – | – | – | "≈10^2" | – |
| RelP fixed | 0.25 | 0.76 | 1.17 | 1.47 | 0.63 | 0.26 | 0.12 | 0.04 | 183 / 154 / 157 / 120 | 113 / 250 / 157 / 81 |
| RelP released | 0.33 | 0.77 | 1.07 | 1.36 | 0.66 | 0.28 | 0.13 | 0.05 | 178 / 134 / 113 / 150 | 112 / 214 / 200 / 99 |
| IG fixed | 0.17 | 0.67 | 1.11 | 1.44 | 0.67 | 0.28 | 0.12 | 0.04 | 164 / 127 / 135 / 111 | 104 / 203 / 135 / 73 |
| IG released (= gradient) | −0.01 | 0.06 | 0.77 | 1.42 | 0.62 | 0.29 | 0.17 | 0.07 | 297 / 224 / 260 / 199 | 116 / 224 / 260 / 121 |

Per-task order: simple / nounpp / rc / within_rc. K(F ≥ 0.8) is the first point on their threshold grid from which F stays ≥ 0.8.
The grid is coarse (e.g. 113 → 183 neurons), so per-task K values can invert small differences in F.

Faithfulness above 1 at large K is a property of mean ablation, and the paper's curves show it too. fm = 2.7-4.9 logits.

### 4.3 Their code on our pairs, our protocol on the same pairs

**Node scores** (300 discovery rows):
- Their RelP with the mask restored equals our protocol RelP: Pearson 1.000, slope 1.000-1.002, top-100 overlap 0.98-1.00, same top-1
  neuron in 4 / 4 tasks. Their bf16 forward differs from our engine by at most 0.06-0.13 logits.
- RelP as released: Pearson 0.83-0.97, slope 0.50-0.80, top-100 overlap 0.79-0.91. Its forward margins are off by up to 1.5-3.6 logits.
- IG fixed: Pearson 0.58-0.66 with RelP. Its top-1 is a layer-0 neuron at the subject (n1015) in 4 / 4 tasks, and 15-20 % of its top 200
  lie in layers 0-2 (RelP 3-5.5 %).

**Their eval on our 40 test pairs** (mean of 4 tasks):

| | F at K = 50 / 100 / 200 / 500 | C at K = 50 / 100 / 200 / 500 |
|---|---|---|
| their RelP, mask restored | 0.17 / 0.74 / 1.05 / 1.37 | 0.22 / 0.09 / 0.05 / 0.03 |
| our protocol (calibration clean mean) | 0.23 / 0.76 / 1.07 / 1.39 | 0.22 / 0.09 / 0.04 / 0.02 |
| their RelP as released | 0.15 / 0.76 / 1.02 / 1.25 | – |
| their IG fixed | 0.12 / 0.62 / 1.04 / 1.34 | 0.22 / 0.09 / 0.04 / 0.02 |

Their mean baseline vs ours moves F by ≤ 0.06 on the means.

### 4.4 Answers

1. **Does the paper's result reproduce? Yes, with either code version.** On the paper's model, with its code, data selection and tests,
   RelP over MLP-activation neurons reaches faithfulness 1.01-1.32 and completeness ≤ 0.07 at 200 neurons in every task. Faithfulness
   ≥ 0.8 holds from 120-183 neurons (fixed) or 113-178 (released). This is the paper's "near-perfect faithfulness and completeness with
   only ∼200 neurons" and "≈10^2 MLP neurons". Our own protocol and engine give the same curves on our pairs (part 1, section 2).
2. **Does the corrected IG over the activations still lose to RelP on Llama? Barely, and only at 50-100 neurons.** Corrected IG trails
   RelP by:
   - 0.08 / 0.09 / 0.06 faithfulness at K = 50 / 100 / 200 on their pairs, and 0.05 / 0.12 / 0.01 on ours;
   - completeness at K = 10: worse, 0.67 vs 0.63;
   - from K = 500: a tie;
   - completeness at K = 100-200: equal (0.12 / 0.04).

   As released, "IG" is the plain gradient, and that loses clearly (F@100 0.06 vs 0.76; K(F ≥ 0.8) 199-297 vs 120-183). So the
   paper's "RelP outperforms IG" reproduces in their released environment largely through the defect. With the interpolation applied
   the gap on Llama shrinks to a small, consistent RelP lead below ~200 neurons.

   This differs from Qwen3-4B, where the corrected IG beat RelP at K = 50 / 100 / 200 (0.26 / 0.53 / 0.98 vs 0.07 / 0.14 / 0.69). The
   claim is model-dependent and should not be stated without the version and the model.
3. **Does the missing causal mask change the RelP curves? Hardly, on Llama.**
   - The node scores change: Pearson 0.83-0.97 with the fixed ones, slope 0.49-0.80, top-1 neuron changed in 2 / 4 tasks.
   - The curves move by ≤ 0.1 in F on the means: 0.33 / 0.77 / 1.07 / 1.36 vs 0.25 / 0.76 / 1.17 / 1.47 at K = 50 / 100 / 200 / 500;
     C 0.05 vs 0.04 at 200.
   - The ~200-neuron conclusion is unchanged.
   - The effect is smaller than on Qwen3-4B (Pearson 0.63-0.80 there, F@500 1.08 vs 1.35). A plausible reason, not tested: the
     selection is dominated by a few late final-token neurons whose ranking survives the wrong attention.

### 4.5 Caveats

- The paper's curves are images, so the comparison with the paper rests on its stated numbers (~200, ≈10^2, "RelP outperforms IG").
- Which transformers / nnsight versions produced the published figures is not stated. Only the repository's lock file names them,
  so whether the published curves carry the two defects cannot be decided.
- One run per variant: no seeds are involved, but bf16 nondeterminism between batch shapes is about 0.01 in F.
