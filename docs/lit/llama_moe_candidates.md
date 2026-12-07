# MoE counterparts for Llama-3.1-8B: candidates and recommendation

Written 2026-11-23 for the Llama item of the Phase 10 plan (`docs/relp_moe_phase10_plan.md`, section 11). Sources: Hugging Face API
(`/api/models/<id>?blobs=true`: file sizes, LFS sha256, git blob ids, revisions), `config.json` and model cards at the revisions given,
safetensors headers read with HTTP range requests (exact tensor names, shapes, dtypes), the papers and Meta's announcement, and the
`llama4` modelling code of the installed transformers 5.22.2 (`.venv-relp`). Weight-lineage numbers in section 2.1 were measured by
fetching single tensors with range requests and comparing them to the local Llama-3.1-8B snapshot (no model was downloaded in full).

Reference model: `NousResearch/Meta-Llama-3.1-8B` @ `1f47e50c`, which is byte-identical to the gated `meta-llama/Llama-3.1-8B`. It has 32
layers, hidden size 4096, 32 query and 8 KV heads, head_dim 128, a SwiGLU MLP of width 14,336, vocabulary 128,256 (Llama-3 tokenizer, BOS
128000), RMSNorm eps 1e-5, RoPE theta 5e5 with `llama3` scaling (factor 8, low 1, high 4, original 8192) and an untied head. It holds 8.03B
parameters, 16.06 GB in bf16 and 0.436 GB per decoder layer.

## 1. Is Llama-4 Scout (or Maverick) the MoE counterpart of Llama-3.1-8B?

**No.** Scout and Maverick are a later generation trained separately. They are not upcycled from Llama-3.1-8B, share no weights with it
and use a different tokenizer. The only shared things are the "Llama" name and the general block design (GQA with 8 KV heads, head_dim 128,
SwiGLU, RMSNorm eps 1e-5, RoPE theta 5e5 with llama3-type scaling, and the BOS string `<|begin_of_text|>`).

| | Llama-3.1-8B (base) | Llama-4 Scout 17B-16E (base) | Llama-4 Maverick 17B-128E (base) |
|---|---|---|---|
| layers × hidden | 32 × 4096 | **48 × 5120** | 48 × 5120 |
| heads (q / kv) | 32 / 8 | 40 / 8 | 40 / 8 |
| FFN | dense SwiGLU 14,336 | MoE in **every** layer: 16 routed experts (8192 wide), **top-1** + 1 shared expert (8192) | MoE in every 2nd layer: 128 routed experts (8192), top-1 + shared; dense layers 16,384 |
| router | n/a | sigmoid of the top-1 logit, no softmax and no renormalisation; the weight multiplies the expert **input** | same as Scout |
| attention extras | none | L2 QK-norm (no weight) on RoPE layers; every 4th layer NoPE with full attention + temperature tuning; RoPE layers use 8192-token chunked attention | no QK-norm; NoPE / chunking as Scout |
| RoPE scaling | llama3, factor 8 (low 1, high 4) | llama3, factor 16 (low 1, high 1) | none |
| vocabulary | 128,256 | **202,048** (200,000 BPE + specials) | 202,048 |
| parameters (total / active) | 8.03B / 8.03B | 108.6B / 17B (incl. a 0.85B vision encoder) | 401.6B / 17B |
| pretraining | ~15T text tokens, cutoff Dec 2023 | ~40T multimodal tokens, cutoff Aug 2024 | ~22T, cutoff Aug 2024 |
| licence | Llama 3.1 Community | Llama 4 Community | Llama 4 Community |

Evidence:
- **No weight lineage is possible.** Scout's hidden size, depth and vocabulary (5120, 48, 202,048) cannot hold Llama-3.1-8B's tensors (4096,
  32, 128,256). No released Llama-3 model has 5120 / 48 either. Meta describes Llama 4 as "natively multimodal" with "early fusion", pretrained
  on "more than 30 trillion tokens ... more than double the Llama 3 pre-training mixture". It says "these models are our best yet thanks to
  distillation from Llama 4 Behemoth", and that Maverick was "codistilled ... from Llama 4 Behemoth" [Meta blog]. Meta never mentions an
  upcycled Llama-3. The Llama 3 paper states that Llama 3 deliberately uses "a standard dense Transformer model architecture" rather than
  MoE [Llama 3 paper], so no MoE sibling of Llama 3 exists from Meta.
- **The tokenizer differs.** Llama-3 has 128,000 BPE tokens (100K from tiktoken + 28K) plus 256 specials. Llama-4 has 200,000 BPE tokens
  plus 1,135 specials and a case-aware, o200k-style pre-tokenizer regex. Of Llama-3's 128,000 token strings, 100,438 occur in Llama-4's
  vocabulary but only 77 have the same id (measured). For our task, the English SVA prefixes of the existing manifests
  (`data/relp_sva/olmoe_paper_v1`, 4 tasks × 840 prefixes) are segmented **identically** by both tokenizers (3,360 / 3,360), and every
  answer is one token in both. Token positions therefore line up, but the ids differ.
- **Llama 4's only dense relative is Llama Guard 4 12B**: "pruned from the Llama 4 Scout pre-trained model": "We prune all the routed
  experts and the router layers, retaining only the shared expert". It was then post-trained as a safety classifier with no further
  pretraining [Llama Guard 4 card]. It is not a general language model, so it is not a dense twin. The same pruning can be emulated in an
  engine by ablating Scout's routed experts.

## 2. Candidates with released weights

Summary (bf16 sizes from the API / safetensors headers; "layer" = one decoder layer in bf16):

| candidate (repo @ revision) | base / instruct | built from | lineage to Llama-3.1-8B | tokenizer | experts / active | total / active params | disk | layer | status |
|---|---|---|---|---|---|---|---|---|---|
| `llama-moe/LLaMA-MoE-v2-3_8B-2_8-sft` @ `4f1c13a2` | instruct (SFT) | Llama-3-8B-Instruct, FFN neurons partitioned, ~7-8.4B SFT tokens | **yes**: experts' neurons = Llama-3.1-8B neurons (cos 0.94-0.98) | **Llama-3** (identical vocab / merges) | 8 routed, top-2 | 8.03B / 3.8B | 16.06 GB | 0.436 GB | usable, damaged quality |
| `llama-moe/LLaMA-MoE-v2-3_8B-residual-sft` @ `a7c9b55c` | instruct (SFT) | same, 1 residual (shared) + 7 routed | yes (same construction) | Llama-3 | 7 routed, **top-1** + 1 shared | 8.03B / 3.8B | 16.06 GB | 0.436 GB | usable, damaged quality |
| `meta-llama/Llama-4-Scout-17B-16E` @ `14d516bd` (gated); ungated byte-identical mirror `project-free-llama/Llama-4-Scout-17B-16E` @ `ea6c7605` | base | trained by Meta (~40T tokens) | no | Llama-4 (different) | 16 routed, **top-1** + 1 shared | 108.6B / 17B | 217.3 GB | 4.40 GB | usable, needs disk + new engine |
| `meta-llama/Llama-4-Maverick-17B-128E` @ `10751cb9` (gated; identical shards in `unsloth/Llama-4-Maverick-17B-128E` @ `764d2884`) | base | Meta (~22T) | no | Llama-4 | 128 routed, top-1 + shared | 401.6B / 17B | 803.2 GB | 32.6 GB (MoE layer) | infeasible |
| `llama-moe/LLaMA-MoE-v1-3_5B-2_8` @ `177a9a71` (also 3_0B-2_16, 3_5B-4_16, -sft) | base | **Llama-2-7B**, FFN neurons partitioned, 200B CPT tokens | no (Llama-2) | Llama-2 (32k SentencePiece) | 8 routed, top-2 (16/top-2, 16/top-4) | 6.7B / 3.5B | 13.5 GB (`.bin`) | 0.405 GB | usable, other generation |
| NVIDIA "Llama 3 Meets MoE" E8T2 (arXiv 2412.09952) | base | Llama-3-8B, MLP copied ×8, 100B tokens | would be yes | Llama-3 | 8, top-2 | 34.4B / 11.8B | n/a | (2.9 GB) | **no weights released** |
| Branch-Train-MiX (arXiv 2403.07816) | base | Llama-2-7B | no | Llama-2 | 4, top-2 | n/a | n/a | n/a | **no weights released** |
| mergekit clown-car / raw upcycles of Llama-3 / 3.1 / 3.2 (examples in 2.6) | mostly instruct | MLPs of fine-tunes or copies, router not trained | partly | Llama-3 | 2-8, top-2 | 13.7-47.5B | 27-95 GB | 0.8-2.9 GB | **unsuitable** |

### 2.1 LLaMA-MoE v2 (arXiv 2411.15708; GitHub OpenSparseLLMs/LLaMA-MoE-v2)

- **Construction.** The FFN of the *instructed* Llama-3-8B is partitioned into experts. For 8top2, the 14,336 neurons are split into 8 × 1,792
  and a top-2 router is inserted. For 1+7top1, an importance score |f ⊙ ∇L| selects the 1,792 most shared neurons as an always-on
  residual expert, and the rest form 7 routed experts. Routers are initialised from balanced k-means centroids of hidden states. There is
  "no continual pre-training": only a two-stage SFT (conversation data, then math / code with 10 % conversation; LR 2e-5 → 2e-6). The model
  card lists 7B and 8.4B training tokens for 8top2 and 7B for 1+7top1. The released 8top2 `trainer_state.json` ends at step 6,800 of 7,048
  (epoch 1.93 of 2). The residual checkpoint's ends at step 2,200 of 2,907 (epoch 2.27 of 3). The attention-MoE variants of the paper were
  not released (`use_attn_moe: false`), and no pre-SFT checkpoint exists.
- **Measured lineage** (layer 16, rows fetched by range request):
  - Every sampled expert row of the 8top2 checkpoint (64 rows × 8 experts) matches exactly one Llama-3-8B-Instruct `gate_proj` row (cos
    0.96-0.996, relative difference 0.09-0.19 after SFT). The matched indices are interleaved and disjoint across experts (expert 0 holds
    neurons 0, 17, 21, 23, ...; expert 1 holds 4, 7, 9, 11, ...).
  - Against **Llama-3.1-8B** itself the same rows match one neuron each with cos 0.94-0.98 (runner-up ~0.15), and the 512 matched indices
    are all distinct.
  - The reason: Llama-3.1-8B continues Llama-3-8B (same-index `gate_proj` rows cos 0.983, `q_proj` 0.985). Llama-3-8B → 3-8B-Instruct is
    0.999.
  - Attention was also trained during SFT (layer-16 `q_proj` cos 0.992, rel. L2 0.13 vs Llama-3-8B-Instruct).
  - So each LLaMA-MoE v2 expert is a set of Llama-3.1-8B neurons, the partition analogue of "Mixtral experts = Mistral-7B MLP".
- **Architecture** (config + the repo's `modeling_mixtral.py`): `MixtralForCausalLM` with `auto_map` custom code (written for transformers
  4.42.4). It has 32 layers, all MoE, hidden 4096, 32 / 8 heads, head_dim 128, expert width 1,792, vocabulary 128,256, RoPE theta 5e5
  **without** scaling (Llama-3, not 3.1), and RMSNorm.
  - Router: `softmax(fp32)` over all experts → top-k → **renormalised** → cast to bf16. The expert **output** is multiplied by
    `w × scale_factor` with `scale_factor = 4.0`.
  - In 1+7top1 the renormalised top-1 weight is identically 1, so the routed output is always 4·E(x). The residual expert
    (`mlp_residual.w1/w2/w3`) is added unscaled on the same normed input.
  - Weight names are Mixtral's (`block_sparse_moe.experts.{e}.w1|w2|w3`, `block_sparse_moe.gate`).
  - `sliding_window: 4096` has no effect on short prompts.
  - Pitfall: loading these checkpoints with transformers' native Mixtral class (without `trust_remote_code`) silently ignores
    `scale_factor` and drops `mlp_residual`, which gives wrong outputs.
- **Tokenizer**: `tokenizer.json` is byte-identical (git blob) to Meta-Llama-3-8B's. Its vocabulary, merges and pre-tokenizer equal
  Llama-3.1-8B's, and only reserved special-token names differ (ids 128004-128011). SVA ids are therefore identical to Llama-3.1-8B's.
- **Licence / gating**: not gated; tagged Apache-2.0 (derived from Llama 3, so the Llama 3 licence obligations apply in practice); bf16
  safetensors.
- **Quality** (model card / paper, versus dense Llama-3-8B-Instruct):

  | | MMLU | HellaSwag | GSM8K | IFEval |
  |---|---|---|---|---|
  | 8top2 | 37.4-41.0 | 58-59 | 53-60 | 31.7-32.7 |
  | 1+7top1 | 40.9-42.7 | 53.7 | 55.0 | 36.0 |
  | Llama-3-8B-Instruct (dense) | 67.2 | 78.8 | 76.5 | 76.5 |

  These are damaged models. No SVA numbers are published. Simple agreement is probably intact (GSM8K 53-60 shows coherent English), but
  this must be tested before tracing.
- The exact dense parent is available ungated: `NousResearch/Meta-Llama-3-8B-Instruct` @ `53346005fb0ef11d3b6a83b12c895cca40156b6c`
  (4/4 shards byte-identical to `meta-llama/Meta-Llama-3-8B-Instruct`; 16 GB).

### 2.2 Llama-4 Scout (base)

- **Repo**: `meta-llama/Llama-4-Scout-17B-16E` @ `14d516bdff6ac06cec40678529222f193386189c`, gated (manual approval).
  - **Ungated byte-identical mirror**: `project-free-llama/Llama-4-Scout-17B-16E` @ `ea6c7605570811c908f954865defec144abab460`. All 63
    files match (50/50 shard LFS sha256; config, tokenizer, LICENSE and USE_POLICY git blob ids).
  - `unsloth/Llama-4-Scout-17B-16E` @ `62d69dc0` has the same 50 shards but an **older config** (RoPE factor 8, high_freq 4 instead of the
    official 16 / 1) and a different tokenizer config. Do not use its config.
  - The Instruct model `meta-llama/Llama-4-Scout-17B-16E-Instruct` @ `92f3b159` has the same architecture.
- **Weights**: all 1,133 tensors are BF16 (no quantised-only release). The total is 217.3 GB in 50 shards. Each decoder layer is 4.404 GB:
  routed experts 4.03 GB, shared expert 0.25 GB, attention 0.13 GB. Embedding and head are 2.07 GB each (untied). The vision encoder (1.70 GB)
  sits in shard 1 together with text tensors, so the whole checkpoint must be downloaded.
- **Architecture** (config + `transformers/models/llama4/modeling_llama4.py`):
  - Layers and attention: `Llama4ForConditionalGeneration` / `llama4_text` with 48 layers, all MoE (`interleave_moe_layer_step 1`); hidden
    5120; 40 query / 8 KV heads, head_dim 128.
  - Expert weights are **fused and input-major**: `experts.gate_up_proj` [16, 5120, 16384] (first half gate, second half up) and
    `experts.down_proj` [16, 8192, 5120], applied as `x @ W`. The shared expert uses ordinary `nn.Linear` weights (`gate_proj` / `up_proj` /
    `down_proj`).
  - Router: `Linear(5120→16)` without bias → top-1 on raw logits → `sigmoid` of the selected logit (others 0) → `routed_in = x · σ(l)`.
    The weight scales the expert *input*, before the SiLU-GLU. The routed output is added to `shared_expert(x)`.
  - RoPE: complex / interleaved-pair (`view_as_complex`), **not** Llama's `rotate_half`; theta 5e5, llama3 scaling factor 16.
  - Every 4th layer (3, 7, ..., 47) is NoPE with full attention and temperature tuning `1 + 0.1·log1p(floor((pos+1)/8192))`, which equals 1
    below 8191 tokens.
  - The other 36 layers use RoPE, 8192-token chunked attention (inert for short prompts) and **L2 QK-norm without weight** (eps 1e-5)
    applied *after* RoPE.
  - RMSNorm is computed in fp32; the vocabulary has 202,048 entries; BOS 200000 is added by the tokenizer's post-processor.
- **transformers**: native `llama4` since v4.51.0 (config written by 4.51.0.dev0); no custom code; present in our 5.22.2.
- **Quality**: base MMLU 79.6 (5-shot), MMLU-Pro 58.2, MATH 50.3, MBPP 67.8 (model card; Llama 3.1 70B: 79.3 / 53.8 / 41.6 / 66.4). English
  agreement is not in doubt.
- **Licence**: Llama 4 Community License (attribution, "Built with Llama", 700M MAU clause).

### 2.3 Llama-4 Maverick

- Same block as Scout but MoE only in every 2nd layer, 128 experts, no QK-norm and no RoPE scaling. The total is 803.2 GB, more than the 549 GB
  NVMe, and one MoE layer is 32.6 GB in bf16, more than the A10G. It would need intra-layer expert streaming and a second disk.
- Infeasible here. Gated; the unsloth copy has identical shards.

### 2.4 LLaMA-MoE v1 (arXiv 2406.16554)

- **Construction**: Llama-2-7B FFN neurons (11,008) are partitioned into 8 × 1,376 or 16 × 688. The model is then continually pretrained on
  200B SlimPajama tokens, so these are **base** models; SFT versions also exist. Released variants: 3.5B (2/8), 3.5B (4/16), 3.0B (2/16).
- **Architecture**: Llama-2 (MHA 32 heads, RoPE theta 1e4, vocabulary 32,000).
  - Router: a two-layer gate `Linear(4096→E) → tanh → Linear(E→E)`; top-k on logits, softmax over the selected k (renormalised).
  - The expert output is multiplied by the weight × `score_scale_factor` (4.0 for 2/8 and 4/16, 8.0 for 2/16). Training noise is off at
    inference; the "UniversalCalculator" drops no tokens.
  - Custom code `llama_moe` (transformers 4.31).
- **Weights**: weights are pickled `.bin` files (2 bytes / parameter, config bf16; 13.5 GB), so convert them to safetensors before use. Per
  layer 0.405 GB. Apache-2.0 tag (Llama 2 licence underneath); not gated.
- **Quality** (2/8): HellaSwag 73.3, WinoGrande 66.7, LAMBADA 69.4, MMLU 27.0; Llama-2-7B is clearly better on MMLU.
- **Dense parent**: Llama-2-7B, available ungated (`NousResearch/Llama-2-7b-hf`: both safetensors shards byte-identical to
  `meta-llama/Llama-2-7b-hf`, configs differ).
- It is a complete dense↔MoE neuron-partition pair, but of the Llama-2 generation with another tokenizer.

### 2.5 NVIDIA "Llama 3 Meets MoE: Efficient Upcycling" (arXiv 2412.09952) and Branch-Train-MiX (arXiv 2403.07816)

- **NVIDIA E8T2**: built from the Llama-3-8B *pretrained* checkpoint. The MLP is copied into 8 experts with a random router, Mixtral order
  (top-k then softmax) and capacity factor 4. It was trained on ~100B tokens (7:3 RedPajama-V2 / academic blend), giving 34.4B total /
  11.8B active parameters; MMLU 0-shot 62.1 → 64.1, 5-shot 65.2 → 64.0. The paper releases a NeMo / Megatron recipe. No checkpoint is
  linked from the paper or found on Hugging Face (no model cites arXiv 2412.09952).
- **Branch-Train-MiX (Meta)**: Llama-2-7B seed, 3 domain experts + the seed merged into a top-2 MoE and fine-tuned. No official weights
  (the HF models citing the paper are unrelated community merges).

### 2.6 Mergekit "clown-car" merges and raw upcycles: unsuitable

- **Examples (Mixtral format)**:
  - `deutsche-telekom/Llama-3.1-MoE-8x8B-Instruct-raw` @ `ada824bc`: 8 identical copies of Llama-3.1-8B-Instruct, `gate_mode: random`;
    47.5B parameters, 95 GB. The card says it "still has randomly initialized router networks ... requires further training".
  - `ExAi/Meta-Llama-3-MoE-4x8B-Instruct`, `raincandy-u/Llama-3-Aplite-Instruct-4x8B-MoE`, `RDson/Llama-3-Peach-Instruct-4x8B-MoE`
    (4 × Llama-3-8B fine-tunes, 24.9B parameters, 50 GB, some fp16).
  - `sherazkhan/Mixllama3-8x8b-Instruct-v0.1` (8 fine-tunes, `gate_mode: cheap_embed`), `cloudyu/Llama-3-8Bx2-MOE-DPO`.
  - Many Llama-3.2 "8X3B" GGUF merges (quantised; excluded).
- **Why unsuitable**:
  1. The router is never trained. It is set from hidden states of hand-written "positive prompts", random, or embedding averages.
  2. The experts are MLPs of different fine-tunes (mostly Instruct / RP / DPO) bolted onto one base attention stack never trained with
     them. Routing patterns are therefore artefacts of the merge recipe, not of learning.
  3. When all experts are copies (the raw upcycles, the clown cars' base expert), routing is functionally irrelevant. Softmax top-2 with
     renormalised weights reproduces the dense MLP exactly, so expert attribution splits arbitrarily between identical experts.
  4. They are mostly Instruct and 0.8-2.9 GB per layer.
- **One use**: an identical-copy upcycle of Llama-3.1-8B *base* is a good engine sanity control. Its output must equal the dense model up to
  bf16 rounding. It can be built locally from the existing snapshot without downloading anything.

### 2.7 Other hits (all unsuitable)

- LoRA / SFT upcycles of Llama-3.1-8B-Instruct (`Jongbin-kr/llama-3.1-8b-instruct-4x1-moe-*`: cloned experts with LoRA adapters, custom
  `upcycled_llama`, 49.9 GB).
- `erax-ai/EraX-LLaMA3.1-8B-DeepSeekR1-MLA-MoE-Raw`: untrained conversion of 4 layers to DeepSeek MoE, fp16, custom code.
- `ShourenWSR/LLaMA3.1-8B-PL-MoE-*`: no model card, custom `llama_pl_moe`.
- `deepcogito/cogito-v2-preview-llama-109B-MoE`: a Scout fine-tune (instruct / reasoning).
- I found no MoE trained from scratch with the Llama-3 tokenizer that would rank above these.

## 3. Recommendation

Ranking criteria, in order: closeness (same weight lineage > same tokenizer > same generation), feasibility (A10G 24 GB, layer streaming,
62 GB RAM, NVMe 13 GB free now, ~294 GB after deleting Mixtral-8x22B), interpretability value (top-1 or top-2 models address the "Mixtral
routes only 2 experts" confound).

| rank | model | closeness | feasibility | interpretability value | main risk |
|---|---|---|---|---|---|
| **1** | **LLaMA-MoE v2**: `llama-moe/LLaMA-MoE-v2-3_8B-2_8-sft` (top-2) **+** `llama-moe/LLaMA-MoE-v2-3_8B-residual-sft` (top-1 + shared) | same lineage (experts = Llama-3.1-8B neurons, measured), same tokenizer, same generation | trivial: 2 × 16 GB, 0.44 GB / layer; Mixtral format, so a small extension of the existing Mixtral family; needs ~32 GB of NVMe freed | high: top-2 and top-1 + shared variants of the *same* parent give a controlled test of the top-k confound; exact dense parent (Llama-3-8B-Instruct) available | SFT-only, ~7-8B tokens, large quality loss (MMLU ~41 vs 67): check SVA competence first |
| 2 | **Llama-4 Scout base**: `project-free-llama/Llama-4-Scout-17B-16E` @ `ea6c7605` (= gated `meta-llama/Llama-4-Scout-17B-16E` @ `14d516bd`) | same family name only: next generation, different tokenizer (but identical SVA segmentation), no shared weights | feasible: 4.40 GB / layer (double buffer 8.8 GB), 217 GB disk, so Mixtral-8x22B must be deleted (user decision); new engine | high: a strong, properly pretrained top-1 + shared MoE (sigmoid router) | engine work (RoPE form, QK-norm, input-side routing weight); disk |
| 3 | **LLaMA-MoE v1 3.5B (2/8) base**: `llama-moe/LLaMA-MoE-v1-3_5B-2_8` @ `177a9a71` | Llama-2 lineage (its own parent Llama-2-7B), other tokenizer, previous generation | trivial (13.5 GB, 0.41 GB / layer); custom tanh-MLP router; pickled `.bin` | medium: a properly continually-pretrained base (200B tokens) with its dense parent, top-2 (also 4/16, 2/16) | not the Llama-3.1 family |

**Top choice**: `llama-moe/LLaMA-MoE-v2-3_8B-2_8-sft` @ `4f1c13a24d3fdd3f074c965194c5b67870fcbcab`, together with its top-1 sibling
`llama-moe/LLaMA-MoE-v2-3_8B-residual-sft` @ `a7c9b55c155a64d21a810cfe26ddeee74998b202`. Add the exact dense parent
`NousResearch/Meta-Llama-3-8B-Instruct` @ `53346005fb0ef11d3b6a83b12c895cca40156b6c`, so the dense side has both the RelP paper's model
(Llama-3.1-8B) and the model the experts were cut from. Llama-4 Scout is the right choice if the team wants a *well-trained* Llama-family
MoE rather than the closest lineage. It complements LLaMA-MoE v2 and does not replace it.

Before investing GPU time: download the two LLaMA-MoE v2 checkpoints (32 GB, after freeing NVMe space) and run a behaviour-only SVA
competence scan (margin ≥ 1 on the four SVA tasks) against Llama-3.1-8B and Llama-3-8B-Instruct. If competence collapses, Scout moves to rank 1.

### 3.1 What the engine must implement

**LLaMA-MoE v2** (extend the Mixtral family; differences from Mixtral-8x7B and Llama-3.1-8B):
1. Mixtral key templates as-is (`block_sparse_moe.experts.{e}.w1/w2/w3`, `block_sparse_moe.gate`). Expert width 1,792; 8 experts top-2,
   or 7 experts top-1.
2. Router exactly as Mixtral: softmax in fp32 over all experts → top-k → renormalise → bf16. Then multiply the expert output by
   `w_e × scale_factor` (4.0). The per-expert contribution becomes c_e = 4·w_e·E_e(x).
3. Residual variant: an always-on `mlp_residual` SwiGLU (1,792 wide) on the same post-attention-normed input, added unscaled. Treat it as a
   shared expert with fixed weight 1 and no gate (like the Qwen2-MoE shared-expert slot, minus the sigmoid gate). The top-1 renormalised
   weight is constant 1.
4. Llama-3 specifics: vocabulary 128,256; BOS 128000 added by default; RoPE theta 5e5 with **no** scaling (Llama-3, unlike Llama-3.1's
   llama3 scaling); GQA 32 / 8; untied head. `sliding_window` 4096 is inert for short prompts.
5. HF reference for verification: the repo's custom code under transformers ~4.42 in a separate environment (the native Mixtral class gives
   wrong outputs, see 2.1). Alternatively, a patched native Mixtral with the scale factor and residual expert added.

**Llama-4 Scout** (a new `llama4` family):
1. Checkpoint reading under the `language_model.model.*` prefix, skipping `vision_model.*` / `multi_modal_projector.*`. Fused input-major
   expert tensors `gate_up_proj` [E, H, 2I] (gate = first half) and `down_proj` [E, I, H], applied as `x @ W`. The shared expert is ordinary
   Linear weights.
2. Router: logits = W_r x; top-1 on raw logits; weight = sigmoid(logit) (no softmax, no renormalisation). **The weight multiplies the
   expert input** (`E_e(σ·x)`), so contributions are not w·E_e(x). Patch semantics, contribution vectors and RelP's frozen-routing rule
   must handle a routing weight inside the expert's nonlinearity. The shared expert always runs on unscaled x.
3. Attention:
   - Interleaved-pair (complex) RoPE with llama3 scaling factor 16 (low 1, high 1, original 8192), theta 5e5.
   - L2 QK-norm without weight after RoPE on RoPE layers. This is a new normaliser site for RelP (freeze it like RMSNorm).
   - NoPE on layers 3, 7, ..., 47 (`(i+1) % 4 == 0`), with temperature tuning that is identity below 8,191 tokens.
   - Chunked attention (8192) on RoPE layers, inert for short prompts.
   - GQA 40 / 8, head_dim 128, scale head_dim^-0.5.
4. Llama-4 tokenizer (202,048 vocabulary, BOS 200000), untied 2.07 GB head; RMSNorm in fp32 (eps 1e-5).
5. Memory: 4.40 GB per layer. A double buffer is ~8.8 GB pinned RAM + 8.8 GB GPU, which fits. A pass reads ~217 GB (about 0.77 of a
   Mixtral-8x22B pass).
6. Disk: 217 GB, so Mixtral-8x22B (281 GB) must be deleted first. That is the user's decision, as noted in the Phase 10 plan section 11.5.

## Sources

- Meta, "The Llama 4 herd" (2025-04-05): https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Llama-4 Scout model card / config (read from the byte-identical mirror): https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E ,
  https://huggingface.co/project-free-llama/Llama-4-Scout-17B-16E
- Llama Guard 4 model card: https://huggingface.co/meta-llama/Llama-Guard-4-12B
- Grattafiori et al., "The Llama 3 Herd of Models", arXiv 2407.21783
- Qu et al., "LLaMA-MoE v2", arXiv 2411.15708; https://huggingface.co/llama-moe/LLaMA-MoE-v2-3_8B-2_8-sft ;
  https://huggingface.co/llama-moe/LLaMA-MoE-v2-3_8B-residual-sft
- Zhu et al., "LLaMA-MoE: Building Mixture-of-Experts from LLaMA with Continual Pre-training", arXiv 2406.16554;
  https://huggingface.co/llama-moe/LLaMA-MoE-v1-3_5B-2_8
- Vavre et al., "Llama 3 Meets MoE: Efficient Upcycling", arXiv 2412.09952
- Sukhbaatar et al., "Branch-Train-MiX", arXiv 2403.07816
- https://huggingface.co/deutsche-telekom/Llama-3.1-MoE-8x8B-Instruct-raw (mergekit config)
- transformers 5.22.2 `models/llama4/{configuration,modeling}_llama4.py` (local `.venv-relp`)
