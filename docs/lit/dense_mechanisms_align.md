# Dense-model mechanisms and attribution failures: align / contrast with our MoE findings (literature review, Phase 11 item L5)

Task L5 of `docs/relp_moe_phase11_plan.md` (the team asked to "either align or contrast with prior works on dense models" and for
"common drawbacks across MoE / dense"). Agent p11-lit-dense, written 2026-12-13.

**Extends, does not redo.** `docs/lit/early_experts.md` (Q4 and sections 2.3-2.4: dense early MLPs, agreement), `docs/lit/circuit_evaluation.md`
(the tests, self-repair, AND / OR gates), `docs/lit/ig_methods.md` (attribution patching family), `docs/lit/relp_rules.md` (failure regimes of
single-point rules), `docs/phase6_literature_review.md`, `docs/relp_moe_literature_review.md`. Entries already annotated there are cited by
pointer ("see X"); entries opened again for this file carry their own status mark and the sections read.

**Status marks.** **[read in full]** / **[read in part]** (sections named) / **[abstract]** / **[unverified]** (not opened here; never cite
without checking). "Via fetch" = read through a web-fetch summary that returned verbatim quotes, not the full page.

**Search record (2026-12-13).** 22 arXiv PDFs downloaded and searched in full text with a local converter (Lakretz 2019, Finlayson 2021,
Mueller 2022, Lasri 2022, Yao et al. 2026, Lepori et al. 2024, Ferrando & Costa-jussà 2024, Arora et al. 2024 CausalGym, Lad et al. 2024 v3,
Gurnee et al. 2024, McGrath et al. 2023, Rushing & Nanda 2024, Meng et al. 2022, Geva et al. 2023, Sun et al. 2024, Yu et al. 2024, Zhang &
Nanda 2024, Marks et al. 2025, Jafari et al. 2025, Li & Subramani 2026, Kramár et al. 2024, Wang et al. 2023); arXiv abstract / HTML pages
for Geva et al. 2022, McDougall et al. 2023, Chughtai et al. 2024, Stolfo et al. 2024, Kovaleva et al. 2021, Antverg & Belinkov 2022, Feng &
Steinhardt 2024, Gur-Arieh et al. 2026, Edin et al. 2025, Zhang & Wang 2026; Anthropic's circuit-tracing methods page; Nanda's attribution
patching post; the "Fact Finding" Alignment Forum post; three web searches (standard / extended) for 2025-2026 work on SVA mechanisms and on
early-layer attribution failures in gated dense models. No 2026 paper was found that tests attribution patching or RelP specifically at the
first MLP of a gated dense model (Llama / Gemma / Mistral) against exact patching; our Llama-3.1-8B / Qwen3-4B / Mistral-7B numbers are the
only such measurement we know of.

Our numbers below are quoted from `results/sections/relp_moe_p10.md`, `relp_moe_p10_methods.md`, `relp_moe_p10_metrics.md`,
`relp_moe_p10_llama.md`, `relp_moe_p10_gran.md` and `docs/lit/early_experts.md` (header).

---

## 1. Align / contrast table (findings 1-6) with paragraph drafts

### 1.1 Table

Verdict: **agree** (dense work reports the same thing), **contrast** (dense work reports something different; reason given where known),
**new** (no dense precedent found), **partly** (agrees in kind, differs in a stated detail).

| # | our finding (dense evidence in our runs; MoE in brackets) | prior dense work says (citation, status) | verdict |
|---|---|---|---|
| 1a | SVA has two sites: the changed subject token in the first layer(s) and the final token in the last layers (all 10 models) | Marks et al. 2025 App. C.1: "The models detect the subject's number at the subject position in early layers. In later layers, these noun number detectors become inputs to verb number promoters" [read in part]; Ferrando & Costa-jussà 2024 §4 (Gemma 2B): patching the subject noun "in early layers causes the verb prediction to aggressively change", transfer by head L13H7, read by MLP13 [read in part]; Yao et al. 2026 (pythia-1b): "construct" at the subject L0 MLP, "transport" by L13H7, readout neurons in L14-L15 [read in part]; Hao & Linzen 2023 (BERT, linear subject number at the first layer, see early_experts.md); Meng et al. 2022 for facts: "early site" at the last subject token and "late site" at the last token [read in part] | **agree** |
| 1b | The early site is the layer-0 MLP at the subject: Qwen3-4B 10.4 of 10.5 logits; Llama-3.1-8B exact top-1 in 4 / 4 tasks, 5.7-9.0 logits; layer-0 MLP alone 0.90-1.00 of the early-site game in Qwen3-4B / Llama (Mixtral-8x7B L0E002 0.95-0.99) | First MLP = "extended embedding" (Nanda 2023 AtP post; McDougall et al. 2023; Lad et al. 2024 §4.1: "the first layer is not a normal layer, but rather an extension of the embedding" [read in part]); Zhang & Nanda 2024 fn. 1: MLP0 effects large in GPT-2 "regardless of the task" [read in part]; Yao et al. 2026 App. F.2: mean-ablating the subject L0 MLP raises agreement cross-entropy by 0.82 nats, L5 by -0.01 [read in part]; Finlayson et al. 2021 §6: neuron indirect effects "peak at layer 0 and (more notably) in the upper-middle layers" only when subject and verb are separated; for adjacent structures they "continually increase in higher layers" [read in part]. ROME's early site is at middle-layer MLPs (GPT-2 XL, AIE peak 6.6 % with 10-layer windows, Gaussian noise) [read in part] | **agree** for the first-MLP reading; **partly** vs Finlayson (single neurons, top-5 % averages, separated structures only) and **contrast** in location vs ROME (corruption and window choice; see 1.2) |
| 1c | Early units are dominant under the swap but their necessity is family-dependent: Mistral family loses <= 0.01 under mean ablation (an OR with the embedding), Qwen3-4B keeps 0.62-0.95, Llama-3.1-8B / Llama-3-8B-Instruct keep 0.05-0.70 / 0.05-0.84 (an AND link) (Mixtral L0E002 knockout leaves 0.99-1.01) | Both outcomes exist in dense work. Redundant: Lakretz et al. 2019 §4.2, short-range agreement "was not impaired by single-unit ablations" (number also in a distributed code; ablating 10 short-range units together hurts) [read in part]; Lepori et al. 2024 App. U.2 (GPT-2): no circuit "that drop[s] subject-verb agreement performance substantially when ablated ... multiple circuits across several blocks are redundantly computing the syntactic number" [read in part]. Necessary: Yao et al. 2026 (pythia-1b L0 MLP, +0.82 nats); Wang et al. 2023 §3 (GPT-2 IOI): "knocking out each MLP individually led to good task performance, except for the first layer" [read in part]; Lad et al. 2024 (first-layer deletion catastrophic in every model). Method side: Heimersheim & Nanda 2024 (denoising finds a cross-section, noising finds all AND members; see circuit_evaluation.md 1.5) | **agree** (dense work already shows both; we show the split by model family within one protocol) |
| 1d | Mistral-7B's early site is a threshold game across layers 0-2 (singles 0.14-0.50 of the joint effect, synergy +3.8 to +6.3 logits; layer-0 MLP Shapley 3.6-6.4 vs single patch 0.5-4.4) (Mixtral-8x22B threshold, Qwen3-30B-A3B near-pure AND) | Zhang & Nanda 2024 §5 (GPT-2 XL, MLPs at the last subject token): sliding-window patching "typically provides at least 20% more peak effect than the summation method"; windows may "jointly perform a crucial piece of computation ... which no individual layer can single-handedly achieve" (they read this as a caution about windows) [read in part]; Meng et al. 2022 report windows of 10 MLP layers [read in part]; Nanda et al. 2023 "Fact Finding": early MLPs perform "a Boolean AND (aka detokenization)"; "sometimes it's distributed, involving many components" [read in part, via fetch]; Chughtai et al. 2024: additive motif, "each mechanism's contribution may be insufficient alone" [abstract] | **partly**: superadditive joint effects at the subject-token MLPs are documented in a dense model, but only as a window-vs-sum ratio in probability; no dense work reports an exact all-subset (Shapley / Harsanyi) game at a real site. Our Shapley decomposition is **new** |
| 2 | A few late final-position units write the answer; every method finds them; a family of units writes against the answer (Phase 9 map; Mixtral / Qwen3 experts) | Writers: Ferrando & Costa-jussà 2024: MLP13's contribution "is led by a single neuron (2069)" whose output promotes plural and suppresses singular verbs, plus a negative head L17H7 [read in part]; Yao et al. 2026: "pro-agreement" and "anti-agreement" readout neurons in L14-L15 [read in part]; Lakretz et al. 2019: two "number units" (776, 988 of 1,300) carry long-range number [read in part]; Geva et al. 2022: FFN outputs are "additive update[s]" promoting concepts in vocabulary space [abstract]. Against: Gurnee et al. 2024 §5.1, late MLPs "build predictions by both promoting and suppressing"; suppression neurons outnumber prediction neurons at the very end [read in part]; Lad et al. 2024 §4.3-4.4 ("prediction ensembling", "residual sharpening") [read in part]; McGrath et al. 2023 erasure MLPs "downregulate the maximum-likelihood token" [read in part]; Wang et al. 2023 negative name movers [read in part]; McDougall et al. 2023 copy suppression [abstract] | **agree** (late writers and anti-writers are the dense "prediction / suppression" stage); that every attribution method agrees on them is shown in dense work only indirectly (AtP "generally quite good" outside layer 0: Marks et al. App. H) |
| 3a | Single-point attribution under-ranks the early site in dense models too: RelP ranks Llama-3.1-8B's decisive layer-0 MLP 11.5th; RelP's summed early score is 3-9 % of the exact effect; IG over the inputs recovers it (Llama K = 5 rescue: exact 0.98, IG 0.97-0.99, RelP 0.67) | Nanda 2023 (AtP post): "It works badly for residual streams and MLP0, well for everything else" [read in part, via fetch]; Marks et al. 2025 §3 / App. H: AtP "underestimates the true IE" for "nodes in the layer 0 MLP and early residual stream layers"; IG "significantly improves accuracy" [read in part]; Zhang & Wang 2026 App. B.2 (GPT-2): the third-order Hessian-Lipschitz estimate "decreases monotonically from 0.065 (L0) to 0.0001 (L11)" [read in part, via fetch]; Kramár et al. 2024 §3.1: false negatives when one endpoint sits "in a flat region of the activation function" [read in part]; Li & Subramani 2026: "EAP-IG draws more from earlier layers than RelP" (Gemma-2 / Llama-3.2 / Qwen3 dense; no ground truth) [read in part]. Contrast: Jafari et al. 2025 Figure 2 (GPT-2 Small IOI): "RelP shows notably better alignment in the residual stream and at MLP0, where AtP's estimates are less reliable" [read in part]; Arora et al. 2026: "RelP outperforms IG in almost all settings" (neurons, Llama-3.1-8B; IG over the activations; see ig_methods.md) | **agree** with the AtP literature, **new** for RelP and for gated dense MLPs with sizes; **contrast** with the RelP paper's GPT-2 MLP0 claim (non-gated GELU MLP, qualitative; Phase 11 experiment X2 tests it) and with Arora et al.'s node-level ranking (their IG baseline did not interpolate as released; corrected, it still trails RelP by 0.06-0.09 on Llama but wins on Qwen3-4B) |
| 3b | RelP fails on a binding look-up at neuron level in dense and MoE models (K = 50: IG 0.35-0.84, RelP 0.06-0.12; RelP's top 50 contain no subject-token neuron, IG's 33-48); attributed by elimination to frozen attention / normalisation | Ameisen et al. 2025 (attribution graphs, which also freeze attention patterns and normalisation denominators): limitation "Missing attention circuits": "We don't explain how attention patterns are computed by QK-circuits" [read in part, via fetch]; binding retrieval is attention-mediated: Gur-Arieh et al. 2026 App. B.5, blocking attention from the last token to the query entity in layers 11-16 drops accuracy "from 98% to 37%" [read in part, via fetch]; Feng & Steinhardt 2024 binding-ID vectors [abstract]; Kramár et al. 2024: attention saturation is a main AtP false-negative class, fixed by recomputing QK [read in part]; Edin et al. 2025: "softmax redistribution causes gradients for influential attention scores to vanish" [abstract] | **agree** in kind (frozen or linearised attention is a documented blind spot); the measured binding failure of RelP at neuron level is **new** |
| 4 | Circuit tests disagree by design: rescue (swap) rewards the cheapest cut point, faithfulness needs every AND link, completeness misses OR routes; low small-set faithfulness comes from freezing the rest (rescue beats keep_cf in 72 / 77 cells); units for 50 % (SVA): rescue 1-7.5, completeness 2-17, faithfulness 14-72 | Heimersheim & Nanda 2024; Miller et al. 2024; Chen et al. 2025 Corollary 1; Li & Janson 2024 (deletion vs spoofing); Gao et al. 2025 App. E; Geng et al. 2026 "context distortion"; Shi et al. 2024 (all read, see circuit_evaluation.md 1.5-1.6); Yao et al. 2026 define k50 by min(necessity, sufficiency) because the two differ [read in part] | **agree** (theory and dense evidence exist); **new**: the freezing term measured as the cause, the 2 x 2 (reference x replaced side), and the MoE cells |
| 5 | Zero baselines rank massive-activation / first-token units first (MoE super experts in 4 / 6 models; dense Qwen3-4B unpaired top-1 = a layer-6 MLP at position 0) and make keep ~0 | Sun et al. 2024 §3: in LLaMA2-7B "setting merely four massive activations ... to zero would result in catastrophic collapse", "setting them to their mean values does not hurt the model"; they sit at the starting token and delimiters from layer 2 on [read in part]; Yu et al. 2024: pruning one "super weight" (always an early-layer down_proj; Mistral-7B v0.1: layer 1) destroys the model [read in part]; Kovaleva et al. 2021: disabling LayerNorm outlier dimensions "significantly degrades" BERT-family models [abstract]; zero ablation measures "is there a signal" (Miller et al. 2024; Heimersheim & Nanda 2024: "no special meaning to activations being zero"; see circuit_evaluation.md) | **agree**; the consequence for attribution rankings without counterfactual pairs (first-token units at the top) is reported in dense work only for ablation, not for attribution lists: **new** as a ranking result |
| 6 | ~100-200 neurons give near-perfect mean-ablation faithfulness (Arora et al. reproduced on Llama-3.1-8B: >= 0.8 from 120-183 neurons, 1.01-1.32 at 200); MoE: Mixtral needs 2.4-3.6x Mistral's neurons, LLaMA-MoE about as many as its parent | Arora et al. 2026 (~200 neurons, Llama-3.1-8B / Gemma-2; see ig_methods.md, read in full); Yao et al. 2026: 18 neurons + 1 head, 78 % necessary and 83 % sufficient, "around 1/6000 as many MLP neurons" as the scope [read in part]; Mueller et al. 2022 Table 2: share of neurons needed for the total effect (simple agreement) GPT-2 17.5 %, XGLM 4.5 %, BERT 1.0 % [read in part]; Lakretz et al. 2019: 2 long-range units [read in part]; Wang et al. 2023: 26 heads = "1.1% of the total number of (head, token position) pairs" [read in part]; Finlayson et al. 2021: larger models more "distributed across neurons" [read in part]; Gao et al. 2025: weight-sparse models give "roughly 16-fold smaller circuits" (see circuit_evaluation.md) | **agree** (counts in the tens to low hundreds of neurons in dense models; sizes depend on the test); MoE-vs-parent comparison **new**; pool-size reading consistent with Finlayson's size trend |

### 1.2 Paragraph drafts (usable in the paper)

**Finding 1 (two sites; the first MLP).** *Our SVA results reproduce, across ten models, the two-site picture of agreement known from dense
models: grammatical number is read at the subject in the first layers and written into the answer by a few late units at the final position
(Marks et al., 2025, App. C.1; Ferrando & Costa-jussà, 2024; Yao et al., 2026), the same early / late split that causal tracing found for
factual recall (Meng et al., 2022). In the dense models the early site is almost entirely the layer-0 MLP at the subject (Qwen3-4B: 10.4 of
10.5 logits; Llama-3.1-8B: exact top-1 in all four tasks), consistent with the reading of the first MLP as an extended embedding (Nanda,
2023; McDougall et al., 2023; Lad et al., 2024) and with Yao et al.'s finding that pythia-1b's subject-position layer-0 MLP "constructs" the
number feature that later components only transport. Its location differs from ROME's middle-layer early site because our corruption
replaces the subject token itself (symmetric token replacement), which changes the first MLP's output maximally; under Gaussian noise the
peak moves to layer 4 in our own runs, as Zhang & Nanda (2024) observed that MLP0's large patching effects in GPT-2 are task-independent.*

**Finding 1c (dominant but not always necessary).** *Whether the early unit is also necessary depends on the model family, not on MoE: in
the Mistral family mean-ablating it costs <= 1 % (the rest of the model recomputes number from the embedding and attention, an OR), in Qwen3-4B
5-38 %, in both Llama-3 models up to 95 % (an AND link). Dense work contains both outcomes: single-unit ablations leave short-range
agreement intact in LSTMs (Lakretz et al., 2019) and no single GPT-2 circuit removes agreement (Lepori et al., 2024), whereas the subject
layer-0 MLP of pythia-1b (Yao et al., 2026) and GPT-2's MLP0 in IOI (Wang et al., 2023) are necessary. The split is what Heimersheim & Nanda
(2024) predict for denoising (which finds a sufficient cross-section) versus noising or ablation (which finds every AND member).*

**Finding 1d (threshold game).** *In Mistral-7B no single early unit carries the subject's effect: the layer-0 to layer-2 MLPs restore
0.14-0.50 of the joint effect alone but act superadditively (+3.8 to +6.3 logits of synergy). Superadditive joint effects at the subject
token's MLPs have been seen before in a dense model, where restoring a window of MLP layers gives at least 20 % more than the sum of the
single layers (Zhang & Nanda, 2024, Sec. 5), and the detokenisation step has been described as a Boolean AND over tokens (Nanda et al.,
2023). Those works treat the joint effect as a caveat of window patching; we measure it exactly as a cooperative game and show that it
decides which attribution methods can find the site. A threshold game therefore does not need routing; MoEs only make it more frequent
(Mixtral-8x22B, Qwen3-30B-A3B).*

**Finding 2 (late writers and anti-writers).** *The late units that every method finds are the dense "prediction" stage: single MLP neurons
that promote one verb form and suppress the other (Ferrando & Costa-jussà, 2024, neuron 2069 of MLP13 in Gemma 2B; Yao et al., 2026, pro-
and anti-agreement neurons), in line with feed-forward updates acting in vocabulary space (Geva et al., 2022). The experts we find writing
against the answer in retrieval tasks match the dense suppression motif: suppression neurons that outnumber prediction neurons in the last
layers (Gurnee et al., 2024; Lad et al., 2024), erasure MLPs that down-weight the top token (McGrath et al., 2023), negative name movers
(Wang et al., 2023) and copy suppression (McDougall et al., 2023). In MoE models this stage is carried by a handful of experts per task
family rather than by neurons spread over a dense MLP.*

**Finding 3a (single-point attribution misses early sites, dense included).** *That attribution patching underestimates the first MLP and the
early residual stream is folklore in dense models (Nanda, 2023; Marks et al., 2025, App. H), with a curvature account (Zhang & Wang, 2026)
and a saturation account (Kramár et al., 2024). We show that RelP, which Jafari et al. (2025) found to fix AtP's MLP0 error on GPT-2 Small,
inherits the miss in gated dense models (Llama-3.1-8B: the decisive layer-0 MLP ranked 11.5th; RelP's early-site score 3-9 % of the exact
effect), and that IG over the inputs recovers it. This agrees with the only large dense comparison of the two methods, where EAP-IG
"draws more from earlier layers than RelP" (Li & Subramani, 2026), and explains it: the early site is a thresholded large write that a
single linearisation point cannot see. The MoE-specific addition is a routing channel that no frozen-router method sees.*

**Finding 3b (binding).** *RelP fails on a binding look-up at neuron level in dense and MoE models alike, while IG over the inputs does
not. RelP, like attribution graphs (Ameisen et al., 2025), freezes attention patterns and normalisation, and therefore cannot credit
computation that works by moving attention ("we don't explain how attention patterns are computed by QK-circuits"); binding retrieval is
exactly such a computation (Gur-Arieh et al., 2026; Feng & Steinhardt, 2024), and attention saturation is the main false-negative class of
attribution patching (Kramár et al., 2024). Our attribution of the failure to frozen attention rests on elimination; the decomposition is
planned.*

**Finding 4 (tests).** *The disagreement between swap rescue, mean-ablation faithfulness and completeness is predicted by the dense
literature: denoising finds a cross-section of the circuit and noising all of its AND members (Heimersheim & Nanda, 2024), the two tests have
different minimal sets whenever AND or OR gates exist (Chen et al., 2025), and ablating the complement replaces the context in which the kept
units act (Miller et al., 2024; Li & Janson, 2024; Geng et al., 2026). We add a direct measurement of the last term: with the rest
recomputed (rescue) instead of frozen at the other sentence's values, small sets recover more in 72 of 77 cells.*

**Finding 5 (zero baselines).** *A zero baseline turns attribution into a search for the units whose removal breaks the model, not for
those that carry the pair's difference. In dense models zeroing a handful of massive activations at the first token (Sun et al., 2024) or a
single early-layer "super weight" (Yu et al., 2024) collapses the model while setting them to their mean is harmless. Correspondingly,
without counterfactual pairs our attribution lists are topped by first-token units: a position-0 MLP in dense Qwen3-4B and the first-token
super experts in four of six MoE models.*

**Finding 6 (sizes).** *Our reproduction of Arora et al. (2026) on Llama-3.1-8B (near-perfect faithfulness and completeness with about 200
neurons) is in line with the small agreement circuits found in other dense models (Yao et al., 2026: 18 neurons and one head; Mueller et
al., 2022: 1-17.5 % of neurons for the total effect; Lakretz et al., 2019: two units in an LSTM), with the caveat that every count is tied to
its test and threshold. Across the MoE-dense pairs the count follows the size of the neuron pool per layer (Mixtral 2.4-3.6x Mistral; LLaMA-MoE
about as many as its parent), echoing Finlayson et al.'s (2021) observation that agreement is more distributed in larger models.*

### 1.3 Contrasts worth stating explicitly in the paper

1. **Location of the early site** (ROME middle layers vs our layer 0): explained by the corruption (symmetric token replacement swaps the
   token; Gaussian noise does not) and by single layers vs 10-layer windows (Zhang & Nanda 2024 §5; our Direction 6b: Gaussian noise peaks at
   layer 4, token replacement at layer 0).
2. **RelP at MLP0** (Jafari et al. 2025, GPT-2 Small IOI: aligned; ours: under-ranked in gated Llama / Qwen3-4B / Mistral): untested whether the
   difference is the gate x up product (SwiGLU vs GELU), the size of the write, or the task; Phase 11 experiment X2 runs GPT-2 / Pythia controls.
3. **Finlayson et al. 2021** find layer-0 neuron effects only for separated subject-verb structures; our layer-0 site appears in every SVA task
   including simple agreement. Units differ (single neurons averaged over the top 5 % per layer, probability-ratio metric, GPT-2 with tied
   embeddings, neuron position not stated in the sections read) - not a clean contradiction.
4. **Arora et al. 2026's "RelP > IG"** at neuron level: holds narrowly on Llama-3.1-8B after their IG baseline is fixed (IG over the
   activations); reverses on Qwen3-4B; IG over the inputs (which they did not test at node level) beats both on our rescue test.
5. **Necessity of the first MLP**: dense work disagrees with itself (Lakretz / Lepori redundant; Wang / Yao / Lad necessary); our data place the
   split by model family (Mistral vs Llama), which none of these papers could see because each studies one family.

---

## 2. Common drawbacks across dense and MoE models

Each row: the drawback, the best dense citation (status), our dense evidence, our MoE evidence, and whether MoE amplifies it.

| # | drawback | best dense citation | our dense evidence | our MoE evidence | MoE-specific part |
|---|---|---|---|---|---|
| D1 | One-point linearisation (RelP, attribution patching, plain gradient) misses large, thresholded early writes | Marks et al. 2025 App. H [read in part]; Nanda 2023 [read in part]; Zhang & Wang 2026 [read in part]; Kramár et al. 2024 §3.1 [read in part]; Li & Subramani 2026 (EAP-IG earlier than RelP) [read in part] | Llama-3.1-8B layer-0 MLP ranked 11.5th by RelP; early score 3-9 % of exact; Qwen3-4B / Mistral-7B | Mixtral L0E002 1-2 % under RelP; Qwen3-30B-A3B, Mixtral-8x22B | adds a routing channel (Qwen3 20-91 % of RelP's early-site error by task) |
| D2 | Frozen attention patterns / normalisation hide computations done by moving attention (binding) | Ameisen et al. 2025 "Missing attention circuits" [read in part, via fetch]; Kramár et al. 2024 attention saturation [read in part]; Edin et al. 2025 softmax redistribution [abstract]; Gur-Arieh et al. 2026 (binding is attention-mediated) [read in part, via fetch] | binding: RelP 0.06-0.12 at K = 50 in Qwen3-4B / Mistral-7B | same in the MoEs | none known |
| D3 | Single-unit patches and single-unit ablations miss coalitions and redundancy (AND, threshold, OR, backups) | Heimersheim & Nanda 2024 [read in full, see circuit_evaluation.md]; Zhang & Nanda 2024 §5 (window > sum by >= 20 %) [read in part]; Lakretz et al. 2019 §4.2 [read in part]; Lepori et al. 2024 App. U.2 [read in part]; Wang et al. 2023 §3.4 backup name movers [read in part]; McGrath et al. 2023 Hydra [read in part]; Mueller 2024 missed causes (see circuit_evaluation.md) | Mistral-7B threshold game (singles 0.14-0.50) | Qwen3-30B-A3B AND of ~8 experts (singles 0.02-0.04); Mixtral-8x22B (0.07-0.19) | more frequent when one MLP is split into experts (partitioned / fine-grained); upcycled copies keep one unit |
| D4 | The swap and mean ablation rank early units differently (sufficient but not necessary; spoofing) | Heimersheim & Nanda 2024 (cross-section vs AND); Li & Janson 2024 (spoofing); Gao et al. 2025 App. E (patching misses parts that differ across pairs) (all: circuit_evaluation.md); Yao et al. 2026 vs Lakretz et al. 2019 (necessary vs redundant) [read in part] | Mistral-7B L0 MLP loses <= 0.01 under mean ablation; Llama's is an AND link | Mixtral L0E002 knockout leaves 0.99-1.01 | none |
| D5 | Circuit tests disagree by design; size claims depend on the test | Chen et al. 2025 Cor. 1; Miller et al. 2024; Geng et al. 2026; Shi et al. 2024 (circuit_evaluation.md); Yao et al. 2026 min(necessity, sufficiency) [read in part] | dense cells: interaction 1 - F - C from -0.05 to 0.56 | 0.08-0.69 at K = 20 | sets must reach more (layer, position) slots in MoEs, each needing several experts |
| D6 | Zero baselines reward massive-activation / first-token units | Sun et al. 2024 §3 (zero catastrophic, mean harmless) [read in part]; Yu et al. 2024 (early-layer super weight) [read in part]; Kovaleva et al. 2021 [abstract]; Miller et al. 2024 (zero = "is there a signal") | Qwen3-4B unpaired top-1 = layer-6 MLP at position 0 | first-token super experts top in 4 / 6 models (Qwen3 L1E068); keep ~0 under zero | super experts concentrate the first-token write in one routed unit (Su et al.; early_experts.md) |
| D7 | Direct effects are partly undone downstream; anti-writers exist, so unsigned (absolute-value) rankings put negative writers first | McGrath et al. 2023 erasure [read in part]; Rushing & Nanda 2024 (self-repair "imperfect" and "noisy") [abstract]; Gurnee et al. 2024 suppression neurons [read in part]; Hanna et al. 2024 fn. on signed scores and Zhang & Nanda 2024 (probability misses negative components) (circuit_evaluation.md) | not measured in our dense runs | writing-against expert family; RelP below 0 in 11 cells; Phase 4: an expert knockout loses only 0.30-0.47 of the expert's own direct write (Qwen3, Mixtral L20E000) | none known |
| D8 | Observational statistics are not causal use | Antverg & Belinkov 2022 (probe rankings "not the same" as used information) [abstract]; Lasri et al. 2022 (usage-based probing) [abstract]; Lepori et al. 2024 (decodable after layer 7, no causal effect found) [read in part] | - | routing frequency / weight top-20 share 0.01-0.34 with exhaustive patching | routing statistics are the MoE form of this drawback (Engmann et al.) |
| D9 | Exhaustive single patches are a noisy, incomplete reference | Miller et al. 2024 (faithfulness metrics not robust); MIB ("exact patching does not always perform best") (circuit_evaluation.md); Zhang & Nanda 2024 (metric / corruption sensitivity) | dense bf16 noise floor about 1/3 of Qwen3-30B-A3B's (Phase 9) | Qwen3 floor 0.20 logits; routing near-ties | **amplified** in MoE by routing near-ties |
| D10 | Different attribution methods give different circuits | Li & Subramani 2026: EAP-IG vs RelP Spearman 0.36, Jaccard 0.23 (components) / 0.16 (neurons), less than two tasks' EAP-IG circuits (0.56) [read in part] | method orders on the tests (Kendall W 0.67-0.75 over models) | same | none |

Two items from the plan's draft drawback table (`docs/relp_moe_phase11_plan.md` section 9 W4) are now backed by dense citations: "one-point
linearisation misses thresholded early sites" (D1: Marks et al., Nanda, Zhang & Wang, Li & Subramani) and "single-unit patches miss
coalitions" (D3: Zhang & Nanda §5, Lakretz, Lepori, Heimersheim & Nanda). "Tests disagree by design" (D5) and "RelP fails on binding" (D2:
dense evidence for the mechanism, ours for the measurement) also hold for dense models.

---

## 3. Annotated entries by topic

### 3.1 Agreement and grammatical number

- **Lakretz, Kruszewski, Desbordes, Hupkes, Dehaene, Baroni 2019.** The emergence of number and syntax units in LSTM language models. NAACL 2019.
  arXiv 1903.07435. **[read in part: abstract, §1, Table 2, §4.1-4.2, §5]**. Single-unit zero ablation over all 1,300 units of a 2-layer LSTM:
  "Two units were found to have exceptional effect", the only units "whose ablation consistently brought network performance to around chance
  level in the more difficult incongruent conditions" (776 plural, 988 singular). §4.2: "Performance on the easier NA-tasks (Simple, Adv, 2Adv)
  was not impaired by single-unit ablations", number is "redundantly encoded in a more distributed way"; ablating 10 short-range units (or 12
  with the long-range ones) together lowers performance vs 1,000 random equal-size ablations (p < 0.01). Relation: few writer units for the hard
  cases (finding 2, 6); redundancy that single-unit tests miss (finding 1c, D3).
- **Finlayson, Mueller, Gehrmann, Shieber, Linzen, Belinkov 2021.** Causal Analysis of Syntactic Agreement Mechanisms in Neural Language Models.
  ACL-IJCNLP 2021. arXiv 2106.06087. **[read in part: abstract, §6, §7]**. Swap-number intervention, natural indirect effect of single
  neurons (top 5 % per layer). §6: for adjacent subject-verb structures "NIEs continually increase in higher layers"; for separated ones "NIEs
  peak at layer 0 and (more notably) in the upper-middle layers"; randomly initialised GPT-2: effects "peak at layer 0 ... at values perhaps too
  small to be meaningful". Larger models "more distributed across neurons". The neuron position is not stated in the sections read. Relation:
  partial agreement with the layer-0 site (finding 1b; contrast 3 in 1.3); size trend (finding 6).
- **Mueller, Xia, Linzen 2022.** Causal Analysis of Syntactic Agreement Neurons in Multilingual Language Models. CoNLL 2022. arXiv 2210.14328.
  **[read in part: abstract, §3 end, §4.1, §4.3 Table 2]**. "two distinct layer-wise effect patterns and two distinct sets of neurons ...
  depending on whether the subject and verb are separated"; share of neurons needed for the total effect on simple agreement: BERT 1.0 %,
  mBERT 1.0 %, GPT-2 17.5 %, XGLM 4.5 % (English). Relation: sizes (finding 6); the adjacent / separated split.
- **Lasri, Pimentel, Lenci, Poibeau, Cotterell 2022.** Probing for the Usage of Grammatical Number. ACL 2022. arXiv 2204.08831. **[abstract]**
  (+ grep of §4-5). BERT "relies on a linear encoding of grammatical number", "a separate encoding ... for nouns and verbs", transfer layers
  identified by amnesic probing. Relation: number at the noun is a used, linear feature (finding 1a); usage vs encoding (D8).
- **Hao & Linzen 2023**, **Brinkmann et al. 2025**, **Africa 2025**: see `early_experts.md` 2.4.
- **Ferrando & Costa-jussà 2024.** On the Similarity of Circuits across Languages: a Case Study on the Subject-verb Agreement Task. Findings of
  EMNLP 2024. arXiv 2410.06496. **[read in part: abstract, §3-4]**. Gemma 2B: residual patching at the subject "in early layers causes the verb
  prediction to aggressively change"; transfer to the last position by head L13H7; "most of the direct contribution ... is carried by downstream
  MLPs, specifically MLP14, MLP15, MLP16, and most notably MLP13"; "The contribution of MLP13 to the logit difference is led by a single neuron
  (2069)", which writes plural forms on positive and singular forms on negative activation; a head L17H7 "contributes negatively". Relation:
  findings 1a, 2 (one late neuron; an anti-writer head).
- **Yao, Boguraev, Pimentel, Mahowald 2026.** The Emergence and Sparsification of a Syntactic Circuit. arXiv 2610.33299 (v1 23 Oct 2026;
  EMNLP 2026 per `relp_rules.md`, venue not on the v1 PDF). **[read in part: abstract, §1, §3.2-3.4, §4.2, §5.2, App. F.2, F.3]**. pythia-1b and
  10 seeds of pythia-410m across training. Neurons ranked by **RelP at the subject position**, validated by necessity and sufficiency
  (mean-ablation based); k50 = smallest top-k with min(necessity, sufficiency) >= 50 %; circuits sparsify during training (pythia-1b k50 42 ->
  21 neurons). Final circuit: 18 neurons + head L13H7 (10 neurons at the subject in L1-L12, 8 readout neurons in L14-L15), 78 % necessary, 83 %
  sufficient (scope: 83 % / 88 %). Footnote 9 / App. F.2: "We omit the subject L0 MLP from the scope as MLP ablation there is globally
  destructive. We take this as evidence that the L0 MLP may be responsible for constructing the number feature with our circuit responsible for
  transporting the feature to readout"; Table 12: L0 mean ablation at the subject raises cross-entropy 4.05 -> 4.86 (+0.82 nats; WikiText
  +0.83), L5 -0.01. Readout: "pro-agreement neurons C_P promote the correct verb continuations, while anti-agreement neurons C_N seem to oppose
  agreement". Relation: the closest dense analogue of our SVA picture (findings 1a-1c, 2, 6); a dense case where the first MLP is necessary
  (like our Llama, unlike our Mistral family); they exclude L0 from the RelP-ranked circuit rather than testing RelP there (so their use of RelP
  neither confirms nor contradicts our early-site miss).
- **Lepori, Serre, Pavlick 2024.** Uncovering Intermediate Variables in Transformers using Circuit Probing. COLM 2024. arXiv 2311.04354.
  **[read in part: abstract, §5 footnote 8, App. U.2]**. GPT-2 Small / Medium: "We fail to identify a circuit that computes subject-verb
  agreement dependencies"; App. U.2: "We do not find any particular circuits that drop subject-verb agreement performance substantially when
  ablated ... This might indicate that multiple circuits across several blocks are redundantly computing the syntactic number of the subject
  noun"; probing accuracy rises after layer 7 while "our causal analysis does not provide strong evidence of this". Relation: redundancy of
  number (finding 1c, D3); decodable vs used (D8).
- **Arora, Jurafsky, Potts 2024.** CausalGym: Benchmarking causal interpretability methods on linguistic tasks. ACL 2024. arXiv 2402.12560.
  **[read in part: abstract, §1]**. Pythia 14M-6.9B, SyntaxGym tasks incl. agreement; DAS best; NPI and filler-gap mechanisms need "multi-step
  movement of information" and "emerge in discrete stages". Relation: source of the agreement templates used by Yao et al.; marginal here.
- **Marks, Rager, Michaud, Belinkov, Bau, Mueller 2025.** Sparse Feature Circuits. ICLR 2025. arXiv 2403.19647. **[read in part: §3 node IE,
  App. C.1, App. H]** (also read in full for `ig_methods.md`). §3: AtP "accurately estimates IEs for SAE features and SAE errors, with the
  exception of nodes in the layer 0 MLP and early residual stream layers, where IE_atp underestimates the true IE. We find that IE_ig
  significantly improves accuracy"; App. C.1: "The models detect the subject's number at the subject position in early layers. In later layers,
  these noun number detectors become inputs to verb number promoters". Relation: findings 1a, 3a; D1.
- **Arora, Wu, Steinhardt, Schwettmann 2026** (RelP neuron circuits, ~200 neurons): see `ig_methods.md` 2.3 and `circuit_evaluation.md` 1.2;
  reproduced by us on Llama-3.1-8B (`results/sections/relp_moe_p10_llama.md`). Relation: findings 3a (contrast 4), 6.

### 3.2 Early layers: extended embedding, detokenisation, factual-recall sites, sinks

- **Lad, Lee, Gurnee, Tegmark 2024.** The Remarkable Robustness of LLMs: Stages of Inference? arXiv 2406.19384 (v3 16 Jun 2025, "Preprint.
  Under review."). **[read in part: abstract, §1, §3 end, §4.1, §4.3, §4.4]**. Four stages: "(1) detokenization ... (2) feature engineering ...
  (3) prediction ensembling ... (4) residual sharpening, where irrelevant features are suppressed". "Intervening on the first layer is
  catastrophic for model performance for every model, regardless of size or model family"; "the first layer is not a normal layer, but rather an
  extension of the embedding ... It is only a function of the current token" (§4.1). Prediction neurons "begin to appear around the midpoint",
  then are "overtaken by suppression neurons"; "a sharp rise in suppression neurons near the end of the network" (§4.3-4.4; 16 models).
  Relation: the stage frame for findings 1b and 2; first-layer necessity at the whole-layer, all-position scale (finding 1c).
- **McDougall et al. 2023** (effective embedding MLP0(W_E)), **Kaplan et al. 2025**, **Feucht et al. 2024**, **Gurnee et al. 2023** (detokenisation in
  superposition), **Hanna et al. 2023** (MLP0 depends on token embeddings), **Poonia & Jain 2025**: see `early_experts.md` 2.3.
- **Nanda, Rajamanoharan, Kramár, Shah 2023.** Fact Finding: Attempting to Reverse-Engineer Factual Recall on the Neuron Level (Post 1).
  Alignment Forum, 23 Dec 2023. **[read in part, via fetch]**. Early MLPs perform "a Boolean AND (aka detokenization) on the raw tokens to output
  this multi-token embedding"; candidate single-step mechanism: neurons whose GELU would "simulate a Boolean AND for e.g. prev==Michael &&
  curr==Jordan"; "MLPs 2 to 6 on the final name token map the concatenated tokens to a linear representation of the athlete's sport";
  "Attention layers 2 onwards can be ablated, as can MLP layer 1"; "sometimes it's distributed, involving many components". Relation: an AND /
  threshold description of the early subject site in a dense model (finding 1d); a dense case where one early MLP is redundant (1c).
- **Meng, Bau, Andonian, Belinkov 2022.** Locating and Editing Factual Associations in GPT (ROME). NeurIPS 2022. arXiv 2202.05262. **[read in
  part: §2.2, Fig. 2 captions]**. "Strong causality at a 'late site' in the last layers at the last token is unsurprising, but strongly causal
  states at an 'early site' in middle layers at the last subject token is a new discovery"; "MLP contributions peak at AIE 6.6%, while attention
  at the last subject token is only AIE 1.6%"; MLP effects are for "a run of 10 MLP lookups". Relation: two sites (finding 1a); location contrast
  (1.3 item 1).
- **Geva, Bastings, Filippova, Globerson 2023.** Dissecting Recall of Factual Associations in Auto-Regressive Language Models. EMNLP 2023. arXiv
  2304.14767. **[abstract]** (+ `early_experts.md`, §6.3). Three steps: subject enrichment "driven by the early MLP sublayers", relation
  propagation, attribute extraction "typically done via attention heads". Relation: early subject site + late read-out (finding 1a).
- **Zhang & Nanda 2024.** Towards Best Practices of Activation Patching. ICLR 2024. arXiv 2309.16042. **[read in part: fn. 1, §5, §6]** (read in
  full for `circuit_evaluation.md`). Fn. 1: "The effects on the first 3 layers are large simply because MLP0 has significant influence on the
  model's outputs in GPT-2, regardless of the task". §5 (MLPs at the last subject token, GPT-2 XL): "sliding window patching typically provides
  at least 20% more peak effect than the summation method"; "for single-layer patching, the peak at layer 15 is fairly weak"; §6: a window "may
  jointly perform a crucial piece of computation, such as a major boost to the logit of the correct token, which no individual layer can
  single-handedly achieve". Relation: the closest dense precedent for the threshold game (finding 1d, D3); they treat it as an artefact to be
  careful about, we measure it.
- **Sun, Chen, Kolter, Liu 2024.** Massive Activations in Large Language Models. COLM 2024 [venue unverified here]. arXiv 2402.17762. **[read in
  part: §1, §2, §3 (Table 3)]**. Massive activations sit at "the starting token, and the first period (.) or newline token"; in LLaMA2-7B they
  "first appear in layer 2 and remain nearly constant values until layer 30"; "setting merely four massive activations (out of millions of
  activations) to zero would result in catastrophic collapse in model performance. Further, setting them to their mean values does not hurt the
  model, suggesting their role is equivalent to simple constant biases" (WikiText perplexity 5.47 -> inf under zero, 5.47 under mean). Relation:
  the dense mechanism behind finding 5 (zero vs mean baseline) and D6.
- **Yu, Wang, Shan, Reed, Wan 2024.** The Super Weight in Large Language Models. arXiv 2411.07191. **[read in part: abstract, §1, §3.1 table]**.
  "Pruning as few as a single parameter can destroy an LLM's ability to generate text"; "the super weight is always found in the mlp.down_proj
  weight, always in an early layer"; it creates the "super activation" of Sun et al.; coordinates include Llama-7B layer 2, Llama2-7B layer 1 and
  **Mistral-7B v0.1 layer 1** (down_proj [2070, 7310]). Relation: D6; Mixtral's layer-1 super expert (Su et al.; `early_experts.md` Q3) sits where
  its dense parent Mistral-7B has its super weight (both indices appear 0-based; our inference, consistent with the upcycling account).
- **Kovaleva, Kulshreshtha, Rogers, Rumshisky 2021.** BERT Busters: Outlier Dimensions that Disrupt Transformers. Findings of ACL 2021. arXiv
  2105.06990. **[abstract]**. Outliers in LayerNorm scale and bias; "disabling them significantly degrades both the MLM loss and the downstream
  task performance"; also in GPT-2. Relation: D6.
- **Xiao et al. 2024** (attention sinks): see `docs/ext3_literature_review.md` §1. Relation: D6 (first-token units carry model-wide function).

### 3.3 Late answer-writing components, suppression, self-repair

- **Geva, Caciularu, Wang, Goldberg 2022.** Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space.
  EMNLP 2022. arXiv 2203.14680. **[abstract]**. FFN output as "an additive update" to the token distribution, decomposable into sub-updates
  that are "often human-interpretable" when "promoting concepts". Relation: late writers (finding 2).
- **Gurnee, Horsley, Guo, Kheirkhah, Sun, Hathaway, Nanda, Bertsimas 2024.** Universal Neurons in GPT2 Language Models. arXiv 2401.12181 (TMLR
  2024 per `early_experts.md`, unverified). **[read in part: §5.1-5.2]**. "after about the halfway point in the model, prediction neurons become
  increasingly prevalent until the very end of the network where there is a sudden shift towards a much larger number of suppression neurons"
  (also in five Pythia models); "late feed-forward (MLP) layers build predictions by both promoting and suppressing concepts in the vocabulary
  space"; suppression neurons tie to McGrath et al.'s self-repair. Relation: late writers and the writing-against family (finding 2, D7).
- **McGrath, Rahtz, Kramár, Mikulik, Legg 2023.** The Hydra Effect: Emergent Self-repair in Language Model Computations. arXiv 2307.15771.
  **[read in part: abstract, §1, §4 results, §6]**. Chinchilla 7B, CounterFact. "a counterbalancing function of late MLP layers that act to
  downregulate the maximum-likelihood token"; "early layer ablations have large total effects but almost no direct effect ... whereas very late
  layers only have non-negligible direct effect"; Hydra effect and erasure "restore approximately 70% of the reduction in token logits"; for
  attribution: "is the responsible component the attention layer that has the effect in the intact network, or the circuits that act to
  compensate following ablation?"; direct-effect readings are compromised "if the output ... is guaranteed to be partially undone by an erasure
  MLP". Relation: the early-indirect / late-direct split of findings 1-2; D3, D7.
- **Rushing & Nanda 2024.** Explorations of Self-Repair in Language Models. ICML 2024. arXiv 2402.15390. **[abstract]**. Self-repair across
  families when ablating heads on the training distribution; "imperfect" and "noisy (sometimes overcorrecting)"; mechanisms: final LayerNorm
  scaling and "sparse sets of neurons implementing Anti-Erasure". Relation: D7.
- **McDougall, Conmy, Rushing, McGrath, Nanda 2023.** Copy Suppression. arXiv 2310.04625. **[abstract]** (+ App. I via `early_experts.md`).
  GPT-2 Small L10H7 suppresses tokens that earlier layers predict and that appear in context; "Copy suppression leads to self-repair"; explains
  "39% of the behavior in a narrow task". Relation: anti-writers (finding 2, D7).
- **Wang, Variengien, Conmy, Shlegeris, Steinhardt 2023.** Interpretability in the Wild (IOI). ICLR 2023. arXiv 2211.00593. **[read in part: §3
  overview, §3.4]**. 26 heads, "1.1% of the total number of (head, token position) pairs"; "Negative Name Mover Heads ... write in the opposite
  direction of the Name Mover Heads, thus decreasing the confidence"; "knocking out each MLP individually led to good task performance, except
  for the first layer"; knocking out all name movers costs "only 5%" because Backup Name Mover Heads take over. Relation: D3, D7; finding 1c
  (MLP0 necessary in IOI); finding 6 (size).
- **Stolfo, Wu, Gurnee, Belinkov, Song, Sachan, Nanda 2024.** Confidence Regulation Neurons in Language Models. NeurIPS 2024. arXiv 2406.16254.
  **[abstract]**. Entropy neurons "influence the final layer normalization (LayerNorm) scale to effectively scale down the logits" by
  "writing onto an unembedding null space"; token-frequency neurons shift the output "towards or away from the unigram distribution".
  Relation: late units whose effect is not a direct write (a caution for DLA-type readings of our late experts; D7).
- **Chughtai, Cooney, Nanda 2024.** Summing Up the Facts: Additive Mechanisms Behind Factual Recall in LLMs. arXiv 2402.07321 (NeurIPS 2023
  ATTRIB workshop per arXiv comments). **[abstract]**. "several distinct, independent, and qualitatively different mechanisms that additively
  combine"; "Each mechanism's contribution may be insufficient alone". Relation: additive (ADDER) structure at the answer; contrasts with the
  superadditive early site (finding 1d), where the units are not additive in logits.

### 3.4 Attribution failures and test disagreements in dense models

- **Nanda 2023.** Attribution Patching: Activation Patching At Industrial Scale. Blog post (page dated "Feb 4"). **[read in part, via fetch:
  "Big activations"]** (read in full for `ig_methods.md`). "It works badly for residual streams and MLP0, well for everything else"; "as far as I
  can tell in GPT-2 Small, MLP0 acts significantly as an extended embedding"; embeddings "presumably have more of a discrete than continuous
  structure", so "a linear approximation seems unlikely to work there". Relation: finding 3a, D1.
- **Kramár, Lieberum, Shah, Nanda 2024.** AtP*. arXiv 2403.00745. **[read in part: abstract, §3.1]** (read in full for `ig_methods.md`). "two
  classes of failure modes of AtP which lead to significant false negatives": a pre-activation "in a flat region of the activation function (e.g.
  produces a saturated attention weight)" at one endpoint, and "cancellation between direct and indirect effects" where "a small multiplicative
  approximation error ... due to non-linearities such as GELU and softmax" makes the estimate "orders of magnitude smaller". Fixes: recompute
  QK; GradDrop. Relation: D1, D2.
- **Zhang & Wang 2026.** When Attribution Patching Lies: Diagnosis and a Second-Order Correction. arXiv 2606.09899. **[read in part, via fetch:
  §3.3, §4.2, App. B.2]** (+ `ig_methods.md`). "the network-level Hessian exceeds local curvature by 22-66x"; Pythia-410M IOI: error "sharply
  concentrates in the IOI-circuit layers (11-15)"; App. B.2 (GPT-2): "median L3-hat decreases monotonically from 0.065 (L0) to 0.0001 (L11)" (a
  third-order Hessian-Lipschitz estimate, i.e. curvature, not the attribution error itself). Relation: D1 (largest higher-order terms at layer 0
  in GPT-2; but the measured error peak is task-dependent).
- **Jafari, Eberle, Khakzar, Nanda 2025.** RelP. NeurIPS 2025 MechInterp workshop. arXiv 2508.21258. **[read in part: §4 qualitative results,
  Figure 2 caption]** (read in full for `ig_methods.md`). Cites Nanda: AtP "performs poorly on MLP0, since this layer in GPT-2 Small functions as
  an 'extended embedding'"; Figure 2: "RelP shows notably better alignment in the residual stream and at MLP0, where AtP's estimates are less
  reliable" (GPT-2 Small, IOI). Relation: contrast for finding 3a (1.3 item 2). The novelty question is L1's (`docs/lit/relp_drawback_novelty.md`).
- **Li & Subramani 2026.** How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits. Sci-FM workshop
  at COLM 2026 (on the v3 PDF). arXiv 2605.08348. **[read in part: abstract, §1, results "Different attribution methods find different
  circuits", discussion]**. Dense Gemma 2, Llama 3.2, Qwen3 (five models), six tasks, component- and neuron-level circuits from EAP-IG and
  RelP. "EAP-IG and RelP scores are only weakly correlated (mean Spearman rho = 0.36 ...), and their circuits for the same task overlap with a
  Jaccard index of only 0.23 at the component level and 0.16 at the neuron level"; "EAP-IG draws more from earlier layers than RelP"; "circuits
  obtained by different attribution methods will have qualitatively different structures". No ground truth (neither method is checked against
  exact patching). Relation: dense corroboration of finding 3a's direction (IG finds earlier units); D10. Correction to the task brief: the paper
  is about consistency / specificity; the EAP-IG vs RelP disagreement is one of its results, not its topic.
- **Ameisen, Lindsey, Pearce, Gurnee, Turner, Chen, Citro, ... , Olah, Batson 2025.** Circuit Tracing: Revealing Computational Graphs in
  Language Models. Transformer Circuits Thread, 27 Mar 2025. **[read in part, via fetch: "The Local Replacement Model", "Limitations"]**.
  "Because attention patterns and normalization denominators are frozen", feature-feature effects are linear for a given input; limitation
  "Missing attention circuits": "our graphs do not attempt to explain how the model's attention patterns were formed"; "We don't explain how
  attention patterns are computed by QK-circuits"; graphs "account for the information which flows from one token position to another, but not
  why the model moved that information". Relation: finding 3b, D2 (RelP freezes the same quantities).
- **Edin, Christensen, Csordás, Ruotsalo, Wu, Maistro, Huang, Maaløe 2025.** Correcting Gradient-Based Circuit Localization via
  Interaction-Aware Backpropagation (GIM). arXiv 2505.17630 (v4 2026). **[abstract]**. "Most existing methods assume components act
  independently"; "softmax redistribution causes gradients for influential attention scores to vanish". Relation: D2, D3.
- **Antverg & Belinkov 2022.** On the Pitfalls of Analyzing Individual Neurons in Language Models. ICLR 2022. arXiv 2110.07483. **[abstract]**.
  Probe-based neuron rankings focus "on encoded information, rather than information that is used by the model. We show that these are not the
  same." Relation: D8 (the dense form of "routing statistics are not attributions").
- Circuit-test theory and dense evidence (Heimersheim & Nanda 2024; Miller et al. 2024; Chen et al. 2025; Li & Janson 2024; Gao et al. 2025;
  Geng et al. 2026; Shi et al. 2024; Vaidyanathan et al. 2026; Mueller 2024; MIB): see `circuit_evaluation.md` 1.5-1.6, 6.4. Hanna et al. 2024
  (EAP-IG; signed scores footnote), Syed et al. 2024, Hase et al. 2023: see `ig_methods.md` 2.3 and `early_experts.md` 2.3.

### 3.5 Binding (dense mechanism behind finding 3b)

- **Gur-Arieh, Geva, Geiger 2026.** Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context. ICLR 2026. arXiv 2510.06182.
  **[read in part, via fetch: abstract, §2, §3.2-3.3, App. B.5]**. Positional, lexical and reflexive mechanisms; a causal model of all three
  "estimates next token distributions with 95% agreement"; "information used to retrieve a bound entity is accumulated in the last token residual
  stream across a subset of layers" (layers 16-18 in their Figure 2 model); attention knockout from the last token to the query entity in layers
  11-16 drops accuracy "from 98% to 37%"; Llama, Gemma, Qwen, 2B-72B, ten binding tasks. Relation: binding retrieval depends on where attention
  goes, which RelP freezes (finding 3b, D2).
- **Feng & Steinhardt 2024.** How do Language Models Bind Entities in Context? arXiv 2310.17191 (ICLR 2024 [venue unverified here; the arXiv
  page lists none]). **[abstract]**. "binding ID vectors" attached to entities and attributes. Relation: same.

### 3.6 Circuit size in dense models (finding 6)

Counts quoted in 1.1 row 6: Arora et al. 2026 (~200 neurons; reproduced), Yao et al. 2026 (18 neurons + 1 head), Mueller et al. 2022 (1-17.5 %
of neurons), Lakretz et al. 2019 (2 units), Wang et al. 2023 (26 heads, 1.1 %), Conmy et al. 2023 (68 of 32,000 edges; `ig_methods.md`), Gao et
al. 2025 (16-fold smaller in weight-sparse models; `circuit_evaluation.md`). No dense paper compares neuron counts between a dense model and an
MoE derived from it; our Mistral-7B / Mixtral and Llama-3-8B-Instruct / LLaMA-MoE comparisons are the only ones we know.

---

## 4. BibTeX

Keys follow `docs/lit/references.bib` where the work is already there (marked "in references.bib") and `docs/lit/circuit_evaluation.md` /
`early_experts.md` otherwise; new keys are marked "new". This block does not edit `references.bib`.

```bibtex
% in references.bib
@inproceedings{lakretz2019number,
  title     = {The emergence of number and syntax units in {LSTM} language models},
  author    = {Lakretz, Yair and Kruszewski, German and Desbordes, Theo and Hupkes, Dieuwke and Dehaene, Stanislas and Baroni, Marco},
  booktitle = {Proceedings of NAACL-HLT}, year = {2019}, eprint = {1903.07435}, archivePrefix = {arXiv}
}
% in references.bib
@inproceedings{finlayson2021causal,
  title     = {Causal Analysis of Syntactic Agreement Mechanisms in Neural Language Models},
  author    = {Finlayson, Matthew and Mueller, Aaron and Gehrmann, Sebastian and Shieber, Stuart and Linzen, Tal and Belinkov, Yonatan},
  booktitle = {Proceedings of ACL-IJCNLP}, year = {2021}, eprint = {2106.06087}, archivePrefix = {arXiv}
}
% in references.bib
@inproceedings{mueller2022multilingual,
  title     = {Causal Analysis of Syntactic Agreement Neurons in Multilingual Language Models},
  author    = {Mueller, Aaron and Xia, Yu and Linzen, Tal},
  booktitle = {Proceedings of CoNLL}, year = {2022}, eprint = {2210.14328}, archivePrefix = {arXiv}
}
% in references.bib
@inproceedings{lasri2022probing,
  title     = {Probing for the Usage of Grammatical Number},
  author    = {Lasri, Karim and Pimentel, Tiago and Lenci, Alessandro and Poibeau, Thierry and Cotterell, Ryan},
  booktitle = {Proceedings of ACL}, year = {2022}, eprint = {2204.08831}, archivePrefix = {arXiv}
}
% in references.bib
@inproceedings{ferrando2024similarity,
  title     = {On the Similarity of Circuits across Languages: a Case Study on the Subject-verb Agreement Task},
  author    = {Ferrando, Javier and Costa-juss{\`a}, Marta R.},
  booktitle = {Findings of EMNLP}, year = {2024}, eprint = {2410.06496}, archivePrefix = {arXiv}
}
% in references.bib (venue there: EMNLP 2026; not on the v1 PDF)
@inproceedings{yao2026emergence,
  title     = {The Emergence and Sparsification of a Syntactic Circuit},
  author    = {Yao, Qing and Boguraev, Sasha and Pimentel, Tiago and Mahowald, Kyle},
  booktitle = {Proceedings of EMNLP}, year = {2026}, eprint = {2610.33299}, archivePrefix = {arXiv}
}
% new
@inproceedings{lepori2024circuitprobing,
  title     = {Uncovering Intermediate Variables in Transformers using Circuit Probing},
  author    = {Lepori, Michael A. and Serre, Thomas and Pavlick, Ellie},
  booktitle = {Conference on Language Modeling (COLM)}, year = {2024}, eprint = {2311.04354}, archivePrefix = {arXiv}
}
% new
@inproceedings{arora2024causalgym,
  title     = {{CausalGym}: Benchmarking causal interpretability methods on linguistic tasks},
  author    = {Arora, Aryaman and Jurafsky, Dan and Potts, Christopher},
  booktitle = {Proceedings of ACL}, year = {2024}, eprint = {2402.12560}, archivePrefix = {arXiv}
}
% in references.bib
@inproceedings{marks2025sparse,
  title     = {Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models},
  author    = {Marks, Samuel and Rager, Can and Michaud, Eric J. and Belinkov, Yonatan and Bau, David and Mueller, Aaron},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2025}, eprint = {2403.19647}, archivePrefix = {arXiv}
}
% in references.bib
@misc{lad2024stages,
  title  = {The Remarkable Robustness of {LLMs}: Stages of Inference?},
  author = {Lad, Vedang and Lee, Jin Hwa and Gurnee, Wes and Tegmark, Max},
  year   = {2024}, eprint = {2406.19384}, archivePrefix = {arXiv}, note = {v3, 2025}
}
% in references.bib
@misc{nanda2023factfinding,
  title        = {Fact Finding: Attempting to Reverse-Engineer Factual Recall on the Neuron Level (Post 1)},
  author       = {Nanda, Neel and Rajamanoharan, Senthooran and Kram{\'a}r, J{\'a}nos and Shah, Rohin},
  year         = {2023}, howpublished = {AI Alignment Forum, 23 December 2023}
}
% in references.bib
@inproceedings{meng2022rome,
  title     = {Locating and Editing Factual Associations in {GPT}},
  author    = {Meng, Kevin and Bau, David and Andonian, Alex and Belinkov, Yonatan},
  booktitle = {Advances in Neural Information Processing Systems}, year = {2022}, eprint = {2202.05262}, archivePrefix = {arXiv}
}
% in references.bib
@inproceedings{geva2023dissecting,
  title     = {Dissecting Recall of Factual Associations in Auto-Regressive Language Models},
  author    = {Geva, Mor and Bastings, Jasmijn and Filippova, Katja and Globerson, Amir},
  booktitle = {Proceedings of EMNLP}, year = {2023}, eprint = {2304.14767}, archivePrefix = {arXiv}
}
% in references.bib
@inproceedings{zhang2024patching,
  title     = {Towards Best Practices of Activation Patching in Language Models: Metrics and Methods},
  author    = {Zhang, Fred and Nanda, Neel},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2024}, eprint = {2309.16042}, archivePrefix = {arXiv}
}
% in references.bib
@misc{sun2024massive,
  title  = {Massive Activations in Large Language Models},
  author = {Sun, Mingjie and Chen, Xinlei and Kolter, J. Zico and Liu, Zhuang},
  year   = {2024}, eprint = {2402.17762}, archivePrefix = {arXiv}
}
% in references.bib
@misc{yu2024superweight,
  title  = {The Super Weight in Large Language Models},
  author = {Yu, Mengxia and Wang, De and Shan, Qi and Reed, Colorado J. and Wan, Alvin},
  year   = {2024}, eprint = {2411.07191}, archivePrefix = {arXiv}
}
% new
@inproceedings{kovaleva2021bertbusters,
  title     = {{BERT} Busters: Outlier Dimensions that Disrupt Transformers},
  author    = {Kovaleva, Olga and Kulshreshtha, Saurabh and Rogers, Anna and Rumshisky, Anna},
  booktitle = {Findings of ACL}, year = {2021}, eprint = {2105.06990}, archivePrefix = {arXiv}
}
% new
@inproceedings{geva2022ffn,
  title     = {Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space},
  author    = {Geva, Mor and Caciularu, Avi and Wang, Kevin Ro and Goldberg, Yoav},
  booktitle = {Proceedings of EMNLP}, year = {2022}, eprint = {2203.14680}, archivePrefix = {arXiv}
}
% in references.bib
@misc{gurnee2024universal,
  title  = {Universal Neurons in {GPT2} Language Models},
  author = {Gurnee, Wes and Horsley, Theo and Guo, Zifan Carl and Kheirkhah, Tara Rezaei and Sun, Qinyi and Hathaway, Will and Nanda, Neel and Bertsimas, Dimitris},
  year   = {2024}, eprint = {2401.12181}, archivePrefix = {arXiv}
}
% key from circuit_evaluation.md
@misc{mcgrath2023hydra,
  title  = {The Hydra Effect: Emergent Self-repair in Language Model Computations},
  author = {McGrath, Thomas and Rahtz, Matthew and Kramar, Janos and Mikulik, Vladimir and Legg, Shane},
  year   = {2023}, eprint = {2307.15771}, archivePrefix = {arXiv}
}
% key from circuit_evaluation.md
@inproceedings{rushing2024explorations,
  title     = {Explorations of Self-Repair in Language Models},
  author    = {Rushing, Cody and Nanda, Neel},
  booktitle = {International Conference on Machine Learning (ICML)}, year = {2024}, eprint = {2402.15390}, archivePrefix = {arXiv}
}
% in references.bib
@misc{mcdougall2023copy,
  title  = {Copy Suppression: Comprehensively Understanding an Attention Head},
  author = {McDougall, Callum and Conmy, Arthur and Rushing, Cody and McGrath, Thomas and Nanda, Neel},
  year   = {2023}, eprint = {2310.04625}, archivePrefix = {arXiv}
}
% in references.bib
@inproceedings{wang2023interpretability,
  title     = {Interpretability in the Wild: a Circuit for Indirect Object Identification in {GPT-2} Small},
  author    = {Wang, Kevin and Variengien, Alexandre and Conmy, Arthur and Shlegeris, Buck and Steinhardt, Jacob},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2023}, eprint = {2211.00593}, archivePrefix = {arXiv}
}
% new
@inproceedings{stolfo2024confidence,
  title     = {Confidence Regulation Neurons in Language Models},
  author    = {Stolfo, Alessandro and Wu, Ben and Gurnee, Wes and Belinkov, Yonatan and Song, Xingyi and Sachan, Mrinmaya and Nanda, Neel},
  booktitle = {Advances in Neural Information Processing Systems}, year = {2024}, eprint = {2406.16254}, archivePrefix = {arXiv}
}
% new
@misc{chughtai2024summing,
  title  = {Summing Up the Facts: Additive Mechanisms Behind Factual Recall in {LLMs}},
  author = {Chughtai, Bilal and Cooney, Alan and Nanda, Neel},
  year   = {2024}, eprint = {2402.07321}, archivePrefix = {arXiv}, note = {NeurIPS 2023 ATTRIB workshop}
}
% in references.bib
@misc{nanda2023attribution,
  title        = {Attribution Patching: Activation Patching At Industrial Scale},
  author       = {Nanda, Neel},
  year         = {2023}, howpublished = {\url{https://www.neelnanda.io/mechanistic-interpretability/attribution-patching}}
}
% in references.bib
@misc{kramar2024atp,
  title  = {{AtP*}: An efficient and scalable method for localizing {LLM} behaviour to components},
  author = {Kram{\'a}r, J{\'a}nos and Lieberum, Tom and Shah, Rohin and Nanda, Neel},
  year   = {2024}, eprint = {2403.00745}, archivePrefix = {arXiv}
}
% in references.bib
@article{zhang2026attribution,
  title   = {When Attribution Patching Lies: Diagnosis and a Second-Order Correction},
  author  = {Zhang, Luyang and Wang, Jialu},
  journal = {arXiv preprint arXiv:2606.09899}, year = {2026}
}
% in references.bib
@inproceedings{jafari2025relp,
  title     = {{RelP}: Faithful and Efficient Circuit Discovery via Relevance Patching},
  author    = {Rezaei Jafari, Farnoush and Eberle, Oliver and Khakzar, Ashkan and Nanda, Neel},
  booktitle = {NeurIPS 2025 Workshop on Mechanistic Interpretability}, year = {2025}, eprint = {2508.21258}, archivePrefix = {arXiv}
}
% in references.bib (venue on the v3 PDF: Sci-FM workshop at COLM 2026)
@article{li2026much,
  title   = {How Much Do Circuits Tell Us? Measuring the Consistency and Specificity of Language Model Circuits},
  author  = {Li, Michael and Subramani, Nishant},
  journal = {arXiv preprint arXiv:2605.08348}, year = {2026}
}
% in references.bib
@article{ameisen2025circuit,
  title   = {Circuit Tracing: Revealing Computational Graphs in Language Models},
  author  = {Ameisen, Emmanuel and Lindsey, Jack and Pearce, Adam and Gurnee, Wes and Turner, Nicholas L. and Chen, Brian and Citro, Craig and Abrahams, David and Carter, Shan and Hosmer, Basil and others},
  journal = {Transformer Circuits Thread}, year = {2025},
  url     = {https://transformer-circuits.pub/2025/attribution-graphs/methods.html}
}
% in references.bib
@misc{edin2025gim,
  title  = {Correcting Gradient-Based Circuit Localization via Interaction-Aware Backpropagation},
  author = {Edin, Joakim and Christensen, Casper L. and Csord{\'a}s, R{\'o}bert and Ruotsalo, Tuukka and Wu, Zhengxuan and Maistro, Maria and Huang, Jing and Maal{\o}e, Lars},
  year   = {2025}, eprint = {2505.17630}, archivePrefix = {arXiv}
}
% new
@inproceedings{antverg2022pitfalls,
  title     = {On the Pitfalls of Analyzing Individual Neurons in Language Models},
  author    = {Antverg, Omer and Belinkov, Yonatan},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2022}, eprint = {2110.07483}, archivePrefix = {arXiv}
}
% new
@inproceedings{gurarieh2026mixing,
  title     = {Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context},
  author    = {Gur-Arieh, Yoav and Geva, Mor and Geiger, Atticus},
  booktitle = {International Conference on Learning Representations (ICLR)}, year = {2026}, eprint = {2510.06182}, archivePrefix = {arXiv}
}
% new (venue not verified: the arXiv page lists none)
@misc{feng2024binding,
  title  = {How do Language Models Bind Entities in Context?},
  author = {Feng, Jiahai and Steinhardt, Jacob},
  year   = {2023}, eprint = {2310.17191}, archivePrefix = {arXiv}
}
% in references.bib
@misc{arora2026language,
  title  = {Language Model Circuits Are Sparse in the Neuron Basis},
  author = {Arora, Aryaman and Wu, Zhengxuan and Steinhardt, Jacob and Schwettmann, Sarah},
  year   = {2026}, eprint = {2601.22594}, archivePrefix = {arXiv}
}
```

Cited by pointer only (BibTeX in the files named): heimersheim2024use, miller2024transformer, chen2025rethinking, li2024optimal,
gao2025weight, geng2026recovering, shi2024hypothesis, vaidyanathan2026curse, mueller2024missed, mueller2025mib, hanna2024faith,
syed2024attribution, conmy2023towards, hase2023localization, hao2023verb, kaplan2025tokens, gurnee2023haystack, hanna2023greaterthan.

## 5. Gaps

- No dense paper tests RelP (or attribution patching) against exact patching at the first MLP of a gated model (Llama / Mistral / Gemma /
  Qwen) at our task scale; the RelP paper's MLP0 claim is GPT-2 Small IOI only. Phase 11 experiment X2 (GPT-2 / Pythia / Qwen2 / Gemma-2
  controls) fills this from our side.
- No dense paper reports an exact all-subset (Shapley / Harsanyi) decomposition at a real early site; the window-vs-sum ratio of Zhang & Nanda
  2024 is the only quantitative superadditivity result found. The coalition literature (L2, `docs/lit/coalitions_interactions.md`) may add
  more.
- Finlayson et al. 2021's neuron position for the layer-0 indirect effects was not found in the sections read; check their code
  (github.com/mattf1n/lm-intervention) before using the contrast in 1.3 item 3.
- Read only at abstract level: Rushing & Nanda 2024, McDougall et al. 2023 (main text), Geva et al. 2022, Chughtai et al. 2024, Stolfo et al. 2024,
  Kovaleva et al. 2021, Antverg & Belinkov 2022, Feng & Steinhardt 2024, Edin et al. 2025. Venues unverified here: Sun et al. 2024 (COLM 2024),
  Feng & Steinhardt (ICLR 2024), Gurnee et al. 2024 (TMLR), Yao et al. 2026 (EMNLP 2026).
- Binding: no dense paper measures how much of a binding effect frozen-attention attribution loses; our attribution of RelP's binding failure to
  frozen attention remains elimination until the planned freeze decomposition (Phase 11 experiment X7) runs.
