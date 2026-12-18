# Mathematical definitions for the paper: units, interventions, tests, attribution methods, references, scores

Written 2026-12-18 for the ICML 2027 draft (`docs/paper_storyline_icml2027.md`). Every definition below was checked against the code that
produced the reported numbers (three read-only code audits on 2026-12-18 plus spot checks by the coordinator); the code location is
given under each block as `file:line`. Notation follows the user's RelP guide (`docs/relp_moe_implementation_guide.md` section 2:
$q$, $g$, $\beta$, $\lambda$, paired score $(q^A-q^B)\beta$). The math is LaTeX and can be pasted into the paper as is (it needs only
`amsmath` and `amssymb`; $\mathbf{1}$ is the all-ones vector or an indicator).

Section 9 lists the places where our implementation differs from the published method or from our own earlier documents; each needs
one sentence in the paper or its appendix.

---

## 0. Model and notation

**Layers.** A decoder with $L$ layers, residual stream $h_\ell \in \mathbb{R}^{T\times d}$ entering layer $\ell = 0,\dots,L-1$:

$$
h'_\ell = h_\ell + \mathrm{Attn}_\ell\big(\mathrm{N}^{(1)}_\ell(h_\ell)\big),\qquad
h_{\ell+1} = h'_\ell + o_\ell,\qquad
o_{\ell t} = \mathrm{MoE}_\ell\big(x_{\ell t}\big),\quad x_{\ell t}=\mathrm{N}^{(2)}_\ell(h'_\ell)_t ,
$$

with RMSNorms $\mathrm{N}(y) = \eta \odot y\,\nu(y)$, $\nu(y)=(\overline{y^2}+\epsilon)^{-1/2}$.

**MoE layer** ($E$ experts, top-$k$). Router logits $z_{\ell t} = W_{r,\ell}\,x_{\ell t}\in\mathbb{R}^E$, probabilities
$p_{\ell t}=\mathrm{softmax}(z_{\ell t})$, routed set $\mathcal{K}_{\ell t}=\mathrm{TopK}(p_{\ell t})$ and routing weights

$$
g_{\ell t e} =
\begin{cases}
p_{\ell t e} \big/ \sum_{e'\in\mathcal{K}_{\ell t}} p_{\ell t e'} & e\in\mathcal{K}_{\ell t}\ \ (\text{renormalised: Mixtral always; Qwen3, OLMoE per config})\\
0 & e\notin\mathcal{K}_{\ell t}.
\end{cases}
$$

Expert $e$ is a gated MLP. Its hidden activation, the **node** $q$ (routing weight included), the expert's **contribution** $c$ and the
layer output are

$$
a_{\ell t e} = \mathrm{SiLU}(W_{g,e}\,x_{\ell t}) \odot (W_{u,e}\,x_{\ell t}) \in \mathbb{R}^{I},\qquad
q_{\ell t e} = g_{\ell t e}\, a_{\ell t e},\qquad
c_{\ell t e} = W_{d,e}\, q_{\ell t e} \in \mathbb{R}^{d},\qquad
o_{\ell t} = \sum_{e} c_{\ell t e}.
$$

A dense model is the case $E=k=1$, $g\equiv 1$: its MLP is "expert 0".
Code: `moetrace/relp_moe_stream.py:203-239` (MoE), `moetrace/relp_dense_stream.py` (dense).

**Pairs and metric.** A pair $(A,B)$: clean prompt $A$ and counterfactual twin $B$ of the same length, positions aligned. $y^{+}$ is
$A$'s answer and $y^{-}$ is $B$'s answer, the same two tokens for both runs. The metric is the logit difference at the last position,
read out in fp32:

$$
F(x) = \big(W_U[y^{+}] - W_U[y^{-}]\big)^{\top}\, \mathrm{N}_{f}\big(h_L(x)\big)_{T},
\qquad D = F(A) - F(B)\quad(\text{typically } F(A)>0>F(B)).
$$

Code: `moetrace/relp_moe_stream.py:265-271`.

**Runs with an intervention.** $F(x;\,S\leftarrow v)$ is the metric of run $x$ in which every unit $u\in S$ is set to a fixed value
$v_u$ and everything else is recomputed (section 2).

---

## 1. Units

| unit | index | the quantity that is attributed or replaced |
|---|---|---|
| neuron | $(\ell,t,e,j)$ | $q_{\ell t e j}$ |
| expert at a position | $(\ell,t,e)$ | $c_{\ell t e}=W_{d,e}q_{\ell t e}$ |
| expert, position-free | $(\ell,e)$ | $\{c_{\ell t e}: t\in\mathcal{P}\}$ |
| dense MLP | $(\ell,t,0)$ | $c_{\ell t 0}$ |

$\mathcal{P}$ = all non-special positions (a BOS token is never touched). A unit is **eligible** if it is routed in run $A$ or run $B$
of at least one discovery pair; only eligible units are ranked. Expert IDs are aligned by ID, never by top-$k$ slot.
Code: `moetrace/relp_sva.py:61-66, 97-104`.

---

## 2. Interventions

**Fixed values, live rest.** In an intervened run the replaced entries take a precomputed value (the source run's contribution
$c^{\mathrm{src}}_{\ell t e}$, or a mean). They do not react to upstream changes. All other entries are recomputed from the run's own
residual. The router runs live at every layer, so routing downstream of an intervention is recomputed; the intervened layer itself is
not re-routed. Attention, embeddings, norms and the router are never replaced.
Code: `moetrace/relp_moe_stream.py:274-345` (`_apply_override`), `moetrace/relp_moe_patch.py:159-230` (single-unit patches).

**What a swap does at an MoE site** ("full" semantics, used for every reported add-back and for keep_cf). With $\mathcal{R}^{\mathrm{live}}$,
$g^{\mathrm{live}}$ the live routing and $\mathcal{R}^{\mathrm{src}}$, $g^{\mathrm{src}}$ the source run's routing at that $(\ell,t)$, and $C$ the
experts selected there:

$$
o_{\ell t} = \sum_{e\in\mathcal{R}^{\mathrm{live}}\setminus C} g^{\mathrm{live}}_{e}\, \mathcal{E}_e(x^{\mathrm{live}})
\;+\; \sum_{e\in C\cap\mathcal{R}^{\mathrm{src}}} g^{\mathrm{src}}_{e}\, \mathcal{E}_e(x^{\mathrm{src}}),
\qquad \mathcal{E}_e(x)=W_{d,e}\big(\mathrm{SiLU}(W_{g,e}x)\odot W_{u,e}x\big).
$$

The routing weights are not renormalised: a selected expert routed only in the live run is removed, one routed only in the source run is
injected. Four alternative semantics (renormalised, content-only over both-routed or all selected experts, routing moved to the source)
change no ranking comparison (renorm within 0.002-0.008 of full; content-only up to 0.15 lower in Qwen3).
Code: `moetrace/relp_moe_p8.py:807-822, 873-988`; results `results/sections/relp_moe_p8.md` 2.1b.

**Mean baseline** (routed-conditioned, from clean calibration prompts $\mathcal{C}$, $|\mathcal{C}|=16$-$40$):

$$
\mu_{\ell \pi e} \;=\; \frac{\sum_{x\in\mathcal{C}}\ \sum_{t\in\pi}\ q_{\ell t e}(x)}{\max\!\big(1,\ \#\{(x,t): x\in\mathcal{C},\ t\in\pi,\ e\in\mathcal{K}_{\ell t}(x)\}\big)},
$$

with $\pi$ an absolute position (SVA) or a position class (other tasks: the changed subject token; the final token; the first
non-special position, i.e. the sink in models without BOS; all other positions pooled). An expert never routed in calibration gets
$\mu=0$. When the mean is applied, it replaces only experts that the live router selects: $q_{\ell t e}\leftarrow\mu_{\ell\pi e}$ for
$e\in\mathcal{K}^{\mathrm{live}}_{\ell t}$, so which experts are "ablated" follows live routing. The authors' variant ("patch batch") takes
the same formula over the $B$ prompts of the evaluated rows. A zero baseline sets $q\leftarrow 0$.
Code: `scripts/relp_sva_moe_run.py:189-207`, `moetrace/relp_sva.py:233-245`, `moetrace/relp_moe_p10_eval.py:36-47, 164-218`.

---

## 3. Evaluation tests

$S_K$ = the top-$K$ units of a ranking; $\mathcal{U}$ = the candidate pool (every MoE / MLP unit at the pool positions). Bars are means
over held-out rows; **every normalisation is a ratio of means**, never clipped (a denominator with $|\cdot|\le 10^{-6}$ is reported as
undefined). Code: `moetrace/relp_sva.py:294-312` (formula at :304), `scripts/relp_sva_moe_run.py:258-285`,
`moetrace/relp_moe_p10_eval.py:224-419, 692`.

$$
\begin{aligned}
\textbf{rescue (denoise):}\quad &\mathrm{Res}_K=\frac{\overline{F(B;\,S_K\leftarrow A)}-\overline{F(B)}}{\overline{F(A)}-\overline{F(B)}}\\[3pt]
\textbf{disruption (noise):}\quad &\mathrm{Dis}_K=\frac{\overline{F(A)}-\overline{F(A;\,S_K\leftarrow B)}}{\overline{F(A)}-\overline{F(B)}}\\[3pt]
\textbf{faithfulness (keep):}\quad &\mathrm{Keep}_K=\frac{\overline{F(A;\,\mathcal{U}\setminus S_K\leftarrow \mu)}-\overline{E_\mu}}{\overline{F(A)}-\overline{E_\mu}},
\qquad E_\mu = F(A;\,\mathcal{U}\leftarrow\mu)\\[3pt]
\textbf{completeness (remove; ideal 0):}\quad &\mathrm{Rem}_K=\frac{\overline{F(A;\,S_K\leftarrow \mu)}-\overline{E_\mu}}{\overline{F(A)}-\overline{E_\mu}}\\[3pt]
\textbf{twin-reference keep:}\quad &\mathrm{Keep}^{\mathrm{cf}}_K=\frac{\overline{F(A;\,\mathcal{U}\setminus S_K\leftarrow B)}-\overline{E_B}}{\overline{F(A)}-\overline{E_B}},
\qquad E_B = F(A;\,\mathcal{U}\leftarrow B)
\end{aligned}
$$

Identities checked in the code: $\mathrm{Keep}(\mathcal{U})=\mathrm{Rem}(\varnothing)=1$ and $\mathrm{Keep}(\varnothing)=\mathrm{Rem}(\mathcal{U})=0$.
$E_B\neq F(B)$ because only MoE / MLP units are replaced (attention is not), unlike MIB, which patches every edge.

**The four tests as a $2\times2$.** Reference state (twin $B$ vs mean $\mu$) $\times$ side replaced (the set vs the rest):
rescue / disruption replace the set with the twin's values; keep_cf replaces the rest with the twin's values; remove replaces the set
with the mean; keep replaces the rest with the mean. When the pair set contains both directions of every pair, rescue and disruption
coincide on the held-out means (Pearson $\ge 0.997$ on SVA), not per row.

**Matched random sets.** For budget $K$ and each slot $(\ell,t)$, draw as many units as the reference ranking (RelP, endpoint $A$, by
$|\cdot|$) places there, uniformly among the eligible units at that slot; seeds $101,102,103$ (offset by $K$); whole experts matched
per layer; the same set on every row; the random curve is the mean of the three seeds. Code: `moetrace/relp_sva.py:219-230`,
`scripts/relp_moe_p9_run.py:196-205`.

**Budgets.** SVA expert-positions $K\in\{1,2,5,10,20,50,100,200,500\}$ plus "all eligible" ($K=n_{\mathrm{el}}$); other tasks: role units
$1$-$200$, whole experts $1$-$100$; neurons $\{1,5,10,50,100,200,500,1000\}$.

**Held-out protocol.** SVA "paper" profile: per task 300 discovery / 40 calibration / 40 validation from the official train file (seed
12), 40 test from the official test file; curves on validation + test (80 rows). It is not content-disjoint (27/2/2/0 identical
directed rows shared with discovery for simple/rc/within_rc/nounpp). The "grouped" profile splits groups of identical prefix pairs
60/15/10/15 % (caps 300/40/40/40) with zero overlap. Other tasks use group-disjoint splits. Discovery produces rankings only.

---

## 4. Attribution methods

### 4.1 The common form: a first-order score at one point

Every gradient-type method scores unit $u$ on pair $i$ as the unit's change times a backward coefficient taken at some point $X$:

$$
S^{X}_i(u) \;=\; \big(q^{A_i}_u - q^{B_i}_u\big)^{\!\top}\,\beta^{X}_{u},
\qquad \beta^{X}_{\ell t e} = W_{d,e}^{\top}\,\lambda^{X}_{\ell t},
\qquad \lambda^{X}_{\ell t} = \widetilde{\frac{\partial F(X)}{\partial h_{\ell+1,t}}},
$$

where the tilde marks a derivative computed under a propagation rule $\rho$ (ordinary derivatives or the RelP rules of 4.4). Because
$o_{\ell t}$ is added to the residual, $\partial F/\partial o_{\ell t}=\lambda_{\ell t}$. $\beta$ is defined for every expert, routed or
not; scores are evaluated on the union of experts routed at $A$ or $B$ and are $0$ elsewhere. Summing a neuron score over $j$ gives the
expert-at-a-position score (the guide's section 2.4):

$$
S^{X}_i(\ell,t,e) = \sum_j S^{X}_i(\ell,t,e,j) = \big(c^{A_i}_{\ell t e}-c^{B_i}_{\ell t e}\big)^{\!\top}\lambda^{X}_{\ell t}.
$$

Endpoint $X=A$ is a first-order estimate of the noising drop, $X=B$ of the denoising rescue.

**Aggregation and ranking.** $\bar S(u)=\frac1n\sum_{i=1}^{n} S_i(u)$ over the $n$ discovery pairs (300 per SVA task; 236 for Mixtral
simple), a pair where $u$ is routed at neither endpoint counting as $0$. Position-free: $\bar S(\ell,e)=\sum_{t\in\mathcal{P}}\bar S(\ell,t,e)$.
**Signed ranking** (primary from Phase 9 on): descending $\bar S(u)$. **$|\cdot|$ ranking** (the Phase-7 protocol): descending
$|\bar S(u)|$, sign kept. Code: `moetrace/relp_sva.py:97-104`, `scripts/relp_moe_p9_run.py:164-168`.

### 4.2 Exhaustive single-unit patching (and Lu et al.'s order)

$$
e_i(u) = F(B_i;\, u\leftarrow A_i) - F(B_i),\qquad \bar e(u)=\tfrac1n\textstyle\sum_i e_i(u)\ \ (0 \text{ where } u \text{ is unrouted}),
$$

one forward per routed unit, downstream routing recomputed. Ranked like 4.1 (signed or $|\cdot|$).
Code: `moetrace/relp_moe_patch.py:159-230`, `moetrace/relp_moe_p8_data.py:29-41`.

**Lu et al.'s layer-first order** (extended from their single argmax to a ranking; final position only): sort layers by the mean
whole-MoE-output rescue $\overline{F(B;\,o_{\ell,T}\leftarrow o^{A}_{\ell,T})-F(B)}$; within a layer, first the experts routed in $A$ in at
least $\lceil n/2\rceil$ discovery pairs, then the rest, each group by $\bar e(u)$.
Code: `scripts/relp_moe_p9_run.py:172-184`.

### 4.3 Attribution patching (plain gradient)

The form of 4.1 with ordinary derivatives at endpoint $X=B$:

$$
S^{\mathrm{AtP}}_i(u) = \big(q^{A}_u-q^{B}_u\big)^{\!\top}\, W_{d,e}^{\top}\,\frac{\partial F(B)}{\partial h_{\ell+1,t}}\Big|_{\partial g/\partial x := 0}.
$$

**As used in our tables the routing weights of later layers are frozen** (`grad`); the top-$k$ set is never differentiated. The full
gradient through the softmax and the renormalisation is the variant `grad_rw`. In dense models the two coincide.
Code: `moetrace/relp_moe_p8.py:29-30`, `scripts/relp_moe_p9_run.py:124-125`.

### 4.4 RelP (relevance patching)

The form of 4.1 with $\lambda$ propagated by the RelP rules (Jafari et al. 2025; Arora et al. 2026). The forward values are unchanged;
only the backward changes:

| component | forward | RelP backward |
|---|---|---|
| RMSNorm (incl. Qwen3 / OLMoE q,k-norms, final norm) | $\eta\odot y\,\nu(y)$ | $\nu(y)$ treated as a constant |
| attention | $\mathrm{softmax}(QK^{\top}/\sqrt{d_h})\,V$ | the pattern is a constant; relevance flows through $V$ only |
| SiLU | $\mathrm{SiLU}(z)=z\,\sigma(z)$ | $\partial\,\mathrm{SiLU}(z)/\partial z := \sigma(z)$ (identity rule: $\mathrm{SiLU}(z)/z$) |
| gate $\times$ up, $a=a^{\mathrm g}\odot a^{\mathrm u}$, $a^{\mathrm g}=\mathrm{SiLU}(W_g x)$, $a^{\mathrm u}=W_u x$ | $a^{\mathrm g}\odot a^{\mathrm u}$ | **half rule**: $\partial a/\partial a^{\mathrm g} := a^{\mathrm u}/2,\ \ \partial a/\partial a^{\mathrm u} := a^{\mathrm g}/2$ |
| router | $\mathcal{K}$, $g$ | top-$k$ set and weights constant: all relevance of $g\,\mathcal{E}_e$ goes to $\mathcal{E}_e$ ("LRP-all" for this product) |

$$
\lambda^{\mathrm{RelP},X}_{\ell} = \widetilde{J}_{\ell+1}^{\top}\cdots\widetilde{J}_{L-1}^{\top}\,\widetilde{J}_{f}^{\top}\,\big(W_U[y^{+}]-W_U[y^{-}]\big),
\qquad S^{\mathrm{RelP},X}_i(u)=(q^{A}_u-q^{B}_u)^{\!\top}\beta^{\mathrm{RelP},X}_u ,
$$

with $\widetilde{J}_\ell$ the Jacobian of layer $\ell$ under the rules above. Headline endpoint: $X=B$, signed (Phases 9-10); the
Phase-7 protocol used $X=A$ ranked by $|\cdot|$. Cost: 2 forward + 1 backward per pair.
Code: `moetrace/relp_moe_stream.py:147-162` (norm, SiLU, half rule), `:196-198` (attention), `:214` (router),
`:509-600` (endpoint $A$), `moetrace/relp_moe_patch.py:35-90` (endpoint $B$), `moetrace/relp_moe_p8.py:199-315` (rule variants).

Note (guide section 3.4): even on one MoE module, $\sum_{e,j}(q^A-q^B)\beta^{A} = (o^A-o^B)^{\top}\lambda^{A}$, which is not in general
$F(A)-F(B)$; e.g. $F(x)=x^2$, $A=2$, $B=1$: the half-rule score is $2$, the true change $3$.

### 4.5 RelP rule variants, including RelP-cf

Each variant changes only how $\lambda$ passes through products in the layers above the unit; the score stays $(q^A-q^B)^{\top}\beta$.
For an endpoint $X$, write $\bar X$ for the other run of the pair, and $a^{\mathrm g}_X, a^{\mathrm u}_X$ for the two factors of
$a=a^{\mathrm g}\odot a^{\mathrm u}$ computed at $X$ (for $\bar X$: from the partner run's MoE input, with the same expert's weights).

| variant | rule at $a=a^{\mathrm g}\odot a^{\mathrm u}$ (inside every expert) | rule at $g\,\mathcal{E}_e$ (router) |
|---|---|---|
| RelP | $\partial a/\partial a^{\mathrm g}:=a^{\mathrm u}_X/2$, $\partial a/\partial a^{\mathrm u}:=a^{\mathrm g}_X/2$ | frozen |
| no half rule | $\partial a/\partial a^{\mathrm g}:=a^{\mathrm u}_X$, $\partial a/\partial a^{\mathrm u}:=a^{\mathrm g}_X$ | frozen |
| **RelP-cf** | $\partial a/\partial a^{\mathrm g}:=\tfrac12(a^{\mathrm u}_X+a^{\mathrm u}_{\bar X})$, $\partial a/\partial a^{\mathrm u}:=\tfrac12(a^{\mathrm g}_X+a^{\mathrm g}_{\bar X})$ | frozen |
| RelP-cf + routing weight | as RelP-cf | $\partial/\partial \mathcal{E}_e:=\tfrac12(g_X+g_{\bar X})$, $\partial/\partial g:=\tfrac12(\mathcal{E}_{e,X}+\mathcal{E}_{e,\bar X})$; top-$k$ frozen |
| gate detached (authors' variant) | $\partial a/\partial a^{\mathrm g}:=0$, $\partial a/\partial a^{\mathrm u}:=a^{\mathrm g}_X$ | frozen |
| LXT router split | half rule | $\tfrac12$ to $g$, $\tfrac12$ to $\mathcal{E}_e$ |

In every variant $\partial a^{\mathrm g}/\partial(W_g x):=\sigma(W_g x)$ at $X$ (SiLU stays linearised); norms and attention are as in RelP. RelP-cf
acts only at experts routed at the endpoint being propagated. Code: `moetrace/relp_moe_p10_methods.py:563-648` (`CF_RULES`),
`moetrace/relp_moe_p8.py:27-40, 58-172` (Phase-8 variants: no half rule, no norm / attention / gate rule, router weights, thirds,
soft top-$k$).

**Why RelP-cf is the counterfactual split** (Proposition 3 in section 5).

### 4.6 Integrated gradients over the inputs (EAP-IG and conductance)

**Path.** Straight line between the token embeddings of $B$ and $A$, $K$ steps:

$$
x_j = e(B) + \tfrac{j}{K}\big(e(A)-e(B)\big),\qquad j=0,\dots,K,
$$

interpolated in fp32 and cast to bf16 (endpoints exact). **Each point runs a natural forward with its own top-$k$ sets and weights.**
At each point the node $q_j$ and the coefficient $\beta_j=W_d^{\top}\lambda_j$ are recorded, with $\lambda_j$ under rule $\rho$. The
top-$k$ selection is never differentiated.

**Standard form (EAP-IG; Hanna et al. 2024):**

$$
S^{\mathrm{std}}_i(u) = \big(q^{A}_u-q^{B}_u\big)^{\!\top}\sum_{j=0}^{K}\omega_j\,\beta_{j,u},\qquad
\omega_0=\omega_K=\tfrac{1}{2K},\ \ \omega_j=\tfrac1K\ (0<j<K)\quad(\text{trapezoid}).
$$

**Path-integral form (conductance; Dhamdhere et al. 2019):**

$$
S^{\mathrm{cond}}_i(u) = \sum_{j=0}^{K-1}\big(q_{j+1,u}-q_{j,u}\big)^{\!\top}\,\tfrac12\big(\beta_{j,u}+\beta_{j+1,u}\big).
$$

A unit that enters or leaves the top-$k$ set along the path makes $q$ jump; that jump is credited with the averaged coefficient.
Endpoint-anchored quadratures (left or right points) are computed from the same forward.

| name in the paper | rule $\rho$ for $\lambda_j$ | form |
|---|---|---|
| IG over the inputs (conductance) | full gradient incl. routing weights (`grad_rw`) | path-integral |
| EAP-IG | full gradient (`grad_rw`) | standard |
| frozen-router input path | gradient with routing weights frozen (`grad`) | path-integral |
| RelP + input interpolation | RelP rules | path-integral |

Steps: $K=8$ (Phases 8-9; $16$, $32$ on two tasks), $K\in\{1,2,4\}$ read from one 4-step forward in Phase 10. At $K=1$ both forms reduce
to the endpoint average $(q^A-q^B)^{\top}\tfrac12(\beta^{A}+\beta^{B})$. Cost: $(K+1)$ forward + backward = $3(K+1)$ forward-equivalents.
Code: `moetrace/relp_moe_p8.py:184-196, 316-340`, `moetrace/relp_moe_p9.py:14-26`, `moetrace/relp_moe_p10_methods.py:478-533`.

### 4.7 Integrated gradients over the activations (Marks et al. 2024) and the authors' hybrid

For each layer $\ell$ and $\alpha_j=j/N$: run $B$ up to and including layer $\ell$'s attention, set **the whole MoE output of layer
$\ell$ at every position** to $o^{B}_{\ell}+\alpha_j\,(o^{A}_{\ell}-o^{B}_{\ell})$, run the later layers naturally (routing recomputed), and
take $\lambda_{\ell t}(\alpha_j)=\partial F/\partial o_{\ell t}$ under rule $\rho$:

$$
S^{\mathrm{IGact}}_i(\ell,t,e)=\big(c^{A}_{\ell t e}-c^{B}_{\ell t e}\big)^{\!\top}\,\frac1N\sum_{j=0}^{N-1}\lambda_{\ell t}(\alpha_j)
\qquad(\text{left Riemann sum from } B;\ \text{"from } A\text{": } j=1,\dots,N).
$$

$\rho$ = full gradient: Marks et al.'s method; $\rho$ = RelP rules: the authors' hybrid ("RelP + IG"). $N=5$ or $10$; first 60-100
discovery pairs. Cost: $2+3N(L+1)/2$ forward-equivalents. $F(\alpha{=}1)-F(\alpha{=}0)$ is the exact whole-layer patch, a free
completeness check. Code: `moetrace/relp_moe_p9.py:56-166`, `moetrace/relp_moe_p10_methods.py:342-472`.

### 4.8 Routing statistics as rankings (baseline)

Per unit $(\ell,t\ge p,e)$, means over discovery pairs: $\mathrm{freq}_B=\overline{\mathbf{1}[e\in\mathcal{K}^{B}_{\ell t}]}$,
$\mathrm{freq}_{\cup}=\overline{\mathbf{1}[e\in\mathcal{K}^{A}_{\ell t}\cup\mathcal{K}^{B}_{\ell t}]}$, $\bar g^{B}$,
$\overline{|g^{A}-g^{B}|}$; ranking = descending statistic among units with $\mathrm{freq}_\cup>0$.
Code: `scripts/relp_moe_p10_routing.py:74-193`.

### 4.9 Cost per discovery pair (forward-equivalents, one backward = 2 forward)

| method | cost |
|---|---|
| RelP, attribution patching, RelP-cf (one endpoint) | $4$ |
| input-path methods, $K$ steps | $3(K+1)$ ($27$ at $K=8$; $\approx 9$ at $K=2$) |
| IG over the activations / hybrid, $N$ steps | $2+3N(L+1)/2$ ($257$-$737$ at $N=10$) |
| exhaustive single patches | $2+U$, $U$ = units routed at $A$ or $B$ at the patched positions ($90$-$1{,}296$) |
| Lu et al.'s order | $2+L+Lk$ |

Code: `scripts/relp_moe_p10_metrics_tradeoff.py:3-62`.

---

## 5. The early-site game and what each method samples

### 5.1 The game

For pair $i$, the **players** are the units routed at the changed token $p$ in layers $0$-$2$ in run $A$ or $B$:
$\mathcal{N}_i=\bigcup_{\ell\le 2}\{(\ell,e): e\in\mathcal{K}^{A}_{\ell p}\cup\mathcal{K}^{B}_{\ell p}\}$ (dense: the three MLPs). The **value**
of a coalition $S\subseteq\mathcal{N}$ is the rescue it gives, everything else recomputed:

$$
v(S)=F(B;\,S\leftarrow A)-F(B),\qquad v(\varnothing)=0 .
$$

(The player list is fixed from the unpatched runs; once layer-0 players are patched, live routing at layers 1-2 may differ.)
Code: `moetrace/relp_moe_p10_methods.py:51-75, 123, 140-188`.

**Reference values.**

$$
\phi_i=\sum_{S\subseteq\mathcal{N}\setminus\{i\}}\frac{|S|!\,(n-|S|-1)!}{n!}\big[v(S\cup i)-v(S)\big]\quad(\text{Shapley}),
\qquad
b_i=\frac{1}{2^{n-1}}\sum_{S\subseteq\mathcal{N}\setminus\{i\}}\big[v(S\cup i)-v(S)\big]\quad(\text{Banzhaf}),
$$

$$
I_{ij}=\sum_{S\subseteq\mathcal{N}\setminus\{i,j\}}\frac{|S|!\,(n-|S|-2)!}{(n-1)!}\,\Delta_{ij}v(S),\qquad
\Delta_{ij}v(S)=v(S\cup ij)-v(S\cup i)-v(S\cup j)+v(S)\quad(\text{Shapley interaction}).
$$

All $2^n$ subsets are patched when $n\le 10$ (Mixtral-8x7B / 8x22B: 6-9 players; dense: 3). For Qwen3-30B-A3B and OLMoE (25-30 players)
Shapley values are Monte Carlo over $P=100$ permutations in antithetic pairs, with standard error $\mathrm{sd}(\text{pair means})/\sqrt{P/2}$;
the Qwen3 8-unit sub-game patches all $2^8$ subsets of the 8 largest-$\hat\phi$ units. 40 discovery pairs per task.
Code: `moetrace/relp_moe_p10_methods.py:204-316, 368-416`.

**Diagnostics used in the text.** Synergy $v(\mathcal{N})-\sum_i v(\{i\})$; leave-one-out $\mathrm{LOO}_i=v(\mathcal{N})-v(\mathcal{N}\setminus i)$;
the **size profile** $m_i(s)=\operatorname{mean}_{|S|=s,\,i\notin S}[v(S\cup i)-v(S)]$, reported as $\sum_i m_i(s)/v(\mathcal{N})$
(an additive game gives $1$ at every $s$; it equals $\sum_i v(\{i\})/v(\mathcal{N})$ at $s=0$ and $\sum_i\mathrm{LOO}_i/v(\mathcal{N})$ at $s=n-1$;
note $\phi_i=\frac1n\sum_{s=0}^{n-1}m_i(s)$); best-$K$ set $\max_{|S|=K}v(S)$; forward greedy (add $\arg\max_i v(S\cup i)$). Agreement of a
method with the reference: per-pair Pearson over the pair's units (mean over pairs), same top unit, and $\sum\text{scores}/\sum v(\mathcal{N})$.
Code: `scripts/relp_moe_p10_methods_x8_analyze.py:50-312`.

### 5.2 Which point of the game each method evaluates

Interpolate every player between its two values, everything else recomputed:

$$
\gamma(\boldsymbol\alpha) = F\big(B;\ c_u\leftarrow c^{B}_u+\alpha_u\,(c^{A}_u-c^{B}_u)\ \ \forall u\in\mathcal{N}\big)-F(B),\qquad \boldsymbol\alpha\in[0,1]^n,
$$

so $\gamma(\mathbf{1}_S)=v(S)$ at the corners. Then, for player $i$:

| quantity | as a path integral of $\partial_i\gamma$ |
|---|---|
| single-patch rescue $v(\{i\})$ | $\int_0^1 \partial_i\gamma(t\,\mathbf{e}_i)\,dt$: the edge leaving the empty corner |
| single-patch disruption $v(\mathcal{N})-v(\mathcal{N}\setminus i)$ | $\int_0^1 \partial_i\gamma(\mathbf{1}-\mathbf{e}_i+t\,\mathbf{e}_i)\,dt$: the edge into the full corner |
| attribution patching at $B$ (site part) | $\partial_i\gamma(\mathbf{0})$: the derivative at the empty corner (exactly so with every later quantity differentiated; our `grad` freezes later routing weights, RelP replaces the derivative by its rules) |
| IG along the diagonal (Aumann-Shapley) | $\int_0^1 \partial_i\gamma(t\,\mathbf{1})\,dt$ |

**Proposition 1** (Owen 1972; classical). Let $\tilde v(\boldsymbol\alpha)=\sum_{S}v(S)\prod_{i\in S}\alpha_i\prod_{j\notin S}(1-\alpha_j)$ be the
multilinear extension of $v$. Then $\phi_i=\int_0^1\partial_i\tilde v(t\,\mathbf{1})\,dt$. Hence if $\gamma$ is multilinear on the cube
($\gamma=\tilde v$), IG along the diagonal equals the Shapley value.

*Proof.* $\partial_i\tilde v(t\mathbf{1})=\sum_{S\not\ni i}t^{|S|}(1-t)^{n-1-|S|}\,[v(S\cup i)-v(S)]$ and
$\int_0^1 t^{s}(1-t)^{n-1-s}\,dt=\frac{s!\,(n-1-s)!}{n!}$, the Shapley weight. $\square$

**Corollary 2** (threshold and unanimity sites). (a) Unanimity: $\gamma(\boldsymbol\alpha)=D\prod_{i}\alpha_i$ with $n\ge2$. Then
$v(\{i\})=0$ and $\partial_i\gamma(\mathbf 0)=0$ for every player, while $\phi_i=\int_0^1\partial_i\gamma(t\mathbf 1)dt=D/n$.
(b) Smooth threshold: $\gamma(\boldsymbol\alpha)=D\,\big[\sigma\big(\kappa(\textstyle\sum_i\alpha_i-\theta)\big)-\sigma(-\kappa\theta)\big]$ with $1<\theta<n$. By symmetry and
efficiency, IG along the diagonal gives every player $\gamma(\mathbf 1)/n$, while
$v(\{i\})=D[\sigma(\kappa(1-\theta))-\sigma(-\kappa\theta)]\to0$ and $\partial_i\gamma(\mathbf 0)=D\kappa\,\sigma'(-\kappa\theta)\to0$ as
$\kappa\to\infty$. Single patches and endpoint derivatives rank coalition members no higher than non-members.

*Proof.* (a) $\partial_i\gamma=D\prod_{j\ne i}\alpha_j$ vanishes at $\mathbf 0$ and on the edge $t\mathbf e_i$; on the diagonal it is $Dt^{n-1}$.
(b) $\gamma$ is symmetric, so the diagonal integrals are equal and sum to $\gamma(\mathbf 1)-\gamma(\mathbf 0)$ (fundamental theorem of
calculus along the diagonal). $\square$

**Remark (when input interpolation is not the diagonal).** IG over the inputs moves the players along the network-induced trajectory
$c_u(x_s)$, $s\in[0,1]$, not along $t\mathbf 1$; it equals the diagonal integral when every player's activation moves proportionally,
$c_u(x_s)-c^{B}_u\approx s\,(c^{A}_u-c^{B}_u)$, and the rest of the network depends on the input only through the players. If players
switch on at different points of the path, the input path favours early switchers (a testable boundary; not yet measured). IG over the
activations moves one **layer** at a time, so it is joint within a layer but not across layers 0-2.

**Proposition 3** (RelP-cf is the two-player Shapley split). Write the product as $a=\mathsf{s}\,\mathsf{r}$ (gate factor $\mathsf{s}=a^{\mathrm g}$, up
factor $\mathsf{r}=a^{\mathrm u}$), moving from $(\mathsf{s}_{\bar X},\mathsf{r}_{\bar X})$ to $(\mathsf{s}_X,\mathsf{r}_X)$. The two-player Shapley values
(equal to IG along the straight line, since $a$ is bilinear) are

$$
\phi_{\mathsf s}=(\mathsf{s}_X-\mathsf{s}_{\bar X})\,\frac{\mathsf{r}_X+\mathsf{r}_{\bar X}}{2},\qquad
\phi_{\mathsf r}=(\mathsf{r}_X-\mathsf{r}_{\bar X})\,\frac{\mathsf{s}_X+\mathsf{s}_{\bar X}}{2},\qquad
\phi_{\mathsf s}+\phi_{\mathsf r}=\mathsf{s}_X\mathsf{r}_X-\mathsf{s}_{\bar X}\mathsf{r}_{\bar X}\ \ \text{exactly}.
$$

RelP-cf uses exactly these factors in its backward rule. The half rule gives $\phi_{\mathsf s}^{\mathrm{half}}=(\mathsf{s}_X-\mathsf{s}_{\bar X})\,\mathsf{r}_X/2$,
which equals $\phi_{\mathsf s}$ only when $\mathsf{r}_{\bar X}=0$ (and likewise $\phi_{\mathsf r}^{\mathrm{half}}=\phi_{\mathsf r}$ only when
$\mathsf{s}_{\bar X}=0$), i.e. for a zero reference; every published derivation of the half rule is relative to zero
(`docs/lit/relp_rules.md` 1c). *Proof:* $\phi_{\mathsf s}=\tfrac12[(\mathsf{s}_X-\mathsf{s}_{\bar X})\mathsf{r}_{\bar X}]+\tfrac12[\mathsf{s}_X\mathsf{r}_X-\mathsf{s}_{\bar X}\mathsf{r}_X]$
(the two orders of adding the players); collect terms. $\square$
RelP-cf is exact for this bilinear step only; SiLU, norms and attention remain linearised at the endpoint.

---

## 6. The tests in game form

For a reference $\rho\in\{B,\mu\}$ and the pool $\mathcal{U}$, define the **keep game**
$w_\rho(S)=F(A;\,\mathcal{U}\setminus S\leftarrow\rho)-F(A;\,\mathcal{U}\leftarrow\rho)$, so that $w_\rho(\varnothing)=0$ and
$w_\rho(\mathcal{U})=F(A)-E_\rho$. On single rows (the reported numbers are ratios of means),

$$
\mathrm{Keep}_\rho(S)=\frac{w_\rho(S)}{w_\rho(\mathcal{U})},\qquad
\mathrm{Rem}_\rho(S)=\frac{w_\rho(\mathcal{U}\setminus S)}{w_\rho(\mathcal{U})}.
$$

**Observation 4** (Harsanyi form; restates Chen et al. 2025, Cor. 1, for our tests). Write $w_\rho(S)=\sum_{T\subseteq S}m(T)$ with
dividends $m(T)=\sum_{R\subseteq T}(-1)^{|T|-|R|}w_\rho(R)$. Then

$$
\mathrm{Keep}(S)=\frac{\sum_{T\subseteq S}m(T)}{w(\mathcal{U})},\qquad
1-\mathrm{Rem}(S)=\frac{\sum_{T\cap S\neq\varnothing}m(T)}{w(\mathcal{U})},\qquad
I(S):=1-\mathrm{Keep}(S)-\mathrm{Rem}(S)=\frac{\sum_{T\cap S\neq\varnothing,\ T\not\subseteq S}m(T)}{w(\mathcal{U})}.
$$

A dividend over $T$ counts toward keep only if all of $T$ is kept (AND), toward $1-$remove as soon as one member is removed; $I(S)$ is the
total dividend of coalitions that straddle the boundary of $S$. $I>0$ means complementary (AND-like) structure across the boundary; a
redundant (OR) pair has a negative dividend, so removing one member barely moves $\mathrm{Rem}$. *Proof:* split
$w(\mathcal{U})=\sum_{T\subseteq S}m+\sum_{T\subseteq\mathcal{U}\setminus S}m+\sum_{\text{straddling}}m$ and use $w(\mathcal{U}\setminus S)=\sum_{T\subseteq\mathcal{U}\setminus S}m(T)$. $\square$

**Rescue vs twin-reference keep.** Rescue, $F(B;\,S\leftarrow A)$, lets every unit outside $S$ recompute from the patched input;
keep_cf, $F(A;\,\mathcal{U}\setminus S\leftarrow B)$, freezes every unit outside $S$ at its $B$ value. Their difference isolates the effect
of freezing the rest (rescue > keep_cf in 72 of 77 cells).

---

## 7. Summary scores and axes

**Log-$K$ areas.** On the grid $\mathcal{K}=\{1,2,5,10,20,50,100,200\}$ (small grid: $1$-$20$), curves interpolated log-linearly between
measured budgets and set to the "all eligible" value for $K\ge n_{\mathrm{el}}$; normalised trapezoid weights on $\ell_j=\ln K_j$:

$$
w_1=\tfrac{\ell_2-\ell_1}{2},\quad w_J=\tfrac{\ell_J-\ell_{J-1}}{2},\quad w_j=\tfrac{\ell_{j+1}-\ell_{j-1}}{2},\qquad w_j\leftarrow w_j\Big/\sum_{j'}w_{j'} .
$$

$$
A_R=\sum_j w_j\,\mathrm{clip}_{[0,1]}(\mathrm{Res}_{K_j}),\quad
A_F=\sum_j w_j\,\mathrm{clip}_{[0,1]}(\mathrm{Keep}_{K_j}),\quad
A_N=\sum_j w_j\,\mathrm{clip}_{[0,1]}(1-\mathrm{Rem}_{K_j}),\quad
A_F^{\mathrm{cf}}\ \text{likewise with keep\_cf}.
$$

$$
H=\frac{3}{1/A_R+1/A_F+1/A_N}\ \ (\text{each }A\ge10^{-6}),\qquad
G=A_F+A_N-1\in[-1,1],\qquad
\mathrm{CMD}_F=\sum_j w_j\,\big|1-\mathrm{Keep}_{K_j}\big|\ \ (\text{uncapped}).
$$

Chance-corrected versions (MoE): $G_{cc}=G-G_{\mathrm{rand}}$; $H_{cc}$ = harmonic mean of $(A-A_{\mathrm{rand}})/(1-A_{\mathrm{rand}})$, undefined
unless all three are positive. A cell's keep "fails" at $K$ if the 2.5th bootstrap percentile of $\mathrm{Keep}_K-\mathrm{Keep}^{\mathrm{rand}}_K$
is $\le0$. Code: `scripts/relp_moe_p10_metrics_scores.py:43-133`.

**Bootstrap.** Resample held-out groups with replacement, weight rows by group count, recompute every ratio of weighted means; 400
replicates (1,000 for the $K=20$ test tables); 2.5 / 97.5 percentiles; tasks resampled independently. Code:
`scripts/relp_moe_p10_metrics_common.py:248-253`.

**Agreement of method orders across models / tasks** (Kendall's $W$, $m$ rankers, $n$ methods, rank sums $R_j$, no tie correction):
$W=\dfrac{12\sum_j\big(R_j-m(n+1)/2\big)^2}{m^2(n^3-n)}$. Code: `scripts/relp_moe_p10_metrics_scores.py:136-139`.

**Test against random sets** (after Shi et al. 2024). Per held-out row, $d_i=F_i(S_K)-\tfrac13\sum_{s=1}^{3}F_i(R_{K,s})$, with $F_i(\cdot)$ the intervened
metric and $R_{K,s}$ the matched random sets (negated for remove); one-sided binomial test of $\Pr(d_i>0)=\tfrac12$, Holm correction within (model, ranking, test) over 4 tasks $\times$ 9 budgets.
Code: `scripts/relp_moe_p10_metrics_scores.py:142-175, 222`.

**Units needed for a threshold $\theta$** (50 %, 80 %): the first budget where the curve reaches $\theta$ ($\le 1-\theta$ for remove),
log-linearly interpolated from the previous budget; $\infty$ if never reached. Code: `scripts/relp_moe_p10_metrics_tests.py:62-74`.

**Size axes.**

$$
\mathrm{frac}_{\mathrm{all}}(K)=\frac{K}{L\,|\mathcal{P}|\,E}\ \ (\times I \text{ for neurons}),\qquad
\mathrm{frac}_{\mathrm{routed}}(S)=\operatorname{mean}_i\frac{|S\cap\mathcal{R}_i|}{|\mathcal{R}_i|}\ \ (\mathcal{R}_i=\text{units routed at }A_i\text{ or }B_i;\ \times I\text{ for neurons}).
$$

The all-unit share makes an MoE look $E/k$ times sparser than the routed share ($16$, $8$, $4$ for Qwen3, OLMoE, Mixtral). Dense
models count every unit as routed. Code: `scripts/relp_moe_p10_metrics_data.py:32-139`, `scripts/relp_moe_p10_metrics_common.py:441-453`.

---

## 8. Diagnostics

**Decomposition of RelP's error at a site** (Phase 8). Re-run the exact patch with later quantities frozen at the unpatched run's values
(all positions, layers after the patched one): $\mathrm{R}$ = top-$k$ sets and weights; $\mathrm{Rset}$ = sets only (weights recomputed on the
frozen set); $\mathrm{A}$ = attention probabilities; $\mathrm{N}$ = RMSNorm denominators. With $\Delta_V=F_V-F(B)$, $s$ = RelP (endpoint $B$),
$s'$ = RelP without the half rule, the gap telescopes exactly:

$$
\underbrace{\Delta_{\mathrm{nat}}-s}_{\text{gap}}
=\underbrace{(\Delta_{\mathrm{nat}}-\Delta_{\mathrm{Rset}})}_{\text{later top-}k\text{ sets}}
+\underbrace{(\Delta_{\mathrm{Rset}}-\Delta_{\mathrm{R}})}_{\text{later weights}}
+\underbrace{(\Delta_{\mathrm{R}}-\Delta_{\mathrm{RA}})}_{\text{attention}}
+\underbrace{(\Delta_{\mathrm{RA}}-s')}_{\text{norms + nonlinearity}}
+\underbrace{(s'-s)}_{\text{half rule}} ,
$$

shares = term / gap (signed); "routing channel" = the first two terms. 100 discovery pairs. Code: `moetrace/relp_moe_p8.py:491-660`,
`scripts/relp_moe_p8_analyze.py:510-611`, `scripts/relp_moe_p8_analyze3.py:352-410`.

**Concentration of the early write** (Phase 10 A6). With $\Delta h=h^{A}_{\ell+1}-h^{B}_{\ell+1}$ at the changed token, the share of the
residual difference written by expert $e$ and the participation ratio of single-expert effects $\epsilon_e$:

$$
\mathrm{share}_e=\frac{\langle\Delta c_e,\Delta h\rangle}{\|\Delta h\|^2},\qquad
\mathrm{PR}=\frac{\big(\sum_e|\epsilon_e|\big)^2}{\sum_e\epsilon_e^2}.
$$

Code: `scripts/relp_moe_p10_early_probe.py:186-208`, `scripts/relp_moe_p10_early.py:77-138`.

**Noise floor of single patches.** Re-run the same patches in a different batch composition; report $\mathrm{sd}(\text{repeat}-\text{original})$
per layer band and the repeat Pearson. Code: `scripts/relp_moe_p8_analyze.py:368-395`.

**The step along the input path.** With progress $P(s)=\big(F(x_s)-F(x_0)\big)/\big(F(x_1)-F(x_0)\big)$ on a 33-point fp32 path, the
"steepest eighth" is $\max_j\,[P_{j+4}-P_j]$ (medians 0.81-0.92). Code: `scripts/relp_moe_p9_pathstep_cpu.py:109-117`,
`scripts/relp_moe_p9_pathstep_figure.py:26-29`.

---

## 9. Things the paper must state (differences from published methods and from our earlier documents)

1. **"Attribution patching" freezes later routing weights** in our tables (`grad`); the full gradient is `grad_rw`. Say which one, or
   rename the row "gradient (router frozen)".
2. **RelP endpoint and order changed across phases.** Phase 7: endpoint $A$, ranked by $|\cdot|$ (the user's protocol); Phases 9-10:
   endpoint $B$, signed. The paper should use one (recommended: endpoint $B$, signed) and say so.
3. **IG over the activations** moves a layer's whole MoE output at once (all experts of the layer share $\lambda$), not each expert's
   own activation; our "from $A$" variant still uses $B$ as the base run. Both differ from Marks et al. / Arora et al. in detail.
4. **IG over the inputs** recomputes top-$k$ at every path point and differentiates the routing weights but never the selection;
   quadrature is the trapezoid on a counterfactual baseline (Hanna et al.: right points; MIB: $Z+1$ points; conductance code: right points).
5. **RelP-cf** is exact only for the bilinear products and only for experts routed at the propagated endpoint; its summed scores are
   not calibrated (up to $15\times$ the exact layer-0 effect in dense models): a ranking, not a decomposition.
6. **Keep / remove use the routed-conditioned calibration mean**, not the zero baseline that the SVA protocol (section 6 of
   `docs/relp_sva_experiment_protocol.md`) names as primary; zero gives keep $\approx 0$ everywhere. Our mean differs from Arora et al.'s
   (theirs: mean over the evaluated batch's patch prompts, per position, no routing condition; differences 0.00-0.02, method orders
   Spearman 0.96).
7. **"Frozen at the mean" is literal for values only**: which experts receive the mean follows live routing.
8. **MIB comparison.** MIB's faithfulness corresponds to our keep_cf but patches every edge (its empty state is $F(B)$; ours is $E_B$),
   and MIB's CPR / CMD integrate over a linear edge proportion, uncapped; ours are log-$K$ means of one ranking.
9. **Rescue = disruption** holds for the held-out means of balanced pair sets, not per row.
10. **Small code inconsistencies to fix before the paper numbers are frozen:** the Phase-10 sparsity areas (`scripts/relp_moe_p10_metrics_sparsity.py`,
    `areas()`) do not append the "all eligible" point, unlike `scores.py` / `combined.py`, so those curves stay flat at the largest measured
    budget (matters for dense SVA simple, $n_{\mathrm{el}}=64$-$72$); "G / H undefined" exists only as a flag (`scores_keepfail.parquet`), the
    printed values stay numeric; `Cell.curves` lacks the $10^{-6}$ denominator guard; the random sets' x-coordinates in `curves.parquet` are
    redrawn with another RNG; Lu et al.'s single-pick rule (`relp_moe_posthoc.py`) uses $\lfloor n/2\rfloor$ and an A-routed mean, unlike the
    order of 4.2.
11. **Sampled Shapley cells** (Qwen3, OLMoE) have no Banzhaf values, interaction indices, best-$K$ sets or size profile; their "Shapley
    top-3 set" values exist only for pairs whose mask happened to be sampled (Qwen3: 15 / 23 / 31 / 22 of 40 pairs by task), so the
    sentence "top-3 sets reach only 0.06-0.20 even when chosen by the Shapley values" rests on these subsets (the exact 8-unit sub-game
    does not have this limit).

---

## Symbols

| symbol | meaning |
|---|---|
| $A$, $B$ | clean prompt, counterfactual twin |
| $F$, $D$ | logit difference $y^{+}$ vs $y^{-}$ at the last position; $D=F(A)-F(B)$ |
| $\mathcal{K}_{\ell t}$, $g_{\ell t e}$ | routed set and routing weight |
| $q$, $c$, $o$ | node (routing-weighted expert activation), expert contribution, MoE output |
| $\lambda$, $\beta$ | backward coefficient at the residual / at the node, $\beta=W_d^{\top}\lambda$ |
| $S_K$, $\mathcal{U}$, $\mathcal{P}$ | top-$K$ set, candidate pool, pool positions |
| $\mu$, $E_\mu$, $E_B$ | routed-conditioned mean; metric with every pool unit at the mean / at $B$ |
| $v$, $\phi$, $b$, $I_{ij}$ | early-site game, Shapley, Banzhaf, Shapley interaction |
| $\gamma$ | the site's interpolation function on $[0,1]^n$ |
| $w_\rho$, $m(T)$ | keep game for reference $\rho$, its Harsanyi dividends |
| $A_R, A_F, A_N, H, G$ | log-$K$ areas (rescue, keep, $1-$remove), harmonic mean, keep-minus-remove score |
