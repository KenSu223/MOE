# 第十阶段结果总结（中文）

时间：2026 年 11 月 23 日开会，23–26 日跑实验，29 日写完。GPU 合计约 66 小时。已于 2026-12-07 提交并推送（b8ef937）。

英文总报告：`results/sections/relp_moe_p10.md`；计划和每项状态：`docs/relp_moe_phase10_plan.md`；文献综述：
`docs/relp_moe_literature_review.md`。

论文按会议上选定的 Sarah 的故事线组织：把现有最好的归因方法搬到 MoE 上测试（expert、"某位置上的 expert"、神经元三种粒度），看路由器和
expert 分工给它们带来什么问题，解释三个评价测试为什么结论不同，再拿因果结果去对照 MoE 文献里基于路由统计的说法。始终把方法当成"挑单元的
工具"来评判：挑出来的单元到底有多大作用，一律用 activation patching 在留出的句子对上实测。

---

## 0. 一页结论

1. **方法可以迁移到 MoE，但有一个系统性的盲点。** 10 个模型、16 个任务上，所有方法都能找到最后位置的后期 expert。只在一个点上求梯度的
   方法（RelP、普通梯度）会漏掉"早期位点"：某一层写入一个很大的差异，后面各层把它当成一个台阶来读。**对输入插值的 IG** 是最好的挑选
   方法：在 31 个 MoE 的非 SVA 格子里（按"不分位置的 expert"计），rescue 有 26 个、faithfulness 有 25 个、合成分数 H 有 25 个是它最好；
   completeness 有 14 个（RelP 9 个，穷举 6 个）。dense 的 18 个格子里它最好的有 14–16 个。
2. **IG 为什么赢：早期位点是一场"联合博弈"。** 把早期位点所有单元的每种组合都 patch 一遍（Shapley 参照）后发现，在 Mixtral-8x22B、
   Mistral-7B、Qwen3-30B 里，单元单独几乎没用，凑在一起才起作用（逐个 patch 加起来只有联合效应的 2–19%）。EAP-IG 与 Shapley 值最吻合
   （8x22B 逐对相关 0.93；逐个 patch 0.38，RelP 0.19–0.35）。理论上，Shapley 值等于"所有单元一起慢慢打开"时梯度沿途的积分，正是输入
   插值在做的事。
3. **路由器只多出一条通道，不是盲点本身。** dense 模型同样漏掉早期位点（Llama-3.1-8B 上 RelP 把决定性的第 0 层 MLP 排到第 11.5 名；
   在神经元层面，变量绑定任务的 5 个模型（MoE 和 dense 都有）里，IG 的前 50 名有 33–48 个主语位置神经元，RelP 一个都没有）。MoE 特有的只是"效应经由后续层换 expert 来传递"这条通道，而
   冻结路由的方法看不到它（Qwen3）。在 LLaMA-MoE 一族里，RelP 的漏检与路由完全无关。
4. **有一个低成本修补，但只修好一部分。** 把 RelP 在 expert 内部乘积上的 half rule 换成按两句话的精确反事实拆分（新规则 RelP-cf，成本
   不变），前 5 个单元的 rescue 从 0.39 提到 0.54（IG 0.70），在几个格子里完全追平（Qwen3 SVA 取前 20 个 0.97 对 0.78；Mixtral IOI
   0.94 对 0.11）。最实用的是只用 2 步的输入插值 IG：成本约为 RelP 的 3 倍，23 个格子里 22 个与最好方法相差不到 0.05。RelP 论文用的
   "对激活插值的 IG"不是更好的 IG：质量与输入插值相同，成本高 10–27 倍。
5. **三个测试测的是不同的东西；小集合 faithfulness 低，是因为冻结了集合以外的部分。** rescue 与 disruption 本质上是同一个实验；
   faithfulness 要求从早期到后期整条链都在（"缺一不可"），completeness 对有备用通路的单元不敏感。"其余部分照常重算"在 77 个格子里有
   72 个胜过"其余部分冻结在另一句话的值"；路由切换解释不了 faithfulness 的崩塌。
6. **MoE 知识的因果检验。** Mixtral 第 0 层 2 号 expert（一个 expert 承载主语的单复数）是真实的：引擎外独立复现、302 个名词都成立；它
   充分但不必要；不是"只选 2 个 expert"造成的；原因是 Mixtral 的第 0 层 expert 都是 Mistral-7B 第一层 MLP 的完整复制，而路由器把名词
   都送给 2 号。路由统计不能给因果重要性排序；文献按路由或 SAE 标出的"算术 expert""Python expert"在我们的任务上没有因果作用。
7. **RelP 论文在它自己的模型上能复现，但有前提。** 用作者代码在 Llama-3.1-8B 上，"约 200 个神经元就接近完美"成立（原版和修复版都成立）。
   "RelP 胜过 IG"在 Llama 上勉强成立（差 0.06–0.09），在 Qwen3-4B 上反过来；作者原版代码里的 IG 根本没有插值。

---

## 1. 术语

| 名称 | 含义 |
|---|---|
| rescue | 运行反事实的另一句话 B，把选中单元换成句子 A 里的值，看恢复了 A、B 差异的多少（去噪） |
| disruption | 反过来：运行 A，把选中单元换成 B 的值，看破坏了多少（加噪） |
| faithfulness（keep） | 运行 A，只保留选中单元，其余单元换成均值；RelP 论文的测试 |
| completeness（remove） | 运行 A，只把选中单元换成均值，其余照常；越低越好 |
| keep_cf（2×2 缺的那一格） | 运行 A，只保留选中单元，其余单元固定为它在 B 里的值；即 MIB 的"反事实 faithfulness" |
| 单点方法 | 只在一个点上求梯度：RelP、普通梯度（attribution patching） |
| 对输入插值的 IG | 从 B 的输入嵌入到 A 的输入嵌入走一条路径，沿途积分梯度；有标准形式（= EAP-IG）和路径积分形式（= conductance）两种 |
| 对激活插值的 IG | 每次只对一层自己的激活插值（Marks 等的做法，RelP 论文的基线） |
| RelP-cf | 本阶段推出的新规则：把 half rule 换成精确的反事实乘积拆分 Δa·(b+b′)/2 + Δb·(a+a′)/2，单次计算 |
| Shapley 参照 | 把一组单元所有子集都 patch 一遍，算每个单元的平均边际贡献，作为"联合效应"的真值 |
| 早期位点 | 改动的那个词（如主语）在第 0–2 层的单元 |
| 有正负号的排名 | 把有利单元排在前面；按绝对值排会先放进反向写答案的单元 |

---

## 2. 会议上的问题，逐个回答

**问题 1：rescue、faithfulness、completeness 为什么差这么多？** 它们是三个不同的实验（rescue 与 disruption 实为同一个）。
- rescue 测"这组单元够不够"，其余部分会重算，所以奖励信息通路上最便宜的切点：早期位点（对输入插值的 IG 最擅长找）。
- faithfulness 测"只靠这组单元能否做出决定"，其余部分被冻结，所以要求从早期到后期整条链都在（"缺一不可"）：RelP 加插值、IG 都较好。
- completeness 测"缺了行不行"，对有备用通路的单元测不出来：早期单元在这里几乎不重要。
- 达到 50% 所需单元数（SVA）：rescue 1–7.5，completeness 2–17，faithfulness 14–72。单元之间的交互项在 MoE 上为 0.08–0.69。
- 77 个格子里 72 个，"其余部分照常重算"胜过"其余部分冻结在另一句话的值"：faithfulness 低的根源是冻结。
- 换成另一句话作参照，faithfulness 在 SVA 上更低（所有模型、所有排名），因为冻结在另一句话的其余部分会把决定推向错误方向；在非 SVA 任务的
  "不分位置的 expert"上几乎不变（+0.05）；在"某位置上的 expert"上更高（+0.21），因为均值参照把这些单元没覆盖到的位置（包括两句话的共同
  前缀）也换成了均值。
- 对"某位置上的 expert"，均值参照的 faithfulness 实际上失效：保留全部这类单元也只恢复 −0.02 到 0.33，方法排序跟噪声一样（一致性 0.15）；
  用另一句话作参照则恢复 0.83–0.95，排序稳定（0.75）。在另一句话参照下，conductance 在 SVA 28 格、非 SVA 49 格全部最好。
- 达到 50% faithfulness 所需单元数：LLaMA-MoE top-2 约 17 个，与父模型（17.5）相当；Mixtral-8x7B 36 个，是 Mistral-7B（19）的两倍。
  所以 top-2 本身不会让 faithfulness 变难，差别在于一组单元能覆盖多少个（层，位置），以及每个位置需要几个 expert。
- 详见 `results/sections/relp_moe_p10_metrics.md`、`relp_moe_p10_x1.md`；图 `relp_moe_p10_tests_curves.png`、`relp_moe_p10_tests_anatomy.png`。

**问题 2：为什么 IG 比 activation patching 更能抓住联合效应？带走什么结论？** 早期位点是联合博弈（见 0.2）。逐个 patch 只看到阈值起点
平坦的那一段，所以系统性低估联合起作用的单元；IG 让所有单元一起移动，采到中间陡峭的那一段。结论：穷举的逐个 patch 不能当金标准；选单元
应该用路径方法；联合效应要用集合层面的测试来衡量。图 `relp_moe_p10_shapley_scatter.png`、`relp_moe_p10_shapley_sets.png`。

**问题 3：方法之间的取舍，MoE 和 dense 的趋势是否一样？half rule 在 MoE 上是否合理？**
- 成本（每对句子折合前向次数）：RelP / 梯度 4，输入插值方法 27，穷举 patching 90–1,296，对激活插值的 IG 257–737。输入插值方法在每个
  测试上都赶上或超过穷举 patching。
- 趋势在 MoE 和 dense 上一致（IG 最好、RelP 漏早期位点），区别只在 MoE 多出路由通道。
- half rule：在 expert 内部（gate × up）它对排序有帮助（去掉后与穷举的前 20 名重合度从 0.91 降到 0.76），代价是后期写入单元被低估约
  10%。对"路由权重 × expert 输出"这个乘积，怎么处理都一样（冻结、精确拆分、平均拆分、软 top-k 打平）。文献里所有 half rule 的推导都
  是相对零基线的，不适用于 RelP 实际计算的两句话之差；精确的反事实拆分（RelP-cf）是本阶段的修补方案。

**问题 4：SVA 以外的任务。** 12 个非 SVA 任务的四个测试全部补齐（49 个格子），结论与 SVA 一致，见 0.1 的计数。另加成对的语言和算术任务：
最后几层、最后位置的 expert 写出决定（Qwen3 第 43 层 66 号单独承载算术差异的 51%）。

**问题 5：粒度，要不要跨 token 平均？** 同一任务内，"某位置上的 expert"和"不分位置的 expert"挑出的几乎相同（前 20 重合 88–96%）；主语
跨多个 token 时不分位置明显更好（Mixtral CounterFact 取前 20：穷举 0.60 → 0.95，conductance 0.56 → 0.98）。建议：方法比较用"某位置上
的 expert"，跨任务结论和多 token 任务用"不分位置的 expert"。图 `relp_moe_p10_posfree_x9.png`。

**问题 6：横轴改成百分比（稀疏性视角）。** 结论取决于分母：按全部单元算，细粒度 MoE 的电路比 dense 稀疏 10–100 倍；按"该句子对实际
路由到的单元"算，Mixtral 一族与 dense 相当（约 10%），Qwen3、OLMoE 为 1.4–2.1%。建议：横轴主用单元数的对数；跨模型比较电路大小时用
"被路由单元的占比"；"占全部单元的比例"只能附带列出，并注明 MoE 会因此显得稀疏 E/k 倍（Qwen3 16 倍、OLMoE 8 倍、Mixtral 4 倍）。图
`relp_moe_p10_sparsity_expert.png`、`relp_moe_p10_sparsity_neuron.png`。

**问题 7：加 Llama。** Llama-3.1-8B（RelP 论文的模型）跑完了我们的全流程，并用作者代码复现了论文（见 0.7）。Llama 系 MoE 用的是
LLaMA-MoE v2（与 Llama-3 同源、expert 由父模型 MLP 神经元切分而来；Llama-4 Scout 不是 Llama-3.1-8B 的 MoE 版本），见问题 12。

**问题 8：排除 bug，尤其是 Mixtral 那个单独恢复 >90% 的 expert。** 不是 bug：
- 用完全独立的代码（作者环境的 transformers 4.57.3 / torch 2.9）复现，与我们引擎逐对相关 0.999；
- 换成 302 个单 token 名词，97.7% 由这一个 expert 承载 ≥ 90%；去掉 BOS 仍有 0.86–0.98；
- 敲除它差异不变（0.99–1.01）：充分但不必要；
- 图 `relp_moe_p10_l0e002_hf_scatter.png`、`relp_moe_p10_l0e002_breadth.png`。

**问题 9：IG 对输入插值还是对激活插值？最佳实践？是不是不同论文提出的？** 是不同论文：对输入插值 = Hanna 等 2024（EAP-IG），对激活插值
= Marks 等 2024；"EAP-IG-inputs / -activations"的名字来自 MIB。MIB 的结论是对输入插值平均最好。我们的结果相同：对激活插值的 IG 已收敛、
与起点无关，但选择质量低于输入插值（Qwen3 取前 20 个 rescue 0.85–0.89 对 0.94–0.96），成本高 10–27 倍。我们的路径积分形式就是
conductance（Dhamdhere 等 2019），标准形式就是节点级 EAP-IG。

**问题 10：Arora 为什么选对激活插值？** 论文和代码都没给理由；代码是从 Marks 等的实现沿用来的，对输入插值的版本写了但被注释掉，从未在
神经元选择上测试过。

**问题 11：Mixtral 那个早期 expert 别人报告过吗？** 没有（全文检索 69 篇）。文献里出名的 Mixtral expert 是第 1 层 3 号，它在句首 token 上
制造 attention sink，是另一回事。我们也复核了它：把它置零只让主谓一致差异降 4–16%，把句首改路由给别的 expert 则模型完全做不对。

**问题 12：混淆因素——Mixtral 每层只选 2 个 expert。** 不是原因：
- 只改第 0 层的 k（1、2、3、4），整层效应不变（0.97–0.98），2 号 expert 的份额依次为 0.98、0.96、0.87、0.70；
- 把名词强制路由到其他 expert，那个 expert 也能承载（0.16–0.88，按与 Mistral-7B 第一层 MLP 的相似度排序）；
- 同一父模型派生的 LLaMA-MoE v2（top-2、top-1 加共享 MLP）都没有出现单个第 0 层 expert；
- 决定"是否集中在一个 expert"的是单个 expert 写入了多少两句之差（Mixtral 2 号 53–66%；8x22B 没有一个超过 36%，一半由嵌入写入）。

**故事线问题：零基线、不用反事实对（Arora 的做法）。** 零基线下排在最前的是句首 token 上的"超级 expert"（6 个模型中 4 个；Qwen3 恰是
Su 等报告的第 1 层 68 号、第 2 层 92 号、第 3 层 82 号），与句子对的差异无关，留出数据上的 rescue 下降（Qwen3 0.78 → 0.54）。改用数据集
均值基线时，能找到真正专门的 expert（如德语 expert，与成对实验找出的一致）。

**故事线问题：路由论文研究的行为，因果效应如何？** 路由频率能"筛"但不能"排"：按路由选的前 20 个与穷举结果只重合 1–34%（RelP 86–96%），
留出数据上只恢复 0.02–0.36。文献按路由或 SAE 标出的"算术 expert"（Qwen3 第 30 层 76 号）和"Python expert"（第 30 层 113 号）在我们的
任务上没有因果作用。与 Engmann 等的结论一致。图 `relp_moe_p10_routing.png`、`relp_moe_p10_nocf_beh.png`。

**故事线问题：能否说清 RelP 在 MoE 上失败的确切原因，并给出修补？** 原因分三类：线性化（只在一个点上求梯度，dense 模型也有）、half rule
（低估大幅写入）、路由通道（MoE 特有，Qwen3 明显）。修补：RelP-cf 部分修好（见 0.4）；最稳妥的是 2 步输入插值 IG。

---

## 3. 各项实验的结果与出处

### 3.1 方法对比（`results/sections/relp_moe_p10_methods.md`）

![Shapley](../results/figures/relp_moe_p10_shapley_scatter.png)

- **Shapley 参照（所有模型）**：早期位点分三类。一个单元、效应可加：Mixtral-8x7B（2 号 expert 占联合效应 0.95–0.99）、Qwen3-4B、
  Llama-3.1-8B；阈值博弈：Mixtral-8x22B、Mistral-7B（单个合计 0.14–0.50，协同 +3.8 至 +6.3 logit）；近乎纯"缺一不可"：Qwen3-30B（8 个
  单元合起来 0.89–0.96，单个合计 0.02–0.04）；没有早期位点：OLMoE。前 3 个单元的组合：最优 0.82–0.95，按 Shapley 0.77–0.94，EAP-IG
  0.70–0.90，贪心 0.57–0.79，逐个 patch 0.35–0.56，RelP 0.19–0.33。
- **对激活插值的 IG（24 个 SVA 格子）**：不是更好的 IG（见问题 9）。作者的"RelP 加激活插值"在 MoE 上只找回第 0 层效应的 8–10%。
- **神经元级比较（SVA、CounterFact、变量绑定）**：与 expert 层面同样的排序。变量绑定任务取前 50 个神经元：IG 0.35–0.84，普通梯度
  0.25–0.57，RelP 0.06–0.12；RelP 用 2,000 个也恢复不到一半；去掉 half rule 也一样，原因是线性化。
- **低成本修补（123 次运行）**：见 0.4。变量绑定任务上所有 RelP 变体都不行（0.16–0.28，IG 1.00）。

### 3.2 三个测试（`relp_moe_p10_metrics.md`、`relp_moe_p10_x1.md`）

![tests](../results/figures/relp_moe_p10_tests_curves.png)

- 12 个非 SVA 任务 × 5 个模型的四个测试全部补齐；2×2 缺的那一格 77 格全部补齐。
- 取前 20 个单元、非 SVA 任务平均（faithfulness 均值参照 / 另一句话参照 / completeness）：Qwen3 0.07 / 0.14 / 0.65，Mixtral 0.00 / 0.06 /
  0.41，OLMoE 0.20 / 0.37 / 0.42，Qwen3-4B 0.14 / 0.65 / 0.08，Mistral-7B 0.04 / 0.54 / 0.06。
- 我们的均值基线与作者的只差 0.00–0.02，方法排序几乎不变（Spearman 0.96）；零基线让 faithfulness 处处约为 0，不能用。
- 最终建议（"三个测试"分析的最终版，11 月 29 日）：
  - 报告三个实验：替换（rescue；disruption 只作一次一致性核对）、faithfulness（均值参照和另一句话参照都报）、completeness；都用
    K 取对数后的曲线下面积，附置信区间和匹配的随机基线。单元覆盖不到所有位置时，faithfulness 用另一句话作参照，或只在单元所在位置做均值替换。
  - 单一数字用 H（三个测试面积的调和平均）：方法排序在模型间的一致性 0.67–0.68，在非 SVA 格子间 0.75；faithfulness 从不超过随机时写"无定义"。
    G 和 MIB 式距离作为补充；completeness 是跨模型最不一致的测试，但不能被平均掉。
  - 横轴：比较方法用 K 的对数；跨模型比较电路大小用"被路由单元的占比"；"占全部单元的比例"只能附带，并注明 E/k 倍。
- 一处更正：11 月 25 日报给你的非 SVA 统计因为加载 bug 混用了两种单元，修正后最多差两个格子（faithfulness 27 → 25）。

### 3.3 Mixtral 第 0 层 expert、规则、路由统计（`relp_moe_p10_mech.md`）

![early](../results/figures/relp_moe_p10_early_share.png)

- 证据汇总共 17 条，见问题 8、11、12。
- RelP 漏检的原因分解：Qwen3 是路由通道；Mixtral、LLaMA-MoE top-2 是 expert 非线性和归一化（72–80%）；dense 和常开 MLP 是 half rule
  （71–72%）。

### 3.4 Llama-3.1-8B 与作者代码复现（`relp_moe_p10_llama.md`）

- 我们的流程：前 5 个单元 rescue 穷举 0.98、RelP 0.67、IG 0.97–0.99；前 20 个 faithfulness IG 0.62、RelP 加 8 步插值 0.65、RelP 0.43。
- 作者代码：RelP 用 200 个神经元 faithfulness 1.01–1.32、completeness ≤ 0.07，复现"约 200 个神经元"；修好掩码后的作者 RelP 与我们完全
  相同（相关 1.000）；缺失因果掩码对论文曲线影响很小（≤ 0.1）。作者代码的三个缺陷：RelP 替代模型没有因果掩码；IG 基线没有插值；评估
  脚本读不了训练脚本存的文件。

### 3.5 LLaMA-MoE v2（`relp_moe_p10_llamamoe.md`）

![llamamoe](../results/figures/relp_moe_p10_llamamoe_early.png)

- 引擎与模型自带代码逐位一致；三个模型都能做主谓一致（MoE 在 rc 上较弱，0.56–0.62）。
- 早期位点：dense 父模型第 0 层 MLP 承载 0.93；top-1 加共享 MLP 由常开的共享 MLP 承载 0.62，路由到的 expert 约为 0；top-2 分散（0.17、
  0.11、0.22，整层 0.70）。
- 方法排序同前（前 5 个 rescue，IG / 穷举 / RelP）：top-2 0.92 / 0.87 / 0.53，top-1 加共享 0.94 / 0.85 / 0.67，父模型 0.99 / 0.98 / 0.77。
- faithfulness 取前 20 个：LLaMA-MoE top-2 0.52，Mixtral 0.05——Mixtral 的崩塌不是 top-2 造成的。
- **Phase 9 的结论要收窄：** "MoE 每个任务需要更多但更专门的神经元"只在 Mixtral 对 Mistral 上成立；LLaMA-MoE 需要的神经元与父模型相当
  （达到 80%：27–53 对 32–40），跨任务共享略多（0.068–0.071 对 0.059）。可能的原因是神经元池大小（Mixtral 每层是 Mistral 的 8 倍）。

### 3.6 粒度与无反事实实验（`relp_moe_p10_gran.md`）

- 不分位置的 expert：见问题 5。
- 零基线：见"故事线问题：零基线"。
- 代码 vs 散文、德语 vs 英语：Qwen3、OLMoE 的代码路由差异大（总变差 0.54–0.73），Mixtral 很小（≤ 0.13），与文献一致。零基线到处挑出
  句首超级 expert；数据集均值基线找到专门的德语 expert（OLMoE 前三个与成对实验完全一致；Qwen3 的前 20 个去掉后德语降 67%、其他只降
  6%）；Mixtral 找不到专门的 expert。归因方法选出的集合在 9 格中 8 格优于按路由选的集合。

---

## 4. 论文在文献中的位置

- **没人做过的：** 在预训练 MoE 上把多种归因方法与穷举 expert patching 对比，配 dense 对照和四个测试。
- **部分已有、需写清增量的：** 路由通道（Xu 等 2611.26075，fp32、只看 expert 替换、无 RelP 和神经元）；MoE 上的 RelP（Shabalin &
  Piotrowski 2610.24521 附录 N，Goodfire 11 月 10 日报告，都没有因果参照）；IG 路径上冻结路由（Nguyen 2605.23080）；路由统计与因果重要性
  （Engmann 等）；MoE 神经元专一性（Herbst 等，ICML 2026）；dense 模型里早期位点被低估（Marks 等附录 H）。
- 相关工作段落草稿在 `docs/lit/moe_attribution_novelty.md` 1.4；全部 281 条文献在 `docs/lit/references.bib`。

---

## 5. 对之前说法的更正

- Phase 9 对 Mixtral-8x22B 早期位点分散的解释（"单复数由随名词变化的第二个 expert 承载"）不完整，真正决定集中与否的是单个 expert 写入
  多少两句之差。
- Phase 9 的"MoE 需要更多但更专门的神经元"只对 Mixtral 成立。
- "换成另一句话作参照会降低 faithfulness"只在 SVA 上成立。
- 11 月 25 日的非 SVA 统计混用了两种单元（加载 bug，已修正，结论基本不变）。
- 补测试主链挂起 14 小时的原因是 agent 自己暂停了它，不是我当时猜的输出管道写满。
- 文献初扫里的三处：arXiv 2609.35890 不是 EAP-GP 的复现失败；BlackboxNLP 2025 总结论文是 2511.18409；RelP 原论文是 workshop 论文。

---

## 6. 注意事项与没做的

- LLaMA-MoE 只有一个家族、只有指令微调版；它的非 SVA 任务没做 faithfulness / completeness，也没做对激活插值的 IG（后者已证明不值得）。
- Mixtral-8x22B 只有 SVA，已删除（可按锁定版本重新下载）。
- 词义行为没测；"冻结时把路由固定在原句选择"的 faithfulness 没测；变量绑定任务上 RelP 全部失效的原因只用排除法归到注意力 / 归一化冻结。
- 非 SVA 任务上，"RelP 加输入插值"和普通梯度只有按绝对值排序的版本。
- 文献：OpenReview 屏蔽自动访问，ICLR 2026 那篇路由跨层来源的论文和 ICLR 2027 投稿还要人工看一遍。
- 体积大、可重新生成的文件（无反事实实验的汇总张量、路由记录、分块文件、6 个修补实验的路径打分）只保留在本机，没有上传 git。

---

## 7. 需要你决定的事

1. **论文的测试与合成指标**：是否采用第 3.2 节的建议（三个实验、faithfulness 报两种参照、单一数字用 H，横轴用单元数对数，跨模型用被路由
   单元占比）？
2. **主单元**：方法比较用"某位置上的 expert"，跨任务用"不分位置的 expert"，与 dense 比较用神经元？
3. **投稿**：ICML 2027（全文 2027-01-22 截止）还是 COLM 2027（预计 2027 年 3 月底）？两者在同一轮里只能二选一。
4. **第 6 节的空缺**要不要补（每项 1–3 GPU 小时）。

---

## 8. 文件索引

| 内容 | 文件 |
|---|---|
| 英文总报告 | `results/sections/relp_moe_p10.md` |
| 计划、状态、决定 | `docs/relp_moe_phase10_plan.md` |
| 文献综述与分题调研 | `docs/relp_moe_literature_review.md`、`docs/lit/*.md`、`docs/lit/references.bib` |
| 三个测试 | `results/sections/relp_moe_p10_metrics.md`；表 `results/tables/relp_moe_p10_{tests,tests_nonsva,combined_scores,tests_random,sparsity,tradeoff}.md` |
| 12 个任务的 faithfulness / completeness 与 2×2 | `results/sections/relp_moe_p10_x1.md`；`results/relp_p10/x1/` |
| 方法对比（Shapley、IG、神经元、修补） | `results/sections/relp_moe_p10_methods.md`；表 `results/tables/relp_moe_p10_{shapley,igact,neurons,repair}.md` |
| Mixtral 第 0 层 expert、规则、路由统计 | `results/sections/relp_moe_p10_mech.md`；表 `results/tables/relp_moe_p10_{l0e002_hf,l0e002_x3b,early,rules,routing}.md` |
| 粒度、零基线、路由文献的行为 | `results/sections/relp_moe_p10_gran.md`；表 `results/tables/relp_moe_p10_{posfree_a8,posfree_x9,nocf_a10,nocf_beh,nocf_pairs}.md` |
| Llama-3.1-8B 与作者代码复现 | `results/sections/relp_moe_p10_llama.md`；表 `results/tables/relp_moe_p10_llama_{ours,xcheck}.md` |
| LLaMA-MoE v2 | `results/sections/relp_moe_p10_llamamoe.md`；表 `results/tables/relp_moe_p10_llamamoe.md` |
| 图 | `results/figures/relp_moe_p10_*.png`（29 张） |
