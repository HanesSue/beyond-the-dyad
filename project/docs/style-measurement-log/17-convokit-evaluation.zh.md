# ConvoKit 对本项目的适用性与同材料试测

> **后续决定（2026-12-01）：** 用户决定不再采用ConvoKit，回到v1、CISR与StyleDistance，完成完整人类语料的观测交付，见[18](18-style-observation-handoff.zh.md)。下文是当时的评估与建议，保留为归档，不代表当前路线。

**日期：2026-12-01。状态：官方资料与源码已核查；三组特征已加入本地实验并完成同材料比较。**

**结论：值得纳入，但目前更适合作为可解释补充。** 两套礼貌特征可以提供比原 F08 更细的表达策略，8 类功能词可以补充用词类别。它们的默认输出尚不足以替代本项目的广义风格表示；官方 Coordination 分数也不能直接回答历史输入是否迁移到第三方输出。现有“v1 可解释参照＋CISR 优先＋StyleDistance 对照”继续保留，ConvoKit 三组结果单独保存，不改变原 18 维或据此筛选显著的影响。

## 1 它是什么，哪些组件与我们的任务有关

ConvoKit 是对话分析工具箱，统一管理 Corpus、Conversation、Utterance、Speaker，并提供不同研究的测量或分析模块；它本身不是一个统一的风格编码器或认知适应模型。[1] 本轮核查并运行的是 PyPI 官方发布的 **ConvoKit 5.0.0**，而非根据部分仍显示 4.1.2 的文档标题猜测版本。[2]

| 组件 | 能提供什么 | 本项目判断与本轮状态 |
| --- | --- | --- |
| Corpus / Speaker / Utterance | 按人、对话和消息组织文本及元数据 | 很适合数据管理；已接入现有样本，保留对象、游戏和消息顺序 |
| PolitenessStrategies：politeness_api | 原版礼貌策略相关的 21 个二元标记 | 已试测；可解释，但部分坐标直接包含人称和正负词汇 |
| PolitenessStrategies：politeness_local | 18 个较细的局部表达标记 | 已试测；适合区分感谢、道歉、请求形式等，单条短消息较稀疏 |
| Coordination | 回复中某类功能词出现的条件概率，减去本人回复的基准概率 | 官方算法仅做人工构造的已知回复关系检查；未在真实消息上构造回复关系 |
| Coordination 的词类标注 | article、auxverb、conj、adverb、ppron、ipron、preps、quant 八类是否出现 | 已作为独立 8 维向量试测；**不是 Coordination 分数** |
| PhrasingMotifs | 从依存句法中学习反复出现的表达结构 | 有后续价值，当前未运行；需要训练折内学习词表、检查覆盖及内容残留 |
| PromptTypes / ExpectedContextModel | 按表达及回应语境刻画话语类型 | 更接近“这类话通常引出什么回应”；与风格有联系，也易反映交流任务，不作为立即替代品 |
| FightingWords / Bag-of-words / TF-IDF | 找出两组文本的区别词或词汇表示 | 可作解释与内容检查，但默认无法把话题词与风格词分开；当前未运行 |

礼貌模块对应的研究基础分别是 Danescu-Niculescu-Mizil 等（2013）和 Fu、Fussell、Danescu-Niculescu-Mizil（2020）。后者研究如何在具体交流条件下用细分策略改写表达。[3–4] 这为采用有名称的多维标记提供依据，并不意味着这些标记已在 Diplomacy 中通过人工验证，也不意味着它们是人的内部心理参数。

PhrasingMotifs 与 PromptTypes 的接口、默认过滤和学习步骤见官方文档。[5–6] 其中 PromptTypeWrapper 默认偏向问句、句首大写，并有频次门槛，不能不加检查就用于我们的非正式短私信。FightingWords 默认清洗还会丢弃标点、大小写等本项目关心的线索。[7]

## 2 对我们而言，“风格向量”实际会是什么

本轮直接使用官方输出，不重新训练模型，也没有把坐标加权成一个“礼貌总分”。

例如，local 集合中的原名包括：

- `Gratitude`：感谢相关表达。
- `Apology`：道歉相关表达。
- `Greeting`、`Please`、`Please.Start`：问候、非句首／句首 please。
- `Hedges`：规则词表中的缓和标记。
- `Subjunctive`：本集合主要匹配 could/would you、could/would u 等形式。
- `Indicative`：本集合主要匹配 can/will you、can/will u 等形式。
- `Reassurance`：no worries、no problem 等安抚表达。

这些名称对应的是特定检测规则。例如 `Subjunctive` 不是对所有英语虚拟语气的全面识别，`Direct_question` 也不是直接请求的人工判断器。API 的这个规则关注句子开头附近的 what/why/who/how。不能用它覆盖用户此前对 can you、talk to me 和隐含合作请求作出的功能判断。

对消息 \(u\)，每个原生坐标为：

\[
x_{u,j}=\mathbf 1\{\text{官方规则在消息 }u\text{ 中检出标记 }j\}.
\]

对截止点以前、固定来源或对象的 \(N\) 条消息，汇总为：

\[
\bar x_j=\frac{\sum_{u=1}^{N}x_{u,j}}{N}.
\]

假设过去 20 条 A→P 消息中有 4 条包含感谢标记，这一维为 0.20，证据保存为 **4 条命中／20 条消息**。这不等于“20 次可以道谢的机会中选择道谢 4 次”，也不等于“P 学会了 20% 的感谢风格”。

原基线的“命中数／使用机会数”与这里的“命中消息数／消息数”含义不同。无标记的消息在后一种测量中贡献观测到的 0；解析失败则应另记缺失。本轮没有空文本，全部解析完成。若未来要改成按词或句法机会计数，须重新定义命中单位、合并重复的证据片段并验证，不能直接将 marker 列表长度当频次。

## 3 已经怎样接入实验

先保存[比较协议](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/convokit_probe/protocol.json)，再提取、评分，没有根据结果调整维度或权重。

| 项目 | 实际执行 |
| --- | --- |
| 共同对照 | 用户已整批通过的 36 组三元组、108 条文本；20 组表达／内容竞争与 16 组意义敏感诊断仍分开 |
| 真实消息 | 上一轮按元数据选定的游戏 1、2，共 5,920 条；另外覆盖原 60 条真实消息核查样本 |
| 去重后输入 | 6,078 个唯一消息／材料 ID；原 60 条中有 10 条已在两局样本内 |
| 解析与提取 | 官方 TextParser＋en_core_web_sm 3.8.0，spaCy 3.8.18；NER 关闭；再运行两个礼貌集合及功能词标注 |
| 训练 | 无模型微调、无风格参数拟合、无外部 LLM 调用；复用现有三个方法的冻结结果 |
| 三元组距离 | 各原生集合内部的等坐标平均绝对差；保留平局，未将平局计为正确 |
| 真实消息稳定性 | 相同 74 个至少 20 条消息的“发信人×收信人×年×季节”单元，取最早 5／10／20 条，复用相同分半种子和参照单元 |

玩家身份使用游戏内 `(game_id, country)`，对话容器使用游戏内无方向国家对；每条消息仍保留发送方向、对象、阶段和 amindex。ConvoKit 官方也提供同一 Diplomacy 语料，其 conversation 定义为一局中的双方全部消息，timestamp 亦指游戏内序号。[8] 我们没有重新下载或混入另一份语料。

当前本地原始数据没有明确的“回复哪条消息”字段，所以接入时 `reply_to=None`。官方 ConvoKit 版本虽定义了这个字段，其存在本身不保证它是人工标注或真实阅读后的回复关系。本轮不据此推断我们的缺失字段，也不将“同一对话的上一条消息”默认为真实回复。

## 4 共同对照结果：它有明确长处，但覆盖面较窄

“正向”表示：同内容改表达所产生的距离，大于换普通内容所产生的距离。

| 方法 | 正向 | 平局 | 反向 |
| --- | ---: | ---: | ---: |
| 现有 v1 基线 | 20 | 0 | 0 |
| CISR | 20 | 0 | 0 |
| StyleDistance | 18 | 0 | 2 |
| ConvoKit politeness_api | 6 | 8 | 6 |
| ConvoKit politeness_local | 4 | 15 | 1 |
| ConvoKit 8 类功能词标记 | 5 | 12 | 3 |

**这不是六种方法的总体准确率榜。** 材料最初按我们的 18 个候选维度构造，不是各工具覆盖范围均衡的独立测试集。ConvoKit 的礼貌模块没有覆盖全部这些维度，高平局有相当一部分是范围不匹配。这张表支持“原生礼貌集合暂不能替代广义风格表示”，不支持“礼貌模块质量差”或“CISR 已全面验证”。

两个礼貌集合在 F07 请求形式与 F08 please 两类共 4 组中均得到正向排序。一个实际输出例子是：

| 原材料 | local 检出 |
| --- | --- |
| Could you review the northern plan? | `Subjunctive=1` |
| Please review the northern plan. | `Please.Start=1` |

这给我们两个有名称的观察，而非只有“向量距离变化了”。原 F08 将部分 please、thanks、sorry 归在同一个维度，ConvoKit 可把它们分开保留，是有实际价值的细化。

另一组揭示限制：

| 原材料 | API 检出 |
| --- | --- |
| The northern border is secure! | `HASPOSITIVE=1` |
| The northern border is secure. | `HASPOSITIVE=1` |
| The coastal route is open! | 该坐标为 0 |

在该组中 API 没有感知感叹号变化，反而随 secure→open 的用词变化而改变；这解释了该组反向结果。local 集合在这里全部相同。它们不应作为已排除内容差异的通用距离。

此前用户核查的真实句 `Talk to me. If we don't work together austria/russia will win` 在 local 集合中没有标记。换用工具箱没有解决我们已经发现的直接请求和隐含合作请求边界。

逐组结果、变化坐标和全部证据片段见[结果目录](https://github.com/HanesSue/beyond-the-dyad/tree/e351b87/project/results/convokit_probe_001)，不是凭几个展示例子作判断。

## 5 真实消息结果：可以汇总，但不能忽略稀疏与长度

在 5,920 条消息中，local 规则检出 `Apology` 129 条、`Gratitude` 130 条、`Hedges` 569 条、`Please` 26 条、`Please.Start` 11 条。这些是自动标记覆盖量，不是经人类确认的真实心理状态或召回率。

local 集合有 **3,075／5,920 条消息的全部 18 维均为 0**，约 51.9%。这表示它们没有这组标记，不能说这些消息“没有风格”。因此 local 不适合独自承担全体消息的风格表示。

同一批 74 个单元中，平均各坐标的分半绝对差如下。数字是分别取游戏内中位数、再对两局等权平均；不是将所有重复分半当独立样本。

| 方法 | 5 条消息 | 10 条消息 | 20 条消息 |
| --- | ---: | ---: | ---: |
| API 礼貌标记 | 0.1524 | 0.1089 | 0.0821 |
| local 礼貌标记 | 0.0556 | 0.0485 | 0.0407 |
| 8 类功能词标记 | 0.3000 | 0.2083 | 0.1517 |

每种方法都随汇总量增加而更一致。不过不能横向据此说 local 比其他方法可靠：它的标记更少出现，很多坐标两半都为 0。20 条消息时，local 每块出现过的坐标中位数为 6／18；5 条时还有 4／74 个全零块。对相同的 69 个有参照单元，local 自身两半差异 0.0406，换成同阶段不同发信人的参照为 0.0431，差距较小；这不构成已识别出稳定个人风格的强证据。

复用上一轮包含身份、阶段、长度及粗任务词的样本内线性设计后，新增长度项对应的解释变异为 API 0.0972、local 0.0280、功能词标记 0.2114。这只是各自测量空间中的描述性关联，不是“被污染百分比”，也不是外部人的影响。功能词中的 article 标记与长度的条件相关约为 0.507。

直觉上，一条两词消息与一条五十词消息，后者更容易“至少出现一次冠词”。即使每个词位使用冠词的倾向相同，也会有这种区别。在独立词位的简化例子下，至少出现一次的概率是 \(1-(1-p)^L\)，随长度 \(L\) 增加。**因此二元出现率不是自动消除了内容、长度或游戏进程的风格指标。**

## 6 为什么 Coordination 不能直接作为本项目答案

官方算法继承 Danescu-Niculescu-Mizil 等（2012）的回复协调定义：[9]

\[
C_j(P,A)=P(P\text{ 的回复含 }j\mid A\text{ 的原话含 }j)
-P(P\text{ 的回复含 }j).
\]

例如，假设 P 回复 A 共 10 次，A 使用冠词的 5 次中 P 有 4 次也使用；P 的 10 次回复中总计 6 次使用。则分数为 \(4/5-6/10=0.2\)。这是相对于 P 自身基准的即时呼应，不是简单的两人相似度。

本轮另外构造了四组明确回复关系，官方算法得到预期的冠词协调分数 0.5；测试也核查“A 每次都用冠词”时分数为 0，以及缺少足够原话标记时该坐标不应填零。这仅证明已正确运行算法。

**我们的主问题不同：A 的多条历史输入发生变化后，P 对 B 的表达是否改变。** 普通 reply-conditioned Coordination 不会自动把 A→P 的累计暴露接到后来的 P→B，也不自动控制 P 原有表达、B 的输入和阶段变化。它可以成为将来明确回复子集上的补充对照，但不能替代长期、分来源的历史表示与竞争认知模型。

## 7 建议怎样纳入项目，以及下一步的优先顺序

当前采用以下分工，三组 ConvoKit 向量都已经可复用：

```mermaid
flowchart TD
    A[保留原文、发送人、接收人、游戏内顺序] --> B[原 v1：18 维计数与机会]
    A --> C[CISR：768 维广义风格候选]
    A --> D[StyleDistance：独立对照]
    A --> E[ConvoKit：API 21 / local 18 / 功能词 8]
    B --> F[按来源或对象保存历史观测、证据量与截止点]
    C --> F
    D --> F
    E --> F
    F --> G[后续：在相同留出游戏上比较认知适应机制]
```

**第一，优先人工核查 local 提供的细分策略。** 对感谢／道歉／安抚／could-you 等标记同时抽取命中和未命中的真实句，保留阶段、长度和上下文。判断是否真是对应表达，能否找到常见漏检；只核查命中句不能估计召回率。现有证据片段已保存，可直接生成下一批材料。

**第二，补充有针对性的新测量对照。** 下一批应加入感谢↔道歉、同一请求的不同表达、同一标记在不同内容中的实例，并保留我们原来关心的立场／标点等维度。材料冻结后再比较，不在这次已看过结果的 20 组里挑选一个“更漂亮的”分数。

**第三，处理消息长度与证据量。** 保留原生出现率作可复现参照；新的频次／机会测量必须另立版本，先定义命中单位再验证。对稀有维度保留 hit_messages、n_messages 与缺失原因，不能用一个合并相似度掩盖样本支持不足。

**第四，再决定是否尝试 PhrasingMotifs。** 它与用户希望不预押特定句式的目标有关，但需要从训练游戏中学表达词表，在留出游戏检查覆盖。遮盖名词的启发式也会改变人称等我们关心的信息；这是需要明确取舍的新表示，当前没有宣称它已实现风格／内容分离。

在这些核查前，ConvoKit 的最佳定位是“有文献出处、能返回证据片段的额外测量通道”。最终是否更有用，应看它在独立材料和留出游戏中能否增加测量效度及认知模型的区分能力，而不是是否更容易得到预期的跨伙伴迁移。

## 8 复现文件与验证

- [协议、提取、分析和测试代码](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/convokit_probe/README.md)。
- [冻结依赖](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/convokit_probe/requirements.lock.txt)：Python 3.12.16，独立 `.venv-convokit-probe`；仅安装本轮模块所需依赖，未改变主项目或原神经编码器环境。
- [原生坐标定义](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/convokit_probe_001/feature_schema.json)、[共同对照结果](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/convokit_probe_001/challenge_summary.json)、[真实消息覆盖与长度](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/convokit_probe_001/coverage_and_length.json)、[分半结果](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/convokit_probe_001/reliability_summary.json)。
- `extraction_manifest.json` 与 `analysis_manifest.json` 记录输入、代码、官方包文件、英语解析模型和输出哈希。完整解析保存在 Git 忽略缓存，选定样本证据在 `marker_audit.jsonl`。
- 六项测量合同测试及来源／产物／坐标／时间截止点核查均通过；没有提交或推送 Git，没有拟合影响参数。

## 参考资料

1. Chang, J. P., et al. (2020). [ConvoKit: A Toolkit for the Analysis of Conversations](https://aclanthology.org/2020.sigdial-1.8/). SIGDIAL.
2. [ConvoKit 官方 PyPI 发布](https://pypi.org/project/convokit/5.0.0/)；[官方工具目录](https://convokit.cornell.edu/features.html)；[PolitenessStrategies 文档](https://convokit.cornell.edu/documentation/politenessStrategies.html)。本轮还逐项读取了官方 5.0.0 源码，哈希见运行清单。
3. Danescu-Niculescu-Mizil, C., et al. (2013). [A computational approach to politeness with application to social factors](https://aclanthology.org/P13-1025/). ACL.
4. Fu, L., Fussell, S., & Danescu-Niculescu-Mizil, C. (2020). [Facilitating the Communication of Politeness through Fine-Grained Paraphrasing](https://aclanthology.org/2020.emnlp-main.416/). EMNLP.
5. [PhrasingMotifs 官方接口、CensorNouns 与训练频次说明](https://convokit.cornell.edu/documentation/phrasingMotifs.html)。
6. [PromptTypes 官方接口与默认过滤](https://convokit.cornell.edu/documentation/promptTypes.html)。
7. [FightingWords 官方接口与清洗规则](https://convokit.cornell.edu/documentation/fightingwords.html)。
8. [ConvoKit Diplomacy 字段与对话定义](https://convokit.cornell.edu/documentation/diplomacy.html)。
9. Danescu-Niculescu-Mizil, C., Lee, L., Pang, B., & Kleinberg, J. (2012). [Echoes of Power: Language Effects and Power Differences in Social Interaction](https://www.cs.cornell.edu/~cristian/Echoes_of_power_files/echoes_of_power.pdf). WWW；[Coordination 官方实现说明](https://convokit.cornell.edu/documentation/coordination.html)。
