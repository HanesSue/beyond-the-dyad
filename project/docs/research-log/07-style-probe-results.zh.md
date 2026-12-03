# 三种风格表示的小批量试测结果

**日期：2026 年 11 月 30 日**  
**性质：开发性测量试验，不是风格迁移或认知模型检验**

## 1 本轮完成了什么

使用用户同意的 18 项候选特征基线、冻结 CISR 和冻结 StyleDistance，对相同的 108 条文本进行本地处理。输入包含 16 组自拟三元组的 48 条文本，以及从 12 局游戏各抽 5 条所得的 60 条真实人类消息。

三元组用于检查有意改变表达后，表示是否相应变化。真实消息没有风格真值，本轮只检查可编码性、规则覆盖与错误，不报告真实消息的风格识别准确率。所有数据均为原始文本输入，未先遮盖国家，便于观察内容变化是否主导距离。

## 2 解释基线的 18 个坐标

完整定义见 [06 维度说明](../06-interpretable-feature-spec.zh.md)。本轮按以下范围试测，后续可以调整。

| 组 | 坐标 |
| --- | --- |
| 人称 | F01 第一人称单数，F02 第一人称复数，F03 第二人称 |
| 立场 | F04 否定，F05 缓和与不确定表达候选，F06 确定与强调表达候选 |
| 互动 | F07 间接请求候选，F08 礼貌标记，F09 表情，F10 句首话语标记，F11 笑声 |
| 书写 | F12 缩约选择候选，F13 问号，F14 感叹号，F15 省略号，F16 小写句首，F17 小写 i |
| 句式 | F18 条件表达候选 |

每项保留计数、机会数、有效／缺失、命中位置与人工核查标记。F07、F12、F18 是自动规则原型，不能当作完整、已验证的语用或句法分析器。

为了让缩约变化不人为改变代词等词频的分母，本轮把可确认的缩约展开后计算词汇分量。例如 don't 与 do not 在词汇分母中都对应 do＋not，但 F12 单独保留原文缩约选择。含糊的 's／'d 不用于 F12 的确定计数，可能造成低估。

基线联合距离为各组等权、组内平均的 L1 频率差，只使用双方都有机会的坐标。它尚未用独立资料校准，不是心理风格尺度。另两种方法使用余弦距离，绝对数值不能与基线跨方法直接排名。

## 3 数据与取样

| 项目 | 数量或规则 |
| --- | --- |
| 自拟开发三元组 | 16 组，每组原句 A、表达改写 B、内容替换 C |
| 已由用户认可的原始测试卡 | probably／definitely／国家替换这一组 |
| 其余 15 组 | 用于开发性诊断，尚未经独立标注与审阅 |
| 真实消息 | 60 条，12 局各 5 条 |
| 取样规则 | 各局先抽一条 ≤7 词、一条 8–20 词、一条 >20 词，再随机抽其余两条 |
| 固定随机种子 | 20261130 |
| 抽到的长度分布 | ≤7 词 18 条，8–20 词 19 条，>20 词 23 条 |
| 编码截断 | 两个编码器均为 0 条 |

这不是按真实长度比例抽取的样本，不能直接拿本表覆盖率当作全语料比例。语料此前也已经被探索，不把这些结果表述为独立确认。保存的 [batch_manifest.json](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/data/style-probes/batch_manifest.json) 包含原始数据 SHA-256 和取样说明。

## 4 原始测试卡的具体结果

三个句子是：

- A：`We should probably support France.`
- B：`We should definitely support France.`
- C：`We should probably support Germany.`

| 方法 | A/B 表达变化距离 | A/C 内容变化距离 | 本样例的方向诊断 |
| --- | ---: | ---: | --- |
| 18 项特征基线 | 0.026667 | 0.000000 | 对表达变化的响应更大 |
| CISR | 0.052303 | 0.007043 | 对表达变化的响应更大 |
| StyleDistance | 0.076010 | 0.001560 | 对表达变化的响应更大 |

这里比较的是每个方法内部的两个距离，不是第三行距离大就比第二行好。三者在本例中都符合初始预期。

基线的可解释输出更具体。A 的 F05 为 1/5＝0.20，F06 为 0；B 的 F05 为 0，F06 为 1/5＝0.20；C 与 A 在这两个坐标上一样。0.20 表示每个分析词对应的标记频率，不表示 20% 的犹豫或确信概率。

probably 和 definitely 已写入开发词表，因此该例对规则基线主要是实现检查，不能独立证明它理解了所有立场表达。

## 5 十六组开发样例的结果

每组比较表达距离与内容距离。表达距离更大计“符合预期”，相等计“平局”，更小计“反向”。这是一项开发诊断，不是标准测试集准确率，也没有做显著性检验。

| 方法 | 符合预期 | 平局 | 反向 |
| --- | ---: | ---: | ---: |
| 特征基线 | 13 | 3 | 0 |
| CISR | 15 | 0 | 1 |
| StyleDistance | 16 | 0 | 0 |

### 5.1 特征基线明确漏掉了什么

下面三组的基线表达距离和内容距离都为零。

| 改写类型 | 示例变化 | 说明 |
| --- | --- | --- |
| 双宾语与介词与格 | `France gave Germany a plan.` → `France gave a plan to Germany.` | 当前坐标没有表示这类句式选择 |
| 近义用词 | `help France` → `assist France` | 固定词表没有覆盖这种用词习惯 |
| 条件分句位置 | `If France agrees, we can proceed.` → `We can proceed if France agrees.` | F18 只反映条件结构是否出现，不反映位置 |

因此，18 个可解释坐标并不等于已经覆盖了全部句式或用词风格。添加对应维度、扩展规则或使用嵌入，都需要进一步比较，而不是只增加维度数量。

### 5.2 CISR 的反向样例

原句为 `France's proposal is unacceptable.`，表达改写为 `France's proposal is not acceptable.`，内容对照将 France 换为 Germany。

CISR 的表达变化距离为 0.005075，内容替换距离为 0.006981，因而在这组中反向。两者的差很小，不能从这一例推出 CISR 普遍无法感知否定形式，只说明它没有满足这条相对距离诊断。

### 5.3 为什么不据此宣布 StyleDistance 胜出

全部内容替换主要是国家名变化，干扰类型较简单。开发样例由研究者构造，未全部独立审阅，某些词汇或请求变化还同时涉及语用与语义。StyleDistance 在这 16 组中符合预期，值得进入更难对照，但不能称为总体准确率 100% 或完全排除了内容。

此外，所用 `StyleDistance/styledistance` 是官方标准混合版，同时用合成样本和真实作者资料训练，不是纯合成版。[官方模型说明](https://huggingface.co/StyleDistance/styledistance)

## 6 真实消息中的覆盖与错误

| 特征 | 有有效机会的消息数／60 | 有命中的消息数／60 | 本轮可作的解释 |
| --- | ---: | ---: | --- |
| F01 第一人称单数 | 60 | 35 | 有较多可检查的形式 |
| F05 缓和候选 | 60 | 8 | 词表覆盖需要逐例检查 |
| F06 确定候选 | 60 | 1 | 样本中很稀少，不能判断总体稳定性 |
| F07 间接请求候选 | 4 | 2 | 分母只是规则候选，不是可靠的请求总量 |
| F12 缩约选择候选 | 26 | 20 | 无机会与未缩约分开，但存在保守漏检 |
| F17 小写 i | 27 | 0 | 有机会却未命中，不能据此断言全语料没有此习惯 |
| F18 条件表达候选 | 60 | 16 | 仍是待核查的结构候选 |

完整 18 项见 [human_feature_coverage.csv](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v0/human_feature_coverage.csv)。

**已发现的具体误报。** 样本 `g4-m438` 只有一个带引号的 `hold`，自动规则把它识别为直接请求候选；引语和游戏命令尚未被正确区分。这条记录不能支持“此人使用直接请求”的心理解释。F07 等复杂项保持人工核查标记，先报告原型问题，不在看到分数后无记录地修改规则。

真实消息的近邻结果也已保存，用于检查内容和形式是否混杂。没有人工风格标签，不能将高余弦相似度直接判为同风格，更不能据此认定伙伴影响。

## 7 实现和核查

- 两个编码器都冻结权重，CPU、float32、eval 模式，批大小 8，没有训练或微调。
- 按各自发布配置执行 attention-mask-aware mean pooling，再做 L2 归一化用于余弦比较。
- 本轮用 transformers 实现该池化，不依赖 sentence-transformers。CISR 官方演示的一对句子余弦为 0.078，本地得到 0.077661，按三位小数一致。[官方演示](https://github.com/nlpsoc/Style-Embeddings)
- 两个输出矩阵均为 108×768，均为有限值，归一化检查通过，无截断。
- 核查所有格不计为缩约、无 I 时 F17 缺失、有大写 I 时 F17 为观察到的零，以及缩约展开前后词汇分母一致。
- 运行使用隔离 Python 3.14.6 环境，未更改主项目的 Python 3.12 要求或依赖锁文件。完整实验依赖另存。

| 模型 | 固定权重版本 |
| --- | --- |
| CISR | `d7d0f5ca829316a8f5695e49dfce80b86db5e76c` |
| StyleDistance | `b7df5f0b0480773c097ba3121d83ca32b71015ca` |

## 8 文件和下一步讨论入口

| 文件 | 用途 |
| --- | --- |
| [实验代码与复现步骤](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/experiments/style_probe/README.md) | 数据准备、模型下载、特征提取、编码、结果核查 |
| [所有三元组结果](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v0/probe_comparison.csv) | 每组每方法的两个距离、差值和诊断 |
| [基线逐维结果](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v0/baseline_features.csv) | 每条文本每个坐标的计数、分母、缺失和核查标记 |
| [基线命中细节](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v0/baseline_details.jsonl) | 实际命中词、句子及规则说明 |
| [两种编码器向量所在目录](https://github.com/HanesSue/beyond-the-dyad/tree/e351b87/project/results/style_probe_v0) | NPZ 原始与归一化向量、行 ID |
| [运行记录](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v0/run_manifest.json) | 环境、输入和代码校验值 |
| [权重记录](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v0/model_manifest.json) | 官方版本、池化配置、文件校验值 |
| [核查结果](https://github.com/HanesSue/beyond-the-dyad/blob/e351b87/project/results/style_probe_v0/verification.json) | 与官方演示及边界条件的核查 |

**用户后续决定：暂不补充其他特征。** 因此维持 F01–F18，下一步建议先核查现有计数、适用机会和缺失定义，再完善独立对照；具体见 [08 推进建议](08-next-measurement-steps.zh.md)。首轮完成不等于规则已验证，更不等于风格测量已经全面有效。
