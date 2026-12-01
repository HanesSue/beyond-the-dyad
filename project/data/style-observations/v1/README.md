# 真实对话风格观测数据 v1

入口：[执行过的检查Notebook](../../../notebooks/01-inspect-style-observations.ipynb) · [方法与使用说明](../../../docs/18-style-observation-handoff.zh.md) · [代码与复现步骤](../../../experiments/style_observations/README.md)

## 文件字典

| 文件 | 用途 |
| --- | --- |
| `messages.jsonl` | 17,289条原文，游戏内身份、收发人、amindex、原始relative_message_index、year/season、来源行号与原文哈希；`row_index`是数组位置，不是真实时间 |
| `annotations_not_model_inputs.jsonl` | 原说话人意图／接收者判断标签，保留False与NOANNOTATION，不自动作为学习者已知信息 |
| `participants.json` | 84个局内角色的收发量；其中83个有发言，跨局真人身份未知 |
| `streams.jsonl` | 484条有方向的发送序列；同一序列可从发信人或接收者视角读取，不重复计为独立样本 |
| `phase_cells.jsonl` | 同局、同收发人、同年季的消息单元；用于检查阶段和支持量，不决定最终记忆窗口 |
| `history_index.jsonl` | 每条目标消息之前的收发量、按来源分组的数量、最近收发ID；严格排除当前目标与未来消息 |
| `baseline.npz` | 对齐ID、18个feature ID、count、opportunity、rate、valid、review_required；rate里的NaN表示没有机会 |
| `feature_schema.json` | 坐标名称、证据位置所属文本、缺失原因和自动规则限制 |
| `embedding_index.jsonl` | 每方法×消息的数组行号、原token数、截断／有效／缓存复用状态 |
| `leave_one_game_out.json` | 12组整局留出定义；新增拟合步骤需在训练局内完成 |
| `support_summary.json` | 全局与逐游戏覆盖、缺失、短文本／复制标记、历史支持及向量完整性 |
| `consistency_blocks.jsonl` / `consistency_summary.json` | 多消息分半检查、单元支持量、逐游戏结果；不等同于心理测量信度或因果证据 |
| `worked_example.json` | 根据历史支持量选定的一条实际目标与历史汇总，未按风格结果挑选 |
| `preparation_manifest.json` / `encoding_manifest.json` / `summary_manifest.json` | 各步骤来源、版本及产物哈希 |
| `release_manifest.json` | 最终核查状态和大型资产的位置／哈希 |

## 大型资产

发布版将三项必需资产放在本目录的`assets/`中：两套768维NPZ向量，以及gzip压缩的SQLite证据库。每条消息的数组行由ID严格对齐，不依赖肉眼排列顺序。克隆仓库后，在仓库根目录执行：

```bash
python3 project/experiments/style_observations/transfer.py --restore
```

程序会核验已发布文件及还原后的哈希，将资产恢复到`.cache/style-probe/observations-v1/`，随后可直接运行检查Notebook，无需重新编码。恢复操作仅依赖Python标准库；读取向量和Notebook需要NumPy。模型权重、虚拟环境和中间编码分片不属于读取本数据包所需资产。

## 一条观测应如何理解

例如某维得到 `count=4, opportunity=10, value=0.4`，表示当前规则识别了10次适用机会、其中4次命中；它不代表“心理风格强度为0.4”。`0/0`保留缺失，`0/10`才是观测到的零。需要人工核查的坐标会保留标记。

默认模型输入接口只返回当事人可见的历史消息ID及当前交流身份／阶段；目标文本和风格另外读取。`same_text_messages_in_game_audit_only`使用整局信息，只能用于描述性核查，不能作为预测时已知变量。局面分数、真假标签等也未进入默认接口。

ConvoKit已退出当前候选路线；历史试验保留归档。本数据仅使用原v1规则、CISR与StyleDistance。数据包交付的是可检查的人类语言观测，尚未拟合认知机制或确认跨伙伴迁移。
