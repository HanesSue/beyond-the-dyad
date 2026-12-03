# 仓库整理后的完整性核查与补充

**日期：2026-12-02（纽约）。请求人：Luis Zhang；核查与修复：Codex协助。** 本次检查技术完整性，不替小组改变研究问题、模型假设或阶段决定。修改在`codex/reorganization-audit`，没有直接提交或推送main。

## 1. 结论

**主要认知算法、原始人类语料和v1特征没有丢失。** 很多“删除”是迁移或合并：核心包接替了旧观测读取／测量接口，实验脚本接替多个一次性脚本，17份讨论记录移到了research-log。新旧默认参数和四种认知机制保持一致。

但并非所有删除都有等价替代。本次补齐了：

1. 历史观测、协议、人工审阅记录、结果和完整向量的恢复／缓存兼容。
2. 当前缓存的身份、版本、形状、token长度与截断检查；认知模型继续排除截断观测。
3. 每轮结果的原始数据、缓存、代码、依赖锁文件和输出哈希，恢复可检查的来源链。
4. 独立运行目录与非空目录保护，防止同一留出局的新实验覆盖旧结果。
5. Notebook全部参数展示、训练局设置、结果保存、可选恢复；自动执行副本与源文件清空分开。
6. 新旧文件映射、验证命令和使用说明。没有把旧独立环境或旧代码整套放回活跃目录。

## 2. 对照的是哪两个版本

- 整理前：[`21b21e71aa5d8dfff3e9565d7c85710c29d7d4e9`](https://github.com/HanesSue/beyond-the-dyad/tree/21b21e71aa5d8dfff3e9565d7c85710c29d7d4e9)，包括此前风格观测及刚完成的认知实验环境。
- 整理后：[`6869146555366cf85a82d99383518a163aa1eefb`](https://github.com/HanesSue/beyond-the-dyad/tree/6869146555366cf85a82d99383518a163aa1eefb)，即本次开始时的本地main／origin/main，合入目录整理PR后的状态。
- 风格观测最早完整发布还可追溯到`e351b87`；它已经包含在上述整理前提交中。

检查了Git文件树与重命名／删除记录、现行核心包和实验入口、配置、测试、Notebook、文档链接，以及恢复后历史文件的Git blob和SHA256。二进制观测和结果按哈希／数组比较，不根据文件名猜测是否等价。

## 3. 关键文件去了哪里

| 以前的位置／功能 | 当前对应 | 核查结论 |
| --- | --- | --- |
| `datasets/diplomacy/*.jsonl` | 原路径，`diplomacy.Processor`读取 | 原始文件未改；12局17,289条消息保留 |
| 旧`baseline_features_v1.py` | `project/src/beyond_the_dyad/features.py` | 全部311,202个计数／机会单元与冻结结果一致 |
| 旧`store.py`的收发历史查询 | `project/src/beyond_the_dyad/exposure.py` | 局内身份、严格目标之前、本人可见及来源分组保留；全语料历史哈希测试通过 |
| 旧冻结向量及编码脚本 | `embeddings.py`与`.cache/embeddings/` | 版本仍固定，但旧NPZ不能直接复用；本次新增经过核查的导入 |
| 旧`project/data/`的观测、协议、审阅元数据 | 历史Git＋本次恢复到忽略的outputs | 已恢复原始版本；没有重新伪造人工审阅或覆盖现行材料 |
| 16／36组三元组 | `project/experiments/materials/` | 每组ID及A／B／C文本完全相同 |
| 60条人工核查样本 | `_shared.sample_human_messages` | 当前固定抽样的60条ID及顺序与旧样本相同 |
| 10条F07人工判断及后续澄清 | `materials/request_review_001.json` | 原回答、分歧和澄清仍保留，原文与当前语料对应 |
| `beliefs.py`、`replay.py`、`regression.py` | 同名文件，接口改用DataFrame | 不是另换一种机制；已做全默认折数值对照 |
| `runner.py` | `cognitive_model/fitting.py`＋`model_comparison.py` | 拟合／评分／保存被拆开；本次补回来源记录和不覆盖保护 |
| `run.py`、独立恢复入口 | `model_comparison.py`、`model_recovery.py` | 单折、12折及闭环恢复入口仍在 |
| `default_config.json` | `ExperimentConfig`及每轮`config.json` | 不是参数失踪；默认值相同。另提供旧JSON到当前格式的明确转换 |
| 独立`requirements`和`.venv-cognitive` | `pyproject.toml`、`uv.lock`及统一`.venv` | 按新约定统一管理，不恢复第二套依赖源 |
| 原8项`test_model.py` | `project/tests/test_cognitive_model.py` | 原科学合同已迁移，另有配置解析测试 |
| `02-cognitive-modeling-main.ipynb` | `02-inspect-cognitive-model.ipynb` | 保留检查主线；本次补回完整参数表、保存及可选恢复 |
| `execute_notebook.py`／`validate_workspace.py` | 本次新增`project/scripts/verify_workspace.py`及现行pytest | 实际执行副本放outputs，源Notebook保持无输出 |
| `23-cognitive-model-code-guide.zh.md` | `cognitive_model/README.md`及22设计文档 | 旧版被删；已有说明覆盖大部分内容，本次补充数组、状态、保存与恢复。历史原件见下方永久链接 |
| `04/05/07–21` | `project/docs/research-log/` | 17份记录保留；06与22继续作为现行主题文档 |
| `project/results/`的全部旧结果 | 历史Git＋`project/outputs/legacy-artifacts/` | 恢复供追溯，不重新放回提交范围，不伪称为当前代码新结果 |

旧[`store.py`](https://github.com/HanesSue/beyond-the-dyad/blob/21b21e71aa5d8dfff3e9565d7c85710c29d7d4e9/project/experiments/style_observations/store.py)与[`23代码指南`](https://github.com/HanesSue/beyond-the-dyad/blob/21b21e71aa5d8dfff3e9565d7c85710c29d7d4e9/project/docs/23-cognitive-model-code-guide.zh.md)仍可追溯。新核心特征的`evidence`是命中文本，不等同旧SQLite里带坐标的证据格式；若需核查旧片段坐标，应使用已恢复归档中的SQLite压缩包及原发布哈希，而非把两个接口声称为逐字段相同。

## 4. 真实缺口与本次修复

### 4.1 旧向量和结果从当前目录消失

新代码可以重算向量，但没有接续之前已确认的发布版本；本机也没有新格式缓存。直接运行会要求重新下载编码器／重新推断，且缺少与旧观测逐行衔接的记录。

新增`restore_legacy_artifacts.py`：从确定的Git提交恢复`project/data/`和`project/results/`，逐文件验证Git blob和SHA256。当前恢复127个文件、约215.7 MB到：

```text
project/outputs/legacy-artifacts/21b21e71aa5d/
  restoration.json                 原文件、Git blob、字节数与SHA256
  cache-import.json                两套完整向量的导入来源与当前缓存哈希
  config-for-current-layout.json   可供当前CLI读取的旧默认配置
  config-migration.json            转换记录
  project/data/                    旧观测、审阅、协议与发布资产
  project/results/                 旧试测、可靠性、认知结果与验证报告
```

导入前核对每条原文、收发对象、年份季节、消息ID、编码器完整revision及发布向量SHA256；没有用当前文本重新生成旧结果。CISR与StyleDistance各17,289×768，当前导入无截断。大文件按新约定保留在忽略目录，需在其他克隆运行同一恢复命令。

旧JSON中的`verify_data_hashes`不属于当前参数表。转换只移除这一开关，其余设置保留；新缓存的匹配检查强制执行。原JSON也完整保留，不覆盖或悄悄改写历史版本。

### 4.2 截断与缓存对应关系的保护变弱

整理后缓存主要核对文本摘要，认知观测只检查向量是否有限。截断但数值有限的向量可能被当成完整有效消息。**本语料此前无截断，所以默认结果未因此改变；这是后续新输入的实际风险。**

本次在现有`embeddings.py`中增加缓存schema、完整版本、局／序号、维度、token长度和截断核查，`cached_metadata`提供有效标记与来源。`load_observations`继续保留无效消息的事件顺序，但不使用其风格更新／评分。缺少这些信息的旧缓存不静默当成有效，而应显式导入或重新编码。

### 4.3 新结果缺少完整来源链且会覆盖

整理后的保存函数仍保存参数、设计矩阵、状态轨迹和评分，这些重要内容没有被丢弃；缺少的是manifest及独立运行目录。

补回`manifest.json`，记录原始JSONL及缓存哈希、编码器版本、实际配置、训练／留出、代码与uv锁文件哈希、包版本、产物哈希和解释限制。每次运行使用新的UTC时间＋随机短ID；`save_fold`拒绝非空目录。完整12折另存逐折和总体索引。

### 4.4 Notebook仍能拟合，但主实验操作变少

新Notebook保留四模型、参数表、真实目标分解和轨迹。本次增加全部配置展示、显式训练局设置、结果保存及可选恢复，并给证据不足时的示例选择加回退。独立12折入口继续保留在CLI，不在默认Notebook里意外启动重计算。

新增`verify_workspace.py`，用当前uv解释器实际运行两个Notebook，将带输出的副本和执行核查写到outputs；仓库中的源Notebook保持清空。仅在pyproject的dev组新增nbclient、nbformat并同步uv.lock，没有新建独立环境或requirements文件。

## 5. 新旧模型是否仍然是同一个模型

新增`audit_model_migration.py`，从旧提交把原模块加载到隔离的内存命名空间。旧代码不覆盖当前包；两套代码用同一环境和同一真实观测分别运行默认一折。

| 检查 | 结果 |
| --- | --- |
| 17,289条消息ID与原文 | 完全一致 |
| 18维计数／机会，共311,202个单元 | 完全一致 |
| 默认参数 | 除已由强制缓存检查替代的旧哈希开关外一致 |
| 训练侧投影、尺度后的坐标、环境与残差 | 一致 |
| 四模型目标行、X、Y、本人基线 | 一致 |
| 共享／伙伴均值与方差、校准参照、本人历史 | 一致 |
| 各模型所选tau²／输出噪声、系数后验 | 一致 |
| 各模型预测均值、标准差、误差与对数分数 | 一致 |

共60组数组对照，断言容差rtol／atol均1e-9，**本次最大绝对差为0**。训练目标15,334条、留出目标1,125条，仍是1–11局训练、12局留出。

这说明默认条件下的数学更新在整理中得到了保留；不证明所有未来参数组合都已验证，也不是新的人类模仿证据。本折伙伴独立仍略高于共享／层级，不能以本次目录修复为理由改变该结果。

## 6. 实际运行的检查

本次在统一uv环境同步核心和开发依赖，没有安装embed或ConvoKit、没有下载编码器、没有重新编码消息，也没有把文本发送给外部服务。

| 检查 | 实际结果 |
| --- | --- |
| `uv run pytest` | 44 passed，2 skipped；跳过的是需要加载编码器的两项测试 |
| 原有认知合同＋配置解析 | 9项通过 |
| 新缓存保护 | 9项通过，含无需编码器复用、身份／版本／形状／截断不匹配拒绝、状态保存 |
| 新结果／状态交付测试 | 2项通过，含不覆盖、篡改检测与有效性向观测层传递 |
| 全语料特征与历史哈希 | 通过；没有改特征规则或哈希基准 |
| 新旧默认折比较 | 60组数组对照通过 |
| 两个Notebook实际执行 | 风格5个代码单元、认知7个代码单元通过；源文件保持无输出 |
| 独立恢复CLI | 重现phi约0.304285、kappa约0.144590、rho约0.261284；本次已知真值均在条件区间内 |
| 人工材料 | 16／36组文本相同；60条抽样相同；10条判断与原文对应 |
| 文档本地链接 | 核查通过 |

参数恢复的后续风格是合成的；其顺序与早期校准锚点来自语料。一次恢复成功不代表一般可识别性。跳过的编码器前向测试也不能被称为通过；本次验证的是已发布完整向量的身份与哈希，以及它们在新管道中的等价使用。

运行记录按用途保存在以下忽略目录，各自带核查JSON或manifest：

```text
project/outputs/reorganization-audit/        新旧模型数值与Git文件清单
project/outputs/materials-migration-audit/   材料一致性
project/outputs/model_comparison/            当前代码的人类单折预测
project/outputs/model_recovery/              当前代码的合成恢复
project/outputs/workspace-verification/     已执行Notebook副本与核查记录
```

## 7. 从这里继续用什么

```sh
uv sync --locked
uv run python project/scripts/restore_legacy_artifacts.py
uv run python project/scripts/audit_model_migration.py
uv run pytest
uv run python project/scripts/verify_workspace.py --notebooks
uv run python project/experiments/model_comparison.py
uv run python project/experiments/model_recovery.py
```

检查单折与调参仍用[02 Notebook](../../notebooks/02-inspect-cognitive-model.ipynb)；代码、状态、参数和重跑依赖见[现行认知说明](../../experiments/cognitive_model/README.md)，模型公式见[22](../22-cognitive-model-experiment-design.zh.md)。

没有恢复为活跃入口的内容：旧独立环境、旧requirements、重复的特征／历史实现、旧Notebook生成器和旧ConvoKit工作流。它们的来源仍保留在Git或恢复归档中。完整12折、来源／内容安慰剂、记忆成本机制此前就没有完成，不能把这些研究待办称为本次整理误删。
