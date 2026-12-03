# 认知模型

在同一套控制下比较四种机制的顺序回放、参数拟合和留出预测：无长期输入适应的基线、伙伴独立、完全汇聚、层级（部分汇聚）。模型的定义、方程和限制见 [docs/22](../../docs/22-cognitive-model-experiment-design.zh.md)。这里说明怎么运行、文件怎么分工、要改什么该看哪里。

## 运行

在仓库根目录：

```sh
uv sync --extra embed
uv run python project/experiments/model_comparison.py                  # 第 1–11 局拟合，第 12 局留出
uv run python project/experiments/model_comparison.py --test-games 3
uv run python project/experiments/model_comparison.py --config settings.json
uv run python project/experiments/model_comparison.py --all-folds      # 12 局轮流留出
uv run python project/experiments/model_recovery.py                    # 已知机制生成数据，检查能否找回
uv run pytest project/tests/test_cognitive_model.py
```

若有前序版本的Git历史，可先恢复已核查的向量，避免重新编码或下载模型：

```sh
uv sync
uv run python project/scripts/restore_legacy_artifacts.py
```

恢复会核对原文、身份、编码器版本、发布哈希及截断状态，导入`.cache/embeddings/`。匹配缓存存在时，认知模型不需要embed依赖。只有没有历史资产、或要编码新文本时，才需`uv sync --extra embed`。`--config` 的 JSON 只写要改的设置，例如：

```json
{"representation": "styledistance", "tau2_grid": [0, 0.1, 1, 10, 100]}
```

检查一折的结果、拆开一条真实预测，用 [02 notebook](../../notebooks/02-inspect-cognitive-model.ipynb)。

## 数据流

```text
data.load_observations   消息表（Processor）和 768 维风格向量（embeddings.encode_messages）
data.prepare_fold        训练局拟合 PCA、坐标尺度和公共阶段映射；残差 = 投影后的风格 − 环境分量
replay.replay            按局内顺序回放：先用发言前的历史建立预测输入，再揭晓目标、更新历史
regression               phi、kappa、rho 的解析高斯后验、训练边际似然和后验预测
fitting.fit_model        在 tau² × 输出噪声的网格上按训练边际似然选参数
fitting.compare          留出目标的对数分数、RMSE 和相对基线的分差，先逐局汇总再等权平均
```

每人最早 `calibration_messages` 条有效发言只用来估计个人基线 b，不评分，所以评分目标少于消息数。P 收不到的私信不进入 P 的状态。

## 文件

| 文件 | 内容 | 要改这些时看这里 |
| --- | --- | --- |
| `config.py` | `ExperimentConfig`：全部设置和合法性检查 | 默认值、新设置 |
| `data.py` | `load_observations`、`public_context`、`prepare_fold` | 数据接入、公共阶段变量、训练局变换 |
| `beliefs.py` | `moments`、`readout`：共享层与伙伴层的后验、产出时读哪一层 | 学习结构、读取规则 |
| `replay.py` | `Person`、`Trials`、`replay` | 收信累计、本人历史、校准、即时回应、事件顺序 |
| `regression.py` | `fit_coefficients`、`predict` | 系数先验、产出似然、后验预测 |
| `fitting.py` | `fit_model`、`compare`、`run_fold` | 网格选择、模型比较 |
| `recovery.py` | `recovery_check` | 合成数据的生成与再拟合 |
| `diagnostics.py` | 参数表、单条预测的逐项分解、比较图、轨迹图 | 检查和画图 |

入口脚本 `model_comparison.py`、`model_recovery.py` 在上一级目录，只管命令行参数和写结果。

## 不改代码就能调的设置

| 想做的事 | 设置 | 说明 |
| --- | --- | --- |
| 换风格表示 | `representation` | `cisr` 或 `styledistance`。不同表示、不同维数之间不比原始对数密度，只比各自相对基线的改善 |
| 改投影维数 | `n_components` | 同上 |
| 改个人基线的条数 | `calibration_messages` | b、校准时的信念快照和评分目标都会变 |
| 改本人近期窗口 | `self_history_window` | 只影响 h，收信历史仍然累计 |
| 去掉 phi、kappa 或环境项 | `include_self_history`、`include_echo`、`include_environment` | 四个模型一起去掉，用作消融 |
| 改公共阶段变量 | `environment_features` | 从 year、year_squared、fall、winter 里选；新变量要改 `public_context` |
| 改环境映射的收缩 | `environment_prior_sd`、`environment_noise_sd` | 标准差 |
| 改信念的先验和输入噪声 | `shared_prior_variance`、`input_noise_variance` | 方差；一次只改一项 |
| 改伙伴差异的候选 | `tau2_grid` | 方差。选中网格边界时，扩大网格再看 |
| 改输出噪声的候选 | `output_noise_sd_grid` | 标准差 |
| 改系数先验 | `phi_prior_mean`、`phi_prior_sd`，kappa、rho 同理 | 默认零中心、标准差 0.5，允许负值 |
| 改 rho 的参照 | `adaptation_reference` | `calibration_posterior`：校准之后信念的变化；`personal_baseline`：相对 b 的偏移 |
| 层级模型读哪一层 | `readout_partner_weight` | 1 只读伙伴层，0 只读共享层，固定不拟合 |
| 只比部分模型 | `models` | 正式比较保留四个 |
| 换留出局 | `--test-games` | 每折重新拟合投影、环境映射和参数 |

## 需要改代码的变化

| 变化 | 改哪里 | 还要检查 |
| --- | --- | --- |
| 收信也有遗忘或窗口 | `replay.py` 的 W、S 更新，必要时 `beliefs.py` | 校准快照、手算例子、恢复；局内序号不是真实时间 |
| 更准确的回应定义 | `replay.py` 里的 `last_incoming` 和 `active` | 只能用发言前可见的信息；没有真实的 reply-to 时仍是代理 |
| 新的公共变量 | `data.public_context`、`config.CONTEXT_FEATURES` | 变量在发言前已知，只用训练局拟合 |
| 每人或每维一个 rho | `replay.py` 的设计矩阵、`regression.py` 的先验和拟合 | 参数数目、部分汇聚、恢复 |
| 18 项特征作为预测目标 | 数据接入、`replay.py`、新的计数似然和拟合 | 保留计数、机会和缺失，不填零后当高斯 |
| 联合的全贝叶斯推断 | 新的推断模块，替换网格加解析回归 | 先写清联合生成模型 |

新增机制前，先写清它在什么条件下给出不同的预测；改完补测试，再跑 `model_recovery.py`。

## 改了以后重跑什么

| 改动 | 从哪一步重跑 |
| --- | --- |
| 图 | 只重画 |
| 系数先验、tau² 或噪声网格 | `fit_model`；同一折的 `prepare_fold` 结果可以复用 |
| 校准、窗口、回应、读取、rho 的参照 | `replay` 起 |
| 表示、维数、训练局或留出局、环境变量 | `prepare_fold` 起 |
| 学习规则或产出似然 | 另加测试和 `model_recovery.py` |

## 输出

`model_comparison.py` 每次新建运行目录，每折写到 `project/outputs/model_comparison/<运行ID>/heldout-<局>/`。`save_fold`拒绝覆盖非空目录：

| 文件 | 内容 |
| --- | --- |
| `config.json` | 本次的全部设置 |
| `comparison.csv` | 各模型在训练局、留出局上的逐局平均：对数分数、每坐标对数分数、RMSE、相对基线的分差 |
| `per_game.csv` | 逐局结果；`delta_with_other_partner_history` 只看发言前收到过其他来源消息的目标 |
| `parameters.json` | 各模型选中的 tau² 与输出噪声、系数后验（均值、标准差、95% 区间、为正的概率）和协方差、网格上的全部候选 |
| `targets.csv` | 每个评分目标：消息 ID、收发双方、发言前的收信数与发信数、其中来自当前对象和其他来源的收信数、即时回应标记、属于训练局还是留出局、各模型的对数分数 |
| `predictions-<模型>.npz` | `rows`（消息表行号）、预测与实际坐标、预测标准差、设计矩阵、个人基线、内部状态（共享层均值、伙伴均值与方差、校准参照、本人近期均值） |
| `transforms.npz` | PCA、坐标尺度、环境映射 |
| `comparison.png`、`trajectory.png` | 留出局上相对基线的增益；留出目标最多的那个人在 PC1 上的轨迹 |
| `manifest.json` | 实际配置、训练／留出局、原始JSONL及向量缓存哈希、编码器版本、代码／uv锁文件哈希、运行环境与所有产物哈希 |

`--all-folds` 在本轮运行目录另写`leave_one_game_out.csv`和`summary.json`，每折仍单独保存；`model_recovery.py`写到`project/outputs/model_recovery/<运行ID>/`并记录真值和来源。

对数分数越高越好。相对基线的分差为正，说明比基线预测得好；它不是模仿的概率，也不是因果效应。系数区间以选中的 tau² 和噪声为条件，残差按独立处理，可能偏窄。PC1 等坐标是投影方向，不对应某种命名的风格。

## Notebook与关键数组

[02 Notebook](../../notebooks/02-inspect-cognitive-model.ipynb)列出全部`PARAMETERS`，支持个人校准／本人窗口／读取规则／环境／先验等调整，并能独立指定训练局。`Trials.X`是`目标数×K×系数数`，列名见`Trials.names`；`Y`是`目标数×K`的实际残差减个人基线，`rows`才是消息表的原始行号，不能把目标序号当作amindex。

`Person.W/S`按输入来源累计证据；`reference_W/S`保留个人校准结束时的输入快照；`own`仅保存本人近期产出。当前发言先被预测，之后才更新发言者的本人历史和接收者的输入历史。`traces`保存共享／伙伴后验及其参照，可回查每条预测。

`target_accounting(result, 'hierarchical', trial=...)`将一个目标拆成b、环境、phi、kappa、rho贡献，并断言各项加总等于预测。默认留出示例是`g12-m36`（Turkey→Russia），发言前已收21条：Russia20条、其他来源1条；这是按历史支持量选取，不按风格效果挑选。

Notebook含保存单元和可选闭环恢复。按照项目约定，源Notebook保持无输出；实际执行副本写到忽略的outputs目录：

```sh
uv run python project/scripts/verify_workspace.py --notebooks
```

该命令不会下载模型，执行前要求两套完整缓存存在。默认同时核对已有模型结果的输出哈希。附加`--check-current-code`会检查所有历史运行的代码哈希是否仍与当前工作树相同；旧代码产生的历史运行在此严格检查下会报版本变化，并不意味着其原始输出损坏。

## 迁移核查与旧产物

整理前的独立环境、`requirements`、`runner.py`和旧Notebook不再作为现行入口；依赖在`pyproject.toml/uv.lock`，拟合在`fitting.py`，入口在上级两个脚本。旧23代码指南的使用内容合并到本说明，历史原件仍可在[21b21e7的23指南](https://github.com/HanesSue/beyond-the-dyad/blob/21b21e71aa5d8dfff3e9565d7c85710c29d7d4e9/project/docs/23-cognitive-model-code-guide.zh.md)查看。

`restore_legacy_artifacts.py`将旧观测、人工审阅记录、协议及结果保存在`project/outputs/legacy-artifacts/21b21e71aa5d/`，原样保留并记录Git blob与SHA256，不放回活跃代码。另导出可由当前CLI读取的`config-for-current-layout.json`，只移除已由强制缓存核查替代的旧`verify_data_hashes`开关。

```sh
uv run python project/scripts/audit_model_migration.py
uv run pytest
```

新旧代码在同一向量、同一环境上的默认一折已通过60组数值对照。核查范围、文件映射和限制见[整理核查报告](../../docs/research-log/2026-12-02-reorganization-audit.zh.md)。
