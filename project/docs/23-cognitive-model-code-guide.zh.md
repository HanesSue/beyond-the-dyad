# 新增代码说明：架构、完整pipeline与自行修改指南

**版本：2026-12-02。** 本文面向需要实际使用、检查或修改实验的组员。理论与方程见[22 模型设计](22-cognitive-model-experiment-design.zh.md)；这里逐项解释新增代码做了什么、数据怎样流动、应该从哪里改。

## 1. 先打开什么

主操作文件：[02-cognitive-modeling-main.ipynb](../notebooks/02-cognitive-modeling-main.ipynb)。

当前本机已经建立独立环境`.venv-cognitive`，Python 3.12.16。VS Code中选择本仓库的`.venv-cognitive/bin/python`作为Notebook解释器即可。也可以从仓库根目录启动：

```bash
cd /Users/luiszhang/Documents/ChatGPT/CCM/Beyond-the-Dyad
.venv-cognitive/bin/jupyter lab project/notebooks/02-cognitive-modeling-main.ipynb
```

使用显示名为`Beyond the Dyad - Cognitive (Python 3.12)`的内核，从上到下运行。运行时会显示Python实际路径；应指向`.venv-cognitive`，而不是ConvoKit或风格编码器的环境。

**先只改Notebook的“参数总开关”单元格。** 不必先读完全部Python文件。默认执行单折、四模型、真实原文核查、参数表、预测分解、轨迹图及结果保存。完整12折和闭环恢复各有独立开关。

## 2. 架构的四个部分

| 部分 | 当前职责 | 主要文件 |
| --- | --- | --- |
| 冻结的风格观测层 | 提供真实原文、有效性、CISR／StyleDistance、18维证据 | 原`style-observations/v1`，本轮不重写 |
| 数据与顺序状态层 | 训练侧变换；按每人可见历史维护输入、本人输出和校准 | `data.py`、`replay.py` |
| 认知推断与参数估计层 | 两层信念、竞争模型、系数后验、训练网格选择 | `beliefs.py`、`regression.py`、`runner.py` |
| 操作与检查层 | 调参、真实预测分解、画图、保存、恢复与验证 | 主Notebook、`diagnostics.py`、`recovery.py`、`validate_workspace.py` |

直观理解：**编码器负责把话变成可比较的观测；认知模型负责解释过去的观测如何改变下一次表达的预测。** 本轮不训练语言编码器，也没有把一个LLM的生成结果当成人类数据。

## 3. 完整pipeline

```mermaid
flowchart TD
    A[Notebook PARAMETERS或CLI配置] --> B[ExperimentConfig：检查设置]
    B --> C[ObservationDataset.load：读取冻结观测与哈希]
    C --> D[prepare_fold：训练局拟合PCA、尺度、环境映射]
    D --> E[replay：沿消息顺序建立历史与预测输入]
    E --> F[fit_coefficients：解析计算phi、kappa、rho后验]
    F --> G[fit_model：训练边际似然选择tau与输出噪声]
    G --> H[predict和compare：留出预测与逐局评分]
    H --> I[diagnostics：参数表、逐项贡献、轨迹]
    H --> J[save_fold：新目录保存结果与来源]
    D --> K[可选recovery_check：生成后再拟合]
    C --> L[可选run_leave_one_game_out：每局重做一折]
    J --> M[验证Notebook执行、合同测试及输出哈希]
```

### 3.1 第一步：读什么

`ObservationDataset.load(CONFIG)`读取原文元数据、所选编码器的向量、有效／截断标记，并核对版本哈希和消息ID对应。优先读取本地缓存，找不到时读取仓库中已发布的NPZ；无需下载原语言模型重新编码。

对象中最重要的字段：

| 字段 | 形状／内容 | 用途 |
| --- | --- | --- |
| `records` | 17,289个字典 | 身份、先后、对象、年份季节；原文供事后核查 |
| `vectors` | N×768 | 已测得的连续文本观测 |
| `valid` | N个布尔值 | 哪些观测可更新和评分 |
| `provenance` | 版本与哈希 | 记录本次实际使用的数据 |

真假标签与整局复制审计信息没有作为默认认知输入。当前目标原文也不参与其自身预测特征。

### 3.2 第二步：准备一折

`prepare_fold(DATASET, train_games, test_games, CONFIG)`返回`PreparedFold`：

| 字段 | 作用 |
| --- | --- |
| `projection`、`projection_scale` | 仅训练侧拟合的PCA和坐标尺度 |
| `transformed` | 所有可用消息转换后的N×K风格观测 |
| `context_coefficients` | 公共年份／季节映射C的估计 |
| `environment` | 每条消息的公共阶段分量 |
| `residuals` | 转换后的风格减去环境分量；输入与输出使用同一口径 |
| `train_games`、`test_games` | 明确的参数训练与预测评价边界 |

可将投影想象为在训练局里先确定一套尺子，再用同一套尺子量留出局。不能让留出局的文本决定尺子的方向。

### 3.3 第三步：逐条回放，不偷看当前表达

`replay()`对每个`(game_id, person)`创建一个`Person`。其中保存：

| 内部字段 | 实际含义 |
| --- | --- |
| `W`、`S` | 来自每位伙伴的累计证据量和加权风格和 |
| `calibration`、`b` | 最早若干条本人有效发言及均值 |
| `reference_W/S` | 完成校准时的输入快照，用来计算之后的信念变化 |
| `own` | 本人最近若干条发言，供h使用 |
| `last_incoming`、`last_outgoing` | 决定即时回应代理是否激活 |
| `n_in/out`、`in_by_source` | 每个目标发言前的可见证据计数 |

每到一条P→B消息，严格按以下顺序：

1. 从P此前的收信、自身发言和当前对象构造h、e与信念变化d。
2. 如果P已完成校准，建立本次预测／评分行。
3. 这时才揭示该消息的真实风格。
4. 把它加入P的自身产出历史。
5. 把它作为B新收到的一条经历，更新B的输入统计。

例如A→P刚发生后，P的输入会更新，A的自身输出历史也会更新；P没有收到的A→B私信不会直接改变P。P第11条有效发言开始成为评分目标，前10条仅作个人校准。

`replay()`返回`Trials`：

| 字段 | 默认形状 | 解释 |
| --- | --- | --- |
| `row_indices` | n | 对应冻结消息表中的哪一行 |
| `X` | n×K×3 | phi、kappa、rho的预测信号；基线没有rho列 |
| `Y` | n×K | 实际残差风格减去本人基线b |
| `baselines` | n×K | 每个目标对应的b |
| `names` | 2或3个名字 | 最后一维各列的含义 |
| `metadata` | n个字典 | 发言前输入／输出数、当前伙伴数、其他来源数、回应标记 |
| `traces` | 多个n×K数组 | 共享／伙伴均值、方差、校准参照、本人近期均值 |

这里n小于N，因为早期校准发言不评分。被校准排除不意味着该消息没有被真实接收者看到。

### 3.4 第四步：信念如何算，参数如何拟合

`beliefs.moments()`根据W、S和固定超参数计算解析后验。`readout()`决定产出读取共享均值、伙伴均值还是固定比例组合。它们不直接读取当前真实输出，也没有神经网络训练。

`regression.fit_coefficients()`把每个坐标上的预测写成：

```text
实际表达 − 环境项 − 个人基线
    = phi × 本人近期变化
    + kappa × 即时回应代理
    + rho × 累计输入信念的变化
    + 高斯误差
```

给phi／kappa／rho正态先验后，可以直接计算后验均值、协方差和训练边际似然。`fit_model()`遍历声明的tau²与输出噪声网格，用训练边际似然选一组；没有使用留出结果选参数。

默认这些系数跨玩家和坐标共享。若想每人一个rho，不能只在配置里加一个列表：需要改设计矩阵、先验和估计方法，必要时换分层推断器。

### 3.5 第五步：如何评价

`predict()`给出每个目标的均值、条件预测标准差、对数预测密度与均方误差。`compare()`确保各模型目标行相同，先按游戏汇总，再对游戏等权。

对数分数更高表示模型给真实观测更高的预测密度。`delta_log_score_vs_baseline`为正表示优于所声明的共同基线；不是模仿概率，也不是因果效应大小。RMSE越低越好，但不能单独反映预测不确定性。

比较CISR与StyleDistance时，分别检查“相对该空间基线的改善／模型排序是否稳健”，不直接拿两个空间的原始密度排名。

## 4. 每个新增文件的职责

目录：`project/experiments/cognitive_model/`。

| 文件 | 主要接口 | 想做什么时查看 |
| --- | --- | --- |
| `config.py` | `ExperimentConfig.validate/to_dict` | 看默认参数、检查合法值、统一保存配置 |
| `default_config.json` | 默认配置快照 | CLI调用或复制成新配置；不是Notebook的自动覆盖文件 |
| `data.py` | `ObservationDataset.load`、`public_context`、`prepare_fold` | 更换数据接入、公共语境和训练侧变换 |
| `beliefs.py` | `moments`、`readout` | 修改共享／伙伴推断与读取规则 |
| `replay.py` | `Person`、`Trials`、`replay` | 修改输入累计、自身历史、校准、即时回应、事件更新顺序 |
| `regression.py` | `fit_coefficients`、`predict` | 修改系数先验、产出似然和后验预测 |
| `runner.py` | `fit_model`、`compare`、`run_fold`、`save_fold`、`run_leave_one_game_out` | 修改搜索、模型比较、保存和整局留出 |
| `diagnostics.py` | `parameter_table`、`target_accounting`、两个绘图函数 | 参数表、单条预测分解、轨迹和图形 |
| `recovery.py` | `recovery_check` | 已知机制生成后再拟合，检验是否能找回 |
| `run.py` | CLI入口 | 不打开Notebook批量执行 |
| `build_notebook.py` | 生成Notebook模板 | 修改模板；会覆盖现有Notebook内容和输出，应先另存自己的实验版本 |
| `execute_notebook.py` | 真实Jupyter内核执行 | 自动从头运行、保存输出和执行证明 |
| `test_model.py` | 8项科学合同测试 | 检查时序、可见性、解析推断及模拟一致性 |
| `validate_workspace.py` | 合同＋Notebook＋哈希＋可选恢复 | 验证某次保存结果确实对应当前代码 |
| `requirements.in/lock.txt` | 直接依赖／本次实际版本 | 创建独立环境或复现依赖 |

模块间传递普通数组和dataclass，不依赖额外语言模型服务。Notebook负责展示和组织，核心逻辑放在Python文件中，避免各实验复制出不同的更新规则。

## 5. 不改Python代码也能调整的部分

在Notebook“参数总开关”的`PARAMETERS`字典修改，然后重新创建CONFIG、从头运行下游单元格。已创建的CONFIG是冻结对象，改字典并不会自动改变旧对象。

| 想做的调整 | 设置 | 后果／解释 |
| --- | --- | --- |
| 换风格表示 | `representation='styledistance'` | 使用另一套冻结观测，重新拟合该折变换和全部模型 |
| 调连续维数 | `n_components=4/8/16` | 改PCA空间；不能与旧K的原始密度直接比较 |
| 早期个体参照 | `calibration_messages` | 改b及信念快照，评分目标也会变化 |
| 本人近期窗口 | `self_history_window` | 只改h窗口，不会把长期收信历史缩短 |
| 去掉本人惯性 | `include_self_history=False` | 所有模型一起去掉phi，作为消融条件 |
| 去掉即时回应项 | `include_echo=False` | 所有模型一起去掉kappa；不等于已证明不存在回应 |
| 关闭阶段校正 | `include_environment=False` | 输入与输出都不扣环境项，需要重跑全部下游 |
| 简化公共阶段形式 | `environment_features=('year','fall','winter')` | 去掉年份平方；新类型特征需修改`public_context`和校验 |
| 改阶段映射收缩 | `environment_prior_sd`、`environment_noise_sd` | 改C的正则和噪声假设，非输入r |
| 改输入／共享尺度 | `input_noise_variance`、`shared_prior_variance` | 改信念更新速度与先验强度；建议每次只改一项做敏感性 |
| 扩伙伴差异候选 | `tau2_grid` | 例如加入100，检查原10是否只是网格边界；不能只凭边界解作结论 |
| 输出噪声候选 | `output_noise_sd_grid` | 填标准差，非方差 |
| 改三个系数先验 | `phi/kappa/rho_prior_mean/sd` | 调整系数收缩；保留负值可能性 |
| 改适应参照 | `adaptation_reference` | `calibration_posterior`测校准后信念变化；`personal_baseline`测试早期草案 |
| 共享／伙伴读取对照 | `readout_partner_weight` | 固定0只读共享，1只读伙伴；中间值混合；首版不自由估计 |
| 更换留出局 | `TEST_GAMES` | 默认(12,)；必须重做训练侧变换和拟合 |
| 减小开发训练集 | `TRAIN_GAMES=(1,2)`等 | 仅指定训练局参与拟合；其余未指定局不用于评分汇总 |
| 全12折 | `RUN_ALL_FOLDS=True` | 每局独立重做投影、环境和参数拟合；不是复用同一全语料PCA |
| 恢复检验 | `RUN_RECOVERY=True` | 生成合成后续表达并拟合；不会将原观测覆盖 |
| 复现随机设置 | `random_seed` | 控制随机PCA；恢复函数另有`seed`控制模拟 |

`calendar_origin_year=1901`只是年份编码原点。`verify_data_hashes=True`用于保证输入版本一致，通常应保持开启。`models`可选子集，但正式比较建议四项和baseline同时保留。

**配置来源有三个，不能混用：** `config.py`定义Python默认值；Notebook中的字典是本次显式设置；CLI的JSON是另一次显式设置。改默认JSON不会自动改变已写在Notebook里的参数字典。

## 6. 需要修改代码的部分

| 研究变化 | 主要修改位置 | 还必须检查什么 |
| --- | --- | --- |
| 长期输入也加入遗忘／窗口 | `replay.py`的W、S更新；必要时`beliefs.py` | 有效精度、校准快照、过期输入的移除、手算与恢复；不把事件数当真实时间 |
| 更精确的回应定义 | `replay.py`中`last_incoming`与`active`规则 | 仍只能用发言前可见证据；没有真实reply-to时应继续称代理 |
| 新的可用环境变量 | `data.py:public_context`、`config.py` | 确认变量当时已知、训练侧拟合；目标文本推断标签不能冒充发送前信息 |
| 全部伙伴的先验改为训练总体 | `replay.py`初始化与`beliefs.py` | 与本人b分开、只由训练局估计、更新公式／模拟一致 |
| 每人／每维不同rho | `replay.py`设计矩阵、`regression.py`先验与拟合 | 部分汇聚、参数数目、恢复、跨人泛化；不是单一超参数变更 |
| 18维计数作为主目标 | 数据接口、`replay.py`、新似然与拟合器 | 保留计数／机会／缺失；逐维论证二项或其他似然，不直接填零高斯化 |
| 非线性环境或产出模型 | `data.py`／`regression.py` | 公平对照、训练隔离、可解释性及原解析推断是否仍成立 |
| 联合全贝叶斯推断 | 新增推断模块，替换训练网格＋解析回归 | 先明确定义联合生成模型；不能把当前网格结果称为MCMC样本 |
| 文本生成 | 额外条件生成层 | 风格观测预测仍是主要人类比较目标；生成示例不当作新增行为证据 |

增加新机制时，先写它会让哪个条件产生不同预测，再改代码并做恢复。特别是记忆检索成本，不是把一个衰减系数命名为“成本”就已获得机制解释。

## 7. 改了之后，究竟重跑哪里

| 修改 | 最少重跑 | 是否需要重新运行冻结编码器 |
| --- | --- | --- |
| 只改图形配色、标题 | 绘图与新的结果保存 | 否 |
| 改先验、tau／噪声网格 | 模型拟合、评分、诊断、保存 | 否；可复用同一折PREPARED |
| 改校准／窗口／回应／读取／适应参照 | 重建回放、拟合、评分、保存 | 否 |
| 换编码器、K、训练／留出局、环境形式 | 从数据／折准备开始重跑 | 不需要重新编码，读取对应已冻结向量即可 |
| 改原文或编码器版本 | 新观测版本及其测量检查，再做认知拟合 | 是；不得偷偷覆盖v1冻结文件 |
| 改内部学习或输出似然 | 科学合同、闭环恢复、拟合与评价 | 通常否，除非同时改测量 |

为减少旧变量残留，常规调参建议重启内核后Run All。Notebook含autoreload，但旧配置、旧状态和已拟合对象不会因此自动重新计算。

## 8. 一个真实预测怎样拆开看

2026-12-02保存的一次默认单折运行，按历史支持量选到`g12-m36`：**Turkey→Russia，1901 Spring**。发言前Turkey已收21条，其中Russia20条、其他来源1条；已发14条，因此不在前10条校准期。即时回应代理在该目标激活。

真实原文开头是：

> sounds good. And if Austria is wary, and wants a bounce in Gal, that's ok too…

该句只在预测之后显示供检查。此轮层级模型的PC1分解为：

| 贡献 | 数值（约） |
| --- | ---: |
| 本人基线b | 0.474929 |
| 公共环境项 | 0.057126 |
| phi × 本人近期变化 | 0.301390 |
| kappa × 即时回应信号 | −0.088132 |
| rho × 校准后信念变化 | −0.000579 |
| **合计预测** | **0.744734** |
| 实际观测 | 0.884123 |

这些是**一次真实数据条件预测的工程检查值**，不是风格类别或最终研究结论。负的某项贡献也不表示对应系数为负，因为“系数×当前信号”可能是负数。PC1不能据此命名为礼貌、合作或立场。

在Notebook“拆开一条真实预测”中，可以修改选择规则或调用：

```python
ACCOUNT = target_accounting(RESULT, model_name='hierarchical', trial_index=example_index)
display(ACCOUNT['table'])
```

`trial_index`是该模型有效评分行的序号，不是原始amindex。返回的metadata包含原始record_id。函数会自动核对各项贡献之和等于总预测。

## 9. 结果保存在哪里、怎样读

每次调用`save_fold`会新建`project/results/cognitive_model/<UTC时间>-<表示>-<短ID>/`。时间用UTC标记是为了避免跨机器时区混乱。

| 文件 | 内容与用途 |
| --- | --- |
| `config.json` | 本轮实际全部设置，回答“到底跑了什么” |
| `manifest.json` | 训练／留出ID、数据与代码哈希、版本、输出哈希、假设和限制 |
| `transforms.npz` | PCA、尺度、环境映射，供重现同一空间 |
| `parameters.json` | 各模型选择的tau²／sigma和系数后验表 |
| `<模型>-search.json` | 所有训练网格候选及训练边际似然，不只保存赢家 |
| `<模型>-predictions.npz` | 对应行、预测／实际坐标、评分、不确定性、设计矩阵及内部状态轨迹 |
| `<模型>-targets.jsonl` | 逐目标身份、顺序、历史支持量、回应标记、train/test标签 |
| `comparison.json`、`per_game.json` | 模型总体表、逐游戏表 |
| `comparison.png`、`trajectory.png` | Notebook保存的比较图和轨迹图；CLI基础入口不自动画图 |

根目录另有`notebook_execution.json`、`technical_validation.json`、`synthetic-recovery.json`，记录最近的执行／检查。它们是技术报告，不与某一轮人类输出混为一谈。

Notebook可选模块可能在`save_fold`之后写入`synthetic-recovery.json`或`loo-index.json`。它们是追加产物，不在此前保存的manifest输出快照中；正式共享这类扩展实验时应独立归档其配置和来源。

读取示例：

```python
import json
import numpy as np
from pathlib import Path
run = Path(RUN_DIR)
parameters = json.loads((run / 'parameters.json').read_text())
prediction = np.load(run / 'hierarchical-predictions.npz')
print(prediction.files)
print(parameters['hierarchical']['coefficients'])
```

需要按原文回查时，用targets中的record_id连接冻结`messages.jsonl`；不要将预测数组第i行误当原始消息第i行。

## 10. 已经做过哪些实际检查

2026-12-02版本完成：

1. **8项合同测试通过。** 包括精确后验数字、零伙伴差异等价、目标不提前进入输入、隐藏私信隔离、回应代理、训练／留出变换隔离、解析高斯密度和闭环历史一致。
2. **真实Jupyter内核执行13个代码单元格，无错误输出。** 默认CISR、8维、训练1–11局、留出12局；训练目标15,334条，留出目标1,125条。
3. **真实预测分解和两张图检查通过。** 默认结果的状态、逐项贡献和预测能够对上。
4. **一次合成闭环恢复。** 训练游戏1／2、留出3，4维；已知phi=0.30、kappa=0.15、rho=0.25，条件估计约0.3043、0.1446、0.2613，本次真值均在条件95%区间内；本次合成留出排序由生成机制`hierarchical`最高。
5. **保存结果与当前代码／数据哈希核对通过。** 自动报告保留在结果目录。

恢复用的后续发言是模型生成的。一次成功不证明所有真值、来源分布或实际人类数据中都能区分机制。完整12折、人类因果检验和记忆成本解释未因此完成。

重新检查：

```bash
.venv-cognitive/bin/python -m project.experiments.cognitive_model.test_model
.venv-cognitive/bin/python -m project.experiments.cognitive_model.execute_notebook
.venv-cognitive/bin/python -m project.experiments.cognitive_model.validate_workspace
```

最后一个命令含一次恢复；只检查当前已执行Notebook、8项合同及哈希时可加`--skip-recovery`。修改代码或Notebook后若报告哈希不匹配，应重新执行保存，不能将旧输出当作新代码的运行结果。

## 11. 不通过Notebook的入口与环境复现

```bash
# 默认一折，或用自己的JSON配置
.venv-cognitive/bin/python -m project.experiments.cognitive_model.run
.venv-cognitive/bin/python -m project.experiments.cognitive_model.run --config project/experiments/cognitive_model/default_config.json --test-games 12

# 完整12折，时间和输出量高于默认一折
.venv-cognitive/bin/python -m project.experiments.cognitive_model.run --all-folds
```

在另一台机器上，从仓库根目录以可用的Python 3.12创建环境：

```bash
python3.12 -m venv .venv-cognitive
.venv-cognitive/bin/python -m pip install -r project/experiments/cognitive_model/requirements.lock.txt
.venv-cognitive/bin/python -m ipykernel install --prefix .venv-cognitive --name beyond-dyad-cognitive --display-name "Beyond the Dyad - Cognitive (Python 3.12)"
```

lock记录本次实际版本；`requirements.in`只列直接依赖，适合明确决定升级后重新锁定，不应默默替换版本。环境与缓存已加入Git忽略。克隆后向量可直接从已发布NPZ读取；只有需要SQLite逐片段证据库时才需运行原观测的`transfer.py --restore`。

内核安装到当前虚拟环境内，避免修改系统内核；路径来自该机器创建的环境，不需要复制本机绝对Python路径。[IPython官方内核安装说明](https://ipython.readthedocs.io/en/stable/install/kernel_install.html)；[nbclient执行说明](https://nbclient.readthedocs.io/en/latest/client.html)；[PCA实现说明](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)。

## 12. 建议的实际使用顺序

先保留默认值运行一次，并用真实预测分解理解b／环境／phi／kappa／rho。随后每次改变一类假设，另存Notebook或保存配置：例如固定其他条件，仅比较本人窗口5／10／20；再做表示对照或tau网格扩展。完成恢复和合理的敏感性检查后，再进行完整逐局留出。

当前单折只是让整个研究管道具体、可检查。若某个简化对照预测更好，或层级参数位于网格边界，应如实保留并调查，不是继续调整到主假设胜出。这个实验环境的用途正是让这些差异成为可追溯的模型比较。
