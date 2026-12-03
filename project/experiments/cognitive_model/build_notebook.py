"""Build the editable main experiment notebook; execution is a separate command."""

import pprint

import nbformat as nbf

from .config import ExperimentConfig
from .data import ROOT


def main():
    cells=[]
    def md(text): cells.append(nbf.v4.new_markdown_cell(text))
    def code(text): cells.append(nbf.v4.new_code_cell(text))
    md("""# Beyond the Dyad · 主认知建模实验

**版本：2026-12-02。** 这里连接真实人类观测、双层贝叶斯信念、自身表达延续、即时回应和环境项。

默认执行一轮：**11局训练 → 第12局留出预测**，并比较无长期输入适应、伙伴独立、完全共享、双层部分汇聚。
这是可运行的探索环境，不是已确认的心理结论。全部游戏此前已有开发性检查。

先选择`.venv-cognitive/bin/python`，或启动：
```bash
.venv-cognitive/bin/jupyter lab project/notebooks/02-cognitive-modeling-main.ipynb
```
如需读取原文证据库，可先运行`python3 project/experiments/style_observations/transfer.py --restore`。
本实验的向量加载也支持直接读取已发布NPZ，不需要ConvoKit、LLM或重新编码。
""")
    code('''from pathlib import Path
import os, sys, json, platform
candidates = [Path.cwd(), *Path.cwd().parents]
candidates += [p / "Beyond-the-Dyad" for p in list(candidates)]
ROOT = next(p for p in candidates if (p / "project/experiments/cognitive_model/config.py").exists())
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/cognitive/matplotlib"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from project.experiments.cognitive_model.config import ExperimentConfig
from project.experiments.cognitive_model.data import ObservationDataset, prepare_fold, public_context, write_json
from project.experiments.cognitive_model.beliefs import moments
from project.experiments.cognitive_model.runner import fit_model, compare, FoldResult, save_fold, run_leave_one_game_out
from project.experiments.cognitive_model.diagnostics import parameter_table, target_accounting, comparison_plot, trajectory_plot
from project.experiments.cognitive_model.recovery import recovery_check
print("Python:", platform.python_version(), "executable:", sys.executable)
print("Repository:", ROOT)
''')
    code('%load_ext autoreload\n%autoreload 2')
    md("""## 1. 参数总开关

请从这一格调整设置，然后从上到下重跑。默认值是首轮工程设置，不是拟合结果或文献确定的常数。

- `rho`：表达是否追随后验预期变化；有符号的零中心高斯先验，不强制模仿。
- `phi`：此前本人多条表达的延续；`kappa`：即时回应代理的贡献。
- `tau2`：伙伴差异；`input_noise_variance`和`shared_prior_variance`先固定尺度。
- `environment_*`：训练侧估计的年份／季节映射。没有假定我们知道联盟、沟通意图或目标长度。
- `adaptation_reference='calibration_posterior'`：相对本人10条校准结束时的信念变化；可显式改为`'personal_baseline'`复查旧公式。
- `readout_partner_weight=1`固定读取伙伴后验；它仍受共享层影响，不等于无汇聚。
- `output_noise_sd_grid`与`tau2_grid`通过**训练侧边际似然**选择；系数条件后验解析计算，无MCMC。
""")
    settings=pprint.pformat(ExperimentConfig().to_dict(),sort_dicts=False,width=100)
    code('PARAMETERS = '+settings+'''\nCONFIG = ExperimentConfig(**PARAMETERS).validate()
TEST_GAMES = (12,)
TRAIN_GAMES = None  # None = 其余全部游戏；也可显式写(1,2,...)做开发试验
RUN_ALL_FOLDS = False
RUN_RECOVERY = False
display(pd.DataFrame([{"parameter":k,"setting":str(v)} for k,v in CONFIG.to_dict().items()]))
''')
    md("""## 2. 接入真实观测并查看原文

所有消息保留；不可用／截断表示不用于风格更新和评分，消息的可见事件顺序仍保留。
18维规则特征仍可用于解释，但本首版的生成似然针对连续嵌入空间；没有将缺失比例强行填零做PCA。
""")
    code('''DATASET = ObservationDataset.load(CONFIG)
display(pd.DataFrame(DATASET.records).groupby("game_id").agg(messages=("record_id","size")))
print(DATASET.provenance)
raw_example = next(r for r in DATASET.records if r["record_id"]=="g1-m111")
print(raw_example["record_id"], raw_example["sender"], "->", raw_example["recipient"])
print(raw_example["text"])
features = np.load(ROOT / "project/data/style-observations/v1/baseline.npz")
ix = features["ids"].tolist().index("g1-m111")
display(pd.DataFrame({"feature":features["features"],"count":features["counts"][ix],"opportunity":features["opportunities"][ix],"value":features["rates"][ix]}))
''')
    md("""## 3. 训练局内准备空间与环境项

PCA中心、投影、尺度以及环境映射，**只用训练局拟合**。环境映射的后验均值同时用于输入和输出的语境调整，所有机制使用相同映射。
环境校正是首轮的公共阶段近似，不代表已经控制了话题、任务、联盟或全部局势。PC轴也没有自动的心理名称。
""")
    code('''train_games = tuple(g for g in DATASET.games if g not in TEST_GAMES) if TRAIN_GAMES is None else tuple(TRAIN_GAMES)
PREPARED = prepare_fold(DATASET, train_games, TEST_GAMES, CONFIG)
print("Train:", PREPARED.train_games, "Test:", PREPARED.test_games)
print("Retained PCA variance:", PREPARED.projection.explained_variance_ratio_.sum())
display(pd.DataFrame(PREPARED.context_coefficients, index=["intercept", *CONFIG.environment_features], columns=[f"PC{i+1}" for i in range(CONFIG.n_components)]))
''')
    md("""## 4. 两层信念与时间顺序

每个P、每局各有共享预期g和伙伴预期theta。只有收到的消息更新该P的输入统计。
另一条历史是P自己的先前产出，用于h与校准b；它不会被重复当作P收到的消息。

一次事件的顺序是：**读取过去 → 预测当前 → 看到真实表达 → 更新本人历史和接收者经验**。
下面核对可手算的小例子，数值是教学设定，不是人类结果。
""")
    code('''b = np.zeros(1)
for label, W in [("B未提供经历", np.array([1.,0.])), ("B已有4次坐标为0的经历", np.array([1.,4.]))]:
    g, theta_B, variance = moments(W, np.array([[1.],[0.]]), b, 1, "hierarchical", tau2=1., v0=1.)
    print(label, {"shared":float(g[0]),"partner_B":float(theta_B[0]),"P_to_B_with_rho_0.5":float(.5*theta_B[0]),"uncertainty":float(variance[0])})
''')
    md("""## 5. 搭建并拟合竞争模型

四种机制都使用相同环境项、本人历史phi和即时回应kappa。`baseline`是**无长期输入适应基线**，仍允许已确认的即时回应；它不是完全没有任何输入影响。

`partner_only`的候选方差是独立伙伴先验方差，不应将该模型里的tau标签解释成共享程度。

默认用后验**均值读取**影响产出，内部伙伴不确定性会保留供检查，但不自动变成人的随机行为方差。输出预测包含系数后验与高斯产出噪声。区间不包含超参数选择、PCA、环境映射和模型失配的全部不确定性。
""")
    code('''MODEL_RESULTS = {name: fit_model(PREPARED, CONFIG, name) for name in CONFIG.models}
COMPARISON, PER_GAME = compare(MODEL_RESULTS)
RESULT = FoldResult(CONFIG, PREPARED, MODEL_RESULTS, COMPARISON, PER_GAME)
display(COMPARISON)
display(parameter_table(RESULT))
''')
    md("""## 6. 留出评分

在同一表示、维数和同一批目标中比较预测对数分数。正的baseline分差表示相对所声明基线的预测改善，不等于因果模仿。
不同表示／PCA维数的原始密度不可直接当同一标尺比较。正式汇总应对留出游戏等权，不能让活跃两局主导结论。
系数条件区间在简化的独立似然下可能过窄，不作为按12局聚类的显著性检验。
""")
    code('''display(PER_GAME.query("split == 'test'"))
FIG_COMPARISON = comparison_plot(RESULT)
display(FIG_COMPARISON)
plt.close(FIG_COMPARISON)
''')
    md("""## 7. 拆开一条真实预测

按历史支持量选一条留出目标，查看模型在发言前知道什么。下面每列之和与总预测逐项核对；原文只用于事后检查，不进入该目标之前的状态。
""")
    code('''chosen = MODEL_RESULTS["hierarchical"]
candidates = [i for i,m in enumerate(chosen.trials.metadata) if chosen.test_mask[i] and m["n_prior_incoming"]>=20 and m["n_prior_from_others"]>0]
example_index = candidates[0] if candidates else int(np.flatnonzero(chosen.test_mask)[0])
ACCOUNT = target_accounting(RESULT, trial_index=example_index)
print(ACCOUNT["metadata"])
print(ACCOUNT["message"]["text"])
display(ACCOUNT["table"])
display(pd.DataFrame({"shared_mean":ACCOUNT["shared_mean"],"partner_mean":ACCOUNT["partner_mean"],"calibration_reference":ACCOUNT["reference_readout"]}))
''')
    md("""## 8. 轨迹与三个行为贡献

灰点是人类观测，蓝线是预测。下图分别显示phi、kappa、rho在这一坐标的预测贡献；不能把PC1命名为礼貌或不确定性。
""")
    code('''FIG_TRAJECTORY = trajectory_plot(RESULT, coordinate=0)
display(FIG_TRAJECTORY)
plt.close(FIG_TRAJECTORY)
''')
    md("""## 9. 保存本轮配置、后验、预测与来源

每次生成新目录，保留配置、训练／留出游戏、变换矩阵、完整参数搜索、系数条件后验、逐目标预测和代码／数据哈希。
""")
    code('''RUN_DIR = save_fold(RESULT, figures={"comparison":FIG_COMPARISON,"trajectory":FIG_TRAJECTORY})
print("Saved run:", RUN_DIR)
print("This is an exploratory technical run, not a final project finding.")
''')
    md("""## 10. 可选：闭环参数／模型恢复

将RUN_RECOVERY改为True再运行。模拟保留真实的交错事件顺序与早期校准值，之后由模型生成发言；生成的发言会进入后续双方历史，不是用固定人类历史只做一次回归。
这些输出是**模拟检验，不是人类证据**。先检查已知超参数下的系数恢复，再检查机制和tau选择；单次恢复成功不保证所有参数组合都可识别。
""")
    code('''if RUN_RECOVERY:
    RECOVERY = recovery_check(PREPARED, CONFIG, true_tau2=1., true_noise_sd=1., true_coefficients={"phi":.3,"kappa":.15,"rho":.25})
    print(RECOVERY["kind"])
    display(RECOVERY["coefficient_recovery"])
    display(RECOVERY["model_comparison"])
    write_json(RUN_DIR / "synthetic-recovery.json", {"kind":RECOVERY["kind"],"truth":RECOVERY["truth"],"coefficient_recovery":json.loads(RECOVERY["coefficient_recovery"].to_json(orient="records")),"fitted_hyperparameters":RECOVERY["fitted_hyperparameters"]})
else:
    print("Recovery is available but not run in this default notebook execution.")
''')
    md("""## 11. 可选：12折整局留出

将RUN_ALL_FOLDS改为True。每折重做训练侧PCA与环境映射，人口级参数保持不读取留出输出；留出游戏的P只用自己的早期发言作校准，并随后逐条更新可见经历。
运行耗时高于单折；建议先确认默认一折及恢复检查，再进行全部游戏。
""")
    code('''if RUN_ALL_FOLDS:
    LOO = run_leave_one_game_out(DATASET, CONFIG)
    display(LOO["macro"])
    display(LOO["per_game"])
    write_json(RUN_DIR / "loo-index.json", {"run_paths":LOO["run_paths"],"macro":json.loads(LOO["macro"].to_json(orient="records"))})
else:
    print("Default execution ran one held-out-game fold only; 12-fold LOO has not been run here.")
''')
    md("""## 下一步讨论

先检查rho、phi、kappa是否可区分，以及模型对新游戏的预测是否稳定，再决定扩展产出读取权重、近期性或来源差异。
环境项目前只覆盖公开阶段，话题、任务和信息内容仍未完全控制。目标是解释人类行为的模型比较，不能仅凭正rho或某个模型在一折胜出就宣布跨伙伴模仿。

完整设计：`project/docs/22-cognitive-model-experiment-design.zh.md`。
代码、架构、pipeline及修改指南：`project/docs/23-cognitive-model-code-guide.zh.md`。
可编辑核心模块位于`project/experiments/cognitive_model/`，本Notebook是主操作与检查界面。
""")
    notebook=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Beyond the Dyad - Cognitive (Python 3.12)","language":"python","name":"beyond-dyad-cognitive"},"language_info":{"name":"python","version":"3.12"}})
    nbf.validate(notebook)
    path=ROOT/"project/notebooks/02-cognitive-modeling-main.ipynb"
    nbf.write(notebook,path)
    print(path)


if __name__=="__main__": main()
