"""认知模型：四种机制下的顺序回放、参数拟合、留出比较与模型恢复。

- ``config``：``ExperimentConfig``，全部设置和合法性检查。
- ``data``：读取消息和风格向量；每一折只用训练局拟合投影、
  坐标尺度和公共阶段映射。
- ``beliefs``：共享层与伙伴层的高斯后验，以及发言时读哪一层。
- ``replay``：按局内顺序回放，先用发言前的历史建立预测输入，
  再揭晓目标、更新历史。
- ``regression``：phi、kappa、rho 的解析高斯后验、训练边际
  似然和后验预测。
- ``fitting``：在 tau² × 输出噪声网格上按训练边际似然选参数，
  比较留出预测。
- ``recovery``：用已知机制生成数据，再拟合，检查能否找回。
- ``diagnostics``：单条预测的逐项分解、比较图和轨迹图。

入口脚本是 ``scripts/model_comparison.py`` 和
``scripts/model_recovery.py``；模型的定义见
``docs/03-cognitive-model.zh.md``。
"""
