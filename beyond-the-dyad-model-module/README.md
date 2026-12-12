# Beyond the Dyad | 认知模型与主要来源消融

**接手顺序**　先读 [研究问题与现状](MODEL_GUIDE.zh.md#research)，再看同一份来信如何改变不同模型给 B 的预测，最后读 [正式消融与验收](MODEL_GUIDE.zh.md#ablation)。原始 13 个模型均在 `model.ALL_MODELS` 中。对照同一玩家的两种输入历史，检验 A 的真实风格能否帮助模型预测 P 对其他人的表达。

## 只有这个 ZIP

解压后在包目录运行。使用 Python 3.12 和 pyproject.toml 所列 NumPy。消融脚本使用 Unix 文件锁，需 macOS、Linux 或 WSL。已有环境可直接执行以下命令，使用 uv 时可将 `python` 换成 `uv run python`。

```bash
python examples.py
python smoke_test.py
python ablation_demo.py
```

最后一条会用同一段合成历史检查六个模型。预期 M11 给 B 的笑声概率从 24% 变为 5%，M13 从 14.5% 变为 5%，M12 保持 5%。这些是程序验收值。可选单测需要额外的 pytest，可运行 `python -m pytest -q test_source_ablation.py`。

## 同时有完整研究仓库

`source_ablation.py` 是原仓库严格入口的原样副本，供审阅、版本核对及复用。**不要在本 ZIP 根目录执行 prepare 或 run**。若已有冻结输入，可在此目录运行 `python ablation_demo.py --check-repo /path/to/Beyond-the-Dyad`，只读核对文件。正式运行须切换到完整仓库根目录，先读指南第 9 节，确认授权、依赖和运行状态。

## 文件与边界

- `model.py` 是原始模型。参数范围见 `parameter_specs.json`，实际轴序和类型见 `forms20-schema.json`。
- `examples.py`、`smoke_test.py` 用于学习和检查输入输出。`ablation_demo.py` 直接使用正式脚本的 Pair 和机制检查，另提供逐事件 paired_stream 接口。
- `MANIFEST.json` 列出版本与 SHA256。源码包不提供语料、风格向量、拟合器、通用评价器、逐折拟合文件或预测归档。仅凭本包可以验证计算逻辑，不能报告新的真人消融结果。
