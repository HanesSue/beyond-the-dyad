# 风格向量生成脚本（不含数据或已有向量）

生成我们原有的forms20主向量，以及CISR／StyleDistance两份完整768维嵌入。不包含外部上传zip的15维方案，也不包含任何认知模型／拟合结果。

## 1. 准备

使用Python3.12；包内保留原项目pyproject.toml／uv.lock及最小数据读取模块。已有环境可直接使用NumPy、pandas、SciPy；只生成20维不需要Torch、模型权重或API密钥。创建依赖环境可用：

```bash
uv sync
# 若需要两种嵌入，再启用开源模型依赖：
uv sync --extra embed
```

自行提供Diplomacy原始`train.jsonl`、`validation.jsonl`、`test.jsonl`所在目录。本包不复制这些文件，也不自动下载语料。[原始发布](https://github.com/DenisPeskoff/2020_acl_diplomacy/tree/c28c0870a639f6f388c87d4f8eaf685e64bfb1a6/data)，[数据论文](https://aclanthology.org/2020.acl-main.353/)，语料许可为CC BY 4.0，使用时保留原作者归属。

## 2. 命令

在解压目录运行，替换`/path/to/diplomacy`。`check`仅检查数据，不加载模型；默认`generate`只生成20维。

```bash
uv run python generate_style_vectors.py check --data-dir /path/to/diplomacy
uv run python generate_style_vectors.py generate --data-dir /path/to/diplomacy --output outputs/forms20
# 首次可用小样本检查，不能把这份输出当全量数据：
uv run python generate_style_vectors.py generate --data-dir /path/to/diplomacy --limit 20 --output outputs/smoke
# 全部三种表示（首次会下载公开模型的固定revision）：
uv run --extra embed python generate_style_vectors.py generate --data-dir /path/to/diplomacy --representations forms20 cisr styledistance --device cpu --batch-size 16 --output outputs/all
```

可用`--model-cache /path/to/cache`指定权重缓存，已有权重时加`--offline`。`--device mps/cuda`须硬件支持。输出目录非空时拒绝覆盖；重新生成换新目录。脚本不会自动拟合、调用LLM API或提交Git。

## 3. 流程与输出

`JSONL展开及局内排序 → 作者文本／引用处理 → 20维词形与形式计数 → 内容遮盖 → 固定编码器 → ID、缺失掩码与版本哈希`。

- `messages.csv.gz`：行号、`g{game_id}-m{amindex}`消息ID、收发人、顺序、阶段和原文。
- `author-text.jsonl.gz`：清理后的作者文本及引用／句段歧义标记。
- `forms20-definitions.json`：20维含义、顺序、分母与最低组内证据要求。
- `forms20/message-vectors.npz`：values、counts、opportunities、count_valid、value_valid、message_ids、row_indices、axes。
- `cisr/cisr-message-vectors.npz`和`styledistance/styledistance-message-vectors.npz`：N×768的vectors及valid_rows；另存token长度诊断。
- `manifest.json`：数据／脚本／模型版本、是否为小样本、输出SHA256。

率=命中次数／适用机会；机会为0、未解决引用或相关歧义不得当作有效零分。两种嵌入与原实现一样做attention-mask均值池化和L2归一化，最大512 tokens，截断行标为不可用。不要丢掉mask、c/n或消息ID。

## 4. 与本机历史实现的关系

`style_rules.py`从原style.py、revise_style.py和profile_style.py的对应代码段直接提取，原始文件哈希在source-map.json；不是换了一套风格规则。为保证别人能独立运行，生成入口直接编码全部清理后的文本，不再读取作者本机的历史向量缓存、LOCAL_CLEANUP.json或归档目录。

forms20已在本地全17,289条上核对原数值、计数、机会数、掩码和ID一致。嵌入的模型revision、清理／遮盖、均值池化、归一化和长度规则固定，但批次组成、硬件和依赖可能造成浮点差异，不承诺逐位重现旧缓存；这里只验证了离线模拟的编码／掩码流程，未重新计算全量嵌入。若要比较旧向量，应在共同valid_rows上报告数值／余弦差异。

包内没有预训练权重、向量NPZ、原始CSV／JSONL数据、密钥或旧结果。`tests/test_generator.py`可离线检验规则与模拟编码过程，不需要下载权重。

离线测试命令：`uv run --extra embed pytest tests/test_style_generator.py -q`。不运行测试也可按上面的check命令检查数据。
