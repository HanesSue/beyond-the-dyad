"""Generate and execute a small inspection notebook without Jupyter dependencies."""

import contextlib
import io
import json
from pathlib import Path

from common import ROOT, DATA, dump


def main():
    cells=[]
    def md(text): cells.append({"cell_type":"markdown","metadata":{},"source":text.splitlines(keepends=True)})
    def code(text): cells.append({"cell_type":"code","metadata":{},"source":text.splitlines(keepends=True),"outputs":[],"execution_count":None})
    md("""# 检查真实对话的风格观测

本Notebook只读取已生成的真实人类消息与风格观测，不训练模型。
依次检查：原文与证据 → 缺失和零 → 按来源分组的历史 → 多消息汇总 → 后续模型的数据边界。
需要Python和NumPy；无需加载Torch、ConvoKit或重新运行编码器。

首次克隆后，先在仓库根目录运行：
`python3 project/experiments/style_observations/transfer.py --restore`
以校验并恢复已发布的两套向量和SQLite证据库。
""")
    code('''import json, sys
from pathlib import Path
from pprint import pprint
import numpy as np

candidates = [Path.cwd(), *Path.cwd().parents]
candidates += [p / "Beyond-the-Dyad" for p in list(candidates)]
ROOT = next(p for p in candidates if (p / "project/experiments/style_observations/store.py").exists())
sys.path.insert(0, str(ROOT / "project/experiments/style_observations"))
from store import ObservationStore
DATA = ROOT / "project/data/style-observations/v1"
store = ObservationStore(DATA)
summary = json.loads((DATA / "support_summary.json").read_text())
print({k: summary[k] for k in ["messages", "games", "participants", "participants_with_outgoing_messages", "directed_streams"]})
print(summary["embedding_status"])
''')
    md("""## 1. 原文、特征和证据的位置

沿用此前人工讨论过的真实消息。F07是形式候选，并未覆盖所有隐含合作请求；原文和用户判断仍应保留。
证据坐标可能指向缩约展开文本、撇号归一文本或规则分句，不应直接当成原文字符位置。
""")
    code('''obs = store.observation("g5-m177")
print(obs["message"]["text"])
for fid in ["F02", "F07", "F12", "F18"]:
    f = obs["features"][fid]
    print(fid, {k: f[k] for k in ["count", "opportunity", "value", "missing_reason", "evidence_frame"]})
    pprint(f["hits"])
print("Expanded text:", obs["analysis_frames"]["lexical_text"])
''')
    md("""## 2. 没有机会与有机会但没用，不是同一件事

下面找出两条真实消息：F12没有缩约候选机会的一条，以及有机会但未用缩约的一条。
后者为0，前者为None。自动机会规则仍保留人工核查限制。
""")
    code('''for label, clause in [("Missing", "opportunity=0"), ("Observed zero", "opportunity>0 AND count=0")]:
    row = store.db.execute("SELECT record_id FROM features WHERE feature_id='F12' AND " + clause + " ORDER BY record_id LIMIT 1").fetchone()
    r = store.observation(row[0])
    f = r["features"]["F12"]
    print(label, r["message"]["record_id"], repr(r["message"]["text"]))
    print({k:f[k] for k in ["count", "opportunity", "value", "missing_reason"]})
''')
    md("""## 3. 一条目标消息之前，当事人实际接触了什么

示例按历史数量与来源数选取，未根据风格相似度挑选。
incoming按来源分组，outgoing按交流对象分组；所有消息都严格早于目标。
""")
    code('''example = json.loads((DATA / "worked_example.json").read_text())
target_id = example["inputs"]["record_id"]
inputs = store.inputs_for_target(target_id)
target = store.message(target_id)
print("Target:", target_id, target["sender"], "->", target["recipient"], "at", target["amindex"])
for view in ["incoming", "outgoing"]:
    print(view, {p:len(ids) for p,ids in inputs[view+"_by_partner"].items()})
    for ids in inputs[view+"_by_partner"].values():
        assert all(store.message(rid)["amindex"] < target["amindex"] for rid in ids)
print("No target text/length/annotation in model inputs:", not {"text", "n_words", "sender_labels"}.intersection(inputs))
''')
    md("""## 4. 汇总一位来源的多条历史消息

汇总是先加命中数、再加机会数，最后相除。不是平均每条消息的百分比。
显示四个示范坐标；所有18维均可查询。这里仍没有计算任何人的学习参数。
""")
    code('''source, ids = max(inputs["incoming_by_partner"].items(), key=lambda item:len(item[1]))
pooled = store.aggregate_baseline(ids)
print("Source:", source, "messages:", pooled["n_messages"])
for fid in ["F05", "F07", "F12", "F17"]:
    print(fid, pooled["features"][fid])
''')
    md("""## 5. 神经风格向量及其多消息汇总

CISR和StyleDistance保持独立。每条消息有768维，按消息等权汇总。
resultant_norm只描述向量的几何集中程度，不能作为心理确信度。未进行全语料中心化或拟合。
默认汇总会显式排除截断／无效向量，并报告排除的ID。
""")
    code('''for method in ["cisr", "styledistance"]:
    a = store.aggregate_embedding(ids, method)
    print(method, "used", a["n_used"], "/", a["n_requested"], "norm", round(a["resultant_norm"],4))
    print("First 8 coordinates:", np.round(a["mean_vector"][:8],4).tolist())
    print("Excluded:", a["excluded_ids"])
''')
    md("""## 6. 下一阶段如何使用，而不把测量当作结论

- 使用inputs_for_target取得该人的可见历史，用observation单独取得目标风格。
- 后续比较“仅个人历史”“伙伴特异”“共享”“层级”等机制对真实目标消息的预测。
- 按leave_one_game_out.json留出整局；新增标准化、降维、语境映射等都只能在训练游戏中拟合。
- 需要另外处理长度、阶段、内容、复制文本和消息依赖；本数据包没有宣称这些混淆已经消除。
- 原始真假／感知标签在独立文件中，未进入默认输入。
""")
    code('''folds = json.loads((DATA / "leave_one_game_out.json").read_text())
print("First held-out-game fold:", folds["folds"][0])
print("History support:", summary["target_history_support"])
store.close()
''')
    namespace={}
    count=0
    for i,cell in enumerate(cells):
        cell["id"]=f"style-observation-{i:02}"
        if cell["cell_type"]!="code": continue
        count+=1
        output=io.StringIO()
        with contextlib.redirect_stdout(output): exec("".join(cell["source"]),namespace)
        cell["execution_count"]=count
        cell["outputs"]=[{"output_type":"stream","name":"stdout","text":output.getvalue().splitlines(keepends=True)}]
    notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3"}},"nbformat":4,"nbformat_minor":5}
    path=ROOT/"project/notebooks/01-inspect-style-observations.ipynb"
    path.parent.mkdir(parents=True,exist_ok=True)
    dump(path,notebook)
    print(f"Generated and executed {count} read-only inspection cells: {path}")


if __name__=="__main__": main()
