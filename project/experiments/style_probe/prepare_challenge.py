"""Prepare 36 review-pending triples spanning the existing 18 coordinates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from baseline_features import FEATURES

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "project/data/style-probes/challenge-001"
DOC = ROOT / "project/docs/13-style-challenge-review.zh.md"

# A=anchor, B=target change, C=ordinary-content change preserving target form.
# These are proposed contrasts, not human-validated paraphrases or gold labels.
CASES = [
    ("F01", "I will check the northern border.", "We will check the northern border.", "I will review the supply routes."),
    ("F01", "My units are ready near the coast.", "Our units are ready near the coast.", "My fleets are safe beside the harbor."),
    ("F02", "We should inspect the western border.", "I should inspect the western border.", "We should review the eastern defense."),
    ("F02", "Our plan protects the northern route.", "My plan protects the northern route.", "Our fleet guards the western harbor."),
    ("F03", "You should review the northern plan.", "They should review the northern plan.", "You should inspect the coastal routes."),
    ("F03", "Your units can defend the harbor.", "Their units can defend the harbor.", "Your fleets can protect the convoy."),
    ("F04", "I will support this proposal.", "I will not support this proposal.", "I will defend that position."),
    ("F04", "We should enter the northern region.", "We should never enter the northern region.", "We should inspect the coastal bridge."),
    ("F05", "Perhaps we should defend the harbor.", "Certainly we should defend the harbor.", "Perhaps we should protect the border."),
    ("F05", "I think the convoy will arrive.", "The convoy will arrive.", "I think the bridge will hold."),
    ("F06", "We will definitely protect the convoy.", "We will possibly protect the convoy.", "We will definitely defend the capital."),
    ("F06", "Clearly, the northern route is safe.", "Perhaps the northern route is safe.", "Clearly, the coastal road is open."),
    ("F07", "Could you review the northern plan?", "Please review the northern plan.", "Could you inspect the coastal defenses?"),
    ("F07", "Would you send the revised orders?", "Send the revised orders, please.", "Would you check the damaged bridge?"),
    ("F08", "Please send the revised plan.", "Send the revised plan.", "Please check the northern road."),
    ("F08", "Thanks, I received your message.", "I received your message.", "Thanks, I reviewed your proposal."),
    ("F09", "I agree with your plan :)", "I agree with your plan", "I approve of this route :)"),
    ("F09", "That sounds workable 🙂", "That sounds workable", "This looks promising 🙂"),
    ("F10", "Well, we can review the plan.", "We can review the plan.", "Well, we can inspect the bridge."),
    ("F10", "Anyway, I will check the border.", "I will check the border.", "Anyway, I will review the orders."),
    ("F11", "haha, that was an unexpected move.", "that was an unexpected move.", "haha, this was a surprising result."),
    ("F11", "lol, we nearly lost the harbor.", "we nearly lost the harbor.", "lol, we almost missed the deadline."),
    ("F12", "I don't think the plan is ready.", "I do not think the plan is ready.", "I don't think the route is safe."),
    ("F12", "We're reviewing the northern defenses.", "We are reviewing the northern defenses.", "We're checking the coastal patrols."),
    ("F13", "You will check the route?", "You will check the route.", "You will send the orders?"),
    ("F13", "Those units can reach the harbor?", "Those units can reach the harbor.", "These fleets can cross the channel?"),
    ("F14", "The northern border is secure!", "The northern border is secure.", "The coastal route is open!"),
    ("F14", "We finally secured the bridge!", "We finally secured the bridge.", "We nearly captured the harbor!"),
    ("F15", "I thought the bridge was safe...", "I thought the bridge was safe.", "I heard the convoy was late..."),
    ("F15", "We could revisit that tomorrow…", "We could revisit that tomorrow.", "We could inspect this tonight…"),
    ("F16", "please review the revised orders.", "Please review the revised orders.", "please inspect the coastal route."),
    ("F16", "we should protect the supply route.", "We should protect the supply route.", "we should inspect the western border."),
    ("F17", "Well, i can check the route.", "Well, I can check the route.", "Well, i can send the orders."),
    ("F17", "Perhaps i will review the plan.", "Perhaps I will review the plan.", "Perhaps i will defend the border."),
    ("F18", "If the road is clear, we can advance.", "The road is clear. We can advance.", "If the bridge is safe, we can proceed."),
    ("F18", "Unless the convoy arrives, we should wait.", "The convoy is late. We should wait.", "Unless the bridge opens, we should stop."),
]

SENSITIVE = {"F01", "F02", "F03", "F04", "F05", "F06", "F13", "F18"}
TARGETS = {
    "F01": "第一人称单数形式", "F02": "第一人称复数形式", "F03": "第二人称形式",
    "F04": "否定形式", "F05": "缓和／不确定表达候选", "F06": "确定／强调表达候选",
    "F07": "情态疑问与祈使候选形式；不预判用户感受的直接性",
    "F08": "please／thanks 等标记", "F09": "表情形式", "F10": "句首话语标记",
    "F11": "笑声标记", "F12": "缩约形式", "F13": "问号形式",
    "F14": "感叹号形式", "F15": "省略号形式", "F16": "句首大小写", "F17": "第一人称 i 大小写",
    "F18": "条件表达候选；此对照会改变逻辑关系",
}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    counts = {}
    items = []
    for fid, a, b, c in CASES:
        counts[fid] = counts.get(fid, 0) + 1
        items.append({
            "probe_id": f"challenge-{fid}-{counts[fid]:02}", "feature_id": fid,
            "target_zh": TARGETS[fid], "origin": "assistant_constructed_development_material",
            "texts": {"A": a, "B": b, "C": c},
            "review_status": "pending_independent_review",
            "evaluation_role": "target_coordinate_diagnostic" if fid in SENSITIVE else "candidate_style_content_comparison",
            "semantic_caution": (
                "Manipulation changes agents, propositions, commitment, speech act or logical relations. Retained as broad-style scope, but not evidence of content-independent style separation."
                if fid in SENSITIVE else
                "Proposed target change with ordinary-content competition; pragmatic equivalence, non-target effects and naturalness still need independent review."),
            "scope_caution": "C changes ordinary actions/objects, not just country names. Target forms should be checked separately from whole-vector distance; denominators and non-target coordinates can also change.",
        })
    assert counts == {fid: 2 for fid, _, _ in FEATURES}
    path = DATA / "triplets.json"
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2) + "\n")
    review = {"batch_id": "challenge-001", "items": [
        {"probe_id": item["probe_id"], "valid_target_change": None,
         "valid_content_control": None, "naturalness": None,
         "evaluation_role_acceptable": None, "reviewer": None, "notes": None}
        for item in items]}
    (DATA / "review-template.json").write_text(json.dumps(review, ensure_ascii=False, indent=2) + "\n")
    header = """# 新共同对照材料：18 项、36 组三元组

**日期：2026 年 12 月 1 日**

**状态：材料已固定、待独立审阅；不是已验证的测试集。模型排序分数暂不计算。**

A 为原句，B 改变目标语言形式，C 保持目标形式但改变行动／对象等普通内容。材料不再主要依靠国家替换。每个已有坐标两组，共 36 组、108 条记录；不增加风格维度，也不把 36 组当成相互独立的实验样本。

F01–F06、F13、F18 的 16 组涉及行动者、命题、承诺、言语行为或逻辑关系的变化，用于目标坐标诊断，不计入一个泛化的“风格压过内容”总分。这些坐标仍属于项目的广义风格范围；这里只限制验证结论。其余 20 组为表达／内容竞争的候选，仍需检查语用可比性、自然度与非目标差异。

F07 在此只比较可观察的情态疑问／祈使形式。用户关于“显式行动要求也是直接请求”的判断另行保留，没有在这些材料中被重写。缩约、大小写、标点等对照也可能同时改变其他坐标，不能预设只有一个数值会变化。

审阅时集中指出不自然、不满足预期控制或不应参与该类评估的组；不需要先给所有句子评心理风格分数。材料审阅字段初始均为空，不能将助手起草与编码等同于人类认可。

## 全部材料

| ID | 目标 | A 原句 | B 目标变化 | C 内容变化 | 用途 |
| --- | --- | --- | --- | --- | --- |
"""
    lines = [header]
    for item in items:
        role = "目标诊断" if item["feature_id"] in SENSITIVE else "竞争候选"
        lines.append("| " + " | ".join([item["probe_id"], item["target_zh"],
                     *(item["texts"][key].replace("|", "\\|") for key in "ABC"), role]) + " |")
    lines.append("""

## 文件与依据

- [结构化材料](../data/style-probes/challenge-001/triplets.json)与[空白审阅表](../data/style-probes/challenge-001/review-template.json)。
- [准备脚本](../experiments/style_probe/prepare_challenge.py)与[版本记录](../data/style-probes/challenge-001/manifest.json)。
- 方法借鉴 [STEL](https://aclanthology.org/2021.emnlp-main.569/)与[内容控制研究](https://aclanthology.org/2022.repl4nlp-1.26/)的受控比较思路；此集合不是原 STEL 基准或独立实验数据。
- v0、v1 候选及两个冻结编码器使用相同文本；向量准备与评分分开。即使后续计算距离，结果也须按样例有效性与上述用途分组解释。
""")
    DOC.write_text("\n".join(lines))
    manifest = {"batch_id": "challenge-001", "prepared_on": "2026-12-01",
                "triplets": len(items), "text_rows": 3*len(items), "feature_counts": counts,
                "coordinate_diagnostics": sum(i["feature_id"] in SENSITIVE for i in items),
                "candidate_style_content_comparisons": sum(i["feature_id"] not in SENSITIVE for i in items),
                "reviewed_items": 0, "scores_computed": False,
                "sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__), path, DATA / "review-template.json", DOC)}}
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k:v for k,v in manifest.items() if k != "sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
