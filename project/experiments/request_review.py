"""F07 请求识别：组员对 10 条真实消息的判断，与规则候选的对照。

材料在 ``materials/request_review_001.json``：组员对每条消息整体给出“直接请求／间接请求／不是请求”，
另有看到规则结果之后的补充说明。规则（F07）只在句首识别情态请求（could/would/can/will you）和祈使候选，
F07 的值是情态请求占全部候选的比例。

人工判断是整条消息的，规则是逐句的候选，单位不同，而且是有目的挑选的开发样本，所以不计算准确率，
只列出两者的对应关系，标出“组员认为是请求、规则却没找到候选”的消息，供讨论规则的覆盖范围。

    uv run python project/experiments/request_review.py

输出在 ``project/outputs/request_review/``。
"""

from __future__ import annotations

from collections import Counter

from _shared import message_ids, output_dir, read_material, write_json
from beyond_the_dyad import features
from beyond_the_dyad.diplomacy import Processor


def main() -> None:
    out = output_dir("request_review")
    material = read_material("request_review_001.json")
    messages = Processor().load()
    row = {mid: i for i, mid in enumerate(message_ids(messages))}

    items = []
    for item in material["items"]:
        text = messages["messages"].iloc[row[item["message_id"]]]
        if text != item["text"]:
            raise ValueError(f"{item['review_id']}：材料中的原文与语料不一致")
        f = features.extract(text)
        user_request = item["user_label"] in {"direct", "indirect"}
        opportunity = f.opportunities["F07"]
        items.append({
            "review_id": item["review_id"], "message_id": item["message_id"], "text": text,
            "translation_zh": item["translation_zh"],
            "user_label": item["user_label"], "user_considers_request": user_request,
            "rule_candidates": opportunity, "rule_modal_requests": f.counts["F07"],
            "rule_modal_evidence": f.evidence["F07"], "sentences": f.sentences,
            "needs_coverage_review": user_request and opportunity == 0,
            "clarifications": item["clarifications"],
        })

    summary = {
        "user_labels": dict(Counter(i["user_label"] for i in items)),
        "messages_with_rule_candidate": [i["review_id"] for i in items if i["rule_candidates"]],
        "user_request_with_rule_candidate": [i["review_id"] for i in items
                                             if i["user_considers_request"] and i["rule_candidates"]],
        "user_request_without_rule_candidate": [i["review_id"] for i in items if i["needs_coverage_review"]],
        "user_not_request_with_rule_candidate": [i["review_id"] for i in items
                                                 if not i["user_considers_request"] and i["rule_candidates"]],
    }
    write_json(out / "comparison.json", {"summary": summary, "items": items})
    print(f"组员判断：{summary['user_labels']}")
    print(f"组员认为是请求、规则找到候选：{summary['user_request_with_rule_candidate']}")
    print(f"组员认为是请求、规则没有候选：{summary['user_request_without_rule_candidate']}")
    print(f"组员认为不是请求、规则有候选：{summary['user_not_request_with_rule_candidate']}")
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
