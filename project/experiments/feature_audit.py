"""F07、F12、F18 三个候选规则的人工核查清单。

在每局 5 条、共 60 条的长度分层样本上，列出三个特征的命中与机会，以及规则目前处理不了、
需要人工判断的位置：

- **F12**：代词 + 's／'d（it's、I'd 等）。规则不判断是 is/has 还是 had/would，所以不计入可缩约机会。
- **F18**：assuming。可能是条件状语（"Assuming France agrees, …"），也可能只是描述一个假设，规则不计入。
- **F07**：规则找到的每个请求候选句，便于逐句核对。

另附几条构造的例句，展示 F12、F18 在边界情况下的输出。清单里的问题需要人工判断。

    uv run python project/experiments/feature_audit.py

输出在 ``project/outputs/feature_audit/``。
"""

from __future__ import annotations

import re

from _shared import message_ids, output_dir, sample_human_messages, write_json
from beyond_the_dyad import features
from beyond_the_dyad.diplomacy import Processor

AUDITED = ("F07", "F12", "F18")
AMBIGUOUS_S_D = re.compile(r"\b(?:i|you|he|she|it|we|they|that|there|what|who)['’](?:s|d)\b", re.I)
ASSUMING = re.compile(r"\bassuming\b", re.I)
CONSTRUCTED = [
    "I have not agreed.",
    "You are not helping.",
    "You can hold a line with two armies, which you have.",
    "Assuming France agrees, we can proceed.",
    "If France agrees, we can proceed.",
    "I am assuming France agrees.",
]


def window(text: str, match: re.Match, before: int = 35, after: int = 65) -> str:
    return text[max(0, match.start() - before):match.end() + after]


def main() -> None:
    out = output_dir("feature_audit")
    messages = Processor().load()
    rows = sample_human_messages(messages)
    ids = message_ids(messages)

    records, flags = [], []
    for r in rows:
        mid, text = ids[r], messages["messages"].iloc[r]
        f = features.extract(text)
        records.append({"message_id": mid, "text": text,
                        **{fid: {"count": f.counts[fid], "opportunity": f.opportunities[fid],
                                 "evidence": f.evidence[fid]} for fid in AUDITED}})
        for m in AMBIGUOUS_S_D.finditer(text):
            flags.append({"message_id": mid, "feature": "F12", "issue": "ambiguous_s_or_d", "evidence": m.group(),
                          "question": "这个 's／'d 能否在语境中判断是哪个助动词？若能，它是否应算一次可缩约机会？"})
        for m in ASSUMING.finditer(text):
            flags.append({"message_id": mid, "feature": "F18", "issue": "assuming", "evidence": window(text, m),
                          "question": "这里的 assuming 是条件状语，还是描述一个假设？"})
        for s in f.sentences:
            if features.extract(s).opportunities["F07"]:
                flags.append({"message_id": mid, "feature": "F07", "issue": "request_candidate", "evidence": s,
                              "question": "这一句是请求吗？情态请求还是祈使？"})

    summary = {fid: {"messages": len(records),
                     "valid_messages": sum(r[fid]["opportunity"] > 0 for r in records),
                     "messages_with_hit": sum(r[fid]["count"] > 0 for r in records),
                     "total_count": sum(r[fid]["count"] for r in records),
                     "total_opportunity": sum(r[fid]["opportunity"] for r in records)} for fid in AUDITED}
    constructed = []
    for text in CONSTRUCTED:
        f = features.extract(text)
        constructed.append({"text": text, **{fid: {"count": f.counts[fid], "opportunity": f.opportunities[fid]}
                                            for fid in ("F12", "F18")}})

    write_json(out / "audit.json", {"summary": summary, "flags": flags,
                                    "constructed_examples": constructed, "records": records})
    for fid, s in summary.items():
        print(f"{fid}：{s['valid_messages']}/{s['messages']} 条消息有机会，{s['messages_with_hit']} 条命中")
    issues = {}
    for flag in flags:
        issues[flag["issue"]] = issues.get(flag["issue"], 0) + 1
    print(f"待核查：{issues}")
    print(f"结果在 {out}")


if __name__ == "__main__":
    main()
