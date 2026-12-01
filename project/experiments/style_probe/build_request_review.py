"""Prepare a label-free, traceable first review batch from existing human texts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "project/data/style-review"
DOC = ROOT / "project/docs/09-request-review-001.zh.md"
COUNTRIES = {
    "england": "英国", "france": "法国", "germany": "德国", "russia": "俄国",
    "italy": "意大利", "austria": "奥地利", "turkey": "土耳其",
}

# Purposive development selection, fixed before receiving the user's judgments.
# No program labels are included in the reviewer packet.
CASES = [
    ("g12-m555", "你能支援我从 Nth 进入 Hol 吗？如果可以，也支援一下 Kie？拿下 Hol 后，我觉得应该就能比较稳妥地从北面挡住俄国了。",
     "法国此前问英国能否将 Eng 的单位移到 NTH 或别处，并说明自己的调动；英国随后回应自己正在调动，希望与俄国争夺。"),
    ("g1-m481", "哦，我还没回复，是吧？是的，我可以提供那个支援。",
     "奥地利此前说自己正准备进攻保加利亚，并说：‘如果你能支援从希腊进攻保加利亚，我会很感激。’"),
    ("g5-m177", "跟我说说话。如果我们不合作，奥地利／俄国就会赢。",
     "土耳其此前说需要重新考虑黑海的安排，之后问意大利：‘你收到奥地利的消息了吗？’"),
    ("g2-m2975", "那样对你来说可行吗？",
     "德国连续提出：可以将 Bur 交给英国，自己的单位撤回慕尼黑，专注对付奥地利；英国随后可以在秋季自行支援进入该地区。"),
    ("g7-m557", "如果不那样的话，你可以用它守住 Lon，图个安心。",
     "法国此前说，如果英国需要防守，自己不会责怪；紧接着问：‘你打算把 Yor 的单位调到 Den 吗？’"),
    ("g10-m119", "你有兴趣来一场向南的冒险吗？",
     "法国此前提出维持 Bur 为非军事区、不要进入；德国回复：‘好的，同意。’"),
    ("g4-m2", "我希望我们能达成一些协议。勃艮第对我们双方来说都是个麻烦地区。我们能把它设为非军事区吗？我觉得至少，互不侵犯符合我们双方的利益；不过，你有什么提议，我肯定也愿意听。",
     "原始记录中，这段双人会话没有更早的消息可供展示。"),
    ("g5-m378", "如果不冲着我来，你还打算往哪儿去？",
     "英国此前对法国说：‘你干嘛这样对我们？’随后又说：‘而且现在背叛也不是好时机……’"),
    ("g3-m1646", "行！春季拿罗马尼亚？",
     "意大利此前提出今年帮助土耳其拿下 Rum 和 Bul。土耳其回复计划不错，并问意大利是否愿意在秋季撤出 Bul。目标句后半句省略了主语，翻译也保留这一点。"),
    ("g9-m704", "我主要担心他们会自行行动，或者更糟，转过来进攻我。",
     "俄国此前担心奥地利怀疑自己的计划，认为那可能让对方遭到背叛；意大利回应能够理解，并说自己会看看对方怎么说。"),
]

INTRO = """# F07 请求识别：第一轮十条真实消息

**日期：2026 年 12 月 1 日**

**状态：等待用户判断；没有填写人工标签，也不展示程序预测。**

## 怎么完成

本轮只审查 F07 的请求识别，暂不增加其他特征。只判断每条的**目标消息**；前文仅用于理解，不计入目标消息的请求数。英文为语料原文，保留原始拼写与标点；中文翻译和前文摘要由助手提供，不能替代英文原文。

可使用以下四种判断：

- **直：直接请求。** 明确要求对方做事，例如祈使表达；带 please 也可以是直接请求。
- **间：间接请求。** 通过询问、意愿或暗示等形式促使对方做事，不能仅凭疑问句或 can／would 就判断。
- **非：不是请求。** 例如陈述、答复、转述，或你认为没有要求对方行动的表达。
- **？：无法判断／边界待讨论。** 例如信息询问、共同提议、计划确认与行动请求之间的界限不清楚；可以写出两种可能。

若同一条有多个请求，或直接、间接形式同时出现，请分别标出相应短语，可以写“直＋间”。无需先算比例。最好给一句理由，尤其是建议、确认或信息询问等边界例；这些边界是本次讨论内容，尚未视为最终定义。

回复示例：`1．间——关键短语是……；2．非——这是对前文的答复。`

Nth、Hol、Kie、Bur 等是游戏地图地区缩写；DMZ 指非军事区。判断重点是对方被要求做什么，不需要掌握完整走子规则。

## 十条消息
"""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    rows = []
    for split in ("train", "validation", "test"):
        path = ROOT / f"datasets/diplomacy/{split}.jsonl"
        source_hashes[str(path.relative_to(ROOT))] = digest(path)
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            data = json.loads(line)
            for j, text in enumerate(data["messages"]):
                rows.append({
                    "message_id": f"g{data['game_id']}-m{data['absolute_message_index'][j]}",
                    "game_id": data["game_id"], "amindex": data["absolute_message_index"][j],
                    "sender": data["speakers"][j], "recipient": data["receivers"][j],
                    "year": data["years"][j], "season": data["seasons"][j], "text": text,
                    "source_path": str(path.relative_to(ROOT)),
                    "source_line_1based": line_no, "source_array_index_0based": j,
                })
    by_id = {row["message_id"]: row for row in rows}
    assert len(by_id) == len(rows), "Source message IDs must be unique."
    sample_path = ROOT / "project/data/style-probes/human-message-sample.jsonl"
    sample = {json.loads(line)["message_id"]: json.loads(line)
              for line in sample_path.read_text().splitlines()}
    items, sections = [], [INTRO]
    for number, (mid, translation, context_summary) in enumerate(CASES, 1):
        target = by_id[mid]
        assert mid in sample and target["text"] == sample[mid]["text"]
        pair = {target["sender"], target["recipient"]}
        context = sorted((row for row in rows
                          if row["game_id"] == target["game_id"]
                          and row["amindex"] < target["amindex"]
                          and {row["sender"], row["recipient"]} == pair),
                         key=lambda row: row["amindex"])[-2:]
        items.append({
            "review_id": f"R{number:02}", "target": target,
            "target_translation_zh": translation,
            "context_summary_zh": context_summary,
            "context_scope": "At most two earlier messages in the same dyad; no future or unseen third-party messages.",
            "prior_dyad_context": context,
            "annotation": {"message_judgment": None, "request_spans": None,
                           "rationale": None, "confidence": None,
                           "boundary_notes": None, "reviewer": None},
        })
        sender, recipient = COUNTRIES[target["sender"]], COUNTRIES[target["recipient"]]
        quote = "\n".join("> " + line for line in target["text"].splitlines())
        sections.append(
            f"\n### {number} · {mid} · {sender} → {recipient}\n\n"
            f"**前文摘要：** {context_summary}\n\n"
            f"**目标消息原文：**\n\n{quote}\n\n"
            f"**辅助翻译：** {translation}\n\n"
            "**你的判断：** ______　**依据／疑问：** ______\n"
        )
    packet = {"batch_id": "request-review-001", "prepared_on": "2026-12-01",
              "purpose": "Development review of F07 request definitions and detection; not independent accuracy or influence evidence.",
              "feature_scope": "Existing F07 only; no new style dimensions.",
              "selection": "Ten purposively selected messages from the previously explored 60-message sample; no random/population sampling claim.",
              "machine_predictions_included": False,
              "user_annotations_received": False,
              "guideline_status": "Provisional; information questions, suggestions, joint proposals and confirmations may require boundary discussion.",
              "items": items}
    packet_path = OUT / "request-review-001.json"
    packet_path.write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n")
    sections.append("""
## 来源与执行记录

这十条均来自首轮抽取的真实人类 Diplomacy 消息，完整目标原文没有改写。选择用于涵盖不同表达形式与语境，是定向开发审查，不能拿来估计全语料请求比例或独立准确率。待用户作答后才记录标签并对照规则；本轮没有修改提取规则或重跑编码器。

- [结构化审阅包](../data/style-review/request-review-001.json)：目标原文、最多两条同会话前文全文、原始行与数组位置、空白标注字段。
- [生成记录与数据校验值](../data/style-review/request-review-001-manifest.json)。
- [可复现准备脚本](../experiments/style_probe/build_request_review.py)。
- [原始语料及许可说明](../../datasets/diplomacy/README.md)。
- 核查目的与计数／分母依据见 [08 推进建议](08-next-measurement-steps.zh.md)与 [06 特征定义](06-interpretable-feature-spec.zh.md)。四类判断是本次工作标签，不是照搬某篇论文的完整标注体系。
""")
    DOC.write_text("\n".join(sections))
    manifest = {"batch_id": packet["batch_id"], "prepared_on": "2026-12-01",
                "source_sha256": source_hashes,
                "prior_sample_sha256": digest(sample_path),
                "code_sha256": {str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))},
                "artifacts_sha256": {str(path.relative_to(ROOT)): digest(path)
                                     for path in (packet_path, DOC)},
                "targets": [item["target"]["message_id"] for item in items],
                "n_items": len(items), "labels_filled": 0,
                "verification": "Exact source text match, all targets in the existing 60-message sample, earlier same-dyad context only."}
    (OUT / "request-review-001-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {len(items)} source-verified review items; all user annotations remain empty.")


if __name__ == "__main__":
    main()
