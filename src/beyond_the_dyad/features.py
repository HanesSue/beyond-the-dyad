"""18 项可解释风格特征（v1 规则）。

每条消息、每个特征给出两个数：``count`` 是命中次数，
``opportunity`` 是可以使用这种形式的机会数。比率是
count / opportunity；opportunity 为 0 表示这条消息里没有使用
机会，应当记为缺失，不能记为 0。多条消息合并时先分别加总
count 和 opportunity 再相除（见 ``pool``）。

规则版本为 v1（``development_v1_candidate``），各特征的定义见
``docs/02-measurement.zh.md``。全语料结果由
``tests/test_features.py`` 锁定。

这些是基于正则的候选规则，不是经过验证的句法或语用分析。
``needs_review`` 为真的特征（尤其 F07、F12、F18）结果需要人工
核查；规则不剔除引语，也不遮盖游戏内容。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Feature:
    id: str
    name: str
    group: str
    unit: str  # opportunity 的计数单位
    needs_review: bool


FEATURES: tuple[Feature, ...] = (
    Feature("F01", "first_person_singular", "人称", "词", False),
    Feature("F02", "first_person_plural", "人称", "词", False),
    Feature("F03", "second_person", "人称", "词", False),
    Feature("F04", "negation", "立场", "词", False),
    Feature("F05", "tentative_markers", "立场", "词", True),
    Feature("F06", "certainty_markers", "立场", "词", True),
    Feature("F07", "indirect_request_candidates", "互动", "请求候选句", True),
    Feature("F08", "politeness_marker_sentences", "互动", "句", True),
    Feature("F09", "emoticon_sentences", "互动", "句", True),
    Feature("F10", "initial_discourse_marker_sentences", "互动", "句", True),
    Feature("F11", "laughter_markers", "互动", "词", False),
    Feature(
        "F12", "contraction_choice_candidates", "书写", "可缩约位置", True
    ),
    Feature("F13", "question_mark_sentences", "书写", "句", False),
    Feature("F14", "exclamation_mark_sentences", "书写", "句", False),
    Feature("F15", "ellipsis_sentences", "书写", "句", False),
    Feature("F16", "lowercase_sentence_starts", "书写", "可判断的句首", True),
    Feature("F17", "lowercase_first_person_i", "书写", "第一人称 I", False),
    Feature("F18", "conditional_construction_candidates", "句式", "句", True),
)
FEATURE_IDS: tuple[str, ...] = tuple(f.id for f in FEATURES)


def _lexicon(items: Iterable[str]) -> re.Pattern:
    """整词匹配任一词项（长词项优先），不区分大小写。"""
    alternatives = "|".join(
        re.escape(x) for x in sorted(items, key=len, reverse=True)
    )
    return re.compile(rf"\b(?:{alternatives})\b", re.I)


# 词表类特征，匹配在“展开缩约后的分析词”上进行，分母是分析词数
_LEXICA = {
    "F01": _lexicon(["i", "me", "my", "mine", "myself"]),
    "F02": _lexicon(["we", "us", "our", "ours", "ourselves"]),
    "F03": _lexicon(["you", "your", "yours", "yourself", "yourselves"]),
    "F04": _lexicon(
        ["not", "no", "never", "nothing", "nobody", "neither", "nor"]
    ),
    "F05": _lexicon(
        [
            "maybe",
            "perhaps",
            "probably",
            "possibly",
            "might",
            "may",
            "apparently",
            "i think",
            "i guess",
            "i suppose",
            "i believe",
        ]
    ),
    "F06": _lexicon(
        [
            "definitely",
            "certainly",
            "surely",
            "absolutely",
            "clearly",
            "obviously",
            "undoubtedly",
        ]
    ),
}
_POLITENESS = _lexicon(
    [
        "please",
        "pls",
        "plz",
        "thanks",
        "thank you",
        "thx",
        "ty",
        "sorry",
        "apologies",
    ]
)

_WORD = re.compile(r"\b[A-Za-z]+(?:['’][A-Za-z]+)?\b")
_SENTENCE = re.compile(r".+?(?:[.!?…]+(?=\s|$)|$)")
_PRONOUN_CONTRACTION = re.compile(
    r"(?:i|you|he|she|it|we|they)'(?:m|re|ve|ll)"
)
_PRONOUN_AMBIGUOUS = re.compile(
    r"(?:i|you|he|she|it|we|they)'(?:s|d)"
)  # 's/'d 不判断是 is/has 还是 had/would
_SUFFIX = {"m": "am", "re": "are", "ve": "have", "ll": "will"}

_EMOTICON = re.compile(
    r"(?::|;|=|8)[-^']?[)(DPp/]|[\U0001F300-\U0001FAFF☀-➿]"
)
_LAUGH = re.compile(r"\b(?:lol+|lmao|rofl|(?:ha){2,}|(?:he){2,})\b", re.I)
_DISCOURSE = re.compile(
    r"^\s*[\"']?\s*(?:well|so|okay|ok|anyway|actually|however|look|right)\b",
    re.I,
)

# F07：情态请求（could/would/can/will you）占全部请求候选
# （情态请求 + 祈使）的比例
_MODAL_REQUEST = re.compile(
    r"^\s*[\"']?\s*(?:could|would|can|will)\s+you\b", re.I
)
_IMPERATIVE = re.compile(
    r"^\s*[\"']?\s*(?:(?:please|pls|plz)\s+)?"
    r"(?:support|help|hold|move|send|tell|attack|cover|protect"
    r"|consider|give|let|stop|check|do)\b",
    re.I,
)
_TALK_REQUEST = re.compile(
    r"^\s*[\"']?\s*(?:(?:please|pls|plz)\s+)?talk\s+to\s+(?:me|us)\b", re.I
)
_AUXILIARY_QUESTION = re.compile(  # 句首 do + 主语是疑问句，不是祈使
    r"^\s*[\"']?\s*(?:(?:please|pls|plz)\s+)?"
    r"do\s+(?:you|we|i|they|he|she|it)\b",
    re.I,
)

# F12：已缩约的形式占全部可缩约位置的比例
_CONTRACTED = re.compile(
    r"\b(?:[a-z]+n't|(?:i|you|he|she|it|we|they)'(?:m|re|ve|ll))\b", re.I
)
_EXPANDED = _lexicon(
    [
        "i am",
        "you are",
        "we are",
        "they are",
        "i have",
        "you have",
        "we have",
        "they have",
        "i will",
        "you will",
        "he will",
        "she will",
        "it will",
        "we will",
        "they will",
        "do not",
        "does not",
        "did not",
        "can not",
        "will not",
        "would not",
        "should not",
        "could not",
        "is not",
        "are not",
        "was not",
        "were not",
        "have not",
        "has not",
        "had not",
    ]
)
_CLAUSE_END = re.compile(
    r"\s*[\"')\]]*(?:[.!?;](?=\s|$)|$)"
)  # 句末的肯定式（"I am."）不能缩约

_COUNTRY_STARTS = {
    "austria",
    "england",
    "france",
    "germany",
    "italy",
    "russia",
    "turkey",
    "austrian",
    "english",
    "french",
    "german",
    "italian",
    "russian",
    "turkish",
}
_FIRST_PERSON_I = re.compile(r"\b[iI](?:'(?:m|ve|ll|d))?\b")
_CONDITIONAL = re.compile(r"\b(?:if|unless|provided that|as long as)\b", re.I)
_EMBEDDED_IF = re.compile(
    r"(?:wonder|know|ask|see|check|sure)\s*$"
)  # "I wonder if" 不是条件句


@dataclass
class MessageFeatures:
    """一条消息的特征。

    ``evidence`` 记录每个特征被计为命中的文字，供人工核查。
    """

    counts: dict[str, int]
    opportunities: dict[str, int]
    evidence: dict[str, list[str]] = field(default_factory=dict)
    words: list[str] = field(default_factory=list)  # 展开缩约后的分析词
    sentences: list[str] = field(default_factory=list)  # 规则切分的句子


def analysis_words(text: str) -> list[str]:
    """小写并展开缩约：can't → can not，I'm → i am。

    's 和 'd 保留代词，助动词记为 AMBIGUOUS_AUX。
    """
    words = []
    for match in _WORD.finditer(text):
        word = match.group().lower().replace("’", "'")
        if word == "won't":
            words += ["will", "not"]
        elif word == "can't":
            words += ["can", "not"]
        elif word.endswith("n't"):
            words += [word[:-3], "not"]
        elif _PRONOUN_CONTRACTION.fullmatch(word):
            pronoun, suffix = word.split("'")
            words += [pronoun, _SUFFIX[suffix]]
        elif _PRONOUN_AMBIGUOUS.fullmatch(word):
            words += [word.split("'")[0], "AMBIGUOUS_AUX"]
        else:
            words.append(word)
    return words


def sentences(normalized: str) -> list[str]:
    """按行，再按句末标点切分；不切分时整条消息算一句。"""
    units = [
        m.group().strip()
        for line in normalized.splitlines()
        for m in _SENTENCE.finditer(line)
        if m.group().strip()
    ]
    if not units and normalized.strip():
        units = [normalized.strip()]
    return units


def extract(text: str) -> MessageFeatures:
    normalized = text.replace("’", "'")
    words = analysis_words(text)
    lexical = " ".join(words)
    units = sentences(normalized)
    out = MessageFeatures({}, {}, words=words, sentences=units)

    def record(fid: str, hits: list[str], opportunity: int) -> None:
        if not 0 <= len(hits) <= opportunity:
            raise ValueError(
                f"{fid}: count {len(hits)} 超出 opportunity "
                f"{opportunity}：{text!r}"
            )
        out.counts[fid], out.opportunities[fid], out.evidence[fid] = (
            len(hits),
            opportunity,
            hits,
        )

    def sentences_matching(predicate) -> list[str]:
        return [s for s in units if predicate(s)]

    for fid, pattern in _LEXICA.items():
        record(fid, pattern.findall(lexical), len(words))

    requests, modal = [], []
    for s in units:
        is_modal = _MODAL_REQUEST.search(s)
        is_imperative = (
            _IMPERATIVE.search(s) or _TALK_REQUEST.search(s)
        ) and not _AUXILIARY_QUESTION.search(s)
        if is_modal or is_imperative:
            requests.append(s)
        if is_modal:
            modal.append(is_modal.group().strip())
    record("F07", modal, len(requests))

    record("F08", sentences_matching(_POLITENESS.search), len(units))
    record("F09", sentences_matching(_EMOTICON.search), len(units))
    record("F10", sentences_matching(_DISCOURSE.search), len(units))
    record("F11", _LAUGH.findall(lexical), len(words))

    contracted = [m.group() for m in _CONTRACTED.finditer(normalized)]
    expanded = [
        m.group()
        for m in _EXPANDED.finditer(normalized)
        if m.group().lower().endswith(" not")
        or not _CLAUSE_END.match(normalized, m.end())
    ]
    record("F12", contracted, len(contracted) + len(expanded))

    record("F13", sentences_matching(lambda s: "?" in s), len(units))
    record("F14", sentences_matching(lambda s: "!" in s), len(units))
    record(
        "F15", sentences_matching(lambda s: "..." in s or "…" in s), len(units)
    )

    starts = [
        m.group()
        for m in map(_WORD.search, units)
        if m and m.group().lower() not in _COUNTRY_STARTS
    ]
    record("F16", [w for w in starts if w[0].islower()], len(starts))

    first_person = [m.group() for m in _FIRST_PERSON_I.finditer(normalized)]
    record("F17", [w for w in first_person if w[0] == "i"], len(first_person))

    def conditional(s: str) -> bool:
        return any(
            not (
                m.group().lower() == "if"
                and _EMBEDDED_IF.search(s[: m.start()].lower())
            )
            for m in _CONDITIONAL.finditer(s)
        )

    record("F18", sentences_matching(conditional), len(units))

    return out


def extract_many(texts: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
    """逐条提取，返回 (counts, opportunities)。

    两者形状都是 (消息数, 18)，列顺序同 ``FEATURE_IDS``。
    """
    rows = [extract(t) for t in texts]
    counts = np.array(
        [[r.counts[f] for f in FEATURE_IDS] for r in rows], dtype=np.int64
    ).reshape(-1, len(FEATURE_IDS))
    opportunities = np.array(
        [[r.opportunities[f] for f in FEATURE_IDS] for r in rows],
        dtype=np.int64,
    ).reshape(-1, len(FEATURE_IDS))
    return counts, opportunities


def pool(
    counts: np.ndarray, opportunities: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """合并多条消息：先加总 count 和 opportunity 再相除。

    没有机会的特征比率为 NaN。
    """
    c = np.asarray(counts).sum(axis=0)
    n = np.asarray(opportunities).sum(axis=0)
    rate = np.divide(c, n, out=np.full(c.shape, np.nan), where=n > 0)
    return c, n, rate
