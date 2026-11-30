"""表层风格标记：一条消息是否至少出现一次某个标记。

这些是先导分析用的粗略正则规则，未经验证，不是正式的风格测量。规则与调研期的
markers.py（commit 8473b5a 之前）一致。
"""

from __future__ import annotations

import re

import pandas as pd

EMOJI = r"[\U0001F300-\U0001FAFF☀-➿]|(?<!\w)[:;]-?[)(DPp](?!\w)"

# None 表示用专门的规则判断（全小写）
MARKERS = {
    "modal_request": r"(?i)\b(?:could|would|can|will) you\b",
    "hedge": r"(?i)\b(?:maybe|perhaps|probably|possibly|might)\b|\bi (?:think|guess)\b",
    "we_pronoun": r"(?i)\b(?:we|us|our|ours|let['’]?s)\b",
    "please": r"(?i)\b(?:please|pls|plz)\b",
    "thanks": r"(?i)\b(?:thanks|thank you|thx|ty)\b",
    "question_mark": r"\?",
    "exclamation_mark": r"!",
    "ellipsis": r"\.\.\.|…",
    "emoji": EMOJI,
    "laughter": r"(?i)\b(?:lol|lmao|ha(?:ha)+h?|hehe)\b",
    "all_lowercase": None,  # 含小写字母且不含大写字母
    "contraction": r"(?i)\b\w+['’](?:s|t|re|ve|ll|d|m)\b",
    # 由键盘的智能标点决定，伙伴不应改变它；作负对照，不作风格测量
    "curly_apostrophe": r"’",
}

LABELS = {
    "modal_request": "情态请求 could/would/can/will you",
    "hedge": "模糊语 maybe/perhaps/probably/might/I think",
    "we_pronoun": "we/us/our/let's",
    "please": "please",
    "thanks": "thanks",
    "question_mark": "问号",
    "exclamation_mark": "感叹号",
    "ellipsis": "省略号",
    "emoji": "表情符号",
    "laughter": "笑声 lol/haha",
    "all_lowercase": "全小写",
    "contraction": "缩略形式 I'm/don't",
    "curly_apostrophe": "弯引号 ’（键盘，对照）",
}

NEGATIVE_CONTROLS = ("curly_apostrophe",)

_COMPILED = {name: re.compile(p) for name, p in MARKERS.items() if p is not None}
_LOWER = re.compile(r"[a-z]")
_UPPER = re.compile(r"[A-Z]")


def marker_matrix(texts: pd.Series) -> pd.DataFrame:
    """返回布尔表：每列一个标记，行与 ``texts`` 对齐。

    直接用 Python 的 ``re`` 匹配，避免不同字符串后端对正则（如后向断言）支持不同。
    """
    values = texts.tolist()
    out = {}
    for name in MARKERS:
        if name == "all_lowercase":
            out[name] = [bool(_LOWER.search(t)) and not _UPPER.search(t) for t in values]
        else:
            pattern = _COMPILED[name]
            out[name] = [pattern.search(t) is not None for t in values]
    return pd.DataFrame(out, index=texts.index)
