"""20 项词形与形式特征（forms20）及其作者文本，只用于 Diplomacy。

每条消息先取作者自己写的文本（``author_text``）：弯撇号 ’ 统一为
'，删去以 ``>`` 开头的回复引用行，再把明确转述他人的引号内容换成
等长的空格。引号内超过一个词、前文又不能判定为转述的是未解决引用，
整条消息的 20 项都不可用，不记为 0。

在作者文本上数 20 项形式，每项给出命中次数 ``count`` 和适用机会
``opportunity``。前 10 项是封闭词表在分析词中的命中，分母是分析
词数；分析词先展开缩约，表情符号里的字母不算词。后 10 项是消息
层面的二元事件和位置层面的选择。机会为 0 时比率缺失；句段切分有
歧义（列表引导语加编号列表）时，小写句首一项不可用。

两个风格编码器的输入是作者文本再把国名、省名和兵种换成
country、place、unit（``encoder_text``）。各项的定义见
``docs/02-data.zh.md`` 第 3 节，全语料结果由 ``tests/test_forms.py``
锁定。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

COUNTRIES = (
    "austria",
    "england",
    "france",
    "germany",
    "italy",
    "russia",
    "turkey",
)
PROVINCES = (
    *"""albania ankara apulia armenia belgium berlin bohemia brest
    budapest bulgaria burgundy clyde constantinople denmark edinburgh
    finland galicia gascony greece holland kiel liverpool livonia london
    marseilles moscow munich naples norway picardy piedmont portugal
    prussia rome ruhr rumania serbia sevastopol silesia skagerrak smyrna
    spain stpetersburg sweden syria trieste tunis tuscany tyrolia ukraine
    venice vienna wales warsaw yorkshire""".split(),
    "adriatic sea",
    "aegean sea",
    "baltic sea",
    "barents sea",
    "black sea",
    "eastern mediterranean",
    "english channel",
    "gulf of bothnia",
    "gulf of lyon",
    "helgoland bight",
    "ionian sea",
    "irish sea",
    "mid-atlantic ocean",
    "north sea",
    "north atlantic ocean",
    "norwegian sea",
    "tyrrhenian sea",
    "western mediterranean",
)
UNITS = ("army", "armies", "fleet", "fleets")
_PROPER = frozenset(COUNTRIES + PROVINCES)


@dataclass(frozen=True)
class Form:
    id: str
    name: str
    unit: str  # 机会的单位
    minimum_opportunities: int  # 组内汇总时需要的最少机会数
    lexicon: tuple[str, ...] = ()


# <aux> 是 he's、we'd 这类缩约展开后的助动词：形式类别已知，但不知道
# 是哪一个助动词
_LEXICAL = (
    ("first_person_singular", "第一人称单数形式", "i me my mine myself"),
    ("first_person_plural", "第一人称复数形式", "we us our ours ourselves"),
    (
        "second_person",
        "第二人称形式",
        "you your yours yourself yourselves",
    ),
    (
        "other_pronoun_forms",
        "其他代词形式",
        "he him his himself she her hers herself it its itself they them"
        " their theirs themselves this that these those someone somebody"
        " anyone anybody everyone everybody something anything everything"
        " nothing nobody",
    ),
    ("article_forms", "冠词形式", "a an the"),
    (
        "preposition_forms",
        "介词候选词形",
        "of to in on at by for from with without under over between"
        " through into onto against among around across before after"
        " within outside behind beside near beyond despite until",
    ),
    ("conjunction_forms", "并列连词形式", "and or but nor"),
    (
        "auxiliary_word_forms",
        "助动词候选词形",
        "am is are was were be being been have has had do does did will"
        " would shall should can could may might must <aux>",
    ),
    (
        "quantifier_forms",
        "数量词形式",
        "all any both each either enough every few fewer fewest little"
        " less least many more most much several some",
    ),
    (
        "negation_forms",
        "显式否定形式",
        "not no never neither nor nothing nobody none without",
    ),
)
_SURFACE = (
    ("exclamation_message", "含感叹号消息率", "message", 2),
    ("emphatic_punctuation_message", "重复或混合!?标点消息率", "message", 2),
    ("ellipsis_message", "含省略号消息率", "message", 2),
    ("terminal_period_message", "单句点结尾消息率", "message", 2),
    ("question_message", "含问号消息率", "message", 2),
    (
        "lowercase_starts",
        "可判断句段的小写开头率",
        "eligible_sentence_start",
        3,
    ),
    ("lowercase_i", "第一人称I位置的小写选择率", "I_positions", 3),
    (
        "contraction_choice",
        "明确可缩约位置的缩约选择率",
        "unambiguous_contraction_positions",
        3,
    ),
    ("laughter_message", "含笑声形式消息率", "message", 2),
    ("emoticon_message", "含表情形式消息率", "message", 2),
)
FORMS: tuple[Form, ...] = (
    *(
        Form(key, name, "expanded_analysis_word", 10, tuple(words.split()))
        for key, name, words in _LEXICAL
    ),
    *(Form(*spec) for spec in _SURFACE),
)
FORM_IDS = tuple(form.id for form in FORMS)
_LEXICA = [frozenset(form.lexicon) for form in FORMS if form.lexicon]
_LOWERCASE_STARTS = FORM_IDS.index("lowercase_starts")
LEXICAL_INTERPRETATION = (
    "Literal closed word-form count; not a private mental state or gold"
    " POS label"
)


def definitions() -> list[dict]:
    """每项的编号、名称、机会单位、最少机会数和词表，可写成 JSON。"""
    records = []
    for form in FORMS:
        record = {
            "id": form.id,
            "name": form.name,
            "unit": form.unit,
            "minimum_opportunities": form.minimum_opportunities,
        }
        if form.lexicon:
            record["lexicon"] = list(form.lexicon)
            record["interpretation"] = LEXICAL_INTERPRETATION
        records.append(record)
    return records


# 缩约形式与展开后的词；展开的两个词相邻出现即是一次未缩约的选择
_CONTRACTED = {
    f"{p}'ll": (p, "will") for p in "i you he she it we they".split()
}
_CONTRACTED |= {f"{p}'ve": (p, "have") for p in ("i", "you", "we", "they")}
_CONTRACTED |= {f"{p}'re": (p, "are") for p in ("you", "we", "they")}
_CONTRACTED["i'm"] = ("i", "am")
_CONTRACTED |= {
    contracted: (full, "not")
    for full, contracted in (
        ("is", "isn't"),
        ("are", "aren't"),
        ("was", "wasn't"),
        ("were", "weren't"),
        ("have", "haven't"),
        ("has", "hasn't"),
        ("had", "hadn't"),
        ("do", "don't"),
        ("does", "doesn't"),
        ("did", "didn't"),
        ("will", "won't"),
        ("would", "wouldn't"),
        ("shall", "shan't"),
        ("should", "shouldn't"),
        ("can", "can't"),
        ("could", "couldn't"),
        ("must", "mustn't"),
    )
}
_EXPANDED = frozenset(_CONTRACTED.values())

_WORD = re.compile(r"\b[A-Za-z]+(?:['’][A-Za-z]+)?\b")
_EMOTICON = re.compile(
    r"(?::|;|=|8)[-^']?[)(DPp/]|[\U0001F300-\U0001FAFF☀-➿]"
)
_LAUGH = re.compile(r"\b(?:lol+|lmao|rofl|(?:ha){2,}|(?:he){2,})\b", re.I)
_EMPHATIC = re.compile(r"[!?]{2,}")
_PRONOUN_SD = re.compile(r"(?:i|you|he|she|it|we|they)'[sd]")
_I = re.compile(r"\b[Ii]\b")
_TERMINAL_PERIOD = re.compile(r'\.\s*[)\]"”]*\s*$')
_TERMINAL_ELLIPSIS = re.compile(r'(?:\.\.\.|…)\s*[)\]"”]*\s*$')
_CONTENT = re.compile(
    r"\b(?:"
    + "|".join(
        sorted(set(COUNTRIES + PROVINCES + UNITS), key=lambda t: (-len(t), t))
    )
    + r")\b",
    re.I,
)

_QUOTE = re.compile(r'“[^”\n]+”|"[^"\n]+"')
_REPORT = re.compile(
    r"\b(?:he|she|they|you|england|france|germany|italy|russia|turkey"
    r"|austria)\b[^.!?\n]{0,55}\b(?:said|says|say|wrote|writes|asked"
    r"|asks|replied|go|goes|mean|means)\s*[:,]?\s*$",
    re.I,
)
_REPORT_WINDOW = 90  # 判断转述时向前看的字符数

_LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
_CLOSED = re.compile(r'[.!?…][)\]"”]*$')
_LIST_CONTINUATION = re.compile(r"^(?:with|and|or)\b", re.I)
_LIST_INTRO = re.compile(r"\b(?:either|see|about)\s*\n", re.I)
_NUMBERED_ITEM = re.compile(r"^\s*\d+[.)]\s", re.M)
_PROTECTED = (
    re.compile(r"\b(?:[A-Za-z]\.){2,}"),  # 缩写 U.S.
    re.compile(r"\b(?:Mr|Mrs|Dr|Prof)\."),
    re.compile(r"(?<=\d)\.(?=\d)"),  # 小数点
)
_SEGMENT = re.compile(r".+?(?:[.!?…]+(?=\s|$|[A-Z])|$)")
_HIDDEN_PERIOD = "∯"


@dataclass(frozen=True)
class AuthorText:
    text: str
    other_quotations: tuple[str, ...]  # 已换成空格的转述引语
    unresolved_quotations: tuple[str, ...]
    block_quote_removed: bool

    @property
    def usable(self) -> bool:
        """非空且没有未解决引用；20 项和编码器向量都按此判断可用。"""
        return bool(self.text.strip()) and not self.unresolved_quotations


def author_text(text: str) -> AuthorText:
    """作者自己写的文本。

    转述的判定只看引号前 90 个字符内有没有“某人 + said／asked
    等”，不能识别所有间接转述。单个词的引号（强调用的引号）保留。
    """
    own = "\n".join(
        line
        for line in text.replace("’", "'").splitlines()
        if not line.lstrip().startswith(">")
    )
    reported, unresolved = [], []
    for match in _QUOTE.finditer(own):
        before = own[max(0, match.start() - _REPORT_WINDOW) : match.start()]
        if _REPORT.search(before):
            reported.append(match)
        elif len(_WORD.findall(match.group())) > 1:
            unresolved.append(match.group())
    for match in reversed(reported):
        a, b = match.span()
        own = own[:a] + " " * (b - a) + own[b:]
    return AuthorText(
        own,
        tuple(m.group() for m in reported),
        tuple(unresolved),
        any(line.lstrip().startswith(">") for line in text.splitlines()),
    )


def encoder_text(own: str) -> str:
    """把国名、省名和兵种换成 country、place、unit，保留大小写形式。"""

    def substitute(match: re.Match) -> str:
        term = match.group()
        if term.lower() in COUNTRIES:
            category = "country"
        elif term.lower() in UNITS:
            category = "unit"
        else:
            category = "place"
        if term.isupper():
            return category.upper()
        if term[0].isupper():
            return category.capitalize()
        return category

    return _CONTENT.sub(substitute, own)


def _chunks(own: str) -> list[str]:
    """按行合成段落：空行和列表项另起一段，明显的折行接回上一行。"""
    chunks: list[str] = []
    buffer = ""
    after_item = False

    def flush():
        if buffer.strip():
            chunks.append(buffer.strip())

    for raw in own.splitlines():
        if not raw.strip():
            flush()
            buffer, after_item = "", False
            continue
        item = _LIST_ITEM.match(raw)
        if item:
            flush()
            buffer, after_item = raw[item.end() :], True
            continue
        line = raw.strip()
        wrapped = (
            buffer
            and not _CLOSED.search(buffer.rstrip())
            and (
                raw[:1].isspace()
                or (len(_WORD.findall(buffer)) >= 8 and line[:1].islower())
                or (after_item and _LIST_CONTINUATION.match(line))
            )
        )
        if wrapped:
            buffer += " " + line
        else:
            flush()
            buffer, after_item = line, False
    flush()
    return chunks


def segments(own: str) -> tuple[list[str], bool]:
    """作者文本的句段，以及切分是否有歧义。

    句段在 . ! ? … 处断开，缩写、称谓和小数点里的句点不算；不含
    英文词的片段不算句段。列表引导语（either／see／about 后换行）
    后面跟编号列表时，句子边界有不止一种分析，记为有歧义。
    """
    units: list[str] = []
    for chunk in _chunks(own):
        for pattern in _PROTECTED:
            chunk = pattern.sub(
                lambda m: m.group().replace(".", _HIDDEN_PERIOD), chunk
            )
        units += [
            m.group().strip().replace(_HIDDEN_PERIOD, ".")
            for m in _SEGMENT.finditer(chunk)
            if _WORD.search(m.group())
        ]
    ambiguous = bool(_LIST_INTRO.search(own) and _NUMBERED_ITEM.search(own))
    return units, ambiguous


@dataclass(frozen=True)
class _Words:
    tokens: list[str]  # 展开缩约后的分析词
    contracted: int  # 选择了缩约的位置
    expanded: int  # 选择了不缩约的位置
    excluded: list[str]  # 不知道对应哪种展开、不计入选择的缩约


def _words(own: str) -> _Words:
    view = _EMOTICON.sub(lambda m: " " * len(m.group()), own)
    matches = list(_WORD.finditer(view))
    tokens: list[str] = []
    contracted = expanded = 0
    excluded: list[str] = []
    for match in matches:
        word = match.group().lower()
        if word in _CONTRACTED:
            pieces = _CONTRACTED[word]
            contracted += 1
        elif word == "cannot":
            pieces = ("can", "not")
            expanded += 1
        elif _PRONOUN_SD.fullmatch(word):
            pieces = (word.split("'")[0], "<aux>")
            excluded.append(match.group())
        elif word == "let's":
            pieces = ("let", "us")
            excluded.append(match.group())
        elif word == "ain't":
            pieces = ("<aux>", "not")
            excluded.append(match.group())
        else:
            pieces = (word,)
        tokens.extend(pieces)
    i = 0
    while i + 1 < len(matches):
        a, b = matches[i], matches[i + 1]
        pair = (a.group().lower(), b.group().lower())
        if pair in _EXPANDED and own[a.end() : b.start()].isspace():
            expanded += 1
            i += 2
        else:
            i += 1
    return _Words(tokens, contracted, expanded, excluded)


@dataclass(frozen=True)
class MessageForms:
    counts: np.ndarray  # (20,) 命中次数
    opportunities: np.ndarray  # (20,) 适用机会
    valid: np.ndarray  # (20,) 计数是否可用
    author: AuthorText
    ambiguous_segments: bool
    excluded_contractions: tuple[str, ...]
    word_count: int  # 作者文本中的英文词数，含表情里的字母
    segment_count: int


def extract(text: str) -> MessageForms:
    author = author_text(text)
    own = author.text
    words = _words(own)
    units, ambiguous = segments(own)
    starts = [
        first
        for first in (_WORD.search(u).group() for u in units)
        if first.lower().replace("'s", "") not in _PROPER
    ]
    i_positions = _I.findall(own)
    message = int(bool(own.strip()))
    final_period = bool(_TERMINAL_PERIOD.search(own)) and not (
        _TERMINAL_ELLIPSIS.search(own)
    )
    surface = [
        (int("!" in own), message),
        (int(bool(_EMPHATIC.search(own))), message),
        (int("..." in own or "…" in own), message),
        (int(final_period), message),
        (int("?" in own), message),
        (sum(s[0].islower() for s in starts), len(starts)),
        (i_positions.count("i"), len(i_positions)),
        (words.contracted, words.contracted + words.expanded),
        (int(bool(_LAUGH.search(own))), message),
        (int(bool(_EMOTICON.search(own))), message),
    ]
    counts = [sum(t in lexicon for t in words.tokens) for lexicon in _LEXICA]
    counts += [c for c, _ in surface]
    opportunities = [len(words.tokens)] * len(_LEXICA)
    opportunities += [n for _, n in surface]
    valid = np.full(len(FORMS), author.usable)
    if ambiguous:
        valid[_LOWERCASE_STARTS] = False
    return MessageForms(
        np.array(counts, dtype=float),
        np.array(opportunities, dtype=float),
        valid,
        author,
        ambiguous,
        tuple(words.excluded),
        len(_WORD.findall(own)),
        len(units),
    )


@dataclass(frozen=True)
class FormMatrix:
    """全部消息的 20 项，行与输入文本一一对应。"""

    counts: np.ndarray  # (n, 20)
    opportunities: np.ndarray  # (n, 20)
    count_valid: np.ndarray  # (n, 20)

    @property
    def value_valid(self) -> np.ndarray:
        return self.count_valid & (self.opportunities > 0)

    @property
    def values(self) -> np.ndarray:
        """c / n；计数不可用或没有机会时为 NaN。"""
        values = np.full(self.counts.shape, np.nan)
        np.divide(
            self.counts, self.opportunities, out=values, where=self.value_valid
        )
        return values


def matrix(records: Iterable[MessageForms]) -> FormMatrix:
    records = list(records)
    return FormMatrix(
        np.stack([r.counts for r in records]),
        np.stack([r.opportunities for r in records]),
        np.stack([r.valid for r in records]),
    )
