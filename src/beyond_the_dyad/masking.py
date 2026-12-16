"""把游戏内容替换成类别标记，再测量风格。

六类内容，按下面的顺序替换，长模式先于短模式：

- ``<ORDER>``：部队指令，如 ``A PAR - BUR``、``F NTH C A LON - NWY``、
  ``Mun-Ruh``；
- ``<SEASON>``：季节及其缩写，如 ``Spring``、``F1901``、``S02``；
- ``<LOC>``：省份与海域的全名、别名和三字母代码；
- ``<POW>``：七个国家的名称、形容词、复数和缩写；
- ``<GAME>``：army、fleet、support、convoy、supply center 及其
  屈折形式；
- ``<NUM>``：数字和年份。

和英文单词同形的代码（war、con、par 等）只在全大写、不在句首的
首字母大写，或紧挨指令语法（部队字母、``-``、``->``）时替换。
``fall`` 只在首字母大写且不在句首、或前后是 this／next／last
等时间词或年份时替换。

标记只用 ``<`` ``>`` 和大写字母，计入消息长度，但不会被
``features`` 的任何词表或规则命中。``tests/test_masking.py`` 列出
规则的例子，并锁定全语料结果。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

CATEGORIES = ("ORDER", "SEASON", "LOC", "POW", "GAME", "NUM")

# 标准地图的 75 个省份与海域：代码 → 全名和常见别名
PROVINCES: dict[str, tuple[str, ...]] = {
    "ADR": ("Adriatic Sea", "Adriatic"),
    "AEG": ("Aegean Sea", "Aegean"),
    "ALB": ("Albania",),
    "ANK": ("Ankara",),
    "APU": ("Apulia",),
    "ARM": ("Armenia",),
    "BAL": ("Baltic Sea", "Baltic"),
    "BAR": ("Barents Sea", "Barents"),
    "BEL": ("Belgium",),
    "BER": ("Berlin",),
    "BLA": ("Black Sea",),
    "BOH": ("Bohemia",),
    "BOT": ("Gulf of Bothnia", "Bothnia", "GoB"),
    "BRE": ("Brest",),
    "BUD": ("Budapest",),
    "BUL": ("Bulgaria",),
    "BUR": ("Burgundy",),
    "CLY": ("Clyde",),
    "CON": ("Constantinople", "Const"),
    "DEN": ("Denmark",),
    "EAS": ("Eastern Mediterranean", "Eastern Med", "East Med", "EMed"),
    "EDI": ("Edinburgh",),
    "ENG": ("English Channel",),
    "FIN": ("Finland",),
    "GAL": ("Galicia",),
    "GAS": ("Gascony",),
    "GRE": ("Greece",),
    "HEL": (
        "Helgoland Bight",
        "Heligoland Bight",
        "Helgoland",
        "Heligoland",
    ),
    "HOL": ("Holland",),
    "ION": ("Ionian Sea", "Ionian"),
    "IRI": ("Irish Sea",),
    "KIE": ("Kiel",),
    "LON": ("London",),
    "LVN": ("Livonia", "Lvn"),
    "LVP": ("Liverpool", "Lpl"),
    "LYO": ("Gulf of Lyons", "Gulf of Lyon", "GoL", "Lyon", "Lyons"),
    "MAO": ("Mid-Atlantic Ocean", "Mid Atlantic Ocean", "Mid-Atlantic"),
    "MAR": ("Marseilles", "Marseille"),
    "MOS": ("Moscow",),
    "MUN": ("Munich",),
    "NAF": ("North Africa",),
    "NAO": ("North Atlantic Ocean", "North Atlantic", "NAt"),
    "NAP": ("Naples",),
    "NTH": ("North Sea",),
    "NWG": ("Norwegian Sea", "Nrg"),
    "NWY": ("Norway", "Nor"),
    "PAR": ("Paris",),
    "PIC": ("Picardy",),
    "PIE": ("Piedmont",),
    "POR": ("Portugal",),
    "PRU": ("Prussia",),
    "ROM": ("Rome",),
    "RUH": ("Ruhr",),
    "RUM": ("Rumania", "Romania"),
    "SER": ("Serbia",),
    "SEV": ("Sevastopol", "Sevastapol", "Sebastopol"),
    "SIL": ("Silesia",),
    "SKA": ("Skagerrak", "Skagerak"),
    "SMY": ("Smyrna",),
    "SPA": ("Spain",),
    "STP": ("St. Petersburg", "St Petersburg", "Saint Petersburg"),
    "SWE": ("Sweden",),
    "SYR": ("Syria",),
    "TRI": ("Trieste",),
    "TUN": ("Tunis", "Tunisia"),
    "TUS": ("Tuscany",),
    "TYR": ("Tyrolia", "Tyrol", "Tyl"),
    "TYS": ("Tyrrhenian Sea", "Tyrrhenian", "Tyn"),
    "UKR": ("Ukraine",),
    "VEN": ("Venice",),
    "VIE": ("Vienna",),
    "WAL": ("Wales",),
    "WAR": ("Warsaw",),
    "WES": ("Western Mediterranean", "Western Med", "West Med", "WMed"),
    "YOR": ("Yorkshire", "York"),
}
# 小写时是常见英文单词的代码和别名，只在有格式或指令语法证据时替换
AMBIGUOUS = {
    "arm",
    "bar",
    "bla",
    "bot",
    "bud",
    "bul",
    "bur",
    "con",
    "den",
    "fin",
    "gal",
    "gas",
    "ion",
    "mar",
    "nap",
    "nor",
    "pic",
    "pie",
    "por",
    "rom",
    "rum",
    "spa",
    "tri",
    "tun",
    "vie",
    "war",
}

POWERS = (
    "Austria-Hungary",
    "Austro-Hungarian",
    "Austria",
    "Austrians",
    "Austrian",
    "England",
    "English",
    "Englishman",
    "Britain",
    "British",
    "Brits",
    "France",
    "French",
    "Frenchman",
    "Germany",
    "Germans",
    "German",
    "Italy",
    "Italians",
    "Italian",
    "Russia",
    "Russians",
    "Russian",
    "Turkey",
    "Turks",
    "Turkish",
    "Ottomans",
    "Ottoman",
    "Aus",
    "Eng",
    "Fra",
    "Ger",
    "Ita",
    "Rus",
    "Tur",
)
# 只在全大写时是国家缩写
POWERS_UPPER = ("A-H", "AH", "AUS", "ENG", "FRA", "GER", "ITA", "RUS", "TUR")

GAME_TERMS = (
    r"supply\s+cent(?:er|re)s?",
    r"armies",
    r"army",
    r"fleets?",
    r"support(?:s|ed|ing)?",
    r"convoy(?:s|ed|ing)?",
    r"SCs?",
)


def _alternation(items: Iterable[str], escape: bool = True) -> str:
    items = sorted(set(items), key=len, reverse=True)
    return "|".join(
        re.escape(x).replace(r"\ ", r"\s+") if escape else x for x in items
    )


_CODES = _alternation(PROVINCES)
_NAMES = _alternation(n for names in PROVINCES.values() for n in names)
# 海岸后缀（STP/NC、Spa(sc)）随省份一起替换
_COAST = r"(?:\s*(?:/|\()\s*(?:nc|sc|ec|wc|n\.c\.|s\.c\.)\s*\)?)?"
_PROVINCE = rf"(?:{_NAMES}|{_CODES}){_COAST}"
_UNIT = r"(?:(?:army|fleet|A|F)\s+)"
_ARROW = r"(?:-+>|→|—|–|-|>)"
_ORDER = re.compile(
    rf"(?<![\w<])(?:"
    # 带支援或护航：A MUN S A BER - SIL，F NTH C A LON - NWY
    rf"{_UNIT}?{_PROVINCE}\s+(?:S|C|supports?|convoys?)\s+"
    rf"{_UNIT}?{_PROVINCE}(?:\s*{_ARROW}\s*{_PROVINCE})?"
    # 带部队字母的移动或驻守：A PAR - BUR，A Par to Bur，A PAR H
    rf"|{_UNIT}{_PROVINCE}(?:\s*(?:{_ARROW}|to)\s*{_PROVINCE})+"
    rf"|{_UNIT}{_PROVINCE}\s+(?:H|holds?)\b"
    # 不带部队字母的移动：Mun-Ruh，Par -> Bur
    rf"|{_PROVINCE}(?:\s*{_ARROW}\s*{_PROVINCE})+"
    rf")(?![\w>])",
    re.I,
)

_SEASON_WORDS = re.compile(
    r"(?<![\w<])(?:spring|autumn|winter)s?(?![\w>])", re.I
)
_SEASON_CODES = re.compile(
    r"(?<![\w<])(?:[SFW](?:19)?\d{2}|(?:spring|fall|autumn|winter)\s*'\d{2})"
    r"(?![\w>])",
    re.I,
)
_FALL = re.compile(r"(?<![\w<])fall(?![\w>])", re.I)
_FALL_CONTEXT_BEFORE = re.compile(
    r"(?:this|next|last|in|by|until|till|before|after|from|during|for)"
    r"\s+$",
    re.I,
)
_FALL_CONTEXT_AFTER = re.compile(r"\s*(?:'?\d{2,4}|<NUM>)")

_NAME_PATTERN = re.compile(rf"(?<![\w<])(?:{_NAMES})(?![\w>]){_COAST}", re.I)
_CODE_PATTERN = re.compile(rf"(?<![\w<])(?:{_CODES})(?![\w>]){_COAST}", re.I)
_POWER_PATTERN = re.compile(
    rf"(?<![\w<])(?:{_alternation(POWERS)})(?![\w>])", re.I
)
_POWER_UPPER_PATTERN = re.compile(
    rf"(?<![\w<])(?:{_alternation(POWERS_UPPER)})(?![\w>])"
)
_GAME_PATTERN = re.compile(
    rf"(?<![\w<])(?:{_alternation(GAME_TERMS, escape=False)})(?![\w>])",
    re.I,
)
_NUMBER = re.compile(
    r"(?<![\w<])\d+(?:[.,:]\d+)*(?:st|nd|rd|th|s)?(?![\w>)(])", re.I
)
_SENTENCE_START = re.compile(r"(?:^\s*|[.!?\n]\s*|^\s*[\"'(]\s*)$")
_ORDER_SYNTAX = re.compile(r"(?:-+>?|→)\s*$")
_ORDER_SYNTAX_AFTER = re.compile(r"\s*(?:-|→|>)")


@dataclass(frozen=True)
class Masked:
    text: str
    counts: dict[str, int]


def _sentence_initial(text: str, start: int) -> bool:
    return bool(_SENTENCE_START.search(text[:start]))


def _formatted(text: str, match: re.Match) -> bool:
    """全大写，或首字母大写且不在句首。"""
    word = match.group()
    if word.isupper():
        return True
    return word[:1].isupper() and not _sentence_initial(text, match.start())


def _near_order_syntax(text: str, match: re.Match) -> bool:
    return bool(
        _ORDER_SYNTAX.search(text[: match.start()])
        or _ORDER_SYNTAX_AFTER.match(text, match.end())
    )


def _code_is_province(text: str, match: re.Match) -> bool:
    if match.group().lower() not in AMBIGUOUS:
        return True
    return _formatted(text, match) or _near_order_syntax(text, match)


def _fall_is_season(text: str, match: re.Match) -> bool:
    if _FALL_CONTEXT_BEFORE.search(text[: match.start()]):
        return True
    if _FALL_CONTEXT_AFTER.match(text, match.end()):
        return True
    return match.group()[0].isupper() and not _sentence_initial(
        text, match.start()
    )


def _name_is_province(text: str, match: re.Match) -> bool:
    word = match.group()
    if word.lower() in AMBIGUOUS or word.lower() in {"york", "tyl", "nat"}:
        return _formatted(text, match) or _near_order_syntax(text, match)
    return True


# (类别, 模式, 是否替换的判断)；顺序即替换顺序
_RULES = (
    ("ORDER", _ORDER, None),
    ("SEASON", _SEASON_CODES, None),
    ("SEASON", _SEASON_WORDS, None),
    ("SEASON", _FALL, _fall_is_season),
    ("LOC", _NAME_PATTERN, _name_is_province),
    ("POW", _POWER_UPPER_PATTERN, None),
    ("POW", _POWER_PATTERN, None),
    ("LOC", _CODE_PATTERN, _code_is_province),
    ("GAME", _GAME_PATTERN, None),
    ("NUM", _NUMBER, None),
)


def mask(text: str) -> Masked:
    """返回替换后的文本和各类别的替换次数。"""
    counts = dict.fromkeys(CATEGORIES, 0)
    for category, pattern, keep in _RULES:
        token = f"<{category}>"

        def replace(match, category=category, keep=keep, token=token):
            if keep is not None and not keep(match.string, match):
                return match.group()
            counts[category] += 1
            return token

        text = pattern.sub(replace, text)
    return Masked(text, counts)


def mask_many(texts: Iterable[str]) -> tuple[list[str], pd.DataFrame]:
    """逐条替换，返回 (替换后的文本, 各类别替换次数的表)。"""
    results = [mask(t) for t in texts]
    counts = pd.DataFrame(
        [r.counts for r in results], columns=list(CATEGORIES)
    )
    return [r.text for r in results], counts
