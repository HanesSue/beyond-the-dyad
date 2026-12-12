"""Enron 邮件语料的读取。

数据是 CMU 发布的 2015 年 5 月 7 日版
（``datasets/enron/enron_mail_20150507.tar.gz``，约 150 名员工的邮箱，
每封邮件一个文件）。``Processor.load()`` 把归档读成去重后的私信表，
第一次运行约需一分钟，结果缓存在 ``.cache/enron/``。整理规则
（``docs/02-data.zh.md`` 第 1 节）：

1. 邮箱所有人（custodian）的地址取其已发送文件夹中最常见的发信
   地址，以及同一姓氏、带中间名缩写的别名（如 ``k..allen``）；别名
   统一换成主地址。发信地址不含所有人姓氏的邮箱（由助理代发）不设
   所有人。
2. 同一封邮件出现在发信人和收信人的邮箱、以及同一邮箱的多个文件
   夹里，按发信人、收信人、时间、主题和正文开头去重。
3. 只保留私信：收信人（To、Cc、Bcc 合计）恰好一人且不是发信人。
4. 删除主题为自动回复（不在办公室）的邮件；正文去掉引用和转发的
   部分（``clean``），只留发信人自己写的文字，去掉后没有文字的邮件
   删除。
5. 只保留双向的关系：B 也给 A 写过（经过前几步保留下来的）
   私信时，A 写给 B 的私信才保留。这样去掉了通讯稿、广告和发给
   通讯组的邮件。
6. 时间统一为 UTC；只保留 1999—2002 年的邮件。

列：``sender``、``recipient``（主地址）、``time``（UTC 时间戳）、
``subject``、``thread``（去掉 Re/Fw 前缀的小写主题）、``text``
（``clean`` 之后的正文）、``custodian_sender``、
``custodian_recipient``。语料的结构由 ``tests/test_enron.py`` 检验。
"""

from __future__ import annotations

import email
import email.policy
import re
import tarfile
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "datasets" / "enron" / "enron_mail_20150507.tar.gz"
CACHE = ROOT / ".cache" / "enron" / "messages.pkl"
FIRST_YEAR, LAST_YEAR = 1999, 2002

_ADDRESS = re.compile(r"[\w.'+\-&]+@[\w\-]+(?:\.[\w\-]+)+")
_PREFIX = re.compile(r"^\s*(?:(?:re|fw|fwd)\s*(?:\[\d+\])?\s*:\s*)+", re.I)
# 自动回复（不在办公室）不是发信人写给收信人的消息
_AUTO = re.compile(r"(?:out of (?:the )?office|auto(?:matic)?[ -]?reply)")

# 引用或转发开始的行：Outlook 的 Original Message 和信头、Lotus Notes
# 的 Forwarded by 和“姓名 on 日期”、单独一行的日期时间，以及免责
# 声明的星号分隔线
_QUOTE = re.compile(
    r"^\s*-+\s*Original Message\s*-+"
    r"|^\s*-+\s*Forwarded by"
    r"|^\s*(?:From|To|Sent|Subject)\s*:\s"
    r"|\bon \d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}"
    r"|^\s*\*{20,}",
    re.I,
)
_DATE_LINE = re.compile(
    r"^\s*\d{1,2}/\d{1,2}/\d{2,4} \d{1,2}:\d{2}(?::\d{2})? ?[AP]M\s*$", re.I
)
# 引用行、附件行和图片占位
_QUOTED_LINE = re.compile(r"^\s*>")
_ATTACHMENT = re.compile(
    r"^\s*(?:<<.*>>|-\s*\S+\.(?:doc|xls|pdf|ppt|txt|zip|rtf|htm|html|"
    r"jpg|gif|wpd|vsd))\s*$",
    re.I,
)
_IMAGE = re.compile(r"\[IMAGE\]|<Embedded [^>]*>", re.I)
WRAP = 55  # 长于此的行被邮件客户端硬折行，与下一行连成一段

# 网址和含数字的词不吞掉末尾的标点，否则句末的句号会随之消失
_URL = re.compile(
    r"(?:https?://|www\.)[^\s<>\"]+?(?=[.,;:!?)\]]*(?:\s|$|[<>\"]))", re.I
)
_NUMBER = re.compile(r"[^\s<>]*\d[^\s<>]*")
_EDGES = re.compile(r"^([(\[\"']*)(.*?)([.,;:!?)\]\"']*)$", re.S)


def addresses(field) -> list[str]:
    """一个信头字段里的全部地址，小写、去重、保持出现顺序。

    含非 ASCII 字符的信头由 ``email`` 读成 ``Header`` 对象，先转成
    字符串。
    """
    if field is None:
        return []
    found = (a.lower().strip(".'") for a in _ADDRESS.findall(str(field)))
    return list(dict.fromkeys(found))


def thread_key(subject: str | None) -> str:
    """去掉 Re/Fw 前缀、小写并合并空白的主题。"""
    return " ".join(_PREFIX.sub("", subject or "").lower().split())


def _unwrap(lines: list[str]) -> str:
    """把被硬折行的长行与下一行连起来，空行仍分段。"""
    out: list[str] = []
    join = False
    for line in lines:
        text = line.strip()
        if join and text:
            out[-1] += " " + text
        else:
            out.append(text)
        join = len(line.rstrip()) >= WRAP
    return "\n".join(out).strip()


def clean(body: str) -> str:
    """发信人自己写的正文：截去第一处引用或转发之后的全部内容。

    截断位置是第一条匹配 ``_QUOTE`` 或单独一行日期时间的行；后者是
    Lotus Notes 的引用信头，上一行是被引用者的姓名，一并截去。引用
    行（``>`` 开头）、附件行和图片占位删除。
    """
    lines = body.replace("\r", "").split("\n")
    cut = len(lines)
    for i, line in enumerate(lines):
        if _QUOTE.search(line):
            cut = i
            break
        if _DATE_LINE.match(line):
            cut = i
            previous = [j for j in range(i) if lines[j].strip()]
            if previous and len(lines[previous[-1]].split()) <= 6:
                cut = previous[-1]
            break
    kept = [
        _IMAGE.sub("", line)
        for line in lines[:cut]
        if not _QUOTED_LINE.match(line) and not _ATTACHMENT.match(line)
    ]
    return _unwrap(kept)


def mask(text: str) -> str:
    """网址、邮件地址和含数字的词换成标记。

    标记只用 ``<`` ``>`` 和大写字母，与 Diplomacy 的遮盖标记一样
    计入长度，但不会被任何特征规则命中。
    """
    text = _URL.sub("<URL>", text)
    text = _ADDRESS.sub("<EMAIL>", text)

    def number(match: re.Match) -> str:
        lead, _, tail = _EDGES.match(match.group()).groups()
        return f"{lead}<NUM>{tail}"

    return _NUMBER.sub(number, text)


def _read_archive(path: Path) -> pd.DataFrame:
    rows = []
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            msg = email.message_from_bytes(
                tar.extractfile(member).read(), policy=email.policy.compat32
            )
            payload = msg.get_payload(decode=True)
            charset = msg.get_content_charset() or "latin-1"
            parts = member.name.split("/")
            rows.append(
                {
                    "user": parts[1],
                    "folder": "/".join(parts[2:-1]),
                    "date": msg["Date"],
                    "sender": (addresses(msg["From"]) or [""])[0],
                    "recipients": tuple(
                        dict.fromkeys(
                            addresses(msg["To"])
                            + addresses(msg["Cc"])
                            + addresses(msg["Bcc"])
                        )
                    ),
                    "subject": str(msg["Subject"] or ""),
                    "body": payload.decode(charset, errors="replace"),
                }
            )
    return pd.DataFrame(rows)


def _surname(user: str) -> str:
    """邮箱目录名（如 ``allen-p``、``mims-thurston-p``）里的姓氏。"""
    return user.rsplit("-", 1)[0].split("-")[0]


def custodian_addresses(raw: pd.DataFrame) -> dict[str, str]:
    """所有人的地址 → 主地址。

    主地址是已发送文件夹中最常见的发信地址，须含所有人的姓氏；
    别名是同一文件夹里含姓氏、发信数至少为主地址 10% 的其他
    ``@enron.com`` 地址中，形如“首字母 + 点 + 姓氏”的那些。
    """
    sent = raw[raw["folder"].str.contains("sent", case=False)]
    alias = {}
    for user, group in sent.groupby("user"):
        surname = _surname(user)
        counts = group["sender"].value_counts()
        named = counts[
            [surname in a.split("@")[0] for a in counts.index]
            & counts.index.str.endswith("@enron.com")
        ]
        if named.empty or named.index[0] != counts.index[0]:
            continue
        primary = named.index[0]
        alias[primary] = primary
        initial = re.compile(rf"^[a-z]\.{{1,2}}{re.escape(surname)}@")
        for address, n in named.iloc[1:].items():
            if initial.match(address) and n >= 0.1 * named.iloc[0]:
                alias[address] = primary
    return alias


def _process(raw: pd.DataFrame) -> pd.DataFrame:
    steps = {"files": len(raw)}
    alias = custodian_addresses(raw)
    raw = raw.assign(
        sender=raw["sender"].map(lambda a: alias.get(a, a)),
        recipients=raw["recipients"].map(
            lambda rs: tuple(dict.fromkeys(alias.get(a, a) for a in rs))
        ),
        time=pd.to_datetime(
            [parsedate_to_datetime(d) for d in raw["date"]], utc=True
        ),
    )
    raw = raw[raw["time"].dt.year.between(FIRST_YEAR, LAST_YEAR)]
    steps["years"] = len(raw)
    key = raw["body"].str.replace(r"\s+", " ", regex=True).str.slice(0, 300)
    raw = raw.assign(key=key).drop_duplicates(
        ["sender", "recipients", "time", "subject", "key"]
    )
    steps["unique"] = len(raw)
    private = raw[raw["recipients"].map(len) == 1]
    private = private.assign(
        recipient=private["recipients"].map(lambda r: r[0])
    )
    private = private[
        (private["recipient"] != private["sender"]) & (private["sender"] != "")
    ]
    steps["private"] = len(private)
    private = private[~private["subject"].map(thread_key).str.match(_AUTO)]
    steps["not_automatic"] = len(private)
    text = private["body"].map(clean)
    private = private.assign(text=text)[text.str.contains(r"[A-Za-z]")]
    steps["with_text"] = len(private)
    pairs = set(zip(private["sender"], private["recipient"], strict=True))
    mutual = [
        (r, s) in pairs
        for s, r in zip(private["sender"], private["recipient"], strict=True)
    ]
    private = private[mutual]
    steps["mutual"] = len(private)
    custodians = set(alias.values())
    out = pd.DataFrame(
        {
            "sender": private["sender"],
            "recipient": private["recipient"],
            "time": private["time"],
            "subject": private["subject"],
            "thread": private["subject"].map(thread_key),
            "text": private["text"],
            "custodian_sender": private["sender"].isin(custodians),
            "custodian_recipient": private["recipient"].isin(custodians),
        }
    )
    out = out.sort_values(["time", "sender", "recipient"], ignore_index=True)
    out.attrs["steps"] = steps
    return out


class Processor:
    """读取 Enron 归档，返回去重后的双向私信表（见模块说明）。

    ``attrs["steps"]`` 记录每一步之后剩下的邮件数。
    """

    def load(self) -> pd.DataFrame:
        if CACHE.exists():
            return pd.read_pickle(CACHE)
        messages = _process(_read_archive(ARCHIVE))
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        messages.to_pickle(CACHE)
        return messages
