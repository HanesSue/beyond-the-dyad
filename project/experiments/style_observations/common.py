"""Shared paths, source parsing and auditable definitions; no ML dependency."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "project/data/style-observations/v1"
CACHE = ROOT / ".cache/style-probe/observations-v1"
CODE = Path(__file__).parent
SEASON = {"Spring": 0, "Fall": 1, "Winter": 2}
METHODS = ("cisr", "styledistance")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def readlines(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def lines(path, values):
    with Path(path).open("w") as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def source_records():
    rows, labels, sources = [], [], {}
    for split in ("train", "validation", "test"):
        path = ROOT / f"datasets/diplomacy/{split}.jsonl"
        sources[str(path.relative_to(ROOT))] = sha(path)
        for ln, d in enumerate(readlines(path), 1):
            n = len(d["messages"])
            fields = ["speakers", "receivers", "absolute_message_index", "relative_message_index", "years", "seasons",
                      "game_score", "game_score_delta", "sender_labels", "receiver_labels"]
            assert all(len(d[k]) == n for k in fields)
            for i, text in enumerate(d["messages"]):
                gid, am = int(d["game_id"]), int(d["absolute_message_index"][i])
                rid = f"g{gid}-m{am}"
                sender, recipient = d["speakers"][i], d["receivers"][i]
                rows.append({"record_id": rid, "game_id": gid, "amindex": am,
                    "sender": sender, "recipient": recipient, "sender_id": f"g{gid}:{sender}",
                    "recipient_id": f"g{gid}:{recipient}",
                    "dyad_id": f"g{gid}:" + ":".join(sorted([sender, recipient])),
                    "relative_message_index": int(d["relative_message_index"][i]),
                    "year": int(d["years"][i]), "season": d["seasons"][i],
                    "text": text, "text_sha256": text_sha(text), "n_words": len(text.split()),
                    "game_score": d["game_score"][i], "game_score_delta": d["game_score_delta"][i],
                    "source_split": split, "source_line_1based": ln, "source_item_0based": i})
                labels.append({"record_id": rid, "sender_intention_raw": d["sender_labels"][i],
                    "receiver_perception_raw": d["receiver_labels"][i],
                    "usage": "Observed annotation, excluded from default model inputs; NOANNOTATION is not a boolean"})
    rows.sort(key=lambda r: (r["game_id"], r["amindex"]))
    assert len(rows) == len({r["record_id"] for r in rows})
    assert len({(r["game_id"], r["amindex"]) for r in rows}) == len(rows)
    labels.sort(key=lambda r: (int(r["record_id"].split("-")[0][1:]), int(r["record_id"].split("-m")[1])))
    counts = Counter((r["game_id"], r["text_sha256"]) for r in rows)
    for i, r in enumerate(rows):
        r["row_index"] = i
        r["same_text_messages_in_game_audit_only"] = counts[(r["game_id"], r["text_sha256"])]
        r["quality_flags"] = {
            "empty_text": not r["text"].strip(), "short_le_7_whitespace_words": r["n_words"] <= 7,
            "contains_quote_character": bool(re.search(r'["“”>]', r["text"])),
            "contains_country_name": bool(re.search(r"\b(?:austria|england|france|germany|italy|russia|turkey)\b", r["text"], re.I)),
            "contains_explicit_unit_order": bool(re.search(r"\b[AF]\s+[A-Z]{3}\s*[-–>]\s*[A-Z]{3}\b", r["text"]))}
    return rows, labels, sources


def evidence_frame(fid):
    if fid in {"F01", "F02", "F03", "F04", "F05", "F06", "F11"}:
        return "contraction_expanded_lexical_text"
    if fid in {"F12", "F17"}:
        return "apostrophe_normalized_text"
    return "rule_sentence_units"


def missing_reason(fid):
    if fid == "F07": return "no_rule_detected_request_candidate"
    if fid == "F12": return "no_rule_detected_contraction_opportunity"
    if fid == "F17": return "no_first_person_I_opportunity"
    if fid == "F16": return "no_eligible_sentence_start"
    if evidence_frame(fid) == "contraction_expanded_lexical_text": return "no_analysis_word"
    return "no_sentence_unit"
