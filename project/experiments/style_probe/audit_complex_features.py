"""Audit frozen F07/F12/F18 outputs in one batch; preserve v0 rules and vectors."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from baseline_features import EXPANDED, extract

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "project/results/style_probe_v0/complex_feature_audit_001.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    sample_path = ROOT / "project/data/style-probes/human-message-sample.jsonl"
    details_path = ROOT / "project/results/style_probe_v0/baseline_details.jsonl"
    sample = {r["message_id"]: r for r in
              (json.loads(line) for line in sample_path.read_text().splitlines())}
    details = {r["record_id"]: r for r in
               (json.loads(line) for line in details_path.read_text().splitlines())}
    assert len(sample) == 60
    rows = []
    for mid, raw in sample.items():
        record = details[mid]
        rows.append({"message_id": mid, "text": raw["text"],
                     "features": {fid: record["features"][fid] for fid in ("F07", "F12", "F18")}})
    summary = {}
    for fid in ("F07", "F12", "F18"):
        fs = [r["features"][fid] for r in rows]
        summary[fid] = {"messages": len(fs), "valid_messages": sum(f["valid"] for f in fs),
                        "messages_with_hit": sum(f["count"] > 0 for f in fs),
                        "total_count": sum(f["count"] for f in fs),
                        "total_opportunity": sum(f["opportunity"] for f in fs)}
    flags = []
    ambiguity = []
    for row in rows:
        mid, text = row["message_id"], row["text"]
        normalized = text.replace("’", "'")
        for sentence in details[mid]["sentences"]:
            if re.match(r"^\s*do\s+you\b", sentence, re.I):
                flags.append({"message_id": mid, "feature": "F07",
                              "issue": "auxiliary_question_matches_direct_do_rule",
                              "evidence": sentence,
                              "interpretation": "Initial do is an interrogative auxiliary here; the direct-word regex does not establish an imperative or a request."})
        for hit in row["features"]["F12"]["hits"]:
            if (hit["text"].lower() in EXPANDED
                    and " not" not in hit["text"].lower()
                    and re.fullmatch(r"[\s.!?]*", normalized[hit["end"]:])):
                flags.append({"message_id": mid, "feature": "F12",
                              "issue": "affirmative_candidate_at_message_end",
                              "evidence": hit,
                              "interpretation": "A clause-final affirmative contraction is not generally available. Review this denominator opportunity rather than treating the expanded form as a free choice."})
        matches = [{"text": m.group(), "start": m.start(), "end": m.end()}
                   for m in re.finditer(r"\b(?:i|you|he|she|it|we|they|that|there|what|who)['’](?:s|d)\b", text, re.I)]
        if matches:
            ambiguity.append({"message_id": mid, "matches": matches,
                              "interpretation": "Forms excluded by the conservative s/d policy; some may be resolvable in context. Not an estimated number of missed valid opportunities."})
        for m in re.finditer(r"\bassuming\b", text, re.I):
            flags.append({"message_id": mid, "feature": "F18",
                          "issue": "assuming_requires_role_check",
                          "evidence": text[max(0,m.start()-35):min(len(text),m.end()+65)],
                          "interpretation": "Check conditional adjunct versus a verb describing an assumption. Do not add every assuming token to a conditional count."})
    diagnostics = []
    for text in (
        "I have not agreed.", "You are not helping.",
        "You can hold a line with two armies, which you have.",
        "Assuming France agrees, we can proceed.",
        "If France agrees, we can proceed.",
        "I am assuming France agrees.",
    ):
        z = extract(text)
        diagnostics.append({"origin": "assistant_constructed_development_example",
                            "text": text,
                            "features": {fid: z["features"][fid] for fid in ("F12", "F18")}})
    report = {
        "audit_id": "complex-feature-audit-001", "executed_on": "2026-12-01",
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                          (sample_path, details_path, Path(__file__),
                           Path(__file__).with_name("baseline_features.py"))},
        "scope": "Frozen 60-message development sample; F07, F12 and F18 only. No new style coordinates, encoder run or feature-rule edits.",
        "summary": summary,
        "unresolved_s_d_forms": {"messages": len(ambiguity),
                                 "tokens": sum(len(r["matches"]) for r in ambiguity),
                                 "items": ambiguity},
        "flags": flags, "constructed_diagnostics": diagnostics, "records": rows,
        "metrics": None,
        "limitations": ["Flags and linguistic interpretations are assistant audit proposals, not independent human gold labels.",
                        "The length-stratified development sample does not estimate population proportions.",
                        "Raw v0 definitions, prior user labels and neural embeddings remain unchanged."],
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"summary": summary, "flag_count": len(flags),
                      "s_d_messages": len(ambiguity),
                      "s_d_tokens": sum(len(r["matches"]) for r in ambiguity)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
