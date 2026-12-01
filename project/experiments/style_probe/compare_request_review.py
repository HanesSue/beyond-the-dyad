"""Compare preserved user judgments with frozen v0 outputs, without rerunning rules."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "project/data/style-review"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    packet_path = DATA / "request-review-001.json"
    annotations_path = DATA / "request-review-001-user-annotations.json"
    baseline_path = ROOT / "project/results/style_probe_v0/baseline_details.jsonl"
    packet = json.loads(packet_path.read_text())
    annotations = json.loads(annotations_path.read_text())
    baseline = {row["record_id"]: row for row in
                (json.loads(line) for line in baseline_path.read_text().splitlines())}
    assert len(packet["items"]) == len(annotations["items"]) == 10
    assert annotations["raw_reply"].split() == [row["raw_label"] for row in annotations["items"]]
    rows = []
    for example, answer in zip(packet["items"], annotations["items"], strict=True):
        mid = example["target"]["message_id"]
        assert example["review_id"] == answer["review_id"] and mid == answer["message_id"]
        recorded = baseline[mid]
        feature = recorded["features"]["F07"]
        user_request = answer["normalized_label"] in {"direct", "indirect"}
        rows.append({
            "review_id": answer["review_id"], "message_id": mid,
            "target_text": example["target"]["text"],
            "user_raw_label": answer["raw_label"],
            "user_label": answer["normalized_label"],
            "user_considers_request": user_request,
            "user_request_spans_supplied": answer["request_spans"] is not None,
            "v0_F07": feature,
            "v0_sentence_units": recorded["sentences"],
            "v0_detection_status": "candidate_detected" if feature["opportunity"] else "no_candidate_extracted",
            "needs_detection_review": user_request and feature["opportunity"] == 0,
            "comparison_scope": "User whole-message judgment versus rule candidate extraction; no_candidate_extracted is not a semantic not_request prediction.",
        })
    report = {
        "batch_id": packet["batch_id"], "compared_on": "2026-12-01",
        "source_sha256": {str(p.relative_to(ROOT)): digest(p)
                          for p in (packet_path, annotations_path, baseline_path, Path(__file__))},
        "method": "Read frozen recorded baseline_details.jsonl; no encoder inference, feature-rule edits or rule rerun.",
        "counts": {
            "user_labels": dict(Counter(row["user_label"] for row in rows)),
            "v0_messages_with_candidate": sum(bool(row["v0_F07"]["opportunity"]) for row in rows),
            "user_request_messages_with_v0_candidate": [row["review_id"] for row in rows if row["user_considers_request"] and row["v0_F07"]["opportunity"]],
            "user_request_messages_without_v0_candidate": [row["review_id"] for row in rows if row["needs_detection_review"]],
        },
        "unresolved": [
            "Directness of expressed action intent versus directness of linguistic form: review R01, R03 and R07.",
            "Scope of requests versus suggestions, joint proposals and plan confirmations: review R04, R05, R06 and R09 as needed.",
            "Message-level answers do not determine request-unit counts or a final F07 denominator; R01 contains multiple relevant clauses.",
        ],
        "metrics": None,
        "metrics_note": "No accuracy, precision, recall or F1: labels are not adjudicated, units differ, no user spans/counts were supplied, and selection is purposive development sampling.",
        "items": rows,
    }
    (DATA / "request-review-001-comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
