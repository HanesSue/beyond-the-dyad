"""Build the full human observation table and searchable feature evidence."""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter, defaultdict

import numpy as np

from common import ROOT, DATA, CACHE, CODE, sha, dump, lines, source_records, evidence_frame, missing_reason, SEASON

sys.path.insert(0, str(ROOT / "project/experiments/style_probe"))
from baseline_features_v1 import extract, FEATURES, VERSION


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    records, annotations, sources = source_records()
    assert len(records) == 17289
    assert len({r["game_id"] for r in records}) == 12
    streams, cells, participants = defaultdict(list), defaultdict(list), defaultdict(lambda: {"sent": [], "received": []})
    pergame = defaultdict(list)
    for r in records:
        streams[(r["game_id"], r["sender"], r["recipient"])].append(r)
        cells[(r["game_id"], r["sender"], r["recipient"], r["year"], r["season"])].append(r)
        participants[r["sender_id"]]["sent"].append(r["record_id"])
        participants[r["recipient_id"]]["received"].append(r["record_id"])
        pergame[r["game_id"]].append(r)
    for g, rows in pergame.items():
        assert [r["amindex"] for r in rows] == list(range(len(rows))), g
        phase = [(r["year"], SEASON[r["season"]]) for r in rows]
        assert phase == sorted(phase), g
    lines(DATA / "messages.jsonl", records)
    lines(DATA / "annotations_not_model_inputs.jsonl", annotations)
    stream_rows = [{"stream_id": f"g{g}:{s}>{p}", "game_id": g, "sender": s, "recipient": p,
        "record_ids": [r["record_id"] for r in rows], "amindices": [r["amindex"] for r in rows],
        "incoming_view": {"owner": p, "source": s}, "outgoing_view": {"owner": s, "partner": p}}
        for (g, s, p), rows in sorted(streams.items())]
    lines(DATA / "streams.jsonl", stream_rows)
    lines(DATA / "phase_cells.jsonl", ({"cell_id": f"g{g}:{s}>{p}:{y}-{season}", "game_id": g,
        "sender": s, "recipient": p, "year": y, "season": season,
        "record_ids": [r["record_id"] for r in rows], "amindices": [r["amindex"] for r in rows], "n_messages": len(rows)}
        for (g, s, p, y, season), rows in sorted(cells.items())))
    dump(DATA / "participants.json", {key: {"sent_messages": len(v["sent"]), "received_messages": len(v["received"]),
        "identity_note": "Country-role within one game; real-human identity across games unknown"} for key, v in sorted(participants.items())})
    # Prefix counts are captured BEFORE processing each target. No target or future
    # content, annotations, or globally computed duplicate statistics enter them.
    received, sent = defaultdict(Counter), defaultdict(Counter)
    last_received, last_sent = {}, {}
    history = []
    for r in records:
        g, owner, partner, rid = r["game_id"], r["sender"], r["recipient"], r["record_id"]
        key = (g, owner)
        nr, ns = sum(received[key].values()), sum(sent[key].values())
        history.append({"record_id": rid, "game_id": g, "owner": owner, "target_partner": partner,
            "exclusive_cutoff_amindex": r["amindex"], "n_received_before": nr, "n_sent_before": ns,
            "received_by_source_before": dict(sorted(received[key].items())),
            "sent_by_recipient_before": dict(sorted(sent[key].items())),
            "n_received_from_target_partner_before": received[key][partner],
            "n_received_from_other_partners_before": nr - received[key][partner],
            "last_received_before": last_received.get(key), "last_sent_before": last_sent.get(key)})
        received[(g, partner)][owner] += 1
        sent[key][partner] += 1
        last_received[(g, partner)] = rid
        last_sent[key] = rid
    lines(DATA / "history_index.jsonl", history)
    gids = sorted(pergame)
    dump(DATA / "leave_one_game_out.json", {"rule": "All learned transforms and cognitive parameters fit on training games only",
        "folds": [{"test_game_ids": [g], "train_game_ids": [h for h in gids if h != g]} for g in gids]})
    path = CACHE / "observations.sqlite"
    temporary = CACHE / "observations.building.sqlite"
    if temporary.exists(): temporary.unlink()
    db = sqlite3.connect(temporary)
    db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE messages(record_id TEXT PRIMARY KEY, game_id INTEGER, amindex INTEGER,
          sender TEXT, recipient TEXT, year INTEGER, season TEXT, row_index INTEGER UNIQUE,
          text TEXT, n_words INTEGER, metadata_json TEXT, analysis_json TEXT,
          UNIQUE(game_id, amindex));
        CREATE INDEX inbox ON messages(game_id,recipient,amindex);
        CREATE INDEX outbox ON messages(game_id,sender,amindex);
        CREATE INDEX directional_phase ON messages(game_id,sender,recipient,year,season,amindex);
        CREATE TABLE features(record_id TEXT REFERENCES messages(record_id), feature_id TEXT,
          count INTEGER NOT NULL, opportunity INTEGER NOT NULL, value REAL,
          missing_reason TEXT, evidence_frame TEXT, requires_manual_review INTEGER,
          details_json TEXT, PRIMARY KEY(record_id,feature_id),
          CHECK(count>=0 AND opportunity>=count),
          CHECK((opportunity=0 AND value IS NULL) OR (opportunity>0 AND value IS NOT NULL)));
        CREATE TABLE embedding_status(record_id TEXT REFERENCES messages(record_id),method TEXT,
          row_index INTEGER,tokens_before INTEGER,max_length INTEGER,truncated INTEGER,
          valid INTEGER,reused INTEGER,PRIMARY KEY(record_id,method));
    """)
    counts, opps = np.zeros((len(records), 18), np.int32), np.zeros((len(records), 18), np.int32)
    review = np.zeros((len(records), 18), bool)
    warnings = {}
    for i, r in enumerate(records):
        detail = extract(r["text"])
        analysis = {k: detail[k] for k in ("analysis_words", "n_analysis_words", "sentences", "n_sentences")}
        analysis["lexical_text"] = " ".join(detail["analysis_words"])
        analysis["apostrophe_normalized_text"] = r["text"].replace("’", "'")
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
            r["record_id"], r["game_id"], r["amindex"], r["sender"], r["recipient"], r["year"], r["season"],
            i, r["text"], r["n_words"], json.dumps(r, ensure_ascii=False), json.dumps(analysis, ensure_ascii=False)))
        for j, (fid, _, _) in enumerate(FEATURES):
            f = detail["features"][fid]
            counts[i,j], opps[i,j], review[i,j] = f["count"], f["opportunity"], f["requires_manual_review"]
            db.execute("INSERT INTO features VALUES(?,?,?,?,?,?,?,?,?)", (
                r["record_id"], fid, f["count"], f["opportunity"], f["value"],
                missing_reason(fid) if not f["valid"] else None, evidence_frame(fid), int(f["requires_manual_review"]),
                json.dumps(f, ensure_ascii=False)))
            warnings[fid] = f["note"]
    db.commit()
    assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    db.close()
    temporary.replace(path)
    rates = np.divide(counts, opps, out=np.full(counts.shape, np.nan, np.float32), where=opps>0)
    np.savez_compressed(DATA / "baseline.npz", ids=np.array([r["record_id"] for r in records]),
        features=np.array([f[0] for f in FEATURES]), counts=counts, opportunities=opps,
        rates=rates, valid=opps>0, review_required=review)
    dump(DATA / "feature_schema.json", {"baseline_rule_version": VERSION, "dataset_version": "v1",
        "status": "Auditable automatic measurements; pragmatic/syntactic construct validation remains limited",
        "features": [{"feature_id": fid, "name": name, "group": group, "evidence_frame": evidence_frame(fid),
            "missing_when_zero_opportunity": missing_reason(fid), "note": warnings[fid]} for fid,name,group in FEATURES],
        "evidence": "Offsets refer to their named frame. Sentence markers use sentence-local offsets; they are not raw-original character offsets.",
        "no_confidence": "Counts/opportunities and flags are evidence amounts, not calibrated psychological uncertainty"})
    artifact_names = ["messages.jsonl", "annotations_not_model_inputs.jsonl", "streams.jsonl", "phase_cells.jsonl",
                      "participants.json", "history_index.jsonl", "leave_one_game_out.json", "baseline.npz", "feature_schema.json"]
    dump(DATA / "preparation_manifest.json", {"version": "style-observations-v1", "source_sha256": sources,
        "code_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [CODE/"prepare.py", CODE/"common.py", CODE/"protocol.json",
            ROOT/"project/experiments/style_probe/baseline_features.py", ROOT/"project/experiments/style_probe/baseline_features_v1.py"]},
        "messages": len(records), "games": len(gids), "participants": len(participants),
        "directed_streams": len(stream_rows), "phase_cells": len(cells), "feature_rows": len(records)*18,
        "artifact_sha256": {name: sha(DATA/name) for name in artifact_names},
        "sqlite_path": str(path.relative_to(ROOT)), "sqlite_before_embeddings_sha256": sha(path),
        "sqlite_note": "Embedding status will be added; final hash recorded in release manifest"})
    print(json.dumps({"messages":len(records), "participants":len(participants), "directed_streams":len(stream_rows),
                      "feature_rows":len(records)*18, "phase_cells":len(cells)}, indent=2), flush=True)


if __name__ == "__main__": main()
