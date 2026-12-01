"""Official ConvoKit measurements on frozen shared inputs. No influence fitting."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata as metadata
import json
import os
import platform
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".cache/style-probe/convokit-001"
OUT = ROOT / "project/results/convokit_probe_001"
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
os.environ.setdefault("CONVOKIT_BACKEND", "mem")

import numpy as np
import spacy
from convokit.model import Corpus, Speaker, Utterance
from convokit.convokitConfig import ConvoKitConfig
from convokit.coordination import Coordination
from convokit.coordination.coordinationScore import CoordinationWordCategories
from convokit.politenessStrategies import PolitenessStrategies
from convokit.text_processing.textParser import TextParser


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loadlines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def new_corpus(utterances):
    """Redirect only ConvoKit's config location; never change its measurement code."""
    CACHE.mkdir(parents=True, exist_ok=True)
    config = CACHE / "config.yml"
    if not config.exists():
        config.write_text("default_backend: mem\ndata_directory: unused\nmodel_directory: unused\n")
    with patch("convokit.model.corpus.ConvoKitConfig", lambda: ConvoKitConfig(str(config))):
        return Corpus(utterances=utterances, backend="mem")


def corpus_for(records):
    speakers, utterances = {}, []
    for row in records:
        if "game_id" in row:
            gid = row["game_id"]
            sid = f"g{gid}:{row['sender']}"
            dyad = sorted([row["sender"], row["recipient"]])
            cid = f"g{gid}:" + ":".join(dyad)
            meta = {k: row[k] for k in ("game_id", "sender", "recipient", "amindex", "year", "season")}
            timestamp = row["amindex"]
        else:
            sid = "constructed"
            cid = row["record_id"]
            meta = {"origin": "constructed_diagnostic"}
            timestamp = None
        speakers.setdefault(sid, Speaker(id=sid))
        utterances.append(Utterance(id=row["record_id"], speaker=speakers[sid],
                                    conversation_id=cid, reply_to=None, timestamp=timestamp,
                                    text=row["text"], meta=meta))
    return new_corpus(utterances)


def coordination_unit_check():
    """Four explicitly authored exchanges: article conditional=1, base=1/2."""
    a, p = Speaker(id="synthetic-A"), Speaker(id="synthetic-P")
    utterances = []
    for i, use_article in enumerate([True, True, False, False]):
        tid, rid = f"synthetic-prompt-{i}", f"synthetic-reply-{i}"
        text = "the bridge" if use_article else "bridges"
        utterances.extend([
            Utterance(id=tid, speaker=a, conversation_id=tid, text=text),
            Utterance(id=rid, speaker=p, conversation_id=tid, reply_to=tid, text=text),
        ])
    corpus = new_corpus(utterances)
    model = Coordination(target_thresh=1)
    model.fit_transform(corpus)
    score = corpus.get_speaker(p.id).meta["coord"][a.id]["article"]
    assert abs(score - .5) < 1e-12, score
    return {"kind": "Synthetic algorithm check, not human data", "n_reply_pairs": 4,
            "conditional_probability": 1, "baseline_probability": .5,
            "official_article_coordination": score,
            "real_message_coordination_scores_computed": False}


def main():
    assert metadata.version("convokit") == "5.0.0"
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / "project/data/style-reliability/pilot-001/records.jsonl",
             ROOT / "project/results/style_challenge_001/records.jsonl",
             ROOT / "project/results/style_probe_v0/records.jsonl"]
    sets = [loadlines(p) for p in paths]
    sets[2] = [r for r in sets[2] if r["origin"] == "published_human_diplomacy_message"]
    unique = {}
    for rows in sets:
        for row in rows:
            rid = row["record_id"]
            if rid in unique:
                assert unique[rid]["text"] == row["text"]
            else:
                unique[rid] = row
    records = list(unique.values())
    ids = [r["record_id"] for r in records]
    corpus = corpus_for(records)
    assert all(u.reply_to is None for u in corpus.iter_utterances())
    assert all(corpus.get_utterance(r["record_id"]).text == r["text"] for r in records)
    nlp = spacy.load("en_core_web_sm", disable=["ner"])
    print(f"Parsing {len(records)} unique original texts with official TextParser", flush=True)
    TextParser(spacy_nlp=nlp, verbosity=1000).transform(corpus)
    print("Extracting official API and local politeness features", flush=True)
    for method in ("politeness_api", "politeness_local"):
        PolitenessStrategies(strategy_collection=method,
            strategy_attribute_name=method, marker_attribute_name=method + "_markers").transform(corpus, markers=True)
    coord = Coordination()
    coord.fit(corpus)  # Only official lexical annotation; no fictitious human reply links.
    schema = {
        method: sorted(corpus.get_utterance(ids[0]).meta[method].keys())
        for method in ("politeness_api", "politeness_local")
    }
    schema["coordination_markers"] = list(CoordinationWordCategories)
    matrices = {}
    for method, names in schema.items():
        if method == "coordination_markers":
            matrix = [[int(f in corpus.get_utterance(rid).meta["liwc-categories"]) for f in names] for rid in ids]
        else:
            matrix = [[corpus.get_utterance(rid).meta[method][f] for f in names] for rid in ids]
        matrices[method] = np.array(matrix, dtype=np.uint8)
        assert matrices[method].shape == (len(ids), len(names))
        assert set(np.unique(matrices[method])) <= {0, 1}
        np.savez_compressed(OUT / f"{method}.npz", ids=np.array(ids), features=np.array(names), values=matrices[method])
    with (OUT / "records.jsonl").open("w") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    audit_ids = {r["record_id"] for rows in sets[1:] for r in rows}
    with (OUT / "marker_audit.jsonl").open("w") as f:
        for rid in ids:
            if rid not in audit_ids:
                continue
            utt = corpus.get_utterance(rid)
            row = {"record_id": rid, "text": utt.text,
                   "politeness_api": utt.meta["politeness_api"],
                   "politeness_api_markers": utt.meta["politeness_api_markers"],
                   "politeness_local": utt.meta["politeness_local"],
                   "politeness_local_markers": utt.meta["politeness_local_markers"],
                   "coordination_markers": sorted(utt.meta["liwc-categories"])}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Full parses and markers stay ignored, not in Git's experiment outputs.
    with (CACHE / "parsed_and_markers.jsonl").open("w") as f:
        for utt in corpus.iter_utterances():
            f.write(json.dumps({"record_id": utt.id, "parsed": utt.meta["parsed"],
                "api_markers": utt.meta["politeness_api_markers"],
                "local_markers": utt.meta["politeness_local_markers"]}, ensure_ascii=False) + "\n")
    write(OUT / "feature_schema.json", {"methods": schema,
        "measurement": "Binary presence per utterance, not counts or a calibrated politeness score",
        "aggregation": "Hit messages / number of messages; all-zero vector is observed absence, not missing parser data",
        "zero_texts": [r["record_id"] for r in records if not r["text"].strip()]})
    write(OUT / "coordination_unit_check.json", coordination_unit_check())
    import convokit
    package = Path(convokit.__file__).parent
    source_files = [p for p in package.rglob("*") if p.is_file() and
                    p.suffix in (".py", ".json", ".txt") and "__pycache__" not in str(p)]
    model_path = Path(nlp.path)
    # Fixed extraction products: reruns must not accidentally bind later analysis
    # products into the extraction manifest (which would create stale dependencies).
    outputs = [OUT / name for name in (
        "politeness_api.npz", "politeness_local.npz", "coordination_markers.npz",
        "records.jsonl", "marker_audit.jsonl", "feature_schema.json", "coordination_unit_check.json")]
    manifest = {"run_on": "2026-12-01", "protocol_sha256": sha(Path(__file__).with_name("protocol.json")),
        "python": platform.python_version(), "convokit": metadata.version("convokit"),
        "spacy": spacy.__version__, "parser": metadata.version("en-core-web-sm"),
        "parser_components": nlp.pipe_names, "n_unique_texts": len(records),
        "n_pilot": len(sets[0]), "n_challenge": len(sets[1]), "n_original_human_audit": len(sets[2]),
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in paths + [Path(__file__)]},
        "official_package_source_sha256": {str(p.relative_to(package)): sha(p) for p in source_files},
        "parser_files_sha256": {str(p.relative_to(model_path)): sha(p) for p in model_path.rglob("*") if p.is_file()},
        "output_sha256": {p.name: sha(p) for p in outputs},
        "adapter": "Config location redirected to project cache; official measurement code unmodified. TextParser uses original text; its stored token strings are lowercased by official PolitenessStrategies.",
        "environment": "Selected non-LLM dependencies installed; unused evaluate/sentence-transformers/datasets/ruff intentionally absent. No claim to execute all package modules.",
        "no_training": True, "human_reply_links_invented": False,
        "package_sdist_sha256": "b676b8aa2746abf232fac0cc6b56cbc8bcd37bd502567b43e60481c66cae6696"}
    write(OUT / "extraction_manifest.json", manifest)
    print(json.dumps({"texts": len(records), "dimensions": {k: len(v) for k, v in schema.items()},
                      "synthetic_coordination_check": "passed"}), flush=True)


if __name__ == "__main__":
    main()
