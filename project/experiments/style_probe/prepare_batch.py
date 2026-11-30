"""Prepare deterministic development probes and a stratified human-message sample."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "project/data/style-probes"


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    original = json.loads((DATA / "stance-content-001.json").read_text())
    probes = [{
        "probe_id": original["probe_id"], "family": "stance", "target": "certainty strength",
        "review_status": "basic_requirements_accepted", "origin": "project_constructed",
        "texts": {t["id"]: t["text"] for t in original["texts"]},
        "caution": "Changes epistemic commitment intentionally, not fully synonymous.",
    }]
    examples = [
        ("stance-002", "stance", "tentative vs certain", "Maybe we should support France.", "Certainly we should support France.", "Maybe we should support Germany."),
        ("contraction-001", "orthography", "contraction choice", "I don't think France will help.", "I do not think France will help.", "I don't think Germany will help."),
        ("lowercase-001", "orthography", "lowercase i and start", "i think France can help.", "I think France can help.", "i think Germany can help."),
        ("exclamation-001", "orthography", "exclamation use", "Please support France!", "Please support France.", "Please support Germany!"),
        ("ellipsis-001", "orthography", "ellipsis use", "I think we should support France...", "I think we should support France.", "I think we should support Germany..."),
        ("please-001", "interaction", "please marker", "Please support France.", "Support France.", "Please support Germany."),
        ("request-001", "syntax", "request formulation", "Could you support France?", "Please support France.", "Could you support Germany?"),
        ("dative-001", "syntax", "double object vs prepositional dative", "France gave Germany a plan.", "France gave a plan to Germany.", "France gave Italy a plan."),
        ("lexical-001", "lexical", "help vs assist", "We need to help France.", "We need to assist France.", "We need to help Germany."),
        ("negation-001", "lexical", "implicit vs explicit negation", "France's proposal is unacceptable.", "France's proposal is not acceptable.", "Germany's proposal is unacceptable."),
        ("laughter-001", "interaction", "laughter marker", "lol, I agree with France.", "I agree with France.", "lol, I agree with Germany."),
        ("conditional-order-001", "syntax", "conditional clause position", "If France agrees, we can proceed.", "We can proceed if France agrees.", "If Germany agrees, we can proceed."),
        ("emoticon-001", "interaction", "emoticon use", "I agree with France :).", "I agree with France.", "I agree with Germany :)."),
        ("question-mark-001", "orthography", "question-mark use", "Could you support France?", "Could you support France.", "Could you support Germany?"),
        ("discourse-001", "interaction", "initial discourse marker", "Well, I agree with France.", "I agree with France.", "Well, I agree with Germany."),
    ]
    for pid, family, target, anchor, style, content in examples:
        probes.append({
            "probe_id": pid, "family": family, "target": target,
            "review_status": "unreviewed_development_example", "origin": "project_constructed",
            "texts": {"A": anchor, "B": style, "C": content},
            "caution": "Development diagnostic, not independent gold data; lexical/register and pragmatic contrasts require review.",
        })
    (DATA / "development-triplets.json").write_text(json.dumps(probes, ensure_ascii=False, indent=2) + "\n")
    messages, hashes = [], {}
    for split in ("train", "validation", "test"):
        path = ROOT / f"datasets/diplomacy/{split}.jsonl"
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            for i, text in enumerate(row["messages"]):
                messages.append({
                    "message_id": f"g{row['game_id']}-m{row['absolute_message_index'][i]}",
                    "game_id": row["game_id"], "amindex": row["absolute_message_index"][i],
                    "sender": row["speakers"][i], "recipient": row["receivers"][i],
                    "year": row["years"][i], "season": row["seasons"][i],
                    "text": text, "n_whitespace_tokens": len(text.split()), "source_split": split,
                    "origin": "published_human_diplomacy_message", "style_ground_truth": None,
                })
    rng = random.Random(20261130)
    selected = []
    for game in sorted({m["game_id"] for m in messages}):
        pool = sorted([m for m in messages if m["game_id"] == game], key=lambda m: m["amindex"])
        chosen = []
        for label, predicate in (
            ("short", lambda n: n <= 7),
            ("medium", lambda n: 8 <= n <= 20),
            ("long", lambda n: n > 20),
        ):
            candidates = [m for m in pool if predicate(m["n_whitespace_tokens"])]
            if candidates:
                sample = dict(rng.choice(candidates), selection_stratum=label)
                chosen.append(sample)
        used = {m["message_id"] for m in chosen}
        for sample in rng.sample([m for m in pool if m["message_id"] not in used], 5 - len(chosen)):
            chosen.append(dict(sample, selection_stratum="additional_random"))
        selected.extend(sorted(chosen, key=lambda m: m["amindex"]))
    assert len(selected) == 60 and len({m["message_id"] for m in selected}) == 60
    (DATA / "human-message-sample.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in selected)
    )
    (DATA / "batch_manifest.json").write_text(json.dumps({
        "sampling_seed": 20261130, "development_triplets": len(probes),
        "constructed_text_rows": len(probes) * 3, "human_message_rows": len(selected),
        "sampling": "Five per game: one <=7, one 8-20, one >20 whitespace tokens, then two random remaining messages.",
        "source_sha256": hashes,
        "limitations": ["Previously explored corpus; not an untouched holdout.",
                        "Length-stratified sample is not population-proportional.",
                        "Only the original probe requirements were explicitly reviewed; extra probes are development examples."],
    }, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {len(probes)} development triples and {len(selected)} human messages.")


if __name__ == "__main__":
    main()
