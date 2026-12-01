"""Select a structurally supported short/long-message pilot, before style scoring."""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"project/data/style-reliability/pilot-001"


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    DATA.mkdir(parents=True,exist_ok=True)
    records=[];sources={}
    for split in ("train","validation","test"):
        path=ROOT/f"datasets/diplomacy/{split}.jsonl";sources[str(path.relative_to(ROOT))]=sha(path)
        for line_no,line in enumerate(path.read_text().splitlines(),1):
            d=json.loads(line)
            for i,text in enumerate(d["messages"]):
                records.append({"record_id":f"g{d['game_id']}-m{d['absolute_message_index'][i]}",
                    "game_id":int(d["game_id"]),"amindex":int(d["absolute_message_index"][i]),
                    "sender":d["speakers"][i],"recipient":d["receivers"][i],
                    "year":int(d["years"][i]),"season":d["seasons"][i],
                    "text":text,"n_words":len(text.split()),
                    "source_split":split,"source_line_1based":line_no,"source_item_0based":i})
    games=defaultdict(list)
    for row in records:games[row["game_id"]].append(row)
    inventory=[]
    for game,rows in sorted(games.items()):
        sizes=Counter((r["sender"],r["recipient"],r["year"],r["season"]) for r in rows)
        inventory.append({"game_id":game,"messages":len(rows),"median_words":statistics.median(r["n_words"] for r in rows),
                          "directed_phase_cells":len(sizes),
                          "cells_ge_5":sum(n>=5 for n in sizes.values()),
                          "cells_ge_10":sum(n>=10 for n in sizes.values()),
                          "cells_ge_20":sum(n>=20 for n in sizes.values())})
    supported=[g for g in inventory if g["cells_ge_20"]>=10]
    short=min(supported,key=lambda g:(g["median_words"],g["game_id"]))
    long=min(supported,key=lambda g:(-g["median_words"],g["game_id"]))
    selected=sorted({short["game_id"],long["game_id"]})
    assert len(selected)==2
    rows=sorted((r for r in records if r["game_id"] in selected),key=lambda r:(r["game_id"],r["amindex"]))
    assert len({r["record_id"] for r in rows})==len(rows)
    (DATA/"records.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    cells=defaultdict(list);streams=defaultdict(list)
    for r in rows:
        cells[(r["game_id"],r["sender"],r["recipient"],r["year"],r["season"])].append(r)
        streams[(r["game_id"],r["sender"],r["recipient"])].append(r)
    cell_records=[]
    for key,cell in sorted(cells.items()):
        g,s,r,y,season=key
        cell_records.append({"cell_id":f"g{g}:{s}>{r}:{y}-{season}","game_id":g,"sender":s,"recipient":r,
                             "year":y,"season":season,"record_ids":[x["record_id"] for x in cell],
                             "amindices":[x["amindex"] for x in cell],"n_messages":len(cell)})
    (DATA/"phase_cells.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in cell_records))
    stream_records=[{"stream_id":f"g{g}:{s}>{r}","game_id":g,"sender":s,"recipient":r,
                     "record_ids":[x["record_id"] for x in seq],"amindices":[x["amindex"] for x in seq],
                     "outgoing_view":{"owner":s,"partner":r},"incoming_view":{"owner":r,"source":s}}
                    for (g,s,r),seq in sorted(streams.items())]
    (DATA/"streams.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in stream_records))
    (DATA/"corpus_inventory.json").write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+"\n")
    protocol={"pilot_id":"style-reliability-001","recorded_on":"2026-12-01",
        "methods":["baseline_v1","cisr","styledistance"],
        "purpose":"Measurement support, split consistency, temporal heterogeneity and observed nuisance association; not cognitive adaptation or causal influence.",
        "selection_rule":"Among games with >=10 directed sender-recipient-year-season cells containing >=20 messages, select minimum and maximum median message length; ties choose lower game_id. Uses metadata only, before style analysis.",
        "selected_games":selected,"block_sizes":[1,5,10,20],"max_balanced_partitions":30,"seed":20261201,
        "cell":"Fixed game,sender,recipient,year,season; preserve full streams separately.",
        "measurement_block":"First k messages of each eligible cell. Never merge senders, recipients or phases. Available only after its last included amindex.",
        "cohorts":"Report all eligible cells per k and common cell cohorts with >=5, >=10, >=20 messages; do not attribute different-support comparisons solely to sample size.",
        "splits":"Balanced random halves; enumerate all 10 partitions for k=5, sample up to 30 unique orientation-canonical partitions for k=10/20. Repeats are not independent observations.",
        "baseline":"Pool feature counts and opportunities. No opportunity remains missing. Record zero-hit blocks separately; low differences at all-zero features do not establish useful reliability.",
        "embedding":"Equal-message mean of stored unit vectors, normalized for cosine. Save resultant norm; it is not certainty. Compare raw and pilot-mean-centered block centroids as a geometry sensitivity check, not a validated new style representation.",
        "reference":"For each block choose a different sender's eligible cell in the same game/year/season with closest absolute difference in log mean message words, ties by cell_id. No style/embedding-based matching. Compare split half A to equal-sized half B in this reference.",
        "time_check":"First half versus last half of the same block separately from random halves; larger ordered distance is not automatically measurement error or learning.",
        "nuisance_probe":"Descriptive in-sample linear variance decomposition for game-specific sender, recipient, phase, log length, and transparent task-word proxies. Incremental explained variance is neither a causal effect nor an instruction to regress it away.",
        "content_proxies":["country_name","support_word","attack_defend_word","explicit_unit_order"],
        "limits":"Two selected high-coverage games, previously explored corpus. Report per game and equal-game macros; no population accuracy, p-values or causal claims. Adjacent messages and nested blocks are dependent.",
        "large_artifacts":"Store regenerable message vectors and full extraction details in existing ignored .cache/style-probe/reliability-001; keep sample, counts, configurations, summaries, row-level diagnostics and hashes in project."}
    (DATA/"protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+"\n")
    manifest={"prepared_on":"2026-12-01","selected_games":selected,"messages":len(rows),
              "directed_streams":len(stream_records),"phase_cells":len(cell_records),
              "source_sha256":sources,"code_sha256":sha(Path(__file__)),
              "artifact_sha256":{p.name:sha(p) for p in DATA.iterdir() if p.is_file() and p.name!="selection_manifest.json"}}
    (DATA/"selection_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({**{k:v for k,v in manifest.items() if k not in {"source_sha256","artifact_sha256","code_sha256"}},
                      "selected_metadata":[g for g in inventory if g["game_id"] in selected]},ensure_ascii=False,indent=2))


if __name__=="__main__":main()
