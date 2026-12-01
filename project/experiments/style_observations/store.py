"""Read-only observation interface. No cognitive updating, fitted transform or LLM."""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict

import numpy as np

from common import ROOT, DATA, CACHE, readlines, missing_reason


def pool_observations(counts, opportunities):
    counts, opportunities = np.asarray(counts), np.asarray(opportunities)
    c, n = counts.sum(axis=0), opportunities.sum(axis=0)
    rate = np.divide(c, n, out=np.full(c.shape, np.nan, dtype=float), where=n>0)
    return c, n, rate


def prior_ids(db, game_id, owner, cutoff, view="incoming", partner=None, limit=None):
    """Only owner-visible messages strictly before the ordinal cutoff."""
    if view not in {"incoming", "outgoing"}: raise ValueError("view must be incoming or outgoing")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit,bool) or limit <= 0):
        raise ValueError("limit must be a positive integer or None")
    field, partner_field = ("recipient", "sender") if view == "incoming" else ("sender", "recipient")
    query = f"SELECT record_id FROM messages WHERE game_id=? AND {field}=? AND amindex<?"
    args = [game_id, owner, cutoff]
    if partner is not None:
        query += f" AND {partner_field}=?"
        args.append(partner)
    if limit is None:
        query += " ORDER BY amindex"
        return [r[0] for r in db.execute(query,args)]
    query += " ORDER BY amindex DESC LIMIT ?"
    return list(reversed([r[0] for r in db.execute(query,args+[limit])]))


class ObservationStore:
    def __init__(self, data_dir=DATA):
        self.data_dir = data_dir
        self.records = readlines(data_dir/"messages.jsonl")
        self.by_id = {r["record_id"]: r for r in self.records}
        self.positions = {r["record_id"]: i for i,r in enumerate(self.records)}
        prep = json.loads((data_dir/"preparation_manifest.json").read_text())
        database = ROOT / prep["sqlite_path"]
        self.db = sqlite3.connect(database.resolve().as_uri()+"?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row
        z = np.load(data_dir/"baseline.npz")
        assert z["ids"].tolist() == list(self.by_id)
        self.feature_ids = z["features"].tolist()
        self.counts, self.opportunities, self.valid = z["counts"], z["opportunities"], z["valid"]
        self.vector_assets = json.loads((data_dir/"encoding_manifest.json").read_text())["assets"]
        self.embedding_status = {(r["model"],r["record_id"]): r for r in readlines(data_dir/"embedding_index.jsonl")}
        self._vectors = {}

    def close(self): self.db.close()
    def __enter__(self): return self
    def __exit__(self,*_): self.close()

    def message(self, rid):
        return dict(self.by_id[rid])

    def observation(self, rid):
        message = self.message(rid)
        analysis = json.loads(self.db.execute("SELECT analysis_json FROM messages WHERE record_id=?",(rid,)).fetchone()[0])
        features = {}
        for row in self.db.execute("SELECT * FROM features WHERE record_id=? ORDER BY feature_id",(rid,)):
            features[row["feature_id"]] = {**json.loads(row["details_json"]),
                "missing_reason":row["missing_reason"],"evidence_frame":row["evidence_frame"]}
        return {"message": message,"analysis_frames":analysis,"features":features,
                "embedding_status":{m:self.embedding_status[(m,rid)] for m in self.vector_assets}}

    def history(self, game_id, owner, cutoff, view="incoming", partner=None, limit=None):
        return prior_ids(self.db,game_id,owner,cutoff,view,partner,limit)

    def inputs_for_target(self, rid, limit_per_partner=None):
        """Return only identities/current phase and accessible earlier message IDs.

        Target text, target length, target features, truth labels and full-corpus
        duplicate counts are deliberately absent. Targets are observed separately.
        """
        target = self.by_id[rid]
        g,p,cutoff = target["game_id"],target["sender"],target["amindex"]
        result = {"record_id":rid,"game_id":g,"owner":p,"target_partner":target["recipient"],
                  "year":target["year"],"season":target["season"],"exclusive_cutoff_amindex":cutoff}
        for view in ("incoming","outgoing"):
            ids = self.history(g,p,cutoff,view)
            grouped = defaultdict(list)
            for x in ids:
                row = self.by_id[x]
                partner = row["sender"] if view=="incoming" else row["recipient"]
                grouped[partner].append(x)
            if limit_per_partner is not None:
                if not isinstance(limit_per_partner,int) or isinstance(limit_per_partner,bool) or limit_per_partner<=0:
                    raise ValueError("limit_per_partner must be positive")
                grouped = {k:v[-limit_per_partner:] for k,v in grouped.items()}
            result[view+"_by_partner"] = dict(sorted(grouped.items()))
        return result

    def aggregate_baseline(self, ids):
        ids = list(ids)
        if len(ids)!=len(set(ids)): raise ValueError("Duplicate message IDs would double-count evidence")
        ix = np.array([self.positions[rid] for rid in ids],dtype=int)
        c,n,rate = pool_observations(self.counts[ix],self.opportunities[ix])
        features = {}
        for j,fid in enumerate(self.feature_ids):
            features[fid] = {"count":int(c[j]),"opportunity":int(n[j]),
                "value":float(rate[j]) if n[j]>0 else None,"valid":bool(n[j]>0),
                "valid_messages":int((self.opportunities[ix,j]>0).sum()),
                "hit_messages":int((self.counts[ix,j]>0).sum()),
                "missing_reason":missing_reason(fid) if n[j]==0 else None}
        return {"n_messages":len(ids),"record_ids":ids,"features":features,
                "uncertainty":"Evidence amounts retained; no calibrated variance or independent-binomial assumption"}

    def vectors(self, ids, method="cisr"):
        if method not in self.vector_assets: raise ValueError("Unknown method")
        if method not in self._vectors:
            z = np.load(ROOT/self.vector_assets[method]["path"])
            assert z["ids"].tolist() == list(self.by_id)
            self._vectors[method]=z["vectors"]
        return self._vectors[method][[self.positions[rid] for rid in ids]]

    def aggregate_embedding(self, ids, method="cisr", allow_truncated=False):
        ids = list(ids)
        if len(ids)!=len(set(ids)): raise ValueError("Duplicate message IDs")
        if method not in self.vector_assets: raise ValueError("Unknown method")
        selected,excluded = [],[]
        for rid in ids:
            status = self.embedding_status[(method,rid)]
            (selected if status["valid"] and (allow_truncated or not status["truncated"]) else excluded).append(rid)
        mean = self.vectors(selected,method).mean(0) if selected else None
        norm = float(np.linalg.norm(mean)) if mean is not None else None
        unit = mean/norm if norm is not None and norm>1e-12 else None
        return {"method":method,"n_requested":len(ids),"n_used":len(selected),"record_ids":selected,
                "excluded_ids":excluded,"allow_truncated":allow_truncated,"mean_vector":mean,
                "unit_centroid":unit,"resultant_norm":norm,
                "note":"Equal-message mean; norm is geometric concentration, not confidence. No global centering or fitting."}
