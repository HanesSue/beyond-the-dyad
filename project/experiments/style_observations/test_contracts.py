"""Tests for leakage, missing evidence, denominators and vector eligibility."""

import sqlite3
import unittest

import numpy as np

from store import prior_ids, pool_observations, ObservationStore
from common import evidence_frame


class Contracts(unittest.TestCase):
    def test_history_excludes_target_future_unseen_messages_and_other_games(self):
        db=sqlite3.connect(":memory:")
        db.execute("CREATE TABLE messages(record_id TEXT,game_id INT,amindex INT,sender TEXT,recipient TEXT)")
        db.executemany("INSERT INTO messages VALUES(?,?,?,?,?)",[
            ("seen-A",1,10,"A","P"),("unseen",1,11,"Z","B"),
            ("target",1,12,"P","B"),("simultaneous",1,12,"B","P"),
            ("future",1,13,"A","P"),("other-game",2,1,"A","P"),
            ("own-earlier",1,8,"P","A"),("seen-B",1,9,"B","P")])
        self.assertEqual(prior_ids(db,1,"P",12),["seen-B","seen-A"])
        self.assertEqual(prior_ids(db,1,"P",12,partner="A"),["seen-A"])
        self.assertEqual(prior_ids(db,1,"P",12,view="outgoing"),["own-earlier"])
        self.assertEqual(prior_ids(db,1,"P",12,limit=1),["seen-A"])
        self.assertEqual(prior_ids(db,1,"P",8),[])
        with self.assertRaises(ValueError): prior_ids(db,1,"P",12,limit=0)
        with self.assertRaises(ValueError): prior_ids(db,1,"P",12,view="all")
        db.close()

    def test_pool_weights_opportunities_and_does_not_fill_missing_with_zero(self):
        c,n,rate=pool_observations([[1,0,0],[0,0,0]],[[1,0,0],[9,0,3]])
        self.assertEqual(c.tolist(),[1,0,0])
        self.assertEqual(n.tolist(),[10,0,3])
        self.assertEqual(rate[0],.1)  # not the mean of 1/1 and 0/9 = .5
        self.assertTrue(np.isnan(rate[1]))
        self.assertEqual(rate[2],0.)
        _,_,empty=pool_observations(np.empty((0,18)),np.empty((0,18)))
        self.assertTrue(np.isnan(empty).all())

    def test_evidence_coordinate_frames_are_explicit(self):
        self.assertEqual(evidence_frame("F01"),"contraction_expanded_lexical_text")
        self.assertEqual(evidence_frame("F12"),"apostrophe_normalized_text")
        self.assertEqual(evidence_frame("F08"),"rule_sentence_units")

    def test_truncated_and_invalid_embeddings_are_not_silently_aggregated(self):
        store=ObservationStore.__new__(ObservationStore)
        store.vector_assets={"cisr":{}}
        store.embedding_status={
            ("cisr","a"):{"valid":True,"truncated":False},
            ("cisr","b"):{"valid":True,"truncated":True},
            ("cisr","c"):{"valid":False,"truncated":False}}
        v={"a":np.array([1.,0.]),"b":np.array([0.,1.])}
        store.vectors=lambda ids,method: np.array([v[i] for i in ids])
        a=store.aggregate_embedding(["a","b","c"])
        self.assertEqual(a["record_ids"],["a"])
        self.assertEqual(a["excluded_ids"],["b","c"])
        b=store.aggregate_embedding(["a","b"],allow_truncated=True)
        np.testing.assert_allclose(b["mean_vector"],[.5,.5])
        self.assertAlmostEqual(b["resultant_norm"],np.sqrt(.5))
        self.assertIsNone(store.aggregate_embedding([])["unit_centroid"])
        with self.assertRaises(ValueError): store.aggregate_embedding(["a","a"])


if __name__=="__main__": unittest.main()
