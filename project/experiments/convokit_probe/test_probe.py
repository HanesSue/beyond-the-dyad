"""Guard interpretable scope, missing coordination and chronological identity."""

import unittest

import numpy as np
import spacy

from run_probe import corpus_for, new_corpus, coordination_unit_check
from convokit.model import Utterance, Speaker
from convokit.coordination import Coordination
from convokit.politenessStrategies import PolitenessStrategies
from analyze_probe import native_distance


class MeasurementContracts(unittest.TestCase):
    def test_game_identity_and_no_fabricated_reply_edges(self):
        rows = [
            {"record_id": "test-a", "game_id": 1, "sender": "france", "recipient": "england", "amindex": 10, "year": 1901, "season": "Spring", "text": "Hello"},
            {"record_id": "test-b", "game_id": 1, "sender": "england", "recipient": "france", "amindex": 12, "year": 1901, "season": "Spring", "text": "Hi"},
            {"record_id": "test-c", "game_id": 2, "sender": "france", "recipient": "england", "amindex": 10, "year": 1901, "season": "Spring", "text": "Hello"},
        ]
        corpus = corpus_for(rows)
        a, b, c = [corpus.get_utterance(x["record_id"]) for x in rows]
        self.assertEqual(a.conversation_id, b.conversation_id)
        self.assertNotEqual(a.speaker.id, c.speaker.id)
        self.assertEqual(b.meta["recipient"], "france")
        self.assertEqual(b.timestamp, 12)
        self.assertTrue(all(u.reply_to is None for u in corpus.iter_utterances()))

    def test_unsigned_distance_and_observed_zero(self):
        a, b = np.array([0, 0], np.uint8), np.array([1, 0], np.uint8)
        self.assertEqual(native_distance(a, b), .5)
        self.assertEqual(native_distance(a, a), 0.)

    def test_presence_denominator_is_messages_not_hits(self):
        # One of four messages contains a marker, not one out of one opportunities.
        rows = np.array([[1, 0], [0, 0], [0, 0], [0, 0]])
        self.assertEqual(rows.mean(0).tolist(), [.25, 0])
        # Unequal blocks require message-count weighting when pooled.
        wrong = np.mean([rows[:1].mean(0), rows[1:].mean(0)], axis=0)
        self.assertNotEqual(wrong[0], rows.mean(0)[0])

    def test_known_reply_conditioned_excess(self):
        self.assertEqual(coordination_unit_check()["official_article_coordination"], .5)

    def test_ubiquitous_prompt_marker_is_not_evidence_of_matching(self):
        a, p = Speaker(id="a"), Speaker(id="p")
        utts = []
        for i, reply in enumerate(["the bridge", "bridges", "the bridge", "bridges"]):
            tid = f"q{i}"
            utts += [Utterance(id=tid, speaker=a, conversation_id=tid, text="the bridge"),
                     Utterance(id=f"r{i}", speaker=p, conversation_id=tid, reply_to=tid, text=reply)]
        corpus = new_corpus(utts)
        Coordination(target_thresh=1).fit_transform(corpus)
        self.assertEqual(corpus.get_speaker("p").meta["coord"]["a"]["article"], 0.)
        # No prompt contains a quantifier; that score is absent, not zero.
        self.assertNotIn("quant", corpus.get_speaker("p").meta["coord"]["a"])

    def test_local_strategy_is_not_a_calibrated_politeness_judgment(self):
        nlp = spacy.load("en_core_web_sm", disable=["ner"])
        extractor = PolitenessStrategies(strategy_collection="politeness_local")
        a = extractor.transform_utterance("Could you review the northern plan?", spacy_nlp=nlp, markers=True)
        b = extractor.transform_utterance("Please review the northern plan.", spacy_nlp=nlp, markers=True)
        self.assertEqual(a.meta["politeness_strategies"]["Subjunctive"], 1)
        self.assertEqual(b.meta["politeness_strategies"]["Please.Start"], 1)
        self.assertEqual(b.meta["politeness_strategies"]["Subjunctive"], 0)
        self.assertTrue(b.meta["politeness_markers"]["Please.Start"])


if __name__ == "__main__":
    unittest.main()
