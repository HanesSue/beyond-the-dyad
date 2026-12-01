"""Checks for pooling, paired splits, temporal cutoffs and geometry diagnostics."""

from __future__ import annotations

import json
import unittest

import numpy as np

from metrics import (balanced_partitions,clean,cosine_distance,corr,explained_fraction,
                     finite_mean,orthogonal_basis,past_ids,pool,ranks)


class ReliabilityMetricTests(unittest.TestCase):
    def test_pool_counts_instead_of_averaging_message_percentages(self):
        c,n,r=pool(np.array([[1],[0]]),np.array([[2],[20]]))
        self.assertEqual((c[0],n[0]),(1,22))
        self.assertAlmostEqual(r[0],1/22)
        self.assertTrue(np.isnan(pool([[0]],[[0]])[2][0]))

    def test_balanced_partitions_are_unique_complete_and_deterministic(self):
        for k,expected in [(5,10),(10,30),(20,30)]:
            parts=balanced_partitions(k,7)
            keys=[]
            for a,b in parts:
                self.assertEqual(set(a)|set(b),set(range(k)))
                self.assertFalse(set(a)&set(b))
                self.assertLessEqual(abs(len(a)-len(b)),1)
                keys.append(min(tuple(a),tuple(b)) if len(a)==len(b) else tuple(a))
            self.assertEqual(len(parts),expected)
            self.assertEqual(len(set(keys)),expected)
            again=balanced_partitions(k,7)
            self.assertTrue(all(np.array_equal(a,c) and np.array_equal(b,d) for (a,b),(c,d) in zip(parts,again)))
        self.assertEqual(balanced_partitions(1,7),[])

    def test_history_strictly_excludes_target_and_future(self):
        s={"amindices":[2,4,8],"record_ids":["a","b","c"]}
        self.assertEqual(past_ids(s,4),["a"])
        self.assertEqual(past_ids(s,9,1),["c"])
        self.assertEqual(past_ids(s,1),[])
        with self.assertRaises(ValueError):past_ids(s,9,0)

    def test_centering_is_a_sensitivity_check_not_a_guaranteed_high_similarity(self):
        self.assertLess(cosine_distance([10,1],[10,-1]),.03)
        self.assertAlmostEqual(cosine_distance([10,1],[10,-1],[10,0]),2.)
        self.assertIsNone(cosine_distance([1,0],[2,0],[1,0]))

    def test_rank_deficient_design_does_not_gain_spurious_basis_directions(self):
        x=np.arange(10,dtype=float);design=np.column_stack([np.ones(10),x,x])
        basis=orthogonal_basis(design)
        self.assertEqual(basis.shape,(10,2))
        self.assertAlmostEqual(explained_fraction(3*x+2,basis),1.)
        self.assertIsNone(explained_fraction(np.zeros(10),basis))

    def test_missing_and_constant_values_do_not_become_perfect_reliability(self):
        self.assertIsNone(corr([0,0,0],[1,2,3]))
        np.testing.assert_allclose(ranks([1,3,3]),[0,1.5,1.5])
        m=finite_mean([[np.nan,1],[np.nan,3]])
        self.assertTrue(np.isnan(m[0]));self.assertEqual(m[1],2)
        self.assertEqual(json.loads(json.dumps(clean(m),allow_nan=False)),[None,2.])


if __name__=="__main__":unittest.main(verbosity=2)
