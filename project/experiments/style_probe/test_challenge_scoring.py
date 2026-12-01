"""Check scoring protocol behavior, especially missingness and equal group weights."""

from __future__ import annotations

import unittest

from baseline_features import FEATURES
from score_challenge import TOL,outcome,shared_mask_distances,summarize,target_status


def row(values):
    return {"features":{fid:{"value":values.get(fid)} for fid,_,_ in FEATURES}}


class ScoringProtocolTests(unittest.TestCase):
    def test_both_distances_use_identical_three_way_mask(self):
        a=row({"F01":0.,"F13":0.})
        b=row({"F01":1.,"F13":1.})
        c=row({"F01":None,"F13":0.})
        style,content,mask,_=shared_mask_distances([a,b,c])
        self.assertEqual(mask,["F13"])
        self.assertEqual((style,content),(1.,0.))

    def test_groups_have_equal_weight_despite_coordinate_counts(self):
        a=row({"F01":0.,"F02":0.,"F13":0.})
        b=row({"F01":1.,"F02":1.,"F13":0.})
        style,content,_,_=shared_mask_distances([a,b,a])
        self.assertEqual((style,content),(.5,0.))

    def test_all_missing_is_unscorable_not_zero_distance_success(self):
        style,content,mask,_=shared_mask_distances([row({}),row({}),row({})])
        self.assertIsNone(style)
        self.assertEqual(mask,[])
        self.assertEqual(outcome(style,content),"unscorable")

    def test_tolerance_and_direction(self):
        self.assertEqual(outcome(0.,0.),"tie")
        self.assertEqual(outcome(.5*TOL,0.),"tie")
        self.assertEqual(outcome(2*TOL,0.),"positive")
        self.assertEqual(outcome(0.,2*TOL),"negative")

    def test_content_stability_does_not_require_valid_B(self):
        complete,direction,stable=target_status([1.,None,1.],"F07")
        self.assertFalse(complete)
        self.assertEqual(direction,"missing_target")
        self.assertTrue(stable)
        complete,direction,stable=target_status([1.,0.,None],"F12")
        self.assertFalse(complete)
        self.assertEqual(direction,"expected")
        self.assertIsNone(stable)

    def test_unscorable_rows_remain_in_total(self):
        result=summarize([{"outcome":"positive","margin":1.},
                          {"outcome":"unscorable","margin":None}])
        self.assertEqual(result["total"],2)
        self.assertEqual(result["scorable"],1)
        self.assertEqual(result["unscorable"],1)


if __name__=="__main__":
    unittest.main(verbosity=2)
