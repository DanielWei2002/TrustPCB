"""Synthetic C2 offline verification tests. Author: DWSH."""
import copy
import unittest
from fractions import Fraction

import numpy as np
from trustpcb.supplementary import c2


def fixture():
    rows = []
    for t in c2.FULL:
        rows.append(dict(image="crop",prediction_id="crop#1",transform_id=t,family=c2.FAMILY[t],
                         evaluable="True",status="matched",detection_id="0",mapped_iou="0.75",
                         class_consistency_value="1",localisation_stability_value="0.75"))
    rows[-1].update(evaluable="False",status="not_evaluable",detection_id="",mapped_iou="",
                    class_consistency_value="",localisation_stability_value="")
    rows[0].update(status="unmatched",detection_id="",mapped_iou="",class_consistency_value="0",
                   localisation_stability_value="0")
    saved = c2.stability.aggregate([c2.typed_match(r) for r in rows])
    prediction = dict(image="crop",prediction_id="crop#1",correct_iou50=0,
                      **{k:"" if v is None else str(v) for k,v in saved.items()})
    return prediction, rows


class C2Verification(unittest.TestCase):
    def test_frozen_ladder_and_family_weighting(self):
        pred,rows = fixture()
        records = c2.verify_views([pred],rows)["crop","crop#1"]
        previous = set()
        for n in (1,3,5,7,11):
            ids = c2.SUBSETS[n]
            self.assertEqual(len(ids),n)
            self.assertTrue(previous < set(ids))
            previous = set(ids)
        self.assertEqual(c2.reduce_views(records,c2.SUBSETS[3]),(2/3,.5))
        self.assertEqual(c2.reduce_views(records,c2.SUBSETS[1]),(1,.75))
        with self.assertRaises(ValueError):
            c2.reduce_views(records,[rows[-1]["transform_id"]])

    def test_corrupt_evidence_fails(self):
        pred,rows = fixture()
        for bad in (rows[:-1],rows+[rows[0]], [dict(rows[0],family="rotation")]+rows[1:],
                    [dict(rows[0],image="different")]+rows[1:]):
            with self.assertRaises((KeyError,ValueError)):
                c2.verify_views([pred],bad)
        with self.assertRaises(ValueError):
            c2.verify_views([dict(pred,n_matched_transforms="999")],rows)

    def test_controls_and_reference_gate(self):
        pred,rows = fixture()
        other = dict(pred,image="other",prediction_id="other#1",correct_iou50=1)
        group = c2.verify_views([pred,other],rows+[dict(r,image="other",prediction_id="other#1") for r in rows])
        images = ["crop","other"]+[str(i) for i in range(18)]
        counts = dict.fromkeys(images,0)
        counts.update(crop=1,other=1)
        errors = dict.fromkeys(images,0)
        errors["crop"] = 1
        data = images,counts,errors,images[:2],np.array([[.7,.5,.5],[.1,.5,.5]])
        for n in (0,1,11):
            result,selections,metrics = c2.evaluate(0,data,[pred,other],group,n,"top2_mean")
            self.assertEqual(selections["max",5],{"crop"})
            self.assertEqual(metrics["auroc"],1.)
            self.assertTrue(all(r["reviewed_crops"]==min(2,20*r["budget"]//100) for r in result))
        c2.compare_saved({"capture":.5},{"capture":"0.5"})
        with self.assertRaises(ValueError):
            c2.compare_saved({"capture":.5},{"capture":"0.6"})

    def test_shortlist_ties_and_deduplication(self):
        def row(n,p,g):
            return dict(views=n,preserved=p,gain_vs_best=Fraction(g,100))
        self.assertEqual(c2.shortlist([row(1,False,4)]),[])
        self.assertEqual(c2.shortlist([row(1,True,-2),row(3,True,1),row(5,True,1)]),[1,3])
        self.assertEqual(c2.shortlist([row(1,True,1),row(3,True,0)]),[1])
