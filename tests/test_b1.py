"""Synthetic B1 verification tests. Author: DWSH."""
import random
import unittest
from fractions import Fraction
from trustpcb.supplementary import b1


class FusionVerification(unittest.TestCase):
    def setUp(self):
        self.images = [str(i) for i in range(100)]
        self.folds = {i:int(i)%5 for i in self.images}
        self.rows = [dict(image=i,raw_confidence=.2+.05*(int(i)%9),
                          correct_iou50=int(i)%2,class_consistency=.75,
                          localisation_stability=.3+.1*(int(i)%5)) for i in self.images]

    def test_grid_objective_and_tie_rule(self):
        self.assertEqual(len(set(b1.GRID)),232)
        self.assertTrue(all(sum(w)==100 and min(w)>=0 for w in b1.GRID))
        self.assertEqual(max(b1.GRID,key=b1.tie_priority),(100,0,0))
        self.assertEqual(b1.objective([dict(captured=1,total_errors=2),
                                       dict(captured=1,total_errors=4)]),Fraction(3,8))

    def test_outer_labels_do_not_select(self):
        small = ((100,0,0),(0,50,50),b1.V1)
        results, original = b1.nested_fold(self.images,self.rows,self.folds,0,small)
        changed = [dict(r,correct_iou50=1-r["correct_iou50"]) if self.folds[r["image"]]==0 else r
                   for r in self.rows]
        _, alternate = b1.nested_fold(self.images,changed,self.folds,0,small)
        self.assertEqual(original,alternate)
        for fit in original["beta_fits"]:
            self.assertNotIn(0,fit["training_folds"])
            self.assertNotIn(fit["validation_fold"],fit["training_folds"])
            self.assertEqual(len(fit["training_folds"]),4 if fit["validation_fold"]==0 else 3)
        self.assertTrue(all(r["reviewed_crops"]==20*r["budget"]//100 for r in results))

    def test_a1_reference_and_negative_screen(self):
        folds = [dict(image=i,fold_id=self.folds[i],component_id=i) for i in self.images]
        reference,_ = b1.a1.screen(self.images,self.rows,folds)
        results = []
        for f in range(5):
            records,_ = b1.nested_fold(self.images,self.rows,self.folds,f,((100,0,0),))
            results.extend(records)
        b1.verify_reference(results,reference)
        summary,gains = b1.summarize(results)
        self.assertEqual(len(summary),len(results)//5)
        self.assertTrue(all(not r["target_met"] for r in gains))
        results[0]["captured"] += 1
        with self.assertRaises(ValueError):
            b1.verify_reference(results,reference)

    def test_unique_top_k_winner_reaches_outer_screen(self):
        rng = random.Random(21)
        rows = []
        for image in self.images:
            for _ in range(rng.randint(1, 6)):
                p = rng.uniform(.05, .95)
                rows.append(dict(image=image, raw_confidence=p, correct_iou50=int(rng.random() < p),
                                 class_consistency=rng.random(), localisation_stability=rng.random()))
        records, selection = b1.nested_fold(self.images, rows, self.folds, 0, ((100,0,0), b1.V1))
        objectives = {k: Fraction(v) for k, v in selection["confidence_objectives"].items()}
        winner = "top3_sum"
        self.assertEqual(set(objectives), set(b1.CONFIDENCE))
        self.assertGreater(objectives[winner], max(v for k, v in objectives.items() if k != winner))
        self.assertEqual(selection["confidence_best"], winner)
        indexed = {(r["method"], r["budget"]): r for r in records}
        summary, gains = b1.summarize(records)
        for budget in b1.BUDGETS:
            expected = indexed["confidence_top3_sum", budget]
            self.assertEqual(indexed["confidence_inner_best", budget],
                             dict(expected, method="confidence_inner_best"))
            entry = next(r for r in summary if r["method"]=="optimised_sum" and r["budget"]==budget)
            self.assertEqual(entry["gain_vs_inner_best"], entry["capture_mean"]-expected["capture"])
        def score(method):
            return b1.objective([indexed[method, budget] for budget in b1.BUDGETS])
        restricted = max(b1.CONTROL, key=objectives.get)
        optimised = score("optimised_sum")
        gain = next(r for r in gains if r["method"] == "optimised_sum")
        self.assertGreater(optimised, score("count"))
        self.assertEqual(gain["gain_vs_inner_best"], float(optimised-score("confidence_top3_sum")))
        self.assertEqual(gain["target_met"], optimised-score("confidence_top3_sum") >= b1.TARGET)
        self.assertNotEqual(gain["target_met"], optimised-score("confidence_"+restricted) >= b1.TARGET)
