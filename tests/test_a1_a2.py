"""Synthetic development-screening fixtures. Author: DWSH."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from trustpcb.supplementary import a1_a2 as study


class FeasibilityTests(unittest.TestCase):
    def test_topk_and_empty(self):
        self.assertEqual(study.aggregates([.25,.75])["top3_mean"], .5)
        self.assertEqual(study.aggregates([1,1,1,0])["top2_sum"], 2)
        self.assertEqual(study.aggregates([])["max"], -float("inf"))

    def test_boundary_ties_and_workload(self):
        images = list("jihgfedcba")
        counts = dict.fromkeys(images,2)
        counts["a"] = 0
        errors = dict.fromkeys(images,0)
        errors["b"] = 2
        r = study.workload(images,dict.fromkeys(images,1),counts,errors,10)
        self.assertEqual((r["reviewed_crops"],r["reviewed_predictions"],r["yield_rate"]),(1,2,1))
        self.assertEqual((r["remaining_errors"],r["automatic_predictions"]),(0,16))

    def test_join(self):
        row = dict(image="a",prediction_id="a#1",raw_confidence=.6,calibrated_confidence=.7,correct_iou50=1)
        study.verify_join([row],[row])
        with self.assertRaises(ValueError):
            study.verify_join([row],[dict(row,correct_iou50=0)])

    def test_five_folds(self):
        images = [str(i) for i in range(100)]
        folds = [dict(image=i,fold_id=int(i)%5,component_id=i) for i in images]
        rows = [dict(image=i,raw_confidence=.3+.1*(int(i)%6),correct_iou50=int(i)%2,
                     class_consistency=.8,localisation_stability=.7) for i in images]
        results,fits = study.screen(images,rows,folds)
        self.assertEqual([f["training_predictions"] for f in fits],[80]*5)
        summary,candidates = study.summarize(results)
        self.assertEqual((len(results),len(summary),len(candidates)),(225,45,15))
        for r in results:
            self.assertEqual(r["reviewed_crops"],20*r["budget"]//100)

    def test_replay_detects_changed_capture(self):
        images = [str(i) for i in range(20)]
        rows = [dict(image=i, prediction_id=i+"#1", raw_confidence=.2+.01*j,
                     calibrated_confidence=.3+.01*j, class_consistency=.6,
                     localisation_stability=.7, correct_iou50=j%2) for j,i in enumerate(images)]
        scores = study.review.scores_for(rows)
        _, areas, referral, crops, thresholds = study.review.tables(images,rows,scores)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            d = root/study.RQ3
            d.mkdir(parents=True)
            (root/study.FUSION).mkdir(parents=True)
            study.write(d/"crop_risks.csv",crops)
            study.write(d/"aurc.csv",areas)
            study.write(d/"crop_referral_metrics.csv",referral)
            (d/"development_thresholds.json").write_text(json.dumps(dict(thresholds=thresholds)))
            study.write(root/study.FUSION/"development_metrics.csv",[
                dict(method=saved,auroc=study.risk.metrics(scores[name],[1-r["correct_iou50"] for r in rows])["auroc"])
                for name,saved in zip(study.INPUTS,("calibrated_confidence_risk","selected_weighted_trustpcb_risk"))])
            self.assertTrue(all(r["passed"] for r in study.replay(root,images,rows)))
            referral = [dict(r,captured_incorrect=999) for r in referral]
            (d/"crop_referral_metrics.csv").unlink()
            study.write(d/"crop_referral_metrics.csv",referral)
            self.assertFalse(all(r["passed"] for r in study.replay(root,images,rows)))

    def test_serialized_protocol_and_count_budget(self):
        record = json.loads(json.dumps(study.provenance({}, {}, "fixture", [], "fixture")))
        self.assertEqual(record["count_comparator"], {
            "aggregation": "count", "score": "retained prediction count", "ranking": "descending"})
        self.assertEqual(record["reviewed_crop_count"],
                         "min(eligible_crop_count, floor(fold_crop_count * budget_percent / 100))")
        self.assertFalse(record["empty_crops_eligible"])
        self.assertEqual(record["top_k_selection"], "highest min(k, prediction_count) scores")
        self.assertEqual(record["top_k_mean_denominator"], "actual number of selected predictions")
        self.assertEqual(record["budgets"], [5, 10, 20])
        self.assertEqual(record["screen_delta"], .02)
        self.assertEqual(record["screening_reference"], "maximum aggregation using the same prediction-risk input")
        self.assertEqual(record["screening_decision"], "absolute objective gain >= screen_delta")
        self.assertEqual(record["screening_objective"],
                         "arithmetic mean of fold error capture per budget, then equally weighted arithmetic mean across budgets")
        self.assertEqual(record["workload_unit"], "reviewed prediction count")
        self.assertFalse(record["human_inspection_time_measured"])
        counts = dict.fromkeys(range(20), 0)
        counts.update({0: 3, 1: 5})
        errors = dict.fromkeys(counts, 0)
        errors[1] = 2
        for budget, expected in [(5, (1, 5)), (20, (2, 8))]:
            r = study.workload(counts, counts, counts, errors, budget)
            self.assertEqual((r["reviewed_crops"], r["reviewed_predictions"]), expected)

    def test_screening_objective_uses_same_input_and_equal_budget_weights(self):
        rows = []
        for risk, agg, base in [(study.INPUTS[0], "max", .1), (study.INPUTS[1], "max", .3),
                                (study.INPUTS[1], "mean", .3), ("count", "count", .2)]:
            for budget in study.review.BUDGETS:
                for fold in range(5):
                    row = study.workload(["a"], {"a": 1}, {"a": 1}, {"a": 1}, budget)
                    gain = .09 if agg == "mean" and budget == 5 else 0
                    rows.append(dict(row, fold=fold, risk=risk, aggregation=agg, budget=budget,
                                     capture=base + fold*.01 + gain))
        # Confidence counterpart is required for the confidence comparison column.
        rows.extend(dict(r, aggregation="mean") for r in list(rows) if r["risk"] == study.INPUTS[0])
        _, candidates = study.summarize(rows)
        result = next(r for r in candidates if r["risk"] == study.INPUTS[1] and r["aggregation"] == "mean")
        self.assertAlmostEqual(result["mean_budget_capture"], .35)
        self.assertAlmostEqual(result["delta_vs_max"], .03)
        self.assertTrue(result["promising"])
