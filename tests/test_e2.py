"""Synthetic E2 verification tests. Author: DWSH."""
from contextlib import chdir
import hashlib
import itertools
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from trustpcb.supplementary import e2


def fixture():
    folds = {f"{f}-{i:02}": f for f in range(5) for i in range(20)}
    rows, fits = [], []
    for f in range(5):
        fits.append(dict(training_folds=sorted(set(range(5))-{f}), validation_fold=f,
                         training_predictions=8, validation_predictions=2,
                         model=dict(method="Beta", parameters=[1., 1., 0.])))
        for y, p in enumerate((.25, .40)):
            image = f"{f}-{y:02}"
            rows.append(dict(image=image, prediction_id=image+"#1", raw_confidence=p,
                calibrated_confidence=1-p, class_consistency=p, localisation_stability=p,
                correct_iou50=y, matched_gt_id_iou50=image if y else "",
                status_iou50="matched" if y else "unmatched",
                class_id=0, x1=0, y1=0, x2=10, y2=10))
    return folds, rows, fits


def historical():
    folds, rows, fits = fixture()
    scored = e2.cross_fitted(rows, folds, fits)
    refs = []
    for risk, agg in [("count", "count"), *itertools.product(e2.a1.INPUTS, e2.a1.AGG)]:
        for f, b in itertools.product(range(5), (5, 10, 20)):
            k = min(b//5, 2)
            refs.append(dict(fold=f, risk=risk, aggregation=agg, budget=b, crops=20,
                reviewed_crops=k, actual_percent=5.*k, reviewed_predictions=k, captured=1,
                total_errors=1, capture=1., yield_rate=1/k, remaining_errors=0,
                automatic_predictions=2-k, residual_rate=0. if k == 1 else None))
    def csv(rows):
        return [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
    metrics = [dict(fold=f, views=0, auroc=1.) for f in range(5)]
    return (folds, scored, e2.matched(scored) | {"missed"}, {i: [] for i in folds},
            [csv(refs), csv(metrics), csv(e2.a1.summarize(refs)[0])])


class E2Tests(unittest.TestCase):
    def test_membership_and_fingerprints(self):
        mapping = [dict(image=i, fold=str(j)) for j, i in enumerate("ab")]
        roster = [dict(r, component_id=r["image"]) for r in mapping]
        digest = hashlib.sha256(b"image,fold_id,component_id\r\na,0,a\r\nb,1,b\r\n").hexdigest()
        def validate(records, sha=digest):
            return e2.assignments(mapping, records, [(1,), (1,)], 2, sha)
        self.assertEqual(validate(roster), {"a": 0, "b": 1})
        for bad in (roster[:1], roster*2, [roster[0], dict(roster[1], component_id="a")],
                    [roster[0], dict(roster[1], image="foreign")]):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(roster, "wrong")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"export.csv"
            p.write_bytes(b"image,fold\r\na,0\r\nb,1\r\n")
            e2.fingerprint(p, e2.b1.digest(p))
            with self.assertRaises(ValueError):
                e2.fingerprint(p, digest)
            with self.assertRaises(ValueError):
                e2.inputs(Path(tmp), "../other", {}, {})

    def test_scopes_and_assignment(self):
        folds, rows, fits = fixture()
        with patch.object(e2.a1.beta, "fit_calibrator", side_effect=AssertionError):
            scored = e2.cross_fitted(rows, folds, fits)
        self.assertEqual(len(scored), len(rows))
        for r in scored:
            self.assertAlmostEqual(r["q"], 1-r["raw_confidence"])
            self.assertAlmostEqual(r["v1"], r["q"])
        for bad in (fits[1:], fits+fits[:1], [dict(fits[0], training_folds=[0, 1, 2, 3]), *fits[1:]],
                    [dict(fits[0], validation_predictions=1), *fits[1:]]):
            with self.assertRaises(ValueError):
                e2.cross_fitted(rows, folds, bad)
        with self.assertRaises(ValueError):
            e2.cross_fitted(rows+rows[:1], folds, fits)

    def test_replay_and_boundary(self):
        report = {}
        tables = e2.evaluate(*historical(), report)
        self.assertEqual(len(report["differences"]), 90)
        self.assertEqual(len(report["auroc_deltas"]), 5)
        self.assertEqual(len(tables["fold_results"]), 450)
        self.assertEqual(len(tables["pooled_results"]), 90)
        self.assertEqual([r["retained"] for r in tables["population_recall"]], [10, 10, 10, 5, 0])
        self.assertIsNone(tables["population_recall"][-1]["precision"])
        self.assertEqual(tables["missed_decomposition"][-1]["threshold_induced"], 5)
        self.assertEqual(tables["missed_decomposition"][-1]["already_missed"], 1)
        self.assertIsNone(tables["oracle_headroom"][-1]["headroom_pp"])

    def test_replay_stops_before_sweep(self):
        folds, rows, gt, boxes, (refs, auc, totals) = historical()
        bad = [refs[1:], auc, totals], [refs*2, auc, totals], [refs, auc[:-1], totals], \
              [refs, auc, totals[1:]], [[dict(refs[0], risk="unknown"), *refs[1:]], auc, totals], \
              [refs, [dict(auc[0], auroc=.9), *auc[1:]], totals], \
              [[dict(refs[0], captured="0"), *refs[1:]], auc, totals]
        with patch.object(e2, "retained") as sweep:
            for references in bad:
                with self.assertRaises(ValueError):
                    e2.evaluate(folds, rows, gt, boxes, references, {})
            sweep.assert_not_called()

    def test_inclusive_ties_keep_matching(self):
        a = e2.e1.analysis
        def source(p):
            return dict(image="a", class_id=0, class_name=a.rq2_detector_training.NAMES[0],
                        confidence=p, x1=0., y1=0., x2=10., y2=10.)
        records = [source(.1), source(.4), source(.4)]
        truth = {"a": [dict(id="obj", class_id=0, box=(0, 0, 10, 10))]}
        full = [dict(r, raw_confidence=r["confidence"]) for r in a.label_predictions(["a"], records, truth)]
        kept = e2.retained(full, .4)
        self.assertEqual([r["source_row"] for r in kept], [2, 3])
        self.assertEqual([r["status_iou50"] for r in kept], ["matched", "duplicate"])
        for before, after in zip(kept, a.label_predictions(["a"], records[1:], truth)):
            for k in ("matched_gt_id_iou50", "correct_at_iou50", "status_iou50"):
                self.assertEqual(before[k], after[k])

    def test_oracle_ties_denominators_and_undefined(self):
        images = list("dcba")+list(map(str, range(16)))
        rows = [dict(image=i, q=.3, v1=.3, correct_iou50=0) for i in "abccddd"]
        records, ids = e2.review(images, rows, .01, 0)
        self.assertEqual(ids["confidence_max", 5], {"a"})
        self.assertEqual(len(ids["count", 10]), 2)
        for b in e2.BUDGETS:
            possible = [sum(r["image"] in group for r in rows)
                        for group in itertools.combinations("abcd", b//5)]
            actual = next(r for r in records if r["budget"] == b and r["method"] == "oracle")
            self.assertEqual(actual["captured"], max(possible))
        empty = e2.review(images, [], .5, 0)[0][0]
        self.assertEqual(empty["reviewed_crops"], 0)
        for k in ("capture", "residual_rate", "workload_percent", "yield_rate"):
            self.assertIsNone(empty[k])

    def test_distinct_estimands_and_headroom(self):
        cells = [dict(threshold=.1, fold=f, budget=b, method=m, reviewed_predictions=1,
                      total_errors=f+1, captured=f+1 if m == "oracle" else 1)
                 for f, b, m in itertools.product(range(5), e2.BUDGETS, e2.METHODS)]
        summary, ceilings = e2.summarize(cells, "fold")
        value = sum(1/n for n in range(1, 6))/5
        self.assertAlmostEqual(summary[0]["capture_mean"], value)
        self.assertAlmostEqual(summary[0]["ratio_of_sums"], 1/3)
        self.assertAlmostEqual(ceilings[-2]["headroom_pp"], 100*(1-value))
        self.assertTrue(ceilings[-2]["two_pp_available"])
        folds, rows, *_ = historical()
        # Pooled selection can concentrate referrals in one fold.
        for r in rows:
            r["q"] = 1. if r["fold"] == 0 else .5 - .4*r["correct_iou50"]
        per_fold, _ = e2.by_fold(folds, rows, .01)
        pooled = e2.review(list(folds), rows, .01, "all")[0]
        def captured(table):
            return sum(r["captured"] for r in table if r["method"] == "confidence_sum" and r["budget"] == 5)
        self.assertNotEqual(captured(per_fold), captured(pooled))

    def test_gt_sets(self):
        self.assertEqual(e2.misses(set("abcd"), set("abc"), {"a"}),
                         dict(already_missed=1, threshold_induced=2, missed_gt=3))
        with self.assertRaises(ValueError):
            e2.misses(set("abcd"), {"a"}, {"b"})
        with self.assertRaises(ValueError):
            e2.matched([dict(correct_iou50=1, matched_gt_id_iou50="a")]*2)

    def test_count_diagnostics(self):
        result = e2.dominance([(2, 0), (4, 1), (6, 2)])
        self.assertEqual((result["slope"], result["intercept"]), (.5, -1))
        self.assertAlmostEqual(result["r_squared"], 1.)
        self.assertAlmostEqual(result["spearman"], 1.)
        self.assertIsNone(e2.dominance([(1, 0), (1, 1)])["slope"])
        self.assertIsNone(e2.dominance([(1, 0), (2, 0)])["r_squared"])

    def test_taxonomy_precedence(self):
        row = dict(class_id=0, x1=0, y1=0, x2=10, y2=10, status_iou50="unmatched")
        match, partial = (0, 0, 10, 10), (-8, 0, 2, 10)
        self.assertEqual(e2.category(dict(row, status_iou50="duplicate"), [(1, match)]), "duplicate")
        for truth, name in zip(([(1, match), (0, partial)], [(0, partial)], [(1, partial)], []), e2.TYPES[1:]):
            self.assertEqual(e2.category(row, truth), name)

    def test_private_attempts(self):
        evidence = historical()
        def read(root, run_id, provenance, report):
            provenance["input_sha256"] = {}
            return evidence
        with tempfile.TemporaryDirectory() as tmp, patch.object(e2, "inputs", read), \
                patch.object(e2, "source_identity", return_value={}):
            root = Path(tmp).resolve()
            with chdir(root):
                first = e2.attempt(root, "a"*32)
                self.assertEqual(len(list(first.rglob("figure.png"))), 4)
                archive = first/"e2_results.zip"
                digest = e2.b1.digest(archive)
                with zipfile.ZipFile(archive) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(json.loads(z.read("verification.json"))["status"], "PASS")
                evidence[-1][0].pop()
                with self.assertRaises(RuntimeError):
                    e2.attempt(root, "a"*32)
                second, = set((root/e2.OUTPUT).iterdir())-{first}
                self.assertFalse((second/"e2_results.zip").exists())
                self.assertEqual(e2.read_json(second/"verification.json")["status"], "FAIL")
                self.assertEqual(e2.b1.digest(archive), digest)
