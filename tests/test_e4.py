"""Synthetic verification of missed-object referral. Author: DWSH."""
import itertools
import json
import tempfile
import unittest
import zipfile
from collections import defaultdict
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np

from trustpcb.supplementary import e4

RUNS = ("a"*32, "b"*32, "c"*32)


def fixture():
    folds, groups, rows, gt = {}, {}, [], {"already"}
    for f in range(5):
        for j in range(20):
            i = f"{f}-{j:02}"
            folds[i], groups[i] = f, f"{f}-{max(j, 1)}"
            for p in ([.01, .1, .25, .3, .4, .5] if j < 4 else []):
                pid = str(len(rows)+1)
                y = int(p in (.1, .5))
                if y:
                    gt.add(pid)
                rows.append(dict(image=i, fold=f, prediction_id=pid, source_row=pid, raw_confidence=p,
                    q=1-p, oof=p, calibrated_confidence=.01, class_consistency=.5, localisation_stability=.5,
                    class_id=0, x1=0, x2=10, y1=0, y2=10, matched_gt_id_iou50=pid if y else "",
                    correct_iou50=y))
    return folds, rows, gt, groups


def checkpoints(root):
    folds, rows, gt, groups = fixture()
    one, two, three = [root/m.OUTPUT/u for m, u in zip((e4.e1, e4.e2, e4.e3), RUNS)]
    for folder in (one, two, three):
        folder.mkdir(parents=True)
    roster = one/"development_roster.csv"
    e4.a1.write(roster, [dict(image=i, component_id=g) for i, g in groups.items()])
    common = dict(e1_commit=e4.e2.E1_COMMIT, original_fold_sha256=e4.e1.FINGERPRINT,
        exported_fold_sha256="synthetic", fold_beta=[dict(validation_fold=f,
        model=dict(method="Beta", parameters=[1., 1., 0.])) for f in range(5)])
    for r in rows:
        r["q"] = 1-e4.a1.beta.apply_calibrator(common["fold_beta"][0]["model"], [r["raw_confidence"]])[0]
    hashes = {roster.relative_to(root).as_posix(): e4.b1.digest(roster)}
    population, misses = [], []
    for t in (.01, .1, .25, .4, .5):
        selected = [r for r in rows if r["raw_confidence"] >= t]
        correct = sum(r["correct_iou50"] for r in selected)
        n = len(selected)
        m = dict(threshold=t, already_missed=1, threshold_induced=40-correct, missed_gt=41-correct)
        misses.append(m)
        population.append(dict(**m, crops=100, eligible=20, empty=80, retained=n, correct=correct,
            incorrect=n-correct, error_prevalence=(n-correct)/n, precision=correct/n,
            gt=41, unique_matched=correct, recall=correct/41))
    e4.a1.write(two/"population_recall.csv", population)
    e4.a1.write(two/"missed_decomposition.csv", misses)
    outputs = {p.name: e4.b1.digest(p) for p in two.iterdir()}
    e4.write_json(two/"verification.json", dict(status="PASS", historical_replay="PASS"))
    e4.write_json(two/"provenance.json", dict(**common, commit=e4.e3.E2_COMMIT, run_uuid=RUNS[1],
                  e1_run=RUNS[0], input_sha256=hashes, output_sha256=outputs))
    previous = {p.relative_to(root).as_posix(): e4.b1.digest(p) for p in two.glob("*.json")}
    source = e4.e3.source_identity(Path(__file__).resolve().parents[1])["source_sha256"]
    e4.write_json(three/"provenance.json", dict(**common, commit=e4.E3_COMMIT, run_uuid=RUNS[2],
                  e1_run=RUNS[0], e2_run=RUNS[1], e2_commit=e4.e3.E2_COMMIT,
                  input_sha256={**hashes, **previous}, source_sha256=source))
    e4.write_json(three/"verification.json", dict(historical_integrity="PASS", execution="PASS"))
    e4.write_json(three/"screening.json", dict(scientific_improvement="FAIL"))

    def synthetic_e1(checkout, run, meta, report):
        e4.check(run == RUNS[0], "Wrong E1")
        e4.e2.fingerprint(roster, hashes[roster.relative_to(root).as_posix()])
        meta.update(**common, input_sha256=hashes.copy())
        return folds, rows, gt, {}, []
    return synthetic_e1, two, three


class MissedReferralTests(unittest.TestCase):
    def test_reference_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            loader, two, three = checkpoints(root)
            with patch.object(e4.e2, "inputs", loader):
                self.assertEqual(len(e4.inputs(root, RUNS, {}, {})[0]), 100)
                with self.assertRaises(ValueError):
                    e4.inputs(root, ("../", *RUNS[1:]), {}, {})
                p = three/"provenance.json"
                original = e4.read_json(p)
                broken = dict(original, input_sha256={})
                p.write_text(json.dumps(broken))
                with self.assertRaises(KeyError):
                    e4.inputs(root, RUNS, {}, {})
                p.write_text(json.dumps(original))
                (two/"population_recall.csv").write_text("corrupt")
                with self.assertRaisesRegex(ValueError, "Fingerprint"):
                    e4.inputs(root, RUNS, {}, {})

    def test_duplicate_foreign_missing_and_boundaries(self):
        folds, rows, gt, _ = fixture()
        kept, below, targets, missed = e4.decomposition(rows, gt, .4)
        self.assertEqual(min(r["raw_confidence"] for r in kept), .4)
        self.assertEqual({r["raw_confidence"] for r in below}, {.01, .1, .25, .3})
        self.assertEqual((len(targets), missed["already_missed"]), (20, 1))
        self.assertFalse(set(targets.values()) & e4.e2.matched(kept))
        for roster, records in ((folds, rows+rows[:1]), ({}, rows),
                                (folds, [dict(rows[0], image="foreign"), *rows[1:]])):
            with self.assertRaises(ValueError):
                e4.verify_population(roster, records, gt, [], [])
        rows[7]["matched_gt_id_iou50"] = rows[1]["matched_gt_id_iou50"]
        with self.assertRaises(ValueError):
            e4.decomposition(rows, gt, .4)

    def test_feature_boundary_and_spatial(self):
        folds, rows, _, _ = fixture()
        stripped = [{k: v for k, v in r.items() if k not in
                     ("correct_iou50", "matched_gt_id_iou50", "calibrated_confidence")} for r in rows]
        group = e4.candidates(folds, [], stripped)
        self.assertEqual(group, e4.candidates(folds, [], rows))
        self.assertEqual(group["0-00"][0]["spatial"], .01)
        self.assertEqual(e4.candidates(folds, rows[:1], stripped)["0-00"][0]["spatial"], 0.)
        self.assertTrue(all(v == 0 for v in e4.crop_scores([]).values()))
        self.assertAlmostEqual(group["0-00"][0]["weighted"], .89*.01+.01*.5+.1*.5)
        ordered = e4.ordered(group["0-00"][::-1], "consistency", {})
        self.assertEqual(ordered, list("123456"))

    def test_capacity_random_and_all(self):
        tables, audit, _ = e4.evaluate(fixture(), 12)
        def selected(name):
            return [r for r in tables[name] if r["threshold"] == .4 and r["fold"] == 0 and r["budget"] == 20]
        crops = {r["method"]: r for r in selected("crop_fold_results")}
        self.assertEqual(crops[e4.RANDOM]["capture"], .2)
        self.assertEqual(crops[e4.SELECTOR]["presented"], 16)
        results = selected("candidate_fold_results")
        for limit, work in ((1, 4), (3, 12), (5, 16), ("all", 16)):
            cells = [r for r in results if r["limit"] == limit]
            self.assertEqual({r["presented"] for r in cells}, {work})
            self.assertEqual({r["reviewed_crops"] for r in cells}, {4})
            self.assertEqual(next(r for r in cells if r["method"] == "oracle")["captured"], 4)
            self.assertEqual(next(r for r in cells if r["method"] == e4.RANDOM)["captured"], work/4)
            if limit == "all":
                self.assertEqual({r["captured"] for r in cells}, {4})
        self.assertEqual(next(r for r in results if r["limit"] == 1 and r["method"] == "raw")["captured"], 0)
        self.assertTrue(all(r["matched"] for r in tables["paired_differences"]))
        self.assertTrue(all(len(r["selections"][e4.SELECTOR]) in (1, 2, 4, 5, 10, 20) for r in audit))
        self.assertEqual(e4.random_hits(4, 2, 2), (1., 1-1/6))

    def test_empty_and_undefined(self):
        tables, audit = defaultdict(list), []
        groups = {i: [] for i in range(20)}
        fixed = e4.crop_review(dict(threshold=.4, budget=20, fold=0), groups, dict.fromkeys(groups, 0),
                               tables, audit)
        self.assertEqual(fixed, [0, 1, 2, 3])
        self.assertTrue(all(r["capture"] is None and r["selected_empty"] == 4 for r in tables["crop_fold_results"]))
        for r in e4.diagnostics(.4, 0, groups, {}):
            self.assertIsNone(r["auroc"])
            self.assertIsNone(r["auprc"])
        self.assertEqual(e4.random_hits(0, 0, 0), (0, 0))

    def test_exact_shifted_oracle(self):
        counts = dict(enumerate([0, 0, 1, 3, 5, 7]))
        hits = dict(enumerate([0, 0, 0, 2, 3, 6]))
        for k in range(4):
            for chosen in itertools.combinations(counts, k):
                ids, cap, cost, best = e4.constrained(counts, hits, chosen, k)
                feasible = [sum(hits[i] for i in group) for group in itertools.combinations(counts, k)
                            if sum(counts[i] for i in group) <= cap]
                self.assertEqual(best, max(feasible))
                self.assertEqual(len(set(ids)), k)
                self.assertLessEqual(cost, cap)

    def test_component_copies_and_intervals(self):
        groups = [[0, 1, 2]]+[[j] for j in range(3, 12)]
        components = {i: g for g, group in enumerate(groups) for i in group}
        rows = {i: dict(score=1, targets=int(i in (0, 5)), delta=int(i == 0)) for i in components}
        data = dict.fromkeys(range(5), rows)
        got = e4.bootstrap(data, components, 40)
        self.assertEqual(got, e4.bootstrap(data, components, 40))
        rng = np.random.default_rng(e4.SEED)
        diffs = np.zeros(40)
        for _ in range(5):
            for j in range(40):
                ids = e4.e3.occurrences(groups, rng.integers(len(groups), size=len(groups)))
                selected = sorted(ids)[:len(ids)//5]
                all_gt = {(i, copy) for i, copy in ids if rows[i]["targets"]}
                presented = {(i, copy) for i, copy in selected if rows[i]["delta"]}
                diffs[j] += len(presented)/len(all_gt) if all_gt else np.nan
        np.testing.assert_allclose([got["lower_pp"], got["upper_pp"]], np.nanpercentile(diffs*20, [2.5,97.5]))
        self.assertEqual(got["undefined"], int(np.isnan(diffs).sum()))

    def test_primary_gates(self):
        rows = [dict(fold=f, threshold=.4, budget=20, limit=3, targets=100, calibrated_hits=50,
                     oracle_hits=52, weighted_hits=51, matched=True) for f in range(5)]
        def outcome(lower=.01):
            return e4.decision(rows, dict(lower_pp=lower))
        self.assertEqual(outcome()["scientific_improvement"], "PASS")
        self.assertEqual(outcome(0)["scientific_improvement"], "FAIL")
        rows[0]["matched"] = False
        self.assertEqual(outcome()["scientific_improvement"], "FAIL")
        rows[0].update(matched=True, oracle_hits=51)
        self.assertEqual(outcome()["feasibility"], "ineligible")
        rows[0]["targets"] = 0
        self.assertIsNone(outcome()["gain_pp"])

    def test_interval_alignment(self):
        fig = e4.interval_figure([dict(comparator="A", gain_pp=.78, lower_pp=-1.26, upper_pp=1.62),
                                  dict(comparator="B", gain_pp=.26, lower_pp=-1.38, upper_pp=1.42)])
        segments = [s for c in fig.axes[0].collections for s in c.get_segments()]
        np.testing.assert_array_equal(segments, [[[0,-1.26],[0,1.62]], [[1,-1.38],[1,1.42]]])

    def test_negative_archive_and_failure_isolation(self):
        real = e4.evaluate
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), \
                patch.object(e4, "source_identity", return_value={}), \
                patch.object(e4, "evaluate", side_effect=lambda data: real(data, 10)) as evaluate:
            root = Path.cwd().resolve()
            (root/e4.PROTOCOL).parent.mkdir(parents=True)
            (root/e4.PROTOCOL).write_text("Synthetic")
            loader, _, three = checkpoints(root)
            with patch.object(e4.e2, "inputs", loader):
                first = e4.attempt(root, RUNS)
                archive = first/"e4_results.zip"
                digest = e4.b1.digest(archive)
                with zipfile.ZipFile(archive) as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(json.loads(z.read("screening.json"))["scientific_improvement"], "FAIL")
                    self.assertEqual(json.loads(z.read("verification.json"))["execution"], "PASS")
                (three/"verification.json").write_text('{"execution":"FAIL","historical_integrity":"PASS"}')
                with self.assertRaises(RuntimeError):
                    e4.attempt(root, RUNS)
                failed, = set((root/e4.OUTPUT).iterdir())-{first}
                self.assertFalse((failed/"e4_results.zip").exists())
                self.assertEqual(e4.read_json(failed/"verification.json")["historical_integrity"], "FAIL")
                self.assertEqual(evaluate.call_count, 1)
                self.assertEqual(digest, e4.b1.digest(archive))
