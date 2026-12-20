"""Synthetic verification of E3. Author: DWSH."""
import copy
import itertools
import json
import tempfile
import unittest
import zipfile
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np

from trustpcb.supplementary import d, e2, e3


def fixture(flip=None):
    rows, folds = [], []
    for f in range(5):
        for j in range(20):
            image = f"{f}-{j:02}"
            folds.append(dict(image=image, fold_id=f, component_id=f"{f}/{max(1,j)}"))
            for p in range(j % 5):
                y = int((j+p+f) % 3 != 0)
                rows.append(dict(image=image, prediction_id=f"{image}#{p}", correct_iou50=1-y if f == flip else y,
                    raw_confidence=(.1, .25, .4, .5, .8)[(j+p) % 5], calibrated_confidence=.99,
                    class_consistency=.6+.05*p, localisation_stability=.8))
    return d.Population([r["image"] for r in folds], rows, folds), folds


def evidence(pop, folds, historical):
    frozen = {r["outer_fold"]: r["models"] for r in historical["nested_fits"]}
    beta = {tuple(r["training_folds"]): r["model"] for r in historical["beta_fits"]}
    groups = {r["image"]: r["component_id"] for r in folds}
    fits = [dict(validation_fold=f, training_folds=list(scope), model=beta[scope],
                 training_predictions=160, validation_predictions=40)
            for f in range(5) for scope in [tuple(sorted(d.FOLDS-{f}))]]
    rows = e2.cross_fitted(pop.rows, pop.assignment, fits)
    by_fold, pooled = [], []
    for tau in e2.THRESHOLDS:
        kept = e2.retained(rows, tau)
        by_fold.extend(e2.by_fold(pop.assignment, kept, tau)[0])
        pooled.extend(e2.review(list(pop.assignment), kept, tau, "all")[0])
    refs = e3.controls(pop.assignment, rows, by_fold, pooled, [])
    return pop, folds, groups, frozen, beta, refs


class PlottingTests(unittest.TestCase):
    def test_uncertainty_endpoints_by_comparator(self):
        rows = [dict(comparator="refit_D1", gain_pp=.78, lower_pp=-1.26, upper_pp=1.62),
                dict(comparator="confidence_sum", gain_pp=.26, lower_pp=-1.38, upper_pp=1.42)]
        summary = [dict(threshold=t, budget=e3.BUDGET, method=m, capture_mean=.5, reviewed_predictions_mean=10)
                   for t in e3.THRESHOLDS for m in (e3.CANDIDATE, *e3.COMPARATORS, "transfer_D4")]
        with patch.object(e3.plots, "export_report") as export:
            e3.figures(Path("synthetic"), dict(method_budget=summary, bootstrap_summary=rows))
        fig, = [call.args[1] for call in export.call_args_list if call.args[0].name == "uncertainty"]
        with tempfile.TemporaryDirectory() as tmp:
            fig.savefig(Path(tmp)/"uncertainty.png")
        ax = fig.axes[0]
        self.assertEqual(list(ax.lines[-1].get_xdata()), ["Refitted D1", "Confidence sum"])
        np.testing.assert_array_equal(ax.lines[-1].get_ydata(), [.78, .26])
        segments = [s for collection in ax.collections for s in collection.get_segments()]
        np.testing.assert_array_equal(segments, [[[0, -1.26], [0, 1.62]], [[1, -1.38], [1, 1.42]]])


class ReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pop, cls.folds = fixture()
        cls.best = dict.fromkeys(range(5), "sum")
        cls.saved = json.loads(json.dumps(e3.historical(cls.pop, cls.best)))
        cls.data = evidence(cls.pop, cls.folds, cls.saved)

    def test_complete_replay(self):
        audit = []
        saved = copy.deepcopy(self.saved)
        for name in ("outer_crops", "paired_differences", "fold_budget"):
            saved[name] = [{k: "" if v is None else str(v) for k, v in row.items()} for row in saved[name]]
        frozen, beta = e3.replay(self.pop, self.folds, self.best, saved, audit)
        self.assertEqual(len(frozen), 5)
        self.assertEqual(len(beta), 25)
        self.assertEqual(sum(r["reference"] == "fold_budget" for r in audit), 165)
        self.assertEqual(sum(r["reference"] == "outer_crops" for r in audit), 1100)

    def test_partial_duplicate_or_modified_references(self):
        with patch.object(e3, "historical", return_value=self.saved):
            for name in self.saved:
                for change in ("missing", "duplicate", "field"):
                    bad = copy.deepcopy(self.saved)
                    if change == "missing":
                        bad[name].pop()
                    elif change == "duplicate":
                        bad[name].append(bad[name][0])
                    else:
                        bad[name][0]["extra"] = 1
                    with self.assertRaises(ValueError):
                        e3.replay(self.pop, self.folds, self.best, bad, [])
            bad = copy.deepcopy(self.saved)
            bad["nested_fits"][0]["models"]["D4"]["penalty"] += 1e-14
            with self.assertRaises(ValueError):
                e3.replay(self.pop, self.folds, self.best, bad, [])

    def test_frozen_scores_and_clipping(self):
        models = copy.deepcopy(self.data[3][0])
        features, _ = self.pop.scored(d.FOLDS-{0}, 0)
        with patch.object(d, "fit_ridge", side_effect=AssertionError):
            actual = e3.transfer(models, features)
            for r in self.saved["outer_crops"]:
                if r["fold"] == 0 and r["method"] in models:
                    raw, scores = actual[r["method"]]
                    self.assertEqual((raw[r["image"]], scores[r["image"]]), (r["raw_score"], r["score"]))
            models["D0"].update(intercept=-5., coefficients=[0.])
            raw, bounded = e3.transfer(models, features)["D0"]
            self.assertEqual((raw["0-01"], bounded["0-01"], raw["0-00"]), (-5., 0., 0.))

    def test_beta_scopes_threshold_and_isolation(self):
        pop = e3.ThresholdPopulation(self.pop, self.folds, self.data[4], .25)
        self.assertTrue(any(r["raw_confidence"] == .25 for r in pop.rows))
        self.assertLess(len(pop.rows), len(self.pop.rows))
        with patch.object(d.a1.beta, "fit_calibrator", side_effect=AssertionError):
            predicted, fit = d.learned_fold(pop, 0)
        self.assertTrue(all(0 not in scope and held not in scope for scope, held in pop.cache))
        self.assertEqual(pop.fits, self.pop.fits)
        with self.assertRaises(ValueError):
            e3.ThresholdPopulation(self.pop, self.folds, {}, .25).scored({1, 2}, 0)
        for f in (0, 1):
            changed, _ = fixture(f)
            d.learned_fold(changed, 0)
            other = e3.ThresholdPopulation(changed, self.folds, changed.fits, .25)
            scores, new = d.learned_fold(other, 0)
            if f == 0:
                self.assertEqual((predicted, fit), (scores, new))
            else:
                def inner(record):
                    return [{k: v for k, v in r.items() if k != "objective"} for r in record["inner_fits"]
                            if r["validation_fold"] == 1]
                self.assertEqual(inner(new), inner(fit))

    def test_penalty_ties_and_referral_order(self):
        pop = e3.ThresholdPopulation(self.pop, self.folds, self.data[4], .25)
        with patch.object(d, "objective", return_value=d.Fraction(1, 2)):
            _, fit = d.learned_fold(pop, 1)
        self.assertTrue(all(r["penalty"] == max(d.LAMBDAS) for r in fit["models"].values()))
        counts = dict.fromkeys(reversed(range(20)), 0)
        counts.update({1: 1, 2: 1, 3: 1})
        self.assertEqual(d.referrals(counts, counts, 10), [1, 2])

    def test_random_and_undefined(self):
        counts = dict.fromkeys(range(20), 0)
        counts.update({0: 3, 1: 1})
        row = e3.random_control(counts, {0: 2, 1: 0}, 5)
        self.assertEqual((row["capture"], row["reviewed_predictions"], row["captured"]), (.5, 2, 1))
        empty = e3.random_control({"a": 0}, {"a": 0}, 20)
        for key in ("capture", "yield_rate", "residual_rate"):
            self.assertIsNone(empty[key])

    def test_exact_oracle(self):
        counts = dict(enumerate([0, 1, 2, 3, 5, 8, 10]))
        errors = dict(enumerate([0, 0, 2, 1, 4, 6, 9]))
        for k in (1, 2, 3):
            for comparator in itertools.combinations(range(1, 7), k):
                ids, report = e3.ceiling(counts, errors, comparator, k)
                candidates = [sum(errors[i] for i in s) for s in itertools.combinations(range(1, 7), k)
                              if sum(counts[i] for i in s) <= report["cap"]]
                self.assertEqual(report["constrained_captured"], max(candidates))
                self.assertEqual(len(set(ids)), k)
                self.assertGreaterEqual(report["headroom_pp"], 0)
        for bad in ([1, 1], [0, 1], [1]):
            with self.assertRaises(ValueError):
                e3.ceiling(counts, errors, bad, 2)

    def test_component_bootstrap_against_explicit_copies(self):
        counts = dict.fromkeys(range(12), 1)
        counts[0] = 0
        groups = [[0, 1, 2]]+[[i] for i in range(3, 12)]
        components = {i: g for g, members in enumerate(groups) for i in members}
        errors = {i: int(i in (1, 2, 6, 9)) for i in counts}
        scores = {e3.CANDIDATE: errors, **dict.fromkeys(e3.COMPARATORS, counts)}
        data = dict.fromkeys(range(5), (counts, errors, scores))
        actual = e3.bootstrap(data, components, 50)
        self.assertEqual(actual, e3.bootstrap(data, components, 50))
        rng = np.random.default_rng(e3.SEED)
        delta = np.zeros(50)
        for _ in range(5):
            for j in range(50):
                members = e3.occurrences(groups, rng.integers(len(groups), size=len(groups)))
                self.assertEqual(len(set(members)), len(members))
                n = {key: counts[key[0]] for key in members}
                total = sum(errors[i] for i, _ in members)
                def capture(method):
                    values = {key: scores[method][key[0]] for key in members}
                    return sum(errors[i] for i, _ in d.referrals(values, n, 20))
                delta[j] += (capture(e3.CANDIDATE)-capture("refit_D1"))/total if total else np.nan
        bounds = np.nanpercentile(delta*20, [2.5, 97.5])
        for interval in actual.values():
            np.testing.assert_allclose(bounds, [interval["lower_pp"], interval["upper_pp"]])
        empty = dict.fromkeys(range(5), (counts, dict.fromkeys(counts, 0), scores))
        self.assertEqual(e3.bootstrap(empty, components, 8)["refit_D1"]["undefined"], 8)

    def test_workload_and_feasibility(self):
        ref = "refit_D1"
        cells = {(f, m): dict(captured=51 if m == e3.CANDIDATE else 50, total_errors=100,
                 reviewed_crops=3, reviewed_predictions=105 if m == e3.CANDIDATE else 100)
                 for f in range(5) for m in (ref, e3.CANDIDATE)}
        ceilings = {(f, ref): dict(total_errors=100, constrained_captured=52) for f in range(5)}
        def decision():
            return e3.decision(ref, cells, ceilings, dict(lower_pp=.01))
        self.assertEqual(decision()["decision"], "PASS")
        cells[0, e3.CANDIDATE]["reviewed_predictions"] += 1
        self.assertEqual(decision()["decision"], "FAIL")
        ceilings[0, ref]["constrained_captured"] -= 1
        self.assertEqual(decision()["feasibility"], "ineligible")

    def test_private_negative_and_failed_runs(self):
        real = e3.evaluate
        def synthetic(data, provenance):
            tables, ids, screening = real(data, provenance, 20)
            self.assertEqual(len(tables["fold_results"]), 1125)
            self.assertEqual(len(tables["selected_penalties"]), 125)
            return tables, ids, screening
        def load(root, runs, provenance, report, audit):
            provenance["input_sha256"] = {}
            audit.append(dict(reference="synthetic"))
            return self.data
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), \
                patch.object(e3, "source_identity", return_value={"source_sha256": {}}), \
                patch.object(e3, "verified", side_effect=load) as verify, \
                patch.object(e3, "evaluate", side_effect=synthetic) as evaluate:
            root = Path.cwd()
            (root/e3.PROTOCOL).parent.mkdir(parents=True)
            (root/e3.PROTOCOL).write_text("Synthetic")
            runs = ("a"*32, "b"*32, "c"*32)
            first = e3.attempt(root, runs)
            archive = first/"e3_results.zip"
            digest = e3.b1.digest(archive)
            with zipfile.ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(json.loads(z.read("verification.json"))["execution"], "PASS")
                self.assertEqual(json.loads(z.read("screening.json"))["scientific_improvement"]["decision"], "FAIL")
            verify.side_effect = ValueError("D evidence differs")
            with self.assertRaises(RuntimeError):
                e3.attempt(root, runs)
            self.assertEqual(evaluate.call_count, 1)
            second, = set((root/e3.OUTPUT).iterdir())-{first}
            self.assertFalse((second/"e3_results.zip").exists())
            self.assertEqual(e3.read_json(second/"verification.json")["historical_integrity"], "FAIL")
            self.assertEqual(digest, e3.b1.digest(archive))
