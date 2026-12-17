"""E2 development operating thresholds and crop-only ceilings. Author: DWSH."""
import argparse
import csv
import hashlib
import io
import math
import re
import sys
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from uuid import uuid4

from scipy.stats import spearmanr

from trustpcb.common import presentation as plots
from trustpcb.supplementary import a1_a2 as a1, b1, c2, d, e1
from trustpcb.supplementary.e1 import check, unique, read_json, write_json

OUTPUT = Path("outputs/supplementary/e2")
E1_COMMIT = "e3b92c0d8c63347efe61f237e1a6cb8161efc869"
THRESHOLDS = (.01, .10, .25, .40, .50)
BUDGETS = (5, 10, 20)
FOLDS = tuple(range(5))
BASELINES = {"count": ("count", "count")}
for name, risk in zip(("confidence", "v1"), a1.INPUTS):
    for agg in ("sum", "max"):
        BASELINES[f"{name}_{agg}"] = (risk, agg)
METHODS = (*BASELINES, "oracle")
TYPES = ("duplicate", "wrong_class", "localisation", "partial_background", "pure_background")
EXPORTS = ("fold_assignments.csv", "development_roster.csv", "ground_truth.csv",
           "verification.json", "matching_protocol.md")
HISTORICAL = (a1.OUTPUT/"provenance.json", c2.OUTPUT/"provenance.json",
              a1.OUTPUT/"fold_results.csv", c2.OUTPUT/"prediction_metrics.csv")
SUMMARY = a1.OUTPUT/"method_budget.csv"


def ratio(n, denominator, scale=1):
    return scale*n/denominator if denominator else None


def fingerprint(path, expected):
    check(b1.digest(path) == expected, f"Fingerprint differs for {path.name}")


def assignments(mapping, roster, expected, components, digest):
    lookup = unique(mapping, lambda r: r["image"])
    records = unique(roster, lambda r: r["image"])
    check(lookup.keys() == records.keys() and set(mapping[0]) == {"image", "fold"},
          "E1 crop coverage or fold schema differs")
    groups, folds = {}, {}
    # Re-serialize in historical roster order without assigning any new folds.
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("image", "fold_id", "component_id"))
    for image, row in records.items():
        f, group = int(row["fold"]), row["component_id"]
        check(group and lookup[image]["fold"] == row["fold"] and f in range(len(expected)),
              "Invalid fold or component")
        check(groups.setdefault(group, f) == f, "Component crosses folds")
        folds[image] = f
        writer.writerow((image, f, group))
    check(len(groups) == components and Counter(folds.values()) ==
          {f: v[0] for f, v in enumerate(expected)}, "Fold population differs")
    check(hashlib.sha256(buffer.getvalue().encode()).hexdigest() == digest,
          "Original fold membership fingerprint differs")
    return folds


def geometry(row):
    box = tuple(float(row[k]) for k in e1.analysis.BOX_KEYS)
    cls = int(row["class_id"])
    check(cls in e1.analysis.rq2_detector_training.NAMES and all(map(math.isfinite, box))
          and box[2] > box[0] and box[3] > box[1], "Invalid class or box")
    return cls, box


def validate_objects(roster, gt, predictions):
    objects = unique(gt, lambda r: r["gt_id"])
    images = unique(roster, lambda r: r["image"])
    by_image = {i: [] for i in images}
    for obj in gt:
        image = obj["image"]
        check(image in images and all(obj[k] == images[image][k] and int(obj[k]) > 0
              for k in ("image_width", "image_height")), "GT membership or dimensions differ")
        by_image[image].append(geometry(obj))
    counts = Counter(r["image"] for r in predictions)
    for image, info in images.items():
        check(int(info["prediction_count"]) == counts[image] and
              int(info["ground_truth_count"]) == len(by_image[image]) and
              re.fullmatch("[0-9a-f]{64}", info["label_sha256"]), "Roster evidence differs")
    unique(predictions, lambda r: r["source_row"])
    for row in predictions:
        cls, box = geometry(row)
        target, status = row["matched_gt_id_iou50"], row["status_iou50"]
        check(row["prediction_id"] == e1.source_id(row) and int(row["source_row"]) > 0 and
              float(row["confidence"]) == row["raw_confidence"] and
              int(row["correct_at_iou50"]) == row["correct_iou50"], "Prediction identity differs")
        if row["correct_iou50"]:
            check(status == "matched" and target in objects and objects[target]["image"] == row["image"],
                  "Missing or foreign GT match")
            label, truth = geometry(objects[target])
            check(label == cls and e1.analysis.iou(box, truth) >= .5, "Invalid historical GT match")
        else:
            check(not target and status in ("duplicate", "unmatched"), "Invalid error status")
    return set(objects), by_image


def inputs(root, run_id, provenance, report):
    check(re.fullmatch("[0-9a-f]{32}", run_id), "Supply an explicit E1 UUID in hex")
    folder = root/e1.OUTPUT/run_id
    check(folder.resolve() == folder, "Redirected E1 run")
    paths = [folder/name for name in (*EXPORTS, "provenance.json")]
    paths += [root/p for p in (*HISTORICAL, SUMMARY, a1.risk.INPUT)]
    check(all(p.resolve() == p for p in paths), "Redirected input")
    hashes = {p.relative_to(root).as_posix(): b1.digest(p) for p in paths}
    provenance["input_sha256"] = hashes
    meta = read_json(folder/"provenance.json")
    check(meta["run_uuid"] == run_id and meta["commit"] == E1_COMMIT and
          meta["original_fold_sha256"] == meta["fold_reference"] == e1.FINGERPRINT and
          meta["manifest_sha256_lf"] == e1.analysis.raw.MANIFEST_SHA, "E1 identity differs")
    for name in EXPORTS:
        fingerprint(folder/name, meta["export_sha256"][name])
    for p in HISTORICAL:
        fingerprint(root/p, meta["reference_hashes"][p.as_posix()])
    for path in e1.FOLD_PATHS:
        check(meta["reference_hashes"][path.as_posix()] == e1.FINGERPRINT, "E1 fold source differs")
    fingerprint(root/a1.risk.INPUT, meta["input_hashes"][a1.risk.INPUT])
    history = read_json(folder/"verification.json")
    check(history["status"] == "PASS" and history["matching"]["source_level"], "E1 replay incomplete")
    ap, cp = [read_json(root/p) for p in HISTORICAL[:2]]
    check(ap["fold_sha256"] == cp["fold_sha256"] == e1.FINGERPRINT and
          [ap["commit"], cp["commit"]] == meta["reference_commits"] and
          ap["input_hashes"] == cp["input_hashes"] == meta["input_hashes"] and
          cp["fold_beta"] == meta["fold_beta"], "Historical provenance differs")
    fingerprint(root/HISTORICAL[2], cp["a1_reference_sha256"])
    roster = a1.read(folder/"development_roster.csv")
    folds = assignments(a1.read(folder/"fold_assignments.csv"), roster, e1.EXPECTED, 817, e1.FINGERPRINT)
    rows = a1.risk.validate_rows(list(folds), a1.read(root/a1.risk.INPUT))
    gt, boxes = validate_objects(roster, a1.read(folder/"ground_truth.csv"), rows)
    counts = e1.population(folds, rows, e1.EXPECTED)
    report["folds"] = counts
    check(sum(r["correct"] for r in counts) == 1513 and sum(r["incorrect"] for r in counts) == 5618,
          "Baseline prediction counts differ")
    check(counts == history["folds"] and len(gt) == history["ground_truth"]["objects"] == 1617 and
          history["matching"]["matched_rows"] == len(rows), "E1 population differs")
    first = unique(ap["fold_beta"], lambda r: (r["fold"],))
    check(set(first) == {(f,) for f in FOLDS} and all(
        first[r["validation_fold"],]["model"] == r["model"] and
        first[r["validation_fold"],]["training_predictions"] == r["training_predictions"]
        for r in meta["fold_beta"]), "A1 Beta evidence differs")
    provenance.update(e1_commit=meta["commit"], e1_source_sha256=meta["source_sha256"],
                      fold_beta=meta["fold_beta"], original_fold_sha256=e1.FINGERPRINT,
                      exported_fold_sha256=meta["export_sha256"]["fold_assignments.csv"],
                      reference_commits=meta["reference_commits"])
    scored = cross_fitted(rows, folds, meta["fold_beta"])
    return folds, scored, gt, boxes, [a1.read(root/p) for p in (*HISTORICAL[2:], SUMMARY)]


def cross_fitted(rows, folds, fits):
    """Apply each frozen model once. Only raw confidence and stability enter the scores."""
    unique(rows, lambda r: r["prediction_id"])
    lookup = unique(fits, lambda r: (r["validation_fold"],))
    check(set(folds.values()) == set(FOLDS) and set(lookup) == {(f,) for f in FOLDS},
          "Incomplete Beta scopes")
    scored = []
    for f in FOLDS:
        fit = lookup[f,]
        held = [r for r in rows if folds[r["image"]] == f]
        model = fit["model"]
        check(held and fit["training_folds"] == sorted(set(FOLDS)-{f}) and
              fit["training_predictions"] == len(rows)-len(held) and
              fit["validation_predictions"] == len(held) and model["method"] == "Beta" and
              len(model["parameters"]) == 3 and all(map(math.isfinite, model["parameters"])),
              f"Invalid calibration scope in fold {f}")
        probabilities = a1.beta.apply_calibrator(model, [r["raw_confidence"] for r in held])
        signals = [dict(calibrated_confidence=float(p), **{k: r[k] for k in c2.SIGNALS})
                   for r, p in zip(held, probabilities, strict=True)]
        matrix = a1.fusion.component_matrix(signals)
        weighted = a1.fusion.weighted_risk(matrix, b1.V1)
        for row, q, v in zip(held, matrix[:, 0], weighted, strict=True):
            scored.append(dict(row, fold=f, q=float(q), v1=float(v)))
    check(len(scored) == len(rows), "Incomplete out-of-fold predictions")
    return scored


def review(images, rows, tau, fold):
    grouped = {i: [] for i in images}
    for row in rows:
        grouped[row["image"]].append(row)
    counts = {i: len(group) for i, group in grouped.items()}
    errors = {i: sum(1-r["correct_iou50"] for r in group) for i, group in grouped.items()}
    scores = {"count": counts, "oracle": errors}
    for prefix, key in (("confidence", "q"), ("v1", "v1")):
        for i, group in grouped.items():
            values = [r[key] for r in group]
            scores.setdefault(prefix+"_sum", {})[i] = math.fsum(values)
            scores.setdefault(prefix+"_max", {})[i] = max(values, default=-math.inf)
    eligible = sum(n > 0 for n in counts.values())
    results, selections = [], {}
    for b in BUDGETS:
        k = min(len(images)*b//100, eligible)
        ceiling = sum(sorted(errors.values(), reverse=True)[:k])
        for method in METHODS:
            ids = d.referrals(scores[method], counts, b)
            m = a1.workload(images, scores[method], counts, errors, b)
            check(len(ids) == m["reviewed_crops"] == k and
                  sum(errors[i] for i in ids) == m["captured"] <= ceiling and
                  (method != "oracle" or m["captured"] == ceiling), "Budget or oracle violation")
            selections[method, b] = set(ids)
            results.append(dict(threshold=tau, fold=fold, budget=b, method=method,
                                eligible=eligible, empty=len(images)-eligible, retained=len(rows),
                                workload_percent=ratio(m["reviewed_predictions"], len(rows), 100), **m))
    return results, selections


def by_fold(folds, rows, tau):
    results, matches = [], []
    for f in FOLDS:
        images = [i for i in folds if folds[i] == f]
        records, selection = review(images, [r for r in rows if r["fold"] == f], tau, f)
        results.extend(records)
        for b in BUDGETS:
            matches.append(dict(fold=f, budget=b, symmetric_difference=len(
                selection["confidence_sum", b] ^ selection["v1_sum", b])))
    return results, matches


def replay(rows, results, matches, references, report):
    folds, metrics, summary = references
    known = {("count", "count")} | {(risk, agg) for risk in a1.INPUTS for agg in a1.AGG}
    def index(table, keys):
        check(all((r["risk"], r["aggregation"]) in known for r in table), "Unknown A1 method")
        return unique(table, lambda r: (r["risk"], r["aggregation"], *(int(r[k]) for k in keys)))
    refs = index(folds, ("fold", "budget"))
    totals = index(summary, ("budget",))
    auc = unique([r for r in metrics if int(r["views"]) == 0], lambda r: (int(r["fold"]),))
    check(set(refs) == {(*m, f, b) for m in known for f in FOLDS for b in BUDGETS} and
          set(totals) == {(*m, b) for m in known for b in BUDGETS} and
          set(auc) == {(f,) for f in FOLDS}, "Incomplete historical references")
    actual = [dict(r, risk=BASELINES[r["method"]][0], aggregation=BASELINES[r["method"]][1])
              for r in results if r["method"] != "oracle"]
    expected = {(f, b) for f in FOLDS for b in BUDGETS}
    check(set(unique(matches, lambda r: (r["fold"], r["budget"]))) == expected and
          all(r["symmetric_difference"] == 0 for r in matches), "Sum selections differ or incomplete")
    check(set(unique(actual, lambda r: (r["fold"], r["budget"], r["method"]))) ==
          {(*pair, m) for pair in expected for m in BASELINES}, "Incomplete baseline replay")
    report.update(sum_selection_checks=matches, differences=[], auroc_deltas={})
    fields = ("crops", "reviewed_crops", "actual_percent", "reviewed_predictions", "captured",
              "total_errors", "capture", "yield_rate", "remaining_errors", "automatic_predictions", "residual_rate")
    def compare(row, ref, keys, identity):
        deltas = {}
        for k in keys:
            v = row[k]
            if v is None:
                check(ref[k] == "", f"Undefined metric mismatch {identity} {k}")
                continue
            delta = v - (int(ref[k]) if isinstance(v, int) else float(ref[k]))
            check(math.isfinite(delta) and abs(delta) <= (0 if isinstance(v, int) else 1e-12),
                  f"Replay mismatch {identity} {k} delta={delta}")
            deltas[k] = delta
        report["differences"].append(dict(identity=identity, deltas=deltas))
    for r in actual:
        key = (r["risk"], r["aggregation"], r["fold"], r["budget"])
        check(r["reviewed_crops"] > 0, "Empty historical selection")
        compare(r, refs[key], fields, key)
    for r in a1.summarize(actual)[0]:
        key = (r["risk"], r["aggregation"], r["budget"])
        compare(r, totals[key], r.keys()-{"risk", "aggregation", "budget"}, key)
    for f in FOLDS:
        held = [r for r in rows if r["fold"] == f]
        value = a1.risk.metrics([r["q"] for r in held], [1-r["correct_iou50"] for r in held])["auroc"]
        delta = value - float(auc[f,]["auroc"])
        check(abs(delta) <= 1e-6, f"C2 AUROC mismatch in fold {f} delta={delta}")
        report["auroc_deltas"][f] = delta
    report["historical_replay"] = "PASS"


def summarize(results, scope):
    """Exact rational arithmetic for the one- and two-point ceiling decisions."""
    summaries, ceilings = [], []
    for tau in sorted({r["threshold"] for r in results}):
        data = [r for r in results if r["threshold"] == tau]
        groups = [("pooled_ranking", "all", b) for b in BUDGETS]
        if scope == "fold":
            groups = [("fold", f, b) for f in FOLDS for b in BUDGETS]
            groups += [("fold_mean", "all", b) for b in BUDGETS]
            groups.append(("15_cell_mean", "all", "all"))
        for kind, f, b in groups:
            cells = [r for r in data if (f == "all" or r["fold"] == f)
                     and (b == "all" or r["budget"] == b)]
            key = dict(threshold=tau, scope=kind, fold=f, budget=b)
            captures = {}
            for method in METHODS:
                subset = [r for r in cells if r["method"] == method]
                check(len(subset) == {"fold_mean": 5, "15_cell_mean": 15}.get(kind, 1),
                      "Incomplete summary")
                values = [Fraction(r["captured"], r["total_errors"]) for r in subset if r["total_errors"]]
                score = mean(values) if len(values) == len(subset) else None
                captures[method] = score
                if kind in ("fold_mean", "15_cell_mean"):
                    summaries.append(dict(**key, method=method, cells=len(subset), defined=len(values),
                        capture_mean=float(score) if score is not None else None,
                        ratio_of_sums=ratio(sum(r["captured"] for r in subset),
                                            sum(r["total_errors"] for r in subset)),
                        reviewed_predictions_mean=mean(r["reviewed_predictions"] for r in subset)))
            oracle = captures["oracle"]
            strongest = max(BASELINES, key=captures.get) if oracle is not None else None
            for comparison, method in (("confidence_sum", "confidence_sum"), ("strongest", strongest)):
                gap = 100*(oracle-captures[method]) if oracle is not None else None
                check(gap is None or gap >= 0, "Oracle exceeded")
                ceilings.append(dict(**key, comparison=comparison, comparator=method,
                    oracle_capture=float(oracle) if gap is not None else None,
                    comparator_capture=float(captures[method]) if gap is not None else None,
                    headroom_pp=float(gap) if gap is not None else None,
                    one_pp_possible=gap >= 1 if gap is not None else None,
                    two_pp_available=gap >= 2 if gap is not None else None))
    return summaries, ceilings


def dominance(pairs):
    result = dict(crops=len(pairs), slope=None, intercept=None, r_squared=None, spearman=None)
    if not pairs:
        return result
    x, y = zip(*pairs)
    if len(set(x)) < 2:
        return result
    mx, my = mean(x), mean(y)
    xx = math.fsum((a-mx)**2 for a in x)
    xy = math.fsum((a-mx)*(b-my) for a, b in pairs)
    slope = xy/xx
    result.update(slope=slope, intercept=my-slope*mx)
    if len(set(y)) > 1:
        yy = math.fsum((b-my)**2 for b in y)
        result.update(r_squared=xy**2/(xx*yy), spearman=float(spearmanr(x, y).statistic))
    return result


def category(row, annotations):
    if row["status_iou50"] == "duplicate":
        return "duplicate"
    cls, box = geometry(row)
    overlaps = [(label, e1.analysis.iou(box, truth)) for label, truth in annotations]
    best = max((v for _, v in overlaps), default=0.)
    same = max((v for label, v in overlaps if label == cls), default=0.)
    if best >= .5 and same < .5:
        return "wrong_class"
    if 0 < same < .5:
        return "localisation"
    return "partial_background" if best > 0 else "pure_background"


def matched(rows):
    return set(unique([r for r in rows if r["correct_iou50"]], lambda r: r["matched_gt_id_iou50"]))


def misses(gt, original, current):
    check(current <= original <= gt, "GT match set differs")
    already, induced = gt-original, original-current
    check(not already & induced and already | induced == gt-current, "Incomplete missed GT decomposition")
    return dict(already_missed=len(already), threshold_induced=len(induced), missed_gt=len(gt-current))


def retained(rows, tau):
    return [r for r in rows if r["raw_confidence"] >= tau]


def evaluate(folds, rows, gt, boxes, references, report):
    original = matched(rows)
    check(original <= gt, "Foreign baseline GT")
    fold_rows, selections = by_fold(folds, rows, THRESHOLDS[0])
    replay(rows, fold_rows, selections, references, report)
    tables = defaultdict(list)
    previous = original
    for tau in THRESHOLDS:
        kept = retained(rows, tau)
        if tau != THRESHOLDS[0]:
            fold_rows, _ = by_fold(folds, kept, tau)
        tables["fold_results"].extend(fold_rows)
        tables["pooled_results"].extend(review(list(folds), kept, tau, "all")[0])
        current = matched(kept)
        check(current <= previous, "Non-nested GT matches")
        previous = current
        missed = misses(gt, original, current)
        tables["missed_decomposition"].append(dict(threshold=tau, **missed))
        counts = Counter(r["image"] for r in kept)
        incorrect = [r for r in kept if not r["correct_iou50"]]
        errors = Counter(r["image"] for r in incorrect)
        tables["population_recall"].append(dict(threshold=tau, crops=len(folds), eligible=len(counts),
            empty=len(folds)-len(counts), retained=len(kept), correct=len(current), incorrect=len(incorrect),
            error_prevalence=ratio(len(incorrect), len(kept)), precision=ratio(len(current), len(kept)),
            gt=len(gt), unique_matched=len(current), recall=ratio(len(current), len(gt)), **missed))
        for population, images in (("nonempty", counts), ("all", folds)):
            stats = dominance([(counts[i], errors[i]) for i in images])
            tables["count_dominance"].append(dict(threshold=tau, population=population, **stats))
        types = Counter(category(r, boxes[r["image"]]) for r in incorrect)
        check(sum(types[k] for k in TYPES) == len(incorrect), "Incomplete taxonomy")
        for kind in TYPES:
            tables["error_taxonomy"].append(dict(threshold=tau, category=kind,
                count=types[kind], fraction=ratio(types[kind], len(incorrect))))
    tables["method_budget"], ceilings = summarize(tables["fold_results"], "fold")
    tables["oracle_headroom"] = ceilings + summarize(tables["pooled_results"], "pooled")[1]
    report["historical_ceiling"] = next(r for r in ceilings if r["threshold"] == .01
        and r["scope"] == "15_cell_mean" and r["comparison"] == "confidence_sum")
    return tables


METHODOLOGY = """# E2 operating thresholds and oracle ceiling

Author: DWSH

Development only. Threshold the same post-NMS stream inclusively on raw confidence.
Removing lower scores preserves the greedy, descending-confidence, source-row-tied
prefix including whole ties. Keep its historical class-aware IoU >= 0.50 labels.
Apply each saved four-fold Beta fit once to the excluded fold with historical clipping.
Count retained predictions or aggregate by sum or maximum of q = 1 - calibrated
probability or V1 = (89q + 1 - class consistency + 10(1 - localisation stability))/100.

Rank nonempty crops by descending score then ascending original image ID.
Review min(nonempty, floor(all crops * budget / 100)). Capture is referred errors
over all retained errors. Yield divides by reviewed predictions. Residual rate
divides remaining errors by automatic predictions. Workload and actual percent
use retained predictions and all crops respectively. These simulate exposure,
without assuming successful correction or measuring human time.

Fold means and the 15-cell mean weight cells equally. Ratio of sums uses the same
fold selections and repeats denominators across budgets in the 15-cell summary.
Pooled ranking instead ranks once across the full development roster per budget.
Blank ratios and JSON null denote undefined values. Any undefined cell makes
the corresponding equal-weight mean undefined.

Oracle ranks by retained errors. Headroom in percentage points is 100 times
oracle capture minus comparator capture on the same scale. Strongest means the
best of the five fixed baselines at the reported scope (first in provenance on
ties), selected descriptively after aggregation. A one-point ceiling permits that
gain mathematically under crop budgets alone. No prediction-workload constraint
or deployable improvement is implied.

Precision divides correct by retained. Recall divides unique matched objects by
all verified GT. Already missed means unmatched at 0.01. Induced misses are lost
baseline matches. Neither group counts as recovered. In-sample OLS with intercept
and Spearman describe count versus incorrect count for nonempty and all crops.
Constant count leaves the regression undefined. Constant errors leave R² and
correlation undefined.

Error composition uses continuous unclipped boxes and the first applicable rule.
Historical duplicate, any-class IoU >= 0.50 without same-class IoU >= 0.50,
same-class IoU in (0, 0.50), remaining positive overlap, then zero overlap.
These are geometric categories, not causal diagnoses. Results are exploratory.
"""


def figures(folder, tables):
    def panel(name, ylabel, series):
        fig, ax = plots.figure("Raw confidence threshold", ylabel, size=(7.6, 4.6))
        for (label, values), style in zip(series.items(), plots.STYLES.values()):
            plots.plot_series(ax, THRESHOLDS, values,
                              plots.SeriesStyle(label, style.color, style.marker, style.line))
        ax.set_xticks(THRESHOLDS)
        ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
        data = [dict(threshold=t, **{k: v[i] for k, v in series.items()}) for i, t in enumerate(THRESHOLDS)]
        plots.export_report(folder/name, fig, data, precision={k: 4 for k in series})
    panel("headroom", "Mean headroom vs confidence sum (pp)",
          {f"{b}% budget": [r["headroom_pp"] for r in tables["oracle_headroom"]
            if r["scope"] == "fold_mean" and r["comparison"] == "confidence_sum" and r["budget"] == b]
           for b in BUDGETS})
    panel("performance", "Proportion", {k.title(): [r[k] for r in tables["population_recall"]]
                                       for k in ("precision", "recall")})
    panel("dominance", "In-sample R²", {k.title(): [r["r_squared"] for r in tables["count_dominance"]
          if r["population"] == k] for k in ("nonempty", "all")})
    panel("composition", "Fraction of retained errors",
          {k.replace("_", " ").title(): [r["fraction"] for r in tables["error_taxonomy"]
           if r["category"] == k] for k in TYPES})


def archive(folder):
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    temp = folder/"e2_results.partial"
    with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(folder).as_posix())
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None and len(z.namelist()) == len(files), "Archive integrity failure")
    temp.rename(folder/"e2_results.zip")


def source_identity(root):
    identity = e1.source_identity(root)
    for module in (sys.modules[__name__], d, plots, a1.fusion):
        path = Path(module.__file__).resolve()
        identity["source_sha256"][path.relative_to(root).as_posix()] = b1.digest(path)
    return identity


def attempt(root, run_id):
    folder = root/OUTPUT/uuid4().hex
    check(folder.resolve() == folder, "Redirected E2 destination")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(folder.relative_to(root), flush=True)
    report = dict(status="FAIL", historical_replay="pending", stage="inputs")
    provenance = dict(author="DWSH", run_uuid=folder.name, e1_run=run_id, thresholds=THRESHOLDS,
        budgets=BUDGETS, methods=METHODS, weights=b1.V1, beta_epsilon=a1.beta.EPSILON,
        python=sys.version.split()[0], tolerances=dict(counts=0, referral=1e-12, auroc=1e-6),
        definitions="methodology.md", summary_reference="A1 method_budget hashed here and checked numerically")
    try:
        provenance.update(source_identity(root))
        provenance["packages"] = {k: version(k) for k in ("numpy", "scipy", "matplotlib")}
        (folder/"methodology.md").write_text(METHODOLOGY, encoding="utf-8")
        evidence = inputs(root, run_id, provenance, report)
        report["stage"] = "replay and threshold evaluation"
        tables = evaluate(*evidence, report)
        check(report["historical_replay"] == "PASS", "Incomplete replay")
        report["stage"] = "export"
        for name, data in tables.items():
            a1.write(folder/(name+".csv"), data)
        figures(folder.relative_to(root), tables)
        for name, digest in provenance["input_sha256"].items():
            fingerprint(root/name, digest)
        provenance["output_sha256"] = {p.relative_to(folder).as_posix(): b1.digest(p)
                                       for p in folder.rglob("*") if p.is_file()}
        write_json(folder/"provenance.json", provenance)
        report.update(status="PASS", stage="complete")
        write_json(folder/"verification.json", report)
        archive(folder)
    except Exception as exc:
        report.update(status="FAIL", error_type=type(exc).__name__,
                      reason=str(exc).replace(str(root), "<checkout>") if isinstance(exc, (ValueError, KeyError))
                      else "Evidence unavailable or processing failed")
        if isinstance(exc, FileNotFoundError) and exc.filename:
            report["missing_file"] = Path(exc.filename).name
        if report["historical_replay"] == "pending":
            report["historical_replay"] = "blocked or failed"
        failure = folder/"verification.json"
        if failure.exists():
            failure.rename(folder/"pre_archive.json")
        write_json(failure, report)
        if not (folder/"provenance.json").exists():
            write_json(folder/"provenance.json", provenance)
        raise RuntimeError("E2 FAIL: inspect private verification.json") from None
    print("E2 PASS", (folder/"e2_results.zip").relative_to(root))
    return folder


def run(run_id):
    root = e1.find_project_root()
    if sys.platform != "linux" or Path.cwd() != root or Path(sys.prefix).resolve() != (root/".conda").resolve():
        raise RuntimeError("Use the DICC project Conda interpreter from the repository root")
    check(re.fullmatch("[0-9a-f]{32}", run_id), "Expected E1 run UUID in hex")
    attempt(root, run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1-run", required=True)
    run(parser.parse_args().e1_run)
