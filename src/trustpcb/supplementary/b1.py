"""B1 development-only nested fusion screening. Author: DWSH."""
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

from trustpcb.supplementary import a1_a2 as a1

BUDGETS = a1.review.BUDGETS
V1 = (89, 1, 10)
GRID = tuple((a, b, 100-a-b) for a in range(0, 101, 5)
             for b in range(0, 101-a, 5)) + (V1,)
CONTROL = ("max", "sum", "mean")
CONFIDENCE = CONTROL + ("top2_sum", "top3_sum", "top2_mean", "top3_mean")
OUTPUT = Path("outputs/supplementary/b1")
TARGET = Fraction(1, 100)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tie_priority(weights):
    return (-sum(w > 0 for w in weights), weights[0], weights[2])


def calibrated_fold(images, rows, assignment, training, held):
    train = [r for r in rows if assignment[r["image"]] in training]
    validation = [r for r in rows if assignment[r["image"]] == held]
    model = a1.beta.fit_calibrator("Beta", [r["raw_confidence"] for r in train],
                                   [r["correct_iou50"] for r in train])
    probabilities = a1.beta.apply_calibrator(model, [r["raw_confidence"] for r in validation])
    observations = [dict(r, calibrated_confidence=float(p)) for r, p in zip(validation, probabilities)]
    roster = [i for i in images if assignment[i] == held]
    counts, errors = dict.fromkeys(roster, 0), dict.fromkeys(roster, 0)
    for r in validation:
        counts[r["image"]] += 1
        errors[r["image"]] += 1-r["correct_iou50"]
    if not sum(errors.values()):
        raise ValueError("Fold capture undefined; stop for review")
    fit = dict(training_folds=sorted(training), validation_fold=held, model=model,
               training_predictions=len(train), validation_predictions=len(validation))
    return (roster, counts, errors, [r["image"] for r in validation],
            a1.fusion.component_matrix(observations)), fit


def evaluate(data, weights, aggregations):
    roster, counts, errors, ids, components = data
    if weights is None:
        values = components[:, 0]  # Exact A1 confidence-only arithmetic.
    else:
        values = a1.fusion.weighted_risk(components, weights)
    groups = defaultdict(list)
    for image, value in zip(ids, values):
        groups[image].append(float(value))
    scores = {agg: {} for agg in aggregations}
    for image, group in groups.items():
        top = a1.aggregates(group) if any(a.startswith("top") for a in aggregations) else {}
        for agg in aggregations:
            if agg in top:
                value = top[agg]
            elif agg == "sum":
                value = math.fsum(group)
            elif agg == "mean":
                value = statistics.mean(group)
            else:
                value = max(group)
            scores[agg][image] = value
    return {agg: [a1.workload(roster, table, counts, errors, b) for b in BUDGETS]
            for agg, table in scores.items()}


def objective(metrics):
    return statistics.mean(Fraction(r["captured"], r["total_errors"]) for r in metrics)


def nested_fold(images, rows, assignment, outer, candidates=GRID):
    training = set(range(5)) - {outer}
    objectives = defaultdict(Fraction)
    confidence = defaultdict(Fraction)
    fits = []
    for inner in sorted(training):
        data, fit = calibrated_fold(images, rows, assignment, training-{inner}, inner)
        fits.append(fit)
        for agg, metrics in evaluate(data, None, CONFIDENCE).items():
            confidence[agg] += objective(metrics)/4
        for w in candidates:
            for agg, metrics in evaluate(data, w, ("sum", "mean")).items():
                objectives[agg, w] += objective(metrics)/4
    selected = {agg: max(candidates, key=lambda w: (objectives[agg, w], tie_priority(w)))
                for agg in ("sum", "mean")}
    strongest = max(CONFIDENCE, key=confidence.get)
    data, fit = calibrated_fold(images, rows, assignment, training, outer)
    fits.append(fit)
    roster, counts, errors = data[:3]
    methods = {"count": [a1.workload(roster, counts, counts, errors, b) for b in BUDGETS]}
    for name, weights in (("confidence", None), ("v1", V1)):
        for agg, metrics in evaluate(data, weights, CONFIDENCE if name == "confidence" else CONTROL).items():
            methods[f"{name}_{agg}"] = metrics
    methods["confidence_inner_best"] = methods[f"confidence_{strongest}"]
    for agg, w in selected.items():
        methods[f"optimised_{agg}"] = evaluate(data, w, (agg,))[agg]
    results = [dict(fold=outer, method=name, budget=b, **r) for name, metrics in methods.items()
               for b, r in zip(BUDGETS, metrics)]
    selection = dict(outer_fold=outer, beta_fits=fits, selected_weights=selected,
                     confidence_best=strongest, confidence_objectives={k:str(v) for k,v in confidence.items()},
                     candidate_objectives=[dict(weights=w, sum=str(objectives["sum", w]),
                                                mean=str(objectives["mean", w])) for w in candidates])
    return results, selection


def verify_reference(results, reference):
    controls = {"count": ("count","count")}
    for name, risk in zip(("confidence", "v1"), a1.INPUTS):
        controls.update({f"{name}_{agg}": (risk,agg) for agg in (CONFIDENCE if name == "confidence" else CONTROL)})
    index = {(int(r["fold"]), r["risk"], r["aggregation"], int(r["budget"])): r for r in reference}
    if len(index) != len(reference):
        raise ValueError("Duplicate A1/A2 reference key")
    for row in results:
        if row["method"] in controls:
            key = (row["fold"], *controls[row["method"]], row["budget"])
            saved = index[key]
            for metric, value in row.items():
                if metric in ("fold","method","budget"):
                    continue
                if value is None and saved[metric] == "":
                    continue
                if value is None or saved[metric] == "" or not math.isclose(
                        float(saved[metric]), value, abs_tol=1e-12, rel_tol=1e-12):
                    raise ValueError(f"A1/A2 verification test failed: {key} {metric}")


def summarize(results):
    groups = defaultdict(list)
    for r in results:
        groups[r["method"], r["budget"]].append(r)
    summary = []
    for (method,b), rows in groups.items():
        entry = dict(method=method, budget=b, pooled_capture=sum(r["captured"] for r in rows) /
                     sum(r["total_errors"] for r in rows))
        for key in ("capture","reviewed_predictions","yield_rate","remaining_errors","residual_rate"):
            values = [r[key] for r in rows if r[key] is not None]
            entry[key+"_mean"] = statistics.mean(values) if values else None
            entry[key+"_sd"] = statistics.stdev(values) if len(values)>1 else None
        summary.append(entry)
    by_budget = {(r["method"], r["budget"]): r for r in summary}
    for r in summary:
        agg = r["method"].removeprefix("optimised_")
        for column, comparator in (("gain_vs_count", "count"), ("gain_vs_inner_best", "confidence_inner_best"),
                                   ("gain_vs_corresponding", "confidence_"+agg)):
            r[column] = (r["capture_mean"] - by_budget[comparator, r["budget"]]["capture_mean"]
                         if r["method"].startswith("optimised_") else None)
    gains = []
    for agg in ("sum","mean"):
        method = "optimised_"+agg
        def mean(key, field):
            return statistics.mean(r[field] for r in results if r["method"] == key)
        def score(key):
            return objective([r for r in results if r["method"] == key])
        best = score(method)-score("confidence_inner_best")
        count = score(method)-score("count")
        gains.append(dict(method=method, mean_capture=float(score(method)), gain_vs_count=float(count),
                          gain_vs_corresponding=float(score(method)-score("confidence_"+agg)),
                          gain_vs_inner_best=float(best), target_met=best>=TARGET and count>0,
                          reviewed_predictions_delta_vs_inner_best=mean(method,"reviewed_predictions")-
                          mean("confidence_inner_best","reviewed_predictions")))
    return summary, gains


def run():
    root = Path.cwd()
    if sys.platform != "linux" or Path(sys.prefix).resolve() != (root/".conda").resolve():
        raise RuntimeError("Use project Conda Python from the DICC checkout")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    images, rows, hashes, identity = a1.review.load_inputs(root)
    fold_path = a1.FUSION/"fold_assignments.csv"
    prior = json.loads((a1.OUTPUT/"provenance.json").read_text())
    if (prior["fold_sha256"] != digest(fold_path) or prior["input_hashes"] != hashes or
            prior["weight_identity"] != identity):
        raise ValueError("A1/A2 input identity mismatch")
    folds = a1.read(fold_path)
    assignment = {r["image"]: int(r["fold_id"]) for r in folds}
    components = defaultdict(set)
    for r in folds:
        components[r["component_id"]].add(assignment[r["image"]])
    if (set(assignment)!=set(images) or len(folds)!=len(images) or set(assignment.values())!=set(range(5))
            or any(len(v)!=1 for v in components.values())):
        raise ValueError("Invalid similarity-aware fold assignment")
    reference = a1.OUTPUT/"fold_results.csv"
    results, selections = [], []
    for f in range(5):
        scores, selection = nested_fold(images, rows, assignment, f)
        results.extend(scores)
        selections.append(selection)
    verify_reference(results, a1.read(reference))
    summary, gains = summarize(results)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    for filename, table in (("outer_folds",results),("method_budget",summary),("screening",gains)):
        a1.write(OUTPUT/(filename+".csv"),table)
    metadata = dict(author="DWSH", commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        module_sha256=digest(Path(__file__)), python=platform.python_version(),
        packages={p:version(p) for p in ("numpy","scipy","matplotlib")}, input_hashes=hashes,
        historical_weight_identity=identity, folds_sha256=digest(fold_path), reference_sha256=digest(reference),
        population="frozen development only; error = 1 - correct_iou50; retained raw confidence >= 0.01",
        folds="five frozen component-aware folds; for each outer fold, four inner validations with Beta fitted on the other three; outer Beta refit on all four training folds",
        candidate_percentages=GRID, signal_order=["calibrated confidence risk","class inconsistency","localisation instability"],
        objective="exact arithmetic mean of capture fractions across three budgets and four inner folds, separately for sum and mean",
        weight_ties="fewest nonzero weights, highest confidence weight, highest localisation weight",
        confidence_alternatives=CONFIDENCE, confidence_ties="first in listed order", budgets=BUDGETS,
        eligibility="nonempty crops only; min(eligible, floor(all fold crops * budget / 100)); descending score then ascending crop ID",
        screening="equal outer-fold and budget mean capture gain >= 0.01 vs inner-selected confidence alternative and > 0 vs count",
        workload="all retained predictions in referred crops; descriptive workload proxy",
        outer_selections=selections)
    (OUTPUT/"provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")
    fig,ax = a1.plots.figure("Crop review budget (%)","Outer-fold mean error capture")
    for name,style in [("count",a1.plots.SeriesStyle("Prediction count","#444444","D",":")),
                       ("confidence_inner_best",a1.plots.SeriesStyle("Inner-selected confidence","#0072B2","o","--")),
                       ("optimised_sum",a1.plots.SeriesStyle("Optimised sum","#006D50","s","-")),
                       ("optimised_mean",a1.plots.SeriesStyle("Optimised mean","#804080","^","-."))]:
        selected = [r for r in summary if r["method"]==name]
        a1.plots.plot_series(ax,[r["budget"] for r in selected],[r["capture_mean"] for r in selected],style)
    ax.legend()
    a1.plots.export_report(OUTPUT/"capture",fig,summary)


if __name__ == "__main__":
    run()
