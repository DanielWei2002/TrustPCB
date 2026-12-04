"""Development-only A1/A2 candidate screening. Author: DWSH."""
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from trustpcb.common import presentation as plots
from trustpcb.rq2 import calibrator_comparison as beta, risk_evaluation as risk, weighted_fusion as fusion
from trustpcb.rq3 import selective_review as review

INPUTS = ("calibrated_confidence_risk", "weighted_trustpcb_risk")
AGG = ("max", "mean", "sum", "top2_sum", "top3_sum", "top2_mean", "top3_mean")
FUSION = Path("runs/rq2/weighted_fusion")
RQ3 = Path(review.OUTPUT)
OUTPUT = Path("outputs/supplementary/a1_a2")


MIN_CAPTURE_GAIN = 0.02


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregates(values):
    values = sorted(values, reverse=True)
    if not values:
        return dict.fromkeys(AGG, -math.inf)
    result = dict(max=values[0], mean=statistics.mean(values), sum=math.fsum(values))
    for k in (2, 3):
        top = values[:k]
        result[f"top{k}_sum"] = math.fsum(top)
        result[f"top{k}_mean"] = statistics.mean(top)
    return result


def workload(images, scores, counts, errors, budget):
    eligible = sorted((i for i in images if counts[i]), key=lambda i: (-scores[i], i))
    reviewed = eligible[:len(images)*budget//100]
    total = sum(errors.values())
    predictions = sum(counts.values())
    captured = sum(errors[i] for i in reviewed)
    inspected = sum(counts[i] for i in reviewed)
    return dict(crops=len(images), reviewed_crops=len(reviewed), actual_percent=100*len(reviewed)/len(images),
                reviewed_predictions=inspected, captured=captured, total_errors=total,
                capture=captured/total if total else None, yield_rate=captured/inspected if inspected else None,
                remaining_errors=total-captured, automatic_predictions=predictions-inspected,
                residual_rate=(total-captured)/(predictions-inspected) if predictions>inspected else None)


def verify_join(calibration, stability):
    def index(records):
        result = {(r["image"], r["prediction_id"]): r for r in records}
        if len(result) != len(records):
            raise ValueError("Duplicate calibration/stability identity")
        return result
    source, scored = index(calibration), index(stability)
    if source.keys() != scored.keys():
        raise ValueError("Calibration/stability identity mismatch")
    for key, reference in source.items():
        for field in ("correct_iou50", "raw_confidence", "calibrated_confidence"):
            if float(reference[field]) != float(scored[key][field]):
                raise ValueError(f"Calibration/stability mismatch: {key}, {field}")


def replay(root, images, rows):
    scores = review.scores_for(rows)
    _, aucs, referrals, inventory, thresholds = review.tables(images, rows, scores)
    checks = []

    def compare(method, metric, key, actual, expected):
        expected = None if expected in ("", None) else float(expected)
        ok = actual is None and expected is None
        if actual is not None and expected is not None:
            ok = math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
        checks.append(dict(method=method, metric=metric, key=key, replay=actual, saved=expected, passed=ok))

    ref = root/RQ3
    def compare_table(actual, filename, keys, fields):
        def index(records):
            result = {}
            for row in records:
                if row["method"] in INPUTS:
                    key = tuple(str(row[k]) for k in keys)
                    if key in result:
                        raise ValueError(f"Duplicate {filename} identity: {key}")
                    result[key] = row
            return result
        saved, current = index(read(ref/filename)), index(actual)
        if saved.keys() != current.keys():
            raise ValueError(f"{filename} identity mismatch")
        for key, row in current.items():
            for field in fields:
                compare(row["method"], field, "|".join(key), row[field], saved[key][field])

    compare_table(inventory, "crop_risks.csv", ("method","image"), ("crop_risk","prediction_count","incorrect_predictions"))
    compare_table(aucs, "aurc.csv", ("method",), ("aurc",))
    compare_table(referrals, "crop_referral_metrics.csv", ("method","budget_percent"),
                  ("threshold","achieved_crops","captured_incorrect","error_capture","referred_predictions","referred_error_rate"))
    original = json.loads((ref/"development_thresholds.json").read_text())["thresholds"]
    metrics = {r["method"]: r for r in read(root/FUSION/"development_metrics.csv")}
    for method in INPUTS:
        saved = {r["budget_percent"]: r for r in original[method]}
        for r in thresholds[method]:
            b = r["budget_percent"]
            compare(method,"frozen_threshold",b,r["threshold"],saved[b]["threshold"])
        alias = "selected_weighted_trustpcb_risk" if method == INPUTS[1] else method
        compare(method,"auroc","development",risk.metrics(scores[method],[1-r["correct_iou50"] for r in rows])["auroc"],
                metrics[alias]["auroc"])
    return checks


def screen(images, rows, folds):
    assignments = {r["image"]: int(r["fold_id"]) for r in folds}
    if set(assignments) != set(images) or len(folds) != len(images) or set(assignments.values()) != set(range(5)):
        raise ValueError("Incomplete development folds")
    components = defaultdict(set)
    for r in folds:
        components[r["component_id"]].add(int(r["fold_id"]))
    if any(len(v)!=1 for v in components.values()):
        raise ValueError("Component crosses folds")
    results, fits = [], []
    for fold in range(5):
        roster = [i for i in images if assignments[i]==fold]
        train = [r for r in rows if assignments[r["image"]]!=fold]
        held = [r for r in rows if assignments[r["image"]]==fold]
        model = beta.fit_calibrator("Beta",[r["raw_confidence"] for r in train],[r["correct_iou50"] for r in train])
        fits.append(dict(fold=fold, training_predictions=len(train), model=model))
        calibrated = beta.apply_calibrator(model,[r["raw_confidence"] for r in held])
        observations = [dict(r, calibrated_confidence=float(p)) for r,p in zip(held,calibrated)]
        weighted = fusion.weighted_risk(fusion.component_matrix(observations),(89,1,10))
        counts, errors = dict.fromkeys(roster,0), dict.fromkeys(roster,0)
        methods = {("count","count"):counts}
        for r in held:
            counts[r["image"]] += 1
            errors[r["image"]] += 1-r["correct_iou50"]
        for name, values in zip(INPUTS,(1-calibrated,weighted)):
            groups = defaultdict(list)
            for r,v in zip(held,values):
                groups[r["image"]].append(float(v))
            for image in roster:
                for agg,score in aggregates(groups[image]).items():
                    methods.setdefault((name,agg),{})[image] = score
        for (name,agg),scores in methods.items():
            for b in review.BUDGETS:
                results.append(dict(fold=fold,risk=name,aggregation=agg,budget=b,
                                    **workload(roster,scores,counts,errors,b)))
    return results, fits


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["risk"],r["aggregation"],r["budget"]].append(r)
    summary = []
    for (name,agg,b),group in groups.items():
        item = dict(risk=name,aggregation=agg,budget=b)
        for key in ("crops","reviewed_crops","actual_percent","reviewed_predictions","captured","total_errors",
                    "capture","yield_rate","remaining_errors","automatic_predictions","residual_rate"):
            data = [r[key] for r in group if r[key] is not None]
            item[key+"_mean"] = statistics.mean(data) if data else None
            item[key+"_sd"] = statistics.stdev(data) if len(data)>1 else None
            if key not in ("actual_percent","capture","yield_rate","residual_rate"):
                item[key+"_total"] = sum(data)
        if any(r["capture"] is None for r in group):
            raise ValueError("Undefined fold capture; review fold_results.csv before summarizing")
        total = item["total_errors_total"]
        item["pooled_capture"] = item["captured_total"]/total if total else None
        summary.append(item)
    means = {(name,agg):statistics.mean(r["capture_mean"] for r in summary
             if (r["risk"],r["aggregation"])==(name,agg)) for name,agg,_ in groups}
    candidates = []
    for (name,agg),value in means.items():
        delta = value-means[name,"max"] if name in INPUTS else None
        candidates.append(dict(risk=name,aggregation=agg,mean_budget_capture=value,delta_vs_max=delta,
                               delta_vs_count=value-means["count","count"],
                               delta_vs_confidence_same_aggregation=value-means[INPUTS[0],agg] if name in INPUTS else None,
                               promising=delta is not None and delta>=MIN_CAPTURE_GAIN))
    return summary,candidates


def provenance(hashes, identity, folds_hash, fits, selection_hierarchy):
    return dict(author="DWSH",commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    python=platform.python_version(),packages={p:version(p) for p in ("numpy","scipy","matplotlib")},
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    input_hashes=hashes,weight_identity=identity,fold_sha256=folds_hash,fold_beta=fits,
                    historical_selection=selection_hierarchy,
                    budgets=review.BUDGETS,weights=[89,1,10],aggregations=AGG,screen_delta=MIN_CAPTURE_GAIN,
                    tie_rule="descending score then ascending manifest image ID",population="development",
                    count_comparator={"aggregation": "count", "score": "retained prediction count",
                                      "ranking": "descending"},
                    reviewed_crop_count="min(eligible_crop_count, floor(fold_crop_count * budget_percent / 100))",
                    empty_crops_eligible=False,
                    top_k_selection="highest min(k, prediction_count) scores",
                    top_k_mean_denominator="actual number of selected predictions",
                    screening_objective="arithmetic mean of fold error capture per budget, then equally weighted arithmetic mean across budgets",
                    screening_reference="maximum aggregation using the same prediction-risk input",
                    screening_decision="absolute objective gain >= screen_delta",
                    workload="all retained predictions in referred crops count as reviewed",
                    workload_unit="reviewed prediction count", human_inspection_time_measured=False)


def run():
    root = Path.cwd()
    if (os.name != "posix" or Path(sys.prefix).resolve() != (root/".conda").resolve()
            or not (root/"AGENTS.md").is_file()):
        raise RuntimeError("Run from the DICC project root with its Conda Python")
    out = root/OUTPUT
    images, rows, hashes, identity = review.load_inputs(root)
    verify_join(read(root/"runs/rq2/final_calibrator/calibrated_development_predictions.csv"), rows)
    folds_path = root/FUSION/"fold_assignments.csv"
    prov = json.loads((root/FUSION/"provenance.json").read_text())
    folds_hash = hashlib.sha256(folds_path.read_bytes()).hexdigest()
    if folds_hash != prov["output_sha256"]["fold_assignments.csv"]:
        raise ValueError("Fold manifest identity mismatch")
    out.mkdir(parents=True,exist_ok=False)
    checks = replay(root,images,rows)
    write(out/"baseline_replay.csv",checks)
    if not all(r["passed"] for r in checks):
        raise ValueError("Baseline mismatch: inspect baseline_replay.csv before screening")
    results,fits = screen(images,rows,read(folds_path))
    write(out/"fold_results.csv",results)
    summary,candidates = summarize(results)
    write(out/"method_budget.csv",summary)
    write(out/"screening.csv",candidates)
    metadata = provenance(hashes, identity, folds_hash, fits, prov["selected_weights"]["selection_hierarchy"])
    for name in ("aggregation","workload"):
        fig,ax = plots.figure("Aggregation" if name=="aggregation" else "Mean reviewed predictions per fold",
                              "Mean error capture",size=(9,5))
        for risk_name in (*INPUTS,"count"):
            style = plots.STYLES.get(risk_name,plots.SeriesStyle("Prediction count","#444444","D",":"))
            if name=="aggregation":
                data = [r for r in candidates if r["risk"]==risk_name]
                plots.plot_series(ax,[r["aggregation"] for r in data],[r["mean_budget_capture"] for r in data],style,kind="points")
            else:
                data = [r for r in summary if r["risk"]==risk_name]
                plots.plot_series(ax,[r["reviewed_predictions_mean"] for r in data],[r["capture_mean"] for r in data],style,kind="points")
        ax.legend()
        plots.export_report(OUTPUT/name,fig,candidates if name=="aggregation" else summary)
    (out/"provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__ == "__main__":
    run()
