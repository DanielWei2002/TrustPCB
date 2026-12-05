"""Fixed transformation reduction, offline development replay. Author: DWSH."""
import csv
import json
import math
import statistics
import subprocess
from importlib.metadata import version
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from trustpcb.rq2 import transformation_stability as stability
from trustpcb.supplementary import a1_a2 as a1, b1

OUTPUT = Path("outputs/supplementary/c2")
FULL = tuple(s["id"] for s in stability.SPECS)
THREE = ("brightness_0.90", "blur_0.6", "rotation_+2")
FIVE = (*THREE, "contrast_1.10", "translation_x_-0.02")
SEVEN = (*FIVE, "rotation_-2", "translation_y_+0.02")
SUBSETS = {n: tuple(t for t in FULL if t in chosen) for n, chosen in
           ((11, FULL), (7, SEVEN), (5, FIVE), (3, THREE), (1, ("blur_0.6",)))}
FAMILY = {s["id"]: s["family"] for s in stability.SPECS}
SIGNALS = ("class_consistency", "localisation_stability")
AGGS = ("max", "mean", "sum")
BUDGETS = a1.review.BUDGETS


def typed_match(r):
    family = FAMILY[r["transform_id"]]
    flag = {"True": True, "False": False}[r["evaluable"]]
    status = r["status"]
    values = [None if r[k+"_value"] == "" else float(r[k+"_value"]) for k in SIGNALS]
    if family != r["family"] or (not flag and family not in ("rotation", "translation")):
        raise ValueError("Invalid transform family/evaluability")
    if not flag:
        valid = status == "not_evaluable" and values == [None, None]
    elif status == "matched":
        valid = (values[0] in (0, 1) and .5 <= values[1] <= 1
                 and float(r["mapped_iou"]) == values[1] and int(r["detection_id"]) >= 0)
    else:
        valid = status == "unmatched" and values == [0., 0.]
    if not valid or (status != "matched" and (r["mapped_iou"] or r["detection_id"])):
        raise ValueError("Invalid per-view evidence")
    return dict(r, evaluable=flag, class_consistency_value=values[0], localisation_stability_value=values[1])


def reduce_views(records, ids):
    families = defaultdict(list)
    for t in ids:
        r = records[t]
        if r["evaluable"]:
            families[r["family"]].append(r)
    if not families:
        raise ValueError("No evaluable retained family")
    return tuple(math.fsum(math.fsum(r[k+"_value"] for r in group)/len(group)
                           for group in families.values())/len(families) for k in SIGNALS)


def verify_views(rows, matches):
    groups = {(r["image"], r["prediction_id"]): {} for r in rows}
    if len(groups) != len(rows):
        raise ValueError("Duplicate prediction key")
    for r in matches:
        group = groups[r["image"], r["prediction_id"]]
        t = r["transform_id"]
        if t in group:
            raise ValueError("Duplicate prediction/view")
        group[t] = typed_match(r)
    for r in rows:
        group = groups[r["image"], r["prediction_id"]]
        expected = stability.aggregate([group[t] for t in FULL])
        for k, value in expected.items():
            saved = None if r[k] in ("", None) else float(r[k])
            if saved != value:
                raise ValueError(f"Full-view verification failed for {k}")
        if reduce_views(group, FULL) != tuple(expected[k] for k in SIGNALS):
            raise ValueError("Subset reducer differs from historical arithmetic")
    return groups


def prediction_metrics(scores, labels):
    order = np.argsort(scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order)-1]
    _, area = a1.review.curve((order, ends, scores[order][ends]), labels, np.ones(len(labels)))
    return dict(a1.risk.metrics(scores, labels), aurc=area)


def compare_saved(actual, saved):
    for key, value in actual.items():
        if value is None and saved[key] == "":
            continue
        if value is None or saved[key] == "" or not math.isclose(value,float(saved[key]),abs_tol=1e-12,rel_tol=1e-12):
            raise ValueError(f"Referral reference mismatch: {key}")


def reference_index(rows, fields):
    index = {tuple(str(r[k]) for k in fields): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate reference row")
    return index


def evaluate(fold, data, held, groups, views, best):
    roster, counts, errors, images, components = data
    if views:
        matrix = components.copy()
        matrix[:,1:] = [[1-v for v in reduce_views(groups[r["image"],r["prediction_id"]], SUBSETS[views])]
                        for r in held]
        scores = a1.fusion.weighted_risk(matrix, b1.V1)
    else:
        scores = components[:,0]
    reliability = prediction_metrics(scores, np.array([1-r["correct_iou50"] for r in held]))
    by_image = defaultdict(list)
    for image,value in zip(images,scores):
        by_image[image].append(float(value))
    crop = {i:a1.aggregates(by_image[i]) for i in roster}
    methods = {agg:{i:crop[i][agg] for i in roster} for agg in AGGS}
    if views == 0:
        methods.update(count=counts,best={i:crop[i][best] for i in roster})
    records, selections = [], {}
    for agg, values in methods.items():
        ranked = sorted((i for i in roster if counts[i]),key=lambda i:(-values[i],i))
        for budget in BUDGETS:
            stats = a1.workload(roster,values,counts,errors,budget)
            records.append(dict(fold=fold,views=views,aggregation=agg,budget=budget,**stats))
            selections[agg,budget] = set(ranked[:stats["reviewed_crops"]])
    return records,selections,dict(fold=fold,views=views,**reliability)


def shortlist(records):
    """Only nonzero reductions passing for the stated aggregation qualify."""
    passing = [r for r in records if r["preserved"]]
    if not passing:
        return []
    smallest = min(passing,key=lambda r:(r["views"],-r["gain_vs_best"]))
    greatest = max(passing,key=lambda r:(r["gain_vs_best"],-r["views"]))
    return list(dict.fromkeys((smallest["views"],greatest["views"])))


def summarize(records):
    buckets = defaultdict(list)
    for r in records:
        buckets[r["views"],r["aggregation"],r["budget"]].append(r)
    budgets = []
    for (n,agg,b), group in buckets.items():
        row = dict(views=n,aggregation=agg,budget=b,pooled_capture=sum(r["captured"] for r in group)/
                   sum(r["total_errors"] for r in group))
        for k in ("capture","reviewed_predictions","yield_rate","remaining_errors","residual_rate"):
            values = [r[k] for r in group if r[k] is not None]
            row[k+"_mean"] = statistics.mean(values) if values else None
            row[k+"_sd"] = statistics.stdev(values) if len(values)>1 else None
        budgets.append(row)
    def score(n,agg,b):
        return b1.objective(buckets[n,agg,b])
    screen = []
    for n in (7,5,3,1):
        for agg in AGGS:
            diffs = {}
            for key,m,a in (("full",11,agg),("best",0,"best"),("confidence",0,agg),("count",0,"count")):
                gains = [score(n,agg,b)-score(m,a,b) for b in BUDGETS]
                diffs["gain_vs_"+key] = statistics.mean(gains)
                for b,g in zip(BUDGETS,gains):
                    diffs[f"gain_vs_{key}_{b}pct"] = float(g)
            screen.append(dict(views=n,aggregation=agg,preserved=diffs["gain_vs_full"]>=Fraction(-1,100),
                               mean_capture=float(statistics.mean(score(n,agg,b) for b in BUDGETS)),**diffs))
    chosen = shortlist(screen)
    return budgets,[{k:float(v) if isinstance(v,Fraction) else v for k,v in row.items()} for row in screen],chosen


def run():
    root = Path.cwd()
    if sys.platform!="linux" or Path(sys.prefix).resolve()!=(root/".conda").resolve():
        raise RuntimeError("Use project Conda Python in the DICC checkout")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    images,rows,hashes,identity = a1.review.load_inputs(root)
    directory = Path(stability.OUTPUT)
    metadata = json.loads((directory/"provenance.json").read_text())
    for name in ("transformation_manifest.json","prediction_transform_matches.csv","prediction_stability_scores.csv"):
        if b1.digest(directory/name)!=metadata["output_sha256"][name]:
            raise ValueError(f"Development artifact digest mismatch: {name}")
    manifest = json.loads((directory/"transformation_manifest.json").read_text())
    if manifest != dict(specifications=list(stability.SPECS),rules=stability.RULES):
        raise ValueError("Development transform protocol differs")
    with (directory/"prediction_transform_matches.csv").open(newline="",encoding="utf-8-sig") as f:
        groups = verify_views(rows,csv.DictReader(f))
    folds_path = a1.FUSION/"fold_assignments.csv"
    folds = a1.read(folds_path)
    assignment = {r["image"]:int(r["fold_id"]) for r in folds}
    components = defaultdict(set)
    for r in folds:
        components[r["component_id"]].add(int(r["fold_id"]))
    if (len(folds)!=len(images) or set(assignment)!=set(images) or set(assignment.values())!=set(range(5))
            or any(len(v)!=1 for v in components.values())):
        raise ValueError("Invalid component-aware fold coverage")
    ap, bp = [json.loads((d/"provenance.json").read_text()) for d in (a1.OUTPUT,b1.OUTPUT)]
    af = a1.OUTPUT/"fold_results.csv"
    bf = b1.OUTPUT/"outer_folds.csv"
    for p in (ap,bp):
        if p["input_hashes"]!=hashes:
            raise ValueError("Supplementary source chain differs")
    if (ap["weight_identity"]!=identity or bp["historical_weight_identity"]!=identity
            or ap["fold_sha256"]!=b1.digest(folds_path) or bp["folds_sha256"]!=b1.digest(folds_path)
            or bp["reference_sha256"]!=b1.digest(af)):
        raise ValueError("Reference identities differ")
    ar = reference_index(a1.read(af),("fold","risk","aggregation","budget"))
    br = reference_index(a1.read(bf),("fold","method","budget"))
    best = {}
    for selection in bp["outer_selections"]:
        objectives = selection["confidence_objectives"]
        winner = max(b1.CONFIDENCE,key=lambda k:Fraction(objectives[k]))
        if winner!=selection["confidence_best"]:
            raise ValueError("B1 strongest comparator identity differs")
        fold = selection["outer_fold"]
        if fold in best or not set(objectives) == set(b1.CONFIDENCE):
            raise ValueError("Invalid B1 comparator roster")
        best[fold] = winner
    if set(best) != set(range(5)):
        raise ValueError("Missing B1 outer fold")
    prepared, records, ranks, predictions, fits = {},[],{},[],[]
    # Complete both full-view verification and control verification on ALL folds first.
    for fold in range(5):
        data,fit = b1.calibrated_fold(images,rows,assignment,set(range(5))-{fold},fold)
        held = [r for r in rows if assignment[r["image"]]==fold]
        prepared[fold] = data,held
        fits.append(fit)
        for n in (0,11):
            result,selected,metrics = evaluate(fold,data,held,groups,n,best[fold])
            for r in result:
                fields = {k:v for k,v in r.items() if k not in ("fold","budget","aggregation","views")}
                agg = r["aggregation"]
                if agg=="best":
                    ref = br[str(fold),"confidence_inner_best",str(r["budget"])]
                else:
                    risk = "count" if agg=="count" else a1.INPUTS[int(n==11)]
                    ref = ar[str(fold),risk,agg,str(r["budget"])]
                compare_saved(fields,ref)
            ranks[fold,n] = selected
            records.extend(result)
            predictions.append(metrics)
    for fold,(data,held) in prepared.items():
        for n in (7,5,3,1):
            result,selected,metrics = evaluate(fold,data,held,groups,n,best[fold])
            ranks[fold,n] = selected
            records.extend(result)
            predictions.append(metrics)
    for r in records:
        f,n,a,b = (r[k] for k in ("fold","views","aggregation","budget"))
        selected = ranks[f,n][a,b]
        for key,other in (("full",(11,a)),("confidence",(0,a)),("best",(0,"best")),("count",(0,"count"))):
            m,k = other
            ref = ranks[f,m].get((k,b))
            r["overlap_with_"+key] = None if ref is None else len(selected & ref)
    budgets,screen,chosen = summarize(records)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    for name,table in (("fold_results",records),("prediction_metrics",predictions),("method_budget",budgets),("screening",screen)):
        a1.write(OUTPUT/(name+".csv"),table)
    per_view = []
    for t in FULL:
        audits = [g[t] for g in groups.values()]
        matched = [r for r in audits if r["status"]=="matched"]
        eligible = sum(r["evaluable"] for r in audits)
        per_view.append(dict(transform_id=t, family=FAMILY[t], opportunities=len(audits),
            evaluable=eligible, matched=len(matched), unmatched=eligible-len(matched),
            mean_matched_iou=statistics.mean(float(r["mapped_iou"]) for r in matched) if matched else None,
            disagreement_fraction_matched=statistics.mean(1-r["class_consistency_value"] for r in matched)
            if matched else None))
    a1.write(OUTPUT/"view_descriptives.csv",per_view)
    provenance = dict(author="DWSH",commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        python=sys.version.split()[0],packages={p:version(p) for p in ("numpy","scipy","matplotlib")},
        eligibility="nonempty crops; floor(fold crop count times budget/100) capped at eligible count; descending score then crop ID",
        aggregation_rule="math.fsum mean within evaluable family then equal mean across defined families; missing all is a verification failure",
        population="821 development crops; original retained raw confidence >= 0.01; error = 1 - correct_iou50",
        verification_counts=dict(predictions=len(rows), crops=len(images), view_records=sum(map(len,groups.values()))),
        module_sha256=b1.digest(Path(__file__)), input_hashes=hashes, stability_outputs=metadata["output_sha256"],
        fold_sha256=b1.digest(folds_path),a1_reference_sha256=b1.digest(af),b1_reference_sha256=b1.digest(bf),
        b1_provenance_sha256=b1.digest(b1.OUTPUT/"provenance.json"),fold_beta=fits,best_confidence=best,
        subset_ids=SUBSETS,weights=[89,1,10],budgets=BUDGETS,aggregation=AGGS,
        verification="all historical stability fields and counts exact; A1/A2 workload metrics and B1 best verified at 1e-12",
        objective="equal arithmetic mean across five folds and three matched-count budgets",
        preservation="paired same-aggregation gain >= -0.01; individual budget differences disclosed",
        shortlist_rules="smallest passing nonzero reduction; greatest gain vs B1 best among passing reductions; fewer views break ties",
        shortlisted_views=chosen,any_positive_gain_vs_best=any(r["gain_vs_best"]>0 for r in screen),
        any_passing_positive_vs_both_controls=any(r["preserved"] and min(r["gain_vs_best"],r["gain_vs_count"])>0 for r in screen),
        reliability_finding=("At least one passing configuration improved mean capture over both controls."
            if any(r["preserved"] and min(r["gain_vs_best"],r["gain_vs_count"])>0 for r in screen)
            else "No passing reduction improved mean error capture over both strongest confidence and count-only."),
        runtime_target="future paired serial speedup >= 2x")
    (OUTPUT/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    fig,ax = a1.plots.figure("Additional transformations","Mean crop error capture")
    for agg,style in zip(AGGS,(a1.plots.STYLES[k] for k in ("raw_confidence_risk","calibrated_confidence_risk","weighted_trustpcb_risk"))):
        x = sorted(SUBSETS)
        y = [statistics.mean(r["capture_mean"] for r in budgets if r["views"]==n and r["aggregation"]==agg) for n in x]
        a1.plots.plot_series(ax,x,y,a1.plots.SeriesStyle(agg.title(),style.color,style.marker,style.line))
    ax.legend()
    a1.plots.export_report(OUTPUT/"capture",fig,budgets)


if __name__ == "__main__":
    run()
