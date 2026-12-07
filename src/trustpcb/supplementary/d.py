"""Development-only learned crop scoring. Author: DWSH."""
import argparse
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
from uuid import uuid4

import numpy as np

from trustpcb.supplementary import a1_a2 as a1, b1, c2

OUTPUT = Path("outputs/supplementary/d")
FOLDS = frozenset(range(5))
LAMBDAS = (.001, .01, .1, 1.)
NAMES = ("count", "confidence_sum", "confidence_max", "inconsistency_sum", "instability_sum")
FEATURES = {"D0": (0,), "D1": (0, 1, 2), "D2": (0, 1, 2, 3),
            "D3": (0, 1, 2, 4), "D4": (0, 1, 2, 3, 4)}
CONTROLS = ("confidence_sum", "confidence_inner_best")
GAIN = Fraction(1, 100)
WORKLOAD = Fraction(105, 100)


class Population:
    """Cache Beta models by exact training scope, and features by training/application scope."""

    def __init__(self, images, rows, folds):
        assignment = {r["image"]: int(r["fold_id"]) for r in folds}
        components = defaultdict(set)
        for r in folds:
            if not r["component_id"]:
                raise ValueError("Missing similarity component")
            components[r["component_id"]].add(int(r["fold_id"]))
        if (len(folds) != len(images) or len(set(images)) != len(images) or set(assignment) != set(images)
                or set(assignment.values()) != FOLDS or any(len(v)!=1 for v in components.values())):
            raise ValueError("Incomplete roster or a similarity component crosses folds")
        self.rosters = {f: [i for i in images if assignment[i] == f] for f in FOLDS}
        self.rows = rows
        self.assignment = assignment
        self.errors = dict.fromkeys(images, 0)
        for r in rows:
            self.errors[r["image"]] += 1-r["correct_iou50"]
        self.fits = {}
        self.cache = {}

    def scored(self, training, held):
        training = tuple(sorted(training))
        if held in training or not training or not set(training) <= FOLDS:
            raise ValueError("Invalid Beta application scope")
        key = training, held
        if key in self.cache:
            return self.cache[key]
        if training not in self.fits:
            train = [r for r in self.rows if self.assignment[r["image"]] in training]
            self.fits[training] = a1.beta.fit_calibrator("Beta", [r["raw_confidence"] for r in train],
                                                         [r["correct_iou50"] for r in train])
        rows = [r for r in self.rows if self.assignment[r["image"]] == held]
        probs = a1.beta.apply_calibrator(self.fits[training], [r["raw_confidence"] for r in rows])
        matrix = a1.fusion.component_matrix([dict(r, calibrated_confidence=float(p)) for r,p in zip(rows,probs)])
        risks = a1.fusion.weighted_risk(matrix, b1.V1)
        groups = defaultdict(list)
        for r, signals, risk in zip(rows, matrix, risks):
            groups[r["image"]].append((*map(float, signals), float(risk)))
        features, manual = {}, defaultdict(dict)
        for image in self.rosters[held]:
            group = groups[image]
            q, c, loc, composite = zip(*group) if group else ((), (), (), ())
            features[image] = (len(group), math.fsum(q), max(q, default=0.), math.fsum(c), math.fsum(loc))
            manual["count"][image] = len(group)
            for prefix, values, aggs in (("confidence", q, b1.CONFIDENCE), ("v1", composite, b1.CONTROL)):
                aggregates = a1.aggregates(values)
                for agg in aggs:
                    manual[f"{prefix}_{agg}"][image] = aggregates[agg] if group else 0.
        self.cache[key] = features, dict(manual)
        return self.cache[key]

    def training_features(self, training):
        result = {}
        for f in sorted(training):
            result.update(self.scored(training-{f}, f)[0])
        return result


def fit_ridge(features, errors, method, penalty):
    images = [i for i,x in features.items() if x[0]]
    if not images:
        raise ValueError("No eligible training crops")
    x = np.asarray([features[i] for i in images], dtype=float)[:, FEATURES[method]]
    y = np.asarray([errors[i] for i in images], dtype=float)
    centre, scale = x.mean(axis=0), x.std(axis=0)
    scale[np.ptp(x, axis=0) == 0] = 1.
    z = (x-centre)/scale
    # Centre the standardised design too, so the intercept is unpenalised.
    z_mean = z.mean(axis=0)
    zc = z-z_mean
    coef = np.linalg.solve(zc.T @ zc + len(y)*penalty*np.eye(z.shape[1]), zc.T @ (y-y.mean()))
    return dict(method=method, penalty=penalty, training_crops=len(y), centre=centre.tolist(),
                scale=scale.tolist(), coefficients=coef.tolist(), intercept=float(y.mean()-z_mean@coef))


def predict(model, features):
    raw, bounded = {}, {}
    cols = FEATURES[model["method"]]
    for i,x in features.items():
        z = (np.asarray(x)[list(cols)]-model["centre"])/model["scale"]
        v = float(model["intercept"] + z@model["coefficients"]) if x[0] else 0.
        if not math.isfinite(v):
            raise ValueError("Nonfinite crop prediction")
        raw[i], bounded[i] = v, min(float(x[0]), max(0., v))
    return raw, bounded


def referrals(scores, counts, budget):
    eligible = sorted((i for i in counts if counts[i]), key=lambda i: (-scores[i],i))
    return eligible[:len(counts)*budget//100]


def objective(scores, counts, errors):
    metrics = [a1.workload(list(counts), scores, counts, errors, b) for b in b1.BUDGETS]
    if not metrics[0]["total_errors"]:
        raise ValueError("Undefined fold capture")
    return b1.objective(metrics)


def targets(pop, features):
    return {i: pop.errors[i] for i in features}


def replay_controls(pop, winners, a1_ref, b1_ref):
    reference = c2.reference_index(b1_ref, ("fold","method","budget"))
    for outer in sorted(FOLDS):
        train = FOLDS-{outer}
        objectives = defaultdict(Fraction)
        for inner in sorted(train):
            x, manual = pop.scored(train-{inner}, inner)
            for agg in b1.CONFIDENCE:
                objectives[agg] += objective(manual["confidence_"+agg], manual["count"], targets(pop,x))/4
        best = max(b1.CONFIDENCE, key=objectives.get)
        prior = winners[outer]
        if (objectives != {k:Fraction(v) for k,v in prior["confidence_objectives"].items()}
                or best != prior["confidence_best"]):
            raise ValueError("B1 inner confidence selection differs")
        x, manual = pop.scored(train, outer)
        counts, errors = manual["count"], targets(pop,x)
        controls = dict(manual, confidence_inner_best=manual["confidence_"+best])
        rows = []
        for method, scores in controls.items():
            for b in b1.BUDGETS:
                metrics = a1.workload(list(x), scores, counts, errors, b)
                c2.compare_saved(metrics, reference[str(outer),method,str(b)])
                rows.append(dict(fold=outer, method=method, budget=b, **metrics))
        b1.verify_reference(rows, a1_ref)


def learned_fold(pop, outer):
    training = FOLDS-{outer}
    objectives = {m:dict.fromkeys(LAMBDAS,Fraction()) for m in FEATURES}
    fits = []
    for inner in sorted(training):
        subset = training-{inner}
        train = pop.training_features(subset)
        x, manual = pop.scored(subset,inner)
        for method in FEATURES:
            for penalty in LAMBDAS:
                model = fit_ridge(train,pop.errors,method,penalty)
                _, scores = predict(model,x)
                result = objective(scores,manual["count"],targets(pop,x))
                fits.append(dict(training_folds=sorted(subset), validation_fold=inner, objective=str(result), **model))
                objectives[method][penalty] += result/len(training)
    train = pop.training_features(training)
    x, _ = pop.scored(training,outer)
    predictions, models = {}, {}
    for method, values in objectives.items():
        penalty = max(values, key=lambda p:(values[p],p))
        models[method] = fit_ridge(train,pop.errors,method,penalty)
        predictions[method] = predict(models[method],x)
    return predictions, dict(outer_fold=outer, training_folds=sorted(training), models=models, inner_fits=fits,
                             objectives={m:{str(p):str(v) for p,v in obj.items()} for m,obj in objectives.items()})


def evaluate_fold(pop, fold, best, predictions):
    x, manual = pop.scored(FOLDS-{fold},fold)
    counts = manual["count"]
    methods = {m:manual[m] for m in ("count","confidence_sum","v1_max","v1_mean","v1_sum")}
    methods["confidence_inner_best"] = manual["confidence_"+best]
    methods.update({m:v[1] for m,v in predictions.items()})
    # Freeze every referral set before joining the outer evaluation targets.
    selected = {(m,b):referrals(scores,counts,b) for m,scores in methods.items() for b in b1.BUDGETS}
    errors = targets(pop,x)
    metrics, pairs, crops, identities = [], [], [], []
    for m,scores in methods.items():
        for i,value in scores.items():
            raw = predictions[m][0][i] if m in predictions else value
            crops.append(dict(fold=fold,method=m,image=i,count=counts[i],errors=errors[i],raw_score=raw,
                              score=value,clipped=(value!=raw)))
        for b in b1.BUDGETS:
            ids = selected[m,b]
            s = set(ids)
            row = a1.workload(list(x),scores,counts,errors,b)
            k = min(sum(v>0 for v in counts.values()),len(counts)*b//100)
            if len(s)!=k or row["reviewed_crops"]!=k or row["captured"]!=sum(errors[i] for i in s):
                raise ValueError("Referral accounting differs")
            metrics.append(dict(fold=fold,method=m,budget=b,**row))
            identities.append(dict(fold=fold,method=m,budget=b,images=ids))
            for ref in (*CONTROLS,"D1","count"):
                other = set(selected[ref,b])
                gained, lost = s-other, other-s
                delta = sum(counts[i] for i in gained)-sum(counts[i] for i in lost)
                base = row["reviewed_predictions"]-delta
                boundary = scores[ids[-1]] if ids else None
                pairs.append(dict(fold=fold,budget=b,method=m,comparator=ref,shared=len(s&other),
                    overlap=len(s&other)/k if k else None, newly_captured=sum(errors[i] for i in gained),
                    lost_errors=sum(errors[i] for i in lost), capture_delta=(sum(errors[i] for i in gained)
                    -sum(errors[i] for i in lost))/row["total_errors"], workload_delta=delta,
                    workload_ratio=row["reviewed_predictions"]/base if base else None,
                    above_workload_margin=row["reviewed_predictions"]*100>105*base,
                    at_boundary=sum(counts[i]>0 and scores[i]==boundary for i in counts)))
    return metrics,pairs,crops,identities


def decisions(metrics):
    groups = defaultdict(list)
    for row in metrics:
        groups[row["method"]].append(row)
    decisions = []
    for m,comparators in (("D1",CONTROLS),("D4",(*CONTROLS,"D1"))):
        gains, within = {}, {}
        workloads = {}
        cells_above_margin = {}
        for ref in (*comparators,"count"):
            gains[ref] = b1.objective(groups[m])-b1.objective(groups[ref])
            if ref in comparators:
                used = sum(r["reviewed_predictions"] for r in groups[m])
                baseline = sum(r["reviewed_predictions"] for r in groups[ref])
                within[ref] = used <= WORKLOAD*baseline
                workloads[ref] = used/baseline if baseline else None
                reference = {(r["fold"],r["budget"]):r["reviewed_predictions"] for r in groups[ref]}
                cells_above_margin[ref] = [dict(fold=r["fold"],budget=r["budget"]) for r in groups[m]
                    if r["reviewed_predictions"] > WORKLOAD*reference[r["fold"],r["budget"]]]
        decisions.append(dict(method=m,passed=all(gains[r]>=GAIN and within[r] for r in comparators)
                              and gains["count"]>0,mean_capture=float(b1.objective(groups[m])),
                              gains={k:str(v) for k,v in gains.items()},within_workload=within,
                              mean_workload_ratios=workloads,fold_budget_workload_excess=cells_above_margin))
    return decisions

def regression_table(crops):
    groups = defaultdict(list)
    for r in crops:
        if r["method"] in (*FEATURES,"count","confidence_sum"):
            for population in ("all","nonempty") if r["count"] else ("all",):
                for fold in (r["fold"],"pooled"):
                    groups[r["method"],fold,population].append(r)
    result = []
    for (method,fold,population), rows in groups.items():
        residuals = [r["score"]-r["errors"] for r in rows]
        result.append(dict(method=method,fold=fold,population=population,crops=len(rows),
                           mae=statistics.mean(map(abs,residuals)),rmse=math.sqrt(statistics.mean(
                               e*e for e in residuals)), clipped_fraction=statistics.mean(r["clipped"] for r in rows)))
    return result


def reports(folder, metrics, pairs, crops):
    budget_rows = []
    groups = defaultdict(list)
    for r in metrics:
        groups[r["method"],r["budget"]].append(r)
    lookup = {(r["method"],r["fold"],r["budget"]):r for r in metrics}
    for (method,b), rows in groups.items():
        pooled = {k:sum(r[k] for r in rows) for k in ("captured","total_errors","remaining_errors",
                                                       "reviewed_predictions","automatic_predictions")}
        summary = dict(method=method,budget=b,**pooled,pooled_capture=pooled["captured"]/pooled["total_errors"])
        for field,num,den in (("pooled_yield","captured","reviewed_predictions"),
                              ("pooled_residual_rate","remaining_errors","automatic_predictions")):
            summary[field] = pooled[num]/pooled[den] if pooled[den] else None
        for key in ("capture","reviewed_predictions","yield_rate","residual_rate"):
            values = [r[key] for r in rows if r[key] is not None]
            summary[key+"_mean"] = statistics.mean(values) if values else None
            summary[key+"_sd"] = statistics.stdev(values) if len(values)>1 else None
        budget_rows.append(summary)
    for r in pairs:
        for key in ("yield_rate","residual_rate"):
            a,b = (lookup[m,r["fold"],r["budget"]][key] for m in (r["method"],r["comparator"]))
            r[key+"_delta"] = a-b if a is not None and b is not None else None
    a1.write(folder/"paired_differences.csv",pairs)
    a1.write(folder/"method_budget.csv",budget_rows)
    a1.write(folder/"regression.csv",regression_table(crops))
    contrasts = [("D1","confidence_inner_best"),("D4","confidence_inner_best"),("D4","D1")]
    fig,ax = a1.plots.figure("Crop review budget (%)","Mean paired error-capture difference (percentage points)")
    ax.axhline(1,color="#555555",linestyle=":",label="One-point criterion")
    table = []
    for (m,ref),(color,marker,line) in zip(contrasts,(("#0072B2","o","-"),("#A44200","s","--"),("#006D50","D","-."))):
        values = []
        for b in b1.BUDGETS:
            rows = [r for r in pairs if (r["method"],r["comparator"],r["budget"])==(m,ref,b)]
            value = 100*statistics.mean(r["capture_delta"] for r in rows)
            values.append(value)
            table.append(dict(method=m,comparator=ref,budget=b,mean_capture_delta_pp=value,
                              mean_reviewed_predictions_delta=statistics.mean(r["workload_delta"] for r in rows),
                              folds_above_workload_margin=sum(r["above_workload_margin"] for r in rows)))
        label = f"{m} versus "+("B1 selected confidence" if ref=="confidence_inner_best" else ref)
        a1.plots.plot_series(ax,b1.BUDGETS,values,a1.plots.SeriesStyle(label,color,marker,line))
    ax.set_xticks(b1.BUDGETS)
    ax.legend()
    a1.plots.export_report(folder/"capture_differences",fig,table)


def verified_inputs(root):
    images,rows,hashes,identity = a1.review.load_inputs(root)
    stability_folder = root/c2.stability.OUTPUT
    manifest_path = stability_folder/"transformation_manifest.json"
    stability_meta = json.loads((stability_folder/"provenance.json").read_text())
    manifest_digest = b1.digest(manifest_path)
    if (stability_meta["output_sha256"][manifest_path.name]!=manifest_digest or
            json.loads(manifest_path.read_text())!=dict(specifications=list(c2.stability.SPECS),rules=c2.stability.RULES)):
        raise ValueError("Historical full-view manifest differs")
    fold_path = a1.FUSION/"fold_assignments.csv"
    folds = a1.read(fold_path)
    pop = Population(images,rows,folds)
    af, bf = a1.OUTPUT/"fold_results.csv", b1.OUTPUT/"outer_folds.csv"
    apath,bpath = [p/"provenance.json" for p in (a1.OUTPUT,b1.OUTPUT)]
    ap,bp = [json.loads(p.read_text()) for p in (apath,bpath)]
    fingerprints = {str(p.as_posix()):b1.digest(p) for p in (af,bf,apath,bpath,fold_path)}
    if (ap["input_hashes"]!=hashes or bp["input_hashes"]!=hashes or ap["weight_identity"]!=identity
            or bp["historical_weight_identity"]!=identity or ap["fold_sha256"]!=b1.digest(fold_path)
            or bp["folds_sha256"]!=ap["fold_sha256"] or bp["reference_sha256"]!=b1.digest(af)):
        raise ValueError("Development input or reference identity mismatch")
    winners = {r["outer_fold"]:r for r in bp["outer_selections"]}
    if len(bp["outer_selections"])!=5 or set(winners)!=FOLDS:
        raise ValueError("Incomplete B1 selection roster")
    replay_controls(pop,winners,a1.read(af),a1.read(bf))
    return pop, {f:r["confidence_best"] for f,r in winners.items()}, folds, dict(
        development_hashes=hashes, reference_hashes=fingerprints, historical_weight_identity=identity,
        transformation_manifest_sha256=manifest_digest)


def save(path, obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write("\n")


def run():
    root = Path.cwd()
    if sys.platform!="linux" or Path(sys.prefix).resolve()!=(root/".conda").resolve():
        raise RuntimeError("Run with project Conda Python at the DICC repository root")
    folder = OUTPUT/uuid4().hex
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    print(folder,flush=True)
    phase = "development evidence and manual control verification"
    try:
        pop,best,folds,inputs = verified_inputs(root)
        metadata = dict(author="DWSH",commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            module_sha256=b1.digest(Path(__file__)),python=platform.python_version(),
            packages={k:version(k) for k in ("numpy","scipy","matplotlib")}, **inputs, fold_assignments=folds,
            target="sum(1-correct_iou50) among retained raw confidence >= 0.01",views=11,
            features={m:[NAMES[k] for k in cols] for m,cols in FEATURES.items()},
            feature_inputs="1 - training-only Beta(raw confidence), 1 - class consistency, 1 - localisation stability",
            penalties=LAMBDAS,ridge="mean squared loss + lambda * squared coefficient norm; unpenalised intercept",
            preprocessing="nonempty training crops only; population SD; constant training column uses scale one",
            bounding="empty score zero; otherwise clip continuous count to [0,n]",
            objective="equal mean capture over four inner validations and budgets; larger lambda wins ties",
            budgets=b1.BUDGETS, eligibility="nonempty, min(eligible, floor(fold size * budget / 100)); descending score then crop ID",
            outer_best=best, confidence_candidates=b1.CONFIDENCE, confidence_tie="first in listed order",
            fusion=b1.V1, screening="D1 vs confidence sum and B1 winner; D4 independently vs both and D1; gains >= 0.010; "
            "workload <= 1.05 times each gated comparator; strict capture gain over count; equal weighting of 15 cells",
            seed="deterministic fixed folds and closed-form Ridge; no random sampling")
        metrics,pairs,crops,ids,models = [],[],[],[],[]
        for outer in sorted(FOLDS):
            phase = f"nested fitting and evaluation fold {outer}"
            predictions,fit = learned_fold(pop,outer)
            models.append(fit)
            for dest,table in zip((metrics,pairs,crops,ids),evaluate_fold(pop,outer,best[outer],predictions)):
                dest.extend(table)
        phase = "reporting"
        metadata.update(beta_fits=[dict(training_folds=scope,model=fit,
                         application_folds=sorted(f for train,f in pop.cache if train==scope))
                         for scope,fit in pop.fits.items()], nested_fits=models,
                         calibration="training crops cross-fitted by held group fold; validation uses all model-training folds")
        save(folder/"provenance.json",metadata)
        save(folder/"referrals.json",ids)
        a1.write(folder/"outer_crops.csv",crops)
        a1.write(folder/"fold_budget.csv",metrics)
        reports(folder,metrics,pairs,crops)
        save(folder/"screening.json",decisions(metrics))
    except Exception as exc:
        save(folder/"failure.json",dict(phase=phase,error_type=type(exc).__name__))
        raise
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,action="store_true",help="Start a private DICC CPU attempt")
    parser.parse_args()
    run()
