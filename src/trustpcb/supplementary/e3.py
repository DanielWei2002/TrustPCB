"""Exploratory retained-error reliability on development crops. Author: DWSH."""
import argparse
import math
import re
import sys
import zipfile
from collections import defaultdict
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from uuid import uuid4

import numpy as np

from trustpcb.common import presentation as plots
from trustpcb.supplementary import a1_a2 as a1, b1, d, e1, e2
from trustpcb.supplementary.e1 import check, read_json, write_json, unique
from trustpcb.supplementary.e2 import BUDGETS, THRESHOLDS, FOLDS, ratio

OUTPUT = Path("outputs/supplementary/e3")
PROTOCOL = Path("docs/supplementary/e3_protocol.md")
D_COMMIT = "706b33ead090388e966b511f9c9b10d18043600d"
E2_COMMIT = "49fd2a329cb54c338f5dd5098c5297e036b342b2"
PRIMARY, BUDGET = .25, 20
SEED, REPLICATES = 24209199, 5000
CANDIDATE = "refit_D4"
COMPARATORS = ("refit_D1", "confidence_sum")
CONTROLS = ("count", "confidence_sum", "v1_sum", "oracle")
CELL = ("fold", "method", "budget")
TOL = 1e-12


def index(rows, keys):
    return unique(rows, lambda r: tuple(str(r[k]) for k in keys))


def compare(actual, saved, field):
    """Strict schemas, ordered lists, exact discrete values and absolute float tolerance."""
    if isinstance(actual, dict):
        check(actual.keys() == saved.keys(), f"Schema differs at {field}")
        return max((compare(v, saved[k], k) for k, v in actual.items()), default=0.)
    if isinstance(actual, (list, tuple)):
        check(isinstance(saved, (list, tuple)) and len(actual) == len(saved), f"Length differs at {field}")
        return max((compare(a, b, field) for a, b in zip(actual, saved)), default=0.)
    if isinstance(actual, float):
        delta = abs(actual-float(saved))
        check(delta <= (0 if field == "penalty" else TOL), f"Mismatch {field}, delta={delta}")
        return delta
    check((actual is None and saved in (None, "")) or
          (actual is not None and str(actual) == str(saved)), f"Mismatch {field}")
    return 0.


def verify_table(name, actual, saved, keys, audit):
    left, right = index(actual, keys), index(saved, keys)
    check(left and left.keys() == right.keys(), f"Incomplete coverage for {name}")
    for key, row in left.items():
        delta = compare(row, right[key], name)
        audit.append(dict(reference=name, identity="|".join(key), max_abs_delta=delta))


def beta_inventory(pop):
    return [dict(training_folds=list(scope), model=model,
                 application_folds=sorted(f for train, f in pop.cache if train == scope))
            for scope, model in sorted(pop.fits.items())]


def historical(pop, best):
    """Replay the complete original D workflow in original prediction order."""
    tables = {k: [] for k in ("fold_budget", "paired_differences", "outer_crops", "referrals")}
    fits = []
    for f in FOLDS:
        scores, fit = d.learned_fold(pop, f)
        fits.append(fit)
        for dest, data in zip(tables.values(), d.evaluate_fold(pop, f, best[f], scores), strict=True):
            dest.extend(data)
    lookup = index(tables["fold_budget"], CELL)
    for r in tables["paired_differences"]:
        for field in ("yield_rate", "residual_rate"):
            x, y = (lookup[str(r["fold"]), m, str(r["budget"])][field]
                    for m in (r["method"], r["comparator"]))
            r[field+"_delta"] = x-y if x is not None and y is not None else None
    tables.update(nested_fits=fits, beta_fits=beta_inventory(pop),
                  screening=d.decisions(tables["fold_budget"]))
    return tables


def replay(pop, folds, best, saved, audit):
    actual = historical(pop, best)
    for name, keys in (("nested_fits", ("outer_fold",)), ("beta_fits", ("training_folds",)),
                       ("outer_crops", ("fold", "method", "image")), ("fold_budget", CELL),
                       ("referrals", CELL), ("paired_differences", (*CELL, "comparator")),
                       ("screening", ("method",))):
        verify_table(name, actual[name], saved[name], keys, audit)
    frozen = {r["outer_fold"]: r["models"] for r in saved["nested_fits"]}
    beta = {tuple(r["training_folds"]): r["model"] for r in saved["beta_fits"]}
    # Independently replay the saved parameters, including their referral order.
    fixed = ThresholdPopulation(pop, folds, beta, .01)
    crops, referrals = [], []
    for f in FOLDS:
        features, _ = fixed.scored(d.FOLDS-{f}, f)
        predictions = transfer(frozen[f], features)
        _, _, crop_rows, selections = d.evaluate_fold(fixed, f, best[f], predictions)
        crops.extend(crop_rows)
        referrals.extend(selections)
    verify_table("frozen_scores", crops, saved["outer_crops"], ("fold", "method", "image"), audit)
    verify_table("frozen_referrals", referrals, saved["referrals"], CELL, audit)
    return frozen, beta


class ThresholdPopulation(d.Population):
    """Filter features and targets only. No fallback to fitting Beta on filtered rows."""

    def __init__(self, original, folds, beta, tau):
        super().__init__(list(original.assignment), e2.retained(original.rows, tau), folds)
        self.fits = beta

    def scored(self, training, held):
        check(tuple(sorted(training)) in self.fits, "Missing historical Beta scope")
        return super().scored(training, held)


def transfer(models, features):
    check(models.keys() == d.FEATURES.keys(), "Missing frozen scorer")
    return {m: d.predict(model, features) for m, model in models.items()}


def controls(folds, rows, saved, pooled, audit):
    fold_rows, pooled_rows = [], []
    for tau in THRESHOLDS:
        kept = e2.retained(rows, tau)
        fold_rows.extend(e2.by_fold(folds, kept, tau)[0])
        pooled_rows.extend(e2.review(list(folds), kept, tau, "all")[0])
    for name, actual, prior in (("E2 folds", fold_rows, saved), ("E2 pooled", pooled_rows, pooled)):
        verify_table(name, actual, prior, ("threshold", *CELL), audit)
    return index(fold_rows+pooled_rows, ("threshold", *CELL))


def verified(root, runs, provenance, report, audit):
    one, two, old = runs
    check(all(re.fullmatch("[0-9a-f]{32}", s) for s in runs), "Explicit hexadecimal run IDs required")
    assignment, rows, _, _, _ = e2.inputs(root, one, provenance, report)
    base, folder = root/e2.OUTPUT/two, root/d.OUTPUT/old
    hashes = provenance["input_sha256"]
    earlier = hashes.copy()

    def load(path):
        check(path.resolve() == path, "Redirected evidence")
        hashes[path.relative_to(root).as_posix()] = b1.digest(path)
        return read_json(path) if path.suffix == ".json" else a1.read(path)

    prior, status = load(base/"provenance.json"), load(base/"verification.json")
    check(prior["commit"] == E2_COMMIT and prior["run_uuid"] == two and prior["e1_run"] == one
          and prior["input_sha256"] == earlier and prior["fold_beta"] == provenance["fold_beta"]
          and prior["original_fold_sha256"] == e1.FINGERPRINT
          and prior["exported_fold_sha256"] == provenance["exported_fold_sha256"]
          and status["status"] == status["historical_replay"] == "PASS", "E2 identity or verification differs")
    for module in (e1, e2, d):
        path = Path(module.__file__).resolve()
        e2.fingerprint(path, prior["source_sha256"][path.relative_to(root).as_posix()])
    check(not (folder/"failure.json").exists(), "Incomplete historical D attempt")
    meta = load(folder/"provenance.json")
    check(meta["commit"] == D_COMMIT and meta["module_sha256"] == provenance["d_sha256"]
          and meta["penalties"] == list(d.LAMBDAS) and meta["budgets"] == list(BUDGETS)
          and meta["features"] == {m: [d.NAMES[j] for j in cols] for m, cols in d.FEATURES.items()}
          and meta["views"] == 11 and meta["fusion"] == list(b1.V1), "Historical D identity differs")
    pop, best, folds, identities = d.verified_inputs(root)
    check(pop.assignment == assignment and folds == meta["fold_assignments"]
          and meta["outer_best"] == {str(k): v for k, v in best.items()}
          and all(meta[k] == v for k, v in identities.items()), "D inputs differ")
    roster = load(root/e1.OUTPUT/one/"development_roster.csv")
    groups = {r["image"]: r["component_id"] for r in roster}
    check(groups == {r["image"]: r["component_id"] for r in folds}, "D component mismatch")
    provenance.update(d_inputs=identities, d_commit=D_COMMIT, e2_commit=E2_COMMIT)
    saved = {k: meta[k] for k in ("nested_fits", "beta_fits")}
    for name in ("outer_crops.csv", "fold_budget.csv", "paired_differences.csv",
                 "referrals.json", "screening.json"):
        saved[Path(name).stem] = load(folder/name)
    report["stage"] = "historical D replay"
    frozen, beta = replay(pop, folds, best, saved, audit)
    for fit in provenance["fold_beta"]:
        compare(fit["model"], beta[tuple(fit["training_folds"])], "outer Beta")
    report["stage"] = "E2 controls"
    for name in ("fold_results.csv", "pooled_results.csv"):
        e2.fingerprint(base/name, prior["output_sha256"][name])
    refs = controls(assignment, rows, load(base/"fold_results.csv"), load(base/"pooled_results.csv"), audit)
    provenance.update(historical_beta=saved["beta_fits"], frozen_models=frozen)
    return pop, folds, groups, frozen, beta, refs


def random_control(counts, errors, budget):
    n = sum(v > 0 for v in counts.values())
    k = min(len(counts)*budget//100, n)
    total, predictions = sum(errors.values()), sum(counts.values())
    p = k/n if n else 0.
    captured, workload = p*total, p*predictions
    return dict(crops=len(counts), reviewed_crops=k, actual_percent=ratio(k, len(counts), 100),
                reviewed_predictions=workload, captured=captured, total_errors=total,
                capture=p if total else None, yield_rate=ratio(captured, workload),
                remaining_errors=total-captured, automatic_predictions=predictions-workload,
                residual_rate=ratio(total-captured, predictions-workload))


def optimum(counts, errors, k, cap):
    """Exact cost and cardinality states. Descending cardinality prevents item reuse."""
    states = [{0: (0, ())}] + [{} for _ in range(k)]
    for image in sorted(counts):
        cost = counts[image]
        if not cost or cost > cap:
            continue
        for j in range(k, 0, -1):
            for w, (value, ids) in states[j-1].items():
                new = w+cost
                gain = value+errors[image]
                if new <= cap and (new not in states[j] or gain > states[j][new][0]):
                    states[j][new] = (gain, ids+(image,))
    check(states[k], "No feasible constrained selection")
    cost = max(states[k], key=lambda w: (states[k][w][0], -w))
    return states[k][cost][1]


def ceiling(counts, errors, comparator, k):
    def valid(ids):
        return len(set(ids)) == len(ids) == k and all(counts[i] > 0 for i in ids)
    check(valid(comparator), "Infeasible comparator")
    cap = 105*sum(counts[i] for i in comparator)//100
    ids = optimum(counts, errors, k, cap)
    cost = sum(counts[i] for i in ids)
    baseline = sum(errors[i] for i in comparator)
    best = sum(errors[i] for i in ids)
    upper = sum(sorted(errors.values(), reverse=True)[:k])
    total = sum(errors.values())
    check(valid(ids) and cost <= cap and baseline <= best <= upper, "Oracle constraints violated")
    return ids, dict(k=k, cap=cap, reviewed_predictions=cost, total_errors=total,
        comparator_captured=baseline, constrained_captured=best, crop_only_captured=upper,
        constrained_capture=ratio(best, total), crop_only_capture=ratio(upper, total),
        headroom_pp=ratio(best-baseline, total, 100), ceiling_loss_pp=ratio(upper-best, total, 100))


def occurrences(groups, draws):
    """Each draw moves a whole component. Image and draw index identify a copy."""
    return [(i, j) for j, g in enumerate(draws) for i in groups[g]]


def bootstrap(fold_data, components, replicates=REPLICATES):
    rng = np.random.default_rng(SEED)
    deltas = np.zeros((replicates, len(COMPARATORS)))
    check(set(fold_data) == set(FOLDS), "Missing bootstrap fold")
    for f in FOLDS:
        counts, errors, scores = fold_data[f]
        grouped = defaultdict(list)
        for i in sorted(counts):
            grouped[components[i]].append(i)
        groups = [grouped[g] for g in sorted(grouped)]
        # Sort once. Expanding each image by its draw multiplicity in occurrence
        # order gives the same top k as sorting the expanded (score, ID, draw) list.
        images = sorted(counts)
        position = {i: j for j, i in enumerate(images)}
        membership = np.empty(len(images), dtype=int)
        for g, members in enumerate(groups):
            for i in members:
                membership[position[i]] = g
        draws = rng.integers(len(groups), size=(replicates, len(groups)))
        multiplicity = np.array([np.bincount(row, minlength=len(groups)) for row in draws])[:, membership]
        eligible = np.array([counts[i] > 0 for i in images])
        k = np.minimum(multiplicity.sum(axis=1)*BUDGET//100, multiplicity[:, eligible].sum(axis=1))
        y = np.array([errors[i] for i in images])
        totals = multiplicity @ y
        captures = []
        for method in (CANDIDATE, *COMPARATORS):
            order = [position[i] for i in d.referrals(scores[method], counts, 100)]
            weight = multiplicity[:, order]
            chosen = np.minimum(weight, np.maximum(0, k[:, None]-weight.cumsum(axis=1)+weight))
            check(np.array_equal(chosen.sum(axis=1), k), "Resampled budget differs")
            captures.append(chosen @ y[order])
        for col, captured in enumerate(captures[1:]):
            deltas[:, col] += np.divide(captures[0]-captured, totals,
                out=np.full(replicates, np.nan), where=totals > 0)
    intervals = {}
    for ref, values in zip(COMPARATORS, deltas.T):
        valid = values[np.isfinite(values)]*100/len(FOLDS)
        lo, hi = map(float, np.percentile(valid, [2.5, 97.5], method="linear")) if len(valid) else (None, None)
        intervals[ref] = dict(lower_pp=lo, upper_pp=hi, valid=len(valid), undefined=replicates-len(valid))
    return intervals


def average(values):
    values = list(values)
    return mean(values) if values and None not in values else None


def decision(ref, cells, ceilings, interval):
    gains, headroom = [], []
    budgets, workload = True, True
    for f in FOLDS:
        a, b = (cells[f, m] for m in (CANDIDATE, ref))
        h = ceilings[f, ref]
        total = a["total_errors"]
        check(total == b["total_errors"] == h["total_errors"], "Primary populations differ")
        gains.append(Fraction(100*(a["captured"]-b["captured"]), total) if total else None)
        headroom.append(Fraction(100*(h["constrained_captured"]-b["captured"]), total) if total else None)
        budgets &= a["reviewed_crops"] == b["reviewed_crops"]
        workload &= 100*a["reviewed_predictions"] <= 105*b["reviewed_predictions"]
    gain, room = average(gains), average(headroom)
    feasible = room is not None and room >= 2
    positive = interval["lower_pp"] is not None and interval["lower_pp"] > 0
    passed = feasible and gain is not None and gain >= 1 and positive and budgets and workload
    return dict(threshold=PRIMARY, budget=BUDGET, method=CANDIDATE, comparator=ref,
                gain_pp=float(gain) if gain is not None else None, **interval,
                constrained_headroom_pp=float(room) if room is not None else None,
                feasibility="eligible" if feasible else "ineligible", matched_budgets=budgets,
                within_workload=workload, positive_lower_bound=positive,
                decision="PASS" if passed else "FAIL")


def rank(tau, fold, data, refs, tables, ids):
    counts, errors, scores = data
    n, total = sum(v > 0 for v in counts.values()), sum(counts.values())
    population = dict(threshold=tau, fold=fold, eligible=n, empty=len(counts)-n, retained=total)
    tables["population"].append(dict(**population, crops=len(counts), incorrect=sum(errors.values())))
    output = tables["pooled_results" if fold == "all" else "fold_results"]
    for budget in BUDGETS:
        k = min(n, len(counts)*budget//100)
        selected = {m: d.referrals(s, counts, budget) for m, s in scores.items()}
        metrics = {m: a1.workload(list(counts), s, counts, errors, budget) for m, s in scores.items()}
        metrics["random_expected"] = random_control(counts, errors, budget)
        for m, record in metrics.items():
            key = dict(threshold=tau, fold=fold, method=m, budget=budget)
            check(record["reviewed_crops"] == k and record["captured"] <= metrics["oracle"]["captured"]+TOL,
                  "Budget or oracle violation")
            if m in selected:
                images = selected[m]
                check(len(set(images)) == k and sum(errors[i] for i in images) == record["captured"]
                      and sum(counts[i] for i in images) == record["reviewed_predictions"], "Referral mismatch")
                ids.append(dict(**key, images=images))
            if m in CONTROLS:
                saved = refs[str(tau), str(fold), m, str(budget)]
                compare(record, {field: saved[field] for field in record}, m)
            output.append(dict(**population, method=m, budget=budget, **record,
                               workload_fraction=ratio(record["reviewed_predictions"], total),
                               coverage=ratio(k, len(counts))))
            for ref in COMPARATORS:
                base = metrics[ref]
                tables["paired_differences"].append(dict(**key, comparator=ref,
                    gain_pp=ratio(record["captured"]-base["captured"], record["total_errors"], 100),
                    workload_delta=record["reviewed_predictions"]-base["reviewed_predictions"],
                    workload_ratio=ratio(record["reviewed_predictions"], base["reviewed_predictions"])))
        if (tau, budget) == (PRIMARY, BUDGET) and fold != "all":
            for ref in COMPARATORS:
                choices, h = ceiling(counts, errors, selected[ref], k)
                tables["oracle_headroom"].append(dict(threshold=tau, budget=budget, fold=fold, comparator=ref, **h))
                ids.append(dict(threshold=tau, fold=fold, budget=budget, method="constrained_"+ref, images=choices))


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        for b in (r["budget"], "all"):
            groups[r["threshold"], b, r["method"]].append(r)
    result = []
    for (tau, b, m), rows in groups.items():
        check(len(rows) == (15 if b == "all" else 5), "Incomplete fold summary")
        means = {k+"_mean": average(r[k] for r in rows) for k in
                 ("capture", "reviewed_predictions", "workload_fraction", "coverage", "yield_rate", "residual_rate")}
        result.append(dict(threshold=tau, budget=b, method=m, cells=len(rows), **means,
            ratio_of_sums=ratio(sum(r["captured"] for r in rows), sum(r["total_errors"] for r in rows))))
    return result


def evaluate(evidence, provenance, replicates=REPLICATES):
    original, folds, groups, frozen, beta, refs = evidence
    tables, ids = defaultdict(list), []
    provenance["refits"] = []
    primary = {}
    for tau in THRESHOLDS:
        pop = ThresholdPopulation(original, folds, beta, tau)
        pooled_counts, pooled_errors, pooled_scores = {}, {}, defaultdict(dict)
        for f in FOLDS:
            features, manual = pop.scored(d.FOLDS-{f}, f)
            counts = manual["count"]
            transferred = transfer(frozen[f], features)
            predictions, fit = d.learned_fold(pop, f)
            provenance["refits"].append(dict(threshold=tau, **fit))
            if tau == .01:
                compare(fit["models"], frozen[f], "baseline refit")
            for m, model in fit["models"].items():
                past, new = frozen[f][m]["penalty"], model["penalty"]
                tables["selected_penalties"].append(dict(threshold=tau, fold=f, method=m,
                    historical=past, selected=new, changed=past != new, difference=new-past))
            scores = {m: manual[m] for m in CONTROLS if m != "oracle"}
            raw = scores.copy()
            for label, output in (("transfer", transferred), ("refit", predictions)):
                for m, (values, clipped) in output.items():
                    raw[label+"_"+m], scores[label+"_"+m] = values, clipped
            errors = d.targets(pop, features)
            scores["oracle"] = raw["oracle"] = errors
            for m, values in scores.items():
                pooled_scores[m].update(values)
                for i, value in values.items():
                    tables["crop_scores"].append(dict(threshold=tau, fold=f, image=i, component=groups[i],
                        count=counts[i], errors=errors[i], method=m, raw_score=raw[m][i], score=value,
                        clipped=value != raw[m][i]))
            pooled_counts.update(counts)
            pooled_errors.update(errors)
            data = counts, errors, scores
            rank(tau, f, data, refs, tables, ids)
            if tau == PRIMARY:
                primary[f] = data
        rank(tau, "all", (pooled_counts, pooled_errors, pooled_scores), refs, tables, ids)
        print("Completed threshold", tau, flush=True)
    tables["method_budget"] = summarize(tables["fold_results"])
    cells = {(r["fold"], r["method"]): r for r in tables["fold_results"]
             if (r["threshold"], r["budget"]) == (PRIMARY, BUDGET)}
    ceilings = {(r["fold"], r["comparator"]): r for r in tables["oracle_headroom"]}
    intervals = bootstrap(primary, groups, replicates)
    screening = {}
    for label, ref in zip(("scientific_improvement", "operational_competitiveness"), COMPARATORS):
        outcome = decision(ref, cells, ceilings, intervals[ref])
        tables["bootstrap_summary"].append(outcome)
        screening[label] = outcome
    return tables, ids, screening


def figures(folder, tables):
    data = {(r["threshold"], r["method"]): r for r in tables["method_budget"] if r["budget"] == BUDGET}
    labels = {CANDIDATE: "Refitted D4", "refit_D1": "Refitted D1", "confidence_sum": "Confidence sum",
              "transfer_D4": "Frozen D4"}
    styles = {m: plots.SeriesStyle(labels[m], s.color, s.marker, s.line)
              for m, s in zip(labels, plots.STYLES.values())}
    for name, methods in (("capture", (CANDIDATE, *COMPARATORS)), ("gain", COMPARATORS),
                          ("transfer", (CANDIDATE, "transfer_D4")), ("workload", (CANDIDATE, *COMPARATORS))):
        xlabel = "Mean reviewed predictions per fold" if name == "workload" else "Raw confidence threshold"
        ylabel = "Refitted D4 gain (pp)" if name == "gain" else "Mean retained-error capture"
        fig, ax = plots.figure(xlabel, ylabel, title="Development folds at 20% crop review")
        source = []
        for m in methods:
            x, y = [], []
            for tau in THRESHOLDS:
                row = data[tau, m]
                value, candidate = row["capture_mean"], data[tau, CANDIDATE]["capture_mean"]
                if name == "gain":
                    value = None if None in (candidate, value) else 100*(candidate-value)
                x.append(row["reviewed_predictions_mean"] if name == "workload" else tau)
                y.append(value)
                source.append(dict(method=m, threshold=tau, reviewed_predictions=row["reviewed_predictions_mean"],
                                   gain_pp=value if name == "gain" else None, capture=row["capture_mean"]))
            plots.plot_series(ax, x, y, styles[m], kind="points" if name == "workload" else "line")
        if name != "workload":
            ax.set_xticks(THRESHOLDS)
        ax.legend(title="Comparator" if name == "gain" else None)
        plots.export_report(folder/name, fig, source, precision=dict(capture=4, gain_pp=3, reviewed_predictions=1))
    rows = tables["bootstrap_summary"]
    fig, ax = plots.figure("Comparator", "Refitted D4 gain (pp)", title="Threshold 0.25 at 20% crop review")
    ax.axhline(0, color="#444444", linestyle=":")
    plots.plot_series(ax, [labels[r["comparator"]] for r in rows], [r["gain_pp"] for r in rows],
                      styles[CANDIDATE], kind="points",
                      bounds=([r["lower_pp"] for r in rows], [r["upper_pp"] for r in rows]),
                      interval_label="conditional 95% CI")
    ax.legend()
    plots.export_report(folder/"uncertainty", fig, rows, precision=dict(gain_pp=3, lower_pp=3, upper_pp=3))


def archive(folder):
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    temp = folder/"e3_results.partial"
    with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for path in paths:
            z.write(path, path.relative_to(folder).as_posix())
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None and len(z.namelist()) == len(paths), "Archive integrity failure")
    temp.rename(folder/"e3_results.zip")


def source_identity(root):
    identity = e2.source_identity(root)
    path = Path(__file__).resolve()
    identity["source_sha256"][path.relative_to(root).as_posix()] = b1.digest(path)
    identity["d_sha256"] = b1.digest(Path(d.__file__))
    return identity


def attempt(root, runs):
    folder = root/OUTPUT/uuid4().hex
    check(folder.resolve() == folder, "Redirected output")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(folder.relative_to(root), flush=True)
    audit = []
    report = dict(historical_integrity="FAIL", execution="FAIL", stage="evidence")
    provenance = dict(author="DWSH", run_uuid=folder.name, e1_run=runs[0], e2_run=runs[1], d_run=runs[2],
        thresholds=THRESHOLDS, budgets=BUDGETS, primary=[PRIMARY, BUDGET], comparators=COMPARATORS,
        seed=SEED, replicates=REPLICATES, interval="paired component percentile 95%, fixed scores",
        float_atol=TOL, integer_atol=0, lambdas=d.LAMBDAS, weights=b1.V1, features=d.FEATURES,
        feature_names=d.NAMES, calibration="D full 0.01 Beta scopes, unchanged across thresholds",
        python=sys.version.split()[0], packages={k: version(k) for k in ("numpy", "scipy", "matplotlib")})
    try:
        provenance.update(source_identity(root))
        (folder/"methodology.md").write_bytes((root/PROTOCOL).read_bytes())
        evidence = verified(root, runs, provenance, report, audit)
        a1.write(folder/"historical_replay.csv", audit)
        report.update(historical_integrity="PASS", replay_records=len(audit), stage="threshold analysis")
        tables, ids, screening = evaluate(evidence, provenance)
        report["stage"] = "reports"
        for name, rows in tables.items():
            a1.write(folder/(name+".csv"), rows)
        write_json(folder/"referrals.json", ids)
        write_json(folder/"screening.json", screening)
        figures(folder.relative_to(root), tables)
        for name, digest in provenance["input_sha256"].items():
            e2.fingerprint(root/name, digest)
        provenance["output_sha256"] = {p.relative_to(folder).as_posix(): b1.digest(p)
                                       for p in folder.rglob("*") if p.is_file()}
        write_json(folder/"provenance.json", provenance)
        report.update(execution="PASS", stage="complete")
        write_json(folder/"verification.json", report)
        archive(folder)
    except Exception as exc:
        report.update(execution="FAIL", error_type=type(exc).__name__,
                      reason=str(exc).replace(str(root), "<checkout>") if isinstance(exc, (KeyError, ValueError))
                      else "Missing evidence or processing failure")
        if isinstance(exc, FileNotFoundError) and exc.filename:
            report["missing_file"] = Path(exc.filename).name
        if audit and not (folder/"historical_replay.csv").exists():
            a1.write(folder/"historical_replay.csv", audit)
        if not (folder/"provenance.json").exists():
            write_json(folder/"provenance.json", provenance)
        failure = folder/"verification.json"
        if failure.exists():
            failure.rename(folder/"pre_archive.json")
        write_json(failure, report)
        raise RuntimeError("E3 FAIL: inspect private verification.json") from None
    print("E3 execution PASS", (folder/"e3_results.zip").relative_to(root))
    return folder


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e1", "e2", "d"):
        parser.add_argument("--"+name+"-run", required=True)
    args = parser.parse_args()
    root = e1.find_project_root()
    check(sys.platform == "linux" and root == Path.cwd() and Path(sys.prefix).resolve() == (root/".conda").resolve(),
          "Use project Conda Python at the DICC checkout root")
    runs = (args.e1_run, args.e2_run, args.d_run)
    check(all(re.fullmatch("[0-9a-f]{32}", s) for s in runs), "Invalid UUID")
    attempt(root, runs)


if __name__ == "__main__":
    run()
