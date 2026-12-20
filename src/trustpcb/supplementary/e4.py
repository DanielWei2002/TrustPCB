"""Exploratory referral of threshold-induced misses. Author: DWSH."""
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
from trustpcb.supplementary import a1_a2 as a1, b1, e1, e2, e3
from trustpcb.supplementary.e1 import check, unique, read_json, write_json
from trustpcb.supplementary.e2 import FOLDS, BUDGETS, ratio

OUTPUT = Path("outputs/supplementary/e4")
PROTOCOL = Path("docs/supplementary/e4_protocol.md")
E3_COMMIT = "8db8af4116aee3878df2a097a3ed6f31eeb5ce8e"
THRESHOLDS = (.10, .25, .40, .50)
LIMITS = (1, 3, 5, "all")
PRIMARY, BUDGET, TOP = .40, 20, 3
SEED, REPLICATES = 24209199, 5000
SIGNALS = ("raw", "calibrated", "consistency", "stability", "weighted", "spatial")
SELECTOR = "calibrated_sum"
RANDOM = "random_expected"


def decomposition(rows, gt, tau):
    original = e2.matched(rows)
    retained = e2.retained(rows, tau)
    current = e2.matched(retained)
    discarded = [r for r in rows if .01 <= r["raw_confidence"] < tau]
    targets = {r["prediction_id"]: r["matched_gt_id_iou50"] for r in discarded if r["correct_iou50"]}
    check(len(discarded)+len(retained) == len(rows) and len(targets) == len(original-current)
          and set(targets.values()) == original-current, "Candidate to GT correspondence differs")
    missed = dict(threshold=tau, **e2.misses(gt, original, current))
    return retained, discarded, targets, missed


def verify_population(folds, rows, gt, population, decomposition_rows):
    unique(rows, lambda r: r["prediction_id"])
    check(all(folds.get(r["image"]) == r["fold"] for r in rows), "Foreign crop or fold")
    actual, missed = [], []
    for tau in (.01, *THRESHOLDS):
        kept, _, _, m = decomposition(rows, gt, tau)
        missed.append(m)
        n, correct = len(kept), sum(r["correct_iou50"] for r in kept)
        active = len({r["image"] for r in kept})
        actual.append(dict(**m, crops=len(folds), eligible=active, empty=len(folds)-active,
            retained=n, correct=correct, incorrect=n-correct, error_prevalence=ratio(n-correct, n),
            precision=ratio(correct, n), gt=len(gt), unique_matched=correct, recall=ratio(correct, len(gt))))
    for label, table, saved in (("population", actual, population), ("misses", missed, decomposition_rows)):
        e3.verify_table(label, table, saved, ("threshold",), [])


def inputs(root, runs, meta, report):
    one, two, three = runs
    check(all(re.fullmatch("[0-9a-f]{32}", s) for s in runs), "Explicit run UUIDs required")
    folds, rows, gt, _, _ = e2.inputs(root, one, meta, report)
    hashes = meta["input_sha256"]
    original = hashes.copy()

    def load(path):
        check(path.resolve() == path, "Redirected evidence")
        hashes[path.relative_to(root).as_posix()] = b1.digest(path)
        return read_json(path) if path.suffix == ".json" else a1.read(path)

    base, previous = root/e2.OUTPUT/two, root/e3.OUTPUT/three
    p, v = load(base/"provenance.json"), load(base/"verification.json")
    h, status = load(previous/"provenance.json"), load(previous/"verification.json")
    check(v["status"] == v["historical_replay"] == "PASS" and p["commit"] == e3.E2_COMMIT
          and p["run_uuid"] == two and p["e1_run"] == one and p["input_sha256"] == original,
          "E2 checkpoint differs")
    check(status["historical_integrity"] == status["execution"] == "PASS"
          and h["commit"] == E3_COMMIT and (h["e1_run"], h["e2_run"], h["run_uuid"]) == runs
          and h["e2_commit"] == p["commit"], "E3 checkpoint differs")
    for saved in (p, h):
        for field in ("original_fold_sha256", "exported_fold_sha256", "fold_beta", "e1_commit"):
            check(saved[field] == meta[field], f"Historical {field} differs")
    for name in (*original, (e2.OUTPUT/two/"provenance.json").as_posix(),
                 (e2.OUTPUT/two/"verification.json").as_posix()):
        check(h["input_sha256"][name] == hashes[name], "E3 input fingerprint differs")
    for module in (e1, e2, e3, a1.beta, e1.analysis):
        name = "src/"+module.__name__.replace(".", "/")+".py"
        e2.fingerprint(Path(module.__file__), h["source_sha256"][name])
    for name in ("population_recall.csv", "missed_decomposition.csv"):
        e2.fingerprint(base/name, p["output_sha256"][name])
    verify_population(folds, rows, gt, load(base/"population_recall.csv"), load(base/"missed_decomposition.csv"))
    groups = {r["image"]: r["component_id"] for r in load(root/e1.OUTPUT/one/"development_roster.csv")}
    meta.update(e2_commit=p["commit"], e3_commit=h["commit"])
    # Apply directly to preserve C without a round trip through 1 - (1 - C).
    for fit in meta["fold_beta"]:
        held = [r for r in rows if r["fold"] == fit["validation_fold"]]
        probabilities = a1.beta.apply_calibrator(fit["model"], [r["raw_confidence"] for r in held])
        for row, c in zip(held, probabilities, strict=True):
            check(0 <= c <= 1 and 1-c == row["q"], "Out-of-fold confidence differs")
            row["oof"] = float(c)
    return folds, rows, gt, groups


def scores(p, c, sc, sl, box, retained_boxes):
    """Inference interface contains only saved detector signals and coordinates."""
    overlap = max((e1.analysis.iou(box, other) for other in retained_boxes), default=0.)
    return dict(raw=p, calibrated=c, consistency=sc, stability=sl,
                weighted=.89*c+.01*sc+.10*sl, spatial=c*(1-overlap))


def candidates(images, kept, discarded):
    boxes = defaultdict(list)
    for r in kept:
        boxes[r["image"]].append(e2.geometry(r)[1])
    groups = {i: [] for i in images}
    for r in discarded:
        image = r["image"]
        values = scores(r["raw_confidence"], r["oof"], r["class_consistency"],
                        r["localisation_stability"], e2.geometry(r)[1], boxes[image])
        groups[image].append(dict(prediction_id=r["prediction_id"], source_row=int(r["source_row"]), **values))
    return groups


def crop_scores(group):
    result = dict(count=len(group))
    for key in SIGNALS[:-1]:
        result[key+"_sum"] = math.fsum(r[key] for r in group)
    for key in ("raw", "calibrated"):
        result[key+"_max"] = max((r[key] for r in group), default=0.)
    return result


def ordered(group, method, targets):
    def key(r):
        value = int(r["prediction_id"] in targets) if method == "oracle" else r[method]
        return -value, r["source_row"]
    return [r["prediction_id"] for r in sorted(group, key=key)]


def capacity(n, limit):
    return n if limit == "all" else min(n, limit)


def random_hits(n, t, m):
    return (m*t/n if n else 0., 1-math.comb(n-t, m)/math.comb(n, m))


def constrained(counts, hits, comparator, k):
    check(len(comparator) == len(set(comparator)) == k, "Invalid comparator selection")
    cap = 105*sum(counts[i] for i in comparator)//100
    # Exact cardinality makes the positive-cost shift a constant k for every solution.
    ids = e3.optimum({i: n+1 for i, n in counts.items()}, hits, k, cap+k)
    cost = sum(counts[i] for i in ids)
    value = sum(hits[i] for i in ids)
    check(len(ids) == len(set(ids)) == k and cost <= cap and
          sum(hits[i] for i in comparator) <= value <= sum(sorted(hits.values(), reverse=True)[:k]),
          "Constrained oracle violation")
    return ids, cap, cost, value


def metrics(total, captured, presented, crops, positive):
    return dict(targets=total, captured=captured, remaining=total-captured, capture=ratio(captured, total),
                presented=presented, reviewed_crops=crops, crops_with_hits=positive,
                candidate_yield=ratio(captured, presented), candidates_per_hit=ratio(presented, captured),
                candidates_per_crop=ratio(presented, crops))


def select(values, k):
    return sorted(values, key=lambda i: (-values[i], i))[:k]


def headroom(key, stage, limit, total, ceiling, baseline, weighted, cap=None, cost=None):
    return dict(**key, stage=stage, limit=limit, targets=total, oracle_hits=ceiling,
                comparator_hits=baseline, weighted_hits=weighted, workload_cap=cap, oracle_workload=cost,
                headroom_pp=ratio(ceiling-baseline, total, 100),
                gap_to_weighted_pp=ratio(ceiling-weighted, total, 100) if weighted is not None else None)


def crop_review(key, groups, hits, tables, audit):
    k = len(groups)*key["budget"]//100
    values = {i: crop_scores(g) for i, g in groups.items()}
    counts = {i: len(g) for i, g in groups.items()}
    selections = {m: select({i: v[m] for i, v in values.items()}, k) for m in next(iter(values.values()))}
    selections["oracle"] = select(hits, k)
    fixed = selections[SELECTOR]
    workload = sum(counts[i] for i in fixed)
    total = sum(hits.values())
    ceiling = sum(hits[i] for i in selections["oracle"])
    captured = {}
    for method, ids in [*selections.items(), (RANDOM, list(groups))]:
        random = method == RANDOM
        factor = k/len(groups) if random else 1
        value = factor*sum(hits[i] for i in ids)
        cost = factor*sum(counts[i] for i in ids)
        positive = factor*sum(hits[i] > 0 for i in ids)
        check(value <= ceiling+e3.TOL, "Crop-only oracle exceeded")
        captured[method] = value
        tables["crop_fold_results"].append(dict(**key, method=method,
            selected_empty=factor*sum(not counts[i] for i in ids), relative_workload=ratio(cost, workload),
            **metrics(total, value, cost, k, positive)))
    baseline, weighted = captured[SELECTOR], captured["weighted_sum"]
    tables["oracle_headroom"].append(headroom(key, "crop_only", "all", total, ceiling, baseline, weighted))
    if key["threshold"] == PRIMARY and key["budget"] == BUDGET and key["fold"] != "pooled":
        ids, cap, cost, value = constrained(counts, hits, fixed, k)
        selections["constrained"] = ids
        tables["oracle_headroom"].append(headroom(key, "constrained", "all", total, value, baseline,
                                                 None, cap, cost))
    audit.append(dict(**key, selections=selections))
    return fixed


def candidate_review(key, fixed, groups, hits, orders, targets, tables):
    total = sum(hits.values())
    selected = sum(hits[i] for i in fixed)
    full = sum(len(groups[i]) for i in fixed)
    check(len(fixed) == len(set(fixed)) == len(groups)*key["budget"]//100, "Crop budget differs")
    for limit in LIMITS:
        quotas = {i: capacity(len(groups[i]), limit) for i in fixed}
        workload = sum(quotas.values())
        ceiling = sum(min(hits[i], quotas[i]) for i in fixed)
        values = {}
        signatures = {}
        for method in (*SIGNALS, "oracle", RANDOM):
            if method == RANDOM:
                expected = [random_hits(len(groups[i]), hits[i], quotas[i]) for i in fixed]
                captured, positive = (math.fsum(r[j] for r in expected) for j in (0, 1))
            else:
                presented = {i: orders[i][method][:quotas[i]] for i in fixed}
                check({i: len(v) for i, v in presented.items()} == quotas, "Presentation capacity differs")
                signatures[method] = tuple((i, len(ids)) for i, ids in presented.items())
                gt = [targets[p] for ids in presented.values() for p in ids if p in targets]
                captured = len(set(gt))
                check(captured == len(gt), "Repeated target in presented predictions")
                positive = sum(any(p in targets for p in ids) for ids in presented.values())
            check(captured <= ceiling+e3.TOL and (method != "oracle" or captured == ceiling)
                  and (limit != "all" or captured == selected), "Candidate oracle or all-candidate violation")
            values[method] = captured
            tables["candidate_fold_results"].append(dict(**key, limit=limit, method=method,
                selected_targets=selected, conditional_capture=ratio(captured, selected),
                full_workload=full, workload_reduction=ratio(full-workload, full),
                **metrics(total, captured, workload, len(fixed), positive)))
        baseline, weighted = values["calibrated"], values["weighted"]
        matched = signatures["weighted"] == signatures["calibrated"]
        check(matched, "Mismatched crop identities or candidate capacities")
        tables["oracle_headroom"].append(headroom(key, "fixed_crop", limit, total, ceiling,
                                                 baseline, weighted, workload, workload))
        tables["paired_differences"].append(dict(**key, limit=limit, targets=total, presented=workload,
            matched=matched, calibrated_hits=baseline, weighted_hits=weighted, oracle_hits=ceiling,
            gain_pp=ratio(weighted-baseline, total, 100), headroom_pp=ratio(ceiling-baseline, total, 100)))


def diagnostics(tau, fold, groups, targets):
    rows = [r for group in groups.values() for r in group]
    y = [int(r["prediction_id"] in targets) for r in rows]
    for m in SIGNALS:
        yield dict(threshold=tau, fold=fold, method=m, candidates=len(y), positives=sum(y),
                   prevalence=ratio(sum(y), len(y)), **a1.risk.metrics([r[m] for r in rows], y))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["fold"] != "pooled":
            groups[r["threshold"], r["budget"], r.get("limit", "all"), r["method"]].append(r)
    results = []
    for (tau, b, limit, method), group in groups.items():
        check(len(group) == 5 and {r["fold"] for r in group} == set(FOLDS), "Missing grouped results")
        fields = set(group[0])-{"threshold", "budget", "limit", "method", "fold"}
        summary = {k+"_mean": e3.average(r[k] for r in group) for k in sorted(fields)}
        results.append(dict(threshold=tau, budget=b, limit=limit, method=method,
            ratio_of_sums=ratio(sum(r["captured"] for r in group), sum(r["targets"] for r in group)), **summary))
    return results


def bootstrap(data, components, replicates=REPLICATES):
    """Expand ordered crop occurrences by component frequency, retaining copy-specific GT credit."""
    rng = np.random.default_rng(SEED)
    delta = np.zeros(replicates)
    for f in FOLDS:
        # The within-crop top-three outcome is fixed for every copy of that crop.
        values = data[f]
        images = select({i: v["score"] for i, v in values.items()}, len(values))
        labels = sorted({components[i] for i in images})
        position = {g: j for j, g in enumerate(labels)}
        membership = [position[components[i]] for i in images]
        draws = rng.integers(len(labels), size=(replicates, len(labels)))
        copies = np.array([np.bincount(row, minlength=len(labels)) for row in draws])[:, membership]
        k = copies.sum(axis=1)*BUDGET//100
        chosen = np.minimum(copies, np.maximum(0, k[:, None]-copies.cumsum(axis=1)+copies))
        check(np.array_equal(chosen.sum(axis=1), k), "Resampled crop budget mismatch")
        total = copies @ np.array([values[i]["targets"] for i in images])
        difference = chosen @ np.array([values[i]["delta"] for i in images])
        delta += np.divide(difference, total, out=np.full(replicates, np.nan), where=total > 0)
    valid = delta[np.isfinite(delta)]*100/len(FOLDS)
    lo, hi = map(float, np.percentile(valid, [2.5, 97.5], method="linear")) if len(valid) else (None, None)
    return dict(lower_pp=lo, upper_pp=hi, valid=len(valid), undefined=replicates-len(valid))


def decision(rows, interval):
    primary = [r for r in rows if (r["threshold"], r["budget"], r["limit"]) == (PRIMARY, BUDGET, TOP)
               and r["fold"] != "pooled"]
    check(len(primary) == 5 and {r["fold"] for r in primary} == set(FOLDS), "Incomplete primary cells")
    def effect(field):
        return e3.average(Fraction(100*(r[field]-r["calibrated_hits"]), r["targets"]) if r["targets"]
                          else None for r in primary)
    gain, room = effect("weighted_hits"), effect("oracle_hits")
    eligible = room is not None and room >= 2
    matched = all(r["matched"] for r in primary)
    passed = matched and eligible and gain >= 1 and interval["lower_pp"] is not None and interval["lower_pp"] > 0
    return dict(threshold=PRIMARY, budget=BUDGET, limit=TOP, selector=SELECTOR,
                matched_crops_and_capacity=matched, candidate="weighted", comparator="calibrated", **interval,
                gain_pp=float(gain) if gain is not None else None,
                headroom_pp=float(room) if room is not None else None,
                feasibility="eligible" if eligible else "ineligible",
                scientific_improvement="PASS" if passed else "FAIL")


def evaluate(evidence, replicates=REPLICATES):
    folds, rows, gt, components = evidence
    tables, audit, primary = defaultdict(list), [], {}
    for tau in THRESHOLDS:
        kept, discarded, targets, missed = decomposition(rows, gt, tau)
        tables["missed_decomposition"].append(missed)
        groups = candidates(folds, kept, discarded)
        hits, orders = {}, {}
        retained_images = {r["image"] for r in kept}
        for i, group in groups.items():
            hits[i] = sum(r["prediction_id"] in targets for r in group)
            orders[i] = {m: ordered(group, m, targets) for m in (*SIGNALS, "oracle")}
            if orders[i]["raw"] != orders[i]["calibrated"]:
                # A monotone Beta map can collapse distinct raw scores into ties.
                by_id = {r["prediction_id"]: r["calibrated"] for r in group}
                check([by_id[p] for p in orders[i]["raw"]] == [by_id[p] for p in orders[i]["calibrated"]],
                      "Confidence ranking changed outside calibrated ties")
            ranks = {m: {pid: j for j, pid in enumerate(ids, 1)} for m, ids in orders[i].items()}
            for r in group:
                pid = r["prediction_id"]
                tables["candidate_audit"].append(dict(threshold=tau, fold=folds[i], image=i, **r,
                    target_gt=targets.get(pid), **{m+"_rank": values[pid] for m, values in ranks.items()}))
        check(sum(hits.values()) == missed["threshold_induced"], "Incomplete crop target population")
        for f in (*FOLDS, "pooled"):
            subset = {i: g for i, g in groups.items() if f == "pooled" or folds[i] == f}
            counts = {i: hits[i] for i in subset}
            tables["population"].append(dict(threshold=tau, fold=f, crops=len(subset),
                zero_retained=sum(i not in retained_images for i in subset),
                zero_candidates=sum(not g for g in subset.values()), candidates=sum(map(len, subset.values())),
                targets=sum(counts.values()), raw_calibrated_order_differences=sum(
                    orders[i]["raw"] != orders[i]["calibrated"] for i in subset)))
            tables["candidate_discrimination"].extend(diagnostics(tau, f, subset, targets))
            for budget in BUDGETS:
                key = dict(threshold=tau, fold=f, budget=budget)
                fixed = crop_review(key, subset, counts, tables, audit)
                candidate_review(key, fixed, subset, counts, orders, targets, tables)
            if tau == PRIMARY and f != "pooled":
                primary[f] = {}
                for i, group in subset.items():
                    w, c = [sum(pid in targets for pid in orders[i][m][:TOP])
                            for m in ("weighted", "calibrated")]
                    primary[f][i] = dict(score=crop_scores(group)[SELECTOR], targets=hits[i], delta=w-c)
        for method in SIGNALS:
            sample = [r for r in tables["candidate_discrimination"] if r["threshold"] == tau
                      and r["method"] == method and r["fold"] in FOLDS]
            tables["candidate_discrimination"].append(dict(threshold=tau, fold="fold_mean", method=method,
                **{k: e3.average(r[k] for r in sample) for k in
                   ("candidates", "positives", "prevalence", "auroc", "auprc")}))
        print("Completed threshold", tau, flush=True)
    for name in ("crop", "candidate"):
        tables[name+"_method_budget"] = summarize(tables[name+"_fold_results"])
    outcome = decision(tables["paired_differences"], bootstrap(primary, components, replicates))
    tables["bootstrap_summary"].append(outcome)
    return tables, audit, outcome


def interval_figure(rows):
    fig, ax = plots.figure("Comparator", "Weighted gain (pp)", title="Threshold 0.40, 20% crop review, top three")
    ax.axhline(0, color="#555555", linestyle=":")
    plots.plot_series(ax, [r["comparator"] for r in rows], [r["gain_pp"] for r in rows],
                      plots.STYLES["weighted_trustpcb_risk"], kind="points",
                      bounds=([r["lower_pp"] for r in rows], [r["upper_pp"] for r in rows]),
                      interval_label="conditional 95% CI")
    ax.legend()
    return fig


def figures(folder, tables):
    def panel(name, xlabel, ylabel, series, title):
        fig, ax = plots.figure(xlabel, ylabel, title=title)
        source = []
        for (label, x, y), s in zip(series, plots.STYLES.values()):
            plots.plot_series(ax, x, y, plots.SeriesStyle(label, s.color, s.marker, s.line))
            source.extend(dict(series=label, x=a, y=b) for a, b in zip(x, y))
        ax.legend(fontsize=9)
        plots.export_report(folder/name, fig, source, precision={"y": 4})
    panel("misses", "Raw threshold", "Ground-truth objects",
          [(key.replace("_", " ").title(), THRESHOLDS, [r[key] for r in tables["missed_decomposition"]])
           for key in ("threshold_induced", "already_missed")], "Development missed-object counts")
    crop = {(r["threshold"], r["method"]): r["capture_mean"] for r in tables["crop_method_budget"]
            if r["budget"] == BUDGET}
    panel("crops", "Raw threshold", "Mean capture fraction",
          [(m.replace("_", " ").title(), THRESHOLDS, [crop[t, m] for t in THRESHOLDS])
           for m in (SELECTOR, "weighted_sum", "count", "oracle")], "All-candidate upper bound at 20% review")
    candidate = {(r["method"], r["limit"]): r for r in tables["candidate_method_budget"]
                 if r["budget"] == BUDGET and r["threshold"] == PRIMARY}
    for name in ("limits", "workload"):
        series = []
        for m in ("calibrated", "weighted", "oracle", RANDOM):
            rows = [candidate[m, limit] for limit in LIMITS]
            x = ["Top 1", "Top 3", "Top 5", "All"] if name == "limits" else [r["presented_mean"] for r in rows]
            series.append((m.replace("_", " ").title(), x, [r["capture_mean"] for r in rows]))
        panel(name, "Presentation limit" if name == "limits" else "Mean candidates presented per fold",
              "Mean capture fraction", series, "Fixed crops at threshold 0.40 and 20% review")
    rows = tables["bootstrap_summary"]
    plots.export_report(folder/"uncertainty", interval_figure(rows), rows,
                        precision=dict(gain_pp=3, lower_pp=3, upper_pp=3))


def archive(folder):
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    temp = folder/"e4_results.partial"
    with zipfile.ZipFile(temp, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, p.relative_to(folder).as_posix())
    with zipfile.ZipFile(temp) as z:
        check(z.testzip() is None and len(z.namelist()) == len(paths), "Archive integrity failure")
    temp.rename(folder/"e4_results.zip")


def source_identity(root):
    identity = e3.source_identity(root)
    path = Path(__file__).resolve()
    identity["source_sha256"][path.relative_to(root).as_posix()] = b1.digest(path)
    return identity


def attempt(root, runs):
    check(all(re.fullmatch("[0-9a-f]{32}", s) for s in runs), "Invalid run UUID")
    folder = root/OUTPUT/uuid4().hex
    check(folder.resolve() == folder, "Redirected output")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    print(folder.relative_to(root), flush=True)
    report = dict(historical_integrity="FAIL", execution="FAIL", stage="verification")
    meta = dict(author="DWSH", run_uuid=folder.name, e1_run=runs[0], e2_run=runs[1], e3_run=runs[2],
                thresholds=THRESHOLDS, budgets=BUDGETS, limits=LIMITS, primary=[PRIMARY, BUDGET, TOP],
                selector=SELECTOR, seed=SEED, replicates=REPLICATES, weights=b1.V1, beta_clip=a1.beta.EPSILON,
                interval="paired component percentile 95%, fixed scores", definitions="methodology.md",
                float_atol=e3.TOL, integer_atol=0, python=sys.version.split()[0])
    try:
        meta.update(source_identity(root))
        meta["packages"] = {k: version(k) for k in ("numpy", "scipy", "matplotlib")}
        (folder/"methodology.md").write_bytes((root/PROTOCOL).read_bytes())
        evidence = inputs(root, runs, meta, report)
        report.update(historical_integrity="PASS", stage="evaluation")
        tables, audit, outcome = evaluate(evidence)
        report["stage"] = "reporting"
        for name, rows in tables.items():
            a1.write(folder/(name+".csv"), rows)
        write_json(folder/"crop_referrals.json", audit)
        write_json(folder/"screening.json", outcome)
        figures(folder.relative_to(root), tables)
        for name, digest in meta["input_sha256"].items():
            e2.fingerprint(root/name, digest)
        meta["output_sha256"] = {p.relative_to(folder).as_posix(): b1.digest(p)
                                 for p in folder.rglob("*") if p.is_file()}
        write_json(folder/"provenance.json", meta)
        report.update(execution="PASS", stage="complete")
        write_json(folder/"verification.json", report)
        archive(folder)
    except Exception as exc:
        report.update(execution="FAIL", error_type=type(exc).__name__,
                      reason=str(exc).replace(str(root), "<checkout>") if isinstance(exc, (KeyError, ValueError))
                      else "Missing evidence or processing failure")
        if isinstance(exc, FileNotFoundError) and exc.filename:
            report["missing_file"] = Path(exc.filename).name
        if not (folder/"provenance.json").exists():
            write_json(folder/"provenance.json", meta)
        failure = folder/"verification.json"
        if failure.exists():
            failure.rename(folder/"pre_archive.json")
        write_json(failure, report)
        raise RuntimeError("E4 FAIL: inspect private verification.json") from None
    print("E4 execution PASS", (folder/"e4_results.zip").relative_to(root))
    return folder


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e1", "e2", "e3"):
        parser.add_argument("--"+name+"-run", required=True)
    args = parser.parse_args()
    root = e1.find_project_root()
    check(sys.platform == "linux" and root == Path.cwd() and Path(sys.prefix).resolve() == (root/".conda").resolve(),
          "Use project Conda Python at the DICC checkout root")
    attempt(root, (args.e1_run, args.e2_run, args.e3_run))


if __name__ == "__main__":
    run()
