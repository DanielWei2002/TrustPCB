"""Paired serial development runtime verification. Author: DWSH."""
import argparse
import csv
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from trustpcb.supplementary import c1, c2

original = c1.original
raw = original.raw
stability = original.stability
plots = c1.a1.plots
OUTPUT = Path("outputs/supplementary/c2_runtime")
CONFIGS = (0, 1, 3, 11)
ORDERS = tuple(CONFIGS[i % 4:] + CONFIGS[:i % 4] for i in range(5))
SPECS = {n: tuple(s for s in stability.SPECS if s["id"] in c2.SUBSETS.get(n, ())) for n in CONFIGS}
TOL = c1.TOL
MATCH_COLUMNS = ("image","prediction_id","transform_id","family","evaluable","status","detection_id",
                 "mapped_iou","class_consistency_value","localisation_stability_value")
SCORE_COLUMNS = ("image","prediction_id","raw_confidence","calibrated_confidence","class_id","x1","y1","x2","y2",
                 *c2.SIGNALS, *(f"{k}_{f}" for k in c2.SIGNALS for f in stability.FAMILIES),
                 "n_evaluable_transforms","n_matched_transforms","n_evaluable_families")


class VerificationError(ValueError):
    """A diagnostic containing only controlled fields and development-relative IDs."""

    def __init__(self, field, **details):
        self.details = dict(field=field, **details)
        super().__init__(field)


def require(ok, field, **details):
    if not ok:
        raise VerificationError(field, **details)


def atomic(path, record):
    """Publish one complete record, including across abrupt process termination."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        raise FileExistsError(path.name)
    os.replace(tmp, path)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return original.rq1._sha(path)


def indexed(rows, key):
    result = {}
    for r in rows:
        k = r[key]
        require(k not in result, "duplicate evidence key", column=key)
        result[k] = r
    return result


def det(row):
    return dict(box=[float(row[k]) for k in ("x1", "y1", "x2", "y2")],
                confidence=float(row["confidence"]), class_id=int(row["class_id"]))


def rows_at(path, required=()):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or ())
        require(not missing, "missing evidence columns", artifact=path.name, columns=sorted(missing))
        yield from reader


def load_evidence(root):
    images, hashes, weights, checkpoint, beta = original.load_inputs(root)
    rawdir = original.resolve_input(root, raw.OUTPUT)
    folder = original.resolve_input(root, stability.OUTPUT)
    for directory, files in (
        (rawdir, ("predictions.csv", "images.csv")),
        (folder, ("transformation_manifest.json", "summary.json", "transformed_predictions.csv",
                  "prediction_transform_matches.csv", "prediction_stability_scores.csv")),
    ):
        meta = json.loads((directory / "provenance.json").read_text())
        require(meta["status"] == "complete", "incomplete historical evidence")
        for name in files:
            value = digest(directory / name)
            require(value == meta["output_sha256"][name], "historical hash", artifact=name)
            hashes[f"{directory.name}/{name}"] = value
    manifest = json.loads((folder / "transformation_manifest.json").read_text())
    require(manifest == dict(specifications=list(stability.SPECS), rules=stability.RULES), "manifest")
    subset_path = c1.OUTPUT / "subset.json"
    prior = json.loads((c1.OUTPUT / "provenance.json").read_text())
    require(prior["subset_sha256"] == digest(subset_path) and prior["checkpoint_sha256"] == raw.CHECKPOINT_SHA
            and prior["beta"] == beta and prior["tolerances"] == TOL and prior["settings"] == raw.SETTINGS
            and prior["specs"] == list(stability.SPECS) and prior["rules"] == stability.RULES, "C1 inputs")
    roster = indexed(json.loads(subset_path.read_text()), "image")
    require(len(roster) == 100 and set(roster) <= set(images), "development roster")
    hashes["c1/subset.json"] = prior["subset_sha256"]
    dataset = original.load_paths(root).dataset_root.resolve()
    paths = {}
    for image, entry in roster.items():
        path = (dataset / image).resolve()
        require(path.is_relative_to(dataset) and path.is_file() and digest(path) == entry["sha256"],
                "subset image identity", image=image)
        with Image.open(path) as im:
            dims = im.size[::-1] if im.getexif().get(274, 1) in (5, 6, 7, 8) else im.size
        require(list(dims) == entry["dimensions"], "subset dimensions", image=image)
        paths[image] = path

    # Preserve global one-based source rows even when filtering to the C1 roster.
    evidence = {i: dict(original=[], retained={}, views={}, dimensions=roster[i]["dimensions"])
                for i in roster}
    for number, r in enumerate(rows_at(rawdir / "predictions.csv", raw.FIELDS), 1):
        image = r["image"]
        if image in evidence:
            e = evidence[image]
            d = det(r)
            if d["confidence"] >= .01:
                e["retained"][len(e["original"])] = f"{image}#{number}"
            e["original"].append(d)
    inventory = indexed(rows_at(rawdir / "images.csv", ("image","prediction_count")), "image")
    selected = [r for r in rows_at(folder / "prediction_stability_scores.csv", SCORE_COLUMNS) if r["image"] in roster]
    scores = indexed(selected, "prediction_id")
    groups = c2.verify_views(selected, (r for r in rows_at(folder / "prediction_transform_matches.csv", MATCH_COLUMNS)
                                       if r["image"] in roster))
    for image, e in evidence.items():
        require(len(e["original"]) == int(inventory[image]["prediction_count"])
                and len(e["retained"]) == roster[image]["retained"], "original counts", image=image)
        for i, pid in e["retained"].items():
            r = scores[pid]
            require(r["image"] == image and det(dict(r, confidence=r["raw_confidence"])) == e["original"][i],
                    "original source-row join", image=image, prediction=pid)
        e["records"] = {i: groups[image, pid] for i, pid in e["retained"].items()}
        e["calibrated"] = {i: float(scores[pid]["calibrated_confidence"]) for i,pid in e["retained"].items()}
    require(set(scores) == {pid for e in evidence.values() for pid in e["retained"].values()}, "retained identities")
    for view in json.loads((folder / "summary.json").read_text())["views"]:
        image, t = view["image"], view["transform_id"]
        if image in evidence:
            e = evidence[image]
            require(t not in e["views"] and view["source_image_sha256"] == roster[image]["sha256"]
                    and [view["width"],view["height"]] == e["dimensions"], "view identity", image=image, view=t)
            count = int(view["prediction_count"])
            require(0 <= count <= raw.SETTINGS["max_det"], "view count", image=image, view=t)
            e["views"][t] = [None] * count
    for r in rows_at(folder / "transformed_predictions.csv",
                     ("image","transform_id","detection_id","class_id","confidence","x1","y1","x2","y2")):
        if r["image"] in evidence:
            found = evidence[r["image"]]["views"][r["transform_id"]]
            j = int(r["detection_id"])
            require(0 <= j < len(found) and found[j] is None, "transformed detection identity")
            found[j] = det(r)
    for image,e in evidence.items():
        require(set(e["views"]) == set(c2.FULL), "view coverage", image=image)
        for t, found in e["views"].items():
            require(all(d is not None for d in found), "missing historical detection", image=image, view=t)
            for records in e["records"].values():
                m = records[t]
                if m["status"] == "matched":
                    require(0 <= int(m["detection_id"]) < len(found), "missing historical match target",
                            image=image, view=t)
    return paths, evidence, beta, dict(hashes=hashes, weights=weights, checkpoint=checkpoint, beta=beta)


def signals(records, probability, specs):
    result = {"calibrated_confidence": float(probability)}
    if not specs:
        return dict(result, risk=1-float(probability))
    if len(specs) == 11:
        result.update(stability.aggregate([records[s["id"]] for s in specs]))
        return result
    for family in stability.FAMILIES:
        group = [records[s["id"]] for s in specs if s["family"] == family and records[s["id"]]["evaluable"]]
        for key in c2.SIGNALS:
            result[key+"_"+family] = math.fsum(r[key+"_value"] for r in group)/len(group) if group else None
    cls, loc = c2.reduce_views(records, [s["id"] for s in specs])
    result.update(class_consistency=cls, localisation_stability=loc)
    return result


def stage(profile, sync, name, fn):
    if profile is None:
        return fn()
    sync()
    start = perf_counter()
    result = fn()
    sync()
    profile[name] += perf_counter()-start
    return result


def decode(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:,:,::-1].copy()


def process(path, n, beta, predict, sync, *, profile=None, audit=False):
    """The same serial pipeline for verification, warm-up, timing and profiling."""
    def measure(name, fn):
        return stage(profile, sync, name, fn)

    calls = 0
    def detect(source, label):
        nonlocal calls
        calls += 1
        return predict(source, label, measure)

    detections, shape = detect(str(path), "original")
    refs = [dict(d, prediction_id=i) for i,d in enumerate(detections) if d["confidence"] >= .01]
    records = {r["prediction_id"]: {} for r in refs}
    views = {}
    if n:
        pixels = measure("extra_decode_s", lambda: decode(path))
        require(tuple(shape) == pixels.shape[:2], "original dimensions")
        h,w = shape
    for spec in SPECS[n]:
        t = spec["id"]
        pixels_t = measure("transform_s", lambda: stability.transform(pixels, spec)[0])
        found, view_shape = detect(pixels_t, "transformed")
        require(tuple(view_shape) == tuple(shape), "view dimensions", view=t)
        mapped, matches = measure("match_s/"+t, lambda: stability.match_transform(refs, found, spec, w, h))
        if profile is not None:
            for key, v in (("references",len(refs)), ("detections",len(found)),
                           ("evaluable",sum(m["evaluable"] for m in matches))):
                profile[key+"/"+t] += v
        for m in matches:
            records[m["prediction_id"]][t] = m
        if audit:
            views[t] = mapped
    def score():
        if not refs:
            return {}
        probs = stability.final.comparison.apply_calibrator(beta, [r["confidence"] for r in refs])
        values = {i:signals(g,p,SPECS[n]) for (i,g),p in zip(records.items(),probs)}
        if n:
            risks = original.fusion.weighted_risk(original.fusion.component_matrix(list(values.values())), (89,1,10))
            for entry,risk in zip(values.values(),risks):
                entry["risk"] = float(risk)
        return values
    scored = measure("stability_and_risk_s", score)
    if audit:
        return dict(original=detections, views=views, records=records, signals=scored, shape=shape)
    return calls


def gpu_predictor(model):
    def predict(source, label, measure):
        results = measure(label+"_predict_s", lambda: model.predict(source=source, **raw.SETTINGS))
        require(len(results) == 1 and not model.predictor.model.fp16 and model.predictor.device.type == "cuda",
                "serial FP32 CUDA prediction")
        for key, value in raw.SETTINGS.items():
            require(raw.rq2_detector_training._argument_matches(key, getattr(model.predictor.args,key,None),value),
                    "effective detector setting", setting=key)
        result = results[0]
        def unpack():
            boxes = result.boxes
            if boxes is None:
                return []
            return [dict(box=b, confidence=p, class_id=int(c)) for b,p,c in
                    zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())]
        return measure("transfer_and_unpack_s", unpack), result.orig_shape
    return predict


def aligned(saved, live, view):
    try:
        return c1.align(saved,live)
    except ValueError as exc:
        # Report nearest same-class deviations for investigation, never as a fallback alignment.
        gaps = []
        for a in saved:
            pairs = [(max(abs(x-y) for x,y in zip(a["box"],b["box"])), abs(a["confidence"]-b["confidence"]))
                     for b in live if b["class_id"] == a["class_id"]]
            if pairs:
                gaps.append(min(pairs))
        raise VerificationError("detection alignment", view=view, expected_count=len(saved), observed_count=len(live),
                                expected_classes=dict(Counter(d["class_id"] for d in saved)),
                                observed_classes=dict(Counter(d["class_id"] for d in live)),
                                max_nearest_box_gap=max((g[0] for g in gaps), default=None),
                                max_nearest_confidence_gap=max((g[1] for g in gaps), default=None)) from exc


def close(field, expected, observed, tol, **details):
    if expected is None and observed is None:
        return
    ok = expected is not None and observed is not None and math.isclose(expected,observed,abs_tol=tol,rel_tol=0)
    require(ok, field, expected=expected, observed=observed, tolerance=tol, **details)


def verify_crop(e, live, n):
    require(list(reversed(live["shape"])) == e["dimensions"], "saved original dimensions")
    link = aligned(e["original"], live["original"], "original")
    require({link[i] for i in e["retained"]} == set(live["signals"]), "retained identity")
    require(set(live["views"]) == {s["id"] for s in SPECS[n]}, "live view roster")
    for spec in SPECS[n]:
        t = spec["id"]
        mapping = aligned(e["views"][t],live["views"][t],t)
        for i, records in e["records"].items():
            a, b = records[t], live["records"][link[i]][t]
            details = dict(view=t, prediction=e["retained"][i])
            for key in ("status","family","evaluable","class_consistency_value"):
                require(a[key] == b[key],key,expected=a[key],observed=b[key],**details)
            target = mapping[int(a["detection_id"])] if a["status"] == "matched" else None
            require(target == b["detection_id"], "mapped target", expected=target,observed=b["detection_id"],**details)
            close("mapped IoU",float(a["mapped_iou"]) if target is not None else None,b["mapped_iou"],
                  TOL["mapped_iou"],**details)
    expected, actual = [], []
    for i,pid in e["retained"].items():
        saved = signals(e["records"][i], e["calibrated"][i], SPECS[n])
        if n:
            cls,loc = c2.reduce_views(e["records"][i], c2.SUBSETS[n])
            saved.update(class_consistency=cls, localisation_stability=loc,
                         risk=((1-e["calibrated"][i])*89+(1-cls)+(1-loc)*10)/100)
        observed = live["signals"][link[i]]
        for key,value in saved.items():
            tol = (TOL["risk"] if key == "risk" else TOL["confidence"] if key == "calibrated_confidence"
                   else TOL["stability"] if key.startswith("localisation_stability") else 0)
            close(key,value,observed[key],tol,prediction=pid)
        expected.append(saved["risk"])
        actual.append(observed["risk"])
    return crop_scores(expected, actual, n)


def crop_scores(expected, actual, n):
    require(len(expected) == len(actual), "retained count")
    if not expected:
        return {}, {}
    delta = TOL["risk"] if n else TOL["confidence"]
    left, right = (c1.a1.aggregates(values) for values in (expected,actual))
    for agg in c2.AGGS:
        close(agg,left[agg],right[agg],delta*(len(expected) if agg=="sum" else 1))
    return left,right


def verify_referrals(pairs):
    for agg in c2.AGGS:
        for budget in c2.BUDGETS:
            ranked = [sorted((i for i,v in pairs.items() if v[j]), key=lambda i:(-pairs[i][j][agg],i))
                      for j in (0,1)]
            k = len(pairs)*budget//100
            expected, observed = (set(r[:k]) for r in ranked)
            require(expected == observed, "referral identities", aggregation=agg, budget=budget,
                    missing=sorted(expected-observed), extra=sorted(observed-expected))


def summarise(times):
    keys = {(r["round"],r["views"]) for r in times}
    require(len(times)==20 and keys=={(r,n) for n in CONFIGS for r in range(1,6)}
            and len({r["attempt"] for r in times})==1, "incomplete or mixed attempts")
    means = {n:statistics.mean(r["seconds"] for r in times if r["views"]==n) for n in CONFIGS}
    return [dict(views=n,seconds_per_100=means[n],sd_seconds=statistics.stdev(
                r["seconds"] for r in times if r["views"]==n), crops_per_second=100/means[n],
                speedup_vs_11=means[11]/means[n],extra_seconds_vs_zero=means[n]-means[0],
                time_ratio_vs_zero=means[n]/means[0],detector_calls=100*(1+n),
                max_peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in times if r["views"]==n),
                meets_target=means[11]/means[n]>=2 if n in (1,3) else None) for n in CONFIGS]


def matching_profile(counts,n):
    views = []
    for spec in SPECS[n]:
        t = spec["id"]
        views.append(dict(view=t, family=spec["family"], **{key:counts[key+"/"+t]
                         for key in ("match_s","references","detections","evaluable")}))
    families = {f:{k:sum(r[k] for r in views if r["family"]==f)
                   for k in ("match_s","references","detections","evaluable")}
                for f in sorted({r["family"] for r in views})}
    return dict(stages={k:v for k,v in counts.items() if "/" not in k},
                matching_seconds=sum(r["match_s"] for r in views), by_view=views, by_family=families)


class Attempt:
    def __init__(self, directory):
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.directory = directory
        self.state = {}
        self.sequence = 0

    def event(self, phase, **info):
        self.state = dict(phase=phase, **info)
        self.sequence += 1
        atomic(self.directory/f"event-{self.sequence:05}.json", dict(time=stamp(), **self.state))

    def result(self, name, **record):
        atomic(self.directory/(name+".json"),dict(attempt=self.directory.name,time=stamp(),**record))


def benchmark(attempt, paths, evidence, process_crop, sync, reset_peak, peak, clock=perf_counter):
    """Each invocation owns a fresh attempt. A failure unwinds before the next phase."""
    images = list(paths)
    require(len(images) == 100, "benchmark population")
    for n in CONFIGS:
        pairs = {}
        for i,image in enumerate(images):
            if i % 10 == 0:
                attempt.event("verification", views=n, image=image, completed=i)
            attempt.state.update(image=image)
            pairs[image] = verify_crop(evidence[image],process_crop(paths[image],n,audit=True),n)
        verify_referrals(pairs)
        attempt.result(f"verified-{n}", views=n, crops=len(pairs))
    for n in CONFIGS:
        attempt.event("warmup", views=n)
        for image in images[:20]:
            attempt.state.update(image=image)
            process_crop(paths[image],n)
        sync()
    times = []
    for rnd,order in enumerate(ORDERS,1):
        for n in order:
            attempt.event("timing", round=rnd, views=n)
            sync()
            reset_peak()
            calls = 0
            start = clock()
            for image in images:
                attempt.state.update(image=image)
                calls += process_crop(paths[image],n)
            sync()
            elapsed = clock()-start
            require(calls==100*(1+n) and elapsed>0, "timing accounting", calls=calls)
            row = dict(views=n, round=rnd, seconds=elapsed, crops_per_second=100/elapsed,
                       detector_calls=calls, processed_images=calls, peak_allocated_bytes=peak())
            attempt.result(f"round-{rnd}-views-{n}", **row)
            times.append(dict(attempt=attempt.directory.name, **row))
    for n in CONFIGS:
        counts = Counter()
        for i,image in enumerate(images):
            if i % 10 == 0:
                attempt.event("profile", views=n,image=image,completed=i)
            attempt.state.update(image=image)
            process_crop(paths[image],n,profile=counts)
        attempt.result(f"profile-{n}", views=n, **matching_profile(counts,n))
    return times


def report(attempt,times):
    summary = summarise(times)
    attempt.result("summary", configurations=summary)
    paired = {(r["round"],r["views"]):r["seconds"] for r in times}
    for r in times:
        rnd,n = r["round"],r["views"]
        r.update(paired_speedup=paired[rnd,11]/r["seconds"], paired_extra_seconds=r["seconds"]-paired[rnd,0])
    fig,ax = plots.figure("Additional transformations", "Speedup over paired serial 11-view reference")
    for rnd in range(1,6):
        ax.scatter(CONFIGS,[paired[rnd,11]/paired[rnd,n] for n in CONFIGS],color="#444444",
                   marker="x",label="Individual rounds" if rnd==1 else None)
    plots.plot_series(ax,CONFIGS,[r["speedup_vs_11"] for r in summary],
                      plots.SeriesStyle("Ratio of mean times","#0072B2","o","-"))
    ax.axhline(2,linestyle="--",color="#A44200",label="2× target")
    ax.set_xticks(CONFIGS)
    ax.legend()
    plots.export_report(attempt.directory/"runtime",fig,times)
    c1.a1.write(attempt.directory/"configuration_summary.csv",summary)


def run():
    if (sys.platform!="linux" or Path(sys.prefix).resolve()!=(Path.cwd()/".conda").resolve()
            or Path.cwd()!=original.find_project_root().resolve()):
        raise RuntimeError("Use project Conda Python at the DICC checkout root")
    import torch
    from ultralytics import YOLO
    attempt = Attempt(OUTPUT/uuid.uuid4().hex)
    print(f"C2 runtime attempt {attempt.directory}", flush=True)
    try:
        attempt.event("pre-test checks")
        require(torch.cuda.is_available() and version("ultralytics")==raw.VERSION,"frozen GPU environment")
        paths, evidence, beta, identities = load_evidence(Path.cwd())
        attempt.result("provenance",author="DWSH",commit=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip(), module_sha256=digest(Path(__file__)),
            python=platform.python_version(),versions={p:version(p) for p in ("torch","ultralytics","scipy","numpy","Pillow")},
            gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
            cpu_affinity_count=len(os.sched_getaffinity(0)),torch_threads=torch.get_num_threads(),
            identities=identities, detector=raw.SETTINGS, precision="FP32", subset_ids={n:[s["id"] for s in SPECS[n]] for n in CONFIGS},
            matching=stability.RULES,weights=[89,1,10],retention=0.01,tolerances=TOL,
            crop_tolerances="absolute; zero view delta=confidence, other delta=risk; max and mean delta, sum=count*delta",
            referrals="exact eligible crop identities at floor(100*budget/100), descending score then crop ID",
            budgets=c2.BUDGETS,orders=ORDERS,warmup="first 20 C1 crops per configuration",
            primary="fresh mean 11-view seconds / mean candidate seconds >= 2; one process and allocation",
            scope="100 C1 development crops in saved order; historical fitted Beta; no refitting",
            timing="synchronised end-to-end including path-based original decoding, transfer and risk; model resident",
            profiling="separate serial pass, synchronised stages; matching groups are subtotals; original decode inside original predict")
        attempt.event("model loading")
        model = YOLO(str(original.resolve_input(Path.cwd(),raw.CHECKPOINT)))
        require(model.names==raw.rq2_detector_training.NAMES,"class mapping")
        predict = gpu_predictor(model)
        sync = lambda: torch.cuda.synchronize(0)
        def process_crop(path,n,**options):
            return process(path,n,beta,predict,sync,**options)
        times = benchmark(attempt,paths,evidence,process_crop,sync,lambda:torch.cuda.reset_peak_memory_stats(0),
                          lambda:torch.cuda.max_memory_allocated(0))
        attempt.event("reporting")
        report(attempt,times)
        attempt.event("complete")
    except BaseException as exc:
        details = getattr(exc,"details",{})
        if isinstance(exc, FileNotFoundError) and exc.filename:
            details = dict(missing_artifact=Path(exc.filename).name)
        elif isinstance(exc, KeyError):
            details = dict(missing_evidence_key=str(exc.args[0]))
        if attempt.state.get("phase") == "verification":
            details = dict(details, follow_up="Inspect the failed crop and view in a separately approved small serial-repeat verification test.")
        attempt.result("failure", state=attempt.state, error_type=type(exc).__name__, diagnostic=details)
        raise RuntimeError(f"Stopped during {attempt.state['phase']}; see {attempt.directory}/failure.json") from None
    return attempt.directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",required=True,help="Start a fresh DICC GPU attempt")
    parser.parse_args()
    print(run())
