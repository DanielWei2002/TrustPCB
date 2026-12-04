"""C1 transformed-view batching verification test. Author: DWSH."""
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from trustpcb.rq3 import computational_efficiency as original
from trustpcb.supplementary import a1_a2 as a1

OUTPUT = Path("outputs/supplementary/c1")
SIZES = (1, 4, 11)
TOL = dict(box=0.05, confidence=0.0001, mapped_iou=0.001, stability=0.001, risk=0.0002)


def subset(population, size=100):
    """Allocate proportional quotas with one minimum per dimension, then sample count quantiles."""
    groups = defaultdict(list)
    for image, (dimensions, count) in population.items():
        groups[dimensions].append((count, image))
    if not len(groups) <= size <= len(population):
        raise ValueError("Cannot represent all dimension strata")
    quota = dict.fromkeys(groups, 1)
    while sum(quota.values()) < size:
        available = [g for g in sorted(groups) if quota[g] < len(groups[g])]
        group = max(available, key=lambda g: size*len(groups[g])-quota[g]*len(population))
        quota[group] += 1
    chosen = set()
    for group, members in groups.items():
        members.sort()
        k = quota[group]
        for j in range(k):
            chosen.add(members[(2*j+1)*len(members)//(2*k)][1])
    return [image for image in population if image in chosen]


def align(serial, candidate):
    """One-to-one same-class assignment restricted to approved box/confidence tolerances."""
    if len(serial) != len(candidate):
        raise ValueError("detection count")
    if not serial:
        return {}
    cost = np.full((len(serial),len(candidate)), np.inf)
    for i, a in enumerate(serial):
        for j, b in enumerate(candidate):
            gap = max(abs(x-y) for x,y in zip(a["box"], b["box"]))
            delta = abs(a["confidence"]-b["confidence"])
            if a["class_id"] == b["class_id"] and gap <= TOL["box"] and delta <= TOL["confidence"]:
                cost[i,j] = gap/TOL["box"] + delta/TOL["confidence"]
    try:
        i,j = linear_sum_assignment(cost)
    except ValueError as exc:
        raise ValueError("class, box or confidence alignment") from exc
    return dict(zip(i.tolist(),j.tolist()))


def equivalent(a, b):
    if a["preprocessing"] != b["preprocessing"]:
        raise ValueError("transformed-view preprocessing differs")
    links = align(a["original"], b["original"])
    if {links[i] for i in a["signals"]} != set(b["signals"]):
        raise ValueError("retained population")
    for key in a["views"]:
        left, audits = a["views"][key]
        right, other = b["views"][key]
        mapped = align(left, right)
        for i, record in audits.items():
            match = other[links[i]]
            if (record["status"] != match["status"] or
                    mapped.get(record["detection_id"]) != match["detection_id"] or
                    record["class_consistency_value"] != match["class_consistency_value"]):
                raise ValueError(f"{key} match identity/status")
            if record["mapped_iou"] is not None and not math.isclose(
                    record["mapped_iou"], match["mapped_iou"], abs_tol=TOL["mapped_iou"], rel_tol=0):
                raise ValueError(f"{key} mapped IoU")
    for i, signals in a["signals"].items():
        for name, value in signals.items():
            other = b["signals"][links[i]][name]
            absolute = (TOL["risk"] if name=="risk" else TOL["confidence"] if name=="calibrated_confidence"
                        else TOL["stability"] if name.startswith("localisation_stability") else 0)
            if value is None and other is None:
                continue
            if value is None or other is None or not math.isclose(value,other,abs_tol=absolute,rel_tol=0):
                raise ValueError(f"{name} discrepancy")


def referred(result, threshold):
    return any(s["risk"] > threshold for s in result["signals"].values())


def process(model, source, batch, beta, *, profile=None, sync=None, audit=False):
    from PIL import Image, ImageOps
    def stage(name, fn):
        if profile is None:
            return fn()
        sync()
        start = perf_counter()
        result = fn()
        sync()
        profile[name] += perf_counter()-start
        return result

    def predict(payload, inputs, n):
        settings = dict(original.raw.SETTINGS, batch=n)
        results = stage("predict_wall_s", lambda: model.predict(source=payload, **settings))
        if len(results)!=len(inputs) or model.predictor.model.fp16 or model.predictor.device.type!="cuda":
            raise RuntimeError("Unexpected prediction coverage, precision or device")
        for k,v in settings.items():
            if not original.raw.rq2_detector_training._argument_matches(k,getattr(model.predictor.args,k,None),v):
                raise RuntimeError(f"Prediction setting differs: {k}")
        def extract():
            out = []
            for item, result in zip(inputs,results):
                if isinstance(item, Path):
                    if Path(result.path).resolve()!=item:
                        raise RuntimeError("Original crop identity differs")
                elif audit and not np.array_equal(result.orig_img,item):
                    raise RuntimeError("Transformed view identity differs")
                if profile is not None:
                    for k in ("preprocess","inference","postprocess"):
                        profile["detector_"+k+"_s"] += result.speed[k]/1000
                boxes = result.boxes
                out.append([dict(box=box, confidence=p, class_id=int(c)) for box,p,c in zip(
                    boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())])
            return out
        return stage("transfer_and_unpack_s",extract), [tuple(r.orig_shape) for r in results]

    det, shapes = predict(str(source), [source], 1)
    refs = [dict(r,prediction_id=i) for i,r in enumerate(det[0]) if r["confidence"]>=.01]
    def load():
        with Image.open(source) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:,:,::-1].copy()
    pixels = stage("view_decode_s",load)
    h,w = pixels.shape[:2]
    if shapes != [(h,w)]:
        raise RuntimeError("Image dimensions differ")
    entries = defaultdict(list)
    views = {}
    preprocessing = {}
    specs = original.stability.SPECS
    calls = processed = 1
    for start in range(0,len(specs),batch):
        chunk = specs[start:start+batch]
        inputs = stage("transform_s", lambda: [original.stability.transform(pixels,s)[0] for s in chunk])
        detections, shapes = predict(inputs[0] if batch==1 else inputs, inputs, len(inputs))
        if audit:
            # Compare the effective detector letterbox output against the serial configuration.
            prepared = model.predictor.pre_transform(inputs)
            if len(prepared) != len(chunk):
                raise RuntimeError("Preprocessing view coverage differs")
            for spec, array in zip(chunk, prepared):
                preprocessing[spec["id"]] = (array.shape, str(array.dtype), hashlib.sha256(array.tobytes()).hexdigest())
        calls += 1
        processed += len(inputs)
        if shapes != [(h,w)]*len(inputs):
            raise RuntimeError("View dimensions differ")
        for spec, found in zip(chunk,detections):
            mapped, matches = stage("matching_s", lambda: original.stability.match_transform(refs,found,spec,w,h))
            for m in matches:
                entries[m["prediction_id"]].append(m)
            if audit:
                views[spec["id"]] = mapped,{m["prediction_id"]:m for m in matches}
    def score():
        if not refs:
            return {}
        probs = original.stability.final.comparison.apply_calibrator(beta,[r["confidence"] for r in refs])
        signals = {r["prediction_id"]:dict(original.stability.aggregate(entries[r["prediction_id"]]),
                   calibrated_confidence=float(p)) for r,p in zip(refs,probs)}
        risks = original.fusion.weighted_risk(original.fusion.component_matrix(list(signals.values())),(89,1,10))
        for s,r in zip(signals.values(),risks):
            s["risk"] = float(r)
        return signals
    signals = stage("stability_and_risk_s",score)
    return dict(original=det[0],views=views,preprocessing=preprocessing,signals=signals,calls=calls,processed=processed)


def run(*, approved=False):
    root = Path.cwd()
    if not approved or sys.platform!="linux" or Path(sys.prefix).resolve()!=(root/".conda").resolve():
        raise RuntimeError("C1 requires approved tolerances and project Conda Python on DICC")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    import torch
    from PIL import Image
    from ultralytics import YOLO
    if not torch.cuda.is_available() or version("ultralytics") != original.raw.VERSION:
        raise RuntimeError("Verified DICC GPU and frozen Ultralytics required")
    images, hashes, identity, checkpoint, beta = original.load_inputs(root)
    dataset = original.load_paths(root).dataset_root.resolve()
    scores_path = original.resolve_input(root,"runs/rq2/transformation_stability/prediction_stability_scores.csv")
    import csv
    with scores_path.open(newline="",encoding="utf-8-sig") as f:
        counts = Counter(r["image"] for r in csv.DictReader(f))
    population = {}
    for image in images:
        p = (dataset/image).resolve()
        if not p.is_relative_to(dataset):
            raise ValueError("Image outside configured dataset")
        with Image.open(p) as im:
            width,height = im.size
            if im.getexif().get(274,1) in (5,6,7,8):
                width,height = height,width
        population[image] = ((width,height),counts[image])
    chosen = subset(population)
    paths = {i:(dataset/i).resolve() for i in chosen}
    threshold_file = root/a1.RQ3/"development_thresholds.json"
    thresholds = json.loads(threshold_file.read_text())["thresholds"]["weighted_trustpcb_risk"]
    model = YOLO(str(original.resolve_input(root,original.raw.CHECKPOINT)))
    if model.names != original.raw.rq2_detector_training.NAMES:
        raise ValueError("Detector classes differ")
    sync = lambda: torch.cuda.synchronize(0)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    def save(name,obj):
        (OUTPUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    save("subset.json",[dict(image=i,dimensions=population[i][0],retained=counts[i],
                             sha256=original.rq1._sha(paths[i])) for i in chosen])
    save("provenance.json",dict(author="DWSH",commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         module_sha256=original.rq1._sha(Path(__file__)), python=platform.python_version(),
         versions={p:version(p) for p in ("torch","ultralytics","numpy","Pillow","scipy")},
         gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
         checkpoint_sha256=original.raw.CHECKPOINT_SHA,checkpoint_identity=checkpoint,
         weights=identity,weight_percentages={"confidence":89,"class":1,"localisation":10},
         beta=beta,input_hashes=hashes,subset_size=len(chosen),original_batch_size=1,
         original_reference_min_confidence=0.01,precision="FP32; fp16 rejected",
         view_batches={str(b):[len(original.stability.SPECS[j:j+b]) for j in range(0,11,b)] for b in SIZES},
         equivalence="absolute tolerances, zero relative tolerance; exact counts, class, matching, evaluability, missingness, preprocessing and referral decisions",
         subset_sha256=original.rq1._sha(OUTPUT/"subset.json"),
         thresholds_sha256=original.rq1._sha(threshold_file),thresholds=thresholds,settings=original.raw.SETTINGS,
         specs=original.stability.SPECS,rules=original.stability.RULES,tolerances=TOL,batch_sizes=SIZES,
         subset_rule="dimension quotas proportional with minimum one; midpoint quantiles by count then crop ID; manifest order",
         warmup=chosen[:20],repetitions=5,speedup_target=2,
         timing="per configuration: 20 warm-up crops, five synchronized full-subset wall times; one separate instrumented verification pass",
         speedup="serial mean seconds / candidate mean seconds; same 100 crops in manifest order",
         alignment="one-to-one same-class minimum normalized L-infinity box and absolute confidence cost, restricted to tolerances",
         referral="maximum retained weighted prediction risk strictly above frozen development threshold; empty crop ineligible",
         profiling="Ultralytics predict includes original file decoding; view_decode_s measures additional Pillow decode; detector substage times are nested",
         memory="peak allocated CUDA bytes including resident model after resetting peak for each repetition"))
    times,profiles,summary = [],[],[]
    reference = {}
    for batch in SIZES:
        try:
            for i in chosen[:20]:
                process(model,paths[i],batch,beta)
            for rep in range(5):
                sync()
                torch.cuda.reset_peak_memory_stats(0)
                start = perf_counter()
                calls = processed = 0
                for i in chosen:
                    result = process(model,paths[i],batch,beta)
                    calls += result["calls"]
                    processed += result["processed"]
                sync()
                elapsed = perf_counter()-start
                if calls!=100*(1+math.ceil(11/batch)) or processed!=1200:
                    raise RuntimeError("Detector call or image accounting differs")
                times.append(dict(batch=batch,repetition=rep+1,seconds=elapsed,crops_per_s=100/elapsed,
                                  calls=calls,processed_images=processed,peak_allocated_bytes=torch.cuda.max_memory_allocated(0)))
            stages = Counter()
            failures = []
            referral_diff = Counter()
            for i in chosen:
                current = process(model,paths[i],batch,beta,profile=stages,sync=sync,audit=True)
                if batch==1:
                    reference[i] = current
                else:
                    try:
                        equivalent(reference[i],current)
                    except ValueError as exc:
                        failures.append(dict(image=i,reason=str(exc)))
                    for t in thresholds:
                        referral_diff[str(t["budget_percent"])] += int(
                            referred(reference[i],t["threshold"]) != referred(current,t["threshold"]))
            profiles.append(dict(batch=batch,**stages))
            mean = statistics.mean(r["seconds"] for r in times if r["batch"]==batch)
            speedup = summary[0]["mean_seconds"]/mean if batch!=1 else 1.
            passed = not failures and not any(referral_diff.values())
            summary.append(dict(batch=batch,mean_seconds=mean,speedup=speedup,equivalent=passed,
                                promising=batch!=1 and passed and speedup>=2,
                                discrepancies=failures,referral_disagreements=dict(referral_diff)))
        except RuntimeError as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError):
                summary.append(dict(batch=batch,status="verification test or runtime failure",
                                    error_type=type(exc).__name__,promising=False))
                raise
            summary.append(dict(batch=batch,status="out_of_memory",promising=False))
            if batch==1:
                break
            torch.cuda.empty_cache()
        finally:
            save("summary.json",summary)
            save("repetitions.json",times)
            save("profile.json",profiles)
    completed = [r for r in summary if "mean_seconds" in r]
    if completed:
        fig,ax = a1.plots.figure("Transformed views per detector call", "End-to-end speedup over serial")
        ax.axhline(2, color="#555555", linestyle="--", label="Screening threshold")
        a1.plots.plot_series(ax,[r["batch"] for r in completed],[r["speedup"] for r in completed],
                             a1.plots.SeriesStyle("Measured speedup","#0072B2","o","-"))
        ax.set_xticks(SIZES)
        ax.legend()
        table = [{k:r[k] for k in ("batch","mean_seconds","speedup","equivalent","promising")} for r in completed]
        a1.plots.export_report(OUTPUT/"runtime",fig,table)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-tolerances", action="store_true")
    run(approved=parser.parse_args().approved_tolerances)
