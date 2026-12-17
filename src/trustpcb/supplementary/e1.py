"""Development evidence verification and private export. Author: DWSH."""
import argparse
import csv
import inspect
import json
import math
import platform
import subprocess
import sys
import zipfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from trustpcb.dataset_config import find_project_root, load_paths
from trustpcb.rq2 import calibration_analysis as analysis, final_calibrator
from trustpcb.supplementary import a1_a2 as a1, b1, c2

OUTPUT = Path("outputs/supplementary/e1")
FINGERPRINT = "084fa050d9cbb91ab1d2b650d5421ce541d77174e073881a05a9ba60396a7246"
EXPECTED = ((164, 1558, 1234), (164, 1636, 1277), (165, 1337, 1039),
            (164, 1332, 1067), (164, 1268, 1001))
FOLD_PATHS = (a1.FUSION/"fold_assignments.csv", Path(a1.beta.OUTPUT)/"fold_manifest.csv")
GT_COLUMNS = ("image", "gt_id", "class_id", *analysis.BOX_KEYS, "image_width", "image_height")
PROTOCOL = """# Development matching protocol

Author: DWSH

The accompanying source excerpts are for inspection. See provenance.json for the
repository commit and complete source file hashes. Original detector CSV data rows
are numbered from one before the inclusive 0.01 raw-confidence cutoff. Within each
crop, descending confidence and then ascending source row determine priority.
Each threshold (0.50 and 0.75) has independent used-GT state. Select the highest
continuous xyxy IoU among unused same-class annotations, keeping the first label
line on ties. Both best-IoU diagnostics are same-class only. A failed match to
an already claimed qualifying object is a duplicate.

The loader skips blank lines and accepts empty files. Missing files, invalid
normalised fields and non-identity EXIF orientation fail verification. It preserves
continuous pixel corners without clipping. See verification.json for exceptions
to image bounds. GT IDs use the relative label filename and one-based line number.

Raising a uniform inclusive raw-confidence cutoff on the same post-NMS predictions
keeps a prefix including whole tie groups. Later predictions cannot change earlier
matches. This does not cover rerunning inference, changing NMS or reordering ties.
The saved development-wide calibrated confidence is globally fitted. Historical
metric replay uses training-fold-only Beta parameters. Empty crops stay in the
budget denominator and are ineligible. Ties use ascending image ID.
"""


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        check(identity and identity not in result, "Missing or duplicate identity")
        result[identity] = row
    return result


def folds_for(images, paths, fingerprint, components, expected):
    for path in paths:
        check(b1.digest(path) == fingerprint, "Historical fold fingerprint mismatch")
    rows = a1.read(paths[0])
    check(rows and list(rows[0]) == ["image", "fold_id", "component_id"], "Unexpected fold schema")
    mapping = unique(rows, lambda r: r["image"])
    check(len(images) == len(mapping) and set(mapping) == set(images), "Development roster mismatch")
    groups = {}
    for row in rows:
        component = row["component_id"]
        fold = int(row["fold_id"])
        check(component and fold in range(len(expected)), "Invalid component or fold")
        check(groups.setdefault(component, fold) == fold, "Component crosses folds")
    check(len(groups) == components, "Component count differs")
    assignment = {i: int(mapping[i]["fold_id"]) for i in images}
    check(Counter(assignment.values()) == {f: v[0] for f,v in enumerate(expected)}, "Crop counts differ")
    return assignment, {i: mapping[i]["component_id"] for i in images}


def population(assignment, rows, expected):
    crops = Counter(assignment.values())
    counts, errors = Counter(), Counter()
    for r in rows:
        check(r["image"] in assignment, "Foreign prediction")
        f = assignment[r["image"]]
        counts[f] += 1
        errors[f] += 1-int(r["correct_iou50"])
    results = []
    for f, target in enumerate(expected):
        actual = crops[f], counts[f], errors[f]
        check(actual == target, f"Population mismatch in fold {f}: {actual}")
        results.append(dict(fold=f, crops=crops[f], predictions=counts[f], incorrect=errors[f],
                            correct=counts[f]-errors[f]))
    return results


def ground_tables(images, assignment, components, truth, evidence, rows):
    check(set(images) == set(truth) == set(evidence), "GT roster differs")
    counts = Counter(r["image"] for r in rows)
    gt, roster, outside = [], [], []
    seen = set()
    for image in images:
        info = evidence[image]
        w, h = info["width"], info["height"]
        check(w > 0 and h > 0 and info["objects"] == len(truth[image]), "GT metadata differs")
        roster.append(dict(image=image, fold=assignment[image], component_id=components[image],
                           image_width=w, image_height=h, ground_truth_count=len(truth[image]),
                           prediction_count=counts[image], label_sha256=info["label_sha256"]))
        for obj in truth[image]:
            ident = obj["id"]
            check(ident and ident not in seen, "Duplicate or missing GT ID")
            seen.add(ident)
            x1,y1,x2,y2 = obj["box"]
            check(obj["class_id"] in analysis.rq2_detector_training.NAMES and
                  all(math.isfinite(v) for v in obj["box"]) and x2>x1 and y2>y1, "Invalid GT")
            if x1<0 or y1<0 or x2>w or y2>h:
                outside.append(ident)
            gt.append(dict(zip(GT_COLUMNS, (image, ident, obj["class_id"], x1,y1,x2,y2,w,h))))
    return roster, gt, outside


def source_id(r):
    return f"{r['image']}#{int(r['source_row'])}"


def verify_predictions(replayed, labelled, calibrated, stability):
    source = unique(replayed, source_id)
    labels = unique(labelled, source_id)
    final, scores = [unique(table, lambda r: r["prediction_id"]) for table in (calibrated, stability)]
    check(source and source.keys() == labels.keys() == final.keys() == scores.keys(), "Prediction coverage differs")
    largest = 0.
    for pid, original in source.items():
        label = labels[pid]
        for k in analysis.FIELDS:
            if k.startswith(("matched_iou_", "best_unused_iou_", "best_same_class_iou_")) and original[k] != "":
                delta = abs(float(label[k])-original[k])
                check(delta <= 1e-12, f"IoU replay differs: {k}")
                largest = max(largest, delta)
            else:
                check(str(original[k]) == str(label[k]), f"Matching replay differs: {k}")
        for r in (final[pid], scores[pid]):
            check(source_id(r) == pid and all(str(r[k]) == str(label[k]) for k in analysis.FIELDS),
                  "Prediction source fields differ")
            check(float(r["raw_confidence"]) == original["confidence"] and
                  int(r["correct_iou50"]) == original["correct_at_iou50"], "Confidence or correctness differs")
            check(0 <= float(r["calibrated_confidence"]) <= 1 and
                  float(r["calibrated_confidence"]) == float(final[pid]["calibrated_confidence"]),
                  "Global confidence differs")
        for k in c2.SIGNALS:
            check(0 <= float(scores[pid][k]) <= 1, "Invalid stability")
    return dict(source_level=True, matched_rows=len(source), max_absolute_iou_difference=largest,
                iou_tolerance=1e-12, thresholds=[.5,.75])


def replay_metrics(images, rows, assignment, models, references, metrics):
    methods = {("count","count"), (a1.INPUTS[0],"max")}
    refs = unique((r for r in references if (r["risk"],r["aggregation"]) in methods),
                  lambda r: (int(r["fold"]),r["risk"],r["aggregation"],int(r["budget"])))
    auc = unique((r for r in metrics if int(r["views"]) == 0), lambda r: (int(r["fold"]),))
    folds = set(assignment.values())
    check(folds and set(models) == folds and set(auc) == {(f,) for f in folds} and
          set(refs) == {(f,r,a,b) for f in folds for r,a in methods for b in b1.BUDGETS},
          "Incomplete or foreign reference coverage")
    checks = []
    for f in sorted(folds):
        roster = [i for i in images if assignment[i] == f]
        held = [r for r in rows if assignment[r["image"]] == f]
        model = models[f]
        check(model["method"] == "Beta" and len(model["parameters"]) == 3 and
              all(math.isfinite(v) for v in model["parameters"]), "Invalid fold Beta")
        probabilities = a1.beta.apply_calibrator(model, [r["raw_confidence"] for r in held])
        risk = 1-probabilities
        actual = a1.risk.metrics(risk, [1-r["correct_iou50"] for r in held])["auroc"]
        difference = actual-float(auc[f,]["auroc"])
        check(abs(difference) <= 1e-6, f"AUROC differs in fold {f}")
        counts, errors, maxima = (dict.fromkeys(roster,0) for _ in range(3))
        for r,v in zip(held,risk):
            i = r["image"]
            counts[i] += 1
            errors[i] += 1-r["correct_iou50"]
            maxima[i] = max(maxima[i],float(v))
        comparisons = []
        for name,agg,scores in (("count","count",counts),(a1.INPUTS[0],"max",maxima)):
            for b in b1.BUDGETS:
                result = a1.workload(roster,scores,counts,errors,b)
                saved = refs[f,name,agg,b]
                check(result["reviewed_crops"] > 0, "Empty referral selection")
                deltas = {}
                for k,v in result.items():
                    if isinstance(v,int):
                        check(int(saved[k]) == v, f"Count differs: {k}")
                    elif v is None:
                        check(saved[k] == "", f"Missingness differs: {k}")
                    else:
                        check(abs(v-float(saved[k])) <= 1e-12, f"Metric differs: {k}")
                    deltas[k] = None if v is None else v-float(saved[k])
                comparisons.append(dict(method=name,aggregation=agg,budget=b,actual=result,deltas=deltas))
        checks.append(dict(fold=f,auroc=actual,auroc_delta=difference,comparisons=comparisons))
    return checks


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")


def verify(root, report, provenance):
    images = analysis.raw.development_images(root)
    check(len(images) == 821 and all(len(i.split("/")) == 3 and i.split("/")[0] == "images"
          and i.split("/")[1] in ("train","val") for i in images), "Invalid development paths")
    paths = [root/p for p in FOLD_PATHS]
    assignment, components = folds_for(images,paths,FINGERPRINT,817,EXPECTED)
    ap, cp = [root/p/"provenance.json" for p in (a1.OUTPUT,c2.OUTPUT)]
    af, cf = root/a1.OUTPUT/"fold_results.csv", root/c2.OUTPUT/"prediction_metrics.csv"
    prior, second = read_json(ap), read_json(cp)
    check(prior["fold_sha256"] == second["fold_sha256"] == FINGERPRINT, "Fold provenance mismatch")
    check(second["a1_reference_sha256"] == b1.digest(af), "A1 reference hash mismatch")
    analysis_dir = root/analysis.OUTPUT
    gt_path = analysis_dir/"ground_truth_provenance.json"
    meta = read_json(analysis_dir/"provenance.json")
    check(b1.digest(gt_path) == meta["output_sha256"][gt_path.name], "GT reference hash differs")
    try:
        original_images, raw, fingerprints = analysis.read_predictions(root)
    except FileNotFoundError as exc:
        raise ValueError("Original prediction source unavailable; exact replay blocked") from exc
    check(original_images == images and fingerprints == meta["confidence_distribution_input_sha256"],
          "Raw prediction provenance differs")
    loaded, rows, hashes = a1.risk.load_inputs(root)
    check(images == loaded and hashes == prior["input_hashes"] == second["input_hashes"],
          "Development provenance chain differs")
    provenance.update(input_hashes=hashes, original_prediction_hashes=fingerprints,
                      reference_hashes={p.relative_to(root).as_posix():b1.digest(p) for p in (*paths,ap,cp,af,cf,gt_path)},
                      original_fold_sha256=FINGERPRINT, reference_commits=[prior["commit"],second["commit"]])
    report["folds"] = population(assignment,rows,EXPECTED)
    report["population"] = dict(crops=len(images),components=len(set(components.values())),predictions=len(rows),
                                correct=sum(r["correct_iou50"] for r in rows),
                                incorrect=sum(1-r["correct_iou50"] for r in rows))
    dataset = root/"data/raw/DsPCBSD_plus/Data_YOLO"
    if (root/"configs/local/paths.yaml").is_file():
        settings = load_paths(root)
        check(settings.project_root == root, "Local project root differs from checkout")
        dataset = settings.dataset_root
    dataset = dataset.resolve()
    for image in images:
        label = Path("labels", *Path(image).parts[1:]).with_suffix(".txt")
        for path in (dataset/image,dataset/label):
            check(path.resolve() == path, "Unexpected development path redirection")
    truth,evidence = analysis.read_ground_truth(dataset,images)
    check(evidence == read_json(gt_path), "Historical label hashes, counts or dimensions differ")
    roster,gt,outside = ground_tables(images,assignment,components,truth,evidence,rows)
    report["ground_truth"] = dict(objects=len(gt),outside_image_ids=outside,
        empty_labels=sum(not truth[i] for i in images),empty_predictions=sum(not r["prediction_count"] for r in roster),
        class_counts=dict(Counter(r["class_id"] for r in gt)))
    report["matching"] = verify_predictions(analysis.label_predictions(images,raw,truth),
        a1.read(analysis_dir/"labelled_predictions.csv"),
        a1.read(root/final_calibrator.OUTPUT/"calibrated_development_predictions.csv"),rows)
    first = unique(prior["fold_beta"],lambda r:(r["fold"],))
    other = unique(second["fold_beta"],lambda r:(r["validation_fold"],))
    check(first.keys() == other.keys() == {(f,) for f in range(5)}, "Missing fold calibrators")
    models = {}
    for f in range(5):
        fit = other[f,]
        held_count = report["folds"][f]["predictions"]
        check(fit["training_folds"] == sorted(set(range(5))-{f}) and
              fit["validation_predictions"] == held_count and
              fit["training_predictions"] == first[f,]["training_predictions"] == len(rows)-held_count and
              first[f,]["model"] == fit["model"], "Fold calibration provenance differs")
        models[f] = fit["model"]
    provenance["fold_beta"] = second["fold_beta"]
    report["metrics"] = replay_metrics(images,rows,assignment,models,a1.read(af),a1.read(cf))
    return roster,gt


def package(folder, roster, gt, report, provenance):
    a1.write(folder/"fold_assignments.csv", [dict(image=r["image"],fold=r["fold"]) for r in roster])
    a1.write(folder/"development_roster.csv", roster)
    with (folder/"ground_truth.csv").open("x",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,GT_COLUMNS)
        writer.writeheader()
        writer.writerows(gt)
    functions = (analysis.iou, analysis.label_predictions, analysis.read_ground_truth)
    with (folder/"matching_protocol.md").open("x",encoding="utf-8") as stream:
        stream.write(PROTOCOL)
        for fn in functions:
            stream.write("\n```python\n"+inspect.getsource(fn)+"```\n")
    report["status"] = "PASS"
    write_json(folder/"verification.json",report)
    names = ["fold_assignments.csv","development_roster.csv","ground_truth.csv",
             "matching_protocol.md","verification.json"]
    provenance["export_sha256"] = {name:b1.digest(folder/name) for name in names}
    write_json(folder/"provenance.json",provenance)
    names.append("provenance.json")
    temp = folder/"e1_results.partial"
    with zipfile.ZipFile(temp,"x",compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(folder/name,name)
    with zipfile.ZipFile(temp) as archive:
        check(archive.namelist()==names and archive.testzip() is None,"ZIP integrity failure")
    temp.rename(folder/"e1_results.zip")


def source_identity(root):
    hashes = {}
    for module in (sys.modules[__name__],analysis,analysis.raw,a1.beta,final_calibrator,a1.risk,a1,b1,c2):
        path = Path(module.__file__).resolve()
        hashes[path.relative_to(root).as_posix()] = b1.digest(path)
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip(),
                source_sha256=hashes)


def attempt(root):
    folder = root/OUTPUT/uuid4().hex
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    print(folder.relative_to(root),flush=True)
    report = dict(status="FAIL",limitations=[
        "Historical development-wide calibrated confidence is not cross-fitted.",
        "C2 prediction metrics are checked numerically; their digest is recorded at verification time.",
        "Image dimensions and label hashes are checked, not image pixel identity."])
    provenance = dict(author="DWSH",run_uuid=folder.name,python=platform.python_version(),
                      packages={k:version(k) for k in ("numpy","scipy","Pillow")},
                      source_sha256={},fold_reference=FINGERPRINT,checkpoint_sha256=analysis.raw.CHECKPOINT_SHA,
                      manifest_sha256_lf=analysis.raw.MANIFEST_SHA,
                      absolute_tolerances=dict(iou=1e-12, referral_metrics=1e-12, auroc=1e-6, counts=0))
    try:
        provenance.update(source_identity(root))
        roster,gt = verify(root,report,provenance)
        package(folder,roster,gt,report,provenance)
    except Exception as exc:
        report.update(status="FAIL",error_type=type(exc).__name__,
                      reason=str(exc).replace(str(root),"<checkout>") if isinstance(exc,ValueError)
                      else "Required evidence unavailable or export incomplete",
                      unresolved="Verification stopped. No verified archive issued.")
        if isinstance(exc,FileNotFoundError) and exc.filename:
            report["missing_file"] = Path(exc.filename).name
        (folder/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
        if not (folder/"provenance.json").exists():
            write_json(folder/"provenance.json",provenance)
        raise RuntimeError("E1 FAIL: inspect the private verification.json") from None
    print("E1 PASS", (folder/"e1_results.zip").relative_to(root))
    return folder


def run():
    root = find_project_root()
    if sys.platform!="linux" or Path.cwd()!=root or Path(sys.prefix).resolve()!=(root/".conda").resolve():
        raise RuntimeError("Use the DICC project Conda interpreter from the repository root")
    return attempt(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",required=True)
    parser.parse_args()
    run()
