"""Synthetic verification tests for serial C2 runtime validation. Author: DWSH."""
import json
import csv
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from trustpcb.supplementary import c2_runtime as rt


def detection(x, conf=.8):
    return dict(box=[x,2.,x+4.,7.], confidence=conf, class_id=0)


class RuntimeVerification(unittest.TestCase):
    def test_saved_inventory_handles_empty_views_and_missing_rows(self):
        with TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            rawdir, folder, prior = (root / p for p in (rt.raw.OUTPUT, rt.stability.OUTPUT, "c1"))
            for path in (rawdir,folder,prior):
                path.mkdir(parents=True)
            images = [f"{i}.png" for i in range(100)]
            beta = {"method":"Beta","parameters":[1,1,0]}
            subset, views = [], []
            for image in images:
                path = root/image
                rt.Image.new("RGB",(3,2)).save(path)
                sha = rt.digest(path)
                subset.append(dict(image=image,dimensions=[3,2],retained=0,sha256=sha))
                views.extend(dict(image=image,transform_id=t,width=3,height=2,source_image_sha256=sha,
                                  prediction_count=0) for t in rt.c2.FULL)

            def emit_csv(path,fields,rows=()):
                with path.open("w",newline="") as f:
                    writer = csv.DictWriter(f,fields)
                    writer.writeheader()
                    writer.writerows(rows)

            def bind(path):
                hashes = {p.name:rt.digest(p) for p in path.iterdir() if p.name!="provenance.json"}
                (path/"provenance.json").write_text(json.dumps(dict(status="complete",output_sha256=hashes)))

            emit_csv(rawdir/"predictions.csv",rt.raw.FIELDS)
            emit_csv(rawdir/"images.csv",["image","prediction_count"],
                     [dict(image=i,prediction_count=0) for i in images])
            emit_csv(folder/"prediction_stability_scores.csv",rt.SCORE_COLUMNS)
            emit_csv(folder/"prediction_transform_matches.csv",rt.MATCH_COLUMNS)
            emit_csv(folder/"transformed_predictions.csv",
                     ["image","transform_id","detection_id","class_id","confidence","x1","y1","x2","y2"])
            (folder/"summary.json").write_text(json.dumps(dict(views=views)))
            (folder/"transformation_manifest.json").write_text(json.dumps(dict(specifications=rt.stability.SPECS,
                                                                               rules=rt.stability.RULES)))
            bind(folder)
            bind(rawdir)
            (prior/"subset.json").write_text(json.dumps(subset))
            (prior/"provenance.json").write_text(json.dumps(dict(subset_sha256=rt.digest(prior/"subset.json"),
                checkpoint_sha256=rt.raw.CHECKPOINT_SHA,beta=beta,tolerances=rt.TOL,settings=rt.raw.SETTINGS,
                specs=rt.stability.SPECS,rules=rt.stability.RULES)))
            stack.enter_context(patch.object(rt.c1,"OUTPUT",prior))
            stack.enter_context(patch.object(rt.original,"load_inputs",return_value=(images,{}, {}, {},beta)))
            stack.enter_context(patch.object(rt.original,"load_paths",return_value=Mock(dataset_root=root)))
            paths,evidence,_,_ = rt.load_evidence(root)
            self.assertEqual(list(paths),images)
            self.assertEqual(len(evidence[images[0]]["views"]),11)
            views[0]["prediction_count"] = 1
            (folder/"summary.json").write_text(json.dumps(dict(views=views)))
            bind(folder)
            with self.assertRaisesRegex(rt.VerificationError,"missing historical detection"):
                rt.load_evidence(root)

    def test_serial_layout_and_empty_crops(self):
        self.assertEqual([s["id"] for s in rt.SPECS[3]], ["brightness_0.90","blur_0.6","rotation_+2"])
        for n in rt.CONFIGS:
            predict = Mock(return_value=([],(16,16)))
            with patch.object(rt,"decode",return_value=np.zeros((16,16,3),dtype=np.uint8)) as decode:
                self.assertEqual(rt.process(Path("crop"),n,{},predict,lambda:None),1+n)
                self.assertEqual(decode.call_count,int(n>0))
            self.assertEqual([call.args[1] for call in predict.call_args_list],["original"]+["transformed"]*n)

    def test_saved_joins_permutation_all_configs(self):
        # Saved and live detector order differ, including a below-retention prediction.
        saved = [detection(2),detection(22,.7),detection(10,.005)]
        beta = dict(method="Beta",parameters=[1.,1.,0.])
        calibrated = rt.stability.final.comparison.apply_calibrator(beta,[.8,.7])
        refs = [dict(d,prediction_id=i) for i,d in enumerate(saved[:2])]
        evidence = dict(original=saved, retained={0:"crop#51",1:"crop#72"}, dimensions=[48,24],
                        views={},records={0:{},1:{}},calibrated=dict(enumerate(calibrated)))
        for spec in rt.SPECS[11]:
            t = spec["id"]
            mapped,matched = rt.stability.match_transform(refs,saved,spec,48,24)
            evidence["views"][t] = mapped
            for m in matched:
                evidence["records"][m["prediction_id"]][t] = m
        def predict(source,label,measure):
            return list(reversed(saved)),(24,48)
        with patch.object(rt,"decode",return_value=np.zeros((24,48,3),dtype=np.uint8)):
            for n in rt.CONFIGS:
                live = rt.process(Path("crop"),n,beta,predict,lambda:None,audit=True)
                self.assertEqual(*rt.verify_crop(evidence,live,n))
            live["records"][2]["blur_0.6"]["status"] = "incorrect"
            with self.assertRaisesRegex(rt.VerificationError,"status"):
                rt.verify_crop(evidence,live,11)

    def test_numeric_bounds_and_exact_referral(self):
        for n,delta in ((0,.0001),(3,.0002)):
            a,b = rt.crop_scores([.2]*10,[.2+.9*delta]*10,n)
            self.assertGreater(b["sum"]-a["sum"],delta)
            with self.assertRaises(rt.VerificationError):
                rt.crop_scores([.2]*10,[.2+1.1*delta]*10,n)
        pairs = {str(i):rt.crop_scores([.4],[.4],0) for i in range(20)}
        pairs["1"] = rt.crop_scores([.4],[.400001],0)
        with self.assertRaisesRegex(rt.VerificationError,"referral identities"):
            rt.verify_referrals(pairs)

    def test_missing_evidence_and_alignment_diagnostics(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)/"views.csv"
            p.write_text("image,class_id\n")
            with self.assertRaisesRegex(rt.VerificationError,"missing evidence columns"):
                list(rt.rows_at(p,["confidence"]))
        with self.assertRaises(rt.VerificationError) as caught:
            rt.aligned([detection(2)],[detection(5)],"blur_0.6")
        self.assertEqual(caught.exception.details["max_nearest_box_gap"],3)

    def test_profile_family_accounting(self):
        c = Counter({"match_s/blur_0.6":2.,"match_s/brightness_0.90":1.,"transfer_and_unpack_s":.2,
                     "evaluable/blur_0.6":4})
        p = rt.matching_profile(c,3)
        self.assertEqual(p["matching_seconds"],3.)
        self.assertEqual(p["by_family"]["blur"]["evaluable"],4)
        self.assertEqual(p["stages"],{"transfer_and_unpack_s":.2})

    def test_rounds_timing_boundaries_and_persistent_records(self):
        paths = {str(i):i for i in range(100)}
        ledger = []
        def process(path,n,**options):
            if path==0:
                ledger.append(("crop",n,tuple(options)))
            return 1+n
        def note(name,value=None):
            ledger.append(name)
            return value
        with TemporaryDirectory() as temp, patch.object(rt,"verify_crop",return_value=({},{})):
            attempt = rt.Attempt(Path(temp)/"first")
            times = rt.benchmark(attempt,paths,paths,process,lambda:note("sync"),lambda:note("reset"),
                                 lambda:note("peak",80),clock=lambda:note("clock",len(ledger)))
            self.assertEqual([r["views"] for r in times],[n for order in rt.ORDERS for n in order])
            self.assertEqual(len(list(attempt.directory.glob("round-*.json"))),20)
            idx = ledger.index("reset")
            self.assertEqual(ledger[idx-1:idx+6],["sync","reset","clock",("crop",0,()),"sync","clock","peak"])
            self.assertEqual(len(rt.summarise(times)),4)
            times[0]["attempt"]="other"
            with self.assertRaisesRegex(rt.VerificationError,"mixed attempts"):
                rt.summarise(times)
            with self.assertRaises(FileExistsError):
                rt.Attempt(attempt.directory)
            with self.assertRaises(FileExistsError):
                attempt.result("round-1-views-0", changed=True)
            self.assertEqual(json.loads((attempt.directory/"round-1-views-0.json").read_text())["detector_calls"],100)

    def test_verification_failure_blocks_timing_and_interruption_preserves_round(self):
        paths = {str(i):i for i in range(100)}
        with TemporaryDirectory() as temp:
            first = rt.Attempt(Path(temp)/"failed-check")
            with patch.object(rt,"verify_crop",side_effect=rt.VerificationError("mismatch")):
                with self.assertRaises(rt.VerificationError):
                    rt.benchmark(first,paths,paths,Mock(),Mock(),Mock(),Mock())
            self.assertFalse(list(first.directory.glob("round-*.json")))
            second = rt.Attempt(Path(temp)/"interrupted")
            def fail_in_second(path,n,**kwargs):
                if second.state["phase"]=="timing" and n==1:
                    raise KeyboardInterrupt
                return n+1
            with patch.object(rt,"verify_crop",return_value=({},{})), self.assertRaises(KeyboardInterrupt):
                rt.benchmark(second,paths,paths,fail_in_second,Mock(),Mock(),lambda:1)
            self.assertTrue((second.directory/"round-1-views-0.json").is_file())
            self.assertFalse((second.directory/"round-1-views-1.json").exists())
