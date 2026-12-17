"""Synthetic historical evidence verification tests. Author: DWSH."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from trustpcb.supplementary import e1

A = e1.analysis
IMAGE = "images/val/a.png"
EMPTY = "images/train/b.png"


def detection(p, cls=0):
    return dict(image=IMAGE,class_id=cls,class_name=A.rq2_detector_training.NAMES[cls],
                confidence=p,x1=0.,y1=0.,x2=10.,y2=10.)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = [IMAGE,EMPTY]
        self.paths = [self.root/"first.csv",self.root/"second.csv"]
        self.rows = [dict(image=i,fold_id=f,component_id=str(f)) for f,i in enumerate(self.images)]
        self.expected = ((1,1,1),(1,0,0))

    def folds(self, rows, fingerprint=None):
        for path in self.paths:
            e1.a1.write(path,rows)
        return e1.folds_for(self.images,self.paths,fingerprint or e1.b1.digest(self.paths[0]),2,self.expected)

    def test_roster_and_zero_predictions(self):
        assignment,_ = self.folds(self.rows)
        rows = [dict(image=IMAGE,correct_iou50=0)]
        self.assertEqual(e1.population(assignment,rows,self.expected)[1]["predictions"],0)
        for bad in ([],rows*2,[dict(image="foreign",correct_iou50=0)]):
            with self.assertRaises(ValueError):
                e1.population(assignment,bad,self.expected)

    def test_fingerprint(self):
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            self.folds(self.rows,"wrong")
        self.paths[1].write_text("changed")
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            e1.folds_for(self.images,self.paths,e1.b1.digest(self.paths[0]),2,self.expected)

    def test_invalid_assignments(self):
        for rows in (self.rows[:1], self.rows+self.rows[:1],
                     [self.rows[0],dict(self.rows[1],image="foreign")],
                     [self.rows[0],dict(self.rows[1],component_id="0")],
                     [self.rows[0],dict(self.rows[1],fold_id=5)]):
            for path in self.paths:
                path.unlink(missing_ok=True)
            with self.assertRaises(ValueError):
                self.folds(rows)

    def test_ground_truth_and_geometry(self):
        for i in self.images:
            path = self.root/i
            path.parent.mkdir(parents=True)
            Image.new("RGB",(100,50)).save(path)
            (self.root/"labels"/path.parent.name).mkdir(parents=True)
        label = self.root/"labels/val/a.txt"
        label.write_text("0 0.5 0.5 0.5 0.5\n1 0 0 0.2 0.2\n")
        with self.assertRaises(FileNotFoundError):
            A.read_ground_truth(self.root,self.images)
        (self.root/"labels/train/b.txt").write_text("")
        truth,info = A.read_ground_truth(self.root,self.images)
        self.assertEqual(truth[IMAGE][0]["box"],(25,12.5,75,37.5))
        self.assertEqual(truth[EMPTY],[])
        assignment,components = self.folds(self.rows)
        roster,gt,outside = e1.ground_tables(self.images,assignment,components,truth,info,[])
        self.assertEqual(roster[1]["ground_truth_count"],0)
        self.assertEqual(outside,[gt[1]["gt_id"]])
        self.assertEqual(gt[1]["x1"],-10)
        for value in ("12 .5 .5 .2 .2","0 .5 nan .2 .2","0 .5 .5 0 .1"):
            label.write_text(value)
            with self.assertRaises(ValueError):
                A.read_ground_truth(self.root,self.images)

    def test_foreign_roster_stops_before_ground_truth(self):
        with patch.object(A.raw,"development_images",return_value=["images/test/foreign.jpg"]*821), \
                patch.object(A,"read_ground_truth") as loader:
            with self.assertRaisesRegex(ValueError,"Invalid development paths"):
                e1.verify(self.root,{}, {})
            loader.assert_not_called()

    def test_matching_priority_ties_duplicates_and_filter_invariance(self):
        truth = {IMAGE:[dict(id="first",class_id=0,box=(0,0,10,10)),
                        dict(id="second",class_id=0,box=(0,0,10,10))]}
        source = [detection(.02),detection(.9,1),detection(.7),detection(.7),detection(.7)]
        rows = A.label_predictions([IMAGE],source,truth)
        self.assertEqual([r["source_row"] for r in rows],[2,3,4,5,1])
        for suffix in ("iou50","iou75"):
            self.assertEqual([r["matched_gt_id_"+suffix] for r in rows],["","first","second","",""])
            self.assertEqual(rows[0]["best_same_class_iou_"+suffix],0.)
            self.assertEqual(rows[3]["status_"+suffix],"duplicate")
        filtered = A.label_predictions([IMAGE],[r for r in source if r["confidence"]>=.7],truth)
        def matching(records):
            return [dict((k,v) for k,v in r.items() if k!="source_row") for r in records]
        self.assertEqual(matching(filtered),matching([r for r in rows if r["confidence"]>=.7]))

    def test_cross_table_keys_and_tampering(self):
        replay = A.label_predictions([IMAGE],[detection(.4),detection(.8)],{IMAGE:[]})
        labelled = [{k:str(v) for k,v in r.items()} for r in replay]
        final = [dict(r,prediction_id=e1.source_id(r),raw_confidence=r["confidence"],
                      calibrated_confidence=.5,correct_iou50=0) for r in labelled]
        scored = [dict(r,class_consistency=.7,localisation_stability=.9) for r in final]
        e1.verify_predictions(replay,labelled,final,scored[::-1])
        for values in (scored[:1],scored+scored[:1],[dict(scored[0],x1="1"),scored[1]],
                       [dict(scored[0],class_consistency=float("nan")),scored[1]]):
            with self.assertRaises(ValueError):
                e1.verify_predictions(replay,labelled,final,values)
        with self.assertRaises(ValueError):
            e1.verify_predictions(replay,[dict(labelled[0],best_unused_iou_iou50="0.5"),labelled[1]],final,scored)

    def test_reference_coverage_and_metric_differences(self):
        images = [str(i) for i in range(20)]
        assignment = dict.fromkeys(images,0)
        model = {0:dict(method="Beta",parameters=[1.,1.,0.])}
        rows = [dict(image="0",raw_confidence=.2,correct_iou50=0),
                dict(image="1",raw_confidence=.8,correct_iou50=1)]
        refs = []
        for risk,agg in (("count","count"),(e1.a1.INPUTS[0],"max")):
            for b in (5,10,20):
                k = min(2,b//5)
                refs.append(dict(fold=0,risk=risk,aggregation=agg,budget=b,crops=20,reviewed_crops=k,
                    actual_percent=5*k,reviewed_predictions=k,captured=1,total_errors=1,capture=1.,
                    yield_rate=1/k,remaining_errors=0,automatic_predictions=2-k,residual_rate=0 if k==1 else ""))
        auc = [dict(fold=0,views=0,auroc=1.)]
        def replay(ref,metrics):
            return e1.replay_metrics(images,rows,assignment,model,ref,metrics)
        self.assertEqual(replay(refs,auc)[0]["auroc_delta"],0)
        for ref,metrics in (([],auc),(refs[:-1],auc),(refs+refs,auc),(refs,[]),(refs,auc*2),
                            (refs,[dict(auc[0],auroc=.9)]),([dict(refs[0],captured=0),*refs[1:]],auc)):
            with self.assertRaises(ValueError):
                replay(ref,metrics)

    def test_archive_isolation_and_failure(self):
        with patch.object(e1,"source_identity",return_value={}), patch.object(e1,"verify") as verify:
            verify.side_effect = ValueError("missing reference")
            with self.assertRaises(RuntimeError):
                e1.attempt(self.root)
            failed = next((self.root/e1.OUTPUT).iterdir())
            self.assertFalse((failed/"e1_results.zip").exists())
            self.assertEqual(json.loads((failed/"verification.json").read_text())["status"],"FAIL")
            verify.side_effect = None
            verify.return_value = ([dict(image=IMAGE,fold=0)],[])
            first = e1.attempt(self.root)
            archive = first/"e1_results.zip"
            before = archive.read_bytes()
            self.assertNotEqual(first,e1.attempt(self.root))
            self.assertEqual(archive.read_bytes(),before)
            with zipfile.ZipFile(archive) as z:
                self.assertEqual(set(z.namelist()),{"ground_truth.csv","development_roster.csv",
                    "fold_assignments.csv","provenance.json","matching_protocol.md","verification.json"})
                self.assertEqual(json.loads(z.read("verification.json"))["status"],"PASS")
