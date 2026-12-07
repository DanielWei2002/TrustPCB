"""Synthetic verification of grouped learned crop scoring. Author: DWSH."""
import copy
import os
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from trustpcb.supplementary import d


def fixture(flip=None, shift=None):
    images,rows,folds = [],[],[]
    for fold in range(5):
        for j in range(20):
            image = f"group{fold}/crop{j:02}"
            images.append(image)
            folds.append(dict(image=image,fold_id=fold,component_id=image))
            for p in range(j%5):
                correct = int((p+j+fold)%3 != 0)
                rows.append(dict(image=image,prediction_id=f"{image}#{p}",
                    raw_confidence=.02 if shift==fold else .2+.1*((j+p)%7),
                    correct_iou50=1-correct if flip==fold else correct,
                    calibrated_confidence=.99, class_consistency=.7, localisation_stability=.8))
    return d.Population(images,rows,folds)


class LearnedVerification(unittest.TestCase):
    def test_ridge_mean_loss_intercept_scaling_and_replication(self):
        x={"a":(1,),"b":(3,),"empty":(0,)}
        y={"a":0,"b":2,"empty":0}
        model=d.fit_ridge(x,y,"D0",1.)
        self.assertEqual(model["centre"],[2.])
        self.assertEqual(model["scale"],[1.])
        self.assertAlmostEqual(model["coefficients"][0],.5)
        self.assertEqual(model["intercept"],1.)
        xx={k+suffix:v for suffix in "12" for k,v in x.items()}
        yy={k+suffix:v for suffix in "12" for k,v in y.items()}
        self.assertEqual(model["coefficients"],d.fit_ridge(xx,yy,"D0",1.)["coefficients"])
        self.assertEqual(d.predict(model,x)[1]["empty"],0.)
        model.update(intercept=-2.,coefficients=[10.])
        raw,bounded=d.predict(model,x)
        self.assertLess(raw["a"],0)
        self.assertEqual(bounded,{"a":0.,"b":3.,"empty":0.})
        constant=d.fit_ridge({"a":(1,),"b":(1,)},y,"D0",.01)
        self.assertEqual(constant["scale"],[1.])
        self.assertEqual(constant["coefficients"],[0.])

    def test_calibration_scopes_and_feature_definitions(self):
        base,changed=fixture(),fixture(flip=1)
        subset=frozenset((1,2,3))
        features=base.training_features(subset)
        changed_features=changed.training_features(subset)
        for i in base.rosters[1]:
            self.assertEqual(features[i],changed_features[i])
        self.assertEqual(set(base.cache),{((2,3),1),((1,3),2),((1,2),3)})
        i=base.rosters[1][3]
        x,manual=base.scored({2,3},1)
        self.assertEqual(x[i][:3],(3,manual["confidence_sum"][i],manual["confidence_max"][i]))
        np.testing.assert_allclose(x[i][3:],[.9,.6])
        self.assertEqual(x[base.rosters[1][0]],(0,0,0,0,0))
        self.assertEqual(d.FEATURES["D3"],(0,1,2,4))
        with self.assertRaises(ValueError):
            base.scored({1,2},1)

    def test_outer_labels_never_select_scale_or_predict(self):
        base,changed=fixture(),fixture(flip=0)
        pred,fit=d.learned_fold(base,0)
        other,second=d.learned_fold(changed,0)
        self.assertEqual(fit,second)
        self.assertEqual(pred,other)
        self.assertEqual(base.fits,changed.fits)
        self.assertTrue(all(0 not in train and held not in train for train,held in base.cache))
        for method in d.FEATURES:
            objectives=fit["objectives"][method]
            winner=max(d.LAMBDAS,key=lambda p:(Fraction(objectives[str(p)]),p))
            self.assertEqual(winner,fit["models"][method]["penalty"])
        shifted=fixture(shift=0)
        _,third=d.learned_fold(shifted,0)
        self.assertEqual(fit,third)
        # Inner validation labels can change its objective, never its candidate fit.
        _,inner_changed=d.learned_fold(fixture(flip=1),0)
        def fits_for_inner(record):
            return [{k:v for k,v in r.items() if k!="objective"} for r in record["inner_fits"]
                    if r["validation_fold"]==1]
        self.assertEqual(fits_for_inner(fit),fits_for_inner(inner_changed))

    def test_reference_replay_detects_disagreement(self):
        pop=fixture()
        winners,ar,br={},[],[]
        for outer in sorted(d.FOLDS):
            train=d.FOLDS-{outer}
            obj={k:Fraction() for k in d.b1.CONFIDENCE}
            for held in sorted(train):
                data,_=d.b1.calibrated_fold(list(pop.assignment),pop.rows,pop.assignment,train-{held},held)
                for agg,metrics in d.b1.evaluate(data,None,d.b1.CONFIDENCE).items():
                    obj[agg]+=d.b1.objective(metrics)/4
            best=max(d.b1.CONFIDENCE,key=obj.get)
            winners[outer]=dict(confidence_best=best,confidence_objectives={k:str(v) for k,v in obj.items()})
            data,_=d.b1.calibrated_fold(list(pop.assignment),pop.rows,pop.assignment,train,outer)
            roster,counts,errors=data[:3]
            methods={"count":[d.a1.workload(roster,counts,counts,errors,b) for b in d.b1.BUDGETS]}
            for prefix,w,aggs in (("confidence",None,d.b1.CONFIDENCE),("v1",d.b1.V1,d.b1.CONTROL)):
                for agg,metrics in d.b1.evaluate(data,w,aggs).items():
                    methods[prefix+"_"+agg]=metrics
            methods["confidence_inner_best"]=methods["confidence_"+best]
            for name,metrics in methods.items():
                for b,row in zip(d.b1.BUDGETS,metrics):
                    common=dict(fold=outer,budget=b,**{k:"" if v is None else str(v) for k,v in row.items()})
                    br.append(dict(common,method=name))
                    if name!="confidence_inner_best":
                        risk,agg=("count","count") if name=="count" else name.split("_",1)
                        risk={"confidence":d.a1.INPUTS[0],"v1":d.a1.INPUTS[1]}.get(risk,risk)
                        ar.append(dict(common,risk=risk,aggregation=agg))
        d.replay_controls(pop,winners,ar,br)
        corrupt=copy.deepcopy(br)
        corrupt[-1]["captured"]="999"
        with self.assertRaises(ValueError):
            d.replay_controls(pop,winners,ar,corrupt)

    def test_decisions_exact_independent_and_workload(self):
        rates={"D0":15,"D1":20,"D2":21,"D3":21,"D4":21,"count":19,
               "confidence_sum":20,"confidence_inner_best":20}
        rows=[dict(method=m,fold=f,budget=b,captured=c,total_errors=100,reviewed_predictions=105 if m=="D4" else 100)
              for m,c in rates.items() for f in range(5) for b in d.b1.BUDGETS]
        self.assertEqual([r["passed"] for r in d.decisions(rows)],[False,True])
        next(r for r in rows if r["method"]=="D4")["reviewed_predictions"]+=1
        self.assertFalse(d.decisions(rows)[1]["passed"])

    def test_budget_reporting_and_retained_identities(self):
        pop=fixture()
        predictions,_=d.learned_fold(pop,0)
        metrics,pairs,crops,ids=d.evaluate_fold(pop,0,"top2_mean",predictions)
        for r in metrics:
            self.assertEqual(r["reviewed_crops"],20*r["budget"]//100)
        index={(r["method"],r["budget"]):r["images"] for r in ids}
        for r in pairs:
            lhs=set(index[r["method"],r["budget"]])
            rhs=set(index[r["comparator"],r["budget"]])
            self.assertEqual(r["shared"],len(lhs&rhs))
            self.assertEqual(r["newly_captured"],sum(pop.errors[i] for i in lhs-rhs))
        tables=d.regression_table(crops)
        self.assertEqual({r["crops"] for r in tables},{16,20})
        csum=[r for r in crops if r["method"]=="confidence_sum"]
        mae=np.mean([abs(r["score"]-r["errors"]) for r in csum])
        self.assertAlmostEqual(next(r["mae"] for r in tables if r["method"]=="confidence_sum"
                                   and r["population"]=="all"),mae)
        with tempfile.TemporaryDirectory() as tmp:
            previous = Path.cwd()
            try:
                os.chdir(tmp)
                folder = Path("attempt")
                folder.mkdir()
                d.reports(folder,metrics,pairs,crops)
                self.assertTrue((folder/"capture_differences"/"source.csv").is_file())
                self.assertEqual(len(d.a1.read(folder/"paired_differences.csv")),len(pairs))
            finally:
                os.chdir(previous)
