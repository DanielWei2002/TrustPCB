"""CPU-only C1 verification tests. Author: DWSH."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from trustpcb.supplementary import c1


class C1Verification(unittest.TestCase):
    def test_subset_dimensions_counts_order(self):
        population = {f"i{i}": ((20,20) if i<19 else (12,12), i) for i in range(20)}
        chosen = c1.subset(population,5)
        self.assertEqual(chosen, ["i2","i7","i11","i16","i19"])
        self.assertEqual(chosen,c1.subset(population,5))

    def test_alignment_permutation_and_rejections(self):
        det = [dict(box=[0.,0.,4.,4.],class_id=i,confidence=.6) for i in range(2)]
        self.assertEqual(c1.align(det,det[::-1]),{0:1,1:0})
        for altered in ([det[0]], [det[0],dict(det[1],confidence=.61)],
                        [det[0],dict(det[1],class_id=0)], [det[0],dict(det[1],box=[1.,0.,4.,4.])]):
            with self.assertRaises(ValueError):
                c1.align(det,altered)

    def test_cpu_stub_chunking_and_equivalence(self):
        class Model:
            def predict(self, source, **settings):
                inputs = source if isinstance(source,list) else [source]
                self.predictor = SimpleNamespace(args=SimpleNamespace(**settings),
                    pre_transform=lambda inputs: inputs, model=SimpleNamespace(fp16=False),device=SimpleNamespace(type="cuda"))
                class Tensor:
                    def __init__(self,x): self.x=x
                    def cpu(self): return self
                    def tolist(self): return self.x
                boxes = SimpleNamespace(xyxy=Tensor([[3,3,8,8]]),conf=Tensor([.8]),cls=Tensor([0]))
                return [SimpleNamespace(boxes=boxes,orig_shape=(12,12),orig_img=x,path=x) for x in inputs]
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp).resolve()/"crop.png"
            Image.fromarray(np.zeros((12,12,3),dtype=np.uint8)).save(p)
            runs = [c1.process(Model(),p,b,dict(method="Beta",parameters=[1,1,0]),audit=True) for b in c1.SIZES]
        self.assertEqual([r["calls"] for r in runs],[12,4,2])
        for r in runs:
            self.assertEqual(r["processed"],12)
            c1.equivalent(runs[0],r)
        changed = copy.deepcopy(runs[1])
        changed["signals"][0]["risk"] += .01
        with self.assertRaisesRegex(ValueError,"risk"):
            c1.equivalent(runs[0],changed)
        changed = copy.deepcopy(runs[1])
        next(iter(changed["views"].values()))[1][0]["status"]="unmatched"
        with self.assertRaisesRegex(ValueError,"status"):
            c1.equivalent(runs[0],changed)

    def test_referral_and_preprocessing(self):
        self.assertFalse(c1.referred({"signals": {}}, -.1))
        result = {"signals": {0: {"risk": .25}}}
        self.assertFalse(c1.referred(result,.25))
        self.assertTrue(c1.referred(result,.24))
        with self.assertRaisesRegex(ValueError,"preprocessing"):
            c1.equivalent({"preprocessing": {"brightness": "serial"}},
                          {"preprocessing": {"brightness": "different"}})
