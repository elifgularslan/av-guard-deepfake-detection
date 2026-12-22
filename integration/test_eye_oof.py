import unittest
import numpy as np
from .eye_oof import keyed,predict

class EyesOOFTests(unittest.TestCase):
    def test_key(self):
        with self.assertRaises(ValueError):
            keyed('clip_id,start_ms\nc001,0\nc001,0\n')

    def test_train_only(self):
        x=np.array([[0,np.nan],[1,105],[2,160],[0,np.nan],[1,140]],float)
        y=np.array([0,1,0,0,1])
        ids=np.arange(5)
        train=ids<3
        def fit():
            return predict(x,y,ids,np.ones(5),train,~train)
        v=fit()[0]
        x[4,1]=900
        y[3:]=1-y[3:]
        self.assertAlmostEqual(fit()[0],v)
        ids[4]=ids[0]
        with self.assertRaises(ValueError):
            fit()
