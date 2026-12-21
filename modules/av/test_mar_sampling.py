import unittest
from .mar_sampling import auc,resample

class SamplingTests(unittest.TestCase):
    def test_grid(self):
        f=[(0,.1),(40,.3),(80,.7)]
        self.assertEqual(resample(f,25),f)
        self.assertEqual(resample(f,20)[1],(50,.3))
        self.assertAlmostEqual(resample(f,20,True)[1][1],.4)

    def test_missing(self):
        f=[(0,None),(40,.3),(200,.1)]
        self.assertIsNone(resample(f,50,True)[1][1])
        self.assertIsNone(resample(f,25)[2][1])

    def test_ties(self):
        self.assertEqual(auc([.1,.2],[.1,.1]),.75)
