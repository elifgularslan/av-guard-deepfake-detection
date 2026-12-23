import unittest
from .fusion_demo import combine, average


class FusionDemoTests(unittest.TestCase):
    def setUp(self):
        self.rows = [(i*500,.4,1.) for i in range(10)]

    def test_full(self):
        score, start = combine(6500,[self.rows]*3)
        self.assertAlmostEqual(score,.4)
        self.assertEqual(start,0.)

    def test_abstain(self):
        missing = [(i*500,0.,0.) for i in range(10)]
        self.assertIsNone(combine(6500,[self.rows,self.rows,missing]))

    def test_grid_mismatch(self):
        with self.assertRaises(ValueError):
            combine(6500,[self.rows,self.rows,self.rows[:-1]])

    def test_ignore_unusable(self):
        self.assertEqual(average([(0,.9,0.),(500,.3,1.)]),.3)
