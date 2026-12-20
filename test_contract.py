import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from contract import BRANCHES, HEADER, grid, combine


class ContractTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in BRANCHES:
            (self.root/name).mkdir()
            self.write(name, .8, 1)

    def write(self, name, score, q, shift=0, duration=15000):
        with (self.root/name/'pilot.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            for t in grid(duration):
                w.writerow(['pilot', t+shift, score, q])

    def test_grid(self):
        self.assertEqual(len(grid(15000)), 27)
        self.assertEqual(grid(15000)[-1], 13000)

    def test_missing_eyes(self):
        self.write('eyes',0,0)
        self.assertAlmostEqual(combine(self.root,'pilot',15000)[1],.8)

    def test_bad_data(self):
        for args in [(1,1,20),(.2,0),(2,1),(0,float('nan')),(0,1,0,14500)]:
            with self.subTest(args=args):
                self.write('audio',*args)
                with self.assertRaises(ValueError):
                    combine(self.root,'pilot',15000)
