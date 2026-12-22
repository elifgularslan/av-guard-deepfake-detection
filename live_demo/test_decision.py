import unittest
from pathlib import Path
from .decision import annotate, decide
from .app import render


class DecisionTests(unittest.TestCase):
    def test_direction(self):
        self.assertTrue(decide(dict(confidence=4.33,boundary=0),7.76))
        self.assertFalse(decide(dict(confidence=8.42,boundary=0),7.76))

    def test_equality(self):
        self.assertTrue(decide(dict(confidence=7,boundary=0),7))

    def test_abstain(self):
        for s in [None,dict(boundary=1,confidence=1),dict(boundary=0,confidence=float('nan'))]:
            self.assertIsNone(decide(s,7))

    def test_page(self):
        page=render(dict(sync=None),Path('test.mp4').resolve())
        self.assertIn('Karar yok',annotate(page,7))
        with self.assertRaises(ValueError):
            annotate(annotate(page,7),7)
