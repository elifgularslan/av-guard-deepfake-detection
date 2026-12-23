import unittest
from .audit52 import regions, errors


class AuditTests(unittest.TestCase):
    def test_margin(self):
        self.assertEqual(regions([750,1000,3250,4000,6250],[(.1,1)]*5,3000,6000),
                         ([.1],[.1,.1]))

    def test_silence(self):
        self.assertEqual(regions([0],[(0,0)],3000,6000),([],[]))

    def test_missing(self):
        with self.assertRaises(ValueError):
            errors([],{'a':{}})

    def test_threshold(self):
        r = dict(method='weighted',clip_id='a',fold='1',visual_fake='0',
                 threshold='.5',score='.5',prediction='1')
        self.assertEqual(errors([r],{'a':r})[0][1],'FP')
        with self.assertRaises(ValueError):
            errors([r,r],{'a':r})
