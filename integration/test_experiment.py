import unittest
from .experiment import single,rolling,validate_manifest
class ExperimentTests(unittest.TestCase):
    def test_skip(self):
        self.assertIsNone(rolling([(0,0)]*3+[(.5,1)]*7))
        self.assertAlmostEqual(rolling([(0,0)]*2+[(.5,1)]*8),.5)
    def test_weight(self):
        self.assertIsNone(single([(0,0)]))
        self.assertAlmostEqual(single([(1,.25),(0,1)]),.2)
    def test_meta(self):
        m={'a':dict(audio_change='1',audio_fake='',duration_ms='2000',fold='1')}
        r={'a':dict(m['a'],audio_fake='1')}
        t={'a':dict(audio_start_ms='0',audio_end_ms='2000')}
        validate_manifest(m,r,t)
        with self.assertRaises(ValueError):validate_manifest(m,r,{})
        r['a']['fold']='2'
        with self.assertRaises(ValueError):validate_manifest(m,r,t)
