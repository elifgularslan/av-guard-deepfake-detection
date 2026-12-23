import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from audit import probe
from contract import grid, read_branch
from .baselines import compare, b1
from .run import decode, mouth_ratio, report


class PilotTests(unittest.TestCase):
    def test_geometry(self):
        pts = {i:SimpleNamespace(x=x,y=y) for i,x,y in
               [(13,.5,.4),(14,.5,.5),(61,.3,.5),(291,.7,.5)]}
        self.assertAlmostEqual(mouth_ratio(pts,1000,500),.125)
        self.assertIsNone(mouth_ratio(pts,10,5))

    def test_signed_lag(self):
        frames = [(t,.01 if t==1000 else .2) for t in range(0,2000,40)]
        for shift in [-160,-80,0,80,160]:
            match = compare(frames,[(1000+shift,'b')],.05,radius=200)[0]
            self.assertEqual(match[3],-shift)
            self.assertEqual(match[4],0)

    def test_missing(self):
        self.assertIsNone(b1(compare([(0,None),(40,None),(80,None)],[(40,'p')],.05)))
        self.assertIsNone(b1([]))

    def test_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frames = [(t,.02 if t==1000 else .2) for t in range(0,15000,40)]
            report(root,'sample',15000,frames,[(1000,'m'),(3000,'p')],.05)
            rows = read_branch(root/'av/sample.csv','sample',grid(15000))
            self.assertEqual(len(rows),27)
            self.assertEqual(rows[0],(0,1))
            self.assertEqual(rows[6],(1,1))
            self.assertEqual(rows[-1],(0,0))

    def test_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'clip.mkv'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=size=96x64:rate=25:d=1',
                            '-c:v','ffv1',str(path)],check=True)
            w,h,t,_ = probe(path)
            decoded = list(decode(path,w,h,[round(ms*1000) for ms in t[:-1]]))
            self.assertEqual(len(decoded),25)
            self.assertEqual(decoded[1][0],40)
            self.assertEqual(decoded[0][1].shape,(64,96,3))
