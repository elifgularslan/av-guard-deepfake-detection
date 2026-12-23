import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from . import syncnet_b2 as b


class B2Tests(unittest.TestCase):
    def test_sign_pcm_to_mfcc(self):
        audio=np.random.default_rng(12).integers(-20000,20000,64000,dtype=np.int16)
        def features(x):
            return b.windows(b.mfcc(x),20,axis=0)[::4].reshape(-1,260)
        v=features(audio)
        for shift in b.SHIFTS:
            a=features(b.shift_pcm(audio,shift))
            m=b.measure(v,a,np.ones(len(v),bool))
            self.assertEqual(m['lag_ms'],shift)
            self.assertGreater(m['confidence'],0)

    def test_missing_and_flat(self):
        v=np.zeros((100,8))
        self.assertIsNone(b.measure(v,v,np.ones(100,bool)))
        self.assertIsNone(b.measure(v,v,np.zeros(100,bool)))
        self.assertTrue(np.isfinite(b.mfcc(np.zeros(32000))).all())

    def test_no_wrap(self):
        x=np.arange(32000)
        self.assertTrue((b.shift_pcm(x,80)[:1280]==0).all())
        self.assertTrue((b.shift_pcm(x,-80)[-1280:]==0).all())

    def test_inputs(self):
        x=np.arange(64000,dtype=np.int16)
        images=np.broadcast_to(np.uint8(0),(100,224,224,3))
        def check(net,items,visual):
            self.assertEqual(items.shape,(95,3,5,224,224) if visual else (95,1,13,20))
            return np.eye(95)
        with patch.object(b,'media',return_value=x), patch.object(b,'crop_video',
             return_value=(images,np.ones(100,bool))), patch.object(b,'embed',side_effect=check):
            data,cov=b.pilot(None,None)
        self.assertEqual(cov,1)
        self.assertEqual(len(data),5)

    def test_contract(self):
        with tempfile.TemporaryDirectory() as d, patch('builtins.print'):
            m=dict(lag_ms=40,confidence=4.,boundary=0,min_dist=3.,anchors=30)
            b.report({'a':({0:m,80:dict(m,lag_ms=120)},1),'b':({},0),
                      'c':({0:dict(m,boundary=1)},1)},Path(d))
            with (Path(d)/'B2.csv').open() as f:
                rows=list(csv.reader(f))
            self.assertEqual(rows[0],['clip_id','fold','score','available'])
            self.assertEqual(rows[1][2:],['-4.0','1'])
            for row in rows[2:]:
                self.assertEqual(row[2:],['','0'])
            with (Path(d)/'timing.csv').open() as f:
                lines=list(csv.DictReader(f))
            self.assertEqual(lines[3]['error_ms'],'0')
            self.assertEqual(len(lines),15)
