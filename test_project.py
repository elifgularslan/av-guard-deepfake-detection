import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from subprocess import check_call
from audit import audit,key
from fusion import fuse


class TestProject(unittest.TestCase):
    def test_names(self):
        for name in ['mask_video1_fixed.mp4','Video1.mp4','fake_v1 (1).mp4']:
            self.assertEqual(key(Path(name)),1)
        self.assertIsNone(key(Path('Video16_ses_Video20.mp4')))

    def test_missing(self):
        self.assertIsNone(fuse([[0,0,0]],[[0,0,0]])[1])
        self.assertAlmostEqual(fuse([[.2,.9,.6]],[[1,0,1]])[1],.4)

    def test_interval(self):
        self.assertEqual(fuse([[0]*3]*4+[[1]*3]*10,[[1]*3]*14)[1:],(1,2))

    def test_media(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            sub = d/'Manipulated_Videoretalking'
            masks = sub/'Masks'
            masks.mkdir(parents=True)
            base = ['ffmpeg','-v','error','-f','lavfi','-i','color=black:s=512x512:r=5:d=15']
            check_call(base+['-f','lavfi','-i','sine=duration=15','-c:v','libx264',str(d/'Video1.mp4')])
            fake = sub/'video1_fake.mp4'
            fake.write_bytes((d/'Video1.mp4').read_bytes())
            for i,(color,end,count) in enumerate([('white',5,1),('white',4,0),('gray',6,0)]):
                m = masks/'mask_video1.mkv'
                check_call(base+['-vf',f"drawbox=x=12:y=12:w=50:h=50:color={color}:t=fill:enable='lt(t,{end})'",'-c:v','ffv1',str(m)])
                self.assertEqual(audit(d,d/'reports'),count)
                if not i:
                    (sub/'video1_fake (1).mp4').write_bytes(fake.read_bytes())
                    self.assertEqual(audit(d,d/'reports'),0)
                    (sub/'video1_fake (1).mp4').unlink()
                m.unlink()
                from audit import probe
                probe.cache_clear()
