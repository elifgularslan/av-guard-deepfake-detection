import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path
import subprocess
import numpy as np
from .app import wave, render, probe, eyes


class LiveTests(unittest.TestCase):
    def test_audio(self):
        self.assertEqual(wave(None), [])
        self.assertEqual(wave(np.array([-32768]+[0]*320,dtype=np.int16)),[1.,0.])

    def test_gaps(self):
        with patch('modules.eyes.batch.extract',return_value=[(0,None,None),(40,None,None)]):
            self.assertIsNone(eyes('x',3000)['count'])

    def test_render(self):
        html=render({'value':'</script>'},Path('my clip.mp4').resolve())
        self.assertIn('my%20clip.mp4',html)
        self.assertNotIn('RESULT_JSON',html)
        self.assertNotIn('"</script>"',html)

    def test_ffmpeg(self):
        from modules.av.syncnet_b2 import media
        from modules.eyes.batch import timestamps
        from modules.av.run import decode
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'probe.mp4'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=s=160x120:r=25:d=3',
                            '-f','lavfi','-i','sine=duration=3','-c:v','mpeg4','-c:a','aac',str(p)],check=True)
            self.assertEqual(probe(p),(3000,160,120))
            self.assertEqual(sum(1 for _ in decode(p,160,120,timestamps(p))),75)
            self.assertGreater(max(wave(media(p))),0)
