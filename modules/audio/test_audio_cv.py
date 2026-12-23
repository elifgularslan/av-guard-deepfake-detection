"""Small regression cases for audio CV, independent of the private dataset."""
import csv
import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from modules.audio import run
from modules.audio.features import compute_spectral_metrics


class AudioCVTests(unittest.TestCase):
    def test_rate_invariance(self):
        def measure(sr):
            tone = .4 * np.sin(2 * np.pi * 2000 * np.arange(sr * 2) / sr)
            return compute_spectral_metrics(tone, sr)["rolloff95_norm_mean"]
        self.assertAlmostEqual(measure(24000), measure(48000), delta=.01)

    def test_invalid_partitions(self):
        a = dict(clip_id="c1", source_id="s1", fold="1", group_id="g1", relative_path="a.mp4")
        b = dict(clip_id="c2", source_id="s2", fold="2", group_id="g2", relative_path="b.mp4")
        for key, value in (("source_id", "s1"), ("fold", ""), ("clip_id", "C1"),
                           ("group_id", ""), ("relative_path", "a.mp4")):
            with self.subTest(key=key):
                self.assertTrue(run.check_fold_leakage([a, {**b, key: value}]))

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "requires sklearn")
    def test_unknown_and_untrainable(self):
        def fake_features(path, cid, **kwargs):
            rec = dict(clip_id=cid, start_ms=0, quality=1., score=.7)
            return [rec], None, np.full((1, 128), float(cid[1:]))

        with TemporaryDirectory() as tmp, patch.object(run, "analyze_clip", fake_features):
            root = Path(tmp)
            manifest = root / "manifest.csv"
            manifest.write_text(
                "clip_id,relative_path,duration_ms,source_id,group_id,fold,audio_fake\n"
                "c1,a.mp4,2000,s1,g1,1,0\nc2,b.mp4,2000,s2,g2,1,1\n"
                "c3,c.mp4,2000,s3,g3,2,0\nc4,d.mp4,2000,s4,g4,2,\n",
                encoding="utf-8")
            metrics = run.train_and_evaluate_manifest(manifest, root, root, root)
            for i in range(1, 5):
                fold = 1 if i <= 2 else 2
                path = root / f"fold_{fold}/audio/c{i}.csv"
                self.assertTrue(path.exists(), path.name)
                with path.open(newline="") as f:
                    row, = csv.DictReader(f)
                self.assertEqual(float(row["quality"]), float(fold == 2))
                if fold == 1:
                    self.assertEqual(float(row["score"]), 0.)
            self.assertEqual(metrics["coverage"], .5)
            self.assertEqual(metrics["n_evaluated"], 1)
