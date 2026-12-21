"""Synthetic checks for the eyes module. No dataset, network or model inference."""
import importlib.util
import unittest

from modules.eyes import adaptive, batch, quality


def installed(*names):
    return all(importlib.util.find_spec(name) is not None for name in names)


@unittest.skipUnless(installed('cv2', 'mediapipe'), 'run.py requires the facemesh environment')
class EarTests(unittest.TestCase):
    @staticmethod
    def ear(height, width=10):
        from modules.eyes.run import calculate_ear
        h = height / 2
        return calculate_ear([(0, 0), (3, h), (7, h), (width, 0), (7, -h), (3, -h)])

    def test_open_eye(self):
        self.assertAlmostEqual(self.ear(3), 0.3)

    def test_closed_eye(self):
        self.assertEqual(self.ear(0), 0.0)

    def test_zero_width(self):
        self.assertIsNone(self.ear(3, width=0))


class BlinkTests(unittest.TestCase):
    def test_irregular_timestamps(self):
        frames = [(0,.3,.3), (37,.1,.1), (101,.1,.1), (165,.3,.3)]
        self.assertEqual(list(batch.events(frames)), [(37,128)])

    def test_invisible_eye_breaks_closure(self):
        frames = [(0,.3,.3), (40,.1,.1), (80,None,.1), (120,.3,.3)]
        self.assertEqual(list(batch.events(frames)), [])

    def test_tracking_gap(self):
        self.assertFalse(list(batch.events([(0,.3,.3), (40,.1,.1), (300,.3,.3)])))

    def test_unilateral_closure(self):
        self.assertFalse(list(batch.events([(0,.3,.3), (40,.1,.3), (140,.3,.3)])))

    def test_missing_reopening(self):
        self.assertFalse(list(batch.events([(0,.3,.3), (40,.1,.1), (140,.1,.1)])))

    def test_minimum_duration(self):
        for d, count in [(49,0), (50,1)]:
            with self.subTest(ms=d):
                frames = [(0,.3,.3), (40,.1,.1), (40+d,.3,.3)]
                self.assertEqual(len(list(batch.events(frames))), count)

    def test_long_closure(self):
        frames = [(0,.3,.3)] + [(t,.1,.1) for t in range(40,550,100)] + [(600,.3,.3)]
        self.assertEqual(list(batch.events(frames)), [])

    def test_adaptive_percentile(self):
        self.assertAlmostEqual(adaptive.threshold([None,.1,.3]), .65*.28)
        self.assertIsNone(adaptive.threshold([None,None]))

    def test_duplicate_and_reversed_timestamps(self):
        for t in [40, 20]:
            with self.assertRaises(ValueError):
                adaptive.analyze('x', [(40,.3,.3), (t,.3,.3)], 2000)

    def test_invalid_ear(self):
        for x in [float('nan'),float('inf'),-.1]:
            with self.assertRaises(ValueError):
                adaptive.analyze('x', [(0,x,.3)], 2000)

    def test_window_grid(self):
        self.assertEqual(list(batch.starts(15000)), list(range(0,13001,500)))
        self.assertEqual(list(batch.starts(1999)), [])
        self.assertEqual(list(batch.starts(2499)), [0])

    def test_no_face_preserves_windows(self):
        summary, rows, hits = adaptive.analyze('x', [(0,None,None)], 2500)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r[2] is None and r[4]==0 for r in rows))
        self.assertIsNone(summary[5])
        self.assertEqual(hits, [])

    def test_open_eyes_no_blink_is_valid(self):
        frames = [(t,.3,.3) for t in range(0,2000,40)]
        summary, rows, _ = adaptive.analyze('x',frames,2000)
        self.assertEqual(rows[0][2:], (0,None,1.0))
        self.assertEqual(summary[5], 0)
        self.assertIsNone(summary[7])

    def test_shared_event_counted_once_per_clip(self):
        frames = [(t,.1,.1) if 1000<=t<1120 else (t,.3,.3) for t in range(0,3000,40)]
        summary, rows, hits = adaptive.analyze('x',frames,3000)
        self.assertEqual([r[2] for r in rows], [1,1,1])
        self.assertEqual(hits, [('x',1000,120)])
        self.assertEqual(summary[4], 1)
        self.assertAlmostEqual(summary[5], 20)

    def test_window_end_exclusive(self):
        frames = [(t,.1,.1) if 2000<=t<2120 else (t,.3,.3) for t in range(0,3000,40)]
        _, rows, _ = adaptive.analyze('x',frames,3000)
        self.assertEqual([r[2] for r in rows], [0,1,1])


class CoverageTests(unittest.TestCase):
    def result(self, samples):
        row = dict(clip_id='x',start_ms='0',blink_onsets='0',mean_blink_ms='',visible_fraction='1')
        return dict(zip(quality.HEADER,quality.summarize(row,samples)))

    def test_missing_reflection_keeps_blink_coverage(self):
        out = self.result([(0,'dim',None,None)])
        self.assertEqual(out['blink_coverage'],1)
        self.assertEqual(out['reflection_coverage'],0)
        self.assertIsNone(out['verified_distance_median'])

    def test_unreviewed_candidates(self):
        out = self.result([(0,'candidate',.1,'pending'), (100,'candidate',.2,'reject')])
        self.assertEqual(out['n_candidates'],2)
        self.assertEqual(out['n_accepted'],0)
        self.assertIsNone(out['verified_distance_median'])

    def test_accepted_only_and_right_boundary(self):
        out = self.result([(0,'candidate',.1,'accept'),(200,'dim',None,None),
                           (2000,'candidate',.4,'accept')])
        self.assertEqual(out['reflection_coverage'],.5)
        self.assertAlmostEqual(out['verified_distance_median'],.1)


@unittest.skipUnless(installed('numpy'), 'NumPy required for iris tests')
class ReflectionTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from modules.eyes.corneal import highlight
        self.gray = np.full((50,70),45,dtype='uint8')
        self.lid = np.array([[8,25],[23,17],[37,17],[52,25],[37,33],[23,33]])
        self.detect = lambda radius=10: highlight(self.gray,self.lid,np.array([30,25]),radius)

    def test_compact_bright_spot(self):
        self.gray[24:26,30:32] = 240
        pos, status = self.detect()
        self.assertEqual(status,'ok')
        self.assertAlmostEqual(pos[0],30.5)
        self.assertAlmostEqual(pos[1],24.5)

    def test_dim_iris(self):
        self.assertEqual(self.detect()[1],'dim')

    def test_noise_pixel(self):
        self.gray[25,30] = 240
        self.assertEqual(self.detect()[1],'single_pixel')

    def test_small_iris(self):
        self.assertEqual(self.detect(3)[1],'small')

    def test_outside_iris(self):
        self.gray[24:26,44:46] = 245
        self.assertEqual(self.detect()[1],'dim')

    def test_ambiguous_reflections(self):
        self.gray[24:26,26:28] = 245
        self.gray[24:26,32:34] = 245
        self.assertEqual(self.detect()[1],'ambiguous')


if __name__ == '__main__':
    unittest.main()
