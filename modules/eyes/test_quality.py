import unittest

from modules.eyes.quality import HEADER, summarize


class TestReflectionQuality(unittest.TestCase):

    def setUp(self):
        self.row = {
            "clip_id": "test",
            "start_ms": "0",
            "visible_fraction": "1.0",
            "blink_onsets": "2",
            "mean_blink_ms": "150"
        }

        self.samples = [
            (100, "candidate", 0.12, "accept"),
            (300, "candidate", 0.20, "pending"),
            (500, "pose", None, None)
        ]

    def result(self, eligible):
        return dict(zip(
            HEADER,
            summarize(self.row, self.samples, eligible)
        ))

    def test_glasses_exclude_reflection(self):
        r = self.result(False)
        self.assertEqual(r["reflection_coverage"], 0)
        self.assertEqual(r["n_accepted"], 0)
        self.assertIsNone(r["verified_distance_median"])
        self.assertEqual(r["glasses_excluded_count"], 2)

    def test_glasses_preserve_blink(self):
        a = self.result(True)
        b = self.result(False)

        for key in [
            "blink_onsets",
            "mean_blink_ms",
            "blink_coverage"
        ]:
            self.assertEqual(a[key], b[key])

    def test_pending_candidate_not_accepted(self):
        r = self.result(True)
        self.assertEqual(r["n_candidates"], 2)
        self.assertEqual(r["n_accepted"], 1)
        self.assertAlmostEqual(
            r["verified_distance_median"], 0.12
        )

    def test_output_schema(self):
        for eligible in (True, False):
            self.assertEqual(
                len(HEADER),
                len(summarize(
                    self.row, self.samples, eligible
                ))
            )


if __name__ == "__main__":
    unittest.main()
