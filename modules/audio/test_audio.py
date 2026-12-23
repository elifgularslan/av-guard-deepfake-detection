"""Unit tests for modules/audio (Elif).

Covers TASK.md requirements:
- Silence test (quality == 0, score == 0)
- Missing audio stream test (video without audio -> valid contract CSV with 0,0)
- Sine wave test (low spectral flatness, predictable HF energy ratio)
- Audio-video start offset alignment test
- MFCC / delta / delta-delta shape & finiteness test
- Contract compliance (2000 ms windows, 500 ms hop, contract.read_branch)
- LFCC-GMM baseline orientation (spoof > bonafide) and B3.csv format

Note for CI: Tests that require optional packages not in root requirements.txt
(e.g. scikit-learn) or ffmpeg binary are cleanly guarded with unittest.skipUnless.
"""
from __future__ import annotations

import csv
import importlib.util
import shutil
import subprocess as sp
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contract import grid, read_branch
from modules.audio.baseline import (
    BASELINE_HEADER,
    LFCCGMMBaseline,
    extract_active_lfcc,
    write_baseline_csv,
)
from modules.audio.features import (
    DEFAULT_SR_16K,
    compute_mfcc,
    compute_spectral_metrics,
    extract_window_features,
    slice_window,
)
from modules.audio.run import (
    analyze_clip,
    check_fold_leakage,
    load_audio_intervals,
    predict_window_score,
    window_interval_label,
    write_contract_csv,
)


HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class AudioFeatureTests(unittest.TestCase):
    def test_silence_zeroes_quality_and_score(self):
        sr = DEFAULT_SR_16K
        silent = np.zeros(sr * 2, dtype=np.float32)
        feat, spectral, q = extract_window_features(silent, silent, sr_native=sr, coverage_ratio=1.0)
        s = predict_window_score(feat, spectral, q, model=None)
        self.assertTrue(spectral["is_silent"])
        self.assertEqual(q, 0.0)
        self.assertEqual(s, 0.0)
        self.assertEqual(feat.shape, (128,))
        self.assertTrue(np.all(feat == 0.0))

    def test_sine_wave_spectral_flatness_and_hf_ratio(self):
        sr = 16000
        t = np.arange(sr * 2, dtype=np.float64) / sr
        low_sine = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        high_sine = (0.5 * np.sin(2.0 * np.pi * 6000.0 * t)).astype(np.float32)

        low_stats = compute_spectral_metrics(low_sine, sr)
        high_stats = compute_spectral_metrics(high_sine, sr)

        self.assertFalse(low_stats["is_silent"])
        self.assertFalse(high_stats["is_silent"])
        # Pure sinusoids are tonal -> spectral flatness very close to 0
        self.assertLess(low_stats["spectral_flatness_mean"], 0.05)
        self.assertLess(high_stats["spectral_flatness_mean"], 0.05)
        # 440 Hz is below 4 kHz split -> HF ratio near 0; 6 kHz is above -> HF ratio near 1
        self.assertLess(low_stats["hf_energy_ratio_mean"], 0.05)
        self.assertGreater(high_stats["hf_energy_ratio_mean"], 0.90)

        feat, _, q = extract_window_features(low_sine, low_sine, sr_native=sr, coverage_ratio=1.0)
        self.assertGreater(q, 0.5)
        self.assertEqual(feat.shape, (128,))
        self.assertTrue(np.all(np.isfinite(feat)))

    def test_mfcc_delta_shapes_and_finiteness(self):
        sr = DEFAULT_SR_16K
        rng = np.random.default_rng(0)
        sig = (0.2 * rng.standard_normal(sr * 2)).astype(np.float32)
        mfcc, delta, delta2 = compute_mfcc(sig, sr=sr, n_mfcc=20, frame_ms=25.0, hop_ms=10.0)
        self.assertEqual(mfcc.shape[1], 20)
        self.assertEqual(delta.shape, mfcc.shape)
        self.assertEqual(delta2.shape, mfcc.shape)
        # 2000 ms with 25 ms frame and 10 ms hop -> ~198 frames
        self.assertGreaterEqual(mfcc.shape[0], 195)
        self.assertTrue(np.all(np.isfinite(mfcc)))
        self.assertTrue(np.all(np.isfinite(delta)))
        self.assertTrue(np.all(np.isfinite(delta2)))

    def test_audio_offset_alignment(self):
        sr = 1000
        # 5 s signal of all ones starting at audio_offset_s = +1.0 s relative to video t=0
        sig = np.ones(5 * sr, dtype=np.float32)
        # Window [0, 2000 ms]: first 1 s has no audio, second 1 s has audio -> coverage = 0.5
        win0, cov0 = slice_window(sig, sr, start_ms=0, window_ms=2000, audio_offset_s=1.0)
        self.assertAlmostEqual(cov0, 0.5, places=3)
        self.assertTrue(np.all(win0[:1000] == 0.0))
        self.assertTrue(np.all(win0[1000:] == 1.0))

        # Window [1000, 3000 ms]: fully covered -> coverage = 1.0
        win1, cov1 = slice_window(sig, sr, start_ms=1000, window_ms=2000, audio_offset_s=1.0)
        self.assertAlmostEqual(cov1, 1.0, places=3)
        self.assertTrue(np.all(win1 == 1.0))

    def test_leakage_checker_detects_overlap(self):
        good_rows = [
            {"clip_id": "c1", "group_id": "g1", "person_id": "p1", "audio_source_id": "a1", "fold": "1"},
            {"clip_id": "c2", "group_id": "g2", "person_id": "p2", "audio_source_id": "a2", "fold": "2"},
        ]
        self.assertEqual(check_fold_leakage(good_rows), [])

        bad_rows = [
            {"clip_id": "c1", "group_id": "g1", "person_id": "p1", "audio_source_id": "a1", "fold": "1"},
            {"clip_id": "c2", "group_id": "g2", "person_id": "p1", "audio_source_id": "a2", "fold": "2"},
        ]
        issues = check_fold_leakage(bad_rows)
        self.assertTrue(any("person_id" in msg for msg in issues))

    def test_partial_audio_interval_labeling(self):
        # Authentic clip is always 0
        self.assertEqual(window_interval_label(0, 4000, 2000, [(3000, 10000)]), 0)
        # Full synthetic clip (no intervals) is always 1
        self.assertEqual(window_interval_label(1, 0, 2000, None), 1)
        # Partial synthetic clip [3000, 10000]:
        ivs = [(3000, 10000)]
        self.assertEqual(window_interval_label(1, 0, 2000, ivs), 0)        # completely outside -> 0
        self.assertIsNone(window_interval_label(1, 1500, 2000, ivs))       # 25% overlap boundary -> skip
        self.assertEqual(window_interval_label(1, 2000, 2000, ivs), 1)     # 50% overlap -> 1
        self.assertEqual(window_interval_label(1, 4000, 2000, ivs), 1)     # 100% inside -> 1
        self.assertEqual(window_interval_label(1, 11000, 2000, ivs), 0)    # completely after -> 0

    def test_load_audio_intervals_inline_and_csv(self):
        rows = [
            {"clip_id": "c01", "audio_start_ms": "3000", "audio_end_ms": "10000"},
            {"clip_id": "c02", "audio_intervals": "2000-6000;8000-11000"},
            {"clip_id": "c03"},
        ]
        with TemporaryDirectory() as tmpdir:
            iv_csv = Path(tmpdir) / "intervals.csv"
            iv_csv.write_text("clip_id,audio_start_ms,audio_end_ms\nc03,1500,9000\n", encoding="utf-8")
            mapping = load_audio_intervals(rows, intervals_csv=iv_csv)
            self.assertEqual(mapping["c01"], [(3000, 10000)])
            self.assertEqual(mapping["c02"], [(2000, 6000), (8000, 11000)])
            self.assertEqual(mapping["c03"], [(1500, 9000)])


@unittest.skipUnless(HAS_FFMPEG, "Requires ffmpeg and ffprobe on PATH")
class FFmpegIntegrationTests(unittest.TestCase):
    def test_missing_audio_stream_contract(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            video_only = root / "silent_video.mp4"
            sp.check_call(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=64x64:d=4:r=25",
                    "-c:v",
                    "mpeg4",
                    "-an",
                    str(video_only),
                ]
            )
            records, info, _ = analyze_clip(video_only, clip_id="noaudio", duration_ms=4000)
            self.assertFalse(info.has_audio)
            self.assertEqual(len(records), len(grid(4000)))
            out_csv = root / "outputs" / "audio" / "noaudio.csv"
            write_contract_csv(out_csv, records)
            parsed = read_branch(out_csv, "noaudio", grid(4000))
            self.assertTrue(all(s == 0.0 and q == 0.0 for s, q in parsed))

    def test_sine_mp4_end_to_end_contract(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            clip_path = root / "pilot_sine.mp4"
            sp.check_call(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=64x64:d=5:r=25",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=44100:duration=5",
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(clip_path),
                ]
            )
            records, info, _ = analyze_clip(clip_path, clip_id="pilot", duration_ms=5000)
            self.assertTrue(info.has_audio)
            self.assertEqual(info.sample_rate, 44100)
            out_csv = root / "outputs" / "audio" / "pilot.csv"
            write_contract_csv(out_csv, records)
            parsed = read_branch(out_csv, "pilot", grid(5000))
            self.assertEqual(len(parsed), 7)  # 0, 500, 1000, 1500, 2000, 2500, 3000 ms
            self.assertTrue(all(q > 0.0 for _, q in parsed))


@unittest.skipUnless(HAS_SKLEARN, "Requires scikit-learn (in modules/audio/requirements.txt)")
class LFCCGMMBaselineTests(unittest.TestCase):
    def test_lfcc_gmm_fake_higher_orientation_and_csv(self):
        sr = DEFAULT_SR_16K
        t = np.arange(sr * 3, dtype=np.float64) / sr
        rng = np.random.default_rng(7)
        # Distinct synthetic bonafide-like vs spoof-like signals
        bona_sig = (0.3 * np.sin(2.0 * np.pi * 300.0 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)
        spoof_sig = (0.3 * np.sin(2.0 * np.pi * 3500.0 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)

        X_bona = extract_active_lfcc(bona_sig, sr=sr)
        X_spoof = extract_active_lfcc(spoof_sig, sr=sr)
        self.assertEqual(X_bona.shape[1], 60)
        self.assertEqual(X_spoof.shape[1], 60)

        model = LFCCGMMBaseline(n_components=4, random_state=42).fit(X_bona, X_spoof)
        s_bona = model.score_frames(X_bona)
        s_spoof = model.score_frames(X_spoof)
        self.assertIsNotNone(s_bona)
        self.assertIsNotNone(s_spoof)
        # Per TASK.md: higher LLR means more fake
        self.assertGreater(s_spoof, s_bona)

        # Save/load round-trip + B3.csv contract check
        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            mpath = tmp / "gmm.json"
            model.save(mpath)
            reloaded = LFCCGMMBaseline.load(mpath)
            self.assertAlmostEqual(reloaded.score_frames(X_spoof), s_spoof, places=5)

            b3_csv = tmp / "B3.csv"
            write_baseline_csv(b3_csv, [("c001", "1", s_spoof, 1), ("c002", "1", None, 0)])
            with b3_csv.open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], BASELINE_HEADER)
            self.assertEqual(rows[1][0], "c001")
            self.assertEqual(rows[1][3], "1")
            self.assertEqual(rows[2], ["c002", "1", "", "0"])


if __name__ == "__main__":
    unittest.main()
