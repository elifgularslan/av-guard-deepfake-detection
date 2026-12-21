"""Core audio extraction, alignment, MFCC/LFCC, and spectral feature routines.

Pure NumPy + FFmpeg/FFprobe implementation so core extraction and unit tests
run cleanly in minimal CI environments without heavy dependencies.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess as sp
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


EPS = 1e-10
DEFAULT_SR_16K = 16000
SILENCE_DBFS_THRESHOLD = -52.0
MIN_ACTIVE_FRAME_RATIO = 0.15


@dataclass
class AudioStreamInfo:
    """Metadata for a media file's audio stream relative to its video timeline."""

    has_audio: bool
    sample_rate: int = 0
    channels: int = 0
    codec_name: str = ""
    video_start_s: float = 0.0
    audio_start_s: float = 0.0
    audio_offset_s: float = 0.0  # audio_start_s - video_start_s (t=0 is first video frame)
    duration_s: float = 0.0


def find_binary(name: str) -> Optional[str]:
    """Locate ffmpeg/ffprobe on PATH."""
    return shutil.which(name)


def probe_audio_stream(media_path: Path | str) -> AudioStreamInfo:
    """Inspect video/audio streams using ffprobe while preserving start offset.

    Per docs/CONTRACT.md:
    - First video frame defines t = 0.
    - Audio start offset relative to first video frame is preserved.
    - If there is no video stream (audio-only input), video_start_s defaults to 0.0.
    """
    ffprobe = find_binary("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe not found on PATH. Please install FFmpeg.")

    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(media_path),
    ]
    raw = sp.check_output(cmd)
    payload = json.loads(raw)
    streams = payload.get("streams", [])
    fmt = payload.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    v_start = float(video_stream.get("start_time") or 0.0) if video_stream else 0.0
    if audio_stream is None:
        dur = float(fmt.get("duration") or (video_stream.get("duration") if video_stream else 0.0) or 0.0)
        return AudioStreamInfo(
            has_audio=False,
            video_start_s=v_start,
            duration_s=dur,
        )

    a_start = float(audio_stream.get("start_time") or 0.0)
    sr = int(audio_stream.get("sample_rate") or 0)
    channels = int(audio_stream.get("channels") or 1)
    codec = str(audio_stream.get("codec_name") or "")
    dur = float(audio_stream.get("duration") or fmt.get("duration") or 0.0)
    offset = a_start - v_start if video_stream else 0.0

    return AudioStreamInfo(
        has_audio=True,
        sample_rate=sr,
        channels=channels,
        codec_name=codec,
        video_start_s=v_start,
        audio_start_s=a_start,
        audio_offset_s=offset,
        duration_s=dur,
    )


def extract_pcm_mono(
    media_path: Path | str,
    target_sr: Optional[int] = None,
) -> Tuple[np.ndarray, int, AudioStreamInfo]:
    """Decode mono float32 PCM via FFmpeg.

    If target_sr is None, keeps the native sample rate of the source audio stream.
    """
    info = probe_audio_stream(media_path)
    if not info.has_audio or info.sample_rate <= 0:
        return np.zeros(0, dtype=np.float32), 0, info

    ffmpeg = find_binary("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Please install FFmpeg.")

    out_sr = int(target_sr) if target_sr is not None else info.sample_rate
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(media_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(out_sr),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-",
    ]
    raw = sp.check_output(cmd)
    samples = np.frombuffer(raw, dtype=np.float32).copy()
    return samples, out_sr, info


def slice_window(
    signal: np.ndarray,
    sr: int,
    start_ms: int,
    window_ms: int = 2000,
    audio_offset_s: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Extract a window aligned to the shared video timeline (t=0 = first video frame).

    Audio sample index i corresponds to video time: t = audio_offset_s + i / sr.
    Returns (window_samples, coverage_ratio) where window_samples has exact length
    round(window_ms * sr / 1000), zero-padded outside available audio bounds.
    """
    target_len = int(round(window_ms * sr / 1000.0))
    if target_len <= 0 or sr <= 0 or signal.size == 0:
        return np.zeros(max(0, target_len), dtype=np.float32), 0.0

    win_start_s = start_ms / 1000.0
    # Relative time inside the decoded audio buffer
    rel_start_s = win_start_s - audio_offset_s
    idx_start = int(round(rel_start_s * sr))
    idx_end = idx_start + target_len

    out = np.zeros(target_len, dtype=np.float32)
    src_start = max(0, idx_start)
    src_end = min(signal.size, idx_end)
    if src_end <= src_start:
        return out, 0.0

    dst_start = src_start - idx_start
    dst_end = dst_start + (src_end - src_start)
    out[dst_start:dst_end] = signal[src_start:src_end]
    coverage = float(src_end - src_start) / float(target_len)
    return out, coverage


def pre_emphasis_filter(signal: np.ndarray, coef: float = 0.97) -> np.ndarray:
    """Apply first-order pre-emphasis: y[n] = x[n] - coef * x[n - 1]."""
    if signal.size == 0:
        return signal.astype(np.float64, copy=True)
    x = signal.astype(np.float64, copy=False)
    out = np.empty_like(x)
    out[0] = x[0]
    if x.size > 1:
        out[1:] = x[1:] - coef * x[:-1]
    return out


def frame_signal(
    signal: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    window_type: str = "hamming",
) -> np.ndarray:
    """Split 1D signal into overlapping windowed frames of shape (num_frames, frame_len)."""
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))

    x = signal.astype(np.float64, copy=False)
    if x.size < frame_len:
        padded = np.zeros(frame_len, dtype=np.float64)
        padded[: x.size] = x
        x = padded

    num_frames = 1 + (x.size - frame_len) // hop_len
    strides = (x.strides[0] * hop_len, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(num_frames, frame_len), strides=strides
    ).copy()

    if window_type == "hamming":
        win = np.hamming(frame_len)
    elif window_type == "hann":
        win = np.hanning(frame_len)
    else:
        win = np.ones(frame_len, dtype=np.float64)

    return frames * win[None, :]


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def power_spectrum(frames: np.ndarray, n_fft: Optional[int] = None) -> np.ndarray:
    """Compute one-sided power spectrum |FFT(frame)|^2 / n_fft."""
    if n_fft is None:
        n_fft = max(512, _next_pow2(frames.shape[1]))
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    return (spec.real ** 2 + spec.imag ** 2) / float(n_fft)


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = 40,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Build triangular Mel filterbank of shape (n_mels, n_fft // 2 + 1)."""
    if fmax is None:
        fmax = sr / 2.0
    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / float(sr)).astype(int)
    n_bins = n_fft // 2 + 1
    bins = np.clip(bins, 0, n_bins - 1)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center == left:
            center = min(n_bins - 1, left + 1)
        if right == center:
            right = min(n_bins - 1, center + 1)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / float(max(1, center - left))
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / float(max(1, right - center))
    return fb


def linear_filterbank(
    sr: int,
    n_fft: int,
    n_filters: int = 20,
    fmin: float = 0.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Build linearly-spaced triangular filterbank for LFCC (ASVspoof 2021 DF)."""
    if fmax is None:
        fmax = sr / 2.0
    hz_pts = np.linspace(fmin, fmax, n_filters + 2)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    fb = np.zeros((n_filters, freqs.size), dtype=np.float64)
    for m in range(1, n_filters + 1):
        left, center, right = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        up = (freqs - left) / max(EPS, center - left)
        down = (right - freqs) / max(EPS, right - center)
        fb[m - 1] = np.maximum(0.0, np.minimum(up, down))
    return fb


def dct_type2_ortho(x: np.ndarray, n_coeffs: int) -> np.ndarray:
    """Orthonormal Type-II DCT along the last axis (pure NumPy)."""
    n_in = x.shape[-1]
    k = np.arange(n_coeffs, dtype=np.float64)[:, None]
    n = np.arange(n_in, dtype=np.float64)[None, :]
    basis = np.cos(math.pi * k * (2.0 * n + 1.0) / (2.0 * n_in))
    basis[0, :] *= math.sqrt(1.0 / n_in)
    if n_coeffs > 1:
        basis[1:, :] *= math.sqrt(2.0 / n_in)
    return x @ basis.T


def compute_deltas(feats: np.ndarray, width: int = 2) -> np.ndarray:
    """Compute regression delta features along time axis (axis 0)."""
    if feats.shape[0] == 0:
        return np.zeros_like(feats)
    if feats.shape[0] == 1:
        return np.zeros_like(feats)
    padded = np.pad(feats, ((width, width), (0, 0)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    deltas = np.zeros_like(feats, dtype=np.float64)
    for n in range(1, width + 1):
        deltas += n * (padded[width + n : width + n + feats.shape[0]] - padded[width - n : width - n + feats.shape[0]])
    return deltas / denom


def compute_mfcc(
    signal_16k: np.ndarray,
    sr: int = DEFAULT_SR_16K,
    n_mfcc: int = 20,
    n_mels: int = 40,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    n_fft: int = 512,
    pre_emphasis: float = 0.97,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 25 ms / 10 ms MFCC, Delta, and Delta-Delta on 16 kHz audio."""
    emph = pre_emphasis_filter(signal_16k, coef=pre_emphasis)
    frames = frame_signal(emph, sr=sr, frame_ms=frame_ms, hop_ms=hop_ms, window_type="hamming")
    pow_spec = power_spectrum(frames, n_fft=n_fft)
    fb = mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=0.0, fmax=sr / 2.0)
    mel_energies = np.maximum(pow_spec @ fb.T, EPS)
    log_mel = np.log(mel_energies)
    mfcc = dct_type2_ortho(log_mel, n_coeffs=n_mfcc)
    delta = compute_deltas(mfcc, width=2)
    delta2 = compute_deltas(delta, width=2)
    return mfcc, delta, delta2


def compute_lfcc(
    signal_16k: np.ndarray,
    sr: int = DEFAULT_SR_16K,
    n_lfcc: int = 20,
    n_filters: int = 20,
    frame_ms: float = 20.0,
    hop_ms: float = 10.0,
    n_fft: int = 512,
    pre_emphasis: float = 0.97,
) -> np.ndarray:
    """Compute ASVspoof 2021 DF LFCC + Delta + Delta-Delta (shape: T x 60)."""
    emph = pre_emphasis_filter(signal_16k, coef=pre_emphasis)
    frames = frame_signal(emph, sr=sr, frame_ms=frame_ms, hop_ms=hop_ms, window_type="hamming")
    pow_spec = power_spectrum(frames, n_fft=n_fft)
    fb = linear_filterbank(sr=sr, n_fft=n_fft, n_filters=n_filters, fmin=0.0, fmax=sr / 2.0)
    lin_energies = np.maximum(pow_spec @ fb.T, EPS)
    log_lin = np.log(lin_energies)
    lfcc = dct_type2_ortho(log_lin, n_coeffs=n_lfcc)
    delta = compute_deltas(lfcc, width=2)
    delta2 = compute_deltas(delta, width=2)
    return np.hstack([lfcc, delta, delta2])


def compute_spectral_metrics(
    signal_native: np.ndarray,
    sr_native: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    silence_dbfs: float = SILENCE_DBFS_THRESHOLD,
    min_active_ratio: float = MIN_ACTIVE_FRAME_RATIO,
) -> Dict[str, float | bool]:
    """Compute spectral flatness, usable-band HF energy ratio, and silence stats.

    Computed on native-rate audio so Nyquist f_Nyq = sr_native / 2 is respected.
    Usable band: [50 Hz, 0.95 * f_Nyq].
    High-frequency band: [min(4000 Hz, 0.5 * f_Nyq), 0.95 * f_Nyq].
    """
    if signal_native.size == 0 or sr_native <= 0:
        return {
            "is_silent": True,
            "rms_dbfs": -120.0,
            "active_frame_ratio": 0.0,
            "clipping_ratio": 0.0,
            "spectral_flatness_mean": 0.0,
            "spectral_flatness_std": 0.0,
            "hf_energy_ratio_mean": 0.0,
            "hf_energy_ratio_std": 0.0,
            "rolloff95_norm_mean": 0.0,
            "rolloff95_norm_std": 0.0,
            "rms_dbfs_std": 0.0,
            "nyquist_hz": 0.0,
            "hf_split_hz": 0.0,
        }

    x = signal_native.astype(np.float64, copy=False)
    win_rms = float(np.sqrt(np.mean(x ** 2)))
    win_dbfs = float(20.0 * np.log10(win_rms + EPS))
    clipping_ratio = float(np.mean(np.abs(x) >= 0.99))

    frames = frame_signal(x, sr=sr_native, frame_ms=frame_ms, hop_ms=hop_ms, window_type="hann")
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    frame_dbfs = 20.0 * np.log10(frame_rms + EPS)
    active_mask = frame_dbfs > silence_dbfs
    active_ratio = float(np.mean(active_mask))
    is_silent = bool((win_dbfs <= silence_dbfs) or (active_ratio < min_active_ratio))

    n_fft = max(512, _next_pow2(frames.shape[1]))
    pow_spec = power_spectrum(frames, n_fft=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr_native))

    nyquist = sr_native / 2.0
    # Common speech band capped at 8 kHz (or 0.95 * Nyquist for lower sample rates)
    # so AAC/MP3 high-frequency cutoffs above 15-16 kHz do not collapse SFM to 0.
    usable_top = min(8000.0, 0.95 * nyquist)
    hf_split = min(4000.0, 0.5 * usable_top)

    usable_mask = (freqs >= 50.0) & (freqs <= usable_top)
    hf_mask = (freqs >= hf_split) & (freqs <= usable_top)

    # Use active frames when available; otherwise all frames (still flagged silent)
    sel_spec = pow_spec[active_mask] if np.any(active_mask) else pow_spec
    sel_dbfs = frame_dbfs[active_mask] if np.any(active_mask) else frame_dbfs

    usable_spec = np.maximum(sel_spec[:, usable_mask], EPS)
    geo_mean = np.exp(np.mean(np.log(usable_spec), axis=1))
    arith_mean = np.mean(usable_spec, axis=1)
    sfm = np.clip(geo_mean / np.maximum(arith_mean, EPS), 0.0, 1.0)

    total_usable_energy = np.sum(sel_spec[:, usable_mask], axis=1)
    hf_energy = np.sum(sel_spec[:, hf_mask], axis=1)
    hf_ratio = np.clip(hf_energy / np.maximum(total_usable_energy, EPS), 0.0, 1.0)

    # 95% spectral roll-off relative to the analyzed band ceiling
    cumsum_e = np.cumsum(sel_spec[:, usable_mask], axis=1)
    usable_freqs = freqs[usable_mask]
    thresh = 0.95 * cumsum_e[:, -1:]
    rolloff_idx = np.argmax(cumsum_e >= thresh, axis=1)
    rolloff_norm = usable_freqs[rolloff_idx] / max(EPS, usable_top)

    return {
        "is_silent": is_silent,
        "rms_dbfs": win_dbfs,
        "active_frame_ratio": active_ratio,
        "clipping_ratio": clipping_ratio,
        "spectral_flatness_mean": float(np.mean(sfm)),
        "spectral_flatness_std": float(np.std(sfm)),
        "hf_energy_ratio_mean": float(np.mean(hf_ratio)),
        "hf_energy_ratio_std": float(np.std(hf_ratio)),
        "rolloff95_norm_mean": float(np.mean(rolloff_norm)),
        "rolloff95_norm_std": float(np.std(rolloff_norm)),
        "rms_dbfs_std": float(np.std(sel_dbfs)),
        "nyquist_hz": float(nyquist),
        "hf_split_hz": float(hf_split),
    }


def compute_window_quality(
    spectral_stats: Dict[str, float | bool],
    sr_native: int,
    coverage_ratio: float,
) -> float:
    """Label-free measurement quality in [0, 1]. Zero for silence or missing audio."""
    if spectral_stats["is_silent"] or sr_native <= 0 or coverage_ratio < 0.5:
        return 0.0

    active_ratio = float(spectral_stats["active_frame_ratio"])
    rms_dbfs = float(spectral_stats["rms_dbfs"])
    clipping_ratio = float(spectral_stats["clipping_ratio"])

    q_speech = float(np.clip((active_ratio - MIN_ACTIVE_FRAME_RATIO) / 0.55, 0.15, 1.0))
    q_level = float(np.clip((rms_dbfs - SILENCE_DBFS_THRESHOLD) / 25.0, 0.15, 1.0))
    q_clip = float(np.clip(1.0 - 5.0 * clipping_ratio, 0.2, 1.0))
    q_bw = float(np.clip(sr_native / 16000.0, 0.25, 1.0))
    q_cov = float(np.clip(coverage_ratio, 0.0, 1.0))

    q = q_speech * q_level * q_clip * q_bw * q_cov
    return round(float(np.clip(q, 0.0, 1.0)), 4)


def extract_window_features(
    seg_16k: np.ndarray,
    seg_native: np.ndarray,
    sr_native: int,
    coverage_ratio: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, float | bool], float]:
    """Extract 128-dim window feature vector, spectral summary dict, and quality."""
    spectral = compute_spectral_metrics(seg_native, sr_native)
    quality = compute_window_quality(spectral, sr_native, coverage_ratio)

    if quality == 0.0 or seg_16k.size == 0:
        return np.zeros(128, dtype=np.float64), spectral, 0.0

    mfcc, delta, delta2 = compute_mfcc(seg_16k, sr=DEFAULT_SR_16K)
    # Summary statistics across frames: mean & std for MFCC (20), delta (20), delta2 (20) -> 120 dims
    cepstral_stats = np.concatenate(
        [
            np.mean(mfcc, axis=0),
            np.std(mfcc, axis=0),
            np.mean(delta, axis=0),
            np.std(delta, axis=0),
            np.mean(delta2, axis=0),
            np.std(delta2, axis=0),
        ]
    )
    spectral_vec = np.array(
        [
            float(spectral["spectral_flatness_mean"]),
            float(spectral["spectral_flatness_std"]),
            float(spectral["hf_energy_ratio_mean"]),
            float(spectral["hf_energy_ratio_std"]),
            float(spectral["rolloff95_norm_mean"]),
            float(spectral["rolloff95_norm_std"]),
            float(spectral["rms_dbfs"]),
            float(spectral["rms_dbfs_std"]),
        ],
        dtype=np.float64,
    )
    feat = np.concatenate([cepstral_stats, spectral_vec])
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat, spectral, quality


def feature_names(n_mfcc: int = 20) -> list[str]:
    """Return ordered names of the 128 window features."""
    names: list[str] = []
    for prefix in ("mfcc", "delta", "delta2"):
        for stat in ("mean", "std"):
            for i in range(n_mfcc):
                names.append(f"{prefix}_{i:02d}_{stat}")
    names.extend(
        [
            "spectral_flatness_mean",
            "spectral_flatness_std",
            "hf_energy_ratio_mean",
            "hf_energy_ratio_std",
            "rolloff95_norm_mean",
            "rolloff95_norm_std",
            "rms_dbfs",
            "rms_dbfs_std",
        ]
    )
    return names
