"""Diagnostic plotting utilities for the Audio Analysis module (Elif).

Generates multi-panel PNG figures (outside tracked git files) for pilot
inspection, report figures, and final presentation slides.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from modules.audio.features import DEFAULT_SR_16K, compute_mfcc


def plot_clip_diagnostics(
    clip_id: str,
    signal_16k: np.ndarray,
    records: Sequence[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Save a 4-panel diagnostic figure: Waveform, MFCC, Spectral, Score & Quality."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9.5), sharex=False)
    fig.suptitle(f"Audio Analysis Diagnostics — {clip_id}", fontsize=13, fontweight="bold")

    # 1. Waveform
    ax = axes[0]
    if signal_16k.size > 0:
        t = np.arange(signal_16k.size) / float(DEFAULT_SR_16K)
        step = max(1, signal_16k.size // 4000)
        ax.plot(t[::step], signal_16k[::step], linewidth=0.6, color="#1f77b4")
    ax.set_ylabel("Amplitude")
    ax.set_title("Mono Waveform (16 kHz)")
    ax.grid(True, alpha=0.3)

    # 2. MFCC heatmap
    ax = axes[1]
    if signal_16k.size > 400:
        mfcc, _, _ = compute_mfcc(signal_16k, sr=DEFAULT_SR_16K)
        dur_s = signal_16k.size / float(DEFAULT_SR_16K)
        im = ax.imshow(
            mfcc.T,
            origin="lower",
            aspect="auto",
            extent=[0.0, dur_s, 0, mfcc.shape[1]],
            cmap="viridis",
        )
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
    ax.set_ylabel("MFCC coeff")
    ax.set_title("MFCC (25 ms frame, 10 ms hop)")

    # Window centers in seconds
    centers_s = [r["start_ms"] / 1000.0 + 1.0 for r in records]
    sfm = [r["spectral_flatness_mean"] for r in records]
    hfer = [r["hf_energy_ratio_mean"] for r in records]
    scores = [r["score"] for r in records]
    qualities = [r["quality"] for r in records]

    # 3. Spectral Flatness & HF Energy Ratio
    ax = axes[2]
    ax.plot(centers_s, sfm, marker="o", markersize=3, label="Spectral Flatness", color="#ff7f0e")
    ax.plot(centers_s, hfer, marker="s", markersize=3, label="HF Energy Ratio", color="#2ca02c")
    ax.set_ylabel("Ratio")
    peak_spec = max([0.05] + list(sfm) + list(hfer))
    ax.set_ylim(-0.01, min(1.05, peak_spec * 1.18))
    ax.set_title("Window Spectral Features (2 s window, 0.5 s hop)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Score & Quality
    ax = axes[3]
    ax.plot(centers_s, scores, marker="o", markersize=3, label="Suspicion Score", color="#d62728")
    ax.plot(centers_s, qualities, marker="^", markersize=3, label="Quality", color="#9467bd")
    ax.set_xlabel("Window Center Time (s)")
    ax.set_ylabel("Value [0-1]")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Contract Output: Score & Quality")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
