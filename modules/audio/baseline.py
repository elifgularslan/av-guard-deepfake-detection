"""ASVspoof 2021 DF LFCC-GMM Literature Baseline (B3) — Elif (modules/audio).

Reference:
    ASVspoof 2021 Challenge DF Baseline (LFCC-GMM)
    https://github.com/asvspoof-challenge/2021/tree/main/DF

Key orientation note (per docs/CONTRACT.md and modules/audio/TASK.md):
    Official ASVspoof 2021 scores LLR = log P(X | bonafide) - log P(X | spoof)
    (higher = genuine). Here we invert the sign so that HIGHER = MORE FAKE:
        score(X) = mean_t [ log P(x_t | GMM_spoof) - log P(x_t | GMM_bonafide) ]

Output CSV format (outputs/baselines/B3.csv):
    clip_id,fold,score,available
    (If audio is missing or completely silent: score is empty, available=0.)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from modules.audio.features import (
    DEFAULT_SR_16K,
    EPS,
    SILENCE_DBFS_THRESHOLD,
    compute_lfcc,
    extract_pcm_mono,
    frame_signal,
)
from modules.audio.run import check_fold_leakage, load_audio_intervals


BASELINE_HEADER = ["clip_id", "fold", "score", "available"]
SUPPORTED_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".mp4", ".mkv", ".mov", ".avi", ".webm"}


def extract_active_lfcc(
    signal_16k: np.ndarray,
    sr: int = DEFAULT_SR_16K,
    silence_dbfs: float = SILENCE_DBFS_THRESHOLD,
) -> np.ndarray:
    """Extract 60-dim LFCC+Delta+Delta2 on active (non-silent) 20 ms / 10 ms frames."""
    if signal_16k.size == 0:
        return np.zeros((0, 60), dtype=np.float64)

    raw_frames = frame_signal(signal_16k, sr=sr, frame_ms=20.0, hop_ms=10.0, window_type="rect")
    frame_rms = np.sqrt(np.mean(raw_frames ** 2, axis=1))
    frame_dbfs = 20.0 * np.log10(frame_rms + EPS)
    active = frame_dbfs > silence_dbfs
    if not np.any(active):
        return np.zeros((0, 60), dtype=np.float64)

    lfcc_all = compute_lfcc(signal_16k, sr=sr, n_lfcc=20, n_filters=20, frame_ms=20.0, hop_ms=10.0)
    n = min(len(lfcc_all), len(active))
    return lfcc_all[:n][active[:n]]


def _diag_gmm_log_prob(X: np.ndarray, weights: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Evaluate per-frame log p(x_t | GMM) for a diagonal-covariance GMM in pure NumPy."""
    # X: (T, D), means: (K, D), variances: (K, D), weights: (K,)
    T, D = X.shape
    K = means.shape[0]
    var = np.maximum(variances, 1e-6)
    log_weights = np.log(np.maximum(weights, EPS))  # (K,)
    log_det = np.sum(np.log(2.0 * math.pi * var), axis=1)  # (K,)

    # Compute quadratic term without allocating (T, K, D) for large T
    log_prob = np.empty((T, K), dtype=np.float64)
    for k in range(K):
        diff = X - means[k]
        maha = np.sum((diff * diff) / var[k], axis=1)
        log_prob[:, k] = log_weights[k] - 0.5 * (log_det[k] + maha)

    max_lp = np.max(log_prob, axis=1, keepdims=True)
    return (max_lp[:, 0] + np.log(np.sum(np.exp(log_prob - max_lp), axis=1)))


class LFCCGMMBaseline:
    """Two-class diagonal-covariance GMM over 60-dim LFCC features."""

    def __init__(self, n_components: int = 64, max_iter: int = 100, random_state: int = 42):
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.bonafide_params: Optional[Dict[str, np.ndarray]] = None
        self.spoof_params: Optional[Dict[str, np.ndarray]] = None
        self.meta: Dict[str, Any] = {}

    def _fit_one(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        from sklearn.mixture import GaussianMixture

        if X.shape[0] < 2:
            raise ValueError("Need at least 2 active LFCC frames to fit GMM.")
        k = max(1, min(self.n_components, X.shape[0] // 5))
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            reg_covar=1e-4,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        gmm.fit(X)
        return {
            "weights": gmm.weights_.astype(np.float64),
            "means": gmm.means_.astype(np.float64),
            "variances": gmm.covariances_.astype(np.float64),
        }

    def fit(
        self,
        X_bonafide: np.ndarray,
        X_spoof: np.ndarray,
        meta: Optional[Dict[str, Any]] = None,
    ) -> "LFCCGMMBaseline":
        """Fit separate diagonal GMMs for bonafide (0) and spoof (1) frames."""
        self.bonafide_params = self._fit_one(X_bonafide)
        self.spoof_params = self._fit_one(X_spoof)
        self.meta = meta or {}
        return self

    def score_frames(self, X: np.ndarray) -> Optional[float]:
        """Return mean LLR = log P(X|spoof) - log P(X|bonafide) (higher = fake)."""
        if self.bonafide_params is None or self.spoof_params is None:
            raise RuntimeError("LFCCGMMBaseline model is not fitted.")
        if X.shape[0] == 0:
            return None
        lp_spoof = _diag_gmm_log_prob(
            X,
            self.spoof_params["weights"],
            self.spoof_params["means"],
            self.spoof_params["variances"],
        )
        lp_bona = _diag_gmm_log_prob(
            X,
            self.bonafide_params["weights"],
            self.bonafide_params["means"],
            self.bonafide_params["variances"],
        )
        return float(np.mean(lp_spoof - lp_bona))

    def score_file(self, media_path: Path | str) -> Tuple[Optional[float], int]:
        """Extract 16 kHz mono PCM from media_path and return (llr_score, available)."""
        sig_16k, sr, info = extract_pcm_mono(media_path, target_sr=DEFAULT_SR_16K)
        if not info.has_audio or sr <= 0 or sig_16k.size == 0:
            return None, 0
        lfcc = extract_active_lfcc(sig_16k, sr=DEFAULT_SR_16K)
        if lfcc.shape[0] == 0:
            return None, 0
        llr = self.score_frames(lfcc)
        return (llr, 1) if llr is not None else (None, 0)

    def save(self, path: Path) -> None:
        if self.bonafide_params is None or self.spoof_params is None:
            raise RuntimeError("Cannot save unfitted model.")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_components": self.n_components,
            "bonafide": {k: v.tolist() for k, v in self.bonafide_params.items()},
            "spoof": {k: v.tolist() for k, v in self.spoof_params.items()},
            "meta": self.meta,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "LFCCGMMBaseline":
        data = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(n_components=int(data.get("n_components", 64)))
        obj.bonafide_params = {k: np.asarray(v, dtype=np.float64) for k, v in data["bonafide"].items()}
        obj.spoof_params = {k: np.asarray(v, dtype=np.float64) for k, v in data["spoof"].items()}
        obj.meta = data.get("meta", {})
        return obj


def write_baseline_csv(path: Path, rows: Sequence[Tuple[str, str, Optional[float], int]]) -> None:
    """Write outputs/baselines/B3.csv with header clip_id,fold,score,available."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(BASELINE_HEADER)
        for clip_id, fold, score, avail in rows:
            if avail == 0 or score is None:
                writer.writerow([clip_id, fold, "", 0])
            else:
                writer.writerow([clip_id, fold, f"{score:.6f}", 1])


def _collect_dir_lfcc(directory: Path, max_frames: int = 200000) -> np.ndarray:
    chunks: List[np.ndarray] = []
    total = 0
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_AUDIO_EXTS:
            continue
        sig_16k, sr, info = extract_pcm_mono(path, target_sr=DEFAULT_SR_16K)
        if not info.has_audio or sr <= 0:
            continue
        lfcc = extract_active_lfcc(sig_16k, sr=DEFAULT_SR_16K)
        if lfcc.shape[0] > 0:
            chunks.append(lfcc)
            total += lfcc.shape[0]
            if total >= max_frames:
                break
    return np.vstack(chunks) if chunks else np.zeros((0, 60), dtype=np.float64)


def _extract_interval_lfcc(
    sig_16k: np.ndarray,
    intervals: Sequence[Tuple[int, int]],
    audio_offset_s: float = 0.0,
) -> np.ndarray:
    """Extract active LFCC frames only from verified synthetic audio intervals (ms)."""
    chunks: List[np.ndarray] = []
    for a_ms, b_ms in intervals:
        start_idx = max(0, int(round((a_ms / 1000.0 - audio_offset_s) * DEFAULT_SR_16K)))
        end_idx = min(sig_16k.size, int(round((b_ms / 1000.0 - audio_offset_s) * DEFAULT_SR_16K)))
        if end_idx - start_idx >= int(0.04 * DEFAULT_SR_16K):
            feats = extract_active_lfcc(sig_16k[start_idx:end_idx], sr=DEFAULT_SR_16K)
            if feats.shape[0] > 0:
                chunks.append(feats)
    return np.vstack(chunks) if chunks else np.zeros((0, 60), dtype=np.float64)


def run_cv_baseline(
    manifest_path: Path,
    dataset_root: Path,
    out_csv: Path,
    n_components: int = 64,
    external_model: Optional[Path] = None,
    intervals_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run LFCC-GMM baseline across folds in Ezgi's manifest.csv and save B3.csv."""
    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    leakage = check_fold_leakage(rows)
    if leakage:
        raise ValueError("Data leakage across folds:\n" + "\n".join(leakage))

    clip_intervals = load_audio_intervals(rows, intervals_csv=intervals_csv)

    output_rows: List[Tuple[str, str, Optional[float], int]] = []
    y_true: List[int] = []
    y_score: List[float] = []

    if external_model is not None:
        model = LFCCGMMBaseline.load(external_model)
        for r in rows:
            cid = r["clip_id"].strip()
            fold = (r.get("fold") or "").strip()
            rel = r["relative_path"].strip()
            score, avail = model.score_file(dataset_root / rel)
            output_rows.append((cid, fold, score, avail))
            lbl = (r.get("audio_fake") or "").strip()
            if avail == 1 and score is not None and lbl in {"0", "1"}:
                y_true.append(int(lbl))
                y_score.append(score)
    else:
        labeled = [r for r in rows if (r.get("audio_fake") or "").strip() in {"0", "1"}]
        classes = {int(r["audio_fake"]) for r in labeled}
        if classes != {0, 1}:
            raise ValueError(
                f"Cannot train in-domain LFCC-GMM: audio_fake contains only {sorted(classes)}. "
                "Report missing synthetic audio labels to the team or pass --model trained on ASVspoof 2021 DF."
            )

        # Pre-extract active LFCC per clip (full clip for test, verified intervals for spoof training)
        lfcc_cache: Dict[str, np.ndarray] = {}
        lfcc_train_spoof_cache: Dict[str, np.ndarray] = {}
        for r in rows:
            cid = r["clip_id"].strip()
            rel = r["relative_path"].strip()
            sig_16k, sr, info = extract_pcm_mono(dataset_root / rel, target_sr=DEFAULT_SR_16K)
            full_feats = extract_active_lfcc(sig_16k, sr=DEFAULT_SR_16K) if (info.has_audio and sr > 0) else np.zeros((0, 60))
            lfcc_cache[cid] = full_feats
            ivs = clip_intervals.get(cid)
            if ivs and info.has_audio and sr > 0:
                lfcc_train_spoof_cache[cid] = _extract_interval_lfcc(sig_16k, ivs, info.audio_offset_s)
            else:
                lfcc_train_spoof_cache[cid] = full_feats

        folds = sorted({r["fold"].strip() for r in rows if (r.get("fold") or "").strip()})
        for fold in folds:
            tr_bona = [
                lfcc_cache[r["clip_id"].strip()]
                for r in labeled
                if r["fold"].strip() != fold and int(r["audio_fake"]) == 0 and lfcc_cache[r["clip_id"].strip()].shape[0] > 0
            ]
            tr_spoof = [
                lfcc_train_spoof_cache[r["clip_id"].strip()]
                for r in labeled
                if r["fold"].strip() != fold and int(r["audio_fake"]) == 1 and lfcc_train_spoof_cache[r["clip_id"].strip()].shape[0] > 0
            ]
            test_rows = [r for r in rows if (r.get("fold") or "").strip() == fold]
            if not tr_bona or not tr_spoof:
                for r in test_rows:
                    output_rows.append((r["clip_id"].strip(), fold, None, 0))
                continue

            model = LFCCGMMBaseline(n_components=n_components)
            model.fit(np.vstack(tr_bona), np.vstack(tr_spoof), meta={"fold": fold})

            for r in test_rows:
                cid = r["clip_id"].strip()
                feats = lfcc_cache[cid]
                if feats.shape[0] == 0:
                    output_rows.append((cid, fold, None, 0))
                    continue
                score = model.score_frames(feats)
                output_rows.append((cid, fold, score, 1 if score is not None else 0))
                lbl = (r.get("audio_fake") or "").strip()
                if score is not None and lbl in {"0", "1"}:
                    y_true.append(int(lbl))
                    y_score.append(score)

    write_baseline_csv(out_csv, output_rows)
    n_avail = sum(1 for _, _, _, a in output_rows if a == 1)
    summary: Dict[str, Any] = {
        "output_csv": str(out_csv),
        "n_clips": len(output_rows),
        "n_available": n_avail,
        "coverage": round(n_avail / max(1, len(output_rows)), 4),
    }
    if len(set(y_true)) == 2:
        from sklearn.metrics import roc_auc_score

        summary["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
    print("LFCC-GMM (B3) summary:", json.dumps(summary, indent=2))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ASVspoof 2021 DF LFCC-GMM Baseline (B3)")
    p.add_argument("--manifest", type=Path, default=None, help="Ezgi's manifest.csv")
    p.add_argument("--intervals-csv", type=Path, default=None, help="Optional CSV with verified partial audio intervals (clip_id,audio_start_ms,audio_end_ms)")
    p.add_argument("--dataset-root", type=Path, default=Path("data"), help="Dataset root directory")
    p.add_argument("--out", type=Path, default=Path("outputs/baselines/B3.csv"), help="Output B3 CSV path")
    p.add_argument("--n-components", type=int, default=64, help="GMM components (512 for full ASVspoof DF)")
    p.add_argument("--model", type=Path, default=None, help="Pre-trained LFCC-GMM JSON model")
    p.add_argument("--train-bonafide-dir", type=Path, default=None, help="External bonafide audio directory")
    p.add_argument("--train-spoof-dir", type=Path, default=None, help="External spoof audio directory")
    p.add_argument("--save-model", type=Path, default=None, help="Where to save externally trained model JSON")
    p.add_argument("--input", type=Path, default=None, help="Single clip to score with --model")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.train_bonafide_dir and args.train_spoof_dir:
        X_bona = _collect_dir_lfcc(args.train_bonafide_dir)
        X_spoof = _collect_dir_lfcc(args.train_spoof_dir)
        model = LFCCGMMBaseline(n_components=args.n_components)
        model.fit(
            X_bona,
            X_spoof,
            meta={
                "source": "external",
                "bonafide_frames": int(X_bona.shape[0]),
                "spoof_frames": int(X_spoof.shape[0]),
            },
        )
        save_to = args.save_model or Path("weights/lfcc_gmm_external.json")
        model.save(save_to)
        print(f"Saved external LFCC-GMM model to {save_to}")
        return 0

    if args.input and args.model:
        model = LFCCGMMBaseline.load(args.model)
        score, avail = model.score_file(args.input)
        print(f"[B3 LFCC-GMM] file={args.input} | available={avail} | llr_fake_high={score}")
        return 0

    if args.manifest:
        run_cv_baseline(
            manifest_path=args.manifest,
            dataset_root=args.dataset_root,
            out_csv=args.out,
            n_components=args.n_components,
            external_model=args.model,
            intervals_csv=args.intervals_csv,
        )
        return 0

    raise SystemExit("Provide --manifest, or (--train-bonafide-dir & --train-spoof-dir), or (--input & --model).")


if __name__ == "__main__":
    raise SystemExit(main())
