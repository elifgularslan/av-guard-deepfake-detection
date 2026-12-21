"""Audio analysis branch CLI & training/inference pipeline (Elif - modules/audio).

Usage (pilot / single clip):
    python -m modules.audio.run --input data/pilot.mp4 --clip pilot --duration-ms 15000

Usage (with trained fold model):
    python -m modules.audio.run --input data/c001.mp4 --clip c001 --duration-ms 15000 --model weights/audio_fold_1.json --output-root outputs/fold_1

Usage (group-CV training & evaluation from Ezgi's manifest.csv):
    python -m modules.audio.run --train-manifest data/manifest.csv --dataset-root data --output-root outputs
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contract import HEADER, grid
from modules.audio.features import (
    DEFAULT_SR_16K,
    AudioStreamInfo,
    extract_pcm_mono,
    extract_window_features,
    feature_names,
    slice_window,
)


WINDOW_MS = 2000


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def load_linear_model(path: Path) -> Dict[str, Any]:
    """Load a StandardScaler + L2 LogisticRegression model saved as JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "mean": np.asarray(data["mean"], dtype=np.float64),
        "scale": np.asarray(data["scale"], dtype=np.float64),
        "coef": np.asarray(data["coef"], dtype=np.float64),
        "intercept": float(data["intercept"]),
        "threshold": float(data.get("threshold", 0.5)),
        "meta": data.get("meta", {}),
    }


def save_linear_model(
    path: Path,
    mean: np.ndarray,
    scale: np.ndarray,
    coef: np.ndarray,
    intercept: float,
    threshold: float = 0.5,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a StandardScaler + L2 LogisticRegression model as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mean": np.asarray(mean, dtype=np.float64).tolist(),
        "scale": np.asarray(scale, dtype=np.float64).tolist(),
        "coef": np.asarray(coef, dtype=np.float64).tolist(),
        "intercept": float(intercept),
        "threshold": float(threshold),
        "meta": meta or {},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def predict_window_score(
    feat: np.ndarray,
    spectral: Dict[str, Any],
    quality: float,
    model: Optional[Dict[str, Any]] = None,
) -> float:
    """Compute window manipulation suspicion score in [0, 1].

    Strictly returns 0.0 whenever quality == 0.0 (contract.py requirement).
    When a trained L2 Logistic Regression model is provided, computes the
    logistic score (no separate calibration). Otherwise computes a documented uncalibrated
    pilot heuristic from spectral flatness and HF energy ratio so the pipeline
    can be verified end-to-end before labeled training folds arrive.
    """
    if quality <= 0.0:
        return 0.0

    if model is not None:
        scale = np.where(model["scale"] > 1e-12, model["scale"], 1.0)
        z = (feat - model["mean"]) / scale
        logit = float(np.dot(z, model["coef"]) + model["intercept"])
        return round(float(np.clip(_sigmoid(logit), 0.0, 1.0)), 4)

    # Uncalibrated pilot heuristic (NOT a trained classifier):
    # Neural vocoders / heavy re-encoding often alter spectral flatness and
    # attenuate or distort high-frequency energy relative to typical speech.
    sfm = float(spectral["spectral_flatness_mean"])
    hf_ratio = float(spectral["hf_energy_ratio_mean"])
    # Natural speech typically has moderate SFM (~0.02-0.15) and non-zero HF energy.
    sfm_term = min(1.0, abs(sfm - 0.08) / 0.25)
    hf_term = 1.0 - min(1.0, hf_ratio / 0.15)
    raw = 0.5 * sfm_term + 0.5 * hf_term
    return round(float(np.clip(raw, 0.0, 1.0)), 4)


def analyze_clip(
    media_path: Path | str,
    clip_id: str,
    duration_ms: Optional[int] = None,
    model: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], AudioStreamInfo, np.ndarray]:
    """Extract audio, align to video timeline, and score all 2 s windows."""
    sig_native, sr_native, info = extract_pcm_mono(media_path, target_sr=None)
    if info.has_audio and sr_native > 0:
        if sr_native == DEFAULT_SR_16K:
            sig_16k = sig_native
        else:
            sig_16k, _, _ = extract_pcm_mono(media_path, target_sr=DEFAULT_SR_16K)
    else:
        sig_16k = np.zeros(0, dtype=np.float32)

    if duration_ms is None:
        duration_ms = int(math.floor(info.duration_s * 1000.0))

    starts = list(grid(duration_ms))
    records: List[Dict[str, Any]] = []
    feats_list: List[np.ndarray] = []

    for start_ms in starts:
        if not info.has_audio or sr_native <= 0:
            feat = np.zeros(128, dtype=np.float64)
            spectral: Dict[str, Any] = {
                "is_silent": True,
                "rms_dbfs": -120.0,
                "active_frame_ratio": 0.0,
                "spectral_flatness_mean": 0.0,
                "hf_energy_ratio_mean": 0.0,
                "nyquist_hz": 0.0,
                "hf_split_hz": 0.0,
            }
            quality = 0.0
            score = 0.0
        else:
            seg_native, cov_native = slice_window(
                sig_native, sr_native, start_ms, WINDOW_MS, info.audio_offset_s
            )
            seg_16k, cov_16k = slice_window(
                sig_16k, DEFAULT_SR_16K, start_ms, WINDOW_MS, info.audio_offset_s
            )
            coverage = min(cov_native, cov_16k)
            feat, spectral, quality = extract_window_features(
                seg_16k, seg_native, sr_native, coverage_ratio=coverage
            )
            score = predict_window_score(feat, spectral, quality, model=model)

        feats_list.append(feat)
        records.append(
            {
                "clip_id": clip_id,
                "start_ms": start_ms,
                "score": score,
                "quality": quality,
                "is_silent": bool(spectral["is_silent"]),
                "rms_dbfs": float(spectral["rms_dbfs"]),
                "active_frame_ratio": float(spectral["active_frame_ratio"]),
                "spectral_flatness_mean": float(spectral["spectral_flatness_mean"]),
                "hf_energy_ratio_mean": float(spectral["hf_energy_ratio_mean"]),
            }
        )

    feat_matrix = np.vstack(feats_list) if feats_list else np.zeros((0, 128), dtype=np.float64)
    return records, info, feat_matrix


def write_contract_csv(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    """Write branch predictions in exact docs/CONTRACT.md format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for rec in records:
            q = float(rec["quality"])
            s = 0.0 if q == 0.0 else float(rec["score"])
            if q == 0.0:
                writer.writerow([rec["clip_id"], int(rec["start_ms"]), 0, 0])
            else:
                writer.writerow([rec["clip_id"], int(rec["start_ms"]), f"{s:.4f}", f"{q:.4f}"])


def write_features_csv(
    path: Path,
    records: Sequence[Dict[str, Any]],
    feat_matrix: np.ndarray,
) -> None:
    """Write detailed per-window features outside outputs/audio/ for analysis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fnames = feature_names()
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "start_ms", "quality", "is_silent"] + fnames)
        for rec, vec in zip(records, feat_matrix):
            writer.writerow(
                [rec["clip_id"], int(rec["start_ms"]), f"{rec['quality']:.4f}", int(rec["is_silent"])]
                + [f"{v:.6f}" for v in vec]
            )


def check_fold_leakage(rows: Sequence[Dict[str, str]]) -> List[str]:
    """Validate split keys and prevent cache/output collisions."""
    issues: List[str] = []
    ids = set()
    for i, row in enumerate(rows, start=2):
        for field in ("clip_id", "fold", "group_id"):
            if not (row.get(field) or "").strip():
                issues.append(f"Row {i}: missing {field}")
        cid = (row.get("clip_id") or "").strip().casefold()
        if cid in ids:
            issues.append(f"Row {i}: duplicate clip_id {cid}")
        ids.add(cid)
        if (row.get("audio_fake") or "").strip() not in {"", "0", "1"}:
            issues.append(f"Row {i}: invalid audio_fake")
    for key in ("group_id", "source_id", "relative_path", "person_id", "audio_source_id"):
        seen: Dict[str, set[str]] = {}
        for r in rows:
            val = (r.get(key) or "").strip()
            if key == "relative_path":
                val = val.replace(chr(92), "/").casefold()
            fold = (r.get("fold") or "").strip()
            if val and fold:
                seen.setdefault(val, set()).add(fold)
        leaked = {k: sorted(v) for k, v in seen.items() if len(v) > 1}
        if leaked:
            issues.append(f"Leakage detected in {key}: {leaked}")
    return issues


def train_and_evaluate_manifest(
    manifest_path: Path,
    dataset_root: Path,
    output_root: Path,
    weights_dir: Path,
) -> Dict[str, Any]:
    """Train StandardScaler + L2 LogisticRegression per fold and write test CSVs."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    with manifest_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    leakage = check_fold_leakage(rows)
    if leakage:
        raise ValueError("Data leakage across folds:\n" + "\n".join(leakage))

    labeled_rows = [r for r in rows if (r.get("audio_fake") or "").strip() in {"0", "1"}]
    labels_set = {int(r["audio_fake"]) for r in labeled_rows}
    if labels_set != {0, 1}:
        raise ValueError(
            f"manifest.csv audio_fake labels must contain both 0 and 1; found {sorted(labels_set)}. "
            "Report missing synthetic audio labels to the team."
        )

    # Extract window features once per clip (label-free!)
    clip_cache: Dict[str, Tuple[List[Dict[str, Any]], np.ndarray]] = {}
    for r in rows:
        cid = r["clip_id"].strip()
        rel = r["relative_path"].strip()
        dur = int(r["duration_ms"])
        records, _, feats = analyze_clip(dataset_root / rel, cid, duration_ms=dur, model=None)
        clip_cache[cid] = (records, feats)

    folds = sorted({r["fold"].strip() for r in rows if r.get("fold", "").strip()})
    y_true_vid: List[int] = []
    y_score_vid: List[float] = []
    y_pred_vid: List[int] = []
    decided = 0

    for fold in folds:
        train_rows = [r for r in labeled_rows if r["fold"].strip() != fold]
        test_rows = [r for r in rows if r["fold"].strip() == fold]

        X_tr_list, y_tr_list = [], []
        for r in train_rows:
            cid = r["clip_id"].strip()
            lbl = int(r["audio_fake"])
            recs, feats = clip_cache[cid]
            for rec, vec in zip(recs, feats):
                if rec["quality"] > 0.0:
                    X_tr_list.append(vec)
                    y_tr_list.append(lbl)

        X_tr = np.asarray(X_tr_list, dtype=np.float64)
        y_tr = np.asarray(y_tr_list, dtype=int)
        if len(np.unique(y_tr)) < 2:
            print(f"[WARN] Fold {fold} has fewer than two usable training classes.")
            for r in test_rows:
                cid = r["clip_id"].strip()
                records, _ = clip_cache[cid]
                out_csv = output_root / f"fold_{fold}" / "audio" / f"{cid}.csv"
                write_contract_csv(out_csv, [{**rec, "quality": 0., "score": 0.} for rec in records])
            continue

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_tr_s, y_tr)

        model_path = weights_dir / f"audio_fold_{fold}.json"
        save_linear_model(
            model_path,
            mean=scaler.mean_,
            scale=scaler.scale_,
            coef=clf.coef_[0],
            intercept=float(clf.intercept_[0]),
            threshold=0.5,
            meta={"fold": fold, "n_train_windows": int(len(y_tr))},
        )
        model = load_linear_model(model_path)

        for r in test_rows:
            cid = r["clip_id"].strip()
            recs, feats = clip_cache[cid]
            out_recs = []
            valid_scores, valid_q = [], []
            for rec, vec in zip(recs, feats):
                q = float(rec["quality"])
                s = predict_window_score(vec, rec, q, model=model)
                out_recs.append({**rec, "score": s, "quality": q})
                if q > 0.0:
                    valid_scores.append(s)
                    valid_q.append(q)

            out_csv = output_root / f"fold_{fold}" / "audio" / f"{cid}.csv"
            write_contract_csv(out_csv, out_recs)

            if valid_q:
                decided += 1
                label = (r.get("audio_fake") or "").strip()
                if not label:
                    continue
                lbl = int(label)
                vid_score = float(np.average(valid_scores, weights=valid_q))
                y_true_vid.append(lbl)
                y_score_vid.append(vid_score)
                y_pred_vid.append(int(vid_score >= model["threshold"]))

    coverage = decided / max(1, len(rows))
    metrics: Dict[str, Any] = {
        "n_clips": len(rows),
        "n_labeled": len(labeled_rows),
        "n_evaluated": len(y_true_vid),
        "n_decided": decided,
        "coverage": round(coverage, 4),
    }
    if len(set(y_true_vid)) == 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true_vid, y_score_vid)), 4)
        metrics["f1"] = round(float(f1_score(y_true_vid, y_pred_vid)), 4)
        metrics["precision"] = round(float(precision_score(y_true_vid, y_pred_vid, zero_division=0)), 4)
        metrics["recall"] = round(float(recall_score(y_true_vid, y_pred_vid, zero_division=0)), 4)
        metrics["confusion_matrix"] = confusion_matrix(y_true_vid, y_pred_vid).tolist()

    print("Audio branch group-CV summary:", json.dumps(metrics, indent=2))
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AV-Guard Audio Analysis Module (Elif)")
    p.add_argument("--input", type=Path, help="Input video/audio file path")
    p.add_argument("--clip", type=str, help="Clip ID (used for CSV clip_id and filename)")
    p.add_argument("--duration-ms", type=int, default=None, help="Clip duration in ms (from Ezgi/manifest)")
    p.add_argument("--output-root", type=Path, default=Path("outputs"), help="Root output directory")
    p.add_argument("--model", type=Path, default=None, help="Optional trained JSON model path")
    p.add_argument("--features-out", type=Path, default=None, help="Optional path to save window features CSV")
    p.add_argument("--plot-out", type=Path, default=None, help="Optional path to save diagnostic PNG plot")
    p.add_argument("--train-manifest", type=Path, default=None, help="Ezgi's manifest.csv for group-CV training")
    p.add_argument("--dataset-root", type=Path, default=Path("data"), help="Root dir for relative_path in manifest")
    p.add_argument("--weights-dir", type=Path, default=Path("weights"), help="Directory to store fold weights")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.train_manifest is not None:
        train_and_evaluate_manifest(
            manifest_path=args.train_manifest,
            dataset_root=args.dataset_root,
            output_root=args.output_root,
            weights_dir=args.weights_dir,
        )
        return 0

    if args.input is None or not args.clip:
        raise SystemExit("Provide --input and --clip (or --train-manifest for CV training).")

    model = load_linear_model(args.model) if args.model is not None else None
    records, info, feats = analyze_clip(
        media_path=args.input,
        clip_id=args.clip,
        duration_ms=args.duration_ms,
        model=model,
    )

    out_csv = args.output_root / "audio" / f"{args.clip}.csv"
    write_contract_csv(out_csv, records)

    if args.features_out is not None:
        write_features_csv(args.features_out, records, feats)

    if args.plot_out is not None:
        from modules.audio.plots import plot_clip_diagnostics

        sig_native, sr_native, _ = extract_pcm_mono(args.input, target_sr=None)
        sig_16k, _, _ = (
            (sig_native, sr_native, info)
            if sr_native == DEFAULT_SR_16K
            else extract_pcm_mono(args.input, target_sr=DEFAULT_SR_16K)
        )
        plot_clip_diagnostics(
            clip_id=args.clip,
            signal_16k=sig_16k,
            records=records,
            out_path=args.plot_out,
        )

    usable = sum(1 for r in records if r["quality"] > 0.0)
    mode_str = f"trained model ({args.model})" if model is not None else "pilot heuristic (untrained)"
    print(
        f"[audio] clip={args.clip} | sr={info.sample_rate}Hz | offset={info.audio_offset_s:+.4f}s | "
        f"windows={len(records)} (usable={usable}) | mode={mode_str} -> {out_csv}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
