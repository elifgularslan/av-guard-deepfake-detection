"""Controlled geometry and temporal alignment audit for c037."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from modules.eyes.mask_alignment import read_index


TIMES = [2, 5, 8, 11, 14, 17, 19]


def mae(diff, region=None):
    values = diff if region is None else diff[region]
    return float(values.mean()) if values.size else float("nan")


def difference(a, b):
    return cv2.absdiff(a, b).mean(axis=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True)
    parser.add_argument("--fake", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--aligned", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    original = cv2.VideoCapture(args.original)
    fake = cv2.VideoCapture(args.fake)
    mask = cv2.VideoCapture(args.mask)
    aligned = cv2.VideoCapture(args.aligned)

    caps = [original, fake, mask, aligned]
    assert all(c.isOpened() for c in caps), "Cannot open video"

    ofps = original.get(cv2.CAP_PROP_FPS)
    ffps = fake.get(cv2.CAP_PROP_FPS)
    afps = aligned.get(cv2.CAP_PROP_FPS)

    assert abs(ffps - mask.get(cv2.CAP_PROP_FPS)) < 0.001
    assert abs(ofps - afps) < 0.001

    results = []

    try:
        for t in TIMES:
            fi = round(t * ffps)
            oi = round(t * ofps)

            o = read_index(original, oi)
            f = read_index(fake, fi)
            m = read_index(mask, fi)
            a = read_index(aligned, oi)

            assert all(x is not None for x in [o, f, m, a])
            assert o.shape[:2] == (1080, 1920)
            assert f.shape[:2] == (1080, 2520)
            assert f.shape == m.shape == a.shape

            # Central active content, same crop for fake and mask.
            fc = f[:, 300:2220]
            mc = m[:, 300:2220]

            binary = cv2.cvtColor(
                mc, cv2.COLOR_BGR2GRAY
            ) >= 128

            expanded = cv2.dilate(
                binary.astype(np.uint8),
                np.ones((15, 15), np.uint8)
            ).astype(bool)

            top = np.zeros(binary.shape, dtype=bool)
            top[:162] = True

            valid = ~expanded & ~top

            # E1: resize entire original canvas.
            resized = cv2.resize(
                o, (2520, 1080),
                interpolation=cv2.INTER_AREA
            )

            e1 = mae(difference(resized, f))

            # E2: crop fake only.
            e2 = mae(difference(o, fc))

            # E3: correct content geometry.
            ac = a[:, 300:2220]
            e3 = mae(difference(ac, fc))

            # E4: geometry + temporal alignment.
            best_error = float("inf")
            best_frame = None
            best_index = None

            radius = round(0.5 * afps)

            for j in range(max(0, oi-radius), oi+radius+1):
                candidate = read_index(aligned, j)

                if candidate is None:
                    continue

                candidate = candidate[:, 300:2220]
                error = mae(difference(candidate, fc), valid)

                if error < best_error:
                    best_error = error
                    best_frame = candidate
                    best_index = j

            assert best_frame is not None

            diff = difference(best_frame, fc)

            full_binary = cv2.cvtColor(
                m, cv2.COLOR_BGR2GRAY
            ) >= 128

            row = {
                "time_s": t,
                "offset_ms": round(
                    1000 * (best_index / afps - t), 3
                ),
                "search_boundary": abs(best_index-oi) == radius,
                "E1_full_resize": e1,
                "E2_fake_crop_only": e2,
                "E3_geometry": e3,
                "E4_geometry_temporal": mae(diff),
                "E5_exclude_top15": mae(diff, ~top),
                "E6_outside_mask": mae(diff, ~binary),
                "E7_inside_mask": mae(diff, binary),
                "outside_mask_and_top15": mae(diff, valid),
                "top15_mae": mae(diff, top),
                "mask_pixels": int(binary.sum()),
                "mask_area_pct": 100 * binary.mean(),
                "mask_pixels_outside_crop": int(
                    full_binary.sum() - binary.sum()
                )
            }

            results.append(row)

            # Visual comparison.
            heat = cv2.applyColorMap(
                np.clip(diff * 4, 0, 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO
            )

            overlay = fc.copy()
            overlay[binary] = (
                0.45 * overlay[binary]
                + 0.55 * np.array([0, 0, 255])
            ).astype(np.uint8)

            panels = [
                ("Aligned original", best_frame),
                ("Fake", fc),
                ("Absolute difference x4", heat),
                ("Mask overlay", overlay)
            ]

            tiles = []

            for title, image in panels:
                tile = cv2.resize(image, (960, 540))
                cv2.rectangle(tile, (0, 0), (960, 35),
                              (0, 0, 0), -1)
                cv2.putText(
                    tile, title, (12, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2
                )
                tiles.append(tile)

            grid = np.vstack([
                np.hstack(tiles[:2]),
                np.hstack(tiles[2:])
            ])

            cv2.imwrite(str(out / f"audit_{t}s.png"), grid)

            print(
                f"{t:2}s | "
                f"Geometry: {e3:.4f} | "
                f"Aligned: {row['E4_geometry_temporal']:.4f} | "
                f"Offset: {row['offset_ms']:.2f} ms",
                flush=True
            )

    finally:
        for cap in caps:
            cap.release()

    with (out / "geometry_audit.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    metrics = [
        "E1_full_resize",
        "E2_fake_crop_only",
        "E3_geometry",
        "E4_geometry_temporal",
        "E5_exclude_top15",
        "E6_outside_mask",
        "E7_inside_mask",
        "outside_mask_and_top15",
        "top15_mae"
    ]

    print("\n========== MEAN RESULTS ==========")

    for key in metrics:
        values = np.array([r[key] for r in results])
        values = values[np.isfinite(values)]
        if values.size:
            print(f"{key:28} {values.mean():.4f} (n={len(values)})")
        else:
            print(f"{key:28} N/A")

    # Geometry and temporal alignment.
    fig, ax = plt.subplots(figsize=(11, 6))

    for key, label in zip(metrics[:4], [
        "Full resize",
        "Fake crop only",
        "Geometry corrected",
        "Geometry + temporal"
    ]):
        ax.plot(
            TIMES, [r[key] for r in results],
            marker="o", linewidth=2, label=label
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Color MAE (0–255)")
    ax.set_title("c037: Geometry and Temporal Alignment")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    for ext in ["png", "svg"]:
        fig.savefig(out / f"16_geometry_alignment.{ext}", dpi=200)

    plt.close(fig)

    # Regional difference analysis.
    fig, ax = plt.subplots(figsize=(11, 6))

    for key, label in [
        ("E7_inside_mask", "Inside mask"),
        ("E6_outside_mask", "Outside mask"),
        ("top15_mae", "Top 15%"),
        ("E5_exclude_top15", "Remaining 85%")
    ]:
        ax.plot(
            TIMES, [r[key] for r in results],
            marker="o", linewidth=2, label=label
        )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Color MAE (0–255)")
    ax.set_title("c037: Regional Pixel Difference")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    for ext in ["png", "svg"]:
        fig.savefig(out / f"17_regional_difference.{ext}", dpi=200)

    plt.close(fig)

    print("\nOutput:", out)


if __name__ == "__main__":
    main()
