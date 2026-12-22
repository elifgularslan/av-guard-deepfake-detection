"""Sample-based temporal alignment and mask overlay review."""

import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("modules/eyes/local/mask_validation")
OUT = ROOT / "batch_overlays"
OUT.mkdir(parents=True, exist_ok=True)

TIMES = [2, 5, 8, 11, 14]
SEARCH_MS = 500


def read_at(cap, ms):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, ms))
    ok, frame = cap.read()
    return frame if ok else None


def read_index(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok else None


def label(img, title):
    result = img.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 32),
                  (0, 0, 0), -1)
    cv2.putText(result, title, (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1)
    return result


def process(row):
    cid = row["clip_id"]

    original = cv2.VideoCapture(row["original"])
    fake = cv2.VideoCapture(row["fake"])
    mask = cv2.VideoCapture(row["mask"])

    results = []

    try:
        fps = original.get(cv2.CAP_PROP_FPS)
        fake_fps = fake.get(cv2.CAP_PROP_FPS)

        if fps <= 0 or fake_fps <= 0:
            raise ValueError("Invalid FPS")

        for second in TIMES:
            ms = second * 1000
            index = round(second * fake_fps)

            f = read_index(fake, index)
            m = read_index(mask, index)

            if f is None or m is None:
                continue

            h, w = f.shape[:2]

            if m.shape[:2] != (h, w):
                raise ValueError("Mask resolution mismatch")

            binary = cv2.cvtColor(
                m, cv2.COLOR_BGR2GRAY
            ) >= 128

            # Exclude mask boundaries and possible top banner.
            expanded = cv2.dilate(
                binary.astype(np.uint8),
                np.ones((15, 15), np.uint8)
            ).astype(bool)

            valid = ~expanded
            valid[:int(h * 0.12), :] = False

            if not valid.any():
                continue

            fgray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)

            def alignment_error(frame):
                gray = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2GRAY
                )
                diff = cv2.absdiff(gray, fgray)
                return float(diff[valid].mean())

            nominal = read_at(original, ms)

            if nominal is None:
                continue

            nominal = cv2.resize(
                nominal, (w, h),
                interpolation=cv2.INTER_AREA
            )

            before = alignment_error(nominal)

            best_error = float("inf")
            best_frame = None
            best_offset = 0

            center = round(ms * fps / 1000)
            radius = round(SEARCH_MS * fps / 1000)

            for j in range(max(0, center-radius),
                           center+radius+1):

                candidate = read_index(original, j)

                if candidate is None:
                    continue

                candidate = cv2.resize(
                    candidate, (w, h),
                    interpolation=cv2.INTER_AREA
                )

                error = alignment_error(candidate)

                if error < best_error:
                    best_error = error
                    best_frame = candidate
                    best_offset = j * 1000 / fps - ms

            if best_frame is None:
                continue

            diff = cv2.absdiff(best_frame, f)
            pixel_diff = diff.mean(axis=2)

            inside = (
                float(pixel_diff[binary].mean())
                if binary.any() else float("nan")
            )

            outside = float(pixel_diff[valid].mean())

            overlay = f.copy()
            overlay[binary] = (
                0.45 * overlay[binary]
                + 0.55 * np.array([0, 0, 255])
            ).astype(np.uint8)

            panels = [
                label(best_frame, "Aligned original"),
                label(f, "Fake"),
                label(m, "Binary mask"),
                label(overlay, "Mask overlay")
            ]

            panels = [
                cv2.resize(p, (640, 360))
                for p in panels
            ]

            grid = np.vstack([
                np.hstack(panels[:2]),
                np.hstack(panels[2:])
            ])

            cv2.imwrite(
                str(OUT / f"{cid}_{second}s.png"),
                grid
            )

            result = {
                "clip_id": cid,
                "method": row["method"],
                "time_ms": ms,
                "estimated_offset_ms": round(best_offset, 2),
                "error_before": round(before, 4),
                "error_after": round(best_error, 4),
                "mask_area_pct": round(
                    100 * binary.mean(), 5
                ),
                "inside_difference": round(inside, 4),
                "outside_difference": round(outside, 4),
                "search_boundary": (
                    abs(best_offset) >= SEARCH_MS - 1000/fps
                )
            }

            results.append(result)

    finally:
        original.release()
        fake.release()
        mask.release()

    return results


def main():
    with (ROOT / "triples_corrected.csv").open() as f:
        triples = list(csv.DictReader(f))

    results = []

    for i, row in enumerate(triples, 1):
        print(
            f"[{i}/{len(triples)}] {row['clip_id']}",
            flush=True
        )

        samples = process(row)
        results.extend(samples)

        print(f"  Samples: {len(samples)}", flush=True)

    if not results:
        raise RuntimeError("No samples generated")

    output = ROOT / "alignment_report.csv"

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== SUMMARY ==========")
    print("Clips:", len({r["clip_id"] for r in results}))
    print("Samples:", len(results))
    print("Output:", output)
    print("Overlays:", OUT)


if __name__ == "__main__":
    main()
