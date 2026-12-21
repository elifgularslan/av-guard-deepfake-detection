"""Technical mask validation without modifying source videos."""

import csv
import cv2
import numpy as np
from pathlib import Path

ROOT = Path("modules/eyes/local/mask_validation")


def metadata(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open: {path}")

    result = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    }

    cap.release()
    return result


def inspect_mask(path):
    cap = cv2.VideoCapture(str(path))

    frames = empty = invalid = total = white = pixels = 0
    values = set()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            values.update(np.unique(frame).tolist())
            invalid += np.count_nonzero(
                (frame != 0) & (frame != 255)
            )
            total += frame.size

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            binary = gray >= 128

            count = np.count_nonzero(binary)
            white += count
            pixels += binary.size

            if count == 0:
                empty += 1

            frames += 1
    finally:
        cap.release()

    if frames == 0:
        raise ValueError(f"No readable frames: {path}")

    return {
        "decoded_frames": frames,
        "binary": values.issubset({0, 255}),
        "non_binary_pct": round(100 * invalid / total, 6),
        "empty_frames": empty,
        "empty_pct": round(100 * empty / frames, 4),
        "mean_mask_area_pct": round(100 * white / pixels, 6)
    }


def main():
    with (ROOT / "triples_corrected.csv").open() as f:
        triples = list(csv.DictReader(f))

    results = []

    for i, row in enumerate(triples, 1):
        cid = row["clip_id"]
        method = row["method"]

        print(f"[{i}/{len(triples)}] {cid} | {method}",
              flush=True)

        try:
            original = metadata(row["original"])
            fake = metadata(row["fake"])
            mask = metadata(row["mask"])
            stats = inspect_mask(row["mask"])

            flags = []

            if (fake["width"], fake["height"]) != (
                mask["width"], mask["height"]
            ):
                flags.append("RESOLUTION_MISMATCH")

            if fake["frames"] != stats["decoded_frames"]:
                flags.append("FRAME_COUNT_MISMATCH")

            if mask["frames"] != stats["decoded_frames"]:
                flags.append("MASK_DECODE_MISMATCH")

            if abs(fake["fps"] - mask["fps"]) > 0.01:
                flags.append("FPS_MISMATCH")

            if not stats["binary"]:
                flags.append("NON_BINARY")

            if stats["empty_pct"] == 100:
                flags.append("ALL_EMPTY")

            result = {
                "clip_id": cid,
                "method": method,
                "original_resolution":
                    f'{original["width"]}x{original["height"]}',
                "fake_resolution":
                    f'{fake["width"]}x{fake["height"]}',
                "mask_resolution":
                    f'{mask["width"]}x{mask["height"]}',
                "original_fps": original["fps"],
                "fake_fps": fake["fps"],
                "mask_fps": mask["fps"],
                "original_frames": original["frames"],
                "fake_frames": fake["frames"],
                "mask_frames": mask["frames"],
                **stats,
                "status": ";".join(flags) if flags else "OK"
            }

        except Exception as exc:
            result = {
                "clip_id": cid,
                "method": method,
                "status": f"ERROR: {exc}"
            }

        results.append(result)
        print("  ", result["status"], flush=True)

    output = ROOT / "technical_report_corrected.csv"

    fields = list(dict.fromkeys(
        key for row in results for key in row
    ))

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\n========== SUMMARY ==========")
    print("Total:", len(results))
    print("Technical OK:",
          sum(r["status"] == "OK" for r in results))
    print("Needs review:",
          sum(r["status"] != "OK" for r in results))
    print("Output:", output)


if __name__ == "__main__":
    main()
