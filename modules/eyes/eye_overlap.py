"""Sample-based eye region and manipulation mask overlap."""

import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path("modules/eyes/local/mask_validation")
OUT = ROOT / "eye_overlap_overlays"
OUT.mkdir(parents=True, exist_ok=True)

TIMES = [2, 5, 8, 11, 14]

RIGHT_EYE = [
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246
]

LEFT_EYE = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398
]


def read_frame(cap, index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok else None


def eye_region(landmarks, indices, w, h):
    points = np.array([
        [landmarks[i].x * w, landmarks[i].y * h]
        for i in indices
    ], dtype=np.float32)

    if not np.isfinite(points).all():
        return None

    if (
        (points[:, 0] < 0).any()
        or (points[:, 0] >= w).any()
        or (points[:, 1] < 0).any()
        or (points[:, 1] >= h).any()
    ):
        return None

    points = np.rint(points).astype(np.int32)

    region = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(region, [points], 1)

    if region.sum() < 10:
        return None

    return region.astype(bool)


def process(row, mesh):
    fake = cv2.VideoCapture(row["fake"])
    mask = cv2.VideoCapture(row["mask"])

    fps = fake.get(cv2.CAP_PROP_FPS)
    results = []

    try:
        for second in TIMES:
            result = {
                "clip_id": row["clip_id"],
                "method": row["method"],
                "time_ms": second * 1000,
                "status": "UNMEASURABLE",
                "left_overlap_pct": "",
                "right_overlap_pct": "",
                "combined_overlap_pct": "",
                "mask_in_eyes_pct": "",
                "eye_contact": ""
            }

            results.append(result)

            if fps <= 0:
                continue

            index = round(second * fps)

            frame = read_frame(fake, index)
            m = read_frame(mask, index)

            if frame is None or m is None:
                continue

            h, w = frame.shape[:2]

            if m.shape[:2] != (h, w):
                continue

            binary = cv2.cvtColor(
                m, cv2.COLOR_BGR2GRAY
            ) >= 128

            detection = mesh.process(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )

            faces = detection.multi_face_landmarks

            if not faces or len(faces) != 1:
                continue

            landmarks = faces[0].landmark

            left = eye_region(
                landmarks, LEFT_EYE, w, h
            )

            right = eye_region(
                landmarks, RIGHT_EYE, w, h
            )

            if left is None or right is None:
                continue

            combined = left | right

            left_hit = left & binary
            right_hit = right & binary
            overlap = combined & binary

            result.update({
                "status": "MEASURED",
                "left_overlap_pct": round(
                    100 * left_hit.sum() / left.sum(), 4
                ),
                "right_overlap_pct": round(
                    100 * right_hit.sum() / right.sum(), 4
                ),
                "combined_overlap_pct": round(
                    100 * overlap.sum() / combined.sum(), 4
                ),
                "mask_in_eyes_pct": (
                    round(
                        100 * overlap.sum() / binary.sum(), 4
                    ) if binary.any() else ""
                ),
                "eye_contact": int(overlap.any())
            })

            overlay = frame.copy()

            overlay[binary] = (
                0.5 * overlay[binary]
                + 0.5 * np.array([0, 0, 255])
            ).astype(np.uint8)

            overlay[combined] = (
                0.5 * overlay[combined]
                + 0.5 * np.array([0, 255, 0])
            ).astype(np.uint8)

            overlay[overlap] = [0, 255, 255]

            cv2.imwrite(
                str(OUT / f"{row['clip_id']}_{second}s.png"),
                overlay
            )

    finally:
        fake.release()
        mask.release()

    return results


def main():
    with (ROOT / "triples_corrected.csv").open() as f:
        triples = list(csv.DictReader(f))

    results = []

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=2,
        refine_landmarks=True,
        min_detection_confidence=0.5
    ) as mesh:

        for i, row in enumerate(triples, 1):
            print(
                f"[{i}/{len(triples)}] {row['clip_id']}",
                flush=True
            )

            results.extend(process(row, mesh))

    output = ROOT / "eye_overlap_report.csv"

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== SUMMARY ==========")
    print("Total samples:", len(results))

    for method in ["VideoReTalking", "Wav2Lip"]:
        group = [
            r for r in results
            if r["method"] == method
        ]

        measured = [
            r for r in group
            if r["status"] == "MEASURED"
        ]

        contact = [
            r for r in measured
            if r["eye_contact"] == 1
        ]

        print("\n", method)
        print("Samples:", len(group))
        print("Measured:", len(measured))
        print("Unmeasurable:", len(group) - len(measured))
        print("Eye contact:", len(contact))
        print("No eye contact:", len(measured) - len(contact))

        if measured:
            print("Contact rate (%):", round(
                100 * len(contact) / len(measured), 2
            ))

            print("Mean eye overlap (%):", round(
                np.mean([
                    r["combined_overlap_pct"]
                    for r in measured
                ]), 4
            ))

    print("\nOutput:", output)
    print("Overlays:", OUT)


if __name__ == "__main__":
    main()
