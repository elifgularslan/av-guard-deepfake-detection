import csv
import argparse
from pathlib import Path
from collections import Counter

import cv2
import mediapipe as mp
import numpy as np

from modules.eyes.corneal import measure, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    root = args.output
    root.mkdir(parents=True, exist_ok=True)

    selected = {
        "c047": "Video14",
        "c031": "Video26",
        "c026": "Video29",
    }

    stats = {
        r["clip_id"]: r
        for r in rows(args.adaptive / "clips.csv")
    }

    summary = []
    details = []

    for cid, name in selected.items():

        limits = [
            float(stats[cid]["right_threshold"]),
            float(stats[cid]["left_threshold"]),
        ]

        data = None

        for f in args.adaptive.parent.glob("frames_*.csv"):
            current = rows(f)

            if current and current[0]["clip_id"] == cid:
                data = current
                break

        if data is None:
            raise ValueError(f"Missing frame data: {cid}")

        for resolution in [1080, 720, 540]:

            if resolution == 1080:
                path = args.source / f"{name}.mp4"
            else:
                path = root / "videos" / f"{name}_{resolution}p.mkv"

            if not path.is_file():
                raise FileNotFoundError(path)

            print(f"\nProcessing {cid} - {resolution}p", flush=True)

            cap = cv2.VideoCapture(str(path))

            if not cap.isOpened():
                raise ValueError(f"Cannot open {path}")

            counts = Counter()
            due = 0

            try:
                with mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    refine_landmarks=True,
                    max_num_faces=2,
                ) as mesh:

                    for row in data:

                        ok, img = cap.read()

                        if not ok:
                            raise ValueError(
                                f"Frame mismatch: {path}"
                            )

                        t = float(row["timestamp_ms"])

                        if t < due:
                            continue

                        due = (int(t // 200) + 1) * 200

                        result = mesh.process(
                            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        )

                        faces = result.multi_face_landmarks or []

                        reason = "face_count"
                        values = []

                        if len(faces) == 1:
                            h, w = img.shape[:2]

                            p = np.array([
                                (pt.x * w, pt.y * h)
                                for pt in faces[0].landmark
                            ])

                            reason, _, _, values = measure(
                                cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                                p,
                                limits,
                            )

                        counts[reason] += 1

                        details.append([
                            cid,
                            resolution,
                            t,
                            reason,
                            values[-1] if len(values) else "",
                        ])

            finally:
                cap.release()

            total = sum(counts.values())
            candidates = counts["candidate"]
            percentage = 100 * candidates / total if total else 0

            print("Samples:", total)
            print("Candidates:", candidates)
            print(f"Candidate rate: {percentage:.2f}%")
            print("Statuses:", dict(counts))

            summary.append({
                "clip_id": cid,
                "resolution": resolution,
                "samples": total,
                "candidates": candidates,
                "candidate_pct": percentage,
                **{
                    f"status_{k}": v
                    for k, v in counts.items()
                },
            })

    fields = [
        "clip_id",
        "resolution",
        "samples",
        "candidates",
        "candidate_pct",
    ]

    statuses = sorted({
        key
        for row in summary
        for key in row
        if key.startswith("status_")
    })

    with (root / "resolution_summary.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields + statuses,
            restval=0,
        )

        writer.writeheader()
        writer.writerows(summary)

    with (root / "resolution_samples.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "clip_id",
            "resolution",
            "timestamp_ms",
            "status",
            "candidate_distance",
        ])

        writer.writerows(details)

    print("\n========== FINAL RESULTS ==========")

    for row in summary:
        print(
            row["clip_id"],
            str(row["resolution"]) + "p",
            f'{row["candidate_pct"]:.2f}%',
            f'({row["candidates"]}/{row["samples"]})',
        )

    print("\nOutput:", root)


if __name__ == "__main__":
    main()
