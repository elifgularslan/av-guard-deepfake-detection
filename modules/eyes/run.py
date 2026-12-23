import argparse
import csv
import math
from pathlib import Path



LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)

EAR_THRESHOLD = 0.21
MIN_CLOSED_FRAMES = 2


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def calculate_ear(points):
    """Calculate Eye Aspect Ratio from six points."""
    p1, p2, p3, p4, p5, p6 = points

    horizontal = distance(p1, p4)

    if horizontal <= 1e-8:
        return None

    vertical1 = distance(p2, p6)
    vertical2 = distance(p3, p5)

    return (vertical1 + vertical2) / (2.0 * horizontal)


def extract_eye_points(landmarks, indices, width, height):
    points = []

    for index in indices:
        point = landmarks.landmark[index]

        points.append((
            point.x * width,
            point.y * height
        ))

    return points


def detect_blinks(ear_values, min_frames=MIN_CLOSED_FRAMES):
    """
    Count consecutive closed-eye sequences.

    None means the eye was not measurable.
    Missing measurements are not counted as blinks.
    """
    events = []
    start = None

    for index, ear in enumerate(ear_values):
        is_closed = ear is not None and ear < EAR_THRESHOLD

        if is_closed:
            if start is None:
                start = index

        elif start is not None:
            if index - start >= min_frames:
                events.append((start, index - 1))
            start = None

    if start is not None:
        if len(ear_values) - start >= min_frames:
            events.append((start, len(ear_values) - 1))

    return events


def analyze_video(video_path, output_csv):
    import cv2
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Video acilamadi: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise RuntimeError("Gecerli FPS bilgisi bulunamadi.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    face_mesh = mp.solutions.face_mesh

    results = []
    frame_index = 0

    with face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=2,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as mesh:

        while True:
            success, frame = cap.read()

            if not success:
                break

            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)

            # Fallback for sources without usable timestamps.
            if frame_index > 0 and timestamp_ms <= results[-1]["timestamp_ms"]:
                timestamp_ms = frame_index * 1000.0 / fps

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detection = mesh.process(rgb)

            left_ear = None
            right_ear = None

            if len(detection.multi_face_landmarks or []) == 1:
                landmarks = detection.multi_face_landmarks[0]

                left_points = extract_eye_points(
                    landmarks, LEFT_EYE, width, height
                )

                right_points = extract_eye_points(
                    landmarks, RIGHT_EYE, width, height
                )

                left_ear = calculate_ear(left_points)
                right_ear = calculate_ear(right_points)

            results.append({
                "frame": frame_index,
                "timestamp_ms": timestamp_ms,
                "left_ear": left_ear,
                "right_ear": right_ear,
                "face_detected": int(
                    left_ear is not None and right_ear is not None
                )
            })

            frame_index += 1

            if frame_index % 100 == 0:
                print(f"{frame_index} kare analiz edildi.", flush=True)

    cap.release()

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame",
                "timestamp_ms",
                "left_ear",
                "right_ear",
                "face_detected"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    left_blinks = detect_blinks([
        row["left_ear"] for row in results
    ])

    right_blinks = detect_blinks([
        row["right_ear"] for row in results
    ])

    detected = sum(row["face_detected"] for row in results)

    print("\n===== EYE ANALYSIS =====")
    print("Toplam kare:", len(results))
    print("Yuz tespit edilen kare:", detected)
    print("Sol goz kirpma:", len(left_blinks))
    print("Sag goz kirpma:", len(right_blinks))
    print("EAR dosyasi:", output_csv.resolve())

    return results


def main():
    from modules.eyes.batch import extract, starts
    from modules.eyes.adaptive import analyze

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--clip", default="pilot")
    parser.add_argument("--duration-ms", required=True, type=int)

    args = parser.parse_args()

    if args.duration_ms < 2000:
        parser.error("Duration must be at least 2000 ms.")

    if not args.input.is_file():
        parser.error("Input video does not exist.")

    if not args.clip or Path(args.clip).name != args.clip or args.clip in (".", ".."):
        parser.error("Invalid clip ID.")

    frames = extract(args.input, args.duration_ms)

    if not frames:
        raise RuntimeError("No frames extracted.")

    summary, windows, events = analyze(
        args.clip, frames, args.duration_ms
    )

    local = Path("modules/eyes/local")
    local.mkdir(parents=True, exist_ok=True)

    def save(path, header, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    save(
        local / f"{args.clip}_ear.csv",
        ["clip_id", "timestamp_ms", "left_ear", "right_ear"],
        [(args.clip, *row) for row in frames]
    )

    save(
        local / f"{args.clip}_windows.csv",
        ["clip_id", "start_ms", "blink_onsets",
         "mean_blink_ms", "visible_fraction"],
        windows
    )

    save(
        local / f"{args.clip}_events.csv",
        ["clip_id", "onset_ms", "duration_ms"],
        events
    )

    save(
        local / f"{args.clip}_summary.csv",
        ["clip_id", "left_threshold", "right_threshold",
         "fixed_count", "adaptive_count", "blink_rate_per_min",
         "mean_blink_ms", "ibi_cv", "visible_fraction"],
        [summary]
    )

    output = Path("outputs/eyes") / f"{args.clip}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    # Contract-only placeholder.
    # No trained classifier or calibrated fake score yet.
    save(
        output,
        ["clip_id", "start_ms", "score", "quality"],
        [(args.clip, t, 0.0, 0.0)
         for t in starts(args.duration_ms)]
    )

    print("========== EYE ANALYSIS ==========")
    print("Clip:", args.clip)
    print("Frames:", len(frames))
    print("Windows:", len(windows))
    print("Adaptive blink candidates:", len(events))
    print("Contract output:", output)
    print("Score status: UNTRAINED PLACEHOLDER")
    print("Local diagnostics:", local)


if __name__ == "__main__":
    main()
