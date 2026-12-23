import csv
import statistics
from pathlib import Path
from modules.eyes.batch import events

folder = max(
    Path("modules/eyes/local").glob("ear_*/windows.csv"),
    key=lambda p: p.stat().st_mtime
).parent

results = []

for file in sorted(folder.glob("frames_*.csv")):
    with file.open() as f:
        rows = list(csv.DictReader(f))

    clip_id = rows[0]["clip_id"]

    frames = [
        (
            float(r["timestamp_ms"]),
            float(r["left_ear"]) if r["left_ear"] else None,
            float(r["right_ear"]) if r["right_ear"] else None
        )
        for r in rows
    ]

    blinks = list(events(frames))
    durations = [d for t, d in blinks]

    intervals = [
        blinks[i][0] - blinks[i-1][0]
        for i in range(1, len(blinks))
    ]

    visible_ms = sum(
        min(frames[i+1][0] - t, 120)
        for i, (t, left, right) in enumerate(frames[:-1])
        if left is not None and right is not None
    )

    rate = len(blinks) * 60000 / visible_ms if visible_ms else None

    mean_duration = (
        statistics.mean(durations) if durations else None
    )

    irregularity = (
        statistics.stdev(intervals) / statistics.mean(intervals)
        if len(intervals) >= 2 else None
    )

    results.append({
        "clip_id": clip_id,
        "blink_count": len(blinks),
        "blink_rate_per_min": round(rate, 3) if rate is not None else None,
        "mean_blink_ms": round(mean_duration, 3) if mean_duration is not None else None,
        "blink_irregularity": round(irregularity, 5) if irregularity is not None else None,
        "visible_ms": round(visible_ms, 3)
    })

output = folder / "blink_stats.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("===== BLINK ANALYSIS =====")
print("Video sayısı:", len(results))
print("Kırpma olmayan video:", sum(r["blink_count"] == 0 for r in results))
print("Dosya:", output)

for r in results[:10]:
    print(r)
