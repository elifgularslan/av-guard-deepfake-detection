import csv
import argparse
from pathlib import Path
from collections import Counter
from datetime import datetime

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from modules.eyes.plots import read, save

GROUPS = ["Original", "VideoReTalking", "Wav2Lip"]
COLORS = ["#007F78", "#325CA8", "#BD5427"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive", required=True, type=Path)
    parser.add_argument("--quality", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--root", type=Path,
                        default=Path("modules/eyes/local"))
    args = parser.parse_args()

    ROOT = args.root
    A = args.adaptive
    Q = args.quality
    M = args.mask

    OUT = Q / datetime.now().strftime(
        "comparison_%Y%m%d_%H%M%S"
    )
    OUT.mkdir()

    clips = read(A / "clips.csv")
    manifest = read(ROOT / "manifest_local.csv")
    triples = read(M / "triples_corrected.csv")
    coverage = read(Q / "coverage.csv")
    overlap = read(M / "eye_overlap_report.csv")

    methods = {
        r["clip_id"]: r["method"] for r in triples
    }

    groups = {
        r["clip_id"]: methods.get(
            r["clip_id"], "Original"
        )
        for r in manifest
    }

    assert Counter(groups.values()) == {
        "Original": 27,
        "VideoReTalking": 14,
        "Wav2Lip": 13
    }

    assert len(clips) == 54
    assert {r["clip_id"] for r in clips} == set(groups)

    stats = {r["clip_id"]: r for r in clips}


    def num(value):
        return float(value) if value else np.nan


    def boxplot(data, title, ylabel, filename, note,
                labels=None):

        labels = labels or GROUPS

        fig, ax = plt.subplots(figsize=(11, 6.5))

        bp = ax.boxplot(
            data,
            tick_labels=[
                f"{g}\n(n={len(v)})"
                for g, v in zip(labels, data)
            ],
            patch_artist=True,
            widths=.45,
            showfliers=False
        )

        rng = np.random.default_rng(42)

        for i, (box, values, color) in enumerate(
            zip(bp["boxes"], data, [COLORS[GROUPS.index(g)] for g in labels]), 1
        ):
            box.set_facecolor(color)
            box.set_alpha(.25)

            ax.scatter(
                i + rng.uniform(-.12, .12, len(values)),
                values,
                color=color,
                alpha=.7,
                s=30
            )

        ax.set_title(title, fontsize=19, weight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.2)

        fig.text(.5, .035, note, ha="center", fontsize=9)
        fig.tight_layout(rect=[0, .08, 1, .95])

        save(fig, OUT, filename)


    summary = []


    def compare_feature(key, title, ylabel, filename):

        data = []

        for group in GROUPS:

            values = np.array([
                num(r[key])
                for r in clips
                if groups[r["clip_id"]] == group
            ])

            values = values[np.isfinite(values)]

            data.append(values)

            summary.append([
                group,
                key,
                len(values),
                np.mean(values) if len(values) else "",
                np.median(values) if len(values) else "",
                np.std(values, ddof=1)
                if len(values) > 1 else ""
            ])

        boxplot(
            data, title, ylabel, filename,
            "Each point represents one clip. "
            "Detected blink candidates are not ground truth."
        )


    compare_feature(
        "blink_rate_per_min",
        "Blink frequency by generation method",
        "Blink candidates per visible minute",
        "08_group_blink_rate"
    )

    compare_feature(
        "mean_blink_ms",
        "Mean blink duration by generation method",
        "Mean closure duration (ms)",
        "09_group_blink_duration"
    )

    compare_feature(
        "ibi_cv",
        "Blink interval variability",
        "Inter-blink interval CV",
        "10_group_blink_irregularity"
    )

    # Reflection candidates: unique sampled timestamps.
    # Overlapping windows are not summed.

    reflection = []

    for cid in sorted(groups):

        paths = list(A.glob(
            f"pilot_{cid}_*/candidates.csv"
        ))

        assert len(paths) == 1, cid

        samples = read(paths[0])

        eligible = {
            int(r["reflection_eligible"])
            for r in coverage
            if r["clip_id"] == cid
        }

        assert len(eligible) == 1

        if eligible != {1}:
            continue

        n = len(samples)

        candidates = sum(
            r["status"] == "candidate"
            for r in samples
        )

        if n:
            reflection.append({
                "clip_id": cid,
                "fraction": 100 * candidates / n
            })

    data = [
        [
            r["fraction"]
            for r in reflection
            if groups[r["clip_id"]] == group
        ]
        for group in GROUPS
    ]

    boxplot(
        data,
        "Corneal reflection candidate availability",
        "Candidate samples (%)",
        "11_group_reflection_coverage",
        "Glasses-excluded clips omitted. "
        "Candidates are not verified reflections."
    )

    for group, values in zip(GROUPS, data):
        summary.append([
            group,
            "reflection_candidate_pct",
            len(values),
            np.mean(values) if len(values) else "",
            np.median(values) if len(values) else "",
            np.std(values, ddof=1)
            if len(values) > 1 else ""
        ])

    # Original/fake paired comparison.
    # Exclude known source-pairing inconsistencies.

    original_ids = {
        Path(r["relative_path"]).name.lower(): r["clip_id"]
        for r in manifest
        if groups[r["clip_id"]] == "Original"
    }

    pairs = []

    for row in triples:

        cid = row["clip_id"]

        if cid in {"c037", "c050"}:
            continue

        original = original_ids.get(
            Path(row["original"]).name.lower()
        )

        if original is None:
            raise ValueError(f"Missing original: {cid}")

        real = num(stats[original]["blink_rate_per_min"])
        fake = num(stats[cid]["blink_rate_per_min"])

        if np.isfinite([real, fake]).all():
            pairs.append([
                original,
                cid,
                row["method"],
                real,
                fake,
                fake - real
            ])

    fig, ax = plt.subplots(figsize=(11, 6.5))

    for group, color in zip(GROUPS[1:], COLORS[1:]):

        selected = [r for r in pairs if r[2] == group]

        ax.scatter(
            [r[3] for r in selected],
            [r[4] for r in selected],
            label=f"{group} (n={len(selected)})",
            color=color,
            s=55,
            alpha=.8
        )

    end = max(
        [max(r[3], r[4]) for r in pairs] + [1]
    ) * 1.08

    ax.plot([0, end], [0, end], "--", color="gray")

    ax.set(
        xlim=(0, end),
        ylim=(0, end),
        xlabel="Original blink candidates/min",
        ylabel="Fake blink candidates/min",
        title="Original–fake blink frequency comparison"
    )

    ax.legend()
    ax.grid(alpha=.2)

    fig.text(
        .5, .025,
        "Known mismatched pairs excluded. "
        "Clip durations may differ.",
        ha="center",
        fontsize=10
    )

    fig.tight_layout(rect=[0, .07, 1, 1])
    save(fig, OUT, "12_paired_blink_rate")

    with (OUT / "paired_results.csv").open(
        "w", newline=""
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "original_id", "fake_id", "method",
            "original_rate", "fake_rate", "difference"
        ])

        w.writerows(pairs)

    # Mask overlap: average per clip, not per frame.

    mask_values = {}

    for cid in methods:

        rows = [
            r for r in overlap
            if r["clip_id"] == cid
            and r["status"] == "MEASURED"
        ]

        if rows:
            mask_values[cid] = np.mean([
                float(r["combined_overlap_pct"])
                for r in rows
            ])

    data = [
        [
            value
            for cid, value in mask_values.items()
            if groups[cid] == group
        ]
        for group in GROUPS[1:]
    ]

    boxplot(
        data,
        "Manipulation mask overlap with eye regions",
        "Mean sampled eye-region overlap (%)",
        "13_group_eye_mask_overlap",
        "Five sampled timestamps per clip were planned. "
        "Overlap does not prove eye manipulation.",
        labels=GROUPS[1:]
    )

    for group, values in zip(GROUPS[1:], data):
        summary.append([
            group,
            "eye_mask_overlap_pct",
            len(values),
            np.mean(values) if len(values) else "",
            np.median(values) if len(values) else "",
            np.std(values, ddof=1)
            if len(values) > 1 else ""
        ])

    with (OUT / "group_summary.csv").open(
        "w", newline=""
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "group", "feature", "n",
            "mean", "median", "std"
        ])

        w.writerows(summary)

    print("\n========== GROUP SUMMARY ==========")

    for group, feature, n, mean, median, std in summary:

        if n:
            print(
                f"{group:16s} | {feature:27s} | "
                f"n={n:2d} | mean={mean:.3f} | "
                f"median={median:.3f}"
            )

    print("\nPaired comparisons:", len(pairs))
    print("Reflection-eligible clips:", len(reflection))
    print("Output:", OUT)


if __name__ == "__main__":
    main()
