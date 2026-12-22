import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    args = parser.parse_args()

    with (args.input / "resolution_summary.csv").open() as f:
        rows = list(csv.DictReader(f))

    resolutions = [1080, 720, 540]

    clips = {
        "c047": "c047 - Video14",
        "c031": "c031 - Video26",
        "c026": "c026 - Video29",
    }

    colors = ["#007F78", "#325CA8", "#BD5427"]

    # Figure 14: Resolution sensitivity

    fig, ax = plt.subplots(figsize=(11, 6.5))

    for (cid, label), color in zip(clips.items(), colors):

        selected = {
            int(r["resolution"]): r
            for r in rows
            if r["clip_id"] == cid
        }

        values = [
            float(selected[h]["candidate_pct"])
            for h in resolutions
        ]

        ax.plot(
            range(3),
            values,
            marker="o",
            markersize=9,
            linewidth=2.5,
            color=color,
            label=label,
        )

        for i, value in enumerate(values):

            offset = -18 if cid == "c026" else 10

            ax.annotate(
                f"{value:.1f}%",
                (i, value),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=11,
            )

    ax.set_xticks(
        range(3),
        ["1920x1080", "1280x720", "960x540"],
    )

    ax.set_ylim(-7, 100)
    ax.set_xlabel("Video resolution")
    ax.set_ylabel("Reflection candidate rate (%)")

    ax.set_title(
        "Corneal reflection sensitivity to video resolution",
        fontsize=18,
        weight="bold",
    )

    ax.legend()
    ax.grid(axis="y", alpha=.2)

    fig.text(
        .5, .025,
        "Three original clips; identical timestamps and EAR thresholds.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=[0, .07, 1, 1])

    for ext in ["png", "svg"]:
        fig.savefig(
            args.input / f"14_resolution_sensitivity.{ext}",
            dpi=250,
            bbox_inches="tight",
        )

    plt.close(fig)

    # Figure 15: Measurement rejection reasons

    statuses = [
        ("candidate", "Candidate", "#007F78"),
        ("dim", "Insufficient brightness", "#D9A441"),
        ("single_pixel", "Single pixel", "#BD5427"),
        ("closed", "Closed eyes", "#325CA8"),
        ("ambiguous", "Ambiguous", "#8267AD"),
        ("pose", "Head pose", "#8495A5"),
        ("small", "Small eye region", "#C8CDD3"),
    ]

    fig, ax = plt.subplots(figsize=(11, 6.5))

    bottom = np.zeros(3)

    for status, label, color in statuses:

        values = np.array([
            sum(
                int(r.get(f"status_{status}", 0) or 0)
                for r in rows
                if int(r["resolution"]) == h
            )
            for h in resolutions
        ])

        ax.bar(
            range(3),
            values,
            bottom=bottom,
            color=color,
            label=label,
            width=.55,
        )

        for i, value in enumerate(values):
            if value >= 15:
                ax.text(
                    i,
                    bottom[i] + value / 2,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=11,
                    weight="bold",
                    color="white" if status in [
                        "candidate", "closed",
                        "single_pixel", "ambiguous"
                    ] else "#243746",
                )

        bottom += values

    ax.set_xticks(
        range(3),
        ["1080p", "720p", "540p"],
    )

    ax.set_ylabel("Number of sampled frames")
    ax.set_xlabel("Video resolution")

    ax.set_title(
        "Reflection measurement outcomes across resolutions",
        fontsize=18,
        weight="bold",
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )

    fig.text(
        .5, .025,
        "296 sampled frames per resolution across three original clips.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=[0, .07, 1, 1])

    for ext in ["png", "svg"]:
        fig.savefig(
            args.input / f"15_resolution_rejections.{ext}",
            dpi=250,
            bbox_inches="tight",
        )

    plt.close(fig)

    print("Created 14_resolution_sensitivity")
    print("Created 15_resolution_rejections")


if __name__ == "__main__":
    main()
