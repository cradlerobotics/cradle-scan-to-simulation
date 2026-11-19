#!/usr/bin/env python3

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pye57


PROJECT_DIR = Path(__file__).resolve().parents[1]

E57_PATH = (
    PROJECT_DIR
    / "inputs"
    / "cradle_physical_scan.e57"
)

OUTPUT_SAMPLE = (
    PROJECT_DIR
    / "intermediate"
    / "e57_xyz_sample.npy"
)

OUTPUT_HISTOGRAM = (
    PROJECT_DIR
    / "intermediate"
    / "e57_z_histogram.npz"
)

OUTPUT_FIGURE = (
    PROJECT_DIR
    / "figures"
    / "e57_floor_level_diagnostic.png"
)

OUTPUT_PDF = (
    PROJECT_DIR
    / "figures"
    / "e57_floor_level_diagnostic.pdf"
)

OUTPUT_JSON = (
    PROJECT_DIR
    / "results"
    / "e57_floor_level_diagnostic.json"
)

OUTPUT_REPORT = (
    PROJECT_DIR
    / "logs"
    / "04_e57_floor_level_diagnostic.txt"
)

HISTOGRAM_BIN_WIDTH_M = 0.01
SAMPLE_TARGET_POINTS = 2_000_000
PEAK_MINIMUM_SEPARATION_M = 0.05
TOP_PEAK_COUNT = 20


def select_separated_peaks(
    centres,
    counts,
    minimum_separation,
    maximum_count,
):
    order = np.argsort(counts)[::-1]
    selected = []

    for index in order:
        centre = float(centres[index])

        if all(
            abs(centre - existing["z_m"])
            >= minimum_separation
            for existing in selected
        ):
            selected.append(
                {
                    "z_m": centre,
                    "point_count": int(counts[index]),
                }
            )

        if len(selected) >= maximum_count:
            break

    return selected


def main():
    if not E57_PATH.exists():
        raise FileNotFoundError(
            f"E57 file not found: {E57_PATH}"
        )

    OUTPUT_SAMPLE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_FIGURE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading E57 scan. This may take several minutes...")

    e57 = pye57.E57(str(E57_PATH))

    data = e57.read_scan(
        0,
        intensity=False,
        colors=False,
        row_column=False,
        ignore_missing_fields=True,
    )

    x = np.asarray(
        data["cartesianX"],
        dtype=np.float64,
    )

    y = np.asarray(
        data["cartesianY"],
        dtype=np.float64,
    )

    z = np.asarray(
        data["cartesianZ"],
        dtype=np.float64,
    )

    finite = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
    )

    x = x[finite]
    y = y[finite]
    z = z[finite]

    if z.size == 0:
        raise RuntimeError(
            "No finite E57 points were loaded."
        )

    xyz = np.column_stack(
        (x, y, z)
    )

    sample_step = max(
        1,
        int(
            np.ceil(
                xyz.shape[0]
                / SAMPLE_TARGET_POINTS
            )
        ),
    )

    xyz_sample = xyz[::sample_step]

    np.save(
        OUTPUT_SAMPLE,
        xyz_sample,
    )

    z_minimum = float(np.min(z))
    z_maximum = float(np.max(z))

    edges = np.arange(
        np.floor(
            z_minimum / HISTOGRAM_BIN_WIDTH_M
        ) * HISTOGRAM_BIN_WIDTH_M,
        np.ceil(
            z_maximum / HISTOGRAM_BIN_WIDTH_M
        ) * HISTOGRAM_BIN_WIDTH_M
        + HISTOGRAM_BIN_WIDTH_M,
        HISTOGRAM_BIN_WIDTH_M,
    )

    counts, edges = np.histogram(
        z,
        bins=edges,
    )

    centres = (
        edges[:-1] + edges[1:]
    ) * 0.5

    np.savez_compressed(
        OUTPUT_HISTOGRAM,
        z_bin_centres_m=centres,
        point_counts=counts,
        z_bin_edges_m=edges,
    )

    peaks = select_separated_peaks(
        centres,
        counts,
        PEAK_MINIMUM_SEPARATION_M,
        TOP_PEAK_COUNT,
    )

    percentiles = {
        str(value): float(
            np.percentile(z, value)
        )
        for value in [
            0.0,
            0.1,
            1.0,
            5.0,
            25.0,
            50.0,
            75.0,
            95.0,
            99.0,
            99.9,
            100.0,
        ]
    }

    diagnostic = {
        "e57_path": str(E57_PATH.resolve()),
        "finite_point_count": int(
            xyz.shape[0]
        ),
        "sample_point_count": int(
            xyz_sample.shape[0]
        ),
        "sample_step": sample_step,
        "x_minimum_m": float(np.min(x)),
        "x_maximum_m": float(np.max(x)),
        "y_minimum_m": float(np.min(y)),
        "y_maximum_m": float(np.max(y)),
        "z_minimum_m": z_minimum,
        "z_maximum_m": z_maximum,
        "z_percentiles_m": percentiles,
        "histogram_bin_width_m": (
            HISTOGRAM_BIN_WIDTH_M
        ),
        "top_separated_z_peaks": peaks,
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            diagnostic,
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(13, 10),
        constrained_layout=True,
    )

    axes[0].plot(
        centres,
        counts,
        color="#245A8D",
        linewidth=0.85,
    )

    axes[0].set_title(
        "E57 Vertical Point Distribution"
    )

    axes[0].set_xlabel(
        "Absolute E57 Z coordinate (m)"
    )

    axes[0].set_ylabel(
        "Points per 0.01 m bin"
    )

    axes[0].grid(
        True,
        linewidth=0.35,
        alpha=0.3,
    )

    lower_limit = float(
        np.percentile(z, 0.1)
    )

    upper_limit = min(
        float(np.percentile(z, 99.9)),
        lower_limit + 4.5,
    )

    lower_mask = (
        (centres >= lower_limit)
        & (centres <= upper_limit)
    )

    axes[1].plot(
        centres[lower_mask],
        counts[lower_mask],
        color="#9A6A3A",
        linewidth=1.0,
    )

    for peak in peaks[:10]:
        z_value = peak["z_m"]

        if (
            z_value >= lower_limit
            and z_value <= upper_limit
        ):
            axes[1].axvline(
                z_value,
                color="#C62828",
                linewidth=0.65,
                alpha=0.55,
            )

    axes[1].set_title(
        "Lower E57 Height Region and Candidate Structural Levels"
    )

    axes[1].set_xlabel(
        "Absolute E57 Z coordinate (m)"
    )

    axes[1].set_ylabel(
        "Points per 0.01 m bin"
    )

    axes[1].grid(
        True,
        linewidth=0.35,
        alpha=0.3,
    )

    fig.savefig(
        OUTPUT_FIGURE,
        dpi=600,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_PDF,
        bbox_inches="tight",
    )

    plt.close(fig)

    lines = [
        "=" * 80,
        "CRADLE E57 FLOOR-LEVEL DIAGNOSTIC",
        "=" * 80,
        "",
        f"E57: {E57_PATH.resolve()}",
        (
            "Finite points: "
            f"{xyz.shape,}"
        ),
        (
            "Saved sample points: "
            f"{xyz_sample.shape,}"
        ),
        "",
        "GLOBAL BOUNDS",
        "-" * 80,
        (
            "X range m: "
            f"{np.min(x):.6f}"
            " to "
            f"{np.max(x):.6f}"
        ),
        (
            "Y range m: "
            f"{np.min(y):.6f}"
            " to "
            f"{np.max(y):.6f}"
        ),
        (
            "Z range m: "
            f"{z_minimum:.6f}"
            " to "
            f"{z_maximum:.6f}"
        ),
        "",
        "Z PERCENTILES",
        "-" * 80,
    ]

    for key, value in percentiles.items():
        lines.append(
            f"P{key}: {value:.6f} m"
        )

    lines.extend(
        [
            "",
            "TOP SEPARATED Z-DENSITY PEAKS",
            "-" * 80,
        ]
    )

    for index, peak in enumerate(
        peaks,
        start=1,
    ):
        lines.append(
            f"{index:02d}. "
            f"Z={peak['z_m']:.6f} m | "
            f"points={peak['point_count']:,}"
        )

    lines.extend(
        [
            "",
            f"Saved sample: {OUTPUT_SAMPLE}",
            f"Saved histogram: {OUTPUT_HISTOGRAM}",
            f"Saved figure: {OUTPUT_FIGURE}",
            f"Saved PDF: {OUTPUT_PDF}",
            f"Saved JSON: {OUTPUT_JSON}",
            "",
            "=" * 80,
            "E57 FLOOR-LEVEL DIAGNOSTIC PASSED",
            "=" * 80,
        ]
    )

    report = "\n".join(lines) + "\n"

    OUTPUT_REPORT.write_text(
        report,
        encoding="utf-8",
    )

    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )
        raise
