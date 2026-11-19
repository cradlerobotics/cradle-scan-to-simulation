#!/usr/bin/env python3

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_NPZ = (
    PROJECT_DIR
    / "intermediate"
    / "scan_odometry_extracted.npz"
)

OUTPUT_FIGURE = (
    PROJECT_DIR
    / "figures"
    / "sim_lidar_scan_diagnostic.png"
)

OUTPUT_PDF = (
    PROJECT_DIR
    / "figures"
    / "sim_lidar_scan_diagnostic.pdf"
)

OUTPUT_JSON = (
    PROJECT_DIR
    / "results"
    / "sim_lidar_scan_diagnostic.json"
)

RANGE_LIMITS_M = [15.0, 25.0, 40.0, 80.0]


def interpolate_pose(
    scan_times,
    odom_times,
    odom_positions,
    odom_yaws,
):
    yaw_unwrapped = np.unwrap(odom_yaws)

    x = np.interp(
        scan_times,
        odom_times,
        odom_positions[:, 0],
    )

    y = np.interp(
        scan_times,
        odom_times,
        odom_positions[:, 1],
    )

    yaw = np.interp(
        scan_times,
        odom_times,
        yaw_unwrapped,
    )

    return x, y, yaw


def main():
    data = np.load(INPUT_NPZ)

    scan_times = data[
        "scan_time_seconds"
    ].astype(np.float64)

    scan_ranges = data[
        "scan_ranges"
    ].astype(np.float64)

    scan_angles = data[
        "scan_angles"
    ].astype(np.float64)

    valid_mask = data[
        "scan_valid_mask"
    ].astype(bool)

    odom_times = data[
        "odom_time_seconds"
    ].astype(np.float64)

    odom_positions = data[
        "odom_positions"
    ].astype(np.float64)

    odom_yaws = data[
        "odom_yaws"
    ].astype(np.float64)

    pose_x, pose_y, pose_yaw = interpolate_pose(
        scan_times,
        odom_times,
        odom_positions,
        odom_yaws,
    )

    valid_counts = np.count_nonzero(
        valid_mask,
        axis=1,
    )

    usable = np.flatnonzero(
        valid_counts >= 100
    )

    selected_positions = np.linspace(
        0,
        len(usable) - 1,
        6,
    ).round().astype(int)

    selected_indices = usable[
        selected_positions
    ]

    all_valid_ranges = scan_ranges[
        valid_mask
    ]

    diagnostics = {
        "selected_scan_indices": [
            int(value)
            for value in selected_indices
        ],
        "valid_range_minimum_m": float(
            np.min(all_valid_ranges)
        ),
        "valid_range_median_m": float(
            np.median(all_valid_ranges)
        ),
        "valid_range_p95_m": float(
            np.percentile(
                all_valid_ranges,
                95,
            )
        ),
        "valid_range_p99_m": float(
            np.percentile(
                all_valid_ranges,
                99,
            )
        ),
        "valid_range_maximum_m": float(
            np.max(all_valid_ranges)
        ),
        "fractions_within_range_limits": {},
    }

    for limit in RANGE_LIMITS_M:
        diagnostics[
            "fractions_within_range_limits"
        ][str(limit)] = float(
            np.mean(
                all_valid_ranges <= limit
            )
        )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 11),
        constrained_layout=True,
    )

    histogram_axis = axes[0, 0]

    histogram_axis.hist(
        all_valid_ranges,
        bins=240,
        range=(1.0, 80.0),
        color="#9A6A3A",
        alpha=0.85,
    )

    for limit in RANGE_LIMITS_M[:-1]:
        histogram_axis.axvline(
            limit,
            color="black",
            linewidth=0.8,
            linestyle="--",
        )

    histogram_axis.set_title(
        "Distribution of Valid LaserScan Ranges"
    )

    histogram_axis.set_xlabel(
        "Range (m)"
    )

    histogram_axis.set_ylabel(
        "Beam count"
    )

    local_axis = axes[0, 1]

    colours = plt.cm.viridis(
        np.linspace(
            0.0,
            1.0,
            len(selected_indices),
        )
    )

    for colour, scan_index in zip(
        colours,
        selected_indices,
    ):
        ranges = scan_ranges[scan_index]

        valid = (
            valid_mask[scan_index]
            & np.isfinite(ranges)
            & (ranges <= 40.0)
        )

        local_x = (
            ranges[valid]
            * np.cos(scan_angles[valid])
        )

        local_y = (
            ranges[valid]
            * np.sin(scan_angles[valid])
        )

        local_axis.scatter(
            local_x,
            local_y,
            s=0.8,
            color=colour,
            alpha=0.65,
            linewidths=0,
            label=f"Scan {scan_index}",
        )

    local_axis.set_title(
        "Selected Scans in Local LiDAR Coordinates"
    )

    local_axis.set_xlabel(
        "Local X (m)"
    )

    local_axis.set_ylabel(
        "Local Y (m)"
    )

    local_axis.set_aspect(
        "equal",
        adjustable="box",
    )

    local_axis.legend(
        markerscale=4,
        fontsize=7,
    )

    global_axis = axes[1, 0]

    for colour, scan_index in zip(
        colours,
        selected_indices,
    ):
        ranges = scan_ranges[scan_index]

        valid = (
            valid_mask[scan_index]
            & np.isfinite(ranges)
            & (ranges <= 40.0)
        )

        angles_global = (
            scan_angles[valid]
            + pose_yaw[scan_index]
        )

        global_x = (
            pose_x[scan_index]
            + ranges[valid]
            * np.cos(angles_global)
        )

        global_y = (
            pose_y[scan_index]
            + ranges[valid]
            * np.sin(angles_global)
        )

        global_axis.scatter(
            global_x,
            global_y,
            s=0.8,
            color=colour,
            alpha=0.65,
            linewidths=0,
        )

        global_axis.scatter(
            pose_x[scan_index],
            pose_y[scan_index],
            s=28,
            color=colour,
            edgecolors="black",
            linewidths=0.4,
        )

    global_axis.plot(
        pose_x,
        pose_y,
        color="black",
        linewidth=0.8,
        alpha=0.8,
    )

    global_axis.set_title(
        "Selected Scans Transformed by Interpolated Odometry"
    )

    global_axis.set_xlabel(
        "Odometry X (m)"
    )

    global_axis.set_ylabel(
        "Odometry Y (m)"
    )

    global_axis.set_aspect(
        "equal",
        adjustable="box",
    )

    extent_axis = axes[1, 1]

    point_counts = []

    for limit in RANGE_LIMITS_M:
        point_counts.append(
            int(
                np.count_nonzero(
                    valid_mask
                    & (scan_ranges <= limit)
                )
            )
        )

    extent_axis.bar(
        [
            str(int(limit))
            for limit in RANGE_LIMITS_M
        ],
        point_counts,
        color="#3B82B5",
    )

    extent_axis.set_title(
        "Valid Point Count by Maximum Range"
    )

    extent_axis.set_xlabel(
        "Maximum retained range (m)"
    )

    extent_axis.set_ylabel(
        "Point count"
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

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.write_text(
        json.dumps(
            diagnostics,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 80)
    print("SIMULATED LIDAR DIAGNOSTIC COMPLETE")
    print("=" * 80)
    print(
        "Selected scan indices:",
        diagnostics["selected_scan_indices"],
    )
    print(
        "Range minimum m:",
        diagnostics[
            "valid_range_minimum_m"
        ],
    )
    print(
        "Range median m:",
        diagnostics[
            "valid_range_median_m"
        ],
    )
    print(
        "Range P95 m:",
        diagnostics[
            "valid_range_p95_m"
        ],
    )
    print(
        "Range P99 m:",
        diagnostics[
            "valid_range_p99_m"
        ],
    )
    print(
        "Range maximum m:",
        diagnostics[
            "valid_range_maximum_m"
        ],
    )

    for limit, fraction in diagnostics[
        "fractions_within_range_limits"
    ].items():
        print(
            f"Fraction within {limit} m:",
            f"{fraction:.6f}",
        )

    print("Figure:", OUTPUT_FIGURE)
    print("PDF:", OUTPUT_PDF)
    print("JSON:", OUTPUT_JSON)


if __name__ == "__main__":
    main()
