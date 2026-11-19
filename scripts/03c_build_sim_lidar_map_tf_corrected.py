#!/usr/bin/env python3

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]

INPUT_NPZ = (
    PROJECT_DIR
    / "intermediate"
    / "scan_odometry_extracted.npz"
)

OUTPUT_POINTS = (
    PROJECT_DIR
    / "intermediate"
    / "sim_lidar_global_points_tf_corrected.npy"
)

OUTPUT_TRAJECTORY = (
    PROJECT_DIR
    / "intermediate"
    / "sim_odometry_timestamped_tf_corrected.npy"
)

OUTPUT_SCAN_INDEX = (
    PROJECT_DIR
    / "intermediate"
    / "sim_lidar_scan_index_tf_corrected.npy"
)

OUTPUT_FIGURE = (
    PROJECT_DIR
    / "figures"
    / "sim_lidar_global_map_tf_corrected.png"
)

OUTPUT_PDF = (
    PROJECT_DIR
    / "figures"
    / "sim_lidar_global_map_tf_corrected.pdf"
)

OUTPUT_REPORT = (
    PROJECT_DIR
    / "logs"
    / "03c_build_sim_lidar_map_tf_corrected.txt"
)

OUTPUT_JSON = (
    PROJECT_DIR
    / "config"
    / "sim_lidar_map_tf_corrected_metadata.json"
)

VOXEL_SIZE_M = 0.03

MIN_VALID_RANGE_M = 1.0
MAX_VALID_RANGE_M = 15.0

MIN_VALID_BEAMS_PER_SCAN = 50

LIDAR_OFFSET_X_M = 0.000000300
LIDAR_OFFSET_Y_M = -0.000000304
LIDAR_YAW_OFFSET_RAD = 0.0


def interpolate_odometry(
    scan_time_seconds,
    odom_time_seconds,
    odom_positions,
    odom_yaws,
):
    if np.any(np.diff(odom_time_seconds) <= 0.0):
        raise RuntimeError(
            "Odometry timestamps are not strictly increasing."
        )

    unwrapped_yaw = np.unwrap(odom_yaws)

    interpolated_x = np.interp(
        scan_time_seconds,
        odom_time_seconds,
        odom_positions[:, 0],
    )

    interpolated_y = np.interp(
        scan_time_seconds,
        odom_time_seconds,
        odom_positions[:, 1],
    )

    interpolated_yaw = np.interp(
        scan_time_seconds,
        odom_time_seconds,
        unwrapped_yaw,
    )

    return (
        interpolated_x,
        interpolated_y,
        interpolated_yaw,
    )


def voxel_downsample(points, scan_indices, voxel_size):
    if points.size == 0:
        raise RuntimeError(
            "Cannot downsample an empty point cloud."
        )

    voxel_coordinates = np.floor(
        points / voxel_size
    ).astype(np.int64)

    _, unique_indices = np.unique(
        voxel_coordinates,
        axis=0,
        return_index=True,
    )

    unique_indices = np.sort(unique_indices)

    return (
        points[unique_indices],
        scan_indices[unique_indices],
    )


def robust_extent(values):
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return {
            "minimum": None,
            "maximum": None,
            "p01": None,
            "p99": None,
            "extent": None,
        }

    return {
        "minimum": float(np.min(finite)),
        "maximum": float(np.max(finite)),
        "p01": float(np.percentile(finite, 1)),
        "p99": float(np.percentile(finite, 99)),
        "extent": float(np.ptp(finite)),
    }


def main():
    if not INPUT_NPZ.exists():
        raise FileNotFoundError(
            f"Extracted array archive not found: {INPUT_NPZ}"
        )

    OUTPUT_POINTS.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_FIGURE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = np.load(INPUT_NPZ)

    scan_time_seconds = data[
        "scan_time_seconds"
    ].astype(np.float64)

    scan_ranges = data[
        "scan_ranges"
    ].astype(np.float64)

    scan_angles = data[
        "scan_angles"
    ].astype(np.float64)

    extracted_valid_mask = data[
        "scan_valid_mask"
    ].astype(bool)

    odom_time_seconds = data[
        "odom_time_seconds"
    ].astype(np.float64)

    odom_positions = data[
        "odom_positions"
    ].astype(np.float64)

    odom_yaws = data[
        "odom_yaws"
    ].astype(np.float64)

    if scan_ranges.ndim != 2:
        raise RuntimeError(
            "scan_ranges must be a two-dimensional array."
        )

    if scan_ranges.shape[1] != scan_angles.size:
        raise RuntimeError(
            "LaserScan beam count does not match angle count."
        )

    (
        scan_pose_x,
        scan_pose_y,
        scan_pose_yaw,
    ) = interpolate_odometry(
        scan_time_seconds,
        odom_time_seconds,
        odom_positions,
        odom_yaws,
    )

    sensor_yaw = (
        scan_pose_yaw
        + LIDAR_YAW_OFFSET_RAD
    )

    cos_robot_yaw = np.cos(scan_pose_yaw)
    sin_robot_yaw = np.sin(scan_pose_yaw)

    sensor_origin_x = (
        scan_pose_x
        + cos_robot_yaw * LIDAR_OFFSET_X_M
        - sin_robot_yaw * LIDAR_OFFSET_Y_M
    )

    sensor_origin_y = (
        scan_pose_y
        + sin_robot_yaw * LIDAR_OFFSET_X_M
        + cos_robot_yaw * LIDAR_OFFSET_Y_M
    )

    global_point_blocks = []
    global_scan_index_blocks = []

    accepted_scans = 0
    rejected_scans = 0
    raw_valid_point_count = 0

    for scan_index in range(scan_ranges.shape[0]):
        ranges = scan_ranges[scan_index]

        valid = (
            extracted_valid_mask[scan_index]
            & np.isfinite(ranges)
            & (ranges >= MIN_VALID_RANGE_M)
            & (ranges <= MAX_VALID_RANGE_M)
        )

        valid_count = int(
            np.count_nonzero(valid)
        )

        if valid_count < MIN_VALID_BEAMS_PER_SCAN:
            rejected_scans += 1
            continue

        # Recorded TF:
        # base_link -> ouster_lidar
        # roll = pi rad, pitch = 0, yaw = 0.
        #
        # For a planar LaserScan, the 180-degree X-axis roll
        # preserves local X and reverses local Y. Therefore,
        # the LiDAR scan angle must be negated before applying
        # the robot yaw in the odometry frame.
        beam_angles = (
            sensor_yaw[scan_index]
            - scan_angles[valid]
        )

        valid_ranges = ranges[valid]

        global_x = (
            sensor_origin_x[scan_index]
            + valid_ranges * np.cos(beam_angles)
        )

        global_y = (
            sensor_origin_y[scan_index]
            + valid_ranges * np.sin(beam_angles)
        )

        points = np.column_stack(
            (global_x, global_y)
        )

        finite_points = np.all(
            np.isfinite(points),
            axis=1,
        )

        points = points[finite_points]

        if points.size == 0:
            rejected_scans += 1
            continue

        global_point_blocks.append(points)

        global_scan_index_blocks.append(
            np.full(
                points.shape[0],
                scan_index,
                dtype=np.int32,
            )
        )

        accepted_scans += 1
        raw_valid_point_count += points.shape[0]

    if not global_point_blocks:
        raise RuntimeError(
            "No valid global LiDAR points were generated."
        )

    raw_points = np.vstack(
        global_point_blocks
    ).astype(np.float64)

    raw_scan_indices = np.concatenate(
        global_scan_index_blocks
    )

    (
        map_points,
        map_scan_indices,
    ) = voxel_downsample(
        raw_points,
        raw_scan_indices,
        VOXEL_SIZE_M,
    )

    trajectory = np.column_stack(
        (
            scan_time_seconds,
            sensor_origin_x,
            sensor_origin_y,
            sensor_yaw,
        )
    ).astype(np.float64)

    np.save(
        OUTPUT_POINTS,
        map_points,
    )

    np.save(
        OUTPUT_TRAJECTORY,
        trajectory,
    )

    np.save(
        OUTPUT_SCAN_INDEX,
        map_scan_indices,
    )

    point_x_stats = robust_extent(
        map_points[:, 0]
    )

    point_y_stats = robust_extent(
        map_points[:, 1]
    )

    trajectory_x_stats = robust_extent(
        trajectory[:, 1]
    )

    trajectory_y_stats = robust_extent(
        trajectory[:, 2]
    )

    metadata = {
        "input_archive": str(INPUT_NPZ),
        "output_points": str(OUTPUT_POINTS),
        "output_trajectory": str(
            OUTPUT_TRAJECTORY
        ),
        "output_scan_index": str(
            OUTPUT_SCAN_INDEX
        ),
        "voxel_size_m": VOXEL_SIZE_M,
        "minimum_valid_range_m": (
            MIN_VALID_RANGE_M
        ),
        "maximum_valid_range_m": (
            MAX_VALID_RANGE_M
        ),
        "minimum_valid_beams_per_scan": (
            MIN_VALID_BEAMS_PER_SCAN
        ),
        "lidar_offset_x_m": LIDAR_OFFSET_X_M,
        "lidar_offset_y_m": LIDAR_OFFSET_Y_M,
        "lidar_yaw_offset_rad": (
            LIDAR_YAW_OFFSET_RAD
        ),
        "scan_count_total": int(
            scan_ranges.shape[0]
        ),
        "scan_count_accepted": accepted_scans,
        "scan_count_rejected": rejected_scans,
        "raw_valid_point_count": int(
            raw_valid_point_count
        ),
        "voxel_point_count": int(
            map_points.shape[0]
        ),
        "map_x_statistics_m": point_x_stats,
        "map_y_statistics_m": point_y_stats,
        "trajectory_x_statistics_m": (
            trajectory_x_stats
        ),
        "trajectory_y_statistics_m": (
            trajectory_y_stats
        ),
    }

    OUTPUT_JSON.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(
        figsize=(12, 9),
        constrained_layout=True,
    )

    ax.scatter(
        map_points[:, 0],
        map_points[:, 1],
        s=0.12,
        c="#9A6A3A",
        alpha=0.65,
        linewidths=0,
        rasterized=True,
        label="Simulated LiDAR map",
    )

    ax.plot(
        trajectory[:, 1],
        trajectory[:, 2],
        color="#111111",
        linewidth=1.1,
        alpha=0.9,
        label="Robot trajectory",
    )

    ax.scatter(
        trajectory[0, 1],
        trajectory[0, 2],
        s=50,
        c="#18A558",
        marker="o",
        edgecolors="black",
        linewidths=0.6,
        label="Trajectory start",
        zorder=5,
    )

    ax.scatter(
        trajectory[-1, 1],
        trajectory[-1, 2],
        s=55,
        c="#D62728",
        marker="X",
        edgecolors="black",
        linewidths=0.6,
        label="Trajectory end",
        zorder=5,
    )

    ax.set_title(
        "TF-Corrected Simulated LiDAR Map and Robot Trajectory"
    )

    ax.set_xlabel(
        "Odometry X (m)"
    )

    ax.set_ylabel(
        "Odometry Y (m)"
    )

    ax.set_aspect(
        "equal",
        adjustable="box",
    )

    ax.grid(
        True,
        linewidth=0.35,
        alpha=0.3,
    )

    ax.legend(
        loc="best",
        frameon=True,
        markerscale=2.5,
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

    report_lines = [
        "=" * 80,
        "CRADLE TF-CORRECTED SIMULATED LIDAR GLOBAL MAP",
        "=" * 80,
        "",
        f"Input archive: {INPUT_NPZ}",
        "",
        "MAP PARAMETERS",
        "-" * 80,
        f"Voxel size m: {VOXEL_SIZE_M:.6f}",
        (
            "Accepted range m: "
            f"{MIN_VALID_RANGE_M:.3f}"
            " to "
            f"{MAX_VALID_RANGE_M:.3f}"
        ),
        (
            "Minimum valid beams per scan: "
            f"{MIN_VALID_BEAMS_PER_SCAN}"
        ),
        (
            "LiDAR offset X m: "
            f"{LIDAR_OFFSET_X_M:.6f}"
        ),
        (
            "LiDAR offset Y m: "
            f"{LIDAR_OFFSET_Y_M:.6f}"
        ),
        (
            "LiDAR yaw offset rad: "
            f"{LIDAR_YAW_OFFSET_RAD:.6f}"
        ),
        "",
        "MAP RESULTS",
        "-" * 80,
        (
            "Total scans: "
            f"{scan_ranges.shape[0]:,}"
        ),
        (
            "Accepted scans: "
            f"{accepted_scans:,}"
        ),
        (
            "Rejected scans: "
            f"{rejected_scans:,}"
        ),
        (
            "Raw valid points: "
            f"{raw_valid_point_count:,}"
        ),
        (
            "Voxel-downsampled points: "
            f"{map_points.shape[0]:,}"
        ),
        (
            "Map X range m: "
            f"{point_x_stats['minimum']:.6f}"
            " to "
            f"{point_x_stats['maximum']:.6f}"
        ),
        (
            "Map Y range m: "
            f"{point_y_stats['minimum']:.6f}"
            " to "
            f"{point_y_stats['maximum']:.6f}"
        ),
        (
            "Trajectory X range m: "
            f"{trajectory_x_stats['minimum']:.6f}"
            " to "
            f"{trajectory_x_stats['maximum']:.6f}"
        ),
        (
            "Trajectory Y range m: "
            f"{trajectory_y_stats['minimum']:.6f}"
            " to "
            f"{trajectory_y_stats['maximum']:.6f}"
        ),
        "",
        "IMPORTANT ASSUMPTION",
        "-" * 80,
        (
            "The map uses the recorded base_link-to-ouster_lidar "
            "transform: translation X=0.000000300 m, "
            "Y=-0.000000304 m, Z=0.127976477 m; "
            "roll=pi rad, pitch approximately zero, yaw=0 rad."
        ),
        (
            "The 180-degree roll is applied to the planar scan "
            "by reversing the LaserScan angle sign before adding "
            "the interpolated robot yaw."
        ),
        "",
        f"Saved points: {OUTPUT_POINTS}",
        f"Saved trajectory: {OUTPUT_TRAJECTORY}",
        f"Saved figure: {OUTPUT_FIGURE}",
        f"Saved PDF: {OUTPUT_PDF}",
        "",
        "=" * 80,
        "GLOBAL MAP GENERATION PASSED",
        "=" * 80,
    ]

    report = "\n".join(
        report_lines
    ) + "\n"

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
