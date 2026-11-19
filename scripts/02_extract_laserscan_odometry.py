#!/usr/bin/env python3

from pathlib import Path
import json
import math
import sys

import numpy as np
import rosbag2_py

from geometry_msgs.msg import Quaternion
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import LaserScan


PROJECT_DIR = Path(__file__).resolve().parents[1]

BAG_DIR = (
    PROJECT_DIR
    / "inputs"
    / "cradle_simulated_rosbag"
)

OUTPUT_NPZ = (
    PROJECT_DIR
    / "intermediate"
    / "scan_odometry_extracted.npz"
)

OUTPUT_REPORT = (
    PROJECT_DIR
    / "logs"
    / "02_scan_odometry_extraction.txt"
)

OUTPUT_JSON = (
    PROJECT_DIR
    / "config"
    / "scan_odometry_metadata.json"
)

SCAN_TOPIC = "/ouster/scan"
ODOM_TOPIC = "/scoutv2/odom"


def quaternion_to_yaw(quaternion: Quaternion) -> float:
    x = float(quaternion.x)
    y = float(quaternion.y)
    z = float(quaternion.z)
    w = float(quaternion.w)

    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)

    return math.atan2(sin_yaw, cos_yaw)


def open_bag():
    reader = rosbag2_py.SequentialReader()

    storage_options = rosbag2_py.StorageOptions(
        uri=str(BAG_DIR.resolve()),
        storage_id="sqlite3",
    )

    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader.open(
        storage_options,
        converter_options,
    )

    return reader


def main():
    if not BAG_DIR.exists():
        raise FileNotFoundError(
            f"ROS bag was not found: {BAG_DIR}"
        )

    OUTPUT_NPZ.parent.mkdir(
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

    reader = open_bag()

    available_topics = {
        topic.name: topic.type
        for topic in reader.get_all_topics_and_types()
    }

    if available_topics.get(SCAN_TOPIC) != "sensor_msgs/msg/LaserScan":
        raise RuntimeError(
            f"Required LaserScan topic is unavailable: {SCAN_TOPIC}"
        )

    if available_topics.get(ODOM_TOPIC) != "nav_msgs/msg/Odometry":
        raise RuntimeError(
            f"Required odometry topic is unavailable: {ODOM_TOPIC}"
        )

    scan_timestamps_ns = []
    scan_ranges = []

    scan_frame_ids = set()
    scan_parameter_sets = set()

    odom_timestamps_ns = []
    odom_positions = []
    odom_quaternions = []
    odom_yaws = []

    odom_frame_ids = set()
    odom_child_frame_ids = set()

    scan_message_count = 0
    odom_message_count = 0

    while reader.has_next():
        topic_name, serialised_data, timestamp_ns = (
            reader.read_next()
        )

        if topic_name == SCAN_TOPIC:
            message = deserialize_message(
                serialised_data,
                LaserScan,
            )

            ranges = np.asarray(
                message.ranges,
                dtype=np.float32,
            )

            scan_timestamps_ns.append(
                int(timestamp_ns)
            )

            scan_ranges.append(ranges)

            scan_frame_ids.add(
                str(message.header.frame_id)
            )

            scan_parameter_sets.add(
                (
                    ranges.size,
                    float(message.angle_min),
                    float(message.angle_max),
                    float(message.angle_increment),
                    float(message.range_min),
                    float(message.range_max),
                    float(message.scan_time),
                )
            )

            scan_message_count += 1

        elif topic_name == ODOM_TOPIC:
            message = deserialize_message(
                serialised_data,
                Odometry,
            )

            position = message.pose.pose.position
            orientation = message.pose.pose.orientation

            odom_timestamps_ns.append(
                int(timestamp_ns)
            )

            odom_positions.append(
                (
                    float(position.x),
                    float(position.y),
                    float(position.z),
                )
            )

            odom_quaternions.append(
                (
                    float(orientation.x),
                    float(orientation.y),
                    float(orientation.z),
                    float(orientation.w),
                )
            )

            odom_yaws.append(
                quaternion_to_yaw(orientation)
            )

            odom_frame_ids.add(
                str(message.header.frame_id)
            )

            odom_child_frame_ids.add(
                str(message.child_frame_id)
            )

            odom_message_count += 1

    if scan_message_count == 0:
        raise RuntimeError(
            "No LaserScan messages were extracted."
        )

    if odom_message_count == 0:
        raise RuntimeError(
            "No odometry messages were extracted."
        )

    if len(scan_parameter_sets) != 1:
        raise RuntimeError(
            "LaserScan geometry changed during recording. "
            f"Unique parameter sets: {len(scan_parameter_sets)}"
        )

    beam_counts = {
        ranges.size
        for ranges in scan_ranges
    }

    if len(beam_counts) != 1:
        raise RuntimeError(
            "LaserScan beam count changed during recording."
        )

    scan_ranges_array = np.stack(
        scan_ranges,
        axis=0,
    )

    scan_timestamps_array = np.asarray(
        scan_timestamps_ns,
        dtype=np.int64,
    )

    odom_timestamps_array = np.asarray(
        odom_timestamps_ns,
        dtype=np.int64,
    )

    odom_positions_array = np.asarray(
        odom_positions,
        dtype=np.float64,
    )

    odom_quaternions_array = np.asarray(
        odom_quaternions,
        dtype=np.float64,
    )

    odom_yaws_array = np.asarray(
        odom_yaws,
        dtype=np.float64,
    )

    (
        beam_count,
        angle_min,
        angle_max,
        angle_increment,
        range_min,
        range_max,
        scan_time,
    ) = next(iter(scan_parameter_sets))

    angles = (
        angle_min
        + np.arange(
            beam_count,
            dtype=np.float64,
        )
        * angle_increment
    )

    valid_scan_values = (
        np.isfinite(scan_ranges_array)
        & (scan_ranges_array >= range_min)
        & (scan_ranges_array <= range_max)
    )

    valid_count_per_scan = np.count_nonzero(
        valid_scan_values,
        axis=1,
    )

    first_timestamp_ns = min(
        int(scan_timestamps_array[0]),
        int(odom_timestamps_array[0]),
    )

    scan_time_seconds = (
        scan_timestamps_array - first_timestamp_ns
    ) / 1_000_000_000.0

    odom_time_seconds = (
        odom_timestamps_array - first_timestamp_ns
    ) / 1_000_000_000.0

    np.savez_compressed(
        OUTPUT_NPZ,
        scan_timestamps_ns=scan_timestamps_array,
        scan_time_seconds=scan_time_seconds,
        scan_ranges=scan_ranges_array,
        scan_angles=angles,
        scan_valid_mask=valid_scan_values,
        odom_timestamps_ns=odom_timestamps_array,
        odom_time_seconds=odom_time_seconds,
        odom_positions=odom_positions_array,
        odom_quaternions=odom_quaternions_array,
        odom_yaws=odom_yaws_array,
    )

    metadata = {
        "bag_directory": str(BAG_DIR.resolve()),
        "scan_topic": SCAN_TOPIC,
        "odom_topic": ODOM_TOPIC,
        "scan_message_count": scan_message_count,
        "odom_message_count": odom_message_count,
        "scan_frame_ids": sorted(scan_frame_ids),
        "odom_frame_ids": sorted(odom_frame_ids),
        "odom_child_frame_ids": sorted(
            odom_child_frame_ids
        ),
        "beam_count": int(beam_count),
        "angle_min_rad": angle_min,
        "angle_max_rad": angle_max,
        "angle_increment_rad": angle_increment,
        "calculated_last_angle_rad": float(
            angles[-1]
        ),
        "field_of_view_degrees": float(
            np.degrees(
                angle_increment
                * max(beam_count - 1, 0)
            )
        ),
        "range_min_m": range_min,
        "range_max_m": range_max,
        "scan_time_s": scan_time,
        "median_valid_beams_per_scan": float(
            np.median(valid_count_per_scan)
        ),
        "minimum_valid_beams_per_scan": int(
            np.min(valid_count_per_scan)
        ),
        "maximum_valid_beams_per_scan": int(
            np.max(valid_count_per_scan)
        ),
        "trajectory_x_min_m": float(
            np.min(odom_positions_array[:, 0])
        ),
        "trajectory_x_max_m": float(
            np.max(odom_positions_array[:, 0])
        ),
        "trajectory_y_min_m": float(
            np.min(odom_positions_array[:, 1])
        ),
        "trajectory_y_max_m": float(
            np.max(odom_positions_array[:, 1])
        ),
        "trajectory_x_extent_m": float(
            np.ptp(odom_positions_array[:, 0])
        ),
        "trajectory_y_extent_m": float(
            np.ptp(odom_positions_array[:, 1])
        ),
        "first_timestamp_ns": first_timestamp_ns,
    }

    OUTPUT_JSON.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    report_lines = [
        "=" * 80,
        "CRADLE LASERSCAN AND ODOMETRY EXTRACTION",
        "=" * 80,
        "",
        f"Bag: {BAG_DIR.resolve()}",
        "",
        "LASERSCAN",
        "-" * 80,
        f"Topic: {SCAN_TOPIC}",
        f"Frame IDs: {sorted(scan_frame_ids)}",
        f"Messages: {scan_message_count:,}",
        f"Beam count: {beam_count:,}",
        f"Angle minimum rad: {angle_min:.12f}",
        f"Angle maximum rad: {angle_max:.12f}",
        (
            "Calculated last angle rad: "
            f"{angles[-1]:.12f}"
        ),
        (
            "Angular increment rad: "
            f"{angle_increment:.12f}"
        ),
        (
            "Field of view degrees: "
            f"{metadata['field_of_view_degrees']:.6f}"
        ),
        f"Range minimum m: {range_min:.6f}",
        f"Range maximum m: {range_max:.6f}",
        f"Scan time s: {scan_time:.6f}",
        (
            "Median valid beams per scan: "
            f"{metadata['median_valid_beams_per_scan']:.1f}"
        ),
        (
            "Valid beams range: "
            f"{metadata['minimum_valid_beams_per_scan']}"
            " to "
            f"{metadata['maximum_valid_beams_per_scan']}"
        ),
        "",
        "ODOMETRY",
        "-" * 80,
        f"Topic: {ODOM_TOPIC}",
        f"Frame IDs: {sorted(odom_frame_ids)}",
        (
            "Child frame IDs: "
            f"{sorted(odom_child_frame_ids)}"
        ),
        f"Messages: {odom_message_count:,}",
        (
            "X range m: "
            f"{metadata['trajectory_x_min_m']:.6f}"
            " to "
            f"{metadata['trajectory_x_max_m']:.6f}"
        ),
        (
            "Y range m: "
            f"{metadata['trajectory_y_min_m']:.6f}"
            " to "
            f"{metadata['trajectory_y_max_m']:.6f}"
        ),
        (
            "X extent m: "
            f"{metadata['trajectory_x_extent_m']:.6f}"
        ),
        (
            "Y extent m: "
            f"{metadata['trajectory_y_extent_m']:.6f}"
        ),
        "",
        f"Saved array archive: {OUTPUT_NPZ}",
        f"Saved metadata: {OUTPUT_JSON}",
        "",
        "=" * 80,
        "EXTRACTION PASSED",
        "=" * 80,
    ]

    report = "\n".join(report_lines) + "\n"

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
