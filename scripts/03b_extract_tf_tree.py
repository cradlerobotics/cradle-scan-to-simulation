#!/usr/bin/env python3

from collections import defaultdict
from pathlib import Path
import json
import math
import sys

import numpy as np
import rosbag2_py

from rclpy.serialization import deserialize_message
from tf2_msgs.msg import TFMessage


PROJECT_DIR = Path(__file__).resolve().parents[1]

BAG_DIR = (
    PROJECT_DIR
    / "inputs"
    / "cradle_simulated_rosbag"
)

OUTPUT_JSON = (
    PROJECT_DIR
    / "config"
    / "tf_tree_summary.json"
)

OUTPUT_REPORT = (
    PROJECT_DIR
    / "logs"
    / "03b_tf_tree_summary.txt"
)

TF_TOPIC = "/tf"


def quaternion_to_rpy(x, y, z, w):
    sin_roll = 2.0 * (w * x + y * z)
    cos_roll = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sin_roll, cos_roll)

    sin_pitch = 2.0 * (w * y - z * x)
    sin_pitch = max(-1.0, min(1.0, sin_pitch))
    pitch = math.asin(sin_pitch)

    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(sin_yaw, cos_yaw)

    return roll, pitch, yaw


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
            f"ROS bag not found: {BAG_DIR}"
        )

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    reader = open_bag()

    topic_types = {
        topic.name: topic.type
        for topic in reader.get_all_topics_and_types()
    }

    if topic_types.get(TF_TOPIC) != "tf2_msgs/msg/TFMessage":
        raise RuntimeError(
            f"Required TF topic unavailable: {TF_TOPIC}"
        )

    edge_samples = defaultdict(list)
    tf_message_count = 0
    transform_count = 0

    while reader.has_next():
        topic_name, serialised_data, timestamp_ns = (
            reader.read_next()
        )

        if topic_name != TF_TOPIC:
            continue

        message = deserialize_message(
            serialised_data,
            TFMessage,
        )

        tf_message_count += 1

        for transform in message.transforms:
            parent = str(
                transform.header.frame_id
            ).strip().lstrip("/")

            child = str(
                transform.child_frame_id
            ).strip().lstrip("/")

            translation = transform.transform.translation
            rotation = transform.transform.rotation

            roll, pitch, yaw = quaternion_to_rpy(
                float(rotation.x),
                float(rotation.y),
                float(rotation.z),
                float(rotation.w),
            )

            edge_samples[(parent, child)].append(
                (
                    int(timestamp_ns),
                    float(translation.x),
                    float(translation.y),
                    float(translation.z),
                    float(rotation.x),
                    float(rotation.y),
                    float(rotation.z),
                    float(rotation.w),
                    roll,
                    pitch,
                    yaw,
                )
            )

            transform_count += 1

    if not edge_samples:
        raise RuntimeError(
            "No TF transforms were extracted."
        )

    edge_records = []

    for (parent, child), samples in sorted(
        edge_samples.items()
    ):
        array = np.asarray(
            samples,
            dtype=np.float64,
        )

        translation_std = np.std(
            array[:, 1:4],
            axis=0,
        )

        rotation_std = np.std(
            array[:, 4:8],
            axis=0,
        )

        record = {
            "parent_frame": parent,
            "child_frame": child,
            "sample_count": int(array.shape[0]),
            "translation_median_m": {
                "x": float(np.median(array[:, 1])),
                "y": float(np.median(array[:, 2])),
                "z": float(np.median(array[:, 3])),
            },
            "translation_std_m": {
                "x": float(translation_std[0]),
                "y": float(translation_std[1]),
                "z": float(translation_std[2]),
            },
            "quaternion_median": {
                "x": float(np.median(array[:, 4])),
                "y": float(np.median(array[:, 5])),
                "z": float(np.median(array[:, 6])),
                "w": float(np.median(array[:, 7])),
            },
            "rpy_median_rad": {
                "roll": float(np.median(array[:, 8])),
                "pitch": float(np.median(array[:, 9])),
                "yaw": float(np.median(array[:, 10])),
            },
            "rotation_component_std": {
                "x": float(rotation_std[0]),
                "y": float(rotation_std[1]),
                "z": float(rotation_std[2]),
                "w": float(rotation_std[3]),
            },
        }

        edge_records.append(record)

    output = {
        "bag_directory": str(BAG_DIR.resolve()),
        "tf_topic": TF_TOPIC,
        "tf_message_count": tf_message_count,
        "transform_count": transform_count,
        "unique_edges": len(edge_records),
        "edges": edge_records,
    }

    OUTPUT_JSON.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    lines = [
        "=" * 80,
        "RECORDED TF TREE SUMMARY",
        "=" * 80,
        f"TF messages: {tf_message_count:,}",
        f"Transforms: {transform_count:,}",
        f"Unique parent-child edges: {len(edge_records)}",
        "",
    ]

    for record in edge_records:
        translation = record[
            "translation_median_m"
        ]

        rpy = record[
            "rpy_median_rad"
        ]

        lines.extend(
            [
                "-" * 80,
                (
                    f"{record['parent_frame']} -> "
                    f"{record['child_frame']}"
                ),
                f"Samples: {record['sample_count']:,}",
                (
                    "Median translation XYZ m: "
                    f"{translation['x']:.9f}, "
                    f"{translation['y']:.9f}, "
                    f"{translation['z']:.9f}"
                ),
                (
                    "Median RPY rad: "
                    f"{rpy['roll']:.9f}, "
                    f"{rpy['pitch']:.9f}, "
                    f"{rpy['yaw']:.9f}"
                ),
                (
                    "Median yaw degrees: "
                    f"{math.degrees(rpy['yaw']):.6f}"
                ),
                "",
            ]
        )

    lidar_matches = [
        record
        for record in edge_records
        if (
            "ouster" in record["parent_frame"].lower()
            or "ouster" in record["child_frame"].lower()
            or "lidar" in record["parent_frame"].lower()
            or "lidar" in record["child_frame"].lower()
        )
    ]

    lines.extend(
        [
            "=" * 80,
            "LIDAR-RELATED TF EDGES",
            "=" * 80,
        ]
    )

    if lidar_matches:
        for record in lidar_matches:
            lines.append(
                f"{record['parent_frame']} -> "
                f"{record['child_frame']}"
            )
    else:
        lines.append(
            "No LiDAR-related TF edge was recorded."
        )

    lines.extend(
        [
            "",
            f"JSON: {OUTPUT_JSON}",
            f"Report: {OUTPUT_REPORT}",
            "",
            "=" * 80,
            "TF EXTRACTION PASSED",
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
