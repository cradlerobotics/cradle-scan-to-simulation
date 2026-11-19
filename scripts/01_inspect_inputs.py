#!/usr/bin/env python3

from pathlib import Path
import json
import sqlite3
import sys

import pye57


PROJECT_DIR = Path(__file__).resolve().parents[1]

E57_PATH = (
    PROJECT_DIR
    / "inputs"
    / "cradle_physical_scan.e57"
)

BAG_DIR = (
    PROJECT_DIR
    / "inputs"
    / "cradle_simulated_rosbag"
)

OUTPUT_JSON = (
    PROJECT_DIR
    / "config"
    / "input_manifest.json"
)

OUTPUT_TEXT = (
    PROJECT_DIR
    / "logs"
    / "01_input_inspection.txt"
)

REQUIRED_TOPICS = {
    "/ouster/scan": "sensor_msgs/msg/LaserScan",
    "/scoutv2/odom": "nav_msgs/msg/Odometry",
    "/scoutv2/imu": "sensor_msgs/msg/Imu",
    "/scoutv2/camera": "sensor_msgs/msg/Image",
    "/tf": "tf2_msgs/msg/TFMessage",
    "/cmd_vel": "geometry_msgs/msg/Twist",
}


def inspect_e57():
    if not E57_PATH.exists():
        raise FileNotFoundError(
            f"E57 input was not found: {E57_PATH}"
        )

    e57 = pye57.E57(str(E57_PATH))

    if e57.scan_count < 1:
        raise RuntimeError(
            "The E57 file contains no scans."
        )

    scans = []

    for index in range(e57.scan_count):
        header = e57.get_header(index)

        scan = {
            "index": index,
            "point_count": int(header.point_count),
        }

        try:
            position = e57.scan_position(index)
            scan["scan_position"] = [
                float(value)
                for value in position
            ]
        except Exception:
            scan["scan_position"] = None

        scans.append(scan)

    return {
        "path": str(E57_PATH.resolve()),
        "file_size_bytes": E57_PATH.stat().st_size,
        "scan_count": int(e57.scan_count),
        "scans": scans,
    }


def inspect_rosbag():
    if not BAG_DIR.exists():
        raise FileNotFoundError(
            f"ROS bag directory was not found: {BAG_DIR}"
        )

    metadata_path = BAG_DIR / "metadata.yaml"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"metadata.yaml was not found: {metadata_path}"
        )

    db3_files = sorted(BAG_DIR.glob("*.db3"))

    if len(db3_files) != 1:
        raise RuntimeError(
            "Expected exactly one DB3 file, "
            f"but found {len(db3_files)}."
        )

    db3_path = db3_files[0]

    connection = sqlite3.connect(
        f"file:{db3_path}?mode=ro",
        uri=True,
    )

    try:
        topic_rows = connection.execute(
            """
            SELECT id, name, type, serialization_format
            FROM topics
            ORDER BY name
            """
        ).fetchall()

        message_rows = connection.execute(
            """
            SELECT
                topics.name,
                COUNT(messages.id),
                MIN(messages.timestamp),
                MAX(messages.timestamp)
            FROM messages
            JOIN topics
                ON messages.topic_id = topics.id
            GROUP BY topics.id, topics.name
            ORDER BY topics.name
            """
        ).fetchall()

        overall_row = connection.execute(
            """
            SELECT
                COUNT(id),
                MIN(timestamp),
                MAX(timestamp)
            FROM messages
            """
        ).fetchone()

    finally:
        connection.close()

    topic_types = {
        row[1]: row[2]
        for row in topic_rows
    }

    topic_serialization = {
        row[1]: row[3]
        for row in topic_rows
    }

    missing_topics = []
    type_mismatches = []

    for topic_name, expected_type in REQUIRED_TOPICS.items():
        actual_type = topic_types.get(topic_name)

        if actual_type is None:
            missing_topics.append(topic_name)
        elif actual_type != expected_type:
            type_mismatches.append(
                {
                    "topic": topic_name,
                    "expected": expected_type,
                    "actual": actual_type,
                }
            )

    if missing_topics:
        raise RuntimeError(
            "Required topics are missing: "
            + ", ".join(missing_topics)
        )

    if type_mismatches:
        raise RuntimeError(
            "Topic type mismatch detected: "
            + json.dumps(type_mismatches)
        )

    topic_statistics = {}

    for name, count, minimum, maximum in message_rows:
        duration_seconds = 0.0

        if (
            minimum is not None
            and maximum is not None
            and maximum >= minimum
        ):
            duration_seconds = (
                maximum - minimum
            ) / 1_000_000_000.0

        average_rate_hz = 0.0

        if duration_seconds > 0.0:
            average_rate_hz = (
                max(count - 1, 0)
                / duration_seconds
            )

        topic_statistics[name] = {
            "type": topic_types[name],
            "serialization_format": (
                topic_serialization[name]
            ),
            "message_count": int(count),
            "first_timestamp_ns": int(minimum),
            "last_timestamp_ns": int(maximum),
            "duration_seconds": duration_seconds,
            "average_rate_hz": average_rate_hz,
        }

    total_count, first_timestamp, last_timestamp = overall_row

    bag_duration_seconds = (
        last_timestamp - first_timestamp
    ) / 1_000_000_000.0

    return {
        "directory": str(BAG_DIR.resolve()),
        "db3_path": str(db3_path.resolve()),
        "metadata_path": str(metadata_path.resolve()),
        "db3_size_bytes": db3_path.stat().st_size,
        "message_count": int(total_count),
        "first_timestamp_ns": int(first_timestamp),
        "last_timestamp_ns": int(last_timestamp),
        "duration_seconds": bag_duration_seconds,
        "required_topics": REQUIRED_TOPICS,
        "topic_statistics": topic_statistics,
    }


def build_text_report(manifest):
    e57 = manifest["e57"]
    bag = manifest["rosbag"]

    lines = [
        "=" * 80,
        "CRADLE LiDAR FIDELITY INPUT INSPECTION",
        "=" * 80,
        "",
        "E57 PHYSICAL REFERENCE",
        "-" * 80,
        f"Path: {e57['path']}",
        f"Size bytes: {e57['file_size_bytes']:,}",
        f"Scan count: {e57['scan_count']}",
    ]

    for scan in e57["scans"]:
        lines.extend(
            [
                "",
                f"Scan index: {scan['index']}",
                f"Point count: {scan['point_count']:,}",
                f"Scan position: {scan['scan_position']}",
            ]
        )

    lines.extend(
        [
            "",
            "SIMULATED ROS 2 BAG",
            "-" * 80,
            f"Directory: {bag['directory']}",
            f"DB3 path: {bag['db3_path']}",
            f"DB3 size bytes: {bag['db3_size_bytes']:,}",
            f"Total messages: {bag['message_count']:,}",
            f"Duration seconds: {bag['duration_seconds']:.6f}",
            "",
            "TOPIC STATISTICS",
            "-" * 80,
        ]
    )

    for topic_name in sorted(
        bag["topic_statistics"]
    ):
        stats = bag["topic_statistics"][topic_name]

        lines.extend(
            [
                "",
                f"Topic: {topic_name}",
                f"Type: {stats['type']}",
                (
                    "Serialization format: "
                    f"{stats['serialization_format']}"
                ),
                (
                    "Message count: "
                    f"{stats['message_count']:,}"
                ),
                (
                    "Duration seconds: "
                    f"{stats['duration_seconds']:.6f}"
                ),
                (
                    "Average rate Hz: "
                    f"{stats['average_rate_hz']:.6f}"
                ),
            ]
        )

    lines.extend(
        [
            "",
            "=" * 80,
            "INPUT INSPECTION PASSED",
            "=" * 80,
        ]
    )

    return "\n".join(lines) + "\n"


def main():
    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_TEXT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {
        "project_directory": str(PROJECT_DIR),
        "e57": inspect_e57(),
        "rosbag": inspect_rosbag(),
    }

    OUTPUT_JSON.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    report = build_text_report(manifest)

    OUTPUT_TEXT.write_text(
        report,
        encoding="utf-8",
    )

    print(report, end="")
    print(f"JSON manifest: {OUTPUT_JSON}")
    print(f"Text report: {OUTPUT_TEXT}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )
        raise
