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

OUTPUT_DIR = (
    PROJECT_DIR
    / "intermediate"
    / "e57_slices"
)

OUTPUT_FIGURE = (
    PROJECT_DIR
    / "figures"
    / "e57_candidate_slices.png"
)

OUTPUT_PDF = (
    PROJECT_DIR
    / "figures"
    / "e57_candidate_slices.pdf"
)

OUTPUT_JSON = (
    PROJECT_DIR
    / "results"
    / "e57_candidate_slices.json"
)

OUTPUT_REPORT = (
    PROJECT_DIR
    / "logs"
    / "04b_extract_e57_candidate_slices.txt"
)

FLOOR_Z_M = -0.475

HEIGHTS_ABOVE_FLOOR_M = [
    0.70,
    0.90,
    1.10,
    1.30,
]

SLICE_HALF_THICKNESS_M = 0.025
VOXEL_SIZE_M = 0.02


def voxel_downsample(points, voxel_size):
    if points.shape[0] == 0:
        return points

    voxel_indices = np.floor(
        points / voxel_size
    ).astype(np.int64)

    _, first_indices = np.unique(
        voxel_indices,
        axis=0,
        return_index=True,
    )

    return points[
        np.sort(first_indices)
    ]


def main():
    if not E57_PATH.exists():
        raise FileNotFoundError(
            f"E57 file not found: {E57_PATH}"
        )

    OUTPUT_DIR.mkdir(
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

    print(
        "Loading full E57 scan for candidate slices..."
    )

    e57 = pye57.E57(
        str(E57_PATH)
    )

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

    slice_records = []

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10),
        constrained_layout=True,
    )

    axes = axes.ravel()

    for axis, height in zip(
        axes,
        HEIGHTS_ABOVE_FLOOR_M,
    ):
        centre_z = (
            FLOOR_Z_M + height
        )

        mask = (
            (z >= centre_z - SLICE_HALF_THICKNESS_M)
            & (z <= centre_z + SLICE_HALF_THICKNESS_M)
        )

        points_raw = np.column_stack(
            (
                x[mask],
                y[mask],
            )
        )

        if points_raw.shape[0] == 0:
            raise RuntimeError(
                "No points found for slice "
                f"at absolute Z={centre_z:.3f} m."
            )

        points_voxel = voxel_downsample(
            points_raw,
            VOXEL_SIZE_M,
        )

        height_code = int(
            round(height * 100)
        )

        output_path = (
            OUTPUT_DIR
            / f"e57_slice_{height_code:03d}.npy"
        )

        np.save(
            output_path,
            points_voxel,
        )

        record = {
            "height_above_floor_m": height,
            "absolute_z_m": centre_z,
            "slice_minimum_z_m": (
                centre_z
                - SLICE_HALF_THICKNESS_M
            ),
            "slice_maximum_z_m": (
                centre_z
                + SLICE_HALF_THICKNESS_M
            ),
            "raw_point_count": int(
                points_raw.shape[0]
            ),
            "voxel_point_count": int(
                points_voxel.shape[0]
            ),
            "voxel_size_m": VOXEL_SIZE_M,
            "x_minimum_m": float(
                np.min(points_voxel[:, 0])
            ),
            "x_maximum_m": float(
                np.max(points_voxel[:, 0])
            ),
            "y_minimum_m": float(
                np.min(points_voxel[:, 1])
            ),
            "y_maximum_m": float(
                np.max(points_voxel[:, 1])
            ),
            "output_path": str(
                output_path
            ),
        }

        slice_records.append(record)

        axis.scatter(
            points_voxel[:, 0],
            points_voxel[:, 1],
            s=0.25,
            color="#245A8D",
            alpha=0.72,
            linewidths=0,
            rasterized=True,
        )

        axis.set_title(
            f"Height above floor: {height:.2f} m\n"
            f"Absolute E57 Z: {centre_z:.3f} m"
        )

        axis.set_xlabel(
            "E57 X (m)"
        )

        axis.set_ylabel(
            "E57 Y (m)"
        )

        axis.set_aspect(
            "equal",
            adjustable="box",
        )

        axis.grid(
            True,
            linewidth=0.3,
            alpha=0.25,
        )

    figure.suptitle(
        "Candidate Horizontal E57 Structural Slices",
        fontsize=15,
    )

    figure.savefig(
        OUTPUT_FIGURE,
        dpi=600,
        bbox_inches="tight",
    )

    figure.savefig(
        OUTPUT_PDF,
        bbox_inches="tight",
    )

    plt.close(figure)

    output = {
        "e57_path": str(
            E57_PATH.resolve()
        ),
        "floor_z_m": FLOOR_Z_M,
        "slice_half_thickness_m": (
            SLICE_HALF_THICKNESS_M
        ),
        "slice_total_thickness_m": (
            2.0
            * SLICE_HALF_THICKNESS_M
        ),
        "voxel_size_m": VOXEL_SIZE_M,
        "slices": slice_records,
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            output,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "=" * 80,
        "CRADLE E57 CANDIDATE STRUCTURAL SLICES",
        "=" * 80,
        "",
        f"E57: {E57_PATH.resolve()}",
        f"Floor Z: {FLOOR_Z_M:.6f} m",
        (
            "Slice total thickness: "
            f"{2.0 * SLICE_HALF_THICKNESS_M:.3f} m"
        ),
        f"Voxel size: {VOXEL_SIZE_M:.3f} m",
        "",
    ]

    for record in slice_records:
        lines.extend(
            [
                "-" * 80,
                (
                    "Height above floor: "
                    f"{record['height_above_floor_m']:.2f} m"
                ),
                (
                    "Absolute E57 Z: "
                    f"{record['absolute_z_m']:.3f} m"
                ),
                (
                    "Raw points: "
                    f"{record['raw_point_count']:,}"
                ),
                (
                    "Voxel points: "
                    f"{record['voxel_point_count']:,}"
                ),
                (
                    "X range: "
                    f"{record['x_minimum_m']:.3f}"
                    " to "
                    f"{record['x_maximum_m']:.3f} m"
                ),
                (
                    "Y range: "
                    f"{record['y_minimum_m']:.3f}"
                    " to "
                    f"{record['y_maximum_m']:.3f} m"
                ),
                (
                    "Saved: "
                    f"{record['output_path']}"
                ),
                "",
            ]
        )

    lines.extend(
        [
            f"Figure: {OUTPUT_FIGURE}",
            f"PDF: {OUTPUT_PDF}",
            f"JSON: {OUTPUT_JSON}",
            "",
            "=" * 80,
            "E57 SLICE EXTRACTION PASSED",
            "=" * 80,
        ]
    )

    report = "\n".join(
        lines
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
