#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


PROJECT_DIR = Path(__file__).resolve().parents[1]

E57_PATH = (
    PROJECT_DIR
    / "intermediate"
    / "e57_slices"
    / "e57_slice_070.npy"
)

SIM_PATH = (
    PROJECT_DIR
    / "intermediate"
    / "sim_lidar_global_points_tf_corrected.npy"
)

REGISTRATION_JSON = (
    PROJECT_DIR
    / "results"
    / "registration_primary_result.json"
)

OUTPUT_CSV = (
    PROJECT_DIR
    / "results"
    / "scale_sensitivity.csv"
)

OUTPUT_JSON = (
    PROJECT_DIR
    / "results"
    / "scale_sensitivity.json"
)

OUTPUT_FIGURE = (
    PROJECT_DIR
    / "figures"
    / "scale_sensitivity.png"
)

OUTPUT_PDF = (
    PROJECT_DIR
    / "figures"
    / "scale_sensitivity.pdf"
)

OUTPUT_LOG = (
    PROJECT_DIR
    / "logs"
    / "06_scale_sensitivity.txt"
)

SCALES = np.round(
    np.arange(0.970, 1.0301, 0.0025),
    4,
)

MAX_CORRESPONDENCE_M = 0.75
MAX_ITERATIONS = 40
SAMPLE_LIMIT = 30000
RANDOM_SEED = 42


def rotation_matrix(angle):
    cosine = math.cos(angle)
    sine = math.sin(angle)

    return np.array(
        [
            [cosine, -sine],
            [sine, cosine],
        ],
        dtype=np.float64,
    )


def sample_points(points, limit, seed):
    if points.shape[0] <= limit:
        return points.copy()

    generator = np.random.default_rng(seed)

    indices = generator.choice(
        points.shape[0],
        size=limit,
        replace=False,
    )

    return points[indices]


def estimate_rigid_transform(source, target):
    source_centre = np.mean(source, axis=0)
    target_centre = np.mean(target, axis=0)

    source_zero = source - source_centre
    target_zero = target - target_centre

    covariance = source_zero.T @ target_zero

    u_matrix, _, vt_matrix = np.linalg.svd(
        covariance
    )

    rotation = vt_matrix.T @ u_matrix.T

    if np.linalg.det(rotation) < 0.0:
        vt_matrix[-1, :] *= -1.0
        rotation = vt_matrix.T @ u_matrix.T

    translation = (
        target_centre
        - source_centre @ rotation.T
    )

    return rotation, translation


def refine_icp(
    source_full,
    target_full,
    initial_yaw,
    initial_translation,
    seed,
):
    source = sample_points(
        source_full,
        SAMPLE_LIMIT,
        seed,
    )

    target = sample_points(
        target_full,
        SAMPLE_LIMIT,
        seed + 1,
    )

    total_rotation = rotation_matrix(
        initial_yaw
    )

    total_translation = np.asarray(
        initial_translation,
        dtype=np.float64,
    ).copy()

    current = (
        source @ total_rotation.T
        + total_translation
    )

    target_tree = cKDTree(target)

    for _ in range(MAX_ITERATIONS):
        distances, neighbour_indices = (
            target_tree.query(
                current,
                k=1,
                workers=-1,
            )
        )

        valid = (
            np.isfinite(distances)
            & (distances <= MAX_CORRESPONDENCE_M)
        )

        if np.count_nonzero(valid) < 50:
            break

        incremental_rotation, incremental_translation = (
            estimate_rigid_transform(
                current[valid],
                target[neighbour_indices[valid]],
            )
        )

        current = (
            current @ incremental_rotation.T
            + incremental_translation
        )

        total_translation = (
            total_translation
            @ incremental_rotation.T
            + incremental_translation
        )

        total_rotation = (
            incremental_rotation
            @ total_rotation
        )

        rotation_change = abs(
            math.atan2(
                incremental_rotation[1, 0],
                incremental_rotation[0, 0],
            )
        )

        translation_change = np.linalg.norm(
            incremental_translation
        )

        if (
            translation_change < 1e-5
            and rotation_change < 1e-6
        ):
            break

    transformed = (
        source_full @ total_rotation.T
        + total_translation
    )

    final_yaw = math.atan2(
        total_rotation[1, 0],
        total_rotation[0, 0],
    )

    return (
        transformed,
        final_yaw,
        total_translation,
    )


def calculate_metrics(e57_points, simulated_points):
    simulated_tree = cKDTree(simulated_points)
    e57_tree = cKDTree(e57_points)

    e57_to_sim, _ = simulated_tree.query(
        e57_points,
        k=1,
        workers=-1,
    )

    sim_to_e57, _ = e57_tree.query(
        simulated_points,
        k=1,
        workers=-1,
    )

    combined = np.concatenate(
        (e57_to_sim, sim_to_e57)
    )

    trim_limit = np.percentile(
        combined,
        95.0,
    )

    trimmed = combined[
        combined <= trim_limit
    ]

    return {
        "trimmed_rmse_m": float(
            np.sqrt(np.mean(trimmed ** 2))
        ),
        "symmetric_rmse_m": float(
            np.sqrt(np.mean(combined ** 2))
        ),
        "coverage_0_10": float(
            0.5
            * (
                np.mean(e57_to_sim <= 0.10)
                + np.mean(sim_to_e57 <= 0.10)
            )
        ),
        "coverage_0_25": float(
            0.5
            * (
                np.mean(e57_to_sim <= 0.25)
                + np.mean(sim_to_e57 <= 0.25)
            )
        ),
        "coverage_0_50": float(
            0.5
            * (
                np.mean(e57_to_sim <= 0.50)
                + np.mean(sim_to_e57 <= 0.50)
            )
        ),
        "e57_to_sim_median_m": float(
            np.median(e57_to_sim)
        ),
        "e57_to_sim_p95_m": float(
            np.percentile(e57_to_sim, 95)
        ),
        "sim_to_e57_median_m": float(
            np.median(sim_to_e57)
        ),
        "sim_to_e57_p95_m": float(
            np.percentile(sim_to_e57, 95)
        ),
    }


def main():
    e57_points = np.load(
        E57_PATH
    ).astype(np.float64)

    simulated_points = np.load(
        SIM_PATH
    ).astype(np.float64)

    registration = json.loads(
        REGISTRATION_JSON.read_text(
            encoding="utf-8"
        )
    )

    baseline_result = next(
        result
        for result in registration[
            "all_slice_results"
        ]
        if result["slice_code"] == "070"
    )

    baseline_yaw = math.radians(
        baseline_result["final_yaw_deg"]
    )

    baseline_translation = np.array(
        [
            baseline_result["translation_x_m"],
            baseline_result["translation_y_m"],
        ],
        dtype=np.float64,
    )

    scale_centre = np.median(
        e57_points,
        axis=0,
    )

    records = []

    for index, scale in enumerate(SCALES):
        scaled_e57 = (
            scale_centre
            + float(scale)
            * (e57_points - scale_centre)
        )

        (
            transformed_e57,
            final_yaw,
            final_translation,
        ) = refine_icp(
            scaled_e57,
            simulated_points,
            baseline_yaw,
            baseline_translation,
            RANDOM_SEED,
        )

        metrics = calculate_metrics(
            transformed_e57,
            simulated_points,
        )

        record = {
            "scale": float(scale),
            "final_yaw_deg": float(
                math.degrees(final_yaw)
            ),
            "translation_x_m": float(
                final_translation[0]
            ),
            "translation_y_m": float(
                final_translation[1]
            ),
            **metrics,
        }

        records.append(record)

        print(
            f"Scale {scale:.4f} | "
            f"trimmed RMSE "
            f"{metrics['trimmed_rmse_m']:.6f} m | "
            f"coverage@0.25 "
            f"{100.0 * metrics['coverage_0_25']:.3f}%",
            flush=True,
        )

    baseline = min(
        records,
        key=lambda record: abs(
            record["scale"] - 1.0
        ),
    )

    best_rmse = min(
        records,
        key=lambda record: record[
            "trimmed_rmse_m"
        ],
    )

    best_coverage = max(
        records,
        key=lambda record: record[
            "coverage_0_25"
        ],
    )

    with OUTPUT_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)

    payload = {
        "e57_slice": str(E57_PATH),
        "simulated_map": str(SIM_PATH),
        "scale_centre_m": [
            float(value)
            for value in scale_centre
        ],
        "baseline_scale_1_0": baseline,
        "best_by_trimmed_rmse": best_rmse,
        "best_by_coverage_0_25": best_coverage,
        "all_results": records,
    }

    OUTPUT_JSON.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )

    scales = np.asarray(
        [
            record["scale"]
            for record in records
        ]
    )

    rmse = np.asarray(
        [
            record["trimmed_rmse_m"]
            for record in records
        ]
    )

    coverage = 100.0 * np.asarray(
        [
            record["coverage_0_25"]
            for record in records
        ]
    )

    figure, axes = plt.subplots(
        2,
        1,
        figsize=(10, 9),
        constrained_layout=True,
        sharex=True,
    )

    axes[0].plot(
        scales,
        rmse,
        marker="o",
        markersize=4,
        linewidth=1.3,
        color="#245A8D",
    )

    axes[0].axvline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="Physically validated scale",
    )

    axes[0].scatter(
        best_rmse["scale"],
        best_rmse["trimmed_rmse_m"],
        s=70,
        color="#C62828",
        marker="X",
        label="Best trimmed RMSE",
        zorder=5,
    )

    axes[0].set_ylabel(
        "Symmetric trimmed RMSE (m)"
    )

    axes[0].set_title(
        "Constrained Isotropic-Scale Sensitivity"
    )

    axes[0].grid(
        True,
        linewidth=0.35,
        alpha=0.3,
    )

    axes[0].legend()

    axes[1].plot(
        scales,
        coverage,
        marker="o",
        markersize=4,
        linewidth=1.3,
        color="#9A6A3A",
    )

    axes[1].axvline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1.0,
    )

    axes[1].scatter(
        best_coverage["scale"],
        100.0
        * best_coverage["coverage_0_25"],
        s=70,
        color="#18A558",
        marker="X",
        label="Best coverage at 0.25 m",
        zorder=5,
    )

    axes[1].set_xlabel(
        "Isotropic E57 scale factor"
    )

    axes[1].set_ylabel(
        "Symmetric coverage within 0.25 m (%)"
    )

    axes[1].grid(
        True,
        linewidth=0.35,
        alpha=0.3,
    )

    axes[1].legend()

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

    report = "\n".join(
        [
            "=" * 80,
            "CRADLE ISOTROPIC-SCALE SENSITIVITY",
            "=" * 80,
            "",
            "PRIMARY PHYSICALLY VALIDATED SCALE",
            "-" * 80,
            f"Scale: {baseline['scale']:.4f}",
            (
                "Trimmed RMSE m: "
                f"{baseline['trimmed_rmse_m']:.6f}"
            ),
            (
                "Coverage within 0.25 m: "
                f"{100.0 * baseline['coverage_0_25']:.3f}%"
            ),
            "",
            "BEST SCALE BY TRIMMED RMSE",
            "-" * 80,
            f"Scale: {best_rmse['scale']:.4f}",
            (
                "Trimmed RMSE m: "
                f"{best_rmse['trimmed_rmse_m']:.6f}"
            ),
            (
                "Coverage within 0.25 m: "
                f"{100.0 * best_rmse['coverage_0_25']:.3f}%"
            ),
            "",
            "BEST SCALE BY COVERAGE AT 0.25 M",
            "-" * 80,
            f"Scale: {best_coverage['scale']:.4f}",
            (
                "Trimmed RMSE m: "
                f"{best_coverage['trimmed_rmse_m']:.6f}"
            ),
            (
                "Coverage within 0.25 m: "
                f"{100.0 * best_coverage['coverage_0_25']:.3f}%"
            ),
            "",
            (
                "Scale 1.000 remains the primary physically "
                "validated result. Optimised scales are reported "
                "only as sensitivity results."
            ),
            "",
            f"CSV: {OUTPUT_CSV}",
            f"JSON: {OUTPUT_JSON}",
            f"Figure: {OUTPUT_FIGURE}",
            f"PDF: {OUTPUT_PDF}",
            "",
            "=" * 80,
            "SCALE SENSITIVITY PASSED",
            "=" * 80,
        ]
    ) + "\n"

    OUTPUT_LOG.write_text(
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
