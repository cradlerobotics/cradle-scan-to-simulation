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

SIM_PATH = (
    PROJECT_DIR
    / "intermediate"
    / "sim_lidar_global_points_tf_corrected.npy"
)

E57_SLICE_DIR = (
    PROJECT_DIR
    / "intermediate"
    / "e57_slices"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "intermediate"
    / "registration"
)

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
)

FIGURE_DIR = (
    PROJECT_DIR
    / "figures"
)

LOG_PATH = (
    PROJECT_DIR
    / "logs"
    / "05_register_e57_to_sim.txt"
)

CANDIDATE_CSV = (
    RESULTS_DIR
    / "registration_slice_candidates.csv"
)

RESULT_JSON = (
    RESULTS_DIR
    / "registration_primary_result.json"
)

OUTPUT_FIGURE = (
    FIGURE_DIR
    / "registration_all_slices_diagnostic.png"
)

OUTPUT_PDF = (
    FIGURE_DIR
    / "registration_all_slices_diagnostic.pdf"
)

SLICE_CODES = [
    "070",
    "090",
    "110",
    "130",
]

HEIGHTS_ABOVE_FLOOR_M = {
    "070": 0.70,
    "090": 0.90,
    "110": 1.10,
    "130": 1.30,
}

PRIMARY_SLICE_CODE = "090"

COARSE_YAW_STEP_DEG = 2.0
COARSE_SAMPLE_LIMIT = 20_000
ICP_SAMPLE_LIMIT = 40_000

COARSE_DISTANCE_CLIP_M = 1.50
ICP_MAX_CORRESPONDENCE_M = 1.00
ICP_MAX_ITERATIONS = 80
ICP_CONVERGENCE_TRANSLATION_M = 1e-5
ICP_CONVERGENCE_ROTATION_RAD = 1e-6

RANDOM_SEED = 42


def rotation_matrix(angle_rad):
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)

    return np.array(
        [
            [cosine, -sine],
            [sine, cosine],
        ],
        dtype=np.float64,
    )


def targeted_sample(points, limit, seed):
    if points.shape[0] <= limit:
        return points.copy()

    generator = np.random.default_rng(seed)

    indices = generator.choice(
        points.shape[0],
        size=limit,
        replace=False,
    )

    return points[indices]


def transform_points(
    points,
    angle_rad,
    translation,
    scale=1.0,
    centre=None,
):
    if centre is None:
        centre = np.zeros(
            2,
            dtype=np.float64,
        )

    rotation = rotation_matrix(
        angle_rad
    )

    centred = points - centre

    return (
        scale
        * centred
        @ rotation.T
        + centre
        + translation
    )


def estimate_rigid_transform(source, target):
    source_centroid = np.mean(
        source,
        axis=0,
    )

    target_centroid = np.mean(
        target,
        axis=0,
    )

    source_zero = (
        source - source_centroid
    )

    target_zero = (
        target - target_centroid
    )

    covariance = (
        source_zero.T
        @ target_zero
    )

    u_matrix, _, vt_matrix = (
        np.linalg.svd(covariance)
    )

    rotation = (
        vt_matrix.T
        @ u_matrix.T
    )

    if np.linalg.det(rotation) < 0.0:
        vt_matrix[-1, :] *= -1.0

        rotation = (
            vt_matrix.T
            @ u_matrix.T
        )

    translation = (
        target_centroid
        - source_centroid
        @ rotation.T
    )

    angle = math.atan2(
        rotation[1, 0],
        rotation[0, 0],
    )

    return rotation, translation, angle


def robust_coarse_score(
    transformed_source,
    target_tree,
):
    distances, _ = target_tree.query(
        transformed_source,
        k=1,
        workers=-1,
    )

    clipped = np.minimum(
        distances,
        COARSE_DISTANCE_CLIP_M,
    )

    return float(
        np.mean(clipped ** 2)
    )


def coarse_registration(
    source,
    target,
    seed,
):
    source_sample = targeted_sample(
        source,
        COARSE_SAMPLE_LIMIT,
        seed,
    )

    target_sample = targeted_sample(
        target,
        COARSE_SAMPLE_LIMIT,
        seed + 1,
    )

    source_centre = np.median(
        source_sample,
        axis=0,
    )

    target_centre = np.median(
        target_sample,
        axis=0,
    )

    target_tree = cKDTree(
        target_sample
    )

    best = None

    for yaw_degrees in np.arange(
        -180.0,
        180.0,
        COARSE_YAW_STEP_DEG,
    ):
        yaw_radians = math.radians(
            float(yaw_degrees)
        )

        rotated = (
            source_sample
            - source_centre
        ) @ rotation_matrix(
            yaw_radians
        ).T

        translation = (
            target_centre
            - np.median(
                rotated,
                axis=0,
            )
        )

        transformed = (
            rotated + translation
        )

        score = robust_coarse_score(
            transformed,
            target_tree,
        )

        candidate = {
            "yaw_rad": yaw_radians,
            "yaw_deg": float(
                yaw_degrees
            ),
            "translation": (
                translation
                - source_centre
                @ rotation_matrix(
                    yaw_radians
                ).T
            ),
            "score": score,
        }

        if (
            best is None
            or score < best["score"]
        ):
            best = candidate

    return best


def icp_refine(
    source,
    target,
    initial_yaw_rad,
    initial_translation,
    seed,
):
    source_sample = targeted_sample(
        source,
        ICP_SAMPLE_LIMIT,
        seed,
    )

    target_sample = targeted_sample(
        target,
        ICP_SAMPLE_LIMIT,
        seed + 1,
    )

    target_tree = cKDTree(
        target_sample
    )

    current = transform_points(
        source_sample,
        initial_yaw_rad,
        initial_translation,
    )

    total_rotation = rotation_matrix(
        initial_yaw_rad
    )

    total_translation = np.asarray(
        initial_translation,
        dtype=np.float64,
    ).copy()

    previous_rmse = float("inf")
    iteration_records = []

    for iteration in range(
        ICP_MAX_ITERATIONS
    ):
        distances, neighbour_indices = (
            target_tree.query(
                current,
                k=1,
                workers=-1,
            )
        )

        correspondence_mask = (
            np.isfinite(distances)
            & (
                distances
                <= ICP_MAX_CORRESPONDENCE_M
            )
        )

        correspondence_count = int(
            np.count_nonzero(
                correspondence_mask
            )
        )

        if correspondence_count < 20:
            break

        matched_source = current[
            correspondence_mask
        ]

        matched_target = target_sample[
            neighbour_indices[
                correspondence_mask
            ]
        ]

        (
            incremental_rotation,
            incremental_translation,
            incremental_angle,
        ) = estimate_rigid_transform(
            matched_source,
            matched_target,
        )

        current = (
            current
            @ incremental_rotation.T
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

        updated_distances, _ = (
            target_tree.query(
                current,
                k=1,
                workers=-1,
            )
        )

        updated_mask = (
            np.isfinite(updated_distances)
            & (
                updated_distances
                <= ICP_MAX_CORRESPONDENCE_M
            )
        )

        rmse = float(
            np.sqrt(
                np.mean(
                    updated_distances[
                        updated_mask
                    ] ** 2
                )
            )
        )

        translation_change = float(
            np.linalg.norm(
                incremental_translation
            )
        )

        rotation_change = abs(
            incremental_angle
        )

        iteration_records.append(
            {
                "iteration": iteration + 1,
                "correspondences": int(
                    np.count_nonzero(
                        updated_mask
                    )
                ),
                "rmse_m": rmse,
                "translation_change_m": (
                    translation_change
                ),
                "rotation_change_rad": (
                    rotation_change
                ),
            }
        )

        if (
            translation_change
            < ICP_CONVERGENCE_TRANSLATION_M
            and rotation_change
            < ICP_CONVERGENCE_ROTATION_RAD
        ):
            break

        if abs(
            previous_rmse - rmse
        ) < 1e-8:
            break

        previous_rmse = rmse

    final_yaw = math.atan2(
        total_rotation[1, 0],
        total_rotation[0, 0],
    )

    transformed_full = (
        source
        @ total_rotation.T
        + total_translation
    )

    return {
        "yaw_rad": final_yaw,
        "yaw_deg": math.degrees(
            final_yaw
        ),
        "translation": total_translation,
        "rotation_matrix": total_rotation,
        "transformed_source": (
            transformed_full
        ),
        "iterations": iteration_records,
    }


def directional_distances(
    source,
    target,
):
    tree = cKDTree(target)

    distances, _ = tree.query(
        source,
        k=1,
        workers=-1,
    )

    return distances


def calculate_metrics(
    transformed_e57,
    simulated_points,
):
    e57_to_sim = directional_distances(
        transformed_e57,
        simulated_points,
    )

    sim_to_e57 = directional_distances(
        simulated_points,
        transformed_e57,
    )

    combined = np.concatenate(
        (
            e57_to_sim,
            sim_to_e57,
        )
    )

    trim_limit = float(
        np.percentile(
            combined,
            95.0,
        )
    )

    trimmed = combined[
        combined <= trim_limit
    ]

    return {
        "e57_to_sim_median_m": float(
            np.median(e57_to_sim)
        ),
        "e57_to_sim_p95_m": float(
            np.percentile(
                e57_to_sim,
                95,
            )
        ),
        "sim_to_e57_median_m": float(
            np.median(sim_to_e57)
        ),
        "sim_to_e57_p95_m": float(
            np.percentile(
                sim_to_e57,
                95,
            )
        ),
        "symmetric_rmse_m": float(
            np.sqrt(
                np.mean(
                    combined ** 2
                )
            )
        ),
        "symmetric_trimmed_rmse_m": float(
            np.sqrt(
                np.mean(
                    trimmed ** 2
                )
            )
        ),
        "coverage_0_10": float(
            0.5
            * (
                np.mean(
                    e57_to_sim <= 0.10
                )
                + np.mean(
                    sim_to_e57 <= 0.10
                )
            )
        ),
        "coverage_0_25": float(
            0.5
            * (
                np.mean(
                    e57_to_sim <= 0.25
                )
                + np.mean(
                    sim_to_e57 <= 0.25
                )
            )
        ),
        "coverage_0_50": float(
            0.5
            * (
                np.mean(
                    e57_to_sim <= 0.50
                )
                + np.mean(
                    sim_to_e57 <= 0.50
                )
            )
        ),
        "trim_limit_m": trim_limit,
        "e57_point_count": int(
            transformed_e57.shape[0]
        ),
        "sim_point_count": int(
            simulated_points.shape[0]
        ),
    }


def main():
    if not SIM_PATH.exists():
        raise FileNotFoundError(
            f"Corrected simulated map not found: {SIM_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    simulated_points = np.load(
        SIM_PATH
    ).astype(np.float64)

    slice_results = []

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14, 11),
        constrained_layout=True,
    )

    axes = axes.ravel()

    for slice_position, (
        axis,
        slice_code,
    ) in enumerate(
        zip(
            axes,
            SLICE_CODES,
        )
    ):
        slice_path = (
            E57_SLICE_DIR
            / f"e57_slice_{slice_code}.npy"
        )

        if not slice_path.exists():
            raise FileNotFoundError(
                f"E57 slice missing: {slice_path}"
            )

        e57_points = np.load(
            slice_path
        ).astype(np.float64)

        coarse = coarse_registration(
            e57_points,
            simulated_points,
            RANDOM_SEED
            + slice_position * 20,
        )

        refined = icp_refine(
            e57_points,
            simulated_points,
            coarse["yaw_rad"],
            coarse["translation"],
            RANDOM_SEED
            + slice_position * 20
            + 2,
        )

        transformed_e57 = refined[
            "transformed_source"
        ]

        metrics = calculate_metrics(
            transformed_e57,
            simulated_points,
        )

        registered_path = (
            OUTPUT_DIR
            / (
                "e57_slice_"
                f"{slice_code}"
                "_registered.npy"
            )
        )

        np.save(
            registered_path,
            transformed_e57,
        )

        result = {
            "slice_code": slice_code,
            "height_above_floor_m": (
                HEIGHTS_ABOVE_FLOOR_M[
                    slice_code
                ]
            ),
            "coarse_yaw_deg": coarse[
                "yaw_deg"
            ],
            "final_yaw_deg": refined[
                "yaw_deg"
            ],
            "translation_x_m": float(
                refined["translation"][0]
            ),
            "translation_y_m": float(
                refined["translation"][1]
            ),
            "coarse_score": coarse[
                "score"
            ],
            "icp_iterations": len(
                refined["iterations"]
            ),
            "metrics": metrics,
            "registered_path": str(
                registered_path
            ),
        }

        slice_results.append(result)

        axis.scatter(
            simulated_points[:, 0],
            simulated_points[:, 1],
            s=0.35,
            color="#9A6A3A",
            alpha=0.48,
            linewidths=0,
            rasterized=True,
            label="Simulated LiDAR",
        )

        axis.scatter(
            transformed_e57[:, 0],
            transformed_e57[:, 1],
            s=0.50,
            color="#245A8D",
            alpha=0.72,
            linewidths=0,
            rasterized=True,
            label="Registered E57",
        )

        axis.set_title(
            (
                f"E57 height "
                f"{result['height_above_floor_m']:.2f} m | "
                f"yaw {result['final_yaw_deg']:.2f}°\n"
                f"trimmed RMSE "
                f"{metrics['symmetric_trimmed_rmse_m']:.3f} m | "
                f"coverage@0.25 "
                f"{100.0 * metrics['coverage_0_25']:.1f}%"
            )
        )

        axis.set_xlabel(
            "Registered X (m)"
        )

        axis.set_ylabel(
            "Registered Y (m)"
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

        if slice_position == 0:
            axis.legend(
                loc="best",
                markerscale=3,
            )

    figure.suptitle(
        "E57-to-Simulated-LiDAR Registration Across Candidate Heights",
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

    best_by_trimmed_rmse = min(
        slice_results,
        key=lambda result: result[
            "metrics"
        ]["symmetric_trimmed_rmse_m"],
    )

    primary_result = next(
        result
        for result in slice_results
        if result["slice_code"]
        == PRIMARY_SLICE_CODE
    )

    result_payload = {
        "simulated_map_path": str(
            SIM_PATH
        ),
        "primary_slice_code": (
            PRIMARY_SLICE_CODE
        ),
        "primary_result": primary_result,
        "best_slice_by_trimmed_rmse": (
            best_by_trimmed_rmse
        ),
        "all_slice_results": (
            slice_results
        ),
        "registration_parameters": {
            "coarse_yaw_step_deg": (
                COARSE_YAW_STEP_DEG
            ),
            "coarse_distance_clip_m": (
                COARSE_DISTANCE_CLIP_M
            ),
            "icp_max_correspondence_m": (
                ICP_MAX_CORRESPONDENCE_M
            ),
            "icp_max_iterations": (
                ICP_MAX_ITERATIONS
            ),
            "random_seed": RANDOM_SEED,
        },
    }

    RESULT_JSON.write_text(
        json.dumps(
            result_payload,
            indent=2,
        ),
        encoding="utf-8",
    )

    with CANDIDATE_CSV.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        fieldnames = [
            "slice_code",
            "height_above_floor_m",
            "coarse_yaw_deg",
            "final_yaw_deg",
            "translation_x_m",
            "translation_y_m",
            "icp_iterations",
            "e57_to_sim_median_m",
            "e57_to_sim_p95_m",
            "sim_to_e57_median_m",
            "sim_to_e57_p95_m",
            "symmetric_rmse_m",
            "symmetric_trimmed_rmse_m",
            "coverage_0_10",
            "coverage_0_25",
            "coverage_0_50",
        ]

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in slice_results:
            row = {
                key: result[key]
                for key in [
                    "slice_code",
                    "height_above_floor_m",
                    "coarse_yaw_deg",
                    "final_yaw_deg",
                    "translation_x_m",
                    "translation_y_m",
                    "icp_iterations",
                ]
            }

            row.update(
                result["metrics"]
            )

            writer.writerow(
                {
                    key: row[key]
                    for key in fieldnames
                }
            )

    lines = [
        "=" * 80,
        "CRADLE E57-TO-SIMULATED-LIDAR REGISTRATION",
        "=" * 80,
        "",
        f"Simulated map: {SIM_PATH}",
        "",
    ]

    for result in slice_results:
        metrics = result["metrics"]

        lines.extend(
            [
                "-" * 80,
                (
                    f"Slice {result['slice_code']} | "
                    f"height "
                    f"{result['height_above_floor_m']:.2f} m"
                ),
                (
                    "Final yaw degrees: "
                    f"{result['final_yaw_deg']:.6f}"
                ),
                (
                    "Translation X m: "
                    f"{result['translation_x_m']:.6f}"
                ),
                (
                    "Translation Y m: "
                    f"{result['translation_y_m']:.6f}"
                ),
                (
                    "Symmetric trimmed RMSE m: "
                    f"{metrics['symmetric_trimmed_rmse_m']:.6f}"
                ),
                (
                    "Coverage within 0.25 m: "
                    f"{100.0 * metrics['coverage_0_25']:.3f}%"
                ),
                "",
            ]
        )

    lines.extend(
        [
            "=" * 80,
            "PRIMARY HISTORICAL SLICE",
            "=" * 80,
            (
                f"Slice: "
                f"{primary_result['slice_code']}"
            ),
            (
                "Height above floor: "
                f"{primary_result['height_above_floor_m']:.2f} m"
            ),
            (
                "Trimmed RMSE: "
                f"{primary_result['metrics']['symmetric_trimmed_rmse_m']:.6f} m"
            ),
            (
                "Coverage within 0.25 m: "
                f"{100.0 * primary_result['metrics']['coverage_0_25']:.3f}%"
            ),
            "",
            "=" * 80,
            "BEST HEIGHT BY TRIMMED RMSE",
            "=" * 80,
            (
                f"Slice: "
                f"{best_by_trimmed_rmse['slice_code']}"
            ),
            (
                "Height above floor: "
                f"{best_by_trimmed_rmse['height_above_floor_m']:.2f} m"
            ),
            (
                "Trimmed RMSE: "
                f"{best_by_trimmed_rmse['metrics']['symmetric_trimmed_rmse_m']:.6f} m"
            ),
            (
                "Coverage within 0.25 m: "
                f"{100.0 * best_by_trimmed_rmse['metrics']['coverage_0_25']:.3f}%"
            ),
            "",
            f"CSV: {CANDIDATE_CSV}",
            f"JSON: {RESULT_JSON}",
            f"Figure: {OUTPUT_FIGURE}",
            f"PDF: {OUTPUT_PDF}",
            "",
            "=" * 80,
            "REGISTRATION PASSED",
            "=" * 80,
        ]
    )

    report = "\n".join(
        lines
    ) + "\n"

    LOG_PATH.write_text(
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
