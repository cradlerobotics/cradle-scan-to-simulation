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
E57_PATH = PROJECT_DIR / "intermediate" / "e57_slices" / "e57_slice_070.npy"
SIM_PATH = PROJECT_DIR / "intermediate" / "sim_lidar_global_points_tf_corrected.npy"
REGISTRATION_JSON = PROJECT_DIR / "results" / "registration_primary_result.json"
SCALE_JSON = PROJECT_DIR / "results" / "scale_sensitivity.json"
FIGURE_DIR = PROJECT_DIR / "figures"
RESULTS_DIR = PROJECT_DIR / "results"
LOG_PATH = PROJECT_DIR / "logs" / "07_generate_paper_figures.txt"

DPI = 600
PRIMARY_SCALE = 1.0
PRIMARY_SLICE_CODE = "070"
COVERAGE_THRESHOLDS_M = np.linspace(0.0, 1.0, 201)
CDF_LIMIT_M = 1.0


def rotation_matrix(angle_rad):
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def transform_points(points, yaw_deg, translation):
    rotation = rotation_matrix(math.radians(float(yaw_deg)))
    return points @ rotation.T + np.asarray(translation, dtype=np.float64)


def nearest_distances(source, target):
    tree = cKDTree(target)
    distances, _ = tree.query(source, k=1, workers=-1)
    return np.asarray(distances, dtype=np.float64)


def empirical_cdf(values):
    sorted_values = np.sort(values[np.isfinite(values)])
    probabilities = np.arange(1, sorted_values.size + 1, dtype=np.float64) / sorted_values.size
    return sorted_values, probabilities


def calculate_metrics(e57_to_sim, sim_to_e57):
    combined = np.concatenate((e57_to_sim, sim_to_e57))
    trim_limit = float(np.percentile(combined, 95.0))
    trimmed = combined[combined <= trim_limit]

    metrics = {
        "primary_scale": PRIMARY_SCALE,
        "primary_slice_code": PRIMARY_SLICE_CODE,
        "e57_to_sim_median_m": float(np.median(e57_to_sim)),
        "e57_to_sim_p95_m": float(np.percentile(e57_to_sim, 95)),
        "sim_to_e57_median_m": float(np.median(sim_to_e57)),
        "sim_to_e57_p95_m": float(np.percentile(sim_to_e57, 95)),
        "symmetric_rmse_m": float(np.sqrt(np.mean(combined ** 2))),
        "symmetric_trimmed_rmse_m": float(np.sqrt(np.mean(trimmed ** 2))),
        "trim_limit_m": trim_limit,
        "coverage_0_10": float(0.5 * (np.mean(e57_to_sim <= 0.10) + np.mean(sim_to_e57 <= 0.10))),
        "coverage_0_25": float(0.5 * (np.mean(e57_to_sim <= 0.25) + np.mean(sim_to_e57 <= 0.25))),
        "coverage_0_50": float(0.5 * (np.mean(e57_to_sim <= 0.50) + np.mean(sim_to_e57 <= 0.50))),
        "e57_point_count": int(e57_to_sim.size),
        "sim_point_count": int(sim_to_e57.size),
    }
    return metrics


def save_figure(figure, stem):
    png_path = FIGURE_DIR / f"{stem}.png"
    pdf_path = FIGURE_DIR / f"{stem}.pdf"
    figure.savefig(png_path, dpi=DPI, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    return png_path, pdf_path


def main():
    for path in (E57_PATH, SIM_PATH, REGISTRATION_JSON, SCALE_JSON):
        if not path.exists():
            raise FileNotFoundError(f"Required input missing: {path}")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    e57_points = np.load(E57_PATH).astype(np.float64)
    simulated_points = np.load(SIM_PATH).astype(np.float64)
    registration = json.loads(REGISTRATION_JSON.read_text(encoding="utf-8"))
    scale_results = json.loads(SCALE_JSON.read_text(encoding="utf-8"))

    baseline = next(
        result for result in registration["all_slice_results"]
        if result["slice_code"] == PRIMARY_SLICE_CODE
    )

    registered_e57 = transform_points(
        e57_points,
        baseline["final_yaw_deg"],
        [baseline["translation_x_m"], baseline["translation_y_m"]],
    )

    e57_to_sim = nearest_distances(registered_e57, simulated_points)
    sim_to_e57 = nearest_distances(simulated_points, registered_e57)
    metrics = calculate_metrics(e57_to_sim, sim_to_e57)

    metrics["registration_yaw_deg"] = float(baseline["final_yaw_deg"])
    metrics["registration_translation_x_m"] = float(baseline["translation_x_m"])
    metrics["registration_translation_y_m"] = float(baseline["translation_y_m"])
    metrics["best_sensitivity_scale_by_rmse"] = float(scale_results["best_by_trimmed_rmse"]["scale"])
    metrics["best_sensitivity_scale_by_coverage"] = float(scale_results["best_by_coverage_0_25"]["scale"])

    # Figure 18: registered overlay.
    # Rotate the registered map 90 degrees clockwise for a
    # compact landscape figure. This presentation transform does
    # not alter registration metrics or physical scale.
    simulated_plot_x = -simulated_points[:, 1]
    simulated_plot_y = simulated_points[:, 0]
    e57_plot_x = -registered_e57[:, 1]
    e57_plot_y = registered_e57[:, 0]

    fig18, ax18 = plt.subplots(
        figsize=(12.5, 6.2),
        constrained_layout=True,
    )

    ax18.scatter(
        simulated_plot_x, simulated_plot_y, s=0.45,
        color="#9A6A3A", alpha=0.52, linewidths=0, rasterized=True,
        label="Simulated LiDAR map"
    )
    ax18.scatter(
        e57_plot_x, e57_plot_y, s=0.65,
        color="#245A8D", alpha=0.78, linewidths=0, rasterized=True,
        label="Registered physical E57 slice"
    )
    ax18.set_xlabel("−Registered Y (m)")
    ax18.set_ylabel("Registered X (m)")
    ax18.set_aspect("equal", adjustable="box")
    ax18.grid(True, linewidth=0.35, alpha=0.28)
    ax18.legend(loc="best", markerscale=4, frameon=True)
    physical_coverage_025 = 100.0 * np.mean(
        e57_to_sim <= 0.25
    )
    reverse_coverage_025 = 100.0 * np.mean(
        sim_to_e57 <= 0.25
    )
    symmetric_coverage_025 = (
        100.0 * metrics["coverage_0_25"]
    )

    ax18.set_title(
        "Physical-to-Simulated LiDAR Registration\n"
        f"Physical E57 to simulation coverage@0.25 m: "
        f"{physical_coverage_025:.3f}% | "
        f"trimmed symmetric RMSE: "
        f"{metrics['symmetric_trimmed_rmse_m']:.3f} m\n"
        f"Scale 1.000 | symmetric coverage@0.25 m: "
        f"{symmetric_coverage_025:.3f}%"
    )
    fig18_paths = save_figure(fig18, "Figure18_LiDAR_Registration")

    # Figure 19: directional error CDF.
    e57_sorted, e57_cdf = empirical_cdf(e57_to_sim)
    sim_sorted, sim_cdf = empirical_cdf(sim_to_e57)
    fig19, ax19 = plt.subplots(figsize=(9.0, 6.5), constrained_layout=True)
    ax19.plot(e57_sorted, e57_cdf, color="#245A8D", linewidth=1.8, label="Physical E57 to simulation")
    ax19.plot(sim_sorted, sim_cdf, color="#9A6A3A", linewidth=1.8, label="Simulation to physical E57")
    for threshold in (0.10, 0.25, 0.50):
        ax19.axvline(threshold, color="black", linestyle="--", linewidth=0.75, alpha=0.55)
    e57_cdf_025 = float(
        np.mean(e57_to_sim <= 0.25)
    )
    sim_cdf_025 = float(
        np.mean(sim_to_e57 <= 0.25)
    )
    symmetric_cdf_025 = 0.5 * (
        e57_cdf_025 + sim_cdf_025
    )

    ax19.scatter(
        0.25, e57_cdf_025,
        s=70, color="#245A8D",
        edgecolors="white", zorder=6,
    )
    ax19.scatter(
        0.25, sim_cdf_025,
        s=70, color="#9A6A3A",
        edgecolors="white", zorder=6,
    )

    ax19.annotate(
        f"Physical E57 to simulation: "
        f"{100.0 * e57_cdf_025:.3f}%",
        xy=(0.25, e57_cdf_025),
        xytext=(0.31, 0.86),
        arrowprops=dict(
            arrowstyle="->",
            color="#245A8D",
        ),
        color="#245A8D",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="#245A8D",
        ),
    )

    ax19.annotate(
        f"Simulation to physical E57: "
        f"{100.0 * sim_cdf_025:.3f}%",
        xy=(0.25, sim_cdf_025),
        xytext=(0.40, 0.58),
        arrowprops=dict(
            arrowstyle="->",
            color="#9A6A3A",
        ),
        color="#7A522E",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="#9A6A3A",
        ),
    )

    ax19.text(
        0.53, 0.74,
        f"Symmetric mean at 0.25 m: "
        f"{100.0 * symmetric_cdf_025:.3f}%",
        transform=ax19.transAxes,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="white",
            edgecolor="#222222",
        ),
    )

    ax19.set_xlim(0.0, CDF_LIMIT_M)
    ax19.set_ylim(0.0, 1.0)
    ax19.set_xlabel("Nearest-neighbour distance (m)")
    ax19.set_ylabel("Cumulative probability")
    ax19.set_title("Registration Error Cumulative Distribution")
    ax19.grid(True, linewidth=0.35, alpha=0.28)
    ax19.legend(loc="lower right", frameon=True)
    fig19_paths = save_figure(fig19, "Figure19_Registration_Error_CDF")

    # Figure 20: directional and symmetric coverage curves.
    coverage_e57 = np.asarray([np.mean(e57_to_sim <= value) for value in COVERAGE_THRESHOLDS_M])
    coverage_sim = np.asarray([np.mean(sim_to_e57 <= value) for value in COVERAGE_THRESHOLDS_M])
    coverage_symmetric = 0.5 * (coverage_e57 + coverage_sim)

    fig20, ax20 = plt.subplots(figsize=(9.0, 6.5), constrained_layout=True)
    ax20.plot(COVERAGE_THRESHOLDS_M, 100.0 * coverage_e57, color="#245A8D", linewidth=1.8, label="Physical E57 to simulation")
    ax20.plot(COVERAGE_THRESHOLDS_M, 100.0 * coverage_sim, color="#9A6A3A", linewidth=1.8, label="Simulation to physical E57")
    ax20.plot(COVERAGE_THRESHOLDS_M, 100.0 * coverage_symmetric, color="#222222", linewidth=2.1, label="Symmetric mean coverage")
    for threshold in (0.10, 0.25, 0.50):
        ax20.axvline(threshold, color="black", linestyle="--", linewidth=0.75, alpha=0.55)

    threshold_index = int(np.argmin(np.abs(COVERAGE_THRESHOLDS_M - 0.25)))
    e57_at_025 = 100.0 * coverage_e57[threshold_index]
    sim_at_025 = 100.0 * coverage_sim[threshold_index]
    symmetric_at_025 = 100.0 * coverage_symmetric[threshold_index]

    ax20.scatter(0.25, e57_at_025, s=65, color="#245A8D", edgecolors="white", linewidths=0.8, zorder=6)
    ax20.scatter(0.25, sim_at_025, s=65, color="#9A6A3A", edgecolors="white", linewidths=0.8, zorder=6)
    ax20.scatter(0.25, symmetric_at_025, s=72, color="#222222", edgecolors="white", linewidths=0.8, zorder=7)

    ax20.annotate(
        f"Physical E57 to simulation: {e57_at_025:.3f}%",
        xy=(0.25, e57_at_025), xytext=(0.285, e57_at_025 - 4.0),
        arrowprops=dict(arrowstyle="->", color="#245A8D", lw=1.0),
        color="#245A8D", fontsize=9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#245A8D", alpha=0.92),
    )
    ax20.annotate(
        f"Symmetric mean: {symmetric_at_025:.3f}%",
        xy=(0.25, symmetric_at_025), xytext=(0.34, symmetric_at_025 - 2.0),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.0),
        color="#222222", fontsize=9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#222222", alpha=0.92),
    )
    ax20.annotate(
        f"Simulation to physical E57: {sim_at_025:.3f}%",
        xy=(0.25, sim_at_025), xytext=(0.38, sim_at_025 - 7.0),
        arrowprops=dict(arrowstyle="->", color="#9A6A3A", lw=1.0),
        color="#7A522E", fontsize=9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#9A6A3A", alpha=0.92),
    )

    ax20.set_xlim(0.0, 1.0)
    ax20.set_ylim(0.0, 100.0)
    ax20.set_xlabel("Distance threshold (m)")
    ax20.set_ylabel("Coverage (%)")
    ax20.set_title("Registration Coverage Across Distance Thresholds")
    ax20.grid(True, linewidth=0.35, alpha=0.28)
    ax20.legend(loc="lower right", frameon=True)
    fig20_paths = save_figure(fig20, "Figure20_Coverage_Threshold")

    metrics_json = RESULTS_DIR / "final_registration_metrics.json"
    metrics_txt = RESULTS_DIR / "final_registration_metrics.txt"
    cdf_csv = RESULTS_DIR / "registration_error_cdf.csv"
    coverage_csv = RESULTS_DIR / "coverage_threshold_curve.csv"

    metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metrics_txt.write_text(
        "\n".join([
            "CRADLE FINAL PHYSICALLY VALIDATED REGISTRATION METRICS",
            "=" * 72,
            f"Primary E57 slice: floor + 0.70 m ({PRIMARY_SLICE_CODE})",
            f"Primary isotropic scale: {PRIMARY_SCALE:.3f}",
            f"Yaw: {metrics['registration_yaw_deg']:.6f} deg",
            f"Translation X: {metrics['registration_translation_x_m']:.6f} m",
            f"Translation Y: {metrics['registration_translation_y_m']:.6f} m",
            f"E57 to simulation median: {metrics['e57_to_sim_median_m']:.6f} m",
            f"E57 to simulation P95: {metrics['e57_to_sim_p95_m']:.6f} m",
            f"Simulation to E57 median: {metrics['sim_to_e57_median_m']:.6f} m",
            f"Simulation to E57 P95: {metrics['sim_to_e57_p95_m']:.6f} m",
            f"Symmetric RMSE: {metrics['symmetric_rmse_m']:.6f} m",
            f"Symmetric trimmed RMSE: {metrics['symmetric_trimmed_rmse_m']:.6f} m",
            f"Coverage at 0.10 m: {100.0 * metrics['coverage_0_10']:.3f}%",
            f"Coverage at 0.25 m: {100.0 * metrics['coverage_0_25']:.3f}%",
            f"Coverage at 0.50 m: {100.0 * metrics['coverage_0_50']:.3f}%",
            f"Sensitivity optimum by RMSE: {metrics['best_sensitivity_scale_by_rmse']:.4f}",
            f"Sensitivity optimum by coverage: {metrics['best_sensitivity_scale_by_coverage']:.4f}",
            "",
            "Scale 1.000 is the primary physically validated result. Scale-optimised values are sensitivity results only.",
        ]) + "\n",
        encoding="utf-8",
    )

    max_cdf_length = max(e57_sorted.size, sim_sorted.size)
    with cdf_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["e57_to_sim_distance_m", "e57_to_sim_cdf", "sim_to_e57_distance_m", "sim_to_e57_cdf"])
        for index in range(max_cdf_length):
            writer.writerow([
                e57_sorted[index] if index < e57_sorted.size else "",
                e57_cdf[index] if index < e57_cdf.size else "",
                sim_sorted[index] if index < sim_sorted.size else "",
                sim_cdf[index] if index < sim_cdf.size else "",
            ])

    with coverage_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["threshold_m", "e57_to_sim_coverage", "sim_to_e57_coverage", "symmetric_mean_coverage"])
        for row in zip(COVERAGE_THRESHOLDS_M, coverage_e57, coverage_sim, coverage_symmetric):
            writer.writerow(row)

    report_lines = [
        "=" * 80,
        "FINAL PAPER FIGURES GENERATED",
        "=" * 80,
        f"Primary scale: {PRIMARY_SCALE:.3f}",
        f"Primary E57 slice: {PRIMARY_SLICE_CODE} (floor + 0.70 m)",
        f"Symmetric trimmed RMSE: {metrics['symmetric_trimmed_rmse_m']:.6f} m",
        f"Coverage within 0.25 m: {100.0 * metrics['coverage_0_25']:.3f}%",
        "",
        f"Figure 18 PNG: {fig18_paths[0]}",
        f"Figure 18 PDF: {fig18_paths[1]}",
        f"Figure 19 PNG: {fig19_paths[0]}",
        f"Figure 19 PDF: {fig19_paths[1]}",
        f"Figure 20 PNG: {fig20_paths[0]}",
        f"Figure 20 PDF: {fig20_paths[1]}",
        f"Metrics JSON: {metrics_json}",
        f"Metrics TXT: {metrics_txt}",
        f"CDF CSV: {cdf_csv}",
        f"Coverage CSV: {coverage_csv}",
        "=" * 80,
    ]
    report = "\n".join(report_lines) + "\n"
    LOG_PATH.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise
