#!/usr/bin/env python3
"""Reproduce the six real-to-simulation image comparisons."""

from datetime import datetime, timezone
import csv
import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import scipy
import skimage
from skimage.metrics import structural_similarity as ssim


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "image_comparison"
MANIFEST_PATH = DATA_DIR / "manifest.json"
OUTPUT_ROOT = ROOT / "results" / "image_comparison"

CANNY_LOW = 100
CANNY_HIGH = 200
ORB_FEATURES = 1000
MAX_DISPLAY_MATCHES = 100
EXPECTED_EXPERIMENTS = ("E01", "E02", "E03", "E04", "E05", "E06")


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save image: {path}")


def load_grayscale(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Cannot load image: {path}")

    return image


def load_experiments():
    with MANIFEST_PATH.open(encoding="utf-8") as file:
        manifest = json.load(file)

    experiments = manifest["experiments"]
    if tuple(experiments) != EXPECTED_EXPERIMENTS:
        raise ValueError(
            "Manifest experiments must be ordered E01 through E06."
        )

    image_records = manifest["images"]
    if len(image_records) != 10:
        raise ValueError(
            f"Expected checksums for 10 unique images, got "
            f"{len(image_records)}."
        )

    data_root = DATA_DIR.resolve()
    resolved_experiments = []
    checked_images = set()

    for experiment_id, inputs in experiments.items():
        resolved_inputs = {}

        for role in ("real_image", "simulation_image"):
            relative_path = inputs[role]
            image_path = (DATA_DIR / relative_path).resolve()

            if data_root not in image_path.parents:
                raise ValueError(
                    f"Image path escapes the public dataset: "
                    f"{relative_path}"
                )
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Missing input for {experiment_id} ({role}): "
                    f"{image_path}"
                )
            if relative_path not in image_records:
                raise ValueError(
                    f"No checksum recorded for {relative_path}."
                )

            actual_sha256 = sha256_file(image_path)
            expected_sha256 = image_records[relative_path]["sha256"]
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {image_path}: expected "
                    f"{expected_sha256}, got {actual_sha256}."
                )

            checked_images.add(relative_path)
            resolved_inputs[role] = {
                "path": image_path,
                "relative_path": str(image_path.relative_to(ROOT)),
                "sha256": actual_sha256,
            }

        resolved_experiments.append((experiment_id, resolved_inputs))

    if checked_images != set(image_records):
        unused_images = sorted(set(image_records) - checked_images)
        raise ValueError(
            f"Manifest images not used by an experiment: {unused_images}"
        )

    return manifest, resolved_experiments


def analyse_experiment(experiment_id, inputs, output_dir):
    output_dir.mkdir()
    real_path = inputs["real_image"]["path"]
    sim_path = inputs["simulation_image"]["path"]

    img_real = load_grayscale(real_path)
    img_sim_original = load_grayscale(sim_path)

    img_sim = cv2.resize(
        img_sim_original,
        (img_real.shape[1], img_real.shape[0]),
        interpolation=cv2.INTER_AREA,
    )

    edges_real = cv2.Canny(img_real, CANNY_LOW, CANNY_HIGH)
    edges_sim = cv2.Canny(img_sim, CANNY_LOW, CANNY_HIGH)

    edge_ssim_score, ssim_map = ssim(
        edges_real,
        edges_sim,
        data_range=255,
        full=True,
    )

    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    keypoints_real, descriptors_real = orb.detectAndCompute(
        img_real,
        None,
    )
    keypoints_sim, descriptors_sim = orb.detectAndCompute(
        img_sim,
        None,
    )

    matches = []
    match_ratio = 0.0
    if descriptors_real is not None and descriptors_sim is not None:
        matcher = cv2.BFMatcher(
            cv2.NORM_HAMMING,
            crossCheck=True,
        )
        matches = matcher.match(descriptors_real, descriptors_sim)
        matches = sorted(matches, key=lambda match: match.distance)

        minimum_keypoints = min(
            len(keypoints_real),
            len(keypoints_sim),
        )
        if minimum_keypoints > 0:
            match_ratio = len(matches) / minimum_keypoints

    figures_dir = output_dir / "figures"
    figures_dir.mkdir()

    save_image(figures_dir / "real_canny_edges.png", edges_real)
    save_image(figures_dir / "sim_canny_edges.png", edges_sim)
    save_image(
        figures_dir / "canny_edge_comparison.png",
        np.hstack((edges_real, edges_sim)),
    )
    save_image(
        figures_dir / "edge_difference.png",
        cv2.absdiff(edges_real, edges_sim),
    )
    save_image(
        figures_dir / "edge_ssim_map.png",
        np.clip(ssim_map * 255.0, 0, 255).astype(np.uint8),
    )
    save_image(
        figures_dir / "real_vs_sim_grayscale.png",
        np.hstack((img_real, img_sim)),
    )

    match_figure = cv2.drawMatches(
        img_real,
        keypoints_real,
        img_sim,
        keypoints_sim,
        matches[:MAX_DISPLAY_MATCHES],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    save_image(
        figures_dir / "orb_cross_checked_matches.png",
        match_figure,
    )

    metrics = {
        "experiment": experiment_id,
        "edge_ssim": float(edge_ssim_score),
        "orb_match_ratio": float(match_ratio),
        "orb_cross_checked_matches": len(matches),
        "real_keypoints": len(keypoints_real),
        "simulation_keypoints": len(keypoints_sim),
        "canny_low": CANNY_LOW,
        "canny_high": CANNY_HIGH,
        "orb_features": ORB_FEATURES,
        "matcher": "BFMatcher(NORM_HAMMING, crossCheck=True)",
        "match_ratio_definition": (
            "Cross-checked ORB matches / smaller detected keypoint count"
        ),
        "inputs": {
            "real_image": inputs["real_image"]["relative_path"],
            "real_image_sha256": inputs["real_image"]["sha256"],
            "simulation_image": inputs["simulation_image"]["relative_path"],
            "simulation_image_sha256": inputs["simulation_image"]["sha256"],
        },
    }

    save_json(output_dir / "metrics.json", metrics)
    return metrics


def create_run_directory():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    run_dir = OUTPUT_ROOT / f"run_{timestamp}"
    run_dir.mkdir()
    return run_dir


def write_consolidated_results(run_dir, results, manifest):
    csv_path = run_dir / "results.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=(
                "experiment",
                "edge_ssim",
                "orb_match_ratio",
                "orb_cross_checked_matches",
                "real_keypoints",
                "simulation_keypoints",
            ),
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    key: result[key]
                    for key in writer.fieldnames
                }
            )

    results_json = {
        "run_directory": str(run_dir.relative_to(ROOT)),
        "manifest": str(MANIFEST_PATH.relative_to(ROOT)),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "scikit_image_version": skimage.__version__,
        "method": {
            "image_loading": "Grayscale",
            "simulation_resize": (
                "To physical-image dimensions using cv2.INTER_AREA"
            ),
            "edge_detection": "Canny(100, 200)",
            "edge_similarity": (
                "structural_similarity on Canny maps, data_range=255"
            ),
            "orb": "ORB_create(nfeatures=1000)",
            "matcher": "BFMatcher(NORM_HAMMING, crossCheck=True)",
            "match_ratio": (
                "Cross-checked ORB matches / smaller detected keypoint count"
            ),
            "geometric_verification": "Not performed; matches are not inliers",
        },
        "dataset_description": manifest.get("description", ""),
        "experiments": results,
    }
    save_json(run_dir / "results.json", results_json)


def main():
    manifest, experiments = load_experiments()
    run_dir = create_run_directory()
    results = []

    print("Real-to-simulation image-comparison experiments")
    for experiment_id, inputs in experiments:
        metrics = analyse_experiment(
            experiment_id,
            inputs,
            run_dir / experiment_id,
        )
        results.append(metrics)
        print(
            f"{experiment_id}: "
            f"Edge-SSIM={metrics['edge_ssim']:.4f}, "
            f"ORB ratio={metrics['orb_match_ratio']:.4f}, "
            f"cross-checked matches="
            f"{metrics['orb_cross_checked_matches']}, "
            f"keypoints={metrics['real_keypoints']}/"
            f"{metrics['simulation_keypoints']}"
        )

    write_consolidated_results(run_dir, results, manifest)
    print(f"Results and figures: {run_dir}")
    print("All six experiments completed successfully.")


if __name__ == "__main__":
    main()
