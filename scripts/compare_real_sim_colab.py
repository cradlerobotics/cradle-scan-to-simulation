#!/usr/bin/env python3
"""
Real-world vs Isaac Sim image comparison.

Faithful implementation of the recovered Google Colab methodology.

Original methodology:
    1. Load images directly in grayscale.
    2. Resize simulation image to real image dimensions.
    3. Canny edge detection: thresholds 100 and 200.
    4. Edge-SSIM: skimage structural_similarity, data_range=255.
    5. ORB: nfeatures=1000.
    6. BFMatcher: NORM_HAMMING, crossCheck=True.
    7. Match ratio: number of matches / minimum detected keypoints.

This script analyses image pairs 3 and 4 independently.

All outputs remain in restricted_data and must not be
uploaded to a public repository without University clearance.
"""

from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import platform

import cv2
import numpy as np
import scipy
import skimage

from skimage.metrics import structural_similarity as ssim


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = {
    "image_comparison_02": {
        "real": "real_scene.png",
        "sim": "sim_scene.png",
    },
    "image_comparison_original": {
        "real": "real_scene2.png",
        "sim": "sim_scene2.png",
    },
    "image_comparison_03": {
        "real": "real_scene3.png",
        "sim": "sim_scene3.png",
    },
    "image_comparison_04": {
        "real": "real_scene4.png",
        "sim": "sim_scene4.png",
    },
    "image_comparison_05": {
        "real": "real_scene5.png",
        "sim": "sim_scene5.png",
    },
    "image_comparison_06": {
        "real": "real_scene2.png",
        "sim": "sim_scene.png",
    },
}

CANNY_LOW = 100
CANNY_HIGH = 200

ORB_FEATURES = 1000
MAX_DISPLAY_MATCHES = 100


# ============================================================
# UTILITIES
# ============================================================

def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def save_image(path, image):
    success = cv2.imwrite(str(path), image)

    if not success:
        raise RuntimeError(
            f"Failed to save image: {path}"
        )


def load_grayscale(path):
    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise FileNotFoundError(
            f"Cannot load image: {path}"
        )

    return image


# ============================================================
# ORIGINAL COLAB ANALYSIS
# ============================================================

def analyse_experiment(experiment, filenames):

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {experiment}")
    print("=" * 60)

    input_dir = (
        ROOT
        / "restricted_data"
        / "screenshots"
        / experiment
    )

    real_path = input_dir / filenames["real"]
    sim_path = input_dir / filenames["sim"]

    output_dir = (
        ROOT
        / "restricted_data"
        / "image_comparison_results"
        / experiment
        / "colab_method"
    )

    metrics_dir = output_dir / "metrics"
    figures_dir = output_dir / "figures"

    metrics_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. LOAD ORIGINAL IMAGES IN GRAYSCALE
    # --------------------------------------------------------

    img_real = load_grayscale(real_path)
    img_sim_original = load_grayscale(sim_path)

    real_original_shape = img_real.shape
    sim_original_shape = img_sim_original.shape

    # Match the original Colab resizing operation.
    # Resize only the simulation image.
    img_sim = cv2.resize(
        img_sim_original,
        (
            img_real.shape[1],
            img_real.shape[0],
        ),
        interpolation=cv2.INTER_AREA,
    )

    print(
        "Real image dimensions:",
        img_real.shape[1],
        "x",
        img_real.shape[0],
    )

    print(
        "Simulation original dimensions:",
        img_sim_original.shape[1],
        "x",
        img_sim_original.shape[0],
    )

    # --------------------------------------------------------
    # 2. CANNY EDGE DETECTION
    # --------------------------------------------------------

    edges_real = cv2.Canny(
        img_real,
        CANNY_LOW,
        CANNY_HIGH,
    )

    edges_sim = cv2.Canny(
        img_sim,
        CANNY_LOW,
        CANNY_HIGH,
    )

    save_image(
        figures_dir / "real_canny_edges.png",
        edges_real,
    )

    save_image(
        figures_dir / "sim_canny_edges.png",
        edges_sim,
    )

    # --------------------------------------------------------
    # 3. EDGE-SSIM
    # --------------------------------------------------------

    edge_ssim_score = ssim(
        edges_real,
        edges_sim,
        data_range=255,
    )

    print(
        f"Edge-SSIM Score (Geometric Match): "
        f"{edge_ssim_score:.4f}"
    )

    # Additional visualisation only.
    # Does not affect the original metric.
    _, ssim_map = ssim(
        edges_real,
        edges_sim,
        data_range=255,
        full=True,
    )

    ssim_visual = np.clip(
        ssim_map * 255.0,
        0,
        255,
    ).astype(np.uint8)

    save_image(
        figures_dir / "edge_ssim_map.png",
        ssim_visual,
    )

    edge_difference = cv2.absdiff(
        edges_real,
        edges_sim,
    )

    save_image(
        figures_dir / "edge_difference.png",
        edge_difference,
    )

    # --------------------------------------------------------
    # 4. ORIGINAL ORB FEATURE MATCHING
    # --------------------------------------------------------

    orb = cv2.ORB_create(
        nfeatures=ORB_FEATURES,
    )

    keypoints1, descriptors1 = orb.detectAndCompute(
        img_real,
        None,
    )

    keypoints2, descriptors2 = orb.detectAndCompute(
        img_sim,
        None,
    )

    matches = []
    match_ratio = 0.0

    if (
        descriptors1 is not None
        and descriptors2 is not None
    ):

        bf = cv2.BFMatcher(
            cv2.NORM_HAMMING,
            crossCheck=True,
        )

        matches = bf.match(
            descriptors1,
            descriptors2,
        )

        matches = sorted(
            matches,
            key=lambda x: x.distance,
        )

        min_keypoints = min(
            len(keypoints1),
            len(keypoints2),
        )

        if min_keypoints > 0:
            match_ratio = (
                len(matches) / min_keypoints
            )

    print(
        f"Feature Match Ratio (Structural Keypoints): "
        f"{match_ratio:.4f}"
    )

    print(
        f"ORB Matches: {len(matches)}"
    )

    print(
        f"Real Keypoints: {len(keypoints1)}"
    )

    print(
        f"Simulation Keypoints: {len(keypoints2)}"
    )

    # --------------------------------------------------------
    # 5. ORB FEATURE MATCH VISUALISATION
    # --------------------------------------------------------

    if len(matches) > 0:

        matched_img = cv2.drawMatches(
            img_real,
            keypoints1,
            img_sim,
            keypoints2,
            matches[
                :min(
                    MAX_DISPLAY_MATCHES,
                    len(matches),
                )
            ],
            None,
            flags=(
                cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
            ),
        )

        save_image(
            figures_dir / "orb_feature_matching.png",
            matched_img,
        )

    # --------------------------------------------------------
    # 6. SIDE-BY-SIDE FIGURES
    # --------------------------------------------------------

    image_comparison = np.hstack(
        (
            img_real,
            img_sim,
        )
    )

    save_image(
        figures_dir / "real_vs_sim_grayscale.png",
        image_comparison,
    )

    edge_comparison = np.hstack(
        (
            edges_real,
            edges_sim,
        )
    )

    save_image(
        figures_dir / "canny_edges_side_by_side.png",
        edge_comparison,
    )

    # --------------------------------------------------------
    # 7. NUMERICAL RESULTS
    # --------------------------------------------------------

    metrics = {
        "experiment": experiment,
        "method": "original_colab",
        "edge_ssim": float(edge_ssim_score),
        "orb_match_ratio": float(match_ratio),
        "orb_matches": len(matches),
        "real_keypoints": len(keypoints1),
        "sim_keypoints": len(keypoints2),
        "canny_low": CANNY_LOW,
        "canny_high": CANNY_HIGH,
        "orb_features": ORB_FEATURES,
        "bfmatcher_crosscheck": True,
    }

    save_json(
        metrics_dir / "comparison_metrics.json",
        metrics,
    )

    with open(
        metrics_dir / "comparison_metrics.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["metric", "value"]
        )

        for key, value in metrics.items():
            writer.writerow(
                [key, value]
            )

    # --------------------------------------------------------
    # 8. REPRODUCIBILITY METADATA
    # --------------------------------------------------------

    metadata = {
        "experiment": experiment,
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "real_image": str(
            real_path.relative_to(ROOT)
        ),
        "sim_image": str(
            sim_path.relative_to(ROOT)
        ),
        "real_original_dimensions": [
            int(real_original_shape[1]),
            int(real_original_shape[0]),
        ],
        "sim_original_dimensions": [
            int(sim_original_shape[1]),
            int(sim_original_shape[0]),
        ],
        "real_sha256": sha256_file(
            real_path
        ),
        "sim_sha256": sha256_file(
            sim_path
        ),
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "skimage_version": skimage.__version__,
        "preprocessing": (
            "Grayscale loading; simulation resized "
            "to real image dimensions using "
            "OpenCV default interpolation"
        ),
        "edge_method": (
            "Canny(100, 200) followed by "
            "SSIM(data_range=255)"
        ),
        "orb_method": (
            "ORB(nfeatures=1000), "
            "BFMatcher(NORM_HAMMING, crossCheck=True)"
        ),
        "match_ratio_definition": (
            "Number of cross-checked matches "
            "divided by minimum detected keypoints"
        ),
        "camera_registration": "Not performed",
        "source_image_note": (
            "Images exported from CorelDRAW. "
            "Not verified as pixel-identical "
            "to original Google Colab inputs."
        ),
    }

    save_json(
        metrics_dir / "reproducibility_metadata.json",
        metadata,
    )

    print(
        "\nResults saved to:",
        output_dir,
    )

    print(
        "SUCCESS: Experiment completed."
    )

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n===== ORIGINAL GOOGLE COLAB METHODOLOGY ====="
    )

    all_results = []

    for experiment, filenames in EXPERIMENTS.items():

        result = analyse_experiment(
            experiment,
            filenames,
        )

        all_results.append(result)

    print(
        "\n===== FINAL COMPARISON ====="
    )

    print(
        f"{'Experiment':<25}"
        f"{'Edge-SSIM':<15}"
        f"{'ORB Ratio':<15}"
    )

    for result in all_results:

        print(
            f"{result['experiment']:<25}"
            f"{result['edge_ssim']:<15.4f}"
            f"{result['orb_match_ratio']:<15.4f}"
        )

    print(
        "\nSUCCESS: All experiments completed."
    )


if __name__ == "__main__":
    main()