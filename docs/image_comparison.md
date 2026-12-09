# Real-to-Simulation Image Comparison

## Overview

This workflow evaluates visual correspondence between real-world
CRADLE laboratory images and NVIDIA Isaac Sim screenshots.

The analysis uses the recovered Google Colab methodology.

## Methods

### Edge-SSIM

1. Load both images in grayscale.
2. Resize the simulation image to match the real image dimensions.
3. Use OpenCV INTER_AREA interpolation.
4. Apply Canny edge detection with thresholds 100 and 200.
5. Calculate SSIM on the resulting edge maps with data_range=255.

### ORB Feature Matching

1. Detect ORB features with nfeatures=1000.
2. Match descriptors using Hamming distance.
3. Enable BFMatcher crossCheck=True.
4. Calculate the feature-match ratio as:

   Number of cross-checked matches / minimum detected keypoints.

These matches are descriptor correspondences, not geometrically
verified inliers.

## Experimental Image Pairs

| ID | Real Image | Simulation Image |
|---|---|---|
| E01 | real_scene.png | sim_scene.png |
| E02 | real_scene2.png | sim_scene2.png |
| E03 | real_scene3.png | sim_scene3.png |
| E04 | real_scene4.png | sim_scene4.png |
| E05 | real_scene5.png | sim_scene5.png |
| E06 | real_scene2.png | sim_scene.png |

## Locally Reproduced Results

| Experiment | Edge-SSIM | ORB Match Ratio |
|---|---:|---:|
| E01 | 0.6583 | 0.2280 |
| E02 | 0.5365 | 0.2440 |
| E03 | 0.5779 | 0.2730 |
| E04 | 0.7060 | 0.2210 |
| E05 | 0.6130 | 0.2380 |
| E06 | 0.5588 | 0.2520 |

These values were calculated locally using OpenCV 4.10.0,
NumPy 1.26.4, SciPy 1.11.4 and scikit-image 0.22.0.

## Original Manuscript Results

The original Google Colab experiment reported:

- Edge-SSIM: 0.7663
- ORB match ratio: 0.2190

The exact original input images are unavailable.

Therefore, the historical manuscript results have not been
independently reproduced using the currently available image pairs.

The six experiments above are independent evaluations using
the recovered methodology.

## Execution

Create and activate a dedicated Python environment.

Install the dependencies listed in:

requirements-image-comparison.txt

Run:

    python scripts/compare_real_sim_colab.py

The script expects the six image pairs in their respective
local restricted_data/screenshots/ experiment folders.

Numerical results and figures are generated under:

restricted_data/image_comparison_results/

## Data Governance

Real-world photographs, simulation screenshots, generated visual
comparisons, and detailed spatial information remain excluded
from the public repository pending institutional clearance.

The original Google Colab reproducibility package is retained
locally under restricted_data/colab_reproducibility/.

Do not upload restricted experimental assets without approval.

## Interpretation

Edge-SSIM measures structural agreement between image edge maps.

ORB match ratio measures the proportion of cross-checked descriptor
matches relative to the smaller detected keypoint set.

Neither metric independently establishes geometric accuracy,
dimensional fidelity, or physical equivalence of the digital twin.

Camera viewpoint, perspective, illumination, occlusion and
image preprocessing can substantially influence the results.
