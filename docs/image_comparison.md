# Real-to-Simulation Image Comparison

## Scientific purpose

This experiment compares the visual structure of approved photographs of
the CRADLE environment with screenshots of its Isaac Sim representation.
It reports Edge-SSIM and cross-checked ORB descriptor matches for six
specified real/simulation image pairs.

The comparison is an image-similarity analysis. It is not camera
registration, geometric alignment, a physical-accuracy measurement, or
proof that the simulation is physically equivalent to the real scene.
Viewpoint, perspective, illumination, occlusion, image resolution, and
preprocessing can affect both metrics.

The six values reported here are separate from the historical manuscript
results described below.

## Software requirements

- Ubuntu 22.04
- Python 3.10
- OpenCV 4.10.0 (`opencv-python` 4.10.0.84)
- NumPy 1.26.4
- SciPy 1.11.4
- scikit-image 0.22.0

The exact Python package requirements are in
[`requirements-image-comparison.txt`](../requirements-image-comparison.txt).
The comparison script does not use ROS 2 or Isaac Sim.

## System requirements and quick start

- Ubuntu 22.04 on Linux.
- Python 3.10 and the `python3.10-venv` module.
- Internet access for the first dependency installation.
- The public image data included in the repository clone.

Run these four commands from a terminal:

```bash
git clone https://github.com/cradlerobotics/cradle-scan-to-simulation.git
cd cradle-scan-to-simulation
bash setup_image_comparison.sh
bash run_image_comparison.sh
```

Cloning downloads the repository but does not install dependencies. The
setup script creates or safely reuses `.venv-image-comparison`, installs
the dependencies from `requirements-image-comparison.txt`, checks their
versions, validates the manifest, and verifies all ten image checksums.
The run script then uses that virtual environment to execute E01 through
E06.

The setup script does not use `sudo` or install system packages. If Python
3.10 is missing on Ubuntu 22.04, install it manually:

```bash
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3-pip
```

If Python exists but its venv module is missing, install that module
manually:

```bash
sudo apt update
sudo apt install -y python3.10-venv
```

After setup, the virtual environment may also be activated manually:

```bash
source .venv-image-comparison/bin/activate
```

Expected package versions are Python 3.10.x, OpenCV 4.10.0
(`opencv-python` 4.10.0.84), NumPy 1.26.4, SciPy 1.11.4,
scikit-image 0.22.0, and Matplotlib 3.7.5.

Typical setup output includes:

```text
Setting up image-comparison environment...
Detected Ubuntu 22.04...
Found Python 3.10...
Python venv module is available.
Creating isolated environment: .../.venv-image-comparison
Installing dependencies from .../requirements-image-comparison.txt...
Verified opencv-python 4.10.0.84.
Verified numpy 1.26.4.
Verified scipy 1.11.4.
Verified scikit-image 0.22.0.
Verified matplotlib 3.7.5.
Verifying all ten published image checksums...
Verified experiment manifest (E01-E06, ten unique images).
Setup complete.
```

The first setup installs dependencies. Re-running it reuses the isolated
environment and verifies the dependencies and dataset again; it does not
delete or recreate an existing environment. An existing incomplete,
non-isolated, or non-Python-3.10 environment is left untouched and reported
as an error rather than replaced.

## Public dataset and experiment manifest

The ten approved unique PNG inputs are distributed under
`data/image_comparison/images/`. The experiment mapping and source
provenance are recorded in
[`data/image_comparison/manifest.json`](../data/image_comparison/manifest.json).
SHA-256 checksums for every unique input are in
[`data/image_comparison/SHA256SUMS`](../data/image_comparison/SHA256SUMS).

```text
data/image_comparison/
├── manifest.json
├── SHA256SUMS
└── images/
    ├── real_scene.png
    ├── sim_scene.png
    ├── real_scene2.png
    ├── sim_scene2.png
    ├── real_scene3.png
    ├── sim_scene3.png
    ├── real_scene4.png
    ├── sim_scene4.png
    ├── real_scene5.png
    └── sim_scene5.png
```

Experiment pairs:

| ID | Physical image | Simulation image |
|---|---|---|
| E01 | `images/real_scene.png` | `images/sim_scene.png` |
| E02 | `images/real_scene2.png` | `images/sim_scene2.png` |
| E03 | `images/real_scene3.png` | `images/sim_scene3.png` |
| E04 | `images/real_scene4.png` | `images/sim_scene4.png` |
| E05 | `images/real_scene5.png` | `images/sim_scene5.png` |
| E06 | `images/real_scene2.png` | `images/sim_scene.png` |

E06 reuses the same physical image as E02 and the same simulation image as
E01. The manifest references those same two files; it does not store a
second copy. The published copies are byte-for-byte copies of the approved
inputs. Verify them from the repository root with:

```bash
(cd data/image_comparison && sha256sum -c SHA256SUMS)
```

## Method

### Edge-SSIM

1. Load both input images as grayscale.
2. Resize only the simulation image to the physical image dimensions using
   `cv2.INTER_AREA`.
3. Apply Canny edge detection to both images with thresholds 100 and 200.
4. Calculate `structural_similarity` on the two Canny edge maps with
   `data_range=255`.

Edge-SSIM is a structural similarity score between edge maps. It is not a
geometric error or a percentage of physically correct pixels.

### ORB matching

1. Detect features with `cv2.ORB_create(nfeatures=1000)`.
2. Match descriptors using
   `cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)`.
3. Report the **cross-checked ORB matches** returned by the matcher.
4. Calculate the match ratio as:

   `cross-checked ORB matches / min(real keypoints, simulation keypoints)`

Cross-checking enforces mutual descriptor matching. It does not perform
RANSAC or geometric verification: these matches are **not inliers**.

## Run and expected results

The four-command quick start above runs the setup and analysis scripts.
To rerun the analysis after setup, use:

```bash
bash run_image_comparison.sh
```

Each run verifies the SHA-256 file and manifest before starting the
analysis. It creates a new UTC-timestamped directory under
`results/image_comparison/`; existing run directories are preserved and
never overwritten. Running the command again creates a separate run with
a different timestamp.

The run command prints the verified image checksums followed by a summary
like this (and prints the full generated directory path):

```text
Real-to-simulation image-comparison experiments
E01: Edge-SSIM=0.6583, ORB ratio=0.2280, cross-checked matches=228, keypoints=1000/1000
E02: Edge-SSIM=0.5365, ORB ratio=0.2440, cross-checked matches=244, keypoints=1000/1000
E03: Edge-SSIM=0.5779, ORB ratio=0.2730, cross-checked matches=273, keypoints=1000/1000
E04: Edge-SSIM=0.7060, ORB ratio=0.2210, cross-checked matches=221, keypoints=1000/1000
E05: Edge-SSIM=0.6130, ORB ratio=0.2380, cross-checked matches=238, keypoints=1000/1000
E06: Edge-SSIM=0.5588, ORB ratio=0.2520, cross-checked matches=252, keypoints=1000/1000
Results and figures: results/image_comparison/run_<UTC timestamp>
All six experiments completed successfully.
```

The keypoint counts shown are the observed counts for the approved inputs
with ORB limited to 1000 features. The output directory timestamp and
absolute repository path vary by machine and run.

## Results and figures

Each run contains:

```text
results/image_comparison/run_<UTC timestamp>/
├── E01/ ... E06/
│   ├── metrics.json
│   └── figures/
│       ├── canny_edge_comparison.png
│       ├── edge_difference.png
│       ├── edge_ssim_map.png
│       ├── orb_cross_checked_matches.png
│       ├── real_canny_edges.png
│       ├── real_vs_sim_grayscale.png
│       └── sim_canny_edges.png
├── results.csv
└── results.json
```

`results.csv` contains one row per experiment with Edge-SSIM, ORB match
ratio, cross-checked match count, and both detected keypoint counts.
`results.json` contains the same experiment metrics, method and software
version information, manifest reference, and input checksums. Per-
experiment `metrics.json` files also record the input paths and checksums.

## Reference results and verification

Compare `results.csv` with these supplied baseline values to four decimal
places for the two ratios:

| Experiment | Edge-SSIM | ORB match ratio | Cross-checked ORB matches | Real keypoints | Simulation keypoints |
|---|---:|---:|---:|---:|---:|
| E01 | 0.6583 | 0.2280 | 228 | 1000 | 1000 |
| E02 | 0.5365 | 0.2440 | 244 | 1000 | 1000 |
| E03 | 0.5779 | 0.2730 | 273 | 1000 | 1000 |
| E04 | 0.7060 | 0.2210 | 221 | 1000 | 1000 |
| E05 | 0.6130 | 0.2380 | 238 | 1000 | 1000 |
| E06 | 0.5588 | 0.2520 | 252 | 1000 | 1000 |

The script writes full-precision values; round the two score columns to
four decimal places when comparing. Do not edit the calculated values to
force agreement. If a value differs, check that the manifest checksum
verification passed, confirm the listed software versions, and report the
observed value and discrepancy.

The original historical Google Colab manuscript values were Edge-SSIM
0.7663 and ORB match ratio 0.2190. The original source images for those
historical results are unavailable, so those values cannot currently be
independently reproduced. They are distinct from the six reproducible
experiments above.

## Troubleshooting

- **Python 3.10 is missing:** on Ubuntu 22.04, install it with
  `sudo apt update` followed by
  `sudo apt install -y python3.10 python3.10-venv python3-pip`, then rerun
  `bash setup_image_comparison.sh`.
- **The venv module is missing:** install it with
  `sudo apt update` followed by
  `sudo apt install -y python3.10-venv`, then rerun setup. The setup script
  itself never invokes `sudo` or installs system packages.
- **The existing environment is incomplete or not isolated:** setup does
  not delete or replace it. Preserve it and run setup from a clean clone,
  or have your local environment administrator resolve the environment
  conflict before retrying.
- **Dependency installation or version verification fails:** check network
  access, ensure Python 3.10 is active, and run
  `bash setup_image_comparison.sh` again. The script reports any package
  whose installed version differs from the validated version.
- **A checksum mismatch is reported:** verify the file with
  `sha256sum -c data/image_comparison/SHA256SUMS` from the repository root.
  Do not edit the manifest to accept an unverified replacement.
- **An input is missing:** confirm that the repository clone includes
  `data/image_comparison/images/`, `manifest.json`, and `SHA256SUMS`.
- **An import fails:** activate `.venv-image-comparison` and reinstall from
  `requirements-image-comparison.txt` using the commands above.
- **The output directory already exists:** normal runs create a new
  timestamped directory. Do not delete or replace previous runs; retry
  after the UTC timestamp advances.
- **libpng reports an embedded sRGB/cHRM profile warning:** the approved
  PNGs emitted these warnings during the validated run, which still
  completed successfully. Confirm the source checksums and inspect the
  remaining output for actual errors.
- **Results differ from the reference:** verify Python/package versions
  and checksums, then report the difference. Do not alter the methodology
  or numerical output.

## Data provenance and governance

The ten unique input images in this dataset were approved for public
release and copied byte-for-byte from their original experiment files.
Their original locations and SHA-256 digests are recorded in the manifest.
E06 references the E02 physical image and E01 simulation image without
duplicating either file.

This public image dataset does **not** include E57 scans, OpenUSD scenes,
textures, referenced assets, ROS bags, derived point clouds, or any other
restricted files. Those assets remain excluded and must not be added to
this dataset.
