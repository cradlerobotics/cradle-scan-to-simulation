# CRADLE Scan-to-Simulation

Reproducible workflow for CRADLE indoor-environment reconstruction, NVIDIA Isaac Sim deployment, ROS 2 teleoperation and sensing, and physical-to-simulated LiDAR fidelity evaluation.

> **Repository status:** This public repository provides the CRADLE scan-to-simulation analysis scripts, configuration metadata, numerical results, and reproducibility documentation. The original E57 scans and OpenUSD scenes, including their associated assets, are not distributed because their release has not been authorised. Reproducing the complete experimental workflow requires authorised access to these inputs.

## 1. Overview

This repository provides the scripts, configuration records, numerical outputs, and step-by-step commands used to:

1. deploy a collected OpenUSD environment and Scout V2 robot in NVIDIA Isaac Sim;
2. operate the robot through ROS 2 keyboard teleoperation;
3. record simulated LaserScan, camera, odometry, IMU, TF, and velocity-command data;
4. extract a horizontal physical slice from an E57 point cloud;
5. reconstruct a global simulated LiDAR map from the recorded ROS 2 bag;
6. apply the recorded `base_link` to `ouster_lidar` transformation;
7. register the physical E57 slice with the simulated LiDAR map;
8. calculate directional and symmetric distance and coverage metrics;
9. perform constrained isotropic-scale sensitivity analysis; and
10. regenerate the manuscript figures and numerical result files.

## 2. Validated reference results

The physically validated primary configuration uses:

- E57 slice height: **0.70 m above the detected floor**;
- isotropic scale: **1.000**;
- physical-to-simulation coverage within 0.25 m: **92.894%**;
- simulation-to-physical coverage within 0.25 m: **69.683%**;
- symmetric coverage within 0.25 m: **81.288%**;
- symmetric trimmed RMSE: **0.194 m**.

Scale sensitivity is reported separately and does not replace the physical unit-scale result.

## 3. Repository structure

```text
cradle-scan-to-simulation/
├── config/                       # Portable metadata summaries
├── docs/                         # Documentation and approved figures
├── environment_manifest/         # Expected restricted-file layout
├── examples/                     # Small non-restricted examples
├── restricted_data/              # Local-only placeholders, ignored by Git
│   ├── e57/
│   ├── rosbags/
│   ├── usd/
│   ├── screenshots/
│   └── derived_point_clouds/
├── results/
│   ├── metrics/                  # Numerical outputs and evaluation curves
│   └── tables/
├── scripts/                      # Reproducible analysis scripts
├── requirements.txt              # Pip-installable Python dependencies
├── requirements-ros.txt          # ROS 2 Humble apt dependencies
└── run_analysis.sh               # Complete analysis pipeline runner
```

## 4. Supported environment

The workflow was developed for:

- Ubuntu 22.04;
- ROS 2 Humble;
- NVIDIA Isaac Sim 6.1 for the validated experiment stage;
- Python 3.10.

The source Scout V2 repository was originally prepared for Isaac Sim 5.1. In Isaac Sim 6.1, the front and rear articulation-controller targets required correction to the Scout V2 articulation root before teleoperation worked reliably.

## 5. Clone the repository

Open an Ubuntu terminal and run:

```bash
cd ~
git clone https://github.com/cradlerobotics/cradle-scan-to-simulation.git
cd cradle-scan-to-simulation
```

For a private repository, authenticate with GitHub CLI before cloning:

```bash
gh auth login
gh repo clone cradlerobotics/cradle-scan-to-simulation
cd cradle-scan-to-simulation
```

## 6. Install system and ROS dependencies

Install the required ROS 2 Humble packages:

```bash
sudo apt update
sudo apt install -y \
  ros-humble-ros-base \
  ros-humble-rosbag2 \
  ros-humble-rosbag2-storage-default-plugins \
  ros-humble-rclpy \
  ros-humble-geometry-msgs \
  ros-humble-nav-msgs \
  ros-humble-sensor-msgs \
  ros-humble-tf2-msgs \
  ros-humble-teleop-twist-keyboard
```

Source ROS 2:

```bash
source /opt/ros/humble/setup.bash
```

## 7. Create the Python environment

Create an isolated environment so NumPy and SciPy remain compatible:

```bash
cd ~/cradle-scan-to-simulation
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

When ROS Python packages are needed inside the analysis process, source ROS 2 before activating the environment:

```bash
source /opt/ros/humble/setup.bash
source .venv/bin/activate
```

## 8. Restricted data

The complete workflow requires detailed spatial and experimental data that are not distributed through this repository until release approval is confirmed.

Expected local placement:

```text
restricted_data/e57/Scan_0.e57

restricted_data/usd/CRADLE_Office_Model_working.usd
restricted_data/usd/CRADLE_ScoutV2_Experiment.usd
restricted_data/usd/robot_assets/scout_v2_robot_clean.usd

restricted_data/rosbags/cradle_2d_camera_full_traversal_01/
├── cradle_2d_camera_full_traversal_01_0.db3
└── metadata.yaml
```

The complete collected OpenUSD asset hierarchy must remain beside `CRADLE_Office_Model_working.usd` exactly as generated by Isaac Sim's **Collect and Save As** operation. Renaming internal collected-asset folders may break USD references.

See:

```text
environment_manifest/restricted_files_manifest.txt
restricted_data/README.md
```

## 9. Open the validated experiment in Isaac Sim

Launch Isaac Sim using the installation-specific launcher, for example:

```bash
cd ~/isaacsim
./isaac-sim.sh
```

In Isaac Sim:

1. Select **File > Open**.
2. Open:

```text
restricted_data/usd/CRADLE_ScoutV2_Experiment.usd
```

3. Wait for all references and textures to load.
4. Confirm that `/World/PhysicsScene` exists.
5. Confirm that the Scout V2 articulation root is valid.
6. Click **Play**.

The validated experiment uses an identity outer environment transform and an internal unit-conversion wrapper. Do not remove or rescale that wrapper without repeating dimensional validation.

## 10. Verify ROS 2 topics

Open a new terminal:

```bash
source /opt/ros/humble/setup.bash
ros2 topic list | grep -E 'cmd_vel|odom|ouster|scan|imu|camera|tf'
```

Expected topics:

```text
/cmd_vel
/ouster/point_cloud
/ouster/scan
/scoutv2/camera
/scoutv2/camera_info
/scoutv2/imu
/scoutv2/odom
/tf
```

Check key message types:

```bash
ros2 topic type /ouster/scan
ros2 topic type /ouster/point_cloud
ros2 topic type /scoutv2/odom
ros2 topic type /cmd_vel
```

Expected types:

```text
sensor_msgs/msg/LaserScan
sensor_msgs/msg/PointCloud2
nav_msgs/msg/Odometry
geometry_msgs/msg/Twist
```

## 11. Teleoperate the robot

Keep Isaac Sim in Play mode. In a new terminal:

```bash
source /opt/ros/humble/setup.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
  --ros-args --remap cmd_vel:=/cmd_vel
```

Controls:

```text
i  move forward
,  move backward
j  rotate left
l  rotate right
k  stop
```

Use smooth commands and stop the robot before terminating teleoperation.

## 12. Record the final ROS 2 bag

Create a recording directory:

```bash
mkdir -p ~/cradle_rosbags/final_2d
cd ~/cradle_rosbags/final_2d
```

Record the evaluated topic set:

```bash
source /opt/ros/humble/setup.bash
ros2 bag record \
  -o cradle_2d_camera_full_traversal_01 \
  /ouster/scan \
  /scoutv2/camera \
  /scoutv2/odom \
  /scoutv2/imu \
  /tf \
  /cmd_vel
```

After the traversal:

1. press `k` in the teleoperation terminal;
2. press `Ctrl+C` in the teleoperation terminal;
3. press `Ctrl+C` once in the bag-recording terminal;
4. wait for `Recording stopped` before closing Isaac Sim.

Inspect the bag:

```bash
ros2 bag info cradle_2d_camera_full_traversal_01
```

## 13. Run the complete analysis

After placing the approved E57 file and ROS 2 bag under `restricted_data/`, run:

```bash
cd ~/cradle-scan-to-simulation
source /opt/ros/humble/setup.bash
source .venv/bin/activate
./run_analysis.sh
```

The runner executes the final pipeline in this order:

```text
01_inspect_inputs.py
02_extract_laserscan_odometry.py
03b_extract_tf_tree.py
03c_build_sim_lidar_map_tf_corrected.py
04_inspect_e57_floor_levels.py
04b_extract_e57_candidate_slices.py
05_register_e57_to_sim.py
06_scale_sensitivity.py
07_generate_paper_figures.py
```

## 14. Generated manuscript figures

A successful run creates:

```text
figures/Figure18_LiDAR_Registration.png
figures/Figure18_LiDAR_Registration.pdf
figures/Figure19_Registration_Error_CDF.png
figures/Figure19_Registration_Error_CDF.pdf
figures/Figure20_Coverage_Threshold.png
figures/Figure20_Coverage_Threshold.pdf
```

Figure 18 is rotated anticlockwise for compact landscape presentation. The presentation rotation does not alter the registered coordinates or calculated metrics.

## 15. Generated numerical outputs

Key outputs include:

```text
results/final_registration_metrics.json
results/final_registration_metrics.txt
results/registration_error_cdf.csv
results/coverage_threshold_curve.csv
results/registration_slice_candidates.csv
results/scale_sensitivity.csv
results/scale_sensitivity.json
```

## 16. Analysis stages

| Script                                      | Purpose                                                                    |
| ------------------------------------------- | -------------------------------------------------------------------------- |
| `01_inspect_inputs.py`                    | Validates E57 and ROS-bag metadata and topic counts.                       |
| `02_extract_laserscan_odometry.py`        | Extracts LaserScan and odometry without loading camera images into memory. |
| `03b_extract_tf_tree.py`                  | Recovers recorded TF edges and the LiDAR extrinsic transform.              |
| `03c_build_sim_lidar_map_tf_corrected.py` | Builds the TF-corrected global simulated LiDAR map.                        |
| `04_inspect_e57_floor_levels.py`          | Detects the dominant floor level from the E57 vertical distribution.       |
| `04b_extract_e57_candidate_slices.py`     | Extracts candidate horizontal E57 structural slices.                       |
| `05_register_e57_to_sim.py`               | Performs coarse SE(2) alignment and ICP refinement.                        |
| `06_scale_sensitivity.py`                 | Evaluates constrained isotropic scales from 0.970 to 1.030.                |
| `07_generate_paper_figures.py`            | Generates the final paper figures and source numerical files.              |

Diagnostic scripts retained for traceability:

```text
03_build_sim_lidar_map.py
03a_diagnose_sim_lidar_map.py
```

## 17. Methodological notes

- The E57 floor level is detected from the vertical point-density distribution.
- Candidate physical slices are tested at 0.70, 0.90, 1.10, and 1.30 m above the detected floor.
- The principal comparison uses the 0.70 m slice because it produced the strongest constrained rigid-registration result.
- The recorded `base_link` to `ouster_lidar` transformation contains an approximately 180-degree roll. The planar scan-angle direction is therefore reversed before applying robot yaw.
- The final simulated map retains ranges from 1 to 15 m and applies a 0.03 m voxel filter.
- Scale 1.000 remains the principal physically validated configuration.
- Scale-optimised values are reported only as sensitivity results.
- Directional and symmetric metrics are reported separately because the physical and simulated datasets do not have identical spatial support.

## 18. Troubleshooting

### RViz does not display the robot body

RViz `RobotModel` requires a URDF or Xacro description and a `robot_description` source. The validated Isaac Sim asset is OpenUSD-based and does not automatically provide a URDF model.

### PointCloud2 or LaserScan exists but is not visible

Set the RViz fixed frame to:

```text
ouster_lidar
```

Then add:

```text
/ouster/point_cloud  PointCloud2
/ouster/scan         LaserScan
/scoutv2/camera      Image
```

### Robot receives `/cmd_vel` but does not move

For the validated Isaac Sim 6.1 stage, confirm that both front and rear Articulation Controller nodes target the Scout V2 articulation root, not `base_link`.

### SciPy warns about NumPy compatibility

Use the supplied virtual environment and `requirements.txt`; do not mix the system SciPy package with an unsupported newer NumPy version.

## 19. Data governance

The CRADLE scan-to-simulation analysis scripts, configuration metadata, numerical evaluation results, and reproducibility documentation are authorised for public release. The original E57 scans and OpenUSD scenes, including associated textures, referenced assets, and collected environment files, remain restricted and are not distributed through this repository. Reproducing the complete scan-to-simulation workflow requires authorised access to these excluded inputs. Public availability of the analysis code does not grant permission to redistribute the restricted source assets.

## 20. Citation

Citation details will be added after completion of the associated manuscript publication record.

## 21. Licence

The repository is publicly accessible for research transparency and reproducibility. No open-source software licence has yet been assigned. Public availability does not automatically grant permission to reuse, modify, or redistribute the source code. The original E57 scans and OpenUSD scenes, including their associated assets, are excluded from this repository and remain subject to institutional and project-specific restrictions. Any future software licensing decision will be made following the appropriate institutional review.

## Real-to-Simulation Image Comparison

The repository includes a reproducible image-comparison workflow
using Canny Edge-SSIM and ORB feature matching.

Six real-world versus Isaac Sim image pairs were evaluated using
the recovered Google Colab methodology.

The analysis scripts and dependencies are:

- `scripts/compare_real_sim_colab.py`
- `requirements-image-comparison.txt`

Full methodology, experimental results and limitations:

- [Image comparison documentation](docs/image_comparison.md)

The ten unique approved source images are included in
`data/image_comparison/`. E57 scans, OpenUSD scenes and their associated
assets remain restricted and are not included.

## Quick Start: Reproduce the Image-Comparison Experiments

On Ubuntu 22.04, run these commands:

```bash
git clone https://github.com/cradlerobotics/cradle-scan-to-simulation.git
cd cradle-scan-to-simulation
bash setup_image_comparison.sh
bash run_image_comparison.sh
```

Cloning downloads the repository but does **not** install dependencies. The
setup command checks for Python 3.10, creates or reuses the isolated
`.venv-image-comparison` environment, installs and verifies the required
packages, and checks the public image checksums. The run command uses that
environment to reproduce all six experiments and prints the generated
results directory.

See the [complete image-comparison reproducibility guide](docs/image_comparison.md)
for system requirements, methods, reference values, outputs, checksums, and
troubleshooting.
