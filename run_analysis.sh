#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

source /opt/ros/humble/setup.bash

mkdir -p \
inputs \
intermediate \
figures \
logs \
results \
config

ln -sfn \
"$ROOT/restricted_data/e57/Scan_0.e57" \
inputs/cradle_physical_scan.e57

ln -sfn \
"$ROOT/restricted_data/rosbags/cradle_2d_camera_full_traversal_01" \
inputs/cradle_simulated_rosbag

for script in \
01_inspect_inputs.py \
02_extract_laserscan_odometry.py \
03b_extract_tf_tree.py \
03c_build_sim_lidar_map_tf_corrected.py \
04_inspect_e57_floor_levels.py \
04b_extract_e57_candidate_slices.py \
05_register_e57_to_sim.py \
06_scale_sensitivity.py \
07_generate_paper_figures.py
do
    echo
    echo "===== RUNNING $script ====="
    python3 "scripts/$script"
done

echo
echo "===== ANALYSIS COMPLETE ====="
echo "Figures: $ROOT/figures"
echo "Results: $ROOT/results"
