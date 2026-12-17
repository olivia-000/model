#!/bin/bash
# Host side of the ROS2 segmentation pipeline for M2F=ros (run_stair_usd.sh):
#   m2f_worker.py (mask2former_env) <-TCP-> m2f_ros_bridge.py (/camera/rgb -> /segmentation/raw)
#   M2F_TEMPORAL=1: motion-compensated temporal fusion in the worker (m2f_temporal.py)
#   M2F_QUERY=1: per-query class smoothing in the worker instead (m2f_temporal.QuerySmoothing)
#   semantic_traversability_filter.py (/segmentation/raw + /traversability/policy -> /segmentation/filtered)
# Usage: [M2F_MODEL=facebook/mask2former-swin-large-ade-semantic] [M2F_TEMPORAL=1] ./run_seg_pipeline.sh [policy.yaml]     (Ctrl-C stops all three)
cd "$(dirname "$0")"
POLICY="${1:-policy.yaml}"
source ~/miniconda3/etc/profile.d/conda.sh
trap 'kill 0' EXIT
conda run --no-capture-output -n mask2former_env python m2f_worker.py ${M2F_MODEL:+--model "$M2F_MODEL"} ${M2F_TEMPORAL:+--temporal} ${M2F_QUERY:+--query-smooth} &
(
  conda deactivate 2>/dev/null
  source /opt/ros/foxy/setup.bash
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=60
  /usr/bin/python3 m2f_ros_bridge.py &
  /usr/bin/python3 semantic_traversability_filter.py --policy "$POLICY" &
  wait
) &
wait
