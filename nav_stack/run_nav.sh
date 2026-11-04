#!/bin/bash
# Route 1 nav stack (2026-11-04): OpenVINS mono VIO + elevation_mapping_cupy in the Jazzy container
# (image viplanner-nav:jazzy, built from nav_stack/docker). Start it next to the sim launched with
#   NAV=1 PHYSICS_HZ=500 ./run_stair_usd.sh        (POSE=vio to steer by the VIO pose)
# Inside: start_vio.py (waits for /tf_static + /camera/camera_info, writes the OpenVINS config, runs it),
# vio_relay.py (/ov_msckf/odomimu -> /vio/odom + TF odom->base_link), depth_image_proc
# (/camera/depth -> /camera/points), elevation_mapping_node, elevation_relay.py (-> /elevation/height).
# Logs: nav_stack/logs/<process>.log.   Stop: docker stop viplanner-nav
#   STAND_HEIGHT=0.53   base_link above the ground at the start (map initialiser); leo 0.58, go2 0.30
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/logs"
docker rm -f viplanner-nav >/dev/null 2>&1 || true
docker run -d --name viplanner-nav --rm --gpus all --network=host --ipc=host -u "$(id -u):$(id -g)" \
  -e ROS_DOMAIN_ID=60 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e CYCLONEDDS_URI=file:///cyclonedds.xml \
  -e HOME=/tmp -e ROS_LOG_DIR=/tmp/roslog \
  -v /home/itri/isaac-sim-docker/cyclonedds.xml:/cyclonedds.xml:ro \
  -v "$HERE":/nav:ro -v "$HERE/logs":/logs:rw \
  viplanner-nav:jazzy bash -c "
    source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash
    EMC=\$(ros2 pkg prefix elevation_mapping_cupy)/share/elevation_mapping_cupy
    python3 /nav/scripts/start_vio.py > /logs/vio.log 2>&1 &
    python3 /nav/scripts/vio_relay.py > /logs/vio_relay.log 2>&1 &
    ros2 run depth_image_proc point_cloud_xyz_node --ros-args -p use_sim_time:=true \
      -r image_rect:=/camera/depth -r camera_info:=/camera/camera_info -r points:=/camera/points \
      > /logs/depth_to_points.log 2>&1 &
    ros2 run elevation_mapping_cupy elevation_mapping_node.py --ros-args -r __node:=elevation_mapping_node \
      --params-file \$EMC/config/core/core_param.yaml --params-file /nav/config/elevation_sim.yaml \
      -p use_sim_time:=true -p 'initialize_tf_offset:=[-${STAND_HEIGHT:-0.53}]' \
      > /logs/elevation_mapping.log 2>&1 &
    python3 /nav/scripts/elevation_relay.py > /logs/elevation_relay.log 2>&1 &
    wait"
echo "viplanner-nav started; logs in $HERE/logs"
