#!/bin/bash
# Route 1 nav stack (2026-11-04): OpenVINS mono VIO + elevation_mapping_cupy in the Jazzy container
# (image viplanner-nav:jazzy, built from nav_stack/docker). Start it next to the sim launched with
#   NAV=1 PHYSICS_HZ=200 ./run_stair_usd.sh        (POSE=vio to steer by the VIO pose)
# Inside: nav_bridge.py, one process (one DDS participant -- the host ran out of CycloneDDS participant
# indices with one per script) holding start_vio.py's OpenVINS config writer + supervisor (OpenVINS itself
# runs as its child), vio_relay.py (/ov_msckf/odomimu -> /vio/odom + TF odom->base_link),
# depth_to_points.py (/camera/depth -> /camera/points) and elevation_relay.py (-> /elevation/height);
# plus elevation_mapping_node. Logs: nav_stack/logs/vio.log (nav_bridge + OpenVINS), elevation_mapping.log.
# Stop: docker stop viplanner-nav. Avoid extra ros2 CLI processes while it runs (participant limit).
#   STAND_HEIGHT=0.53   base_link above the ground at the start (map initialiser); leo 0.58, go2 0.30
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/logs"
docker rm -f viplanner-nav >/dev/null 2>&1 || true
docker run -d --name viplanner-nav --rm --gpus all --network=host --ipc=host -u "$(id -u):$(id -g)" \
  -e ROS_DOMAIN_ID=60 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e CYCLONEDDS_URI=file:///cyclonedds.xml \
  -e HOME=/tmp -e ROS_LOG_DIR=/tmp/roslog \
  -v /home/itri/Desktop/viplanner2/sim_launch/cyclonedds.xml:/cyclonedds.xml:ro \
  -v "$HERE":/nav:ro -v "$HERE/logs":/logs:rw \
  viplanner-nav:jazzy bash -c "
    source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash
    EMC=\$(ros2 pkg prefix elevation_mapping_cupy)/share/elevation_mapping_cupy
    python3 /nav/scripts/nav_bridge.py > /logs/vio.log 2>&1 &
    ros2 run elevation_mapping_cupy elevation_mapping_node.py --ros-args -r __node:=elevation_mapping_node \
      --params-file \$EMC/config/core/core_param.yaml --params-file /nav/config/elevation_sim.yaml \
      -p use_sim_time:=true -p 'initialize_tf_offset:=[-${STAND_HEIGHT:-0.53}]' \
      > /logs/elevation_mapping.log 2>&1 &
    wait"
echo "viplanner-nav started; logs in $HERE/logs"
