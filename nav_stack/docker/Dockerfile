# Route 1 nav stack (user decision 2026-11-04): elevation_mapping_cupy (ros2 branch, Jazzy only) +
# OpenVINS (monocular VIO). Separate container because the host has ROS 2 foxy and Isaac humble.
# Based on elevation_mapping_cupy's docker/Dockerfile.x64; CUDA 12.8 for the RTX 5090
# (only its optional traversability filter imports it).
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=UTC ROS_DISTRO=jazzy

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl gnupg2 lsb-release git build-essential cmake python3-pip \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
      -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu noble main" \
      > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-ros-base ros-jazzy-rmw-cyclonedds-cpp \
      ros-jazzy-cv-bridge ros-jazzy-image-transport ros-jazzy-message-filters ros-jazzy-sensor-msgs-py \
      ros-jazzy-std-srvs ros-jazzy-tf-transformations ros-jazzy-tf2-ros ros-jazzy-tf2-geometry-msgs \
      ros-jazzy-depth-image-proc ros-jazzy-image-proc \
      ros-jazzy-grid-map-msgs ros-jazzy-grid-map-ros ros-jazzy-nav-msgs ros-jazzy-pcl-ros ros-jazzy-rosbag2-py \
      ros-jazzy-ament-cmake ros-jazzy-ament-cmake-python ros-jazzy-rosidl-default-generators \
      python3-colcon-common-extensions python3-numpy python3-opencv python3-scipy python3-shapely \
      python3-transforms3d python3-ruamel.yaml python3-yaml \
      libeigen3-dev libceres-dev libboost-all-dev libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# cupy 14 pulls numpy 2, but Jazzy (cv_bridge, ros2_numpy) is built against the system numpy 1.26
RUN python3 -m pip install --no-cache-dir --break-system-packages "cupy-cuda12x<14" "numpy<2" simple-parsing
# the node's traversability filter does need torch (use_chainer: false); cu128 wheels for the RTX 5090
# (cu128 index only: with PyPI as an extra index pip took a newer CUDA 13 build, too new for driver 570)
RUN python3 -m pip install --no-cache-dir --break-system-packages --index-url https://download.pytorch.org/whl/cu128 \
      torch "numpy<2"

# pinned sources (2026-11-04)
WORKDIR /ws/src
RUN git clone -b ros2 https://github.com/leggedrobotics/elevation_mapping_cupy.git \
      && git -C elevation_mapping_cupy checkout d9e1c9fe42ea3d463519333a443da99f680adde8 \
    && git clone -b jazzy https://github.com/Box-Robotics/ros2_numpy.git \
      && git -C ros2_numpy checkout 1ee0d5b903ea11e440f0b02ccf0e6d1e3124aaa9 \
    && git clone https://github.com/rpng/open_vins.git \
      && git -C open_vins checkout 69488123ed9362dd44b6f28e7f4680abbff1442b

# Jazzy dropped the deprecated .h headers OpenVINS still includes
RUN grep -rlE "(image_transport/image_transport|tf2_geometry_msgs/tf2_geometry_msgs|cv_bridge/cv_bridge)\.h\b" open_vins \
      | xargs -r sed -i -E 's#(image_transport/image_transport|tf2_geometry_msgs/tf2_geometry_msgs|cv_bridge/cv_bridge)\.h([>"])#\1.hpp\2#g'

WORKDIR /ws
RUN . /opt/ros/jazzy/setup.sh && colcon build --symlink-install --event-handlers console_direct- \
      --cmake-args -DCMAKE_BUILD_TYPE=Release --packages-skip ov_eval

RUN echo "source /opt/ros/jazzy/setup.bash && source /ws/install/setup.bash" >> /etc/bash.bashrc
ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=60
CMD ["bash"]
