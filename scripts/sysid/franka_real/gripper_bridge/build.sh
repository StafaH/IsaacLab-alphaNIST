#!/bin/bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Build inside the franka-interface image (same libfranka 0.9.2 + ROS Noetic as the controller).
set -e
cd "$(dirname "$0")"
source /opt/ros/noetic/setup.bash
g++ -O2 -std=c++17 -Wall gripper_bridge.cpp -o gripper_bridge \
  -I/root/franka-interface/libfranka/include -L/root/franka-interface/build/libfranka -lfranka \
  -Wl,-rpath,/root/franka-interface/build/libfranka \
  $(pkg-config --cflags --libs roscpp std_msgs sensor_msgs) -lpthread
echo built
