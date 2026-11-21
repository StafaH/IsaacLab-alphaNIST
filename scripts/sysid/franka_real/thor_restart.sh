#!/bin/bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Restart franka-interface, the ROS interface and the gripper node on franka-thor (tmux panes 1-3 of the
# franka-interface container), then print the last lines of each pane. Does not move the robot.
# Use after an e-stop / reflex / "Franka exception", once Desk shows the robot unlocked with FCI active.
set -u
S=/root/franka_real_robot/docker/scripts
ssh -o BatchMode=yes "${SYSID_CONTROL_PC:-franka-thor}" "
T='docker exec franka-interface tmux send-keys -t 0:0'
\$T.1 C-c; \$T.2 C-c; \$T.3 C-c; sleep 4
\$T.1 '$S/start_franka_interface.sh' Enter; sleep 6
\$T.2 '$S/start_franka_ros_interface.sh' Enter; sleep 6
\$T.3 '$S/start_franka_gripper.sh' Enter; sleep 8
for p in 1 2 3; do echo \"== pane \$p\"; docker exec franka-interface tmux capture-pane -p -t 0:0.\$p | grep -v '^\$' | tail -4; done"
