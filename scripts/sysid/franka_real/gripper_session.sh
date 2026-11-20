#!/bin/bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Gripper sysid session: Elena's three gripper profiles x REPEATS through gripper_bridge.
# Usage: gripper_session.sh <session> [repeats=3]
# Steps: stop franka_gripper_1 -> start gripper_bridge on Thor -> play profiles -> stop bridge (SIGINT,
# log flushed) -> copy the bridge log back -> restart franka_gripper_1.
set -euo pipefail
SESSION=${1:?session name}
REPEATS=${2:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/data/$SESSION/gripper"
mkdir -p "$OUT"
D() { sg docker -c "docker $(printf '%q ' "$@")"; }
ROS='source /opt/ros/noetic/setup.bash; source /root/catkin_ws/devel/setup.bash'
THOR="ssh -o BatchMode=yes franka-thor"

restore() {
  echo "== restoring franka_gripper_1"
  $THOR 'docker kill -s INT gripper_bridge >/dev/null 2>&1; sleep 3; docker rm -f gripper_bridge >/dev/null 2>&1;
         docker exec -d franka-interface bash -ic "/root/franka_real_robot/docker/scripts/start_franka_gripper.sh > /tmp/franka_gripper_restart.log 2>&1"' || true
  scp -q "franka-thor:gripper_bridge/logs/${SESSION}.csv" "$OUT/bridge_log.csv" || true
  sleep 6
  D exec frankapy_policy bash -c "$ROS; rosnode list | grep -q franka_gripper_1 && echo franka_gripper_1 back"
}
trap restore EXIT

echo "== stopping franka_gripper_1"
D exec frankapy_policy bash -c "$ROS; rosnode kill /franka_gripper_1"
sleep 2
echo "== starting gripper_bridge on Thor"
$THOR "mkdir -p ~/gripper_bridge/logs; docker rm -f gripper_bridge >/dev/null 2>&1;
       docker run -d --name gripper_bridge --net host -e ROS_MASTER_URI=http://10.29.92.26:11311 -e ROS_IP=10.29.92.26 \
         -v \$HOME/gripper_bridge:/w franka-interface:test bash -c \
         'source /opt/ros/noetic/setup.bash && exec /w/gripper_bridge _log_path:=/w/logs/${SESSION}.csv' >/dev/null"
sleep 4

for r in $(seq 0 $((REPEATS - 1))); do
  for p in fit/gripper_slow fit/gripper_small_changes heldout/gripper_variable_cycles; do
    name=$(basename "$p")
    echo "== $name repeat $r"
    D exec frankapy_policy bash -c "$ROS; python ${SYSID_CONTAINER_TOOLS:-/root/sysid}/gripper_profile.py \
        --profile ${SYSID_CONTAINER_PROFILES:-/root/sysid/profiles_200hz}/$p.csv --repeat $r --out ${SYSID_CONTAINER_TOOLS:-/root/sysid}/data/$SESSION/gripper/${name}_r$r"
  done
done
