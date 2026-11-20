#!/usr/bin/env python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise gripper_bridge through the policy interface (25 Hz open/close stream). Gripper only.

Schedule (desired command published every 40 ms):
  0.0  open                      -> accepted immediately (first command)
  2.0  close                     -> accepted (grasp), fingers start closing
  2.4  open                      -> held back by accept_period until ~3.0, then stop + open mid-motion
  6.0  close, 8.0 open           -> clean, well-spaced cycle
  10.0-13.0 toggle every 0.2 s   -> acceptance limits changes to ~1 Hz
  13.0 open (hold to end)
Records /gripper_bridge/state and the published desired command to <out>.
"""

import argparse
import csv
import os
import time

import rospy
from std_msgs.msg import Float64MultiArray, Int8


def desired_at(t):
    if t < 2.0:
        return 0
    if t < 2.4:
        return 1
    if t < 6.0:
        return 0
    if t < 8.0:
        return 1
    if t < 10.0:
        return 0
    if t < 13.0:
        return int((t - 10.0) / 0.2) % 2
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--duration", type=float, default=16.0)
    a = p.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    os.makedirs(a.out)

    rospy.init_node("gripper_bridge_test", anonymous=True)
    states = []
    rospy.Subscriber(
        "/gripper_bridge/state", Float64MultiArray, lambda m: states.append((time.time(), *m.data)), queue_size=100
    )
    pub = rospy.Publisher("/gripper_bridge/command", Int8, queue_size=1)
    deadline = time.time() + 5
    while pub.get_num_connections() == 0 and time.time() < deadline:
        time.sleep(0.05)
    if pub.get_num_connections() == 0:
        raise SystemExit("gripper_bridge is not subscribed to /gripper_bridge/command")

    sent = []
    t0 = time.monotonic()
    k = 0
    while True:
        t = time.monotonic() - t0
        if t >= a.duration or rospy.is_shutdown():
            break
        d = desired_at(t)
        pub.publish(Int8(data=d))
        sent.append((time.time(), t, d))
        k += 1
        time.sleep(max(0.0, t0 + k * 0.04 - time.monotonic()))

    with open(os.path.join(a.out, "desired.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["t_wall", "t_rel", "desired"])
        w.writerows(sent)
    with open(os.path.join(a.out, "bridge_state.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "t_recv",
                "t",
                "accepted_cmd",
                "time_since_accept",
                "phase",
                "width",
                "is_grasped",
                "last_result",
                "accepted_seq",
            ]
        )
        w.writerows(states)
    print(f"sent {len(sent)} commands, received {len(states)} bridge states", flush=True)


if __name__ == "__main__":
    main()
