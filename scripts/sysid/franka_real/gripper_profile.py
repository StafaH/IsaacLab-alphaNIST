#!/usr/bin/env python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play one gripper sysid profile through gripper_bridge's explicit move input (runs in frankapy_policy).

Each ramp in Elena's CSV (finger1 + finger2 = total opening) becomes one move(width, speed) sent at
the ramp start, with speed = |delta width| / ramp duration. The bridge logs issue/start/done/result
and the gripper width stream with the Hand's own timestamps; this script logs what it sent.
Writes <out>/{moves.csv, run.json}.
"""

import argparse
import csv
import hashlib
import json
import os
import time


def ramps(path):
    with open(path) as f:
        rows = [
            (float(r["time_s"]), float(r["panda_finger_joint1"]) + float(r["panda_finger_joint2"]))
            for r in csv.DictReader(f)
        ]
    events, moving = [], False
    for (t_prev, w_prev), (t, w) in zip(rows, rows[1:]):
        if abs(w - w_prev) > 1e-9 and not moving:
            moving, t0, w0 = True, t_prev, w_prev
        elif abs(w - w_prev) <= 1e-9 and moving:
            moving = False
            events.append({"t": t0, "from": w0, "width": w_prev, "speed": abs(w_prev - w0) / (t_prev - t0)})
    return rows[0][1], rows[-1][0], events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    start_width, duration, events = ramps(a.profile)
    for e in events:
        if not (0.0 <= e["width"] <= 0.08 and 0.0 < e["speed"] <= 0.1):
            raise SystemExit(f"unsafe move {e}")
    plan = {"profile": os.path.basename(a.profile), "start_width": start_width, "duration_s": duration, "moves": events}
    print(json.dumps(plan))
    if a.dry_run:
        return
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists")
    os.makedirs(a.out)

    import rospy
    from std_msgs.msg import Float64MultiArray

    rospy.init_node("gripper_profile", anonymous=True)
    pub = rospy.Publisher("/gripper_bridge/move", Float64MultiArray, queue_size=10)
    deadline = time.time() + 5
    while pub.get_num_connections() == 0 and time.time() < deadline:
        time.sleep(0.05)
    if pub.get_num_connections() == 0:
        raise SystemExit("gripper_bridge is not running")

    pub.publish(Float64MultiArray(data=[start_width, 0.04]))  # go to the profile's start width
    time.sleep(3.0)

    sent = []
    t0 = time.monotonic()
    t0_wall = time.time()
    for e in events:
        while time.monotonic() - t0 < e["t"]:
            time.sleep(0.0005)
        pub.publish(Float64MultiArray(data=[e["width"], e["speed"]]))
        sent.append((time.time(), time.monotonic() - t0, e["t"], e["from"], e["width"], e["speed"]))
    while time.monotonic() - t0 < duration:
        time.sleep(0.01)

    with open(os.path.join(a.out, "moves.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["t_wall_sent", "t_rel_sent", "t_profile", "from_width", "width", "speed"])
        w.writerows(sent)
    with open(a.profile, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(
            dict(
                plan,
                repeat=a.repeat,
                profile_sha256=sha,
                t0_wall=t0_wall,
                interface="gripper_bridge ~move (libfranka Gripper::move)",
                load="unloaded",
            ),
            f,
            indent=1,
        )
    print(f"sent {len(sent)} moves", flush=True)


if __name__ == "__main__":
    main()
