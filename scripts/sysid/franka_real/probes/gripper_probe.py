#!/usr/bin/env python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Measure how the Franka Hand responds to command timing. Gripper only; the arm is not commanded.

Tests (each logged separately):
  stroke      full close/open at several speeds -> latency, achieved speed, settling
  midmotion   a second move goal sent while the first is still moving -> queue vs retarget vs error
  stop_move   stop sent mid-motion, then an immediate new move -> stop latency and restart delay

Writes <out>/<test>/{events.csv, width.csv} and <out>/run.json.
Run inside the frankapy container with ROS_MASTER_URI pointing at franka-thor.
"""

import argparse
import csv
import json
import os
import threading
import time

import actionlib
import rospy
from franka_gripper.msg import MoveAction, MoveGoal, StopAction, StopGoal
from sensor_msgs.msg import JointState

W_MIN, W_MAX, V_MAX = 0.0, 0.08, 0.1


class Recorder:
    """Collects gripper width samples and timestamped events for one test."""

    def __init__(self):
        self.lock = threading.Lock()
        self.width = []  # (t_local, t_stamp, width)
        self.events = []  # (t_local, name, detail)
        self.active = False

    def on_state(self, msg):
        if self.active:
            with self.lock:
                self.width.append((time.time(), msg.header.stamp.to_sec(), sum(msg.position)))

    def event(self, name, **detail):
        with self.lock:
            self.events.append((time.time(), name, json.dumps(detail)))

    def save(self, path):
        os.makedirs(path)
        with open(os.path.join(path, "width.csv"), "w") as f:
            w = csv.writer(f)
            w.writerow(["t_local", "t_thor_stamp", "width_m"])
            w.writerows(self.width)
        with open(os.path.join(path, "events.csv"), "w") as f:
            w = csv.writer(f)
            w.writerow(["t_local", "event", "detail"])
            w.writerows(self.events)


def check(width, speed):
    if not (W_MIN <= width <= W_MAX and 0 < speed <= V_MAX):
        raise ValueError(f"unsafe gripper command width={width} speed={speed}")


def send_move(client, rec, tag, width, speed):
    check(width, speed)

    def done(status, result):
        rec.event(
            f"{tag}_done",
            status=status,
            success=bool(result and result.success),
            error=(result.error if result else ""),
        )

    rec.event(f"{tag}_sent", width=width, speed=speed)
    client.send_goal(MoveGoal(width=width, speed=speed), done_cb=done)


def wait_idle(clients, timeout):
    deadline = time.time() + timeout
    for c in clients:
        c.wait_for_result(rospy.Duration(max(0.1, deadline - time.time())))


def settle(seconds):
    time.sleep(seconds)


def run_test(name, out, rec, body):
    print(f"[{name}] start", flush=True)
    rec.width, rec.events, rec.active = [], [], True
    settle(0.5)
    body()
    settle(1.0)
    rec.active = False
    rec.save(os.path.join(out, name))
    print(f"[{name}] saved {len(rec.width)} width samples, {len(rec.events)} events", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="new output directory")
    p.add_argument("--robot-num", type=int, default=1)
    p.add_argument("--slow-speed", type=float, default=0.02)
    p.add_argument("--stroke-speeds", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    p.add_argument("--dry-run", action="store_true", help="print the plan, do not connect")
    a = p.parse_args()

    plan = {
        "stroke": [("move", W_MAX, 0.05)]
        + [x for v in a.stroke_speeds for x in (("move", W_MIN, v), ("move", W_MAX, v))],
        "midmotion": [("move", W_MIN, a.slow_speed), ("after 1.0 s: second move", 0.06, a.slow_speed)],
        "stop_move": [
            ("move", W_MIN, a.slow_speed),
            ("after 1.0 s: stop", None, None),
            ("then move", W_MAX, a.slow_speed),
        ],
    }
    for k, v in plan.items():
        for _, w, s in v:
            if w is not None:
                check(w, s)
    if a.dry_run:
        print(json.dumps(plan, indent=1))
        return
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; use a new directory")
    os.makedirs(a.out)

    ns = f"/franka_gripper_{a.robot_num}"
    rospy.init_node("gripper_probe", anonymous=True, disable_signals=True)
    rec = Recorder()
    rospy.Subscriber(f"{ns}/joint_states", JointState, rec.on_state, queue_size=100)
    move_a = actionlib.SimpleActionClient(f"{ns}/move", MoveAction)
    move_b = actionlib.SimpleActionClient(f"{ns}/move", MoveAction)  # second client: track both goals
    stop = actionlib.SimpleActionClient(f"{ns}/stop", StopAction)
    for c in (move_a, move_b, stop):
        if not c.wait_for_server(rospy.Duration(5)):
            raise SystemExit("gripper action servers not available")

    def stroke():
        send_move(move_a, rec, "open_start", W_MAX, 0.05)
        wait_idle([move_a], 5)
        for v in a.stroke_speeds:
            settle(0.5)
            send_move(move_a, rec, f"close_v{v}", W_MIN, v)
            wait_idle([move_a], 10)
            settle(0.5)
            send_move(move_a, rec, f"open_v{v}", W_MAX, v)
            wait_idle([move_a], 10)

    def midmotion():
        send_move(move_a, rec, "open_start", W_MAX, 0.05)
        wait_idle([move_a], 5)
        settle(0.5)
        send_move(move_a, rec, "first", W_MIN, a.slow_speed)
        settle(1.0)
        send_move(move_b, rec, "second", 0.06, a.slow_speed)
        wait_idle([move_a, move_b], 15)

    def stop_move():
        send_move(move_a, rec, "open_start", W_MAX, 0.05)
        wait_idle([move_a], 5)
        settle(0.5)
        send_move(move_a, rec, "first", W_MIN, a.slow_speed)
        settle(1.0)
        rec.event("stop_sent")
        stop.send_goal(
            StopGoal(),
            done_cb=lambda s, r: rec.event(
                "stop_done", status=s, success=bool(r and r.success), error=(r.error if r else "")
            ),
        )
        stop.wait_for_result(rospy.Duration(5))
        send_move(move_b, rec, "after_stop", W_MAX, a.slow_speed)
        wait_idle([move_a, move_b], 15)

    meta = {
        "started": time.time(),
        "plan": plan,
        "robot_num": a.robot_num,
        "note": "gripper only, unloaded; widths are total opening in m",
    }
    try:
        run_test("stroke", a.out, rec, stroke)
        run_test("midmotion", a.out, rec, midmotion)
        run_test("stop_move", a.out, rec, stop_move)
        meta["result"] = "complete"
    except Exception as exc:
        meta["result"] = f"aborted: {exc!r}"
        stop.send_goal(StopGoal())
        raise
    finally:
        meta["finished"] = time.time()
        with open(os.path.join(a.out, "run.json"), "w") as f:
            json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
