# Capturing the policy-speed profiles on the SRL Franka

Step-by-step for capturing Elena's open-loop [policy-speed profiles](../policy_speed_motions/README.md)
(22 profiles × 3 repeats, about 65 minutes of robot time) with
[`run_policy_speed_session.py`](run_policy_speed_session.py). The rest of this folder's
[README](README.md) has background on the capture pipeline.

## Before you start

- **Machines:**
  - Policy PC (`franka-dev`): runs the script.
  - Control PC (`franka-thor`): runs franka-interface.
  - Desk: <https://172.16.0.2>.
- **Robot setup:**
  - Clear the table in front of the robot: remove the NIST board and any loose objects.
  - The wrist mount and cameras stay on.
  - The script opens the Franka Hand to 60 mm itself.
- **Safety:** someone stays at the e-stop for the whole session. The script asks for a confirmation
  before it moves anything, then asks for Enter before each profile.

## Steps

1. **Desk:**
   - Release the e-stop and unlock the joints.
   - Activate FCI (blue light).
   - If the arm sits near the edge of the workspace, hand-guide it toward the middle of the table first.
2. **Restart the robot software** on the policy PC:

   ```bash
   cd ~/policy_pc/ext/IsaacLab-alphaNIST && git fetch && git checkout pyin/sysid-policy-speed-capture && git pull
   cd scripts/sysid/franka_real
   export SYSID_DATA=~/policy_pc/sysid/data          # keep captures next to the earlier sessions
   ./thor_restart.sh                                  # restarts franka-interface, ROS interface, gripper
   ```

3. **Check the robot.** This doesn't move anything:

   ```bash
   python3 run_policy_speed_session.py --preflight-only
   ```

   It checks:
   - Thor is reachable.
   - FCI is on.
   - The robot state is live and the robot is idle with no errors.
   - The gripper node is publishing.
   - The arm is at least 30 mm from the virtual walls.

   If a check fails, it prints the fix. Repeat steps 1–3 until it prints `preflight OK`.
4. **Run the session:**

   ```bash
   python3 run_policy_speed_session.py
   ```

   - Type `yes` after the safety checklist.
   - Before each profile, press Enter to run it, `s` to skip it, or `q` to quit.
   - Each run goes HOME → profile start (slowly, at 0.15 rad/s) → profile (200 Hz) → HOME.
   - Each run prints one line with its duration and `OK`.
5. **When it finishes**, the script prints the path of `franka_sysid_policy_speed_<date>.tar` in
   `$SYSID_DATA`. Upload the tar to Drive and send Elena the link.

## If a run stops

The script stops at the first problem: a reflex, a contact, a wall stop or skipped targets. It prints
the recovery steps:

1. Clear the cause in Desk: release the e-stop, unlock the joints, activate FCI.
2. Run `./thor_restart.sh`.
3. Run `python3 run_policy_speed_session.py --preflight-only`.
4. Rerun **the same command**. Finished runs are skipped. An interrupted run is kept as `*_aborted_<time>`
   and retried.

If the same profile keeps stopping, leave it out with `--only <the other names>` (or `--skip-wall-chirps`
for the three chirps below), and note which one it was for Patrick and Elena.

To see what franka-interface printed:

```bash
ssh franka-thor 'docker exec franka-interface tmux capture-pane -p -t 0:0.1'
```

Pane 1 is franka-interface, 2 is the ROS interface and 3 is the gripper. "Frame N" in a stop message
refers to a link; N = 7 is the flange.

## Clearance check

Every streamed target, and the straight HOME ↔ start moves, were checked offline against both
virtual-wall layers:

| Layer | Where it is | What it checks | What it covers |
|---|---|---|---|
| franka-interface | C++, on Thor | Planes at x −0.46 / +0.75 m, y ±0.47 m, z −0.015 / 1.25 m, with per-frame thresholds of 70–110 mm | Every 1 kHz step, frames link 2 to the flange |
| frankapy | Python | Wall boxes | Only the goal pose of each move to the start |

Results:

- **19 profiles:** at least 68 mm from the franka-interface walls. The fingertip stays at least 27 cm above
  the robot base.
- **The `j1`, `j2` and `j6` task-range chirps:** 12 mm inside the franka-interface thresholds.
  - For j1 to cause a wall stop, the joint would have to overshoot its target by 33 mrad. Earlier chirps
    overshot by at most 2.3 mrad.
  - For j2 and j6, the margin is set by the joints held still.
  - The j2 and j6 start poses are inside frankapy's padded boxes. For those two moves only, the script skips
    frankapy's goal check; the franka-interface walls stay active.
  - The real hand stays within x ≤ 0.72 m, |y| ≤ 0.39 m and z ≥ 0.24 m.
  - These three run last. A wall stop during them is a safe halt.

## Help from Claude

Patrick's Claude Code session on the policy PC already has the full context: it built this tooling, ran the
clearance checks, and knows the robot's current state. Logged in as Patrick on the policy PC, run:

```bash
cd ~ && claude --resume e2184bad-63dc-4207-8add-eaa17cb583e4
```

Or run `claude` in `~/policy_pc/sysid` for a fresh session that reads the same notes. Ask it anything, for
example "preflight says X, what do I do?" It will run read-only checks and `./thor_restart.sh` for you,
but it never starts motion or uses Desk; those stay with the person at the robot.
