# Real Franka capture for the sysid motion suite

Tools that played the [motion suite](../README.md) on a Franka Panda and recorded the controller at
1 kHz. They also contain the gripper bridge used for the gripper profiles and for policies.

- [`CONTROL_LAW.md`](CONTROL_LAW.md) — exact arm and gripper control law during capture; what a
  simulator replay must reproduce, including payload
- [`DATA.md`](DATA.md) — format of the `2026-11-19_s002` capture and its download link
- [`captures/s002_summary.csv`](captures/s002_summary.csv) — per-run tracking, timing and quality

## Setup

| Machine | Runs |
|---|---|
| Control PC (realtime kernel, FCI) | franka-interface with `--log 1` and the [capture patch](franka_interface/franka-interface-sysid-logging.patch); ROS master; `gripper_bridge` |
| Policy PC | frankapy container (ROS Noetic); `player.py` inside it; orchestration on the host |

The patch logs the target, PD torque and sent torque of every 1 kHz impedance step with the streamed
message id, raises the impedance skill's torque clamp to Franka's limits, writes the state log with
millisecond `robot_time`, and fixes a shared-memory race that aborted franka-interface under 200 Hz
streaming. Apply it from the franka-interface repository root with
`git apply --directory=franka-interface franka-interface-sysid-logging.patch` and rebuild.

Installation-specific values are environment variables read by `run_profile.py` (`SYSID_CONTROL_PC`,
`SYSID_CONTROL_PC_LOGS`, `SYSID_CONTAINER`, `SYSID_ROS_MASTER_URI`, `SYSID_ROS_IP`, `SYSID_PROFILES`,
`SYSID_DATA`); defaults describe the SRL bench.

## Capture

```bash
python generate_franka_profiles.py --output "$SYSID_PROFILES" --hz 200      # ../generate_franka_profiles.py
python run_profile.py --profile fit/j7_slow_reversal --session s001 --goto-start   # one run, check it first
python run_suite.py --session s002 --repeats 1                                      # all 47 arm profiles
./gripper_session.sh s002 1                                                        # three gripper profiles
```

Every run starts and ends at the suite's HOME pose. `run_suite.py` follows the README order, resumes
where it stopped, and stops at the first run with contact, collision, a robot error, a player abort,
or skipped targets that shifted the applied target by more than 15 mrad. Someone must hold the
e-stop throughout.

Per run, `run_profile.py` records the control PC log offsets, streams the profile through frankapy's
dynamic joint-impedance skill (`player.py`), cuts the run out of the 1 kHz logs on the control PC
(`thor_extract.py`), and joins it with the sent targets (`join_run.py` → `joined_1khz.npz`,
`summary.json`, `tracking.png`).

## Payload and torque-bias compensation

[`payload/`](payload/README.md) measures and compensates the torque the Franka firmware's gravity model misses (wrist
camera mount, cables, constant joint offsets): a static-pose profile, the fit, a franka-interface patch that applies it
through `setLoad` plus a per-joint torque feed-forward, and the fitted conf.

## Policy-speed profiles

[`POLICY_SPEED_CAPTURE.md`](POLICY_SPEED_CAPTURE.md) is the operator guide for capturing
[`../policy_speed_motions`](../policy_speed_motions/README.md) with `run_policy_speed_session.py`: it does a
read-only preflight (`preflight_state.py`, `walls.py`), then runs every profile HOME → start → stream → HOME
(`run_profile.py --via-home`), resumes, and stops at the first problem. `thor_restart.sh` restarts the control-PC
software after a stop.

## Task replay

`task_replay/` replays AlphaNIST policy motion open loop: log the sim targets (`rollout_log.py`), scale the
policy action and lift the path (`make_profiles.py`), then stream with `run_profile.py --task-replay`, which
drops the speed limit and tracking-error abort. See [`task_replay/README.md`](task_replay/README.md) for the
data, faults and training notes.

## Gripper bridge

`gripper_bridge/` owns the Hand's libfranka connection, so `franka_gripper_node` must be stopped while
it runs. Build it inside the franka-interface image with `gripper_bridge/build.sh`.
`gripper_bridge/bridge_test.py` exercises acceptance, preemption and rate limiting. The control law
and the measurements behind it are in [`CONTROL_LAW.md`](CONTROL_LAW.md#gripper).
