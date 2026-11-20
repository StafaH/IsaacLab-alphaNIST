# AlphaNIST Franka actuator identification motions

Generate 50 Panda command trajectories with no simulator or controller dependency.
The suite follows the 42 fitting / eight held-out split and excitation families in
the [SO-101 Anchor Lab dataset](https://huggingface.co/datasets/nvidia/Anchor-Lab/tree/main/data/so101_arm_50motion).
The trajectories use Panda joint names, axes and travel. The SO-101 dataset contains
recordings. These CSVs contain reference positions for making new recordings.

Set `PROFILE_GENERATOR` to the generator script location and `PROFILE_OUTPUT`
to a new export location before running the examples.

```bash
uv run --no-project --python 3.12 python "$PROFILE_GENERATOR" \
    --output "$PROFILE_OUTPUT" --hz 200
```

The export includes a JSON manifest and CSVs for the fitting and held-out splits. Each CSV contains
`time_s`, seven absolute arm joint positions in radians, and two absolute finger
positions in meters. Each run starts and finishes at the common reference pose,
with a one-second stationary segment at each end. At `--hz 200`, adjacent
samples are 5 ms apart. Use the actual controller timestamps when logging.
For the Panda hand, use the command interface's opening-width convention.
The simulated passive finger follows the driven finger, so the two equal
references represent twice one finger displacement in total opening width.

| Order | Runs | What to measure |
| --- | --- | --- |
| 1 | Seven `j*_slow_reversal` runs | Tracking at low speed and direction changes |
| 2 | Seven `j*_gravity_hold` and seven `j*_transient` runs | Quasi-static load, tracking offsets and settling |
| 3 | Seven `j*_multisine` and seven `j*_chirp` runs | Closed-loop gain and phase over the excited frequency range |
| 4 | Four `coupled_*` runs and `arm_multiaxis` | Tracking under simultaneous joint motion |
| 5 | Two unloaded gripper runs | Position and settling at different strokes |
| 6 | Eight held-out runs | Performance on unseen motions after fitting |

## First hardware capture

1. **Generate and preview.** Run the generator with a new output location.
   Select the `j1_slow_reversal` profile from the fitting split using the exported manifest. Only J1 receives a varying target. Run the
   [Newton replay command](#newton-motion-replays) with `--motion j1_slow_reversal`
   and check clearance for the actual bench, tool, and payload. The generator checks
   sampled joint travel, speed, and acceleration.
2. **Capture one motion.** Hardware execution requires a CSV player and synchronized logger in the lab’s
   Franka controller. Use the controller’s normal motion API to reach the first CSV pose and verify joint
   order and units. After a reduced-speed preview, start logging before playback. Interpolate targets
   against elapsed time and record the actual commands and all seven joints throughout both stationary
   segments. Save the recording on persistent storage with the motion name, repeat ID, profile, playback
   speed, and controller and payload settings.
3. **Check the first recording.** Plot the sent J1 target and measured J1 position on the same time axis.
   Look for both reversals and the return to the starting pose. Confirm the other six targets stayed fixed,
   the timestamps increase, and the log covers the profile duration at the recorded speed. Inspect gaps,
   contact flags, and faults before using the run. Once the capture works, repeat for the remaining
   profiles and keep the eight held-out runs separate for evaluation.

## Real-robot measurements

For each arm motion, capture the command sent by the controller and the measured
position and velocity of **all seven joints**, including the joints holding
still. Use the same logging setup for the 42 fitting and eight held-out runs.
Keep both one-second stationary segments. For a direct libfranka arm controller,
capture each callback (nominally 1 kHz) and write buffered samples outside the
real-time loop. The 200 Hz profile rate and 25 fps replay rate serve different
purposes. [Franka arm control callback](https://frankarobotics.github.io/libfranka/0.15.0/classfranka_1_1Robot.html)

| Needed for | What to record | Units and timing | How it is used |
| --- | --- | --- | --- |
| Every run | Motion name, fit/held-out split, repeat ID, exact command CSV or hash, joint names/order, robot and controller versions | Once per run | Match each hardware recording to its Newton replay and reproduce the input. |
| Timing and delay | Robot state timestamp (`RobotState.time`), actual callback period, timestamp or callback index of each outgoing command | Seconds, every state and command | Pair the state received with the command sent next. Preserve gaps and use a common monotonic clock or record the mapping between clocks. |
| Arm tracking | Seven absolute joint targets actually sent after host-side interpolation and limiting. In position mode also capture the robot-reported desired trajectory (`q_d`, `dq_d`) when available | rad, rad/s, every arm callback | Reconstruct the input and distinguish reference shaping from tracking lag. |
| Arm tracking | Seven measured joint positions `q` and velocities `dq` | rad, rad/s, every arm callback | Fit closed-loop response and delay. Check overshoot, settling, and movement of joints commanded to hold. |
| Torque, friction, or inertia fits | Seven measured link-side torques `tau_J`. In external torque control, also save the outgoing torque command. Capture `tau_J_d` when available and label its gravity convention | N·m, every arm callback | Compare effort and motion at reversals, holds, and coupled moves. Account for gravity and payload before forming a torque residual. |
| Interpreting arm dynamics | Control mode, gains, filters, rate/torque limits, gravity compensation, installed tool, payload mass, center of mass, and inertia with their frames | Once per configuration and on change; kg, m, kg·m² for load properties | Reproduce the controller and loading in Newton so their effects are accounted for in the fit. |
| Run quality | Contact/collision flags, controller faults or stops, dropped cycles, and saturation indicators exposed by the controller | Timestamped events or per callback | Identify the intervals that satisfy the intended free-space, uninterrupted motion. |
| Gripper tracking | Each issued move's full opening-width target, speed, issue/completion times and result; measured `GripperState.width` and its timestamp throughout each stroke | m, m/s; log every command and each available gripper state at its native rate | Fit opening and closing lag, speed and settling. The matching CSV width is the **sum of the two finger columns**. |
| Gripper force fit only | Calibrated force measurement and timestamp if force is being identified; separately log any commanded grasp force | N, each force sample or command | Standard gripper state exposes width and grasp status. Quantitative force fitting requires an instrumented force measurement. |
| Motor/transmission compliance fit only | Motor-side `theta` and `dtheta` alongside link-side `q`, `dq`, and `tau_J`, when exposed by the interface | rad, rad/s, N·m, same arm callback | Compare motor and link motion under load for a model that explicitly includes transmission compliance. |

The field names above follow libfranka 0.15.0. Its `tau_J_d` excludes gravity,
and `tau_ext_hat_filtered` estimates external joint torque. Keep those channels
distinct from the measured `tau_J`. The standard gripper move takes a width and
speed, so preserve the actual move events even when the source profile contains
more intermediate points. [Arm state](https://frankarobotics.github.io/libfranka/0.15.0/structfranka_1_1RobotState.html)
· [Gripper commands](https://frankarobotics.github.io/libfranka/0.15.0/classfranka_1_1Gripper.html)
· [Gripper state](https://frankarobotics.github.io/libfranka/0.15.0/structfranka_1_1GripperState.html)

Fit the arm that runs the same controller used during capture. Start with
position tracking and delay, then use torque data and coupled motion to evaluate
which friction and inertia terms are identifiable. Fit the gripper separately.
Compare the original and fitted models on the eight held-out runs using joint
position and velocity error, settling time, and torque error where available.
This suite defines the excitation and split. A fitting run requires the recorded
responses and a simulator or model adapter that applies the same references.

## Newton motion replays

With the Newton environment active and a display available, set `REPLAY_SCRIPT`
to the replay tool and `VIDEO_OUTPUT` to your chosen recording location.

```bash
uv run python "$REPLAY_SCRIPT" \
    --profiles-dir "$PROFILE_OUTPUT" --output "$VIDEO_OUTPUT" --visualizer newton_gl \
    presets=uniform_scene,realistic_lab_minimal
```

Use `--motion j1_chirp` to replay one profile. Each completed replay replaces
its matching MP4 at the selected output location. The runner samples the command at the
100 Hz physics ticks and records at 25 fps. The cyan and white markers show
commanded and simulated offsets from the starting command. The trace follows
the first active channel. Peak tracking error is the largest absolute error
over the active channels at the recorded frames. Arm values are in degrees.
Hand values are the sum of both finger positions in millimeters, shown as
opening-width offsets. Gripper-only clips use a close-up of the fingers.

## Additional Franka motions

Generate all 63 profiles with the optional SciPy dependency. Set `PROFILE_OUTPUT` to a new export location.

```bash
uv run --no-project --python 3.12 --with scipy python "$PROFILE_GENERATOR" \
    --output "$PROFILE_OUTPUT" --hz 200 --include-additional
```

| Experiment | Profiles and capture conditions |
| --- | --- |
| Matched J4 excitation across postures | Run `j4_slow_reversal_{tucked,reaching}` and `j4_chirp_{tucked,reaching}`. J2 sets the posture and the J4 command is identical within each pair. Repeat each condition twice. |
| Known payload comparison | Run the same `coupled_j2_j4` profile once with the empty hand and once with the known calibration payload. Save the load properties and configured payload with each recording. The reference CSV is shared by both captures. |
| Directional friction | Run `j1_friction_plateaus` through `j7_friction_plateaus`. Each takes one joint through a 0.24 rad span at 0.03, 0.08, and 0.16 rad/s in both directions. Use the overlapping constant-speed portion for torque comparisons at matched joint angles. |
| Held-out redundancy | Run `flange_path_j3_negative` and `flange_path_j3_positive` for validation. They follow the same timed 4 cm forward and 2 cm lateral flange translation and return, with fixed flange orientation and different elbow configurations. |

Use the first row of the selected CSV as the starting pose. The extended
manifest records that pose per profile. The flange paths use the checked-in
Panda URDF and verify matching sampled flange poses and at least 5 cm of elbow
separation. Review each added motion with the intended installation geometry
and payload.

## Calibrated Franka model

The `franka_s002_calibrated.json` preset contains per-joint torque bias, viscous
and smoothed Coulomb friction, and reflected armature for the SRL s002 arm.
The gripper starts its width ramp 240 ms after the bridge accepts a command
and moves at the recorded command speed.

Use `replay_franka_calibrated.py` in a CUDA-enabled Newton environment with USD
bindings and the MuJoCo Warp solver. The s002 validation ran on Newton
`1.9.0.dev0`. Set `CALIBRATED_REPLAY` to this replay entry point,
`FRANKA_ASSET_DIR` to the `FrankaEmika` asset directory from PR #28
(`2b538f2867`), and `TASKBOARD_USD` to the NIST taskboard USD with its
dependencies available. The replay loads the 176 g FMB D405 wrist assembly and
its collision geometry, the bench, the mounting mat, and the taskboard.
The arm uses the 1 kHz joint PD + Coriolis controller from capture PR #27
(`586d5eb2ea`), with the Desk Hand gravity compensation, torque limits, and
modeled low-pass filter used for the fit.
[Capture PR #27](https://github.com/ooctipus/IsaacLab-alphaNIST/pull/27) ·
[Wrist asset PR #28](https://github.com/ooctipus/IsaacLab-alphaNIST/pull/28)

```bash
uv run python "$CALIBRATED_REPLAY" --model calibrated \
    --asset-dir "$FRANKA_ASSET_DIR" --taskboard-usd "$TASKBOARD_USD" \
    --arm-recording "$JOINED_1KHZ_NPZ" --output "$ARM_REPLAY_NPZ"

uv run python "$CALIBRATED_REPLAY" --model calibrated \
    --asset-dir "$FRANKA_ASSET_DIR" --taskboard-usd "$TASKBOARD_USD" \
    --gripper-recording "$GRIPPER_RUN_DIR" --output "$GRIPPER_REPLAY_NPZ"
```

For the arm, pass the recording's `joined_1khz.npz`. For the gripper,
pass the run directory containing `moves.csv`. Its parent must contain
`bridge_log.csv`. Gripper comparison uses the nominal arm model at the
s002 gripper-test pose, matching the validation setup. Select `--model nominal`
for the baseline. The output NPZ contains the reference and simulated joint
positions and gripper width, the simulated torque channels, and the input tick
indices. The preset applies to this replay command. Factory task training and
the profile video tool use their existing actuator settings.

Across the s002 holdout, arm position RMSE fell from 0.1670° to 0.0885°
(47.0%) over seven arm recordings. Gripper width RMSE fell from 4.1387 mm to
1.1986 mm (71.0%) on the held-out gripper recording.
