# Franka sysid capture `2026-11-19_s002`: data format

One pass of the 47 arm profiles from `generate_franka_profiles.py --hz 200` (40 fitting, 7 held-out)
and the three gripper profiles, recorded on the SRL Franka Panda (libfranka 0.9.2).
The control law is in [`CONTROL_LAW.md`](CONTROL_LAW.md).

**Download:** [`franka_sysid_srl_2026-11-19_s002.tar`](https://drive.google.com/file/d/1jEMIZMYMp2ibgx2iBhoa-2XJqFELEFLx/view?usp=drive_link) (432 MB, Google Drive; shared with the AlphaNIST group)

**Task replay (policy-speed motion):** [`franka_task_replay_srl_2026-11-20.tar`](https://drive.google.com/file/d/1g0Rw_dbhDGuDI_HtZWwdy6GmWut-meG8/view?usp=drive_link) (55 MB): AlphaNIST policy targets replayed open loop at 0.1–1.0× action scale. See [`task_replay/README.md`](task_replay/README.md).

## Layout

```
arm/<profile>_r0/
  joined_1khz.npz      every controller step of the streamed skill (below)
  summary.json         tracking, timing, skipped targets, faults
  tracking.png         target vs measured for the active joints, sent torques
  player/sent.csv      every target published: msg_id, t_rel, t_wall_send, q_cmd_0..6
  player/state.csv     100 Hz ROS robot state seen by the player (monitoring copy)
  player/run.json      profile name, split, CSV sha256, gains, outcome
  capture.json         Thor log files and byte ranges the run was cut from
  thor/extract.json    row counts and the configured end-effector parameters
arm/<profile>_r0_prefinger/   j1–j4 slow reversals captured before the fingertips were refitted
gripper/
  bridge_log.csv       gripper_bridge events and every Hand state reading
  <profile>_r0/moves.csv, run.json
wrist_hardware/        FMB mount STEP, Intel D405 mesh, both D405 factory calibrations
suite_log.jsonl, suite_console.log
```

## `joined_1khz.npz`

Rows are 1 kHz controller steps from the start of the dynamic impedance skill, paired by
`robot_time` between franka-interface's state log and the capture patch's command log. Joint order is
`panda_joint1` … `panda_joint7`. SI units throughout.

| Key | Shape | Meaning |
|---|---|---|
| `t` | (N,) | s since the first joined row |
| `robot_time` | (N,) | `RobotState.time` (s, 1 ms resolution) |
| `msg_id` | (N,) | streamed target in use (`sent.csv` row); −1 before the first message |
| `q_target` | (N, 7) | target the PD law used this step: **replay this** |
| `tau_pd` | (N, 7) | PD + Coriolis output before the skill clamp |
| `tau_sent` | (N, 7) | torque handed to libfranka (after clamp and rate limit) |
| `q`, `dq` | (N, 7) | measured link position and velocity |
| `q_d` | (N, 7) | robot's echo of the desired position (in torque mode it equals the state; not the target) |
| `tau_J`, `dtau_J` | (N, 7) | measured link-side torque and its derivative |
| `tau_J_d` | (N, 7) | commanded torque as received by the robot (after libfranka filtering; excludes gravity) |
| `theta`, `dtheta` | (N, 7) | motor-side position and velocity |
| `tau_ext_hat_filtered` | (N, 7) | Franka's external torque estimate |
| `joint_contact`, `joint_collision` | (N, 7) | contact/collision flags (all zero in this capture) |
| `current_errors`, `last_motion_errors` | (N, 37) | libfranka error flags (all zero) |
| `control_command_success_rate` | (N,) | libfranka packet success rate (0 on the first row only) |

## Capture notes

- **Payload.** The FMB D405 wrist mount (0.176 kg) was fitted for every run and is not
  gravity-compensated. The Desk end effector is the 0.73 kg Hand. See `CONTROL_LAW.md` for the
  centre of mass and inertia.
- **Fingertips.** The custom fingertips were refitted after `j1`–`j4_slow_reversal`. Those four were
  recaptured afterwards and the originals kept as `_prefinger`; every other run has the fingertips on.
- **Skipped targets.** Some 200 Hz targets were superseded before a controller step read them: 0–5 %
  per run, never more than 10 in a row. Their largest effect on the target in use was 4.3 mrad. Skips
  grow when the control PC is loaded. The applied target is in `q_target`.
- **Control gaps.** 30–40 steps per run are 2–3 ms apart. They are kept, not interpolated.
- **Start.** About 0.3 s of `msg_id = −1` rows hold the starting pose before the first message.
- **J6 creep.** Joints holding still settle 1–2 mrad off target. J6 also drifts slowly
  (about 0.4 mrad over 18 s). Hanging camera cables are a likely contributor.
- **One aborted attempt** (`j2_chirp`, from a franka-interface crash since fixed in the patch) and one
  interrupted `j5_slow_reversal` are excluded. Both profiles were captured cleanly afterwards.
- **Not recorded:** an external force reference (gripper force is commanded only), and ROS-side clock
  offsets. The arm data needs no cross-machine clock; the policy PC and control PC agreed within 0.3 ms.

## Gripper data

`bridge_log.csv` columns: `t_steady, t_wall, event, seq, a, b, c, text`.

| `event` | `a`, `b`, `c` |
|---|---|
| `accept`, `start` | command kind (0 open, 1 close, 2 move), width (m), speed (m/s) |
| `done` | success (1/0); `text` holds the libfranka error, if any |
| `stop_sent`, `stop_done` | `stop_done` a = success |
| `state` | width (m), Hand clock (s), `is_grasped` |

Each `moves.csv` lists what the profile requested: one `move(width, speed)` per ramp in the CSV, sent at
the ramp start with `speed = |Δwidth| / ramp time`. The CSV opening width is the sum of the two finger
columns. Measured on this capture: all 12 moves succeeded, 249–393 ms from command to motion, and the
final width was within 0.4 mm of the target.
