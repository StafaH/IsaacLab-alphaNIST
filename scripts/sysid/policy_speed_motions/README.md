# Franka open-loop task diagnostics

The eight task-derived 200 Hz joint-target CSVs come from the archived 0.2× open-loop runs for D-sub, gear mesh, rod insertion and RJ45. Each file preserves the seven-joint command sequence, including the approach and settling portions, with a fixed 60 mm hand opening. The source profiles were lifted 5 cm for the board-free task replay.

| Variant | Command change | Use |
|---|---|---|
| `recorded_timing` | Keep every archived target timestamp and multiply all seven joint excursions from the start by one factor. The factor caps discrete commanded speed at 0.50 rad/s and excursion at half the source. | Compare coupled response at the original timing. Run this variant first. |
| `slower_path` | Stretch time by 3×, increase excursion up to the 0.50 rad/s command-speed cap and half the source, and linearly interpolate the archived commands onto the 200 Hz grid. | Exercise more of the path where the recorded-timing variant required extra attenuation. |

D-sub, gear and rod insertion are in `fit/`. Reserve both RJ45 files under `heldout/` for validation. The nut-threading profile is excluded because the source recording stopped at a workspace wall. The manifest records each source filename and SHA-256, excursion and time multipliers, start and end poses, duration, peak commanded speed and output checksum.

Seven isolated diagnostics supplement the task-derived profiles. Four J5 bursts cover 8 and 12 Hz at the gear and RJ45 start postures, with a target-speed amplitude of 0.032 rad/s. Three J1/J3/J5 reversals use ±0.18 rad excursions, reaching 0.519 rad/s commanded. These runs probe frequency response and braking. The coordinated task validation uses the held-out RJ45 trajectories.

## Task-range linear chirps

The seven `fit/j*_task_range_linear_chirp.csv` files sweep one joint at a time. J1 and J3–J7 span the 5th to 95th percentile of the **measured joint position** in the widest of the completed 0.2× D-sub, gear and rod replays for that joint. The other joints hold a workspace-constrained posture derived from the recording. J2 begins at its upper joint-angle endpoint, which puts the hand at the low end of its path. The hand stays at 60 mm. The manifest identifies the exact source capture and anchor sample. These ranges come from the board-free hardware logs. The video provided qualitative context for the task motion.

| Joint | Hardware reference | Peak-to-peak excursion (rad) | Linear sweep (Hz) | Total time (s) |
|---|---|---:|---:|---:|
| J1 | D-sub | 1.303 | 0.027–0.110 | 60.22 |
| J2 | Rod insertion | 0.624 | 0.057–0.229 | 29.90 |
| J3 | D-sub | 0.648 | 0.055–0.221 | 30.95 |
| J4 | Rod insertion | 0.971 | 0.037–0.148 | 45.38 |
| J5 | Gear mesh | 0.498 | 0.072–0.287 | 24.27 |
| J6 | Rod insertion | 1.241 | 0.029–0.115 | 57.43 |
| J7 | Rod insertion | 1.937 | 0.018–0.074 | 88.56 |

Each sweep spans four cycles with a one-second hold at each end. J2 starts and ends at a cosine maximum with zero target velocity. The other six use half-cycle fades. J2 uses half of the measured 1.249 rad excursion and twice the original sweep frequencies. It sweeps between +0.011 and +0.635 rad with a 0.437 rad/s peak command speed. The end frequency is set by the joint excursion and a nominal 0.45 rad/s speed budget. The maximum sampled target speed across the seven chirps is below 0.50 rad/s. All seven pass the standard player dry-run at 200 Hz. Workspace and fixture clearance need to be checked before hardware capture because moving one joint at a time can take the hand off the archived path.

The 8 Hz and 12 Hz J5 bursts use small position commands to probe high-frequency response. At 8 Hz the nominal position amplitude is 0.000637 rad (0.0365°). The Newton replay marker gives an approximate 8 Hz response amplitude of 0.006° at the gear posture. Compare command and response gain and phase at the drive frequency using the 1 kHz log and check the response against a stationary hold. Use the task-range J5 chirp for large excursions.

### Workspace checks for the seven chirps

The deployment termination handler checks joint frames J2 through J7 and the flange in Franka base coordinates. Its six planes are X = −0.46 and +0.75 m, Y = ±0.47 m, and Z = −0.015 and +1.25 m. The corresponding frame clearance thresholds in J2-to-flange order are 110, 110, 80, 80, 70, 70 and 100 mm. The reported wall margin is the distance inside the closest plane after subtracting the frame threshold. The commanded trajectories were checked at 200 Hz and the Newton joint response at 100 Hz. [Deployment header](https://gitlab-master.nvidia.com/iakinola/franka-interface/-/blob/master/franka-interface/include/franka-interface/termination_handler/termination_handler.h) · [Capture MR](https://github.com/ooctipus/IsaacLab-alphaNIST/pull/27)

The replay scene includes hand and finger collision shapes and omits arm-link collision shapes. The self-gap check uses the MuJoCo Menagerie Panda arm and hand, its configured collision pairs, and a 25 mm contact detection margin. Heights use the lower of the two fingertip points relative to the base plane. These checks cover the streamed sweep. The installed wrist accessories, physical fixtures and move to the first sample need separate clearance checks.

| Joint | Start tip height (cm) | Lowest simulated tip (cm) | Smallest simulated wall margin (mm) | Smallest simulated self-gap (mm) |
|---|---:|---:|---:|---:|
| J1 | 32.2 | 32.2 | 11.9 | 21.8 |
| J2 | 23.2 | 23.0 | 12.0 | 22.9 |
| J3 | 27.6 | 27.2 | 67.9 | 24.4 |
| J4 | 53.2 | 27.2 | 104.5 | 21.8 |
| J5 | 30.2 | 29.9 | 86.1 | 24.8 |
| J6 | 35.5 | 27.2 | 12.0 | 21.8 |
| J7 | 27.3 | 27.2 | 102.0 | 23.6 |

The J2 replay fingertip stays at least 24.3 cm vertically above the tabletop and 22.1 cm above the NIST board top in this scene. The J2 start lies at the low end of its path.

## Hardware capture

Use the lifted profiles first to measure joint response with clear space. To validate near-table operation, collect a separate contact-free repeat at the actual task height after checking both fingertips, the wrist mount and camera housings over the full path, including the start and reset. Joint-excursion scaling can change fingertip clearance. A vertical offset should be defined in the calibrated table frame and applied through pose-constrained inverse kinematics.

From the repository root on the configured capture workstation, start with the gear timing profile.

```bash
python3 scripts/sysid/franka_real/run_profile.py \
  --profiles-dir scripts/sysid/policy_speed_motions \
  --profile fit/gear_mesh_small_env016_recorded_timing \
  --session open_loop_task_001 --repeat 0
```

Use the manifest file path without its CSV extension and repeat IDs 0, 1 and 2. Start at the file's first pose using the lab's checked procedure. Each command finishes at its manifest end pose. Use the lab's reset procedure before repeating. Run in the matching board-free setup with the standard workspace, tracking and stale-state checks enabled.

Record the applied target, all seven link and motor velocities, sent and filtered torques, measured link torque and stop flags. Compare the measured onset waveform and full-run peaks separately. The variants passed the standard player dry-run. Measured speed, clearance and observability of the original jitter are still to be checked on hardware.
