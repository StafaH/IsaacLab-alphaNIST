# Payload and torque-bias compensation

The Franka firmware compensates gravity only for the end effector configured in Desk: the Hand, 0.73 kg. With the
arm at rest, franka-interface's PD term holds whatever the firmware model misses, so the arm settles a few mrad
off its target. On this robot that is about 1 N·m on J2, J4 and J6, which leaves J6 4–8 mrad off. Simulation
(Newton with `gravcomp=1`) compensates everything, so this is a sim-to-real gap.

The missing torque has two parts:
- **A pose-dependent part:** the wrist camera mount and the USB cables strapped to link 7.
- **A nearly constant part:** about 0.8 N·m on J6 between q6 = 1.4 and 3.4 rad, where a gravity torque would
  change a lot. Elena's s002 fit found the same thing as a J6 `torque_bias` of 0.92 N·m.

## Pieces

| File | What it does |
|---|---|
| `fit_payload.py` | Averages the robot's `tau_ext_hat_filtered` over every still segment of the given runs. Fits a point load (mass and CoM in the flange frame) plus a constant torque per joint. Writes `robot_extras.conf`. |
| `make_static_poses.py` | Writes `profiles/payload_static_poses.csv`: 20 poses spread over J4–J7, each held for 3 s after approaching from above and from below. This averages out stiction. Takes about 6 min, ≤ 0.3 rad/s, at least 54 mm from the walls. |
| `../franka_interface/franka-interface-robot-extras.patch` | franka-interface reads `/root/franka-interface/robot_extras.conf` at startup (or `$FRANKA_EXTRAS_CONF`). It calls `setLoad` for the load, and adds `torque_bias` to every joint-impedance command. With no file, nothing changes. Implausible values (more than 1 kg, more than 0.3 m, more than 2 N·m) stop it from starting. |
| `holds_from_player.py` | Per-pose holding torque `K·(pose − q)` from the player's 100 Hz ROS state, averaging the approaches from above and below. If the torque-sensor estimate `tau_ext_hat_filtered` is in `state.csv`, it is extracted too, as an independent check. Works without franka-interface's 1 kHz log. |
| **`robot_extras_2026-11-30_baseline.conf`** | **The conf to deploy.** Fitted from `payload_20261130_before` (20 poses). Effective load 0.472 kg at (−16, 14, −57) mm, torque bias −0.57, +1.06, −0.51, −0.93, −0.13, +0.61, +0.06 N·m. On a second run it cuts the unexplained torque 3–7× on J1–J4 and J6, and the fit from the torque sensors agrees to within about 0.05 kg and 0.1 N·m. |
| `robot_extras_2026-11-30_from_existing.conf` | The fit from the 11/19 and 11/22 captures (41 still poses): an effective load of 0.33 kg at (−7, −69, −136) mm, mostly the cables. The J6 bias is 0.81 N·m. Residual 0.13–0.25 N·m per joint, against 0.2–1.3 before. |

## Procedure (on the robot)

The profile CSV (8 MB) isn't committed. Regenerate it first; the seed is fixed, so it matches `profiles/payload_static_poses.json`:

```bash
python3 payload/make_static_poses.py payload/profiles
```

1. **Baseline (optional):** run the static poses with the current software and fit. This checks the existing-data fit.

   ```bash
   python3 run_profile.py --profiles-dir payload --profile profiles/payload_static_poses \
       --session payload_<date>_before --goto-start --via-home
   python3 payload/holds_from_player.py $SYSID_DATA/payload_<date>_before/payload_static_poses_r0 payload/profiles/payload_static_poses.json
   # then fit the holds (see fit() in fit_payload.py); with a 1 kHz log, fit_payload.py works on the runs directly
   ```

2. **Deploy:** the franka-interface container runs with `--rm`, and `/root/franka-interface` is not bind-mounted, so an in-container build or conf would be lost at the next restart.
   - Apply the patch on top of the sysid logging patch and rebuild the `franka-interface:test` image. Keep the old image tagged for rollback.
   - Put the conf in the host directory that is mounted at `/root/franka_real_robot`.
   - Start the container with `-e FRANKA_EXTRAS_CONF=/root/franka_real_robot/robot_extras.conf`, ideally with franka-interface's `--log 1`.

   Pane 1 then prints a `robot_extras:` line, and the ROS robot state reports `m_load` ≈ 0.47 kg.
3. **Verify:** rerun the static poses as `payload_<date>_after`, and run `fit_payload.py` on them. Expect:
   - the rest torque to be below 0.3 N·m on every joint;
   - the fitted load and bias to be near zero.
4. **Simulation:** with this on, the real robot matches full gravity compensation. Drop `torque_bias` from the
   calibrated sim model, and refit the s002 friction parameters only on captures made with the patch.

To turn it off, remove the conf file and restart franka-interface.

## Validation (2026-11-30)

Deployed on Thor as the `franka-interface:test` image (rollback: `franka-interface:pre-gravcomp`), with
`robot_extras_2026-11-30_baseline.conf` at `~/nv_srl_tutorials/franka_real_robot/robot_extras.conf`. The firmware
reports `m_load` 0.4723 kg and `m_total` 1.2023 kg. The same profile was rerun as `payload_20261130_after`.

RMS holding torque over 19 poses (pose 19 left out; see below):

| | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
|---|---|---|---|---|---|---|---|
| Before (N·m) | 0.60 | 1.16 | 0.57 | 0.93 | 0.27 | 0.80 | 0.21 |
| After (N·m) | 0.13 | 0.18 | 0.11 | 0.14 | 0.20 | 0.16 | 0.24 |
| Steady error before → after (mrad) | 1.0 → 0.2 | 1.9 → 0.3 | 1.0 → 0.2 | 1.6 → 0.2 | 1.1 → 0.8 | 5.3 → 1.1 | 4.3 → 4.8 |

- **The drop matches the prediction:** the measured drop per joint matches what the model said the patch would supply, to within 0.03–0.10 N·m.
- **Nothing systematic is left:** a refit on the after-data gives m = −0.006 kg and every b within ±0.1 N·m.
- **The torque sensors confirm the constants:** after deployment `tau_ext_hat_filtered` reads about b on each joint. The firmware still counts those torques as external because they sit in our controller rather than its model, but it measures them.
- **J7 outlier at pose 19** (J6 = 2.52, J7 = 1.48 rad): +2.3 N·m, confirmed by the torque sensors. It was +0.74 at the same pose before deployment, and our model adds only about 0.1 N·m there. This is most likely the USB cables binding at that wrist rotation, so re-route or loosen them. Elsewhere J7's 4–5 mrad comes from its low gain (K = 50).
