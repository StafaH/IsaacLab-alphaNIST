# PD gain tuning (step tests)

`make_step_profiles.py` writes one profile per joint (`profiles/step_jN.csv`, regenerate; not committed): HOME, then
that joint's target steps +0.03, 0, −0.03, 0 rad (1.5 s each), twice. Run each with the gains under test:

```bash
python3 pd/make_step_profiles.py pd/profiles
python3 run_profile.py --profiles-dir pd --profile profiles/step_j5 --session pd_<date> --repeat 0 \
    --goto-start --via-home --step-test --k-gains 600,600,600,600,250,150,50 --d-gains 50,50,50,50,8,25,15
python3 pd/analyze_steps.py $SYSID_DATA/pd_<date>/step_j5_r0
```

`player.py --step-test` allows target jumps up to 0.06 rad on one joint. `--k-gains`/`--d-gains` must stay within
0.25–2× (K) and 0.25–3× (D) of the default gains. `analyze_steps.py` reports overshoot, rise and settling time,
steady-state error, peak speed and ringing. It also fits each joint's effective inertia, Coulomb friction and delay
through the controller's real torque path (clamp, 1000 N·m/s rate limit, 100 Hz filter), so other gains can be
simulated before trying them.

## 2026-11-30 results

Baseline at the default gains:

| Joint | K / D | Rise | Inertia (kg·m²) | Damping ratio |
|---|---|---|---|---|
| J1–J4 | 600 / 50 | 150–175 ms | 0.9–3.2 | 0.6–1.1 |
| J5 | 250 / 30 | 565 ms | 0.03 | 5.4 |
| J6 | 150 / 25 | 948 ms | 0.04 | 4.9 |
| J7 | 50 / 15 | never reaches 90 % | 0.03 | 6.5 |

- **The wrist joints are about 5× overdamped.**
- **J5's 8 Hz oscillation in task replays only happens at its 12 N·m torque limit:** about 20 mrad of 8 Hz motion within 200 ms of saturation, against 0.2–0.7 mrad elsewhere. Damping on absolute velocity costs D·v of torque (30 × 1.7 rad/s = 51 N·m), so at D = 30 J5 can't follow policy-speed motion without saturating.

Wrist damping sweep, with no overshoot and no ringing at any setting:

| Joint | K / D | Rise | Steady-state error |
|---|---|---|---|
| J5 | 250 / 18, 12, 8 | 288, 144, 55 ms | 2.6, 2.5, 1.9 mrad |
| J6 | 150 / 15, 10, 7 | 649, 424, 163 ms | about 3 mrad |
| J7 | 100 / 9, 6 | 516, 291 ms | about 3.9 mrad |

The remaining 2–4 mrad steady-state error is stiction. It needs more K or friction compensation, not less D.

## Large-motion check (smooth profiles, 2026-11-30)

Elena's wrist profiles (≤ 0.65 rad/s) rerun with J5 250/8, J6 150/7, J7 100/6, compared with Ireti's 11/22 run at the default gains:

| Profile | Joint | Tracking RMSE (mrad) | Peak speed (rad/s) |
|---|---|---|---|
| j5_gear_reversal_long | J5 | 24.2 → 8.4 | 0.82 → 0.54 (profile peak 0.52) |
| j6_task_range_linear_chirp | J6 | 36.9 → 14.1 | 0.45 → 0.45 |
| j7_task_range_linear_chirp | J7 | 67.0 → 16.7 | 0.44 → 0.45 |

The old 0.82 rad/s J5 peak on a 0.52 rad/s profile was overshoot; at the new gains J5 follows the profile. The
remaining error is mostly the lag built into this law (D/K seconds times speed). The J5 bursts are too small to
compare (RMSE 0.3–0.5 mrad either way).

## Speed cap

`../franka_interface/franka-interface-velocity-cap.patch` (on top of the robot-extras patch) adds an optional
`velocity_cap` line to `robot_extras.conf`. The joint impedance law becomes
`tau = D (clip((K/D)(q_d - q), ±cap) - dq)`, which equals `K (q_d - q) - D dq` whenever the requested speed is under
the cap. Proposed cap: 1.75 rad/s on J1–J4 and 2.1 rad/s on J5–J7, 0.8× the Franka limits. Not deployed yet. The same
law has to go into the sim actuator before policies are trained with it.

## Speed-cap task replay (2026-11-30)

Cap enabled on Thor: `velocity_cap 1.75 1.75 1.75 1.75 2.1 2.1 2.1` (0.8× the limits). Gear rollout
(`task_gear_mesh_small_env016`), new wrist gains plus the cap, compared with the 11/20 default-gain runs. Peak joint speed as a fraction
of the Franka limit:

| Scale | Run | J1 | J2 | J3 | J4 | J5 | J6 | J7 | J5 torque-saturated | J5 8 Hz peak |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.2× | 11/20 | 0.76 | 0.76 | 0.59 | 0.70 | **1.12** | 0.62 | 0.50 | 3.2 % | 39.6 mrad |
| 0.2× | cap | 0.77 | 0.77 | 0.61 | 0.68 | 0.53 | 0.68 | 0.66 | 0 % | 2.6 mrad |
| 0.5× | 11/20 | 0.87 | 0.77 | 0.70 | 0.72 | **1.04** | 0.64 | 0.54 | 2.4 % | 39.3 mrad |
| 0.5× | cap | 0.80 | 0.78 | 0.62 | 0.70 | 0.77 | 0.70 | 0.79 | 0 % | 7.6 mrad |
| 1× | 11/20 | tripped (FrankaArmCommException) | | | | | | | | |
| 1× | cap | **1.00** | **0.98** | 0.80 | 0.82 | 0.81 | 0.84 | 0.83 | 0 % | 27.7 mrad |

- **1× now completes with no reflex.** But J1 and J2 overshoot the cap to about the limit, above the cap for about 90 ms. J1's braking torque ramps at the 1000 N·m/s rate limit (2 → 28 N·m over 100 ms), so the overspeed most likely couples in from the other joints and the brake can't react faster.
- **Margin needs work:** a lower J1–J4 cap is needed for real margin at 1×.
- **Stale error flags:** `last_motion_errors` flags 14/15 (motion-generator discontinuities) are stale. They're identical in every run today.

### Lower cap vs faster torque slew

- **A 0.7× cap barely helped at 1×:** J1 went from 1.00 to 0.97× the limit, and J3 rose from 0.80 to 0.87×. The joints overshoot because
  the sent torque can only change by about 386 N·m/s. libfranka's 100 Hz low-pass and the 1000 N·m/s rate limit both act against the last
  commanded torque, so a 30–70 N·m brake takes about 80 ms to arrive while the other joints' accelerations push the joint past its cap.
- **Turning the filter off** (`cutoff_frequency 1000`, `../franka_interface/franka-interface-cutoff-frequency.patch`) lets the torque
  slew at 1000 N·m/s. Above 30 Hz, torque noise on J1–J4 goes up about 1.5× (0.48 → 0.73 N·m), but joint vibration barely changes.

With the cap at 0.8× and the filter off (peak speed as a fraction of the limit):

| Rollout | J1 | J2 | J3 | J4 | J5 | J6 | J7 | Torque-saturated | J5 8 Hz peak |
|---|---|---|---|---|---|---|---|---|---|
| gear 1×, filter on | 1.00 | 0.98 | 0.80 | 0.82 | 0.81 | 0.84 | 0.83 | 0 % | 27.7 mrad |
| gear 1×, filter off | 0.83 | 0.79 | 0.63 | 0.77 | 0.78 | 0.84 | 0.82 | ≤ 0.2 % (J5, J6) | 10.6 mrad |
| rj45 1×, filter off | 0.94 | 0.94 | 0.62 | 0.82 | 0.78 | 0.82 | 0.83 | ≤ 0.5 % (J5–J7) | 8.5 mrad |
| rj45 0.5×, 11/20 defaults | 0.85 | 0.79 | 0.53 | 0.56 | **1.21** | 0.44 | 0.78 | 3 % (J5) | 40.2 mrad |

- **Both rollouts now complete at 1× with no reflex.** The margin on J1/J2 is 6–17 %.
- **Most rollouts can't be tested open-loop:** of the 12 1× rollouts, only gear and rj45 keep their targets inside the walls and the
  fingertip at least 5 cm above the table. The others command targets past the virtual walls (up to 100 mm).
- **Sim gap:** the training sim (implicit PD at 100 Hz) applies torque instantly, so it models neither the torque slew limit nor this
  filter. Elena's replay kernel does.
