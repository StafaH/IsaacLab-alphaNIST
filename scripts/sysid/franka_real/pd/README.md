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
