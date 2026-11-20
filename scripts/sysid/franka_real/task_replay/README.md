# Franka task replay: AlphaNIST policy motion on the real robot

**Data:** `franka_task_replay_srl_2026-11-20.tar` (55 MB): https://drive.google.com/file/d/1g0Rw_dbhDGuDI_HtZWwdy6GmWut-meG8/view?usp=drive_link

Companion to the s002 sysid capture (`franka_sysid_srl_2026-11-19_s002`). Same robot, same wrist mount, same
controller and logging; see `../CONTROL_LAW.md` (K = [600,600,600,600,250,150,50],
D = [50,50,50,50,30,25,15], 87/12 N·m clamp, 1000 N·m/s rate limit, 0.73 kg Hand compensated, 0.176 kg wrist mount not).

The s002 profiles are slow (max 0.37 rad/s). The task is not: in sim the AlphaNIST policy moves at 1.5–2 rad/s
(p99) with 20–50 rad/s² accelerations. This set is real data in that regime.

## How it was made
1. **Sim rollout.** `model_27000.pt`, `IsaacContrib-Factory-Variant-Franka`, Newton, seed 7, 64 episodes (52 success).
   The arm action is relative: every 10 ms physics step the sim target is `q(t) + scale * a` (scale 0.02 rad for j1–6,
   0.2 rad for j7; actions are **not** clipped to ±1 in sim). `rollout_log.py` logs that absolute target and q at
   every physics step (`sim/*.npz`).
2. **Profile.** `make_profiles.py`:
   - `target = q_sim + s * (target_sim - q_sim)`, where `s` is the action scale (0.1, 0.2, 0.5 or 1.0)
   - lifted 5 cm in base z (orientation kept, damped least squares): the NIST board was removed, so nothing
     stops the open-loop target
   - clipped to joint limits − 0.05 rad
   - each 100 Hz target held for two 200 Hz samples, plus a 1 s hold at the start and end
3. **Real.** Streamed open loop at 200 Hz with `../player.py --task-replay` (no speed limit, no tracking-error abort),
   logged at 1 kHz. The gripper is held at 6 cm and not replayed.

**For fitting, replay `q_target` from `runs/*/joined_1khz.npz` (or `runs/*/profile.csv`), not `sim/*.npz`.** The
scaled, lifted command is what the real robot received; replay the same command in sim and compare.

## What's in the download
- `summary.csv`: one row per run: scale, task, status, streamed vs planned duration, peak |dq| per joint, peak as
  % of the Franka velocity limit, max target error.
- `runs/s<scale>_<task>_<episode>_r<n>/`: same layout as s002 (`joined_1khz.npz`, `player/`, `thor/extract.json`,
  `tracking.png`) plus the exact `profile.csv` streamed.
- `profiles/s<scale>/`: the profiles used. `sim/`: the source sim episodes and a summary of all 64.
- `tools/`: copies of `rollout_log.py`, `make_profiles.py`, `player.py` and `run_profile.py` as used.

14 runs across 5 tasks (gear_mesh_small, rj45, rod_insert_12mm, dsub, nut_thread_m12). The scale sweep is on
gear_mesh_small (0.1, 0.2, 0.5, 1.0), with 2–3 repeats at 0.1 and 0.2.

## Faults and stops (kept, labelled in `summary.csv`)
- **1.0× gear_mesh_small: `joint_velocity_violation` at 1.47 s.** j1 reached 3.21 rad/s (limit 2.175). In sim the same
  targets peaked at 1.67 rad/s on j1.
- **0.5× rod_insert_12mm: `joint_velocity_violation` at 1.81 s,** j3 at 3.02 rad/s.
- **0.2× nut_thread_m12: stopped at 1.74 s by franka-interface's virtual-wall check** (link 7 near the side wall at
  y = −0.46 m). Not a robot fault; the data up to the stop is clean.
- The firmware let j5 run to 2.70–3.16 rad/s (104–121% of the 2.61 nominal) without tripping.
- Other selected episodes (nut_m8, peg ×2, usba, bnc, dsub012, rod16) were not run: their paths cross frankapy's
  side walls at y = ±0.46 m.

## Observations
- **The real arm moves faster than sim for the same command.** At 0.1× on gear_mesh_small, real j5 peaked at
  2.42 rad/s against 1.42 in sim (at 1.0×); at 1.0× real j1 hit 3.21 against 1.67. Likely candidates on the sim side:
  armature 0.6057 (j1–2) / 0.4625 (j3–4) / 0.2055 (j5–7), and the sim's `actuator_velocity_limit` of 2.175/2.61, which
  caps velocity where the real robot faults instead.
- Real repeats are consistent (gear_mesh_small 0.1×: peak |dq| within 0.06 rad/s across r0/r1).

## Notes for training (sim2real safety)
- **Workspace.** Sim reset and policy motion swing the elbow outside the real robot's safe workspace: 9 of 12 selected
  episodes cross frankapy's side walls (y = ±0.46 m), and some starts sit at joint limits. Future training should define
  a workspace box matching the real cell (reuse frankapy's virtual walls or retune them to the cell), keep resets
  inside it, and penalize leaving it heavily.
- **Velocity.** Penalize or cap joint velocity below the real reflex limits (2.175 rad/s j1–4, 2.61 rad/s j5–7)
  rather than relying on the sim actuator velocity cap.
- **Actions.** Sim does not clip actions to ±1, and re-bases the relative target on q every 10 ms physics step. A real
  deployment computes `q + scale * a` once per 40 ms policy step; clip and hold the same way in sim.
