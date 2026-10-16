# Factory external camera screening

The paired evaluator can capture full physical scene states and screen one or
two external camera placements while keeping the two wrist views fixed.
Existing evaluation behavior is unchanged unless the new flags are supplied.

```bash
HEADLESS=1 uv run isaaclab -p scripts/environments/evaluate_factory_depth_paired.py \
  --teacher_checkpoint /path/to/teacher.pt \
  --student_checkpoint depth=/path/to/student.pt \
  --third_person --no_baselines --num_envs 32 \
  --samples_per_variant 8 --state_table_size 512 --seed 29 \
  --reset_strategy start_pick --reset_strategy start_random \
  --reset_strategy grasped_near_goal --randomization_scale 1.0 \
  --max_steps 350 --camera_search --snapshot_interval 25 \
  --output_dir /tmp/factory_camera_search
```

Use a fresh output directory for each capture. `--save_scene_snapshots` captures
states without running the search. `--camera_search_rounds 1` limits a smoke test
to the baseline plus 96 coarse candidates; the default three rounds add 64 and
32 refined candidates, giving 193 poses and 18,528 distinct pairs.

## Method and outputs

- Record articulation roots/joints, rigid-body roots, and selected mesh variants
  before each sampled action, only while that episode is active. These states are
  for rendering; they do not preserve contact solver state for physics continuation.
- Replay identical scenes without stepping physics. Keep baseline intrinsics and
  native sensor resolutions; count pixels after the same nearest-neighbor resize
  to 128 by 128 and depth validity limits (0.05–2.0 m) as the student.
- Verify replay against captured baseline target counts (at most two pixels of
  difference). Fail rather than rank candidates when this check fails.
- Generate look-at candidates around the first captured socket location: eight
  azimuths, four elevations (20, 35, 50, 65 degrees), three distances
  (0.55, 0.75, 0.95 m). This is a proposed search volume, not a verified set of
  physically available mounts. Review accessibility and collision clearance.
- Balance controller/reset/asset groups, then episodes within each group.
  Even sample indices select/refine candidates; odd indices are held out.
  Matched teacher and student starts always belong to the same split.
- For each target, take the best coverage among the selected external view(s)
  and both wrists. Saturate at 16 valid pixels, then take the smaller of the
  fixed/held scores. Enumerate pairs jointly, including pairs whose components
  would not individually rank first. Refine both good singles and pair members.
- `camera_search/pixel_counts.npz` stores every external-view count, the best
  wrist count, and split weights. `frame_labels.json` identifies each frame.
  `depth_preview.png` compares shortlisted views (magenta: fixed asset, green:
  held asset). `ranking.json` contains poses and selection/validation rankings for singles
  and pairs. Coordinates are relative to environment origins; the baseline
  quaternion is XYZW with Isaac Lab's `world` camera convention.

## Interpretation limits

This is **whole-asset visibility screening**, not socket-opening visibility or
an estimate of policy success. The 16-pixel threshold is a heuristic, and raw
counts are saved so its sensitivity can be checked. The score balances episodes
but does not explicitly balance manipulation phases. Sampled frames can miss
short occlusions; use denser captures for final candidates. A camera that sees
the socket body can still miss the hole, especially during insertion. Opening/rim
geometry, continuous occlusion duration, physical mount constraints, and paired
policy retraining remain separate validation steps before changing training views.

Newton mesh variants can retain source USD paths in segmentation metadata. The
search groups all fixed/held source IDs within each independently rendered
physics world. Other renderers use the exact environment instance path.

## Comparison videos

Repeat the capture command's environment settings, replacing `--camera_search`
with `--camera_comparison_dir /tmp/factory_camera_search --video_sample_index 1`.
Use a separate `--output_dir` and omit `--save_scene_snapshots`. This replays the
saved states without running either policy again. The selected sample is exported
for every saved controller/reset/asset combination under `camera_search/videos/`.
Each clip compares baseline, selected single, and both selected pair members, with
RGB above annotated 128×128 depth. The original policy was not trained or evaluated
using these new views: this is a comparison of visibility along its existing path.
Playback uses the snapshot interval and control timestep; a 25-step capture is a
sampled replay, not a smooth video. Capture every step for smooth comparisons.

### Baseline plus its X–Z mirror

Add `--mirror_baseline` to the comparison command to export two wrist views,
the baseline external view, and its mirror under `mirrored_baseline_videos/`.
The external camera intrinsics are identical. Reflection is about environment
local Y=0: position `(x,y,z)` becomes `(x,-y,z)`. For the world camera convention
(+X forward, +Z up), use `R_mirror = S R S`, where `S=diag(1,-1,1)`; the second
reflection retains a right-handed camera frame. An XYZW quaternion transforms
as `(qx,qy,qz,qw) -> (-qx,qy,-qz,qw)`. Exact poses are saved in `camera_poses.json`.
These diagnostic views are rendered successively on each frozen scene state;
student inputs and the training camera configuration are unchanged.

For smooth playback, first capture trajectories with `--save_scene_snapshots
--snapshot_interval 1`, then replay that output directory with
`--camera_comparison_dir ... --mirror_baseline`. A camera search is not required
for this layout.
