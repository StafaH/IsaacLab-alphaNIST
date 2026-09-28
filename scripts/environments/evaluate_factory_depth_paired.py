# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare Factory depth policies and action baselines on the same validated reset states."""

from __future__ import annotations

import argparse

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

_VARIANTS = ("rod_insert_12mm", "rod_insert_16mm", "peg_insert_12mm", "peg_insert_16mm")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--teacher_checkpoint", required=True)
parser.add_argument(
    "--student_checkpoint", action="append", default=[], help="Student checkpoint; repeat to compare steps."
)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--state_table_size", type=int, default=2048)
parser.add_argument("--samples_per_variant", type=int, default=8)
parser.add_argument("--reset_strategy", default="start_near_assembled")
parser.add_argument("--randomization_scale", type=float, default=0.01)
parser.add_argument("--max_steps", type=int, default=None)
parser.add_argument("--hybrid_actions", action="store_true", help="Evaluate teacher/student arm-gripper action mixes.")
parser.add_argument("--output_dir", default="logs/factory_depth_paired_eval")
add_launcher_args(parser)
args = parser.parse_args()

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.contrib.nist.utils import reset_state  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402


def _scale_pose_range(pose_range: dict[str, tuple[float, float]], scale: float, *, noise: bool = False) -> None:
    for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
        if axis in pose_range:
            low, high = pose_range[axis]
            center = 0.0 if noise else (low + high) / 2.0
            pose_range[axis] = center + (low - center) * scale, center + (high - center) * scale


def _scale_reset_randomization(cfg, scale: float) -> None:
    """Scale the same four pose-randomization groups as the camera diagnostic."""
    reset_terms = cfg.events.reset_strategies.params["reset_term"].params["terms"]
    _scale_pose_range(reset_terms["reset_fixed_asset"].params["pose_range"], scale)
    strategies = reset_terms["reset_strategies"].params["terms"]
    _scale_pose_range(strategies["start_random"].params["terms"]["reset_held_asset"].params["pose_range"], scale)
    drop = strategies["start_pick"].params["terms"]["reset_held_asset"].params["drop_term"]
    _scale_pose_range(drop.params["pose_range"], scale)
    noise_cfg = strategies["start_near_assembled"].params["terms"]["reset_held_asset"].params["pose_noise"]
    for axis in ("x", "y", "z", "roll", "pitch", "yaw"):
        low, high = getattr(noise_cfg, axis)
        setattr(noise_cfg, axis, (low * scale, high * scale))
    for name in ("grasped_near_goal", "start_grasped", "start_near_grasped"):
        inhand_range = strategies[name].params["terms"]["reset_held_asset"].params["held_asset_inhand_range"]
        _scale_pose_range(inhand_range, scale, noise=True)


def _select_states(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, list[dict]]:
    env.reset()
    accumulator = env.event_manager.get_term_cfg("reset_strategies").func
    if args.reset_strategy not in accumulator.state_tag_names:
        raise ValueError(f"Unknown reset strategy {args.reset_strategy!r}: {accumulator.state_tag_names}")
    strategy_index = accumulator.state_tag_names.index(args.reset_strategy)
    slot_ids = []
    labels = []
    for variant in _VARIANTS:
        variant_index = accumulator.variant_names.index(variant)
        cell = strategy_index * len(accumulator.variant_names) + variant_index
        matching = (accumulator.state_cell_indices == cell).nonzero(as_tuple=True)[0]
        if matching.numel() < args.samples_per_variant:
            raise RuntimeError(f"Only {matching.numel()} validated starts for {variant}/{args.reset_strategy}.")
        for sample_index, slot in enumerate(matching[: args.samples_per_variant].tolist()):
            slot_ids.append(slot)
            labels.append({"variant": variant, "sample_index": sample_index, "reset_slot": slot})
    return accumulator.state_data[slot_ids].clone(), labels


def _restore_states(env: ManagerBasedRLEnv, states: torch.Tensor, labels: list[dict]) -> None:
    env.reset()
    count = len(labels)
    env_ids = torch.arange(count, device=env.device)
    accumulator = env.event_manager.get_term_cfg("reset_strategies").func
    reset_state.set_reset_state(env, states, env_ids, accumulator.reset_assets, is_relative=True)
    accumulator.sampled_slots[env_ids] = torch.tensor([row["reset_slot"] for row in labels], device=env.device)
    accumulator.sampled_cells[env_ids] = accumulator.state_cell_indices[accumulator.sampled_slots[env_ids]]
    env.scene.write_data_to_sim()
    env.sim.forward()
    # Reset invalidates sensor frames from env.reset(), which were rendered before restoring the saved state.
    for sensor in env.scene.sensors.values():
        sensor.reset(env_ids)
    for _ in range(max(1, env.cfg.num_rerenders_on_reset)):
        env.sim.render()
    env.observation_manager.reset(env_ids)
    env.obs_buf = env.observation_manager.compute(update_history=True)


def _run_controller(env, wrapped, name, policy, teacher_policy, states, labels, max_steps, gripper_index):
    _restore_states(env, states, labels)
    count = len(labels)
    progress_cfg = env.termination_manager.get_term_cfg("progress_context")
    progress = progress_cfg.func
    progress(env, **progress_cfg.params)
    rows = [
        {
            **label,
            "controller": name,
            "initial_success": bool(progress.is_success[i]),
            "initial_xy_error_m": float(progress.xy_distance[i]),
            "initial_orientation_error_rad": float(progress.euler_xy_diff[i]),
            "initial_z_error_m": float(progress.z_distance[i]),
            "best_xy_error_m": float(progress.xy_distance[i]),
            "best_orientation_error_rad": float(progress.euler_xy_diff[i]),
            "success": False,
            "termination": "evaluation_limit",
            "episode_steps": max_steps,
            "initial_arm_action_norm": None,
            "initial_teacher_arm_action_norm": None,
            "initial_gripper_closed": None,
            "initial_teacher_gripper_closed": None,
            "mean_arm_mae_vs_teacher": 0.0,
            "gripper_disagreement_rate": 0.0,
        }
        for i, label in enumerate(labels)
    ]
    active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    active[:count] = True
    arm_mask = torch.ones(env.action_manager.total_action_dim, dtype=torch.bool, device=env.device)
    arm_mask[gripper_index] = False
    for step in range(1, max_steps + 1):
        observations = wrapped.get_observations()
        if policy is None:
            actions = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
            if name == "arm_hold_gripper_closed":
                actions[:, gripper_index] = -1.0
        else:
            actions = policy(observations)
        teacher_actions = actions if name == "teacher" else teacher_policy(observations)
        arm_error = (actions[:, arm_mask] - teacher_actions[:, arm_mask]).abs().mean(dim=-1)
        arm_norm = actions[:, arm_mask].norm(dim=-1)
        teacher_arm_norm = teacher_actions[:, arm_mask].norm(dim=-1)
        gripper_closed = actions[:, gripper_index] < 0
        teacher_gripper_closed = teacher_actions[:, gripper_index] < 0
        _, _, terminated, truncated, _ = env.step(actions)
        term_values = {term: env.termination_manager.get_term(term) for term in env.termination_manager.active_terms}
        for i in active.nonzero(as_tuple=True)[0].tolist():
            row = rows[i]
            if step == 1:
                row["initial_arm_action_norm"] = float(arm_norm[i])
                row["initial_teacher_arm_action_norm"] = float(teacher_arm_norm[i])
                row["initial_gripper_closed"] = bool(gripper_closed[i])
                row["initial_teacher_gripper_closed"] = bool(teacher_gripper_closed[i])
            row["mean_arm_mae_vs_teacher"] += float(arm_error[i])
            row["gripper_disagreement_rate"] += float(gripper_closed[i] != teacher_gripper_closed[i])
            row["best_xy_error_m"] = min(row["best_xy_error_m"], float(progress.xy_distance[i]))
            row["best_orientation_error_rad"] = min(row["best_orientation_error_rad"], float(progress.euler_xy_diff[i]))
            row["final_xy_error_m"] = float(progress.xy_distance[i])
            row["final_orientation_error_rad"] = float(progress.euler_xy_diff[i])
            row["final_z_error_m"] = float(progress.z_distance[i])
            if terminated[i] or truncated[i]:
                row["success"] = bool(term_values["success"][i])
                row["termination"] = "+".join(term for term, values in term_values.items() if bool(values[i]))
                row["episode_steps"] = step
        active &= ~(terminated | truncated)
        if not bool(active.any()):
            break
    for row in rows:
        row["mean_arm_mae_vs_teacher"] /= row["episode_steps"]
        row["gripper_disagreement_rate"] /= row["episode_steps"]
    return rows


def _mixed_actions(observations, arm_policy, gripper_policy, gripper_index):
    actions = arm_policy(observations).clone()
    actions[:, gripper_index] = gripper_policy(observations)[:, gripper_index]
    return actions


def main() -> None:
    if not 0.0 <= args.randomization_scale <= 1.0:
        raise ValueError("randomization_scale must be in [0, 1].")
    if args.samples_per_variant < 1 or args.num_envs < args.samples_per_variant * len(_VARIANTS):
        raise ValueError("num_envs must cover every requested variant sample.")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("max_steps must be positive.")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0]]
    cfg, student_cfg = resolve_task_config(
        "IsaacContrib-Factory-Variant-Depth-Franka", "rsl_rl_distillation_cfg_entry_point"
    )
    _, teacher_cfg = resolve_task_config("IsaacContrib-Factory-Variant-Franka", "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 0
    cfg.sim.device = args.device
    cfg.events.assembly_variants.params["variant_names"] = _VARIANTS
    cfg.events.reset_strategies.params["state_table_size"] = args.state_table_size
    cfg.actions.gripper_action.control_hz = 1.0
    _scale_reset_randomization(cfg, args.randomization_scale)
    for encoder in student_cfg.student.encoder_cfg.values():
        encoder.pooling = "spatial_softmax"
    max_steps = args.max_steps or int(cfg.episode_length_s / (cfg.sim.dt * cfg.decimation))
    with launch_simulation(cfg, args):
        env = ManagerBasedRLEnv(cfg=cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=teacher_cfg.clip_actions)
            states, labels = _select_states(env)
            teacher_runner = OnPolicyRunner(wrapped, teacher_cfg.to_dict(), log_dir=None, device=teacher_cfg.device)
            teacher_runner.load(str(Path(args.teacher_checkpoint).resolve()))
            gripper_index = 0
            for term, dimension in zip(env.action_manager.active_terms, env.action_manager.action_term_dim):
                if term == "gripper_action":
                    if dimension != 1:
                        raise ValueError(f"Expected one gripper action, got {dimension}.")
                    break
                gripper_index += dimension
            else:
                raise ValueError("gripper_action is absent.")
            controllers = [("zero_action", None), ("arm_hold_gripper_closed", None)]
            teacher_policy = teacher_runner.get_inference_policy(device=env.device)
            controllers.append(("teacher", teacher_policy))
            for checkpoint in args.student_checkpoint:
                runner = DistillationRunner(wrapped, student_cfg.to_dict(), log_dir=None, device=student_cfg.device)
                runner.load(str(Path(checkpoint).resolve()), load_cfg={"student": True, "iteration": False})
                student_policy = runner.get_inference_policy(device=env.device)
                prefix = f"student_{Path(checkpoint).stem}"
                controllers.append((prefix, student_policy))
                if args.hybrid_actions:
                    controllers.append(
                        (
                            f"{prefix}_teacher_gripper",
                            lambda obs, student=student_policy: _mixed_actions(
                                obs, student, teacher_policy, gripper_index
                            ),
                        )
                    )
                    controllers.append(
                        (
                            f"teacher_arm_{prefix}_gripper",
                            lambda obs, student=student_policy: _mixed_actions(
                                obs, teacher_policy, student, gripper_index
                            ),
                        )
                    )
            print(
                f"[INFO] Evaluating {len(labels)} paired {args.reset_strategy} starts over {max_steps} steps.",
                flush=True,
            )
            rows = []
            with torch.inference_mode():
                for name, policy in controllers:
                    result = _run_controller(
                        env, wrapped, name, policy, teacher_policy, states, labels, max_steps, gripper_index
                    )
                    rows.extend(result)
                    nontrivial = [row for row in result if not row["initial_success"]]
                    rate = sum(row["success"] for row in nontrivial) / len(nontrivial) if nontrivial else float("nan")
                    print(
                        f"[RESULT] {name}: {sum(row['success'] for row in result)}/{len(result)} success; "
                        f"nontrivial={rate:.3f} ({len(nontrivial)} starts)",
                        flush=True,
                    )
        finally:
            env.close()
    with (output_dir / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "teacher_checkpoint": args.teacher_checkpoint,
                "student_checkpoints": args.student_checkpoint,
                "num_envs": args.num_envs,
                "state_table_size": args.state_table_size,
                "samples_per_variant": args.samples_per_variant,
                "reset_strategy": args.reset_strategy,
                "randomization_scale": args.randomization_scale,
                "max_steps": max_steps,
                "hybrid_actions": args.hybrid_actions,
                "seed": cfg.seed,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[INFO] Saved {output_dir / 'episodes.csv'}", flush=True)


if __name__ == "__main__":
    main()
