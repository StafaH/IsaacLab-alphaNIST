# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Roll out the AlphaNIST Franka policy in sim and log the exact arm targets the sim controller received.

The arm action is relative: every physics substep the target is q(t) + scale * a. We log that absolute target and q
at each substep (100 Hz), plus finger targets and fingertip heights, one npz per finished episode.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import to_dict

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
import isaaclab_tasks.contrib.nist as nist
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli


def t(x):
    return getattr(x, "torch", x)


parser = argparse.ArgumentParser()
parser.add_argument("--task", default="IsaacContrib-Factory-Variant-Franka")
parser.add_argument("--checkpoint", type=Path, default=Path(nist.__file__).parent / "checkpoints/model_27000.pt")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--output", type=Path, required=True)
add_launcher_args(parser)
args, overrides = setup_preset_cli(parser)
env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides)
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = agent_cfg.seed = args.seed
if args.device is not None:
    env_cfg.sim.device = agent_cfg.device = args.device

with launch_simulation(env_cfg, args):
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    raw = env.unwrapped
    runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
    runner.load(str(args.checkpoint.resolve()))
    policy = runner.get_inference_policy(device=raw.device)
    robot = raw.scene["robot"]
    arm = raw.action_manager.get_term("arm_action")
    grip = raw.action_manager.get_term("gripper_action")
    finger_ids = robot.find_joints("panda_finger.*")[0]
    tip_ids = robot.find_bodies(["panda_leftfinger", "panda_rightfinger"])[0]
    hand_id = robot.find_bodies("panda_hand")[0][0]
    variants = raw.event_manager.get_term_cfg("assembly_variants").func
    origins = t(raw.scene.env_origins)
    sub = []  # per substep: (q_target, q, finger_target, finger)
    orig_apply = arm.apply_actions

    def logged_apply():
        q = t(robot.data.joint_pos)
        sub.append(
            (
                (arm.processed_actions + q[:, arm._joint_ids]).cpu().numpy(),
                q[:, arm._joint_ids].cpu().numpy(),
                t(grip.processed_actions).cpu().numpy()
                if hasattr(grip, "processed_actions")
                else np.zeros((raw.num_envs, 2)),
                q[:, finger_ids].cpu().numpy(),
            )
        )
        orig_apply()

    arm.apply_actions = logged_apply
    print("physics dt", raw.physics_dt, "decimation", raw.cfg.decimation, flush=True)
    buf = [dict(sub=[], tip_z=[], hand_xyz=[], actions=[]) for _ in range(raw.num_envs)]
    done_mask = np.zeros(raw.num_envs, bool)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    obs = env.get_observations()
    with torch.inference_mode():
        while not done_mask.all():
            vid = variants.variant_ids.clone().long().cpu().numpy()
            actions = policy(obs)
            sub.clear()
            obs, _, dones, _ = env.step(actions)
            policy.reset(dones)
            body = t(robot.data.body_pos_w)
            tip_z = (body[:, tip_ids, 2] - origins[:, None, 2]).cpu().numpy()
            hand = (body[:, hand_id] - origins).cpu().numpy()
            a = actions.cpu().numpy()
            d = (dones > 0).cpu().numpy()
            terms = {
                n: t(raw.termination_manager.get_term(n)).cpu().numpy() for n in raw.termination_manager.active_terms
            }
            for e in np.flatnonzero(~done_mask):
                b = buf[e]
                b["sub"].extend([tuple(x[e] for x in s) for s in sub])
                b["tip_z"].append(tip_z[e])
                b["hand_xyz"].append(hand[e])
                b["actions"].append(a[e])
                if d[e]:
                    reason = [n for n, v in terms.items() if v[e]]
                    qt, q, ft, f = (np.stack(c) for c in zip(*b["sub"]))
                    name = variants.variant_names[vid[e]]
                    out = args.output / f"env{e:03d}_{name}.npz"
                    np.savez(
                        out,
                        sim_hz=1.0 / raw.physics_dt,
                        policy_hz=1.0 / raw.step_dt,
                        q_target=qt,
                        q=q,
                        finger_target=ft,
                        finger=f,
                        tip_z=np.stack(b["tip_z"]),
                        hand_xyz=np.stack(b["hand_xyz"]),
                        actions=np.stack(b["actions"]),
                        variant=name,
                        termination=",".join(reason),
                    )
                    summary.append(
                        dict(
                            file=out.name,
                            variant=name,
                            termination=reason,
                            steps=len(b["actions"]),
                            min_tip_z=float(np.min(b["tip_z"])),
                        )
                    )
                    done_mask[e] = True
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print("DONE", len(summary), sum("success" in s["termination"] for s in summary), flush=True)
    env.close()
