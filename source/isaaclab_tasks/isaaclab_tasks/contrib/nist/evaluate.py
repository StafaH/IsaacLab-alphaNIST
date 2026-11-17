# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate the bundled AlphaNIST policy over a fixed episode quota per environment."""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import to_dict

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli


def main() -> None:
    """Load the packaged task and checkpoint, then report completed-episode success."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="IsaacContrib-Factory-Variant-Franka")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).parent / "checkpoints/model_27000.pt")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--episodes_per_env", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("logs/alphanist/evaluation.json"))
    add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser)
    if args.num_envs < 1 or args.episodes_per_env < 1:
        parser.error("--num_envs and --episodes_per_env must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = agent_cfg.seed = args.seed
    if args.device is not None:
        env_cfg.sim.device = agent_cfg.device = args.device
    with launch_simulation(env_cfg, args):
        env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        try:
            runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
            runner.load(str(args.checkpoint.resolve()))
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            raw = env.unwrapped
            variants = raw.event_manager.get_term_cfg("assembly_variants").func
            completed = torch.zeros(raw.num_envs, dtype=torch.long, device=raw.device)
            successes = torch.zeros_like(completed)
            variant_episodes = torch.zeros(len(variants.variant_names), dtype=torch.long, device=raw.device)
            variant_successes = torch.zeros_like(variant_episodes)
            term_counts = dict.fromkeys(raw.termination_manager.active_terms, 0)
            obs = env.get_observations()
            torch.cuda.synchronize(raw.device)
            started = time.perf_counter()
            steps = 0
            with torch.inference_mode():
                while bool((completed < args.episodes_per_env).any()):
                    previous_variants = variants.variant_ids.clone().long()
                    actions = policy(obs)
                    if not torch.isfinite(actions).all():
                        raise RuntimeError("Policy produced nonfinite actions")
                    obs, _, dones, _ = env.step(actions)
                    policy.reset(dones)
                    selected = (dones > 0) & (completed < args.episodes_per_env)
                    successful = selected & raw.termination_manager.get_term("success")
                    completed += selected.long()
                    successes += successful.long()
                    variant_episodes += torch.bincount(previous_variants[selected], minlength=len(variant_episodes))
                    variant_successes += torch.bincount(previous_variants[successful], minlength=len(variant_successes))
                    for name in term_counts:
                        term_counts[name] += int((selected & raw.termination_manager.get_term(name)).sum())
                    steps += 1
                    if steps % 100 == 0:
                        print(
                            f"Completed {int(completed.sum())}/{raw.num_envs * args.episodes_per_env} episodes",
                            flush=True,
                        )
                    if steps > args.episodes_per_env * raw.max_episode_length + 5:
                        raise RuntimeError("Evaluation exceeded its expected episode bound")
            torch.cuda.synchronize(raw.device)
            elapsed = time.perf_counter() - started
            episodes, wins = int(completed.sum()), int(successes.sum())
            result = {
                "task": args.task,
                "checkpoint": str(args.checkpoint.resolve()),
                "seed": args.seed,
                "num_envs": raw.num_envs,
                "episodes_per_env": args.episodes_per_env,
                "episodes": episodes,
                "successes": wins,
                "success_rate": wins / episodes,
                "elapsed_s": elapsed,
                "steps": steps,
                "termination_counts": term_counts,
                "variants": {
                    name: {"episodes": int(variant_episodes[i]), "successes": int(variant_successes[i])}
                    for i, name in enumerate(variants.variant_names)
                },
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(f"AlphaNIST success: {wins}/{episodes} ({wins / episodes:.2%}); results: {args.output}")
        finally:
            env.close()


if __name__ == "__main__":
    main()
