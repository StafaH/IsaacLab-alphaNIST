# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Generated-bank symmetry coverage, acceptance screening and scene restoration."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from isaaclab.managers import EventTermCfg, SceneEntityCfg

from isaaclab_tasks.contrib.nist.mdp.terminations import in_bound
from isaaclab_tasks.contrib.nist.utils import reset_state
from isaaclab_tasks.contrib.nist.utils.sampling import SamplerCfg, UniformSamplingStrategyCfg
from isaaclab_tasks.contrib.nist.utils.variant_event_combinators import variant_reset_accumulator
from isaaclab_tasks.utils.success_monitor import SuccessMonitorCfg

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


class _Asset:
    def __init__(self, count: int, variants: int = 1):
        self.num_mesh_variants = variants
        self.state = torch.zeros(count, 13)
        self.state[:, 6] = 1.0
        self.mesh_variant_ids = SimpleNamespace(torch=torch.zeros(count, dtype=torch.int32))
        self.data = SimpleNamespace(
            root_state_w=wp.from_torch(self.state),
            root_pos_w=wp.from_torch(self.state[:, :3]),
            root_link_pose_w=SimpleNamespace(torch=self.state[:, :7]),
            root_com_vel_w=SimpleNamespace(torch=self.state[:, 7:]),
        )

    def write_root_pose_to_sim_index(self, *, root_pose, env_ids):
        self.state[env_ids, :7] = root_pose

    def write_root_velocity_to_sim_index(self, *, root_velocity, env_ids):
        self.state[env_ids, 7:] = root_velocity


class _Scene:
    def __init__(self, count: int, variants: int):
        self.robot = _Asset(count)
        self.robot.num_joints = 2
        self.robot.data.joint_pos = wp.from_torch(torch.full((count, 2), 0.2))
        self.robot.data.joint_vel = wp.from_torch(torch.full((count, 2), 0.3))
        self._articulations = {"robot": self.robot}
        self._rigid_objects = {
            "board": _Asset(count),
            "fixed_asset": _Asset(count, variants),
            "held_asset": _Asset(count, variants),
        }
        self.env_origins = torch.tensor([[10.0, 0.0, 0.0]]).repeat(count, 1)

    def __getitem__(self, name):
        return self._articulations[name] if name in self._articulations else self._rigid_objects[name]

    def update(self, dt):
        pass


@pytest.mark.parametrize(
    "augment_endpoints, augment_nut_faces", [(False, False), (True, False), (False, True), (True, True)]
)
def test_generated_bank_retains_sources_and_appends_only_valid_symmetry_copies(
    augment_endpoints: bool, augment_nut_faces: bool
) -> None:
    """Use the real serializer and accumulator with nonzero origins, COM twist and robot joints."""
    wp.init()
    names = (
        "rod_insert_8mm",
        "peg_insert_4mm",
        "nut_thread_m4",
        "nut_thread_m8",
        "nut_thread_m12",
        "nut_thread_m16",
        "usba",
    )
    scene = _Scene(4, len(names))
    held, fixed = scene["held_asset"], scene["fixed_asset"]
    variants = SimpleNamespace(
        variant_names=names,
        variant_ids=fixed.mesh_variant_ids.torch,
        held_asset=held,
        cfg=SimpleNamespace(params={"held_asset_cfg": SceneEntityCfg("held_asset")}),
    )
    variants.prepare = lambda ids: variants.variant_ids.copy_(ids)
    choice = SimpleNamespace(
        term_partitions={"phase_a": None, "phase_b": None}, term_samples=torch.zeros(4, dtype=torch.long)
    )
    choice.prepare = lambda ids: choice.term_samples.copy_(ids)
    env = SimpleNamespace(
        scene=scene,
        num_envs=4,
        device="cpu",
        sim=SimpleNamespace(forward=lambda: None),
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=variants)),
        termination_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace())),
    )
    source_batches = []
    assets = ["robot", "board", "fixed_asset", "held_asset"]

    class Reset:
        terms = {"reset_strategies": SimpleNamespace(func=choice)}
        is_valid = torch.ones(4, dtype=torch.bool)

        def __call__(self, env, env_ids):
            held.mesh_variant_ids.torch.copy_(variants.variant_ids)
            held.state[:, :3] = scene.env_origins
            held.state[:, 0] += choice.term_samples * 0.995
            # Local +z points along world +x; the flipped root must move +50 mm along x.
            held.state[:, 3:7] = torch.tensor([0.0, 2**-0.5, 0.0, 2**-0.5])
            held.state[:, 7:] = torch.tensor([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
            scene.robot.state[:, 0] = scene.env_origins[:, 0] + len(source_batches) * 4 + torch.arange(4) + 1
            source_batches.append(reset_state.get_reset_state(env, env_ids, assets, is_relative=True))

    reset = EventTermCfg(func=Reset(), mode="reset", params={})
    bounds = partial(
        in_bound,
        asset_cfg=SceneEntityCfg("held_asset"),
        in_bound_range={"x": (-0.1, 1.0), "y": (-0.1, 0.1), "z": (-0.1, 0.1)},
    )
    cfg = EventTermCfg(
        func=variant_reset_accumulator,
        mode="reset",
        params={
            "acceptance_conditions": {"bounds": bounds},
            "reset_assets": assets,
            "state_table_size": 55,
            "sampling": SamplerCfg(strategies=[UniformSamplingStrategyCfg()]),
            "success_monitor_cfg": SuccessMonitorCfg(),
            "reset_term": reset,
            "augment_endpoints": augment_endpoints,
            "augment_nut_faces": augment_nut_faces,
        },
    )
    accumulator = variant_reset_accumulator(cfg, env)
    torch.manual_seed(42)
    accumulator._precollect(env, reset)
    originals = torch.cat(source_batches)[:55]
    # Held is the final rigid object in this scene's serializer layout; its variant precedes its root state.
    asset_ids = originals[:, -14].long()
    eligible = ((asset_ids < 2) & augment_endpoints) | (((asset_ids >= 2) & (asset_ids < 6)) & augment_nut_faces)
    accepted = eligible & (originals[:, -13] < 0.5)
    if augment_endpoints or augment_nut_faces:
        assert accepted.any() and (eligible & ~accepted).any()
    copies = originals[accepted].clone()
    # Independent expected displacement and quaternion for this known 90-degree world-y source rotation.
    expected_transforms = (
        (0.05, (0.70710678, 0.0, -0.70710678, 0.0)),
        (0.05, (0.70710678, 0.0, -0.70710678, 0.0)),
        (0.012827, (0.35355339, 0.61237244, -0.35355339, -0.61237244)),
        (0.025180, (-0.61237244, 0.35355339, 0.61237244, -0.35355339)),
        (0.035999, (0.35355339, 0.61237244, -0.35355339, -0.61237244)),
        (0.038312, (0.61237244, 0.35355339, -0.61237244, -0.35355339)),
    )
    for index, (shift, quaternion) in enumerate(expected_transforms):
        rows = copies[:, -14] == index
        copies[rows, -13] += shift
        copies[rows, -10:-6] = torch.tensor(quaternion)
        if augment_nut_faces and index >= 2:
            assert rows.any(), f"Nut size {names[index]} was not exercised."
    expected = torch.cat((originals, copies))
    actual = accumulator.state_data

    # Robot root x uniquely identifies each source; the quaternion separates each endpoint copy.
    def sort_key(rows):
        return rows[:, 0] * 2 + (rows[:, -10].abs() > 0.1).float()

    torch.testing.assert_close(
        actual[sort_key(actual).argsort()], expected[sort_key(expected).argsort()], atol=1e-6, rtol=1e-6
    )
    # The final source batch remains in the scene after screening; no physics step is needed.
    torch.testing.assert_close(reset_state.get_reset_state(env, torch.arange(4), assets, True), source_batches[-1])
    # Each copy retains its source phase/assembly label, including labels with rejected copies.
    phase = (actual[:, -13] > 0.5).long()
    expected_cells = phase * len(names) + actual[:, -14].long()
    torch.testing.assert_close(accumulator.state_cell_indices, expected_cells)
    accumulator(env, torch.empty(0, dtype=torch.long), **{k: v for k, v in cfg.params.items() if k != "reset_term"})
    assert accumulator.success_monitor.success_rate.numel() == len(expected)

    if not (augment_endpoints or augment_nut_faces):
        return

    # A failed screening callback must also restore the live scene.
    def fail(env, env_ids):
        raise RuntimeError("screening failed")

    accumulator.acceptance_conditions = {"failure": fail}
    before = reset_state.get_reset_state(env, torch.arange(4), assets, True)
    with pytest.raises(RuntimeError, match="screening failed"):
        accumulator._collect_symmetry_copies(env, torch.tensor([0, 2]), held)
    torch.testing.assert_close(reset_state.get_reset_state(env, torch.arange(4), assets, True), before)
