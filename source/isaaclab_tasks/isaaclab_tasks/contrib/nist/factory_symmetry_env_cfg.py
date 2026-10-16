# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Experimental Factory teacher with matched geometry and pose symmetry groups."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from .factory_variant_env_cfg import FactoryVariantEnvCfg, FactoryVariantObservationsCfg
from .mdp.symmetry import symmetry_relative_pose


@configclass
class FactorySymmetryObservationsCfg(FactoryVariantObservationsCfg):
    """Robot history, unordered scene geometry, and centered relative pose candidates."""

    @configclass
    class PolicyCfg(FactoryVariantObservationsCfg.PolicyCfg):
        held_asset_in_fixed_asset_frame = None

    @configclass
    class AlignmentCfg(ObsGroup):
        pose = ObsTerm(
            func=symmetry_relative_pose,
            params={
                "target_asset_cfg": SceneEntityCfg("held_asset"),
                "root_asset_cfg": SceneEntityCfg("fixed_asset"),
                "root_asset_offset": "fixed_tip",
                "rod_axial_samples": 8,
            },
            history_length=5,
            flatten_history_dim=False,
        )

    policy: PolicyCfg = PolicyCfg()
    alignment: AlignmentCfg = AlignmentCfg()

    def __post_init__(self) -> None:
        self.perception.scene_point_cloud.params.update(flatten=False, held_symmetry_axial_samples=8)


@configclass
class FactorySymmetryEnvCfg(FactoryVariantEnvCfg):
    """Opt-in observation experiment; existing Factory reset/reward semantics are retained.

    This configuration validates the teacher inputs before changing task success
    conditions or launching a new training wave. It is not yet an either-end task.
    """

    observations: FactorySymmetryObservationsCfg = FactorySymmetryObservationsCfg()
    rod_axial_samples: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        self.observations.alignment.pose.params["rod_axial_samples"] = self.rod_axial_samples
        self.observations.perception.scene_point_cloud.params["held_symmetry_axial_samples"] = self.rod_axial_samples
