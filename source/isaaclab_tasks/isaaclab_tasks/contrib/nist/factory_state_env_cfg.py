# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Full-NIST state-only PPO recipes with external rank-specific reset banks."""

from isaaclab.utils.configclass import configclass

from .factory_shared_env_cfg import FactorySharedDecisionEnvCfg, FactorySharedDecisionObservationsCfg
from .factory_variant_env_cfg import FactoryVariantObservationsCfg


@configclass
class FactoryStateDecisionObservationsCfg(FactoryVariantObservationsCfg):
    """Privileged state history and flat geometry, without camera observations."""

    policy: FactorySharedDecisionObservationsCfg.PolicyCfg = FactorySharedDecisionObservationsCfg.PolicyCfg()


@configclass
class FactoryStateBetaEnvCfg(FactorySharedDecisionEnvCfg):
    """November 1 original-bank Beta experiment with the original nut predicate."""

    reset_bank_ranks_per_file: int = 1
    reset_bank_filename: str = "train_bank.pt"
    reset_bank_manifest: str = "manifest.json"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.wrist_camera_1 = None
        self.scene.wrist_camera_2 = None
        self.observations = FactoryStateDecisionObservationsCfg()
        self.terminations.progress_context.params["nut_seating_target"] = None


@configclass
class FactoryStateHeteroscedasticEnvCfg(FactoryStateBetaEnvCfg):
    """November 1 endpoint/nut-face banks and face-independent legacy-depth seating."""

    reset_bank_filename: str = "flip_train_bank.pt"
    reset_bank_manifest: str = "flip_manifest.json"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.terminations.progress_context.params["nut_seating_target"] = "legacy_depth"
