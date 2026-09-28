# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Diagnostic logging terms that observe the MDP without changing it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class log_joint_torque_stats(ManagerTermBase):
    """Log per-joint actuator torque statistics to ``extras["log"]``.

    The ``joint_effort`` reward reduces torque to ``sum(tau^2)`` over all joints before it is
    logged, which hides both the per-joint distribution and any effort-limit saturation. This
    term reports the underlying quantities instead, and contributes nothing to the MDP.

    Register it as a global ``interval`` event with ``interval_range_s=(0.0, 0.0)`` so it runs
    once per environment step:

    * ``Torque/rms_<joint>`` -- RMS applied torque [N*m], per joint
    * ``Torque/sat_frac_<joint>`` -- fraction of environments whose commanded torque was clipped
      by the effort limit, per joint
    * ``Torque/rms_applied_all`` / ``Torque/rms_computed_all`` -- RMS over the selected joints
      [N*m] of the applied (post-clip) and computed (pre-clip) torque; they diverge only under
      saturation

    The joint selection is independent of the ``joint_effort`` reward's. That reward excludes
    ``panda_joint7`` and the fingers (see ``JointEffortNamesCfg``), so logging every joint shows
    what the penalty leaves unconstrained; the ``_all`` totals therefore cover more joints than
    the reward sums over.

    Note:
        Under :class:`~isaaclab.actuators.ImplicitActuator` the torque is the actuator's own
        estimate of what the solver applied, not a measured value, since the PD law is integrated
        by the solver. Under :class:`~isaaclab.actuators.IdealPDActuator` it is the commanded
        torque. The numbers are therefore comparable in form but not in provenance.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Articulation = env.scene[asset_cfg.name]
        joint_ids = asset_cfg.joint_ids
        if isinstance(joint_ids, list):
            joint_ids = torch.tensor(joint_ids, dtype=torch.long, device=env.device)
        self._joint_ids = joint_ids
        names = self._asset.joint_names
        selected = range(len(names)) if isinstance(joint_ids, slice) else joint_ids.tolist()
        self._joint_names = [names[i] for i in selected]
        # keys are fixed for the run, so build them once
        self._rms_keys = [f"Torque/rms_{name}" for name in self._joint_names]
        self._sat_keys = [f"Torque/sat_frac_{name}" for name in self._joint_names]

    def __call__(self, env: ManagerBasedRLEnv, env_ids: Sequence[int] | None, asset_cfg: SceneEntityCfg) -> None:
        applied = self._asset.data.applied_torque.torch[:, self._joint_ids]
        computed = self._asset.data.computed_torque.torch[:, self._joint_ids]
        # ``applied = clip(computed, +/- effort_limit)``, so any gap is saturation
        saturated = (computed - applied).abs() > 1e-6

        per_joint_rms = applied.square().mean(dim=0).sqrt()
        per_joint_sat = saturated.float().mean(dim=0)
        totals = torch.stack((applied.square().mean().sqrt(), computed.square().mean().sqrt()))
        # one device sync per step rather than one per joint
        values = torch.cat((per_joint_rms, per_joint_sat, totals)).tolist()

        n = len(self._joint_names)
        log = dict(zip(self._rms_keys, values[:n]))
        log.update(zip(self._sat_keys, values[n : 2 * n]))
        log["Torque/rms_applied_all"] = values[2 * n]
        log["Torque/rms_computed_all"] = values[2 * n + 1]
        env.extras.setdefault("log", {}).update(log)


class log_joint_velocity_stats(ManagerTermBase):
    """Log per-joint velocity statistics to ``extras["log"]``.

    The ``abnormal`` termination fires when any joint exceeds
    :attr:`~isaaclab.assets.ArticulationData.soft_joint_vel_limits`, but it reports a single
    boolean per environment, so neither the joint responsible nor the headroom on the others is
    observable. This term reports both, and contributes nothing to the MDP.

    Register it as a global ``interval`` event with ``interval_range_s=(0.0, 0.0)`` so it runs
    once per environment step:

    * ``JointVel/rms_<joint>`` -- RMS joint velocity [rad/s or m/s, depending on joint type]
    * ``JointVel/util_<joint>`` -- that RMS as a fraction of the joint's soft velocity limit;
      1.0 means the joint is riding the limit on average
    * ``JointVel/frac_over_limit_<joint>`` -- fraction of environments past the limit, i.e. the
      per-joint decomposition of what trips ``abnormal``
    * ``JointVel/max_util_<joint>`` -- the single worst environment's velocity as a fraction of
      the limit. The RMS and fraction-over-limit are averages across environments, so a brief
      excursion in one environment -- enough to trip ``abnormal``, which is a per-episode rate --
      can round to zero in both. This is the metric that shows it.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset: Articulation = env.scene[asset_cfg.name]
        joint_ids = asset_cfg.joint_ids
        if isinstance(joint_ids, list):
            joint_ids = torch.tensor(joint_ids, dtype=torch.long, device=env.device)
        self._joint_ids = joint_ids
        names = self._asset.joint_names
        selected = range(len(names)) if isinstance(joint_ids, slice) else joint_ids.tolist()
        self._joint_names = [names[i] for i in selected]
        self._rms_keys = [f"JointVel/rms_{name}" for name in self._joint_names]
        self._util_keys = [f"JointVel/util_{name}" for name in self._joint_names]
        self._over_keys = [f"JointVel/frac_over_limit_{name}" for name in self._joint_names]
        self._maxutil_keys = [f"JointVel/max_util_{name}" for name in self._joint_names]

    def __call__(self, env: ManagerBasedRLEnv, env_ids: Sequence[int] | None, asset_cfg: SceneEntityCfg) -> None:
        vel = self._asset.data.joint_vel.torch[:, self._joint_ids]
        # the same limit the ``abnormal`` termination compares against
        limits = self._asset.data.soft_joint_vel_limits.torch[:, self._joint_ids]

        ratio = vel.abs() / limits.clamp_min(1e-9)

        per_joint_rms = vel.square().mean(dim=0).sqrt()
        per_joint_util = per_joint_rms / limits.mean(dim=0).clamp_min(1e-9)
        per_joint_over = (vel.abs() > limits).float().mean(dim=0)
        per_joint_max_util = ratio.amax(dim=0)
        totals = torch.stack(
            (
                vel.square().mean().sqrt(),
                (vel.abs() > limits).float().mean(),
                ratio.amax(),
            )
        )
        values = torch.cat((per_joint_rms, per_joint_util, per_joint_over, per_joint_max_util, totals)).tolist()

        n = len(self._joint_names)
        log = dict(zip(self._rms_keys, values[:n]))
        log.update(zip(self._util_keys, values[n : 2 * n]))
        log.update(zip(self._over_keys, values[2 * n : 3 * n]))
        log.update(zip(self._maxutil_keys, values[3 * n : 4 * n]))
        log["JointVel/rms_all"] = values[4 * n]
        log["JointVel/frac_over_limit_all"] = values[4 * n + 1]
        log["JointVel/max_util_all"] = values[4 * n + 2]
        env.extras.setdefault("log", {}).update(log)


class log_action_stats(ManagerTermBase):
    """Log per-joint policy action statistics to ``extras["log"]``.

    The ``action_l2`` reward reduces the action to ``sum(a^2)`` over the whole vector, so neither
    the per-joint distribution nor the tail is observable. Both matter when an action term maps
    joints through different scales: the joint that saturates first is the one whose
    ``stiffness * scale`` is largest relative to its effort limit, not the one with the largest
    action. Contributes nothing to the MDP.

    * ``Action/rms_<i>`` -- RMS action for action-vector index ``i``
    * ``Action/max_abs_<i>`` -- the worst single environment's ``|action|``
    * ``Action/rms_all`` / ``Action/max_abs_all`` -- across the whole action vector
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # the action manager does not exist yet when event terms are constructed, so the
        # action dimension is resolved on first call instead
        self._n: int | None = None
        self._rms_keys: list[str] = []
        self._max_keys: list[str] = []

    def __call__(self, env: ManagerBasedRLEnv, env_ids: Sequence[int] | None) -> None:
        act = env.action_manager.action
        if self._n is None:
            self._n = act.shape[1]
            self._rms_keys = [f"Action/rms_{i}" for i in range(self._n)]
            self._max_keys = [f"Action/max_abs_{i}" for i in range(self._n)]
        per_rms = act.square().mean(dim=0).sqrt()
        per_max = act.abs().amax(dim=0)
        totals = torch.stack((act.square().mean().sqrt(), act.abs().amax()))
        values = torch.cat((per_rms, per_max, totals)).tolist()

        n = self._n
        log = dict(zip(self._rms_keys, values[:n]))
        log.update(zip(self._max_keys, values[n : 2 * n]))
        log["Action/rms_all"] = values[2 * n]
        log["Action/max_abs_all"] = values[2 * n + 1]
        env.extras.setdefault("log", {}).update(log)
