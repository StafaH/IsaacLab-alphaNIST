# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline Panda flange path generation for the held-out redundancy experiment."""

import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def redundancy_paths(
    home: tuple[float, ...],
    bounds: tuple[tuple[float, float], ...],
    duration: float,
    hz: int,
) -> Iterator[tuple[float, list[tuple[float, ...]]]]:
    """Sample one timed flange path with two fixed J3 angles and verify the resulting poses."""
    urdf = Path(__file__).resolve().parents[2] / "source/isaaclab/isaaclab/controllers/config/data/lula_franka_gen.urdf"
    joints = {joint.attrib["name"]: joint for joint in ET.parse(urdf).getroot().findall("joint")}
    origins = []
    for i in range(1, 9):
        origin = joints[f"panda_joint{i}"].find("origin")
        xyz = np.fromstring(origin.attrib["xyz"], sep=" ")
        rpy = np.fromstring(origin.attrib["rpy"], sep=" ")
        origins.append((xyz, Rotation.from_euler("xyz", rpy).as_matrix()))

    def flange(q, joint_count=8):
        position = np.zeros((*q.shape[:-1], 3))
        rotation = np.broadcast_to(np.eye(3), (*q.shape[:-1], 3, 3))
        for i, (xyz, fixed_rotation) in enumerate(origins[:joint_count]):
            position += rotation @ xyz
            rotation = rotation @ fixed_rotation
            if i < 7:
                angle = q[..., i]
                joint_rotation = Rotation.from_rotvec(angle[..., None] * np.array([0.0, 0.0, 1.0])).as_matrix()
                rotation = rotation @ joint_rotation
        return position, rotation

    nominal = np.asarray((0.0, 0.48, 0.0, -1.95, 0.0, 1.7, 0.0))
    start, orientation = flange(nominal)
    translation = np.array([0.04, 0.02, 0.0])
    path_nodes = np.linspace(0, 1, 17)
    times = np.arange(round(duration * hz) + 1) / hz
    progress = np.sin(np.pi * times / duration) ** 2
    free = [0, 1, 3, 4, 5, 6]
    limits = np.asarray(bounds)[free].T

    previous_elbow = None
    for elbow_angle in (-0.35, 0.35):
        q = nominal.copy()
        q[2] = elbow_angle
        nodes = []
        for fraction in path_nodes:
            target = start + fraction * translation

            def residual(angles):
                q[free] = angles
                point, frame = flange(q)
                return np.concatenate((point - target, Rotation.from_matrix(orientation.T @ frame).as_rotvec()))

            solution = least_squares(residual, q[free], bounds=limits, gtol=1e-12)
            if not solution.success or np.linalg.norm(solution.fun) > 1e-7:
                raise ValueError(f"Could not solve the Panda flange path at J3={elbow_angle}, progress={fraction}")
            q[free] = solution.x
            nodes.append(q.copy())

        arm = CubicSpline(path_nodes, np.asarray(nodes), axis=0)(progress)
        arm[-1] = arm[0]
        points, frames = flange(arm)
        position_error = np.linalg.norm(points - (start + progress[:, None] * translation), axis=1).max()
        angle_error = Rotation.from_matrix(orientation.T @ frames).magnitude().max()
        if position_error > 1e-5 or angle_error > 1e-5:
            raise ValueError(f"Flange path interpolation error: {position_error:g} m, {angle_error:g} rad")
        elbow, _ = flange(arm, joint_count=4)
        if previous_elbow is not None:
            separation = np.linalg.norm(elbow - previous_elbow, axis=1).min()
            if separation < 0.05:
                raise ValueError(f"Elbow configurations only separate by {separation:g} m")
        previous_elbow = elbow
        yield elbow_angle, [(*row, *home[7:]) for row in arm.tolist()]
