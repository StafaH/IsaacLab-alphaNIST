# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Recorded-reference CPU controller over the MR's standalone native model."""

import ctypes as C
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReferenceController:
    def __init__(self, library, profile, model, model_sha256=None):
        self.handle = None
        xml = Path(model).read_bytes()
        if sha256(model) != (model_sha256 or profile["files"][profile["model_file"]]):
            raise ValueError("URDF SHA256 mismatch")
        joint_names = profile["joint_names"]
        if len(joint_names) != 7 or len(set(joint_names)) != 7:
            raise ValueError("Seven distinct recorded arm joints required")
        names = (C.c_char_p * 7)(*[name.encode() for name in joint_names])
        self.lib = C.CDLL(str(Path(library).resolve()))
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        diagnostic = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
        self.lib.srl_create.argtypes = [C.c_char_p, C.POINTER(C.c_char_p), C.c_char_p, C.c_double, array]
        self.lib.srl_create.restype = C.c_void_p
        self.lib.srl_destroy.argtypes = [C.c_void_p]
        self.lib.srl_destroy.restype = None
        self.lib.srl_error.restype = C.c_char_p
        self.lib.srl_reset.argtypes = [C.c_void_p, array]
        self.lib.srl_reset.restype = C.c_int
        limits = np.ascontiguousarray(profile["effort_limits_nm"], dtype=np.float64)
        if limits.shape != (7,) or not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError("Seven finite positive effort limits required")
        self.handle = self.lib.srl_create(xml, names, profile["flange_frame"].encode(), profile["tcp_offset_m"], limits)
        if not self.handle:
            raise RuntimeError(self.lib.srl_error().decode())
        self.lib.plant_step_reference.argtypes = [C.c_void_p] + [array] * 6 + [C.c_double, array, array, diagnostic]
        self.lib.plant_step_reference.restype = C.c_int
        self.lib.plant_model_pose.argtypes = [C.c_void_p, array, array]
        self.lib.plant_model_pose.restype = C.c_int
        self.lib.plant_srl_version.restype = C.c_char_p
        self.lib.plant_srl_library.restype = C.c_char_p
        version = self.lib.plant_srl_version().decode()
        if not version.startswith("0.12.0"):
            raise ValueError(f"Unsupported SRL controller version: {version}")
        srl = Path(self.lib.plant_srl_library().decode()).resolve()
        self.provenance = {
            "backend": "cpu",
            "dtype": "float64",
            "srl_version": version,
            "srl_sha256": sha256(srl),
            "wrapper_sha256": sha256(library),
            "sources": json.loads(Path(library).with_name("source-manifest.json").read_text()),
            "reference_mode": profile["reference_controller"],
        }
        if self.provenance["sources"]["srl_source_revision"] != profile["controller_source_revision"]:
            raise ValueError("Native build does not use the robot profile's pinned SRL source")

    def model_pose(self, q):
        q = np.ascontiguousarray(q, dtype=np.float64)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("Expected seven finite joints")
        pose = np.empty(7)
        if self.lib.plant_model_pose(self.handle, q, pose):
            raise RuntimeError(self.lib.srl_error().decode())
        return pose

    def step(self, q, dq, pose, target_pose, dt, velocity=None, acceleration=None):
        inputs = [
            np.ascontiguousarray(value, dtype=np.float64)
            for value in (
                q,
                dq,
                pose,
                target_pose,
                np.zeros(6) if velocity is None else velocity,
                np.zeros(6) if acceleration is None else acceleration,
            )
        ]
        if [value.shape for value in inputs] != [(7,)] * 4 + [(6,)] * 2:
            raise ValueError("Invalid reference-controller input shapes")
        if not all(np.isfinite(value).all() for value in inputs) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Nonfinite controller input or invalid period")
        for value in inputs[2:4]:
            if abs(np.linalg.norm(value[3:]) - 1) > 1e-5:
                raise ValueError("Expected unit XYZW quaternion")
        raw, filtered = np.empty(7), np.empty(7)
        diagnostics = np.empty(3, dtype=np.uint64)
        if self.lib.plant_step_reference(self.handle, *inputs, float(dt), raw, filtered, diagnostics):
            raise RuntimeError(self.lib.srl_error().decode())
        return {
            "unfiltered": raw,
            "torque": filtered,
            "status": int(diagnostics[0]),
            "stopped": bool(diagnostics[1]),
            "saturation_ticks": int(diagnostics[2]),
        }

    def reset(self, qref):
        qref = np.ascontiguousarray(qref, dtype=np.float64)
        if qref.shape != (7,) or not np.isfinite(qref).all():
            raise ValueError("Invalid qref")
        if self.lib.srl_reset(self.handle, qref):
            raise RuntimeError(self.lib.srl_error().decode())

    def close(self):
        if self.handle:
            self.lib.srl_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()
