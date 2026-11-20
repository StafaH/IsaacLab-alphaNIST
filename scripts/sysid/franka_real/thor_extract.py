#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run on franka-thor. Cut one run's rows out of franka-interface's 1 kHz logs by byte range and keep
the columns needed for sysid. Standard library only.

  robot_state_data_N.txt  (header: name(count),... ; 'info: ...' lines mark skill starts)
  command_data_N.txt      (sysid-logging patch; plain CSV header)

Outputs in --out: state_1khz.csv, command_1khz.csv, skill_info.txt, extract.json
"""

import argparse
import json
import os
import re

STATE_FIELDS = [
    "time_since_skill_started",
    "robot_time",
    "robot_mode",
    "control_command_success_rate",
    "q",
    "q_d",
    "dq",
    "dq_d",
    "tau_J",
    "tau_J_d",
    "dtau_J",
    "theta",
    "dtheta",
    "tau_ext_hat_filtered",
    "joint_contact",
    "joint_collision",
    "cartesian_contact",
    "cartesian_collision",
    "current_errors",
    "last_motion_errors",
]
LOAD_FIELDS = ["m_ee", "I_ee", "F_x_Cee", "m_load", "I_load", "F_x_Cload", "m_total", "I_total", "F_x_Ctotal"]


def parse_header(line):
    cols, idx = {}, 0
    for tok in line.strip().strip(",").split(","):
        m = re.fullmatch(r"(\w+)\((\d+)\)", tok)
        name, n = (m.group(1), int(m.group(2))) if m else (tok, 1)
        cols[name] = (idx, n)
        idx += n
    return cols, idx


def read_range(path, start, end):
    with open(path, "rb") as f:
        header = f.readline().decode()
        f.seek(start)
        data = f.read(max(0, end - start)).decode(errors="replace")
    lines = data.split("\n")
    if start > 0:
        lines = lines[1:]  # first line may be partial
    if lines and not data.endswith("\n"):
        lines = lines[:-1]  # last line may be partial
    return header, [ln for ln in lines if ln]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--state-file", required=True)
    p.add_argument("--cmd-file", required=True)
    p.add_argument("--state-range", type=int, nargs=2, required=True)
    p.add_argument("--cmd-range", type=int, nargs=2, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=False)

    header, lines = read_range(a.state_file, *a.state_range)
    cols, width = parse_header(header)
    missing = [f for f in STATE_FIELDS if f not in cols]
    if missing:
        raise SystemExit(f"state log lacks fields {missing}")
    out_names = []
    for f in STATE_FIELDS:
        i, n = cols[f]
        out_names += [f] if n == 1 else [f"{f}_{k}" for k in range(n)]
    info, n_rows, bad = [], 0, 0
    load = None
    with open(os.path.join(a.out, "state_1khz.csv"), "w") as out:
        out.write(",".join(out_names) + "\n")
        for ln in lines:
            if ln.startswith("info:"):
                info.append(ln)
                continue
            v = ln.split(",")
            if len(v) != width:
                bad += 1
                continue
            row = []
            for f in STATE_FIELDS:
                i, n = cols[f]
                row += v[i : i + n]
            out.write(",".join(row) + "\n")
            n_rows += 1
            if load is None:
                load = {
                    f: [float(x) for x in v[cols[f][0] : cols[f][0] + cols[f][1]]] for f in LOAD_FIELDS if f in cols
                }
    with open(os.path.join(a.out, "skill_info.txt"), "w") as f:
        f.write("\n".join(info) + ("\n" if info else ""))

    cheader, clines = read_range(a.cmd_file, *a.cmd_range)
    cwidth = len(cheader.strip().split(","))
    n_cmd = 0
    with open(os.path.join(a.out, "command_1khz.csv"), "w") as out:
        out.write(cheader if cheader.endswith("\n") else cheader + "\n")
        for ln in clines:
            if ln.startswith("time_since_skill_started"):
                continue  # header repeated after a logger restart
            if len(ln.split(",")) == cwidth:
                out.write(ln + "\n")
                n_cmd += 1

    meta = {
        "state_rows": n_rows,
        "state_bad_rows": bad,
        "state_width": width,
        "command_rows": n_cmd,
        "skill_info_lines": len(info),
        "load_params_first_row": load,
        "state_range": a.state_range,
        "cmd_range": a.cmd_range,
        "state_file": a.state_file,
        "cmd_file": a.cmd_file,
    }
    with open(os.path.join(a.out, "extract.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("state_rows", "state_bad_rows", "command_rows", "skill_info_lines")}))


if __name__ == "__main__":
    main()
