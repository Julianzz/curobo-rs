# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

"""Display the 90-degree side grasp pose for the portable bottle in MuJoCo."""

import argparse
import math
import time
from pathlib import Path

import curobo_py
import mujoco
import mujoco.viewer

import mujoco_pour
from mujoco_replay import GRIPPER_CLOSED, PIPER_HOME, build_mjcf


SIDE_GRASP = (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0)
BOTTLE_POSE = (0.50, 0.05, 0.06, 1.0, 0.0, 0.0, 0.0)


def main() -> int:
    """Open a viewer showing the stock-pad 90-degree side grasp."""
    parser = argparse.ArgumentParser(description="Display a 90-degree bottle side grasp")
    parser.add_argument("--viewer-delay", type=float, default=0.01)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[4]
    piper_assets = repo.parent / "RoboTwin" / "assets" / "embodiments" / "piper"
    urdf_path = piper_assets / "urdf" / "piper_description.urdf"
    robot_yaml = Path(__file__).resolve().parent / "piper_fingers.yml"

    robot = curobo_py.Robot(str(robot_yaml), str(piper_assets))
    joint_names = robot.joint_names
    tool_frame = robot.tool_frames[0]

    mujoco_pour.KETTLE_SOURCE_POSE = BOTTLE_POSE
    target = (BOTTLE_POSE[0] - 0.1103, BOTTLE_POSE[1], BOTTLE_POSE[2])
    solution = robot.solve_ik(tool_frame, [*target, *SIDE_GRASP], seed=list(PIPER_HOME))
    if not solution.success:
        best_positions = None
        best_reach = -1.0
        for q2 in [index * 0.10 for index in range(32)]:
            for q3 in [-2.60 + index * 0.10 for index in range(27)]:
                candidate = [0.0, q2, q3, 0.0, 0.0, 0.0]
                pose = robot.forward(candidate)[tool_frame]
                reach = math.hypot(float(pose[0]), float(pose[1]))
                if reach > best_reach:
                    best_reach = reach
                    best_positions = candidate
        solution = type(
            "MaxReach",
            (),
            {"success": True, "positions": best_positions},
        )()
        print(f"max reach: {best_reach:.4f} m")

    xml = build_mjcf(
        urdf_path,
        joint_names,
        tool_frame,
        boxes=(),
        arm_actuators=True,
        arm_kp=2000.0,
        arm_kv=100.0,
        arm_force=1500.0,
    )
    xml = xml.replace(
        '<mujoco model="curobo_replay">',
        '<mujoco model="curobo_replay">\n  <size memory="128M"/>',
    )
    xml = xml.replace("  </worldbody>", mujoco_pour.kettle_cup_water_xml() + "  </worldbody>")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    for name, value in zip(joint_names, solution.positions):
        data.joint(name).qpos[0] = value
    for name in ("joint7", "joint8"):
        data.joint(name).qpos[0] = GRIPPER_CLOSED
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.30, 0.05, 0.08]
        viewer.cam.distance = 0.70
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -25
        print("90-degree side grasp viewer opened; close the MuJoCo window to exit")
        while viewer.is_running():
            viewer.sync()
            time.sleep(args.viewer_delay)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
