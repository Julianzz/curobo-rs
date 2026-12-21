# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

"""Hang a cup on a rack with a curobo_py plan replayed in MuJoCo."""

import argparse
import math
import time
from pathlib import Path

import curobo_py
import mujoco
import mujoco.viewer
from mujoco_replay import (
    GRIPPER_JOINTS,
    GRIPPER_OPEN,
    MAX_JOINT_STEP,
    PIPER_HOME,
    SETTLE_STEPS,
    SIM_SUBSTEPS,
    build_mjcf,
    densify_segment,
    grasp_contact,
    load_start,
    site_quaternion,
)
from mujoco_stack import (
    POST_SETTLE_STEPS,
    STACK_GRIPPER_CLOSED,
    STACK_PAD_SIZE,
    VIEWER_HOLD_FRAMES,
    add_grasp_rows,
    next_grip_target,
    plan_cycle,
    solve_waypoints,
    step_actuated,
)

TABLE_POSE = (0.35, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0)
TABLE_DIMS = (0.60, 0.60, 0.10)
CUP_RADIUS = 0.024
CUP_HALF_HEIGHT = 0.04
CUP_SOURCE_POSE = (0.30, -0.10, 0.04, 1.0, 0.0, 0.0, 0.0)
CUP_TARGET_POSE = (0.34, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0)
RACK_BASE_POSE = (0.41, 0.10, 0.005, 1.0, 0.0, 0.0, 0.0)
RACK_BASE_DIMS = (0.10, 0.10, 0.01)
RACK_POST_POSE = (0.41, 0.10, 0.125, 1.0, 0.0, 0.0, 0.0)
RACK_POST_DIMS = (0.03, 0.03, 0.24)
RACK_PEG_X = 0.376
RACK_PEG_Z = 0.11
RACK_PEG_START_Y = 0.10
RACK_PEG_END_Y = -0.08
RACK_PEG_POSE = (
    RACK_PEG_X,
    (RACK_PEG_START_Y + RACK_PEG_END_Y) * 0.5,
    RACK_PEG_Z,
    1.0,
    0.0,
    0.0,
    0.0,
)
RACK_PEG_DIMS = (0.016, RACK_PEG_START_Y - RACK_PEG_END_Y, 0.016)
STAGE_XYZ = {
    "approach": (0.30, -0.10, 0.21),
    "grasp": (0.30, -0.10, 0.15),
    "lift": (0.30, -0.10, 0.23),
    "transfer": (0.34, -0.10, 0.23),
    "place": (0.34, 0.0, 0.23),
    "retreat": (0.30, 0.0, 0.23),
}
CUP_SOURCE_Z = CUP_SOURCE_POSE[2]


def cup_and_rack_xml() -> str:
    """Return the free cup and static rack worldbody fragment."""
    return f"""
    <body name="cup" pos="{CUP_SOURCE_POSE[0]} {CUP_SOURCE_POSE[1]} {CUP_SOURCE_POSE[2]}">
      <freejoint name="cup_free"/>
      <geom name="cup_body" type="cylinder" pos="0 0 0" size="{CUP_RADIUS} {CUP_HALF_HEIGHT}"
        rgba="0.15 0.55 0.65 1" density="700" friction="1.0 0.05 0.005"
        condim="3" solref="0.004 1" solimp="0.9 0.95 0.001"
        contype="1" conaffinity="1"/>
      <geom name="cup_inner" type="cylinder" pos="0 0 {CUP_HALF_HEIGHT - 0.001}" size="0.021 0.0005"
        rgba="0.04 0.18 0.22 1" density="0" contype="0" conaffinity="0"/>
      <geom name="cup_handle_top" type="capsule" fromto="0.026 0 0.025 0.050 0 0.025" size="0.006"
        rgba="0.15 0.55 0.65 1" density="0" friction="1.0 0.05 0.005"
        condim="3" solref="0.004 1" solimp="0.9 0.95 0.001"
        contype="1" conaffinity="1"/>
      <geom name="cup_handle_bottom" type="capsule" fromto="0.026 0 -0.025 0.050 0 -0.025" size="0.006"
        rgba="0.15 0.55 0.65 1" density="0" friction="1.0 0.05 0.005"
        condim="3" solref="0.004 1" solimp="0.9 0.95 0.001"
        contype="1" conaffinity="1"/>
      <geom name="cup_handle_outer" type="capsule" fromto="0.050 0 -0.025 0.050 0 0.025" size="0.006"
        rgba="0.15 0.55 0.65 1" density="0" friction="1.0 0.05 0.005"
        condim="3" solref="0.004 1" solimp="0.9 0.95 0.001"
        contype="1" conaffinity="1"/>
    </body>
    <body name="rack">
      <geom name="rack_base" type="box" pos="{RACK_BASE_POSE[0]} {RACK_BASE_POSE[1]} {RACK_BASE_POSE[2]}"
        size="0.05 0.05 0.005" rgba="0.35 0.22 0.12 1" friction="0.8 0.05 0.005"
        solref="0.004 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
      <geom name="rack_post" type="cylinder" pos="{RACK_POST_POSE[0]} {RACK_POST_POSE[1]} {RACK_POST_POSE[2]}"
        size="0.008 0.08" rgba="0.45 0.28 0.15 1" density="0" friction="1.0 0.05 0.005"
        solref="0.004 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
      <geom name="rack_arm" type="capsule" fromto="{RACK_POST_POSE[0]} {RACK_POST_POSE[1]} {RACK_PEG_Z} {RACK_PEG_X} {RACK_POST_POSE[1]} {RACK_PEG_Z}"
        size="0.006" rgba="0.45 0.28 0.15 1" density="0" friction="1.0 0.05 0.005"
        solref="0.004 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
      <geom name="rack_peg" type="capsule" fromto="{RACK_PEG_X} {RACK_PEG_START_Y} {RACK_PEG_Z} {RACK_PEG_X} {RACK_PEG_END_Y} {RACK_PEG_Z}"
        size="0.006" rgba="0.75 0.5 0.2 1" density="0" friction="1.0 0.05 0.005"
        solref="0.004 1" solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>
    </body>
"""


def make_scene() -> curobo_py.Scene:
    """Build the planner scene with the table, rack, and source cup."""
    scene = curobo_py.Scene()
    scene.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
    scene.add_cuboid("rack_base", RACK_BASE_POSE, RACK_BASE_DIMS)
    scene.add_cuboid("rack_post", RACK_POST_POSE, RACK_POST_DIMS)
    scene.add_cuboid("rack_peg", RACK_PEG_POSE, RACK_PEG_DIMS)
    return scene


def object_contact(model: mujoco.MjModel, data: mujoco.MjData, first: str, second: str) -> bool:
    """Return True when two named geom families are in contact."""
    for contact in data.contact[: data.ncon]:
        first_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or ""
        second_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or ""
        names = first_name + " " + second_name
        if first in names and second in names:
            return True
    return False


def replay(args: argparse.Namespace) -> int:
    """Plan the cup pick-and-hang motion and replay it in MuJoCo."""
    repo = Path(__file__).resolve().parents[4]
    piper_assets = repo.parent / "RoboTwin" / "assets" / "embodiments" / "piper"
    robot_yaml = args.robot_yaml or Path(__file__).resolve().parent / "piper_fingers.yml"
    assets_root = args.assets_root or piper_assets
    urdf_path = args.urdf or piper_assets / "urdf" / "piper_description.urdf"

    robot = curobo_py.Robot(str(robot_yaml), str(assets_root))
    joint_names = robot.joint_names
    tool_frame = args.tool_frame or robot.tool_frames[0]
    start = (
        load_start(args.joint_state, len(joint_names))
        if args.joint_state is not None
        else list(PIPER_HOME)
    )
    if len(start) != len(joint_names):
        raise ValueError(f"start has {len(start)} joints, robot has {len(joint_names)}")

    scene = make_scene()
    robot.update_scene(scene)
    planner = curobo_py.Planner(robot, scene)
    waypoints = solve_waypoints(
        robot,
        tool_frame,
        start,
        STAGE_XYZ,
        "cup",
        joint_names,
    )
    stage_steps: list[str] = []
    stage_rows: list[tuple[str, list[float]]] = [("home", start)]
    stage_rows.extend(plan_cycle(planner, joint_names, start, waypoints, stage_steps))
    add_grasp_rows(stage_rows, "cup")
    return_start = stage_rows[-1][1]
    return_plan = planner.plan_cspace(return_start, start)
    if not return_plan.success:
        raise RuntimeError(f"cspace planning failed return: {return_plan.status}")
    if return_plan.joint_names != joint_names:
        raise RuntimeError("planner joint names differ from robot on return")
    if len(return_plan.positions) % len(joint_names) != 0:
        raise RuntimeError("planner positions are not joint-major on return")
    stage_steps.append(f"retreat_cup->return:{len(return_plan.positions) // len(joint_names)}")
    for row in densify_segment(
        return_start, start, return_plan.positions, len(joint_names), MAX_JOINT_STEP
    ):
        stage_rows.append(("return", row))

    row_stages = [stage for stage, _ in stage_rows]
    rows = [row for _, row in stage_rows]
    tool_poses = [robot.forward(row)[tool_frame] for row in rows]
    path_points = [
        (stage, pose[:3])
        for index, ((stage, _), pose) in enumerate(zip(stage_rows, tool_poses))
        if index % 2 == 0 or index == len(stage_rows) - 1
    ]
    start_point = tool_poses[0][:3]
    target_point = CUP_TARGET_POSE[:3]
    xml = build_mjcf(
        urdf_path,
        joint_names,
        tool_frame,
        path_points,
        target_point,
        start_point,
        boxes=(),
        gripper_force=10.0,
        gripper_kp=1000.0,
        pad_shape="box",
        pad_size=STACK_PAD_SIZE,
        pad_friction="1.0 0.05 0.005",
        pad_solref="0.01 1",
        pad_solimp="0.9 0.95 0.001",
        box_friction="1.0 0.05 0.005",
        table_friction="0.8 0.05 0.005",
        arm_actuators=True,
        arm_kp=2000.0,
        arm_kv=100.0,
        arm_force=1500.0,
    )
    xml = xml.replace("  </worldbody>", cup_and_rack_xml() + "  </worldbody>")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    mujoco_joints = []
    for name in joint_names:
        try:
            mujoco_joints.append(data.joint(name))
        except Exception as error:
            raise RuntimeError(f"MuJoCo model is missing joint {name}") from error
    site = data.site(tool_frame)
    gripper_mj = []
    for name in GRIPPER_JOINTS:
        try:
            gripper_mj.append(data.joint(name))
        except Exception as error:
            raise RuntimeError(f"MuJoCo model is missing gripper joint {name}") from error
    cup_joint = data.joint("cup_free")
    cup_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cup_free")
    cup_dof = model.jnt_dofadr[cup_joint_id]
    model.dof_damping[cup_dof : cup_dof + 6] = 0.1

    actuator_ids = []
    for name in ("joint7_ctrl", "joint8_ctrl"):
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator_id < 0:
            raise RuntimeError(f"MuJoCo model is missing actuator {name}")
        actuator_ids.append(actuator_id)
    arm_actuator_ids = []
    for name in joint_names:
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{name}_ctrl")
        if actuator_id < 0:
            raise RuntimeError(f"MuJoCo model is missing arm actuator {name}_ctrl")
        arm_actuator_ids.append(actuator_id)

    def reset_sim() -> None:
        """Reset the arm, gripper, and cup, then settle."""
        for joint, value in zip(mujoco_joints, start):
            joint.qpos = float(value)
            joint.qvel[0] = 0.0
        for joint in gripper_mj:
            joint.qpos = GRIPPER_OPEN
            joint.qvel[0] = 0.0
        cup_joint.qpos[:7] = CUP_SOURCE_POSE
        cup_joint.qvel[:6] = 0.0
        for actuator_id in actuator_ids:
            data.ctrl[actuator_id] = GRIPPER_OPEN
        for actuator_id, value in zip(arm_actuator_ids, start):
            data.ctrl[actuator_id] = float(value)
        mujoco.mj_forward(model, data)
        for _ in range(SETTLE_STEPS):
            for actuator_id, value in zip(arm_actuator_ids, start):
                data.ctrl[actuator_id] = float(value)
            for actuator_id in actuator_ids:
                data.ctrl[actuator_id] = GRIPPER_OPEN
            mujoco.mj_step(model, data)

    max_position_error = 0.0
    min_quaternion_dot = 1.0
    reset_sim()
    grip_target = GRIPPER_OPEN
    contact_latched = False
    contact_finger_qpos = None
    first_contact = None
    first_lift = row_stages.index("lift_cup")
    max_cup_z = float(cup_joint.qpos[2])
    max_z_before_contact = float(cup_joint.qpos[2])
    last_stage = None
    for index, row in enumerate(rows):
        stage = row_stages[index]
        step_actuated(
            model,
            data,
            arm_actuator_ids,
            actuator_ids,
            row,
            grip_target,
            SIM_SUBSTEPS,
        )
        expected = tool_poses[index]
        position_error = math.dist(site.xpos.tolist(), expected[:3])
        actual_quat = site_quaternion(site)
        quaternion_dot = abs(sum(a * b for a, b in zip(actual_quat, expected[3:])))
        max_position_error = max(max_position_error, position_error)
        min_quaternion_dot = min(min_quaternion_dot, quaternion_dot)
        check_contact = stage.startswith(("grasp_", "hold_", "lift_", "transfer_", "place_"))
        contact = grasp_contact(model, data, "cup_body") if check_contact else False
        contact_latched = contact_latched or contact
        cup_z = float(cup_joint.qpos[2])
        max_cup_z = max(max_cup_z, cup_z)
        if first_contact is None:
            max_z_before_contact = max(max_z_before_contact, cup_z)
            if contact:
                first_contact = index
        if contact and contact_finger_qpos is None:
            contact_finger_qpos = 0.5 * (
                float(gripper_mj[0].qpos[0]) + float(gripper_mj[1].qpos[0])
            )
        grip_target = next_grip_target(stage, contact_latched, contact_finger_qpos, grip_target)
        if args.trace and (stage != last_stage or index % 50 == 0):
            cup_xyz = [round(float(value), 5) for value in cup_joint.qpos[:3]]
            handle_contact = object_contact(model, data, "cup_handle", "rack_peg")
            print(
                f"trace row={index} stage={stage} cup_xyz={cup_xyz} "
                f"handle_on_peg={handle_contact} grip={grip_target:.5f}"
            )
            last_stage = stage
    step_actuated(
        model,
        data,
        arm_actuator_ids,
        actuator_ids,
        rows[-1],
        GRIPPER_OPEN,
        POST_SETTLE_STEPS,
    )

    final_expected = robot.forward(rows[-1])[tool_frame]
    cup_final = [float(value) for value in cup_joint.qpos[:3]]
    handle_on_peg = object_contact(model, data, "cup_handle", "rack_peg")
    cup_on_table = object_contact(model, data, "cup_body", "table")
    cup_hanging = cup_final[2] > CUP_SOURCE_Z + 0.03 and handle_on_peg and not cup_on_table
    cup_lifted = max_cup_z > CUP_SOURCE_Z + 0.03
    contact_before_lift = first_contact is not None and first_contact < first_lift
    cup_stayed_down = max_z_before_contact <= CUP_SOURCE_Z + 0.005
    passed = (
        max_position_error <= args.position_tolerance
        and min_quaternion_dot >= args.quaternion_tolerance
        and cup_lifted
        and cup_hanging
        and contact_before_lift
        and cup_stayed_down
    )
    print(f"curobo_py: {len(joint_names)} joints, tool={tool_frame}")
    print(f"cup: radius={CUP_RADIUS}, half_height={CUP_HALF_HEIGHT}")
    print(f"gripper: {len(gripper_mj)} joints, open={GRIPPER_OPEN}, closed={STACK_GRIPPER_CLOSED}")
    print(f"stages: {' '.join(stage_steps)}")
    print(f"planned_segments={len(stage_steps)}")
    print(f"path_segments={max(len(path_points) - 1, 0)}")
    print(f"waypoints={len(rows)}")
    print(f"start_point={[round(value, 6) for value in start_point]}")
    print(f"cup_target={[round(value, 6) for value in target_point]}")
    print(f"grasp_wrist={[round(value, 6) for value in STAGE_XYZ['grasp']]}")
    print(f"place_wrist={[round(value, 6) for value in STAGE_XYZ['place']]}")
    print(f"cup_source={[round(value, 6) for value in CUP_SOURCE_POSE[:3]]}")
    print(f"cup_final={[round(value, 6) for value in cup_final]}")
    print(f"max_cup_z={max_cup_z:.6g}")
    print(f"cup_lifted={cup_lifted}")
    print(f"cup_hanging={cup_hanging}")
    print(f"handle_on_peg={handle_on_peg}")
    print(f"cup_on_table={cup_on_table}")
    print(f"cup_stayed_down={cup_stayed_down}")
    print("grasp_mode=friction-only")
    print(f"contact_step={first_contact}")
    print(f"first_lift_step={first_lift}")
    print(f"cup_z_before_contact={max_z_before_contact:.6g}")
    print(f"mujoco: joints={len(mujoco_joints)}, timestep={model.opt.timestep}")
    print(f"max_position_error_m={max_position_error:.9g}")
    print(f"min_abs_quaternion_dot={min_quaternion_dot:.9g}")
    print(f"final_tool_xyz={[round(value, 9) for value in site.xpos.tolist()]}")
    print(f"expected_tool_xyz={[round(value, 9) for value in final_expected[:3]]}")
    print("PASS" if passed else "FAIL")
    if args.snapshot is not None:
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.36, 0.02, 0.10]
        camera.distance = 0.85
        camera.azimuth = 135
        camera.elevation = -18
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        with args.snapshot.open("wb") as handle:
            handle.write(f"P6\n{image.shape[1]} {image.shape[0]}\n255\n".encode())
            handle.write(image.tobytes())
    if not passed:
        return 1
    if not args.viewer:
        return 0

    reset_sim()
    grip_target = GRIPPER_OPEN
    contact_latched = False
    contact_finger_qpos = None
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.36, 0.02, 0.12]
        viewer.cam.distance = 0.95
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15
        print("viewer opened; close the MuJoCo window to exit")
        index = 0
        while viewer.is_running():
            stage = row_stages[index]
            row = rows[index]
            next_index = (index + 1) % len(rows)
            step_actuated(
                model,
                data,
                arm_actuator_ids,
                actuator_ids,
                row,
                grip_target,
                SIM_SUBSTEPS,
            )
            check_contact = stage.startswith(("grasp_", "hold_", "lift_", "transfer_", "place_"))
            contact = grasp_contact(model, data, "cup_body") if check_contact else False
            contact_latched = contact_latched or contact
            if contact and contact_finger_qpos is None:
                contact_finger_qpos = 0.5 * (
                    float(gripper_mj[0].qpos[0]) + float(gripper_mj[1].qpos[0])
                )
            grip_target = next_grip_target(
                stage, contact_latched, contact_finger_qpos, grip_target
            )
            viewer.sync()
            index = next_index
            if index == 0:
                for _ in range(VIEWER_HOLD_FRAMES):
                    viewer.sync()
                    time.sleep(args.viewer_delay)
                reset_sim()
                grip_target = GRIPPER_OPEN
                contact_latched = False
                contact_finger_qpos = None
            time.sleep(args.viewer_delay)
    return 0


def main() -> int:
    """Parse command line arguments and run the cup rack example."""
    parser = argparse.ArgumentParser(
        description="Hang a cup on a rack with a curobo_py plan in MuJoCo"
    )
    parser.add_argument("--robot-yaml", type=Path)
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--joint-state", type=Path)
    parser.add_argument("--tool-frame")
    parser.add_argument("--position-tolerance", type=float, default=0.01)
    parser.add_argument("--quaternion-tolerance", type=float, default=0.99)
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="open the MuJoCo view and replay the cup hang until the window closes",
    )
    parser.add_argument("--viewer-delay", type=float, default=0.02)
    parser.add_argument("--snapshot", type=Path, help="write the settled scene to a PPM image")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="print cup position and handle contact at each stage",
    )
    return replay(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
