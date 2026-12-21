# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

"""Push a block to a target position with a curobo_py plan in MuJoCo."""

import argparse
import math
import time
from pathlib import Path

import curobo_py
import mujoco
import mujoco.viewer
from mujoco_replay import (
    GRIPPER_CLOSED,
    GRIPPER_JOINTS,
    GRIPPER_OPEN,
    MAX_JOINT_STEP,
    PIPER_HOME,
    SETTLE_STEPS,
    SIM_SUBSTEPS,
    BoxSpec,
    build_mjcf,
    densify_segment,
    load_start,
    site_quaternion,
)
from mujoco_stack import (
    GRASP_ORIENTATION,
    POST_SETTLE_STEPS,
    STACK_PAD_SIZE,
    VIEWER_HOLD_FRAMES,
    plan_cycle,
    solve_waypoints,
    step_actuated,
)

TABLE_POSE = (0.35, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0)
TABLE_DIMS = (0.60, 0.60, 0.10)
BOX_DIMS = (0.044, 0.044, 0.04)
BOX_SOURCE_Y = -0.12
BOX_X = 0.34
BOX_TARGET_X = 0.40
BOX_TARGET_Y = 0.05
BOX_Z = 0.02
BOX = BoxSpec(
    "push_box",
    (BOX_X, BOX_SOURCE_Y, BOX_Z, 1.0, 0.0, 0.0, 0.0),
    BOX_DIMS,
    "0.8 0.35 0.15 1",
    600.0,
)
STAGES = {
    "approach": (BOX_X, -0.18, 0.21),
    "prepush": (BOX_X, -0.24, 0.13),
    "push": (BOX_X, 0.08, 0.13),
    "retract": (BOX_X, -0.17, 0.21),
}
PUSH_TARGET_TOLERANCE = 0.025
VIEWER_DELAY = 0.02


def push_scene(with_box: bool) -> curobo_py.Scene:
    """Return a planner scene with the table and optionally the push box."""
    scene = curobo_py.Scene()
    scene.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
    if with_box:
        scene.add_cuboid(BOX.name, BOX.pose, BOX_DIMS)
    return scene


def replay(args: argparse.Namespace) -> int:
    """Plan the approach and push, then replay the block motion in MuJoCo."""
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

    scene_avoid = push_scene(with_box=True)
    scene_free = push_scene(with_box=False)
    robot.update_scene(scene_free)
    waypoints = solve_waypoints(robot, tool_frame, start, STAGES, "push", joint_names)
    stage_steps: list[str] = []
    stage_rows: list[tuple[str, list[float]]] = [("home", start)]

    planner = curobo_py.Planner(robot, scene_avoid)
    stage_rows.extend(plan_cycle(planner, joint_names, start, waypoints[:1], stage_steps))
    planner.update_scene(scene_free)
    stage_rows.extend(
        plan_cycle(
            planner,
            joint_names,
            stage_rows[-1][1],
            waypoints[1:],
            stage_steps,
            start_name="approach_push",
        )
    )

    row_stages = [stage for stage, _ in stage_rows]
    rows = [row for _, row in stage_rows]
    tool_poses = [robot.forward(row)[tool_frame] for row in rows]
    path_points = [
        (stage, pose[:3])
        for index, ((stage, _), pose) in enumerate(zip(stage_rows, tool_poses))
        if index % 2 == 0 or index == len(stage_rows) - 1
    ]
    start_point = tool_poses[0][:3]
    target_point = (BOX_TARGET_X, BOX_TARGET_Y, BOX_Z)
    xml = build_mjcf(
        urdf_path,
        joint_names,
        tool_frame,
        path_points,
        target_point,
        start_point,
        boxes=(BOX,),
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
        collision_meshes=True,
        collision_mesh_links=("link7", "link8"),
    )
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
    box_joint = data.joint("push_box_free")
    box_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "push_box_free")
    box_dof = model.jnt_dofadr[box_joint_id]
    model.dof_damping[box_dof : box_dof + 6] = 0.1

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
        """Reset the arm, gripper, and pushed block, then settle."""
        for joint, value in zip(mujoco_joints, start):
            joint.qpos = float(value)
            joint.qvel[0] = 0.0
        for joint in gripper_mj:
            joint.qpos = GRIPPER_OPEN
            joint.qvel[0] = 0.0
        box_joint.qpos[:7] = BOX.pose
        box_joint.qvel[:6] = 0.0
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
    max_box_y = BOX.pose[1]
    reset_sim()
    grip_target = GRIPPER_OPEN
    for index, row in enumerate(rows):
        stage = row_stages[index]
        if stage.startswith("prepush_"):
            grip_target = GRIPPER_CLOSED
        if stage.startswith(("retract_", "return")):
            grip_target = GRIPPER_OPEN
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
        max_box_y = max(max_box_y, float(box_joint.qpos[1]))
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
    box_final = [float(value) for value in box_joint.qpos[:3]]
    target_error = math.dist(box_final, (BOX_TARGET_X, BOX_TARGET_Y, BOX_Z))
    passed = (
        max_position_error <= args.position_tolerance
        and min_quaternion_dot >= args.quaternion_tolerance
        and target_error <= PUSH_TARGET_TOLERANCE
    )
    print(f"curobo_py: {len(joint_names)} joints, tool={tool_frame}")
    print(f"box: source={BOX.pose[:3]} target={(BOX_TARGET_X, BOX_TARGET_Y, BOX_Z)}")
    print(f"stages: {' '.join(stage_steps)}")
    print(f"planned_segments={len(stage_steps)}")
    print(f"path_segments={max(len(path_points) - 1, 0)}")
    print(f"waypoints={len(rows)}")
    print(f"start_point={[round(value, 6) for value in start_point]}")
    print(f"push_target={[round(value, 6) for value in target_point]}")
    print(f"box_final={[round(value, 6) for value in box_final]}")
    print(f"target_error_m={target_error:.9g}")
    print(f"max_box_y={max_box_y:.6g}")
    print(f"mujoco: joints={len(mujoco_joints)}, timestep={model.opt.timestep}")
    print(f"max_position_error_m={max_position_error:.9g}")
    print(f"min_abs_quaternion_dot={min_quaternion_dot:.9g}")
    print(f"final_tool_xyz={[round(value, 9) for value in site.xpos.tolist()]}")
    print(f"expected_tool_xyz={[round(value, 9) for value in final_expected[:3]]}")
    print("PASS" if passed else "FAIL")
    if args.snapshot is not None:
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [BOX_X, 0.0, 0.08]
        camera.distance = 0.75
        camera.azimuth = 135
        camera.elevation = -20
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
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [BOX_X, 0.0, 0.08]
        viewer.cam.distance = 0.75
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -20
        print("viewer opened; close the MuJoCo window to exit")
        index = 0
        while viewer.is_running():
            stage = row_stages[index]
            if stage.startswith("prepush_"):
                grip_target = GRIPPER_CLOSED
            if stage.startswith(("retract_", "return")):
                grip_target = GRIPPER_OPEN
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
            viewer.sync()
            index = next_index
            if index == 0:
                for _ in range(VIEWER_HOLD_FRAMES):
                    viewer.sync()
                    time.sleep(args.viewer_delay)
                reset_sim()
                grip_target = GRIPPER_OPEN
            time.sleep(args.viewer_delay)
    return 0


def main() -> int:
    """Parse command line arguments and run the push example."""
    parser = argparse.ArgumentParser(
        description="Push a block to a target position with curobo_py in MuJoCo"
    )
    parser.add_argument("--robot-yaml", type=Path)
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--joint-state", type=Path)
    parser.add_argument("--tool-frame")
    parser.add_argument("--position-tolerance", type=float, default=0.02)
    parser.add_argument("--quaternion-tolerance", type=float, default=0.99)
    parser.add_argument("--viewer-delay", type=float, default=VIEWER_DELAY)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--trace", action="store_true")
    return replay(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
