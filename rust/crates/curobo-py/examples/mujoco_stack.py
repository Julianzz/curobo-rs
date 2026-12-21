# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

"""Stack three boxes with curobo_py plans replayed in MuJoCo."""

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
    BoxSpec,
    build_mjcf,
    densify_segment,
    grasp_contact,
    load_start,
    site_quaternion,
)

TABLE_POSE = (0.35, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0)
TABLE_DIMS = (0.60, 0.60, 0.10)
BOX_DIMS = (0.044, 0.044, 0.04)
BASE_POSE = (0.34, -0.08, 0.02, 1.0, 0.0, 0.0, 0.0)
MID_POSE = (0.34, 0.08, 0.02, 1.0, 0.0, 0.0, 0.0)
TOP_POSE = (0.34, 0.16, 0.02, 1.0, 0.0, 0.0, 0.0)
BASE_BOX = BoxSpec("box_base", BASE_POSE, BOX_DIMS, "0.2 0.55 0.9 1", 600.0)
MID_BOX = BoxSpec("box_mid", MID_POSE, BOX_DIMS, "0.9 0.6 0.15 1", 600.0)
TOP_BOX = BoxSpec("box_top", TOP_POSE, BOX_DIMS, "0.9 0.3 0.15 1", 600.0)
BOX_BY_SUFFIX = {"mid": MID_BOX, "top": TOP_BOX}
SOURCE_Z = {"mid": MID_POSE[2], "top": TOP_POSE[2]}
GRASP_ORIENTATION = (0.0, 0.0, 1.0, 0.0)
# The link6 tool frame sits this far above the centre of a grasped box.
GRASP_TOOL_OFFSET = 0.11
STACK_MID_Z = BASE_POSE[2] + BOX_DIMS[2]
STACK_TOP_Z = BASE_POSE[2] + 2.0 * BOX_DIMS[2]
STAGE_XYZ = {
    "mid": {
        "approach": (MID_POSE[0], MID_POSE[1], 0.23),
        "grasp": (MID_POSE[0], MID_POSE[1], 0.13),
        "lift": (MID_POSE[0], MID_POSE[1], 0.23),
        "transfer": (BASE_POSE[0], BASE_POSE[1], 0.23),
        "place": (BASE_POSE[0], BASE_POSE[1], 0.17),
        "retreat": (BASE_POSE[0], BASE_POSE[1], 0.23),
    },
    "top": {
        "approach": (TOP_POSE[0], TOP_POSE[1], 0.21),
        "grasp": (TOP_POSE[0], TOP_POSE[1], 0.13),
        "lift": (TOP_POSE[0], TOP_POSE[1], 0.21),
        "transfer": (BASE_POSE[0], BASE_POSE[1], 0.23),
        "place": (BASE_POSE[0], BASE_POSE[1], 0.21),
        "retreat": (BASE_POSE[0], BASE_POSE[1], 0.23),
    },
}
STAGE_JOINT_STEP = {
    "lift": 0.005,
    "transfer": 0.002,
    "place": 0.002,
    "retreat": 0.004,
}
STACK_PAD_SIZE = (0.012, 0.020, 0.002)
STACK_GRIPPER_CLOSED = 0.020
STACK_GRASP_SQUEEZE = 0.004
STACK_GRASP_CLOSE_STEP = 0.002
STACK_GRASP_HOLD_STEPS = 80
RELEASE_STEPS = 30
RELEASE_OPEN_STEP = 0.0015
POST_SETTLE_STEPS = 300
VIEWER_HOLD_FRAMES = 100
STACK_TOLERANCE = 0.012


def box_home(spec: BoxSpec) -> list[float]:
    """Return a free-joint home pose for one box."""
    return [float(value) for value in spec.pose]


def next_grip_target(
    stage: str,
    contact_latched: bool,
    contact_finger_qpos: float | None,
    grip_target: float,
) -> float:
    """Return the next gripper target for the current replay stage."""
    if stage.startswith(("grasp_", "hold_")):
        if contact_latched and contact_finger_qpos is not None:
            lower = max(STACK_GRIPPER_CLOSED, contact_finger_qpos - STACK_GRASP_SQUEEZE)
            return max(lower, grip_target - STACK_GRASP_CLOSE_STEP)
        return max(STACK_GRIPPER_CLOSED, grip_target - STACK_GRASP_CLOSE_STEP)
    if stage.startswith(("lift_", "transfer_", "place_")):
        if contact_latched:
            return grip_target
        return max(STACK_GRIPPER_CLOSED, grip_target - STACK_GRASP_CLOSE_STEP)
    return min(GRIPPER_OPEN, grip_target + RELEASE_OPEN_STEP)


def step_actuated(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_actuator_ids: list[int],
    gripper_actuator_ids: list[int],
    arm_values: list[float],
    gripper_value: float,
    substeps: int,
) -> None:
    """Advance the dynamic arm and gripper with position actuators."""
    for _ in range(substeps):
        for actuator_id, value in zip(arm_actuator_ids, arm_values):
            data.ctrl[actuator_id] = float(value)
        for actuator_id in gripper_actuator_ids:
            data.ctrl[actuator_id] = float(gripper_value)
        mujoco.mj_step(model, data)


def make_scene(positions: dict[str, tuple[float, ...]]) -> curobo_py.Scene:
    """Build a planner scene from named box poses."""
    scene = curobo_py.Scene()
    scene.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
    for name, pose in positions.items():
        scene.add_cuboid(name, pose, BOX_DIMS)
    return scene


def solve_waypoints(
    robot: curobo_py.Robot,
    tool_frame: str,
    start: list[float],
    stages: dict[str, tuple[float, float, float]],
    suffix: str,
    joint_names: list[str],
    orientation: tuple[float, ...] = GRASP_ORIENTATION,
) -> list[tuple[str, list[float]]]:
    """Solve IK for one pick-and-place cycle."""
    waypoints = []
    seed = start
    for name, xyz in stages.items():
        stage = f"{name}_{suffix}"
        target = [*xyz, *orientation]
        solution = robot.solve_ik(tool_frame, target, seed=seed)
        if not solution.success:
            raise RuntimeError(
                f"IK failed at {stage}: position={solution.position_error:.6g} "
                f"rotation={solution.rotation_error:.6g}"
            )
        if solution.joint_names != joint_names:
            raise RuntimeError(f"IK joint names differ from robot at {stage}")
        if max(abs(value) for value in solution.positions) > 1e6:
            raise RuntimeError(f"IK returned a non-finite-like solution at {stage}")
        seed = solution.positions
        waypoints.append((stage, seed))
    return waypoints


def plan_cycle(
    planner: curobo_py.Planner,
    joint_names: list[str],
    start_joints: list[float],
    waypoints: list[tuple[str, list[float]]],
    stage_steps: list[str],
    start_name: str = "start",
) -> list[tuple[str, list[float]]]:
    """Plan and densify one cycle of joint-space segments."""
    stage_rows: list[tuple[str, list[float]]] = []
    previous = list(start_joints)
    previous_name = start_name
    for to_name, to_joints in waypoints:
        plan = planner.plan_cspace(previous, to_joints)
        if not plan.success:
            raise RuntimeError(f"cspace planning failed start -> {to_name}: {plan.status}")
        if plan.joint_names != joint_names:
            raise RuntimeError(f"planner joint names differ from robot -> {to_name}")
        if len(plan.positions) % len(joint_names) != 0:
            raise RuntimeError(f"planner positions are not joint-major -> {to_name}")
        steps = len(plan.positions) // len(joint_names)
        stage_steps.append(f"{previous_name}->{to_name}:{steps}")
        base_name = to_name.rsplit("_", 1)[0]
        step_limit = STAGE_JOINT_STEP.get(base_name, MAX_JOINT_STEP)
        for row in densify_segment(
            previous, to_joints, plan.positions, len(joint_names), step_limit
        ):
            stage_rows.append((to_name, row))
        previous = to_joints
        previous_name = to_name
    return stage_rows


def add_grasp_rows(stage_rows: list[tuple[str, list[float]]], suffix: str) -> None:
    """Insert the grasp hold and release rows for one cycle."""
    lift_index = next(
        index for index, (stage, _) in enumerate(stage_rows) if stage == f"lift_{suffix}"
    )
    grasp_row = stage_rows[lift_index - 1][1]
    hold_rows = [(f"hold_{suffix}", grasp_row) for _ in range(STACK_GRASP_HOLD_STEPS)]
    stage_rows[lift_index:lift_index] = hold_rows
    last_place = max(
        index for index, (stage, _) in enumerate(stage_rows) if stage == f"place_{suffix}"
    )
    place_row = stage_rows[last_place][1]
    release_rows = [(f"release_{suffix}", place_row) for _ in range(RELEASE_STEPS)]
    stage_rows[last_place + 1 : last_place + 1] = release_rows


def replay(args: argparse.Namespace) -> int:
    """Plan two pick-and-place cycles with curobo_py and replay them in MuJoCo."""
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

    scene1 = make_scene(
        {
            BASE_BOX.name: BASE_POSE,
            MID_BOX.name: MID_POSE,
            TOP_BOX.name: TOP_POSE,
        }
    )
    robot.update_scene(scene1)
    planner = curobo_py.Planner(robot, scene1)

    waypoints1 = solve_waypoints(robot, tool_frame, start, STAGE_XYZ["mid"], "mid", joint_names)
    stage_steps: list[str] = []
    stage_rows: list[tuple[str, list[float]]] = [("home", start)]
    stage_rows.extend(plan_cycle(planner, joint_names, start, waypoints1, stage_steps))
    add_grasp_rows(stage_rows, "mid")

    mid_stack_pose = (BASE_POSE[0], BASE_POSE[1], STACK_MID_Z, 1.0, 0.0, 0.0, 0.0)
    scene2 = make_scene(
        {
            BASE_BOX.name: BASE_POSE,
            MID_BOX.name: mid_stack_pose,
            TOP_BOX.name: TOP_POSE,
        }
    )
    robot.update_scene(scene2)
    planner.update_scene(scene2)

    start2 = stage_rows[-1][1]
    waypoints2 = solve_waypoints(robot, tool_frame, start2, STAGE_XYZ["top"], "top", joint_names)
    stage_rows.extend(
        plan_cycle(
            planner,
            joint_names,
            start2,
            waypoints2,
            stage_steps,
            start_name="retreat_mid",
        )
    )
    add_grasp_rows(stage_rows, "top")

    return_start = stage_rows[-1][1]
    return_plan = planner.plan_cspace(return_start, start)
    if not return_plan.success:
        raise RuntimeError(f"cspace planning failed return: {return_plan.status}")
    if return_plan.joint_names != joint_names:
        raise RuntimeError("planner joint names differ from robot on return")
    if len(return_plan.positions) % len(joint_names) != 0:
        raise RuntimeError("planner positions are not joint-major on return")
    stage_steps.append(f"retreat_top->return:{len(return_plan.positions) // len(joint_names)}")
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
    target_point = (
        BASE_POSE[0],
        BASE_POSE[1],
        BASE_POSE[2] + BOX_DIMS[2] / 2.0,
    )
    start_point = tool_poses[0][:3]
    xml = build_mjcf(
        urdf_path,
        joint_names,
        tool_frame,
        path_points,
        target_point,
        start_point,
        boxes=(BASE_BOX, MID_BOX, TOP_BOX),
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
    box_joints = {
        name: data.joint(f"{name}_free") for name in (BASE_BOX.name, MID_BOX.name, TOP_BOX.name)
    }
    for name in (BASE_BOX.name, MID_BOX.name, TOP_BOX.name):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
        dof = model.jnt_dofadr[joint_id]
        model.dof_damping[dof : dof + 6] = 0.1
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
        """Reset the arm, gripper, and all boxes, then settle."""
        for joint, value in zip(mujoco_joints, start):
            joint.qpos = float(value)
            joint.qvel[0] = 0.0
        for joint in gripper_mj:
            joint.qpos = GRIPPER_OPEN
            joint.qvel[0] = 0.0
        for spec in (BASE_BOX, MID_BOX, TOP_BOX):
            joint = box_joints[spec.name]
            joint.qpos[:7] = box_home(spec)
            joint.qvel[:6] = 0.0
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
    active_suffix = None
    active_box = None
    first_contact = {suffix: None for suffix in ("mid", "top")}
    max_z_before_contact = {suffix: 0.0 for suffix in ("mid", "top")}
    max_z = {suffix: float(box_joints[box.name].qpos[2]) for suffix, box in BOX_BY_SUFFIX.items()}
    row_suffixes = [
        next(
            (suffix for suffix in ("mid", "top") if stage.endswith(f"_{suffix}")),
            None,
        )
        for stage in row_stages
    ]
    for index, row in enumerate(rows):
        stage = row_stages[index]
        suffix = row_suffixes[index]
        if suffix is not None and suffix != active_suffix:
            active_suffix = suffix
            active_box = BOX_BY_SUFFIX[suffix]
            contact_latched = False
            contact_finger_qpos = None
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
        check_contact = active_box is not None and stage.startswith(
            ("grasp_", "hold_", "lift_", "transfer_", "place_")
        )
        contact = grasp_contact(model, data, active_box.name) if check_contact else False
        contact_latched = contact_latched or contact
        if active_box is not None and suffix is not None:
            z = float(box_joints[active_box.name].qpos[2])
            max_z[suffix] = max(max_z[suffix], z)
            if first_contact[suffix] is None:
                max_z_before_contact[suffix] = max(max_z_before_contact[suffix], z)
                if contact:
                    first_contact[suffix] = index
        if contact and contact_finger_qpos is None:
            contact_finger_qpos = 0.5 * (
                float(gripper_mj[0].qpos[0]) + float(gripper_mj[1].qpos[0])
            )
        grip_target = next_grip_target(stage, contact_latched, contact_finger_qpos, grip_target)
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
    joint_waypoints = dict(waypoints1 + waypoints2)
    stage_errors = []
    for suffix in ("mid", "top"):
        for name, xyz in STAGE_XYZ[suffix].items():
            stage = f"{name}_{suffix}"
            pose = robot.forward(joint_waypoints[stage])[tool_frame]
            stage_errors.append(f"{stage}={math.dist(pose[:3], xyz):.6g}m")
    final_poses = {
        suffix: [float(value) for value in box_joints[box.name].qpos[:3]]
        for suffix, box in BOX_BY_SUFFIX.items()
    }
    base_final = [float(value) for value in box_joints[BASE_BOX.name].qpos[:3]]
    first_lift = {suffix: row_stages.index(f"lift_{suffix}") for suffix in ("mid", "top")}
    contact_before_lift = all(
        first_contact[suffix] is not None and first_contact[suffix] < first_lift[suffix]
        for suffix in ("mid", "top")
    )
    box_stayed_down = all(
        max_z_before_contact[suffix] <= SOURCE_Z[suffix] + 0.005 for suffix in ("mid", "top")
    )
    mid_stacked = (
        abs(final_poses["mid"][2] - STACK_MID_Z) <= STACK_TOLERANCE
        and abs(final_poses["mid"][0] - BASE_POSE[0]) <= STACK_TOLERANCE
        and abs(final_poses["mid"][1] - BASE_POSE[1]) <= STACK_TOLERANCE
    )
    top_stacked = (
        abs(final_poses["top"][2] - STACK_TOP_Z) <= STACK_TOLERANCE
        and abs(final_poses["top"][0] - BASE_POSE[0]) <= STACK_TOLERANCE
        and abs(final_poses["top"][1] - BASE_POSE[1]) <= STACK_TOLERANCE
    )
    base_stayed = (
        abs(base_final[2] - BASE_POSE[2]) <= STACK_TOLERANCE
        and abs(base_final[0] - BASE_POSE[0]) <= STACK_TOLERANCE
        and abs(base_final[1] - BASE_POSE[1]) <= STACK_TOLERANCE
    )
    mid_lifted = max_z["mid"] > SOURCE_Z["mid"] + 0.04
    top_lifted = max_z["top"] > SOURCE_Z["top"] + 0.04
    passed = (
        max_position_error <= args.position_tolerance
        and min_quaternion_dot >= args.quaternion_tolerance
        and mid_lifted
        and top_lifted
        and mid_stacked
        and top_stacked
        and base_stayed
        and contact_before_lift
        and box_stayed_down
    )
    print(f"curobo_py: {len(joint_names)} joints, tool={tool_frame}")
    print(f"boxes: base={BASE_BOX.name} mid={MID_BOX.name} top={TOP_BOX.name}")
    print(f"gripper: {len(gripper_mj)} joints, open={GRIPPER_OPEN}, closed={STACK_GRIPPER_CLOSED}")
    print(f"stages: {' '.join(stage_steps)}")
    print(f"planned_segments={len(stage_steps)}")
    print(f"path_segments={max(len(path_points) - 1, 0)}")
    print(f"waypoints={len(rows)}")
    print(f"start_point={[round(value, 6) for value in start_point]}")
    print(f"stack_target={[round(value, 6) for value in target_point]}")
    print(f"grasp_wrist_mid={[round(value, 6) for value in STAGE_XYZ['mid']['grasp']]}")
    print(f"grasp_wrist_top={[round(value, 6) for value in STAGE_XYZ['top']['grasp']]}")
    print(f"place_wrist_mid={[round(value, 6) for value in STAGE_XYZ['mid']['place']]}")
    print(f"place_wrist_top={[round(value, 6) for value in STAGE_XYZ['top']['place']]}")
    print(f"mid_box_final={[round(value, 6) for value in final_poses['mid']]}")
    print(f"top_box_final={[round(value, 6) for value in final_poses['top']]}")
    print(f"base_box_final={[round(value, 6) for value in base_final]}")
    print(f"max_mid_box_z={max_z['mid']:.6g}")
    print(f"max_top_box_z={max_z['top']:.6g}")
    print(f"stack_mid_z={STACK_MID_Z:.6g}")
    print(f"stack_top_z={STACK_TOP_Z:.6g}")
    print(f"mid_box_lifted={mid_lifted}")
    print(f"top_box_lifted={top_lifted}")
    print(f"stacked={mid_stacked and top_stacked}")
    print("grasp_mode=friction-only")
    print(f"contact_step_mid={first_contact['mid']}")
    print(f"contact_step_top={first_contact['top']}")
    print(f"first_lift_mid={first_lift['mid']}")
    print(f"first_lift_top={first_lift['top']}")
    print(f"mid_box_z_before_contact={max_z_before_contact['mid']:.6g}")
    print(f"top_box_z_before_contact={max_z_before_contact['top']:.6g}")
    print(f"stage_ik_error: {' '.join(stage_errors)}")
    print(f"mujoco: joints={len(mujoco_joints)}, timestep={model.opt.timestep}")
    print(f"max_position_error_m={max_position_error:.9g}")
    print(f"min_abs_quaternion_dot={min_quaternion_dot:.9g}")
    print(f"final_tool_xyz={[round(value, 9) for value in site.xpos.tolist()]}")
    print(f"expected_tool_xyz={[round(value, 9) for value in final_expected[:3]]}")
    print("PASS" if passed else "FAIL")
    if not passed:
        return 1
    if not args.viewer:
        return 0

    reset_sim()
    grip_target = GRIPPER_OPEN
    contact_latched = False
    contact_finger_qpos = None
    active_suffix = None
    active_box = None
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.34, 0.04, 0.10]
        viewer.cam.distance = 1.2
        viewer.cam.azimuth = 45
        viewer.cam.elevation = -15
        print("viewer opened; close the MuJoCo window to exit")
        index = 0
        while viewer.is_running():
            stage = row_stages[index]
            suffix = row_suffixes[index]
            if suffix is not None and suffix != active_suffix:
                active_suffix = suffix
                active_box = BOX_BY_SUFFIX[suffix]
                contact_latched = False
                contact_finger_qpos = None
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
            check_contact = active_box is not None and stage.startswith(
                ("grasp_", "hold_", "lift_", "transfer_", "place_")
            )
            contact = grasp_contact(model, data, active_box.name) if check_contact else False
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
                active_suffix = None
                active_box = None
            time.sleep(args.viewer_delay)
    return 0


def main() -> int:
    """Parse command line arguments and run the stacking example."""
    parser = argparse.ArgumentParser(
        description="Stack three boxes with a curobo_py plan in MuJoCo"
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
        help="open the MuJoCo view and replay the stack until the window closes",
    )
    parser.add_argument("--viewer-delay", type=float, default=0.02)
    return replay(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
