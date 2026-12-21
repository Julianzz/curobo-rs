# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

"""Build a 3-2-1 pyramid from six boxes with curobo_py plans in MuJoCo."""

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
from mujoco_stack import (
    POST_SETTLE_STEPS,
    STACK_GRIPPER_CLOSED,
    STACK_PAD_SIZE,
    STACK_TOLERANCE,
    VIEWER_HOLD_FRAMES,
    add_grasp_rows,
    box_home,
    next_grip_target,
    plan_cycle,
    solve_waypoints,
    step_actuated,
)

TABLE_POSE = (0.35, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0)
TABLE_DIMS = (0.60, 0.60, 0.10)
BOX_DIMS = (0.044, 0.044, 0.04)
BOX_X = 0.34
SOURCE_Z = 0.02
BASE_Z = 0.02
MID_Z = 0.06
TOP_Z = 0.10
TOOL_OFFSET = 0.11
PYRAMID_ORIENTATION = (0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0)

BASE_LEFT = BoxSpec(
    "base_left", (BOX_X, -0.05, BASE_Z, 1.0, 0.0, 0.0, 0.0), BOX_DIMS, "0.2 0.55 0.9 1", 600.0
)
BASE_CENTER = BoxSpec(
    "base_center", (BOX_X, 0.0, BASE_Z, 1.0, 0.0, 0.0, 0.0), BOX_DIMS, "0.25 0.65 0.95 1", 600.0
)
BASE_RIGHT = BoxSpec(
    "base_right", (BOX_X, 0.05, BASE_Z, 1.0, 0.0, 0.0, 0.0), BOX_DIMS, "0.2 0.55 0.9 1", 600.0
)
MID_LEFT = BoxSpec(
    "mid_left", (BOX_X, -0.12, SOURCE_Z, 1.0, 0.0, 0.0, 0.0), BOX_DIMS, "0.9 0.6 0.15 1", 600.0
)
MID_RIGHT = BoxSpec(
    "mid_right", (BOX_X, 0.12, SOURCE_Z, 1.0, 0.0, 0.0, 0.0), BOX_DIMS, "0.9 0.6 0.15 1", 600.0
)
TOP = BoxSpec(
    "top", (BOX_X, 0.20, SOURCE_Z, 1.0, 0.0, 0.0, 0.0), BOX_DIMS, "0.9 0.3 0.15 1", 600.0
)
BASE_SPECS = (BASE_LEFT, BASE_CENTER, BASE_RIGHT)
CARRIED_SPECS = (MID_LEFT, MID_RIGHT, TOP)
ALL_SPECS = BASE_SPECS + CARRIED_SPECS

INITIAL_POSES = {
    **{spec.name: spec.pose for spec in BASE_SPECS},
    **{spec.name: spec.pose for spec in CARRIED_SPECS},
}
TARGET_POSES = {
    BASE_LEFT.name: BASE_LEFT.pose,
    BASE_CENTER.name: BASE_CENTER.pose,
    BASE_RIGHT.name: BASE_RIGHT.pose,
    MID_LEFT.name: (BOX_X, -0.03, MID_Z, 1.0, 0.0, 0.0, 0.0),
    MID_RIGHT.name: (BOX_X, 0.03, MID_Z, 1.0, 0.0, 0.0, 0.0),
    TOP.name: (BOX_X, 0.0, TOP_Z, 1.0, 0.0, 0.0, 0.0),
}
TASKS = (
    {"suffix": MID_LEFT.name, "source": MID_LEFT, "target": TARGET_POSES[MID_LEFT.name]},
    {"suffix": MID_RIGHT.name, "source": MID_RIGHT, "target": TARGET_POSES[MID_RIGHT.name]},
    {"suffix": TOP.name, "source": TOP, "target": TARGET_POSES[TOP.name]},
)
TASK_BY_SUFFIX = {task["suffix"]: task for task in TASKS}
CARRIED_Z = {spec.name: SOURCE_Z for spec in CARRIED_SPECS}


def make_stages(source_z: float, target_y: float, target_z: float, source_y: float) -> dict:
    """Return pick-and-place wrist waypoints for one source/target pair."""
    return {
        "approach": (BOX_X, source_y, 0.21),
        "grasp": (BOX_X, source_y, source_z + TOOL_OFFSET),
        "lift": (BOX_X, source_y, 0.21),
        "transfer": (BOX_X, target_y, 0.23),
        "place": (BOX_X, target_y, target_z + TOOL_OFFSET),
        "retreat": (BOX_X, target_y, 0.23),
    }


STAGE_XYZ = {
    task["suffix"]: make_stages(
        SOURCE_Z,
        task["target"][1],
        task["target"][2],
        task["source"].pose[1],
    )
    for task in TASKS
}


def make_scene(positions: dict[str, tuple[float, ...]]) -> curobo_py.Scene:
    """Build a planner scene from the named box poses."""
    scene = curobo_py.Scene()
    scene.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
    for spec in ALL_SPECS:
        scene.add_cuboid(spec.name, positions[spec.name], BOX_DIMS)
    return scene


def plan_pyramid(
    robot: curobo_py.Robot,
    planner: curobo_py.Planner,
    tool_frame: str,
    joint_names: list[str],
    start: list[float],
) -> tuple[list[tuple[str, list[float]]], list[str], dict[str, list[float]]]:
    """Plan every pick-and-place cycle and replace the world after each place."""
    positions = dict(INITIAL_POSES)
    stage_rows: list[tuple[str, list[float]]] = [("home", start)]
    stage_steps: list[str] = []
    all_waypoints: dict[str, list[float]] = {}
    previous_start = list(start)
    previous_name = "start"
    for task in TASKS:
        suffix = task["suffix"]
        waypoints = solve_waypoints(
            robot,
            tool_frame,
            previous_start,
            STAGE_XYZ[suffix],
            suffix,
            joint_names,
            orientation=PYRAMID_ORIENTATION,
        )
        all_waypoints.update(waypoints)
        stage_rows.extend(
            plan_cycle(
                planner,
                joint_names,
                previous_start,
                waypoints,
                stage_steps,
                start_name=previous_name,
            )
        )
        add_grasp_rows(stage_rows, suffix)
        positions[suffix] = TARGET_POSES[suffix]
        scene = make_scene(positions)
        robot.update_scene(scene)
        planner.update_scene(scene)

        release_start = stage_rows[-1][1]
        home_plan = planner.plan_cspace(release_start, start)
        if not home_plan.success:
            raise RuntimeError(f"cspace planning failed home: {home_plan.status}")
        if home_plan.joint_names != joint_names:
            raise RuntimeError("planner joint names differ from robot on home")
        if len(home_plan.positions) % len(joint_names) != 0:
            raise RuntimeError("planner positions are not joint-major on home")
        stage_steps.append(
            f"release_{suffix}->home:{len(home_plan.positions) // len(joint_names)}"
        )
        for row in densify_segment(
            release_start, start, home_plan.positions, len(joint_names), MAX_JOINT_STEP
        ):
            stage_rows.append(("home", row))
        previous_start = list(start)
        previous_name = "home"
    return stage_rows, stage_steps, all_waypoints


def replay(args: argparse.Namespace) -> int:
    """Plan three cycles with curobo_py and replay the six-box pyramid in MuJoCo."""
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

    initial_scene = make_scene(INITIAL_POSES)
    robot.update_scene(initial_scene)
    planner = curobo_py.Planner(robot, initial_scene)
    stage_rows, stage_steps, joint_waypoints = plan_pyramid(
        robot, planner, tool_frame, joint_names, start
    )

    row_stages = [stage for stage, _ in stage_rows]
    rows = [row for _, row in stage_rows]
    tool_poses = [robot.forward(row)[tool_frame] for row in rows]
    path_points = [
        (stage, pose[:3])
        for index, ((stage, _), pose) in enumerate(zip(stage_rows, tool_poses))
        if index % 3 == 0 or index == len(stage_rows) - 1
    ]
    target_point = TARGET_POSES[TOP.name][:3]
    start_point = tool_poses[0][:3]
    xml = build_mjcf(
        urdf_path,
        joint_names,
        tool_frame,
        path_points,
        target_point,
        start_point,
        boxes=ALL_SPECS,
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
    box_joints = {spec.name: data.joint(f"{spec.name}_free") for spec in ALL_SPECS}
    for spec in ALL_SPECS:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{spec.name}_free")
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
        for spec in ALL_SPECS:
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
    suffixes = tuple(task["suffix"] for task in TASKS)
    box_by_suffix = {task["suffix"]: task["source"] for task in TASKS}

    reset_sim()
    grip_target = GRIPPER_OPEN
    contact_latched = False
    contact_finger_qpos = None
    active_suffix = None
    active_box = None
    first_contact = {suffix: None for suffix in suffixes}
    max_z_before_contact = {suffix: 0.0 for suffix in suffixes}
    max_z = {suffix: float(box_joints[box_by_suffix[suffix].name].qpos[2]) for suffix in suffixes}
    row_suffixes = [
        next((suffix for suffix in suffixes if stage.endswith(f"_{suffix}")), None)
        for stage in row_stages
    ]
    last_stage = None
    stage_max_error: dict[str, float] = {}
    for index, row in enumerate(rows):
        stage = row_stages[index]
        suffix = row_suffixes[index]
        if suffix is not None and suffix != active_suffix:
            active_suffix = suffix
            active_box = box_by_suffix[suffix]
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
        stage_max_error[stage] = max(stage_max_error.get(stage, 0.0), position_error)
        if args.trace and (stage != last_stage or index % 100 == 0):
            active_name = active_box.name if active_box is not None else "-"
            box_xyz = (
                [round(float(value), 5) for value in box_joints[active_name].qpos[:3]]
                if active_name != "-"
                else [0.0, 0.0, 0.0]
            )
            print(
                f"trace row={index} stage={stage} err={position_error:.5g} "
                f"grip={grip_target:.5f} contact={contact} active={active_name} "
                f"box_xyz={box_xyz}"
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
    stage_errors = []
    for task in TASKS:
        suffix = task["suffix"]
        for name, xyz in STAGE_XYZ[suffix].items():
            stage = f"{name}_{suffix}"
            pose = robot.forward(joint_waypoints[stage])[tool_frame]
            stage_errors.append(f"{stage}={math.dist(pose[:3], xyz):.6g}m")
    final_poses = {
        spec.name: [float(value) for value in box_joints[spec.name].qpos[:3]] for spec in ALL_SPECS
    }
    base_final = {spec.name: final_poses[spec.name] for spec in BASE_SPECS}
    first_lift = {suffix: row_stages.index(f"lift_{suffix}") for suffix in suffixes}
    contact_before_lift = all(
        first_contact[suffix] is not None and first_contact[suffix] < first_lift[suffix]
        for suffix in suffixes
    )
    box_stayed_down = all(
        max_z_before_contact[suffix] <= CARRIED_Z[suffix] + 0.005 for suffix in suffixes
    )
    placed = {}
    for suffix in suffixes:
        target = TARGET_POSES[suffix]
        placed[suffix] = all(
            abs(final_poses[suffix][axis] - target[axis]) <= STACK_TOLERANCE for axis in range(3)
        )
    base_stayed = all(
        all(
            abs(base_final[spec.name][axis] - spec.pose[axis]) <= STACK_TOLERANCE
            for axis in range(3)
        )
        for spec in BASE_SPECS
    )
    lifted = all(max_z[suffix] > CARRIED_Z[suffix] + 0.04 for suffix in suffixes)
    stacked = all(placed.values())
    passed = (
        max_position_error <= args.position_tolerance
        and min_quaternion_dot >= args.quaternion_tolerance
        and lifted
        and stacked
        and base_stayed
        and contact_before_lift
        and box_stayed_down
    )
    print(f"curobo_py: {len(joint_names)} joints, tool={tool_frame}")
    print(f"boxes={len(ALL_SPECS)} layers=3 layout=3-2-1")
    print(f"gripper: {len(gripper_mj)} joints, open={GRIPPER_OPEN}, closed={STACK_GRIPPER_CLOSED}")
    print(f"stages: {' '.join(stage_steps)}")
    print(f"planned_segments={len(stage_steps)}")
    print(f"path_segments={max(len(path_points) - 1, 0)}")
    print(f"waypoints={len(rows)}")
    print(f"start_point={[round(value, 6) for value in start_point]}")
    print(f"pyramid_target={[round(value, 6) for value in target_point]}")
    for suffix in suffixes:
        task = TASK_BY_SUFFIX[suffix]
        target = task["target"]
        print(f"grasp_wrist_{suffix}={[round(value, 6) for value in STAGE_XYZ[suffix]['grasp']]}")
        print(f"place_wrist_{suffix}={[round(value, 6) for value in STAGE_XYZ[suffix]['place']]}")
        print(f"target_{suffix}={[round(value, 6) for value in target[:3]]}")
    for spec in ALL_SPECS:
        print(f"{spec.name}_final={[round(value, 6) for value in final_poses[spec.name]]}")
    for suffix in suffixes:
        print(f"max_{suffix}_z={max_z[suffix]:.6g}")
    print(f"pyramid_mid_z={MID_Z:.6g}")
    print(f"pyramid_top_z={TOP_Z:.6g}")
    print(f"placed={stacked}")
    print(f"base_stayed={base_stayed}")
    print(f"lifted={lifted}")
    print("grasp_mode=friction-only")
    for suffix in suffixes:
        print(f"contact_step_{suffix}={first_contact[suffix]}")
        print(f"first_lift_{suffix}={first_lift[suffix]}")
        print(f"{suffix}_z_before_contact={max_z_before_contact[suffix]:.6g}")
    print(f"stage_ik_error: {' '.join(stage_errors)}")
    if args.trace:
        print(
            "stage_tracking_max: "
            + " ".join(f"{stage}={error:.5g}" for stage, error in stage_max_error.items())
        )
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
        viewer.cam.lookat[:] = [0.34, 0.02, 0.12]
        viewer.cam.distance = 1.35
        viewer.cam.azimuth = 45
        viewer.cam.elevation = -15
        print("viewer opened; close the MuJoCo window to exit")
        index = 0
        while viewer.is_running():
            stage = row_stages[index]
            suffix = row_suffixes[index]
            if suffix is not None and suffix != active_suffix:
                active_suffix = suffix
                active_box = box_by_suffix[suffix]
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
    """Parse command line arguments and run the pyramid example."""
    parser = argparse.ArgumentParser(
        description="Build a six-box 3-2-1 pyramid with a curobo_py plan in MuJoCo"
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
        help="open the MuJoCo view and replay the pyramid until the window closes",
    )
    parser.add_argument("--viewer-delay", type=float, default=0.02)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="print per-stage tracking error and active box position",
    )
    return replay(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
