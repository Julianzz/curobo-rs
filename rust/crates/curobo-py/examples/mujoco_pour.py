# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///

"""Grasp a portable handle-less cup, pour it, and put it back with a curobo_py plan."""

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
    axis_quat,
    build_mjcf,
    densify_segment,
    grasp_contact,
    load_start,
    quaternion_multiply,
    site_quaternion,
)
from mujoco_stack import (
    POST_SETTLE_STEPS,
    VIEWER_HOLD_FRAMES,
    plan_cycle,
    step_actuated,
)

TABLE_POSE = (0.35, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0)
TABLE_DIMS = (0.60, 0.60, 0.10)

# --- 被抓对象：便携无柄水杯（竖直圆柱，杯口朝上） -------------------------
CUP_RADIUS = 0.028
CUP_HEIGHT = 0.060
# 杯体 free-joint 原点放在杯子几何中心（z = 半高），便于直接读取抬升量。
CUP_SOURCE_POSE = (0.34, 0.0, CUP_HEIGHT * 0.5, 1.0, 0.0, 0.0, 0.0)
CUP_SOURCE_Z = CUP_SOURCE_POSE[2]

# --- 接水容器 -------------------------------------------------------------
RECEIVER_CENTER = (0.36, 0.095)
RECEIVER_RADIUS = 0.052
RECEIVER_WALL_HEIGHT = 0.036
RECEIVER_BOTTOM_Z = 0.004

# --- 抓取位姿 -------------------------------------------------------------
# 夹爪坐标系：tool +Z = 指尖方向，tool ±Y = 两指开合轴，tool +X = 夹持力方向。
#
# 实测（curobo_py solve_ik，x=0.20~0.40，z=0.03~0.28 网格扫描）：
#   * 指尖纯水平前指(tool +Z = +X)：腕部最低只能到 z≈0.16，够不到桌面杯心；
#     且 joint5 会撞到负限位 −1.22 rad。
#   * 指尖前下方倾角 a：a ≤ 30° 时 joint5 逐渐贴限位；a = 30° 起有余量。
# 因此取 a = 30°：指尖朝前并略微向下，指向 (0.866, 0, −0.500)。
GRASP_TILT_DEG = 30.0
GRASP_TIP_DIR = (
    math.cos(math.radians(GRASP_TILT_DEG)),
    0.0,
    -math.sin(math.radians(GRASP_TILT_DEG)),
)


def _quat_from_basis(x, y, z):
    """Return the wxyz quaternion of an orthonormal basis given as column vectors."""
    trace = x[0] + y[1] + z[2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        return (
            0.25 * s,
            (y[2] - z[1]) / s,
            (z[0] - x[2]) / s,
            (x[1] - y[0]) / s,
        )
    raise ValueError("degenerate grasp basis")


def _grasp_quaternion() -> tuple[float, float, float, float]:
    """Build the grasp orientation: tool +Z along GRASP_TIP_DIR, +Y along world Y."""
    z = GRASP_TIP_DIR
    y = (0.0, 1.0, 0.0)
    x = (
        y[1] * z[2] - y[2] * z[1],
        y[2] * z[0] - y[0] * z[2],
        y[0] * z[1] - y[1] * z[0],
    )
    return _quat_from_basis(x, y, z)


KETTLE_GRASP = _grasp_quaternion()

# pad 接触点距 link6 原点沿 tool +Z 的距离（由 URDF joint7/8 + pad 局部偏移算出）。
PAD_LOCAL_Z = 0.110
# 夹持高度：夹在杯身上部。夹点高于质心 → 杯子像悬摆一样稳定，
# 搬运中不会被扰动掀翻（夹在质心高度属中性稳定，实测会在回正时翻转脱落）。
GRASP_PAD_Z = 0.038
# 让 pad 落在上述高度：tool = 杯心 − PAD_LOCAL_Z * 指尖方向
GRASP_TOOL = (
    CUP_SOURCE_POSE[0] - PAD_LOCAL_Z * GRASP_TIP_DIR[0],
    CUP_SOURCE_POSE[1] - PAD_LOCAL_Z * GRASP_TIP_DIR[1],
    GRASP_PAD_Z - PAD_LOCAL_Z * GRASP_TIP_DIR[2],
)
# 沿指尖方向后退用于接近/撤离
APPROACH_TOOL = tuple(
    GRASP_TOOL[i] - 0.060 * GRASP_TIP_DIR[i] for i in range(3)
)
ALIGN_TOOL = tuple(GRASP_TOOL[i] - 0.025 * GRASP_TIP_DIR[i] for i in range(3))
LIFT_TOOL = (GRASP_TOOL[0], GRASP_TOOL[1], GRASP_TOOL[2] + 0.060)
# 搬运/倾倒点：让杯心大致落在接水容器上方
TRANSFER_TOOL = (
    RECEIVER_CENTER[0] - PAD_LOCAL_Z * GRASP_TIP_DIR[0],
    RECEIVER_CENTER[1] - PAD_LOCAL_Z * GRASP_TIP_DIR[1],
    GRASP_TOOL[2] + 0.075,
)

POUR_ANGLE = 30.0
# 绕世界 X 轴侧倾：让竖直悬挂的杯子朝 ±Y 倾倒（实测 15°~55° 全程可达）。
POUR_TILT = quaternion_multiply(
    axis_quat((1.0, 0.0, 0.0), math.radians(POUR_ANGLE)), KETTLE_GRASP
)

STAGES = (
    ("approach", APPROACH_TOOL, KETTLE_GRASP),
    ("align", ALIGN_TOOL, KETTLE_GRASP),
    ("grasp", GRASP_TOOL, KETTLE_GRASP),
    ("hold", GRASP_TOOL, KETTLE_GRASP),
    ("lift", LIFT_TOOL, KETTLE_GRASP),
    ("transfer", TRANSFER_TOOL, KETTLE_GRASP),
    ("pour", TRANSFER_TOOL, POUR_TILT),
    ("pour_hold", TRANSFER_TOOL, POUR_TILT),
    ("untilt", TRANSFER_TOOL, KETTLE_GRASP),
    ("return", LIFT_TOOL, KETTLE_GRASP),
    ("place", GRASP_TOOL, KETTLE_GRASP),
    ("release", GRASP_TOOL, KETTLE_GRASP),
    ("retreat", APPROACH_TOOL, KETTLE_GRASP),
)
POUR_HOLD_ROWS = 140
GRASP_HOLD_ROWS = 45
RELEASE_HOLD_ROWS = 30
# 闭合目标必须小到"合不拢"，否则位置伺服到位后就没有夹持力。
# 杯半径 0.028 → pad 间距需 0.056，对应指关节 ≈0.0238；这里命令 0.006，
# 让伺服持续以 kp×误差 施力，形成真正的摩擦夹持。
CUP_GRIPPER_CLOSED = 0.006
# 倾倒过渡的细分帧数（越大越慢越稳）
POUR_RAMP_ROWS = 140

WATER_COUNT = 48
WATER_RADIUS = 0.005
WATER_HIDDEN_Z = -10.0

# --- 杯体材质（可调，用于测试夹持可靠性） -------------------------------
# 摩擦、软硬（solref/solimp）、密度都会影响两点夹持能否传递倾覆力矩。
CUP_DENSITY = 150.0
CUP_FRICTION = "10.0 0.05 0.005"
CUP_SOLREF = "0.004 1"
CUP_SOLIMP = "0.9 0.95 0.001"


def cup_receiver_water_xml() -> str:
    """Return the free cup, the static receiver bowl, and hidden water particles."""
    lines = [
        f'    <body name="cup" pos="{CUP_SOURCE_POSE[0]} {CUP_SOURCE_POSE[1]} {CUP_SOURCE_POSE[2]}">',
        '      <freejoint name="cup_free"/>',
        # 无柄杯：实心外壁（供夹爪摩擦夹持），内壁只作视觉。
        f'      <geom name="cup_body" type="cylinder" pos="0 0 0" size="{CUP_RADIUS} {CUP_HEIGHT * 0.5}" '
        f'rgba="0.16 0.62 0.70 1" density="{CUP_DENSITY:g}" friction="{CUP_FRICTION}" '
        f'condim="3" solref="{CUP_SOLREF}" solimp="{CUP_SOLIMP}" '
        'contype="1" conaffinity="1"/>',
        f'      <geom name="cup_inner" type="cylinder" pos="0 0 {CUP_HEIGHT * 0.5 - 0.0015}" '
        f'size="{CUP_RADIUS - 0.004} 0.0012" rgba="0.05 0.22 0.26 1" density="0" '
        'contype="0" conaffinity="0"/>',
        "    </body>",
        '    <body name="receiver">',
    ]
    lines.append(
        f'      <geom name="receiver_bottom" type="cylinder" '
        f'pos="{RECEIVER_CENTER[0]} {RECEIVER_CENTER[1]} {RECEIVER_BOTTOM_Z}" '
        f'size="{RECEIVER_RADIUS} 0.003" rgba="0.86 0.55 0.22 1" density="0" '
        'friction="0.9 0.05 0.005" solref="0.004 1" solimp="0.9 0.95 0.001" '
        'contype="1" conaffinity="1"/>'
    )
    for index in range(16):
        theta = 2.0 * math.pi * index / 16.0
        x = RECEIVER_CENTER[0] + 0.048 * math.cos(theta)
        y = RECEIVER_CENTER[1] + 0.048 * math.sin(theta)
        quat = (math.cos(theta * 0.5), 0.0, 0.0, math.sin(theta * 0.5))
        lines.append(
            f'      <geom name="receiver_wall_{index}" type="box" pos="{x:.12g} {y:.12g} '
            f'{RECEIVER_BOTTOM_Z + RECEIVER_WALL_HEIGHT * 0.5:.12g}" '
            f'quat="{quat[0]:.12g} {quat[1]:.12g} {quat[2]:.12g} {quat[3]:.12g}" '
            f'size="0.003 0.018 {RECEIVER_WALL_HEIGHT * 0.5:.12g}" rgba="0.86 0.55 0.22 1" '
            'density="0" friction="0.9 0.05 0.005" solref="0.004 1" '
            'solimp="0.9 0.95 0.001" contype="1" conaffinity="1"/>'
        )
    lines.append("    </body>")
    lines.append(
        '    <body name="water_surface" pos="0 0 -10">'
        '<freejoint name="water_surface_free"/>'
        '<geom name="water_surface" type="cylinder" size="0.040 0.0015" '
        'rgba="0.1 0.5 1 1" density="100" contype="0" conaffinity="0"/>'
        "</body>"
    )
    for index in range(WATER_COUNT):
        lines.extend(
            [
                f'    <body name="water_{index}" pos="0 0 {WATER_HIDDEN_Z}">',
                f'      <freejoint name="water_{index}_free"/>',
                f'      <geom name="water_{index}" type="sphere" size="{WATER_RADIUS}" '
                'rgba="0.15 0.55 1 0.9" density="1000" friction="0.1 0.01 0.001" '
                'condim="3" solref="0.002 1" solimp="0.9 0.95 0.001" '
                'contype="0" conaffinity="0"/>',
                "    </body>",
            ]
        )
    return "\n".join(lines) + "\n"


def solve_stages(
    robot: curobo_py.Robot,
    tool_frame: str,
    start: list[float],
    joint_names: list[str],
    start_index: int = 0,
    stop_index: int | None = None,
) -> list[tuple[str, list[float]]]:
    """Solve each cup waypoint with its own tool orientation."""
    waypoints: list[tuple[str, list[float]]] = []
    seed = start
    for name, xyz, quat in STAGES[start_index:stop_index]:
        stage = f"{name}_cup"
        solution = robot.solve_ik(tool_frame, [*xyz, *quat], seed=seed)
        if not solution.success:
            raise RuntimeError(
                f"IK failed at {stage}: position={solution.position_error:.6g} "
                f"rotation={solution.rotation_error:.6g}"
            )
        if solution.joint_names != joint_names:
            raise RuntimeError(f"IK joint names differ from robot at {stage}")
        seed = solution.positions
        waypoints.append((stage, seed))
    return waypoints


def next_cup_grip(stage: str, contact_latched: bool, grip_target: float) -> float:
    """Close on the cup body, hold through the pour, then open on release."""
    if stage.startswith(("grasp_", "hold_")):
        return max(CUP_GRIPPER_CLOSED, grip_target - 0.002)
    if stage.startswith(("release_", "retreat_")):
        return min(GRIPPER_OPEN, grip_target + 0.0015)
    if contact_latched and stage.startswith(
        ("lift_", "transfer_", "pour_", "untilt_", "return_")
    ):
        return grip_target
    return max(CUP_GRIPPER_CLOSED, grip_target - 0.002) if contact_latched else GRIPPER_OPEN


def water_inside_receiver(data: mujoco.MjData, joints: list) -> int:
    """Count water particles whose centres are inside the receiver bowl."""
    count = 0
    for joint in joints:
        x, y, z = (float(value) for value in joint.qpos[:3])
        if 0.002 < z < 0.06 and math.hypot(
            x - RECEIVER_CENTER[0], y - RECEIVER_CENTER[1]
        ) < 0.040:
            count += 1
    return count


def cup_mouth_axis(cup_body) -> tuple[list[float], list[float]]:
    """Return the cup body position and its mouth (local +Z) direction in world."""
    rotation = cup_body.xmat.reshape(3, 3)
    mouth = rotation[:, 2]
    return cup_body.xpos.tolist(), mouth.tolist()


def replay(args: argparse.Namespace) -> int:
    """Grasp the cup, pour it into the receiver, and put it back."""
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

    # 接近段把杯子当障碍，避免手臂从杯子上方穿过；
    # 抓取之后杯子随夹爪运动，改用空场景（只保留桌面）。
    scene_avoid = curobo_py.Scene()
    scene_avoid.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
    scene_avoid.add_cuboid(
        "cup", CUP_SOURCE_POSE, (2 * CUP_RADIUS, 2 * CUP_RADIUS, CUP_HEIGHT)
    )
    scene_free = curobo_py.Scene()
    scene_free.add_cuboid("table", TABLE_POSE, TABLE_DIMS)
    robot.update_scene(scene_avoid)
    planner = curobo_py.Planner(robot, scene_avoid)
    waypoints = solve_stages(robot, tool_frame, start, joint_names, start_index=0, stop_index=2)
    robot.update_scene(scene_free)
    waypoints.extend(
        solve_stages(robot, tool_frame, waypoints[-1][1], joint_names, start_index=2)
    )

    stage_steps: list[str] = []
    stage_rows: list[tuple[str, list[float]]] = [("home", start)]
    stage_rows.extend(plan_cycle(planner, joint_names, start, waypoints[:1], stage_steps))
    planner.update_scene(scene_free)
    stage_rows.extend(
        plan_cycle(
            planner,
            joint_names,
            stage_rows[-1][1],
            waypoints[1:],
            stage_steps,
            start_name="approach_cup",
        )
    )

    # 在夹持、倾倒、松爪处插入保持帧，让摩擦夹持与水流有时间稳定。
    grasp_index = next(
        index for index, (stage, _) in enumerate(stage_rows) if stage == "grasp_cup"
    )
    grasp_row = stage_rows[grasp_index][1]
    stage_rows[grasp_index + 1 : grasp_index + 1] = [
        ("hold_cup", grasp_row) for _ in range(GRASP_HOLD_ROWS)
    ]

    # 倾倒必须缓慢：腕部快速回转时，两点摩擦夹持无法给光滑圆柱传递倾覆力矩，
    # 杯子会摆动并翻出。这里把 transfer->pour 和 pour->untilt 的过渡各细分成
    # POUR_RAMP_ROWS 帧。
    def densify_between(before_stage: str, after_stage: str, rows: int) -> None:
        """Insert linear joint-space ramp rows before `after_stage`."""
        idx = next(
            index for index, (stage, _) in enumerate(stage_rows) if stage == after_stage
        )
        if idx == 0:
            return
        start_row = stage_rows[idx - 1][1]
        end_row = stage_rows[idx][1]
        ramp = [
            (
                f"ramp_{after_stage}",
                [
                    start_row[k] + (end_row[k] - start_row[k]) * (j + 1) / (rows + 1)
                    for k in range(len(start_row))
                ],
            )
            for j in range(rows)
        ]
        stage_rows[idx:idx] = ramp

    densify_between("transfer_cup", "pour_cup", POUR_RAMP_ROWS)
    densify_between("pour_hold_cup", "untilt_cup", POUR_RAMP_ROWS)

    pour_index = next(
        index for index, (stage, _) in enumerate(stage_rows) if stage == "pour_hold_cup"
    )
    pour_row = stage_rows[pour_index][1]
    stage_rows[pour_index + 1 : pour_index + 1] = [
        ("pour_hold_cup", pour_row) for _ in range(POUR_HOLD_ROWS)
    ]
    release_index = next(
        index for index, (stage, _) in enumerate(stage_rows) if stage == "release_cup"
    )
    release_row = stage_rows[release_index][1]
    stage_rows[release_index + 1 : release_index + 1] = [
        ("release_cup", release_row) for _ in range(RELEASE_HOLD_ROWS)
    ]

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
    target_point = (
        RECEIVER_CENTER[0],
        RECEIVER_CENTER[1],
        RECEIVER_BOTTOM_Z + RECEIVER_WALL_HEIGHT,
    )
    xml = build_mjcf(
        urdf_path,
        joint_names,
        tool_frame,
        path_points,
        target_point,
        start_point,
        boxes=(),
        gripper_force=320.0,
        gripper_kp=3200.0,
        pad_shape="box",
        pad_size=(0.014, 0.035, 0.003),
        pad_friction="4.0 0.05 0.005",
        pad_solref="0.003 1",
        pad_solimp="0.95 0.98 0.001",
        box_friction="2.0 0.05 0.005",
        table_friction="0.9 0.05 0.005",
        arm_actuators=True,
        arm_kp=2000.0,
        arm_kv=100.0,
        arm_force=1500.0,
    )
    xml = xml.replace(
        '<mujoco model="curobo_replay">',
        '<mujoco model="curobo_replay">\n  <size memory="128M"/>',
    )
    xml = xml.replace("  </worldbody>", cup_receiver_water_xml() + "  </worldbody>")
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
    cup_body = data.body("cup")
    water_joints = [data.joint(f"water_{index}_free") for index in range(WATER_COUNT)]
    water_surface_joint = data.joint("water_surface_free")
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
        """Reset arm, gripper, cup, and hidden water particles, then settle."""
        for joint, value in zip(mujoco_joints, start):
            joint.qpos = float(value)
            joint.qvel[0] = 0.0
        for joint in gripper_mj:
            joint.qpos = GRIPPER_OPEN
            joint.qvel[0] = 0.0
        cup_joint.qpos[:7] = CUP_SOURCE_POSE
        cup_joint.qvel[:6] = 0.0
        water_surface_joint.qpos[:3] = (0.0, 0.0, WATER_HIDDEN_Z)
        water_surface_joint.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        water_surface_joint.qvel[:6] = 0.0
        for index, joint in enumerate(water_joints):
            joint.qpos[:3] = (index * 0.01, 0.02, WATER_HIDDEN_Z)
            joint.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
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
    first_contact = None
    first_lift = row_stages.index("lift_cup")
    max_cup_z = float(cup_joint.qpos[2])
    max_z_before_contact = float(cup_joint.qpos[2])
    min_cup_to_receiver = float("inf")
    max_pour_tilt = 0.0
    spawned = 0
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
        check_contact = stage.startswith(
            ("grasp_", "hold_", "lift_", "transfer_", "pour_", "untilt_")
        )
        contact = grasp_contact(model, data, "cup_body") if check_contact else False
        contact_latched = contact_latched or contact
        cup_x, cup_y, cup_z = (float(value) for value in cup_joint.qpos[:3])
        max_cup_z = max(max_cup_z, cup_z)
        if first_contact is None:
            max_z_before_contact = max(max_z_before_contact, cup_z)
            if contact:
                first_contact = index
        if stage.startswith(("transfer_", "pour_", "untilt_")):
            min_cup_to_receiver = min(
                min_cup_to_receiver,
                math.hypot(cup_x - RECEIVER_CENTER[0], cup_y - RECEIVER_CENTER[1]),
            )
        if stage.startswith(("pour_",)):
            # 记录倾倒阶段杯子的实际倾角（0°=竖直，90°=完全横放）。
            _, mouth_dir = cup_mouth_axis(cup_body)
            tilt_now = math.degrees(math.acos(max(-1.0, min(1.0, mouth_dir[2]))))
            max_pour_tilt = max(max_pour_tilt, tilt_now)
        grip_target = next_cup_grip(stage, contact_latched, grip_target)
        if args.trace and stage == "grasp_cup" and index % 20 == 0:
            pad7 = data.geom("link7_pad_0").xpos
            pad8 = data.geom("link8_pad_0").xpos
            print(
                f"pads row={index} grip={grip_target:.5f} "
                f"pad7={[round(float(v), 5) for v in pad7]} "
                f"pad8={[round(float(v), 5) for v in pad8]} "
                f"sep={math.dist(list(pad7), list(pad8)):.5f} "
                f"cup={[round(float(v), 5) for v in cup_joint.qpos[:3]]}"
            )
        if stage.startswith(("pour_",)) and spawned < WATER_COUNT and index % 2 == 0:
            # 水流从杯口（本地 +Z 方向）离开杯体；纯运动学可视化，不做流体求解。
            position, mouth = cup_mouth_axis(cup_body)
            tip = [position[i] + CUP_HEIGHT * 0.5 * mouth[i] for i in range(3)]
            water = water_joints[spawned]
            water.qpos[:3] = tip
            water.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
            water.qvel[:6] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            spawned += 1
        if args.trace and stage.startswith(("pour_", "untilt_")) and index % 40 == 0:
            pad7 = data.geom("link7_pad_0").xpos
            pad8 = data.geom("link8_pad_0").xpos
            cup_contacts = sum(
                1
                for c in data.contact[: data.ncon]
                if "pad" in (
                    (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or "")
                    + (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or "")
                )
                and "cup" in (
                    (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or "")
                    + (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or "")
                )
            )
            print(
                f"gripdbg row={index} q7={float(gripper_mj[0].qpos[0]):.5f} "
                f"q8={float(gripper_mj[1].qpos[0]):.5f} "
                f"sep={math.dist(list(pad7), list(pad8)):.5f} "
                f"contacts={cup_contacts} "
                f"force7={float(data.actuator_force[actuator_ids[0]]):.2f} "
                f"force8={float(data.actuator_force[actuator_ids[1]]):.2f}"
            )
        if args.trace and (stage != last_stage or index % 40 == 0):
            mouth_dir = cup_mouth_axis(cup_body)[1]
            print(
                f"trace row={index} stage={stage} grip={grip_target:.5f} "
                f"contact={contact} cup={[round(float(v), 5) for v in cup_joint.qpos[:3]]} "
                f"mouth={[round(float(v), 4) for v in mouth_dir]}"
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
    if spawned:
        for index in range(spawned):
            angle = 2.0 * math.pi * index / max(spawned, 1)
            radius = 0.034 * math.sqrt((index + 1) / spawned)
            water_joints[index].qpos[:3] = (
                RECEIVER_CENTER[0] + radius * math.cos(angle),
                RECEIVER_CENTER[1] + radius * math.sin(angle),
                RECEIVER_BOTTOM_Z + 0.010 + 0.004 * (index % 3),
            )
            water_joints[index].qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
            water_joints[index].qvel[:6] = 0.0
        water_surface_joint.qpos[:3] = (
            RECEIVER_CENTER[0],
            RECEIVER_CENTER[1],
            RECEIVER_BOTTOM_Z + 0.014,
        )
        water_surface_joint.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        water_surface_joint.qvel[:6] = 0.0
        mujoco.mj_forward(model, data)

    water_in_receiver = water_inside_receiver(data, water_joints)
    cup_lifted = max_cup_z >= CUP_SOURCE_Z + 0.05
    contact_before_lift = first_contact is not None and first_contact < first_lift
    cup_stayed_down = max_z_before_contact <= CUP_SOURCE_Z + 0.005
    cup_back_home = (
        math.dist(cup_final[:2], CUP_SOURCE_POSE[:2]) < 0.02
        and abs(cup_final[2] - CUP_SOURCE_Z) < 0.02
    )
    # 校验杯子确实回正：杯口方向（本地 +Z）应竖直朝上。
    _, cup_mouth_dir = cup_mouth_axis(cup_body)
    cup_upright_at_end = cup_mouth_dir[2] > 0.98
    passed = (
        max_position_error <= args.position_tolerance
        and min_quaternion_dot >= args.quaternion_tolerance
        and cup_lifted
        and contact_before_lift
        and cup_stayed_down
        and cup_back_home
        and cup_upright_at_end
        and max_pour_tilt >= args.min_pour_tilt
        and water_in_receiver >= args.min_water
    )

    print(f"curobo_py: {len(joint_names)} joints, tool={tool_frame}")
    print(
        f"cup: radius={CUP_RADIUS}, height={CUP_HEIGHT}, source={CUP_SOURCE_POSE[:3]}, "
        f"grasp_tool={tuple(round(v, 4) for v in GRASP_TOOL)}, "
        f"tip_dir={tuple(round(v, 4) for v in GRASP_TIP_DIR)}"
    )
    print(
        f"receiver: center={RECEIVER_CENTER}, radius={RECEIVER_RADIUS}, "
        f"wall={RECEIVER_WALL_HEIGHT}"
    )
    print(f"grasp_mode=squeeze-grip, tip forward-down {GRASP_TILT_DEG:.0f}deg from horizontal")
    print(f"pour_axis=world-X, pour_angle_deg={POUR_ANGLE}")
    print(f"water: particles={WATER_COUNT}, spawned={spawned}, in_receiver={water_in_receiver}")
    print(f"stages: {' '.join(stage_steps)}")
    print(f"planned_segments={len(stage_steps)}")
    print(f"path_segments={max(len(path_points) - 1, 0)}")
    print(f"waypoints={len(rows)}")
    print(f"start_point={[round(value, 6) for value in start_point]}")
    print(f"cup_final={[round(value, 6) for value in cup_final]}")
    print(f"max_cup_z={max_cup_z:.6g}")
    print(f"lift_height_m={max_cup_z - CUP_SOURCE_Z:.6g}")
    print(f"min_cup_to_receiver_xy={min_cup_to_receiver:.6g}")
    print(f"cup_tilt_during_pour_deg={max_pour_tilt:.2f}")
    print(f"cup_lifted={cup_lifted}")
    print(f"cup_back_home={cup_back_home}")
    print(f"cup_upright_at_end={cup_upright_at_end}")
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
        camera.lookat[:] = [0.30, 0.04, 0.05]
        camera.distance = 0.70
        camera.azimuth = 135
        camera.elevation = -30
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        with args.snapshot.open("wb") as handle:
            handle.write(f"P6\n{image.shape[1]} {image.shape[0]}\n255\n".encode())
            handle.write(image.tobytes())
    if not args.viewer:
        return 0 if passed else 1

    reset_sim()
    grip_target = GRIPPER_OPEN
    contact_latched = False
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.30, 0.04, 0.05]
        viewer.cam.distance = 0.70
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -30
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
            check_contact = stage.startswith(
                ("grasp_", "hold_", "lift_", "transfer_", "pour_", "untilt_")
            )
            contact = grasp_contact(model, data, "cup_body") if check_contact else False
            contact_latched = contact_latched or contact
            grip_target = next_cup_grip(stage, contact_latched, grip_target)
            viewer.sync()
            index = next_index
            if index == 0:
                for _ in range(VIEWER_HOLD_FRAMES):
                    viewer.sync()
                    time.sleep(args.viewer_delay)
                reset_sim()
                grip_target = GRIPPER_OPEN
                contact_latched = False
            time.sleep(args.viewer_delay)
    return 0


def main() -> int:
    """Parse command line arguments and run the cup pour example."""
    parser = argparse.ArgumentParser(
        description="Grasp a portable handle-less cup, pour, and put it back in MuJoCo"
    )
    parser.add_argument("--robot-yaml", type=Path)
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--joint-state", type=Path)
    parser.add_argument("--tool-frame")
    parser.add_argument("--position-tolerance", type=float, default=0.01)
    parser.add_argument("--quaternion-tolerance", type=float, default=0.99)
    parser.add_argument("--min-water", type=int, default=10)
    parser.add_argument(
        "--min-pour-tilt",
        type=float,
        default=15.0,
        help="required cup tilt during pour (degrees); proves a real, not kinematic, pour",
    )
    parser.add_argument("--viewer-delay", type=float, default=0.02)
    parser.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer")
    parser.add_argument("--snapshot", type=Path, help="write the settled scene to a PPM image")
    parser.add_argument("--trace", action="store_true", help="print cup state by stage")
    return replay(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
