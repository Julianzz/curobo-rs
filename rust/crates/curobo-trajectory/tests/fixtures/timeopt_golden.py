#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent oracle for `cargo test -p curobo-trajectory timeopt_golden`.

This script never imports the Rust crate or cuRobo. It parses the Franka URDF
with `xml.etree`, folds the chain into a flat URDF embedded in the fixture,
computes rigid-body torques with its own float64 recursive Newton-Euler pass,
rebuilds the schema-3 time-opt tables from the clamped cubic basis, and solves
the documented fixed-path timing program with a dense float64 primal-dual
interior-point method. The Rust reference uses `curobo-kinematics` RNEA and a
banded-support f32 assembly of the same program, so agreement checks both the
model and the solver.

Run from the crate directory:  python3 tests/fixtures/timeopt_golden.py
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

DEGREE = 3
SUPPORT = 4
SPEED_CONTROLS = 32
SPEED_SPANS = SPEED_CONTROLS - DEGREE
QUADRATURE = 6
KNOTS = 12
DOF = 7
LANES = 1
INTERVALS = 64
MAX_ITERATIONS = 200
LIMIT_SCALE = 0.95
JERK_LIMIT_SCALE = 0.95
GAP_TOLERANCE = 1.0e-10
FEASIBILITY_TOLERANCE = 2.0e-5
SPEED_FLOOR = 1.0e-20
STEP_FRACTION = 0.995
SEED_MARGIN = 1.0e-4
GRAVITY = np.array([0.0, 0.0, -9.81])

ROOT = Path(__file__).resolve().parents[5]
FRANKA_URDF = ROOT / "curobo/content/assets/robot/franka_description/franka_panda.urdf"


def f32(value) -> float:
    return float(np.float32(value))


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def axis_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def parse_origin(node) -> tuple[np.ndarray, np.ndarray]:
    if node is None:
        return np.zeros(3), np.eye(3)
    xyz = np.array([f32(v) for v in node.get("xyz", "0 0 0").split()])
    rpy = [f32(v) for v in node.get("rpy", "0 0 0").split()]
    return xyz, rpy_matrix(*rpy)


def parse_franka():
    tree = ET.parse(FRANKA_URDF)
    root = tree.getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    joints = [joint for joint in root.findall("joint")]
    by_parent = {}
    for joint in joints:
        by_parent.setdefault(joint.find("parent").get("link"), []).append(joint)
    chain = []
    current = "panda_link0"
    while current != "panda_hand":
        next_joint = by_parent[current][0]
        chain.append(next_joint)
        current = next_joint.find("child").get("link")
    return links, chain


def link_inertial(link) -> tuple[float, np.ndarray, np.ndarray]:
    inertial = link.find("inertial")
    if inertial is None:
        mass = 0.01
        return mass, np.zeros(3), np.diag([1.0e-4 * mass] * 3)
    mass = f32(float(inertial.find("mass").get("value")))
    com, rotation = parse_origin(inertial.find("origin"))
    node = inertial.find("inertia")
    values = {key: f32(float(node.get(key, "0"))) for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")}
    matrix = np.array(
        [
            [values["ixx"], values["ixy"], values["ixz"]],
            [values["ixy"], values["iyy"], values["iyz"]],
            [values["ixz"], values["iyz"], values["izz"]],
        ]
    )
    return mass, com, rotation @ matrix @ rotation.T


def flat_urdf(links, chain) -> str:
    names = ["panda_link0"] + [joint.find("child").get("link") for joint in chain]
    lines = ['<?xml version="1.0"?>', '<robot name="franka_timeopt_chain">']
    for name in names:
        mass, com, inertia = link_inertial(links[name])
        lines.append(f'  <link name="{name}">')
        lines.append("    <inertial>")
        lines.append(
            "      <origin xyz=\"{:.9g} {:.9g} {:.9g}\" rpy=\"0 0 0\"/>".format(*com)
        )
        lines.append(f'      <mass value="{mass:.9g}"/>')
        lines.append(
            '      <inertia ixx="{:.9g}" iyy="{:.9g}" izz="{:.9g}" ixy="{:.9g}" ixz="{:.9g}" iyz="{:.9g}"/>'.format(
                inertia[0, 0],
                inertia[1, 1],
                inertia[2, 2],
                inertia[0, 1],
                inertia[0, 2],
                inertia[1, 2],
            )
        )
        lines.append("    </inertial>")
        lines.append("  </link>")
    for joint in chain:
        name = joint.get("name")
        kind = joint.get("type")
        xyz, rotation = parse_origin(joint.find("origin"))
        rpy = [f32(v) for v in joint.find("origin").get("rpy", "0 0 0").split()]
        lines.append(f'  <joint name="{name}" type="{kind}">')
        lines.append(
            "    <origin xyz=\"{:.9g} {:.9g} {:.9g}\" rpy=\"{:.9g} {:.9g} {:.9g}\"/>".format(
                *xyz, *rpy
            )
        )
        lines.append(f'    <parent link="{joint.find("parent").get("link")}"/>')
        lines.append(f'    <child link="{joint.find("child").get("link")}"/>')
        if kind != "fixed":
            axis = [f32(v) for v in joint.find("axis").get("xyz").split()]
            lines.append('    <axis xyz="{:.9g} {:.9g} {:.9g}"/>'.format(*axis))
            limit = joint.find("limit")
            lines.append(
                '    <limit lower="{:.9g}" upper="{:.9g}" effort="{:.9g}" velocity="{:.9g}"/>'.format(
                    f32(float(limit.get("lower"))),
                    f32(float(limit.get("upper"))),
                    f32(float(limit.get("effort"))),
                    f32(float(limit.get("velocity"))),
                )
            )
        lines.append("  </joint>")
    lines.append("</robot>")
    return "\n".join(lines)


def build_chain(links, chain):
    bodies = []
    for joint in chain:
        kind = joint.get("type")
        xyz, rotation = parse_origin(joint.find("origin"))
        axis = None
        if kind != "fixed":
            axis = np.array([f32(v) for v in joint.find("axis").get("xyz").split()])
        mass, com, inertia = link_inertial(links[joint.find("child").get("link")])
        bodies.append(
            dict(rotation=rotation, offset=xyz, axis=axis, mass=mass, com=com, inertia=inertia)
        )
    return bodies


def parse_joint_rotation(body, angle):
    if body["axis"] is None:
        return None, body["rotation"]
    return body["axis"], body["rotation"] @ axis_matrix(body["axis"], angle)


def rnea_chain(bodies, position, velocity, acceleration):
    """Recursive Newton-Euler with gravity, returning one torque per moving joint."""
    torque = np.zeros(len(position))
    parent_omega = np.zeros(3)
    parent_alpha = np.zeros(3)
    parent_linear = -GRAVITY.copy()
    frames = []
    moving = -1
    for body in bodies:
        if body["axis"] is not None:
            moving += 1
        angle = position[moving] if moving >= 0 and body["axis"] is not None else 0.0
        _, rotation = parse_joint_rotation(body, angle)
        local_omega = rotation.T @ parent_omega
        if body["axis"] is None:
            joint_omega = np.zeros(3)
            joint_alpha = np.zeros(3)
        else:
            joint_omega = body["axis"] * velocity[moving]
            joint_alpha = body["axis"] * acceleration[moving]
        body_omega = local_omega + joint_omega
        body_alpha = rotation.T @ parent_alpha + joint_alpha + np.cross(local_omega, joint_omega)
        offset = body["offset"]
        parent_linear_next = (
            parent_linear
            + np.cross(parent_alpha, offset)
            + np.cross(parent_omega, np.cross(parent_omega, offset))
        )
        body_linear = rotation.T @ parent_linear_next
        com = body["com"]
        force = body["mass"] * (
            body_linear
            + np.cross(body_alpha, com)
            + np.cross(body_omega, np.cross(body_omega, com))
        )
        moment = (
            body["inertia"] @ body_alpha
            + np.cross(body_omega, body["inertia"] @ body_omega)
            + np.cross(com, force)
        )
        frames.append((rotation, offset, force, moment, body["axis"], moving))
        parent_omega, parent_alpha, parent_linear = body_omega, body_alpha, body_linear
    force_up = np.zeros(3)
    moment_up = np.zeros(3)
    for rotation, offset, force, moment, axis, index in reversed(frames):
        total_force = force + force_up
        total_moment = moment + moment_up
        if axis is not None:
            torque[index] = float(axis @ total_moment)
        force_up = rotation @ total_force
        moment_up = rotation @ total_moment + np.cross(offset, rotation @ total_force)
    return torque


def basis_value(index: int, degree: int, sample: float) -> float:
    def knot(i: int) -> float:
        if i < DEGREE:
            return 0.0
        if i <= SPEED_SPANS + DEGREE:
            return (i - DEGREE) / SPEED_SPANS
        return 1.0

    if degree == 0:
        left = knot(index)
        right = knot(index + 1)
        closed = sample == 1.0 and right == 1.0 and left < 1.0
        return 1.0 if sample >= left and (sample < right or closed) else 0.0
    value = 0.0
    left = knot(index + degree) - knot(index)
    if left != 0.0:
        value += (sample - knot(index)) / left * basis_value(index, degree - 1, sample)
    right = knot(index + degree + 1) - knot(index + 1)
    if right != 0.0:
        value += (
            (knot(index + degree + 1) - sample)
            / right
            * basis_value(index + 1, degree - 1, sample)
        )
    return value


def basis_derivative(index: int, degree: int, order: int, sample: float) -> float:
    if order == 0:
        return basis_value(index, degree, sample)
    if degree == 0:
        return 0.0

    def knot(i: int) -> float:
        if i < DEGREE:
            return 0.0
        if i <= SPEED_SPANS + DEGREE:
            return (i - DEGREE) / SPEED_SPANS
        return 1.0

    derivative = 0.0
    left = knot(index + degree) - knot(index)
    if left != 0.0:
        derivative += basis_derivative(index, degree - 1, order - 1, sample) / left
    right = knot(index + degree + 1) - knot(index + 1)
    if right != 0.0:
        derivative -= basis_derivative(index + 1, degree - 1, order - 1, sample) / right
    return degree * derivative


def basis_at(sample: float):
    span = min(int(sample * SPEED_SPANS), SPEED_SPANS - 1)
    values = np.array([basis_value(span + slot, DEGREE, sample) for slot in range(SUPPORT)])
    first = np.array(
        [basis_derivative(span + slot, DEGREE, 1, sample) for slot in range(SUPPORT)]
    )
    second = np.array(
        [basis_derivative(span + slot, DEGREE, 2, sample) for slot in range(SUPPORT)]
    )
    return values, first, second


def gauss_legendre(order: int):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return 0.5 * (nodes + 1.0), 0.5 * weights


def build_tables(knots: int, dof: int, intervals: int, reference: bool):
    spans = knots + 2 + int(reference)
    internal = spans - 1
    points = intervals + 1 + 2 * internal + (SPEED_SPANS - 1)
    grid = list(np.linspace(0.0, 1.0, intervals + 1))
    grid += [index / spans for index in range(1, spans)]
    grid += [index / spans for index in range(1, spans)]
    grid += [index / SPEED_SPANS for index in range(1, SPEED_SPANS)]
    grid = np.array(grid, dtype=np.float64)
    segments = np.minimum(np.floor(grid * spans).astype(np.int64), spans - 1)
    local = grid * spans - segments
    uniform = intervals + 1
    segments[uniform : uniform + internal] = np.arange(internal)
    local[uniform : uniform + internal] = 1.0
    segments[uniform + internal : uniform + 2 * internal] = np.arange(1, spans)
    local[uniform + internal : uniform + 2 * internal] = 0.0
    point_first = np.minimum((grid * SPEED_SPANS).astype(np.int64), SPEED_SPANS - 1)
    basis = np.zeros((3, points, SUPPORT))
    for point in range(points):
        values, first, second = basis_at(grid[point])
        basis[0, point] = values
        basis[1, point] = first
        basis[2, point] = second
    nodes, weights = gauss_legendre(QUADRATURE)
    time_basis = np.zeros((intervals * QUADRATURE, SUPPORT))
    time_first = np.zeros(intervals * QUADRATURE, dtype=np.int64)
    for interval in range(intervals):
        for node in range(QUADRATURE):
            sample = (interval + 0.5 * (1.0 + nodes[node])) / intervals
            row = interval * QUADRATURE + node
            time_first[row] = min(int(sample * SPEED_SPANS), SPEED_SPANS - 1)
            time_basis[row] = basis_at(sample)[0]
    polynomial = np.zeros(SPEED_SPANS * 4 * SPEED_CONTROLS)
    for span in range(SPEED_SPANS):
        left = span / SPEED_SPANS
        for power, order in enumerate((3, 2, 1, 0)):
            for slot in range(SUPPORT):
                polynomial[(span * 4 + power) * SPEED_CONTROLS + span + slot] = (
                    basis_derivative(span + slot, DEGREE, order, left) / (1.0, 1.0, 2.0, 6.0)[order]
                )
    return dict(
        knots=knots,
        dof=dof,
        intervals=intervals,
        reference=reference,
        spans=spans,
        points=points,
        grid=grid,
        segments=segments,
        local=local,
        point_first=point_first,
        basis=basis,
        time_basis=time_basis,
        time_first=time_first,
        time_weights=weights,
        polynomial=polynomial,
        nodes=nodes,
    )


def sample_path(tables, controls, start, goal, reference: bool, knot_dt: float = 0.0):
    knots = tables["knots"]
    dof = tables["dof"]
    points = tables["points"]
    start_offset = 0 if reference else 1
    spans = tables["spans"]
    boundary = np.tile(start, (SUPPORT, 1))
    path = np.zeros((4, points, dof))
    for point in range(points):
        segment = tables["segments"][point]
        local = tables["local"][point]
        values, first, second, third = cubic_rows(local)
        support = np.zeros((SUPPORT, dof))
        for slot in range(SUPPORT):
            control = segment + start_offset + slot
            if control < 4:
                support[slot] = boundary[control]
            elif control >= knots + 3:
                support[slot] = goal
            else:
                support[slot] = controls[control - 4]
        centered = support - support[0]
        path[0, point] = values @ support
        path[1, point] = (first @ centered) * spans
        path[2, point] = (second @ centered) * spans * spans
        path[3, point] = (third @ centered) * spans * spans * spans
    return path, boundary


def cubic_rows(local: float):
    one_minus = 1.0 - local
    values = np.array(
        [
            one_minus**3 / 6.0,
            (4.0 - 6.0 * local**2 + 3.0 * local**3) / 6.0,
            (1.0 + 3.0 * local + 3.0 * local**2 - 3.0 * local**3) / 6.0,
            local**3 / 6.0,
        ]
    )
    first = np.array(
        [
            -0.5 * one_minus**2,
            0.5 * (3.0 * local**2 - 4.0 * local),
            0.5 * (1.0 + 2.0 * local - 3.0 * local**2),
            0.5 * local**2,
        ]
    )
    second = np.array([one_minus, 3.0 * local - 2.0, 1.0 - 3.0 * local, local])
    third = np.array([-1.0, 3.0, -3.0, 1.0])
    return values, first, second, third


def build_rows(tables, path, gravity, slope, curvature, roots, base, limits, fixed):
    """Linear constraint rows: velocity, signed acceleration, signed effort, positivity.

    The jerk bound is not part of this linear system: `feasible_scale` enforces it
    with one global time scale after the solve, which is exact because jerk scales
    as the three-halves power of the squared-speed scale.
    """
    dof = tables["dof"]
    points = tables["points"]
    basis = tables["basis"]
    rows = []
    for point in range(points):
        first = int(tables["point_first"][point])
        values = basis[0, point]
        slopes = basis[1, point]
        curvatures = basis[2, point]
        for joint in range(dof):
            velocity = path[1, point, joint]
            acceleration = path[2, point, joint]
            if not (point == 0 and fixed > 0):
                limit = limits["velocity"][joint]
                rows.append((first, base * velocity * velocity * values / (limit * limit), 1.0))
                limit = limits["acceleration"][joint]
                coeff = base * (acceleration * values + 0.5 * velocity * slopes) / limit
                rows.append((first, coeff, 1.0))
                rows.append((first, -coeff, 1.0))
                scale = max(
                    abs(limits["effort_lower"][joint]),
                    abs(limits["effort_upper"][joint]),
                    1.0e-12,
                )
                coeff = (
                    base
                    * (0.5 * slope[point, joint] * slopes + curvature[point, joint] * values)
                    / scale
                )
                rows.append(
                    (
                        first,
                        coeff,
                        (limits["effort_upper"][joint] - gravity[point, joint]) / scale,
                    )
                )
                rows.append(
                    (
                        first,
                        -coeff,
                        (gravity[point, joint] - limits["effort_lower"][joint]) / scale,
                    )
                )
            coeff = (
                roots[point]
                * (
                    path[3, point, joint] * values
                    + 1.5 * path[2, point, joint] * slopes
                    + 0.5 * path[1, point, joint] * curvatures
                )
                / limits["jerk"][joint]
            )
            rows.append((first, coeff, 1.0))
            rows.append((first, -coeff, 1.0))
    for control in range(SPEED_CONTROLS):
        first = min(control, SPEED_SPANS - 1)
        coeff = np.zeros(SUPPORT)
        coeff[control - first] = -1.0
        rows.append((first, coeff, 0.0))
    return rows


def stationary_node(path, node):
    return bool(
        np.all(path[1, node] == 0.0)
        and np.all(path[2, node] == 0.0)
        and np.all(path[3, node] == 0.0)
    )


def row_matrix(rows):
    matrix = np.zeros((len(rows), SPEED_CONTROLS))
    for index, (first, coeff, _) in enumerate(rows):
        matrix[index, first : first + SUPPORT] = coeff
    return matrix


def row_values(rows, controls):
    matrix = row_matrix(rows)
    bounds = np.array([bound for _, _, bound in rows])
    del controls
    return matrix, bounds


def assemble(tables, path, rows, controls, slack, dual, fixed):
    hessian = np.zeros((SPEED_CONTROLS, SPEED_CONTROLS))
    gradient = np.zeros(SPEED_CONTROLS)
    weight = 1.0 / (tables["intervals"] + 1)
    basis = tables["basis"]
    for node in range(tables["intervals"] + 1):
        if stationary_node(path, node):
            continue
        first = int(tables["point_first"][node])
        values = basis[0, node]
        speed = max(float(values @ controls[first : first + SUPPORT]), SPEED_FLOOR)
        inverse = 1.0 / speed
        root = math.sqrt(inverse)
        g = -0.5 * weight * inverse * root
        h = 0.75 * weight * inverse * inverse * root
        gradient[first : first + SUPPORT] += g * values
        hessian[np.ix_(range(first, first + SUPPORT), range(first, first + SUPPORT))] += h * np.outer(
            values, values
        )
    for index, (first, coeff, _) in enumerate(rows):
        w = dual[index] / max(slack[index], 1.0e-12)
        gradient[first : first + SUPPORT] += dual[index] * coeff
        hessian[np.ix_(range(first, first + SUPPORT), range(first, first + SUPPORT))] += w * np.outer(
            coeff, coeff
        )
    for index in range(fixed):
        hessian[index, :] = 0.0
        hessian[:, index] = 0.0
        hessian[index, index] = 1.0
        gradient[index] = 0.0
    return hessian, gradient


def fraction(step, value):
    bound = 1.0
    for direction, current in zip(step, value):
        if direction < 0.0:
            bound = min(bound, -current / direction)
    return float(np.clip(bound, 0.0, 1.0))


def cholesky_solve(matrix, rhs):
    for jitter in (0.0, 1.0e-8, 1.0e-7, 1.0e-6):
        try:
            factor = np.linalg.cholesky(matrix + jitter * np.eye(matrix.shape[0]))
        except np.linalg.LinAlgError:
            continue
        intermediate = np.linalg.solve(factor, rhs)
        return np.linalg.solve(factor.T, intermediate)
    raise RuntimeError("normal matrix is not positive definite")


def solve_step(tables, path, rows, controls, slack, dual, target, fixed):
    matrix, bounds = row_values(rows, controls)
    hessian, gradient = assemble(tables, path, rows, controls, slack, dual, fixed)
    scale = 1.0 / np.sqrt(np.maximum(np.diag(hessian), 1.0e-20))
    scaled = hessian * np.outer(scale, scale)
    primal = matrix @ controls + slack - bounds
    complementarity = slack * dual - target
    rhs = -gradient + matrix.T @ (
        (complementarity - dual * primal) / np.maximum(slack, 1.0e-12)
    )
    rhs[:fixed] = 0.0
    solution = cholesky_solve(scaled, rhs * scale) * scale
    step_slack = -primal - matrix @ solution
    step_dual = (-complementarity + dual * primal + dual * (matrix @ solution)) / np.maximum(
        slack, 1.0e-12
    )
    return solution, step_slack, step_dual


def interior_point(tables, path, rows, controls, fixed, iterations):
    matrix, bounds = row_values(rows, controls)
    slack = np.maximum(bounds - matrix @ controls, 1.0e-4)
    dual = np.full(len(rows), 1.0e-4)
    for _ in range(iterations):
        gap = float(np.mean(slack * dual))
        primal = float(np.max(np.abs(matrix @ controls + slack - bounds)))
        if not math.isfinite(gap) or (gap <= GAP_TOLERANCE and primal <= 1.0e-6):
            break
        target = np.zeros(len(rows))
        step, step_slack, step_dual = solve_step(
            tables, path, rows, controls, slack, dual, target, fixed
        )
        affine = min(fraction(step_slack, slack), fraction(step_dual, dual))
        gap_affine = float(np.mean((slack + affine * step_slack) * (dual + affine * step_dual)))
        ratio = float(np.clip(gap_affine / gap, 0.0, 1.0)) if gap > 0.0 else 0.0
        target = ratio**3 * gap - step_slack * step_dual
        step, step_slack, step_dual = solve_step(
            tables, path, rows, controls, slack, dual, target, fixed
        )
        alpha = min(fraction(step_slack, slack), fraction(step_dual, dual)) * STEP_FRACTION
        if not math.isfinite(alpha) or alpha < 1.0e-10:
            break
        controls = controls + alpha * step
        slack = slack + alpha * step_slack
        dual = dual + alpha * step_dual
    if np.any(~np.isfinite(controls)) or np.any(controls <= 0.0):
        raise RuntimeError("interior point left the positive orthant")
    return controls


def seed_bounds(tables, path, gravity, slope, curvature, limits):
    knots = tables["knots"]
    dof = tables["dof"]
    points = tables["points"]
    high = math.inf
    low = 0.0
    torque_high = math.inf
    torque_low = 0.0
    torque_valid = True
    for point in range(points):
        for joint in range(dof):
            velocity = abs(path[1, point, joint])
            acceleration = abs(path[2, point, joint])
            jerk = abs(path[3, point, joint])
            if velocity > 0.0:
                ratio = limits["velocity"][joint] / velocity
                high = min(high, ratio * ratio)
            if acceleration > 0.0:
                high = min(high, limits["acceleration"][joint] / acceleration)
            if jerk > 0.0:
                high = min(high, (limits["jerk"][joint] / jerk) ** (2.0 / 3.0))
            b = curvature[point, joint]
            g = gravity[point, joint]
            lower = limits["effort_lower"][joint]
            upper = limits["effort_upper"][joint]
            if b != 0.0:
                left = (lower - g) / b
                right = (upper - g) / b
                torque_low = max(torque_low, min(left, right))
                torque_high = min(torque_high, max(left, right))
                torque_valid = torque_valid and math.isfinite(left) and math.isfinite(right)
            else:
                torque_valid = torque_valid and lower <= g <= upper
    if not torque_valid:
        raise RuntimeError("effort limit is unreachable")
    high = min(high, torque_high)
    low = torque_low
    if high <= 0.0 or high < low:
        raise RuntimeError("path has no feasible squared-speed seed")
    high = high if math.isfinite(high) else 1.0
    margin = SEED_MARGIN * (high - low)
    base = max(0.5 * (high + low), 1.0e-12)
    return base


def feasible_scale(tables, path, gravity, slope, curvature, timing, limits):
    basis = tables["basis"]
    beta = 1.0
    for point in range(tables["points"]):
        first = int(tables["point_first"][point])
        speed = float(basis[0, point] @ timing[first : first + SUPPORT])
        slope_value = float(basis[1, point] @ timing[first : first + SUPPORT])
        curvature_value = float(basis[2, point] @ timing[first : first + SUPPORT])
        speed = max(speed, 0.0)
        root = math.sqrt(speed)
        for joint in range(tables["dof"]):
            velocity = abs(path[1, point, joint] * root)
            acceleration = abs(path[2, point, joint] * speed + 0.5 * path[1, point, joint] * slope_value)
            jerk = abs(
                root
                * (
                    path[3, point, joint] * speed
                    + 1.5 * path[2, point, joint] * slope_value
                    + 0.5 * path[1, point, joint] * curvature_value
                )
            )
            ratio = velocity / limits["velocity"][joint]
            if ratio > 1.0:
                beta = min(beta, 1.0 / (ratio * ratio))
            ratio = acceleration / limits["acceleration"][joint]
            if ratio > 1.0:
                beta = min(beta, 1.0 / ratio)
            ratio = jerk / limits["jerk"][joint]
            if ratio > 1.0:
                beta = min(beta, (1.0 / ratio) ** (2.0 / 3.0))
            dynamic = 0.5 * slope[point, joint] * slope_value + curvature[point, joint] * speed
            torque = gravity[point, joint] + dynamic
            lower = limits["effort_lower"][joint]
            upper = limits["effort_upper"][joint]
            if torque > upper or torque < lower:
                if dynamic > 0.0:
                    allowed = (upper - gravity[point, joint]) / dynamic
                elif dynamic < 0.0:
                    allowed = (lower - gravity[point, joint]) / dynamic
                else:
                    raise RuntimeError("gravity torque is unreachable")
                if not math.isfinite(allowed) or allowed <= 0.0:
                    raise RuntimeError("effort limit is unreachable")
                beta = min(beta, allowed)
    return min(beta, 1.0)


def finish(tables, path, timing, bodies):
    dof = tables["dof"]
    points = tables["points"]
    intervals = tables["intervals"]
    nodes = intervals + 1
    basis = tables["basis"]
    position = np.zeros((nodes, dof))
    velocity = np.zeros((nodes, dof))
    acceleration = np.zeros((nodes, dof))
    jerk = np.zeros((nodes, dof))
    for node in range(nodes):
        first = int(tables["point_first"][node])
        speed = max(float(basis[0, node] @ timing[first : first + SUPPORT]), 0.0)
        slope_value = float(basis[1, node] @ timing[first : first + SUPPORT])
        curvature_value = float(basis[2, node] @ timing[first : first + SUPPORT])
        root = math.sqrt(speed)
        position[node] = path[0, node]
        velocity[node] = path[1, node] * root
        acceleration[node] = path[2, node] * speed + 0.5 * path[1, node] * slope_value
        jerk[node] = root * (
            path[3, node] * speed
            + 1.5 * path[2, node] * slope_value
            + 0.5 * path[1, node] * curvature_value
        )
    torque = np.zeros((nodes, dof))
    for node in range(nodes):
        torque[node] = np.array(
            rnea_chain(bodies, position[node], velocity[node], acceleration[node])
        )
    dt = np.zeros(intervals)
    times = np.zeros(nodes)
    for interval in range(intervals):
        cell = 0.0
        for node in range(QUADRATURE):
            row = interval * QUADRATURE + node
            first = int(tables["time_first"][row])
            speed = float(tables["time_basis"][row] @ timing[first : first + SUPPORT])
            cell += tables["time_weights"][node] / math.sqrt(max(speed, SPEED_FLOOR))
        dt[interval] = cell / intervals
        times[interval + 1] = times[interval] + dt[interval]
    return dict(
        position=position,
        velocity=velocity,
        acceleration=acceleration,
        jerk=jerk,
        torque=torque,
        dt=dt,
        time=times,
        duration=float(times[intervals]),
    )


def golden_path():
    start = np.array([0.0, -0.6, 0.0, -1.9, 0.0, 1.6, 0.8], dtype=np.float64)
    goal = np.array([0.35, -0.15, -0.3, -1.35, 0.35, 1.05, 1.15], dtype=np.float64)
    phase = np.array([0.0, 0.7, 1.4, 2.1, 2.8, 3.5, 4.2])
    amplitude = np.array([0.10, 0.12, 0.08, 0.14, 0.10, 0.12, 0.09])
    controls = np.zeros((KNOTS, DOF))
    for knot in range(KNOTS):
        t = (knot + 1) / KNOTS
        smooth = 0.5 * (1.0 - math.cos(math.pi * t))
        controls[knot] = start + (goal - start) * smooth + amplitude * math.sin(math.pi * t) * np.sin(
            3.0 * math.pi * t + phase
        )
    controls[-1] = goal
    return np.float32(controls).astype(np.float64), np.float32(start).astype(np.float64), np.float32(goal).astype(np.float64)


def main():
    links, chain = parse_franka()
    bodies = build_chain(links, chain)
    urdf_text = flat_urdf(links, chain)
    tables = build_tables(KNOTS, DOF, INTERVALS, False)
    controls, start, goal = golden_path()
    path, _ = sample_path(tables, controls, start, goal, False)
    points = tables["points"]
    gravity = np.zeros((points, DOF))
    slope = np.zeros((points, DOF))
    curvature = np.zeros((points, DOF))
    zeros = np.zeros(DOF)
    for point in range(points):
        position = path[0, point]
        gravity[point] = np.array(rnea_chain(bodies, position, zeros, zeros))
        immediate = np.array(rnea_chain(bodies, position, zeros, path[1, point]))
        moving = np.array(rnea_chain(bodies, position, path[1, point], path[2, point]))
        slope[point] = immediate - gravity[point]
        curvature[point] = moving - gravity[point]
    velocity_limits = np.array(
        [f32(float(joint.find("limit").get("velocity"))) for joint in chain if joint.get("type") != "fixed"]
    )
    effort = 0.30 * np.array(
        [f32(float(joint.find("limit").get("effort"))) for joint in chain if joint.get("type") != "fixed"]
    )
    limits = dict(
        velocity=velocity_limits * LIMIT_SCALE,
        acceleration=np.full(DOF, f32(15.0) * LIMIT_SCALE),
        jerk=np.full(DOF, f32(500.0) * JERK_LIMIT_SCALE),
        effort_lower=-effort * LIMIT_SCALE,
        effort_upper=effort * LIMIT_SCALE,
    )
    base = seed_bounds(tables, path, gravity, slope, curvature, limits)
    fixed = 0
    roots = np.full(points, math.sqrt(base))
    rows = build_rows(tables, path, gravity, slope, curvature, roots, base, limits, fixed)
    controls_y = interior_point(tables, path, rows, np.ones(SPEED_CONTROLS), fixed, MAX_ITERATIONS)
    timing = controls_y * base
    for _ in range(2):
        scale = feasible_scale(tables, path, gravity, slope, curvature, timing, limits)
        if scale >= 1.0:
            break
        timing = timing * scale
    result = finish(tables, path, timing, bodies)
    sections = {}
    sections["timeopt_config"] = [KNOTS, DOF, LANES, INTERVALS, MAX_ITERATIONS, 0]
    sections["timeopt_scalars"] = [LIMIT_SCALE, JERK_LIMIT_SCALE, GAP_TOLERANCE, FEASIBILITY_TOLERANCE]
    sections["timeopt_limits_velocity"] = velocity_limits
    sections["timeopt_limits_acceleration"] = np.full(DOF, f32(15.0))
    sections["timeopt_limits_jerk"] = np.full(DOF, f32(500.0))
    sections["timeopt_limits_effort_lower"] = -effort
    sections["timeopt_limits_effort_upper"] = effort
    sections["timeopt_controls"] = controls.reshape(-1)
    sections["timeopt_start"] = start
    sections["timeopt_goal"] = goal
    sections["table_points"] = [points]
    sections["table_grid"] = tables["grid"]
    sections["table_segments"] = tables["segments"]
    sections["table_local"] = tables["local"]
    sections["table_point_first"] = tables["point_first"]
    sections["table_basis"] = tables["basis"].reshape(-1)
    sections["table_time_basis"] = tables["time_basis"].reshape(-1)
    sections["table_time_first"] = tables["time_first"]
    sections["table_time_weights"] = tables["time_weights"]
    sections["table_polynomial"] = tables["polynomial"]
    sections["table_nodes"] = tables["nodes"]
    sections["gold_gravity"] = gravity.reshape(-1)
    sections["gold_slope"] = slope.reshape(-1)
    sections["gold_curvature"] = curvature.reshape(-1)
    sections["gold_timing"] = timing
    sections["gold_duration"] = [result["duration"]]
    sections["gold_time"] = result["time"]
    sections["gold_dt"] = result["dt"]
    sections["gold_position"] = result["position"].reshape(-1)
    sections["gold_velocity"] = result["velocity"].reshape(-1)
    sections["gold_acceleration"] = result["acceleration"].reshape(-1)
    sections["gold_jerk"] = result["jerk"].reshape(-1)
    sections["gold_torque"] = result["torque"].reshape(-1)

    header = [
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "# SPDX-License-Identifier: Apache-2.0",
        "#",
        "# Independent goldens for `cargo test -p curobo-trajectory timeopt_golden`.",
        "#",
        "# Generated by `tests/fixtures/timeopt_golden.py`, which never imports this crate",
        "# or cuRobo: it parses the Franka URDF with xml.etree, writes the folded chain",
        "# back as `urdf` lines, computes torques with its own float64 recursive",
        "# Newton-Euler pass, rebuilds the schema-3 time-opt tables from the clamped",
        "# cubic basis, and solves the documented timing program with a dense float64",
        "# primal-dual interior-point method. The Rust reference uses curobo-kinematics",
        "# RNEA and a support-banded f32 assembly of the same program. Sections are",
        "# `name v...`; `timeopt_config` holds integers; numbers round-trip float32.",
    ]
    body = []
    for name, values in sections.items():
        if name == "timeopt_config":
            body.append(name + " " + " ".join(str(int(value)) for value in values))
        else:
            body.append(name + " " + " ".join(f"{float(value):.9g}" for value in values))
    body.append("urdf_begin 1")
    body.extend("urdf " + line.replace("\n", " ") for line in urdf_text.splitlines())
    body.append("urdf_end 1")
    text = "\n".join(header) + "\n" + "\n".join(body) + "\n"
    target = Path(__file__).resolve().parent / "timeopt_golden.txt"
    target.write_text(text, encoding="ascii")
    print("wrote", target)
    print("duration", result["duration"])
    print(
        "max ratios",
        "velocity",
        float(np.max(np.abs(result["velocity"]) / limits["velocity"])),
        "acceleration",
        float(np.max(np.abs(result["acceleration"]) / limits["acceleration"])),
        "jerk",
        float(np.max(np.abs(result["jerk"]) / limits["jerk"])),
        "torque",
        float(
            np.max(
                np.maximum(
                    result["torque"] / limits["effort_upper"],
                    result["torque"] / limits["effort_lower"],
                )
            )
        ),
    )
    print("timing", timing)


if __name__ == "__main__":
    main()
