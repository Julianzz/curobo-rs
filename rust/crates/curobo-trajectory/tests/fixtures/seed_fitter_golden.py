#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent oracle for `cargo test -p curobo-trajectory seed_fitter_golden`.

This script never imports the Rust crate or cuRobo. It re-implements the
documented seed-fitting algorithm in NumPy float64 from the cubic basis table,
the TrajOpt boundary conventions, and the CUDA kernel's IRLS objective, then
writes `tests/fixtures/seed_fitter_golden.txt` for the Rust test to compare
against at 1e-4. The Rust fitter solves the same normal systems with a banded
float32 Cholesky, so agreement is a check of both the model and the solver.

Run from the crate directory:  python3 tests/fixtures/seed_fitter_golden.py
"""

import numpy as np

DEGREE = 3
SUPPORT = 4
VELOCITY_WEIGHTS = np.array([-1.0, 0.0, 1.0, 2.0])
ACCELERATION_WEIGHTS = np.array([1.0 / 3.0, -1.0 / 6.0, 1.0 / 3.0, 11.0 / 6.0])
JERK_WEIGHTS = np.array([0.0, 0.0, 0.0, 1.0])


def cubic_basis(t):
    """Position and first three derivative rows of the cubic cardinal basis."""
    one_minus_t = 1.0 - t
    one_minus_t_sq = one_minus_t * one_minus_t
    t_sq = t * t
    t_cu = t_sq * t
    return np.array(
        [
            [
                one_minus_t_sq * one_minus_t / 6.0,
                (4.0 - 6.0 * t_sq + 3.0 * t_cu) / 6.0,
                (1.0 + 3.0 * t + 3.0 * t_sq - 3.0 * t_cu) / 6.0,
                t_cu / 6.0,
            ],
            [
                -0.5 * one_minus_t_sq,
                0.5 * (3.0 * t_sq - 4.0 * t),
                0.5 * (1.0 + 2.0 * t - 3.0 * t_sq),
                0.5 * t_sq,
            ],
            [1.0 - t, 3.0 * t - 2.0, 1.0 - 3.0 * t, t],
            [-1.0, 3.0, -3.0, 1.0],
        ]
    )


def start_fixed(derivatives, knot_dt):
    """Four fixed start-boundary controls per joint at zero position offset."""
    velocity, acceleration, jerk = derivatives
    return (
        VELOCITY_WEIGHTS[:, None] * velocity[None, :] * knot_dt
        + ACCELERATION_WEIGHTS[:, None] * acceleration[None, :] * knot_dt * knot_dt
        + JERK_WEIGHTS[:, None] * jerk[None, :] * knot_dt * knot_dt * knot_dt
    )



def sample_table(n_knots, steps):
    total_knots = n_knots + SUPPORT
    native = total_knots * steps + 1
    free = n_knots - 1
    table = []
    for h in range(native):
        raw = h // steps
        if raw >= total_knots:
            knot, coordinate = total_knots - 1, 1.0
        else:
            knot, coordinate = raw, (h / steps) - raw
        if knot < SUPPORT:
            kind = "start"
            substitution = (0, knot, SUPPORT - knot)
        elif knot > n_knots - 1:
            kind = "goal"
            count = knot - n_knots + 1
            substitution = (SUPPORT - count, SUPPORT - count, count)
        else:
            kind = "interior"
            substitution = None
        first_control = knot - SUPPORT
        slots = []
        for slot in range(SUPPORT):
            index = first_control + slot
            slots.append(index if 0 <= index < free else None)
        table.append(
            {
                "kind": kind,
                "substitution": substitution,
                "slots": slots,
                "basis": cubic_basis(coordinate),
            }
        )
    return table


def knot_interval(config):
    return max(config["trajectory_dt"], 1.0e-6) * config["interpolation_steps"]


def arc_progress(config, native):
    steps = config["interpolation_steps"]
    active = native - 2 * steps
    progress = np.zeros(native)
    progress[steps : steps + active] = np.linspace(0.0, 1.0, active)
    progress[native - steps :] = 1.0
    return progress


def resample(path, progress):
    """Arc-length resample one [native, dof] dense polyline."""
    steps, dof = path.shape
    lengths = np.zeros(steps - 1)
    for segment in range(steps - 1):
        delta = path[segment + 1] - path[segment]
        lengths[segment] = np.sqrt((delta * delta).sum())
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = cumulative[-1]
    out = np.zeros((steps, dof))
    for index, value in enumerate(progress):
        query = value * total
        low = int(np.searchsorted(cumulative, query, side="right")) - 1
        low = min(max(low, 0), steps - 2)
        alpha = 0.0
        if total > 1.0e-8 and lengths[low] > 1.0e-8:
            alpha = min(max((query - cumulative[low]) / lengths[low], 0.0), 1.0)
        out[index] = path[low] + alpha * (path[low + 1] - path[low])
    return out


def design(table, free, knot_dt):
    """Position/velocity/acceleration/jerk design matrices `[native, free]`."""
    native = len(table)
    matrices = [np.zeros((native, free)) for _ in range(4)]
    for h, sample in enumerate(table):
        for slot, control in enumerate(sample["slots"]):
            if control is None:
                continue
            matrices[0][h, control] = sample["basis"][0][slot]
            matrices[1][h, control] = sample["basis"][1][slot] / knot_dt
            matrices[2][h, control] = sample["basis"][2][slot] / (knot_dt * knot_dt)
            matrices[3][h, control] = sample["basis"][3][slot] / (knot_dt * knot_dt * knot_dt)
    return matrices


def rollout(table, controls, start, goal, knot_dt, dof):
    """Forward rollout with the TrajOpt implicit-goal boundary conventions."""
    native = len(table)
    out = [np.zeros((native, dof)) for _ in range(4)]
    for h, sample in enumerate(table):
        support = np.zeros((SUPPORT, dof))
        for slot, control in enumerate(sample["slots"]):
            if control is not None:
                support[slot] = controls[control]
        offset = np.zeros(dof)
        if sample["kind"] == "start":
            offset = start[:, 0].copy()
            fixed = start_fixed(start[:, 1:].T, knot_dt)
            support -= offset
            first_slot, first_fixed, count = sample["substitution"]
            for index in range(count):
                support[first_slot + index] = fixed[first_fixed + index]
        elif sample["kind"] == "goal":
            offset = goal.copy()
            support -= offset
            first_slot, _, count = sample["substitution"]
            for index in range(count):
                support[first_slot + index] = 0.0
        basis = sample["basis"]
        out[0][h] = offset + basis[0] @ support
        out[1][h] = (basis[1] / knot_dt) @ support
        out[2][h] = (basis[2] / (knot_dt * knot_dt)) @ support
        out[3][h] = (basis[3] / (knot_dt * knot_dt * knot_dt)) @ support
    return out


def weights(velocity, acceleration, limits, epsilon):
    """IRLS derivative weights of one (sample, joint) pair."""
    max_velocity, max_acceleration, max_jerk = limits
    velocity_ratio = max(abs(velocity) / max_velocity, epsilon)
    acceleration_ratio = max(abs(acceleration) / max_acceleration, epsilon)
    return (
        3.0 * velocity_ratio**4 / max_velocity**2,
        1.5 * acceleration_ratio / max_acceleration**2,
        1.0 / max_jerk**2,
    )


def joint_limits(limits, joint):
    return (limits["velocity"][joint], limits["acceleration"][joint], limits["jerk"][joint])


def required_dt(derivatives, limits, config):
    velocity, acceleration, jerk = derivatives
    velocity_score = np.max(np.abs(velocity) / limits["velocity"])
    acceleration_score = np.max(np.abs(acceleration) / limits["acceleration"])
    jerk_score = np.max(np.abs(jerk) / limits["jerk"])
    scale = max(velocity_score, np.sqrt(acceleration_score), np.cbrt(jerk_score))
    return scale * config["trajectory_dt"] * (1.0 + config["dt_epsilon"])


def fit_lane(config, table, matrices, target, start, goal, limits, knot_dt):
    """One lane's geometric fit followed by accepted IRLS updates."""
    free = config["n_knots"] - 1
    dof = config["dof"]
    native = len(table)
    zero_controls = np.zeros((config["n_knots"], dof))
    boundary = rollout(table, zero_controls, start, goal, knot_dt, dof)
    residual = target - boundary[0]

    position = matrices[0]
    position_normal = position.T @ position
    diagonal_scale = float(np.mean(np.diag(position_normal)))
    position_trace = float((position * position).sum())
    acceleration_trace = float((matrices[2] * matrices[2]).sum())
    acceleration_weight = (
        config["acceleration_regularization"] * position_trace / acceleration_trace
        if config["acceleration_regularization"] > 0.0
        else 0.0
    )
    normal = position_normal + acceleration_weight * (matrices[2].T @ matrices[2])
    normal = normal + config["regularization"] * diagonal_scale * np.eye(free)
    knots = np.zeros((config["n_knots"], dof))
    for joint in range(dof):
        rhs = position.T @ residual[:, joint] - acceleration_weight * (
            matrices[2].T @ boundary[2][:, joint]
        )
        knots[:free, joint] = np.linalg.solve(normal, rhs)
    knots[free] = goal

    current = rollout(table, knots, start, goal, knot_dt, dof)
    current_dt = required_dt((current[1], current[2], current[3]), limits, config)

    for _ in range(config["irls_iterations"]):
        trace = 0.0
        for h in range(native):
            for joint in range(dof):
                velocity_weight, acceleration_weight_h, jerk_weight = weights(
                    current[1][h, joint],
                    current[2][h, joint],
                    joint_limits(limits, joint),
                    config["irls_epsilon"],
                )
                trace += velocity_weight * (matrices[1][h] ** 2).sum()
                trace += acceleration_weight_h * (matrices[2][h] ** 2).sum()
                trace += jerk_weight * (matrices[3][h] ** 2).sum()
        trace /= dof
        scale = (
            config["timing_regularization"] * position_trace / max(trace, 1.0e-12)
        ) if native else 0.0
        candidate = np.zeros((config["n_knots"], dof))
        for joint in range(dof):
            joint_normal = position_normal.copy()
            joint_rhs = np.zeros(free)
            for h in range(native):
                velocity_weight, acceleration_weight_h, jerk_weight = weights(
                    current[1][h, joint],
                    current[2][h, joint],
                    joint_limits(limits, joint),
                    config["irls_epsilon"],
                )
                joint_rhs += residual[h, joint] * matrices[0][h]
                joint_rhs -= scale * (
                    matrices[1][h] * velocity_weight * boundary[1][h, joint]
                    + matrices[2][h] * acceleration_weight_h * boundary[2][h, joint]
                    + matrices[3][h] * jerk_weight * boundary[3][h, joint]
                )
                joint_normal += scale * (
                    velocity_weight * np.outer(matrices[1][h], matrices[1][h])
                    + acceleration_weight_h * np.outer(matrices[2][h], matrices[2][h])
                    + jerk_weight * np.outer(matrices[3][h], matrices[3][h])
                )
            joint_normal[np.diag_indices(free)] += (
                config["regularization"] + config["trust_region_regularization"]
            ) * diagonal_scale
            joint_rhs += (
                config["trust_region_regularization"] * diagonal_scale * knots[:free, joint]
            )
            candidate[:free, joint] = np.linalg.solve(joint_normal, joint_rhs)
        candidate[free] = goal
        proposed = rollout(table, candidate, start, goal, knot_dt, dof)
        proposed_dt = required_dt((proposed[1], proposed[2], proposed[3]), limits, config)
        if proposed_dt < current_dt:
            current = proposed
            knots = candidate
            current_dt = proposed_dt
    return knots, current_dt


def fit(config, target, start, goal, limits):
    """Fit every lane and return knots `[lanes, n_knots, dof]` and timesteps."""
    table = sample_table(config["n_knots"], config["interpolation_steps"])
    knot_dt = knot_interval(config)
    free = config["n_knots"] - 1
    matrices = design(table, free, knot_dt)
    progress = arc_progress(config, target.shape[1])
    resampled = np.stack([resample(target[lane], progress) for lane in range(config["num_lanes"])])
    knots = np.zeros((config["num_lanes"], config["n_knots"], config["dof"]))
    timesteps = np.zeros(config["num_lanes"])
    for lane in range(config["num_lanes"]):
        knots[lane], timesteps[lane] = fit_lane(
            config,
            table,
            matrices,
            resampled[lane],
            start[lane],
            goal[lane],
            limits,
            knot_dt,
        )
    return knots, timesteps


def limits_for(dof):
    """One generous limit per joint of the golden robot."""
    velocity = np.array([2.0, 2.0, 2.5])[:dof]
    acceleration = np.array([10.0, 12.0, 14.0])[:dof]
    jerk = np.array([100.0, 120.0, 140.0])[:dof]
    return {"velocity": velocity, "acceleration": acceleration, "jerk": jerk}


def golden_inputs():
    n_knots = 12
    steps = 4
    lanes = 2
    dof = 3
    config = {
        "n_knots": n_knots,
        "interpolation_steps": steps,
        "num_lanes": lanes,
        "dof": dof,
        "irls_iterations": 2,
        "trajectory_dt": 1.0,
        "regularization": 1.0e-6,
        "acceleration_regularization": 5.0e-1,
        "timing_regularization": 10.0,
        "trust_region_regularization": 5.0e-2,
        "irls_epsilon": 1.0e-6,
        "dt_epsilon": 1.0e-3,
    }
    native = (n_knots + SUPPORT) * steps + 1
    progress = arc_progress(config, native)
    waypoints = np.array(
        [
            [0.00, -0.20, 0.40],
            [0.35, 0.10, 0.55],
            [0.20, 0.65, 0.10],
            [-0.30, 0.90, -0.25],
            [-0.55, 0.15, -0.60],
        ]
    )
    target = np.zeros((lanes, native, dof))
    for lane in range(lanes):
        for h in range(native):
            source = waypoints[(h * (len(waypoints) - 1)) // (native - 1)]
            wave = 0.05 * np.sin(0.11 * h + 0.3 * lane)
            target[lane, h] = source + wave * np.array([1.0, -0.5, 0.75]) + 0.02 * lane
    start = np.zeros((lanes, dof, 4))
    for lane in range(lanes):
        start[lane] = np.array(
            [
                [0.10, 0.02, -0.05, 0.01],
                [-0.30, -0.01, 0.03, -0.02],
                [0.25, 0.00, 0.04, 0.00],
            ]
        ) + 0.01 * lane
    goal = np.array([[0.10, 0.35, -0.20], [-0.15, 0.20, -0.05]])
    single = np.repeat(target[:, :1, :], native, axis=1)
    return config, progress, target, start, goal, single


def main():
    config, progress, target, start, goal, single = golden_inputs()
    dof = config["dof"]
    limits = limits_for(dof)
    lanes = config["num_lanes"]
    native = target.shape[1]
    limits_matrix = np.stack(
        [limits["velocity"], limits["acceleration"], limits["jerk"]], axis=1
    )

    knots, timesteps = fit(config, target, start, goal, limits)
    resampled = np.stack([resample(target[lane], progress) for lane in range(lanes)])
    knots_single, timesteps_single = fit(config, single, start, goal, limits)
    resampled_single = np.stack([resample(single[lane], progress) for lane in range(lanes)])
    half = dict(config)
    half["trajectory_dt"] = 0.5
    knots_half, timesteps_half = fit(half, target, start, goal, limits)

    sections = {
        "seed_config": [config["n_knots"], config["interpolation_steps"], config["num_lanes"], config["dof"], config["irls_iterations"]],
        "seed_trajectory_dt": [config["trajectory_dt"]],
        "seed_half_trajectory_dt": [half["trajectory_dt"]],
        "seed_limits_velocity": limits["velocity"],
        "seed_limits_acceleration": limits["acceleration"],
        "seed_limits_jerk": limits["jerk"],
        "seed_start": start.reshape(lanes * dof * 4),
        "seed_goal": goal.reshape(lanes * dof),
        "seed_target": target.reshape(lanes * native * dof),
        "seed_arc_progress": progress,
        "seed_resampled": resampled.reshape(lanes * native * dof),
        "seed_knots": knots.reshape(lanes * config["n_knots"] * dof),
        "seed_required_dt": timesteps,
        "seed_target_single": single.reshape(lanes * native * dof),
        "seed_resampled_single": resampled_single.reshape(lanes * native * dof),
        "seed_knots_single": knots_single.reshape(lanes * config["n_knots"] * dof),
        "seed_required_dt_single": timesteps_single,
        "seed_knots_half_dt": knots_half.reshape(lanes * config["n_knots"] * dof),
        "seed_required_dt_half_dt": timesteps_half,
    }

    header = [
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "# SPDX-License-Identifier: Apache-2.0",
        "#",
        "# Independent goldens for `cargo test -p curobo-trajectory seed_fitter_golden`.",
        "#",
        "# Generated by `tests/fixtures/seed_fitter_golden.py`, a NumPy float64 oracle that",
        "# never imports this crate: it evaluates the cubic cardinal basis, the TrajOpt",
        "# implicit-goal boundary conventions, the arc-length resampling, the",
        "# acceleration-regularized geometric fit, and the CUDA kernel's fixed IRLS",
        "# surrogate, then solves each normal system densely with `numpy.linalg.solve`.",
        "# The Rust fitter solves the same systems with a banded float32 Cholesky, so this",
        "# fixture checks the model and the solver together. Sections are `name v...`,",
        "# `seed_config` holds integer counts, and numbers are printed at nine significant",
        "# digits, which round-trips every float32.",
    ]
    body = []
    for name, values in sections.items():
        if name == "seed_config":
            body.append(name + " " + " ".join(str(int(value)) for value in values))
        else:
            body.append(name + " " + " ".join(f"{float(value):.9g}" for value in values))
    with open("tests/fixtures/seed_fitter_golden.txt", "w", encoding="ascii") as fixture:
        fixture.write("\n".join(header) + "\n")
        fixture.write("\n".join(body) + "\n")
    print("wrote tests/fixtures/seed_fitter_golden.txt")
    print("required_dt", timesteps, "single", timesteps_single, "half", timesteps_half)
    print("knots[0]\n", knots[0])


if __name__ == "__main__":
    main()
