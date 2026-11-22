#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent oracle for `cargo test -p curobo-trajectory interpolation_golden`.

This script never imports the Rust crate or cuRobo. It evaluates the documented
cubic cardinal basis in NumPy float64 at the sample times the Rust interpolator
must produce, and writes `tests/fixtures/interpolation_golden.txt` for the Rust
test to compare against at 1e-5. Time spacing is computed with float32
operations so both sides sample the same physical instants: the interpolation
rule is `intervals = ceil(duration / max_dt)`, `actual_dt = duration /
intervals`, and the final sample sits exactly on the duration.

Three trajectories are covered:

* a uniform-timing polygon sampled near 1 kHz (positions and three derivatives);
* the `x(s) = 1 + s` time-opt profile on `q(s) = 1 + 4 s`, sampled through a
  float64 table lookup and five Gauss-Legendre fixed-point corrections of the
  documented inversion, so both the path and the timing inversion are checked
  against another precision and another implementation;
* the seven-control `q(s) = 1 + 4 s` uniform path with `dt = 0.03` over 0.4 s,
  which pins the endpoint-inclusive interval adjustment.

The fixture also records the stationary zero-duration case. Sections are
`name value...`; numbers are printed at nine significant digits, which
round-trips every float32.
"""

import numpy as np

DEGREE = 3
SUPPORT = 4
SPEED_CONTROLS = 32
SPEED_SPANS = 29


def cubic_basis(t):
    """Position and first three derivative rows of the cubic cardinal basis."""
    one_minus_t = 1.0 - t
    t_sq = t * t
    t_cu = t_sq * t
    return np.array(
        [
            [
                one_minus_t**3 / 6.0,
                (4.0 - 6.0 * t_sq + 3.0 * t_cu) / 6.0,
                (1.0 + 3.0 * t + 3.0 * t_sq - 3.0 * t_cu) / 6.0,
                t_cu / 6.0,
            ],
            [
                -0.5 * one_minus_t * one_minus_t,
                0.5 * (3.0 * t_sq - 4.0 * t),
                0.5 * (1.0 + 2.0 * t - 3.0 * t_sq),
                0.5 * t_sq,
            ],
            [1.0 - t, 3.0 * t - 2.0, 1.0 - 3.0 * t, t],
            [-1.0, 3.0, -3.0, 1.0],
        ]
    )


def sample_uniform(controls, progress, spans, duration):
    """Physical position and derivatives of a uniform-timing polygon."""
    coordinate = progress * spans
    segment = min(int(coordinate), spans - 1)
    local = coordinate - segment
    rows = cubic_basis(local)
    support = controls[segment : segment + SUPPORT]
    centered = support - support[0]
    normalized = np.array(
        [
            rows[0] @ support,
            rows[1] @ centered * spans,
            rows[2] @ centered * spans**2,
            rows[3] @ centered * spans**3,
        ]
    )
    scale = np.array([1.0, 1.0 / duration, 1.0 / duration**2, 1.0 / duration**3])
    return normalized * scale


def timing_knot(index):
    """Clamped cubic speed knots of `CubicTimingBasis`: four end multiplicities."""
    if index < DEGREE:
        return 0.0
    if index <= SPEED_SPANS + DEGREE:
        return (index - DEGREE) / SPEED_SPANS
    return 1.0


def timing_basis(index, degree, order, sample):
    """Cox-de Boor value or derivative of one clamped cubic speed basis row."""
    if order == 0:
        if degree == 0:
            left = timing_knot(index)
            right = timing_knot(index + 1)
            closed = sample == 1.0 and right == 1.0 and left < 1.0
            return 1.0 if sample >= left and (sample < right or closed) else 0.0
        value = 0.0
        left = timing_knot(index + degree) - timing_knot(index)
        if left != 0.0:
            value += (sample - timing_knot(index)) / left * timing_basis(index, degree - 1, 0, sample)
        right = timing_knot(index + degree + 1) - timing_knot(index + 1)
        if right != 0.0:
            value += (
                (timing_knot(index + degree + 1) - sample)
                / right
                * timing_basis(index + 1, degree - 1, 0, sample)
            )
        return value
    if degree == 0:
        return 0.0
    derivative = 0.0
    left = timing_knot(index + degree) - timing_knot(index)
    if left != 0.0:
        derivative += timing_basis(index, degree - 1, order - 1, sample) / left
    right = timing_knot(index + degree + 1) - timing_knot(index + 1)
    if right != 0.0:
        derivative -= timing_basis(index + 1, degree - 1, order - 1, sample) / right
    return degree * derivative


def timing_state(coefficients, sample):
    """Squared speed and its first two derivatives at normalized progress."""
    span = min(int(sample * SPEED_SPANS), SPEED_SPANS - 1)
    values = [0.0, 0.0, 0.0]
    for slot in range(SUPPORT):
        index = span + slot
        values[0] += timing_basis(index, DEGREE, 0, sample) * coefficients[index]
        values[1] += timing_basis(index, DEGREE, 1, sample) * coefficients[index]
        values[2] += timing_basis(index, DEGREE, 2, sample) * coefficients[index]
    return values


def gauss_legendre(order):
    """Gauss-Legendre nodes and weights mapped to `[0, 1]`."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return 0.5 * (nodes + 1.0), 0.5 * weights


def progress_at_time(coefficients, time, target):
    """Invert the integrated squared-speed table in float64 (table lookup + five fixes)."""
    intervals = len(time) - 1
    duration = time[-1]
    target = min(duration, max(0.0, target))
    low = 0
    high = intervals
    while low < high:
        middle = (low + high + 1) // 2
        if time[middle] <= target:
            low = middle
        else:
            high = middle - 1
    cell = min(low, intervals - 1)
    left = cell / intervals
    right = (cell + 1) / intervals
    progress = left + (right - left) * (target - time[cell]) / max(time[cell + 1] - time[cell], 1e-20)
    nodes, weights = gauss_legendre(6)
    for _ in range(5):
        elapsed = 0.0
        for node, weight in zip(nodes, weights):
            squared_speed, _, _ = timing_state(coefficients, left + (progress - left) * node)
            elapsed += weight / np.sqrt(max(squared_speed, 1e-20))
        squared_speed, _, _ = timing_state(coefficients, progress)
        progress = max(
            left,
            min(
                right,
                progress
                - (time[cell] + (progress - left) * elapsed - target) * np.sqrt(max(squared_speed, 1e-20)),
            ),
        )
    if target <= 0.0:
        progress = 0.0
    elif target >= duration:
        progress = 1.0
    return (progress, *timing_state(coefficients, progress))


def timeopt_coefficients():
    """Clamped cubic controls whose squared speed is `1 + s` (greville abscissae)."""
    knots = np.clip((np.arange(SPEED_CONTROLS + SUPPORT, dtype=np.float32) - 3) / np.float32(29), 0, 1)
    greville = np.array(
        [
            (knots[index + 1] + knots[index + 2] + knots[index + 3]) / np.float32(3)
            for index in range(SPEED_CONTROLS)
        ],
        dtype=np.float32,
    )
    return (np.float32(1.0) + greville).astype(np.float32)


def timeopt_table(nodes):
    """Integrated seconds of `x(s) = 1 + s` at uniform progress nodes."""
    progress = np.arange(nodes, dtype=np.float32) / np.float32(nodes - 1)
    return (2.0 * (np.sqrt(1.0 + progress.astype(np.float64)) - 1.0)).astype(np.float32)


def f32_times(duration, max_dt):
    """Sample instants the interpolator writes, matching its float32 arithmetic."""
    duration = np.float32(duration)
    intervals = int(np.ceil(np.float32(duration / np.float32(max_dt))))
    intervals = max(intervals, 1)
    actual_dt = np.float32(duration / np.float32(intervals))
    times = [
        min(np.float32(index) * actual_dt, duration) for index in range(intervals)
    ]
    times.append(duration)
    return intervals, actual_dt, np.array(times, dtype=np.float32)


def uniform_case():
    """Near-1 kHz sampling of a four-span, two-joint uniform polygon."""
    count, dof, spans = 7, 2, 4
    knot_dt = np.float32(0.5)
    max_dt = np.float32(0.0009)
    duration = np.float32(knot_dt * np.float32(spans))
    intervals, actual_dt, times = f32_times(duration, max_dt)
    controls = np.array(
        [
            np.float32(((index * 7 + coordinate * 5) % 13) * 0.1 - 0.6)
            for index in range(count)
            for coordinate in range(dof)
        ],
        dtype=np.float32,
    ).reshape(count, dof)
    rows = np.zeros((4, len(times), dof), dtype=np.float64)
    for index, seconds in enumerate(times):
        progress = float(seconds) / float(duration)
        for coordinate in range(dof):
            rows[:, index, coordinate] = sample_uniform(
                controls[:, coordinate].astype(np.float64), progress, spans, float(duration)
            )
    return {
        "uniform_control_count": [count],
        "uniform_dof": [dof],
        "uniform_spans": [spans],
        "uniform_knot_dt": [knot_dt],
        "uniform_duration": [duration],
        "uniform_max_dt": [max_dt],
        "uniform_samples": [len(times)],
        "uniform_actual_dt": [actual_dt],
        "uniform_controls": controls.reshape(-1),
        "uniform_position": rows[0].reshape(-1),
        "uniform_velocity": rows[1].reshape(-1),
        "uniform_acceleration": rows[2].reshape(-1),
        "uniform_jerk": rows[3].reshape(-1),
    }


def timeopt_case():
    """Near-1 kHz sampling of the `x(s) = 1 + s` profile on `q(s) = 1 + 4 s`."""
    count, spans, nodes = 7, 4, 512
    max_dt = np.float32(0.001)
    controls = np.arange(count, dtype=np.float32).reshape(count, 1)
    timing = timeopt_coefficients()
    table = timeopt_table(nodes)
    duration = table[-1]
    intervals, actual_dt, times = f32_times(duration, max_dt)
    model = timing.astype(np.float64)
    rows = np.zeros((4, len(times)), dtype=np.float64)
    for index, seconds in enumerate(times):
        progress, squared_speed, first, second = progress_at_time(
            model, table.astype(np.float64), float(seconds)
        )
        speed = np.sqrt(max(squared_speed, 0.0))
        rows[0, index] = 1.0 + 4.0 * progress
        rows[1, index] = 4.0 * speed
        rows[2, index] = 2.0 * first
        rows[3, index] = 2.0 * second * speed
    return {
        "timeopt_control_count": [count],
        "timeopt_nodes": [nodes],
        "timeopt_max_dt": [max_dt],
        "timeopt_duration": [duration],
        "timeopt_samples": [len(times)],
        "timeopt_actual_dt": [actual_dt],
        "timeopt_controls": controls.reshape(-1),
        "timeopt_timing": timing,
        "timeopt_time": table,
        "timeopt_position": rows[0],
        "timeopt_velocity": rows[1],
        "timeopt_acceleration": rows[2],
        "timeopt_jerk": rows[3],
    }


def adjust_case():
    """Seven-control uniform path whose 0.4 s duration spans 15 samples at 0.03 s."""
    count, dof, spans = 7, 1, 4
    knot_dt = np.float32(0.1)
    max_dt = np.float32(0.03)
    duration = np.float32(knot_dt * np.float32(spans))
    intervals, actual_dt, times = f32_times(duration, max_dt)
    return {
        "adjust_control_count": [count],
        "adjust_dof": [dof],
        "adjust_spans": [spans],
        "adjust_knot_dt": [knot_dt],
        "adjust_max_dt": [max_dt],
        "adjust_duration": [duration],
        "adjust_samples": [len(times)],
        "adjust_actual_dt": [actual_dt],
        "adjust_controls": np.arange(count, dtype=np.float32),
    }


def main():
    sections = {}
    sections.update(uniform_case())
    sections.update(timeopt_case())
    sections.update(adjust_case())
    sections["stationary_position"] = [np.float32(1.0)]

    header = [
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "# SPDX-License-Identifier: Apache-2.0",
        "#",
        "# Independent goldens for `cargo test -p curobo-trajectory interpolation_golden`.",
        "#",
        "# Generated by `tests/fixtures/interpolation_golden.py`, a NumPy float64 oracle that",
        "# never imports this crate. It evaluates the documented cubic cardinal basis and the",
        "# closed-form `x(s) = 1 + s` time-opt profile at the float32 sample instants the",
        "# interpolator must produce. Sections are `name v...`; counts and indices are",
        "# integers and every other number is printed at nine significant digits.",
    ]
    body = []
    for name, values in sections.items():
        if name.endswith("_count") or name.endswith("_dof") or name.endswith("_spans") or name.endswith("_samples") or name.endswith("_nodes"):
            body.append(name + " " + " ".join(str(int(value)) for value in values))
        else:
            body.append(name + " " + " ".join(f"{float(value):.9g}" for value in values))
    with open("tests/fixtures/interpolation_golden.txt", "w", encoding="ascii") as fixture:
        fixture.write("\n".join(header) + "\n")
        fixture.write("\n".join(body) + "\n")
    print("wrote tests/fixtures/interpolation_golden.txt")
    for name in ("uniform", "timeopt", "adjust"):
        print(
            name,
            "samples",
            sections[name + "_samples"][0],
            "duration",
            sections[name + "_duration"][0],
            "actual_dt",
            sections[name + "_actual_dt"][0],
        )


if __name__ == "__main__":
    main()
