# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: joint target smoothing through curobo_py.servo."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from curobo_py.servo import JointTargetServo
from curobo_py.types import JointState

NAMES = ["joint_a", "joint_b", "joint_c"]


def _limits() -> SimpleNamespace:
    return SimpleNamespace(
        joint_names=list(NAMES),
        position=np.array(
            [[-1.0, -0.5, -2.0], [1.0, 0.5, 2.0]], dtype=np.float32
        ),
        velocity=np.array(
            [[-1.0, -0.8, -0.5], [1.0, 0.8, 0.5]], dtype=np.float32
        ),
        acceleration=np.array(
            [[-2.0, -1.5, -1.0], [2.0, 1.5, 1.0]], dtype=np.float32
        ),
        jerk=np.array(
            [[-1000.0, -1000.0, -1000.0], [1000.0, 1000.0, 1000.0]],
            dtype=np.float32,
        ),
    )


def _state(position: Any, velocity: Any = "zeros") -> JointState:
    position_array = np.array(position, dtype=np.float32, copy=True)
    if isinstance(velocity, str) and velocity == "zeros":
        velocity_array = np.zeros_like(position_array)
    elif velocity is None:
        velocity_array = None
    else:
        velocity_array = np.array(velocity, dtype=np.float32, copy=True)
    return JointState(
        position=position_array,
        velocity=velocity_array,
        joint_names=list(NAMES),
    )


def main() -> None:
    """Step a three-joint servo ramp toward a target within limits."""
    servo = JointTargetServo(_limits(), servo_dt_s=0.02, kp=2.0, kd=0.0)
    start = np.array([[0.0, 0.0, 0.2]], dtype=np.float32)
    servo.reset(_state(start))
    assert servo.batch_size == 1
    assert servo.dof == 3
    command = servo.command_state()
    np.testing.assert_array_equal(command.position, start)

    target = np.array([[0.5, -0.25, -0.4]], dtype=np.float32)
    servo.set_target(_state(target, velocity=None))
    measured_position = start.copy()
    measured_velocity = np.zeros_like(start)
    previous = start.copy()
    for _ in range(200):
        command = servo.step(_state(measured_position, measured_velocity))
        position = command.position
        velocity = command.velocity
        acceleration = command.acceleration
        jerk = command.jerk
        for array in (position, velocity, acceleration, jerk):
            assert array.shape == (1, 3)
            assert array.dtype == np.float32
            assert bool(np.isfinite(array).all())
        assert bool(np.all(position >= servo.q_min - np.float32(1e-5)))
        assert bool(np.all(position <= servo.q_max + np.float32(1e-5)))
        assert bool(np.all(np.abs(velocity) <= servo.qd_max + np.float32(1e-5)))
        assert bool(
            np.all(np.abs(acceleration) <= servo.qdd_max + np.float32(1e-4))
        )
        assert bool(np.all(np.abs(jerk) <= servo.jerk_max + np.float32(1e-3)))
        assert bool(
            np.all(
                np.abs(target - position)
                <= np.abs(target - previous) + np.float32(1e-4)
            )
        )
        assert servo.last_events == []
        measured_position = position.copy()
        measured_velocity = velocity.copy()
        previous = position.copy()
    assert bool(np.all(np.abs(target - previous) <= np.float32(0.01)))
    np.testing.assert_array_equal(servo.command_state().position, previous)
    print("PASS migration flow: servo")


if __name__ == "__main__":
    main()
