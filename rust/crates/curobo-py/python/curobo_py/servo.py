# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-rate joint target servo for active-joint command smoothing."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from . import _native
from ._compat import as_numpy
from ._errors import type_error, value_error
from .types import JointState

__all__ = ["JointTargetServo"]


def _field(container: Any, name: str, context: str) -> Any:
    if isinstance(container, dict):
        if name not in container:
            raise value_error(context, f"missing field {name!r}")
        return container[name]
    if not hasattr(container, name):
        raise value_error(context, f"missing field {name!r}")
    return getattr(container, name)


def _joint_names(value: Any, context: str) -> Tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise value_error(context, f"expected a list of joint names, got {value!r}")
    names: List[str] = []
    seen: set[str] = set()
    for index, name in enumerate(value):
        if not isinstance(name, str) or not name:
            raise value_error(
                context,
                f"joint name at index {index} must be a non-empty string, got {name!r}",
            )
        if name in seen:
            raise value_error(context, f"duplicate joint name '{name}'")
        seen.add(name)
        names.append(name)
    return tuple(names)


def _limit_table(value: Any, name: str, dof: int) -> np.ndarray:
    table = as_numpy(value, name=name)
    if table.shape != (2, dof):
        raise value_error(name, f"must have shape (2, {dof}), got {tuple(table.shape)}")
    return table


class JointTargetServo:
    """Smooth a joint-space target into limit-respecting fixed-rate commands."""

    def __init__(
        self,
        joint_limits: Any,
        servo_dt_s: float = 0.02,
        kp: float = 8.0,
        kd: float = 0.1,
    ) -> None:
        try:
            dt_value = float(servo_dt_s)
            kp_value = float(kp)
            kd_value = float(kd)
        except (TypeError, ValueError) as exc:
            raise value_error(
                "JointTargetServo", f"servo gains must be numeric: {exc}"
            ) from exc
        if not dt_value > 0.0:
            raise value_error("servo_dt_s", f"must be positive, got {servo_dt_s!r}")

        self.joint_names = _joint_names(
            _field(joint_limits, "joint_names", "joint_limits"),
            "joint_limits.joint_names",
        )
        self._dof = len(self.joint_names)
        if self._dof == 0:
            raise value_error("joint_limits.joint_names", "must contain at least one joint")
        self.servo_dt_s = servo_dt_s
        self.kp = kp
        self.kd = kd

        position = _limit_table(
            _field(joint_limits, "position", "joint_limits"),
            "joint_limits.position",
            self._dof,
        )
        velocity = _limit_table(
            _field(joint_limits, "velocity", "joint_limits"),
            "joint_limits.velocity",
            self._dof,
        )
        acceleration = _limit_table(
            _field(joint_limits, "acceleration", "joint_limits"),
            "joint_limits.acceleration",
            self._dof,
        )
        jerk = _limit_table(
            _field(joint_limits, "jerk", "joint_limits"),
            "joint_limits.jerk",
            self._dof,
        )
        self.q_min = np.ascontiguousarray(position[0], dtype=np.float32)
        self.q_max = np.ascontiguousarray(position[1], dtype=np.float32)
        self.qd_max = np.minimum(np.abs(velocity[0]), np.abs(velocity[1])).astype(np.float32)
        self.qdd_max = np.minimum(
            np.abs(acceleration[0]), np.abs(acceleration[1])
        ).astype(np.float32)
        self.jerk_max = np.minimum(np.abs(jerk[0]), np.abs(jerk[1])).astype(np.float32)
        if np.any(self.q_min > self.q_max):
            raise value_error(
                "joint servo",
                "joint position lower limits must be less than or equal to upper limits",
            )
        if np.any(self.qd_max <= 0.0):
            raise value_error("joint servo", "joint velocity limits must be positive")
        if np.any(self.qdd_max <= 0.0):
            raise value_error("joint servo", "joint acceleration limits must be positive")
        if np.any(self.jerk_max <= 0.0):
            raise value_error("joint servo", "joint jerk limits must be positive")

        self._servo = _native.JointTargetServo(
            list(self.joint_names),
            position,
            velocity,
            acceleration,
            jerk,
            dt_value,
            kp_value,
            kd_value,
        )
        self.q_cmd: Optional[np.ndarray] = None
        self.qd_cmd: Optional[np.ndarray] = None
        self.qdd_cmd: Optional[np.ndarray] = None
        self.jerk_cmd: Optional[np.ndarray] = None
        self.q_target: Optional[np.ndarray] = None
        self.qd_target: Optional[np.ndarray] = None
        self.last_events: List[Any] = []

    @property
    def batch_size(self) -> int:
        """Return the batch dimension of the initialized command state."""
        return int(self._servo.batch_size())

    @property
    def dof(self) -> int:
        """Return the number of active joints."""
        return self._dof

    def _state_arrays(
        self,
        state: Any,
        name: str,
        *,
        require_velocity: bool,
        expected_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if state is None or not hasattr(state, "position"):
            raise type_error(name, "must be a JointState")
        state_names = getattr(state, "joint_names", None)
        if state_names is None:
            raise value_error(f"{name}.joint_names", "must be set")
        if not isinstance(state_names, (list, tuple)):
            raise value_error(
                f"{name}.joint_names",
                f"expected a list of joint names, got {state_names!r}",
            )
        if tuple(state_names) != self.joint_names:
            raise value_error(
                f"{name}.joint_names",
                "must match joint_limits.joint_names: "
                f"expected {list(self.joint_names)}, got {list(state_names)}",
            )
        position = as_numpy(getattr(state, "position"), name=f"{name}.position")
        if position.ndim != 2:
            raise value_error(
                f"{name}.position",
                f"must have shape (batch, {self._dof}), got {tuple(position.shape)}",
            )
        if position.shape[0] < 1:
            raise value_error(f"{name}.position", "batch dimension must be at least 1")
        if position.shape[1] != self._dof:
            raise value_error(
                f"{name}.position",
                f"must have shape (batch, {self._dof}), got {tuple(position.shape)}",
            )
        if expected_shape is not None and position.shape != expected_shape:
            raise value_error(
                f"{name}.position",
                f"must have shape {expected_shape}, got {tuple(position.shape)}",
            )
        velocity_value = getattr(state, "velocity", None)
        if velocity_value is None:
            if require_velocity:
                raise value_error(f"{name}.velocity", "must be set")
            return position, None
        velocity = as_numpy(velocity_value, name=f"{name}.velocity")
        if velocity.shape != position.shape:
            raise value_error(
                f"{name}.velocity",
                f"must have shape {tuple(position.shape)}, got {tuple(velocity.shape)}",
            )
        return position, velocity

    def _sync_command_attributes(
        self, command: Any
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        position = np.ascontiguousarray(command.position, dtype=np.float32)
        velocity = np.ascontiguousarray(command.velocity, dtype=np.float32)
        acceleration = np.ascontiguousarray(command.acceleration, dtype=np.float32)
        jerk = np.ascontiguousarray(command.jerk, dtype=np.float32)
        self.q_cmd = position.copy()
        self.qd_cmd = velocity.copy()
        self.qdd_cmd = acceleration.copy()
        self.jerk_cmd = jerk.copy()
        return position, velocity, acceleration, jerk

    def reset(self, command_state: JointState) -> None:
        """Replace command state with a known joint position and optional velocity."""
        position, velocity = self._state_arrays(
            command_state, "command_state", require_velocity=False
        )
        self._servo.reset(list(self.joint_names), position, velocity)
        self._sync_command_attributes(self._servo.command_state())
        self.q_target = self.q_cmd.copy()
        self.qd_target = self.qd_cmd.copy()
        self.last_events = []

    def set_target(self, target_state: JointState) -> None:
        """Replace the target used by future steps without touching command state."""
        expected = None
        if self.q_cmd is not None:
            expected = tuple(self.q_cmd.shape)
        elif self.q_target is not None:
            expected = tuple(self.q_target.shape)
        position, velocity = self._state_arrays(
            target_state,
            "target_state",
            require_velocity=False,
            expected_shape=expected,
        )
        self._servo.set_target(list(self.joint_names), position, velocity)
        self.q_target = position.copy()
        self.qd_target = velocity.copy() if velocity is not None else np.zeros_like(position)

    def command_state(self) -> JointState:
        """Return a copy of the current command state as a ``JointState``."""
        command = self._servo.command_state()
        position, velocity, acceleration, jerk = self._sync_command_attributes(command)
        return JointState(
            position=position,
            velocity=velocity,
            acceleration=acceleration,
            jerk=jerk,
            joint_names=list(self.joint_names),
        )

    def step(self, measured_state: JointState) -> JointState:
        """Generate the next limit-respecting command for one fixed servo tick."""
        if self.q_target is None:
            raise value_error(
                "JointTargetServo", "has no target; call set_target() or reset() first"
            )
        expected = (
            tuple(self.q_cmd.shape)
            if self.q_cmd is not None
            else tuple(self.q_target.shape)
        )
        position, velocity = self._state_arrays(
            measured_state,
            "measured_state",
            require_velocity=True,
            expected_shape=expected,
        )
        step = self._servo.step(list(self.joint_names), position, velocity)
        command = step.command
        cmd_position, cmd_velocity, cmd_acceleration, cmd_jerk = (
            self._sync_command_attributes(command)
        )
        self.last_events = list(step.events)
        return JointState(
            position=cmd_position,
            velocity=cmd_velocity,
            acceleration=cmd_acceleration,
            jerk=cmd_jerk,
            joint_names=list(self.joint_names),
        )
