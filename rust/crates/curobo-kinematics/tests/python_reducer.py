# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the reducer and joint-state-operations dump for the T12 tests.

Run from the repository root:

    python rust/crates/curobo-kinematics/tests/python_reducer.py \
        rust/crates/curobo-kinematics/tests/expected/reducer_dump.json

The dump is the expectation of `tests/reducer_golden.rs`. It reimplements, with
NumPy only, the math of:

- `KinematicsReducer._identify_needed_structure` and
  `KinematicsReducer.reconstruct_joint_state`, using the model topology that
  `curobo-model` already dumped: link chains, `joint_map`, tool frames, locked
  joints, and the cspace default joint positions read from the robot YAML;
- `blend_joint_states` from `state_joint_ops.py` with the `FilterCoeff` fields of
  `filter_coeff.py`;
- `gather_joint_state_by_seed`, `trim_joint_state_trajectory`,
  `get_joint_state_at_horizon_index`, and `index_joint_state_dof` from
  `state_joint_trajectory_ops.py`.

Nothing here imports cuRobo or touches a device, so a matching mistake cannot
hide in both sides. Every calculation stays in `float32`, including the literal
coefficients, because the Rust contract is `f32`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
MODEL_DUMP = REPO_ROOT / "rust/crates/curobo-model/tests/expected/model_dump.json"
ROBOTS_DIR = REPO_ROOT / "curobo/content/configs/robot"

#: `(dump key, robot YAML, tool frames to keep)` for every reduction in the dump.
REDUCTIONS = [
    ("franka", "franka.yml", ["panda_hand"]),
    ("unitree_g1_29dof", "unitree_g1_29dof.yml", ["right_wrist_yaw_link"]),
]

#: Filter blend weights, the `FilterCoeff` fields in Python declaration order.
FILTER_COEFF = (0.3, 0.5, 0.7, 0.9)
#: Trimming window and indices of the trajectory operations.
TRIM = (1, 3)
HORIZON_INDEX = 2
DOF_INDICES = [2, 0]
SEED_INDICES = [[1, 0], [0, 1]]
#: Shape of the trajectory state used by the gather/trim/index checks.
TRAJECTORY_SHAPE = (2, 2, 3)


def yaml_list(text: str, key: str) -> list:
    """Entries of a YAML block list, found by indentation under `key`.

    The robot YAMLs indent `cspace` differently, so the parser works from the
    indentation of the key line instead of an absolute column. Only the plain
    scalar lists this dump needs are supported, which is what
    `default_joint_position` and `joint_names` are.
    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() != "cspace:":
            continue
        indent = len(line) - len(line.lstrip())
        block = lines[index + 1 :]
        for offset, entry in enumerate(block):
            stripped = entry.strip()
            if not stripped or stripped.startswith("#"):
                continue
            entry_indent = len(entry) - len(entry.lstrip())
            if entry_indent <= indent:
                break
            if not stripped.startswith(key + ":"):
                continue
            values = []
            for item in block[offset + 1 :]:
                item_stripped = item.strip()
                if not item_stripped or item_stripped.startswith("#"):
                    continue
                item_indent = len(item) - len(item.lstrip())
                if item_indent < entry_indent or not item_stripped.startswith("- "):
                    break
                scalar = item_stripped[2:].strip()
                values.append(scalar)
            if values:
                return values
    raise KeyError(f"`{key}` is not a list under `cspace`")


def cspace_defaults(robot_yaml: str, joint_names: list[str]) -> list[float]:
    """Default joint position of every model joint, resolved by name."""
    text = (ROBOTS_DIR / robot_yaml).read_text()
    names = yaml_list(text, "joint_names")
    positions = [float(np.float32(value)) for value in yaml_list(text, "default_joint_position")]
    if len(names) != len(positions):
        raise ValueError(f"{robot_yaml}: cspace names and defaults differ in length")
    by_name = dict(zip(names, positions, strict=True))
    return [by_name[name] for name in joint_names]


def chain(offsets: list[int], data: list[int], link: int) -> list[int]:
    """Parent-chain link indices of `link`, base link first."""
    return data[offsets[link] : offsets[link + 1]]


def reduce_dof(
    model: dict[str, Any], desired_links: list[str], defaults: list[float]
) -> dict[str, Any]:
    """`KinematicsReducer._identify_needed_structure` plus the lock jointstate."""
    tool_frames = list(model["tool_frames"])
    stored = [index for index, name in enumerate(tool_frames) if name in desired_links]
    if not stored:
        raise ValueError(f"none of {desired_links} are tool frames of {tool_frames}")

    needed_links: set[int] = set()
    for stored_index in stored:
        link = model["tool_frame_map"][stored_index]
        needed_links.update(chain(model["link_chain_offsets"], model["link_chain_data"], link))
    needed_links_sorted = sorted(needed_links)

    joint_map = list(model["joint_map"])
    needed_joints = sorted({joint_map[link] for link in needed_links_sorted if joint_map[link] >= 0})
    reduced_names = [model["joint_names"][joint] for joint in needed_joints]

    locked_names: list[str] = []
    locked_positions: list[float] = []
    for name, value in zip(model["locked_joints"], model["locked_values"], strict=True):
        if name not in reduced_names:
            locked_names.append(name)
            locked_positions.append(float(np.float32(value)))
    for index, name in enumerate(model["joint_names"]):
        if name in reduced_names:
            continue
        locked_names.append(name)
        locked_positions.append(defaults[index])

    return {
        "desired_links": list(desired_links),
        "needed_links": needed_links_sorted,
        "needed_joints": needed_joints,
        "stored_indices": stored,
        "joint_names": reduced_names,
        "locked_joint_names": locked_names,
        "locked_joint_positions": locked_positions,
    }


def tensor(values: np.ndarray) -> dict[str, Any]:
    """A dump tensor: explicit shape plus a row-major `float32` buffer."""
    array = np.asarray(values, dtype=np.float32)
    return {"shape": list(array.shape), "data": [float(value) for value in array.reshape(-1)]}


def field_values(shape: tuple[int, ...], offset: float, step: float) -> np.ndarray:
    """A deterministic linear buffer, so every value is exact in `float32`."""
    count = int(np.prod(shape))
    values = (np.float32(step) * np.arange(count, dtype=np.float32)) + np.float32(offset)
    return values.reshape(shape)


def make_state(shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    """A state whose four tensor fields are distinct linear ramps."""
    return {
        "position": field_values(shape, -0.3, 0.1),
        "velocity": field_values(shape, 0.05, 0.01),
        "acceleration": field_values(shape, -0.02, 0.001),
        "jerk": field_values(shape, 0.004, 0.0001),
    }


def blend(target: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`blend_joint_states` with `FILTER_COEFF`, in `float32`."""
    coeffs = [np.float32(value) for value in FILTER_COEFF]
    one = np.float32(1.0)
    out = {}
    for key, coeff in zip(("position", "velocity", "acceleration", "jerk"), coeffs, strict=True):
        out[key] = coeff * new[key] + (one - coeff) * target[key]
    return out


def gather_by_seed(state: dict[str, np.ndarray], indices: list[list[int]]) -> dict[str, np.ndarray]:
    """`gather_joint_state_by_seed` on a `[B, S, H, D]` state."""
    position = state["position"]
    batch, seeds, horizon, dof = position.shape
    idx = np.asarray(indices, dtype=np.int64)
    offset = (np.arange(batch, dtype=np.int64) * seeds).reshape(-1, 1)
    flat = (idx + offset).reshape(-1)
    out = {}
    for key, value in state.items():
        out[key] = value.reshape(batch * seeds, horizon, dof)[flat].reshape(
            batch, idx.shape[1], horizon, dof
        )
    return out


def trim(state: dict[str, np.ndarray], start: int, end: int) -> dict[str, np.ndarray]:
    """`trim_joint_state_trajectory`."""
    return {key: value[..., start:end, :] for key, value in state.items()}


def at_horizon(state: dict[str, np.ndarray], index: int) -> dict[str, np.ndarray]:
    """`get_joint_state_at_horizon_index`."""
    return {key: value[..., index, :] for key, value in state.items()}


def index_dof(state: dict[str, np.ndarray], indices: list[int]) -> dict[str, np.ndarray]:
    """`index_joint_state_dof`."""
    return {key: value[..., indices] for key, value in state.items()}


def robot_entry(model: dict[str, Any], robot_yaml: str, desired_links: list[str]) -> dict:
    joint_names = list(model["joint_names"])
    defaults = cspace_defaults(robot_yaml, joint_names)
    reduction = reduce_dof(model, desired_links, defaults)

    # Reconstruct the full active-joint state the way `reconstruct_joint_state`
    # does: append the lock jointstate, then reorder to the target names.
    reduced_dof = len(reduction["joint_names"])
    reduced_position = field_values((reduced_dof,), -0.25, 0.125)
    combined_names = reduction["joint_names"] + reduction["locked_joint_names"]
    combined_position = np.concatenate(
        (reduced_position, np.asarray(reduction["locked_joint_positions"], dtype=np.float32))
    )
    active_names = joint_names
    non_fixed_names = list(model["non_fixed_joint_names"])
    active_index = [combined_names.index(name) for name in active_names]
    non_fixed_index = [combined_names.index(name) for name in non_fixed_names]

    entry = {
        "joint_names": joint_names,
        "reduction": reduction,
        "reduced_position": tensor(reduced_position),
        "reconstructed_position": tensor(combined_position[active_index]),
        "reconstructed_non_fixed_position": tensor(combined_position[non_fixed_index]),
    }

    if robot_yaml == "franka.yml":
        entry["filter"] = filter_entry(len(joint_names))
        entry["trajectory"] = trajectory_entry(len(joint_names))
    return entry


def filter_entry(dof: int) -> dict:
    shape = (2, dof)
    target = make_state(shape)
    new = make_state(shape)
    # Shift the new state so the blend is not a transparent copy.
    new = {key: value + np.float32(0.75) for key, value in new.items()}
    return {
        "coeff": [float(np.float32(value)) for value in FILTER_COEFF],
        "target": {key: tensor(value) for key, value in target.items()},
        "new": {key: tensor(value) for key, value in new.items()},
        "blended": {key: tensor(value) for key, value in blend(target, new).items()},
    }


def trajectory_entry(dof: int) -> dict:
    state = make_state(TRAJECTORY_SHAPE + (dof,))
    return {
        "state": {key: tensor(value) for key, value in state.items()},
        "trim": {
            "start": TRIM[0],
            "end": TRIM[1],
            **{key: tensor(value) for key, value in trim(state, *TRIM).items()},
        },
        "horizon": {
            "index": HORIZON_INDEX,
            **{key: tensor(value) for key, value in at_horizon(state, HORIZON_INDEX).items()},
        },
        "dof_index": {
            "indices": DOF_INDICES,
            **{key: tensor(value) for key, value in index_dof(state, DOF_INDICES).items()},
        },
        "gather": {
            "indices": SEED_INDICES,
            **{key: tensor(value) for key, value in gather_by_seed(state, SEED_INDICES).items()},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="path of the json dump to write")
    arguments = parser.parse_args()

    dump = json.loads(MODEL_DUMP.read_text())
    robots = {}
    for key, robot_yaml, desired_links in REDUCTIONS:
        robots[key] = robot_entry(dump[key], robot_yaml, desired_links)

    output = {
        "generator": "rust/crates/curobo-kinematics/tests/python_reducer.py",
        "tolerance": 1.0e-6,
        "robots": robots,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(output, indent=1) + "\n")
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
