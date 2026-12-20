# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: robot configuration editing through curobo_py.robot_builder."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(CONTENT_ROOT))

from curobo_py.robot_builder import RobotBuilder, RobotDebugger

FRANKA_YML = CONTENT_ROOT / "configs" / "robot" / "franka.yml"


def main() -> None:
    """Load the Franka config, build it, round-trip YAML, and open the debugger."""
    builder = RobotBuilder.from_config(str(FRANKA_YML))
    assert builder.tool_frames == ["panda_hand"]
    assert builder.num_spheres > 0
    assert "panda_link0" in builder.collision_link_names
    assert "panda_hand" in builder.collision_spheres
    assert builder.collision_matrix is not None
    assert builder.device_cfg.device == "cpu"

    config = builder.build()
    assert config.base_link == "panda_link0"
    assert config.tool_frames == ["panda_hand"]
    config_dict = config.to_dict()
    assert set(config_dict["collision_spheres"]) == set(builder.collision_link_names)
    assert (
        config_dict["collision_spheres"]["panda_hand"]
        == builder.collision_spheres["panda_hand"]
    )

    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "nested" / "franka_roundtrip.yml"
        builder.save(config, str(output))
        assert output.is_file()
        reloaded = RobotBuilder.from_config(str(output))
        assert reloaded.tool_frames == builder.tool_frames
        assert reloaded.collision_spheres == builder.collision_spheres
        assert reloaded.collision_matrix == builder.collision_matrix
        assert reloaded.num_spheres == builder.num_spheres

        debugger = RobotDebugger(str(output))
        assert debugger.robot_config.base_link == "panda_link0"
        assert debugger.robot_model.tool_frames == ["panda_hand"]
        assert debugger.robot_model.locked_joint_names == [
            "panda_finger_joint1",
            "panda_finger_joint2",
        ]
        collision = debugger.check_default_joint_configuration_collision()
        assert "has_collision" in collision
    print("PASS migration flow: robot_builder")


if __name__ == "__main__":
    main()
