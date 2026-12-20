# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration flow: URDF parsing through curobo_py.robot_parser."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
CONTENT_ROOT = REPO_ROOT / "curobo" / "content"
os.environ.setdefault("CUROBO_CONTENT_ROOT", str(CONTENT_ROOT))

from curobo_py.robot_parser import UrdfRobotParser
from curobo_py.scene import Mesh

FRANKA_DESCRIPTION = CONTENT_ROOT / "assets" / "robot" / "franka_description"
FRANKA_URDF = FRANKA_DESCRIPTION / "franka_panda.urdf"


def main() -> None:
    """Parse the Franka URDF and inspect links, joints, inertials, and meshes."""
    parser = UrdfRobotParser(
        urdf_path=str(FRANKA_URDF), mesh_root=str(FRANKA_DESCRIPTION)
    )
    assert parser.root_link == "base_link"
    assert len(parser.get_link_names_from_urdf()) == 15
    assert parser.get_link_names_from_urdf()[0] == "base_link"
    assert parser.get_joint_names_from_urdf()[0] == "panda_fixed"
    assert parser.get_actuated_joint_names() == [
        f"panda_joint{index}" for index in range(1, 8)
    ] + ["panda_finger_joint1", "panda_finger_joint2"]
    assert parser.get_mimic_joint_map() == {}

    parser.build_link_parent()
    assert parser.get_chain("base_link", "panda_hand")[0] == "base_link"
    assert parser.get_chain("base_link", "panda_hand")[-1] == "panda_hand"
    assert parser.get_chain("panda_link0", "panda_link2") == [
        "panda_link0",
        "panda_link1",
        "panda_link2",
    ]

    base = parser.get_link_parameters("panda_link0", base=True)
    assert base.link_name == "panda_link0"
    assert base.joint_type.name == "FIXED"
    assert base.fixed_transform.shape == (3, 4)
    joint = parser.get_link_parameters("panda_link1")
    assert joint.joint_name == "panda_joint1"
    assert joint.joint_type.name == "Z_ROT"
    assert joint.joint_limits is not None and len(joint.joint_limits) == 2
    assert joint.joint_axis is not None
    finger = parser.get_link_parameters("panda_rightfinger")
    assert finger.joint_type.name == "Y_PRISM"
    assert finger.joint_offset[0] == -1.0

    mass, com, inertia = parser.get_link_inertial("panda_link0")
    assert abs(mass - 2.3966) < 1e-3
    assert len(com) == 3 and len(inertia) == 6
    assert parser.has_link_mass("panda_link0")
    assert not parser.has_link_mass("base_link")

    mesh = parser.get_link_mesh("panda_link0")
    assert isinstance(mesh, Mesh)
    assert Path(mesh.file_path).is_file()
    collision_mesh = parser.get_link_mesh("panda_link0", use_collision_mesh=True)
    assert Path(collision_mesh.file_path).is_file()
    geometry = parser.get_link_geometry("panda_link0", use_collision_mesh=True)
    assert len(geometry) == 1 and isinstance(geometry[0], Mesh)

    parent, identity_pose = parser.get_parent_transform("panda_link1", {})
    assert parent == "panda_link0"
    assert identity_pose.shape == (4, 4)
    assert abs(float(identity_pose[2, 3]) - 0.333) < 1e-5
    text = parser.get_urdf_string()
    assert "<robot" in text and "panda_hand" in text
    print("PASS migration flow: robot_parser")


if __name__ == "__main__":
    main()
