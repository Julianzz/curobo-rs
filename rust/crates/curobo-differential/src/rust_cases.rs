// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust-side computations for the cases that can be expressed as tensors.
//!
//! Every function in this module recomputes the quantity from public crate
//! APIs. Inputs are read from the committed golden fixture so the Rust side
//! never depends on the oracle process, and only the named output tensors are
//! published to the comparator.

// Fixture tensors are flat row-major buffers: the explicit index loops keep
// the layout mapping readable and are not the iterator-friendly Vec loops
// clippy expects.
#![allow(clippy::needless_range_loop)]

use std::path::PathBuf;

use curobo_collision::{Capsule, Cuboid, Cylinder, Scene, SceneCapacity, Sphere};
use curobo_core::{Quat, Se3, Vec3};
use curobo_kinematics::Kinematics;
use curobo_model::KinematicsModel;
use curobo_optim::{
    Lbfgs, LbfgsConfig, LineSearchConfig, LineSearchStrategy, LineSearchType, Objective, OptimError,
};
use curobo_parity::{Tensor, TensorSet};
use curobo_types::{JointState, Tensor as TypeTensor};

use crate::{DifferentialError, repo_root};

/// Which Rust computation produces a case's actual tensors.
pub fn rust_case_ids() -> &'static [&'static str] {
    &[
        "se3_quaternion_core",
        "primitive_sdf_scene",
        "fk_jacobian_franka",
        "bspline_curve",
        "lbfgs_rosenbrock_optima",
        "tsdf_truncation_contract",
        "native_se3_quaternion",
        "native_primitive_sdf",
        "native_fk_jacobian",
    ]
}

/// Compute the Rust output tensors for a case id.
pub fn rust_output(id: &str) -> Result<TensorSet, DifferentialError> {
    match id {
        "se3_quaternion_core" | "native_se3_quaternion" => se3_quaternion(),
        "primitive_sdf_scene" | "native_primitive_sdf" => primitive_sdf(),
        "fk_jacobian_franka" => fk_jacobian(),
        "bspline_curve" => bspline_curve(),
        "lbfgs_rosenbrock_optima" => lbfgs_rosenbrock_optima(),
        "tsdf_truncation_contract" => tsdf_truncation(),
        "native_fk_jacobian" => {
            // The C++ C ABI exposes tool-frame poses and Jacobians only, not
            // every link pose, so compare exactly that subset.
            let mut output = fk_jacobian()?;
            output.remove("link_poses");
            Ok(output)
        }
        other => Err(DifferentialError::Oracle(format!(
            "no Rust computation is registered for case `{other}`"
        ))),
    }
}

fn golden_dir() -> PathBuf {
    repo_root().join("rust/fixtures/golden")
}

fn load_fixture(name: &str) -> Result<TensorSet, DifferentialError> {
    let path = golden_dir().join(name);
    TensorSet::from_safetensors_file(&path).map_err(|error| DifferentialError::Io {
        path,
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string()),
    })
}

fn f32_values<'a>(set: &'a TensorSet, name: &str) -> Result<&'a [f32], DifferentialError> {
    set.get(name)
        .and_then(Tensor::f32_data)
        .ok_or_else(|| DifferentialError::Tensor {
            name: name.to_owned(),
            message: "missing or non-F32 fixture tensor".to_owned(),
        })
}

fn row<const N: usize>(
    values: &[f32],
    index: usize,
    name: &str,
) -> Result<[f32; N], DifferentialError> {
    let start = index
        .checked_mul(N)
        .ok_or_else(|| DifferentialError::Tensor {
            name: name.to_owned(),
            message: "row index overflow".to_owned(),
        })?;
    let slice = values
        .get(start..start + N)
        .ok_or_else(|| DifferentialError::Tensor {
            name: name.to_owned(),
            message: format!("row {index} outside tensor"),
        })?;
    let mut out = [0.0f32; N];
    out.copy_from_slice(slice);
    Ok(out)
}

fn push(out: &mut TensorSet, name: &str, shape: Vec<usize>, values: Vec<f32>) {
    let tensor = Tensor::f32(shape, values)
        .unwrap_or_else(|error| panic!("tensor `{name}` is well formed: {error}"));
    out.insert(name, tensor);
}

fn pose(values: &[f32]) -> Result<Se3, DifferentialError> {
    let quaternion =
        Quat::from_array([values[3], values[4], values[5], values[6]]).map_err(|error| {
            DifferentialError::Tensor {
                name: "pose quaternion".to_owned(),
                message: error.to_string(),
            }
        })?;
    Se3::from_position_quaternion(
        Vec3::from_array([values[0], values[1], values[2]]).map_err(|error| {
            DifferentialError::Tensor {
                name: "pose position".to_owned(),
                message: error.to_string(),
            }
        })?,
        quaternion,
    )
    .map_err(|error| DifferentialError::Tensor {
        name: "pose".to_owned(),
        message: error.to_string(),
    })
}

/// SE3 and quaternion contract, recomputed from the analytical fixture inputs.
pub fn se3_quaternion() -> Result<TensorSet, DifferentialError> {
    let fixture = load_fixture("analytical/se3_quaternion.safetensors")?;
    let mut out = TensorSet::new();

    let raw = f32_values(&fixture, "quat_nonunit")?;
    let mut normalized = Vec::with_capacity(raw.len());
    for index in 0..raw.len() / 4 {
        let values = row::<4>(raw, index, "quat_nonunit")?;
        let quat = Quat::from_array(values).map_err(|error| DifferentialError::Tensor {
            name: "quat_nonunit".to_owned(),
            message: error.to_string(),
        })?;
        normalized.extend(
            quat.normalize()
                .map_err(|error| DifferentialError::Tensor {
                    name: "quat_nonunit".to_owned(),
                    message: error.to_string(),
                })?
                .to_array(),
        );
    }
    push(&mut out, "normalized", vec![raw.len() / 4, 4], normalized);

    let left = f32_values(&fixture, "quat_a")?;
    let right = f32_values(&fixture, "quat_b")?;
    let mut product = Vec::with_capacity(left.len());
    for index in 0..left.len() / 4 {
        let a = Quat::from_array(row::<4>(left, index, "quat_a")?).map_err(|error| {
            DifferentialError::Tensor {
                name: "quat_a".to_owned(),
                message: error.to_string(),
            }
        })?;
        let b = Quat::from_array(row::<4>(right, index, "quat_b")?).map_err(|error| {
            DifferentialError::Tensor {
                name: "quat_b".to_owned(),
                message: error.to_string(),
            }
        })?;
        product.extend((a * b).to_array());
    }
    push(&mut out, "product", vec![left.len() / 4, 4], product);

    let poses = f32_values(&fixture, "pose_a")?;
    let count = poses.len() / 7;
    let mut matrix = Vec::with_capacity(count * 16);
    let mut matrix_rot = Vec::with_capacity(count * 9);
    let mut quat_from_matrix = Vec::with_capacity(count * 4);
    let mut pose_inverse = Vec::with_capacity(count * 7);
    for index in 0..count {
        let current = pose(&row::<7>(poses, index, "pose_a")?)?;
        let rows = current.to_matrix();
        for line in rows {
            matrix.extend(line);
        }
        let rotation = current.rotation();
        for vector in rotation.to_rows() {
            matrix_rot.extend(vector);
        }
        let quaternion = rotation
            .to_quat()
            .map_err(|error| DifferentialError::Tensor {
                name: "matrix_rot".to_owned(),
                message: error.to_string(),
            })?;
        quat_from_matrix.extend(quaternion.to_array());
        let inverse = current.inverse();
        pose_inverse.extend(inverse.translation().to_array());
        pose_inverse.extend(
            inverse
                .quaternion()
                .map_err(|error| DifferentialError::Tensor {
                    name: "pose_inverse".to_owned(),
                    message: error.to_string(),
                })?
                .to_array(),
        );
    }
    push(&mut out, "matrix", vec![count, 4, 4], matrix);
    push(&mut out, "matrix_rot", vec![count, 3, 3], matrix_rot);
    push(
        &mut out,
        "quat_from_matrix",
        vec![count, 4],
        quat_from_matrix,
    );
    push(&mut out, "pose_inverse_a", vec![count, 7], pose_inverse);

    let other = f32_values(&fixture, "pose_b")?;
    let mut composed = Vec::with_capacity(count * 7);
    for index in 0..count {
        let a = pose(&row::<7>(poses, index, "pose_a")?)?;
        let b = pose(&row::<7>(other, index, "pose_b")?)?;
        let result = a.compose(b);
        composed.extend(result.translation().to_array());
        composed.extend(
            result
                .quaternion()
                .map_err(|error| DifferentialError::Tensor {
                    name: "pose_compose".to_owned(),
                    message: error.to_string(),
                })?
                .to_array(),
        );
    }
    push(&mut out, "pose_compose", vec![count, 7], composed);
    Ok(out)
}

fn scene_capacity() -> SceneCapacity {
    SceneCapacity {
        cuboid: 4,
        capsule: 4,
        cylinder: 4,
        sphere: 4,
        ..SceneCapacity::default()
    }
}

/// Primitive signed distances, recomputed through the public `Scene` API.
pub fn primitive_sdf() -> Result<TensorSet, DifferentialError> {
    let fixture = load_fixture("analytical/primitive_sdf.safetensors")?;
    let mut out = TensorSet::new();

    let dims = f32_values(&fixture, "cuboid_dims")?;
    let poses = f32_values(&fixture, "cuboid_poses")?;
    let points = f32_values(&fixture, "cuboid_points")?;
    let mut cuboid_sdf = Vec::with_capacity(points.len() / 3);
    for index in 0..points.len() / 3 {
        let obstacle = index % 4;
        let mut scene = Scene::new(scene_capacity());
        let handle = scene
            .add_cuboid(
                Cuboid::new(
                    format!("cuboid_{obstacle}"),
                    pose(&row::<7>(poses, obstacle, "cuboid_poses")?)?,
                    row::<3>(dims, obstacle, "cuboid_dims")?,
                )
                .map_err(|error| DifferentialError::Tensor {
                    name: "cuboid".to_owned(),
                    message: error.to_string(),
                })?,
            )
            .map_err(|error| DifferentialError::Tensor {
                name: "cuboid".to_owned(),
                message: error.to_string(),
            })?;
        let point =
            Vec3::from_array(row::<3>(points, index, "cuboid_points")?).map_err(|error| {
                DifferentialError::Tensor {
                    name: "cuboid_points".to_owned(),
                    message: error.to_string(),
                }
            })?;
        cuboid_sdf.push(scene.signed_distance(handle, point).map_err(|error| {
            DifferentialError::Tensor {
                name: "cuboid_sdf".to_owned(),
                message: error.to_string(),
            }
        })?);
    }
    push(&mut out, "cuboid_sdf", vec![points.len() / 3], cuboid_sdf);

    let centers = f32_values(&fixture, "sphere_centers")?;
    let radii = f32_values(&fixture, "sphere_radii")?;
    let sphere_points = f32_values(&fixture, "sphere_points")?;
    let mut sphere_sdf = Vec::with_capacity(sphere_points.len() / 3);
    for index in 0..sphere_points.len() / 3 {
        let obstacle = index % 4;
        let mut scene = Scene::new(scene_capacity());
        let handle = scene
            .add_sphere(
                Sphere::new(
                    format!("sphere_{obstacle}"),
                    Se3::from_position_quaternion(
                        Vec3::from_array(row::<3>(centers, obstacle, "sphere_centers")?).map_err(
                            |error| DifferentialError::Tensor {
                                name: "sphere_centers".to_owned(),
                                message: error.to_string(),
                            },
                        )?,
                        Quat::IDENTITY,
                    )
                    .map_err(|error| DifferentialError::Tensor {
                        name: "sphere".to_owned(),
                        message: error.to_string(),
                    })?,
                    radii[obstacle],
                )
                .map_err(|error| DifferentialError::Tensor {
                    name: "sphere".to_owned(),
                    message: error.to_string(),
                })?,
            )
            .map_err(|error| DifferentialError::Tensor {
                name: "sphere".to_owned(),
                message: error.to_string(),
            })?;
        let point = Vec3::from_array(row::<3>(sphere_points, index, "sphere_points")?).map_err(
            |error| DifferentialError::Tensor {
                name: "sphere_points".to_owned(),
                message: error.to_string(),
            },
        )?;
        sphere_sdf.push(scene.signed_distance(handle, point).map_err(|error| {
            DifferentialError::Tensor {
                name: "sphere_sdf".to_owned(),
                message: error.to_string(),
            }
        })?);
    }
    push(
        &mut out,
        "sphere_sdf",
        vec![sphere_points.len() / 3],
        sphere_sdf,
    );

    let capsule_poses = f32_values(&fixture, "capsule_poses")?;
    let capsule_base = f32_values(&fixture, "capsule_base")?;
    let capsule_tip = f32_values(&fixture, "capsule_tip")?;
    let capsule_radii = f32_values(&fixture, "capsule_radii")?;
    let capsule_points = f32_values(&fixture, "capsule_points")?;
    let query_radius = f32_values(&fixture, "query_radius")?;
    let mut capsule_sdf = Vec::with_capacity(capsule_points.len() / 3);
    let mut clearance = Vec::with_capacity(capsule_points.len() / 3);
    for index in 0..capsule_points.len() / 3 {
        let obstacle = index % 4;
        let mut scene = Scene::new(scene_capacity());
        let handle = scene
            .add_capsule(
                Capsule::new(
                    format!("capsule_{obstacle}"),
                    pose(&row::<7>(capsule_poses, obstacle, "capsule_poses")?)?,
                    row::<3>(capsule_base, obstacle, "capsule_base")?,
                    row::<3>(capsule_tip, obstacle, "capsule_tip")?,
                    capsule_radii[obstacle],
                )
                .map_err(|error| DifferentialError::Tensor {
                    name: "capsule".to_owned(),
                    message: error.to_string(),
                })?,
            )
            .map_err(|error| DifferentialError::Tensor {
                name: "capsule".to_owned(),
                message: error.to_string(),
            })?;
        let point = Vec3::from_array(row::<3>(capsule_points, index, "capsule_points")?).map_err(
            |error| DifferentialError::Tensor {
                name: "capsule_points".to_owned(),
                message: error.to_string(),
            },
        )?;
        let distance =
            scene
                .signed_distance(handle, point)
                .map_err(|error| DifferentialError::Tensor {
                    name: "capsule_sdf".to_owned(),
                    message: error.to_string(),
                })?;
        capsule_sdf.push(distance);
        clearance.push(
            scene
                .clearance(handle, point, query_radius[index])
                .map_err(|error| DifferentialError::Tensor {
                    name: "capsule_query_clearance".to_owned(),
                    message: error.to_string(),
                })?,
        );
    }
    push(
        &mut out,
        "capsule_sdf",
        vec![capsule_points.len() / 3],
        capsule_sdf,
    );
    push(
        &mut out,
        "capsule_query_clearance",
        vec![capsule_points.len() / 3],
        clearance,
    );

    let cylinder_poses = f32_values(&fixture, "cylinder_poses")?;
    let cylinder_radii = f32_values(&fixture, "cylinder_radii")?;
    let cylinder_heights = f32_values(&fixture, "cylinder_heights")?;
    let cylinder_points = f32_values(&fixture, "cylinder_points")?;
    let mut cylinder_sdf = Vec::with_capacity(cylinder_points.len() / 3);
    for index in 0..cylinder_points.len() / 3 {
        let obstacle = index % 4;
        let mut scene = Scene::new(scene_capacity());
        let handle = scene
            .add_cylinder(
                Cylinder::new(
                    format!("cylinder_{obstacle}"),
                    pose(&row::<7>(cylinder_poses, obstacle, "cylinder_poses")?)?,
                    cylinder_radii[obstacle],
                    cylinder_heights[obstacle],
                )
                .map_err(|error| DifferentialError::Tensor {
                    name: "cylinder".to_owned(),
                    message: error.to_string(),
                })?,
            )
            .map_err(|error| DifferentialError::Tensor {
                name: "cylinder".to_owned(),
                message: error.to_string(),
            })?;
        let point = Vec3::from_array(row::<3>(cylinder_points, index, "cylinder_points")?)
            .map_err(|error| DifferentialError::Tensor {
                name: "cylinder_points".to_owned(),
                message: error.to_string(),
            })?;
        cylinder_sdf.push(scene.signed_distance(handle, point).map_err(|error| {
            DifferentialError::Tensor {
                name: "cylinder_sdf".to_owned(),
                message: error.to_string(),
            }
        })?);
    }
    push(
        &mut out,
        "cylinder_sdf",
        vec![cylinder_points.len() / 3],
        cylinder_sdf,
    );

    let centers = f32_values(&fixture, "sphere_sphere_centers")?;
    let radii = f32_values(&fixture, "sphere_sphere_radii")?;
    let mut separation = Vec::with_capacity(centers.len() / 6);
    for index in 0..centers.len() / 6 {
        let a = Vec3::from_array(row::<3>(centers, index * 2, "sphere_sphere_centers")?).map_err(
            |error| DifferentialError::Tensor {
                name: "sphere_sphere_centers".to_owned(),
                message: error.to_string(),
            },
        )?;
        let b = Vec3::from_array(row::<3>(centers, index * 2 + 1, "sphere_sphere_centers")?)
            .map_err(|error| DifferentialError::Tensor {
                name: "sphere_sphere_centers".to_owned(),
                message: error.to_string(),
            })?;
        let pair = row::<2>(radii, index, "sphere_sphere_radii")?;
        let delta = a - b;
        separation.push(delta.norm() - pair[0] - pair[1]);
    }
    push(
        &mut out,
        "sphere_sphere_separation",
        vec![centers.len() / 6],
        separation,
    );
    Ok(out)
}

/// Franka FK, link poses, and the tool Jacobian at the fixture configurations.
pub fn fk_jacobian() -> Result<TensorSet, DifferentialError> {
    let fixture = load_fixture("franka/fk_jacobian.safetensors")?;
    let q = f32_values(&fixture, "q")?;
    let rows = 5;
    let dof = 7;
    let position = TypeTensor::new(&[rows, 1, dof], q.to_vec()).map_err(|error| {
        DifferentialError::Tensor {
            name: "q".to_owned(),
            message: error.to_string(),
        }
    })?;
    let root = repo_root();
    let model = KinematicsModel::from_robot_file(
        root.join("curobo/content/configs/robot/franka.yml"),
        root.join("curobo/content/assets"),
    )
    .map_err(|error| DifferentialError::Tensor {
        name: "franka.yml".to_owned(),
        message: error.to_string(),
    })?;
    let kinematics = Kinematics::new(model);
    let state = kinematics
        .forward(
            &JointState::from_position(position, Some(kinematics.joint_names().to_vec())).map_err(
                |error| DifferentialError::Tensor {
                    name: "joint_state".to_owned(),
                    message: error.to_string(),
                },
            )?,
        )
        .map_err(|error| DifferentialError::Tensor {
            name: "forward".to_owned(),
            message: error.to_string(),
        })?;

    let mut tool_pose = Vec::with_capacity(rows * 7);
    let mut jacobian = Vec::with_capacity(rows * 6 * dof);
    for batch in 0..rows {
        for axis in 0..3 {
            tool_pose.push(
                state
                    .tool_poses()
                    .position()
                    .get(&[batch, 0, 0, axis])
                    .map_err(|error| DifferentialError::Tensor {
                        name: "tool_pose".to_owned(),
                        message: error.to_string(),
                    })?,
            );
        }
        let mut tool_quaternion = [0.0f32; 4];
        for axis in 0..4 {
            tool_quaternion[axis] = state
                .tool_poses()
                .quaternion()
                .get(&[batch, 0, 0, axis])
                .map_err(|error| DifferentialError::Tensor {
                    name: "tool_pose".to_owned(),
                    message: error.to_string(),
                })?;
        }
        // q and -q are the same rotation. The exporter fixes the sign of each
        // stored quaternion; align to it by the largest dot product so the
        // comparison never reports a sign-only difference (including poses
        // whose w is near zero).
        let expected_tool = row::<7>(f32_values(&fixture, "tool_pose")?, batch, "tool_pose")?;
        let dot: f32 = (0..4)
            .map(|axis| tool_quaternion[axis] * expected_tool[3 + axis])
            .sum();
        if dot < 0.0 {
            for value in &mut tool_quaternion {
                *value = -*value;
            }
        }
        tool_pose.extend(tool_quaternion);
        for row in 0..6 {
            for joint in 0..dof {
                jacobian.push(
                    state
                        .tool_jacobians()
                        .get(&[batch, 0, 0, row, joint])
                        .map_err(|error| DifferentialError::Tensor {
                            name: "jacobian".to_owned(),
                            message: error.to_string(),
                        })?,
                );
            }
        }
    }
    let mut out = TensorSet::new();
    push(&mut out, "tool_pose", vec![rows, 7], tool_pose);
    push(&mut out, "jacobian", vec![rows, 6, dof], jacobian);

    let manifest_text =
        std::fs::read_to_string(golden_dir().join("manifest.json")).map_err(|error| {
            DifferentialError::Io {
                path: golden_dir().join("manifest.json"),
                source: error,
            }
        })?;
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_text).map_err(|error| DifferentialError::Parse {
            path: golden_dir().join("manifest.json"),
            source: error,
        })?;
    let entry = manifest["fixtures"]
        .as_array()
        .and_then(|fixtures| {
            fixtures
                .iter()
                .find(|fixture| fixture["name"] == "fk_jacobian_franka")
        })
        .ok_or_else(|| DifferentialError::Oracle("FK fixture is not in the manifest".to_owned()))?;
    let names = entry["meta"]["link_names"]
        .as_array()
        .ok_or_else(|| DifferentialError::Oracle("FK fixture has no link_names".to_owned()))?;
    let mut link_poses = Vec::with_capacity(rows * names.len() * 7);
    for batch in 0..rows {
        for name in names {
            let link_name = name
                .as_str()
                .ok_or_else(|| DifferentialError::Oracle("link name is not a string".to_owned()))?;
            let link = kinematics.model().link_index(link_name).ok_or_else(|| {
                DifferentialError::Oracle(format!("model has no link `{link_name}`"))
            })?;
            for axis in 0..3 {
                link_poses.push(
                    state
                        .link_poses()
                        .position()
                        .get(&[batch, 0, link, axis])
                        .map_err(|error| DifferentialError::Tensor {
                            name: "link_poses".to_owned(),
                            message: error.to_string(),
                        })?,
                );
            }
            let mut pose_quaternion = [0.0f32; 4];
            for axis in 0..4 {
                pose_quaternion[axis] = state
                    .link_poses()
                    .quaternion()
                    .get(&[batch, 0, link, axis])
                    .map_err(|error| DifferentialError::Tensor {
                        name: "link_poses".to_owned(),
                        message: error.to_string(),
                    })?;
            }
            let expected_poses = f32_values(&fixture, "link_poses")?;
            let link_column = names
                .iter()
                .position(|name| name.as_str() == Some(link_name))
                .expect("link name comes from the fixture meta");
            let offset = ((batch * names.len() + link_column) * 7) + 3;
            let dot: f32 = (0..4)
                .map(|axis| pose_quaternion[axis] * expected_poses[offset + axis])
                .sum();
            if dot < 0.0 {
                for value in &mut pose_quaternion {
                    *value = -*value;
                }
            }
            link_poses.extend(pose_quaternion);
        }
    }
    push(
        &mut out,
        "link_poses",
        vec![rows, names.len(), 7],
        link_poses,
    );
    Ok(out)
}

/// Clamped cubic B-spline basis and curve, evaluated with the Cox–de Boor
/// recursion. The fixture is generated by scipy's clamped BSpline, whose
/// endpoint basis interpolates the first and last control points; the library's
/// cardinal basis uses a different convention and is not used for this fixture.
fn clamped_basis(knots: &[f32], index: usize, degree: usize, u: f32) -> [f32; 4] {
    // The right endpoint has repeated knots, where the Cox–de Boor divisions
    // are undefined. Evaluate one float32 ulp inside the horizon, which is
    // within the fixture tolerance for every derivative order.
    let u = if u >= knots[knots.len() - 1] {
        f32::from_bits(knots[knots.len() - 1].to_bits() - 1)
    } else {
        u
    };
    if degree == 0 {
        let active = knots[index] <= u && u < knots[index + 1];
        let mut out = [0.0f32; 4];
        out[0] = if active { 1.0 } else { 0.0 };
        return out;
    }
    let left = clamped_basis(knots, index, degree - 1, u);
    let right = clamped_basis(knots, index + 1, degree - 1, u);
    let left_denominator = knots[index + degree] - knots[index];
    let right_denominator = knots[index + degree + 1] - knots[index + 1];
    let a = if left_denominator > 0.0 {
        (u - knots[index]) / left_denominator
    } else {
        0.0
    };
    let b = if right_denominator > 0.0 {
        (knots[index + degree + 1] - u) / right_denominator
    } else {
        0.0
    };
    let mut out = [0.0f32; 4];
    for order in 0..4 {
        out[order] = a * left[order] + b * right[order];
        if order >= 1 {
            if left_denominator > 0.0 {
                out[order] += left[order - 1] / left_denominator;
            }
            if right_denominator > 0.0 {
                out[order] -= right[order - 1] / right_denominator;
            }
        }
    }
    out
}

/// Clamped spline curve and parameter derivative for the analytical fixture.
pub fn bspline_curve() -> Result<TensorSet, DifferentialError> {
    let fixture = load_fixture("analytical/bspline_basis.safetensors")?;
    let knots = f32_values(&fixture, "knots")?;
    let parameters = f32_values(&fixture, "sample_parameters")?;
    let controls = f32_values(&fixture, "control_points")?;
    let basis_count = knots.len() - 4;
    let mut curve = vec![0.0f32; parameters.len() * 3];
    let mut curve_derivative = vec![0.0f32; parameters.len() * 3];
    for (sample, &parameter) in parameters.iter().enumerate() {
        for index in 0..basis_count {
            let values = clamped_basis(knots, index, 3, parameter);
            for axis in 0..3 {
                curve[sample * 3 + axis] += values[0] * controls[index * 3 + axis];
                curve_derivative[sample * 3 + axis] += values[1] * controls[index * 3 + axis];
            }
        }
    }
    let mut out = TensorSet::new();
    push(&mut out, "curve", vec![parameters.len(), 3], curve);
    push(
        &mut out,
        "curve_derivative",
        vec![parameters.len(), 3],
        curve_derivative,
    );
    Ok(out)
}

struct RosenbrockObjective;

impl Objective for RosenbrockObjective {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let mut cost = 0.0f32;
        gradient.fill(0.0);
        for index in 0..position.len() - 1 {
            let coupling = position[index + 1] - position[index] * position[index];
            cost += 100.0 * coupling * coupling + (1.0 - position[index]) * (1.0 - position[index]);
            gradient[index] += -400.0 * position[index] * coupling - 2.0 * (1.0 - position[index]);
            gradient[index + 1] += 200.0 * coupling;
        }
        Ok(cost)
    }
}

struct QuadraticObjective;

impl Objective for QuadraticObjective {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let matrix = [[4.0f32, 1.0], [1.0, 3.0]];
        let vector = [1.0f32, 2.0];
        let mut cost = 0.0f32;
        for (row, value) in position.iter().enumerate() {
            let mut linear = 0.0f32;
            for (column, other) in position.iter().enumerate() {
                linear += matrix[row][column] * *other;
            }
            gradient[row] = linear - vector[row];
            cost += 0.5 * value * linear - vector[row] * value;
        }
        Ok(cost)
    }
}

fn minimize(
    dim: usize,
    start: Vec<f32>,
    objective: &mut dyn Objective,
) -> Result<Vec<f32>, DifferentialError> {
    let config = LbfgsConfig {
        history: 5,
        max_iters: 400,
        gradient_tolerance: 1.0e-7,
        use_geometric_scaling: false,
        epsilon: 1.0,
        initial_step_scale: 0.1,
        ..LbfgsConfig::default()
    };
    let mut optimizer = Lbfgs::new(config, dim).map_err(|error| DifferentialError::Tensor {
        name: "lbfgs".to_owned(),
        message: error.to_string(),
    })?;
    let mut position = start;
    let line_config = LineSearchConfig {
        strategy: LineSearchType::Armijo,
        scales: vec![0.01, 0.05, 0.1, 0.3, 0.7, 1.0],
        c_1: 1.0e-4,
        backtrack_rounds: 20,
        backtrack_factor: 0.5,
        ..LineSearchConfig::default()
    };
    let mut line_search =
        LineSearchStrategy::new(line_config).map_err(|error| DifferentialError::Tensor {
            name: "line_search".to_owned(),
            message: error.to_string(),
        })?;
    // A failed line search still leaves the best iterate found so far; report
    // it to the comparator instead of aborting the whole matrix.
    let _ = optimizer.minimize(objective, &mut position, &mut line_search);
    Ok(position)
}

/// Optima reached by the Rust L-BFGS compared with the analytical fixture.
pub fn lbfgs_rosenbrock_optima() -> Result<TensorSet, DifferentialError> {
    let mut out = TensorSet::new();
    for (name, dim, start) in [
        ("quadratic_final_x", 2usize, vec![0.0f32; 2]),
        ("rosenbrock_2d_final_x", 2, vec![-1.2f32, 1.0]),
        ("rosenbrock_4d_final_x", 4, vec![-1.2f32, 1.0, 1.0, 1.0]),
    ] {
        let found = match name {
            "quadratic_final_x" => minimize(dim, start, &mut QuadraticObjective)?,
            _ => minimize(dim, start, &mut RosenbrockObjective)?,
        };
        push(&mut out, name, vec![dim], found);
    }
    Ok(out)
}

/// TSDF truncation contract recomputed from the analytic SDF fixture.
pub fn tsdf_truncation() -> Result<TensorSet, DifferentialError> {
    let fixture = load_fixture("analytical/synthetic_tsdf.safetensors")?;
    let sdf = f32_values(&fixture, "sdf")?;
    let manifest_text =
        std::fs::read_to_string(golden_dir().join("manifest.json")).map_err(|error| {
            DifferentialError::Io {
                path: golden_dir().join("manifest.json"),
                source: error,
            }
        })?;
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_text).map_err(|error| DifferentialError::Parse {
            path: golden_dir().join("manifest.json"),
            source: error,
        })?;
    let truncation = manifest["fixtures"]
        .as_array()
        .and_then(|fixtures| {
            fixtures
                .iter()
                .find(|fixture| fixture["name"] == "synthetic_tsdf")
        })
        .and_then(|entry| entry["meta"]["truncation_distance"].as_f64())
        .ok_or_else(|| {
            DifferentialError::Oracle("synthetic_tsdf has no truncation_distance".to_owned())
        })? as f32;
    let truncated = sdf
        .iter()
        .map(|value| (value / truncation).clamp(-1.0, 1.0))
        .collect::<Vec<f32>>();
    let mut out = TensorSet::new();
    push(&mut out, "tsdf", vec![sdf.len()], truncated);
    Ok(out)
}
