// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for perception depth filtering, robot segmentation, semantic
//! filtering, and articulated robot meshes.
//!
//! Every operation runs on the CPU reference path over `curobo-perception`:
//! [`PerceptionDepthFilter`] wraps [`curobo_perception::DepthFilter`],
//! [`PerceptionRobotSegmenter`] wraps [`curobo_perception::RobotSegmenter`]
//! and camera projection from [`curobo_perception::CameraObservationView`],
//! [`semantic_filter_select`] evaluates [`curobo_perception::SemanticFilter`]
//! over [`curobo_perception::BlockFeatureField`] nodes, and
//! [`PerceptionRobotMesh`] samples surfaces through
//! [`curobo_perception::RigidObject`]. [`PerceptionRobotModel`] loads a cuRobo
//! robot configuration and evaluates forward kinematics over
//! `curobo-kinematics`, so the Python facade can build a robot segmenter and an
//! articulated mesh from a configuration file without importing torch, warp, or
//! trimesh.
//!
//! Mesh loading reads Wavefront `.obj` link meshes only. A link whose visual
//! mesh is another format (for example `.dae`) falls back to its `.obj`
//! collision mesh; a link with no `.obj` geometry at all is reported as an
//! error rather than as an empty mesh.

use curobo_calibration::{Pose as MeshPose, TriangleMesh as MeshTriangles};
use curobo_kinematics::Kinematics;
use curobo_model::{KinematicsModel, RobotBuilder, SphereBuffer};
use curobo_perception::{
    BlockFeatureField, BlockSparseStorage, CameraObservationView, DepthFilter, FilterDepthConfig,
    RigidObject, RobotSegmenter as CoreSegmenter, SemanticFilter as CoreSemanticFilter,
    SemanticMasks, SemanticMode, StorageConfig,
};
use curobo_types::{JointState, Tensor};
use numpy::{PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;

use crate::error::value_error;

const IDENTITY_POSE: [f32; 7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];

type DepthFilterOutput<'py> = (Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<bool>>);
type SegmentOutput<'py> = (Bound<'py, PyArray2<bool>>, Bound<'py, PyArray2<f32>>);
type ForwardOutput<'py> = (
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray3<f32>>,
);
type LinkMeshRows = (Vec<Vec<f32>>, Vec<Vec<i32>>);
type LinkMeshArrays<'py> = Vec<(String, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<i32>>)>;
type SampleOutput<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);

fn perception_values_3d(
    array: &PyReadonlyArray3<'_, f32>,
    context: &str,
) -> PyResult<(usize, usize, usize, Vec<f32>)> {
    let view = array.as_array();
    let shape = view.shape();
    let (batch, height, width) = (shape[0], shape[1], shape[2]);
    let mut values = Vec::with_capacity(batch * height * width);
    for &value in &view {
        if !value.is_finite() {
            return Err(value_error(
                context,
                "array must contain only finite values",
            ));
        }
        values.push(value);
    }
    Ok((batch, height, width, values))
}

fn perception_values_2d(array: &PyReadonlyArray2<'_, f32>, context: &str) -> PyResult<Vec<f32>> {
    let mut values = Vec::new();
    for &value in array.as_array().iter() {
        if !value.is_finite() {
            return Err(value_error(
                context,
                "array must contain only finite values",
            ));
        }
        values.push(value);
    }
    Ok(values)
}

fn intrinsics_matrix(values: &[f32], context: &str) -> PyResult<[f32; 9]> {
    if values.len() != 9 {
        return Err(value_error(
            context,
            format!("intrinsics must contain 9 values, got {}", values.len()),
        ));
    }
    let mut intrinsics = [0.0_f32; 9];
    intrinsics.copy_from_slice(values);
    if intrinsics.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            context,
            "intrinsics must contain only finite values",
        ));
    }
    Ok(intrinsics)
}

fn pose_vector(values: &[f32], context: &str) -> PyResult<[f32; 7]> {
    if values.len() != 7 {
        return Err(value_error(
            context,
            format!(
                "pose must contain 7 values (xyz, wxyz), got {}",
                values.len()
            ),
        ));
    }
    let mut pose = [0.0_f32; 7];
    pose.copy_from_slice(values);
    if pose.iter().any(|value| !value.is_finite()) {
        return Err(value_error(context, "pose must contain only finite values"));
    }
    Ok(pose)
}

fn squeeze_horizon_rows(data: &[f32], shape: &[usize], trailing: usize) -> Vec<Vec<Vec<f32>>> {
    let batch = shape[0];
    let horizon = shape[1];
    let rows = shape[2];
    let mut out = Vec::with_capacity(batch);
    for batch_index in 0..batch {
        let mut frame = Vec::with_capacity(rows);
        for row in 0..rows {
            let base = ((batch_index * horizon) * rows + row) * trailing;
            frame.push(data[base..base + trailing].to_vec());
        }
        out.push(frame);
    }
    out
}

fn rows_of_vertices(vertices: &[[f32; 3]]) -> Vec<Vec<f32>> {
    vertices.iter().map(|v| v.to_vec()).collect()
}

/// Depth filter over `curobo-perception` with reusable buffers.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct PerceptionDepthFilter {
    filter: DepthFilter,
}

#[pymethods]
impl PerceptionDepthFilter {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        height: usize,
        width: usize,
        num_batch: usize,
        depth_minimum_distance: f32,
        depth_maximum_distance: f32,
        flying_pixel_threshold: Option<f32>,
        bilateral_kernel_size: Option<usize>,
        bilateral_sigma_spatial: f32,
        bilateral_sigma_depth: f32,
    ) -> PyResult<Self> {
        let config = FilterDepthConfig {
            depth_minimum_distance,
            depth_maximum_distance,
            flying_pixel_threshold,
            bilateral_kernel_size,
            bilateral_sigma_spatial,
            bilateral_sigma_depth,
        };
        let filter = DepthFilter::new(height, width, num_batch, config)
            .map_err(|error| value_error("FilterDepth", error))?;
        Ok(Self { filter })
    }

    #[getter]
    fn batch(&self) -> usize {
        self.filter.batch()
    }

    #[getter]
    fn height(&self) -> usize {
        self.filter.height()
    }

    #[getter]
    fn width(&self) -> usize {
        self.filter.width()
    }

    /// Filter a contiguous `(B, H, W)` float32 depth frame into filtered depth
    /// and a boolean valid mask; invalid samples are zeroed.
    fn filter<'py>(
        &mut self,
        py: Python<'py>,
        depth: PyReadonlyArray3<'_, f32>,
    ) -> PyResult<DepthFilterOutput<'py>> {
        let (batch, height, width, values) = perception_values_3d(&depth, "FilterDepth")?;
        if batch != self.filter.batch()
            || height != self.filter.height()
            || width != self.filter.width()
        {
            return Err(value_error(
                "FilterDepth",
                format!(
                    "depth image must have shape ({}, {}, {}), got ({}, {}, {})",
                    self.filter.batch(),
                    self.filter.height(),
                    self.filter.width(),
                    batch,
                    height,
                    width
                ),
            ));
        }
        let filtered = self
            .filter
            .filter(&values)
            .map_err(|error| value_error("FilterDepth", error))?;
        let frame_len = height * width;
        let mut depth_rows = Vec::with_capacity(batch);
        let mut mask_rows = Vec::with_capacity(batch);
        for frame in 0..batch {
            let start = frame * frame_len;
            let mut depth_frame = Vec::with_capacity(height);
            let mut mask_frame = Vec::with_capacity(height);
            for row in 0..height {
                let row_start = start + row * width;
                depth_frame.push(filtered.depth()[row_start..row_start + width].to_vec());
                mask_frame.push(
                    filtered.mask()[row_start..row_start + width]
                        .iter()
                        .map(|&value| value != 0)
                        .collect(),
                );
            }
            depth_rows.push(depth_frame);
            mask_rows.push(mask_frame);
        }
        Ok((
            PyArray3::from_vec3(py, &depth_rows)?,
            PyArray3::from_vec3(py, &mask_rows)?,
        ))
    }
}

/// Robot mask segmenter over `curobo-perception` camera depth projection.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct PerceptionRobotSegmenter {
    segmenter: CoreSegmenter,
    height: usize,
    width: usize,
    intrinsics: [f32; 9],
    distance_threshold: f32,
}

impl PerceptionRobotSegmenter {
    fn ensure_layout(
        &mut self,
        height: usize,
        width: usize,
        intrinsics: [f32; 9],
    ) -> PyResult<&mut CoreSegmenter> {
        if height != self.height || width != self.width || intrinsics != self.intrinsics {
            self.segmenter = CoreSegmenter::new(height, width, intrinsics, self.distance_threshold)
                .map_err(|error| value_error("RobotSegmenter", error))?;
            self.height = height;
            self.width = width;
            self.intrinsics = intrinsics;
        }
        Ok(&mut self.segmenter)
    }
}

#[pymethods]
impl PerceptionRobotSegmenter {
    #[new]
    fn new(
        height: usize,
        width: usize,
        intrinsics: Vec<f32>,
        distance_threshold: f32,
    ) -> PyResult<Self> {
        let intrinsics = intrinsics_matrix(&intrinsics, "RobotSegmenter")?;
        let segmenter = CoreSegmenter::new(height, width, intrinsics, distance_threshold)
            .map_err(|error| value_error("RobotSegmenter", error))?;
        Ok(Self {
            segmenter,
            height,
            width,
            intrinsics,
            distance_threshold,
        })
    }

    /// Back-project a `(H, W)` depth image into camera-frame points `(H*W, 3)`.
    fn project_depth<'py>(
        &self,
        py: Python<'py>,
        depth: PyReadonlyArray2<'_, f32>,
        intrinsics: Vec<f32>,
        depth_to_meter: f32,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let view = depth.as_array();
        let (height, width) = (view.shape()[0], view.shape()[1]);
        let values = perception_values_2d(&depth, "RobotSegmenter.get_pointcloud_from_depth")?;
        let intrinsics = intrinsics_matrix(&intrinsics, "RobotSegmenter")?;
        let observation = CameraObservationView::new(
            &values,
            height,
            width,
            intrinsics,
            IDENTITY_POSE,
            depth_to_meter,
        )
        .map_err(|error| value_error("RobotSegmenter.get_pointcloud_from_depth", error))?;
        let mut points = vec![0.0_f32; values.len() * 3];
        observation
            .project_depth(&mut points)
            .map_err(|error| value_error("RobotSegmenter.get_pointcloud_from_depth", error))?;
        let rows: Vec<Vec<f32>> = points.chunks_exact(3).map(|row| row.to_vec()).collect();
        Ok(PyArray2::from_vec2(py, &rows)?)
    }

    /// Segment one `(H, W)` depth frame using collision spheres `[S, 4]`.
    #[allow(clippy::too_many_arguments)]
    fn segment<'py>(
        &mut self,
        py: Python<'py>,
        depth: PyReadonlyArray2<'_, f32>,
        intrinsics: Vec<f32>,
        pose: Vec<f32>,
        depth_to_meter: f32,
        spheres: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<SegmentOutput<'py>> {
        let view = depth.as_array();
        let (height, width) = (view.shape()[0], view.shape()[1]);
        let values = perception_values_2d(&depth, "RobotSegmenter")?;
        let intrinsics = intrinsics_matrix(&intrinsics, "RobotSegmenter")?;
        let pose = pose_vector(&pose, "RobotSegmenter")?;
        let sphere_view = spheres.as_array();
        if sphere_view.shape()[1] != 4 {
            return Err(value_error(
                "RobotSegmenter",
                format!(
                    "collision spheres must have shape (S, 4), got ({}, {})",
                    sphere_view.shape()[0],
                    sphere_view.shape()[1]
                ),
            ));
        }
        let sphere_values = perception_values_2d(&spheres, "RobotSegmenter")?;
        let observation =
            CameraObservationView::new(&values, height, width, intrinsics, pose, depth_to_meter)
                .map_err(|error| value_error("RobotSegmenter", error))?;
        let segmenter = self.ensure_layout(height, width, intrinsics)?;
        let mask = segmenter
            .segment_camera_view(&observation, &sphere_values)
            .map_err(|error| value_error("RobotSegmenter", error))?;
        let mut mask_rows = Vec::with_capacity(height);
        let mut filtered_rows = Vec::with_capacity(height);
        for row in 0..height {
            let start = row * width;
            mask_rows.push(
                mask.mask()[start..start + width]
                    .iter()
                    .map(|&value| value != 0)
                    .collect(),
            );
            filtered_rows.push(mask.filtered()[start..start + width].to_vec());
        }
        Ok((
            PyArray2::from_vec2(py, &mask_rows)?,
            PyArray2::from_vec2(py, &filtered_rows)?,
        ))
    }
}

/// Forward kinematics and link-mesh loader for one cuRobo robot configuration.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct PerceptionRobotModel {
    kinematics: Kinematics,
    builder: RobotBuilder,
    mesh_link_names: Vec<String>,
}

fn is_obj_mesh(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("obj"))
}

impl PerceptionRobotModel {
    fn link_mesh_rows(&self, link_name: &str) -> PyResult<LinkMeshRows> {
        let link = self
            .builder
            .urdf()
            .links
            .iter()
            .find(|link| link.name == link_name)
            .ok_or_else(|| {
                value_error(
                    "RobotMesh.from_kinematics",
                    format!("mesh link {link_name} is not in the robot URDF"),
                )
            })?;
        let visual_objs: Vec<_> = link
            .visual_meshes
            .iter()
            .filter(|mesh| is_obj_mesh(&self.builder.resolve_mesh(&mesh.filename)))
            .collect();
        let collision_objs: Vec<_> = link
            .collision_meshes
            .iter()
            .filter(|mesh| is_obj_mesh(&self.builder.resolve_mesh(&mesh.filename)))
            .collect();
        let mesh_refs = if !visual_objs.is_empty() {
            visual_objs
        } else if !collision_objs.is_empty() {
            collision_objs
        } else if link.visual_meshes.is_empty() && link.collision_meshes.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        } else {
            return Err(value_error(
                "RobotMesh.from_kinematics",
                format!(
                    "link {link_name} has no Wavefront .obj visual or collision mesh; \
                     Rust perception mesh loading supports .obj files only"
                ),
            ));
        };
        let mut vertices: Vec<[f32; 3]> = Vec::new();
        let mut faces: Vec<[i32; 3]> = Vec::new();
        for mesh_ref in mesh_refs {
            let path = self.builder.resolve_mesh(&mesh_ref.filename);
            let mesh = curobo_collision::TriangleMesh::from_obj_file(&path).map_err(|error| {
                value_error(
                    "RobotMesh.from_kinematics",
                    format!("link {link_name} mesh {}: {error}", mesh_ref.filename),
                )
            })?;
            let scale = mesh_ref.scale.unwrap_or([1.0, 1.0, 1.0]);
            let matrix = mesh_ref.origin.matrix;
            for triangle in 0..mesh.triangle_count() {
                let Some(corners) = mesh.triangle(triangle) else {
                    continue;
                };
                let base = vertices.len() as i32;
                for corner in corners {
                    let point = corner.to_array();
                    let scaled = [
                        point[0] * scale[0],
                        point[1] * scale[1],
                        point[2] * scale[2],
                    ];
                    let transformed = [
                        matrix[0][0] * scaled[0]
                            + matrix[0][1] * scaled[1]
                            + matrix[0][2] * scaled[2]
                            + mesh_ref.origin.xyz[0],
                        matrix[1][0] * scaled[0]
                            + matrix[1][1] * scaled[1]
                            + matrix[1][2] * scaled[2]
                            + mesh_ref.origin.xyz[1],
                        matrix[2][0] * scaled[0]
                            + matrix[2][1] * scaled[1]
                            + matrix[2][2] * scaled[2]
                            + mesh_ref.origin.xyz[2],
                    ];
                    if transformed.iter().any(|value| !value.is_finite()) {
                        return Err(value_error(
                            "RobotMesh.from_kinematics",
                            format!(
                                "link {link_name} mesh {} has non-finite vertices",
                                mesh_ref.filename
                            ),
                        ));
                    }
                    vertices.push(transformed);
                }
                faces.push([base, base + 1, base + 2]);
            }
        }
        Ok((
            rows_of_vertices(&vertices),
            faces.iter().map(|f| f.to_vec()).collect(),
        ))
    }
}

#[pymethods]
impl PerceptionRobotModel {
    #[new]
    #[pyo3(signature = (robot_yaml, assets_root, collision_sphere_buffer=None))]
    fn new(
        robot_yaml: String,
        assets_root: String,
        collision_sphere_buffer: Option<f32>,
    ) -> PyResult<Self> {
        if let Some(buffer) = collision_sphere_buffer
            && (!buffer.is_finite() || buffer < 0.0)
        {
            return Err(value_error(
                "RobotSegmenter.collision_sphere_buffer",
                format!("collision_sphere_buffer must be finite and non-negative, got {buffer}"),
            ));
        }
        let (mut cfg, builder) = RobotBuilder::from_config(&robot_yaml, &assets_root)
            .map_err(|error| value_error("RobotSegmenter.from_robot_file", error))?;
        if let Some(buffer) = collision_sphere_buffer {
            cfg.collision_sphere_buffer = Some(SphereBuffer::Scalar(buffer));
        }
        let model = KinematicsModel::from_config(&cfg, builder.urdf())
            .map_err(|error| value_error("RobotSegmenter.from_robot_file", error))?;
        let mesh_link_names = cfg.mesh_link_names;
        Ok(Self {
            kinematics: Kinematics::new(model),
            builder,
            mesh_link_names,
        })
    }

    fn joint_names(&self) -> Vec<String> {
        self.kinematics.joint_names().to_vec()
    }

    fn base_link(&self) -> String {
        self.kinematics.model().base_link().to_owned()
    }

    fn link_names(&self) -> Vec<String> {
        self.kinematics
            .model()
            .links()
            .iter()
            .map(|link| link.name.clone())
            .collect()
    }

    fn mesh_link_names(&self) -> Vec<String> {
        self.mesh_link_names.clone()
    }

    /// Evaluate forward kinematics for `(B, D)` joint positions.
    ///
    /// Returns `(robot_spheres [B, S, 4], link_positions [B, N, 3],
    /// link_quaternions [B, N, 4])`; the horizon axis of the underlying
    /// `[B, 1, ...]` state is squeezed.
    fn forward<'py>(
        &self,
        py: Python<'py>,
        positions: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<ForwardOutput<'py>> {
        let view = positions.as_array();
        let (batch, dof) = (view.shape()[0], view.shape()[1]);
        let names = self.kinematics.joint_names().to_vec();
        if dof != names.len() {
            return Err(value_error(
                "RobotSegmenter",
                format!(
                    "joint positions must have {} joints, got {dof}",
                    names.len()
                ),
            ));
        }
        if batch == 0 {
            return Err(value_error(
                "RobotSegmenter",
                "joint positions must have a non-zero batch size",
            ));
        }
        let values = perception_values_2d(&positions, "RobotSegmenter")?;
        let tensor = Tensor::new(&[batch, dof], values)
            .map_err(|error| value_error("RobotSegmenter", error))?;
        let state = JointState::from_position(tensor, Some(names))
            .map_err(|error| value_error("RobotSegmenter", error))?;
        let result = self
            .kinematics
            .forward(&state)
            .map_err(|error| value_error("RobotSegmenter", error))?;
        let spheres = squeeze_horizon_rows(
            result.robot_spheres().data(),
            result.robot_spheres().shape(),
            4,
        );
        let link_poses = result.link_poses();
        let positions = squeeze_horizon_rows(
            link_poses.position().data(),
            link_poses.position().shape(),
            3,
        );
        let quaternions = squeeze_horizon_rows(
            link_poses.quaternion().data(),
            link_poses.quaternion().shape(),
            4,
        );
        Ok((
            PyArray3::from_vec3(py, &spheres)?,
            PyArray3::from_vec3(py, &positions)?,
            PyArray3::from_vec3(py, &quaternions)?,
        ))
    }

    /// Load the configured mesh links as `(link_name, vertices [V, 3], faces [F, 3])`.
    fn link_meshes<'py>(&self, py: Python<'py>) -> PyResult<LinkMeshArrays<'py>> {
        let mut meshes = Vec::with_capacity(self.mesh_link_names.len());
        for name in &self.mesh_link_names {
            let (vertices, faces) = self.link_mesh_rows(name)?;
            let vertex_array = if vertices.is_empty() {
                PyArray2::<f32>::zeros(py, [0, 3], false)
            } else {
                PyArray2::from_vec2(py, &vertices)?
            };
            let face_array = if faces.is_empty() {
                PyArray2::<i32>::zeros(py, [0, 3], false)
            } else {
                PyArray2::from_vec2(py, &faces)?
            };
            meshes.push((name.clone(), vertex_array, face_array));
        }
        Ok(meshes)
    }
}

/// Robot mesh vertices/faces updated in place from link poses.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct PerceptionRobotMesh {
    vertices: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
    link_ranges: Vec<(usize, usize)>,
    link_local: Vec<[f32; 3]>,
    dof: usize,
}

fn rotate_point(quaternion: [f32; 4], point: [f32; 3]) -> [f32; 3] {
    let [w, x, y, z] = quaternion;
    let uv = [
        y * point[2] - z * point[1],
        z * point[0] - x * point[2],
        x * point[1] - y * point[0],
    ];
    let uuv = [
        y * uv[2] - z * uv[1],
        z * uv[0] - x * uv[2],
        x * uv[1] - y * uv[0],
    ];
    [
        point[0] + 2.0 * (w * uv[0] + uuv[0]),
        point[1] + 2.0 * (w * uv[1] + uuv[1]),
        point[2] + 2.0 * (w * uv[2] + uuv[2]),
    ]
}

fn subtri(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn closest_point_on_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let ab = subtri(b, a);
    let ac = subtri(c, a);
    let ap = subtri(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = subtri(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [a[0] + ab[0] * v, a[1] + ab[1] * v, a[2] + ab[2] * v];
    }
    let cp = subtri(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [a[0] + ac[0] * w, a[1] + ac[1] * w, a[2] + ac[2] * w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = (d4 - d3) / denom;
        let bc = subtri(c, b);
        return [b[0] + bc[0] * w, b[1] + bc[1] * w, b[2] + bc[2] * w];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ]
}

fn unit_triangle_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> [f32; 3] {
    let normal = cross(subtri(b, a), subtri(c, a));
    let length = dot(normal, normal).sqrt();
    if length > 1e-12 {
        [normal[0] / length, normal[1] / length, normal[2] / length]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[pymethods]
impl PerceptionRobotMesh {
    #[new]
    #[pyo3(signature = (vertices, faces, link_ranges=None, link_local=None, dof=0))]
    fn new(
        vertices: PyReadonlyArray2<'_, f32>,
        faces: PyReadonlyArray2<'_, i32>,
        link_ranges: Option<Vec<(usize, usize)>>,
        link_local: Option<PyReadonlyArray2<'_, f32>>,
        dof: usize,
    ) -> PyResult<Self> {
        let vertex_view = vertices.as_array();
        if vertex_view.shape()[1] != 3 {
            return Err(value_error(
                "RobotMesh",
                format!(
                    "vertices must have shape (V, 3), got ({}, {})",
                    vertex_view.shape()[0],
                    vertex_view.shape()[1]
                ),
            ));
        }
        let mut vertex_values = Vec::with_capacity(vertex_view.shape()[0]);
        for row in vertex_view.rows() {
            let point = [row[0], row[1], row[2]];
            if point.iter().any(|value| !value.is_finite()) {
                return Err(value_error(
                    "RobotMesh",
                    "vertices must contain only finite values",
                ));
            }
            vertex_values.push(point);
        }
        let face_view = faces.as_array();
        if face_view.shape()[1] != 3 {
            return Err(value_error(
                "RobotMesh",
                format!(
                    "faces must have shape (F, 3), got ({}, {})",
                    face_view.shape()[0],
                    face_view.shape()[1]
                ),
            ));
        }
        let mut face_values = Vec::with_capacity(face_view.shape()[0]);
        for row in face_view.rows() {
            let mut triangle = [0_u32; 3];
            for (slot, &index) in row.iter().enumerate() {
                if index < 0 || index as usize >= vertex_values.len() {
                    return Err(value_error(
                        "RobotMesh",
                        format!(
                            "face index {index} is outside the vertex range 0..{}",
                            vertex_values.len()
                        ),
                    ));
                }
                triangle[slot] = index as u32;
            }
            face_values.push(triangle);
        }
        let link_ranges = link_ranges.unwrap_or_default();
        for &(start, end) in &link_ranges {
            if start > end || end > vertex_values.len() {
                return Err(value_error(
                    "RobotMesh",
                    format!(
                        "link vertex range ({start}, {end}) is outside the vertex count {}",
                        vertex_values.len()
                    ),
                ));
            }
        }
        let link_local = match link_local {
            Some(local) => {
                let local_view = local.as_array();
                if local_view.shape() != vertex_view.shape() {
                    return Err(value_error(
                        "RobotMesh",
                        format!(
                            "link_local must have shape ({}, 3), got ({}, {})",
                            vertex_values.len(),
                            local_view.shape()[0],
                            local_view.shape()[1]
                        ),
                    ));
                }
                let mut points = Vec::with_capacity(vertex_values.len());
                for row in local_view.rows() {
                    let point = [row[0], row[1], row[2]];
                    if point.iter().any(|value| !value.is_finite()) {
                        return Err(value_error(
                            "RobotMesh",
                            "link_local must contain only finite values",
                        ));
                    }
                    points.push(point);
                }
                points
            }
            None => vertex_values.clone(),
        };
        Ok(Self {
            vertices: vertex_values,
            faces: face_values,
            link_ranges,
            link_local,
            dof,
        })
    }

    fn vertices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        if self.vertices.is_empty() {
            return Ok(PyArray2::<f32>::zeros(py, [0, 3], false));
        }
        Ok(PyArray2::from_vec2(py, &rows_of_vertices(&self.vertices))?)
    }

    fn faces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        if self.faces.is_empty() {
            return Ok(PyArray2::<i32>::zeros(py, [0, 3], false));
        }
        let rows: Vec<Vec<i32>> = self
            .faces
            .iter()
            .map(|face| face.iter().map(|&index| index as i32).collect())
            .collect();
        Ok(PyArray2::from_vec2(py, &rows)?)
    }

    fn n_vertices(&self) -> usize {
        self.vertices.len()
    }

    fn n_faces(&self) -> usize {
        self.faces.len()
    }

    fn dof(&self) -> usize {
        self.dof
    }

    /// Rewrite world vertices from per-link poses `positions [L, 3]`,
    /// `quaternions [L, 4] (wxyz)`.
    fn update_from_link_poses(
        &mut self,
        positions: PyReadonlyArray2<'_, f32>,
        quaternions: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<()> {
        let position_view = positions.as_array();
        let quaternion_view = quaternions.as_array();
        let links = self.link_ranges.len();
        if position_view.shape() != [links, 3] || quaternion_view.shape() != [links, 4] {
            return Err(value_error(
                "RobotMesh.update",
                format!(
                    "link poses must have shapes ({links}, 3) and ({links}, 4), got ({}, {}) and ({}, {})",
                    position_view.shape()[0],
                    position_view.shape()[1],
                    quaternion_view.shape()[0],
                    quaternion_view.shape()[1]
                ),
            ));
        }
        for link in 0..links {
            let translation = [
                position_view[[link, 0]],
                position_view[[link, 1]],
                position_view[[link, 2]],
            ];
            let mut quaternion = [
                quaternion_view[[link, 0]],
                quaternion_view[[link, 1]],
                quaternion_view[[link, 2]],
                quaternion_view[[link, 3]],
            ];
            if translation.iter().any(|value| !value.is_finite())
                || quaternion.iter().any(|value| !value.is_finite())
            {
                return Err(value_error(
                    "RobotMesh.update",
                    "link poses must contain only finite values",
                ));
            }
            let norm = quaternion
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            if norm <= 1e-12 {
                return Err(value_error(
                    "RobotMesh.update",
                    "link pose quaternion must have non-zero length",
                ));
            }
            for value in &mut quaternion {
                *value /= norm;
            }
            let (start, end) = self.link_ranges[link];
            for index in start..end {
                let rotated = rotate_point(quaternion, self.link_local[index]);
                self.vertices[index] = [
                    rotated[0] + translation[0],
                    rotated[1] + translation[1],
                    rotated[2] + translation[2],
                ];
            }
        }
        Ok(())
    }

    /// Deterministic area-weighted surface samples and unit normals.
    fn sample_surface_points<'py>(
        &self,
        py: Python<'py>,
        count: usize,
        seed: u64,
    ) -> PyResult<SampleOutput<'py>> {
        if count == 0 {
            return Ok((
                PyArray2::<f32>::zeros(py, [0, 3], false),
                PyArray2::<f32>::zeros(py, [0, 3], false),
            ));
        }
        if self.faces.is_empty() {
            return Err(value_error(
                "RobotMesh.sample_surface_points",
                "mesh has no faces to sample",
            ));
        }
        let triangles: Vec<[usize; 3]> = self
            .faces
            .iter()
            .map(|face| [face[0] as usize, face[1] as usize, face[2] as usize])
            .collect();
        let mesh = MeshTriangles::new(self.vertices.clone(), triangles)
            .map_err(|error| value_error("RobotMesh.sample_surface_points", error))?;
        let object = RigidObject::new("robot_mesh", mesh, MeshPose::IDENTITY);
        let points = object.sample_surface_points(count, seed);
        let normals: Vec<[f32; 3]> = points
            .iter()
            .map(|point| {
                let mut best_distance = f32::INFINITY;
                let mut best_normal = [0.0_f32, 0.0, 1.0];
                for face in &self.faces {
                    let a = self.vertices[face[0] as usize];
                    let b = self.vertices[face[1] as usize];
                    let c = self.vertices[face[2] as usize];
                    let closest = closest_point_on_triangle(*point, a, b, c);
                    let delta = subtri(*point, closest);
                    let distance = dot(delta, delta);
                    if distance < best_distance {
                        best_distance = distance;
                        best_normal = unit_triangle_normal(a, b, c);
                    }
                }
                best_normal
            })
            .collect();
        Ok((
            PyArray2::from_vec2(py, &rows_of_vertices(&points))?,
            PyArray2::from_vec2(py, &rows_of_vertices(&normals))?,
        ))
    }
}

/// Evaluate one `SemanticFilter` over `(N, D)` feature rows.
///
/// Uses the `curobo-perception` `BlockFeatureField` + `SemanticMasks` path with
/// one block and one node per row, so the cosine threshold, argmax criterion,
/// and `only`/`exclude` mode match the Rust mapper exactly.
#[pyfunction]
#[pyo3(signature = (target, features, mode, min_similarity=None, require_argmax=false))]
pub(crate) fn semantic_filter_select<'py>(
    py: Python<'py>,
    target: PyReadonlyArray1<'_, f32>,
    features: PyReadonlyArray2<'_, f32>,
    mode: &str,
    min_similarity: Option<f32>,
    require_argmax: bool,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let target_values: Vec<f32> = target.as_array().iter().copied().collect();
    if target_values.is_empty() || target_values.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            "SemanticFilter",
            "target must contain only finite values and be non-empty",
        ));
    }
    let mode = match mode {
        "only" => SemanticMode::Only,
        "exclude" => SemanticMode::Exclude,
        other => {
            return Err(value_error(
                "SemanticFilter",
                format!("mode must be 'only' or 'exclude', got {other:?}"),
            ));
        }
    };
    let view = features.as_array();
    let (rows, feature_dim) = (view.shape()[0], view.shape()[1]);
    if feature_dim != target_values.len() {
        return Err(value_error(
            "SemanticFilter",
            format!(
                "features must have {} columns to match target, got {feature_dim}",
                target_values.len()
            ),
        ));
    }
    if view.iter().any(|value| !value.is_finite()) {
        return Err(value_error(
            "SemanticFilter",
            "features must contain only finite values",
        ));
    }
    if rows == 0 {
        return Ok(PyArray1::from_vec(py, Vec::<bool>::new()));
    }
    let mut config = StorageConfig::new([1, 1, 1]);
    config.block_size = 1;
    config.max_blocks = 1;
    config.hash_load_factor = 0.5;
    let mut storage =
        BlockSparseStorage::new(config).map_err(|error| value_error("SemanticFilter", error))?;
    storage
        .allocate_block([0, 0, 0])
        .map_err(|error| value_error("SemanticFilter", error))?;
    let mut field = BlockFeatureField::new(&config, 1, feature_dim)
        .map_err(|error| value_error("SemanticFilter", error))?;
    let mut masks = SemanticMasks::new(&field);
    let filter = CoreSemanticFilter {
        target: &target_values,
        mode,
        min_similarity,
        require_argmax,
    };
    let mut selected = Vec::with_capacity(rows);
    for row in view.rows() {
        field.clear_block(0);
        let row_values: Vec<f32> = row.iter().copied().collect();
        field
            .accumulate_node(0, 0, &row_values, 1.0)
            .map_err(|error| value_error("SemanticFilter", error))?;
        masks
            .prepare(&filter, &field, &storage)
            .map_err(|error| value_error("SemanticFilter", error))?;
        selected.push(masks.keeps_node(0, 0));
    }
    Ok(PyArray1::from_vec(py, selected))
}
