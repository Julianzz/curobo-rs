// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for forward kinematics and locked-joint state updates.
//!
//! [`NativeKinematics`] wraps [`curobo_kinematics::Kinematics`] behind the
//! reusable native handle, so forward-kinematics calls release the GIL and
//! return contiguous float32 numpy arrays. Locked-joint updates rebuild a
//! scratch model from the submitted robot configuration, then copy only the
//! folded transforms and locked values into the live model, keeping the
//! kinematics pass and its tensor layout unchanged.

use std::path::Path;

use curobo_kinematics::{Kinematics, KinematicsState};
use curobo_model::{ConfigError, KinematicsModel, ModelError, RobotCfg, UrdfModel};
use curobo_types::{JointState, Tensor, TypeError};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{PyArray, PyReadonlyArrayDyn};
use pyo3::exceptions::PyFileNotFoundError;
use pyo3::prelude::*;

use crate::error::value_error;
use crate::handle::NativeHandle;

type PyArrayObject = Py<PyAny>;

fn model_error(context: &str, error: ModelError) -> PyErr {
    match error {
        ModelError::Config(ConfigError::Io { path, message }) => PyFileNotFoundError::new_err(
            format!("curobo_py: {context}: failed to read {path}: {message}"),
        ),
        other => value_error(context, other),
    }
}

fn build_model(config_json: &str) -> Result<KinematicsModel, ModelError> {
    let cfg = RobotCfg::parse(config_json, "<curobo_py.kinematics>")?;
    let urdf_path = cfg
        .kinematics
        .urdf_path
        .as_deref()
        .ok_or(ModelError::MissingUrdfPath)?;
    let urdf = UrdfModel::from_file(Path::new(urdf_path))?;
    KinematicsModel::from_config(&cfg.kinematics, &urdf)
}

fn f32_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<f32>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("kinematics output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

fn i32_array_dyn(py: Python<'_>, shape: &[usize], values: Vec<i32>) -> PyResult<PyArrayObject> {
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| value_error("kinematics output", error))?;
    Ok(PyArray::from_owned_array(py, array).into_any().unbind())
}

/// Numpy payload returned by one forward-kinematics call.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct KinematicsOutput {
    #[pyo3(get)]
    tool_frames: Vec<String>,
    #[pyo3(get)]
    tool_position: PyArrayObject,
    #[pyo3(get)]
    tool_quaternion: PyArrayObject,
    #[pyo3(get)]
    tool_jacobians: PyArrayObject,
    #[pyo3(get)]
    robot_spheres: PyArrayObject,
    #[pyo3(get)]
    batch_size: usize,
    #[pyo3(get)]
    horizon: usize,
}

/// Native forward-kinematics pass with in-place locked-joint updates.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeKinematics {
    handle: NativeHandle<Kinematics>,
}

impl NativeKinematics {
    fn read<T: Send>(
        &self,
        py: Python<'_>,
        context: &str,
        f: impl FnOnce(&Kinematics) -> T + Send,
    ) -> PyResult<T> {
        self.handle.with(py, context, |kinematics| f(kinematics))
    }
}

#[pymethods]
impl NativeKinematics {
    #[new]
    fn new(config_json: &str) -> PyResult<Self> {
        let model = build_model(config_json).map_err(|error| model_error("Kinematics", error))?;
        Ok(Self {
            handle: NativeHandle::new(Kinematics::new(model)),
        })
    }

    /// Evaluate forward kinematics for a `[D]`, `[B, D]`, or `[B, H, D]` grid.
    fn compute_kinematics<'py>(
        &self,
        py: Python<'py>,
        position: PyReadonlyArrayDyn<'py, f32>,
        joint_names: Option<Vec<String>>,
    ) -> PyResult<KinematicsOutput> {
        let view = position.as_array();
        let shape = view.shape().to_vec();
        let values: Vec<f32> = view.iter().copied().collect();
        let outcome = self.handle.with(
            py,
            "kinematics compute_kinematics",
            move |kinematics| -> Result<KinematicsState, TypeError> {
                let tensor = Tensor::new(&shape, values)?;
                let state = JointState::from_position(tensor, joint_names)?;
                kinematics.forward(&state)
            },
        )?;
        let state = outcome.map_err(|error| value_error("compute_kinematics", error))?;
        let tool_poses = state.tool_poses();
        let tool_position = f32_array_dyn(
            py,
            tool_poses.position().shape(),
            tool_poses.position().data().to_vec(),
        )?;
        let tool_quaternion = f32_array_dyn(
            py,
            tool_poses.quaternion().shape(),
            tool_poses.quaternion().data().to_vec(),
        )?;
        let tool_jacobians = f32_array_dyn(
            py,
            state.tool_jacobians().shape(),
            state.tool_jacobians().data().to_vec(),
        )?;
        let robot_spheres = f32_array_dyn(
            py,
            state.robot_spheres().shape(),
            state.robot_spheres().data().to_vec(),
        )?;
        Ok(KinematicsOutput {
            tool_frames: tool_poses.tool_frames().to_vec(),
            tool_position,
            tool_quaternion,
            tool_jacobians,
            robot_spheres,
            batch_size: state.batch_size(),
            horizon: state.horizon(),
        })
    }

    /// Update already-locked joint values in place from a fresh robot config.
    fn update_locked_config(&self, py: Python<'_>, config_json: String) -> PyResult<()> {
        let outcome = self.handle.with(
            py,
            "kinematics update_locked_config",
            move |kinematics| -> Result<(), TypeError> {
                let fresh = build_model(&config_json)
                    .map_err(|error| TypeError::value("robot config", error.to_string()))?;
                kinematics
                    .update_locked_joints(&fresh)
                    .map_err(|error| TypeError::value("kinematics update", error.to_string()))
            },
        )?;
        outcome.map_err(|error| value_error("update_kinematics_config", error))
    }

    #[getter]
    fn tool_frames(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.read(py, "kinematics tool_frames", |kinematics| {
            kinematics.tool_frames().to_vec()
        })
    }

    #[getter]
    fn joint_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.read(py, "kinematics joint_names", |kinematics| {
            kinematics.joint_names().to_vec()
        })
    }

    #[getter]
    fn non_fixed_joint_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.read(py, "kinematics non_fixed_joint_names", |kinematics| {
            kinematics.model().non_fixed_joint_names().to_vec()
        })
    }

    #[getter]
    fn base_link(&self, py: Python<'_>) -> PyResult<String> {
        self.read(py, "kinematics base_link", |kinematics| {
            kinematics.model().base_link().to_owned()
        })
    }

    #[getter]
    fn dof(&self, py: Python<'_>) -> PyResult<usize> {
        self.read(py, "kinematics dof", |kinematics| kinematics.dof())
    }

    #[getter]
    fn num_links(&self, py: Python<'_>) -> PyResult<usize> {
        self.read(py, "kinematics num_links", |kinematics| {
            kinematics.num_links()
        })
    }

    #[getter]
    fn num_spheres(&self, py: Python<'_>) -> PyResult<usize> {
        self.read(py, "kinematics num_spheres", |kinematics| {
            kinematics.num_spheres()
        })
    }

    #[getter]
    fn link_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.read(py, "kinematics link_names", |kinematics| {
            kinematics
                .model()
                .links()
                .iter()
                .map(|link| link.name.clone())
                .collect()
        })
    }

    #[getter]
    fn locked_joint_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.read(py, "kinematics locked_joint_names", |kinematics| {
            kinematics
                .model()
                .locked_joints()
                .iter()
                .map(|joint| joint.name.clone())
                .collect()
        })
    }

    #[getter]
    fn locked_joint_values(&self, py: Python<'_>) -> PyResult<Vec<f32>> {
        self.read(py, "kinematics locked_joint_values", |kinematics| {
            kinematics
                .model()
                .locked_joints()
                .iter()
                .map(|joint| joint.value)
                .collect()
        })
    }

    #[getter]
    fn mimic_joints(&self, py: Python<'_>) -> PyResult<Vec<(String, String, [f32; 2])>> {
        self.read(py, "kinematics mimic_joints", |kinematics| {
            kinematics
                .model()
                .mimic_joints()
                .iter()
                .map(|joint| {
                    (
                        joint.driving_joint.clone(),
                        joint.joint_name.clone(),
                        joint.offset,
                    )
                })
                .collect()
        })
    }

    #[getter]
    fn model_spheres(&self, py: Python<'_>) -> PyResult<PyArrayObject> {
        let values = self.read(py, "kinematics model_spheres", |kinematics| {
            let mut values = Vec::with_capacity(kinematics.num_spheres() * 4);
            for sphere in kinematics.model().spheres() {
                values.extend_from_slice(&sphere.center);
                values.push(sphere.radius);
            }
            values
        })?;
        let count = self.read(py, "kinematics model_spheres", |kinematics| {
            kinematics.num_spheres()
        })?;
        f32_array_dyn(py, &[count, 4], values)
    }

    #[getter]
    fn self_collision_padding(&self, py: Python<'_>) -> PyResult<PyArrayObject> {
        let values = self.read(py, "kinematics self_collision_padding", |kinematics| {
            kinematics
                .model()
                .spheres()
                .iter()
                .map(|sphere| sphere.self_collision_padding)
                .collect::<Vec<f32>>()
        })?;
        let count = values.len();
        f32_array_dyn(py, &[count], values)
    }

    #[getter]
    fn self_collision_pairs(&self, py: Python<'_>) -> PyResult<PyArrayObject> {
        let pairs = self.read(py, "kinematics self_collision_pairs", |kinematics| {
            kinematics.model().self_collision_pairs().to_vec()
        })?;
        let mut values = Vec::with_capacity(pairs.len() * 2);
        for pair in pairs {
            values.push(pair[0] as i32);
            values.push(pair[1] as i32);
        }
        let count = values.len() / 2;
        i32_array_dyn(py, &[count, 2], values)
    }

    /// Pose of one link from its parent joint, or of every link in tree order.
    #[pyo3(signature = (link_name=None))]
    fn link_transforms(
        &self,
        py: Python<'_>,
        link_name: Option<String>,
    ) -> PyResult<(PyArrayObject, PyArrayObject)> {
        let outcome = self.handle.with(
            py,
            "kinematics link_transforms",
            move |kinematics| -> Result<(usize, Vec<f32>, Vec<f32>), TypeError> {
                let model = kinematics.model();
                let transforms = match &link_name {
                    Some(name) => {
                        let index = model.link_index(name).ok_or_else(|| {
                            TypeError::value("link name", format!("unknown link `{name}`"))
                        })?;
                        vec![model.links()[index].transform]
                    }
                    None => model.links().iter().map(|link| link.transform).collect(),
                };
                let rows = transforms.len();
                let mut position = Vec::with_capacity(rows * 3);
                let mut quaternion = Vec::with_capacity(rows * 4);
                for transform in &transforms {
                    position.extend_from_slice(&transform.translation().to_array());
                    quaternion.extend_from_slice(&transform.quaternion()?.to_array());
                }
                Ok((rows, position, quaternion))
            },
        )?;
        let (rows, position, quaternion) =
            outcome.map_err(|error| value_error("link_transforms", error))?;
        let position = f32_array_dyn(py, &[rows, 3], position)?;
        let quaternion = f32_array_dyn(py, &[rows, 4], quaternion)?;
        Ok((position, quaternion))
    }
}
