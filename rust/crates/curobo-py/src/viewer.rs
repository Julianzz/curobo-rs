// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the viewer data contract and USDA serialization.
//!
//! Maps `curobo-viewer`'s [`curobo_viewer::ViewerScene`] builder and
//! [`curobo_viewer::UsdWriter`] to native classes. The writer emits USDA text
//! and never requires `usd-core`; the Python facade exposes the cuRobo
//! usd-core-only stage/animation methods as explicit `NotImplementedError`
//! stubs.

use std::path::PathBuf;

use curobo_viewer::{
    SceneObject as CoreSceneObject, UsdWriter as CoreUsdWriter, ViewerError,
    ViewerPose as CoreViewerPose, ViewerScene as CoreViewerScene,
    ViewerSceneBuilder as CoreViewerSceneBuilder, parse_usda as core_parse_usda,
};
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn viewer_error(context: &str, error: ViewerError) -> PyErr {
    let detail = format!("curobo_py: {context}: {error}");
    match error {
        ViewerError::MissingMesh { .. } => PyFileNotFoundError::new_err(detail),
        ViewerError::Io { .. } => PyOSError::new_err(detail),
        ViewerError::Parse { .. } | ViewerError::EmptyRobotName | ViewerError::Invalid { .. } => {
            PyValueError::new_err(detail)
        }
    }
}

fn value_error(context: &str, detail: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("curobo_py: {context}: {detail}"))
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value.get_type().name().map_or_else(
        |_| "unknown".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn extract_f32_values(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<f32>> {
    if let Ok(values) = value.extract::<Vec<f32>>() {
        return Ok(values);
    }
    let tolist = value.getattr("tolist").map_err(|_| {
        value_error(
            context,
            format!("expected a sequence of floats, got {}", type_name(value)),
        )
    })?;
    let list = tolist
        .call0()
        .map_err(|error| value_error(context, format!("expected a numeric sequence: {error}")))?;
    list.extract::<Vec<f32>>()
        .map_err(|error| value_error(context, format!("expected a numeric sequence: {error}")))
}

fn pose_from_values(values: &[f32], context: &str) -> PyResult<CoreViewerPose> {
    if values.len() != 7 {
        return Err(value_error(
            context,
            format!(
                "expected [x, y, z, qw, qx, qy, qz] with 7 floats, got {} values",
                values.len()
            ),
        ));
    }
    CoreViewerPose::new(
        [values[0], values[1], values[2]],
        [values[3], values[4], values[5], values[6]],
    )
    .map_err(|error| viewer_error(context, error))
}

fn pose_values(pose: &CoreViewerPose) -> [f32; 7] {
    [
        pose.position[0],
        pose.position[1],
        pose.position[2],
        pose.quaternion[0],
        pose.quaternion[1],
        pose.quaternion[2],
        pose.quaternion[3],
    ]
}

fn parse_pose(value: &Bound<'_, PyAny>, context: &str) -> PyResult<CoreViewerPose> {
    if let Ok(pose) = value.extract::<PyRef<'_, ViewerPose>>() {
        return CoreViewerPose::new(pose.position, pose.quaternion)
            .map_err(|error| viewer_error(context, error));
    }
    let values = extract_f32_values(value, context)?;
    pose_from_values(&values, context)
}

fn parse_vec3(value: &Bound<'_, PyAny>, context: &str) -> PyResult<[f32; 3]> {
    let values = extract_f32_values(value, context)?;
    if values.len() != 3 {
        return Err(value_error(
            context,
            format!(
                "expected [x, y, z] with 3 floats, got {} values",
                values.len()
            ),
        ));
    }
    Ok([values[0], values[1], values[2]])
}

/// Rigid transform with `[x, y, z]` position and normalized `wxyz` quaternion.
#[pyclass(module = "curobo_py._native", frozen)]
#[derive(Clone, Copy)]
pub(crate) struct ViewerPose {
    position: [f32; 3],
    quaternion: [f32; 4],
}

#[pymethods]
impl ViewerPose {
    #[new]
    fn new(position: &Bound<'_, PyAny>, quaternion: &Bound<'_, PyAny>) -> PyResult<Self> {
        let position = parse_vec3(position, "ViewerPose.position")?;
        let quaternion = extract_f32_values(quaternion, "ViewerPose.quaternion")?;
        if quaternion.len() != 4 {
            return Err(value_error(
                "ViewerPose.quaternion",
                format!(
                    "expected [w, x, y, z] with 4 floats, got {} values",
                    quaternion.len()
                ),
            ));
        }
        let pose = CoreViewerPose::new(
            position,
            [quaternion[0], quaternion[1], quaternion[2], quaternion[3]],
        )
        .map_err(|error| viewer_error("ViewerPose", error))?;
        Ok(Self {
            position: pose.position,
            quaternion: pose.quaternion,
        })
    }

    #[getter]
    fn position(&self) -> Vec<f32> {
        self.position.to_vec()
    }

    #[getter]
    fn quaternion(&self) -> Vec<f32> {
        self.quaternion.to_vec()
    }

    fn as_list(&self) -> Vec<f32> {
        pose_values(&CoreViewerPose {
            position: self.position,
            quaternion: self.quaternion,
        })
        .to_vec()
    }
}

enum BuilderState {
    Ready(CoreViewerSceneBuilder),
    Spent,
}

/// Builder collecting robot links, spheres, trajectory frames, and obstacles.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct ViewerSceneBuilder {
    state: BuilderState,
}

impl ViewerSceneBuilder {
    fn from_robot_name(robot_name: &str) -> PyResult<Self> {
        let builder = CoreViewerScene::builder(robot_name)
            .map_err(|error| viewer_error("ViewerScene.builder", error))?;
        Ok(Self {
            state: BuilderState::Ready(builder),
        })
    }

    fn apply<F>(&mut self, context: &str, update: F) -> PyResult<()>
    where
        F: FnOnce(CoreViewerSceneBuilder) -> Result<CoreViewerSceneBuilder, ViewerError>,
    {
        let builder = match std::mem::replace(&mut self.state, BuilderState::Spent) {
            BuilderState::Ready(builder) => builder,
            BuilderState::Spent => {
                return Err(value_error(
                    "ViewerSceneBuilder",
                    "builder is no longer usable after build() or a failed call; create a new builder",
                ));
            }
        };
        match update(builder) {
            Ok(next) => {
                self.state = BuilderState::Ready(next);
                Ok(())
            }
            Err(error) => Err(viewer_error(context, error)),
        }
    }
}

#[pymethods]
impl ViewerSceneBuilder {
    #[new]
    fn new(robot_name: &str) -> PyResult<Self> {
        Self::from_robot_name(robot_name)
    }

    fn link(&mut self, name: String, mesh_path: PathBuf, pose: &Bound<'_, PyAny>) -> PyResult<()> {
        let pose = parse_pose(pose, "link.pose")?;
        self.apply("link", move |builder| builder.link(name, mesh_path, pose))
    }

    fn sphere(&mut self, name: String, radius: f32, pose: &Bound<'_, PyAny>) -> PyResult<()> {
        let pose = parse_pose(pose, "sphere.pose")?;
        self.apply("sphere", move |builder| builder.sphere(name, radius, pose))
    }

    fn trajectory_frame(
        &mut self,
        trajectory: String,
        time_s: f32,
        pose: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let pose = parse_pose(pose, "trajectory_frame.pose")?;
        self.apply("trajectory_frame", move |builder| {
            builder.trajectory_frame(trajectory, time_s, pose)
        })
    }

    fn cuboid(
        &mut self,
        name: String,
        dims: &Bound<'_, PyAny>,
        pose: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let dims = parse_vec3(dims, "scene_object.dims")?;
        let pose = parse_pose(pose, "scene_object.pose")?;
        self.apply("cuboid", move |builder| builder.cuboid(name, dims, pose))
    }

    fn scene_sphere(&mut self, name: String, radius: f32, pose: &Bound<'_, PyAny>) -> PyResult<()> {
        let pose = parse_pose(pose, "scene_object.pose")?;
        self.apply("scene_sphere", move |builder| {
            builder.scene_sphere(name, radius, pose)
        })
    }

    fn scene_mesh(
        &mut self,
        name: String,
        mesh_path: PathBuf,
        pose: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let pose = parse_pose(pose, "scene_object.pose")?;
        self.apply("scene_mesh", move |builder| {
            builder.scene_mesh(name, mesh_path, pose)
        })
    }

    fn build(&mut self) -> PyResult<ViewerScene> {
        match std::mem::replace(&mut self.state, BuilderState::Spent) {
            BuilderState::Ready(builder) => Ok(ViewerScene {
                inner: builder.build(),
            }),
            BuilderState::Spent => Err(value_error(
                "ViewerSceneBuilder",
                "builder is no longer usable after build() or a failed call; create a new builder",
            )),
        }
    }
}

/// Ordered viewer scene data shared by USDA serialization and parsing.
#[pyclass(module = "curobo_py._native", frozen)]
#[derive(Clone)]
pub(crate) struct ViewerScene {
    inner: CoreViewerScene,
}

#[pymethods]
impl ViewerScene {
    #[staticmethod]
    fn builder(robot_name: &str) -> PyResult<ViewerSceneBuilder> {
        ViewerSceneBuilder::from_robot_name(robot_name)
    }

    #[getter]
    fn robot_name(&self) -> String {
        self.inner.robot_name().to_owned()
    }

    #[getter]
    fn links<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = PyList::empty(py);
        for link in self.inner.links() {
            let entry = PyDict::new(py);
            entry.set_item("name", link.name.clone())?;
            entry.set_item("mesh_path", link.mesh_path.to_string_lossy().into_owned())?;
            entry.set_item("pose", PyList::new(py, pose_values(&link.pose))?)?;
            items.append(entry)?;
        }
        Ok(items)
    }

    #[getter]
    fn spheres<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = PyList::empty(py);
        for sphere in self.inner.spheres() {
            let entry = PyDict::new(py);
            entry.set_item("name", sphere.name.clone())?;
            entry.set_item("radius", sphere.radius)?;
            entry.set_item("pose", PyList::new(py, pose_values(&sphere.pose))?)?;
            items.append(entry)?;
        }
        Ok(items)
    }

    #[getter]
    fn trajectories<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = PyList::empty(py);
        for frame in self.inner.trajectories() {
            let entry = PyDict::new(py);
            entry.set_item("trajectory", frame.trajectory.clone())?;
            entry.set_item("time_s", frame.time_s)?;
            entry.set_item("pose", PyList::new(py, pose_values(&frame.pose))?)?;
            items.append(entry)?;
        }
        Ok(items)
    }

    #[getter]
    fn scene_objects<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = PyList::empty(py);
        for object in self.inner.scene_objects() {
            let entry = PyDict::new(py);
            entry.set_item("pose", PyList::new(py, pose_values(object.pose()))?)?;
            match object {
                CoreSceneObject::Cuboid { name, dims, .. } => {
                    entry.set_item("kind", "cuboid")?;
                    entry.set_item("name", name.clone())?;
                    entry.set_item("dims", PyList::new(py, *dims)?)?;
                }
                CoreSceneObject::Sphere { name, radius, .. } => {
                    entry.set_item("kind", "sphere")?;
                    entry.set_item("name", name.clone())?;
                    entry.set_item("radius", *radius)?;
                }
                CoreSceneObject::Mesh {
                    name, mesh_path, ..
                } => {
                    entry.set_item("kind", "mesh")?;
                    entry.set_item("name", name.clone())?;
                    entry.set_item("mesh_path", mesh_path.to_string_lossy().into_owned())?;
                }
            }
            items.append(entry)?;
        }
        Ok(items)
    }
}

/// Serializes viewer scenes to USDA text or files.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct UsdWriter {
    inner: CoreUsdWriter,
}

#[pymethods]
impl UsdWriter {
    #[new]
    fn new() -> Self {
        Self {
            inner: CoreUsdWriter::new(),
        }
    }

    fn to_usda(&self, scene: PyRef<'_, ViewerScene>) -> PyResult<String> {
        self.inner
            .to_usda(&scene.inner)
            .map_err(|error| viewer_error("UsdWriter.to_usda", error))
    }

    fn write_file(&self, scene: PyRef<'_, ViewerScene>, path: PathBuf) -> PyResult<()> {
        self.inner
            .write_file(&scene.inner, path)
            .map_err(|error| viewer_error("UsdWriter.write_file", error))
    }
}

/// Parse USDA text emitted by [`UsdWriter`] back into viewer scene data.
#[pyfunction]
pub(crate) fn parse_usda(text: &str) -> PyResult<ViewerScene> {
    core_parse_usda(text)
        .map(|inner| ViewerScene { inner })
        .map_err(|error| viewer_error("parse_usda", error))
}
