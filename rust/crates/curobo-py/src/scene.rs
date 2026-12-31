// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use curobo_collision::{
    Capsule, Cuboid, Cylinder, MeshObstacle, ObstacleHandle, ObstacleType, Scene as CollisionScene,
    SceneCapacity, Sphere, TriangleMesh, VoxelGrid,
};

/// Build a [`SceneCapacity`] from optional per-category counts.
///
/// A negative count keeps the supplied default for that category, so a Python
/// caller can name only the categories it cares about. Every accepted count is
/// a `usize`.
pub(crate) fn scene_capacity_from_counts(
    counts: [i64; 7],
    default: SceneCapacity,
) -> Result<SceneCapacity, String> {
    let labels = [
        "cuboid",
        "mesh",
        "capsule",
        "cylinder",
        "sphere",
        "voxel_grid",
        "voxels_per_grid",
    ];
    let mut capacity = default;
    for (value, label) in counts.iter().zip(labels) {
        if *value < 0 {
            continue;
        }
        let converted = usize::try_from(*value)
            .map_err(|_| format!("scene_capacity[{label}] is not a usize"))?;
        match label {
            "cuboid" => capacity.cuboid = converted,
            "mesh" => capacity.mesh = converted,
            "capsule" => capacity.capsule = converted,
            "cylinder" => capacity.cylinder = converted,
            "sphere" => capacity.sphere = converted,
            "voxel_grid" => capacity.voxel_grid = converted,
            "voxels_per_grid" => capacity.voxels_per_grid = converted,
            _ => unreachable!("the labels are fixed"),
        }
    }
    Ok(capacity)
}
use curobo_core::{Se3, Vec3};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyFileNotFoundError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use std::collections::HashMap;

use crate::error::{pose_to_se3, require_finite, runtime_error, scene_error, value_error};
use crate::handle::{NativeHandle, destroy_on_del, f32_array};

#[derive(Clone)]
struct CuboidSpec {
    name: String,
    pose: Se3,
    dimensions: [f32; 3],
}

#[derive(Clone)]
struct SphereSpec {
    name: String,
    pose: Se3,
    radius: f32,
}

#[pyclass(module = "curobo_py._native")]
pub(crate) struct Scene {
    cuboids: Vec<CuboidSpec>,
    spheres: Vec<SphereSpec>,
}

#[pymethods]
impl Scene {
    #[new]
    fn new() -> Self {
        Self {
            cuboids: Vec::new(),
            spheres: Vec::new(),
        }
    }

    fn add_cuboid(&mut self, name: &str, pose: [f32; 7], dimensions: [f32; 3]) -> PyResult<()> {
        require_finite("cuboid dimensions", &dimensions)?;
        let pose = pose_to_se3("cuboid pose", pose)?;
        self.cuboids.push(CuboidSpec {
            name: name.to_owned(),
            pose,
            dimensions,
        });
        Ok(())
    }

    fn add_sphere(&mut self, name: &str, pose: [f32; 7], radius: f32) -> PyResult<()> {
        require_finite("sphere radius", &[radius])?;
        let pose = pose_to_se3("sphere pose", pose)?;
        self.spheres.push(SphereSpec {
            name: name.to_owned(),
            pose,
            radius,
        });
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.cuboids.len() + self.spheres.len()
    }
}

impl Scene {
    pub(crate) fn build(&self) -> PyResult<CollisionScene> {
        let capacity = SceneCapacity {
            cuboid: self.cuboids.len().max(1),
            sphere: self.spheres.len().max(1),
            ..SceneCapacity::default()
        };
        let mut scene = CollisionScene::new(capacity);
        for spec in &self.cuboids {
            let cuboid = Cuboid::new(spec.name.clone(), spec.pose, spec.dimensions)
                .map_err(|error| value_error("cuboid obstacle", error))?;
            scene
                .add_cuboid(cuboid)
                .map_err(|error| value_error("add cuboid", error))?;
        }
        for spec in &self.spheres {
            let sphere = Sphere::new(spec.name.clone(), spec.pose, spec.radius)
                .map_err(|error| value_error("sphere obstacle", error))?;
            scene
                .add_sphere(sphere)
                .map_err(|error| value_error("add sphere", error))?;
        }
        Ok(scene)
    }
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value.get_type().name().map_or_else(
        |_| "unknown".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    )
}

fn extract_f32_values(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<f32>> {
    if let Ok(array) = value.extract::<PyReadonlyArray1<'_, f32>>() {
        return Ok(array.as_array().iter().copied().collect());
    }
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

fn extract_i64_values(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<i64>> {
    if let Ok(values) = value.extract::<Vec<i64>>() {
        return Ok(values);
    }
    let tolist = value.getattr("tolist").map_err(|_| {
        value_error(
            context,
            format!("expected a sequence of integers, got {}", type_name(value)),
        )
    })?;
    let list = tolist
        .call0()
        .map_err(|error| value_error(context, format!("expected an integer sequence: {error}")))?;
    list.extract::<Vec<i64>>()
        .map_err(|error| value_error(context, format!("expected an integer sequence: {error}")))
}

fn extract_f32_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec<f32>>> {
    if let Ok(array) = value.extract::<PyReadonlyArray2<'_, f32>>() {
        return Ok(array
            .as_array()
            .rows()
            .into_iter()
            .map(|row| row.iter().copied().collect())
            .collect());
    }
    if let Ok(rows) = value.extract::<Vec<Vec<f32>>>() {
        return Ok(rows);
    }
    let tolist = value.getattr("tolist").map_err(|_| {
        value_error(
            context,
            format!(
                "expected a two-dimensional float array, got {}",
                type_name(value)
            ),
        )
    })?;
    let list = tolist
        .call0()
        .map_err(|error| value_error(context, format!("expected a numeric array: {error}")))?;
    list.extract::<Vec<Vec<f32>>>()
        .map_err(|error| value_error(context, format!("expected a numeric array: {error}")))
}

fn extract_u32_rows(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec<u32>>> {
    if let Ok(array) = value.extract::<PyReadonlyArray2<'_, u32>>() {
        return Ok(array
            .as_array()
            .rows()
            .into_iter()
            .map(|row| row.iter().copied().collect())
            .collect());
    }
    if let Ok(rows) = value.extract::<Vec<Vec<u32>>>() {
        return Ok(rows);
    }
    let tolist = value.getattr("tolist").map_err(|_| {
        value_error(
            context,
            format!(
                "expected a two-dimensional integer array, got {}",
                type_name(value)
            ),
        )
    })?;
    let list = tolist
        .call0()
        .map_err(|error| value_error(context, format!("expected an integer array: {error}")))?;
    list.extract::<Vec<Vec<u32>>>()
        .map_err(|error| value_error(context, format!("expected an integer array: {error}")))
}

fn extract_pose(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Se3> {
    let values = extract_f32_values(value, context)?;
    if values.len() != 7 {
        return Err(value_error(
            context,
            format!(
                "expected [x, y, z, qw, qx, qy, qz] with 7 values, got {}",
                values.len()
            ),
        ));
    }
    pose_to_se3(
        context,
        [
            values[0], values[1], values[2], values[3], values[4], values[5], values[6],
        ],
    )
}

fn extract_vec3(value: &Bound<'_, PyAny>, context: &str) -> PyResult<[f32; 3]> {
    let values = extract_f32_values(value, context)?;
    if values.len() != 3 {
        return Err(value_error(
            context,
            format!("expected 3 values, got {}", values.len()),
        ));
    }
    Ok([values[0], values[1], values[2]])
}

fn extract_point(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec3> {
    let values = extract_vec3(value, context)?;
    Vec3::from_array(values).map_err(|error| value_error(context, error))
}

fn extract_vertices(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<Vec3>> {
    let rows = extract_f32_rows(value, context)?;
    let mut vertices = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        if row.len() != 3 {
            return Err(value_error(
                context,
                format!("vertex {index} must have 3 coordinates, got {}", row.len()),
            ));
        }
        vertices.push(
            Vec3::from_array([row[0], row[1], row[2]])
                .map_err(|error| value_error(context, format!("vertex {index}: {error}")))?,
        );
    }
    Ok(vertices)
}

fn extract_triangles(value: &Bound<'_, PyAny>, context: &str) -> PyResult<Vec<[u32; 3]>> {
    let rows = extract_u32_rows(value, context)?;
    let mut triangles = Vec::with_capacity(rows.len());
    for row in rows {
        if row.len() != 3 {
            return Err(value_error(
                context,
                format!("triangles must have 3 indices, got {}", row.len()),
            ));
        }
        triangles.push([row[0], row[1], row[2]]);
    }
    Ok(triangles)
}

fn kind_name(kind: ObstacleType) -> &'static str {
    match kind {
        ObstacleType::Cuboid => "cuboid",
        ObstacleType::Capsule => "capsule",
        ObstacleType::Cylinder => "cylinder",
        ObstacleType::Sphere => "sphere",
        ObstacleType::VoxelGrid => "voxel",
        ObstacleType::Mesh => "mesh",
    }
}

fn parse_kind(name: &str) -> PyResult<ObstacleType> {
    match name {
        "cuboid" => Ok(ObstacleType::Cuboid),
        "capsule" => Ok(ObstacleType::Capsule),
        "cylinder" => Ok(ObstacleType::Cylinder),
        "sphere" => Ok(ObstacleType::Sphere),
        "voxel" | "voxel_grid" => Ok(ObstacleType::VoxelGrid),
        "mesh" => Ok(ObstacleType::Mesh),
        other => Err(value_error(
            "obstacle kind",
            format!("unknown obstacle kind '{other}'"),
        )),
    }
}

fn mesh_error(context: &str, error: curobo_collision::MeshError) -> PyErr {
    match error {
        curobo_collision::MeshError::Io { .. } => {
            PyFileNotFoundError::new_err(format!("curobo_py: {context}: {error}"))
        }
        _ => value_error(context, error),
    }
}

struct SceneState {
    capacity: SceneCapacity,
    scene: CollisionScene,
    handles: HashMap<String, ObstacleHandle>,
    kinds: HashMap<String, ObstacleType>,
    order: Vec<String>,
    layers: HashMap<String, u32>,
    tokens: HashMap<u64, String>,
    token_by_name: HashMap<String, u64>,
    next_token: u64,
}

impl SceneState {
    fn new(capacity: SceneCapacity) -> Self {
        Self {
            capacity,
            scene: CollisionScene::new(capacity),
            handles: HashMap::new(),
            kinds: HashMap::new(),
            order: Vec::new(),
            layers: HashMap::new(),
            tokens: HashMap::new(),
            token_by_name: HashMap::new(),
            next_token: 1,
        }
    }

    fn name_is_available(&self, name: &str) -> PyResult<()> {
        if name.is_empty() {
            return Err(value_error(
                "obstacle name",
                "obstacle name must be a non-empty string",
            ));
        }
        if self.handles.contains_key(name) {
            return Err(value_error(
                "obstacle name",
                format!("obstacle '{name}' already exists in the scene"),
            ));
        }
        Ok(())
    }

    fn register(&mut self, name: String, handle: ObstacleHandle, kind: ObstacleType) -> u64 {
        let token = self.next_token;
        self.next_token += 1;
        self.handles.insert(name.clone(), handle);
        self.kinds.insert(name.clone(), kind);
        self.order.push(name.clone());
        self.layers.insert(name.clone(), 1);
        self.tokens.insert(token, name.clone());
        self.token_by_name.insert(name, token);
        token
    }

    fn lookup_handle(&self, context: &str, name: &str) -> PyResult<ObstacleHandle> {
        self.handles.get(name).copied().ok_or_else(|| {
            value_error(context, format!("obstacle '{name}' not found in the scene"))
        })
    }

    fn lookup_token(&self, context: &str, token: u64) -> PyResult<String> {
        self.tokens
            .get(&token)
            .cloned()
            .ok_or_else(|| runtime_error(context, format!("stale obstacle handle {token}")))
    }

    fn remove_name(&mut self, name: &str) -> PyResult<()> {
        let handle = self.lookup_handle("remove obstacle", name)?;
        self.scene
            .remove(handle)
            .map_err(|error| scene_error("remove obstacle", error))?;
        self.handles.remove(name);
        self.kinds.remove(name);
        self.layers.remove(name);
        self.order.retain(|entry| entry != name);
        if let Some(token) = self.token_by_name.remove(name) {
            self.tokens.remove(&token);
        }
        Ok(())
    }

    fn add_cuboid(&mut self, name: String, pose: Se3, dims: [f32; 3]) -> PyResult<u64> {
        self.name_is_available(&name)?;
        let cuboid = Cuboid::new(name.clone(), pose, dims)
            .map_err(|error| value_error("add cuboid", error))?;
        let handle = self
            .scene
            .add_cuboid(cuboid)
            .map_err(|error| value_error("add cuboid", error))?;
        Ok(self.register(name, handle, ObstacleType::Cuboid))
    }

    fn add_sphere(&mut self, name: String, pose: Se3, radius: f32) -> PyResult<u64> {
        self.name_is_available(&name)?;
        let sphere = Sphere::new(name.clone(), pose, radius)
            .map_err(|error| value_error("add sphere", error))?;
        let handle = self
            .scene
            .add_sphere(sphere)
            .map_err(|error| value_error("add sphere", error))?;
        Ok(self.register(name, handle, ObstacleType::Sphere))
    }

    fn add_capsule(
        &mut self,
        name: String,
        pose: Se3,
        radius: f32,
        base: [f32; 3],
        tip: [f32; 3],
    ) -> PyResult<u64> {
        self.name_is_available(&name)?;
        let capsule = Capsule::new(name.clone(), pose, base, tip, radius)
            .map_err(|error| value_error("add capsule", error))?;
        let handle = self
            .scene
            .add_capsule(capsule)
            .map_err(|error| value_error("add capsule", error))?;
        Ok(self.register(name, handle, ObstacleType::Capsule))
    }

    fn add_cylinder(&mut self, name: String, pose: Se3, radius: f32, height: f32) -> PyResult<u64> {
        self.name_is_available(&name)?;
        let cylinder = Cylinder::new(name.clone(), pose, radius, height)
            .map_err(|error| value_error("add cylinder", error))?;
        let handle = self
            .scene
            .add_cylinder(cylinder)
            .map_err(|error| value_error("add cylinder", error))?;
        Ok(self.register(name, handle, ObstacleType::Cylinder))
    }

    fn add_mesh(
        &mut self,
        name: String,
        pose: Se3,
        vertices: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
    ) -> PyResult<u64> {
        self.name_is_available(&name)?;
        let mesh = TriangleMesh::from_triangles(vertices, triangles)
            .map_err(|error| mesh_error("add mesh", error))?;
        let handle = self
            .scene
            .add_mesh(MeshObstacle::new(name.clone(), pose, mesh))
            .map_err(|error| value_error("add mesh", error))?;
        Ok(self.register(name, handle, ObstacleType::Mesh))
    }

    fn add_mesh_file(&mut self, name: String, pose: Se3, path: &str) -> PyResult<u64> {
        self.name_is_available(&name)?;
        let mesh = TriangleMesh::from_obj_file(path)
            .map_err(|error| mesh_error("add mesh file", error))?;
        let handle = self
            .scene
            .add_mesh(MeshObstacle::new(name.clone(), pose, mesh))
            .map_err(|error| value_error("add mesh file", error))?;
        Ok(self.register(name, handle, ObstacleType::Mesh))
    }

    fn add_voxel_grid(
        &mut self,
        name: String,
        pose: Se3,
        dimensions: [usize; 3],
        voxel_size: f32,
        esdf: Vec<f32>,
    ) -> PyResult<u64> {
        self.name_is_available(&name)?;
        let grid = VoxelGrid::with_voxel_size(name.clone(), pose, dimensions, voxel_size, esdf)
            .map_err(|error| value_error("add voxel grid", error))?;
        let handle = self
            .scene
            .add_voxel_grid(grid)
            .map_err(|error| value_error("add voxel grid", error))?;
        Ok(self.register(name, handle, ObstacleType::VoxelGrid))
    }

    fn update_pose(&mut self, name: &str, pose: Se3) -> PyResult<()> {
        let handle = self.lookup_handle("update obstacle pose", name)?;
        self.scene
            .update_pose(handle, pose)
            .map_err(|error| value_error("update obstacle pose", error))
    }

    fn clone_state(&self) -> PyResult<Self> {
        let mut cloned = Self::new(self.capacity);
        cloned.next_token = self.next_token;
        cloned.tokens = self.tokens.clone();
        cloned.token_by_name = self.token_by_name.clone();
        for name in &self.order {
            let handle = self.handles[name];
            let kind = self.kinds[name];
            cloned.kinds.insert(name.clone(), kind);
            cloned.order.push(name.clone());
            cloned
                .layers
                .insert(name.clone(), *self.layers.get(name).unwrap_or(&1));
            let new_handle = match kind {
                ObstacleType::Cuboid => {
                    let data = self.scene.cuboid(handle).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?;
                    cloned.scene.add_cuboid(data.clone()).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?
                }
                ObstacleType::Capsule => {
                    let data = self.scene.capsule(handle).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?;
                    cloned.scene.add_capsule(data.clone()).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?
                }
                ObstacleType::Cylinder => {
                    let data = self.scene.cylinder(handle).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?;
                    cloned.scene.add_cylinder(data.clone()).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?
                }
                ObstacleType::Sphere => {
                    let data = self.scene.sphere(handle).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?;
                    cloned.scene.add_sphere(data.clone()).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?
                }
                ObstacleType::VoxelGrid => {
                    let data = self.scene.voxel_grid(handle).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?;
                    cloned.scene.add_voxel_grid(data.clone()).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?
                }
                ObstacleType::Mesh => {
                    let data = self.scene.mesh(handle).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?;
                    cloned.scene.add_mesh(data.clone()).map_err(|error| {
                        value_error("clone obstacle", format!("'{name}': {error}"))
                    })?
                }
            };
            cloned.handles.insert(name.clone(), new_handle);
            if !self
                .scene
                .is_obstacle_enabled(handle)
                .map_err(|error| value_error("clone obstacle", format!("'{name}': {error}")))?
            {
                cloned
                    .scene
                    .set_obstacle_enabled(new_handle, false)
                    .map_err(|error| value_error("clone obstacle", format!("'{name}': {error}")))?;
            }
        }
        Ok(cloned)
    }
}

/// Native owner of a fixed-capacity collision scene and its name index.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct NativeScene {
    handle: NativeHandle<SceneState>,
}

impl Drop for NativeScene {
    fn drop(&mut self) {
        destroy_on_del(&self.handle);
    }
}

impl NativeScene {
    fn with_state<R: Send>(
        &self,
        py: Python<'_>,
        context: &str,
        f: impl FnOnce(&mut SceneState) -> PyResult<R> + Send,
    ) -> PyResult<R> {
        self.handle.with(py, context, f)?
    }
}

#[pymethods]
impl NativeScene {
    #[new]
    #[pyo3(signature = (cuboid=8, mesh=2, capsule=0, cylinder=0, sphere=0, voxel=0, voxels_per_grid=0))]
    fn new(
        cuboid: usize,
        mesh: usize,
        capsule: usize,
        cylinder: usize,
        sphere: usize,
        voxel: usize,
        voxels_per_grid: usize,
    ) -> Self {
        let capacity = SceneCapacity {
            cuboid,
            mesh,
            capsule,
            cylinder,
            sphere,
            voxel_grid: voxel,
            voxels_per_grid,
        };
        Self {
            handle: NativeHandle::new(SceneState::new(capacity)),
        }
    }

    fn add_cuboid(
        &self,
        py: Python<'_>,
        name: String,
        pose: &Bound<'_, PyAny>,
        dims: &Bound<'_, PyAny>,
    ) -> PyResult<u64> {
        let pose = extract_pose(pose, "cuboid pose")?;
        let dims = extract_vec3(dims, "cuboid dims")?;
        require_finite("cuboid dims", &dims)?;
        self.with_state(py, "scene add_cuboid", move |state| {
            state.add_cuboid(name, pose, dims)
        })
    }

    fn add_sphere(
        &self,
        py: Python<'_>,
        name: String,
        pose: &Bound<'_, PyAny>,
        radius: f32,
    ) -> PyResult<u64> {
        let pose = extract_pose(pose, "sphere pose")?;
        require_finite("sphere radius", &[radius])?;
        self.with_state(py, "scene add_sphere", move |state| {
            state.add_sphere(name, pose, radius)
        })
    }

    fn add_capsule(
        &self,
        py: Python<'_>,
        name: String,
        pose: &Bound<'_, PyAny>,
        radius: f32,
        base: &Bound<'_, PyAny>,
        tip: &Bound<'_, PyAny>,
    ) -> PyResult<u64> {
        let pose = extract_pose(pose, "capsule pose")?;
        let base = extract_vec3(base, "capsule base")?;
        let tip = extract_vec3(tip, "capsule tip")?;
        require_finite("capsule base", &base)?;
        require_finite("capsule tip", &tip)?;
        require_finite("capsule radius", &[radius])?;
        self.with_state(py, "scene add_capsule", move |state| {
            state.add_capsule(name, pose, radius, base, tip)
        })
    }

    fn add_cylinder(
        &self,
        py: Python<'_>,
        name: String,
        pose: &Bound<'_, PyAny>,
        radius: f32,
        height: f32,
    ) -> PyResult<u64> {
        let pose = extract_pose(pose, "cylinder pose")?;
        require_finite("cylinder radius", &[radius])?;
        require_finite("cylinder height", &[height])?;
        self.with_state(py, "scene add_cylinder", move |state| {
            state.add_cylinder(name, pose, radius, height)
        })
    }

    fn add_mesh(
        &self,
        py: Python<'_>,
        name: String,
        pose: &Bound<'_, PyAny>,
        vertices: &Bound<'_, PyAny>,
        faces: &Bound<'_, PyAny>,
    ) -> PyResult<u64> {
        let pose = extract_pose(pose, "mesh pose")?;
        let vertices = extract_vertices(vertices, "mesh vertices")?;
        let triangles = extract_triangles(faces, "mesh faces")?;
        self.with_state(py, "scene add_mesh", move |state| {
            state.add_mesh(name, pose, vertices, triangles)
        })
    }

    fn add_mesh_file(
        &self,
        py: Python<'_>,
        name: String,
        pose: &Bound<'_, PyAny>,
        path: String,
    ) -> PyResult<u64> {
        let pose = extract_pose(pose, "mesh pose")?;
        self.with_state(py, "scene add_mesh_file", move |state| {
            state.add_mesh_file(name, pose, &path)
        })
    }

    fn add_voxel_grid(
        &self,
        py: Python<'_>,
        name: String,
        pose: &Bound<'_, PyAny>,
        dimensions: &Bound<'_, PyAny>,
        voxel_size: f32,
        esdf: &Bound<'_, PyAny>,
    ) -> PyResult<u64> {
        let pose = extract_pose(pose, "voxel grid pose")?;
        let counts = extract_i64_values(dimensions, "voxel grid dimensions")?;
        if counts.len() != 3 {
            return Err(value_error(
                "voxel grid dimensions",
                format!("expected 3 voxel counts, got {}", counts.len()),
            ));
        }
        let mut dims = [0usize; 3];
        for (index, value) in counts.iter().enumerate() {
            if *value <= 0 {
                return Err(value_error(
                    "voxel grid dimensions",
                    format!("voxel count at axis {index} must be positive, got {value}"),
                ));
            }
            dims[index] = usize::try_from(*value)
                .map_err(|_| value_error("voxel grid dimensions", "voxel count overflows usize"))?;
        }
        require_finite("voxel size", &[voxel_size])?;
        let esdf = extract_f32_values(esdf, "voxel grid feature tensor")?;
        self.with_state(py, "scene add_voxel_grid", move |state| {
            state.add_voxel_grid(name, pose, dims, voxel_size, esdf)
        })
    }

    fn remove(&self, py: Python<'_>, name: String) -> PyResult<()> {
        self.with_state(py, "scene remove", move |state| state.remove_name(&name))
    }

    fn remove_handle(&self, py: Python<'_>, token: u64) -> PyResult<()> {
        self.with_state(py, "scene remove_handle", move |state| {
            let name = state.lookup_token("remove obstacle handle", token)?;
            state.remove_name(&name)
        })
    }

    fn update_pose(&self, py: Python<'_>, name: String, pose: &Bound<'_, PyAny>) -> PyResult<()> {
        let pose = extract_pose(pose, "obstacle pose")?;
        self.with_state(py, "scene update_pose", move |state| {
            state.update_pose(&name, pose)
        })
    }

    fn set_enabled(&self, py: Python<'_>, name: String, enabled: bool) -> PyResult<()> {
        self.with_state(py, "scene set_enabled", move |state| {
            let handle = state.lookup_handle("enable obstacle", &name)?;
            state
                .scene
                .set_obstacle_enabled(handle, enabled)
                .map_err(|error| scene_error("enable obstacle", error))
        })
    }

    fn is_enabled(&self, py: Python<'_>, name: String) -> PyResult<bool> {
        self.with_state(py, "scene is_enabled", move |state| {
            let handle = state.lookup_handle("query obstacle enabled", &name)?;
            state
                .scene
                .is_obstacle_enabled(handle)
                .map_err(|error| scene_error("query obstacle enabled", error))
        })
    }

    fn set_layers(&self, py: Python<'_>, name: String, layers: u64) -> PyResult<()> {
        if layers > u64::from(u32::MAX) {
            return Err(value_error(
                "obstacle layers",
                format!("layers must be in [0, 2**32), got {layers}"),
            ));
        }
        let layers = layers as u32;
        self.with_state(py, "scene set_layers", move |state| {
            if !state.handles.contains_key(&name) {
                return Err(value_error(
                    "set obstacle layers",
                    format!("obstacle '{name}' not found in the scene"),
                ));
            }
            state.layers.insert(name, layers);
            Ok(())
        })
    }

    fn layers(&self, py: Python<'_>, name: String) -> PyResult<u32> {
        self.with_state(py, "scene layers", move |state| {
            if !state.handles.contains_key(&name) {
                return Err(value_error(
                    "query obstacle layers",
                    format!("obstacle '{name}' not found in the scene"),
                ));
            }
            Ok(*state.layers.get(&name).unwrap_or(&1))
        })
    }

    fn pose<'py>(&self, py: Python<'py>, name: String) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let values = self.with_state(py, "scene pose", move |state| {
            let handle = state.lookup_handle("query obstacle pose", &name)?;
            let pose = state
                .scene
                .obstacle_pose(handle)
                .map_err(|error| value_error("query obstacle pose", error))?;
            let translation = pose.translation().to_array();
            let quaternion = pose
                .quaternion()
                .map_err(|error| value_error("query obstacle pose", error))?
                .to_array();
            Ok(vec![
                translation[0],
                translation[1],
                translation[2],
                quaternion[0],
                quaternion[1],
                quaternion[2],
                quaternion[3],
            ])
        })?;
        Ok(f32_array(py, values))
    }

    fn kind_of(&self, py: Python<'_>, name: String) -> PyResult<String> {
        self.with_state(py, "scene kind_of", move |state| {
            state
                .kinds
                .get(&name)
                .map(|kind| kind_name(*kind).to_owned())
                .ok_or_else(|| {
                    value_error(
                        "query obstacle kind",
                        format!("obstacle '{name}' not found in the scene"),
                    )
                })
        })
    }

    fn contains(&self, py: Python<'_>, name: String) -> PyResult<bool> {
        self.with_state(py, "scene contains", move |state| {
            Ok(state.handles.contains_key(&name))
        })
    }

    fn handle(&self, py: Python<'_>, name: String) -> PyResult<u64> {
        self.with_state(py, "scene handle", move |state| {
            state.token_by_name.get(&name).copied().ok_or_else(|| {
                value_error(
                    "query obstacle handle",
                    format!("obstacle '{name}' not found in the scene"),
                )
            })
        })
    }

    fn obstacle_name(&self, py: Python<'_>, token: u64) -> PyResult<String> {
        self.with_state(py, "scene obstacle_name", move |state| {
            state.lookup_token("query obstacle name", token)
        })
    }

    fn names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.with_state(py, "scene names", |state| Ok(state.order.clone()))
    }

    fn names_of_kind(&self, py: Python<'_>, kind: String) -> PyResult<Vec<String>> {
        let kind = parse_kind(&kind)?;
        self.with_state(py, "scene names_of_kind", move |state| {
            Ok(state
                .order
                .iter()
                .filter(|name| state.kinds.get(*name) == Some(&kind))
                .cloned()
                .collect())
        })
    }

    fn count_kind(&self, py: Python<'_>, kind: String) -> PyResult<usize> {
        let kind = parse_kind(&kind)?;
        self.with_state(py, "scene count_kind", move |state| {
            Ok(state.kinds.values().filter(|value| **value == kind).count())
        })
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.with_state(py, "scene len", |state| Ok(state.order.len()))
    }

    /// Oriented world bounds of one live voxel grid, extents in meters.
    ///
    /// Returns a dict with `name`, `pose` (`[x, y, z, qw, qx, qy, qz]` float32)
    /// and `dimensions` (`[sx, sy, sz]` float32 meters), the field layout of the
    /// Rust `Cuboid` that `Scene::voxel_bounds` returns: the grid center pose and
    /// `count * voxel_size` per axis.
    fn voxel_bounds<'py>(&self, py: Python<'py>, name: String) -> PyResult<Bound<'py, PyDict>> {
        let bounds = self.with_state(py, "scene voxel_bounds", move |state| {
            let handle = state.lookup_handle("query voxel bounds", &name)?;
            state
                .scene
                .voxel_bounds(handle)
                .map_err(|error| scene_error("query voxel bounds", error))
        })?;
        let translation = bounds.pose.translation().to_array();
        let quaternion = bounds
            .pose
            .quaternion()
            .map_err(|error| value_error("query voxel bounds", error))?
            .to_array();
        let dictionary = PyDict::new(py);
        dictionary.set_item("name", bounds.name)?;
        dictionary.set_item(
            "pose",
            f32_array(
                py,
                vec![
                    translation[0],
                    translation[1],
                    translation[2],
                    quaternion[0],
                    quaternion[1],
                    quaternion[2],
                    quaternion[3],
                ],
            ),
        )?;
        dictionary.set_item("dimensions", f32_array(py, bounds.dimensions.to_vec()))?;
        Ok(dictionary)
    }

    /// Write one ESDF value per unique grid-local cell coordinate, in place.
    ///
    /// `coordinates` are zero-based `(x, y, z)` voxel indices inside the grid and
    /// `values` holds exactly one ESDF value per coordinate. Each value is
    /// written at the flat C-order index `x * ny * nz + y * nz + z` the distance
    /// sampler reads, so the write is observable through `signed_distance` at the
    /// cell center. Returns the number of cells written.
    fn update_voxel_cells(
        &self,
        py: Python<'_>,
        name: String,
        coordinates: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let rows = extract_u32_rows(coordinates, "voxel cell coordinates")?;
        let mut cells = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            if row.len() != 3 {
                return Err(value_error(
                    "voxel cell coordinates",
                    format!(
                        "coordinate {index} must have 3 index values, got {}",
                        row.len()
                    ),
                ));
            }
            cells.push([row[0], row[1], row[2]]);
        }
        let values = extract_f32_values(values, "voxel cell values")?;
        self.with_state(py, "scene update_voxel_cells", move |state| {
            let handle = state.lookup_handle("update voxel cells", &name)?;
            state
                .scene
                .update_voxel_cells(handle, &cells, &values)
                .map_err(|error| scene_error("update voxel cells", error))
        })
    }

    /// Resolve an obstacle name in one category to its scene token.
    ///
    /// Returns the token that `obstacle_name`, `signed_distance_token` and
    /// `remove_handle` accept, or `None` when no live obstacle of `kind` carries
    /// `name`. Names stay free across categories, which is why the category is
    /// an argument; a disabled obstacle still resolves, matching the upstream
    /// `names` lists, which are independent of the enable mask.
    fn find_by_name(&self, py: Python<'_>, kind: String, name: String) -> PyResult<Option<u64>> {
        let kind = parse_kind(&kind)?;
        self.with_state(py, "scene find_by_name", move |state| {
            let Some(handle) = state.scene.find_by_name(kind, &name) else {
                return Ok(None);
            };
            Ok(state
                .handles
                .get(&name)
                .filter(|known| **known == handle)
                .and_then(|_| state.token_by_name.get(&name).copied()))
        })
    }

    /// Validate a raw `xyz` and `wxyz` obstacle pose before building one.
    ///
    /// All seven values must be finite and the quaternion norm must exceed
    /// `1e-6`. This is the checked front door `Se3::from_position_quaternion`
    /// cannot provide, because that constructor renormalizes the `1e-7 ..= 1e-6`
    /// band upstream rejects. A malformed value raises `ValueError` naming the
    /// failing field; a quaternion at or below the floor raises `ValueError`
    /// naming `name`.
    #[staticmethod]
    fn validate_obstacle_pose(name: &str, pose: &Bound<'_, PyAny>) -> PyResult<()> {
        let values = crate::marshal::extract_f32_vec(pose, "obstacle pose")?;
        if values.len() != 7 {
            return Err(value_error(
                "obstacle pose",
                format!(
                    "expected 7 pose values [x, y, z, qw, qx, qy, qz], got {}",
                    values.len()
                ),
            ));
        }
        let pose: [f32; 7] = values
            .try_into()
            .map_err(|_| value_error("obstacle pose", "expected 7 pose values"))?;
        CollisionScene::validate_obstacle_pose(name, pose)
            .map_err(|error| scene_error("validate_obstacle_pose", error))
    }

    fn signed_distance(
        &self,
        py: Python<'_>,
        name: String,
        point: &Bound<'_, PyAny>,
    ) -> PyResult<f32> {
        let point = extract_point(point, "query point")?;
        self.with_state(py, "scene signed_distance", move |state| {
            let handle = state.lookup_handle("query obstacle distance", &name)?;
            state
                .scene
                .signed_distance(handle, point)
                .map_err(|error| scene_error("query obstacle distance", error))
        })
    }

    fn signed_distance_token(
        &self,
        py: Python<'_>,
        token: u64,
        point: &Bound<'_, PyAny>,
    ) -> PyResult<f32> {
        let point = extract_point(point, "query point")?;
        self.with_state(py, "scene signed_distance_token", move |state| {
            let name = state.lookup_token("query obstacle distance", token)?;
            let handle = state.lookup_handle("query obstacle distance", &name)?;
            state
                .scene
                .signed_distance(handle, point)
                .map_err(|error| scene_error("query obstacle distance", error))
        })
    }

    fn min_distance(&self, py: Python<'_>, point: &Bound<'_, PyAny>) -> PyResult<f32> {
        let point = extract_point(point, "query point")?;
        self.with_state(py, "scene min_distance", move |state| {
            Ok(state.scene.min_distance(point))
        })
    }

    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.with_state(py, "scene clear", |state| {
            state.scene.clear();
            state.handles.clear();
            state.kinds.clear();
            state.order.clear();
            state.layers.clear();
            state.tokens.clear();
            state.token_by_name.clear();
            Ok(())
        })
    }

    fn clone(&self, py: Python<'_>) -> PyResult<Self> {
        let cloned = self.with_state(py, "scene clone", |state| state.clone_state())?;
        Ok(Self {
            handle: NativeHandle::new(cloned),
        })
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<Self> {
        self.clone(py)
    }

    fn destroy(&self, py: Python<'_>) {
        let _ = self.handle.destroy_detached(py);
    }
}
