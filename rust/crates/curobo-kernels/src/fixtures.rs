// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-shape conformance fixtures: one per core kernel, shared by the native
//! CPU reference run, the portable device run, and the timing table.

use curobo_gpu::{
    Access, BackendKind, BindingSpec, DeviceProperties, GpuError, KernelSpec, WorkShape,
};

use crate::catalog::{CoreKernel, KernelParams, LBFGS_ALPHA_CAPACITY, backend_capabilities};
use crate::reference;

/// Element count of the leading `params` binding every kernel declares.
pub const PARAM_COUNT: usize = KernelParams::SLOTS;

/// Extents of one conformance fixture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreShape {
    /// Batch rows.
    pub batch: usize,
    /// Active joints or variable dimension.
    pub dof: usize,
    /// Kinematic tree links.
    pub links: usize,
    /// Collision spheres.
    pub spheres: usize,
    /// Sphere or joint pairs.
    pub pairs: usize,
    /// Optimizer history entries.
    pub history: usize,
    /// Complete cubic control points of a trajectory kernel.
    pub controls: usize,
    /// Native samples, constraint points, or requested times of a trajectory kernel.
    pub samples: usize,
    /// Uniform time-opt intervals of a trajectory kernel.
    pub intervals: usize,
    /// Mapping image width or lattice count on the slowest axis.
    pub width: usize,
    /// Mapping image height or lattice count on the middle axis.
    pub height: usize,
    /// Mapping lattice count on the fastest axis.
    pub depth: usize,
    /// Hash-table capacity.
    pub capacity: usize,
    /// Voxels, pixels, cubes, or rays the mapper launch covers.
    pub voxels: usize,
    /// Distinct block coordinates.
    pub blocks: usize,
}

impl CoreShape {
    /// Builds a shape from its extents.
    pub const fn new(
        batch: usize,
        dof: usize,
        links: usize,
        spheres: usize,
        pairs: usize,
        history: usize,
    ) -> Self {
        Self {
            batch,
            dof,
            links,
            spheres,
            pairs,
            history,
            controls: 0,
            samples: 0,
            intervals: 0,
            width: 0,
            height: 0,
            depth: 0,
            capacity: 0,
            voxels: 0,
            blocks: 0,
        }
    }

    /// Builds the extents of one trajectory kernel fixture.
    pub const fn trajectory(
        batch: usize,
        dof: usize,
        controls: usize,
        samples: usize,
        intervals: usize,
    ) -> Self {
        Self {
            batch,
            dof,
            links: 0,
            spheres: 0,
            pairs: 0,
            history: 0,
            controls,
            samples,
            intervals,
            width: 0,
            height: 0,
            depth: 0,
            capacity: 0,
            voxels: 0,
            blocks: 0,
        }
    }

    /// Builds the extents of one mapper kernel fixture.
    ///
    /// `items` is the launch grid: one work item per voxel, pixel, cube, or ray.
    /// `voxels` is the element count of a field the kernel indexes, which differs
    /// from `items` for a kernel that owns one workgroup and scans the field
    /// itself. `width`, `height`, and `depth` describe the mapping lattice or the
    /// image the kernel indexes; `capacity` is the hash-table slot count and
    /// `blocks` the number of block keys the hash kernels receive.
    #[allow(clippy::too_many_arguments)]
    pub const fn mapper(
        items: usize,
        voxels: usize,
        width: usize,
        height: usize,
        depth: usize,
        capacity: usize,
        blocks: usize,
    ) -> Self {
        Self {
            batch: items,
            dof: 0,
            links: 0,
            spheres: 0,
            pairs: 0,
            history: 0,
            controls: 0,
            samples: 0,
            intervals: 0,
            width,
            height,
            depth,
            capacity,
            voxels,
            blocks,
        }
    }

    fn params(self) -> KernelParams {
        KernelParams {
            batch: self.batch,
            dof: self.dof,
            links: self.links,
            spheres: self.spheres,
            pairs: self.pairs,
            history: self.history,
            tools: 1,
            reserved: 0,
            controls: self.controls,
            samples: self.samples,
            intervals: self.intervals,
            width: self.width,
            height: self.height,
            depth: self.depth,
            capacity: self.capacity,
            voxels: self.voxels,
            blocks: self.blocks,
        }
    }
}

/// One binding of a fixture: declared name, access mode, and host values.
#[derive(Clone, Debug, PartialEq)]
pub struct FixtureBuffer {
    name: &'static str,
    access: Access,
    count: usize,
    data: Option<Vec<f32>>,
}

impl FixtureBuffer {
    /// Declared binding name.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Declared access mode.
    pub fn access(&self) -> Access {
        self.access
    }

    /// Declared element count.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Host values of a read binding, or `None` for a write binding.
    pub fn data(&self) -> Option<&[f32]> {
        self.data.as_deref()
    }
}

/// A kernel launch with concrete buffers, ready for any backend.
#[derive(Clone, Debug, PartialEq)]
pub struct Fixture {
    kernel: CoreKernel,
    shape: CoreShape,
    buffers: Vec<FixtureBuffer>,
}

impl Fixture {
    /// Starts a fixture for `kernel` at `shape`.
    pub fn builder(kernel: CoreKernel, shape: CoreShape) -> FixtureBuilder {
        FixtureBuilder {
            kernel,
            shape,
            buffers: vec![FixtureBuffer {
                name: "params",
                access: Access::Read,
                count: PARAM_COUNT,
                data: Some(shape.params().encode().to_vec()),
            }],
        }
    }

    /// Kernel this fixture launches.
    pub fn kernel(&self) -> CoreKernel {
        self.kernel
    }

    /// Extents of the launch.
    pub fn shape(&self) -> CoreShape {
        self.shape
    }

    /// Bindings in argument order.
    pub fn buffers(&self) -> &[FixtureBuffer] {
        &self.buffers
    }

    /// Write-binding positions in argument order.
    pub fn output_slots(&self) -> impl Iterator<Item = usize> + '_ {
        self.buffers
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.access == Access::Write)
            .map(|(index, _)| index)
    }

    /// Declared element count of the binding at `slot`.
    pub fn count(&self, slot: usize) -> usize {
        self.buffers.get(slot).map_or(0, FixtureBuffer::count)
    }

    /// Host values of the read binding at `slot`.
    pub fn input(&self, slot: usize) -> Option<&[f32]> {
        self.buffers.get(slot).and_then(FixtureBuffer::data)
    }

    /// Threads per workgroup this kernel dispatches for the fixture shape.
    pub(crate) fn workgroup_units(&self) -> usize {
        self.kernel.workgroup_units(self.shape)
    }

    /// Dispatch shape of the launch.
    pub fn work(&self) -> WorkShape {
        let units = self.workgroup_units();
        let workgroup = [u32::try_from(units).unwrap_or(1), 1, 1];
        let grid = [u32::try_from(self.shape.batch.max(1)).unwrap_or(1), 1, 1];
        WorkShape::new(grid, workgroup)
    }

    /// Shared memory the launch requests.
    pub fn shared_bytes(&self) -> usize {
        match self.kernel {
            CoreKernel::LbfgsTwoLoop => LBFGS_ALPHA_CAPACITY * size_of::<f32>(),
            CoreKernel::SelfCollisionMetric | CoreKernel::DotReduce => {
                self.workgroup_units() * size_of::<f32>()
            }
            CoreKernel::TrajectorySeedResample => 2 * self.shape.samples * size_of::<f32>(),
            CoreKernel::TrajectorySeedRequiredDt | CoreKernel::TrajectoryTimeOptDuration => {
                self.workgroup_units() * size_of::<f32>()
            }
            CoreKernel::MapperExtractCompact => crate::catalog::COMPACT_CAPACITY * size_of::<f32>(),
            _ => 0,
        }
    }

    /// Checks this fixture against one backend's declared capabilities and
    /// limits before a launch.
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::Capability`] when the adapter does not advertise a
    /// capability the kernel declares, [`GpuError::Limit`] when the launch
    /// exceeds a declared device limit, and [`GpuError::BackendUnavailable`] when
    /// the adapter has no declared properties on this host. It never falls back
    /// to another backend.
    pub fn check_capabilities(&self, backend: BackendKind) -> Result<(), GpuError> {
        let Some(properties) = DeviceProperties::declared(backend) else {
            return Err(GpuError::BackendUnavailable { kind: backend });
        };
        let spec = self.spec();
        if let Some(capability) =
            backend_capabilities(backend).missing(spec.required_capabilities())
        {
            return Err(GpuError::Capability(curobo_gpu::CapabilityError::Missing {
                backend,
                capability,
            }));
        }
        properties
            .check(
                spec.bindings().len(),
                spec.work(),
                spec.shared_bytes_requested(),
            )
            .map_err(GpuError::Capability)
    }

    /// Registration declaration for this fixture.
    pub fn spec(&self) -> KernelSpec {
        let mut spec = KernelSpec::new(self.kernel.key(), self.work());
        for buffer in &self.buffers {
            spec = spec.bind(match buffer.access {
                Access::Read => BindingSpec::read(buffer.name, buffer.count),
                Access::Write => BindingSpec::write(buffer.name, buffer.count),
                Access::ReadWrite => BindingSpec::read_write(buffer.name, buffer.count),
            });
        }
        spec = spec.shared_bytes(self.shared_bytes());
        for capability in self.kernel.required_capabilities().iter() {
            spec = spec.require(capability);
        }
        if let Some(reference) = reference::reference_for(self.kernel) {
            spec = spec.reference(reference);
        }
        spec
    }
}

/// Builder that keeps the declared count and the host values of one binding
/// together.
pub struct FixtureBuilder {
    kernel: CoreKernel,
    shape: CoreShape,
    buffers: Vec<FixtureBuffer>,
}

impl FixtureBuilder {
    /// Adds a read binding with its host values.
    pub fn read(mut self, name: &'static str, values: Vec<f32>) -> Self {
        self.buffers.push(FixtureBuffer {
            name,
            access: Access::Read,
            count: values.len(),
            data: Some(values),
        });
        self
    }

    /// Adds a write binding of `count` elements.
    pub fn write(mut self, name: &'static str, count: usize) -> Self {
        self.buffers.push(FixtureBuffer {
            name,
            access: Access::Write,
            count,
            data: None,
        });
        self
    }

    /// Adds a read-write scratch binding of `count` zeroed elements.
    ///
    /// A scratch binding is uploaded zeroed, written by the kernel, and never
    /// read back, so it is neither an input nor an output of the launch.
    pub fn scratch(mut self, name: &'static str, count: usize) -> Self {
        self.buffers.push(FixtureBuffer {
            name,
            access: Access::ReadWrite,
            count,
            data: None,
        });
        self
    }

    /// Finishes the fixture.
    pub fn build(self) -> Fixture {
        Fixture {
            kernel: self.kernel,
            shape: self.shape,
            buffers: self.buffers,
        }
    }
}

/// Conformance fixtures for every covered kernel.
///
/// Values are deterministic literals, so a failure names the same index on every
/// run. Quaternions are built from half-angle sines and cosines so they are unit
/// norm without a normalisation pass.
pub fn fixtures() -> Vec<Fixture> {
    let kinematic = CoreShape::new(2, 3, 4, 5, 8, 0);
    let jobs = CoreShape::new(3, 0, 0, 0, 0, 0);
    let cost = CoreShape::new(2, 3, 0, 0, 0, 0);
    let optimizer = CoreShape::new(2, 6, 0, 0, 0, 0);
    let history = CoreShape::new(1, 3, 0, 0, 0, 3);
    let ik = CoreShape::new(3, 0, 0, 0, 0, 0);

    vec![
        fk_fixture(kinematic),
        jacobian_fixture(kinematic),
        spheres_fixture(kinematic),
        spatial_motion_fixture(jobs),
        spatial_force_fixture(jobs),
        spatial_inertia_fixture(jobs),
        self_collision_fixture(kinematic),
        tool_pose_fixture(cost),
        cspace_fixture(cost),
        dot_fixture(optimizer),
        lbfgs_fixture(history),
        ik_result_fixture(ik),
    ]
}

fn fk_fixture(shape: CoreShape) -> Fixture {
    Fixture::builder(CoreKernel::FkChain, shape)
        .read("q", vec![0.3, -0.2, 0.5, -0.1, 0.4, 0.25])
        .read(
            "fixed_pose",
            vec![
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.3,
                0.995_004_2,
                0.0,
                0.0,
                0.099_833_47,
                0.15,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.1,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.2,
                0.0,
                0.1,
            ],
        )
        .read("parent", vec![-1.0, 0.0, 1.0, 2.0])
        .read("joint_of_link", vec![-1.0, 0.0, 1.0, 2.0])
        .read(
            "axis",
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .write("link_pose", shape.batch * shape.links * 7)
        .build()
}

fn jacobian_fixture(shape: CoreShape) -> Fixture {
    let mut link_poses = Vec::with_capacity(shape.batch * shape.links * 7);
    for row in 0..shape.batch {
        for link in 0..shape.links {
            link_poses.extend([
                1.0,
                0.0,
                0.0,
                0.0,
                0.2 * link as f32,
                0.05 * row as f32,
                0.3,
            ]);
        }
    }
    Fixture::builder(CoreKernel::JointJacobian, shape)
        .read("link_pose", link_poses)
        .read("parent", vec![-1.0, 0.0, 1.0, 2.0])
        .read("joint_of_link", vec![-1.0, 0.0, 1.0, 2.0])
        .read(
            "axis",
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .read("tool_link", vec![3.0])
        .write("jacobian", shape.batch * 6 * shape.dof)
        .build()
}

fn spheres_fixture(shape: CoreShape) -> Fixture {
    Fixture::builder(CoreKernel::SpherePositions, shape)
        .read("link_pose", vec![0.0; shape.batch * shape.links * 7])
        .read("sphere_link", vec![1.0, 1.0, 2.0, 2.0, 3.0])
        .read(
            "sphere_offset",
            vec![
                0.05, 0.0, 0.0, -0.05, 0.0, 0.0, 0.06, 0.01, 0.0, -0.06, -0.01, 0.0, 0.0, 0.0, 0.08,
            ],
        )
        .read("sphere_radius", vec![0.03, 0.03, 0.035, 0.035, 0.04])
        .write("spheres", shape.batch * shape.spheres * 4)
        .build()
}

fn spatial_motion_fixture(shape: CoreShape) -> Fixture {
    let batch = shape.batch;
    Fixture::builder(CoreKernel::SpatialMotionTransform, shape)
        .read("transform", poses(batch))
        .read("motion", motions(batch))
        .write("transformed", batch * 6)
        .build()
}

fn spatial_force_fixture(shape: CoreShape) -> Fixture {
    let batch = shape.batch;
    Fixture::builder(CoreKernel::SpatialForceTransform, shape)
        .read("transform", poses(batch))
        .read("force", forces(batch))
        .write("transformed", batch * 6)
        .build()
}

fn spatial_inertia_fixture(shape: CoreShape) -> Fixture {
    let batch = shape.batch;
    let mut child = Vec::with_capacity(batch * 36);
    for index in 0..batch {
        let mass = 1.0 + 0.1 * index as f32;
        let com = [0.02 * index as f32, 0.01, 0.0];
        child.extend(spatial_inertia(mass, com, [0.05, 0.06, 0.07]));
    }
    Fixture::builder(CoreKernel::SpatialInertiaAccumulate, shape)
        .read("transform", poses(batch))
        .read("child", child)
        .write("parent", batch * 36)
        .build()
}

fn self_collision_fixture(shape: CoreShape) -> Fixture {
    let CoreShape { batch, spheres, .. } = shape;
    let mut sphere_data = Vec::with_capacity(batch * spheres * 4);
    for row in 0..batch {
        let shift = 0.01 * row as f32;
        for sphere in 0..spheres {
            let centre = 0.04 * sphere as f32 - 0.08;
            sphere_data.extend([centre + shift, 0.02 * sphere as f32, 0.01, 0.03]);
        }
    }
    let pair_data = vec![
        0.0, 1.0, 0.0, 2.0, 1.0, 2.0, 1.0, 3.0, 2.0, 3.0, 2.0, 4.0, 3.0, 4.0, 0.0, 4.0,
    ];
    Fixture::builder(CoreKernel::SelfCollisionMetric, shape)
        .read("scalars", vec![1.0, 0.0])
        .read("spheres", sphere_data)
        .read("pairs", pair_data)
        .write("distance", batch)
        .build()
}

fn tool_pose_fixture(shape: CoreShape) -> Fixture {
    let batch = shape.batch;
    Fixture::builder(CoreKernel::ToolPoseCost, shape)
        .read("position", vec![0.5, 0.1, 0.4, 0.45, 0.12, 0.38])
        .read("quaternion", vec![0.9, 0.1, 0.2, 0.3, 0.8, -0.2, 0.1, 0.4])
        .read("goal_position", vec![0.5, 0.1, 0.4])
        .read("goal_quaternion", vec![1.0, 0.0, 0.0, 0.0])
        .read("metric", vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        .read("scalars", vec![1.0, 0.5, 0.0, 0.0])
        .write("value", batch)
        .write("position_distance", batch)
        .write("rotation_distance", batch)
        .build()
}

fn cspace_fixture(shape: CoreShape) -> Fixture {
    let CoreShape { batch, dof, .. } = shape;
    Fixture::builder(CoreKernel::CspaceBoundCost, shape)
        .read("position", vec![1.2, -0.5, 0.3, -0.2, 0.9, 0.0])
        .read("target", vec![0.5, 0.0, 0.0])
        .read("lower", vec![-1.0; dof])
        .read("upper", vec![1.0; dof])
        .read("scalars", vec![0.05, 1.0, 0.5])
        .write("value", batch)
        .write("gradient", batch * dof)
        .build()
}

fn dot_fixture(shape: CoreShape) -> Fixture {
    let CoreShape { batch, .. } = shape;
    Fixture::builder(CoreKernel::DotReduce, shape)
        .read(
            "left",
            vec![
                0.5, -0.25, 0.75, 0.1, -0.4, 0.2, 1.0, 0.5, -0.5, 0.25, 0.0, -1.0,
            ],
        )
        .read(
            "right",
            vec![
                0.2, 0.3, -0.1, 0.4, 0.5, -0.6, -0.2, 0.4, 0.6, -0.8, 0.1, 0.3,
            ],
        )
        .write("dot", batch)
        .build()
}

fn lbfgs_fixture(shape: CoreShape) -> Fixture {
    let pairs = [
        ([0.1, 0.2, -0.1], [1.0, 0.5, -0.3]),
        ([-0.2, 0.1, 0.3], [0.4, 1.2, 0.2]),
        ([0.05, -0.15, 0.2], [0.3, -0.2, 1.1]),
    ];
    let mut s = Vec::new();
    let mut y = Vec::new();
    let mut rho = Vec::new();
    for (step, gradient) in pairs {
        let curvature: f32 = step
            .iter()
            .zip(gradient)
            .map(|(left, right)| left * right)
            .sum();
        s.extend(step);
        y.extend(gradient);
        rho.push(1.0 / curvature);
    }
    Fixture::builder(CoreKernel::LbfgsTwoLoop, shape)
        .read("gradient", vec![1.0, 0.5, -0.25])
        .read("s", s)
        .read("y", y)
        .read("rho", rho)
        .read("scalars", vec![1.0e-8])
        .write("direction", shape.dof)
        .build()
}

fn ik_result_fixture(shape: CoreShape) -> Fixture {
    let batch = shape.batch;
    Fixture::builder(CoreKernel::IkResultErrors, shape)
        .read(
            "position",
            vec![0.5, 0.1, 0.4, 0.5, 0.1, 0.45, 0.5, 0.2, 0.4],
        )
        .read(
            "quaternion",
            vec![1.0, 0.0, 0.0, 0.0, 0.99, 0.05, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0],
        )
        .read("goal_position", vec![0.5, 0.1, 0.4])
        .read("goal_quaternion", vec![1.0, 0.0, 0.0, 0.0])
        .read("scalars", vec![0.01, 0.05])
        .write("position_error", batch)
        .write("rotation_error", batch)
        .write("success", batch)
        .build()
}

fn poses(batch: usize) -> Vec<f32> {
    let mut poses = Vec::with_capacity(batch * 7);
    for index in 0..batch {
        let half = 0.05 * index as f32;
        poses.extend([
            half.cos(),
            half.sin(),
            0.0,
            0.0,
            0.1 * index as f32,
            0.02 * index as f32,
            0.3,
        ]);
    }
    poses
}

fn motions(batch: usize) -> Vec<f32> {
    let mut motions = Vec::with_capacity(batch * 6);
    for index in 0..batch {
        motions.extend([
            0.1 * index as f32,
            -0.2,
            0.05,
            0.3,
            0.4 * index as f32,
            -0.1,
        ]);
    }
    motions
}

fn forces(batch: usize) -> Vec<f32> {
    let mut forces = Vec::with_capacity(batch * 6);
    for index in 0..batch {
        forces.extend([
            0.2,
            -0.1 * index as f32,
            0.05,
            0.5,
            0.3,
            -0.2 * index as f32,
        ]);
    }
    forces
}

/// Spatial inertia of a point-composed body in row-major `[torque; force]` order:
/// `[[I_c + m St(c)^T St(c), m St(c)], [m St(c)^T, m I3]]`.
pub fn spatial_inertia(mass: f32, com: [f32; 3], diagonal: [f32; 3]) -> [f32; 36] {
    let skew = [
        [0.0, -com[2], com[1]],
        [com[2], 0.0, -com[0]],
        [-com[1], com[0], 0.0],
    ];
    let mut out = [[0.0f32; 6]; 6];
    for row in 0..3 {
        for column in 0..3 {
            let mut value = if row == column { diagonal[row] } else { 0.0 };
            value += mass
                * skew
                    .iter()
                    .map(|rows| rows[row] * rows[column])
                    .sum::<f32>();
            out[row][column] = value;
            out[row][column + 3] = mass * skew[row][column];
            out[row + 3][column] = mass * skew[column][row];
        }
        out[row + 3][row + 3] = mass;
    }
    let mut flat = [0.0f32; 36];
    for row in 0..6 {
        flat[row * 6..(row + 1) * 6].copy_from_slice(&out[row]);
    }
    flat
}
