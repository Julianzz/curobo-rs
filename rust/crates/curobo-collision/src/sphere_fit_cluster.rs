// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cluster sphere fitting: enclose occupied voxel cells with variable-radius spheres.
//!
//! [`ClusterSphereFitter`] ports the `CLUSTER` fit of
//! `curobo/_src/geom/sphere_fit/fit_cluster.py` and the kernels of
//! `curobo/_src/geom/sphere_fit/kernel_cluster.py`. It takes the centers of
//! occupied cube cells, which the caller obtained from voxelization of an object
//! or from any other occupancy source, and partitions them into at most
//! `num_spheres` groups whose spheres enclose every supplied cell completely:
//!
//! 1. **Seeding** (`seed_voxel_spheres`): the mean of the cells seeds the
//!    farthest-point sequence. Seed `k` is the cell farthest from the mean or
//!    from any earlier seed, and a tie keeps the smallest cell index.
//! 2. **Lloyd iterations** (`accumulate_voxel_clusters` and
//!    `update_voxel_centers`): each cell joins the nearest group center, ties
//!    keeping the smallest group index, and each nonempty group moves to the
//!    centroid of its cells. An `iterations == 0` configuration skips this step
//!    entirely.
//! 3. **Enclosing radius** (`enclose_voxel_cells` and `finish_voxel_spheres`):
//!    for every assigned cell the squared distance from the group center to the
//!    farthest corner of the cell cube is
//!    `|delta|^2 + 3 h^2 + 2 h (|p_x| + |p_y| + |p_z|)`, where `h` is the cell
//!    half extent and `p` are the cube-axis projections of `delta`. The group
//!    radius is the largest such distance, plus the caller's `padding`, plus a
//!    scale-aware rounding guard of at least one micrometre.
//!
//! A group that receives no cell is disabled: its slot keeps radius `-1` and
//! [`ClusterFitResult::active_count`] counts only enabled slots. Duplicate cells
//! are accepted like upstream; they cannot fabricate an extra group because a
//! duplicate seed coincides with an existing center and every cell prefers the
//! lowest-index center on a tie.
//!
//! [`cluster_fit_mesh`] is the CPU form of the Python `cluster_fit_mesh`:
//! it voxelizes the mesh surface, fills the volume enclosed by the surface with
//! a flood fill from the grid boundary, sizes the pitch with the upstream
//! automatic rule, and calls the fitter. Returned sphere centers are in the
//! mesh frame.
//!
//! # Determinism
//!
//! Every step is a fixed loop over the input cells or the groups, all tie breaks
//! prefer the lowest index, and no hash map, thread, or random number generator
//! takes part, so identical input produces identical output. One deviation from
//! the device kernels: the cell mean and the group centroids accumulate
//! sequentially in `f32` instead of using Warp's tile reduction, which can
//! differ in the last bits from a GPU sum but is equally deterministic.
//!
//! # Deviations from the Python contract
//!
//! * There is no CUDA device view here. Python reports invalid point or rotation
//!   values through `status = 1` with every slot disabled; a CPU reference
//!   implementation cannot represent that view, so [`ClusterSphereFitter::fit`]
//!   returns a typed [`ClusterFitError`] instead of a partially disabled result.
//! * The result owns its vectors instead of aliasing workspace the fitter
//!   overwrites on the next call. The fitter still reuses its `Vec` workspace
//!   across calls, so a steady-state reuse does not grow any capacity.
//! * [`cluster_fit_mesh`] performs its own surface voxelization (a separating
//!   axis test per triangle and cell) and flood fill rather than calling
//!   trimesh. Cavities enclosed by the surface are filled like trimesh's
//!   `fill()`, so filling can remove an internal cavity.

use curobo_types::Vec3;

use crate::mesh::TriangleMesh;
use crate::sphere_fit::MAX_GRID_POINTS;

/// Capacity limit of a workspace dimension, matching the Python `int32` bound.
const MAX_CAPACITY: usize = i32::MAX as usize;

/// Maximum absolute entry error of a rotation matrix accepted as orthonormal,
/// matching the `1e-4` tolerance of `seed_voxel_spheres`.
const ORTHONORMAL_TOLERANCE: f32 = 1.0e-4;

/// Relative multiplier of the scale-aware float32 rounding guard.
const ROUNDING_GUARD: f32 = 1.0e-6;

/// Nudge subtracted from `extent / pitch` before rounding up, so an extent that
/// is an exact multiple of the pitch does not gain a spurious axis.
const AXIS_TOLERANCE: f32 = 1.0e-6;

/// Minimum number of bounding-box cells the automatic mesh pitch targets.
const TARGET_GRID_CELLS: usize = 4096;

/// Bounding-box cells targeted per requested sphere above the minimum.
const CELLS_PER_SPHERE: usize = 8;

/// Longest bounding-box axis of the automatic mesh pitch, in cells.
const MAX_CELLS_PER_AXIS: f32 = 128.0;

/// Six-neighbor offsets of the enclosed-volume flood fill.
const NEIGHBOR_OFFSETS: [[i64; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

/// Configuration of a [`ClusterSphereFitter`].
///
/// The capacities are the sizes every call may use without growing workspace;
/// build one fitter per capacity class and reuse it. Prefer
/// [`ClusterSphereFitConfig::new`], which validates the fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterSphereFitConfig {
    /// Maximum number of cell centers one call may supply.
    pub max_points: usize,
    /// Maximum number of output sphere slots, the default `num_spheres`.
    pub max_spheres: usize,
    /// Number of Lloyd centroid updates per call; zero keeps the farthest-point
    /// seeds as group centers.
    pub iterations: usize,
}

impl ClusterSphereFitConfig {
    /// Build a validated configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterFitError::Capacity`] when a capacity is zero or exceeds
    /// `i32::MAX`, and [`ClusterFitError::Iterations`] when the iteration count
    /// exceeds `i32::MAX`.
    pub fn new(
        max_points: usize,
        max_spheres: usize,
        iterations: usize,
    ) -> Result<Self, ClusterFitError> {
        let config = Self {
            max_points,
            max_spheres,
            iterations,
        };
        validate_config(&config)?;
        Ok(config)
    }
}

/// Spheres fitted to the supplied cells, in the caller's point frame.
///
/// The vectors are owned copies: the fitter overwrites its workspace on the
/// next call, and this result stays valid.
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterFitResult {
    /// One slot per requested sphere: `[x, y, z, radius]`. A radius of `-1.0`
    /// disables a slot that received no cell, and an unused slot keeps a
    /// zero center.
    pub spheres: Vec<[f32; 4]>,
    /// Number of enabled slots, at most `min(input_cell_count, num_spheres)`.
    pub active_count: usize,
    /// Cells assigned to each slot, in the same order as [`Self::spheres`];
    /// disabled slots count zero. The counts sum to the input cell count.
    pub group_cell_counts: Vec<usize>,
    /// Slot index of every input cell, in input order. This is the assignment
    /// the reported radii enclose, so a caller can audit coverage per cell.
    pub cell_groups: Vec<usize>,
}

impl ClusterFitResult {
    /// Whether the input cells are fully enclosed by the reported spheres.
    ///
    /// `voxel_size` and `voxel_rotation` must be the values the fit received.
    /// The check rebuilds all eight corners of every assigned cell cube and
    /// compares their distance to the group center against the reported radius,
    /// at `f32` precision. It is a diagnostic for tests and validation, not a
    /// hot-path query.
    pub fn cells_are_contained(
        &self,
        cells: &[[f32; 3]],
        voxel_size: f32,
        voxel_rotation: Option<[[f32; 3]; 3]>,
    ) -> bool {
        let rotation = voxel_rotation.unwrap_or(IDENTITY);
        let half = voxel_size * 0.5;
        let axes = rotation_columns(&rotation);
        for (cell, &group) in cells.iter().zip(self.cell_groups.iter()) {
            let Some(sphere) = self.spheres.get(group) else {
                return false;
            };
            let center = [sphere[0], sphere[1], sphere[2]];
            if sphere[3] < 0.0 {
                return false;
            }
            if !cube_is_contained(*cell, center, half, &axes, sphere[3]) {
                return false;
            }
        }
        true
    }
}

/// The identity voxel rotation.
const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// Failure of a cluster sphere fit or of [`cluster_fit_mesh`].
#[derive(Debug, thiserror::Error)]
pub enum ClusterFitError {
    /// A workspace capacity is zero or above the `int32` bound.
    #[error("{field} must be between 1 and {maximum}, found {value}")]
    Capacity {
        /// Name of the capacity.
        field: &'static str,
        /// Offending value.
        value: usize,
        /// Largest accepted value.
        maximum: usize,
    },
    /// The iteration count exceeds the `int32` bound.
    #[error("iterations must be between 0 and {maximum}, found {value}")]
    Iterations {
        /// Offending value.
        value: usize,
        /// Largest accepted value.
        maximum: usize,
    },
    /// A call supplied more cells than the workspace capacity.
    #[error("{count} cells exceed the {capacity}-cell max_points capacity")]
    PointCapacity {
        /// Supplied cell count.
        count: usize,
        /// Configured capacity.
        capacity: usize,
    },
    /// The requested sphere count is zero or above the capacity.
    #[error("num_spheres must be between 1 and {capacity}, found {value}")]
    SphereCount {
        /// Offending value.
        value: usize,
        /// Configured capacity.
        capacity: usize,
    },
    /// A scalar argument was NaN or infinite.
    #[error("{field} is not finite: {value}")]
    NonFinite {
        /// Name of the offending value.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
    /// A cell coordinate was NaN or infinite, or its squared length overflowed.
    #[error("cell {index} is not finite: {value}")]
    NonFiniteCell {
        /// Index of the offending cell.
        index: usize,
        /// Offending coordinate or squared length.
        value: f32,
    },
    /// The voxel side length is not positive or has no representable squared
    /// radius.
    #[error("voxel_size must be positive and have a representable float32 squared radius: {value}")]
    VoxelSize {
        /// Offending value, in meters.
        value: f32,
    },
    /// The padding is negative or has no representable radius.
    #[error("padding must be non-negative and representable as a float32 radius: {value}")]
    Padding {
        /// Offending value, in meters.
        value: f32,
    },
    /// A rotation matrix is not orthonormal within `1e-4`.
    #[error(
        "voxel_rotation is not orthonormal: (R^T R)[{row}][{column}] is {value}, expected \
         {expected}"
    )]
    Rotation {
        /// Row of the offending `R^T R` entry.
        row: usize,
        /// Column of the offending `R^T R` entry.
        column: usize,
        /// Computed `R^T R` entry.
        value: f32,
        /// Expected identity entry.
        expected: f32,
    },
    /// A mesh bounding-box volume is zero or not finite, so no pitch can be sized.
    #[error("mesh bounding-box volume must be positive and finite: {volume}")]
    MeshVolume {
        /// Bounding-box volume, in cubic meters.
        volume: f32,
    },
    /// An explicit mesh pitch is not positive and finite.
    #[error("mesh voxel_size must be positive and finite: {value}")]
    MeshPitch {
        /// Offending pitch, in meters.
        value: f32,
    },
    /// The voxel grid of the mesh path is too large or its cell count overflowed.
    #[error("mesh voxel grid of {cells} cells exceeds the {MAX_GRID_POINTS}-cell limit")]
    MeshGridTooLarge {
        /// Requested cell count, or `usize::MAX` when the count overflowed.
        cells: usize,
    },
    /// Voxelization produced no occupied cell, so there is nothing to fit.
    #[error("mesh voxelization produced no occupied cells")]
    MeshEmptyCells,
    /// A workspace `Vec` could not reserve its capacity.
    #[error("failed to reserve {count} {field} entries: {message}")]
    Allocation {
        /// Name of the workspace field.
        field: &'static str,
        /// Number of entries requested.
        count: usize,
        /// Underlying allocator message.
        message: String,
    },
}

/// Reusable cluster sphere fitter with preallocated cell and group workspace.
///
/// Construct once with [`ClusterSphereFitter::new`] for a capacity class, warm
/// it with a representative call, and reuse it. Calls that fit within the
/// configured capacities never grow a workspace `Vec`, and the fit is
/// deterministic for identical input.
#[derive(Debug)]
pub struct ClusterSphereFitter {
    config: ClusterSphereFitConfig,
    /// Copy of the supplied cell centers, in input order.
    points: Vec<[f32; 3]>,
    /// Nearest-seed squared distance of every cell.
    nearest: Vec<f32>,
    /// Per-group accumulator of the Lloyd centroid update.
    sums: Vec<[f32; 3]>,
    /// Per-group cell count of the current Lloyd or enclosure pass.
    counts: Vec<usize>,
    /// Per-group largest squared far-corner distance, `-1` while empty.
    radius_squared: Vec<f32>,
    /// Output slots `[x, y, z, radius]`, length `max_spheres` after a fit.
    spheres: Vec<[f32; 4]>,
    /// Slot index of every cell, used by [`ClusterFitResult::cell_groups`].
    cell_groups: Vec<usize>,
}

impl ClusterSphereFitter {
    /// Allocate the workspace for `config` and build a fitter.
    ///
    /// # Errors
    ///
    /// Returns every error [`ClusterSphereFitConfig::new`] can report, and
    /// [`ClusterFitError::Allocation`] when the capacities cannot be reserved.
    pub fn new(config: ClusterSphereFitConfig) -> Result<Self, ClusterFitError> {
        validate_config(&config)?;
        let mut fitter = Self {
            config,
            points: Vec::new(),
            nearest: Vec::new(),
            sums: Vec::new(),
            counts: Vec::new(),
            radius_squared: Vec::new(),
            spheres: Vec::new(),
            cell_groups: Vec::new(),
        };
        fitter.reserve()?;
        Ok(fitter)
    }

    /// Configured capacity.
    pub fn config(&self) -> ClusterSphereFitConfig {
        self.config
    }

    /// Capacities of the reusable workspace, in `[points, nearest, groups,
    /// cell_groups]` order.
    ///
    /// A successful fit within the configured capacities leaves these values
    /// unchanged, which is how a caller checks that steady-state reuse does not
    /// reallocate.
    pub fn workspace_capacity(&self) -> [usize; 4] {
        [
            self.points.capacity(),
            self.nearest.capacity(),
            self.sums.capacity(),
            self.cell_groups.capacity(),
        ]
    }

    fn reserve(&mut self) -> Result<(), ClusterFitError> {
        reserve(&mut self.points, self.config.max_points, "cell centers")?;
        reserve(&mut self.nearest, self.config.max_points, "nearest")?;
        reserve(&mut self.cell_groups, self.config.max_points, "cell groups")?;
        reserve(&mut self.sums, self.config.max_spheres, "group sums")?;
        reserve(&mut self.counts, self.config.max_spheres, "group counts")?;
        reserve(
            &mut self.radius_squared,
            self.config.max_spheres,
            "group radii",
        )?;
        reserve(&mut self.spheres, self.config.max_spheres, "spheres")?;
        Ok(())
    }

    /// Enclose `points` with up to `num_spheres` variable-radius spheres.
    ///
    /// `points` are cell centers of cubes of side `voxel_size`, all cubes
    /// sharing the rotation `voxel_rotation` whose columns are the cube axes;
    /// `None` means identity (axis-aligned cells). `padding` is added to every
    /// enabled radius in addition to the rounding guard. `num_spheres` defaults
    /// to [`ClusterSphereFitConfig::max_spheres`].
    ///
    /// The returned [`ClusterFitResult`] owns its vectors, so it stays valid
    /// across later calls. The only allocation is one vector of each reported
    /// field with the requested lengths; workspace capacities do not grow.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterFitError::PointCapacity`] when `points` exceeds
    /// `max_points`, [`ClusterFitError::SphereCount`] when `num_spheres` is zero
    /// or above capacity, [`ClusterFitError::NonFiniteCell`] for a non-finite
    /// cell or an overflowing squared length, [`ClusterFitError::VoxelSize`] or
    /// [`ClusterFitError::Padding`] for an unrepresentable scalar, and
    /// [`ClusterFitError::Rotation`] for a non-orthonormal or non-finite
    /// rotation.
    pub fn fit(
        &mut self,
        points: &[[f32; 3]],
        voxel_size: f32,
        num_spheres: Option<usize>,
        voxel_rotation: Option<[[f32; 3]; 3]>,
        padding: f32,
    ) -> Result<ClusterFitResult, ClusterFitError> {
        let count = num_spheres.unwrap_or(self.config.max_spheres);
        if count == 0 || count > self.config.max_spheres {
            return Err(ClusterFitError::SphereCount {
                value: count,
                capacity: self.config.max_spheres,
            });
        }
        if points.len() > self.config.max_points {
            return Err(ClusterFitError::PointCapacity {
                count: points.len(),
                capacity: self.config.max_points,
            });
        }
        if !voxel_size.is_finite() || voxel_size <= 0.0 || voxel_size > maximum_voxel_size() {
            return Err(ClusterFitError::VoxelSize { value: voxel_size });
        }
        if !(0.0..=f32::MAX / 2.0).contains(&padding) {
            return Err(ClusterFitError::Padding { value: padding });
        }
        let rotation = match voxel_rotation {
            Some(rotation) => {
                validate_rotation(&rotation)?;
                rotation
            }
            None => IDENTITY,
        };
        for (index, point) in points.iter().enumerate() {
            for &component in point {
                if !component.is_finite() {
                    return Err(ClusterFitError::NonFiniteCell {
                        index,
                        value: component,
                    });
                }
            }
            let squared = dot3(point, point) * 16.0;
            if !squared.is_finite() {
                return Err(ClusterFitError::NonFiniteCell {
                    index,
                    value: squared,
                });
            }
        }

        self.points.clear();
        self.points.extend_from_slice(points);
        self.cell_groups.clear();
        self.cell_groups.resize(points.len(), 0);

        // Every slot starts disabled, the Python kernel's initial value.
        self.spheres.clear();
        self.spheres.resize(count, [0.0, 0.0, 0.0, -1.0]);
        self.radius_squared.clear();
        self.radius_squared.resize(count, -1.0);
        self.sums.clear();
        self.sums.resize(count, [0.0; 3]);
        self.counts.clear();
        self.counts.resize(count, 0);

        let mut active_count = 0usize;
        if !points.is_empty() {
            let seeds = points.len().min(count);
            self.seed(seeds);
            for _ in 0..self.config.iterations {
                self.update_centers(seeds);
            }
            let half = voxel_size * 0.5;
            self.enclose(seeds, &rotation, half);
            active_count = self.finish(count, padding);
        }

        Ok(ClusterFitResult {
            spheres: self.spheres[..count].to_vec(),
            active_count,
            group_cell_counts: self.counts[..count].to_vec(),
            cell_groups: self.cell_groups.clone(),
        })
    }

    /// Farthest-point seeding of the first `seeds` slots.
    fn seed(&mut self, seeds: usize) {
        let count = self.points.len();
        let mut total = [0.0f32; 3];
        for point in &self.points {
            for (sum, &value) in total.iter_mut().zip(point.iter()) {
                *sum += value;
            }
        }
        let mean = [
            total[0] / count as f32,
            total[1] / count as f32,
            total[2] / count as f32,
        ];
        self.nearest.clear();
        self.nearest.resize(count, 0.0);
        for (index, point) in self.points.iter().enumerate() {
            self.nearest[index] = distance_squared(point, &mean);
        }

        for seed in 0..seeds {
            // The tie break is the smallest index, as in the Warp kernel.
            let mut selected = 0usize;
            let mut farthest = -1.0f32;
            for (index, &value) in self.nearest.iter().enumerate() {
                if value > farthest || (value == farthest && index < selected) {
                    farthest = value;
                    selected = index;
                }
            }
            let center = self.points[selected];
            self.spheres[seed][0] = center[0];
            self.spheres[seed][1] = center[1];
            self.spheres[seed][2] = center[2];
            for (index, point) in self.points.iter().enumerate() {
                let distance = distance_squared(point, &center);
                if seed == 0 {
                    self.nearest[index] = distance;
                } else {
                    self.nearest[index] = self.nearest[index].min(distance);
                }
            }
        }
    }

    /// One Lloyd pass: assign cells, then move every nonempty group to its
    /// centroid.
    fn update_centers(&mut self, seeds: usize) {
        for sum in self.sums.iter_mut() {
            *sum = [0.0; 3];
        }
        for count in self.counts.iter_mut() {
            *count = 0;
        }
        for point in &self.points {
            let group = nearest_group(point, &self.spheres[..seeds]);
            for (sum, &value) in self.sums[group].iter_mut().zip(point.iter()) {
                *sum += value;
            }
            self.counts[group] += 1;
        }
        for (group, &count) in self.counts.iter().enumerate() {
            if count > 0 {
                let cells = count as f32;
                self.spheres[group][0] = self.sums[group][0] / cells;
                self.spheres[group][1] = self.sums[group][1] / cells;
                self.spheres[group][2] = self.sums[group][2] / cells;
            }
        }
    }

    /// Assign cells one last time and reduce the exact far-corner distance.
    fn enclose(&mut self, seeds: usize, rotation: &[[f32; 3]; 3], half: f32) {
        for squared in self.radius_squared.iter_mut() {
            *squared = -1.0;
        }
        for count in self.counts.iter_mut() {
            *count = 0;
        }
        let axes = rotation_columns(rotation);
        for (index, point) in self.points.iter().enumerate() {
            let group = nearest_group(point, &self.spheres[..seeds]);
            self.cell_groups[index] = group;
            self.counts[group] += 1;
            let center = self.spheres[group];
            let delta = [
                point[0] - center[0],
                point[1] - center[1],
                point[2] - center[2],
            ];
            // Columns of the rotation are the cube axes; |p| sums the absolute
            // projection of the cell offset on each axis.
            let mut projected_l1 = 0.0f32;
            for axis in &axes {
                projected_l1 += dot3(&delta, axis).abs();
            }
            let squared = dot3(&delta, &delta) + 3.0 * half * half + 2.0 * half * projected_l1;
            if squared > self.radius_squared[group] {
                self.radius_squared[group] = squared;
            }
        }
    }

    /// Apply the padding and the rounding guard, disabling empty groups.
    fn finish(&mut self, count: usize, padding: f32) -> usize {
        let mut active = 0usize;
        for (group, &squared) in self.radius_squared.iter().take(count).enumerate() {
            if squared >= 0.0 {
                let center = self.spheres[group];
                let scale = (center[0] * center[0] + center[1] * center[1] + center[2] * center[2])
                    .sqrt()
                    .max(1.0);
                self.spheres[group][3] = squared.sqrt() + padding + ROUNDING_GUARD * scale;
                active += 1;
            } else {
                self.spheres[group][3] = -1.0;
            }
        }
        active
    }
}

/// Automatic-pitch mesh fit: the [`ClusterSphereFitter`] applied to cells that
/// cover the mesh surface and its enclosed volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterMeshFitConfig {
    /// Requested output sphere count.
    pub num_spheres: usize,
    /// Number of Lloyd centroid updates; zero keeps the farthest-point seeds.
    pub iterations: usize,
    /// Explicit cube pitch in meters, or `None` for the automatic pitch.
    pub voxel_size: Option<f32>,
}

impl ClusterMeshFitConfig {
    /// Build a mesh fit configuration with the default iteration count and the
    /// automatic pitch.
    ///
    /// # Errors
    ///
    /// Returns [`ClusterFitError::SphereCount`] when `num_spheres` is zero or
    /// above the `int32` bound.
    pub fn new(num_spheres: usize) -> Result<Self, ClusterFitError> {
        if num_spheres == 0 || num_spheres > MAX_CAPACITY {
            return Err(ClusterFitError::SphereCount {
                value: num_spheres,
                capacity: MAX_CAPACITY,
            });
        }
        Ok(Self {
            num_spheres,
            iterations: 8,
            voxel_size: None,
        })
    }
}

/// Result of [`cluster_fit_mesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterMeshFitResult {
    /// The sphere fit over the occupied cells.
    pub fit: ClusterFitResult,
    /// Cube pitch used for the cell grid, in meters.
    pub voxel_size: f32,
    /// Bounding-box cell counts `[x, y, z]` of the grid.
    pub grid: [usize; 3],
    /// Centers of the occupied cells, in the mesh frame and in grid order. They
    /// are the exact input of [`Self::fit`], so a caller can audit coverage.
    pub cells: Vec<[f32; 3]>,
}

/// Fit cluster spheres to `mesh` through its occupied voxel cells.
///
/// The mesh surface is voxelized at `config.voxel_size`, or at the automatic
/// pitch when that is `None`: `max(cbrt(bounding_box_volume / target), longest
/// axis / 128)` with `target = max(4096, 8 * num_spheres)`. More requested
/// spheres therefore never coarsen the pitch, and the longest axis stays at
/// approximately 128 cells. Every cell that the surface touches or that the
/// surface encloses is occupied; the enclosed volume comes from a six-connected
/// flood fill of the complement from the grid boundary, so a closed cavity is
/// filled as trimesh's `fill()` does.
///
/// Sphere centers and radii are in the mesh frame, and no mesh pose is applied.
///
/// # Errors
///
/// Returns [`ClusterFitError::SphereCount`] for an invalid sphere count,
/// [`ClusterFitError::Iterations`] for an iteration count above `i32::MAX`,
/// [`ClusterFitError::MeshVolume`] when the mesh bounds have no volume,
/// [`ClusterFitError::MeshPitch`] for an explicit pitch that is not positive and
/// finite, [`ClusterFitError::MeshGridTooLarge`] when the grid exceeds
/// [`MAX_GRID_POINTS`], [`ClusterFitError::Allocation`] when the cell, flood-fill,
/// or center workspace cannot be reserved (a legal grid can still be too large
/// for the allocator, and that failure is reported rather than aborting),
/// [`ClusterFitError::MeshEmptyCells`] when voxelization finds no cell, and every
/// error [`ClusterSphereFitter::fit`] can report.
pub fn cluster_fit_mesh(
    mesh: &TriangleMesh,
    config: ClusterMeshFitConfig,
) -> Result<ClusterMeshFitResult, ClusterFitError> {
    if config.num_spheres == 0 || config.num_spheres > MAX_CAPACITY {
        return Err(ClusterFitError::SphereCount {
            value: config.num_spheres,
            capacity: MAX_CAPACITY,
        });
    }
    if config.iterations > MAX_CAPACITY {
        return Err(ClusterFitError::Iterations {
            value: config.iterations,
            maximum: MAX_CAPACITY,
        });
    }

    let [lower, upper] = mesh.bounds();
    let extents = [
        upper[0] - lower[0],
        upper[1] - lower[1],
        upper[2] - lower[2],
    ];
    let volume = extents[0] * extents[1] * extents[2];
    if !volume.is_finite() || volume <= 0.0 {
        return Err(ClusterFitError::MeshVolume { volume });
    }
    let pitch = match config.voxel_size {
        Some(value) => {
            if !value.is_finite() || value <= 0.0 {
                return Err(ClusterFitError::MeshPitch { value });
            }
            value
        }
        None => {
            let target = TARGET_GRID_CELLS.max(CELLS_PER_SPHERE.saturating_mul(config.num_spheres));
            let volume_pitch = (volume / target as f32).cbrt();
            let longest = extents[0].max(extents[1]).max(extents[2]);
            let pitch = volume_pitch.max(longest / MAX_CELLS_PER_AXIS);
            if !pitch.is_finite() || pitch <= 0.0 {
                return Err(ClusterFitError::MeshPitch { value: pitch });
            }
            pitch
        }
    };

    let grid = [
        axis_count(extents[0], pitch),
        axis_count(extents[1], pitch),
        axis_count(extents[2], pitch),
    ];
    let cells = grid[0]
        .checked_mul(grid[1])
        .and_then(|value| value.checked_mul(grid[2]))
        .ok_or(ClusterFitError::MeshGridTooLarge { cells: usize::MAX })?;
    if cells > MAX_GRID_POINTS {
        return Err(ClusterFitError::MeshGridTooLarge { cells });
    }

    let [nx, ny, nz] = grid;
    let stride_yz = ny * nz;
    // Every workspace vector of this path is reserved fallibly: a legal grid can
    // still exceed what the allocator grants, and that must be a typed error
    // rather than an abort. `surface`, `outside`, `queue`, and `centers` each
    // hold at most one entry per cell.
    let mut surface: Vec<bool> = try_new_vec(cells, false, "surface")?;
    for index in 0..mesh.triangle_count() {
        let Some(corners) = mesh.triangle(index) else {
            continue;
        };
        let ranges = cell_ranges(corners, lower, pitch, grid);
        for x in ranges[0].clone() {
            for y in ranges[1].clone() {
                for z in ranges[2].clone() {
                    let center = cell_center(lower, pitch, x, y, z);
                    if triangle_overlaps_cell(corners, center, pitch * 0.5) {
                        surface[index_of(x, y, z, stride_yz, nz)] = true;
                    }
                }
            }
        }
    }

    // Flood the complement of the surface from the grid boundary; any
    // unreached non-surface cell is enclosed volume.
    let mut outside: Vec<bool> = try_new_vec(cells, false, "outside")?;
    let mut queue: Vec<usize> = try_with_capacity(cells, "queue")?;
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                let boundary =
                    x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz;
                if boundary {
                    seed_flood(
                        index_of(x, y, z, stride_yz, nz),
                        &surface,
                        &mut outside,
                        &mut queue,
                    );
                }
            }
        }
    }
    while let Some(index) = queue.pop() {
        let x = index / stride_yz;
        let remainder = index % stride_yz;
        let y = remainder / nz;
        let z = remainder % nz;
        for offset in NEIGHBOR_OFFSETS {
            let neighbor = [
                x as i64 + offset[0],
                y as i64 + offset[1],
                z as i64 + offset[2],
            ];
            if neighbor[0] < 0
                || neighbor[1] < 0
                || neighbor[2] < 0
                || neighbor[0] >= nx as i64
                || neighbor[1] >= ny as i64
                || neighbor[2] >= nz as i64
            {
                continue;
            }
            let neighbor_index = index_of(
                neighbor[0] as usize,
                neighbor[1] as usize,
                neighbor[2] as usize,
                stride_yz,
                nz,
            );
            seed_flood(neighbor_index, &surface, &mut outside, &mut queue);
        }
    }

    let mut centers: Vec<[f32; 3]> = try_with_capacity(cells, "centers")?;
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                let index = index_of(x, y, z, stride_yz, nz);
                if surface[index] || !outside[index] {
                    centers.push(cell_center(lower, pitch, x, y, z));
                }
            }
        }
    }
    if centers.is_empty() {
        return Err(ClusterFitError::MeshEmptyCells);
    }

    let fitter_config =
        ClusterSphereFitConfig::new(centers.len(), config.num_spheres, config.iterations)?;
    let mut fitter = ClusterSphereFitter::new(fitter_config)?;
    let fit = fitter.fit(&centers, pitch, Some(config.num_spheres), None, 0.0)?;
    Ok(ClusterMeshFitResult {
        fit,
        voxel_size: pitch,
        grid,
        cells: centers,
    })
}

fn validate_config(config: &ClusterSphereFitConfig) -> Result<(), ClusterFitError> {
    for (field, value) in [
        ("max_points", config.max_points),
        ("max_spheres", config.max_spheres),
    ] {
        if value == 0 || value > MAX_CAPACITY {
            return Err(ClusterFitError::Capacity {
                field,
                value,
                maximum: MAX_CAPACITY,
            });
        }
    }
    if config.iterations > MAX_CAPACITY {
        return Err(ClusterFitError::Iterations {
            value: config.iterations,
            maximum: MAX_CAPACITY,
        });
    }
    Ok(())
}

fn reserve<T>(
    workspace: &mut Vec<T>,
    count: usize,
    field: &'static str,
) -> Result<(), ClusterFitError> {
    workspace.clear();
    workspace
        .try_reserve_exact(count)
        .map_err(|error| ClusterFitError::Allocation {
            field,
            count,
            message: error.to_string(),
        })
}

/// Build a `Vec<T>` with `count` copies of `fill`, reporting a failed reservation
/// as [`ClusterFitError::Allocation`] instead of aborting.
fn try_new_vec<T: Clone>(
    count: usize,
    fill: T,
    field: &'static str,
) -> Result<Vec<T>, ClusterFitError> {
    let mut values = Vec::new();
    reserve(&mut values, count, field)?;
    values.resize(count, fill);
    Ok(values)
}

/// Build a `Vec<T>` with room for `count` entries, reporting a failed
/// reservation as [`ClusterFitError::Allocation`] instead of aborting.
fn try_with_capacity<T>(count: usize, field: &'static str) -> Result<Vec<T>, ClusterFitError> {
    let mut values = Vec::new();
    reserve(&mut values, count, field)?;
    Ok(values)
}

/// Largest voxel side whose squared radius stays representable, `sqrt(f32::MAX
/// / 16)` as in the Python validation.
fn maximum_voxel_size() -> f32 {
    (f32::MAX / 16.0).sqrt()
}

/// Check that every entry is finite and that `R^T R` is the identity within
/// [`ORTHONORMAL_TOLERANCE`].
fn validate_rotation(rotation: &[[f32; 3]; 3]) -> Result<(), ClusterFitError> {
    for entries in rotation {
        for &value in entries {
            if !value.is_finite() {
                return Err(ClusterFitError::NonFinite {
                    field: "voxel_rotation",
                    value,
                });
            }
        }
    }
    for (row, entries) in rotation.iter().enumerate() {
        for (column, _) in entries.iter().enumerate() {
            let mut dot = 0.0f32;
            for axis_row in rotation {
                dot += axis_row[row] * axis_row[column];
            }
            let expected = if row == column { 1.0 } else { 0.0 };
            if (dot - expected).abs() > ORTHONORMAL_TOLERANCE {
                return Err(ClusterFitError::Rotation {
                    row,
                    column,
                    value: dot,
                    expected,
                });
            }
        }
    }
    Ok(())
}

fn rotation_columns(rotation: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [rotation[0][0], rotation[1][0], rotation[2][0]],
        [rotation[0][1], rotation[1][1], rotation[2][1]],
        [rotation[0][2], rotation[1][2], rotation[2][2]],
    ]
}

fn dot3(first: &[f32; 3], second: &[f32; 3]) -> f32 {
    first[0] * second[0] + first[1] * second[1] + first[2] * second[2]
}

fn distance_squared(point: &[f32; 3], center: &[f32; 3]) -> f32 {
    let delta = [
        point[0] - center[0],
        point[1] - center[1],
        point[2] - center[2],
    ];
    dot3(&delta, &delta)
}

/// Nearest center of `centers` with a smallest-index tie break.
fn nearest_group(point: &[f32; 3], centers: &[[f32; 4]]) -> usize {
    let mut selected = 0usize;
    let mut nearest = f32::INFINITY;
    for (index, center) in centers.iter().enumerate() {
        let distance = [
            point[0] - center[0],
            point[1] - center[1],
            point[2] - center[2],
        ];
        let squared = dot3(&distance, &distance);
        if squared < nearest {
            selected = index;
            nearest = squared;
        }
    }
    selected
}

/// Whether all eight corners of a rotated cube are inside the group sphere.
fn cube_is_contained(
    cell: [f32; 3],
    center: [f32; 3],
    half: f32,
    axes: &[[f32; 3]; 3],
    radius: f32,
) -> bool {
    for bits in 0u32..8 {
        let mut corner = cell;
        for (axis, &column) in axes.iter().enumerate() {
            let sign = if bits & (1 << axis) == 0 { -1.0 } else { 1.0 };
            let offset = half * sign;
            for (value, &component) in corner.iter_mut().zip(column.iter()) {
                *value += offset * component;
            }
        }
        let delta = [
            corner[0] - center[0],
            corner[1] - center[1],
            corner[2] - center[2],
        ];
        if dot3(&delta, &delta).sqrt() > radius {
            return false;
        }
    }
    true
}

/// Per-axis cell count of a grid whose pitch is at most the extent.
fn axis_count(extent: f32, pitch: f32) -> usize {
    let ratio = extent / pitch - AXIS_TOLERANCE;
    let count = if ratio <= 1.0 { 1.0 } else { ratio.ceil() };
    count.max(1.0) as usize
}

fn index_of(x: usize, y: usize, z: usize, stride_yz: usize, nz: usize) -> usize {
    (x * stride_yz) + (y * nz) + z
}

fn cell_center(lower: [f32; 3], pitch: f32, x: usize, y: usize, z: usize) -> [f32; 3] {
    [
        lower[0] + (x as f32 + 0.5) * pitch,
        lower[1] + (y as f32 + 0.5) * pitch,
        lower[2] + (z as f32 + 0.5) * pitch,
    ]
}

/// Cell index ranges of a triangle, expanded by one cell on each side before
/// clamping, so no cell touched by the triangle is skipped by the bounds alone.
fn cell_ranges(
    corners: [Vec3; 3],
    lower: [f32; 3],
    pitch: f32,
    grid: [usize; 3],
) -> [std::ops::Range<usize>; 3] {
    let mut ranges = [0usize..0usize, 0usize..0usize, 0usize..0usize];
    for (range, axis) in ranges.iter_mut().zip(0..3) {
        let cells = grid[axis];
        let mut minimum = corners[0].to_array()[axis];
        let mut maximum = minimum;
        for corner in &corners[1..] {
            let value = corner.to_array()[axis];
            minimum = minimum.min(value);
            maximum = maximum.max(value);
        }
        let low = ((minimum - lower[axis]) / pitch - 0.5).floor();
        let high = ((maximum - lower[axis]) / pitch - 0.5).ceil();
        let start = (low as i64 - 1).clamp(0, cells as i64 - 1) as usize;
        let end = (high as i64 + 2).clamp(start as i64 + 1, cells as i64) as usize;
        *range = start..end;
    }
    ranges
}

fn seed_flood(index: usize, surface: &[bool], outside: &mut [bool], queue: &mut Vec<usize>) {
    if surface[index] || outside[index] {
        return;
    }
    outside[index] = true;
    queue.push(index);
}

/// Separating-axis test between a triangle and an axis-aligned cube.
///
/// The three box axes, the triangle normal, and the nine edge-cross-box-axis
/// directions are the complete axis set of a triangle-box test. A degenerate
/// direction is skipped, which can only report an overlap that does not exist,
/// never miss one.
fn triangle_overlaps_cell(corners: [Vec3; 3], center: [f32; 3], half: f32) -> bool {
    let center = Vec3::from_array(center).unwrap_or(Vec3::ZERO);
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        if separated_along(&corners, center, axis, half) {
            return false;
        }
    }
    let edges = [
        corners[1] - corners[0],
        corners[2] - corners[1],
        corners[0] - corners[2],
    ];
    let normal = edges[0].cross(edges[1]);
    if normal.norm_squared() > 0.0 && separated_along(&corners, center, normal, half) {
        return false;
    }
    for edge in edges {
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            let direction = edge.cross(axis);
            if direction.norm_squared() > 0.0 && separated_along(&corners, center, direction, half)
            {
                return false;
            }
        }
    }
    true
}

/// Whether the projections of the triangle and the cube onto `axis` are disjoint.
fn separated_along(corners: &[Vec3; 3], center: Vec3, axis: Vec3, half: f32) -> bool {
    let mut minimum = corners[0].dot(axis);
    let mut maximum = minimum;
    for corner in &corners[1..] {
        let value = corner.dot(axis);
        minimum = minimum.min(value);
        maximum = maximum.max(value);
    }
    // The cube extent projection is half * sum of |axis components|.
    let cube_half = half * (axis.x().abs() + axis.y().abs() + axis.z().abs());
    let cube_center = center.dot(axis);
    // Exact-touch cases are classified as overlapping: the projection of a
    // triangle that lies on a cell boundary plane must not be rounded apart by
    // the different summation paths of the triangle and the cube.
    let scale = cube_half
        .abs()
        .max(cube_center.abs())
        .max(minimum.abs())
        .max(maximum.abs())
        .max(1.0);
    let tolerance = 8.0 * f32::EPSILON * scale;
    minimum > cube_center + cube_half + tolerance || maximum < cube_center - cube_half - tolerance
}

#[cfg(test)]
mod tests {
    use super::{ClusterFitError, try_new_vec, try_with_capacity};

    #[test]
    fn mesh_workspace_reservations_report_allocation_failure() {
        // A legal but unsatisfiable reservation must surface as the typed
        // `Allocation` error instead of aborting the process. The count is
        // larger than the address space, so the allocator rejects it without
        // allocating anything.
        let surface = try_new_vec::<bool>(usize::MAX, false, "surface");
        assert!(
            matches!(
                surface,
                Err(ClusterFitError::Allocation {
                    field: "surface",
                    count: usize::MAX,
                    ..
                })
            ),
            "a failed surface reservation is an Allocation error: {surface:?}"
        );

        let centers = try_with_capacity::<[f32; 3]>(usize::MAX, "centers");
        assert!(
            matches!(
                centers,
                Err(ClusterFitError::Allocation {
                    field: "centers",
                    count: usize::MAX,
                    ..
                })
            ),
            "a failed centers reservation is an Allocation error: {centers:?}"
        );
    }

    #[test]
    fn mesh_workspace_reservations_succeed_within_reach() {
        // The same helpers allocate ordinary workspaces, so the fallible path is
        // not restricted to the failure case.
        let filled = try_new_vec(3, false, "surface").expect("three booleans allocate");
        assert_eq!(filled, vec![false; 3]);
        let empty = try_with_capacity::<usize>(4, "queue").expect("four indices allocate");
        assert!(empty.is_empty());
        assert!(empty.capacity() >= 4);
    }
}
