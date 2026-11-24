// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schemas of the robot export manifests and of the fixture index that records
//! their checksums.
//!
//! The manifests mirror `cpp_runtime/robot/tools/export_robot_aot.py` (plus the
//! MPC weight and mapper exporters). Each one parses into a typed header for the
//! fields the runtime consumes; every other field is kept verbatim in `extra` so
//! a schema revision that only adds fields still loads.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{DeserializeOwned, Error as _};
use serde::{Deserialize, Serialize};

use crate::error::ArtifactError;

/// Schema version of `robot_kinematics_manifest.json` this crate implements.
pub const KINEMATICS_SCHEMA_VERSION: u32 = 1;
/// Schema version of `robot_ik_manifest.json` this crate implements.
pub const IK_SCHEMA_VERSION: u32 = 20;
/// Schema version of `robot_rollout_manifest.json` this crate implements.
pub const ROLLOUT_SCHEMA_VERSION: u32 = 1;
/// Schema version of `robot_trajopt_manifest.json` this crate implements.
pub const TRAJOPT_SCHEMA_VERSION: u32 = 25;
/// Schema version of `robot_rrt_manifest.json` this crate implements.
pub const RRT_SCHEMA_VERSION: u32 = 9;
/// Schema version of `robot_motion_manifest.json` this crate implements.
pub const MOTION_SCHEMA_VERSION: u32 = 10;
/// Schema version of `robot_mpc_manifest.json` this crate implements.
pub const MPC_SCHEMA_VERSION: u32 = 2;
/// Schema version of `mapper_aot_manifest.json` this crate implements.
pub const MAPPER_SCHEMA_VERSION: u32 = 2;

/// Value of `KernelMetadata::kind` that marks an entry without device code.
pub const KERNEL_KIND_FIXTURE: &str = "fixture";

/// The eight robot manifests a runtime consumes, one file each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ManifestKind {
    /// Forward kinematics, link/joint maps, and collision-sphere ownership.
    Kinematics,
    /// Multi-seed inverse kinematics settings and seeds.
    Ik,
    /// Recursive Newton-Euler dynamics profiles.
    Rollout,
    /// Trajectory optimization settings and B-spline bases.
    Trajopt,
    /// Bidirectional RRT capacities and samples.
    Rrt,
    /// Seed-path fitting bases for the composed planner.
    Motion,
    /// Model-predictive-control cost weights.
    Mpc,
    /// Volumetric mapper configuration and kernel table.
    Mapper,
}

impl ManifestKind {
    /// Every manifest this loader requires, in dependency order.
    pub const ALL: [ManifestKind; 8] = [
        Self::Kinematics,
        Self::Ik,
        Self::Rollout,
        Self::Trajopt,
        Self::Rrt,
        Self::Motion,
        Self::Mpc,
        Self::Mapper,
    ];

    /// Key used by the artifact index for this manifest.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Kinematics => "kinematics",
            Self::Ik => "ik",
            Self::Rollout => "rollout",
            Self::Trajopt => "trajopt",
            Self::Rrt => "rrt",
            Self::Motion => "motion",
            Self::Mpc => "mpc",
            Self::Mapper => "mapper",
        }
    }

    /// Manifest file name inside an artifact directory.
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::Kinematics => "robot_kinematics_manifest.json",
            Self::Ik => "robot_ik_manifest.json",
            Self::Rollout => "robot_rollout_manifest.json",
            Self::Trajopt => "robot_trajopt_manifest.json",
            Self::Rrt => "robot_rrt_manifest.json",
            Self::Motion => "robot_motion_manifest.json",
            Self::Mpc => "robot_mpc_manifest.json",
            Self::Mapper => "mapper_aot_manifest.json",
        }
    }

    /// Schema version implemented by this crate.
    pub const fn expected_schema_version(self) -> u32 {
        match self {
            Self::Kinematics => KINEMATICS_SCHEMA_VERSION,
            Self::Ik => IK_SCHEMA_VERSION,
            Self::Rollout => ROLLOUT_SCHEMA_VERSION,
            Self::Trajopt => TRAJOPT_SCHEMA_VERSION,
            Self::Rrt => RRT_SCHEMA_VERSION,
            Self::Motion => MOTION_SCHEMA_VERSION,
            Self::Mpc => MPC_SCHEMA_VERSION,
            Self::Mapper => MAPPER_SCHEMA_VERSION,
        }
    }

    /// Manifest [`Self::key`] names: the manifest that owns an artifact-index key.
    pub fn from_key(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.key() == key)
    }
}

impl fmt::Display for ManifestKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Kinematics => "kinematics",
            Self::Ik => "IK",
            Self::Rollout => "rollout",
            Self::Trajopt => "TrajOpt",
            Self::Rrt => "RRT",
            Self::Motion => "motion",
            Self::Mpc => "MPC",
            Self::Mapper => "mapper",
        };
        write!(formatter, "{label} manifest")
    }
}

/// A manifest that can be version-checked, validated, and written back out.
pub trait ArtifactManifest: DeserializeOwned + Serialize {
    /// Manifest this type parses.
    const KIND: ManifestKind;

    /// `schema_version` declared by the parsed document.
    fn schema_version(&self) -> u32;

    /// Check the manifest's dimensions, duplicates, and tensor shapes.
    fn validate(&self) -> Result<(), ArtifactError>;
}

/// Element dtype of a raw tensor file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DType {
    /// `float32`.
    F32,
    /// `int32`.
    I32,
    /// `int16`.
    I16,
    /// `int8`.
    I8,
    /// `uint32`.
    U32,
}

impl DType {
    /// Map the manifest's dtype name to a variant.
    pub fn from_name(name: &str) -> Result<Self, ArtifactError> {
        match name {
            "float32" => Ok(Self::F32),
            "int32" => Ok(Self::I32),
            "int16" => Ok(Self::I16),
            "int8" => Ok(Self::I8),
            "uint32" => Ok(Self::U32),
            other => Err(ArtifactError::UnsupportedDtype {
                dtype: other.to_owned(),
            }),
        }
    }

    /// Manifest name of this dtype.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::I32 => "int32",
            Self::I16 => "int16",
            Self::I8 => "int8",
            Self::U32 => "uint32",
        }
    }

    /// Bytes per element.
    pub const fn size_bytes(self) -> u64 {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I16 => 2,
            Self::I8 => 1,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl<'de> Deserialize<'de> for DType {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Self::from_name(&name).map_err(D::Error::custom)
    }
}

impl Serialize for DType {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

/// One raw tensor file declared by a manifest.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct TensorSpec {
    /// File name relative to the artifact directory.
    pub file: String,
    /// Element dtype.
    pub dtype: DType,
    /// Row-major shape; an empty shape is a scalar.
    pub shape: Vec<u64>,
    /// Payload length in bytes.
    pub bytes: u64,
}

impl TensorSpec {
    /// Number of elements implied by `shape`, saturating on overflow.
    ///
    /// [`Self::validate`] rejects an overflowing shape instead of reporting the
    /// saturated count.
    pub fn element_count(&self) -> u64 {
        self.shape
            .iter()
            .fold(1u64, |count, dimension| count.saturating_mul(*dimension))
    }

    /// Number of elements implied by `shape`, or an error when it overflows a `u64`.
    pub fn checked_element_count(&self) -> Result<u64, ArtifactError> {
        self.shape
            .iter()
            .try_fold(1u64, |count, dimension| count.checked_mul(*dimension))
            .ok_or_else(|| ArtifactError::Inconsistent {
                detail: format!(
                    "tensor file `{}` declares shape {:?}, whose element count overflows a u64",
                    self.file, self.shape
                ),
            })
    }

    /// Payload length implied by `shape` and `dtype`, saturating on overflow.
    pub fn expected_bytes(&self) -> u64 {
        self.element_count().saturating_mul(self.dtype.size_bytes())
    }

    /// Require `bytes` to equal the length implied by `shape` and `dtype`.
    pub fn validate(&self) -> Result<(), ArtifactError> {
        let elements = self.checked_element_count()?;
        let expected = elements
            .checked_mul(self.dtype.size_bytes())
            .ok_or_else(|| ArtifactError::Inconsistent {
                detail: format!(
                    "tensor file `{}` declares {elements} elements of {}, which overflows a byte count",
                    self.file, self.dtype
                ),
            })?;
        ensure(expected == self.bytes, || {
            format!(
                "tensor file `{}` declares {} bytes for shape {:?} of {}, which holds {expected} bytes",
                self.file, self.bytes, self.shape, self.dtype
            )
        })
    }
}

/// One kernel entry: load metadata, or a fixture marker with no device code.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct KernelMetadata {
    /// Mangled device symbol.
    pub symbol: String,
    /// Where the kernel came from, for example `fixture_no_cubin`.
    pub source: String,
    /// Cubin file that carries the symbol; absent for fixture entries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cubin: Option<String>,
    /// Symbol expression requested from the compiler, before mangling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_symbol: Option<String>,
    /// Entry kind; fixture entries use [`KERNEL_KIND_FIXTURE`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// Whether the entry is a fixture marker without device code.
    #[serde(default)]
    pub fixture: bool,
    /// CUDA block size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_dim: Option<u32>,
    /// Dynamic shared-memory bytes per block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_memory: Option<u32>,
    /// Remaining per-kernel fields, for example `max_obstacles`.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl KernelMetadata {
    /// Whether this entry is a fixture marker rather than loadable device code.
    pub fn is_fixture(&self) -> bool {
        self.fixture || self.kind.as_deref() == Some(KERNEL_KIND_FIXTURE)
    }

    /// Cubin file that must be loaded for this kernel, if any.
    pub fn cubin(&self) -> Option<&str> {
        self.cubin.as_deref()
    }
}

/// Geometry shared by spline optimization, reference construction, and dense output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct SplineLayout {
    /// Optimized action controls, excluding boundary support.
    pub num_knots: u32,
    /// B-spline degree.
    pub degree: u32,
    /// Native states, including the final endpoint.
    pub native_horizon: u32,
    /// Native samples per spline span.
    pub interpolation_steps: u32,
    /// Native intervals reserved for each stationary boundary span.
    pub padding: u32,
    /// Active native intervals between the stationary boundary spans.
    pub reference_intervals: u32,
}

impl SplineLayout {
    /// Derive the layout `cpp_runtime` and the Python `SplineLayout` agree on.
    ///
    /// `native_horizon = (num_knots + degree + 1) * interpolation_steps + 1`,
    /// `padding = interpolation_steps`, and
    /// `reference_intervals = native_horizon - 2 * padding - 1`.
    /// Returns `None` when the inputs overflow or leave no reference intervals.
    pub fn from_knots(num_knots: u32, degree: u32, interpolation_steps: u32) -> Option<Self> {
        let total_knots = num_knots.checked_add(degree)?.checked_add(1)?;
        let native_horizon = total_knots
            .checked_mul(interpolation_steps)?
            .checked_add(1)?;
        let padding = interpolation_steps;
        let boundary = padding.checked_mul(2)?.checked_add(1)?;
        let reference_intervals = native_horizon.checked_sub(boundary)?;
        Some(Self {
            num_knots,
            degree,
            native_horizon,
            interpolation_steps,
            padding,
            reference_intervals,
        })
    }

    /// Require every field to follow from `num_knots`, `degree`, and `interpolation_steps`.
    pub fn validate(&self) -> Result<(), ArtifactError> {
        let expected = Self::from_knots(self.num_knots, self.degree, self.interpolation_steps);
        ensure(expected == Some(*self), || {
            format!("spline layout {self:?} is not derived from its knots, degree, and steps")
        })
    }
}

/// Per-obstacle-type scene capacities shared by IK, TrajOpt, and RRT.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct SceneCapacities {
    /// Cuboid obstacle slots.
    pub cuboid: u32,
    /// Capsule obstacle slots.
    pub capsule: u32,
    /// Cylinder obstacle slots.
    pub cylinder: u32,
    /// Mesh obstacle slots.
    pub mesh: u32,
    /// Voxel-grid slots.
    pub voxel: u32,
}

/// Quasi-Newton settings an IK or TrajOpt manifest records.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct OptimizerSettings {
    /// Optimizer iterations per solve; IK manifests only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_iterations: Option<u32>,
    /// Cost-convergence epsilon.
    pub epsilon: f32,
    /// First line-search step scale.
    pub initial_step_scale: f32,
    /// Armijo sufficient-decrease threshold.
    pub armijo_threshold: f32,
    /// Line-search curvature threshold.
    pub curvature_threshold: f32,
    /// Iteration that triggers convergence checks.
    pub convergence_iteration: u32,
    /// Absolute cost-improvement threshold.
    pub cost_delta_threshold: f32,
    /// Relative cost-improvement threshold.
    pub cost_relative_threshold: f32,
    /// Tool-position cost weight; IK manifests only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_weight: Option<f32>,
    /// Tool-orientation cost weight; IK manifests only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub orientation_weight: Option<f32>,
}

/// `robot_kinematics_manifest.json`, schema version 1.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct KinematicsManifest {
    /// Schema version.
    pub schema_version: u32,
    /// Export target, for example `sm_90` or `fixture`.
    pub arch: String,
    /// Link the robot model measures poses from.
    pub base_link: String,
    /// Link names in link-index order.
    pub link_names: Vec<String>,
    /// Active joint names in joint-index order.
    pub joint_names: Vec<String>,
    /// Tool-frame link names in tool-frame order.
    pub tool_frames: Vec<String>,
    /// Link count including attached-object slots.
    pub num_links: u32,
    /// Active joint count.
    pub num_dof: u32,
    /// Tool-frame count.
    pub num_tool_frames: u32,
    /// Radians added to each joint limit.
    pub joint_position_limit_expansion_radians: f32,
    /// Raw tensors keyed by tensor name.
    pub tensors: BTreeMap<String, TensorSpec>,
    /// Fused forward-kinematics kernel.
    pub kernel: KernelMetadata,
    /// Remaining manifest fields, for example `source` and `target_device`.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// `robot_ik_manifest.json`, schema version 20.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct IkManifest {
    /// Schema version.
    pub schema_version: u32,
    /// Export target.
    pub arch: String,
    /// Link count.
    pub num_links: u32,
    /// Active joint count.
    pub num_dof: u32,
    /// Tool-frame count.
    pub num_tool_frames: u32,
    /// Collision-sphere count.
    pub num_spheres: u32,
    /// Residual count of one goalset solve.
    pub num_residuals: u32,
    /// Batched seed capacity.
    pub max_seeds: u32,
    /// Seeded sample count written to `seed_positions`.
    pub num_seed_samples: u32,
    /// Goalset capacity.
    pub max_goalset: u32,
    /// Ignored self-collision pairs.
    pub num_self_collision_pairs: u32,
    /// Rollout history length.
    pub history: u32,
    /// Line-search step count.
    pub num_line_search: u32,
    /// Quasi-Newton settings.
    pub optimizer: OptimizerSettings,
    /// Scene capacities the kernels were compiled for.
    pub scene_capacities: SceneCapacities,
    /// Raw tensors keyed by tensor name.
    pub tensors: BTreeMap<String, TensorSpec>,
    /// Kernels keyed by role.
    pub kernels: BTreeMap<String, KernelMetadata>,
    /// Remaining manifest fields.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One Newton-Euler profile: per-state cache size and its two kernels.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RolloutProfile {
    /// Floats of dynamics cache per link.
    pub cache_floats_per_link: u32,
    /// Threads per batched problem.
    pub threads_per_batch: u32,
    /// Kernels keyed by direction, for example `forward` and `backward`.
    pub kernels: BTreeMap<String, KernelMetadata>,
    /// Remaining profile fields.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// `robot_rollout_manifest.json`, schema version 1.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RolloutManifest {
    /// Schema version.
    pub schema_version: u32,
    /// Export target.
    pub arch: String,
    /// Active joint count.
    pub num_dof: u32,
    /// Dynamics-chain link count.
    pub num_links: u32,
    /// Link count before the active chain was selected.
    pub num_original_links: u32,
    /// Kinematic-tree level count.
    pub num_levels: u32,
    /// Links per level in the exported level map.
    pub level_link_indices: u32,
    /// Raw tensors keyed by tensor name.
    pub tensors: BTreeMap<String, TensorSpec>,
    /// Per-task profiles keyed by task, for example `ik` and `rrt`.
    pub profiles: BTreeMap<String, RolloutProfile>,
    /// Forward-only profiles; shape varies by exporter, so it stays raw.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// `robot_trajopt_manifest.json`, schema version 25.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TrajoptManifest {
    /// Schema version.
    pub schema_version: u32,
    /// Export target.
    pub arch: String,
    /// Active joint count.
    pub num_dof: u32,
    /// Link count.
    pub num_links: u32,
    /// Tool-frame count.
    pub num_tool_frames: u32,
    /// Collision-sphere count.
    pub num_spheres: u32,
    /// Ignored self-collision pairs.
    pub num_self_collision_pairs: u32,
    /// Spline control count.
    pub num_knots: u32,
    /// Native trajectory states.
    pub trajectory_steps: u32,
    /// B-spline degree; must equal the layout degree.
    pub spline_degree: u32,
    /// Shared spline geometry.
    pub spline_layout: SplineLayout,
    /// Batched seed capacity.
    pub max_seeds: u32,
    /// Rollout history length.
    pub history: u32,
    /// Line-search step count.
    pub num_line_search: u32,
    /// Nominal knot timestep, seconds.
    pub base_dt: f32,
    /// Smallest supported knot timestep, seconds.
    pub minimum_dt: f32,
    /// Largest supported knot timestep, seconds.
    pub maximum_dt: f32,
    /// Dense-output timestep, seconds.
    pub interpolation_dt: f32,
    /// Dense-output capacity.
    pub interpolation_buffer_size: u32,
    /// Dense-output capacity required by this layout.
    pub minimum_interpolation_buffer_size: u32,
    /// Quasi-Newton settings.
    pub optimizer: OptimizerSettings,
    /// Scene capacities the kernels were compiled for.
    pub scene_capacities: SceneCapacities,
    /// Raw tensors keyed by tensor name.
    pub tensors: BTreeMap<String, TensorSpec>,
    /// Kernels keyed by role.
    pub kernels: BTreeMap<String, KernelMetadata>,
    /// Remaining manifest fields.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// `robot_rrt_manifest.json`, schema version 9.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RrtManifest {
    /// Schema version.
    pub schema_version: u32,
    /// Export target.
    pub arch: String,
    /// Active joint count.
    pub num_dof: u32,
    /// Link count.
    pub num_links: u32,
    /// Tool-frame count.
    pub num_tool_frames: u32,
    /// Collision-sphere count.
    pub num_spheres: u32,
    /// Ignored self-collision pairs.
    pub num_self_collision_pairs: u32,
    /// Samples drawn per iteration.
    pub samples_per_iteration: u32,
    /// Iteration budget.
    pub max_iterations: u32,
    /// Node budget per tree.
    pub max_nodes_per_tree: u32,
    /// Fixed-length steering steps.
    pub fixed_steer_steps: u32,
    /// Direct-connection steering steps.
    pub direct_steer_steps: u32,
    /// Longest returned path.
    pub max_path_nodes: u32,
    /// Capacity of the `samples` tensor.
    pub sample_buffer_size: u32,
    /// Concurrent planning lanes.
    pub max_batched_lanes: u32,
    /// Longest shortcut path.
    pub shortcut_path_capacity: u32,
    /// States the shortcut search may touch.
    pub shortcut_state_capacity: u32,
    /// Shortcut pair capacity.
    pub shortcut_edge_capacity: u32,
    /// Configuration-space resolution, radians.
    pub cspace_resolution: f32,
    /// Longest extension distance, meters.
    pub max_extension_distance: f32,
    /// Duplicate-state similarity threshold.
    pub similarity_threshold: f32,
    /// Sampler seed.
    pub sampler_seed: u64,
    /// Scene capacities the kernels were compiled for.
    pub scene_capacities: SceneCapacities,
    /// Raw tensors keyed by tensor name.
    pub tensors: BTreeMap<String, TensorSpec>,
    /// Kernels keyed by role.
    pub kernels: BTreeMap<String, KernelMetadata>,
    /// Remaining manifest fields.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// `robot_motion_manifest.json`, schema version 10.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MotionManifest {
    /// Schema version.
    pub schema_version: u32,
    /// Export target.
    pub arch: String,
    /// Active joint count.
    pub num_dof: u32,
    /// Spline control count.
    pub num_knots: u32,
    /// Native trajectory states.
    pub trajectory_steps: u32,
    /// Shared spline geometry; identical to the TrajOpt layout.
    pub spline_layout: SplineLayout,
    /// Native samples per spline span.
    pub interpolation_steps: u32,
    /// Longest RRT path the fitter accepts.
    pub max_rrt_path_nodes: u32,
    /// Batched seed capacity.
    pub max_trajopt_seeds: u32,
    /// Links that may touch a grasp target.
    pub grasp_contact_link_names: Vec<String>,
    /// Seed-fit algorithm name.
    pub fit: String,
    /// Nominal trajectory timestep, seconds.
    pub trajectory_dt: f32,
    /// Timestep floor that avoids division by zero.
    pub dt_epsilon: f32,
    /// IRLS convergence epsilon.
    pub irls_epsilon: f32,
    /// IRLS iterations.
    pub irls_iterations: u32,
    /// Fit regularization.
    pub regularization: f32,
    /// Timing regularization.
    pub timing_regularization: f32,
    /// Trust-region regularization.
    pub trust_region_regularization: f32,
    /// Diagonal scale of the normal operator.
    pub path_diagonal_scale: f32,
    /// Trace of the normal operator.
    pub path_normal_trace: f32,
    /// Raw tensors keyed by tensor name.
    pub tensors: BTreeMap<String, TensorSpec>,
    /// Kernels keyed by role.
    pub kernels: BTreeMap<String, KernelMetadata>,
    /// Remaining manifest fields.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// `robot_mpc_manifest.json`, schema version 2.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MpcManifest {
    /// Schema version.
    pub schema_version: u32,
    /// Start index and length of each cost group inside `weights`.
    pub layout: BTreeMap<String, [u32; 2]>,
    /// Whether regularization weights are retimed with the horizon.
    pub retime_regularization_weights: bool,
    /// Whether cost weights are retimed with the horizon.
    pub retime_weights: bool,
    /// Whether the cost checks swept collision.
    pub swept_collision: bool,
    /// Source configuration path.
    pub source: String,
    /// Scalar cost weights.
    pub weights: Vec<f32>,
    /// Raw tensors keyed by tensor name.
    pub tensors: BTreeMap<String, TensorSpec>,
    /// Remaining manifest fields, for example `source_yaml`.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// `mapper_aot_manifest.json`, schema version 2.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MapperManifest {
    /// Schema version.
    pub schema_version: u32,
    /// Export target.
    pub arch: String,
    /// Warp version the mapper kernels were exported with.
    pub warp_version: String,
    /// Kernels keyed by Warp kernel name.
    pub kernels: BTreeMap<String, KernelMetadata>,
    /// Parallel-banding kernels keyed by pass.
    pub pba: BTreeMap<String, KernelMetadata>,
    /// Raw tensors keyed by tensor name; mapper artifacts currently declare none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tensors: BTreeMap<String, TensorSpec>,
    /// Remaining manifest fields: `config`, `mc_tables`, and `curobo_source_dir`.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl ArtifactManifest for KinematicsManifest {
    const KIND: ManifestKind = ManifestKind::Kinematics;

    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        let kind = ManifestKind::Kinematics;
        ensure(self.num_links as usize == self.link_names.len(), || {
            format!(
                "kinematics manifest declares {} links but names {}",
                self.num_links,
                self.link_names.len()
            )
        })?;
        ensure(self.num_dof as usize == self.joint_names.len(), || {
            format!(
                "kinematics manifest declares {} joints but names {}",
                self.num_dof,
                self.joint_names.len()
            )
        })?;
        ensure(
            self.num_tool_frames as usize == self.tool_frames.len(),
            || {
                format!(
                    "kinematics manifest declares {} tool frames but names {}",
                    self.num_tool_frames,
                    self.tool_frames.len()
                )
            },
        )?;
        ensure(
            self.link_names.iter().any(|name| name == &self.base_link),
            || {
                format!(
                    "kinematics base link `{}` is not in the link list",
                    self.base_link
                )
            },
        )?;
        for tool_frame in &self.tool_frames {
            ensure(
                self.link_names.iter().any(|name| name == tool_frame),
                || format!("kinematics tool frame `{tool_frame}` is not a link"),
            )?;
        }
        let links = u64::from(self.num_links);
        let dofs = u64::from(self.num_dof);
        let shapes = ShapeTable::new(&self.tensors, kind);
        shapes.expect("fixed_transforms", &[links, 3, 4])?;
        shapes.expect("joint_map", &[links])?;
        shapes.expect("link_map", &[links])?;
        shapes.expect("joint_map_type", &[links])?;
        shapes.expect("joint_link_influence_words", &[links, 1])?;
        shapes.expect("link_masses_com", &[links, 4])?;
        shapes.expect("joint_offset_map", &[links * 2])?;
        shapes.expect("tool_frame_map", &[u64::from(self.num_tool_frames)])?;
        shapes.expect("joint_links_data", &[dofs])?;
        shapes.expect("tool_joint_links_data", &[dofs])?;
        shapes.expect("joint_links_offsets", &[dofs + 1])?;
        shapes.expect("tool_joint_links_offsets", &[dofs + 1])?;
        for spec in self.tensors.values() {
            spec.validate()?;
        }
        Ok(())
    }
}

impl ArtifactManifest for IkManifest {
    const KIND: ManifestKind = ManifestKind::Ik;

    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        let kind = ManifestKind::Ik;
        let dofs = u64::from(self.num_dof);
        let spheres = u64::from(self.num_spheres);
        let shapes = ShapeTable::new(&self.tensors, kind);
        shapes.expect("ik_position_bounds", &[2, dofs])?;
        shapes.expect("ik_velocity_bounds", &[2, dofs])?;
        shapes.expect("seed_positions", &[u64::from(self.num_seed_samples), dofs])?;
        shapes.expect("link_spheres", &[1, spheres, 4])?;
        shapes.expect("sphere_collision_mask", &[1, spheres])?;
        shapes.expect("link_sphere_map", &[spheres])?;
        shapes.expect("self_collision_padding", &[spheres])?;
        shapes.expect(
            "self_collision_pairs",
            &[u64::from(self.num_self_collision_pairs), 2],
        )?;
        shapes.expect("ik_cspace_target_dof_weight", &[dofs])?;
        shapes.expect("ik_optimization_step_max", &[dofs])?;
        shapes.expect("ik_line_search_scale", &[u64::from(self.num_line_search)])?;
        for spec in self.tensors.values() {
            spec.validate()?;
        }
        Ok(())
    }
}

impl ArtifactManifest for RolloutManifest {
    const KIND: ManifestKind = ManifestKind::Rollout;

    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        let kind = ManifestKind::Rollout;
        let links = u64::from(self.num_links);
        let original = u64::from(self.num_original_links);
        let dofs = u64::from(self.num_dof);
        let levels = u64::from(self.num_levels) + 1;
        let shapes = ShapeTable::new(&self.tensors, kind);
        shapes.expect("fixed_transforms", &[links, 3, 4])?;
        shapes.expect("link_masses_com", &[links, 4])?;
        shapes.expect("link_inertias", &[links, 8])?;
        shapes.expect("original_link_masses_com", &[original, 4])?;
        shapes.expect("original_link_inertias", &[original, 8])?;
        shapes.expect("external_force_owners", &[original])?;
        shapes.expect("external_force_transforms", &[original, 12])?;
        shapes.expect("effort_bounds", &[2, dofs])?;
        shapes.expect("joint_map", &[dofs])?;
        shapes.expect("joint_map_type", &[dofs])?;
        shapes.expect("link_map", &[dofs])?;
        shapes.expect("chain_map", &[dofs])?;
        shapes.expect("joint_offset_map", &[dofs * 2])?;
        shapes.expect("gravity", &[6])?;
        shapes.expect("level_starts", &[levels])?;
        shapes.expect("level_links", &[levels])?;
        for spec in self.tensors.values() {
            spec.validate()?;
        }
        Ok(())
    }
}

impl ArtifactManifest for TrajoptManifest {
    const KIND: ManifestKind = ManifestKind::Trajopt;

    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        let kind = ManifestKind::Trajopt;
        self.spline_layout.validate()?;
        ensure(self.num_knots == self.spline_layout.num_knots, || {
            format!(
                "TrajOpt manifest declares {} knots but the spline layout declares {}",
                self.num_knots, self.spline_layout.num_knots
            )
        })?;
        ensure(self.spline_degree == self.spline_layout.degree, || {
            format!(
                "TrajOpt manifest declares degree {} but the spline layout declares {}",
                self.spline_degree, self.spline_layout.degree
            )
        })?;
        ensure(
            self.trajectory_steps == self.spline_layout.native_horizon,
            || {
                format!(
                    "TrajOpt manifest declares {} trajectory steps but the spline layout declares {}",
                    self.trajectory_steps, self.spline_layout.native_horizon
                )
            },
        )?;
        ensure(self.minimum_dt <= self.maximum_dt, || {
            format!(
                "TrajOpt timestep range is empty: minimum {} exceeds maximum {}",
                self.minimum_dt, self.maximum_dt
            )
        })?;
        ensure(
            self.interpolation_buffer_size >= self.minimum_interpolation_buffer_size,
            || {
                format!(
                    "TrajOpt interpolation buffer {} is below the layout minimum {}",
                    self.interpolation_buffer_size, self.minimum_interpolation_buffer_size
                )
            },
        )?;
        let dofs = u64::from(self.num_dof);
        let spheres = u64::from(self.num_spheres);
        let shapes = ShapeTable::new(&self.tensors, kind);
        shapes.expect("position_bounds", &[2, dofs])?;
        shapes.expect("velocity_bounds", &[2, dofs])?;
        shapes.expect("acceleration_bounds", &[2, dofs])?;
        shapes.expect("jerk_bounds", &[2, dofs])?;
        shapes.expect("link_spheres", &[1, spheres, 4])?;
        shapes.expect("link_sphere_map", &[spheres])?;
        shapes.expect("self_collision_padding", &[spheres])?;
        shapes.expect(
            "self_collision_pairs",
            &[u64::from(self.num_self_collision_pairs), 2],
        )?;
        shapes.expect("cspace_target_dof_weight", &[dofs])?;
        shapes.expect("line_search_scale", &[u64::from(self.num_line_search)])?;
        for spec in self.tensors.values() {
            spec.validate()?;
        }
        Ok(())
    }
}

impl ArtifactManifest for RrtManifest {
    const KIND: ManifestKind = ManifestKind::Rrt;

    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        let kind = ManifestKind::Rrt;
        ensure(self.shortcut_path_capacity >= 2, || {
            format!(
                "RRT shortcut path capacity {} cannot hold a start and a goal",
                self.shortcut_path_capacity
            )
        })?;
        let derived_edges = (u64::from(self.shortcut_path_capacity) - 1)
            * (u64::from(self.shortcut_path_capacity) - 2)
            / 2;
        ensure(
            derived_edges == u64::from(self.shortcut_edge_capacity),
            || {
                format!(
                    "RRT shortcut edge capacity {} does not match {} pairs for {} path states",
                    self.shortcut_edge_capacity, derived_edges, self.shortcut_path_capacity
                )
            },
        )?;
        let dofs = u64::from(self.num_dof);
        let spheres = u64::from(self.num_spheres);
        let edges = u64::from(self.shortcut_edge_capacity);
        let shapes = ShapeTable::new(&self.tensors, kind);
        shapes.expect("position_lower", &[dofs])?;
        shapes.expect("position_upper", &[dofs])?;
        shapes.expect("distance_weight", &[dofs])?;
        shapes.expect("samples", &[u64::from(self.sample_buffer_size), dofs])?;
        shapes.expect("shortcut_pair_sources", &[edges])?;
        shapes.expect("shortcut_pair_destinations", &[edges])?;
        shapes.expect("link_spheres", &[1, spheres, 4])?;
        shapes.expect("sphere_collision_mask", &[1, spheres])?;
        shapes.expect("link_sphere_map", &[spheres])?;
        shapes.expect("self_collision_padding", &[spheres])?;
        shapes.expect(
            "self_collision_pairs",
            &[u64::from(self.num_self_collision_pairs), 2],
        )?;
        for spec in self.tensors.values() {
            spec.validate()?;
        }
        Ok(())
    }
}

impl ArtifactManifest for MotionManifest {
    const KIND: ManifestKind = ManifestKind::Motion;

    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        let kind = ManifestKind::Motion;
        let layout = self.spline_layout;
        layout.validate()?;
        ensure(self.num_knots == layout.num_knots, || {
            format!(
                "motion manifest declares {} knots but the spline layout declares {}",
                self.num_knots, layout.num_knots
            )
        })?;
        ensure(
            self.interpolation_steps == layout.interpolation_steps,
            || {
                format!(
                    "motion manifest declares {} interpolation steps but the spline layout declares {}",
                    self.interpolation_steps, layout.interpolation_steps
                )
            },
        )?;
        ensure(self.trajectory_steps == layout.native_horizon, || {
            format!(
                "motion manifest declares {} trajectory steps but the spline layout declares {}",
                self.trajectory_steps, layout.native_horizon
            )
        })?;
        let dofs = u64::from(self.num_dof);
        let horizon = u64::from(layout.native_horizon);
        let shapes = ShapeTable::new(&self.tensors, kind);
        let basis = tensor(&self.tensors, kind, "basis_position")?;
        let basis_columns = basis.shape.get(1).copied().unwrap_or_default();
        shapes.expect("basis_position", &[horizon, basis_columns])?;
        shapes.expect("basis_velocity", &[horizon, basis_columns])?;
        shapes.expect("basis_acceleration", &[horizon, basis_columns])?;
        shapes.expect("basis_jerk", &[horizon, basis_columns])?;
        shapes.expect("arc_progress", &[horizon])?;
        shapes.expect("fit_matrix", &[basis_columns, horizon])?;
        shapes.expect("path_normal", &[basis_columns, basis_columns])?;
        shapes.expect("start_coefficient", &[basis_columns])?;
        shapes.expect("start_velocity_coefficient", &[basis_columns])?;
        shapes.expect("start_acceleration_coefficient", &[basis_columns])?;
        shapes.expect("start_jerk_coefficient", &[basis_columns])?;
        shapes.expect("goal_coefficient", &[basis_columns])?;
        shapes.expect("max_velocity", &[dofs])?;
        shapes.expect("max_acceleration", &[dofs])?;
        shapes.expect("max_jerk", &[dofs])?;
        for spec in self.tensors.values() {
            spec.validate()?;
        }
        Ok(())
    }
}

impl ArtifactManifest for MpcManifest {
    const KIND: ManifestKind = ManifestKind::Mpc;

    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        let kind = ManifestKind::Mpc;
        ensure(!self.layout.is_empty(), || {
            "MPC manifest declares no cost-weight layout".to_owned()
        })?;
        let weights = self.weights.len() as u64;
        for (group, [start, count]) in &self.layout {
            let end = u64::from(*start) + u64::from(*count);
            ensure(end <= weights, || {
                format!(
                    "MPC cost group `{group}` spans weights {start}..{end} but only {weights} exist"
                )
            })?;
        }
        ShapeTable::new(&self.tensors, kind).expect("mpc_cost_weights", &[weights])?;
        for spec in self.tensors.values() {
            spec.validate()?;
        }
        Ok(())
    }
}

impl ArtifactManifest for MapperManifest {
    const KIND: ManifestKind = ManifestKind::Mapper;

    fn schema_version(&self) -> u32 {
        self.schema_version
    }

    fn validate(&self) -> Result<(), ArtifactError> {
        ensure(!self.kernels.is_empty(), || {
            "mapper manifest declares no kernels".to_owned()
        })?;
        ensure(self.extra.contains_key("config"), || {
            "mapper manifest declares no configuration".to_owned()
        })?;
        for spec in self.tensors.values() {
            spec.validate()?;
        }
        Ok(())
    }
}

/// One manifest entry of the artifact index.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct IndexManifestEntry {
    /// File name relative to the artifact directory.
    pub file: String,
    /// Schema version the exporter wrote.
    pub schema_version: u32,
    /// SHA-256 of the file.
    pub sha256: String,
}

/// One tensor entry of the artifact index.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct IndexTensorEntry {
    /// Manifest that declares the tensor.
    pub manifest: String,
    /// Tensor name inside that manifest.
    pub name: String,
    /// File name relative to the artifact directory.
    pub file: String,
    /// Element dtype.
    pub dtype: DType,
    /// Row-major shape.
    pub shape: Vec<u64>,
    /// Payload length in bytes.
    pub bytes: u64,
    /// SHA-256 of the file.
    pub sha256: String,
}

/// Kernel policy the index records for the whole artifact.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct KernelPolicy {
    /// Cubins written into the artifact.
    pub cubin_count: u32,
    /// Policy name, for example `fixture`.
    pub policy: String,
}

/// `artifact_fixture.json`: the checksummed index of an export artifact.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ArtifactIndex {
    /// Artifact kind, for example `fixture`.
    pub kind: String,
    /// Index schema version.
    pub fixture_version: u32,
    /// Robot the artifact was exported for.
    pub robot: String,
    /// Manifest entries keyed by [`ManifestKind::key`].
    pub manifests: BTreeMap<String, IndexManifestEntry>,
    /// Schema versions keyed by [`ManifestKind::key`].
    pub schema_versions: BTreeMap<String, u32>,
    /// SHA-256 of every file in the artifact, keyed by file name.
    pub files: BTreeMap<String, String>,
    /// Every tensor any manifest declares.
    pub tensors: Vec<IndexTensorEntry>,
    /// Kernel policy; absent in an index that predates it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernels: Option<KernelPolicy>,
    /// Remaining index fields, for example `provenance` and `notes`.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl ArtifactIndex {
    /// Whether the artifact is a fixture whose kernels carry no device code.
    pub fn is_fixture(&self) -> bool {
        self.kind == "fixture"
    }

    /// Manifest entry for `kind`.
    pub fn manifest_entry(&self, kind: ManifestKind) -> Result<&IndexManifestEntry, ArtifactError> {
        self.manifests
            .get(kind.key())
            .ok_or_else(|| ArtifactError::Inconsistent {
                detail: format!("artifact index has no entry for the {kind}"),
            })
    }

    /// Tensor entry declared by `kind` under `name`.
    pub fn tensor_entry(&self, kind: ManifestKind, name: &str) -> Option<&IndexTensorEntry> {
        self.tensors
            .iter()
            .find(|entry| entry.manifest == kind.key() && entry.name == name)
    }

    /// Require the index to describe the eight manifests this loader implements.
    pub fn validate(&self) -> Result<(), ArtifactError> {
        ensure(!self.robot.is_empty(), || {
            "artifact index names no robot".to_owned()
        })?;
        ensure(self.fixture_version > 0, || {
            "artifact index declares fixture version 0".to_owned()
        })?;
        for kind in ManifestKind::ALL {
            let entry = self.manifest_entry(kind)?;
            ensure(entry.file == kind.file_name(), || {
                format!(
                    "artifact index points the {kind} at `{}` instead of `{}`",
                    entry.file,
                    kind.file_name()
                )
            })?;
            for found in [
                entry.schema_version,
                self.schema_versions
                    .get(kind.key())
                    .copied()
                    .ok_or_else(|| ArtifactError::Inconsistent {
                        detail: format!("artifact index has no schema version for the {kind}"),
                    })?,
            ] {
                if found != kind.expected_schema_version() {
                    return Err(ArtifactError::SchemaMismatch {
                        manifest: kind,
                        expected: kind.expected_schema_version(),
                        found,
                    });
                }
            }
            let indexed = self.file_checksum(&entry.file)?;
            ensure(indexed.eq_ignore_ascii_case(&entry.sha256), || {
                format!(
                    "artifact index records two checksums for `{}`: {indexed} and {}",
                    entry.file, entry.sha256
                )
            })?;
        }
        for entry in &self.tensors {
            ensure(self.manifests.contains_key(&entry.manifest), || {
                format!(
                    "artifact index lists tensor `{}` under unknown manifest `{}`",
                    entry.name, entry.manifest
                )
            })?;
            let indexed = self.file_checksum(&entry.file)?;
            ensure(indexed.eq_ignore_ascii_case(&entry.sha256), || {
                format!(
                    "artifact index records two checksums for `{}`: {indexed} and {}",
                    entry.file, entry.sha256
                )
            })?;
            let expected_bytes = index_tensor_bytes(entry)?;
            ensure(expected_bytes == entry.bytes, || {
                format!(
                    "artifact index declares {} bytes for tensor `{}` of shape {:?} and {}, which holds {expected_bytes} bytes",
                    entry.bytes, entry.name, entry.shape, entry.dtype
                )
            })?;
        }
        Ok(())
    }

    fn file_checksum(&self, file: &str) -> Result<&str, ArtifactError> {
        self.files
            .get(file)
            .map(String::as_str)
            .ok_or_else(|| ArtifactError::Inconsistent {
                detail: format!("artifact index records no checksum for `{file}`"),
            })
    }
}

pub(crate) fn ensure(
    condition: bool,
    detail: impl FnOnce() -> String,
) -> Result<(), ArtifactError> {
    if condition {
        Ok(())
    } else {
        Err(ArtifactError::Inconsistent { detail: detail() })
    }
}

struct ShapeTable<'a> {
    tensors: &'a BTreeMap<String, TensorSpec>,
    kind: ManifestKind,
}

impl<'a> ShapeTable<'a> {
    fn new(tensors: &'a BTreeMap<String, TensorSpec>, kind: ManifestKind) -> Self {
        Self { tensors, kind }
    }

    fn expect(&self, name: &str, expected: &[u64]) -> Result<(), ArtifactError> {
        ensure_shape(tensor(self.tensors, self.kind, name)?, expected, name)
    }
}

fn tensor<'a>(
    tensors: &'a BTreeMap<String, TensorSpec>,
    kind: ManifestKind,
    name: &str,
) -> Result<&'a TensorSpec, ArtifactError> {
    tensors
        .get(name)
        .ok_or_else(|| ArtifactError::UnknownTensor {
            manifest: kind,
            name: name.to_owned(),
        })
}

fn ensure_shape(spec: &TensorSpec, expected: &[u64], name: &str) -> Result<(), ArtifactError> {
    ensure(spec.shape == expected, || {
        format!(
            "tensor `{name}` has shape {:?}, expected {expected:?}",
            spec.shape
        )
    })
}

fn index_tensor_bytes(entry: &IndexTensorEntry) -> Result<u64, ArtifactError> {
    let elements = entry
        .shape
        .iter()
        .try_fold(1u64, |count, dimension| count.checked_mul(*dimension))
        .ok_or_else(|| ArtifactError::Inconsistent {
            detail: format!(
                "artifact index declares shape {:?} for tensor `{}`, whose element count overflows a u64",
                entry.shape, entry.name
            ),
        })?;
    elements
        .checked_mul(entry.dtype.size_bytes())
        .ok_or_else(|| ArtifactError::Inconsistent {
            detail: format!(
                "artifact index declares {elements} elements of {} for tensor `{}`, which overflows a byte count",
                entry.dtype, entry.name
            ),
        })
}
