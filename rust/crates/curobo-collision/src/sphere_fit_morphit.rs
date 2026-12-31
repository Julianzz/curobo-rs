// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MorphIt sphere fitting: Adam refinement of voxel-fit sphere seeds.
//!
//! Ports `curobo/_src/geom/sphere_fit/fit_morphit.py` (Nechyporenko et al.,
//! *MorphIt*, arXiv:2507.14061): [`fit_spheres_to_mesh`](crate::fit_spheres_to_mesh)
//! supplies the seeds, and [`morphit_sphere_fit`] minimizes four losses with
//! Adam for a fixed iteration budget:
//!
//! * **coverage**: interior points not inside any sphere, softened with a
//!   log-sum-exp so every nearby sphere receives gradient;
//! * **protrusion**: sphere-surface points outside the mesh, with a
//!   log-sum-exp across spheres so the worst protrusion dominates;
//! * **tangency**: the gap between a sphere surface and the nearest mesh
//!   surface, encouraging each radius to match its centre's clearance;
//! * **overlap**: pairwise sphere-sphere intersection, which keeps the sphere
//!   budget from being spent twice on one region.
//!
//! Every loss is normalized by the mesh bounding-box diagonal, as in Python,
//! and [`MorphItObjective`] exposes the unweighted loss terms with the gradient
//! of their weighted sum, so the optimizer's objective can be checked directly.
//! Density control runs every [`MorphItConfig::density_control_interval`]
//! iterations in Python's order: prune radii below
//! `radius_threshold_ratio * extent`, then add spheres at poorly covered
//! interior points up to `max_spheres`, reinitializing Adam when the set
//! changes. A smaller final prune removes whatever shrank below the threshold.
//!
//! # Determinism
//!
//! The Python optimizer samples interior points and sphere-surface directions
//! at random. This port substitutes deterministic sample sets: the Halton
//! interior samples the fit metrics already use (`fit_morphit.py`'s
//! half volume / half surface-inset set becomes that single interior set) and a
//! Fibonacci sphere of directions. Ordered loops fix every accumulation order,
//! so the same mesh and configuration always produce the same spheres, losses,
//! and metrics.
//!
//! # Non-watertight meshes
//!
//! Python leaves non-watertight meshes as triangle soups ("Warp SDF queries
//! handle triangle soups correctly") and only falls back to the bounding-box
//! volume for the volume ratio. This port does the same: the fit runs on the
//! closest-triangle winding sign, and a non-watertight mesh is fit normally with
//! [`MorphItWarning::NotWatertight`] in [`MorphItResult::warnings`]. No error is
//! raised and no mesh is silently replaced.
//!
//! # Scope
//!
//! The Python MorphIt entry point also supports a clip-plane loss and the
//! `fit_spheres.py` fallback chain. The clip plane belongs to the robot builder
//! that requests it, and the fallback chain is composed from this fitter and
//! [`fit_spheres_to_mesh`](crate::fit_spheres_to_mesh) by its caller, so neither
//! is part of this port.

use curobo_model::CollisionSphere;
use curobo_types::Vec3;

use crate::mesh::TriangleMesh;
use crate::sphere_fit::{
    SphereFitConfig, SphereFitError, SphereFitMetricCfg, SphereFitMetrics,
    compute_sphere_fit_metrics, fibonacci_directions, fit_spheres_to_mesh, interior_samples,
};

/// Adam first-moment decay, matching `torch.optim.Adam`'s default.
const BETA1: f32 = 0.9;

/// Adam second-moment decay, matching `torch.optim.Adam`'s default.
const BETA2: f32 = 0.999;

/// Adam denominator epsilon, matching `torch.optim.Adam`'s default.
const ADAM_EPS: f32 = 1.0e-8;

/// Term added to a gradient norm before rescaling, matching
/// `torch.nn.utils.clip_grad_norm_`.
const CLIP_EPS: f32 = 1.0e-6;

/// Smallest radius the optimizer keeps after a step (`clamp_(min=1e-6)`).
const MIN_RADIUS: f32 = 1.0e-6;

/// Smallest radius a density-control insertion may create.
const MIN_ADDED_RADIUS: f32 = 1.0e-4;

/// Loss weights of the four MorphIt objectives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorphItLossWeights {
    /// Weight of the interior coverage loss. Python default `1000`.
    pub coverage: f32,
    /// Weight of the protrusion loss. Python default `10`.
    pub protrusion: f32,
    /// Weight of the tangency loss. Python default `1`.
    pub tangency: f32,
    /// Weight of the pairwise overlap loss. Python default `0.1`.
    pub overlap: f32,
    /// Sphere-surface directions sampled per sphere for the protrusion loss.
    /// Python default `128`.
    pub protrusion_samples: usize,
}

impl Default for MorphItLossWeights {
    fn default() -> Self {
        Self {
            coverage: 1000.0,
            protrusion: 10.0,
            tangency: 1.0,
            overlap: 0.1,
            protrusion_samples: 128,
        }
    }
}

/// Configuration of a MorphIt fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorphItConfig {
    /// Number of seeds, the sphere count the voxel fit provides.
    pub num_spheres: usize,
    /// Optimization iterations; the Python default is `200`.
    pub iterations: usize,
    /// Adam learning rate of the sphere centres.
    pub center_lr: f32,
    /// Adam learning rate of the sphere radii.
    pub radius_lr: f32,
    /// Maximum gradient norm of the centre and radius tensors separately.
    pub grad_clip_norm: f32,
    /// Weights of the four losses.
    pub loss_weights: MorphItLossWeights,
    /// Iterations between density-control steps; `0` disables them.
    pub density_control_interval: usize,
    /// Radii below this fraction of the mesh extent are pruned.
    pub radius_threshold_ratio: f32,
    /// Coverage gaps beyond this fraction of the mesh extent invite a new
    /// sphere.
    pub coverage_threshold_ratio: f32,
    /// Maximum sphere count during density control; `0` selects Python's
    /// `min(2 * num_spheres, 50)`.
    pub max_spheres: usize,
    /// Interior sample count of the coverage loss.
    pub interior_samples: usize,
    /// Sample sets of the reported fit metrics.
    pub metrics: SphereFitMetricCfg,
}

impl Default for MorphItConfig {
    fn default() -> Self {
        Self {
            num_spheres: 25,
            iterations: 200,
            center_lr: 0.005,
            radius_lr: 0.001,
            grad_clip_norm: 1.0,
            loss_weights: MorphItLossWeights::default(),
            density_control_interval: 20,
            radius_threshold_ratio: 0.01,
            coverage_threshold_ratio: 0.05,
            max_spheres: 0,
            interior_samples: 1000,
            metrics: SphereFitMetricCfg::default(),
        }
    }
}

/// Unweighted value of each MorphIt loss term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MorphItLosses {
    /// Interior coverage loss.
    pub coverage: f32,
    /// Sphere-surface protrusion loss.
    pub protrusion: f32,
    /// Surface tangency loss.
    pub tangency: f32,
    /// Pairwise overlap loss.
    pub overlap: f32,
}

/// Unweighted losses and the gradient of their weighted sum.
#[derive(Clone, Debug, PartialEq)]
pub struct MorphItObjective {
    /// Value of each loss term.
    pub losses: MorphItLosses,
    /// `d(weighted sum)/d(center)` for each sphere.
    pub center_gradient: Vec<[f32; 3]>,
    /// `d(weighted sum)/d(radius)` for each sphere.
    pub radius_gradient: Vec<f32>,
}

/// Something the fitter reports but does not fail on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MorphItWarning {
    /// The mesh is not watertight, so it was fitted as a triangle soup and its
    /// volume ratio falls back to the bounding-box volume.
    NotWatertight,
}

/// Failure of a MorphIt fit.
#[derive(Debug, thiserror::Error)]
pub enum MorphItError {
    /// The requested sphere count is zero.
    #[error("num_spheres must be positive")]
    NumSpheres,
    /// A configuration value that must be finite and non-negative is not.
    #[error("{field} must be finite and non-negative: {value}")]
    NonNegative {
        /// Name of the offending field.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
    /// The gradient clip norm is not finite and positive.
    #[error("{field} must be finite and positive: {value}")]
    Positive {
        /// Name of the offending field.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
    /// The centre and radius inputs disagree on the sphere count.
    #[error("centers and radii must have the same length: {centers} centers, {radii} radii")]
    Length {
        /// Number of centres.
        centers: usize,
        /// Number of radii.
        radii: usize,
    },
    /// A sphere centre or radius was NaN or infinite.
    #[error("sphere {index} is not finite")]
    NonFiniteSphere {
        /// Index of the offending sphere.
        index: usize,
    },
    /// The voxel seed fit failed.
    #[error("voxel seeding failed: {0}")]
    Seed(#[from] SphereFitError),
}

/// Spheres fitted by [`morphit_sphere_fit`], in the mesh frame.
#[derive(Clone, Debug, PartialEq)]
pub struct MorphItResult {
    /// Fitted spheres, in optimizer order (Python's order, not radius-sorted).
    pub spheres: Vec<CollisionSphere>,
    /// Fit-quality metrics of the fitted spheres, on the configured samples.
    pub metrics: SphereFitMetrics,
    /// Value of each loss term at every iteration, starting with the seed.
    pub losses: Vec<MorphItLosses>,
    /// Non-fatal findings, such as a non-watertight input mesh.
    pub warnings: Vec<MorphItWarning>,
}

/// Evaluate the MorphIt objective and its gradient for a fixed sphere set.
///
/// The losses are unweighted and the gradient is that of their weighted sum
/// under [`MorphItLossWeights`], so a caller can inspect each term and the
/// direction the optimizer would step. Sampling follows the crate determinism
/// contract: interior points come from the fit-metric Halton set and sphere
/// directions from a Fibonacci sphere.
///
/// # Errors
///
/// Returns [`MorphItError::Length`] when `centers` and `radii` differ in
/// length, [`MorphItError::NonFiniteSphere`] for a non-finite input, and the
/// [`MorphItConfig`] validation errors of [`morphit_sphere_fit`].
pub fn morphit_loss_and_gradient(
    mesh: &TriangleMesh,
    centers: &[[f32; 3]],
    radii: &[f32],
    cfg: &MorphItConfig,
) -> Result<MorphItObjective, MorphItError> {
    validate_config(cfg)?;
    if centers.len() != radii.len() {
        return Err(MorphItError::Length {
            centers: centers.len(),
            radii: radii.len(),
        });
    }
    let mut parameters = Parameters {
        centers: Vec::with_capacity(centers.len()),
        radii: radii.to_vec(),
    };
    for (index, (center, radius)) in centers.iter().zip(&parameters.radii).enumerate() {
        if !center.iter().all(|value| value.is_finite()) || !radius.is_finite() {
            return Err(MorphItError::NonFiniteSphere { index });
        }
        parameters
            .centers
            .push(Vec3::from_array(*center).map_err(|_| MorphItError::NonFiniteSphere { index })?);
    }
    let samples = Samples::new(mesh, cfg);
    Ok(objective(mesh, &parameters, &samples, cfg))
}

/// Fit spheres to `mesh` with MorphIt, seeded by the voxel fitter.
///
/// Vertices and returned centers are in the mesh-local frame; a mesh pose is not
/// applied. The fit is a bounded CPU optimization (one solve per link, not per
/// planning request), so it may allocate.
///
/// # Errors
///
/// Returns [`MorphItError::NumSpheres`] for a zero sphere count, the
/// [`MorphItConfig`] validation errors, [`MorphItError::Seed`] when the voxel
/// seed fit fails, and [`MorphItError::NonFiniteSphere`] when an extreme-but-finite
/// mesh coordinate overflows during the seed transform or an Adam step.
pub fn morphit_sphere_fit(
    mesh: &TriangleMesh,
    cfg: &MorphItConfig,
) -> Result<MorphItResult, MorphItError> {
    validate_config(cfg)?;
    let seed = fit_spheres_to_mesh(
        mesh,
        SphereFitConfig {
            num_spheres: cfg.num_spheres,
            minimum_radius: 0.0,
        },
    )?;
    let mut parameters = Parameters {
        centers: seed
            .spheres
            .iter()
            .enumerate()
            .map(|(index, sphere)| {
                Vec3::from_array(sphere.center).map_err(|_| MorphItError::NonFiniteSphere { index })
            })
            .collect::<Result<Vec<_>, _>>()?,
        radii: seed.spheres.iter().map(|sphere| sphere.radius).collect(),
    };

    let samples = Samples::new(mesh, cfg);
    let extent = samples.extent;
    let radius_threshold = cfg.radius_threshold_ratio * extent;
    let coverage_threshold = cfg.coverage_threshold_ratio * extent;
    let max_spheres = if cfg.max_spheres > 0 {
        cfg.max_spheres
    } else {
        (cfg.num_spheres.saturating_mul(2)).min(50)
    };

    let mut adam = AdamState::new(&parameters);
    let mut losses = Vec::with_capacity(cfg.iterations);
    let mut last_density_control = 0usize;
    for iteration in 0..cfg.iterations {
        let step = objective(mesh, &parameters, &samples, cfg);
        losses.push(step.losses);
        adam.step(&mut parameters, &step, cfg)?;
        for radius in &mut parameters.radii {
            *radius = radius.max(MIN_RADIUS);
        }
        if cfg.density_control_interval > 0
            && iteration > 0
            && iteration - last_density_control >= cfg.density_control_interval
        {
            let removed = prune(&mut parameters, radius_threshold);
            let added = add_spheres(
                mesh,
                &mut parameters,
                &samples.interior,
                coverage_threshold,
                max_spheres,
            );
            if removed > 0 || added > 0 {
                adam = AdamState::new(&parameters);
            }
            last_density_control = iteration;
        }
    }
    prune(&mut parameters, radius_threshold);

    let mut warnings = Vec::new();
    if !mesh.is_watertight() {
        warnings.push(MorphItWarning::NotWatertight);
    }
    let spheres: Vec<CollisionSphere> = parameters
        .centers
        .iter()
        .zip(&parameters.radii)
        .map(|(center, radius)| CollisionSphere {
            center: center.to_array(),
            radius: *radius,
        })
        .collect();
    let metrics = compute_sphere_fit_metrics(mesh, &spheres, cfg.metrics)?;
    Ok(MorphItResult {
        spheres,
        metrics,
        losses,
        warnings,
    })
}

fn validate_config(cfg: &MorphItConfig) -> Result<(), MorphItError> {
    if cfg.num_spheres == 0 {
        return Err(MorphItError::NumSpheres);
    }
    for (field, value) in [
        ("center_lr", cfg.center_lr),
        ("radius_lr", cfg.radius_lr),
        ("radius_threshold_ratio", cfg.radius_threshold_ratio),
        ("coverage_threshold_ratio", cfg.coverage_threshold_ratio),
        ("coverage weight", cfg.loss_weights.coverage),
        ("protrusion weight", cfg.loss_weights.protrusion),
        ("tangency weight", cfg.loss_weights.tangency),
        ("overlap weight", cfg.loss_weights.overlap),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(MorphItError::NonNegative { field, value });
        }
    }
    if !cfg.grad_clip_norm.is_finite() || cfg.grad_clip_norm <= 0.0 {
        return Err(MorphItError::Positive {
            field: "grad_clip_norm",
            value: cfg.grad_clip_norm,
        });
    }
    Ok(())
}

/// Sphere state of the optimizer.
struct Parameters {
    centers: Vec<Vec3>,
    radii: Vec<f32>,
}

/// Deterministic sample sets and the loss-normalization extent of one mesh.
struct Samples {
    interior: Vec<Vec3>,
    directions: Vec<Vec3>,
    extent: f32,
}

impl Samples {
    fn new(mesh: &TriangleMesh, cfg: &MorphItConfig) -> Self {
        let [lower, upper] = mesh.bounds();
        let extents = [
            upper[0] - lower[0],
            upper[1] - lower[1],
            upper[2] - lower[2],
        ];
        let extent =
            (extents[0] * extents[0] + extents[1] * extents[1] + extents[2] * extents[2]).sqrt();
        Self {
            interior: interior_samples(mesh, cfg.interior_samples),
            directions: fibonacci_directions(cfg.loss_weights.protrusion_samples.max(1)),
            extent,
        }
    }
}

/// The four losses and the gradient of their weighted sum.
fn objective(
    mesh: &TriangleMesh,
    parameters: &Parameters,
    samples: &Samples,
    cfg: &MorphItConfig,
) -> MorphItObjective {
    let count = parameters.centers.len();
    let extent = samples.extent;
    let weights = cfg.loss_weights;
    let mut center_gradient = vec![Vec3::ZERO; count];
    let mut radius_gradient = vec![0.0f32; count];
    if count == 0 || extent <= 0.0 {
        return MorphItObjective {
            losses: MorphItLosses {
                coverage: 0.0,
                protrusion: 0.0,
                tangency: 0.0,
                overlap: 0.0,
            },
            center_gradient: Vec::new(),
            radius_gradient: Vec::new(),
        };
    }

    let coverage = coverage_loss(
        &samples.interior,
        parameters,
        extent,
        weights.coverage,
        &mut center_gradient,
        &mut radius_gradient,
    );
    let protrusion = protrusion_loss(
        mesh,
        parameters,
        &samples.directions,
        extent,
        weights.protrusion,
        &mut center_gradient,
        &mut radius_gradient,
    );
    let tangency = tangency_loss(
        mesh,
        parameters,
        extent,
        weights.tangency,
        &mut center_gradient,
        &mut radius_gradient,
    );
    let overlap = overlap_loss(
        parameters,
        extent,
        weights.overlap,
        &mut center_gradient,
        &mut radius_gradient,
    );

    MorphItObjective {
        losses: MorphItLosses {
            coverage,
            protrusion,
            tangency,
            overlap,
        },
        center_gradient: center_gradient.into_iter().map(Vec3::to_array).collect(),
        radius_gradient,
    }
}

/// Interior coverage loss and its weighted gradient.
fn coverage_loss(
    interior: &[Vec3],
    parameters: &Parameters,
    extent: f32,
    weight: f32,
    center_gradient: &mut [Vec3],
    radius_gradient: &mut [f32],
) -> f32 {
    let count = parameters.centers.len();
    let samples = interior.len();
    if samples == 0 || count == 0 {
        return 0.0;
    }
    let temperature = extent * 0.01;
    let scale = extent * extent;
    let mut gaps = vec![0.0f32; samples * count];
    let mut soft_min = vec![0.0f32; samples];
    for (sample, point) in interior.iter().enumerate() {
        let row = &mut gaps[sample * count..(sample + 1) * count];
        let mut maximum = f32::NEG_INFINITY;
        for (sphere, gap) in row.iter_mut().enumerate() {
            *gap = (*point - parameters.centers[sphere]).norm() - parameters.radii[sphere];
            maximum = maximum.max(-*gap / temperature);
        }
        let mut total = 0.0f32;
        for gap in row.iter() {
            total += (-*gap / temperature - maximum).exp();
        }
        soft_min[sample] = -temperature * (maximum + total.ln());
    }
    let mut loss = 0.0f32;
    for value in &soft_min {
        loss += relu(*value) * relu(*value);
    }
    loss /= samples as f32 * scale;

    for (sample, point) in interior.iter().enumerate() {
        let value = soft_min[sample];
        if value <= 0.0 {
            continue;
        }
        let row = &gaps[sample * count..(sample + 1) * count];
        let mut maximum = f32::NEG_INFINITY;
        for gap in row {
            maximum = maximum.max(-*gap / temperature);
        }
        let mut total = 0.0f32;
        for gap in row {
            total += (-*gap / temperature - maximum).exp();
        }
        let log_sum = maximum + total.ln();
        let d_loss = weight * 2.0 * value / (samples as f32 * scale);
        for (sphere, gap) in row.iter().enumerate() {
            let probability = (-*gap / temperature - log_sum).exp();
            let offset = *point - parameters.centers[sphere];
            let distance = offset.norm();
            let unit = if distance > 0.0 {
                offset * (1.0 / distance)
            } else {
                Vec3::ZERO
            };
            center_gradient[sphere] = center_gradient[sphere] - unit * (d_loss * probability);
            radius_gradient[sphere] -= d_loss * probability;
        }
    }
    loss
}

/// Protrusion loss and its weighted gradient.
fn protrusion_loss(
    mesh: &TriangleMesh,
    parameters: &Parameters,
    directions: &[Vec3],
    extent: f32,
    weight: f32,
    center_gradient: &mut [Vec3],
    radius_gradient: &mut [f32],
) -> f32 {
    let count = parameters.centers.len();
    if count == 0 || directions.is_empty() {
        return 0.0;
    }
    let temperature = extent * 0.01;
    let scale = extent * extent;
    let mut per_sphere = vec![0.0f32; count];
    let mut worst_sdf = vec![0.0f32; count];
    let mut worst_gradient = vec![Vec3::ZERO; count];
    let mut worst_direction = vec![Vec3::ZERO; count];
    for sphere in 0..count {
        let center = parameters.centers[sphere];
        let radius = parameters.radii[sphere];
        let mut penalty = 0.0f32;
        for direction in directions {
            let point = center + *direction * radius;
            let (sdf, gradient) = mesh.oriented_signed_distance_with_gradient(point);
            let candidate = relu(sdf) * relu(sdf);
            if candidate > penalty {
                penalty = candidate;
                worst_sdf[sphere] = sdf;
                worst_gradient[sphere] = gradient;
                worst_direction[sphere] = *direction;
            }
        }
        per_sphere[sphere] = penalty;
    }
    let mut maximum = f32::NEG_INFINITY;
    for penalty in &per_sphere {
        maximum = maximum.max(*penalty / temperature);
    }
    let mut total = 0.0f32;
    for penalty in &per_sphere {
        total += (*penalty / temperature - maximum).exp();
    }
    let log_sum = maximum + total.ln();
    let loss = temperature * log_sum / scale;
    for sphere in 0..count {
        if per_sphere[sphere] <= 0.0 {
            continue;
        }
        let probability = (per_sphere[sphere] / temperature - log_sum).exp();
        let factor = weight * probability / scale * 2.0 * relu(worst_sdf[sphere]);
        center_gradient[sphere] = center_gradient[sphere] + worst_gradient[sphere] * factor;
        radius_gradient[sphere] += worst_gradient[sphere].dot(worst_direction[sphere]) * factor;
    }
    loss
}

/// Tangency loss and its weighted gradient.
fn tangency_loss(
    mesh: &TriangleMesh,
    parameters: &Parameters,
    extent: f32,
    weight: f32,
    center_gradient: &mut [Vec3],
    radius_gradient: &mut [f32],
) -> f32 {
    let count = parameters.centers.len();
    if count == 0 {
        return 0.0;
    }
    let scale = extent * extent;
    let mut loss = 0.0f32;
    for sphere in 0..count {
        let (sdf, gradient) =
            mesh.oriented_signed_distance_with_gradient(parameters.centers[sphere]);
        let gap = sdf.abs() - parameters.radii[sphere];
        if gap <= 0.0 {
            continue;
        }
        loss += gap * gap;
        let factor = weight * 2.0 * gap / (count as f32 * scale);
        let sign = if sdf >= 0.0 { 1.0 } else { -1.0 };
        center_gradient[sphere] = center_gradient[sphere] + gradient * (factor * sign);
        radius_gradient[sphere] -= factor;
    }
    loss / (count as f32 * scale)
}

/// Pairwise overlap loss and its weighted gradient.
fn overlap_loss(
    parameters: &Parameters,
    extent: f32,
    weight: f32,
    center_gradient: &mut [Vec3],
    radius_gradient: &mut [f32],
) -> f32 {
    let count = parameters.centers.len();
    if count == 0 || extent <= 0.0 {
        return 0.0;
    }
    let scale = (count * count) as f32 * extent;
    let mut loss = 0.0f32;
    for first in 0..count {
        for second in 0..count {
            if first == second {
                continue;
            }
            let offset = parameters.centers[second] - parameters.centers[first];
            let distance = offset.norm();
            let overlap = parameters.radii[first] + parameters.radii[second] - distance;
            if overlap <= 0.0 {
                continue;
            }
            loss += overlap;
            let factor = weight / scale;
            if distance > 0.0 {
                let unit = offset * (factor / distance);
                center_gradient[first] = center_gradient[first] + unit;
                center_gradient[second] = center_gradient[second] - unit;
            }
            radius_gradient[first] += factor;
            radius_gradient[second] += factor;
        }
    }
    loss / scale
}

/// Adam moments of the centre and radius tensors.
struct AdamState {
    center_moment: Vec<[f32; 3]>,
    center_variance: Vec<[f32; 3]>,
    radius_moment: Vec<f32>,
    radius_variance: Vec<f32>,
    step: u32,
}

impl AdamState {
    fn new(parameters: &Parameters) -> Self {
        Self {
            center_moment: vec![[0.0; 3]; parameters.centers.len()],
            center_variance: vec![[0.0; 3]; parameters.centers.len()],
            radius_moment: vec![0.0; parameters.radii.len()],
            radius_variance: vec![0.0; parameters.radii.len()],
            step: 0,
        }
    }

    /// One Adam step on the weighted objective, with per-tensor clipping.
    fn step(
        &mut self,
        parameters: &mut Parameters,
        objective: &MorphItObjective,
        cfg: &MorphItConfig,
    ) -> Result<(), MorphItError> {
        self.step += 1;
        let correction1 = 1.0 - BETA1.powi(self.step as i32);
        let correction2_sqrt = (1.0 - BETA2.powi(self.step as i32)).sqrt();

        let mut center_norm_squared = 0.0f32;
        for gradient in &objective.center_gradient {
            center_norm_squared += gradient.iter().map(|value| value * value).sum::<f32>();
        }
        let center_scale = clip_scale(center_norm_squared.sqrt(), cfg.grad_clip_norm);
        let mut radius_norm_squared = 0.0f32;
        for gradient in &objective.radius_gradient {
            radius_norm_squared += gradient * gradient;
        }
        let radius_scale = clip_scale(radius_norm_squared.sqrt(), cfg.grad_clip_norm);

        for sphere in 0..parameters.centers.len() {
            let center = parameters.centers[sphere].to_array();
            let mut updated = [0.0f32; 3];
            for axis in 0..3 {
                updated[axis] = adam_update(
                    center[axis],
                    objective.center_gradient[sphere][axis] * center_scale,
                    &mut self.center_moment[sphere][axis],
                    &mut self.center_variance[sphere][axis],
                    cfg.center_lr / correction1,
                    correction2_sqrt,
                );
            }
            parameters.centers[sphere] = Vec3::from_array(updated)
                .map_err(|_| MorphItError::NonFiniteSphere { index: sphere })?;
        }
        for sphere in 0..parameters.radii.len() {
            parameters.radii[sphere] = adam_update(
                parameters.radii[sphere],
                objective.radius_gradient[sphere] * radius_scale,
                &mut self.radius_moment[sphere],
                &mut self.radius_variance[sphere],
                cfg.radius_lr / correction1,
                correction2_sqrt,
            );
        }
        Ok(())
    }
}

/// Scale applied to a gradient whose norm exceeds `max_norm`.
fn clip_scale(norm: f32, max_norm: f32) -> f32 {
    if norm > max_norm {
        max_norm / (norm + CLIP_EPS)
    } else {
        1.0
    }
}

/// One `torch.optim.Adam` parameter update.
fn adam_update(
    parameter: f32,
    gradient: f32,
    moment: &mut f32,
    variance: &mut f32,
    step_size: f32,
    correction2_sqrt: f32,
) -> f32 {
    *moment = BETA1 * *moment + (1.0 - BETA1) * gradient;
    *variance = BETA2 * *variance + (1.0 - BETA2) * gradient * gradient;
    let denominator = variance.sqrt() / correction2_sqrt + ADAM_EPS;
    parameter - step_size * *moment / denominator
}

/// Remove spheres below `radius_threshold`, keeping the largest if all are.
fn prune(parameters: &mut Parameters, radius_threshold: f32) -> usize {
    let mut keep: Vec<usize> = parameters
        .radii
        .iter()
        .enumerate()
        .filter(|(_, radius)| **radius >= radius_threshold)
        .map(|(index, _)| index)
        .collect();
    if keep.is_empty() {
        let mut best = 0usize;
        for index in 1..parameters.radii.len() {
            if parameters.radii[index] > parameters.radii[best] {
                best = index;
            }
        }
        keep.push(best);
    }
    let removed = parameters.radii.len() - keep.len();
    if removed > 0 {
        parameters.centers = keep
            .iter()
            .map(|index| parameters.centers[*index])
            .collect();
        parameters.radii = keep.iter().map(|index| parameters.radii[*index]).collect();
    }
    removed
}

/// Insert spheres at poorly covered interior points, up to `max_spheres`.
fn add_spheres(
    mesh: &TriangleMesh,
    parameters: &mut Parameters,
    interior: &[Vec3],
    coverage_threshold: f32,
    max_spheres: usize,
) -> usize {
    let count = parameters.centers.len();
    if count == 0 || interior.is_empty() {
        return 0;
    }
    let space = max_spheres.saturating_sub(count);
    if space == 0 {
        return 0;
    }
    let mut poor: Vec<(f32, usize, Vec3)> = Vec::new();
    for (index, point) in interior.iter().enumerate() {
        let mut gap = f32::INFINITY;
        for sphere in 0..count {
            gap = gap.min((*point - parameters.centers[sphere]).norm() - parameters.radii[sphere]);
        }
        if gap > coverage_threshold {
            poor.push((gap, index, *point));
        }
    }
    if poor.is_empty() {
        return 0;
    }
    poor.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.cmp(&right.1)));
    let mut repel = f32::INFINITY;
    for radius in &parameters.radii {
        repel = repel.min(*radius);
    }
    let repel = repel * 0.5;

    let mut selected: Vec<Vec3> = Vec::new();
    for (_, _, point) in &poor {
        if selected.len() >= space {
            break;
        }
        let too_close = parameters
            .centers
            .iter()
            .chain(selected.iter())
            .any(|center| (*center - *point).norm() < repel);
        if !too_close {
            selected.push(*point);
        }
    }
    if selected.is_empty() {
        return 0;
    }
    for point in &selected {
        let radius = mesh
            .oriented_signed_distance(*point)
            .abs()
            .max(MIN_ADDED_RADIUS);
        parameters.centers.push(*point);
        parameters.radii.push(radius);
    }
    selected.len()
}

fn relu(value: f32) -> f32 {
    value.max(0.0)
}
