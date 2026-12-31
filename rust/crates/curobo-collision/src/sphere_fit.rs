// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic voxel-volume sphere fitting and fit-quality metrics.
//!
//! [`fit_spheres_to_mesh`] ports the `VOXEL` fit of
//! `curobo/_src/geom/sphere_fit/fit_voxel.py` and the CPU fitter of
//! `cpp_runtime/robot/src/sphere_fit.cpp`:
//!
//! 1. Size a uniform grid over the mesh bounding box so that
//!    `pitch = cbrt(volume / num_spheres)`; the per-axis cell count is
//!    `ceil(extent / pitch)`, so the grid is isotropic in resolution but the
//!    cells are not necessarily cubic.
//! 2. Query the signed distance at every cell center. Centers that are not
//!    strictly inside are discarded, and the inscribed radius is the distance
//!    to the nearest surface.
//! 3. Discard radii no greater than [`SphereFitConfig::minimum_radius`], sort by
//!    descending radius with the center as the tie-break, and keep the first
//!    [`SphereFitConfig::num_spheres`].
//!
//! Unlike the C++ runtime, this fitter takes the sign from the closest triangle's
//! winding ([`TriangleMesh::oriented_signed_distance`], the Warp
//! `mesh_query_point` convention the Python fitter uses) instead of a ray-parity
//! containment test. The two agree on a closed mesh with consistent outward
//! normals, and the winding sign is also defined for the open collision shells
//! cuRobo ships, so a Franka finger mesh can be fitted.
//!
//! # Determinism
//!
//! Every step is order-independent: the grid is a fixed nested loop, the sort
//! has a total order, and no hash map or random number generator takes part. A
//! mesh and a configuration always produce the same spheres.
//!
//! [`compute_sphere_fit_metrics`] reports the Python `SphereFitMetrics` fields
//! (coverage, protrusion, gap percentiles, volume ratio) over deterministic
//! sample sets documented at [`SphereFitMetricCfg`], because the Python metric
//! samples randomly and a Rust conformance test cannot compare a random sample.

use curobo_model::CollisionSphere;
use curobo_types::Vec3;

use crate::mesh::TriangleMesh;

/// Largest voxel grid the fitter will materialize, matching the C++
/// `MAX_GRID_POINTS`.
pub const MAX_GRID_POINTS: usize = 50_000_000;

/// Nudge subtracted from `extent / pitch` before rounding up, so an extent that
/// is an exact multiple of the pitch does not gain a spurious axis.
const AXIS_TOLERANCE: f32 = 1.0e-6;

/// Candidate interior points attempted per requested interior sample.
const INTERIOR_CANDIDATE_BUDGET: usize = 8;

/// Golden-angle increment used for the deterministic sphere-surface samples.
const GOLDEN_ANGLE: f32 = 2.399_963_2;

/// Low-discrepancy increments of the two barycentric surface coordinates.
const SURFACE_SEQUENCE_A: f32 = 0.754_877_6;
const SURFACE_SEQUENCE_B: f32 = 0.569_840_3;

/// Configuration of a voxel-volume sphere fit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereFitConfig {
    /// Maximum number of fitted spheres returned.
    pub num_spheres: usize,
    /// Candidates whose mesh clearance is no greater than this are discarded,
    /// in meters.
    pub minimum_radius: f32,
}

impl Default for SphereFitConfig {
    fn default() -> Self {
        Self {
            num_spheres: 8,
            minimum_radius: 0.0,
        }
    }
}

/// Spheres fitted to a mesh, in the mesh frame.
#[derive(Clone, Debug, PartialEq)]
pub struct SphereFitResult {
    /// Fitted spheres, sorted by descending radius then ascending center.
    pub spheres: Vec<CollisionSphere>,
    /// Interior cell centers found before truncation to `num_spheres`.
    pub candidate_count: usize,
    /// Isotropic grid pitch `cbrt(volume / num_spheres)` used to choose the
    /// per-axis cell counts.
    pub voxel_pitch: f32,
}

/// Failure of [`fit_spheres_to_mesh`].
///
/// `Clone` and `PartialEq` match [`crate::SceneError`], so
/// [`crate::AttachmentError`] can wrap this error and still be stored and
/// compared; `Eq` is absent because two variants carry `f32` measurements.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SphereFitError {
    /// The requested sphere count is zero.
    #[error("num_spheres must be positive")]
    NumSpheres,
    /// The minimum radius is negative or not finite.
    #[error("minimum_radius must be finite and non-negative: {value}")]
    MinimumRadius {
        /// Offending value, in meters.
        value: f32,
    },
    /// The mesh bounding box has no usable volume, so no grid can be sized.
    #[error("mesh bounding box must have positive finite volume: {volume}")]
    BoundingBox {
        /// Bounding-box volume, in cubic meters.
        volume: f32,
    },
    /// The grid would hold more centers than [`MAX_GRID_POINTS`].
    #[error("sphere fitting grid of {points} points exceeds the {MAX_GRID_POINTS}-point limit")]
    GridTooLarge {
        /// Requested grid size.
        points: usize,
    },
    /// No cell center was inside the mesh above the minimum radius.
    #[error("voxel fitting found no interior centers; use a closed volume or a finer fit")]
    NoInteriorCenters,
    /// A coordinate implied by finite input was not finite.
    ///
    /// Finite mesh bounds can still produce an infinite derived coordinate when
    /// a grid or sample offset is added near `f32::MAX`; this error reports that
    /// instead of panicking.
    #[error("{field} is not finite: {value}")]
    NonFinite {
        /// Name of the offending coordinate.
        field: &'static str,
        /// Offending value.
        value: f32,
    },
}

/// Fit inscribed spheres to `mesh` with a deterministic bounding-box voxel grid.
///
/// Vertices and returned centers are in the mesh-local frame; a mesh pose is not
/// applied. This is an infrequent scene mutation (attachment), so it runs on the
/// CPU and allocates a candidate list, but it never allocates inside a query.
///
/// # Errors
///
/// Returns [`SphereFitError::NumSpheres`] for a zero sphere count,
/// [`SphereFitError::MinimumRadius`] for a negative or non-finite minimum,
/// [`SphereFitError::BoundingBox`] for a degenerate mesh bounds,
/// [`SphereFitError::GridTooLarge`] when the grid exceeds [`MAX_GRID_POINTS`],
/// and [`SphereFitError::NoInteriorCenters`] when no center survives.
pub fn fit_spheres_to_mesh(
    mesh: &TriangleMesh,
    config: SphereFitConfig,
) -> Result<SphereFitResult, SphereFitError> {
    if config.num_spheres == 0 {
        return Err(SphereFitError::NumSpheres);
    }
    if !config.minimum_radius.is_finite() || config.minimum_radius < 0.0 {
        return Err(SphereFitError::MinimumRadius {
            value: config.minimum_radius,
        });
    }

    let [lower, upper] = mesh.bounds();
    let extents = [
        upper[0] - lower[0],
        upper[1] - lower[1],
        upper[2] - lower[2],
    ];
    let volume = extents[0] * extents[1] * extents[2];
    if volume <= 0.0 || !volume.is_finite() {
        return Err(SphereFitError::BoundingBox { volume });
    }
    let pitch = (volume / config.num_spheres as f32).cbrt();
    if pitch <= 0.0 || !pitch.is_finite() {
        return Err(SphereFitError::BoundingBox { volume });
    }
    let counts = [
        axis_count(extents[0], pitch),
        axis_count(extents[1], pitch),
        axis_count(extents[2], pitch),
    ];
    let points = counts[0]
        .checked_mul(counts[1])
        .and_then(|value| value.checked_mul(counts[2]))
        .unwrap_or(usize::MAX);
    if points > MAX_GRID_POINTS {
        return Err(SphereFitError::GridTooLarge { points });
    }
    let cell = [
        extents[0] / counts[0] as f32,
        extents[1] / counts[1] as f32,
        extents[2] / counts[2] as f32,
    ];

    let mut candidates: Vec<CollisionSphere> = Vec::new();
    for x in 0..counts[0] {
        for y in 0..counts[1] {
            for z in 0..counts[2] {
                let center = finite_point(
                    "fit cell center",
                    [
                        lower[0] + (x as f32 + 0.5) * cell[0],
                        lower[1] + (y as f32 + 0.5) * cell[1],
                        lower[2] + (z as f32 + 0.5) * cell[2],
                    ],
                )?;
                let signed = mesh.oriented_signed_distance(center);
                if signed.is_nan() || signed >= 0.0 {
                    continue;
                }
                let radius = -signed;
                if radius.is_nan() || radius <= config.minimum_radius {
                    continue;
                }
                candidates.push(CollisionSphere {
                    center: center.to_array(),
                    radius,
                });
            }
        }
    }
    let candidate_count = candidates.len();
    candidates.sort_unstable_by(|left, right| {
        right
            .radius
            .total_cmp(&left.radius)
            .then(left.center[0].total_cmp(&right.center[0]))
            .then(left.center[1].total_cmp(&right.center[1]))
            .then(left.center[2].total_cmp(&right.center[2]))
    });
    candidates.truncate(config.num_spheres);
    if candidates.is_empty() {
        return Err(SphereFitError::NoInteriorCenters);
    }
    Ok(SphereFitResult {
        spheres: candidates,
        candidate_count,
        voxel_pitch: pitch,
    })
}

/// Estimate the sphere count of `mesh` from its bounding-box volume.
///
/// Ports `curobo/_src/geom/sphere_fit/sphere_count.py`: one sphere per 15 cm³
/// of bounding-box volume, scaled by `sphere_density` and clamped to
/// `[3, max(int(100 * sphere_density), 3)]`. Both the raw count and the cap
/// scale with the density, so `0.5` halves the maximum and `2.0` doubles it.
/// This is the automatic count `fit_spheres_to_mesh` uses when the caller does
/// not name one, and the count MorphIt fits to.
pub fn estimate_sphere_count(mesh: &TriangleMesh, sphere_density: f32) -> usize {
    const BASE_DENSITY: f32 = 1.0 / 15.0;
    const MIN_SPHERES: usize = 3;
    const MAX_SPHERES: f32 = 100.0;

    let [lower, upper] = mesh.bounds();
    let volume_cm3 = ((upper[0] - lower[0]) * 100.0)
        * ((upper[1] - lower[1]) * 100.0)
        * ((upper[2] - lower[2]) * 100.0);
    let count = (sphere_density * BASE_DENSITY * volume_cm3) as usize;
    let cap = ((MAX_SPHERES * sphere_density) as usize).max(MIN_SPHERES);
    count.min(cap).max(MIN_SPHERES)
}

/// Per-axis cell count of the fitting grid.
fn axis_count(extent: f32, pitch: f32) -> usize {
    let ratio = extent / pitch - AXIS_TOLERANCE;
    let count = if ratio <= 1.0 { 1.0 } else { ratio.ceil() };
    count.max(1.0) as usize
}

/// Sample sets of [`compute_sphere_fit_metrics`].
///
/// Every set is a deterministic, low-discrepancy sequence, so two runs of the
/// same mesh and spheres produce the same metrics:
///
/// * **Interior samples**: [`SphereFitMetricCfg::interior_samples`] points
///   inside the mesh, drawn from a 3D Halton sequence (bases 2, 3, 5) over the
///   bounding box, with at most [`INTERIOR_CANDIDATE_BUDGET`] candidates tried
///   per accepted point.
/// * **Sphere-surface samples**: a Fibonacci sphere of
///   [`SphereFitMetricCfg::sphere_surface_samples`] directions per fitted
///   sphere, starting at the south pole.
/// * **Surface samples**: [`SphereFitMetricCfg::surface_samples`] points drawn
///   by area-weighted stratified sampling: sample `i` targets the area
///   fraction `(i + 0.5) / n`, and its barycentric coordinates are the
///   low-discrepancy pair `(1 - sqrt(r1), r2 * sqrt(r1))` of
///   `r1 = frac(0.5 + i * 0.7548776)` and `r2 = frac(0.5 + i * 0.5698403)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereFitMetricCfg {
    /// Interior sample count.
    pub interior_samples: usize,
    /// Mesh surface sample count.
    pub surface_samples: usize,
    /// Sphere-surface directions sampled per fitted sphere.
    pub sphere_surface_samples: usize,
}

impl Default for SphereFitMetricCfg {
    fn default() -> Self {
        Self {
            interior_samples: 10_000,
            surface_samples: 5_000,
            sphere_surface_samples: 200,
        }
    }
}

/// Quality metrics of one sphere fit, matching the Python `SphereFitMetrics`.
///
/// Fractions are in `[0, 1]` and distances are in meters. Percentiles use the
/// nearest-rank definition: the smallest sample such that at least 95% of the
/// samples are no greater than it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereFitMetrics {
    /// Number of fitted spheres.
    pub num_spheres: usize,
    /// Fraction of interior sample points covered by at least one sphere.
    pub coverage: f32,
    /// Fraction of sphere-surface sample points outside the mesh.
    pub protrusion: f32,
    /// Mean distance of protruding sphere-surface points to the mesh surface.
    pub protrusion_dist_mean: f32,
    /// 95th-percentile distance of protruding points to the mesh surface.
    pub protrusion_dist_p95: f32,
    /// Mean gap from mesh surface samples to the nearest sphere surface.
    pub surface_gap_mean: f32,
    /// 95th-percentile gap from mesh surface samples to the nearest sphere surface.
    pub surface_gap_p95: f32,
    /// Maximum gap from mesh surface samples to the nearest sphere surface.
    pub max_uncovered_gap: f32,
    /// Total sphere volume divided by mesh volume.
    pub volume_ratio: f32,
}

/// Compute the fit-quality metrics of `spheres` on `mesh`.
///
/// With no spheres the result mirrors the Python empty case: zero coverage,
/// full protrusion, infinite surface gaps, and a zero volume ratio.
///
/// # Errors
///
/// Returns [`SphereFitError::NonFinite`] when a caller-supplied sphere center is
/// NaN or infinite; every sample point derived from a finite mesh stays finite,
/// so the fast path costs one bound check per sphere.
pub fn compute_sphere_fit_metrics(
    mesh: &TriangleMesh,
    spheres: &[CollisionSphere],
    cfg: SphereFitMetricCfg,
) -> Result<SphereFitMetrics, SphereFitError> {
    if spheres.is_empty() {
        return Ok(SphereFitMetrics {
            num_spheres: 0,
            coverage: 0.0,
            protrusion: 1.0,
            protrusion_dist_mean: 0.0,
            protrusion_dist_p95: 0.0,
            surface_gap_mean: f32::INFINITY,
            surface_gap_p95: f32::INFINITY,
            max_uncovered_gap: f32::INFINITY,
            volume_ratio: 0.0,
        });
    }
    // Validate every center once: the loops below then use plain `Vec3`
    // centers, so a non-finite caller input is a typed error rather than a
    // panic deep inside a sampling loop.
    let centers = spheres
        .iter()
        .map(|sphere| finite_point("sphere center", sphere.center))
        .collect::<Result<Vec<_>, _>>()?;

    let [lower, upper] = mesh.bounds();
    let extents = [
        upper[0] - lower[0],
        upper[1] - lower[1],
        upper[2] - lower[2],
    ];

    // Coverage: interior Halton samples inside at least one sphere.
    let interior = interior_samples(mesh, cfg.interior_samples);
    let mut covered = 0usize;
    for point in &interior {
        if spheres
            .iter()
            .zip(&centers)
            .any(|(sphere, center)| point_distance(*point, *center) < sphere.radius)
        {
            covered += 1;
        }
    }
    let coverage = if interior.is_empty() {
        0.0
    } else {
        covered as f32 / interior.len() as f32
    };

    // Protrusion: Fibonacci directions on every sphere surface.
    let mut protruding: Vec<f32> = Vec::new();
    let mut sampled = 0usize;
    let directions = fibonacci_directions(cfg.sphere_surface_samples.max(1));
    for (sphere, center) in spheres.iter().zip(&centers) {
        for direction in &directions {
            let point = *center + *direction * sphere.radius;
            sampled += 1;
            let signed = mesh.oriented_signed_distance(point);
            if signed > 0.0 {
                protruding.push(signed.abs());
            }
        }
    }
    let protrusion = if sampled == 0 {
        0.0
    } else {
        protruding.len() as f32 / sampled as f32
    };
    let (protrusion_dist_mean, protrusion_dist_p95) = statistics(&mut protruding);

    // Surface gap: area-weighted mesh samples to the nearest sphere surface.
    let mut gaps: Vec<f32> = Vec::with_capacity(cfg.surface_samples);
    for point in surface_samples(mesh, cfg.surface_samples) {
        let mut nearest = f32::INFINITY;
        for (sphere, center) in spheres.iter().zip(&centers) {
            nearest = nearest.min(point_distance(point, *center) - sphere.radius);
        }
        gaps.push(nearest.max(0.0));
    }
    let (surface_gap_mean, surface_gap_p95) = statistics(&mut gaps);
    let max_uncovered_gap = gaps.iter().copied().fold(0.0f32, f32::max);

    let mut sphere_volume = 0.0f32;
    for sphere in spheres {
        sphere_volume += sphere.radius * sphere.radius * sphere.radius;
    }
    sphere_volume *= 4.0 / 3.0 * std::f32::consts::PI;
    let mesh_volume = mesh
        .volume()
        .filter(|volume| *volume > 0.0)
        .unwrap_or(extents[0] * extents[1] * extents[2]);
    let volume_ratio = sphere_volume / mesh_volume.max(1.0e-12);

    Ok(SphereFitMetrics {
        num_spheres: spheres.len(),
        coverage,
        protrusion,
        protrusion_dist_mean,
        protrusion_dist_p95,
        surface_gap_mean,
        surface_gap_p95,
        max_uncovered_gap,
        volume_ratio,
    })
}

/// Convert raw coordinates to a point, naming the field when it is not finite.
///
/// The validated grid and sample paths hit the fast `Ok` arm; this exists so an
/// extreme-but-finite coordinate derived near `f32::MAX` is a typed error, not a
/// panic.
fn finite_point(field: &'static str, values: [f32; 3]) -> Result<Vec3, SphereFitError> {
    Vec3::from_array(values).map_err(|_| SphereFitError::NonFinite {
        field,
        value: values
            .iter()
            .copied()
            .find(|value| !value.is_finite())
            .unwrap_or(f32::NAN),
    })
}

fn point_distance(point: Vec3, center: Vec3) -> f32 {
    (point - center).norm()
}

/// Mean and nearest-rank 95th percentile of `values`, consuming them.
fn statistics(values: &mut [f32]) -> (f32, f32) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    values.sort_unstable_by(f32::total_cmp);
    let rank = (95 * values.len()).div_ceil(100).max(1);
    (mean, values[rank - 1])
}

/// Deterministic area-weighted surface samples.
fn surface_samples(mesh: &TriangleMesh, count: usize) -> Vec<Vec3> {
    let mut samples = Vec::with_capacity(count);
    if count == 0 {
        return samples;
    }
    let triangles = mesh.triangle_count();
    let mut cumulative = Vec::with_capacity(triangles);
    let mut total = 0.0f32;
    for index in 0..triangles {
        let corners = mesh.triangle(index).expect("a triangle index is in range");
        total += 0.5
            * (corners[1] - corners[0])
                .cross(corners[2] - corners[0])
                .norm();
        cumulative.push(total);
    }
    if total <= 0.0 {
        return samples;
    }
    for sample in 0..count {
        let target = (sample as f32 + 0.5) / count as f32 * total;
        let index = cumulative
            .partition_point(|area| *area < target)
            .min(triangles - 1);
        let corners = mesh.triangle(index).expect("a triangle index is in range");
        let r1 = fractional(0.5 + sample as f32 * SURFACE_SEQUENCE_A);
        let r2 = fractional(0.5 + sample as f32 * SURFACE_SEQUENCE_B);
        let root = r1.sqrt();
        let u = 1.0 - root;
        let v = r2 * root;
        samples.push(corners[0] + (corners[1] - corners[0]) * u + (corners[2] - corners[0]) * v);
    }
    samples
}

/// Fractional part of a non-negative value.
fn fractional(value: f32) -> f32 {
    value - value.floor()
}

/// Interior samples of the mesh, drawn from a 3D Halton sequence.
///
/// Sample `i` maps the radical inverses of `i` in bases 2, 3, and 5 into the
/// mesh bounding box, and the first `count` points below the surface are kept.
/// At most [`INTERIOR_CANDIDATE_BUDGET`] candidates are tried per accepted
/// point. Every consumer of interior samples, the fit metrics and the MorphIt
/// coverage loss, shares this set so they agree on what "inside" means.
pub(crate) fn interior_samples(mesh: &TriangleMesh, count: usize) -> Vec<Vec3> {
    let [lower, upper] = mesh.bounds();
    let extents = [
        upper[0] - lower[0],
        upper[1] - lower[1],
        upper[2] - lower[2],
    ];
    let mut interior = Vec::with_capacity(count);
    let budget = count.saturating_mul(INTERIOR_CANDIDATE_BUDGET);
    for index in 1..=budget {
        if interior.len() == count {
            break;
        }
        let u = [
            radical_inverse(index as u32, 2),
            radical_inverse(index as u32, 3),
            radical_inverse(index as u32, 5),
        ];
        let point = Vec3::from_array([
            lower[0] + u[0] * extents[0],
            lower[1] + u[1] * extents[1],
            lower[2] + u[2] * extents[2],
        ])
        .expect("a Halton point inside finite bounds is finite");
        if mesh.oriented_signed_distance(point) < 0.0 {
            interior.push(point);
        }
    }
    interior
}

/// Unit directions of the deterministic Fibonacci sphere.
///
/// Direction `sample` sits at height `1 - 2 * (sample + 0.5) / count`, starting
/// at the south pole, with its azimuth advanced by [`GOLDEN_ANGLE`].
pub(crate) fn fibonacci_directions(count: usize) -> Vec<Vec3> {
    let count = count.max(1);
    let mut directions = Vec::with_capacity(count);
    for sample in 0..count {
        let z = 1.0 - 2.0 * (sample as f32 + 0.5) / count as f32;
        let ring = (1.0 - z * z).max(0.0).sqrt();
        let angle = GOLDEN_ANGLE * sample as f32;
        directions.push(
            Vec3::from_array([ring * angle.cos(), ring * angle.sin(), z])
                .expect("a unit direction is finite"),
        );
    }
    directions
}

/// Radical inverse of `index` in `base`, the Halton coordinate.
fn radical_inverse(mut index: u32, base: u32) -> f32 {
    let mut result = 0.0f32;
    let mut scale = 1.0f32 / base as f32;
    while index > 0 {
        result += (index % base) as f32 * scale;
        index /= base;
        scale /= base as f32;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::{
        SphereFitConfig, SphereFitError, SphereFitMetricCfg, compute_sphere_fit_metrics,
        finite_point, fit_spheres_to_mesh,
    };
    use crate::mesh::TriangleMesh;
    use curobo_model::CollisionSphere;
    use curobo_types::Vec3;

    fn point(values: [f32; 3]) -> Vec3 {
        Vec3::from_array(values).expect("a test coordinate is finite")
    }

    /// A closed box whose x range starts near `f32::MAX`.
    fn near_max_mesh() -> TriangleMesh {
        let low = 3.3e38f32;
        let high = f32::MAX;
        let vertices = vec![
            point([low, 0.0, 0.0]),
            point([high, 0.0, 0.0]),
            point([high, 1.0, 0.0]),
            point([low, 1.0, 0.0]),
            point([low, 0.0, 1.0]),
            point([high, 0.0, 1.0]),
            point([high, 1.0, 1.0]),
            point([low, 1.0, 1.0]),
        ];
        let triangles = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        TriangleMesh::from_triangles(vertices, triangles).expect("the fixture vertices are finite")
    }

    #[test]
    fn extreme_but_finite_mesh_bounds_are_typed_errors() {
        // Bounds near `f32::MAX` can overflow the derived volume, the grid
        // counts, or a cell center. Each of those is a typed error; none may
        // panic.
        let mesh = near_max_mesh();
        let error = fit_spheres_to_mesh(
            &mesh,
            SphereFitConfig {
                num_spheres: 8,
                minimum_radius: 0.0,
            },
        )
        .expect_err("a box spanning to f32::MAX cannot be grid-fitted");
        assert!(
            matches!(
                error,
                SphereFitError::BoundingBox { .. }
                    | SphereFitError::GridTooLarge { .. }
                    | SphereFitError::NonFinite { .. }
            ),
            "unexpected failure: {error:?}"
        );

        // The same guard covers the metrics entry point, so an extreme mesh
        // never panics there either.
        let metrics = compute_sphere_fit_metrics(
            &mesh,
            &[CollisionSphere {
                center: [3.3e38, 0.5, 0.5],
                radius: 0.1,
            }],
            SphereFitMetricCfg {
                interior_samples: 8,
                surface_samples: 2,
                sphere_surface_samples: 2,
            },
        );
        assert!(
            metrics.is_ok() || matches!(metrics, Err(SphereFitError::NonFinite { .. })),
            "metrics either answer or report a typed error: {metrics:?}"
        );
    }

    #[test]
    fn derived_point_conversion_is_typed_not_panicking() {
        // The helper behind the cell-center and sample conversions: an infinite
        // coordinate reports the offending component instead of aborting.
        match finite_point("fit cell center", [0.0, f32::INFINITY, 0.0]) {
            Err(SphereFitError::NonFinite { field, value }) => {
                assert_eq!(field, "fit cell center");
                assert!(value.is_infinite() && value > 0.0);
            }
            other => panic!("expected a non-finite coordinate error, found {other:?}"),
        }
        assert!(
            finite_point("fit cell center", [0.0, 0.0, 0.0]).is_ok(),
            "the normal fast path still converts"
        );
    }

    #[test]
    fn metrics_reject_non_finite_sphere_centers() {
        let mesh = near_max_mesh();
        let error = compute_sphere_fit_metrics(
            &mesh,
            &[CollisionSphere {
                center: [f32::INFINITY, 0.0, 0.0],
                radius: 0.1,
            }],
            SphereFitMetricCfg {
                interior_samples: 1,
                surface_samples: 1,
                sphere_surface_samples: 1,
            },
        )
        .expect_err("a non-finite center cannot be measured");
        match error {
            SphereFitError::NonFinite { field, value } => {
                assert_eq!(field, "sphere center");
                assert!(value.is_infinite());
            }
            other => panic!("unexpected failure: {other:?}"),
        }

        let empty = compute_sphere_fit_metrics(&mesh, &[], SphereFitMetricCfg::default())
            .expect("the empty sphere set mirrors the Python empty case");
        assert_eq!(empty.num_spheres, 0);
    }
}
