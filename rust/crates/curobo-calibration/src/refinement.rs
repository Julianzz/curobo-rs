// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared point-to-plane/global/seeded ICP and mesh-distance LM refinement.

use crate::error::CalibrationError;
use crate::mesh::TriangleMesh;
use crate::pose::Pose;

/// LM and convergence policy for the shared refinement entry points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinementConfig {
    /// Maximum outer LM iterations; zero yields a typed non-converged result.
    pub max_iterations: usize,
    /// Translation step convergence threshold in meters.
    pub position_tolerance: f32,
    /// Rotation step convergence threshold in radians.
    pub rotation_tolerance: f32,
    /// Huber threshold for ICP residuals in meters.
    pub huber_delta: f32,
    /// Huber threshold for mesh-distance residuals in meters.
    pub mesh_huber_delta: f32,
    /// Minimum non-coplanar point spread in meters.
    pub degeneracy_threshold: f32,
    /// Initial LM damping.
    pub damping: f32,
    /// Correspondence rejection radius for seeded ICP and mesh refinement.
    pub max_correspondence_distance: f32,
    /// Minimum fraction of measurements that must remain valid.
    pub minimum_valid_ratio: f32,
}

impl Default for RefinementConfig {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            position_tolerance: 0.01,
            rotation_tolerance: 0.05,
            huber_delta: 0.02,
            mesh_huber_delta: 0.1,
            degeneracy_threshold: 1e-6,
            damping: 1e-3,
            max_correspondence_distance: 0.2,
            minimum_valid_ratio: 0.1,
        }
    }
}

/// Correspondence strategy used by [`refine_icp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcpMode {
    /// Index-aligned point-to-point residuals.
    PointToPoint,
    /// Index-aligned point-to-plane residuals using `target_normals`.
    PointToPlane,
    /// Unbounded nearest-neighbor correspondence search from the current pose.
    Global,
    /// Nearest-neighbor search constrained by `max_correspondence_distance`.
    Seeded,
}

/// One index-aligned ICP correspondence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Correspondence {
    /// Source point in the sensor frame.
    pub source: [f32; 3],
    /// Target point in the robot/base frame.
    pub target: [f32; 3],
    /// Optional target normal; required for [`IcpMode::PointToPlane`].
    pub normal: Option<[f32; 3]>,
}

/// Point-cloud input for [`refine_icp`].
#[derive(Debug, Clone, PartialEq)]
pub struct IcpInput {
    /// Index-aligned or nearest-neighbor source points.
    pub source: Vec<[f32; 3]>,
    /// Target points in the robot/base frame.
    pub target: Vec<[f32; 3]>,
    /// Optional target normals, indexed like `target` or `correspondences`.
    pub target_normals: Option<Vec<[f32; 3]>>,
    /// Rejection radius for seeded ICP and mesh refinement.
    pub max_correspondence_distance: f32,
}

/// Mesh-distance input for [`refine_mesh_distance`].
#[derive(Debug, Clone)]
pub struct MeshRefinementInput<'a> {
    /// Observed surface points in the sensor frame.
    pub points: &'a [[f32; 3]],
    /// Target triangle mesh in the robot/base frame.
    pub mesh: &'a TriangleMesh,
    /// Maximum unsigned distance for an observation to be valid.
    pub max_distance: f32,
}

/// Typed termination reason; only [`ConvergenceStatus::Converged`] is success.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvergenceStatus {
    /// Step and residual thresholds were met.
    Converged,
    /// Iteration budget was exhausted.
    MaxIterations,
    /// No accepted LM step improved the cost.
    Stalled,
    /// No optimization was attempted, typically a zero iteration budget.
    NotConverged,
}

/// Result of one shared refinement call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinementResult {
    /// Refined pose mapping source/sensor points into the target frame.
    pub pose: Pose,
    /// True only when `status` is [`ConvergenceStatus::Converged`].
    pub success: bool,
    /// Termination reason.
    pub status: ConvergenceStatus,
    /// Number of accepted outer iterations.
    pub iterations: usize,
    /// RMS residual of the accepted solution in meters.
    pub final_error: f32,
}

struct Row {
    residual: f32,
    jacobian: [f32; 6],
    weight: f32,
}

type Pair = ([f32; 3], [f32; 3], Option<[f32; 3]>);

fn validate_config(config: &RefinementConfig) -> Result<(), CalibrationError> {
    let values = [
        config.position_tolerance,
        config.rotation_tolerance,
        config.huber_delta,
        config.mesh_huber_delta,
        config.degeneracy_threshold,
        config.damping,
        config.max_correspondence_distance,
        config.minimum_valid_ratio,
    ];
    if values.iter().any(|v| !v.is_finite() || *v < 0.0)
        || config.position_tolerance == 0.0
        || config.rotation_tolerance == 0.0
        || config.huber_delta == 0.0
        || config.mesh_huber_delta == 0.0
        || config.degeneracy_threshold == 0.0
        || config.max_correspondence_distance == 0.0
        || config.minimum_valid_ratio == 0.0
        || config.minimum_valid_ratio > 1.0
    {
        return Err(CalibrationError::InvalidConfig);
    }
    Ok(())
}

fn finite_points(points: &[[f32; 3]]) -> bool {
    points.iter().flatten().all(|v| v.is_finite())
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

fn is_degenerate(points: &[[f32; 3]], threshold: f32) -> bool {
    if points.len() < 3 {
        return true;
    }
    let mut base = 0;
    let mut tip = 0;
    let mut longest = 0.0_f32;
    for i in 0..points.len() {
        for j in (i + 1)..points.len() {
            let d = distance(points[i], points[j]);
            if d > longest {
                longest = d;
                base = i;
                tip = j;
            }
        }
    }
    if longest <= threshold {
        return true;
    }
    let axis = sub(points[tip], points[base]);
    let axis_length = norm(axis);
    let mut third = 0;
    let mut height = 0.0_f32;
    for (index, point) in points.iter().enumerate() {
        let h = norm(cross(axis, sub(*point, points[base]))) / axis_length;
        if h > height {
            height = h;
            third = index;
        }
    }
    if height <= threshold {
        return true;
    }
    let normal = cross(axis, sub(points[third], points[base]));
    let normal_length = norm(normal);
    if normal_length <= threshold {
        return true;
    }
    let thickness = points
        .iter()
        .map(|p| (dot(normal, sub(*p, points[base])) / normal_length).abs())
        .fold(0.0_f32, f32::max);
    thickness <= threshold
}

fn huber_weight(residual: f32, delta: f32) -> f32 {
    if residual.abs() <= 1e-12 {
        1.0
    } else {
        (delta / residual.abs()).min(1.0).sqrt()
    }
}

fn point_jacobian(q: [f32; 3]) -> [[f32; 6]; 3] {
    [
        [1.0, 0.0, 0.0, 0.0, q[2], -q[1]],
        [0.0, 1.0, 0.0, -q[2], 0.0, q[0]],
        [0.0, 0.0, 1.0, q[1], -q[0], 0.0],
    ]
}

fn plane_jacobian(q: [f32; 3], direction: [f32; 3]) -> [f32; 6] {
    let r = cross(q, direction);
    [direction[0], direction[1], direction[2], r[0], r[1], r[2]]
}

fn row_cost(rows: &[Row]) -> (f32, f32) {
    let mut cost = 0.0_f32;
    let mut squared = 0.0_f32;
    for row in rows {
        let weighted = row.weight * row.residual;
        cost += 0.5 * weighted * weighted;
        squared += row.residual * row.residual;
    }
    (cost, (squared / rows.len() as f32).sqrt())
}

fn normal_equations(rows: &[Row]) -> ([[f32; 6]; 6], [f32; 6]) {
    let mut a = [[0.0_f32; 6]; 6];
    let mut b = [0.0_f32; 6];
    for row in rows {
        let weighted = row.jacobian.map(|v| v * row.weight);
        let residual = row.weight * row.residual;
        for i in 0..6 {
            b[i] -= weighted[i] * residual;
            for j in 0..6 {
                a[i][j] += weighted[i] * weighted[j];
            }
        }
    }
    (a, b)
}

fn solve_6x6(matrix: &[[f32; 6]; 6], rhs: &[f32; 6], damping: f32) -> Option<[f32; 6]> {
    let mut a = *matrix;
    let mut b = *rhs;
    for (index, row) in a.iter_mut().enumerate() {
        row[index] += damping * row[index].abs().max(1.0);
    }
    for column in 0..6 {
        let mut pivot = column;
        for row in (column + 1)..6 {
            if a[row][column].abs() > a[pivot][column].abs() {
                pivot = row;
            }
        }
        if a[pivot][column].abs() < 1e-10 {
            return None;
        }
        a.swap(column, pivot);
        b.swap(column, pivot);
        let inv = 1.0 / a[column][column];
        for value in a[column].iter_mut().skip(column) {
            *value *= inv;
        }
        b[column] *= inv;
        let pivot_row = a[column];
        for row in 0..6 {
            if row == column {
                continue;
            }
            let factor = a[row][column];
            if factor == 0.0 {
                continue;
            }
            for (index, value) in a[row].iter_mut().enumerate().skip(column) {
                *value -= factor * pivot_row[index];
            }
            b[row] -= factor * b[column];
        }
    }
    Some(b)
}

fn not_converged(seed: Pose) -> RefinementResult {
    RefinementResult {
        pose: seed,
        success: false,
        status: ConvergenceStatus::NotConverged,
        iterations: 0,
        final_error: 0.0,
    }
}

fn optimize(
    seed: Pose,
    config: &RefinementConfig,
    build_rows: impl Fn(Pose) -> Result<Vec<Row>, CalibrationError>,
) -> Result<RefinementResult, CalibrationError> {
    if config.max_iterations == 0 {
        return Ok(not_converged(seed));
    }
    let mut pose = seed;
    let mut damping = config.damping;
    let mut final_error = 0.0_f32;
    for iteration in 1..=config.max_iterations {
        let rows = build_rows(pose)?;
        if rows.len() < 3 {
            return Err(CalibrationError::Degenerate);
        }
        let (cost, rms) = row_cost(&rows);
        let (matrix, rhs) = normal_equations(&rows);
        let mut accepted = None;
        for _ in 0..8 {
            let Some(delta) = solve_6x6(&matrix, &rhs, damping) else {
                damping *= 10.0;
                continue;
            };
            let candidate = pose.apply_delta(delta);
            let candidate_rows = build_rows(candidate)?;
            let (candidate_cost, candidate_rms) = row_cost(&candidate_rows);
            if candidate_cost < cost {
                accepted = Some((candidate, delta, candidate_rms));
                damping = (damping * 0.3).max(1e-9);
                break;
            }
            damping *= 10.0;
        }
        let Some((candidate, delta, candidate_rms)) = accepted else {
            return Ok(RefinementResult {
                pose,
                success: false,
                status: ConvergenceStatus::Stalled,
                iterations: iteration,
                final_error: rms,
            });
        };
        pose = candidate;
        final_error = candidate_rms;
        let translation_step = norm([delta[0], delta[1], delta[2]]);
        let rotation_step = norm([delta[3], delta[4], delta[5]]);
        if translation_step < config.position_tolerance && rotation_step < config.rotation_tolerance
        {
            return Ok(RefinementResult {
                pose,
                success: true,
                status: ConvergenceStatus::Converged,
                iterations: iteration,
                final_error,
            });
        }
    }
    Ok(RefinementResult {
        pose,
        success: false,
        status: ConvergenceStatus::MaxIterations,
        iterations: config.max_iterations,
        final_error,
    })
}

/// Refine a sensor-to-base pose with ICP.
///
/// # Errors
///
/// Returns [`CalibrationError::Degenerate`] for fewer than three or
/// non-volumetric points, and [`CalibrationError::InvalidConfig`] for an
/// invalid policy.
pub fn refine_icp(
    seed: Pose,
    input: &IcpInput,
    mode: IcpMode,
    config: &RefinementConfig,
) -> Result<RefinementResult, CalibrationError> {
    validate_config(config)?;
    if !seed
        .translation
        .iter()
        .chain(seed.quaternion.iter())
        .all(|v| v.is_finite())
        || !finite_points(&input.source)
        || !finite_points(&input.target)
        || !input.max_correspondence_distance.is_finite()
        || input.max_correspondence_distance <= 0.0
    {
        return Err(CalibrationError::NonFiniteInput);
    }
    if input.source.len() < 3 || input.target.len() < 3 {
        return Err(CalibrationError::Degenerate);
    }
    let aligned = mode == IcpMode::PointToPoint || mode == IcpMode::PointToPlane;
    if aligned && input.source.len() != input.target.len() {
        return Err(CalibrationError::Degenerate);
    }
    let plane = mode == IcpMode::PointToPlane;
    if plane && input.target_normals.as_ref().map(Vec::len) != Some(input.target.len()) {
        return Err(CalibrationError::Degenerate);
    }
    if let Some(normals) = input.target_normals.as_ref()
        && !finite_points(normals)
    {
        return Err(CalibrationError::NonFiniteInput);
    }
    if config.max_iterations == 0 {
        return Ok(not_converged(seed));
    }
    optimize(seed, config, |pose| icp_rows(pose, input, mode, config))
}

fn icp_rows(
    pose: Pose,
    input: &IcpInput,
    mode: IcpMode,
    config: &RefinementConfig,
) -> Result<Vec<Row>, CalibrationError> {
    let mut pairs: Vec<Pair> = Vec::new();
    match mode {
        IcpMode::PointToPoint | IcpMode::PointToPlane => {
            for index in 0..input.source.len() {
                let normal = if mode == IcpMode::PointToPlane {
                    Some(input.target_normals.as_ref().expect("validated above")[index])
                } else {
                    None
                };
                pairs.push((input.source[index], input.target[index], normal));
            }
        }
        IcpMode::Global | IcpMode::Seeded => {
            for source in &input.source {
                let query = pose.transform_point(*source);
                let mut best = None;
                let mut best_distance = f32::INFINITY;
                for (index, target) in input.target.iter().enumerate() {
                    let d = distance(query, *target);
                    if d < best_distance {
                        best_distance = d;
                        best = Some(index);
                    }
                }
                if let Some(index) = best
                    && (mode == IcpMode::Global
                        || best_distance <= input.max_correspondence_distance)
                {
                    let normal = input.target_normals.as_ref().map(|normals| normals[index]);
                    pairs.push((*source, input.target[index], normal));
                }
            }
        }
    }
    if pairs.len() < 3 {
        return Err(CalibrationError::Degenerate);
    }
    let targets: Vec<[f32; 3]> = pairs.iter().map(|pair| pair.1).collect();
    if is_degenerate(&targets, config.degeneracy_threshold) {
        return Err(CalibrationError::Degenerate);
    }
    let mut rows = Vec::with_capacity(pairs.len() * 3);
    let minimum = (pairs.len() as f32 * config.minimum_valid_ratio).ceil() as usize;
    for (source, target, normal) in pairs {
        let q = pose.transform_point(source);
        if let Some(direction) = normal {
            let magnitude = norm(direction);
            if magnitude <= 1e-8 {
                continue;
            }
            let direction = direction.map(|v| v / magnitude);
            let residual = dot(direction, sub(q, target));
            rows.push(Row {
                residual,
                jacobian: plane_jacobian(q, direction),
                weight: huber_weight(residual, config.huber_delta),
            });
        } else {
            let delta = sub(q, target);
            let weight = huber_weight(norm(delta), config.huber_delta);
            for (index, jacobian) in point_jacobian(q).into_iter().enumerate() {
                rows.push(Row {
                    residual: delta[index],
                    jacobian,
                    weight,
                });
            }
        }
    }
    if rows.len() < minimum {
        return Err(CalibrationError::Degenerate);
    }
    Ok(rows)
}

/// Refine a sensor-to-base pose against a triangle mesh distance field.
///
/// # Errors
///
/// Returns [`CalibrationError::EmptyMesh`] for an empty mesh and
/// [`CalibrationError::Degenerate`] when too few points are within range.
pub fn refine_mesh_distance(
    seed: Pose,
    input: &MeshRefinementInput<'_>,
    mode: IcpMode,
    config: &RefinementConfig,
) -> Result<RefinementResult, CalibrationError> {
    validate_config(config)?;
    if !seed
        .translation
        .iter()
        .chain(seed.quaternion.iter())
        .all(|v| v.is_finite())
        || !finite_points(input.points)
        || !input.max_distance.is_finite()
        || input.max_distance <= 0.0
    {
        return Err(CalibrationError::NonFiniteInput);
    }
    if input.points.len() < 3 {
        return Err(CalibrationError::Degenerate);
    }
    if config.max_iterations == 0 {
        return Ok(not_converged(seed));
    }
    optimize(seed, config, |pose| mesh_rows(pose, input, mode, config))
}

fn mesh_rows(
    pose: Pose,
    input: &MeshRefinementInput<'_>,
    mode: IcpMode,
    config: &RefinementConfig,
) -> Result<Vec<Row>, CalibrationError> {
    let radius = if mode == IcpMode::Global {
        f32::INFINITY
    } else {
        input.max_distance
    };
    let mut rows = Vec::new();
    for point in input.points {
        let q = pose.transform_point(*point);
        let (distance, gradient) = input.mesh.distance_and_gradient(q)?;
        if !distance.is_finite() || distance > radius {
            continue;
        }
        rows.push(Row {
            residual: distance,
            jacobian: plane_jacobian(q, gradient),
            weight: huber_weight(distance, config.mesh_huber_delta),
        });
    }
    let minimum = (input.points.len() as f32 * config.minimum_valid_ratio).ceil() as usize;
    if rows.len() < minimum || rows.len() < 3 {
        return Err(CalibrationError::Degenerate);
    }
    Ok(rows)
}

/// Refine using explicit index-aligned correspondences.
///
/// # Errors
///
/// Returns [`CalibrationError::Degenerate`] for an insufficient correspondence set.
pub fn refine_correspondences(
    seed: Pose,
    correspondences: &[Correspondence],
    point_to_plane: bool,
    config: &RefinementConfig,
) -> Result<RefinementResult, CalibrationError> {
    let source: Vec<[f32; 3]> = correspondences.iter().map(|c| c.source).collect();
    let target: Vec<[f32; 3]> = correspondences.iter().map(|c| c.target).collect();
    let normals = if point_to_plane {
        Some(
            correspondences
                .iter()
                .map(|c| c.normal.unwrap_or([0.0; 3]))
                .collect(),
        )
    } else {
        None
    };
    let input = IcpInput {
        source,
        target,
        target_normals: normals,
        max_correspondence_distance: config.max_correspondence_distance,
    };
    refine_icp(
        seed,
        &input,
        if point_to_plane {
            IcpMode::PointToPlane
        } else {
            IcpMode::PointToPoint
        },
        config,
    )
}
