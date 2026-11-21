// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Support-polygon cost on the planar center of mass.
//!
//! Mirrors `cost_support_polygon.py` and `ConvexPolygon2DHelper`: the support
//! hull is the padded convex hull of the foot spheres at the first horizon step,
//! and the cost is the clamp of the signed distance from the projected center of
//! mass to that hull, softened by a `0.01` soft-minimum over the hull edges.

use curobo_types::Tensor;

use crate::base::{BaseCostCfg, CostGradient, CostOutput, CostTerm};
use crate::error::CostError;
use crate::tensor_util::{from_vec, require_finite};

/// Padding applied to the cached support hull, in meters.
pub const SUPPORT_PADDING: f32 = 0.05;
/// Soft-minimum temperature over the hull-edge distances.
pub const SUPPORT_SMOOTHING: f32 = 0.01;
/// Inside cost margin target, in meters.
const INSIDE_MARGIN_TARGET: f32 = 0.1;
/// Orientation slack of the point-in-hull test.
const INSIDE_EPSILON: f32 = 1e-8;

/// Configuration of the support-polygon cost.
#[derive(Clone, Debug, PartialEq)]
pub struct SupportPolygonCostCfg {
    /// Weight vector (one entry) and output flags.
    pub base: BaseCostCfg,
    /// Indices of the foot spheres that define the hull.
    pub foot_sphere_indices: Vec<usize>,
    /// Linear weight that rewards staying centered inside the hull.
    pub inside_cost_weight: f32,
}

impl SupportPolygonCostCfg {
    /// Build the configuration with the Python defaults.
    ///
    /// `inside_cost_weight` defaults to `0.001`, as in `CostSupportPolygonCfg`.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::WeightLength`] for a weight other than one entry,
    /// [`CostError::Invalid`] for an empty foot list, and
    /// [`CostError::NegativeParameter`] for a negative inside weight.
    pub fn new(weight: &[f32], foot_sphere_indices: Vec<usize>) -> Result<Self, CostError> {
        if weight.len() != 1 {
            return Err(CostError::WeightLength {
                cost: "support_polygon",
                expected: 1,
                found: weight.len(),
            });
        }
        if foot_sphere_indices.is_empty() {
            return Err(CostError::Invalid {
                what: "support_polygon foot_sphere_indices",
                detail: "at least one foot sphere is required".to_owned(),
            });
        }
        Ok(Self {
            base: BaseCostCfg::new("support_polygon", weight)?,
            foot_sphere_indices,
            inside_cost_weight: 0.001,
        })
    }

    /// Set the inside-centering weight.
    pub fn with_inside_cost_weight(mut self, value: f32) -> Result<Self, CostError> {
        if !value.is_finite() || value < 0.0 {
            return Err(CostError::NegativeParameter {
                what: "support_polygon inside_cost_weight",
                value,
            });
        }
        self.inside_cost_weight = value;
        Ok(self)
    }
}

/// Support-polygon cost with a cached hull per batch row.
#[derive(Clone, Debug, PartialEq)]
pub struct SupportPolygonCost {
    cfg: SupportPolygonCostCfg,
    hulls: Option<Vec<Vec<[f32; 2]>>>,
}

impl SupportPolygonCost {
    /// Build the cost; the hull is computed from the first forward call.
    ///
    /// # Errors
    ///
    /// Returns the [`SupportPolygonCostCfg::new`] failures.
    pub fn new(cfg: SupportPolygonCostCfg) -> Result<Self, CostError> {
        cfg.base.validate("support_polygon", 1)?;
        if cfg.foot_sphere_indices.is_empty() {
            return Err(CostError::Invalid {
                what: "support_polygon foot_sphere_indices",
                detail: "at least one foot sphere is required".to_owned(),
            });
        }
        if !cfg.inside_cost_weight.is_finite() || cfg.inside_cost_weight < 0.0 {
            return Err(CostError::NegativeParameter {
                what: "support_polygon inside_cost_weight",
                value: cfg.inside_cost_weight,
            });
        }
        Ok(Self { cfg, hulls: None })
    }

    /// Configuration this cost evaluates.
    pub fn cfg(&self) -> &SupportPolygonCostCfg {
        &self.cfg
    }

    /// Build and cache the support hulls from vertices `[batch, points, 2]`.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] for a malformed vertex tensor and
    /// [`CostError::NonFinite`] for a non-finite vertex.
    pub fn build_convex_hull(&mut self, vertices: &Tensor) -> Result<(), CostError> {
        let shape = vertices.shape();
        if shape.len() != 3 || shape[2] != 2 {
            return Err(CostError::Shape {
                what: "support_polygon vertices",
                expected: vec![1, 1, 2],
                found: shape.to_vec(),
            });
        }
        require_finite("support_polygon vertices", vertices)?;
        let mut hulls = Vec::with_capacity(shape[0]);
        for batch in 0..shape[0] {
            let mut points = Vec::with_capacity(shape[1]);
            for point in 0..shape[1] {
                let base = (batch * shape[1] + point) * 2;
                points.push([vertices.data()[base], vertices.data()[base + 1]]);
            }
            hulls.push(convex_hull(&points, SUPPORT_PADDING));
        }
        self.hulls = Some(hulls);
        Ok(())
    }

    /// Cached hulls, when built.
    pub fn hulls(&self) -> Option<&[Vec<[f32; 2]>]> {
        self.hulls.as_deref()
    }

    /// Evaluate the cost of the center of mass.
    ///
    /// `robot_com` is `[batch, horizon, 3]`; the projection keeps `x` and `y`.
    /// `robot_spheres` is `[batch, horizon, spheres, 4]` and is read only to
    /// build the hull when none is cached, exactly like the Python cost.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] for a malformed input and
    /// [`CostError::NonFinite`] for a non-finite input.
    pub fn forward(
        &mut self,
        robot_com: &Tensor,
        robot_spheres: &Tensor,
    ) -> Result<CostOutput, CostError> {
        let shape = robot_com.shape();
        if shape.len() != 3 || shape[2] != 3 {
            return Err(CostError::Shape {
                what: "support_polygon robot_com",
                expected: vec![1, 1, 3],
                found: shape.to_vec(),
            });
        }
        require_finite("support_polygon robot_com", robot_com)?;
        let sphere_shape = robot_spheres.shape();
        if sphere_shape.len() != 4 || sphere_shape[3] != 4 || sphere_shape[0] != shape[0] {
            return Err(CostError::Shape {
                what: "support_polygon robot_spheres",
                expected: vec![shape[0], shape[1], sphere_shape[2], 4],
                found: sphere_shape.to_vec(),
            });
        }
        require_finite("support_polygon robot_spheres", robot_spheres)?;
        if sphere_shape[1] < 1 {
            return Err(CostError::Shape {
                what: "support_polygon robot_spheres",
                expected: vec![shape[0], 1, sphere_shape[2], 4],
                found: sphere_shape.to_vec(),
            });
        }
        if self.hulls.is_none() {
            let points = sphere_shape[2];
            let mut vertices =
                Vec::with_capacity(shape[0] * self.cfg.foot_sphere_indices.len() * 2);
            for batch in 0..shape[0] {
                for &index in &self.cfg.foot_sphere_indices {
                    if index >= points {
                        return Err(CostError::Invalid {
                            what: "support_polygon foot_sphere_indices",
                            detail: format!("index {index} is outside {points} spheres"),
                        });
                    }
                    let base = (batch * sphere_shape[1] * points + index) * 4;
                    vertices.push(robot_spheres.data()[base]);
                    vertices.push(robot_spheres.data()[base + 1]);
                }
            }
            let rows = self.cfg.foot_sphere_indices.len();
            let tensor = Tensor::new(&[shape[0], rows, 2], vertices)?;
            self.build_convex_hull(&tensor)?;
        }

        let (batch, horizon) = (shape[0], shape[1]);
        let mut value = vec![0.0f32; batch * horizon];
        let mut gradient = vec![0.0f32; batch * horizon * 2];
        let hulls = self.hulls.as_ref().expect("the hull was just built");
        let weight = self.cfg.base.weight[0];
        for b in 0..batch {
            let hull = &hulls[b];
            for h in 0..horizon {
                let point = [
                    robot_com.data()[(b * horizon + h) * 3],
                    robot_com.data()[(b * horizon + h) * 3 + 1],
                ];
                let (signed, signed_gradient) = signed_distance_to_hull(point, hull);
                let inside = signed < 0.0;
                let (cost, cost_gradient) = if self.cfg.inside_cost_weight > 0.0 {
                    if inside {
                        let margin = INSIDE_MARGIN_TARGET + signed;
                        if margin > 0.0 {
                            (
                                self.cfg.inside_cost_weight * margin,
                                [
                                    self.cfg.inside_cost_weight * signed_gradient[0],
                                    self.cfg.inside_cost_weight * signed_gradient[1],
                                ],
                            )
                        } else {
                            (0.0, [0.0; 2])
                        }
                    } else {
                        (signed, signed_gradient)
                    }
                } else if inside {
                    (0.0, [0.0; 2])
                } else {
                    (signed, signed_gradient)
                };
                value[b * horizon + h] = weight * cost;
                gradient[(b * horizon + h) * 2] = weight * cost_gradient[0];
                gradient[(b * horizon + h) * 2 + 1] = weight * cost_gradient[1];
            }
        }

        Ok(CostOutput::new(
            from_vec(&[batch, horizon], value)?,
            CostGradient {
                center_of_mass: Some(from_vec(&[batch, horizon, 2], gradient)?),
                ..CostGradient::default()
            },
        ))
    }

    /// Evaluate from a robot state's spheres and an explicit center of mass.
    ///
    /// # Errors
    ///
    /// Returns the [`SupportPolygonCost::forward`] failures.
    pub fn forward_state(
        &mut self,
        robot_com: &Tensor,
        state: &curobo_kinematics::KinematicsState,
    ) -> Result<CostOutput, CostError> {
        self.forward(robot_com, state.robot_spheres())
    }
}

impl CostTerm for SupportPolygonCost {
    fn name(&self) -> &'static str {
        "support_polygon"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }
}

/// Compute the padded convex hull of a planar point set.
fn convex_hull(points: &[[f32; 2]], padding: f32) -> Vec<[f32; 2]> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let start_index = start_vertex(points);
    let start = points[start_index];
    let mut others: Vec<([f32; 2], f32, f32)> = points
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != start_index)
        .map(|(_, point)| {
            let delta = [point[0] - start[0], point[1] - start[1]];
            let angle = delta[1].atan2(delta[0]);
            let distance = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
            (*point, angle, distance)
        })
        .collect();
    others.sort_by(|left, right| {
        (left.1 * 1.0e6 + left.2)
            .partial_cmp(&(right.1 * 1.0e6 + right.2))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut hull = vec![start];
    for (point, _, _) in others {
        while hull.len() >= 2 {
            let first = hull[hull.len() - 2];
            let second = hull[hull.len() - 1];
            let cross = (second[0] - first[0]) * (point[1] - first[1])
                - (second[1] - first[1]) * (point[0] - first[0]);
            if cross <= 1.0e-10 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(point);
    }

    if padding > 0.0 && hull.len() > 1 {
        let count = hull.len() as f32;
        let centroid = [
            hull.iter().map(|point| point[0]).sum::<f32>() / count,
            hull.iter().map(|point| point[1]).sum::<f32>() / count,
        ];
        for point in hull.iter_mut() {
            let direction = [point[0] - centroid[0], point[1] - centroid[1]];
            let norm = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
            if norm > 1.0e-8 {
                point[0] += direction[0] / norm * padding;
                point[1] += direction[1] / norm * padding;
            }
        }
    }
    hull
}

/// Index of the lowest, then leftmost, point.
fn start_vertex(points: &[[f32; 2]]) -> usize {
    let minimum_y = points
        .iter()
        .map(|point| point[1])
        .fold(f32::INFINITY, f32::min);
    let mut best = 0usize;
    let mut best_x = f32::INFINITY;
    for (index, point) in points.iter().enumerate() {
        if (point[1] - minimum_y).abs() < 1e-8 && point[0] < best_x {
            best_x = point[0];
            best = index;
        }
    }
    best
}

/// Signed distance from a point to a hull: negative inside, positive outside.
fn signed_distance_to_hull(point: [f32; 2], hull: &[[f32; 2]]) -> (f32, [f32; 2]) {
    if hull.is_empty() {
        return (0.0, [0.0; 2]);
    }
    let inside = point_inside_hull(point, hull);
    let (distance, gradient) = smooth_edge_distance(point, hull);
    if inside {
        (-distance, [-gradient[0], -gradient[1]])
    } else {
        (distance, gradient)
    }
}

/// Point-in-convex-hull test by consistent edge orientation.
fn point_inside_hull(point: [f32; 2], hull: &[[f32; 2]]) -> bool {
    let mut all_positive = true;
    let mut all_negative = true;
    for index in 0..hull.len() {
        let current = hull[index];
        let next = hull[(index + 1) % hull.len()];
        let edge = [next[0] - current[0], next[1] - current[1]];
        let relative = [point[0] - current[0], point[1] - current[1]];
        let cross = edge[0] * relative[1] - edge[1] * relative[0];
        all_positive &= cross >= -INSIDE_EPSILON;
        all_negative &= cross <= INSIDE_EPSILON;
    }
    all_positive || all_negative
}

/// Soft-minimum over the distances from a point to the hull edges.
fn smooth_edge_distance(point: [f32; 2], hull: &[[f32; 2]]) -> (f32, [f32; 2]) {
    let count = hull.len();
    let mut distances = Vec::with_capacity(count);
    let mut gradients = Vec::with_capacity(count);
    for index in 0..count {
        let start = hull[index];
        let end = hull[(index + 1) % count];
        let (distance, gradient) = point_segment_distance(point, start, end);
        distances.push(distance);
        gradients.push(gradient);
    }
    let minimum = distances
        .iter()
        .fold(f32::INFINITY, |left, right| left.min(*right));
    let mut weights = Vec::with_capacity(count);
    let mut total = 0.0f32;
    for distance in &distances {
        let weight = (-(*distance - minimum) / SUPPORT_SMOOTHING).exp();
        total += weight;
        weights.push(weight);
    }
    let mut distance = 0.0f32;
    let mut mean_gradient = [0.0f32; 2];
    for index in 0..count {
        let weight = weights[index] / total;
        distance += weight * distances[index];
        mean_gradient[0] += weight * gradients[index][0];
        mean_gradient[1] += weight * gradients[index][1];
    }
    let mut gradient = [mean_gradient[0], mean_gradient[1]];
    for index in 0..count {
        let weight = weights[index] / total;
        let centered = [
            gradients[index][0] - mean_gradient[0],
            gradients[index][1] - mean_gradient[1],
        ];
        gradient[0] -= weight * distances[index] * centered[0] / SUPPORT_SMOOTHING;
        gradient[1] -= weight * distances[index] * centered[1] / SUPPORT_SMOOTHING;
    }
    (distance, gradient)
}

/// Distance from a point to one segment and its gradient with respect to the point.
fn point_segment_distance(point: [f32; 2], start: [f32; 2], end: [f32; 2]) -> (f32, [f32; 2]) {
    let segment = [end[0] - start[0], end[1] - start[1]];
    let length_squared = (segment[0] * segment[0] + segment[1] * segment[1]).max(1.0e-8);
    let relative = [point[0] - start[0], point[1] - start[1]];
    let projection = relative[0] * segment[0] + relative[1] * segment[1];
    let t = (projection / length_squared).clamp(0.0, 1.0);
    let closest = [start[0] + t * segment[0], start[1] + t * segment[1]];
    let delta = [point[0] - closest[0], point[1] - closest[1]];
    let distance = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
    if distance <= 1.0e-12 {
        return (0.0, [0.0; 2]);
    }
    (distance, [delta[0] / distance, delta[1] / distance])
}
