// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Swept-sphere collision across consecutive trajectory states and the
//! velocity-scaled collision metric.
//!
//! [`SweptCollision`] mirrors cuRobo's `wp_sweep_collision_kernel.py`: an
//! interior state combines its own collision cost with the two half-sweeps to
//! the previous and following samples, so a fast step that crosses an obstacle
//! between samples still reports the collision. Each half-sweep starts by
//! jumping the current clearance (at least the adjusted radius) toward its
//! neighbor and samples at most [`SWEEP_STEPS`] - 1 points, reusing the current
//! signed distance for both half-sweeps, so the cost never depends on a single
//! sample's bounding box.
//!
//! Two conservative rejections guard the exact query, exactly as the Warp
//! kernel's `compute_swept_sphere_clearance_lower_bound` and
//! `is_swept_sphere_outside_obb` do:
//!
//! * the obstacle's world AABB against the current center inflated by the
//!   adjusted radius plus half the largest per-axis sweep displacement, and
//! * the obstacle's own local box against the box spanning the current and
//!   mid-sweep centers inflated by the adjusted radius.
//!
//! Both bounds cover the half-sweep region rather than the current sample
//! alone, so a rejection always proves clearance; the golden suite checks that
//! no contributing sweep is rejected, and [`crate::Scene::swept_sphere_outside`]
//! exposes the same predicate to trajectory validation.
//!
//! [`apply_speed_metric`] is the post-pass form of cuRobo's
//! `wp_speed_metric.py`: it scales an accumulated per-sphere cost by the
//! sphere's central-difference speed and corrects the gradient for trajectory
//! curvature. [`SweptCollisionCfg::enable_speed_metric`] applies the same
//! scaling to each contribution while it is formed, the fused form the Warp
//! kernel uses, and the golden suite checks both forms agree.

use curobo_types::{Se3, Tensor, Vec3};

use crate::collision::{activate_collision, sphere_shape};
use crate::error::SceneError;
use crate::primitive::{is_swept_sphere_outside_box, require_finite, require_non_negative};
use crate::scene::Scene;
use crate::storage::EntryQuery;

/// Samples per half-sweep, cuRobo's `SWEEP_STEPS`.
///
/// One sample is the current state itself, so a half-sweep marches at most
/// `SWEEP_STEPS - 1` further points toward its neighbor.
pub const SWEEP_STEPS: usize = 3;

/// Smallest sphere speed the speed metric scales, in meters per second.
const MIN_METRIC_SPEED: f32 = 1.0e-3;

/// Smallest trajectory timestep the speed metric divides by, in seconds.
const MIN_METRIC_DT: f32 = 1.0e-6;

/// Shortest half-sweep the marching direction is normalized over, in meters.
const SWEEP_DIRECTION_EPS: f32 = 0.001;

/// Clearance beyond which a sweep jumps by the adjusted radius, cuRobo's
/// `compute_sweep_jump` sentinel.
const SWEEP_JUMP_SENTINEL: f32 = 1000.0;

/// Configuration of a swept robot-vs-scene collision query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweptCollisionCfg {
    /// Weight applied to every cost and gradient.
    pub weight: f32,
    /// Distance band over which the cost is quadratic instead of linear.
    pub activation_distance: f32,
    /// Sum every sphere into one cost per state instead of one cost per sphere.
    pub sum_distance: bool,
    /// Replace the buffers instead of accumulating into them.
    pub overwrite_output: bool,
    /// Scale every contributing sphere cost by its speed, cuRobo's
    /// `use_speed_metric`.
    pub enable_speed_metric: bool,
}

impl Default for SweptCollisionCfg {
    fn default() -> Self {
        Self {
            weight: 1.0,
            activation_distance: 0.0,
            sum_distance: false,
            overwrite_output: true,
            enable_speed_metric: false,
        }
    }
}

/// Robot spheres swept between consecutive trajectory states.
///
/// [`SweptCollision::distance`] is `[batch, horizon, num_spheres]`, or
/// `[batch, horizon]` when [`SweptCollisionCfg::sum_distance`] is set;
/// [`SweptCollision::gradient`] is `[batch, horizon, num_spheres, 4]` with a
/// zero fourth component. As in the Warp kernel, the per-sphere gradient is
/// written in both modes; `sum_distance` only changes how the cost is reduced.
/// Boundary states sweep toward their single neighbor, mirroring the kernel's
/// `has_previous` / `has_following` guards.
#[derive(Debug)]
pub struct SweptCollision {
    cfg: SweptCollisionCfg,
    distance: Tensor,
    gradient: Tensor,
}

impl SweptCollision {
    /// Build the query.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::NonFinite`] for a non-finite weight or activation
    /// distance and [`SceneError::OutOfRange`] for a negative activation
    /// distance.
    pub fn new(cfg: SweptCollisionCfg) -> Result<Self, SceneError> {
        require_finite("swept collision weight", cfg.weight)?;
        require_non_negative(
            "swept collision activation distance",
            cfg.activation_distance,
        )?;
        Ok(Self {
            cfg,
            distance: Tensor::zeros(&[1, 1, 1])?,
            gradient: Tensor::zeros(&[1, 1, 1, 4])?,
        })
    }

    /// Configuration this query evaluates.
    pub fn cfg(&self) -> &SweptCollisionCfg {
        &self.cfg
    }

    /// Per-sphere distance, `[batch, horizon, num_spheres]`, or per state
    /// `[batch, horizon]` when the query sums.
    pub fn distance(&self) -> &Tensor {
        &self.distance
    }

    /// Per-sphere gradient, `[batch, horizon, num_spheres, 4]`.
    pub fn gradient(&self) -> &Tensor {
        &self.gradient
    }

    /// Evaluate the swept collision of robot spheres
    /// `[batch, horizon, num_spheres, 4]`.
    ///
    /// `dt` is the time between consecutive states. cuRobo's kernel reads one
    /// scalar timestep for the whole batch (`speed_dt[0]`) and clamps it to
    /// `1e-6`; the caller validates its `trajectory_dt` tensor. A negative
    /// radius marks an inactive sphere and matches the kernel's
    /// `sphere.w >= 0` guard.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::TensorShape`] when the shape is not
    /// `[batch, horizon, num_spheres, 4]` and [`SceneError::NonFinite`] for a
    /// non-finite sphere or timestep.
    pub fn forward(&mut self, scene: &Scene, spheres: &Tensor, dt: f32) -> Result<(), SceneError> {
        let [batch, horizon, count] = sphere_shape(spheres, "swept robot spheres")?;
        require_finite("swept trajectory dt", dt)?;
        self.setup_buffers(batch, horizon, count)?;
        let weight = self.cfg.weight;
        let eta = self.cfg.activation_distance;
        let sum_distance = self.cfg.sum_distance;
        let overwrite = self.cfg.overwrite_output;
        let speed_metric = self.cfg.enable_speed_metric;
        let dt = dt.max(MIN_METRIC_DT);

        if overwrite {
            for value in self.distance.data_mut() {
                *value = 0.0;
            }
            for value in self.gradient.data_mut() {
                *value = 0.0;
            }
        }

        let data = spheres.data();
        for b in 0..batch {
            for h in 0..horizon {
                let state = b * horizon + h;
                let mut state_cost = 0.0f32;
                for sphere in 0..count {
                    let offset = (state * count + sphere) * 4;
                    let radius = data[offset + 3];
                    let current = point(data, offset);
                    let has_previous = h > 0;
                    let has_following = h + 1 < horizon;
                    let sample = SweepSample {
                        current,
                        previous: if has_previous {
                            point(data, offset - count * 4)
                        } else {
                            current
                        },
                        following: if has_following {
                            point(data, offset + count * 4)
                        } else {
                            current
                        },
                        has_previous,
                        has_following,
                    };
                    let accumulator = if radius >= 0.0 {
                        swept_contribution(scene, sample, radius + eta, eta)
                    } else {
                        [0.0f32; 4]
                    };
                    let mut weighted = [
                        weight * accumulator[0],
                        weight * accumulator[1],
                        weight * accumulator[2],
                        weight * accumulator[3],
                    ];
                    if speed_metric && has_previous && has_following {
                        weighted = apply_speed_metric_to_contribution(
                            weighted,
                            sample.previous,
                            sample.current,
                            sample.following,
                            dt,
                        );
                    }

                    let base = (state * count + sphere) * 4;
                    if overwrite {
                        self.gradient.data_mut()[base] = weighted[1];
                        self.gradient.data_mut()[base + 1] = weighted[2];
                        self.gradient.data_mut()[base + 2] = weighted[3];
                        self.gradient.data_mut()[base + 3] = 0.0;
                    } else if weighted[0] > 0.0 {
                        self.gradient.data_mut()[base] += weighted[1];
                        self.gradient.data_mut()[base + 1] += weighted[2];
                        self.gradient.data_mut()[base + 2] += weighted[3];
                    }
                    if sum_distance {
                        state_cost += weighted[0];
                    } else if overwrite {
                        self.distance.data_mut()[state * count + sphere] = weighted[0];
                    } else if weighted[0] > 0.0 {
                        self.distance.data_mut()[state * count + sphere] += weighted[0];
                    }
                }
                if sum_distance {
                    self.distance.data_mut()[state] += state_cost;
                }
            }
        }
        Ok(())
    }

    fn setup_buffers(
        &mut self,
        batch: usize,
        horizon: usize,
        count: usize,
    ) -> Result<(), SceneError> {
        let current = self.distance.shape();
        let matches = if self.cfg.sum_distance {
            current == [batch, horizon]
        } else {
            current == [batch, horizon, count]
        };
        if !matches {
            self.distance = Tensor::zeros(&if self.cfg.sum_distance {
                vec![batch, horizon]
            } else {
                vec![batch, horizon, count]
            })?;
        }
        let gradient_shape = [batch, horizon, count, 4];
        if self.gradient.shape() != gradient_shape {
            self.gradient = Tensor::zeros(&gradient_shape)?;
        }
        Ok(())
    }
}

/// One sphere's current center and the two trajectory neighbors it sweeps to.
#[derive(Clone, Copy, Debug)]
struct SweepSample {
    current: Vec3,
    previous: Vec3,
    following: Vec3,
    has_previous: bool,
    has_following: bool,
}

/// The same sweep expressed in one obstacle's local frame.
#[derive(Clone, Copy, Debug)]
struct LocalSweep {
    current: Vec3,
    previous: Vec3,
    following: Vec3,
    has_previous: bool,
    has_following: bool,
}

impl SweepSample {
    fn local(self, entry: &dyn EntryQuery) -> LocalSweep {
        let current = entry.inverse().transform_point(self.current);
        LocalSweep {
            current,
            previous: if self.has_previous {
                entry.inverse().transform_point(self.previous)
            } else {
                current
            },
            following: if self.has_following {
                entry.inverse().transform_point(self.following)
            } else {
                current
            },
            has_previous: self.has_previous,
            has_following: self.has_following,
        }
    }

    /// Half the largest per-axis displacement to either neighbor.
    fn reach(self) -> f32 {
        let mut reach = 0.0f32;
        if self.has_previous {
            reach = reach.max(0.5 * max_component(self.previous - self.current));
        }
        if self.has_following {
            reach = reach.max(0.5 * max_component(self.following - self.current));
        }
        reach
    }
}

/// Compute the unweighted world-frame sweep contribution of one sphere.
///
/// The cost is the current activation plus both half-sweeps, each of which adds
/// the current activation once and up to `SWEEP_STEPS - 1` marched samples,
/// mirroring `compute_prepared_swept_collision_contribution`.
fn swept_contribution(
    scene: &Scene,
    sample: SweepSample,
    radius_adjusted: f32,
    eta: f32,
) -> [f32; 4] {
    // The halves reach this far from `current`, so a bound that covers them
    // cannot reject a contact.
    let query_reach = radius_adjusted + sample.reach();

    let mut total = [0.0f32; 4];
    scene.visit_entries(&mut |_, entry| {
        let bounds = entry.swept_bounds(radius_adjusted);
        if let Some((center, half_extents)) = bounds
            && world_aabb_is_clear(
                entry.pose(),
                center,
                half_extents,
                sample.current,
                query_reach,
            )
        {
            return;
        }
        let local = sample.local(entry);
        if let Some((center, half_extents)) = bounds
            && is_swept_sphere_outside_box(
                local.current,
                local.previous,
                local.following,
                center,
                half_extents,
                radius_adjusted,
            )
        {
            return;
        }
        let contribution = prepared_swept_contribution(entry, local, radius_adjusted, eta);
        for axis in 0..4 {
            total[axis] += contribution[axis];
        }
    });
    total
}

/// Whether the obstacle's world AABB is provably clear of the sweep.
///
/// Mirrors `compute_swept_sphere_clearance_lower_bound`: every sampled center
/// lies within `reach` of `current` on every axis, so separation from the
/// obstacle AABB by more than `reach` proves clearance.
fn world_aabb_is_clear(
    pose: Se3,
    center: Vec3,
    half_extents: Vec3,
    current: Vec3,
    reach: f32,
) -> bool {
    let world_center = pose.transform_point(center).to_array();
    let current = current.to_array();
    let half = half_extents.to_array();
    let rotation = pose.rotation().to_rows();
    for (axis, world) in world_center.iter().enumerate() {
        let extent = rotation[axis][0].abs() * half[0]
            + rotation[axis][1].abs() * half[1]
            + rotation[axis][2].abs() * half[2];
        if (current[axis] - world).abs() - extent - reach > 0.0 {
            return true;
        }
    }
    false
}

/// One obstacle's local-frame sweep contribution, rotated into the world.
fn prepared_swept_contribution(
    entry: &dyn EntryQuery,
    local: LocalSweep,
    radius_adjusted: f32,
    eta: f32,
) -> [f32; 4] {
    let (current, current_penetration) =
        activated_local(entry, local.current, radius_adjusted, eta);
    let mut contribution = current;
    if local.has_previous && SWEEP_STEPS > 0 {
        contribution = add(
            contribution,
            sweep_segment(
                entry,
                local.current,
                local.previous,
                radius_adjusted,
                eta,
                current_penetration,
                current,
            ),
        );
    }
    if local.has_following && SWEEP_STEPS > 0 {
        contribution = add(
            contribution,
            sweep_segment(
                entry,
                local.current,
                local.following,
                radius_adjusted,
                eta,
                current_penetration,
                current,
            ),
        );
    }
    if contribution[0] > 0.0 {
        let gradient = entry.pose().transform_vector(
            Vec3::from_array([contribution[1], contribution[2], contribution[3]])
                .expect("a local collision gradient is finite"),
        );
        [contribution[0], gradient.x(), gradient.y(), gradient.z()]
    } else {
        [0.0; 4]
    }
}

/// March one half-sweep and return its accumulated contribution.
///
/// The first sample sits at the current clearance (or the adjusted radius,
/// whichever is farther), so the sphere surface reaches the obstacle without
/// needing the segment midpoint to be inside it.
fn sweep_segment(
    entry: &dyn EntryQuery,
    local_current: Vec3,
    local_neighbor: Vec3,
    radius_adjusted: f32,
    eta: f32,
    current_penetration: f32,
    current_contribution: [f32; 4],
) -> [f32; 4] {
    let segment = local_neighbor - local_current;
    let half_distance = segment.norm() * 0.5;
    let mut contribution = [0.0f32; 4];
    if half_distance > 0.0 {
        contribution = current_contribution;
        let mut jump = sweep_jump(current_penetration, radius_adjusted);
        let direction = segment * (0.5 / half_distance.max(SWEEP_DIRECTION_EPS));
        for _ in 0..(SWEEP_STEPS - 1) {
            if jump >= half_distance {
                break;
            }
            let local = local_current + direction * jump;
            let (contribution_at, penetration) =
                activated_local(entry, local, radius_adjusted, eta);
            contribution = add(contribution, contribution_at);
            jump += sweep_jump(penetration, radius_adjusted);
        }
    }
    contribution
}

/// Distance to the next sweep sample, cuRobo's `compute_sweep_jump`.
fn sweep_jump(penetration: f32, radius_adjusted: f32) -> f32 {
    if penetration > 0.0 {
        return penetration;
    }
    let clearance = -penetration;
    if clearance >= SWEEP_JUMP_SENTINEL {
        return radius_adjusted;
    }
    clearance.max(radius_adjusted)
}

/// One local-frame activated collision contribution and its penetration at a
/// sweep sample.
fn activated_local(
    entry: &dyn EntryQuery,
    local: Vec3,
    radius_adjusted: f32,
    eta: f32,
) -> ([f32; 4], f32) {
    let (sdf, gradient) = entry.local_sdf_with_gradient(local, radius_adjusted);
    let penetration = -sdf + radius_adjusted;
    let (cost, scale) = activate_collision(penetration, eta);
    (
        [
            cost,
            scale * gradient.x(),
            scale * gradient.y(),
            scale * gradient.z(),
        ],
        penetration,
    )
}

fn add(mut left: [f32; 4], right: [f32; 4]) -> [f32; 4] {
    for axis in 0..4 {
        left[axis] += right[axis];
    }
    left
}

fn max_component(vector: Vec3) -> f32 {
    vector.x().abs().max(vector.y()).max(vector.z())
}

fn point(data: &[f32], offset: usize) -> Vec3 {
    Vec3::from_array([data[offset], data[offset + 1], data[offset + 2]])
        .expect("the sphere tensor is finite")
}

/// Scale one weighted sphere contribution by the sphere's speed.
///
/// Mirrors `apply_speed_metric_to_contribution`: the cost is multiplied by the
/// central-difference speed and the gradient loses its along-velocity component
/// and gains the orthogonal component of the trajectory curvature.
fn apply_speed_metric_to_contribution(
    contribution: [f32; 4],
    previous: Vec3,
    current: Vec3,
    following: Vec3,
    dt: f32,
) -> [f32; 4] {
    if contribution[0] <= 0.0 {
        return contribution;
    }
    let velocity = (following - previous) * (0.5 / dt);
    let speed = velocity.norm();
    if speed < MIN_METRIC_SPEED {
        return contribution;
    }
    let acceleration = (previous + following - current * 2.0) * (1.0 / (dt * dt));
    let direction = velocity * (1.0 / speed);
    let curvature = acceleration * (1.0 / (speed * speed));
    let gradient = Vec3::from_array([contribution[1], contribution[2], contribution[3]])
        .expect("a collision gradient is finite");
    let orthogonal_gradient = gradient - direction * direction.dot(gradient);
    let orthogonal_curvature = curvature - direction * direction.dot(curvature);
    let scaled = (orthogonal_gradient - orthogonal_curvature * contribution[0]) * speed;
    [speed * contribution[0], scaled.x(), scaled.y(), scaled.z()]
}

/// Apply the speed metric to accumulated per-sphere distance and gradient
/// buffers.
///
/// Mirrors `wp_speed_metric.py`: interior states only, a state whose cost is
/// not positive is left alone, and a sphere slower than `1e-3` m/s is not
/// scaled. `spheres` is `[batch, horizon, num_spheres, 4]`; `distance` holds
/// `batch * horizon * num_spheres` values and `gradient` is
/// `[batch, horizon, num_spheres, 4]`.
///
/// The fused form, [`SweptCollisionCfg::enable_speed_metric`], produces the
/// same result because it applies this scaling to each contribution before
/// summing; the two agree to float32 rounding.
///
/// # Errors
///
/// Returns [`SceneError::TensorShape`] for a shape mismatch and
/// [`SceneError::NonFinite`] for a non-finite sphere or timestep.
pub fn apply_speed_metric(
    spheres: &Tensor,
    dt: f32,
    distance: &mut Tensor,
    gradient: &mut Tensor,
) -> Result<(), SceneError> {
    let [batch, horizon, count] = sphere_shape(spheres, "speed metric spheres")?;
    require_finite("speed metric dt", dt)?;
    let states = batch * horizon * count;
    if distance.len() != states {
        return Err(SceneError::TensorShape {
            what: "speed metric distance",
            expected: "[batch, horizon, num_spheres]",
            found: distance.shape().to_vec(),
        });
    }
    let gradient_shape = [batch, horizon, count, 4];
    if gradient.shape() != gradient_shape {
        return Err(SceneError::TensorShape {
            what: "speed metric gradient",
            expected: "[batch, horizon, num_spheres, 4]",
            found: gradient.shape().to_vec(),
        });
    }
    if horizon < 3 {
        // No interior state has both neighbors.
        return Ok(());
    }
    let dt = dt.max(MIN_METRIC_DT);
    let data = spheres.data();
    let distances = distance.data_mut();
    let gradients = gradient.data_mut();
    for b in 0..batch {
        for h in 1..horizon - 1 {
            let state = b * horizon + h;
            for sphere in 0..count {
                let index = state * count + sphere;
                let cost = distances[index];
                if cost <= 0.0 {
                    continue;
                }
                let contribution = [
                    cost,
                    gradients[index * 4],
                    gradients[index * 4 + 1],
                    gradients[index * 4 + 2],
                ];
                let scaled = apply_speed_metric_to_contribution(
                    contribution,
                    point(data, index * 4 - count * 4),
                    point(data, index * 4),
                    point(data, index * 4 + count * 4),
                    dt,
                );
                distances[index] = scaled[0];
                gradients[index * 4] = scaled[1];
                gradients[index * 4 + 1] = scaled[2];
                gradients[index * 4 + 2] = scaled[3];
            }
        }
    }
    Ok(())
}
