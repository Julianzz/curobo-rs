// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot-vs-scene and robot self-collision costs.
//!
//! Mirrors `cost_scene_collision.py` and `cost_self_collision.py` on top of the
//! collision queries of `curobo-collision`. Both terms report the per-state cost
//! in `[batch, horizon]` and the per-sphere cotangent in
//! `[batch, horizon, spheres, 4]`, which is the input the rollout maps back to
//! joint space.

use curobo_collision::{
    MultiEnvScene, Scene, SceneCollision, SceneCollisionCfg, SelfCollision, SelfCollisionCfg,
    SelfCollisionReduction, SweptCollision, SweptCollisionCfg,
};
use curobo_model::KinematicsModel;
use curobo_types::Tensor;

use crate::base::{BaseCostCfg, CostGradient, CostOutput, CostTerm};
use crate::error::CostError;
use crate::tensor_util::require_finite;

/// Configuration of the robot-vs-scene collision cost.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneCollisionCostCfg {
    /// Weight vector (one entry) and output flags.
    pub base: BaseCostCfg,
    /// Distance band over which the cost is quadratic instead of linear.
    pub activation_distance: f32,
    /// Sum every sphere into one cost instead of taking the maximum.
    pub sum_distance: bool,
    /// Sweep spheres between consecutive trajectory states.
    pub use_sweep: bool,
    /// Scale every contributing sphere cost by its speed.
    pub use_speed_metric: bool,
}

impl SceneCollisionCostCfg {
    /// Build the configuration with the Python defaults.
    ///
    /// Defaults are `activation_distance = 0`, `sum_distance = true`, discrete
    /// collision, and no speed metric.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::WeightLength`] for a weight other than one entry and
    /// [`CostError::NegativeParameter`] for a negative activation distance.
    pub fn new(weight: &[f32], activation_distance: f32) -> Result<Self, CostError> {
        if weight.len() != 1 {
            return Err(CostError::WeightLength {
                cost: "scene_collision",
                expected: 1,
                found: weight.len(),
            });
        }
        if !activation_distance.is_finite() || activation_distance < 0.0 {
            return Err(CostError::NegativeParameter {
                what: "scene collision activation distance",
                value: activation_distance,
            });
        }
        Ok(Self {
            base: BaseCostCfg::new("scene_collision", weight)?,
            activation_distance,
            sum_distance: true,
            use_sweep: false,
            use_speed_metric: false,
        })
    }

    /// Enable or disable the swept query and its speed metric.
    pub fn with_sweep(mut self, use_sweep: bool, use_speed_metric: bool) -> Self {
        self.use_sweep = use_sweep;
        self.use_speed_metric = use_speed_metric;
        self
    }

    /// Choose the maximum instead of the sum over spheres.
    pub fn with_sum_distance(mut self, sum_distance: bool) -> Self {
        self.sum_distance = sum_distance;
        self
    }
}

/// Robot-vs-scene collision cost.
pub struct SceneCollisionCost {
    cfg: SceneCollisionCostCfg,
    discrete: SceneCollision,
    swept: Option<SweptCollision>,
}

impl SceneCollisionCost {
    /// Build the cost and its reusable collision buffers.
    ///
    /// # Errors
    ///
    /// Returns the configuration and collision-query validation failures.
    pub fn new(cfg: SceneCollisionCostCfg) -> Result<Self, CostError> {
        cfg.base.validate("scene_collision", 1)?;
        let weight = cfg.base.weight[0];
        let discrete = SceneCollision::new(SceneCollisionCfg {
            weight,
            activation_distance: cfg.activation_distance,
            sum_distance: cfg.sum_distance,
            overwrite_output: true,
        })?;
        let swept = if cfg.use_sweep {
            Some(SweptCollision::new(SweptCollisionCfg {
                weight,
                activation_distance: cfg.activation_distance,
                sum_distance: cfg.sum_distance,
                overwrite_output: true,
                enable_speed_metric: cfg.use_speed_metric,
            })?)
        } else {
            None
        };
        Ok(Self {
            cfg,
            discrete,
            swept,
        })
    }

    /// Configuration this cost evaluates.
    pub fn cfg(&self) -> &SceneCollisionCostCfg {
        &self.cfg
    }

    /// Per-sphere distance of the last discrete query, `[batch, horizon, spheres]`.
    pub fn sphere_distance(&self) -> &Tensor {
        self.discrete.distance()
    }

    /// Evaluate the collision cost of robot spheres `[batch, horizon, spheres, 4]`.
    ///
    /// `dt` is required when the swept query is enabled and is the time between
    /// consecutive trajectory states.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] when the swept query has no timestep and
    /// the shape and finiteness failures of the collision query.
    pub fn forward(
        &mut self,
        scene: &Scene,
        spheres: &Tensor,
        dt: Option<f32>,
    ) -> Result<CostOutput, CostError> {
        let shape = spheres.shape();
        if shape.len() != 4 || shape[3] != 4 {
            return Err(CostError::Shape {
                what: "scene_collision spheres",
                expected: vec![shape[0], shape[1], shape[2], 4],
                found: shape.to_vec(),
            });
        }
        require_finite("scene_collision spheres", spheres)?;
        if let Some(swept) = self.swept.as_mut() {
            let dt = dt.ok_or_else(|| CostError::Invalid {
                what: "scene_collision trajectory_dt",
                detail: "the swept query needs a timestep".to_owned(),
            })?;
            swept.forward(scene, spheres, dt)?;
            let distance = swept.distance().clone();
            let gradient = swept.gradient().clone();
            return self.finish(&distance, &gradient);
        }
        self.discrete.forward(scene, spheres)?;
        self.finish(self.discrete.distance(), self.discrete.gradient())
    }

    /// Evaluate every batch row against the environment it names.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`SceneCollisionCost::forward`] plus the
    /// environment-index failures of the multi-environment query.
    pub fn forward_multi_env(
        &mut self,
        scene: &MultiEnvScene,
        spheres: &Tensor,
        env_query_idx: &[u32],
        _dt: Option<f32>,
    ) -> Result<CostOutput, CostError> {
        if self.swept.is_some() {
            return Err(CostError::Invalid {
                what: "scene_collision forward_multi_env",
                detail: "the swept query supports one scene at a time".to_owned(),
            });
        }
        self.discrete
            .forward_multi_env(scene, spheres, env_query_idx)?;
        self.finish(self.discrete.distance(), self.discrete.gradient())
    }

    /// Evaluate into a preallocated collision output.
    pub fn forward_into(
        &mut self,
        output: &mut CostOutput,
        scene: &Scene,
        spheres: &Tensor,
        dt: Option<f32>,
    ) -> Result<(), CostError> {
        let shape = spheres.shape();
        if shape.len() != 4 || shape[3] != 4 {
            return Err(CostError::Shape {
                what: "scene_collision spheres",
                expected: vec![shape[0], shape[1], shape[2], 4],
                found: shape.to_vec(),
            });
        }
        require_finite("scene_collision spheres", spheres)?;
        if let Some(swept) = self.swept.as_mut() {
            let dt = dt.ok_or_else(|| CostError::Invalid {
                what: "scene_collision trajectory_dt",
                detail: "the swept query needs a timestep".to_owned(),
            })?;
            swept.forward(scene, spheres, dt)?;
            let distance = swept.distance();
            let gradient = swept.gradient();
            return Self::finish_into(self.cfg.base.convert_to_binary, output, distance, gradient);
        }
        self.discrete.forward(scene, spheres)?;
        let distance = self.discrete.distance();
        let gradient = self.discrete.gradient();
        Self::finish_into(self.cfg.base.convert_to_binary, output, distance, gradient)
    }

    fn finish(&self, distance: &Tensor, gradient: &Tensor) -> Result<CostOutput, CostError> {
        let shape = gradient.shape();
        let mut output = CostOutput::zeros(&shape[..2], shape)?;
        Self::finish_into(
            self.cfg.base.convert_to_binary,
            &mut output,
            distance,
            gradient,
        )?;
        Ok(output)
    }

    fn finish_into(
        convert_to_binary: bool,
        output: &mut CostOutput,
        distance: &Tensor,
        gradient: &Tensor,
    ) -> Result<(), CostError> {
        let shape = gradient.shape();
        let (batch, horizon) = (shape[0], shape[1]);
        if output.value.shape() != [batch, horizon]
            || output
                .gradient
                .spheres
                .as_ref()
                .is_none_or(|value| value.shape() != shape)
        {
            return Err(CostError::Shape {
                what: "scene_collision output",
                expected: shape.to_vec(),
                found: output.value.shape().to_vec(),
            });
        }
        let value = output.value.data_mut();
        if distance.shape() == [batch, horizon] {
            value.copy_from_slice(distance.data());
        } else if distance.shape() == [batch, horizon, shape[2]] {
            for (state, slot) in value.iter_mut().enumerate() {
                let mut maximum = 0.0f32;
                for sphere in 0..shape[2] {
                    maximum = maximum.max(distance.data()[state * shape[2] + sphere]);
                }
                *slot = maximum;
            }
        } else {
            return Err(CostError::Shape {
                what: "scene_collision distance",
                expected: vec![batch, horizon],
                found: distance.shape().to_vec(),
            });
        }
        output
            .gradient
            .spheres
            .as_mut()
            .expect("the output shape check installed a sphere gradient")
            .data_mut()
            .copy_from_slice(gradient.data());
        if convert_to_binary {
            for slot in value.iter_mut() {
                *slot = slot.min(1.0);
                if *slot > 0.0 {
                    *slot += 1.0;
                }
            }
        }
        Ok(())
    }
}

impl CostTerm for SceneCollisionCost {
    fn name(&self) -> &'static str {
        "scene_collision"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }

    fn activation_distance(&self) -> &[f32] {
        std::slice::from_ref(&self.cfg.activation_distance)
    }
}

/// Configuration of the robot self-collision cost.
#[derive(Clone, Debug, PartialEq)]
pub struct SelfCollisionCostCfg {
    /// Weight vector (one entry) and output flags.
    pub base: BaseCostCfg,
    /// Number of dense steps each action expands to.
    pub interpolation_steps: usize,
    /// Reduction over the sphere pairs.
    pub reduction: SelfCollisionReduction,
}

impl SelfCollisionCostCfg {
    /// Build the configuration with the Python defaults.
    ///
    /// Defaults are `interpolation_steps = 1` and the maximum-pair reduction.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::WeightLength`] for a weight other than one entry and
    /// [`CostError::Invalid`] for `interpolation_steps = 0`.
    pub fn new(weight: &[f32], interpolation_steps: usize) -> Result<Self, CostError> {
        if weight.len() != 1 {
            return Err(CostError::WeightLength {
                cost: "self_collision",
                expected: 1,
                found: weight.len(),
            });
        }
        if interpolation_steps == 0 {
            return Err(CostError::Invalid {
                what: "self_collision interpolation_steps",
                detail: "must be at least 1".to_owned(),
            });
        }
        Ok(Self {
            base: BaseCostCfg::new("self_collision", weight)?,
            interpolation_steps,
            reduction: SelfCollisionReduction::Max,
        })
    }

    /// Select the pair reduction.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] when both `sum_collisions` and
    /// `per_sphere_max_collisions` are requested, which the Python cost rejects.
    pub fn with_reduction(
        mut self,
        sum_collisions: bool,
        per_sphere_max_collisions: bool,
    ) -> Result<Self, CostError> {
        if sum_collisions && per_sphere_max_collisions {
            return Err(CostError::Invalid {
                what: "self_collision reduction",
                detail: "sum and per-sphere maximum are mutually exclusive".to_owned(),
            });
        }
        self.reduction = if sum_collisions {
            SelfCollisionReduction::Sum
        } else if per_sphere_max_collisions {
            SelfCollisionReduction::PerSphereMax
        } else {
            SelfCollisionReduction::Max
        };
        Ok(self)
    }

    /// Weight after the manager's interpolation-step division.
    pub fn effective_weight(&self) -> f32 {
        if self.interpolation_steps > 1 {
            self.base.weight[0] / self.interpolation_steps as f32
        } else {
            self.base.weight[0]
        }
    }
}

/// Robot self-collision cost.
pub struct SelfCollisionCost {
    cfg: SelfCollisionCostCfg,
    effective_weight: f32,
    query: SelfCollision,
}

impl SelfCollisionCost {
    /// Build the cost from the robot model.
    ///
    /// The weight is divided by `interpolation_steps` exactly where the Python
    /// cost manager divides it, so the effective weight and the configured
    /// weight differ for that term alone.
    ///
    /// # Errors
    ///
    /// Returns the configuration and collision-table validation failures.
    pub fn new(model: &KinematicsModel, cfg: SelfCollisionCostCfg) -> Result<Self, CostError> {
        cfg.base.validate("self_collision", 1)?;
        if cfg.interpolation_steps == 0 {
            return Err(CostError::Invalid {
                what: "self_collision interpolation_steps",
                detail: "must be at least 1".to_owned(),
            });
        }
        let effective_weight = cfg.effective_weight();
        let query = SelfCollision::new(
            model,
            SelfCollisionCfg {
                weight: effective_weight,
                reduction: cfg.reduction,
            },
        )?;
        Ok(Self {
            cfg,
            effective_weight,
            query,
        })
    }

    /// Configuration this cost evaluates.
    pub fn cfg(&self) -> &SelfCollisionCostCfg {
        &self.cfg
    }

    /// Weight the query applies after the interpolation-step division.
    pub fn effective_weight(&self) -> f32 {
        self.effective_weight
    }

    /// Whether any sphere pair can contribute.
    pub fn has_pairs(&self) -> bool {
        !self.query.table().pairs().is_empty()
    }

    /// Evaluate the cost of robot spheres `[batch, horizon, spheres, 4]`.
    ///
    /// # Errors
    ///
    /// Returns the shape and finiteness failures of the collision query.
    pub fn forward(&mut self, spheres: &Tensor) -> Result<CostOutput, CostError> {
        let shape = spheres.shape();
        if shape.len() != 4 || shape[3] != 4 {
            return Err(CostError::Shape {
                what: "self_collision spheres",
                expected: vec![shape[0], shape[1], shape[2], 4],
                found: shape.to_vec(),
            });
        }
        require_finite("self_collision spheres", spheres)?;
        self.query.forward(spheres)?;
        let distance = self.query.distance();
        let shape = distance.shape();
        let output = CostOutput::new(
            Tensor::new(shape, distance.data().to_vec())?,
            CostGradient {
                spheres: Some(self.query.gradient().clone()),
                ..CostGradient::default()
            },
        );
        Ok(if self.cfg.base.convert_to_binary {
            output.into_binary()
        } else {
            output
        })
    }

    /// Evaluate into a preallocated self-collision output.
    pub fn forward_into(
        &mut self,
        output: &mut CostOutput,
        spheres: &Tensor,
    ) -> Result<(), CostError> {
        let shape = spheres.shape();
        if shape.len() != 4 || shape[3] != 4 {
            return Err(CostError::Shape {
                what: "self_collision spheres",
                expected: vec![shape[0], shape[1], shape[2], 4],
                found: shape.to_vec(),
            });
        }
        require_finite("self_collision spheres", spheres)?;
        self.query.forward(spheres)?;
        let distance = self.query.distance();
        let gradient = self.query.gradient();
        if output.value.shape() != distance.shape()
            || output
                .gradient
                .spheres
                .as_ref()
                .is_none_or(|value| value.shape() != gradient.shape())
        {
            return Err(CostError::Shape {
                what: "self_collision output",
                expected: distance.shape().to_vec(),
                found: output.value.shape().to_vec(),
            });
        }
        output.value.data_mut().copy_from_slice(distance.data());
        output
            .gradient
            .spheres
            .as_mut()
            .expect("the output shape check installed a sphere gradient")
            .data_mut()
            .copy_from_slice(gradient.data());
        if self.cfg.base.convert_to_binary {
            for slot in output.value.data_mut() {
                *slot = slot.min(1.0);
                if *slot > 0.0 {
                    *slot += 1.0;
                }
            }
        }
        Ok(())
    }
}

impl CostTerm for SelfCollisionCost {
    fn name(&self) -> &'static str {
        "self_collision"
    }

    fn weight(&self) -> &[f32] {
        &self.cfg.base.weight
    }
}
