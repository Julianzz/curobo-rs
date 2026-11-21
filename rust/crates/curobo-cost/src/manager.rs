// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost aggregation, rollout metrics, and the reusable cost-manager registry.
//!
//! Mirrors `curobo/_src/rollout/metrics.py` and the registry half of
//! `curobo/_src/rollout/cost_manager/cost_manager_robot.py`: every enabled cost
//! contributes one named `[batch, horizon]` value, a collection sums those values
//! and their derivatives without ever mixing batch rows, and a rollout metric
//! combines costs, constraints, and convergence into per-state feasibility.
//!
//! The manager stores components behind [`CostComponent`], so a solver drives any
//! set of costs through the same [`CostManager::compute_costs`] call and the
//! manager stays independent of the rollout that produced the state.

use curobo_types::Tensor;

use crate::base::{CostGradient, CostOutput};
use crate::component::{CostComponent, CostGoals, CostInputs};
use crate::error::CostError;
use crate::registration::CostRegistration;

/// One named cost value with its derivatives.
#[derive(Clone, Debug, PartialEq)]
struct CostEntry {
    name: String,
    output: CostOutput,
}

/// Named per-state costs `[batch, horizon]` of one rollout evaluation.
///
/// Every entry keeps the derivative its term produced. Summing a collection adds
/// the entries elementwise, so a batch row is never combined with another one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CostCollection {
    entries: Vec<CostEntry>,
}

impl CostCollection {
    /// Build an empty collection.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one term's value and derivatives under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] when the value is not `[batch, horizon]`,
    /// [`CostError::Shape`] when it disagrees with the entries already added, and
    /// [`CostError::NonFiniteEntry`] naming `name` when the value or a derivative
    /// contains a NaN or an infinity.
    pub fn add(&mut self, name: impl Into<String>, output: CostOutput) -> Result<(), CostError> {
        let name = name.into();
        let shape = output.value.shape();
        if shape.len() != 2 {
            return Err(CostError::Invalid {
                what: "cost value",
                detail: format!("`{name}` must have shape [batch, horizon], found {shape:?}"),
            });
        }
        if let Some([batch, horizon]) = self.shape()
            && [batch, horizon] != [shape[0], shape[1]]
        {
            return Err(CostError::Shape {
                what: "cost value",
                expected: vec![batch, horizon],
                found: shape.to_vec(),
            });
        }
        if !output.value.is_finite() || !output.gradient.is_finite() {
            return Err(CostError::NonFiniteEntry { name });
        }
        self.entries.push(CostEntry { name, output });
        Ok(())
    }

    /// Append every entry of `other`, keeping its registration order.
    ///
    /// # Errors
    ///
    /// Returns the [`CostCollection::add`] failures.
    pub fn merge(&mut self, other: &CostCollection) -> Result<(), CostError> {
        for entry in &other.entries {
            self.add(entry.name.clone(), entry.output.clone())?;
        }
        Ok(())
    }

    /// Names of the entries in registration order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|entry| entry.name.as_str())
    }

    /// Look one entry up by name.
    pub fn get(&self, name: &str) -> Option<&CostOutput> {
        self.entries
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| &entry.output)
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the collection has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Shape every entry shares, or `None` when the collection is empty.
    pub fn shape(&self) -> Option<[usize; 2]> {
        let shape = self.entries.first()?.output.value.shape();
        Some([shape[0], shape[1]])
    }

    /// Sum every entry, optionally summing the horizon of each batch row.
    ///
    /// Returns `None` for an empty collection, matching the Python contracts that
    /// return no value instead of a zero tensor of a guessed shape.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] when gradient tensors of the same input
    /// disagree on shape.
    pub fn total(&self, sum_horizon: bool) -> Result<Option<CostAggregate>, CostError> {
        let entries = self.entries.iter().collect::<Vec<_>>();
        sum_entries(&entries, sum_horizon)
    }
}

/// One aggregated value and its summed derivatives.
#[derive(Clone, Debug, PartialEq)]
pub struct CostAggregate {
    /// Aggregated cost, `[batch, horizon]`, or `[batch]` when the horizon was summed.
    pub value: Tensor,
    /// Summed derivatives with respect to each term input.
    pub gradient: CostGradient,
}

/// Costs, constraints, and hybrid terms of one optimization problem.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CostsAndConstraints {
    /// Terms minimized by the optimizer.
    pub costs: CostCollection,
    /// Terms that must stay at or below zero.
    pub constraints: CostCollection,
    /// Terms that are both minimized and constrained.
    pub hybrid_costs_constraints: CostCollection,
}

impl CostsAndConstraints {
    /// Build an empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sum the costs and every hybrid term.
    ///
    /// # Errors
    ///
    /// Returns the [`CostCollection::total`] failures.
    pub fn total_cost(&self, sum_horizon: bool) -> Result<Option<CostAggregate>, CostError> {
        let entries = self
            .costs
            .entries
            .iter()
            .chain(self.hybrid_costs_constraints.entries.iter())
            .collect::<Vec<_>>();
        sum_entries(&entries, sum_horizon)
    }

    /// Sum the constraints and every hybrid term.
    ///
    /// # Errors
    ///
    /// Returns the [`CostCollection::total`] failures.
    pub fn total_constraint(&self, sum_horizon: bool) -> Result<Option<CostAggregate>, CostError> {
        let entries = self
            .constraints
            .entries
            .iter()
            .chain(self.hybrid_costs_constraints.entries.iter())
            .collect::<Vec<_>>();
        sum_entries(&entries, sum_horizon)
    }

    /// Sum the costs, the constraints, and every hybrid term.
    ///
    /// # Errors
    ///
    /// Returns the [`CostCollection::total`] failures.
    pub fn total_cost_and_constraint(
        &self,
        sum_horizon: bool,
    ) -> Result<Option<CostAggregate>, CostError> {
        let entries = self
            .costs
            .entries
            .iter()
            .chain(self.constraints.entries.iter())
            .chain(self.hybrid_costs_constraints.entries.iter())
            .collect::<Vec<_>>();
        sum_entries(&entries, sum_horizon)
    }

    /// Feasibility of every summed constraint entry.
    ///
    /// Returns `None` when no constraint or hybrid term is present, which the
    /// rollout reports as feasible.
    ///
    /// # Errors
    ///
    /// Returns the [`CostsAndConstraints::total_constraint`] failures.
    pub fn feasible(&self, sum_horizon: bool) -> Result<Option<Feasibility>, CostError> {
        self.total_constraint(sum_horizon)?
            .map(|aggregate| Feasibility::at_most_zero(&aggregate.value))
            .transpose()
    }
}

/// Per-element boolean results of a constraint comparison.
///
/// The mask is stored flat in row-major order so a `[batch, horizon]` comparison
/// stays indexable without a boolean tensor type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Feasibility {
    shape: Vec<usize>,
    values: Vec<bool>,
}

impl Feasibility {
    /// Build a mask from a shape and its flat row-major values.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] when the value count does not match the shape.
    pub fn new(shape: Vec<usize>, values: Vec<bool>) -> Result<Self, CostError> {
        let expected = shape.iter().product::<usize>();
        if expected != values.len() {
            return Err(CostError::Shape {
                what: "feasibility",
                expected: shape,
                found: vec![values.len()],
            });
        }
        Ok(Self { shape, values })
    }

    /// Build an all-true mask of `shape`.
    pub fn all_true(shape: Vec<usize>) -> Self {
        let count = shape.iter().product::<usize>();
        Self {
            shape,
            values: vec![true; count],
        }
    }

    /// Compare every entry against zero, which is the constraint contract.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::NonFiniteEntry`] when an entry is not finite.
    pub fn at_most_zero(value: &Tensor) -> Result<Self, CostError> {
        if !value.is_finite() {
            return Err(CostError::NonFiniteEntry {
                name: "feasibility".to_owned(),
            });
        }
        Ok(Self {
            shape: value.shape().to_vec(),
            values: value.data().iter().map(|entry| *entry <= 0.0).collect(),
        })
    }

    /// Convert a `0`/`1` mask tensor into a feasibility mask.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::NonFiniteEntry`] when an entry is not finite.
    pub fn from_truthy(value: &Tensor) -> Result<Self, CostError> {
        if !value.is_finite() {
            return Err(CostError::NonFiniteEntry {
                name: "feasibility".to_owned(),
            });
        }
        Ok(Self {
            shape: value.shape().to_vec(),
            values: value.data().iter().map(|entry| *entry > 0.0).collect(),
        })
    }

    /// Shape of the mask.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Flat row-major values.
    pub fn values(&self) -> &[bool] {
        &self.values
    }

    /// Whether every entry is feasible.
    pub fn all(&self) -> bool {
        self.values.iter().all(|value| *value)
    }

    /// Look one entry up by its multi-dimensional index.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] for a malformed index and
    /// [`CostError::Invalid`] for an index outside its axis.
    pub fn get(&self, index: &[usize]) -> Result<bool, CostError> {
        if index.len() != self.shape.len() {
            return Err(CostError::Shape {
                what: "feasibility index",
                expected: self.shape.clone(),
                found: index.to_vec(),
            });
        }
        let mut flat = 0usize;
        for (axis, (&dim, &value)) in self.shape.iter().zip(index).enumerate() {
            if value >= dim {
                return Err(CostError::Invalid {
                    what: "feasibility index",
                    detail: format!("index {value} is outside {dim} on axis {axis}"),
                });
            }
            flat = flat * dim + value;
        }
        Ok(self.values[flat])
    }

    /// Elementwise conjunction of two masks of equal shape.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Shape`] when the shapes disagree.
    pub fn and(&self, other: &Feasibility) -> Result<Feasibility, CostError> {
        if self.shape != other.shape {
            return Err(CostError::Shape {
                what: "feasibility",
                expected: self.shape.clone(),
                found: other.shape.clone(),
            });
        }
        Ok(Self {
            shape: self.shape.clone(),
            values: self
                .values
                .iter()
                .zip(other.values.iter())
                .map(|(left, right)| *left && *right)
                .collect(),
        })
    }
}

/// Named convergence values of one rollout.
///
/// Convergence values carry the shape their term produces: c-space distances are
/// `[batch, horizon]`, per-link tool-pose distances `[batch, horizon, links]`.
/// Solvers select fields by name and flatten the trailing dimensions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConvergenceCollection {
    entries: Vec<(String, Tensor)>,
}

impl ConvergenceCollection {
    /// Build an empty collection.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one named value.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::NonFiniteEntry`] naming `name` when the value contains
    /// a NaN or an infinity.
    pub fn add(&mut self, name: impl Into<String>, value: Tensor) -> Result<(), CostError> {
        let name = name.into();
        if !value.is_finite() {
            return Err(CostError::NonFiniteEntry { name });
        }
        self.entries.push((name, value));
        Ok(())
    }

    /// Names of the entries in insertion order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(name, _)| name.as_str())
    }

    /// Look one value up by name.
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.entries
            .iter()
            .find(|(entry, _)| entry == name)
            .map(|(_, value)| value)
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the collection has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Costs, convergence, and feasibility of one rollout evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct RolloutMetrics {
    /// Cost, constraint, and hybrid values of the evaluation.
    pub costs_and_constraints: CostsAndConstraints,
    /// Convergence values a solver uses for termination and ranking.
    pub convergence: ConvergenceCollection,
    /// Per-state feasibility, or `None` when no constraint is configured.
    pub feasible: Option<Feasibility>,
}

impl RolloutMetrics {
    /// Combine costs, constraints, and convergence into rollout metrics.
    ///
    /// Feasibility is the summed constraint contract, conjoined with the
    /// `tool_pose_path_valid` field when the convergence collection carries it.
    ///
    /// # Errors
    ///
    /// Returns the [`CostsAndConstraints::feasible`] failures, the
    /// [`Feasibility::from_truthy`] failures of the path mask, and
    /// [`CostError::Shape`] when the two masks disagree on shape.
    pub fn new(
        costs_and_constraints: CostsAndConstraints,
        convergence: ConvergenceCollection,
    ) -> Result<Self, CostError> {
        let constraint = costs_and_constraints.feasible(false)?;
        let path = convergence
            .get("tool_pose_path_valid")
            .map(Feasibility::from_truthy)
            .transpose()?;
        let feasible = match (constraint, path) {
            (None, None) => None,
            (Some(mask), None) | (None, Some(mask)) => Some(mask),
            (Some(constraint), Some(path)) => Some(constraint.and(&path)?),
        };
        Ok(Self {
            costs_and_constraints,
            convergence,
            feasible,
        })
    }

    /// Sum the rollout cost, optionally over each batch row's horizon.
    ///
    /// # Errors
    ///
    /// Returns the [`CostsAndConstraints::total_cost`] failures.
    pub fn total_cost(&self, sum_horizon: bool) -> Result<Option<CostAggregate>, CostError> {
        self.costs_and_constraints.total_cost(sum_horizon)
    }

    /// Whether every state of the rollout is feasible.
    pub fn is_feasible(&self) -> bool {
        self.feasible.as_ref().is_none_or(Feasibility::all)
    }
}

/// Registry of cost components evaluated for one rollout.
///
/// The manager owns no state per batch row: every evaluation dispatches into the
/// component with the supplied [`CostInputs`] and [`CostGoals`], so identical
/// inputs of different batch rows produce identical values in any batch grouping.
#[derive(Default)]
pub struct CostManager {
    costs: Vec<Box<dyn CostComponent>>,
    batch_size: Option<usize>,
    horizon: Option<usize>,
    sum_horizon: bool,
}

impl std::fmt::Debug for CostManager {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CostManager")
            .field("costs", &self.get_cost_component_names())
            .field("batch_size", &self.batch_size)
            .field("horizon", &self.horizon)
            .field("sum_horizon", &self.sum_horizon)
            .finish()
    }
}

impl CostManager {
    /// Build an empty manager. `sum_horizon` is the rollout's aggregation policy.
    pub fn new(sum_horizon: bool) -> Self {
        Self {
            costs: Vec::new(),
            batch_size: None,
            horizon: None,
            sum_horizon,
        }
    }

    /// Add a cost component under its own name.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::DuplicateCost`] when the name is already registered.
    pub fn register(&mut self, cost: Box<dyn CostComponent>) -> Result<(), CostError> {
        if self.has_cost(cost.name()) {
            return Err(CostError::DuplicateCost {
                name: cost.name().to_owned(),
            });
        }
        self.costs.push(cost);
        Ok(())
    }

    /// Look one component up by name.
    pub fn get(&self, name: &str) -> Option<&dyn CostComponent> {
        self.costs
            .iter()
            .find(|cost| cost.name() == name)
            .map(AsRef::as_ref)
    }

    /// Look one component up by name, mutably.
    pub fn get_mut<'a>(&'a mut self, name: &str) -> Option<&'a mut (dyn CostComponent + 'static)> {
        self.costs
            .iter_mut()
            .find(|cost| cost.name() == name)
            .map(|cost| &mut **cost)
    }

    /// Whether a component with this name is registered.
    pub fn has_cost(&self, name: &str) -> bool {
        self.costs.iter().any(|cost| cost.name() == name)
    }

    /// Enable the component registered under `name`.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::UnknownCost`] when no component has that name.
    pub fn enable_cost_component(&mut self, name: &str) -> Result<(), CostError> {
        self.set_enabled(name, true)
    }

    /// Disable the component registered under `name` so it is skipped.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::UnknownCost`] when no component has that name.
    pub fn disable_cost_component(&mut self, name: &str) -> Result<(), CostError> {
        self.set_enabled(name, false)
    }

    /// Every registered name in registration order.
    pub fn get_cost_component_names(&self) -> Vec<&str> {
        self.costs.iter().map(|cost| cost.name()).collect()
    }

    /// Every enabled name in registration order.
    pub fn get_enabled_costs(&self) -> Vec<&str> {
        self.costs
            .iter()
            .filter(|cost| cost.is_enabled())
            .map(|cost| cost.name())
            .collect()
    }

    /// Widest dense-time support of the registered components.
    pub fn dense_temporal_support_span(&self) -> usize {
        self.costs
            .iter()
            .map(|cost| cost.dense_temporal_support_span())
            .max()
            .unwrap_or(0)
    }

    /// Batch size of the last evaluation, before any has been run.
    pub fn batch_size(&self) -> Option<usize> {
        self.batch_size
    }

    /// Horizon of the last evaluation, before any has been run.
    pub fn horizon(&self) -> Option<usize> {
        self.horizon
    }

    /// Whether the rollout sums costs across the horizon.
    pub fn sum_horizon(&self) -> bool {
        self.sum_horizon
    }

    /// Record the evaluation shape and validate it.
    ///
    /// The Rust terms allocate their buffers per call, so this records the shape
    /// and rejects an empty one instead of reallocating component state.
    ///
    /// # Errors
    ///
    /// Returns [`CostError::Invalid`] when either dimension is zero.
    pub fn setup_batch(&mut self, batch_size: usize, horizon: usize) -> Result<(), CostError> {
        if batch_size == 0 || horizon == 0 {
            return Err(CostError::Invalid {
                what: "cost manager batch",
                detail: format!("batch and horizon must be nonzero, got {batch_size} x {horizon}"),
            });
        }
        self.batch_size = Some(batch_size);
        self.horizon = Some(horizon);
        Ok(())
    }

    /// Evaluate every enabled component that has its inputs.
    ///
    /// # Errors
    ///
    /// Returns the component failures and, for a component whose value or
    /// derivative is not finite, [`CostError::NonFiniteEntry`] naming that cost.
    pub fn compute_costs(
        &mut self,
        state: &CostInputs<'_>,
        goals: &CostGoals<'_>,
    ) -> Result<CostCollection, CostError> {
        self.observe_shape(state.position)?;
        let mut collection = CostCollection::new();
        for cost in &mut self.costs {
            if !cost.is_enabled() {
                continue;
            }
            let name = cost.name().to_owned();
            if let Some(output) = cost.evaluate(state, goals)? {
                collection.add(name, output)?;
            }
        }
        Ok(collection)
    }

    /// Evaluate the convergence fields of every enabled component.
    ///
    /// # Errors
    ///
    /// Returns the component failures and [`CostError::NonFiniteEntry`] for a
    /// non-finite field.
    pub fn compute_convergence(
        &mut self,
        state: &CostInputs<'_>,
        goals: &CostGoals<'_>,
    ) -> Result<ConvergenceCollection, CostError> {
        self.observe_shape(state.position)?;
        let batch = state.position.shape()[0];
        let mut collection = ConvergenceCollection::new();
        for cost in &mut self.costs {
            if !cost.is_enabled() {
                continue;
            }
            for (name, value) in cost.convergence(state, goals)? {
                if value.shape().first() != Some(&batch) {
                    return Err(CostError::Shape {
                        what: "convergence value",
                        expected: vec![batch],
                        found: value.shape().to_vec(),
                    });
                }
                collection.add(name, value)?;
            }
        }
        Ok(collection)
    }

    /// Registration dump of the built-in components, in registration order.
    pub fn registration(&self) -> CostRegistration {
        let mut registration = CostRegistration::new();
        for cost in &self.costs {
            if let Some(entry) = cost.registration() {
                registration.entries.push(entry);
            }
        }
        registration
    }

    fn set_enabled(&mut self, name: &str, enabled: bool) -> Result<(), CostError> {
        let cost = self
            .costs
            .iter_mut()
            .find(|cost| cost.name() == name)
            .ok_or_else(|| CostError::UnknownCost {
                name: name.to_owned(),
            })?;
        cost.set_enabled(enabled);
        Ok(())
    }

    fn observe_shape(&mut self, position: &Tensor) -> Result<(), CostError> {
        let shape = position.shape();
        if shape.len() != 3 {
            return Err(CostError::Shape {
                what: "cost manager position",
                expected: vec![1, 1, 1],
                found: shape.to_vec(),
            });
        }
        if self.batch_size != Some(shape[0]) || self.horizon != Some(shape[1]) {
            self.setup_batch(shape[0], shape[1])?;
        }
        Ok(())
    }
}

fn sum_entries(
    entries: &[&CostEntry],
    sum_horizon: bool,
) -> Result<Option<CostAggregate>, CostError> {
    let Some(first) = entries.first() else {
        return Ok(None);
    };
    let [batch, horizon] = [first.output.value.shape()[0], first.output.value.shape()[1]];
    let mut values = vec![0.0f32; batch * horizon];
    for entry in entries {
        for (slot, value) in values.iter_mut().zip(entry.output.value.data()) {
            *slot += value;
        }
    }
    let value = if sum_horizon {
        let mut reduced = vec![0.0f32; batch];
        for (row, slot) in reduced.iter_mut().enumerate() {
            for column in 0..horizon {
                *slot += values[row * horizon + column];
            }
        }
        Tensor::new(&[batch], reduced)?
    } else {
        Tensor::new(&[batch, horizon], values)?
    };
    Ok(Some(CostAggregate {
        value,
        gradient: sum_gradients(entries)?,
    }))
}

fn sum_gradients(entries: &[&CostEntry]) -> Result<CostGradient, CostError> {
    fn field<'a>(
        what: &'static str,
        tensors: impl Iterator<Item = &'a Option<Tensor>>,
    ) -> Result<Option<Tensor>, CostError> {
        let present = tensors.filter_map(Option::as_ref).collect::<Vec<_>>();
        let Some(first) = present.first() else {
            return Ok(None);
        };
        let shape = first.shape().to_vec();
        let mut data = vec![0.0f32; first.len()];
        for tensor in present {
            if tensor.shape() != shape.as_slice() {
                return Err(CostError::Shape {
                    what,
                    expected: shape,
                    found: tensor.shape().to_vec(),
                });
            }
            for (slot, value) in data.iter_mut().zip(tensor.data()) {
                *slot += value;
            }
        }
        Ok(Some(Tensor::new(&shape, data)?))
    }
    Ok(CostGradient {
        position: field(
            "cost gradient position",
            entries.iter().map(|entry| &entry.output.gradient.position),
        )?,
        velocity: field(
            "cost gradient velocity",
            entries.iter().map(|entry| &entry.output.gradient.velocity),
        )?,
        acceleration: field(
            "cost gradient acceleration",
            entries
                .iter()
                .map(|entry| &entry.output.gradient.acceleration),
        )?,
        jerk: field(
            "cost gradient jerk",
            entries.iter().map(|entry| &entry.output.gradient.jerk),
        )?,
        torque: field(
            "cost gradient torque",
            entries.iter().map(|entry| &entry.output.gradient.torque),
        )?,
        tool_position: field(
            "cost gradient tool_position",
            entries
                .iter()
                .map(|entry| &entry.output.gradient.tool_position),
        )?,
        tool_quaternion: field(
            "cost gradient tool_quaternion",
            entries
                .iter()
                .map(|entry| &entry.output.gradient.tool_quaternion),
        )?,
        spheres: field(
            "cost gradient spheres",
            entries.iter().map(|entry| &entry.output.gradient.spheres),
        )?,
        center_of_mass: field(
            "cost gradient center_of_mass",
            entries
                .iter()
                .map(|entry| &entry.output.gradient.center_of_mass),
        )?,
    })
}
