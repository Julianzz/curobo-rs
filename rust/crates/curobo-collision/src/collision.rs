// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sphere-based collision queries: self collision and robot-vs-scene clearance.
//!
//! Both queries mirror the kernels cuRobo launches around its collision cost:
//!
//! * [`SelfCollision`] evaluates sphere-pair self collision
//!   (`self_collision_kernel.cuh`). [`SelfCollisionTable`] rebuilds the model's
//!   pair table: every sphere pair is either `Enabled`, disabled because both
//!   spheres belong to one link, or disabled by the model's self-collision
//!   ignore list, so a disabled pair is reported as such rather than vanishing.
//!   The three reduction modes match the CUDA `SELF_COLLISION_MAX`,
//!   `SELF_COLLISION_SUM`, and `SELF_COLLISION_PER_SPHERE_MAX` modes, including
//!   the link-AABB broadphase that the CUDA code uses for large topologies.
//! * [`SceneCollision`] evaluates robot spheres against a [`Scene`]
//!   (`wp_collision_kernel.py` with `wp_collision_common.py`), producing the
//!   per-sphere distance and gradient buffers the scene-collision cost and
//!   constraint consume.
//!
//! # Distance and gradient contract
//!
//! A self-collision pair reports the cuRobo squared metric
//! `(r_i + r_j)^2 - |c_i - c_j|^2`, which is positive exactly when the two
//! spheres, including their self-collision padding, overlap. A scene query
//! reports the activated penetration of one sphere against one obstacle, where
//! the penetration is `-sdf + (radius + activation_distance)`.
//!
//! Every emitted gradient is the derivative of the emitted distance with
//! respect to the sphere center, so an optimizer can step on it directly: for
//! self collision that is `weight * (c_j - c_i)`, and for a scene query it is
//! `weight * grad_scale * R * d(-sdf)/d(local)`. The fourth gradient component
//! mirrors cuRobo's per-sphere sparse-output marker (`-weight` for a sphere that
//! contributed) and is not a radius derivative.
//!
//! # Buffers
//!
//! A query allocates its buffers for the `[batch, horizon]` shape it is first
//! given and reuses them afterwards; a different shape reallocates once. No
//! query allocates per sphere, per obstacle, or per pair.

use curobo_model::KinematicsModel;
use curobo_types::{Tensor, Vec3};

use crate::error::SceneError;
use crate::primitive::{require_finite, require_non_negative};
use crate::scene::{MultiEnvScene, Scene};

/// cuRobo `LINK_AABB_EPSILON`: link-AABB inflation before a broadphase
/// rejection, in meters.
const LINK_AABB_EPSILON: f32 = 1.0e-5;

/// Largest `batch * horizon` state count one collision query accepts.
///
/// A query keeps `f32` buffers sized from the caller's shape, so the state
/// count is a resource contract rather than an arithmetic detail. The cap is
/// far above any deployment shape (cuRobo's planner uses batches of tens of
/// environments and horizons of tens of steps) while bounding a single query's
/// reusable storage. A larger request is rejected with
/// [`SceneError::QueryCapacity`] instead of allocating.
pub const MAX_QUERY_STATES: usize = 1 << 20;

/// Largest `batch * horizon * num_spheres` element count one collision query
/// accepts.
///
/// The gradient buffer holds four `f32` per element and the self-collision
/// query a `u8` sparse marker per element, so this cap bounds the gradient at
/// `4 * 2^24` values (64 MiB) plus at most 16 MiB of markers. A product that
/// overflows `usize` is rejected the same way.
pub const MAX_QUERY_ELEMENTS: usize = 1 << 24;

/// Validate a `[batch, horizon, num_spheres, 4]` query shape against
/// [`MAX_QUERY_STATES`] and [`MAX_QUERY_ELEMENTS`] without allocating.
///
/// [`SelfCollision::forward`] and [`SceneCollision::forward`] call this before
/// sizing their buffers, so a caller can preflight an untrusted shape. On
/// success it returns the checked `batch * horizon * num_spheres` element
/// count, the exact length of the per-sphere gradient and sparse marker
/// buffers.
///
/// # Errors
///
/// Returns [`SceneError::QueryCapacity`] when `batch * horizon` exceeds
/// [`MAX_QUERY_STATES`], or when the product with `count` exceeds
/// [`MAX_QUERY_ELEMENTS`] or overflows `usize`; the error names the failing
/// product and its value.
pub fn validate_query_buffers(
    batch: usize,
    horizon: usize,
    count: usize,
) -> Result<usize, SceneError> {
    let states = batch
        .checked_mul(horizon)
        .ok_or(SceneError::QueryCapacity {
            field: "batch * horizon",
            value: usize::MAX,
            maximum: MAX_QUERY_STATES,
        })?;
    if states > MAX_QUERY_STATES {
        return Err(SceneError::QueryCapacity {
            field: "batch * horizon",
            value: states,
            maximum: MAX_QUERY_STATES,
        });
    }
    let elements = states.checked_mul(count).ok_or(SceneError::QueryCapacity {
        field: "batch * horizon * num_spheres",
        value: usize::MAX,
        maximum: MAX_QUERY_ELEMENTS,
    })?;
    if elements > MAX_QUERY_ELEMENTS {
        return Err(SceneError::QueryCapacity {
            field: "batch * horizon * num_spheres",
            value: elements,
            maximum: MAX_QUERY_ELEMENTS,
        });
    }
    Ok(elements)
}

/// State of one sphere pair inside a [`SelfCollisionTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairState {
    /// The pair takes part in self-collision queries.
    Enabled,
    /// Both spheres belong to the same link; cuRobo never checks such a pair.
    DisabledSameLink,
    /// The model's self-collision ignore list disables this link pair.
    DisabledIgnoredLinkPair,
}

impl PairState {
    /// Whether a pair in this state is checked.
    pub fn is_enabled(self) -> bool {
        self == Self::Enabled
    }
}

/// One pair of collision spheres and whether it is checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpherePair {
    /// Lower sphere index.
    pub first: usize,
    /// Higher sphere index.
    pub second: usize,
    /// Model link index of [`SpherePair::first`].
    pub first_link: usize,
    /// Model link index of [`SpherePair::second`].
    pub second_link: usize,
    /// Whether the pair takes part in the query, and why not when it does not.
    pub state: PairState,
}

impl SpherePair {
    /// Whether the pair takes part in self-collision queries.
    pub fn is_enabled(&self) -> bool {
        self.state.is_enabled()
    }
}

/// Every sphere pair between two links, and their shared state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkPair {
    /// Model link index of the first link.
    pub first_link: usize,
    /// Model link index of the second link.
    pub second_link: usize,
    /// Indices into [`SelfCollisionTable::pairs`], in ascending order.
    pub pairs: Vec<usize>,
    /// Shared state of those pairs, or `None` when the two links share no sphere.
    pub state: Option<PairState>,
}

/// The model's self-collision topology, classified pair by pair.
///
/// The enabled set is exactly `KinematicsModel::self_collision_pairs()`, which
/// the model builds from its collision links and ignore list. Every other pair
/// is retained so that a caller can ask why it is excluded and can re-enable an
/// ignored link pair explicitly; nothing is silently dropped.
#[derive(Clone, Debug)]
pub struct SelfCollisionTable {
    num_spheres: usize,
    sphere_links: Vec<usize>,
    link_names: Vec<String>,
    pairs: Vec<SpherePair>,
    enabled: Vec<u32>,
    links: LinkGroups,
}

/// CSR groupings and link pairs of the CUDA link-AABB broadphase.
///
/// Mirrors `SelfCollisionKinematicsCfg.configure_link_aabb`: compact collision
/// links are the sphere-carrying links in ascending model order, sphere indices
/// are grouped by compact link, and enabled sphere pairs are grouped by their
/// sorted compact link pair.
#[derive(Clone, Debug, Default)]
struct LinkGroups {
    /// Compact link count.
    link_count: usize,
    /// Sphere indices grouped by compact link.
    link_sphere_indices: Vec<u32>,
    /// CSR offsets into [`LinkGroups::link_sphere_indices`].
    link_sphere_offsets: Vec<u32>,
    /// Compact link index pairs, in ascending code order.
    link_pairs: Vec<[u32; 2]>,
    /// CSR offsets into [`LinkGroups::grouped_pairs`].
    link_pair_offsets: Vec<u32>,
    /// Enabled pair indices grouped by [`LinkGroups::link_pairs`].
    grouped_pairs: Vec<u32>,
}

impl LinkGroups {
    fn build(sphere_links: &[usize], pairs: &[SpherePair], enabled: &[u32]) -> Self {
        let mut links: Vec<usize> = sphere_links.to_vec();
        links.sort_unstable();
        links.dedup();
        let link_count = links.len();
        let compact = |link: usize| {
            links
                .binary_search(&link)
                .expect("every sphere link is a compact collision link") as u32
        };

        let mut order: Vec<u32> = (0..sphere_links.len() as u32).collect();
        order.sort_by_key(|&index| compact(sphere_links[index as usize]));
        let mut link_sphere_offsets = Vec::with_capacity(link_count + 1);
        link_sphere_offsets.push(0u32);
        for link in 0..link_count {
            let count = sphere_links
                .iter()
                .filter(|&&candidate| compact(candidate) == link as u32)
                .count();
            link_sphere_offsets.push(
                link_sphere_offsets
                    .last()
                    .copied()
                    .unwrap_or(0)
                    .saturating_add(count as u32),
            );
        }

        let mut codes: Vec<(u64, u32)> = enabled
            .iter()
            .map(|&index| {
                let pair = &pairs[index as usize];
                let first = compact(pair.first_link);
                let second = compact(pair.second_link);
                let (low, high) = (first.min(second) as u64, first.max(second) as u64);
                (low * link_count as u64 + high, index)
            })
            .collect();
        codes.sort_unstable_by_key(|&(code, index)| (code, index));

        let mut link_pairs = Vec::new();
        let mut link_pair_offsets = vec![0u32];
        let mut grouped_pairs = Vec::new();
        let mut position = 0;
        while position < codes.len() {
            let code = codes[position].0;
            link_pairs.push([
                (code / link_count as u64) as u32,
                (code % link_count as u64) as u32,
            ]);
            while position < codes.len() && codes[position].0 == code {
                grouped_pairs.push(codes[position].1);
                position += 1;
            }
            link_pair_offsets.push(grouped_pairs.len() as u32);
        }

        Self {
            link_count,
            link_sphere_indices: order,
            link_sphere_offsets,
            link_pairs,
            link_pair_offsets,
            grouped_pairs,
        }
    }
}

impl SelfCollisionTable {
    /// Classify every sphere pair of `model`.
    pub fn from_model(model: &KinematicsModel) -> Self {
        let spheres = model.spheres();
        let mut configured = model.self_collision_pairs().to_vec();
        configured.sort_unstable();
        let sphere_links: Vec<usize> = spheres.iter().map(|sphere| sphere.link).collect();
        let mut pairs = Vec::with_capacity(spheres.len() * spheres.len().saturating_sub(1) / 2);
        for first in 0..spheres.len() {
            for second in (first + 1)..spheres.len() {
                let state = if spheres[first].link == spheres[second].link {
                    PairState::DisabledSameLink
                } else if configured
                    .binary_search(&[first as u32, second as u32])
                    .is_ok()
                {
                    PairState::Enabled
                } else {
                    PairState::DisabledIgnoredLinkPair
                };
                pairs.push(SpherePair {
                    first,
                    second,
                    first_link: spheres[first].link,
                    second_link: spheres[second].link,
                    state,
                });
            }
        }
        let enabled: Vec<u32> = pairs
            .iter()
            .enumerate()
            .filter(|(_, pair)| pair.is_enabled())
            .map(|(index, _)| index as u32)
            .collect();
        let links = LinkGroups::build(&sphere_links, &pairs, &enabled);
        Self {
            num_spheres: spheres.len(),
            sphere_links,
            link_names: model.links().iter().map(|link| link.name.clone()).collect(),
            pairs,
            enabled,
            links,
        }
    }

    /// Number of collision spheres of the model.
    pub fn num_spheres(&self) -> usize {
        self.num_spheres
    }

    /// Number of model links, which indexes [`SpherePair::first_link`].
    pub fn link_count(&self) -> usize {
        self.link_names.len()
    }

    /// Every sphere pair, in ascending `(first, second)` order.
    pub fn pairs(&self) -> &[SpherePair] {
        &self.pairs
    }

    /// Number of pairs that take part in a query.
    pub fn enabled_pair_count(&self) -> usize {
        self.enabled.len()
    }

    /// One sphere pair, by sphere index in either order.
    pub fn pair(&self, first: usize, second: usize) -> Result<&SpherePair, SceneError> {
        self.unknown_sphere(first)?;
        self.unknown_sphere(second)?;
        let (low, high) = (first.min(second), first.max(second));
        self.pairs
            .iter()
            .find(|pair| pair.first == low && pair.second == high)
            .ok_or(SceneError::UnknownPair { first, second })
    }

    /// State of one sphere pair, by sphere index in either order.
    pub fn pair_state(&self, first: usize, second: usize) -> Result<PairState, SceneError> {
        self.pair(first, second).map(|pair| pair.state)
    }

    /// Every sphere pair between two named links.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownLink`] when a name is not a model link.
    pub fn link_pair(&self, first: &str, second: &str) -> Result<LinkPair, SceneError> {
        let first_link = self.link_index(first)?;
        let second_link = self.link_index(second)?;
        let mut pairs = Vec::new();
        for (index, pair) in self.pairs.iter().enumerate() {
            let forward = pair.first_link == first_link && pair.second_link == second_link;
            let backward = pair.first_link == second_link && pair.second_link == first_link;
            if forward || backward {
                pairs.push(index);
            }
        }
        let state = pairs.first().map(|&index| self.pairs[index].state);
        Ok(LinkPair {
            first_link,
            second_link,
            pairs,
            state,
        })
    }

    /// Enable or disable every sphere pair between two named links.
    ///
    /// Disabling records [`PairState::DisabledIgnoredLinkPair`]; enabling
    /// restores [`PairState::Enabled`], which is how a caller surfaces a
    /// collision that the model's ignore list previously hid. Returns the number
    /// of pairs whose state changed.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::UnknownLink`] for a name that is not a model link
    /// and [`SceneError::SameLinkPair`] for a link paired with itself.
    pub fn set_link_pair_enabled(
        &mut self,
        first: &str,
        second: &str,
        enabled: bool,
    ) -> Result<usize, SceneError> {
        let first_link = self.link_index(first)?;
        let second_link = self.link_index(second)?;
        if first_link == second_link {
            return Err(SceneError::SameLinkPair {
                link: first.to_owned(),
            });
        }
        let target = if enabled {
            PairState::Enabled
        } else {
            PairState::DisabledIgnoredLinkPair
        };
        let mut changed = 0;
        for pair in &mut self.pairs {
            let forward = pair.first_link == first_link && pair.second_link == second_link;
            let backward = pair.first_link == second_link && pair.second_link == first_link;
            if (forward || backward) && pair.state != target {
                pair.state = target;
                changed += 1;
            }
        }
        if changed > 0 {
            self.rebuild();
        }
        Ok(changed)
    }

    /// Sphere indices grouped by compact collision link.
    pub fn link_sphere_indices(&self) -> &[u32] {
        &self.links.link_sphere_indices
    }

    /// CSR offsets into [`SelfCollisionTable::link_sphere_indices`].
    pub fn link_sphere_offsets(&self) -> &[u32] {
        &self.links.link_sphere_offsets
    }

    /// Compact link index pairs of the enabled topology.
    pub fn link_pairs(&self) -> &[[u32; 2]] {
        &self.links.link_pairs
    }

    /// CSR offsets into the grouped enabled pairs.
    pub fn link_pair_offsets(&self) -> &[u32] {
        &self.links.link_pair_offsets
    }

    fn rebuild(&mut self) {
        self.enabled = self
            .pairs
            .iter()
            .enumerate()
            .filter(|(_, pair)| pair.is_enabled())
            .map(|(index, _)| index as u32)
            .collect();
        self.links = LinkGroups::build(&self.sphere_links, &self.pairs, &self.enabled);
    }

    fn link_index(&self, name: &str) -> Result<usize, SceneError> {
        self.link_names
            .iter()
            .position(|link| link == name)
            .ok_or_else(|| SceneError::UnknownLink {
                link: name.to_owned(),
            })
    }

    fn unknown_sphere(&self, sphere: usize) -> Result<(), SceneError> {
        if sphere >= self.num_spheres {
            return Err(SceneError::UnknownSphere {
                sphere,
                num_spheres: self.num_spheres,
            });
        }
        Ok(())
    }
}

/// Reduction over the sphere-pair metric, mirroring the CUDA kernel modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfCollisionReduction {
    /// `SELF_COLLISION_MAX`: the single most penetrating pair.
    Max,
    /// `SELF_COLLISION_SUM`: every penetrating pair.
    Sum,
    /// `SELF_COLLISION_PER_SPHERE_MAX`: each sphere's most penetrating pair.
    PerSphereMax,
}

/// Configuration of a self-collision query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelfCollisionCfg {
    /// Weight applied to the returned distance and gradient.
    pub weight: f32,
    /// Reduction over the sphere-pair metric.
    pub reduction: SelfCollisionReduction,
}

impl Default for SelfCollisionCfg {
    fn default() -> Self {
        Self {
            weight: 1.0,
            reduction: SelfCollisionReduction::Max,
        }
    }
}

/// Sphere-pair self collision with reusable distance and gradient buffers.
///
/// [`SelfCollision::distance`] is `[batch, horizon]` and
/// [`SelfCollision::gradient`] is `[batch, horizon, num_spheres, 4]`; the fourth
/// gradient component is cuRobo's sparse marker. [`SelfCollision::sparse_index`]
/// flags the spheres that contributed.
pub struct SelfCollision {
    table: SelfCollisionTable,
    cfg: SelfCollisionCfg,
    padding: Vec<f32>,
    distance: Tensor,
    gradient: Tensor,
    sparse: Vec<u8>,
    spheres: Vec<[f32; 4]>,
    bounds: Vec<[f32; 4]>,
    contributions: Vec<[f32; 4]>,
    maxima: Vec<(f32, u32)>,
}

impl SelfCollision {
    /// Build the query for `model`, taking the sphere padding from its collision
    /// spheres.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::NonFinite`] for a non-finite weight or sphere
    /// padding. A negative padding is allowed and shrinks the sphere, as in
    /// cuRobo, where it is the self-collision buffer minus the sphere buffer.
    pub fn new(model: &KinematicsModel, cfg: SelfCollisionCfg) -> Result<Self, SceneError> {
        require_finite("self-collision weight", cfg.weight)?;
        let table = SelfCollisionTable::from_model(model);
        let mut padding = Vec::with_capacity(table.num_spheres());
        for sphere in model.spheres() {
            require_finite(
                "self-collision sphere padding",
                sphere.self_collision_padding,
            )?;
            padding.push(sphere.self_collision_padding);
        }
        let spheres = table.num_spheres();
        Ok(Self {
            distance: Tensor::zeros(&[1, 1])?,
            gradient: Tensor::zeros(&[1, 1, spheres.max(1), 4])?,
            sparse: vec![0; spheres.max(1)],
            spheres: vec![[0.0; 4]; spheres],
            bounds: vec![[0.0; 4]; 2 * table.links.link_count],
            contributions: vec![[0.0; 4]; spheres],
            maxima: vec![(0.0, 0); spheres],
            padding,
            cfg,
            table,
        })
    }

    /// Configuration this query evaluates.
    pub fn cfg(&self) -> &SelfCollisionCfg {
        &self.cfg
    }

    /// The pair table the query walks.
    pub fn table(&self) -> &SelfCollisionTable {
        &self.table
    }

    /// The pair table, for enabling or disabling link pairs between queries.
    pub fn table_mut(&mut self) -> &mut SelfCollisionTable {
        &mut self.table
    }

    /// Per-state distance, `[batch, horizon]`.
    pub fn distance(&self) -> &Tensor {
        &self.distance
    }

    /// Per-sphere gradient, `[batch, horizon, num_spheres, 4]`.
    pub fn gradient(&self) -> &Tensor {
        &self.gradient
    }

    /// Per-sphere sparse marker, `[batch, horizon, num_spheres]`.
    pub fn sparse_index(&self) -> &[u8] {
        &self.sparse
    }

    /// Evaluate self collision for robot spheres `[batch, horizon, num_spheres, 4]`.
    ///
    /// A negative radius marks an inactive sphere, matching the CUDA kernel's
    /// `sphere.w >= 0` guard; the model's self-collision padding is added to
    /// every radius here, so callers pass the forward-kinematics spheres.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::TensorShape`] when the shape is not
    /// `[batch, horizon, num_spheres, 4]`, [`SceneError::NonFinite`] for a
    /// non-finite sphere, and [`SceneError::QueryCapacity`] when the shape
    /// exceeds [`MAX_QUERY_STATES`] or [`MAX_QUERY_ELEMENTS`].
    pub fn forward(&mut self, spheres: &Tensor) -> Result<(), SceneError> {
        let [batch, horizon, count] = sphere_shape(spheres, "robot spheres")?;
        if count != self.table.num_spheres() {
            return Err(SceneError::TensorShape {
                what: "robot spheres",
                expected: "[batch, horizon, num_spheres, 4] with the model's sphere count",
                found: spheres.shape().to_vec(),
            });
        }
        self.setup_buffers(batch, horizon, count)?;

        let weight = self.cfg.weight;
        let reduction = self.cfg.reduction;
        let data = spheres.data();
        let num_spheres = self.table.num_spheres();
        for value in self.distance.data_mut() {
            *value = 0.0;
        }
        for value in self.gradient.data_mut() {
            *value = 0.0;
        }
        self.sparse.fill(0);

        let states = batch * horizon;
        for state in 0..states {
            for sphere in 0..num_spheres {
                let offset = (state * num_spheres + sphere) * 4;
                self.spheres[sphere] = [
                    data[offset],
                    data[offset + 1],
                    data[offset + 2],
                    data[offset + 3] + self.padding[sphere],
                ];
            }
            self.compute_link_bounds();
            match reduction {
                SelfCollisionReduction::Max => self.reduce_max(state, weight),
                SelfCollisionReduction::Sum => self.reduce_sum(state, weight),
                SelfCollisionReduction::PerSphereMax => self.reduce_per_sphere_max(state, weight),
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
        let elements = validate_query_buffers(batch, horizon, count)?;
        let distance_shape = [batch, horizon];
        if self.distance.shape() != distance_shape {
            self.distance = Tensor::zeros(&distance_shape)?;
        }
        let gradient_shape = [batch, horizon, count, 4];
        if self.gradient.shape() != gradient_shape {
            self.gradient = Tensor::zeros(&gradient_shape)?;
            self.sparse = vec![0; elements];
        }
        Ok(())
    }

    /// World-space AABBs of the compact collision links, expanded by
    /// [`LINK_AABB_EPSILON`]; a link without an active sphere marks itself with
    /// `w = -1` and never overlaps.
    fn compute_link_bounds(&mut self) {
        let links = &self.table.links;
        for compact in 0..links.link_count {
            let start = links.link_sphere_offsets[compact] as usize;
            let end = links.link_sphere_offsets[compact + 1] as usize;
            let mut lower = [f32::INFINITY; 3];
            let mut upper = [f32::NEG_INFINITY; 3];
            let mut active = false;
            for &index in &links.link_sphere_indices[start..end] {
                let sphere = self.spheres[index as usize];
                if sphere[3] < 0.0 {
                    continue;
                }
                for axis in 0..3 {
                    lower[axis] = lower[axis].min(sphere[axis] - sphere[3]);
                    upper[axis] = upper[axis].max(sphere[axis] + sphere[3]);
                }
                active = true;
            }
            let marker = if active { 1.0 } else { -1.0 };
            self.bounds[2 * compact] = if active {
                [
                    lower[0] - LINK_AABB_EPSILON,
                    lower[1] - LINK_AABB_EPSILON,
                    lower[2] - LINK_AABB_EPSILON,
                    marker,
                ]
            } else {
                [0.0, 0.0, 0.0, marker]
            };
            self.bounds[2 * compact + 1] = if active {
                [
                    upper[0] + LINK_AABB_EPSILON,
                    upper[1] + LINK_AABB_EPSILON,
                    upper[2] + LINK_AABB_EPSILON,
                    marker,
                ]
            } else {
                [0.0, 0.0, 0.0, marker]
            };
        }
    }

    /// Whether the two compact links of a link pair can contain a touching pair.
    ///
    /// The link AABB is the union of its spheres' AABBs, so a sphere pair with a
    /// positive metric always overlaps; rejecting a disjoint link pair is exact.
    fn link_pair_overlaps(&self, link_pair: usize) -> bool {
        let [first, second] = self.table.links.link_pairs[link_pair];
        let lower_a = self.bounds[2 * first as usize];
        let upper_a = self.bounds[2 * first as usize + 1];
        let lower_b = self.bounds[2 * second as usize];
        let upper_b = self.bounds[2 * second as usize + 1];
        if lower_a[3] < 0.0 || lower_b[3] < 0.0 {
            return false;
        }
        lower_a[0] <= upper_b[0]
            && lower_b[0] <= upper_a[0]
            && lower_a[1] <= upper_b[1]
            && lower_b[1] <= upper_a[1]
            && lower_a[2] <= upper_b[2]
            && lower_b[2] <= upper_a[2]
    }

    /// `(r_i + r_j)^2 - |c_i - c_j|^2`, zero when either sphere is inactive.
    fn pair_metric(&self, pair_index: usize) -> f32 {
        let pair = &self.table.pairs[pair_index];
        let first = self.spheres[pair.first];
        let second = self.spheres[pair.second];
        if first[3] < 0.0 || second[3] < 0.0 {
            return 0.0;
        }
        let radius = first[3] + second[3];
        let dx = first[0] - second[0];
        let dy = first[1] - second[1];
        let dz = first[2] - second[2];
        radius * radius - (dx * dx + dy * dy + dz * dz)
    }

    fn reduce_max(&mut self, state: usize, weight: f32) {
        let mut best = (0.0f32, 0usize);
        for link_pair in 0..self.table.links.link_pairs.len() {
            if !self.link_pair_overlaps(link_pair) {
                continue;
            }
            let start = self.table.links.link_pair_offsets[link_pair] as usize;
            let end = self.table.links.link_pair_offsets[link_pair + 1] as usize;
            for &pair_index in &self.table.links.grouped_pairs[start..end] {
                let metric = self.pair_metric(pair_index as usize);
                if metric > best.0 {
                    best = (metric, pair_index as usize);
                }
            }
        }
        if best.0 <= 0.0 {
            return;
        }
        let pair = self.table.pairs[best.1];
        self.distance.data_mut()[state] = 0.5 * weight * best.0;
        let first = self.spheres[pair.first];
        let second = self.spheres[pair.second];
        let offset = state * self.table.num_spheres * 4;
        write_pair_gradient(
            self.gradient.data_mut(),
            offset,
            &mut self.sparse[state * self.table.num_spheres..],
            (pair.first, pair.second),
            first,
            second,
            weight,
        );
    }

    fn reduce_sum(&mut self, state: usize, weight: f32) {
        self.contributions.fill([0.0; 4]);
        let mut sum = 0.0f32;
        for link_pair in 0..self.table.links.link_pairs.len() {
            if !self.link_pair_overlaps(link_pair) {
                continue;
            }
            let start = self.table.links.link_pair_offsets[link_pair] as usize;
            let end = self.table.links.link_pair_offsets[link_pair + 1] as usize;
            for &pair_index in &self.table.links.grouped_pairs[start..end] {
                let metric = self.pair_metric(pair_index as usize);
                if metric <= 0.0 {
                    continue;
                }
                sum += metric;
                let pair = self.table.pairs[pair_index as usize];
                accumulate_pair_gradient(&mut self.contributions, pair, &self.spheres, weight);
            }
        }
        self.distance.data_mut()[state] = 0.5 * weight * sum;
        write_contributions(
            self.gradient.data_mut(),
            &mut self.sparse[state * self.table.num_spheres..],
            state * self.table.num_spheres,
            &self.contributions,
        );
    }

    fn reduce_per_sphere_max(&mut self, state: usize, weight: f32) {
        self.contributions.fill([0.0; 4]);
        self.maxima.fill((0.0, 0));
        for link_pair in 0..self.table.links.link_pairs.len() {
            if !self.link_pair_overlaps(link_pair) {
                continue;
            }
            let start = self.table.links.link_pair_offsets[link_pair] as usize;
            let end = self.table.links.link_pair_offsets[link_pair + 1] as usize;
            for &pair_index in &self.table.links.grouped_pairs[start..end] {
                let metric = self.pair_metric(pair_index as usize);
                if metric <= 0.0 {
                    continue;
                }
                let pair = self.table.pairs[pair_index as usize];
                // The CUDA encoding packs the distance bits above the partner
                // index, so an atomic maximum is a total order on the pair.
                update_partner_max(&mut self.maxima[pair.first], metric, pair.second);
                update_partner_max(&mut self.maxima[pair.second], metric, pair.first);
            }
        }
        let mut sum = 0.0f32;
        for sphere in 0..self.table.num_spheres {
            let (metric, partner) = self.maxima[sphere];
            if metric <= 0.0 {
                continue;
            }
            sum += metric;
            let pair = SpherePair {
                first: sphere,
                second: partner as usize,
                first_link: self.table.sphere_links[sphere],
                second_link: self.table.sphere_links[partner as usize],
                state: PairState::Enabled,
            };
            accumulate_pair_gradient(&mut self.contributions, pair, &self.spheres, weight);
        }
        self.distance.data_mut()[state] = 0.5 * weight * sum;
        write_contributions(
            self.gradient.data_mut(),
            &mut self.sparse[state * self.table.num_spheres..],
            state * self.table.num_spheres,
            &self.contributions,
        );
    }
}

fn update_partner_max(maximum: &mut (f32, u32), metric: f32, partner: usize) {
    let candidate = (metric, partner as u32);
    if (candidate.0.to_bits(), candidate.1) > (maximum.0.to_bits(), maximum.1) {
        *maximum = candidate;
    }
}

/// Write the two-sphere gradient of the global maximum pair.
fn write_pair_gradient(
    gradient: &mut [f32],
    offset: usize,
    sparse: &mut [u8],
    indices: (usize, usize),
    first: [f32; 4],
    second: [f32; 4],
    weight: f32,
) {
    let delta = [
        second[0] - first[0],
        second[1] - first[1],
        second[2] - first[2],
    ];
    for (position, sign) in [(indices.0, 1.0f32), (indices.1, -1.0)] {
        let base = offset + position * 4;
        gradient[base] = sign * weight * delta[0];
        gradient[base + 1] = sign * weight * delta[1];
        gradient[base + 2] = sign * weight * delta[2];
        gradient[base + 3] = -weight;
        sparse[position] = 1;
    }
}

/// Accumulate both endpoints of one positive pair, as
/// `atomic_add_collision_gradient` does in the CUDA sum reductions.
fn accumulate_pair_gradient(
    contributions: &mut [[f32; 4]],
    pair: SpherePair,
    spheres: &[[f32; 4]],
    weight: f32,
) {
    let first = spheres[pair.first];
    let second = spheres[pair.second];
    let delta = [
        second[0] - first[0],
        second[1] - first[1],
        second[2] - first[2],
    ];
    for (position, sign) in [(pair.first, 1.0f32), (pair.second, -1.0)] {
        let contribution = &mut contributions[position];
        contribution[0] += sign * weight * delta[0];
        contribution[1] += sign * weight * delta[1];
        contribution[2] += sign * weight * delta[2];
        contribution[3] = -weight;
    }
}

fn write_contributions(
    gradient: &mut [f32],
    sparse: &mut [u8],
    offset: usize,
    contributions: &[[f32; 4]],
) {
    for (sphere, contribution) in contributions.iter().enumerate() {
        if contribution[3] == 0.0 {
            continue;
        }
        let base = offset * 4 + sphere * 4;
        gradient[base..base + 4].copy_from_slice(contribution);
        sparse[sphere] = 1;
    }
}

/// Configuration of a robot-vs-scene collision query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneCollisionCfg {
    /// Weight applied to every cost and gradient.
    pub weight: f32,
    /// Distance band over which the cost is quadratic instead of linear.
    pub activation_distance: f32,
    /// Sum every sphere into one cost per state instead of one cost per sphere.
    pub sum_distance: bool,
    /// Replace the buffers instead of accumulating into them.
    pub overwrite_output: bool,
}

impl Default for SceneCollisionCfg {
    fn default() -> Self {
        Self {
            weight: 1.0,
            activation_distance: 0.0,
            sum_distance: false,
            overwrite_output: true,
        }
    }
}

/// cuRobo's collision activation: quadratic inside the band, linear beyond it.
pub(crate) fn activate_collision(distance: f32, eta: f32) -> (f32, f32) {
    if distance <= 0.0 {
        (0.0, 0.0)
    } else if distance > eta {
        (distance - 0.5 * eta, 1.0)
    } else {
        (0.5 * distance * distance / eta, distance / eta)
    }
}

/// Robot spheres against every obstacle of a [`Scene`].
///
/// [`SceneCollision::distance`] is `[batch, horizon, num_spheres]`, or
/// `[batch, horizon]` when [`SceneCollisionCfg::sum_distance`] is set;
/// [`SceneCollision::gradient`] is `[batch, horizon, num_spheres, 4]` with a
/// zero fourth component. As in the Warp kernel, the per-sphere gradient is
/// written in both modes; `sum_distance` only changes how the cost is reduced.
pub struct SceneCollision {
    cfg: SceneCollisionCfg,
    distance: Tensor,
    gradient: Tensor,
    contribution: Vec<[f32; 4]>,
}

impl SceneCollision {
    /// Build the query.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::NonFinite`] for a non-finite weight or activation
    /// distance and [`SceneError::OutOfRange`] for a negative activation
    /// distance.
    pub fn new(cfg: SceneCollisionCfg) -> Result<Self, SceneError> {
        require_finite("scene collision weight", cfg.weight)?;
        require_non_negative(
            "scene collision activation distance",
            cfg.activation_distance,
        )?;
        Ok(Self {
            cfg,
            distance: Tensor::zeros(&[1, 1, 1])?,
            gradient: Tensor::zeros(&[1, 1, 1, 4])?,
            contribution: Vec::new(),
        })
    }

    /// Configuration this query evaluates.
    pub fn cfg(&self) -> &SceneCollisionCfg {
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

    /// Evaluate the scene collision of robot spheres
    /// `[batch, horizon, num_spheres, 4]`.
    ///
    /// A negative radius marks an inactive sphere and matches the Warp kernel's
    /// `sphere.w >= 0` guard. Every live obstacle of `scene` is queried; a
    /// sphere beyond an obstacle's activation band contributes nothing.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::TensorShape`] when the shape is not
    /// `[batch, horizon, num_spheres, 4]`, [`SceneError::NonFinite`] for a
    /// non-finite sphere, and [`SceneError::QueryCapacity`] when the shape
    /// exceeds [`MAX_QUERY_STATES`] or [`MAX_QUERY_ELEMENTS`].
    pub fn forward(&mut self, scene: &Scene, spheres: &Tensor) -> Result<(), SceneError> {
        let [batch, horizon, count] = sphere_shape(spheres, "robot spheres")?;
        self.setup_buffers(batch, horizon, count)?;
        self.reset_output();
        let data = spheres.data();
        for state in 0..batch * horizon {
            self.accumulate_state(scene, data, count, state);
        }
        Ok(())
    }

    /// Evaluate every state against the environment its batch row names.
    ///
    /// `env_query_idx` is the Python `env_query_idx` tensor: one environment
    /// index per batch row, and every horizon step of a row queries that
    /// environment. Obstacle storage is never shared: each environment's state
    /// is read through its own index, so an update to one environment only
    /// changes the rows that name it.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::TensorShape`] when the spheres are not
    /// `[batch, horizon, num_spheres, 4]` or when `env_query_idx` does not hold
    /// exactly `batch` entries, [`SceneError::NonFinite`] for a non-finite
    /// sphere, and [`SceneError::EnvIndex`] for an environment index outside
    /// the scene. Indices are checked before any output is written.
    pub fn forward_multi_env(
        &mut self,
        scene: &MultiEnvScene,
        spheres: &Tensor,
        env_query_idx: &[u32],
    ) -> Result<(), SceneError> {
        let [batch, horizon, count] = sphere_shape(spheres, "robot spheres")?;
        if env_query_idx.len() != batch {
            return Err(SceneError::TensorShape {
                what: "env_query_idx",
                expected: "[batch]",
                found: vec![env_query_idx.len()],
            });
        }
        for &env in env_query_idx {
            scene.env(env as usize)?;
        }
        self.setup_buffers(batch, horizon, count)?;
        self.reset_output();
        let data = spheres.data();
        for state in 0..batch * horizon {
            let env = env_query_idx[state / horizon] as usize;
            let env_scene = scene.env(env)?;
            self.accumulate_state(env_scene, data, count, state);
        }
        Ok(())
    }

    fn reset_output(&mut self) {
        if !self.cfg.overwrite_output {
            return;
        }
        for value in self.distance.data_mut() {
            *value = 0.0;
        }
        for value in self.gradient.data_mut() {
            *value = 0.0;
        }
    }

    /// Accumulate one `[num_spheres, 4]` state against `scene`.
    fn accumulate_state(&mut self, scene: &Scene, data: &[f32], count: usize, state: usize) {
        let weight = self.cfg.weight;
        let eta = self.cfg.activation_distance;
        let sum_distance = self.cfg.sum_distance;
        let overwrite = self.cfg.overwrite_output;

        let mut state_cost = 0.0f32;
        for sphere in 0..count {
            let offset = (state * count + sphere) * 4;
            let radius = data[offset + 3];
            let mut accumulator = [0.0f32; 4];
            if radius >= 0.0 {
                let radius_adjusted = radius + eta;
                let center = Vec3::from_array([data[offset], data[offset + 1], data[offset + 2]])
                    .expect("the sphere tensor is finite");
                scene.visit_entries(&mut |_, entry| {
                    let local = entry.inverse().transform_point(center);
                    let (sdf, gradient) = entry.local_sdf_with_gradient(local, radius_adjusted);
                    let penetration = -sdf + radius_adjusted;
                    if penetration <= 0.0 {
                        return;
                    }
                    let (cost, scale) = activate_collision(penetration, eta);
                    let world = entry.pose().transform_vector(gradient * scale);
                    accumulator[0] += cost;
                    accumulator[1] += world.x();
                    accumulator[2] += world.y();
                    accumulator[3] += world.z();
                });
            }
            self.contribution[sphere] = accumulator;
            let base = (state * count + sphere) * 4;
            if overwrite {
                self.gradient.data_mut()[base] = weight * accumulator[1];
                self.gradient.data_mut()[base + 1] = weight * accumulator[2];
                self.gradient.data_mut()[base + 2] = weight * accumulator[3];
                self.gradient.data_mut()[base + 3] = 0.0;
            } else if accumulator[0] > 0.0 {
                self.gradient.data_mut()[base] += weight * accumulator[1];
                self.gradient.data_mut()[base + 1] += weight * accumulator[2];
                self.gradient.data_mut()[base + 2] += weight * accumulator[3];
            }
            if sum_distance {
                state_cost += weight * accumulator[0];
                continue;
            }
            if overwrite {
                self.distance.data_mut()[state * count + sphere] = weight * accumulator[0];
            } else if accumulator[0] > 0.0 {
                self.distance.data_mut()[state * count + sphere] += weight * accumulator[0];
            }
        }
        if sum_distance {
            self.distance.data_mut()[state] += state_cost;
        }
    }

    fn setup_buffers(
        &mut self,
        batch: usize,
        horizon: usize,
        count: usize,
    ) -> Result<(), SceneError> {
        validate_query_buffers(batch, horizon, count)?;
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
        if self.contribution.len() != count {
            self.contribution = vec![[0.0; 4]; count];
        }
        Ok(())
    }
}

/// Validate a `[batch, horizon, num_spheres, 4]` sphere tensor.
pub(crate) fn sphere_shape(spheres: &Tensor, what: &'static str) -> Result<[usize; 3], SceneError> {
    let shape = spheres.shape();
    if shape.len() != 4 || shape[3] != 4 {
        return Err(SceneError::TensorShape {
            what,
            expected: "[batch, horizon, num_spheres, 4]",
            found: shape.to_vec(),
        });
    }
    if !spheres.is_finite() {
        let value = spheres
            .data()
            .iter()
            .copied()
            .find(|value| !value.is_finite())
            .unwrap_or(f32::NAN);
        return Err(SceneError::NonFinite { field: what, value });
    }
    Ok([shape[0], shape[1], shape[2]])
}
