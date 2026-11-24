// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic action seeds and seed windows.
//!
//! [`SeedManager`] mirrors `curobo/_src/solver/manager_seed.py`: caller-provided
//! seeds are used first, extra provided seeds are truncated, and the remainder
//! of the request is filled from a deterministic sampler bounded to the joint
//! limits. Each request consumes a contiguous *window* of the sample buffer, so
//! repeated solves and planning retries advance through the sequence in a fixed
//! order, and [`SeedManager::reset_seed`] rewinds to the first window.
//!
//! The sampler is a scrambled Halton sequence: dimension `d` uses the `d`-th
//! prime base, the sequence index is shifted by a seed-derived offset inside the
//! base, and a seed-derived rotation in `[0, 1)` is added modulo one
//! (Cranley-Patterson rotation). Every value is computed in `f32` from integer
//! digits, so a given `(seed, index)` always produces the same sample.
//!
//! Python comparison: `scipy.stats.qmc.Halton` scrambles digits with a random
//! linear scramble and, for requests larger than half the buffer, draws random
//! indices from a PyTorch generator. This port uses one documented digit-shift
//! plus rotation and always walks the buffer contiguously. The seed *values*
//! therefore differ from the Python oracle (G3 records that suite as `blocked`);
//! the order, window advance, bounds, and reset behavior are deterministic and
//! are what the goldens verify.

use crate::error::OptimError;

/// Samples materialized per seed buffer before the cursor wraps to zero.
pub const SEED_BUFFER_SIZE: usize = 2000;

/// Default sampler seed, matching `SeedManager(random_seed=123)`.
pub const DEFAULT_RANDOM_SEED: u64 = 123;

/// Largest action dimension the prime table covers.
pub const MAX_SEED_DIM: usize = 64;

/// First [`MAX_SEED_DIM`] prime bases, in dimension order.
const SEED_PRIMES: [u32; MAX_SEED_DIM] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307,
    311,
];

/// Deterministic low-discrepancy sampler over `dim` dimensions.
#[derive(Debug, Clone)]
pub struct HaltonSeeds {
    bases: Vec<u32>,
    shifts: Vec<u32>,
    offsets: Vec<f32>,
}

impl HaltonSeeds {
    /// Builds the sampler for `dim` dimensions from an integer `seed`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Config`] when `dim` is zero or exceeds
    /// [`MAX_SEED_DIM`].
    pub fn new(dim: usize, seed: u64) -> Result<Self, OptimError> {
        if dim == 0 || dim > MAX_SEED_DIM {
            return Err(OptimError::Config {
                field: "seed action_dim",
                requirement: "in 1..=64",
                value: dim as f32,
            });
        }
        let mut bases = Vec::with_capacity(dim);
        let mut shifts = Vec::with_capacity(dim);
        let mut offsets = Vec::with_capacity(dim);
        for (index, base) in SEED_PRIMES.iter().copied().take(dim).enumerate() {
            let mixed = splitmix64(
                seed ^ (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (base as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93),
            );
            bases.push(base);
            shifts.push((mixed % base as u64) as u32);
            offsets.push(((mixed >> 40) as f32) * (1.0 / 16_777_216.0));
        }
        Ok(Self {
            bases,
            shifts,
            offsets,
        })
    }

    /// Dimensions the sampler produces.
    pub fn dimension(&self) -> usize {
        self.bases.len()
    }

    /// Prime base of dimension `dimension_index`.
    pub fn base(&self, dimension_index: usize) -> Option<u32> {
        self.bases.get(dimension_index).copied()
    }

    /// Uniform sample `[d]` in `[0, 1)` at sequence `index`.
    ///
    /// # Panics
    ///
    /// Panics only if the sampler is empty, which [`HaltonSeeds::new`] rejects.
    pub fn uniform(&self, index: usize) -> Vec<f32> {
        let mut sample = vec![0.0; self.bases.len()];
        self.uniform_into(index, &mut sample);
        sample
    }

    /// Writes the uniform sample at sequence `index` into `sample`.
    ///
    /// # Panics
    ///
    /// Panics when `sample.len()` differs from [`HaltonSeeds::dimension`].
    pub fn uniform_into(&self, index: usize, sample: &mut [f32]) {
        assert_eq!(sample.len(), self.bases.len(), "sampler output length");
        for (dimension_index, value) in sample.iter_mut().enumerate() {
            let base = self.bases[dimension_index];
            let shift = self.shifts[dimension_index] as u64;
            let rotated =
                radical_inverse(index as u64 + shift, base) + self.offsets[dimension_index];
            *value = if rotated >= 1.0 {
                rotated - 1.0
            } else {
                rotated
            };
        }
    }
}

/// Radical inverse of `index` in `base`, accumulated in `f32` from the least
/// significant digit.
fn radical_inverse(mut index: u64, base: u32) -> f32 {
    let inverse_base = 1.0f32 / base as f32;
    let mut factor = inverse_base;
    let mut value = 0.0f32;
    while index > 0 {
        value += (index % base as u64) as f32 * factor;
        index /= base as u64;
        factor *= inverse_base;
    }
    value
}

/// SplitMix64 finalizer used to derive per-dimension scrambles from the seed.
pub(crate) fn splitmix64(state: u64) -> u64 {
    let mut z = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Caller-provided seeds with their raw tensor axes.
///
/// The layout is positional, exactly like the Python `seed_config` tensor:
/// [`SeedInput::batch_major`] stores `(batch, seeds, dof)` and
/// [`SeedInput::seed_major`] stores `(seeds, batch, dof)`. The first axis is
/// read as the batch axis, and the seed axis is taken from the first axis unless
/// it disagrees with the problem batch and the second axis matches it, which is
/// the Python permute. A square grid is therefore read positionally, as Python
/// does, not by the constructor name.
#[derive(Debug, Clone)]
pub struct SeedInput {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
    dim: usize,
}

impl SeedInput {
    /// Builds an input whose first axis is the batch axis.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when `data` is not exactly
    /// `batch * seeds * dim` long or any dimension is zero.
    pub fn batch_major(
        data: Vec<f32>,
        batch: usize,
        seeds: usize,
        dim: usize,
    ) -> Result<Self, OptimError> {
        Self::new(data, batch, seeds, dim)
    }

    /// Builds an input whose first axis is the seed axis.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] when `data` is not exactly
    /// `seeds * batch * dim` long or any dimension is zero.
    pub fn seed_major(
        data: Vec<f32>,
        seeds: usize,
        batch: usize,
        dim: usize,
    ) -> Result<Self, OptimError> {
        Self::new(data, seeds, batch, dim)
    }

    fn new(data: Vec<f32>, rows: usize, cols: usize, dim: usize) -> Result<Self, OptimError> {
        let expected = rows * cols * dim;
        if rows == 0 || cols == 0 || dim == 0 || data.len() != expected {
            return Err(OptimError::Shape {
                what: "seed input",
                expected,
                found: data.len(),
            });
        }
        Ok(Self {
            data,
            rows,
            cols,
            dim,
        })
    }

    /// Length of the first axis.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Length of the second axis.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Joint dimension of one seed.
    pub fn dim(&self) -> usize {
        self.dim
    }

    fn value(&self, row: usize, col: usize, joint: usize) -> f32 {
        self.data[(row * self.cols + col) * self.dim + joint]
    }
}

/// Prepared seeds, flat in `(batch, seeds, dof)` order.
#[derive(Debug, Clone, PartialEq)]
pub struct SeedBatch {
    batch: usize,
    seeds: usize,
    dim: usize,
    provided: usize,
    generated: usize,
    data: Vec<f32>,
}

impl SeedBatch {
    fn empty(batch: usize, seeds: usize, dim: usize) -> Self {
        Self {
            batch,
            seeds,
            dim,
            provided: 0,
            generated: 0,
            data: vec![0.0; batch * seeds * dim],
        }
    }

    fn set(&mut self, batch_index: usize, seed_index: usize, values: &[f32]) {
        let start = (batch_index * self.seeds + seed_index) * self.dim;
        self.data[start..start + self.dim].copy_from_slice(values);
    }

    /// Number of batch items.
    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Seeds per batch item.
    pub fn seeds(&self) -> usize {
        self.seeds
    }

    /// Joint dimension of one seed.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Seeds taken from the caller-provided input, per batch item.
    pub fn provided(&self) -> usize {
        self.provided
    }

    /// Seeds generated by the sampler, per batch item.
    pub fn generated(&self) -> usize {
        self.generated
    }

    /// Flat `(batch, seeds, dof)` data.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// One seed's values.
    pub fn seed(&self, batch_index: usize, seed_index: usize) -> &[f32] {
        let start = (batch_index * self.seeds + seed_index) * self.dim;
        &self.data[start..start + self.dim]
    }
}

/// One consumed contiguous window of the seed buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeedWindow {
    /// Retry or solve attempt the window belongs to.
    pub attempt: usize,
    /// First buffer index of the window.
    pub start: usize,
    /// Number of samples the window consumed.
    pub width: usize,
}

/// Pure-Rust analog of `curobo/_src/solver/manager_seed.py`.
#[derive(Debug, Clone)]
pub struct SeedManager {
    action_dim: usize,
    lows: Vec<f32>,
    highs: Vec<f32>,
    sampler: HaltonSeeds,
    random_seed: u64,
    cursor: usize,
    buffer_size: usize,
}

impl SeedManager {
    /// Builds a manager for `action_dim` joints bounded by `lows..=highs`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for mismatched bound lengths and
    /// [`OptimError::Config`] for a zero or oversized dimension.
    pub fn new(
        action_dim: usize,
        action_bound_lows: &[f32],
        action_bound_highs: &[f32],
        random_seed: u64,
    ) -> Result<Self, OptimError> {
        if action_bound_lows.len() != action_dim {
            return Err(OptimError::Shape {
                what: "seed action_bound_lows",
                expected: action_dim,
                found: action_bound_lows.len(),
            });
        }
        if action_bound_highs.len() != action_dim {
            return Err(OptimError::Shape {
                what: "seed action_bound_highs",
                expected: action_dim,
                found: action_bound_highs.len(),
            });
        }
        Ok(Self {
            action_dim,
            lows: action_bound_lows.to_vec(),
            highs: action_bound_highs.to_vec(),
            sampler: HaltonSeeds::new(action_dim, random_seed)?,
            random_seed,
            cursor: 0,
            buffer_size: SEED_BUFFER_SIZE,
        })
    }

    /// Overrides the buffer length the cursor wraps at.
    ///
    /// The Python buffer is fixed at 2000 samples; shorter buffers exist so the
    /// wrap is testable without generating 2000 seeds.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] when `buffer_size` is zero.
    pub fn with_buffer_size(mut self, buffer_size: usize) -> Result<Self, OptimError> {
        if buffer_size == 0 {
            return Err(OptimError::Budget {
                field: "seed buffer_size",
                requirement: "positive",
                value: buffer_size,
            });
        }
        self.buffer_size = buffer_size;
        self.cursor = 0;
        Ok(self)
    }

    /// Joint dimension of one seed.
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Sampler seed.
    pub fn random_seed(&self) -> u64 {
        self.random_seed
    }

    /// Buffer length the cursor wraps at.
    pub fn buffer_size(&self) -> usize {
        self.buffer_size
    }

    /// Next buffer index a window starts at.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// The sampler, for callers that need a single deterministic sample.
    pub fn sampler(&self) -> &HaltonSeeds {
        &self.sampler
    }

    /// Rewinds the window cursor to the first sample.
    pub fn reset_seed(&mut self) {
        self.cursor = 0;
    }

    /// Fills `num_seeds` seeds per batch item from the sampler.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Budget`] when one request exceeds the buffer
    /// length, and [`OptimError::Shape`] for zero batch or seed counts.
    pub fn generate_random_actions(
        &mut self,
        batch_size: usize,
        num_seeds: usize,
    ) -> Result<SeedBatch, OptimError> {
        if batch_size == 0 || num_seeds == 0 {
            return Err(OptimError::Shape {
                what: "seed request",
                expected: 1,
                found: batch_size.min(num_seeds),
            });
        }
        let count = batch_size * num_seeds;
        let start = self.start_window(count)?;
        Ok(self.fill_window(batch_size, num_seeds, start))
    }

    fn fill_window(&self, batch_size: usize, num_seeds: usize, start: usize) -> SeedBatch {
        let mut seeds = SeedBatch::empty(batch_size, num_seeds, self.action_dim);
        let mut uniform = vec![0.0f32; self.action_dim];
        let mut bounded = vec![0.0f32; self.action_dim];
        for batch_index in 0..batch_size {
            for seed_index in 0..num_seeds {
                self.sampler
                    .uniform_into(start + batch_index * num_seeds + seed_index, &mut uniform);
                for (joint, value) in uniform.iter().enumerate() {
                    bounded[joint] =
                        self.lows[joint] + value * (self.highs[joint] - self.lows[joint]);
                }
                seeds.set(batch_index, seed_index, &bounded);
            }
        }
        seeds.generated = num_seeds;
        seeds
    }

    /// Prepares `num_seeds` seeds per batch item, using `provided` first.
    ///
    /// Provided seeds are truncated to `num_seeds`, and the remaining columns
    /// are generated in the same request's window, exactly as
    /// `SeedManager.prepare_action_seeds` concatenates provided and random
    /// seeds. A provided batch that matches the problem only after swapping the
    /// seed and batch axes is accepted, mirroring the Python permute.
    ///
    /// # Errors
    ///
    /// Returns [`OptimError::Shape`] for zero counts or a joint-dimension
    /// mismatch, and [`OptimError::SeedBatch`] when neither axis matches the
    /// problem batch.
    pub fn prepare_action_seeds(
        &mut self,
        batch_size: usize,
        num_seeds: usize,
        provided: Option<&SeedInput>,
    ) -> Result<SeedBatch, OptimError> {
        if batch_size == 0 || num_seeds == 0 {
            return Err(OptimError::Shape {
                what: "seed request",
                expected: 1,
                found: batch_size.min(num_seeds),
            });
        }
        let mut seeds = SeedBatch::empty(batch_size, num_seeds, self.action_dim);
        let mut provided_count = 0;
        let mut transposed = false;
        if let Some(input) = provided {
            if input.dim() != self.action_dim {
                return Err(OptimError::Shape {
                    what: "seed input dim",
                    expected: self.action_dim,
                    found: input.dim(),
                });
            }
            if input.rows() != batch_size {
                if input.cols() == batch_size {
                    transposed = true;
                    provided_count = input.rows().min(num_seeds);
                } else {
                    return Err(OptimError::SeedBatch {
                        expected: batch_size,
                        found: input.rows(),
                    });
                }
            } else {
                provided_count = input.cols().min(num_seeds);
            }
            let mut values = vec![0.0f32; self.action_dim];
            for batch_index in 0..batch_size {
                for seed_index in 0..provided_count {
                    let (row, col) = if transposed {
                        (seed_index, batch_index)
                    } else {
                        (batch_index, seed_index)
                    };
                    for (joint, value) in values.iter_mut().enumerate() {
                        *value = input.value(row, col, joint);
                    }
                    seeds.set(batch_index, seed_index, &values);
                }
            }
        }
        let generated = num_seeds - provided_count;
        if generated > 0 {
            let generated_seeds = self.generate_random_actions(batch_size, generated)?;
            for batch_index in 0..batch_size {
                for seed_index in 0..generated {
                    seeds.set(
                        batch_index,
                        provided_count + seed_index,
                        generated_seeds.seed(batch_index, seed_index),
                    );
                }
            }
        }
        seeds.provided = provided_count;
        seeds.generated = generated;
        Ok(seeds)
    }

    /// Prepare seeds into caller-owned buffers without allocating.
    ///
    /// The output is `[batch, num_seeds, action_dim]`. `provided`, when present,
    /// holds one current-state seed per batch row and occupies the first seed
    /// column; the remainder comes from the deterministic sampler window. The
    /// returned value is that window's start index.
    pub fn prepare_action_seeds_into(
        &mut self,
        out: &mut [f32],
        scratch: &mut [f32],
        batch_size: usize,
        num_seeds: usize,
        provided: Option<&[f32]>,
    ) -> Result<usize, OptimError> {
        if batch_size == 0 || num_seeds == 0 {
            return Err(OptimError::Shape {
                what: "seed request",
                expected: 1,
                found: batch_size.min(num_seeds),
            });
        }
        if out.len() != batch_size * num_seeds * self.action_dim || scratch.len() < self.action_dim
        {
            return Err(OptimError::Shape {
                what: "seed output",
                expected: batch_size * num_seeds * self.action_dim,
                found: out.len(),
            });
        }
        let provided_count = usize::from(provided.is_some()).min(num_seeds);
        let generated = num_seeds - provided_count;
        let start = self.start_window(batch_size * generated)?;
        for batch_index in 0..batch_size {
            if let Some(values) = provided {
                let base = (batch_index * num_seeds) * self.action_dim;
                out[base..base + self.action_dim].copy_from_slice(
                    &values[batch_index * self.action_dim..(batch_index + 1) * self.action_dim],
                );
            }
            for seed_index in 0..generated {
                self.sampler
                    .uniform_into(start + batch_index * generated + seed_index, scratch);
                let base =
                    (batch_index * num_seeds + provided_count + seed_index) * self.action_dim;
                for (joint, value) in scratch.iter().enumerate().take(self.action_dim) {
                    out[base + joint] =
                        self.lows[joint] + value * (self.highs[joint] - self.lows[joint]);
                }
            }
        }
        Ok(start)
    }

    /// Consumes the next window of `num_seeds` generated seeds per batch item.
    ///
    /// Each planning retry calls this once; the window index and start are
    /// returned so the retry order is recorded rather than inferred.
    ///
    /// # Errors
    ///
    /// Propagates the same errors as [`SeedManager::generate_random_actions`].
    pub fn next_window(
        &mut self,
        batch_size: usize,
        num_seeds: usize,
        attempt: usize,
    ) -> Result<(SeedBatch, SeedWindow), OptimError> {
        if batch_size == 0 || num_seeds == 0 {
            return Err(OptimError::Shape {
                what: "seed request",
                expected: 1,
                found: batch_size.min(num_seeds),
            });
        }
        let width = batch_size * num_seeds;
        let start = self.start_window(width)?;
        let seeds = self.fill_window(batch_size, num_seeds, start);
        Ok((
            seeds,
            SeedWindow {
                attempt,
                start,
                width,
            },
        ))
    }

    /// Reserves `count` contiguous buffer indices and advances the cursor.
    fn start_window(&mut self, count: usize) -> Result<usize, OptimError> {
        if count > self.buffer_size {
            return Err(OptimError::Budget {
                field: "seed window width",
                requirement: "at most seed buffer_size samples",
                value: count,
            });
        }
        let start = if self.cursor + count > self.buffer_size {
            0
        } else {
            self.cursor
        };
        self.cursor = start + count;
        Ok(start)
    }
}
