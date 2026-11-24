// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contiguous row-major `f32` tensors with a declared shape.

use crate::error::ShapeError;

/// A dense, row-major (C-order) `f32` tensor.
///
/// The buffer length is always exactly the product of `shape`, which is the same
/// layout a Python tensor and an exported artifact tensor use. The type carries
/// no device: it is host memory that a backend may copy to the device named by
/// a [`DeviceCfg`](crate::DeviceCfg).
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    /// Build a tensor from a shape and a row-major buffer.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ElementCount`] when `data.len()` is not the product
    /// of `shape` and [`ShapeError::Overflow`] when that product does not fit in
    /// `usize`.
    pub fn new(shape: &[usize], data: Vec<f32>) -> Result<Self, ShapeError> {
        let required = element_count(shape).ok_or_else(|| ShapeError::Overflow {
            what: "tensor",
            shape: shape.to_vec(),
        })?;
        if required != data.len() {
            return Err(ShapeError::ElementCount {
                what: "tensor",
                shape: shape.to_vec(),
                required,
                elements: data.len(),
            });
        }
        Ok(Self {
            shape: shape.to_vec(),
            data,
        })
    }

    /// Build a zero-filled tensor.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Overflow`] when the element count does not fit in
    /// `usize`.
    pub fn zeros(shape: &[usize]) -> Result<Self, ShapeError> {
        Self::filled(shape, 0.0)
    }

    /// Build a tensor filled with `value`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Overflow`] when the element count does not fit in
    /// `usize`.
    pub fn filled(shape: &[usize], value: f32) -> Result<Self, ShapeError> {
        let elements = element_count(shape).ok_or_else(|| ShapeError::Overflow {
            what: "tensor",
            shape: shape.to_vec(),
        })?;
        Ok(Self {
            shape: shape.to_vec(),
            data: vec![value; elements],
        })
    }

    /// Row-major shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Number of stored elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the tensor stores no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Row-major element buffer.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Mutable row-major element buffer.
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Change the shape in place, filling new elements with `value`.
    ///
    /// Existing storage is reused when its capacity is sufficient.
    pub fn resize(&mut self, shape: &[usize], value: f32) -> Result<(), ShapeError> {
        let elements = element_count(shape).ok_or_else(|| ShapeError::Overflow {
            what: "tensor resize",
            shape: shape.to_vec(),
        })?;
        self.shape.clear();
        self.shape.extend_from_slice(shape);
        self.data.resize(elements, value);
        Ok(())
    }

    /// Consume the tensor and return its element buffer.
    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    /// Whether every element is finite.
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|value| value.is_finite())
    }

    /// Read one element by multi-index.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Rank`] for a multi-index of the wrong length and
    /// [`ShapeError::Index`] for an out-of-bounds coordinate.
    pub fn get(&self, index: &[usize]) -> Result<f32, ShapeError> {
        let offset = self.offset(index)?;
        Ok(self.data[offset])
    }

    /// Write one element by multi-index.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Tensor::get`].
    pub fn set(&mut self, index: &[usize], value: f32) -> Result<(), ShapeError> {
        let offset = self.offset(index)?;
        self.data[offset] = value;
        Ok(())
    }

    /// Return the same elements under another shape.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::ElementCount`] when the new shape needs a different
    /// number of elements and [`ShapeError::Overflow`] when its product
    /// overflows.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self, ShapeError> {
        let required = element_count(shape).ok_or_else(|| ShapeError::Overflow {
            what: "reshape",
            shape: shape.to_vec(),
        })?;
        if required != self.data.len() {
            return Err(ShapeError::ElementCount {
                what: "reshape",
                shape: shape.to_vec(),
                required,
                elements: self.data.len(),
            });
        }
        Ok(Self {
            shape: shape.to_vec(),
            data: self.data.clone(),
        })
    }

    /// Broadcast to a larger shape using NumPy rules: right-aligned dimensions
    /// must be equal or one of them must be `1`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Rank`] when the target has lower rank and
    /// [`ShapeError::Mismatch`] when a dimension cannot be broadcast.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self, ShapeError> {
        if shape.len() < self.rank() {
            return Err(ShapeError::Rank {
                what: "broadcast target",
                expected: self.rank(),
                got: shape.to_vec(),
            });
        }
        let offset = shape.len() - self.rank();
        for (dim, &source) in self.shape.iter().enumerate() {
            let target = shape[offset + dim];
            if source != target && source != 1 {
                return Err(ShapeError::Mismatch {
                    what: "broadcast source",
                    expected: shape.to_vec(),
                    got: self.shape.clone(),
                });
            }
        }
        let total = element_count(shape).ok_or_else(|| ShapeError::Overflow {
            what: "broadcast target",
            shape: shape.to_vec(),
        })?;
        let target_strides = strides(shape);
        let source_strides = strides(&self.shape);
        let mut data = Vec::with_capacity(total);
        for flat in 0..total {
            let coordinates = unravel(flat, shape, &target_strides);
            let mut source = 0;
            for (dim, &extent) in self.shape.iter().enumerate() {
                let coordinate = coordinates[offset + dim];
                let source_coordinate = if extent == 1 { 0 } else { coordinate };
                source += source_coordinate * source_strides[dim];
            }
            data.push(self.data[source]);
        }
        Ok(Self {
            shape: shape.to_vec(),
            data,
        })
    }

    /// Select entries along `axis` in the given order.
    ///
    /// The output carries the same shape with `axis` resized to
    /// `indices.len()`, which is how joint and link names are reordered.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Axis`] for an unknown axis and
    /// [`ShapeError::Index`] for an out-of-bounds index.
    pub fn gather(&self, axis: usize, indices: &[usize]) -> Result<Self, ShapeError> {
        if axis >= self.rank() {
            return Err(ShapeError::Axis {
                what: "tensor",
                axis,
                rank: self.rank(),
            });
        }
        let extent = self.shape[axis];
        for &index in indices {
            if index >= extent {
                return Err(ShapeError::Index {
                    what: "tensor",
                    axis,
                    index,
                    extent,
                });
            }
        }
        let mut shape = self.shape.clone();
        shape[axis] = indices.len();
        let total = element_count(&shape).expect("a validated shape keeps a valid element count");
        let source_strides = strides(&self.shape);
        let target_strides = strides(&shape);
        let mut data = Vec::with_capacity(total);
        for flat in 0..total {
            let coordinates = unravel(flat, &shape, &target_strides);
            let mut source = 0;
            for (dim, &coordinate) in coordinates.iter().enumerate() {
                let source_coordinate = if dim == axis {
                    indices[coordinate]
                } else {
                    coordinate
                };
                source += source_coordinate * source_strides[dim];
            }
            data.push(self.data[source]);
        }
        Ok(Self { shape, data })
    }

    /// Whether both tensors have the same shape and every element differs by at
    /// most `tolerance`.
    pub fn all_close(&self, other: &Self, tolerance: f32) -> bool {
        self.shape == other.shape
            && self
                .data
                .iter()
                .zip(&other.data)
                .all(|(left, right)| (left - right).abs() <= tolerance)
    }

    fn offset(&self, index: &[usize]) -> Result<usize, ShapeError> {
        if index.len() != self.rank() {
            return Err(ShapeError::Rank {
                what: "tensor index",
                expected: self.rank(),
                got: vec![index.len()],
            });
        }
        let mut offset = 0;
        for (axis, (&coordinate, &extent)) in index.iter().zip(&self.shape).enumerate() {
            if coordinate >= extent {
                return Err(ShapeError::Index {
                    what: "tensor",
                    axis,
                    index: coordinate,
                    extent,
                });
            }
            offset = offset * extent + coordinate;
        }
        Ok(offset)
    }
}

/// Element count implied by `shape`, or `None` when it overflows `usize`.
pub(crate) fn element_count(shape: &[usize]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
}

/// Row-major strides of `shape`.
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// Multi-index of a row-major flat offset.
fn unravel(flat: usize, shape: &[usize], strides: &[usize]) -> Vec<usize> {
    let mut remainder = flat;
    let mut coordinates = vec![0usize; shape.len()];
    for (axis, &stride) in strides.iter().enumerate() {
        if stride == 0 {
            continue;
        }
        coordinates[axis] = remainder / stride;
        remainder %= stride;
    }
    coordinates
}

/// Broadcast two batch shapes using NumPy rules.
///
/// # Errors
///
/// Returns [`ShapeError::Mismatch`] when a trailing dimension is neither equal
/// nor `1` on one side.
pub(crate) fn broadcast_shape(left: &[usize], right: &[usize]) -> Result<Vec<usize>, ShapeError> {
    let rank = left.len().max(right.len());
    let mut shape = Vec::with_capacity(rank);
    for axis in 0..rank {
        let left_dim = aligned_dim(left, rank, axis);
        let right_dim = aligned_dim(right, rank, axis);
        let broadcast = if left_dim == right_dim || right_dim == 1 {
            left_dim
        } else if left_dim == 1 {
            right_dim
        } else {
            return Err(ShapeError::Mismatch {
                what: "broadcast batch",
                expected: left.to_vec(),
                got: right.to_vec(),
            });
        };
        shape.push(broadcast);
    }
    Ok(shape)
}

fn aligned_dim(shape: &[usize], rank: usize, axis: usize) -> usize {
    let offset = rank - shape.len();
    if axis < offset {
        1
    } else {
        shape[axis - offset]
    }
}

/// Require `tensor` to end in `expected` components.
pub(crate) fn require_last_dimension(
    tensor: &Tensor,
    what: &'static str,
    expected: usize,
) -> Result<(), ShapeError> {
    let shape = tensor.shape();
    let Some(&last) = shape.last() else {
        return Err(ShapeError::Rank {
            what,
            expected: 1,
            got: shape.to_vec(),
        });
    };
    if last != expected {
        return Err(ShapeError::LastDimension {
            what,
            expected,
            got: last,
        });
    }
    Ok(())
}

/// Require every dimension of `tensor` to be nonzero.
pub(crate) fn require_nonzero_dims(tensor: &Tensor, what: &'static str) -> Result<(), ShapeError> {
    if tensor.shape().contains(&0) {
        return Err(ShapeError::EmptyDimension {
            what,
            shape: tensor.shape().to_vec(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_and_buffer_round_trip() {
        let tensor = Tensor::new(&[2, 3], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert_eq!(tensor.shape(), [2, 3]);
        assert_eq!(tensor.rank(), 2);
        assert_eq!(tensor.len(), 6);
        assert_eq!(tensor.get(&[1, 2]).unwrap(), 5.0);
        assert_eq!(tensor.get(&[0, 1]).unwrap(), 1.0);
    }

    #[test]
    fn element_count_mismatch_is_a_shape_error() {
        assert_eq!(
            Tensor::new(&[2, 3], vec![0.0; 5]),
            Err(ShapeError::ElementCount {
                what: "tensor",
                shape: vec![2, 3],
                required: 6,
                elements: 5,
            })
        );
    }

    #[test]
    fn gather_reorders_along_the_requested_axis() {
        let tensor = Tensor::new(&[2, 3], vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0]).unwrap();
        let columns = tensor.gather(1, &[2, 0]).unwrap();
        assert_eq!(columns.shape(), [2, 2]);
        assert_eq!(columns.data(), [12.0, 10.0, 22.0, 20.0]);
        let rows = tensor.gather(0, &[1]).unwrap();
        assert_eq!(rows.data(), [20.0, 21.0, 22.0]);
    }

    #[test]
    fn broadcast_repeats_unit_dimensions() {
        let column = Tensor::new(&[2, 1], vec![1.0, 2.0]).unwrap();
        assert_eq!(
            column.broadcast_to(&[2, 3]).unwrap().data(),
            [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
        );
        let scalar = Tensor::new(&[], vec![7.0]).unwrap();
        assert_eq!(
            scalar.broadcast_to(&[2, 2]).unwrap().data(),
            [7.0, 7.0, 7.0, 7.0]
        );
        let row = Tensor::new(&[2], vec![1.0, 2.0]).unwrap();
        assert_eq!(
            row.broadcast_to(&[3, 2]).unwrap().data(),
            [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
        );
    }

    #[test]
    fn broadcast_rejects_incompatible_shapes() {
        let tensor = Tensor::new(&[2, 3], vec![0.0; 6]).unwrap();
        assert!(matches!(
            tensor.broadcast_to(&[4, 3]),
            Err(ShapeError::Mismatch { .. })
        ));
        assert!(matches!(
            tensor.broadcast_to(&[3]),
            Err(ShapeError::Rank {
                what: "broadcast target",
                ..
            })
        ));
    }

    #[test]
    fn out_of_bounds_access_is_typed() {
        let mut tensor = Tensor::new(&[2, 3], vec![0.0; 6]).unwrap();
        assert!(matches!(
            tensor.get(&[2, 0]),
            Err(ShapeError::Index {
                what: "tensor",
                axis: 0,
                index: 2,
                extent: 2,
            })
        ));
        assert!(matches!(
            tensor.set(&[0], 1.0),
            Err(ShapeError::Rank {
                what: "tensor index",
                ..
            })
        ));
        assert!(matches!(
            tensor.gather(1, &[3]),
            Err(ShapeError::Index { axis: 1, .. })
        ));
    }

    #[test]
    fn reshape_requires_the_same_element_count() {
        let tensor = Tensor::new(&[2, 3], vec![0.0; 6]).unwrap();
        assert_eq!(tensor.reshape(&[6]).unwrap().shape(), [6]);
        assert!(matches!(
            tensor.reshape(&[2, 2]),
            Err(ShapeError::ElementCount { .. })
        ));
    }

    #[test]
    fn finiteness_and_tolerance_checks_are_elementwise() {
        let finite = Tensor::new(&[2], vec![1.0, 2.0]).unwrap();
        let mut broken = finite.clone();
        broken.data_mut()[1] = f32::NAN;
        assert!(finite.is_finite());
        assert!(!broken.is_finite());
        assert!(finite.all_close(&Tensor::new(&[2], vec![1.0, 2.000_001]).unwrap(), 1.0e-5));
        assert!(!finite.all_close(&broken, 1.0e-5));
    }
}
