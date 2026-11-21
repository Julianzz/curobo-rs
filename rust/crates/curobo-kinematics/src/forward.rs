// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-sample link transforms, Jacobian columns, and sphere placement.
//!
//! Everything here follows the fused CUDA kernel: a joint is a rotation or a
//! translation about a cardinal axis in the joint frame, a link composes the
//! joint motion to the right of its fixed transform, and a Jacobian column sums
//! over the links that the joint drives and that the tool frame hangs from.

use curobo_core::{Mat3, MathError, Se3, Vec3};
use curobo_model::{CuroboJointType, LinkNode};
use curobo_types::TypeError;

/// Joint behaviour of one link, precomputed from the model.
#[derive(Clone, Debug)]
pub(crate) struct LinkSpec {
    /// Parent link index, `None` for the base link.
    pub(crate) parent: Option<usize>,
    /// Active joint index driving this link, `None` for a fixed link.
    pub(crate) joint: Option<usize>,
    /// Axis index `0..3` of the joint motion in the joint frame.
    pub(crate) axis: usize,
    /// Whether the joint translates instead of rotating.
    pub(crate) prismatic: bool,
    /// Multiplier of the generalized coordinate.
    pub(crate) multiplier: f32,
    /// Offset of the generalized coordinate.
    pub(crate) offset: f32,
    /// Parent-to-link transform at zero generalized coordinate.
    pub(crate) transform: Se3,
}

impl LinkSpec {
    /// Read the joint behaviour of a model link.
    pub(crate) fn new(link: &LinkNode) -> Self {
        let (axis, prismatic) = axis_and_kind(link.joint_type);
        Self {
            parent: link.parent,
            joint: link.joint,
            axis,
            prismatic,
            multiplier: link.joint_offset[0],
            offset: link.joint_offset[1],
            transform: link.transform,
        }
    }
}

/// Axis index and whether the motion is a translation for a joint type.
fn axis_and_kind(kind: CuroboJointType) -> (usize, bool) {
    use CuroboJointType::{
        Fixed, XPrism, XPrismNeg, XRot, XRotNeg, YPrism, YPrismNeg, YRot, YRotNeg, ZPrism,
        ZPrismNeg, ZRot, ZRotNeg,
    };
    match kind {
        XPrism | XPrismNeg => (0, true),
        YPrism | YPrismNeg => (1, true),
        ZPrism | ZPrismNeg => (2, true),
        XRot | XRotNeg => (0, false),
        YRot | YRotNeg => (1, false),
        ZRot | ZRotNeg => (2, false),
        Fixed => (0, false),
    }
}

/// Unit vector of a cardinal axis index.
fn unit_axis(axis: usize) -> Vec3 {
    match axis {
        0 => Vec3::X,
        1 => Vec3::Y,
        _ => Vec3::Z,
    }
}

/// Rotation of `angle` about a cardinal axis index.
///
/// # Errors
///
/// Returns [`MathError::NonFinite`] when `angle` is not finite, which can only
/// happen for a generalized coordinate that overflowed `f32` after scaling.
fn axis_rotation(axis: usize, angle: f32) -> Result<Mat3, MathError> {
    let (sine, cosine) = angle.sin_cos();
    let rows = match axis {
        0 => [[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]],
        1 => [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        _ => [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
    };
    Mat3::new(rows)
}

/// Joint motion of one link at generalized coordinate `value`.
///
/// # Errors
///
/// Returns [`MathError`] for a coordinate that is not finite, or one whose sine
/// or cosine overflowed, so an unusable input is a typed error.
fn joint_motion(spec: &LinkSpec, value: f32) -> Result<Se3, MathError> {
    if spec.prismatic {
        return Se3::new(Mat3::IDENTITY, unit_axis(spec.axis) * value);
    }
    Se3::new(axis_rotation(spec.axis, value)?, Vec3::ZERO)
}

/// Parent-to-link transform of one link at its effective coordinate.
///
/// The local transform is the fixed transform composed with the joint motion to
/// its right, the composition the CUDA kernel evaluates inline.
///
/// # Errors
///
/// Returns [`TypeError::Math`] for a coordinate that is not finite.
pub(crate) fn local_transform(spec: &LinkSpec, value: f32) -> Result<Se3, TypeError> {
    Ok(match spec.joint {
        Some(_) => spec.transform.compose(joint_motion(spec, value)?),
        None => spec.transform,
    })
}

/// Cumulative link transforms in tree order for one joint configuration.
///
/// `position` is the `[dof]` slice of one sample; `out` is cleared and filled
/// with `[links]` base-frame transforms.
///
/// # Errors
///
/// Returns [`TypeError::Math`] for a scaled coordinate that is not finite.
pub(crate) fn link_transforms(
    specs: &[LinkSpec],
    position: &[f32],
    out: &mut Vec<Se3>,
) -> Result<(), TypeError> {
    out.clear();
    for spec in specs {
        let local = match spec.joint {
            Some(joint) => local_transform(spec, spec.multiplier * position[joint] + spec.offset)?,
            None => spec.transform,
        };
        let world = match spec.parent {
            Some(parent) => out[parent].compose(local),
            None => local,
        };
        out.push(world);
    }
    Ok(())
}

/// Geometric Jacobian column of a tool position for one active joint.
///
/// The column is `[linear_x, linear_y, linear_z, angular_x, angular_y,
/// angular_z]` in the base frame. `contributors` holds the links that both the
/// joint drives and the tool frame hangs from, so a joint on a diverging branch
/// contributes nothing; a contributor with a multiplier other than one adds its
/// scaled share, which is how a mimic link is counted.
pub(crate) fn jacobian_column(
    specs: &[LinkSpec],
    transforms: &[Se3],
    contributors: &[usize],
    tool_position: Vec3,
) -> [f32; 6] {
    let mut column = [0.0f32; 6];
    for &link in contributors {
        let spec = &specs[link];
        let transform = transforms[link];
        let axis = transform.rotation().column(spec.axis) * spec.multiplier;
        if spec.prismatic {
            let linear = axis.to_array();
            for row in 0..3 {
                column[row] += linear[row];
            }
        } else {
            let linear = axis.cross(tool_position - transform.translation());
            let linear = linear.to_array();
            let angular = axis.to_array();
            for row in 0..3 {
                column[row] += linear[row];
                column[row + 3] += angular[row];
            }
        }
    }
    column
}
