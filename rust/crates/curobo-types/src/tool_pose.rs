// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Batched tool poses and goal tool poses.

use crate::error::{NameError, ShapeError, TypeError};
use crate::pose::Pose;
use crate::tensor::{Tensor, require_last_dimension, require_nonzero_dims};

/// Forward-kinematics output for a batch of tool frames.
///
/// `position` is `[B, H, L, 3]` and `quaternion` is `[B, H, L, 4]` in `wxyz`
/// order, where `L` is the number of tool frames named in link order.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolPose {
    tool_frames: Vec<String>,
    position: Tensor,
    quaternion: Tensor,
}

impl ToolPose {
    /// Build a tool-pose batch.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] unless both tensors are 4D with trailing
    /// `3`/`4`, the same `[B, H, L]` prefix, and no zero dimension, and a
    /// [`NameError`] unless the frames uniquely name the `L` dimension.
    pub fn new(
        tool_frames: Vec<String>,
        position: Tensor,
        quaternion: Tensor,
    ) -> Result<Self, TypeError> {
        if position.rank() != 4 {
            return Err(ShapeError::Rank {
                what: "tool_pose.position",
                expected: 4,
                got: position.shape().to_vec(),
            }
            .into());
        }
        if quaternion.rank() != 4 {
            return Err(ShapeError::Rank {
                what: "tool_pose.quaternion",
                expected: 4,
                got: quaternion.shape().to_vec(),
            }
            .into());
        }
        require_last_dimension(&position, "tool_pose.position", 3)?;
        require_last_dimension(&quaternion, "tool_pose.quaternion", 4)?;
        validate_frames(&tool_frames, position.shape()[2])?;
        require_nonzero_dims(&position, "tool_pose.position")?;
        require_nonzero_dims(&quaternion, "tool_pose.quaternion")?;
        if position.shape()[..3] != quaternion.shape()[..3] {
            return Err(ShapeError::Mismatch {
                what: "tool_pose batch shape",
                expected: position.shape()[..3].to_vec(),
                got: quaternion.shape()[..3].to_vec(),
            }
            .into());
        }
        Ok(Self {
            tool_frames,
            position,
            quaternion,
        })
    }

    /// Tool frame names in link-dimension order.
    pub fn tool_frames(&self) -> &[String] {
        &self.tool_frames
    }

    /// Position tensor `[B, H, L, 3]`.
    pub fn position(&self) -> &Tensor {
        &self.position
    }

    /// Mutable position tensor `[B, H, L, 3]`.
    pub fn position_mut(&mut self) -> &mut Tensor {
        &mut self.position
    }

    /// Quaternion tensor `[B, H, L, 4]` in `wxyz` order.
    pub fn quaternion(&self) -> &Tensor {
        &self.quaternion
    }

    /// Mutable quaternion tensor `[B, H, L, 4]` in `wxyz` order.
    pub fn quaternion_mut(&mut self) -> &mut Tensor {
        &mut self.quaternion
    }

    /// Mutable position and quaternion buffers of one tool-pose batch.
    pub fn data_mut(&mut self) -> (&mut [f32], &mut [f32]) {
        (self.position.data_mut(), self.quaternion.data_mut())
    }

    /// `[B, H, L]` shape prefix.
    pub fn shape(&self) -> &[usize] {
        &self.position.shape()[..3]
    }

    /// Batch size `B`.
    pub fn batch_size(&self) -> usize {
        self.position.shape()[0]
    }

    /// Horizon length `H`.
    pub fn horizon(&self) -> usize {
        self.position.shape()[1]
    }

    /// Number of tool frames `L`.
    pub fn num_links(&self) -> usize {
        self.position.shape()[2]
    }

    /// One link posed across the batch, flattened to `[B*H, 3/4]`.
    ///
    /// # Errors
    ///
    /// Returns [`NameError::UnknownToolFrame`] when the link is not present.
    pub fn get_link_pose(&self, link_name: &str) -> Result<Pose, TypeError> {
        let link = self.link_index(link_name)?;
        let (batch, horizon, links) = (
            self.position.shape()[0],
            self.position.shape()[1],
            self.position.shape()[2],
        );
        let rows = batch * horizon;
        let mut position = Vec::with_capacity(rows * 3);
        let mut quaternion = Vec::with_capacity(rows * 4);
        for row in 0..rows {
            let cell = row * links + link;
            position.extend_from_slice(&self.position.data()[cell * 3..cell * 3 + 3]);
            quaternion.extend_from_slice(&self.quaternion.data()[cell * 4..cell * 4 + 4]);
        }
        Pose::new(
            Tensor::new(&[rows, 3], position)?,
            Tensor::new(&[rows, 4], quaternion)?,
        )
    }

    /// Return a copy with the links in `ordered_tool_frames`.
    ///
    /// The request may select a subset, but every name must exist and appear
    /// once.
    ///
    /// # Errors
    ///
    /// Returns [`NameError`] for an unknown, empty, or repeated frame.
    pub fn reorder_links(&self, ordered_tool_frames: &[String]) -> Result<Self, TypeError> {
        let mut indices = Vec::with_capacity(ordered_tool_frames.len());
        for (position, name) in ordered_tool_frames.iter().enumerate() {
            if name.is_empty() {
                return Err(NameError::EmptyToolFrame { index: position }.into());
            }
            if indices
                .iter()
                .any(|&index| self.tool_frames[index] == *name)
            {
                return Err(NameError::DuplicateToolFrame { name: name.clone() }.into());
            }
            let index = self
                .tool_frames
                .iter()
                .position(|candidate| candidate == name)
                .ok_or_else(|| NameError::UnknownToolFrame { name: name.clone() })?;
            indices.push(index);
        }
        Self::new(
            ordered_tool_frames.to_vec(),
            self.position.gather(2, &indices)?,
            self.quaternion.gather(2, &indices)?,
        )
    }

    /// Broadcast the batch dimension to `batch`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Mismatch`] unless the current batch is `1` or
    /// already `batch`.
    pub fn broadcast_batch(&self, batch: usize) -> Result<Self, TypeError> {
        let (current, horizon, links) = (
            self.position.shape()[0],
            self.position.shape()[1],
            self.position.shape()[2],
        );
        if current != batch && current != 1 {
            return Err(ShapeError::Mismatch {
                what: "tool_pose batch",
                expected: vec![batch],
                got: vec![current],
            }
            .into());
        }
        Self::new(
            self.tool_frames.clone(),
            self.position.broadcast_to(&[batch, horizon, links, 3])?,
            self.quaternion.broadcast_to(&[batch, horizon, links, 4])?,
        )
    }

    /// Convert to a goal with a single goal set per link, `[B, H, L, 1, 3/4]`.
    ///
    /// # Errors
    ///
    /// Returns the [`GoalToolPose::new`] errors, which cannot occur for a
    /// validated tool pose.
    pub fn as_goal(&self) -> Result<GoalToolPose, TypeError> {
        let (batch, horizon, links) = (
            self.position.shape()[0],
            self.position.shape()[1],
            self.position.shape()[2],
        );
        GoalToolPose::new(
            self.tool_frames.clone(),
            Tensor::new(
                &[batch, horizon, links, 1, 3],
                self.position.data().to_vec(),
            )?,
            Tensor::new(
                &[batch, horizon, links, 1, 4],
                self.quaternion.data().to_vec(),
            )?,
        )
    }

    fn link_index(&self, link_name: &str) -> Result<usize, NameError> {
        self.tool_frames
            .iter()
            .position(|candidate| candidate == link_name)
            .ok_or_else(|| NameError::UnknownToolFrame {
                name: link_name.to_owned(),
            })
    }
}

/// Goal-side tool poses: a tool pose with an extra goal-set dimension.
///
/// `position` is `[B, H, L, G, 3]` and `quaternion` is `[B, H, L, G, 4]`.
/// `H` is `1` for a static goal and greater than `1` for per-step targets.
#[derive(Clone, Debug, PartialEq)]
pub struct GoalToolPose {
    tool_frames: Vec<String>,
    position: Tensor,
    quaternion: Tensor,
}

impl GoalToolPose {
    /// Build a goal tool-pose batch.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] unless both tensors are 5D with trailing
    /// `3`/`4`, the same `[B, H, L, G]` prefix, and no zero dimension, and a
    /// [`NameError`] unless the frames uniquely name the `L` dimension.
    pub fn new(
        tool_frames: Vec<String>,
        position: Tensor,
        quaternion: Tensor,
    ) -> Result<Self, TypeError> {
        if position.rank() != 5 {
            return Err(ShapeError::Rank {
                what: "goal_tool_pose.position",
                expected: 5,
                got: position.shape().to_vec(),
            }
            .into());
        }
        if quaternion.rank() != 5 {
            return Err(ShapeError::Rank {
                what: "goal_tool_pose.quaternion",
                expected: 5,
                got: quaternion.shape().to_vec(),
            }
            .into());
        }
        require_last_dimension(&position, "goal_tool_pose.position", 3)?;
        require_last_dimension(&quaternion, "goal_tool_pose.quaternion", 4)?;
        validate_frames(&tool_frames, position.shape()[2])?;
        require_nonzero_dims(&position, "goal_tool_pose.position")?;
        require_nonzero_dims(&quaternion, "goal_tool_pose.quaternion")?;
        if position.shape()[..4] != quaternion.shape()[..4] {
            return Err(ShapeError::Mismatch {
                what: "goal_tool_pose batch shape",
                expected: position.shape()[..4].to_vec(),
                got: quaternion.shape()[..4].to_vec(),
            }
            .into());
        }
        Ok(Self {
            tool_frames,
            position,
            quaternion,
        })
    }

    /// Build a goal from per-link poses with `batch * num_goalset` rows each.
    ///
    /// The slice order becomes the link order and the horizon is `1`, matching
    /// `GoalToolPose.from_poses`.
    ///
    /// # Errors
    ///
    /// Returns a [`ShapeError`] unless every pose is a rank-2 batch with the
    /// same row count divisible by `num_goalset`, a [`NameError`] for an empty,
    /// repeated, or missing frame name, and [`TypeError::Value`] for a zero
    /// goal-set count.
    pub fn from_poses(poses: &[(String, Pose)], num_goalset: usize) -> Result<Self, TypeError> {
        if num_goalset == 0 {
            return Err(TypeError::value("num_goalset", "must be at least 1"));
        }
        if poses.is_empty() {
            return Err(NameError::NoToolFrames.into());
        }
        let frames: Vec<String> = poses.iter().map(|(name, _)| name.clone()).collect();
        validate_frames(&frames, frames.len())?;
        let rows = poses[0].1.rows();
        for (name, pose) in poses {
            if pose.position().rank() != 2 {
                return Err(ShapeError::Rank {
                    what: "goal pose position",
                    expected: 2,
                    got: pose.position().shape().to_vec(),
                }
                .into());
            }
            if pose.rows() != rows {
                return Err(ShapeError::Mismatch {
                    what: "goal pose rows",
                    expected: vec![rows],
                    got: vec![pose.rows()],
                }
                .into());
            }
            if name.is_empty() {
                return Err(NameError::EmptyToolFrame { index: 0 }.into());
            }
        }
        if !rows.is_multiple_of(num_goalset) {
            return Err(TypeError::value(
                "num_goalset",
                format!("{rows} pose rows are not divisible by {num_goalset} goal sets"),
            ));
        }
        let batch = rows / num_goalset;
        let links = poses.len();
        let mut position = Vec::with_capacity(rows * links * 3);
        let mut quaternion = Vec::with_capacity(rows * links * 4);
        for batch_index in 0..batch {
            for (_, pose) in poses {
                for goal_index in 0..num_goalset {
                    let row = batch_index * num_goalset + goal_index;
                    position.extend_from_slice(&pose.position().data()[row * 3..row * 3 + 3]);
                    quaternion.extend_from_slice(&pose.quaternion().data()[row * 4..row * 4 + 4]);
                }
            }
        }
        Self::new(
            frames,
            Tensor::new(&[batch, 1, links, num_goalset, 3], position)?,
            Tensor::new(&[batch, 1, links, num_goalset, 4], quaternion)?,
        )
    }

    /// Tool frame names in link-dimension order.
    pub fn tool_frames(&self) -> &[String] {
        &self.tool_frames
    }

    /// Position tensor `[B, H, L, G, 3]`.
    pub fn position(&self) -> &Tensor {
        &self.position
    }

    /// Quaternion tensor `[B, H, L, G, 4]` in `wxyz` order.
    pub fn quaternion(&self) -> &Tensor {
        &self.quaternion
    }

    /// `[B, H, L, G]` shape prefix.
    pub fn shape(&self) -> &[usize] {
        &self.position.shape()[..4]
    }

    /// Batch size `B`.
    pub fn batch_size(&self) -> usize {
        self.position.shape()[0]
    }

    /// Horizon length `H`.
    pub fn horizon(&self) -> usize {
        self.position.shape()[1]
    }

    /// Number of tool frames `L`.
    pub fn num_links(&self) -> usize {
        self.position.shape()[2]
    }

    /// Number of goal sets `G`.
    pub fn num_goalset(&self) -> usize {
        self.position.shape()[3]
    }

    /// One link posed across the batch, flattened to `[B*H*G, 3/4]`.
    ///
    /// # Errors
    ///
    /// Returns [`NameError::UnknownToolFrame`] when the link is not present.
    pub fn get_link_pose(&self, link_name: &str) -> Result<Pose, TypeError> {
        let link = self
            .tool_frames
            .iter()
            .position(|candidate| candidate == link_name)
            .ok_or_else(|| NameError::UnknownToolFrame {
                name: link_name.to_owned(),
            })?;
        let (batch, horizon, links, goalset) = (
            self.position.shape()[0],
            self.position.shape()[1],
            self.position.shape()[2],
            self.position.shape()[3],
        );
        let rows = batch * horizon * goalset;
        let mut position = Vec::with_capacity(rows * 3);
        let mut quaternion = Vec::with_capacity(rows * 4);
        for batch_index in 0..batch {
            for horizon_index in 0..horizon {
                for goal_index in 0..goalset {
                    let cell = ((batch_index * horizon + horizon_index) * links + link) * goalset
                        + goal_index;
                    position.extend_from_slice(&self.position.data()[cell * 3..cell * 3 + 3]);
                    quaternion.extend_from_slice(&self.quaternion.data()[cell * 4..cell * 4 + 4]);
                }
            }
        }
        Pose::new(
            Tensor::new(&[rows, 3], position)?,
            Tensor::new(&[rows, 4], quaternion)?,
        )
    }

    /// Return a copy with the links in `ordered_tool_frames`.
    ///
    /// # Errors
    ///
    /// Returns [`NameError`] for an unknown, empty, or repeated frame.
    pub fn reorder_links(&self, ordered_tool_frames: &[String]) -> Result<Self, TypeError> {
        let mut indices = Vec::with_capacity(ordered_tool_frames.len());
        for (position, name) in ordered_tool_frames.iter().enumerate() {
            if name.is_empty() {
                return Err(NameError::EmptyToolFrame { index: position }.into());
            }
            if indices
                .iter()
                .any(|&index| self.tool_frames[index] == *name)
            {
                return Err(NameError::DuplicateToolFrame { name: name.clone() }.into());
            }
            let index = self
                .tool_frames
                .iter()
                .position(|candidate| candidate == name)
                .ok_or_else(|| NameError::UnknownToolFrame { name: name.clone() })?;
            indices.push(index);
        }
        Self::new(
            ordered_tool_frames.to_vec(),
            self.position.gather(2, &indices)?,
            self.quaternion.gather(2, &indices)?,
        )
    }

    /// Broadcast the batch dimension to `batch`.
    ///
    /// # Errors
    ///
    /// Returns [`ShapeError::Mismatch`] unless the current batch is `1` or
    /// already `batch`.
    pub fn broadcast_batch(&self, batch: usize) -> Result<Self, TypeError> {
        let (current, horizon, links, goalset) = (
            self.position.shape()[0],
            self.position.shape()[1],
            self.position.shape()[2],
            self.position.shape()[3],
        );
        if current != batch && current != 1 {
            return Err(ShapeError::Mismatch {
                what: "goal_tool_pose batch",
                expected: vec![batch],
                got: vec![current],
            }
            .into());
        }
        Self::new(
            self.tool_frames.clone(),
            self.position
                .broadcast_to(&[batch, horizon, links, goalset, 3])?,
            self.quaternion
                .broadcast_to(&[batch, horizon, links, goalset, 4])?,
        )
    }
}

fn validate_frames(frames: &[String], links: usize) -> Result<(), NameError> {
    if frames.is_empty() {
        return Err(NameError::NoToolFrames);
    }
    if frames.len() != links {
        return Err(NameError::ToolFrameCount {
            frames: frames.len(),
            links,
        });
    }
    for (index, name) in frames.iter().enumerate() {
        if name.is_empty() {
            return Err(NameError::EmptyToolFrame { index });
        }
        if frames[..index].contains(name) {
            return Err(NameError::DuplicateToolFrame { name: name.clone() });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn tool_pose() -> ToolPose {
        ToolPose::new(
            frames(&["link_a", "link_b"]),
            Tensor::new(
                &[2, 1, 2, 3],
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
            )
            .unwrap(),
            Tensor::new(
                &[2, 1, 2, 4],
                vec![
                    1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.6, 0.8, 0.0, 0.0, 0.5, -0.5, 0.5,
                    -0.5,
                ],
            )
            .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn link_names_must_cover_the_link_dimension() {
        assert!(matches!(
            ToolPose::new(
                frames(&["link_a"]),
                Tensor::zeros(&[1, 1, 2, 3]).unwrap(),
                Tensor::zeros(&[1, 1, 2, 4]).unwrap(),
            ),
            Err(TypeError::Name(NameError::ToolFrameCount {
                frames: 1,
                links: 2
            }))
        ));
        assert!(matches!(
            GoalToolPose::new(
                frames(&["link_a", "link_a"]),
                Tensor::zeros(&[1, 1, 2, 1, 3]).unwrap(),
                Tensor::zeros(&[1, 1, 2, 1, 4]).unwrap(),
            ),
            Err(TypeError::Name(NameError::DuplicateToolFrame { .. }))
        ));
        assert!(matches!(
            ToolPose::new(
                Vec::new(),
                Tensor::zeros(&[1, 1, 0, 3]).unwrap(),
                Tensor::zeros(&[1, 1, 0, 4]).unwrap(),
            ),
            Err(TypeError::Name(NameError::NoToolFrames))
        ));
    }

    #[test]
    fn tool_pose_requires_rank_four() {
        assert!(matches!(
            ToolPose::new(
                frames(&["link_a"]),
                Tensor::zeros(&[1, 1, 3]).unwrap(),
                Tensor::zeros(&[1, 1, 4]).unwrap(),
            ),
            Err(TypeError::Shape(ShapeError::Rank {
                what: "tool_pose.position",
                expected: 4,
                ..
            }))
        ));
        assert!(matches!(
            GoalToolPose::new(
                frames(&["link_a"]),
                Tensor::zeros(&[1, 1, 1, 3]).unwrap(),
                Tensor::zeros(&[1, 1, 1, 4]).unwrap(),
            ),
            Err(TypeError::Shape(ShapeError::Rank {
                what: "goal_tool_pose.position",
                expected: 5,
                ..
            }))
        ));
    }

    #[test]
    fn link_pose_extracts_batch_order() {
        let pose = tool_pose().get_link_pose("link_b").unwrap();
        assert_eq!(pose.rows(), 2);
        assert_eq!(pose.position().data(), [3.0, 4.0, 5.0, 9.0, 10.0, 11.0]);
        assert_eq!(
            pose.quaternion().data(),
            [0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, -0.5]
        );
        assert!(matches!(
            tool_pose().get_link_pose("missing"),
            Err(TypeError::Name(NameError::UnknownToolFrame { .. }))
        ));
    }

    #[test]
    fn reorder_links_moves_the_link_axis() {
        let order = frames(&["link_b", "link_a"]);
        let reordered = tool_pose().reorder_links(&order).unwrap();
        assert_eq!(reordered.tool_frames(), ["link_b", "link_a"]);
        assert_eq!(
            reordered.position().data(),
            [3.0, 4.0, 5.0, 0.0, 1.0, 2.0, 9.0, 10.0, 11.0, 6.0, 7.0, 8.0]
        );
        assert!(matches!(
            tool_pose().reorder_links(&frames(&["link_c"])),
            Err(TypeError::Name(NameError::UnknownToolFrame { .. }))
        ));
        let subset = tool_pose().reorder_links(&frames(&["link_b"])).unwrap();
        assert_eq!(subset.shape(), [2, 1, 1]);
    }

    #[test]
    fn as_goal_inserts_one_goal_set() {
        let goal = tool_pose().as_goal().unwrap();
        assert_eq!(goal.shape(), [2, 1, 2, 1]);
        assert_eq!(goal.position().data(), tool_pose().position().data());
        assert_eq!(goal.num_goalset(), 1);
    }

    #[test]
    fn broadcast_batch_repeats_a_single_batch() {
        let single = ToolPose::new(
            frames(&["link_a", "link_b"]),
            Tensor::new(&[1, 1, 2, 3], (0..6).map(|index| index as f32).collect()).unwrap(),
            Tensor::new(&[1, 1, 2, 4], vec![1.0; 8]).unwrap(),
        )
        .unwrap();
        let broadcast = single.broadcast_batch(4).unwrap();
        assert_eq!(broadcast.shape(), [4, 1, 2]);
        assert_eq!(&broadcast.position().data()[..6], single.position().data());
        assert!(matches!(
            tool_pose().broadcast_batch(4),
            Err(TypeError::Shape(ShapeError::Mismatch {
                what: "tool_pose batch",
                ..
            }))
        ));
    }

    #[test]
    fn from_poses_builds_goal_sets() {
        let pose_a = Pose::new(
            Tensor::new(&[2, 3], vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0]).unwrap(),
            Tensor::new(&[2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let pose_b = Pose::new(
            Tensor::new(&[2, 3], vec![3.0, 0.0, 0.0, 4.0, 0.0, 0.0]).unwrap(),
            Tensor::new(&[2, 4], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]).unwrap(),
        )
        .unwrap();
        let goal = GoalToolPose::from_poses(
            &[("a".to_owned(), pose_a.clone()), ("b".to_owned(), pose_b)],
            2,
        )
        .unwrap();
        assert_eq!(goal.tool_frames(), ["a", "b"]);
        assert_eq!(goal.shape(), [1, 1, 2, 2]);
        assert_eq!(
            goal.position().data(),
            [1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 0.0]
        );
        assert_eq!(
            goal.get_link_pose("b").unwrap().position().data(),
            [3.0, 0.0, 0.0, 4.0, 0.0, 0.0]
        );
        assert!(matches!(
            GoalToolPose::from_poses(&[("a".to_owned(), pose_a.clone())], 0),
            Err(TypeError::Value {
                what: "num_goalset",
                ..
            })
        ));
    }

    #[test]
    fn goal_link_extraction_and_broadcast_preserve_order() {
        let goal = GoalToolPose::new(
            frames(&["a"]),
            Tensor::new(
                &[1, 2, 1, 2, 3],
                (0..12).map(|index| index as f32).collect(),
            )
            .unwrap(),
            Tensor::new(&[1, 2, 1, 2, 4], vec![1.0; 16]).unwrap(),
        )
        .unwrap();
        assert_eq!(goal.get_link_pose("a").unwrap().rows(), 4);
        assert_eq!(
            goal.get_link_pose("a").unwrap().position().data(),
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        );
        let broadcast = goal.broadcast_batch(3).unwrap();
        assert_eq!(broadcast.shape(), [3, 2, 1, 2]);
        assert!(matches!(
            goal.reorder_links(&frames(&["a", "a"])),
            Err(TypeError::Name(NameError::DuplicateToolFrame { .. }))
        ));
    }
}
