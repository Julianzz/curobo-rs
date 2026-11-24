// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parser for USDA text emitted by [`crate::usda::UsdWriter`].

use std::path::PathBuf;

use crate::{
    builder::ViewerSceneBuilder,
    error::ViewerError,
    scene::{ViewerPose, ViewerScene},
};

/// Parse USDA text back into viewer scene data.
pub fn parse_usda(text: &str) -> Result<ViewerScene, ViewerError> {
    let mut stack: Vec<Context> = Vec::new();
    let mut builder: Option<ViewerSceneBuilder> = None;
    for (index, raw) in text.lines().enumerate() {
        let line_no = index + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("def ") {
            stack.push(parse_prim(rest, line_no)?);
            continue;
        }
        if trimmed == "}" {
            let context = stack
                .pop()
                .ok_or_else(|| ViewerError::parse(line_no, "unmatched closing brace"))?;
            finish_prim(context, line_no, &mut builder)?;
            continue;
        }
        if let Some(context) = stack.last_mut() {
            parse_attribute(context, trimmed, line_no)?;
        }
    }
    if !stack.is_empty() {
        return Err(ViewerError::parse(
            text.lines().count().saturating_add(1),
            "unclosed prim",
        ));
    }
    Ok(builder
        .ok_or_else(|| ViewerError::parse(1, "missing robot prim"))?
        .build())
}

#[derive(Default)]
struct Context {
    name: String,
    kind: Option<String>,
    robot_name: Option<String>,
    trajectory: Option<String>,
    time_s: Option<f32>,
    radius: Option<f32>,
    dims: Option<[f32; 3]>,
    mesh_path: Option<PathBuf>,
    position: Option<[f32; 3]>,
    quaternion: Option<[f32; 4]>,
}

impl Context {
    fn pose(&self) -> Result<ViewerPose, ViewerError> {
        ViewerPose::new(
            self.position
                .ok_or_else(|| ViewerError::invalid("usda.translate", "missing"))?,
            self.quaternion
                .ok_or_else(|| ViewerError::invalid("usda.orient", "missing"))?,
        )
    }
}

fn parse_prim(rest: &str, line_no: usize) -> Result<Context, ViewerError> {
    let body = rest
        .strip_suffix('{')
        .ok_or_else(|| ViewerError::parse(line_no, "prim is missing an opening brace"))?
        .trim();
    let start = body
        .find('"')
        .ok_or_else(|| ViewerError::parse(line_no, "prim is missing a quoted name"))?;
    let end = body
        .rfind('"')
        .ok_or_else(|| ViewerError::parse(line_no, "prim is missing a quoted name"))?;
    if start + 1 >= end || body[..start].trim().is_empty() {
        return Err(ViewerError::parse(line_no, "invalid prim declaration"));
    }
    Ok(Context {
        name: body[start + 1..end].to_owned(),
        ..Context::default()
    })
}

fn parse_attribute(
    context: &mut Context,
    trimmed: &str,
    line_no: usize,
) -> Result<(), ViewerError> {
    if let Some(value) = trimmed.strip_prefix("custom string curobo:kind = ") {
        context.kind = Some(parse_quoted(value, line_no)?);
    } else if let Some(value) = trimmed.strip_prefix("custom string curobo:name = ") {
        context.robot_name = Some(parse_quoted(value, line_no)?);
    } else if let Some(value) = trimmed.strip_prefix("custom string curobo:trajectory = ") {
        context.trajectory = Some(parse_quoted(value, line_no)?);
    } else if let Some(value) = trimmed.strip_prefix("custom float curobo:time = ") {
        context.time_s = Some(parse_f32(value, line_no)?);
    } else if let Some(value) = trimmed.strip_prefix("float radius = ") {
        context.radius = Some(parse_f32(value, line_no)?);
    } else if let Some(value) = trimmed.strip_prefix("double3 size = ") {
        context.dims = Some(parse_vec3(value, line_no)?);
    } else if let Some(value) = trimmed.strip_prefix("double3 xformOp:translate = ") {
        context.position = Some(parse_vec3(value, line_no)?);
    } else if let Some(value) = trimmed.strip_prefix("quatf xformOp:orient = ") {
        context.quaternion = Some(parse_vec4(value, line_no)?);
    } else if let Some(value) = trimmed.strip_prefix("asset inputs:file = ") {
        let value = value.trim();
        if value.len() < 2 || !value.starts_with('@') || !value.ends_with('@') {
            return Err(ViewerError::parse(line_no, "invalid asset path"));
        }
        context.mesh_path = Some(PathBuf::from(&value[1..value.len() - 1]));
    }
    Ok(())
}

fn finish_prim(
    context: Context,
    line_no: usize,
    builder: &mut Option<ViewerSceneBuilder>,
) -> Result<(), ViewerError> {
    let Some(kind) = context.kind.as_deref() else {
        return Ok(());
    };
    match kind {
        "robot" => {
            if builder.is_some() {
                return Err(ViewerError::parse(line_no, "duplicate robot prim"));
            }
            let name = require(context.robot_name, "curobo:name", line_no)?;
            *builder = Some(ViewerScene::builder(name)?);
        }
        "robot_link" => {
            let pose = context.pose()?;
            let path = require(context.mesh_path, "asset inputs:file", line_no)?;
            let current = take_builder(line_no, builder)?;
            *builder = Some(current.link(context.name, path, pose)?);
        }
        "sphere" => {
            let pose = context.pose()?;
            let radius = require(context.radius, "radius", line_no)?;
            let current = take_builder(line_no, builder)?;
            *builder = Some(current.sphere(context.name, radius, pose)?);
        }
        "trajectory_frame" => {
            let pose = context.pose()?;
            let trajectory = require(context.trajectory, "curobo:trajectory", line_no)?;
            let time_s = require(context.time_s, "curobo:time", line_no)?;
            let current = take_builder(line_no, builder)?;
            *builder = Some(current.trajectory_frame(trajectory, time_s, pose)?);
        }
        "scene_cuboid" => {
            let pose = context.pose()?;
            let dims = require(context.dims, "size", line_no)?;
            let current = take_builder(line_no, builder)?;
            *builder = Some(current.cuboid(context.name, dims, pose)?);
        }
        "scene_sphere" => {
            let pose = context.pose()?;
            let radius = require(context.radius, "radius", line_no)?;
            let current = take_builder(line_no, builder)?;
            *builder = Some(current.scene_sphere(context.name, radius, pose)?);
        }
        "scene_mesh" => {
            let pose = context.pose()?;
            let path = require(context.mesh_path, "asset inputs:file", line_no)?;
            let current = take_builder(line_no, builder)?;
            *builder = Some(current.scene_mesh(context.name, path, pose)?);
        }
        other => {
            return Err(ViewerError::parse(
                line_no,
                format!("unknown kind: {other}"),
            ));
        }
    }
    Ok(())
}

fn take_builder(
    line_no: usize,
    builder: &mut Option<ViewerSceneBuilder>,
) -> Result<ViewerSceneBuilder, ViewerError> {
    builder
        .take()
        .ok_or_else(|| ViewerError::parse(line_no, "prim appears before the robot prim"))
}

fn require<T>(value: Option<T>, field: &str, line_no: usize) -> Result<T, ViewerError> {
    value.ok_or_else(|| ViewerError::parse(line_no, format!("missing {field}")))
}

fn parse_quoted(value: &str, line_no: usize) -> Result<String, ViewerError> {
    let value = value.trim();
    if value.len() < 2 || !value.starts_with('"') || !value.ends_with('"') {
        return Err(ViewerError::parse(line_no, "expected a quoted string"));
    }
    Ok(value[1..value.len() - 1].to_owned())
}

fn parse_f32(value: &str, line_no: usize) -> Result<f32, ViewerError> {
    let value: f32 = value
        .trim()
        .parse()
        .map_err(|_| ViewerError::parse(line_no, "expected a float32"))?;
    if !value.is_finite() {
        return Err(ViewerError::parse(line_no, "float must be finite"));
    }
    Ok(value)
}

fn parse_vec3(value: &str, line_no: usize) -> Result<[f32; 3], ViewerError> {
    let parts = parse_tuple(value, 3, line_no)?;
    Ok([
        parse_f32(parts[0], line_no)?,
        parse_f32(parts[1], line_no)?,
        parse_f32(parts[2], line_no)?,
    ])
}

fn parse_vec4(value: &str, line_no: usize) -> Result<[f32; 4], ViewerError> {
    let parts = parse_tuple(value, 4, line_no)?;
    Ok([
        parse_f32(parts[0], line_no)?,
        parse_f32(parts[1], line_no)?,
        parse_f32(parts[2], line_no)?,
        parse_f32(parts[3], line_no)?,
    ])
}

fn parse_tuple(value: &str, expected: usize, line_no: usize) -> Result<Vec<&str>, ViewerError> {
    let value = value.trim();
    if !value.starts_with('(') || !value.ends_with(')') {
        return Err(ViewerError::parse(
            line_no,
            "expected a parenthesized tuple",
        ));
    }
    let parts: Vec<&str> = value[1..value.len() - 1]
        .split(',')
        .map(str::trim)
        .collect();
    if parts.len() != expected {
        return Err(ViewerError::parse(line_no, "unexpected tuple length"));
    }
    Ok(parts)
}
