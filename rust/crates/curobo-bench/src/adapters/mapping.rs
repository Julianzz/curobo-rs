// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Volumetric-mapping benchmark runtime.

use curobo_perception::{CameraObservation, EsdfConfig, Mapper, MapperConfig, StorageConfig};

use crate::{config::BenchmarkConfig, corpus::BenchProblem, error::BenchmarkError};

/// Reusable mapper, depth image, and camera observation.
pub struct MappingRuntime {
    mapper: Mapper,
    observation: CameraObservation,
    depth: Vec<f32>,
}

impl MappingRuntime {
    /// Builds the mapper and its reusable observation.
    pub fn new(config: &BenchmarkConfig) -> Result<Self, BenchmarkError> {
        let image = config.limits.mapper_image;
        let mut storage = StorageConfig::new([16, 16, 16]);
        storage.voxel_size = 0.1;
        storage.truncation_distance = 0.2;
        storage.block_size = 4;
        storage.max_blocks = 256;
        let mut mapper_config = MapperConfig::from_storage(storage);
        mapper_config.integrator.depth_min = 0.1;
        mapper_config.integrator.depth_max = 10.0;
        mapper_config.esdf = EsdfConfig::new([16, 16, 16]);
        mapper_config.mesh.surface_only = true;
        mapper_config.extraction_capacity = 4096;
        let mapper = Mapper::new(mapper_config)
            .map_err(|error| BenchmarkError::adapter("mapping", "setup", error))?;
        let center = f32::from(u16::try_from(image).map_err(|_| BenchmarkError::Corpus {
            reason: "mapper image edge exceeds the sensor intrinsic range".to_owned(),
        })?)
        .mul_add(0.5, -0.5);
        let intrinsics = [40.0, 0.0, center, 0.0, 40.0, center, 0.0, 0.0, 1.0];
        let depth = vec![1.5_f32; image.saturating_mul(image)];
        let observation = CameraObservation::new(
            &depth,
            image,
            image,
            intrinsics,
            [0.0, 0.0, -1.5, 1.0, 0.0, 0.0, 0.0],
            1.0,
        )
        .map_err(|error| BenchmarkError::adapter("mapping", "setup", error))?;
        Ok(Self {
            mapper,
            observation,
            depth,
        })
    }

    /// Integrates one deterministic depth frame.
    pub fn run(&mut self, problem: &BenchProblem) -> Result<(), BenchmarkError> {
        let Self {
            mapper,
            observation,
            depth,
        } = self;
        let value = match problem.seed % 5 {
            0 => 1.40_f32,
            1 => 1.45_f32,
            2 => 1.50_f32,
            3 => 1.55_f32,
            _ => 1.60_f32,
        };
        depth.fill(value);
        observation
            .update_depth(depth)
            .map_err(|error| BenchmarkError::adapter("mapping", &problem.id, error))?;
        let stats = mapper
            .integrate_camera(&observation.view())
            .map_err(|error| BenchmarkError::adapter("mapping", &problem.id, error))?;
        if stats.updated_voxels == 0 {
            return Err(BenchmarkError::Adapter {
                adapter: "mapping",
                problem: problem.id.clone(),
                reason: "the synthetic frame produced an empty map".to_owned(),
            });
        }
        Ok(())
    }
}
