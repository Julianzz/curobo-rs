// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for the block-sparse perception mapper and its voxel results.
//!
//! [`PerceptionMapper`] wraps one reusable [`curobo_perception::Mapper`] plus a
//! [`curobo_perception::TsdfRenderer`]: construction maps the T11 `MapperCfg`
//! fields into `MapperConfig`, integration accepts batched camera or LiDAR
//! frames, and extraction/rendering expose the Rust stages without duplicating
//! their math. Feature, instance, and RGB color channels are not carried by the
//! Rust perception storage; the Python facade reports those paths as explicitly
//! unsupported instead of fabricating results.

use curobo_perception::{
    CameraObservationView, EsdfConfig, IntegratorConfig, LidarRangeImage,
    MAX_MESH_REFINE_ITERATIONS, Mapper as CoreMapper, MapperConfig, MeshExtractionConfig,
    PointQuery, RenderConfig, StorageConfig, TsdfRenderer, VoxelQuery, depth_to_colormap,
    normals_to_colormap,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::error::{require_finite, value_error};

type MeshArrays<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<u8>>,
);
type VoxelArrays<'py> = (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<i32>>);
type PointArrays<'py> = (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<i32>>, i32);
type RenderArrays<'py> = (
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<u8>>,
);
type RenderPixels = (usize, Vec<f32>, Vec<f32>, Vec<u8>);

fn fixed3_f32(values: &[f32], context: &str) -> PyResult<[f32; 3]> {
    if values.len() != 3 {
        return Err(value_error(
            context,
            format!("expected 3 values, got {}", values.len()),
        ));
    }
    let result = [values[0], values[1], values[2]];
    require_finite(context, &result)?;
    Ok(result)
}

fn fixed3_u32(values: &[u32], context: &str) -> PyResult<[u32; 3]> {
    if values.len() != 3 {
        return Err(value_error(
            context,
            format!("expected 3 values, got {}", values.len()),
        ));
    }
    Ok([values[0], values[1], values[2]])
}

fn slice_shape_2d(
    array: &PyReadonlyArray2<'_, f32>,
    context: &str,
) -> PyResult<(usize, usize, Vec<f32>)> {
    let (rows, columns) = {
        let view = array.as_array();
        let shape = view.shape();
        (shape[0], shape[1])
    };
    let values = array
        .as_slice()
        .map_err(|_| value_error(context, "array must be contiguous"))?
        .to_vec();
    Ok((rows, columns, values))
}

fn flatten_rgb(rows: Vec<[u8; 3]>) -> Vec<u8> {
    let mut flat = Vec::with_capacity(rows.len() * 3);
    for color in rows {
        flat.extend_from_slice(&color);
    }
    flat
}

/// One reusable block-sparse mapper plus its TSDF renderer.
#[pyclass(module = "curobo_py._native")]
pub(crate) struct PerceptionMapper {
    mapper: CoreMapper,
    renderer: TsdfRenderer,
    render_config: RenderConfig,
}

#[pymethods]
impl PerceptionMapper {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        grid_shape: Vec<u32>,
        esdf_grid_shape: Vec<u32>,
        grid_center: Vec<f32>,
        voxel_size: f32,
        truncation_distance: f32,
        minimum_tsdf_weight: f32,
        block_size: u32,
        max_blocks: u32,
        hash_load_factor: f32,
        enable_static: bool,
        esdf_voxel_size: f32,
        depth_min: f32,
        depth_max: f32,
        max_visible_blocks: Option<u32>,
        lidar_linear_max_difference_vox: f32,
        lidar_nearest_max_distance_to_ray_vox: f32,
        time_decay: f32,
        frustum_decay: f32,
        extraction_capacity: usize,
    ) -> PyResult<Self> {
        let grid_shape = fixed3_u32(&grid_shape, "Mapper.grid_shape")?;
        let esdf_grid_shape = fixed3_u32(&esdf_grid_shape, "Mapper.esdf_grid_shape")?;
        let grid_center = fixed3_f32(&grid_center, "Mapper.grid_center")?;
        let storage = StorageConfig {
            grid_shape,
            grid_center,
            voxel_size,
            truncation_distance,
            minimum_tsdf_weight,
            block_size,
            max_blocks,
            hash_load_factor,
            enable_static,
        };
        let integrator = IntegratorConfig {
            depth_min,
            depth_max,
            max_visible_blocks,
            lidar_linear_interpolation_max_difference_vox: lidar_linear_max_difference_vox,
            lidar_nearest_max_distance_to_ray_vox,
        };
        let esdf = EsdfConfig {
            grid_shape: esdf_grid_shape,
            origin: grid_center,
            voxel_size: esdf_voxel_size,
            minimum_tsdf_weight,
            adjacent_skip_steps: 1.0,
            smoothing_iterations: 0,
        };
        let mesh = MeshExtractionConfig {
            level: 0.0,
            surface_only: false,
            minimum_tsdf_weight,
            refine_iterations: 0,
        };
        let config = MapperConfig {
            storage,
            integrator,
            esdf,
            mesh,
            time_decay,
            frustum_decay,
            extraction_capacity,
        };
        let mapper = CoreMapper::new(config).map_err(|error| value_error("Mapper", error))?;
        let render_config = RenderConfig {
            depth_minimum_distance: depth_min,
            depth_maximum_distance: depth_max,
            minimum_tsdf_weight,
        };
        let renderer =
            TsdfRenderer::new(render_config).map_err(|error| value_error("Mapper", error))?;
        Ok(Self {
            mapper,
            renderer,
            render_config,
        })
    }

    #[getter]
    fn integrated_frames(&self) -> u32 {
        self.mapper.integrated_frames()
    }

    /// Integrates one batched camera and/or LiDAR observation as one frame.
    #[allow(clippy::too_many_arguments)]
    fn integrate<'py>(
        &mut self,
        camera_depths: Option<PyReadonlyArray3<'py, f32>>,
        camera_intrinsics: Option<PyReadonlyArray2<'py, f32>>,
        camera_poses: Option<PyReadonlyArray2<'py, f32>>,
        depth_to_meter: f32,
        lidar_ranges: Option<PyReadonlyArray3<'py, f32>>,
        lidar_poses: Option<PyReadonlyArray2<'py, f32>>,
        lidar_valid_range: Option<PyReadonlyArray2<'py, f32>>,
        lidar_elevation: Option<PyReadonlyArray2<'py, f32>>,
    ) -> PyResult<()> {
        let mut cameras: Vec<CameraObservationView<'_>> = Vec::new();
        match (
            camera_depths.as_ref(),
            camera_intrinsics.as_ref(),
            camera_poses.as_ref(),
        ) {
            (Some(depths), Some(intrinsics), Some(poses)) => {
                let (frames, height, width) = {
                    let view = depths.as_array();
                    let shape = view.shape();
                    (shape[0], shape[1], shape[2])
                };
                let pixels = height
                    .checked_mul(width)
                    .filter(|&value| value > 0 && frames > 0)
                    .ok_or_else(|| {
                        value_error(
                            "Mapper.integrate.camera_depths",
                            "depth_image must be (num_cameras, H, W) with non-zero dimensions",
                        )
                    })?;
                let depth_values = depths.as_slice().map_err(|_| {
                    value_error("Mapper.integrate.camera_depths", "must be contiguous")
                })?;
                let (int_rows, int_cols, intrinsics_values) =
                    slice_shape_2d(intrinsics, "Mapper.integrate.camera_intrinsics")?;
                if int_rows != frames || int_cols != 9 {
                    return Err(value_error(
                        "Mapper.integrate.camera_intrinsics",
                        format!(
                            "intrinsics must have shape ({frames}, 9), got ({int_rows}, {int_cols})"
                        ),
                    ));
                }
                let (pose_rows, pose_cols, poses_values) =
                    slice_shape_2d(poses, "Mapper.integrate.camera_poses")?;
                if pose_rows != frames || pose_cols != 7 {
                    return Err(value_error(
                        "Mapper.integrate.camera_poses",
                        format!(
                            "poses must have shape ({frames}, 7), got ({pose_rows}, {pose_cols})"
                        ),
                    ));
                }
                if depth_values.len() != frames * pixels {
                    return Err(value_error(
                        "Mapper.integrate.camera_depths",
                        "depth array length does not match its shape",
                    ));
                }
                for frame in 0..frames {
                    let start = frame * pixels;
                    let depth_slice = &depth_values[start..start + pixels];
                    require_finite("Mapper.integrate.depth_image", depth_slice)?;
                    let i9: [f32; 9] = intrinsics_values[frame * 9..frame * 9 + 9]
                        .try_into()
                        .map_err(|_| {
                            value_error("Mapper.integrate.camera_intrinsics", "expected 9 values")
                        })?;
                    let p7: [f32; 7] =
                        poses_values[frame * 7..frame * 7 + 7]
                            .try_into()
                            .map_err(|_| {
                                value_error("Mapper.integrate.camera_poses", "expected 7 values")
                            })?;
                    require_finite("Mapper.integrate.camera_poses", &p7)?;
                    let view = CameraObservationView::new(
                        depth_slice,
                        height,
                        width,
                        i9,
                        p7,
                        depth_to_meter,
                    )
                    .map_err(|error| value_error("Mapper.integrate", error))?;
                    cameras.push(view);
                }
            }
            (None, None, None) => {}
            _ => {
                return Err(value_error(
                    "Mapper.integrate",
                    "camera_depths, camera_intrinsics and camera_poses must be provided together",
                ));
            }
        }

        let mut lidars: Vec<LidarRangeImage<'_>> = Vec::new();
        match (
            lidar_ranges.as_ref(),
            lidar_poses.as_ref(),
            lidar_valid_range.as_ref(),
            lidar_elevation.as_ref(),
        ) {
            (Some(ranges), Some(poses), Some(valid_range), Some(elevation)) => {
                let (frames, height, width) = {
                    let view = ranges.as_array();
                    let shape = view.shape();
                    (shape[0], shape[1], shape[2])
                };
                let pixels = height
                    .checked_mul(width)
                    .filter(|&value| value > 0 && frames > 0)
                    .ok_or_else(|| {
                        value_error(
                            "Mapper.integrate.lidar_ranges",
                            "range_image must be (num_lidars, H, W) with non-zero dimensions",
                        )
                    })?;
                let range_values = ranges.as_slice().map_err(|_| {
                    value_error("Mapper.integrate.lidar_ranges", "must be contiguous")
                })?;
                let (pose_rows, pose_cols, poses_values) =
                    slice_shape_2d(poses, "Mapper.integrate.lidar_poses")?;
                if pose_rows != frames || pose_cols != 7 {
                    return Err(value_error(
                        "Mapper.integrate.lidar_poses",
                        format!(
                            "poses must have shape ({frames}, 7), got ({pose_rows}, {pose_cols})"
                        ),
                    ));
                }
                let (valid_rows, valid_cols, valid_values) =
                    slice_shape_2d(valid_range, "Mapper.integrate.lidar_valid_range")?;
                if valid_rows != frames || valid_cols != 2 {
                    return Err(value_error(
                        "Mapper.integrate.lidar_valid_range",
                        format!(
                            "valid_range must have shape ({frames}, 2), got ({valid_rows}, {valid_cols})"
                        ),
                    ));
                }
                let (elev_rows, elev_cols, elev_values) =
                    slice_shape_2d(elevation, "Mapper.integrate.lidar_elevation")?;
                if elev_rows != frames || elev_cols != 2 {
                    return Err(value_error(
                        "Mapper.integrate.lidar_elevation",
                        format!(
                            "elevation_range must have shape ({frames}, 2), got ({elev_rows}, {elev_cols})"
                        ),
                    ));
                }
                for frame in 0..frames {
                    let start = frame * pixels;
                    let range_slice = &range_values[start..start + pixels];
                    require_finite("Mapper.integrate.lidar_ranges", range_slice)?;
                    let p7: [f32; 7] =
                        poses_values[frame * 7..frame * 7 + 7]
                            .try_into()
                            .map_err(|_| {
                                value_error("Mapper.integrate.lidar_poses", "expected 7 values")
                            })?;
                    require_finite("Mapper.integrate.lidar_poses", &p7)?;
                    let valid = [valid_values[frame * 2], valid_values[frame * 2 + 1]];
                    let elev = [elev_values[frame * 2], elev_values[frame * 2 + 1]];
                    let image = LidarRangeImage::new(range_slice, height, width, p7, valid, elev)
                        .map_err(|error| value_error("Mapper.integrate", error))?;
                    lidars.push(image);
                }
            }
            (None, None, None, None) => {}
            _ => {
                return Err(value_error(
                    "Mapper.integrate",
                    "lidar_ranges, lidar_poses, lidar_valid_range and lidar_elevation must be provided together",
                ));
            }
        }

        self.mapper
            .integrate_frame(&cameras, &lidars)
            .map_err(|error| value_error("Mapper.integrate", error))?;
        Ok(())
    }

    fn clear_region(&mut self, bounds_min: Vec<f32>, bounds_max: Vec<f32>) -> PyResult<u32> {
        let bounds_min = fixed3_f32(&bounds_min, "Mapper.clear_region.bounds_min")?;
        let bounds_max = fixed3_f32(&bounds_max, "Mapper.clear_region.bounds_max")?;
        self.mapper
            .clear_region(bounds_min, bounds_max)
            .map_err(|error| value_error("Mapper.clear_region", error))
    }

    fn clear_blocks(&mut self, pool_indices: Vec<u32>) -> PyResult<u32> {
        self.mapper
            .clear_blocks(&pool_indices)
            .map_err(|error| value_error("Mapper.clear_blocks", error))
    }

    fn compute_esdf<'py>(
        &mut self,
        py: Python<'py>,
        esdf_origin: Option<Vec<f32>>,
        esdf_voxel_size: Option<f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let origin = match esdf_origin {
            Some(values) => Some(fixed3_f32(&values, "Mapper.compute_esdf.esdf_origin")?),
            None => None,
        };
        if let Some(voxel_size) = esdf_voxel_size
            && (!voxel_size.is_finite() || voxel_size <= 0.0)
        {
            return Err(value_error(
                "Mapper.compute_esdf.esdf_voxel_size",
                "must be positive and finite",
            ));
        }
        let values = self
            .mapper
            .compute_esdf_with(origin, esdf_voxel_size)
            .map_err(|error| value_error("Mapper.compute_esdf", error))?;
        Ok(PyArray1::from_vec(py, values))
    }

    fn extract_mesh<'py>(
        &mut self,
        py: Python<'py>,
        refine_iterations: i64,
        surface_only: bool,
    ) -> PyResult<MeshArrays<'py>> {
        if refine_iterations < 0 || refine_iterations > i64::from(MAX_MESH_REFINE_ITERATIONS) {
            return Err(value_error(
                "Mapper.extract_mesh.refine_iterations",
                format!(
                    "must be between 0 and {MAX_MESH_REFINE_ITERATIONS}, got {refine_iterations}"
                ),
            ));
        }
        let mut config = self.mapper.config().mesh;
        config.refine_iterations = refine_iterations as u32;
        config.surface_only = surface_only;
        let view = self
            .mapper
            .extract_mesh_with(&config)
            .map_err(|error| value_error("Mapper.extract_mesh", error))?;
        let vertices: Vec<f32> = view
            .vertices()
            .iter()
            .flat_map(|vertex| vertex.iter().copied())
            .collect();
        let normals: Vec<f32> = view
            .normals()
            .iter()
            .flat_map(|normal| normal.iter().copied())
            .collect();
        let colors: Vec<u8> = view
            .colors()
            .iter()
            .flat_map(|color| color.iter().copied())
            .collect();
        Ok((
            PyArray1::from_vec(py, vertices),
            PyArray1::from_vec(py, normals),
            PyArray1::from_vec(py, colors),
        ))
    }

    fn extract_occupied_voxels<'py>(
        &mut self,
        py: Python<'py>,
        surface_only: bool,
        sdf_threshold: f32,
    ) -> PyResult<VoxelArrays<'py>> {
        let minimum_tsdf_weight = self.mapper.config().storage.minimum_tsdf_weight;
        let query = if surface_only {
            VoxelQuery::surface(sdf_threshold, minimum_tsdf_weight)
        } else {
            VoxelQuery::occupied(sdf_threshold, minimum_tsdf_weight)
        };
        let view = self
            .mapper
            .extract_occupied_voxels(query)
            .map_err(|error| value_error("Mapper.extract_occupied_voxels", error))?;
        let centers: Vec<f32> = view
            .centers()
            .iter()
            .flat_map(|center| center.iter().copied())
            .collect();
        let pools: Vec<i32> = view
            .pool_idx_per_voxel()
            .iter()
            .map(|&pool_idx| pool_idx as i32)
            .collect();
        Ok((
            PyArray1::from_vec(py, centers),
            PyArray1::from_vec(py, pools),
        ))
    }

    fn extract_occupied_points<'py>(
        &mut self,
        py: Python<'py>,
        sample_budget: usize,
        seed: u32,
        selection: Option<PyReadonlyArray1<'py, u8>>,
    ) -> PyResult<PointArrays<'py>> {
        let selection_values: Option<Vec<u8>> = match selection {
            Some(array) => Some(
                array
                    .as_slice()
                    .map_err(|_| {
                        value_error(
                            "Mapper.extract_occupied_points.voxel_selection",
                            "voxel_selection must be contiguous",
                        )
                    })?
                    .to_vec(),
            ),
            None => None,
        };
        let minimum_tsdf_weight = self.mapper.config().storage.minimum_tsdf_weight;
        let query = PointQuery {
            budget: sample_budget,
            minimum_tsdf_weight,
            seed,
            selection: selection_values.as_deref(),
            semantic: None,
        };
        let view = self
            .mapper
            .extract_occupied_points(&query)
            .map_err(|error| value_error("Mapper.extract_occupied_points", error))?;
        let count = i32::try_from(view.len()).map_err(|_| {
            value_error(
                "Mapper.extract_occupied_points",
                "accepted point count exceeds int32",
            )
        })?;
        let positions: Vec<f32> = view
            .positions()
            .iter()
            .flat_map(|position| position.iter().copied())
            .collect();
        let sources: Vec<i32> = view
            .sources()
            .iter()
            .flat_map(|source| [source[0] as i32, source[1] as i32])
            .collect();
        Ok((
            PyArray1::from_vec(py, positions),
            PyArray1::from_vec(py, sources),
            count,
        ))
    }

    fn reset(&mut self) {
        self.mapper.reset();
    }

    fn checkpoint_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.mapper.checkpoint_bytes())
    }

    fn import_checkpoint_bytes(
        &mut self,
        bytes: Vec<u8>,
        import_weight: Option<f32>,
    ) -> PyResult<u32> {
        self.mapper
            .import_checkpoint_bytes_with_weight(&bytes, import_weight)
            .map_err(|error| value_error("Mapper.import_blocks", error))?;
        Ok(self.mapper.storage().active_blocks())
    }

    fn stats<'py>(
        &self,
        py: Python<'py>,
        scan_pool: bool,
        scan_hash: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let config = *self.mapper.storage().config();
        let stats = self.mapper.stats();
        let capacity = config.hash_capacity();
        let dictionary = PyDict::new(py);
        dictionary.set_item("num_allocated", stats.num_allocated)?;
        dictionary.set_item("free_count", stats.free_count)?;
        dictionary.set_item("allocation_failures", stats.allocation_failures)?;
        dictionary.set_item("recycled_last", stats.recycled_last)?;
        dictionary.set_item("tombstone_count", 0_u32)?;
        dictionary.set_item("pool_usage_pct", stats.pool_usage_pct)?;
        dictionary.set_item("fragmentation_pct", stats.fragmentation_pct)?;
        let active_blocks = if scan_pool {
            stats.active_blocks
        } else {
            stats.num_allocated.saturating_sub(stats.free_count)
        };
        dictionary.set_item("active_blocks", active_blocks)?;
        if scan_pool {
            dictionary.set_item("holes", stats.holes)?;
        }
        if scan_hash {
            let hash = self.mapper.hash_stats();
            dictionary.set_item("hash_empty", hash.empty)?;
            dictionary.set_item("hash_tomb", hash.tombstones)?;
            dictionary.set_item("hash_occ", hash.occupied)?;
            let load = if capacity > 0 {
                hash.occupied as f32 / capacity as f32 * 100.0
            } else {
                0.0
            };
            dictionary.set_item("hash_load_pct", load)?;
        } else {
            let load = if capacity > 0 {
                active_blocks as f32 / capacity as f32 * 100.0
            } else {
                0.0
            };
            dictionary.set_item("hash_load_pct", load)?;
        }
        dictionary.set_item("frame_count", self.mapper.integrated_frames())?;
        dictionary.set_item(
            "memory_mb",
            self.mapper.memory_usage_bytes() as f32 / (1024.0 * 1024.0),
        )?;
        Ok(dictionary)
    }

    fn memory_usage_bytes(&self) -> usize {
        self.mapper.memory_usage_bytes()
    }

    fn render<'py>(
        &mut self,
        py: Python<'py>,
        intrinsics: PyReadonlyArray2<'py, f32>,
        poses: PyReadonlyArray2<'py, f32>,
        height: usize,
        width: usize,
    ) -> PyResult<RenderArrays<'py>> {
        let (_, depth, normals, mask) =
            self.render_pixels(&intrinsics, &poses, height, width, "Mapper.render")?;
        Ok((
            PyArray1::from_vec(py, depth),
            PyArray1::from_vec(py, normals),
            PyArray1::from_vec(py, mask),
        ))
    }

    fn render_depth_colormap<'py>(
        &mut self,
        py: Python<'py>,
        intrinsics: PyReadonlyArray2<'py, f32>,
        poses: PyReadonlyArray2<'py, f32>,
        height: usize,
        width: usize,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let (frames, depths, _normals, mask) = self.render_pixels(
            &intrinsics,
            &poses,
            height,
            width,
            "Mapper.render_depth_colormap",
        )?;
        let pixels = height.checked_mul(width).ok_or_else(|| {
            value_error("Mapper.render_depth_colormap", "image dimensions overflow")
        })?;
        let mut rows = vec![[0_u8; 3]; frames * pixels];
        for frame in 0..frames {
            let start = frame * pixels;
            depth_to_colormap(
                &depths[start..start + pixels],
                &mask[start..start + pixels],
                self.render_config.depth_minimum_distance,
                self.render_config.depth_maximum_distance,
                &mut rows[start..start + pixels],
            )
            .map_err(|error| value_error("Mapper.render_depth_colormap", error))?;
        }
        Ok(PyArray1::from_vec(py, flatten_rgb(rows)))
    }

    fn render_normal_colormap<'py>(
        &mut self,
        py: Python<'py>,
        intrinsics: PyReadonlyArray2<'py, f32>,
        poses: PyReadonlyArray2<'py, f32>,
        height: usize,
        width: usize,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let (frames, _depths, normals, mask) = self.render_pixels(
            &intrinsics,
            &poses,
            height,
            width,
            "Mapper.render_normal_colormap",
        )?;
        let pixels = height.checked_mul(width).ok_or_else(|| {
            value_error("Mapper.render_normal_colormap", "image dimensions overflow")
        })?;
        let normal_rows: Vec<[f32; 3]> = normals
            .chunks_exact(3)
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect();
        let mut rows = vec![[0_u8; 3]; frames * pixels];
        for frame in 0..frames {
            let start = frame * pixels;
            normals_to_colormap(
                &normal_rows[start..start + pixels],
                &mask[start..start + pixels],
                &mut rows[start..start + pixels],
            )
            .map_err(|error| value_error("Mapper.render_normal_colormap", error))?;
        }
        Ok(PyArray1::from_vec(py, flatten_rgb(rows)))
    }
}

impl PerceptionMapper {
    #[allow(clippy::too_many_arguments)]
    fn render_pixels(
        &mut self,
        intrinsics: &PyReadonlyArray2<'_, f32>,
        poses: &PyReadonlyArray2<'_, f32>,
        height: usize,
        width: usize,
        context: &str,
    ) -> PyResult<RenderPixels> {
        let (frames, int_cols, intrinsics_values) = slice_shape_2d(intrinsics, context)?;
        if int_cols != 9 {
            return Err(value_error(
                context,
                format!("intrinsics must have shape (N, 9), got ({frames}, {int_cols})"),
            ));
        }
        let (pose_rows, pose_cols, poses_values) = slice_shape_2d(poses, context)?;
        if pose_rows != frames || pose_cols != 7 {
            return Err(value_error(
                context,
                format!("poses must have shape ({frames}, 7), got ({pose_rows}, {pose_cols})"),
            ));
        }
        if frames == 0 || height == 0 || width == 0 {
            return Err(value_error(
                context,
                "camera count and image dimensions must be positive",
            ));
        }
        let pixels = height
            .checked_mul(width)
            .ok_or_else(|| value_error(context, "image dimensions overflow"))?;
        let total_pixels = frames
            .checked_mul(pixels)
            .ok_or_else(|| value_error(context, "image batch size overflows"))?;
        let mut depth = Vec::with_capacity(total_pixels);
        let mut normals = Vec::with_capacity(total_pixels * 3);
        let mut mask = Vec::with_capacity(total_pixels);
        let Self {
            mapper, renderer, ..
        } = self;
        let storage = mapper.storage();
        for frame in 0..frames {
            let i9: [f32; 9] = intrinsics_values[frame * 9..frame * 9 + 9]
                .try_into()
                .map_err(|_| value_error(context, "intrinsics must contain 9 values"))?;
            let p7: [f32; 7] = poses_values[frame * 7..frame * 7 + 7]
                .try_into()
                .map_err(|_| value_error(context, "pose must contain 7 values"))?;
            require_finite(context, &i9)?;
            require_finite(context, &p7)?;
            let hits = renderer
                .render(storage, i9, p7, (height, width))
                .map_err(|error| value_error(context, error))?;
            if hits.depths().len() != pixels {
                return Err(value_error(
                    context,
                    "renderer returned an unexpected pixel count",
                ));
            }
            depth.extend_from_slice(hits.depths());
            for normal in hits.normals() {
                normals.extend_from_slice(normal);
            }
            mask.extend_from_slice(hits.mask());
        }
        Ok((frames, depth, normals, mask))
    }
}
