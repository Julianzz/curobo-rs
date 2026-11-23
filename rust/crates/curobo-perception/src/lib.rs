// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Array-based depth filtering, robot segmentation, block-sparse TSDF storage,
//! camera/LiDAR TSDF integration, dense ESDF computation, voxel/point extraction,
//! semantic filtering, raycast pose refinement, marching-cubes mesh extraction,
//! TSDF rendering, projective texture projection, rigid/articulated object
//! geometry, object pose detection over the shared calibration refinement, and
//! the reusable mapper lifecycle that composes those stages with block-checkpoint
//! import/export.
//!
//! The crate consumes caller-owned arrays and returns views into reusable buffers.
//! All measurements use metres, radians, seconds, row-major images, and `wxyz`
//! quaternions. All numeric values are float32; there are no sensor drivers or CUDA dependencies.
//! The mapper storage keeps one pre-allocated block pool per channel, so a frame
//! allocates nothing while blocks are allocated, recycled, or decayed.

mod block_hash;
mod checkpoint;
mod depth;
mod detector_pose;
mod error;
mod extractor_mesh;
mod extractor_voxels;
mod filter_semantic;
mod geometry_object;
mod integrator_esdf;
mod integrator_tsdf;
mod mapper;
mod mapper_capacity;
mod observation;
mod project_camera;
mod project_lidar;
mod project_texture;
mod raycast_tsdf;
mod refiner_pose;
mod renderer_tsdf;
mod segmentation;
mod storage;
mod tsdf_geometry;

pub use block_hash::{
    COORD_BIAS, COORD_MAX, COORD_MIN, HASH_BITS_PER_AXIS, HASH_EMPTY, HASH_PRIME_X, HASH_PRIME_Y,
    HASH_PRIME_Z, HASH_TOMBSTONE, KEY_MASK, MAX_POOL_IDX, PENDING_POOL_IDX, VALUE_BITS, VALUE_MASK,
    entry_is_occupied, entry_key, entry_pool_idx, is_valid_block_coord, pack_block_key,
    pack_hash_entry, spatial_hash,
};
pub use checkpoint::{CHECKPOINT_FORMAT, CHECKPOINT_VERSION, CheckpointMeta};
pub use depth::{DepthFilter, FilterDepthConfig, FilteredDepth};
pub use detector_pose::{PoseDetection, PoseDetector, PoseDetectorConfig};
pub use error::{MapperError, MapperResult, PerceptionError, Result};
pub use extractor_mesh::{
    CORNER_OFFSETS as MC_CORNER_OFFSETS, EDGE_CORNERS as MC_EDGE_CORNERS,
    EDGE_PARALLEL_EPSILON as MC_EDGE_PARALLEL_EPSILON, MAX_MESH_REFINE_ITERATIONS,
    MeshExtractionConfig, MeshExtractionStats, MeshExtractionWorkspace, MeshView,
    TRIANGLE_COUNTS as MC_TRIANGLE_COUNTS, TRIANGLE_RELATIVE_AREA_EPSILON,
    TRIANGLE_TABLE as MC_TRIANGLE_TABLE, UNCOLORED_VERTEX, extract_mesh, extract_mesh_block,
    filter_triangles,
};
pub use extractor_voxels::{
    ExtractionWorkspace, MatchedVoxels, OccupiedVoxels, PointQuery, SurfacePoints, SurfaceVoxels,
    VoxelQuery,
};
pub use filter_semantic::{
    BlockFeatureField, FEATURE_WEIGHT_EPSILON, SemanticFilter, SemanticMasks, SemanticMode,
    feature_axis_from_local, feature_node_from_local, feature_node_from_local_index,
};
pub use geometry_object::{ArticulatedLink, ArticulatedObject, ObjectJoint, RigidObject};
pub use integrator_esdf::{
    ESDF_SMOOTHING_LIMIT, ESDF_UNOBSERVED_DISTANCE, EsdfConfig, EsdfIntegrator, EsdfStats,
    JfaSteps, MAX_ESDF_GRID_AXIS, jfa_pass_count, jfa_steps, pack_site, smooth_esdf, unpack_site,
};
pub use integrator_tsdf::{
    DecayStats, IntegrationStats, IntegratorConfig, TSDF_WEIGHT_MAX, TSDF_WEIGHT_MIN,
    TsdfIntegrator, tsdf_observation_weight,
};
pub use mapper::{DEFAULT_EXTRACTION_CAPACITY, FrameStats, Mapper, MapperConfig};
pub use mapper_capacity::{
    DEFAULT_BLOCK_SIZE, DEFAULT_DEPTH_MAXIMUM_M, DEFAULT_DEPTH_MINIMUM_M,
    DEFAULT_ESDF_VOXEL_SIZE_M, DEFAULT_HASH_LOAD_FACTOR, DEFAULT_MINIMUM_TSDF_WEIGHT,
    DEFAULT_POOL_VOXEL_BUDGET, DEFAULT_TRUNCATION_DISTANCE_M, DEFAULT_VOXEL_SIZE_M, MAX_BLOCK_SIZE,
    REFERENCE_BLOCK_EMPTY_THRESHOLD, REFERENCE_BLOCK_SIZE, block_empty_threshold,
    default_max_blocks, hash_capacity, is_supported_block_size,
};
pub use observation::{
    CameraObservation, CameraObservationView, LidarObservation, LidarObservationView,
    LidarRangeImage,
};
pub use project_texture::{
    ProjectedTexture, TEXTURE_DEPTH_MAXIMUM_M, TEXTURE_DEPTH_MINIMUM_M,
    TEXTURE_RANGE_TOLERANCE_SCALE, TEXTURE_VOXEL_TOLERANCE_SCALE, TextureProjectionConfig,
    TextureProjector, TextureView,
};
pub use raycast_tsdf::{
    HIT_REFINE_ITERATIONS, PixelRaycastSettings, RAYCAST_MAX_STEPS, RAYCAST_STEP_SCALE, RayHit,
    RaycastBuffers, RaycastHits, SDF_INFINITY, SdfSample, TsdfSampler,
};
pub use refiner_pose::{PoseRefineStatus, PoseRefinement, PoseRefinerConfig, RaycastPoseRefiner};
pub use renderer_tsdf::{
    RENDER_DEPTH_MAXIMUM_M, RENDER_DEPTH_MINIMUM_M, RENDER_MINIMUM_TSDF_WEIGHT, RenderConfig,
    TsdfRenderer, depth_to_colormap, normals_to_colormap,
};
pub use segmentation::{RobotMask, RobotSegmenter};
pub use storage::{BlockSparseStorage, HashStats, StorageConfig, StorageStats};
pub use tsdf_geometry::VoxelGeometry;
