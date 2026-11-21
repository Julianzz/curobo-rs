// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compares the CPU mesh queries with the committed golden fixtures.
//!
//! `tests/expected/mesh_queries.json` is produced by an independent NumPy
//! evaluation (`generate_expected.py`): closest points and distances come from
//! `trimesh`'s proximity query, ray hits from a per-triangle Moeller-Trumbore
//! loop. The signed distance is stored in cuRobo's convention (negative
//! inside), which is the negation of what `trimesh` reports, and the generator
//! checks the closed unit cube against the analytic box SDF before writing.
//!
//! `tests/fixtures/franka_link1.obj` is the Franka collision `link1` mesh from
//! the Python assets, and `unit_cube.obj` / `unit_cube_quads.obj` are the same
//! closed cube written with triangles and with quads.

use std::path::{Path, PathBuf};

use curobo_collision::{MeshError, TriangleMesh};
use curobo_types::Vec3;
use serde_json::Value;

const ATOL: f32 = 1e-5;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn expected_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected")
}

fn dump() -> Value {
    let text = std::fs::read_to_string(expected_dir().join("mesh_queries.json"))
        .expect("the committed mesh dump is readable");
    serde_json::from_str(&text).expect("the mesh dump is json")
}

/// Reads a JSON number (integer or decimal) as a float32 without a float64 round trip.
fn number(value: &Value, what: &str) -> f32 {
    assert!(value.is_number(), "{what} is a JSON number, found {value}");
    value
        .to_string()
        .parse::<f32>()
        .unwrap_or_else(|error| panic!("{what} {value} parses as float32: {error}"))
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("expected JSON array")
        .iter()
        .map(|entry| number(entry, "expected JSON number"))
        .collect()
}

fn vec3(value: &Value) -> Vec3 {
    let components = floats(value);
    assert_eq!(components.len(), 3, "golden vector has three components");
    Vec3::from_array([components[0], components[1], components[2]])
        .expect("golden components are finite")
}

fn assert_close(actual: f32, expected: f32, what: &str) {
    let error = (actual - expected).abs();
    assert!(
        error <= ATOL,
        "{what}: actual {actual}, expected {expected}, error {error} above {ATOL}"
    );
}

fn assert_point_close(actual: Vec3, expected: Vec3, what: &str) {
    let actual = actual.to_array();
    let expected = expected.to_array();
    for axis in 0..3 {
        assert_close(
            actual[axis],
            expected[axis],
            &format!("{what} component {axis}"),
        );
    }
}

fn load_franka() -> TriangleMesh {
    TriangleMesh::from_obj_file(fixtures_dir().join("franka_link1.obj"))
        .expect("the Franka link1 fixture loads")
}

fn load_cube() -> TriangleMesh {
    let text = std::fs::read_to_string(fixtures_dir().join("unit_cube.obj"))
        .expect("the unit cube fixture is readable");
    TriangleMesh::from_obj_str(&text).expect("the unit cube fixture loads")
}

struct Cases<'a> {
    queries: &'a Vec<Value>,
    closest: &'a Vec<Value>,
    distance: &'a Vec<Value>,
    signed: Option<&'a Vec<Value>>,
}

fn cases<'a>(dump: &'a Value, name: &str) -> Cases<'a> {
    let case = &dump[name];
    Cases {
        queries: case["queries"].as_array().expect("case queries"),
        closest: case["closest"].as_array().expect("case closest points"),
        distance: case["distance"].as_array().expect("case distances"),
        signed: case["signed_distance"].as_array(),
    }
}

#[test]
fn mesh_golden_franka_closest_points_match_the_trimesh_dump() {
    let dump = dump();
    let mesh = load_franka();
    let case = &dump["franka_link1"];

    assert_eq!(
        mesh.vertex_count(),
        case["vertex_count"].as_u64().expect("vertex count") as usize,
        "fixture vertex count"
    );
    assert_eq!(
        mesh.triangle_count(),
        case["triangle_count"].as_u64().expect("triangle count") as usize,
        "fixture triangle count"
    );
    let dump_bounds = case["bounds"].as_array().expect("mesh bounds");
    for (corner, expected) in mesh.bounds().iter().zip(dump_bounds.iter()) {
        let expected = floats(expected);
        for axis in 0..3 {
            assert_close(corner[axis], expected[axis], "mesh bound");
        }
    }

    let cases = cases(&dump, "franka_link1");
    assert_eq!(
        cases.queries.len(),
        10_000,
        "the dump carries 10,000 queries"
    );
    assert_eq!(cases.closest.len(), cases.queries.len());
    assert_eq!(cases.distance.len(), cases.queries.len());
    assert!(
        cases.signed.is_none(),
        "an open mesh carries no signed-distance golden"
    );

    for (index, ((query, closest), distance)) in cases
        .queries
        .iter()
        .zip(cases.closest.iter())
        .zip(cases.distance.iter())
        .enumerate()
    {
        let query = vec3(query);
        let result = mesh.closest_point(query);
        assert_point_close(
            result.point,
            vec3(closest),
            &format!("franka closest point {index}"),
        );
        assert_close(
            result.distance,
            number(distance, "expected distance"),
            &format!("franka distance {index}"),
        );
    }

    let outside = mesh.bounds();
    assert!(
        outside[1][0] > outside[0][0],
        "the fixture has a real extent"
    );
    assert!(
        mesh.signed_distance(Vec3::new(10.0, 10.0, 10.0).expect("finite point")) > 0.0,
        "a point outside the mesh has a positive signed distance"
    );
}

#[test]
fn mesh_golden_unit_cube_signed_distances_match_the_trimesh_dump() {
    let dump = dump();
    let mesh = load_cube();
    let cases = cases(&dump, "unit_cube");
    let signed = cases
        .signed
        .expect("the closed cube carries signed distances");
    assert_eq!(cases.queries.len(), 3_000, "the dump carries 3,000 queries");
    assert_eq!(signed.len(), cases.queries.len());

    for (index, (((query, closest), distance), signed_distance)) in cases
        .queries
        .iter()
        .zip(cases.closest.iter())
        .zip(cases.distance.iter())
        .zip(signed.iter())
        .enumerate()
    {
        let query = vec3(query);
        let result = mesh.closest_point(query);
        assert_point_close(
            result.point,
            vec3(closest),
            &format!("cube closest point {index}"),
        );
        assert_close(
            result.distance,
            number(distance, "expected distance"),
            &format!("cube distance {index}"),
        );
        let actual = mesh.signed_distance(query);
        assert_close(
            actual,
            number(signed_distance, "expected signed distance"),
            &format!("cube signed distance {index}"),
        );
        assert_eq!(
            actual < 0.0,
            mesh.contains(query),
            "cube signed-distance sign {index} matches the containment test"
        );
    }

    let origin = Vec3::ZERO;
    assert!(mesh.contains(origin), "the cube center is inside");
    assert!(!mesh.contains(Vec3::new(0.51, 0.0, 0.0).expect("finite point")));
}

#[test]
fn mesh_golden_quad_faces_triangulate_like_curobo() {
    let text = std::fs::read_to_string(fixtures_dir().join("unit_cube_quads.obj"))
        .expect("the quad cube fixture is readable");
    let quads = TriangleMesh::from_obj_str(&text).expect("the quad cube loads");
    assert_eq!(quads.vertex_count(), 8, "quad cube vertices");
    assert_eq!(
        quads.triangle_count(),
        12,
        "six quads become twelve triangles"
    );

    let dump = dump();
    let cases = cases(&dump, "unit_cube");
    let signed = cases
        .signed
        .expect("the closed cube carries signed distances");
    for (index, (query, signed_distance)) in cases.queries.iter().zip(signed.iter()).enumerate() {
        let query = vec3(query);
        assert_close(
            quads.signed_distance(query),
            number(signed_distance, "expected signed distance"),
            &format!("quad cube signed distance {index}"),
        );
        assert_point_close(
            quads.closest_point(query).point,
            vec3(&cases.closest[index]),
            &format!("quad cube closest point {index}"),
        );
    }

    let triangles = load_cube();
    assert_eq!(
        quads.signed_distance(Vec3::ZERO),
        triangles.signed_distance(Vec3::ZERO),
        "both cube encodings describe the same surface"
    );
}

#[test]
fn mesh_golden_rays_match_the_numpy_dump() {
    let dump = dump();
    for (name, mesh) in [("franka_link1", load_franka()), ("unit_cube", load_cube())] {
        let case = &dump["rays"][name];
        let origins = case["origins"].as_array().expect("ray origins");
        let directions = case["directions"].as_array().expect("ray directions");
        let distances = case["distance"].as_array().expect("ray distances");
        let points = case["points"].as_array().expect("ray points");
        let triangles = case["triangles"].as_array().expect("ray triangles");
        assert_eq!(origins.len(), directions.len());
        assert_eq!(distances.len(), origins.len());
        assert_eq!(points.len(), origins.len());
        assert_eq!(triangles.len(), origins.len());
        assert!(
            origins.len() >= 300,
            "{name} dump carries at least 300 rays, found {}",
            origins.len()
        );

        let mut hits = 0usize;
        let mut misses = 0usize;
        for index in 0..origins.len() {
            let origin = vec3(&origins[index]);
            let direction = vec3(&directions[index]);
            let hit = mesh.ray(origin, direction, f32::INFINITY);
            if distances[index].is_null() {
                misses += 1;
                assert!(hit.is_none(), "{name} ray {index} misses the mesh");
                continue;
            }
            hits += 1;
            let hit = hit.unwrap_or_else(|| panic!("{name} ray {index} hits the mesh"));
            let expected_distance = number(&distances[index], "expected ray distance");
            assert_close(
                hit.distance,
                expected_distance,
                &format!("{name} ray {index} t"),
            );
            assert_point_close(
                hit.point,
                vec3(&points[index]),
                &format!("{name} ray {index} point"),
            );
            assert_eq!(
                hit.triangle,
                triangles[index].as_u64().expect("triangle index") as usize,
                "{name} ray {index} triangle"
            );

            let corners = mesh.triangle(hit.triangle).expect("hit triangle exists");
            let weights = hit.barycentric;
            let rebuilt =
                corners[0] * weights[0] + corners[1] * weights[1] + corners[2] * weights[2];
            assert_point_close(
                rebuilt,
                hit.point,
                &format!("{name} ray {index} barycentric"),
            );
            let weight_sum = weights[0] + weights[1] + weights[2];
            assert!(
                (weight_sum - 1.0).abs() <= ATOL,
                "{name} ray {index} barycentric weights sum to 1, found {weight_sum}"
            );

            let clipped = mesh.ray(origin, direction, expected_distance * 0.5);
            assert!(
                clipped.is_none_or(|clipped| clipped.distance <= expected_distance * 0.5 + ATOL),
                "{name} ray {index} never reports a hit beyond max_distance"
            );
        }
        assert_eq!(hits + misses, origins.len());
        assert!(hits > 0 && misses > 0, "{name} dump covers hits and misses");
    }
}

#[test]
fn mesh_golden_bvh_build_order_is_deterministic() {
    let first = load_franka();
    let second = load_franka();
    assert_eq!(
        first.bvh_triangle_order(),
        second.bvh_triangle_order(),
        "two loads build the same BVH leaf order"
    );
    assert_eq!(first.bvh_node_count(), second.bvh_node_count());

    let text = std::fs::read_to_string(fixtures_dir().join("franka_link1.obj"))
        .expect("the Franka fixture is readable");
    let from_text = TriangleMesh::from_obj_str(&text).expect("the text form loads");
    assert_eq!(
        first.bvh_triangle_order(),
        from_text.bvh_triangle_order(),
        "the file and text loaders build the same BVH"
    );

    let order = first.bvh_triangle_order();
    assert_eq!(
        order.len(),
        first.triangle_count(),
        "the order covers every triangle"
    );
    let mut seen = vec![false; first.triangle_count()];
    for &index in order {
        assert!(
            !seen[index as usize],
            "triangle {index} appears twice in the leaf order"
        );
        seen[index as usize] = true;
    }
    assert!(
        seen.iter().all(|&entry| entry),
        "every triangle is in a leaf"
    );

    let cube = load_cube();
    assert_eq!(cube.triangle_count(), 12);
    assert!(
        cube.bvh_node_count() > 1,
        "twelve triangles split into more than one leaf"
    );
    let vertices: Vec<Vec3> = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ]
    .iter()
    .map(|corner| Vec3::from_array(*corner).expect("cube corner is finite"))
    .collect();
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let rebuilt = TriangleMesh::from_triangles(vertices, triangles).expect("cube triangles load");
    assert_eq!(
        cube.bvh_triangle_order(),
        rebuilt.bvh_triangle_order(),
        "from_triangles and the OBJ loader build the same BVH"
    );

    let single = TriangleMesh::from_obj_str("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        .expect("a single triangle loads");
    assert_eq!(single.bvh_node_count(), 1, "one triangle is one leaf");
}

#[test]
fn mesh_golden_empty_and_malformed_meshes_are_typed() {
    let empty = Vec::<Vec3>::new();
    assert!(matches!(
        TriangleMesh::from_triangles(empty.clone(), Vec::new()),
        Err(MeshError::Empty)
    ));
    let vertex = Vec3::ZERO;
    assert!(matches!(
        TriangleMesh::from_triangles(vec![vertex], Vec::new()),
        Err(MeshError::Empty)
    ));
    assert!(matches!(
        TriangleMesh::from_obj_str(""),
        Err(MeshError::Empty)
    ));
    assert!(matches!(
        TriangleMesh::from_obj_str("# comment only\nv 0 0 0\n"),
        Err(MeshError::Empty)
    ));
    assert!(matches!(
        TriangleMesh::from_triangles(vec![vertex], vec![[0, 1, 2]]),
        Err(MeshError::IndexOutOfBounds {
            face: 0,
            index: 1,
            vertex_count: 1
        })
    ));
    assert!(matches!(
        TriangleMesh::from_obj_str("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n"),
        Err(MeshError::IndexOutOfBounds { face: 0, .. })
    ));
    assert!(matches!(
        TriangleMesh::from_obj_str("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nf 1 2 3 4 5\n"),
        Err(MeshError::UnsupportedFace {
            face: 0,
            vertices: 5
        })
    ));
    assert!(matches!(
        TriangleMesh::from_obj_str("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 x\n"),
        Err(MeshError::ObjSyntax { line: 4, .. })
    ));
    assert!(matches!(
        TriangleMesh::from_obj_str("v 0 0 nan\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"),
        Err(MeshError::NonFinite { .. })
    ));
    assert!(matches!(
        TriangleMesh::from_obj_file(fixtures_dir().join("missing.obj")),
        Err(MeshError::Io { .. })
    ));
}

#[test]
fn mesh_golden_degenerate_triangles_have_a_documented_result() {
    let collinear = TriangleMesh::from_obj_str("v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n")
        .expect("a collinear triangle loads");
    let query = Vec3::new(0.5, 0.5, 0.0).expect("finite point");
    let closest = collinear.closest_point(query);
    assert_point_close(
        closest.point,
        Vec3::new(0.5, 0.0, 0.0).expect("finite point"),
        "collinear triangle closest point",
    );
    assert_close(closest.distance, 0.5, "collinear triangle distance");
    assert!(
        collinear
            .ray(
                query,
                Vec3::new(0.0, -1.0, 0.0).expect("finite direction"),
                1.0
            )
            .is_none(),
        "a zero-area triangle never registers a ray hit"
    );
    assert!(
        !collinear.contains(query),
        "a degenerate triangle has no interior"
    );
    assert!(collinear.signed_distance(query).is_finite());

    let collapsed = TriangleMesh::from_obj_str("v 0.25 0 0\nv 0.25 0 0\nv 0.25 0 0\nf 1 2 3\n")
        .expect("a collapsed triangle loads");
    let closest = collapsed.closest_point(query);
    assert_point_close(
        closest.point,
        Vec3::new(0.25, 0.0, 0.0).expect("finite point"),
        "collapsed triangle closest point",
    );
    assert_close(
        closest.distance,
        (0.25f32 * 0.25 + 0.25).sqrt(),
        "collapsed distance",
    );

    let sliver = TriangleMesh::from_obj_str("v 0 0 0\nv 1 0 0\nv 2 1e-7 0\nf 1 2 3\n")
        .expect("a sliver triangle loads");
    let closest = sliver.closest_point(Vec3::new(0.5, 0.5, 0.0).expect("finite point"));
    assert_close(
        closest.distance,
        0.5,
        "sliver distance uses the longest edge",
    );

    let mixed = TriangleMesh::from_obj_str(
        "v 0 0 0\nv 1 0 0\nv 2 0 0\nv 0 1 0\nv 1 1 0\nf 1 2 3\nf 1 2 4\nf 2 3 5\n",
    )
    .expect("a mesh with a degenerate face loads");
    assert_eq!(mixed.triangle_count(), 3);
    let closest = mixed.closest_point(Vec3::new(0.0, 0.0, 0.5).expect("finite point"));
    assert_close(closest.distance, 0.5, "the real triangles still answer");
    assert!(
        mixed
            .signed_distance(Vec3::new(0.0, 0.0, 0.5).expect("finite point"))
            .is_finite(),
        "mixed meshes stay finite"
    );
}

#[test]
fn mesh_golden_clamped_distance_matches_the_curobo_contract() {
    let cube = load_cube();
    let center = Vec3::ZERO;
    assert_close(cube.signed_distance(center), -0.5, "cube center depth");
    assert_close(
        cube.signed_distance_clamped(center, 0.1),
        0.1,
        "a point deeper than max_distance reports +max_distance",
    );
    assert_close(
        cube.signed_distance_clamped(Vec3::new(0.6, 0.0, 0.0).expect("finite point"), 0.2),
        0.1,
        "a close point keeps its signed distance",
    );
    assert_close(
        cube.signed_distance_clamped(Vec3::new(2.0, 0.0, 0.0).expect("finite point"), 0.2),
        0.2,
        "a far point is clamped to max_distance",
    );
    assert!(
        cube.signed_distance_clamped(center, f32::NAN).is_nan(),
        "a NaN limit is returned unchanged"
    );
    assert_eq!(
        cube.signed_distance_clamped(center, -1.0),
        -1.0,
        "a negative limit is returned unchanged"
    );
}

#[test]
fn mesh_golden_gradient_matches_the_cube_face() {
    let cube = load_cube();
    let mut compared = 0usize;
    for ix in 0..5 {
        for iy in 0..5 {
            for z in [-0.9f32, -0.8, -0.6, -0.4, 0.4, 0.6, 0.8, 0.9] {
                let x = -0.3 + 0.15 * ix as f32;
                let y = -0.3 + 0.15 * iy as f32;
                let point = Vec3::new(x, y, z).expect("finite grid point");
                let (signed, gradient) = cube.signed_distance_with_gradient(point);
                assert_close(signed, z.abs() - 0.5, "cube face signed distance");
                assert_point_close(
                    gradient,
                    Vec3::new(0.0, 0.0, z.signum()).expect("finite gradient"),
                    "cube face gradient",
                );
                compared += 1;
            }
        }
    }
    assert!(compared >= 150, "the grid covers both cube faces");

    let point = Vec3::new(0.1, -0.2, 0.4).expect("finite point");
    let step = 1.0e-3f32;
    let forward = Vec3::new(0.1, -0.2, 0.4 + step).expect("finite offset");
    let backward = Vec3::new(0.1, -0.2, 0.4 - step).expect("finite offset");
    let numeric = (cube.signed_distance(forward) - cube.signed_distance(backward)) / (2.0 * step);
    let (_, gradient) = cube.signed_distance_with_gradient(point);
    assert!(
        (gradient.z() - numeric).abs() <= 1.0e-3,
        "central difference {numeric} matches the analytic gradient {}",
        gradient.z()
    );

    let surface = Vec3::new(0.5, -0.5, -0.5).expect("finite point");
    let (signed, gradient) = cube.signed_distance_with_gradient(surface);
    assert!(signed.abs() <= ATOL, "a vertex has zero distance");
    assert_point_close(gradient, Vec3::ZERO, "vertex gradient");

    let face = Vec3::new(0.5, 0.2, -0.3).expect("finite point");
    let (signed, gradient) = cube.signed_distance_with_gradient(face);
    assert!(signed.abs() <= ATOL, "a face point has zero distance");
    assert!(
        gradient.norm() <= 1.0 + ATOL,
        "a face gradient is bounded by the unit normal, found {}",
        gradient.norm()
    );
}
