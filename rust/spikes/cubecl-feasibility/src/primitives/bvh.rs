// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cubecl::prelude::*;
use cubecl_runtime::client::Client;

use crate::probe::{Failure, Probe, failed};
use crate::primitives::{empty_f32, empty_u32, read_f32, read_u32, units, upload_f32, upload_u32};

const LEAF_SIZE: usize = 4;
const MAX_DEPTH: usize = 64;

#[cube]
fn point_tri_sq(
    px: f32, py: f32, pz: f32,
    ax: f32, ay: f32, az: f32,
    bx: f32, by: f32, bz: f32,
    cx: f32, cy: f32, cz: f32,
) -> f32 {
    // Ericson, Real-Time Collision Detection 5.1.5: closest point by Voronoi region.
    let abx = bx - ax;
    let aby = by - ay;
    let abz = bz - az;
    let acx = cx - ax;
    let acy = cy - ay;
    let acz = cz - az;
    let apx = px - ax;
    let apy = py - ay;
    let apz = pz - az;
    let d1 = abx * apx + aby * apy + abz * apz;
    let d2 = acx * apx + acy * apy + acz * apz;
    let bpx = px - bx;
    let bpy = py - by;
    let bpz = pz - bz;
    let d3 = abx * bpx + aby * bpy + abz * bpz;
    let d4 = acx * bpx + acy * bpy + acz * bpz;
    let cpx = px - cx;
    let cpy = py - cy;
    let cpz = pz - cz;
    let d5 = abx * cpx + aby * cpy + abz * cpz;
    let d6 = acx * cpx + acy * cpy + acz * cpz;

    let mut qx = ax;
    let mut qy = ay;
    let mut qz = az;
    let mut chosen = false;
    if d1 <= 0.0 {
        if d2 <= 0.0 {
            qx = ax;
            qy = ay;
            qz = az;
            chosen = true;
        }
    }
    if d3 >= 0.0 {
        if d4 <= d3 {
            if !chosen {
                qx = bx;
                qy = by;
                qz = bz;
                chosen = true;
            }
        }
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 {
        if d1 >= 0.0 {
            if d3 <= 0.0 {
                if !chosen {
                    let denom = d1 - d3;
                    let t = d1 / denom;
                    qx = ax + abx * t;
                    qy = ay + aby * t;
                    qz = az + abz * t;
                    chosen = true;
                }
            }
        }
    }
    if d6 >= 0.0 {
        if d5 <= d6 {
            if !chosen {
                qx = cx;
                qy = cy;
                qz = cz;
                chosen = true;
            }
        }
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 {
        if d2 >= 0.0 {
            if d6 <= 0.0 {
                if !chosen {
                    let denom = d2 - d6;
                    let t = d2 / denom;
                    qx = ax + acx * t;
                    qy = ay + acy * t;
                    qz = az + acz * t;
                    chosen = true;
                }
            }
        }
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 {
        let e = (d4 - d3) + (d5 - d6);
        if e >= 0.0 {
            if (d4 - d3) >= 0.0 {
                if (d5 - d6) >= 0.0 {
                    if !chosen {
                        let t = (d4 - d3) / e;
                        qx = bx + (cx - bx) * t;
                        qy = by + (cy - by) * t;
                        qz = bz + (cz - bz) * t;
                        chosen = true;
                    }
                }
            }
        }
    }
    let denom = va + vb + vc;
    if denom > 0.0 {
        if !chosen {
            let v = vb / denom;
            let w = vc / denom;
            qx = ax + abx * v + acx * w;
            qy = ay + aby * v + acy * w;
            qz = az + abz * v + acz * w;
        }
    }
    let dx = px - qx;
    let dy = py - qy;
    let dz = pz - qz;
    dx * dx + dy * dy + dz * dz
}

#[cube(launch)]
fn bvh_query(
    bounds: &[f32],
    links: &[u32],
    tris: &[f32],
    points: &[f32],
    dist: &mut [f32],
    tri: &mut [u32],
) {
    let p = ABSOLUTE_POS;
    if p < points.len() / 3 {
        let px = points[p * 3];
        let py = points[p * 3 + 1];
        let pz = points[p * 3 + 2];
        let mut best = 3.4e38f32;
        let mut best_tri = 4294967295u32;
        let mut stack = Array::<u32>::new(MAX_DEPTH);
        stack[0] = 0u32;
        let mut sp = 1usize;
        while sp > 0usize {
            sp = sp - 1usize;
            let node = stack[sp] as usize;
            let mnx = bounds[node * 6];
            let mny = bounds[node * 6 + 1];
            let mnz = bounds[node * 6 + 2];
            let mxx = bounds[node * 6 + 3];
            let mxy = bounds[node * 6 + 4];
            let mxz = bounds[node * 6 + 5];
            let dx0 = mnx - px;
            let dx1 = px - mxx;
            let dy0 = mny - py;
            let dy1 = py - mxy;
            let dz0 = mnz - pz;
            let dz1 = pz - mxz;
            let dx = if dx0 > dx1 { dx0 } else { dx1 };
            let dy = if dy0 > dy1 { dy0 } else { dy1 };
            let dz = if dz0 > dz1 { dz0 } else { dz1 };
            let mut gap_x = dx;
            if gap_x < 0.0 {
                gap_x = 0.0;
            }
            let mut gap_y = dy;
            if gap_y < 0.0 {
                gap_y = 0.0;
            }
            let mut gap_z = dz;
            if gap_z < 0.0 {
                gap_z = 0.0;
            }
            let lower = gap_x * gap_x + gap_y * gap_y + gap_z * gap_z;
            if lower <= best {
                let count = links[node * 3 + 2];
                if count > 0u32 {
                    let first = links[node * 3] as usize;
                    let mut t = 0usize;
                    while t < count as usize {
                        let ti = first + t;
                        let d2 = point_tri_sq(
                            px, py, pz,
                            tris[ti * 9], tris[ti * 9 + 1], tris[ti * 9 + 2],
                            tris[ti * 9 + 3], tris[ti * 9 + 4], tris[ti * 9 + 5],
                            tris[ti * 9 + 6], tris[ti * 9 + 7], tris[ti * 9 + 8],
                        );
                        if d2 < best {
                            best = d2;
                            best_tri = ti as u32;
                        }
                        t += 1usize;
                    }
                } else {
                    stack[sp] = links[node * 3];
                    sp = sp + 1usize;
                    stack[sp] = links[node * 3 + 1];
                    sp = sp + 1usize;
                }
            }
        }
        dist[p] = best.sqrt();
        tri[p] = best_tri;
    }
}

struct Bvh {
    bounds: Vec<f32>,
    links: Vec<u32>,
    /// Triangle ids in BVH order, so a leaf's triangle range is contiguous.
    order: Vec<usize>,
    /// The triangle soup in BVH order, which is what the kernel indexes.
    triangles: Vec<[f32; 9]>,
}

fn build_bvh(tris: &[[f32; 9]]) -> Bvh {
    let mut indices: Vec<usize> = (0..tris.len()).collect();
    let mut bvh = Bvh {
        bounds: Vec::new(),
        links: Vec::new(),
        order: Vec::new(),
        triangles: Vec::new(),
    };
    let root = build_node(&mut indices, 0, tris, &mut bvh);
    debug_assert_eq!(root, 0);
    bvh.triangles = indices.iter().map(|&i| tris[i]).collect();
    bvh.order = indices;
    bvh
}

/// `offset` is where this node's slice starts in the final BVH-order permutation, so a leaf can
/// name a contiguous triangle range after the host reorders the soup.
fn build_node(indices: &mut [usize], offset: usize, tris: &[[f32; 9]], bvh: &mut Bvh) -> u32 {
    let node = (bvh.links.len() / 3) as u32;
    bvh.links.extend_from_slice(&[0, 0, 0]);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    let mut clo = [f32::INFINITY; 3];
    let mut chi = [f32::NEG_INFINITY; 3];
    for &t in indices.iter() {
        let mut centroid = [0.0f32; 3];
        for v in 0..3 {
            for k in 0..3 {
                let value = tris[t][v * 3 + k];
                lo[k] = lo[k].min(value);
                hi[k] = hi[k].max(value);
                centroid[k] += value / 3.0;
            }
        }
        for k in 0..3 {
            clo[k] = clo[k].min(centroid[k]);
            chi[k] = chi[k].max(centroid[k]);
        }
    }
    bvh.bounds.extend_from_slice(&[lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]);

    if indices.len() <= LEAF_SIZE {
        bvh.links[(node * 3) as usize] = offset as u32;
        bvh.links[(node * 3) as usize + 2] = indices.len() as u32;
        return node;
    }

    let mut axis = 0usize;
    for k in 1..3 {
        if chi[k] - clo[k] > chi[axis] - clo[axis] {
            axis = k;
        }
    }
    indices.sort_by(|a, b| {
        let ca: f32 = (0..3).map(|v| tris[*a][v * 3 + axis]).sum::<f32>() / 3.0;
        let cb: f32 = (0..3).map(|v| tris[*b][v * 3 + axis]).sum::<f32>() / 3.0;
        ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = indices.len() / 2;
    let (left, right) = indices.split_at_mut(mid);
    let left_id = build_node(left, offset, tris, bvh);
    let right_id = build_node(right, offset + mid, tris, bvh);
    bvh.links[(node * 3) as usize] = left_id;
    bvh.links[(node * 3) as usize + 1] = right_id;
    node
}

fn point_tri_sq_host(p: [f32; 3], t: &[f32; 9], v: usize) -> f32 {
    let a = [t[v], t[v + 1], t[v + 2]];
    let b = [t[v + 3], t[v + 4], t[v + 5]];
    let c = [t[v + 6], t[v + 7], t[v + 8]];
    let sub = |x: [f32; 3], y: [f32; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let dot = |x: [f32; 3], y: [f32; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    let mut q = a;
    let mut set = false;
    if d1 <= 0.0 && d2 <= 0.0 {
        q = a;
        set = true;
    }
    if !set && d3 >= 0.0 && d4 <= d3 {
        q = b;
        set = true;
    }
    let vc = d1 * d4 - d3 * d2;
    if !set && vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let tt = d1 / (d1 - d3);
        q = [a[0] + ab[0] * tt, a[1] + ab[1] * tt, a[2] + ab[2] * tt];
        set = true;
    }
    if !set && d6 >= 0.0 && d5 <= d6 {
        q = c;
        set = true;
    }
    let vb = d5 * d2 - d1 * d6;
    if !set && vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let tt = d2 / (d2 - d6);
        q = [a[0] + ac[0] * tt, a[1] + ac[1] * tt, a[2] + ac[2] * tt];
        set = true;
    }
    let va = d3 * d6 - d5 * d4;
    let e = (d4 - d3) + (d5 - d6);
    if !set && va <= 0.0 && e >= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let tt = (d4 - d3) / e;
        q = [b[0] + (c[0] - b[0]) * tt, b[1] + (c[1] - b[1]) * tt, b[2] + (c[2] - b[2]) * tt];
        set = true;
    }
    if !set {
        let denom = va + vb + vc;
        let vv = vb / denom;
        let ww = vc / denom;
        q = [a[0] + ab[0] * vv + ac[0] * ww, a[1] + ab[1] * vv + ac[1] * ww, a[2] + ab[2] * vv + ac[2] * ww];
    }
    let d = sub(p, q);
    dot(d, d)
}

fn brute_force(points: &[[f32; 3]], tris: &[[f32; 9]]) -> (Vec<f32>, Vec<u32>) {
    let mut dist = Vec::with_capacity(points.len());
    let mut tri = Vec::with_capacity(points.len());
    for p in points {
        let mut best = f32::INFINITY;
        let mut best_tri = u32::MAX;
        for (i, t) in tris.iter().enumerate() {
            let d2 = point_tri_sq_host(*p, t, 0);
            if d2 < best {
                best = d2;
                best_tri = i as u32;
            }
        }
        dist.push(best.sqrt());
        tri.push(best_tri);
    }
    (dist, tri)
}

fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*state >> 33) as f32) / (u32::MAX as f32)
}

fn soup(count: usize, seed: u64) -> Vec<[f32; 9]> {
    let mut state = seed;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let base = [
            lcg(&mut state) * 2.0 - 1.0,
            lcg(&mut state) * 2.0 - 1.0,
            lcg(&mut state) * 2.0 - 1.0,
        ];
        let mut tri = [0f32; 9];
        for v in 0..3 {
            for k in 0..3 {
                tri[v * 3 + k] = base[k] + lcg(&mut state) * 0.3;
            }
        }
        out.push(tri);
    }
    out
}

fn queries(count: usize, seed: u64) -> Vec<[f32; 3]> {
    let mut state = seed;
    (0..count)
        .map(|_| [lcg(&mut state) * 3.0 - 1.0, lcg(&mut state) * 3.0 - 1.0, lcg(&mut state) * 3.0 - 1.0])
        .collect()
}

fn run_case(
    client: &Client,
    label: &str,
    tris: &[[f32; 9]],
    points: &[[f32; 3]],
) -> Result<(String, f32, usize), Failure> {
    let bvh = build_bvh(tris);
    let (want_dist, want_tri) = brute_force(points, tris);

    let tri_flat: Vec<f32> = bvh.triangles.iter().flatten().copied().collect();
    let point_flat: Vec<f32> = points.iter().flatten().copied().collect();
    let n_points = points.len();

    let bounds = upload_f32(client, &bvh.bounds);
    let links = upload_u32(client, &bvh.links);
    let tri_buf = upload_f32(client, &tri_flat);
    let point_buf = upload_f32(client, &point_flat);
    let dist_buf = empty_f32(client, n_points);
    let tri_out = empty_u32(client, n_points);

    let dim = n_points.min(units(client)).min(64).max(1);
    let cubes = n_points.div_ceil(dim);
    for _ in 0..2 {
        bvh_query::launch(
            client,
            CubeCount::new_1d(cubes as u32),
            CubeDim::new_1d(dim as u32),
            // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
            // client with exactly the element count passed here, and the launch indexes each
            // binding only within that declared length; cloning the handle keeps it alive.
            unsafe { BufferArg::from_raw_parts(bounds.clone(), bvh.bounds.len()) },
            // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
            // client with exactly the element count passed here, and the launch indexes each
            // binding only within that declared length; cloning the handle keeps it alive.
            unsafe { BufferArg::from_raw_parts(links.clone(), bvh.links.len()) },
            // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
            // client with exactly the element count passed here, and the launch indexes each
            // binding only within that declared length; cloning the handle keeps it alive.
            unsafe { BufferArg::from_raw_parts(tri_buf.clone(), tri_flat.len()) },
            // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
            // client with exactly the element count passed here, and the launch indexes each
            // binding only within that declared length; cloning the handle keeps it alive.
            unsafe { BufferArg::from_raw_parts(point_buf.clone(), point_flat.len()) },
            // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
            // client with exactly the element count passed here, and the launch indexes each
            // binding only within that declared length; cloning the handle keeps it alive.
            unsafe { BufferArg::from_raw_parts(dist_buf.clone(), n_points) },
            // SAFETY: UB category 13 (CubeCL binding contract). Each handle was created by this
            // client with exactly the element count passed here, and the launch indexes each
            // binding only within that declared length; cloning the handle keeps it alive.
            unsafe { BufferArg::from_raw_parts(tri_out.clone(), n_points) },
        );
    }
    let got_dist = read_f32(client, &dist_buf)?;
    let got_tri = read_u32(client, &tri_out)?;

    let mut worst = 0.0f32;
    let mut worst_at = 0usize;
    let mut over_tol = 0usize;
    let mut index_mismatch = 0usize;
    for i in 0..n_points {
        // The kernel names triangles in BVH order; map back to soup order.
        let got_tri = bvh.order[got_tri[i] as usize];
        let dev = (got_dist[i] - want_dist[i]).abs();
        if dev > worst {
            worst = dev;
            worst_at = i;
        }
        if dev > 1e-4 {
            over_tol += 1;
        }
        if got_dist[i] < 1e-3 && want_dist[i] < 1e-3 && got_tri != want_tri[i] as usize {
            index_mismatch += 1;
        }
    }
    let note = if worst > 1e-4 || index_mismatch != 0 {
        format!(
            "{label}: {over_tol}/{n_points} queries deviate, worst {worst:.6} at point {:?} (got {:?}, want {:?}), {index_mismatch} nearest-triangle mismatches;",
            points[worst_at], got_dist[worst_at], want_dist[worst_at]
        )
    } else {
        format!("{label}: {n_points} queries, worst {worst:.3e}, no mismatches;")
    };
    Ok((note, worst, bvh.links.len() / 3))
}

fn describe(case: (String, f32, usize)) -> String {
    format!("{} (worst {:.3e}, {} nodes)", case.0, case.1, case.2)
}

pub fn run(client: &Client) -> Probe {
    let tris = soup(256, 0x5eed_1234);
    let pts = queries(128, 0xabc_def01);
    let large = run_case(client, "256-triangle soup", &tris, &pts);

    let single = soup(1, 0x42);
    let single_pts = queries(16, 0x99);
    let one = run_case(client, "1-triangle soup", &single, &single_pts);

    match (large, one) {
        (Ok(a), Ok(b)) => Ok(format!(
            "stackless BVH traversal: {} {}",
            a.0, b.0
        )),
        (a, b) => {
            let left = match a {
                Ok(case) => describe(case),
                Err(Failure::Unsupported(err)) => format!("UNSUPPORTED {err}"),
                Err(Failure::Failed(detail)) => detail,
            };
            let right = match b {
                Ok(case) => describe(case),
                Err(Failure::Unsupported(err)) => format!("UNSUPPORTED {err}"),
                Err(Failure::Failed(detail)) => detail,
            };
            Err(failed(format!("{left} | {right}")))
        }
    }
}
