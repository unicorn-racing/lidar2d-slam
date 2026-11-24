//! Sparse pose adjustment for 2D pose graphs
//! (residuals of `optimization/cost_functions/spa_cost_function_2d.cc`, problem layout of
//! `optimization/optimization_problem_2d.cc`), solved with our own Levenberg–Marquardt and
//! block Cholesky instead of Ceres.
#![allow(clippy::needless_range_loop)] // 3×3 block arithmetic reads clearer with indices
                                       // Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use super::sparse::{BlockMatrix, B3};
use crate::geometry::{normalize_angle, Pose2};

/// One relative-pose residual between variables `a` (start) and `b` (end):
/// `e = w ⊙ (z - h(a, b))`, `h = [R(a)^T (t_b - t_a), θ_b - θ_a]`.
#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub z: Pose2,
    pub translation_weight: f64,
    pub rotation_weight: f64,
    /// Huber scale on the weighted residual norm (Ceres `HuberLoss(a)`), 0 = none.
    pub huber: f64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SolveSummary {
    pub iterations: usize,
    pub initial_cost: f64,
    pub final_cost: f64,
}

fn residual(e: &Edge, a: &Pose2, b: &Pose2) -> ([f64; 3], B3, B3) {
    let (s, c) = a.theta.sin_cos();
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let wt = e.translation_weight;
    let wr = e.rotation_weight;
    let r = [
        wt * (e.z.x - (c * dx + s * dy)),
        wt * (e.z.y - (-s * dx + c * dy)),
        wr * normalize_angle(e.z.theta - (b.theta - a.theta)),
    ];
    // Analytical Jacobians (AnalyticalSpaCostFunction2D).
    let ja = [
        [wt * c, wt * s, wt * (s * dx - c * dy)],
        [-wt * s, wt * c, wt * (c * dx + s * dy)],
        [0.0, 0.0, wr],
    ];
    let jb = [
        [-wt * c, -wt * s, 0.0],
        [wt * s, -wt * c, 0.0],
        [0.0, 0.0, -wr],
    ];
    (r, ja, jb)
}

/// Huber: `ρ(s) = s` for `s <= a²`, else `2a√s - a²` (Ceres); returns `(ρ, ρ')`.
fn huber(s: f64, a: f64) -> (f64, f64) {
    if a <= 0.0 || s <= a * a {
        (s, 1.0)
    } else {
        let r = s.sqrt();
        (2.0 * a * r - a * a, a / r)
    }
}

fn cost(poses: &[Pose2], edges: &[Edge]) -> f64 {
    edges
        .iter()
        .map(|e| {
            let (r, _, _) = residual(e, &poses[e.a], &poses[e.b]);
            0.5 * huber(r[0] * r[0] + r[1] * r[1] + r[2] * r[2], e.huber).0
        })
        .sum()
}

fn jt_j(j1: &B3, w: f64, j2: &B3) -> B3 {
    let mut h = [[0.0; 3]; 3];
    for x in 0..3 {
        for y in 0..3 {
            h[x][y] = w * (j1[0][x] * j2[0][y] + j1[1][x] * j2[1][y] + j1[2][x] * j2[2][y]);
        }
    }
    h
}

/// Minimises the sum of edge costs over `poses`; `fixed[i]` poses are constant.
pub fn solve(
    poses: &mut [Pose2],
    fixed: &[bool],
    edges: &[Edge],
    max_iterations: usize,
) -> SolveSummary {
    let n = poses.len();
    // Variable index per pose (fixed poses are not variables).
    let mut var = vec![usize::MAX; n];
    let mut nv = 0;
    for i in 0..n {
        if !fixed[i] {
            var[i] = nv;
            nv += 1;
        }
    }
    let mut sum = SolveSummary {
        initial_cost: cost(poses, edges),
        ..Default::default()
    };
    sum.final_cost = sum.initial_cost;
    if nv == 0 || edges.is_empty() {
        return sum;
    }
    let mut lambda = 1e-4;
    let mut cur = sum.initial_cost;
    for it in 0..max_iterations {
        sum.iterations = it + 1;
        let mut h = BlockMatrix::new(nv);
        let mut g = vec![[0.0; 3]; nv];
        for e in edges {
            let (r, ja, jb) = residual(e, &poses[e.a], &poses[e.b]);
            let (_, w) = huber(r[0] * r[0] + r[1] * r[1] + r[2] * r[2], e.huber);
            let (va, vb) = (var[e.a], var[e.b]);
            for (v, j) in [(va, &ja), (vb, &jb)] {
                if v == usize::MAX {
                    continue;
                }
                h.add(v, v, &jt_j(j, w, j));
                for x in 0..3 {
                    g[v][x] += w * (j[0][x] * r[0] + j[1][x] * r[1] + j[2][x] * r[2]);
                }
            }
            if va != usize::MAX && vb != usize::MAX && va != vb {
                h.add(
                    va.max(vb),
                    va.min(vb),
                    &if va > vb {
                        jt_j(&ja, w, &jb)
                    } else {
                        jt_j(&jb, w, &ja)
                    },
                );
            }
        }
        let gmax = g
            .iter()
            .flat_map(|v| v.iter())
            .fold(0.0f64, |m, v| m.max(v.abs()));
        if gmax < 1e-10 {
            break;
        }
        let mut accepted = false;
        for _ in 0..10 {
            let mut hl = h.clone();
            for d in hl.diag.iter_mut() {
                for k in 0..3 {
                    d[k][k] += lambda * d[k][k].max(1e-6);
                }
            }
            let rhs: Vec<[f64; 3]> = g.iter().map(|v| [-v[0], -v[1], -v[2]]).collect();
            let Some(dx) = hl.solve(&rhs) else {
                lambda *= 10.0;
                continue;
            };
            let mut trial = poses.to_vec();
            for i in 0..n {
                if var[i] != usize::MAX {
                    let d = dx[var[i]];
                    trial[i] = Pose2::new(
                        trial[i].x + d[0],
                        trial[i].y + d[1],
                        normalize_angle(trial[i].theta + d[2]),
                    );
                }
            }
            let c = cost(&trial, edges);
            if c < cur {
                let rel = (cur - c) / cur.max(1e-300);
                poses.copy_from_slice(&trial);
                cur = c;
                lambda = (lambda / 3.0).max(1e-12);
                accepted = true;
                if rel < 1e-6 {
                    sum.final_cost = cur;
                    return sum;
                }
                break;
            }
            lambda *= 4.0;
        }
        if !accepted {
            break;
        }
    }
    sum.final_cost = cur;
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_a_square_loop() {
        // 4 poses around a unit square with odometry drift; a loop edge 3 -> 0 fixes it.
        use std::f64::consts::{FRAC_PI_2, PI};
        let truth = [
            Pose2::new(0.0, 0.0, 0.0),
            Pose2::new(1.0, 0.0, FRAC_PI_2),
            Pose2::new(1.0, 1.0, PI),
            Pose2::new(0.0, 1.0, -FRAC_PI_2),
        ];
        let mut edges = Vec::new();
        for i in 0..3 {
            edges.push(Edge {
                a: i,
                b: i + 1,
                z: truth[i].between(&truth[i + 1]),
                translation_weight: 1.0,
                rotation_weight: 1.0,
                huber: 0.0,
            });
        }
        edges.push(Edge {
            a: 3,
            b: 0,
            z: truth[3].between(&truth[0]),
            translation_weight: 1.0,
            rotation_weight: 1.0,
            huber: 0.0,
        });
        let mut poses = vec![
            truth[0],
            Pose2::new(1.1, 0.1, 1.6),
            Pose2::new(1.2, 1.1, 3.0),
            Pose2::new(0.1, 1.2, -1.4),
        ];
        let s = solve(&mut poses, &[true, false, false, false], &edges, 50);
        assert!(s.final_cost < 1e-12, "{s:?}");
        for (p, t) in poses.iter().zip(&truth) {
            assert!((p.x - t.x).abs() < 1e-6 && (p.y - t.y).abs() < 1e-6);
        }
    }

    #[test]
    fn huber_downweights_outlier() {
        let mut edges = vec![Edge {
            a: 0,
            b: 1,
            z: Pose2::new(1.0, 0.0, 0.0),
            translation_weight: 100.0,
            rotation_weight: 100.0,
            huber: 0.0,
        }];
        // Wrong loop closure with Huber.
        edges.push(Edge {
            a: 0,
            b: 1,
            z: Pose2::new(3.0, 0.0, 0.0),
            translation_weight: 10.0,
            rotation_weight: 10.0,
            huber: 1.0,
        });
        let mut poses = vec![Pose2::IDENTITY, Pose2::new(1.0, 0.0, 0.0)];
        solve(&mut poses, &[true, false], &edges, 50);
        assert!((poses[1].x - 1.0).abs() < 0.01, "{:?}", poses[1]);
    }
}
