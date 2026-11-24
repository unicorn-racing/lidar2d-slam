//! Nonlinear least-squares scan matcher on the bicubic-interpolated cost grid
//! (`ceres_scan_matcher_2d.cc`, `occupied_space_cost_function_2d.cc`,
//! `translation_delta_cost_functor_2d.h`, `rotation_delta_cost_functor_2d.h`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.
//
// Ceres is replaced by a small Levenberg–Marquardt on the same residuals (3 parameters):
//   r_i     = w_occ/sqrt(N) * C(bicubic at transformed point i)
//   r_t     = w_t * (x - x_target), w_t * (y - y_target)
//   r_theta = w_r * (theta - theta_initial)
// with Ceres' Catmull-Rom `BiCubicInterpolator` and out-of-grid cost 0.9.
#![allow(clippy::needless_range_loop)] // small fixed-size matrix arithmetic

use crate::geometry::Pose2;
use crate::grid::ProbabilityGrid;
use crate::probability::MAX_CORRESPONDENCE_COST;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlinearOptions {
    pub occupied_space_weight: f64,
    pub translation_weight: f64,
    pub rotation_weight: f64,
    pub max_num_iterations: usize,
}

impl Default for NonlinearOptions {
    fn default() -> Self {
        Self {
            occupied_space_weight: 1.0,
            translation_weight: 10.0,
            rotation_weight: 40.0,
            max_num_iterations: 20,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MatchSummary {
    pub initial_cost: f64,
    pub final_cost: f64,
    pub iterations: usize,
    /// Gauss-Newton information matrix J^T J of the occupied-space term at the solution
    /// (used for degeneracy detection and covariance).
    pub information: [[f64; 3]; 3],
}

#[inline]
fn cubic_hermite(p0: f64, p1: f64, p2: f64, p3: f64, x: f64) -> (f64, f64) {
    let a = 0.5 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3);
    let b = 0.5 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3);
    let c = 0.5 * (-p0 + p2);
    let d = p1;
    (
        d + x * (c + x * (b + x * a)),
        c + x * (2.0 * b + 3.0 * a * x),
    )
}

/// Cost grid value with Cartographer's (row = cell y, column = cell x) adapter.
#[inline]
fn grid_value(g: &ProbabilityGrid, row: i64, col: i64) -> f64 {
    if row < 0 || col < 0 || row >= g.limits().num_y as i64 || col >= g.limits().num_x as i64 {
        return MAX_CORRESPONDENCE_COST as f64;
    }
    g.correspondence_cost([col as i32, row as i32]) as f64
}

/// Ceres `BiCubicInterpolator::Evaluate(r, c)`: value and derivatives along r and c.
pub fn bicubic(g: &ProbabilityGrid, r: f64, c: f64) -> (f64, f64, f64) {
    let row = r.floor() as i64;
    let col = c.floor() as i64;
    let mut f = [0.0; 4];
    let mut df = [0.0; 4];
    for (k, rr) in (row - 1..=row + 2).enumerate() {
        let (v, d) = cubic_hermite(
            grid_value(g, rr, col - 1),
            grid_value(g, rr, col),
            grid_value(g, rr, col + 1),
            grid_value(g, rr, col + 2),
            c - col as f64,
        );
        f[k] = v;
        df[k] = d;
    }
    let (v, dfdr) = cubic_hermite(f[0], f[1], f[2], f[3], r - row as f64);
    let (dfdc, _) = cubic_hermite(df[0], df[1], df[2], df[3], r - row as f64);
    (v, dfdr, dfdc)
}

struct Eval {
    cost: f64,
    jtj: [[f64; 3]; 3],
    jtr: [f64; 3],
    occ_jtj: [[f64; 3]; 3],
}

fn evaluate(
    o: &NonlinearOptions,
    target: [f64; 2],
    theta0: f64,
    pts: &[[f32; 2]],
    g: &ProbabilityGrid,
    p: &[f64; 3],
) -> Eval {
    let l = g.limits();
    let res = l.resolution;
    let scale = o.occupied_space_weight / (pts.len() as f64).sqrt();
    let (s, c) = p[2].sin_cos();
    let mut e = Eval {
        cost: 0.0,
        jtj: [[0.0; 3]; 3],
        jtr: [0.0; 3],
        occ_jtj: [[0.0; 3]; 3],
    };
    let add = |e: &mut Eval, r: f64, j: [f64; 3], occ: bool| {
        e.cost += 0.5 * r * r;
        for a in 0..3 {
            e.jtr[a] += j[a] * r;
            for b in 0..3 {
                e.jtj[a][b] += j[a] * j[b];
                if occ {
                    e.occ_jtj[a][b] += j[a] * j[b];
                }
            }
        }
    };
    for q in pts {
        let (px, py) = (q[0] as f64, q[1] as f64);
        let wx = c * px - s * py + p[0];
        let wy = s * px + c * py + p[1];
        let rr = (l.max[0] - wx) / res - 0.5;
        let cc = (l.max[1] - wy) / res - 0.5;
        let (v, dr, dc) = bicubic(g, rr, cc);
        let dwx_dt = -s * px - c * py;
        let dwy_dt = c * px - s * py;
        // dr/dwx = -1/res, dc/dwy = -1/res
        let j = [
            -dr / res * scale,
            -dc / res * scale,
            (-dr * dwx_dt - dc * dwy_dt) / res * scale,
        ];
        add(&mut e, scale * v, j, true);
    }
    add(
        &mut e,
        o.translation_weight * (p[0] - target[0]),
        [o.translation_weight, 0.0, 0.0],
        false,
    );
    add(
        &mut e,
        o.translation_weight * (p[1] - target[1]),
        [0.0, o.translation_weight, 0.0],
        false,
    );
    add(
        &mut e,
        o.rotation_weight * (p[2] - theta0),
        [0.0, 0.0, o.rotation_weight],
        false,
    );
    e
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1e-300 || !det.is_finite() {
        return None;
    }
    let mut x = [0.0; 3];
    for (k, xk) in x.iter_mut().enumerate() {
        let mut m = a;
        for r in 0..3 {
            m[r][k] = b[r];
        }
        let d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        *xk = d / det;
    }
    Some(x)
}

/// Refines `initial` (translation prior at `target_translation`, rotation prior at
/// `initial.theta`) against `grid`.
pub fn nonlinear_match(
    o: &NonlinearOptions,
    target_translation: [f64; 2],
    initial: &Pose2,
    points: &[[f32; 2]],
    grid: &ProbabilityGrid,
) -> (Pose2, MatchSummary) {
    nonlinear_match_with_priors(o, target_translation, initial.theta, initial, points, grid)
}

/// As [`nonlinear_match`] with the rotation prior anchored at `target_theta` instead of the
/// initial value.
pub fn nonlinear_match_with_priors(
    o: &NonlinearOptions,
    target_translation: [f64; 2],
    target_theta: f64,
    initial: &Pose2,
    points: &[[f32; 2]],
    grid: &ProbabilityGrid,
) -> (Pose2, MatchSummary) {
    let theta0 = initial.theta + crate::geometry::normalize_angle(target_theta - initial.theta);
    let mut p = [initial.x, initial.y, initial.theta];
    let mut e = evaluate(o, target_translation, theta0, points, grid, &p);
    let mut summary = MatchSummary {
        initial_cost: e.cost,
        ..Default::default()
    };
    // Ceres LM defaults: initial trust region radius 1e4, function tolerance 1e-6,
    // gradient tolerance 1e-10, parameter tolerance 1e-8.
    let mut radius = 1e4;
    let mut nu = 2.0;
    for it in 0..o.max_num_iterations {
        summary.iterations = it + 1;
        let gmax = e.jtr.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if gmax < 1e-10 {
            break;
        }
        let mut a = e.jtj;
        for (k, row) in a.iter_mut().enumerate() {
            row[k] += row[k].clamp(1e-6, 1e32) / radius;
        }
        let Some(d) = solve3(a, [-e.jtr[0], -e.jtr[1], -e.jtr[2]]) else {
            break;
        };
        let pn = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
        let en = evaluate(o, target_translation, theta0, points, grid, &pn);
        // Predicted decrease of the linear model.
        let mut model = 0.0;
        for k in 0..3 {
            let mut jd = 0.0;
            for m in 0..3 {
                jd += e.jtj[k][m] * d[m];
            }
            model -= d[k] * e.jtr[k] + 0.5 * d[k] * jd;
        }
        let actual = e.cost - en.cost;
        let rho = if model > 0.0 { actual / model } else { -1.0 };
        if rho > 1e-3 && en.cost.is_finite() {
            let step_norm = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            let pnorm = p.iter().map(|v| v * v).sum::<f64>().sqrt();
            let rel = actual / e.cost.max(1e-300);
            p = pn;
            e = en;
            radius /= (1.0f64 / 3.0).max(1.0 - (2.0 * rho - 1.0).powi(3));
            radius = radius.min(1e16);
            nu = 2.0;
            if rel.abs() < 1e-6 || step_norm < 1e-8 * (pnorm + 1e-8) {
                break;
            }
        } else {
            radius /= nu;
            nu *= 2.0;
            if radius < 1e-32 {
                break;
            }
        }
    }
    summary.final_cost = e.cost;
    summary.information = e.occ_jtj;
    (Pose2::new(p[0], p[1], p[2]), summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::MapLimits;
    use crate::inserter::ProbabilityGridInserter;
    use crate::range_data::RangeData;

    fn wall_grid() -> (ProbabilityGrid, Vec<[f32; 2]>) {
        // An L-shaped corner seen from the origin.
        let mut pts = Vec::new();
        for i in 0..60 {
            pts.push([2.025, -1.5 + i as f32 * 0.05]);
            pts.push([-1.0 + i as f32 * 0.05, 1.525]);
        }
        let mut g = ProbabilityGrid::new(MapLimits::new(0.05, [5.0, 5.0], 200, 200));
        let ins = ProbabilityGridInserter::new(0.55, 0.49, true);
        let rd = RangeData {
            origin: [0.0, 0.0],
            returns: pts.clone(),
            misses: vec![],
        };
        for _ in 0..20 {
            ins.insert(&rd, &mut g);
        }
        (g, pts)
    }

    #[test]
    fn recovers_small_offset() {
        let (g, pts) = wall_grid();
        let o = NonlinearOptions {
            translation_weight: 1e-3,
            rotation_weight: 1e-3,
            ..Default::default()
        };
        let start = Pose2::new(0.04, -0.03, 0.02);
        let (p, s) = nonlinear_match(&o, [start.x, start.y], &start, &pts, &g);
        assert!(s.final_cost < s.initial_cost);
        assert!(
            p.x.abs() < 0.01 && p.y.abs() < 0.01 && p.theta.abs() < 0.005,
            "{p:?}"
        );
    }

    #[test]
    fn bicubic_interpolates_grid_values() {
        let (g, _) = wall_grid();
        // At integer coordinates, the interpolant equals the cell value.
        let (v, _, _) = bicubic(&g, 37.0, 81.0);
        assert!((v - g.correspondence_cost([81, 37]) as f64).abs() < 1e-6);
    }

    #[test]
    fn rtcsm_and_fast_csm_find_offset() {
        use crate::scan_matching::fast_csm::{FastCorrelativeScanMatcher, FastCsmOptions};
        use crate::scan_matching::rtcsm::{rtcsm_match, RtcsmOptions};
        let (g, pts) = wall_grid();
        let start = Pose2::new(0.08, -0.06, 0.05);
        let (p, score) = rtcsm_match(
            &RtcsmOptions {
                translation_delta_cost_weight: 0.0,
                rotation_delta_cost_weight: 0.0,
                ..Default::default()
            },
            &start,
            &pts,
            &g,
        );
        assert!(score > 0.5);
        // Angular step = 0.999*acos(1 - r^2/(2 d_max^2)) ~ 0.019 rad here.
        assert!(
            p.x.abs() <= 0.03 && p.y.abs() <= 0.03 && p.theta.abs() < 0.02,
            "{p:?}"
        );
        let f = FastCorrelativeScanMatcher::new(
            &g,
            FastCsmOptions {
                linear_search_window: 1.0,
                ..Default::default()
            },
        );
        let (p2, s2) = f
            .match_pose(&Pose2::new(0.5, 0.3, 0.2), &pts, 0.5)
            .expect("match");
        assert!(s2 > 0.5);
        assert!(
            p2.x.abs() <= 0.03 && p2.y.abs() <= 0.03 && p2.theta.abs() < 0.02,
            "{p2:?}"
        );
    }
}

/// Occupied-space information of a scan at `pose` on `grid` (Cartographer's weighting:
/// residuals scaled by 1/sqrt(N)), with the mean squared cost (per-point residual variance).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanInformation {
    pub information: [[f64; 3]; 3],
    pub mean_sq_cost: f64,
    pub n: usize,
}

pub fn scan_information(
    points: &[[f32; 2]],
    grid: &ProbabilityGrid,
    pose: &Pose2,
) -> ScanInformation {
    let o = NonlinearOptions {
        translation_weight: 0.0,
        rotation_weight: 0.0,
        ..Default::default()
    };
    let p = [pose.x, pose.y, pose.theta];
    let e = evaluate(&o, [pose.x, pose.y], pose.theta, points, grid, &p);
    ScanInformation {
        information: e.occ_jtj,
        mean_sq_cost: 2.0 * e.cost,
        n: points.len(),
    }
}
