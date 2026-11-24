//! Real-time (exhaustive) correlative scan matcher
//! (`real_time_correlative_scan_matcher_2d.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use super::*;
use crate::geometry::Pose2;
use crate::grid::ProbabilityGrid;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtcsmOptions {
    pub linear_search_window: f64,
    pub angular_search_window: f64,
    pub translation_delta_cost_weight: f64,
    pub rotation_delta_cost_weight: f64,
}

impl Default for RtcsmOptions {
    fn default() -> Self {
        Self {
            linear_search_window: 0.1,
            angular_search_window: 20f64.to_radians(),
            translation_delta_cost_weight: 0.1,
            rotation_delta_cost_weight: 0.1,
        }
    }
}

/// Returns `(pose, score)`; ties keep the first maximum like `std::max_element`.
pub fn rtcsm_match(
    o: &RtcsmOptions,
    initial: &Pose2,
    points: &[[f32; 2]],
    grid: &ProbabilityGrid,
) -> (Pose2, f32) {
    let rotated = rotate_points(points, initial.theta as f32);
    let sp = SearchParameters::new(
        o.linear_search_window,
        o.angular_search_window,
        &rotated,
        grid.limits().resolution,
    );
    let scans = generate_rotated_scans(&rotated, &sp);
    let disc = discretize_scans(grid.limits(), &scans, [initial.x as f32, initial.y as f32]);
    let mut best: Option<Candidate> = None;
    for si in 0..sp.num_scans {
        let b = sp.linear_bounds[si as usize];
        let scan = &disc[si as usize];
        for xo in b.min_x..=b.max_x {
            for yo in b.min_y..=b.max_y {
                let mut c = Candidate::new(si, xo, yo, &sp);
                let mut s = 0.0f32;
                for cell in scan {
                    s += grid.probability([cell[0] + xo, cell[1] + yo]);
                }
                s /= scan.len() as f32;
                let pen = (c.x.hypot(c.y) * o.translation_delta_cost_weight
                    + c.orientation.abs() * o.rotation_delta_cost_weight)
                    .powi(2);
                c.score = (s as f64 * (-pen).exp()) as f32;
                if best.is_none_or(|b| c.score > b.score) {
                    best = Some(c);
                }
            }
        }
    }
    let b = best.expect("at least one candidate");
    (
        Pose2::new(
            initial.x + b.x,
            initial.y + b.y,
            crate::geometry::normalize_angle(initial.theta + b.orientation),
        ),
        b.score,
    )
}
