//! Branch-and-bound correlative scan matcher with precomputation grids
//! (`fast_correlative_scan_matcher_2d.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use super::*;
use crate::geometry::{normalize_angle, Pose2};
use crate::grid::ProbabilityGrid;
use crate::probability::{round_to_int_f32, MAX_CORRESPONDENCE_COST, MIN_CORRESPONDENCE_COST};
use std::collections::VecDeque;

/// A pose with its match score.
pub type Scored = (Pose2, f32);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastCsmOptions {
    pub linear_search_window: f64,
    pub angular_search_window: f64,
    pub branch_and_bound_depth: i32,
}

impl Default for FastCsmOptions {
    fn default() -> Self {
        Self {
            linear_search_window: 7.0,
            angular_search_window: 30f64.to_radians(),
            branch_and_bound_depth: 7,
        }
    }
}

#[derive(Default)]
struct SlidingWindowMaximum(VecDeque<f32>);

impl SlidingWindowMaximum {
    fn add(&mut self, v: f32) {
        while self.0.back().is_some_and(|&b| v > b) {
            self.0.pop_back();
        }
        self.0.push_back(v);
    }
    fn remove(&mut self, v: f32) {
        if self.0.front() == Some(&v) {
            self.0.pop_front();
        }
    }
    fn max(&self) -> f32 {
        *self.0.front().expect("non-empty window")
    }
}

pub struct PrecomputationGrid {
    offset: [i32; 2],
    wide_x: i32,
    wide_y: i32,
    min_score: f32,
    max_score: f32,
    cells: Vec<u8>,
}

impl PrecomputationGrid {
    pub fn new(grid: &ProbabilityGrid, width: i32, inter: &mut Vec<f32>) -> Self {
        let l = grid.limits();
        let (nx, ny) = (l.num_x, l.num_y);
        let wide_x = nx + width - 1;
        let wide_y = ny + width - 1;
        let min_score = 1.0 - MAX_CORRESPONDENCE_COST;
        let max_score = 1.0 - MIN_CORRESPONDENCE_COST;
        let mut cells = vec![0u8; (wide_x * wide_y) as usize];
        let stride = wide_x;
        inter.clear();
        inter.resize((wide_x * ny) as usize, 0.0);
        let v = |x: i32, y: i32| 1.0 - grid.correspondence_cost([x, y]).abs();
        for y in 0..ny {
            let mut w = SlidingWindowMaximum::default();
            w.add(v(0, y));
            for x in (-width + 1)..0 {
                inter[(x + width - 1 + y * stride) as usize] = w.max();
                if x + width < nx {
                    w.add(v(x + width, y));
                }
            }
            for x in 0..(nx - width).max(0) {
                inter[(x + width - 1 + y * stride) as usize] = w.max();
                w.remove(v(x, y));
                w.add(v(x + width, y));
            }
            for x in (nx - width).max(0)..nx {
                inter[(x + width - 1 + y * stride) as usize] = w.max();
                w.remove(v(x, y));
            }
        }
        let cv = |p: f32| -> u8 {
            let c = round_to_int_f32((p - min_score) * (255.0 / (max_score - min_score)));
            c.clamp(0, 255) as u8
        };
        for x in 0..wide_x {
            let mut w = SlidingWindowMaximum::default();
            w.add(inter[x as usize]);
            for y in (-width + 1)..0 {
                cells[(x + (y + width - 1) * stride) as usize] = cv(w.max());
                if y + width < ny {
                    w.add(inter[(x + (y + width) * stride) as usize]);
                }
            }
            for y in 0..(ny - width).max(0) {
                cells[(x + (y + width - 1) * stride) as usize] = cv(w.max());
                w.remove(inter[(x + y * stride) as usize]);
                w.add(inter[(x + (y + width) * stride) as usize]);
            }
            for y in (ny - width).max(0)..ny {
                cells[(x + (y + width - 1) * stride) as usize] = cv(w.max());
                w.remove(inter[(x + y * stride) as usize]);
            }
        }
        Self {
            offset: [-width + 1, -width + 1],
            wide_x,
            wide_y,
            min_score,
            max_score,
            cells,
        }
    }

    #[inline]
    pub fn value(&self, c: Cell) -> i32 {
        let lx = c[0] - self.offset[0];
        let ly = c[1] - self.offset[1];
        if (lx as u32) >= self.wide_x as u32 || (ly as u32) >= self.wide_y as u32 {
            return 0;
        }
        self.cells[(lx + ly * self.wide_x) as usize] as i32
    }

    #[inline]
    pub fn to_score(&self, v: f32) -> f32 {
        self.min_score + v * ((self.max_score - self.min_score) / 255.0)
    }
}

/// Matcher for one (finished) submap grid.
pub struct FastCorrelativeScanMatcher {
    pub options: FastCsmOptions,
    limits: crate::grid::MapLimits,
    grids: Vec<PrecomputationGrid>,
}

impl FastCorrelativeScanMatcher {
    pub fn new(grid: &ProbabilityGrid, options: FastCsmOptions) -> Self {
        assert!(options.branch_and_bound_depth >= 1);
        let mut inter = Vec::new();
        let grids = (0..options.branch_and_bound_depth)
            .map(|i| PrecomputationGrid::new(grid, 1 << i, &mut inter))
            .collect();
        Self {
            options,
            limits: *grid.limits(),
            grids,
        }
    }

    fn max_depth(&self) -> i32 {
        self.grids.len() as i32 - 1
    }

    /// Search around `initial` within the configured windows.
    pub fn match_pose(
        &self,
        initial: &Pose2,
        points: &[[f32; 2]],
        min_score: f32,
    ) -> Option<(Pose2, f32)> {
        let sp = SearchParameters::new(
            self.options.linear_search_window,
            self.options.angular_search_window,
            points,
            self.limits.resolution,
        );
        self.match_with(sp, initial, points, min_score)
    }

    /// Search over the whole submap and all orientations (global relocalization).
    pub fn match_full_submap(&self, points: &[[f32; 2]], min_score: f32) -> Option<(Pose2, f32)> {
        let sp = SearchParameters::new(
            1e6 * self.limits.resolution,
            std::f64::consts::PI,
            points,
            self.limits.resolution,
        );
        let r = self.limits.resolution;
        let center = Pose2::translation(
            self.limits.max[0] - 0.5 * r * self.limits.num_y as f64,
            self.limits.max[1] - 0.5 * r * self.limits.num_x as f64,
        );
        self.match_with(sp, &center, points, min_score)
    }

    /// Best and best *distinct* full-submap matches: the second is the best candidate at
    /// least `min_separation` metres or `min_angle` radians away from the first (ambiguity
    /// check for global relocalization).
    pub fn match_full_submap_top2(
        &self,
        points: &[[f32; 2]],
        min_score: f32,
        min_separation: f64,
        min_angle: f64,
    ) -> (Option<Scored>, Option<Scored>) {
        let r = self.limits.resolution;
        let center = Pose2::translation(
            self.limits.max[0] - 0.5 * r * self.limits.num_y as f64,
            self.limits.max[1] - 0.5 * r * self.limits.num_x as f64,
        );
        let sp = SearchParameters::new(1e6 * r, std::f64::consts::PI, points, r);
        let best = self.match_with(sp.clone(), &center, points, min_score);
        let Some((bp, _)) = best else {
            return (None, None);
        };
        let excl = Exclusion {
            center,
            best: bp,
            sep: min_separation,
            ang: min_angle,
        };
        let second = self.match_with_exclusion(sp, &center, points, min_score, Some(&excl));
        (best, second)
    }

    pub fn match_with(
        &self,
        sp: SearchParameters,
        initial: &Pose2,
        points: &[[f32; 2]],
        min_score: f32,
    ) -> Option<(Pose2, f32)> {
        self.match_with_exclusion(sp, initial, points, min_score, None)
    }

    fn match_with_exclusion(
        &self,
        mut sp: SearchParameters,
        initial: &Pose2,
        points: &[[f32; 2]],
        min_score: f32,
        excl: Option<&Exclusion>,
    ) -> Option<(Pose2, f32)> {
        let rotated = rotate_points(points, initial.theta as f32);
        let scans = generate_rotated_scans(&rotated, &sp);
        let disc = discretize_scans(&self.limits, &scans, [initial.x as f32, initial.y as f32]);
        sp.shrink_to_fit(&disc, &self.limits);
        let lowest = self.lowest_resolution_candidates(&disc, &sp);
        let best = self.branch_and_bound(
            &disc,
            &sp,
            &lowest,
            self.max_depth(),
            min_score,
            excl.map(|e| (e, initial)),
        );
        (best.score > min_score).then(|| {
            (
                Pose2::new(
                    initial.x + best.x,
                    initial.y + best.y,
                    normalize_angle(initial.theta + best.orientation),
                ),
                best.score,
            )
        })
    }

    fn lowest_resolution_candidates(
        &self,
        disc: &[Vec<Cell>],
        sp: &SearchParameters,
    ) -> Vec<Candidate> {
        let step = 1 << self.max_depth();
        let mut c = Vec::new();
        for si in 0..sp.num_scans {
            let b = sp.linear_bounds[si as usize];
            let mut xo = b.min_x;
            while xo <= b.max_x {
                let mut yo = b.min_y;
                while yo <= b.max_y {
                    c.push(Candidate::new(si, xo, yo, sp));
                    yo += step;
                }
                xo += step;
            }
        }
        self.score_candidates(&self.grids[self.max_depth() as usize], disc, &mut c);
        c
    }

    fn score_candidates(
        &self,
        g: &PrecomputationGrid,
        disc: &[Vec<Cell>],
        cands: &mut [Candidate],
    ) {
        for c in cands.iter_mut() {
            let scan = &disc[c.scan_index as usize];
            let mut sum = 0i32;
            for cell in scan {
                sum += g.value([cell[0] + c.x_index_offset, cell[1] + c.y_index_offset]);
            }
            c.score = g.to_score(sum as f32 / scan.len() as f32);
        }
        // std::sort with std::greater is not stable; ties are broken by a stable sort here
        // (differences only among equal scores).
        cands.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    fn branch_and_bound(
        &self,
        disc: &[Vec<Cell>],
        sp: &SearchParameters,
        cands: &[Candidate],
        depth: i32,
        min_score: f32,
        excl: Option<(&Exclusion, &Pose2)>,
    ) -> Candidate {
        if depth == 0 {
            if let Some((e, init)) = excl {
                // Leaves inside the exclusion zone are not solutions (sorted: first allowed).
                for c in cands {
                    if !e.contains(init, c) {
                        return *c;
                    }
                }
                let mut none = cands[0];
                none.score = f32::NEG_INFINITY;
                return none;
            }
            return cands[0];
        }
        let mut best = Candidate::new(0, 0, 0, sp);
        best.score = min_score;
        for c in cands {
            if c.score <= min_score {
                break;
            }
            let half = 1 << (depth - 1);
            let b = sp.linear_bounds[c.scan_index as usize];
            let mut higher = Vec::with_capacity(4);
            for xoff in [0, half] {
                if c.x_index_offset + xoff > b.max_x {
                    break;
                }
                for yoff in [0, half] {
                    if c.y_index_offset + yoff > b.max_y {
                        break;
                    }
                    higher.push(Candidate::new(
                        c.scan_index,
                        c.x_index_offset + xoff,
                        c.y_index_offset + yoff,
                        sp,
                    ));
                }
            }
            self.score_candidates(&self.grids[(depth - 1) as usize], disc, &mut higher);
            let r = self.branch_and_bound(disc, sp, &higher, depth - 1, best.score, excl);
            if r.score > best.score {
                best = r;
            }
        }
        best
    }
}

struct Exclusion {
    center: Pose2,
    best: Pose2,
    sep: f64,
    ang: f64,
}

impl Exclusion {
    fn contains(&self, init: &Pose2, c: &Candidate) -> bool {
        let _ = self.center;
        let p = Pose2::new(
            init.x + c.x,
            init.y + c.y,
            normalize_angle(init.theta + c.orientation),
        );
        (p.x - self.best.x).hypot(p.y - self.best.y) < self.sep
            && normalize_angle(p.theta - self.best.theta).abs() < self.ang
    }
}
