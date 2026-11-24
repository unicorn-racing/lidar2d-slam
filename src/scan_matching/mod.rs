//! Scan matching (`mapping/internal/2d/scan_matching/`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

pub mod fast_csm;
pub mod nonlinear;
pub mod rtcsm;

use crate::geometry::rotate_points;
use crate::grid::{Cell, MapLimits};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearBounds {
    pub min_x: i32,
    pub max_x: i32,
    pub min_y: i32,
    pub max_y: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchParameters {
    pub num_angular_perturbations: i32,
    pub angular_perturbation_step_size: f64,
    pub resolution: f64,
    pub num_scans: i32,
    pub linear_bounds: Vec<LinearBounds>,
}

impl SearchParameters {
    pub fn new(
        linear_window: f64,
        angular_window: f64,
        points: &[[f32; 2]],
        resolution: f64,
    ) -> Self {
        let mut max_range = 3.0f32 * resolution as f32;
        for p in points {
            max_range = max_range.max((p[0] * p[0] + p[1] * p[1]).sqrt());
        }
        const SAFETY: f64 = 1.0 - 1e-3;
        let mr = max_range as f64;
        let step = SAFETY * (1.0 - resolution * resolution / (2.0 * mr * mr)).acos();
        let num_ang = (angular_window / step).ceil() as i32;
        let num_lin = (linear_window / resolution).ceil() as i32;
        Self::with_counts(num_lin, num_ang, step, resolution)
    }

    pub fn with_counts(num_lin: i32, num_ang: i32, step: f64, resolution: f64) -> Self {
        let num_scans = 2 * num_ang + 1;
        Self {
            num_angular_perturbations: num_ang,
            angular_perturbation_step_size: step,
            resolution,
            num_scans,
            linear_bounds: vec![
                LinearBounds {
                    min_x: -num_lin,
                    max_x: num_lin,
                    min_y: -num_lin,
                    max_y: num_lin
                };
                num_scans as usize
            ],
        }
    }

    /// Restricts the offsets so that each discretised scan stays at least partly in the grid.
    pub fn shrink_to_fit(&mut self, scans: &[Vec<Cell>], limits: &MapLimits) {
        for (b, scan) in self.linear_bounds.iter_mut().zip(scans) {
            let mut minb = [0, 0];
            let mut maxb = [0, 0];
            for c in scan {
                minb[0] = minb[0].min(-c[0]);
                minb[1] = minb[1].min(-c[1]);
                maxb[0] = maxb[0].max(limits.num_x - 1 - c[0]);
                maxb[1] = maxb[1].max(limits.num_y - 1 - c[1]);
            }
            b.min_x = b.min_x.max(minb[0]);
            b.max_x = b.max_x.min(maxb[0]);
            b.min_y = b.min_y.max(minb[1]);
            b.max_y = b.max_y.min(maxb[1]);
        }
    }
}

pub fn generate_rotated_scans(points: &[[f32; 2]], sp: &SearchParameters) -> Vec<Vec<[f32; 2]>> {
    let mut out = Vec::with_capacity(sp.num_scans as usize);
    let mut delta = -(sp.num_angular_perturbations as f64) * sp.angular_perturbation_step_size;
    for _ in 0..sp.num_scans {
        out.push(rotate_points(points, delta as f32));
        delta += sp.angular_perturbation_step_size;
    }
    out
}

pub fn discretize_scans(
    limits: &MapLimits,
    scans: &[Vec<[f32; 2]>],
    t: [f32; 2],
) -> Vec<Vec<Cell>> {
    scans
        .iter()
        .map(|s| {
            s.iter()
                .map(|p| limits.cell_index([p[0] + t[0], p[1] + t[1]]))
                .collect()
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub scan_index: i32,
    pub x_index_offset: i32,
    pub y_index_offset: i32,
    pub x: f64,
    pub y: f64,
    pub orientation: f64,
    pub score: f32,
}

impl Candidate {
    pub fn new(scan_index: i32, xo: i32, yo: i32, sp: &SearchParameters) -> Self {
        Self {
            scan_index,
            x_index_offset: xo,
            y_index_offset: yo,
            x: -yo as f64 * sp.resolution,
            y: -xo as f64 * sp.resolution,
            orientation: (scan_index - sp.num_angular_perturbations) as f64
                * sp.angular_perturbation_step_size,
            score: 0.0,
        }
    }
}
