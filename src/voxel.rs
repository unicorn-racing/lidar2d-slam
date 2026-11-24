//! Randomised voxel filter and adaptive voxel filter (`sensor/internal/voxel_filter.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.
//
// Cartographer keeps one random point per voxel (reservoir sampling with a default-seeded
// `std::minstd_rand0`). The generator and libstdc++'s `uniform_int_distribution` are
// reproduced so the kept points match the C++ selection.

use crate::probability::round_to_int_f32;
use std::collections::HashMap;

/// `std::minstd_rand0` (Park–Miller, a = 16807, m = 2^31 - 1), default seed 1.
struct MinStdRand0(u64);

impl MinStdRand0 {
    const M: u64 = 2_147_483_647;
    fn new() -> Self {
        Self(1)
    }
    fn next(&mut self) -> u64 {
        self.0 = (self.0 * 16807) % Self::M;
        self.0
    }
    /// libstdc++ `uniform_int_distribution<int>(a, b)` for a URNG of range [1, m-1]
    /// (down-scaling path with rejection).
    fn uniform(&mut self, a: u64, b: u64) -> u64 {
        let urngmin = 1u64;
        let urngrange = Self::M - 1 - urngmin;
        let urange = b - a;
        debug_assert!(urngrange > urange);
        let uerange = urange + 1;
        let scaling = urngrange / uerange;
        let past = uerange * scaling;
        loop {
            let r = self.next() - urngmin;
            if r < past {
                return r / scaling + a;
            }
        }
    }
}

#[inline]
fn voxel_key(p: [f32; 2], resolution: f32) -> u64 {
    let x = round_to_int_f32(p[0] / resolution) as i64 as u64;
    let y = round_to_int_f32(p[1] / resolution) as i64 as u64;
    let z = 0u64; // 2D: z = 0
    (x << 42).wrapping_add(y << 21).wrapping_add(z)
}

/// Indices of the kept points, in input order.
pub fn voxel_filter_indices(points: &[[f32; 2]], resolution: f32) -> Vec<bool> {
    let mut rng = MinStdRand0::new();
    let mut voxels: HashMap<u64, (u64, usize)> = HashMap::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        let v = voxels.entry(voxel_key(p, resolution)).or_insert((0, 0));
        v.0 += 1;
        // Reservoir sampling; the generator is only drawn for the second and later points.
        if v.0 == 1 || rng.uniform(1, v.0) == v.0 {
            v.1 = i;
        }
    }
    let mut used = vec![false; points.len()];
    for (_, (_, i)) in voxels {
        used[i] = true;
    }
    used
}

pub fn voxel_filter(points: &[[f32; 2]], resolution: f32) -> Vec<[f32; 2]> {
    let used = voxel_filter_indices(points, resolution);
    points
        .iter()
        .zip(used)
        .filter(|(_, u)| *u)
        .map(|(p, _)| *p)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveVoxelFilterOptions {
    pub max_length: f32,
    pub min_num_points: usize,
    pub max_range: f32,
}

impl Default for AdaptiveVoxelFilterOptions {
    fn default() -> Self {
        Self {
            max_length: 0.5,
            min_num_points: 200,
            max_range: 50.0,
        }
    }
}

pub fn adaptive_voxel_filter(points: &[[f32; 2]], o: &AdaptiveVoxelFilterOptions) -> Vec<[f32; 2]> {
    let cloud: Vec<[f32; 2]> = points
        .iter()
        .copied()
        .filter(|p| (p[0] * p[0] + p[1] * p[1]).sqrt() <= o.max_range)
        .collect();
    if cloud.len() <= o.min_num_points {
        return cloud;
    }
    let mut result = voxel_filter(&cloud, o.max_length);
    if result.len() >= o.min_num_points {
        return result;
    }
    let mut high = o.max_length;
    while high > 1e-2 * o.max_length {
        let mut low = high / 2.0;
        result = voxel_filter(&cloud, low);
        if result.len() >= o.min_num_points {
            while (high - low) / low > 1e-1 {
                let mid = (low + high) / 2.0;
                let cand = voxel_filter(&cloud, mid);
                if cand.len() >= o.min_num_points {
                    low = mid;
                    result = cand;
                } else {
                    high = mid;
                }
            }
            return result;
        }
        high /= 2.0;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minstd_matches_reference() {
        // std::minstd_rand0 default-seeded: the 10000th value is 1043618065 (C++ standard).
        let mut r = MinStdRand0::new();
        let mut v = 0;
        for _ in 0..10000 {
            v = r.next();
        }
        assert_eq!(v, 1_043_618_065);
    }

    #[test]
    fn one_point_per_voxel() {
        let pts = vec![[0.0, 0.0], [0.001, 0.0], [0.1, 0.0], [0.101, 0.001]];
        let f = voxel_filter(&pts, 0.05);
        assert_eq!(f.len(), 2);
    }

    #[test]
    fn adaptive_keeps_min_points() {
        let pts: Vec<[f32; 2]> = (0..1000).map(|i| [i as f32 * 0.01, 1.0]).collect();
        let f = adaptive_voxel_filter(&pts, &AdaptiveVoxelFilterOptions::default());
        assert!(f.len() >= 200 && f.len() < 400, "{}", f.len());
    }
}
