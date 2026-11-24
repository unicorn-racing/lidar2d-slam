//! Hit/miss range-data insertion with sub-pixel ray casting
//! (`mapping/2d/probability_grid_range_data_inserter_2d.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use crate::grid::{MapLimits, ProbabilityGrid};
use crate::probability::{lookup_table_apply_correspondence_cost_odds, odds};
use crate::range_data::RangeData;
use crate::ray_mask::ray_to_pixel_mask;

const SUBPIXEL_SCALE: i32 = 1000;

#[derive(Debug, Clone)]
pub struct ProbabilityGridInserter {
    hit_table: Vec<u16>,
    miss_table: Vec<u16>,
    pub insert_free_space: bool,
}

impl ProbabilityGridInserter {
    pub fn new(hit_probability: f32, miss_probability: f32, insert_free_space: bool) -> Self {
        assert!(hit_probability > 0.5 && miss_probability < 0.5);
        Self {
            hit_table: lookup_table_apply_correspondence_cost_odds(odds(hit_probability)),
            miss_table: lookup_table_apply_correspondence_cost_odds(odds(miss_probability)),
            insert_free_space,
        }
    }

    pub fn insert(&self, rd: &RangeData, grid: &mut ProbabilityGrid) {
        grow_as_needed(rd, grid);
        let limits = *grid.limits();
        let sup = MapLimits::new(
            limits.resolution / SUBPIXEL_SCALE as f64,
            limits.max,
            limits.num_x * SUBPIXEL_SCALE,
            limits.num_y * SUBPIXEL_SCALE,
        );
        let begin = sup.cell_index(rd.origin);
        if !sup.contains(begin) {
            return; // only after the growth cap (grid.rs MAX_CELLS_PER_SIDE)
        }
        let mut ends = Vec::with_capacity(rd.returns.len());
        for &hit in &rd.returns {
            let e = sup.cell_index(hit);
            if !sup.contains(e) {
                continue;
            }
            ends.push(e);
            grid.apply_lookup_table(
                [e[0] / SUBPIXEL_SCALE, e[1] / SUBPIXEL_SCALE],
                &self.hit_table,
            );
        }
        if self.insert_free_space {
            let mut ray = Vec::new();
            for &e in &ends {
                ray_to_pixel_mask(begin, e, SUBPIXEL_SCALE, &mut ray);
                for &c in &ray {
                    grid.apply_lookup_table(c, &self.miss_table);
                }
            }
            for &m in &rd.misses {
                let e = sup.cell_index(m);
                if !sup.contains(e) {
                    continue;
                }
                ray_to_pixel_mask(begin, e, SUBPIXEL_SCALE, &mut ray);
                for &c in &ray {
                    grid.apply_lookup_table(c, &self.miss_table);
                }
            }
        }
        grid.finish_update();
    }
}

fn grow_as_needed(rd: &RangeData, grid: &mut ProbabilityGrid) {
    let mut min = rd.origin;
    let mut max = rd.origin;
    for p in rd.returns.iter().chain(rd.misses.iter()) {
        for k in 0..2 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    const PAD: f32 = 1e-6;
    grid.grow_limits([min[0] - PAD, min[1] - PAD]);
    grid.grow_limits([max[0] + PAD, max[1] + PAD]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::MapLimits;

    #[test]
    fn hit_cells_become_occupied_and_ray_free() {
        let ins = ProbabilityGridInserter::new(0.55, 0.49, true);
        let mut g = ProbabilityGrid::new(MapLimits::new(0.05, [1.0, 1.0], 40, 40));
        let rd = RangeData {
            origin: [0.0, 0.0],
            returns: vec![[0.5, 0.0]],
            misses: vec![],
        };
        for _ in 0..10 {
            ins.insert(&rd, &mut g);
        }
        let hit = g.limits().cell_index([0.5, 0.0]);
        let free = g.limits().cell_index([0.25, 0.0]);
        assert!(g.probability(hit) > 0.8, "{}", g.probability(hit));
        assert!(g.probability(free) < 0.45, "{}", g.probability(free));
    }

    #[test]
    fn grid_grows_to_fit() {
        let ins = ProbabilityGridInserter::new(0.55, 0.49, true);
        let mut g = ProbabilityGrid::new(MapLimits::new(0.05, [0.5, 0.5], 20, 20));
        let rd = RangeData {
            origin: [0.0, 0.0],
            returns: vec![[3.0, -2.0]],
            misses: vec![[-4.0, 0.0]],
        };
        ins.insert(&rd, &mut g);
        assert!(g.limits().contains(g.limits().cell_index([3.0, -2.0])));
        assert!(g.limits().contains(g.limits().cell_index([-4.0, 0.0])));
        assert!(g.probability(g.limits().cell_index([3.0, -2.0])) > 0.5);
    }
}

#[cfg(test)]
mod growth_cap {
    use super::*;
    use crate::grid::MapLimits;

    #[test]
    fn diverged_pose_does_not_grow_without_bound() {
        let ins = ProbabilityGridInserter::new(0.55, 0.49, true);
        let mut g = ProbabilityGrid::new(MapLimits::new(0.05, [2.5, 2.5], 100, 100));
        let rd = RangeData {
            origin: [0.0, 0.0],
            returns: vec![[1.0, 0.0], [1e6, 0.0]],
            misses: vec![],
        };
        ins.insert(&rd, &mut g);
        assert!(g.limits().num_x <= crate::grid::MAX_CELLS_PER_SIDE);
        assert!(g.probability(g.limits().cell_index([1.0, 0.0])) > 0.5);
    }
}
