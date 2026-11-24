//! Submaps and the two-submap active window (`mapping/2d/submap_2d.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use crate::grid::{MapLimits, ProbabilityGrid};
use crate::inserter::ProbabilityGridInserter;
use crate::range_data::RangeData;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Submap2D {
    /// Local pose of the submap (translation only, as in Cartographer 2D).
    pub origin: [f64; 2],
    pub grid: ProbabilityGrid,
    pub num_range_data: usize,
    pub finished: bool,
}

impl Submap2D {
    pub fn new(origin: [f32; 2], resolution: f64) -> Self {
        const INITIAL_SIZE: i32 = 100;
        let o = [origin[0] as f64, origin[1] as f64];
        let max = [
            o[0] + 0.5 * INITIAL_SIZE as f64 * resolution,
            o[1] + 0.5 * INITIAL_SIZE as f64 * resolution,
        ];
        Self {
            origin: o,
            grid: ProbabilityGrid::new(MapLimits::new(resolution, max, INITIAL_SIZE, INITIAL_SIZE)),
            num_range_data: 0,
            finished: false,
        }
    }

    pub fn insert(&mut self, rd: &RangeData, inserter: &ProbabilityGridInserter) {
        assert!(!self.finished);
        inserter.insert(rd, &mut self.grid);
        self.num_range_data += 1;
    }

    pub fn finish(&mut self) {
        assert!(!self.finished);
        self.grid = self.grid.cropped();
        self.finished = true;
    }

    /// `ComputeSubmapPose`: the submap's local pose as a 2D transform.
    pub fn local_pose(&self) -> crate::geometry::Pose2 {
        crate::geometry::Pose2::translation(self.origin[0], self.origin[1])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubmapOptions {
    pub num_range_data: usize,
    pub resolution: f64,
    pub hit_probability: f32,
    pub miss_probability: f32,
    pub insert_free_space: bool,
}

impl Default for SubmapOptions {
    fn default() -> Self {
        Self {
            num_range_data: 90,
            resolution: 0.05,
            hit_probability: 0.55,
            miss_probability: 0.49,
            insert_free_space: true,
        }
    }
}

/// Two overlapping submaps: the older one is used for matching, both receive data.
pub struct ActiveSubmaps2D {
    pub options: SubmapOptions,
    inserter: ProbabilityGridInserter,
    submaps: Vec<Submap2D>,
    /// Total number of submaps ever created (id of the next one).
    pub num_created: usize,
}

/// What an insertion produced: snapshots of the submaps the data went into.
pub struct InsertionSubmaps {
    /// `(submap index since start, submap snapshot)`; the first is the matching submap.
    pub submaps: Vec<(usize, Arc<Submap2D>)>,
    /// Set when the front submap was finished by this insertion.
    pub finished: Option<usize>,
}

impl ActiveSubmaps2D {
    pub fn new(options: SubmapOptions) -> Self {
        Self {
            inserter: ProbabilityGridInserter::new(
                options.hit_probability,
                options.miss_probability,
                options.insert_free_space,
            ),
            options,
            submaps: Vec::new(),
            num_created: 0,
        }
    }

    pub fn submaps(&self) -> &[Submap2D] {
        &self.submaps
    }

    /// Index (since start) of `submaps()[0]`.
    pub fn front_index(&self) -> usize {
        self.num_created - self.submaps.len()
    }

    pub fn insert(&mut self, rd: &RangeData) -> InsertionSubmaps {
        if self
            .submaps
            .last()
            .is_none_or(|s| s.num_range_data == self.options.num_range_data)
        {
            self.add_submap(rd.origin);
        }
        for s in &mut self.submaps {
            s.insert(rd, &self.inserter);
        }
        let mut finished = None;
        if self.submaps[0].num_range_data == 2 * self.options.num_range_data {
            self.submaps[0].finish();
            finished = Some(self.front_index());
        }
        let front = self.front_index();
        InsertionSubmaps {
            submaps: self
                .submaps
                .iter()
                .enumerate()
                .map(|(i, s)| (front + i, Arc::new(s.clone())))
                .collect(),
            finished,
        }
    }

    fn add_submap(&mut self, origin: [f32; 2]) {
        if self.submaps.len() >= 2 {
            assert!(self.submaps[0].finished);
            self.submaps.remove(0);
        }
        self.submaps
            .push(Submap2D::new(origin, self.options.resolution));
        self.num_created += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifecycle_two_active_submaps() {
        let mut a = ActiveSubmaps2D::new(SubmapOptions {
            num_range_data: 3,
            ..Default::default()
        });
        let rd = RangeData {
            origin: [0.0, 0.0],
            returns: vec![[1.0, 0.0]],
            misses: vec![],
        };
        let mut finished = vec![];
        for _ in 0..12 {
            let r = a.insert(&rd);
            assert!(r.submaps.len() <= 2);
            if let Some(f) = r.finished {
                finished.push(f);
            }
        }
        assert_eq!(finished, vec![0, 1, 2]);
        assert_eq!(a.num_created, 4);
    }
}
