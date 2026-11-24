//! Motion filter (`mapping/internal/motion_filter.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use crate::geometry::Pose2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionFilterOptions {
    pub max_time_seconds: f64,
    pub max_distance_meters: f64,
    pub max_angle_radians: f64,
}

impl Default for MotionFilterOptions {
    fn default() -> Self {
        Self {
            max_time_seconds: 5.0,
            max_distance_meters: 0.2,
            max_angle_radians: 1f64.to_radians(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MotionFilter {
    pub options: MotionFilterOptions,
    num_total: usize,
    pub num_different: usize,
    last: Option<(f64, Pose2)>,
}

impl MotionFilter {
    pub fn new(options: MotionFilterOptions) -> Self {
        Self {
            options,
            num_total: 0,
            num_different: 0,
            last: None,
        }
    }

    /// True if the pose is too close to the last accepted one (the scan is not inserted).
    pub fn is_similar(&mut self, time: f64, pose: &Pose2) -> bool {
        self.num_total += 1;
        if let Some((t, p)) = self.last {
            if self.num_total > 1
                && time - t <= self.options.max_time_seconds
                && (pose.x - p.x).hypot(pose.y - p.y) <= self.options.max_distance_meters
                && pose.between(&p).theta.abs() <= self.options.max_angle_radians
            {
                return true;
            }
        }
        self.last = Some((time, *pose));
        self.num_different += 1;
        false
    }
}
