//! Range data types (`sensor/range_data.h`, `sensor/timed_point_cloud_data.h`, 2D only).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use crate::geometry::Pose2;

/// Hits and misses (rays without a return, ending at `missing_data_ray_length`) in one frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RangeData {
    pub origin: [f32; 2],
    pub returns: Vec<[f32; 2]>,
    pub misses: Vec<[f32; 2]>,
}

impl RangeData {
    pub fn transform(&self, t: &Pose2) -> RangeData {
        RangeData {
            origin: t.apply_f32(self.origin),
            returns: self.returns.iter().map(|&p| t.apply_f32(p)).collect(),
            misses: self.misses.iter().map(|&p| t.apply_f32(p)).collect(),
        }
    }
}

/// One planar laser scan: ranges at evenly spaced angles, stamped at the *last* beam
/// (Cartographer/ROS convention after `LaserScanToPointCloud`: per-point time <= 0).
#[derive(Debug, Clone, PartialEq)]
pub struct LaserScan {
    /// Time of the last beam [s].
    pub time: f64,
    pub angle_min: f32,
    pub angle_increment: f32,
    /// Time between beams [s] (0 = no motion distortion modelled).
    pub time_increment: f32,
    pub ranges: Vec<f32>,
}

/// A point in the sensor frame with its time relative to the scan time (<= 0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedPoint {
    pub p: [f32; 2],
    pub t: f32,
    /// Measured range (kept so out-of-range beams can become misses).
    pub range: f32,
}

impl LaserScan {
    /// Points of all finite beams; beams beyond `max_range` are kept so the caller can turn
    /// them into misses (as `LaserScanToPointCloud` keeps ranges up to `range_max`).
    pub fn timed_points(&self) -> Vec<TimedPoint> {
        let n = self.ranges.len();
        let total = self.time_increment * n.saturating_sub(1) as f32;
        let mut out = Vec::with_capacity(n);
        for (i, &r) in self.ranges.iter().enumerate() {
            if !r.is_finite() || r <= 0.0 {
                continue;
            }
            let a = self.angle_min + i as f32 * self.angle_increment;
            let (s, c) = a.sin_cos();
            out.push(TimedPoint {
                p: [r * c, r * s],
                t: i as f32 * self.time_increment - total,
                range: r,
            });
        }
        out
    }
}
