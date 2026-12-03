//! Local SLAM: unwarping, filtering, scan matching against the active submap, insertion
//! (`mapping/internal/2d/local_trajectory_builder_2d.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use crate::extrapolator::{ImuSample, OdometrySample, PoseExtrapolator};
use crate::geometry::Pose2;
use crate::motion_filter::{MotionFilter, MotionFilterOptions};
use crate::range_data::{LaserScan, RangeData};
use crate::scan_matching::nonlinear::{nonlinear_match, MatchSummary, NonlinearOptions};
use crate::scan_matching::rtcsm::{rtcsm_match, RtcsmOptions};
use crate::submap::{ActiveSubmaps2D, InsertionSubmaps, SubmapOptions};
use crate::voxel::{adaptive_voxel_filter, voxel_filter, AdaptiveVoxelFilterOptions};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalOptions {
    pub min_range: f32,
    pub max_range: f32,
    pub missing_data_ray_length: f32,
    pub voxel_filter_size: f32,
    pub adaptive_voxel_filter: AdaptiveVoxelFilterOptions,
    pub use_online_correlative_scan_matching: bool,
    pub rtcsm: RtcsmOptions,
    pub nonlinear: NonlinearOptions,
    pub motion_filter: MotionFilterOptions,
    pub submaps: SubmapOptions,
    /// Without IMU, the extrapolator starts at the first scan (`use_imu_data = false`).
    pub use_imu_data: bool,
    pub pose_queue_duration: f64,
    /// Where the nonlinear matcher's rotation prior is anchored. Cartographer: the
    /// correlative matcher's result. `Prediction`: the extrapolated (gyro/odometry) heading,
    /// the CSM result only seeds the solver (phase-7 experiment, docs/slam/RESULTS.md).
    pub rotation_prior: RotationPrior,
    /// Cartographer's IMU gravity estimate (`ImuTracker` with the accelerometer,
    /// `imu_gravity_time_constant`; Cartographer always runs it): each scan is rotated into the
    /// estimated gravity-aligned frame and cropped to `[min_z, max_z]` before matching and
    /// insertion. Needs `add_imu_accel`. None (every preset): identity alignment, the port's
    /// behaviour before 2026-11-16 (the 2D reduction in `extrapolator.rs`).
    pub gravity: Option<crate::imu_tracker::GravityOptions>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationPrior {
    CsmResult,
    Prediction,
}

impl LocalOptions {
    /// The stack's `mapping_2d.lua` (Cartographer defaults + overrides).
    pub fn stack_mapping() -> Self {
        Self {
            min_range: 0.12,
            max_range: 50.0,
            missing_data_ray_length: 5.0,
            voxel_filter_size: 0.025,
            adaptive_voxel_filter: AdaptiveVoxelFilterOptions {
                max_length: 0.5,
                min_num_points: 200,
                max_range: 50.0,
            },
            use_online_correlative_scan_matching: true,
            rtcsm: RtcsmOptions::default(),
            nonlinear: NonlinearOptions::default(),
            motion_filter: MotionFilterOptions {
                max_angle_radians: 0.1f64.to_radians(),
                ..Default::default()
            },
            submaps: SubmapOptions::default(),
            use_imu_data: true,
            pose_queue_duration: 0.001,
            rotation_prior: RotationPrior::CsmResult,
            gravity: None,
        }
    }

    /// Cartographer's upstream defaults (`trajectory_builder_2d.lua`), for same-config
    /// comparisons.
    pub fn cartographer_default() -> Self {
        let mut o = Self::stack_mapping();
        o.min_range = 0.0;
        o.max_range = 30.0;
        o.use_online_correlative_scan_matching = false;
        o.motion_filter = MotionFilterOptions::default();
        o
    }

    /// The stack's `localization_2d.lua` front end (rotation_weight 0.1).
    pub fn stack_localization() -> Self {
        let mut o = Self::stack_mapping();
        o.nonlinear.rotation_weight = 0.1;
        o
    }
}

/// Result of one matched scan.
pub struct MatchingResult {
    pub time: f64,
    /// Local pose of the tracking frame.
    pub local_pose: Pose2,
    pub range_data_in_local: RangeData,
    /// The adaptive-voxel-filtered cloud in the tracking frame.
    pub filtered_cloud: Vec<[f32; 2]>,
    /// `None` when the motion filter dropped the scan.
    pub insertion: Option<InsertionSubmaps>,
    pub rtcsm_score: f32,
    pub summary: MatchSummary,
}

pub struct LocalTrajectoryBuilder {
    pub options: LocalOptions,
    pub active_submaps: ActiveSubmaps2D,
    motion_filter: MotionFilter,
    pub extrapolator: Option<PoseExtrapolator>,
    /// Pose of the laser in the tracking frame.
    pub sensor_to_tracking: Pose2,
    /// Wheel-slip gate state, also applied to an extrapolator created later.
    odom_velocity_enabled: bool,
    /// Odometry timeout [s] (0 = off), also applied to an extrapolator created later.
    odom_timeout: f64,
    /// Linear velocity (local frame) for the extrapolator created at the first sample.
    velocity_seed: Option<[f64; 2]>,
}

impl LocalTrajectoryBuilder {
    pub fn new(options: LocalOptions, sensor_to_tracking: Pose2) -> Self {
        Self {
            active_submaps: ActiveSubmaps2D::new(options.submaps),
            motion_filter: MotionFilter::new(options.motion_filter),
            extrapolator: None,
            options,
            sensor_to_tracking,
            odom_velocity_enabled: true,
            odom_timeout: 0.0,
            velocity_seed: None,
        }
    }

    fn init_extrapolator(&mut self, time: f64) {
        if self.extrapolator.is_none() {
            let mut e = PoseExtrapolator::new(self.options.pose_queue_duration);
            if let Some(g) = self.options.gravity {
                e.enable_gravity(g.time_constant);
            }
            e.add_pose(time, Pose2::IDENTITY);
            e.set_odometry_velocity_enabled(self.odom_velocity_enabled);
            e.set_odometry_timeout(self.odom_timeout);
            if let Some(v) = self.velocity_seed.take() {
                e.set_pose_velocity(v);
            }
            self.extrapolator = Some(e);
        }
    }

    /// Wheel-slip gate: see [`PoseExtrapolator::set_odometry_velocity_enabled`].
    pub fn set_odometry_velocity_enabled(&mut self, on: bool) {
        self.odom_velocity_enabled = on;
        if let Some(e) = self.extrapolator.as_mut() {
            e.set_odometry_velocity_enabled(on);
        }
    }

    /// See [`PoseExtrapolator::set_odometry_timeout`].
    pub fn set_odometry_timeout(&mut self, timeout: f64) {
        self.odom_timeout = timeout;
        if let Some(e) = self.extrapolator.as_mut() {
            e.set_odometry_timeout(timeout);
        }
    }

    /// Starting velocity (local frame = the new trajectory's frame, identity at its start) for
    /// a trajectory that starts while the car moves. Applied when the extrapolator is created,
    /// or at once if it exists and has seen only its first pose.
    pub fn seed_velocity(&mut self, v: [f64; 2]) {
        match self.extrapolator.as_mut() {
            Some(e) => e.set_pose_velocity(v),
            None => self.velocity_seed = Some(v),
        }
    }

    pub fn add_imu(&mut self, s: ImuSample) {
        if !self.options.use_imu_data {
            return;
        }
        self.init_extrapolator(s.time);
        self.extrapolator.as_mut().unwrap().add_imu(s);
    }

    /// Accelerometer specific force in the tracking frame [m/s²] (x forward, y left, z up; at
    /// rest about (0, 0, 9.81)). Only used with `options.gravity`; otherwise ignored.
    pub fn add_imu_accel(&mut self, time: f64, a: [f64; 3]) {
        if !self.options.use_imu_data || self.options.gravity.is_none() {
            return;
        }
        self.init_extrapolator(time);
        self.extrapolator
            .as_mut()
            .unwrap()
            .add_linear_acceleration(time, a);
    }

    pub fn add_odometry(&mut self, s: OdometrySample) {
        if let Some(e) = self.extrapolator.as_mut() {
            e.add_odometry(s);
        }
    }

    pub fn add_scan(&mut self, scan: &LaserScan) -> Option<MatchingResult> {
        if !self.options.use_imu_data {
            self.init_extrapolator(scan.time);
        }
        let o = self.options;
        let pts = scan.timed_points();
        if pts.is_empty() {
            return None;
        }
        let ext = self.extrapolator.as_mut()?;
        if scan.time + (pts[0].t as f64) < ext.last_pose_time() {
            return None; // extrapolator still initialising
        }
        let mut rd = RangeData::default();
        let mut last_pose = Pose2::IDENTITY;
        let s2t = self.sensor_to_tracking;
        let origin_s = [s2t.x as f32, s2t.y as f32];
        for p in &pts {
            let t = (scan.time + p.t as f64).max(ext.last_extrapolated_time());
            let pose = ext.extrapolate(t);
            last_pose = pose;
            let origin = pose.apply_f32(origin_s);
            let hit = pose.apply_f32(s2t.apply_f32(p.p));
            let d = [hit[0] - origin[0], hit[1] - origin[1]];
            let range = (d[0] * d[0] + d[1] * d[1]).sqrt();
            if range >= o.min_range {
                if range <= o.max_range {
                    rd.returns.push(hit);
                } else {
                    let k = o.missing_data_ray_length / range;
                    rd.misses.push([origin[0] + k * d[0], origin[1] + k * d[1]]);
                }
            }
        }
        // Cartographer sets the origin to the tracking frame (not the sensor) position.
        rd.origin = [last_pose.x as f32, last_pose.y as f32];
        let to_tracking = last_pose.inverse();
        let mut local_rd = rd.transform(&to_tracking);
        // Gravity alignment (`TransformToGravityAlignedFrame` + `CropRangeData`), optional.
        if let (Some(g), Some(tilt)) = (o.gravity, ext.gravity_tilt(scan.time)) {
            local_rd.returns =
                crate::imu_tracker::align_points(&tilt, &local_rd.returns, g.min_z, g.max_z);
            local_rd.misses =
                crate::imu_tracker::align_points(&tilt, &local_rd.misses, g.min_z, g.max_z);
        }
        let aligned = RangeData {
            origin: local_rd.origin,
            returns: voxel_filter(&local_rd.returns, o.voxel_filter_size),
            misses: voxel_filter(&local_rd.misses, o.voxel_filter_size),
        };
        self.add_accumulated(scan.time, aligned)
    }

    fn add_accumulated(&mut self, time: f64, rd: RangeData) -> Option<MatchingResult> {
        if rd.returns.is_empty() {
            return None;
        }
        let o = self.options;
        let ext = self.extrapolator.as_mut()?;
        let prediction = ext.extrapolate(time);
        let cloud = adaptive_voxel_filter(&rd.returns, &o.adaptive_voxel_filter);
        if cloud.is_empty() {
            return None;
        }
        let (pose, score, summary) = match self.active_submaps.submaps().first() {
            None => (prediction, 0.0, MatchSummary::default()),
            Some(sm) => {
                let mut init = prediction;
                let mut score = 0.0;
                if o.use_online_correlative_scan_matching {
                    let (p, s) = rtcsm_match(&o.rtcsm, &prediction, &cloud, &sm.grid);
                    init = p;
                    score = s;
                }
                let (p, sum) = match o.rotation_prior {
                    RotationPrior::CsmResult => nonlinear_match(
                        &o.nonlinear,
                        [prediction.x, prediction.y],
                        &init,
                        &cloud,
                        &sm.grid,
                    ),
                    RotationPrior::Prediction => {
                        crate::scan_matching::nonlinear::nonlinear_match_with_priors(
                            &o.nonlinear,
                            [prediction.x, prediction.y],
                            prediction.theta,
                            &init,
                            &cloud,
                            &sm.grid,
                        )
                    }
                };
                (p, score, sum)
            }
        };
        ext.add_pose(time, pose);
        let in_local = rd.transform(&pose);
        let insertion = if self.motion_filter.is_similar(time, &pose) {
            None
        } else {
            Some(self.active_submaps.insert(&in_local))
        };
        Some(MatchingResult {
            time,
            local_pose: pose,
            range_data_in_local: in_local,
            filtered_cloud: cloud,
            insertion,
            rtcsm_score: score,
            summary,
        })
    }
}
