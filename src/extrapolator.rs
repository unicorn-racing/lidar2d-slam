//! Constant-velocity pose extrapolator with gyro and odometry inputs
//! (`mapping/pose_extrapolator.cc`, reduced to the plane).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.
//
// 2D reduction: Cartographer's `ImuTracker` integrates the full 3D gyro and estimates gravity;
// with a horizontal lidar only the yaw part reaches the 2D pose, so the tracker here
// integrates `gyro_z` with the same zero-order hold (`ImuTracker::Advance` rotates by the
// last observed angular velocity). Roll/pitch gravity alignment is the identity unless
// `enable_gravity` is called: then Cartographer's `ImuTracker` runs alongside (crate::imu_tracker)
// and `gravity_tilt` gives the scan's gravity alignment.

use crate::geometry::{normalize_angle, Pose2};
use crate::imu_tracker::{ImuTracker, Quat};
use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImuSample {
    pub time: f64,
    /// Yaw rate in the tracking frame [rad/s].
    pub gyro_z: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdometrySample {
    pub time: f64,
    /// Odometry pose of the tracking frame in the odom frame.
    pub pose: Pose2,
}

#[derive(Debug, Clone)]
pub struct PoseExtrapolator {
    pose_queue_duration: f64,
    poses: VecDeque<(f64, Pose2)>,
    imu: VecDeque<ImuSample>,
    odom: VecDeque<OdometrySample>,
    lin_vel_poses: [f64; 2],
    ang_vel_poses: f64,
    lin_vel_odom: [f64; 2],
    ang_vel_odom: f64,
    last_extrapolated_time: f64,
    /// Wheel-slip gate (set by the localizer): while false the linear velocity comes from the
    /// poses even when odometry arrives. Default true (Cartographer behaviour).
    odom_velocity_enabled: bool,
    /// Odometry older than this at a pose or an extrapolation is dropped [s]; infinite = off.
    odom_timeout: f64,
    /// Gravity estimate (`enable_gravity`); None = identity gravity alignment.
    gravity: Option<GravityState>,
}

#[derive(Debug, Clone)]
struct GravityState {
    time_constant: f64,
    /// `imu_tracker_`, advanced to the newest pose (created at the first pose).
    tracker: Option<ImuTracker>,
    /// Specific force samples (tracking frame) [m/s²].
    accel: VecDeque<(f64, [f64; 3])>,
}

impl PoseExtrapolator {
    pub fn new(pose_queue_duration: f64) -> Self {
        Self {
            pose_queue_duration,
            poses: VecDeque::new(),
            imu: VecDeque::new(),
            odom: VecDeque::new(),
            lin_vel_poses: [0.0; 2],
            ang_vel_poses: 0.0,
            lin_vel_odom: [0.0; 2],
            ang_vel_odom: 0.0,
            last_extrapolated_time: f64::NEG_INFINITY,
            odom_velocity_enabled: true,
            odom_timeout: f64::INFINITY,
            gravity: None,
        }
    }

    /// Runs Cartographer's `ImuTracker` with this gravity time constant [s] (call before the
    /// first pose). Without accelerometer data it sees Cartographer's fake gravity (+z), so the
    /// alignment stays the identity.
    pub fn enable_gravity(&mut self, time_constant: f64) {
        self.gravity = Some(GravityState {
            time_constant,
            tracker: None,
            accel: VecDeque::new(),
        });
    }

    /// Accelerometer specific force in the tracking frame [m/s²] (ignored without gravity).
    pub fn add_linear_acceleration(&mut self, time: f64, a: [f64; 3]) {
        if let Some(g) = self.gravity.as_mut() {
            g.accel.push_back((time, a));
            self.trim();
        }
    }

    /// `EstimateGravityOrientation(time)` with its heading removed: the rotation that takes
    /// tracking-frame points into the gravity-aligned frame. None without gravity tracking.
    pub fn gravity_tilt(&self, time: f64) -> Option<Quat> {
        let g = self.gravity.as_ref()?;
        let mut t = g.tracker?;
        if time > t.time() {
            self.advance_tracker(&mut t, time);
        }
        Some(t.orientation().tilt())
    }

    /// `AdvanceImuTracker`: gyro (yaw rate) and accelerometer samples in time order; before
    /// any IMU data, the pose/odometry yaw rate and fake gravity.
    fn advance_tracker(&self, t: &mut ImuTracker, time: f64) {
        let Some(g) = self.gravity.as_ref() else {
            return;
        };
        let first = match (self.imu.front(), g.accel.front()) {
            (Some(a), Some(b)) => Some(a.time.min(b.0)),
            (Some(a), None) => Some(a.time),
            (None, Some(b)) => Some(b.0),
            (None, None) => None,
        };
        let Some(first) = first.filter(|&f| time >= f) else {
            t.advance(time);
            t.add_linear_acceleration([0.0, 0.0, 1.0]);
            let w = if self.odom.len() < 2 {
                self.ang_vel_poses
            } else {
                self.ang_vel_odom
            };
            t.add_angular_velocity([0.0, 0.0, w]);
            return;
        };
        if t.time() < first {
            t.advance(first);
        }
        // Merge both streams from the tracker's time; at equal times the acceleration first
        // (Cartographer applies one message's acceleration, then its angular velocity).
        let (mut i, mut j) = (
            self.imu.partition_point(|s| s.time < t.time()),
            g.accel.partition_point(|s| s.0 < t.time()),
        );
        loop {
            let ti = self.imu.get(i).map_or(f64::INFINITY, |s| s.time);
            let tj = g.accel.get(j).map_or(f64::INFINITY, |s| s.0);
            let next = ti.min(tj);
            if next >= time {
                break;
            }
            t.advance(next);
            if tj <= ti {
                t.add_linear_acceleration(g.accel[j].1);
                j += 1;
            } else {
                t.add_angular_velocity([0.0, 0.0, self.imu[i].gyro_z]);
                i += 1;
            }
        }
        t.advance(time);
    }

    /// Wheel-slip gate: `false` makes the linear velocity come from the matched poses while
    /// odometry keeps arriving (it stays queued, so re-enabling takes effect at once).
    pub fn set_odometry_velocity_enabled(&mut self, on: bool) {
        self.odom_velocity_enabled = on;
    }

    /// Odometry timeout [s] (`<= 0` = off, the default): at a pose or an extrapolation, odometry
    /// whose newest sample is older than this is dropped, so the velocity and yaw rate come from
    /// the poses (as without odometry) instead of the last wheel speed held forever. When
    /// odometry comes back, two new samples define its velocity again (none across the gap).
    pub fn set_odometry_timeout(&mut self, timeout: f64) {
        self.odom_timeout = if timeout > 0.0 {
            timeout
        } else {
            f64::INFINITY
        };
    }

    /// Odometry is in use: at least two samples, none expired.
    pub fn has_odometry(&self) -> bool {
        self.odom.len() >= 2
    }

    fn expire_odometry(&mut self, time: f64) {
        if self
            .odom
            .back()
            .is_some_and(|o| time - o.time > self.odom_timeout)
        {
            self.odom.clear();
            self.lin_vel_odom = [0.0; 2];
            self.ang_vel_odom = 0.0;
        }
    }

    /// Seeds the pose-derived linear velocity (local frame) until two poses define it: a
    /// trajectory restarted while the car moves (relocalization, initial pose) otherwise
    /// predicts the first scans at standstill.
    pub fn set_pose_velocity(&mut self, v: [f64; 2]) {
        self.lin_vel_poses = v;
    }

    pub fn last_pose_time(&self) -> f64 {
        self.poses.back().map_or(f64::NEG_INFINITY, |p| p.0)
    }

    pub fn last_extrapolated_time(&self) -> f64 {
        self.last_extrapolated_time
    }

    pub fn last_pose(&self) -> Option<(f64, Pose2)> {
        self.poses.back().copied()
    }

    /// Current linear velocity estimate in the local frame [m/s].
    pub fn linear_velocity(&self) -> [f64; 2] {
        if self.odom.len() < 2 || !self.odom_velocity_enabled {
            self.lin_vel_poses
        } else {
            self.lin_vel_odom
        }
    }

    /// Current yaw-rate estimate [rad/s]: latest gyro sample, else odometry, else poses.
    pub fn angular_velocity(&self) -> f64 {
        if let Some(s) = self.imu.back() {
            return s.gyro_z;
        }
        if self.odom.len() < 2 {
            self.ang_vel_poses
        } else {
            self.ang_vel_odom
        }
    }

    pub fn add_pose(&mut self, time: f64, pose: Pose2) {
        self.expire_odometry(time);
        self.poses.push_back((time, pose));
        while self.poses.len() > 2 && self.poses[1].0 <= time - self.pose_queue_duration {
            self.poses.pop_front();
        }
        self.update_velocities_from_poses();
        if let Some(g) = self.gravity.as_ref() {
            let mut t = g.tracker.unwrap_or_else(|| {
                let first = [self.imu.front().map(|s| s.time), g.accel.front().map(|s| s.0)]
                    .into_iter()
                    .flatten()
                    .fold(time, f64::min);
                ImuTracker::new(g.time_constant, first)
            });
            if time >= t.time() {
                self.advance_tracker(&mut t, time);
            }
            self.gravity.as_mut().unwrap().tracker = Some(t);
        }
        self.trim();
        self.last_extrapolated_time = self.last_extrapolated_time.max(time);
    }

    pub fn add_imu(&mut self, s: ImuSample) {
        self.imu.push_back(s);
        self.trim();
    }

    pub fn add_odometry(&mut self, s: OdometrySample) {
        // A wheel-odometry pose never jumps; a step implying more than this speed is a reset
        // or teleport of the source (e.g. a simulator respawn): restart the odometry history.
        const MAX_ODOM_SPEED: f64 = 30.0; // m/s, ~3x the car's top speed
        if let Some(prev) = self.odom.back() {
            let dt = s.time - prev.time;
            let d = (s.pose.x - prev.pose.x).hypot(s.pose.y - prev.pose.y);
            if dt <= 0.0 || d > MAX_ODOM_SPEED * dt.max(1e-3) {
                self.odom.clear();
            }
        }
        self.odom.push_back(s);
        self.trim();
        if self.odom.len() < 2 {
            return;
        }
        let (o, n) = (self.odom.front().unwrap(), self.odom.back().unwrap());
        let dt = o.time - n.time;
        if dt == 0.0 {
            return;
        }
        let delta = n.pose.inverse().compose(&o.pose);
        self.ang_vel_odom = delta.theta / dt;
        let Some(&(_, last)) = self.poses.back() else {
            return;
        };
        let v_track = [delta.x / dt, delta.y / dt];
        let yaw = last.theta + self.extrapolate_yaw(self.last_pose_time(), n.time);
        let (s, c) = yaw.sin_cos();
        self.lin_vel_odom = [
            c * v_track[0] - s * v_track[1],
            s * v_track[0] + c * v_track[1],
        ];
    }

    fn update_velocities_from_poses(&mut self) {
        if self.poses.len() < 2 {
            return;
        }
        let (t0, p0) = *self.poses.front().unwrap();
        let (t1, p1) = *self.poses.back().unwrap();
        let dt = t1 - t0;
        if dt < self.pose_queue_duration {
            return;
        }
        self.lin_vel_poses = [(p1.x - p0.x) / dt, (p1.y - p0.y) / dt];
        self.ang_vel_poses = normalize_angle(p1.theta - p0.theta) / dt;
    }

    fn trim(&mut self) {
        let Some(&(t, _)) = self.poses.back() else {
            return;
        };
        while self.imu.len() > 1 && self.imu[1].time <= t {
            self.imu.pop_front();
        }
        while self.odom.len() > 2 && self.odom[1].time <= t {
            self.odom.pop_front();
        }
        if let Some(g) = self.gravity.as_mut() {
            while g.accel.len() > 1 && g.accel[1].0 <= t {
                g.accel.pop_front();
            }
        }
    }

    /// Yaw change between `t0` and `t1` from the gyro (zero-order hold) or, without IMU
    /// data, from odometry or the pose-derived angular velocity.
    fn extrapolate_yaw(&self, t0: f64, t1: f64) -> f64 {
        if t1 <= t0 {
            return 0.0;
        }
        let fallback = if self.odom.len() < 2 {
            self.ang_vel_poses
        } else {
            self.ang_vel_odom
        };
        if self.imu.is_empty() || t1 < self.imu[0].time {
            return fallback * (t1 - t0);
        }
        let mut yaw = 0.0;
        let mut t = t0;
        // Before the first sample the tracker keeps its previous rate (fallback).
        if t < self.imu[0].time {
            yaw += fallback * (self.imu[0].time - t);
            t = self.imu[0].time;
        }
        for (k, s) in self.imu.iter().enumerate() {
            let next = self.imu.get(k + 1).map_or(f64::INFINITY, |n| n.time);
            if next <= t {
                continue;
            }
            let end = next.min(t1);
            if end > t {
                yaw += s.gyro_z * (end - t);
                t = end;
            }
            if t >= t1 {
                break;
            }
        }
        yaw
    }

    pub fn extrapolate(&mut self, time: f64) -> Pose2 {
        self.expire_odometry(time);
        let (t, p) = *self.poses.back().expect("extrapolator has a pose");
        let dt = (time - t).max(0.0);
        let v = self.linear_velocity();
        self.last_extrapolated_time = self.last_extrapolated_time.max(time);
        Pose2::new(
            p.x + v[0] * dt,
            p.y + v[1] * dt,
            normalize_angle(p.theta + self.extrapolate_yaw(t, time)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_velocity_from_poses() {
        let mut e = PoseExtrapolator::new(0.001);
        e.add_pose(0.0, Pose2::new(0.0, 0.0, 0.0));
        e.add_pose(0.1, Pose2::new(1.0, 0.0, 0.1));
        let p = e.extrapolate(0.2);
        assert!((p.x - 2.0).abs() < 1e-9 && (p.theta - 0.2).abs() < 1e-9);
    }

    #[test]
    fn odometry_jump_resets_history() {
        let mut e = PoseExtrapolator::new(0.001);
        e.add_pose(0.0, Pose2::IDENTITY);
        e.add_odometry(OdometrySample {
            time: 0.0,
            pose: Pose2::IDENTITY,
        });
        e.add_odometry(OdometrySample {
            time: 0.02,
            pose: Pose2::new(0.1, 0.0, 0.0),
        });
        assert!((e.linear_velocity()[0] - 5.0).abs() < 1e-9);
        // Teleport by 50 m in 20 ms: history restarts, velocity is not 2500 m/s.
        e.add_odometry(OdometrySample {
            time: 0.04,
            pose: Pose2::new(50.0, 0.0, 0.0),
        });
        assert!(
            e.linear_velocity()[0].abs() < 10.0,
            "{:?}",
            e.linear_velocity()
        );
    }

    #[test]
    fn disabled_odometry_velocity_falls_back_to_poses() {
        let mut e = PoseExtrapolator::new(0.001);
        e.add_pose(0.0, Pose2::IDENTITY);
        e.add_pose(0.1, Pose2::new(0.2, 0.0, 0.0));
        e.add_odometry(OdometrySample {
            time: 0.1,
            pose: Pose2::IDENTITY,
        });
        e.add_odometry(OdometrySample {
            time: 0.12,
            pose: Pose2::new(0.1, 0.0, 0.0),
        });
        assert!((e.linear_velocity()[0] - 5.0).abs() < 1e-9);
        e.set_odometry_velocity_enabled(false);
        assert!((e.linear_velocity()[0] - 2.0).abs() < 1e-9);
        e.set_odometry_velocity_enabled(true);
        assert!((e.linear_velocity()[0] - 5.0).abs() < 1e-9);
    }

    #[test]
    fn stale_odometry_falls_back_to_poses() {
        let odo = |e: &mut PoseExtrapolator, t: f64, x: f64| {
            e.add_odometry(OdometrySample {
                time: t,
                pose: Pose2::new(x, 0.0, 0.0),
            })
        };
        for timeout in [0.0, 0.2] {
            let mut e = PoseExtrapolator::new(0.001);
            e.set_odometry_timeout(timeout);
            e.add_pose(0.0, Pose2::IDENTITY);
            e.add_pose(0.1, Pose2::new(0.2, 0.0, 0.0)); // poses: 2 m/s
            odo(&mut e, 0.1, 0.0);
            odo(&mut e, 0.12, 0.1); // wheel: 5 m/s, then silent
            let p = e.extrapolate(0.2);
            assert!((p.x - 0.2 - 0.5).abs() < 1e-9, "fresh: wheel speed, {}", p.x);
            let p = e.extrapolate(0.5);
            if timeout > 0.0 {
                // 0.38 s after the last sample: the poses' 2 m/s.
                assert!(!e.has_odometry());
                assert!((p.x - 0.2 - 0.8).abs() < 1e-9, "stale: {}", p.x);
            } else {
                // Off: the last wheel speed is held (the behaviour before).
                assert!((p.x - 0.2 - 2.0).abs() < 1e-9, "off: {}", p.x);
            }
        }
        // Back after the gap: no velocity across it (0.1 m over 0.48 s), two new samples.
        let mut e = PoseExtrapolator::new(0.001);
        e.set_odometry_timeout(0.2);
        e.add_pose(0.0, Pose2::IDENTITY);
        e.add_pose(0.1, Pose2::new(0.2, 0.0, 0.0));
        odo(&mut e, 0.1, 0.0);
        odo(&mut e, 0.12, 0.1);
        e.extrapolate(0.5);
        odo(&mut e, 0.6, 0.2);
        assert!((e.linear_velocity()[0] - 2.0).abs() < 1e-9);
        odo(&mut e, 0.62, 0.26);
        assert!((e.linear_velocity()[0] - 3.0).abs() < 1e-9);
    }

    #[test]
    fn seeded_pose_velocity_until_two_poses() {
        let mut e = PoseExtrapolator::new(0.001);
        e.add_pose(0.0, Pose2::IDENTITY);
        e.set_pose_velocity([3.0, 0.0]);
        let p = e.extrapolate(0.1);
        assert!((p.x - 0.3).abs() < 1e-9, "{}", p.x);
    }

    #[test]
    fn gravity_tilt_follows_the_accelerometer() {
        let mut e = PoseExtrapolator::new(0.001);
        assert!(e.gravity_tilt(0.0).is_none());
        e.enable_gravity(10.0);
        // Accelerating forward at 3 m/s² for 1 s (100 Hz), from a level start.
        e.add_imu(ImuSample {
            time: 0.0,
            gyro_z: 0.0,
        });
        e.add_linear_acceleration(0.0, [0.0, 0.0, 9.81]);
        e.add_pose(0.0, Pose2::IDENTITY);
        for k in 1..=100 {
            let t = k as f64 * 0.01;
            e.add_imu(ImuSample { time: t, gyro_z: 0.0 });
            e.add_linear_acceleration(t, [3.0, 0.0, 9.81]);
        }
        let q = e.gravity_tilt(1.0 + 1e-6).unwrap();
        let x = q.rotate([1.0, 0.0, 0.0]);
        let alpha = 1.0 - (-0.1f64).exp();
        assert!((x[2] - (3.0 * alpha / 9.81)).abs() < 2e-3, "{x:?}");
        // The pose path is unchanged by gravity tracking.
        let p = e.extrapolate(0.5);
        assert_eq!(p, Pose2::IDENTITY);
        // Advancing the pose consumes the samples; the estimate continues from there.
        e.add_pose(0.5, Pose2::IDENTITY);
        let q2 = e.gravity_tilt(1.0 + 1e-6).unwrap();
        assert!((q2.rotate([1.0, 0.0, 0.0])[2] - x[2]).abs() < 1e-9);
    }

    #[test]
    fn gravity_without_accelerometer_is_identity() {
        let mut e = PoseExtrapolator::new(0.001);
        e.enable_gravity(10.0);
        e.add_pose(0.0, Pose2::IDENTITY);
        for k in 0..10 {
            e.add_imu(ImuSample {
                time: k as f64 * 0.01,
                gyro_z: 0.5,
            });
        }
        let q = e.gravity_tilt(0.2).unwrap();
        let x = q.rotate([1.0, 0.0, 0.0]);
        assert!((x[0] - 1.0).abs() < 1e-12 && x[2].abs() < 1e-12, "{x:?}");
    }

    #[test]
    fn gyro_overrides_pose_rate() {
        let mut e = PoseExtrapolator::new(0.001);
        e.add_pose(0.0, Pose2::IDENTITY);
        for k in 0..=20 {
            e.add_imu(ImuSample {
                time: k as f64 * 0.01,
                gyro_z: 1.0,
            });
        }
        let p = e.extrapolate(0.1);
        assert!((p.theta - 0.1).abs() < 1e-9, "{}", p.theta);
    }
}
