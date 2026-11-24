//! IMU orientation tracker with the accelerometer gravity estimate (`mapping/imu_tracker.cc`),
//! and the gravity alignment 2D local SLAM applies to each scan
//! (`LocalTrajectoryBuilder2D::AddAccumulatedRangeData`: `TransformToGravityAlignedFrame`,
//! then `CropRangeData(min_z, max_z)`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.
//
// 2D reduction: the tracker is integrated in 3D as in Cartographer, fed with the yaw rate only
// (the stack's 2D inputs carry no roll/pitch rate) and the 3D specific force. What reaches the
// 2D pipeline is the tilt part of the orientation (`tilt`), i.e. the rotation that brings the
// estimated gravity onto +z with the yaw removed; the yaw itself stays with the extrapolator's
// gyro integration (`extrapolator.rs`), which is the same heading up to second-order terms.

/// Unit quaternion `w + xi + yj + zk` (Eigen's convention: `q * v` rotates `v`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Quat {
    pub const IDENTITY: Quat = Quat {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub fn mul(&self, o: &Quat) -> Quat {
        Quat {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
    }

    pub fn conjugate(&self) -> Quat {
        Quat {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    pub fn normalized(&self) -> Quat {
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        Quat {
            w: self.w / n,
            x: self.x / n,
            y: self.y / n,
            z: self.z / n,
        }
    }

    pub fn rotate(&self, v: [f64; 3]) -> [f64; 3] {
        let m = self.matrix();
        [
            m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
        ]
    }

    pub fn matrix(&self) -> [[f64; 3]; 3] {
        let Quat { w, x, y, z } = *self;
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// Yaw of the rotated x axis (`transform::GetYaw`).
    pub fn yaw(&self) -> f64 {
        let m = self.matrix();
        m[1][0].atan2(m[0][0])
    }

    pub fn from_yaw(yaw: f64) -> Quat {
        let (s, c) = (0.5 * yaw).sin_cos();
        Quat {
            w: c,
            x: 0.0,
            y: 0.0,
            z: s,
        }
    }

    /// `transform::AngleAxisVectorToRotationQuaternion` (linearized below 1e-8 rad²).
    pub fn from_angle_axis(v: [f64; 3]) -> Quat {
        let sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let (mut scale, mut w) = (0.5, 1.0);
        if sq > 1e-8 {
            let n = sq.sqrt();
            scale = (0.5 * n).sin() / n;
            w = (0.5 * n).cos();
        }
        Quat {
            w,
            x: scale * v[0],
            y: scale * v[1],
            z: scale * v[2],
        }
    }

    /// `Eigen::Quaterniond::FromTwoVectors(a, b)`: the shortest rotation taking `a` to `b`.
    pub fn from_two_vectors(a: [f64; 3], b: [f64; 3]) -> Quat {
        let n = |v: [f64; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            [v[0] / l, v[1] / l, v[2] / l]
        };
        let (v0, v1) = (n(a), n(b));
        let c = v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2];
        if c < -1.0 + 1e-12 {
            // Antiparallel: half turn about any axis orthogonal to v0.
            let ax = if v0[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let o = n([
                v0[1] * ax[2] - v0[2] * ax[1],
                v0[2] * ax[0] - v0[0] * ax[2],
                v0[0] * ax[1] - v0[1] * ax[0],
            ]);
            return Quat {
                w: 0.0,
                x: o[0],
                y: o[1],
                z: o[2],
            };
        }
        let axis = [
            v0[1] * v1[2] - v0[2] * v1[1],
            v0[2] * v1[0] - v0[0] * v1[2],
            v0[0] * v1[1] - v0[1] * v1[0],
        ];
        let s = ((1.0 + c) * 2.0).sqrt();
        Quat {
            w: 0.5 * s,
            x: axis[0] / s,
            y: axis[1] / s,
            z: axis[2] / s,
        }
    }

    /// The tilt part `R_z(-yaw) * q`: depends only on where `q` puts gravity, not on heading.
    pub fn tilt(&self) -> Quat {
        Quat::from_yaw(-self.yaw()).mul(self).normalized()
    }
}

/// `ImuTracker`: orientation from the gyro, with roll/pitch pulled towards the
/// accelerometer's gravity direction by an exponential moving average.
#[derive(Debug, Clone, Copy)]
pub struct ImuTracker {
    gravity_time_constant: f64,
    time: f64,
    last_linear_acceleration_time: Option<f64>,
    orientation: Quat,
    gravity: [f64; 3],
    angular_velocity: [f64; 3],
}

impl ImuTracker {
    pub fn new(gravity_time_constant: f64, time: f64) -> Self {
        Self {
            gravity_time_constant,
            time,
            last_linear_acceleration_time: None,
            orientation: Quat::IDENTITY,
            gravity: [0.0, 0.0, 1.0],
            angular_velocity: [0.0; 3],
        }
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn orientation(&self) -> Quat {
        self.orientation
    }

    /// Rotates by the last angular velocity up to `time` (zero-order hold).
    pub fn advance(&mut self, time: f64) {
        let dt = (time - self.time).max(0.0);
        let w = self.angular_velocity;
        let r = Quat::from_angle_axis([w[0] * dt, w[1] * dt, w[2] * dt]);
        self.orientation = self.orientation.mul(&r).normalized();
        self.gravity = r.conjugate().rotate(self.gravity);
        self.time = self.time.max(time);
    }

    pub fn add_linear_acceleration(&mut self, a: [f64; 3]) {
        let dt = match self.last_linear_acceleration_time {
            Some(t) => self.time - t,
            None => f64::INFINITY,
        };
        self.last_linear_acceleration_time = Some(self.time);
        let alpha = 1.0 - (-dt / self.gravity_time_constant).exp();
        for k in 0..3 {
            self.gravity[k] = (1.0 - alpha) * self.gravity[k] + alpha * a[k];
        }
        // Rotate the orientation so that it agrees with the gravity estimate.
        let up = self.orientation.conjugate().rotate([0.0, 0.0, 1.0]);
        let r = Quat::from_two_vectors(self.gravity, up);
        self.orientation = self.orientation.mul(&r).normalized();
    }

    pub fn add_angular_velocity(&mut self, w: [f64; 3]) {
        self.angular_velocity = w;
    }
}

/// Gravity alignment options (Cartographer `imu_gravity_time_constant`, `min_z`, `max_z`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GravityOptions {
    pub time_constant: f64,
    /// Returns and misses whose gravity-aligned height leaves `[min_z, max_z]` are dropped
    /// (the scan plane is taken as z = 0 of the tracking frame).
    pub min_z: f32,
    pub max_z: f32,
}

impl Default for GravityOptions {
    /// Cartographer's 2D defaults (`trajectory_builder_2d.lua`), also the stack's.
    fn default() -> Self {
        Self {
            time_constant: 10.0,
            min_z: -0.8,
            max_z: 2.0,
        }
    }
}

/// Applies the tilt to planar points (z = 0) and crops them by height.
pub fn align_points(tilt: &Quat, pts: &[[f32; 2]], min_z: f32, max_z: f32) -> Vec<[f32; 2]> {
    let m = tilt.matrix();
    pts.iter()
        .filter_map(|p| {
            let (x, y) = (p[0] as f64, p[1] as f64);
            let z = (m[2][0] * x + m[2][1] * y) as f32;
            (z >= min_z && z <= max_z).then(|| {
                [
                    (m[0][0] * x + m[0][1] * y) as f32,
                    (m[1][0] * x + m[1][1] * y) as f32,
                ]
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: [f64; 3], b: [f64; 3], tol: f64) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() < tol)
    }

    #[test]
    fn first_acceleration_sets_the_tilt() {
        // A body pitched nose up by 5 deg: its accelerometer reads the up direction leaning
        // towards +x.
        let p = 5f64.to_radians();
        let mut t = ImuTracker::new(10.0, 0.0);
        t.add_linear_acceleration([9.81 * p.sin(), 0.0, 9.81 * p.cos()]);
        let q = t.orientation();
        // The orientation maps the measured gravity onto +z.
        let g = q.rotate([p.sin(), 0.0, p.cos()]);
        assert!(close(g, [0.0, 0.0, 1.0], 1e-9), "{g:?}");
        // Its tilt maps the body x axis up by the pitch (a point ahead is higher).
        let x = q.tilt().rotate([1.0, 0.0, 0.0]);
        assert!((x[2] - p.sin()).abs() < 1e-9 && x[1].abs() < 1e-12, "{x:?}");
    }

    #[test]
    fn gravity_follows_with_the_time_constant() {
        let mut t = ImuTracker::new(10.0, 0.0);
        t.add_linear_acceleration([0.0, 0.0, 9.81]);
        // 1 s of 3 m/s² forward acceleration at 100 Hz: the estimate moves 1 - e^-0.1 of the way.
        for k in 1..=100 {
            t.advance(k as f64 * 0.01);
            t.add_linear_acceleration([3.0, 0.0, 9.81]);
        }
        let alpha = 1.0 - (-0.1f64).exp();
        let expect = (alpha * 3.0).atan2(9.81);
        let x = t.orientation().tilt().rotate([1.0, 0.0, 0.0]);
        // Read as a nose-up pitch (forward acceleration looks like gravity leaning forward):
        // points ahead are lifted, so their planar projection shortens.
        assert!((x[2] - expect.sin()).abs() < 2e-3, "{x:?} vs {expect}");
    }

    #[test]
    fn yaw_rate_integrates_and_keeps_the_tilt() {
        let mut t = ImuTracker::new(10.0, 0.0);
        t.add_linear_acceleration([0.0, 0.0, 9.81]);
        t.add_angular_velocity([0.0, 0.0, 1.0]);
        t.advance(0.5);
        assert!((t.orientation().yaw() - 0.5).abs() < 1e-12);
        let tl = t.orientation().tilt();
        assert!(close(tl.rotate([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], 1e-12));
    }

    #[test]
    fn tilt_is_independent_of_heading() {
        let mut a = ImuTracker::new(10.0, 0.0);
        let mut b = a;
        a.add_linear_acceleration([1.0, 0.5, 9.7]);
        b.add_angular_velocity([0.0, 0.0, 2.0]);
        b.advance(1.0);
        b.add_linear_acceleration([1.0, 0.5, 9.7]);
        let (ta, tb) = (a.orientation().tilt(), b.orientation().tilt());
        for v in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            assert!(close(ta.rotate(v), tb.rotate(v), 1e-9));
        }
    }

    #[test]
    fn align_points_projects_and_crops() {
        let p = 10f64.to_radians();
        let tilt = Quat {
            w: (0.5 * p).cos(),
            x: 0.0,
            y: -(0.5 * p).sin(), // rotation about -y: x axis goes up
            z: 0.0,
        };
        let out = align_points(&tilt, &[[10.0, 0.0], [20.0, 0.0], [0.0, 3.0]], -0.8, 2.0);
        // 10 m ahead: 1.74 m up (kept, shortened by cos 10°); 20 m: 3.5 m up (cropped).
        assert_eq!(out.len(), 2);
        assert!((out[0][0] - 10.0 * p.cos() as f32).abs() < 1e-4, "{out:?}");
        assert!((out[1][1] - 3.0).abs() < 1e-6);
    }
}
