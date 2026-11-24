//! 2D rigid transforms (the 2D part of `cartographer/transform/rigid_transform.h`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use std::f64::consts::{PI, TAU};

/// Normalises an angle to [-pi, pi].
#[inline]
pub fn normalize_angle(a: f64) -> f64 {
    let mut a = a % TAU;
    if a > PI {
        a -= TAU;
    } else if a < -PI {
        a += TAU;
    }
    a
}

/// Rigid 2D transform: rotate by `theta`, then translate by `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Pose2 {
    pub x: f64,
    pub y: f64,
    pub theta: f64,
}

impl Pose2 {
    pub const IDENTITY: Pose2 = Pose2 {
        x: 0.0,
        y: 0.0,
        theta: 0.0,
    };

    pub const fn new(x: f64, y: f64, theta: f64) -> Self {
        Self { x, y, theta }
    }

    pub fn translation(x: f64, y: f64) -> Self {
        Self::new(x, y, 0.0)
    }

    /// `self * other`.
    #[inline]
    pub fn compose(&self, o: &Pose2) -> Pose2 {
        let (s, c) = self.theta.sin_cos();
        Pose2 {
            x: self.x + c * o.x - s * o.y,
            y: self.y + s * o.x + c * o.y,
            theta: normalize_angle(self.theta + o.theta),
        }
    }

    #[inline]
    pub fn inverse(&self) -> Pose2 {
        let (s, c) = self.theta.sin_cos();
        Pose2 {
            x: -(c * self.x + s * self.y),
            y: -(-s * self.x + c * self.y),
            theta: normalize_angle(-self.theta),
        }
    }

    /// `self.inverse() * other`: `other` expressed in this frame.
    #[inline]
    pub fn between(&self, other: &Pose2) -> Pose2 {
        self.inverse().compose(other)
    }

    #[inline]
    pub fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        let (s, c) = self.theta.sin_cos();
        [self.x + c * p[0] - s * p[1], self.y + s * p[0] + c * p[1]]
    }

    /// Transform of single-precision points as Cartographer does (`Rigid3f` in float).
    #[inline]
    pub fn apply_f32(&self, p: [f32; 2]) -> [f32; 2] {
        let (s, c) = (self.theta as f32).sin_cos();
        [
            self.x as f32 + c * p[0] - s * p[1],
            self.y as f32 + s * p[0] + c * p[1],
        ]
    }

    pub fn norm(&self) -> f64 {
        self.x.hypot(self.y)
    }

    /// Linear interpolation of two poses (shortest-arc angle).
    pub fn interpolate(a: &Pose2, b: &Pose2, t: f64) -> Pose2 {
        Pose2 {
            x: a.x + t * (b.x - a.x),
            y: a.y + t * (b.y - a.y),
            theta: normalize_angle(a.theta + t * normalize_angle(b.theta - a.theta)),
        }
    }
}

/// Rotates single-precision points by `angle` (f32 math, like `Rigid3f::Rotation`).
pub fn rotate_points(points: &[[f32; 2]], angle: f32) -> Vec<[f32; 2]> {
    let (s, c) = angle.sin_cos();
    points
        .iter()
        .map(|p| [c * p[0] - s * p[1], s * p[0] + c * p[1]])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_inverse_is_identity() {
        let a = Pose2::new(1.0, -2.0, 0.7);
        let i = a.compose(&a.inverse());
        assert!(i.x.abs() < 1e-12 && i.y.abs() < 1e-12 && i.theta.abs() < 1e-12);
        let b = Pose2::new(0.3, 0.2, -2.5);
        let r = a.between(&a.compose(&b));
        assert!((r.x - b.x).abs() < 1e-12 && (r.y - b.y).abs() < 1e-12);
        assert!((r.theta - b.theta).abs() < 1e-12);
    }

    #[test]
    fn angles_wrap() {
        assert!((normalize_angle(3.0 * PI) - PI).abs() < 1e-12);
        assert!((normalize_angle(-3.5 * PI) - 0.5 * PI).abs() < 1e-12);
    }
}
