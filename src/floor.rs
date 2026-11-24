//! Per-beam floor rejection (2026-11-15-floor-mask): drop the returns that lie on the floor line
//! of the current scan instead of a fixed bearing/range band.
//!
//! A lidar whose scan plane is tilted towards the floor meets a flat floor along a straight line
//! of the scan plane (the intersection of two planes). In inverse range that line is linear in
//! the bearing `b` of the laser frame:
//!
//! `1/r_floor(b) = a cos b + b_ sin b`,  with a = sin(pitch)/h, b_ = −cos(pitch)·sin(roll)/h
//!
//! (pitch nose-down +, roll left side up +, h the laser height). Only the two coefficients are
//! needed, never h or the tilt on their own: they are measured from the scans (the floor
//! returns' own line), so an unknown laser height does not enter the rule.
//!
//! Per scan:
//! 1. Prior line: the static line of the mounted lidar plus the change with the chassis attitude,
//!    which follows the acceleration: `a = a0 + a_per_accel_x·f_x`, `b_ = b0 + b_per_accel_y·f_y`
//!    with f the accelerometer's specific force in the car frame (x forward, y left), low-passed
//!    (`accel_tau_s`). Without accelerometer samples f = 0.
//! 2. Per-scan fit (`fit`): least squares of `1/r = a cos b + b_ sin b` on the returns within
//!    `search_window` (relative, in inverse range) of the prior, then re-gated around each new
//!    line with windows shrinking geometrically to `tolerance` (4 fits). Accepted when the last
//!    gate keeps at least `min_inliers` returns spanning at least `min_span_rad` of bearing;
//!    otherwise the prior is used. The fit follows the floor actually seen, including its
//!    unevenness and the attitude the accelerometer does not explain.
//! 3. Every return with `|1/r − 1/r_floor(b)| < tolerance / r_floor(b)` where the line lies
//!    within `max_range` (1/r_floor > 1/max_range) is dropped (set to NaN, like an invalid beam).
//!    Returns nearer than the floor line (walls, obstacles above the floor) and beyond it (the
//!    lidar does see walls behind a grazing floor) are kept.
//!
//! Off by default (`LocalizerOptions::floor_reject = None`): the scans are not touched.

use crate::range_data::LaserScan;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloorRejectOptions {
    /// Measured: static floor line of the mounted lidar, `1/r = a0 cos b + b0 sin b` [1/m], at
    /// zero specific force (median per-scan fit of a recorded drive regressed on the
    /// accelerometer). Real car (2026-11-11 runs): a0 0.2825, b0 0.0579 (floor 3.54 m ahead).
    pub a0: f64,
    pub b0: f64,
    /// Measured: change of `a` per m/s² of specific force along the car's x axis and of `b_`
    /// per m/s² along y [1/m per m/s²] (chassis pitch and roll under load). Real car: −0.0131
    /// (accelerating moves the floor out) and −0.0246.
    pub a_per_accel_x: f64,
    pub b_per_accel_y: f64,
    /// Knob: half-width of the dropped band relative to the floor's inverse range (≈ relative
    /// range). Derived from the measured spread: p99 of the floor returns' relative distance from
    /// their own scan's line (real car 0.08).
    pub tolerance: f64,
    /// Derived: only where the floor line lies nearer than this [m]; beyond it the lidar returns
    /// almost no floor (real car: 99.6 % of the floor returns where the line is within 6 m).
    pub max_range: f64,
    /// Derived: candidate window of the per-scan fit around the prior (relative, inverse range):
    /// p99 of the prior's error against the per-scan line (real car 0.35).
    pub search_window: f64,
    /// Fixed: an accepted per-scan fit has at least this many inliers ...
    pub min_inliers: usize,
    /// ... spanning at least this much bearing [rad].
    pub min_span_rad: f64,
    /// Fixed: time constant of the accelerometer low-pass [s].
    pub accel_tau_s: f64,
    /// Per-scan fit on (true) or the prior alone (false, diagnostic).
    pub fit: bool,
    /// Returns nearer than this are never floor [m] (fixed).
    pub min_range: f64,
}

impl FloorRejectOptions {
    /// Values measured on the real car (SRX_R_1, Hokuyo, 2026-11-11 recordings; results
    /// 2026-11-15-floor-mask).
    pub fn real_car() -> Self {
        Self {
            a0: 0.2825,
            b0: 0.0579,
            a_per_accel_x: -0.0131,
            b_per_accel_y: -0.0246,
            tolerance: 0.08,
            max_range: 6.0,
            search_window: 0.35,
            min_inliers: 40,
            min_span_rad: 40f64.to_radians(),
            accel_tau_s: 0.05,
            fit: true,
            min_range: 0.3,
        }
    }
}

/// Counters over all scans.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FloorRejectStats {
    pub scans: usize,
    /// Scans whose per-scan fit was accepted.
    pub fitted: usize,
    pub removed: usize,
    pub finite: usize,
}

/// The floor line used on one scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloorLine {
    pub time: f64,
    pub a: f64,
    pub b: f64,
    pub prior_a: f64,
    pub prior_b: f64,
    pub fitted: bool,
    pub inliers: usize,
    pub removed: usize,
    pub accel: [f64; 2],
}

#[derive(Debug, Clone)]
pub struct FloorRejector {
    pub options: FloorRejectOptions,
    accel: [f64; 2],
    accel_time: Option<f64>,
    pub stats: FloorRejectStats,
    /// Line of the last scan.
    pub last: Option<FloorLine>,
}

impl FloorRejector {
    pub fn new(options: FloorRejectOptions) -> Self {
        Self {
            options,
            accel: [0.0; 2],
            accel_time: None,
            stats: FloorRejectStats::default(),
            last: None,
        }
    }

    /// Accelerometer specific force in the car frame (x forward, y left) [m/s²]; first-order
    /// low-pass with `accel_tau_s`. Samples older than the last one are ignored.
    pub fn add_accel(&mut self, time: f64, fx: f64, fy: f64) {
        match self.accel_time {
            None => self.accel = [fx, fy],
            Some(t) if time < t => return,
            Some(t) => {
                let k = 1.0 - (-(time - t) / self.options.accel_tau_s).exp();
                self.accel[0] += k * (fx - self.accel[0]);
                self.accel[1] += k * (fy - self.accel[1]);
            }
        }
        self.accel_time = Some(time);
    }

    /// Prior floor line (a, b) from the static line and the filtered acceleration.
    pub fn prior(&self) -> (f64, f64) {
        let o = &self.options;
        (
            o.a0 + o.a_per_accel_x * self.accel[0],
            o.b0 + o.b_per_accel_y * self.accel[1],
        )
    }

    /// Drops the floor returns of `scan` (set to NaN); returns the number dropped.
    pub fn apply(&mut self, scan: &mut LaserScan) -> usize {
        let o = self.options;
        let n = scan.ranges.len();
        let (pa, pb) = self.prior();
        let qmin = 1.0 / o.max_range;
        // Bearing terms and inverse ranges (NaN for beams that are not candidates at all).
        let mut cb = Vec::with_capacity(n);
        let mut sb = Vec::with_capacity(n);
        let mut q = Vec::with_capacity(n);
        let mut finite = 0usize;
        for (i, &r) in scan.ranges.iter().enumerate() {
            let a = scan.angle_min as f64 + i as f64 * scan.angle_increment as f64;
            let (s, c) = a.sin_cos();
            cb.push(c);
            sb.push(s);
            let ok = r.is_finite() && r > 0.0;
            if ok {
                finite += 1;
            }
            q.push(if ok && r as f64 > o.min_range {
                1.0 / r as f64
            } else {
                f64::NAN
            });
        }
        let gate = |la: f64, lb: f64, g: f64, i: usize| -> bool {
            let ql = la * cb[i] + lb * sb[i];
            ql > qmin && (q[i] - ql).abs() < g * ql
        };
        let (mut la, mut lb) = (pa, pb);
        let mut fitted = false;
        let mut inliers = 0usize;
        if o.fit {
            let mut w: Vec<bool> = (0..n).map(|i| gate(pa, pb, o.search_window, i)).collect();
            let mut ok = w.iter().filter(|&&x| x).count() >= o.min_inliers;
            if ok {
                let steps = 4usize;
                for k in 0..steps {
                    // Window of this step: geometric from search_window to tolerance.
                    let g = o.search_window
                        * (o.tolerance / o.search_window).powf(k as f64 / (steps - 1) as f64);
                    let (mut scc, mut scs, mut sss, mut sqc, mut sqs) = (0.0, 0.0, 0.0, 0.0, 0.0);
                    for i in 0..n {
                        if w[i] {
                            scc += cb[i] * cb[i];
                            scs += cb[i] * sb[i];
                            sss += sb[i] * sb[i];
                            sqc += q[i] * cb[i];
                            sqs += q[i] * sb[i];
                        }
                    }
                    let det = scc * sss - scs * scs;
                    if det.abs() < 1e-12 {
                        ok = false;
                        break;
                    }
                    la = (sqc * sss - sqs * scs) / det;
                    lb = (scc * sqs - scs * sqc) / det;
                    let mut cnt = 0usize;
                    for i in 0..n {
                        w[i] = gate(la, lb, g, i);
                        cnt += w[i] as usize;
                    }
                    if cnt < o.min_inliers {
                        ok = false;
                        break;
                    }
                    inliers = cnt;
                }
                if ok {
                    // Bearing span of the last gate's inliers.
                    let first = w.iter().position(|&x| x);
                    let last = w.iter().rposition(|&x| x);
                    let span = match (first, last) {
                        (Some(f), Some(l)) => (l - f) as f64 * scan.angle_increment.abs() as f64,
                        _ => 0.0,
                    };
                    ok = span >= o.min_span_rad;
                }
            }
            if ok {
                fitted = true;
            } else {
                (la, lb) = (pa, pb);
                inliers = 0;
            }
        }
        let mut removed = 0usize;
        for i in 0..n {
            if q[i].is_finite() && gate(la, lb, o.tolerance, i) {
                scan.ranges[i] = f32::NAN;
                removed += 1;
            }
        }
        self.stats.scans += 1;
        self.stats.fitted += fitted as usize;
        self.stats.removed += removed;
        self.stats.finite += finite;
        self.last = Some(FloorLine {
            time: scan.time,
            a: la,
            b: lb,
            prior_a: pa,
            prior_b: pb,
            fitted,
            inliers,
            removed,
            accel: self.accel,
        });
        removed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic scan: floor line 3.5 m ahead (even beams return it), the odd beams behind a
    /// grazing floor see a wall 8 m ahead, an obstacle at 2 m covers 10..20 deg. The floor is
    /// dropped, the wall and the obstacle are kept.
    #[test]
    fn drops_floor_keeps_walls() {
        let n = 1081;
        let amin = -135f32.to_radians();
        let inc = 270f32.to_radians() / (n - 1) as f32;
        let (a, b) = (1.0 / 3.5, 0.05);
        let mut ranges = Vec::with_capacity(n);
        let mut expect_drop = Vec::with_capacity(n);
        for i in 0..n {
            let t = (amin + i as f32 * inc) as f64;
            let qf = a * t.cos() + b * t.sin();
            let rf = if qf > 0.0 { 1.0 / qf } else { f64::INFINITY };
            let wall = if t.cos() > 0.2 { 8.0 / t.cos() } else { 30.0 };
            let box_ = (10f64.to_radians()..20f64.to_radians()).contains(&t);
            let (r, drop) = if box_ {
                (2.0, false)
            } else if rf < wall && i % 2 == 0 {
                (rf, rf < 6.0)
            } else {
                (wall, false)
            };
            ranges.push(r as f32);
            expect_drop.push(drop);
        }
        let mut s = LaserScan {
            time: 1.0,
            angle_min: amin,
            angle_increment: inc,
            time_increment: 0.0,
            ranges: ranges.clone(),
        };
        let mut fr = FloorRejector::new(FloorRejectOptions {
            a0: 0.25,
            b0: 0.03,
            ..FloorRejectOptions::real_car()
        });
        let removed = fr.apply(&mut s);
        let l = fr.last.unwrap();
        assert!(l.fitted, "{l:?}");
        assert!((l.a - a).abs() < 1e-6 && (l.b - b).abs() < 1e-6, "{l:?}");
        for i in 0..n {
            if expect_drop[i] {
                assert!(s.ranges[i].is_nan(), "floor beam {i} kept");
            } else {
                assert_eq!(s.ranges[i], ranges[i], "beam {i} dropped");
            }
        }
        assert_eq!(removed, expect_drop.iter().filter(|&&x| x).count());
    }

    #[test]
    fn accel_moves_prior() {
        let mut fr = FloorRejector::new(FloorRejectOptions::real_car());
        fr.add_accel(0.0, 5.0, 0.0);
        fr.add_accel(1.0, 5.0, 0.0);
        let (a, _) = fr.prior();
        assert!((a - (0.2825 - 0.0131 * 5.0)).abs() < 1e-9);
    }
}
