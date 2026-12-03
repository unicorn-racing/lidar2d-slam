//! Relocalization (ambiguity check), async correction, and map export round trip.

use unicorn_slam::extrapolator::{ImuSample, OdometrySample};
use unicorn_slam::grid::{MapLimits, ProbabilityGrid};
use unicorn_slam::inserter::ProbabilityGridInserter;
use unicorn_slam::io::rosmap::{load_ros_map, FrozenMap, OccupancyImage};
use unicorn_slam::localization::{
    Localizer, LocalizerOptions, RelocOutcome, RelocVerdict, RelocalizationOptions, SlipGateOptions,
};
use unicorn_slam::range_data::RangeData;
use unicorn_slam::scan_matching::fast_csm::{FastCorrelativeScanMatcher, FastCsmOptions};
use unicorn_slam::Pose2;

/// An L-shaped room (asymmetric, so the pose is unique) observed from the origin.
fn room() -> (ProbabilityGrid, Vec<[f32; 2]>) {
    let mut pts = Vec::new();
    for i in 0..80 {
        let t = i as f32 * 0.05;
        pts.push([3.025, -2.0 + t]); // right wall
        pts.push([-2.0 + t * 1.25, 2.025]); // top wall
        if i < 30 {
            pts.push([-1.025, -2.0 + t]); // short left wall
        }
    }
    let mut g = ProbabilityGrid::new(MapLimits::new(0.05, [6.0, 6.0], 240, 240));
    let ins = ProbabilityGridInserter::new(0.55, 0.49, true);
    // Enough observations that free cells pass map_server's free threshold (p < 0.196).
    for _ in 0..60 {
        ins.insert(
            &RangeData {
                origin: [0.0, 0.0],
                returns: pts.clone(),
                misses: vec![],
            },
            &mut g,
        );
    }
    (g, pts)
}

#[test]
fn full_submap_top2_finds_pose_and_a_distinct_runner_up() {
    let (g, pts) = room();
    let m = FastCorrelativeScanMatcher::new(&g, FastCsmOptions::default());
    // The scan as seen from a pose rotated and shifted in the room.
    let truth = Pose2::new(0.4, -0.3, 0.3);
    let local: Vec<[f32; 2]> = pts.iter().map(|p| truth.inverse().apply_f32(*p)).collect();
    let (best, second) = m.match_full_submap_top2(&local, 0.3, 1.0, 30f64.to_radians());
    let (bp, bs) = best.expect("best");
    assert!(
        (bp.x - truth.x).abs() < 0.08
            && (bp.y - truth.y).abs() < 0.08
            && (bp.theta - truth.theta).abs() < 0.05,
        "{bp:?}"
    );
    if let Some((sp, ss)) = second {
        assert!(ss <= bs);
        let far = (sp.x - bp.x).hypot(sp.y - bp.y) >= 1.0
            || (sp.theta - bp.theta).abs() >= 30f64.to_radians() - 1e-9;
        assert!(far, "runner-up must be distinct: {sp:?} vs {bp:?}");
    }
}

#[test]
fn occupancy_image_round_trips_through_ros_map() {
    let (g, _) = room();
    let img = OccupancyImage::from_grid(&g);
    let dir = std::env::temp_dir().join(format!("ur_slam_map_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (pgm, yaml) = (dir.join("m.pgm"), dir.join("m.yaml"));
    img.write(&pgm, &yaml).unwrap();
    let back = load_ros_map(&yaml, 0.05).unwrap();
    // A wall cell stays occupied after the round trip.
    let c = back.limits().cell_index([3.025, 0.0]);
    assert!(back.probability(c) > 0.5, "{}", back.probability(c));
    let free = back.limits().cell_index([0.5, 0.0]);
    assert!(back.is_known(free) && back.probability(free) < 0.5);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(img.ros_data().len(), img.width * img.height);
}

fn localizer() -> Localizer {
    let (g, _) = room();
    let mut o = LocalizerOptions::stack(false, false);
    o.relocalization = Some(RelocalizationOptions::default());
    let mut l = Localizer::new(FrozenMap::from_grid(g, "test"), o, Pose2::IDENTITY);
    l.async_relocalization = true;
    l
}

#[test]
fn async_relocalization_without_a_pose_initializes() {
    let mut l = localizer();
    let out = RelocOutcome {
        accepted: Some(Pose2::new(1.0, 2.0, 0.5)),
        verdict: RelocVerdict::Accepted,
        best: None,
        second: None,
        ms: 1.0,
        accepted_score: None,
        current_score: None,
        current_raw_score: None,
    };
    assert!(l.apply_relocalization(&out));
    assert!(l.has_initial_pose());
    assert_eq!(l.reloc_stats.accepted, 1);
}

#[test]
fn rejected_relocalization_changes_nothing() {
    let mut l = localizer();
    let out = RelocOutcome {
        accepted: None,
        verdict: RelocVerdict::Ambiguous,
        best: None,
        second: None,
        ms: 1.0,
        accepted_score: None,
        current_score: None,
        current_raw_score: None,
    };
    assert!(!l.apply_relocalization(&out));
    assert!(!l.has_initial_pose());
    assert_eq!(l.reloc_stats.rejected_ambiguous, 1);
}

/// The wheel-slip gate closes when the wheel speeds up faster than the tires allow and opens
/// again `hold_s` after the last trigger (no scans here, so only the friction criterion acts).
#[test]
fn slip_gate_closes_on_implausible_wheel_acceleration() {
    let (g, _) = room();
    let mut o = LocalizerOptions::stack(true, true);
    o.odom_speed_only = true;
    o.slip_gate = Some(SlipGateOptions {
        max_speed_error: 0.5,
        max_accel: 3.76,
        hold_s: 0.5,
        window_s: 0.1,
    });
    let mut l = Localizer::new(FrozenMap::from_grid(g, "test"), o, Pose2::IDENTITY);
    let (mut x, mut v, mut t) = (0.0, 1.0, 0.0);
    let mut states = Vec::new();
    while t < 2.0 {
        for k in 0..4 {
            l.add_imu(ImuSample {
                time: t + k as f64 * 0.005,
                gyro_z: 0.0,
            });
        }
        // 1 m/s, then 10 m/s² of wheel acceleration (wheelspin) from 0.5 to 0.7 s, then steady.
        if (0.5..0.7).contains(&t) {
            v += 10.0 * 0.02;
        }
        x += v * 0.02;
        t += 0.02;
        l.add_odometry(OdometrySample {
            time: t,
            pose: Pose2::new(x, 0.0, 0.0),
        });
        states.push((t, l.slip_gate_open()));
    }
    let open_at = |tq: f64| states.iter().find(|(ts, _)| *ts >= tq).unwrap().1;
    assert!(open_at(0.45), "steady 1 m/s keeps the gate open");
    assert!(!open_at(0.62), "10 m/s² closes it");
    assert!(!open_at(1.1), "held 0.5 s after the last trigger");
    assert!(open_at(1.4), "open again once the hold has passed");
    assert_eq!(l.gate_stats.closures, 1);
    assert!(l.gate_stats.accel_triggers > 0 && l.gate_stats.speed_triggers == 0);
}

/// The L-shaped room of `room()` moved `dx` along x, as a grid big enough to hold it.
fn room_at(dx: f32) -> (ProbabilityGrid, Vec<[f32; 2]>) {
    let (_, pts) = room();
    let pts: Vec<[f32; 2]> = pts.iter().map(|p| [p[0] + dx, p[1]]).collect();
    let mut g = ProbabilityGrid::new(MapLimits::new(0.05, [6.0 + dx as f64, 6.0], 240, 240));
    let ins = ProbabilityGridInserter::new(0.55, 0.49, true);
    for _ in 0..60 {
        ins.insert(
            &RangeData {
                origin: [dx, 0.0],
                returns: pts.clone(),
                misses: vec![],
            },
            &mut g,
        );
    }
    (g, pts)
}

/// Frozen-map constraints made while localizing a few scans in `room_at(dx)` from its true pose.
fn map_constraints(dx: f32, ros_map_distance_gate: bool) -> usize {
    let (g, pts) = room_at(dx);
    let mut o = LocalizerOptions::stack(false, false);
    o.ros_map_distance_gate = ros_map_distance_gate;
    let mut l = Localizer::new(FrozenMap::from_grid(g, "test"), o, Pose2::IDENTITY);
    let truth = Pose2::new(dx as f64 + 0.4, -0.3, 0.3);
    l.set_initial_pose(truth);
    // A 360-beam scan from the true pose: per beam the nearest wall point in its direction.
    let n = 360;
    let inc = std::f32::consts::TAU / n as f32;
    let amin = -std::f32::consts::PI;
    let mut ranges = vec![f32::INFINITY; n];
    for p in &pts {
        let q = truth.inverse().apply_f32(*p);
        let k = (((q[1].atan2(q[0]) - amin) / inc).round() as usize) % n;
        ranges[k] = ranges[k].min(q[0].hypot(q[1]));
    }
    for i in 0..5 {
        l.add_scan(&unicorn_slam::range_data::LaserScan {
            time: 0.025 * i as f64,
            angle_min: amin,
            angle_increment: inc,
            time_increment: 0.0,
            ranges: ranges.clone(),
        });
    }
    l.graph_stats().inter_constraints
}

/// A frozen map from one grid (a ROS map .yaml) is a single submap at the map origin, and
/// Cartographer's 15 m constraint-distance gate measured from there gave no scan farther than
/// 15 m from (0, 0) a frozen-map constraint (map `f`: the top half of the track; 2026-11-15).
#[test]
fn ros_map_is_constrained_far_from_its_origin() {
    assert!(map_constraints(0.0, false) > 0);
    assert!(map_constraints(0.0, true) > 0);
    // 20 m from the origin: constrained only without the old gate.
    assert!(map_constraints(20.0, false) > 0);
    assert_eq!(map_constraints(20.0, true), 0);
}

/// Odometry timeout: the age and staleness queries, and a gap in the wheel odometry (driver
/// silent while the car stood, e.g. the drive gate off) that must not read as wheelspin when it
/// comes back. Off (the default), the first sample after the gap gives the speed over the whole
/// gap and the next one a jump the friction check calls slip (measured here: one closure).
#[test]
fn odometry_timeout_ignores_the_gap() {
    let run = |timeout: f64| {
        let (g, _) = room();
        let mut o = LocalizerOptions::stack(true, true);
        o.odom_speed_only = true;
        o.slip_gate = Some(SlipGateOptions {
            max_speed_error: 0.5,
            max_accel: 3.76,
            hold_s: 0.5,
            window_s: 0.1,
        });
        let mut l = Localizer::new(FrozenMap::from_grid(g, "test"), o, Pose2::IDENTITY);
        l.set_odometry_timeout(timeout);
        assert_eq!(l.odometry_age(0.0), None);
        assert_eq!(l.odometry_stale(0.0), timeout > 0.0);
        let mut x = 0.0;
        let mut t: f64 = 0.0;
        let step = |l: &mut Localizer, t: f64, x: f64| {
            for k in 0..4 {
                l.add_imu(ImuSample {
                    time: t - 0.02 + k as f64 * 0.005,
                    gyro_z: 0.0,
                });
            }
            l.add_odometry(OdometrySample {
                time: t,
                pose: Pose2::new(x, 0.0, 0.0),
            });
        };
        // Standing, odometry at 50 Hz for 0.5 s.
        while t < 0.5 {
            t += 0.02;
            step(&mut l, t, x);
        }
        assert!(!l.odometry_stale(t + 0.1));
        assert!((l.odometry_age(t + 0.1).unwrap() - 0.1).abs() < 1e-9);
        // Silent for 1 s (the car stands), then 1 m/s from the first sample on.
        assert_eq!(l.odometry_stale(t + 1.0), timeout > 0.0);
        t += 1.0;
        step(&mut l, t, x);
        for _ in 0..10 {
            t += 0.02;
            x += 0.02;
            step(&mut l, t, x);
        }
        l.gate_stats.closures
    };
    assert_eq!(run(0.2), 0, "with the timeout the gap is not a wheel speed");
    assert_eq!(
        run(0.0),
        1,
        "off (before): the jump after the gap closes the gate"
    );
}
