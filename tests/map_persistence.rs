//! Mapping-mode map persistence: a map built by `Mapper` (inline and threaded graph) written
//! as `.pbstream`, read back, and loaded for localization.

use unicorn_slam::graph::pose_graph::PoseGraphOptions;
use unicorn_slam::io::pbstream::PbStream;
use unicorn_slam::io::rosmap::FrozenMap;
use unicorn_slam::local::LocalOptions;
use unicorn_slam::localization::{Localizer, LocalizerOptions};
use unicorn_slam::mapping::Mapper;
use unicorn_slam::range_data::LaserScan;
use unicorn_slam::Pose2;

/// Walls of a 16 m x 8 m room with a few boxes (segments).
fn world() -> Vec<[f64; 4]> {
    let mut w = vec![
        [-8.0, -4.0, 8.0, -4.0],
        [8.0, -4.0, 8.0, 4.0],
        [8.0, 4.0, -8.0, 4.0],
        [-8.0, 4.0, -8.0, -4.0],
    ];
    for (cx, cy, h) in [(-4.0, 1.5, 0.4), (0.5, -1.8, 0.3), (4.5, 2.0, 0.5), (2.0, 1.0, 0.2)] {
        w.push([cx - h, cy - h, cx + h, cy - h]);
        w.push([cx + h, cy - h, cx + h, cy + h]);
        w.push([cx + h, cy + h, cx - h, cy + h]);
        w.push([cx - h, cy + h, cx - h, cy - h]);
    }
    w
}

fn cast(p: &Pose2, a: f64, walls: &[[f64; 4]]) -> f32 {
    let (dx, dy) = ((p.theta + a).cos(), (p.theta + a).sin());
    let mut best = f64::INFINITY;
    for s in walls {
        let (ex, ey) = (s[2] - s[0], s[3] - s[1]);
        let den = dx * ey - dy * ex;
        if den.abs() < 1e-12 {
            continue;
        }
        let (wx, wy) = (s[0] - p.x, s[1] - p.y);
        let t = (wx * ey - wy * ex) / den;
        let u = (wx * dy - wy * dx) / den;
        if t > 0.0 && (0.0..=1.0).contains(&u) {
            best = best.min(t);
        }
    }
    if best < 30.0 {
        best as f32
    } else {
        f32::INFINITY
    }
}

fn scan(p: &Pose2, time: f64, walls: &[[f64; 4]]) -> LaserScan {
    let n = 541;
    let a0 = -135f64.to_radians();
    let inc = 270f64.to_radians() / (n - 1) as f64;
    LaserScan {
        time,
        angle_min: a0 as f32,
        angle_increment: inc as f32,
        time_increment: 0.0,
        ranges: (0..n).map(|k| cast(p, a0 + k as f64 * inc, walls)).collect(),
    }
}

/// A loop around the room at 1 m/s, scans at 20 Hz.
fn path(i: usize) -> Pose2 {
    let t = i as f64 * 0.05;
    let a = t / 6.0;
    Pose2::new(5.5 * a.cos(), 2.6 * a.sin(), a + std::f64::consts::FRAC_PI_2)
}

fn build(threaded: bool) -> Mapper {
    let mut lo = LocalOptions::stack_mapping();
    lo.use_imu_data = false;
    lo.submaps.num_range_data = 20;
    let mut go = PoseGraphOptions::stack_mapping();
    go.optimize_every_n_nodes = 30;
    let mut m = Mapper::new(lo, go, Pose2::IDENTITY, false);
    if threaded {
        m.use_threaded_graph();
    }
    let walls = world();
    for i in 0..500 {
        m.add_scan(&scan(&path(i), i as f64 * 0.05, &walls));
    }
    m
}

fn assert_same(a: &PbStream, b: &PbStream) {
    assert_eq!(a.submaps.len(), b.submaps.len());
    for (x, y) in a.submaps.iter().zip(&b.submaps) {
        assert_eq!((x.trajectory_id, x.submap_index), (y.trajectory_id, y.submap_index));
        assert_eq!(x.local_pose.x, y.local_pose.x);
        assert_eq!(x.local_pose.y, y.local_pose.y);
        let (gx, gy) = (x.global_pose.unwrap(), y.global_pose.unwrap());
        assert_eq!((gx.x, gx.y), (gy.x, gy.y));
        assert!((gx.theta - gy.theta).abs() < 1e-12, "{gx:?} {gy:?}");
        assert_eq!(x.num_range_data, y.num_range_data);
        assert_eq!(x.finished, y.finished);
        let (g1, g2) = (x.grid.as_ref().unwrap(), y.grid.as_ref().unwrap());
        assert_eq!(g1.limits(), g2.limits());
        assert_eq!(g1.cells(), g2.cells());
        assert_eq!(g1.known_box(), g2.known_box());
    }
    assert_eq!(a.nodes.len(), b.nodes.len());
    for (x, y) in a.nodes.iter().zip(&b.nodes) {
        assert_eq!((x.trajectory_id, x.node_index), (y.trajectory_id, y.node_index));
        assert!((x.time - y.time).abs() < 2e-7);
        assert_eq!((x.global_pose.x, x.global_pose.y), (y.global_pose.x, y.global_pose.y));
        assert!((x.global_pose.theta - y.global_pose.theta).abs() < 1e-12);
        let (l1, l2) = (x.local_pose.unwrap(), y.local_pose.unwrap());
        assert_eq!((l1.x, l1.y), (l2.x, l2.y));
        assert!((l1.theta - l2.theta).abs() < 1e-12);
        // The cloud is stored on a 1 mm raster.
        assert_eq!(x.cloud.len(), y.cloud.len());
        // (the writer's rounding: `round(p / 0.001)` in f32)
        let key = |p: &[f32; 2]| ((p[0] / 0.001).round() as i64, (p[1] / 0.001).round() as i64);
        let mut k1: Vec<_> = x.cloud.iter().map(key).collect();
        let mut k2: Vec<_> = y.cloud.iter().map(key).collect();
        k1.sort_unstable();
        k2.sort_unstable();
        assert_eq!(k1, k2);
    }
    assert_eq!(a.constraints.len(), b.constraints.len());
    for (x, y) in a.constraints.iter().zip(&b.constraints) {
        assert_eq!((x.submap, x.node, x.inter), (y.submap, y.node, y.inter));
        assert_eq!((x.relative.x, x.relative.y), (y.relative.x, y.relative.y));
        assert!((x.relative.theta - y.relative.theta).abs() < 1e-12);
        assert_eq!(x.translation_weight, y.translation_weight);
        assert_eq!(x.rotation_weight, y.rotation_weight);
    }
}

#[test]
fn mapper_map_round_trips_through_pbstream() {
    let mut m = build(false);
    let fin = m.finish_map().unwrap();
    let p = &fin.pbstream;
    assert!(p.submaps.iter().filter(|s| s.finished).count() >= 10, "{}", p.submaps.len());
    assert!(p.nodes.len() > 100);
    assert!(p.constraints.iter().any(|c| c.inter), "no loop closure");
    // The written submaps are the graph's: grids and optimized global poses.
    let g = m.graph().unwrap();
    for (s, e) in p.submaps.iter().zip(&g.submaps) {
        assert_eq!(s.global_pose.unwrap(), e.global_pose);
        assert_eq!(s.grid.as_ref().unwrap().cells(), e.submap.grid.cells());
    }
    let dir = std::env::temp_dir().join(format!("ur_slam_pbstream_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("map.pbstream");
    p.write(&file).unwrap();
    let back = PbStream::read(&file).unwrap();
    assert_eq!(back.format_version, 2);
    assert_same(p, &back);
    // Loaded as a frozen map: the finished submaps, at their global poses.
    let fm = FrozenMap::load(&file, 0.05).unwrap();
    assert_eq!(fm.source, "pbstream");
    let finished: Vec<_> = p.submaps.iter().filter(|s| s.finished).collect();
    assert_eq!(fm.submaps.len(), finished.len());
    for ((gp, sm), s) in fm.submaps.iter().zip(&finished) {
        let w = s.global_pose.unwrap();
        // x/y are stored as doubles; the yaw goes through a quaternion (1 ulp).
        assert_eq!((gp.x, gp.y), (w.x, w.y));
        assert!((gp.theta - w.theta).abs() < 1e-12);
        assert_eq!(sm.grid.cells(), s.grid.as_ref().unwrap().cells());
    }
    // Localizes on it: start at the true pose of a scan half way round.
    let walls = world();
    let mut lo = LocalizerOptions::stack(false, false);
    lo.local.use_imu_data = false;
    let mut loc = Localizer::new(fm, lo, Pose2::IDENTITY);
    // The map frame is the first node's frame (path(0)).
    let to_map = |p: Pose2| path(0).inverse().compose(&p);
    loc.set_initial_pose(to_map(path(250)));
    let mut last = None;
    for i in 250..330 {
        if let Some(r) = loc.add_scan(&scan(&path(i), 100.0 + i as f64 * 0.05, &walls)) {
            last = Some((i, r.pose));
        }
    }
    let (i, est) = last.expect("localized");
    let truth = to_map(path(i));
    let err = (est.x - truth.x).hypot(est.y - truth.y);
    assert!(err < 0.15, "localization error {err:.3} m: {est:?} vs {truth:?}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn threaded_graph_builds_the_same_kind_of_map() {
    let mut m = build(true);
    assert!(m.is_threaded() && m.graph().is_none());
    let parts = m.request_map_parts().recv().unwrap();
    let fin = m.finish_map().unwrap();
    assert_eq!(m.backlog(), 0);
    assert!(fin.parts.len() >= parts.len() && !parts.is_empty());
    assert!(fin.stats.optimizations > 0);
    let p = &fin.pbstream;
    assert!(p.submaps.iter().filter(|s| s.finished).count() >= 10);
    // Same front end as inline: the same nodes; the graph poses agree closely.
    let mut inl = build(false);
    let fi = inl.finish_map().unwrap();
    assert_eq!(fi.pbstream.nodes.len(), p.nodes.len());
    let worst = fi
        .pbstream
        .nodes
        .iter()
        .zip(&p.nodes)
        .map(|(a, b)| (a.global_pose.x - b.global_pose.x).hypot(a.global_pose.y - b.global_pose.y))
        .fold(0.0f64, f64::max);
    assert!(worst < 0.1, "threaded vs inline node poses differ by {worst:.3} m");
    let back = PbStream::parse(&p.serialize().unwrap()).unwrap();
    assert_same(p, &back);
    assert!(fin.grid(0.05).is_some());
}
