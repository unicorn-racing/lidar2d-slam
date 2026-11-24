//! Phase-2 gate: our port vs Cartographer C++ on identical inputs.
//! Inputs: `fixtures/parity_input.txt` (examples/parity_inputs.rs); golden outputs:
//! `fixtures/parity_cartographer.txt`, produced by
//! `crates/unicorn-slam-bench/baseline/parity/run_parity.sh` linking the vendored libcartographer.

use unicorn_slam::grid::{MapLimits, ProbabilityGrid};
use unicorn_slam::inserter::ProbabilityGridInserter;
use unicorn_slam::range_data::RangeData;
use unicorn_slam::scan_matching::fast_csm::{FastCorrelativeScanMatcher, FastCsmOptions};
use unicorn_slam::scan_matching::nonlinear::{nonlinear_match, NonlinearOptions};
use unicorn_slam::scan_matching::rtcsm::{rtcsm_match, RtcsmOptions};
use unicorn_slam::voxel::{adaptive_voxel_filter, voxel_filter, AdaptiveVoxelFilterOptions};
use unicorn_slam::Pose2;

struct Tok<'a>(std::str::SplitWhitespace<'a>);
impl<'a> Tok<'a> {
    fn s(&mut self) -> &'a str {
        self.0.next().unwrap()
    }
    fn f32(&mut self) -> f32 {
        self.s().parse().unwrap()
    }
    fn f64(&mut self) -> f64 {
        self.s().parse().unwrap()
    }
    fn n(&mut self) -> usize {
        self.s().parse().unwrap()
    }
    fn cloud(&mut self, n: usize) -> Vec<[f32; 2]> {
        (0..n).map(|_| [self.f32(), self.f32()]).collect()
    }
}

#[test]
fn matches_cartographer_cpp() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let input = std::fs::read_to_string(dir.join("parity_input.txt")).unwrap();
    let golden = std::fs::read_to_string(dir.join("parity_cartographer.txt")).unwrap();
    let mut g = Tok(golden.split_whitespace());
    g.s(); // leading 0
    let mut t = Tok(input.split_whitespace());
    let mut grid = ProbabilityGrid::new(MapLimits::new(0.05, [2.5, 2.5], 100, 100));
    let ins = ProbabilityGridInserter::new(0.55, 0.49, true);
    while let Some(tok) = t.0.next() {
        match tok {
            "insert" => {
                t.n();
            }
            "scan" => {
                let (ox, oy, nr, nm) = (t.f32(), t.f32(), t.n(), t.n());
                let returns = t.cloud(nr);
                let misses = t.cloud(nm);
                ins.insert(
                    &RangeData {
                        origin: [ox, oy],
                        returns,
                        misses,
                    },
                    &mut grid,
                );
            }
            "voxel" => {
                let r = t.f32();
                let n = t.n();
                let c = t.cloud(n);
                let f = voxel_filter(&c, r);
                assert_eq!(g.s(), "voxel");
                let gn = g.n();
                let gc = g.cloud(gn);
                assert_eq!(f, gc, "voxel filter selection differs");
            }
            "adaptive" => {
                let (ml, mn, mr, n) = (t.f32(), t.n(), t.f32(), t.n());
                let c = t.cloud(n);
                let f = adaptive_voxel_filter(
                    &c,
                    &AdaptiveVoxelFilterOptions {
                        max_length: ml,
                        min_num_points: mn,
                        max_range: mr,
                    },
                );
                assert_eq!(g.s(), "adaptive");
                let gn = g.n();
                let gc = g.cloud(gn);
                assert_eq!(f, gc, "adaptive voxel filter differs");
            }
            "query" => {
                let n = t.n();
                let init = Pose2::new(t.f64(), t.f64(), t.f64());
                let cloud = t.cloud(n);
                // Grid: every cell value must be identical.
                assert_eq!(g.s(), "grid");
                let lim = MapLimits::new(g.f64(), [g.f64(), g.f64()], g.n() as i32, g.n() as i32);
                assert_eq!(*grid.limits(), lim, "grid limits differ");
                let mut diffs = 0;
                for (i, &v) in grid.cells().iter().enumerate() {
                    if v as usize != g.n() {
                        diffs += 1;
                        let _ = i;
                    }
                }
                assert_eq!(diffs, 0, "{diffs} grid cells differ");
                assert_eq!(g.s(), "rtcsm");
                let (rp, rs) = rtcsm_match(&RtcsmOptions::default(), &init, &cloud, &grid);
                let (gx, gy, gt, gs) = (g.f64(), g.f64(), g.f64(), g.f32());
                assert!(
                    (rp.x - gx).abs() < 1e-6
                        && (rp.y - gy).abs() < 1e-6
                        && (rp.theta - gt).abs() < 1e-6,
                    "rtcsm {rp:?} vs {gx} {gy} {gt}"
                );
                assert!((rs - gs).abs() < 1e-5, "rtcsm score {rs} vs {gs}");
                assert_eq!(g.s(), "fast");
                let fm = FastCorrelativeScanMatcher::new(
                    &grid,
                    FastCsmOptions {
                        linear_search_window: 1.0,
                        angular_search_window: 30f64.to_radians(),
                        branch_and_bound_depth: 7,
                    },
                );
                let ok = g.n() == 1;
                let (gx, gy, gt, gs) = (g.f64(), g.f64(), g.f64(), g.f32());
                let r = fm.match_pose(&init, &cloud, 0.5);
                assert_eq!(r.is_some(), ok);
                let (fp, fs) = r.unwrap();
                assert!(
                    (fp.x - gx).abs() < 1e-6
                        && (fp.y - gy).abs() < 1e-6
                        && (fp.theta - gt).abs() < 1e-6,
                    "fast {fp:?} vs {gx} {gy} {gt}"
                );
                assert!((fs - gs).abs() < 1e-5, "fast score {fs} vs {gs}");
                for rw in [40.0, 0.1] {
                    g.s();
                    let (gx, gy, gt, gc) = (g.f64(), g.f64(), g.f64(), g.f64());
                    let o = NonlinearOptions {
                        rotation_weight: rw,
                        ..Default::default()
                    };
                    let (cp, sum) = nonlinear_match(&o, [init.x, init.y], &rp, &cloud, &grid);
                    let dx = (cp.x - gx).hypot(cp.y - gy);
                    eprintln!("nonlinear rw={rw}: ours {cp:?} cost {} | ceres {gx} {gy} {gt} cost {gc} | dpos {dx:.2e} dth {:.2e}", sum.final_cost, (cp.theta - gt).abs());
                    // Different solver (our LM vs Ceres DENSE_QR LM): same optimum within 1 mm / 1 mrad.
                    assert!(dx < 1e-3 && (cp.theta - gt).abs() < 1e-3);
                    assert!(
                        (sum.final_cost - gc).abs() <= 1e-3 * gc.max(1e-9) + 1e-6,
                        "cost {} vs {gc}",
                        sum.final_cost
                    );
                }
            }
            other => panic!("unknown token {other}"),
        }
    }
}
