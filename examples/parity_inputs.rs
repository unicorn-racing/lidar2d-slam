//! Writes deterministic inputs for the Cartographer C++ parity harness
//! (`crates/unicorn-slam-bench/baseline/parity/`). Floats are printed in Rust's shortest
//! round-trip form so `strtof` reads back the same f32.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::fmt::Write;

fn main() {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut s = String::new();
    // A room with walls and a pillar seen from 6 poses.
    let walls = |x: f32, y: f32, a: f32| -> f32 {
        // Ray-box intersection with the box [-4,5]x[-3,4] plus a 0.4 m pillar at (1,1).
        let (dx, dy) = (a.cos(), a.sin());
        let mut t = f32::INFINITY;
        for (bx, by) in [(-4.0f32, -3.0f32), (5.0, 4.0)] {
            if dx.abs() > 1e-6 {
                let u = (bx - x) / dx;
                if u > 0.0 {
                    t = t.min(u);
                }
            }
            if dy.abs() > 1e-6 {
                let u = (by - y) / dy;
                if u > 0.0 {
                    t = t.min(u);
                }
            }
            let _ = bx;
            let _ = by;
        }
        let (px, py) = (1.0 - x, 1.0 - y);
        let b = px * dx + py * dy;
        let c = px * px + py * py - 0.04;
        let disc = b * b - c;
        if disc > 0.0 {
            let u = b - disc.sqrt();
            if u > 0.0 {
                t = t.min(u);
            }
        }
        t
    };
    let poses = [
        (0.0f32, 0.0f32, 0.0f32),
        (0.3, 0.1, 0.05),
        (0.6, 0.15, 0.1),
        (0.9, 0.1, 0.12),
        (1.2, -0.2, 0.2),
        (1.5, -0.4, 0.25),
    ];
    writeln!(s, "insert {}", poses.len()).unwrap();
    for &(x, y, th) in &poses {
        let mut ret = Vec::new();
        let mut miss = Vec::new();
        for i in 0..360 {
            let a = th + i as f32 * (std::f32::consts::TAU / 360.0);
            let r = walls(x, y, a) + rng.gen_range(-0.01f32..0.01);
            let (dx, dy) = (a.cos(), a.sin());
            if r < 6.0 {
                ret.push([x + r * dx, y + r * dy]);
            } else {
                miss.push([x + 5.0 * dx, y + 5.0 * dy]);
            }
        }
        writeln!(s, "scan {x:?} {y:?} {} {}", ret.len(), miss.len()).unwrap();
        for p in ret.iter().chain(&miss) {
            writeln!(s, "{:?} {:?}", p[0], p[1]).unwrap();
        }
    }
    // Voxel filter input: clustered points.
    let pts: Vec<[f32; 2]> = (0..2000)
        .map(|_| [rng.gen_range(-3.0f32..3.0), rng.gen_range(-3.0f32..3.0)])
        .collect();
    writeln!(s, "voxel 0.1 {}", pts.len()).unwrap();
    for p in &pts {
        writeln!(s, "{:?} {:?}", p[0], p[1]).unwrap();
    }
    writeln!(s, "adaptive 0.5 200 50 {}", pts.len()).unwrap();
    for p in &pts {
        writeln!(s, "{:?} {:?}", p[0], p[1]).unwrap();
    }
    // Matching queries against the grid of the inserts: the last scan's returns in its own frame.
    let (x, y, th) = poses[5];
    let mut q = Vec::new();
    for i in 0..360 {
        let a = i as f32 * (std::f32::consts::TAU / 360.0);
        let r = walls(x, y, th + a);
        if r < 6.0 {
            q.push([r * a.cos(), r * a.sin()]);
        }
    }
    writeln!(
        s,
        "query {} {:?} {:?} {:?}",
        q.len(),
        x + 0.07,
        y - 0.05,
        th + 0.03
    )
    .unwrap();
    for p in &q {
        writeln!(s, "{:?} {:?}", p[0], p[1]).unwrap();
    }
    let out =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity_input.txt");
    std::fs::write(&out, s).unwrap();
    println!("{}", out.display());
}
