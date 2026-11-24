//! Decodes the stack's real map `stack_master/maps/f/f.pbstream` (skipped if absent).

use std::path::Path;
use unicorn_slam::io::pbstream::PbStream;

#[test]
fn decodes_stack_f_pbstream() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../unicorn-racing-stack/stack_master/maps/f/f.pbstream");
    if !p.exists() {
        eprintln!("skipping: {} not found", p.display());
        return;
    }
    let s = PbStream::read(&p).expect("decode");
    assert!(!s.nodes.is_empty());
    assert!(!s.submaps.is_empty());
    assert!(s
        .submaps
        .iter()
        .all(|m| m.grid.is_some() && m.global_pose.is_some()));
    eprintln!(
        "f.pbstream: version {}, {} nodes, {} submaps, {} constraints ({} inter)",
        s.format_version,
        s.nodes.len(),
        s.submaps.len(),
        s.num_constraints,
        s.num_inter_constraints
    );
}

#[test]
fn ros_map_f_matches_occupancy() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../unicorn-racing-stack/stack_master/maps/f/f.yaml");
    if !p.exists() {
        return;
    }
    let g = unicorn_slam::io::rosmap::load_ros_map(&p, 0.05).expect("load");
    let known = g.cells().iter().filter(|&&c| c != 0).count();
    let occupied = (0..g.limits().num_x)
        .flat_map(|x| (0..g.limits().num_y).map(move |y| [x, y]))
        .filter(|&c| g.is_known(c) && g.probability(c) > 0.5)
        .count();
    eprintln!(
        "f.yaml: {}x{} cells, known {known}, occupied {occupied}",
        g.limits().num_x,
        g.limits().num_y
    );
    assert!(known > 1000 && occupied > 100);
}
