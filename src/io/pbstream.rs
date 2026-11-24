//! Reader and writer for Cartographer's `.pbstream` (`io/proto_stream.cc` framing:
//! u64 magic `0x7b1d1f7b5bf501db`, then u64 size + gzip-compressed `SerializedData`).
//! The file is untrusted input: sizes are capped and every field access is bounds checked.
//!
//! The writer emits what `MapBuilder::SerializeState` writes for a 2D trajectory
//! (`io/internal/mapping_state_serialization.cc`, format version 2): header, `PoseGraph`
//! (constraints, trajectories with node and submap global poses), `AllTrajectoryBuilderOptions`,
//! then one `Submap` (probability grid) and one `Node` (local pose, identity gravity alignment,
//! filtered point cloud) per entry. No sensor data or `TrajectoryData` is written (2D
//! Cartographer does not need them to load a frozen map).

use super::protowire::{fields, push_repeated_varint, Value, WireError, Writer};
use crate::geometry::Pose2;
use crate::grid::{MapLimits, ProbabilityGrid};
use std::io::{Read, Write};

const MAGIC: u64 = 0x7b1d1f7b5bf501db;
const MAX_MESSAGE: u64 = 512 << 20;
/// Cartographer time: 100 ns ticks since 0001-01-01; ticks at the Unix epoch.
const UTS_EPOCH_OFFSET_TICKS: i64 = 719_162 * 24 * 3600 * 10_000_000;
/// `kMappingStateSerializationFormatVersion`.
pub const FORMAT_VERSION: u32 = 2;
/// `CompressedPointCloud` (`sensor/compressed_point_cloud.cc`): 1 mm raster, 10 bits per
/// coordinate inside a block.
const CLOUD_PRECISION: f32 = 0.001;
const CLOUD_BITS: i32 = 10;
const MAX_CLOUD_POINTS: usize = 1 << 22;

pub fn cartographer_time_to_unix(ticks: i64) -> f64 {
    ticks.wrapping_sub(UTS_EPOCH_OFFSET_TICKS) as f64 * 1e-7
}

pub fn unix_to_cartographer_time(t: f64) -> i64 {
    UTS_EPOCH_OFFSET_TICKS + (t * 1e7).round() as i64
}

#[derive(Debug, Clone, Default)]
pub struct TrajectoryNode {
    pub trajectory_id: i32,
    pub node_index: i32,
    pub time: f64,
    pub global_pose: Pose2,
    /// Local SLAM pose (from the serialized `Node`), if present.
    pub local_pose: Option<Pose2>,
    /// The node's filtered (gravity-aligned) point cloud in the tracking frame, x/y only
    /// (`filtered_gravity_aligned_point_cloud`, 1 mm quantized).
    pub cloud: Vec<[f32; 2]>,
}

/// A pose-graph constraint (`PoseGraph.Constraint`): node pose in the submap frame.
#[derive(Debug, Clone, PartialEq)]
pub struct PbConstraint {
    /// (trajectory id, submap index)
    pub submap: (i32, i32),
    /// (trajectory id, node index)
    pub node: (i32, i32),
    pub relative: Pose2,
    pub translation_weight: f64,
    pub rotation_weight: f64,
    /// INTER_SUBMAP (loop closure) rather than INTRA_SUBMAP.
    pub inter: bool,
}

#[derive(Debug, Clone)]
pub struct SubmapData {
    pub trajectory_id: i32,
    pub submap_index: i32,
    pub local_pose: Pose2,
    pub global_pose: Option<Pose2>,
    pub num_range_data: i32,
    pub finished: bool,
    pub grid: Option<ProbabilityGrid>,
}

#[derive(Debug, Clone, Default)]
pub struct PbStream {
    pub format_version: u32,
    pub nodes: Vec<TrajectoryNode>,
    pub submaps: Vec<SubmapData>,
    pub num_constraints: usize,
    pub num_inter_constraints: usize,
    pub constraints: Vec<PbConstraint>,
}

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn rigid3d_to_pose2(b: &[u8]) -> Result<Pose2, WireError> {
    let (mut t, mut q) = ([0.0; 3], [0.0, 0.0, 0.0, 1.0]);
    for f in fields(b) {
        let (n, v) = f?;
        match n {
            1 => {
                for g in fields(v.bytes()) {
                    let (k, w) = g?;
                    if (1..=3).contains(&k) {
                        t[k as usize - 1] = w.f64();
                    }
                }
            }
            2 => {
                for g in fields(v.bytes()) {
                    let (k, w) = g?;
                    if (1..=4).contains(&k) {
                        q[k as usize - 1] = w.f64();
                    }
                }
            }
            _ => {}
        }
    }
    let [x, y, z, w] = q;
    let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    Ok(Pose2::new(t[0], t[1], yaw))
}

fn read_messages(bytes: &[u8]) -> Res<Vec<Vec<u8>>> {
    let mut pos = 0usize;
    let take8 = |pos: &mut usize| -> Res<u64> {
        let b = bytes.get(*pos..*pos + 8).ok_or("truncated pbstream")?;
        *pos += 8;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    };
    if take8(&mut pos)? != MAGIC {
        return Err("not a pbstream (bad magic)".into());
    }
    let mut out = Vec::new();
    while pos < bytes.len() {
        let n = take8(&mut pos)?;
        if n > MAX_MESSAGE {
            return Err("pbstream message too large".into());
        }
        let end = pos + n as usize;
        let comp = bytes.get(pos..end).ok_or("truncated pbstream message")?;
        pos = end;
        let mut dec = flate2::read::GzDecoder::new(comp).take(MAX_MESSAGE);
        let mut m = Vec::new();
        dec.read_to_end(&mut m)?;
        out.push(m);
    }
    Ok(out)
}

fn parse_grid(b: &[u8]) -> Res<ProbabilityGrid> {
    let (mut res, mut max, mut nx, mut ny) = (0.05, [0.0; 2], 0i64, 0i64);
    let mut cells = Vec::new();
    let mut known: Option<[i32; 4]> = None;
    for f in fields(b) {
        let (n, v) = f?;
        match n {
            1 => {
                for g in fields(v.bytes()) {
                    let (k, w) = g?;
                    match k {
                        1 => res = w.f64(),
                        2 => {
                            for h in fields(w.bytes()) {
                                let (kk, ww) = h?;
                                if kk == 1 || kk == 2 {
                                    max[kk as usize - 1] = ww.f64();
                                }
                            }
                        }
                        3 => {
                            for h in fields(w.bytes()) {
                                let (kk, ww) = h?;
                                match kk {
                                    1 => nx = ww.i64(),
                                    2 => ny = ww.i64(),
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            2 => push_repeated_varint(&v, &mut cells)?,
            3 => {
                let mut bx = [0i32; 4]; // max_x, max_y, min_x, min_y
                for g in fields(v.bytes()) {
                    let (k, w) = g?;
                    if (1..=4).contains(&k) {
                        bx[k as usize - 1] = w.i64() as i32;
                    }
                }
                known = Some([bx[2], bx[3], bx[0], bx[1]]);
            }
            _ => {}
        }
    }
    if !(1..=100_000).contains(&nx)
        || !(1..=100_000).contains(&ny)
        || cells.len() as i64 != nx * ny
        || res <= 0.0
    {
        return Err(format!("bad grid: {nx}x{ny}, {} cells", cells.len()).into());
    }
    let cells: Vec<u16> = cells
        .into_iter()
        .map(|c| c.clamp(0, 65535) as u16)
        .collect();
    Ok(ProbabilityGrid::from_cells(
        MapLimits::new(res, max, nx as i32, ny as i32),
        cells,
        known,
    ))
}

fn id_pair(b: &[u8]) -> Result<(i32, i32), WireError> {
    let mut id = (0, 0);
    for f in fields(b) {
        let (n, v) = f?;
        match n {
            1 => id.0 = v.i64() as i32,
            2 => id.1 = v.i64() as i32,
            _ => {}
        }
    }
    Ok(id)
}

impl PbStream {
    pub fn read(path: &std::path::Path) -> Res<Self> {
        let bytes = std::fs::read(path)?;
        Self::parse(&bytes)
    }

    pub fn parse(bytes: &[u8]) -> Res<Self> {
        let msgs = read_messages(bytes)?;
        let mut s = PbStream::default();
        let mut submap_globals: Vec<(i32, i32, Pose2)> = Vec::new();
        let mut local: Vec<((i32, i32), Option<Pose2>, Vec<[f32; 2]>)> = Vec::new();
        for (i, m) in msgs.iter().enumerate() {
            if i == 0 {
                for f in fields(m) {
                    if let (1, Value::Varint(v)) = f? {
                        s.format_version = v as u32;
                    }
                }
                continue;
            }
            for f in fields(m) {
                let (n, v) = f?;
                match n {
                    1 => s.parse_pose_graph(v.bytes(), &mut submap_globals)?,
                    3 => s.parse_submap(v.bytes())?,
                    4 => {
                        let (mut id, mut lp, mut cloud) = ((0, 0), None, Vec::new());
                        for g in fields(v.bytes()) {
                            let (k, w) = g?;
                            match k {
                                1 => id = id_pair(w.bytes())?,
                                5 => {
                                    for h in fields(w.bytes()) {
                                        let (kk, ww) = h?;
                                        match kk {
                                            7 => lp = Some(rigid3d_to_pose2(ww.bytes())?),
                                            3 => cloud = parse_cloud(ww.bytes())?,
                                            _ => {}
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        local.push((id, lp, cloud));
                    }
                    _ => {}
                }
            }
        }
        let mut local: std::collections::HashMap<(i32, i32), (Option<Pose2>, Vec<[f32; 2]>)> =
            local.into_iter().map(|(k, p, c)| (k, (p, c))).collect();
        for n in &mut s.nodes {
            if let Some((p, c)) = local.remove(&(n.trajectory_id, n.node_index)) {
                n.local_pose = p;
                n.cloud = c;
            }
        }
        for sm in &mut s.submaps {
            sm.global_pose = submap_globals
                .iter()
                .find(|g| g.0 == sm.trajectory_id && g.1 == sm.submap_index)
                .map(|g| g.2);
        }
        Ok(s)
    }

    fn parse_pose_graph(&mut self, b: &[u8], globals: &mut Vec<(i32, i32, Pose2)>) -> Res<()> {
        for f in fields(b) {
            let (n, v) = f?;
            match n {
                2 => {
                    self.num_constraints += 1;
                    let mut c = PbConstraint {
                        submap: (0, 0),
                        node: (0, 0),
                        relative: Pose2::IDENTITY,
                        translation_weight: 0.0,
                        rotation_weight: 0.0,
                        inter: false,
                    };
                    for g in fields(v.bytes()) {
                        let (k, w) = g?;
                        match k {
                            1 => c.submap = id_pair(w.bytes())?,
                            2 => c.node = id_pair(w.bytes())?,
                            3 => c.relative = rigid3d_to_pose2(w.bytes())?,
                            5 => c.inter = matches!(w, Value::Varint(1)),
                            6 => c.translation_weight = w.f64(),
                            7 => c.rotation_weight = w.f64(),
                            _ => {}
                        }
                    }
                    if c.inter {
                        self.num_inter_constraints += 1;
                    }
                    self.constraints.push(c);
                }
                4 => {
                    let mut tid = 0;
                    let mut nodes = Vec::new();
                    let mut subs = Vec::new();
                    for g in fields(v.bytes()) {
                        let (k, w) = g?;
                        match k {
                            3 => tid = w.i64() as i32,
                            1 => {
                                let mut nd = TrajectoryNode::default();
                                for h in fields(w.bytes()) {
                                    let (kk, ww) = h?;
                                    match kk {
                                        7 => nd.node_index = ww.i64() as i32,
                                        1 => nd.time = cartographer_time_to_unix(ww.i64()),
                                        5 => nd.global_pose = rigid3d_to_pose2(ww.bytes())?,
                                        _ => {}
                                    }
                                }
                                nodes.push(nd);
                            }
                            2 => {
                                let (mut idx, mut p) = (0, Pose2::IDENTITY);
                                for h in fields(w.bytes()) {
                                    let (kk, ww) = h?;
                                    match kk {
                                        2 => idx = ww.i64() as i32,
                                        1 => p = rigid3d_to_pose2(ww.bytes())?,
                                        _ => {}
                                    }
                                }
                                subs.push((idx, p));
                            }
                            _ => {}
                        }
                    }
                    for mut nd in nodes {
                        nd.trajectory_id = tid;
                        self.nodes.push(nd);
                    }
                    globals.extend(subs.into_iter().map(|(i, p)| (tid, i, p)));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn parse_submap(&mut self, b: &[u8]) -> Res<()> {
        let mut id = (0, 0);
        let mut sm = SubmapData {
            trajectory_id: 0,
            submap_index: 0,
            local_pose: Pose2::IDENTITY,
            global_pose: None,
            num_range_data: 0,
            finished: false,
            grid: None,
        };
        let mut is2d = false;
        for f in fields(b) {
            let (n, v) = f?;
            match n {
                1 => id = id_pair(v.bytes())?,
                2 => {
                    is2d = true;
                    for g in fields(v.bytes()) {
                        let (k, w) = g?;
                        match k {
                            1 => sm.local_pose = rigid3d_to_pose2(w.bytes())?,
                            2 => sm.num_range_data = w.i64() as i32,
                            3 => sm.finished = w.i64() != 0,
                            4 => sm.grid = Some(parse_grid(w.bytes())?),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if is2d {
            sm.trajectory_id = id.0;
            sm.submap_index = id.1;
            self.submaps.push(sm);
        }
        Ok(())
    }
}

/// Decodes a `CompressedPointCloud` (`num_points` = 1, `point_data` = 3): per block the point
/// count, the block's x/y/z, then one packed 3×10-bit raster coordinate per point.
fn parse_cloud(b: &[u8]) -> Res<Vec<[f32; 2]>> {
    let (mut num, mut data) = (0i64, Vec::new());
    for f in fields(b) {
        let (n, v) = f?;
        match n {
            1 => num = v.i64() as i32 as i64,
            3 => push_repeated_varint(&v, &mut data)?,
            _ => {}
        }
    }
    if num < 0 || num as usize > MAX_CLOUD_POINTS || data.len() > 5 * MAX_CLOUD_POINTS {
        return Err("bad point cloud size".into());
    }
    let mask = (1i64 << CLOUD_BITS) - 1;
    let mut out = Vec::with_capacity(num as usize);
    let mut k = 0usize;
    while k < data.len() {
        let hdr = data.get(k..k + 4).ok_or("truncated point cloud block")?;
        let (cnt, bx, by) = (hdr[0] as i32 as i64, hdr[1] as i32 as i64, hdr[2] as i32 as i64);
        k += 4;
        if cnt < 0 || k + cnt as usize > data.len() {
            return Err("truncated point cloud block".into());
        }
        for &v in &data[k..k + cnt as usize] {
            let v = v as i32 as i64;
            let x = (bx << CLOUD_BITS) + (v & mask);
            let y = (by << CLOUD_BITS) + ((v >> CLOUD_BITS) & mask);
            out.push([CLOUD_PRECISION * x as f32, CLOUD_PRECISION * y as f32]);
        }
        k += cnt as usize;
    }
    if out.len() as i64 != num {
        return Err("point cloud count mismatch".into());
    }
    Ok(out)
}

fn cloud_message(cloud: &[[f32; 2]]) -> Writer {
    // Blocks in a deterministic order (Cartographer iterates its hybrid grid; any order loads).
    let mut blocks: std::collections::BTreeMap<(i32, i32), Vec<i64>> = Default::default();
    let mask = (1i32 << CLOUD_BITS) - 1;
    for p in cloud {
        let r = [
            (p[0] / CLOUD_PRECISION).round() as i32,
            (p[1] / CLOUD_PRECISION).round() as i32,
        ];
        // z = 0: block z 0, raster z 0.
        blocks
            .entry((r[0] >> CLOUD_BITS, r[1] >> CLOUD_BITS))
            .or_default()
            .push((((r[1] & mask) << CLOUD_BITS) + (r[0] & mask)) as i64);
    }
    let mut data = Vec::with_capacity(cloud.len() + 4 * blocks.len());
    for ((bx, by), pts) in blocks {
        data.extend([pts.len() as i64, bx as i64, by as i64, 0]);
        data.extend(pts);
    }
    let mut w = Writer::new();
    if !cloud.is_empty() {
        w.varint(1, cloud.len() as i64);
        w.packed_varints(3, data);
    }
    w
}

fn rigid3d(p: &Pose2) -> Writer {
    let mut t = Writer::new();
    if p.x != 0.0 {
        t.f64(1, p.x);
    }
    if p.y != 0.0 {
        t.f64(2, p.y);
    }
    let (s, c) = (0.5 * p.theta).sin_cos();
    let mut q = Writer::new();
    if s != 0.0 {
        q.f64(3, s);
    }
    q.f64(4, c);
    let mut w = Writer::new();
    w.message(1, &t).message(2, &q);
    w
}

fn id_message(a: i32, b: i32) -> Writer {
    let mut w = Writer::new();
    if a != 0 {
        w.varint(1, a as i64);
    }
    if b != 0 {
        w.varint(2, b as i64);
    }
    w
}

fn grid_message(g: &ProbabilityGrid) -> Writer {
    let l = g.limits();
    let mut max = Writer::new();
    max.f64(1, l.max[0]).f64(2, l.max[1]);
    let mut cl = Writer::new();
    cl.varint(1, l.num_x as i64).varint(2, l.num_y as i64);
    let mut lim = Writer::new();
    lim.f64(1, l.resolution).message(2, &max).message(3, &cl);
    let mut w = Writer::new();
    w.message(1, &lim)
        .packed_varints(2, g.cells().iter().map(|&c| c as i64));
    if let Some([min_x, min_y, max_x, max_y]) = g.known_box() {
        let mut b = Writer::new();
        for (f, v) in [(1, max_x), (2, max_y), (3, min_x), (4, min_y)] {
            if v != 0 {
                b.varint(f, v as i64);
            }
        }
        w.message(3, &b);
    }
    w.message(4, &Writer::new()) // probability_grid_2d (empty message selects the type)
        .f32(6, crate::probability::MIN_CORRESPONDENCE_COST)
        .f32(7, crate::probability::MAX_CORRESPONDENCE_COST);
    w
}

impl PbStream {
    /// Snapshot of a pose graph (non-trimmed submaps and nodes, their constraints). Trajectory
    /// ids are renumbered 0.. in graph order; node and submap indices count within each.
    pub fn from_pose_graph(g: &crate::graph::pose_graph::PoseGraph) -> Self {
        let mut tids: Vec<usize> = g
            .submaps
            .iter()
            .filter(|s| !s.trimmed)
            .map(|s| s.trajectory)
            .chain(g.nodes.iter().filter(|n| !n.trimmed).map(|n| n.trajectory))
            .collect();
        tids.sort_unstable();
        tids.dedup();
        let tid = |t: usize| tids.binary_search(&t).unwrap() as i32;
        let mut next = vec![0i32; tids.len()];
        let mut submap_id = vec![None; g.submaps.len()];
        let mut submaps = Vec::new();
        for (i, s) in g.submaps.iter().enumerate() {
            if s.trimmed {
                continue;
            }
            let t = tid(s.trajectory);
            let idx = next[t as usize];
            next[t as usize] += 1;
            submap_id[i] = Some((t, idx));
            submaps.push(SubmapData {
                trajectory_id: t,
                submap_index: idx,
                local_pose: s.local_pose,
                global_pose: Some(s.global_pose),
                num_range_data: s.submap.num_range_data as i32,
                finished: s.submap.finished,
                grid: Some(s.submap.grid.clone()),
            });
        }
        let mut next = vec![0i32; tids.len()];
        let mut node_id = vec![None; g.nodes.len()];
        let mut nodes = Vec::new();
        for (i, n) in g.nodes.iter().enumerate() {
            if n.trimmed {
                continue;
            }
            let t = tid(n.trajectory);
            let idx = next[t as usize];
            next[t as usize] += 1;
            node_id[i] = Some((t, idx));
            nodes.push(TrajectoryNode {
                trajectory_id: t,
                node_index: idx,
                time: n.time,
                global_pose: n.global_pose,
                local_pose: Some(n.local_pose),
                cloud: n.cloud.as_ref().clone(),
            });
        }
        let constraints: Vec<PbConstraint> = g
            .constraints
            .iter()
            .filter_map(|c| {
                Some(PbConstraint {
                    submap: submap_id[c.submap]?,
                    node: node_id[c.node]?,
                    relative: c.relative,
                    translation_weight: c.translation_weight,
                    rotation_weight: c.rotation_weight,
                    inter: c.inter,
                })
            })
            .collect();
        Self {
            format_version: FORMAT_VERSION,
            num_constraints: constraints.len(),
            num_inter_constraints: constraints.iter().filter(|c| c.inter).count(),
            nodes,
            submaps,
            constraints,
        }
    }

    /// The serialized messages (uncompressed), in Cartographer's order.
    fn messages(&self) -> Vec<Writer> {
        let mut out = Vec::new();
        let mut h = Writer::new();
        h.varint(1, FORMAT_VERSION as i64);
        out.push(h);
        // Trajectory ids present, in order.
        let mut tids: Vec<i32> = self
            .submaps
            .iter()
            .map(|s| s.trajectory_id)
            .chain(self.nodes.iter().map(|n| n.trajectory_id))
            .collect();
        tids.sort_unstable();
        tids.dedup();
        let mut pg = Writer::new();
        for c in &self.constraints {
            let mut m = Writer::new();
            m.message(1, &id_message(c.submap.0, c.submap.1))
                .message(2, &id_message(c.node.0, c.node.1))
                .message(3, &rigid3d(&c.relative));
            if c.inter {
                m.varint(5, 1);
            }
            m.f64(6, c.translation_weight).f64(7, c.rotation_weight);
            pg.message(2, &m);
        }
        for &t in &tids {
            let mut tr = Writer::new();
            for n in self.nodes.iter().filter(|n| n.trajectory_id == t) {
                let mut m = Writer::new();
                m.varint(1, unix_to_cartographer_time(n.time))
                    .message(5, &rigid3d(&n.global_pose));
                if n.node_index != 0 {
                    m.varint(7, n.node_index as i64);
                }
                tr.message(1, &m);
            }
            for s in self.submaps.iter().filter(|s| s.trajectory_id == t) {
                let mut m = Writer::new();
                m.message(1, &rigid3d(&s.global_pose.unwrap_or(Pose2::IDENTITY)));
                if s.submap_index != 0 {
                    m.varint(2, s.submap_index as i64);
                }
                tr.message(2, &m);
            }
            if t != 0 {
                tr.varint(3, t as i64);
            }
            pg.message(4, &tr);
        }
        let mut sd = Writer::new();
        sd.message(1, &pg);
        out.push(sd);
        // One TrajectoryBuilderOptionsWithSensorIds per trajectory: the sensors a 2D trajectory
        // of the stack uses (RANGE "scan", IMU "imu"); the builder options themselves are not
        // needed to load a trajectory.
        let mut all = Writer::new();
        for _ in &tids {
            let mut o = Writer::new();
            let mut range = Writer::new();
            range.bytes(2, b"scan");
            let mut imu = Writer::new();
            imu.varint(1, 1).bytes(2, b"imu");
            o.message(1, &range).message(1, &imu);
            all.message(1, &o);
        }
        let mut sd = Writer::new();
        sd.message(2, &all);
        out.push(sd);
        for s in &self.submaps {
            let mut s2 = Writer::new();
            s2.message(1, &rigid3d(&s.local_pose));
            if s.num_range_data != 0 {
                s2.varint(2, s.num_range_data as i64);
            }
            if s.finished {
                s2.varint(3, 1);
            }
            if let Some(g) = &s.grid {
                s2.message(4, &grid_message(g));
            }
            let mut m = Writer::new();
            m.message(1, &id_message(s.trajectory_id, s.submap_index))
                .message(2, &s2);
            let mut sd = Writer::new();
            sd.message(3, &m);
            out.push(sd);
        }
        for n in &self.nodes {
            let mut q = Writer::new();
            q.f64(4, 1.0); // gravity alignment: identity (2D)
            let mut d = Writer::new();
            d.varint(1, unix_to_cartographer_time(n.time))
                .message(2, &q)
                .message(3, &cloud_message(&n.cloud))
                .message(4, &Writer::new())
                .message(5, &Writer::new())
                .message(7, &rigid3d(&n.local_pose.unwrap_or(n.global_pose)));
            let mut m = Writer::new();
            m.message(1, &id_message(n.trajectory_id, n.node_index))
                .message(5, &d);
            let mut sd = Writer::new();
            sd.message(4, &m);
            out.push(sd);
        }
        out
    }

    /// The `.pbstream` bytes (magic, then size-prefixed gzip messages).
    pub fn serialize(&self) -> std::io::Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC.to_le_bytes());
        for m in self.messages() {
            let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            e.write_all(&m.buf)?;
            let c = e.finish()?;
            out.extend_from_slice(&(c.len() as u64).to_le_bytes());
            out.extend_from_slice(&c);
        }
        Ok(out)
    }

    /// Writes the file atomically (temporary file in the same directory, then rename).
    pub fn write(&self, path: &std::path::Path) -> std::io::Result<()> {
        let bytes = self.serialize()?;
        let tmp = path.with_extension("pbstream.tmp");
        std::fs::write(&tmp, &bytes)?;
        std::fs::rename(&tmp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_codec_round_trip() {
        let cloud = vec![[0.0, 0.0], [1.0234, -2.5], [-0.0004, 0.0006], [-30.1, 12.3456], [2.047, 1.024]];
        let w = cloud_message(&cloud);
        let back = parse_cloud(&w.buf).unwrap();
        assert_eq!(back.len(), cloud.len());
        // Same multiset of points within the 1 mm raster (blocks reorder them).
        for p in &cloud {
            assert!(
                back.iter().any(|q| (q[0] - p[0]).abs() <= 6e-4 && (q[1] - p[1]).abs() <= 6e-4),
                "{p:?} not in {back:?}"
            );
        }
    }

    #[test]
    fn time_round_trip() {
        for t in [0.0, 1_731_000_000.123_456_7, 42.5] {
            let back = cartographer_time_to_unix(unix_to_cartographer_time(t));
            assert!((back - t).abs() < 2e-7, "{t} {back}");
        }
    }
}
