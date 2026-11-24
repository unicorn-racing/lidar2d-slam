//! ROS occupancy map import (`map.yaml` + pgm/png) into a probability grid, and the frozen
//! map container used for localization.

use crate::geometry::Pose2;
use crate::grid::{MapLimits, ProbabilityGrid};
use crate::io::pbstream::PbStream;
use crate::submap::Submap2D;
use std::path::Path;

#[derive(Debug, serde::Deserialize)]
struct MapYaml {
    image: String,
    resolution: f64,
    origin: Vec<f64>,
    #[serde(default)]
    negate: i32,
    #[serde(default = "occ")]
    occupied_thresh: f64,
    #[serde(default = "free")]
    free_thresh: f64,
}
fn occ() -> f64 {
    0.65
}
fn free() -> f64 {
    0.196
}

/// Probability given to occupied / free map cells (Cartographer's clamp bounds).
pub const MAP_OCCUPIED_P: f32 = 0.9;
pub const MAP_FREE_P: f32 = 0.1;

/// Loads a ROS map and resamples it to `resolution` (a cell is occupied if any covered
/// pixel is occupied, else free if any is free, else unknown). The image is read from the
/// yaml's directory only (no path traversal), and its size is capped.
pub fn load_ros_map(
    yaml: &Path,
    resolution: f64,
) -> Result<ProbabilityGrid, Box<dyn std::error::Error>> {
    let m: MapYaml = serde_yaml::from_str(&std::fs::read_to_string(yaml)?)?;
    if m.origin.len() < 2 || m.resolution <= 0.0 {
        return Err("bad map yaml".into());
    }
    if m.origin.get(2).is_some_and(|t| t.abs() > 1e-9) {
        return Err("rotated map origins are not supported".into());
    }
    let name = Path::new(&m.image).file_name().ok_or("bad image name")?;
    let img_path = yaml.parent().unwrap_or(Path::new(".")).join(name);
    let img = image::open(&img_path)?.into_luma8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w * h > 64_000_000 {
        return Err("map image too large".into());
    }
    // state: 0 unknown, 1 free, 2 occupied; row 0 = bottom.
    let mut st = vec![0u8; w * h];
    for (x, y, p) in img.enumerate_pixels() {
        let v = p.0[0] as f64 / 255.0;
        let occ = if m.negate != 0 { v } else { 1.0 - v };
        st[(h - 1 - y as usize) * w + x as usize] = if occ > m.occupied_thresh {
            2
        } else if occ < m.free_thresh {
            1
        } else {
            0
        };
    }
    let (ox, oy) = (m.origin[0], m.origin[1]);
    let (wx, wy) = (w as f64 * m.resolution, h as f64 * m.resolution);
    let nx_world = (wx / resolution).ceil() as i32; // cells along world x
    let ny_world = (wy / resolution).ceil() as i32;
    // Cartographer cell (cx, cy): cx along -world y, cy along -world x.
    let limits = MapLimits::new(
        resolution,
        [
            ox + nx_world as f64 * resolution,
            oy + ny_world as f64 * resolution,
        ],
        ny_world,
        nx_world,
    );
    let mut agg = vec![0u8; (nx_world * ny_world) as usize];
    for py in 0..h {
        for px in 0..w {
            let s = st[py * w + px];
            if s == 0 {
                continue;
            }
            let gx = (((px as f64 + 0.5) * m.resolution) / resolution) as i32;
            let gy = (((py as f64 + 0.5) * m.resolution) / resolution) as i32;
            let k = (gy * nx_world + gx) as usize;
            agg[k] = agg[k].max(s);
        }
    }
    // Only the surface a lidar can observe is occupied: occupied cells without a free
    // 8-neighbour (the inside of solid regions, e.g. the simulator's filled exterior) become
    // unknown, as in a map built from range data.
    let solid: Vec<bool> = (0..ny_world)
        .flat_map(|gy| (0..nx_world).map(move |gx| (gx, gy)))
        .map(|(gx, gy)| {
            agg[(gy * nx_world + gx) as usize] == 2
                && !(-1..=1).any(|dy: i32| {
                    (-1..=1).any(|dx: i32| {
                        let (x, y) = (gx + dx, gy + dy);
                        x >= 0
                            && y >= 0
                            && x < nx_world
                            && y < ny_world
                            && agg[(y * nx_world + x) as usize] == 1
                    })
                })
        })
        .collect();
    for (k, s) in solid.iter().enumerate() {
        if *s {
            agg[k] = 0;
        }
    }
    let mut g = ProbabilityGrid::new(limits);
    for gy in 0..ny_world {
        for gx in 0..nx_world {
            let s = agg[(gy * nx_world + gx) as usize];
            if s == 0 {
                continue;
            }
            let c = [ny_world - 1 - gy, nx_world - 1 - gx];
            g.set_probability(c, if s == 2 { MAP_OCCUPIED_P } else { MAP_FREE_P });
        }
    }
    Ok(g)
}

/// Submaps with fixed global poses (a frozen trajectory).
pub struct FrozenMap {
    pub submaps: Vec<(Pose2, Submap2D)>,
    pub source: String,
}

impl FrozenMap {
    pub fn from_grid(g: ProbabilityGrid, source: &str) -> Self {
        let s = Submap2D {
            origin: [0.0, 0.0],
            grid: g,
            num_range_data: 0,
            finished: true,
        };
        Self {
            submaps: vec![(Pose2::IDENTITY, s)],
            source: source.into(),
        }
    }

    pub fn from_pbstream(p: &PbStream) -> Result<Self, Box<dyn std::error::Error>> {
        let mut v = Vec::new();
        for s in &p.submaps {
            let (Some(g), Some(gp)) = (&s.grid, s.global_pose) else {
                continue;
            };
            if !s.finished {
                continue;
            }
            v.push((
                gp,
                Submap2D {
                    origin: [s.local_pose.x, s.local_pose.y],
                    grid: g.clone(),
                    num_range_data: s.num_range_data as usize,
                    finished: true,
                },
            ));
        }
        if v.is_empty() {
            return Err("pbstream has no finished 2D submaps".into());
        }
        Ok(Self {
            submaps: v,
            source: "pbstream".into(),
        })
    }

    /// Loads `.pbstream` or a ROS map `.yaml`.
    pub fn load(path: &Path, resolution: f64) -> Result<Self, Box<dyn std::error::Error>> {
        match path.extension().and_then(|e| e.to_str()) {
            Some("pbstream") => Self::from_pbstream(&PbStream::read(path)?),
            Some("yaml") | Some("yml") => {
                Ok(Self::from_grid(load_ros_map(path, resolution)?, "ros-map"))
            }
            _ => Err("map must be .pbstream or .yaml".into()),
        }
    }
}

/// Rebuilds one global probability grid from the graph's nodes (their range data at the
/// optimized poses). Nodes without stored range data are skipped.
pub fn grid_from_graph(
    g: &crate::graph::pose_graph::PoseGraph,
    resolution: f64,
) -> Option<ProbabilityGrid> {
    grid_from_parts(&map_parts(g), resolution)
}

/// Each node's local→map transform with its range data (cheap `Arc` clones), so a map can be
/// rebuilt on another thread.
pub fn map_parts(
    g: &crate::graph::pose_graph::PoseGraph,
) -> Vec<(Pose2, std::sync::Arc<crate::range_data::RangeData>)> {
    g.nodes
        .iter()
        .filter_map(|n| {
            n.range_data
                .as_ref()
                .map(|rd| (n.global_pose.compose(&n.local_pose.inverse()), rd.clone()))
        })
        .collect()
}

pub fn grid_from_parts(
    parts: &[(Pose2, std::sync::Arc<crate::range_data::RangeData>)],
    resolution: f64,
) -> Option<ProbabilityGrid> {
    let ins = crate::inserter::ProbabilityGridInserter::new(0.55, 0.49, true);
    let mut grid: Option<ProbabilityGrid> = None;
    for (t, rd) in parts {
        let w = rd.transform(t);
        let gr = grid.get_or_insert_with(|| {
            ProbabilityGrid::new(MapLimits::new(
                resolution,
                [w.origin[0] as f64 + 2.5, w.origin[1] as f64 + 2.5],
                100,
                100,
            ))
        });
        ins.insert(&w, gr);
    }
    grid
}

/// An occupancy image in ROS map conventions (row 0 = top).
pub struct OccupancyImage {
    pub resolution: f64,
    /// World position of the bottom-left corner.
    pub origin: [f64; 2],
    pub width: usize,
    pub height: usize,
    /// 0 occupied, 254 free, 205 unknown (map_server trinary).
    pub pixels: Vec<u8>,
}

impl OccupancyImage {
    pub fn from_grid(g: &ProbabilityGrid) -> Self {
        let l = g.limits();
        let (w, h) = (l.num_y as usize, l.num_x as usize);
        let mut pixels = vec![205u8; w * h];
        for v in 0..h {
            for u in 0..w {
                let c = [v as i32, l.num_y - 1 - u as i32];
                if g.is_known(c) {
                    let p = g.probability(c);
                    pixels[v * w + u] = if p > 0.65 {
                        0
                    } else if p < 0.196 {
                        254
                    } else {
                        205
                    };
                }
            }
        }
        Self {
            resolution: l.resolution,
            origin: [
                l.max[0] - l.resolution * l.num_y as f64,
                l.max[1] - l.resolution * l.num_x as f64,
            ],
            width: w,
            height: h,
            pixels,
        }
    }

    /// `nav_msgs/OccupancyGrid` data (row 0 = bottom): -1 unknown, 0 free, 100 occupied.
    pub fn ros_data(&self) -> Vec<i8> {
        let mut d = Vec::with_capacity(self.pixels.len());
        for row in (0..self.height).rev() {
            for col in 0..self.width {
                d.push(match self.pixels[row * self.width + col] {
                    0 => 100,
                    254 => 0,
                    _ => -1,
                });
            }
        }
        d
    }

    /// Writes `<stem>.pgm` and `<stem>.yaml` (loadable by map_server and by `load_ros_map`).
    pub fn write(&self, pgm: &Path, yaml: &Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::io::BufWriter::new(std::fs::File::create(pgm)?);
        write!(f, "P5\n{} {}\n255\n", self.width, self.height)?;
        f.write_all(&self.pixels)?;
        std::fs::write(
            yaml,
            format!(
                "image: {}\nmode: trinary\nresolution: {}\norigin: [{}, {}, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n",
                pgm.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
                self.resolution,
                self.origin[0],
                self.origin[1]
            ),
        )
    }
}
