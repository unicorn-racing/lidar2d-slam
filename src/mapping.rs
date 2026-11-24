//! Online mapping: local SLAM front end plus the pose graph (Cartographer's mapping mode,
//! `mapping_2d.lua`), with map export.
//!
//! The pose graph runs either inline (deterministic: constraint search and optimization in
//! `add_scan`, as the offline bench uses it) or on a worker thread (`use_threaded_graph`, as
//! Cartographer's background thread pool): the front end then only queues the matched scan and
//! reads the latest local→global transform, so a constraint search or an optimization never
//! delays the next scan.

use crate::extrapolator::{ImuSample, OdometrySample};
use crate::geometry::Pose2;
use crate::graph::pose_graph::{GraphStats, PoseGraph, PoseGraphOptions};
use crate::io::pbstream::PbStream;
use crate::local::{LocalOptions, LocalTrajectoryBuilder, MatchingResult};
use crate::range_data::{LaserScan, RangeData};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

/// Each node's local→map transform with its range data (rebuilds the global grid).
pub type MapParts = Vec<(Pose2, Arc<RangeData>)>;

/// The map after a final optimization: everything needed to write it.
pub struct FinishedMap {
    pub parts: MapParts,
    /// Submaps (probability grids, global poses), nodes and constraints (`.pbstream`).
    pub pbstream: PbStream,
    pub stats: GraphStats,
    pub final_opt_ms: f64,
}

impl FinishedMap {
    /// One global grid from the nodes' range data at their optimized poses.
    pub fn grid(&self, resolution: f64) -> Option<crate::grid::ProbabilityGrid> {
        crate::io::rosmap::grid_from_parts(&self.parts, resolution)
    }
}

fn finish_graph(g: &mut PoseGraph) -> FinishedMap {
    let t0 = Instant::now();
    g.optimize(g.options.max_num_final_iterations);
    let final_opt_ms = t0.elapsed().as_secs_f64() * 1e3;
    FinishedMap {
        parts: crate::io::rosmap::map_parts(g),
        pbstream: PbStream::from_pose_graph(g),
        stats: g.stats,
        final_opt_ms,
    }
}

/// Worker-side statistics (threaded graph).
#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerStats {
    pub graph: GraphStats,
    /// Nodes the worker has added.
    pub nodes: usize,
    /// Longest single `add_node` (constraint searches and any optimization) [ms].
    pub max_node_ms: f64,
    /// Most nodes waiting in the queue at once.
    pub max_backlog: usize,
}

enum Msg {
    Node(Box<MatchingResult>),
    Odometry(f64, Pose2),
    Parts(mpsc::Sender<MapParts>),
    Finish(mpsc::Sender<FinishedMap>),
}

struct Worker {
    tx: mpsc::Sender<Msg>,
    ltg: Arc<Mutex<Pose2>>,
    stats: Arc<Mutex<WorkerStats>>,
    backlog: Arc<AtomicUsize>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    fn spawn(mut g: PoseGraph, trajectory: usize) -> Self {
        let (tx, rx) = mpsc::channel::<Msg>();
        let ltg = Arc::new(Mutex::new(g.local_to_global(trajectory)));
        let stats = Arc::new(Mutex::new(WorkerStats::default()));
        let backlog = Arc::new(AtomicUsize::new(0));
        let (l, st, bl) = (ltg.clone(), stats.clone(), backlog.clone());
        let handle = std::thread::Builder::new()
            .name("slam-graph".into())
            .spawn(move || {
                for m in rx {
                    match m {
                        Msg::Node(r) => {
                            let t0 = Instant::now();
                            g.add_node(trajectory, &r);
                            let ms = t0.elapsed().as_secs_f64() * 1e3;
                            *l.lock().unwrap() = g.local_to_global(trajectory);
                            bl.fetch_sub(1, Ordering::SeqCst);
                            let mut s = st.lock().unwrap();
                            s.graph = g.stats;
                            s.nodes += 1;
                            s.max_node_ms = s.max_node_ms.max(ms);
                        }
                        Msg::Odometry(t, p) => g.add_odometry(t, p),
                        Msg::Parts(reply) => {
                            let _ = reply.send(crate::io::rosmap::map_parts(&g));
                        }
                        Msg::Finish(reply) => {
                            let f = finish_graph(&mut g);
                            *l.lock().unwrap() = g.local_to_global(trajectory);
                            st.lock().unwrap().graph = g.stats;
                            let _ = reply.send(f);
                        }
                    }
                }
            })
            .expect("spawn graph worker");
        Self {
            tx,
            ltg,
            stats,
            backlog,
            handle: Some(handle),
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel ends the worker loop; wait so its graph is dropped cleanly.
        let (tx, _) = mpsc::channel();
        drop(std::mem::replace(&mut self.tx, tx));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

enum Graph {
    Inline(PoseGraph),
    Threaded(Worker),
}

pub struct Mapper {
    pub local: LocalTrajectoryBuilder,
    graph: Graph,
    pub trajectory: usize,
    pub use_odometry: bool,
}

impl Mapper {
    /// Inline (synchronous, deterministic) pose graph; see `use_threaded_graph`.
    pub fn new(
        local: LocalOptions,
        graph: PoseGraphOptions,
        sensor_to_tracking: Pose2,
        use_odometry: bool,
    ) -> Self {
        let mut g = PoseGraph::new(graph);
        g.keep_range_data = true;
        let trajectory = g.add_trajectory();
        Self {
            local: LocalTrajectoryBuilder::new(local, sensor_to_tracking),
            graph: Graph::Inline(g),
            trajectory,
            use_odometry,
        }
    }

    /// Moves the pose graph to a worker thread (call before the first scan; no-op if already
    /// threaded).
    pub fn use_threaded_graph(&mut self) {
        let Graph::Inline(g) = &mut self.graph else {
            return;
        };
        let g = std::mem::replace(g, PoseGraph::new(g.options));
        self.graph = Graph::Threaded(Worker::spawn(g, self.trajectory));
    }

    pub fn is_threaded(&self) -> bool {
        matches!(self.graph, Graph::Threaded(_))
    }

    /// The pose graph when it runs inline.
    pub fn graph(&self) -> Option<&PoseGraph> {
        match &self.graph {
            Graph::Inline(g) => Some(g),
            Graph::Threaded(_) => None,
        }
    }

    pub fn add_imu(&mut self, s: ImuSample) {
        self.local.add_imu(s);
    }

    /// Accelerometer specific force (tracking frame) for `LocalOptions::gravity`.
    pub fn add_imu_accel(&mut self, time: f64, a: [f64; 3]) {
        self.local.add_imu_accel(time, a);
    }

    /// Wheel odometry for the front end and the graph's odometry residuals (used only when
    /// `use_odometry`).
    pub fn add_odometry(&mut self, s: OdometrySample) {
        if !self.use_odometry {
            return;
        }
        self.local.add_odometry(s);
        match &mut self.graph {
            Graph::Inline(g) => g.add_odometry(s.time, s.pose),
            Graph::Threaded(w) => {
                let _ = w.tx.send(Msg::Odometry(s.time, s.pose));
            }
        }
    }

    /// Returns the map pose of the tracking frame at the scan.
    pub fn add_scan(&mut self, scan: &LaserScan) -> Option<(f64, Pose2)> {
        let r = self.local.add_scan(scan)?;
        Some(self.add_matching_result(r).1)
    }

    /// Hands a front-end result to the graph (inline: adds the node now; threaded: queues it).
    /// Returns whether it becomes a node and the map pose at the scan with the current
    /// local→global transform.
    pub fn add_matching_result(&mut self, r: MatchingResult) -> (bool, (f64, Pose2)) {
        let (time, local) = (r.time, r.local_pose);
        let node = r.insertion.is_some();
        match &mut self.graph {
            Graph::Inline(g) => {
                g.add_node(self.trajectory, &r);
            }
            Graph::Threaded(w) => {
                if node {
                    let b = w.backlog.fetch_add(1, Ordering::SeqCst) + 1;
                    let mut s = w.stats.lock().unwrap();
                    s.max_backlog = s.max_backlog.max(b);
                    drop(s);
                    let _ = w.tx.send(Msg::Node(Box::new(r)));
                }
            }
        }
        (node, (time, self.local_to_global().compose(&local)))
    }

    /// The trajectory's current local→global transform.
    pub fn local_to_global(&self) -> Pose2 {
        match &self.graph {
            Graph::Inline(g) => g.local_to_global(self.trajectory),
            Graph::Threaded(w) => *w.ltg.lock().unwrap(),
        }
    }

    pub fn stats(&self) -> WorkerStats {
        match &self.graph {
            Graph::Inline(g) => WorkerStats {
                graph: g.stats,
                nodes: g.nodes.len(),
                ..Default::default()
            },
            Graph::Threaded(w) => *w.stats.lock().unwrap(),
        }
    }

    /// Nodes queued for the worker and not yet added (0 inline).
    pub fn backlog(&self) -> usize {
        match &self.graph {
            Graph::Inline(_) => 0,
            Graph::Threaded(w) => w.backlog.load(Ordering::SeqCst),
        }
    }

    /// Map parts as of now (inline) or once the worker has added the nodes queued so far
    /// (threaded); the result arrives on the returned channel without blocking the caller.
    pub fn request_map_parts(&self) -> mpsc::Receiver<MapParts> {
        let (tx, rx) = mpsc::channel();
        match &self.graph {
            Graph::Inline(g) => {
                let _ = tx.send(crate::io::rosmap::map_parts(g));
            }
            Graph::Threaded(w) => {
                let _ = w.tx.send(Msg::Parts(tx));
            }
        }
        rx
    }

    /// Final optimization (as `finish_trajectory`, after every queued node), then the map.
    /// Threaded: the result arrives on the channel when the worker gets there. Mapping can
    /// continue afterwards.
    pub fn finish_async(&mut self) -> mpsc::Receiver<FinishedMap> {
        let (tx, rx) = mpsc::channel();
        match &mut self.graph {
            Graph::Inline(g) => {
                let _ = tx.send(finish_graph(g));
            }
            Graph::Threaded(w) => {
                let _ = w.tx.send(Msg::Finish(tx));
            }
        }
        rx
    }

    /// `finish_async`, waiting for the result.
    pub fn finish_map(&mut self) -> Option<FinishedMap> {
        self.finish_async().recv().ok()
    }

    /// Final optimization, then the global grid.
    pub fn finish(&mut self) -> Option<crate::grid::ProbabilityGrid> {
        self.finish_map()?
            .grid(self.local.options.submaps.resolution)
    }
}
