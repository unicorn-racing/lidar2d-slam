//! 2D pose graph: nodes, submaps, constraint search and optimization
//! (`mapping/internal/2d/pose_graph_2d.cc`, `constraints/constraint_builder_2d.cc`,
//! `overlapping/pure_localization_trimmer.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.
//
// Differences from Cartographer, all deliberate and documented in docs/slam/SURVEY.md:
// - constraint search and optimization run synchronously when a node is added (the ROS node
//   runs the whole graph on a worker thread instead of Cartographer's thread pool);
// - frozen (loaded) nodes are not matched against newly finished submaps of a localization
//   trajectory.

use super::spa::{self, Edge};
use crate::geometry::Pose2;
use crate::local::MatchingResult;
use crate::range_data::RangeData;
use crate::scan_matching::fast_csm::{FastCorrelativeScanMatcher, FastCsmOptions};
use crate::scan_matching::nonlinear::{nonlinear_match, NonlinearOptions};
use crate::submap::Submap2D;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstraintOptions {
    pub sampling_ratio: f64,
    pub max_constraint_distance: f64,
    pub min_score: f32,
    pub global_localization_min_score: f32,
    pub loop_closure_translation_weight: f64,
    pub loop_closure_rotation_weight: f64,
    pub fast_csm: FastCsmOptions,
    pub nonlinear: NonlinearOptions,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseGraphOptions {
    pub optimize_every_n_nodes: usize,
    pub constraint: ConstraintOptions,
    pub matcher_translation_weight: f64,
    pub matcher_rotation_weight: f64,
    pub huber_scale: f64,
    pub local_slam_pose_translation_weight: f64,
    pub local_slam_pose_rotation_weight: f64,
    /// Consecutive-node wheel-odometry residuals (Cartographer `odometry_*_weight`; the stack
    /// sets 0, upstream defaults 1e5).
    pub odometry_translation_weight: f64,
    pub odometry_rotation_weight: f64,
    pub max_num_iterations: usize,
    pub max_num_final_iterations: usize,
    pub global_sampling_ratio: f64,
    pub global_constraint_search_after_n_seconds: f64,
    /// `pure_localization_trimmer.max_submaps_to_keep` for non-frozen trajectories (0 = off).
    pub max_submaps_to_keep: usize,
    /// Apply `constraint.max_constraint_distance` to frozen submaps as well (Cartographer: the
    /// distance from the node to the submap's origin). True in every preset. A frozen map
    /// loaded from a ROS map `.yaml` is one submap whose origin is the map frame's origin, so
    /// the gate then measures the distance from (0, 0) and no scan farther than 15 m from it
    /// ever gets a frozen-map constraint (on map `f`: 41 % of the raceline, 2026-11-15); the
    /// localizer turns it off for such maps (`LocalizerOptions::ros_map_distance_gate`).
    pub frozen_distance_gate: bool,
}

impl PoseGraphOptions {
    /// The stack's `mapping_2d.lua` POSE_GRAPH (Cartographer defaults + overrides).
    pub fn stack_mapping() -> Self {
        Self {
            optimize_every_n_nodes: 100,
            constraint: ConstraintOptions {
                sampling_ratio: 0.3,
                max_constraint_distance: 15.0,
                min_score: 0.6,
                global_localization_min_score: 0.8,
                loop_closure_translation_weight: 1.1e4,
                loop_closure_rotation_weight: 1e5,
                fast_csm: FastCsmOptions {
                    linear_search_window: 1.5,
                    angular_search_window: 30f64.to_radians(),
                    branch_and_bound_depth: 7,
                },
                nonlinear: NonlinearOptions {
                    occupied_space_weight: 20.0,
                    translation_weight: 10.0,
                    rotation_weight: 1.0,
                    max_num_iterations: 10,
                },
            },
            matcher_translation_weight: 5e2,
            matcher_rotation_weight: 1.6e3,
            huber_scale: 1e1,
            local_slam_pose_translation_weight: 1e5,
            local_slam_pose_rotation_weight: 1e5,
            odometry_translation_weight: 0.0,
            odometry_rotation_weight: 0.0,
            max_num_iterations: 50,
            max_num_final_iterations: 200,
            global_sampling_ratio: 0.0,
            global_constraint_search_after_n_seconds: 1000.0,
            max_submaps_to_keep: 0,
            frozen_distance_gate: true,
        }
    }

    /// Cartographer's upstream defaults (`pose_graph.lua`), for same-config comparisons.
    pub fn cartographer_default() -> Self {
        let mut o = Self::stack_mapping();
        o.optimize_every_n_nodes = 90;
        o.constraint.min_score = 0.55;
        o.constraint.global_localization_min_score = 0.6;
        o.constraint.fast_csm.linear_search_window = 7.0;
        o.odometry_translation_weight = 1e5;
        o.odometry_rotation_weight = 1e5;
        o.global_sampling_ratio = 0.003;
        o.global_constraint_search_after_n_seconds = 10.0;
        o
    }

    /// The stack's `localization_2d.lua`.
    pub fn stack_localization() -> Self {
        let mut o = Self::stack_mapping();
        o.optimize_every_n_nodes = 3;
        o.constraint.fast_csm.linear_search_window = 2.0;
        o.max_submaps_to_keep = 3;
        o
    }
}

fn graph_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("UR_SLAM_GRAPH_LOG").is_some())
}

/// Diagnostic (2026-11-15-slam-jumps): every frozen-map constraint candidate with the gate
/// that decided it; for candidates the distance gate drops, also the score the match would
/// have had (the match is run, its result discarded). Off unless `UR_SLAM_CAND_LOG` is set.
fn cand_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("UR_SLAM_CAND_LOG").is_some())
}

/// Diagnostic (2026-11-15-slam-jumps): per optimization, how the published local→global
/// transform moved and what held the graph. Off unless `UR_SLAM_OPT_LOG` is set.
fn opt_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("UR_SLAM_OPT_LOG").is_some())
}

#[derive(Debug, Clone, Copy, Default)]
struct FixedRatioSampler {
    ratio: f64,
    pulses: u64,
    samples: u64,
}

impl FixedRatioSampler {
    fn new(ratio: f64) -> Self {
        Self {
            ratio,
            pulses: 0,
            samples: 0,
        }
    }
    fn pulse(&mut self) -> bool {
        self.pulses += 1;
        if (self.samples as f64) / (self.pulses as f64) < self.ratio {
            self.samples += 1;
            true
        } else {
            false
        }
    }
}

pub struct SubmapEntry {
    pub trajectory: usize,
    pub local_pose: Pose2,
    pub global_pose: Pose2,
    pub submap: Arc<Submap2D>,
    pub finished: bool,
    pub frozen: bool,
    pub trimmed: bool,
    pub nodes: BTreeSet<usize>,
    matcher: Option<Arc<FastCorrelativeScanMatcher>>,
    sampler: FixedRatioSampler,
}

pub struct NodeEntry {
    pub trajectory: usize,
    pub time: f64,
    pub local_pose: Pose2,
    pub global_pose: Pose2,
    pub cloud: Arc<Vec<[f32; 2]>>,
    pub range_data: Option<Arc<RangeData>>,
    pub frozen: bool,
    pub trimmed: bool,
    /// Validation gate (localization): 1σ along-track uncertainty of this node's pose when it
    /// was added; a frozen-map constraint moving it more than 3σ along the track is rejected
    /// (RESULTS §8.12). None = no gate.
    pub along_gate_sigma: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
pub struct Constraint {
    pub submap: usize,
    pub node: usize,
    /// Node pose in the submap's local frame.
    pub relative: Pose2,
    pub translation_weight: f64,
    pub rotation_weight: f64,
    pub inter: bool,
    pub score: f32,
}

#[derive(Default)]
struct TrajectoryState {
    frozen: bool,
    /// Active-submap index (since trajectory start) → graph submap id.
    submap_ids: HashMap<usize, usize>,
    last_node: Option<usize>,
    /// Pose of the trajectory's local frame in the map (initial pose), with time.
    initial_pose: Option<(Pose2, f64)>,
    /// Last time this trajectory was connected to a frozen one.
    last_connection_time: f64,
    global_sampler: FixedRatioSampler,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GraphStats {
    pub optimizations: usize,
    pub constraint_searches: usize,
    pub inter_constraints: usize,
    pub global_searches: usize,
    pub last_solve_ms: f64,
    /// Constraints rejected by the along-track validation gate.
    pub gated: usize,
}

pub struct PoseGraph {
    pub options: PoseGraphOptions,
    pub submaps: Vec<SubmapEntry>,
    pub nodes: Vec<NodeEntry>,
    pub constraints: Vec<Constraint>,
    trajectories: Vec<TrajectoryState>,
    nodes_since_optimization: usize,
    pub stats: GraphStats,
    pub keep_range_data: bool,
    /// Wheel odometry (time, pose), for the odometry residuals.
    odometry: Vec<(f64, Pose2)>,
    next_gate: Option<f64>,
}

impl PoseGraph {
    pub fn new(options: PoseGraphOptions) -> Self {
        Self {
            options,
            submaps: Vec::new(),
            nodes: Vec::new(),
            constraints: Vec::new(),
            trajectories: Vec::new(),
            nodes_since_optimization: 0,
            stats: GraphStats::default(),
            keep_range_data: false,
            odometry: Vec::new(),
            next_gate: None,
        }
    }

    /// Wheel odometry for the graph's odometry residuals (only used with non-zero weights).
    pub fn add_odometry(&mut self, time: f64, pose: Pose2) {
        if (self.options.odometry_translation_weight > 0.0
            || self.options.odometry_rotation_weight > 0.0)
            && self.odometry.last().is_none_or(|l| time > l.0)
        {
            self.odometry.push((time, pose));
        }
    }

    /// `InterpolateOdometry`: None outside the recorded span.
    fn odometry_at(&self, t: f64) -> Option<Pose2> {
        let i = self.odometry.partition_point(|o| o.0 < t);
        if i >= self.odometry.len() {
            return None;
        }
        if i == 0 {
            return (self.odometry[0].0 == t).then_some(self.odometry[0].1);
        }
        let (a, b) = (self.odometry[i - 1], self.odometry[i]);
        Some(Pose2::interpolate(&a.1, &b.1, (t - a.0) / (b.0 - a.0)))
    }

    pub fn add_trajectory(&mut self) -> usize {
        self.trajectories.push(TrajectoryState {
            last_connection_time: f64::NEG_INFINITY,
            global_sampler: FixedRatioSampler::new(self.options.global_sampling_ratio),
            ..Default::default()
        });
        self.trajectories.len() - 1
    }

    /// Adds a frozen trajectory made of finished submaps at fixed global poses.
    pub fn add_frozen_submaps(&mut self, submaps: Vec<(Pose2, Submap2D)>) -> usize {
        let t = self.add_trajectory();
        self.trajectories[t].frozen = true;
        for (g, s) in submaps {
            let matcher = Some(Arc::new(FastCorrelativeScanMatcher::new(
                &s.grid,
                self.options.constraint.fast_csm,
            )));
            self.submaps.push(SubmapEntry {
                trajectory: t,
                local_pose: s.local_pose(),
                global_pose: g,
                submap: Arc::new(s),
                finished: true,
                frozen: true,
                trimmed: false,
                nodes: BTreeSet::new(),
                matcher,
                sampler: FixedRatioSampler::new(self.options.constraint.sampling_ratio),
            });
        }
        t
    }

    /// `SetInitialTrajectoryPose`: the trajectory's local frame origin is at `map_pose`
    /// (relative to the frozen map), connecting it to the frozen trajectories at `time`.
    pub fn set_initial_pose(&mut self, trajectory: usize, map_pose: Pose2, time: f64) {
        let t = &mut self.trajectories[trajectory];
        t.initial_pose = Some((map_pose, time));
        t.last_connection_time = time;
    }

    /// Current local→global transform of a trajectory (what `/tracked_pose` applies).
    pub fn local_to_global(&self, trajectory: usize) -> Pose2 {
        let t = &self.trajectories[trajectory];
        let last = t
            .submap_ids
            .values()
            .copied()
            .filter(|&s| !self.submaps[s].trimmed)
            .max();
        match last {
            Some(s) => self.submaps[s]
                .global_pose
                .compose(&self.submaps[s].local_pose.inverse()),
            None => t.initial_pose.map_or(Pose2::IDENTITY, |p| p.0),
        }
    }

    fn submap_id(&mut self, trajectory: usize, idx: usize, snapshot: &Arc<Submap2D>) -> usize {
        if let Some(&id) = self.trajectories[trajectory].submap_ids.get(&idx) {
            self.submaps[id].submap = Arc::clone(snapshot);
            return id;
        }
        // InitializeGlobalSubmapPoses.
        let ltg = self.local_to_global(trajectory);
        let local = snapshot.local_pose();
        let id = self.submaps.len();
        self.submaps.push(SubmapEntry {
            trajectory,
            local_pose: local,
            global_pose: ltg.compose(&local),
            submap: Arc::clone(snapshot),
            finished: false,
            frozen: false,
            trimmed: false,
            nodes: BTreeSet::new(),
            matcher: None,
            sampler: FixedRatioSampler::new(self.options.constraint.sampling_ratio),
        });
        self.trajectories[trajectory].submap_ids.insert(idx, id);
        id
    }

    /// Adds a matched scan that was inserted into submaps. Returns the node id.
    /// Along-track gate (1σ, m) for the next node added (localization; see `NodeEntry`).
    pub fn set_next_node_gate(&mut self, sigma: Option<f64>) {
        self.next_gate = sigma;
    }

    pub fn add_node(&mut self, trajectory: usize, r: &MatchingResult) -> Option<usize> {
        let ins = r.insertion.as_ref()?;
        let ids: Vec<usize> = ins
            .submaps
            .iter()
            .map(|(i, s)| self.submap_id(trajectory, *i, s))
            .collect();
        let m = ids[0];
        let global = self.submaps[m]
            .global_pose
            .compose(&self.submaps[m].local_pose.inverse())
            .compose(&r.local_pose);
        let nid = self.nodes.len();
        self.nodes.push(NodeEntry {
            trajectory,
            time: r.time,
            local_pose: r.local_pose,
            global_pose: global,
            cloud: Arc::new(r.filtered_cloud.clone()),
            range_data: self
                .keep_range_data
                .then(|| Arc::new(r.range_data_in_local.clone())),
            frozen: false,
            trimmed: false,
            along_gate_sigma: self.next_gate.take(),
        });
        self.trajectories[trajectory].last_node = Some(nid);
        for &s in &ids {
            self.submaps[s].nodes.insert(nid);
            let rel = self.submaps[s].local_pose.inverse().compose(&r.local_pose);
            self.constraints.push(Constraint {
                submap: s,
                node: nid,
                relative: rel,
                translation_weight: self.options.matcher_translation_weight,
                rotation_weight: self.options.matcher_rotation_weight,
                inter: false,
                score: 0.0,
            });
        }
        // Newly finished submap (the front one).
        let newly_finished = ins.finished.map(|_| m);
        if let Some(f) = newly_finished {
            self.submaps[f].finished = true;
        }
        // Node vs all finished submaps not containing it.
        let finished: Vec<usize> = (0..self.submaps.len())
            .filter(|&s| {
                self.submaps[s].finished
                    && !self.submaps[s].trimmed
                    && !self.submaps[s].nodes.contains(&nid)
                    && Some(s) != newly_finished
            })
            .collect();
        for s in finished {
            self.compute_constraint(nid, s);
        }
        if let Some(f) = newly_finished {
            let others: Vec<usize> = (0..self.nodes.len())
                .filter(|&n| {
                    !self.nodes[n].trimmed
                        && !self.nodes[n].frozen
                        && !self.submaps[f].nodes.contains(&n)
                })
                .collect();
            for n in others {
                self.compute_constraint(n, f);
            }
        }
        self.nodes_since_optimization += 1;
        if self.options.optimize_every_n_nodes > 0
            && self.nodes_since_optimization > self.options.optimize_every_n_nodes
        {
            self.optimize(self.options.max_num_iterations);
        }
        Some(nid)
    }

    fn matcher(&mut self, s: usize) -> Arc<FastCorrelativeScanMatcher> {
        if self.submaps[s].matcher.is_none() {
            self.submaps[s].matcher = Some(Arc::new(FastCorrelativeScanMatcher::new(
                &self.submaps[s].submap.grid,
                self.options.constraint.fast_csm,
            )));
        }
        Arc::clone(self.submaps[s].matcher.as_ref().unwrap())
    }

    fn compute_constraint(&mut self, n: usize, s: usize) {
        let (nt, st) = (self.nodes[n].trajectory, self.submaps[s].trajectory);
        let node_time = self.nodes[n].time;
        let o = self.options;
        let connected = nt == st
            || node_time
                < self.trajectories[nt].last_connection_time
                    + o.global_constraint_search_after_n_seconds;
        let c = o.constraint;
        let cloud = Arc::clone(&self.nodes[n].cloud);
        let frozen = self.submaps[s].frozen;
        // Diagnostic (UR_SLAM_CAND_LOG): one line per frozen-map candidate.
        let clog = cand_log() && frozen;
        let cand = |what: &str, g: &NodeEntry, dist: f64| {
            eprintln!(
                "cand t={:.3} node={} submap={} at ({:.2},{:.2}) dist {:.2} -> {}",
                node_time, n, s, g.global_pose.x, g.global_pose.y, dist, what
            );
        };
        let mut dist = f64::NAN;
        let result = if connected {
            let rel = self.submaps[s]
                .global_pose
                .inverse()
                .compose(&self.nodes[n].global_pose);
            dist = rel.norm();
            let far = dist > c.max_constraint_distance && (o.frozen_distance_gate || !frozen);
            if far || !self.submaps[s].sampler.pulse() {
                if clog {
                    let what = if far {
                        // What the match would have scored without the distance gate.
                        let init = self.submaps[s].local_pose.compose(&rel);
                        let w = self.matcher(s).match_pose(&init, &cloud, 0.0);
                        format!(
                            "distance gate (would score {:.3})",
                            w.map_or(f32::NAN, |r| r.1)
                        )
                    } else {
                        "not sampled".to_string()
                    };
                    cand(&what, &self.nodes[n], dist);
                }
                return;
            }
            self.stats.constraint_searches += 1;
            let init = self.submaps[s].local_pose.compose(&rel);
            let r = self.matcher(s).match_pose(&init, &cloud, c.min_score);
            if clog && r.is_none() {
                let w = self.matcher(s).match_pose(&init, &cloud, 0.0);
                cand(
                    &format!(
                        "score {:.3} < {:.2}",
                        w.map_or(f32::NAN, |r| r.1),
                        c.min_score
                    ),
                    &self.nodes[n],
                    dist,
                );
            }
            r
        } else if self.trajectories[nt].global_sampler.pulse() {
            self.stats.global_searches += 1;
            self.matcher(s)
                .match_full_submap(&cloud, c.global_localization_min_score)
        } else {
            if clog {
                cand(
                    "not connected, global search not sampled",
                    &self.nodes[n],
                    dist,
                );
            }
            return;
        };
        let Some((est, score)) = result else { return };
        let (refined, _) = nonlinear_match(
            &c.nonlinear,
            [est.x, est.y],
            &est,
            &cloud,
            &self.submaps[s].submap.grid,
        );
        let relative = self.submaps[s].local_pose.inverse().compose(&refined);
        if let Some(sa) = self.nodes[n].along_gate_sigma {
            let implied = self.submaps[s].global_pose.compose(&relative);
            let d = self.nodes[n].global_pose.inverse().compose(&implied);
            if graph_log() && d.x.abs() > 0.5 {
                eprintln!(
                    "gate t={:.3} along {:+.3} sigma_along {:.3} -> {}",
                    node_time,
                    d.x,
                    sa,
                    if d.x.abs() > 3.0 * sa {
                        "rejected"
                    } else {
                        "passed"
                    }
                );
            }
            if d.x.abs() > 3.0 * sa {
                self.stats.gated += 1;
                if clog {
                    cand(
                        &format!(
                            "along gate (score {score:.3}, along {:+.3} > 3 x {sa:.3})",
                            d.x
                        ),
                        &self.nodes[n],
                        dist,
                    );
                }
                return;
            }
        }
        if clog {
            cand(&format!("added (score {score:.3})"), &self.nodes[n], dist);
        }
        if graph_log() {
            // Diagnostic (RESULTS §8.12): how far the constraint moves the node, and the
            // along-track score profile of the match (look-alikes show as a second peak).
            let implied = self.submaps[s].global_pose.compose(&relative);
            let d = self.nodes[n].global_pose.inverse().compose(&implied);
            let g = &self.submaps[s].submap.grid;
            let l = g.limits();
            let prof: Vec<String> = (-15..=15)
                .step_by(3)
                .map(|k| {
                    let sh = refined.compose(&Pose2::translation(k as f64 * 0.1, 0.0));
                    let sc = cloud
                        .iter()
                        .map(|p| g.probability(l.cell_index(sh.apply_f32(*p))))
                        .sum::<f32>()
                        / cloud.len().max(1) as f32;
                    format!("{sc:.2}")
                })
                .collect();
            eprintln!(
                "constraint t={:.3} node={} submap={} score={:.3} moves node along {:+.3} lat {:+.3} yaw {:+.2}deg global ({:.2},{:.2}) along-profile[-1.5..1.5]={}",
                node_time,
                n,
                s,
                score,
                d.x,
                d.y,
                d.theta.to_degrees(),
                implied.x,
                implied.y,
                prof.join(" ")
            );
        }
        self.constraints.push(Constraint {
            submap: s,
            node: n,
            relative,
            translation_weight: c.loop_closure_translation_weight,
            rotation_weight: c.loop_closure_rotation_weight,
            inter: true,
            score,
        });
        self.stats.inter_constraints += 1;
        if nt != st {
            let t = &mut self.trajectories[nt];
            t.last_connection_time = t.last_connection_time.max(node_time);
        }
    }

    /// Runs SPA over all non-trimmed submaps and nodes.
    pub fn optimize(&mut self, iterations: usize) {
        let t0 = std::time::Instant::now();
        self.nodes_since_optimization = 0;
        let mut poses = Vec::new();
        let mut fixed = Vec::new();
        let mut sv = vec![usize::MAX; self.submaps.len()];
        let mut nv = vec![usize::MAX; self.nodes.len()];
        let mut first_fixed = false;
        for (i, s) in self.submaps.iter().enumerate() {
            if s.trimmed {
                continue;
            }
            sv[i] = poses.len();
            poses.push(s.global_pose);
            // The first submap of the first non-frozen trajectory is fixed unless frozen
            // submaps anchor the map.
            let any_frozen = self.trajectories.iter().any(|t| t.frozen);
            let fix = s.frozen || (!any_frozen && !first_fixed);
            if !s.frozen && !any_frozen {
                first_fixed = true;
            }
            fixed.push(fix);
        }
        for (i, n) in self.nodes.iter().enumerate() {
            if n.trimmed {
                continue;
            }
            nv[i] = poses.len();
            poses.push(n.global_pose);
            fixed.push(n.frozen);
        }
        let mut edges = Vec::with_capacity(self.constraints.len() + self.nodes.len());
        for c in &self.constraints {
            if sv[c.submap] == usize::MAX || nv[c.node] == usize::MAX {
                continue;
            }
            edges.push(Edge {
                a: sv[c.submap],
                b: nv[c.node],
                z: c.relative,
                translation_weight: c.translation_weight,
                rotation_weight: c.rotation_weight,
                huber: if c.inter {
                    self.options.huber_scale
                } else {
                    0.0
                },
            });
        }
        if graph_log() {
            let active_nodes = self
                .nodes
                .iter()
                .filter(|n| !n.trimmed && !n.frozen)
                .count();
            let newest = self
                .nodes
                .iter()
                .rev()
                .find(|n| !n.frozen)
                .map_or(0.0, |n| n.time);
            eprintln!(
                "optimize t={:.3} active_nodes={} inter_edges={} (constraints total {})",
                newest,
                active_nodes,
                edges.iter().filter(|e| e.huber > 0.0).count(),
                self.constraints.len()
            );
        }
        // Consecutive local-SLAM poses within each trajectory.
        let mut last: HashMap<usize, usize> = HashMap::new();
        for (i, n) in self.nodes.iter().enumerate() {
            if n.trimmed || n.frozen {
                continue;
            }
            if let Some(&p) = last.get(&n.trajectory) {
                if p + 1 == i
                    || self.nodes[p + 1..i]
                        .iter()
                        .all(|m| m.trajectory != n.trajectory)
                {
                    let ow = (
                        self.options.odometry_translation_weight,
                        self.options.odometry_rotation_weight,
                    );
                    if ow.0 > 0.0 || ow.1 > 0.0 {
                        if let (Some(o1), Some(o2)) = (
                            self.odometry_at(self.nodes[p].time),
                            self.odometry_at(n.time),
                        ) {
                            edges.push(Edge {
                                a: nv[p],
                                b: nv[i],
                                z: o1.between(&o2),
                                translation_weight: ow.0,
                                rotation_weight: ow.1,
                                huber: 0.0,
                            });
                        }
                    }
                    edges.push(Edge {
                        a: nv[p],
                        b: nv[i],
                        z: self.nodes[p].local_pose.between(&n.local_pose),
                        translation_weight: self.options.local_slam_pose_translation_weight,
                        rotation_weight: self.options.local_slam_pose_rotation_weight,
                        huber: 0.0,
                    });
                }
            }
            last.insert(n.trajectory, i);
        }
        // Diagnostic (UR_SLAM_OPT_LOG): the published transform and the newest node before.
        let before: Vec<Option<(Pose2, Pose2, f64)>> = if opt_log() {
            (0..self.trajectories.len())
                .map(|t| {
                    let tr = &self.trajectories[t];
                    let last = tr.last_node.filter(|_| !tr.frozen)?;
                    Some((
                        self.local_to_global(t),
                        self.nodes[last].local_pose,
                        self.nodes[last].time,
                    ))
                })
                .collect()
        } else {
            Vec::new()
        };
        let poses_before = if opt_log() { poses.clone() } else { Vec::new() };
        spa::solve(&mut poses, &fixed, &edges, iterations);
        for (i, s) in self.submaps.iter_mut().enumerate() {
            if sv[i] != usize::MAX {
                s.global_pose = poses[sv[i]];
            }
        }
        for (i, n) in self.nodes.iter_mut().enumerate() {
            if nv[i] != usize::MAX {
                n.global_pose = poses[nv[i]];
            }
        }
        self.stats.optimizations += 1;
        self.stats.last_solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (sub_before, frozen_before, own_before, newest_frozen) = if opt_log() {
            self.inter_counts()
        } else {
            (0, 0, 0, f64::NAN)
        };
        self.trim();
        if opt_log() {
            let max_move = poses
                .iter()
                .zip(&poses_before)
                .map(|(a, b)| (a.x - b.x).hypot(a.y - b.y))
                .fold(0.0f64, f64::max);
            let (sub_after, frozen_after, own_after, _) = self.inter_counts();
            for (t, b) in before.iter().enumerate() {
                let Some((ltg0, local, time)) = b else {
                    continue;
                };
                // Shift of the published pose of the newest node, in its own frame.
                let p0 = ltg0.compose(local);
                let p1 = self.local_to_global(t).compose(local);
                let d = p0.inverse().compose(&p1);
                eprintln!(
                    "opt t={:.3} traj={} pose ({:.2},{:.2}) shift along {:+.3} lat {:+.3} yaw {:+.2}deg | max node move {:.3} | before trim: submaps {} inter frozen {} own {}, newest frozen-map node {:.2} s old | after trim: submaps {} inter frozen {} own {}",
                    time,
                    t,
                    p1.x,
                    p1.y,
                    d.x,
                    d.y,
                    d.theta.to_degrees(),
                    max_move,
                    sub_before,
                    frozen_before,
                    own_before,
                    time - newest_frozen,
                    sub_after,
                    frozen_after,
                    own_after
                );
            }
        }
    }

    /// Diagnostic: live non-frozen submaps, inter constraints to frozen and to own submaps,
    /// and the time of the newest node with a frozen-map constraint.
    fn inter_counts(&self) -> (usize, usize, usize, f64) {
        let subs = self
            .submaps
            .iter()
            .filter(|s| !s.frozen && !s.trimmed)
            .count();
        let (mut fz, mut own, mut newest) = (0, 0, f64::NAN);
        for c in self.constraints.iter().filter(|c| c.inter) {
            if self.submaps[c.submap].trimmed || self.nodes[c.node].trimmed {
                continue;
            }
            if self.submaps[c.submap].frozen {
                fz += 1;
                let t = self.nodes[c.node].time;
                if newest.is_nan() || t > newest {
                    newest = t;
                }
            } else {
                own += 1;
            }
        }
        (subs, fz, own, newest)
    }

    /// Pure-localization trimmer: keep the newest `max_submaps_to_keep` submaps of each
    /// non-frozen trajectory; drop older finished ones with their constraints and the nodes
    /// no longer intra-constrained to a kept submap.
    fn trim(&mut self) {
        let k = self.options.max_submaps_to_keep;
        if k == 0 {
            return;
        }
        for t in 0..self.trajectories.len() {
            if self.trajectories[t].frozen {
                continue;
            }
            let mut ids: Vec<usize> = self.trajectories[t]
                .submap_ids
                .values()
                .copied()
                .filter(|&s| !self.submaps[s].trimmed)
                .collect();
            ids.sort_unstable();
            if ids.len() <= k {
                continue;
            }
            for &s in &ids[..ids.len() - k] {
                if !self.submaps[s].finished {
                    continue;
                }
                self.submaps[s].trimmed = true;
                self.submaps[s].matcher = None;
            }
        }
        // Nodes without an intra constraint to a live submap are trimmed.
        let mut alive = vec![false; self.nodes.len()];
        for c in &self.constraints {
            if !c.inter && !self.submaps[c.submap].trimmed {
                alive[c.node] = true;
            }
        }
        for (i, n) in self.nodes.iter_mut().enumerate() {
            if !n.frozen && !alive[i] {
                n.trimmed = true;
                n.range_data = None;
            }
        }
        let (subs, nodes) = (&self.submaps, &self.nodes);
        self.constraints
            .retain(|c| !subs[c.submap].trimmed && !nodes[c.node].trimmed);
    }

    /// Global poses of all (non-trimmed) nodes of a trajectory, by time.
    pub fn trajectory_poses(&self, trajectory: usize) -> Vec<(f64, Pose2)> {
        self.nodes
            .iter()
            .filter(|n| n.trajectory == trajectory && !n.trimmed)
            .map(|n| (n.time, n.global_pose))
            .collect()
    }
}
