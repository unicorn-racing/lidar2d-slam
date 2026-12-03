//! Localization on a frozen map: the local SLAM front end plus a pose graph holding the
//! frozen submaps (Cartographer's pure-localization design, `localization_2d.lua`).

use crate::extrapolator::{ImuSample, OdometrySample};
use crate::geometry::Pose2;
use crate::graph::pose_graph::{PoseGraph, PoseGraphOptions};
use crate::io::rosmap::FrozenMap;
use crate::local::{LocalOptions, LocalTrajectoryBuilder};
use crate::range_data::LaserScan;
use crate::submap::Submap2D;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalizerOptions {
    pub local: LocalOptions,
    pub graph: PoseGraphOptions,
    /// Feed wheel odometry to the extrapolator (Cartographer `use_odometry`).
    pub use_odometry: bool,
    /// Global relocalization when lost (and at start without an initial pose).
    pub relocalization: Option<RelocalizationOptions>,
    /// Measured wheel-odometry scale uncertainty (1σ, fraction): the along-track position
    /// uncertainty grows by `odom_scale_sigma × distance` while the map does not observe the
    /// along-track direction (docs/slam/PARAMS.md; calibration in REAL_CAR.md).
    pub odom_scale_sigma: f64,
    /// Measured isotropic position floor (1σ, m) added to the scan-match covariance: map
    /// discretization, map-vs-world mismatch and correlated beam errors that the Hessian does
    /// not see (PARAMS.md; fitted on calibration runs, validated on held-out runs).
    pub position_floor_sigma: f64,
    /// Online wheel-odometry scale from the frozen map (RESULTS §8.10): the odometry is scaled
    /// by (map-observed along-track distance / odometry distance) before it reaches the
    /// extrapolators, so the along-track prediction and the published speed are corrected.
    pub odom_scale_from_map: bool,
    /// Measured residual scale error after the map-derived estimate (1σ; held-out: |estimate ×
    /// injected − 1| mean 0.0034–0.0046, max 0.0062): the along-track growth of the covariance
    /// uses max(this, the estimate's standard error) once the estimate has data (§8.12).
    pub odom_scale_residual_sigma: f64,
    /// Along-track validation gate on frozen-map constraints (3σ of the published along-track
    /// uncertainty; RESULTS §8.12).
    pub along_gate: bool,
    /// Take only the forward wheel displacement from the odometry; its heading changes come
    /// from the gyro (needs IMU data; without it the odometry's own yaw is kept). Real car: the
    /// steering-derived yaw rate of `/vesc/odom` is 1.6–2.7× the true one (REAL_CAR.md). Off
    /// by default (sim behaviour unchanged).
    pub odom_speed_only: bool,
    /// Wheel-slip gate on the odometry velocity ([`SlipGateOptions`]); None = off (default).
    pub slip_gate: Option<SlipGateOptions>,
    /// Carry the estimated velocity across a relocalization restart: the new trajectory's
    /// extrapolator starts at the old velocity instead of standstill. Off by default.
    pub carry_velocity: bool,
    /// Keep Cartographer's constraint-distance gate (`max_constraint_distance`, 15 m from the
    /// submap origin) for a frozen map loaded from a ROS map `.yaml`. Such a map is one submap
    /// whose origin is the map frame's origin, so with the gate a scan more than 15 m from
    /// (0, 0) never gets a frozen-map constraint: on map `f` the whole top half of the track,
    /// where the trajectory then hangs on local SLAM alone and jumps along the straights
    /// (2026-11-15-slam-jumps). False by default: such a map is matched wherever the scan is
    /// (the matcher's search window still bounds each match). True restores the old behaviour.
    /// `.pbstream` maps (many submaps with their own origins) keep the gate either way.
    pub ros_map_distance_gate: bool,
    /// Slip gate, speed criterion (2026-11-15-slip-gate): over a window that contains scans
    /// predicted while the gate was closed, the wheel-vs-scan comparison counts only where the
    /// scans settle the closed-state front end within the hold. Closed, the front end predicts at
    /// constant velocity (pose-derived) and matches against its own recent scans, so where the
    /// scans hardly observe the along-track direction its matched velocity is its own prediction:
    /// compared with the wheel it kept the gate closed while the car accelerated, braked or
    /// stopped, and the estimate ran on (14 m after a crash in Isaac). Settled: the along-track
    /// information over the translation prior's, r (the covariance's test is r > 1), gives the
    /// per-scan correction gain κ = r/(1+r) of that constant-velocity tracker, whose time constant
    /// is ≈ 2·T_scan/κ; three of them must fit in `hold_s`, i.e. κ ≥ 1 − exp(−6·T_scan/hold_s)
    /// (r ≥ 0.35 at 40 Hz and 0.5 s), at both ends of the window. Windows predicted with the gate
    /// open always count (the wheel drove the prediction). False = every window counts (the
    /// 2026-11-14 gate).
    pub slip_gate_settled_check: bool,
    /// Per-beam floor rejection ([`crate::floor`], 2026-11-15-floor-mask): before matching, the
    /// returns on the scan's floor line (prior from the mounted lidar's measured line and the
    /// accelerometer, [`Localizer::add_accel`]; refined by a per-scan fit) are dropped. None = off
    /// (default): the scans are used as given.
    pub floor_reject: Option<crate::floor::FloorRejectOptions>,
}

/// Wheel-slip gate (real car, results 2026-11-14-real-car-config). While the gate is closed
/// the extrapolators use the pose-derived velocity (gyro + scans) instead of the wheel speed.
/// It closes when
/// - the acceleration the wheel speed implies exceeds the tires' friction limit:
///   hypot(dv_wheel/dt over `window_s`, v_wheel × gyro yaw rate) > `max_accel` (μ·g of the tire
///   set: a wheel that speeds up or slows down faster than the tires can push the car spins or
///   locks, and a turn tighter than friction allows at the wheel speed is a slide), or
/// - the wheel velocity (wheel speed along the heading) differs from the scan-matched velocity
///   of the tracking frame over the last `window_s` by more than `max_speed_error`,
///
/// and it stays closed for `hold_s` after the last trigger. While it is closed the scan-matched
/// velocity no longer depends on the wheel speed, so the comparison that reopens it is fair.
/// A scale window (`odom_scale_from_map`) that overlaps a closed gate is discarded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlipGateOptions {
    /// m/s.
    pub max_speed_error: f64,
    /// m/s².
    pub max_accel: f64,
    /// s.
    pub hold_s: f64,
    /// s; the scan-matched velocity and the wheel acceleration are taken over this window.
    pub window_s: f64,
}

/// One evaluation of a wheel-slip gate criterion (diagnostics: [`Localizer::enable_gate_trace`];
/// recording it changes nothing else).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateEval {
    pub time: f64,
    /// false: friction-limit check (per odometry sample); true: speed check (per matched scan).
    pub speed_check: bool,
    pub triggered: bool,
    /// Gate state before and after this evaluation.
    pub open_before: bool,
    pub open_after: bool,
    /// Friction check: wheel speed, wheel acceleration over the window, wheel speed × gyro yaw
    /// rate. Speed check: mean wheel speed over the window, scan-matched velocity (forward,
    /// left) of the tracking frame over the window.
    pub a: f64,
    pub b: f64,
    pub c: f64,
    /// Speed check: the frozen map observed the along-track direction at the previous scan, and
    /// the distance since it last did [m] (as `LocalizationResult::unobserved_along_m`).
    pub along_observed: bool,
    pub unobserved_along_m: f64,
    /// Along-track information of the previous scan over the translation prior's (1 = the
    /// `along_observed` threshold).
    pub along_info_ratio: f64,
    /// Speed check: whether the comparison counted (`slip_gate_settled_check`; always true for
    /// the friction check and without the option).
    pub counted: bool,
}

/// Counters of the wheel-slip gate.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SlipGateStats {
    /// Odometry samples seen by the gate, and those with the gate closed.
    pub samples: usize,
    pub closed_samples: usize,
    /// Triggers per criterion (odometry samples / scans that triggered).
    pub accel_triggers: usize,
    pub speed_triggers: usize,
    /// Open → closed transitions.
    pub closures: usize,
}

/// Lost detection and ambiguity-checked global relocalization (phase 5; constants in
/// docs/slam/PARAMS.md).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelocalizationOptions {
    /// Lost when the frozen-map score stays below this for `lost_scans` scans.
    pub lost_score: f32,
    pub lost_scans: usize,
    /// Accept a global match only above this score...
    pub min_score: f32,
    /// ...and only if it beats the best distinct alternative by this margin.
    pub ambiguity_margin: f32,
    /// What counts as a distinct alternative.
    pub min_separation_m: f64,
    pub min_separation_rad: f64,
    /// Scans between attempts while lost.
    pub retry_scans: usize,
    /// A search result close to the current estimate (within the confirm distance/angle) is
    /// applied as a correction instead of only confirming the estimate (RESULTS §8.8).
    pub apply_close: bool,
    /// Two-step check (2026-11-15-reloc-lookalike): a held far candidate can be verified only by
    /// the next search. A search that is not accepted (low score, ambiguous) drops it, as an
    /// accepted one elsewhere already replaces it. False = the candidate waits for the next
    /// accepted search however late it comes (a candidate held 27 s, two laps, was verified by
    /// the same along-track look-alike on a later lap in Isaac).
    pub hold_next_search_only: bool,
    /// Two-step check (2026-11-15-reloc-lookalike): a held far candidate expires when its lost
    /// episode ends, i.e. after `lost_scans` consecutive scans scoring at least `lost_score` (the
    /// lost alarm's own criterion, mirrored). False = it survives recovered tracking.
    pub hold_lost_episode_only: bool,
    /// Two-step check while the wheels slip (2026-11-16-donut-reloc): when the held candidate
    /// carried forward by the front end's motion disagrees with the next search, it is checked
    /// once more with a motion that does not come from the front end, if the front end was lost
    /// (every scan below `lost_score`) and the wheel-slip gate closed at every scan from the first
    /// search's scan to the second's:
    /// - the heading change of the two results must be the gyro's (within the confirm angle);
    /// - their distance at most the wheel distance plus the confirm distance (spinning wheels turn
    ///   at least as far as the car moves);
    /// - a match of the second search's scan against the first's, within that reach and the gyro
    ///   heading ± the confirm angle, must give their relative pose (confirm distance and angle):
    ///   the motion measured by the two scans, not by the map (look-alikes) or the front end.
    ///
    /// The restart then carries the velocity the two results measured (`carry_velocity`). In the
    /// real high-grip donuts the failing front end's motion over the 0.25 s between two searches
    /// was 0.5-1.9 m off (mostly backwards) while two right results agreed with the true motion
    /// within 0.1 m, the gyro within 2.4 deg and the scan match within 0.04 m. Measured there: the
    /// right candidates are applied, but the lost time does not drop (the restarted front end
    /// loses the map again within ~0.3 s). Needs the gyro and the wheel odometry; without a slip
    /// gate it never acts. False = only the front end's motion carries.
    pub slip_gyro_verify: bool,
    /// Along-track guard (2026-11-16-reloc-straight): a far search result that differs from the
    /// estimate only along the track (lateral offset within the confirm distance, heading within
    /// the confirm angle) is refused, neither held nor applied (the next search follows as after
    /// a Hold), while the wheel odometry pins the estimate's along-track position ([`AlongPin`]):
    /// since the last scan at which the frozen map observed the along-track direction and the
    /// estimate fitted it (map score ≥ `lost_score`), the slip gate was open at every scan,
    /// tracking did not restart, and the estimate's along-track travel stayed within 3σ of the
    /// wheel's (σ² = position floor² + (odometry scale σ × distance)², the published covariance's
    /// along-track terms; 3σ as the graph's along gate). It refuses only an offset beyond that 3σ.
    /// On a self-similar straight the full-map search can prefer a place a few metres along the
    /// track (Isaac map f's left straight: +2.8 m twice in a row, applied by the two-step check,
    /// with the estimate 0.21 m off and the wheel carrying it since the last corner). Needs a slip
    /// gate (without one the wheel is not monitored and the guard never acts). False = every far
    /// result goes to the two-step check.
    pub along_odom_guard: bool,
    /// Along-track guard for near results (2026-11-16-false-lost): the test of `along_odom_guard`
    /// applied to a search result within the confirm distance and angle of the estimate, which is
    /// otherwise applied at once as a correction (`apply_close`). While the wheel odometry pins the
    /// estimate's along-track position ([`AlongPin`]: slip gate open throughout since the last scan
    /// at which the frozen map observed the along-track direction and the estimate scored at least
    /// `lost_score`, no restart, the estimate's along-track travel within 3σ of the wheel's), a near
    /// result whose along-track offset exceeds that 3σ is refused like a far one: not applied, the
    /// next search follows as after a Hold. A false lost alarm on a self-similar straight (the raw
    /// score at an estimate a few cm or tenths of a degree off falls below `lost_score` on one-cell
    /// walls) starts a search whose best place can lie decimetres along the track: in the synchronous
    /// replays of the 2026-11-16 sensor-realism live bags, 3 of 41 Confirms moved a 0.06-0.08 m
    /// estimate 0.32-0.46 m along the track while pinned with a 0.16-0.24 m bound; no Confirm that
    /// reduced an error was beyond the bound. Independent of `along_odom_guard` (which covers far
    /// results); needs a slip gate. False = every near result is applied (or confirmed).
    pub along_guard_near: bool,
    /// Wheel slip in the along-track pin's bound (2026-11-16-guard-slip; used by
    /// `along_odom_guard` and `along_guard_near`): the pin's along-track 1σ becomes
    /// hypot(position floor, scale σ × distance, c × J), with J [m²/s²] the range (max − min) of
    /// w²/2 since the pin (w the scale-corrected wheel speed averaged over the slip gate's
    /// window) and c this coefficient [s²/m]: the wheel's longitudinal slip ratio per m/s² of
    /// acceleration, a property of the tire set. A tire makes its force by slipping, so while the
    /// car accelerates the wheel turns faster than the car moves by about c·v·a, and slower while
    /// it brakes: over one acceleration or braking phase its distance error is about
    /// c·∫v·a dt = c·Δ(v²/2), which the scale term (proportional to distance) does not cover, as it
    /// comes from launches and corner exits, not from distance. The range of w²/2 equals
    /// ∫|v·a| dt over one phase without adding up the wheel-speed noise over time (the Isaac
    /// wheel's noise alone adds ~10 m²/s² per second to the integral at constant speed). Measured
    /// on the real car (sysid wheel speed against the GLIM truth at gate-open samples, 0.1 s
    /// windows, least squares of v·(c_drive·a⁺ + c_brake·a⁻)): normal tires 0.0088 / 0.0107,
    /// taped 0.0277 / 0.0168, slick 0.0031 / 0.0095 (drive / brake); the tire set's value is the
    /// larger of its pair. There the normal-tire wheel ran up to 0.40 m ahead of the car within
    /// 2-12 m with the gate open: beyond the bound without this term in 6-12 % of the windows of
    /// 2-10 m, with it in at most 1.4 %. Needs a slip gate (the pin does). 0 = off (default): the
    /// bound without wheel slip.
    pub along_slip_coef: f64,
}

impl Default for RelocalizationOptions {
    /// Constants and their derivation: docs/slam/PARAMS.md.
    fn default() -> Self {
        Self {
            lost_score: 0.25,
            lost_scans: 10,
            min_score: 0.6,
            ambiguity_margin: 0.05,
            min_separation_m: 1.0,
            min_separation_rad: 30f64.to_radians(),
            retry_scans: 40,
            apply_close: true,
            hold_next_search_only: false,
            hold_lost_episode_only: false,
            slip_gyro_verify: false,
            along_odom_guard: false,
            along_guard_near: false,
            along_slip_coef: 0.0,
        }
    }
}

/// The wheel odometry's hold on the estimate's along-track position (`along_odom_guard`; recorded
/// for diagnostics with the option off too): the last scan at which the frozen map observed the
/// along-track direction while the estimate scored at least `lost_score` there, and what happened
/// since. Cleared at a restart of tracking and at a scan with the slip gate closed, until the next
/// such scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlongPin {
    /// Scan index and time of the pinning scan.
    pub scan: usize,
    pub time: f64,
    /// Path length of the estimate since then [m].
    pub dist_m: f64,
    /// Signed along-track travel of the estimate (mid-heading projection of each step, as the
    /// odometry scale estimate) and signed forward wheel distance (scale-corrected) since then [m].
    pub along_m: f64,
    pub wheel_m: f64,
    /// The range of the wheel's w²/2 since then, w its speed averaged over the slip gate's window
    /// [m²/s²] (`RelocalizationOptions::along_slip_coef`; recorded with the option off too).
    pub slip_j: f64,
    /// The estimate's map-frame along-track distance and the wheel distance at the pin, the
    /// extremes of the wheel's w²/2 since, and the last pose.
    map_along0: f64,
    wheel0: f64,
    slip_e: (f64, f64),
    last: Pose2,
}

/// The along-track guard's check of one far search result (`along_odom_guard`; recorded with the
/// option off too).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlongCheck {
    /// Result minus estimate in the estimate's frame: along the heading, lateral [m], heading [rad].
    pub along_m: f64,
    pub lateral_m: f64,
    pub dtheta: f64,
    /// The pin held at the search scan (and a slip gate is configured), the estimate's travel minus
    /// the wheel's since the pin [m], and 3σ of the pin's along-track uncertainty [m].
    pub pinned: bool,
    pub travel_err_m: f64,
    pub bound_m: f64,
    /// Refused: pinned, travel within the bound, lateral and heading within the confirm distance
    /// and angle, along-track offset beyond the bound.
    pub refuse: bool,
}

/// State of the localizer at a relocalization search's scan, for the slip-time check of the
/// two-step confirmation (`RelocalizationOptions::slip_gyro_verify`) and for diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchAux {
    /// Index of the scan (matched scans counted from the start), and its time.
    pub scan: usize,
    pub time: f64,
    /// Gyro yaw integral at the scan time (zero-order hold; None without gyro data or when the
    /// gyro is not in use).
    pub gyro_yaw: Option<f64>,
    /// Wheel distance travelled (sum of |forward increments|, scale-corrected) at the last
    /// odometry sample (None without odometry).
    pub wheel_m: Option<f64>,
    /// Last scan scoring at least `lost_score`, and last scan with the slip gate open, up to and
    /// including this one.
    pub last_good_scan: Option<usize>,
    pub last_gate_open_scan: Option<usize>,
    /// The along-track pin at this scan (`along_odom_guard`) and 1σ of its along-track uncertainty
    /// [m] (NaN without a pin).
    pub pin: Option<AlongPin>,
    pub pin_sigma_m: f64,
    /// Diagnostics at this scan: along-track information ratio at the estimate, distance since the
    /// map last observed the along-track direction [m], consecutive scans below `lost_score`, slip
    /// gate open, 1σ along-track of the published covariance [m].
    pub info_ratio: f64,
    pub unobserved_along_m: f64,
    pub lost_scans: usize,
    pub gate_open: bool,
    pub cov_along_sigma_m: f64,
}

/// Diagnostic record of one [`Localizer`] relocalization decision (recording changes nothing).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecideTrace {
    /// Local pose of the search's scan and the state at it.
    pub local: Pose2,
    pub aux: Option<SearchAux>,
    /// Held candidate before the decision (found map pose, local pose, its state) and the
    /// front end's carry of it to this scan.
    pub candidate: Option<(Pose2, Pose2, Option<SearchAux>)>,
    pub predicted: Option<Pose2>,
    /// Slip-time check: heading difference to the gyro's carry [rad], distance between the two
    /// results [m], the allowed distance [m], front end lost / gate closed throughout, verdict.
    pub slip: Option<SlipCheck>,
    pub decision: Decision,
    /// The Apply came from the slip-time check.
    pub slip_applied: bool,
    /// The along-track guard's check of a far result (of a near one too with `along_guard_near`;
    /// None for a Confirm otherwise), and the search scan's along-track information ratio at the
    /// result (synchronous searches only).
    pub along: Option<AlongCheck>,
    pub found_info_ratio: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlipCheck {
    pub heading_err: f64,
    pub dist_m: f64,
    pub reach_m: f64,
    pub lost_through: bool,
    pub slip_through: bool,
    /// The scan-to-scan relative pose's distance [m] and angle [rad] from
    /// the two results' relative pose, and its match score (NaN when not run).
    pub scan_dist_m: f64,
    pub scan_angle: f64,
    pub scan_score: f32,
    /// The scan-to-scan relative pose itself (second scan in the first's frame).
    pub scan_rel: Option<Pose2>,
    pub ok: bool,
}

impl LocalizerOptions {
    pub fn stack(use_imu: bool, use_odometry: bool) -> Self {
        let mut local = LocalOptions::stack_localization();
        local.use_imu_data = use_imu;
        Self {
            local,
            graph: PoseGraphOptions::stack_localization(),
            use_odometry,
            relocalization: None,
            odom_scale_sigma: 0.017,
            position_floor_sigma: 0.035,
            odom_scale_from_map: true,
            odom_scale_residual_sigma: 0.005,
            along_gate: true,
            odom_speed_only: false,
            slip_gate: None,
            carry_velocity: false,
            ros_map_distance_gate: false,
            slip_gate_settled_check: false,
            floor_reject: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalizationResult {
    pub time: f64,
    /// Tracking-frame pose in the map.
    pub pose: Pose2,
    /// Linear velocity in the map frame [m/s] and yaw rate [rad/s].
    pub velocity: [f64; 2],
    pub yaw_rate: f64,
    pub rtcsm_score: f32,
    pub inserted: bool,
    /// Mean probability of the scan's points on the frozen map at `pose`.
    pub map_score: f32,
    /// Set when this scan triggered an accepted relocalization (the pose jumped).
    pub relocalized: bool,
    /// Pose covariance (x, y, yaw; row-major 3×3) in the map frame.
    pub covariance: [f64; 9],
    /// Distance travelled since the map last observed the along-track direction [m].
    pub unobserved_along_m: f64,
}

/// A relocalization closer than this to the current estimate confirms it (the divergence
/// threshold used in the results: error > 0.5 m).
const CONFIRM_DISTANCE_M: f64 = 0.5;
const CONFIRM_ANGLE_RAD: f64 = 0.1745; // 10°
/// The along-track validation gate's width in standard deviations (the pose graph's along gate
/// on frozen-map constraints, RESULTS §8.12), also used by `along_odom_guard`.
const ALONG_GATE_SIGMAS: f64 = 3.0;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RelocStats {
    /// Accepted searches that agreed with the current estimate (false alarms, ignored).
    pub confirmed: usize,
    /// Accepted searches that did not beat the current estimate by the ambiguity margin.
    pub kept: usize,
    /// Far matches waiting for a second search, and those a second search confirmed.
    pub held: usize,
    pub verified: usize,
    /// Of `verified`, those verified by the slip-time check (`slip_gyro_verify`).
    pub verified_slip: usize,
    /// Results refused by the along-track guard (`along_odom_guard`, `along_guard_near`), and of
    /// them the near ones (`along_guard_near`).
    pub refused: usize,
    pub refused_near: usize,
    pub attempts: usize,
    pub accepted: usize,
    pub rejected_ambiguous: usize,
    pub rejected_score: usize,
    pub last_ms: f64,
    pub total_ms: f64,
}

/// The pose graph on its own thread (as Cartographer's background optimization): the front
/// end sends matched scans and reads the latest local→global transform.
struct GraphWorker {
    tx: std::sync::mpsc::Sender<GraphMsg>,
    ltg: std::sync::Arc<std::sync::Mutex<(Pose2, u64)>>,
    stats: std::sync::Arc<std::sync::Mutex<crate::graph::pose_graph::GraphStats>>,
}

enum GraphMsg {
    /// New trajectory whose local frame origin is at this map pose, from `time`, with its
    /// generation (incremented at every restart of tracking).
    Start(Pose2, f64, u64),
    /// A node of the trajectory of that generation, with its along-track gate.
    Node(Box<crate::local::MatchingResult>, u64, Option<f64>),
}

impl GraphWorker {
    fn spawn(frozen: std::sync::Arc<Vec<(Pose2, Submap2D)>>, o: PoseGraphOptions) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<GraphMsg>();
        // The shared transform carries the generation it belongs to: nodes of an old
        // trajectory still queued when tracking restarts must not overwrite the new origin
        // (that published old-transform ∘ new-local-pose for up to ~0.3 s: RESULTS §8.10).
        let ltg = std::sync::Arc::new(std::sync::Mutex::new((Pose2::IDENTITY, 0u64)));
        let stats = std::sync::Arc::new(std::sync::Mutex::new(Default::default()));
        let (l, st) = (ltg.clone(), stats.clone());
        std::thread::spawn(move || {
            let mut graph: Option<(PoseGraph, usize, u64)> = None;
            for m in rx {
                match m {
                    GraphMsg::Start(init, time, gen) => {
                        let (mut g, t) = Localizer::make_graph(&frozen, o);
                        g.set_initial_pose(t, init, time);
                        let mut cur = l.lock().unwrap();
                        if cur.1 == gen {
                            cur.0 = g.local_to_global(t);
                        }
                        drop(cur);
                        graph = Some((g, t, gen));
                    }
                    GraphMsg::Node(r, gen, gate) => {
                        let Some((g, t, ggen)) = graph.as_mut() else {
                            continue;
                        };
                        if *ggen != gen {
                            continue;
                        }
                        g.set_next_node_gate(gate);
                        g.add_node(*t, &r);
                        let mut cur = l.lock().unwrap();
                        if cur.1 == gen {
                            cur.0 = g.local_to_global(*t);
                        }
                        drop(cur);
                        *st.lock().unwrap() = g.stats;
                    }
                }
            }
        });
        Self { tx, ltg, stats }
    }
}

pub struct Localizer {
    pub options: LocalizerOptions,
    /// With `threaded_graph`, the pose graph runs on a worker thread.
    worker: Option<GraphWorker>,
    frozen: std::sync::Arc<Vec<(Pose2, Submap2D)>>,
    sensor_to_tracking: Pose2,
    local: LocalTrajectoryBuilder,
    pub graph: PoseGraph,
    trajectory: usize,
    initial: Option<Pose2>,
    /// Time the initial pose refers to when it is a relocalization correction (the pose of an
    /// earlier scan): it is carried to the first scan of the new trajectory by the odometry
    /// in between. None for an external initial pose (given at standstill).
    initial_time: Option<f64>,
    /// Recent (corrected) odometry, for that carry.
    odo_hist: std::collections::VecDeque<(f64, Pose2)>,
    /// Last re-anchoring after a correction: (correction time, first scan time, carried
    /// distance m, latest odometry time), for logging.
    pub last_reanchor: Option<(f64, f64, f64, f64)>,
    /// Diagnostic switch (A/B of RESULTS §8.10): seed a restarted output extrapolator with the
    /// odometry that already arrived. Default on.
    pub seed_output_odometry: bool,
    /// Diagnostic (RESULTS §8.11): keep the current estimate when it scores as well as the
    /// search result. Measured worse; off.
    pub keep_check: bool,
    ltg_wait_max_ms: std::cell::Cell<f64>,
    /// Along-track 1σ of the last published covariance, for the graph's validation gate.
    gate_sigma: Option<f64>,
    /// The trajectory restarted from a relocalization and the map has not observed the
    /// along-track direction since.
    young: bool,
    /// Distance driven since that restart (the trajectory stays young for at least one
    /// scale window, `scale_window_m`, ≈ 12 m).
    young_dist: f64,
    young_last: Option<Pose2>,
    /// Output-only ramp after a correction (A/B, RESULTS §8.13): published pose offset, start,
    /// duration; and the measured scan period.
    pub output_ramp: bool,
    ramp: Option<([f64; 3], f64, f64)>,
    scan_period: f64,
    last_scan_time: Option<f64>,
    initialised: bool,
    last: Option<(f64, Pose2)>,
    lost_count: usize,
    /// Consecutive scans scoring at least the lost score (`hold_lost_episode_only`).
    good_count: usize,
    /// Diagnostic (2026-11-15-reloc-lookalike A/B): with `hold_lost_episode_only`, expire the held
    /// candidate after this many good scans instead of `lost_scans` (None: `lost_scans`).
    pub hold_episode_scans_override: Option<usize>,
    /// Diagnostic (2026-11-16-false-lost A/B): a scan whose raw map score is below `lost_score`
    /// is not counted towards the lost alarm when its score after the relocalization's refinement
    /// of the estimate is at least `lost_score` and (mode 1) the along-track pin holds
    /// ([`Self::pin_holds`]) or (mode 2) always. 0 = off. Scans it spared: `lost_spared`.
    pub lost_refined_mode: u8,
    pub lost_spared: usize,
    since_attempt: usize,
    matchers:
        Option<std::sync::Arc<Vec<crate::scan_matching::fast_csm::FastCorrelativeScanMatcher>>>,
    /// With `async_relocalization`, a lost scan's cloud waits here for the caller's worker.
    pending_request: Option<Vec<[f32; 2]>>,
    request_in_flight: bool,
    /// Last relocalization decision and the offset of the search result from the pose at the
    /// request (m, rad), for logging.
    pub last_reloc_decision: Option<(Decision, f64, f64)>,
    /// Map and local pose the localizer reported for the scan of the request in flight
    /// (None: global initialization).
    request_pose: Option<(Pose2, Pose2)>,
    /// The in-flight search was requested before tracking restarted (external initial pose):
    /// its local pose belongs to a trajectory that no longer exists.
    request_stale: bool,
    /// A far relocalization waiting for an independent second search to agree:
    /// (found map pose, local pose of that scan).
    candidate: Option<(Pose2, Pose2)>,
    /// State at the held candidate's scan (set with every Hold; read only while `candidate` is
    /// set) and at the scan of the request in flight (async).
    candidate_aux: Option<SearchAux>,
    request_aux: Option<SearchAux>,
    /// Matched scans so far, the last one scoring at least `lost_score`, and the last one with the
    /// slip gate open (`slip_gyro_verify`).
    scan_index: usize,
    last_good_scan: Option<usize>,
    last_gate_open_scan: Option<usize>,
    /// Wheel distance travelled: sum of |forward odometry increments| after the scale correction.
    odo_abs_dist: f64,
    /// Signed forward wheel distance (scale-corrected) and the last forward wheel speed (for the
    /// along-track pin), the pin itself (`along_odom_guard`), and 1σ along-track of the last
    /// published covariance (diagnostic).
    odo_fwd_dist: f64,
    odo_fwd_speed: f64,
    /// The wheel's w²/2, w its speed averaged over the slip gate's window (`along_slip_coef`).
    odo_slip_e: f64,
    pin: Option<AlongPin>,
    cov_along_sigma: f64,
    /// Consecutive pairs of searches the slip-time check verified (diagnostic variant with
    /// `slip_verify_pairs` > 1).
    slip_chain: usize,
    /// Diagnostic variants of `slip_gyro_verify` (2026-11-16-donut-reloc A/B): skip the gate
    /// condition; require this many consecutive verified pairs (default 1: the pair itself).
    pub slip_verify_any_gate: bool,
    pub slip_verify_pairs: usize,
    /// Slip gate (2026-11-29-i104-loc-compare): the wheel-vs-scan speed check counts a window
    /// only where the scans observe the along-track direction (the `slip_gate_settled_check`
    /// information test, here also while the gate is open). On a straight the scans do not see,
    /// the scan-matched velocity is the prediction plus drift and must not overrule the wheel:
    /// on the Isaac I104 duct track it read 0.5-0.8 m/s above the truth at braking onsets, closed
    /// the gate and the front end then ran on that velocity. The friction-limit check is
    /// unchanged. The value is the along-track information ratio both ends of the window must
    /// reach (the settled check uses 1/(e^(6·scan_period/hold)−1) ≈ 0.35). Default 0 = off:
    /// bit-identical to the behaviour before.
    pub gate_speed_min_info: f64,
    /// Body velocity (forward, left) measured by the two results of a slip-time Apply, for the
    /// restart (`carry_velocity`): the failing front end's own velocity is what ran away. The
    /// diagnostic `slip_verify_front_end_velocity` carries the front end's velocity instead.
    slip_velocity: Option<[f64; 2]>,
    pub slip_verify_front_end_velocity: bool,
    /// Diagnostics (2026-11-16-donut-reloc A/B) of a slip-time Apply's restart: search again
    /// `retry_scans - lost_scans` scans later as after a Hold (the front end is known to fail);
    /// carry the correction to the new trajectory's first scan with the gyro's heading change
    /// and the measured velocity instead of the wheel odometry (`anchor_slip`: correction time,
    /// gyro yaw there, body velocity).
    pub slip_verify_fast_retry: bool,
    pub slip_verify_gyro_anchor: bool,
    anchor_slip: Option<(f64, f64, [f64; 2])>,
    /// Diagnostic (2026-11-16-donut-reloc A/B): the slip-time check without its scan-to-scan
    /// match (gyro heading and wheel-distance bound only; much weaker against look-alikes).
    /// The clouds of the held candidate, of the current search and of the request in flight
    /// (async) for that match.
    pub slip_verify_disc_only: bool,
    /// Diagnostic: run and record the slip-time check (`last_decide`) but never apply it
    /// (the decisions stay those of the option off).
    pub slip_verify_dry_run: bool,
    candidate_cloud: Option<Vec<[f32; 2]>>,
    search_cloud: Option<Vec<[f32; 2]>>,
    request_cloud: Option<Vec<[f32; 2]>>,
    /// Diagnostic: the last relocalization decision in detail (None after a search that was not
    /// accepted).
    pub last_decide: Option<DecideTrace>,
    pub async_relocalization: bool,
    /// Output extrapolator (as cartographer_ros keeps one per trajectory for `/tracked_pose`):
    /// fed with matched local poses and the same IMU/odometry, queried at any time.
    out_ext: Option<crate::extrapolator::PoseExtrapolator>,
    pub reloc_stats: RelocStats,
    unobserved_along: f64,
    last_cov_pose: Option<Pose2>,
    /// The frozen map observed the along-track direction at the last scan.
    along_observed: bool,
    /// That along-track information over the translation prior's, r (last scan; settled check).
    along_info_ratio: f64,
    /// Odometry scale estimation: raw odometry chain, corrected chain, raw distance travelled,
    /// map along-track distance travelled (signed, across corrections), the last scan pose
    /// used for it, the window anchor (raw, map) at the last observed instant, and the sums
    /// over completed windows.
    odo_raw_last: Option<Pose2>,
    odo_corr: Pose2,
    odo_raw_dist: f64,
    map_along_dist: f64,
    scale_last_pose: Option<Pose2>,
    scale_anchor: Option<(f64, f64)>,
    scale_sums: (f64, f64),
    /// Time of the last odometry sample (for the wheel speed).
    odo_last_time: Option<f64>,
    /// Odometry timeout [s] (0 = off; `set_odometry_timeout`).
    odom_timeout: f64,
    /// Gyro yaw integrated with a zero-order hold up to the last sample (`odom_speed_only`
    /// and the gate's yaw rate), and its value at the last odometry sample.
    gyro_last: Option<ImuSample>,
    gyro_yaw: f64,
    odo_gyro_yaw: Option<f64>,
    /// Wheel-slip gate: state, closed until this time, wheel speed history (time, forward
    /// speed after the scale correction), matched local poses of recent scans, counters.
    gate_open: bool,
    gate_closed_until: f64,
    wheel_hist: std::collections::VecDeque<(f64, f64)>,
    /// (time, matched local pose, gate open when it was predicted, along-track information ratio
    /// of the scan before it).
    pose_hist: std::collections::VecDeque<(f64, Pose2, bool, f64)>,
    pub gate_stats: SlipGateStats,
    /// Diagnostic: the last relocalization search (synchronous and asynchronous) and, for a
    /// synchronous one, the estimate it was run from.
    pub last_search: Option<RelocOutcome>,
    pub last_search_estimate: Option<Pose2>,
    /// Diagnostic: with `record_search_cloud`, the cloud of the last synchronous search (recording
    /// changes nothing else).
    pub record_search_cloud: bool,
    pub last_search_cloud: Option<Vec<[f32; 2]>>,
    /// Diagnostic: with `record_scan_cloud`, the matching cloud (tracking frame) of the last
    /// matched scan, the one its map score was taken with (recording changes nothing else).
    pub record_scan_cloud: bool,
    pub last_scan_cloud: Option<Vec<[f32; 2]>>,
    /// Diagnostic: every slip-gate evaluation since [`Self::enable_gate_trace`] (None: off).
    pub gate_trace: Option<Vec<GateEval>>,
    /// Per-beam floor rejection (`LocalizerOptions::floor_reject`); None = off.
    pub floor: Option<crate::floor::FloorRejector>,
}

impl Localizer {
    pub fn new(map: FrozenMap, mut options: LocalizerOptions, sensor_to_tracking: Pose2) -> Self {
        // A map from a ROS map yaml (`FrozenMap::from_grid`) is one submap at the map origin:
        // the constraint-distance gate would measure from (0, 0) (`ros_map_distance_gate`).
        if map.source != "pbstream" && !options.ros_map_distance_gate {
            options.graph.frozen_distance_gate = false;
        }
        let (graph, trajectory) = Self::make_graph(&map.submaps, options.graph);
        Self {
            local: LocalTrajectoryBuilder::new(options.local, sensor_to_tracking),
            options,
            worker: None,
            frozen: std::sync::Arc::new(map.submaps),
            sensor_to_tracking,
            graph,
            trajectory,
            initial: None,
            initial_time: None,
            odo_hist: Default::default(),
            last_reanchor: None,
            seed_output_odometry: true,
            keep_check: false,
            ltg_wait_max_ms: std::cell::Cell::new(0.0),
            gate_sigma: None,
            young: false,
            young_dist: 0.0,
            young_last: None,
            output_ramp: false,
            ramp: None,
            scan_period: 0.025,
            last_scan_time: None,
            initialised: false,
            last: None,
            lost_count: 0,
            good_count: 0,
            hold_episode_scans_override: None,
            lost_refined_mode: 0,
            lost_spared: 0,
            since_attempt: usize::MAX / 2,
            matchers: None,
            pending_request: None,
            request_in_flight: false,
            last_reloc_decision: None,
            request_pose: None,
            request_stale: false,
            candidate: None,
            candidate_aux: None,
            request_aux: None,
            scan_index: 0,
            last_good_scan: None,
            last_gate_open_scan: None,
            odo_abs_dist: 0.0,
            odo_fwd_dist: 0.0,
            odo_fwd_speed: 0.0,
            odo_slip_e: 0.0,
            pin: None,
            cov_along_sigma: f64::NAN,
            slip_chain: 0,
            slip_verify_any_gate: false,
            slip_verify_pairs: 1,
            gate_speed_min_info: 0.0,
            slip_velocity: None,
            slip_verify_front_end_velocity: false,
            slip_verify_fast_retry: false,
            slip_verify_gyro_anchor: false,
            anchor_slip: None,
            slip_verify_disc_only: false,
            slip_verify_dry_run: false,
            candidate_cloud: None,
            search_cloud: None,
            request_cloud: None,
            last_decide: None,
            async_relocalization: false,
            out_ext: None,
            reloc_stats: RelocStats::default(),
            unobserved_along: 0.0,
            last_cov_pose: None,
            along_observed: false,
            along_info_ratio: 0.0,
            odo_raw_last: None,
            odo_corr: Pose2::IDENTITY,
            odo_raw_dist: 0.0,
            map_along_dist: 0.0,
            scale_last_pose: None,
            scale_anchor: None,
            scale_sums: (0.0, 0.0),
            odo_last_time: None,
            odom_timeout: 0.0,
            gyro_last: None,
            gyro_yaw: 0.0,
            odo_gyro_yaw: None,
            gate_open: true,
            gate_closed_until: f64::NEG_INFINITY,
            wheel_hist: Default::default(),
            pose_hist: Default::default(),
            gate_stats: SlipGateStats::default(),
            last_search: None,
            last_search_estimate: None,
            record_search_cloud: false,
            last_search_cloud: None,
            record_scan_cloud: false,
            last_scan_cloud: None,
            gate_trace: None,
            floor: options.floor_reject.map(crate::floor::FloorRejector::new),
        }
    }

    /// Diagnostic: record every slip-gate evaluation in [`Self::gate_trace`].
    pub fn enable_gate_trace(&mut self) {
        self.gate_trace.get_or_insert_with(Vec::new);
    }

    /// Pose covariance at map pose `pose` from the scan's information on the frozen map
    /// (RESULTS §4.3): Σ_match = s²·(N·I)⁻¹ with s² the per-point residual variance; the
    /// along-track variance grows by (σ_scale·d)² where d is the distance since the map last
    /// observed the along-track direction (information along the motion > the translation
    /// prior's, weight²) — only such an observation resets it.
    pub fn covariance(&mut self, pose: &Pose2, cloud: &[[f32; 2]]) -> [f64; 9] {
        let step = self
            .last_cov_pose
            .map_or(0.0, |p| (pose.x - p.x).hypot(pose.y - p.y));
        self.last_cov_pose = Some(*pose);
        // Best frozen submap containing the pose.
        let mut best: Option<(f32, crate::scan_matching::nonlinear::ScanInformation, f64)> = None;
        // Submaps whose grid contains the pose; if none does (the car close to the edge of a
        // cropped map image), all of them: the scan points are what is evaluated.
        let inside = |g: &Pose2, s: &Submap2D| {
            let to_local = g.compose(&s.local_pose().inverse()).inverse().compose(pose);
            let l = s.grid.limits();
            l.contains(l.cell_index([to_local.x as f32, to_local.y as f32]))
        };
        let any_inside = self.frozen.iter().any(|(g, s)| inside(g, s));
        for (g, s) in self.frozen.iter() {
            let local_to_map = g.compose(&s.local_pose().inverse());
            let to_local = local_to_map.inverse().compose(pose);
            let l = s.grid.limits();
            if any_inside && !inside(g, s) {
                continue;
            }
            let sc: f32 = cloud
                .iter()
                .map(|p| s.grid.probability(l.cell_index(to_local.apply_f32(*p))))
                .sum::<f32>()
                / cloud.len().max(1) as f32;
            if best.as_ref().is_none_or(|b| sc > b.0) {
                let info =
                    crate::scan_matching::nonlinear::scan_information(cloud, &s.grid, &to_local);
                best = Some((sc, info, local_to_map.theta));
            }
        }
        let big = 1e4; // m², "unknown"
        let Some((_, info, rot)) = best else {
            return [big, 0.0, 0.0, 0.0, big, 0.0, 0.0, 0.0, 1e2];
        };
        // Information in the map frame (rotate the xy block).
        let (s, c) = rot.sin_cos();
        let i = &info.information;
        let r = [[c, -s], [s, c]];
        let mut ixy = [[0.0; 2]; 2];
        for a in 0..2 {
            for b in 0..2 {
                for k in 0..2 {
                    for m in 0..2 {
                        ixy[a][b] += r[a][k] * i[k][m] * r[b][m];
                    }
                }
            }
        }
        let (hs, hc) = pose.theta.sin_cos();
        let u = [hc, hs];
        let along_info = u[0] * (ixy[0][0] * u[0] + ixy[0][1] * u[1])
            + u[1] * (ixy[1][0] * u[0] + ixy[1][1] * u[1]);
        let prior = self.options.local.nonlinear.translation_weight.powi(2);
        self.along_observed = along_info > prior;
        self.along_info_ratio = along_info / prior;
        if along_info > prior {
            self.unobserved_along = 0.0;
        } else {
            self.unobserved_along += step;
        }
        let n = info.n.max(1) as f64;
        let s2 = info.mean_sq_cost.max(1e-12);
        // Σ_match = s² (N·I)⁻¹ (2×2), guarded.
        let det = ixy[0][0] * ixy[1][1] - ixy[0][1] * ixy[1][0];
        let mut cxy = if det > 1e-12 {
            let k = s2 / n / det;
            [
                [k * ixy[1][1], -k * ixy[0][1]],
                [-k * ixy[1][0], k * ixy[0][0]],
            ]
        } else {
            [[big, 0.0], [0.0, big]]
        };
        // Floor, then along-track growth.
        let fl = self.options.position_floor_sigma.powi(2);
        cxy[0][0] += fl;
        cxy[1][1] += fl;
        let ga = (self.effective_scale_sigma() * self.unobserved_along).powi(2);
        for a in 0..2 {
            for b in 0..2 {
                cxy[a][b] += ga * u[a] * u[b];
            }
        }
        let syaw = if i[2][2] > 1e-12 {
            s2 / n / i[2][2]
        } else {
            1e2
        };
        [
            cxy[0][0], cxy[0][1], 0.0, cxy[1][0], cxy[1][1], 0.0, 0.0, 0.0, syaw,
        ]
    }

    /// Mean frozen-map probability of `cloud` (tracking frame) at map pose `pose`, using the
    /// best of the submaps whose grid contains the pose.
    pub fn map_score(&self, pose: &Pose2, cloud: &[[f32; 2]]) -> f32 {
        let mut best = 0.0f32;
        for (g, s) in self.frozen.iter() {
            let to_local = s.local_pose().compose(&g.inverse()).compose(pose);
            let l = s.grid.limits();
            if !l.contains(l.cell_index([to_local.x as f32, to_local.y as f32])) {
                continue;
            }
            let sum: f32 = cloud
                .iter()
                .map(|p| s.grid.probability(l.cell_index(to_local.apply_f32(*p))))
                .sum();
            best = best.max(sum / cloud.len().max(1) as f32);
        }
        best
    }

    /// [`Self::map_score`] after refining `pose` against the frozen map (the relocalization's
    /// refinement, [`RelocContext::refined_score`]): (score, refined pose).
    pub fn refined_map_score(&self, pose: &Pose2, cloud: &[[f32; 2]]) -> Option<(f32, Pose2)> {
        refined_score_on(
            &self.frozen,
            &self.options.graph.constraint.nonlinear,
            pose,
            cloud,
        )
    }

    /// Diagnostic: consecutive scans judged lost so far (the lost alarm's counter).
    pub fn lost_scans(&self) -> usize {
        self.lost_count
    }

    /// Diagnostic: the frozen map observed the along-track direction at the last scan, that
    /// information over the translation prior's, and the distance since it last did [m].
    pub fn along_state(&self) -> (bool, f64, f64) {
        (
            self.along_observed,
            self.along_info_ratio,
            self.unobserved_along,
        )
    }

    /// Shared inputs of a relocalization search (for running it on another thread).
    pub fn relocalization_context(&mut self) -> Option<RelocContext> {
        let o = self.options.relocalization?;
        if self.matchers.is_none() {
            let fo = self.options.graph.constraint.fast_csm;
            self.matchers = Some(std::sync::Arc::new(
                self.frozen
                    .iter()
                    .map(|(_, s)| {
                        crate::scan_matching::fast_csm::FastCorrelativeScanMatcher::new(&s.grid, fo)
                    })
                    .collect(),
            ));
        }
        Some(RelocContext {
            frozen: self.frozen.clone(),
            matchers: self.matchers.clone().unwrap(),
            options: o,
            nonlinear: self.options.graph.constraint.nonlinear,
        })
    }

    /// Full-map search with the ambiguity check, synchronously. Returns the accepted map pose.
    pub fn relocalize(&mut self, cloud: &[[f32; 2]]) -> Option<Pose2> {
        let ctx = self.relocalization_context()?;
        let current = self.last.map(|l| l.1);
        let out = ctx.search_from(cloud, current);
        if let (true, Some(fs), Some(cs), Some(o)) = (
            self.keep_check,
            out.accepted_score,
            out.current_score,
            self.options.relocalization,
        ) {
            if fs - cs < o.ambiguity_margin {
                self.record(&out);
                self.lost_count = 0;
                self.reloc_stats.kept += 1;
                return None;
            }
        }
        self.record(&out);
        out.accepted
    }

    /// Synchronous search from the current estimate `pose`, recorded for diagnostics.
    fn relocalize_from(&mut self, cloud: &[[f32; 2]], pose: Pose2) -> Option<Pose2> {
        self.last_search_estimate = Some(pose);
        self.last_reloc_decision = None;
        self.last_decide = None;
        if self.record_search_cloud {
            self.last_search_cloud = Some(cloud.to_vec());
        }
        self.relocalize(cloud)
    }

    fn record(&mut self, out: &RelocOutcome) {
        self.last_search = Some(*out);
        self.reloc_stats.attempts += 1;
        self.reloc_stats.last_ms = out.ms;
        self.reloc_stats.total_ms += out.ms;
        match out.verdict {
            RelocVerdict::Accepted => self.reloc_stats.accepted += 1,
            RelocVerdict::Ambiguous => self.reloc_stats.rejected_ambiguous += 1,
            RelocVerdict::LowScore => self.reloc_stats.rejected_score += 1,
        }
    }

    /// Async mode: the cloud of a lost scan to search with (taken once per attempt).
    /// The current estimate at the pending request (pass to [`RelocContext::search_from`]).
    pub fn request_estimate(&self) -> Option<Pose2> {
        self.request_pose.map(|p| p.0)
    }

    pub fn take_relocalization_request(&mut self) -> Option<Vec<[f32; 2]>> {
        let r = self.pending_request.take();
        if r.is_some() {
            self.request_in_flight = true;
        }
        r
    }

    /// Async mode: applies a finished search. The search found where the robot was at the
    /// request's scan, so the correction is applied relative to the pose reported for that scan
    /// and carried to the current pose (the robot moved during the search). Taking it against
    /// the graph's current estimate of that scan instead made no measurable difference
    /// (RESULTS §8.9). A search requested before tracking restarted is dropped.
    pub fn apply_relocalization(&mut self, out: &RelocOutcome) -> bool {
        self.request_in_flight = false;
        self.last_reloc_decision = None;
        self.last_decide = None;
        self.record(out);
        let request_aux = self.request_aux.take();
        self.search_cloud = self.request_cloud.take();
        if std::mem::take(&mut self.request_stale) {
            self.request_pose = None;
            return false;
        }
        let Some(found) = out.accepted else {
            if self
                .options
                .relocalization
                .is_some_and(|o| o.hold_next_search_only)
            {
                self.candidate = None;
            }
            return false;
        };
        let (Some((reported, local_at_request)), Some((now_time, now))) =
            (self.request_pose.take(), self.last)
        else {
            // Global initialization (no pose yet): start where the search says.
            self.set_initial_pose(found);
            return true;
        };
        let at_request = reported;
        if let (true, Some(fs), Some(cs), Some(o)) = (
            self.keep_check,
            out.accepted_score,
            out.current_score,
            self.options.relocalization,
        ) {
            if fs - cs < o.ambiguity_margin {
                // The current estimate explains the scan as well as the search result: a
                // false lost alarm or an along-track look-alike. Keep tracking.
                self.lost_count = 0;
                self.candidate = None;
                self.reloc_stats.kept += 1;
                let off = at_request.inverse().compose(&found);
                self.last_reloc_decision = Some((Decision::Keep, off.x.hypot(off.y), off.theta));
                return false;
            }
        }
        let d = self.decide(found, at_request, local_at_request, request_aux);
        let off = at_request.inverse().compose(&found);
        self.last_reloc_decision = Some((d, off.x.hypot(off.y), off.theta));
        match d {
            Decision::Confirm if self.options.relocalization.is_some_and(|o| o.apply_close) => {
                let correction = found.compose(&at_request.inverse());
                self.apply_correction(correction.compose(&now), now_time);
                true
            }
            Decision::Apply => {
                let correction = found.compose(&at_request.inverse());
                self.apply_correction(correction.compose(&now), now_time);
                true
            }
            Decision::Confirm | Decision::Hold | Decision::Keep | Decision::Refuse => false,
        }
    }

    /// Confirm (close to the current estimate), hold (far: wait for a second, independent
    /// search to agree), or apply (a held candidate carried forward by the local motion
    /// agrees with this one).
    fn decide(
        &mut self,
        found: Pose2,
        at_request: Pose2,
        local_at_request: Pose2,
        aux: Option<SearchAux>,
    ) -> Decision {
        let close = |a: &Pose2, b: &Pose2| {
            (a.x - b.x).hypot(a.y - b.y) < CONFIRM_DISTANCE_M
                && crate::geometry::normalize_angle(a.theta - b.theta).abs() < CONFIRM_ANGLE_RAD
        };
        self.slip_velocity = None;
        let mut trace = DecideTrace {
            local: local_at_request,
            aux,
            candidate: None,
            predicted: None,
            slip: None,
            decision: Decision::Hold,
            slip_applied: false,
            along: None,
            found_info_ratio: None,
        };
        let near_guard = self
            .options
            .relocalization
            .is_some_and(|o| o.along_guard_near);
        if close(&found, &at_request) {
            // `along_guard_near`: the far guard's test on a near result (with the option off the
            // trace keeps no check for a Confirm).
            if near_guard {
                let along = self.along_check(&found, &at_request, aux.as_ref());
                trace.along = Some(along);
                if along.refuse {
                    self.reloc_stats.refused_near += 1;
                    return self.refuse(trace);
                }
            }
            self.lost_count = 0;
            self.candidate = None;
            self.slip_chain = 0;
            self.reloc_stats.confirmed += 1;
            trace.decision = Decision::Confirm;
            self.last_decide = Some(trace);
            return Decision::Confirm;
        }
        let along = self.along_check(&found, &at_request, aux.as_ref());
        trace.along = Some(along);
        if along.refuse
            && self
                .options
                .relocalization
                .is_some_and(|o| o.along_odom_guard)
        {
            return self.refuse(trace);
        }
        let mut chain = 0;
        if let Some((c_found, c_local)) = self.candidate.take() {
            let c_aux = self.candidate_aux.take();
            let predicted = c_found.compose(&c_local.between(&local_at_request));
            trace.candidate = Some((c_found, c_local, c_aux));
            trace.predicted = Some(predicted);
            if close(&found, &predicted) {
                self.lost_count = 0;
                self.slip_chain = 0;
                self.reloc_stats.verified += 1;
                trace.decision = Decision::Apply;
                self.last_decide = Some(trace);
                return Decision::Apply;
            }
            if self
                .options
                .relocalization
                .is_some_and(|o| o.slip_gyro_verify)
            {
                if let (Some(a1), Some(a2)) = (c_aux, aux) {
                    let s = self.slip_check(&c_found, &a1, &found, &a2);
                    trace.slip = Some(s);
                    if s.ok && !self.slip_verify_dry_run {
                        chain = self.slip_chain + 1;
                        if chain >= self.slip_verify_pairs.max(1) {
                            self.lost_count = 0;
                            self.slip_chain = 0;
                            self.reloc_stats.verified += 1;
                            self.reloc_stats.verified_slip += 1;
                            if !self.slip_verify_front_end_velocity {
                                self.slip_velocity = slip_body_velocity(&c_found, &a1, &found, &a2);
                            }
                            if self.slip_verify_fast_retry {
                                if let Some(o) = self.options.relocalization {
                                    self.since_attempt = o.retry_scans.saturating_sub(o.lost_scans);
                                }
                            }
                            trace.decision = Decision::Apply;
                            trace.slip_applied = true;
                            self.last_decide = Some(trace);
                            return Decision::Apply;
                        }
                    }
                }
            }
        }
        self.slip_chain = chain;
        // First sighting (or disagreement): remember it and search again soon.
        self.candidate = Some((found, local_at_request));
        self.candidate_aux = aux;
        self.candidate_cloud = self.search_cloud.take();
        self.reloc_stats.held += 1;
        if let Some(o) = self.options.relocalization {
            self.since_attempt = o.retry_scans.saturating_sub(o.lost_scans);
        }
        self.last_decide = Some(trace);
        Decision::Hold
    }

    /// A result refused by the along-track guard (`along_odom_guard`, `along_guard_near`): neither
    /// held nor applied, nor a verification of the held candidate, which needed this search. The
    /// front end is still lost by its score: search again as soon as after a Hold (a close result
    /// there refines the estimate, as without the guard).
    fn refuse(&mut self, mut trace: DecideTrace) -> Decision {
        self.candidate = None;
        self.candidate_aux = None;
        self.candidate_cloud = None;
        self.slip_chain = 0;
        self.reloc_stats.refused += 1;
        if let Some(o) = self.options.relocalization {
            self.since_attempt = o.retry_scans.saturating_sub(o.lost_scans);
        }
        trace.decision = Decision::Refuse;
        self.last_decide = Some(trace);
        Decision::Refuse
    }

    /// Slip-time check of two far search results `c1` (held) and `c2` (`slip_gyro_verify`): the
    /// front end lost and the slip gate closed at every scan from the first search's scan to the
    /// second's; the heading change equal to the gyro's within the confirm angle; the distance
    /// between them at most the wheel distance plus the confirm distance.
    fn slip_check(&self, c1: &Pose2, a1: &SearchAux, c2: &Pose2, a2: &SearchAux) -> SlipCheck {
        let lost_through = a2.scan > a1.scan && a2.last_good_scan.is_none_or(|g| g < a1.scan);
        let slip_through = self.slip_verify_any_gate
            || (self.options.slip_gate.is_some()
                && a2.last_gate_open_scan.is_none_or(|o| o < a1.scan));
        let dist_m = (c2.x - c1.x).hypot(c2.y - c1.y);
        let (heading_err, reach_m) = match (a1.gyro_yaw, a2.gyro_yaw, a1.wheel_m, a2.wheel_m) {
            (Some(g1), Some(g2), Some(w1), Some(w2)) => (
                crate::geometry::normalize_angle(c2.theta - c1.theta - (g2 - g1)),
                (w2 - w1).abs() + CONFIRM_DISTANCE_M,
            ),
            _ => (f64::NAN, f64::NAN),
        };
        let mut ok = lost_through
            && slip_through
            && heading_err.abs() < CONFIRM_ANGLE_RAD
            && dist_m < reach_m;
        let (mut scan_dist_m, mut scan_angle, mut scan_score) = (f64::NAN, f64::NAN, f32::NAN);
        let mut scan_rel = None;
        if ok && !self.slip_verify_disc_only {
            ok = false;
            if let (Some(s1), Some(s2), Some(g1), Some(g2)) = (
                self.candidate_cloud.as_ref(),
                self.search_cloud.as_ref(),
                a1.gyro_yaw,
                a2.gyro_yaw,
            ) {
                if let Some((rel, score)) = scan_to_scan(
                    s1,
                    s2,
                    g2 - g1,
                    reach_m,
                    self.options.local.submaps.resolution,
                ) {
                    let want = c1.between(c2);
                    scan_dist_m = (rel.x - want.x).hypot(rel.y - want.y);
                    scan_angle = crate::geometry::normalize_angle(rel.theta - want.theta);
                    scan_score = score;
                    scan_rel = Some(rel);
                    ok = scan_dist_m < CONFIRM_DISTANCE_M && scan_angle.abs() < CONFIRM_ANGLE_RAD;
                }
            }
        }
        SlipCheck {
            heading_err,
            dist_m,
            reach_m,
            lost_through,
            slip_through,
            scan_dist_m,
            scan_angle,
            scan_score,
            scan_rel,
            ok,
        }
    }

    /// The along-track guard's check of the far result `found` against the estimate `at_request`,
    /// with the state `aux` of the search scan (`along_odom_guard`).
    fn along_check(
        &self,
        found: &Pose2,
        at_request: &Pose2,
        aux: Option<&SearchAux>,
    ) -> AlongCheck {
        let d = at_request.inverse().compose(found);
        let dtheta = crate::geometry::normalize_angle(d.theta);
        let (pinned, travel_err_m, bound_m) = match aux.and_then(|a| a.pin.map(|p| (p, a))) {
            Some((p, a)) => (
                self.options.slip_gate.is_some(),
                p.along_m - p.wheel_m,
                ALONG_GATE_SIGMAS * a.pin_sigma_m,
            ),
            None => (false, f64::NAN, f64::NAN),
        };
        let refuse = pinned
            && travel_err_m.abs() <= bound_m
            && d.y.abs() < CONFIRM_DISTANCE_M
            && dtheta.abs() < CONFIRM_ANGLE_RAD
            && d.x.abs() > bound_m;
        AlongCheck {
            along_m: d.x,
            lateral_m: d.y,
            dtheta,
            pinned,
            travel_err_m,
            bound_m,
            refuse,
        }
    }

    /// 1σ along-track uncertainty of the estimate since the along-track pin `p`: the position floor
    /// at the pin and the odometry scale uncertainty over the distance since (the published
    /// covariance's along-track terms), and with `along_slip_coef` the wheel's slip since.
    fn along_pin_sigma(&self, p: &AlongPin) -> f64 {
        let s = self
            .options
            .position_floor_sigma
            .hypot(self.effective_scale_sigma() * p.dist_m);
        match self
            .options
            .relocalization
            .map_or(0.0, |o| o.along_slip_coef)
        {
            c if c > 0.0 => s.hypot(c * p.slip_j),
            _ => s,
        }
    }

    /// Signed forward wheel distance at `time`, extrapolated from the last odometry sample at its
    /// forward speed.
    fn wheel_at(&self, time: f64) -> f64 {
        // Not past the odometry timeout: a silent wheel does not keep moving.
        let limit = if self.odom_timeout > 0.0 {
            self.odom_timeout
        } else {
            f64::INFINITY
        };
        self.odo_last_time.map_or(0.0, |t| {
            self.odo_fwd_dist + self.odo_fwd_speed * (time - t).min(limit)
        })
    }

    /// Along-track pin bookkeeping at a matched scan (`along_odom_guard`): pinned at a scan where
    /// the map observes the along-track direction and the estimate scores at least `lost_score`;
    /// cleared at a scan with the slip gate closed.
    fn update_pin(&mut self, pose: &Pose2, time: f64, map_score: f32) {
        let Some(o) = self.options.relocalization else {
            return;
        };
        if !self.gate_open {
            self.pin = None;
            return;
        }
        let wheel = self.wheel_at(time);
        if self.along_observed && map_score >= o.lost_score {
            self.pin = Some(AlongPin {
                scan: self.scan_index,
                time,
                dist_m: 0.0,
                along_m: 0.0,
                wheel_m: 0.0,
                slip_j: 0.0,
                map_along0: self.map_along_dist,
                wheel0: wheel,
                slip_e: (self.odo_slip_e, self.odo_slip_e),
                last: *pose,
            });
            return;
        }
        let (map_along, e) = (self.map_along_dist, self.odo_slip_e);
        if let Some(p) = self.pin.as_mut() {
            p.dist_m += (pose.x - p.last.x).hypot(pose.y - p.last.y);
            p.along_m = map_along - p.map_along0;
            p.wheel_m = wheel - p.wheel0;
            p.slip_e = (p.slip_e.0.min(e), p.slip_e.1.max(e));
            p.slip_j = p.slip_e.1 - p.slip_e.0;
            p.last = *pose;
        }
    }

    /// Diagnostic: the along-track pin after the last matched scan and 1σ of its along-track
    /// uncertainty (`along_odom_guard`; None without a pin).
    pub fn along_pin(&self) -> Option<(AlongPin, f64)> {
        self.pin.map(|p| (p, self.along_pin_sigma(&p)))
    }

    /// The along-track pin holds after the last matched scan as `along_odom_guard` requires it: a
    /// slip gate is configured, a pin exists, and the estimate's along-track travel since it is
    /// within 3σ of the wheel's.
    pub fn pin_holds(&self) -> bool {
        self.options.slip_gate.is_some()
            && self.pin.is_some_and(|p| {
                (p.along_m - p.wheel_m).abs() <= ALONG_GATE_SIGMAS * self.along_pin_sigma(&p)
            })
    }

    /// Gyro yaw integral at `time` (zero-order hold past the last sample), when the gyro is in use.
    fn gyro_yaw_at(&self, time: f64) -> Option<f64> {
        if self.options.local.use_imu_data || self.options.odom_speed_only {
            self.gyro_last
                .map(|g| self.gyro_yaw + g.gyro_z * (time - g.time))
        } else {
            None
        }
    }

    /// The state at the current scan for a relocalization search (`SearchAux`).
    fn search_aux(&self, time: f64) -> SearchAux {
        SearchAux {
            scan: self.scan_index,
            time,
            gyro_yaw: self.gyro_yaw_at(time),
            wheel_m: self.odo_last_time.map(|_| self.odo_abs_dist),
            last_good_scan: self.last_good_scan,
            last_gate_open_scan: self.last_gate_open_scan,
            pin: self.pin,
            pin_sigma_m: self.pin.map_or(f64::NAN, |p| self.along_pin_sigma(&p)),
            info_ratio: self.along_info_ratio,
            unobserved_along_m: self.unobserved_along,
            lost_scans: self.lost_count,
            gate_open: self.gate_open,
            cov_along_sigma_m: self.cov_along_sigma,
        }
    }

    /// Runs the pose graph on a worker thread from now on (call before the first scan).
    pub fn use_threaded_graph(&mut self) {
        self.worker = Some(GraphWorker::spawn(self.frozen.clone(), self.options.graph));
    }

    /// Statistics of the pose graph (inline or threaded).
    pub fn graph_stats(&self) -> crate::graph::pose_graph::GraphStats {
        match &self.worker {
            Some(w) => *w.stats.lock().unwrap(),
            None => self.graph.stats,
        }
    }

    fn local_to_global(&self) -> Pose2 {
        match &self.worker {
            Some(w) => {
                let t = std::time::Instant::now();
                let v = w.ltg.lock().unwrap().0;
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if ms > self.ltg_wait_max_ms.get() {
                    self.ltg_wait_max_ms.set(ms);
                }
                v
            }
            None => self.graph.local_to_global(self.trajectory),
        }
    }

    /// Longest wait on the graph worker's transform lock since the last call (ms).
    pub fn take_ltg_wait_max_ms(&self) -> f64 {
        self.ltg_wait_max_ms.replace(0.0)
    }

    fn make_graph(frozen: &[(Pose2, Submap2D)], o: PoseGraphOptions) -> (PoseGraph, usize) {
        let mut g = PoseGraph::new(o);
        g.add_frozen_submaps(frozen.to_vec());
        let t = g.add_trajectory();
        (g, t)
    }

    /// Starts a new trajectory at `map_pose` (tracking frame), as `/initialpose` does.
    pub fn set_initial_pose(&mut self, map_pose: Pose2) {
        if self.request_in_flight {
            self.request_stale = true;
        }
        if self.initialised {
            if self.worker.is_none() {
                let (g, t) = Self::make_graph(&self.frozen, self.options.graph);
                self.graph = g;
                self.trajectory = t;
            }
            self.local = LocalTrajectoryBuilder::new(self.options.local, self.sensor_to_tracking);
            self.local.set_odometry_velocity_enabled(self.gate_open);
            self.local.set_odometry_timeout(self.odom_timeout);
        }
        self.initial = Some(map_pose);
        self.initial_time = None;
        self.initialised = false;
        self.last = None;
        self.out_ext = None;
        self.unobserved_along = 0.0;
        self.last_cov_pose = None;
        self.pose_hist.clear();
        self.pin = None;
    }

    /// Starting velocity of the tracking frame in its own axes (forward, left) [m/s] for a
    /// trajectory that starts while the car moves; call after [`Self::set_initial_pose`]. Without
    /// it the first scans are predicted at standstill (a start at 5.6 m/s is lost, results
    /// 2026-11-14-real-localization-eval).
    pub fn set_initial_velocity(&mut self, v_body: [f64; 2]) {
        self.local.seed_velocity(v_body);
    }

    /// Velocity of the tracking frame in its own axes from the front end's extrapolator.
    fn body_velocity(&self) -> Option<[f64; 2]> {
        let e = self.local.extrapolator.as_ref()?;
        let (_, p) = e.last_pose()?;
        let v = e.linear_velocity();
        let (s, c) = p.theta.sin_cos();
        Some([c * v[0] + s * v[1], -s * v[0] + c * v[1]])
    }

    /// Whether the wheel-slip gate lets the odometry velocity through (true without a gate).
    pub fn slip_gate_open(&self) -> bool {
        self.gate_open
    }

    /// Gate: a criterion fired at `t`.
    fn gate_trigger(&mut self, t: f64, g: SlipGateOptions) {
        self.gate_closed_until = self.gate_closed_until.max(t + g.hold_s);
    }

    /// Gate: opens or closes the odometry velocity of both extrapolators.
    fn gate_update(&mut self, t: f64) {
        let open = t >= self.gate_closed_until;
        if open == self.gate_open {
            return;
        }
        self.gate_open = open;
        self.local.set_odometry_velocity_enabled(open);
        if let Some(e) = self.out_ext.as_mut() {
            e.set_odometry_velocity_enabled(open);
        }
        if !open {
            self.gate_stats.closures += 1;
            // A scale window over wheel slip would bias the map-derived scale.
            self.scale_anchor = None;
        }
    }

    /// Gate, per odometry sample: friction-limit check of the wheel-implied acceleration.
    fn gate_wheel(&mut self, t: f64, v: f64, g: SlipGateOptions) {
        self.wheel_hist.push_back((t, v));
        while self.wheel_hist.front().is_some_and(|(ht, _)| t - ht > 1.0) {
            self.wheel_hist.pop_front();
        }
        self.gate_stats.samples += 1;
        let a_long = match self.wheel_hist.iter().find(|(ht, _)| t - ht <= g.window_s) {
            Some(&(t0, v0)) if t - t0 >= 0.5 * g.window_s => (v - v0) / (t - t0),
            _ => 0.0,
        };
        // The wheel's mean speed over the window, for the along-track pin's slip term
        // (`along_slip_coef`).
        let (sum, n) = self
            .wheel_hist
            .iter()
            .filter(|(ht, _)| t - ht <= g.window_s)
            .fold((0.0, 0usize), |(s, n), &(_, hv)| (s + hv, n + 1));
        let vm = sum / n.max(1) as f64;
        self.odo_slip_e = 0.5 * vm * vm;
        let yaw_rate = self.gyro_last.map_or(0.0, |s| s.gyro_z);
        let open_before = self.gate_open;
        let triggered = a_long.hypot(v * yaw_rate) > g.max_accel;
        if triggered {
            self.gate_stats.accel_triggers += 1;
            self.gate_trigger(t, g);
        }
        self.gate_update(t);
        if !self.gate_open {
            self.gate_stats.closed_samples += 1;
        }
        let (open_after, along_observed, unobserved) =
            (self.gate_open, self.along_observed, self.unobserved_along);
        if let Some(tr) = self.gate_trace.as_mut() {
            tr.push(GateEval {
                time: t,
                speed_check: false,
                triggered,
                open_before,
                open_after,
                a: v,
                b: a_long,
                c: v * yaw_rate,
                along_observed,
                unobserved_along_m: unobserved,
                along_info_ratio: self.along_info_ratio,
                counted: true,
            });
        }
    }

    /// Gate, per matched scan: wheel velocity (mean wheel speed along the heading) against the
    /// scan-matched velocity of the tracking frame over the window (body axes at the mean
    /// heading, so the lateral component is the sideslip the wheel model does not have).
    fn gate_scan(&mut self, t: f64, local: Pose2, g: SlipGateOptions) {
        self.pose_hist
            .push_back((t, local, self.gate_open, self.along_info_ratio));
        while self
            .pose_hist
            .front()
            .is_some_and(|(ht, _, _, _)| t - ht > g.window_s + 1e-6)
        {
            self.pose_hist.pop_front();
        }
        let Some(&(t0, p0, _, ratio0)) = self.pose_hist.front() else {
            return;
        };
        let dt = t - t0;
        if dt < 0.5 * g.window_s {
            return;
        }
        let (mut sum, mut n) = (0.0, 0usize);
        for &(ht, v) in self.wheel_hist.iter() {
            if ht > t0 && ht <= t {
                sum += v;
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        let hm = p0.theta + 0.5 * crate::geometry::normalize_angle(local.theta - p0.theta);
        let (s, c) = hm.sin_cos();
        let (dx, dy) = (local.x - p0.x, local.y - p0.y);
        let vb = [(c * dx + s * dy) / dt, (-s * dx + c * dy) / dt];
        let open_before = self.gate_open;
        // `slip_gate_settled_check`: a window with scans predicted while the gate was closed counts
        // only where the scans settle the closed-state front end within the hold.
        let k_min = 1.0 - (-6.0 * self.scan_period / g.hold_s).exp();
        let r_min = k_min / (1.0 - k_min);
        let counted = (!self.options.slip_gate_settled_check
            || self.pose_hist.iter().all(|h| h.2)
            || (ratio0 >= r_min && self.along_info_ratio >= r_min))
            && (self.gate_speed_min_info <= 0.0
                || (ratio0 >= self.gate_speed_min_info
                    && self.along_info_ratio >= self.gate_speed_min_info));
        let triggered = counted && (sum / n as f64 - vb[0]).hypot(vb[1]) > g.max_speed_error;
        if triggered {
            self.gate_stats.speed_triggers += 1;
            self.gate_trigger(t, g);
        }
        self.gate_update(t);
        let (open_after, along_observed, unobserved) =
            (self.gate_open, self.along_observed, self.unobserved_along);
        if let Some(tr) = self.gate_trace.as_mut() {
            tr.push(GateEval {
                time: t,
                speed_check: true,
                triggered,
                open_before,
                open_after,
                a: sum / n as f64,
                b: vb[0],
                c: vb[1],
                along_observed,
                unobserved_along_m: unobserved,
                along_info_ratio: self.along_info_ratio,
                counted,
            });
        }
    }

    /// A relocalization correction: restarts tracking at `map_pose` like an initial pose, but
    /// keeps the along-track bookkeeping of the covariance (a correction found on a degenerate
    /// straight does not observe the along-track direction either).
    fn apply_correction(&mut self, map_pose: Pose2, time: f64) {
        // Body-frame velocity of the old trajectory (invariant under the correction); after a
        // slip-time Apply the one its two search results measured (`slip_gyro_verify`).
        let measured = self.slip_velocity.take();
        let carry = if self.options.carry_velocity {
            measured.or_else(|| self.body_velocity())
        } else {
            None
        };
        self.anchor_slip = match (
            self.slip_verify_gyro_anchor,
            measured,
            self.gyro_yaw_at(time),
        ) {
            (true, Some(v), Some(g)) => Some((time, g, v)),
            _ => None,
        };
        self.young = true;
        self.young_dist = 0.0;
        self.young_last = None;
        if self.output_ramp {
            // Output-only ramp: the published pose keeps (old − new) and blends it out over
            // T = scan period × ⌈|Δ| / σ_floor⌉, so each published step per scan stays within
            // the measured position noise (RESULTS §8.13). The estimate itself jumps now.
            if let Some((_, old)) = self.last {
                let rem = self.ramp_offset(time);
                let d = [
                    old.x - map_pose.x + rem[0],
                    old.y - map_pose.y + rem[1],
                    crate::geometry::normalize_angle(old.theta - map_pose.theta + rem[2]),
                ];
                let n = (d[0].hypot(d[1]) / self.options.position_floor_sigma)
                    .ceil()
                    .max(1.0);
                self.ramp = Some((d, time, n * self.scan_period));
            }
        }
        let unobserved = self.unobserved_along;
        self.set_initial_pose(map_pose);
        self.initial_time = Some(time);
        self.unobserved_along = unobserved;
        if let Some(v) = carry {
            self.local.seed_velocity(v);
        }
    }

    /// Remaining output-ramp offset (x, y, yaw in the map frame) at `t`.
    fn ramp_offset(&self, t: f64) -> [f64; 3] {
        match self.ramp {
            Some((d, t0, dur)) if dur > 0.0 && t < t0 + dur => {
                let w = (1.0 - (t - t0).max(0.0) / dur).clamp(0.0, 1.0);
                [d[0] * w, d[1] * w, d[2] * w]
            }
            _ => [0.0; 3],
        }
    }

    /// Odometry pose at `t`, interpolated in the recent history; past its end, the latest
    /// sample (the scan callback can run before the odometry up to the scan's stamp arrived).
    fn odometry_at(&self, t: f64) -> Option<Pose2> {
        let h = &self.odo_hist;
        let Some(i) = h.iter().position(|(ht, _)| *ht >= t) else {
            return h.back().map(|b| b.1);
        };
        if i == 0 {
            return (h[0].0 - t < 1e-6).then_some(h[0].1);
        }
        let ((t0, a), (t1, b)) = (h[i - 1], h[i]);
        let u = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
        let d = a.between(&b);
        Some(a.compose(&Pose2::new(d.x * u, d.y * u, d.theta * u)))
    }

    pub fn has_initial_pose(&self) -> bool {
        self.initial.is_some()
    }

    pub fn add_imu(&mut self, s: ImuSample) {
        match self.gyro_last {
            Some(g) if s.time < g.time => {}
            Some(g) => {
                self.gyro_yaw += g.gyro_z * (s.time - g.time);
                self.gyro_last = Some(s);
            }
            None => self.gyro_last = Some(s),
        }
        self.local.add_imu(s);
        if let Some(e) = self.out_ext.as_mut() {
            if s.time >= e.last_pose_time() {
                e.add_imu(s);
            }
        }
    }

    /// Accelerometer specific force in the tracking frame [m/s²] for the front end's gravity
    /// estimate (`LocalOptions::gravity`; ignored when it is off).
    pub fn add_imu_accel(&mut self, time: f64, a: [f64; 3]) {
        self.local.add_imu_accel(time, a);
    }

    /// Scale uncertainty used for the along-track growth: the measured `odom_scale_sigma` until
    /// the map-derived estimate has data, then max(residual model error, its standard error
    /// √2·2σ_floor / sampled distance).
    fn effective_scale_sigma(&self) -> f64 {
        let o = &self.options;
        if o.odom_scale_from_map && self.scale_sums.1 > 0.0 {
            let se = std::f64::consts::SQRT_2 * 2.0 * o.position_floor_sigma / self.scale_sums.1;
            o.odom_scale_residual_sigma.max(se).min(o.odom_scale_sigma)
        } else {
            o.odom_scale_sigma
        }
    }

    /// Current odometry scale estimate (true / odometry distance); 1 until the first window.
    pub fn odom_scale(&self) -> f64 {
        if self.options.odom_scale_from_map && self.scale_sums.1 > 0.0 {
            // Bounded to ±4σ of the measured scale uncertainty.
            let b = 4.0 * self.options.odom_scale_sigma;
            (self.scale_sums.0 / self.scale_sums.1).clamp(1.0 - b, 1.0 + b)
        } else {
            1.0
        }
    }

    /// Minimum window between two map-observed instants: the two endpoint errors (≈ 2 × the
    /// position floor, √2 combined) must be under a third of the scale uncertainty
    /// (`odom_scale_sigma`) of the window: ≈ 12 m with the sim values.
    fn scale_window_m(&self) -> f64 {
        let o = &self.options;
        3.0 * std::f64::consts::SQRT_2 * 2.0 * o.position_floor_sigma / o.odom_scale_sigma.max(1e-3)
    }

    fn update_odom_scale(&mut self, pose: &Pose2) {
        if let Some(p) = self.scale_last_pose {
            let th = crate::geometry::normalize_angle(pose.theta - p.theta) * 0.5 + p.theta;
            self.map_along_dist += (pose.x - p.x) * th.cos() + (pose.y - p.y) * th.sin();
        }
        self.scale_last_pose = Some(*pose);
        if !self.gate_open {
            // No scale window across wheel slip (the gate is open when there is none).
            self.scale_anchor = None;
            return;
        }
        if !self.along_observed {
            return;
        }
        match self.scale_anchor {
            Some((raw0, map0)) if self.odo_raw_dist - raw0 >= self.scale_window_m() => {
                self.scale_sums.0 += self.map_along_dist - map0;
                self.scale_sums.1 += self.odo_raw_dist - raw0;
                self.scale_anchor = Some((self.odo_raw_dist, self.map_along_dist));
            }
            Some(_) => {}
            None => self.scale_anchor = Some((self.odo_raw_dist, self.map_along_dist)),
        }
    }

    pub fn add_odometry(&mut self, s: OdometrySample) {
        let prev_time = self.odo_last_time.replace(s.time);
        // Speed-only mode: gyro yaw at this sample (zero-order hold past the last gyro sample).
        let gyro_now = if self.options.odom_speed_only {
            self.gyro_last
                .map(|g| self.gyro_yaw + g.gyro_z * (s.time - g.time))
        } else {
            None
        };
        // Scale the odometry increments (translation) by the map-derived estimate.
        let s = match self.odo_raw_last.replace(s.pose) {
            Some(prev) => {
                let d = prev.inverse().compose(&s.pose);
                // Signed forward motion: speed noise at standstill averages out (|Δ| would add
                // it up as distance).
                if d.x.abs() < 15.0 {
                    self.odo_raw_dist += d.x;
                }
                let k = self.odom_scale();
                if d.x.abs() < 15.0 {
                    // Wheel distance for the slip-time relocalization check (unsigned) and for
                    // the along-track pin (signed, with the forward speed).
                    self.odo_abs_dist += (d.x * k).abs();
                    self.odo_fwd_dist += d.x * k;
                    if let Some(t0) = prev_time.filter(|t0| s.time > *t0) {
                        // After a gap longer than the timeout: the distance is right, the speed
                        // (distance / gap) is not; take it from the next pair.
                        self.odo_fwd_speed = if self.odom_gap(s.time, t0) {
                            0.0
                        } else {
                            d.x * k / (s.time - t0)
                        };
                    }
                }
                let step = match (gyro_now, self.odo_gyro_yaw) {
                    (Some(a), Some(b)) => {
                        // Forward wheel distance along the chord of the gyro's arc.
                        let (f, dth) = (d.x * k, a - b);
                        Pose2::new(f * (0.5 * dth).cos(), f * (0.5 * dth).sin(), dth)
                    }
                    _ => Pose2::new(d.x * k, d.y * k, d.theta),
                };
                self.odo_corr = self.odo_corr.compose(&step);
                if let (Some(g), Some(t0)) = (self.options.slip_gate, prev_time) {
                    if s.time > t0 && !self.odom_gap(s.time, t0) {
                        self.gate_wheel(s.time, d.x * k / (s.time - t0), g);
                    }
                }
                OdometrySample {
                    time: s.time,
                    pose: self.odo_corr,
                }
            }
            None => {
                self.odo_corr = s.pose;
                s
            }
        };
        if gyro_now.is_some() {
            self.odo_gyro_yaw = gyro_now;
        }
        self.odo_hist.push_back((s.time, s.pose));
        while self.odo_hist.front().is_some_and(|(t, _)| s.time - t > 2.0) {
            self.odo_hist.pop_front();
        }
        if self.options.use_odometry {
            self.local.add_odometry(s);
            if let Some(e) = self.out_ext.as_mut() {
                if s.time >= e.last_pose_time() {
                    e.add_odometry(s);
                }
            }
        }
    }

    /// Odometry timeout [s] (`<= 0` = off, the default: the behaviour before). Odometry whose
    /// newest sample is older than this is not used to predict (the front end's and the
    /// output's extrapolators fall back to the matched poses, as without odometry), the wheel
    /// distance is not extrapolated past it, and the first sample after such a gap feeds neither
    /// a wheel speed nor the slip gate. The caller decides what to publish meanwhile
    /// ([`Self::odometry_age`]).
    pub fn set_odometry_timeout(&mut self, timeout: f64) {
        self.odom_timeout = timeout.max(0.0);
        self.local.set_odometry_timeout(self.odom_timeout);
        if let Some(e) = self.out_ext.as_mut() {
            e.set_odometry_timeout(self.odom_timeout);
        }
    }

    /// Time since the last odometry sample at `time` [s]; None before the first one.
    pub fn odometry_age(&self, time: f64) -> Option<f64> {
        self.odo_last_time.map(|t| time - t)
    }

    /// Odometry is stale at `time`: none yet, or none within the timeout (false when off).
    pub fn odometry_stale(&self, time: f64) -> bool {
        self.odom_timeout > 0.0
            && self
                .odometry_age(time)
                .map_or(true, |a| a > self.odom_timeout)
    }

    fn odom_gap(&self, time: f64, prev: f64) -> bool {
        self.odom_timeout > 0.0 && time - prev > self.odom_timeout
    }

    /// Map pose, map-frame velocity and yaw rate extrapolated to `time` (not before the last
    /// matched scan). For publishing at the odometry rate between scans.
    pub fn extrapolate(&mut self, time: f64) -> Option<(Pose2, [f64; 2], f64)> {
        if !self.initialised {
            return None;
        }
        let e = self.out_ext.as_mut()?;
        let t = time.max(e.last_pose_time());
        let local = e.extrapolate(t);
        let v = e.linear_velocity();
        let w = e.angular_velocity();
        let ltg = self.local_to_global();
        let (s, c) = ltg.theta.sin_cos();
        let mut p = ltg.compose(&local);
        let r = self.ramp_offset(t);
        p.x += r[0];
        p.y += r[1];
        p.theta = crate::geometry::normalize_angle(p.theta + r[2]);
        Some((p, [c * v[0] - s * v[1], s * v[0] + c * v[1]], w))
    }

    /// Accelerometer specific force in the tracking frame (x forward, y left) [m/s²] for the
    /// floor rejection's attitude prior; ignored when it is off.
    pub fn add_accel(&mut self, time: f64, fx: f64, fy: f64) {
        if let Some(f) = self.floor.as_mut() {
            f.add_accel(time, fx, fy);
        }
    }

    pub fn add_scan(&mut self, scan: &LaserScan) -> Option<LocalizationResult> {
        match self.floor.as_mut() {
            Some(f) => {
                let mut s = scan.clone();
                f.apply(&mut s);
                self.add_scan_unmasked(&s)
            }
            None => self.add_scan_unmasked(scan),
        }
    }

    fn add_scan_unmasked(&mut self, scan: &LaserScan) -> Option<LocalizationResult> {
        if let Some(t) = self.last_scan_time {
            let dt = scan.time - t;
            if dt > 0.0 && dt < 0.5 {
                // Running mean of the scan period.
                self.scan_period += 0.05 * (dt - self.scan_period);
            }
        }
        self.last_scan_time = Some(scan.time);
        let Some(init) = self.initial else {
            // No initial pose: global initialization from this scan (if enabled).
            let o = self.options.relocalization?;
            self.since_attempt += 1;
            if self.since_attempt < o.retry_scans {
                return None;
            }
            self.since_attempt = 0;
            let cloud = self.cloud_of(scan);
            if self.async_relocalization {
                if !self.request_in_flight {
                    self.pending_request = Some(cloud);
                }
            } else if let Some(p) = self.relocalize(&cloud) {
                self.set_initial_pose(p);
            }
            return None;
        };
        let r = self.local.add_scan(scan)?;
        self.scan_index += 1;
        if !self.initialised {
            // The local frame starts at the first matched pose. A correction refers to an
            // earlier scan: carry it here by the odometry in between (else the motion of that
            // interval is lost along the track: −0.10 m median per correction, RESULTS §8.10).
            let anchor = self.anchor_slip.take();
            let init = match self.initial_time.take() {
                // Diagnostic `slip_verify_gyro_anchor`: a slip-time Apply carried by the gyro and
                // the velocity its two search results measured.
                Some(t0)
                    if anchor.is_some_and(|a| a.0 == t0) && self.gyro_yaw_at(r.time).is_some() =>
                {
                    let (_, g0, v) = anchor.unwrap();
                    let dpsi = self.gyro_yaw_at(r.time).unwrap() - g0;
                    let dt = (r.time - t0).max(0.0);
                    let h = 0.5 * dpsi;
                    let sinc = if h.abs() < 1e-6 { 1.0 } else { h.sin() / h };
                    let (s, c) = h.sin_cos();
                    let (fx, fy) = (v[0] * dt * sinc, v[1] * dt * sinc);
                    let d = Pose2::new(c * fx - s * fy, s * fx + c * fy, dpsi);
                    self.last_reanchor = Some((
                        t0,
                        r.time,
                        d.x.hypot(d.y),
                        self.odo_hist.back().map_or(f64::NAN, |b| b.0),
                    ));
                    init.compose(&d)
                }
                Some(t0) => match (self.odometry_at(t0), self.odometry_at(r.time)) {
                    (Some(a), Some(b)) => {
                        let d = a.between(&b);
                        self.last_reanchor = Some((
                            t0,
                            r.time,
                            d.x.hypot(d.y),
                            self.odo_hist.back().map_or(f64::NAN, |b| b.0),
                        ));
                        init.compose(&d)
                    }
                    _ => init,
                },
                None => init,
            };
            let origin = init.compose(&r.local_pose.inverse());
            match &self.worker {
                Some(w) => {
                    let gen = {
                        let mut cur = w.ltg.lock().unwrap();
                        *cur = (origin, cur.1 + 1);
                        cur.1
                    };
                    let _ = w.tx.send(GraphMsg::Start(origin, r.time, gen));
                }
                None => self.graph.set_initial_pose(self.trajectory, origin, r.time),
            }
            self.initialised = true;
        }
        let gate = if self.options.along_gate {
            self.gate_sigma
        } else {
            None
        };
        let (r, inserted) = match &self.worker {
            Some(w) => {
                let inserted = r.insertion.is_some();
                let lite = crate::local::MatchingResult {
                    time: r.time,
                    local_pose: r.local_pose,
                    range_data_in_local: Default::default(),
                    filtered_cloud: r.filtered_cloud.clone(),
                    insertion: None,
                    rtcsm_score: r.rtcsm_score,
                    summary: r.summary,
                };
                if inserted {
                    let gen = w.ltg.lock().unwrap().1;
                    let _ = w.tx.send(GraphMsg::Node(Box::new(r), gen, gate));
                }
                (lite, inserted)
            }
            None => {
                self.graph.set_next_node_gate(gate);
                let inserted = self.graph.add_node(self.trajectory, &r).is_some();
                (r, inserted)
            }
        };
        let fresh = self.out_ext.is_none();
        let gate_open = self.gate_open;
        // A restarted output extrapolator starts at the front end's velocity (carry_velocity).
        let seed = if fresh && self.options.carry_velocity {
            self.local
                .extrapolator
                .as_ref()
                .map(|e| e.linear_velocity())
        } else {
            None
        };
        let odom_timeout = self.odom_timeout;
        let e = self.out_ext.get_or_insert_with(|| {
            let mut e =
                crate::extrapolator::PoseExtrapolator::new(self.options.local.pose_queue_duration);
            e.set_odometry_timeout(odom_timeout);
            e
        });
        e.add_pose(r.time, r.local_pose);
        if fresh {
            e.set_odometry_velocity_enabled(gate_open);
            if let Some(v) = seed {
                e.set_pose_velocity(v);
            }
        }
        if fresh && self.options.use_odometry && self.seed_output_odometry {
            // After a restart the output extrapolator is new: give it the odometry that has
            // already arrived past this scan, or it publishes this pose frozen until two more
            // odometry messages come (0.5 m at speed when the scan was processed late; §8.10).
            for &(t, p) in self.odo_hist.iter().filter(|(t, _)| *t >= r.time) {
                e.add_odometry(OdometrySample { time: t, pose: p });
            }
        }
        if let Some(g) = self.options.slip_gate {
            self.gate_scan(r.time, r.local_pose, g);
        }
        if self.gate_open {
            self.last_gate_open_scan = Some(self.scan_index);
        }
        let ltg = self.local_to_global();
        let pose = ltg.compose(&r.local_pose);
        let v_local = self
            .local
            .extrapolator
            .as_ref()
            .map_or([0.0; 2], |e| e.linear_velocity());
        let (s, c) = ltg.theta.sin_cos();
        let velocity = [
            c * v_local[0] - s * v_local[1],
            s * v_local[0] + c * v_local[1],
        ];
        let yaw_rate = self.out_ext.as_ref().map_or(0.0, |e| e.angular_velocity());
        self.last = Some((r.time, pose));
        let map_score = self.map_score(&pose, &r.filtered_cloud);
        if self.record_scan_cloud {
            self.last_scan_cloud = Some(r.filtered_cloud.clone());
        }
        let covariance = self.covariance(&pose, &r.filtered_cloud);
        {
            let (sn, cs) = pose.theta.sin_cos();
            let c = &covariance;
            let va = cs * cs * c[0] + 2.0 * sn * cs * c[1] + sn * sn * c[4];
            // Gate only on a young trajectory: from a relocalization restart until the map
            // observes the along-track direction again. Its few constraints cannot outvote a
            // look-alike on a self-similar straight; a mature graph is left to Huber and the
            // other constraints (gating it rejected needed corrections on map_test, §8.12).
            if let Some(p) = self.young_last {
                self.young_dist += (pose.x - p.x).hypot(pose.y - p.y);
            }
            self.young_last = Some(pose);
            if self.unobserved_along == 0.0 && self.young_dist >= self.scale_window_m() {
                self.young = false;
            }
            self.gate_sigma =
                (self.young && va.is_finite() && va < 1e3).then(|| va.max(0.0).sqrt());
            self.cov_along_sigma = va.max(0.0).sqrt();
        }
        self.update_odom_scale(&pose);
        self.update_pin(&pose, r.time, map_score);
        let unobserved_along_m = self.unobserved_along;
        let mut relocalized = false;
        if let Some(o) = self.options.relocalization {
            let mut lost_scan = map_score < o.lost_score;
            if lost_scan
                && (self.lost_refined_mode == 2
                    || (self.lost_refined_mode == 1 && self.pin_holds()))
                && self
                    .refined_map_score(&pose, &r.filtered_cloud)
                    .is_some_and(|x| x.0 >= o.lost_score)
            {
                // Diagnostic `lost_refined_mode`: the scan fits the map near the estimate.
                lost_scan = false;
                self.lost_spared += 1;
            }
            self.lost_count = if lost_scan { self.lost_count + 1 } else { 0 };
            self.good_count = if map_score < o.lost_score {
                0
            } else {
                self.good_count + 1
            };
            if map_score >= o.lost_score {
                self.last_good_scan = Some(self.scan_index);
            }
            // `hold_lost_episode_only`: the lost episode of a held candidate ended.
            let episode_scans = self.hold_episode_scans_override.unwrap_or(o.lost_scans);
            if o.hold_lost_episode_only && self.good_count >= episode_scans {
                self.candidate = None;
            }
            self.since_attempt = self.since_attempt.saturating_add(1);
            if self.lost_count >= o.lost_scans
                && self.since_attempt >= o.retry_scans
                && !self.request_in_flight
            {
                self.since_attempt = 0;
                if self.async_relocalization {
                    self.pending_request = Some(r.filtered_cloud.clone());
                    self.request_pose = Some((pose, r.local_pose));
                    self.request_aux = Some(self.search_aux(r.time));
                    if o.slip_gyro_verify && !self.slip_verify_disc_only {
                        self.request_cloud = Some(r.filtered_cloud.clone());
                    }
                } else {
                    let aux = self.search_aux(r.time);
                    if o.slip_gyro_verify && !self.slip_verify_disc_only {
                        self.search_cloud = Some(r.filtered_cloud.clone());
                    }
                    let found = self.relocalize_from(&r.filtered_cloud, pose);
                    if found.is_none() && o.hold_next_search_only {
                        // Not accepted: the next search did not confirm the held candidate.
                        self.candidate = None;
                    }
                    if let Some(p) = found {
                        // Diagnostic: the search scan's along-track information at the result.
                        let prior = self.options.local.nonlinear.translation_weight.powi(2);
                        let info = self
                            .relocalization_context()
                            .and_then(|c| c.along_info_ratio(&p, &r.filtered_cloud, prior));
                        let d = self.decide(p, pose, r.local_pose, Some(aux));
                        if let Some(t) = self.last_decide.as_mut() {
                            t.found_info_ratio = info;
                        }
                        let off = pose.inverse().compose(&p);
                        self.last_reloc_decision = Some((d, off.x.hypot(off.y), off.theta));
                        let close = self.options.relocalization.is_some_and(|o| o.apply_close);
                        if d == Decision::Apply || (close && d == Decision::Confirm) {
                            self.apply_correction(p, r.time);
                            relocalized = true;
                            return Some(LocalizationResult {
                                time: r.time,
                                pose: p,
                                velocity,
                                yaw_rate: 0.0,
                                rtcsm_score: r.rtcsm_score,
                                inserted,
                                map_score,
                                relocalized,
                                covariance,
                                unobserved_along_m,
                            });
                        }
                    }
                }
            }
        }
        Some(LocalizationResult {
            time: r.time,
            pose,
            velocity,
            yaw_rate,
            rtcsm_score: r.rtcsm_score,
            inserted,
            map_score,
            relocalized,
            covariance,
            unobserved_along_m,
        })
    }

    /// The scan as the matching cloud (range filter + adaptive voxel filter, no unwarping),
    /// for global initialization before the front end runs.
    fn cloud_of(&self, scan: &LaserScan) -> Vec<[f32; 2]> {
        let o = &self.options.local;
        let s2t = self.sensor_to_tracking;
        let pts: Vec<[f32; 2]> = scan
            .timed_points()
            .iter()
            .filter(|p| p.range >= o.min_range && p.range <= o.max_range)
            .map(|p| s2t.apply_f32(p.p))
            .collect();
        crate::voxel::adaptive_voxel_filter(
            &crate::voxel::voxel_filter(&pts, o.voxel_filter_size),
            &o.adaptive_voxel_filter,
        )
    }
}

/// Pose of scan `s2` in the frame of scan `s1` (tracking frame clouds) by a correlative match of
/// `s2` against a grid of `s1`'s points (each point's cell and its 8 neighbours occupied, the rest
/// unknown) within ±`window_m` and the rotation `dpsi` ± the confirm angle (branch and bound at
/// the grid `resolution`): the motion between two scans measured by the scans alone. With the
/// match score (mean probability of `s2`'s points).
fn scan_to_scan(
    s1: &[[f32; 2]],
    s2: &[[f32; 2]],
    dpsi: f64,
    window_m: f64,
    resolution: f64,
) -> Option<(Pose2, f32)> {
    use crate::grid::{MapLimits, ProbabilityGrid, MAX_CELLS_PER_SIDE};
    use crate::probability::{
        correspondence_cost_to_value, MIN_CORRESPONDENCE_COST, UNKNOWN_VALUE,
    };
    if s1.is_empty() || s2.is_empty() || !window_m.is_finite() {
        return None;
    }
    // Grid over s1's points and every place s2's points can reach in the window (the matcher
    // shrinks its window to keep the scan inside the grid).
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in s1 {
        x0 = x0.min(p[0] as f64);
        y0 = y0.min(p[1] as f64);
        x1 = x1.max(p[0] as f64);
        y1 = y1.max(p[1] as f64);
    }
    let r = (dpsi.cos(), dpsi.sin());
    let reach = window_m + resolution;
    for p in s2 {
        let r2 = (p[0] as f64).hypot(p[1] as f64);
        let (u, v) = (
            r.0 * p[0] as f64 - r.1 * p[1] as f64,
            r.1 * p[0] as f64 + r.0 * p[1] as f64,
        );
        // Rotation within the window moves a point by at most its range × the angle.
        let e = reach + r2 * CONFIRM_ANGLE_RAD;
        x0 = x0.min(u - e);
        y0 = y0.min(v - e);
        x1 = x1.max(u + e);
        y1 = y1.max(v + e);
    }
    let m = 2.0 * resolution;
    let num_x = (((y1 - y0 + 2.0 * m) / resolution).ceil() as i32).clamp(1, MAX_CELLS_PER_SIDE);
    let num_y = (((x1 - x0 + 2.0 * m) / resolution).ceil() as i32).clamp(1, MAX_CELLS_PER_SIDE);
    let limits = MapLimits::new(resolution, [x1 + m, y1 + m], num_x, num_y);
    let mut cells = vec![UNKNOWN_VALUE; (num_x * num_y) as usize];
    let hit = correspondence_cost_to_value(MIN_CORRESPONDENCE_COST);
    let mut known: Option<[i32; 4]> = None;
    for p in s1 {
        let c = limits.cell_index(*p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                let q = [c[0] + dx, c[1] + dy];
                if limits.contains(q) {
                    cells[(q[0] + num_x * q[1]) as usize] = hit;
                    known = Some(match known {
                        None => [q[0], q[1], q[0], q[1]],
                        Some(b) => [
                            b[0].min(q[0]),
                            b[1].min(q[1]),
                            b[2].max(q[0]),
                            b[3].max(q[1]),
                        ],
                    });
                }
            }
        }
    }
    let grid = ProbabilityGrid::from_cells(limits, cells, known);
    let m = crate::scan_matching::fast_csm::FastCorrelativeScanMatcher::new(
        &grid,
        crate::scan_matching::fast_csm::FastCsmOptions {
            linear_search_window: window_m,
            angular_search_window: CONFIRM_ANGLE_RAD,
            branch_and_bound_depth: 7,
        },
    );
    m.match_pose(&Pose2::new(0.0, 0.0, dpsi), s2, 0.0)
}

/// Body velocity (forward, left) [m/s] measured by two search results `c1`, `c2` of a slip-time
/// Apply: the chord between them in the frame of the mid heading, over the time between them and
/// sinc(half the gyro's heading change) — exact for constant body velocity and yaw rate.
fn slip_body_velocity(c1: &Pose2, a1: &SearchAux, c2: &Pose2, a2: &SearchAux) -> Option<[f64; 2]> {
    let dt = a2.time - a1.time;
    let dpsi = a2.gyro_yaw? - a1.gyro_yaw?;
    if dt <= 0.0 {
        return None;
    }
    let h = 0.5 * dpsi;
    let sinc = if h.abs() < 1e-6 { 1.0 } else { h.sin() / h };
    if sinc < 0.5 {
        // More than ~220 deg in one search interval: no usable chord.
        return None;
    }
    let mid = c1.theta + h;
    let (s, c) = mid.sin_cos();
    let (dx, dy) = (c2.x - c1.x, c2.y - c1.y);
    let k = 1.0 / (dt * sinc);
    Some([(c * dx + s * dy) * k, (-s * dx + c * dy) * k])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// The current estimate scores as well as the result (within the ambiguity margin).
    Keep,
    Confirm,
    Hold,
    Apply,
    /// A far result that differs from the estimate only along the track, beyond what the wheel
    /// odometry allows since the map last pinned the along-track position (`along_odom_guard`):
    /// neither held nor applied.
    Refuse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocVerdict {
    Accepted,
    Ambiguous,
    LowScore,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelocOutcome {
    pub accepted: Option<Pose2>,
    /// Map scores (same scorer, both refined) of the accepted pose and of the current
    /// estimate at the request: a result is applied only if it beats the current estimate by
    /// the ambiguity margin (RESULTS §8.11).
    pub accepted_score: Option<f32>,
    pub current_score: Option<f32>,
    /// Diagnostic: score of the current estimate without refinement.
    pub current_raw_score: Option<f32>,
    pub verdict: RelocVerdict,
    pub best: Option<(Pose2, f32)>,
    pub second: Option<(Pose2, f32)>,
    pub ms: f64,
}

/// Everything a relocalization search needs; cheap to clone and `Send`.
#[derive(Clone)]
pub struct RelocContext {
    frozen: std::sync::Arc<Vec<(Pose2, Submap2D)>>,
    matchers: std::sync::Arc<Vec<crate::scan_matching::fast_csm::FastCorrelativeScanMatcher>>,
    pub options: RelocalizationOptions,
    /// Refinement of the accepted branch-and-bound pose (as Cartographer's constraint builder
    /// refines a fast-CSM match with Ceres): the search itself is only as fine as its grid
    /// and angular step.
    pub nonlinear: crate::scan_matching::nonlinear::NonlinearOptions,
}

/// Mean frozen-map probability of `cloud` at map pose `pose`, after refining the pose against
/// the best submap containing it with the `nonlinear` options: (score, refined pose).
fn refined_score_on(
    frozen: &[(Pose2, Submap2D)],
    nonlinear: &crate::scan_matching::nonlinear::NonlinearOptions,
    pose: &Pose2,
    cloud: &[[f32; 2]],
) -> Option<(f32, Pose2)> {
    let mut best: Option<(f32, Pose2)> = None;
    for (g, s) in frozen.iter() {
        let local_to_map = g.compose(&s.local_pose().inverse());
        let local = local_to_map.inverse().compose(pose);
        let l = s.grid.limits();
        if !l.contains(l.cell_index([local.x as f32, local.y as f32])) {
            continue;
        }
        let (refined, _) = crate::scan_matching::nonlinear::nonlinear_match(
            nonlinear,
            [local.x, local.y],
            &local,
            cloud,
            &s.grid,
        );
        let sc = cloud
            .iter()
            .map(|p| s.grid.probability(l.cell_index(refined.apply_f32(*p))))
            .sum::<f32>()
            / cloud.len().max(1) as f32;
        if best.is_none_or(|b| sc > b.0) {
            best = Some((sc, local_to_map.compose(&refined)));
        }
    }
    best
}

impl RelocContext {
    /// Mean frozen-map probability of `cloud` at map pose `pose`, after refining the pose
    /// against the best submap containing it: (score, refined pose).
    pub fn refined_score(&self, pose: &Pose2, cloud: &[[f32; 2]]) -> Option<(f32, Pose2)> {
        refined_score_on(&self.frozen, &self.nonlinear, pose, cloud)
    }

    /// Mean frozen-map probability of `cloud` at `pose` (best submap containing it).
    pub fn raw_score(&self, pose: &Pose2, cloud: &[[f32; 2]]) -> f32 {
        let mut best = 0.0f32;
        for (g, s) in self.frozen.iter() {
            let local = g.compose(&s.local_pose().inverse()).inverse().compose(pose);
            let l = s.grid.limits();
            if !l.contains(l.cell_index([local.x as f32, local.y as f32])) {
                continue;
            }
            let sc = cloud
                .iter()
                .map(|p| s.grid.probability(l.cell_index(local.apply_f32(*p))))
                .sum::<f32>()
                / cloud.len().max(1) as f32;
            best = best.max(sc);
        }
        best
    }

    /// Diagnostic (2026-11-15-reloc-lookalike): the scan's information along the heading of map
    /// pose `pose` on the best frozen submap containing it, over `prior` (as
    /// [`Localizer::covariance`]'s along-track test: > 1 = the map observes the along-track
    /// direction there).
    pub fn along_info_ratio(&self, pose: &Pose2, cloud: &[[f32; 2]], prior: f64) -> Option<f64> {
        let mut best: Option<(f32, f64)> = None;
        for (g, s) in self.frozen.iter() {
            let local_to_map = g.compose(&s.local_pose().inverse());
            let local = local_to_map.inverse().compose(pose);
            let l = s.grid.limits();
            if !l.contains(l.cell_index([local.x as f32, local.y as f32])) {
                continue;
            }
            let sc = cloud
                .iter()
                .map(|p| s.grid.probability(l.cell_index(local.apply_f32(*p))))
                .sum::<f32>()
                / cloud.len().max(1) as f32;
            if best.is_some_and(|b| sc <= b.0) {
                continue;
            }
            let info = crate::scan_matching::nonlinear::scan_information(cloud, &s.grid, &local);
            let i = &info.information;
            // Heading of the pose in the submap's frame: the information is in that frame.
            let (hs, hc) = local.theta.sin_cos();
            let u = [hc, hs];
            let a =
                u[0] * (i[0][0] * u[0] + i[0][1] * u[1]) + u[1] * (i[1][0] * u[0] + i[1][1] * u[1]);
            best = Some((sc, a / prior));
        }
        best.map(|b| b.1)
    }

    /// [`Self::search`], also scoring the current estimate `current` (the pose at the request).
    pub fn search_from(&self, cloud: &[[f32; 2]], current: Option<Pose2>) -> RelocOutcome {
        let mut out = self.search(cloud);
        if let Some(a) = out.accepted {
            out.accepted_score = self.refined_score(&a, cloud).map(|x| x.0);
            out.current_score = current
                .and_then(|c| self.refined_score(&c, cloud))
                .map(|x| x.0);
            out.current_raw_score = current.map(|c| self.raw_score(&c, cloud));
        }
        out
    }

    /// Best and best distinct full-map matches over all frozen submaps, with the ambiguity check.
    pub fn search(&self, cloud: &[[f32; 2]]) -> RelocOutcome {
        let o = self.options;
        let t0 = std::time::Instant::now();
        let mut cands: Vec<(Pose2, f32)> = Vec::new();
        let mut origin: Vec<(usize, Pose2)> = Vec::new();
        for (k, ((g, s), m)) in self.frozen.iter().zip(self.matchers.iter()).enumerate() {
            let (a, b) = m.match_full_submap_top2(
                cloud,
                o.min_score.min(o.lost_score),
                o.min_separation_m,
                o.min_separation_rad,
            );
            let to_map = g.compose(&s.local_pose().inverse());
            for (p, sc) in a.into_iter().chain(b) {
                cands.push((to_map.compose(&p), sc));
                origin.push((k, p));
            }
        }
        let mut idx: Vec<usize> = (0..cands.len()).collect();
        idx.sort_by(|&a, &b| {
            cands[b]
                .1
                .partial_cmp(&cands[a].1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let origin: Vec<(usize, Pose2)> = idx.iter().map(|&i| origin[i]).collect();
        let cands: Vec<(Pose2, f32)> = idx.iter().map(|&i| cands[i]).collect();
        let best = cands.first().copied();
        let second = best.and_then(|(bp, _)| {
            cands
                .iter()
                .skip(1)
                .find(|(p, _)| {
                    (p.x - bp.x).hypot(p.y - bp.y) >= o.min_separation_m
                        || crate::geometry::normalize_angle(p.theta - bp.theta).abs()
                            >= o.min_separation_rad
                })
                .copied()
        });
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let verdict = match (best, second) {
            (Some((_, bs)), _) if bs < o.min_score => RelocVerdict::LowScore,
            (None, _) => RelocVerdict::LowScore,
            (Some((_, bs)), Some((_, ss))) if bs - ss < o.ambiguity_margin => {
                RelocVerdict::Ambiguous
            }
            _ => RelocVerdict::Accepted,
        };
        let accepted = (verdict == RelocVerdict::Accepted).then(|| {
            let (k, local) = origin[0];
            let (g, s) = &self.frozen[k];
            let (refined, _) = crate::scan_matching::nonlinear::nonlinear_match(
                &self.nonlinear,
                [local.x, local.y],
                &local,
                cloud,
                &s.grid,
            );
            g.compose(&s.local_pose().inverse()).compose(&refined)
        });
        RelocOutcome {
            accepted,
            accepted_score: None,
            current_score: None,
            current_raw_score: None,
            verdict,
            best,
            second,
            ms,
        }
    }
}

#[cfg(test)]
mod slip_tests {
    use super::*;

    fn aux(time: f64, gyro_yaw: f64) -> SearchAux {
        SearchAux {
            scan: 0,
            time,
            gyro_yaw: Some(gyro_yaw),
            wheel_m: Some(0.0),
            last_good_scan: None,
            last_gate_open_scan: None,
            pin: None,
            pin_sigma_m: f64::NAN,
            info_ratio: 0.0,
            unobserved_along_m: 0.0,
            lost_scans: 0,
            gate_open: true,
            cov_along_sigma_m: f64::NAN,
        }
    }

    /// Constant body velocity and yaw rate: the two poses' chord gives the body velocity back.
    #[test]
    fn slip_velocity_is_exact_on_an_arc() {
        let (u, w, dt): ([f64; 2], f64, f64) = ([3.0, 0.5], 4.0, 0.25);
        let c1 = Pose2::new(1.0, 2.0, 0.3);
        // Exact motion over dt in c1's frame: integral of R(w t) u.
        let th = w * dt;
        let (s, c) = th.sin_cos();
        let d = Pose2::new(
            (s * u[0] - (1.0 - c) * u[1]) / w,
            ((1.0 - c) * u[0] + s * u[1]) / w,
            th,
        );
        let c2 = c1.compose(&d);
        let v = slip_body_velocity(&c1, &aux(10.0, 0.7), &c2, &aux(10.0 + dt, 0.7 + th)).unwrap();
        assert!(
            (v[0] - u[0]).abs() < 1e-9 && (v[1] - u[1]).abs() < 1e-9,
            "{v:?}"
        );
    }

    /// Two scans of a synthetic room from poses 0.85 m / 0.6 rad apart: the scan-to-scan match
    /// recovers their relative pose.
    #[test]
    fn scan_to_scan_recovers_the_motion() {
        let mut world = Vec::new();
        let seg = |w: &mut Vec<[f64; 2]>, a: [f64; 2], b: [f64; 2]| {
            let n = ((b[0] - a[0]).hypot(b[1] - a[1]) / 0.02).ceil() as usize;
            for k in 0..=n {
                let t = k as f64 / n as f64;
                w.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            }
        };
        seg(&mut world, [-4.0, -3.0], [6.0, -3.0]);
        seg(&mut world, [6.0, -3.0], [6.0, 3.0]);
        seg(&mut world, [6.0, 3.0], [-4.0, 3.0]);
        seg(&mut world, [-4.0, 3.0], [-4.0, -3.0]);
        seg(&mut world, [1.0, -3.0], [1.0, -1.5]);
        seg(&mut world, [3.0, 3.0], [3.5, 1.0]);
        let scan = |p: &Pose2| -> Vec<[f32; 2]> {
            let inv = p.inverse();
            world
                .iter()
                .map(|q| inv.apply([q[0], q[1]]))
                .filter(|q| q[0].hypot(q[1]) < 8.0)
                .map(|q| [q[0] as f32, q[1] as f32])
                .collect()
        };
        let p1 = Pose2::new(0.0, 0.0, 0.2);
        let rel = Pose2::new(0.8, 0.3, 0.6);
        let p2 = p1.compose(&rel);
        let (got, _) = scan_to_scan(&scan(&p1), &scan(&p2), 0.6, 1.5, 0.05).unwrap();
        assert!((got.x - rel.x).hypot(got.y - rel.y) < 0.1, "{got:?}");
        assert!(
            crate::geometry::normalize_angle(got.theta - rel.theta).abs() < 0.03,
            "{got:?}"
        );
    }
}

#[cfg(test)]
mod along_guard_tests {
    use super::*;
    use crate::grid::{MapLimits, ProbabilityGrid};
    use crate::inserter::ProbabilityGridInserter;
    use crate::range_data::RangeData;

    /// Walls of a straight corridor 2 m wide along +x from a closed end at x = -1 m, as points
    /// every 2 cm.
    fn corridor() -> Vec<[f32; 2]> {
        let mut w = Vec::new();
        for i in 0..=2100 {
            let x = -1.0 + 0.02 * i as f32;
            w.push([x, -1.0]);
            w.push([x, 1.0]);
        }
        for i in 0..=100 {
            w.push([-1.0, -1.0 + 0.02 * i as f32]);
        }
        w
    }

    /// The corridor as a frozen map (inserted from origins along it).
    fn corridor_map(walls: &[[f32; 2]]) -> crate::io::rosmap::FrozenMap {
        let mut g = ProbabilityGrid::new(MapLimits::new(0.05, [43.0, 2.0], 80, 900));
        let ins = ProbabilityGridInserter::new(0.55, 0.49, true);
        for k in 0..40 {
            let o = [k as f32, 0.0];
            let returns: Vec<[f32; 2]> = walls
                .iter()
                .filter(|p| (p[0] - o[0]).hypot(p[1] - o[1]) < 8.0)
                .copied()
                .collect();
            for _ in 0..20 {
                ins.insert(
                    &RangeData {
                        origin: o,
                        returns: returns.clone(),
                        misses: vec![],
                    },
                    &mut g,
                );
            }
        }
        crate::io::rosmap::FrozenMap::from_grid(g, "test")
    }

    /// A 360-beam scan from `pose`: per beam the nearest wall point in its direction within 6 m
    /// (so the closed end leaves the scans 6 m down the corridor).
    fn scan_at(walls: &[[f32; 2]], pose: &Pose2, time: f64) -> LaserScan {
        let n = 360;
        let inc = std::f32::consts::TAU / n as f32;
        let amin = -std::f32::consts::PI;
        let mut ranges = vec![f32::INFINITY; n];
        let inv = pose.inverse();
        for p in walls {
            let q = inv.apply_f32(*p);
            let r = q[0].hypot(q[1]);
            if r < 6.0 {
                let k = (((q[1].atan2(q[0]) - amin) / inc).round() as usize) % n;
                ranges[k] = ranges[k].min(r);
            }
        }
        LaserScan {
            time,
            angle_min: amin,
            angle_increment: inc,
            time_increment: 0.0,
            ranges,
        }
    }

    /// Drives 2 m/s down the corridor from x = 0 for `secs` with exact wheel odometry (100 Hz) and
    /// scans (40 Hz); the slip gate is on and stays open. Returns the localizer and the last time.
    /// With `constraints` false, no frozen-map constraint passes (score 1.1): the estimate is the
    /// front end's; with them, the featureless corridor's constraints are arbitrary along the track
    /// and the graph pulls the estimate ahead of the wheel.
    fn drive(guard: bool, secs: f64, constraints: bool) -> (Localizer, f64) {
        let walls = corridor();
        let mut o = LocalizerOptions::stack(false, true);
        if !constraints {
            o.graph.constraint.min_score = 1.1;
        }
        o.relocalization = Some(RelocalizationOptions {
            along_odom_guard: guard,
            hold_next_search_only: true,
            ..Default::default()
        });
        o.slip_gate = Some(SlipGateOptions {
            max_speed_error: 0.5,
            max_accel: 19.6,
            hold_s: 0.5,
            window_s: 0.1,
        });
        let mut l = Localizer::new(corridor_map(&walls), o, Pose2::IDENTITY);
        l.set_initial_pose(Pose2::new(0.0, 0.0, 0.0));
        let v = 2.0;
        let mut t = 0.0;
        let mut k = 0;
        while t < secs {
            t = 0.0125 * k as f64;
            l.add_odometry(OdometrySample {
                time: t,
                pose: Pose2::new(v * t, 0.0, 0.0),
            });
            if k % 2 == 0 {
                let truth = Pose2::new(v * t, 0.0, 0.0);
                l.add_scan(&scan_at(&walls, &truth, t));
            }
            k += 1;
        }
        (l, t)
    }

    /// Down a straight corridor the wheel odometry pins the along-track position since the closed
    /// end left the scans: a far result shifted only along the track beyond 3σ of that pin is
    /// refused; lateral or heading offsets, a shift within 3σ, a closed slip gate and a restart
    /// are not.
    #[test]
    fn straight_corridor_refuses_only_along_track_shifts_beyond_the_odometry_bound() {
        let (mut l, t) = drive(true, 10.0, false);
        let est = l.last.unwrap().1;
        assert!((est.x - 20.0).abs() < 0.3 && est.y.abs() < 0.1, "{est:?}");
        let aux = l.search_aux(t);
        let pin = aux.pin.expect("pinned at the closed end");
        // Pinned at the start, where the closed end 1 m behind observes the along-track
        // direction; carried ~20 m by the wheel since (the estimate follows it within 0.15 m).
        assert!(pin.dist_m > 15.0 && pin.dist_m < 21.0, "{pin:?}");
        assert!((pin.along_m - pin.wheel_m).abs() < 0.15, "{pin:?}");
        // 3σ = 3·hypot(0.035, 0.017·20 m) ≈ 1.0 m.
        let bound = ALONG_GATE_SIGMAS * aux.pin_sigma_m;
        assert!(bound > 0.7 && bound < 1.3, "{bound}");
        let at = |dx: f64, dy: f64, dth: f64| est.compose(&Pose2::new(dx, dy, dth));
        // An along-track look-alike as on map f's left straight, either way.
        for dx in [2.8, -2.8, 1.5] {
            let c = l.along_check(&at(dx, 0.1, 0.02), &est, Some(&aux));
            assert!(c.pinned && c.refuse, "{dx}: {c:?}");
        }
        // Within the bound, lateral, heading: left to the two-step check.
        assert!(
            !l.along_check(&at(0.9 * bound, 0.0, 0.0), &est, Some(&aux))
                .refuse
        );
        assert!(!l.along_check(&at(2.8, 0.6, 0.0), &est, Some(&aux)).refuse);
        assert!(!l.along_check(&at(2.8, 0.0, 0.2), &est, Some(&aux)).refuse);
        // decide(): refused (option on) is neither held nor applied; option off holds it.
        let local = l
            .local
            .extrapolator
            .as_ref()
            .unwrap()
            .last_pose()
            .unwrap()
            .1;
        assert_eq!(
            l.decide(at(2.8, 0.0, 0.0), est, local, Some(aux)),
            Decision::Refuse
        );
        assert!(l.candidate.is_none() && l.reloc_stats.refused == 1);
        let (mut off, t2) = drive(false, 10.0, false);
        let (est2, aux2) = (off.last.unwrap().1, off.search_aux(t2));
        let local2 = off
            .local
            .extrapolator
            .as_ref()
            .unwrap()
            .last_pose()
            .unwrap()
            .1;
        let c2 = est2.compose(&Pose2::new(2.8, 0.0, 0.0));
        assert_eq!(off.decide(c2, est2, local2, Some(aux2)), Decision::Hold);
        assert!(
            off.last_decide.unwrap().along.unwrap().refuse,
            "recorded with the option off"
        );
        // A closed slip gate and a restart drop the pin.
        l.gate_open = false;
        l.update_pin(&est, t, 0.9);
        assert!(l.search_aux(t).pin.is_none());
        let (mut r, t3) = drive(true, 10.0, false);
        r.apply_correction(r.last.unwrap().1, t3);
        assert!(r.search_aux(t3).pin.is_none());
    }

    /// The featureless corridor's frozen-map constraints are arbitrary along the track, and the
    /// graph pulls the estimate ahead of the wheel: the estimate no longer follows the wheel since
    /// the pin, so a correction back to the truth is not refused.
    #[test]
    fn estimate_off_the_wheel_is_not_protected() {
        let (l, t) = drive(true, 10.0, true);
        let est = l.last.unwrap().1;
        let aux = l.search_aux(t);
        let c = l.along_check(&Pose2::new(20.0, 0.0, 0.0), &est, Some(&aux));
        assert!(est.x - 20.0 > 1.0, "{est:?}");
        assert!(
            c.pinned && c.travel_err_m.abs() > c.bound_m && !c.refuse,
            "{c:?}"
        );
    }

    /// `along_guard_near`: a near result (within the confirm distance and angle) shifted along the
    /// track beyond 3σ of the pin is refused instead of applied; within the bound, lateral, or
    /// without a slip gate it is confirmed; with the option off it is confirmed.
    #[test]
    fn near_result_along_the_track_beyond_the_bound_is_refused() {
        let (mut l, t) = drive(false, 2.0, false);
        let est = l.last.unwrap().1;
        let aux = l.search_aux(t);
        // 3σ = 3·hypot(0.035, 0.017·~4 m) ≈ 0.23 m.
        let bound = ALONG_GATE_SIGMAS * aux.pin_sigma_m;
        assert!(bound > 0.15 && bound < 0.3, "{bound}");
        let local = l
            .local
            .extrapolator
            .as_ref()
            .unwrap()
            .last_pose()
            .unwrap()
            .1;
        let at = |dx: f64, dy: f64, dth: f64| est.compose(&Pose2::new(dx, dy, dth));
        // Option off: a 0.4 m along-track result is a Confirm.
        assert_eq!(
            l.decide(at(0.4, 0.0, 0.0), est, local, Some(aux)),
            Decision::Confirm
        );
        assert!(l.last_decide.unwrap().along.is_none());
        l.options.relocalization.as_mut().unwrap().along_guard_near = true;
        for dx in [0.4, -0.4] {
            assert_eq!(
                l.decide(at(dx, 0.05, 0.02), est, local, Some(aux)),
                Decision::Refuse,
                "{dx}"
            );
        }
        assert_eq!((l.reloc_stats.refused, l.reloc_stats.refused_near), (2, 2));
        let tr = l.last_decide.unwrap();
        assert!(tr.along.unwrap().refuse && tr.decision == Decision::Refuse);
        // Within the bound, or lateral only: confirmed.
        for (dx, dy) in [(0.7 * bound, 0.0), (0.0, 0.3)] {
            assert_eq!(
                l.decide(at(dx, dy, 0.0), est, local, Some(aux)),
                Decision::Confirm,
                "{dx} {dy}"
            );
        }
        // No slip gate: the wheel is not monitored, the result is confirmed.
        l.options.slip_gate = None;
        assert_eq!(
            l.decide(at(0.4, 0.0, 0.0), est, local, Some(aux)),
            Decision::Confirm
        );
    }

    /// `along_slip_coef`: down the corridor at 2 m/s (rolling before the first scan), then from
    /// t = 1 s (pinned at the closed end) accelerating at `accel` m/s² up to 6 m/s; exact wheel
    /// odometry, so the estimate follows the wheel. Returns the localizer (near guard on) and the
    /// last time.
    fn drive_accel(accel: f64, coef: f64, secs: f64) -> (Localizer, f64) {
        let walls = corridor();
        let mut o = LocalizerOptions::stack(false, true);
        o.graph.constraint.min_score = 1.1;
        o.relocalization = Some(RelocalizationOptions {
            along_odom_guard: true,
            along_guard_near: true,
            along_slip_coef: coef,
            hold_next_search_only: true,
            ..Default::default()
        });
        o.slip_gate = Some(SlipGateOptions {
            max_speed_error: 0.5,
            max_accel: 19.6,
            hold_s: 0.5,
            window_s: 0.1,
        });
        let mut l = Localizer::new(corridor_map(&walls), o, Pose2::IDENTITY);
        l.set_initial_pose(Pose2::new(0.0, 0.0, 0.0));
        // Already rolling at 2 m/s when the scans start (the wheel speed is known at the pin).
        for i in 0..80 {
            let t0 = -1.0 + 0.0125 * i as f64;
            l.add_odometry(OdometrySample {
                time: t0,
                pose: Pose2::new(2.0 * t0, 0.0, 0.0),
            });
        }
        let (mut x, mut t, mut k) = (0.0, 0.0, 0);
        while t < secs {
            t = 0.0125 * k as f64;
            let v = if t < 1.0 {
                2.0
            } else {
                (2.0 + accel * (t - 1.0)).min(6.0)
            };
            if k > 0 {
                x += v * 0.0125;
            }
            l.add_odometry(OdometrySample {
                time: t,
                pose: Pose2::new(x, 0.0, 0.0),
            });
            if k % 2 == 0 {
                l.add_scan(&scan_at(&walls, &Pose2::new(x, 0.0, 0.0), t));
            }
            k += 1;
        }
        (l, t)
    }

    /// With `along_slip_coef`, the pin's bound grows with the range of the wheel's w²/2 since the
    /// pin:
    /// after an acceleration from 2 to 6 m/s (J ≈ (6² − 2²)/2 = 16 m²/s²) a 0.4 m along-track near
    /// result that the bound without slip refuses is confirmed; at constant speed (J ≈ 0) the bound
    /// and the refusal are those of the option off.
    #[test]
    fn slip_term_widens_the_bound_only_after_acceleration() {
        let near = |l: &mut Localizer, t: f64, dx: f64| {
            let est = l.last.unwrap().1;
            let aux = l.search_aux(t);
            let local = l
                .local
                .extrapolator
                .as_ref()
                .unwrap()
                .last_pose()
                .unwrap()
                .1;
            let d = l.decide(
                est.compose(&Pose2::new(dx, 0.0, 0.0)),
                est,
                local,
                Some(aux),
            );
            (d, aux)
        };
        // Accelerated: off refuses, on confirms.
        let (mut off, t) = drive_accel(4.0, 0.0, 2.0);
        let (d_off, a_off) = near(&mut off, t, 0.4);
        let pin = a_off.pin.expect("pinned");
        assert!(pin.slip_j > 12.0 && pin.slip_j < 20.0, "{pin:?}");
        assert!(3.0 * a_off.pin_sigma_m < 0.4, "{}", a_off.pin_sigma_m);
        assert_eq!(d_off, Decision::Refuse);
        let (mut on, t) = drive_accel(4.0, 0.0107, 2.0);
        let (d_on, a_on) = near(&mut on, t, 0.4);
        let s_exp = a_off.pin_sigma_m.hypot(0.0107 * a_on.pin.unwrap().slip_j);
        assert!(
            (a_on.pin_sigma_m - s_exp).abs() < 1e-9,
            "{} {s_exp}",
            a_on.pin_sigma_m
        );
        assert!(3.0 * a_on.pin_sigma_m > 0.4, "{}", a_on.pin_sigma_m);
        assert_eq!(d_on, Decision::Confirm);
        // A far along-track look-alike is still refused.
        let (d_far, _) = near(&mut on, t, 2.8);
        assert_eq!(d_far, Decision::Refuse);
        // Constant speed: no slip term, the same bound and decision as off.
        let (mut c_off, t) = drive_accel(0.0, 0.0, 2.0);
        let (d1, a1) = near(&mut c_off, t, 0.4);
        let (mut c_on, t) = drive_accel(0.0, 0.0107, 2.0);
        let (d2, a2) = near(&mut c_on, t, 0.4);
        assert!(a2.pin.unwrap().slip_j < 0.5, "{:?}", a2.pin);
        assert!(
            (a1.pin_sigma_m - a2.pin_sigma_m).abs() < 2e-3,
            "{} {}",
            a1.pin_sigma_m,
            a2.pin_sigma_m
        );
        assert_eq!((d1, d2), (Decision::Refuse, Decision::Refuse));
    }

    /// Without a slip gate the wheel is not monitored: the guard never refuses.
    #[test]
    fn no_slip_gate_no_refusal() {
        let (mut l, t) = drive(true, 10.0, false);
        l.options.slip_gate = None;
        let est = l.last.unwrap().1;
        let aux = l.search_aux(t);
        let c = l.along_check(&est.compose(&Pose2::new(2.8, 0.0, 0.0)), &est, Some(&aux));
        assert!(!c.pinned && !c.refuse, "{c:?}");
    }
}
