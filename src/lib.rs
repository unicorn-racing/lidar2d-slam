//! unicorn-slam: 2D lidar SLAM and localization.
//!
//! A Rust port of Cartographer's 2D pipeline (Apache-2.0, Copyright 2016 The Cartographer
//! Authors; see `NOTICE` and `docs/slam/SURVEY.md`) with its own nonlinear solvers (no Ceres),
//! plus localization improvements measured in `docs/slam/RESULTS.md`.

pub mod extrapolator;
pub mod floor;
pub mod geometry;
pub mod graph;
pub mod grid;
pub mod imu_tracker;
pub mod inserter;
pub mod io;
pub mod local;
pub mod localization;
pub mod mapping;
pub mod motion_filter;
pub mod probability;
pub mod range_data;
pub mod ray_mask;
pub mod scan_matching;
pub mod submap;
pub mod voxel;

pub use geometry::Pose2;
