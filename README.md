# lidar2d-slam-rs

2D lidar SLAM and localization in Rust: a port of Cartographer 2D plus measured improvements
(crate name `unicorn-slam`). Part of the UNICORN Racing stack.

- Builds on its own: `cargo build --release`, `cargo test`.
- Used as a git submodule of `unicorn-racing/racestack-rs` at `crates/unicorn-slam`.
- Contains code ported from Cartographer (Apache-2.0). See `NOTICE`.

One test (`tests/pbstream_f.rs`) reads a map from the original stack checkout next to the
workspace; it needs that checkout to be present.
