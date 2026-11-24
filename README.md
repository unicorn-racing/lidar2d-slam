# lidar2d-slam

2D lidar SLAM and localization in Rust: a port of Cartographer 2D plus measured improvements
(crate name `unicorn-slam`). Part of the UNICORN Racing stack.

- Builds on its own: `cargo build --release`, `cargo test`.
- Used as a git submodule of `unicorn-racing/racestack` at `crates/unicorn-slam`.
- Licensed under the Apache License 2.0 (`LICENSE`). Contains code ported from Cartographer (Apache-2.0), translated to Rust and modified; see `NOTICE`.

One test (`tests/pbstream_f.rs`) reads a map from the original stack checkout next to the
workspace; it needs that checkout to be present.
