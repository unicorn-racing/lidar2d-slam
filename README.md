<!-- ur-header:start -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-light.png" alt="UNICORN Racing" width="150">
  </picture>
</p>

<h1 align="center">lidar2d-slam</h1>

<p align="center"><b>2D lidar SLAM and localization in Rust: Cartographer 2D, ported and measured</b></p>

<p align="center">
  <img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2ED47A?style=flat-square">
  <img alt="Rust: stable" src="https://img.shields.io/badge/Rust-stable-B7410E?style=flat-square&logo=rust&logoColor=white">
  <img alt="ROS: not needed" src="https://img.shields.io/badge/ROS-not%20needed-2ED47A?style=flat-square">
  <img alt="crate: unicorn-slam" src="https://img.shields.io/badge/crate-unicorn--slam-6E8BFF?style=flat-square">
</p>

<p align="center"><sub><a href="https://github.com/unicorn-racing/racestack">racestack</a> · <a href="https://github.com/unicorn-racing/ur-pit">ur-pit</a> · <b>lidar2d-slam</b> · <a href="https://github.com/unicorn-racing/ur-isaac">ur-isaac</a> · <a href="https://github.com/unicorn-racing/ur-sim-assets">ur-sim-assets</a> · <a href="https://github.com/unicorn-racing/sim2real">sim2real</a> · <a href="https://github.com/unicorn-racing/docs">docs</a></sub></p>

<p align="center">
  <img src="docs/img/mapping.gif" alt="a map being built during one lap" width="100%">
</p>

<p align="center"><sub>one simulated lap on map <code>f</code> (40 Hz 2D lidar with noise): the map as the SLAM builds it</sub></p>

<table>
<tr>
<td width="33%" valign="top">

**🗺️ Mapping**<br>
Submaps, scan matching and a pose graph on a worker thread: the scan callback never waits for optimization.

</td>
<td width="33%" valign="top">

**📍 Localization**<br>
On a frozen <code>.pbstream</code> or ROS map, with relocalization and slip-aware odometry for real cars.

</td>
<td width="33%" valign="top">

**🔁 Cartographer parity**<br>
Tested against Cartographer's own output on the same input (<code>tests/cartographer_parity.rs</code>).

</td>
</tr>
</table>

<!-- ur-header:end -->

2D lidar SLAM and localization in Rust: a port of Cartographer 2D plus measured improvements
(crate name `unicorn-slam`). Part of the UNICORN Racing stack.

- Used as a git submodule of `unicorn-racing/racestack` at `crates/unicorn-slam`.
- Licensed under the Apache License 2.0 (`LICENSE`). Contains code ported from Cartographer (Apache-2.0), translated to Rust and modified; see `NOTICE`.

## Install and build

### With an agent

```text
Clone https://github.com/unicorn-racing/lidar2d-slam, read README.md, build it on this machine following
"Install and build -> By hand", and run the tests.
```

The agent installs Rust if needed, builds the crate and runs `cargo test`.

### By hand

```bash
git clone https://github.com/unicorn-racing/lidar2d-slam && cd lidar2d-slam
cargo build --release
cargo test
```

One test (`tests/pbstream_f.rs`) reads a map from the original stack checkout next to the
workspace; it needs that checkout to be present.
