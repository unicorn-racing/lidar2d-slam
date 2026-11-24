//! Map limits and the 2D probability grid
//! (`mapping/2d/{map_limits.h, grid_2d.cc, probability_grid.cc}`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use crate::probability::*;

/// Upper bound on a grid's side (8192 cells = 410 m at 5 cm, larger than any track; 128 MB).
pub const MAX_CELLS_PER_SIDE: i32 = 8192;

/// Integer cell index `(x, y)`; note Cartographer's axes: x grows with *decreasing* world y,
/// y grows with *decreasing* world x (see `MapLimits::GetCellIndex`).
pub type Cell = [i32; 2];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MapLimits {
    pub resolution: f64,
    /// World coordinates of the max corner.
    pub max: [f64; 2],
    pub num_x: i32,
    pub num_y: i32,
}

impl MapLimits {
    pub fn new(resolution: f64, max: [f64; 2], num_x: i32, num_y: i32) -> Self {
        assert!(resolution > 0.0 && num_x > 0 && num_y > 0);
        Self {
            resolution,
            max,
            num_x,
            num_y,
        }
    }

    #[inline]
    pub fn cell_index(&self, p: [f32; 2]) -> Cell {
        [
            round_to_int((self.max[1] - p[1] as f64) / self.resolution - 0.5),
            round_to_int((self.max[0] - p[0] as f64) / self.resolution - 0.5),
        ]
    }

    #[inline]
    pub fn cell_center(&self, c: Cell) -> [f32; 2] {
        [
            (self.max[0] - self.resolution * (c[1] as f64 + 0.5)) as f32,
            (self.max[1] - self.resolution * (c[0] as f64 + 0.5)) as f32,
        ]
    }

    #[inline]
    pub fn contains(&self, c: Cell) -> bool {
        c[0] >= 0 && c[1] >= 0 && c[0] < self.num_x && c[1] < self.num_y
    }
}

/// Probability grid storing correspondence-cost values (1 - P) as `u16`.
#[derive(Debug, Clone)]
pub struct ProbabilityGrid {
    limits: MapLimits,
    cells: Vec<u16>,
    update_indices: Vec<usize>,
    /// Inclusive `(min_x, min_y, max_x, max_y)` of known cells.
    known_box: Option<[i32; 4]>,
}

impl ProbabilityGrid {
    pub fn new(limits: MapLimits) -> Self {
        Self {
            cells: vec![UNKNOWN_VALUE; (limits.num_x * limits.num_y) as usize],
            limits,
            update_indices: Vec::new(),
            known_box: None,
        }
    }

    /// Builds a grid from raw correspondence-cost values (e.g. a decoded `.pbstream`).
    pub fn from_cells(limits: MapLimits, cells: Vec<u16>, known_box: Option<[i32; 4]>) -> Self {
        assert_eq!(cells.len(), (limits.num_x * limits.num_y) as usize);
        Self {
            limits,
            cells,
            update_indices: Vec::new(),
            known_box,
        }
    }

    pub fn limits(&self) -> &MapLimits {
        &self.limits
    }

    pub fn cells(&self) -> &[u16] {
        &self.cells
    }

    pub fn known_box(&self) -> Option<[i32; 4]> {
        self.known_box
    }

    #[inline]
    fn flat(&self, c: Cell) -> usize {
        (c[0] + self.limits.num_x * c[1]) as usize
    }

    #[inline]
    fn extend_known(&mut self, c: Cell) {
        self.known_box = Some(match self.known_box {
            None => [c[0], c[1], c[0], c[1]],
            Some(b) => [
                b[0].min(c[0]),
                b[1].min(c[1]),
                b[2].max(c[0]),
                b[3].max(c[1]),
            ],
        });
    }

    /// Correspondence cost; outside the grid this is the maximum cost.
    #[inline]
    pub fn correspondence_cost(&self, c: Cell) -> f32 {
        if !self.limits.contains(c) {
            return MAX_CORRESPONDENCE_COST;
        }
        value_to_correspondence_cost(self.cells[self.flat(c)])
    }

    #[inline]
    pub fn probability(&self, c: Cell) -> f32 {
        if !self.limits.contains(c) {
            return MIN_PROBABILITY;
        }
        1.0 - value_to_correspondence_cost(self.cells[self.flat(c)])
    }

    #[inline]
    pub fn is_known(&self, c: Cell) -> bool {
        self.limits.contains(c) && self.cells[self.flat(c)] != UNKNOWN_VALUE
    }

    pub fn set_probability(&mut self, c: Cell, p: f32) {
        let i = self.flat(c);
        assert_eq!(self.cells[i], UNKNOWN_VALUE);
        self.cells[i] = correspondence_cost_to_value(1.0 - p);
        self.extend_known(c);
    }

    /// Applies an odds table unless the cell was already updated in this insertion.
    #[inline]
    pub fn apply_lookup_table(&mut self, c: Cell, table: &[u16]) -> bool {
        debug_assert_eq!(table.len(), UPDATE_MARKER as usize);
        let i = self.flat(c);
        let v = self.cells[i];
        if v >= UPDATE_MARKER {
            return false;
        }
        self.update_indices.push(i);
        self.cells[i] = table[v as usize];
        self.extend_known(c);
        true
    }

    pub fn finish_update(&mut self) {
        while let Some(i) = self.update_indices.pop() {
            debug_assert!(self.cells[i] >= UPDATE_MARKER);
            self.cells[i] -= UPDATE_MARKER;
        }
    }

    /// Doubles the grid (keeping it centred) until `p` is inside.
    pub fn grow_limits(&mut self, p: [f32; 2]) {
        assert!(self.update_indices.is_empty());
        while !self.limits.contains(self.limits.cell_index(p)) {
            if 2 * self.limits.num_x.max(self.limits.num_y) > MAX_CELLS_PER_SIDE {
                // A diverged pose would otherwise grow the grid without bound (not in
                // Cartographer); data outside is dropped by the inserter.
                return;
            }
            let xo = self.limits.num_x / 2;
            let yo = self.limits.num_y / 2;
            let r = self.limits.resolution;
            let nl = MapLimits::new(
                r,
                [
                    self.limits.max[0] + r * yo as f64,
                    self.limits.max[1] + r * xo as f64,
                ],
                2 * self.limits.num_x,
                2 * self.limits.num_y,
            );
            let stride = nl.num_x as usize;
            let offset = xo as usize + stride * yo as usize;
            let mut nc = vec![UNKNOWN_VALUE; (nl.num_x * nl.num_y) as usize];
            for i in 0..self.limits.num_y as usize {
                for j in 0..self.limits.num_x as usize {
                    nc[offset + j + i * stride] = self.cells[j + i * self.limits.num_x as usize];
                }
            }
            self.cells = nc;
            self.limits = nl;
            if let Some(b) = &mut self.known_box {
                b[0] += xo;
                b[2] += xo;
                b[1] += yo;
                b[3] += yo;
            }
        }
    }

    /// `ComputeCroppedGrid`: the smallest grid holding all known cells.
    pub fn cropped(&self) -> ProbabilityGrid {
        let (off, nx, ny) = match self.known_box {
            None => ([0, 0], 1, 1),
            Some(b) => ([b[0], b[1]], b[2] - b[0] + 1, b[3] - b[1] + 1),
        };
        let r = self.limits.resolution;
        let max = [
            self.limits.max[0] - r * off[1] as f64,
            self.limits.max[1] - r * off[0] as f64,
        ];
        let mut g = ProbabilityGrid::new(MapLimits::new(r, max, nx, ny));
        for y in 0..ny {
            for x in 0..nx {
                let src = [x + off[0], y + off[1]];
                if !self.is_known(src) {
                    continue;
                }
                g.set_probability([x, y], self.probability(src));
            }
        }
        g
    }
}
