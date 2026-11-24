//! Sparse symmetric positive-definite solver on 3×3 blocks: greedy minimum-degree ordering,
//! symbolic block fill, block Cholesky. Sized for pose graphs (10^3–10^4 poses).
//! Own implementation (Konolige et al. 2010 solve SPA with a sparse Cholesky; we follow the
//! paper's idea, not any library's code).
#![allow(clippy::needless_range_loop)] // small fixed-size matrix arithmetic

use std::collections::{BTreeMap, BTreeSet};

pub type B3 = [[f64; 3]; 3];

pub fn badd(a: &mut B3, b: &B3) {
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] += b[i][j];
        }
    }
}

fn bmul_t(a: &B3, b: &B3) -> B3 {
    // a * b^T
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[j][0] + a[i][1] * b[j][1] + a[i][2] * b[j][2];
        }
    }
    r
}

/// Lower Cholesky of a 3×3 SPD block.
fn chol3(a: &B3) -> Option<B3> {
    let mut l = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let mut s = a[i][j];
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    Some(l)
}

/// Solves `X * L^T = B` for X (L lower triangular): X = B L^{-T}.
fn solve_right_lt(b: &B3, l: &B3) -> B3 {
    let mut x = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut s = b[r][c];
            for k in 0..c {
                s -= x[r][k] * l[c][k];
            }
            x[r][c] = s / l[c][c];
        }
    }
    x
}

/// Block-sparse symmetric matrix (lower triangle stored as (row >= col)) plus the solve.
#[derive(Default, Clone)]
pub struct BlockMatrix {
    pub n: usize,
    pub diag: Vec<B3>,
    /// (i, j) with i > j → block A_ij.
    pub off: BTreeMap<(usize, usize), B3>,
}

impl BlockMatrix {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            diag: vec![[[0.0; 3]; 3]; n],
            off: BTreeMap::new(),
        }
    }

    /// Adds `b` to block (i, j) (and implicitly its transpose).
    pub fn add(&mut self, i: usize, j: usize, b: &B3) {
        if i == j {
            badd(&mut self.diag[i], b);
        } else if i > j {
            badd(self.off.entry((i, j)).or_insert([[0.0; 3]; 3]), b);
        } else {
            let t = [
                [b[0][0], b[1][0], b[2][0]],
                [b[0][1], b[1][1], b[2][1]],
                [b[0][2], b[1][2], b[2][2]],
            ];
            badd(self.off.entry((j, i)).or_insert([[0.0; 3]; 3]), &t);
        }
    }

    /// Greedy minimum-degree elimination order on the block graph.
    fn ordering(&self) -> Vec<usize> {
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); self.n];
        for &(i, j) in self.off.keys() {
            adj[i].insert(j);
            adj[j].insert(i);
        }
        let mut alive = vec![true; self.n];
        let mut heap: BTreeSet<(usize, usize)> = (0..self.n).map(|v| (adj[v].len(), v)).collect();
        let mut order = Vec::with_capacity(self.n);
        while let Some(&(deg, v)) = heap.iter().next() {
            heap.remove(&(deg, v));
            if !alive[v] || deg != adj[v].len() {
                continue;
            }
            alive[v] = false;
            order.push(v);
            let nb: Vec<usize> = adj[v].iter().copied().collect();
            for &a in &nb {
                heap.remove(&(adj[a].len(), a));
                adj[a].remove(&v);
            }
            for x in 0..nb.len() {
                for y in x + 1..nb.len() {
                    let (a, b) = (nb[x], nb[y]);
                    adj[a].insert(b);
                    adj[b].insert(a);
                }
            }
            for &a in &nb {
                heap.insert((adj[a].len(), a));
            }
            adj[v].clear();
        }
        order
    }

    /// Solves `A x = b` (b, x as 3-vectors per block). Returns None if not SPD.
    pub fn solve(&self, b: &[[f64; 3]]) -> Option<Vec<[f64; 3]>> {
        let n = self.n;
        let order = self.ordering();
        let mut pos = vec![0usize; n];
        for (k, &v) in order.iter().enumerate() {
            pos[v] = k;
        }
        // Permuted lower matrix, column-wise: cols[j] = map row -> block (row > j).
        let mut cols: Vec<BTreeMap<usize, B3>> = vec![BTreeMap::new(); n];
        let mut diag = vec![[[0.0; 3]; 3]; n];
        for v in 0..n {
            diag[pos[v]] = self.diag[v];
        }
        for (&(i, j), blk) in &self.off {
            let (pi, pj) = (pos[i], pos[j]);
            if pi > pj {
                cols[pj].insert(pi, *blk);
            } else {
                let t = [
                    [blk[0][0], blk[1][0], blk[2][0]],
                    [blk[0][1], blk[1][1], blk[2][1]],
                    [blk[0][2], blk[1][2], blk[2][2]],
                ];
                cols[pi].insert(pj, t);
            }
        }
        // Right-looking block Cholesky with fill.
        let mut ldiag = vec![[[0.0; 3]; 3]; n];
        for j in 0..n {
            let l = chol3(&diag[j])?;
            ldiag[j] = l;
            let col: Vec<(usize, B3)> = std::mem::take(&mut cols[j])
                .into_iter()
                .map(|(r, b)| (r, solve_right_lt(&b, &l)))
                .collect();
            for a in 0..col.len() {
                let (ra, la) = col[a];
                // diagonal update
                let u = bmul_t(&la, &la);
                for x in 0..3 {
                    for y in 0..3 {
                        diag[ra][x][y] -= u[x][y];
                    }
                }
                for &(rb, lb) in col.iter().skip(a + 1) {
                    // rb > ra: block (rb, ra) -= lb la^T
                    let u = bmul_t(&lb, &la);
                    let e = cols[ra].entry(rb).or_insert([[0.0; 3]; 3]);
                    for x in 0..3 {
                        for y in 0..3 {
                            e[x][y] -= u[x][y];
                        }
                    }
                }
            }
            cols[j] = col.into_iter().collect();
        }
        // Forward: L y = b (permuted).
        let mut y = vec![[0.0; 3]; n];
        for v in 0..n {
            y[pos[v]] = b[v];
        }
        for j in 0..n {
            let l = &ldiag[j];
            let mut s = y[j];
            for r in 0..3 {
                for k in 0..r {
                    s[r] -= l[r][k] * s[k];
                }
                s[r] /= l[r][r];
            }
            y[j] = s;
            for (&r, lb) in &cols[j] {
                for x in 0..3 {
                    y[r][x] -= lb[x][0] * s[0] + lb[x][1] * s[1] + lb[x][2] * s[2];
                }
            }
        }
        // Backward: L^T x = y.
        for j in (0..n).rev() {
            let mut s = y[j];
            for (&r, lb) in &cols[j] {
                for x in 0..3 {
                    s[x] -= lb[0][x] * y[r][0] + lb[1][x] * y[r][1] + lb[2][x] * y[r][2];
                }
            }
            let l = &ldiag[j];
            for r in (0..3).rev() {
                for k in r + 1..3 {
                    s[r] -= l[k][r] * s[k];
                }
                s[r] /= l[r][r];
            }
            y[j] = s;
        }
        let mut x = vec![[0.0; 3]; n];
        for v in 0..n {
            x[v] = y[pos[v]];
        }
        Some(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    #[test]
    fn solves_random_spd() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let n = 40;
        // Dense reference: A = J^T J + I from random sparse J.
        let dim = 3 * n;
        let mut dense = vec![vec![0.0; dim]; dim];
        let mut m = BlockMatrix::new(n);
        for _ in 0..120 {
            let (i, j) = (rng.gen_range(0..n), rng.gen_range(0..n));
            let mut ji = [[0.0; 3]; 3];
            let mut jj = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    ji[r][c] = rng.gen_range(-1.0..1.0);
                    jj[r][c] = rng.gen_range(-1.0..1.0);
                }
            }
            // residual r = Ji xi + Jj xj; H += [Ji Jj]^T [Ji Jj]
            let blocks = [(i, ji), (j, jj)];
            for &(a, ja) in &blocks {
                for &(b, jb) in &blocks {
                    let mut h = [[0.0; 3]; 3];
                    for x in 0..3 {
                        for y in 0..3 {
                            for k in 0..3 {
                                h[x][y] += ja[k][x] * jb[k][y];
                            }
                        }
                    }
                    if a >= b {
                        m.add(a, b, &h);
                    }
                    for x in 0..3 {
                        for y in 0..3 {
                            dense[3 * a + x][3 * b + y] += h[x][y];
                        }
                    }
                }
            }
        }
        for v in 0..n {
            let mut eye = [[0.0; 3]; 3];
            for k in 0..3 {
                eye[k][k] = 1.0;
                dense[3 * v + k][3 * v + k] += 1.0;
            }
            m.add(v, v, &eye);
        }
        let b: Vec<[f64; 3]> = (0..n).map(|_| [rng.gen(), rng.gen(), rng.gen()]).collect();
        let x = m.solve(&b).unwrap();
        for r in 0..dim {
            let mut s = 0.0;
            for c in 0..dim {
                s += dense[r][c] * x[c / 3][c % 3];
            }
            assert!((s - b[r / 3][r % 3]).abs() < 1e-9, "row {r}: {s}");
        }
    }
}
