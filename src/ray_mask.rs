//! Exact sub-pixel ray traversal (`mapping/internal/2d/ray_to_pixel_mask.cc`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use crate::grid::Cell;

/// All cells touched by the segment between two points given at `subpixel_scale` times the
/// grid resolution. Coordinates must be non-negative.
pub fn ray_to_pixel_mask(begin: Cell, end: Cell, subpixel_scale: i32, out: &mut Vec<Cell>) {
    out.clear();
    if begin[0] > end[0] {
        return ray_to_pixel_mask(end, begin, subpixel_scale, out);
    }
    debug_assert!(begin[0] >= 0 && begin[1] >= 0 && end[1] >= 0);
    let s = subpixel_scale;
    let push = |out: &mut Vec<Cell>, c: Cell| {
        if out.last() != Some(&c) {
            out.push(c);
        }
    };
    if begin[0] / s == end[0] / s {
        let mut cur = [begin[0] / s, begin[1].min(end[1]) / s];
        out.push(cur);
        let end_y = begin[1].max(end[1]) / s;
        while cur[1] <= end_y {
            push(out, cur);
            cur[1] += 1;
        }
        return;
    }
    let dx = (end[0] - begin[0]) as i64;
    let dy = (end[1] - begin[1]) as i64;
    let denominator = 2 * s as i64 * dx;
    let mut cur = [begin[0] / s, begin[1] / s];
    out.push(cur);
    let mut sub_y = (2 * (begin[1] % s) as i64 + 1) * dx;
    let first_pixel = (2 * s - 2 * (begin[0] % s) - 1) as i64;
    let last_pixel = (2 * (end[0] % s) + 1) as i64;
    let end_x = begin[0].max(end[0]) / s;
    sub_y += dy * first_pixel;
    if dy > 0 {
        loop {
            push(out, cur);
            while sub_y > denominator {
                sub_y -= denominator;
                cur[1] += 1;
                push(out, cur);
            }
            cur[0] += 1;
            if sub_y == denominator {
                sub_y -= denominator;
                cur[1] += 1;
            }
            if cur[0] == end_x {
                break;
            }
            sub_y += dy * 2 * s as i64;
        }
        sub_y += dy * last_pixel;
        push(out, cur);
        while sub_y > denominator {
            sub_y -= denominator;
            cur[1] += 1;
            push(out, cur);
        }
        debug_assert_eq!(cur[1], end[1] / s);
        return;
    }
    loop {
        push(out, cur);
        while sub_y < 0 {
            sub_y += denominator;
            cur[1] -= 1;
            push(out, cur);
        }
        cur[0] += 1;
        if sub_y == 0 {
            sub_y += denominator;
            cur[1] -= 1;
        }
        if cur[0] == end_x {
            break;
        }
        sub_y += dy * 2 * s as i64;
    }
    sub_y += dy * last_pixel;
    push(out, cur);
    while sub_y < 0 {
        sub_y += denominator;
        cur[1] -= 1;
        push(out, cur);
    }
    debug_assert_eq!(cur[1], end[1] / s);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_cell_and_lines() {
        let mut v = Vec::new();
        ray_to_pixel_mask([1, 1], [1, 1], 1, &mut v);
        assert_eq!(v, vec![[1, 1]]);
        ray_to_pixel_mask([1, 1], [4, 1], 1, &mut v);
        assert_eq!(v, vec![[1, 1], [2, 1], [3, 1], [4, 1]]);
        ray_to_pixel_mask([1, 1], [1, 4], 1, &mut v);
        assert_eq!(v, vec![[1, 1], [1, 2], [1, 3], [1, 4]]);
        // Cartographer's ray_to_pixel_mask_test: diagonal at scale 1.
        ray_to_pixel_mask([1, 1], [3, 3], 1, &mut v);
        assert_eq!(v, vec![[1, 1], [2, 2], [3, 3]]);
        ray_to_pixel_mask([1, 3], [3, 1], 1, &mut v);
        assert_eq!(v, vec![[1, 3], [2, 2], [3, 1]]);
        ray_to_pixel_mask([1, 1], [2, 5], 1, &mut v);
        assert_eq!(v, vec![[1, 1], [1, 2], [1, 3], [2, 3], [2, 4], [2, 5]]);
    }

    #[test]
    fn subpixel_ray_touches_all_cells() {
        let mut v = Vec::new();
        // From cell (0,0) centre to cell (2,1) centre at scale 1000.
        ray_to_pixel_mask([500, 500], [2500, 1500], 1000, &mut v);
        assert_eq!(v.first(), Some(&[0, 0]));
        assert_eq!(v.last(), Some(&[2, 1]));
        for w in v.windows(2) {
            let d = (w[1][0] - w[0][0]).abs() + (w[1][1] - w[0][1]).abs();
            assert_eq!(d, 1, "4-connected: {v:?}");
        }
    }
}
