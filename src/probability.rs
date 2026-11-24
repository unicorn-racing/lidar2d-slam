//! Probability and correspondence-cost value tables
//! (`cartographer/mapping/probability_values.{h,cc}`).
// Ported from Cartographer (Apache-2.0), Copyright 2016 The Cartographer Authors.

use std::sync::OnceLock;

pub const MIN_PROBABILITY: f32 = 0.1;
pub const MAX_PROBABILITY: f32 = 1.0 - MIN_PROBABILITY;
pub const MIN_CORRESPONDENCE_COST: f32 = 1.0 - MAX_PROBABILITY;
pub const MAX_CORRESPONDENCE_COST: f32 = 1.0 - MIN_PROBABILITY;
pub const UNKNOWN_VALUE: u16 = 0;
pub const UPDATE_MARKER: u16 = 1 << 15;
const VALUE_COUNT: usize = 32768;

/// `common::RoundToInt(float)` = `std::lround`: round half away from zero.
#[inline]
pub fn round_to_int_f32(x: f32) -> i32 {
    x.round() as i32
}

#[inline]
pub fn round_to_int(x: f64) -> i32 {
    x.round() as i32
}

#[inline]
pub fn odds(p: f32) -> f32 {
    p / (1.0 - p)
}

#[inline]
pub fn probability_from_odds(o: f32) -> f32 {
    o / (o + 1.0)
}

#[inline]
fn bounded_float_to_value(v: f32, lo: f32, hi: f32) -> u16 {
    let value = round_to_int_f32((v.clamp(lo, hi) - lo) * (32766.0 / (hi - lo))) + 1;
    debug_assert!((1..=32767).contains(&value));
    value as u16
}

#[inline]
pub fn correspondence_cost_to_value(c: f32) -> u16 {
    bounded_float_to_value(c, MIN_CORRESPONDENCE_COST, MAX_CORRESPONDENCE_COST)
}

#[inline]
pub fn probability_to_value(p: f32) -> u16 {
    bounded_float_to_value(p, MIN_PROBABILITY, MAX_PROBABILITY)
}

fn slow_value_to_bounded_float(value: usize, unknown_result: f32, lo: f32, hi: f32) -> f32 {
    if value == UNKNOWN_VALUE as usize {
        return unknown_result;
    }
    let scale = (hi - lo) / (VALUE_COUNT as f32 - 2.0);
    value as f32 * scale + (lo - scale)
}

fn table(unknown_result: f32, lo: f32, hi: f32) -> Vec<f32> {
    // Repeated twice so values carrying the update marker convert too.
    (0..2 * VALUE_COUNT)
        .map(|i| slow_value_to_bounded_float(i % VALUE_COUNT, unknown_result, lo, hi))
        .collect()
}

pub fn value_to_probability_table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| table(MIN_PROBABILITY, MIN_PROBABILITY, MAX_PROBABILITY))
}

pub fn value_to_correspondence_cost_table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| {
        table(
            MAX_CORRESPONDENCE_COST,
            MIN_CORRESPONDENCE_COST,
            MAX_CORRESPONDENCE_COST,
        )
    })
}

#[inline]
pub fn value_to_correspondence_cost(v: u16) -> f32 {
    value_to_correspondence_cost_table()[v as usize]
}

#[inline]
pub fn value_to_probability(v: u16) -> f32 {
    value_to_probability_table()[v as usize]
}

/// `ComputeLookupTableToApplyCorrespondenceCostOdds`.
pub fn lookup_table_apply_correspondence_cost_odds(o: f32) -> Vec<u16> {
    let costs = value_to_correspondence_cost_table();
    let mut result = Vec::with_capacity(VALUE_COUNT);
    result.push(correspondence_cost_to_value(1.0 - probability_from_odds(o)) + UPDATE_MARKER);
    for &cost in costs.iter().take(VALUE_COUNT).skip(1) {
        result.push(
            correspondence_cost_to_value(1.0 - probability_from_odds(o * odds(1.0 - cost)))
                + UPDATE_MARKER,
        );
    }
    result
}

/// `ComputeLookupTableToApplyOdds` (probability-valued grids).
pub fn lookup_table_apply_odds(o: f32) -> Vec<u16> {
    let probs = value_to_probability_table();
    let mut result = Vec::with_capacity(VALUE_COUNT);
    result.push(probability_to_value(probability_from_odds(o)) + UPDATE_MARKER);
    for &p in probs.iter().take(VALUE_COUNT).skip(1) {
        result.push(probability_to_value(probability_from_odds(o * odds(p))) + UPDATE_MARKER);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_values() {
        for v in [1u16, 100, 16384, 32767] {
            let c = value_to_correspondence_cost(v);
            assert_eq!(correspondence_cost_to_value(c), v);
        }
        assert_eq!(value_to_correspondence_cost(0), MAX_CORRESPONDENCE_COST);
        assert_eq!(value_to_probability(0), MIN_PROBABILITY);
    }

    #[test]
    fn hit_table_moves_cost_down() {
        let hit = lookup_table_apply_correspondence_cost_odds(odds(0.55));
        // Unknown cell after a hit: P = 0.55 -> cost 0.45.
        let c = value_to_correspondence_cost(hit[0] - UPDATE_MARKER);
        assert!((c - 0.45).abs() < 1e-4, "{c}");
        let v = correspondence_cost_to_value(0.5);
        assert!(value_to_correspondence_cost(hit[v as usize] - UPDATE_MARKER) < 0.5);
    }
}
