//! The search behind kudio's `f0`, pYIN's.

use std::num::TryFromIntError;

/// The moves of the model, in logarithms: for each pitch the *width* it can be
/// come to from, around it, when voicing goes on and when it begins or ends.
/// *never* is what a move further than that costs.
pub struct Moves<'a> {
    pub same: &'a [f64],
    pub other: &'a [f64],
    pub width: usize,
    pub never: f64,
}

/// The loop of `_Search.push` in `kudio/core/_yin.py`, for every frame but a
/// clip's first. *value* is the states as the last frame left them, voiced and
/// unvoiced, with -inf over the half of a band on either side of each, and is
/// left as of the last frame here. *back* gets where in its band each state was
/// come to from, `2 * width` for a move from the best state there was, and
/// *jump* which state that was.
///
/// Every sum is taken as numpy takes it, the value and the move first and the
/// frame after, and of two as good the first is kept, so the course comes out
/// the same to the bit. kudio gives it nothing that is NaN.
pub fn push<C: TryFrom<usize, Error = TryFromIntError>>(
    moves: &Moves,
    value: &mut [f64],
    voiced: &[f64],
    unvoiced: &[f64],
    back: &mut [C],
    jump: &mut [i32],
) {
    let width = moves.width;
    let reach = width / 2;
    let stride = value.len() / 2;
    let n = stride - 2 * reach;
    let (on, off) = value.split_at_mut(stride);
    let mut best = vec![0.0; 2 * n];
    let mut sums = vec![0.0; 2 * width];
    let frames = voiced.chunks_exact(n).zip(unvoiced);
    for ((seen, silent), (back, jump)) in frames.zip(back.chunks_exact_mut(2 * n).zip(jump)) {
        best[..n].copy_from_slice(&on[reach..reach + n]);
        best[n..].copy_from_slice(&off[reach..reach + n]);
        let top = first_largest(&best);
        let floor = best[top] + moves.never;
        for (state, (best, back)) in best.iter_mut().zip(back).enumerate() {
            let k = state % n;
            let (from_on, from_off) = if state < n {
                (moves.same, moves.other)
            } else {
                (moves.other, moves.same)
            };
            let (left, right) = sums.split_at_mut(width);
            add(left, &on[k..k + width], &from_on[k * width..][..width]);
            add(right, &off[k..k + width], &from_off[k * width..][..width]);
            let mut code = first_largest(&sums);
            *best = sums[code];
            // the first of two as good, as everywhere; reach is added to both
            // sides, so that neither goes below 0
            let from = k + code % width + code / width * n;
            if *best < floor || (*best == floor && top + reach < from) {
                (code, *best) = (2 * width, floor);
            }
            *back = C::try_from(code).expect("back takes every code of the band");
        }
        *jump = top as i32;
        add(&mut on[reach..reach + n], seen, &best[..n]);
        for (v, best) in off[reach..reach + n].iter_mut().zip(&best[n..]) {
            *v = silent + best;
        }
    }
}

fn add(out: &mut [f64], a: &[f64], b: &[f64]) {
    for (out, (a, b)) in out.iter_mut().zip(a.iter().zip(b)) {
        *out = a + b;
    }
}

/// Where the first of the largest numbers is. Both passes go by eights, which
/// the compiler makes vectors of: with the second going one number at a time
/// the whole loop took 30% longer.
fn first_largest(x: &[f64]) -> usize {
    let eights = x.chunks_exact(8);
    let rest = eights.remainder();
    let mut top = [f64::NEG_INFINITY; 8];
    for eight in eights {
        for (top, &x) in top.iter_mut().zip(eight) {
            *top = if x > *top { x } else { *top };
        }
    }
    let top = top
        .iter()
        .chain(rest)
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let has = |eight: &[f64]| eight.iter().fold(false, |found, &x| found | (x == top));
    let first = x.chunks(8).position(has).expect("no NaN") * 8;
    first + x[first..].iter().position(|&x| x == top).expect("has it")
}
