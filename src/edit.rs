//! The table behind kudio's word and character error rates.

/// How many cells go by between two calls of `stop`. They take 0.03 to 0.1 s on
/// an i5-13600K, the longer the less the next token can be guessed.
const CELLS: usize = 100_000_000;

/// `_cost_python` of `kudio/core/wer.py`: the lowest cost of aligning *a* with
/// *b*, a hit costing -1 and every substitution, deletion and insertion
/// *weight*. Where the two tokens match the diagonal is taken without
/// comparing, as there.
///
/// No cell is above `weight * max(a.len(), b.len())`. At kudio's weight, the
/// shorter side's length plus 1, an i64 holds that for a pair of three billion
/// tokens a side, where an i32 would stop at 46,340.
///
/// The table grows with the product of the two lengths, and a pair of 100,000
/// tokens takes seconds. After the row that completes another [`CELLS`] cells
/// `stop` is called, and an error from it ends the loop.
pub fn cost<E>(
    a: &[i64],
    b: &[i64],
    weight: i64,
    mut stop: impl FnMut() -> Result<(), E>,
) -> Result<i64, E> {
    let mut row: Vec<i64> = (0..=b.len() as i64).map(|j| j * weight).collect();
    let mut cells = 0;
    for (i, x) in (1..).zip(a) {
        let mut diag = row[0];
        let mut left = i * weight;
        row[0] = left;
        for (y, cell) in b.iter().zip(&mut row[1..]) {
            let up = *cell;
            left = if x == y {
                diag - 1
            } else {
                diag.min(up).min(left) + weight
            };
            *cell = left;
            diag = up;
        }
        cells += b.len();
        if cells >= CELLS {
            cells = 0;
            stop()?;
        }
    }
    Ok(row[b.len()])
}
