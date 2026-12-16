//! The pooling behind kudio's min C_llr.

/// The loop of `_pav_blocks` in `kudio/core/verification.py`: *hits* targets
/// among *sizes* trials for each distinct score, rising, merged until the share
/// of targets never falls from one block to the next. Returns the two for the
/// blocks left.
///
/// Every merge takes one block away, so the loop is done within two steps a
/// score. The shares are compared as fractions, and a product of two counts
/// can pass 64 bits from six billion trials on, so it is worked out in 128.
pub fn pool(hits: &[i64], sizes: &[i64]) -> (Vec<i64>, Vec<i64>) {
    let (mut pooled_hits, mut pooled_sizes) = (Vec::new(), Vec::new());
    for (&t, &n) in hits.iter().zip(sizes) {
        let (mut t, mut n) = (t, n);
        while let (Some(&t0), Some(&n0)) = (pooled_hits.last(), pooled_sizes.last()) {
            if i128::from(t0) * i128::from(n) <= i128::from(t) * i128::from(n0) {
                break;
            }
            pooled_hits.pop();
            pooled_sizes.pop();
            t += t0;
            n += n0;
        }
        pooled_hits.push(t);
        pooled_sizes.push(n);
    }
    (pooled_hits, pooled_sizes)
}
