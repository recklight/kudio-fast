//! The special functions the gain rules need.

/// E1(x) for x > 0, as scipy computes it: specfun's E1XB, with *euler* the
/// constant the scipy in use takes for Euler's gamma. scipy 1.15 and later
/// (xsf) use the double nearest it, 0.5772156649015329; specfun wrote
/// 0.5772156649015328, which scipy kept until then, and that one ulp moves E1
/// near x = 1 by up to 8 ulps. exp and ln are the C library's here; where
/// scipy's are not, as in the Windows wheels of scipy 1.13.1 and 1.10.1, E1
/// comes out up to 2 ulps apart.
pub fn exp1(x: f64, euler: f64) -> f64 {
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x <= 1.0 {
        let mut e1 = 1.0;
        let mut r = 1.0;
        for k in 1..26 {
            let kf = k as f64;
            r = -r * kf * x / ((kf + 1.0) * (kf + 1.0));
            e1 += r;
            if r.abs() <= e1.abs() * 1e-15 {
                break;
            }
        }
        return -euler - x.ln() + x * e1;
    }
    let m = 20 + (80.0 / x) as i64;
    let mut t0 = 0.0;
    let mut k = m;
    while k > 0 {
        let kf = k as f64;
        t0 = kf / (1.0 + kf / (x + t0));
        k -= 1;
    }
    let t = 1.0 / (x + t0);
    (-x).exp() * t
}

/// `exp1` of every element of *x* into *out*, four at a time.
///
/// Each value goes through exactly the steps `exp1` takes for it, so the
/// results are the same to the bit. What changes is the schedule: the series
/// and the continued fraction are chains of dependent divisions, and four
/// chains side by side keep the divider busy where one leaves it waiting.
pub fn exp1_into(x: &[f64], euler: f64, out: &mut [f64]) {
    let n = x.len();
    let mut i = 0;
    while i + 4 <= n {
        exp1_x4(&x[i..i + 4], euler, &mut out[i..i + 4]);
        i += 4;
    }
    for j in i..n {
        out[j] = exp1(x[j], euler);
    }
}

#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "`!(a <= b)` rather than `a > b`, so that a NaN keeps going as it does in `exp1`"
)]
fn exp1_x4(x: &[f64], euler: f64, out: &mut [f64]) {
    let mut series = [false; 4];
    let mut fraction = [false; 4];
    let mut m = [0i64; 4];
    for j in 0..4 {
        if x[j] == 0.0 {
            out[j] = f64::INFINITY;
        } else if x[j] <= 1.0 {
            series[j] = true;
        } else if x[j] > 1.0 {
            fraction[j] = true;
            m[j] = 20 + (80.0 / x[j]) as i64;
        } else {
            out[j] = exp1(x[j], euler); // NaN
        }
    }

    if series.iter().any(|&s| s) {
        let mut e1 = [1.0f64; 4];
        let mut r = [1.0f64; 4];
        let mut going = series;
        for k in 1..26 {
            let kf = k as f64;
            // every lane computes, the lanes still going keep it: no branch
            // inside, so the four divisions can go out as one vector
            for j in 0..4 {
                let step = -r[j] * kf * x[j] / ((kf + 1.0) * (kf + 1.0));
                let sum = e1[j] + step;
                let keep = going[j];
                r[j] = if keep { step } else { r[j] };
                e1[j] = if keep { sum } else { e1[j] };
                going[j] = keep && !(step.abs() <= sum.abs() * 1e-15);
            }
            if !going.iter().any(|&g| g) {
                break;
            }
        }
        for j in 0..4 {
            if series[j] {
                out[j] = -euler - x[j].ln() + x[j] * e1[j];
            }
        }
    }

    if fraction.iter().any(|&f| f) {
        let top = (0..4).filter(|&j| fraction[j]).map(|j| m[j]).max().unwrap();
        let mut t0 = [0.0f64; 4];
        let mut k = top;
        while k > 0 {
            let kf = k as f64;
            for j in 0..4 {
                let step = kf / (1.0 + kf / (x[j] + t0[j]));
                t0[j] = if fraction[j] && k <= m[j] {
                    step
                } else {
                    t0[j]
                };
            }
            k -= 1;
        }
        for j in 0..4 {
            if fraction[j] {
                let t = 1.0 / (x[j] + t0[j]);
                out[j] = (-x[j]).exp() * t;
            }
        }
    }
}

/// The largest |x| AMOS takes, half the largest 32-bit integer. Past it scipy's
/// `ive` returns NaN, from 1.13 on; 1.10.1 still takes x up to 2^30.
const AMOS_LIMIT: f64 = 1073741823.5;

/// More terms than either series takes for an x in range: the longest runs are
/// 35 terms of the power series at x = 20 and 27 of the asymptotic one just
/// past 20, over 400000 points from 0 to `AMOS_LIMIT`. No number reaches it;
/// it is there so that the loops end whatever comes in.
const MOST_TERMS: u32 = 100;

/// exp(-|x|) I_nu(x) for nu 0 or 1: the power series up to 20, the asymptotic
/// one past it. Against values worked out to 60 digits, on every twentieth
/// point of the test grids, this is within 9 ulps; scipy's `ive` goes through
/// AMOS, within 5 except for I1 under 1, where it is up to 27 ulps off. So the
/// two differ by up to 31 ulps there and 13 elsewhere. As in scipy, I0 is even
/// and I1 odd, and NaN, the infinities and anything past `AMOS_LIMIT` give NaN.
pub fn ive(nu: u32, x: f64) -> f64 {
    // both series start from the first term of I0 or I1, and only those; the
    // Python entry refuses any other order before it gets here
    debug_assert!(nu <= 1, "ive: no order {nu}");
    let ax = x.abs();
    if ax.is_nan() || ax > AMOS_LIMIT {
        return f64::NAN;
    }
    let value = if ax <= 20.0 {
        let q = 0.25 * ax * ax;
        let (mut term, mut k) = if nu == 0 { (1.0, 0.0) } else { (0.5 * ax, 0.0) };
        let mut sum = term;
        for _ in 0..MOST_TERMS {
            k += 1.0;
            term *= q / (k * (k + nu as f64));
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        sum * (-ax).exp()
    } else {
        let mu = 4.0 * (nu * nu) as f64;
        let mut term = 1.0;
        let mut sum = 1.0;
        let mut k = 1.0;
        for _ in 0..MOST_TERMS {
            let next = -term * (mu - (2.0 * k - 1.0) * (2.0 * k - 1.0)) / (8.0 * k * ax);
            // the series diverges past its smallest term: stop before it grows
            if next.abs() >= term.abs() {
                break;
            }
            sum += next;
            if next.abs() <= sum.abs() * 1e-17 {
                break;
            }
            term = next;
            k += 1.0;
        }
        sum / (2.0 * std::f64::consts::PI * ax).sqrt()
    };
    if nu == 1 && x < 0.0 { -value } else { value }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_at_a_time_is_one_at_a_time() {
        let mut x: Vec<f64> = (0..4003)
            .map(|i| (i as f64 * 0.37).sin().abs() * 3.0)
            .collect();
        x.extend_from_slice(&[
            0.0,
            1.0,
            f64::NAN,
            1e-300,
            700.0,
            1.0 + f64::EPSILON,
            1.0 - f64::EPSILON / 2.0,
        ]);
        // xsf's constant is the double nearest the Euler constant, which std
        // has as EULER_GAMMA only from Rust 1.94; specfun's is the double just
        // below it
        let xsf: f64 = 0.5772156649015329;
        assert_eq!(xsf.next_down().to_string(), "0.5772156649015328");
        for euler in [xsf, xsf.next_down()] {
            let mut out = vec![0.0; x.len()];
            exp1_into(&x, euler, &mut out);
            for (v, got) in x.iter().zip(out.iter()) {
                let want = exp1(*v, euler);
                let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
                assert!(same, "x = {v}");
            }
        }
    }

    #[test]
    fn ive_gives_nan_where_scipy_does_and_comes_back_from_anything() {
        let past = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            AMOS_LIMIT.next_up(),
            2.0f64.powi(31),
            1e300,
            f64::MAX,
            -f64::MAX,
        ];
        let within = [
            0.0,
            5e-324,
            1e-300,
            0.5,
            20.0,
            20.0f64.next_up(),
            350.0,
            1e9,
            AMOS_LIMIT,
        ];
        for nu in [0, 1] {
            for x in past {
                assert!(ive(nu, x).is_nan(), "nu = {nu}, x = {x}");
            }
            for x in within {
                let (up, down) = (ive(nu, x), ive(nu, -x));
                assert!(up.is_finite() && up >= 0.0, "nu = {nu}, x = {x}");
                // I0 even, I1 odd
                assert_eq!(down, if nu == 0 { up } else { -up }, "nu = {nu}, x = {x}");
            }
            assert_eq!(ive(nu, 0.0), if nu == 0 { 1.0 } else { 0.0 });
        }
    }
}
