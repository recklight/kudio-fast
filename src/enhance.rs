//! Noise trackers, decision-directed gain rules and spectral subtraction, each
//! the arithmetic of its counterpart in `kudio.enhance.spectral` in the same
//! order, so that the results can be held to kudio's bit for bit.

use crate::special::{exp1_into, ive};

pub const EPS: f64 = 1e-12;
const GAMMA_MAX: f64 = 1.0e4;
const XI_MIN: f64 = 0.0031622776601683794; // 10 ** (-25 / 10), as kudio writes it

/// One of kudio's three recursive noise trackers, by state.
pub enum Tracker {
    Mcra {
        ass: f64,
        ad: f64,
        ap: f64,
        delta: f64,
        window: usize,
        n: usize,
        state: Option<McraState>,
    },
    Initial {
        n_frames: usize,
        seen: usize,
        total: Vec<f64>,
        level: Vec<f64>,
    },
    Minimum {
        window: usize,
        bias: f64,
        smoothing: f64,
        running: Option<Vec<f64>>,
        history: Vec<Vec<f64>>,
        next: usize,
    },
}

/// "no frames", "1 frame", "4 frames", for the messages of [`Tracker::restore`].
fn several(n: usize, what: &str) -> String {
    match n {
        0 => format!("no {what}s"),
        1 => format!("1 {what}"),
        _ => format!("{n} {what}s"),
    }
}

/// The first of *arrays* that is not *bins* long, as "array 2 has 12 values".
fn misfit(arrays: &[Vec<f64>], bins: usize) -> Option<String> {
    let i = arrays.iter().position(|a| a.len() != bins)?;
    Some(format!(
        "array {i} has {}",
        several(arrays[i].len(), "value")
    ))
}

pub struct McraState {
    smoothed: Vec<f64>,
    p_min: Vec<f64>,
    p_tmp: Vec<f64>,
    speech: Vec<f64>,
    estimate: Vec<f64>,
}

impl Tracker {
    pub fn new(method: &str, p: &[f64]) -> Result<Tracker, String> {
        // kudio refuses a window under one frame before it gets here; called
        // directly, it would be a division by zero further on
        let window_at = match method {
            "mcra" => 4,
            "minimum" => 0,
            _ => usize::MAX,
        };
        if p.get(window_at).is_some_and(|w| w.is_nan() || *w < 1.0) {
            return Err(format!(
                "the {method} window is {} frames; it needs one at least",
                p[window_at]
            ));
        }
        match method {
            "mcra" if p.len() == 5 => Ok(Tracker::Mcra {
                ass: p[0],
                ad: p[1],
                ap: p[2],
                delta: p[3],
                window: p[4] as usize,
                n: 0,
                state: None,
            }),
            "initial" if p.len() == 1 => Ok(Tracker::Initial {
                n_frames: (p[0] as usize).max(1),
                seen: 0,
                total: Vec::new(),
                level: Vec::new(),
            }),
            "minimum" if p.len() == 3 => Ok(Tracker::Minimum {
                window: p[0] as usize,
                bias: p[1],
                smoothing: p[2],
                running: None,
                history: Vec::new(),
                next: 0,
            }),
            _ => Err(format!(
                "no noise tracker {method} with {} settings",
                p.len()
            )),
        }
    }

    /// `update(power)`, the estimate written into *out*.
    pub fn update(&mut self, power: &[f64], out: &mut [f64]) {
        match self {
            Tracker::Mcra {
                ass,
                ad,
                ap,
                delta,
                window,
                n,
                state,
            } => {
                let s = state.get_or_insert_with(|| McraState {
                    smoothed: power.to_vec(),
                    p_min: power.to_vec(),
                    p_tmp: power.to_vec(),
                    speech: vec![0.0; power.len()],
                    estimate: power.to_vec(),
                });
                let reset = *n != 0 && *n % *window == 0;
                for k in 0..power.len() {
                    let pw = power[k];
                    let sm = *ass * s.smoothed[k] + (1.0 - *ass) * pw;
                    s.smoothed[k] = sm;
                    if reset {
                        s.p_min[k] = np_min(s.p_tmp[k], sm);
                        s.p_tmp[k] = sm;
                    } else {
                        s.p_min[k] = np_min(s.p_min[k], sm);
                        s.p_tmp[k] = np_min(s.p_tmp[k], sm);
                    }
                    let indicator = if sm / np_max(s.p_min[k], EPS) > *delta {
                        1.0
                    } else {
                        0.0
                    };
                    s.speech[k] = *ap * s.speech[k] + (1.0 - *ap) * indicator;
                    let adapt = *ad + (1.0 - *ad) * s.speech[k];
                    s.estimate[k] = adapt * s.estimate[k] + (1.0 - adapt) * pw;
                    out[k] = s.estimate[k];
                }
                *n += 1;
            }
            Tracker::Initial {
                n_frames,
                seen,
                total,
                level,
            } => {
                if *seen < *n_frames {
                    if total.is_empty() {
                        *total = power.to_vec();
                    } else {
                        for k in 0..power.len() {
                            total[k] += power[k];
                        }
                    }
                    *seen += 1;
                    let count = *seen as f64;
                    *level = total.iter().map(|t| t / count).collect();
                }
                out.copy_from_slice(level);
            }
            Tracker::Minimum {
                window,
                bias,
                smoothing,
                running,
                history,
                next,
            } => {
                let r = match running {
                    None => power.to_vec(),
                    Some(old) => (0..power.len())
                        .map(|k| *smoothing * old[k] + (1.0 - *smoothing) * power[k])
                        .collect(),
                };
                // a deque of the last *window* smoothed frames
                if history.len() < *window {
                    history.push(r.clone());
                } else {
                    history[*next] = r.clone();
                    *next = (*next + 1) % *window;
                }
                *running = Some(r);
                // frame by frame rather than bin by bin, so each pass reads
                // one frame from start to end; the minimum is the same
                out.copy_from_slice(&history[0]);
                for h in history[1..].iter() {
                    for (low, &v) in out.iter_mut().zip(h.iter()) {
                        *low = np_min(*low, v);
                    }
                }
                for low in out.iter_mut() {
                    *low *= *bias;
                }
            }
        }
    }

    /// What the tracker has learnt so far, as counters and arrays of one
    /// value a bin, for [`Tracker::restore`] to put back. mcra: the frame
    /// count, then nothing before its first frame or its five arrays;
    /// initial: the frames seen, the running total and the level; minimum:
    /// where the next frame goes in the history and whether there is a
    /// running smoothed frame, then that frame and the history in order.
    pub fn memory(&self) -> (Vec<usize>, Vec<Vec<f64>>) {
        match self {
            Tracker::Mcra { n, state, .. } => {
                let arrays = match state {
                    None => Vec::new(),
                    Some(s) => vec![
                        s.smoothed.clone(),
                        s.p_min.clone(),
                        s.p_tmp.clone(),
                        s.speech.clone(),
                        s.estimate.clone(),
                    ],
                };
                (vec![*n], arrays)
            }
            Tracker::Initial {
                seen, total, level, ..
            } => (vec![*seen], vec![total.clone(), level.clone()]),
            Tracker::Minimum {
                running,
                history,
                next,
                ..
            } => {
                let mut arrays: Vec<Vec<f64>> = running.iter().cloned().collect();
                arrays.extend(history.iter().cloned());
                (vec![*next, usize::from(running.is_some())], arrays)
            }
        }
    }

    /// Put back what [`Tracker::memory`] gave, into a tracker of the same
    /// method and settings, for frames of *bins* bins. When the memory does
    /// not fit it, nothing changes and the message says the first thing that
    /// does not fit.
    pub fn restore(
        &mut self,
        counters: &[usize],
        arrays: Vec<Vec<f64>>,
        bins: usize,
    ) -> Result<(), String> {
        match self {
            Tracker::Mcra { n, state, .. } => {
                let wrong = if counters.len() != 1 {
                    Some(format!(
                        "one count; this state has {}",
                        several(counters.len(), "count")
                    ))
                } else if !arrays.is_empty() && arrays.len() != 5 {
                    Some(format!(
                        "none or five arrays; this state has {}",
                        arrays.len()
                    ))
                } else if arrays.is_empty() && counters[0] != 0 {
                    Some(format!(
                        "five arrays from its first frame on; this state has seen {} and has none",
                        several(counters[0], "frame")
                    ))
                } else {
                    misfit(&arrays, bins).map(|m| format!("arrays of {bins} values; {m}"))
                };
                if let Some(wrong) = wrong {
                    return Err(format!("mcra keeps {wrong}"));
                }
                *n = counters[0];
                let mut it = arrays.into_iter();
                *state = it.next().map(|smoothed| McraState {
                    smoothed,
                    p_min: it.next().unwrap_or_default(),
                    p_tmp: it.next().unwrap_or_default(),
                    speech: it.next().unwrap_or_default(),
                    estimate: it.next().unwrap_or_default(),
                });
            }
            Tracker::Initial {
                n_frames,
                seen,
                total,
                level,
            } => {
                // nothing seen yet, both empty; else both a frame wide
                let wrong = if counters.len() != 1 {
                    Some(format!(
                        "one count; this state has {}",
                        several(counters.len(), "count")
                    ))
                } else if arrays.len() != 2 {
                    Some(format!("two arrays; this state has {}", arrays.len()))
                } else if counters[0] > *n_frames {
                    Some(format!(
                        "a count of up to {n_frames} frames; this state has seen {}",
                        counters[0]
                    ))
                } else if counters[0] == 0 {
                    arrays.iter().position(|a| !a.is_empty()).map(|i| {
                        format!(
                            "empty arrays before its first frame; array {i} has {}",
                            several(arrays[i].len(), "value")
                        )
                    })
                } else {
                    misfit(&arrays, bins).map(|m| format!("arrays of {bins} values; {m}"))
                };
                if let Some(wrong) = wrong {
                    return Err(format!("initial keeps {wrong}"));
                }
                let mut it = arrays.into_iter();
                *seen = counters[0];
                *total = it.next().unwrap_or_default();
                *level = it.next().unwrap_or_default();
            }
            Tracker::Minimum {
                window,
                running,
                history,
                next,
                ..
            } => {
                let has_running = counters.get(1).copied().unwrap_or(0);
                let kept = arrays.len().saturating_sub(has_running);
                // the history fills up from the front before *next* moves,
                // and there is a running frame once there is a history
                let wrong = if counters.len() != 2 {
                    Some(format!(
                        "two counts; this state has {}",
                        several(counters.len(), "count")
                    ))
                } else if has_running != usize::from(!arrays.is_empty()) {
                    Some(format!(
                        "a running frame from its first frame on, and a second count of 1 when \
                         it has one; this state has {} and a second count of {}",
                        several(arrays.len(), "array"),
                        has_running
                    ))
                } else if kept > *window {
                    Some(format!("up to {window} frames; this state has {kept}"))
                } else if counters[0] != 0 && (kept != *window || counters[0] >= *window) {
                    Some(format!(
                        "a place under {window}, which moves once {window} frames are kept; \
                         this state has place {} and {}",
                        counters[0],
                        several(kept, "frame")
                    ))
                } else {
                    misfit(&arrays, bins).map(|m| format!("frames of {bins} values; {m}"))
                };
                if let Some(wrong) = wrong {
                    return Err(format!("minimum keeps {wrong}"));
                }
                let mut it = arrays.into_iter();
                *running = if has_running == 1 { it.next() } else { None };
                *history = it.collect();
                *next = counters[0];
            }
        }
        Ok(())
    }
}

/// A gain rule of `DecisionDirected`, by name.
#[derive(Clone, Copy)]
pub enum Rule {
    Wiener,
    MmseStsa,
    LogMmse,
    OmLsa { ratio: f64, g_min: f64 },
}

impl Rule {
    pub fn new(name: &str, q: f64, g_min: f64) -> Result<Rule, String> {
        match name {
            "wiener" => Ok(Rule::Wiener),
            "mmse_stsa" => Ok(Rule::MmseStsa),
            "logmmse" => Ok(Rule::LogMmse),
            // q / max(1 - q, EPS), as _gain_omlsa_factory takes it
            "omlsa" => Ok(Rule::OmLsa {
                ratio: q / (1.0 - q).max(EPS),
                g_min,
            }),
            _ => Err(format!("no gain rule {name}")),
        }
    }

    /// The gains of one frame from its *xi* and *gamma*, into *out*. *e1* is
    /// room for the exponential integrals of log-MMSE and OM-LSA, worked out
    /// for the whole frame at once.
    pub fn gains(&self, xi: &[f64], gamma: &[f64], euler: f64, out: &mut [f64], e1: &mut [f64]) {
        match *self {
            Rule::Wiener => {
                for k in 0..xi.len() {
                    out[k] = xi[k] / (1.0 + xi[k]);
                }
            }
            Rule::MmseStsa => {
                for k in 0..xi.len() {
                    let (x, g) = (xi[k], gamma[k]);
                    let v = np_min(x / (1.0 + x) * g, 700.0);
                    let half = v / 2.0;
                    let gain = (std::f64::consts::PI.sqrt() / 2.0)
                        * (v.sqrt() / np_max(g, EPS))
                        * ((1.0 + v) * ive(0, half) + v * ive(1, half));
                    out[k] = if gain.is_finite() && v < 500.0 {
                        gain
                    } else {
                        x / (1.0 + x)
                    };
                }
            }
            Rule::LogMmse | Rule::OmLsa { .. } => {
                // v as _gain_logmmse takes it, then E1 of all of them
                for k in 0..xi.len() {
                    let a = xi[k] / (1.0 + xi[k]);
                    out[k] = np_max(np_min(a * gamma[k], 700.0), EPS);
                }
                exp1_into(out, euler, e1);
                for k in 0..xi.len() {
                    let a = xi[k] / (1.0 + xi[k]);
                    let lsa = a * (0.5 * e1[k]).exp();
                    out[k] = match *self {
                        Rule::OmLsa { ratio, g_min } => {
                            let p = 1.0 / (1.0 + ratio * (1.0 + xi[k]) * (-out[k]).exp());
                            np_max(lsa, EPS).powf(p) * g_min.powf(1.0 - p)
                        }
                        _ => lsa,
                    };
                }
            }
        }
    }
}

/// The state of `DecisionDirected`: the fed-back estimate of the last frame,
/// and room for one frame's xi, gamma and E1.
pub struct DecisionDirected {
    pub rule: Rule,
    pub alpha: f64,
    pub euler: f64,
    previous: Option<Vec<f64>>,
    xi: Vec<f64>,
    gamma: Vec<f64>,
    e1: Vec<f64>,
}

impl DecisionDirected {
    pub fn new(rule: Rule, alpha: f64, euler: f64) -> Self {
        DecisionDirected {
            rule,
            alpha,
            euler,
            previous: None,
            xi: Vec::new(),
            gamma: Vec::new(),
            e1: Vec::new(),
        }
    }

    /// The fed-back estimate of the last frame; None before the first.
    pub fn previous(&self) -> Option<&[f64]> {
        self.previous.as_deref()
    }

    /// Put a fed-back estimate back, as [`DecisionDirected::previous`] gave it.
    pub fn set_previous(&mut self, previous: Option<Vec<f64>>) {
        self.previous = previous;
    }

    pub fn update(&mut self, power: &[f64], noise: &[f64], out: &mut [f64]) {
        let n = power.len();
        let first = self.previous.is_none();
        let previous = self.previous.get_or_insert_with(|| vec![0.0; n]);
        self.xi.resize(n, 0.0);
        self.gamma.resize(n, 0.0);
        self.e1.resize(n, 0.0);
        for k in 0..n {
            let gamma = np_min(power[k] / noise[k], GAMMA_MAX);
            let instant = np_max(gamma - 1.0, 0.0);
            self.gamma[k] = gamma;
            self.xi[k] = if first {
                np_max(instant, XI_MIN)
            } else {
                np_max(
                    self.alpha * previous[k] / noise[k] + (1.0 - self.alpha) * instant,
                    XI_MIN,
                )
            };
        }
        self.rule
            .gains(&self.xi, &self.gamma, self.euler, out, &mut self.e1);
        for k in 0..n {
            previous[k] = (out[k] * out[k]) * power[k];
        }
    }
}

/// `np.maximum` on two scalars: NaN wins, as in numpy's own loop.
#[inline]
#[allow(clippy::eq_op, reason = "`a != a` is the NaN test")]
pub fn np_max<T: PartialOrd + Copy>(a: T, b: T) -> T {
    if a >= b || a != a { a } else { b }
}

/// `np.minimum` on two scalars.
#[inline]
#[allow(clippy::eq_op, reason = "`a != a` is the NaN test")]
pub fn np_min<T: PartialOrd + Copy>(a: T, b: T) -> T {
    if a <= b || a != a { a } else { b }
}

macro_rules! pairwise {
    ($name:ident, $row:ident, $t:ty) => {
        /// numpy's sum of a contiguous run: pairwise in blocks of 128, eight
        /// accumulators in a block, as `@TYPE@_pairwise_sum` does it, in the
        /// precision of the array.
        pub fn $name(a: &[$t]) -> $t {
            let n = a.len();
            if n < 8 {
                let mut res: $t = 0.0;
                for v in a {
                    res += *v;
                }
                res
            } else if n <= 128 {
                let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
                let mut i = 8;
                while i < n - (n % 8) {
                    for j in 0..8 {
                        r[j] += a[i + j];
                    }
                    i += 8;
                }
                let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                while i < n {
                    res += a[i];
                    i += 1;
                }
                res
            } else {
                let mut n2 = n / 2;
                n2 -= n2 % 8;
                $name(&a[..n2]) + $name(&a[n2..])
            }
        }

        /// `arr.sum(axis=1)` for one row. Recent numpy runs the pairwise sum
        /// over the whole row, *chunk* 0; others, 2.0 and 1.24 among them,
        /// run it over each *chunk* elements, their buffer size, and add the
        /// pieces up in turn.
        pub fn $row(a: &[$t], chunk: usize) -> $t {
            if chunk == 0 || a.len() <= chunk {
                return $name(a);
            }
            let mut total = $name(&a[..chunk]);
            for piece in a[chunk..].chunks(chunk) {
                total += $name(piece);
            }
            total
        }
    };
}

pairwise!(pairwise_sum, numpy_row_sum, f64);
pairwise!(pairwise_sum_f32, numpy_row_sum_f32, f32);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmse_stsa_gives_nan_for_nan_and_infinity_and_comes_back() {
        // xi = inf makes xi / (1 + xi) NaN, as a fed-back estimate of inf does
        let xi = [f64::NAN, f64::INFINITY, 1.0, 1.0, 1.0];
        let gamma = [2.0, 2.0, f64::NAN, f64::INFINITY, 2.0];
        let (mut out, mut e1) = ([0.0; 5], [0.0; 5]);
        Rule::MmseStsa.gains(&xi, &gamma, 0.5772156649015329, &mut out, &mut e1);
        assert!(out[0].is_nan() && out[1].is_nan(), "{out:?}");
        // a NaN v and a v of 700 (gamma = inf) both fall back on the Wiener
        // gain, as kudio's np.where does: xi / (1 + xi), here 0.5
        assert_eq!(out[2..4], [0.5, 0.5]);
        assert!(out[4].is_finite() && out[4] > 0.0);
    }

    #[test]
    fn a_nan_fed_back_stays_in_its_bin() {
        let rule = Rule::new("mmse_stsa", 0.0, 0.0).unwrap();
        let mut state = DecisionDirected::new(rule, 0.98, 0.5772156649015329);
        let (power, noise) = ([3.0; 4], [1.0; 4]);
        let mut gains = [0.0; 4];
        state.update(&power, &noise, &mut gains);
        state.set_previous(Some(vec![f64::NAN, f64::INFINITY, 1.0, 1.0]));
        for _ in 0..3 {
            state.update(&power, &noise, &mut gains);
            assert!(gains[0].is_nan() && gains[1].is_nan(), "{gains:?}");
            assert!(gains[2..].iter().all(|g| g.is_finite()), "{gains:?}");
        }
    }
}
