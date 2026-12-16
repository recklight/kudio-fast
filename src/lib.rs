//! The per-frame loops of kudio's enhancement, compiled, the edit distance of
//! its word and character error rates, the pooling of its min C_llr and the
//! search of its pitch tracker.
//!
//! These take what kudio has already checked: C-contiguous arrays of finite
//! values in the shapes kudio gives them. Refusing anything else is kudio's
//! job and happens before any of this is reached.

mod edit;
mod enhance;
mod pool;
mod search;
mod special;
mod trad;

use std::sync::Arc;

use enhance::{
    DecisionDirected, EPS, Rule, Tracker, np_max, np_min, numpy_row_sum, numpy_row_sum_f32,
};
use numpy::ndarray::{Array1, Array2, ArrayView1, ArrayView2, Dimension, Zip};
use numpy::{
    Element, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray,
    PyReadwriteArray1, PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

const EPS32: f32 = 1e-12;

/// The layout of what `StreamCore.__reduce__` saves; `__setstate__` refuses
/// any other. It covers the state alone: the settings go back to `__new__` as
/// they were saved, so a setting can only be added at the end and with a
/// default, or the pickles made before it no longer load.
const STATE_VERSION: u32 = 1;

/// The version, the tracker's counts and arrays, the gain rule's fed-back
/// estimate, and the overlap-add sums and window weights.
type SavedState = (
    u32,
    Vec<usize>,
    Vec<Vec<f64>>,
    Option<Vec<f64>>,
    Vec<f64>,
    Vec<f64>,
);

/// The targets and the trials of each block.
type Blocks<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

fn value_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

fn not_contiguous() -> PyErr {
    value_error("expected a C-contiguous array".into())
}

fn flat2<'a, T>(a: &'a ArrayView2<'_, T>) -> PyResult<&'a [T]> {
    a.as_slice().ok_or_else(not_contiguous)
}

fn flat1<'a, T>(a: &'a ArrayView1<'_, T>) -> PyResult<&'a [T]> {
    a.as_slice().ok_or_else(not_contiguous)
}

/// The elements of an array to be filled. `as_slice_mut` takes Fortran order as
/// well, and would give them column by column.
fn flat_mut<'a, T: Element, D: Dimension>(
    a: &'a mut PyReadwriteArray<'_, T, D>,
) -> PyResult<&'a mut [T]> {
    if !a.is_c_contiguous() {
        return Err(not_contiguous());
    }
    Ok(a.as_slice_mut()?)
}

fn same_shape(a: &[usize], b: &[usize]) -> PyResult<()> {
    if a != b {
        return Err(value_error(format!("power is {a:?} and noise {b:?}")));
    }
    Ok(())
}

/// A `(frames, bins)` array from the rows written one after another.
fn frames_of<T: numpy::Element>(
    py: Python<'_>,
    frames: usize,
    bins: usize,
    rows: Vec<T>,
) -> Bound<'_, PyArray2<T>> {
    let array = Array2::from_shape_vec((frames, bins), rows).expect("frames * bins values");
    PyArray2::from_owned_array(py, array)
}

#[pyfunction]
fn exp1<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    euler: f64,
) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_owned_array(py, x.as_array().mapv(|v| special::exp1(v, euler)))
}

#[pyfunction]
fn ive<'py>(
    py: Python<'py>,
    nu: u32,
    x: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if nu > 1 {
        return Err(value_error(format!(
            "ive is here for orders 0 and 1, not {nu}"
        )));
    }
    Ok(PyArray1::from_owned_array(
        py,
        x.as_array().mapv(|v| special::ive(nu, v)),
    ))
}

/// The noise PSD of every frame of *power* ``(frames, bins)``, by one of the
/// trackers with its settings in the order its class takes them.
#[pyfunction]
fn track_noise<'py>(
    py: Python<'py>,
    power: PyReadonlyArray2<'py, f64>,
    method: &str,
    settings: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let p = power.as_array();
    let (frames, bins) = (p.shape()[0], p.shape()[1]);
    let flat = flat2(&p)?;
    let mut tracker = Tracker::new(method, &settings).map_err(value_error)?;
    let mut out = vec![0.0; frames * bins];
    py.detach(|| {
        for n in 0..frames {
            let r = n * bins..(n + 1) * bins;
            tracker.update(&flat[r.clone()], &mut out[r]);
        }
    });
    Ok(frames_of(py, frames, bins, out))
}

/// The gains `_decision_directed` gives for every frame.
#[pyfunction]
#[pyo3(signature = (power, noise, rule, alpha, euler, q=0.0, g_min=0.0))]
#[allow(
    clippy::too_many_arguments,
    reason = "the keyword arguments of _decision_directed"
)]
fn decision_directed<'py>(
    py: Python<'py>,
    power: PyReadonlyArray2<'py, f64>,
    noise: PyReadonlyArray2<'py, f64>,
    rule: &str,
    alpha: f64,
    euler: f64,
    q: f64,
    g_min: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (p, nz) = (power.as_array(), noise.as_array());
    same_shape(p.shape(), nz.shape())?;
    let (frames, bins) = (p.shape()[0], p.shape()[1]);
    let (pf, nf) = (flat2(&p)?, flat2(&nz)?);
    let rule = Rule::new(rule, q, g_min).map_err(value_error)?;
    let mut state = DecisionDirected::new(rule, alpha, euler);
    let mut out = vec![0.0; frames * bins];
    py.detach(|| {
        for n in 0..frames {
            let r = n * bins..(n + 1) * bins;
            state.update(&pf[r.clone()], &nf[r.clone()], &mut out[r]);
        }
    });
    Ok(frames_of(py, frames, bins, out))
}

/// `_subtraction_gains` for float64 power.
#[pyfunction]
fn subtraction_gains<'py>(
    py: Python<'py>,
    power: PyReadonlyArray2<'py, f64>,
    noise: PyReadonlyArray2<'py, f64>,
    over_subtraction: f64,
    spectral_floor: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (p, nz) = (power.as_array(), noise.as_array());
    same_shape(p.shape(), nz.shape())?;
    let mut out = Array2::<f64>::zeros(p.raw_dim());
    Zip::from(&mut out).and(&p).and(&nz).for_each(|g, &pw, &n| {
        let estimate = np_max(pw - over_subtraction * n, spectral_floor * pw);
        *g = (estimate / np_max(pw, EPS)).sqrt();
    });
    Ok(PyArray2::from_owned_array(py, out))
}

/// `_subtraction_gains` for the float32 power `spectral_enhance` hands it.
/// numpy takes ``spectral_floor * power`` and ``np.maximum(power, EPS)`` in
/// float32 there and the rest in float64, and so does this.
#[pyfunction]
fn subtraction_gains_f32<'py>(
    py: Python<'py>,
    power: PyReadonlyArray2<'py, f32>,
    noise: PyReadonlyArray2<'py, f64>,
    over_subtraction: f64,
    spectral_floor: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (p, nz) = (power.as_array(), noise.as_array());
    same_shape(p.shape(), nz.shape())?;
    let floor = spectral_floor as f32;
    let mut out = Array2::<f64>::zeros(p.raw_dim());
    Zip::from(&mut out).and(&p).and(&nz).for_each(|g, &pw, &n| {
        let estimate = np_max(pw as f64 - over_subtraction * n, (floor * pw) as f64);
        *g = (estimate / np_max(pw, EPS32) as f64).sqrt();
    });
    Ok(PyArray2::from_owned_array(py, out))
}

/// Berouti's factor from a band's SNR in dB, as `_band_alpha` has it.
fn band_alpha(snr_db: f64) -> f64 {
    let a = if snr_db < -5.0 {
        4.75
    } else if snr_db > 20.0 {
        1.0
    } else {
        4.0 - 3.0 * snr_db / 20.0
    };
    np_min(np_max(a, 1.0), 4.75)
}

/// numpy's sum of *a*, the pairwise sum taken over pieces of *chunk*
/// elements where *chunk* is not 0: what the Python side checks numpy by.
#[pyfunction]
fn row_sum(a: PyReadonlyArray1<'_, f64>, chunk: usize) -> PyResult<f64> {
    let a = a.as_array();
    Ok(numpy_row_sum(flat1(&a)?, chunk))
}

/// `_multiband_gains` for float64 power, with the band edges kudio works out
/// and numpy's summing *chunk* (see `row_sum`).
#[pyfunction]
#[pyo3(signature = (power, noise, edges, spectral_floor, chunk=0))]
fn multiband_gains<'py>(
    py: Python<'py>,
    power: PyReadonlyArray2<'py, f64>,
    noise: PyReadonlyArray2<'py, f64>,
    edges: Vec<usize>,
    spectral_floor: f64,
    chunk: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (p, nz) = (power.as_array(), noise.as_array());
    same_shape(p.shape(), nz.shape())?;
    let (frames, bins) = (p.shape()[0], p.shape()[1]);
    let (pf, nf) = (flat2(&p)?, flat2(&nz)?);
    let mut out = vec![0.0; frames * bins];
    for n in 0..frames {
        let r = n * bins..(n + 1) * bins;
        let (prow, nrow) = (&pf[r.clone()], &nf[r.clone()]);
        let orow = &mut out[r];
        for w in edges.windows(2) {
            let (lo, hi) = (w[0], w[1].min(bins));
            if hi <= lo {
                continue;
            }
            let band_power = np_max(numpy_row_sum(&prow[lo..hi], chunk), EPS);
            let band_noise = np_max(numpy_row_sum(&nrow[lo..hi], chunk), EPS);
            let alpha = band_alpha(10.0 * (band_power / band_noise).log10());
            for k in lo..hi {
                orow[k] = prow[k] - alpha * nrow[k];
            }
        }
        for k in 0..bins {
            orow[k] = (np_max(orow[k], spectral_floor * prow[k]) / np_max(prow[k], EPS)).sqrt();
        }
    }
    Ok(frames_of(py, frames, bins, out))
}

/// `_multiband_gains` for float32 power. numpy keeps the estimate in an
/// array like the power, so it is rounded to float32 band by band, and the
/// power's band sums are float32 too; the gains come back in float32.
#[pyfunction]
#[pyo3(signature = (power, noise, edges, spectral_floor, chunk=0))]
fn multiband_gains_f32<'py>(
    py: Python<'py>,
    power: PyReadonlyArray2<'py, f32>,
    noise: PyReadonlyArray2<'py, f64>,
    edges: Vec<usize>,
    spectral_floor: f64,
    chunk: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (p, nz) = (power.as_array(), noise.as_array());
    same_shape(p.shape(), nz.shape())?;
    let (frames, bins) = (p.shape()[0], p.shape()[1]);
    let (pf, nf) = (flat2(&p)?, flat2(&nz)?);
    let floor = spectral_floor as f32;
    let mut out = vec![0.0f32; frames * bins];
    for n in 0..frames {
        let r = n * bins..(n + 1) * bins;
        let (prow, nrow) = (&pf[r.clone()], &nf[r.clone()]);
        let orow = &mut out[r];
        for w in edges.windows(2) {
            let (lo, hi) = (w[0], w[1].min(bins));
            if hi <= lo {
                continue;
            }
            let band_power = np_max(numpy_row_sum_f32(&prow[lo..hi], chunk), EPS32) as f64;
            let band_noise = np_max(numpy_row_sum(&nrow[lo..hi], chunk), EPS);
            let alpha = band_alpha(10.0 * (band_power / band_noise).log10());
            for k in lo..hi {
                orow[k] = (prow[k] as f64 - alpha * nrow[k]) as f32;
            }
        }
        for k in 0..bins {
            orow[k] = (np_max(orow[k], floor * prow[k]) / np_max(prow[k], EPS32)).sqrt();
        }
    }
    Ok(frames_of(py, frames, bins, out))
}

/// The frame loop of `trad_enhance` on the padded clip, before its scaling.
#[pyfunction]
fn trad_frames<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    window: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (y, window) = (y.as_array(), window.as_array());
    let (y, window) = (flat1(&y)?, flat1(&window)?);
    if window.len() != 512 || y.len() < 512 || y.len() % 256 != 0 {
        return Err(value_error(format!(
            "trad_frames takes a whole number of 256-sample hops, 512 at least, and a \
             512-point window; got {} samples and {} points",
            y.len(),
            window.len()
        )));
    }
    let out = py.detach(|| trad::trad_loop(y, window));
    Ok(PyArray1::from_owned_array(py, Array1::from(out)))
}

/// Tables of fewer cells are filled without letting go of the GIL. They take
/// 5 ms at most on an i5-13600K, as long as Python lets a thread keep the GIL
/// anyway. Letting go costs more: a thread that is running Python takes it at
/// once, and this one waits out its turn, for every pair of a corpus.
const KEEP_GIL: usize = 5_000_000;

/// `_cost_python` for tokens given as ints, the same int for equal tokens.
/// Python has no say while the loop runs, so a long one goes back and asks
/// whether Ctrl-C was pressed.
#[pyfunction]
fn edit_cost(py: Python<'_>, a: Vec<i64>, b: Vec<i64>, weight: i64) -> PyResult<i64> {
    let fill = || edit::cost(&a, &b, weight, || Python::attach(|py| py.check_signals()));
    if a.len() * b.len() < KEEP_GIL {
        fill()
    } else {
        py.detach(fill)
    }
}

/// `KEEP_GIL` for the pooling, in distinct scores: up to 8 ns each on the same
/// processor, so 4 ms at most.
const KEEP_GIL_SCORES: usize = 500_000;

/// The pooling of `_pav_blocks`: the targets and the trials of each block left.
#[pyfunction]
fn pool_blocks<'py>(
    py: Python<'py>,
    hits: PyReadonlyArray1<'py, i64>,
    sizes: PyReadonlyArray1<'py, i64>,
) -> PyResult<Blocks<'py>> {
    let (hits, sizes) = (hits.as_array(), sizes.as_array());
    let (hits, sizes) = (flat1(&hits)?, flat1(&sizes)?);
    if hits.len() != sizes.len() {
        return Err(value_error(format!(
            "pool_blocks takes the targets and the trials of each score; got {} and {}",
            hits.len(),
            sizes.len()
        )));
    }
    let (hits, sizes) = if hits.len() < KEEP_GIL_SCORES {
        pool::pool(hits, sizes)
    } else {
        py.detach(|| pool::pool(hits, sizes))
    };
    Ok((PyArray1::from_vec(py, hits), PyArray1::from_vec(py, sizes)))
}

/// `KEEP_GIL` for the pitch search, in sums of a value and a move. They take up
/// to 0.45 ns each on the same processor, over the band of a 10 ms hop, so 4.5 ms
/// at most. With no move allowed a sum takes about 7 ns, but at the default frame
/// length a block then has 40,000 of them, 0.3 ms in all. A block at kudio's
/// defaults has 1.7 million, and ten seconds have 32 blocks: beside a thread that
/// never stopped running Python, `f0` took 270 to 340 ms with the GIL kept and
/// 320 to 760 ms with it let go for each block, the middle of nine calls in three
/// runs of either.
const KEEP_GIL_SUMS: usize = 10_000_000;

/// Where each state was come to from, in one byte or, for a wide band, two.
#[derive(FromPyObject)]
enum Codes<'py> {
    One(PyReadwriteArray2<'py, u8>),
    Two(PyReadwriteArray2<'py, u16>),
}

/// The loop of `_Search.push` for every frame but a clip's first. *value*,
/// *back* and *jump* are kudio's own arrays and are filled in place.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn search_pitch(
    py: Python<'_>,
    mut value: PyReadwriteArray2<'_, f64>,
    same: PyReadonlyArray2<'_, f64>,
    other: PyReadonlyArray2<'_, f64>,
    never: f64,
    voiced: PyReadonlyArray2<'_, f64>,
    unvoiced: PyReadonlyArray1<'_, f64>,
    back: Codes<'_>,
    mut jump: PyReadwriteArray1<'_, i32>,
) -> PyResult<()> {
    let (same, other) = (same.as_array(), other.as_array());
    let (voiced, unvoiced) = (voiced.as_array(), unvoiced.as_array());
    let (n, width) = same.dim();
    let frames = voiced.nrows();
    let (codes, most) = match &back {
        Codes::One(back) => (back.as_array().dim(), usize::from(u8::MAX)),
        Codes::Two(back) => (back.as_array().dim(), usize::from(u16::MAX)),
    };
    if n == 0
        || width % 2 == 0
        || 2 * width > most
        || other.dim() != (n, width)
        || value.as_array().dim() != (2, n + width - 1)
        || voiced.ncols() != n
        || unvoiced.len() != frames
        || codes != (frames, 2 * n)
        || jump.len() != frames
    {
        return Err(value_error(format!(
            "search_pitch takes the arrays of one search; got {n} pitches with {width} moves \
             each, {frames} frames, and others that do not go with them"
        )));
    }
    let moves = search::Moves {
        same: flat2(&same)?,
        other: flat2(&other)?,
        width,
        never,
    };
    let (value, jump) = (flat_mut(&mut value)?, flat_mut(&mut jump)?);
    let (voiced, unvoiced) = (flat2(&voiced)?, flat1(&unvoiced)?);
    let short = frames * 2 * n * 2 * width < KEEP_GIL_SUMS;
    match back {
        Codes::One(mut back) => {
            let back = flat_mut(&mut back)?;
            let mut go = || search::push(&moves, value, voiced, unvoiced, back, jump);
            if short { go() } else { py.detach(go) }
        }
        Codes::Two(mut back) => {
            let back = flat_mut(&mut back)?;
            let mut go = || search::push(&moves, value, voiced, unvoiced, back, jump);
            if short { go() } else { py.detach(go) }
        }
    }
    Ok(())
}

/// The frame-by-frame part of `StreamEnhancer`: window, FFT, noise tracker,
/// decision-directed gains, inverse FFT and overlap-add.
#[pyclass(module = "kudio_fast._kernels")]
struct StreamCore {
    n_fft: usize,
    hop: usize,
    window: Vec<f64>,
    window_sq: Vec<f64>,
    steady: Vec<f64>,
    floor: f64,
    tracker_method: String,
    tracker_settings: Vec<f64>,
    tracker: Tracker,
    // the rule as it was given, to make the core again from its settings
    rule_name: String,
    q: f64,
    g_min: f64,
    state: DecisionDirected,
    acc: Vec<f64>,
    norm: Vec<f64>,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
    buffer: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    power: Vec<f64>,
    noise: Vec<f64>,
    gain: Vec<f64>,
}

impl StreamCore {
    /// One output sample: never divided by less than the steady sum at its
    /// place within the hop, as `StreamEnhancer._normalise` does it.
    fn normalised(&self, i: usize) -> f32 {
        let steady = self.steady[i % self.steady.len()];
        (self.acc[i] / np_max(self.norm[i], steady)) as f32
    }

    fn frame(&mut self, samples: &[f64], out: &mut Vec<f32>) {
        for i in 0..self.n_fft {
            self.buffer[i] = samples[i] * self.window[i];
        }
        self.forward
            .process(&mut self.buffer, &mut self.spectrum)
            .expect("forward FFT");
        for (k, c) in self.spectrum.iter().enumerate() {
            let magnitude = c.norm();
            self.power[k] = np_max(magnitude * magnitude, EPS);
        }
        self.tracker.update(&self.power, &mut self.noise);
        for v in self.noise.iter_mut() {
            *v = np_max(*v, EPS);
        }
        self.state.update(&self.power, &self.noise, &mut self.gain);
        let floor = self.floor;
        for (c, g) in self.spectrum.iter_mut().zip(self.gain.iter()) {
            *c *= np_min(np_max(*g, floor), 1.0);
        }
        // a real frame has no imaginary part at 0, nor at n_fft / 2 when n_fft is even
        let last = self.spectrum.len() - 1;
        self.spectrum[0].im = 0.0;
        if self.n_fft.is_multiple_of(2) {
            self.spectrum[last].im = 0.0;
        }
        self.inverse
            .process(&mut self.spectrum, &mut self.buffer)
            .expect("inverse FFT");
        let scale = 1.0 / self.n_fft as f64;
        for i in 0..self.n_fft {
            self.acc[i] += self.buffer[i] * scale * self.window[i];
            self.norm[i] += self.window_sq[i];
        }
        for i in 0..self.hop {
            out.push(self.normalised(i));
        }
        let (n, hop) = (self.n_fft, self.hop);
        self.acc.copy_within(hop.., 0);
        self.norm.copy_within(hop.., 0);
        self.acc[n - hop..].fill(0.0);
        self.norm[n - hop..].fill(0.0);
    }
}

#[pymethods]
impl StreamCore {
    #[new]
    #[pyo3(signature = (
        window, hop, steady, tracker, tracker_settings, rule, alpha, euler, floor, q=0.0, g_min=0.0
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "the keyword arguments StreamEnhancer passes on"
    )]
    fn new(
        window: PyReadonlyArray1<'_, f64>,
        hop: usize,
        steady: PyReadonlyArray1<'_, f64>,
        tracker: &str,
        tracker_settings: Vec<f64>,
        rule: &str,
        alpha: f64,
        euler: f64,
        floor: f64,
        q: f64,
        g_min: f64,
    ) -> PyResult<Self> {
        let window = window.as_array().to_vec();
        let n_fft = window.len();
        let steady = steady.as_array().to_vec();
        if n_fft == 0 || hop == 0 || hop > n_fft || steady.len() != hop {
            return Err(value_error(format!(
                "frames of {n_fft} points cannot move by {hop} with {} steady sums",
                steady.len()
            )));
        }
        let mut planner = RealFftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(n_fft);
        let inverse = planner.plan_fft_inverse(n_fft);
        let bins = n_fft / 2 + 1;
        let rule_name = rule;
        let rule = Rule::new(rule, q, g_min).map_err(value_error)?;
        Ok(StreamCore {
            n_fft,
            hop,
            window_sq: window.iter().map(|w| w * w).collect(),
            window,
            steady,
            floor,
            tracker_method: tracker.to_string(),
            tracker: Tracker::new(tracker, &tracker_settings).map_err(value_error)?,
            tracker_settings,
            rule_name: rule_name.to_string(),
            q,
            g_min,
            state: DecisionDirected::new(rule, alpha, euler),
            acc: vec![0.0; n_fft],
            norm: vec![0.0; n_fft],
            forward,
            inverse,
            buffer: vec![0.0; n_fft],
            spectrum: vec![Complex::new(0.0, 0.0); bins],
            power: vec![0.0; bins],
            noise: vec![0.0; bins],
            gain: vec![0.0; bins],
        })
    }

    /// Every whole frame of *samples*, one hop apart from the first sample;
    /// back comes the finished output, a hop per frame. Whatever follows the
    /// last frame start is the caller's to keep for the next call.
    fn consume<'py>(
        &mut self,
        py: Python<'py>,
        samples: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let samples = samples.as_array();
        let samples = flat1(&samples)?;
        let mut out: Vec<f32> = Vec::new();
        let mut start = 0;
        while samples.len() - start >= self.n_fft {
            self.frame(&samples[start..start + self.n_fft], &mut out);
            start += self.hop;
        }
        Ok(PyArray1::from_owned_array(py, Array1::from(out)))
    }

    /// What the buffer still holds up to the last sample a frame reached,
    /// normalised; the buffer is emptied.
    fn drain<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let covered = self.norm.iter().filter(|&&v| v > 1e-8).count();
        let tail: Vec<f32> = (0..covered).map(|i| self.normalised(i)).collect();
        self.acc.fill(0.0);
        self.norm.fill(0.0);
        PyArray1::from_owned_array(py, Array1::from(tail))
    }

    /// Back to the state of a new stream.
    fn reset(&mut self) -> PyResult<()> {
        self.tracker =
            Tracker::new(&self.tracker_method, &self.tracker_settings).map_err(value_error)?;
        self.state = DecisionDirected::new(self.state.rule, self.state.alpha, self.state.euler);
        self.acc.fill(0.0);
        self.norm.fill(0.0);
        Ok(())
    }

    /// For pickle and copy: the core is made again from its settings and
    /// then given what its tracker and gain rule have learnt and what it
    /// still holds of the overlap-add, so that a copy taken in the middle of
    /// a stream goes on to the bit as the original would.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let core = slf.try_borrow()?;
        let settings = (
            PyArray1::from_slice(py, &core.window),
            core.hop,
            PyArray1::from_slice(py, &core.steady),
            core.tracker_method.clone(),
            core.tracker_settings.clone(),
            core.rule_name.clone(),
            core.state.alpha,
            core.state.euler,
            core.floor,
            core.q,
            core.g_min,
        );
        let (counters, arrays) = core.tracker.memory();
        let state = (
            STATE_VERSION,
            counters,
            arrays,
            core.state.previous().map(<[f64]>::to_vec),
            core.acc.clone(),
            core.norm.clone(),
        );
        (slf.get_type(), settings, state).into_pyobject(py)
    }

    /// The other half of `__reduce__`, on a core made from the same settings.
    /// A state of another version, of another length or one that does not fit
    /// the core is refused with ValueError; one of the wrong types with
    /// TypeError, a negative count with OverflowError and an empty tuple with
    /// IndexError. The core is left as it was in every case. Values are not
    /// checked: NaN in the state gives NaN out, as kudio's Python does with the
    /// same state.
    fn __setstate__(&mut self, state: &Bound<'_, PyAny>) -> PyResult<()> {
        let version: u32 = state.get_item(0)?.extract()?;
        if version != STATE_VERSION {
            return Err(value_error(format!(
                "this StreamCore was saved with state version {version}, and this \
                 kudio-fast reads version {STATE_VERSION}"
            )));
        }
        let (_, counters, arrays, previous, acc, norm): SavedState = state.extract()?;
        let bins = self.n_fft / 2 + 1;
        if acc.len() != self.n_fft
            || norm.len() != self.n_fft
            || previous.as_ref().is_some_and(|p| p.len() != bins)
        {
            return Err(value_error(format!(
                "the saved state is not that of frames of {} points",
                self.n_fft
            )));
        }
        let mut tracker =
            Tracker::new(&self.tracker_method, &self.tracker_settings).map_err(value_error)?;
        tracker
            .restore(&counters, arrays, bins)
            .map_err(value_error)?;
        self.tracker = tracker;
        self.state.set_previous(previous);
        self.acc = acc;
        self.norm = norm;
        Ok(())
    }

    #[getter]
    fn n_fft(&self) -> usize {
        self.n_fft
    }

    #[getter]
    fn hop(&self) -> usize {
        self.hop
    }
}

#[pymodule]
fn _kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(exp1, m)?)?;
    m.add_function(wrap_pyfunction!(ive, m)?)?;
    m.add_function(wrap_pyfunction!(track_noise, m)?)?;
    m.add_function(wrap_pyfunction!(decision_directed, m)?)?;
    m.add_function(wrap_pyfunction!(subtraction_gains, m)?)?;
    m.add_function(wrap_pyfunction!(subtraction_gains_f32, m)?)?;
    m.add_function(wrap_pyfunction!(multiband_gains, m)?)?;
    m.add_function(wrap_pyfunction!(multiband_gains_f32, m)?)?;
    m.add_function(wrap_pyfunction!(row_sum, m)?)?;
    m.add_function(wrap_pyfunction!(trad_frames, m)?)?;
    m.add_function(wrap_pyfunction!(edit_cost, m)?)?;
    m.add_function(wrap_pyfunction!(pool_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(search_pitch, m)?)?;
    m.add_class::<StreamCore>()?;
    Ok(())
}
