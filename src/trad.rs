//! The frame loop of `kudio.trad_enhance`: MCRA noise, spectral subtraction
//! with a factor from the frame's SNR, a Wiener-style gain, overlap-add.
//!
//! kudio takes a full 512-point FFT of each real frame and an inverse one
//! back; the upper half of that spectrum mirrors the lower, so this works on
//! the 257 bins of a real FFT and counts bins 1 to 255 twice in the norms.
//! The results agree with kudio's to rounding, not to the bit.

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use crate::enhance::np_min;

const LEN: usize = 512;
const HOP: usize = 256;
const BINS: usize = LEN / 2 + 1;
const BETA: f64 = 0.002;
const ASS: f64 = 0.8;
const AD: f64 = 0.95;
const AP: f64 = 0.2;
const DELTA: f64 = 5.0;
const L: usize = 1000 * 2 / 20;

/// Sum of squares over the full spectrum from its lower half.
fn full_energy(half: &[f64]) -> f64 {
    let mut total = 0.0;
    for k in 0..LEN {
        let v = if k < BINS { half[k] } else { half[LEN - k] };
        total += v * v;
    }
    total
}

/// The overlap-added output before kudio's final `winGain` scaling, for *y*
/// already padded to a whole number of hops and *win* the 512-point Hamming
/// window kudio uses.
pub fn trad_loop(y: &[f64], win: &[f64]) -> Vec<f64> {
    let n_frames = (y.len() / HOP).saturating_sub(1);
    let mut xfinal = vec![0.0; (n_frames + 1) * HOP];
    let mut x_old = vec![0.0; HOP];

    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(LEN);
    let inverse = planner.plan_fft_inverse(LEN);
    let mut frame = vec![0.0; LEN];
    let mut spectrum = vec![Complex::new(0.0, 0.0); BINS];

    let mut sig = vec![0.0; BINS];
    let mut ns_ps = vec![0.0; BINS];
    let mut theta = vec![0.0; BINS];
    let mut noise_mu = vec![0.0; BINS];
    let mut sub = vec![0.0; BINS];
    let mut root = vec![0.0; BINS];

    // MCRA state, as kudio's INIT and EST keep it
    let mut p = vec![0.0; BINS];
    let mut p_min = vec![0.0; BINS];
    let mut p_tmp = vec![0.0; BINS];
    let mut pk = vec![0.0; BINS];
    let mut noise_ps = vec![0.0; BINS];
    let mut count: usize = 2;

    for n in 0..n_frames {
        let start = n * HOP;
        for i in 0..LEN {
            frame[i] = win[i] * y[start + i];
        }
        forward
            .process(&mut frame, &mut spectrum)
            .expect("FFT of a 512-point frame");
        for k in 0..BINS {
            let c = spectrum[k];
            sig[k] = c.norm();
            ns_ps[k] = sig[k] * sig[k] + 1e-12;
            theta[k] = c.im.atan2(c.re);
        }

        if n == 0 {
            p.copy_from_slice(&ns_ps);
            p_min.copy_from_slice(&ns_ps);
            p_tmp.copy_from_slice(&ns_ps);
            noise_ps.copy_from_slice(&ns_ps);
        } else {
            let reset = count.is_multiple_of(L);
            for k in 0..BINS {
                let pv = ASS * p[k] + (1.0 - ASS) * ns_ps[k];
                p[k] = pv;
                if reset {
                    p_min[k] = np_min(p_tmp[k], pv);
                    p_tmp[k] = pv;
                } else {
                    p_min[k] = np_min(p_min[k], pv);
                    p_tmp[k] = np_min(p_tmp[k], pv);
                }
                let present = if pv / p_min[k] > DELTA { 1.0 } else { 0.0 };
                pk[k] = AP * pk[k] + (1.0 - AP) * present;
                let adk = AD + (1.0 - AD) * pk[k];
                noise_ps[k] = adk * noise_ps[k] + (1.0 - adk) * ns_ps[k];
            }
            count += 1;
        }
        for k in 0..BINS {
            noise_mu[k] = noise_ps[k].sqrt();
        }

        let noise_norm = full_energy(&noise_mu).sqrt();
        let noise_energy = noise_norm * noise_norm;
        let sig_norm = full_energy(&sig).sqrt();
        let snr_pos = 10.0 * (sig_norm * sig_norm / noise_energy).log10();
        let alpha = if snr_pos < -5.0 {
            5.0
        } else if snr_pos > 20.0 {
            1.0
        } else {
            4.0 - snr_pos * 3.0 / 20.0
        };

        for k in 0..BINS {
            let nm2 = noise_mu[k] * noise_mu[k];
            let s = sig[k] * sig[k] - alpha * nm2;
            sub[k] = if s - BETA * nm2 < 0.0 { BETA * nm2 } else { s };
            root[k] = sub[k].sqrt();
        }
        let sub_norm = full_energy(&root).sqrt();
        let snr_pri = 10.0 * (sub_norm * sub_norm / noise_energy).log10();
        let mel_max = 10.0;
        let mel_0 = (1.0 + 4.0 * mel_max) / 5.0;
        let slope = 25.0 / (mel_max - 1.0);
        let mel = if snr_pri < -5.0 {
            mel_max
        } else if snr_pri > 20.0 {
            1.0
        } else {
            mel_0 - snr_pri / slope
        };

        for k in 0..BINS {
            let g = sub[k] / (sub[k] + mel * (noise_mu[k] * noise_mu[k]));
            let wf = g * sig[k];
            spectrum[k] = Complex::new(wf * theta[k].cos(), wf * theta[k].sin());
        }
        // a real frame has no imaginary part at 0 and at 256
        spectrum[0].im = 0.0;
        spectrum[BINS - 1].im = 0.0;
        inverse
            .process(&mut spectrum, &mut frame)
            .expect("inverse FFT of a 512-point frame");
        let scale = 1.0 / LEN as f64;
        for i in 0..HOP {
            xfinal[start + i] = x_old[i] + frame[i] * scale;
            x_old[i] = frame[HOP + i] * scale;
        }
    }
    if n_frames > 0 {
        let k = n_frames * HOP;
        xfinal[k..k + HOP].copy_from_slice(&x_old);
    }
    xfinal
}
