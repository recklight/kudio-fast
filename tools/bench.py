"""Wall time of kudio's enhancement with and without kudio-fast.

The clip is the one kudio's own timing script uses: ten seconds of a
harmonic voice that swells and pauses, under white noise at 5 dB SNR, at 16
kHz, and the same voice at 48 kHz. Each call runs once to warm up (imports,
FFT plans), then five times; the fastest of the five is what is printed, once
under KUDIO_FAST=0 and once with kudio-fast.

    python tools/bench.py               # every call
    python tools/bench.py stream trad   # only the calls whose name has these

Needs kudio 5.2 or later, which looks for kudio-fast.
"""
import os
import platform
import sys
import time

import kudio
import numpy as np
from kudio import _fast

import kudio_fast

assert _fast.kernels() is kudio_fast, "kudio does not pick kudio-fast up"


def voice(t, f0=140.0):
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 14))
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * 3.5 * t)
    gate = np.sin(2 * np.pi * 0.25 * t) > -0.3
    return (tone * swell * gate / 7).astype(np.float32)


rng = np.random.default_rng(0)
NOISY = {}
for sr in (16000, 48000):
    clean = voice(np.arange(10 * sr) / sr)
    NOISY[sr] = kudio.add_noise_snr(clean, rng.standard_normal(len(clean)), 5, seed=0)
POWER = np.abs(kudio.STFT().analyse(NOISY[16000])) ** 2


def stream(sr, method, block):
    y = NOISY[sr]
    enhancer = kudio.StreamEnhancer(sr, method)
    for i in range(0, len(y), block):
        enhancer.process(y[i:i + block])
    enhancer.flush()


CALLS = {
    "spectral_enhance specsub": lambda: kudio.spectral_enhance(NOISY[16000], 16000, "specsub"),
    "spectral_enhance multiband": lambda: kudio.spectral_enhance(NOISY[16000], 16000, "multiband"),
    "spectral_enhance wiener": lambda: kudio.spectral_enhance(NOISY[16000], 16000, "wiener"),
    "spectral_enhance mmse_stsa": lambda: kudio.spectral_enhance(NOISY[16000], 16000, "mmse_stsa"),
    "spectral_enhance logmmse": lambda: kudio.spectral_enhance(NOISY[16000], 16000),
    "spectral_enhance omlsa": lambda: kudio.spectral_enhance(NOISY[16000], 16000, "omlsa"),
    "spectral_enhance spectral_gate": lambda: kudio.spectral_enhance(NOISY[16000], 16000,
                                                                     "spectral_gate"),
    "spectral_enhance logmmse/minimum": lambda: kudio.spectral_enhance(NOISY[16000], 16000,
                                                                       noise="minimum"),
    "spectral_enhance logmmse/initial": lambda: kudio.spectral_enhance(NOISY[16000], 16000,
                                                                       noise="initial"),
    "spectral_enhance logmmse 48 kHz": lambda: kudio.spectral_enhance(NOISY[48000], 48000),
    "estimate_noise_psd mcra": lambda: kudio.estimate_noise_psd(POWER),
    "estimate_noise_psd minimum": lambda: kudio.estimate_noise_psd(POWER, "minimum"),
    "estimate_noise_psd initial": lambda: kudio.estimate_noise_psd(POWER, "initial"),
    "compare_enhancers, 7 methods": lambda: kudio.compare_enhancers(NOISY[16000], 16000),
    "StreamEnhancer logmmse, 100 ms blocks": lambda: stream(16000, "logmmse", 1600),
    "StreamEnhancer logmmse, 10 ms blocks": lambda: stream(16000, "logmmse", 160),
    "StreamEnhancer omlsa, 100 ms blocks": lambda: stream(16000, "omlsa", 1600),
    "StreamEnhancer mmse_stsa, 100 ms blocks": lambda: stream(16000, "mmse_stsa", 1600),
    "StreamEnhancer logmmse 48 kHz, 10 ms blocks": lambda: stream(48000, "logmmse", 480),
    "trad_enhance": lambda: kudio.trad_enhance(NOISY[16000], 16000),
    "trad_enhance 48 kHz": lambda: kudio.trad_enhance(NOISY[48000], 48000),
}


def fastest(call, runs=5):
    call()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return min(times)


def main(only):
    print(f"kudio {kudio.__version__}, kudio-fast {kudio_fast.__version__}, numpy "
          f"{np.__version__}, Python {platform.python_version()}, {platform.machine()}")
    print(f"{'call':44s} {'Python ms':>10s} {'fast ms':>9s} {'x':>6s}")
    for name, call in CALLS.items():
        if only and not any(word in name for word in only):
            continue
        os.environ["KUDIO_FAST"] = "0"
        python = fastest(call)
        del os.environ["KUDIO_FAST"]
        fast = fastest(call)
        print(f"{name:44s} {python * 1000:10.1f} {fast * 1000:9.1f} {python / fast:6.1f}",
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
