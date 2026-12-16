"""How far kudio with kudio-fast is from kudio on its own, over many inputs.

Every enhancement call that hands a loop over runs twice on the same input, under
KUDIO_FAST=0 and with kudio-fast: spectral_enhance with each method over each
noise estimator, StreamEnhancer with each rule over each tracker in blocks of
1 to 3000 samples, and trad_enhance. The inputs are seven sample rates from 8
to 192 kHz, six kinds of clip (speech-like, white noise, digital silence,
noise at 1e-30, clipped noise, a single click) in float32 or float64, three
of eight frame geometries each, and 16 lengths from 0 to 4097 samples.

One line per call and kind of input: the cases, how many differ, how many
samples differ, the largest difference in float32 ulps where the reference is
within 60 dB of its peak, the largest relative to the peak, the largest
relative to the peak among the samples more than 60 dB below it, and in
float32 ulps among the samples that differ by more than 1e-15 of the peak, the
rounding noise of a float64 FFT. Refusals have to match in type and message.

    python tools/compare_with_kudio.py [seed]

Needs kudio 5.2 or later. The README's table is seed 5.
"""
import os
import sys
import time
from collections import defaultdict

import kudio
import numpy as np
from kudio import _fast
from kudio.enhance.spectral import METHODS, NOISE_ESTIMATORS

import kudio_fast

STREAMED = ("wiener", "mmse_stsa", "logmmse", "omlsa")
GEOMETRIES = [(512, None, "hann"), (512, 256, "hann"), (256, 64, "hann"), (1024, 256, "hamming"),
              (400, 160, "hann"), (511, 128, "hann"), (2048, 512, "blackman"), (64, 64, "boxcar")]


def clip(rng, kind, n, sr):
    t = np.arange(n) / sr
    if kind == "speech":
        on = (np.sin(2 * np.pi * 1.3 * t) > 0).astype(float)
        voiced = sum(np.sin(2 * np.pi * f * t) / k
                     for k, f in enumerate([180, 360, 540, 720, 2200], 1))
        return 0.3 * on * voiced + 0.05 * rng.standard_normal(n)
    if kind == "noise":
        return 0.2 * rng.standard_normal(n)
    if kind == "silence":
        return np.zeros(n)
    if kind == "tiny":
        return 1e-30 * rng.standard_normal(n)
    if kind == "loud":
        return np.clip(3.0 * rng.standard_normal(n), -1.0, 1.0)
    y = np.zeros(n)
    y[n // 3] = 1.0
    return y


def outcome(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as error:  # noqa: BLE001 - a refusal has to match too
        return error


def both(fn, *args, **kwargs):
    os.environ["KUDIO_FAST"] = "0"
    want = outcome(fn, *args, **kwargs)
    del os.environ["KUDIO_FAST"]
    return outcome(fn, *args, **kwargs), want


class Tally:
    def __init__(self):
        self.rows = defaultdict(lambda: [0, 0, 0, 0.0, 0.0, 0.0, 0.0])
        self.differing = []
        self.refused = 0

    def add(self, call, kind, got, want, label):
        row = self.rows[(call, kind)]
        row[0] += 1
        if isinstance(want, Exception) or isinstance(got, Exception):
            if type(got) is not type(want) or str(got) != str(want):
                print("refusals differ:", call, label, repr(got), repr(want))
                row[1] += 1
            else:
                self.refused += 1
            return
        if got.dtype != want.dtype or got.shape != want.shape:
            print("shapes differ:", call, label, got.dtype, got.shape, want.dtype, want.shape)
            row[1] += 1
            return
        if np.array_equal(got, want):
            return
        row[1] += 1
        row[2] += int(np.count_nonzero(got != want))
        peak = float(np.max(np.abs(want)))
        diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
        ref = np.abs(want.astype(np.float32))
        loud = ref >= 1e-3 * peak
        ulps = diff[loud] / np.spacing(ref[loud]).astype(np.float64)
        row[3] = max(row[3], float(np.max(ulps)) if ulps.size else 0.0)
        row[4] = max(row[4], float(np.max(diff)) / peak)
        quiet = diff[~loud]
        row[5] = max(row[5], float(np.max(quiet)) / peak if quiet.size else 0.0)
        # past the rounding noise of a float64 FFT, how far in float32 steps
        past = diff > 1e-15 * peak
        steps = diff[past] / np.spacing(ref[past]).astype(np.float64)
        row[6] = max(row[6], float(np.max(steps)) if steps.size else 0.0)
        worst = int(np.argmax(diff))
        self.differing.append((call, kind, label, f"worst at {worst} of {len(want)}:",
                               f"{float(diff[worst]) / peak:.2g} of the peak, where the clip is",
                               f"{float(ref[worst]) / peak:.2g} of it"))

    def print(self):
        print(f"{'call':28s} {'input':13s} {'cases':>6s} {'differ':>6s} {'samples':>8s} "
              f"{'ulp':>5s} {'of peak':>9s} {'below':>9s} {'ulp>1e-15':>9s}")
        for (call, kind), (c, d, n, u, r, up, s) in sorted(self.rows.items()):
            print(f"{call:28s} {kind:13s} {c:6d} {d:6d} {n:8d} {u:5.1f} {r:9.2g} {up:9.2g} "
                  f"{s:9.1f}")
        print(f"{self.refused} cases refused, alike both ways")
        print(f"{len(self.differing)} cases differ:")
        for item in self.differing:
            print("  ", *item)


def stream(y, sr, method, noise, block, **kw):
    enhancer = kudio.StreamEnhancer(sr, method, noise=noise, **kw)
    parts = [enhancer.process(y[i:i + block]) for i in range(0, len(y), block)]
    return np.concatenate(parts + [enhancer.flush()])


def main(seed):
    assert _fast.kernels() is kudio_fast, "kudio does not pick kudio-fast up"
    rng = np.random.default_rng(seed)
    tally = Tally()
    start = time.perf_counter()
    for sr in (8000, 16000, 22050, 44100, 48000, 96000, 192000):
        for i, kind in enumerate(("speech", "noise", "silence", "tiny", "loud", "impulse")):
            dtype = (np.float32, np.float64)[(i + sr) % 2]
            n = int(rng.integers(sr // 8, sr // 2))
            y = clip(rng, kind, n, sr).astype(dtype)
            for j in rng.choice(len(GEOMETRIES), 3, replace=False):
                n_fft, hop, window = GEOMETRIES[j]
                if n_fft > 1024 and sr < 44100:
                    continue
                kw = {"n_fft": n_fft, "hop_length": hop, "window": window}
                label = f"sr={sr} {np.dtype(dtype).name} n={n} {n_fft}/{hop}/{window}"
                for method in METHODS:
                    for noise in NOISE_ESTIMATORS:
                        got, want = both(kudio.spectral_enhance, y, sr, method, noise=noise, **kw)
                        tally.add(f"spectral_enhance {method}", kind, got, want, f"{label} {noise}")
                for method in STREAMED:
                    for noise in ("mcra", "initial", "minimum"):
                        block = int(rng.integers(1, 3000))
                        got, want = both(stream, y, sr, method, noise, block, **kw)
                        tally.add(f"StreamEnhancer {method}", kind, got, want,
                                  f"{label} {noise} block={block}")
            got, want = both(kudio.trad_enhance, y, sr)
            tally.add("trad_enhance", kind, got, want, f"sr={sr} {np.dtype(dtype).name} n={n}")
        print(f"{sr} Hz done after {time.perf_counter() - start:.0f} s", flush=True)

    sr = 16000
    for n in (0, 1, 2, 63, 255, 256, 257, 511, 512, 513, 767, 768, 1023, 1024, 1025, 4097):
        y = clip(rng, "speech", max(n, 1), sr)[:n].astype(np.float32)
        for method in METHODS:
            got, want = both(kudio.spectral_enhance, y, sr, method)
            tally.add(f"spectral_enhance {method}", "lengths", got, want, f"n={n}")
        for method in STREAMED:
            got, want = both(stream, y, sr, method, "mcra", 128)
            tally.add(f"StreamEnhancer {method}", "lengths", got, want, f"n={n}")
        got, want = both(kudio.trad_enhance, y, sr)
        tally.add("trad_enhance", "lengths", got, want, f"n={n}")
    tally.print()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
