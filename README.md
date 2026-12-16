# kudio-fast

**English** | [繁體中文](https://github.com/recklight/kudio-fast/blob/master/README.zh-TW.md)

[![PyPI](https://img.shields.io/pypi/v/kudio-fast.svg)](https://pypi.org/project/kudio-fast/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/recklight/kudio-fast/blob/master/LICENSE)
[![kudio](https://img.shields.io/pypi/v/kudio.svg?label=kudio)](https://pypi.org/project/kudio/)

Compiled loops for the speech enhancement in
[kudio](https://pypi.org/project/kudio/). kudio's noise trackers and
decision-directed gain rules are recursive: each frame needs the one before
it, so numpy cannot do a whole spectrogram in one call and kudio runs them as a
Python loop over the frames. This package runs those loops in Rust, and the edit
distance behind kudio's word and character error rates, where each cell of the
table needs the one to its left. The pooling behind `min_cllr` is here too: a
block that merges with the one before it may have to merge again. So is the
search behind `f0`, where how likely a pitch is in one frame depends on all of
them in the frame before.

There is nothing to call. Install it next to kudio 5.2 or later and kudio uses
it; remove it, or set `KUDIO_FAST=off`, and kudio runs its own Python again.
The results are kudio's own. The error counts, `min_cllr` and `f0` are the same;
the enhancement is to the bit for the offline paths except MMSE-STSA, and within
one float32 ulp per sample for the rest ([Same results](#same-results)). That is
where numpy's exp, log10 and power and scipy's E1 come from the C library, as on
the one machine every figure here was measured on, a Windows 11 x64 PC without
AVX-512; with numpy's AVX-512 code, or the Windows wheels of scipy 1.13 and
1.10, up to three more paths move to the second kind.

## Install

```bash
pip install kudio-fast
```

beside kudio. kudio 5.2 and later look for it and use it; kudio 5.0 does not
look for it and keeps to its own Python, kudio-fast installed or not. There are
wheels for Windows x64 and for Linux x86_64 and aarch64 (manylinux), one per
platform for CPython 3.9 and later, the free-threaded builds excepted, and there
`pip install "kudio[fast]"` installs the two together. This package depends on
numpy alone; it reads which Euler constant the installed scipy uses, and kudio
brings scipy.

Anywhere else `pip install kudio-fast` builds it from source, which needs Rust,
and `pip install "kudio[fast]"` installs kudio alone, without an error, to run
its own Python. A Mac is one such place: there is no wheel for macOS, and 0.2
has not been tested there. Some machines have no wheel either, but
`kudio[fast]` cannot tell them from those that do and builds this package there
too: musl Linux such as Alpine on x86_64 or aarch64, a 32-bit Python on 64-bit
Windows or Linux, and the free-threaded build of CPython 3.14. On the
free-threaded 3.13 it does not build, with Rust or without: PyO3 0.29, which it
is written with, takes the free-threaded builds from 3.14 on.

## What runs here

| kudio | What moves to Rust |
|---|---|
| `estimate_noise_psd`, and the noise inside `spectral_enhance` and `compare_enhancers` | the `mcra`, `minimum` and `initial` trackers, frame by frame |
| `spectral_enhance` with `wiener`, `mmse_stsa`, `logmmse`, `omlsa` | the decision-directed loop with the gain rule |
| `spectral_enhance` with `specsub`, `multiband` | the gains |
| `StreamEnhancer` | each frame: window, FFT, tracker, gains, inverse FFT, overlap-add |
| `trad_enhance` | the frame loop |
| `wer`, `cer`, `word_errors`, `char_errors` | the edit-distance table |
| `min_cllr` | the pooling of the blocks |
| `f0` | the search for the likeliest course through the frames |

Everything else stays in kudio: every check on the input and its refusals,
which are the same with or without this package; the STFT and its inverse; the
`quantile` estimator; the spectral gate's mask; for the error rates, splitting
the text, counting, and the pairs with a single token left to align on one side,
where Python is as fast; for `min_cllr`, the sort, the ties and the cost; for
`f0`, how likely each pitch is in each frame. A setting given as a numpy scalar
(`alpha=np.float32(0.9)`) keeps the loop it goes into in Python too, because
numpy then works some steps in another precision, and these loops follow numpy's
rules for Python numbers only.

If one of these loops fails inside, a panic in Rust, Python gets a
`PanicException`. It derives from `BaseException` and not from `Exception`, so
`except Exception` does not catch it.

A `StreamEnhancer` whose frames run here copies with `copy.deepcopy` and
pickles as it does without this package, part way through a stream too. The
core is made again from its settings and handed what its tracker and gain rule
have learnt and what it still holds of the overlap-add, so the copy goes on to
the bit as the original would, on the same machine: the FFT picks its code by
the CPU, and another machine can round differently. The saved state carries a
version, and a kudio-fast that reads another one refuses it rather than guess.
A stream pickled this way needs kudio-fast installed where it is loaded.

## Same results

Every figure in this section comes from one machine, an Intel Core i5-13600K
under Windows 11 (x64, no AVX-512), and three sets of packages: Python 3.13.9
with numpy 2.5.5 and scipy 1.18.1, Python 3.9.13 with numpy 2.0.2 and scipy
1.13.1, and Python 3.9.13 with numpy 1.24.4 and scipy 1.10.1. A figure that
holds for only some of them says which. Nothing here has been measured on Linux
or macOS, or on a processor with AVX-512.

The edit distance is whole numbers from end to end, and the tests hold it equal
to both of kudio's own ways of filling the table. So are the blocks of
`min_cllr`, which the tests hold equal to kudio's, and the value to the bit. The
search of `f0` is float64 additions and comparisons in the order numpy does
them, and the tests hold the pitch, the voicing and the probability to the bit.
The rest of this section is about the enhancement.

Each loop does the arithmetic of the kudio code it stands for, in the same order
and the same precision: float32 where numpy works in float32 (`spectral_enhance`
hands `specsub` and `multiband` float32 power), numpy's pairwise summation for
the band sums, a buffer of 8192 elements at a time where numpy sums that way
(2.0 and 1.24 do; it matters for bands wider than that), and E1 by the same
algorithm as scipy, with whichever Euler constant the installed scipy uses
(scipy 1.15 and later use the double nearest it, earlier releases one ulp
below). Two things are done differently:

- `mmse_stsa` needs I0 and I1 scaled by exp(-x), at v/2, in Ephraim and Malah's
  eq. (7). scipy's `ive` goes through AMOS; this package uses the power series
  up to 20 and the asymptotic series past it. Against values worked out to 60
  digits, on every twentieth point of the test grids, this one is within 9
  ulps; scipy's is within 5, except I1 below 1, where it is up to 27 ulps off.
  On the whole grids the two differ by up to 13 ulps, 31 for I1 below 1, and the
  gains, the decision-directed feedback included, by up to 14 ulps on the test
  spectrograms: 13 in float32 with all three scipy releases, and in float64 12
  with scipy 1.18.1 and 1.13.1 and 14 with 1.10.1. NaN, the infinities and x
  past 1073741823.5, where AMOS gives up, give NaN here, and in scipy from 1.13
  on; scipy 1.10.1 still takes x up to 2^30. Porting AMOS's complex arithmetic
  step for step is more than this is worth, and calling scipy's `ive` from the
  loop would give its result at its cost. The Python MMSE-STSA stream calls it
  twice a frame, for I0 and I1 at 257 bins each, and those two calls, timed on
  their own, take 42.9 µs a frame (the middle of three runs, with Python 3.13.9,
  numpy 2.5.5 and scipy 1.18.1). That is three times the 14.2 µs a whole frame
  takes with this package in the speed table (17.7 ms for 1250 frames), and
  calling them from Rust only adds to it. So with scipy's `ive` the stream could
  be at most 2.2 times as fast as in Python (95.1 µs a frame, 118.9 ms for 1250)
  instead of 6.7; that bound is worked out, not measured.
- `StreamEnhancer` and `trad_enhance` use the FFT of
  [realfft](https://crates.io/crates/realfft) instead of numpy's pocketfft,
  so their float64 results differ in the last bits.

The kernels take exp, log10 and power from the C library, as scipy's E1 does.
numpy does too on processors without AVX-512; with AVX-512 it has versions of
its own, which can differ from the C library's in the last bit, and then
`logmmse`, `omlsa` and `multiband` are no longer equal to the bit either. The
tests check which is the case: where numpy's three agree with the C library's,
those paths have to be equal to the bit, and otherwise they are held to 64 ulps
of a gain and to the bound below for the output. The 64 leaves room over a
simulation, not a measurement: with a last bit of numpy's exp and log10 put off
at random in kudio's own code, log-MMSE gains moved by up to 20 ulps and OM-LSA
gains by 15. scipy's E1 is the same story: scipy 1.18.1 on
Windows matches the kernel to the bit, but the Windows wheels of scipy 1.13.1
and 1.10.1 take exp(-x) from an exp an ulp off the C library's for one x in
seven above 1, which puts E1 up to 2 ulps off and, on the test spectrograms,
the log-MMSE gains up to 4 ulps and the OM-LSA gains up to 8. The float32
outputs of the log-MMSE and OM-LSA cases in the table below were still equal to
the bit when it was run again with numpy 2.0.2 and scipy 1.13.1.

`tools/compare_with_kudio.py` runs every enhancement call both ways on the same
input:
seven sample rates from 8 to 192 kHz; speech-like clips, white noise, digital
silence, noise at 1e-30, clipped noise and a single click, in float32 or
float64; eight frame geometries, from a 64-point boxcar to a 2048-point
Blackman, an odd 511 and a 400/160 among them; blocks of 1 to 3000 samples for
the stream; and 16 lengths from 0 to 4097 samples. Seed 5 gives, with Python
3.13.9, numpy 2.5.5 and scipy 1.18.1:

| Call | Cases | Not equal to the bit | Largest difference |
|---|---|---|---|
| `spectral_enhance` with `specsub`, `multiband`, `wiener`, `logmmse`, `omlsa`, `spectral_gate`, each over the four estimators | 488 each | 0 | |
| `spectral_enhance` with `mmse_stsa` | 488 | 13, all the click | 2.4e-16 of the peak |
| `StreamEnhancer`, each of the four rules over the three trackers | 370 each | 66 or 67 | one float32 ulp, or 3.3e-16 of the peak |
| `trad_enhance` | 58 | 7, all the click | 1.4e-16 of the peak |

The outputs are float32, which hides most last-bit differences. Where one
shows, it is of two kinds. A sample lands on the neighbouring float32 value:
one ulp of that sample, at most 9.9e-11 of the peak, in a sample 57 dB down.
Or a sample in the rounding noise of the FFT, below 1e-15 of the peak, moves
by up to 3.3e-16 of it; that happens around the click and at the ends of the
2048-point Blackman window, which starts at zero. Every refusal matched in
type and message. The tests hold each output sample of these paths to one
float32 ulp of kudio's, or to 2e-15 of the clip's peak where the sample is
rounding noise; the 9.9e-11 of the peak above is what one ulp came to in that
quiet sample, not a bound, as one ulp of a loud sample is larger.

## Speed

`tools/bench.py`: ten seconds of a harmonic voice under white noise at 5 dB
SNR, the fastest of five runs after a warm-up, on an Intel Core i5-13600K
under Windows 11 with Python 3.13.9, numpy 2.5.5 and scipy 1.18.1. Each figure
is the middle one of three runs of the script. Only kudio 5.2 and later use
this package, so the second column needs one of those.

| Call | kudio alone | with kudio-fast | |
|---|---:|---:|---:|
| `spectral_enhance` logmmse (the default) | 53.7 ms | 24.5 ms | 2.2x |
| `spectral_enhance` omlsa | 70.8 ms | 33.4 ms | 2.1x |
| `spectral_enhance` mmse_stsa | 100.3 ms | 23.1 ms | 4.3x |
| `spectral_enhance` wiener | 33.6 ms | 14.8 ms | 2.3x |
| `spectral_enhance` specsub | 27.1 ms | 12.7 ms | 2.1x |
| `spectral_enhance` multiband | 24.5 ms | 11.7 ms | 2.1x |
| `spectral_enhance` logmmse over `minimum` | 75.4 ms | 29.4 ms | 2.6x |
| `spectral_enhance` logmmse at 48 kHz | 163.2 ms | 72.6 ms | 2.2x |
| `estimate_noise_psd` mcra | 6.7 ms | 1.4 ms | 4.8x |
| `estimate_noise_psd` minimum | 16.1 ms | 2.8 ms | 5.8x |
| `compare_enhancers`, all seven methods | 589.4 ms | 364.8 ms | 1.6x |
| `StreamEnhancer` logmmse, 10 ms blocks | 79.9 ms | 25.9 ms | 3.1x |
| `StreamEnhancer` logmmse at 48 kHz, 10 ms blocks | 222.1 ms | 59.8 ms | 3.7x |
| `StreamEnhancer` mmse_stsa, 100 ms blocks | 118.9 ms | 17.7 ms | 6.7x |
| `trad_enhance` | 46.8 ms | 7.4 ms | 6.3x |

What is left of `spectral_enhance` is mostly the STFT, which is numpy's FFT
either way, and for log-MMSE and OM-LSA the exponential integral: up to a
hundred steps of two dependent divisions per bin, which have to stay as scipy
has them to give scipy's result. Four bins go through them side by side; one bin
at a time, log-MMSE stayed at about 1.5x. At 16 kHz and the default 512/128
frames, `StreamEnhancer` with log-MMSE in 10 ms blocks takes about 21 µs a frame
here and 64 µs in Python, where a new frame comes every 8 ms.

The error rates are timed another way, on the same machine and packages: kudio
5.0.1's Python and kudio 5.2 with this package take turns in one process bound
to one performance core, fifteen times each, with the usual desktop programs open.
The figures are the middle ones of three such runs. About 15% of the words are
wrong; the short texts draw on ten words of one letter, the long ones on a
thousand words.

| Call | Python | with kudio-fast | |
|---|---:|---:|---:|
| `wer`, 2,000 pairs of 12 words | 8.0 ms | 4.1 ms | 2.0x |
| `cer`, the same | 8.3 ms | 4.4 ms | 1.9x |
| `word_errors`, the same, one call a pair | 8.5 ms | 6.3 ms | 1.4x |
| `wer`, 100 pairs of 300 words | 108.4 ms | 9.7 ms | 11.1x |
| `cer`, the same | 606.7 ms | 69.9 ms | 8.6x |

With a short pair, what is left is the work around the table, which stays in
Python. Each call also checks its texts and looks for this package, so `wer` on
the whole lists gains more than a call for each pair.

`min_cllr` and `f0` are timed the same way, on one thread, and the figures are
the middle ones of five runs. The scores are normal, one target to ten others
for the long list and one to nine for the short; the voice is thirteen harmonics
of 140 Hz that swell and pause, at 16 kHz, clean and under white noise at 5 dB
SNR.

| Call | Python | with kudio-fast | |
|---|---:|---:|---:|
| `min_cllr`, 55,000 trials | 11.4 ms | 4.4 ms | 2.6x |
| `min_cllr`, 1,000 trials | 0.176 ms | 0.056 ms | 3.1x |
| `f0`, 10 s, clean | 99.8 ms | 61.9 ms | 1.6x |
| `f0`, 60 s, clean | 533.8 ms | 308.7 ms | 1.7x |
| `f0`, 10 s, 5 dB SNR | 140.6 ms | 108.3 ms | 1.3x |

`f0` gains less under noise. The search takes about as long as on the clean
voice, but how likely each pitch is in a frame stays in numpy, and that takes
longer the more troughs the frame's difference function has. In Python it is
about a third of the call on the clean voice and over half under the noise.

## Turning it off

```python
import kudio

kudio.use_fast("off")      # kudio's own Python, as without this package
kudio.use_fast("require")  # stop rather than run one of these loops in Python
kudio.use_fast("auto")     # the default: here where it works, Python elsewhere
```

`KUDIO_FAST=off` (or `0`), `auto` or `require` in the environment sets the same
for a whole run, any other value is an error, and `use_fast()` beats it.
`spectral_enhance`, `estimate_noise_psd`, `trad_enhance`, the error rates,
`min_cllr` and `f0` look on every call, and a `StreamEnhancer` when it is made
and on `reset()`; its `backend` says which loops it runs, and kudio's worker
processes are given the setting too. `require` covers the loops under
[What runs here](#what-runs-here) and nothing else.
`kudio.fast_info()` gives the mode, whether this package can be used, its
version and, where it cannot be, why: `'not installed'`, `'no compiled module'`,
`'does not import'` or `'other interface'`. `kudio --version` prints the same on
its second line.

A kudio-fast that is installed and does not import, or whose interface the
installed kudio does not know, is left alone, with one warning in kudio's log.
The build without compiled loops, this package's Python with no `_kernels`, is
left alone without a word: its `import kudio_fast` stops with a
`ModuleNotFoundError` named `kudio_fast._kernels`, and its WHEEL file says a
pure-Python wheel. That build is for the platforms with no wheel of their own
and is not on PyPI yet.

kudio-fast changes its interface only with a new minor version, and only when
something it already has must change. So kudio's `[fast]` asks for one series of
it, kudio 5.2's for 0.2.x.

## Tests

```bash
pip install maturin
maturin develop --release
pip install pytest scipy kudio
pytest
```

`tests/test_kernels.py` holds each loop to kudio's own Python pieces, the
tracker classes, the gain functions, the two ways of filling the edit-distance
table, the pooling of `min_cllr` and the search of `f0`, and runs with any kudio
from 5.0. `tests/test_with_kudio.py` runs kudio's public calls under
`KUDIO_FAST=0` and without it, refusals included; it needs kudio 5.2 or later,
which looks for this package. Under an older one it skips, or fails with
`KUDIO_REQUIRE_HOOK=1`, for a run that is there to test it and would otherwise
pass on the skip. It also installs this package without `_kernels` in
a folder of its own and checks what kudio makes of it: nothing said for the
pure-Python wheel, one warning for a platform wheel that lost them.
`tests/test_without_kernels.py` checks that `import kudio_fast` without
`_kernels` stops with the error kudio goes by, and `tests/test_pickle.py` copies
and pickles a `StreamCore` part way through a stream and holds what follows to
the bit, and checks what a state that does not fit is refused with; neither
needs kudio. The tests that feed NaN and infinities in run in a child process
with a time limit, so that a loop that did not end fails them instead of hanging
the run. At the end of a run `tests/conftest.py` prints a table: the largest
difference from kudio each kernel test saw, for the tests that compare through
`ulps`, `same_or_near` and `multiband_near`, and whether this machine got the
to-the-bit bounds or the looser ones; it changes nothing about what passes.
`cargo test` checks that working out E1 four values at a time gives what one at
a time does, and that `ive` and MMSE-STSA come back from NaN.

## Building from source

Rust 1.87 or later and [maturin](https://www.maturin.rs/):

```bash
maturin build --release
```

The wheel lands in `target/wheels`. It is built against the stable ABI of
CPython 3.9, so one wheel serves 3.9 and every later CPython, the free-threaded
builds excepted.

## Licence

MIT, see [LICENSE](https://github.com/recklight/kudio-fast/blob/master/LICENSE). Author: RL.
