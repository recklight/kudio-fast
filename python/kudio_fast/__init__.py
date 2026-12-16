"""Compiled loops for kudio's speech enhancement, word error rates, min C_llr and pitch tracking.

kudio 5.2 and later pick this package up on their own once it is installed
(``pip install kudio-fast``) and run these loops here instead of in Python: the
noise trackers ``mcra``, ``minimum`` and ``initial``, the decision-directed
rules ``wiener``, ``mmse_stsa``, ``logmmse`` and ``omlsa``, ``specsub``,
``multiband``, the frames of ``StreamEnhancer`` and the frame loop of
``trad_enhance``, the edit distance behind ``wer``, ``cer``, ``word_errors`` and
``char_errors``, the pooling behind ``min_cllr`` and the search behind ``f0``.
kudio still checks every input and refuses what it refuses before anything gets
here. ``kudio.use_fast("off")``, or ``KUDIO_FAST=off`` in the environment, keeps
kudio on its own Python.

Each function does the arithmetic of its kudio counterpart in the same order
and precision, so most give kudio's results to the bit. The exceptions, and
how far they are off, are listed in the README.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# The build without compiled loops, a pure-Python wheel for the platforms there
# are none for, is this package without _kernels, and kudio tells it from a
# broken install by the wheel and by what stops here: a ModuleNotFoundError
# whose name is kudio_fast._kernels. ``from kudio_fast import _kernels`` would
# stop with a plain ImportError that does not name it, so it is not written so.
import kudio_fast._kernels as _kernels  # noqa: PLR0402

__version__ = "0.2.0"

#: The interface kudio checks for before it uses this package: every function
#: that was there under this number still takes and gives the same. A function
#: added leaves it as it is, and kudio asks for that one by name. It changes
#: only with a new minor version.
API = 1

__all__ = [
    "API", "StreamCore", "decision_directed", "edit_cost", "exp1", "ive", "multiband_gains",
    "numpy_sum_chunk", "pool_blocks", "scipy_euler", "search_pitch", "subtraction_gains",
    "track_noise", "trad_frames",
]

#: Euler's constant as scipy 1.15 and later write it (xsf), the double
#: nearest the true value, and as specfun wrote it, one ulp lower, which
#: scipy kept until then. Which one is in use moves E1 by up to 8 ulps.
XSF_EULER = 0.5772156649015329
SPECFUN_EULER = 0.5772156649015328

_euler: float | None = None
_chunks: bool | None = None


def scipy_euler() -> float:
    """The constant the installed scipy's ``exp1`` takes for Euler's gamma.

    Found once, by computing E1 at 96 points under 1, where the two differ,
    both ways and keeping the one that agrees with scipy at more of them.
    Without scipy it is the newer constant.
    """
    global _euler
    if _euler is None:
        try:
            from scipy.special import exp1 as scipy_exp1
        except ImportError:
            _euler = XSF_EULER
        else:
            x = np.linspace(0.01, 1.0, 96)
            want = scipy_exp1(x)
            hits = {c: int(np.count_nonzero(_kernels.exp1(x, c) == want))
                    for c in (XSF_EULER, SPECFUN_EULER)}
            _euler = max(hits, key=hits.get)
    return _euler


def numpy_sum_chunk() -> int:
    """How many elements numpy's ``sum`` takes at a time: 0 where it runs
    the pairwise sum over a whole row, as recent releases do, else its buffer
    size, ``np.getbufsize()``, as 2.0 and 1.24 do. Which of the two is found
    once, on three buffers and a bit of numbers of both signs over sixteen
    decades, whose sum the two orders round differently; the buffer size is
    read on every call, since it can be changed."""
    global _chunks
    size = np.getbufsize()
    if _chunks is None:
        _chunks = False
        for seed in range(1, 20):
            rng = np.random.default_rng(seed)
            n = 3 * size + 77
            x = rng.standard_normal(n) * 10.0 ** rng.uniform(-8.0, 8.0, n)
            pieces = _kernels.row_sum(x, size)
            if pieces != _kernels.row_sum(x, 0):
                _chunks = bool(x.sum() == pieces)
                break
    return size if _chunks else 0


def _f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def exp1(x) -> np.ndarray:
    """E1(x) for x > 0, as the installed scipy computes it."""
    x = np.asarray(x, dtype=np.float64)
    return _kernels.exp1(_f64(x.ravel()), scipy_euler()).reshape(x.shape)


def ive(nu: int, x) -> np.ndarray:
    """exp(-|x|) I_nu(x) for nu 0 or 1: within 13 ulps of scipy's, and of I1
    under 1 within 31, where scipy's is the further off. NaN, the infinities
    and |x| past 1073741823.5 give NaN, as scipy's does from 1.13 on."""
    x = np.asarray(x, dtype=np.float64)
    return _kernels.ive(int(nu), _f64(x.ravel())).reshape(x.shape)


def track_noise(power, method: str, settings: Sequence[float]) -> np.ndarray:
    """The noise PSD of every frame of *power* ``(frames, bins)``.

    *settings* are the tracker's own, in the order its class takes them:
    ``mcra`` ass, ad, ap, delta, window; ``initial`` n_frames; ``minimum``
    window, bias, smoothing.
    """
    return _kernels.track_noise(_f64(power), method, [float(v) for v in settings])


def decision_directed(power, noise, rule: str, alpha: float, *, q: float = 0.0,
                      g_min: float = 0.0) -> np.ndarray:
    """The gains of every frame under the decision-directed estimate.

    *rule* is ``wiener``, ``mmse_stsa``, ``logmmse`` or ``omlsa``; *q* and
    *g_min* are read by ``omlsa`` alone. Float32 power is widened first, which
    is what numpy does to it in every step that reads it.
    """
    return _kernels.decision_directed(_f64(power), _f64(noise), rule, float(alpha),
                                      scipy_euler(), float(q), float(g_min))


def subtraction_gains(power, noise, over_subtraction: float,
                      spectral_floor: float) -> np.ndarray:
    """Power spectral subtraction as a gain. *power* may be float32 or
    float64; each is handled the way numpy handles it."""
    power = np.ascontiguousarray(power)
    if power.dtype == np.float32:
        return _kernels.subtraction_gains_f32(power, _f64(noise), float(over_subtraction),
                                              float(spectral_floor))
    return _kernels.subtraction_gains(_f64(power), _f64(noise), float(over_subtraction),
                                      float(spectral_floor))


def multiband_gains(power, noise, edges: Sequence[int], spectral_floor: float) -> np.ndarray:
    """Spectral subtraction with a factor per band between *edges*. The gains
    come back in float32 for float32 power, as numpy's do."""
    power = np.ascontiguousarray(power)
    edges = [int(e) for e in edges]
    chunk = numpy_sum_chunk()
    if power.dtype == np.float32:
        return _kernels.multiband_gains_f32(power, _f64(noise), edges, float(spectral_floor),
                                            chunk)
    return _kernels.multiband_gains(_f64(power), _f64(noise), edges, float(spectral_floor),
                                    chunk)


def trad_frames(y, window) -> np.ndarray:
    """The frame loop of ``trad_enhance`` on *y*, padded to whole 256-sample
    hops, with the 512-point Hamming *window*; before the final scaling."""
    return _kernels.trad_frames(_f64(y), _f64(window))


def edit_cost(a: Sequence[int], b: Sequence[int], weight: int) -> int:
    """The lowest cost of aligning *a* with *b*, a hit costing -1 and every
    substitution, deletion and insertion *weight*. The tokens come as ints,
    the same one for tokens that are equal. Ctrl-C stops a long one."""
    return _kernels.edit_cost(a, b, weight)


def pool_blocks(hits, sizes) -> tuple[np.ndarray, np.ndarray]:
    """``(hits, sizes)`` of each block of the pool-adjacent-violators fit, for
    *hits* targets among *sizes* trials at each distinct score, rising."""
    return _kernels.pool_blocks(np.ascontiguousarray(hits, dtype=np.int64),
                                np.ascontiguousarray(sizes, dtype=np.int64))


def search_pitch(value: np.ndarray, same, other, never: float, voiced, unvoiced,
                 back: np.ndarray, jump: np.ndarray) -> None:
    """Take the search behind kudio's ``f0`` on by the frames of *voiced* and
    *unvoiced*, any but the first of a clip.

    The arrays are those of kudio's ``_Search``, in logarithms: *value* the
    states between their edges, *same* and *other* the moves that keep voicing
    and those that change it, *never* what a move further than those costs.
    *value* is brought up to the last frame in place, and the rows of *back*
    and *jump*, one for each frame, are filled; these three have to be
    C-contiguous. Nothing may be NaN.
    """
    _kernels.search_pitch(value, _f64(same), _f64(other), float(never), _f64(voiced),
                          _f64(unvoiced), back, jump)


class StreamCore:
    """The frames of a ``StreamEnhancer``: window, FFT, noise tracker,
    decision-directed gains, inverse FFT and overlap-add.

    It copies and pickles with what it has learnt and what it still holds, so
    a copy taken part way through a stream goes on as the original would.

    :param window: the analysis and synthesis window, *n_fft* points.
    :param hop: samples between frames.
    :param steady: the summed squared window at each place within a hop.
    :param tracker: ``mcra``, ``initial`` or ``minimum``, with *settings* as
        :func:`track_noise` takes them.
    :param rule: one of the decision-directed rules, with *alpha*, and *q*
        and *g_min* for ``omlsa``.
    :param floor: the lowest gain, applied before the inverse FFT.
    """

    def __init__(self, window, hop: int, steady, tracker: str, settings: Sequence[float],
                 rule: str, alpha: float, floor: float, *, q: float = 0.0,
                 g_min: float = 0.0):
        self._core = _kernels.StreamCore(
            _f64(window), int(hop), _f64(steady), tracker, [float(v) for v in settings],
            rule, float(alpha), scipy_euler(), float(floor), float(q), float(g_min))

    def consume(self, samples) -> np.ndarray:
        """Every whole frame of *samples*, one hop apart from the first; the
        finished output, a hop of float32 per frame."""
        return self._core.consume(_f64(samples))

    def drain(self) -> np.ndarray:
        """What is still held, up to the last sample a frame reached; then
        nothing is."""
        return self._core.drain()

    def reset(self) -> None:
        """Back to a new stream."""
        self._core.reset()
