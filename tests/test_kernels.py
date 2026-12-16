"""Each kernel against the kudio code it stands in for.

kudio's own Python is the reference here: its tracker classes, gain rules and
private gain functions, its two ways of filling the edit-distance table, its
pooling and its pitch search, with KUDIO_FAST=0 so that a kudio which already
uses this package does not end up compared with itself. Where the kernel does
the same arithmetic in the same order the results have to be equal to the bit.
MMSE-STSA's Bessel functions cannot be, and have a bound in ulps that the
README gives as well. So do log-MMSE, OM-LSA and multiband where numpy has
exp, log10 or power of its own rather than the C library's, and log-MMSE and
OM-LSA where scipy's E1 has (libm.py).
"""
import json
import random

import numpy as np
import pytest
from child import in_a_child
from libm import LIBM, SCIPY_LIBM

import kudio_fast

spectral = pytest.importorskip("kudio.enhance.spectral")
wer = pytest.importorskip("kudio.core.wer")
verification = pytest.importorskip("kudio.core.verification")
yin = pytest.importorskip("kudio.core._yin")
scipy_special = pytest.importorskip("scipy.special")

#: (frames, bins): one bin and one frame, a few, and the bin counts of
#: 256-, 512-, 1024- and 8192-point frames
SHAPES = [(1, 1), (2, 3), (9, 129), (80, 257), (40, 513), (6, 4097)]

TRACKERS = [
    ("mcra", {}),
    ("mcra", {"window": 7, "delta": 3.0, "ass": 0.6}),
    ("mcra", {"window": 1}),
    ("initial", {}),
    ("initial", {"n_frames": 1}),
    ("initial", {"n_frames": 500}),
    ("minimum", {}),
    ("minimum", {"window": 1, "bias": 2.0}),
    ("minimum", {"window": 3, "smoothing": 0.0}),
]


@pytest.fixture(autouse=True)
def kudio_in_python(monkeypatch):
    monkeypatch.setenv("KUDIO_FAST", "0")


def power(shape, seed=0, dtype=np.float64):
    """Exponential power with a tilt across the bins and a loud stretch in the
    middle, floored where kudio floors it."""
    rng = np.random.default_rng(seed)
    frames, bins = shape
    p = rng.exponential(1.0, shape) * np.linspace(0.05, 4.0, bins)
    p[frames // 3: 2 * frames // 3] *= 300.0
    return np.maximum(p, 1e-12).astype(dtype)


def settings_of(tracker):
    if isinstance(tracker, spectral._MCRATracker):
        return [tracker.ass, tracker.ad, tracker.ap, tracker.delta, tracker.window]
    if isinstance(tracker, spectral._InitialTracker):
        return [tracker.n_frames]
    return [tracker.window, tracker.bias, tracker.smoothing]


def ulps(got, want):
    """The largest difference in units of the last place of *want*."""
    return float(np.max(np.abs(got - want) / np.spacing(np.abs(want))))


def same_or_near(got, want, ulp=64):
    """To the bit where numpy's exp and power and scipy's E1 are the C
    library's; else within *ulp*. The 64 leaves room over a simulation, numpy's
    exp and log10 put a last bit off at random in kudio's own code, which moved
    log-MMSE gains by 20 ulps and OM-LSA gains by 15; no machine where numpy's
    differ has been measured. The E1 of scipy 1.13.1 and 1.10.1 (their
    Windows wheels, on Windows 11 x64) moves log-MMSE gains by up to 4 ulps
    here and OM-LSA gains by up to 8."""
    if LIBM and SCIPY_LIBM:
        assert np.array_equal(got, want)
    else:
        assert ulps(got, want) <= ulp


def multiband_near(got, want):
    """To the bit where numpy's log10 is the C library's. Else a band's
    factor can move by an ulp, and where the subtraction nearly cancels that
    moves a float64 gain far more than an ulp of it: 8.4e-15 in the same
    simulation as above, with float32 gains not moving at all. Both bounds
    leave room over that; no machine has been measured."""
    if LIBM:
        assert np.array_equal(got, want)
    else:
        bound = 1e-13 if want.dtype == np.float64 else 2.5e-7
        assert np.max(np.abs(got.astype(np.float64) - want)) <= bound


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("method,kwargs", TRACKERS, ids=lambda v: str(v))
def test_trackers_give_kudios_noise_to_the_bit(shape, method, kwargs):
    p = power(shape)
    tracker = spectral.make_noise_tracker(method, **kwargs)
    want = np.stack([tracker.update(frame) for frame in p])
    settings = settings_of(spectral.make_noise_tracker(method, **kwargs))
    got = kudio_fast.track_noise(p, method, settings)
    assert got.dtype == np.float64 and got.shape == want.shape
    assert np.array_equal(got, want)


def test_a_tracker_takes_a_transposed_or_float32_spectrogram_as_kudio_does():
    p = np.asfortranarray(power((50, 257)))
    tracker = spectral.make_noise_tracker("mcra")
    want = np.stack([tracker.update(frame) for frame in np.asarray(p, dtype=np.float64)])
    assert np.array_equal(kudio_fast.track_noise(p, "mcra", [0.8, 0.95, 0.2, 5.0, 100]), want)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("rule", ["wiener", "logmmse", "omlsa", "mmse_stsa"])
def test_decision_directed_gains(shape, dtype, rule):
    p = power(shape, seed=1, dtype=dtype)
    noise = spectral.estimate_noise_psd(p)
    settings = spectral.METHODS[rule].defaults()
    want = spectral._decision_directed(p, noise, settings["alpha"],
                                       spectral.make_gain_rule(rule, settings))
    g_min = 10.0 ** (settings["gain_floor_db"] / 20.0)
    got = kudio_fast.decision_directed(p, noise, rule, settings["alpha"],
                                       q=settings.get("q", 0.0), g_min=g_min)
    assert got.dtype == np.float64 and got.shape == want.shape
    if rule == "mmse_stsa":
        # ive goes through AMOS in scipy and through its own series here. On
        # Windows 11 x64 these shapes gave at most 13 ulps in float32 and 12
        # in float64, 14 with numpy 1.24.4 and scipy 1.10.1
        assert ulps(got, want) <= 32
    elif rule == "wiener":
        assert np.array_equal(got, want)
    else:
        same_or_near(got, want)


@pytest.mark.parametrize("q,alpha,floor_db",
                         [(0.01, 0.5, -80.0), (0.95, 0.999, 0.0), (0.5, 0.9, -40.0)])
def test_omlsa_over_its_whole_range(q, alpha, floor_db):
    p = power((60, 257), seed=2)
    noise = spectral.estimate_noise_psd(p, "minimum")
    settings = {"q": q, "alpha": alpha, "gain_floor_db": floor_db}
    want = spectral._decision_directed(p, noise, alpha, spectral.make_gain_rule("omlsa", settings))
    got = kudio_fast.decision_directed(p, noise, "omlsa", alpha, q=q,
                                       g_min=10.0 ** (floor_db / 20.0))
    same_or_near(got, want)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("over,floor", [(2.0, 0.002), (1.0, 0.0), (8.0, 0.2), (3, 0)])
def test_spectral_subtraction_to_the_bit(shape, dtype, over, floor):
    p = power(shape, seed=3, dtype=dtype)
    noise = spectral.estimate_noise_psd(p, "initial")
    want = spectral._subtraction_gains(p, noise, over, floor)
    got = kudio_fast.subtraction_gains(p, noise, over, floor)
    assert got.dtype == want.dtype and np.array_equal(got, want)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("bands", [2, 6, 32])
def test_multiband_to_the_bit(shape, dtype, bands):
    """float32 power keeps its estimate in float32, as numpy's np.empty_like
    does; more bands than bins leaves some of them empty."""
    p = power(shape, seed=4, dtype=dtype)
    noise = spectral.estimate_noise_psd(p)
    want = spectral._multiband_gains(p, noise, bands, 0.002)
    edges = np.linspace(0, shape[1], bands + 1).astype(int)
    got = kudio_fast.multiband_gains(p, noise, edges, 0.002)
    assert got.dtype == want.dtype
    multiband_near(got, want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("bufsize", [8192, 1024])
def test_multiband_band_sums_are_numpys_over_a_wide_band(dtype, bufsize):
    """Bands wider than numpy's buffer, 8192 elements unless it is set
    otherwise: numpy 2.0 and 1.24 sum them a buffer at a time, recent numpy
    in one, and the kernel has to do what the numpy installed does."""
    p = power((3, 33001), seed=5, dtype=dtype)
    noise = spectral.estimate_noise_psd(p)
    saved = np.setbufsize(bufsize)
    try:
        for bands in (2, 3, 5):
            want = spectral._multiband_gains(p, noise, bands, 0.002)
            edges = np.linspace(0, 33001, bands + 1).astype(int)
            multiband_near(kudio_fast.multiband_gains(p, noise, edges, 0.002), want)
    finally:
        np.setbufsize(saved)


def test_numpy_sum_chunk_is_what_numpy_does():
    """On numbers whose sum the two orders round differently."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(50000) * 10.0 ** rng.uniform(-8.0, 8.0, 50000)
    assert kudio_fast._kernels.row_sum(x, 0) != kudio_fast._kernels.row_sum(x, 8192)
    assert kudio_fast._kernels.row_sum(x, kudio_fast.numpy_sum_chunk()) == x.sum()


def test_exp1_is_scipys_to_the_bit():
    """Where scipy's E1 takes exp and log from the C library. The Windows
    wheels of scipy 1.13.1 and 1.10.1 do not: their exp(-x) is an ulp off
    the C library's for one x in seven above 1, which puts E1 up to 2 ulps
    off; their log, at 6 of 40000 points under 1."""
    x = np.concatenate([np.geomspace(1e-12, 1.0, 40000), np.linspace(1.0, 700.0, 40000),
                        [1.0, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0)]])
    got, want = kudio_fast.exp1(x), scipy_special.exp1(x)
    if SCIPY_LIBM:
        assert np.array_equal(got, want)
    else:
        assert ulps(got, want) <= 2


def test_the_euler_constant_is_the_installed_scipys():
    x = np.linspace(0.01, 1.0, 5000)
    other = ({kudio_fast.XSF_EULER, kudio_fast.SPECFUN_EULER} - {kudio_fast.scipy_euler()}).pop()
    mine = kudio_fast._kernels.exp1(x, kudio_fast.scipy_euler())
    theirs = kudio_fast._kernels.exp1(x, other)
    want = scipy_special.exp1(x)
    assert np.count_nonzero(mine != want) < np.count_nonzero(theirs != want)


@pytest.mark.parametrize("nu", [0, 1])
def test_ive_within_a_few_ulps_of_scipy(nu):
    """Against values worked out to 60 digits, on every twentieth point of
    these grids, this ive is within 9 ulps everywhere and scipy's within 5,
    except I1 under 1, where scipy's goes through a logarithm and an
    exponential and is up to 27 ulps off while this one is within 2: the same
    with scipy 1.18.1, 1.13.1 and 1.10.1 on Windows 11 x64. Hence the wider
    bound there."""
    small = np.geomspace(1e-12, 1.0, 20000)
    large = np.concatenate([np.linspace(1.0, 20.0, 30000), np.linspace(20.0, 350.0, 30000)])
    assert ulps(kudio_fast.ive(nu, large), scipy_special.ive(nu, large)) <= 16
    assert ulps(kudio_fast.ive(nu, small), scipy_special.ive(nu, small)) <= (4 if nu == 0 else 40)
    assert kudio_fast.ive(nu, [0.0])[0] == scipy_special.ive(nu, 0.0)


def test_ive_refuses_an_order_it_does_not_have():
    with pytest.raises(ValueError, match="orders 0 and 1"):
        kudio_fast.ive(2, [1.0])


@pytest.mark.parametrize("nu", [0, 1])
def test_ive_gives_nan_where_scipy_does_and_takes_a_negative_x(nu):
    """NaN, the infinities and |x| past 1073741823.5, where AMOS gives up, are
    NaN in scipy and here. scipy 1.10.1 still takes x up to 2^30, so no point
    falls between the two. Below 0, I0 is even and I1 odd, in both."""
    nan = [np.nan, np.inf, -np.inf, 2.0 ** 31, 1e300, -1e300, np.finfo(np.float64).max]
    x = np.array([1e-12, 0.5, 1.0, 19.5, 20.0, 20.5, 350.0, 1e4, 3e7, 1e9, 1073741823.5])
    got = np.array(json.loads(in_a_child("""
        import json
        import sys
        import kudio_fast
        nu, points = int(sys.argv[1]), json.loads(sys.argv[2])
        print(json.dumps(kudio_fast.ive(nu, points).tolist()))
    """, nu, json.dumps(nan + list(-x) + list(x)))))
    assert np.isnan(scipy_special.ive(nu, nan)).all()
    assert np.isnan(got[:len(nan)]).all()
    down, up = got[len(nan):len(nan) + len(x)], got[len(nan) + len(x):]
    assert np.array_equal(down, up if nu == 0 else -up)
    # the bounds of the test above, I1 under 1 the widest
    far = 40 if nu == 1 else 16
    assert ulps(up, scipy_special.ive(nu, x)) <= far
    assert ulps(down, scipy_special.ive(nu, -x)) <= far


def test_mmse_stsa_takes_nan_infinity_and_no_noise_as_kudio_does(tmp_path):
    """A NaN in the power or the noise, an infinite power, which the fed-back
    estimate turns into NaN a frame later, or noise of 0, under some power or
    under none: NaN in that bin from then on, as in kudio, and every other
    gain as before. Run in a child process, so that a series that did not end
    on a NaN fails the test rather than hanging it."""
    p = power((12, 9), seed=2)
    noise = spectral.estimate_noise_psd(p)
    p[3, 2], p[5, 4], noise[7, 6], noise[8, 1] = np.nan, np.inf, np.nan, np.inf
    noise[9, 7] = p[10, 8] = noise[10, 8] = 0.0
    np.save(tmp_path / "power.npy", p)
    np.save(tmp_path / "noise.npy", noise)
    settings = spectral.METHODS["mmse_stsa"].defaults()
    in_a_child("""
        import sys
        from pathlib import Path
        import numpy as np
        import kudio_fast
        here = Path(sys.argv[1])
        gains = kudio_fast.decision_directed(np.load(here / "power.npy"),
                                             np.load(here / "noise.npy"), "mmse_stsa",
                                             float(sys.argv[2]))
        np.save(here / "gains.npy", gains)
    """, tmp_path, settings["alpha"])
    got = np.load(tmp_path / "gains.npy")
    with np.errstate(divide="ignore", invalid="ignore"):
        want = spectral._decision_directed(p, noise, settings["alpha"],
                                           spectral.make_gain_rule("mmse_stsa", settings))
    lost = np.isnan(want)
    bins = np.zeros_like(lost)
    bins[3:, 2] = bins[6:, 4] = bins[7:, 6] = bins[9:, 7] = bins[10:, 8] = True
    assert np.array_equal(lost, bins)
    assert np.array_equal(np.isnan(got), lost)
    assert ulps(got[~lost], want[~lost]) <= 32


def test_a_stream_core_fed_nan_or_infinity_comes_back_with_nan_from_there_on():
    """kudio refuses such a block before it gets this far, so only a core used
    on its own meets one. Every frame that takes in the bad sample gives NaN,
    and every frame after it does too, through the fed-back estimate and the
    tracker; what came out before the first of those frames is as it was. In
    a child process, for the same reason as the test above."""
    out = in_a_child("""
        import json
        import numpy as np
        import kudio_fast
        window = np.hanning(256)
        steady = (window ** 2).reshape(-1, 64).sum(axis=0)
        y = np.random.default_rng(0).standard_normal(3000)
        seen = {}
        for rule in ("wiener", "mmse_stsa", "logmmse", "omlsa"):
            for tracker, settings in (("mcra", [0.8, 0.95, 0.2, 5.0, 7]), ("initial", [6]),
                                      ("minimum", [3, 1.5, 0.85])):
                runs = []
                for value in (None, np.nan, np.inf):
                    z = y.copy()
                    if value is not None:
                        z[1500] = value
                    c = kudio_fast.StreamCore(window, 64, steady, tracker, settings, rule,
                                              0.98, 0.05)
                    runs.append(np.concatenate([c.consume(z), c.drain()]))
                clean = runs[0]
                for name, run in zip(("nan", "inf"), runs[1:]):
                    changed = np.flatnonzero(run.view(np.uint32) != clean.view(np.uint32))
                    seen[f"{rule} {tracker} {name}"] = [
                        len(clean), len(run), int(changed[0]),
                        bool(np.isnan(run[changed[0]:]).all())]
        print(json.dumps(seen))
    """)
    seen = json.loads(out)
    assert len(seen) == 24
    # the first frame to take in sample 1500 is the first that starts at
    # 1500 - 255 or later, on a whole hop
    first = -(-(1500 - 255) // 64) * 64
    for case, (n, m, changed, nan_on) in seen.items():
        assert (m, changed, nan_on) == (n, first, True), case


def edit_costs(a, b):
    """The kernel's cost and kudio's two, all at the weight kudio gives them."""
    weight = min(len(a), len(b)) + 1
    ids = {}
    a_ids, b_ids = ([ids.setdefault(t, len(ids)) for t in side] for side in (a, b))
    return (kudio_fast.edit_cost(a_ids, b_ids, weight), wer._cost_python(a, b, weight),
            wer._cost_rows(a, b, weight))


@pytest.mark.parametrize("a,b", [
    ("", ""), ("", "abc"), ("x", "x"), ("x", "y"), ("x", "abxcd"),
    ("a" * 60, "a" * 60), ("a" * 60, "b" * 60), ("a" * 60, "a" * 7), ("a" * 60, "b" * 7),
    ("ab", "ba" * 700), ("今天天氣很好我們去公園走走", "今天天汽不好我門去公園走"),
    (["the", "cat", "sat", "on", "the", "mat"], ["the", "cat", "sat", "on", "mat"]),
], ids=["empty", "one-empty", "one-hit", "one-miss", "one-in-five", "same", "nothing-shared",
        "cut-short", "cut-short-nothing-shared", "2-by-1400", "chinese", "words"])
def test_edit_cost_is_kudios_both_ways_round(a, b):
    for one, other in ((a, b), (b, a)):
        kernel, python, rows = edit_costs(one, other)
        assert kernel == python == rows


def test_edit_cost_is_kudios_on_random_pairs():
    rng = random.Random(5)
    for _ in range(1500):
        symbols = rng.choice(("ab", "abcde", "的一是不了在人有我他", [f"w{k}" for k in range(40)]))
        a, b = ([rng.choice(symbols) for _ in range(rng.randint(1, rng.choice((6, 30, 90))))]
                for _ in range(2))
        kernel, python, rows = edit_costs(a, b)
        assert kernel == python == rows, (a, b)


def test_edit_cost_past_32_bits():
    """A substitution and 69,999 insertions at 70,001 each, 4.9 billion. kudio
    would weigh this pair at 2; its own weights pass 32 bits only in a table
    too big for a test."""
    assert kudio_fast.edit_cost([0], [1] * 70_000, 70_001) == 70_000 * 70_001


#: for a child: what search_pitch takes at kudio's defaults for a block of 32
#: frames, and for 400. They are made beforehand, for numpy 1.24 lets go of the GIL
#: to make an array that large.
SEARCH = """
import numpy as np
def search(frames):
    moves = np.zeros((315, 41))
    return (np.zeros((2, 355)), moves, moves, -700.0, np.zeros((frames, 315)), np.zeros(frames),
            np.zeros((frames, 630), np.uint8), np.zeros(frames, np.int32))
block, long_block = search(32), search(400)
"""


@pytest.mark.parametrize("call", ["edit_cost([0] * 300, [1] * 300, 301)",
                                  "pool_blocks([1, 0] * 500, [1] * 1000)",
                                  "search_pitch(*block)"])
def test_short_calls_keep_the_gil(call):
    """Let go of, it goes to any other thread that is running Python and comes
    back a switch interval later, once for every pair of a corpus or block of a
    clip. The interval is a minute here, longer than the child gets. The first call
    is made before that: it loads numpy's C API, which lets go once whatever the
    length. The tenth of a second gives the other thread time to get as far as the
    gate: one still on its way there asks for the GIL at the old interval."""
    in_a_child(f"""
        import os, sys, threading, time
        import kudio_fast
        exec(sys.argv[1])
        gate = threading.Event()
        def spin():
            gate.wait()
            while True:
                pass
        threading.Thread(target=spin, daemon=True).start()
        kudio_fast.{call}
        time.sleep(0.1)
        sys.setswitchinterval(60)
        gate.set()
        until = time.perf_counter() + 0.5
        while time.perf_counter() < until:
            kudio_fast.{call}
        os._exit(0)
    """, SEARCH, timeout=30)


@pytest.mark.parametrize("short,long", [
    ("pool_blocks([1], [1])", "pool_blocks(ones, ones)"),
    ("search_pitch(*block)", "search_pitch(*long_block)")])
def test_long_calls_let_go_of_the_gil(short, long):
    """Another thread gets to run while a million scores are pooled, or 400 frames
    searched in one block. At a switch interval of a minute it would not otherwise,
    before the hundred calls are over; more than one is only there for a thread
    slow to wake."""
    in_a_child(f"""
        import sys, threading
        import kudio_fast
        exec(sys.argv[1])
        ones, gate, ran = np.ones(1_000_000, dtype=np.int64), threading.Event(), []
        def other():
            gate.wait()
            ran.append(True)
        threading.Thread(target=other, daemon=True).start()
        kudio_fast.{short}
        sys.setswitchinterval(60)
        gate.set()
        for _ in range(100):
            kudio_fast.{long}
            if ran:
                break
        assert ran
    """, SEARCH, timeout=60)


def test_ctrl_c_stops_edit_cost():
    """A million tokens a side, ten minutes and more if nothing stops it. The
    interrupt comes half a second in, from another thread, and goes the way of
    Ctrl-C: to the handler of SIGINT, in the main thread."""
    out = in_a_child("""
        import _thread, signal, threading, time
        import kudio_fast
        signal.signal(signal.SIGINT, signal.default_int_handler)
        a, b = [0] * 1_000_000, [1] * 1_000_000
        threading.Timer(0.5, _thread.interrupt_main).start()
        began = time.perf_counter()
        try:
            kudio_fast.edit_cost(a, b, 1_000_001)
        except KeyboardInterrupt:
            print(time.perf_counter() - began)
    """, timeout=60)
    assert float(out) >= 0.4            # the loop was running by then


def trial_lists():
    """(scores, whether each is a target), from hardly a tie to nothing else.
    Scores that rank the list the wrong way round merge at every step."""
    rng = np.random.default_rng(6)
    for trials in (2, 3, 40, 2000):
        for share in (0.02, 0.5, 0.9):
            target = rng.random(trials) < share
            target[:2] = True, False
            scores = rng.normal(size=trials) + 1.5 * target
            yield from ((scores, target), (np.round(scores, 1), target), (np.round(scores), target))
    target = np.arange(400) >= 300
    ranked = np.arange(400.0)
    yield from ((ranked, target), (-ranked, target), (np.zeros(400), target))
    for alone in (0, 200, 399):
        yield from ((ranked, np.arange(400) == alone), (ranked, np.arange(400) != alone))
    ends = np.where(ranked % 7 == 0, np.inf, np.where(ranked % 5 == 0, -np.inf, ranked % 11))
    yield from ((ends, target), (ends, ranked % 3 == 0))


def test_pool_blocks_is_kudios():
    seen = set()
    for scores, target in trial_lists():
        _, at = np.unique(scores, return_inverse=True)
        hits, sizes = np.bincount(at, target).astype(np.int64), np.bincount(at)
        got = kudio_fast.pool_blocks(hits, sizes)
        want = verification._pav_blocks(scores, target)
        for a, b in zip(got, want):
            assert a.dtype == b.dtype == np.int64 and np.array_equal(a, b)
        seen.add((len(hits), len(got[0])))
    assert {(400, 400), (400, 1)} <= seen       # nothing to merge, and a merge at every step


def test_pool_blocks_past_64_bits():
    """Two blocks of 2**33 trials, one target apart: one of the two products
    they are compared by is 2**63, which an i64 reads as below zero."""
    t, n = 2**30, 2**33
    for below, above, left in ((t, t - 1, [(2 * t - 1, 2 * n)]), (t - 1, t, [(t - 1, n), (t, n)])):
        hits, sizes = kudio_fast.pool_blocks([below, above], [n, n])
        assert list(zip(hits.tolist(), sizes.tolist())) == left


def test_pool_blocks_refuses_lists_that_do_not_pair_up():
    with pytest.raises(ValueError, match="got 2 and 3"):
        kudio_fast.pool_blocks([1, 0], [1, 1, 1])


def step(search, voiced, unvoiced):
    """kudio's _Search.push with the loop handed over, for all but a first frame."""
    stop = search.t + len(voiced)
    kudio_fast.search_pitch(search.value, search.same, search.other, np.log(yin._TINY), voiced,
                            unvoiced, search.back[search.t:stop], search.jump[search.t:stop])
    search.t = stop


def agree(got, want):
    assert np.array_equal(got.value, want.value)
    assert np.array_equal(got.back[1:], want.back[1:])
    assert np.array_equal(got.jump[1:], want.jump[1:])
    assert np.array_equal(got.path(), want.path())


def test_search_pitch_is_kudios():
    """The states, the way back and the course, in two pieces, the first of them
    empty for the shortest: with few pitches and many, no move allowed and moves
    of one byte and of two, and from nothing unlikely to every state as good."""
    rng = np.random.default_rng(9)
    far = {}
    for n, reach in ((1, 0), (2, 0), (3, 1), (30, 0), (60, 7), (128, 63), (130, 64), (315, 20)):
        for nothing in (0.0, 0.6, 0.99, 1.0):
            for frames in (1, 2, 60):
                p = rng.uniform(size=(frames, n + 1)) ** 4 + 1e-12
                p[rng.uniform(size=p.shape) < nothing] = 0
                seen = np.log(p + yin._TINY)
                got, want = yin._Search(n, reach, frames), yin._Search(n, reach, frames)
                got.push(seen[:1, :n], seen[:1, n])
                want.push(seen[:, :n], seen[:, n])
                middle = 1 + (frames - 1) // 3
                step(got, seen[1:middle, :n], seen[1:middle, n])
                step(got, seen[middle:, :n], seen[middle:, n])
                agree(got, want)
                taken = np.count_nonzero(want.back[1:] == want.far)
                far[want.back.dtype] = far.get(want.back.dtype, 0) + taken
    assert far[np.dtype(np.uint8)] > 0 and far[np.dtype(np.uint16)] > 0


@pytest.mark.parametrize("near,far", [(2, 9), (9, 2)])
def test_search_pitch_takes_the_first_of_a_far_move_and_a_near_one_as_good(near, far):
    got, want = yin._Search(10, 0, 2), yin._Search(10, 0, 2)
    never = np.log(yin._TINY)
    # numbers for which the two come out the same to the bit
    for k in range(1000):
        here = 600 + k * 2.0 ** -43
        there = here + got.same[near, 0] - never
        if there + never == here + got.same[near, 0]:
            break
    else:
        pytest.fail("no such numbers")
    for search, push in ((got, lambda *a: step(got, *a)), (want, want.push)):
        search.t = 1
        search.states[:] = -1e6
        search.states[0, near], search.states[0, far] = here, there
        push(np.zeros((1, 10)), np.zeros(1))
    agree(got, want)
    assert (got.back[1, near] == got.far) == (far < near)


def one_search(n=10, width=3):
    """What search_pitch takes for four frames of *n* pitches with *width* moves."""
    moves = np.zeros((n, width))
    return [np.zeros((2, n + width - 1)), moves, moves, -700.0, np.zeros((4, n)), np.zeros(4),
            np.zeros((4, 2 * n), np.uint8), np.zeros(4, np.int32)]


@pytest.mark.parametrize("which,other", [
    (0, np.zeros((2, 13))), (2, np.zeros((10, 5))), (4, np.zeros((4, 9))), (5, np.zeros(3)),
    (6, np.zeros((4, 19), np.uint8)), (7, np.zeros(5, np.int32))])
def test_search_pitch_refuses_arrays_that_do_not_go_together(which, other):
    args = one_search()
    kudio_fast.search_pitch(*args)
    args[which] = other
    with pytest.raises(ValueError, match="10 pitches with 3 moves each, 4 frames"):
        kudio_fast.search_pitch(*args)


@pytest.mark.parametrize("n,width", [(10, 2), (0, 3)])
def test_search_pitch_refuses_an_even_band_and_no_pitches(n, width):
    with pytest.raises(ValueError, match=f"{n} pitches with {width} moves each, 4 frames"):
        kudio_fast.search_pitch(*one_search(n, width))


@pytest.mark.parametrize("which,other", [
    (0, np.zeros((2, 12), order="F")), (6, np.zeros((4, 20), np.uint8, order="F")),
    (6, np.zeros((4, 20), np.uint16, order="F")), (7, np.zeros(8, np.int32)[::2])])
def test_search_pitch_fills_only_c_contiguous_arrays(which, other):
    """value and back in Fortran order have the right shapes and one piece of
    memory each, and would be read and filled with rows and columns mixed up."""
    args = one_search()
    args[which] = other
    with pytest.raises(ValueError, match="C-contiguous"):
        kudio_fast.search_pitch(*args)


def test_search_pitch_refuses_a_band_too_wide_for_one_byte():
    moves = np.zeros((130, 129))
    with pytest.raises(ValueError, match="130 pitches with 129 moves each"):
        kudio_fast.search_pitch(np.zeros((2, 258)), moves, moves, -700.0, np.zeros((1, 130)),
                                np.zeros(1), np.zeros((1, 260), np.uint8), np.zeros(1, np.int32))


def test_kernels_refuse_what_they_do_not_know():
    p = power((4, 9))
    with pytest.raises(ValueError, match="no noise tracker"):
        kudio_fast.track_noise(p, "quantile", [0.15])
    with pytest.raises(ValueError, match="window is 0 frames"):
        kudio_fast.track_noise(p, "mcra", [0.8, 0.95, 0.2, 5.0, 0])
    with pytest.raises(ValueError, match="window is 0 frames"):
        kudio_fast.StreamCore(np.hanning(8), 4, np.ones(4), "minimum", [0, 1.5, 0.85],
                              "wiener", 0.98, 0.05)
    with pytest.raises(ValueError, match="no gain rule"):
        kudio_fast.decision_directed(p, p, "spectral_gate", 0.98)
    with pytest.raises(ValueError, match="power is"):
        kudio_fast.subtraction_gains(p, p[:, :3], 2.0, 0.002)
