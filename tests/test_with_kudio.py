"""kudio with this package against kudio without it, through kudio's own switch.

kudio 5.2 and later look for kudio_fast and keep to Python under KUDIO_FAST=0,
so every public call can be run both ways on the same input. The offline
paths have to agree to the bit. MMSE-STSA, StreamEnhancer and trad_enhance go
through functions computed differently (ive, the FFT) and are held to the
bound the README states: each sample within one float32 ulp of kudio's, or
within 2e-15 of the clip's peak, the rounding noise of a float64 FFT. So are
log-MMSE, OM-LSA and multiband where numpy's exp, log10 or power are not the
C library's, and log-MMSE and OM-LSA where scipy's E1 is not (libm.py).
"""
import json
import os
import random

import numpy as np
import pytest
from child import in_a_child, without_kernels
from libm import LIBM, SCIPY_LIBM

import kudio_fast


def _without(why):
    """Skip this module, or under KUDIO_REQUIRE_HOOK=1 fail: a job that is
    there to hold this package to a kudio that hands its loops over would
    otherwise pass on the skip alone where it got another kudio."""
    if os.environ.get("KUDIO_REQUIRE_HOOK") == "1":
        pytest.fail(f"KUDIO_REQUIRE_HOOK=1, and {why}", pytrace=False)
    pytest.skip(why, allow_module_level=True)


try:
    import kudio
except ModuleNotFoundError as error:
    _without(f"kudio does not import ({error})")
try:
    from kudio import _fast as hook
except ImportError:
    _without(f"kudio {kudio.__version__} does not look for kudio-fast; 5.2 and later do")
from kudio.enhance.spectral import METHODS, NOISE_ESTIMATORS

STREAMED = ("wiener", "mmse_stsa", "logmmse", "omlsa")
TRACKERS = ("mcra", "initial", "minimum")
KINDS = ("speech", "noise", "silence", "tiny", "loud", "impulse")
GEOMETRIES = [(512, None, "hann"), (512, 256, "hann"), (256, 64, "hann"), (1024, 256, "hamming"),
              (400, 160, "hann"), (511, 128, "hann"), (2048, 512, "blackman"), (64, 64, "boxcar")]


def clip(kind, n, sr, seed=0):
    rng = np.random.default_rng(seed)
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
    except Exception as error:  # noqa: BLE001 - the refusal is part of what has to agree
        return error


@pytest.fixture
def both(monkeypatch):
    """``fn(*args, **kwargs)`` under KUDIO_FAST=0 and then with kudio-fast:
    (with, without)."""
    def run(fn, *args, **kwargs):
        monkeypatch.setenv("KUDIO_FAST", "0")
        assert hook.kernels() is None
        want = outcome(fn, *args, **kwargs)
        monkeypatch.delenv("KUDIO_FAST")
        assert hook.kernels() is kudio_fast
        return outcome(fn, *args, **kwargs), want
    return run


def same(got, want):
    if isinstance(want, Exception):
        assert type(got) is type(want) and str(got) == str(want), (got, want)
        return
    assert not isinstance(got, Exception), got
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.array_equal(got, want)


def close(got, want):
    if isinstance(want, Exception):
        same(got, want)
        return
    assert not isinstance(got, Exception), got
    assert got.dtype == want.dtype and got.shape == want.shape
    if np.array_equal(got, want):
        return
    peak = float(np.max(np.abs(want)))
    diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
    ulp = np.spacing(np.abs(want.astype(np.float32))).astype(np.float64)
    assert np.all(diff <= np.maximum(ulp, 2e-15 * peak))


#: the gain rules whose results to the bit rest on numpy's exp, log10 and
#: power being the C library's, and the two of them that rest on scipy's E1
TRANSCENDENTAL = ("logmmse", "omlsa", "multiband")
THROUGH_E1 = ("logmmse", "omlsa")


def check(method):
    if (method == "mmse_stsa" or (method in TRANSCENDENTAL and not LIBM)
            or (method in THROUGH_E1 and not SCIPY_LIBM)):
        return close
    return same


@pytest.mark.parametrize("sr", [8000, 16000, 48000])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=lambda d: np.dtype(d).name)
def test_spectral_enhance_every_method_and_estimator(both, sr, kind, dtype):
    y = clip(kind, sr // 3 + 17, sr, seed=sr).astype(dtype)
    for method in METHODS:
        for noise in NOISE_ESTIMATORS:
            check(method)(*both(kudio.spectral_enhance, y, sr, method, noise=noise))


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=lambda g: "{}-{}-{}".format(*g))
def test_spectral_enhance_frame_geometries(both, geometry):
    n_fft, hop, window = geometry
    y = clip("speech", 22050, 44100, seed=n_fft).astype(np.float32)
    for method in METHODS:
        check(method)(*both(kudio.spectral_enhance, y, 44100, method, n_fft=n_fft,
                            hop_length=hop, window=window))


@pytest.mark.parametrize("n", [1, 63, 255, 511, 512, 513, 767, 1024, 1025, 4097])
def test_spectral_enhance_short_clips(both, n):
    y = clip("speech", n, 16000).astype(np.float32)
    for method in METHODS:
        check(method)(*both(kudio.spectral_enhance, y, 16000, method))


def test_spectral_enhance_with_every_setting_moved(both):
    y = clip("speech", 12000, 16000).astype(np.float32)
    for method in METHODS:
        for param in METHODS[method].params:
            for value in (param.low, param.high):
                check(method)(*both(kudio.spectral_enhance, y, 16000, method,
                                    **{param.name: value}))
    for noise, kwargs in [("mcra", {"window": 3, "delta": 1.5}), ("initial", {"n_frames": 40}),
                          ("minimum", {"window": 2, "bias": 3.0, "smoothing": 0.5})]:
        check("logmmse")(*both(kudio.spectral_enhance, y, 16000, noise=noise,
                               noise_kwargs=kwargs))


def stream(y, sr, method, noise, block, **kw):
    enhancer = kudio.StreamEnhancer(sr, method, noise=noise, **kw)
    parts = [enhancer.process(y[i:i + block]) for i in range(0, len(y), block)]
    parts.append(enhancer.flush())
    return np.concatenate(parts)


@pytest.mark.parametrize("sr", [8000, 16000, 48000])
@pytest.mark.parametrize("kind", KINDS)
def test_stream_enhancer_every_rule_and_tracker(both, sr, kind):
    y = clip(kind, sr // 2 + 5, sr, seed=sr + 1)
    for method in STREAMED:
        for noise in TRACKERS:
            for block in (1, 333, 4096):
                if block == 1 and (kind != "speech" or sr != 8000):
                    continue
                close(*both(stream, y, sr, method, noise, block))


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=lambda g: "{}-{}-{}".format(*g))
def test_stream_enhancer_frame_geometries(both, geometry):
    n_fft, hop, window = geometry
    y = clip("speech", 20000, 22050, seed=3)
    for method in STREAMED:
        close(*both(stream, y, 22050, method, "mcra", 700, n_fft=n_fft, hop_length=hop,
                    window=window))


@pytest.mark.parametrize("n", [0, 1, 2, 255, 511, 512, 513, 2000])
def test_stream_enhancer_short_takes(both, n):
    y = clip("speech", n, 16000)
    for method in STREAMED:
        close(*both(stream, y, 16000, method, "mcra", 128))


def test_stream_enhancer_reset_starts_over(both):
    y = clip("speech", 16000, 16000)

    def twice():
        enhancer = kudio.StreamEnhancer(16000, "omlsa", noise="minimum")
        first = np.concatenate([enhancer.process(y), enhancer.flush()])
        enhancer.reset()
        second = np.concatenate([enhancer.process(y[:5000]), enhancer.process(y[5000:]),
                                 enhancer.flush()])
        assert enhancer.frames_seen > 0
        return np.concatenate([first, second])
    close(*both(twice))


def test_a_stream_given_nan_or_infinity_in_its_state_goes_on_as_kudios(tmp_path):
    """The same NaN or infinity put into the fed-back estimate or the
    overlap-add of a stream part way through, once in kudio's Python and once
    through the core's state: NaN in the same samples from there on, the rest
    within the bound. In a child process, so that a loop that did not end on
    a NaN fails the test rather than hanging it."""
    in_a_child("""
        import os
        import sys
        from pathlib import Path
        import numpy as np
        import kudio
        here = Path(sys.argv[1])
        y = 0.2 * np.random.default_rng(4).standard_normal(16000)
        for method in ("wiener", "mmse_stsa", "logmmse", "omlsa"):
            for where, value in (("previous", np.nan), ("previous", np.inf), ("sums", np.nan)):
                both = []
                for fast in (False, True):
                    if fast:
                        os.environ.pop("KUDIO_FAST", None)
                    else:
                        os.environ["KUDIO_FAST"] = "0"
                    enhancer = kudio.StreamEnhancer(16000, method)
                    assert (enhancer._core is not None) == fast
                    head = enhancer.process(y[:8000])
                    if fast:
                        core = enhancer._core._core
                        state = list(core.__reduce__()[2])
                        at = 3 if where == "previous" else 4
                        state[at] = state[at][:5] + [value] + state[at][6:]
                        core.__setstate__(tuple(state))
                    elif where == "previous":
                        enhancer._state._previous[5] = value
                    else:
                        enhancer._acc[5] = value
                    both.append(np.concatenate([head, enhancer.process(y[8000:]),
                                                enhancer.flush()]))
                np.save(here / f"{method}-{where}-{value}.npy", np.stack(both))
    """, tmp_path)
    saved = sorted(tmp_path.glob("*.npy"))
    assert len(saved) == 12
    for path in saved:
        want, got = np.load(path)
        lost = np.isnan(want)
        assert lost.any() and np.array_equal(np.isnan(got), lost), path.name
        close(got[~lost], want[~lost])


@pytest.mark.parametrize("sr", [8000, 16000, 44100, 192000])
@pytest.mark.parametrize("kind", KINDS)
def test_trad_enhance(both, sr, kind):
    for n in (512, 513, 768, sr // 2 + 101):
        y = clip(kind, n, sr, seed=n)
        close(*both(kudio.trad_enhance, y, sr))
        close(*both(kudio.trad_enhance, y.astype(np.float32), sr))


SILENT = np.zeros(4000)
REFUSED = {
    "nan": (kudio.spectral_enhance, np.array([0.0, np.nan] * 600), 16000),
    "stereo": (kudio.spectral_enhance, np.zeros((2000, 2)) + 0.1, 16000),
    "short": (kudio.spectral_enhance, np.zeros(100), 16000),
    "method": (kudio.spectral_enhance, SILENT, 16000, "nope"),
    "param": (kudio.spectral_enhance, SILENT, 16000, "specsub", {"alpha": 0.9}),
    "range": (kudio.spectral_enhance, SILENT, 16000, "omlsa", {"q": 2.0}),
    "hop": (kudio.spectral_enhance, SILENT, 16000, "logmmse", {"hop_length": 500}),
    "window": (kudio.spectral_enhance, SILENT, 16000, "logmmse", {"window": "nope"}),
    "noise": (kudio.spectral_enhance, SILENT, 16000, "logmmse", {"noise": "nope"}),
    "noise key": (kudio.spectral_enhance, SILENT, 16000, "logmmse", {"noise_kwargs": {"q": 1}}),
    "noise value": (kudio.spectral_enhance, SILENT, 16000, "logmmse",
                    {"noise_kwargs": {"window": 0}}),
    "psd negative": (kudio.estimate_noise_psd, -np.ones((4, 5))),
    "psd shape": (kudio.estimate_noise_psd, np.ones(5)),
    "psd nan": (kudio.estimate_noise_psd, np.full((4, 5), np.nan)),
    "stream method": (kudio.StreamEnhancer, 16000, "specsub"),
    "stream noise": (kudio.StreamEnhancer, 16000, "logmmse", {"noise": "quantile"}),
    "stream hop": (kudio.StreamEnhancer, 16000, "logmmse", {"hop_length": 600}),
    "stream nan": (lambda: kudio.StreamEnhancer(16000).process(np.array([np.nan])),),
    "stream stereo": (lambda: kudio.StreamEnhancer(16000).process(np.zeros((10, 2)) + 0.1),),
    "trad short": (kudio.trad_enhance, np.zeros(511), 16000),
    "trad nan": (kudio.trad_enhance, np.full(1000, np.nan), 16000),
    "trad rate": (kudio.trad_enhance, np.zeros(1000), -1),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_kudio_refuses_the_same_things_in_the_same_words(both, name):
    fn, *args = REFUSED[name]
    kwargs = args.pop() if args and isinstance(args[-1], dict) else {}
    got, want = both(fn, *args, **kwargs)
    assert isinstance(want, Exception), want
    same(got, want)


@pytest.fixture
def calls(monkeypatch):
    seen = []
    for name in ("track_noise", "decision_directed", "subtraction_gains", "multiband_gains",
                 "trad_frames", "edit_cost", "pool_blocks", "search_pitch"):
        original = getattr(kudio_fast, name)

        def counted(*args, _original=original, _name=name, **kwargs):
            seen.append(_name)
            return _original(*args, **kwargs)
        monkeypatch.setattr(kudio_fast, name, counted)
    original_core = kudio_fast.StreamCore

    def core(*args, **kwargs):
        seen.append("StreamCore")
        return original_core(*args, **kwargs)
    monkeypatch.setattr(kudio_fast, "StreamCore", core)
    return seen


def test_the_compiled_loops_are_the_ones_that_run(calls):
    y = clip("speech", 8000, 16000).astype(np.float32)
    for method in ("specsub", "multiband", "wiener", "mmse_stsa", "logmmse", "omlsa"):
        kudio.spectral_enhance(y, 16000, method)
    kudio.StreamEnhancer(16000).process(y)
    kudio.trad_enhance(y, 16000)
    assert sorted(set(calls)) == ["StreamCore", "decision_directed", "multiband_gains",
                                  "subtraction_gains", "track_noise", "trad_frames"]
    assert calls.count("track_noise") == 6


def transcripts(tokens, join):
    """600 pairs, from equal to nothing shared, an empty side now and then."""
    rng = random.Random(7)
    refs, hyps = [], []
    for _ in range(600):
        ref = [rng.choice(tokens) for _ in range(rng.choice((0, 1, 5, 12, 70)))]
        wrong = rng.choice((0.0, 0.1, 0.4, 1.0))
        hyp = []
        for token in ref:
            if rng.random() >= wrong:
                hyp.append(token)
            else:
                hyp.extend(rng.choice(tokens) for _ in range(rng.randint(0, 2)))
        refs.append(join.join(ref))
        hyps.append(join.join(hyp))
    return refs, hyps


@pytest.mark.parametrize("tokens,join", [([f"w{k}" for k in range(30)], " "),
                                         ("的一是不了在人有我他 ", "")], ids=["words", "chinese"])
def test_word_and_character_errors(both, calls, tokens, join):
    refs, hyps = transcripts(tokens, join)
    for fn in (kudio.wer, kudio.cer, kudio.word_errors, kudio.char_errors):
        calls.clear()
        got, want = both(fn, refs, hyps)
        assert got == want
        assert set(calls) == {"edit_cost"}
    for ref, hyp in zip(refs[:60], hyps):
        got, want = both(kudio.char_errors, ref, hyp)
        assert got == want


def test_min_cllr(both, calls):
    rng = np.random.default_rng(8)
    labels = rng.random(5000) < 0.2
    scores = rng.normal(size=5000) + 1.5 * labels
    for s in (scores, np.round(scores, 1), np.round(scores), -scores, np.zeros(5000),
              np.where(np.abs(scores) > 2, np.copysign(np.inf, scores), scores)):
        calls.clear()
        got, want = both(kudio.min_cllr, s, labels)
        assert got == want and type(got) is float
        assert calls == ["pool_blocks"]


@pytest.mark.filterwarnings("ignore:f0")        # of the longest hop
@pytest.mark.parametrize("kind", KINDS)
def test_f0(both, calls, kind):
    """At hops of 10 ms, of 1 ms, over which no move is allowed, and of 40 ms,
    over which one goes too far for the way back to take one byte."""
    for sr in (8000, 16000, 48000):
        y = clip(kind, sr // 2, sr)
        for settings in ({}, {"hop_length": sr // 1000},
                         {"fmin": 50.0, "fmax": 2000.0, "hop_length": sr // 25}):
            calls.clear()
            got, want = both(kudio.f0, y, sr, **settings)
            for name in ("f0", "voiced", "voiced_prob"):
                np.testing.assert_array_equal(getattr(got, name), getattr(want, name))
            assert set(calls) == {"search_pitch"}


def test_numpy_scalar_settings_stay_in_python_and_give_its_result(both, calls):
    """numpy works some steps in float32 or float64 depending on the type of a
    setting, which the kernels do not follow; such a call keeps to Python."""
    y = clip("speech", 8000, 16000).astype(np.float32)
    enhance = kudio.spectral_enhance
    cases = [
        ("decision_directed", enhance, (y, 16000, "logmmse"), {"alpha": np.float64(0.98)}),
        ("subtraction_gains", enhance, (y, 16000, "specsub"),
         {"over_subtraction": np.float32(2.0)}),
        ("multiband_gains", enhance, (y, 16000, "multiband"),
         {"spectral_floor": np.float64(0.01)}),
        ("decision_directed", enhance, (y, 16000, "omlsa"), {"q": np.float32(0.4)}),
        ("track_noise", enhance, (y, 16000), {"noise_kwargs": {"ass": np.float32(0.7)}}),
        ("StreamCore", stream, (y, 16000, "wiener", "mcra", 500), {"alpha": np.float32(0.9)}),
        ("StreamCore", stream, (y, 16000, "logmmse", "minimum", 500),
         {"noise_kwargs": {"bias": np.float64(1.5)}}),
    ]
    for kernel, fn, args, kwargs in cases:
        same(*both(fn, *args, **kwargs))
        calls.clear()
        fn(*args, **kwargs)
        assert kernel not in calls


def test_a_kudio_fast_of_another_interface_is_left_alone(monkeypatch, caplog):
    monkeypatch.setattr(hook, "_module", hook._UNSET)
    monkeypatch.setattr(hook, "_missing", hook._missing)
    monkeypatch.setattr(kudio_fast, "API", kudio_fast.API + 1)
    with caplog.at_level("WARNING", logger="kudio._fast"):
        assert hook.kernels() is None
    assert "interface" in caplog.text
    assert kudio.fast_info()["reason"] == "other interface"


@pytest.mark.parametrize("tag", ["py3-none-any", "cp39-abi3-win_amd64", None])
def test_without_compiled_loops_kudio_says_so_only_of_the_pure_wheel(tmp_path, tag):
    """This package installed without _kernels. From the pure-Python wheel,
    the build for the platforms with no compiled loops, kudio says nothing and
    gives the reason 'no compiled module'. From a platform wheel that lost its
    compiled module, or a folder with no dist-info, the install is broken: one
    warning, however many calls, and 'does not import'. Either way the
    enhancement runs in Python, and require stops."""
    said = json.loads(in_a_child("""
        import json
        import logging
        import os
        import sys
        sys.path.insert(0, sys.argv[1])
        if sys.argv[2] == "None":
            # otherwise the dist-info of a kudio-fast installed where the
            # tests run answers for this folder, which has none
            import importlib.metadata

            def nowhere(name):
                raise importlib.metadata.PackageNotFoundError(name)
            importlib.metadata.distribution = nowhere
        os.environ.pop("KUDIO_FAST", None)
        import numpy as np
        import kudio
        warned = []

        class Kept(logging.Handler):
            def emit(self, record):
                warned.append(record.getMessage())
        logging.getLogger("kudio._fast").addHandler(Kept())
        info = kudio.fast_info()
        kudio.spectral_enhance(0.1 * np.random.default_rng(0).standard_normal(4000), 16000)
        backend = kudio.StreamEnhancer(16000).backend
        try:
            kudio.use_fast("require")
            stopped = None
        except kudio.DependencyError as error:
            stopped = str(error)
        print(json.dumps({"info": info, "backend": backend, "warned": warned,
                          "stopped": stopped, "mode": kudio.fast_info()["mode"]}))
    """, without_kernels(tmp_path, tag), tag))
    assert said["info"]["mode"] == "auto" and said["info"]["available"] is False
    assert said["backend"] == "python"
    assert said["stopped"] and said["mode"] == "auto"
    if tag is not None:
        assert said["info"]["version"] == kudio_fast.__version__
    if tag == "py3-none-any":
        assert said["info"]["reason"] == "no compiled module"
        assert said["warned"] == []
        assert "without compiled loops" in said["stopped"]
    else:
        assert said["info"]["reason"] == "does not import"
        assert len(said["warned"]) == 1 and "kudio_fast._kernels" in said["warned"][0]
        assert "kudio_fast._kernels" in said["stopped"]
