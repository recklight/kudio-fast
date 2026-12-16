"""A StreamCore copied or pickled part way through a stream.

The copy is made again from the core's settings and then given what the
original has learnt, the tracker's memory and the fed-back estimate, and what
it still holds of the overlap-add. From there on it has to give what the
original gives, to the bit, and the two must share nothing. No kudio needed.
"""
import copy
import json
import pickle

import numpy as np
import pytest
from child import in_a_child

import kudio_fast
from kudio_fast import _kernels

N_FFT, HOP = 256, 64
TRACKERS = [("mcra", [0.8, 0.95, 0.2, 5.0, 7]), ("initial", [6]), ("minimum", [3, 1.5, 0.85])]
RULES = [("wiener", {}), ("mmse_stsa", {}), ("logmmse", {}), ("omlsa", {"q": 0.3, "g_min": 0.1})]
#: before any frame, after one with most of the next still held, well on (past
#: initial's six frames, minimum's window full), and at the end. What the
#: tracker and the gain rule carry shows in every frame after the cut, the
#: overlap-add's sums in the three hops after it. The window weights do not
#: show in the middle of a stream, where a hop is never divided by less than
#: the steady sum; they show in how much drain() gives out, so the last cut,
#: with nothing fed after it, is the one that catches a copy without them
CUTS = [0, 300, 2000, 3000]


def core(tracker="minimum", settings=(3, 1.5, 0.85), rule="wiener", **kw):
    window = np.hanning(N_FFT)
    steady = (window ** 2).reshape(-1, HOP).sum(axis=0)
    return kudio_fast.StreamCore(window, HOP, steady, tracker, settings, rule, 0.98, 0.05, **kw)


def signal(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000
    return 0.3 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0) \
        + 0.05 * rng.standard_normal(n)


class Fed:
    """A core with the input it has not yet made a frame of, fed as
    StreamEnhancer feeds it."""

    def __init__(self, core):
        self.core, self.held = core, np.zeros(0)

    def feed(self, block):
        self.held = np.concatenate([self.held, block])
        out = self.core.consume(self.held)
        self.held = self.held[len(out) // HOP * HOP:]
        return out

    def finish(self, rest):
        return np.concatenate([self.feed(rest), self.core.drain()])


def copied(thing, how):
    return copy.deepcopy(thing) if how == "deepcopy" else pickle.loads(pickle.dumps(thing))


@pytest.mark.parametrize("how", ["deepcopy", "pickle"])
@pytest.mark.parametrize("cut", CUTS)
@pytest.mark.parametrize("rule,kw", RULES, ids=[name for name, _ in RULES])
@pytest.mark.parametrize("tracker,settings", TRACKERS, ids=[name for name, _ in TRACKERS])
def test_a_copy_goes_on_as_the_original_to_the_bit(how, cut, rule, kw, tracker, settings):
    y = signal()
    never = Fed(core(tracker, settings, rule, **kw))
    head = never.feed(y[:cut])
    want = never.finish(y[cut:])
    original = Fed(core(tracker, settings, rule, **kw))
    assert np.array_equal(original.feed(y[:cut]), head)
    twin = Fed(copied(original.core, how))
    twin.held = original.held.copy()
    assert type(twin.core) is kudio_fast.StreamCore
    # the copy first: had it kept anything of the original's, the original
    # would come out different after it
    assert np.array_equal(twin.finish(y[cut:]), want)
    assert np.array_equal(original.finish(y[cut:]), want)


@pytest.mark.parametrize("how", ["deepcopy", "pickle"])
@pytest.mark.parametrize("done", ["drain", "reset"])
def test_a_copy_after_drain_or_reset_goes_on_as_the_original(how, done):
    """drain() empties the overlap-add and leaves what the tracker and the
    gain rule have learnt, as a StreamEnhancer's flush() does; reset() starts
    over. The copy keeps to either."""
    y = signal()
    used = Fed(core())
    used.feed(y)
    getattr(used.core, done)()
    used.held = np.zeros(0)
    twin = Fed(copied(used.core, how))
    got = twin.finish(y)
    assert np.array_equal(got, used.finish(y))
    assert np.array_equal(got, Fed(core()).finish(y)) == (done == "reset")


def saved(c):
    """What pickle takes of a core: its type, its settings and its state."""
    return c._core.__reduce__()


def fed(tracker="minimum", settings=(3, 1.5, 0.85), rule="wiener"):
    """A core part way through a stream, with all it keeps filled in."""
    used = Fed(core(tracker, settings, rule))
    used.feed(signal())
    return used.core


def refuses(target, state, error, said=None):
    """*target* refuses *state* with *error* saying *said*, and is the core it
    was before: the same state, and the same output from there on."""
    before = saved(target)[2]
    twin = copied(target, "deepcopy")
    with pytest.raises(error, match=said):
        target._core.__setstate__(state)
    assert saved(target)[2] == before
    assert np.array_equal(target.consume(signal(512, seed=1)), twin.consume(signal(512, seed=1)))


def test_a_state_of_another_version_or_frame_size_is_refused():
    kind, _, state = saved(fed())
    assert kind is _kernels.StreamCore and state[0] == 1
    refuses(fed(), (2,) + state[1:], ValueError,
            "saved with state version 2, and this kudio-fast reads version 1")
    for at in (3, 4, 5):    # the fed-back estimate, the sums, the weights
        short = state[:at] + (state[at][:-1],) + state[at + 1:]
        refuses(fed(), short, ValueError, "not that of frames of 256 points")


MCRA, INITIAL, MINIMUM = TRACKERS

MISFITS = [
    (*MCRA, lambda s: (1, [43, 1]) + s[2:], "mcra keeps one count; this state has 2 counts"),
    (*MCRA, lambda s: (1, s[1], s[2][:3]) + s[3:],
     "mcra keeps none or five arrays; this state has 3"),
    (*MCRA, lambda s: (1, s[1], []) + s[3:],
     ("mcra keeps five arrays from its first frame on; this state has seen 43 frames and "
      "has none")),
    (*MCRA, lambda s: (1, s[1], s[2][:2] + [s[2][2][:12]] + s[2][3:]) + s[3:],
     "mcra keeps arrays of 129 values; array 2 has 12 values"),
    (*INITIAL, lambda s: (1, []) + s[2:], "initial keeps one count; this state has no counts"),
    (*INITIAL, lambda s: (1, s[1], s[2] + [[]]) + s[3:],
     "initial keeps two arrays; this state has 3"),
    (*INITIAL, lambda s: (1, [9]) + s[2:],
     "initial keeps a count of up to 6 frames; this state has seen 9"),
    (*INITIAL, lambda s: (1, [0]) + s[2:],
     "initial keeps empty arrays before its first frame; array 0 has 129 values"),
    (*INITIAL, lambda s: (1, s[1], [s[2][0], s[2][1][:5]]) + s[3:],
     "initial keeps arrays of 129 values; array 1 has 5 values"),
    (*MINIMUM, lambda s: (1, s[1][:1]) + s[2:],
     "minimum keeps two counts; this state has 1 count"),
    (*MINIMUM, lambda s: (1, [s[1][0], 0]) + s[2:],
     ("minimum keeps a running frame from its first frame on, and a second count of 1 when "
      "it has one; this state has 4 arrays and a second count of 0")),
    (*MINIMUM, lambda s: (1, s[1], s[2] + s[2][-1:]) + s[3:],
     "minimum keeps up to 3 frames; this state has 4"),
    (*MINIMUM, lambda s: (1, [5, 1]) + s[2:],
     ("minimum keeps a place under 3, which moves once 3 frames are kept; this state has "
      "place 5 and 3 frames")),
    (*MINIMUM, lambda s: (1, s[1], s[2][:2] + [s[2][2][:7]] + s[2][3:]) + s[3:],
     "minimum keeps frames of 129 values; array 2 has 7 values"),
]


@pytest.mark.parametrize("tracker,settings,change,said", MISFITS,
                         ids=[f"{case[0]}-{n}" for n, case in enumerate(MISFITS)])
def test_each_tracker_refuses_memory_that_does_not_fit_it(tracker, settings, change, said):
    """The message says the first thing that does not fit."""
    target = fed(tracker, settings)
    refuses(target, change(saved(target)[2]), ValueError, said)


def test_the_memory_of_another_tracker_is_refused():
    other = saved(fed(*MCRA))[2]
    refuses(fed(), other, ValueError, "minimum keeps two counts; this state has 1 count")


def test_a_state_that_does_not_convert_is_refused_with_the_conversions_error():
    """The version is read first, then the whole tuple converted, before
    anything is put back: an empty tuple is an IndexError, a tuple of another
    length a ValueError, a negative count or version an OverflowError, and
    anything of the wrong type a TypeError."""
    state = saved(fed())[2]
    for wrong, error, said in [
        ((), IndexError, "tuple index out of range"),
        (5, TypeError, "not subscriptable"),
        (list(state), TypeError, "not an instance of 'tuple'"),
        (state[:5], ValueError, "expected tuple of length 6, but got tuple of length 5"),
        (state + (0,), ValueError, "expected tuple of length 6, but got tuple of length 7"),
        (("1",) + state[1:], TypeError, "cannot be interpreted as an integer"),
        # only the version's message depends on where it runs. It is a u32,
        # which pyo3 reads through u64 on Windows, so CPython words the
        # refusal, and on Linux and macOS as a C long narrowed in Rust, which
        # words it one way in Rust 1.87 and another in 1.100. The counts are
        # usize and go through u64 everywhere
        ((-1,) + state[1:], OverflowError, None),
        ((1, [-1, 1]) + state[2:], OverflowError, "negative int to unsigned"),
        ((1, None) + state[2:], TypeError, None),
        ((1, state[1], [["a"] * 129]) + state[3:], TypeError, "must be real number, not str"),
        ((1, state[1], state[2], "previous") + state[4:], TypeError, None),
    ]:
        refuses(fed(), wrong, error, said)


def test_nan_and_infinity_in_a_state_give_nan_and_the_core_comes_back():
    """kudio does not refuse them in its own state either; it computes NaN
    from them. MMSE-STSA hands such a NaN on to ive, whose series have to end
    on it all the same; the child process turns a loop that did not into a
    failure rather than a test run that never finishes."""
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
                for where, value in (("previous", np.nan), ("previous", np.inf),
                                     ("tracker", np.nan), ("sums", np.nan)):
                    c = kudio_fast.StreamCore(window, 64, steady, tracker, settings, rule,
                                              0.98, 0.05)
                    c.consume(y[:2000])
                    kind, made, s = c._core.__reduce__()
                    s = list(s)
                    if where == "previous":
                        s[3] = [value] + s[3][1:]
                    elif where == "tracker":
                        s[2] = [[value] + a[1:] for a in s[2]]
                    else:
                        s[4] = [value] + s[4][1:]
                    c._core.__setstate__(tuple(s))
                    out = np.concatenate([c.consume(y[2000:]), c.drain()])
                    seen[f"{rule} {tracker} {where} {value}"] = [len(out), int(np.isnan(out).sum())]
        print(json.dumps(seen))
    """)
    seen = json.loads(out)
    assert len(seen) == 48
    for case, (n, nan) in seen.items():
        assert n > 0 and nan > 0, case
