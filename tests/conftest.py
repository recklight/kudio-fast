"""After the tests, the largest difference from kudio each kernel test saw,
and which kind of machine it was.

The tests only say whether a kernel stayed within its bound. Which bound
applied, to the bit or the looser one, depends on the runner (libm.py), and
how far inside it a kernel stayed is what the README's figures come from. So
the run ends with a table of both. Nothing here changes what passes: the test
helpers are wrapped so that they note the number and then do what they did
before, and a number that cannot be worked out is left out.
"""
import platform
import sys

import numpy as np

_seen = {}
_test = [None]


def _ulps(got, want):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    both = np.isfinite(got) & np.isfinite(want)
    if not both.any():
        return 0.0
    with np.errstate(all="ignore"):
        return float(np.max(np.abs(got[both] - want[both]) / np.spacing(np.abs(want[both]))))


def _note(kind, work):
    try:
        value = work()
    except Exception:       # noqa: BLE001 -- a number missing from the table, not a failure
        return
    record = _seen.setdefault(_test[0], {})
    record[kind] = max(record.get(kind, 0.0), value)


def _wrap(module):
    ulps = getattr(module, "ulps", None)
    if ulps is not None:
        def noted_ulps(got, want, *args, **kwargs):
            value = ulps(got, want, *args, **kwargs)
            _note("ulps", lambda: value)
            return value
        module.ulps = noted_ulps
    same_or_near = getattr(module, "same_or_near", None)
    if same_or_near is not None:
        def noted_same_or_near(got, want, *args, **kwargs):
            _note("ulps", lambda: _ulps(got, want))
            return same_or_near(got, want, *args, **kwargs)
        module.same_or_near = noted_same_or_near
    multiband_near = getattr(module, "multiband_near", None)
    if multiband_near is not None:
        def noted_multiband_near(got, want, *args, **kwargs):
            _note("absolute", lambda: float(np.max(np.abs(np.asarray(got, np.float64) - want))))
            return multiband_near(got, want, *args, **kwargs)
        module.multiband_near = noted_multiband_near


def pytest_collection_finish(session):
    wrapped = set()
    for item in session.items:
        module = getattr(item, "module", None)
        if module is not None and id(module) not in wrapped:
            wrapped.add(id(module))
            _wrap(module)


def pytest_runtest_setup(item):
    _test[0] = item.nodeid


def _avx512():
    # numpy's own table of what the CPU has, private but there from 1.20 on
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as found
    except ImportError:
        try:
            from numpy.core._multiarray_umath import __cpu_features__ as found
        except ImportError:
            return "unknown"
    return "yes" if found.get("AVX512F") else "no"


def pytest_terminal_summary(terminalreporter):
    if not _seen:
        return
    try:
        import scipy
        scipy_version = scipy.__version__
    except ImportError:
        scipy_version = "not installed"
    from libm import LIBM, SCIPY_LIBM
    write = terminalreporter.write_line
    terminalreporter.write_sep("=", "differences from kudio")
    write(f"{platform.system()} {platform.machine()}, Python {sys.version.split()[0]}, "
          f"numpy {np.__version__}, scipy {scipy_version}, AVX-512 {_avx512()}")
    write(f"numpy's exp, log10 and power are the C library's (LIBM): {'yes' if LIBM else 'no'}")
    write(f"scipy's E1 is the C library's (SCIPY_LIBM): {'yes' if SCIPY_LIBM else 'no'}")
    differ = {test: kinds for test, kinds in _seen.items() if any(kinds.values())}
    write(f"{len(_seen)} tests compared numbers through ulps, same_or_near or multiband_near "
          f"(those that only use np.array_equal are not counted), "
          f"{len(_seen) - len(differ)} of them to the bit; "
          f"the others, the largest difference in ulps (absolute for multiband):")
    for test in sorted(differ):
        kinds = differ[test]
        shown = ", ".join(f"{kind} {value:.3g}" for kind, value in sorted(kinds.items()) if value)
        write(f"  {test}  {shown}")
