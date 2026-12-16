"""Whether numpy's exp, log10 and power, and scipy's E1, are the C library's.

The kernels call the C library for exp, log and power, as Python's math
module does. numpy calls it too, except where it has code of its own for the
processor, as it does for AVX-512. scipy's E1 calls it too in scipy 1.18 on
Windows, while the Windows wheels of scipy 1.13.1 and 1.10.1 have an exp that
differs from it in the last bit. Where either is the case, log-MMSE, OM-LSA
and multiband can differ from kudio in the last bits of a gain, and the tests
hold them to a bound instead.
"""
import math

import numpy as np


def numpy_math_is_libm():
    rng = np.random.default_rng(0)
    x = rng.uniform(-50.0, 50.0, 4096)
    y = rng.uniform(1e-6, 1e4, 4096)
    p = rng.uniform(0.0, 1.0, 4096)
    return (np.array_equal(np.exp(x), [math.exp(v) for v in x])
            and np.array_equal(np.log10(y), [math.log10(v) for v in y])
            and np.array_equal(y ** p, [math.pow(a, b) for a, b in zip(y, p)])
            and np.array_equal(0.05 ** p, [math.pow(0.05, b) for b in p]))


def e1(x, euler):
    """specfun's E1XB, step for step, in Python floats."""
    if x <= 1.0:
        total, r = 1.0, 1.0
        for k in range(1, 26):
            r = -r * k * x / ((k + 1.0) * (k + 1.0))
            total += r
            if abs(r) <= abs(total) * 1e-15:
                break
        return -euler - math.log(x) + x * total
    t0 = 0.0
    for k in range(20 + int(80.0 / x), 0, -1):
        t0 = k / (1.0 + k / (x + t0))
    return math.exp(-x) * (1.0 / (x + t0))


def scipy_e1_is_libm():
    try:
        from scipy.special import exp1
    except ImportError:
        return False
    import kudio_fast
    x = np.concatenate([np.geomspace(1e-9, 1.0, 1500), np.linspace(1.0, 60.0, 3000)])
    return np.array_equal(exp1(x), [e1(v, kudio_fast.scipy_euler()) for v in x])


LIBM = numpy_math_is_libm()
SCIPY_LIBM = scipy_e1_is_libm()
