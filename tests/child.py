"""Running a test's code in a Python of its own, with a time limit.

A loop in the compiled code that never ends keeps hold of the GIL, so neither
a timeout inside the test process nor Ctrl+C gets the process back; a child
process can be killed. The child gets the tests' sys.path and environment, so
it imports the same kudio_fast, and kudio where there is one.

without_kernels() makes a folder for a child to put first on its path, in
which this package is installed short of its compiled module.
"""
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def in_a_child(code, *args, timeout=120):
    """Run *code* with *args* as sys.argv[1:]; what it prints comes back."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    try:
        done = subprocess.run([sys.executable, "-c", textwrap.dedent(code), *map(str, args)],
                              check=False, env=env, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"still running after {timeout} s")
    assert done.returncode == 0, done.stderr
    return done.stdout


def without_kernels(folder, tag="py3-none-any"):
    """This kudio_fast copied into *folder* without _kernels, as the build
    without compiled loops installs it, with a dist-info whose WHEEL says a
    pure-Python wheel for py3-none-any and a platform wheel for any other tag.
    tag None leaves the dist-info out, as in a source folder. Returns *folder*."""
    import kudio_fast
    folder = Path(folder)
    shutil.copytree(Path(kudio_fast.__file__).parent, folder / "kudio_fast",
                    ignore=shutil.ignore_patterns("_kernels*", "__pycache__"))
    if tag is not None:
        info = folder / f"kudio_fast-{kudio_fast.__version__}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: kudio-fast\n"
                                       f"Version: {kudio_fast.__version__}\n")
        pure = "true" if tag == "py3-none-any" else "false"
        (info / "WHEEL").write_text(f"Wheel-Version: 1.0\nRoot-Is-Purelib: {pure}\nTag: {tag}\n")
    return folder
