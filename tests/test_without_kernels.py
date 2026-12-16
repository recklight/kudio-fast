"""This package without _kernels, the build without compiled loops.

kudio tells that build from a broken install by its wheel, and by what
``import kudio_fast`` stops with: a ModuleNotFoundError whose name is
kudio_fast._kernels. The first is the wheel's; the second is this package's
own, and held here. No kudio needed.
"""
import json

from child import in_a_child, without_kernels


def test_without_kernels_the_import_stops_and_names_them(tmp_path):
    said = json.loads(in_a_child("""
        import json
        import sys
        sys.path.insert(0, sys.argv[1])
        try:
            import kudio_fast
            print(json.dumps(["imported", kudio_fast.__file__]))
        except ModuleNotFoundError as error:
            print(json.dumps([type(error).__name__, error.name]))
    """, without_kernels(tmp_path)))
    assert said == ["ModuleNotFoundError", "kudio_fast._kernels"]
