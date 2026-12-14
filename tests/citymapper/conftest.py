"""City-mapper tests (package `scm`). They need Python >= 3.11 and the `citymapper` extra:
    pip install -e '.[dev,citymapper]'
Without them (the engine image, an engine-only install) they are not collected, so `pytest` on the engine
stays as it was."""

import importlib.util
import sys

_MISSING = [m for m in ("scm", "yaml", "pandas", "pyarrow") if importlib.util.find_spec(m) is None]
if sys.version_info < (3, 11) or _MISSING:
    collect_ignore_glob = ["test_*.py"]
