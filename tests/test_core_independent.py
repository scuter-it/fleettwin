"""The engine does not depend on city-mapper: importing fleettwin loads neither `scm` nor its data stack."""

import subprocess
import sys


def test_import_fleettwin_does_not_load_city_mapper():
    code = ("import sys, fleettwin, fleettwin.cli, fleettwin.config, fleettwin.kpi, fleettwin.npz, fleettwin.plans, fleettwin.rng, fleettwin.sim_batched, fleettwin.sim_reference, fleettwin.world, fleettwin.world_model; "
            "bad = sorted(m for m in ('scm', 'pandas', 'osmium', 'pyarrow', 'yaml', 'sklearn') if m in sys.modules); "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"importing fleettwin loaded: {out.stdout.strip()}"
