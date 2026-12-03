"""No volume forecast at origin T may depend on a month after T (plan, Publication).

Loads scripts/62_p4_volume.py as a module, overwrites every month after T with noise and refits one series. Needs the
working volume table (data_work/p4/volume_cells.parquet); skipped when it is absent. Run from the repository root."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data_work" / "p4" / "volume_cells.parquet").exists(), reason="needs the volume table")


@pytest.fixture(scope="module")
def vol():
    spec = importlib.util.spec_from_file_location("p4_volume", ROOT / "scripts" / "62_p4_volume.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("T_label,node", [("2013-12", 0), ("2019-06", 5), ("2023-12", 20)])
def test_forecasts_ignore_months_after_the_origin(vol, T_label, node):
    y, m = map(int, T_label.split("-"))
    T = (y - 2000) * 12 + m - 1
    before = vol.fit_one((T, "dollars", node))
    k = T - vol.V0 + 1
    saved = {meas: Y.copy() for meas, Y in vol.Y.items()}
    rng = np.random.default_rng(0)
    try:
        for meas in vol.Y:
            vol.Y[meas][:, k:] = rng.uniform(0, 1e9, size=vol.Y[meas][:, k:].shape)
        after = vol.fit_one((T, "dollars", node))
    finally:
        for meas in vol.Y:
            vol.Y[meas][:] = saved[meas]
    for meth in before[3]:
        assert np.allclose(before[3][meth], after[3][meth]), meth          # forecasts
        assert np.allclose(before[4][meth], after[4][meth]), meth          # in-sample errors used by MinT
    assert before[5] == pytest.approx(after[5])                             # RMSSE scale
