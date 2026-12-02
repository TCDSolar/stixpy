import numpy as np
import pytest

import astropy.units as u

from stixpy.calibration.srm import get_srm
from stixpy.product.sources.tests.test_science import cpd_partial as cpd_partial
from stixpy.spectroscopy import to_spectrum


@pytest.mark.parametrize(
    "get_data_kwargs, kwargs, error, match",
    [
        ({"livetime_correction": False}, {}, ValueError, "needs data with the livetime correction"),
        (
            {"livetime_correction": False},
            {"flare_location": {"stx": None, "hpc": None}},
            TypeError,
            "flare_location must be a SkyCoord",
        ),
    ],
)
def test_to_spectrum_errors(cpd_partial, get_data_kwargs, kwargs, error, match):
    data = cpd_partial.get_data(elut_correction=False, **get_data_kwargs)
    with pytest.raises(error, match=match):
        to_spectrum(data, **kwargs)


def test_to_spectrum_geometric_grid_model(cpd_partial):
    # Put the synthetic channels on the DRM grid and supply triggers for the livetime correction.
    cpd_partial.energies["e_low"] += 3 * u.keV
    cpd_partial.energies["e_high"] += 3 * u.keV
    cpd_partial.data["triggers"] = np.full((3, 16), 1000.0)
    cpd_partial.data["triggers_comp_err"] = np.zeros((3, 16))
    data = cpd_partial.get_data(detector_indices=[0], sum_all_times=True, elut_correction=False)
    geometric = to_spectrum(data, grid_model="geometric")
    calibrated = to_spectrum(data)
    expected = get_srm([4, 5, 6, 7, 8] * u.keV, 0, np.flatnonzero(data.selection.pixels), 0, grid_model="geometric")
    np.testing.assert_allclose(geometric.meta["srm"], expected.srm.value)
    assert not np.allclose(geometric.meta["srm"], calibrated.meta["srm"])
    np.testing.assert_array_equal(geometric.data, calibrated.data)
    np.testing.assert_array_equal(geometric.uncertainty.array, calibrated.uncertainty.array)
    assert geometric.meta["exposure_time"] == calibrated.meta["exposure_time"]


def test_spectroscopy_not_installed(monkeypatch):
    import importlib
    import sys

    # a None entry makes the import fail, as if sunkit-spex were not installed
    for name in [name for name in sys.modules if name.split(".")[0] == "sunkit_spex"] + ["sunkit_spex"]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, "stixpy.spectroscopy", raising=False)
    with pytest.raises(ImportError, match=r"stixpy\[spectroscopy\]"):
        importlib.import_module("stixpy.spectroscopy")
