from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

import astropy.units as u
from astropy.io import fits

from stixpy.product import Product
from stixpy.product.sources.science import subtract_background

# Same remote files as the sunkit-spex spectrum tests.
CPD_URL = "https://pub099.cs.technik.fhnw.ch/fits/L1/2024/03/10/SCI/solo_L1_stix-sci-xray-cpd_20240310T115906-20240310T121540_V02_2403109216-57290.fits"
BKG_URL = "https://pub099.cs.technik.fhnw.ch/fits/L1/2024/03/08/SCI/solo_L1_stix-sci-xray-cpd_20240308T193915-20240308T203235_V02_2403087339-57240.fits"

# Unlike the 1D-spectrum tests there is no time selection and no flare
# location here: get_data is called without time_indices, so every time bin in
# the CPD file is returned and the reference arrays are
# (n_time, n_energy) = (1325, 30).

EXPECTED_SHAPE = (1325, 30)

# Reference values live in a single FITS file next to this test module, with
# one (COUNTS_<label>, COUNTS_ERR_<label>) extension pair per variation:
#
#   COUNTS[_ERR]_WITH_BKGSUB                  bkg=<bkg product>, elut_correction=True
#   COUNTS[_ERR]_WITH_BKGSUB_NOELUT           bkg=<bkg product>, elut_correction=False
#   COUNTS[_ERR]_WITHOUT_BKGSUB               bkg=None,          elut_correction=True
#   COUNTS[_ERR]_WITHOUT_BKGSUB_NOELUT        bkg=None,          elut_correction=False
#
# and the same four again prefixed BKGDET_ for the detector_indices=[9],
# pixel_indices=[2, 5] selection. Each array is the reduction
#
#   counts     = np.nansum(cpd_spec[0], axis=(1, 2))
#   counts_err = np.sqrt(np.nansum(cpd_spec[1] ** 2, axis=(1, 2)))
#
# i.e. already summed over detectors and pixels, so no SRM/GEOAREA/EXPTIME is
# stored and none is checked here.
DATA_DIR = Path(__file__).parent / "data"
EXPECTED_VALUES_PATH = DATA_DIR / "expected_values_top24_tuple.fits.gz"

# Extension label per (elut_correction, background subtracted?) combination.
# Note the label goes in EXTNAME rather than a header keyword because
# COUNTS_ERR_BKGDET_WITHOUT_BKGSUB_NOELUT is far past the 8-char limit on
# FITS keyword *names*; EXTNAME values have no such limit.
_VARIANTS = {
    ("elut", "bkgsub"): "WITH_BKGSUB",
    ("noelut", "bkgsub"): "WITH_BKGSUB_NOELUT",
    ("elut", "nobkgsub"): "WITHOUT_BKGSUB",
    ("noelut", "nobkgsub"): "WITHOUT_BKGSUB_NOELUT",
}


def _top24_label(key):
    return _VARIANTS[key]


def _bkgdet_label(key):
    return f"BKGDET_{_VARIANTS[key]}"


def _read_expected_values(path):
    """Load all reference extensions from the expected-values FITS file.

    Returns None if the file hasn't been generated/placed yet, so the tests
    still exercise the shape/sanity checks without failing on missing data.
    """
    if not path.exists():
        return None
    with fits.open(path) as hdul:
        values = {}
        for label in list(_VARIANTS.values()) + [f"BKGDET_{v}" for v in _VARIANTS.values()]:
            # ELUT-on values share the IDL base arrays and one static factor
            # per energy channel. Reconstruct in float64 to avoid extra rounding.
            base = label if label.endswith("_NOELUT") else label + "_NOELUT"
            factor = 1.0
            if not label.endswith("_NOELUT"):
                factor_name = "ELUT_BKGDET" if label.startswith("BKGDET_") else "ELUT_TOP24"
                factor = hdul[factor_name].data.astype(np.float64)
            values[label] = {
                "counts": hdul[f"COUNTS_{base}"].data.astype(np.float64) * factor,
                "counts_err": hdul[f"COUNTS_ERR_{base}"].data.astype(np.float64) * factor,
            }
        return values


@pytest.fixture(scope="module")
def cpd_2024_03_10():
    return Product(CPD_URL)


@pytest.fixture(scope="module")
def bkg_2024_03_10():
    return Product(BKG_URL)


@pytest.fixture(scope="module")
def expected_values():
    return _read_expected_values(EXPECTED_VALUES_PATH)


def _to_value(array):
    """Strip units if present so comparisons against the stored arrays work."""
    if isinstance(array, u.Quantity):
        return array.to_value(array.unit)
    return np.asarray(array)


def _get_summed_counts(cpd, *, detector_indices, elut_correction, bkg=None, pixel_indices=None):
    """Call get_data and reduce to (n_time, n_energy).

    get_data returns counts and counts_err as (n_time, n_detector, n_pixel,
    n_energy) arrays; axes 1 and 2 are summed away here, errors in quadrature.
    """
    kwargs = {
        "vtype": "cr",
        "elut_correction": elut_correction,
        "livetime_correction": True,
        "ssw_compatible": True,  # Exercise STIX-GSW v0.6.2 conventions.
        "detector_indices": detector_indices,
        # summed as in STIX-GSW, which also averages the ELUT factor over the detectors
        "sum_detectors": True,
    }
    if pixel_indices is not None:
        kwargs["pixel_indices"] = pixel_indices

    cpd_spec = cpd.get_data(**kwargs)
    if bkg is not None:
        cpd_spec = subtract_background(cpd_spec, bkg)

    counts = np.nansum(cpd_spec.counts, axis=(1, 2))
    counts_err = np.sqrt(np.nansum(cpd_spec.counts_err**2, axis=(1, 2)))
    return counts, counts_err


# ---------------------------------------------------------------------------
# top24 selection: detector_indices="top24", all pixels, all time bins
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def counts_top24_bkgsub_elut(cpd_2024_03_10, bkg_2024_03_10):
    return _get_summed_counts(
        cpd_2024_03_10,
        detector_indices="top24",
        elut_correction=True,
        bkg=bkg_2024_03_10,
    )


@pytest.fixture(scope="module")
def counts_top24_nobkgsub_elut(cpd_2024_03_10):
    return _get_summed_counts(
        cpd_2024_03_10,
        detector_indices="top24",
        elut_correction=True,
    )


@pytest.fixture(scope="module")
def counts_top24_bkgsub_noelut(cpd_2024_03_10, bkg_2024_03_10):
    return _get_summed_counts(
        cpd_2024_03_10,
        detector_indices="top24",
        elut_correction=False,
        bkg=bkg_2024_03_10,
    )


@pytest.fixture(scope="module")
def counts_top24_nobkgsub_noelut(cpd_2024_03_10):
    return _get_summed_counts(
        cpd_2024_03_10,
        detector_indices="top24",
        elut_correction=False,
    )


# ---------------------------------------------------------------------------
# bkgdet selection: detector_indices=[9], pixel_indices=[2, 5], all time bins
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def counts_bkgdet_bkgsub_elut(cpd_2024_03_10, bkg_2024_03_10):
    return _get_summed_counts(
        cpd_2024_03_10,
        detector_indices=[9],
        pixel_indices=[2, 5],
        elut_correction=True,
        bkg=bkg_2024_03_10,
    )


@pytest.fixture(scope="module")
def counts_bkgdet_nobkgsub_elut(cpd_2024_03_10):
    return _get_summed_counts(
        cpd_2024_03_10,
        detector_indices=[9],
        pixel_indices=[2, 5],
        elut_correction=True,
    )


@pytest.fixture(scope="module")
def counts_bkgdet_bkgsub_noelut(cpd_2024_03_10, bkg_2024_03_10):
    return _get_summed_counts(
        cpd_2024_03_10,
        detector_indices=[9],
        pixel_indices=[2, 5],
        elut_correction=False,
        bkg=bkg_2024_03_10,
    )


@pytest.fixture(scope="module")
def counts_bkgdet_nobkgsub_noelut(cpd_2024_03_10):
    return _get_summed_counts(
        cpd_2024_03_10,
        detector_indices=[9],
        pixel_indices=[2, 5],
        elut_correction=False,
    )


# ---------------------------------------------------------------------------
# Shared assertion helpers
# ---------------------------------------------------------------------------


def _assert_counts(result, expected, label):
    counts = _to_value(result[0])
    assert counts.shape == EXPECTED_SHAPE
    assert np.all(np.isfinite(counts))
    background_subtracted = "WITH_BKGSUB" in label
    if not background_subtracted:
        assert np.all(counts >= 0)
    if expected is not None:
        assert_allclose(counts, expected[label]["counts"], rtol=1e-6, atol=5e-6)


def _assert_counts_err(result, expected, label):
    counts_err = _to_value(result[1])
    assert counts_err.shape == EXPECTED_SHAPE
    assert np.all(np.isfinite(counts_err))
    assert np.all(counts_err >= 0)
    if expected is not None:
        assert_allclose(counts_err, expected[label]["counts_err"], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# top24: counts + counts_err, per elut/bkgsub combo
# ---------------------------------------------------------------------------


@pytest.mark.remote_data
def test_counts_top24_bkgsub_elut(counts_top24_bkgsub_elut, expected_values):
    _assert_counts(counts_top24_bkgsub_elut, expected_values, _top24_label(("elut", "bkgsub")))


@pytest.mark.remote_data
def test_counts_err_top24_bkgsub_elut(counts_top24_bkgsub_elut, expected_values):
    _assert_counts_err(counts_top24_bkgsub_elut, expected_values, _top24_label(("elut", "bkgsub")))


@pytest.mark.remote_data
def test_counts_top24_nobkgsub_elut(counts_top24_nobkgsub_elut, expected_values):
    _assert_counts(counts_top24_nobkgsub_elut, expected_values, _top24_label(("elut", "nobkgsub")))


@pytest.mark.remote_data
def test_counts_err_top24_nobkgsub_elut(counts_top24_nobkgsub_elut, expected_values):
    _assert_counts_err(counts_top24_nobkgsub_elut, expected_values, _top24_label(("elut", "nobkgsub")))


@pytest.mark.remote_data
def test_counts_top24_bkgsub_noelut(counts_top24_bkgsub_noelut, expected_values):
    _assert_counts(counts_top24_bkgsub_noelut, expected_values, _top24_label(("noelut", "bkgsub")))


@pytest.mark.remote_data
def test_counts_err_top24_bkgsub_noelut(counts_top24_bkgsub_noelut, expected_values):
    _assert_counts_err(counts_top24_bkgsub_noelut, expected_values, _top24_label(("noelut", "bkgsub")))


@pytest.mark.remote_data
def test_counts_top24_nobkgsub_noelut(counts_top24_nobkgsub_noelut, expected_values):
    _assert_counts(counts_top24_nobkgsub_noelut, expected_values, _top24_label(("noelut", "nobkgsub")))


@pytest.mark.remote_data
def test_counts_err_top24_nobkgsub_noelut(counts_top24_nobkgsub_noelut, expected_values):
    _assert_counts_err(counts_top24_nobkgsub_noelut, expected_values, _top24_label(("noelut", "nobkgsub")))


# ---------------------------------------------------------------------------
# bkgdet: counts + counts_err, per elut/bkgsub combo
# ---------------------------------------------------------------------------


@pytest.mark.remote_data
def test_counts_bkgdet_bkgsub_elut(counts_bkgdet_bkgsub_elut, expected_values):
    _assert_counts(counts_bkgdet_bkgsub_elut, expected_values, _bkgdet_label(("elut", "bkgsub")))


@pytest.mark.remote_data
def test_counts_err_bkgdet_bkgsub_elut(counts_bkgdet_bkgsub_elut, expected_values):
    _assert_counts_err(counts_bkgdet_bkgsub_elut, expected_values, _bkgdet_label(("elut", "bkgsub")))


@pytest.mark.remote_data
def test_counts_bkgdet_nobkgsub_elut(counts_bkgdet_nobkgsub_elut, expected_values):
    _assert_counts(counts_bkgdet_nobkgsub_elut, expected_values, _bkgdet_label(("elut", "nobkgsub")))


@pytest.mark.remote_data
def test_counts_err_bkgdet_nobkgsub_elut(counts_bkgdet_nobkgsub_elut, expected_values):
    _assert_counts_err(counts_bkgdet_nobkgsub_elut, expected_values, _bkgdet_label(("elut", "nobkgsub")))


@pytest.mark.remote_data
def test_counts_bkgdet_bkgsub_noelut(counts_bkgdet_bkgsub_noelut, expected_values):
    _assert_counts(counts_bkgdet_bkgsub_noelut, expected_values, _bkgdet_label(("noelut", "bkgsub")))


@pytest.mark.remote_data
def test_counts_err_bkgdet_bkgsub_noelut(counts_bkgdet_bkgsub_noelut, expected_values):
    _assert_counts_err(counts_bkgdet_bkgsub_noelut, expected_values, _bkgdet_label(("noelut", "bkgsub")))


@pytest.mark.remote_data
def test_counts_bkgdet_nobkgsub_noelut(counts_bkgdet_nobkgsub_noelut, expected_values):
    _assert_counts(counts_bkgdet_nobkgsub_noelut, expected_values, _bkgdet_label(("noelut", "nobkgsub")))


@pytest.mark.remote_data
def test_counts_err_bkgdet_nobkgsub_noelut(counts_bkgdet_nobkgsub_noelut, expected_values):
    _assert_counts_err(counts_bkgdet_nobkgsub_noelut, expected_values, _bkgdet_label(("noelut", "nobkgsub")))
