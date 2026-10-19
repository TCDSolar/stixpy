import numpy as np
import pytest
from numpy.testing import assert_allclose

import astropy.units as u
from astropy.table import QTable

from stixpy.product.sources.science import CompressedPixelData, Spectrogram, SummedCompressedPixelData

# synthetic products have no ELUT channels, so get_data is called without the ELUT correction
NO_ELUT = {"elut_correction": False}


def _make_product(cls, counts, *, timedel=1, triggers=1000.0, detector_off=(), pixel_off=(), energies=None):
    """
    Build a synthetic science product with triggers, so the livetime correction can be applied.

    Pixel data `counts` are (time, detector, pixel, energy) for the detectors and pixels that are on, spectrogram
    `counts` are (time, energy).
    """
    nt, ne = counts.shape[0], counts.shape[-1]
    dmask = np.ones(32, dtype=int)
    dmask[list(detector_off)] = 0
    pmask = np.ones(12, dtype=int)
    pmask[list(pixel_off)] = 0

    data = QTable()
    data["time"] = np.arange(nt) * timedel * u.s
    data["timedel"] = np.full(nt, timedel, dtype=float) * u.s
    data["pixel_masks"] = np.tile(pmask, (nt, 1))
    data["rcr"] = np.zeros(nt, dtype=int)
    data["counts"] = counts * u.ct
    data["counts_comp_err"] = np.zeros(counts.shape) * u.ct
    control = QTable()
    control["energy_bin_edge_mask"] = np.ones((1, ne + 1), dtype=int)
    if cls is Spectrogram:
        data["triggers"] = np.full(nt, 16 * triggers * timedel)
        data["triggers_comp_err"] = np.zeros(nt)
        control["detector_masks"] = dmask[None, :]
    else:
        data["triggers"] = np.full((nt, 16), triggers * timedel)
        data["triggers_comp_err"] = np.zeros((nt, 16))
        data["detector_masks"] = np.tile(dmask, (nt, 1))
    if energies is None:
        energies = QTable()
        energies["e_low"] = (np.arange(ne) + 4) * u.keV
        energies["e_high"] = (np.arange(ne) + 5) * u.keV
    return cls(
        meta={"date-obs": "2024-01-01T00:00:00"}, control=control, data=data, energies=energies, idb_versions=None
    )


@pytest.fixture
def cpd():
    """Pixel data with 3 time bins, detectors 10, 11 and pixel 7 off."""
    rng = np.random.default_rng(0)
    counts = rng.integers(50, 100, size=(3, 30, 11, 4)).astype(float)
    return _make_product(CompressedPixelData, counts, detector_off=(10, 11), pixel_off=(7,))


@pytest.fixture
def bkg():
    """A background with one 100 s time bin of 2 counts per detector, pixel and energy bin."""
    return _make_product(CompressedPixelData, np.full((1, 32, 12, 4), 2.0), timedel=100)


@pytest.fixture
def bkg_zero():
    return _make_product(CompressedPixelData, np.zeros((1, 32, 12, 4)), timedel=100)


@pytest.mark.parametrize(
    "selection",
    [
        {},
        {"detector_indices": [0, 3, 5]},
        {"detector_indices": [[0, 15], [16, 31]], "pixel_indices": [[0, 3], [4, 11]]},
        {"detector_indices": [[0, 31]], "time_indices": [[0, 2]]},
        {"pixel_indices": [1, 2]},
    ],
)
@pytest.mark.parametrize("vtype", ["c", "dcr"])
@pytest.mark.parametrize("ssw_compatible", [False, True])
def test_zero_background_unchanged(cpd, bkg_zero, selection, vtype, ssw_compatible):
    options = dict(vtype=vtype, ssw_compatible=ssw_compatible, **selection, **NO_ELUT)
    without = cpd.get_data(**options)
    with_bkg = cpd.get_data(bkg=bkg_zero, **options)

    assert with_bkg.counts.shape == without.counts.shape
    assert with_bkg.counts.unit == without.counts.unit
    assert_allclose(with_bkg.counts, without.counts)
    assert_allclose(with_bkg.counts_err, without.counts_err)
    assert with_bkg.livefrac.shape == without.livefrac.shape
    assert_allclose(with_bkg.livefrac, without.livefrac)
    assert with_bkg.livefrac_error is None


def test_background_scaled_and_subtracted(cpd, bkg):
    without = cpd.get_data(vtype="c", detector_indices=[0, 1], pixel_indices=[0], **NO_ELUT)
    with_bkg = cpd.get_data(vtype="c", detector_indices=[0, 1], pixel_indices=[0], bkg=bkg, **NO_ELUT)

    # both livetime fractions are the same, so the subtracted background is 2 ct / 100 s for each 1 s science bin
    assert_allclose(with_bkg.counts, without.counts - 0.02 * u.ct)
    assert np.all(with_bkg.counts_err > without.counts_err)


def test_background_spectrogram(bkg_zero, bkg):
    rng = np.random.default_rng(1)
    spec = _make_product(Spectrogram, rng.integers(500, 1000, size=(3, 4)).astype(float), detector_off=(9,))

    without = spec.get_data(vtype="cr", **NO_ELUT)
    zero = spec.get_data(vtype="cr", bkg=bkg_zero, **NO_ELUT)
    assert zero.counts.shape == without.counts.shape == (3, 1, 1, 4)
    assert_allclose(zero.counts, without.counts)
    assert_allclose(zero.counts_err, without.counts_err)

    # the background of the 31 detectors and 12 pixels summed on board into the spectrogram
    with_bkg = spec.get_data(vtype="c", bkg=bkg, **NO_ELUT)
    assert_allclose(with_bkg.counts, spec.get_data(vtype="c", **NO_ELUT).counts - 31 * 12 * 0.02 * u.ct)


def test_background_preserves_negative_counts(cpd):
    big = _make_product(CompressedPixelData, np.full((1, 32, 12, 4), 1e6), timedel=100)
    data = cpd.get_data(vtype="c", detector_indices=[[0, 31]], bkg=big, **NO_ELUT)
    assert np.all(data.counts < 0 * u.ct)
    assert np.all(data.counts_err > 0)


def test_background_livetime_false(cpd, bkg):
    with pytest.raises(ValueError, match="needs the livetime correction"):
        cpd.get_data(livetime_correction=False, bkg=bkg, **NO_ELUT)


def test_background_not_a_product(cpd):
    with pytest.raises(TypeError, match="bkg must be a STIX science product"):
        cpd.get_data(bkg=np.zeros(3), **NO_ELUT)


def test_background_spectrogram_rejected(cpd):
    spec = _make_product(Spectrogram, np.ones((1, 4)), timedel=100)
    with pytest.raises(ValueError, match="must be pixel data"):
        cpd.get_data(bkg=spec, **NO_ELUT)


def test_background_summed_pixels_rejected(cpd, bkg):
    pmask = np.zeros((4, 12), dtype=int)
    for i in range(4):
        pmask[i, i::4] = 1
    scpd = _make_product(SummedCompressedPixelData, np.ones((2, 32, 4, 4)))
    scpd.data["pixel_masks"] = np.tile(pmask, (2, 1, 1))
    scpd.pixel_masks = type(cpd.pixel_masks)(scpd.data["pixel_masks"])
    with pytest.raises(ValueError, match="summed pixel data"):
        scpd.get_data(bkg=bkg, **NO_ELUT)


def test_background_several_time_bins(cpd):
    two = _make_product(CompressedPixelData, np.ones((2, 32, 12, 4)), timedel=100)
    with pytest.raises(ValueError, match="single time bin, but it has 2"):
        cpd.get_data(bkg=two, **NO_ELUT)


def test_background_energy_mismatch(cpd):
    energies = QTable()
    energies["e_low"] = [4, 5, 6, 8] * u.keV
    energies["e_high"] = [5, 6, 8, 10] * u.keV
    other = _make_product(CompressedPixelData, np.ones((1, 32, 12, 4)), timedel=100, energies=energies)
    with pytest.raises(ValueError, match=r"science energy bins \['6-7', '7-8'\] keV are not in the background"):
        cpd.get_data(bkg=other, **NO_ELUT)


def test_background_detector_off(cpd):
    other = _make_product(CompressedPixelData, np.ones((1, 31, 11, 4)), timedel=100, detector_off=(3,), pixel_off=(2,))
    with pytest.raises(ValueError, match=r"Detectors \[3\] and pixels \[2\] are selected but are off"):
        cpd.get_data(bkg=other, **NO_ELUT)
    # detectors and pixels that are not selected need not be in the background
    cpd.get_data(detector_indices=[0, 1], pixel_indices=[0, 1], bkg=other, **NO_ELUT)


def test_background_detector_off_spectrogram():
    spec = _make_product(Spectrogram, np.ones((2, 4)))
    other = _make_product(CompressedPixelData, np.ones((1, 31, 12, 4)), timedel=100, detector_off=(5,))
    with pytest.raises(ValueError, match=r"Detectors \[5\] and pixels \[\] were summed on board"):
        spec.get_data(bkg=other, **NO_ELUT)


def test_background_rejects_different_elut_files(cpd, bkg, monkeypatch):
    from types import SimpleNamespace

    tables = iter(("science.csv", "background.csv"))
    monkeypatch.setattr("stixpy.product.sources.science.get_elut", lambda date: SimpleNamespace(file=next(tables)))

    with pytest.raises(ValueError, match=r"ELUT files differ: 'science.csv' and 'background.csv'"):
        cpd.get_data(bkg=bkg)


def test_background_negative_residuals_survive_time_sum():
    science_counts = np.broadcast_to(np.array([2.0, 8.0])[:, None, None, None], (2, 32, 12, 4)).copy()
    science = _make_product(CompressedPixelData, science_counts)
    background = _make_product(CompressedPixelData, np.full((1, 32, 12, 4), 5.0))
    options = dict(bkg=background, vtype="c", detector_indices=[0], pixel_indices=[0], **NO_ELUT)

    bins = science.get_data(**options)
    assert_allclose(bins.counts[:, 0, 0, 0], [-3, 3] * u.ct)
    summed = science.get_data(time_indices=[[0, 1]], **options)
    assert_allclose(summed.counts, 0 * u.ct, atol=1e-12 * u.ct)


def test_background_detector_reuses_science_rcr_alignment():
    counts = np.ones((20, 32, 12, 4))
    counts[:5, 0] = 1e5
    counts[15:, 0] = 1e5
    science = _make_product(CompressedPixelData, counts)
    science.data["rcr"] = np.r_[[0] * 5, [1] * 10, [0] * 5]
    background = _make_product(CompressedPixelData, np.ones((1, 32, 12, 4)), timedel=100)
    options = dict(vtype="c", detector_indices=[9], pixel_indices=[2, 5], **NO_ELUT)
    direct = science.get_data(**options)
    subtracted = science.get_data(bkg=background, **options)
    np.testing.assert_array_equal(subtracted.rcr, direct.rcr)
    np.testing.assert_array_equal(subtracted.rcr, np.r_[[0] * 4, [1] * 10, [0] * 6])


def test_spectrum_detector_ids_follow_count_order(monkeypatch):
    import sys
    from types import SimpleNamespace

    def capture(product, detectors, pixels, data, *args, **kwargs):
        return detectors, data.counts

    monkeypatch.setitem(
        sys.modules, "stixpy.product.sources._spectrum", SimpleNamespace(_get_sunkit_spex_spectrum=capture)
    )
    counts = np.ones((1, 32, 12, 4))
    counts[:, 2] *= 3
    product = _make_product(CompressedPixelData, counts, triggers=0)
    detectors, selected = product.get_data(
        detector_indices=[2, 0],
        pixel_indices=[0],
        sunkit_spex_spectrum=True,
        sunkit_spex_detector_sum=False,
        **NO_ELUT,
    )
    np.testing.assert_array_equal(detectors, [2, 0])
    assert_allclose(selected[0, :, 0, 0].to_value(u.ct), [3, 1])
    assert_allclose(selected[0, :, 0, 0], [3, 1] * u.ct)


def test_systematic_uncertainty_after_time_sum():
    counts = np.full((2, 32, 12, 4), 100.0)
    product = _make_product(CompressedPixelData, counts, triggers=0)
    options = dict(vtype="c", detector_indices=[0], pixel_indices=[0], time_indices=[[0, 1]], **NO_ELUT)
    baseline = product.get_data(**options)
    calibrated = product.get_data(sunkit_spex_systematic_error=True, **options)

    extra_variance = (calibrated.counts_err**2 - baseline.counts_err**2).to_value(u.ct**2)
    assert_allclose(extra_variance[0, 0, 0, 0], (0.07 * 200) ** 2)


def test_correlated_matches_legacy_without_combining(cpd, bkg):
    # with nothing combined over detectors or time, the parts of the uncertainty add up the same way
    kwargs = {"vtype": "c", "detector_indices": [0], "bkg": bkg, **NO_ELUT}
    legacy = cpd.get_data(**kwargs)
    correlated = cpd.get_data(error_model="correlated", **kwargs)
    assert_allclose(correlated.counts, legacy.counts)
    assert_allclose(correlated.counts_err, legacy.counts_err)


def test_correlated_background_error_linear_over_time(bkg):
    # no science counts, so the background is the whole uncertainty: one measurement scaled to all three time bins
    empty = _make_product(CompressedPixelData, np.zeros((3, 32, 12, 4)))
    kwargs = {"vtype": "c", "detector_indices": [0], "pixel_indices": [0], "time_indices": [[0, 2]], "bkg": bkg}
    legacy = empty.get_data(**kwargs, **NO_ELUT)
    correlated = empty.get_data(error_model="correlated", **kwargs, **NO_ELUT)
    assert_allclose(correlated.counts_err, np.sqrt(3) * legacy.counts_err)
    # and negative counts are kept
    assert_allclose(legacy.counts, correlated.counts)
    assert_allclose(correlated.counts, -3 * 0.02 * u.ct)


def test_error_model_unknown(cpd):
    with pytest.raises(ValueError, match="error_model must be one of"):
        cpd.get_data(error_model="independent", **NO_ELUT)
