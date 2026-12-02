from pathlib import Path

import numpy as np
import pytest

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table

from stixpy.calibration.grid import CFL_BKG_0, FINEST_ALL_0, get_grid_transmission, grid_transmission
from stixpy.coordinates.frames import STIXImaging

GRID_DIR = Path(__file__).parent.parent.parent / "config" / "data" / "grid"
ON_AXIS = SkyCoord(0 * u.arcsec, 0 * u.arcsec, frame=STIXImaging)
IMAGING = np.setdiff1d(np.arange(32), CFL_BKG_0)


@pytest.fixture
def intercepts():
    return np.asarray(Table.read(GRID_DIR / "stix_subcoll_transmission_10_15keV.csv", format="ascii.csv")["intercept"])


def test_grid_transmission_shape():
    transmission = get_grid_transmission([10, 20, 30] * u.keV, [0, 5, 10, 20], ON_AXIS)
    assert transmission.shape == (3, 4)


def test_grid_transmission_requires_quantity():
    with pytest.raises(TypeError):
        get_grid_transmission([10, 20], IMAGING, ON_AXIS)


def test_grid_transmission_on_axis_matches_calibration(intercepts):
    # The calibration was measured at 10-15 keV, where the grids are close to opaque, so the model should match the
    # measured on-axis transmission to within a few percent
    transmission = get_grid_transmission(12.5 * u.keV, IMAGING, ON_AXIS)[0]
    assert np.allclose(transmission, intercepts[IMAGING], rtol=0.05)


def test_grid_transmission_finest_grids(intercepts):
    transmission = get_grid_transmission([12.5, 100] * u.keV, FINEST_ALL_0, ON_AXIS)
    assert np.all(np.isfinite(transmission))
    assert np.all((transmission > 0) & (transmission < 1))
    # No shadowing term for the finest grids so they match the calibration closely at low energy
    assert np.allclose(transmission[0], intercepts[FINEST_ALL_0], rtol=1e-3)
    assert np.all(transmission[1] > transmission[0])


def test_grid_transmission_increases_with_energy():
    # Not monotonic due to the tungsten absorption edges (e.g. K-edge at 69.5 keV) so compare well separated energies
    energies = [15, 30, 60, 200, 1000] * u.keV
    transmission = get_grid_transmission(energies, IMAGING, ON_AXIS)
    assert np.all(np.diff(transmission[[0, 1, 2]], axis=0) > 0)
    assert np.all(np.diff(transmission[[2, 3, 4]], axis=0) > 0)
    assert np.all(transmission[-1] > 0.9)
    assert np.all(transmission <= 1)


def test_grid_transmission_cfl_bkg():
    nominal = Table.read(GRID_DIR / "nom_bkg_grid_transmission.txt", format="ascii.no_header", comment="[;~]")["col1"]
    transmission = get_grid_transmission([10, 50, 100] * u.keV, CFL_BKG_0, ON_AXIS)
    assert np.all(transmission == np.asarray(nominal[CFL_BKG_0]))


@pytest.mark.parametrize("model", ["calibrated", "geometric"])
def test_grid_transmission_flare_location_inputs(model):
    on_axis_none = get_grid_transmission(20 * u.keV, IMAGING, model=model)
    on_axis_coord = get_grid_transmission(20 * u.keV, IMAGING, ON_AXIS, model=model)
    assert np.allclose(on_axis_none, on_axis_coord)

    off_axis_coord = get_grid_transmission(
        20 * u.keV, IMAGING, SkyCoord(300 * u.arcsec, 500 * u.arcsec, frame=STIXImaging), model=model
    )
    assert not np.allclose(off_axis_coord, on_axis_coord)


@pytest.mark.parametrize("model", ["calibrated", "geometric"])
def test_grid_transmission_bad_flare_location(model):
    with pytest.raises(ValueError, match="STIXImaging"):
        get_grid_transmission(20 * u.keV, IMAGING, SkyCoord(0 * u.deg, 0 * u.deg, frame="icrs"), model=model)
    with pytest.raises(TypeError, match="SkyCoord"):
        get_grid_transmission(20 * u.keV, IMAGING, [0, 0, 0] * u.arcsec, model=model)


def test_grid_transmission_default_model():
    default = get_grid_transmission([10, 100] * u.keV, np.arange(32), ON_AXIS)
    calibrated = get_grid_transmission([10, 100] * u.keV, np.arange(32), ON_AXIS, model="calibrated")
    np.testing.assert_array_equal(default, calibrated)


def test_grid_transmission_invalid_model():
    with pytest.raises(ValueError, match="Unknown grid transmission model"):
        get_grid_transmission(20 * u.keV, IMAGING, model="unknown")


def test_geometric_grid_transmission_detector_order():
    # Historical on-axis values, including the unit transmission for finest/CFL/BKG grids.
    transmission = get_grid_transmission([10, 100] * u.keV, [31, 0, 12, 8, 9, 0], model="geometric")
    expected = [0.26104531, 0.38359416, 1, 1, 1, 0.38359416]
    assert transmission.shape == (2, 6)
    np.testing.assert_allclose(transmission, [expected, expected], rtol=1e-7)
    single = get_grid_transmission(100 * u.keV, 31, model="geometric")
    assert single.shape == (1, 1)
    np.testing.assert_allclose(single, [[expected[0]]], rtol=1e-7)


def test_grid_transmission_non_positive():
    # sc 13 (1b) has a small intercept (0.0384), a positive slope (0.0093 / deg) and is oriented at ~90 deg, so a
    # large enough negative Ty gives a negative transmission
    with pytest.raises(ValueError, match="<= 0"):
        get_grid_transmission(20 * u.keV, [12], SkyCoord(0 * u.deg, -5 * u.deg, frame=STIXImaging))


def test_grid_model_uses_length_units():
    result = grid_transmission(1 * u.mm, 0.5 * u.mm, 0.2 * u.mm, [0.01, 1] * u.mm)
    assert result.shape == (2,)
    assert np.all((result > 0) & (result < 1))
    with pytest.raises(u.UnitsError):
        grid_transmission(1 * u.deg, 0.5 * u.mm, 0.2 * u.mm, [0.01, 1] * u.mm)


# Output values taken from IDL routine
@pytest.mark.parametrize(
    "coords,transmission",
    [
        (
            SkyCoord(*[0, 0] * u.arcsec, frame=STIXImaging),
            [
                [0.38359416, 0.24363935, 0.26036045, 0.26388368, 0.28507271, 0.24874112, 0.41114664, 0.25676244,
                 1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000, 0.26332209, 0.24405889, 0.26135680,
                 1.00000000, 1.00000000, 1.00000000, 0.26654890, 0.25451636, 0.25651491, 0.27999377, 0.23954011,
                 0.29099935, 0.25652689, 0.23173763, 0.27111799, 0.39068285, 0.26008865, 0.26436430, 0.26104531,]
            ],
        ),
        (
            SkyCoord(*[0, 500.0] * u.arcsec, frame=STIXImaging),
            [
                0.38119361, 0.23916472, 0.25980136, 0.26185310, 0.28049889, 0.24295497, 0.39690757, 0.25528145,
                1.00000000, 1.00000000, 1.00000000, 1.00000000, 1.00000000, 0.26191920, 0.24099952, 0.26109657,
                1.00000000, 1.00000000, 1.00000000, 0.26544300, 0.25416556, 0.25598019, 0.27559373, 0.23802824,
                0.28210551, 0.25501686, 0.23110151, 0.26802292, 0.38006619, 0.25902179, 0.26052520, 0.25992528,
            ],
        ),
    ],
)  # fmt: skip
def test_geometric_grid_transmission_reference(coords, transmission):
    grid_transmission = get_grid_transmission([10, 100] * u.keV, np.arange(32), coords, model="geometric")
    assert np.allclose(grid_transmission, np.array(transmission))
