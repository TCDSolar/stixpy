"""Tests for CAL products and offline calibration-file selection."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
from aiohttp import ClientError
from parfive import Results

import astropy.units as u
from astropy.io.fits.verify import VerifyError
from astropy.time import Time

from sunpy.time import TimeRange

from stixpy.data.test import STIX_CAL_ENERGY
from stixpy.net.client import StixQueryResponse
from stixpy.product import Product
from stixpy.product.sources import cal
from stixpy.product.sources.cal import (
    CalibrationProduct,
    EnergyCalibration,
    _normalise,
    _parse_cal_filename,
    find_energy_calibration_file_for_time,
)

# ---------------------------------------------------------------------------
# Product class
# ---------------------------------------------------------------------------


def test_energy_calibration_loads_from_local_fits():
    p = Product(STIX_CAL_ENERGY)
    assert isinstance(p, EnergyCalibration)
    assert isinstance(p, CalibrationProduct)


def test_calibration_product_ob_elut_name():
    p = Product(STIX_CAL_ENERGY)
    assert p.ob_elut_name == "elut_table_20241114"


def test_calibration_product_time_range():
    p = Product(STIX_CAL_ENERGY)
    tr = p.time_range
    assert isinstance(tr, TimeRange)
    # File header gives DATE-BEG / DATE-END spanning ~24 h.
    assert (tr.end - tr.start).to_value(u.h) == pytest.approx(24, abs=0.5)


def test_is_datasource_for_dispatch_picks_energycalibration():
    # Synthetic minimal meta: classmethod call doesn't need a real Product.
    meta = {"STYPE": 21, "SSTYPE": 6, "SSID": 41, "level": "CAL"}
    assert EnergyCalibration.is_datasource_for(meta=meta) is True

    # Wrong level
    meta_l1 = {**meta, "level": "L1"}
    assert EnergyCalibration.is_datasource_for(meta=meta_l1) is False

    # Wrong SSID
    meta_other = {**meta, "SSID": 42}
    assert EnergyCalibration.is_datasource_for(meta=meta_other) is False


# ---------------------------------------------------------------------------
# Filename parser
# ---------------------------------------------------------------------------


def test_parse_cal_filename_extracts_start_end():
    name = "solo_CAL_stix-cal-energy_20250302T230511-20250303T230512_V02.fits"
    start, end = _parse_cal_filename(name)
    assert start == Time("2025-03-02T23:05:11")
    assert end == Time("2025-03-03T23:05:12")


def test_parse_cal_filename_raises_on_unmatched_name():
    with pytest.raises(ValueError, match="Not a recognised"):
        _parse_cal_filename("not-a-cal-file.fits")


# ---------------------------------------------------------------------------
# Helper — find_energy_calibration_file_for_time (collaborators mocked)
# ---------------------------------------------------------------------------


@pytest.fixture
def cal_candidates():
    start = Time(["2023-01-01", "2023-01-02"])
    return StixQueryResponse(
        {
            "Start Time": start,
            "End Time": start + 1 * u.day,
            "url": ["older.fits", "nearest.fits"],
            "Instrument": ["STIX", "STIX"],
            "Level": ["CAL", "CAL"],
            "DataType": ["CAL", "CAL"],
            "DataProduct": ["cal-energy", "cal-energy"],
            "Request ID": ["-", "-"],
            "Ver": ["V02", "V02"],
        }
    )


@pytest.fixture
def cal_mocks(monkeypatch, cal_candidates):
    """Use real search-result tables; mock only external calls and metadata reads."""
    mocks = SimpleNamespace(
        search=Mock(return_value={"stix": cal_candidates}),
        fetch=Mock(side_effect=lambda rows: Results(rows["url"])),
        get_elut=Mock(return_value=SimpleNamespace(file="elut_table_20230101.csv")),
        read_livetime=Mock(return_value=50_000 * u.s),
    )
    monkeypatch.setattr(cal.Fido, "search", mocks.search)
    monkeypatch.setattr(cal.Fido, "fetch", mocks.fetch)
    monkeypatch.setattr(cal, "_read_livetime", mocks.read_livetime)
    monkeypatch.setattr("stixpy.calibration.elut.get_elut", mocks.get_elut)
    # The recorded-ELUT sanity check is outside these selection tests.
    monkeypatch.setattr("stixpy.product.product_factory.Product", Mock(return_value=object()))
    return mocks


@pytest.mark.parametrize(
    "time, lookup, midpoint",
    [
        pytest.param(Time("2023-01-02T12:00"), "2023-01-02T12:00", "2023-01-02T12:00", id="scalar"),
        pytest.param(("2023-01-01T23:00", "2023-01-02T01:00"), "2023-01-01T23:00", "2023-01-02", id="tuple"),
        pytest.param([Time("2023-01-01T23:00"), Time("2023-01-02T01:00")], "2023-01-01T23:00", "2023-01-02", id="list"),
        pytest.param(Time(["2023-01-01T23:00", "2023-01-02T01:00"]), "2023-01-01T23:00", "2023-01-02", id="time-array"),
        pytest.param(
            TimeRange("2023-01-01T23:00", "2023-01-02T01:00"), "2023-01-01T23:00", "2023-01-02", id="time-range"
        ),
    ],
)
def test_normalise_time(time, lookup, midpoint):
    t_lookup, t_mid = _normalise(time)
    assert t_lookup.isclose(Time(lookup))
    assert t_mid.isclose(Time(midpoint))


def test_find_energy_calibration_no_files_raises(cal_mocks):
    cal_mocks.search.return_value = {"stix": []}
    with pytest.raises(ValueError, match="No calibration files found"):
        find_energy_calibration_file_for_time(Time("2023-01-02T12:00"))
    cal_mocks.fetch.assert_not_called()


def test_find_energy_calibration_no_elut_match_raises(cal_mocks):
    # First lookup is for the flare; both candidates use a different ELUT.
    cal_mocks.get_elut.side_effect = [
        SimpleNamespace(file=name) for name in ["active.csv", "different.csv", "different.csv"]
    ]
    with pytest.raises(ValueError, match="ELUT mismatch"):
        find_energy_calibration_file_for_time(Time("2023-01-02T12:00"))
    cal_mocks.read_livetime.assert_not_called()
    cal_mocks.fetch.assert_not_called()


def test_find_energy_calibration_no_long_enough_files_raises(cal_mocks, cal_candidates):
    cal_candidates["End Time"] = cal_candidates["Start Time"] + 1 * u.h
    with pytest.raises(ValueError, match="duration"):
        find_energy_calibration_file_for_time(Time("2023-01-02T12:00"))
    cal_mocks.read_livetime.assert_not_called()
    cal_mocks.fetch.assert_not_called()


def test_find_energy_calibration_picks_closest_mid_time(cal_mocks):
    result = find_energy_calibration_file_for_time(Time("2023-01-02T13:00"))
    assert result == Path("nearest.fits")
    cal_mocks.fetch.assert_called_once()
    assert list(cal_mocks.fetch.call_args.args[0]["url"]) == ["nearest.fits"]


def test_find_energy_calibration_with_real_elut_lookup(monkeypatch, cal_candidates):
    monkeypatch.setattr(cal.Fido, "search", Mock(return_value={"stix": cal_candidates}))
    read_livetime = Mock(return_value=0 * u.s)
    monkeypatch.setattr(cal, "_read_livetime", read_livetime)
    with pytest.raises(ValueError, match="LIVETIME threshold"):
        find_energy_calibration_file_for_time(Time("2023-01-02T13:00"))
    assert read_livetime.call_args_list == [call("nearest.fits"), call("older.fits")]


def test_find_energy_calibration_range_uses_start_for_elut_and_midpoint_for_ranking(cal_mocks):
    flare = TimeRange("2023-01-01T23:00", "2023-01-03T03:00")
    result = find_energy_calibration_file_for_time(flare)
    assert result == Path("nearest.fits")
    assert cal_mocks.get_elut.call_args_list[0] == call(flare.start.datetime)


@pytest.mark.parametrize(
    "livetimes, expected, reads",
    [
        pytest.param([50_000], "nearest.fits", ["nearest.fits"], id="nearest-passes"),
        pytest.param([1_000, 50_000], "older.fits", ["nearest.fits", "older.fits"], id="fallback-passes"),
        pytest.param([100, 100], None, ["nearest.fits", "older.fits"], id="all-fail"),
    ],
)
def test_find_energy_calibration_livetime_selection(cal_mocks, livetimes, expected, reads):
    cal_mocks.read_livetime.side_effect = [value * u.s for value in livetimes]
    time = Time("2023-01-02T13:00")
    if expected is None:
        with pytest.raises(ValueError, match="LIVETIME threshold"):
            find_energy_calibration_file_for_time(time)
        cal_mocks.fetch.assert_not_called()
    else:
        assert find_energy_calibration_file_for_time(time) == Path(expected)
        cal_mocks.fetch.assert_called_once()
        assert list(cal_mocks.fetch.call_args.args[0]["url"]) == [expected]
    assert cal_mocks.read_livetime.call_args_list == [call(url) for url in reads]


@pytest.mark.parametrize(
    "error",
    [
        OSError("Could not read file"),
        ClientError("HTTP request failed"),
        ValueError("Range requests unsupported"),
        KeyError("LIVETIME"),
        VerifyError("Invalid FITS header"),
    ],
    ids=["file", "network", "range", "missing-keyword", "invalid-header"],
)
def test_find_energy_calibration_skips_unreadable_candidate(cal_mocks, error, caplog):
    cal_mocks.read_livetime.side_effect = [error, 50_000 * u.s]
    assert find_energy_calibration_file_for_time(Time("2023-01-02T13:00")) == Path("older.fits")
    assert cal_mocks.read_livetime.call_args_list == [call("nearest.fits"), call("older.fits")]
    cal_mocks.fetch.assert_called_once()
    assert list(cal_mocks.fetch.call_args.args[0]["url"]) == ["older.fits"]
    assert "Could not read LIVETIME from nearest.fits" in caplog.text


def test_find_energy_calibration_propagates_unexpected_read_error(cal_mocks):
    cal_mocks.read_livetime.side_effect = [RuntimeError("Unexpected bug"), 50_000 * u.s]
    with pytest.raises(RuntimeError, match="Unexpected bug"):
        find_energy_calibration_file_for_time(Time("2023-01-02T13:00"))
    cal_mocks.read_livetime.assert_called_once_with("nearest.fits")
    cal_mocks.fetch.assert_not_called()


def test_find_energy_calibration_livetime_custom_threshold(cal_mocks):
    cal_mocks.read_livetime.return_value = 40_000 * u.s
    with pytest.raises(ValueError, match="LIVETIME threshold"):
        find_energy_calibration_file_for_time(Time("2023-01-02T12:00"), min_livetime=50_000 * u.s)
    cal_mocks.fetch.assert_not_called()


def test_find_energy_calibration_window_uses_module_defaults(cal_mocks):
    find_energy_calibration_file_for_time(Time("2023-01-02T12:00"))
    cal_mocks.search.assert_called_once()
    time_attr = cal_mocks.search.call_args.args[0]
    day_midnight = Time("2023-01-02")
    assert time_attr.start.isclose(day_midnight - cal._DEFAULT_WINDOW_PAST)
    assert time_attr.end.isclose(day_midnight + cal._DEFAULT_WINDOW_FUTURE + 1 * u.day)


def test_read_livetime_uses_fsspec_range_read(monkeypatch):
    open_fits = MagicMock()
    open_fits.return_value.__enter__.return_value = [SimpleNamespace(header={"LIVETIME": 42.0})]
    monkeypatch.setattr(cal.fits, "open", open_fits)
    assert cal._read_livetime("https://example/cal.fits") == 42 * u.s
    open_fits.assert_called_once_with("https://example/cal.fits", use_fsspec=True, fsspec_kwargs={"block_size": 16384})


# ---------------------------------------------------------------------------
# Remote-data smoke test
# ---------------------------------------------------------------------------


@pytest.mark.remote_data
def test_find_energy_calibration_picks_2024_04_01_for_2024_03_28_flare():
    """
    Real-archive smoke: at the 2024-03-28T06:26:45 flare, the closer-in-time
    cal files happen to fall below the LIVETIME threshold, so the LIVETIME
    walk must fall back to the longer (good live-time) file dated
    2024-03-31 → 2024-04-01.
    """
    path = find_energy_calibration_file_for_time(Time("2024-03-28T06:26:45"))
    # The selected file's filename-derived END time should land on 2024-04-01.
    _start, end = _parse_cal_filename(path.name)
    assert end.utc.iso.startswith("2024-04-01"), f"Expected the 2024-04-01-ending cal file, got {path.name}"


@pytest.mark.remote_data
def test_fido_finds_and_loads_cal_file():
    """End-to-end: Fido search → download → load → product props are sane."""
    from sunpy.net import Fido
    from sunpy.net import attrs as a

    res = Fido.search(
        a.Time("2021-10-09T00:00:00", "2021-10-09T23:59:59"),
        a.Instrument.stix,
        a.Level("CAL"),
        a.stix.DataType.cal,
        a.stix.DataProduct.cal_energy,
    )
    assert len(res["stix"]) >= 1

    res["stix"].filter_for_latest_version()
    files = Fido.fetch(res["stix"])
    assert len(files) >= 1
    assert len(files.errors) == 0

    cal = Product(files[0])
    assert isinstance(cal, EnergyCalibration)
    # Daily CAL files cover roughly 24 hours of acquisition; tolerate a
    # ~1 h margin for files near operational transitions.
    duration_h = (cal.time_range.end - cal.time_range.start).to_value(u.h)
    assert duration_h == pytest.approx(24, abs=1)
    # ELUT name is the on-board ELUT in use during recording.
    assert cal.ob_elut_name.startswith("elut_table_")
