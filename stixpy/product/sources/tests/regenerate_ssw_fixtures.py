"""Regenerate signed count/error fixtures with STIX-GSW v0.6.2 and HISSW.

Run from the repository root with STIX_GSW_REPO, SSW and IDL_DIR configured.
The daily ELUT algorithm is disabled. Static pixel ELUT factors are calculated
in IDL from the calibration CSV. Existing SRM extensions are retained.
Tuple fixtures retain every bin in float32 (rounding below 6e-8 relative,
versus test rtol=1e-6). Pixel ELUT-on arrays are represented by their base
arrays and the static factors independently calculated by IDL.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from astropy.io import fits

from sunpy.data import cache

from stixpy.product import Product
from stixpy.product.sources._selection import _kept_energy_bins, _time_indices_format

DATA = Path(__file__).resolve().parent / "data"


def regenerate():
    import hissw

    from stixpy.product.sources.tests import test_science_sunkit_spex_1dspec as pixel
    from stixpy.product.sources.tests import test_science_sunkit_spex_1dspec_spec as spectrogram

    repo = os.environ["STIX_GSW_REPO"]
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "v0.6.2^{commit}"], text=True).strip()
    with tempfile.TemporaryDirectory(prefix="stix-v062-") as directory:
        root = Path(directory)
        archive = subprocess.check_output(["git", "-C", repo, "archive", "v0.6.2", "stix"])
        subprocess.run(["tar", "-x", "-C", directory], input=archive, check=True)
        source_root = root / "stix/idl"
        for routine in ("stx_convert_pixel_data", "stx_convert_spectrogram"):
            source = (source_root / "processing/spectrogram" / f"{routine}.pro").read_text()
            handoff = source.index("  stx_convert_spectrogram2ospex, spec_data")
            static = ""
            if routine == "stx_convert_pixel_data":
                static = """
stx_read_elut, ekev_actual=ekev_actual, elut_filename=elut_filename
ave_edge = mean(reform(ekev_actual[*,pixels_used,detectors_used,0],31,n_elements(pixels_used),n_elements(detectors_used)),dim=2)
ave_edge = mean(reform(ave_edge,31,n_elements(detectors_used)),dim=2)
live_factor = (ct_edges[1:*]-ct_edges[0:n_elements(ct_edges)-2]) / (ave_edge[1:*]-ave_edge[0:29])
"""
            capture = """
common stixpy_reference, live_counts, live_errors, live_fraction, live_factor
live_counts = spec
live_errors = spec_error
live_fraction = spec_data.ltime
live_factor = dblarr(n_elements(ct_edges)-1) + 1d
"""
            (root / f"{routine}.pro").write_text(source[:handoff] + capture + static + "\nend\n")
        env = hissw.Environment(
            ssw_packages=["stix", "spex", "hessi", "xray"],
            extra_paths=[directory, f"+{source_root}"],
            idl_home=os.environ.get("IDL_DIR"),
            ssw_home=os.environ.get("SSW"),
        )
        background = cache.download(pixel.BKG_URL)
        cases = [
            ("top24", pixel.CPD_URL, pixel.T_RANGE_TOP24, ", det_ind='top24'"),
            ("bkgdet", pixel.CPD_URL, pixel.T_RANGE_BKGDET, ", det_ind=[9], pix_ind=[2,5]"),
            ("spec", spectrogram.SPEC_URL, spectrogram.T_RANGE, ""),
        ]
        replacements = {}
        for case, url, window, selection in cases:
            science_file = cache.download(url)
            science = Product(science_file)
            duration = science.data["timedel"].to_value("s")
            first, last = _time_indices_format(window, science.times, science.data["timedel"])[0]
            selected = slice(first, last + 1)
            routine = "stx_convert_spectrogram" if case == "spec" else "stx_convert_pixel_data"
            tuple_name = (
                "expected_values_spec_tuple.fits.gz" if case == "spec" else "expected_values_top24_tuple.fits.gz"
            )
            sum_name = {
                "top24": "expected_values_top24_detector_sum_new.fits.gz",
                "bkgdet": "expected_values_bkg_detector_sum_new.fits.gz",
                "spec": "expected_values_spec_sum.fits.gz",
            }[case]
            for with_background in (False, True):
                background_arg = f", fits_path_bk='{background}'" if with_background else ""
                result = env.run(
                    f"""
common stixpy_reference, live_counts, live_errors, live_fraction, live_factor
{routine}, fits_path_data='{science_file}'{background_arg}{selection}, plot=0, /silent, elut_correction=0
""",
                    save_vars=["live_counts", "live_errors", "live_fraction", "live_factor"],
                    verbose=True,
                )
                counts, errors = result["live_counts"], result["live_errors"]
                assert counts.shape == errors.shape == (len(duration), 30)
                exposure = duration * np.asarray(result["live_fraction"]).squeeze()
                for elut in (False, True):
                    factor = result["live_factor"] if elut else np.ones(30)
                    values, uncertainty = counts * factor, errors * factor
                    tuple_suffix = "WITH_BKGSUB" if with_background else "WITHOUT_BKGSUB"
                    if not elut and case != "spec":
                        tuple_suffix += "_NOELUT"
                    if case == "bkgdet":
                        tuple_suffix = "BKGDET_" + tuple_suffix
                    rates = values / exposure[:, None]
                    rate_errors = uncertainty / exposure[:, None]
                    if case != "spec" and elut:
                        factor_name = "ELUT_BKGDET" if case == "bkgdet" else "ELUT_TOP24"
                        replacements.setdefault(tuple_name, {})[factor_name] = (factor, None)
                    else:
                        replacements.setdefault(tuple_name, {})["COUNTS_" + tuple_suffix] = (rates, None)
                        replacements[tuple_name]["COUNTS_ERR_" + tuple_suffix] = (rate_errors, None)
                    suffix = "WITH_BKG" if with_background else "NO_BKG"
                    if not elut:
                        suffix += "_NO_ELUT"
                    total = values[selected].sum(axis=0)
                    # The converter's statistical/livetime errors precede OSPEX's
                    # calibration systematic, which is applied once after aggregation.
                    energies = science.energies[_kept_energy_bins(science.energies)]
                    centres = (energies["e_low"].to_value("keV") + energies["e_high"].to_value("keV")) / 2
                    fraction = np.select([centres < 7, centres < 10], [0.07, 0.05], default=0.03)
                    total_error = np.hypot(np.sqrt((uncertainty[selected] ** 2).sum(axis=0)), fraction * total)
                    live_exposure = float(exposure[selected].sum())
                    replacements.setdefault(sum_name, {})["COUNTS_" + suffix] = (total, live_exposure)
                    replacements[sum_name]["COUNTS_ERR_" + suffix] = (total_error, None)
        for name, changes in replacements.items():
            with fits.open(DATA / name) as existing:
                hdus = fits.HDUList(
                    [
                        hdu.copy()
                        for hdu in existing
                        if name != "expected_values_top24_tuple.fits.gz"
                        or hdu.name == "PRIMARY"
                        or hdu.name.endswith("_NOELUT")
                        or hdu.name.startswith("ELUT_")
                    ]
                )
            if "_tuple." in name:
                hdus[0].header["REFSTORE"] = "float32 arrays; pixel ELUT factors stored separately"
            hdus[0].header["GSWVER"] = "v0.6.2"
            hdus[0].header["GSWSHA"] = revision
            hdus[0].header["CLIPPED"] = False
            hdus[0].header["REFSCOPE"] = "counts, errors, exposure"
            hdus[0].header["SYSMODE"] = "7%,5%,3% after time sum; spectra only"
            hdus[0].header["ELUTMODE"] = "static pixel; none spectrogram"
            hdus[0].header["SCIFILE"] = Path(spectrogram.SPEC_URL if "spec_" in name else pixel.CPD_URL).name
            hdus[0].header["BKGFILE"] = Path(pixel.BKG_URL).name
            hdus[0].header.add_history(
                "Count/error arrays regenerated by stixpy.product.sources.tests.regenerate_ssw_fixtures."
            )
            for extension, (values, exposure) in changes.items():
                dtype = np.float32 if "_tuple." in name else np.float64
                if extension not in hdus:
                    hdus.append(fits.ImageHDU(name=extension))
                hdus[extension].data = np.asarray(values, dtype=dtype)
                hdus[extension].header["GSWVER"] = "v0.6.2"
                if exposure is not None:
                    hdus[extension].header["EXPTIME"] = exposure
            if "SRM" in hdus:
                hdus["SRM"].header.add_history("SRM retained from the previous calibration fixture.")
            hdus.writeto(DATA / name, overwrite=True, checksum=True)
            print(f"Regenerated {name}", flush=True)


if __name__ == "__main__":
    regenerate()
