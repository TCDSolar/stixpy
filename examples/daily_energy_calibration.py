"""
==================================
Plot daily calibration spectra
==================================

Download a daily CAL energy-calibration file and the original L1 calibration-source
spectrum named in its ``PARENT`` header. Plot all 384 detector/pixel spectra
before and after applying their daily gain and offset. Annotate the Ba-133 lines,
Cd/Te escape peaks and tungsten fluorescence on the calibrated plot.
"""

import matplotlib.pyplot as plt
import numpy as np

import astropy.units as u
from astropy.time import Time

from stixpy.net.client import STIXClient
from stixpy.product import Product
from stixpy.product.sources.cal import find_energy_calibration_file_for_time

###############################################################################
# Find and download the daily calibration. The helper selects a file recorded
# with the same onboard ELUT, with at least 12 hours of acquisition and 30,000 s
# of livetime, and the closest acquisition midpoint to the requested time.

calibration_path = find_energy_calibration_file_for_time(Time("2025-06-06T20:00"))
calibration = Product(calibration_path)
print(f"Daily calibration: {calibration.meta['FILENAME']}")

###############################################################################
# Download the exact L1 file recorded in PARENT, including its version. Its
# filename date identifies the archive directory; the CAL acquisition can span
# midnight, so its start date need not be the L1 filename date.
# Product downloads the file and caches it for subsequent runs.

parent_name = calibration.meta["PARENT"].strip()
parent_date = Time.strptime(parent_name.split("_")[3], "%Y%m%d")
source_url = f"{STIXClient.baseurl}/L1/{parent_date.strftime('%Y/%m/%d')}/CAL/{parent_name}"
source = Product(source_url)
print(f"Original source: {parent_name}")

###############################################################################
# An L1 file can hold several accumulated spectra. Match the acquisition using
# the spacecraft clock and integration time copied into the CAL CONTROL table,
# then follow the DATA control_index to the matching spectrum.

cal_control = calibration.control[0]
matching_control = (
    (source.control["scet_coarse"] == cal_control["scet_coarse"])
    & (source.control["scet_fine"] == cal_control["scet_fine"])
    & (source.control["integration_time"] == cal_control["integration_time"])
)
control_indices = source.control["index"][matching_control]
matching_rows = np.flatnonzero(np.isin(source.data["control_index"], control_indices))
if matching_rows.size != 1:
    raise ValueError("Expected exactly one L1 source spectrum matching the daily calibration.")
source_row = source.data[matching_rows[0]]

###############################################################################
# Plot all 32 detectors x 12 pixels on their original ADC bin axis. Each of the
# 1024 calibration bins covers four onboard ADC channels (ADU). Transpose and
# reshape so each column is one detector/pixel spectrum.

counts = source_row["counts"]
if counts.shape != (32, 12, 1024):
    raise ValueError("Expected L1 calibration-source counts with shape (32, 12, 1024).")
raw_spectra = counts.T.reshape(1024, -1)

fig_raw, ax_raw = plt.subplots(figsize=(9, 4.5), layout="constrained")
ax_raw.plot(raw_spectra.value, linewidth=0.5, alpha=0.1, color="blue")
ax_raw.set(
    xlim=(250, 450),
    yscale="log",
    xlabel="ADC bin index (4 ADU per bin)",
    ylabel="Counts per calibration bin",
    title=f"Raw source spectra: {parent_date.isot[:10]}, all 384 detector/pixel spectra",
)

###############################################################################
# Calibrate each spectrum's bin centres with E = (ADU - offset) * gain, keeping
# its own detector/pixel gain and offset. Only the horizontal axis changes;
# the counts remain in their original bins.
#
# The numeric CAL gain is a slope in keV/ADU, as used to calculate
# e_edges_actual in STIXCore. Current CAL files label GAIN as ADU/keV, so attach
# the physical units explicitly instead of using that inverted FITS unit.
#
# The two groups are due to the different areas of the small and large pixels.

adc_centres = 4 * (np.arange(1024) + 0.5) * u.adu
offset = calibration.data["offset"][0].to(u.adu)
gain = calibration.data["gain"][0].value * u.keV / u.adu
energy_centres = (adc_centres - offset[..., np.newaxis]) * gain[..., np.newaxis]
calibrated_axes = energy_centres.to_value(u.keV).T.reshape(1024, -1)

fig_calibrated, ax_calibrated = plt.subplots(figsize=(11, 6), layout="constrained")
ax_calibrated.plot(calibrated_axes, raw_spectra.value, linewidth=0.5, alpha=0.1, color="blue")
ax_calibrated.set(
    xlim=(20, 95),
    ylim=(0.7, 4 * raw_spectra.value.max()),
    yscale="log",
    xlabel="Energy [keV]",
    ylabel="Counts per calibration bin",
    title=f"Calibrated source spectra: {parent_date.isot[:10]}, all 384 detector/pixel spectra",
)

###############################################################################
# Label the spectral features with arrows. The 81 keV photons produce Te and Cd
# K-alpha escape peaks near 53.6 and 57.9 keV. The former overlaps the Ba-133
# 53.16 keV line; the latter can overlap tungsten K-alpha fluorescence at
# 58-59 keV. Label these blends together rather than treating each as one line.
# Use detector 1, pixel 1 to place the arrow tips on the large-pixel spectra.

features = [
    (30.85, "Ba-133\n31 keV", (0.12, 0.94)),
    (35.05, "Ba-133\n35 keV", (0.29, 0.86)),
    (53.5, "Ba-133 +\nTe K$\\alpha$ escape peak\n53-54 keV", (0.44, 0.76)),
    (58.0, "Cd K$\\alpha$ escape peak\n+ Tungsten fluorescence\n58-59 keV", (0.66, 0.56)),
    (81.0, "Ba-133\n81 keV", (0.88, 0.82)),
]
for energy, label, position in features:
    height = np.interp(energy, calibrated_axes[:, 0], raw_spectra.value[:, 0])
    ax_calibrated.annotate(
        label,
        xy=(energy, height),
        xytext=position,
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=10,
        arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": "black"},
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2},
    )

plt.show()
