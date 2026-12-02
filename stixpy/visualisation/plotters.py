import copy
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import cm
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Circle, Patch
from matplotlib.widgets import Slider

import astropy.units as u
from astropy.coordinates import CartesianRepresentation, SkyCoord
from astropy.wcs.utils import wcs_to_celestial_frame

from sunpy.coordinates import HeliographicStonyhurst, SphericalScreen
from sunpy.map import make_fitswcs_header

from stixpy.coordinates.fov import FOV_LIMITS, get_illumination_status
from stixpy.coordinates.frames import STIXImaging
from stixpy.coordinates.transforms import get_hpc_info
from stixpy.io.readers import read_subc_params
from stixpy.map.stix import STIXMap

SubCollimatorConfig = read_subc_params(
    Path(__file__).parent.parent / "config" / "data" / "detector" / "stx_subc_params.csv"
)


__all__ = ["PixelPlotter", "SliderCustomValue", "plot_flare_location", "plot_fov"]


def plot_flare_location(bp_map, hp_map, flare_coord, fig=None):
    r"""
    Plot back-projection maps in the STIX imaging and Helioprojective frames.

    Marks ``flare_coord`` on both maps, for example the location estimated by
    `~stixpy.imaging.flare_location.estimate_flare_location`.

    Parameters
    ----------
    bp_map : `sunpy.map.Map`
        Back-projected image map in the STIX imaging frame.
    hp_map : `sunpy.map.Map`
        Back-projected image map in the Helioprojective Cartesian frame (STIX observer).
    flare_coord : `astropy.coordinates.SkyCoord`
        Flare location to mark on both maps.
    fig : `matplotlib.figure.Figure`, optional
        Figure to plot on to. If not given a new figure is created.

    Returns
    -------
    fig : `matplotlib.figure.Figure`
    axes : `tuple` of `matplotlib.axes.Axes`
        The STIX imaging and Helioprojective axes respectively.
    """
    hp_map_rotated = hp_map.rotate()

    if fig is None:
        fig = plt.figure(figsize=(12, 8))

    ax0 = fig.add_subplot(1, 2, 1, projection=bp_map)
    ax1 = fig.add_subplot(1, 2, 2, projection=hp_map_rotated)

    bp_map.plot(axes=ax0, cmap="viridis")
    bp_map.draw_limb()
    bp_map.draw_grid(annotate=False)

    hp_map_rotated.plot(axes=ax1, cmap="viridis")
    hp_map_rotated.draw_limb()
    hp_map_rotated.draw_grid(annotate=False)

    ax0.plot_coord(flare_coord, marker=".", markersize=50, fillstyle="none", color="r", markeredgewidth=2)
    with SphericalScreen(hp_map.observer_coordinate, only_off_disk=True):
        ax1.plot_coord(flare_coord, marker=".", markersize=50, fillstyle="none", color="r", markeredgewidth=2)

    fig.tight_layout()

    return fig, (ax0, ax1)


def plot_fov(coord=None, frame=None, ax=None, draw_limb=False, draw_grid=False, **kwargs):
    r"""
    Plot the STIX FOVs (fully, single, row, pixel or outside)

    The boxes are those of `~stixpy.coordinates.fov.FOV_LIMITS`, see
    `~stixpy.coordinates.fov.get_illumination_status`. They are drawn on a blank map, by default in the
    `~stixpy.coordinates.frames.STIXImaging` frame, or on top of an existing map plot given as ``ax``.

    Parameters
    ----------
    coord : `astropy.coordinates.SkyCoord`, optional
        Source location(s) to mark, labelled with their illumination status and the pixels to use. A coordinate in
        another frame (e.g. `~sunpy.coordinates.Helioprojective`) is transformed to the STIX frame at its ``obstime``.
    frame : `astropy.coordinates.BaseCoordinateFrame`, optional
        Frame with longitude/latitude-like components (e.g. `~sunpy.coordinates.Helioprojective`) to plot the boxes
        and sources in instead of the STIX frame. Its ``observer`` must be Solar Orbiter and its ``obstime`` that of
        ``coord``, otherwise the off-disk box corners cannot be transformed and a `ValueError` is raised.
    ax : `astropy.visualization.wcsaxes.WCSAxes`, optional
        Axes of an existing map plot (e.g. from `sunpy.map.GenericMap.plot`) to draw on top of, keeping its view
        limits. The plotting frame is then that of the axes, so ``frame`` cannot also be given, and the same
        observer and ``obstime`` requirement applies. If not given a new figure is created.
    draw_limb : `bool`, optional
        Draw the solar limb, see `sunpy.map.GenericMap.draw_limb`.
    draw_grid : `bool`, optional
        Draw the heliographic Stonyhurst grid, see `sunpy.map.GenericMap.draw_grid`.
    **kwargs
        Passed to `~astropy.visualization.wcsaxes.WCSAxes.plot_coord` for the source marker, by default a black
        ``+``.

    Returns
    -------
    `astropy.visualization.wcsaxes.WCSAxes`
    """
    if ax is not None:
        if frame is not None:
            raise ValueError("Give only one of frame and ax, the plotting frame is that of ax.")
        frame = wcs_to_celestial_frame(ax.wcs)
    obstime = coord.obstime if coord is not None else getattr(frame, "obstime", None)
    if obstime is None:
        raise ValueError("An obstime, from coord or frame, is needed to place Solar Orbiter.")
    # the observer the STIX transforms use, so off-disk directions (box corners, limb sources) transform as rotations
    _, solo_heeq, _ = get_hpc_info(obstime)
    solo = HeliographicStonyhurst(CartesianRepresentation(solo_heeq.T), obstime=obstime)

    if frame is None:
        frame = STIXImaging(obstime=obstime, observer=solo)
    elif not (
        isinstance(getattr(frame, "observer", None), HeliographicStonyhurst)
        and frame.obstime == obstime
        and frame.observer.obstime == obstime
        and u.allclose(frame.observer.cartesian.xyz, solo.cartesian.xyz)
    ):
        raise ValueError(
            f"frame must have Solar Orbiter as observer and obstime {obstime.isot}, "
            "e.g. Helioprojective(observer=coord.observer, obstime=coord.obstime) for a STIX coord."
        )

    # blank map in the plotting frame, for its axes, limb and grid
    data = np.zeros((100, 100))
    header = make_fitswcs_header(
        data, SkyCoord(0 * u.arcsec, 0 * u.arcsec, frame=frame), scale=[100, 100] * u.arcsec / u.pix,
        telescope="STIX", observatory="Solar Orbiter",
    )  # fmt: skip
    smap = STIXMap(data, header)
    if ax is None:
        ax = plt.figure().add_subplot(projection=smap)
        smap.plot(axes=ax, alpha=0)
        limits = None
    else:
        limits = ax.get_xlim(), ax.get_ylim()
    if draw_limb:
        smap.draw_limb(axes=ax, color="goldenrod")
    if draw_grid:
        smap.draw_grid(axes=ax, color="0.6", annotate=False)

    stix_frame = STIXImaging(obstime=obstime, observer=solo)
    styles = [("tab:orange", "-"), ("tab:green", "--"), ("tab:red", ":")]
    for (name, (lx, ly)), (color, ls) in zip(FOV_LIMITS.items(), styles, strict=True):
        # corners are enough: edges stay straight to < 1 arcsec under the STIX to HPC rotation
        corners = SkyCoord(u.Quantity([-lx, lx, lx, -lx, -lx]), u.Quantity([-ly, -ly, ly, ly, -ly]), frame=stix_frame)
        ax.plot_coord(corners, ls, color=color, label=f"{name.capitalize()} FOV")

    if coord is not None:
        status, pixels = (np.atleast_1d(a) for a in get_illumination_status(coord))
        (source,) = ax.plot_coord(
            coord, **({"marker": "+", "color": "k", "linestyle": "none", "label": "Source"} | kwargs)
        )
        # place the label just outside the marker, on a light box so it reads on top of an image
        offset = source.get_markersize() / 2 + 3
        for (xi, yi), si, pi in zip(source.get_xydata(), status, pixels, strict=True):
            label = si if pi is None else f"{si} ({pi})"
            ax.annotate(
                label, (xi, yi), xycoords=source.get_transform(), textcoords="offset points", xytext=(offset, offset),
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
            )  # fmt: skip

    if limits is not None:
        # the boxes extend past most maps, keep the map's view
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    return ax


class PixelPlotter:
    """
    Plot individual pixel data for each detector.

    Support three kinds of plots:
       * 'pixel' which show counts as rectangular patches in the correct pixel locations using a color map
       * 'errorbar' which shows the counts and error as error bar plots one per detector
       * 'config' which display per sub-collimator configuration

    Parameters
    ----------
    prod : `Product`
        Pixel data product to plot
    kind : `string`  optional
        This sets the visualization type of the subplots the supported options are: 'pixel', 'errorbar', 'config'.
    time_indices : `list` or `numpy.ndarray`
        If an 1xN array will be treated as mask if 2XN array will sum data between given
        indices. For example `time_indices=[0, 2, 5]` would return only the first, third and
        sixth times while `time_indices=[[0, 2],[3, 5]]` would sum the data between.
    energy_indices : `list` or `numpy.ndarray`
        If an 1xN array will be treated as mask if 2XN array will sum data between given
        indices. For example `energy_indices=[0, 2, 5]` would return only the first, third and
        sixth times while `energy_indices=[[0, 2],[3, 5]]` would sum the data between.
    fig : optional `matplotlib.figure`
        The figure where to which the pixel plot will be added.
    cmap : `string` | `colormap` optional
        If the kind is `pixels` a colormap will be shown.

        NOTE: If the color of the special detectors 'cfl', 'bkg' is way above
        the imaging detectors, the color will be automatically set to white.

    Returns
    -------
    `tuple[matplotlib.figure.Figure,matplotlib.axes.Axes]`
    """

    def __init__(self, prod, time_indices=None, energy_indices=None):
        self.time_indices = time_indices
        self.energy_indices = energy_indices
        from stixpy.product.sources import CompressedPixelData, RawPixelData, SummedCompressedPixelData

        if not isinstance(prod, (RawPixelData, CompressedPixelData, SummedCompressedPixelData)):
            raise ValueError(f"Can not create a pixel plot as {prod.__class__} does not contain pixel data.")
        self.prod = prod
        self.kind = "pixel"
        self.fig = None
        self.axes = None

        self.containers = defaultdict(list)
        self._prepare_data()

    def plot(self, kind="pixel", fig=None, cmap=None):
        r"""
        Generates and returns the main plot figure and axes

        Parameters
        ----------
        kind : str
            The visualization type: 'pixels', 'errorbar', or 'config'.
        fig : matplotlib.figure.Figure, optional
            An existing figure to draw on.
        cmap : str or colormap, optional
            The colormap for the 'pixels' plot.

        Returns
        -------

        """
        if kind not in ["pixel", "errorbar", "config"]:
            raise ValueError(f"Kind must be 'pixel', 'errorbar' or 'config' not '{kind}'.")
        self.kind = kind

        if fig is None:
            fig, axes = plt.subplots(nrows=4, ncols=8, sharex=True, sharey=True, figsize=(7, 7))
        else:
            axes = fig.subplots(nrows=4, ncols=8, sharex=True, sharey=True)

        self.fig = fig
        self.axes = axes

        self._setup_plot_elements(cmap)
        self._create_main_layout()
        self._create_sliders()
        self._connect_update_function()

        return self.fig, self.axes

    def _setup_plot_elements(self, cmap):
        """Sets up normalization, colormaps, and fonts."""
        max_counts = np.max(self.counts[np.isfinite(self.counts)]).value
        min_counts = np.min(self.counts[self.counts > 0]).value
        self.norm = CountNorm(min_counts, max_counts)
        self.det_font = {"weight": "regular", "size": 8}
        self.axes_font = {"weight": "regular", "size": 7}
        self.quadrant_font = {"weight": "regular", "size": 15}

        if cmap is None:
            self.clrmap = copy.copy(plt.colormaps["viridis"])
            self.clrmap.set_over("gray")
            self.clrmap.set_under("white")
            self.clrmap.set_bad("gray")

        elif isinstance(cmap, str):
            self.clrmap = copy.copy(plt.colormaps[cmap])
        else:
            self.clrmap = cmap

    def _prepare_data(self):
        # Get the necessary data from the product
        # per-pixel counts, so without the livetime correction, which sums the pixels
        data = self.prod.get_data(
            time_indices=self.time_indices,
            energy_indices=self.energy_indices,
            livetime_correction=False,
            elut_correction=False,
        )
        counts, count_err, times, energies = data.counts, data.counts_err, data.times, data.energies

        nt, ndet, npix, ne = counts.shape
        dmask = self.prod.detector_masks.masks[0].astype(bool)
        # get_data places pixel data on the full detector grid, so select the enabled detectors
        dsel = dmask if ndet == 32 else slice(None)

        counts_pad = []
        count_err_pad = []
        for i, pm in enumerate(self.prod.data["pixel_masks"].value):
            tmp_counts = np.full((32, 12, ne), np.nan)
            tmp_err = np.full((32, 12, ne), np.nan)
            tmp_counts[np.ix_(dmask, pm.astype(bool))] = counts[i][dsel][:, pm.astype(bool)[:npix], :]
            tmp_err[np.ix_(dmask, pm.astype(bool))] = count_err[i][dsel][:, pm.astype(bool)[:npix], :]

            counts_pad.append(tmp_counts)
            count_err_pad.append(tmp_err)

        counts_pad = np.stack(counts_pad)
        count_err_pad = np.stack(count_err_pad)

        self.times = times
        self.energies = energies
        self.counts = counts_pad * counts.unit
        self.count_err = count_err_pad * count_err.unit

    def _create_main_layout(self):
        """Draws the instrument layout and the 32 detector subplots."""
        self._draw_instrument_layout()
        if self.kind == "pixel":
            self._draw_colorbar()

        xnorm = Normalize(SubCollimatorConfig["SC Xcen"].min() * 1.5, SubCollimatorConfig["SC Xcen"].max() * 1.5)
        ynorm = Normalize(SubCollimatorConfig["SC Ycen"].min() * 1.4, SubCollimatorConfig["SC Ycen"].max() * 1.4)

        pixel_ids = [slice(0, 4), slice(4, 8), slice(8, 12)]
        if self.counts.shape[2] == 4:
            pixel_ids = [slice(0, 4)]

        for det_id in range(32):
            row, col = divmod(det_id, 8)
            ax = self.axes[row, col]
            plot_container = None

            if self.kind == "pixel":
                plot_container = self._det_pixels_plot(self.counts[0, det_id, :, 0], ax, last=(det_id == 31))
            elif self.kind == "errorbar":
                plot_container = self._det_errorbar_plot(
                    self.counts[0, det_id, :, 0], self.count_err[0, det_id, :, 0], pixel_ids, det_id, ax
                )
            elif self.kind == "config":
                plot_container = self._det_config_plot(SubCollimatorConfig[det_id], ax, det_id)

            ax.set_zorder(100)
            ax.set_position(
                [
                    xnorm(SubCollimatorConfig["SC Xcen"][det_id]),
                    ynorm(SubCollimatorConfig["SC Ycen"][det_id]),
                    1 / 11.0,
                    1 / 11.0,
                ]
            )
            self.containers[row, col].append(plot_container)
            resolutions = np.arctan2(0.5 * SubCollimatorConfig["Front Pitch"].to("um"), 545.30 * u.mm).to("arcsec")
            ax.set_title(
                f"{SubCollimatorConfig['Det #'][det_id]}"
                f" {SubCollimatorConfig['Grid Label'][det_id]}"
                f'{resolutions[det_id].value: 0.1f}"',
                y=0.89,
                **self.det_font,
            )

    def _create_sliders(self):
        """Creates the time and energy sliders."""
        axcolor = "lightgoldenrodyellow"
        axenergy = plt.axes([0.15, 0.05, 0.55, 0.03], facecolor=axcolor)
        self.senergy = SliderCustomValue(
            ax=axenergy,
            label="Energy",
            valmin=0,
            valmax=len(self.energies) - 1,
            format_func=self._format_energy,
            valinit=0,
            valstep=1,
        )
        axetime = plt.axes([0.15, 0.01, 0.55, 0.03], facecolor=axcolor)
        self.stime = SliderCustomValue(
            ax=axetime,
            label="Time",
            valmin=0,
            valmax=self.counts.shape[0] - 1,
            format_func=self._format_time,
            valinit=1,
            valstep=1,
        )

    # --- Formatting and Drawing Helpers ---

    def _format_time(self, val):
        return self.times[val].isot

    def _format_energy(self, val):
        return f"{self.energies[val]['e_low'].value}-{self.energies[val]['e_high']}"

    def _draw_colorbar(self):
        """Creates a colormap on the left side of the figure."""
        cax = self.fig.add_axes([0.05, 0.15, 0.025, 0.8])
        cbar = self.fig.colorbar(cm.ScalarMappable(norm=self.norm, cmap=self.clrmap), orientation="vertical", cax=cax)
        cbar.ax.set_title(f"{str(self.counts.unit)}", rotation=90, x=-0.8, y=0.4)

    def _draw_instrument_layout(self):
        """Shows the layout of the instrument."""
        x = [0, 2]
        y = [1, 1]
        ax = self.fig.add_axes([0.06, 0.055, 0.97, 0.97])
        ax.plot(x, y, c="b")
        ax.plot(y, x, c="b")
        ax.axis("off")

        ax = self.fig.add_axes([0.09, 0.08, 0.91, 0.92])
        draw_circle_1 = Circle((0.545, 0.540), 0.443, color="b", alpha=0.1)
        draw_circle_2 = Circle((0.545, 0.540), 0.07, color="#2b330b", alpha=0.95)
        self.fig.add_artist(draw_circle_1)
        self.fig.add_artist(draw_circle_2)
        ax.axis("off")

        ax = self.fig.add_axes([0, 0, 1, 1])
        ax.text(0.19, 0.89, "Q1", **self.quadrant_font)
        ax.text(0.19, 0.17, "Q2", **self.quadrant_font)
        ax.text(0.86, 0.17, "Q3", **self.quadrant_font)
        ax.text(0.86, 0.89, "Q4", **self.quadrant_font)
        ax.axis("off")

    # --- Per-Detector Plotting Logic ---

    def _det_pixels_plot(self, counts, axes, last=False):
        """Shows a plot to visualize the pixel counts."""
        x_pos, bar1, bar2, bar3 = ["A", "B", "C", "D"], [1] * 4, [-1] * 4, [0.2] * 4
        counts = counts.reshape(3, 4)

        top = axes.bar(
            x_pos, bar1, color=self.clrmap(self.norm(counts[0, :])), width=1, zorder=1, edgecolor="k", linewidth=0.5
        )
        bottom = axes.bar(
            x_pos, bar2, color=self.clrmap(self.norm(counts[1, :])), width=1, zorder=1, edgecolor="k", linewidth=0.5
        )
        small = axes.bar(
            x_pos,
            bar3,
            color=self.clrmap(self.norm(counts[2, :])),
            width=-0.5,
            align="edge",
            bottom=-0.1,
            zorder=1,
            edgecolor="k",
            linewidth=0.5,
        )

        axes.axes.get_yaxis().set_visible(False)
        if last:
            axes.set_xticks(range(4))
            axes.set_xticklabels(x_pos)
            axes.axes.get_xaxis().set_visible(True)
        else:
            axes.set_xticks([])
            axes.axes.get_xaxis().set_visible(False)

        for i in range(4):
            top[i].data = counts[0, i]
            bottom[i].data = counts[1, i]
            small[i].data = counts[2, i]

        self._create_hover_tooltip(axes, [top, bottom, small], last)
        return top, bottom, small

    def _det_errorbar_plot(self, counts, count_err, pixel_ids, detector_id, axes):
        """Shows an errorbar plot of counts."""
        plot_cont = [
            axes.errorbar((0.5, 1.5, 2.5, 3.5), counts[pid], yerr=count_err[pid], xerr=0.5, ls="") for pid in pixel_ids
        ]
        axes.set_xticks([])
        if detector_id > 0:
            axes.set_ylabel("")
        return plot_cont

    def _det_config_plot(self, detector_config, axes, detector_id):
        """Shows a plot with detector configurations."""

        # Create Functions to convert 'Front' and 'Rear Orient'.
        def mm2deg(x):
            return x * 360.0 / 1

        def deg2mm(x):
            return x / 360.0 * 1

        # get the information that will be plotted
        if detector_config["Phase Sense"] > 0:
            phase_sense = "+"
        elif detector_config["Phase Sense"] < 0:
            phase_sense = "-"
        else:
            phase_sense = "n"

        y = [
            detector_config["Slit Width"],
            detector_config["Front Pitch"],
            detector_config["Rear Pitch"],
            0,
            deg2mm(detector_config["Front Orient"]),
            deg2mm(detector_config["Rear Orient"]),
        ]

        x = np.arange(len(y))
        color = ["black", "orange", "#1f77b4", "b", "orange", "#1f77b4"]

        # plot the information on axes
        axes.bar(x, y, color=color)
        axes.text(x=0.8, y=0.7, s=f"Phase: {phase_sense}", **self.axes_font)
        axes.set_ylim(0, 1)
        axes.axes.get_xaxis().set_visible(False)

        # Create secondary y axis
        ax2 = axes.secondary_yaxis("right", functions=(mm2deg, deg2mm))
        ax2.set_yticks([0, 90, 270, 360])
        ax2.set_yticklabels(["0°", "90°", "270°", "360°"], fontsize=8)
        ax2.set_visible(False)
        axes.axes.get_yaxis().set_visible(False)

        # Create axes labeling and legend
        if detector_id == 0:
            axes.set_yticks([0, 1])
            axes.set_ylabel("mm", **self.axes_font)
            axes.yaxis.set_label_coords(-0.1, 0.5)
            axes.axes.get_yaxis().set_visible(True)
            legend_bars = [Patch(facecolor="orange"), Patch(facecolor="#1f77b4")]
            axes.legend(legend_bars, ["Front", "Rear"], loc="center right", bbox_to_anchor=(0, 2.5))
        if detector_id == 31:
            ax2.set_visible(True)
            axes.axes.get_xaxis().set_visible(True)
            axes.set_xticks([0, 1.5, 4.5])
            axes.set_xticklabels(["Slit Width", "Pitch", "Orientation"], rotation=90)
            # leave the spaces to set the correct x position of the label!
            ax2.set_ylabel("               deg °", rotation=0, **self.axes_font)
            # x parameter doesn't change anything because it's a secondary
            # y axis (has only 1 x position).
            ax2.yaxis.set_label_coords(x=1, y=0.55)

    def _create_hover_tooltip(self, axes, artists_list, last):
        """Creates and manages the hover annotation for a subplot."""
        annot = axes.annotate(
            "",
            xy=(0, 0),
            xytext=(-60, 20),
            textcoords="offset points",
            bbox={"boxstyle": "round", "fc": "w"},
            arrowprops={"arrowstyle": "-"},
            zorder=33,
        )
        annot.set_visible(False)

        def update_annot(artist):
            center_x = artist.get_x() + artist.get_width() / 2
            center_y = artist.get_y() + artist.get_height() / 2
            annot.xy = (center_x, center_y)
            annot.set_text(format(artist.data, ".2e"))

        def hover(event):
            annot.set_visible(False)
            if event.inaxes == axes:
                for artist_group in artists_list:
                    for artist in artist_group:
                        contains, _ = artist.contains(event)
                        if contains:
                            update_annot(artist)
                            annot.set_visible(True)
                            break
            if last:
                self.fig.canvas.draw_idle()

        self.fig.canvas.mpl_connect("motion_notify_event", hover)

    # --- Update Functions for Sliders ---

    def _connect_update_function(self):
        """Connects the appropriate update function to the sliders."""
        update_function = self._update_void
        if self.kind == "pixel":
            update_function = self._update_pixels
        elif self.kind == "errorbar":
            update_function = self._update_errorbar

        self.senergy.on_changed(update_function)
        self.stime.on_changed(update_function)

    def _update_void(self, _):
        """Dummy update function for static plots."""
        pass

    def _update_pixels(self, _):
        """Updates the pixel colors based on slider values."""
        energy_index, time_index = self.senergy.val, self.stime.val
        for detector_id in range(32):
            row, col = divmod(detector_id, 8)
            top, bottom, small = self.containers[row, col][0]
            cnts = self.counts[time_index, detector_id, :, energy_index].reshape([3, 4])

            for idx in range(4):
                norm_counts = self.norm(cnts[0][idx].value)
                top[idx].set_color(self.clrmap(norm_counts))
                top[idx].data = cnts[0][idx]
                top[idx].set_edgecolor("k")

                norm_counts = self.norm(cnts[1][idx].value)
                bottom[idx].set_color(self.clrmap(norm_counts))
                bottom[idx].data = cnts[1][idx]
                bottom[idx].set_edgecolor("k")

                norm_counts = self.norm(cnts[2][idx].value)
                small[idx].set_color(self.clrmap(norm_counts))
                small[idx].data = cnts[2][idx]
                small[idx].set_edgecolor("k")

        self.fig.canvas.draw_idle()

    def _update_errorbar(self, _):
        energy_index = self.senergy.val
        time_index = self.stime.val
        pids_ = [slice(0, 4), slice(4, 8), slice(8, 12)]
        if self.counts.shape[2] == 4:
            pids_ = [slice(0, 4)]

        for did in range(32):
            r, c = divmod(did, 8)
            self.axes[r, c].set_ylim(0, np.nanmax(self.counts[time_index, :, :, energy_index]) * 1.2)

            for i, pid in enumerate(pids_):
                lines, caps, bars = self.containers[r, c][0][i]
                lines.set_ydata(self.counts[time_index, did, pid, energy_index])

                # horizontal bars at value
                segs = np.array(bars[0].get_segments())
                if segs.size > 0:
                    segs[:, 0, 0] = [0.0, 1.0, 2.0, 3.0]
                    segs[:, 1, 0] = [1.0, 2.0, 3.0, 4.0]
                    segs[:, 0, 1] = self.counts[time_index, did, pid, energy_index]
                    segs[:, 1, 1] = self.counts[time_index, did, pid, energy_index]
                    bars[0].set_segments(segs)
                    # vertical bars at +/- error
                    segs = np.array(bars[1].get_segments())
                    segs[:, 0, 0] = [0.5, 1.5, 2.5, 3.5]
                    segs[:, 1, 0] = [0.5, 1.5, 2.5, 3.5]
                    segs[:, 0, 1] = (
                        self.counts[time_index, did, pid, energy_index]
                        - self.count_err[time_index, did, pid, energy_index]
                    )
                    segs[:, 1, 1] = (
                        self.counts[time_index, did, pid, energy_index]
                        + self.count_err[time_index, did, pid, energy_index]
                    )
                    bars[1].set_segments(segs)

        self.fig.canvas.draw_idle()


class SliderCustomValue(Slider):
    """
    A slider with a customisable formatter
    """

    def __init__(self, *args, format_func=None, **kwargs):
        if format_func is not None:
            self._format = format_func
        super().__init__(*args, **kwargs)


class CountNorm(Normalize):
    """
    A LogNorm but allows 0s to be kept and plotted with colormaps under color
    """

    def __init__(self, vmin=None, vmax=None, **kwargs):
        super().__init__(vmin, vmax, **kwargs)
        self.lognorm = LogNorm(vmin=vmin, vmax=vmax)

    def __call__(self, value):
        tmp, is_scaler = self.process_value(value)
        unit = tmp.unit if hasattr(tmp, "unit") else 1
        zeros = np.nonzero(tmp == 0)
        tmp[zeros] = np.finfo(np.float32).tiny * unit
        res = self.lognorm(tmp)
        return res if not is_scaler else res[0]

    def inverse(self, value):
        tmp, is_scaler = self.process_value(value)
        unit = tmp.unit if hasattr(tmp, "unit") else 1
        zeros = np.nonzero(tmp == 0)
        tmp[zeros] = np.finfo(np.float32).tiny * unit
        res = self.lognorm.inverse(tmp)
        return res if not is_scaler else res[0]
