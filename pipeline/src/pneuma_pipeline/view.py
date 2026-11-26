"""Interactive viewer for a CT volume: scroll through axial slices and switch windows.

Run from the repo root:
    uv run python -m pneuma_pipeline.view data/lidc_idri/LIDC-IDRI-0001/*/CT_*

Drag the slider or use the scroll wheel to change slice. Hover over the image to read
the HU value under the cursor in the window's status bar.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.widgets import RadioButtons, Slider

from pneuma_pipeline.load import CTVolume, load_ct_series
from pneuma_pipeline.window import LUNG, SOFT_TISSUE, Window, apply_window


def build_viewer(vol: CTVolume, start: int | None = None) -> tuple[Figure, Slider, RadioButtons]:
    """Build the viewer figure without showing it, so it can also be driven from tests.

    The slider and radio buttons are returned because matplotlib widgets stop
    responding if nothing keeps a reference to them.
    """
    n = vol.hu.shape[0]
    lo, hi = float(vol.hu.min()), float(vol.hu.max())
    windows = {"Lung": LUNG, "Soft tissue": SOFT_TISSUE, "Full range": Window((lo + hi) / 2, hi - lo)}
    dz, dy, dx = vol.spacing

    fig = plt.figure(figsize=(8, 8.4), facecolor="black")
    ax = fig.add_axes((0.02, 0.12, 0.72, 0.82))
    ax.axis("off")
    z0 = n // 2 if start is None else start
    # aspect = height / width of one pixel, so non-square pixels are drawn at their true shape.
    img = ax.imshow(apply_window(vol.hu[z0], LUNG), cmap="gray", vmin=0, vmax=1, aspect=dy / dx)

    slider = Slider(fig.add_axes((0.12, 0.04, 0.6, 0.03)), "Slice", 0, n - 1, valinit=z0, valstep=1)
    radio = RadioButtons(fig.add_axes((0.76, 0.45, 0.22, 0.15), facecolor="black"), list(windows),
                         radio_props={"edgecolor": "white"})  # outline the buttons so they show on black
    for t in [slider.label, slider.valtext, *radio.labels]:
        t.set_color("white")

    def redraw(_=None) -> None:
        z, name = int(slider.val), radio.value_selected
        img.set_data(apply_window(vol.hu[z], windows[name]))
        ax.set_title(f"Slice {z} of {n - 1}  ·  z = {vol.origin[0] + z * dz:.1f} mm  ·  {name} window",
                     color="white")
        fig.canvas.draw_idle()

    def on_scroll(event) -> None:
        step = 1 if event.button == "up" else -1
        slider.set_val(min(max(int(slider.val) + step, 0), n - 1))  # set_val triggers redraw

    def hu_under_cursor(x: float, y: float) -> str:
        row, col = int(round(y)), int(round(x))
        if 0 <= row < vol.hu.shape[1] and 0 <= col < vol.hu.shape[2]:
            return f"row {row}, col {col}: {vol.hu[int(slider.val), row, col]:.0f} HU"
        return ""

    ax.format_coord = hu_under_cursor
    slider.on_changed(redraw)
    radio.on_clicked(redraw)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    redraw()
    return fig, slider, radio


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scroll through a CT series in different windows.")
    parser.add_argument("folder", type=Path, help="folder holding one CT series (.dcm files)")
    parser.add_argument("--slice", type=int, default=None, help="slice to start on (default: the middle)")
    args = parser.parse_args(argv)

    _viewer = build_viewer(load_ct_series(args.folder), start=args.slice)  # keep widgets alive while shown
    plt.show()


if __name__ == "__main__":
    main()
