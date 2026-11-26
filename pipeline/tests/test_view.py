"""Checks for pneuma_pipeline.view, drawn off-screen on a small made-up volume."""

import matplotlib

matplotlib.use("Agg")  # draw without opening windows; must run before pyplot is imported

import numpy as np
import pytest

from pneuma_pipeline.load import CTVolume
from pneuma_pipeline.view import build_viewer


@pytest.fixture
def viewer():
    hu = np.full((4, 8, 8), -1000.0, dtype=np.float32)  # four slices of air...
    hu[2, 3, 5] = 40.0                                  # ...with one soft-tissue voxel on slice 2
    vol = CTVolume(hu=hu, spacing=(2.5, 0.7, 0.7), origin=(-100.0, 0.0, 0.0), series_uid="test")
    fig, slider, radio = build_viewer(vol, start=0)
    yield fig, slider, radio
    matplotlib.pyplot.close(fig)


def shown_image(fig):
    return fig.axes[0].images[0].get_array()


def test_slider_changes_the_slice(viewer):
    fig, slider, _ = viewer
    assert shown_image(fig).max() < 0.5      # slice 0 is all air: dark in the lung window
    slider.set_val(2)
    assert shown_image(fig)[3, 5] > 0.9      # the soft-tissue voxel is near-white in the lung window


def test_switching_window_redraws(viewer):
    fig, slider, radio = viewer
    slider.set_val(2)
    radio.set_active(1)                      # "Soft tissue"
    assert shown_image(fig)[3, 5] == pytest.approx(0.5)  # 40 HU is the centre of the soft-tissue window
    assert shown_image(fig)[0, 0] == 0.0     # air is pure black


def test_title_and_hover_readout(viewer):
    fig, slider, _ = viewer
    slider.set_val(2)
    ax = fig.axes[0]
    assert "z = -95.0 mm" in ax.get_title()  # origin -100 + 2 slices * 2.5 mm
    assert ax.format_coord(5, 3) == "row 3, col 5: 40 HU"
