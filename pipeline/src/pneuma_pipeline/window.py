"""Windowing: choose which range of Hounsfield units is shown, from black to white.

A CT volume spans thousands of HU, but a screen has about 256 grey levels. A window
spends all of them on one HU range: everything at or below its low edge is black,
everything at or above its high edge is white, and values in between scale linearly.
"""

from typing import NamedTuple

import numpy as np


class Window(NamedTuple):
    center: float  # HU shown as mid-grey (radiologists also call this the "level")
    width: float   # size of the HU range spread from black to white


LUNG = Window(center=-600, width=1500)        # shows -1350 to +150 HU: air, lung, and the edge of soft tissue
SOFT_TISSUE = Window(center=40, width=400)    # shows -160 to +240 HU: heart, vessels, muscle; lungs go black


def apply_window(hu: np.ndarray, window: Window) -> np.ndarray:
    """Map HU values to brightness in [0, 1] using `window`.

    Values at or below center - width/2 become 0 (black), values at or above
    center + width/2 become 1 (white), and values in between scale linearly.
    Return a float32 array with the same shape as `hu`.
    """
    if window.width <= 0:
        raise ValueError(f"window width must be positive, got {window.width}")

    low = window.center - window.width / 2
    scaled = (hu - low) / window.width
    return np.clip(scaled, 0.0, 1.0).astype(np.float32, copy=False)
